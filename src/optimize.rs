//! Image optimization pipeline: optional dead-border crop, ViT tile-aligned or token-budget
//! resizing with Lanczos3, and clean output encoding.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use clap::ValueEnum;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat};
use serde::{Deserialize, Serialize};

use crate::crop::{trim_dead_borders, CropConfig, CropRect};
use crate::model::{estimate_tokens, find_tile_snap, fit_to_token_budget, VisionModel};
use crate::{PixelTokenError, Result};

/// Output image encoding format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    /// Preserve source format (or fall back to PNG).
    Auto,
    Png,
    Jpeg,
    Webp,
}

impl FromStr for OutputFormat {
    type Err = PixelTokenError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(OutputFormat::Auto),
            "png" => Ok(OutputFormat::Png),
            "jpg" | "jpeg" => Ok(OutputFormat::Jpeg),
            "webp" => Ok(OutputFormat::Webp),
            other => Err(PixelTokenError::UnknownFormat(other.to_string())),
        }
    }
}

/// Options controlling image optimization.
#[derive(Debug, Clone)]
pub struct OptimizeOptions {
    pub model: VisionModel,
    /// Optional hard token cap. When omitted, aligns to optimal ViT tile boundaries
    /// (and scales down oversized inputs to the model's effective maximum).
    pub max_tokens: Option<u64>,
    /// Trim uniform dead outer borders before resizing.
    pub crop_borders: bool,
    pub crop_config: CropConfig,
    pub format: OutputFormat,
    /// JPEG quality (1..=100) when encoding JPEG.
    pub jpeg_quality: u8,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            model: VisionModel::Claude,
            max_tokens: None,
            crop_borders: true,
            crop_config: CropConfig::default(),
            format: OutputFormat::Auto,
            jpeg_quality: 88,
        }
    }
}

/// Summary of an optimization run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizeReport {
    pub input_path: String,
    pub output_path: String,
    pub model: VisionModel,
    pub before_width: u32,
    pub before_height: u32,
    pub after_width: u32,
    pub after_height: u32,
    pub crop_rect: Option<CropRect>,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub tokens_saved: u64,
    pub token_savings_pct: f64,
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub byte_savings_pct: f64,
}

/// Optimize an image on disk and write the result to `output` (or a derived path beside `input`).
pub fn optimize_file(
    input: &Path,
    output: Option<&Path>,
    opts: &OptimizeOptions,
) -> Result<OptimizeReport> {
    let raw_bytes = fs::read(input).map_err(|source| PixelTokenError::Io {
        path: input.display().to_string(),
        source,
    })?;
    let before_bytes = raw_bytes.len() as u64;

    let src_format = image::guess_format(&raw_bytes).unwrap_or(ImageFormat::Png);
    let img = image::load_from_memory(&raw_bytes).map_err(|source| PixelTokenError::Image {
        path: input.display().to_string(),
        source,
    })?;

    let (before_w, before_h) = img.dimensions();
    let before_est = estimate_tokens(opts.model, before_w, before_h)?;

    let (working, crop_rect) = if opts.crop_borders {
        trim_dead_borders(&img, opts.crop_config)
    } else {
        (img, None)
    };

    let (cur_w, cur_h) = working.dimensions();
    let (target_w, target_h) =
        compute_target_dimensions(opts.model, cur_w, cur_h, opts.max_tokens)?;

    let final_img = if (target_w, target_h) != (cur_w, cur_h) {
        working.resize_exact(target_w, target_h, FilterType::Lanczos3)
    } else {
        working
    };

    let (after_w, after_h) = final_img.dimensions();
    let after_est = estimate_tokens(opts.model, after_w, after_h)?;

    let target_format = resolve_format(opts.format, src_format, output);
    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => default_output_path(input, target_format),
    };

    let encoded = encode_image(&final_img, target_format, opts.jpeg_quality, &out_path)?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|source| PixelTokenError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(&out_path, &encoded).map_err(|source| PixelTokenError::Io {
        path: out_path.display().to_string(),
        source,
    })?;

    let after_bytes = encoded.len() as u64;
    let tokens_saved = before_est.tokens.saturating_sub(after_est.tokens);
    let token_savings_pct = if before_est.tokens > 0 {
        ((tokens_saved as f64 / before_est.tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let byte_savings_pct = if before_bytes > 0 {
        (((before_bytes as f64 - after_bytes as f64) / before_bytes as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    Ok(OptimizeReport {
        input_path: input.display().to_string(),
        output_path: out_path.display().to_string(),
        model: opts.model,
        before_width: before_w,
        before_height: before_h,
        after_width: after_w,
        after_height: after_h,
        crop_rect,
        before_tokens: before_est.tokens,
        after_tokens: after_est.tokens,
        tokens_saved,
        token_savings_pct,
        before_bytes,
        after_bytes,
        byte_savings_pct,
    })
}

/// Computes optimal target `(width, height)` for `model` and optional `max_tokens`.
pub fn compute_target_dimensions(
    model: VisionModel,
    width: u32,
    height: u32,
    max_tokens: Option<u64>,
) -> Result<(u32, u32)> {
    if let Some(budget) = max_tokens {
        return fit_to_token_budget(model, width, height, budget);
    }

    let est = estimate_tokens(model, width, height)?;

    // First, avoid shipping pixels the provider will discard server-side anyway.
    let (mut tw, mut th) = (
        est.effective_width.min(width),
        est.effective_height.min(height),
    );

    // For tile-based models (OpenAI 512px, Gemini 768px), snap to a clean tile boundary if
    // the image is paying for mostly-empty overflow tiles (waste >= 20%).
    if est.tile_waste_pct >= 20.0 {
        if let Some(snap) = find_tile_snap(model, tw, th, est.tokens) {
            tw = snap.width;
            th = snap.height;
        }
    }

    Ok((tw.max(1), th.max(1)))
}

fn resolve_format(
    requested: OutputFormat,
    source: ImageFormat,
    output: Option<&Path>,
) -> ImageFormat {
    match requested {
        OutputFormat::Png => ImageFormat::Png,
        OutputFormat::Jpeg => ImageFormat::Jpeg,
        OutputFormat::Webp => ImageFormat::WebP,
        OutputFormat::Auto => {
            if let Some(ext) = output.and_then(|p| p.extension()).and_then(|e| e.to_str()) {
                match ext.to_ascii_lowercase().as_str() {
                    "png" => return ImageFormat::Png,
                    "jpg" | "jpeg" => return ImageFormat::Jpeg,
                    "webp" => return ImageFormat::WebP,
                    _ => {}
                }
            }
            match source {
                ImageFormat::Jpeg => ImageFormat::Jpeg,
                ImageFormat::WebP => ImageFormat::WebP,
                _ => ImageFormat::Png,
            }
        }
    }
}

fn default_output_path(input: &Path, fmt: ImageFormat) -> PathBuf {
    let ext = match fmt {
        ImageFormat::Jpeg => "jpg",
        ImageFormat::WebP => "webp",
        _ => "png",
    };
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let file_name = format!("{stem}.pixeltoken.{ext}");
    match input.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

fn encode_image(
    img: &DynamicImage,
    fmt: ImageFormat,
    jpeg_quality: u8,
    path: &Path,
) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    match fmt {
        ImageFormat::Jpeg => {
            let rgb = img.to_rgb8();
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut buf,
                jpeg_quality.clamp(1, 100),
            );
            enc.encode_image(&rgb)
                .map_err(|source| PixelTokenError::Image {
                    path: path.display().to_string(),
                    source,
                })?;
        }
        ImageFormat::WebP => {
            img.write_to(&mut buf, ImageFormat::WebP)
                .map_err(|source| PixelTokenError::Image {
                    path: path.display().to_string(),
                    source,
                })?;
        }
        _ => {
            img.write_to(&mut buf, ImageFormat::Png)
                .map_err(|source| PixelTokenError::Image {
                    path: path.display().to_string(),
                    source,
                })?;
        }
    }
    Ok(buf.into_inner())
}
