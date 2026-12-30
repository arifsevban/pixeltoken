//! Image optimization pipeline: optional strict dead-border crop, ViT tile-aligned or
//! token-budget resizing with Lanczos3, 1:1 coordinate mapping for computer-use agents,
//! and clean in-memory or file-based encoding.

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

/// Exact affine transform between optimized image coordinates (what the vision model sees)
/// and original image coordinates (what a computer-use agent clicks on the real screen).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoordinateMap {
    /// Pixels trimmed from the left edge before resizing.
    pub crop_x: u32,
    /// Pixels trimmed from the top edge before resizing.
    pub crop_y: u32,
    /// Width of the cropped region prior to scaling.
    pub cropped_width: u32,
    /// Height of the cropped region prior to scaling.
    pub cropped_height: u32,
    /// Horizontal scale factor (`after_width / cropped_width`).
    pub scale_x: f64,
    /// Vertical scale factor (`after_height / cropped_height`).
    pub scale_y: f64,
}

impl CoordinateMap {
    /// Maps a point `(x, y)` predicted on the optimized image back to original pixel coordinates.
    pub fn to_original(&self, x: f64, y: f64) -> (f64, f64) {
        let orig_x = self.crop_x as f64 + (x / self.scale_x);
        let orig_y = self.crop_y as f64 + (y / self.scale_y);
        (orig_x, orig_y)
    }

    /// Maps a point `(orig_x, orig_y)` from the original image into optimized image coordinates.
    pub fn from_original(&self, orig_x: f64, orig_y: f64) -> (f64, f64) {
        let x = (orig_x - self.crop_x as f64) * self.scale_x;
        let y = (orig_y - self.crop_y as f64) * self.scale_y;
        (x, y)
    }

    /// Returns `true` when no cropping or scaling occurred (`to_original` is a no-op).
    pub fn is_identity(&self) -> bool {
        self.crop_x == 0
            && self.crop_y == 0
            && (self.scale_x - 1.0).abs() < 1e-9
            && (self.scale_y - 1.0).abs() < 1e-9
    }
}

/// Options controlling image optimization.
#[derive(Debug, Clone)]
pub struct OptimizeOptions {
    pub model: VisionModel,
    /// Optional hard token cap. When omitted, scales down oversized inputs to the model's
    /// effective maximum and aligns coarse-tile models when waste >= 20%.
    pub max_tokens: Option<u64>,
    /// Trim strictly uniform dead outer borders before resizing.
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

/// In-memory optimization output used by both the file CLI and the HTTP proxy.
#[derive(Debug, Clone)]
pub struct OptimizedBytes {
    pub bytes: Vec<u8>,
    pub format: ImageFormat,
    pub media_type: &'static str,
    pub changed: bool,
    pub before_width: u32,
    pub before_height: u32,
    pub after_width: u32,
    pub after_height: u32,
    pub crop_rect: Option<CropRect>,
    pub coordinate_map: CoordinateMap,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub before_bytes: u64,
    pub after_bytes: u64,
}

/// Summary of an optimization run written to disk or returned via CLI/MCP JSON.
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
    pub coordinate_map: CoordinateMap,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub tokens_saved: u64,
    pub token_savings_pct: f64,
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub byte_savings_pct: f64,
}

/// Optimizes raw image bytes completely in memory (zero disk I/O).
///
/// If the image already fits within the target dimensions and no border was trimmed (and format
/// is `OutputFormat::Auto`), returns the original bytes untouched with `changed = false`.
pub fn optimize_bytes(
    raw_bytes: &[u8],
    label: &str,
    opts: &OptimizeOptions,
    output_hint: Option<&Path>,
) -> Result<OptimizedBytes> {
    let before_bytes = raw_bytes.len() as u64;
    let (img, src_format) = crate::io::decode_with_orientation(raw_bytes, label)?;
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

    let resized = (target_w, target_h) != (cur_w, cur_h);
    let final_img = if resized {
        working.resize_exact(target_w, target_h, FilterType::Lanczos3)
    } else {
        working
    };

    let (after_w, after_h) = final_img.dimensions();
    let after_est = estimate_tokens(opts.model, after_w, after_h)?;

    let (crop_x, crop_y) = crop_rect.map_or((0, 0), |r| (r.x, r.y));
    let coordinate_map = CoordinateMap {
        crop_x,
        crop_y,
        cropped_width: cur_w,
        cropped_height: cur_h,
        scale_x: after_w as f64 / cur_w as f64,
        scale_y: after_h as f64 / cur_h as f64,
    };

    let target_format = resolve_format(opts.format, src_format, output_hint);
    let format_changed = target_format != src_format;
    let changed = crop_rect.is_some() || resized || format_changed;

    let (out_bytes, out_format) = if !changed {
        (raw_bytes.to_vec(), src_format)
    } else {
        let encoded = encode_image(
            &final_img,
            target_format,
            opts.jpeg_quality,
            Path::new(label),
        )?;
        // Never emit a worse payload if token count didn't drop and bytes grew (unless format was explicitly requested).
        if after_est.tokens >= before_est.tokens
            && encoded.len() as u64 >= before_bytes
            && !format_changed
        {
            return Ok(OptimizedBytes {
                bytes: raw_bytes.to_vec(),
                format: src_format,
                media_type: format_to_mime(src_format),
                changed: false,
                before_width: before_w,
                before_height: before_h,
                after_width: before_w,
                after_height: before_h,
                crop_rect: None,
                coordinate_map: CoordinateMap {
                    crop_x: 0,
                    crop_y: 0,
                    cropped_width: before_w,
                    cropped_height: before_h,
                    scale_x: 1.0,
                    scale_y: 1.0,
                },
                before_tokens: before_est.tokens,
                after_tokens: before_est.tokens,
                before_bytes,
                after_bytes: before_bytes,
            });
        }
        (encoded, target_format)
    };

    let after_bytes = out_bytes.len() as u64;
    Ok(OptimizedBytes {
        bytes: out_bytes,
        format: out_format,
        media_type: format_to_mime(out_format),
        changed,
        before_width: before_w,
        before_height: before_h,
        after_width: after_w,
        after_height: after_h,
        crop_rect,
        coordinate_map,
        before_tokens: before_est.tokens,
        after_tokens: after_est.tokens,
        before_bytes,
        after_bytes,
    })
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

    let res = optimize_bytes(&raw_bytes, &input.display().to_string(), opts, output)?;

    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => default_output_path(input, res.format),
    };

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|source| PixelTokenError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(&out_path, &res.bytes).map_err(|source| PixelTokenError::Io {
        path: out_path.display().to_string(),
        source,
    })?;

    let tokens_saved = res.before_tokens.saturating_sub(res.after_tokens);
    let token_savings_pct = if res.before_tokens > 0 {
        ((tokens_saved as f64 / res.before_tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let byte_savings_pct = if res.before_bytes > 0 {
        (((res.before_bytes as f64 - res.after_bytes as f64) / res.before_bytes as f64) * 1000.0)
            .round()
            / 10.0
    } else {
        0.0
    };

    Ok(OptimizeReport {
        input_path: input.display().to_string(),
        output_path: out_path.display().to_string(),
        model: opts.model,
        before_width: res.before_width,
        before_height: res.before_height,
        after_width: res.after_width,
        after_height: res.after_height,
        crop_rect: res.crop_rect,
        coordinate_map: res.coordinate_map,
        before_tokens: res.before_tokens,
        after_tokens: res.after_tokens,
        tokens_saved,
        token_savings_pct,
        before_bytes: res.before_bytes,
        after_bytes: res.after_bytes,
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

    // For coarse tile-based models (OpenAI 512px, Gemini 2.5 768px), snap to a clean tile
    // boundary if the image is paying for mostly-empty overflow tiles (waste >= 20%).
    if est.tile_waste_pct >= 20.0 {
        if let Some(snap) = find_tile_snap(model, tw, th, est.tokens) {
            tw = snap.width;
            th = snap.height;
        }
    }

    Ok((tw.max(1), th.max(1)))
}

/// MIME media type string for an [`ImageFormat`].
pub const fn format_to_mime(fmt: ImageFormat) -> &'static str {
    match fmt {
        ImageFormat::Jpeg => "image/jpeg",
        ImageFormat::WebP => "image/webp",
        _ => "image/png",
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_map_round_trips_exact_screen_clicks() {
        let cmap = CoordinateMap {
            crop_x: 100,
            crop_y: 50,
            cropped_width: 1600,
            cropped_height: 800,
            scale_x: 0.5,
            scale_y: 0.5,
        };
        let (ox, oy) = cmap.to_original(400.0, 200.0);
        assert!((ox - 900.0).abs() < 1e-6);
        assert!((oy - 450.0).abs() < 1e-6);

        let (rx, ry) = cmap.from_original(ox, oy);
        assert!((rx - 400.0).abs() < 1e-6);
        assert!((ry - 200.0).abs() < 1e-6);
    }

    #[test]
    fn crop_and_resize_round_trips_across_aspect_ratios() {
        use image::{DynamicImage, Rgba, RgbaImage};

        // (width, height, border, model, budget)
        let cases = [
            (1920, 1080, 20, VisionModel::Claude, Some(1600)),
            (3840, 2160, 40, VisionModel::Claude, Some(1600)),
            (513, 513, 0, VisionModel::Openai, None),
            (2560, 1080, 16, VisionModel::Gpt63Astra, Some(1600)),
            (1080, 1920, 12, VisionModel::Claude, Some(1600)),
        ];

        for (w, h, border, model, budget) in cases {
            let mut img = RgbaImage::from_pixel(w, h, Rgba([13, 17, 23, 255]));
            // Fill interior with non-uniform content so border crop stops cleanly at `border`.
            for y in border..(h - border) {
                for x in border..(w - border) {
                    img.put_pixel(
                        x,
                        y,
                        Rgba([((x + 30) % 250) as u8, ((y + 60) % 250) as u8, 120, 255]),
                    );
                }
            }
            let mut buf = Cursor::new(Vec::new());
            DynamicImage::ImageRgba8(img)
                .write_to(&mut buf, ImageFormat::Png)
                .unwrap();

            let opts = OptimizeOptions {
                model,
                max_tokens: budget,
                crop_borders: border > 0,
                ..Default::default()
            };
            let res = optimize_bytes(&buf.into_inner(), "rt", &opts, None).unwrap();
            let cmap = res.coordinate_map;

            // Sample interior points; after integer quantization on the resized image,
            // error in original space is bounded by <= 1 px in resized space (<= 0.5/scale + 0.5 in orig).
            for frac in [0.2_f64, 0.5, 0.8] {
                let ox = border as f64 + (w - 2 * border) as f64 * frac;
                let oy = border as f64 + (h - 2 * border) as f64 * frac;
                let (opt_x, opt_y) = cmap.from_original(ox, oy);
                let (back_x, back_y) = cmap.to_original(opt_x, opt_y);
                assert!(
                    (back_x - ox).abs() < 1e-6 && (back_y - oy).abs() < 1e-6,
                    "exact float round-trip failed for {w}x{h}: ({ox},{oy}) -> ({back_x},{back_y})"
                );

                let (qx, qy) = (opt_x.round(), opt_y.round());
                let (qback_x, qback_y) = cmap.to_original(qx, qy);
                let max_err_x = (0.5 / cmap.scale_x) + 0.5;
                let max_err_y = (0.5 / cmap.scale_y) + 0.5;
                assert!(
                    (qback_x - ox).abs() <= max_err_x && (qback_y - oy).abs() <= max_err_y,
                    "quantized round-trip exceeded bound for {w}x{h}"
                );
            }
        }
    }
}
