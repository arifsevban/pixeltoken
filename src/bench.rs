//! Reproducible directory benchmark runner for measuring vision token and cost savings.

use std::fs;
use std::path::{Path, PathBuf};

use image::GenericImageView;
use serde::{Deserialize, Serialize};

use crate::crop::{trim_dead_borders, CropConfig};
use crate::model::{estimate_tokens, VisionModel};
use crate::optimize::compute_target_dimensions;
use crate::{PixelTokenError, Result};

/// Per-image benchmark row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRow {
    pub file: String,
    pub before_dims: String,
    pub after_dims: String,
    pub cropped: bool,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub saved_tokens: u64,
    pub saved_pct: f64,
}

/// Aggregated benchmark summary across a directory of images.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSummary {
    pub model: VisionModel,
    pub files: usize,
    pub total_before_tokens: u64,
    pub total_after_tokens: u64,
    pub total_saved_tokens: u64,
    pub total_saved_pct: f64,
    /// Fraction (`0.0..=1.0`) of tokens assumed served from prompt cache.
    pub cache_ratio: f64,
    /// Estimated uncached USD savings scaled per 1,000 images.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncached_saved_usd_per_1k: Option<f64>,
    /// Estimated cache-read USD savings scaled per 1,000 images.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_saved_usd_per_1k: Option<f64>,
    /// Estimated blended USD savings scaled per 1,000 images using `cache_ratio`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blended_saved_usd_per_1k: Option<f64>,
    pub rows: Vec<BenchRow>,
}

/// Scans `dir` (non-recursively) for PNG/JPEG/WebP images and simulates optimization savings
/// without mutating files on disk.
pub fn benchmark_dir(
    dir: &Path,
    model: VisionModel,
    max_tokens: Option<u64>,
    crop_borders: bool,
) -> Result<BenchSummary> {
    benchmark_dir_with_cache(dir, model, max_tokens, crop_borders, 0.0)
}

/// Same as [`benchmark_dir`], additionally computing cache-adjusted USD savings per 1,000 images.
pub fn benchmark_dir_with_cache(
    dir: &Path,
    model: VisionModel,
    max_tokens: Option<u64>,
    crop_borders: bool,
    cache_ratio: f64,
) -> Result<BenchSummary> {
    let entries = fs::read_dir(dir).map_err(|source| PixelTokenError::Io {
        path: dir.display().to_string(),
        source,
    })?;

    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_supported_image(p))
        .collect();
    paths.sort();

    let mut rows = Vec::new();
    let mut total_before = 0_u64;
    let mut total_after = 0_u64;

    for path in paths {
        let img = crate::io::open_with_orientation(&path)?;
        let (bw, bh) = img.dimensions();
        let before = estimate_tokens(model, bw, bh)?;

        let (working, rect) = if crop_borders {
            trim_dead_borders(&img, CropConfig::default())
        } else {
            (img, None)
        };
        let (cw, ch) = working.dimensions();
        let (aw, ah) = compute_target_dimensions(model, cw, ch, max_tokens)?;
        let after = estimate_tokens(model, aw, ah)?;

        let saved = before.tokens.saturating_sub(after.tokens);
        let pct = if before.tokens > 0 {
            ((saved as f64 / before.tokens as f64) * 1000.0).round() / 10.0
        } else {
            0.0
        };

        total_before += before.tokens;
        total_after += after.tokens;

        rows.push(BenchRow {
            file: path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image")
                .to_string(),
            before_dims: format!("{bw}x{bh}"),
            after_dims: format!("{aw}x{ah}"),
            cropped: rect.is_some(),
            before_tokens: before.tokens,
            after_tokens: after.tokens,
            saved_tokens: saved,
            saved_pct: pct,
        });
    }

    let ratio = cache_ratio.clamp(0.0, 1.0);
    let total_saved = total_before.saturating_sub(total_after);
    let total_saved_pct = if total_before > 0 {
        ((total_saved as f64 / total_before as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let scale_1k = if rows.is_empty() {
        0.0
    } else {
        1000.0 / rows.len() as f64
    };
    let round2 = |v: f64| (v * 100.0).round() / 100.0;

    let uncached_saved_usd_per_1k = model
        .cost_usd(total_saved)
        .map(|usd| round2(usd * scale_1k));
    let cache_read_saved_usd_per_1k = model
        .cache_read_cost_usd(total_saved)
        .map(|usd| round2(usd * scale_1k));
    let blended_saved_usd_per_1k = model
        .blended_cost_usd(total_saved, ratio)
        .map(|usd| round2(usd * scale_1k));

    Ok(BenchSummary {
        model,
        files: rows.len(),
        total_before_tokens: total_before,
        total_after_tokens: total_after,
        total_saved_tokens: total_saved,
        total_saved_pct,
        cache_ratio: ratio,
        uncached_saved_usd_per_1k,
        cache_read_saved_usd_per_1k,
        blended_saved_usd_per_1k,
        rows,
    })
}

fn is_supported_image(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp")
    )
}
