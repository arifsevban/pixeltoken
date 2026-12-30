//! Smart dead-border / uniform UI margin cropping.
//!
//! Screenshots and rendered documents frequently contain wide uniform margins (empty browser
//! gutters, solid dark/light window frames, PDF page margins) that consume vision tokens without
//! adding semantic content. This module trims uniform outer borders while keeping a configurable
//! safety margin so text and UI edges are never clipped.

use image::{DynamicImage, GenericImageView, Rgba};
use serde::{Deserialize, Serialize};

/// Configuration for uniform border trimming.
#[derive(Debug, Clone, Copy)]
pub struct CropConfig {
    /// Maximum per-channel RGB difference from the edge background color still considered uniform.
    pub tolerance: u8,
    /// Pixels of padding preserved around detected content so characters/borders are never clipped.
    pub padding: u32,
    /// Minimum fraction of pixels in a row/column that must be uniform to treat the line as border.
    pub uniformity_ratio: f64,
}

impl Default for CropConfig {
    fn default() -> Self {
        Self {
            tolerance: 10,
            padding: 8,
            // Strict by default: never discard a row/column containing even a single non-border pixel.
            uniformity_ratio: 1.0,
        }
    }
}

/// Crop bounding box applied to an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Detects uniform outer borders and returns the cropped image along with the crop rectangle.
/// If no meaningful border is detected (or the image is entirely uniform), the original image is
/// returned unchanged.
pub fn trim_dead_borders(img: &DynamicImage, cfg: CropConfig) -> (DynamicImage, Option<CropRect>) {
    let (w, h) = img.dimensions();
    if w < 16 || h < 16 {
        return (img.clone(), None);
    }

    let rgba = img.to_rgba8();

    // Sample the 4 corners and pick the median/dominant corner color as border reference.
    let corners = [
        *rgba.get_pixel(0, 0),
        *rgba.get_pixel(w - 1, 0),
        *rgba.get_pixel(0, h - 1),
        *rgba.get_pixel(w - 1, h - 1),
    ];

    let bg = dominant_corner(&corners, cfg.tolerance);
    let max_non_bg_row = ((w as f64) * (1.0 - cfg.uniformity_ratio)).floor() as usize;
    let max_non_bg_col = ((h as f64) * (1.0 - cfg.uniformity_ratio)).floor() as usize;

    let mut top = 0_u32;
    while top < h && is_uniform_row(&rgba, top, w, bg, cfg.tolerance, max_non_bg_row) {
        top += 1;
    }
    if top >= h {
        // Entire image is uniform; don't collapse it to empty.
        return (img.clone(), None);
    }

    let mut bottom = h - 1;
    while bottom > top && is_uniform_row(&rgba, bottom, w, bg, cfg.tolerance, max_non_bg_row) {
        bottom -= 1;
    }

    let mut left = 0_u32;
    while left < w && is_uniform_col(&rgba, left, top, bottom, bg, cfg.tolerance, max_non_bg_col) {
        left += 1;
    }

    let mut right = w - 1;
    while right > left
        && is_uniform_col(&rgba, right, top, bottom, bg, cfg.tolerance, max_non_bg_col)
    {
        right -= 1;
    }

    // Re-apply safety padding without exceeding image bounds.
    let x0 = left.saturating_sub(cfg.padding);
    let y0 = top.saturating_sub(cfg.padding);
    let x1 = (right + cfg.padding).min(w - 1);
    let y1 = (bottom + cfg.padding).min(h - 1);

    let cw = x1 - x0 + 1;
    let ch = y1 - y0 + 1;

    // Only crop if we actually remove meaningful dead area (>= 4% pixel reduction).
    let orig_area = w as u64 * h as u64;
    let crop_area = cw as u64 * ch as u64;
    if crop_area * 100 >= orig_area * 96 || cw < 16 || ch < 16 {
        return (img.clone(), None);
    }

    let rect = CropRect {
        x: x0,
        y: y0,
        width: cw,
        height: ch,
    };
    (
        img.crop_imm(rect.x, rect.y, rect.width, rect.height),
        Some(rect),
    )
}

fn pixel_close(a: Rgba<u8>, b: Rgba<u8>, tol: u8) -> bool {
    a[0].abs_diff(b[0]) <= tol
        && a[1].abs_diff(b[1]) <= tol
        && a[2].abs_diff(b[2]) <= tol
        && a[3].abs_diff(b[3]) <= tol
}

fn dominant_corner(corners: &[Rgba<u8>; 4], tol: u8) -> Rgba<u8> {
    let mut best = corners[0];
    let mut best_count = 0;
    for &c in corners {
        let count = corners
            .iter()
            .filter(|&&other| pixel_close(c, other, tol))
            .count();
        if count > best_count {
            best_count = count;
            best = c;
        }
    }
    best
}

fn is_uniform_row(
    rgba: &image::RgbaImage,
    y: u32,
    w: u32,
    bg: Rgba<u8>,
    tol: u8,
    max_diff: usize,
) -> bool {
    let mut diff = 0;
    for x in 0..w {
        if !pixel_close(*rgba.get_pixel(x, y), bg, tol) {
            diff += 1;
            if diff > max_diff {
                return false;
            }
        }
    }
    true
}

fn is_uniform_col(
    rgba: &image::RgbaImage,
    x: u32,
    y0: u32,
    y1: u32,
    bg: Rgba<u8>,
    tol: u8,
    max_diff: usize,
) -> bool {
    let mut diff = 0;
    for y in y0..=y1 {
        if !pixel_close(*rgba.get_pixel(x, y), bg, tol) {
            diff += 1;
            if diff > max_diff {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;

    #[test]
    fn trims_solid_margins_and_keeps_padding() {
        let mut img = RgbaImage::from_pixel(400, 300, Rgba([18, 18, 18, 255]));
        for y in 100..200 {
            for x in 120..280 {
                img.put_pixel(x, y, Rgba([240, 240, 240, 255]));
            }
        }
        let dyn_img = DynamicImage::ImageRgba8(img);
        let (cropped, rect) = trim_dead_borders(&dyn_img, CropConfig::default());
        let rect = rect.expect("expected solid border to be trimmed");
        assert_eq!(rect.width, 160 + 16);
        assert_eq!(rect.height, 100 + 16);
        assert_eq!(cropped.dimensions(), (rect.width, rect.height));
    }

    #[test]
    fn leaves_uniform_image_untouched() {
        let img =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(200, 200, Rgba([255, 255, 255, 255])));
        let (out, rect) = trim_dead_borders(&img, CropConfig::default());
        assert!(rect.is_none());
        assert_eq!(out.dimensions(), (200, 200));
    }
}
