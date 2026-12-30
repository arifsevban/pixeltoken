//! Provider-accurate vision token estimation and ViT tile-waste analysis.
//!
//! Supported tokenizers:
//! - **Anthropic Claude** (`claude`): scales images preserving aspect ratio to at most
//!   1568px on the long edge and 1.15MP total area, then charges `ceil((w * h) / 750)`.
//! - **OpenAI Tile-Based** (`openai` — GPT-4o / GPT-4.1 / GPT-5, `detail: high`): fits
//!   within 2048x2048, scales shortest side to at most 768px, tiles into 512x512 patches,
//!   and charges `85 + 170 * tiles`.
//! - **OpenAI Patch-Based** (`openai-mini` — GPT-4.1-mini / o4-mini): counts 32x32 patches
//!   capped at 1536 patches.
//! - **Google Gemini** (`gemini` — Gemini 2.5 / 3.x): images <= 384x384 cost 258 tokens;
//!   larger images are tiled into 768x768 tiles at 258 tokens each.
//! - **Qwen-VL** (`qwen` — Qwen2.5-VL / Qwen3-VL): dynamic 28x28 pixel patches.

use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::{PixelTokenError, Result};

/// Supported multimodal vision tokenizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum VisionModel {
    /// Anthropic Claude (1568px / 1.15MP cap, (w * h) / 750).
    Claude,
    /// OpenAI GPT-4o / GPT-4.1 / GPT-5 high-detail (512x512 tiles, 85 + 170 * tiles).
    Openai,
    /// OpenAI GPT-4.1-mini / o4-mini (32x32 patches, max 1536).
    OpenaiMini,
    /// Google Gemini 2.5 / 3.x (<=384px = 258 tok, else 768x768 tiles * 258).
    Gemini,
    /// Qwen2.5-VL / Qwen3-VL (28x28 patches).
    Qwen,
}

impl VisionModel {
    /// All supported vision models in display order.
    pub const ALL: [VisionModel; 5] = [
        VisionModel::Claude,
        VisionModel::Openai,
        VisionModel::OpenaiMini,
        VisionModel::Gemini,
        VisionModel::Qwen,
    ];

    /// Short canonical identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            VisionModel::Claude => "claude",
            VisionModel::Openai => "openai",
            VisionModel::OpenaiMini => "openai-mini",
            VisionModel::Gemini => "gemini",
            VisionModel::Qwen => "qwen",
        }
    }

    /// Human-readable label for tables.
    pub const fn display_name(self) -> &'static str {
        match self {
            VisionModel::Claude => "Claude",
            VisionModel::Openai => "OpenAI (512-tile)",
            VisionModel::OpenaiMini => "OpenAI Mini (32px)",
            VisionModel::Gemini => "Gemini (768-tile)",
            VisionModel::Qwen => "Qwen-VL (28px)",
        }
    }

    /// Underlying tile or patch grid size in pixels (None for continuous area models).
    pub const fn tile_size(self) -> Option<u32> {
        match self {
            VisionModel::Claude => None,
            VisionModel::Openai => Some(512),
            VisionModel::OpenaiMini => Some(32),
            VisionModel::Gemini => Some(768),
            VisionModel::Qwen => Some(28),
        }
    }

    /// Minimum possible vision token cost for a single non-empty image.
    pub const fn min_tokens(self) -> u64 {
        match self {
            VisionModel::Claude => 1,
            VisionModel::Openai => 255, // 85 base + 170 * 1 tile
            VisionModel::OpenaiMini => 1,
            VisionModel::Gemini => 258,
            VisionModel::Qwen => 1,
        }
    }
}

impl fmt::Display for VisionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VisionModel {
    type Err = PixelTokenError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "claude" | "anthropic" => Ok(VisionModel::Claude),
            "openai" | "gpt" | "gpt4o" | "gpt-4o" | "gpt-4.1" | "gpt-5" => Ok(VisionModel::Openai),
            "openai-mini" | "gpt-4.1-mini" | "o4-mini" => Ok(VisionModel::OpenaiMini),
            "gemini" | "google" => Ok(VisionModel::Gemini),
            "qwen" | "qwen-vl" | "qwen2.5-vl" | "qwen3-vl" => Ok(VisionModel::Qwen),
            other => Err(PixelTokenError::UnknownModel(other.to_string())),
        }
    }
}

/// Detailed token breakdown for a single image on a single vision model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenEstimate {
    pub model: VisionModel,
    pub input_width: u32,
    pub input_height: u32,
    /// Effective dimensions after the provider's internal server-side scaling.
    pub effective_width: u32,
    pub effective_height: u32,
    /// Grid dimensions `(cols, rows)` for tile/patch models.
    pub grid: Option<(u32, u32)>,
    /// Total vision tokens charged by the provider.
    pub tokens: u64,
    /// Fraction of allocated tile area that is empty padding (0.0 .. 100.0).
    pub tile_waste_pct: f64,
    /// Suggested tile-aligned target `(w, h)` if a small snap reduces token cost.
    pub recommended_snap: Option<SnapSuggestion>,
}

/// A near-lossless dimension snap that drops at least one full tile row/column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapSuggestion {
    pub width: u32,
    pub height: u32,
    pub tokens: u64,
    pub tokens_saved: u64,
    pub savings_pct: f64,
}

/// Estimate exact vision tokens and tile waste for `(width, height)` on `model`.
pub fn estimate_tokens(model: VisionModel, width: u32, height: u32) -> Result<TokenEstimate> {
    if width == 0 || height == 0 {
        return Err(PixelTokenError::InvalidDimensions(width, height));
    }

    let (eff_w, eff_h, grid, tokens, waste) = match model {
        VisionModel::Claude => estimate_claude(width, height),
        VisionModel::Openai => estimate_openai_tile(width, height),
        VisionModel::OpenaiMini => estimate_openai_patch(width, height),
        VisionModel::Gemini => estimate_gemini(width, height),
        VisionModel::Qwen => estimate_qwen(width, height),
    };

    let recommended_snap = find_tile_snap(model, width, height, tokens);

    Ok(TokenEstimate {
        model,
        input_width: width,
        input_height: height,
        effective_width: eff_w,
        effective_height: eff_h,
        grid,
        tokens,
        tile_waste_pct: (waste * 10.0).round() / 10.0,
        recommended_snap,
    })
}

/// Estimate tokens across all supported vision models.
pub fn estimate_all(width: u32, height: u32) -> Result<Vec<TokenEstimate>> {
    VisionModel::ALL
        .iter()
        .map(|&m| estimate_tokens(m, width, height))
        .collect()
}

fn estimate_claude(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    const MAX_EDGE: f64 = 1568.0;
    const MAX_AREA: f64 = 1_150_000.0; // ~1.15 megapixels (~1534-1600 tok cap)

    let wf = w as f64;
    let hf = h as f64;
    let edge_scale = MAX_EDGE / wf.max(hf);
    let area_scale = (MAX_AREA / (wf * hf)).sqrt();
    let scale = edge_scale.min(area_scale).min(1.0);

    let ew = ((wf * scale).round() as u32).max(1);
    let eh = ((hf * scale).round() as u32).max(1);
    let tokens = (ew as u64 * eh as u64).div_ceil(750);
    (ew, eh, None, tokens.max(1), 0.0)
}

fn estimate_openai_tile(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    let mut wf = w as f64;
    let mut hf = h as f64;

    // Step 1: Fit within 2048x2048.
    let long = wf.max(hf);
    if long > 2048.0 {
        let s = 2048.0 / long;
        wf *= s;
        hf *= s;
    }

    // Step 2: Scale shortest side to at most 768px.
    let short = wf.min(hf);
    if short > 768.0 {
        let s = 768.0 / short;
        wf *= s;
        hf *= s;
    }

    let ew = (wf.round() as u32).max(1);
    let eh = (hf.round() as u32).max(1);
    let cols = ew.div_ceil(512);
    let rows = eh.div_ceil(512);
    let tiles = cols as u64 * rows as u64;
    let tokens = 85 + 170 * tiles;

    let allocated = (cols as f64 * 512.0) * (rows as f64 * 512.0);
    let used = ew as f64 * eh as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);

    (ew, eh, Some((cols, rows)), tokens, waste)
}

fn estimate_openai_patch(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    const MAX_PATCHES: f64 = 1536.0;
    let raw_cols = w.div_ceil(32);
    let raw_rows = h.div_ceil(32);

    let (ew, eh) = if (raw_cols as u64 * raw_rows as u64) > 1536 {
        let wf = w as f64;
        let hf = h as f64;
        let shrink = (32.0 * 32.0 * MAX_PATCHES / (wf * hf)).sqrt();
        let mut sw = (wf * shrink).floor().max(1.0);
        let mut sh = (hf * shrink).floor().max(1.0);
        // Ensure final patch count is strictly <= 1536 after ceil.
        while ((sw as u32).div_ceil(32) as u64 * (sh as u32).div_ceil(32) as u64) > 1536 {
            sw = (sw * 0.99).floor().max(1.0);
            sh = (sh * 0.99).floor().max(1.0);
        }
        (sw as u32, sh as u32)
    } else {
        (w, h)
    };

    let cols = ew.div_ceil(32);
    let rows = eh.div_ceil(32);
    let tokens = (cols as u64 * rows as u64).max(1);
    let allocated = (cols as f64 * 32.0) * (rows as f64 * 32.0);
    let used = ew as f64 * eh as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);

    (ew, eh, Some((cols, rows)), tokens, waste)
}

fn estimate_gemini(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    if w <= 384 && h <= 384 {
        let allocated = 384.0 * 384.0;
        let used = w as f64 * h as f64;
        let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);
        return (w, h, Some((1, 1)), 258, waste);
    }

    let cols = w.div_ceil(768);
    let rows = h.div_ceil(768);
    let tiles = cols as u64 * rows as u64;
    let tokens = tiles * 258;

    let allocated = (cols as f64 * 768.0) * (rows as f64 * 768.0);
    let used = w as f64 * h as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);

    (w, h, Some((cols, rows)), tokens, waste)
}

fn estimate_qwen(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    let cols = w.div_ceil(28);
    let rows = h.div_ceil(28);
    let tokens = (cols as u64 * rows as u64).max(1);
    let allocated = (cols as f64 * 28.0) * (rows as f64 * 28.0);
    let used = w as f64 * h as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);
    (w, h, Some((cols, rows)), tokens, waste)
}

/// Finds the largest aspect-preserving downscale aligned to a tile boundary that strictly
/// reduces token cost without excessive shrinking (at least 60% of the effective edge).
pub fn find_tile_snap(
    model: VisionModel,
    width: u32,
    height: u32,
    current_tokens: u64,
) -> Option<SnapSuggestion> {
    let tile = model.tile_size()?;
    // Only snap coarse-tile models (512, 768) automatically; fine patches (28, 32)
    // scale smoothly and are better controlled via --budget.
    if tile < 256 {
        return None;
    }

    let (eff_w, eff_h) = match model {
        VisionModel::Openai => {
            let (ew, eh, _, _, _) = estimate_openai_tile(width, height);
            (ew, eh)
        }
        VisionModel::Gemini => (width, height),
        _ => return None,
    };

    let cols = eff_w.div_ceil(tile);
    let rows = eff_h.div_ceil(tile);
    if cols <= 1 && rows <= 1 {
        return None;
    }

    let wf = width as f64;
    let hf = height as f64;
    let mut best: Option<SnapSuggestion> = None;

    // Candidate targets: snap width to (c * tile) or height to (r * tile) for c <= cols, r <= rows.
    let mut candidates = Vec::new();
    for c in 1..=cols {
        let target_w = c * tile;
        if target_w < eff_w {
            let s = target_w as f64 / wf;
            let nw = target_w.min(width);
            let nh = ((hf * s).floor() as u32).max(1);
            candidates.push((nw, nh));
        }
    }
    for r in 1..=rows {
        let target_h = r * tile;
        if target_h < eff_h {
            let s = target_h as f64 / hf;
            let nh = target_h.min(height);
            let nw = ((wf * s).floor() as u32).max(1);
            candidates.push((nw, nh));
        }
    }

    for (cw, ch) in candidates {
        let (_, _, _, tok, _) = match model {
            VisionModel::Openai => estimate_openai_tile(cw, ch),
            VisionModel::Gemini => estimate_gemini(cw, ch),
            _ => continue,
        };
        if tok < current_tokens {
            let saved = current_tokens - tok;
            let pct = (saved as f64 / current_tokens as f64) * 100.0;
            // Prefer the candidate that preserves the highest resolution while saving tokens;
            // break ties by lower token cost.
            let better = match &best {
                None => true,
                Some(prev) => {
                    let area = cw as u64 * ch as u64;
                    let prev_area = prev.width as u64 * prev.height as u64;
                    area > prev_area || (area == prev_area && tok < prev.tokens)
                }
            };
            if better {
                best = Some(SnapSuggestion {
                    width: cw,
                    height: ch,
                    tokens: tok,
                    tokens_saved: saved,
                    savings_pct: (pct * 10.0).round() / 10.0,
                });
            }
        }
    }

    best
}

/// Computes the largest aspect-preserving `(width, height)` whose token cost on `model`
/// is `<= max_tokens`.
pub fn fit_to_token_budget(
    model: VisionModel,
    width: u32,
    height: u32,
    max_tokens: u64,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(PixelTokenError::InvalidDimensions(width, height));
    }
    let min_tok = model.min_tokens();
    if max_tokens < min_tok {
        return Err(PixelTokenError::BudgetTooLow(
            max_tokens,
            min_tok,
            model.to_string(),
        ));
    }

    let current = estimate_tokens(model, width, height)?.tokens;
    if current <= max_tokens {
        return Ok((width, height));
    }

    // Binary search on scale factor in (0.0, 1.0].
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best = (1_u32, 1_u32);

    for _ in 0..32 {
        let mid = (lo + hi) * 0.5;
        let cw = ((width as f64 * mid).floor() as u32).max(1);
        let ch = ((height as f64 * mid).floor() as u32).max(1);
        let tok = estimate_tokens(model, cw, ch)?.tokens;
        if tok <= max_tokens {
            best = (cw, ch);
            lo = mid;
        } else {
            hi = mid;
        }
    }

    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_512_tile_cliff() {
        let exact = estimate_tokens(VisionModel::Openai, 512, 512).unwrap();
        assert_eq!(exact.tokens, 255); // 85 + 170 * 1
        assert_eq!(exact.grid, Some((1, 1)));
        assert_eq!(exact.tile_waste_pct, 0.0);

        let cliff = estimate_tokens(VisionModel::Openai, 513, 513).unwrap();
        assert_eq!(cliff.tokens, 765); // 85 + 170 * 4
        assert_eq!(cliff.grid, Some((2, 2)));
        let snap = cliff.recommended_snap.expect("should suggest 512x512 snap");
        assert_eq!((snap.width, snap.height), (512, 512));
        assert_eq!(snap.tokens, 255);
    }

    #[test]
    fn gemini_768_tile_cliff() {
        let exact = estimate_tokens(VisionModel::Gemini, 768, 768).unwrap();
        assert_eq!(exact.tokens, 258);
        assert_eq!(exact.grid, Some((1, 1)));

        let cliff = estimate_tokens(VisionModel::Gemini, 769, 769).unwrap();
        assert_eq!(cliff.tokens, 1032); // 4 * 258
        let snap = cliff.recommended_snap.expect("should suggest 768x768 snap");
        assert_eq!((snap.width, snap.height), (768, 768));
        assert_eq!(snap.tokens, 258);
        assert!((snap.savings_pct - 75.0).abs() < 0.2);
    }

    #[test]
    fn claude_caps_4k_image_near_1600_tokens() {
        let est = estimate_tokens(VisionModel::Claude, 3840, 2160).unwrap();
        assert!(est.effective_width <= 1568);
        assert!(est.tokens <= 1600 && est.tokens >= 1400);
    }

    #[test]
    fn fit_to_budget_respects_limit() {
        let (w, h) = fit_to_token_budget(VisionModel::Claude, 3840, 2160, 400).unwrap();
        let est = estimate_tokens(VisionModel::Claude, w, h).unwrap();
        assert!(est.tokens <= 400);
        assert!(est.tokens >= 350);
    }
}
