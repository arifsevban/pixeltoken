//! Provider-accurate vision token estimation and ViT tile-waste analysis.
//!
//! Supported tokenizers (checked December 2026):
//! - **Anthropic Claude Opus 5.6 / 4.7+** (`claude`): 28x28 pixel patches
//!   (`ceil(w/28) * ceil(h/28)`), max long edge 2576px and max 4,784 visual tokens
//!   (e.g. `1920x1080` -> `69x39 = 2,691` tokens).
//! - **Anthropic Claude Standard** (`claude-legacy` — earlier models / Haiku): 28x28 pixel patches,
//!   max long edge 1568px and max 1,568 visual tokens (e.g. `1920x1080` -> `1454x816` -> `1,560`).
//! - **OpenAI GPT-6.3 Astra** (`gpt-6.3-astra`): 32x32 pixel patches multiplied by `1.2`
//!   (`high` detail capped at 2,500 patches / ~3,000 tokens; e.g. `1024x1024` -> `1,229` tokens,
//!   `2048x2048` -> `1600x1600` -> `3,000` tokens).
//! - **OpenAI Tile-Based** (`openai` — GPT-4o / GPT-4.1 / GPT-5.1, `detail: high`): fits within
//!   2048x2048, scales shortest side to at most 768px, tiles into 512x512 patches, and charges
//!   `85 + 170 * tiles`.
//! - **OpenAI Patch-Based** (`openai-patch` — GPT-4.1-mini / o4-mini): counts 32x32 patches
//!   capped at 1,536 base image tokens (model multipliers apply at billing time).
//! - **Google Gemini 4 Neon / Gemini 3+** (`gemini`): token cost is controlled by the API's
//!   `media_resolution` setting rather than image dimensions (`LOW = 280`, `MEDIUM = 560`,
//!   `HIGH = 1,120` default, `ULTRA_HIGH = 2,240`). Resizing the image does not change the bill.
//! - **Google Gemini 2.5** (`gemini-2.5`): images `<= 384x384` cost 258 tokens; larger images are
//!   tiled into 768x768 tiles at 258 tokens each.
//! - **Qwen-VL** (`qwen` — Qwen2.5-VL / Qwen3-VL): dynamic 28x28 pixel patches.

use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::{PixelTokenError, Result};

/// Minimum fraction of the effective dimension preserved by automatic tile snapping.
pub const MIN_SNAP_SCALE: f64 = 0.60;

/// Supported multimodal vision tokenizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum VisionModel {
    /// Anthropic Claude Opus 5.6 / 4.7+ high-res tier (28x28 patches, 2576px / 4,784 tok cap).
    #[value(alias = "opus-5.6", alias = "claude-opus-5.6")]
    Claude,
    /// Anthropic Claude standard / legacy tier (28x28 patches, 1568px / 1,568 tok cap).
    ClaudeLegacy,
    /// OpenAI GPT-6.3 Astra (32x32 patches * 1.2, high detail capped at 2,500 patches / 3,000 tok).
    #[value(name = "gpt-6.3-astra", alias = "astra", alias = "openai-astra")]
    #[serde(rename = "gpt-6.3-astra")]
    Gpt63Astra,
    /// OpenAI GPT-4o / GPT-4.1 / GPT-5.1 high-detail (512x512 tiles, 85 + 170 * tiles).
    Openai,
    /// OpenAI 32x32 patch-based models (max 1,536 base patches).
    #[value(alias = "openai-mini")]
    OpenaiPatch,
    /// Google Gemini 4 Neon / Gemini 3+ (fixed media_resolution; default HIGH = 1,120 tokens).
    #[value(alias = "gemini-4-neon", alias = "neon")]
    Gemini,
    /// Google Gemini 2.5 (<=384px = 258 tok, else 768x768 tiles * 258).
    #[value(name = "gemini-2.5", alias = "gemini25")]
    #[serde(rename = "gemini-2.5")]
    Gemini25,
    /// Qwen2.5-VL / Qwen3-VL (28x28 patches).
    Qwen,
}

impl VisionModel {
    /// All supported vision models in display order.
    pub const ALL: [VisionModel; 8] = [
        VisionModel::Claude,
        VisionModel::ClaudeLegacy,
        VisionModel::Gpt63Astra,
        VisionModel::Openai,
        VisionModel::OpenaiPatch,
        VisionModel::Gemini,
        VisionModel::Gemini25,
        VisionModel::Qwen,
    ];

    /// Short canonical identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            VisionModel::Claude => "claude",
            VisionModel::ClaudeLegacy => "claude-legacy",
            VisionModel::Gpt63Astra => "gpt-6.3-astra",
            VisionModel::Openai => "openai",
            VisionModel::OpenaiPatch => "openai-patch",
            VisionModel::Gemini => "gemini",
            VisionModel::Gemini25 => "gemini-2.5",
            VisionModel::Qwen => "qwen",
        }
    }

    /// Human-readable label for tables.
    pub const fn display_name(self) -> &'static str {
        match self {
            VisionModel::Claude => "Claude Opus 5.6",
            VisionModel::ClaudeLegacy => "Claude Legacy",
            VisionModel::Gpt63Astra => "GPT-6.3 Astra",
            VisionModel::Openai => "OpenAI (512-tile)",
            VisionModel::OpenaiPatch => "OpenAI (32px)",
            VisionModel::Gemini => "Gemini 4 Neon",
            VisionModel::Gemini25 => "Gemini 2.5 (768)",
            VisionModel::Qwen => "Qwen-VL (28px)",
        }
    }

    /// Underlying tile or patch grid size in pixels (`None` for fixed-cost models).
    pub const fn tile_size(self) -> Option<u32> {
        match self {
            VisionModel::Claude | VisionModel::ClaudeLegacy | VisionModel::Qwen => Some(28),
            VisionModel::Gpt63Astra | VisionModel::OpenaiPatch => Some(32),
            VisionModel::Openai => Some(512),
            VisionModel::Gemini => None,
            VisionModel::Gemini25 => Some(768),
        }
    }

    /// Minimum possible vision token cost for a single non-empty image.
    pub const fn min_tokens(self) -> u64 {
        match self {
            VisionModel::Claude | VisionModel::ClaudeLegacy => 1,
            VisionModel::Gpt63Astra => 2, // ceil(1 * 1.2)
            VisionModel::Openai => 255,   // 85 base + 170 * 1 tile
            VisionModel::OpenaiPatch => 1,
            VisionModel::Gemini => 1120, // default HIGH media_resolution
            VisionModel::Gemini25 => 258,
            VisionModel::Qwen => 1,
        }
    }

    /// Whether resizing an image changes its token count on this model.
    pub const fn scales_with_dimensions(self) -> bool {
        !matches!(self, VisionModel::Gemini)
    }

    /// Reference standard input token price in USD per 1M tokens (checked December 2026).
    /// Returns `None` for model families where pricing depends on self-hosting or tier.
    pub const fn input_usd_per_million(self) -> Option<f64> {
        match self {
            VisionModel::Claude => Some(4.0),       // Claude Opus 5.6
            VisionModel::ClaudeLegacy => Some(3.0), // Standard tier reference
            VisionModel::Gpt63Astra => Some(8.0),   // Standard <=272K context ($16 above 272K)
            VisionModel::Openai => Some(2.5),       // GPT-4o / 4.1 tile reference
            VisionModel::OpenaiPatch => None,
            VisionModel::Gemini => Some(3.0), // Gemini 4 Neon
            VisionModel::Gemini25 => Some(1.25),
            VisionModel::Qwen => None,
        }
    }

    /// Reference cache-read input token price in USD per 1M tokens (checked December 2026).
    /// Opus 5.6 cache-read: $0.20/1M; Gemini 4 Neon cache-read: $0.15/1M; OpenAI ~0.5x standard.
    pub const fn cache_read_usd_per_million(self) -> Option<f64> {
        match self {
            VisionModel::Claude => Some(0.20),       // Claude Opus 5.6
            VisionModel::ClaudeLegacy => Some(0.30), // 0.1x of $3.00 reference
            VisionModel::Gpt63Astra => Some(4.00),   // 0.5x of $8.00
            VisionModel::Openai => Some(1.25),       // 0.5x of $2.50
            VisionModel::OpenaiPatch => None,
            VisionModel::Gemini => Some(0.15),     // Gemini 4 Neon
            VisionModel::Gemini25 => Some(0.3125), // 0.25x of $1.25 reference
            VisionModel::Qwen => None,
        }
    }

    /// Estimated uncached input cost in USD for `tokens` on this model.
    pub fn cost_usd(self, tokens: u64) -> Option<f64> {
        self.input_usd_per_million()
            .map(|rate| (tokens as f64) * rate / 1_000_000.0)
    }

    /// Estimated cache-read input cost in USD for `tokens` on this model.
    pub fn cache_read_cost_usd(self, tokens: u64) -> Option<f64> {
        self.cache_read_usd_per_million()
            .map(|rate| (tokens as f64) * rate / 1_000_000.0)
    }

    /// Estimated blended input cost in USD where `cache_ratio` (`0.0..=1.0`) of input tokens
    /// are served from prompt cache and the remainder are billed as uncached input.
    pub fn blended_cost_usd(self, tokens: u64, cache_ratio: f64) -> Option<f64> {
        let ratio = cache_ratio.clamp(0.0, 1.0);
        let uncached = self.cost_usd(tokens)?;
        let cached = self.cache_read_cost_usd(tokens)?;
        Some(uncached * (1.0 - ratio) + cached * ratio)
    }

    /// Infers the matching vision tokenizer from a raw API `model` string
    /// (e.g. `"claude-opus-5-6"`, `"claude-sonnet-5-6"`, `"gpt-5"`, `"gpt-5.1"`,
    /// `"gpt-6.3-astra"`, `"gpt-4o-2024-11-20"`, `"gemini-4-neon"`).
    pub fn from_api_model_id(api_model: &str, fallback: VisionModel) -> Self {
        let m = api_model.trim().to_ascii_lowercase();
        if m.contains("claude") {
            if m.contains("haiku")
                || m.contains("3-5")
                || m.contains("3.5")
                || m.contains("3-7")
                || m.contains("4-5")
                || m.contains("4-6")
                || m.contains("4.5")
                || m.contains("4.6")
            {
                return VisionModel::ClaudeLegacy;
            }
            return VisionModel::Claude;
        }
        if m.contains("astra") || m.contains("gpt-6") {
            return VisionModel::Gpt63Astra;
        }
        // Check 32px patch-based OpenAI models before broader family prefixes.
        if m.contains("gpt-4.1-mini")
            || m.contains("gpt-4.1-nano")
            || m.contains("o4-mini")
            || m.contains("gpt-5-mini")
            || m.contains("gpt-5-nano")
        {
            return VisionModel::OpenaiPatch;
        }
        // GPT-5.1 uses the 512-tile tokenizer; base GPT-5 uses 32px patches (aligned with FromStr).
        if m.contains("gpt-5.1") || m.contains("gpt-5-1") {
            return VisionModel::Openai;
        }
        if m.contains("gpt-5") {
            return VisionModel::OpenaiPatch;
        }
        if m.contains("gpt-4") || m.starts_with("o1") || m.starts_with("o3") {
            return VisionModel::Openai;
        }
        if m.contains("gemini-2.5") || m.contains("gemini-2.0") {
            return VisionModel::Gemini25;
        }
        if m.contains("gemini") {
            return VisionModel::Gemini;
        }
        if m.contains("qwen") {
            return VisionModel::Qwen;
        }
        fallback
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
            "claude" | "anthropic" | "claude-4.7" | "claude-5" | "opus-5.6" | "claude-opus-5.6"
            | "claude-opus-5-6" | "sonnet-5.6" | "claude-sonnet-5.6" | "claude-sonnet-5-6" => {
                Ok(VisionModel::Claude)
            }
            "claude-legacy" | "claude-standard" | "claude-haiku" => Ok(VisionModel::ClaudeLegacy),
            "gpt-6.3-astra" | "gpt-6-astra" | "gpt-6.3" | "astra" | "openai-astra" => {
                Ok(VisionModel::Gpt63Astra)
            }
            "openai" | "gpt" | "gpt4o" | "gpt-4o" | "gpt-4.1" | "gpt-5.1" => {
                Ok(VisionModel::Openai)
            }
            "openai-patch" | "openai-mini" | "gpt-4.1-mini" | "gpt-4.1-nano" | "gpt-5"
            | "gpt-5-mini" | "gpt-5-nano" | "o4-mini" => Ok(VisionModel::OpenaiPatch),
            "gemini" | "gemini-4" | "gemini-4-neon" | "neon" | "gemini-3" | "google" => {
                Ok(VisionModel::Gemini)
            }
            "gemini-2.5" | "gemini2.5" | "gemini25" => Ok(VisionModel::Gemini25),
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
    /// Fraction of allocated tile/patch area that is empty padding (0.0 .. 100.0).
    pub tile_waste_pct: f64,
    /// Suggested tile-aligned downscale target `(w, h)` when it drops at least one tile while
    /// preserving at least [`MIN_SNAP_SCALE`] of each dimension.
    pub recommended_snap: Option<SnapSuggestion>,
    /// Optional caveat (e.g. fixed `media_resolution` billing on Gemini 4 Neon / 3+).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// A dimension snap that drops at least one full tile row/column (note: downscaling reduces
/// fine detail such as small UI text).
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

    let (eff_w, eff_h, grid, tokens, waste, note) = match model {
        VisionModel::Claude => {
            let (ew, eh, g, t, w) = estimate_claude_patches(width, height, 2576, 4784);
            (ew, eh, g, t, w, None)
        }
        VisionModel::ClaudeLegacy => {
            let (ew, eh, g, t, w) = estimate_claude_patches(width, height, 1568, 1568);
            (ew, eh, g, t, w, None)
        }
        VisionModel::Gpt63Astra => {
            let (ew, eh, g, t, w) = estimate_openai_patch_scaled(width, height, 2500, 1.2);
            (
                ew,
                eh,
                g,
                t,
                w,
                Some("high detail (32px × 1.2, max 2500 patches)".to_string()),
            )
        }
        VisionModel::Openai => {
            let (ew, eh, g, t, w) = estimate_openai_tile(width, height);
            (ew, eh, g, t, w, None)
        }
        VisionModel::OpenaiPatch => {
            let (ew, eh, g, t, w) = estimate_openai_patch_scaled(width, height, 1536, 1.0);
            (
                ew,
                eh,
                g,
                t,
                w,
                Some("base patches (mini/nano multipliers apply)".to_string()),
            )
        }
        VisionModel::Gemini => (
            width,
            height,
            None,
            1120,
            0.0,
            Some("fixed media_resolution (LOW=280, MED=560, HIGH=1120, ULTRA=2240)".to_string()),
        ),
        VisionModel::Gemini25 => {
            let (ew, eh, g, t, w) = estimate_gemini_25(width, height);
            (ew, eh, g, t, w, None)
        }
        VisionModel::Qwen => {
            let (ew, eh, g, t, w) = estimate_qwen(width, height);
            (ew, eh, g, t, w, None)
        }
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
        note,
    })
}

/// Estimate tokens across all supported vision models.
pub fn estimate_all(width: u32, height: u32) -> Result<Vec<TokenEstimate>> {
    VisionModel::ALL
        .iter()
        .map(|&m| estimate_tokens(m, width, height))
        .collect()
}

/// Anthropic Claude 28x28 patch tokenizer.
/// Scales preserving aspect ratio until `max(w, h) <= max_edge` and
/// `ceil(w/28) * ceil(h/28) <= max_tokens`.
fn estimate_claude_patches(
    w: u32,
    h: u32,
    max_edge: u32,
    max_tokens: u64,
) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    const PATCH: u32 = 28;
    let mut ew = w;
    let mut eh = h;

    let long = ew.max(eh);
    if long > max_edge {
        let s = max_edge as f64 / long as f64;
        ew = ((w as f64 * s).round() as u32).max(1);
        eh = ((h as f64 * s).round() as u32).max(1);
    }

    let patches =
        |pw: u32, ph: u32| -> u64 { pw.div_ceil(PATCH) as u64 * ph.div_ceil(PATCH) as u64 };

    if patches(ew, eh) > max_tokens {
        // Approximate area scale, then step down slightly until patch count fits strictly.
        let s = ((max_tokens as f64 * (PATCH * PATCH) as f64) / (ew as f64 * eh as f64)).sqrt();
        let mut sw = (ew as f64 * s).floor().max(1.0);
        let mut sh = (eh as f64 * s).floor().max(1.0);
        while patches(sw as u32, sh as u32) > max_tokens {
            sw = (sw * 0.995).floor().max(1.0);
            sh = (sh * 0.995).floor().max(1.0);
        }
        ew = sw as u32;
        eh = sh as u32;
    }

    let cols = ew.div_ceil(PATCH);
    let rows = eh.div_ceil(PATCH);
    let tokens = (cols as u64 * rows as u64).max(1);
    let allocated = (cols as f64 * PATCH as f64) * (rows as f64 * PATCH as f64);
    let used = ew as f64 * eh as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);

    (ew, eh, Some((cols, rows)), tokens, waste)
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

fn estimate_openai_patch_scaled(
    w: u32,
    h: u32,
    max_patches: u64,
    multiplier: f64,
) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
    let raw_cols = w.div_ceil(32);
    let raw_rows = h.div_ceil(32);

    let (ew, eh) = if (raw_cols as u64 * raw_rows as u64) > max_patches {
        let wf = w as f64;
        let hf = h as f64;
        let shrink = (32.0 * 32.0 * max_patches as f64 / (wf * hf)).sqrt();
        let mut sw = (wf * shrink).floor().max(1.0);
        let mut sh = (hf * shrink).floor().max(1.0);
        while ((sw as u32).div_ceil(32) as u64 * (sh as u32).div_ceil(32) as u64) > max_patches {
            sw = (sw * 0.995).floor().max(1.0);
            sh = (sh * 0.995).floor().max(1.0);
        }
        (sw as u32, sh as u32)
    } else {
        (w, h)
    };

    let cols = ew.div_ceil(32);
    let rows = eh.div_ceil(32);
    let patches = (cols as u64 * rows as u64).max(1);
    let tokens = (patches as f64 * multiplier).ceil() as u64;
    let allocated = (cols as f64 * 32.0) * (rows as f64 * 32.0);
    let used = ew as f64 * eh as f64;
    let waste = ((allocated - used) / allocated * 100.0).clamp(0.0, 100.0);

    (ew, eh, Some((cols, rows)), tokens, waste)
}

fn estimate_gemini_25(w: u32, h: u32) -> (u32, u32, Option<(u32, u32)>, u64, f64) {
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
/// reduces token cost while keeping each dimension at least [`MIN_SNAP_SCALE`] (60%) of its
/// effective size.
pub fn find_tile_snap(
    model: VisionModel,
    width: u32,
    height: u32,
    current_tokens: u64,
) -> Option<SnapSuggestion> {
    let tile = model.tile_size()?;
    if tile < 256 {
        return None;
    }

    let (eff_w, eff_h) = match model {
        VisionModel::Openai => {
            let (ew, eh, _, _, _) = estimate_openai_tile(width, height);
            (ew, eh)
        }
        VisionModel::Gemini25 => (width, height),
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
        // Enforce the documented minimum scale so automatic snapping never shrinks aggressively.
        if (cw as f64) < (eff_w as f64) * MIN_SNAP_SCALE
            || (ch as f64) < (eff_h as f64) * MIN_SNAP_SCALE
        {
            continue;
        }
        let (_, _, _, tok, _) = match model {
            VisionModel::Openai => estimate_openai_tile(cw, ch),
            VisionModel::Gemini25 => estimate_gemini_25(cw, ch),
            _ => continue,
        };
        if tok < current_tokens {
            let saved = current_tokens - tok;
            let pct = (saved as f64 / current_tokens as f64) * 100.0;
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
    fn claude_47_and_legacy_use_exact_28px_patches() {
        // 1920x1080 on Claude 4.7+: ceil(1920/28)=69, ceil(1080/28)=39 -> 2,691 tokens.
        let hi = estimate_tokens(VisionModel::Claude, 1920, 1080).unwrap();
        assert_eq!(hi.effective_width, 1920);
        assert_eq!(hi.effective_height, 1080);
        assert_eq!(hi.grid, Some((69, 39)));
        assert_eq!(hi.tokens, 2691);

        // 3840x2160 on Claude 4.7+ scales to 2576x1449 -> 92x52 = 4,784 tokens.
        let uhd = estimate_tokens(VisionModel::Claude, 3840, 2160).unwrap();
        assert_eq!(uhd.effective_width, 2576);
        assert_eq!(uhd.effective_height, 1449);
        assert_eq!(uhd.grid, Some((92, 52)));
        assert_eq!(uhd.tokens, 4784);

        // Standard/legacy tier caps at 1568px / 1568 tokens (1456x819 -> 52x30 = 1560).
        let legacy = estimate_tokens(VisionModel::ClaudeLegacy, 1920, 1080).unwrap();
        assert!(legacy.tokens <= 1568);
        assert!(legacy.effective_width <= 1568);
    }

    #[test]
    fn openai_512_tile_cliff_and_min_snap_scale() {
        let exact = estimate_tokens(VisionModel::Openai, 512, 512).unwrap();
        assert_eq!(exact.tokens, 255);
        assert_eq!(exact.grid, Some((1, 1)));

        let cliff = estimate_tokens(VisionModel::Openai, 513, 513).unwrap();
        assert_eq!(cliff.tokens, 765);
        let snap = cliff.recommended_snap.expect("512/513 >= 0.60");
        assert_eq!((snap.width, snap.height), (512, 512));
        assert_eq!(snap.tokens, 255);

        // 768x768 -> 512x512 is 66.7% scale (>= 60%), allowed.
        let s768 = estimate_tokens(VisionModel::Openai, 768, 768).unwrap();
        assert!(s768.recommended_snap.is_some());
    }

    #[test]
    fn gemini_3_is_fixed_and_gemini_25_is_tiled() {
        let g3_small = estimate_tokens(VisionModel::Gemini, 512, 512).unwrap();
        let g3_4k = estimate_tokens(VisionModel::Gemini, 3840, 2160).unwrap();
        assert_eq!(g3_small.tokens, 1120);
        assert_eq!(g3_4k.tokens, 1120);
        assert!(g3_4k.recommended_snap.is_none());

        let g25_exact = estimate_tokens(VisionModel::Gemini25, 768, 768).unwrap();
        assert_eq!(g25_exact.tokens, 258);
        let g25_cliff = estimate_tokens(VisionModel::Gemini25, 769, 769).unwrap();
        assert_eq!(g25_cliff.tokens, 1032);
        let snap = g25_cliff.recommended_snap.unwrap();
        assert_eq!((snap.width, snap.height), (768, 768));
        assert!((snap.savings_pct - 75.0).abs() < 0.2);
    }

    #[test]
    fn gpt_63_astra_patch_formula() {
        // 1024x1024 -> 32x32 = 1024 patches * 1.2 = 1228.8 -> 1229 tokens.
        let sq = estimate_tokens(VisionModel::Gpt63Astra, 1024, 1024).unwrap();
        assert_eq!(sq.grid, Some((32, 32)));
        assert_eq!(sq.tokens, 1229);

        // 2048x2048 -> downscales to 1600x1600 (50x50 = 2500 patches * 1.2 = 3000 tokens).
        let big = estimate_tokens(VisionModel::Gpt63Astra, 2048, 2048).unwrap();
        assert_eq!((big.effective_width, big.effective_height), (1600, 1600));
        assert_eq!(big.grid, Some((50, 50)));
        assert_eq!(big.tokens, 3000);
    }

    #[test]
    fn fit_to_budget_respects_limit() {
        let (w, h) = fit_to_token_budget(VisionModel::Claude, 3840, 2160, 400).unwrap();
        let est = estimate_tokens(VisionModel::Claude, w, h).unwrap();
        assert!(est.tokens <= 400);
        assert!(est.tokens >= 320);
    }

    #[test]
    fn from_str_and_from_api_model_id_agree_on_2026_models() {
        let cases = [
            ("gpt-5", VisionModel::OpenaiPatch),
            ("gpt-5.1", VisionModel::Openai),
            ("gpt-6.3-astra", VisionModel::Gpt63Astra),
            ("gpt-4.1-mini", VisionModel::OpenaiPatch),
            ("claude-opus-5-6", VisionModel::Claude),
            ("claude-sonnet-5-6", VisionModel::Claude),
            ("claude-haiku", VisionModel::ClaudeLegacy),
            ("gemini-4-neon", VisionModel::Gemini),
            ("gemini-2.5", VisionModel::Gemini25),
        ];
        for (name, expected) in cases {
            assert_eq!(
                <VisionModel as FromStr>::from_str(name).unwrap(),
                expected,
                "FromStr mismatch for {name}"
            );
            assert_eq!(
                VisionModel::from_api_model_id(name, VisionModel::Qwen),
                expected,
                "from_api_model_id mismatch for {name}"
            );
        }
    }

    #[test]
    fn cache_read_and_blended_cost_helpers() {
        let uncached = VisionModel::Claude.cost_usd(1_000_000).unwrap();
        let cached = VisionModel::Claude.cache_read_cost_usd(1_000_000).unwrap();
        let blended = VisionModel::Claude
            .blended_cost_usd(1_000_000, 0.8)
            .unwrap();
        assert!((uncached - 4.0).abs() < 1e-6);
        assert!((cached - 0.2).abs() < 1e-6);
        assert!((blended - (0.2 * 4.0 + 0.8 * 0.2)).abs() < 1e-6);

        let neon_cached = VisionModel::Gemini.cache_read_cost_usd(1_000_000).unwrap();
        assert!((neon_cached - 0.15).abs() < 1e-6);
    }
}
