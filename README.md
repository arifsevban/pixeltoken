# pixeltoken

[![CI](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml/badge.svg)](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arifsevban/pixeltoken)](https://github.com/arifsevban/pixeltoken/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Vision LLM token estimator, strict dead-border cropper, tile-aligned image optimizer, and stdio MCP server — compiled as a single Rust binary with zero runtime dependencies.

---

### Why this matters: the 1-pixel tile cliff

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/tile-cliff-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/tile-cliff-light.svg">
    <img alt="1-pixel ViT tile cliff diagram comparing 769x769 (4 tiles, 1032 tokens) vs 768x768 (1 tile, 258 tokens) on Gemini 2.5" src="./docs/tile-cliff-dark.svg" width="100%">
  </picture>
</p>

On tile-based vision tokenizers (**OpenAI `512×512`** on GPT-4o / GPT-4.1 / GPT-5.1, and **Gemini 2.5 `768×768`**), overflowing a tile boundary by a single pixel charges for entire extra tiles:

| Input Dimensions | Model | Grid | Tokens | Tile-Aligned Target | Optimized Tokens | Saved |
|---|---|---|---:|---|---:|---:|
| `513 × 513` | OpenAI (512-tile) | `2×2` | 765 | `512 × 512` | 255 | **-66.7%** |
| `769 × 769` | Gemini 2.5 (768-tile) | `2×2` | 1,032 | `768 × 768` | 258 | **-75.0%** |
| `1025 × 513` | OpenAI (512-tile) | `3×2` | 1,105 | `1024 × 512` | 425 | **-61.5%** |

> **Honest trade-off note:** Downscaling saves tokens at the cost of fine detail (e.g. small UI text). Automatic tile snapping refuses to shrink either dimension below **60%** of its effective size, and `optimize` only trims **strictly uniform** outer borders by default (`uniformity_ratio = 1.0`) so single-pixel icons or thin lines are never discarded. **Gemini 3+** bills by API `media_resolution` instead of pixel size (`LOW = 280`, `MEDIUM = 560`, `HIGH = 1,120`, `ULTRA_HIGH = 2,240`), so resizing images does not change Gemini 3 token cost.

---

### Install

```bash
cargo install --git https://github.com/arifsevban/pixeltoken
```

Prebuilt binaries for Linux, macOS, and Windows are published on [GitHub Releases](https://github.com/arifsevban/pixeltoken/releases).

---

### Usage

#### 1. Inspect token cost and tile waste across all models

```bash
pixeltoken inspect screenshot.png
# or inspect raw dimensions without a file:
pixeltoken inspect --dims 1920x1080
```

EXIF orientation is automatically applied before measuring dimensions or cropping, so phone photos match what vision APIs actually see.

#### 2. Optimize an image for a target model or token budget

```bash
# Snap to optimal tile boundary and trim strictly uniform outer borders
pixeltoken optimize screenshot.png --model openai

# Gemini 2.5 tile-aligned snap (769x769 -> 768x768)
pixeltoken optimize image.png --model gemini-2.5

# Enforce a hard token budget on Claude 4.7+ and encode as WebP
pixeltoken optimize screenshot.png --model claude --budget 800 --format webp -o out.webp

# Disable border cropping (tile snap only)
pixeltoken optimize photo.jpg --model openai --no-crop
```

#### 3. Benchmark a folder of images (dry-run)

```bash
pixeltoken bench ./screenshots --model openai --markdown
```

---

### MCP Server (Claude Code, Cursor, Codex, Windsurf)

`pixeltoken mcp` runs a zero-dependency stdio JSON-RPC 2.0 MCP server exposing:
- `inspect_image_tokens` — token and tile-waste breakdown across all supported tokenizers
- `optimize_image` — strict border trim + tile-aligned or budget-capped resize

```json
{
  "mcpServers": {
    "pixeltoken": {
      "command": "pixeltoken",
      "args": ["mcp"]
    }
  }
}
```

---

### Supported Tokenizer Formulas (December 2026)

| Model Flag | Provider Rule |
|---|---|
| `claude` | **Claude Opus 5.6 / 4.7+ high-res tier:** `28×28` patches (`ceil(w/28) × ceil(h/28)`), max long edge `2576px`, max `4,784` tokens (`1920×1080` → `69×39 = 2,691`) |
| `claude-legacy` | **Claude standard / earlier Haiku tier:** `28×28` patches, max long edge `1568px`, max `1,568` tokens (`1920×1080` → `1454×816` → `1,560`) |
| `gpt-6.3-astra` | **OpenAI GPT-6.3 Astra (`detail: high`):** `32×32` patches × `1.2`, capped at `2,500` patches / `3,000` tokens (`1024×1024` → `1,229`, `2048×2048` → `1600×1600` → `3,000`) |
| `openai` | **GPT-4o / GPT-4.1 / GPT-5.1 (`detail: high`):** fit `2048×2048`, shortest side ≤ `768px`, `512×512` tiles, `85 + 170 × tiles` |
| `openai-patch` | **32×32 patch models (`gpt-4.1-mini`, `o4-mini`, etc.):** capped at `1,536` base patches *(model multipliers apply at billing time)* |
| `gemini` | **Gemini 4 Neon / Gemini 3+:** fixed `media_resolution` (`LOW=280`, `MEDIUM=560`, `HIGH=1,120` default, `ULTRA_HIGH=2,240`) |
| `gemini-2.5` | **Gemini 2.5 legacy:** `258` tokens if `w ≤ 384 && h ≤ 384`, else `ceil(w/768) × ceil(h/768) × 258` |
| `qwen` | **Qwen2.5-VL / Qwen3-VL:** dynamic `28×28` patches (`ceil(w/28) × ceil(h/28)`) |

---

### Built With

- **Rust** (`edition 2021`, single stripped binary, zero runtime dependencies)
- **image** (`png`, `jpeg`, `webp`, EXIF orientation, Lanczos3 resampling)
- **clap** (CLI argument parsing and subcommands)
- **serde / serde_json** (JSON output and stdio JSON-RPC 2.0 MCP server)
- **thiserror** (typed library errors)

---

### License

MIT — see [LICENSE](LICENSE).
