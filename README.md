# pixeltoken

[![CI](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml/badge.svg)](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arifsevban/pixeltoken)](https://github.com/arifsevban/pixeltoken/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Cut vision LLM token costs by up to **75%** before images reach the API.

`pixeltoken` is a single-binary Rust CLI, library, and MCP server that calculates exact vision token costs across **Claude**, **OpenAI**, **Gemini**, and **Qwen-VL**, trims dead UI margins, and snaps dimensions to each model's ViT tile boundaries.

---

### Why this matters: the 1-pixel tile cliff

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/tile-cliff-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/tile-cliff-light.svg">
    <img alt="1-pixel ViT tile cliff diagram comparing 769x769 (4 tiles, 1032 tokens) vs 768x768 (1 tile, 258 tokens)" src="./docs/tile-cliff-dark.svg" width="100%">
  </picture>
</p>

Tile-based vision tokenizers charge for whole tiles, even when an image overflows a boundary by a single pixel:

| Input Dimensions | Model | Grid | Tokens | Tile-Aligned Target | Optimized Tokens | Saved |
|---|---|---|---:|---|---:|---:|
| `513 × 513` | OpenAI (512-tile) | `2×2` | 765 | `512 × 512` | 255 | **-66.7%** |
| `769 × 769` | Gemini (768-tile) | `2×2` | 1,032 | `768 × 768` | 258 | **-75.0%** |
| `1025 × 513` | OpenAI (512-tile) | `3×2` | 1,105 | `1024 × 512` | 425 | **-61.5%** |
| `1920 × 1080` *(UI w/ margins)* | Claude | continuous | 1,534 | Cropped + `--budget 500` | ≤ 500 | **-67.4%** |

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
pixeltoken inspect --dims 769x769
```

```text
pixeltoken inspect · 769x769 (769x769)
Model                Effective   Grid       Tokens    Waste  Tile Snap Tip
----------------------------------------------------------------------------------
Claude               769x769     -             789     0.0%  -
OpenAI (512-tile)    768x768     2x2           765    43.8%  512x512 -> 255 tok (-66.7%)
OpenAI Mini (32px)   769x769     25x25         625     7.6%  -
Gemini (768-tile)    769x769     2x2          1032    74.9%  768x768 -> 258 tok (-75.0%)
Qwen-VL (28px)       769x769     28x28         784     3.8%  -
```

#### 2. Optimize an image for a target model or token budget

```bash
# Snap to optimal tile boundary and trim dead UI borders
pixeltoken optimize screenshot.png --model openai

# Enforce a strict token cap and encode as WebP
pixeltoken optimize screenshot.png --model claude --budget 500 --format webp -o out.webp

# Disable border cropping (tile snap only)
pixeltoken optimize photo.jpg --model gemini --no-crop
```

#### 3. Benchmark a folder of images (dry-run)

```bash
pixeltoken bench ./screenshots --model openai --markdown
```

---

### MCP Server (Claude Code, Cursor, Codex, Windsurf)

`pixeltoken mcp` runs a zero-dependency stdio JSON-RPC 2.0 MCP server exposing:
- `inspect_image_tokens` — exact token and tile-waste breakdown across all providers
- `optimize_image` — dead-border trim + tile-aligned or budget-capped resize

Add to your MCP client configuration:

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

### Supported Tokenizer Formulas

| Model Flag | Provider Rule |
|---|---|
| `claude` | Aspect-preserving scale to ≤ `1568px` long edge and ≤ `1.15MP` area, then `ceil((w × h) / 750)` |
| `openai` | Fit `2048×2048`, scale shortest side ≤ `768px`, count `512×512` tiles, charge `85 + 170 × tiles` |
| `openai-mini` | `32×32` patches, capped at `1536` patches |
| `gemini` | `258` tokens if `w ≤ 384 && h ≤ 384`, otherwise `ceil(w/768) × ceil(h/768) × 258` |
| `qwen` | Dynamic `28×28` pixel patches (`ceil(w/28) × ceil(h/28)`) |

---

### Built With

- **Rust** (`edition 2021`, single stripped binary, zero runtime dependencies)
- **image** (`png`, `jpeg`, `webp` decoding/encoding and Lanczos3 resampling)
- **clap** (CLI argument parsing and subcommands)
- **serde / serde_json** (JSON output and stdio JSON-RPC 2.0 MCP server)
- **thiserror** (typed library errors)

---

### License

MIT — see [LICENSE](LICENSE).
