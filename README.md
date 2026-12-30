# pixeltoken

[![CI](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml/badge.svg)](https://github.com/arifsevban/pixeltoken/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arifsevban/pixeltoken)](https://github.com/arifsevban/pixeltoken/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Transparent local HTTP API proxy, CLI, and stdio MCP server that caps vision LLM token bills on **Claude Opus 5.6** and **GPT-6.3 Astra**, guards against API cost cliffs, and remaps computer-use click coordinates back to original screen pixels.

Single Rust binary. Zero external runtime dependencies.

---

### Why this exists in late 2026

High-resolution vision defaults raised screenshot costs roughly **3×** for coding and browser agents:

- **Claude Opus 5.6 / 4.7+** raised the high-res vision ceiling from `1,568px` (`~1,560` tokens) to `2,576px` (`4,784` tokens at `$4/1M`). A single 4K screenshot jumps from **`$4.68` to `$19.14` per 1,000 images**, and sending `>20` images in one request triggers Anthropic's retroactive per-image pixel cap.
- **OpenAI GPT-6.3 Astra** bills `32×32` patches × `1.2` (up to `3,000` tokens/image at `high` detail, `$8/1M` = `$24.00/1k`) — and doubles input pricing to **`$16/1M` (2×)** for the entire request once context crosses **272,000 tokens**.
- **Computer-use click drift:** Letting the provider silently downscale screenshots server-side shifts `(x, y)` click coordinates unless you resize client-side and keep the exact crop/scale affine transform.

`pixeltoken proxy` sits between your agent/SDK and the upstream API on `127.0.0.1:8787`, rewriting outgoing base64 screenshots in memory with zero changes to your code.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/proxy-flow-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/proxy-flow-light.svg">
    <img alt="pixeltoken transparent HTTP proxy flow cutting 4K screenshot vision tokens by 66.8% on Claude Opus 5.6 and 45.8% on GPT-6.3 Astra" src="./docs/proxy-flow-dark.svg" width="100%">
  </picture>
</p>

| Input | Model | Default API Cost | With `pixeltoken` (`--budget 1600`) | Saved |
|---|---|---:|---:|---:|
| `3840 × 2160` (4K) | Claude Opus 5.6 | 4,784 tok (`$19.14/1k`) | `1484×835` · 1,590 tok (`$6.36/1k`) | **-66.8%** |
| `3840 × 2160` (4K) | GPT-6.3 Astra | 2,931 tok (`$23.45/1k`) | `1537×864` · 1,588 tok (`$12.70/1k`) | **-45.8%** |
| `1920 × 1080` (1080p) | Claude Opus 5.6 | 2,691 tok (`$10.76/1k`) | `1484×835` · 1,590 tok (`$6.36/1k`) | **-40.9%** |
| `513 × 513` (tile cliff) | OpenAI (512-tile) | 765 tok (`$1.91/1k`) | `512×512` · 255 tok (`$0.64/1k`) | **-66.7%** |
| `769 × 769` (tile cliff) | Gemini 2.5 (768) | 1,032 tok (`$1.29/1k`) | `768×768` · 258 tok (`$0.32/1k`) | **-75.0%** |

> **Honest trade-offs:**
> - Downscaling trades fine detail (e.g. tiny 8pt UI text) for lower token cost — adjust `--budget` (or set `--budget 2800` for dense IDE/OCR work, or `--budget 0` to keep full resolution with border cropping & cliff warnings only).
> - Border cropping trims **strictly uniform** outer margins (`uniformity_ratio = 1.0`) so single-pixel borders, dividers, or icons are never cut.
> - **Gemini 4 Neon / Gemini 3+** charges fixed tokens by API `media_resolution` (`LOW=280`, `MEDIUM=560`, `HIGH=1,120`, `ULTRA_HIGH=2,240`). Resizing an image does **not** reduce Gemini 4 token cost; `pixeltoken` reports this honestly and skips pointless resizing on Gemini 4 requests.

---

### Install

```bash
cargo install --git https://github.com/arifsevban/pixeltoken
```

Prebuilt binaries for Linux, Windows, and macOS are published on [GitHub Releases](https://github.com/arifsevban/pixeltoken/releases).

---

### 1. Transparent Local Proxy (Zero SDK Changes)

Start the proxy in one terminal:

```bash
pixeltoken proxy --budget 1600
```

Point any Anthropic or OpenAI client (Claude Code, OpenAI Codex, Python/TypeScript SDKs, custom agents) at `http://127.0.0.1:8787`:

**Bash / Zsh**
```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

**Windows PowerShell**
```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8787"
$env:OPENAI_BASE_URL = "http://127.0.0.1:8787/v1"
```

What `pixeltoken proxy` handles automatically:
- **Anthropic Messages API (`/v1/messages`)**: rewrites base64 images inside both `messages[].content[]` and nested `tool_result.content[]` blocks (how Claude Code and browser agents attach screenshots).
- **OpenAI Chat Completions (`/v1/chat/completions`) & Responses API (`/v1/responses`)**: rewrites base64 `image_url` and `input_image` data URIs while respecting explicit `"detail": "low"` blocks untouched.
- **Zero-buffer SSE streaming**: upstream `text/event-stream` responses stream directly chunk-by-chunk with original auth and rate-limit headers preserved.
- **Fail-open safety**: text-only requests bypass JSON parsing completely; malformed payloads or unsupported formats (e.g. GIF) pass through byte-for-byte untouched.
- **API wall guards & telemetry**: logs per-request token & USD savings to stderr, sets `x-pixeltoken-tokens-saved` response headers, and warns on Anthropic `>20` images, `>10 MB` base64 images, and GPT-6.3 Astra `>272K` context cliffs (`x-pixeltoken-warning`).
- **Coordinate mapping (non-streaming + header)**:
  - **Non-streaming JSON responses:** automatically remaps Anthropic `tool_use` (`name: "computer"` `input.coordinate` / `input.start_coordinate`) and OpenAI Responses API `computer_call` (`action.x`, `action.y`, `action.path`) back to original screen pixels using the latest image's transform, and sets `x-pixeltoken-coords-remapped`.
  - **Streaming SSE responses (`text/event-stream`):** remain zero-buffer and are **not** rewritten inline; `x-pixeltoken-coord-map` (JSON transform for the latest image, plus `x-pixeltoken-coord-maps` array when multiple images are sent) is attached to every response so clients can apply `orig = crop + (coord / scale)` themselves.
  - **Multi-image note:** automatic remapping uses the last image in the request; if your agent clicks on an earlier screenshot in the same request, read `x-pixeltoken-coord-maps`.

Proxy options:
```bash
pixeltoken proxy \
  --listen 127.0.0.1:8787 \
  --budget 1600 \
  --format auto \
  --openai-upstream https://api.openai.com \
  --anthropic-upstream https://api.anthropic.com
```

Check liveness at `GET http://127.0.0.1:8787/_pixeltoken/health`.

---

### 2. CLI: Inspect, Optimize & 1:1 Coordinate Map

#### Inspect token counts and `$/1k` pricing across all 2026 models

```bash
pixeltoken inspect screenshot.png
# or inspect raw dimensions without a file:
pixeltoken inspect --dims 3840x2160
```

```text
pixeltoken inspect · 3840x2160 (3840x2160)
Model              Effective   Grid     Tokens     $/1k   Waste  Notes / Tile Snap
--------------------------------------------------------------------------------------------
Claude Opus 5.6    2576x1449   92x52      4784   $19.14    0.5%  -
Claude Legacy      1454x816    52x30      1560    $4.68    3.0%  -
GPT-6.3 Astra      2100x1182   66x37      2931   $23.45    0.7%  high detail (32px × 1.2, max 2500 patches)
OpenAI (512-tile)  1365x768    3x2        1105    $2.76   33.3%  1024x576 -> 765 tok (-30.8%)
OpenAI (32px)      1645x925    52x29      1508        -    1.5%  base patches (mini/nano multipliers apply)
Gemini 4 Neon      3840x2160   -          1120    $3.36    0.0%  fixed media_resolution (LOW=280, MED=560, HIGH=1120, ULTRA=2240)
Gemini 2.5 (768)   3840x2160   5x3        3870    $4.84    6.3%  3072x1728 -> 3096 tok (-20.0%)
Qwen-VL (28px)     3840x2160   138x78    10764        -    1.7%  -
```

EXIF orientation is applied automatically before measuring, cropping, or resizing so mobile photos match what vision APIs actually see.

#### Optimize a single image (with 1:1 coordinate map)

```bash
pixeltoken optimize screenshot.png --model claude --budget 1600 --json
```

JSON output includes `coordinate_map` (`crop_x`, `crop_y`, `scale_x`, `scale_y`) so computer-use agents can map any predicted click `(x, y)` on the resized image back to the exact screen pixel:

```text
orig_x = crop_x + (x / scale_x)
orig_y = crop_y + (y / scale_y)
```

#### Benchmark a directory (dry-run)

```bash
pixeltoken bench ./screenshots --model claude --budget 1600 --markdown
```

---

### 3. MCP Server (Claude Code, Cursor, Codex, Windsurf)

`pixeltoken mcp` runs a stdio JSON-RPC 2.0 MCP server exposing `inspect_image_tokens` and `optimize_image` (including `coordinate_map` in the JSON result):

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

| Model Flag | Reference Input Rate | Provider Rule |
|---|---:|---|
| `claude` | `$4.00/1M` | **Claude Opus 5.6 / 4.7+ high-res tier:** `28×28` patches (`ceil(w/28) × ceil(h/28)`), max long edge `2576px`, max `4,784` tokens |
| `claude-legacy` | `$3.00/1M` | **Claude standard / earlier Haiku tier:** `28×28` patches, max long edge `1568px`, max `1,568` tokens |
| `gpt-6.3-astra` | `$8.00/1M` *(2× >272K)* | **OpenAI GPT-6.3 Astra (`detail: high`):** `32×32` patches × `1.2`, capped at `2,500` patches / `3,000` tokens |
| `openai` | `$2.50/1M` | **GPT-4o / GPT-4.1 / GPT-5.1 (`detail: high`):** fit `2048×2048`, shortest side ≤ `768px`, `512×512` tiles, `85 + 170 × tiles` |
| `openai-patch` | varies | **32×32 patch models (`gpt-4.1-mini`, `o4-mini`):** capped at `1,536` base patches *(model multipliers apply)* |
| `gemini` | `$3.00/1M` | **Gemini 4 Neon / Gemini 3+:** fixed `media_resolution` (`LOW=280`, `MEDIUM=560`, `HIGH=1,120`, `ULTRA_HIGH=2,240`) |
| `gemini-2.5` | `$1.25/1M` | **Gemini 2.5 legacy:** `258` tokens if `w ≤ 384 && h ≤ 384`, else `ceil(w/768) × ceil(h/768) × 258` |
| `qwen` | self-hosted | **Qwen2.5-VL / Qwen3-VL:** dynamic `28×28` patches (`ceil(w/28) × ceil(h/28)`) |

---

### Built With

- **Rust** (`edition 2021`, single stripped native binary)
- **axum + tokio + reqwest (rustls)** (streaming HTTP/1.1 local proxy, no OpenSSL native dependency)
- **image** (`png`, `jpeg`, `webp`, EXIF orientation, Lanczos3 resampling)
- **clap + serde / serde_json + thiserror** (CLI, structured JSON reports, stdio MCP server)

---

### License

MIT — see [LICENSE](LICENSE).
