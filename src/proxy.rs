//! Transparent local HTTP proxy for Anthropic and OpenAI vision API requests.
//!
//! Point existing coding agents and SDKs at `pixeltoken proxy` with a single environment variable:
//! - `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`
//! - `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` (or `http://127.0.0.1:8787`)
//!
//! Every outgoing request carrying base64-encoded images is rewritten completely in memory:
//! - Detects the exact vision tokenizer from the JSON `"model"` field (`claude-opus-5-6`,
//!   `gpt-6.3-astra`, `gpt-4o`, etc.).
//! - Optimizes Anthropic `messages[].content[]` (including nested `tool_result.content[]`) and
//!   OpenAI Chat Completions (`image_url`) / Responses API (`input_image`) base64 images.
//! - Streams upstream SSE (`text/event-stream`) and regular HTTP responses back with zero buffering.
//! - Fails open on malformed JSON, non-image payloads, or unsupported formats so user traffic never
//!   breaks.
//! - Emits warnings for late-2026 API cost/limit cliffs (Anthropic >20-image cap, >10 MB base64
//!   image limit, and GPT-6.3 Astra's 272K 2x pricing threshold).

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use http_body_util::BodyExt;
use serde_json::{json, Value};

use crate::crop::CropConfig;
use crate::model::VisionModel;
use crate::optimize::{optimize_bytes, CoordinateMap, OptimizeOptions, OutputFormat};

/// Maximum incoming request body size accepted by the proxy (128 MB).
pub const MAX_PROXY_BODY_BYTES: usize = 128 * 1024 * 1024;

/// Anthropic's single-image base64 size wall on the first-party API (10 MB).
const ANTHROPIC_MAX_BASE64_BYTES: usize = 10 * 1024 * 1024;

/// Anthropic's request image count threshold where retroactive pixel caps apply.
const ANTHROPIC_RETROACTIVE_IMAGE_CAP: usize = 20;

/// OpenAI GPT-6.3 Astra input token threshold where pricing doubles ($8/1M -> $16/1M).
const ASTRA_LONG_CONTEXT_CLIFF_TOKENS: u64 = 272_000;

/// Upstream API family selected for a proxied request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Anthropic,
    OpenAi,
}

impl Provider {
    /// Default vision tokenizer used when the JSON request omits `"model"`.
    pub const fn default_model(self) -> VisionModel {
        match self {
            Provider::Anthropic => VisionModel::Claude,
            Provider::OpenAi => VisionModel::Gpt63Astra,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Provider::Anthropic => "anthropic",
            Provider::OpenAi => "openai",
        }
    }
}

/// Configuration for `pixeltoken proxy`.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    /// Local address to bind (default `127.0.0.1:8787`).
    pub listen: SocketAddr,
    /// Optional per-image token budget cap (default `Some(1600)`). `None` disables the cap while
    /// still applying provider-max clamping, strict dead-border cropping, and coarse tile snaps.
    pub budget: Option<u64>,
    /// Trim strictly uniform dead outer borders before resizing.
    pub crop_borders: bool,
    /// Output image encoding format (`Auto` preserves source format).
    pub format: OutputFormat,
    /// JPEG quality (1..=100) when encoding JPEG.
    pub jpeg_quality: u8,
    /// Base URL for Anthropic API traffic.
    pub anthropic_upstream: String,
    /// Base URL for OpenAI-compatible API traffic.
    pub openai_upstream: String,
    /// Suppress per-request stderr logs.
    pub quiet: bool,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            listen: SocketAddr::from(([127, 0, 0, 1], 8787)),
            budget: Some(1600),
            crop_borders: true,
            format: OutputFormat::Auto,
            jpeg_quality: 88,
            anthropic_upstream: "https://api.anthropic.com".to_string(),
            openai_upstream: "https://api.openai.com".to_string(),
            quiet: false,
        }
    }
}

/// Result of inspecting and optionally rewriting an outgoing API JSON payload.
#[derive(Debug, Clone)]
pub struct RewriteOutcome {
    pub body: Vec<u8>,
    pub modified: bool,
    pub model: VisionModel,
    pub api_model_id: Option<String>,
    pub images_seen: usize,
    pub images_optimized: usize,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub coordinate_maps: Vec<CoordinateMap>,
    pub warnings: Vec<String>,
}

impl RewriteOutcome {
    fn passthrough(body: Vec<u8>, model: VisionModel) -> Self {
        Self {
            body,
            modified: false,
            model,
            api_model_id: None,
            images_seen: 0,
            images_optimized: 0,
            before_tokens: 0,
            after_tokens: 0,
            before_bytes: 0,
            after_bytes: 0,
            coordinate_maps: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct ProxyState {
    cfg: Arc<ProxyConfig>,
    client: reqwest::Client,
}

/// Builds the Axum router for the proxy (usable directly in integration tests).
pub fn build_router(cfg: ProxyConfig) -> Router {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("failed to build reqwest client");

    let state = ProxyState {
        cfg: Arc::new(cfg),
        client,
    };

    Router::new()
        .route("/_pixeltoken/health", get(health_handler))
        .fallback(proxy_handler)
        .layer(DefaultBodyLimit::max(MAX_PROXY_BODY_BYTES))
        .with_state(state)
}

/// Starts the local HTTP proxy server and waits until Ctrl-C (SIGINT).
pub async fn serve(cfg: ProxyConfig) -> Result<(), String> {
    let listen = cfg.listen;
    let budget_label = match cfg.budget {
        Some(b) => format!("{b} tok/image"),
        None => "provider-max (no hard cap)".to_string(),
    };
    let quiet = cfg.quiet;
    let anthropic = cfg.anthropic_upstream.clone();
    let openai = cfg.openai_upstream.clone();

    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .map_err(|e| format!("failed to bind {listen}: {e}"))?;

    if !quiet {
        eprintln!(
            "pixeltoken proxy v{} listening on http://{listen}",
            env!("CARGO_PKG_VERSION")
        );
        eprintln!("  budget    : {budget_label}");
        eprintln!("  anthropic : {anthropic}");
        eprintln!("  openai    : {openai}");
        eprintln!(
            "  env       : ANTHROPIC_BASE_URL=http://{listen}  OPENAI_BASE_URL=http://{listen}/v1"
        );
    }

    let app = build_router(cfg);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("proxy server error: {e}"))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn health_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    let payload = json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "budget": state.cfg.budget,
        "crop_borders": state.cfg.crop_borders,
    });
    (
        StatusCode::OK,
        [(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("application/json"),
        )],
        payload.to_string(),
    )
}

/// Determines which upstream provider a request targets based on path and headers.
pub fn detect_provider(path: &str, headers: &HeaderMap) -> Provider {
    if path.starts_with("/v1/messages")
        || headers.contains_key("anthropic-version")
        || headers.contains_key("x-api-key")
    {
        Provider::Anthropic
    } else {
        Provider::OpenAi
    }
}

async fn proxy_handler(State(state): State<ProxyState>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let path = parts.uri.path();
    let provider = detect_provider(path, &parts.headers);

    let raw_body = match body.collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("pixeltoken proxy failed to read request body: {err}"),
            )
                .into_response();
        }
    };

    let has_content_encoding = parts.headers.contains_key("content-encoding");
    let is_json = parts
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("json"))
        .unwrap_or(false);

    let mut outcome = if !raw_body.is_empty() && !has_content_encoding && is_json {
        let cfg = state.cfg.clone();
        let raw_vec = raw_body.to_vec();
        // Run CPU-bound image decoding/resizing off Tokio's async I/O worker threads.
        match tokio::task::spawn_blocking(move || rewrite_api_payload(&raw_vec, provider, &cfg))
            .await
        {
            Ok(out) => out,
            Err(_) => RewriteOutcome::passthrough(raw_body.to_vec(), provider.default_model()),
        }
    } else {
        RewriteOutcome::passthrough(raw_body.to_vec(), provider.default_model())
    };

    if !state.cfg.quiet && outcome.images_seen > 0 {
        log_request_telemetry(provider, path, &outcome);
    }

    let upstream_base = match provider {
        Provider::Anthropic => state.cfg.anthropic_upstream.as_str(),
        Provider::OpenAi => state.cfg.openai_upstream.as_str(),
    };
    let upstream_url = join_upstream_url(upstream_base, path_and_query);

    let reqwest_method = match reqwest::Method::from_bytes(parts.method.as_str().as_bytes()) {
        Ok(m) => m,
        Err(_) => {
            return (StatusCode::METHOD_NOT_ALLOWED, "unsupported HTTP method").into_response();
        }
    };

    let mut upstream_req = state.client.request(reqwest_method, &upstream_url);
    for (name, value) in &parts.headers {
        if is_hop_by_hop_request_header(name.as_str()) {
            continue;
        }
        if let (Ok(r_name), Ok(r_val)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(value.as_bytes()),
        ) {
            upstream_req = upstream_req.header(r_name, r_val);
        }
    }

    let forward_body = std::mem::take(&mut outcome.body);
    if !forward_body.is_empty() {
        upstream_req = upstream_req.body(forward_body);
    }

    let upstream_resp = match upstream_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("pixeltoken proxy upstream error ({upstream_url}): {err}"),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

    let mut resp_headers = HeaderMap::new();
    for (name, value) in upstream_resp.headers() {
        if is_hop_by_hop_response_header(name.as_str()) {
            continue;
        }
        if let (Ok(a_name), Ok(a_val)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            resp_headers.append(a_name, a_val);
        }
    }

    if outcome.images_seen > 0 {
        insert_telemetry_headers(&mut resp_headers, &outcome);
    }

    let last_non_identity_map = outcome
        .coordinate_maps
        .last()
        .copied()
        .filter(|m| !m.is_identity());

    let content_type_is_json = resp_headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);
    let has_resp_encoding = resp_headers.contains_key("content-encoding");

    // Non-streaming JSON responses: automatically remap Anthropic `computer` tool_use and
    // OpenAI `computer_call` action coordinates back to original screen pixels.
    // SSE streams remain zero-buffer and expose `x-pixeltoken-coord-map` for client-side mapping.
    if outcome.images_optimized > 0 && content_type_is_json && !has_resp_encoding {
        if let Some(cmap) = last_non_identity_map {
            match upstream_resp.bytes().await {
                Ok(resp_bytes) => {
                    let (final_bytes, remapped) = remap_response_coordinates(&resp_bytes, cmap);
                    if remapped > 0 {
                        resp_headers.remove("content-length");
                        if let Ok(val) = HeaderValue::from_str(&remapped.to_string()) {
                            resp_headers.insert(
                                HeaderName::from_static("x-pixeltoken-coords-remapped"),
                                val,
                            );
                        }
                        if !state.cfg.quiet {
                            eprintln!(
                                "[pixeltoken] remapped {remapped} computer-use coordinate(s) -> original screen space"
                            );
                        }
                    }
                    let mut response = Response::new(Body::from(final_bytes));
                    *response.status_mut() = status;
                    *response.headers_mut() = resp_headers;
                    return response;
                }
                Err(err) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        format!("pixeltoken proxy failed to read upstream response: {err}"),
                    )
                        .into_response();
                }
            }
        }
    }

    let stream = upstream_resp.bytes_stream();
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    response
}

fn insert_telemetry_headers(headers: &mut HeaderMap, outcome: &RewriteOutcome) {
    let saved = outcome.before_tokens.saturating_sub(outcome.after_tokens);
    let pairs = [
        ("x-pixeltoken-model", outcome.model.as_str().to_string()),
        ("x-pixeltoken-images", outcome.images_seen.to_string()),
        (
            "x-pixeltoken-optimized",
            outcome.images_optimized.to_string(),
        ),
        (
            "x-pixeltoken-tokens-before",
            outcome.before_tokens.to_string(),
        ),
        (
            "x-pixeltoken-tokens-after",
            outcome.after_tokens.to_string(),
        ),
        ("x-pixeltoken-tokens-saved", saved.to_string()),
    ];
    for (k, v) in pairs {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            headers.insert(name, val);
        }
    }
    if let Some(last_map) = outcome.coordinate_maps.last() {
        if let Ok(json_str) = serde_json::to_string(last_map) {
            if let Ok(val) = HeaderValue::from_str(&json_str) {
                headers.insert(HeaderName::from_static("x-pixeltoken-coord-map"), val);
            }
        }
    }
    if outcome.coordinate_maps.len() > 1 && outcome.coordinate_maps.len() <= 16 {
        if let Ok(json_str) = serde_json::to_string(&outcome.coordinate_maps) {
            if json_str.len() <= 4096 {
                if let Ok(val) = HeaderValue::from_str(&json_str) {
                    headers.insert(HeaderName::from_static("x-pixeltoken-coord-maps"), val);
                }
            }
        }
    }
    if !outcome.warnings.is_empty() {
        let joined: String = outcome
            .warnings
            .join("; ")
            .chars()
            .filter(|c| c.is_ascii() && !c.is_ascii_control())
            .collect();
        if let Ok(val) = HeaderValue::from_str(&joined) {
            headers.insert(HeaderName::from_static("x-pixeltoken-warning"), val);
        }
    }
}

fn log_request_telemetry(provider: Provider, path: &str, outcome: &RewriteOutcome) {
    let saved = outcome.before_tokens.saturating_sub(outcome.after_tokens);
    let pct = if outcome.before_tokens > 0 {
        (saved as f64 / outcome.before_tokens as f64) * 100.0
    } else {
        0.0
    };
    let model_label = outcome
        .api_model_id
        .as_deref()
        .unwrap_or(outcome.model.as_str());
    let cost_suffix = outcome
        .model
        .cost_usd(saved)
        .map(|usd| format!(" · est -${:.4}", usd))
        .unwrap_or_default();

    eprintln!(
        "[pixeltoken] {} {} ({model_label}) | {} img ({} opt) | {} -> {} tok (-{:.1}%{cost_suffix})",
        provider.as_str(),
        path,
        outcome.images_seen,
        outcome.images_optimized,
        outcome.before_tokens,
        outcome.after_tokens,
        pct,
    );
    for w in &outcome.warnings {
        eprintln!("[pixeltoken] WARN: {w}");
    }
}

/// Inspects an outgoing Anthropic or OpenAI JSON request body and optimizes any embedded base64
/// images in memory.
///
/// Always fails open: non-image requests, malformed JSON, or unsupported encodings are returned
/// untouched with `modified = false`.
pub fn rewrite_api_payload(body: &[u8], provider: Provider, cfg: &ProxyConfig) -> RewriteOutcome {
    let fallback = provider.default_model();

    // Fast path: skip JSON parsing completely when no base64 image markers exist.
    if !contains_subslice(body, b"base64") && !contains_subslice(body, b"data:image/") {
        return RewriteOutcome::passthrough(body.to_vec(), fallback);
    }

    let mut root: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return RewriteOutcome::passthrough(body.to_vec(), fallback),
    };

    let api_model_id = root
        .get("model")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let model = api_model_id
        .as_deref()
        .map(|m| VisionModel::from_api_model_id(m, fallback))
        .unwrap_or(fallback);

    let effective_budget = if model.scales_with_dimensions() {
        cfg.budget.map(|b| b.max(model.min_tokens()))
    } else {
        None
    };

    let opts = OptimizeOptions {
        model,
        max_tokens: effective_budget,
        crop_borders: cfg.crop_borders,
        crop_config: CropConfig::default(),
        format: cfg.format,
        jpeg_quality: cfg.jpeg_quality,
    };

    let mut ctx = WalkContext {
        provider,
        opts: &opts,
        images_seen: 0,
        images_optimized: 0,
        before_tokens: 0,
        after_tokens: 0,
        before_bytes: 0,
        after_bytes: 0,
        coordinate_maps: Vec::new(),
        warnings: Vec::new(),
        max_base64_len: 0,
        non_image_text_bytes: 0,
    };

    walk_and_rewrite(&mut root, &mut ctx);

    // API cost & limit cliff guards.
    if provider == Provider::Anthropic {
        if ctx.images_seen > ANTHROPIC_RETROACTIVE_IMAGE_CAP {
            ctx.warnings.push(format!(
                "Anthropic request has {} images (>{ANTHROPIC_RETROACTIVE_IMAGE_CAP} triggers retroactive per-image pixel cap)",
                ctx.images_seen
            ));
        }
        if ctx.max_base64_len > ANTHROPIC_MAX_BASE64_BYTES {
            ctx.warnings.push(format!(
                "Single image base64 payload ({:.2} MB) exceeds Anthropic 10 MB API limit",
                ctx.max_base64_len as f64 / (1024.0 * 1024.0)
            ));
        }
    }

    if model == VisionModel::Gpt63Astra {
        let est_text_tokens = (ctx.non_image_text_bytes / 4) as u64;
        let total_est = ctx.after_tokens.saturating_add(est_text_tokens);
        if total_est > ASTRA_LONG_CONTEXT_CLIFF_TOKENS {
            ctx.warnings.push(format!(
                "Estimated request input (~{total_est} tok) exceeds GPT-6.3 Astra 272K cliff (2x pricing: $16/1M)"
            ));
        }
    }

    let (out_body, modified) = if ctx.images_optimized > 0 {
        match serde_json::to_vec(&root) {
            Ok(bytes) => (bytes, true),
            Err(_) => (body.to_vec(), false),
        }
    } else {
        (body.to_vec(), false)
    };

    RewriteOutcome {
        body: out_body,
        modified,
        model,
        api_model_id,
        images_seen: ctx.images_seen,
        images_optimized: ctx.images_optimized,
        before_tokens: ctx.before_tokens,
        after_tokens: ctx.after_tokens,
        before_bytes: ctx.before_bytes,
        after_bytes: ctx.after_bytes,
        coordinate_maps: ctx.coordinate_maps,
        warnings: ctx.warnings,
    }
}

struct WalkContext<'a> {
    provider: Provider,
    opts: &'a OptimizeOptions,
    images_seen: usize,
    images_optimized: usize,
    before_tokens: u64,
    after_tokens: u64,
    before_bytes: u64,
    after_bytes: u64,
    coordinate_maps: Vec<CoordinateMap>,
    warnings: Vec<String>,
    max_base64_len: usize,
    non_image_text_bytes: usize,
}

fn walk_and_rewrite(val: &mut Value, ctx: &mut WalkContext<'_>) {
    match val {
        Value::Object(map) => {
            if try_rewrite_anthropic_image(map, ctx) {
                return;
            }
            if try_rewrite_openai_image(map, ctx) {
                return;
            }
            for child in map.values_mut() {
                walk_and_rewrite(child, ctx);
            }
        }
        Value::Array(items) => {
            for item in items {
                walk_and_rewrite(item, ctx);
            }
        }
        Value::String(s) => {
            ctx.non_image_text_bytes = ctx.non_image_text_bytes.saturating_add(s.len());
        }
        _ => {}
    }
}

/// Handles Anthropic `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}`.
fn try_rewrite_anthropic_image(
    map: &mut serde_json::Map<String, Value>,
    ctx: &mut WalkContext<'_>,
) -> bool {
    if map.get("type").and_then(Value::as_str) != Some("image") {
        return false;
    }
    let Some(Value::Object(source)) = map.get_mut("source") else {
        return false;
    };
    if source.get("type").and_then(Value::as_str) != Some("base64") {
        return false;
    }
    let media_type = source
        .get("media_type")
        .and_then(Value::as_str)
        .unwrap_or("image/png")
        .to_ascii_lowercase();
    if !is_supported_raster_mime(&media_type) {
        return false;
    }
    let Some(data) = source.get("data").and_then(Value::as_str) else {
        return false;
    };

    if let Some((new_mime, new_b64)) = process_base64_image(data, ctx) {
        source.insert(
            "media_type".to_string(),
            Value::String(new_mime.to_string()),
        );
        source.insert("data".to_string(), Value::String(new_b64));
    }
    true
}

/// Handles OpenAI Chat Completions (`image_url`) and Responses API (`input_image`) base64 data URIs.
fn try_rewrite_openai_image(
    map: &mut serde_json::Map<String, Value>,
    ctx: &mut WalkContext<'_>,
) -> bool {
    let block_type = map.get("type").and_then(Value::as_str);
    if !matches!(block_type, Some("image_url") | Some("input_image")) {
        return false;
    }

    // Respect explicit `"detail": "low"` — already flat-rate cheap on OpenAI.
    if map.get("detail").and_then(Value::as_str) == Some("low") {
        return false;
    }

    match map.get_mut("image_url") {
        Some(Value::String(url)) => {
            if let Some((mime, b64)) = parse_data_uri(url) {
                if is_supported_raster_mime(mime) {
                    if let Some((new_mime, new_b64)) = process_base64_image(b64, ctx) {
                        *url = format!("data:{new_mime};base64,{new_b64}");
                    }
                    return true;
                }
            }
            false
        }
        Some(Value::Object(img_obj)) => {
            if img_obj.get("detail").and_then(Value::as_str) == Some("low") {
                return false;
            }
            let Some(url) = img_obj.get("url").and_then(Value::as_str) else {
                return false;
            };
            if let Some((mime, b64)) = parse_data_uri(url) {
                if is_supported_raster_mime(mime) {
                    if let Some((new_mime, new_b64)) = process_base64_image(b64, ctx) {
                        img_obj.insert(
                            "url".to_string(),
                            Value::String(format!("data:{new_mime};base64,{new_b64}")),
                        );
                    }
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Decodes a base64 image, optimizes it in memory, updates counters, and returns
/// `Some((media_type, new_base64))` if the payload was rewritten.
fn process_base64_image(b64: &str, ctx: &mut WalkContext<'_>) -> Option<(&'static str, String)> {
    let raw = decode_base64_flexible(b64)?;
    let optimized = optimize_bytes(&raw, "proxy-image", ctx.opts, None).ok()?;

    ctx.images_seen += 1;
    ctx.before_tokens = ctx.before_tokens.saturating_add(optimized.before_tokens);
    ctx.after_tokens = ctx.after_tokens.saturating_add(optimized.after_tokens);
    ctx.before_bytes = ctx.before_bytes.saturating_add(optimized.before_bytes);
    ctx.after_bytes = ctx.after_bytes.saturating_add(optimized.after_bytes);
    ctx.coordinate_maps.push(optimized.coordinate_map);

    if optimized.changed {
        let encoded_b64 = BASE64_STD.encode(&optimized.bytes);
        if ctx.provider == Provider::Anthropic {
            ctx.max_base64_len = ctx.max_base64_len.max(encoded_b64.len());
        }
        ctx.images_optimized += 1;
        Some((optimized.media_type, encoded_b64))
    } else {
        if ctx.provider == Provider::Anthropic {
            ctx.max_base64_len = ctx.max_base64_len.max(b64.len());
        }
        None
    }
}

fn decode_base64_flexible(input: &str) -> Option<Vec<u8>> {
    if let Ok(bytes) = BASE64_STD.decode(input) {
        return Some(bytes);
    }
    let compact: String = input.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    BASE64_STD.decode(&compact).ok()
}

fn parse_data_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, b64) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, b64))
}

fn is_supported_raster_mime(mime: &str) -> bool {
    matches!(
        mime.trim().to_ascii_lowercase().as_str(),
        "image/png" | "image/jpeg" | "image/jpg" | "image/webp"
    )
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn is_hop_by_hop_request_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "host"
            | "content-length"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "upgrade"
    )
}

fn is_hop_by_hop_response_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "upgrade"
    )
}

fn join_upstream_url(base: &str, path_and_query: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/v1")
        && (path_and_query == "/v1"
            || path_and_query.starts_with("/v1/")
            || path_and_query.starts_with("/v1?"))
    {
        format!("{base}{}", &path_and_query[3..])
    } else {
        format!("{base}{path_and_query}")
    }
}

/// Remaps computer-use click/drag coordinates in a non-streaming Anthropic or OpenAI JSON response
/// from optimized image space back to original screen pixels.
///
/// Handles:
/// - Anthropic Messages API: `content[].type == "tool_use"` with `name == "computer"`
///   (`input.coordinate: [x, y]` and `input.start_coordinate: [x, y]`).
/// - OpenAI Responses API: `output[].type == "computer_call"`
///   (`action.x`, `action.y`, and `action.path: [{ x, y }, ...]`).
///
/// Returns `(response_bytes, remapped_point_count)`. Fails open on invalid JSON or non-matching
/// responses.
pub fn remap_response_coordinates(body: &[u8], cmap: CoordinateMap) -> (Vec<u8>, usize) {
    if cmap.is_identity() {
        return (body.to_vec(), 0);
    }

    if !contains_subslice(body, b"coordinate") && !contains_subslice(body, b"computer_call") {
        return (body.to_vec(), 0);
    }

    let mut root: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return (body.to_vec(), 0),
    };

    let mut remapped = 0usize;

    // Anthropic Messages API: content[].{type:"tool_use", name:"computer", input:{...}}
    if let Some(content) = root.get_mut("content").and_then(Value::as_array_mut) {
        for block in content {
            let is_computer_tool = block.get("type").and_then(Value::as_str) == Some("tool_use")
                && block.get("name").and_then(Value::as_str) == Some("computer");
            if !is_computer_tool {
                continue;
            }
            if let Some(input) = block.get_mut("input").and_then(Value::as_object_mut) {
                for key in ["coordinate", "start_coordinate"] {
                    if let Some(arr) = input.get_mut(key).and_then(Value::as_array_mut) {
                        if arr.len() == 2 {
                            if let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64()) {
                                let (ox, oy) = cmap.to_original(x, y);
                                arr[0] = json!(ox.round().max(0.0) as u64);
                                arr[1] = json!(oy.round().max(0.0) as u64);
                                remapped += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // OpenAI Responses API: output[].{type:"computer_call", action:{x, y, path:[{x, y}]}}
    if let Some(output) = root.get_mut("output").and_then(Value::as_array_mut) {
        for item in output {
            if item.get("type").and_then(Value::as_str) != Some("computer_call") {
                continue;
            }
            if let Some(action) = item.get_mut("action").and_then(Value::as_object_mut) {
                remapped += remap_xy_object(action, cmap);
                if let Some(path) = action.get_mut("path").and_then(Value::as_array_mut) {
                    for pt in path {
                        if let Some(pt_obj) = pt.as_object_mut() {
                            remapped += remap_xy_object(pt_obj, cmap);
                        }
                    }
                }
            }
        }
    }

    if remapped == 0 {
        (body.to_vec(), 0)
    } else {
        match serde_json::to_vec(&root) {
            Ok(bytes) => (bytes, remapped),
            Err(_) => (body.to_vec(), 0),
        }
    }
}

fn remap_xy_object(obj: &mut serde_json::Map<String, Value>, cmap: CoordinateMap) -> usize {
    let (Some(x), Some(y)) = (
        obj.get("x").and_then(Value::as_f64),
        obj.get("y").and_then(Value::as_f64),
    ) else {
        return 0;
    };
    let (ox, oy) = cmap.to_original(x, y);
    obj.insert("x".to_string(), json!(ox.round().max(0.0) as u64));
    obj.insert("y".to_string(), json!(oy.round().max(0.0) as u64));
    1
}
