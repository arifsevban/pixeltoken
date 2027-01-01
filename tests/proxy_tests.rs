use std::io::Cursor;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use futures_util::stream;
use http_body_util::BodyExt;
use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage};
use pixeltoken::model::{estimate_tokens, VisionModel};
use pixeltoken::optimize::CoordinateMap;
use pixeltoken::proxy::{
    build_router, remap_response_coordinates, rewrite_api_payload, Provider, ProxyConfig,
};
use serde_json::{json, Value};

fn make_noisy_png_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.put_pixel(
                x,
                y,
                Rgba([
                    ((x * 7 + y) % 251) as u8,
                    ((y * 11 + x) % 241) as u8,
                    ((x ^ y) % 199) as u8,
                    255,
                ]),
            );
        }
    }
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

#[test]
fn from_api_model_id_maps_late_2026_models() {
    assert_eq!(
        VisionModel::from_api_model_id("claude-opus-5-6", VisionModel::Openai),
        VisionModel::Claude
    );
    assert_eq!(
        VisionModel::from_api_model_id("claude-sonnet-4-7-20260401", VisionModel::Openai),
        VisionModel::Claude
    );
    assert_eq!(
        VisionModel::from_api_model_id("claude-haiku-4-5-20251001", VisionModel::Claude),
        VisionModel::ClaudeLegacy
    );
    assert_eq!(
        VisionModel::from_api_model_id("claude-3-5-sonnet-20241022", VisionModel::Claude),
        VisionModel::ClaudeLegacy
    );
    assert_eq!(
        VisionModel::from_api_model_id("gpt-6.3-astra", VisionModel::Claude),
        VisionModel::Gpt63Astra
    );
    assert_eq!(
        VisionModel::from_api_model_id("gpt-4o-2024-11-20", VisionModel::Claude),
        VisionModel::Openai
    );
    assert_eq!(
        VisionModel::from_api_model_id("gpt-4.1-mini", VisionModel::Claude),
        VisionModel::OpenaiPatch
    );
    assert_eq!(
        VisionModel::from_api_model_id("gemini-4-neon", VisionModel::Claude),
        VisionModel::Gemini
    );
    assert_eq!(
        VisionModel::from_api_model_id("gemini-2.5-pro", VisionModel::Claude),
        VisionModel::Gemini25
    );
    assert_eq!(
        VisionModel::from_api_model_id("qwen3-vl-72b", VisionModel::Claude),
        VisionModel::Qwen
    );
    assert_eq!(
        VisionModel::from_api_model_id("unknown-custom-model", VisionModel::Gpt63Astra),
        VisionModel::Gpt63Astra
    );
}

#[test]
fn non_image_malformed_and_low_detail_payloads_pass_through_untouched() {
    let cfg = ProxyConfig::default();

    let text_only = br#"{"model":"claude-opus-5-6","messages":[{"role":"user","content":"hi"}]}"#;
    let out = rewrite_api_payload(text_only, Provider::Anthropic, &cfg);
    assert!(!out.modified);
    assert_eq!(out.images_seen, 0);
    assert_eq!(out.body, text_only);

    let malformed = br#"{"model":"claude-opus-5-6","broken":"base64""#;
    let out_bad = rewrite_api_payload(malformed, Provider::Anthropic, &cfg);
    assert!(!out_bad.modified);
    assert_eq!(out_bad.body, malformed);

    let png_b64 = BASE64_STD.encode(make_noisy_png_bytes(1024, 1024));
    let low_detail = serde_json::to_vec(&json!({
        "model": "gpt-6.3-astra",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": {
                    "url": format!("data:image/png;base64,{png_b64}"),
                    "detail": "low"
                }
            }]
        }]
    }))
    .unwrap();
    let out_low = rewrite_api_payload(&low_detail, Provider::OpenAi, &cfg);
    assert!(!out_low.modified);
    assert_eq!(out_low.images_seen, 0);
}

#[test]
fn anthropic_20_image_cap_and_astra_272k_cliff_emit_warnings() {
    let cfg = ProxyConfig::default();
    let tiny_b64 = BASE64_STD.encode(make_noisy_png_bytes(32, 32));

    let blocks: Vec<Value> = (0..21)
        .map(|_| {
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": tiny_b64
                }
            })
        })
        .collect();
    let anthropic_body = serde_json::to_vec(&json!({
        "model": "claude-opus-5-6",
        "messages": [{ "role": "user", "content": blocks }]
    }))
    .unwrap();

    let out = rewrite_api_payload(&anthropic_body, Provider::Anthropic, &cfg);
    assert_eq!(out.images_seen, 21);
    assert!(
        out.warnings.iter().any(|w| w.contains(">20")),
        "expected >20 image warning, got {:?}",
        out.warnings
    );

    let huge_text = "x".repeat(1_200_000);
    let astra_body = serde_json::to_vec(&json!({
        "model": "gpt-6.3-astra",
        "input": [{
            "role": "user",
            "content": [
                { "type": "input_text", "text": huge_text },
                { "type": "input_image", "image_url": format!("data:image/png;base64,{tiny_b64}") }
            ]
        }]
    }))
    .unwrap();
    let out_astra = rewrite_api_payload(&astra_body, Provider::OpenAi, &cfg);
    assert_eq!(out_astra.model, VisionModel::Gpt63Astra);
    assert!(
        out_astra.warnings.iter().any(|w| w.contains("272K")),
        "expected 272K cliff warning, got {:?}",
        out_astra.warnings
    );
}

#[derive(Default)]
struct CapturedRequest {
    path: String,
    api_key: Option<String>,
    anthropic_version: Option<String>,
    authorization: Option<String>,
    body: Vec<u8>,
}

async fn spawn_mock_upstream(sse: bool) -> (SocketAddr, Arc<Mutex<Option<CapturedRequest>>>) {
    let captured: Arc<Mutex<Option<CapturedRequest>>> = Arc::new(Mutex::new(None));
    let state = (captured.clone(), sse);

    let app = Router::new()
        .fallback(any(
            |State((cap, is_sse)): State<(Arc<Mutex<Option<CapturedRequest>>>, bool)>,
             req: Request| async move {
                let (parts, body) = req.into_parts();
                let bytes = body.collect().await.unwrap().to_bytes().to_vec();
                *cap.lock().unwrap() = Some(CapturedRequest {
                    path: parts.uri.path().to_string(),
                    api_key: parts
                        .headers
                        .get("x-api-key")
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string),
                    anthropic_version: parts
                        .headers
                        .get("anthropic-version")
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string),
                    authorization: parts
                        .headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string),
                    body: bytes,
                });

                if is_sse {
                    let chunks: Vec<Result<bytes::Bytes, std::io::Error>> = vec![
                        Ok(bytes::Bytes::from_static(
                            b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
                        )),
                        Ok(bytes::Bytes::from_static(
                            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                        )),
                    ];
                    let mut resp = Response::new(Body::from_stream(stream::iter(chunks)));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        HeaderName::from_static("content-type"),
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                } else {
                    let mut resp = Response::new(Body::from(r#"{"id":"resp_ok"}"#));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        HeaderName::from_static("content-type"),
                        HeaderValue::from_static("application/json"),
                    );
                    resp
                }
            },
        ))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, captured)
}

async fn spawn_proxy(cfg: ProxyConfig) -> SocketAddr {
    let app = build_router(cfg);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

#[tokio::test]
async fn anthropic_proxy_rewrites_nested_tool_result_image_and_streams_sse() {
    let (upstream_addr, captured) = spawn_mock_upstream(true).await;
    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    // 2576x1449 is Claude Opus 5.6's 4,784-token full high-res cap.
    let raw_png = make_noisy_png_bytes(2576, 1449);
    let b64 = BASE64_STD.encode(&raw_png);
    let payload = json!({
        "model": "claude-opus-5-6",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_01",
                "content": [{
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64
                    }
                }]
            }]
        }]
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-api-key", "sk-ant-test-key")
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&payload).unwrap())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-model")
            .and_then(|v| v.to_str().ok()),
        Some("claude")
    );
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-tokens-before")
            .and_then(|v| v.to_str().ok()),
        Some("4784")
    );
    let after_tok: u64 = resp
        .headers()
        .get("x-pixeltoken-tokens-after")
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        after_tok <= 1600,
        "expected <= 1600 tokens, got {after_tok}"
    );

    let sse_text = resp.text().await.unwrap();
    assert!(sse_text.contains("event: message_start"));
    assert!(sse_text.contains("event: message_stop"));

    // Verify upstream received preserved auth headers and an optimized image.
    let req = captured.lock().unwrap().take().expect("upstream hit");
    assert_eq!(req.path, "/v1/messages");
    assert_eq!(req.api_key.as_deref(), Some("sk-ant-test-key"));
    assert_eq!(req.anthropic_version.as_deref(), Some("2023-06-01"));

    let upstream_json: Value = serde_json::from_slice(&req.body).unwrap();
    let new_b64 = upstream_json["messages"][0]["content"][0]["content"][0]["source"]["data"]
        .as_str()
        .unwrap();
    let decoded = BASE64_STD.decode(new_b64).unwrap();
    let img = image::load_from_memory(&decoded).unwrap();
    let (nw, nh) = img.dimensions();
    let est = estimate_tokens(VisionModel::Claude, nw, nh).unwrap();
    assert!(est.tokens <= 1600);
    assert!(nw < 2576 && nh < 1449);
}

#[tokio::test]
async fn openai_responses_api_rewrites_input_image_for_gpt_63_astra() {
    let (upstream_addr, captured) = spawn_mock_upstream(false).await;
    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1200),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    // 2048x2048 on GPT-6.3 Astra costs 3,000 tokens at high detail.
    let raw_png = make_noisy_png_bytes(2048, 2048);
    let b64 = BASE64_STD.encode(&raw_png);
    let payload = json!({
        "model": "gpt-6.3-astra",
        "input": [{
            "role": "user",
            "content": [{
                "type": "input_image",
                "image_url": format!("data:image/png;base64,{b64}")
            }]
        }]
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/responses"))
        .header("authorization", "Bearer sk-openai-test")
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&payload).unwrap())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-model")
            .and_then(|v| v.to_str().ok()),
        Some("gpt-6.3-astra")
    );
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-tokens-before")
            .and_then(|v| v.to_str().ok()),
        Some("3000")
    );

    let req = captured.lock().unwrap().take().expect("upstream hit");
    assert_eq!(req.path, "/v1/responses");
    assert_eq!(req.authorization.as_deref(), Some("Bearer sk-openai-test"));

    let upstream_json: Value = serde_json::from_slice(&req.body).unwrap();
    let data_uri = upstream_json["input"][0]["content"][0]["image_url"]
        .as_str()
        .unwrap();
    let new_b64 = data_uri
        .strip_prefix("data:image/png;base64,")
        .expect("data URI preserved");
    let decoded = BASE64_STD.decode(new_b64).unwrap();
    let img = image::load_from_memory(&decoded).unwrap();
    let (nw, nh) = img.dimensions();
    let est = estimate_tokens(VisionModel::Gpt63Astra, nw, nh).unwrap();
    assert!(est.tokens <= 1200, "expected <= 1200, got {}", est.tokens);
}

#[tokio::test]
async fn proxy_health_endpoint_returns_ok_json() {
    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        quiet: true,
        ..Default::default()
    })
    .await;

    let resp = reqwest::get(format!("http://{proxy_addr}/_pixeltoken/health"))
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["budget"], 1600);
}

#[test]
fn remap_response_coordinates_handles_anthropic_and_openai_computer_calls() {
    let cmap = CoordinateMap {
        crop_x: 100,
        crop_y: 50,
        cropped_width: 1600,
        cropped_height: 800,
        scale_x: 0.5,
        scale_y: 0.5,
    };

    // Anthropic Messages API: remap `computer` tool_use, ignore unrelated tools.
    let anthropic_resp = serde_json::to_vec(&json!({
        "id": "msg_01",
        "content": [
            {
                "type": "tool_use",
                "name": "computer",
                "input": {
                    "action": "left_click_drag",
                    "start_coordinate": [100, 100],
                    "coordinate": [400, 200]
                }
            },
            {
                "type": "tool_use",
                "name": "custom_tool",
                "input": { "coordinate": [10, 20] }
            }
        ]
    }))
    .unwrap();
    let (out, count) = remap_response_coordinates(&anthropic_resp, cmap);
    assert_eq!(count, 2);
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(
        v["content"][0]["input"]["start_coordinate"],
        json!([300, 250])
    );
    assert_eq!(v["content"][0]["input"]["coordinate"], json!([900, 450]));
    assert_eq!(v["content"][1]["input"]["coordinate"], json!([10, 20]));

    // OpenAI Responses API: remap `computer_call` action x/y and drag path points.
    let openai_resp = serde_json::to_vec(&json!({
        "id": "resp_01",
        "output": [{
            "type": "computer_call",
            "action": {
                "type": "drag",
                "x": 400,
                "y": 200,
                "path": [{ "x": 100, "y": 50 }, { "x": 400, "y": 200 }]
            }
        }]
    }))
    .unwrap();
    let (out_oai, count_oai) = remap_response_coordinates(&openai_resp, cmap);
    assert_eq!(count_oai, 3);
    let vo: Value = serde_json::from_slice(&out_oai).unwrap();
    assert_eq!(vo["output"][0]["action"]["x"], 900);
    assert_eq!(vo["output"][0]["action"]["y"], 450);
    assert_eq!(vo["output"][0]["action"]["path"][0]["x"], 300);
    assert_eq!(vo["output"][0]["action"]["path"][0]["y"], 150);
}

#[tokio::test]
async fn proxy_exposes_coord_map_header_and_remaps_non_streaming_anthropic_click() {
    let app_upstream = Router::new().fallback(any(|req: Request| async move {
        // Fully drain the request body so Windows Winsock does not emit TCP RST on close.
        let _ = req.into_body().collect().await;
        // Model sees the resized image (~1484x835) and clicks near its exact center (742, 417).
        let body = json!({
            "id": "msg_click",
            "content": [{
                "type": "tool_use",
                "name": "computer",
                "input": {
                    "action": "left_click",
                    "coordinate": [742, 417]
                }
            }]
        })
        .to_string();
        let mut resp = Response::new(Body::from(body));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("application/json"),
        );
        resp
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app_upstream).await.unwrap();
    });

    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    let raw_png = make_noisy_png_bytes(3840, 2160);
    let b64 = BASE64_STD.encode(&raw_png);
    let payload = json!({
        "model": "claude-opus-5-6",
        "max_tokens": 256,
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64
                }
            }]
        }]
    });

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-api-key", "sk-test")
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&payload).unwrap())
        .send()
        .await
        .unwrap();

    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        let body = resp.text().await.unwrap_or_default();
        panic!("expected 200 OK, got {status}: {body}");
    }
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-coords-remapped")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let coord_header = resp
        .headers()
        .get("x-pixeltoken-coord-map")
        .and_then(|v| v.to_str().ok())
        .expect("x-pixeltoken-coord-map header must be present");
    let cmap: CoordinateMap = serde_json::from_str(coord_header).unwrap();
    assert!(cmap.scale_x < 0.5 && cmap.scale_y < 0.5);

    let json_body: Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    let coord = json_body["content"][0]["input"]["coordinate"]
        .as_array()
        .unwrap();
    let x = coord[0].as_u64().unwrap();
    let y = coord[1].as_u64().unwrap();
    // Should map back near center of 3840x2160 (~1920, ~1080), NOT stay at (742, 417).
    assert!(
        (1900..=1940).contains(&x) && (1060..=1100).contains(&y),
        "expected click near (1920, 1080), got ({x}, {y})"
    );
}

#[tokio::test]
async fn streaming_sse_remaps_anthropic_and_openai_coordinates_and_fails_open() {
    use futures_util::StreamExt;
    use pixeltoken::proxy::remap_sse_byte_stream;

    let cmap = CoordinateMap {
        crop_x: 100,
        crop_y: 50,
        cropped_width: 1600,
        cropped_height: 800,
        scale_x: 0.5,
        scale_y: 0.5,
    };

    // Anthropic SSE with split input_json_delta chunks + normal text delta + malformed computer block.
    let anthropic_sse = concat!(
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Clicking...\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"name\":\"computer\",\"id\":\"t1\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"action\\\":\\\"left_click\\\",\\\"coordi\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"nate\\\":[400,200]}\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"name\":\"computer\",\"id\":\"t2\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{not-valid-json\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
    );

    // Feed in tiny chunks to verify cross-chunk framing works cleanly.
    let chunks: Vec<Result<bytes::Bytes, std::io::Error>> = anthropic_sse
        .as_bytes()
        .chunks(29)
        .map(|c| Ok(bytes::Bytes::copy_from_slice(c)))
        .collect();
    let out_stream = remap_sse_byte_stream(stream::iter(chunks), cmap);
    let collected: Vec<u8> = out_stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .flat_map(|r| r.unwrap().to_vec())
        .collect();
    let out_text = String::from_utf8(collected).unwrap();

    assert!(out_text.contains("Clicking..."));
    assert!(
        out_text.contains("[900,450]"),
        "expected remapped coordinate [900,450], got:\n{out_text}"
    );
    assert!(
        out_text.contains("{not-valid-json"),
        "malformed tool_use JSON must fail open verbatim"
    );

    // OpenAI Responses SSE: computer_call output_item.done + function_call_arguments.done
    let openai_sse = concat!(
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"computer_call\",\"action\":{\"type\":\"drag\",\"x\":400,\"y\":200,\"path\":[{\"x\":100,\"y\":50}]}}}\n\n",
        "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"name\":\"computer\",\"arguments\":\"{\\\"coordinate\\\":[400,200]}\"}\n\n",
    );
    let oai_stream = remap_sse_byte_stream(
        stream::iter(vec![Ok::<_, std::io::Error>(bytes::Bytes::from(
            openai_sse,
        ))]),
        cmap,
    );
    let oai_bytes: Vec<u8> = oai_stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .flat_map(|r| r.unwrap().to_vec())
        .collect();
    let oai_text = String::from_utf8(oai_bytes).unwrap();
    assert!(oai_text.contains("\"x\":900"), "got:\n{oai_text}");
    assert!(oai_text.contains("\"y\":450"), "got:\n{oai_text}");
    assert!(oai_text.contains("\"x\":300"), "got:\n{oai_text}");
    assert!(oai_text.contains("[900,450]"), "got:\n{oai_text}");
}

#[tokio::test]
async fn proxy_decodes_gzip_request_and_marks_mixed_multi_image_scope() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let (upstream_addr, captured) = spawn_mock_upstream(false).await;
    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    let big_b64 = BASE64_STD.encode(make_noisy_png_bytes(1920, 1080));
    let small_b64 = BASE64_STD.encode(make_noisy_png_bytes(200, 200));
    let json_bytes = serde_json::to_vec(&json!({
        "model": "claude-opus-5-6",
        "max_tokens": 128,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": big_b64 } },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": small_b64 } }
            ]
        }]
    }))
    .unwrap();

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&json_bytes).unwrap();
    let gz_body = enc.finish().unwrap();

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-api-key", "sk-test")
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .header("content-encoding", "gzip")
        .body(gz_body)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-coord-map-scope")
            .and_then(|v| v.to_str().ok()),
        Some("last-image")
    );
    assert!(resp.headers().get("x-pixeltoken-coord-maps").is_some());
    assert!(resp
        .headers()
        .get("x-pixeltoken-warning")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|w| w.contains("last image")));

    let req = captured.lock().unwrap().take().expect("upstream hit");
    assert_eq!(req.path, "/v1/messages");
    let up_json: Value = serde_json::from_slice(&req.body).expect("decompressed JSON forwarded");
    assert_eq!(
        up_json["messages"][0]["content"].as_array().unwrap().len(),
        2
    );
}

#[tokio::test]
async fn proxy_strips_accept_encoding_so_json_coordinates_still_remap() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let app_upstream = Router::new().fallback(any(|req: Request| async move {
        let accepts_gzip = req
            .headers()
            .get("accept-encoding")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.to_ascii_lowercase().contains("gzip"));
        let _ = req.into_body().collect().await;

        let body = json!({
            "id": "msg_click_enc",
            "content": [{
                "type": "tool_use",
                "name": "computer",
                "input": {
                    "action": "left_click",
                    "coordinate": [742, 417]
                }
            }]
        })
        .to_string();

        if accepts_gzip {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(body.as_bytes()).unwrap();
            let gz = enc.finish().unwrap();
            let mut resp = Response::new(Body::from(gz));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("application/json"),
            );
            resp.headers_mut().insert(
                HeaderName::from_static("content-encoding"),
                HeaderValue::from_static("gzip"),
            );
            resp
        } else {
            let mut resp = Response::new(Body::from(body));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("application/json"),
            );
            resp
        }
    }));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app_upstream).await.unwrap();
    });

    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    let b64 = BASE64_STD.encode(make_noisy_png_bytes(3840, 2160));
    let payload = json!({
        "model": "claude-opus-5-6",
        "max_tokens": 256,
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64
                }
            }]
        }]
    });

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-api-key", "sk-test")
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .header("accept-encoding", "gzip, deflate")
        .body(serde_json::to_vec(&payload).unwrap())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert!(
        resp.headers().get("content-encoding").is_none(),
        "proxy should not receive gzip-encoded response from upstream"
    );
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-coords-remapped")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let body: Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
    let coord = body["content"][0]["input"]["coordinate"]
        .as_array()
        .unwrap();
    let x = coord[0].as_i64().unwrap();
    let y = coord[1].as_i64().unwrap();
    assert!((x - 1920).abs() <= 20, "expected remapped x ~1920, got {x}");
    assert!((y - 1080).abs() <= 20, "expected remapped y ~1080, got {y}");
}

#[tokio::test]
async fn proxy_strips_accept_encoding_so_sse_coordinates_still_remap() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let app_upstream = Router::new().fallback(any(|req: Request| async move {
        let accepts_gzip = req
            .headers()
            .get("accept-encoding")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.to_ascii_lowercase().contains("gzip"));
        let _ = req.into_body().collect().await;

        let sse_payload = concat!(
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"computer\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"action\\\":\\\"left_click\\\",\\\"coordinate\\\":[742,417]}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        );

        if accepts_gzip {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(sse_payload.as_bytes()).unwrap();
            let gz = enc.finish().unwrap();
            let mut resp = Response::new(Body::from(gz));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("text/event-stream"),
            );
            resp.headers_mut().insert(
                HeaderName::from_static("content-encoding"),
                HeaderValue::from_static("gzip"),
            );
            resp
        } else {
            let chunks: Vec<Result<bytes::Bytes, std::io::Error>> =
                vec![Ok(bytes::Bytes::from_static(sse_payload.as_bytes()))];
            let mut resp = Response::new(Body::from_stream(stream::iter(chunks)));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("text/event-stream"),
            );
            resp
        }
    }));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app_upstream).await.unwrap();
    });

    let proxy_addr = spawn_proxy(ProxyConfig {
        budget: Some(1600),
        crop_borders: false,
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        quiet: true,
        ..Default::default()
    })
    .await;

    let b64 = BASE64_STD.encode(make_noisy_png_bytes(3840, 2160));
    let payload = json!({
        "model": "claude-opus-5-6",
        "max_tokens": 256,
        "stream": true,
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64
                }
            }]
        }]
    });

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-api-key", "sk-test")
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .header("accept-encoding", "gzip")
        .body(serde_json::to_vec(&payload).unwrap())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert!(
        resp.headers().get("content-encoding").is_none(),
        "proxy should not receive gzip-encoded SSE from upstream"
    );
    assert_eq!(
        resp.headers()
            .get("x-pixeltoken-stream-remap")
            .and_then(|v| v.to_str().ok()),
        Some("active")
    );
    let text = resp.text().await.unwrap();
    assert!(
        !text.contains("[742,417]"),
        "expected unremapped coordinate to be replaced, got:\n{text}"
    );
    assert!(
        text.contains("1920") || text.contains("1919") || text.contains("1921"),
        "expected remapped x near 1920 in SSE output, got:\n{text}"
    );
}
