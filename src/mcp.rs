//! Zero-dependency stdio JSON-RPC 2.0 Model Context Protocol (MCP) server.
//!
//! Exposes two tools to MCP-compatible coding agents (Claude Code, Cursor, Codex, Windsurf):
//! - `inspect_image_tokens`: calculate exact vision tokens and tile waste across all providers.
//! - `optimize_image`: trim dead borders and snap/resize an image to a tile-aligned target or
//!   token budget before passing it to a multimodal model.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::str::FromStr;

use image::GenericImageView;
use serde_json::{json, Value};

use crate::model::{estimate_all, estimate_tokens, VisionModel};
use crate::optimize::{optimize_file, OptimizeOptions, OutputFormat};

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Runs the stdio JSON-RPC 2.0 MCP server loop until EOF.
pub fn run_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(reply) = handle_json_line(trimmed) {
            writeln!(out, "{reply}")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Processes a single JSON-RPC request line and returns an optional JSON response string.
/// Notifications (requests without `id`) return `None`.
pub fn handle_json_line(line: &str) -> Option<String> {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(err) => {
            let resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {err}") }
            });
            return Some(resp.to_string());
        }
    };

    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications without an id do not expect a response.
    let id = id?;

    let response = match method {
        "initialize" => ok_response(
            id,
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "pixeltoken",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        ),
        "ping" => ok_response(id, json!({})),
        "tools/list" => ok_response(id, tools_list()),
        "tools/call" => handle_tool_call(id, &params),
        _ => err_response(id, -32601, format!("Method not found: {method}")),
    };

    Some(response.to_string())
}

fn ok_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn err_response(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "inspect_image_tokens",
                "description": "Measure exact vision LLM token costs, ViT tile waste, and recommended tile-aligned dimensions for an image across Claude, OpenAI, Gemini, and Qwen-VL.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path to the image file (PNG, JPEG, or WebP)." },
                        "model": {
                            "type": "string",
                            "description": "Optional single model filter: claude, claude-legacy, gpt-6.3-astra, openai, openai-patch, gemini, gemini-2.5, or qwen. Omit to inspect all models."
                        }
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "optimize_image",
                "description": "Trim dead UI borders and resize an image to exact ViT tile boundaries or a token budget, returning before/after token and byte savings.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path to the source image." },
                        "output": { "type": "string", "description": "Optional destination path. Defaults to <stem>.pixeltoken.<ext> beside the source." },
                        "model": { "type": "string", "description": "Target vision model: claude, claude-legacy, gpt-6.3-astra, openai, openai-patch, gemini, gemini-2.5, or qwen.", "default": "claude" },
                        "max_tokens": { "type": "integer", "description": "Optional hard token cap." },
                        "crop_borders": { "type": "boolean", "description": "Trim uniform outer borders before resizing.", "default": true },
                        "format": { "type": "string", "description": "Output format: auto, png, jpeg, or webp.", "default": "auto" }
                    },
                    "required": ["path"]
                }
            }
        ]
    })
}

fn handle_tool_call(id: Value, params: &Value) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let result = match name {
        "inspect_image_tokens" => tool_inspect(&args),
        "optimize_image" => tool_optimize(&args),
        other => Err(format!("Unknown tool: {other}")),
    };

    match result {
        Ok(payload) => ok_response(
            id,
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }]
            }),
        ),
        Err(msg) => ok_response(
            id,
            json!({
                "isError": true,
                "content": [{ "type": "text", "text": msg }]
            }),
        ),
    }
}

fn tool_inspect(args: &Value) -> Result<Value, String> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required argument 'path'".to_string())?;
    let path = Path::new(path_str);
    let img = crate::io::open_with_orientation(path).map_err(|e| e.to_string())?;
    let (w, h) = img.dimensions();

    if let Some(model_str) = args.get("model").and_then(Value::as_str) {
        let model = VisionModel::from_str(model_str).map_err(|e| e.to_string())?;
        let est = estimate_tokens(model, w, h).map_err(|e| e.to_string())?;
        Ok(json!({
            "path": path_str,
            "width": w,
            "height": h,
            "estimate": est
        }))
    } else {
        let estimates = estimate_all(w, h).map_err(|e| e.to_string())?;
        Ok(json!({
            "path": path_str,
            "width": w,
            "height": h,
            "estimates": estimates
        }))
    }
}

fn tool_optimize(args: &Value) -> Result<Value, String> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required argument 'path'".to_string())?;
    let output_str = args.get("output").and_then(Value::as_str);
    let model_str = args
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("claude");
    let format_str = args.get("format").and_then(Value::as_str).unwrap_or("auto");

    let model = VisionModel::from_str(model_str).map_err(|e| e.to_string())?;
    let format = OutputFormat::from_str(format_str).map_err(|e| e.to_string())?;
    let max_tokens = args.get("max_tokens").and_then(Value::as_u64);
    let crop_borders = args
        .get("crop_borders")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let opts = OptimizeOptions {
        model,
        max_tokens,
        crop_borders,
        format,
        ..Default::default()
    };

    let report = optimize_file(Path::new(path_str), output_str.map(Path::new), &opts)
        .map_err(|e| e.to_string())?;

    serde_json::to_value(report).map_err(|e| e.to_string())
}
