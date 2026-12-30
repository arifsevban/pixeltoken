use std::fs;
use std::path::PathBuf;

use image::{DynamicImage, Rgba, RgbaImage};
use pixeltoken::bench::benchmark_dir;
use pixeltoken::crop::{trim_dead_borders, CropConfig};
use pixeltoken::mcp::handle_json_line;
use pixeltoken::model::VisionModel;
use pixeltoken::optimize::{optimize_file, OptimizeOptions, OutputFormat};
use serde_json::Value;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pixeltoken-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_noisy_png(path: &PathBuf, w: u32, h: u32) {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.put_pixel(
                x,
                y,
                Rgba([(x % 251) as u8, (y % 241) as u8, ((x + y) % 199) as u8, 255]),
            );
        }
    }
    DynamicImage::ImageRgba8(img).save(path).unwrap();
}

#[test]
fn gemini_25_one_pixel_cliff_saves_75_percent_tokens() {
    let dir = temp_dir("gemini25-cliff");
    let src = dir.join("cliff.png");
    let dst = dir.join("cliff.opt.png");
    write_noisy_png(&src, 769, 769);

    let opts = OptimizeOptions {
        model: VisionModel::Gemini25,
        crop_borders: false,
        ..Default::default()
    };
    let report = optimize_file(&src, Some(&dst), &opts).unwrap();

    assert_eq!(report.before_tokens, 1032);
    assert_eq!(report.after_tokens, 258);
    assert_eq!((report.after_width, report.after_height), (768, 768));
    assert!((report.token_savings_pct - 75.0).abs() < 0.2);
    assert!(dst.exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gemini_3_reports_fixed_media_resolution_tokens() {
    let dir = temp_dir("gemini3-fixed");
    let src = dir.join("cliff.png");
    let dst = dir.join("cliff.opt.png");
    write_noisy_png(&src, 1200, 900);

    let opts = OptimizeOptions {
        model: VisionModel::Gemini,
        crop_borders: false,
        ..Default::default()
    };
    let report = optimize_file(&src, Some(&dst), &opts).unwrap();

    assert_eq!(report.before_tokens, 1120);
    assert_eq!(report.after_tokens, 1120);
    assert_eq!((report.after_width, report.after_height), (1200, 900));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn strict_default_crop_preserves_single_pixel_edge_indicator() {
    // 1920px wide image with a single contrasting pixel at (960, 10) (must never be trimmed).
    let mut img = RgbaImage::from_pixel(1920, 400, Rgba([13, 17, 23, 255]));
    img.put_pixel(960, 10, Rgba([255, 80, 80, 255]));
    let dyn_img = DynamicImage::ImageRgba8(img);
    let (_, rect) = trim_dead_borders(&dyn_img, CropConfig::default());
    let rect = rect.expect("blank bottom/sides trimmed around content");
    assert!(rect.x <= 960 && rect.x + rect.width > 960);
    assert!(rect.y <= 10 && rect.y + rect.height > 10);
}

#[test]
fn dead_border_crop_and_budget_optimize_ui_screenshot() {
    let dir = temp_dir("ui-crop");
    let src = dir.join("ui.png");
    let dst = dir.join("ui.opt.webp");

    let mut img = RgbaImage::from_pixel(1600, 1000, Rgba([13, 17, 23, 255]));
    for y in 250..750 {
        for x in 350..1250 {
            img.put_pixel(x, y, Rgba([230, 237, 243, 255]));
        }
    }
    DynamicImage::ImageRgba8(img).save(&src).unwrap();

    let opts = OptimizeOptions {
        model: VisionModel::Claude,
        max_tokens: Some(400),
        crop_borders: true,
        format: OutputFormat::Webp,
        ..Default::default()
    };
    let report = optimize_file(&src, Some(&dst), &opts).unwrap();

    assert!(report.crop_rect.is_some());
    assert!(report.after_tokens <= 400);
    assert!(report.after_tokens < report.before_tokens);
    assert!(dst.exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn directory_benchmark_aggregates_savings() {
    let dir = temp_dir("bench");
    write_noisy_png(&dir.join("a.png"), 513, 513);
    write_noisy_png(&dir.join("b.png"), 1025, 513);

    let summary = benchmark_dir(&dir, VisionModel::Openai, None, false).unwrap();
    assert_eq!(summary.files, 2);
    assert!(summary.total_after_tokens < summary.total_before_tokens);
    assert!(summary.total_saved_pct > 40.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcp_server_handles_initialize_list_and_tool_calls() {
    let dir = temp_dir("mcp");
    let src = dir.join("sample.png");
    write_noisy_png(&src, 769, 769);

    let init = handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .expect("initialize returns a response");
    let init_v: Value = serde_json::from_str(&init).unwrap();
    assert_eq!(init_v["result"]["serverInfo"]["name"], "pixeltoken");

    assert!(
        handle_json_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none()
    );

    let list = handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
    let list_v: Value = serde_json::from_str(&list).unwrap();
    assert_eq!(list_v["result"]["tools"].as_array().unwrap().len(), 2);

    let inspect_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "inspect_image_tokens",
            "arguments": { "path": src.to_string_lossy(), "model": "gemini-2.5" }
        }
    });
    let inspect_resp = handle_json_line(&inspect_req.to_string()).unwrap();
    let inspect_v: Value = serde_json::from_str(&inspect_resp).unwrap();
    let text = inspect_v["result"]["content"][0]["text"].as_str().unwrap();
    let payload: Value = serde_json::from_str(text).unwrap();
    assert_eq!(payload["estimate"]["tokens"], 1032);

    let out_path = dir.join("sample.opt.png");
    let opt_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "optimize_image",
            "arguments": {
                "path": src.to_string_lossy(),
                "output": out_path.to_string_lossy(),
                "model": "gemini-2.5",
                "crop_borders": false
            }
        }
    });
    let opt_resp = handle_json_line(&opt_req.to_string()).unwrap();
    let opt_v: Value = serde_json::from_str(&opt_resp).unwrap();
    let opt_text = opt_v["result"]["content"][0]["text"].as_str().unwrap();
    let opt_payload: Value = serde_json::from_str(opt_text).unwrap();
    assert_eq!(opt_payload["after_tokens"], 258);
    assert!(out_path.exists());

    let _ = fs::remove_dir_all(&dir);
}
