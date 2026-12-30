use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use image::GenericImageView;

use pixeltoken::bench::benchmark_dir;
use pixeltoken::crop::CropConfig;
use pixeltoken::mcp;
use pixeltoken::model::{estimate_all, estimate_tokens, TokenEstimate, VisionModel};
use pixeltoken::optimize::{optimize_file, OptimizeOptions, OutputFormat};

#[derive(Debug, Parser)]
#[command(
    name = "pixeltoken",
    version,
    about = "Cut vision LLM token costs with ViT tile-aligned resizing, smart border cropping, and an MCP server."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect vision token cost and ViT tile waste for an image (or raw WxH dimensions).
    Inspect {
        /// Path to an image file (PNG, JPEG, or WebP).
        #[arg(required_unless_present = "dims")]
        path: Option<PathBuf>,

        /// Inspect raw dimensions without a file, e.g. --dims 1920x1080.
        #[arg(long, value_name = "WxH")]
        dims: Option<String>,

        /// Filter to a single vision model.
        #[arg(short, long, value_enum)]
        model: Option<VisionModel>,

        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Optimize an image for a target vision model (tile-aligned resize + optional border crop).
    Optimize {
        /// Source image path.
        input: PathBuf,

        /// Destination path (defaults to <stem>.pixeltoken.<ext>).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Target vision model tokenizer.
        #[arg(short, long, value_enum, default_value_t = VisionModel::Claude)]
        model: VisionModel,

        /// Optional hard vision token cap.
        #[arg(short, long, value_name = "TOKENS")]
        budget: Option<u64>,

        /// Disable uniform dead-border trimming.
        #[arg(long)]
        no_crop: bool,

        /// Output image format.
        #[arg(short, long, value_enum, default_value_t = OutputFormat::Auto)]
        format: OutputFormat,

        /// JPEG quality (1-100) when writing JPEG output.
        #[arg(long, default_value_t = 88)]
        quality: u8,

        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Benchmark token savings across all images in a directory (dry-run, does not modify files).
    Bench {
        /// Directory containing PNG/JPEG/WebP images.
        dir: PathBuf,

        /// Target vision model tokenizer.
        #[arg(short, long, value_enum, default_value_t = VisionModel::Openai)]
        model: VisionModel,

        /// Optional hard vision token cap.
        #[arg(short, long, value_name = "TOKENS")]
        budget: Option<u64>,

        /// Disable uniform dead-border trimming.
        #[arg(long)]
        no_crop: bool,

        /// Print a GitHub-flavored Markdown table.
        #[arg(long)]
        markdown: bool,

        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Run a stdio JSON-RPC 2.0 MCP server for Claude Code, Cursor, Codex, and other agents.
    Mcp,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(msg) = run(cli) {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Inspect {
            path,
            dims,
            model,
            json,
        } => {
            let (label, w, h) = if let Some(d) = dims {
                let (w, h) = parse_dims(&d)?;
                (format!("{w}x{h}"), w, h)
            } else {
                let p = path.ok_or_else(|| "Provide an image path or --dims WxH".to_string())?;
                let img = pixeltoken::io::open_with_orientation(&p).map_err(|e| e.to_string())?;
                let (w, h) = img.dimensions();
                (p.display().to_string(), w, h)
            };

            let estimates = match model {
                Some(m) => vec![estimate_tokens(m, w, h).map_err(|e| e.to_string())?],
                None => estimate_all(w, h).map_err(|e| e.to_string())?,
            };

            if json {
                let out = serde_json::json!({
                    "source": label,
                    "width": w,
                    "height": h,
                    "estimates": estimates,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                print_inspect_table(&label, w, h, &estimates);
            }
            Ok(())
        }

        Commands::Optimize {
            input,
            output,
            model,
            budget,
            no_crop,
            format,
            quality,
            json,
        } => {
            let opts = OptimizeOptions {
                model,
                max_tokens: budget,
                crop_borders: !no_crop,
                crop_config: CropConfig::default(),
                format,
                jpeg_quality: quality,
            };
            let report =
                optimize_file(&input, output.as_deref(), &opts).map_err(|e| e.to_string())?;

            if json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                println!(
                    "pixeltoken · {} ({})",
                    report.output_path,
                    report.model.display_name()
                );
                println!(
                    "  dims   : {}x{} -> {}x{}{}",
                    report.before_width,
                    report.before_height,
                    report.after_width,
                    report.after_height,
                    if report.crop_rect.is_some() {
                        " (borders trimmed)"
                    } else {
                        ""
                    }
                );
                println!(
                    "  tokens : {} -> {} (-{} tok, -{:.1}%)",
                    report.before_tokens,
                    report.after_tokens,
                    report.tokens_saved,
                    report.token_savings_pct
                );
                println!(
                    "  size   : {} -> {} ({:+.1}%)",
                    fmt_bytes(report.before_bytes),
                    fmt_bytes(report.after_bytes),
                    -report.byte_savings_pct
                );
            }
            Ok(())
        }

        Commands::Bench {
            dir,
            model,
            budget,
            no_crop,
            markdown,
            json,
        } => {
            let summary =
                benchmark_dir(&dir, model, budget, !no_crop).map_err(|e| e.to_string())?;

            if json {
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            } else if markdown {
                println!("| File | Before | After | Tokens Before | Tokens After | Saved |");
                println!("|---|---|---|---:|---:|---:|");
                for r in &summary.rows {
                    println!(
                        "| `{}` | {} | {} | {} | {} | -{:.1}% |",
                        r.file,
                        r.before_dims,
                        r.after_dims,
                        r.before_tokens,
                        r.after_tokens,
                        r.saved_pct
                    );
                }
                println!(
                    "| **Total ({} files)** | | | **{}** | **{}** | **-{:.1}%** |",
                    summary.files,
                    summary.total_before_tokens,
                    summary.total_after_tokens,
                    summary.total_saved_pct
                );
            } else {
                println!(
                    "Benchmark · {} ({} images)",
                    summary.model.display_name(),
                    summary.files
                );
                println!(
                    "{:<26} {:<11} {:<11} {:>8} {:>8} {:>8}",
                    "File", "Before", "After", "Tok In", "Tok Out", "Saved"
                );
                println!("{}", "-".repeat(78));
                for r in &summary.rows {
                    println!(
                        "{:<26} {:<11} {:<11} {:>8} {:>8} {:>7.1}%",
                        truncate(&r.file, 26),
                        r.before_dims,
                        r.after_dims,
                        r.before_tokens,
                        r.after_tokens,
                        r.saved_pct
                    );
                }
                println!("{}", "-".repeat(78));
                println!(
                    "{:<26} {:<11} {:<11} {:>8} {:>8} {:>7.1}%",
                    "TOTAL",
                    "",
                    "",
                    summary.total_before_tokens,
                    summary.total_after_tokens,
                    summary.total_saved_pct
                );
            }
            Ok(())
        }

        Commands::Mcp => mcp::run_stdio().map_err(|e| format!("MCP I/O error: {e}")),
    }
}

fn parse_dims(raw: &str) -> Result<(u32, u32), String> {
    let lower = raw.trim().to_ascii_lowercase();
    let (w_s, h_s) = lower
        .split_once('x')
        .ok_or_else(|| format!("invalid --dims '{raw}', expected WxH (e.g. 1920x1080)"))?;
    let w = w_s
        .parse::<u32>()
        .map_err(|_| format!("invalid width in '{raw}'"))?;
    let h = h_s
        .parse::<u32>()
        .map_err(|_| format!("invalid height in '{raw}'"))?;
    if w == 0 || h == 0 {
        return Err(format!("dimensions must be > 0, got '{raw}'"));
    }
    Ok((w, h))
}

fn print_inspect_table(label: &str, w: u32, h: u32, estimates: &[TokenEstimate]) {
    println!("pixeltoken inspect · {label} ({w}x{h})");
    println!(
        "{:<20} {:<11} {:<8} {:>8} {:>8}  Tile Snap Tip",
        "Model", "Effective", "Grid", "Tokens", "Waste"
    );
    println!("{}", "-".repeat(82));
    for e in estimates {
        let grid = match e.grid {
            Some((c, r)) => format!("{c}x{r}"),
            None => "-".to_string(),
        };
        let tip = match (&e.recommended_snap, &e.note) {
            (Some(s), _) => format!(
                "{}x{} -> {} tok (-{:.1}%)",
                s.width, s.height, s.tokens, s.savings_pct
            ),
            (None, Some(n)) => n.clone(),
            (None, None) => "-".to_string(),
        };
        println!(
            "{:<20} {:<11} {:<8} {:>8} {:>7.1}%  {}",
            e.model.display_name(),
            format!("{}x{}", e.effective_width, e.effective_height),
            grid,
            e.tokens,
            e.tile_waste_pct,
            tip
        );
    }
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1024 * 1024 {
        format!("{:.2} MB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
