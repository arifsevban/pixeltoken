//! Transparent local vision API proxy, exact 2026 multimodal token estimator, strict
//! dead-border cropper, 1:1 computer-use coordinate mapper, and stdio MCP server.

pub mod bench;
pub mod crop;
pub mod io;
pub mod mcp;
pub mod model;
pub mod optimize;
pub mod proxy;

use thiserror::Error;

/// Errors returned by `pixeltoken` library operations.
#[derive(Debug, Error)]
pub enum PixelTokenError {
    #[error("failed to read or write file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to decode or encode image '{path}': {source}")]
    Image {
        path: String,
        #[source]
        source: image::ImageError,
    },

    #[error("invalid image dimensions: {0}x{1}")]
    InvalidDimensions(u32, u32),

    #[error(
        "unknown model '{0}'; expected one of: claude, claude-legacy, gpt-6.3-astra, openai, openai-patch, gemini, gemini-2.5, qwen"
    )]
    UnknownModel(String),

    #[error("unknown output format '{0}'; expected one of: auto, png, jpeg, webp")]
    UnknownFormat(String),

    #[error("token budget {0} is below the minimum possible cost ({1}) for {2}")]
    BudgetTooLow(u64, u64, String),
}

pub type Result<T> = std::result::Result<T, PixelTokenError>;
