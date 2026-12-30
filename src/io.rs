//! EXIF-orientation-aware image loading so phone photos match the orientation vision models see.

use std::io::Cursor;
use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};

use crate::{PixelTokenError, Result};

/// Decodes raw image bytes and applies embedded EXIF orientation (if present).
pub fn decode_with_orientation(
    bytes: &[u8],
    path_label: &str,
) -> Result<(DynamicImage, ImageFormat)> {
    let format = image::guess_format(bytes).unwrap_or(ImageFormat::Png);
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|source| PixelTokenError::Io {
            path: path_label.to_string(),
            source,
        })?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|source| PixelTokenError::Image {
            path: path_label.to_string(),
            source,
        })?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|source| PixelTokenError::Image {
        path: path_label.to_string(),
        source,
    })?;
    if let Some(orient) = orientation {
        img.apply_orientation(orient);
    }
    Ok((img, format))
}

/// Reads an image file from disk and applies embedded EXIF orientation (if present).
pub fn open_with_orientation(path: &Path) -> Result<DynamicImage> {
    let label = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|source| PixelTokenError::Io {
        path: label.clone(),
        source,
    })?;
    let (img, _) = decode_with_orientation(&bytes, &label)?;
    Ok(img)
}
