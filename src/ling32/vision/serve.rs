//! Vision serving bridge: decode base64/data-URI/file images, expand `<|image_pad|>` placeholders
//! in `Rendered.prompt_ids`, and compute 3D M-RoPE positions for the 7 MLA layers.

use super::preproc::{compute_mrope_positions, preprocess_image, PreprocessedImage};
use crate::ling32::chat::request::{ApiError, Rendered};
use base64::Engine;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct VisionReq {
    pub images: Vec<PreprocessedImage>,
    /// Start index in expanded `prompt_ids` for each image's contiguous `<|image_pad|>` span.
    pub spans: Vec<(usize, usize)>,
    /// 3D M-RoPE positions `[prompt_ids.len(), 3]` `(pt, ph, pw)`.
    pub pos_3d: Vec<[i32; 3]>,
    /// Offset added to sequential decode positions after prefill (`mrope_delta`).
    pub mrope_delta: i32,
}

const MAX_INPUT_PIXELS: u64 = 64_000_000;

fn decode_base64_image(b64: &str) -> Result<image::DynamicImage, ApiError> {
    let bytes = if b64.bytes().any(|b| b.is_ascii_whitespace()) {
        let clean: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .map_err(|e| ApiError::bad(format!("invalid base64 image: {e}")))?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| ApiError::bad(format!("invalid base64 image: {e}")))?
    };
    if let Ok(reader) = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format() {
        if let Ok((w0, h0)) = reader.into_dimensions() {
            if (w0 as u64) * (h0 as u64) > MAX_INPUT_PIXELS {
                return Err(ApiError::bad(format!(
                    "image {w0}x{h0} exceeds decode limit of {} MP",
                    MAX_INPUT_PIXELS / 1_000_000
                )));
            }
        }
    }
    image::load_from_memory(&bytes).map_err(|e| ApiError::bad(format!("failed to decode image bytes: {e}")))
}

fn decode_image_url(url: &str) -> Result<image::DynamicImage, ApiError> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let lower = rest.to_ascii_lowercase();
        let Some(pos) = lower.find(";base64,") else {
            return Err(ApiError::bad("image data URI must be base64-encoded"));
        };
        let b64 = &rest[pos + ";base64,".len()..];
        return decode_base64_image(b64);
    }
    if let Some(path) = trimmed.strip_prefix("file://") {
        return image::open(path).map_err(|e| ApiError::bad(format!("failed to open image {path}: {e}")));
    }
    if std::path::Path::new(trimmed).is_file() {
        return image::open(trimmed).map_err(|e| ApiError::bad(format!("failed to open image {trimmed}: {e}")));
    }
    Err(ApiError::bad("image_url must be a base64 data URI (data:image/...;base64,...) or local file path"))
}

/// Expand every single `<|image_pad|>` placeholder in `rendered.prompt_ids` into `num_tokens` copies
/// and attach `VisionReq` with exact 3D M-RoPE positions.
pub fn prepare(rendered: &mut Rendered, image_token_id: u32, max_tokens: usize, max_seq_len: usize) -> Result<(), ApiError> {
    if rendered.n_images == 0 {
        return Ok(());
    }
    let mut images = Vec::with_capacity(rendered.n_images);
    for (i, url_opt) in rendered.image_urls.iter().enumerate() {
        let url = url_opt
            .as_deref()
            .ok_or_else(|| ApiError::bad(format!("image[{i}] has no url")))?;
        let dyn_img = decode_image_url(url)?;
        let pre = preprocess_image(&dyn_img, max_tokens)
            .map_err(|e| ApiError::bad(format!("image[{i}] preprocess: {e:#}")))?;
        images.push(pre);
    }

    let mut expanded = Vec::with_capacity(rendered.prompt_ids.len() + images.iter().map(|x| x.num_tokens).sum::<usize>());
    let mut spans = Vec::with_capacity(images.len());
    let mut img_i = 0usize;
    for &tok in &rendered.prompt_ids {
        if tok == image_token_id && img_i < images.len() {
            let start = expanded.len();
            let nt = images[img_i].num_tokens;
            for _ in 0..nt {
                expanded.push(image_token_id);
            }
            spans.push((start, nt));
            img_i += 1;
        } else {
            expanded.push(tok);
        }
    }
    if max_seq_len > 0 && expanded.len() + 1 > max_seq_len {
        return Err(ApiError::bad(format!(
            "prompt with {} image(s) expanded to {} tokens, exceeding --max-seq-len {}",
            images.len(),
            expanded.len(),
            max_seq_len
        ))
        .code("context_length_exceeded"));
    }
    let grids: Vec<[usize; 3]> = images.iter().map(|x| x.grid_thw).collect();
    let (pos_3d, mrope_delta) = compute_mrope_positions(&expanded, image_token_id, &grids)
        .map_err(|e| ApiError::bad(format!("mrope: {e:#}")))?;
    rendered.prompt_ids = expanded;
    rendered.vision = Some(Arc::new(VisionReq { images, spans, pos_3d, mrope_delta }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_data_uri_handles_whitespace_and_case() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(32, 32, image::Rgb([10, 20, 30])));
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        // Inject RFC 2045 line breaks and uppercase ;BASE64,
        let wrapped = format!("data:image/png;BASE64,{}\r\n{}\n", &b64[..12], &b64[12..]);
        let decoded = decode_image_url(&wrapped).unwrap();
        assert_eq!(decoded.width(), 32);
        assert_eq!(decoded.height(), 32);
    }
}
