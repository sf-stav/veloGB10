//! `kimi31::vision::serve` — OpenAI multimodal image decoding, `<|media_pad|>` token expansion,
//! and prefix-aware VL digest computation for `Kimi-K3.1-Pro`.

use super::preproc::{preprocess_dynamic_image, PreprocessedImage, DEFAULT_IN_PATCH_LIMIT};
use crate::kimi31::chat::ImagePromptSpec;
use anyhow::{bail, ensure, Context, Result};
use base64::Engine as _;
use std::sync::Arc;

const MAX_INPUT_PIXELS: u64 = 64_000_000;
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_IMAGES_PER_REQUEST: usize = 32;

/// Prepared multimodal attachments for a single chat completion request.
#[derive(Clone, Debug)]
pub struct VisionReq {
    pub images: Vec<PreprocessedImage>,
    /// `(span_start, num_tokens)` in the expanded `prompt_ids` for each image (strictly ascending, disjoint).
    pub spans: Vec<(usize, usize)>,
}

impl VisionReq {
    /// Deterministic VL digest covering ONLY the images that overlap `[0..prefix_len)`.
    /// Returns `0` if no image starts before `prefix_len` (allowing text-only system prompts
    /// before the first image to hit shared pinned PrefixCache slots!).
    pub fn digest_up_to(&self, prefix_len: usize) -> u64 {
        let mut parts: Vec<[u8; 24]> = Vec::new();
        for (img, &(start, len)) in self.images.iter().zip(self.spans.iter()) {
            if start >= prefix_len {
                break;
            }
            // Include covered token count so a prefix stopping mid-image never collides with a full image.
            let covered = (prefix_len - start).min(len);
            let mut rec = [0u8; 24];
            rec[0..8].copy_from_slice(&(start as u64).to_le_bytes());
            rec[8..16].copy_from_slice(&(covered as u64).to_le_bytes());
            rec[16..24].copy_from_slice(&img.digest.to_le_bytes());
            parts.push(rec);
        }
        if parts.is_empty() {
            return 0;
        }
        let refs: Vec<&[u8]> = parts.iter().map(|r| r.as_slice()).collect();
        crate::prefix_pool::hash_vl_tag(&refs)
    }

    /// Full-prompt VL digest covering all images in this request.
    pub fn full_digest(&self) -> u64 {
        self.digest_up_to(usize::MAX)
    }

    /// Return the indices of images whose token span overlaps `[chunk_start .. chunk_end)`.
    pub fn overlapping_images(&self, chunk_start: usize, chunk_end: usize) -> Vec<usize> {
        self.spans
            .iter()
            .enumerate()
            .filter_map(|(i, &(s, len))| {
                let e = s + len;
                (s < chunk_end && e > chunk_start).then_some(i)
            })
            .collect()
    }
}

fn decode_image_bytes(bytes: &[u8]) -> Result<image::DynamicImage> {
    ensure!(
        bytes.len() <= MAX_IMAGE_BYTES,
        "image payload {} bytes exceeds {} MiB limit",
        bytes.len(),
        MAX_IMAGE_BYTES / (1024 * 1024)
    );
    if let Ok(reader) = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format() {
        if let Ok((w0, h0)) = reader.into_dimensions() {
            ensure!(
                (w0 as u64) * (h0 as u64) <= MAX_INPUT_PIXELS,
                "image {w0}x{h0} exceeds decode limit of {} MP",
                MAX_INPUT_PIXELS / 1_000_000
            );
        }
    }
    image::load_from_memory(bytes).context("failed to decode image bytes")
}

fn decode_base64_image(b64: &str) -> Result<image::DynamicImage> {
    let bytes = if b64.bytes().any(|b| b.is_ascii_whitespace()) {
        let clean: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .context("invalid base64 image")?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .context("invalid base64 image")?
    };
    decode_image_bytes(&bytes)
}

/// Decode an OpenAI `image_url` string (`data:image/...;base64,...`, `file://...`, or local path).
pub fn decode_image_url(url: &str) -> Result<image::DynamicImage> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let lower = rest.to_ascii_lowercase();
        let Some(pos) = lower.find(";base64,") else {
            bail!("image data URI must be base64-encoded (data:image/...;base64,...)");
        };
        let b64 = &rest[pos + ";base64,".len()..];
        return decode_base64_image(b64);
    }
    if let Some(path) = trimmed.strip_prefix("file://") {
        let bytes = std::fs::read(path).with_context(|| format!("failed to read image {path}"))?;
        return decode_image_bytes(&bytes);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        bail!("remote http(s) image URLs are not fetched by the inference server; pass a base64 data URI (data:image/...;base64,...)");
    }
    if std::path::Path::new(trimmed).is_file() {
        let bytes = std::fs::read(trimmed).with_context(|| format!("failed to read image {trimmed}"))?;
        return decode_image_bytes(&bytes);
    }
    bail!("image_url must be a base64 data URI (data:image/...;base64,...) or local file path")
}

/// Decode & NaViT-preprocess all image URLs in a request, returning `(images, specs)` for chat rendering.
pub fn decode_and_preprocess_images(urls: &[String]) -> Result<(Vec<PreprocessedImage>, Vec<ImagePromptSpec>)> {
    ensure!(
        urls.len() <= MAX_IMAGES_PER_REQUEST,
        "too many images in request: {} > max {MAX_IMAGES_PER_REQUEST}",
        urls.len()
    );
    let mut images = Vec::with_capacity(urls.len());
    let mut specs = Vec::with_capacity(urls.len());
    for (i, url) in urls.iter().enumerate() {
        let dyn_img = decode_image_url(url).with_context(|| format!("image[{i}]"))?;
        let pre = preprocess_dynamic_image(&dyn_img, DEFAULT_IN_PATCH_LIMIT)
            .with_context(|| format!("image[{i}] preprocess"))?;
        specs.push(ImagePromptSpec {
            orig_w: pre.orig_w,
            orig_h: pre.orig_h,
            num_tokens: pre.num_tokens,
        });
        images.push(pre);
    }
    Ok((images, specs))
}

/// Expand each single `media_pad_id` (`<|media_pad|>`, `163605`) in `prompt_ids` into `images[k].num_tokens`
/// copies, adjusting `sys_tok_end` and `turn_tok_ends` in lockstep and returning `Arc<VisionReq>`.
pub fn expand_media_pads(
    prompt_ids: &mut Vec<u32>,
    sys_tok_end: &mut usize,
    turn_tok_ends: &mut [usize],
    images: Vec<PreprocessedImage>,
    media_pad_id: u32,
) -> Result<Arc<VisionReq>> {
    if images.is_empty() {
        return Ok(Arc::new(VisionReq {
            images: Vec::new(),
            spans: Vec::new(),
        }));
    }
    let extra_total: usize = images.iter().map(|im| im.num_tokens.saturating_sub(1)).sum();
    let mut expanded = Vec::with_capacity(prompt_ids.len() + extra_total);
    let mut spans = Vec::with_capacity(images.len());
    let mut img_i = 0usize;

    let orig_sys = *sys_tok_end;
    let orig_turns: Vec<usize> = turn_tok_ends.to_vec();
    let mut new_sys = orig_sys;
    let mut new_turns = orig_turns.clone();
    let mut shift = 0usize;

    for (orig_pos, &tok) in prompt_ids.iter().enumerate() {
        if orig_pos == orig_sys {
            new_sys = expanded.len();
        }
        for (ti, &tb) in orig_turns.iter().enumerate() {
            if orig_pos == tb {
                new_turns[ti] = expanded.len();
            }
        }
        if tok == media_pad_id && img_i < images.len() {
            let start = expanded.len();
            let nt = images[img_i].num_tokens;
            for _ in 0..nt {
                expanded.push(media_pad_id);
            }
            spans.push((start, nt));
            shift += nt.saturating_sub(1);
            img_i += 1;
        } else {
            expanded.push(tok);
        }
    }
    if orig_sys >= prompt_ids.len() {
        new_sys = orig_sys + shift;
    }
    for (ti, &tb) in orig_turns.iter().enumerate() {
        if tb >= prompt_ids.len() {
            new_turns[ti] = tb + shift;
        }
    }

    ensure!(
        img_i == images.len(),
        "kimi31 vision expand_media_pads: expected {} <|media_pad|> placeholder(s), found {}",
        images.len(),
        img_i
    );
    *prompt_ids = expanded;
    *sys_tok_end = new_sys;
    turn_tok_ends.copy_from_slice(&new_turns);
    Ok(Arc::new(VisionReq { images, spans }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kimi31::tok::TOK_MEDIA_PAD;

    #[test]
    fn decode_data_uri_case_and_whitespace() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(32, 24, image::Rgb([10, 20, 30])));
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let wrapped = format!("data:image/png;BASE64,{}\r\n{}\n", &b64[..12], &b64[12..]);
        let decoded = decode_image_url(&wrapped).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (32, 24));
    }

    #[test]
    fn expand_media_pads_shifts_boundaries_and_prefix_digest_isolates_system() {
        let img_a = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(56, 28, image::Rgb([100, 50, 25])));
        let img_b = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(56, 28, image::Rgb([20, 80, 200])));
        let pre_a = preprocess_dynamic_image(&img_a, DEFAULT_IN_PATCH_LIMIT).unwrap();
        let pre_b = preprocess_dynamic_image(&img_b, DEFAULT_IN_PATCH_LIMIT).unwrap();
        assert_eq!(pre_a.num_tokens, 2); // 56x28 -> 4x2 patches -> 2x1 tokens
        assert_ne!(pre_a.digest, pre_b.digest);

        // Prompt: [sys: 10,11] [user1: 20, MEDIA_PAD, 21] [user2: 30, MEDIA_PAD, 31]
        let mut ids = vec![10, 11, 20, TOK_MEDIA_PAD, 21, 30, TOK_MEDIA_PAD, 31];
        let mut sys_end = 2usize;
        let mut turns = vec![5usize, 8usize];
        let vr = expand_media_pads(&mut ids, &mut sys_end, &mut turns, vec![pre_a, pre_b], TOK_MEDIA_PAD).unwrap();

        assert_eq!(ids, vec![10, 11, 20, TOK_MEDIA_PAD, TOK_MEDIA_PAD, 21, 30, TOK_MEDIA_PAD, TOK_MEDIA_PAD, 31]);
        assert_eq!(sys_end, 2);
        assert_eq!(turns, vec![6, 10]);
        assert_eq!(vr.spans, vec![(3, 2), (7, 2)]);

        // Before first image (sys prompt): digest == 0 (shares text-only system prompt cache!)
        assert_eq!(vr.digest_up_to(2), 0);
        assert_eq!(vr.digest_up_to(3), 0);
        // After first image, before second: non-zero and distinct from full digest
        let d1 = vr.digest_up_to(6);
        let d_full = vr.full_digest();
        assert_ne!(d1, 0);
        assert_ne!(d_full, 0);
        assert_ne!(d1, d_full);
    }
}
