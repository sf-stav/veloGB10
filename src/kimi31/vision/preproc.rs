//! `kimi31::vision::preproc` — Exact NaViT image preprocessing matching Moonshot AI's
//! `kimi_k3_vision_processing.py`, `media_utils.py`, and `preprocessor_config.json`.
//!
//! Pipeline:
//!   1. `navit_resize_image(orig_w, orig_h)` computes aspect-preserving `(new_w, new_h)` under
//!      `in_patch_limit = 65536` and `patch_limit_on_one_side = 512`, plus right/bottom zero-padding
//!      `(pad_w, pad_h)` to a multiple of `merge_kernel_size * patch_size = 28`.
//!   2. Bicubic resize (`FilterType::CatmullRom`) to `(new_w, new_h)` preserving alpha through resize.
//!   3. If the source image has an alpha channel, alpha-composite after resize onto an 8x8 chessboard
//!      background (`white = 255`, `gray = 180`, top-left white) matching `transparent_bg_config`.
//!   4. Right/bottom zero-pad with pixel value `0` to `(grid_w * 14, grid_h * 14)`.
//!   5. Normalize `(px / 255.0 - 0.5) * 2.0` (padded `0` pixels become `-1.0`) and pack `[C, 14, 14]`
//!      patches in row-major `(grid_h, grid_w)` order.

use anyhow::{ensure, Context, Result};
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use sha2::{Digest, Sha256};

pub const PATCH_SIZE: usize = 14;
pub const MERGE_SIZE: usize = 2;
pub const DEFAULT_IN_PATCH_LIMIT: usize = 65_536;
pub const DEFAULT_PATCH_LIMIT_ONE_SIDE: usize = 512;

/// Chessboard background parameters matching Kimi-K3.1 `preprocessor_config.json`.
const CHESS_SQUARE: usize = 8;
const CHESS_WHITE: f32 = 255.0;
const CHESS_GRAY: f32 = 180.0;

/// Exact resize & padding geometry computed by `navit_resize_image`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NavitResizePlan {
    pub new_w: usize,
    pub new_h: usize,
    pub pad_w: usize,
    pub pad_h: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_tokens: usize,
}

/// Normalized RGB patches ready for MoonViT patch embedding.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Original uploaded image dimensions (used in `<|media_begin|>image {orig_w}x{orig_h}<|media_content|>`).
    pub orig_w: usize,
    pub orig_h: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_tokens: usize,
    /// `[grid_h * grid_w, 3 * 14 * 14]` F32 pixel patches normalized to `[-1, 1]` in `[C, dy, dx]` order.
    pub patches: Vec<f32>,
    /// Deterministic 64-bit content hash over `(orig_w, orig_h, grid_h, grid_w, patches)` for
    /// VL-safe prefix caching and encoded-embedding reuse.
    pub digest: u64,
}

/// Exact port of `media_utils.py::navit_resize_image`.
pub fn navit_resize_image(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_size: usize,
    in_patch_limit: usize,
    one_side_limit: usize,
) -> NavitResizePlan {
    let w_patches = (width / patch_size).max(1) as f64;
    let h_patches = (height / patch_size).max(1) as f64;
    let s1 = (in_patch_limit as f64 / (w_patches * h_patches)).sqrt();
    let max_side = (one_side_limit * patch_size) as f64;
    let s2 = max_side / (width.max(1) as f64);
    let s3 = max_side / (height.max(1) as f64);
    let scale = 1.0f64.min(s1).min(s2).min(s3);

    let max_side_u = one_side_limit * patch_size;
    let new_w = (((width as f64) * scale) as usize).max(1).min(max_side_u);
    let new_h = (((height as f64) * scale) as usize).max(1).min(max_side_u);

    let factor = merge_size * patch_size;
    let pad_w = (factor - new_w % factor) % factor;
    let pad_h = (factor - new_h % factor) % factor;

    let mut grid_w = (new_w + pad_w) / patch_size;
    let mut grid_h = (new_h + pad_h) / patch_size;
    // Clamp to one_side_limit while preserving merge_size divisibility (for extreme aspect ratios).
    let max_grid = (one_side_limit / merge_size) * merge_size;
    grid_w = grid_w.min(max_grid).max(merge_size);
    grid_h = grid_h.min(max_grid).max(merge_size);
    let eff_new_w = new_w.min(grid_w * patch_size);
    let eff_new_h = new_h.min(grid_h * patch_size);
    let eff_pad_w = grid_w * patch_size - eff_new_w;
    let eff_pad_h = grid_h * patch_size - eff_new_h;
    let num_tokens = (grid_h / merge_size) * (grid_w / merge_size);

    NavitResizePlan {
        new_w: eff_new_w,
        new_h: eff_new_h,
        pad_w: eff_pad_w,
        pad_h: eff_pad_h,
        grid_h,
        grid_w,
        num_tokens,
    }
}

/// Convenience wrapper returning `(grid_h, grid_w)`.
pub fn navit_resize_grid(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_size: usize,
    in_patch_limit: usize,
    one_side_limit: usize,
) -> (usize, usize) {
    let p = navit_resize_image(width, height, patch_size, merge_size, in_patch_limit, one_side_limit);
    (p.grid_h, p.grid_w)
}

/// Composite RGBA pixels onto the configured 8x8 chessboard background (matching `media_utils.py::fill_transparent_bg_with`).
fn composite_chessboard_rgb(rgba: &image::RgbaImage) -> Vec<u8> {
    let (w, h) = rgba.dimensions();
    let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = rgba.get_pixel(x as u32, y as u32);
            let a = (p[3] as f32) / 255.0;
            let bg = if ((y / CHESS_SQUARE) + (x / CHESS_SQUARE)) % 2 == 1 {
                CHESS_GRAY
            } else {
                CHESS_WHITE
            };
            let dst = (y * (w as usize) + x) * 3;
            for c in 0..3 {
                let v = a * (p[c] as f32) + (1.0 - a) * bg;
                rgb[dst + c] = v.clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

/// Preprocess an already-decoded `DynamicImage` matching `kimi_k3_vision_processing.py` & `media_utils.py`.
pub fn preprocess_dynamic_image(img: &DynamicImage, in_patch_limit: usize) -> Result<PreprocessedImage> {
    let (w, h) = img.dimensions();
    ensure!(w > 0 && h > 0, "empty image {w}x{h}");
    let orig_w = w as usize;
    let orig_h = h as usize;

    let plan = navit_resize_image(
        orig_w,
        orig_h,
        PATCH_SIZE,
        MERGE_SIZE,
        in_patch_limit,
        DEFAULT_PATCH_LIMIT_ONE_SIDE,
    );

    // Resize first (preserving alpha if present), then composite transparent background after resize.
    let has_alpha = img.color().has_alpha();
    let rgb_resized: Vec<u8> = if has_alpha {
        let resized_rgba = img
            .resize_exact(plan.new_w as u32, plan.new_h as u32, FilterType::CatmullRom)
            .to_rgba8();
        composite_chessboard_rgb(&resized_rgba)
    } else {
        img.resize_exact(plan.new_w as u32, plan.new_h as u32, FilterType::CatmullRom)
            .to_rgb8()
            .into_raw()
    };

    // Right/bottom zero-pad canvas of size (canvas_h, canvas_w, 3)
    let canvas_w = plan.grid_w * PATCH_SIZE;
    let canvas_h = plan.grid_h * PATCH_SIZE;
    let mut canvas = vec![0u8; canvas_h * canvas_w * 3];
    for y in 0..plan.new_h {
        let src_off = y * plan.new_w * 3;
        let dst_off = y * canvas_w * 3;
        canvas[dst_off..dst_off + plan.new_w * 3]
            .copy_from_slice(&rgb_resized[src_off..src_off + plan.new_w * 3]);
    }

    // Content digest over canonical padded RGB + dimensions (fast, deterministic)
    let mut hasher = Sha256::new();
    hasher.update((orig_w as u64).to_le_bytes());
    hasher.update((orig_h as u64).to_le_bytes());
    hasher.update((plan.grid_h as u64).to_le_bytes());
    hasher.update((plan.grid_w as u64).to_le_bytes());
    hasher.update(&canvas);
    let sha = hasher.finalize();
    let digest = u64::from_le_bytes(sha[0..8].try_into().unwrap());

    // Patchify into [grid_h * grid_w, 3, 14, 14] normalized to [-1, 1] (mean=0.5, std=0.5)
    let patch_dim = 3 * PATCH_SIZE * PATCH_SIZE;
    let mut patches = vec![0.0f32; plan.grid_h * plan.grid_w * patch_dim];
    for py in 0..plan.grid_h {
        for px in 0..plan.grid_w {
            let p_idx = py * plan.grid_w + px;
            let dst = &mut patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            for c in 0..3 {
                for dy in 0..PATCH_SIZE {
                    let cy = py * PATCH_SIZE + dy;
                    let row_base = cy * canvas_w * 3;
                    let dst_row = (c * PATCH_SIZE + dy) * PATCH_SIZE;
                    for dx in 0..PATCH_SIZE {
                        let cx = px * PATCH_SIZE + dx;
                        let px_u8 = canvas[row_base + cx * 3 + c];
                        dst[dst_row + dx] = ((px_u8 as f32) / 255.0 - 0.5) * 2.0;
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        orig_w,
        orig_h,
        grid_h: plan.grid_h,
        grid_w: plan.grid_w,
        num_tokens: plan.num_tokens,
        patches,
        digest,
    })
}

/// Decode raw image bytes (PNG/JPEG/WebP/GIF) and extract normalized `14×14` RGB patches.
pub fn preprocess_image(bytes: &[u8], in_patch_limit: usize) -> Result<PreprocessedImage> {
    let img = image::load_from_memory(bytes).context("decoding image bytes")?;
    preprocess_dynamic_image(&img, in_patch_limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn navit_resize_matches_media_utils_aspect_and_padding() {
        // 3584x3584 = 256x256 = exact 65,536 patches -> 16,384 image tokens, zero pad
        let p = navit_resize_image(3584, 3584, 14, 2, 65_536, 512);
        assert_eq!((p.new_w, p.new_h, p.pad_w, p.pad_h), (3584, 3584, 0, 0));
        assert_eq!((p.grid_h, p.grid_w, p.num_tokens), (256, 256, 16_384));

        // 100x50: scale = 1.0 -> new=(100, 50), factor=28 -> pad=(12, 6) -> canvas=(112, 56) -> grid=(4, 8) -> 8 tokens
        let p2 = navit_resize_image(100, 50, 14, 2, 65_536, 512);
        assert_eq!((p2.new_w, p2.new_h, p2.pad_w, p2.pad_h), (100, 50, 12, 6));
        assert_eq!((p2.grid_h, p2.grid_w, p2.num_tokens), (4, 8, 8));

        // 4K 3840x2160 stays within 65,536 patches and preserves aspect without stretching
        let p4 = navit_resize_image(3840, 2160, 14, 2, 65_536, 512);
        assert_eq!(p4.grid_h % 2, 0);
        assert_eq!(p4.grid_w % 2, 0);
        assert!(p4.grid_h * p4.grid_w <= 65_536 + 512); // rounded up to factor=28
        assert_eq!(p4.new_w, 3840);
        assert_eq!(p4.new_h, 2160);
    }

    #[test]
    fn preprocess_pads_zero_and_composites_alpha_chessboard() {
        // 16x16 fully transparent RGBA image -> after_resize chessboard (white=255, gray=180 in 8x8 blocks)
        // padded right/bottom with 0u8 (-1.0) to 28x28 (grid 2x2, 1 image token)
        let rgba = image::RgbaImage::from_pixel(16, 16, image::Rgba([0, 0, 0, 0]));
        let dyn_img = DynamicImage::ImageRgba8(rgba);
        let pre = preprocess_dynamic_image(&dyn_img, DEFAULT_IN_PATCH_LIMIT).unwrap();
        assert_eq!((pre.orig_w, pre.orig_h), (16, 16));
        assert_eq!((pre.grid_h, pre.grid_w, pre.num_tokens), (2, 2, 1));
        // Top-left pixel (0,0) in patch (0,0), ch 0: white 255 -> +1.0
        assert!((pre.patches[0] - 1.0).abs() < 1e-5);
        // Pixel (8,0) in patch (0,0), ch 0: gray 180 -> (180/255 - 0.5)*2 ≈ 0.41176
        let exp_gray = (180.0 / 255.0 - 0.5) * 2.0;
        assert!((pre.patches[8] - exp_gray).abs() < 1e-4);
        // Bottom-right padded pixel (27,27) in patch (1,1), ch 0: 0 -> -1.0
        let p3 = 3 * (3 * 14 * 14);
        assert!((pre.patches[p3 + 13 * 14 + 13] - (-1.0)).abs() < 1e-5);
    }
}
