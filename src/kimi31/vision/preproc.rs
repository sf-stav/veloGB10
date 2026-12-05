//! `kimi31::vision::preproc` — NaViT image preprocessing matching `kimi_k3_vision_processing.py` & `media_utils.py`.

use anyhow::{ensure, Context, Result};
use image::imageops::FilterType;
use image::GenericImageView;

pub const PATCH_SIZE: usize = 14;
pub const MERGE_SIZE: usize = 2;
pub const DEFAULT_IN_PATCH_LIMIT: usize = 65_536;
pub const DEFAULT_PATCH_LIMIT_ONE_SIDE: usize = 512;

/// Normalized RGB patches ready for MoonViT patch embedding.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_tokens: usize,
    /// `[grid_h * grid_w, 3 * 14 * 14]` F32 pixel patches normalized to `[-1, 1]`.
    pub patches: Vec<f32>,
}

/// Compute NaViT patch grid `(grid_h, grid_w)` respecting `merge_size = 2`, `in_patch_limit`, and `one_side_limit`.
pub fn navit_resize_grid(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_size: usize,
    in_patch_limit: usize,
    one_side_limit: usize,
) -> (usize, usize) {
    let unit = patch_size * merge_size;
    let max_side = one_side_limit * patch_size;
    let mut scale = 1.0f64;
    let w = width.max(unit) as f64;
    let h = height.max(unit) as f64;
    if w > max_side as f64 {
        scale = scale.min(max_side as f64 / w);
    }
    if h > max_side as f64 {
        scale = scale.min(max_side as f64 / h);
    }
    let sw = w * scale;
    let sh = h * scale;
    let max_area = (in_patch_limit * patch_size * patch_size) as f64;
    if sw * sh > max_area {
        scale *= (max_area / (sw * sh)).sqrt();
    }
    let rw = (((w * scale) / unit as f64).round().max(1.0) as usize) * unit;
    let rh = (((h * scale) / unit as f64).round().max(1.0) as usize) * unit;
    let gh = (rh / patch_size).min(one_side_limit);
    let gw = (rw / patch_size).min(one_side_limit);
    // Guarantee divisibility by merge_size
    ((gh / merge_size).max(1) * merge_size, (gw / merge_size).max(1) * merge_size)
}

/// Decode raw image bytes (PNG/JPEG/WebP/GIF) and extract normalized `14×14` RGB patches.
pub fn preprocess_image(bytes: &[u8], in_patch_limit: usize) -> Result<PreprocessedImage> {
    let img = image::load_from_memory(bytes).context("decoding image bytes")?;
    let (w, h) = img.dimensions();
    ensure!(w > 0 && h > 0, "empty image {w}x{h}");
    let (gh, gw) = navit_resize_grid(
        w as usize,
        h as usize,
        PATCH_SIZE,
        MERGE_SIZE,
        in_patch_limit,
        DEFAULT_PATCH_LIMIT_ONE_SIDE,
    );
    let target_w = (gw * PATCH_SIZE) as u32;
    let target_h = (gh * PATCH_SIZE) as u32;
    let resized = img.resize_exact(target_w, target_h, FilterType::CatmullRom).to_rgb8();

    let patch_dim = 3 * PATCH_SIZE * PATCH_SIZE;
    let mut patches = vec![0.0f32; gh * gw * patch_dim];
    for py in 0..gh {
        for px in 0..gw {
            let p_idx = py * gw + px;
            let dst = &mut patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            for c in 0..3 {
                for dy in 0..PATCH_SIZE {
                    for dx in 0..PATCH_SIZE {
                        let rgb = resized.get_pixel((px * PATCH_SIZE + dx) as u32, (py * PATCH_SIZE + dy) as u32);
                        let val = (rgb[c] as f32) / 255.0 * 2.0 - 1.0; // mean=0.5, std=0.5
                        dst[(c * PATCH_SIZE + dy) * PATCH_SIZE + dx] = val;
                    }
                }
            }
        }
    }
    let num_tokens = (gh / MERGE_SIZE) * (gw / MERGE_SIZE);
    Ok(PreprocessedImage {
        grid_h: gh,
        grid_w: gw,
        num_tokens,
        patches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn navit_grid_respects_65536_cap_and_4k_native() {
        // 3584x3584 = 256x256 = exact 65,536 patches -> 16,384 image tokens
        let (gh, gw) = navit_resize_grid(3584, 3584, 14, 2, 65_536, 512);
        assert_eq!(gh, 256);
        assert_eq!(gw, 256);
        assert_eq!((gh / 2) * (gw / 2), 16_384);
        // 4K 3840x2160 stays within 65,536 patches and merge-aligned
        let (gh4, gw4) = navit_resize_grid(3840, 2160, 14, 2, 65_536, 512);
        assert_eq!(gh4 % 2, 0);
        assert_eq!(gw4 % 2, 0);
        assert!(gh4 * gw4 <= 65_536);
    }
}
