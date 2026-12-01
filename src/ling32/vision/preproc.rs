//! BailingMM2 image preprocessing + 3D M-RoPE position ID generator (`get_rope_index`).
//!
//! Matches `preprocessor_config.json` & `modeling_bailing_moe_v3_vl.py` (L2085-2210):
//!   - `patch_size = 16`, `temporal_patch_size = 2`, `merge_size = 2` (factor = `patch_size * merge_size = 32`)
//!   - `min_pixels = 4096`, `max_pixels = 4194304` (or capped by `--image-max-tokens`)
//!   - CLIP normalization: `mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`
//!   - Flattened patch order matches `vision_preproc::flatten` (spatial merge 2x2 grouped, temporal duplicated 2x).

use anyhow::{ensure, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView};

pub const PATCH: usize = 16;
pub const TEMPORAL: usize = 2;
pub const MERGE: usize = 2;
pub const FACTOR: usize = PATCH * MERGE; // 32
pub const MIN_PIXELS: usize = 4096;
pub const MAX_PIXELS: usize = 4_194_304;
pub const DEFAULT_MAX_TOKENS: usize = 4096; // 4096 merged tokens = 4096 * 32 * 32 = 4,194,304 px

pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Preprocessed single image ready for the ViT tower.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Patch grid `(t=1, gh, gw)` where `gh = H/16, gw = W/16` (both even, divisible by `MERGE=2`).
    pub grid_thw: [usize; 3],
    /// Flattened patches `[gh * gw, 3 * 2 * 16 * 16 = 1536]` in `merge_size=2` grouped order.
    pub pixel_values: Vec<f32>,
    /// Number of merged LLM vision tokens `(gh/2) * (gw/2)`.
    pub num_tokens: usize,
}

/// Smart resize matching `BailingMM2ImageProcessor`: rounds dimensions to multiples of `FACTOR=32`
/// within `[min_pixels, max_pixels]` while preserving aspect ratio.
pub fn smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0, "image dimensions must be positive ({w}x{h})");
    let mut hb = ((h as f64 / FACTOR as f64).round() as usize).max(1) * FACTOR;
    let mut wb = ((w as f64 / FACTOR as f64).round() as usize).max(1) * FACTOR;
    if hb * wb > max_pixels {
        let beta = ((h * w) as f64 / max_pixels as f64).sqrt();
        hb = (((h as f64 / beta) / FACTOR as f64).floor() as usize).max(1) * FACTOR;
        wb = (((w as f64 / beta) / FACTOR as f64).floor() as usize).max(1) * FACTOR;
    } else if hb * wb < min_pixels {
        let beta = (min_pixels as f64 / (h * w) as f64).sqrt();
        hb = (((h as f64 * beta) / FACTOR as f64).ceil() as usize).max(1) * FACTOR;
        wb = (((w as f64 * beta) / FACTOR as f64).ceil() as usize).max(1) * FACTOR;
    }
    Ok((hb, wb))
}

/// Preprocess a decoded image into flattened normalized patches `[gh*gw, 1536]`.
pub fn preprocess_image(img: &DynamicImage, max_tokens: usize) -> Result<PreprocessedImage> {
    let (w0, h0) = img.dimensions();
    let max_px = (max_tokens.max(1) * FACTOR * FACTOR).min(MAX_PIXELS);
    let (h, w) = smart_resize(h0 as usize, w0 as usize, MIN_PIXELS, max_px)?;
    let resized = if (w as u32, h as u32) != (w0, h0) {
        img.resize_exact(w as u32, h as u32, FilterType::CatmullRom)
    } else {
        img.clone()
    };
    let rgb = resized.to_rgb8();
    let gh = h / PATCH;
    let gw = w / PATCH;
    let bh = gh / MERGE;
    let bw = gw / MERGE;
    let wpv = 3 * TEMPORAL * PATCH * PATCH; // 1536
    let mut pixel_values = vec![0.0f32; gh * gw * wpv];

    // Order: (bh, bw, mh, mw) — exact Qwen3-VL / BailingMM2 patch-merger grouping order!
    let mut row_idx = 0usize;
    for by in 0..bh {
        for bx in 0..bw {
            for my in 0..MERGE {
                for mx in 0..MERGE {
                    let py0 = (by * MERGE + my) * PATCH;
                    let px0 = (bx * MERGE + mx) * PATCH;
                    let dst = &mut pixel_values[row_idx * wpv..(row_idx + 1) * wpv];
                    let mut k = 0usize;
                    // [C=3, T=2, Ph=16, Pw=16] — single image duplicates frame across T=2
                    for c in 0..3 {
                        let mean = CLIP_MEAN[c];
                        let inv_std = 1.0 / CLIP_STD[c];
                        for _t in 0..TEMPORAL {
                            for dy in 0..PATCH {
                                for dx in 0..PATCH {
                                    let p = rgb.get_pixel((px0 + dx) as u32, (py0 + dy) as u32);
                                    dst[k] = (p[c] as f32 / 255.0 - mean) * inv_std;
                                    k += 1;
                                }
                            }
                        }
                    }
                    row_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_thw: [1, gh, gw],
        pixel_values,
        num_tokens: bh * bw,
    })
}

/// Compute 3D M-RoPE positions `[seq_len, 3]` `(pt, ph, pw)` and `mrope_delta` matching
/// `BailingMoeV3VLModel.get_rope_index` (modeling_bailing_moe_v3_vl.py L2085-2215).
/// For text-only sequences (empty `image_grids`), every token `i` gets `[i, i, i]` and `delta = 0`.
pub fn compute_mrope_positions(
    prompt_ids: &[u32],
    image_token_id: u32,
    image_grids: &[[usize; 3]],
) -> Result<(Vec<[i32; 3]>, i32)> {
    let n = prompt_ids.len();
    if image_grids.is_empty() {
        let pos: Vec<[i32; 3]> = (0..n).map(|i| [i as i32, i as i32, i as i32]).collect();
        return Ok((pos, 0));
    }

    let mut pos: Vec<[i32; 3]> = Vec::with_capacity(n);
    let mut st = 0usize;
    let mut cur_max = -1i32;
    for &[gt, gh, gw] in image_grids {
        let llm_t = gt;
        let llm_h = gh / MERGE;
        let llm_w = gw / MERGE;
        let img_len = llm_t * llm_h * llm_w;
        let ed = prompt_ids[st..]
            .iter()
            .position(|&id| id == image_token_id)
            .map(|rel| st + rel)
            .ok_or_else(|| anyhow::anyhow!("mrope: missing image_token_id {image_token_id} after offset {st}"))?;
        let text_len = ed - st;
        let st_idx = cur_max + 1;
        for i in 0..text_len {
            let p = st_idx + i as i32;
            pos.push([p, p, p]);
        }
        let img_base = st_idx + text_len as i32;
        // Body-diagonal centered 3D grid matching BailingMoeV3VLModel.get_rope_index (L2188-2214):
        //   t_index = t * 2 + text_len + st_idx
        //   h_index = h - (llm_grid_h - 1) // 2 + t_index
        //   w_index = w - (llm_grid_w - 1) // 2 + t_index
        // Next segment `st_idx` and `mrope_delta` advance from axis 0 (`t_index.max() + 1`).
        let h_center = ((llm_h as i32) - 1).div_euclid(2);
        let w_center = ((llm_w as i32) - 1).div_euclid(2);
        for t in 0..llm_t {
            let pt = img_base + (t as i32) * 2;
            for h in 0..llm_h {
                let ph = pt + (h as i32) - h_center;
                for w in 0..llm_w {
                    let pw = pt + (w as i32) - w_center;
                    pos.push([pt, ph, pw]);
                }
            }
        }
        cur_max = img_base + ((llm_t.saturating_sub(1)) as i32) * 2;
        st = ed + img_len;
        ensure!(st <= n, "mrope: image span overflows prompt_ids ({st} > {n})");
    }
    // Trailing text tokens after last image (starts at llm_pos_ids_list[-1][0].max() + 1)
    let tail_start = cur_max + 1;
    for i in 0..(n - st) {
        let p = tail_start + i as i32;
        pos.push([p, p, p]);
        cur_max = p;
    }
    let delta = (cur_max + 1) - (n as i32);
    Ok((pos, delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_factor_and_bounds() {
        let (h, w) = smart_resize(64, 96, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert_eq!((h, w), (64, 96));
        assert_eq!(h % FACTOR, 0);
        assert_eq!(w % FACTOR, 0);
        let (h2, w2) = smart_resize(4000, 4000, MIN_PIXELS, 1024 * FACTOR * FACTOR).unwrap();
        assert!(h2 * w2 <= 1024 * FACTOR * FACTOR);
        assert_eq!(h2 % FACTOR, 0);
    }

    #[test]
    fn mrope_positions_text_and_image_grid() {
        // 2 text tokens + 2x3 image (grid_thw=[1, 4, 6] -> llm_h=2, llm_w=3, 6 tokens) + 2 text tokens
        // Matches BailingMoeV3VLModel.get_rope_index:
        //   img_base = 2, h_center = (2-1)//2 = 0, w_center = (3-1)//2 = 1
        //   pt = 2, ph in {2, 3}, pw in {1, 2, 3}
        //   max_t = 2 -> trailing text starts at 3, 4 -> delta = 5 - 10 = -5
        let img = 157157u32;
        let ids = vec![1, 2, img, img, img, img, img, img, 3, 4];
        let (pos, delta) = compute_mrope_positions(&ids, img, &[[1, 4, 6]]).unwrap();
        assert_eq!(pos.len(), 10);
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        assert_eq!(pos[2], [2, 2, 1]);
        assert_eq!(pos[3], [2, 2, 2]);
        assert_eq!(pos[4], [2, 2, 3]);
        assert_eq!(pos[5], [2, 3, 1]);
        assert_eq!(pos[6], [2, 3, 2]);
        assert_eq!(pos[7], [2, 3, 3]);
        assert_eq!(pos[8], [3, 3, 3]);
        assert_eq!(pos[9], [4, 4, 4]);
        assert_eq!(delta, -5);
    }

    #[test]
    fn mrope_positions_centered_large_and_multi_image() {
        // 1 text + 4x4 image (grid_thw=[1, 8, 8], h_center=1, w_center=1, img_base=1 -> ph,pw in 0..=3)
        // + 1 text (at 2) + 2x2 image (img_base=3, h_center=0, w_center=0) + 1 text (at 4)
        let img = 157157u32;
        let mut ids = vec![10];
        ids.extend(std::iter::repeat_n(img, 16));
        ids.push(20);
        ids.extend(std::iter::repeat_n(img, 4));
        ids.push(30);
        let (pos, delta) = compute_mrope_positions(&ids, img, &[[1, 8, 8], [1, 4, 4]]).unwrap();
        assert_eq!(pos.len(), 23);
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 0, 0]);   // first pixel of 4x4: pt=1, h=0-1+1=0, w=0-1+1=0
        assert_eq!(pos[16], [1, 3, 3]);  // last pixel of 4x4: pt=1, h=3-1+1=3, w=3-1+1=3
        assert_eq!(pos[17], [2, 2, 2]);  // text between images starts at max_t+1 = 2
        assert_eq!(pos[18], [3, 3, 3]);  // second image starts at 3
        assert_eq!(pos[21], [3, 4, 4]);
        assert_eq!(pos[22], [4, 4, 4]);  // trailing text starts at 4
        assert_eq!(delta, 5 - 23);
    }
}
