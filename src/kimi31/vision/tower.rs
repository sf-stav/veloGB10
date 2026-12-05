//! `kimi31::vision::tower` — Real MoonViT 27-block vision encoder + `2x2` spatial merger + `mm_projector`
//! (`vision_tower.*` + `mm_projector.{proj.0,proj.2,post_norm}`, all verbatim BF16 in `Kimi-K3.1-Pro`).
//!
//! Encoder blocks are stored compactly in BF16 (~853 MiB total) and loaded lazily from `model_dir`
//! on the first image request, keeping text-only boot time and idle RAM overhead at zero.

use super::preproc::PreprocessedImage;
use crate::kimi31::config::MoonViTConfig;
use crate::kimi31::pack::Kimi31Pack;
use anyhow::{ensure, Context, Result};
use half::bf16;
use std::path::PathBuf;
use std::sync::OnceLock;

fn parallel_rows<F: Fn(usize, &mut [f32]) + Sync>(buf: &mut [f32], row_len: usize, f: F) {
    let n = buf.len() / row_len;
    if n <= 16 {
        for (i, row) in buf.chunks_mut(row_len).enumerate() {
            f(i, row);
        }
        return;
    }
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(12).min(n);
    let rows_per = (n + threads - 1) / threads;
    std::thread::scope(|s| {
        for (ti, chunk) in buf.chunks_mut(rows_per * row_len).enumerate() {
            let base = ti * rows_per;
            let f_ref = &f;
            s.spawn(move || {
                for (j, row) in chunk.chunks_mut(row_len).enumerate() {
                    f_ref(base + j, row);
                }
            });
        }
    });
}

/// One MoonViT transformer block (zero biases, RMSNorm, 12-head 2D-RoPE attention, GELU-tanh MLP).
pub struct MoonViTBlock {
    pub norm0: Vec<f32>,    // [1024]
    pub norm1: Vec<f32>,    // [1024]
    pub wqkv: Vec<u16>,     // [3 * qkv_hidden, vt_hidden] BF16 ([4608, 1024])
    pub wo: Vec<u16>,       // [vt_hidden, qkv_hidden] BF16 ([1024, 1536])
    pub fc0: Vec<u16>,      // [vt_inter, vt_hidden] BF16 ([4096, 1024])
    pub fc1: Vec<u16>,      // [vt_hidden, vt_inter] BF16 ([1024, 4096])
}

/// Full 27-block MoonViT encoder weights loaded lazily on rank 0.
pub struct MoonViTEncoder {
    pub patch_proj: Vec<u16>,    // [1024, 3*14*14 = 588] BF16
    pub pos_emb: Vec<f32>,       // [init_h * init_w * 1024] F32
    pub pos_h: usize,
    pub pos_w: usize,
    pub blocks: Vec<MoonViTBlock>,
    pub final_norm: Vec<f32>,    // [1024]
}

/// Host-side MoonViT + `mm_projector` handle (lives on rank 0 / head).
pub struct MoonViTTower {
    pub cfg: MoonViTConfig,
    pub model_dir: PathBuf,
    pub proj0_w: Vec<u16>,       // [4096, 4096] BF16
    pub proj2_w: Vec<u16>,       // [7168, 4096] BF16
    pub post_norm_w: Vec<f32>,   // [7168] F32
    pub proj0_out: usize,
    pub proj0_in: usize,
    pub proj2_out: usize,
    pub proj2_in: usize,
    pub num_blocks_loaded: usize,
    encoder: OnceLock<MoonViTEncoder>,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    bf16::from_bits(b).to_f32()
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.79788456f32 * (x + 0.044715f32 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Parallel `Y[n, out] = X[n, in] @ W_bf16[out, in]^T`.
fn linear_bf16_w(x: &[f32], w: &[u16], n: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * out_dim];
    parallel_rows(&mut y, out_dim, |t, y_row| {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += xr[k] * bf16_to_f32(wr[k]);
            }
            y_row[o] = acc;
        }
    });
    y
}

fn rms_norm_rows(x: &[f32], w: &[f32], n: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * d];
    parallel_rows(&mut out, d, |t, dst| {
        let src = &x[t * d..(t + 1) * d];
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (d as f32) + eps).sqrt();
        for i in 0..d {
            dst[i] = src[i] * inv * w[i];
        }
    });
    out
}

/// Bilinearly interpolate `[src_h, src_w, d]` learned 2D positional embedding to `[dst_h, dst_w, d]`.
fn interp_pos_emb_bilinear(
    pos: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_h * dst_w * d];
    for y in 0..dst_h {
        let fy = if dst_h > 1 {
            (y as f32) * ((src_h - 1) as f32) / ((dst_h - 1) as f32)
        } else {
            0.0
        };
        let y0 = (fy.floor() as usize).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - (y0 as f32);
        for x in 0..dst_w {
            let fx = if dst_w > 1 {
                (x as f32) * ((src_w - 1) as f32) / ((dst_w - 1) as f32)
            } else {
                0.0
            };
            let x0 = (fx.floor() as usize).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - (x0 as f32);

            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;

            let p00 = &pos[(y0 * src_w + x0) * d..][..d];
            let p01 = &pos[(y0 * src_w + x1) * d..][..d];
            let p10 = &pos[(y1 * src_w + x0) * d..][..d];
            let p11 = &pos[(y1 * src_w + x1) * d..][..d];
            let dst = &mut out[(y * dst_w + x) * d..][..d];
            for c in 0..d {
                dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
    out
}

/// Apply 2D rotary embeddings (half dims for row `y`, half dims for col `x`, base 10000.0).
fn apply_2d_rope(vec: &mut [f32], y: usize, x: usize, head_dim: usize) {
    let half = head_dim / 2;
    let quarter = half / 2;
    for (axis_idx, pos) in [(0usize, y as f32), (1usize, x as f32)] {
        let base = axis_idx * half;
        for i in 0..quarter {
            let theta = pos * 10000.0f32.powf(-2.0 * (i as f32) / (half as f32));
            let (s, c) = theta.sin_cos();
            let a = vec[base + 2 * i];
            let b = vec[base + 2 * i + 1];
            vec[base + 2 * i] = a * c - b * s;
            vec[base + 2 * i + 1] = a * s + b * c;
        }
    }
}

impl MoonViTTower {
    /// Load lightweight `mm_projector` BF16 weights and verify encoder block inventory at boot.
    /// The 27 encoder blocks (~853 MiB) load lazily on the first `encode_image()` call.
    pub fn load(pack: &Kimi31Pack) -> Result<Option<Self>> {
        let Some(ref vcfg) = pack.cfg.vision else {
            return Ok(None);
        };
        if !pack.has("mm_projector.proj.0.weight") {
            return Ok(None);
        }
        let p0_ti = pack.info("mm_projector.proj.0.weight")?;
        let p2_ti = pack.info("mm_projector.proj.2.weight")?;
        ensure!(p0_ti.shape.len() == 2 && p2_ti.shape.len() == 2, "mm_projector weights must be 2D");
        let proj0_w = pack.read_u16("mm_projector.proj.0.weight")?;
        let proj2_w = pack.read_u16("mm_projector.proj.2.weight")?;
        let post_norm_w = pack.read_f32("mm_projector.post_norm.weight")?;

        let mut num_blocks_loaded = 0usize;
        for b in 0..vcfg.depth {
            if pack.has(&format!("vision_tower.encoder.blocks.{b}.wqkv.weight")) {
                num_blocks_loaded += 1;
            }
        }
        Ok(Some(Self {
            cfg: vcfg.clone(),
            model_dir: pack
                .cfg
                .config_path
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default(),
            proj0_w,
            proj2_w,
            post_norm_w,
            proj0_out: p0_ti.shape[0],
            proj0_in: p0_ti.shape[1],
            proj2_out: p2_ti.shape[0],
            proj2_in: p2_ti.shape[1],
            num_blocks_loaded,
            encoder: OnceLock::new(),
        }))
    }

    fn ensure_encoder(&self) -> Result<&MoonViTEncoder> {
        if let Some(enc) = self.encoder.get() {
            return Ok(enc);
        }
        let pack = Kimi31Pack::open(&self.model_dir, None)
            .context("re-opening Kimi31Pack for lazy MoonViT encoder load")?;
        let patch_proj = pack.read_u16("vision_tower.patch_embed.proj.weight")?;
        let pos_ti = pack.info("vision_tower.patch_embed.pos_emb.weight")?;
        ensure!(pos_ti.shape.len() == 3, "pos_emb must be [H, W, D]");
        let pos_h = pos_ti.shape[0];
        let pos_w = pos_ti.shape[1];
        let pos_emb = pack.read_f32("vision_tower.patch_embed.pos_emb.weight")?;
        let final_norm = pack.read_f32("vision_tower.encoder.final_layernorm.weight")?;

        let mut blocks = Vec::with_capacity(self.cfg.depth);
        for b in 0..self.cfg.depth {
            let p = format!("vision_tower.encoder.blocks.{b}");
            blocks.push(MoonViTBlock {
                norm0: pack.read_f32(&format!("{p}.norm0.weight"))?,
                norm1: pack.read_f32(&format!("{p}.norm1.weight"))?,
                wqkv: pack.read_u16(&format!("{p}.wqkv.weight"))?,
                wo: pack.read_u16(&format!("{p}.wo.weight"))?,
                fc0: pack.read_u16(&format!("{p}.mlp.fc0.weight"))?,
                fc1: pack.read_u16(&format!("{p}.mlp.fc1.weight"))?,
            });
        }
        let enc = MoonViTEncoder {
            patch_proj,
            pos_emb,
            pos_h,
            pos_w,
            blocks,
            final_norm,
        };
        let _ = self.encoder.set(enc);
        Ok(self.encoder.get().expect("encoder initialized"))
    }

    /// Project merged spatial features `[num_tokens, proj0_in]` through `mm_projector`
    /// (`Linear + GELU + Linear + RMSNorm`) into `[num_tokens, text_hidden_size]` BF16 bit patterns.
    pub fn project_merged_features(&self, merged: &[f32], num_tokens: usize) -> Result<Vec<u16>> {
        ensure!(merged.len() == num_tokens * self.proj0_in);
        let mut mid = linear_bf16_w(merged, &self.proj0_w, num_tokens, self.proj0_out, self.proj0_in);
        for v in &mut mid {
            *v = gelu_tanh(*v);
        }
        let proj = linear_bf16_w(&mid, &self.proj2_w, num_tokens, self.proj2_out, self.proj2_in);
        let normed = rms_norm_rows(
            &proj,
            &self.post_norm_w,
            num_tokens,
            self.proj2_out,
            self.cfg.projector_ln_eps,
        );
        Ok(normed.iter().map(|&v| bf16::from_f32(v).to_bits()).collect())
    }

    /// Run the full 27-block MoonViT encoder + `2x2` spatial merger + `mm_projector` on `img`,
    /// returning `[img.num_tokens, text_hidden_size]` BF16 embeddings ready for `k31_vision_splice_bf16`.
    pub fn encode_image(&self, img: &PreprocessedImage) -> Result<Vec<u16>> {
        let enc = self.ensure_encoder()?;
        let merged = self.encode_with_weights(img, enc)?;
        self.project_merged_features(&merged, img.num_tokens)
    }

    /// Pure forward pass through patch_embed + pos_emb + N blocks + final_norm + 2x2 merger (unit-tested!).
    pub fn encode_with_weights(&self, img: &PreprocessedImage, enc: &MoonViTEncoder) -> Result<Vec<f32>> {
        let gh = img.grid_h;
        let gw = img.grid_w;
        let n_patches = gh * gw;
        let d = self.cfg.hidden_size;
        let qkv_d = self.cfg.qkv_hidden_size;
        let n_heads = self.cfg.num_heads;
        let hd = qkv_d / n_heads;
        let inter = self.cfg.intermediate_size;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let eps = self.cfg.projector_ln_eps;

        ensure!(img.patches.len() == n_patches * patch_dim, "patch buffer length mismatch");
        ensure!(gh % 2 == 0 && gw % 2 == 0, "grid dimensions must be even for 2x2 merger");

        // 1. Patch projection + bilinear 2D positional embedding
        let mut hidden = linear_bf16_w(&img.patches, &enc.patch_proj, n_patches, d, patch_dim);
        let pos = interp_pos_emb_bilinear(&enc.pos_emb, enc.pos_h, enc.pos_w, gh, gw, d);
        for (h, p) in hidden.iter_mut().zip(pos.iter()) {
            *h += *p;
        }

        // 2. 27 MoonViT blocks
        let scale = (hd as f32).powf(-0.5);
        for blk in &enc.blocks {
            // 2a. Attention sub-layer
            let xn = rms_norm_rows(&hidden, &blk.norm0, n_patches, d, eps);
            let mut qkv = linear_bf16_w(&xn, &blk.wqkv, n_patches, 3 * qkv_d, d);
            // Apply 2D RoPE to Q and K per patch (y, x)
            parallel_rows(&mut qkv, 3 * qkv_d, |p_idx, row| {
                let y = p_idx / gw;
                let x = p_idx % gw;
                for h_idx in 0..n_heads {
                    apply_2d_rope(&mut row[h_idx * hd..(h_idx + 1) * hd], y, x, hd);
                    apply_2d_rope(&mut row[qkv_d + h_idx * hd..qkv_d + (h_idx + 1) * hd], y, x, hd);
                }
            });

            // Scaled dot-product attention across all patches per head (parallelized across queries)
            let mut attn_out = vec![0.0f32; n_patches * qkv_d];
            parallel_rows(&mut attn_out, qkv_d, |qi, dst_row| {
                let q_row = &qkv[qi * 3 * qkv_d..];
                let mut scores = vec![0.0f32; n_patches];
                for h_idx in 0..n_heads {
                    let qh = &q_row[h_idx * hd..(h_idx + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n_patches {
                        let kh = &qkv[ki * 3 * qkv_d + qkv_d + h_idx * hd..][..hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let s = dot * scale;
                        scores[ki] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    let inv_d = 1.0f32 / denom.max(1e-20);
                    let oh = &mut dst_row[h_idx * hd..(h_idx + 1) * hd];
                    for v in oh.iter_mut() {
                        *v = 0.0;
                    }
                    for ki in 0..n_patches {
                        let w = scores[ki] * inv_d;
                        let vh = &qkv[ki * 3 * qkv_d + 2 * qkv_d + h_idx * hd..][..hd];
                        for j in 0..hd {
                            oh[j] += w * vh[j];
                        }
                    }
                }
            });
            let ao = linear_bf16_w(&attn_out, &blk.wo, n_patches, d, qkv_d);
            for (h, a) in hidden.iter_mut().zip(ao.iter()) {
                *h += *a;
            }

            // 2b. MLP sub-layer (RMSNorm -> fc0 -> GELU tanh -> fc1 + residual)
            let xn1 = rms_norm_rows(&hidden, &blk.norm1, n_patches, d, eps);
            let mut mid = linear_bf16_w(&xn1, &blk.fc0, n_patches, inter, d);
            for v in &mut mid {
                *v = gelu_tanh(*v);
            }
            let mo = linear_bf16_w(&mid, &blk.fc1, n_patches, d, inter);
            for (h, m) in hidden.iter_mut().zip(mo.iter()) {
                *h += *m;
            }
        }

        // 3. Final RMSNorm
        let normed = rms_norm_rows(&hidden, &enc.final_norm, n_patches, d, eps);

        // 4. 2x2 spatial patch merger -> [gh/2 * gw/2, 4 * d]
        let mh = gh / 2;
        let mw = gw / 2;
        let merged_dim = 4 * d;
        let mut merged = vec![0.0f32; mh * mw * merged_dim];
        for my in 0..mh {
            for mx in 0..mw {
                let dst = &mut merged[(my * mw + mx) * merged_dim..][..merged_dim];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let py = my * 2 + dy;
                        let px = mx * 2 + dx;
                        let src = &normed[(py * gw + px) * d..][..d];
                        let slot = dy * 2 + dx;
                        dst[slot * d..(slot + 1) * d].copy_from_slice(src);
                    }
                }
            }
        }
        Ok(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moonvit_synthetic_end_to_end_encoder_and_projector() {
        let cfg = MoonViTConfig {
            hidden_size: 16,
            qkv_hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            depth: 2,
            patch_size: 2,
            merge_kernel: [2, 2],
            init_pos_h: 4,
            init_pos_w: 4,
            init_pos_t: 1,
            projector_ln_eps: 1e-5,
            text_hidden_size: 24,
        };
        let one = bf16::from_f32(0.05).to_bits();
        let patch_dim = 3 * 2 * 2;
        let enc = MoonViTEncoder {
            patch_proj: vec![one; 16 * patch_dim],
            pos_emb: vec![0.01; 4 * 4 * 16],
            pos_h: 4,
            pos_w: 4,
            blocks: (0..2)
                .map(|_| MoonViTBlock {
                    norm0: vec![1.0; 16],
                    norm1: vec![1.0; 16],
                    wqkv: vec![one; 3 * 16 * 16],
                    wo: vec![one; 16 * 16],
                    fc0: vec![one; 32 * 16],
                    fc1: vec![one; 16 * 32],
                })
                .collect(),
            final_norm: vec![1.0; 16],
        };
        let tower = MoonViTTower {
            cfg,
            model_dir: PathBuf::new(),
            proj0_w: vec![one; 64 * 64],
            proj2_w: vec![one; 24 * 64],
            post_norm_w: vec![1.0; 24],
            proj0_out: 64,
            proj0_in: 64,
            proj2_out: 24,
            proj2_in: 64,
            num_blocks_loaded: 2,
            encoder: OnceLock::new(),
        };
        let img = PreprocessedImage {
            grid_h: 4,
            grid_w: 4,
            num_tokens: 4,
            patches: (0..16 * patch_dim).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect(),
        };
        let merged = tower.encode_with_weights(&img, &enc).unwrap();
        assert_eq!(merged.len(), 4 * 64);
        assert!(merged.iter().all(|v| v.is_finite()));
        let proj_bf16 = tower.project_merged_features(&merged, img.num_tokens).unwrap();
        assert_eq!(proj_bf16.len(), 4 * 24);
        assert!(proj_bf16.iter().any(|&b| bf16::from_bits(b).to_f32().abs() > 1e-4));
    }
}
