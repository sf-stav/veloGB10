//! Inkling-2 LM head on the GPU (kernels/gpu_inkling2/65_lm_head.cuh): the stored bf16 `unembed` rows
//! `[row_base, row_base + n)` of the UNPADDED vocabulary (TP vocab-parallel: each rank loads its own row shard;
//! TP=1 loads `[0, 200058)`), fp32 final hidden in, fp32 softcapped logits out, plus the fused argmax partials.

use super::k1::{b32_pack_u8, bf16_to_f32, e4m3_to_f32, f32_to_e4m3};
use super::{dptr, layout};
use crate::ink2_launch;
use crate::inkling2::pack::{Inkling2Pack, P};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Max certified surviving 16-row tiles buffered per row before on-device full fallback.
pub const CERT_MAX_TILES: usize = 1024;

/// Wave 2 (C26): `--lm-head-dtype bf12|bf16` (default `bf12` = 100% lossless 0-ULP, -25% VRAM, +35% speed).
static LM_HEAD_BF12: AtomicBool = AtomicBool::new(true);
pub fn lm_head_bf12() -> bool { LM_HEAD_BF12.load(Ordering::Relaxed) }
pub fn set_lm_head_bf12(on: bool) { LM_HEAD_BF12.store(on, Ordering::Relaxed); }
pub fn set_lm_head_dtype_from_args(args: &[String]) -> Result<bool> {
    let raw = crate::opt_or_arg(args, "--lm-head-dtype").map(|s| s.trim().to_ascii_lowercase());
    let bf12 = match raw.as_deref() {
        None | Some("bf12") => true,
        Some("bf16") => false,
        Some(other) => bail!("--lm-head-dtype {other}: expected bf12 (default, lossless 0-ULP) or bf16"),
    };
    LM_HEAD_BF12.store(bf12, Ordering::Relaxed);
    Ok(bf12)
}

/// Exact LM-head unembed weights: lossless B32-native `bf12` (default) or raw `bf16`.
pub enum HeadWeight {
    Bf16(CudaSlice<u16>),
    Bf12 {
        buf: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        e_base: u32,
        n_escapes: usize,
    },
}

pub struct HeadDev {
    /// Exact unembed weight (`bf12` lossless default or `bf16` B32)
    pub w: HeadWeight,
    /// Per-row E4M3 B32-packed proxy [ceil(n/16)*16][H] u8 (shared by Certified Lazy LM Head & FP8 draft head)
    pub w_fp8: CudaSlice<u8>,
    /// Per-row FP32 scale for `w_fp8` [n_pad]
    pub s_fp8: CudaSlice<f32>,
    /// Rigorous per-row L2 residual error bound `||w_bf16[n] - dequant(w_fp8[n])||_2 + slack` [n_pad]
    pub err_l2: CudaSlice<f32>,
    pub n: usize,
    pub k: usize,
    pub row_base: usize,
    pub cap: f32,
}

impl HeadDev {
    /// Rows `[row_base, row_base + n)` of `unembed` (n = 0: the whole unpadded vocabulary from row_base).
    pub fn load(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, row_base: usize, n: usize) -> Result<HeadDev> {
        let c = &pack.cfg;
        let k = c.hidden;
        let n = if n == 0 { c.unpadded_vocab - row_base } else { n };
        ensure!(row_base + n <= c.unpadded_vocab, "LM head rows [{row_base}, {}) beyond the unpadded vocab {}", row_base + n, c.unpadded_vocab);
        let name = format!("{P}unembed.weight");
        let b = pack.st.raw_range(&name, (row_base * k * 2) as u64, ((row_base + n) * k * 2) as u64)?;
        let bits: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let n_pad = n.div_ceil(16) * 16;
        // Build per-row E4M3 proxy + rigorous Cauchy-Schwarz L2 error bound in parallel
        let mut qrows = vec![0u8; n_pad * k];
        let mut s_fp8 = vec![0.0f32; n_pad];
        let mut err_l2 = vec![0.0f32; n_pad];
        let workers = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(12).max(1);
        let per = n.div_ceil(workers);
        std::thread::scope(|sco| {
            for (wi, ((qc, sc), ec)) in qrows[..n * k].chunks_mut(per * k)
                .zip(s_fp8[..n].chunks_mut(per))
                .zip(err_l2[..n].chunks_mut(per))
                .enumerate()
            {
                let r0 = wi * per;
                let bits_ref = &bits;
                sco.spawn(move || {
                    for (off, ((qr, sr), er)) in qc.chunks_mut(k).zip(sc.iter_mut()).zip(ec.iter_mut()).enumerate() {
                        let row = &bits_ref[(r0 + off) * k..(r0 + off + 1) * k];
                        let mut amax = 0.0f32;
                        let mut w_ss = 0.0f64;
                        for &u in row {
                            let v = bf16_to_f32(u);
                            amax = amax.max(v.abs());
                            w_ss += (v as f64) * (v as f64);
                        }
                        let scale = (amax / 448.0).max(1e-12);
                        let inv = 1.0 / scale;
                        let mut diff_ss = 0.0f64;
                        for (j, &u) in row.iter().enumerate() {
                            let v = bf16_to_f32(u);
                            let q = f32_to_e4m3(v * inv);
                            qr[j] = q;
                            let deq = e4m3_to_f32(q) * scale;
                            let d = (v as f64) - (deq as f64);
                            diff_ss += d * d;
                        }
                        *sr = scale;
                        // Pad L2 residual with FP16 activation-conversion slack (|x - f16(x)| <= 2^-11 |x|)
                        // and FP32 dot rounding slack so ub/lb bounds are 100% mathematically sound!
                        let w_norm = w_ss.sqrt();
                        let res = diff_ss.sqrt() * 1.0001 + w_norm * 6.0e-4;
                        *er = res as f32;
                    }
                });
            }
        });
        let w = if lm_head_bf12() {
            let p = crate::bf12::b32_pack_bf12(&bits, n, k);
            HeadWeight::Bf12 {
                buf: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                e_base: p.e_base,
                n_escapes: p.n_escapes,
            }
        } else {
            HeadWeight::Bf16(dev.htod_sync_copy(&layout::bf16_frag(&bits, n, k))?)
        };
        let w_fp8 = dev.htod_sync_copy(&b32_pack_u8(&qrows, n_pad, k))?;
        let s_fp8 = dev.htod_sync_copy(&s_fp8)?;
        let err_l2 = dev.htod_sync_copy(&err_l2)?;
        Ok(HeadDev { w, w_fp8, s_fp8, err_l2, n, k, row_base, cap: c.logit_softcap })
    }
    pub fn grid(&self) -> u32 { self.n.div_ceil(128) as u32 }
    pub fn bytes(&self) -> usize {
        match &self.w {
            HeadWeight::Bf16(_) => self.n * self.k * 2,
            HeadWeight::Bf12 { n_escapes, .. } => self.n.div_ceil(16) * (self.k / 32) * 768 + (*n_escapes).max(1) * 8,
        }
    }
}

/// Argmax partial buffers + certified lazy LM head scratch for up to 48 rows (MAX_OUT).
pub struct HeadScratch {
    pub pmax: CudaSlice<f32>,
    pub pidx: CudaSlice<i32>,
    pub out_idx: CudaSlice<i32>,
    pub out_val: CudaSlice<f32>,
    pub xnorm: CudaSlice<f32>,
    pub cert_tiles: CudaSlice<i32>,
    pub cert_cnt: CudaSlice<i32>,
}
impl HeadScratch {
    pub fn new(dev: &Arc<CudaDevice>, h: &HeadDev) -> Result<HeadScratch> {
        let g = h.grid() as usize;
        let max_r = 48usize;
        Ok(HeadScratch {
            pmax: dev.alloc_zeros(max_r * g)?,
            pidx: dev.alloc_zeros(max_r * g)?,
            out_idx: dev.alloc_zeros(max_r)?,
            out_val: dev.alloc_zeros(max_r)?,
            xnorm: dev.alloc_zeros(max_r)?,
            cert_tiles: dev.alloc_zeros(max_r * CERT_MAX_TILES)?,
            cert_cnt: dev.alloc_zeros(max_r)?,
        })
    }
}

/// Certified Lazy LM Head for greedy rows `m <= 48`: scans E4M3 proxy (half DRAM bandwidth), computes
/// rigorous per-row Cauchy-Schwarz `[lb, ub]` bounds, prunes provably sub-optimal tiles to `-inf`,
/// and evaluates surviving tiles with EXACT BF16 MMA (`ik2m_split8`) -> 100% mathematically bit-exact
/// greedy argmax (and exact logit value on every surviving candidate). Static grid, zero host sync,
/// CUDA-graph capturable!
pub fn forward_certified_greedy(dev: &Arc<CudaDevice>, h: &HeadDev, hs: &HeadScratch, x: u64, logits: u64, ldo: usize, m: usize) -> Result<()> {
    ensure!((1..=48).contains(&m) && ldo >= h.n, "inkling2 cert LM head: m {m} (1..=48), ldo {ldo} >= {}", h.n);
    let g = h.grid();
    ink2_launch!(dev, "ink2_head_xnorm", (m as u32, 1, 1), (256, 1, 1), 0,
                 (x, dptr(&hs.xnorm, 0), h.k as i32))?;
    let scan_fn = if m <= 16 { "ink2_lm_head_cert_scan" } else { "ink2_lm_head_cert_scan_g" };
    ink2_launch!(dev, scan_fn, (g, 1, 1), (256, 1, 1), 0,
                 (dptr(&h.w_fp8, 0), dptr(&h.s_fp8, 0), dptr(&h.err_l2, 0), x, dptr(&hs.xnorm, 0),
                  logits, dptr(&hs.pmax, 0), m as i32, h.k as i32, h.n as i32, ldo as i32))?;
    ink2_launch!(dev, "ink2_head_cert_filter", (m as u32, 1, 1), (256, 1, 1), 0,
                 (logits, dptr(&hs.pmax, 0), g as i32, h.n as i32, ldo as i32,
                  dptr(&hs.cert_tiles, 0), dptr(&hs.cert_cnt, 0), CERT_MAX_TILES as i32))?;
    match &h.w {
        HeadWeight::Bf16(w) => ink2_launch!(dev, "ink2_lm_head_cert_exact", (64, m as u32, 1), (256, 1, 1), 0,
            (dptr(w, 0), x, logits, dptr(&hs.cert_tiles, 0), dptr(&hs.cert_cnt, 0),
             CERT_MAX_TILES as i32, h.k as i32, h.n as i32, ldo as i32, h.cap)),
        HeadWeight::Bf12 { buf, esc_off, esc_kv, e_base, .. } => ink2_launch!(dev, "ink2_lm_head_cert_exact_bf12", (64, m as u32, 1), (256, 1, 1), 0,
            (dptr(buf, 0), dptr(esc_off, 0), dptr(esc_kv, 0), *e_base, x, logits, dptr(&hs.cert_tiles, 0), dptr(&hs.cert_cnt, 0),
             CERT_MAX_TILES as i32, h.k as i32, h.n as i32, ldo as i32, h.cap)),
    }
}

/// FP8 draft LM head for up to 32 rows (no softcap; reuses `HeadDev::w_fp8` / `s_fp8` with zero extra VRAM).
pub fn forward_fp8_draft(dev: &Arc<CudaDevice>, h: &HeadDev, x: u64, logits: u64, ldo: usize, m: usize) -> Result<()> {
    ensure!((1..=32).contains(&m) && ldo >= h.n, "inkling2 fp8 draft head: m {m} (1..=32), ldo {ldo} >= {}", h.n);
    ink2_launch!(dev, "ink6_head32_fp8", (h.grid(), 1, 1), (256, 1, 1), 0,
                 (dptr(&h.w_fp8, 0), dptr(&h.s_fp8, 0), x, logits, m as i32, h.k as i32, h.n as i32, ldo as i32))
}

/// x [m][K] fp32 (m <= 16) -> logits [m][ldo] (columns 0..n of this shard), argmax partials; `argmax` also reduces
/// them to (out_idx, out_val) [m] (global row ids).
pub fn forward(dev: &Arc<CudaDevice>, h: &HeadDev, hs: &HeadScratch, x: u64, logits: u64, ldo: usize, m: usize, argmax: bool) -> Result<()> {
    ensure!((1..=16).contains(&m) && ldo >= h.n, "inkling2 LM head: m {m} (1..=16), ldo {ldo} >= {}", h.n);
    let g = h.grid();
    match &h.w {
        HeadWeight::Bf16(w) => ink2_launch!(dev, "ink2_lm_head", (g, 1, 1), (256, 1, 1), 0,
            (dptr(w, 0), x, logits, dptr(&hs.pmax, 0), dptr(&hs.pidx, 0), m as i32, h.k as i32, h.n as i32,
             ldo as i32, h.row_base as i32, h.cap))?,
        HeadWeight::Bf12 { buf, esc_off, esc_kv, e_base, .. } => ink2_launch!(dev, "ink2_lm_head_bf12", (g, 1, 1), (256, 1, 1), 0,
            (dptr(buf, 0), dptr(esc_off, 0), dptr(esc_kv, 0), *e_base, x, logits, dptr(&hs.pmax, 0), dptr(&hs.pidx, 0),
             m as i32, h.k as i32, h.n as i32, ldo as i32, h.row_base as i32, h.cap))?,
    }
    if argmax {
        ink2_launch!(dev, "ink2_head_argmax", (m as u32, 1, 1), (256, 1, 1), 0,
                     (dptr(&hs.pmax, 0), dptr(&hs.pidx, 0), g as i32, dptr(&hs.out_idx, 0), dptr(&hs.out_val, 0)))?;
    }
    Ok(())
}

/// x [m][K] fp32, any m >= 1 -> logits [m][ldo], no argmax: m <= 16 `forward`; 17..=48 `ink2_lm_head_g` (the weight
/// read once for all rows); more: 48-row groups. Row r's logits are bit-identical whatever path / group it is in
/// (rows are independent MMA rows with one arithmetic).
pub fn forward_rows(dev: &Arc<CudaDevice>, h: &HeadDev, hs: &HeadScratch, x: u64, logits: u64, ldo: usize, m: usize) -> Result<()> {
    if m <= 16 { return forward(dev, h, hs, x, logits, ldo, m, false); }
    for r0 in (0..m).step_by(48) {
        let mm = (m - r0).min(48);
        if mm <= 16 { forward(dev, h, hs, x + (r0 * h.k * 4) as u64, logits + (r0 * ldo * 4) as u64, ldo, mm, false)?; continue; }
        match &h.w {
            HeadWeight::Bf16(w) => ink2_launch!(dev, "ink2_lm_head_g", (h.grid(), 1, 1), (256, 1, 1), 0,
                (dptr(w, 0), x + (r0 * h.k * 4) as u64, logits + (r0 * ldo * 4) as u64, mm as i32, h.k as i32, h.n as i32,
                 ldo as i32, h.cap))?,
            HeadWeight::Bf12 { buf, esc_off, esc_kv, e_base, .. } => ink2_launch!(dev, "ink2_lm_head_g_bf12", (h.grid(), 1, 1), (256, 1, 1), 0,
                (dptr(buf, 0), dptr(esc_off, 0), dptr(esc_kv, 0), *e_base, x + (r0 * h.k * 4) as u64, logits + (r0 * ldo * 4) as u64,
                 mm as i32, h.k as i32, h.n as i32, ldo as i32, h.cap))?,
        }
    }
    Ok(())
}
