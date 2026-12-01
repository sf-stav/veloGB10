//! DWarp-v1 optional GPU drafter (`--spec-source dwarp --draft-dir <dir>`), Phases 1 & 2.
//!
//! Kernels: `kernels/gpu_inkling2/a1_dwarp.cuh` (`ink7_*`) + reused generalized `ink6_*` / `ink2_vp_topk128`.
//! Canonical PyTorch source: `tools/inkling2/dwarp_model.py`. CPU oracle: `src/inkling2/mtp/dwarp_cpu.rs`.
//!
//! Architectural highlights:
//!   * 4-layer hybrid backbone (`local_layer_ids = [0, 1, 3]` SWA-1024, `[2]` Global) at `B = 16` (up to 15 drafts/round)
//!   * Tree-aware `DynConv2` (`group_size = 16`) wrapping Attention & MLP on every layer
//!   * 5-tap loop-trajectory fusion `[5, 17, 29, 41, 48]` + cross-loop convergence delta `delta_13 = RMSNorm(tap[3] - tap[1])`
//!   * Unified block inputs: Cold `[MASK] + slot_pos + sD`, Carry-Over Edit (rejected tails), Pass-2 Commit (Phase 3 ready)
//!   * Sampler-conditioned `(temperature, top_p)` MLP (`samp_feat` + `samp_to_hidden`)
//!   * `DWarpHead`: Micro-RNN + context-gated bilinear `pair_gate` + `pivot_mlp` + folded `[V, 256]` head
//!   * L1 Top-`S` (`64`/`128`) shortlisted Markov scoring (1-CTA TP1, 256-B `all_reduce` TP2..8) + 100% lossless
//!     exact rejection sampling with 256-slot SMEM hash-table residual `(p - q)+`
//!   * Phase 2 NVFP4 (`4/6-MSE`, `0.5625 B/elem`) dense projection kernels (`ProjWNv4`), loading either
//!     pre-quantized `dwarp_nvfp4.safetensors` or quantizing on-the-fly from BF16 `dwarp.safetensors`

use super::super::config::DwarpConfig;
use super::super::gpu::head::{self, HeadWeight};
use super::super::gpu::k1::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_e4m3, proj_ks, ProjW, ProjW8};
use super::super::gpu::{dp, Ink2Kernels, KArgs};
use super::super::model::{GpuModel, CHUNK};
use super::super::pack::{open_single, Inkling2Pack};
use super::gpu::fuse_alpha;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceRepr, DeviceSlice};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DWARP_BMAX: usize = 16;
pub const DWARP_GMAX: usize = DWARP_BMAX - 1; // 15 drafts max
pub const DWARP_LMAX: usize = 8; // max concurrent lanes batched in one draft_multi forward
const LSE_G: usize = 128;
const FOLD_G: usize = 384;
const SMP_G: usize = 128;
const SMAX: usize = 64;
const LOCAL_CAP: usize = 2048;
const FULL_CAP: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DwarpDtype {
    Auto,
    Fp8,
    Bf16,
    Nvfp4,
}

impl DwarpDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp8" | "e4m3" => Ok(Self::Fp8),
            "bf16" => Ok(Self::Bf16),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("--inkling2-dwarp-dtype {other}: expected auto, fp8, bf16, or nvfp4"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DwarpTreeMode {
    Off,
    Auto,
    On,
}

impl DwarpTreeMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" => Ok(Self::On),
            other => bail!("--inkling2-dwarp-tree {other}: expected off, auto, or on"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DwarpOpts {
    pub dir: PathBuf,
    pub max_drafts: usize,
    pub shortlist: usize,
    pub edit: bool,
    pub dtype: DwarpDtype,
    pub tree: DwarpTreeMode,
}

// ---------------------------------------------------------------------------------------------------------- Phase 2 NVFP4 dense projection
const E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const NV4_DEN: f32 = 1536.0; // 4/6-MSE (6 * 256)

#[inline]
fn quant_e2m1_nib(v: f32, inv_sf: f32) -> (u8, f32) {
    let s = if v.is_sign_negative() { 8u8 } else { 0u8 };
    let a = v.abs() * inv_sf;
    // Decision boundaries = midpoints of [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    let c: usize = if a < 0.25 { 0 }
        else if a < 0.75 { 1 }
        else if a < 1.25 { 2 }
        else if a < 1.75 { 3 }
        else if a < 2.5 { 4 }
        else if a < 3.5 { 5 }
        else if a < 5.0 { 6 }
        else { 7 };
    let rec = if s != 0 { -E2M1_POS[c] } else { E2M1_POS[c] };
    (s | (c as u8), rec)
}

/// Exact 4/6-MSE NVFP4 quantizer (`[n, k]` f32 -> `(codes [n, k/2], scales [n, k/16], gs = amax / 1536.0)`).
pub fn quantize_nvfp4_46mse(w: &[f32], n: usize, k: usize, max_threads: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(w.len(), n * k);
    assert!(k % 32 == 0);
    let mut amax = 0.0f32;
    for &x in w { amax = amax.max(x.abs()); }
    if amax == 0.0 {
        return (vec![0u8; n * (k / 2)], vec![0u8; n * (k / 16)], 1.0f32);
    }
    let gs = (amax / NV4_DEN).max(1e-12);
    let mut codes = vec![0u8; n * (k / 2)];
    let mut scales = vec![0u8; n * (k / 16)];
    let th = max_threads.clamp(1, 16);
    let per = n.div_ceil(th).max(1);
    let nb = k / 16;
    std::thread::scope(|sco| {
        for (ci, (c_chunk, s_chunk)) in codes.chunks_mut(per * (k / 2)).zip(scales.chunks_mut(per * nb)).enumerate() {
            let r0 = ci * per;
            let nr = s_chunk.len() / nb;
            let w_src = &w[r0 * k..(r0 + nr) * k];
            sco.spawn(move || {
                for r in 0..nr {
                    let wr = &w_src[r * k..(r + 1) * k];
                    let cr = &mut c_chunk[r * (k / 2)..(r + 1) * (k / 2)];
                    let sr = &mut s_chunk[r * nb..(r + 1) * nb];
                    for b in 0..nb {
                        let blk = &wr[b * 16..(b + 1) * 16];
                        let mut bmax = 0.0f32;
                        for &x in blk { bmax = bmax.max(x.abs()); }
                        if bmax == 0.0 {
                            sr[b] = 0;
                            continue;
                        }
                        let s6 = f32_to_e4m3((bmax / (6.0 * gs)).min(448.0));
                        let s4 = f32_to_e4m3((bmax / (4.0 * gs)).min(448.0));
                        let sf6 = (e4m3_to_f32(s6) * gs).max(1e-30);
                        let sf4 = (e4m3_to_f32(s4) * gs).max(1e-30);
                        let inv6 = 1.0 / sf6;
                        let inv4 = 1.0 / sf4;
                        let mut nib6 = [0u8; 16];
                        let mut nib4 = [0u8; 16];
                        let (mut e6, mut e4) = (0.0f32, 0.0f32);
                        for i in 0..16 {
                            let x = blk[i];
                            let (q6, r6) = quant_e2m1_nib(x, inv6);
                            let d6 = x - r6 * sf6;
                            e6 += d6 * d6;
                            nib6[i] = q6;
                            let (q4, r4) = quant_e2m1_nib(x, inv4);
                            let d4 = x - r4 * sf4;
                            e4 += d4 * d4;
                            nib4[i] = q4;
                        }
                        let (best_s, best_n) = if e4 < e6 { (s4, &nib4) } else { (s6, &nib6) };
                        sr[b] = best_s;
                        let dst = &mut cr[b * 8..(b + 1) * 8];
                        for i in 0..8 {
                            dst[i] = best_n[2 * i] | (best_n[2 * i + 1] << 4);
                        }
                    }
                }
            });
        }
    });
    (codes, scales, gs)
}

pub struct PackedProjWNv4 {
    pub codes: Vec<u32>,
    pub scales: Vec<u16>,
    pub gs: Vec<f32>,
    pub k: usize,
    pub n_pad: usize,
    pub offs: Vec<usize>,
}

pub struct ProjWNv4 {
    pub codes: CudaSlice<u32>,
    pub scales: CudaSlice<u16>,
    pub gs: CudaSlice<f32>,
    pub k: usize,
    pub n_pad: usize,
    pub offs: Vec<usize>,
}

impl ProjWNv4 {
    pub fn ntiles(&self) -> usize { self.n_pad / 16 }
    pub fn bytes(&self) -> usize { self.codes.len() * 4 + self.scales.len() * 2 + self.gs.len() * 4 }

    /// Pack pre-quantized segments `(&codes[r, k/2], &scales[r, k/16], gs_val, r)` into B32 NVFP4 layout.
    pub fn pack_prequant(segs: &[(&[u8], &[u8], f32, usize)], k: usize) -> Result<PackedProjWNv4> {
        ensure!(k % 32 == 0, "ProjWNv4 K {k} must be multiple of 32");
        let mut offs = Vec::with_capacity(segs.len());
        let mut n_pad = 0usize;
        for &(c, s, _, r) in segs {
            ensure!(c.len() == r * (k / 2) && s.len() == r * (k / 16), "ProjWNv4 seg shape mismatch");
            offs.push(n_pad);
            n_pad += r.div_ceil(16) * 16;
        }
        let mut c_flat = vec![0u8; n_pad * (k / 2)];
        let mut s_flat = vec![0u8; n_pad * (k / 16)];
        let mut gs_vec = vec![0.0f32; n_pad];
        for (si, &(c, s, gv, r)) in segs.iter().enumerate() {
            let r0 = offs[si];
            c_flat[r0 * (k / 2)..(r0 + r) * (k / 2)].copy_from_slice(c);
            s_flat[r0 * (k / 16)..(r0 + r) * (k / 16)].copy_from_slice(s);
            for v in &mut gs_vec[r0..r0 + r] { *v = gv; }
        }
        let nt = n_pad / 16;
        let g_cnt = k / 32;
        let mut codes_out = vec![0u32; nt * g_cnt * 32 * 2];
        let mut scales_out = vec![0u16; nt * g_cnt * 16];
        for t in 0..nt {
            for gg in 0..g_cnt {
                for lane in 0..32 {
                    let (gid, tig) = (lane >> 2, lane & 3);
                    let row0 = 16 * t + gid;
                    let row1 = 16 * t + 8 + gid;
                    let k_byte = 16 * gg + 4 * tig;
                    let c0 = u32::from_le_bytes([
                        c_flat[row0 * (k / 2) + k_byte],
                        c_flat[row0 * (k / 2) + k_byte + 1],
                        c_flat[row0 * (k / 2) + k_byte + 2],
                        c_flat[row0 * (k / 2) + k_byte + 3],
                    ]);
                    let c1 = u32::from_le_bytes([
                        c_flat[row1 * (k / 2) + k_byte],
                        c_flat[row1 * (k / 2) + k_byte + 1],
                        c_flat[row1 * (k / 2) + k_byte + 2],
                        c_flat[row1 * (k / 2) + k_byte + 3],
                    ]);
                    let dst = ((t * g_cnt + gg) * 32 + lane) * 2;
                    codes_out[dst] = c0;
                    codes_out[dst + 1] = c1;
                }
                for gid in 0..8 {
                    let row0 = 16 * t + gid;
                    let row1 = 16 * t + 8 + gid;
                    for mb in 0..2 {
                        let sb0 = s_flat[row0 * (k / 16) + 2 * gg + mb];
                        let sb1 = s_flat[row1 * (k / 16) + 2 * gg + mb];
                        scales_out[(t * g_cnt + gg) * 16 + gid * 2 + mb] = (sb0 as u16) | ((sb1 as u16) << 8);
                    }
                }
            }
        }
        Ok(PackedProjWNv4 { codes: codes_out, scales: scales_out, gs: gs_vec, k, n_pad, offs })
    }

    pub fn pack_from_f32(segs: &[&[f32]], k: usize, max_threads: usize) -> Result<PackedProjWNv4> {
        let mut qs = Vec::with_capacity(segs.len());
        for &s in segs {
            ensure!(s.len() % k == 0, "ProjWNv4 seg len {} % K {k}", s.len());
            let r = s.len() / k;
            let (c, sc, g) = quantize_nvfp4_46mse(s, r, k, max_threads);
            qs.push((c, sc, g, r));
        }
        let refs: Vec<(&[u8], &[u8], f32, usize)> = qs.iter().map(|(c, sc, g, r)| (c.as_slice(), sc.as_slice(), *g, *r)).collect();
        Self::pack_prequant(&refs, k)
    }

    pub fn upload(dev: &Arc<CudaDevice>, p: PackedProjWNv4) -> Result<Self> {
        Ok(ProjWNv4 {
            codes: dev.htod_sync_copy(&p.codes)?,
            scales: dev.htod_sync_copy(&p.scales)?,
            gs: dev.htod_sync_copy(&p.gs)?,
            k: p.k,
            n_pad: p.n_pad,
            offs: p.offs,
        })
    }
}

enum PackedDwarpProj {
    Bf16(Vec<u16>, usize, usize, Vec<usize>),
    Fp8(super::super::gpu::k1::PackedProjW8),
    Nvfp4(PackedProjWNv4),
}

enum DwarpProj {
    Bf16(ProjW),
    Fp8(ProjW8),
    Nvfp4(ProjWNv4),
}

impl DwarpProj {
    fn pack_f32(segs: &[&[f32]], k: usize, dt: DwarpDtype, th: usize) -> Result<PackedDwarpProj> {
        match dt {
            DwarpDtype::Bf16 => {
                let mut rows: Vec<u16> = Vec::new();
                let mut offs = Vec::with_capacity(segs.len());
                let mut n = 0usize;
                for s in segs {
                    ensure!(s.len() % k == 0);
                    offs.push(n);
                    rows.extend(s.iter().map(|&x| f32_to_bf16(x)));
                    let r = s.len() / k;
                    let pad = r.div_ceil(16) * 16 - r;
                    rows.extend(std::iter::repeat(0u16).take(pad * k));
                    n += r + pad;
                }
                let packed = super::super::gpu::k1::b32_pack(&rows, n, k);
                Ok(PackedDwarpProj::Bf16(packed, k, n, offs))
            }
            DwarpDtype::Fp8 | DwarpDtype::Auto => Ok(PackedDwarpProj::Fp8(ProjW8::pack_cpu(segs, k, th)?)),
            DwarpDtype::Nvfp4 => Ok(PackedDwarpProj::Nvfp4(ProjWNv4::pack_from_f32(segs, k, th)?)),
        }
    }

    fn upload(dev: &Arc<CudaDevice>, p: PackedDwarpProj) -> Result<Self> {
        Ok(match p {
            PackedDwarpProj::Bf16(buf, k, n_pad, offs) => Self::Bf16(ProjW { buf: dev.htod_sync_copy(&buf)?, k, n_pad, offs }),
            PackedDwarpProj::Fp8(p8) => Self::Fp8(ProjW8::upload(dev, p8)?),
            PackedDwarpProj::Nvfp4(p4) => Self::Nvfp4(ProjWNv4::upload(dev, p4)?),
        })
    }

    fn n_pad(&self) -> usize {
        match self { Self::Bf16(w) => w.n_pad, Self::Fp8(w) => w.n_pad, Self::Nvfp4(w) => w.n_pad }
    }

    fn bytes(&self) -> usize {
        match self { Self::Bf16(w) => w.bytes(), Self::Fp8(w) => w.bytes(), Self::Nvfp4(w) => w.bytes() }
    }

    fn launch(&self, k: &Ink2Kernels, x: u64, y: u64, ldy: usize, m: usize) -> Result<()> {
        match self {
            Self::Bf16(w) => k.proj(w, x, x, x, 1 << 30, 1 << 30, y, ldy, m, 0),
            Self::Fp8(w) => k.proj8(w, x, x, x, 1 << 30, 1 << 30, y, ldy, m, 0),
            Self::Nvfp4(w) => {
                let nt = w.ntiles();
                let mut a = KArgs::new();
                a.v(dp(&w.codes)).v(dp(&w.scales)).v(dp(&w.gs))
                    .v(x).v(x).v(x).v(1i32 << 30).v(1i32 << 30)
                    .v(y).v(ldy as i32).v(m as i32).v(w.k as i32).v(nt as i32);
                if m <= 16 {
                    let ks = proj_ks(nt, w.k, 192);
                    let tpb = 8 / ks;
                    let name = format!("ink7_proj_nv4_dec_ks{ks}");
                    k.launch(&name, (nt.div_ceil(tpb) as u32, 1, 1), (256, 1, 1), 0, &mut a)
                } else {
                    k.launch("ink7_proj_nv4_wide", (nt.div_ceil(8) as u32, m.div_ceil(32) as u32, 1), (256, 1, 1), 0, &mut a)
                }
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixArgs8 { w: [u64; 8], al: [i32; 8] }
unsafe impl DeviceRepr for MixArgs8 {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtxArgs8 { y: [u64; 8], kn: [u64; 8], kc: [u64; 8], vc: [u64; 8], cap_mask: [u32; 8], ks: [u64; 8], vs: [u64; 8] }
unsafe impl DeviceRepr for CtxArgs8 {}

struct DynConv2Dev {
    base_w: CudaSlice<f32>,
    dyn_proj: ProjW,
}

struct DwarpLayerDev {
    local: bool,
    qkv: DwarpProj,
    kvctx: DwarpProj,
    o: DwarpProj,
    gu: DwarpProj,
    down: DwarpProj,
    dconv_attn: DynConv2Dev,
    dconv_mlp: DynConv2Dev,
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    k_norm_ctx: CudaSlice<f32>,
    dflare: CudaSlice<f32>,
}

enum FoldHead {
    Fp8 { w8: CudaSlice<u8>, s: CudaSlice<f32>, b: CudaSlice<f32> },
    Bf16 { w16: CudaSlice<u16>, b: CudaSlice<f32> },
}

pub struct DwarpDev {
    pub cfg: DwarpConfig,
    pub opts: DwarpOpts,
    pub eff_dtype: DwarpDtype,
    layers: Vec<DwarpLayerDev>,
    alpha: CudaSlice<f32>,
    pub alpha_host: Vec<f32>,
    norm: CudaSlice<f32>,
    mask_embed: CudaSlice<f32>,
    slot_pos_embed: CudaSlice<f32>,
    edit_embed: CudaSlice<f32>,
    edit_gate: CudaSlice<f32>,
    commit_embed: CudaSlice<f32>,
    // Host-side tiny sampler MLP (4 -> 64 -> 16 -> D, < 150 KB, < 4 us on Grace CPU)
    samp_w0: Vec<f32>, samp_b0: Vec<f32>,
    samp_w2: Vec<f32>, samp_b2: Vec<f32>,
    samp_to_hidden: Vec<f32>,
    // Markov + Pivot head
    mk_dflare: CudaSlice<f32>,
    loop_delta: ProjW,
    piv_w0: ProjW,
    piv_b0: CudaSlice<f32>,
    piv_w2: CudaSlice<f32>,
    piv_b2: f32,
    w1: CudaSlice<u16>,
    rnn: DwarpProj,
    rnn_b: CudaSlice<f32>,
    pg: ProjW,
    pg_b: CudaSlice<f32>,
    fold: FoldHead,
    pub hidden: usize,
    pub heads: usize,
    pub nkv: usize,
    pub gqa: usize,
    pub inter: usize,
    pub ntaps: usize,
    pub block: usize,
    pub ng: usize,
    pub tp_sharded: bool,
    pub n: usize,
    pub voff: usize,
    cap: f32,
    target_eps: f32,
    pub kv_fp8: bool,
}

pub struct DwarpLane {
    kv_fp8: bool,
    kc: Vec<CudaSlice<u16>>,
    vc: Vec<CudaSlice<u16>>,
    ks: Option<Vec<CudaSlice<f32>>>,
    vs: Option<Vec<CudaSlice<f32>>>,
    cap: Vec<usize>,
    frnn: CudaSlice<u16>,
    delta13b: CudaSlice<u16>,
    /// Host-side Carry-Over Edit tail from the previous round's rejected drafts (slots 1..=len).
    pub carry_toks: Vec<u32>,
    /// Head-side adaptive Markov step cap (`4..=15`) learned strictly from past completed rounds (exact stopping rule).
    pub dyn_k: usize,
    pub ema_c: f64,
}

impl DwarpLane {
    pub fn reset_carry(&mut self) {
        self.carry_toks.clear();
        self.dyn_k = 8;
        self.ema_c = 4.0;
    }

    /// Choose adaptive Markov step count for this round (`6..=cap` sampled, `8..=cap` greedy) from past-round history.
    pub fn k_for_round(&self, temp: f32, cap: usize) -> usize {
        let lo = if temp <= 0.0 { 8usize } else { 6usize }.min(cap);
        self.dyn_k.clamp(lo, cap)
    }

    /// Update adaptive Markov step cap from the just-completed round (history-only -> 100% mathematically lossless).
    pub fn update_dyn_k(&mut self, temp: f32, k_run: usize, c: usize, acc: usize, cap: usize) {
        let cap = cap.clamp(1, DWARP_GMAX);
        self.ema_c = 0.75 * self.ema_c + 0.25 * (c as f64);
        let lo = if temp <= 0.0 { 8usize } else { 6usize }.min(cap);
        if acc >= k_run && k_run < cap {
            self.dyn_k = (k_run + 4).min(cap);
        } else if c >= k_run && k_run < cap {
            self.dyn_k = (k_run + 2).min(cap);
        } else {
            let target = (self.ema_c.ceil() as usize + 3).clamp(lo, cap);
            self.dyn_k = if self.dyn_k > target { self.dyn_k - 1 } else { target };
        }
    }
}

pub struct DwarpSnap {
    kv: Vec<Option<(CudaSlice<u16>, CudaSlice<u16>)>>,
    ks_vs: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>>,
    frnn: CudaSlice<u16>,
    delta13b: CudaSlice<u16>,
}

struct DwarpBackboneGraphs {
    /// Cached CUDA graph exec for Embed + 4-layer DWarp backbone + FinalNorm + PivotMLP:
    /// `[0]` short ctx (`s = 8`), `[1]` long ctx (`s = 8` local, `s = SMAX` global), keyed by `lane.kc[0]` ptr.
    exec: [(u64, Option<(sys::CUgraph, sys::CUgraphExec)>); 2],
}
unsafe impl Send for DwarpBackboneGraphs {}
impl DwarpBackboneGraphs {
    fn new() -> Self { Self { exec: [(0, None), (0, None)] } }
}
impl Drop for DwarpBackboneGraphs {
    fn drop(&mut self) {
        unsafe {
            for (_, slot) in &mut self.exec {
                if let Some((g, x)) = slot.take() {
                    sys::cuGraphExecDestroy(x);
                    sys::cuGraphDestroy(g);
                }
            }
        }
    }
}

struct DwarpMarkovGraphs {
    /// Cached CUDA graph exec per `(max_steps, lane_frnn_ptr)` for the 1..15-step L1 shortlist Markov loop.
    exec: [(u64, Option<(sys::CUgraph, sys::CUgraphExec)>); 16],
}
unsafe impl Send for DwarpMarkovGraphs {}
impl DwarpMarkovGraphs {
    fn new() -> Self { Self { exec: std::array::from_fn(|_| (0, None)) } }
}
impl Drop for DwarpMarkovGraphs {
    fn drop(&mut self) {
        unsafe {
            for (_, slot) in &mut self.exec {
                if let Some((g, x)) = slot.take() {
                    sys::cuGraphExecDestroy(x);
                    sys::cuGraphDestroy(g);
                }
            }
        }
    }
}

pub struct DwarpWork {
    mixb: CudaSlice<u16>,
    ycx: CudaSlice<f32>,
    frnn_base: CudaSlice<u16>,
    ld_out: CudaSlice<f32>,
    h: CudaSlice<f32>,
    aux_emb: CudaSlice<f32>,
    xb: CudaSlice<u16>,
    xd: CudaSlice<u16>,
    dk: CudaSlice<f32>,
    y: CudaSlice<f32>,
    qf: CudaSlice<f32>,
    bk: CudaSlice<u16>,
    bv: CudaSlice<u16>,
    pm: CudaSlice<f32>,
    pl: CudaSlice<f32>,
    pacc: CudaSlice<f32>,
    att: CudaSlice<u16>,
    ao: CudaSlice<f32>,
    act: CudaSlice<u16>,
    fin: CudaSlice<f32>,
    finb: CudaSlice<u16>,
    // Sampler conditioning cache on device
    s16: CudaSlice<f32>,
    sd: CudaSlice<f32>,
    last_samp_key: Option<(u32, u32)>,
    // Block control metadata on device
    depths: CudaSlice<i32>,
    parent_idx: CudaSlice<i32>,
    pos_blk: CudaSlice<i32>,
    mode: CudaSlice<i32>,
    aux_toks: CudaSlice<i32>,
    blk_mask: CudaSlice<u16>,
    attn_meta: CudaSlice<i32>,
    linear_init_done: bool,
    // Pivot MLP scratch
    piv_in: CudaSlice<u16>,
    piv_y0: CudaSlice<f32>,
    piv_logits: CudaSlice<f32>,
    piv_probs: CudaSlice<f32>,
    // Base logits + shortlist (or full-vocab step logits when shortlist == 0)
    pub base: CudaSlice<f32>,
    pub step: Option<CudaSlice<f32>>,
    tk_val: CudaSlice<f32>,
    tk_id: CudaSlice<u32>,
    pub sub_base: CudaSlice<f32>,
    pub sub_id: CudaSlice<i32>,
    pub sub_logit: CudaSlice<f32>,
    sub_part: CudaSlice<f32>,
    // Markov head scratch
    state: CudaSlice<u16>,
    latent: CudaSlice<u16>,
    z: CudaSlice<u16>,
    rin: CudaSlice<u16>,
    ry: CudaSlice<f32>,
    pg_in: CudaSlice<u16>,
    pg_y: CudaSlice<f32>,
    pub tok: CudaSlice<i32>,
    seeds: CudaSlice<u64>,
    invt: CudaSlice<f32>,
    fpm: CudaSlice<f32>,
    fps: CudaSlice<f32>,
    gpm: CudaSlice<f32>,
    gpi: CudaSlice<i32>,
    pub conf: CudaSlice<f32>,
    pub lse_q: CudaSlice<f32>,
    lse_p: CudaSlice<f32>,
    lpm: CudaSlice<f32>,
    lps: CudaSlice<f32>,
    tgt: CudaSlice<i32>,
    res: CudaSlice<i32>,
    bb_graphs: DwarpBackboneGraphs,
    mk_graphs: DwarpMarkovGraphs,
}

#[derive(Clone, Debug)]
pub struct DwarpDraft {
    pub toks: Vec<u32>,
    pub conf: Vec<f32>,
    pub pivot_p: Vec<f32>,
}

/// One lane's input to batched `DwarpDev::draft_multi` (`c > 1`).
#[derive(Clone, Debug)]
pub struct DwarpDraftReq {
    pub lane: usize,
    pub anchor: u32,
    pub p: usize,
    pub temp: f32,
    pub top_p: f32,
    pub seed: u64,
    pub max_steps: usize,
    pub carry: Vec<u32>,
}

/// Reusable GPU scratch for batched multi-lane `DwarpDev::draft_multi` (`nl <= max_lanes`).
pub struct DwarpBatchWork {
    max_lanes: usize,
    h: CudaSlice<f32>,
    aux_emb: CudaSlice<f32>,
    xb: CudaSlice<u16>,
    xd: CudaSlice<u16>,
    dk: CudaSlice<f32>,
    y: CudaSlice<f32>,
    qf: CudaSlice<f32>,
    bk: CudaSlice<u16>,
    bv: CudaSlice<u16>,
    pm: CudaSlice<f32>,
    pl: CudaSlice<f32>,
    pacc: CudaSlice<f32>,
    att: CudaSlice<u16>,
    ao: CudaSlice<f32>,
    act: CudaSlice<u16>,
    fin: CudaSlice<f32>,
    finb: CudaSlice<u16>,
    fin_draft: CudaSlice<f32>,
    s16: CudaSlice<f32>,
    sd: CudaSlice<f32>,
    pos_blk: CudaSlice<i32>,
    mode: CudaSlice<i32>,
    aux_toks: CudaSlice<i32>,
    kv_ptrs: Vec<CudaSlice<u64>>,
    attn_meta: Vec<CudaSlice<i32>>,
    delta13_ptrs: CudaSlice<u64>,
    frnn_ptrs: CudaSlice<u64>,
    piv_in: CudaSlice<u16>,
    piv_y0: CudaSlice<f32>,
    piv_logits: CudaSlice<f32>,
    piv_probs: CudaSlice<f32>,
    base: CudaSlice<f32>,
    tk_val: CudaSlice<f32>,
    tk_id: CudaSlice<u32>,
    tk_gather: Option<CudaSlice<f32>>,
    sub_base: CudaSlice<f32>,
    sub_id: CudaSlice<i32>,
    sub_logit: CudaSlice<f32>,
    sub_part: CudaSlice<f32>,
    state: CudaSlice<u16>,
    latent: CudaSlice<u16>,
    z: CudaSlice<u16>,
    rin: CudaSlice<u16>,
    ry: CudaSlice<f32>,
    pg_in: CudaSlice<u16>,
    pg_y: CudaSlice<f32>,
    tok: CudaSlice<i32>,
    seeds: CudaSlice<u64>,
    invt: CudaSlice<f32>,
    conf: CudaSlice<f32>,
    lse_q: CudaSlice<f32>,
}

/// Raw GPU dump for `--probe-inkling2-dwarp` parity checking vs PyTorch golden & `DwarpCpu`.
pub struct DwarpProbeDump {
    pub s16: Vec<f32>,
    pub sd: Vec<f32>,
    pub delta_13: Vec<f32>,
    pub f_rnn: Vec<f32>,
    pub fin: Vec<f32>,
    pub pivot_logits: Vec<f32>,
    pub markov_z: Vec<f32>,
    pub markov_state: Vec<f32>,
}

fn d2d(dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, std::ptr::null_mut()) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "dwarp prefix copy: {r:?}");
    Ok(())
}

fn d2d_s(dst: u64, src: u64, bytes: usize, stream: sys::CUstream) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "dwarp batch d2d: {r:?}");
    Ok(())
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn bf(x: f32) -> f32 { bf16_to_f32(f32_to_bf16(x)) }

fn slice_nv4_rows(codes: &[u8], scales: &[u8], k: usize, r0: usize, r1: usize) -> (Vec<u8>, Vec<u8>) {
    (codes[r0 * (k / 2)..r1 * (k / 2)].to_vec(), scales[r0 * (k / 16)..r1 * (k / 16)].to_vec())
}

fn slice_nv4_cols(codes: &[u8], scales: &[u8], n: usize, k: usize, c0: usize, c1: usize) -> (Vec<u8>, Vec<u8>) {
    let k_new = c1 - c0;
    let mut co = Vec::with_capacity(n * (k_new / 2));
    let mut so = Vec::with_capacity(n * (k_new / 16));
    for r in 0..n {
        co.extend_from_slice(&codes[r * (k / 2) + c0 / 2..r * (k / 2) + c1 / 2]);
        so.extend_from_slice(&scales[r * (k / 16) + c0 / 16..r * (k / 16) + c1 / 16]);
    }
    (co, so)
}

impl DwarpDev {
    /// Load DWarp-v1 from `opts.dir`. Supports three layouts seamlessly:
    ///   1. Standalone original BF16 copy: `dwarp_config.json` + `dwarp.safetensors`
    ///   2. Standalone NVFP4 copy: `dwarp_config.json` + `dwarp_nvfp4.safetensors` (self-contained, no BF16 file needed)
    ///   3. Combined directory: `dwarp_config.json` + both `dwarp.safetensors` and `dwarp_nvfp4.safetensors`
    /// Does NOT invoke any RDMA collective during load so head & workers load in parallel cleanly!
    pub fn load(g: &GpuModel, pack: &Inkling2Pack, opts: &DwarpOpts) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let cfg = DwarpConfig::load(&opts.dir)?;
        let bf16_path = opts.dir.join("dwarp.safetensors");
        let nv4_path = opts.dir.join("dwarp_nvfp4.safetensors");
        let has_bf16 = bf16_path.exists();
        let has_nv4 = nv4_path.exists();
        ensure!(
            has_bf16 || has_nv4,
            "inkling2 DWarp: neither dwarp.safetensors nor dwarp_nvfp4.safetensors found in {}",
            opts.dir.display()
        );
        let eff_dtype = match opts.dtype {
            DwarpDtype::Auto => if has_nv4 { DwarpDtype::Nvfp4 } else { DwarpDtype::Fp8 },
            other => other,
        };
        if !has_bf16 {
            ensure!(
                eff_dtype == DwarpDtype::Nvfp4,
                "inkling2 DWarp: {} is a standalone NVFP4 copy (dwarp_nvfp4.safetensors only); use --inkling2-dwarp-dtype auto|nvfp4 or point --draft-dir to the original BF16 directory",
                opts.dir.display()
            );
        }
        let st_nv4 = if has_nv4 && eff_dtype == DwarpDtype::Nvfp4 {
            Some(open_single(&nv4_path)?)
        } else {
            None
        };
        let st_bf16 = if has_bf16 { Some(open_single(&bf16_path)?) } else { None };
        let st = st_bf16.as_ref().or(st_nv4.as_ref()).expect("has_bf16 || has_nv4");
        let (d, nh, inter, ntaps) = (cfg.hidden, cfg.heads, cfg.inter, cfg.target_layer_ids.len());
        ensure!(
            d == g.cfg.hidden && (d == 2304 || d == 4608)
                && (1..=8).contains(&cfg.layers)
                && cfg.head_dim == 128 && cfg.kv_heads == 8
                && inter % 256 == 0
                && (2..=DWARP_BMAX).contains(&cfg.block_size)
                && cfg.markov_rank == 256
                && d % cfg.dynconv_group_size == 0
                && (1..=8).contains(&ntaps),
            "inkling2 DWarp: unsupported dwarp_config {cfg:?}"
        );
        ensure!(
            *cfg.target_layer_ids.last().unwrap() == g.cfg.visits(),
            "DWarp taps {:?}: last must match target final-norm sentinel {}",
            cfg.target_layer_ids, g.cfg.visits()
        );
        ensure!(
            opts.shortlist == 0 || opts.shortlist == 64 || opts.shortlist == 128,
            "--inkling2-dwarp-shortlist {}: expected 0, 64, or 128", opts.shortlist
        );
        let ng = d / cfg.dynconv_group_size;
        let k = g.k;
        let dev = &g.dev;
        let rk = &g.rank;
        let tp_sharded = rk.world >= 2;
        let (nq_loc, nkv_loc, gqa) = if tp_sharded {
            ensure!(nh == g.cfg.heads && cfg.kv_heads == g.cfg.kv_heads,
                    "inkling2 TP DWarp: heads ({nh}/{}) != target ({}/{})", cfg.kv_heads, g.cfg.heads, g.cfg.kv_heads);
            (rk.nq, rk.nkv, rk.gqa)
        } else {
            (nh, cfg.kv_heads, nh / cfg.kv_heads)
        };
        let (q0, q1, kv0, kv1) = (rk.h0 * 128, (rk.h0 + nq_loc) * 128, rk.g0 * 128, (rk.g0 + nkv_loc) * 128);
        ensure!(inter % rk.world == 0, "inkling2 TP DWarp: inter {inter} not divisible by world {}", rk.world);
        let inter_loc = inter / rk.world;
        let (ic0, ic1) = (rk.rank * inter_loc, (rk.rank + 1) * inter_loc);
        ensure!(inter_loc % 32 == 0, "inkling2 TP DWarp: inter_loc {inter_loc} % 32");

        let sl_rows = |v: Vec<f32>, cols: usize, a: usize, b: usize| -> Vec<f32> {
            if !tp_sharded { v } else { super::super::tp::shard::rows(&v, cols, a, b) }
        };
        let sl_cols = |v: Vec<f32>, cols: usize, a: usize, b: usize| -> Vec<f32> {
            if !tp_sharded { v } else { super::super::tp::shard::cols(&v, cols, a, b) }
        };
        let f = |n: &str| -> Result<Vec<f32>> { st.plain_f32(n) };
        let up = |v: &[f32]| -> Result<CudaSlice<f32>> { Ok(dev.htod_sync_copy(v)?) };

        let load_nv4_mat = |key: &str, full_n: usize, full_k: usize, row_sl: Option<(usize, usize)>, col_sl: Option<(usize, usize)>|
                -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
            let nv = st_nv4.as_ref().unwrap();
            let raw_c = nv.raw(&format!("{key}_nvfp4"))?;
            let raw_s = nv.raw(&format!("{key}_nvfp4_scale"))?;
            let gs_pair = nv.plain_f32(&format!("{key}_nvfp4_gs"))?;
            let gs_val = if gs_pair.len() >= 2 && gs_pair[1] > 0.0 { gs_pair[0] / gs_pair[1] } else { 1.0 };
            if let Some((r0, r1)) = row_sl {
                let (c, s) = slice_nv4_rows(&raw_c, &raw_s, full_k, r0, r1);
                Ok((c, s, gs_val, r1 - r0))
            } else if let Some((c0, c1)) = col_sl {
                let (c, s) = slice_nv4_cols(&raw_c, &raw_s, full_n, full_k, c0, c1);
                Ok((c, s, gs_val, full_n))
            } else {
                Ok((raw_c, raw_s, gs_val, full_n))
            }
        };

        type CpuLayer = (
            bool,
            PackedDwarpProj, PackedDwarpProj, PackedDwarpProj, PackedDwarpProj, PackedDwarpProj,
            Vec<f32>, Vec<u16>, usize,
            Vec<f32>, Vec<u16>, usize,
            Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>,
        );

        let (cpu_layers, cpu_rnn, w1_vec, how_vec, hb_vec) = std::thread::scope(|sco| -> Result<(Vec<CpuLayer>, PackedDwarpProj, Vec<u16>, Vec<f32>, Vec<f32>)> {
            let mut l_handles = Vec::with_capacity(cfg.layers);
            for l in 0..cfg.layers {
                let local = cfg.local_layer_ids.contains(&l);
                let st_ref = &st;
                let nv_ref = &st_nv4;
                l_handles.push(sco.spawn(move || -> Result<CpuLayer> {
                    let p = format!("layers.{l}.");
                    let (qkv, kvctx, o, gu, down) = if nv_ref.is_some() && eff_dtype == DwarpDtype::Nvfp4 {
                        let r_q = if tp_sharded { Some((q0, q1)) } else { None };
                        let r_kv = if tp_sharded { Some((kv0, kv1)) } else { None };
                        let c_o = if tp_sharded { Some((q0, q1)) } else { None };
                        let r_ic = if tp_sharded { Some((ic0, ic1)) } else { None };
                        let c_ic = if tp_sharded { Some((ic0, ic1)) } else { None };
                        let (qc, qs, qg, qr) = load_nv4_mat(&format!("{p}q_proj.weight"), nh * 128, d, r_q, None)?;
                        let (kc, ks, kg, kr) = load_nv4_mat(&format!("{p}k_proj.weight"), cfg.kv_heads * 128, d, r_kv, None)?;
                        let (vc, vs, vg, vr) = load_nv4_mat(&format!("{p}v_proj.weight"), cfg.kv_heads * 128, d, r_kv, None)?;
                        let (kcc, kcs, kcg, kcr) = load_nv4_mat(&format!("{p}k_proj_ctx.weight"), cfg.kv_heads * 128, d, r_kv, None)?;
                        let (vcc, vcs, vcg, vcr) = load_nv4_mat(&format!("{p}v_proj_ctx.weight"), cfg.kv_heads * 128, d, r_kv, None)?;
                        let (oc, os, og, or_) = load_nv4_mat(&format!("{p}o_proj.weight"), d, nh * 128, None, c_o)?;
                        let (gc, gs, gg, gr) = load_nv4_mat(&format!("{p}gate_proj.weight"), inter, d, r_ic, None)?;
                        let (uc, us, ug, ur) = load_nv4_mat(&format!("{p}up_proj.weight"), inter, d, r_ic, None)?;
                        let (dc, ds, dg, dr) = load_nv4_mat(&format!("{p}down_proj.weight"), d, inter, None, c_ic)?;
                        (
                            PackedDwarpProj::Nvfp4(ProjWNv4::pack_prequant(&[(&qc, &qs, qg, qr), (&kc, &ks, kg, kr), (&vc, &vs, vg, vr)], d)?),
                            PackedDwarpProj::Nvfp4(ProjWNv4::pack_prequant(&[(&kcc, &kcs, kcg, kcr), (&vcc, &vcs, vcg, vcr)], d)?),
                            PackedDwarpProj::Nvfp4(ProjWNv4::pack_prequant(&[(&oc, &os, og, or_)], nq_loc * 128)?),
                            PackedDwarpProj::Nvfp4(ProjWNv4::pack_prequant(&[(&gc, &gs, gg, gr), (&uc, &us, ug, ur)], d)?),
                            PackedDwarpProj::Nvfp4(ProjWNv4::pack_prequant(&[(&dc, &ds, dg, dr)], inter_loc)?),
                        )
                    } else {
                        let qp = sl_rows(st_ref.plain_f32(&format!("{p}q_proj.weight"))?, d, q0, q1);
                        let kp = sl_rows(st_ref.plain_f32(&format!("{p}k_proj.weight"))?, d, kv0, kv1);
                        let vp = sl_rows(st_ref.plain_f32(&format!("{p}v_proj.weight"))?, d, kv0, kv1);
                        let kpc = sl_rows(st_ref.plain_f32(&format!("{p}k_proj_ctx.weight"))?, d, kv0, kv1);
                        let vpc = sl_rows(st_ref.plain_f32(&format!("{p}v_proj_ctx.weight"))?, d, kv0, kv1);
                        let op = sl_cols(st_ref.plain_f32(&format!("{p}o_proj.weight"))?, nh * 128, q0, q1);
                        let gp = sl_rows(st_ref.plain_f32(&format!("{p}gate_proj.weight"))?, d, ic0, ic1);
                        let upw = sl_rows(st_ref.plain_f32(&format!("{p}up_proj.weight"))?, d, ic0, ic1);
                        let dp_w = sl_cols(st_ref.plain_f32(&format!("{p}down_proj.weight"))?, inter, ic0, ic1);
                        (
                            DwarpProj::pack_f32(&[&qp, &kp, &vp], d, eff_dtype, 3)?,
                            DwarpProj::pack_f32(&[&kpc, &vpc], d, eff_dtype, 3)?,
                            DwarpProj::pack_f32(&[&op], nq_loc * 128, eff_dtype, 3)?,
                            DwarpProj::pack_f32(&[&gp, &upw], d, eff_dtype, 3)?,
                            DwarpProj::pack_f32(&[&dp_w], inter_loc, eff_dtype, 3)?,
                        )
                    };
                    let da_base = st_ref.plain_f32(&format!("{p}dconv_attn.base_w"))?;
                    let da_w = st_ref.plain_f32(&format!("{p}dconv_attn.dyn_proj.weight"))?;
                    let da_npad = (2 * ng).div_ceil(16) * 16;
                    let mut da_u16: Vec<u16> = da_w.iter().map(|&x| f32_to_bf16(x)).collect();
                    da_u16.resize(da_npad * d, 0);
                    let da_packed = super::super::gpu::k1::b32_pack(&da_u16, da_npad, d);

                    let dm_base = st_ref.plain_f32(&format!("{p}dconv_mlp.base_w"))?;
                    let dm_w = st_ref.plain_f32(&format!("{p}dconv_mlp.dyn_proj.weight"))?;
                    let mut dm_u16: Vec<u16> = dm_w.iter().map(|&x| f32_to_bf16(x)).collect();
                    dm_u16.resize(da_npad * d, 0);
                    let dm_packed = super::super::gpu::k1::b32_pack(&dm_u16, da_npad, d);

                    Ok((
                        local, qkv, kvctx, o, gu, down,
                        da_base, da_packed, da_npad,
                        dm_base, dm_packed, da_npad,
                        st_ref.plain_f32(&format!("{p}input_layernorm.weight"))?,
                        st_ref.plain_f32(&format!("{p}post_attention_layernorm.weight"))?,
                        st_ref.plain_f32(&format!("{p}q_norm.weight"))?,
                        st_ref.plain_f32(&format!("{p}k_norm.weight"))?,
                        st_ref.plain_f32(&format!("{p}k_norm_ctx.weight"))?,
                        st_ref.plain_f32(&format!("{p}dflare_norm.weight"))?,
                    ))
                }));
            }
            let st_ref = &st;
            let rnn_dt = if eff_dtype == DwarpDtype::Bf16 { DwarpDtype::Bf16 } else { DwarpDtype::Fp8 };
            let rnn_h = sco.spawn(move || -> Result<(PackedDwarpProj, Vec<u16>, Vec<f32>, Vec<f32>)> {
                let w1raw = st_ref.raw("markov_head.markov_w1.weight")?;
                let w1: Vec<u16> = w1raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let rnn = DwarpProj::pack_f32(&[&st_ref.plain_f32("markov_head.rnn_proj.weight")?], 2 * 256 + 2 * d, rnn_dt, 3)?;
                let how = st_ref.plain_f32("markov_head.hidden_out.weight")?;
                let hb = st_ref.plain_f32("markov_head.hidden_out.bias")?;
                Ok((rnn, w1, how, hb))
            });
            let mut out = Vec::with_capacity(cfg.layers);
            for h in l_handles {
                out.push(h.join().map_err(|_| anyhow::anyhow!("dwarp layer loader panicked"))??);
            }
            let (rnn, w1, how, hb) = rnn_h.join().map_err(|_| anyhow::anyhow!("dwarp rnn loader panicked"))??;
            Ok((out, rnn, w1, how, hb))
        })?;

        let mut layers = Vec::with_capacity(cfg.layers);
        let mut backbone_bytes = 0usize;
        for (local, qkv, kvctx, o, gu, down, da_b, da_p, da_np, dm_b, dm_p, dm_np, in_n, post_n, q_n, k_n, kc_n, dfl) in cpu_layers {
            let (qkv, kvctx, o, gu, down) = (
                DwarpProj::upload(dev, qkv)?,
                DwarpProj::upload(dev, kvctx)?,
                DwarpProj::upload(dev, o)?,
                DwarpProj::upload(dev, gu)?,
                DwarpProj::upload(dev, down)?,
            );
            backbone_bytes += qkv.bytes() + kvctx.bytes() + o.bytes() + gu.bytes() + down.bytes();
            layers.push(DwarpLayerDev {
                local, qkv, kvctx, o, gu, down,
                dconv_attn: DynConv2Dev {
                    base_w: up(&da_b)?,
                    dyn_proj: ProjW { buf: dev.htod_sync_copy(&da_p)?, k: d, n_pad: da_np, offs: vec![0] },
                },
                dconv_mlp: DynConv2Dev {
                    base_w: up(&dm_b)?,
                    dyn_proj: ProjW { buf: dev.htod_sync_copy(&dm_p)?, k: d, n_pad: dm_np, offs: vec![0] },
                },
                in_norm: up(&in_n)?,
                post_norm: up(&post_n)?,
                q_norm: up(&q_n)?,
                k_norm: up(&k_n)?,
                k_norm_ctx: up(&kc_n)?,
                dflare: up(&dfl)?,
            });
        }

        let alpha_host = fuse_alpha(&f("fuse_weight")?, cfg.layers + 1, ntaps);
        let rnn = DwarpProj::upload(dev, cpu_rnn)?;
        let loop_delta = ProjW::new(k, &[&f("markov_head.loop_delta_proj.weight")?], d)?;
        let pg = ProjW::new(k, &[&f("markov_head.pair_gate.weight")?], d + 256)?;
        // pivot_mlp.0 has K = 2*D + 16; pad K to multiple of 32 (2*2304+16 = 4624 -> 4640)
        let piv_k_raw = 2 * d + 16;
        let piv_k_pad = piv_k_raw.div_ceil(32) * 32;
        let pw0_raw = f("markov_head.pivot_mlp.0.weight")?;
        let mut pw0_pad = vec![0.0f32; 512 * piv_k_pad];
        for r in 0..512 {
            pw0_pad[r * piv_k_pad..r * piv_k_pad + piv_k_raw].copy_from_slice(&pw0_raw[r * piv_k_raw..(r + 1) * piv_k_raw]);
        }
        let piv_w0 = ProjW::new(k, &[&pw0_pad], piv_k_pad)?;
        let piv_b0 = up(&f("markov_head.pivot_mlp.0.bias")?)?;
        let piv_w2 = up(&f("markov_head.pivot_mlp.2.weight")?)?;
        let piv_b2 = f("markov_head.pivot_mlp.2.bias")?[0];

        // Fold unembed[voff..voff+n] . [hidden_out.weight^T | bias] on GPU (no RDMA collective!)
        let (_, _, head) = g.shared_for_mtp();
        let n = head.n;
        let voff = g.rank.v0;
        let mut wt = vec![0f32; 256 * d];
        for di in 0..d { for r in 0..256 { wt[r * d + di] = how_vec[di * 256 + r]; } }
        let fp = ProjW::new(k, &[&wt, &hb_vec], d)?;
        let ub = pack.st.raw_range(
            &format!("{}unembed.weight", super::super::pack::P),
            (voff * d * 2) as u64,
            ((voff + n) * d * 2) as u64,
        )?;
        let ux: CudaSlice<u16> = dev.htod_sync_copy(&ub.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>())?;
        drop(ub);
        let ldy = fp.n_pad;
        let yf = dev.alloc_zeros::<f32>(n * ldy)?;
        let mut off = 0;
        while off < n {
            let m = (n - off).min(65536);
            k.proj(&fp, dp(&ux) + (off * d * 2) as u64, 0, 0, 1 << 30, 1 << 30, dp(&yf) + (off * ldy * 4) as u64, ldy, m, 0)?;
            off += m;
        }
        let fold = if eff_dtype == DwarpDtype::Bf16 {
            let mut fold_w16 = dev.alloc_zeros::<u16>(n * 256)?;
            let mut fold_b = dev.alloc_zeros::<f32>(n)?;
            dev.memset_zeros(&mut fold_w16)?;
            dev.memset_zeros(&mut fold_b)?;
            k.launch("ink6_fold_pack", (n as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&yf)).v(ldy as i32).v(dp(&fold_w16)).v(dp(&fold_b)).v(n as i32))?;
            FoldHead::Bf16 { w16: fold_w16, b: fold_b }
        } else {
            let mut fold_w8 = dev.alloc_zeros::<u8>(n * 256)?;
            let mut fold_s = dev.alloc_zeros::<f32>(n)?;
            let mut fold_b = dev.alloc_zeros::<f32>(n)?;
            dev.memset_zeros(&mut fold_w8)?;
            dev.memset_zeros(&mut fold_s)?;
            dev.memset_zeros(&mut fold_b)?;
            k.launch("ink6_fold_pack_fp8", (n as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&yf)).v(ldy as i32).v(dp(&fold_w8)).v(dp(&fold_s)).v(dp(&fold_b)).v(n as i32))?;
            FoldHead::Fp8 { w8: fold_w8, s: fold_s, b: fold_b }
        };
        k.sync()?;
        drop(yf);
        drop(ux);

        let m = DwarpDev {
            layers,
            alpha: up(&alpha_host)?,
            alpha_host,
            norm: up(&f("norm.weight")?)?,
            mask_embed: up(&f("mask_embed")?)?,
            slot_pos_embed: up(&f("slot_pos_embed")?)?,
            edit_embed: up(&f("edit_embed")?)?,
            edit_gate: up(&f("edit_gate")?)?,
            commit_embed: up(&f("commit_embed")?)?,
            samp_w0: f("samp_feat.0.weight")?,
            samp_b0: f("samp_feat.0.bias")?,
            samp_w2: f("samp_feat.2.weight")?,
            samp_b2: f("samp_feat.2.bias")?,
            samp_to_hidden: f("samp_to_hidden.weight")?,
            mk_dflare: up(&f("markov_head.dflare_norm.weight")?)?,
            loop_delta,
            piv_w0, piv_b0, piv_w2, piv_b2,
            w1: dev.htod_sync_copy(&w1_vec)?,
            rnn,
            rnn_b: up(&f("markov_head.rnn_proj.bias")?)?,
            pg,
            pg_b: up(&f("markov_head.pair_gate.bias")?)?,
            fold,
            hidden: d,
            heads: nq_loc,
            nkv: nkv_loc,
            gqa,
            inter: inter_loc,
            ntaps,
            block: cfg.block_size,
            ng,
            tp_sharded,
            n,
            voff,
            cap: cfg.logit_softcap,
            target_eps: g.cfg.eps,
            kv_fp8: g.kv_fp8,
            opts: opts.clone(),
            eff_dtype,
            cfg,
        };
        st.evict_page_cache();
        if let Some(nv) = st_nv4 { nv.evict_page_cache(); }
        pack.st.evict_page_cache();
        crate::dsv41::tp::mem::trim(dev);
        eprintln!(
            "INK2_DWARP loaded {:?} drafter ({} layers, B={}, {} taps, {}Q/{}KV inter={}, backbone={:.1} MB, shortlist={}, edit={}, kv={}, fold=[{}..{}]x256{}) in {:.1}s",
            m.eff_dtype, m.layers.len(), m.block, m.ntaps, m.heads, m.nkv, m.inter,
            backbone_bytes as f64 / 1e6,
            if m.opts.shortlist == 0 { "full".to_string() } else { format!("top-{}", m.opts.shortlist) },
            if m.opts.edit { "on" } else { "off" },
            if m.kv_fp8 { "fp8" } else { "bf16" },
            voff, voff + n,
            if tp_sharded { format!(", TP-sharded 1/{}", rk.world) } else { String::new() },
            t0.elapsed().as_secs_f64()
        );
        Ok(m)
    }

    pub fn tap_row_bytes(&self) -> usize { self.ntaps * self.hidden * 2 }
    pub fn tap_visits(&self) -> Vec<usize> { self.cfg.target_layer_ids.clone() }

    /// Host-side exact sampler conditioning MLP (4 -> 64 -> 16 -> D, < 4 us).
    pub fn encode_sampler_host(&self, temp: f32, top_p: f32) -> (Vec<f32>, Vec<f32>) {
        let is_greedy = if temp <= 1e-4 { 1.0f32 } else { 0.0f32 };
        let feats = [bf(temp.clamp(0.0, 2.0)), bf(top_p.clamp(0.0, 1.0)), bf(is_greedy), bf(temp * top_p)];
        let mut h1 = vec![0.0f32; 64];
        for o in 0..64 {
            let mut s = 0.0f32;
            for i in 0..4 { s += feats[i] * self.samp_w0[o * 4 + i]; }
            let v = bf(s + self.samp_b0[o]);
            h1[o] = bf(v / (1.0 + (-v).exp()));
        }
        let mut s16 = vec![0.0f32; 16];
        for o in 0..16 {
            let mut s = 0.0f32;
            for i in 0..64 { s += h1[i] * self.samp_w2[o * 64 + i]; }
            s16[o] = bf(s + self.samp_b2[o]);
        }
        let mut sd = vec![0.0f32; self.hidden];
        for o in 0..self.hidden {
            let mut s = 0.0f32;
            for i in 0..16 { s += s16[i] * self.samp_to_hidden[o * 16 + i]; }
            sd[o] = bf(s);
        }
        (s16, sd)
    }

    pub fn new_lane(&self, dev: &Arc<CudaDevice>, max_ctx: usize) -> Result<DwarpLane> {
        let full = max_ctx.max(16).next_power_of_two().min(FULL_CAP);
        let fp8 = self.kv_fp8;
        let kvw = self.nkv * 128;
        let (mut kc, mut vc, mut cap) = (Vec::new(), Vec::new(), Vec::new());
        let mut ks = if fp8 { Some(Vec::with_capacity(self.layers.len())) } else { None };
        let mut vs = if fp8 { Some(Vec::with_capacity(self.layers.len())) } else { None };
        for l in &self.layers {
            let c = if l.local { LOCAL_CAP.min(full.max(LOCAL_CAP)) } else { full.max(LOCAL_CAP) };
            let u16_len = if fp8 { (c * kvw) / 2 } else { c * kvw };
            let mut a = dev.alloc_zeros::<u16>(u16_len)?;
            let mut b = dev.alloc_zeros::<u16>(u16_len)?;
            dev.memset_zeros(&mut a)?;
            dev.memset_zeros(&mut b)?;
            kc.push(a); vc.push(b); cap.push(c);
            if let (Some(ksv), Some(vsv)) = (ks.as_mut(), vs.as_mut()) {
                let mut ka = dev.alloc_zeros::<f32>(c * self.nkv)?;
                let mut va = dev.alloc_zeros::<f32>(c * self.nkv)?;
                dev.memset_zeros(&mut ka)?;
                dev.memset_zeros(&mut va)?;
                ksv.push(ka); vsv.push(va);
            }
        }
        let mut frnn = dev.alloc_zeros::<u16>(self.hidden)?;
        let mut delta13b = dev.alloc_zeros::<u16>(self.hidden)?;
        dev.memset_zeros(&mut frnn)?;
        dev.memset_zeros(&mut delta13b)?;
        Ok(DwarpLane { kv_fp8: fp8, kc, vc, ks, vs, cap, frnn, delta13b, carry_toks: Vec::new(), dyn_k: 8, ema_c: 4.0 })
    }

    pub fn new_snap(&self, dev: &Arc<CudaDevice>, lane: &DwarpLane) -> Result<DwarpSnap> {
        let mut kv = Vec::new();
        let mut ks_vs = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            let save_ring = ly.local || lane.cap[l] <= FULL_CAP;
            kv.push(if save_ring { Some((dev.alloc_zeros::<u16>(lane.kc[l].len())?, dev.alloc_zeros::<u16>(lane.vc[l].len())?)) } else { None });
            ks_vs.push(if save_ring && lane.kv_fp8 {
                let n = lane.ks.as_ref().unwrap()[l].len();
                Some((dev.alloc_zeros::<f32>(n)?, dev.alloc_zeros::<f32>(n)?))
            } else { None });
        }
        Ok(DwarpSnap {
            kv, ks_vs,
            frnn: dev.alloc_zeros::<u16>(self.hidden)?,
            delta13b: dev.alloc_zeros::<u16>(self.hidden)?,
        })
    }

    pub fn snap_copy(&self, lane: &DwarpLane, s: &DwarpSnap, to_snap: bool) -> Result<()> {
        let one = |a: u64, b: u64, bytes: usize| if to_snap { d2d(b, a, bytes) } else { d2d(a, b, bytes) };
        for (l, x) in s.kv.iter().enumerate() {
            if let Some((k, v)) = x {
                one(dp(&lane.kc[l]), dp(k), lane.kc[l].len() * 2)?;
                one(dp(&lane.vc[l]), dp(v), lane.vc[l].len() * 2)?;
            }
            if let (Some((sk, sv)), Some(ks), Some(vs)) = (&s.ks_vs[l], &lane.ks, &lane.vs) {
                one(dp(&ks[l]), dp(sk), ks[l].len() * 4)?;
                one(dp(&vs[l]), dp(sv), vs[l].len() * 4)?;
            }
        }
        one(dp(&lane.frnn), dp(&s.frnn), self.hidden * 2)?;
        one(dp(&lane.delta13b), dp(&s.delta13b), self.hidden * 2)
    }

    pub fn new_work(&self, dev: &Arc<CudaDevice>) -> Result<DwarpWork> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { let mut x = dev.alloc_zeros::<f32>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let h = |n: usize| -> Result<CudaSlice<u16>> { let mut x = dev.alloc_zeros::<u16>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let i = |n: usize| -> Result<CudaSlice<i32>> { Ok(dev.htod_sync_copy(&vec![0i32; n])?) };
        let u = |n: usize| -> Result<CudaSlice<u32>> { Ok(dev.htod_sync_copy(&vec![0u32; n])?) };
        let (d, nh, nkv, inter, nl, n, b) = (self.hidden, self.heads, self.nkv, self.inter, self.layers.len(), self.n, self.block);
        let kvw = nkv * 128;
        let y_cols = (2 * inter).max((nh + 2 * nkv) * 128);
        let dk_pad = (2 * self.ng).div_ceil(16) * 16;
        let piv_k_pad = (2 * d + 16).div_ceil(32) * 32;
        let gmax = b - 1;
        let step = if self.opts.shortlist == 0 { Some(f(gmax * n)?) } else { None };
        Ok(DwarpWork {
            mixb: h(nl * CHUNK * d)?,
            ycx: f(nl * CHUNK * 2 * kvw)?,
            frnn_base: h(d)?,
            ld_out: f(d)?,
            h: f(b * d)?,
            aux_emb: f(b * d)?,
            xb: h(b * d)?,
            xd: h(b * d)?,
            dk: f(b * dk_pad)?,
            y: f(b * y_cols)?,
            qf: f(b * nh * 128)?,
            bk: h(b * kvw)?,
            bv: h(b * kvw)?,
            pm: f(SMAX * b * nh)?,
            pl: f(SMAX * b * nh)?,
            pacc: f(SMAX * b * nh * 128)?,
            att: h(b * nh * 128)?,
            ao: f(b * d)?,
            act: h(b * inter)?,
            fin: f(b * d)?,
            finb: h(b * d)?,
            s16: f(16)?,
            sd: f(d)?,
            last_samp_key: None,
            depths: i(b)?,
            parent_idx: i(b)?,
            pos_blk: i(b)?,
            mode: i(b)?,
            aux_toks: i(b)?,
            blk_mask: h(b)?,
            attn_meta: i(20)?,
            linear_init_done: false,
            piv_in: h(gmax * piv_k_pad)?,
            piv_y0: f(gmax * 512)?,
            piv_logits: f(gmax)?,
            piv_probs: f(gmax)?,
            base: f(gmax * n)?,
            step,
            tk_val: f(gmax * 128)?,
            tk_id: u(gmax * 128)?,
            sub_base: f(gmax * 128)?,
            sub_id: i(gmax * 128)?,
            sub_logit: f(gmax * 128)?,
            sub_part: f(128)?,
            state: h(256)?,
            latent: h(256)?,
            z: h(256)?,
            rin: h(2 * 256 + 2 * d)?,
            ry: f(16 * self.rnn.n_pad())?,
            pg_in: h(d + 256)?,
            pg_y: f(256)?,
            tok: i(b)?,
            seeds: dev.htod_sync_copy(&vec![0u64; 16])?,
            invt: f(16)?,
            fpm: f(FOLD_G)?,
            fps: f(FOLD_G)?,
            gpm: f(16 * SMP_G)?,
            gpi: i(16 * SMP_G)?,
            conf: f(b)?,
            lse_q: f(b)?,
            lse_p: f(16)?,
            lpm: f(16 * LSE_G)?,
            lps: f(16 * LSE_G)?,
            tgt: i(16)?,
            res: i(4)?,
            bb_graphs: DwarpBackboneGraphs::new(),
            mk_graphs: DwarpMarkovGraphs::new(),
        })
    }

    /// Commit `rows` positions `p0..p0+rows` of `lane` into the 4-layer DWarp KV cache,
    /// AND update `lane.delta13b` and `lane.frnn` (`f_rnn_base + loop_delta_proj(delta_13)`).
    pub fn commit_ctx(&self, k: &Ink2Kernels, w: &mut DwarpWork, lane: &DwarpLane, taps: u64, rows: usize, p0: usize) -> Result<()> {
        ensure!(rows >= 1 && rows <= CHUNK, "dwarp commit of {rows} rows");
        let eps = self.cfg.eps;
        let (d, nl, ntaps, nkv) = (self.hidden, self.layers.len(), self.ntaps, self.nkv);
        let ldy_ctx = 2 * nkv * 128;
        let ldo = (CHUNK * d) as i64;
        let last_tap = taps + ((rows - 1) * self.tap_row_bytes()) as u64;

        let mut ma = MixArgs8::default();
        for l in 0..nl { ma.w[l] = dp(&self.layers[l].dflare); ma.al[l] = l as i32; }
        k.launch("ink6_mix_norm_g", (rows as u32, nl as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(taps).v(dp(&self.alpha)).v(ma).v(dp(&w.mixb)).v(0u64).v(ldo).v(d as i32).v(ntaps as i32).v(eps))?;
        let mut ca = CtxArgs8::default();
        for l in 0..nl {
            let ly = &self.layers[l];
            let y = dp(&w.ycx) + (l * CHUNK * ldy_ctx * 4) as u64;
            let x = dp(&w.mixb) + (l * CHUNK * d * 2) as u64;
            ly.kvctx.launch(k, x, y, ldy_ctx, rows)?;
            ca.y[l] = y; ca.kn[l] = dp(&ly.k_norm_ctx); ca.kc[l] = dp(&lane.kc[l]); ca.vc[l] = dp(&lane.vc[l]);
            ca.cap_mask[l] = (lane.cap[l] - 1) as u32;
            if let (Some(ks), Some(vs)) = (&lane.ks, &lane.vs) {
                ca.ks[l] = dp(&ks[l]); ca.vs[l] = dp(&vs[l]);
            }
        }
        k.launch("ink6_ctx_kv_tp", (rows as u32, nl as u32, 1), ((nkv * 32) as u32, 1, 1), 0,
                 KArgs::new().v(ca).v(ldy_ctx as i32).v(nkv as i32).v(p0 as i32).v(eps).v(self.cfg.rope_theta as f32))?;
        // f_rnn_base = mix_taps(last_tap, nl, mk_dflare)
        let mut mf = MixArgs8::default();
        mf.w[0] = dp(&self.mk_dflare); mf.al[0] = nl as i32;
        k.launch("ink6_mix_norm_g", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(last_tap).v(dp(&self.alpha)).v(mf).v(dp(&w.frnn_base)).v(0u64).v(0i64).v(d as i32).v(ntaps as i32).v(eps))?;
        // delta_13 = rmsnorm_no_w(tap[3] - tap[1])
        k.launch("ink7_delta13", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(last_tap).v(d as i32).v(ntaps as i32).v(eps).v(dp(&lane.delta13b)).v(0u64))?;
        // f_rnn = f_rnn_base + loop_delta_proj(delta_13)
        k.proj(&self.loop_delta, dp(&lane.delta13b), 0, 0, 1 << 30, 1 << 30, dp(&w.ld_out), d, 1, 0)?;
        k.launch("ink7_add_bf16_vec", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.frnn_base)).v(dp(&w.ld_out)).v(dp(&lane.frnn)).v(d as i32))
    }

    fn upload_sampler_if_changed(&self, k: &Ink2Kernels, w: &mut DwarpWork, temp: f32, top_p: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let key = (temp.to_bits(), top_p.to_bits());
        if w.last_samp_key == Some(key) {
            return Ok((Vec::new(), Vec::new()));
        }
        let (s16, sd) = self.encode_sampler_host(temp, top_p);
        k.htod_async(dp(&w.s16), &s16)?;
        k.htod_async(dp(&w.sd), &sd)?;
        w.last_samp_key = Some(key);
        Ok((s16, sd))
    }

    /// Run the 4-layer DWarp backbone on `w.h [m, D]` -> `w.fin [m, D]` & `w.finb [m, D]`, plus Pivot MLP -> `w.piv_logits / piv_probs`.
    fn run_backbone(&self, g: &GpuModel, w: &mut DwarpWork, lane: &DwarpLane, m: usize, p: usize, blk_mask_ptr: u64) -> Result<()> {
        let k = g.k;
        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter);
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let dk_pad = (2 * self.ng).div_ceil(16) * 16;

        for (l, ly) in self.layers.iter().enumerate() {
            let delta = if l == 0 { 0u64 } else { dp(&w.ao) };
            k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            // DynConv2 before attention
            k.proj(&ly.dconv_attn.dyn_proj, dp(&w.xb), 0, 0, 1 << 30, 1 << 30, dp(&w.dk), dk_pad, m, 0)?;
            k.launch("ink7_dconv2_apply", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&w.dk)).v(dk_pad as i32).v(dp(&ly.dconv_attn.base_w))
                         .v(dp(&w.parent_idx)).v(dp(&w.xd)).v(m as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            // QKV projection
            ly.qkv.launch(k, dp(&w.xd), dp(&w.y), ly.qkv.n_pad(), m)?;
            let lo = if ly.local {
                p.saturating_sub(self.cfg.sliding_window)
            } else {
                p.saturating_sub(lane.cap[l].saturating_sub(m))
            };
            let ntot = p - lo + m;
            let per = (ntot.div_ceil(SMAX).max(256)).div_ceil(32) * 32;
            let s = ntot.div_ceil(per);
            let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(b)) => (dp(&a[l]), dp(&b[l])), _ => (0, 0) };
            k.launch("ink7_qk_rope_16", (m as u32, 1, 1), ((nkv * 32) as u32, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.qkv.n_pad() as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&w.qf)).v(dp(&w.bk)).v(dp(&w.bv))
                         .v(dp(&w.pos_blk)).v(eps).v(theta))?;
            let gx = (nkv * (gqa / 3)) as u32;
            let gz = m.div_ceil(8) as u32;
            k.launch("ink7_dattn_16", (gx, s as u32, gz), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.qf)).v(dp(&lane.kc[l])).v(dp(&lane.vc[l])).v((lane.cap[l] - 1) as u32)
                         .v(dp(&w.bk)).v(dp(&w.bv)).v(m as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(lo as i32).v(p as i32).v(per as i32).v(blk_mask_ptr)
                         .v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(ks_p).v(vs_p))?;
            k.launch("ink7_dattn_comb_16", (nh as u32, m as u32, 1), (128, 1, 1), 0,
                     KArgs::new().v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(m as i32).v(nh as i32).v(s as i32).v(dp(&w.att)))?;
            ly.o.launch(k, dp(&w.att), dp(&w.ao), d, m)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), m * d)?; }

            // Post-attention norm + DynConv2 before MLP
            k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&ly.post_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj(&ly.dconv_mlp.dyn_proj, dp(&w.xb), 0, 0, 1 << 30, 1 << 30, dp(&w.dk), dk_pad, m, 0)?;
            k.launch("ink7_dconv2_apply", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&w.dk)).v(dk_pad as i32).v(dp(&ly.dconv_mlp.base_w))
                         .v(dp(&w.parent_idx)).v(dp(&w.xd)).v(m as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            ly.gu.launch(k, dp(&w.xd), dp(&w.y), ly.gu.n_pad(), m)?;
            k.launch("ink6_silu_mul", (inter.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.gu.n_pad() as i32).v(inter as i32).v(dp(&w.act)))?;
            ly.down.launch(k, dp(&w.act), dp(&w.ao), d, m)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), m * d)?; }
        }
        // Final norm -> w.finb (bf16) + w.fin (fp32)
        k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&self.norm)).v(dp(&w.finb)).v(dp(&w.fin)).v(d as i32).v(eps))?;

        // Pivot MLP over slots 1..m-1
        let k_draft = m - 1;
        let piv_k_pad = self.piv_w0.k;
        k.launch("ink7_pivot_cat", (piv_k_pad.div_ceil(256) as u32, k_draft as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.finb)).v(dp(&lane.delta13b)).v(dp(&w.s16)).v(dp(&w.piv_in))
                     .v(k_draft as i32).v(d as i32).v(piv_k_pad as i32))?;
        k.proj(&self.piv_w0, dp(&w.piv_in), 0, 0, 1 << 30, 1 << 30, dp(&w.piv_y0), 512, k_draft, 0)?;
        k.launch("ink7_pivot_out", (k_draft as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.piv_y0)).v(512i32).v(dp(&self.piv_b0)).v(dp(&self.piv_w2))
                     .v(self.piv_b2).v(dp(&w.piv_logits)).v(dp(&w.piv_probs)).v(k_draft as i32))
    }

    /// CUDA-graphable Embed + 4-layer DWarp backbone + FinalNorm + PivotMLP body (TP=1..8).
    /// Reads dynamic `(lo, per, P)` from `w.attn_meta` so one captured graph serves all context lengths!
    fn emit_backbone_graph_body(
        &self,
        g: &GpuModel,
        w: &DwarpWork,
        lane: &DwarpLane,
        m: usize,
        long_ctx: bool,
    ) -> Result<()> {
        let k = g.k;
        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter);
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let dk_pad = (2 * self.ng).div_ceil(16) * 16;
        let (emb, embn, _) = g.shared_for_mtp();

        // 1. Anchor embedding into h[0] + always-valid aux_toks embedding into aux_emb + unified block_init
        k.launch("ink_embed_norm", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.tok)).v(emb).v(embn).v(dp(&w.h)).v(d as i32).v(self.target_eps))?;
        k.launch("ink_embed_norm", (m as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.aux_toks)).v(emb).v(embn).v(dp(&w.aux_emb)).v(d as i32).v(self.target_eps))?;
        k.launch("ink7_block_init", ((m - 1) as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&self.mask_embed)).v(dp(&self.slot_pos_embed)).v(dp(&w.sd))
                     .v(dp(&self.edit_embed)).v(dp(&self.edit_gate)).v(dp(&self.commit_embed))
                     .v(dp(&w.aux_emb)).v(dp(&w.depths)).v(dp(&w.mode)).v(dp(&w.h)).v(d as i32))?;

        // 2. 4-layer hybrid backbone (DynConv2 + B=16 split-K attn + SwiGLU + TP RDMA all-reduce)
        let gx = (nkv * (gqa / 3)) as u32;
        let gz = m.div_ceil(8) as u32;
        for (l, ly) in self.layers.iter().enumerate() {
            let delta = if l == 0 { 0u64 } else { dp(&w.ao) };
            k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj(&ly.dconv_attn.dyn_proj, dp(&w.xb), 0, 0, 1 << 30, 1 << 30, dp(&w.dk), dk_pad, m, 0)?;
            k.launch("ink7_dconv2_apply", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&w.dk)).v(dk_pad as i32).v(dp(&ly.dconv_attn.base_w))
                         .v(dp(&w.parent_idx)).v(dp(&w.xd)).v(m as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            ly.qkv.launch(k, dp(&w.xd), dp(&w.y), ly.qkv.n_pad(), m)?;
            let fixed_s = if ly.local || !long_ctx { 8usize } else { SMAX };
            let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(b)) => (dp(&a[l]), dp(&b[l])), _ => (0, 0) };
            k.launch("ink7_qk_rope_16", (m as u32, 1, 1), ((nkv * 32) as u32, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.qkv.n_pad() as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&w.qf)).v(dp(&w.bk)).v(dp(&w.bv))
                         .v(dp(&w.pos_blk)).v(eps).v(theta))?;
            k.launch("ink7_dattn_16_g", (gx, fixed_s as u32, gz), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.qf)).v(dp(&lane.kc[l])).v(dp(&lane.vc[l])).v((lane.cap[l] - 1) as u32)
                         .v(dp(&w.bk)).v(dp(&w.bv)).v(m as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(dp(&w.attn_meta)).v(l as i32).v(0u64)
                         .v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(ks_p).v(vs_p))?;
            k.launch("ink7_dattn_comb_16", (nh as u32, m as u32, 1), (128, 1, 1), 0,
                     KArgs::new().v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(m as i32).v(nh as i32).v(fixed_s as i32).v(dp(&w.att)))?;
            ly.o.launch(k, dp(&w.att), dp(&w.ao), d, m)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), m * d)?; }

            k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&ly.post_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj(&ly.dconv_mlp.dyn_proj, dp(&w.xb), 0, 0, 1 << 30, 1 << 30, dp(&w.dk), dk_pad, m, 0)?;
            k.launch("ink7_dconv2_apply", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&w.dk)).v(dk_pad as i32).v(dp(&ly.dconv_mlp.base_w))
                         .v(dp(&w.parent_idx)).v(dp(&w.xd)).v(m as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            ly.gu.launch(k, dp(&w.xd), dp(&w.y), ly.gu.n_pad(), m)?;
            k.launch("ink6_silu_mul", (inter.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.gu.n_pad() as i32).v(inter as i32).v(dp(&w.act)))?;
            ly.down.launch(k, dp(&w.act), dp(&w.ao), d, m)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), m * d)?; }
        }
        // 3. Final norm + Pivot MLP
        k.launch(add_norm_fn, (m as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&self.norm)).v(dp(&w.finb)).v(dp(&w.fin)).v(d as i32).v(eps))?;
        let k_draft = m - 1;
        let piv_k_pad = self.piv_w0.k;
        k.launch("ink7_pivot_cat", (piv_k_pad.div_ceil(256) as u32, k_draft as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.finb)).v(dp(&lane.delta13b)).v(dp(&w.s16)).v(dp(&w.piv_in))
                     .v(k_draft as i32).v(d as i32).v(piv_k_pad as i32))?;
        k.proj(&self.piv_w0, dp(&w.piv_in), 0, 0, 1 << 30, 1 << 30, dp(&w.piv_y0), 512, k_draft, 0)?;
        k.launch("ink7_pivot_out", (k_draft as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.piv_y0)).v(512i32).v(dp(&self.piv_b0)).v(dp(&self.piv_w2))
                     .v(self.piv_b2).v(dp(&w.piv_logits)).v(dp(&w.piv_probs)).v(k_draft as i32))
    }

    fn fold_ptrs(&self) -> (u64, u64, u64, u64) {
        match &self.fold {
            FoldHead::Fp8 { w8, s, b } => (dp(w8), dp(s), 0u64, dp(b)),
            FoldHead::Bf16 { w16, b } => (0u64, 0u64, dp(w16), dp(b)),
        }
    }

    /// Run one DWarp-v1 draft round for `lane` (anchor token at position `p`, optional Carry-Over Edit `carry`).
    /// Works identically across TP=1 and TP=2..8!
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        g: &GpuModel,
        w: &mut DwarpWork,
        lane: &DwarpLane,
        anchor: u32,
        p: usize,
        temp: f32,
        top_p: f32,
        seed: u64,
        max_steps: usize,
        carry: &[u32],
    ) -> Result<DwarpDraft> {
        let m = self.block; // always full trained block size B=16
        let k_draft = m - 1;
        let max_steps = max_steps.clamp(1, k_draft);
        let k = g.k;
        let dev = &g.dev;
        let (d, n, voff) = (self.hidden, self.n, self.voff);
        let it = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        let itc = if temp > 0.0 { it } else { 1.0 };

        self.upload_sampler_if_changed(k, w, temp, top_p)?;

        let mut tk = vec![0i32; m];
        tk[0] = anchor as i32;
        k.htod_async(dp(&w.tok), &tk)?;

        if !w.linear_init_done {
            let depths: Vec<i32> = (0..m as i32).collect();
            let parent_idx: Vec<i32> = (0..m as i32).map(|r| r - 1).collect();
            k.htod_async(dp(&w.depths), &depths)?;
            k.htod_async(dp(&w.parent_idx), &parent_idx)?;
            w.linear_init_done = true;
        }
        let mut pos_blk = [0i32; DWARP_BMAX];
        let mut mode = [0i32; DWARP_BMAX];
        let mut aux_toks = [0i32; DWARP_BMAX];
        let use_carry = self.opts.edit && !carry.is_empty();
        for r in 0..m {
            pos_blk[r] = (p + r) as i32;
        }
        let mut any_aux = false;
        if use_carry {
            let nc = carry.len().min(k_draft);
            for j in 0..nc {
                mode[j + 1] = 1;
                aux_toks[j + 1] = carry[j] as i32;
                any_aux = true;
            }
        }
        k.htod_async(dp(&w.pos_blk), &pos_blk[..m])?;
        k.htod_async(dp(&w.mode), &mode[..m])?;
        let mut seeds = [0u64; 16];
        for j in 0..16 { seeds[j] = mix64(seed ^ mix64((p + j) as u64 ^ 0xd5a7_0000)); }
        k.htod_async(dp(&w.seeds), &seeds)?;
        let mut invt_arr = [it; 16];
        invt_arr[1] = itc;
        k.htod_async(dp(&w.invt), &invt_arr)?;

        let (emb, embn, head) = g.shared_for_mtp();
        let bb_graph_ok = super::gpu::mtp_graph_on()
            && self.layers.len() <= 8
            && g.tp.as_ref().map_or(true, |tp| tp.x.can_graph_rows(m, d));
        if bb_graph_ok {
            k.htod_async(dp(&w.aux_toks), &aux_toks[..m])?;
            let mut long_ctx = false;
            let mut meta = [0i32; 20];
            meta[16] = p as i32;
            for (l, ly) in self.layers.iter().enumerate() {
                let lo = if ly.local {
                    p.saturating_sub(self.cfg.sliding_window)
                } else {
                    p.saturating_sub(lane.cap[l].saturating_sub(m))
                };
                let ntot = p - lo + m;
                if !ly.local && ntot > 2048 { long_ctx = true; }
                meta[l * 2] = lo as i32;
            }
            for (l, ly) in self.layers.iter().enumerate() {
                let lo = meta[l * 2] as usize;
                let ntot = p - lo + m;
                let fixed_s = if ly.local || !long_ctx { 8usize } else { SMAX };
                let per = (ntot.div_ceil(fixed_s).max(32)).div_ceil(32) * 32;
                meta[l * 2 + 1] = per as i32;
            }
            k.htod_async(dp(&w.attn_meta), &meta)?;
            let gi = if long_ctx { 1 } else { 0 };
            let kc0_p = dp(&lane.kc[0]);
            let need_cap = w.bb_graphs.exec[gi].0 != kc0_p || w.bb_graphs.exec[gi].1.is_none();
            if need_cap {
                if let Some((old_g, old_x)) = w.bb_graphs.exec[gi].1.take() {
                    unsafe { sys::cuGraphExecDestroy(old_x); sys::cuGraphDestroy(old_g); }
                }
                let mut cap_s: sys::CUstream = std::ptr::null_mut();
                let cr = unsafe { sys::cuStreamCreate(&mut cap_s, 0) };
                ensure!(cr == sys::CUresult::CUDA_SUCCESS, "dwarp bb cap stream: {cr:?}");
                let old_s = k.stream.replace(cap_s);
                let br = unsafe { sys::cuStreamBeginCapture_v2(cap_s, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
                ensure!(br == sys::CUresult::CUDA_SUCCESS, "dwarp bb begin capture: {br:?}");
                let emit_res = self.emit_backbone_graph_body(g, w, lane, m, long_ctx);
                let mut cg: sys::CUgraph = std::ptr::null_mut();
                let er = unsafe { sys::cuStreamEndCapture(cap_s, &mut cg) };
                k.stream.set(old_s);
                unsafe { sys::cuStreamDestroy_v2(cap_s); }
                emit_res?;
                ensure!(er == sys::CUresult::CUDA_SUCCESS, "dwarp bb end capture: {er:?}");
                let mut cx: sys::CUgraphExec = std::ptr::null_mut();
                let ir = unsafe { sys::cuGraphInstantiateWithFlags(&mut cx, cg, 0) };
                ensure!(ir == sys::CUresult::CUDA_SUCCESS, "dwarp bb graph instantiate: {ir:?}");
                w.bb_graphs.exec[gi] = (kc0_p, Some((cg, cx)));
            }
            let exec = w.bb_graphs.exec[gi].1.unwrap().1;
            let lr = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
            ensure!(lr == sys::CUresult::CUDA_SUCCESS, "dwarp bb graph launch: {lr:?}");
        } else {
            // Eager fallback: Anchor embedding into h[0] + optional Carry-Over Edit aux + 4-layer backbone + Pivot MLP
            k.launch("ink_embed_norm", (1, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.tok)).v(emb).v(embn).v(dp(&w.h)).v(d as i32).v(self.target_eps))?;
            let aux_ptr = if any_aux {
                k.htod_async(dp(&w.aux_toks), &aux_toks[..m])?;
                k.launch("ink_embed_norm", (m as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.aux_toks)).v(emb).v(embn).v(dp(&w.aux_emb)).v(d as i32).v(self.target_eps))?;
                dp(&w.aux_emb)
            } else {
                0u64
            };
            k.launch("ink7_block_init", ((m - 1) as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&self.mask_embed)).v(dp(&self.slot_pos_embed)).v(dp(&w.sd))
                         .v(dp(&self.edit_embed)).v(dp(&self.edit_gate)).v(dp(&self.commit_embed))
                         .v(aux_ptr).v(dp(&w.depths)).v(dp(&w.mode)).v(dp(&w.h)).v(d as i32))?;
            self.run_backbone(g, w, lane, m, p, 0u64)?;
        }

        // Base logits for draft slots 1..=max_steps (raw un-softcapped)
        let base_fin = dp(&w.fin) + (d * 4) as u64;
        if self.eff_dtype == DwarpDtype::Bf16 {
            if let HeadWeight::Bf16(hw) = &head.w {
                k.launch("ink6_head32", (head.grid(), 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(hw)).v(base_fin).v(dp(&w.base)).v(max_steps as i32)
                             .v(d as i32).v(n as i32).v(n as i32))?;
            } else {
                head::forward_fp8_draft(dev, head, base_fin, dp(&w.base), n, max_steps)?;
            }
        } else {
            head::forward_fp8_draft(dev, head, base_fin, dp(&w.base), n, max_steps)?;
        }

        // L1 Top-S shortlist extraction (when shortlist > 0)
        let sl = self.opts.shortlist;
        if sl > 0 {
            k.launch("ink2_vp_topk128", (max_steps as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.base)).v(n as i32).v(n as i32).v(voff as i32)
                         .v(0u64).v(dp(&w.tk_val)).v(dp(&w.tk_id)).v(0u64).v(max_steps as i32))?;
            if let Some(tp) = &g.tp {
                let (rank, world) = (g.rank.rank, g.rank.world);
                let gbuf = dp(&tp.tk_gather);
                k.launch("ink7_pack_top_sub", (max_steps as u32, 1, 1), (128, 1, 1), 0,
                         KArgs::new().v(dp(&w.tk_val)).v(dp(&w.tk_id)).v(gbuf)
                             .v(rank as i32).v(max_steps as i32).v(sl as i32))?;
                let row_bytes = 2 * sl * 4;
                let blocks: Vec<(usize, usize)> = (0..world).map(|r| (r * max_steps, (r + 1) * max_steps)).collect();
                tp.x.all_gather_rows(dev, gbuf, row_bytes, &blocks)?;
                k.launch("ink7_merge_top_sub", (max_steps as u32, 1, 1), (128, 1, 1), 0,
                         KArgs::new().v(gbuf).v(dp(&w.sub_base)).v(dp(&w.sub_id))
                             .v(world as i32).v(max_steps as i32).v(sl as i32))?;
            } else {
                k.launch("ink7_copy_top_sub", (max_steps as u32, 1, 1), (128, 1, 1), 0,
                         KArgs::new().v(dp(&w.tk_val)).v(dp(&w.tk_id)).v(dp(&w.sub_base)).v(dp(&w.sub_id))
                             .v(max_steps as i32).v(sl as i32))?;
            }
        }

        // Markov head chain (1..=max_steps)
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let pg_grid = (d + 256).div_ceil(256) as u32;
        let (fw8, fs, fw16, fb) = self.fold_ptrs();
        let frnn_p = dp(&lane.frnn);

        if sl > 0 {
            let emit_sub_loop = |w_ref: &DwarpWork| -> Result<()> {
                let zr = unsafe { sys::cuMemsetD16Async(dp(&w_ref.state), 0, 256, k.stream.get()) };
                ensure!(zr == sys::CUresult::CUDA_SUCCESS, "dwarp state zero: {zr:?}");
                for j in 0..max_steps {
                    let finb_j = dp(&w_ref.finb) + ((j + 1) * d * 2) as u64;
                    k.launch("ink6_rnn_in", (rnn_in_grid, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&w_ref.state)).v(dp(&w_ref.tok)).v(j as i32).v(dp(&self.w1))
                                 .v(finb_j).v(frnn_p).v(dp(&w_ref.rin)).v(256i32).v(d as i32))?;
                    self.rnn.launch(k, dp(&w_ref.rin), dp(&w_ref.ry), self.rnn.n_pad(), 1)?;
                    k.launch("ink7_rnn_gates_pg", (pg_grid, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&w_ref.ry)).v(dp(&self.rnn_b)).v(finb_j)
                                 .v(dp(&w_ref.state)).v(dp(&w_ref.latent)).v(dp(&w_ref.pg_in)).v(256i32).v(d as i32))?;
                    k.proj(&self.pg, dp(&w_ref.pg_in), 0, 0, 1 << 30, 1 << 30, dp(&w_ref.pg_y), 256, 1, 0)?;
                    k.launch("ink7_apply_pair_gate", (1, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&w_ref.latent)).v(dp(&w_ref.pg_y)).v(dp(&self.pg_b))
                                 .v(dp(&self.w1)).v(dp(&w_ref.tok)).v(j as i32).v(dp(&w_ref.z)).v(256i32))?;
                    let sb_j = dp(&w_ref.sub_base) + (j * sl * 4) as u64;
                    let si_j = dp(&w_ref.sub_id) + (j * sl * 4) as u64;
                    let sl_j = dp(&w_ref.sub_logit) + (j * sl * 4) as u64;
                    let seed_j = dp(&w_ref.seeds) + (j * 8) as u64;
                    let lq_j = dp(&w_ref.lse_q) + (j * 4) as u64;
                    let cf_j = dp(&w_ref.conf) + (j * 4) as u64;
                    let tk_j = dp(&w_ref.tok) + ((j + 1) * 4) as u64;
                    if let Some(tp) = &g.tp {
                        k.launch("ink7_top_fold_owned", (1, 1, 1), (256, 1, 1), 0,
                                 KArgs::new().v(fw8).v(fs).v(fw16).v(fb).v(sb_j).v(si_j).v(dp(&w_ref.z))
                                     .v(dp(&w_ref.sub_part)).v(sl as i32).v(voff as i32).v(n as i32).v(self.cap))?;
                        tp.x.all_reduce(dev, dp(&w_ref.sub_part), sl)?;
                        k.launch("ink7_sub_sample", (1, 1, 1), (128, 1, 1), 0,
                                 KArgs::new().v(dp(&w_ref.sub_part)).v(si_j).v(sl_j).v(sl as i32)
                                     .v(dp(&w_ref.invt)).v(seed_j).v(lq_j).v(cf_j).v(tk_j))?;
                    } else {
                        k.launch("ink7_top_fold_sample_local", (1, 1, 1), (256, 1, 1), 0,
                                 KArgs::new().v(fw8).v(fs).v(fw16).v(fb).v(sb_j).v(si_j).v(dp(&w_ref.z)).v(sl_j)
                                     .v(sl as i32).v(self.cap).v(dp(&w_ref.invt)).v(seed_j).v(lq_j).v(cf_j).v(tk_j))?;
                    }
                }
                Ok(())
            };
            let graph_ok = super::gpu::mtp_graph_on()
                && max_steps < 16
                && g.tp.as_ref().map_or(true, |tp| tp.x.can_graph_rows(1, 64));
            if graph_ok {
                let need_cap = w.mk_graphs.exec[max_steps].0 != frnn_p || w.mk_graphs.exec[max_steps].1.is_none();
                if need_cap {
                    if let Some((old_g, old_x)) = w.mk_graphs.exec[max_steps].1.take() {
                        unsafe { sys::cuGraphExecDestroy(old_x); sys::cuGraphDestroy(old_g); }
                    }
                    let mut cap_s: sys::CUstream = std::ptr::null_mut();
                    let cr = unsafe { sys::cuStreamCreate(&mut cap_s, 0) };
                    ensure!(cr == sys::CUresult::CUDA_SUCCESS, "dwarp cap stream: {cr:?}");
                    let old_s = k.stream.replace(cap_s);
                    let br = unsafe { sys::cuStreamBeginCapture_v2(cap_s, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
                    ensure!(br == sys::CUresult::CUDA_SUCCESS, "dwarp begin capture: {br:?}");
                    let emit_res = emit_sub_loop(w);
                    let mut cg: sys::CUgraph = std::ptr::null_mut();
                    let er = unsafe { sys::cuStreamEndCapture(cap_s, &mut cg) };
                    k.stream.set(old_s);
                    unsafe { sys::cuStreamDestroy_v2(cap_s); }
                    emit_res?;
                    ensure!(er == sys::CUresult::CUDA_SUCCESS, "dwarp end capture: {er:?}");
                    let mut cx: sys::CUgraphExec = std::ptr::null_mut();
                    let ir = unsafe { sys::cuGraphInstantiateWithFlags(&mut cx, cg, 0) };
                    ensure!(ir == sys::CUresult::CUDA_SUCCESS, "dwarp graph instantiate: {ir:?}");
                    w.mk_graphs.exec[max_steps] = (frnn_p, Some((cg, cx)));
                }
                let exec = w.mk_graphs.exec[max_steps].1.unwrap().1;
                let lr = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
                ensure!(lr == sys::CUresult::CUDA_SUCCESS, "dwarp markov graph launch: {lr:?}");
            } else {
                emit_sub_loop(w)?;
            }
        } else {
            let zr = unsafe { sys::cuMemsetD16Async(dp(&w.state), 0, 256, k.stream.get()) };
            ensure!(zr == sys::CUresult::CUDA_SUCCESS, "dwarp state zero: {zr:?}");
            let step_buf = w.step.as_ref().expect("full-vocab step buffer");
            for j in 0..max_steps {
                let finb_j = dp(&w.finb) + ((j + 1) * d * 2) as u64;
                k.launch("ink6_rnn_in", (rnn_in_grid, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.state)).v(dp(&w.tok)).v(j as i32).v(dp(&self.w1))
                             .v(finb_j).v(frnn_p).v(dp(&w.rin)).v(256i32).v(d as i32))?;
                self.rnn.launch(k, dp(&w.rin), dp(&w.ry), self.rnn.n_pad(), 1)?;
                k.launch("ink7_rnn_gates_pg", (pg_grid, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.ry)).v(dp(&self.rnn_b)).v(finb_j)
                             .v(dp(&w.state)).v(dp(&w.latent)).v(dp(&w.pg_in)).v(256i32).v(d as i32))?;
                k.proj(&self.pg, dp(&w.pg_in), 0, 0, 1 << 30, 1 << 30, dp(&w.pg_y), 256, 1, 0)?;
                k.launch("ink7_apply_pair_gate", (1, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.latent)).v(dp(&w.pg_y)).v(dp(&self.pg_b))
                             .v(dp(&self.w1)).v(dp(&w.tok)).v(j as i32).v(dp(&w.z)).v(256i32))?;
                let base_j = dp(&w.base) + (j * n * 4) as u64;
                let step_j = dp(step_buf) + (j * n * 4) as u64;
                if fw8 != 0 {
                    k.launch("ink6_fold_fp8", (FOLD_G as u32, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(fw8).v(fs).v(fb).v(base_j).v(dp(&w.z)).v(step_j)
                                 .v(n as i32).v(self.cap).v(itc).v(dp(&w.fpm)).v(dp(&w.fps)))?;
                } else {
                    k.launch("ink6_fold", (FOLD_G as u32, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(fw16).v(fb).v(base_j).v(dp(&w.z)).v(step_j)
                                 .v(n as i32).v(self.cap).v(itc).v(dp(&w.fpm)).v(dp(&w.fps)))?;
                }
                if let Some(tp) = &g.tp {
                    use super::super::tp::kern as tpk;
                    let (rank, world) = (g.rank.rank, g.rank.world);
                    k.launch("ink_tp_draft_step_pack", (1, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(step_j).v(n as i32).v(voff as i32).v(dp(&w.seeds) + (j * 8) as u64).v(it)
                                 .v(dp(&w.fpm)).v(dp(&w.fps)).v(FOLD_G as i32)
                                 .v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
                    tp.x.all_reduce(dev, dp(&tp.rec), world * 4)?;
                    k.launch("ink_tp_draft_step_pick", (1, 1, 1), (32, 1, 1), 0,
                             KArgs::new().v(dp(&tp.rec)).v(world as i32)
                                 .v(dp(&w.tok) + ((j + 1) * 4) as u64)
                                 .v(dp(&w.lse_q) + (j * 4) as u64)
                                 .v(dp(&w.conf) + (j * 4) as u64))?;
                    let _ = tpk::fns;
                } else {
                    k.launch("ink6_lse_fin", (1, 1, 1), (32, 1, 1), 0,
                             KArgs::new().v(dp(&w.fpm)).v(dp(&w.fps)).v(FOLD_G as i32)
                                 .v(dp(&w.lse_q) + (j * 4) as u64).v(dp(&w.conf) + (j * 4) as u64))?;
                    k.launch("ink3_gumbel_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(step_j).v(n as i32).v(n as i32).v(dp(&w.seeds) + (j * 8) as u64)
                                 .v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                    k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.tok) + ((j + 1) * 4) as u64))?;
                }
            }
        }

        let mut tok = vec![0i32; m];
        let mut conf = vec![0f32; m];
        let mut piv = vec![0f32; k_draft];
        k.sync()?;
        dev.dtoh_sync_copy_into(&w.tok, &mut tok)?;
        dev.dtoh_sync_copy_into(&w.conf, &mut conf)?;
        dev.dtoh_sync_copy_into(&w.piv_probs, &mut piv)?;
        if let Some(tp) = &g.tp { tp.x.check("after DWarp draft")?; }
        Ok(DwarpDraft {
            toks: tok[1..=max_steps].iter().map(|&x| x as u32).collect(),
            conf: conf[..max_steps].to_vec(),
            pivot_p: piv[..max_steps].to_vec(),
        })
    }

    /// Exact lossless speculative accept (both TP=1 and TP=2..8, both shortlist `S > 0` and full-vocab `S == 0`).
    pub fn accept_tp(&self, g: &GpuModel, w: &mut DwarpWork, tl: u64, c: usize, t: f32, seed: u64) -> Result<(usize, u32)> {
        let k = g.k;
        let vn = self.n;
        let voff = self.voff;
        let sl = self.opts.shortlist;
        let it = if t > 0.0 { 1.0 / t } else { 0.0 };
        k.htod_async(dp(&w.invt), &[it; 16])?;
        let sa = mix64(seed ^ 0xacce_97ed);
        let sf = mix64(seed ^ 0xf1a1_70c3);

        if t <= 0.0 {
            if let Some(tp) = &g.tp {
                use super::super::tp::kern as tpk;
                let (rank, world) = (g.rank.rank, g.rank.world);
                tpk::gumbel_rec(k, tl, vn, vn, voff, dp(&w.seeds), dp(&w.invt), dp(&w.gpm), dp(&w.gpi),
                                SMP_G, c + 1, dp(&tp.rec), rank, world)?;
                tp.x.all_reduce(&g.dev, dp(&tp.rec), (c + 1) * world * 2)?;
                tpk::rank_pick(k, dp(&tp.rec), world, c + 1, dp(&w.tgt))?;
            } else {
                k.launch("ink3_gumbel_part", (SMP_G as u32, (c + 1) as u32, 1), (256, 1, 1), 0,
                         KArgs::new().v(tl).v(vn as i32).v(vn as i32).v(dp(&w.seeds)).v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                k.launch("ink3_gumbel_pick", ((c + 1) as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.tgt)))?;
            }
            k.launch("ink7_accept_sub", (1, 1, 1), (32, 1, 1), 0,
                     KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(vn as i32)
                         .v(dp(&w.sub_logit)).v(dp(&w.sub_id)).v(sl.max(1) as i32)
                         .v(dp(&w.lse_p)).v(dp(&w.lse_q)).v(0f32).v(sa).v(dp(&w.res)))?;
            let mut r = [0i32; 4];
            let mut tg = [0i32; 16];
            k.sync()?;
            g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
            g.dev.dtoh_sync_copy_into(&w.tgt, &mut tg)?;
            if let Some(tp) = &g.tp { tp.x.check("after DWarp greedy accept")?; }
            let a = r[0] as usize;
            return Ok((a, tg[a] as u32));
        }

        // Sampled exact accept (`t > 0`)
        k.launch("ink6_lse", (LSE_G as u32, (c + 1) as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(tl).v(vn as i32).v(vn as i32).v(dp(&w.invt)).v(dp(&w.lpm)).v(dp(&w.lps)))?;

        if sl > 0 {
            if let Some(tp) = &g.tp {
                use super::super::tp::kern as tpk;
                let (rank, world) = (g.rank.rank, g.rank.world);
                k.launch("ink7_accept_sub_pack", ((c + 1) as u32, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&w.lpm)).v(dp(&w.lps)).v(LSE_G as i32).v(dp(&w.tok)).v(c as i32)
                             .v(tl).v(vn as i32).v(voff as i32).v(vn as i32).v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
                tp.x.all_reduce(&g.dev, dp(&tp.rec), (c + 1) * world * 4)?;
                k.launch("ink7_accept_sub_decide", (1, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&tp.rec)).v(world as i32).v(c as i32).v(dp(&w.tok))
                             .v(dp(&w.sub_logit)).v(dp(&w.sub_id)).v(sl as i32)
                             .v(dp(&w.lse_q)).v(dp(&w.lse_p)).v(it).v(sa).v(dp(&w.res)))?;
                k.launch("ink7_final_part_sub", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(tl).v(vn as i32).v(dp(&w.sub_logit)).v(dp(&w.sub_id)).v(sl as i32)
                             .v(vn as i32).v(voff as i32).v(dp(&w.lse_p)).v(dp(&w.lse_q))
                             .v(it).v(dp(&w.res)).v(c as i32).v(sf).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                k.launch("ink_tp_gumbel_rec", (1, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
                tp.x.all_reduce(&g.dev, dp(&tp.rec), world * 2)?;
                tpk::rank_pick(k, dp(&tp.rec), world, 1, dp(&w.res) + 4)?;
            } else {
                k.launch("ink6_lse_fin", ((c + 1) as u32, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&w.lpm)).v(dp(&w.lps)).v(LSE_G as i32).v(dp(&w.lse_p)).v(0u64))?;
                k.launch("ink7_accept_sub", (1, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(vn as i32)
                             .v(dp(&w.sub_logit)).v(dp(&w.sub_id)).v(sl as i32)
                             .v(dp(&w.lse_p)).v(dp(&w.lse_q)).v(it).v(sa).v(dp(&w.res)))?;
                k.launch("ink7_final_part_sub", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(tl).v(vn as i32).v(dp(&w.sub_logit)).v(dp(&w.sub_id)).v(sl as i32)
                             .v(vn as i32).v(0i32).v(dp(&w.lse_p)).v(dp(&w.lse_q))
                             .v(it).v(dp(&w.res)).v(c as i32).v(sf).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.res) + 4))?;
            }
        } else {
            // Full-vocab exact accept (`shortlist == 0`)
            let step_p = dp(w.step.as_ref().expect("full-vocab step buffer"));
            if let Some(tp) = &g.tp {
                use super::super::tp::kern as tpk;
                let (rank, world) = (g.rank.rank, g.rank.world);
                tpk::accept_pack(k, dp(&w.lpm), dp(&w.lps), LSE_G, dp(&w.tok), c,
                                 tl, vn, step_p, vn, voff, vn, dp(&tp.rec), rank, world)?;
                tp.x.all_reduce(&g.dev, dp(&tp.rec), (c + 1) * world * 4)?;
                tpk::accept_decide(k, dp(&tp.rec), world, c, dp(&w.lse_q), dp(&w.lse_p), it, sa, dp(&w.res))?;
                tpk::final_part(k, tl, vn, step_p, vn, vn, voff, dp(&w.lse_p), dp(&w.lse_q),
                                it, dp(&w.res), c, sf, SMP_G, dp(&w.gpm), dp(&w.gpi))?;
                k.launch("ink_tp_gumbel_rec", (1, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
                tp.x.all_reduce(&g.dev, dp(&tp.rec), world * 2)?;
                tpk::rank_pick(k, dp(&tp.rec), world, 1, dp(&w.res) + 4)?;
            } else {
                k.launch("ink6_lse_fin", ((c + 1) as u32, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&w.lpm)).v(dp(&w.lps)).v(LSE_G as i32).v(dp(&w.lse_p)).v(0u64))?;
                k.launch("ink6_accept", (1, 1, 1), (32, 1, 1), 0,
                         KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(vn as i32)
                             .v(step_p).v(vn as i32).v(dp(&w.lse_p)).v(dp(&w.lse_q)).v(it).v(sa).v(dp(&w.res)))?;
                k.launch("ink6_final_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(tl).v(vn as i32).v(step_p).v(vn as i32).v(vn as i32)
                             .v(dp(&w.lse_p)).v(dp(&w.lse_q)).v(it).v(dp(&w.res)).v(c as i32).v(sf).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.res) + 4))?;
            }
        }
        let mut r = [0i32; 4];
        k.sync()?;
        g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
        if let Some(tp) = &g.tp { tp.x.check("after DWarp sampled accept")?; }
        Ok((r[0] as usize, r[1] as u32))
    }

    /// Download the `<= 15 KB` shortlist `(sub_id, sub_logit, lse_q)` for exact host truncated (`top_p`/`top_k`) accept!
    pub fn download_shortlist(&self, g: &GpuModel, w: &DwarpWork, c: usize) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>)> {
        let sl = self.opts.shortlist;
        ensure!(sl > 0, "download_shortlist called with shortlist == 0");
        g.k.sync()?;
        let mut ids = vec![0i32; c * sl];
        let mut lgs = vec![0f32; c * sl];
        let mut lq = vec![0f32; c];
        g.dev.dtoh_sync_copy_into(&w.sub_id.slice(0..c * sl), &mut ids)?;
        g.dev.dtoh_sync_copy_into(&w.sub_logit.slice(0..c * sl), &mut lgs)?;
        g.dev.dtoh_sync_copy_into(&w.lse_q.slice(0..c), &mut lq)?;
        Ok((ids, lgs, lq))
    }

    /// Plausibility check for Carry-Over Edit (Item #1): downloads ONLY step-`acc`'s `<= 516 B` shortlist slice
    /// from `w` on rank 0 and returns true iff `nt` was in the top-8 post-Markov candidates OR `q_acc(nt) >= 0.05`.
    pub fn is_carry_plausible(&self, g: &GpuModel, w: &DwarpWork, acc: usize, temp: f32, nt: u32) -> Result<bool> {
        let sl = self.opts.shortlist;
        if sl == 0 { return Ok(true); }
        if acc >= self.block - 1 { return Ok(false); }
        let mut ids = [0i32; 128];
        let mut lgs = [0f32; 128];
        let mut lq = [0f32; 1];
        g.k.sync()?;
        g.dev.dtoh_sync_copy_into(&w.sub_id.slice(acc * sl..(acc + 1) * sl), &mut ids[..sl])?;
        g.dev.dtoh_sync_copy_into(&w.sub_logit.slice(acc * sl..(acc + 1) * sl), &mut lgs[..sl])?;
        g.dev.dtoh_sync_copy_into(&w.lse_q.slice(acc..acc + 1), &mut lq)?;
        let itc = if temp > 0.0 { 1.0 / temp } else { 1.0 };
        Ok(carry_plausible_from_sub(&ids[..sl], &lgs[..sl], lq[0], sl, itc, nt))
    }

    /// Allocate reusable batched GPU scratch for `draft_multi` (`nl <= max_lanes.clamp(1, DWARP_LMAX)`).
    pub fn new_batch_work(&self, dev: &Arc<CudaDevice>, max_lanes: usize, world: usize) -> Result<DwarpBatchWork> {
        let ml = max_lanes.clamp(1, DWARP_LMAX);
        let f = |n: usize| -> Result<CudaSlice<f32>> { let mut x = dev.alloc_zeros::<f32>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let h = |n: usize| -> Result<CudaSlice<u16>> { let mut x = dev.alloc_zeros::<u16>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let i = |n: usize| -> Result<CudaSlice<i32>> { Ok(dev.htod_sync_copy(&vec![0i32; n])?) };
        let u = |n: usize| -> Result<CudaSlice<u32>> { Ok(dev.htod_sync_copy(&vec![0u32; n])?) };
        let u64v = |n: usize| -> Result<CudaSlice<u64>> { Ok(dev.htod_sync_copy(&vec![0u64; n])?) };
        let (d, nh, nkv, inter, nl_l, n, b) = (self.hidden, self.heads, self.nkv, self.inter, self.layers.len(), self.n, self.block);
        let gmax = b - 1;
        let rows = ml * b;
        let tot_draft = ml * gmax;
        let kvw = nkv * 128;
        let y_cols = (2 * inter).max((nh + 2 * nkv) * 128);
        let dk_pad = (2 * self.ng).div_ceil(16) * 16;
        let piv_k_pad = (2 * d + 16).div_ceil(32) * 32;
        let mut kv_ptrs = Vec::with_capacity(nl_l);
        let mut attn_meta = Vec::with_capacity(nl_l);
        for _ in 0..nl_l {
            kv_ptrs.push(u64v(ml * 4)?);
            attn_meta.push(i(ml * 4)?);
        }
        let tk_gather = if world >= 2 { Some(f(world * tot_draft * 256)?) } else { None };
        Ok(DwarpBatchWork {
            max_lanes: ml,
            h: f(rows * d)?,
            aux_emb: f(rows * d)?,
            xb: h(rows * d)?,
            xd: h(rows * d)?,
            dk: f(rows * dk_pad)?,
            y: f(rows * y_cols)?,
            qf: f(rows * nh * 128)?,
            bk: h(rows * kvw)?,
            bv: h(rows * kvw)?,
            pm: f(ml * SMAX * b * nh)?,
            pl: f(ml * SMAX * b * nh)?,
            pacc: f(ml * SMAX * b * nh * 128)?,
            att: h(rows * nh * 128)?,
            ao: f(rows * d)?,
            act: h(rows * inter)?,
            fin: f(rows * d)?,
            finb: h(rows * d)?,
            fin_draft: f(tot_draft * d)?,
            s16: f(ml * 16)?,
            sd: f(ml * d)?,
            pos_blk: i(rows)?,
            mode: i(rows)?,
            aux_toks: i(rows)?,
            kv_ptrs,
            attn_meta,
            delta13_ptrs: u64v(ml)?,
            frnn_ptrs: u64v(ml)?,
            piv_in: h(tot_draft * piv_k_pad)?,
            piv_y0: f(tot_draft * 512)?,
            piv_logits: f(tot_draft)?,
            piv_probs: f(tot_draft)?,
            base: f(tot_draft * n)?,
            tk_val: f(tot_draft * 128)?,
            tk_id: u(tot_draft * 128)?,
            tk_gather,
            sub_base: f(tot_draft * 128)?,
            sub_id: i(tot_draft * 128)?,
            sub_logit: f(tot_draft * 128)?,
            sub_part: f(ml * 128)?,
            state: h(ml * 256)?,
            latent: h(ml * 256)?,
            z: h(ml * 256)?,
            rin: h(ml * (2 * 256 + 2 * d))?,
            ry: f(ml * self.rnn.n_pad())?,
            pg_in: h(ml * (d + 256))?,
            pg_y: f(ml * 256)?,
            tok: i(rows)?,
            seeds: u64v(ml * 16)?,
            invt: f(ml * 2)?,
            conf: f(tot_draft)?,
            lse_q: f(tot_draft)?,
        })
    }

    /// Batched multi-lane DWarp-v1 draft for `nl = reqs.len()` (`1..=b.max_lanes`) active lanes in ONE 4-layer backbone,
    /// ONE batched LM-head pass, and ONE `k_run`-step batched Markov loop! Scatters per-lane `(sub_id, sub_logit, lse_q, tok)`
    /// back into `ws[req.lane]` so `accept_tp`, `download_shortlist`, and `is_carry_plausible` stay 100% identical to `c=1`.
    pub fn draft_multi(
        &self,
        g: &GpuModel,
        b: &mut DwarpBatchWork,
        ws: &mut [DwarpWork],
        lanes: &[DwarpLane],
        reqs: &[DwarpDraftReq],
    ) -> Result<Vec<DwarpDraft>> {
        let nl = reqs.len();
        ensure!((1..=b.max_lanes).contains(&nl), "dwarp draft_multi: nl={nl} > max_lanes={}", b.max_lanes);
        let sl = self.opts.shortlist;
        ensure!(sl > 0, "dwarp draft_multi requires shortlist > 0");
        let m_blk = self.block; // 16
        let k_draft = m_blk - 1; // 15
        let rows = nl * m_blk;
        let k_run = reqs.iter().map(|r| r.max_steps).max().unwrap_or(1).clamp(1, k_draft);
        let tot_draft = nl * k_run;
        let k = g.k;
        let dev = &g.dev;
        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter, n, voff) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter, self.n, self.voff);
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let dk_pad = (2 * self.ng).div_ceil(16) * 16;

        // 1. Pack per-lane host metadata & sampler conditioning
        let mut s16_h = Vec::with_capacity(nl * 16);
        let mut sd_h = Vec::with_capacity(nl * d);
        let mut pos_blk = vec![0i32; rows];
        let mut mode = vec![0i32; rows];
        let mut aux_toks = vec![0i32; rows];
        let mut tok_h = vec![0i32; rows];
        let mut seeds_h = vec![0u64; nl * 16];
        let mut invt_h = vec![0f32; nl * 2];
        let mut delta13_ptrs = Vec::with_capacity(nl);
        let mut frnn_ptrs = Vec::with_capacity(nl);
        for (l, r) in reqs.iter().enumerate() {
            let (s16, sd) = self.encode_sampler_host(r.temp, r.top_p);
            s16_h.extend_from_slice(&s16);
            sd_h.extend_from_slice(&sd);
            let it = if r.temp > 0.0 { 1.0 / r.temp } else { 0.0 };
            let itc = if r.temp > 0.0 { it } else { 1.0 };
            invt_h[l * 2] = it;
            invt_h[l * 2 + 1] = itc;
            tok_h[l * m_blk] = r.anchor as i32;
            aux_toks[l * m_blk] = r.anchor as i32;
            for j in 0..m_blk {
                pos_blk[l * m_blk + j] = (r.p + j) as i32;
            }
            if self.opts.edit && !r.carry.is_empty() {
                let nc = r.carry.len().min(k_draft);
                for j in 0..nc {
                    mode[l * m_blk + j + 1] = 1;
                    aux_toks[l * m_blk + j + 1] = r.carry[j] as i32;
                }
            }
            for j in 0..16 {
                seeds_h[l * 16 + j] = mix64(r.seed ^ mix64((r.p + j) as u64 ^ 0xd5a7_0000));
            }
            delta13_ptrs.push(dp(&lanes[r.lane].delta13b));
            frnn_ptrs.push(dp(&lanes[r.lane].frnn));
        }
        k.htod_async(dp(&b.s16), &s16_h)?;
        k.htod_async(dp(&b.sd), &sd_h)?;
        k.htod_async(dp(&b.pos_blk), &pos_blk)?;
        k.htod_async(dp(&b.mode), &mode)?;
        k.htod_async(dp(&b.aux_toks), &aux_toks)?;
        k.htod_async(dp(&b.tok), &tok_h)?;
        k.htod_async(dp(&b.seeds), &seeds_h)?;
        k.htod_async(dp(&b.invt), &invt_h)?;
        k.htod_async(dp(&b.delta13_ptrs), &delta13_ptrs)?;
        k.htod_async(dp(&b.frnn_ptrs), &frnn_ptrs)?;

        // 2. Embed anchors + carry tokens in ONE launch + unified block_init
        let (emb, embn, head) = g.shared_for_mtp();
        k.launch("ink_embed_norm", (rows as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.aux_toks)).v(emb).v(embn).v(dp(&b.aux_emb)).v(d as i32).v(self.target_eps))?;
        k.launch("ink7_block_init_batch", (m_blk as u32, nl as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&self.mask_embed)).v(dp(&self.slot_pos_embed)).v(dp(&b.sd))
                     .v(dp(&self.edit_embed)).v(dp(&self.edit_gate)).v(dp(&b.aux_emb))
                     .v(dp(&b.mode)).v(dp(&b.h)).v(m_blk as i32).v(d as i32))?;

        // 3. Batched 4-layer DWarp backbone (reads weights ONCE for all `nl` lanes, 1 RDMA reduce_act per layer half!)
        let gx = (nkv * (gqa / 3)) as u32;
        let gz = m_blk.div_ceil(8);
        for (li, ly) in self.layers.iter().enumerate() {
            let mut max_ntot = 0usize;
            let mut los = [0usize; DWARP_LMAX];
            for (l, r) in reqs.iter().enumerate() {
                let ln = &lanes[r.lane];
                let lo = if ly.local {
                    r.p.saturating_sub(self.cfg.sliding_window)
                } else {
                    r.p.saturating_sub(ln.cap[li].saturating_sub(m_blk))
                };
                los[l] = lo;
                max_ntot = max_ntot.max(r.p - lo + m_blk);
            }
            let s_cnt = if ly.local || max_ntot <= 2048 { 8usize } else { SMAX };
            let mut kvp = Vec::with_capacity(nl * 4);
            let mut am = Vec::with_capacity(nl * 4);
            for (l, r) in reqs.iter().enumerate() {
                let ln = &lanes[r.lane];
                let (ks_p, vs_p) = match (&ln.ks, &ln.vs) { (Some(a), Some(c_)) => (dp(&a[li]), dp(&c_[li])), _ => (0, 0) };
                kvp.extend_from_slice(&[dp(&ln.kc[li]), dp(&ln.vc[li]), ks_p, vs_p]);
                let ntot = r.p - los[l] + m_blk;
                let per = (ntot.div_ceil(s_cnt).max(32)).div_ceil(32) * 32;
                am.extend_from_slice(&[(ln.cap[li] - 1) as i32, los[l] as i32, per as i32, r.p as i32]);
            }
            k.htod_async(dp(&b.kv_ptrs[li]), &kvp)?;
            k.htod_async(dp(&b.attn_meta[li]), &am)?;

            let delta = if li == 0 { 0u64 } else { dp(&b.ao) };
            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj(&ly.dconv_attn.dyn_proj, dp(&b.xb), 0, 0, 1 << 30, 1 << 30, dp(&b.dk), dk_pad, rows, 0)?;
            k.launch("ink7_dconv2_apply_batch", (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.xb)).v(dp(&b.dk)).v(dk_pad as i32).v(dp(&ly.dconv_attn.base_w))
                         .v(dp(&b.xd)).v(rows as i32).v(m_blk as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            ly.qkv.launch(k, dp(&b.xd), dp(&b.y), ly.qkv.n_pad(), rows)?;
            k.launch("ink7_qk_rope_16", (rows as u32, 1, 1), ((nkv * 32) as u32, 1, 1), 0,
                     KArgs::new().v(dp(&b.y)).v(ly.qkv.n_pad() as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&b.qf)).v(dp(&b.bk)).v(dp(&b.bv))
                         .v(dp(&b.pos_blk)).v(eps).v(theta))?;
            k.launch("ink7_dattn_16_batch", (gx, s_cnt as u32, (nl * gz) as u32), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.qf)).v(dp(&b.kv_ptrs[li])).v(dp(&b.attn_meta[li]))
                         .v(dp(&b.bk)).v(dp(&b.bv)).v(m_blk as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(s_cnt as i32).v(gz as i32).v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)))?;
            k.launch("ink7_dattn_comb_16_batch", (nh as u32, m_blk as u32, nl as u32), (128, 1, 1), 0,
                     KArgs::new().v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)).v(m_blk as i32).v(nh as i32).v(s_cnt as i32).v(dp(&b.att)))?;
            ly.o.launch(k, dp(&b.att), dp(&b.ao), d, rows)?;
            if self.tp_sharded { g.reduce_act(dp(&b.ao), rows * d)?; }

            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&ly.post_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj(&ly.dconv_mlp.dyn_proj, dp(&b.xb), 0, 0, 1 << 30, 1 << 30, dp(&b.dk), dk_pad, rows, 0)?;
            k.launch("ink7_dconv2_apply_batch", (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.xb)).v(dp(&b.dk)).v(dk_pad as i32).v(dp(&ly.dconv_mlp.base_w))
                         .v(dp(&b.xd)).v(rows as i32).v(m_blk as i32).v(d as i32).v(self.ng as i32).v(self.cfg.dynconv_group_size as i32))?;
            ly.gu.launch(k, dp(&b.xd), dp(&b.y), ly.gu.n_pad(), rows)?;
            k.launch("ink6_silu_mul", (inter.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.y)).v(ly.gu.n_pad() as i32).v(inter as i32).v(dp(&b.act)))?;
            ly.down.launch(k, dp(&b.act), dp(&b.ao), d, rows)?;
            if self.tp_sharded { g.reduce_act(dp(&b.ao), rows * d)?; }
        }

        // 4. Final norm + Batched Pivot MLP across all `nl * 15` slots
        k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&self.norm)).v(dp(&b.finb)).v(dp(&b.fin)).v(d as i32).v(eps))?;
        let tot_piv = nl * k_draft;
        let piv_k_pad = self.piv_w0.k;
        k.launch("ink7_pivot_cat_batch", (piv_k_pad.div_ceil(256) as u32, tot_piv as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.finb)).v(dp(&b.delta13_ptrs)).v(dp(&b.s16)).v(dp(&b.piv_in))
                     .v(nl as i32).v(m_blk as i32).v(d as i32).v(piv_k_pad as i32))?;
        k.proj(&self.piv_w0, dp(&b.piv_in), 0, 0, 1 << 30, 1 << 30, dp(&b.piv_y0), 512, tot_piv, 0)?;
        k.launch("ink7_pivot_out", (tot_piv as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.piv_y0)).v(512i32).v(dp(&self.piv_b0)).v(dp(&self.piv_w2))
                     .v(self.piv_b2).v(dp(&b.piv_logits)).v(dp(&b.piv_probs)).v(tot_piv as i32))?;

        // 5. Batched LM head + Top-S shortlist across all `nl * k_run` draft slots (32-row strips = 1 launch at c=4, k<=8!)
        k.launch("ink7_pack_draft_fin", (d.div_ceil(256) as u32, tot_draft as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.fin)).v(dp(&b.fin_draft)).v(nl as i32).v(m_blk as i32).v(k_run as i32).v(d as i32))?;
        for r0 in (0..tot_draft).step_by(32) {
            let mm = (tot_draft - r0).min(32);
            let x_p = dp(&b.fin_draft) + (r0 * d * 4) as u64;
            let l_p = dp(&b.base) + (r0 * n * 4) as u64;
            if self.eff_dtype == DwarpDtype::Bf16 {
                if let HeadWeight::Bf16(hw) = &head.w {
                    k.launch("ink6_head32", (head.grid(), 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(hw)).v(x_p).v(l_p).v(mm as i32).v(d as i32).v(n as i32).v(n as i32))?;
                } else {
                    head::forward_fp8_draft(dev, head, x_p, l_p, n, mm)?;
                }
            } else {
                head::forward_fp8_draft(dev, head, x_p, l_p, n, mm)?;
            }
        }
        k.launch("ink2_vp_topk128", (tot_draft as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.base)).v(n as i32).v(n as i32).v(voff as i32)
                     .v(0u64).v(dp(&b.tk_val)).v(dp(&b.tk_id)).v(0u64).v(tot_draft as i32))?;
        if let Some(tp) = &g.tp {
            let (rank, world) = (g.rank.rank, g.rank.world);
            let gbuf = dp(b.tk_gather.as_ref().expect("dwarp batch tk_gather"));
            k.launch("ink7_pack_top_sub", (tot_draft as u32, 1, 1), (128, 1, 1), 0,
                     KArgs::new().v(dp(&b.tk_val)).v(dp(&b.tk_id)).v(gbuf)
                         .v(rank as i32).v(tot_draft as i32).v(sl as i32))?;
            let row_bytes = 2 * sl * 4;
            let blocks: Vec<(usize, usize)> = (0..world).map(|rk| (rk * tot_draft, (rk + 1) * tot_draft)).collect();
            tp.x.all_gather_rows(dev, gbuf, row_bytes, &blocks)?;
            k.launch("ink7_merge_top_sub", (tot_draft as u32, 1, 1), (128, 1, 1), 0,
                     KArgs::new().v(gbuf).v(dp(&b.sub_base)).v(dp(&b.sub_id))
                         .v(world as i32).v(tot_draft as i32).v(sl as i32))?;
        } else {
            k.launch("ink7_copy_top_sub", (tot_draft as u32, 1, 1), (128, 1, 1), 0,
                     KArgs::new().v(dp(&b.tk_val)).v(dp(&b.tk_id)).v(dp(&b.sub_base)).v(dp(&b.sub_id))
                         .v(tot_draft as i32).v(sl as i32))?;
        }

        // 6. Batched `k_run`-step L1 Top-S Markov chain across all `nl` lanes (1 RDMA all_reduce per step!)
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let pg_grid = (d + 256).div_ceil(256) as u32;
        let (fw8, fs, fw16, fb) = self.fold_ptrs();
        let zr = unsafe { sys::cuMemsetD16Async(dp(&b.state), 0, nl * 256, k.stream.get()) };
        ensure!(zr == sys::CUresult::CUDA_SUCCESS, "dwarp batch state zero: {zr:?}");
        for j in 0..k_run {
            k.launch("ink7_rnn_in_batch", (rnn_in_grid, nl as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.state)).v(dp(&b.tok)).v(j as i32).v(dp(&self.w1))
                         .v(dp(&b.finb)).v(dp(&b.frnn_ptrs)).v(dp(&b.rin))
                         .v(m_blk as i32).v(256i32).v(d as i32))?;
            self.rnn.launch(k, dp(&b.rin), dp(&b.ry), self.rnn.n_pad(), nl)?;
            k.launch("ink7_rnn_gates_pg_batch", (pg_grid, nl as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.ry)).v(self.rnn.n_pad() as i32).v(dp(&self.rnn_b))
                         .v(dp(&b.finb)).v(j as i32).v(m_blk as i32)
                         .v(dp(&b.state)).v(dp(&b.latent)).v(dp(&b.pg_in)).v(256i32).v(d as i32))?;
            k.proj(&self.pg, dp(&b.pg_in), 0, 0, 1 << 30, 1 << 30, dp(&b.pg_y), 256, nl, 0)?;
            k.launch("ink7_apply_pair_gate_batch", (nl as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.latent)).v(dp(&b.pg_y)).v(256i32).v(dp(&self.pg_b))
                         .v(dp(&self.w1)).v(dp(&b.tok)).v(j as i32).v(m_blk as i32).v(dp(&b.z)).v(256i32))?;
            if let Some(tp) = &g.tp {
                k.launch("ink7_top_fold_owned_batch", (nl as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(fw8).v(fs).v(fw16).v(fb).v(dp(&b.sub_base)).v(dp(&b.sub_id))
                             .v(dp(&b.z)).v(dp(&b.sub_part)).v(j as i32).v(k_run as i32).v(sl as i32)
                             .v(voff as i32).v(n as i32).v(self.cap))?;
                tp.x.all_reduce(dev, dp(&b.sub_part), nl * sl)?;
                k.launch("ink7_sub_sample_batch", (nl as u32, 1, 1), (128, 1, 1), 0,
                         KArgs::new().v(dp(&b.sub_part)).v(dp(&b.sub_id)).v(dp(&b.sub_logit))
                             .v(j as i32).v(k_run as i32).v(m_blk as i32).v(sl as i32)
                             .v(dp(&b.invt)).v(dp(&b.seeds)).v(dp(&b.lse_q)).v(dp(&b.conf)).v(dp(&b.tok)))?;
            } else {
                k.launch("ink7_top_fold_sample_local_batch", (nl as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(fw8).v(fs).v(fw16).v(fb).v(dp(&b.sub_base)).v(dp(&b.sub_id))
                             .v(dp(&b.z)).v(dp(&b.sub_logit)).v(j as i32).v(k_run as i32).v(m_blk as i32).v(sl as i32)
                             .v(self.cap).v(dp(&b.invt)).v(dp(&b.seeds)).v(dp(&b.lse_q)).v(dp(&b.conf)).v(dp(&b.tok)))?;
            }
        }

        // 7. Async D2D scatter back into per-lane `ws[req.lane]` so accept_tp / download_shortlist / carry check stay identical!
        let st = k.stream.get();
        for (l, r) in reqs.iter().enumerate() {
            let wl = &ws[r.lane];
            d2d_s(dp(&wl.sub_id), dp(&b.sub_id) + (l * k_run * sl * 4) as u64, k_run * sl * 4, st)?;
            d2d_s(dp(&wl.sub_logit), dp(&b.sub_logit) + (l * k_run * sl * 4) as u64, k_run * sl * 4, st)?;
            d2d_s(dp(&wl.lse_q), dp(&b.lse_q) + (l * k_run * 4) as u64, k_run * 4, st)?;
            d2d_s(dp(&wl.tok), dp(&b.tok) + (l * m_blk * 4) as u64, m_blk * 4, st)?;
        }

        let mut tok = vec![0i32; rows];
        let mut conf = vec![0f32; tot_draft];
        let mut piv = vec![0f32; tot_piv];
        k.sync()?;
        dev.dtoh_sync_copy_into(&b.tok.slice(0..rows), &mut tok)?;
        dev.dtoh_sync_copy_into(&b.conf.slice(0..tot_draft), &mut conf)?;
        dev.dtoh_sync_copy_into(&b.piv_probs.slice(0..tot_piv), &mut piv)?;
        if let Some(tp) = &g.tp { tp.x.check("after DWarp draft_multi")?; }

        let mut out = Vec::with_capacity(nl);
        for (l, r) in reqs.iter().enumerate() {
            let ms = r.max_steps.clamp(1, k_run);
            out.push(DwarpDraft {
                toks: tok[l * m_blk + 1..l * m_blk + 1 + ms].iter().map(|&x| x as u32).collect(),
                conf: conf[l * k_run..l * k_run + ms].to_vec(),
                pivot_p: piv[l * k_draft..l * k_draft + ms].to_vec(),
            });
        }
        Ok(out)
    }

    /// Exact parity probe helper: runs DWarp GPU kernels on synthetic golden inputs (matching `golden.safetensors`)
    /// and returns `s16`, `sD`, `delta_13`, `f_rnn`, `fin`, `pivot_logits`, `markov_z`, `markov_state`.
    #[allow(clippy::too_many_arguments)]
    pub fn probe_forward_block(
        &self,
        g: &GpuModel,
        w: &mut DwarpWork,
        lane: &DwarpLane,
        taps_bf16: &[u16],
        l_seq: usize,
        anchor_pos: usize,
        anchor_emb: &[f32],
        carry_emb: &[f32],
        is_carry: &[bool],
        depths: &[i32],
        parent_idx: &[i32],
        temp: f32,
        top_p: f32,
        prev_toks: &[u32],
    ) -> Result<DwarpProbeDump> {
        let k = g.k;
        let dev = &g.dev;
        let d = self.hidden;
        let m = depths.len();
        let k_draft = m - 1;
        ensure!(anchor_pos >= 1 && anchor_pos <= l_seq && m <= self.block);
        let taps_gpu = dev.htod_sync_copy(taps_bf16)?;
        self.commit_ctx(k, w, lane, dp(&taps_gpu), anchor_pos, 0)?;

        let (s16, sd) = self.encode_sampler_host(temp, top_p);
        k.htod_async(dp(&w.s16), &s16)?;
        k.htod_async(dp(&w.sd), &sd)?;
        w.last_samp_key = Some((temp.to_bits(), top_p.to_bits()));

        let pos_blk: Vec<i32> = depths.iter().map(|&dp_| anchor_pos as i32 + dp_).collect();
        let mode: Vec<i32> = is_carry.iter().map(|&b| if b { 1 } else { 0 }).collect();
        w.linear_init_done = false;
        k.htod_async(dp(&w.depths), depths)?;
        k.htod_async(dp(&w.parent_idx), parent_idx)?;
        k.htod_async(dp(&w.pos_blk), &pos_blk)?;
        k.htod_async(dp(&w.mode), &mode)?;
        k.htod_async(dp(&w.h), anchor_emb)?;
        k.htod_async(dp(&w.aux_emb), carry_emb)?;
        k.launch("ink7_block_init", ((m - 1) as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&self.mask_embed)).v(dp(&self.slot_pos_embed)).v(dp(&w.sd))
                     .v(dp(&self.edit_embed)).v(dp(&self.edit_gate)).v(dp(&self.commit_embed))
                     .v(dp(&w.aux_emb)).v(dp(&w.depths)).v(dp(&w.mode)).v(dp(&w.h)).v(d as i32))?;

        self.run_backbone(g, w, lane, m, anchor_pos, 0u64)?;

        // Teacher-forced Markov head chain
        let mut ptok_i32 = vec![0i32; m];
        for j in 0..k_draft { ptok_i32[j] = prev_toks[j] as i32; }
        k.htod_async(dp(&w.tok), &ptok_i32)?;
        dev.memset_zeros(&mut w.state)?;
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let pg_grid = (d + 256).div_ceil(256) as u32;
        let mut markov_z = Vec::with_capacity(k_draft * 256);
        let mut markov_state = Vec::with_capacity(k_draft * 256);
        for j in 0..k_draft {
            let finb_j = dp(&w.finb) + ((j + 1) * d * 2) as u64;
            k.launch("ink6_rnn_in", (rnn_in_grid, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.state)).v(dp(&w.tok)).v(j as i32).v(dp(&self.w1))
                         .v(finb_j).v(dp(&lane.frnn)).v(dp(&w.rin)).v(256i32).v(d as i32))?;
            self.rnn.launch(k, dp(&w.rin), dp(&w.ry), self.rnn.n_pad(), 1)?;
            k.launch("ink7_rnn_gates_pg", (pg_grid, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.ry)).v(dp(&self.rnn_b)).v(finb_j)
                         .v(dp(&w.state)).v(dp(&w.latent)).v(dp(&w.pg_in)).v(256i32).v(d as i32))?;
            k.proj(&self.pg, dp(&w.pg_in), 0, 0, 1 << 30, 1 << 30, dp(&w.pg_y), 256, 1, 0)?;
            k.launch("ink7_apply_pair_gate", (1, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.latent)).v(dp(&w.pg_y)).v(dp(&self.pg_b))
                         .v(dp(&self.w1)).v(dp(&w.tok)).v(j as i32).v(dp(&w.z)).v(256i32))?;
            k.sync()?;
            let zb = dev.dtoh_sync_copy(&w.z)?;
            let stb = dev.dtoh_sync_copy(&w.state)?;
            markov_z.extend(zb.into_iter().map(bf16_to_f32));
            markov_state.extend(stb.into_iter().map(bf16_to_f32));
        }
        k.sync()?;
        let fin: Vec<f32> = dev.dtoh_sync_copy(&w.finb)?.into_iter().map(bf16_to_f32).collect();
        let d13: Vec<f32> = dev.dtoh_sync_copy(&lane.delta13b)?.into_iter().map(bf16_to_f32).collect();
        let frnn: Vec<f32> = dev.dtoh_sync_copy(&lane.frnn)?.into_iter().map(bf16_to_f32).collect();
        let pivot_logits = dev.dtoh_sync_copy(&w.piv_logits)?;
        Ok(DwarpProbeDump { s16, sd, delta_13: d13, f_rnn: frnn, fin, pivot_logits, markov_z, markov_state })
    }
}

/// Exact host truncated (`top_p`/`top_k`) speculative accept against DWarp's `S`-token shortlist!
/// Zero full-vocab gather needed: `q_j(id) = exp(sub_logit * it - lse_q[j])` if `id in sub_id[j]`, else `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn accept_sparse_trunc_sub(
    c: usize,
    drafts: &[u32],
    supps: &[Vec<(u32, f64)>],
    sub_id: &[i32],
    sub_logit: &[f32],
    s_len: usize,
    lse_q: &[f32],
    t: f32,
    u: &[f64],
    v: f64,
) -> (usize, u32) {
    let it = 1.0f64 / (t as f64);
    let q_of = |j: usize, id: u32| -> f64 {
        let ids = &sub_id[j * s_len..(j + 1) * s_len];
        let lgs = &sub_logit[j * s_len..(j + 1) * s_len];
        for s in 0..s_len {
            if ids[s] == id as i32 {
                return ((lgs[s] as f64) * it - (lse_q[j] as f64)).exp();
            }
        }
        0.0
    };
    let mut a = 0usize;
    while a < c {
        let d = drafts[a];
        if let Some(&(_, p_d)) = supps[a].iter().find(|&&(id, _)| id == d) {
            let q_d = q_of(a, d);
            if !(q_d > 0.0 && u[a] < p_d / q_d) { break; }
            a += 1;
        } else {
            break;
        }
    }
    if a == c {
        let mut ord = supps[c].clone();
        ord.sort_unstable_by_key(|&(id, _)| id);
        let mut acc = 0.0f64;
        for &(id, pr) in &ord {
            acc += pr;
            if v < acc { return (c, id); }
        }
        return (c, ord.last().map_or(0, |&(id, _)| id));
    }
    let mut w: Vec<(u32, f64)> = Vec::with_capacity(supps[a].len());
    let mut s = 0.0f64;
    for &(id, pr) in &supps[a] {
        let rw = (pr - q_of(a, id)).max(0.0);
        if rw > 0.0 {
            w.push((id, rw));
            s += rw;
        }
    }
    if !(s > 0.0) {
        let mut ord = supps[a].clone();
        ord.sort_unstable_by_key(|&(id, _)| id);
        let mut acc = 0.0f64;
        for &(id, pr) in &ord {
            acc += pr;
            if v < acc { return (a, id); }
        }
        return (a, ord.last().map_or(0, |&(id, _)| id));
    }
    w.sort_unstable_by_key(|&(id, _)| id);
    let thresh = v * s;
    let mut acc = 0.0f64;
    for &(id, rw) in &w {
        acc += rw;
        if thresh < acc { return (a, id); }
    }
    (a, w.last().unwrap().0)
}

/// Plausibility gate for DWarp Carry-Over Edit (Item #1): returns true iff the target's emitted
/// correction token `nt` had genuine probability mass `q_acc(nt) >= 0.05` under DWarp's step-`acc`
/// post-Markov shortlist distribution.
/// A/B-verified on 58ca02fe: gating strictly on `q >= 0.05` (rather than unconditional top-8, which
/// passes `q ~ 0.002` stale tails on sharp code distributions) eliminates the stale-tail penalty on
/// AnsiC/Python while preserving the Carry-Over Edit speedup on synonym mismatches in Story/Prose.
pub fn carry_plausible_from_sub(
    sub_id: &[i32],
    sub_logit: &[f32],
    lse_q: f32,
    sl: usize,
    itc: f32,
    nt: u32,
) -> bool {
    let n = sl.min(sub_id.len()).min(sub_logit.len());
    for s in 0..n {
        if sub_id[s] == nt as i32 {
            let nt_lg = sub_logit[s];
            if !nt_lg.is_finite() {
                return false;
            }
            let q_nt = ((nt_lg as f64) * (itc as f64) - (lse_q as f64)).exp();
            return q_nt >= 0.05;
        }
    }
    false
}

/// Confidence vector fed to `Policy::choose` & `Policy::learn` for a DWarp round.
/// - Sampled (`temp > 0`): exact post-Markov `conf` (conditional on `d_1..d_{j-1}`, 100% lossless stopping rule).
/// - Greedy (`temp <= 0`): `max(conf[j], pivot_p[j])` so DWarp's calibrated T=1.0 softmax doesn't
///   underestimate greedy argmax acceptance relative to its directly-trained `pivot_mlp`.
pub fn dwarp_policy_scores(temp: f32, conf: &[f32], pivot_p: &[f32]) -> Vec<f32> {
    if temp > 0.0 || pivot_p.len() < conf.len() {
        return conf.to_vec();
    }
    conf.iter().zip(pivot_p.iter()).map(|(&c, &p)| c.max(p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carry_plausibility_gate_behaves_correctly() {
        let mut ids = vec![0i32; 64];
        let mut lgs = vec![-10.0f32; 64];
        for i in 0..64 {
            ids[i] = 1000 + i as i32;
            lgs[i] = 10.0 - (i as f32) * 0.5;
        }
        // Compute exact lse_q at T=1.0
        let mx = lgs[0] as f64;
        let lse = (mx + lgs.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln()) as f32;

        // Sharp code-like distribution: rank 0 (q~0.39) and rank 3 (q~0.088) >= 0.05 -> plausible
        assert!(carry_plausible_from_sub(&ids, &lgs, lse, 64, 1.0, 1000));
        assert!(carry_plausible_from_sub(&ids, &lgs, lse, 64, 1.0, 1003));
        // Rank 5 (q~0.032 < 0.05) and rank 8 (q~0.007 < 0.05) -> NOT plausible (stale tail cleared to cold!)
        assert!(!carry_plausible_from_sub(&ids, &lgs, lse, 64, 1.0, 1005));
        assert!(!carry_plausible_from_sub(&ids, &lgs, lse, 64, 1.0, 1008));
        // Token completely outside shortlist -> NOT plausible
        assert!(!carry_plausible_from_sub(&ids, &lgs, lse, 64, 1.0, 99999));

        // Flat prose-like distribution where rank 12 still has q = 1/16 = 0.0625 >= 0.05 -> plausible!
        let flat_lgs = vec![0.0f32; 16];
        let flat_lse = (16.0f64).ln() as f32;
        assert!(carry_plausible_from_sub(&ids[..16], &flat_lgs, flat_lse, 16, 1.0, 1012));
    }
}
