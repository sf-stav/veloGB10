//! Unified GPU weight structures and per-rank loader supporting BOTH:
//!   - Primary: `timbuksu/Ling-3.2-Air-NVFP4` (ModelOpt MXFP8 dense/attn/shared + stacked 3D NVFP4 routed experts + BF16)
//!   - Secondary: Stock `inclusionAI/Ling-3.2-air` (block-128×128 E4M3 FP8 + F32 `weight_scale_inv` + BF16)
//!
//! Handles both whole checkpoints (slicing to `Rank` at load) AND presliced shard directories
//! shipped by `ling32::tp::ship` (skipping slice ops for any tensor listed in `gb10_shard.json`).

use super::{dp, KArgs, Ling32Kernels};
use crate::fp4l::pack::{e4m3, Dt};
use crate::ling32::config::{Ling32Config, PackFormat};
use crate::ling32::cpu::split_kv_b_proj;
use crate::ling32::pack::{
    bf16_frag, dequant_fp8_b128, fp8_b128_frag_into, mx8_frag_into, nv4_frag_into, pair_gate_up_tiles,
    slice_byte_cols, ue8m0_to_f32, Ling32Pack,
};
use crate::ling32::tp::shard::{Rank, HEAD_DIM};
use crate::shard_plan::{ShardInfo, SHARD_FILE};
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

/// Unified 2D linear projection weight on GPU.
pub enum LinearWeight {
    Mx8 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        n: usize,
        k: usize,
    },
    Fp8B128 {
        w: CudaSlice<u8>,
        s: CudaSlice<f32>,
        n: usize,
        k: usize,
    },
    Bf16 {
        w: CudaSlice<u16>, // B32 fragment layout
        n: usize,
        k: usize,
    },
}

impl LinearWeight {
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Self::Mx8 { n, k, .. } | Self::Fp8B128 { n, k, .. } | Self::Bf16 { n, k, .. } => (*n, *k),
        }
    }

    pub fn bf16_ptr(&self) -> Option<u64> {
        match self {
            Self::Bf16 { w, .. } => Some(dp(w)),
            _ => None,
        }
    }

    /// Launch `Y[M, N] = X[M, K] @ W[N, K]^T`.
    /// `out_mode`: 0 = BF16, 1 = FP32, 2 = F16, 3 = accumulate into FP32.
    pub fn gemm(
        &self,
        kern: &Ling32Kernels,
        x_f16: u64,
        x_bf16: u64,
        out_bf16: u64,
        out_f32: u64,
        out_f16: u64,
        m: usize,
        out_mode: i32,
    ) -> Result<()> {
        let (n, k) = self.dims();
        let m_tiles = m.div_ceil(16) as u32;
        let (dfmt, darm) = (
            match self {
                Self::Mx8 { .. } => crate::dispatch_assert::FMT_FP8,
                Self::Fp8B128 { .. } => crate::dispatch_assert::FMT_FP8_BLK,
                Self::Bf16 { .. } => crate::dispatch_assert::FMT_BF16,
            },
            if m <= 32 { crate::dispatch_assert::ARM_MMA } else { crate::dispatch_assert::ARM_PREFILL },
        );
        crate::dispatch_assert::record(dfmt, m, darm, 32, "ling32_lin_gemm");
        match self {
            Self::Mx8 { w, s, .. } => {
                let mut a = KArgs::new();
                a.v(dp(w)).v(dp(s)).v(x_f16).v(out_bf16).v(out_f32).v(out_f16)
                    .v(m as i32).v(k as i32).v(n as i32).v(out_mode);
                if m <= 32 && n <= 2560 {
                    kern.launch("ling32_mx8_gemm_w1", (n.div_ceil(16) as u32, m_tiles, 1), (32, 1, 1), 0, &mut a)
                } else {
                    kern.launch("ling32_mx8_gemm", (n.div_ceil(64) as u32, m_tiles, 1), (128, 1, 1), 0, &mut a)
                }
            }
            Self::Fp8B128 { w, s, .. } => {
                let mut a = KArgs::new();
                a.v(dp(w)).v(dp(s)).v(x_f16).v(out_bf16).v(out_f32).v(out_f16)
                    .v(m as i32).v(k as i32).v(n as i32).v(out_mode);
                kern.launch("ling32_fp8_b128_gemm", (n.div_ceil(64) as u32, m_tiles, 1), (128, 1, 1), 0, &mut a)
            }
            Self::Bf16 { w, .. } => {
                let f32_flag = i32::from(out_mode == 1 || out_mode == 3);
                let mut a = KArgs::new();
                a.v(dp(w)).v(x_bf16).v(out_bf16).v(out_f32)
                    .v(m as i32).v(k as i32).v(n as i32).v(f32_flag);
                if m <= 32 && n <= 32 && k >= 512 && k % 32 == 0 {
                    kern.launch("ling32_bf16_gemm_sk", (n.div_ceil(16) as u32, m_tiles, 1), (512, 1, 1), 0, &mut a)
                } else if m <= 32 && n <= 2560 {
                    kern.launch("ling32_bf16_gemm_w1", (n.div_ceil(16) as u32, m_tiles, 1), (32, 1, 1), 0, &mut a)
                } else {
                    kern.launch("ling32_bf16_gemm", (n.div_ceil(64) as u32, m_tiles, 1), (128, 1, 1), 0, &mut a)
                }
            }
        }
    }

    /// Native SM121a W8A8 MXFP8 prefill GEMM (`m >= 32`, `k % 64 == 0`, `n % 16 == 0`); falls back to exact `gemm()`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8(
        &self,
        kern: &Ling32Kernels,
        xc: u64,
        xs: u64,
        x_f16: u64,
        x_bf16: u64,
        out_bf16: u64,
        out_f32: u64,
        out_f16: u64,
        m: usize,
        out_mode: i32,
    ) -> Result<()> {
        if let Self::Mx8 { w, s, n, k } = self {
            if xc != 0 && xs != 0 && m >= 32 && *k % 64 == 0 && *n % 16 == 0 {
                let mut a = KArgs::new();
                a.v(dp(w)).v(dp(s)).v(xc).v(xs).v(out_bf16).v(out_f32).v(out_f16)
                    .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode);
                return kern.launch(
                    "ling32_mx8_w8a8_gemm",
                    (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut a,
                );
            }
        }
        self.gemm(kern, x_f16, x_bf16, out_bf16, out_f32, out_f16, m, out_mode)
    }
}

/// Fused tile-interleaved `gate|up` weight for dense MLPs (L0–1) and shared experts (L2–42).
pub enum SwigluPairWeight {
    Mx8 { w13: CudaSlice<u8>, s13: CudaSlice<u8>, ni: usize, k: usize },
    Fp8B128 { w13: CudaSlice<u8>, sg: CudaSlice<f32>, su: CudaSlice<f32>, ni: usize, k: usize },
}

impl SwigluPairWeight {
    pub fn forward(&self, kern: &Ling32Kernels, x_f16: u64, din_f16: u64, m: usize, limit: f32) -> Result<()> {
        let m_tiles = m.div_ceil(16) as u32;
        match self {
            Self::Mx8 { w13, s13, ni, k } => {
                let mut a = KArgs::new();
                a.v(dp(w13)).v(dp(s13)).v(x_f16).v(din_f16).v(m as i32).v(*k as i32).v(*ni as i32).v(limit);
                if m <= 32 && *ni <= 384 && *k >= 512 && *k % 64 == 0 {
                    kern.launch("ling32_mx8_gu_swiglu_sk", ((*ni).div_ceil(8) as u32, m_tiles, 1), (256, 1, 1), 0, &mut a)
                } else if m <= 32 && *ni <= 512 {
                    kern.launch("ling32_mx8_gu_swiglu_w1", ((*ni).div_ceil(8) as u32, m_tiles, 1), (32, 1, 1), 0, &mut a)
                } else {
                    kern.launch("ling32_mx8_gu_swiglu", ((*ni * 2).div_ceil(64) as u32, m_tiles, 1), (128, 1, 1), 0, &mut a)
                }
            }
            Self::Fp8B128 { w13, sg, su, ni, k } => {
                let grid = ((*ni * 2).div_ceil(64) as u32, m_tiles, 1);
                let mut a = KArgs::new();
                a.v(dp(w13)).v(dp(sg)).v(dp(su)).v(x_f16).v(din_f16).v(m as i32).v(*k as i32).v(*ni as i32).v(limit);
                kern.launch("ling32_fp8_b128_gu_swiglu", grid, (128, 1, 1), 0, &mut a)
            }
        }
    }

    /// Native SM121a W8A8 MXFP8 fused gate|up SwiGLU for wide prefill (`m >= 32`, `k % 64 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_w8a8(
        &self,
        kern: &Ling32Kernels,
        xc: u64,
        xs: u64,
        x_f16: u64,
        din_f16: u64,
        m: usize,
        limit: f32,
    ) -> Result<()> {
        if let Self::Mx8 { w13, s13, ni, k } = self {
            if xc != 0 && xs != 0 && m >= 32 && *k % 64 == 0 {
                let mut a = KArgs::new();
                a.v(dp(w13)).v(dp(s13)).v(xc).v(xs).v(din_f16).v(m as i32).v(*k as i32).v(*ni as i32).v(limit);
                return kern.launch(
                    "ling32_mx8_w8a8_gu_swiglu",
                    (m.div_ceil(64) as u32, (*ni * 2).div_ceil(64) as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut a,
                );
            }
        }
        self.forward(kern, x_f16, din_f16, m, limit)
    }
}

/// Routed MoE experts (512 experts per layer).
pub enum RoutedExpertsWeight {
    /// ModelOpt NVFP4 F128 stacked 3D (inner-width sharded across ranks: all 512 experts, local NI = c1 - c0).
    Nv4 {
        w13: CudaSlice<u8>,
        s13: CudaSlice<u8>,
        gs13: CudaSlice<f32>,
        w2: CudaSlice<u8>,
        s2: CudaSlice<u8>,
        gs2: CudaSlice<f32>,
        ni: usize,
        k: usize,
    },
    /// Stock block-128 FP8 (expert-parallel: owns `[e0, e1)` with full `NI = 768`, zero split of 128x128 blocks).
    Fp8B128Ep {
        w13: CudaSlice<u8>,
        sg: CudaSlice<f32>,
        su: CudaSlice<f32>,
        w2: CudaSlice<u8>,
        s2: CudaSlice<f32>,
        e0: usize,
        e1: usize,
        ni: usize,
        k: usize,
    },
}

/// Fused 5-projection KDA input `(q, k, v, f, g)` when all 5 are MXFP8 (`F8_E4M3` + `UE8M0`),
/// else 5 separate `LinearWeight`s (Stock FP8-b128 or mixed). Zero extra VRAM, 5x fewer launches,
/// and reads `norm_f16` 1x instead of 5x.
pub enum KdaQkvfg {
    FusedMx8 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        kda_c: usize,
        k: usize,
    },
    Separate {
        q_proj: LinearWeight,
        k_proj: LinearWeight,
        v_proj: LinearWeight,
        f_proj: LinearWeight,
        g_proj: LinearWeight,
    },
}

impl KdaQkvfg {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kern: &Ling32Kernels,
        x_f16: u64,
        x_bf16: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        out_f: u64,
        out_g: u64,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::FusedMx8 { w, s, kda_c, k } => {
                let n = 5 * *kda_c;
                let m_tiles = m.div_ceil(16) as u32;
                let mut a = KArgs::new();
                a.v(dp(w)).v(dp(s)).v(x_f16)
                    .v(out_q).v(out_k).v(out_v).v(out_f).v(out_g)
                    .v(m as i32).v(*k as i32).v(*kda_c as i32);
                if m <= 32 && n <= 5120 {
                    kern.launch("ling32_mx8_kda5_gemm_w1", (n.div_ceil(16) as u32, m_tiles, 1), (32, 1, 1), 0, &mut a)
                } else {
                    kern.launch("ling32_mx8_kda5_gemm", (n.div_ceil(64) as u32, m_tiles, 1), (128, 1, 1), 0, &mut a)
                }
            }
            Self::Separate { q_proj, k_proj, v_proj, f_proj, g_proj } => {
                q_proj.gemm(kern, x_f16, x_bf16, out_q, 0, 0, m, 0)?;
                k_proj.gemm(kern, x_f16, x_bf16, out_k, 0, 0, m, 0)?;
                v_proj.gemm(kern, x_f16, x_bf16, out_v, 0, 0, m, 0)?;
                f_proj.gemm(kern, x_f16, x_bf16, out_f, 0, 0, m, 0)?;
                g_proj.gemm(kern, x_f16, x_bf16, out_g, 0, 0, m, 0)
            }
        }
    }

    /// Native SM121a W8A8 MXFP8 fused 5-proj KDA input GEMM for wide prefill (`m >= 32`, `k % 64 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_w8a8(
        &self,
        kern: &Ling32Kernels,
        xc: u64,
        xs: u64,
        x_f16: u64,
        x_bf16: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        out_f: u64,
        out_g: u64,
        m: usize,
    ) -> Result<()> {
        if let Self::FusedMx8 { w, s, kda_c, k } = self {
            if xc != 0 && xs != 0 && m >= 32 && *k % 64 == 0 {
                let n = 5 * *kda_c;
                let mut a = KArgs::new();
                a.v(dp(w)).v(dp(s)).v(xc).v(xs)
                    .v(out_q).v(out_k).v(out_v).v(out_f).v(out_g)
                    .v(m as i32).v(*k as i32).v(*kda_c as i32);
                return kern.launch(
                    "ling32_mx8_w8a8_kda5_gemm",
                    (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut a,
                );
            }
        }
        self.forward(kern, x_f16, x_bf16, out_q, out_k, out_v, out_f, out_g, m)
    }
}

pub struct KdaWeights {
    pub qkvfg: KdaQkvfg,
    pub o_proj: LinearWeight,
    pub b_proj: LinearWeight,
    pub q_conv1d: CudaSlice<u16>, // [H_local*128, 4] BF16
    pub k_conv1d: CudaSlice<u16>,
    pub v_conv1d: CudaSlice<u16>,
    pub a_log: CudaSlice<f32>,    // [H_local]
    pub dt_bias: CudaSlice<f32>,  // [H_local*128]
    pub o_norm: CudaSlice<u16>,   // [128] BF16
}

pub struct MlaWeights {
    pub q_proj: LinearWeight,
    pub kv_a_proj: LinearWeight,
    pub kv_a_norm: CudaSlice<u16>, // [512] BF16
    pub w_uk: CudaSlice<u16>,      // [H_local, 128, 512] BF16 (for absorbed decode!)
    pub w_uv: CudaSlice<u16>,      // [H_local, 128, 512] BF16
    pub g_proj: Option<LinearWeight>,
    pub dense: LinearWeight,
}

pub enum AttnWeights {
    Kda(KdaWeights),
    Mla(MlaWeights),
}

pub enum MlpWeights {
    Dense {
        gu: SwigluPairWeight,
        down: LinearWeight,
        swiglu_limit: f32,
    },
    Moe {
        router_w: CudaSlice<u16>,        // [512, 2560] BF16
        expert_bias: CudaSlice<f32>,     // [512] F32
        routed: RoutedExpertsWeight,
        shared: Option<(SwigluPairWeight, LinearWeight)>,
        expert_limit: f32,
        shared_limit: f32,
    },
}

pub struct LayerWeights {
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub attn: AttnWeights,
    pub mlp: MlpWeights,
}

pub struct MtpWeights {
    pub enorm: CudaSlice<u16>,
    pub hnorm: CudaSlice<u16>,
    pub eh_proj: LinearWeight,
    pub eh_proj_mx8: Option<LinearWeight>,
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub final_norm: CudaSlice<u16>,
    pub attn: MlaWeights,
    pub mlp: MlpWeights,
}

/// On-load NVFP4 quantized `lm_head` (`M = 1` fast draft LM head for Layer-42 MTP only).
pub struct Nv4LmHead {
    pub w: CudaSlice<u8>,
    pub s: CudaSlice<u8>,
    pub gs: f32,
    pub n: usize,
    pub k: usize,
}

impl Nv4LmHead {
    pub fn gemm_m1(&self, kern: &Ling32Kernels, x_f16: u64, out_f32: u64) -> Result<()> {
        let mut a = KArgs::new();
        a.v(dp(&self.w))
            .v(dp(&self.s))
            .v(self.gs)
            .v(x_f16)
            .v(out_f32)
            .v(self.k as i32)
            .v(self.n as i32);
        kern.launch("ling32_nv4_lm_head_m1", (self.n.div_ceil(64) as u32, 1, 1), (128, 1, 1), 0, &mut a)
    }
}

pub struct ModelWeights {
    pub embed: CudaSlice<u16>, // [vocab, 2560] BF16
    pub norm: CudaSlice<u16>,  // [2560] BF16
    pub lm_head: LinearWeight, // [vn, 2560] BF16 B32
    /// On-load MXFP8 quantized `lm_head` + exact per-row L2 error `||W_bf16[i] - W_mx8[i]||_2`
    /// powering Certified Lazy LM Head (100% bit-exact greedy argmax).
    pub lm_head_mx8: Option<LinearWeight>,
    pub lm_head_err: Option<CudaSlice<f32>>,
    /// On-load NVFP4 quantized `lm_head` (~2x less DRAM than MXFP8) used exclusively for MTP drafting.
    pub lm_head_nv4: Option<Nv4LmHead>,
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpWeights>,
    pub device_bytes: u64,
}

#[inline]
fn f32_to_e4m3_host(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs();
    if a >= 448.0 {
        return sign | 0x7E;
    }
    if a == 0.0 || !a.is_finite() {
        return sign;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp < -6 {
        let code = (a * 512.0).round() as u8;
        return sign | code.min(0x08);
    }
    let mant = bits & 0x007F_FFFF;
    let m_rnd = (mant + 0x0008_0000) >> 20;
    let (e_b, m) = if m_rnd >= 8 {
        ((exp + 8) as u32, 0u32)
    } else {
        ((exp + 7) as u32, m_rnd)
    };
    let mag = ((e_b << 3) | m).min(0x7E) as u8;
    sign | mag
}

#[inline]
fn f32_to_e2m1_nibble(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x08u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = if a <= 0.25 {
        return 0;
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Multi-threaded on-load quantization of BF16 row-major `[n, k]` (`n % 16 == 0, k % 128 == 0`)
/// to SM121a NVFP4 F128 fragment layout `(wf, sf, gs)` for 2x faster MTP draft LM head.
pub fn quantize_bf16_to_nv4(bf16_bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert!(n % 16 == 0 && k % 128 == 0 && bf16_bits.len() == n * k);
    let mut global_absmax = 0.0f32;
    for &b in bf16_bits {
        let v = half::bf16::from_bits(b).to_f32().abs();
        if v > global_absmax {
            global_absmax = v;
        }
    }
    let gs = (global_absmax / (6.0 * 448.0)).max(1e-6);
    let k2 = k / 2;
    let k16 = k / 16;
    let mut codes = vec![0u8; n * k2];
    let mut scales = vec![0u8; n * k16];

    let n_threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16).max(1);
    let chunk_rows = n.div_ceil(n_threads).div_ceil(16) * 16;
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n {
            let nr = (n - r0).min(chunk_rows);
            let (c_part, c_next) = c_rest.split_at_mut(nr * k2);
            let (s_part, s_next) = s_rest.split_at_mut(nr * k16);
            c_rest = c_next;
            s_rest = s_next;
            let src_part = &bf16_bits[r0 * k..(r0 + nr) * k];
            s.spawn(move || {
                for r in 0..nr {
                    let row = &src_part[r * k..(r + 1) * k];
                    let crow = &mut c_part[r * k2..(r + 1) * k2];
                    let srow = &mut s_part[r * k16..(r + 1) * k16];
                    for g in 0..k16 {
                        let base = g * 16;
                        let mut vals = [0.0f32; 16];
                        let mut amax = 0.0f32;
                        for j in 0..16 {
                            let v = half::bf16::from_bits(row[base + j]).to_f32();
                            vals[j] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let raw_sc = amax / (6.0 * gs);
                        let sc_b = f32_to_e4m3_host(raw_sc);
                        srow[g] = sc_b;
                        let sc_eff = e4m3(sc_b) * gs;
                        let inv = if sc_eff > 0.0 { 1.0 / sc_eff } else { 0.0 };
                        let cbase = g * 8;
                        for j in 0..8 {
                            let lo = f32_to_e2m1_nibble(vals[2 * j] * inv);
                            let hi = f32_to_e2m1_nibble(vals[2 * j + 1] * inv);
                            crow[cbase + j] = lo | (hi << 4);
                        }
                    }
                }
            });
            r0 += nr;
        }
    });

    let mut wf = vec![0u8; n * k2];
    let mut sf = vec![0u8; n * k16];
    nv4_frag_into(&codes, &scales, n, k, &mut wf, &mut sf);
    (wf, sf, gs)
}

/// Multi-threaded on-load quantization of BF16 row-major `[n, k]` (`n % 16 == 0, k % 32 == 0`)
/// to SM121a MXFP8 fragment layout `(wf, sf)` plus exact per-row L2 error `||W_bf16[r] - W_mx8[r]||_2`.
pub fn quantize_bf16_to_mx8_with_err(bf16_bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    assert!(n % 16 == 0 && k % 32 == 0 && bf16_bits.len() == n * k);
    let k32 = k / 32;
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0u8; n * k32];
    let mut row_err = vec![0.0f32; n];

    let n_threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16).max(1);
    let chunk_rows = n.div_ceil(n_threads).div_ceil(16) * 16;
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        let mut e_rest = row_err.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n {
            let nr = (n - r0).min(chunk_rows);
            let (c_part, c_next) = c_rest.split_at_mut(nr * k);
            let (s_part, s_next) = s_rest.split_at_mut(nr * k32);
            let (e_part, e_next) = e_rest.split_at_mut(nr);
            c_rest = c_next;
            s_rest = s_next;
            e_rest = e_next;
            let src_part = &bf16_bits[r0 * k..(r0 + nr) * k];
            s.spawn(move || {
                for r in 0..nr {
                    let row = &src_part[r * k..(r + 1) * k];
                    let crow = &mut c_part[r * k..(r + 1) * k];
                    let srow = &mut s_part[r * k32..(r + 1) * k32];
                    let mut err_sq = 0.0f64;
                    for g in 0..k32 {
                        let base = g * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            let v = f32::from_bits((row[base + j] as u32) << 16);
                            vals[j] = v;
                            let av = v.abs();
                            if av > amax { amax = av; }
                        }
                        if amax == 0.0 {
                            srow[g] = 127;
                            continue;
                        }
                        let ratio = amax * (1.0f32 / 448.0f32);
                        let rb = ratio.to_bits();
                        let mut e = ((rb >> 23) & 0xFF) as i32;
                        if (rb & 0x007F_FFFF) != 0 { e += 1; }
                        let sb = e.clamp(1, 254) as u8;
                        srow[g] = sb;
                        let sc = ue8m0_to_f32(sb);
                        let inv_sc = 1.0f32 / sc;
                        for j in 0..32 {
                            let c = f32_to_e4m3_host(vals[j] * inv_sc);
                            crow[base + j] = c;
                            let deq = e4m3(c) * sc;
                            let diff = (vals[j] - deq) as f64;
                            err_sq += diff * diff;
                        }
                    }
                    e_part[r] = err_sq.sqrt() as f32;
                }
            });
            r0 += nr;
        }
    });

    let mut wf = vec![0u8; n * k];
    let mut sf = vec![0u8; n * k32];
    mx8_frag_into(&codes, &scales, n, k, &mut wf, &mut sf);
    (wf, sf, row_err)
}

// =============================================================================
// Slice-aware tensor loader helpers
// =============================================================================

struct Loader<'a> {
    pack: &'a Ling32Pack,
    dev: &'a Arc<CudaDevice>,
    rank: Rank,
    presliced: HashSet<String>,
    bytes: u64,
}

impl<'a> Loader<'a> {
    fn is_presliced(&self, name: &str) -> bool {
        self.presliced.contains(name)
    }

    fn upload_u8(&mut self, v: &[u8]) -> Result<CudaSlice<u8>> {
        self.bytes += v.len() as u64;
        Ok(self.dev.htod_sync_copy(v)?)
    }
    fn upload_u16(&mut self, v: &[u16]) -> Result<CudaSlice<u16>> {
        self.bytes += (v.len() * 2) as u64;
        Ok(self.dev.htod_sync_copy(v)?)
    }
    fn upload_f32(&mut self, v: &[f32]) -> Result<CudaSlice<f32>> {
        self.bytes += (v.len() * 4) as u64;
        Ok(self.dev.htod_sync_copy(v)?)
    }

    fn load_bf16_1d_slice(&mut self, name: &str, r0: usize, r1: usize, row_elems: usize) -> Result<CudaSlice<u16>> {
        let v = self.pack.read_bf16_u16(name)?;
        if self.is_presliced(name) || (r0 == 0 && r1 * row_elems == v.len()) {
            self.upload_u16(&v)
        } else {
            self.upload_u16(&v[r0 * row_elems..r1 * row_elems])
        }
    }

    fn load_f32_1d_slice(&mut self, name: &str, r0: usize, r1: usize) -> Result<CudaSlice<f32>> {
        let v = self.pack.read_f32(name)?;
        if self.is_presliced(name) || (r0 == 0 && r1 == v.len()) {
            self.upload_f32(&v)
        } else {
            self.upload_f32(&v[r0..r1])
        }
    }

    /// Load a 2D linear projection with optional row slice `[r0, r1)` OR column slice `[c0, c1)`.
    fn load_linear(
        &mut self,
        prefix: &str,
        row_slice: Option<(usize, usize)>,
        col_slice: Option<(usize, usize)>,
    ) -> Result<LinearWeight> {
        let wname = format!("{prefix}.weight");
        let wr = self.pack.st.get(&wname)?;
        ensure!(wr.shape.len() == 2, "{wname}: expected 2D");
        let (full_n, full_k) = (wr.shape[0], wr.shape[1]);
        let pre = self.is_presliced(&wname);
        let (r0, r1) = if pre { (0, full_n) } else { row_slice.unwrap_or((0, full_n)) };
        let (c0, c1) = if pre { (0, full_k) } else { col_slice.unwrap_or((0, full_k)) };
        let (n, k) = (r1 - r0, c1 - c0);

        match wr.dtype {
            Dt::Bf16 | Dt::F16 | Dt::F32 => {
                let raw = self.pack.read_bf16_u16(&wname)?;
                let sliced: Vec<u16> = if r0 == 0 && r1 == full_n && c0 == 0 && c1 == full_k {
                    raw
                } else {
                    let mut out = Vec::with_capacity(n * k);
                    for row in r0..r1 {
                        out.extend_from_slice(&raw[row * full_k + c0..row * full_k + c1]);
                    }
                    out
                };
                let frag = bf16_frag(&sliced, n, k);
                let wd = self.upload_u16(&frag)?;
                Ok(LinearWeight::Bf16 { w: wd, n, k })
            }
            Dt::F8e4m3 => {
                let s_mx = format!("{prefix}.weight_scale");
                let s_inv = format!("{prefix}.weight_scale_inv");
                let w_raw = if r0 == 0 && r1 == full_n && c0 == 0 && c1 == full_k {
                    self.pack.st.raw(&wname)?
                } else if c0 == 0 && c1 == full_k {
                    self.pack.st.raw_range(&wname, (r0 * full_k) as u64, (r1 * full_k) as u64)?
                } else {
                    let rows_raw = self.pack.st.raw_range(&wname, (r0 * full_k) as u64, (r1 * full_k) as u64)?;
                    slice_byte_cols(&rows_raw, n, full_k, c0, c1)
                };

                if self.pack.st.has(&s_mx) {
                    let sp = self.is_presliced(&s_mx);
                    let s_all = self.pack.st.raw(&s_mx)?;
                    let sr_full_k = full_k / 32;
                    let s_raw = if sp || (r0 == 0 && r1 == full_n && c0 == 0 && c1 == full_k) {
                        s_all
                    } else {
                        let sub = &s_all[r0 * sr_full_k..r1 * sr_full_k];
                        slice_byte_cols(sub, n, sr_full_k, c0 / 32, c1 / 32)
                    };
                    let (mut wf, mut sf) = (vec![0u8; n * k], vec![0u8; n * (k / 32)]);
                    mx8_frag_into(&w_raw, &s_raw, n, k, &mut wf, &mut sf);
                    Ok(LinearWeight::Mx8 { w: self.upload_u8(&wf)?, s: self.upload_u8(&sf)?, n, k })
                } else if self.pack.st.has(&s_inv) {
                    let sp = self.is_presliced(&s_inv);
                    let s_all = self.pack.read_f32(&s_inv)?;
                    let sk_full = full_k.div_ceil(128);
                    let s_sliced = if sp || (r0 == 0 && r1 == full_n && c0 == 0 && c1 == full_k) {
                        s_all
                    } else if r0 % 128 == 0 && n % 128 == 0 && c0 % 128 == 0 && k % 128 == 0 {
                        let mut out = Vec::with_capacity((n / 128) * (k / 128));
                        for br in (r0 / 128)..(r1 / 128) {
                            for bc in (c0 / 128)..(c1 / 128) {
                                out.push(s_all[br * sk_full + bc]);
                            }
                        }
                        out
                    } else {
                        // Uneven TP3/TP6 head boundary on q_proj: dequantize to BF16 cleanly (zero precision loss!)
                        let deq = dequant_fp8_b128(&self.pack.st.raw(&wname)?, &s_all, full_n, full_k, [128, 128])?;
                        let mut bf = Vec::with_capacity(n * k);
                        for row in r0..r1 {
                            for col in c0..c1 {
                                bf.push(half::bf16::from_f32(deq[row * full_k + col]).to_bits());
                            }
                        }
                        let frag = bf16_frag(&bf, n, k);
                        return Ok(LinearWeight::Bf16 { w: self.upload_u16(&frag)?, n, k });
                    };
                    let mut wf = vec![0u8; n * k];
                    fp8_b128_frag_into(&w_raw, n, k, &mut wf);
                    Ok(LinearWeight::Fp8B128 { w: self.upload_u8(&wf)?, s: self.upload_f32(&s_sliced)?, n, k })
                } else {
                    bail!("ling32 weights: FP8 {wname} missing scale tensor")
                }
            }
            other => bail!("ling32 weights: unsupported dtype {other:?} for {wname}"),
        }
    }

    /// Load paired `gate_proj` + `up_proj` into fused tile-interleaved `SwigluPairWeight`.
    fn load_swiglu_pair(&mut self, gate_prefix: &str, up_prefix: &str, r0: usize, r1: usize) -> Result<SwigluPairWeight> {
        let gw_name = format!("{gate_prefix}.weight");
        let uw_name = format!("{up_prefix}.weight");
        let wr = self.pack.st.get(&gw_name)?;
        let (full_n, k) = (wr.shape[0], wr.shape[1]);
        let pre = self.is_presliced(&gw_name);
        let (a, b) = if pre { (0, full_n) } else { (r0, r1) };
        let ni = b - a;
        let gw = self.pack.st.raw_range(&gw_name, (a * k) as u64, (b * k) as u64)?;
        let uw = self.pack.st.raw_range(&uw_name, (a * k) as u64, (b * k) as u64)?;
        let paired_w = pair_gate_up_tiles(&gw, &uw, ni, k);

        let gs_mx = format!("{gate_prefix}.weight_scale");
        if self.pack.st.has(&gs_mx) {
            let us_mx = format!("{up_prefix}.weight_scale");
            let k32 = k / 32;
            let gs = self.pack.st.raw_range(&gs_mx, (a * k32) as u64, (b * k32) as u64)?;
            let us = self.pack.st.raw_range(&us_mx, (a * k32) as u64, (b * k32) as u64)?;
            let paired_s = pair_gate_up_tiles(&gs, &us, ni, k32);
            let (mut wf, mut sf) = (vec![0u8; 2 * ni * k], vec![0u8; 2 * ni * k32]);
            mx8_frag_into(&paired_w, &paired_s, 2 * ni, k, &mut wf, &mut sf);
            Ok(SwigluPairWeight::Mx8 { w13: self.upload_u8(&wf)?, s13: self.upload_u8(&sf)?, ni, k })
        } else {
            let gs_inv = format!("{gate_prefix}.weight_scale_inv");
            let us_inv = format!("{up_prefix}.weight_scale_inv");
            let g_all = self.pack.read_f32(&gs_inv)?;
            let u_all = self.pack.read_f32(&us_inv)?;
            let sk = k.div_ceil(128);
            let (sg, su) = if self.is_presliced(&gs_inv) || (a == 0 && b == full_n) {
                (g_all, u_all)
            } else {
                (g_all[(a / 128) * sk..(b / 128) * sk].to_vec(), u_all[(a / 128) * sk..(b / 128) * sk].to_vec())
            };
            let mut wf = vec![0u8; 2 * ni * k];
            fp8_b128_frag_into(&paired_w, 2 * ni, k, &mut wf);
            Ok(SwigluPairWeight::Fp8B128 {
                w13: self.upload_u8(&wf)?,
                sg: self.upload_f32(&sg)?,
                su: self.upload_f32(&su)?,
                ni,
                k,
            })
        }
    }

    /// Load `kv_b_proj` as host-split BF16 `(w_uk [H_local, 128, 512], w_uv [H_local, 128, 512])` for absorbed MLA.
    fn load_mla_kv_b(&mut self, prefix: &str, cfg: &Ling32Config) -> Result<(CudaSlice<u16>, CudaSlice<u16>)> {
        let wname = format!("{prefix}.weight");
        let wr = self.pack.st.get(&wname)?;
        let (full_n, kv_lora) = (wr.shape[0], wr.shape[1]);
        let head_rows = cfg.qk_nope_head_dim + cfg.v_head_dim; // 256
        let pre = self.is_presliced(&wname);
        let (r0, r1) = if pre {
            (0, full_n)
        } else {
            (self.rank.h0 * head_rows, (self.rank.h0 + self.rank.nh) * head_rows)
        };
        let bf_slice: Vec<u16> = match wr.dtype {
            Dt::Bf16 | Dt::F16 | Dt::F32 => {
                let all = self.pack.read_bf16_u16(&wname)?;
                all[r0 * kv_lora..r1 * kv_lora].to_vec()
            }
            Dt::F8e4m3 => {
                // Stock FP8: dequantize kv_b_proj to BF16 once at load for exact absorbed MLA (only ~2 MB/layer/rank!)
                let (all_f32, _, _) = self.pack.read_linear_f32(prefix)?;
                all_f32[r0 * kv_lora..r1 * kv_lora]
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect()
            }
            other => bail!("kv_b_proj unexpected dtype {other:?}"),
        };
        let (uk, uv) = split_kv_b_proj(&bf_slice, self.rank.nh, cfg.qk_nope_head_dim, cfg.v_head_dim, kv_lora);
        Ok((self.upload_u16(&uk)?, self.upload_u16(&uv)?))
    }

    fn load_routed_experts(&mut self, layer: usize, cfg: &Ling32Config) -> Result<RoutedExpertsWeight> {
        let d = cfg.hidden_size;
        match cfg.pack_format {
            PackFormat::ModelOptMixed => {
                let g_base = format!("model.layers.{layer}.mlp.experts.gate_proj");
                let u_base = format!("model.layers.{layer}.mlp.experts.up_proj");
                let d_base = format!("model.layers.{layer}.mlp.experts.down_proj");
                let gw_name = format!("{g_base}.weight");
                let gwr = self.pack.st.get(&gw_name)?;
                let (e_cnt, full_ni, k2) = (gwr.shape[0], gwr.shape[1], gwr.shape[2]);
                let pre = self.is_presliced(&gw_name);
                let (c0, c1) = if pre { (0, full_ni) } else { (self.rank.c0, self.rank.c1) };
                let ni = c1 - c0;
                let k = k2 * 2;
                let k16 = k / 16;

                let gw_all = self.pack.st.raw(&gw_name)?;
                let uw_all = self.pack.st.raw(&format!("{u_base}.weight"))?;
                let gs_all = self.pack.st.raw(&format!("{g_base}.weight_scale"))?;
                let us_all = self.pack.st.raw(&format!("{u_base}.weight_scale"))?;
                let gs2_raw = self.pack.read_f32(&format!("{g_base}.weight_scale_2"))?;
                let gs13_vec: Vec<f32> = if gs2_raw.len() == 1 { vec![gs2_raw[0]; e_cnt] } else { gs2_raw };

                let mut w13_all = vec![0u8; e_cnt * (2 * ni) * k2];
                let mut s13_all = vec![0u8; e_cnt * (2 * ni) * k16];
                for e in 0..e_cnt {
                    let g_off = (e * full_ni + c0) * k2;
                    let gs_off = (e * full_ni + c0) * k16;
                    let pw = pair_gate_up_tiles(&gw_all[g_off..g_off + ni * k2], &uw_all[g_off..g_off + ni * k2], ni, k2);
                    let ps = pair_gate_up_tiles(&gs_all[gs_off..gs_off + ni * k16], &us_all[gs_off..gs_off + ni * k16], ni, k16);
                    let dst_w = &mut w13_all[e * 2 * ni * k2..(e + 1) * 2 * ni * k2];
                    let dst_s = &mut s13_all[e * 2 * ni * k16..(e + 1) * 2 * ni * k16];
                    nv4_frag_into(&pw, &ps, 2 * ni, k, dst_w, dst_s);
                }

                let dw_name = format!("{d_base}.weight");
                let dwr = self.pack.st.get(&dw_name)?;
                let (d_full_k2, d_pre) = (dwr.shape[2], self.is_presliced(&dw_name));
                let dw_all = self.pack.st.raw(&dw_name)?;
                let ds_all = self.pack.st.raw(&format!("{d_base}.weight_scale"))?;
                let ds2_raw = self.pack.read_f32(&format!("{d_base}.weight_scale_2"))?;
                let gs2_vec: Vec<f32> = if ds2_raw.len() == 1 { vec![ds2_raw[0]; e_cnt] } else { ds2_raw };

                let mut w2_all = vec![0u8; e_cnt * d * (ni / 2)];
                let mut s2_all = vec![0u8; e_cnt * d * (ni / 16)];
                for e in 0..e_cnt {
                    let ew = &dw_all[e * d * d_full_k2..(e + 1) * d * d_full_k2];
                    let es = &ds_all[e * d * (d_full_k2 / 8)..(e + 1) * d * (d_full_k2 / 8)];
                    let cw = if d_pre || (c0 == 0 && c1 == d_full_k2 * 2) {
                        ew.to_vec()
                    } else {
                        slice_byte_cols(ew, d, d_full_k2, c0 / 2, c1 / 2)
                    };
                    let cs = if d_pre || (c0 == 0 && c1 == d_full_k2 * 2) {
                        es.to_vec()
                    } else {
                        slice_byte_cols(es, d, d_full_k2 / 8, c0 / 16, c1 / 16)
                    };
                    let dst_w = &mut w2_all[e * d * (ni / 2)..(e + 1) * d * (ni / 2)];
                    let dst_s = &mut s2_all[e * d * (ni / 16)..(e + 1) * d * (ni / 16)];
                    nv4_frag_into(&cw, &cs, d, ni, dst_w, dst_s);
                }

                Ok(RoutedExpertsWeight::Nv4 {
                    w13: self.upload_u8(&w13_all)?,
                    s13: self.upload_u8(&s13_all)?,
                    gs13: self.upload_f32(&gs13_vec)?,
                    w2: self.upload_u8(&w2_all)?,
                    s2: self.upload_u8(&s2_all)?,
                    gs2: self.upload_f32(&gs2_vec)?,
                    ni,
                    k,
                })
            }
            PackFormat::StockFp8B128 => {
                let (e0, e1) = (self.rank.e0, self.rank.e1);
                let el = e1 - e0;
                let ni = cfg.moe_intermediate_size;
                let kb_in = d / 128;
                let nb_g = ni.div_ceil(128);
                let kb_dn = ni / 128;
                let nb_d = d.div_ceil(128);

                let mut w13_all = vec![0u8; el * (2 * ni) * d];
                let mut sg_all = vec![0.0f32; el * nb_g * kb_in];
                let mut su_all = vec![0.0f32; el * nb_g * kb_in];
                let mut w2_all = vec![0u8; el * d * ni];
                let mut s2_all = vec![0.0f32; el * nb_d * kb_dn];

                for (li, e) in (e0..e1).enumerate() {
                    let gp = format!("model.layers.{layer}.mlp.experts.{e}.gate_proj");
                    let up = format!("model.layers.{layer}.mlp.experts.{e}.up_proj");
                    let dp_s = format!("model.layers.{layer}.mlp.experts.{e}.down_proj");
                    let gw = self.pack.st.raw(&format!("{gp}.weight"))?;
                    let uw = self.pack.st.raw(&format!("{up}.weight"))?;
                    let pw = pair_gate_up_tiles(&gw, &uw, ni, d);
                    fp8_b128_frag_into(&pw, 2 * ni, d, &mut w13_all[li * 2 * ni * d..(li + 1) * 2 * ni * d]);
                    let sg = self.pack.read_f32(&format!("{gp}.weight_scale_inv"))?;
                    let su = self.pack.read_f32(&format!("{up}.weight_scale_inv"))?;
                    sg_all[li * nb_g * kb_in..(li + 1) * nb_g * kb_in].copy_from_slice(&sg);
                    su_all[li * nb_g * kb_in..(li + 1) * nb_g * kb_in].copy_from_slice(&su);

                    let dw = self.pack.st.raw(&format!("{dp_s}.weight"))?;
                    fp8_b128_frag_into(&dw, d, ni, &mut w2_all[li * d * ni..(li + 1) * d * ni]);
                    let s2 = self.pack.read_f32(&format!("{dp_s}.weight_scale_inv"))?;
                    s2_all[li * nb_d * kb_dn..(li + 1) * nb_d * kb_dn].copy_from_slice(&s2);
                }
                Ok(RoutedExpertsWeight::Fp8B128Ep {
                    w13: self.upload_u8(&w13_all)?,
                    sg: self.upload_f32(&sg_all)?,
                    su: self.upload_f32(&su_all)?,
                    w2: self.upload_u8(&w2_all)?,
                    s2: self.upload_f32(&s2_all)?,
                    e0,
                    e1,
                    ni,
                    k: d,
                })
            }
        }
    }

    fn load_mla(&mut self, l: usize, cfg: &Ling32Config) -> Result<MlaWeights> {
        let p = format!("model.layers.{l}.attention");
        let qk_hd = cfg.qk_head_dim();
        let q_proj = self.load_linear(&format!("{p}.q_proj"), Some((self.rank.h0 * qk_hd, (self.rank.h0 + self.rank.nh) * qk_hd)), None)?;
        let kv_a_proj = self.load_linear(&format!("{p}.kv_a_proj_with_mqa"), None, None)?;
        let kv_a_norm = self.load_bf16_1d_slice(&format!("{p}.kv_a_layernorm.weight"), 0, cfg.kv_lora_rank, 1)?;
        let (w_uk, w_uv) = self.load_mla_kv_b(&format!("{p}.kv_b_proj"), cfg)?;
        let g_proj = if cfg.head_wise_attn_gate && self.pack.st.has(&format!("{p}.g_proj.weight")) {
            Some(self.load_linear(&format!("{p}.g_proj"), Some((self.rank.h0, self.rank.h0 + self.rank.nh)), None)?)
        } else {
            None
        };
        let dense = self.load_linear(&format!("{p}.dense"), None, Some((self.rank.h0 * HEAD_DIM, (self.rank.h0 + self.rank.nh) * HEAD_DIM)))?;
        Ok(MlaWeights { q_proj, kv_a_proj, kv_a_norm, w_uk, w_uv, g_proj, dense })
    }

    fn load_kda(&mut self, l: usize) -> Result<KdaWeights> {
        let p = format!("model.layers.{l}.attention");
        let (c0, c1) = (self.rank.h0 * HEAD_DIM, (self.rank.h0 + self.rank.nh) * HEAD_DIM);
        let kda_c = c1 - c0;
        let names = ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"];
        let all_mx8 = kda_c % 16 == 0
            && names.iter().all(|nm| {
                let wn = format!("{p}.{nm}.weight");
                let sn = format!("{p}.{nm}.weight_scale");
                self.pack.st.get(&wn).ok().is_some_and(|r| r.dtype == Dt::F8e4m3) && self.pack.st.has(&sn)
            });
        let qkvfg = if all_mx8 {
            let wr0 = self.pack.st.get(&format!("{p}.q_proj.weight"))?;
            let (full_n, full_k) = (wr0.shape[0], wr0.shape[1]);
            let k32 = full_k / 32;
            let mut wf_all = vec![0u8; 5 * kda_c * full_k];
            let mut sf_all = vec![0u8; 5 * kda_c * k32];
            for (si, nm) in names.iter().enumerate() {
                let wn = format!("{p}.{nm}.weight");
                let sn = format!("{p}.{nm}.weight_scale");
                let pre = self.is_presliced(&wn);
                let (r0, r1) = if pre { (0, full_n) } else { (c0, c1) };
                ensure!(r1 - r0 == kda_c, "kda5 {wn}: row slice {} != {kda_c}", r1 - r0);
                let w_raw = if r0 == 0 && r1 == full_n {
                    self.pack.st.raw(&wn)?
                } else {
                    self.pack.st.raw_range(&wn, (r0 * full_k) as u64, (r1 * full_k) as u64)?
                };
                let sp = self.is_presliced(&sn);
                let s_all = self.pack.st.raw(&sn)?;
                let s_raw = if sp || (r0 == 0 && r1 == full_n) {
                    &s_all[..]
                } else {
                    &s_all[r0 * k32..r1 * k32]
                };
                mx8_frag_into(
                    &w_raw,
                    s_raw,
                    kda_c,
                    full_k,
                    &mut wf_all[si * kda_c * full_k..(si + 1) * kda_c * full_k],
                    &mut sf_all[si * kda_c * k32..(si + 1) * kda_c * k32],
                );
            }
            KdaQkvfg::FusedMx8 {
                w: self.upload_u8(&wf_all)?,
                s: self.upload_u8(&sf_all)?,
                kda_c,
                k: full_k,
            }
        } else {
            let q_proj = self.load_linear(&format!("{p}.q_proj"), Some((c0, c1)), None)?;
            let k_proj = self.load_linear(&format!("{p}.k_proj"), Some((c0, c1)), None)?;
            let v_proj = self.load_linear(&format!("{p}.v_proj"), Some((c0, c1)), None)?;
            let f_proj = self.load_linear(&format!("{p}.f_proj"), Some((c0, c1)), None)?;
            let g_proj = self.load_linear(&format!("{p}.g_proj"), Some((c0, c1)), None)?;
            KdaQkvfg::Separate { q_proj, k_proj, v_proj, f_proj, g_proj }
        };
        let o_proj = self.load_linear(&format!("{p}.o_proj"), None, Some((c0, c1)))?;
        let b_proj = self.load_linear(&format!("{p}.b_proj"), Some((self.rank.h0, self.rank.h0 + self.rank.nh)), None)?;
        let q_conv1d = self.load_bf16_1d_slice(&format!("{p}.q_conv1d.weight"), c0, c1, 4)?;
        let k_conv1d = self.load_bf16_1d_slice(&format!("{p}.k_conv1d.weight"), c0, c1, 4)?;
        let v_conv1d = self.load_bf16_1d_slice(&format!("{p}.v_conv1d.weight"), c0, c1, 4)?;
        let a_log = self.load_f32_1d_slice(&format!("{p}.A_log"), self.rank.h0, self.rank.h0 + self.rank.nh)?;
        let dt_bias = self.load_f32_1d_slice(&format!("{p}.dt_bias"), c0, c1)?;
        let o_norm = self.load_bf16_1d_slice(&format!("{p}.o_norm.weight"), 0, HEAD_DIM, 1)?;
        Ok(KdaWeights {
            qkvfg, o_proj, b_proj,
            q_conv1d, k_conv1d, v_conv1d, a_log, dt_bias, o_norm,
        })
    }

    fn load_mlp(&mut self, l: usize, cfg: &Ling32Config) -> Result<MlpWeights> {
        if !cfg.is_moe_layer(l) {
            let gu = self.load_swiglu_pair(
                &format!("model.layers.{l}.mlp.gate_proj"),
                &format!("model.layers.{l}.mlp.up_proj"),
                self.rank.d0,
                self.rank.d1,
            )?;
            let down = self.load_linear(&format!("model.layers.{l}.mlp.down_proj"), None, Some((self.rank.d0, self.rank.d1)))?;
            Ok(MlpWeights::Dense { gu, down, swiglu_limit: 0.0 })
        } else {
            let router_w = self.load_bf16_1d_slice(&format!("model.layers.{l}.mlp.gate.weight"), 0, cfg.num_experts, cfg.hidden_size)?;
            let expert_bias = self.load_f32_1d_slice(&format!("model.layers.{l}.mlp.gate.expert_bias"), 0, cfg.num_experts)?;
            let routed = self.load_routed_experts(l, cfg)?;
            let shared = if self.rank.c1 > self.rank.c0 {
                let gu = self.load_swiglu_pair(
                    &format!("model.layers.{l}.mlp.shared_experts.gate_proj"),
                    &format!("model.layers.{l}.mlp.shared_experts.up_proj"),
                    self.rank.c0,
                    self.rank.c1,
                )?;
                let down = self.load_linear(
                    &format!("model.layers.{l}.mlp.shared_experts.down_proj"),
                    None,
                    Some((self.rank.c0, self.rank.c1)),
                )?;
                Some((gu, down))
            } else {
                None
            };
            Ok(MlpWeights::Moe {
                router_w,
                expert_bias,
                routed,
                shared,
                expert_limit: cfg.expert_swiglu_limit(l),
                shared_limit: cfg.shared_swiglu_limit(l),
            })
        }
    }
}

impl ModelWeights {
    pub fn load_rank(dir: &Path, dev: &Arc<CudaDevice>, rank: Rank) -> Result<(Ling32Config, Self)> {
        let pack = Ling32Pack::open(dir)?;
        let cfg = pack.cfg.clone();
        if let Ok(Some(mw)) = super::stage::try_load(dev, dir, &cfg, &rank, pack.has_mtp()) {
            crate::dsv41::tp::mem::trim(dev);
            return Ok((cfg, mw));
        }
        let presliced: HashSet<String> = if dir.join(SHARD_FILE).is_file() {
            let raw = std::fs::read(dir.join(SHARD_FILE)).context("read gb10_shard.json")?;
            let info: ShardInfo = serde_json::from_slice(&raw)?;
            info.presliced.into_iter().collect()
        } else {
            HashSet::new()
        };

        let mut ld = Loader { pack: &pack, dev, rank, presliced, bytes: 0 };
        let embed = ld.load_bf16_1d_slice("model.word_embeddings.weight", 0, cfg.vocab_size, cfg.hidden_size)?;
        let norm = ld.load_bf16_1d_slice("model.norm.weight", 0, cfg.hidden_size, 1)?;
        let (lm_head, lm_head_mx8, lm_head_err, lm_head_nv4) = {
            let wname = "lm_head.weight";
            let wr = ld.pack.st.get(wname)?;
            if matches!(wr.dtype, Dt::Bf16 | Dt::F16 | Dt::F32) {
                let (full_n, full_k) = (wr.shape[0], wr.shape[1]);
                let pre = ld.is_presliced(wname);
                let (r0, r1) = if pre { (0, full_n) } else { (rank.v0, rank.v0 + rank.vn) };
                let (n, k) = (r1 - r0, full_k);
                let raw = ld.pack.read_bf16_u16(wname)?;
                let sliced: Vec<u16> = if r0 == 0 && r1 == full_n {
                    raw
                } else {
                    raw[r0 * full_k..r1 * full_k].to_vec()
                };
                let frag = bf16_frag(&sliced, n, k);
                let lm_bf16 = LinearWeight::Bf16 { w: ld.upload_u16(&frag)?, n, k };
                let nv4 = if n % 16 == 0 && k % 128 == 0 && pack.has_mtp() {
                    let (nwf, nsf, gs) = quantize_bf16_to_nv4(&sliced, n, k);
                    Some(Nv4LmHead { w: ld.upload_u8(&nwf)?, s: ld.upload_u8(&nsf)?, gs, n, k })
                } else {
                    None
                };
                if n % 16 == 0 && k % 32 == 0 {
                    let (wf, sf, row_err) = quantize_bf16_to_mx8_with_err(&sliced, n, k);
                    let mx8 = LinearWeight::Mx8 { w: ld.upload_u8(&wf)?, s: ld.upload_u8(&sf)?, n, k };
                    let err_d = ld.upload_f32(&row_err)?;
                    (lm_bf16, Some(mx8), Some(err_d), nv4)
                } else {
                    (lm_bf16, None, None, nv4)
                }
            } else {
                (ld.load_linear("lm_head", Some((rank.v0, rank.v0 + rank.vn)), None)?, None, None, None)
            }
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let input_norm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.input_layernorm.weight"), 0, cfg.hidden_size, 1)?;
            let post_attn_norm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.post_attention_layernorm.weight"), 0, cfg.hidden_size, 1)?;
            let attn = if cfg.is_mla_layer(l) {
                AttnWeights::Mla(ld.load_mla(l, &cfg)?)
            } else {
                AttnWeights::Kda(ld.load_kda(l)?)
            };
            let mlp = ld.load_mlp(l, &cfg)?;
            layers.push(LayerWeights { input_norm, post_attn_norm, attn, mlp });
        }

        let mtp = if pack.has_mtp() {
            let l = cfg.num_hidden_layers;
            let enorm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.enorm.weight"), 0, cfg.hidden_size, 1)?;
            let hnorm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.hnorm.weight"), 0, cfg.hidden_size, 1)?;
            let eh_prefix = format!("model.layers.{l}.eh_proj");
            let (eh_proj, eh_proj_mx8) = {
                let wname = format!("{eh_prefix}.weight");
                let wr = ld.pack.st.get(&wname)?;
                if matches!(wr.dtype, Dt::Bf16 | Dt::F16 | Dt::F32) {
                    let (n, k) = (wr.shape[0], wr.shape[1]);
                    let raw = ld.pack.read_bf16_u16(&wname)?;
                    let frag = bf16_frag(&raw, n, k);
                    let bf16 = LinearWeight::Bf16 { w: ld.upload_u16(&frag)?, n, k };
                    let mx8 = if n % 16 == 0 && k % 32 == 0 {
                        let (wf, sf, _) = quantize_bf16_to_mx8_with_err(&raw, n, k);
                        Some(LinearWeight::Mx8 { w: ld.upload_u8(&wf)?, s: ld.upload_u8(&sf)?, n, k })
                    } else {
                        None
                    };
                    (bf16, mx8)
                } else {
                    (ld.load_linear(&eh_prefix, None, None)?, None)
                }
            };
            let input_norm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.input_layernorm.weight"), 0, cfg.hidden_size, 1)?;
            let post_attn_norm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.post_attention_layernorm.weight"), 0, cfg.hidden_size, 1)?;
            let final_norm = ld.load_bf16_1d_slice(&format!("model.layers.{l}.final_layernorm.weight"), 0, cfg.hidden_size, 1)?;
            let attn = ld.load_mla(l, &cfg)?;
            let mlp = ld.load_mlp(l, &cfg)?;
            Some(MtpWeights { enorm, hnorm, eh_proj, eh_proj_mx8, input_norm, post_attn_norm, final_norm, attn, mlp })
        } else {
            None
        };

        let device_bytes = ld.bytes;
        pack.st.evict_page_cache();
        crate::dsv41::tp::mem::trim(dev);
        let mw = Self { embed, norm, lm_head, lm_head_mx8, lm_head_err, lm_head_nv4, layers, mtp, device_bytes };
        let _ = super::stage::try_save(dev, dir, &cfg, &rank, &mw);
        Ok((cfg, mw))
    }
}
