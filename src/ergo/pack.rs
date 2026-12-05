//! `ergo::pack` — Weight packers (lossless `bf12`, `bf16` B32, `mxfp8`, `4/6-MSE nvfp4`,
//! OCP MXFP4 `"mx1"` non-gated MoE), `ErgoResidual` coefficient precomputation, 4-layer
//! bring-up checkpoint slicer (`--ergo-slice-pack`), and deterministic synthetic safetensors
//! checkpoint generators (`--ergo-gen-synth`) for CPU/GPU testing.

use super::config::{
    bf16_to_f32, f32_to_bf16_rne, ErgoConfig, ErgoDenseDtype, ErgoDsparkConfig, ErgoIndex,
};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

pub const MX_CODES_UNIT: usize = 256;
pub const MX_SCALES_UNIT: usize = 64;

/// Bytes of one 16-row `"mx1"` m-tile block with `nkb` 32-element k-blocks.
#[inline]
pub const fn mx_mtile_bytes(nkb: usize) -> usize {
    nkb * MX_CODES_UNIT + nkb.div_ceil(4) * MX_SCALES_UNIT
}

/// Precompute ErgoResidual coefficients from `post_*_residual.scale` (`[H]` F32):
///   `branch_coeff = sigmoid(s)`
///   `res_coeff    = s < 1 ? sqrt(1 - sig^2) : sig * sqrt(2*exp(-s) + exp(-2*s))`
/// Numerically exact and cancellation-free across all finite `s`, satisfying `b^2 + r^2 == 1`.
pub fn ergo_residual_coeffs(scale: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut b = Vec::with_capacity(scale.len());
    let mut r = Vec::with_capacity(scale.len());
    for &s in scale {
        let sig = 1.0f32 / (1.0f32 + (-s).exp());
        let rc = if s < 1.0 {
            (1.0f32 - sig * sig).max(0.0).sqrt()
        } else {
            let em = (-s).exp();
            let e2 = (-2.0f32 * s).exp();
            sig * (2.0f32 * em + e2).max(0.0).sqrt()
        };
        b.push(sig);
        r.push(rc);
    }
    (b, r)
}

/// Transpose a row-major `[rows, cols]` BF16 matrix into `[cols, rows]`.
/// Used on load for Ergo's transposed checkpoints:
///   - `feed_forward.gate_kernel` (`[H, E]` -> `[E, H]`)
///   - `feed_forward.shared_up_proj` (`[H, I_s]` -> `[I_s, H]`)
///   - `feed_forward.shared_down_proj` (`[I_s, H]` -> `[H, I_s]`)
pub fn transpose_bf16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        let srow = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = srow[c];
        }
    }
    dst
}

/// Exact B32 fragment-native BF16 weight layout (`ergo_bf16_dec_ks*` / `ergo_bf16_wide`).
/// `[ntiles][k/32][2][32][8]` u16 = `ntiles * (k/32) * 512` u16 (`1 KB` per 16x32 tile).
pub fn b32_pack_bf16(bits: &[u16], n: usize, k: usize) -> (Vec<u16>, usize) {
    assert_eq!(bits.len(), n * k, "b32_pack_bf16: len {} != {n}*{k}", bits.len());
    assert!(k % 32 == 0, "b32_pack_bf16: k={k} not multiple of 32");
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut out = vec![0u16; ntiles * g_cnt * 512];
    for t in 0..ntiles {
        for g in 0..g_cnt {
            let gbase = (t * g_cnt + g) * 512;
            for h in 0..2usize {
                for lane in 0..32usize {
                    let (gid, tig) = (lane >> 2, lane & 3);
                    let row = t * 16 + h * 8 + gid;
                    if row < n {
                        let src = &bits[row * k + g * 32 + tig * 8..row * k + g * 32 + tig * 8 + 8];
                        let dst = &mut out[gbase + h * 256 + lane * 8..gbase + h * 256 + lane * 8 + 8];
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
    }
    (out, ntiles)
}

/// Scalar FP32 -> OCP FP8 E4M3 (round-to-nearest-even, satfinite to +/-448.0).
#[inline]
pub fn f32_to_e4m3(v: f32) -> u8 {
    let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
    let a = v.abs().min(448.0f32);
    if a == 0.0 || a.is_nan() {
        return sign;
    }
    // Exhaustive search over 127 non-negative E4M3 codes (exact RNE, tiny table-free math).
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..127 {
        let val = e4m3_to_f32(code);
        let err = (a - val).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Exact scalar OCP FP8 E4M3 -> FP32 decoder (matches `ergo_e4m3` in `00_abi.cuh`).
#[inline]
pub fn e4m3_to_f32(c: u8) -> f32 {
    let s = c >> 7;
    let e = (c >> 3) & 0xF;
    let m = c & 0x7;
    let v = if e == 15 && m == 7 {
        f32::NAN
    } else if e == 0 {
        (m as f32) * 0.001_953_125f32
    } else {
        f32::from_bits((((e as u32) + 120) << 23) | ((m as u32) << 20))
    };
    if s != 0 { -v } else { v }
}

/// Exact scalar OCP FP4 E2M1 nibble (0..15) -> FP32 decoder (matches `ergo_e2m1` in `00_abi.cuh`).
#[inline]
pub fn e2m1_to_f32(code: u8) -> f32 {
    let e = (code >> 1) & 3;
    let m = code & 1;
    let v = if e != 0 {
        f32::from_bits((((e as u32) + 126) << 23) | ((m as u32) << 22))
    } else {
        0.5f32 * (m as f32)
    };
    if (code & 8) != 0 { -v } else { v }
}

/// Exact scalar OCP UE8M0 -> FP32 decoder (matches `ergo_e8m0` in `00_abi.cuh`).
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0xFF {
        f32::NAN
    } else if e == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Smallest power-of-2 FP32 scale `>= max(amax, 1e-4) / 448.0` and its UE8M0 byte.
#[inline]
pub fn pow2_scale_e4m3(amax: f32) -> (f32, u8) {
    let a = amax.max(1e-4f32);
    let v = a * (1.0f32 / 448.0f32);
    let b = v.to_bits();
    let exp = (((b >> 23) & 0xFF) as i32) - 127 + if (b & 0x7F_FFFF) != 0 { 1 } else { 0 };
    let biased = (exp + 127).clamp(1, 254) as u8;
    (f32::from_bits((biased as u32) << 23), biased)
}

/// Quantize a row-major `[n, k]` BF16 matrix into block-32 MXFP8 (`q: [n, k] e4m3`, `s: [n, k/32] ue8m0`).
pub fn quantize_mxfp8_rowmajor(bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(bits.len(), n * k);
    assert!(k % 32 == 0);
    let nkb = k / 32;
    let mut q = vec![0u8; n * k];
    let mut s = vec![0u8; n * nkb];
    for r in 0..n {
        for kb in 0..nkb {
            let base = r * k + kb * 32;
            let mut amax = 0.0f32;
            for j in 0..32 {
                amax = amax.max(bf16_to_f32(bits[base + j]).abs());
            }
            let (sc, sb) = pow2_scale_e4m3(amax);
            s[r * nkb + kb] = sb;
            for j in 0..32 {
                q[base + j] = f32_to_e4m3(bf16_to_f32(bits[base + j]) / sc);
            }
        }
    }
    (q, s)
}

/// Repack row-major 4/6-MSE NVFP4 `(q_rm: [n, k/2], s_rm: [n, k/16])` into fragment-native
/// coalesced B32 tiles (`288 B` per `16×32` block: `256 B` lane-coalesced nibbles + `32 B` scales).
/// Zero extra bytes (`288 B == 256 B + 32 B`), 100% 128-byte coalesced loads, 0-ULP identical weights!
pub fn b32_pack_nvfp4(q_rm: &[u8], s_rm: &[u8], n: usize, k: usize) -> (Vec<u8>, usize) {
    assert!(k % 32 == 0, "b32_pack_nvfp4: k={k} not multiple of 32");
    let k_half = k / 2;
    let nkb = k / 16;
    assert_eq!(q_rm.len(), n * k_half);
    assert_eq!(s_rm.len(), n * nkb);
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut buf = vec![0u8; ntiles * g_cnt * 288];
    for t in 0..ntiles {
        for g in 0..g_cnt {
            let gbase = (t * g_cnt + g) * 288;
            for lane in 0..32usize {
                let (gid, tig) = (lane >> 2, lane & 3);
                let row_a = t * 16 + gid;
                let row_b = row_a + 8;
                let k_byte = g * 16 + tig * 4;
                let dst = gbase + lane * 8;
                if row_a < n {
                    buf[dst..dst + 4]
                        .copy_from_slice(&q_rm[row_a * k_half + k_byte..row_a * k_half + k_byte + 4]);
                }
                if row_b < n {
                    buf[dst + 4..dst + 8]
                        .copy_from_slice(&q_rm[row_b * k_half + k_byte..row_b * k_half + k_byte + 4]);
                }
            }
            for gid in 0..8usize {
                let row_a = t * 16 + gid;
                let row_b = row_a + 8;
                for half in 0..2usize {
                    let s_off = gbase + 256 + (gid * 2 + half) * 2;
                    if row_a < n {
                        buf[s_off] = s_rm[row_a * nkb + 2 * g + half];
                    }
                    if row_b < n {
                        buf[s_off + 1] = s_rm[row_b * nkb + 2 * g + half];
                    }
                }
            }
        }
    }
    (buf, ntiles)
}

/// Fast per-output-row 4/6-MSE NVFP4 quantizer (`[n, k]` f32 -> `(codes [n, k/2], scales [n, k/16], gs_row [ntiles*16])`).
/// Eliminates the `4,562x-6,910x` Q/K vs V scale crush in fused QKV / `all_kv_proj` matrices at zero K-loop ALU cost!
pub fn quantize_nvfp4_46mse_per_row(
    w: &[f32],
    n: usize,
    k: usize,
    max_threads: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
    assert!(k % 32 == 0);
    let ntiles = n.div_ceil(16);
    let mut codes = vec![0u8; n * (k / 2)];
    let mut scales = vec![0u8; n * (k / 16)];
    let mut gs_row = vec![1.0f32; ntiles * 16];
    if n == 0 {
        return (codes, scales, gs_row);
    }

    let mut e4m3_tab = [0.0f32; 127];
    for (c, slot) in e4m3_tab.iter_mut().enumerate() {
        *slot = e4m3_to_f32(c as u8);
    }
    const E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    #[inline]
    fn fast_u_e4m3(v: f32, tab: &[f32; 127]) -> u8 {
        let a = v.clamp(0.0, 448.0);
        if a == 0.0 || a.is_nan() {
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = 126usize;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if tab[mid] < a {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return 0;
        }
        let e_lo = (a - tab[lo - 1]).abs();
        let e_hi = (tab[lo] - a).abs();
        if e_lo < e_hi || (e_lo == e_hi && ((lo - 1) & 1) == 0) {
            (lo - 1) as u8
        } else {
            lo as u8
        }
    }
    #[inline]
    fn quant_nib(v: f32, inv_sf: f32) -> (u8, f32) {
        let s: u8 = if v.is_sign_negative() { 8 } else { 0 };
        let a = v.abs() * inv_sf;
        let c: usize = if a < 0.25 {
            0
        } else if a < 0.75 {
            1
        } else if a < 1.25 {
            2
        } else if a < 1.75 {
            3
        } else if a < 2.5 {
            4
        } else if a < 3.5 {
            5
        } else if a < 5.0 {
            6
        } else {
            7
        };
        let rec = if s != 0 { -E2M1_POS[c] } else { E2M1_POS[c] };
        (s | (c as u8), rec)
    }

    let th = max_threads.clamp(1, 16);
    let per = n.div_ceil(th).max(1);
    let nb = k / 16;
    let gs_valid = &mut gs_row[..n];
    std::thread::scope(|sco| {
        for (ci, ((c_chunk, s_chunk), g_chunk)) in codes
            .chunks_mut(per * (k / 2))
            .zip(scales.chunks_mut(per * nb))
            .zip(gs_valid.chunks_mut(per))
            .enumerate()
        {
            let r0 = ci * per;
            let nr = g_chunk.len();
            let w_src = &w[r0 * k..(r0 + nr) * k];
            let tab = e4m3_tab;
            sco.spawn(move || {
                for r in 0..nr {
                    let wr = &w_src[r * k..(r + 1) * k];
                    let cr = &mut c_chunk[r * (k / 2)..(r + 1) * (k / 2)];
                    let sr = &mut s_chunk[r * nb..(r + 1) * nb];
                    let mut rmax = 0.0f32;
                    for &x in wr {
                        rmax = rmax.max(x.abs());
                    }
                    if rmax == 0.0 {
                        g_chunk[r] = 1.0f32;
                        continue;
                    }
                    let gs = (rmax / 1536.0f32).max(1e-20f32);
                    g_chunk[r] = gs;
                    for b in 0..nb {
                        let blk = &wr[b * 16..(b + 1) * 16];
                        let mut bmax = 0.0f32;
                        for &x in blk {
                            bmax = bmax.max(x.abs());
                        }
                        if bmax == 0.0 {
                            sr[b] = 0;
                            continue;
                        }
                        let s6 = fast_u_e4m3(bmax / (6.0 * gs), &tab);
                        let s4 = fast_u_e4m3(bmax / (4.0 * gs), &tab);
                        let sf6 = (tab[s6 as usize] * gs).max(1e-30);
                        let sf4 = (tab[s4 as usize] * gs).max(1e-30);
                        let inv6 = 1.0 / sf6;
                        let inv4 = 1.0 / sf4;
                        let mut nib6 = [0u8; 16];
                        let mut nib4 = [0u8; 16];
                        let (mut e6, mut e4) = (0.0f32, 0.0f32);
                        for i in 0..16 {
                            let x = blk[i];
                            let (q6, r6) = quant_nib(x, inv6);
                            let d6 = x - r6 * sf6;
                            e6 += d6 * d6;
                            nib6[i] = q6;
                            let (q4, r4) = quant_nib(x, inv4);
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
    (codes, scales, gs_row)
}

/// Repack row-major block-32 MXFP8 `(q_rm: [n, k], s_rm: [n, k/32])` into fragment-native
/// coalesced B32 tiles (`528 B` per `16×32` tile: `512 B` lane-coalesced `uint4` codes + `16 B` UE8M0 scales).
pub fn b32_pack_mxfp8(q_rm: &[u8], s_rm: &[u8], n: usize, k: usize) -> (Vec<u8>, usize) {
    assert!(k % 32 == 0, "b32_pack_mxfp8: k={k} not multiple of 32");
    let nkb = k / 32;
    assert_eq!(q_rm.len(), n * k);
    assert_eq!(s_rm.len(), n * nkb);
    let ntiles = n.div_ceil(16);
    let mut buf = vec![0u8; ntiles * nkb * 528];
    for tile in 0..ntiles {
        for kb in 0..nkb {
            let gbase = (tile * nkb + kb) * 528;
            for lane in 0..32usize {
                let (g, t) = (lane >> 2, lane & 3);
                let r0 = tile * 16 + g;
                let r1 = r0 + 8;
                let dst = gbase + lane * 16;
                if r0 < n {
                    let s0 = r0 * k + kb * 32 + 4 * t;
                    buf[dst..dst + 4].copy_from_slice(&q_rm[s0..s0 + 4]);
                    buf[dst + 8..dst + 12].copy_from_slice(&q_rm[s0 + 16..s0 + 20]);
                }
                if r1 < n {
                    let s1 = r1 * k + kb * 32 + 4 * t;
                    buf[dst + 4..dst + 8].copy_from_slice(&q_rm[s1..s1 + 4]);
                    buf[dst + 12..dst + 16].copy_from_slice(&q_rm[s1 + 16..s1 + 20]);
                }
            }
            for r in 0..16usize {
                let row = tile * 16 + r;
                if row < n {
                    buf[gbase + 512 + r] = s_rm[row * nkb + kb];
                }
            }
        }
    }
    (buf, ntiles)
}

/// Host-packed dense matrix in any of Ergo's 4 supported dtypes (`bf12`, `bf16`, `mxfp8`, `nvfp4`).
pub enum ErgoDensePacked {
    Bf12(crate::bf12::Bf12B32),
    Bf16 { buf: Vec<u16>, ntiles: usize, k: usize },
    Mxfp8 { buf: Vec<u8>, ntiles: usize, n: usize, k: usize },
    Nvfp4 { buf: Vec<u8>, gs_row: Vec<f32>, ntiles: usize, n: usize, k: usize },
}

impl ErgoDensePacked {
    pub fn pack(bits: &[u16], n: usize, k: usize, dtype: ErgoDenseDtype) -> Self {
        match dtype {
            ErgoDenseDtype::Bf12 => Self::Bf12(crate::bf12::b32_pack_bf12(bits, n, k)),
            ErgoDenseDtype::Bf16 => {
                let (buf, ntiles) = b32_pack_bf16(bits, n, k);
                Self::Bf16 { buf, ntiles, k }
            }
            ErgoDenseDtype::Mxfp8 => {
                let (q_rm, s_rm) = quantize_mxfp8_rowmajor(bits, n, k);
                let (buf, ntiles) = b32_pack_mxfp8(&q_rm, &s_rm, n, k);
                Self::Mxfp8 { buf, ntiles, n, k }
            }
            ErgoDenseDtype::Nvfp4 => {
                let wf: Vec<f32> = bits.iter().map(|&u| bf16_to_f32(u)).collect();
                let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(16);
                let (q_rm, s_rm, gs_row) = quantize_nvfp4_46mse_per_row(&wf, n, k, th);
                let (buf, ntiles) = b32_pack_nvfp4(&q_rm, &s_rm, n, k);
                Self::Nvfp4 { buf, gs_row, ntiles, n, k }
            }
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf12(p) => p.buf.len() + p.esc_off.len() * 4 + p.esc_kv.len() * 8,
            Self::Bf16 { buf, .. } => buf.len() * 2,
            Self::Mxfp8 { buf, .. } => buf.len(),
            Self::Nvfp4 { buf, gs_row, .. } => buf.len() + gs_row.len() * 4,
        }
    }

    /// Compact binary serialization for streaming NVMe `stage_cache` (0 extra schema overhead).
    pub fn to_stage_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len() + 64);
        match self {
            Self::Bf12(p) => {
                out.push(0u8);
                out.extend_from_slice(&p.e_base.to_le_bytes());
                out.extend_from_slice(&(p.n_escapes as u64).to_le_bytes());
                out.extend_from_slice(&(p.ntiles as u64).to_le_bytes());
                out.extend_from_slice(&(p.k as u64).to_le_bytes());
                out.extend_from_slice(&(p.buf.len() as u64).to_le_bytes());
                out.extend_from_slice(&(p.esc_off.len() as u64).to_le_bytes());
                out.extend_from_slice(&(p.esc_kv.len() as u64).to_le_bytes());
                out.extend_from_slice(&p.buf);
                for &v in &p.esc_off {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &p.esc_kv {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Bf16 { buf, ntiles, k } => {
                out.push(1u8);
                out.extend_from_slice(&(*ntiles as u64).to_le_bytes());
                out.extend_from_slice(&(*k as u64).to_le_bytes());
                out.extend_from_slice(&(buf.len() as u64).to_le_bytes());
                for &v in buf {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Mxfp8 { buf, ntiles, n, k } => {
                out.push(3u8);
                out.extend_from_slice(&(*ntiles as u64).to_le_bytes());
                out.extend_from_slice(&(*n as u64).to_le_bytes());
                out.extend_from_slice(&(*k as u64).to_le_bytes());
                out.extend_from_slice(&(buf.len() as u64).to_le_bytes());
                out.extend_from_slice(buf);
            }
            Self::Nvfp4 { buf, gs_row, ntiles, n, k } => {
                out.push(5u8);
                out.extend_from_slice(&(*ntiles as u64).to_le_bytes());
                out.extend_from_slice(&(*n as u64).to_le_bytes());
                out.extend_from_slice(&(*k as u64).to_le_bytes());
                out.extend_from_slice(&(gs_row.len() as u64).to_le_bytes());
                out.extend_from_slice(&(buf.len() as u64).to_le_bytes());
                for &g in gs_row {
                    out.extend_from_slice(&g.to_bits().to_le_bytes());
                }
                out.extend_from_slice(buf);
            }
        }
        out
    }

    /// Deserialize a packed dense weight blob previously produced by `to_stage_bytes`.
    pub fn from_stage_bytes(data: &[u8]) -> Result<Self> {
        ensure!(!data.is_empty(), "empty dense stage blob");
        let mut cur = 1usize;
        let read_u32 = |d: &[u8], c: &mut usize| -> Result<u32> {
            ensure!(*c + 4 <= d.len(), "truncated dense stage u32");
            let v = u32::from_le_bytes(d[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], c: &mut usize| -> Result<u64> {
            ensure!(*c + 8 <= d.len(), "truncated dense stage u64");
            let v = u64::from_le_bytes(d[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        match data[0] {
            0 => {
                let e_base = read_u32(data, &mut cur)?;
                let n_escapes = read_u64(data, &mut cur)? as usize;
                let ntiles = read_u64(data, &mut cur)? as usize;
                let k = read_u64(data, &mut cur)? as usize;
                let buf_len = read_u64(data, &mut cur)? as usize;
                let eo_len = read_u64(data, &mut cur)? as usize;
                let ek_len = read_u64(data, &mut cur)? as usize;
                ensure!(cur + buf_len + eo_len * 4 + ek_len * 8 == data.len(), "bf12 stage blob len mismatch");
                let buf = data[cur..cur + buf_len].to_vec();
                cur += buf_len;
                let mut esc_off = Vec::with_capacity(eo_len);
                for _ in 0..eo_len {
                    esc_off.push(i32::from_le_bytes(data[cur..cur + 4].try_into().unwrap()));
                    cur += 4;
                }
                let mut esc_kv = Vec::with_capacity(ek_len);
                for _ in 0..ek_len {
                    esc_kv.push(u64::from_le_bytes(data[cur..cur + 8].try_into().unwrap()));
                    cur += 8;
                }
                Ok(Self::Bf12(crate::bf12::Bf12B32 { buf, esc_off, esc_kv, e_base, n_escapes, ntiles, k }))
            }
            1 => {
                let ntiles = read_u64(data, &mut cur)? as usize;
                let k = read_u64(data, &mut cur)? as usize;
                let buf_len = read_u64(data, &mut cur)? as usize;
                ensure!(cur + buf_len * 2 == data.len(), "bf16 stage blob len mismatch");
                let mut buf = Vec::with_capacity(buf_len);
                for _ in 0..buf_len {
                    buf.push(u16::from_le_bytes(data[cur..cur + 2].try_into().unwrap()));
                    cur += 2;
                }
                Ok(Self::Bf16 { buf, ntiles, k })
            }
            3 => {
                let ntiles = read_u64(data, &mut cur)? as usize;
                let k_n = read_u64(data, &mut cur)? as usize;
                let k = read_u64(data, &mut cur)? as usize;
                let buf_len = read_u64(data, &mut cur)? as usize;
                ensure!(cur + buf_len == data.len(), "mxfp8 b32 stage blob len mismatch");
                let buf = data[cur..cur + buf_len].to_vec();
                Ok(Self::Mxfp8 { buf, ntiles, n: k_n, k })
            }
            5 => {
                let ntiles = read_u64(data, &mut cur)? as usize;
                let n = read_u64(data, &mut cur)? as usize;
                let k = read_u64(data, &mut cur)? as usize;
                let gs_len = read_u64(data, &mut cur)? as usize;
                let buf_len = read_u64(data, &mut cur)? as usize;
                ensure!(cur + gs_len * 4 + buf_len == data.len(), "nvfp4 b32 stage blob len mismatch");
                let mut gs_row = Vec::with_capacity(gs_len);
                for _ in 0..gs_len {
                    gs_row.push(f32::from_bits(read_u32(data, &mut cur)?));
                }
                let buf = data[cur..cur + buf_len].to_vec();
                Ok(Self::Nvfp4 { buf, gs_row, ntiles, n, k })
            }
            tag => anyhow::bail!("unknown dense stage tag {tag}"),
        }
    }
}

/// Geometry of one Ergo MoE expert on a single rank (Inner-TP or EP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErgoExpertGeom {
    pub hidden: usize,
    pub inter: usize,
    /// First inner channel owned by this rank (`0` for EP; slice offset for Inner-TP).
    pub i0: usize,
    /// Number of inner channels owned by this rank (`ns % 32 == 0`).
    pub ns: usize,
}

impl ErgoExpertGeom {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden % 32 == 0 && self.hidden >= 32, "ErgoExpertGeom hidden {}", self.hidden);
        ensure!(self.inter % 32 == 0 && self.ns % 32 == 0 && self.ns > 0 && self.i0 % 32 == 0 && self.i0 + self.ns <= self.inter,
            "ErgoExpertGeom invalid slice {:?} (must be 32-aligned)", self);
        Ok(())
    }
    #[inline] pub fn nkb_up(&self) -> usize { self.hidden / 32 }
    #[inline] pub fn nkb_down(&self) -> usize { self.ns / 32 }
    #[inline] pub fn up_mtile(&self) -> usize { mx_mtile_bytes(self.nkb_up()) }
    #[inline] pub fn up_bytes(&self) -> usize { self.up_mtile() * (self.ns / 16) }
    #[inline] pub fn down_mtile(&self) -> usize { mx_mtile_bytes(self.nkb_down()) }
    #[inline] pub fn down_bytes(&self) -> usize { self.down_mtile() * (self.hidden / 16) }
}

#[inline]
fn nib(row: &[u8], k: usize) -> u64 {
    let b = row[k >> 1];
    (if (k & 1) == 1 { b >> 4 } else { b & 0xF }) as u64
}

/// Pack 16 contiguous rows `[rows[0..16]]` of raw OCP MXFP4 (low nibble = even k) over
/// k-range `[k0, k0 + 32*nkb)` into Ergo's pre-interleaved `"mx1"` m-tile layout (`ergo_mx_load_quad`):
///   - `a0` (r=0) in low nibbles of low u32 (`shift = 8*i`),
///   - `a1` (r=1) in high nibbles of low u32 (`shift = 8*i + 4`),
///   - `a2` (r=2) in low nibbles of high u32 (`shift = 32 + 8*i`),
///   - `a3` (r=3) in high nibbles of high u32 (`shift = 32 + 8*i + 4`).
/// Enables 8-op nibble unpack on SM121a (`(x & 0x0F0F0F0F) << 2`, `(x >> 2) & 0x3C3C3C3C`).
pub fn pack_ergo_mx_mtile(out: &mut [u8], rows: &[(&[u8], &[u8]); 16], k0: usize, nkb: usize) {
    debug_assert_eq!(out.len(), mx_mtile_bytes(nkb));
    for kb in 0..nkb {
        for lane in 0..32usize {
            let (g, t) = (lane >> 2, lane & 3);
            let mut v = 0u64;
            for n in 0..16usize {
                let (r, i) = (n >> 2, n & 3);
                let row = g + 8 * (r & 1);
                let k = kb * 32 + 4 * t + 16 * (r >> 1) + i;
                let shift = 32 * (r >> 1) + 8 * i + 4 * (r & 1);
                v |= nib(rows[row].0, k0 + k) << shift;
            }
            let off = kb * MX_CODES_UNIT + lane * 8;
            out[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
    }
    let sc = &mut out[nkb * MX_CODES_UNIT..];
    sc.fill(0);
    for q in 0..nkb.div_ceil(4) {
        for g in 0..8usize {
            for h in 0..2usize {
                for v in 0..4usize {
                    let kb = 4 * q + v;
                    if kb < nkb {
                        sc[q * MX_SCALES_UNIT + (2 * g + h) * 4 + v] = rows[g + 8 * h].1[k0 / 32 + kb];
                    }
                }
            }
        }
    }
}

/// Inverse CPU decoder of one pre-interleaved `"mx1"` m-tile back to 16 rows x `(32*nkb)` FP32 weights
/// (used by unit tests to prove 0-ULP bit-exactness of `"mx1"` packing against raw OCP MXFP4).
pub fn unpack_ergo_mx_mtile_f32(tile: &[u8], nkb: usize) -> Vec<f32> {
    assert_eq!(tile.len(), mx_mtile_bytes(nkb));
    let k_len = nkb * 32;
    let mut out = vec![0.0f32; 16 * k_len];
    let sc = &tile[nkb * MX_CODES_UNIT..];
    for kb in 0..nkb {
        let q = kb / 4;
        let vv = kb % 4;
        let mut row_scale = [0.0f32; 16];
        for g in 0..8usize {
            for h in 0..2usize {
                let sb = sc[q * MX_SCALES_UNIT + (2 * g + h) * 4 + vv];
                row_scale[g + 8 * h] = e8m0_to_f32(sb);
            }
        }
        for lane in 0..32usize {
            let (g, t) = (lane >> 2, lane & 3);
            let off = kb * MX_CODES_UNIT + lane * 8;
            let word = u64::from_le_bytes(tile[off..off + 8].try_into().unwrap());
            for n in 0..16usize {
                let (r, i) = (n >> 2, n & 3);
                let row = g + 8 * (r & 1);
                let k = kb * 32 + 4 * t + 16 * (r >> 1) + i;
                let shift = 32 * (r >> 1) + 8 * i + 4 * (r & 1);
                let code = ((word >> shift) & 0xF) as u8;
                out[row * k_len + k] = e2m1_to_f32(code) * row_scale[row];
            }
        }
    }
    out
}

/// Pack one expert's non-gated `up_proj` slice `[i0 .. i0 + ns)` (`w_raw: [I_or_ns, H/2]`, `s_raw: [I_or_ns, H/32]`).
pub fn pack_ergo_mxfp4_up(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    n_rows_in_raw: usize,
    geom: &ErgoExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let h = geom.hidden;
    let row0 = if n_rows_in_raw == geom.inter {
        geom.i0
    } else {
        ensure!(n_rows_in_raw == geom.ns, "up_proj rows {n_rows_in_raw} match neither {} nor {}", geom.inter, geom.ns);
        0
    };
    ensure!(w_raw.len() == n_rows_in_raw * (h / 2) && s_raw.len() == n_rows_in_raw * (h / 32),
        "up_proj raw byte mismatch");
    ensure!(out.len() == geom.up_bytes(), "up_proj out {} != {}", out.len(), geom.up_bytes());
    let mb = geom.up_mtile();
    let nkb = geom.nkb_up();
    for j in 0..(geom.ns / 16) {
        let rows: [(&[u8], &[u8]); 16] = std::array::from_fn(|x| {
            let r = row0 + j * 16 + x;
            (&w_raw[r * (h / 2)..(r + 1) * (h / 2)], &s_raw[r * (h / 32)..(r + 1) * (h / 32)])
        });
        pack_ergo_mx_mtile(&mut out[j * mb..(j + 1) * mb], &rows, 0, nkb);
    }
    Ok(())
}

/// Pack one expert's `down_proj` slice (`w_raw: [H, K_in/2]`, `s_raw: [H, K_in/32]`, K_in = inter or ns).
pub fn pack_ergo_mxfp4_down(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    k_in_raw: usize,
    geom: &ErgoExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let h = geom.hidden;
    let k0 = if k_in_raw == geom.inter {
        geom.i0
    } else {
        ensure!(k_in_raw == geom.ns, "down_proj cols {k_in_raw} match neither {} nor {}", geom.inter, geom.ns);
        0
    };
    ensure!(w_raw.len() == h * (k_in_raw / 2) && s_raw.len() == h * (k_in_raw / 32),
        "down_proj raw byte mismatch");
    ensure!(out.len() == geom.down_bytes(), "down_proj out {} != {}", out.len(), geom.down_bytes());
    let mb = geom.down_mtile();
    let nkb = geom.nkb_down();
    for j in 0..(h / 16) {
        let rows: [(&[u8], &[u8]); 16] = std::array::from_fn(|x| {
            let r = j * 16 + x;
            (&w_raw[r * (k_in_raw / 2)..(r + 1) * (k_in_raw / 2)],
             &s_raw[r * (k_in_raw / 32)..(r + 1) * (k_in_raw / 32)])
        });
        pack_ergo_mx_mtile(&mut out[j * mb..(j + 1) * mb], &rows, k0, nkb);
    }
    Ok(())
}

// =============================================================================
// Single-file Safetensors writer (for synthetic checkpoints & 4L slice pack)
// =============================================================================

struct StTensor<'a> {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: &'a [u8],
}

fn write_safetensors_file(path: &Path, tensors: &[StTensor<'_>]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for t in tensors {
        let end = off + t.data.len() as u64;
        let mut obj = serde_json::Map::new();
        obj.insert("dtype".into(), serde_json::Value::String(t.dtype.into()));
        obj.insert("shape".into(), serde_json::Value::Array(
            t.shape.iter().map(|&d| serde_json::Value::from(d as u64)).collect(),
        ));
        obj.insert("data_offsets".into(), serde_json::Value::Array(vec![
            serde_json::Value::from(off),
            serde_json::Value::from(end),
        ]));
        header.insert(t.name.clone(), serde_json::Value::Object(obj));
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut f = File::create(path).with_context(|| format!("create {}", path.display()))?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for t in tensors {
        f.write_all(t.data)?;
    }
    f.flush()?;
    Ok(())
}

// Deterministic SplitMix64 PRNG for synthetic checkpoints.
struct Sm64(u64);
impl Sm64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0f32 / 16_777_216.0f32);
        (u * 2.0f32 - 1.0f32) * scale
    }
    fn vec_f32(&mut self, n: usize, scale: f32, bias: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(bias + self.next_f32(scale)).to_le_bytes());
        }
        out
    }
    fn vec_bf16(&mut self, n: usize, scale: f32, bias: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let bf = f32_to_bf16_rne(bias + self.next_f32(scale));
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }
    fn vec_mxfp4(&mut self, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
        let mut codes = vec![0u8; rows * (cols / 2)];
        let mut scales = vec![0u8; rows * (cols / 32)];
        for c in &mut codes {
            let n0 = (self.next_u64() & 0xF) as u8;
            let n1 = ((self.next_u64() >> 4) & 0xF) as u8;
            *c = n0 | (n1 << 4);
        }
        for s in &mut scales {
            // Exponents around 2^-5 .. 2^-3 (biased 122..124) for well-conditioned logits.
            *s = 122 + ((self.next_u64() % 3) as u8);
        }
        (codes, scales)
    }
}

/// Write a deterministic, spec-exact synthetic `Amazon-FMR/Ergo` safetensors checkpoint
/// (`config.json`, `generation_config.json`, `model.safetensors`, `model.safetensors.index.json`).
pub fn write_synthetic_ergo(dir: &Path, cfg: &ErgoConfig, seed: u64) -> Result<()> {
    cfg.validate()?;
    fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg)?)?;
    let gen_cfg = serde_json::json!({
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": [1, 248],
        "temperature": 1.0,
        "top_p": 0.99,
        "max_new_tokens": 131072
    });
    fs::write(dir.join("generation_config.json"), serde_json::to_string_pretty(&gen_cfg)?)?;

    let mut rng = Sm64(seed);
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let qkv = cfg.qkv_dim();
    let qd = cfg.q_dim();
    let hd = cfg.head_dim;
    let s_lin = 0.08f32 / (h as f32).sqrt();

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push(("tok_embeddings.weight".into(), "F32", vec![v, h], rng.vec_f32(v * h, 0.2, 0.0)));
    owned.push(("norm.weight".into(), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
    owned.push(("output.weight".into(), "BF16", vec![v, h], rng.vec_bf16(v * h, s_lin, 0.0)));

    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        owned.push((format!("{p}.attention_norm.weight"), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
        owned.push((format!("{p}.post_attention_norm.weight"), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
        owned.push((format!("{p}.post_attention_residual.scale"), "F32", vec![h], rng.vec_f32(h, 0.5, -1.0)));
        owned.push((format!("{p}.ffn_norm.weight"), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
        owned.push((format!("{p}.post_ffn_norm.weight"), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
        owned.push((format!("{p}.post_ffn_residual.scale"), "F32", vec![h], rng.vec_f32(h, 0.5, -1.0)));
        owned.push((format!("{p}.attention.wqkv.weight"), "BF16", vec![qkv, h], rng.vec_bf16(qkv * h, s_lin, 0.0)));
        owned.push((format!("{p}.attention.wo.weight"), "BF16", vec![h, qd], rng.vec_bf16(h * qd, s_lin, 0.0)));
        owned.push((format!("{p}.attention.q_norm.weight"), "F32", vec![hd], rng.vec_f32(hd, 0.05, 1.0)));
        owned.push((format!("{p}.attention.k_norm.weight"), "F32", vec![hd], rng.vec_f32(hd, 0.05, 1.0)));
        if cfg.is_dense_layer(l) {
            let di = cfg.first_dense_intermediate_size;
            owned.push((format!("{p}.feed_forward.up.weight"), "BF16", vec![di, h], rng.vec_bf16(di * h, s_lin, 0.0)));
            owned.push((format!("{p}.feed_forward.down.weight"), "BF16", vec![h, di], rng.vec_bf16(h * di, s_lin, 0.0)));
        } else {
            let e = cfg.num_experts;
            let mi = cfg.moe_intermediate_size;
            let si = cfg.shared_intermediate_size;
            owned.push((format!("{p}.feed_forward.gate_kernel"), "BF16", vec![h, e], rng.vec_bf16(h * e, s_lin, 0.0)));
            owned.push((format!("{p}.feed_forward.router_bias"), "F32", vec![e], rng.vec_f32(e, 0.02, 0.0)));
            let (uc, us) = rng.vec_mxfp4(e * mi, h);
            let (dc, ds) = rng.vec_mxfp4(e * h, mi);
            owned.push((format!("{p}.feed_forward.up_proj"), "U8", vec![e, mi, h / 2], uc));
            owned.push((format!("{p}.feed_forward.up_proj_scale"), "U8", vec![e, mi, h / 32], us));
            owned.push((format!("{p}.feed_forward.down_proj"), "U8", vec![e, h, mi / 2], dc));
            owned.push((format!("{p}.feed_forward.down_proj_scale"), "U8", vec![e, h, mi / 32], ds));
            owned.push((format!("{p}.feed_forward.expert_output_norm.scale"), "F32", vec![e, h], rng.vec_f32(e * h, 0.05, 1.0)));
            owned.push((format!("{p}.feed_forward.shared_up_proj"), "BF16", vec![h, si], rng.vec_bf16(h * si, s_lin, 0.0)));
            owned.push((format!("{p}.feed_forward.shared_down_proj"), "BF16", vec![si, h], rng.vec_bf16(si * h, s_lin, 0.0)));
            owned.push((format!("{p}.feed_forward.shared_expert_output_norm.scale"), "F32", vec![h], rng.vec_f32(h, 0.05, 1.0)));
        }
    }

    let refs: Vec<StTensor<'_>> = owned.iter()
        .map(|(n, dt, sh, b)| StTensor { name: n.clone(), dtype: dt, shape: sh.clone(), data: b })
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs)?;

    let mut wmap = BTreeMap::new();
    let mut total_size = 0usize;
    for (n, _, _, b) in &owned {
        wmap.insert(n.clone(), "model.safetensors");
        total_size += b.len();
    }
    let idx = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": wmap
    });
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&idx)?)?;
    Ok(())
}

/// Write a deterministic, spec-exact synthetic `Amazon-FMR/Ergo-dspark` checkpoint (62 tensors for 5L).
pub fn write_synthetic_ergo_dspark(dir: &Path, cfg: &ErgoDsparkConfig, seed: u64) -> Result<()> {
    cfg.validate()?;
    fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg)?)?;

    let mut rng = Sm64(seed);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.num_attention_heads * cfg.head_dim;
    let kvd = cfg.num_key_value_heads * cfg.head_dim;
    let hd = cfg.head_dim;
    let s_lin = 0.08f32 / (h as f32).sqrt();

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push(("fc.weight".into(), "BF16", vec![h, cfg.tap_concat_dim()], rng.vec_bf16(h * cfg.tap_concat_dim(), s_lin, 0.0)));
    owned.push(("hidden_norm.weight".into(), "BF16", vec![h], rng.vec_bf16(h, 0.05, 1.0)));
    owned.push(("norm.weight".into(), "BF16", vec![h], rng.vec_bf16(h, 0.05, 1.0)));
    owned.push(("markov_head.markov_w1.weight".into(), "BF16", vec![cfg.vocab_size, cfg.markov_rank], rng.vec_bf16(cfg.vocab_size * cfg.markov_rank, 0.1, 0.0)));
    owned.push(("markov_head.markov_w2.weight".into(), "BF16", vec![cfg.vocab_size, cfg.markov_rank], rng.vec_bf16(cfg.vocab_size * cfg.markov_rank, 0.1, 0.0)));
    owned.push(("confidence_head.proj.weight".into(), "BF16", vec![1, cfg.conf_in_dim()], rng.vec_bf16(cfg.conf_in_dim(), 0.05, 0.0)));
    owned.push(("confidence_head.proj.bias".into(), "BF16", vec![1], rng.vec_bf16(1, 0.01, 0.5)));

    for i in 0..cfg.num_hidden_layers {
        let lp = format!("layers.{i}");
        owned.push((format!("{lp}.self_attn.q_proj.weight"), "BF16", vec![qd, h], rng.vec_bf16(qd * h, s_lin, 0.0)));
        owned.push((format!("{lp}.self_attn.k_proj.weight"), "BF16", vec![kvd, h], rng.vec_bf16(kvd * h, s_lin, 0.0)));
        owned.push((format!("{lp}.self_attn.v_proj.weight"), "BF16", vec![kvd, h], rng.vec_bf16(kvd * h, s_lin, 0.0)));
        owned.push((format!("{lp}.self_attn.o_proj.weight"), "BF16", vec![h, qd], rng.vec_bf16(h * qd, s_lin, 0.0)));
        owned.push((format!("{lp}.self_attn.q_norm.weight"), "BF16", vec![hd], rng.vec_bf16(hd, 0.05, 1.0)));
        owned.push((format!("{lp}.self_attn.k_norm.weight"), "BF16", vec![hd], rng.vec_bf16(hd, 0.05, 1.0)));
        owned.push((format!("{lp}.input_layernorm.weight"), "BF16", vec![h], rng.vec_bf16(h, 0.05, 1.0)));
        owned.push((format!("{lp}.post_attention_layernorm.weight"), "BF16", vec![h], rng.vec_bf16(h, 0.05, 1.0)));
        owned.push((format!("{lp}.mlp.gate_proj.weight"), "BF16", vec![inter, h], rng.vec_bf16(inter * h, s_lin, 0.0)));
        owned.push((format!("{lp}.mlp.up_proj.weight"), "BF16", vec![inter, h], rng.vec_bf16(inter * h, s_lin, 0.0)));
        owned.push((format!("{lp}.mlp.down_proj.weight"), "BF16", vec![h, inter], rng.vec_bf16(h * inter, s_lin, 0.0)));
    }

    let refs: Vec<StTensor<'_>> = owned.iter()
        .map(|(n, dt, sh, b)| StTensor { name: n.clone(), dtype: dt, shape: sh.clone(), data: b })
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs)?;
    Ok(())
}

/// Build an N-layer bring-up slice pack (`--ergo-slice-pack <src> <dst> [n_layers=4]`),
/// preserving layers `0..n_layers` (dense layer 0 + local MoE + global NoPE MoE), reading
/// exclusively through `ErgoIndex` (`ShardReader`). Fits on a single GB10 (4L = ~43 GB!).
pub fn build_ergo_slice(src_dir: &Path, dst_dir: &Path, n_layers: usize) -> Result<()> {
    let mut cfg = ErgoConfig::from_dir(src_dir)?;
    ensure!(n_layers >= 1 && n_layers <= cfg.num_hidden_layers,
        "slice n_layers={n_layers} out of 1..={}", cfg.num_hidden_layers);
    let idx = ErgoIndex::open(src_dir)?;
    fs::create_dir_all(dst_dir).with_context(|| format!("mkdir {}", dst_dir.display()))?;

    cfg.num_hidden_layers = n_layers;
    if cfg.num_dense_blocks > n_layers {
        cfg.num_dense_blocks = n_layers;
    }
    fs::write(dst_dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    for extra in [
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ] {
        let sp = src_dir.join(extra);
        if sp.exists() {
            fs::copy(&sp, dst_dir.join(extra))?;
        }
    }

    // Stream directly to disk one tensor at a time (avoids 43 GiB host RAM spike on 4L slice!).
    let inv = super::config::expected_ergo_inventory(&cfg);
    let mut header = serde_json::Map::new();
    let mut wmap = BTreeMap::new();
    let mut off = 0u64;
    for (name, dtype, shape) in &inv {
        let e = idx.get(name)?;
        let end = off + e.n_bytes as u64;
        let mut obj = serde_json::Map::new();
        obj.insert("dtype".into(), serde_json::Value::String((*dtype).into()));
        obj.insert("shape".into(), serde_json::Value::Array(
            shape.iter().map(|&d| serde_json::Value::from(d as u64)).collect(),
        ));
        obj.insert("data_offsets".into(), serde_json::Value::Array(vec![
            serde_json::Value::from(off),
            serde_json::Value::from(end),
        ]));
        header.insert(name.clone(), serde_json::Value::Object(obj));
        wmap.insert(name.clone(), "model.safetensors");
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let out_path = dst_dir.join("model.safetensors");
    let mut f = File::create(&out_path).with_context(|| format!("create {}", out_path.display()))?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for (name, _, _) in &inv {
        let bytes = idx.read_raw(name)?;
        f.write_all(&bytes)?;
        drop(bytes);
    }
    f.flush()?;

    let index_json = serde_json::json!({
        "metadata": { "total_size": off },
        "weight_map": wmap
    });
    fs::write(dst_dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&index_json)?)?;
    idx.evict_all();
    Ok(())
}
