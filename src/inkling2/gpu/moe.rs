//! Inkling-2 MoE on the GPU: device weights of one layer's router + routed experts (NVFP4 L0-19 / MXFP8
//! L20-23 of the stock Mini pack, or unfused EXL3 `mul1` quadruples of Inkling-2-Small), the scratch, and
//! the dispatch (kernels/gpu_inkling2/61-64, 67).
//!
//! Contract (f32 in, f32 out, so the trunk's own activation dtype is free):
//!   x [m][H] fp32 = the MoE input (the `mlp_norm` output) -> out [m][H] fp32 = sum_k w_k * expert_k(x).
//!   Router logits in fp32 from the stored bf16 gate (fp32 activations); Mini experts are W4A16 / W8A16 (f16 MMA,
//!   fp32 accumulation, exact weight dequant inside the B fragments); EXL3 experts use orthonormal Hadamard
//!   suh/svh + mul1 trellis dequant inside f16 MMA with fp32 accumulation and EP-contiguous sharding `[e0, e1)`.
//!   Every token row is independent of the other rows (batch-invariant), and a prefill row is bit-identical to the
//!   same token's decode row.

use super::layout;
use super::dptr;
use crate::fp4l::pack::Dt;
use crate::ink2_launch;
use crate::inkling2::config::Inkling2Config;
use crate::inkling2::pack::{ExpFmt, Inkling2Pack, P};
use crate::inkling2::tp::shard::Rank;
use anyhow::{bail, ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// Wave 2 (C15): Opt-in `AdaMoE` dynamic expert pruning (`--moe-prune off|adamoe`, `--adamoe-mass 0.92`).
/// `1.0` (default) = exact bit-identical OFF (all top-8 experts executed).
static ADAMOE_MASS_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
pub fn adamoe_mass() -> f32 { f32::from_bits(ADAMOE_MASS_BITS.load(Ordering::Relaxed)) }
pub fn set_adamoe_mass(mass: f32) { ADAMOE_MASS_BITS.store(mass.to_bits(), Ordering::Relaxed); }
pub fn set_adamoe_from_args(args: &[String]) -> Result<f32> {
    let prune = crate::opt_or_arg(args, "--moe-prune").map(|s| s.trim().to_ascii_lowercase());
    let mass = match prune.as_deref() {
        None | Some("off" | "none" | "0" | "false") => 1.0f32,
        Some("adamoe") => {
            let m = crate::opt_or_arg(args, "--adamoe-mass")
                .map(|s| s.parse::<f32>())
                .transpose()
                .map_err(|e| anyhow::anyhow!("--adamoe-mass: {e}"))?
                .unwrap_or(0.92f32);
            ensure!(m.is_finite() && (0.5..=1.0).contains(&m), "--adamoe-mass {m}: expected float in [0.5, 1.0]");
            m
        }
        Some(other) => bail!("--moe-prune {other}: expected off (default) or adamoe"),
    };
    set_adamoe_mass(mass);
    Ok(mass)
}

/// Wave 3C (Item 6): Opt-in router tail-skip pruning (`--inkling2-tail-skip <thresh>`).
/// `0.0` (default) = exact bit-identical OFF (all top-8 experts executed).
/// When `> 0.0` (e.g. `0.04` or `0.08`), drops tail ranks 6..8 whose unbiased sigmoid score is
/// `<= thresh * sum_top8`, keeping ranks 1..5 always and renormalizing kept weights (changes outputs).
static TAIL_SKIP_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
pub fn tail_skip() -> f32 { f32::from_bits(TAIL_SKIP_BITS.load(Ordering::Relaxed)) }
pub fn set_tail_skip(thresh: f32) { TAIL_SKIP_BITS.store(thresh.to_bits(), Ordering::Relaxed); }
pub fn set_tail_skip_from_args(args: &[String]) -> Result<f32> {
    let thresh = match crate::opt_or_arg(args, "--inkling2-tail-skip") {
        None => 0.0f32,
        Some(raw) => {
            let s = raw.trim();
            if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("false") {
                0.0f32
            } else {
                let v = s.parse::<f32>().map_err(|e| anyhow::anyhow!("--inkling2-tail-skip {s}: {e}"))?;
                ensure!(v.is_finite() && (0.0..=0.25).contains(&v),
                        "--inkling2-tail-skip {v}: expected float in [0.0, 0.25]");
                v
            }
        }
    };
    set_tail_skip(thresh);
    Ok(thresh)
}

/// Wave 3C (Item 7): Opt-in load-time MXFP8 -> NVFP4 transcode (`--inkling2-mxfp8-to-nvfp4`).
/// Default `false` = exact untouched MXFP8 expert weights (Mini L20-23, Small L40-47).
/// When enabled, transcodes MXFP8 routed experts to NVFP4 (`4/6-MSE`, `den = 1536.0`) at load time
/// for both `a16` and `native` paths (-50% weight VRAM/DRAM bandwidth on MXFP8 layers; changes outputs).
static MXFP8_TO_NVFP4: AtomicBool = AtomicBool::new(false);
pub fn mxfp8_to_nvfp4() -> bool { MXFP8_TO_NVFP4.load(Ordering::Relaxed) }
pub fn set_mxfp8_to_nvfp4(on: bool) { MXFP8_TO_NVFP4.store(on, Ordering::Relaxed); }
pub fn set_mxfp8_to_nvfp4_from_args(args: &[String]) -> Result<bool> {
    let on = match crate::opt_or_arg(args, "--inkling2-mxfp8-to-nvfp4") {
        Some(raw) => matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"),
        None => args.iter().any(|a| a == "--inkling2-mxfp8-to-nvfp4"),
    };
    set_mxfp8_to_nvfp4(on);
    Ok(on)
}

const fn build_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        let s = ((b >> 7) & 1) as u32;
        let e = ((b >> 3) & 0xF) as u32;
        let m = (b & 7) as u32;
        if e == 15 && m == 7 {
            lut[b] = f32::NAN;
        } else if e == 0 {
            let mag = (m as f32) * (1.0f32 / 512.0f32);
            lut[b] = if s != 0 { -mag } else { mag };
        } else {
            let bits = (s << 31) | ((e + 120) << 23) | (m << 20);
            lut[b] = f32::from_bits(bits);
        }
        b += 1;
    }
    lut
}

static E4M3_LUT: [f32; 256] = build_e4m3_lut();

/// Exact RNE non-negative `f32 -> E4M3FN` (bit-identical to `actq::cpu::e4m3_rn` for `a >= 0`).
#[inline(always)]
fn e4m3_pos_rn_fast(a: f32) -> (u8, f32) {
    if a <= 0.0 || a.is_nan() { return (0, 0.0); }
    if a >= 448.0 { return (0x7E, 448.0); }
    if a < 0.015625 {
        let c = (a * 512.0f32).round_ties_even() as u8;
        return (c, E4M3_LUT[c as usize]);
    }
    let bits = a.to_bits();
    let mut ee = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant23 = bits & 0x007F_FFFF;
    let mut q = (mant23 >> 20) as i32;
    let round_bit = (mant23 >> 19) & 1;
    let sticky = (mant23 & 0x0007_FFFF) != 0;
    if round_bit != 0 && (sticky || (q & 1) != 0) {
        q += 1;
        if q == 8 {
            q = 0;
            ee += 1;
        }
    }
    let c = (((ee + 7) << 3) | q).min(0x7E) as u8;
    (c, E4M3_LUT[c as usize])
}

/// Exact RNE `f32 -> FP4 E2M1` (bit-identical to `actq::cpu::e2m1_rn` for finite inputs).
#[inline(always)]
fn e2m1_rn_fast(v: f32) -> (u8, f32) {
    let sign: u8 = if v.is_sign_negative() { 8 } else { 0 };
    let a = v.abs();
    let (code, mag) = if a <= 0.25 { (0u8, 0.0f32) }
        else if a < 0.75 { (1, 0.5) }
        else if a <= 1.25 { (2, 1.0) }
        else if a < 1.75 { (3, 1.5) }
        else if a <= 2.50 { (4, 2.0) }
        else if a < 3.50 { (5, 3.0) }
        else if a <= 5.00 { (6, 4.0) }
        else { (7, 6.0) };
    (sign | code, if sign != 0 { -mag } else { mag })
}

/// Transcode one row-major MXFP8 expert weight slice `[n, k]` (`codes: n*k`, `scales: n*(k/32)`)
/// to row-major NVFP4 (`codes: n*(k/2)`, `scales: n*(k/16)`, `amax`, `den = 1536.0`) using
/// per-16-block `fouroversix` MSE selection (optimal ~8.7% rel-RMSE on Inkling-2 MXFP8 layers).
pub fn mxfp8_to_nvfp4_expert(codes: &[u8], scales: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, f32, f32) {
    const DEN: f32 = 1536.0;
    debug_assert_eq!(k % 32, 0);
    debug_assert_eq!(codes.len(), n * k);
    debug_assert_eq!(scales.len(), n * (k / 32));
    let nb32 = scales.len();
    // Pass 1: exact amax exploiting monotonicity of non-NaN E4M3FN magnitude bits `c & 0x7F`
    let mut amax = 0.0f32;
    for b in 0..nb32 {
        let s = scales[b];
        let mut mc = 0u8;
        let blk = &codes[b * 32..b * 32 + 32];
        for &x in blk {
            let m = x & 0x7F;
            if m > mc && m != 0x7F { mc = m; }
        }
        let bm = E4M3_LUT[mc as usize] * crate::inkling2::pack::exp2_ue8m0(s);
        if bm > amax { amax = bm; }
    }
    let mut nv_c = vec![0u8; n * (k / 2)];
    let mut nv_s = vec![0u8; n * (k / 16)];
    if amax == 0.0 {
        return (nv_c, nv_s, 0.0, DEN);
    }
    let outer = amax / DEN;
    let inv_outer = DEN / amax;
    let k6 = inv_outer * (1.0f32 / 6.0f32);
    let k4 = inv_outer * 0.25f32;
    // Pass 2: dequantize each 32-element MXFP8 block into two 16-element NVFP4 blocks with 4/6 MSE selection
    for b in 0..nb32 {
        let es = crate::inkling2::pack::exp2_ue8m0(scales[b]);
        let src32 = &codes[b * 32..b * 32 + 32];
        for half in 0..2 {
            let mut vals = [0.0f32; 16];
            let mut bmax = 0.0f32;
            let src16 = &src32[half * 16..half * 16 + 16];
            for i in 0..16 {
                let v = E4M3_LUT[src16[i] as usize] * es;
                vals[i] = v;
                let av = v.abs();
                if av > bmax { bmax = av; }
            }
            let ob = b * 2 + half;
            if bmax == 0.0 {
                continue;
            }
            let (b6, s6) = e4m3_pos_rn_fast((bmax * k6).min(448.0));
            let (b4, s4) = e4m3_pos_rn_fast((bmax * k4).min(448.0));
            let d6 = s6 * outer;
            let d4 = s4 * outer;
            let i6 = if d6 > 0.0 { 1.0 / d6 } else { 0.0 };
            let i4 = if d4 > 0.0 { 1.0 / d4 } else { 0.0 };
            let mut p6 = [0u8; 8];
            let mut p4 = [0u8; 8];
            let mut mse6 = 0.0f32;
            let mut mse4 = 0.0f32;
            for i in 0..8 {
                let v0 = vals[2 * i];
                let v1 = vals[2 * i + 1];
                let (c60, q60) = e2m1_rn_fast(v0 * i6);
                let (c61, q61) = e2m1_rn_fast(v1 * i6);
                p6[i] = c60 | (c61 << 4);
                let e60 = q60 * d6 - v0;
                let e61 = q61 * d6 - v1;
                mse6 += e60 * e60 + e61 * e61;

                let (c40, q40) = e2m1_rn_fast(v0 * i4);
                let (c41, q41) = e2m1_rn_fast(v1 * i4);
                p4[i] = c40 | (c41 << 4);
                let e40 = q40 * d4 - v0;
                let e41 = q41 * d4 - v1;
                mse4 += e40 * e40 + e41 * e41;
            }
            if mse4 < mse6 {
                nv_c[ob * 8..ob * 8 + 8].copy_from_slice(&p4);
                nv_s[ob] = b4;
            } else {
                nv_c[ob * 8..ob * 8 + 8].copy_from_slice(&p6);
                nv_s[ob] = b6;
            }
        }
    }
    (nv_c, nv_s, amax, DEN)
}

pub const E: usize = 128;
pub const TOPK: usize = 8;
pub const H: usize = 2304;
pub const INTER: usize = 1152;
/// Prefill: compact rows per tile (the tile kernels' CTA height).
pub const PF_ROWS: usize = 64;
/// Router-logit tokens per CTA row at prefill.
const ROUTER_TPB: usize = 32;
const EXL3_MUL1_CONST: i32 = 0x83DCD12Du32 as i32;

pub struct ExpertsDev {
    pub fmt: ExpFmt,
    pub w13: CudaSlice<u8>,
    pub s13: CudaSlice<u8>,
    pub w2: CudaSlice<u8>,
    pub s2: CudaSlice<u8>,
    /// NVFP4: [E][2] = {w13 amax/den, w2 amax/den}; MXFP8: unused ([2] ones).
    pub gs: CudaSlice<f32>,
}

/// EXL3 `mul1` routed experts held by this rank (local experts `0..e_local` = global `e0..e0+e_local`).
pub struct Exl3ExpertsDev {
    pub k_gu: usize,
    pub k_dn: usize,
    pub tr_g: CudaSlice<u16>,
    pub suh_g: CudaSlice<u16>,
    pub svh_g: CudaSlice<u16>,
    pub tr_u: CudaSlice<u16>,
    pub suh_u: CudaSlice<u16>,
    pub svh_u: CudaSlice<u16>,
    pub tr_d: CudaSlice<u16>,
    pub suh_d: CudaSlice<u16>,
    pub svh_d: CudaSlice<u16>,
}

/// Shared 6 KiB PWV5 codebook tables (`lut_fp16[2048]` + `lut_e4m3[2048]`) uploaded once per model.
pub struct Tfq5Luts {
    pub lut_fp16: CudaSlice<u16>,
    pub lut_e4m3: CudaSlice<u8>,
}

impl Tfq5Luts {
    pub fn load(dev: &Arc<CudaDevice>, dir: &std::path::Path) -> Result<Arc<Self>> {
        let tables = crate::kimi31::tfq5::load_tables(dir)?;
        Ok(Arc::new(Self {
            lut_fp16: dev.htod_sync_copy(&tables.lut_fp16)?,
            lut_e4m3: dev.htod_sync_copy(&tables.lut_e4m3)?,
        }))
    }
}

/// Variable-rate Asymmetric TFQ5 routed experts held by this rank (128-block inner-TP `[c0, c1)` across all `n_experts`).
pub struct Tfq5ExpertsDev {
    pub w1_w: CudaSlice<u32>,
    pub w1_word_offs: CudaSlice<u64>,
    pub w1_rx2: CudaSlice<u8>,
    pub w1_scales: CudaSlice<u16>,
    pub w1_su: CudaSlice<u16>,
    pub w1_sv: CudaSlice<u16>,
    pub w3_w: CudaSlice<u32>,
    pub w3_word_offs: CudaSlice<u64>,
    pub w3_rx2: CudaSlice<u8>,
    pub w3_scales: CudaSlice<u16>,
    pub w3_su: CudaSlice<u16>,
    pub w3_sv: CudaSlice<u16>,
    pub w2_w: CudaSlice<u32>,
    pub w2_word_offs: CudaSlice<u64>,
    pub w2_rx2: CudaSlice<u8>,
    pub w2_scales: CudaSlice<u16>,
    pub w2_su: CudaSlice<u16>,
    pub w2_sv: CudaSlice<u16>,
    pub avg_bpw: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub luts: Arc<Tfq5Luts>,
}

impl ExpertsDev {
    /// Weight bytes one expert streams per use (gate|up, down; codes + scales).
    pub fn bytes_per_expert(&self) -> (usize, usize) {
        match self.fmt {
            ExpFmt::Nvfp4 => (2 * INTER * H / 2 + 2 * INTER * H / 16, H * INTER / 2 + H * INTER / 16),
            ExpFmt::Mxfp8 => (2 * INTER * H + 2 * INTER * H / 32, H * INTER + H * INTER / 32),
            ExpFmt::Exl3 { k_gu, k_dn } => (
                2 * ((4608 / 16) * (2304 / 16) * k_gu * 2 + (4608 + 2304) * 2),
                (2304 / 16) * (4608 / 16) * k_dn * 2 + (2304 + 4608) * 2,
            ),
            ExpFmt::Tfq5 => (
                2 * (2304 * 4608 / 4 + (2304 / 128) * (4608 / 128) * 2 + (4608 + 2304) * 2),
                4608 * 2304 / 4 + (4608 / 128) * (2304 / 128) * 2 + (2304 + 4608) * 2,
            ),
        }
    }
}

pub struct MoeLayerDev {
    pub layer: usize,
    /// router gate weight [n_experts][hidden] bf16 row-major
    pub router_w: CudaSlice<u16>,
    pub router_b: CudaSlice<f32>,
    pub ex: ExpertsDev,
    /// EXL3 `mul1` expert tensors (Some iff `ex.fmt` is `ExpFmt::Exl3`).
    pub exl3: Option<Exl3ExpertsDev>,
    /// Variable-rate Asymmetric TFQ5 expert tensors (Some iff `ex.fmt` is `ExpFmt::Tfq5`).
    pub tfq5: Option<Tfq5ExpertsDev>,
    /// inner channels held (INTER at TP1 / EXL3 EP; a TP rank's whole-block slice [c0, c1))
    pub inner: usize,
    pub hidden: usize,
    pub n_experts: usize,
    /// Global expert range `[e0, e0 + e_local)` owned by this rank.
    pub e0: usize,
    pub e_local: usize,
}

fn bf16_bits(st: &crate::fp4l::pack::StDir, name: &str) -> Result<Vec<u16>> {
    st.read_u16(name)
}

fn raw_u16(st: &crate::fp4l::pack::StDir, name: &str, expect_dt: Dt, expect_elems: usize) -> Result<Vec<u16>> {
    let tr = st.get(name)?;
    ensure!(tr.dtype == expect_dt, "{name}: expected {expect_dt:?}, got {:?}", tr.dtype);
    ensure!(tr.len == (expect_elems * 2) as u64, "{name}: byte len {} != {}", tr.len, expect_elems * 2);
    st.read_u16(name)
}

impl MoeLayerDev {
    pub fn load(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize) -> Result<MoeLayerDev> {
        let c = &pack.cfg;
        let rk = Rank::solo_for_cfg(c);
        Self::load_for_rank(dev, pack, l, &rk)
    }

    pub fn load_for_rank(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize, rk: &Rank) -> Result<MoeLayerDev> {
        Self::load_for_rank_with_tfq5_luts(dev, pack, l, rk, None)
    }

    pub fn load_for_rank_with_tfq5_luts(
        dev: &Arc<CudaDevice>,
        pack: &Inkling2Pack,
        l: usize,
        rk: &Rank,
        luts: Option<Arc<Tfq5Luts>>,
    ) -> Result<MoeLayerDev> {
        match pack.exp_fmt[l] {
            ExpFmt::Exl3 { k_gu, k_dn } => Self::load_exl3(dev, pack, l, rk.e0, rk.e1, k_gu, k_dn),
            ExpFmt::Tfq5 => Self::load_tfq5(dev, pack, l, rk.c0, rk.c1, luts),
            ExpFmt::Nvfp4 | ExpFmt::Mxfp8 => Self::load_range(dev, pack, l, rk.c0, rk.c1),
        }
    }

    /// Load variable-rate Asymmetric TFQ5 routed experts (`moe_L{l:02}.tffp5`), inner-TP slice `[c0, c1)` (128-aligned).
    pub fn load_tfq5(
        dev: &Arc<CudaDevice>,
        pack: &Inkling2Pack,
        l: usize,
        c0: usize,
        c1: usize,
        luts: Option<Arc<Tfq5Luts>>,
    ) -> Result<MoeLayerDev> {
        let c = &pack.cfg;
        let (h, inter, ne) = (c.hidden, c.inter, c.n_experts);
        ensure!(
            h % 128 == 0 && inter % 128 == 0 && c.topk == TOPK && ne <= 512,
            "inkling2 TFQ5 MoE: unsupported shape hidden={h} inter={inter} experts={ne} topk={}",
            c.topk
        );
        ensure!(
            c0 < c1 && c1 <= inter && c0 % 128 == 0 && c1 % 128 == 0,
            "inkling2 TFQ5 MoE: inner slice [{c0}, {c1}) not whole 128-blocks of {inter}"
        );
        let inner = c1 - c0;
        let st = &pack.st;
        let p = format!("{P}layers.{l}.mlp.");
        let router_w = dev.htod_sync_copy(&bf16_bits(st, &format!("{p}gate.weight"))?)?;
        let router_b = dev.htod_sync_copy(&pack.plain(&format!("{p}gate.bias"))?)?;
        let luts = match luts {
            Some(x) => x,
            None => Tfq5Luts::load(dev, &pack.dir)?,
        };
        let lp = crate::kimi31::tfq5::tfq5_layer_path(&pack.dir, l);
        let rd = crate::kimi31::tfq5::KimiTfp5Reader::open(&lp)?;
        let host = rd.load_tp_slice(ne, c0, c1, h, inter)?;
        drop(rd);

        let rx2_sum: u64 = host.w1_rx2.iter().chain(&host.w3_rx2).chain(&host.w2_rx2).map(|&r| r as u64).sum();
        let avg_bpw = (rx2_sum as f64 / (6.0 * ne as f64)) as f32;

        let tfq5 = Tfq5ExpertsDev {
            w1_w: dev.htod_sync_copy(&host.w1_w)?,
            w1_word_offs: dev.htod_sync_copy(&host.w1_word_offs)?,
            w1_rx2: dev.htod_sync_copy(&host.w1_rx2)?,
            w1_scales: dev.htod_sync_copy(&host.w1_scales)?,
            w1_su: dev.htod_sync_copy(&host.w1_su)?,
            w1_sv: dev.htod_sync_copy(&host.w1_sv)?,
            w3_w: dev.htod_sync_copy(&host.w3_w)?,
            w3_word_offs: dev.htod_sync_copy(&host.w3_word_offs)?,
            w3_rx2: dev.htod_sync_copy(&host.w3_rx2)?,
            w3_scales: dev.htod_sync_copy(&host.w3_scales)?,
            w3_su: dev.htod_sync_copy(&host.w3_su)?,
            w3_sv: dev.htod_sync_copy(&host.w3_sv)?,
            w2_w: dev.htod_sync_copy(&host.w2_w)?,
            w2_word_offs: dev.htod_sync_copy(&host.w2_word_offs)?,
            w2_rx2: dev.htod_sync_copy(&host.w2_rx2)?,
            w2_scales: dev.htod_sync_copy(&host.w2_scales)?,
            w2_su: dev.htod_sync_copy(&host.w2_su)?,
            w2_sv: dev.htod_sync_copy(&host.w2_sv)?,
            avg_bpw,
            gate_softcap: c.gate_softcap,
            up_softcap: c.up_softcap,
            luts,
        };
        drop(host);
        if (l + 1) % 8 == 0 {
            crate::dsv41::tp::mem::trim(dev);
        }
        let dummy_u8 = || dev.alloc_zeros::<u8>(1);
        let ex = ExpertsDev {
            fmt: ExpFmt::Tfq5,
            w13: dummy_u8()?, s13: dummy_u8()?, w2: dummy_u8()?, s2: dummy_u8()?,
            gs: dev.alloc_zeros::<f32>(1)?,
        };
        Ok(MoeLayerDev {
            layer: l,
            router_w,
            router_b,
            ex,
            exl3: None,
            tfq5: Some(tfq5),
            inner,
            hidden: h,
            n_experts: ne,
            e0: 0,
            e_local: ne,
        })
    }

    /// Load EXL3 `mul1` routed experts `[e0, e1)` for layer `l`.
    pub fn load_exl3(
        dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize, e0: usize, e1: usize, k_gu: usize, k_dn: usize,
    ) -> Result<MoeLayerDev> {
        let c = &pack.cfg;
        let (h, inter, ne) = (c.hidden, c.inter, c.n_experts);
        ensure!(h % 128 == 0 && inter % 128 == 0 && c.topk == TOPK,
                "inkling2 EXL3 MoE: hidden {h}, inter {inter}, topk {} must be multiples of 128 / top-{TOPK}", c.topk);
        ensure!(e0 < e1 && e1 <= ne, "inkling2 EXL3 MoE: expert range [{e0}, {e1}) out of {ne}");
        let e_local = e1 - e0;
        let st = &pack.st;
        let p = format!("{P}layers.{l}.mlp.");
        let router_w = dev.htod_sync_copy(&bf16_bits(st, &format!("{p}gate.weight"))?)?;
        let router_b = dev.htod_sync_copy(&pack.plain(&format!("{p}gate.bias"))?)?;

        let tr_gu_elems = (h / 16) * (inter / 16) * k_gu;
        let tr_dn_elems = (inter / 16) * (h / 16) * k_dn;

        let load_proj = |proj: &str, k: usize, n: usize, tr_elems: usize| -> Result<(CudaSlice<u16>, CudaSlice<u16>, CudaSlice<u16>)> {
            let mut tr_all = vec![0u16; e_local * tr_elems];
            let mut suh_all = vec![0u16; e_local * k];
            let mut svh_all = vec![0u16; e_local * n];
            let workers = e_local.min(8).max(1);
            let per = e_local.div_ceil(workers);
            let errs: Vec<Result<()>> = std::thread::scope(|sco| {
                let mut hs = Vec::with_capacity(workers);
                for (wi, ((tc_chunk, sc_chunk), vc_chunk)) in tr_all.chunks_mut(per * tr_elems)
                    .zip(suh_all.chunks_mut(per * k))
                    .zip(svh_all.chunks_mut(per * n))
                    .enumerate()
                {
                    let le0 = wi * per;
                    let p_ref = p.as_str();
                    hs.push(sco.spawn(move || -> Result<()> {
                        for (off, ((tc, sc), vc)) in tc_chunk.chunks_mut(tr_elems)
                            .zip(sc_chunk.chunks_mut(k))
                            .zip(vc_chunk.chunks_mut(n))
                            .enumerate()
                        {
                            let ge = e0 + le0 + off;
                            let base = format!("{p_ref}experts.{ge}.{proj}");
                            let mb = st.raw(&format!("{base}.mul1"))?;
                            ensure!(mb.len() == 4 && i32::from_le_bytes(mb[..4].try_into().unwrap()) == EXL3_MUL1_CONST,
                                    "{base}.mul1: unsupported codebook (expected 0x83DCD12D)");
                            let tr = raw_u16(st, &format!("{base}.trellis"), Dt::I16, tr_elems)?;
                            let suh = raw_u16(st, &format!("{base}.suh"), Dt::F16, k)?;
                            let svh = raw_u16(st, &format!("{base}.svh"), Dt::F16, n)?;
                            tc.copy_from_slice(&tr);
                            sc.copy_from_slice(&suh);
                            vc.copy_from_slice(&svh);
                        }
                        Ok(())
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in errs { r?; }
            Ok((dev.htod_sync_copy(&tr_all)?, dev.htod_sync_copy(&suh_all)?, dev.htod_sync_copy(&svh_all)?))
        };

        let (tr_g, suh_g, svh_g) = load_proj("gate_proj", h, inter, tr_gu_elems)?;
        let (tr_u, suh_u, svh_u) = load_proj("up_proj", h, inter, tr_gu_elems)?;
        let (tr_d, suh_d, svh_d) = load_proj("down_proj", inter, h, tr_dn_elems)?;
        if (l + 1) % 8 == 0 {
            crate::dsv41::tp::mem::trim(dev);
        }
        let dummy_u8 = || dev.alloc_zeros::<u8>(1);
        let ex = ExpertsDev {
            fmt: ExpFmt::Exl3 { k_gu, k_dn },
            w13: dummy_u8()?, s13: dummy_u8()?, w2: dummy_u8()?, s2: dummy_u8()?,
            gs: dev.alloc_zeros::<f32>(1)?,
        };
        let exl3 = Exl3ExpertsDev { k_gu, k_dn, tr_g, suh_g, svh_g, tr_u, suh_u, svh_u, tr_d, suh_d, svh_d };
        Ok(MoeLayerDev { layer: l, router_w, router_b, ex, exl3: Some(exl3), tfq5: None, inner: inter, hidden: h, n_experts: ne, e0, e_local })
    }

    /// S-INK2-TP2 + Small NVFP4/MXFP8: every expert's inner channels [c0, c1) only (gate / up rows 2c0..2c1 of the
    /// interleaved w13, down columns c0..c1); kernels see N = 2 (c1 - c0), K = c1 - c0. Supports both full packs
    /// (fast partial per-expert reads on head) and `inner_tp` presliced node shard directories!
    pub fn load_range(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize, c0: usize, c1: usize) -> Result<MoeLayerDev> {
        let c = &pack.cfg;
        let (h, inter, ne) = (c.hidden, c.inter, c.n_experts);
        ensure!(h % 64 == 0 && inter % 64 == 0 && c.topk == TOPK && ne <= 384,
                "inkling2 MoE: unsupported shape hidden={h} inter={inter} experts={ne} topk={}", c.topk);
        ensure!(c0 < c1 && c1 <= inter && c0 % 64 == 0 && c1 % 64 == 0,
                "inkling2 MoE: inner slice [{c0}, {c1}) not whole 64-blocks of {inter}");
        let inner = c1 - c0;
        let full = inner == inter;
        let st = &pack.st;
        let p = format!("{P}layers.{l}.mlp.");
        let router_w = dev.htod_sync_copy(&bf16_bits(st, &format!("{p}gate.weight"))?)?;
        let router_b = dev.htod_sync_copy(&pack.plain(&format!("{p}gate.bias"))?)?;
        let fmt = pack.exp_fmt[l];
        let (n13, k13, n2, k2) = (2 * inter, h, h, inter);
        let (sn13, sk2) = (2 * inner, inner);
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 12).min(ne);
        let per_w = ne.div_ceil(workers);
        let ex = match fmt {
            ExpFmt::Nvfp4 => {
                let mut gsv = vec![0f32; 2 * ne];
                let mut out = Vec::new();
                for (pi, (proj, n, k, on, ok)) in [("w13", n13, k13, sn13, k13), ("w2", n2, k2, n2, sk2)].into_iter().enumerate() {
                    let b = format!("{p}experts.{proj}_weight");
                    let sb_name = format!("{b}_scale");
                    let amax = pack.plain(&format!("{b}_amax"))?;
                    let den = pack.plain(&format!("{b}_outer_scale_denominator"))?[0];
                    for e in 0..ne { gsv[2 * e + pi] = amax[e] / den; }
                    let presliced = pack.is_inner_presliced(&b);
                    if presliced {
                        ensure!(pack.inner_range() == (c0, c1),
                                "{b}: presliced inner range {:?} != requested [{c0}, {c1})", pack.inner_range());
                    }
                    let (oce, ose) = (on * ok / 2, on * ok / 16);
                    let mut w = vec![0u8; ne * oce];
                    let mut s = vec![0u8; ne * ose];
                    if presliced || full {
                        let codes = st.raw(&b)?;
                        let scales = st.raw(&sb_name)?;
                        let (codes, scales) = (codes.as_slice(), scales.as_slice());
                        std::thread::scope(|sco| {
                            for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                                let e_start = wi * per_w;
                                sco.spawn(move || {
                                    for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                        let e = e_start + off;
                                        let cc_s = &codes[e * oce..(e + 1) * oce];
                                        let ss_s = &scales[e * ose..(e + 1) * ose];
                                        if proj == "w13" {
                                            let cc = layout::w13_tile_rows(cc_s, on, ok / 2);
                                            let ss = layout::w13_tile_rows(ss_s, on, ok / 16);
                                            layout::nv4_frag_into(&cc, &ss, on, ok, wc, sc);
                                        } else {
                                            layout::nv4_frag_into(cc_s, ss_s, on, ok, wc, sc);
                                        }
                                    }
                                });
                            }
                        });
                    } else if proj == "w13" {
                        // Fast partial NVMe read: only read rows [2*c0, 2*c1) of each expert (saves 7.2x I/O on head!)
                        let (ce, se) = (n * k / 2, n * k / 16);
                        let (rb, sb) = (k / 2, k / 16);
                        let (c_off, s_off) = (2 * c0 * rb, 2 * c0 * sb);
                        let errs: Vec<Result<()>> = std::thread::scope(|sco| {
                            let mut hs = Vec::with_capacity(workers);
                            for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                                let e_start = wi * per_w;
                                let (b_ref, sb_ref) = (b.as_str(), sb_name.as_str());
                                hs.push(sco.spawn(move || -> Result<()> {
                                    for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                        let e = e_start + off;
                                        let cc_raw = st.raw_range(b_ref, (e * ce + c_off) as u64, (e * ce + c_off + oce) as u64)?;
                                        let ss_raw = st.raw_range(sb_ref, (e * se + s_off) as u64, (e * se + s_off + ose) as u64)?;
                                        let cc = layout::w13_tile_rows(&cc_raw, on, ok / 2);
                                        let ss = layout::w13_tile_rows(&ss_raw, on, ok / 16);
                                        layout::nv4_frag_into(&cc, &ss, on, ok, wc, sc);
                                    }
                                    Ok(())
                                }));
                            }
                            hs.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in errs { r?; }
                    } else {
                        // w2 column slice: stream 32-expert chunks so temp host RAM stays small
                        let (ce, se) = (n * k / 2, n * k / 16);
                        let (rb, sb) = (k / 2, k / 16);
                        let chunk_e = 32usize.min(ne);
                        for e0 in (0..ne).step_by(chunk_e) {
                            let cnt = (ne - e0).min(chunk_e);
                            let codes = st.raw_range(&b, (e0 * ce) as u64, ((e0 + cnt) * ce) as u64)?;
                            let scales = st.raw_range(&sb_name, (e0 * se) as u64, ((e0 + cnt) * se) as u64)?;
                            let (codes, scales) = (codes.as_slice(), scales.as_slice());
                            let w_sl = &mut w[e0 * oce..(e0 + cnt) * oce];
                            let s_sl = &mut s[e0 * ose..(e0 + cnt) * ose];
                            let per_c = cnt.div_ceil(workers);
                            std::thread::scope(|sco| {
                                for (wi, (wc_blk, sc_blk)) in w_sl.chunks_mut(per_c * oce).zip(s_sl.chunks_mut(per_c * ose)).enumerate() {
                                    let le0 = wi * per_c;
                                    sco.spawn(move || {
                                        for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                            let le = le0 + off;
                                            let cc = crate::inkling2::tp::shard::byte_cols(&codes[le * ce..(le + 1) * ce], rb, c0 / 2, c1 / 2);
                                            let ss = crate::inkling2::tp::shard::byte_cols(&scales[le * se..(le + 1) * se], sb, c0 / 16, c1 / 16);
                                            layout::nv4_frag_into(&cc, &ss, on, ok, wc, sc);
                                        }
                                    });
                                }
                            });
                        }
                    }
                    out.push((dev.htod_sync_copy(&w)?, dev.htod_sync_copy(&s)?));
                }
                let (w2, s2) = out.pop().unwrap();
                let (w13, s13) = out.pop().unwrap();
                ExpertsDev { fmt, w13, s13, w2, s2, gs: dev.htod_sync_copy(&gsv)? }
            }
            ExpFmt::Mxfp8 if mxfp8_to_nvfp4() => {
                // Item 7 opt-in: transcode MXFP8 experts -> NVFP4 (4/6 MSE, den=1536) at load time
                let mut gsv = vec![0f32; 2 * ne];
                let mut out = Vec::new();
                for (pi, (proj, n, k, on, ok)) in [("w13", n13, k13, sn13, k13), ("w2", n2, k2, n2, sk2)].into_iter().enumerate() {
                    let b = format!("{p}experts.{proj}_weight");
                    let sb_name = format!("{b}_scale");
                    let presliced = pack.is_inner_presliced(&b);
                    if presliced {
                        ensure!(pack.inner_range() == (c0, c1),
                                "{b}: presliced inner range {:?} != requested [{c0}, {c1})", pack.inner_range());
                    }
                    let (in_oce, in_ose) = (on * ok, on * ok / 32);
                    let (oce, ose) = (on * ok / 2, on * ok / 16);
                    let mut w = vec![0u8; ne * oce];
                    let mut s = vec![0u8; ne * ose];
                    let mut gs_proj = vec![0f32; ne];
                    if presliced || full {
                        let codes = st.raw(&b)?;
                        let scales = st.raw(&sb_name)?;
                        ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
                        let (codes, scales) = (codes.as_slice(), scales.as_slice());
                        std::thread::scope(|sco| {
                            for (wi, ((wc_blk, sc_blk), gs_blk)) in w.chunks_mut(per_w * oce)
                                .zip(s.chunks_mut(per_w * ose))
                                .zip(gs_proj.chunks_mut(per_w))
                                .enumerate()
                            {
                                let e_start = wi * per_w;
                                sco.spawn(move || {
                                    for (off, ((wc, sc), gslot)) in wc_blk.chunks_mut(oce)
                                        .zip(sc_blk.chunks_mut(ose))
                                        .zip(gs_blk.iter_mut())
                                        .enumerate()
                                    {
                                        let e = e_start + off;
                                        let cc_s = &codes[e * in_oce..(e + 1) * in_oce];
                                        let ss_s = &scales[e * in_ose..(e + 1) * in_ose];
                                        let (nvc, nvs, amax, den) = mxfp8_to_nvfp4_expert(cc_s, ss_s, on, ok);
                                        *gslot = amax / den;
                                        if proj == "w13" {
                                            let cc = layout::w13_tile_rows(&nvc, on, ok / 2);
                                            let ss = layout::w13_tile_rows(&nvs, on, ok / 16);
                                            layout::nv4_frag_into(&cc, &ss, on, ok, wc, sc);
                                        } else {
                                            layout::nv4_frag_into(&nvc, &nvs, on, ok, wc, sc);
                                        }
                                    }
                                });
                            }
                        });
                    } else if proj == "w13" {
                        let (ce, se) = (n * k, n * k / 32);
                        let (rb, sb) = (k, k / 32);
                        let (c_off, s_off) = (2 * c0 * rb, 2 * c0 * sb);
                        let errs: Vec<Result<()>> = std::thread::scope(|sco| {
                            let mut hs = Vec::with_capacity(workers);
                            for (wi, ((wc_blk, sc_blk), gs_blk)) in w.chunks_mut(per_w * oce)
                                .zip(s.chunks_mut(per_w * ose))
                                .zip(gs_proj.chunks_mut(per_w))
                                .enumerate()
                            {
                                let e_start = wi * per_w;
                                let (b_ref, sb_ref) = (b.as_str(), sb_name.as_str());
                                hs.push(sco.spawn(move || -> Result<()> {
                                    for (off, ((wc, sc), gslot)) in wc_blk.chunks_mut(oce)
                                        .zip(sc_blk.chunks_mut(ose))
                                        .zip(gs_blk.iter_mut())
                                        .enumerate()
                                    {
                                        let e = e_start + off;
                                        let cc_raw = st.raw_range(b_ref, (e * ce + c_off) as u64, (e * ce + c_off + in_oce) as u64)?;
                                        let ss_raw = st.raw_range(sb_ref, (e * se + s_off) as u64, (e * se + s_off + in_ose) as u64)?;
                                        ensure!(!ss_raw.contains(&0xFF), "{sb_ref}: a UE8M0 NaN scale (0xFF)");
                                        let (nvc, nvs, amax, den) = mxfp8_to_nvfp4_expert(&cc_raw, &ss_raw, on, ok);
                                        *gslot = amax / den;
                                        let cc = layout::w13_tile_rows(&nvc, on, ok / 2);
                                        let ss = layout::w13_tile_rows(&nvs, on, ok / 16);
                                        layout::nv4_frag_into(&cc, &ss, on, ok, wc, sc);
                                    }
                                    Ok(())
                                }));
                            }
                            hs.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in errs { r?; }
                    } else {
                        let (ce, se) = (n * k, n * k / 32);
                        let (rb, sb) = (k, k / 32);
                        let chunk_e = 24usize.min(ne);
                        for e0 in (0..ne).step_by(chunk_e) {
                            let cnt = (ne - e0).min(chunk_e);
                            let codes = st.raw_range(&b, (e0 * ce) as u64, ((e0 + cnt) * ce) as u64)?;
                            let scales = st.raw_range(&sb_name, (e0 * se) as u64, ((e0 + cnt) * se) as u64)?;
                            ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
                            let (codes, scales) = (codes.as_slice(), scales.as_slice());
                            let w_sl = &mut w[e0 * oce..(e0 + cnt) * oce];
                            let s_sl = &mut s[e0 * ose..(e0 + cnt) * ose];
                            let gs_sl = &mut gs_proj[e0..e0 + cnt];
                            let per_c = cnt.div_ceil(workers);
                            std::thread::scope(|sco| {
                                for (wi, ((wc_blk, sc_blk), gs_blk)) in w_sl.chunks_mut(per_c * oce)
                                    .zip(s_sl.chunks_mut(per_c * ose))
                                    .zip(gs_sl.chunks_mut(per_c))
                                    .enumerate()
                                {
                                    let le0 = wi * per_c;
                                    sco.spawn(move || {
                                        for (off, ((wc, sc), gslot)) in wc_blk.chunks_mut(oce)
                                            .zip(sc_blk.chunks_mut(ose))
                                            .zip(gs_blk.iter_mut())
                                            .enumerate()
                                        {
                                            let le = le0 + off;
                                            let cc = crate::inkling2::tp::shard::byte_cols(&codes[le * ce..(le + 1) * ce], rb, c0, c1);
                                            let ss = crate::inkling2::tp::shard::byte_cols(&scales[le * se..(le + 1) * se], sb, c0 / 32, c1 / 32);
                                            let (nvc, nvs, amax, den) = mxfp8_to_nvfp4_expert(&cc, &ss, on, ok);
                                            *gslot = amax / den;
                                            layout::nv4_frag_into(&nvc, &nvs, on, ok, wc, sc);
                                        }
                                    });
                                }
                            });
                        }
                    }
                    for e in 0..ne { gsv[2 * e + pi] = gs_proj[e]; }
                    out.push((dev.htod_sync_copy(&w)?, dev.htod_sync_copy(&s)?));
                }
                let (w2, s2) = out.pop().unwrap();
                let (w13, s13) = out.pop().unwrap();
                ExpertsDev { fmt: ExpFmt::Nvfp4, w13, s13, w2, s2, gs: dev.htod_sync_copy(&gsv)? }
            }
            ExpFmt::Mxfp8 => {
                let mut out = Vec::new();
                for (proj, n, k, on, ok) in [("w13", n13, k13, sn13, k13), ("w2", n2, k2, n2, sk2)] {
                    let b = format!("{p}experts.{proj}_weight");
                    let sb_name = format!("{b}_scale");
                    let presliced = pack.is_inner_presliced(&b);
                    if presliced {
                        ensure!(pack.inner_range() == (c0, c1),
                                "{b}: presliced inner range {:?} != requested [{c0}, {c1})", pack.inner_range());
                    }
                    let (oce, ose) = (on * ok, on * ok / 32);
                    let mut w = vec![0u8; ne * oce];
                    let mut s = vec![0u8; ne * ose];
                    if presliced || full {
                        let codes = st.raw(&b)?;
                        let scales = st.raw(&sb_name)?;
                        ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
                        let (codes, scales) = (codes.as_slice(), scales.as_slice());
                        std::thread::scope(|sco| {
                            for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                                let e_start = wi * per_w;
                                sco.spawn(move || {
                                    for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                        let e = e_start + off;
                                        let cc_s = &codes[e * oce..(e + 1) * oce];
                                        let ss_s = &scales[e * ose..(e + 1) * ose];
                                        if proj == "w13" {
                                            let cc = layout::w13_tile_rows(cc_s, on, ok);
                                            let ss = layout::w13_tile_rows(ss_s, on, ok / 32);
                                            layout::mx8_frag_into(&cc, &ss, on, ok, wc, sc);
                                        } else {
                                            layout::mx8_frag_into(cc_s, ss_s, on, ok, wc, sc);
                                        }
                                    }
                                });
                            }
                        });
                    } else if proj == "w13" {
                        let (ce, se) = (n * k, n * k / 32);
                        let (rb, sb) = (k, k / 32);
                        let (c_off, s_off) = (2 * c0 * rb, 2 * c0 * sb);
                        let errs: Vec<Result<()>> = std::thread::scope(|sco| {
                            let mut hs = Vec::with_capacity(workers);
                            for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                                let e_start = wi * per_w;
                                let (b_ref, sb_ref) = (b.as_str(), sb_name.as_str());
                                hs.push(sco.spawn(move || -> Result<()> {
                                    for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                        let e = e_start + off;
                                        let cc_raw = st.raw_range(b_ref, (e * ce + c_off) as u64, (e * ce + c_off + oce) as u64)?;
                                        let ss_raw = st.raw_range(sb_ref, (e * se + s_off) as u64, (e * se + s_off + ose) as u64)?;
                                        ensure!(!ss_raw.contains(&0xFF), "{sb_ref}: a UE8M0 NaN scale (0xFF)");
                                        let cc = layout::w13_tile_rows(&cc_raw, on, ok);
                                        let ss = layout::w13_tile_rows(&ss_raw, on, ok / 32);
                                        layout::mx8_frag_into(&cc, &ss, on, ok, wc, sc);
                                    }
                                    Ok(())
                                }));
                            }
                            hs.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in errs { r?; }
                    } else {
                        let (ce, se) = (n * k, n * k / 32);
                        let (rb, sb) = (k, k / 32);
                        let chunk_e = 24usize.min(ne);
                        for e0 in (0..ne).step_by(chunk_e) {
                            let cnt = (ne - e0).min(chunk_e);
                            let codes = st.raw_range(&b, (e0 * ce) as u64, ((e0 + cnt) * ce) as u64)?;
                            let scales = st.raw_range(&sb_name, (e0 * se) as u64, ((e0 + cnt) * se) as u64)?;
                            ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
                            let (codes, scales) = (codes.as_slice(), scales.as_slice());
                            let w_sl = &mut w[e0 * oce..(e0 + cnt) * oce];
                            let s_sl = &mut s[e0 * ose..(e0 + cnt) * ose];
                            let per_c = cnt.div_ceil(workers);
                            std::thread::scope(|sco| {
                                for (wi, (wc_blk, sc_blk)) in w_sl.chunks_mut(per_c * oce).zip(s_sl.chunks_mut(per_c * ose)).enumerate() {
                                    let le0 = wi * per_c;
                                    sco.spawn(move || {
                                        for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                            let le = le0 + off;
                                            let cc = crate::inkling2::tp::shard::byte_cols(&codes[le * ce..(le + 1) * ce], rb, c0, c1);
                                            let ss = crate::inkling2::tp::shard::byte_cols(&scales[le * se..(le + 1) * se], sb, c0 / 32, c1 / 32);
                                            layout::mx8_frag_into(&cc, &ss, on, ok, wc, sc);
                                        }
                                    });
                                }
                            });
                        }
                    }
                    out.push((dev.htod_sync_copy(&w)?, dev.htod_sync_copy(&s)?));
                }
                let (w2, s2) = out.pop().unwrap();
                let (w13, s13) = out.pop().unwrap();
                ExpertsDev { fmt, w13, s13, w2, s2, gs: dev.htod_sync_copy(&vec![1f32; 2 * ne])? }
            }
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => bail!("inkling2 MoE load_range called on EXL3/TFQ5 layer {l}; use load_for_rank"),
        };
        if ne >= 256 && (l + 1) % 8 == 0 {
            crate::dsv41::tp::mem::trim(dev);
        }
        Ok(MoeLayerDev { layer: l, router_w, router_b, ex, exl3: None, tfq5: None, inner, hidden: h, n_experts: ne, e0: 0, e_local: ne })
    }
}

/// Maximum rows routed through the FP16 TC TFQ5 decode/verify path (matches `VERIFY_MAX_M = 48`:
/// decode M=1, MTP verify M=8, DWarp M<=16, and 4-lane concurrent verify M<=48 — 100% CUDA-graphable!).
pub const TFQ5_DEC_MAX_M: usize = VERIFY_MAX_M;

/// TFQ5 per-call Hadamard & grouped/super-batched GEMM scratch buffers (allocated only when `is_tfq5`).
pub struct Tfq5Scratch {
    pub sorted_pairs: CudaSlice<i32>, // [cap_m * TOPK]
    pub tile_loc: CudaSlice<i32>,     // [cap_m * TOPK]
    pub tile_start: CudaSlice<i32>,   // [cap_m * TOPK]
    pub tile_len: CudaSlice<i32>,     // [cap_m * TOPK]
    pub ntiles: CudaSlice<i32>,       // [1]
    pub in_h128: CudaSlice<u16>,      // max(dec_m * TOPK * hidden, cap_m * TOPK * (hidden / 2))
    pub in_w3_h128: CudaSlice<u16>,   // max(dec_m * TOPK * hidden, cap_m * TOPK * (hidden / 2))
    pub in_sc1: CudaSlice<f32>,       // [cap_m * TOPK * (hidden / 128)]
    pub in_sc3: CudaSlice<f32>,       // [cap_m * TOPK * (hidden / 128)]
    pub g_raw: CudaSlice<f32>,        // [cap_m * TOPK * inter]
    pub u_raw: CudaSlice<f32>,        // [cap_m * TOPK * inter]
    pub mid_h128: CudaSlice<u16>,     // max(dec_m * TOPK * inter, cap_m * TOPK * (inter / 2))
    pub mid_sc: CudaSlice<f32>,       // [cap_m * TOPK * (inter / 128)]
    pub w2_raw: CudaSlice<f32>,       // [dec_m * TOPK * hidden]
    pub out_q1516: CudaSlice<i32>,    // [cap_m * hidden] (self-zeroing in q1516_to_f32_zero)
}

/// EXL3 per-call Hadamard & intermediate GEMM scratch buffers.
pub struct Exl3Scratch {
    pub row_e: CudaSlice<i32>,   // [TOPK * cap_m]
    pub rtot: CudaSlice<i32>,    // [1]
    pub xh_g: CudaSlice<u16>,    // [rows][hidden] f16
    pub xh_u: CudaSlice<u16>,    // [rows][hidden] f16
    pub g_raw: CudaSlice<u16>,   // [rows][inter] f16
    pub u_raw: CudaSlice<u16>,   // [rows][inter] f16
    pub y_raw: CudaSlice<u16>,   // [rows][hidden] f16
}

/// Per-call scratch, sized for `cap_m` tokens (decode needs cap_m >= 16 for the slot buffers).
pub struct MoeScratch {
    pub cap_m: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub e_local: usize,
    pub xh: CudaSlice<u16>,      // [cap_m][hidden] f16
    pub logits: CudaSlice<f32>,  // [cap_m][n_experts]
    pub ids: CudaSlice<i32>,     // [cap_m][8] (ascending expert id)
    pub wts: CudaSlice<f32>,     // [cap_m][8]
    pub rowidx: CudaSlice<i32>,  // [cap_m][8]
    pub idxmap: CudaSlice<i32>,  // [e_local]
    pub esel: CudaSlice<i32>,    // [1]
    pub din: CudaSlice<u16>,     // decode [emax][16][inter] / prefill [8 cap_m][inter] f16
    pub y: CudaSlice<f32>,       // decode [emax][16][hidden] / prefill [8 cap_m][hidden]
    pub cnt: CudaSlice<i32>,     // [e_local]
    pub offs: CudaSlice<i32>,    // [e_local]
    pub rowtok: CudaSlice<i32>,  // [8 cap_m]
    pub tiles: CudaSlice<i32>,   // [2 max_tiles]
    pub ntiles: CudaSlice<i32>,
    pub router_done: CudaSlice<i32>, // [1] atomic barrier for single-launch fused decode router (self-resets to 0)
    pub exl3: Option<Exl3Scratch>,
    pub tfq5: Option<Tfq5Scratch>,
}

pub fn max_tiles(m: usize) -> usize { m * TOPK / PF_ROWS + E }

pub fn max_tiles_ep(m: usize, e_local: usize, rows_per_tile: usize) -> usize {
    m * TOPK / rows_per_tile + e_local
}

impl MoeScratch {
    pub fn new(dev: &Arc<CudaDevice>, cap_m: usize) -> Result<MoeScratch> {
        Self::new_with_geom(dev, cap_m, H, INTER, E, E, false, false)
    }

    pub fn new_for_cfg(dev: &Arc<CudaDevice>, cfg: &Inkling2Config, rk: &Rank, cap_m: usize, is_exl3: bool) -> Result<MoeScratch> {
        Self::new_for_pack(dev, cfg, rk, cap_m, is_exl3, false)
    }

    pub fn new_for_pack(
        dev: &Arc<CudaDevice>,
        cfg: &Inkling2Config,
        rk: &Rank,
        cap_m: usize,
        is_exl3: bool,
        is_tfq5: bool,
    ) -> Result<MoeScratch> {
        let inter_alloc = if is_exl3 && !is_tfq5 { cfg.inter } else { rk.inner() };
        Self::new_with_geom(dev, cap_m, cfg.hidden, inter_alloc, cfg.n_experts, rk.n_local_experts(), is_exl3 && !is_tfq5, is_tfq5)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_geom(
        dev: &Arc<CudaDevice>, cap_m: usize, hidden: usize, inter: usize, n_experts: usize, e_local: usize, is_exl3: bool, is_tfq5: bool,
    ) -> Result<MoeScratch> {
        let dec_slots = (TOPK * 16).min(e_local);
        let rows = (TOPK * cap_m).max(dec_slots * 16);
        let mt = max_tiles_ep(cap_m, e_local, PF_ROWS).max(max_tiles_ep(VERIFY_MAX_M.min(cap_m.max(VERIFY_MAX_M)), e_local, 16));
        let exl3 = if is_exl3 {
            Some(Exl3Scratch {
                row_e: dev.alloc_zeros(TOPK * cap_m)?,
                rtot: dev.alloc_zeros(1)?,
                xh_g: dev.alloc_zeros(rows * hidden)?,
                xh_u: dev.alloc_zeros(rows * hidden)?,
                g_raw: dev.alloc_zeros(rows * inter)?,
                u_raw: dev.alloc_zeros(rows * inter)?,
                y_raw: dev.alloc_zeros(rows * hidden)?,
            })
        } else {
            None
        };
        let tfq5 = if is_tfq5 {
            let dec_m = cap_m.min(TFQ5_DEC_MAX_M).max(1);
            let max_pairs = (cap_m * TOPK).max(1);
            let in_u16 = (max_pairs * (hidden / 2)).max(dec_m * TOPK * hidden);
            let mid_u16 = (max_pairs * (inter / 2)).max(dec_m * TOPK * inter);
            Some(Tfq5Scratch {
                sorted_pairs: dev.alloc_zeros(max_pairs)?,
                tile_loc: dev.alloc_zeros(max_pairs)?,
                tile_start: dev.alloc_zeros(max_pairs)?,
                tile_len: dev.alloc_zeros(max_pairs)?,
                ntiles: dev.alloc_zeros(1)?,
                in_h128: dev.alloc_zeros(in_u16)?,
                in_w3_h128: dev.alloc_zeros(in_u16)?,
                in_sc1: dev.alloc_zeros(max_pairs * (hidden / 128).max(1))?,
                in_sc3: dev.alloc_zeros(max_pairs * (hidden / 128).max(1))?,
                g_raw: dev.alloc_zeros(max_pairs * inter)?,
                u_raw: dev.alloc_zeros(max_pairs * inter)?,
                mid_h128: dev.alloc_zeros(mid_u16)?,
                mid_sc: dev.alloc_zeros(max_pairs * (inter / 128).max(1))?,
                w2_raw: dev.alloc_zeros(dec_m * TOPK * hidden)?,
                out_q1516: dev.alloc_zeros(cap_m * hidden)?,
            })
        } else {
            None
        };
        let (din_len, y_len) = if is_tfq5 { (1usize, 1usize) } else { (rows * inter, rows * hidden) };
        Ok(MoeScratch {
            cap_m, hidden, inter, n_experts, e_local,
            xh: dev.alloc_zeros(cap_m * hidden)?,
            logits: dev.alloc_zeros(cap_m * n_experts)?,
            ids: dev.alloc_zeros(cap_m * TOPK)?,
            wts: dev.alloc_zeros(cap_m * TOPK)?,
            rowidx: dev.alloc_zeros(cap_m * TOPK)?,
            idxmap: dev.alloc_zeros(e_local)?,
            esel: dev.alloc_zeros(1)?,
            din: dev.alloc_zeros(din_len)?,
            y: dev.alloc_zeros(y_len)?,
            cnt: dev.alloc_zeros(e_local)?,
            offs: dev.alloc_zeros(e_local)?,
            rowtok: dev.alloc_zeros(TOPK * cap_m)?,
            tiles: dev.alloc_zeros(2 * mt)?,
            ntiles: dev.alloc_zeros(1)?,
            router_done: dev.alloc_zeros(1)?,
            exl3,
            tfq5,
        })
    }
}

fn exl3_a1_smem(m: usize, k: usize) -> u32 {
    if (1..=16).contains(&m) && k % 8 == 0 {
        let bytes = m * (k + 8) * 2;
        if bytes <= 96 * 1024 {
            return bytes as u32;
        }
    }
    (16 * 136 * 2) as u32
}

/// Wave 4B: High-occupancy (96 CTAs x 4 warps = 2 CTAs/SM, 3-way weight prefetch) fused router + compact
/// routing (`cnt, offs, rowtok, rowidx, idxmap, esel`) + `gam` for native actq `m in 4..=16` (`E=384, H=4608`).
/// Eliminates 48 launches of 384-CTA `ink2_moe_pf_route_ep` + 48 launches of `ink2q_gamma_pf` + unused `Xh`.
pub fn router_compact_e384(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, x: u64, gam: u64, m: usize) -> Result<()> {
    ensure!((1..=16).contains(&m) && lay.hidden == 4608 && lay.n_experts == 384 && lay.e0 == 0 && lay.e_local == 384,
            "router_compact_e384: unsupported shape m={m} H={} E={}", lay.hidden, lay.n_experts);
    ink2_launch!(dev, "ink2_router_fused_e384_compact", ((lay.n_experts / 4) as u32, 1, 1), (128, 1, 1), 0,
                 (x, dptr(&lay.router_w, 0), dptr(&lay.router_b, 0), dptr(&sc.logits, 0),
                  dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&sc.cnt, 0), dptr(&sc.offs, 0),
                  dptr(&sc.rowtok, 0), dptr(&sc.rowidx, 0), dptr(&sc.idxmap, 0), dptr(&sc.esel, 0),
                  gam, dptr(&sc.router_done, 0), m as i32, 8.0f32, adamoe_mass(), tail_skip()))
}

/// The stages, separately launchable (the probe times them one by one).
pub fn router(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, x: u64, m: usize) -> Result<()> {
    ensure!(m >= 1 && m <= sc.cap_m, "inkling2 MoE: m {m} vs scratch {}", sc.cap_m);
    let small = ROUTER_SMALL.with(|c| c.get());
    let is_dec_w = m <= 16 || (m <= VERIFY_MAX_M && super::k1::verify_class());
    let build = (m <= 16) as i32;
    let tskip = tail_skip();
    if lay.hidden == 4608 && lay.n_experts == 384 {
        let amass = adamoe_mass();
        if m <= 16 {
            // Single-launch fused router (48 CTAs full HBM bandwidth + last-CTA top-k, bit-exact when amass >= 0.9999 && tskip == 0)
            return ink2_launch!(dev, "ink2_router_fused_e384", ((lay.n_experts / 8) as u32, 1, 1), (256, 1, 1), 0,
                                (x, dptr(&lay.router_w, 0), dptr(&lay.router_b, 0), dptr(&sc.logits, 0), dptr(&sc.xh, 0),
                                 dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&sc.rowidx, 0), dptr(&sc.idxmap, 0),
                                 dptr(&sc.esel, 0), dptr(&sc.router_done, 0), m as i32, 8.0f32, lay.e0 as i32, lay.e_local as i32, amass, tskip));
        }
        // Inkling-2-Small: K = 4608, E = 384 (wpb = 8 -> 256 threads/CTA, 0 B spills)
        let wpb = 8usize;
        let tpb = if is_dec_w { if small { m.min(4) } else { m.min(16) } } else { ROUTER_TPB };
        ink2_launch!(dev, "ink2_router_logits_k4608", ((lay.n_experts / wpb) as u32, m.div_ceil(tpb) as u32, 1), ((32 * wpb) as u32, 1, 1), 0,
                     (x, dptr(&lay.router_w, 0), dptr(&sc.logits, 0), dptr(&sc.xh, 0), m as i32, lay.n_experts as i32, tpb as i32))?;
        return ink2_launch!(dev, "ink2_router_topk_e384", (m.div_ceil(16) as u32, 1, 1), (512, 1, 1), 0,
                            (dptr(&sc.logits, 0), dptr(&lay.router_b, 0), dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&sc.rowidx, 0),
                             dptr(&sc.idxmap, 0), dptr(&sc.esel, 0), m as i32, 8.0f32, build, lay.e0 as i32, lay.e_local as i32, amass, tskip));
    }
    if m <= 16 {
        // Single-launch fused router for Mini (16 CTAs full HBM bandwidth + last-CTA top-k, bit-exact when tskip == 0)
        let (r_blk, r_gx) = if m <= 8 { (64u32, (E / 2) as u32) } else { (128u32, (E / 4) as u32) };
        return ink2_launch!(dev, "ink2_router_fused", (r_gx, 1, 1), (r_blk, 1, 1), 0,
                            (x, dptr(&lay.router_w, 0), dptr(&lay.router_b, 0), dptr(&sc.logits, 0), dptr(&sc.xh, 0),
                             dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&sc.rowidx, 0), dptr(&sc.idxmap, 0),
                             dptr(&sc.esel, 0), dptr(&sc.router_done, 0), m as i32, 8.0f32, tskip));
    }
    // Mini prefill/verify exact path (wpb = 8 -> 256 threads/CTA, 0 B spills)
    let (tpb, wpb) = if is_dec_w { (if small { m.min(4) } else { m.min(16) }, 8) } else { (ROUTER_TPB, 8) };
    ink2_launch!(dev, "ink2_router_logits", ((E / wpb) as u32, m.div_ceil(tpb) as u32, 1), ((32 * wpb) as u32, 1, 1), 0,
                 (x, dptr(&lay.router_w, 0), dptr(&sc.logits, 0), dptr(&sc.xh, 0), m as i32, E as i32, tpb as i32))?;
    ink2_launch!(dev, "ink2_router_topk", (m.div_ceil(16) as u32, 1, 1), (512, 1, 1), 0,
                 (dptr(&sc.logits, 0), dptr(&lay.router_b, 0), dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&sc.rowidx, 0),
                  dptr(&sc.idxmap, 0), dptr(&sc.esel, 0), m as i32, 8.0f32, build, tskip))
}

/// Drop 2 (#2): sequence-parallel prefill router on this rank's `my_m` rows at global row offset `r0`.
/// Writes `sc.xh[r0..r0+my_m]` (f16), `sc.ids[r0..r0+my_m]`, `sc.wts[r0..r0+my_m]` (`build = 0` always).
pub fn router_slice(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, x: u64, r0: usize, my_m: usize) -> Result<()> {
    ensure!(my_m >= 1 && r0 + my_m <= sc.cap_m, "inkling2 MoE SP router: [{r0}..{}) vs scratch {}", r0 + my_m, sc.cap_m);
    let tskip = tail_skip();
    if lay.hidden == 4608 && lay.n_experts == 384 {
        let (tpb, wpb) = (ROUTER_TPB, 8usize);
        ink2_launch!(dev, "ink2_router_logits_k4608", ((lay.n_experts / wpb) as u32, my_m.div_ceil(tpb) as u32, 1), ((32 * wpb) as u32, 1, 1), 0,
                     (x, dptr(&lay.router_w, 0), dptr(&sc.logits, 0), dptr(&sc.xh, r0 * lay.hidden), my_m as i32, lay.n_experts as i32, tpb as i32))?;
        return ink2_launch!(dev, "ink2_router_topk_e384", (my_m.div_ceil(16) as u32, 1, 1), (512, 1, 1), 0,
                            (dptr(&sc.logits, 0), dptr(&lay.router_b, 0), dptr(&sc.ids, r0 * TOPK), dptr(&sc.wts, r0 * TOPK),
                             dptr(&sc.rowidx, 0), dptr(&sc.idxmap, 0), dptr(&sc.esel, 0), my_m as i32, 8.0f32, 0i32, lay.e0 as i32, lay.e_local as i32, adamoe_mass(), tskip));
    }
    let (tpb, wpb) = (ROUTER_TPB, 8);
    ink2_launch!(dev, "ink2_router_logits", ((E / wpb) as u32, my_m.div_ceil(tpb) as u32, 1), ((32 * wpb) as u32, 1, 1), 0,
                 (x, dptr(&lay.router_w, 0), dptr(&sc.logits, 0), dptr(&sc.xh, r0 * H), my_m as i32, E as i32, tpb as i32))?;
    ink2_launch!(dev, "ink2_router_topk", (my_m.div_ceil(16) as u32, 1, 1), (512, 1, 1), 0,
                 (dptr(&sc.logits, 0), dptr(&lay.router_b, 0), dptr(&sc.ids, r0 * TOPK), dptr(&sc.wts, r0 * TOPK),
                  dptr(&sc.rowidx, 0), dptr(&sc.idxmap, 0), dptr(&sc.esel, 0), my_m as i32, 8.0f32, 0i32, tskip))
}

/// Drop 2 (#2): prefill MoE dispatch after `sc.xh`, `sc.ids`, `sc.wts` have been all-gathered across `[0..m)`.
pub fn forward_routed(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, out: u64, m: usize) -> Result<()> {
    ensure!(m > 16 && m <= sc.cap_m, "inkling2 MoE SP forward_routed: m {m}");
    if lay.tfq5.is_some() {
        return experts_tfq5_prefill_sb(dev, lay, sc, dptr(&sc.xh, 0), true, out, m);
    }
    if lay.exl3.is_some() {
        route_ep(dev, lay, sc, m, PF_ROWS)?;
        experts_exl3_tiles(dev, lay, sc, m, PF_ROWS, false)?;
        return combine_ep(dev, lay, sc, out, m);
    }
    route_prefill(dev, sc, m)?;
    experts_prefill(dev, lay, sc, m, 3)?;
    combine(dev, sc, out, m)
}

/// Super-batched L2-hot FP8 TC + Q15.16 TFQ5 MoE prefill (`x_is_f16 = false` for `forward()`, `true` for SP `forward_routed()`).
pub fn experts_tfq5_prefill_sb(
    dev: &Arc<CudaDevice>,
    lay: &MoeLayerDev,
    sc: &MoeScratch,
    x_ptr: u64,
    x_is_f16: bool,
    out: u64,
    m: usize,
) -> Result<()> {
    ensure!(m >= 1 && m <= sc.cap_m, "inkling2 TFQ5 prefill: m {m} vs cap {}", sc.cap_m);
    let tfq = lay.tfq5.as_ref().ok_or_else(|| anyhow::anyhow!("TFQ5 prefill without tfq5 weights"))?;
    let stf = sc.tfq5.as_ref().ok_or_else(|| anyhow::anyhow!("TFQ5 prefill without tfq5 scratch"))?;
    let (h, i_eff, n_loc) = (lay.hidden, lay.inner, lay.e_local);
    let total_pairs = m * TOPK;
    let e0_eff = lay.e0 as i32;
    let e1_eff = (lay.e0 + n_loc) as i32;
    let n_sb = if n_loc >= 256 { 8usize } else if n_loc >= 128 { 4usize } else { 1usize };
    let sb_step = n_loc.div_ceil(n_sb);
    let prep_fn = if x_is_f16 { "ink2_tfq5_moe_prep_w13_fp8_sb_f16" } else { "ink2_tfq5_moe_prep_w13_fp8_sb" };

    for sb in 0..n_sb {
        let sb_e0 = e0_eff + (sb * sb_step) as i32;
        if sb_e0 >= e1_eff { break; }
        let sb_e1 = (sb_e0 + sb_step as i32).min(e1_eff);
        let n_sb_e = (sb_e1 - sb_e0) as usize;
        let max_tiles_sb = total_pairs.min(n_sb_e + total_pairs / 64).max(1);
        let grid_tiles_prep = max_tiles_sb.min(64) as u32;
        let grid_tiles_w13 = max_tiles_sb.min(128) as u32;
        let grid_tiles_situ = max_tiles_sb.min(128) as u32;
        let grid_tiles_w2_narrow = max_tiles_sb.min(64) as u32;
        let grid_tiles_w2_wide = max_tiles_sb.min(32) as u32;

        ink2_launch!(dev, "ink2_tfq5_moe_plan_w64_sb", (1, 1, 1), (256, 1, 1), 0,
            (dptr(&sc.ids, 0), dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0),
             dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             total_pairs as i32, e0_eff, sb_e0, sb_e1, max_tiles_sb as i32))?;
        ink2_launch!(dev, prep_fn, ((h / 128) as u32, grid_tiles_prep, 1), (256, 1, 1), 0,
            (x_ptr, dptr(&tfq.w1_su, 0), dptr(&tfq.w3_su, 0),
             dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0),
             dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.in_h128, 0), dptr(&stf.in_w3_h128, 0), dptr(&stf.in_sc1, 0), dptr(&stf.in_sc3, 0),
             TOPK as i32, h as i32))?;
        ink2_launch!(dev, "ink2_tfq5_moe_w13_narrow_fp8_sb", ((i_eff / 128) as u32, grid_tiles_w13, 2), (256, 1, 1), 0,
            (dptr(&tfq.w1_w, 0), dptr(&tfq.w1_word_offs, 0), dptr(&tfq.w1_rx2, 0), dptr(&tfq.w1_scales, 0),
             dptr(&tfq.w3_w, 0), dptr(&tfq.w3_word_offs, 0), dptr(&tfq.w3_rx2, 0), dptr(&tfq.w3_scales, 0),
             dptr(&tfq.luts.lut_e4m3, 0),
             dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.in_h128, 0), dptr(&stf.in_sc1, 0), dptr(&stf.in_w3_h128, 0), dptr(&stf.in_sc3, 0),
             dptr(&stf.g_raw, 0), dptr(&stf.u_raw, 0), i_eff as i32, h as i32))?;
        ink2_launch!(dev, "ink2_tfq5_moe_w13_wide_fp8_sb", ((i_eff / 128) as u32, grid_tiles_w13, 2), (256, 1, 1), 0,
            (dptr(&tfq.w1_w, 0), dptr(&tfq.w1_word_offs, 0), dptr(&tfq.w1_rx2, 0), dptr(&tfq.w1_scales, 0),
             dptr(&tfq.w3_w, 0), dptr(&tfq.w3_word_offs, 0), dptr(&tfq.w3_rx2, 0), dptr(&tfq.w3_scales, 0),
             dptr(&tfq.luts.lut_e4m3, 0),
             dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.in_h128, 0), dptr(&stf.in_sc1, 0), dptr(&stf.in_w3_h128, 0), dptr(&stf.in_sc3, 0),
             dptr(&stf.g_raw, 0), dptr(&stf.u_raw, 0), i_eff as i32, h as i32, 17i32))?;
        ink2_launch!(dev, "ink2_tfq5_moe_situ_prep_w2_fp8_sb", ((i_eff / 128) as u32, grid_tiles_situ, 1), (256, 1, 1), 0,
            (dptr(&stf.g_raw, 0), dptr(&stf.u_raw, 0),
             dptr(&tfq.w1_sv, 0), dptr(&tfq.w3_sv, 0), dptr(&tfq.w2_su, 0),
             dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.mid_h128, 0), dptr(&stf.mid_sc, 0),
             i_eff as i32, tfq.gate_softcap, tfq.up_softcap))?;
        ink2_launch!(dev, "ink2_tfq5_moe_w2_narrow_fp8_q1516_sb", ((h / 128) as u32, grid_tiles_w2_narrow, 1), (256, 1, 1), 0,
            (dptr(&tfq.w2_w, 0), dptr(&tfq.w2_word_offs, 0), dptr(&tfq.w2_rx2, 0), dptr(&tfq.w2_scales, 0),
             dptr(&tfq.w2_sv, 0), dptr(&tfq.luts.lut_e4m3, 0),
             dptr(&stf.sorted_pairs, 0), dptr(&sc.wts, 0),
             dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.mid_h128, 0), dptr(&stf.mid_sc, 0), dptr(&stf.out_q1516, 0),
             h as i32, i_eff as i32, TOPK as i32))?;
        ink2_launch!(dev, "ink2_tfq5_moe_w2_wide_fp8_q1516_sb", ((h / 128) as u32, grid_tiles_w2_wide, 1), (256, 1, 1), 0,
            (dptr(&tfq.w2_w, 0), dptr(&tfq.w2_word_offs, 0), dptr(&tfq.w2_rx2, 0), dptr(&tfq.w2_scales, 0),
             dptr(&tfq.w2_sv, 0), dptr(&tfq.luts.lut_e4m3, 0),
             dptr(&stf.sorted_pairs, 0), dptr(&sc.wts, 0),
             dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
             dptr(&stf.mid_h128, 0), dptr(&stf.mid_sc, 0), dptr(&stf.out_q1516, 0),
             h as i32, i_eff as i32, TOPK as i32, 17i32))?;
    }

    let n_elem = m * h;
    ink2_launch!(dev, "ink2_tfq5_moe_q1516_to_f32_zero", ((((n_elem / 4) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
        (dptr(&stf.out_q1516, 0), out, n_elem as i32))
}

/// Variable-rate Asymmetric TFQ5 routed expert evaluation (`x [m][H] f32 -> out [m][H] f32`, after `router()`).
pub fn experts_tfq5(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, x: u64, out: u64, m: usize) -> Result<()> {
    ensure!(m >= 1 && m <= sc.cap_m, "inkling2 TFQ5 MoE: m {m} vs cap {}", sc.cap_m);
    if m > TFQ5_DEC_MAX_M {
        return experts_tfq5_prefill_sb(dev, lay, sc, x, false, out, m);
    }
    let tfq = lay.tfq5.as_ref().ok_or_else(|| anyhow::anyhow!("TFQ5 decode without tfq5 weights"))?;
    let stf = sc.tfq5.as_ref().ok_or_else(|| anyhow::anyhow!("TFQ5 decode without tfq5 scratch"))?;
    let (h, i_eff, n_loc) = (lay.hidden, lay.inner, lay.e_local);
    let total_pairs = m * TOPK;
    let max_tiles = total_pairs.max(1);
    let e0_eff = lay.e0 as i32;
    let e1_eff = (lay.e0 + n_loc) as i32;

    let grid_tiles_prep = max_tiles.min(if m <= 2 { 8 } else { 16 }) as u32;
    let grid_tiles_w13 = max_tiles.min(if m <= 2 { 16 } else if m <= 8 { 48 } else { 64 }) as u32;
    let grid_tiles_situ = max_tiles.min(if m <= 2 { 16 } else { 64 }) as u32;
    let grid_tiles_w2 = max_tiles.min(if m <= 2 { 8 } else { 16 }) as u32;

    ink2_launch!(dev, "ink2_tfq5_moe_plan_dec", (1, 1, 1), (256, 1, 1), 0,
        (dptr(&sc.ids, 0), dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0),
         dptr(&stf.tile_start, 0), dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
         total_pairs as i32, e0_eff, e1_eff, max_tiles as i32))?;
    ink2_launch!(dev, "ink2_tfq5_moe_prep_w13", ((h / 128) as u32, grid_tiles_prep, 2), (256, 1, 1), 0,
        (x, dptr(&tfq.w1_su, 0), dptr(&tfq.w3_su, 0),
         dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0),
         dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
         dptr(&stf.in_h128, 0), dptr(&stf.in_w3_h128, 0), dptr(&stf.in_sc1, 0), dptr(&stf.in_sc3, 0),
         TOPK as i32, h as i32))?;
    ink2_launch!(dev, "ink2_tfq5_moe_w13_grouped", ((i_eff / 128) as u32, grid_tiles_w13, 2), (256, 1, 1), 0,
        (dptr(&tfq.w1_w, 0), dptr(&tfq.w1_word_offs, 0), dptr(&tfq.w1_rx2, 0), dptr(&tfq.w1_scales, 0),
         dptr(&tfq.w3_w, 0), dptr(&tfq.w3_word_offs, 0), dptr(&tfq.w3_rx2, 0), dptr(&tfq.w3_scales, 0),
         dptr(&tfq.luts.lut_fp16, 0),
         dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0),
         dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
         dptr(&stf.in_h128, 0), dptr(&stf.in_sc1, 0), dptr(&stf.in_w3_h128, 0), dptr(&stf.in_sc3, 0),
         dptr(&stf.g_raw, 0), dptr(&stf.u_raw, 0), i_eff as i32, h as i32))?;
    ink2_launch!(dev, "ink2_tfq5_moe_situ_prep_w2", ((i_eff / 128) as u32, grid_tiles_situ, 1), (256, 1, 1), 0,
        (dptr(&stf.g_raw, 0), dptr(&stf.u_raw, 0),
         dptr(&tfq.w1_sv, 0), dptr(&tfq.w3_sv, 0), dptr(&tfq.w2_su, 0),
         dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0),
         dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
         dptr(&stf.mid_h128, 0), dptr(&stf.mid_sc, 0),
         i_eff as i32, tfq.gate_softcap, tfq.up_softcap))?;
    ink2_launch!(dev, "ink2_tfq5_moe_w2_grouped", ((h / 128) as u32, grid_tiles_w2, 1), (256, 1, 1), 0,
        (dptr(&tfq.w2_w, 0), dptr(&tfq.w2_word_offs, 0), dptr(&tfq.w2_rx2, 0), dptr(&tfq.w2_scales, 0),
         dptr(&tfq.luts.lut_fp16, 0),
         dptr(&stf.sorted_pairs, 0), dptr(&stf.tile_loc, 0), dptr(&stf.tile_start, 0),
         dptr(&stf.tile_len, 0), dptr(&stf.ntiles, 0),
         dptr(&stf.mid_h128, 0), dptr(&stf.mid_sc, 0), dptr(&stf.w2_raw, 0),
         h as i32, i_eff as i32))?;
    ink2_launch!(dev, "ink2_tfq5_moe_post_reduce", ((h / 128) as u32, m as u32, 1), (32, 1, 1), 0,
        (dptr(&stf.w2_raw, 0), dptr(&sc.ids, 0), dptr(&sc.wts, 0), dptr(&tfq.w2_sv, 0),
         out, m as i32, TOPK as i32, h as i32, e0_eff, e1_eff))
}

fn experts_exl3_decode(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, which: u8) -> Result<()> {
    let ex = lay.exl3.as_ref().ok_or_else(|| anyhow::anyhow!("EXL3 decode without exl3 weights"))?;
    let sx = sc.exl3.as_ref().ok_or_else(|| anyhow::anyhow!("EXL3 decode without exl3 scratch"))?;
    let emax = (TOPK * m).min(lay.e_local) as u32;
    let (h, inter) = (lay.hidden, lay.inner);
    let (m_, idx, es) = (m as i32, dptr(&sc.idxmap, 0), dptr(&sc.esel, 0));
    // For narrow EP ranks (TP4/6/8: e_local <= 96) at M <= 2, 4-warp N/64 CTAs double SM occupancy on 48 SMs.
    let use_w4 = m <= 2 && lay.e_local <= 96 && inter % 64 == 0 && h % 64 == 0;
    let (gemm_fn, n_div, blk_x) = if use_w4 { ("ink2_exl3_gemm_dec_w4", 64usize, 128u32) } else { ("ink2_exl3_gemm_dec", 128usize, 256u32) };
    if which & 1 != 0 {
        ink2_launch!(dev, "ink2_exl3_had_suh_dec", (emax, m as u32, 1), (256, 1, 1), 0,
                     (dptr(&sc.xh, 0), dptr(&ex.suh_g, 0), dptr(&ex.suh_u, 0), idx, es,
                      dptr(&sx.xh_g, 0), dptr(&sx.xh_u, 0), m_, h as i32))?;
        let sm_gu = exl3_a1_smem(m, h);
        ink2_launch!(dev, gemm_fn, ((inter / n_div) as u32, emax, 1), (blk_x, 1, 1), sm_gu,
                     (dptr(&ex.tr_g, 0), dptr(&sx.xh_g, 0), dptr(&sx.g_raw, 0), idx, es, m_, h as i32, inter as i32, ex.k_gu as i32))?;
        ink2_launch!(dev, gemm_fn, ((inter / n_div) as u32, emax, 1), (blk_x, 1, 1), sm_gu,
                     (dptr(&ex.tr_u, 0), dptr(&sx.xh_u, 0), dptr(&sx.u_raw, 0), idx, es, m_, h as i32, inter as i32, ex.k_gu as i32))?;
        ink2_launch!(dev, "ink2_exl3_swiglu_had_dec", (emax, m as u32, 1), (256, 1, 1), 0,
                     (dptr(&sx.g_raw, 0), dptr(&sx.u_raw, 0), dptr(&ex.svh_g, 0), dptr(&ex.svh_u, 0), dptr(&ex.suh_d, 0),
                      idx, es, dptr(&sc.din, 0), m_, inter as i32))?;
    }
    if which & 2 != 0 {
        let sm_dn = exl3_a1_smem(m, inter);
        ink2_launch!(dev, gemm_fn, ((h / n_div) as u32, emax, 1), (blk_x, 1, 1), sm_dn,
                     (dptr(&ex.tr_d, 0), dptr(&sc.din, 0), dptr(&sx.y_raw, 0), idx, es, m_, inter as i32, h as i32, ex.k_dn as i32))?;
        ink2_launch!(dev, "ink2_exl3_had_svh_f32_dec", (emax, m as u32, 1), (256, 1, 1), 0,
                     (dptr(&sx.y_raw, 0), dptr(&ex.svh_d, 0), idx, es, dptr(&sc.y, 0), m_, h as i32))?;
    }
    Ok(())
}

fn route_ep(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, rows_per_tile: usize) -> Result<()> {
    let sx = sc.exl3.as_ref().ok_or_else(|| anyhow::anyhow!("EP route without exl3 scratch"))?;
    ink2_launch!(dev, "ink2_moe_pf_route_ep", (lay.e_local as u32, 1, 1), (256, 1, 1), 0,
                 (dptr(&sc.ids, 0), (m * TOPK) as i32, lay.e0 as i32, lay.e_local as i32, rows_per_tile as i32,
                  dptr(&sc.cnt, 0), dptr(&sc.offs, 0), dptr(&sc.rowtok, 0), dptr(&sx.row_e, 0),
                  dptr(&sc.rowidx, 0), dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), dptr(&sx.rtot, 0),
                  0u64, 0u64))
}

fn experts_exl3_tiles(
    dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, rows_per_tile: usize, verify_tile: bool,
) -> Result<()> {
    let ex = lay.exl3.as_ref().ok_or_else(|| anyhow::anyhow!("EXL3 tiles without exl3 weights"))?;
    let sx = sc.exl3.as_ref().ok_or_else(|| anyhow::anyhow!("EXL3 tiles without exl3 scratch"))?;
    let rcap = (m * TOPK) as u32;
    let mt = max_tiles_ep(m, lay.e_local, rows_per_tile) as u32;
    let (h, inter) = (lay.hidden, lay.inner);
    let gemm = if verify_tile { "ink2_exl3_gemm_vt" } else { "ink2_exl3_gemm_pf" };
    let smem: u32 = if verify_tile { 16 * 136 * 2 } else { 64 * 136 * 2 };
    let (tl, nt, of, cn) = (dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), dptr(&sc.offs, 0), dptr(&sc.cnt, 0));
    ink2_launch!(dev, "ink2_exl3_had_suh_pf", (rcap, 1, 1), (256, 1, 1), 0,
                 (dptr(&sc.xh, 0), dptr(&ex.suh_g, 0), dptr(&ex.suh_u, 0), dptr(&sc.rowtok, 0),
                  dptr(&sx.row_e, 0), dptr(&sx.rtot, 0), dptr(&sx.xh_g, 0), dptr(&sx.xh_u, 0), h as i32))?;
    ink2_launch!(dev, gemm, ((inter / 128) as u32, mt, 1), (256, 1, 1), smem,
                 (dptr(&ex.tr_g, 0), dptr(&sx.xh_g, 0), dptr(&sx.g_raw, 0), tl, nt, of, cn, h as i32, inter as i32, ex.k_gu as i32))?;
    ink2_launch!(dev, gemm, ((inter / 128) as u32, mt, 1), (256, 1, 1), smem,
                 (dptr(&ex.tr_u, 0), dptr(&sx.xh_u, 0), dptr(&sx.u_raw, 0), tl, nt, of, cn, h as i32, inter as i32, ex.k_gu as i32))?;
    ink2_launch!(dev, "ink2_exl3_swiglu_had_pf", (rcap, 1, 1), (256, 1, 1), 0,
                 (dptr(&sx.g_raw, 0), dptr(&sx.u_raw, 0), dptr(&ex.svh_g, 0), dptr(&ex.svh_u, 0), dptr(&ex.suh_d, 0),
                  dptr(&sx.row_e, 0), dptr(&sx.rtot, 0), dptr(&sc.din, 0), inter as i32))?;
    ink2_launch!(dev, gemm, ((h / 128) as u32, mt, 1), (256, 1, 1), smem,
                 (dptr(&ex.tr_d, 0), dptr(&sc.din, 0), dptr(&sx.y_raw, 0), tl, nt, of, cn, inter as i32, h as i32, ex.k_dn as i32))?;
    ink2_launch!(dev, "ink2_exl3_had_svh_f32_pf", (rcap, 1, 1), (256, 1, 1), 0,
                 (dptr(&sx.y_raw, 0), dptr(&ex.svh_d, 0), dptr(&sx.row_e, 0), dptr(&sx.rtot, 0), dptr(&sc.y, 0), h as i32))
}

/// Decode experts (m <= 16): gate|up (+ SwiGLU) then down over the union slots.
pub fn experts_decode(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, which: u8) -> Result<()> {
    ensure!((1..=16).contains(&m), "inkling2 MoE decode: m {m} > 16");
    if lay.exl3.is_some() {
        return experts_exl3_decode(dev, lay, sc, m, which);
    }
    let (h, ne) = (lay.hidden, lay.n_experts);
    let emax = (TOPK * m).min(ne) as u32;
    let ex = &lay.ex;
    let nv4_w2 = ex.fmt == ExpFmt::Nvfp4 && lay.inner <= 576;
    let (gu, dn) = match ex.fmt {
        ExpFmt::Nvfp4 if nv4_w2 => ("ink2_nv4_gu_dec_w2", "ink2_nv4_dn_dec_w2"),
        ExpFmt::Nvfp4 => ("ink2_nv4_gu_dec", "ink2_nv4_dn_dec"),
        ExpFmt::Mxfp8 => ("ink2_mx8_gu_dec", "ink2_mx8_dn_dec"),
        ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
    };
    let (m_, idx, es) = (m as i32, dptr(&sc.idxmap, 0), dptr(&sc.esel, 0));
    if which & 1 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 if nv4_w2 => ink2_launch!(dev, gu, (((2 * lay.inner) / 32) as u32, emax, 1), (64, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.gs, 0), dptr(&sc.xh, 0), dptr(&sc.din, 0), idx, es, m_, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Nvfp4 => ink2_launch!(dev, gu, (((2 * lay.inner) / 64) as u32, emax, 1), (128, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.gs, 0), dptr(&sc.xh, 0), dptr(&sc.din, 0), idx, es, m_, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, gu, (((2 * lay.inner) / 64) as u32, emax, 1), (128, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&sc.xh, 0), dptr(&sc.din, 0), idx, es, m_, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    if which & 2 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 if nv4_w2 => ink2_launch!(dev, dn, ((h / 32) as u32, emax, 1), (64, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0), dptr(&sc.din, 0), dptr(&sc.y, 0), idx, es, m_, lay.inner as i32, h as i32))?,
            ExpFmt::Nvfp4 => ink2_launch!(dev, dn, ((h / 64) as u32, emax, 1), (128, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0), dptr(&sc.din, 0), dptr(&sc.y, 0), idx, es, m_, lay.inner as i32, h as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, dn, ((h / 64) as u32, emax, 1), (128, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&sc.din, 0), dptr(&sc.y, 0), idx, es, m_, lay.inner as i32, h as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    Ok(())
}

/// Compact-row routing (works for both E=128 Mini and E=384 Small, inner-TP `e0=0, e_local=n_experts`).
/// Also populates compacted active-expert list `idxmap[0..*esel]` so `_vt` kernels launch ONLY `min(8*m, E)` Y-blocks!
pub fn route_compact(dev: &Arc<CudaDevice>, sc: &MoeScratch, m: usize, rows_per_tile: usize) -> Result<()> {
    ink2_launch!(dev, "ink2_moe_pf_route_ep", (sc.n_experts as u32, 1, 1), (256, 1, 1), 0,
                 (dptr(&sc.ids, 0), (m * TOPK) as i32, 0i32, sc.n_experts as i32, rows_per_tile as i32,
                  dptr(&sc.cnt, 0), dptr(&sc.offs, 0), dptr(&sc.rowtok, 0), 0u64,
                  dptr(&sc.rowidx, 0), dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), 0u64,
                  dptr(&sc.idxmap, 0), dptr(&sc.esel, 0)))
}

/// Prefill routing (after `router` with m > 16): counts, compact order, tile list.
pub fn route_prefill(dev: &Arc<CudaDevice>, sc: &MoeScratch, m: usize) -> Result<()> {
    if sc.n_experts == E {
        return ink2_launch!(dev, "ink2_moe_pf_route", (E as u32, 1, 1), (256, 1, 1), 0,
                            (dptr(&sc.ids, 0), (m * TOPK) as i32, dptr(&sc.cnt, 0), dptr(&sc.offs, 0), dptr(&sc.rowtok, 0),
                             dptr(&sc.rowidx, 0), dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0)));
    }
    route_compact(dev, sc, m, PF_ROWS)
}

pub fn experts_prefill(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, which: u8) -> Result<()> {
    if lay.exl3.is_some() {
        return experts_exl3_tiles(dev, lay, sc, m, PF_ROWS, false);
    }
    let (h, ne) = (lay.hidden, lay.n_experts);
    let mt = max_tiles_ep(m, ne, PF_ROWS) as u32;
    let ex = &lay.ex;
    let (tl, nt, of, cn) = (dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), dptr(&sc.offs, 0), dptr(&sc.cnt, 0));
    if which & 1 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 => ink2_launch!(dev, "ink2_nv4_gu_pf", (((2 * lay.inner) / 128) as u32, mt, 1), (256, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.gs, 0), dptr(&sc.xh, 0), dptr(&sc.rowtok, 0), dptr(&sc.din, 0),
                 tl, nt, of, cn, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, "ink2_mx8_gu_pf", (((2 * lay.inner) / 128) as u32, mt, 1), (256, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&sc.xh, 0), dptr(&sc.rowtok, 0), dptr(&sc.din, 0),
                 tl, nt, of, cn, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    if which & 2 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 => ink2_launch!(dev, "ink2_nv4_dn_pf", ((h / 128) as u32, mt, 1), (256, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0), dptr(&sc.din, 0), dptr(&sc.y, 0),
                 tl, nt, of, cn, lay.inner as i32, h as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, "ink2_mx8_dn_pf", ((h / 128) as u32, mt, 1), (256, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&sc.din, 0), dptr(&sc.y, 0),
                 tl, nt, of, cn, lay.inner as i32, h as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    Ok(())
}

/// S7 verify widths (17..=48 rows, after `router` + `route_prefill`): each expert computes only the rows that picked
/// it, 16-row groups sharing every weight fragment (kernels/gpu_inkling2/66_experts_verify.cuh). Same compact row
/// layout as `experts_prefill` (Din / Y [8M][..], combine via rowidx); bit-identical rows.
pub const VERIFY_MAX_M: usize = 48;
pub fn experts_verify(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, m: usize, which: u8) -> Result<()> {
    ensure!(m <= VERIFY_MAX_M, "inkling2 MoE verify: m {m} > {VERIFY_MAX_M}");
    if lay.exl3.is_some() {
        return experts_exl3_tiles(dev, lay, sc, m, 16, true);
    }
    let (h, ne) = (lay.hidden, lay.n_experts);
    let ex = &lay.ex;
    let (rt, cn, of) = (dptr(&sc.rowtok, 0), dptr(&sc.cnt, 0), dptr(&sc.offs, 0));
    if which & 1 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 => ink2_launch!(dev, "ink2_nv4_gu_vt", (((2 * lay.inner) / 64) as u32, ne as u32, 1), (128, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.gs, 0), dptr(&sc.xh, 0), rt, dptr(&sc.din, 0), cn, of, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, "ink2_mx8_gu_vt", (((2 * lay.inner) / 64) as u32, ne as u32, 1), (128, 1, 1), 0,
                (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&sc.xh, 0), rt, dptr(&sc.din, 0), cn, of, h as i32, (2 * lay.inner) as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    if which & 2 != 0 {
        match ex.fmt {
            ExpFmt::Nvfp4 => ink2_launch!(dev, "ink2_nv4_dn_vt", ((h / 64) as u32, ne as u32, 1), (128, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0), dptr(&sc.din, 0), dptr(&sc.y, 0), cn, of, lay.inner as i32, h as i32))?,
            ExpFmt::Mxfp8 => ink2_launch!(dev, "ink2_mx8_dn_vt", ((h / 64) as u32, ne as u32, 1), (128, 1, 1), 0,
                (dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&sc.din, 0), dptr(&sc.y, 0), cn, of, lay.inner as i32, h as i32))?,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        }
    }
    Ok(())
}

thread_local! {
    /// S7 A/B switch: router logits with <= 4 tokens per CTA row at decode / verify widths (default) or the S4 policy.
    pub static ROUTER_SMALL: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// S7: route 17..=48-row calls through the verify kernels (default) instead of the prefill tiles (probe A/B).
    pub static VERIFY_KERNELS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub fn combine(dev: &Arc<CudaDevice>, sc: &MoeScratch, out: u64, m: usize) -> Result<()> {
    ink2_launch!(dev, "ink2_moe_combine", (m as u32, 1, 1), (256, 1, 1), 0,
                 (dptr(&sc.y, 0), dptr(&sc.rowidx, 0), dptr(&sc.wts, 0), out, sc.hidden as i32))
}

fn combine_ep(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, out: u64, m: usize) -> Result<()> {
    ink2_launch!(dev, "ink2_moe_combine_ep", (m as u32, 1, 1), (256, 1, 1), 0,
                 (dptr(&sc.y, 0), dptr(&sc.rowidx, 0), dptr(&sc.wts, 0), out, lay.hidden as i32))
}

/// The whole MoE block: x [m][H] fp32 -> out [m][H] fp32 (stream-ordered, no host sync).
pub fn forward(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, x: u64, out: u64, m: usize) -> Result<()> {
    router(dev, lay, sc, x, m)?;
    if lay.tfq5.is_some() {
        return experts_tfq5(dev, lay, sc, x, out, m);
    }
    if lay.exl3.is_some() {
        if m <= 3 {
            experts_exl3_decode(dev, lay, sc, m, 3)?;
        } else if m <= 16 || (m <= VERIFY_MAX_M && VERIFY_KERNELS.with(|c| c.get()) && super::k1::verify_class()) {
            // Compact-row EP verify for m >= 4: eliminates ~7.5x wasted Hadamard work & HBM traffic on esel*m
            // while running the PIPE=4 + L2-prefetched ink2_exl3_gemm_vt (100% bit-identical per row).
            route_ep(dev, lay, sc, m, 16)?;
            experts_exl3_tiles(dev, lay, sc, m, 16, true)?;
        } else {
            route_ep(dev, lay, sc, m, PF_ROWS)?;
            experts_exl3_tiles(dev, lay, sc, m, PF_ROWS, false)?;
        }
        return combine_ep(dev, lay, sc, out, m);
    }
    if m <= 16 {
        experts_decode(dev, lay, sc, m, 3)?;
    } else if m <= VERIFY_MAX_M && VERIFY_KERNELS.with(|c| c.get()) && super::k1::verify_class() {
        route_prefill(dev, sc, m)?;
        experts_verify(dev, lay, sc, m, 3)?;
    } else {
        route_prefill(dev, sc, m)?;
        experts_prefill(dev, lay, sc, m, 3)?;
    }
    combine(dev, sc, out, m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2::actq::cpu;

    #[test]
    fn fast_e4m3_and_e2m1_match_cpu_ref() {
        let mut samples = vec![
            0.0f32, 1e-6, 0.001, 0.001953125, 0.00390625, 0.0078125, 0.015625,
            0.01562501, 0.0146484375, 0.0166015625, 0.1, 0.25, 0.5, 0.75, 1.0,
            1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 15.9,
            16.0, 255.0, 447.9, 448.0, 448.1, 1000.0,
        ];
        for i in 1..2000 {
            samples.push((i as f32) * 0.00314159);
            samples.push((i as f32) * 0.27182818);
        }
        for &v in &samples {
            let (b0, x0) = cpu::e4m3_rn(v);
            let (b1, x1) = e4m3_pos_rn_fast(v);
            assert_eq!(b0, b1, "e4m3_pos_rn_fast mismatch at {v}: ref=0x{b0:02x} fast=0x{b1:02x}");
            assert_eq!(x0.to_bits(), x1.to_bits(), "e4m3 value mismatch at {v}");
            for s in [1.0f32, -1.0f32] {
                let sv = s * v;
                let (c0, y0) = cpu::e2m1_rn(sv);
                let (c1, y1) = e2m1_rn_fast(sv);
                assert_eq!(c0, c1, "e2m1_rn_fast mismatch at {sv}: ref={c0} fast={c1}");
                assert_eq!(y0.to_bits(), y1.to_bits(), "e2m1 value mismatch at {sv}");
            }
        }
    }

    #[test]
    fn mxfp8_to_nvfp4_transcode_accuracy_and_zero() {
        let (n, k) = (64usize, 128usize);
        let mut orig = vec![0.0f32; n * k];
        let mut mx_c = Vec::with_capacity(n * k);
        let mut mx_s = Vec::with_capacity(n * (k / 32));
        let mut st: u64 = 0x1234_5678_9abc_def0;
        for r in 0..n {
            let mut row = [0.0f32; 128];
            for c in 0..k {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = ((st >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = ((st >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                row[c] = (u1 + u2) * 0.08;
            }
            let (rc, rs) = cpu::mx8_row(&row);
            for c in 0..k { orig[r * k + c] = cpu::mx8_deq(&rc, &rs, c); }
            mx_c.extend_from_slice(&rc);
            mx_s.extend_from_slice(&rs);
        }
        let (nv_c, nv_s, amax, den) = mxfp8_to_nvfp4_expert(&mx_c, &mx_s, n, k);
        assert_eq!(nv_c.len(), n * (k / 2));
        assert_eq!(nv_s.len(), n * (k / 16));
        assert!(amax > 0.0 && amax.is_finite());
        assert_eq!(den, 1536.0);
        let outer = amax / den;
        let (mut err2, mut sig2) = (0.0f64, 0.0f64);
        for r in 0..n {
            let rc = &nv_c[r * (k / 2)..(r + 1) * (k / 2)];
            let rs = &nv_s[r * (k / 16)..(r + 1) * (k / 16)];
            for c in 0..k {
                let rec = cpu::nv4_deq(rc, rs, c) * outer;
                assert!(rec.is_finite(), "non-finite transcoded weight at ({r},{c})");
                let d = (rec - orig[r * k + c]) as f64;
                err2 += d * d;
                sig2 += (orig[r * k + c] as f64).powi(2);
            }
        }
        let rel_rmse = (err2 / sig2).sqrt();
        assert!(rel_rmse < 0.10, "rel_rmse too high: {rel_rmse}");

        // Zero matrix edge case
        let zc = vec![0u8; n * k];
        let zs = vec![127u8; n * (k / 32)];
        let (znvc, znvs, zamax, _) = mxfp8_to_nvfp4_expert(&zc, &zs, n, k);
        assert_eq!(zamax, 0.0);
        assert!(znvc.iter().all(|&b| b == 0));
        assert!(znvs.iter().all(|&b| b == 0));
    }
}
