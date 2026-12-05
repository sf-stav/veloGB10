//! GPU weight structures and parallel loader for `FlintForCausalLM`, supporting BOTH:
//!   1. `RecursiveSI/flint-v1.1-nvfp4` (`ModelOptNvfp4`: native QAT+OPD `W4A16_NVFP4`)
//!   2. `RecursiveSI/flint-v1.1` (`StockBf16`: default 0-ULP lossless `Bf12` B32 `-25%` DRAM,
//!      or raw B32 BF16 via `--flint-stock-weights bf16`, or 4/6-MSE NVFP4 via `--flint-stock-weights nvfp4`).

use crate::bf12::{b32_pack_bf12, Bf12B32};
use crate::flint::config::{FlintConfig, PackFormat};
use crate::flint::pack::{
    b32_pack_bf16, nv4_frag_into, pair_gate_up_tiles, slice_cols_2d, slice_rows, FlintPack,
};
use crate::flint::tp::shard::{Rank, HEAD_DIM};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StockWeightMode {
    /// Default on `RecursiveSI/flint-v1.1`: 0-ULP lossless 12-bit exponent-window B32 (`~59.7 GB`).
    Bf12,
    /// Raw B32 BF16 (`--flint-stock-weights bf16`, `~79.6 GB`, 0-ULP identity reference).
    Bf16,
    /// On-load 4/6-MSE NVFP4 quantization (`--flint-stock-weights nvfp4`, `~22.9 GB`).
    Nvfp4,
}

impl StockWeightMode {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(|x| x.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("bf12") | Some("lossless") | Some("auto") => Ok(Self::Bf12),
            Some("bf16") | Some("bfloat16") => Ok(Self::Bf16),
            Some("nvfp4") | Some("fp4") => Ok(Self::Nvfp4),
            Some(other) => bail!("--flint-stock-weights: expected bf12|bf16|nvfp4, got {other:?}"),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12-lossless",
            Self::Bf16 => "bf16-b32",
            Self::Nvfp4 => "nvfp4-46mse",
        }
    }
}

pub enum LinearWeight {
    Nv4 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        gs_tiles: Option<CudaSlice<f32>>,
        gs_scalar: f32,
        n: usize,
        k: usize,
    },
    Bf12 {
        w12: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        n: usize,
        k: usize,
    },
    Bf16B32 {
        w16: CudaSlice<u8>,
        n: usize,
        k: usize,
    },
}

impl LinearWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Nv4 { n, .. } | Self::Bf12 { n, .. } | Self::Bf16B32 { n, .. } => *n,
        }
    }
    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Nv4 { k, .. } | Self::Bf12 { k, .. } | Self::Bf16B32 { k, .. } => *k,
        }
    }
    #[inline]
    pub fn uses_f16_act(&self) -> bool {
        false
    }
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w, s, gs_tiles, .. } => {
                (w.len() + s.len() + gs_tiles.as_ref().map_or(0, |g| g.len() * 4)) as u64
            }
            Self::Bf12 { w12, esc_off, esc_kv, .. } => {
                (w12.len() + esc_off.len() * 4 + esc_kv.len() * 8) as u64
            }
            Self::Bf16B32 { w16, .. } => w16.len() as u64,
        }
    }
}

pub enum SwigluPairWeight {
    Nv4 {
        w13: CudaSlice<u8>,
        s13: CudaSlice<u8>,
        gs_gate: f32,
        gs_up: f32,
        ni: usize,
        k: usize,
    },
    Bf12 {
        w12: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        ni: usize,
        k: usize,
    },
    Bf16B32 {
        w16: CudaSlice<u8>,
        ni: usize,
        k: usize,
    },
}

impl SwigluPairWeight {
    #[inline]
    pub fn ni(&self) -> usize {
        match self {
            Self::Nv4 { ni, .. } | Self::Bf12 { ni, .. } | Self::Bf16B32 { ni, .. } => *ni,
        }
    }
    #[inline]
    pub fn uses_f16_act(&self) -> bool {
        false
    }
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w13, s13, .. } => (w13.len() + s13.len()) as u64,
            Self::Bf12 { w12, esc_off, esc_kv, .. } => {
                (w12.len() + esc_off.len() * 4 + esc_kv.len() * 8) as u64
            }
            Self::Bf16B32 { w16, .. } => w16.len() as u64,
        }
    }
}

pub enum RoutedExpertsWeight {
    Nv4 {
        w13: CudaSlice<u8>,
        s13: CudaSlice<u8>,
        gs13: CudaSlice<f32>,
        w2: CudaSlice<u8>,
        s2: CudaSlice<u8>,
        gs2: CudaSlice<f32>,
        e0: usize,
        e1: usize,
        ni: usize,
        k: usize,
    },
    Bf12 {
        w13: CudaSlice<u8>,
        esc_off13: CudaSlice<i32>,
        esc_kv13: CudaSlice<u64>,
        ebs13: CudaSlice<u32>,
        w2: CudaSlice<u8>,
        esc_off2: CudaSlice<i32>,
        esc_kv2: CudaSlice<u64>,
        ebs2: CudaSlice<u32>,
        e0: usize,
        e1: usize,
        ni: usize,
        k: usize,
    },
    Bf16B32 {
        w13: CudaSlice<u8>,
        w2: CudaSlice<u8>,
        e0: usize,
        e1: usize,
        ni: usize,
        k: usize,
    },
    Tfq5 {
        lut_fp16: Arc<CudaSlice<u16>>,
        gt_w: CudaSlice<u32>,
        up_w: CudaSlice<u32>,
        dn_w: CudaSlice<u32>,
        gt_sc: CudaSlice<u16>,
        up_sc: CudaSlice<u16>,
        dn_sc: CudaSlice<u16>,
        gt_su: CudaSlice<u16>,
        gt_sv: CudaSlice<u16>,
        up_su: CudaSlice<u16>,
        up_sv: CudaSlice<u16>,
        dn_su: CudaSlice<u16>,
        dn_sv: CudaSlice<u16>,
        gt_w_stride: u64,
        up_w_stride: u64,
        dn_w_stride: u64,
        gt_rx2: i32,
        up_rx2: i32,
        dn_rx2: i32,
        e0: usize,
        e1: usize,
        ni: usize,
        k: usize,
    },
}

impl RoutedExpertsWeight {
    #[inline]
    pub fn e_local(&self) -> usize {
        match self {
            Self::Nv4 { e0, e1, .. }
            | Self::Bf12 { e0, e1, .. }
            | Self::Bf16B32 { e0, e1, .. }
            | Self::Tfq5 { e0, e1, .. } => e1 - e0,
        }
    }
    #[inline]
    pub fn uses_f16_act(&self) -> bool {
        false
    }
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w13, s13, gs13, w2, s2, gs2, .. } => {
                (w13.len() + s13.len() + gs13.len() * 4 + w2.len() + s2.len() + gs2.len() * 4) as u64
            }
            Self::Bf12 { w13, esc_off13, esc_kv13, ebs13, w2, esc_off2, esc_kv2, ebs2, .. } => {
                (w13.len()
                    + esc_off13.len() * 4
                    + esc_kv13.len() * 8
                    + ebs13.len() * 4
                    + w2.len()
                    + esc_off2.len() * 4
                    + esc_kv2.len() * 8
                    + ebs2.len() * 4) as u64
            }
            Self::Bf16B32 { w13, w2, .. } => (w13.len() + w2.len()) as u64,
            Self::Tfq5 {
                gt_w, up_w, dn_w,
                gt_sc, up_sc, dn_sc,
                gt_su, gt_sv, up_su, up_sv, dn_su, dn_sv,
                ..
            } => {
                ((gt_w.len() + up_w.len() + dn_w.len()) * 4
                    + (gt_sc.len() + up_sc.len() + dn_sc.len()
                        + gt_su.len() + gt_sv.len() + up_su.len() + up_sv.len() + dn_su.len() + dn_sv.len()) * 2) as u64
            }
        }
    }
}

pub struct AttnWeights {
    pub qkv: LinearWeight,
    pub o_proj: LinearWeight,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub sink: CudaSlice<u16>,
}

pub enum MlpWeights {
    Dense {
        gu: SwigluPairWeight,
        down: LinearWeight,
    },
    Moe {
        router_w: CudaSlice<u16>,
        expert_bias: Option<CudaSlice<f32>>,
        shared_gu: SwigluPairWeight,
        shared_down: LinearWeight,
        routed: RoutedExpertsWeight,
    },
}

pub struct LayerWeights {
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub attn: AttnWeights,
    pub mlp: MlpWeights,
}

pub struct ModelWeights {
    pub embed: CudaSlice<u16>,
    pub norm: CudaSlice<u16>,
    pub lm_head: LinearWeight,
    pub layers: Vec<LayerWeights>,
    pub inv_freq: CudaSlice<f32>,
    pub q_to_kvh: CudaSlice<i32>,
    pub uses_f16_act: bool,
    pub device_bytes: u64,
}

fn upload_nv4_linear(
    dev: &Arc<CudaDevice>,
    codes: &[u8],
    scales: &[u8],
    gs_tiles: Option<&[f32]>,
    gs_scalar: f32,
    n: usize,
    k: usize,
) -> Result<LinearWeight> {
    ensure!(n % 16 == 0 && k % 64 == 0, "flint nv4 linear [{n}, {k}] must be 16x64 aligned");
    let mut w = vec![0u8; codes.len()];
    let mut s = vec![0u8; scales.len()];
    nv4_frag_into(codes, scales, n, k, &mut w, &mut s);
    let gt = match gs_tiles {
        Some(g) => Some(dev.htod_sync_copy(g)?),
        None => None,
    };
    Ok(LinearWeight::Nv4 {
        w: dev.htod_sync_copy(&w)?,
        s: dev.htod_sync_copy(&s)?,
        gs_tiles: gt,
        gs_scalar,
        n,
        k,
    })
}

fn upload_nv4_swiglu(
    dev: &Arc<CudaDevice>,
    cg: &[u8],
    sg: &[u8],
    gs_gate: f32,
    cu: &[u8],
    su: &[u8],
    gs_up: f32,
    ni: usize,
    k: usize,
) -> Result<SwigluPairWeight> {
    let c13 = pair_gate_up_tiles(cg, cu, ni, k / 2);
    let s13_rm = pair_gate_up_tiles(sg, su, ni, k / 16);
    let mut w13 = vec![0u8; c13.len()];
    let mut s13 = vec![0u8; s13_rm.len()];
    nv4_frag_into(&c13, &s13_rm, 2 * ni, k, &mut w13, &mut s13);
    Ok(SwigluPairWeight::Nv4 {
        w13: dev.htod_sync_copy(&w13)?,
        s13: dev.htod_sync_copy(&s13)?,
        gs_gate,
        gs_up,
        ni,
        k,
    })
}

pub(crate) fn upload_bf_linear(
    dev: &Arc<CudaDevice>,
    bits: &[u16],
    n: usize,
    k: usize,
    mode: StockWeightMode,
) -> Result<LinearWeight> {
    match mode {
        StockWeightMode::Bf12 => {
            let p: Bf12B32 = b32_pack_bf12(bits, n, k);
            Ok(LinearWeight::Bf12 {
                w12: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                eb: p.e_base,
                n,
                k,
            })
        }
        StockWeightMode::Bf16 => {
            let b32 = b32_pack_bf16(bits, n, k);
            Ok(LinearWeight::Bf16B32 { w16: dev.htod_sync_copy(&b32)?, n, k })
        }
        StockWeightMode::Nvfp4 => {
            let wf: Vec<f32> = bits.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(16);
            let (codes, scales, gs) = crate::quant::quantize_nvfp4_46mse(&wf, n, k, th);
            upload_nv4_linear(dev, &codes, &scales, None, gs, n, k)
        }
    }
}

pub(crate) fn upload_bf_swiglu(
    dev: &Arc<CudaDevice>,
    gate_u16: &[u16],
    up_u16: &[u16],
    ni: usize,
    k: usize,
    mode: StockWeightMode,
) -> Result<SwigluPairWeight> {
    match mode {
        StockWeightMode::Bf12 => {
            let paired = pair_gate_up_tiles(gate_u16, up_u16, ni, k);
            let p = b32_pack_bf12(&paired, 2 * ni, k);
            Ok(SwigluPairWeight::Bf12 {
                w12: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                eb: p.e_base,
                ni,
                k,
            })
        }
        StockWeightMode::Bf16 => {
            let paired = pair_gate_up_tiles(gate_u16, up_u16, ni, k);
            let b32 = b32_pack_bf16(&paired, 2 * ni, k);
            Ok(SwigluPairWeight::Bf16B32 { w16: dev.htod_sync_copy(&b32)?, ni, k })
        }
        StockWeightMode::Nvfp4 => {
            let gf: Vec<f32> = gate_u16.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
            let uf: Vec<f32> = up_u16.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(16);
            let (cg, sg, gsg) = crate::quant::quantize_nvfp4_46mse(&gf, ni, k, th);
            let (cu, su, gsu) = crate::quant::quantize_nvfp4_46mse(&uf, ni, k, th);
            upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k)
        }
    }
}

fn read_nv4_row_band(
    pack: &FlintPack,
    prefix: &str,
    r0: usize,
    r1: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (codes, scales, gs, n, k) = pack.read_nvfp4_raw(prefix)?;
    if pack.presliced || (r0 == 0 && r1 == n) {
        ensure!(n == r1 - r0, "{prefix}: expected {} rows, got {n}", r1 - r0);
        return Ok((codes, scales, gs, n, k));
    }
    let cs = slice_rows(&codes, k / 2, r0, r1);
    let ss = slice_rows(&scales, k / 16, r0, r1);
    Ok((cs, ss, gs, r1 - r0, k))
}

fn read_nv4_col_band(
    pack: &FlintPack,
    prefix: &str,
    c0: usize,
    c1: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (codes, scales, gs, n, k) = pack.read_nvfp4_raw(prefix)?;
    if pack.presliced || (c0 == 0 && c1 == k) {
        ensure!(k == c1 - c0, "{prefix}: expected {} cols, got {k}", c1 - c0);
        return Ok((codes, scales, gs, n, k));
    }
    let cs = slice_cols_2d(&codes, n, k / 2, c0 / 2, c1 / 2);
    let ss = slice_cols_2d(&scales, n, k / 16, c0 / 16, c1 / 16);
    Ok((cs, ss, gs, n, c1 - c0))
}

fn read_bf_row_band(
    pack: &FlintPack,
    prefix: &str,
    r0: usize,
    r1: usize,
) -> Result<(Vec<u16>, usize, usize)> {
    let wname = format!("{prefix}.weight");
    let wr = pack.st.get(&wname)?;
    let (n, k) = (wr.shape[0], wr.shape[1]);
    let bits = pack.read_bf16_u16(&wname)?;
    if pack.presliced || (r0 == 0 && r1 == n) {
        ensure!(n == r1 - r0, "{wname}: expected {} rows, got {n}", r1 - r0);
        return Ok((bits, n, k));
    }
    Ok((slice_rows(&bits, k, r0, r1), r1 - r0, k))
}

fn read_bf_col_band(
    pack: &FlintPack,
    prefix: &str,
    c0: usize,
    c1: usize,
) -> Result<(Vec<u16>, usize, usize)> {
    let wname = format!("{prefix}.weight");
    let wr = pack.st.get(&wname)?;
    let (n, k) = (wr.shape[0], wr.shape[1]);
    let bits = pack.read_bf16_u16(&wname)?;
    if pack.presliced || (c0 == 0 && c1 == k) {
        ensure!(k == c1 - c0, "{wname}: expected {} cols, got {k}", c1 - c0);
        return Ok((bits, n, k));
    }
    Ok((slice_cols_2d(&bits, n, k, c0, c1), n, c1 - c0))
}

fn concat_bf12_experts(dev: &Arc<CudaDevice>, parts: Vec<Bf12B32>) -> Result<(CudaSlice<u8>, CudaSlice<i32>, CudaSlice<u64>, CudaSlice<u32>)> {
    let e_local = parts.len();
    let ntiles = parts.first().map_or(0, |p| p.ntiles);
    let tile_b = parts.first().map_or(0, |p| p.buf.len());
    let mut w12 = Vec::with_capacity(e_local * tile_b);
    let mut esc_off = Vec::with_capacity(e_local * ntiles + 1);
    esc_off.push(0i32);
    let total_esc: usize = parts.iter().map(|p| p.n_escapes).sum();
    let mut esc_kv = Vec::with_capacity(total_esc.max(1));
    let mut ebs = Vec::with_capacity(e_local);
    let mut running = 0i32;
    for p in parts {
        w12.extend_from_slice(&p.buf);
        for t in 0..p.ntiles {
            esc_off.push(running + p.esc_off[t + 1]);
        }
        running += p.n_escapes as i32;
        if p.n_escapes > 0 {
            esc_kv.extend_from_slice(&p.esc_kv[..p.n_escapes]);
        }
        ebs.push(p.e_base);
    }
    if esc_kv.is_empty() {
        esc_kv.push(0u64);
    }
    Ok((
        dev.htod_sync_copy(&w12)?,
        dev.htod_sync_copy(&esc_off)?,
        dev.htod_sync_copy(&esc_kv)?,
        dev.htod_sync_copy(&ebs)?,
    ))
}

fn load_routed_experts(
    dev: &Arc<CudaDevice>,
    pack: &FlintPack,
    layer: usize,
    rank: &Rank,
    stock_mode: StockWeightMode,
    tfq5_lut: Option<&Arc<CudaSlice<u16>>>,
) -> Result<RoutedExpertsWeight> {
    let (e0, e1) = (rank.e0, rank.e1);
    let e_local = e1 - e0;
    let ni = pack.cfg.moe_intermediate_size;
    let k = pack.cfg.hidden_size;
    let n_gu = 2 * ni;
    let n_dn = k;

    if pack.cfg.pack_format == PackFormat::AsymTfq5 {
        let lut = tfq5_lut.ok_or_else(|| anyhow::anyhow!("missing PWV5 LUT for AsymTfq5"))?;
        let tpath = crate::flint::tfq5::tfq5_layer_path(&pack.dir, layer);
        let h = crate::flint::tfq5::Tfq5SwigluLayerHost::load_ep_slice(
            &tpath,
            e0,
            e1,
            pack.cfg.num_experts,
            k,
            ni,
        )?;
        let z32 = |v: &[u32]| -> Result<CudaSlice<u32>> {
            if v.is_empty() { Ok(dev.alloc_zeros::<u32>(1)?) } else { Ok(dev.htod_sync_copy(v)?) }
        };
        let z16 = |v: &[u16]| -> Result<CudaSlice<u16>> {
            if v.is_empty() { Ok(dev.alloc_zeros::<u16>(1)?) } else { Ok(dev.htod_sync_copy(v)?) }
        };
        return Ok(RoutedExpertsWeight::Tfq5 {
            lut_fp16: Arc::clone(lut),
            gt_w: z32(&h.gt_w)?,
            up_w: z32(&h.up_w)?,
            dn_w: z32(&h.dn_w)?,
            gt_sc: z16(&h.gt_sc)?,
            up_sc: z16(&h.up_sc)?,
            dn_sc: z16(&h.dn_sc)?,
            gt_su: z16(&h.gt_su)?,
            gt_sv: z16(&h.gt_sv)?,
            up_su: z16(&h.up_su)?,
            up_sv: z16(&h.up_sv)?,
            dn_su: z16(&h.dn_su)?,
            dn_sv: z16(&h.dn_sv)?,
            gt_w_stride: h.gt_words_per_e as u64,
            up_w_stride: h.up_words_per_e as u64,
            dn_w_stride: h.dn_words_per_e as u64,
            gt_rx2: h.gt_rx2 as i32,
            up_rx2: h.up_rx2 as i32,
            dn_rx2: h.dn_rx2 as i32,
            e0,
            e1,
            ni,
            k,
        });
    }

    if pack.cfg.pack_format == PackFormat::ModelOptNvfp4 {
        let w13_e = n_gu * (k / 2);
        let s13_e = n_gu * (k / 16);
        let w2_e = n_dn * (ni / 2);
        let s2_e = n_dn * (ni / 16);
        let mut w13 = vec![0u8; e_local * w13_e];
        let mut s13 = vec![0u8; e_local * s13_e];
        let mut gs13 = vec![0.0f32; e_local * 2];
        let mut w2 = vec![0u8; e_local * w2_e];
        let mut s2 = vec![0u8; e_local * s2_e];
        let mut gs2 = vec![0.0f32; e_local];

        let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).clamp(1, 16);
        let per = e_local.div_ceil(th).max(1);
        std::thread::scope(|sco| -> Result<()> {
            let mut handles = Vec::new();
            let mut w13_rem = w13.as_mut_slice();
            let mut s13_rem = s13.as_mut_slice();
            let mut gs13_rem = gs13.as_mut_slice();
            let mut w2_rem = w2.as_mut_slice();
            let mut s2_rem = s2.as_mut_slice();
            let mut gs2_rem = gs2.as_mut_slice();
            let mut cur = 0usize;
            while cur < e_local {
                let cnt = per.min(e_local - cur);
                let (w13_c, r1) = w13_rem.split_at_mut(cnt * w13_e); w13_rem = r1;
                let (s13_c, r2) = s13_rem.split_at_mut(cnt * s13_e); s13_rem = r2;
                let (gs13_c, r3) = gs13_rem.split_at_mut(cnt * 2); gs13_rem = r3;
                let (w2_c, r4) = w2_rem.split_at_mut(cnt * w2_e); w2_rem = r4;
                let (s2_c, r5) = s2_rem.split_at_mut(cnt * s2_e); s2_rem = r5;
                let (gs2_c, r6) = gs2_rem.split_at_mut(cnt); gs2_rem = r6;
                let start = cur;
                cur += cnt;
                handles.push(sco.spawn(move || -> Result<()> {
                    for i in 0..cnt {
                        let ge = e0 + start + i;
                        let ep = format!("model.layers.{layer}.mlp.experts.{ge}");
                        let (cg, sg, gsg, _, _) = pack.read_nvfp4_raw(&format!("{ep}.gate_proj"))?;
                        let (cu, su, gsu, _, _) = pack.read_nvfp4_raw(&format!("{ep}.up_proj"))?;
                        let (cd, sd, gsd, _, _) = pack.read_nvfp4_raw(&format!("{ep}.down_proj"))?;
                        let c13 = pair_gate_up_tiles(&cg, &cu, ni, k / 2);
                        let s13_rm = pair_gate_up_tiles(&sg, &su, ni, k / 16);
                        nv4_frag_into(
                            &c13,
                            &s13_rm,
                            n_gu,
                            k,
                            &mut w13_c[i * w13_e..(i + 1) * w13_e],
                            &mut s13_c[i * s13_e..(i + 1) * s13_e],
                        );
                        gs13_c[2 * i] = gsg;
                        gs13_c[2 * i + 1] = gsu;
                        nv4_frag_into(
                            &cd,
                            &sd,
                            n_dn,
                            ni,
                            &mut w2_c[i * w2_e..(i + 1) * w2_e],
                            &mut s2_c[i * s2_e..(i + 1) * s2_e],
                        );
                        gs2_c[i] = gsd;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("flint nv4 expert thread panicked"))??;
            }
            Ok(())
        })?;

        return Ok(RoutedExpertsWeight::Nv4 {
            w13: dev.htod_sync_copy(&w13)?,
            s13: dev.htod_sync_copy(&s13)?,
            gs13: dev.htod_sync_copy(&gs13)?,
            w2: dev.htod_sync_copy(&w2)?,
            s2: dev.htod_sync_copy(&s2)?,
            gs2: dev.htod_sync_copy(&gs2)?,
            e0,
            e1,
            ni,
            k,
        });
    }

    // Stock BF16 routed experts -> Bf12 (lossless default), Bf16B32, or Nvfp4 (4/6-MSE):
    match stock_mode {
        StockWeightMode::Bf12 => {
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).clamp(1, 16);
            let per = e_local.div_ceil(th).max(1);
            let (gu_parts, dn_parts) = std::thread::scope(|sco| -> Result<(Vec<Bf12B32>, Vec<Bf12B32>)> {
                let mut handles = Vec::new();
                let mut cur = 0usize;
                while cur < e_local {
                    let cnt = per.min(e_local - cur);
                    let start = cur;
                    cur += cnt;
                    handles.push(sco.spawn(move || -> Result<(Vec<Bf12B32>, Vec<Bf12B32>)> {
                        let mut gu_v = Vec::with_capacity(cnt);
                        let mut dn_v = Vec::with_capacity(cnt);
                        for i in 0..cnt {
                            let ge = e0 + start + i;
                            let ep = format!("model.layers.{layer}.mlp.experts.{ge}");
                            let gw = pack.read_bf16_u16(&format!("{ep}.gate_proj.weight"))?;
                            let uw = pack.read_bf16_u16(&format!("{ep}.up_proj.weight"))?;
                            let dw = pack.read_bf16_u16(&format!("{ep}.down_proj.weight"))?;
                            let paired = pair_gate_up_tiles(&gw, &uw, ni, k);
                            gu_v.push(crate::bf12::b32_pack_bf12_seq(&paired, n_gu, k));
                            dn_v.push(crate::bf12::b32_pack_bf12_seq(&dw, n_dn, ni));
                        }
                        Ok((gu_v, dn_v))
                    }));
                }
                let mut all_gu = Vec::with_capacity(e_local);
                let mut all_dn = Vec::with_capacity(e_local);
                for h in handles {
                    let (g, d) = h.join().map_err(|_| anyhow::anyhow!("flint bf12 expert thread panicked"))??;
                    all_gu.extend(g);
                    all_dn.extend(d);
                }
                Ok((all_gu, all_dn))
            })?;
            let (w13, esc_off13, esc_kv13, ebs13) = concat_bf12_experts(dev, gu_parts)?;
            let (w2, esc_off2, esc_kv2, ebs2) = concat_bf12_experts(dev, dn_parts)?;
            Ok(RoutedExpertsWeight::Bf12 {
                w13, esc_off13, esc_kv13, ebs13,
                w2, esc_off2, esc_kv2, ebs2,
                e0, e1, ni, k,
            })
        }
        StockWeightMode::Bf16 => {
            let w13_e = (n_gu / 16) * (k / 32) * 1024;
            let w2_e = (n_dn / 16) * (ni / 32) * 1024;
            let mut w13 = vec![0u8; e_local * w13_e];
            let mut w2 = vec![0u8; e_local * w2_e];
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).clamp(1, 16);
            let per = e_local.div_ceil(th).max(1);
            std::thread::scope(|sco| -> Result<()> {
                let mut handles = Vec::new();
                let mut w13_rem = w13.as_mut_slice();
                let mut w2_rem = w2.as_mut_slice();
                let mut cur = 0usize;
                while cur < e_local {
                    let cnt = per.min(e_local - cur);
                    let (w13_c, r1) = w13_rem.split_at_mut(cnt * w13_e); w13_rem = r1;
                    let (w2_c, r2) = w2_rem.split_at_mut(cnt * w2_e); w2_rem = r2;
                    let start = cur;
                    cur += cnt;
                    handles.push(sco.spawn(move || -> Result<()> {
                        for i in 0..cnt {
                            let ge = e0 + start + i;
                            let ep = format!("model.layers.{layer}.mlp.experts.{ge}");
                            let gw = pack.read_bf16_u16(&format!("{ep}.gate_proj.weight"))?;
                            let uw = pack.read_bf16_u16(&format!("{ep}.up_proj.weight"))?;
                            let dw = pack.read_bf16_u16(&format!("{ep}.down_proj.weight"))?;
                            let paired = pair_gate_up_tiles(&gw, &uw, ni, k);
                            w13_c[i * w13_e..(i + 1) * w13_e].copy_from_slice(&b32_pack_bf16(&paired, n_gu, k));
                            w2_c[i * w2_e..(i + 1) * w2_e].copy_from_slice(&b32_pack_bf16(&dw, n_dn, ni));
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| anyhow::anyhow!("flint bf16 expert thread panicked"))??;
                }
                Ok(())
            })?;
            Ok(RoutedExpertsWeight::Bf16B32 {
                w13: dev.htod_sync_copy(&w13)?,
                w2: dev.htod_sync_copy(&w2)?,
                e0, e1, ni, k,
            })
        }
        StockWeightMode::Nvfp4 => {
            let w13_e = n_gu * (k / 2);
            let s13_e = n_gu * (k / 16);
            let w2_e = n_dn * (ni / 2);
            let s2_e = n_dn * (ni / 16);
            let mut w13 = vec![0u8; e_local * w13_e];
            let mut s13 = vec![0u8; e_local * s13_e];
            let mut gs13 = vec![0.0f32; e_local * 2];
            let mut w2 = vec![0u8; e_local * w2_e];
            let mut s2 = vec![0u8; e_local * s2_e];
            let mut gs2 = vec![0.0f32; e_local];
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).clamp(1, 16);
            let per = e_local.div_ceil(th).max(1);
            std::thread::scope(|sco| -> Result<()> {
                let mut handles = Vec::new();
                let mut w13_rem = w13.as_mut_slice();
                let mut s13_rem = s13.as_mut_slice();
                let mut gs13_rem = gs13.as_mut_slice();
                let mut w2_rem = w2.as_mut_slice();
                let mut s2_rem = s2.as_mut_slice();
                let mut gs2_rem = gs2.as_mut_slice();
                let mut cur = 0usize;
                while cur < e_local {
                    let cnt = per.min(e_local - cur);
                    let (w13_c, r1) = w13_rem.split_at_mut(cnt * w13_e); w13_rem = r1;
                    let (s13_c, r2) = s13_rem.split_at_mut(cnt * s13_e); s13_rem = r2;
                    let (gs13_c, r3) = gs13_rem.split_at_mut(cnt * 2); gs13_rem = r3;
                    let (w2_c, r4) = w2_rem.split_at_mut(cnt * w2_e); w2_rem = r4;
                    let (s2_c, r5) = s2_rem.split_at_mut(cnt * s2_e); s2_rem = r5;
                    let (gs2_c, r6) = gs2_rem.split_at_mut(cnt); gs2_rem = r6;
                    let start = cur;
                    cur += cnt;
                    handles.push(sco.spawn(move || -> Result<()> {
                        for i in 0..cnt {
                            let ge = e0 + start + i;
                            let ep = format!("model.layers.{layer}.mlp.experts.{ge}");
                            let (gf, _, _) = pack.read_linear_f32(&format!("{ep}.gate_proj"))?;
                            let (uf, _, _) = pack.read_linear_f32(&format!("{ep}.up_proj"))?;
                            let (df, _, _) = pack.read_linear_f32(&format!("{ep}.down_proj"))?;
                            let (cg, sg, gsg) = crate::quant::quantize_nvfp4_46mse(&gf, ni, k, 1);
                            let (cu, su, gsu) = crate::quant::quantize_nvfp4_46mse(&uf, ni, k, 1);
                            let (cd, sd, gsd) = crate::quant::quantize_nvfp4_46mse(&df, n_dn, ni, 1);
                            let c13 = pair_gate_up_tiles(&cg, &cu, ni, k / 2);
                            let s13_rm = pair_gate_up_tiles(&sg, &su, ni, k / 16);
                            nv4_frag_into(&c13, &s13_rm, n_gu, k, &mut w13_c[i * w13_e..(i + 1) * w13_e], &mut s13_c[i * s13_e..(i + 1) * s13_e]);
                            gs13_c[2 * i] = gsg;
                            gs13_c[2 * i + 1] = gsu;
                            nv4_frag_into(&cd, &sd, n_dn, ni, &mut w2_c[i * w2_e..(i + 1) * w2_e], &mut s2_c[i * s2_e..(i + 1) * s2_e]);
                            gs2_c[i] = gsd;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| anyhow::anyhow!("flint nv4-46mse expert thread panicked"))??;
                }
                Ok(())
            })?;
            Ok(RoutedExpertsWeight::Nv4 {
                w13: dev.htod_sync_copy(&w13)?,
                s13: dev.htod_sync_copy(&s13)?,
                gs13: dev.htod_sync_copy(&gs13)?,
                w2: dev.htod_sync_copy(&w2)?,
                s2: dev.htod_sync_copy(&s2)?,
                gs2: dev.htod_sync_copy(&gs2)?,
                e0, e1, ni, k,
            })
        }
    }
}

impl ModelWeights {
    pub fn load(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: &Rank,
        stock_mode: StockWeightMode,
        n_layers_limit: Option<usize>,
        use_stage_cache: bool,
    ) -> Result<(Self, FlintConfig)> {
        let pack = FlintPack::open(dir)?;
        let cfg = pack.cfg.clone();
        let nl = n_layers_limit.unwrap_or(cfg.num_hidden_layers).min(cfg.num_hidden_layers);

        let can_stage = use_stage_cache && cfg.pack_format != PackFormat::AsymTfq5;
        if can_stage && nl == cfg.num_hidden_layers {
            if let Some(cached) = super::stage::try_load(dev, dir, &cfg, rank, stock_mode)? {
                return Ok((cached, cfg));
            }
        }

        let t0 = std::time::Instant::now();
        let tfq5_lut = if cfg.pack_format == PackFormat::AsymTfq5 {
            let pw = crate::flint::tfq5::PwV5Tables::load(dir)?;
            Some(Arc::new(dev.htod_sync_copy(&pw.lut_fp16)?))
        } else {
            None
        };

        let emb_u16 = pack.read_bf16_u16("model.embed_tokens.weight")?;
        let norm_u16 = pack.read_bf16_u16("model.norm.weight")?;
        let embed = dev.htod_sync_copy(&emb_u16)?;
        let norm = dev.htod_sync_copy(&norm_u16)?;

        let lm_head = if cfg.pack_format == PackFormat::ModelOptNvfp4 {
            let (c, s, gs, vn, k) = read_nv4_row_band(&pack, "lm_head", rank.v0, rank.v0 + rank.vn)?;
            upload_nv4_linear(dev, &c, &s, None, gs, vn, k)?
        } else {
            let (bits, vn, k) = read_bf_row_band(&pack, "lm_head", rank.v0, rank.v0 + rank.vn)?;
            upload_bf_linear(dev, &bits, vn, k, stock_mode)?
        };

        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("model.layers.{l}");
            let input_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.input_layernorm.weight"))?)?;
            let post_attn_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.post_attention_layernorm.weight"))?)?;
            let q_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.self_attn.q_norm.weight"))?)?;
            let k_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.self_attn.k_norm.weight"))?)?;
            let sink_all = if cfg.learnable_sinks {
                pack.read_bf16_u16(&format!("{p}.self_attn.softmax_offset"))?
            } else {
                vec![half::bf16::from_f32(-1e30).to_bits(); cfg.num_attention_heads]
            };
            let sink_slice = if pack.presliced || (rank.h0 == 0 && rank.nh == sink_all.len()) {
                sink_all
            } else {
                sink_all[rank.h0..rank.h0 + rank.nh].to_vec()
            };
            let sink = dev.htod_sync_copy(&sink_slice)?;

            // Fuse Q + K + V into one `qkv` GEMM `[(nh + 2*nkv)*128, 2048]`:
            let qkv = if cfg.pack_format == PackFormat::ModelOptNvfp4 {
                let (cq, sq, gsq, nq_r, k) = read_nv4_row_band(
                    &pack,
                    &format!("{p}.self_attn.q_proj"),
                    rank.h0 * HEAD_DIM,
                    (rank.h0 + rank.nh) * HEAD_DIM,
                )?;
                let (ck, sk, gsk, nk_r, _) = read_nv4_row_band(
                    &pack,
                    &format!("{p}.self_attn.k_proj"),
                    rank.kv0 * HEAD_DIM,
                    (rank.kv0 + rank.nkv) * HEAD_DIM,
                )?;
                let (cv, sv, gsv, nv_r, _) = read_nv4_row_band(
                    &pack,
                    &format!("{p}.self_attn.v_proj"),
                    rank.kv0 * HEAD_DIM,
                    (rank.kv0 + rank.nkv) * HEAD_DIM,
                )?;
                let n_tot = nq_r + nk_r + nv_r;
                let mut codes = Vec::with_capacity(n_tot * (k / 2));
                codes.extend_from_slice(&cq);
                codes.extend_from_slice(&ck);
                codes.extend_from_slice(&cv);
                let mut scales = Vec::with_capacity(n_tot * (k / 16));
                scales.extend_from_slice(&sq);
                scales.extend_from_slice(&sk);
                scales.extend_from_slice(&sv);
                let mut gs_tiles = Vec::with_capacity(n_tot / 16);
                gs_tiles.resize(nq_r / 16, gsq);
                gs_tiles.resize((nq_r + nk_r) / 16, gsk);
                gs_tiles.resize(n_tot / 16, gsv);
                upload_nv4_linear(dev, &codes, &scales, Some(&gs_tiles), 1.0, n_tot, k)?
            } else {
                let (bq, nq_r, k) = read_bf_row_band(
                    &pack,
                    &format!("{p}.self_attn.q_proj"),
                    rank.h0 * HEAD_DIM,
                    (rank.h0 + rank.nh) * HEAD_DIM,
                )?;
                let (bk, nk_r, _) = read_bf_row_band(
                    &pack,
                    &format!("{p}.self_attn.k_proj"),
                    rank.kv0 * HEAD_DIM,
                    (rank.kv0 + rank.nkv) * HEAD_DIM,
                )?;
                let (bv, nv_r, _) = read_bf_row_band(
                    &pack,
                    &format!("{p}.self_attn.v_proj"),
                    rank.kv0 * HEAD_DIM,
                    (rank.kv0 + rank.nkv) * HEAD_DIM,
                )?;
                let n_tot = nq_r + nk_r + nv_r;
                let mut bits = Vec::with_capacity(n_tot * k);
                bits.extend_from_slice(&bq);
                bits.extend_from_slice(&bk);
                bits.extend_from_slice(&bv);
                upload_bf_linear(dev, &bits, n_tot, k, stock_mode)?
            };

            let o_proj = if cfg.pack_format == PackFormat::ModelOptNvfp4 {
                let (co, so, gso, n, k_loc) = read_nv4_col_band(
                    &pack,
                    &format!("{p}.self_attn.o_proj"),
                    rank.h0 * HEAD_DIM,
                    (rank.h0 + rank.nh) * HEAD_DIM,
                )?;
                upload_nv4_linear(dev, &co, &so, None, gso, n, k_loc)?
            } else {
                let (bo, n, k_loc) = read_bf_col_band(
                    &pack,
                    &format!("{p}.self_attn.o_proj"),
                    rank.h0 * HEAD_DIM,
                    (rank.h0 + rank.nh) * HEAD_DIM,
                )?;
                upload_bf_linear(dev, &bo, n, k_loc, stock_mode)?
            };

            let attn = AttnWeights { qkv, o_proj, q_norm, k_norm, sink };

            let mlp = if cfg.is_dense_layer(l) {
                let (gu, down) = if cfg.pack_format == PackFormat::ModelOptNvfp4 {
                    let (cg, sg, gsg, ni, k) = read_nv4_row_band(&pack, &format!("{p}.mlp.gate_proj"), rank.d0, rank.d1)?;
                    let (cu, su, gsu, _, _) = read_nv4_row_band(&pack, &format!("{p}.mlp.up_proj"), rank.d0, rank.d1)?;
                    let (cd, sd, gsd, n_dn, k_dn) = read_nv4_col_band(&pack, &format!("{p}.mlp.down_proj"), rank.d0, rank.d1)?;
                    (
                        upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k)?,
                        upload_nv4_linear(dev, &cd, &sd, None, gsd, n_dn, k_dn)?,
                    )
                } else {
                    let (bg, ni, k) = read_bf_row_band(&pack, &format!("{p}.mlp.gate_proj"), rank.d0, rank.d1)?;
                    let (bu, _, _) = read_bf_row_band(&pack, &format!("{p}.mlp.up_proj"), rank.d0, rank.d1)?;
                    let (bd, n_dn, k_dn) = read_bf_col_band(&pack, &format!("{p}.mlp.down_proj"), rank.d0, rank.d1)?;
                    (
                        upload_bf_swiglu(dev, &bg, &bu, ni, k, stock_mode)?,
                        upload_bf_linear(dev, &bd, n_dn, k_dn, stock_mode)?,
                    )
                };
                MlpWeights::Dense { gu, down }
            } else {
                let router_w = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.mlp.gate.weight"))?)?;
                let bname = format!("{p}.mlp.gate.expert_bias");
                let expert_bias = if pack.st.has(&bname) {
                    Some(dev.htod_sync_copy(&pack.read_f32(&bname)?)?)
                } else {
                    None
                };
                let (shared_gu, shared_down) = if cfg.pack_format == PackFormat::ModelOptNvfp4 {
                    let (cg, sg, gsg, ni, k) = read_nv4_row_band(&pack, &format!("{p}.mlp.shared_expert.gate_proj"), rank.s0, rank.s1)?;
                    let (cu, su, gsu, _, _) = read_nv4_row_band(&pack, &format!("{p}.mlp.shared_expert.up_proj"), rank.s0, rank.s1)?;
                    let (cd, sd, gsd, n_dn, k_dn) = read_nv4_col_band(&pack, &format!("{p}.mlp.shared_expert.down_proj"), rank.s0, rank.s1)?;
                    (
                        upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k)?,
                        upload_nv4_linear(dev, &cd, &sd, None, gsd, n_dn, k_dn)?,
                    )
                } else {
                    let (bg, ni, k) = read_bf_row_band(&pack, &format!("{p}.mlp.shared_expert.gate_proj"), rank.s0, rank.s1)?;
                    let (bu, _, _) = read_bf_row_band(&pack, &format!("{p}.mlp.shared_expert.up_proj"), rank.s0, rank.s1)?;
                    let (bd, n_dn, k_dn) = read_bf_col_band(&pack, &format!("{p}.mlp.shared_expert.down_proj"), rank.s0, rank.s1)?;
                    (
                        upload_bf_swiglu(dev, &bg, &bu, ni, k, stock_mode)?,
                        upload_bf_linear(dev, &bd, n_dn, k_dn, stock_mode)?,
                    )
                };
                let routed = load_routed_experts(dev, &pack, l, rank, stock_mode, tfq5_lut.as_ref())?;
                MlpWeights::Moe { router_w, expert_bias, shared_gu, shared_down, routed }
            };

            layers.push(LayerWeights { input_norm, post_attn_norm, attn, mlp });
        }

        let inv_freq = dev.htod_sync_copy(&cfg.inv_freq_64())?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_local_kvh)?;

        let mut device_bytes = ((embed.len() + norm.len()) * 2 + inv_freq.len() * 4 + q_to_kvh.len() * 4) as u64
            + lm_head.device_bytes();
        if let Some(lut) = &tfq5_lut {
            device_bytes += (lut.len() * 2) as u64;
        }
        for lw in &layers {
            device_bytes += ((lw.input_norm.len() + lw.post_attn_norm.len() + lw.attn.q_norm.len() + lw.attn.k_norm.len() + lw.attn.sink.len()) * 2) as u64;
            device_bytes += lw.attn.qkv.device_bytes() + lw.attn.o_proj.device_bytes();
            match &lw.mlp {
                MlpWeights::Dense { gu, down } => {
                    device_bytes += gu.device_bytes() + down.device_bytes();
                }
                MlpWeights::Moe { router_w, expert_bias, shared_gu, shared_down, routed } => {
                    device_bytes += (router_w.len() * 2 + expert_bias.as_ref().map_or(0, |b| b.len() * 4)) as u64
                        + shared_gu.device_bytes()
                        + shared_down.device_bytes()
                        + routed.device_bytes();
                }
            }
        }

        let mw = Self {
            embed,
            norm,
            lm_head,
            layers,
            inv_freq,
            q_to_kvh,
            uses_f16_act: false,
            device_bytes,
        };

        if nl == cfg.num_hidden_layers {
            let fmt_lbl = match cfg.pack_format {
                PackFormat::ModelOptNvfp4 => "nvfp4".to_string(),
                PackFormat::StockBf16 => stock_mode.label().to_string(),
                PackFormat::AsymTfq5 => format!("asym-tfq5-3.0bpw+{}", stock_mode.label()),
            };
            crate::boot_report::notice(&format!(
                "Flint weights loaded on rank {}/{} ({}, {:.2} GB GPU in {:.2}s)",
                rank.rank,
                rank.world,
                fmt_lbl,
                device_bytes as f64 / 1e9,
                t0.elapsed().as_secs_f64(),
            ));
            if can_stage {
                let _ = super::stage::try_save(dev, dir, &cfg, rank, stock_mode, &mw);
            }
        }

        Ok((mw, cfg))
    }
}
