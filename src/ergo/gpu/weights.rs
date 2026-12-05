//! `ergo::gpu::weights` — Device-resident weight containers and `ShardReader`-backed parallel
//! loader for `Amazon-FMR/Ergo` (dense `bf12`/`bf16`/`mxfp8`/`nvfp4`, protected `head_dtype`,
//! `"mx1"` OCP MXFP4 MoE, precomputed `ErgoResidual` curves) and `Amazon-FMR/Ergo-dspark`
//! (`4/6-MSE nvfp4`/`bf12`/`bf16`), with zero-extra-RAM streaming NVMe `stage_cache`.

use super::dp;
use crate::ergo::boot::layer_load_progress;
use crate::ergo::config::{
    detect_ergo_pack_kind, ErgoConfig, ErgoDenseDtype, ErgoDraftDtype, ErgoDraftHeadDtype,
    ErgoDsparkConfig, ErgoIndex, ErgoMoeLayout, ErgoOptions, ErgoPackKind,
};
use crate::ergo::pack::{
    ergo_residual_coeffs, pack_ergo_mxfp4_down, pack_ergo_mxfp4_up, transpose_bf16,
    ErgoDensePacked, ErgoExpertGeom,
};
use crate::ergo::stage_cache::{
    self, has_nvme_headroom, StageCacheMode, StageKey, StageReader, StageWriter,
};
use crate::ergo::tfq5::{
    tfq5_layer_path, Tfp5TensorMeta, Tfq5LayerHost, Tfq5LayerReader, Tfq5Tables, TFQ5_BLOCK,
    TFQ5_TILES_PER_BLK,
};
use crate::ergo::tp::shard::{EpMirrorPlan, ErgoDsparkRank, ErgoRank};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::path::Path;
use std::sync::Arc;

/// Device-resident dense matrix (`bf12` lossless default, `bf16`, `mxfp8`, or `4/6-MSE nvfp4`).
pub enum ErgoDenseDev {
    Bf12 {
        buf: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        e_base: u32,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
    Bf16 {
        buf: CudaSlice<u16>,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
    Mxfp8 {
        buf: CudaSlice<u8>,
        ntiles: usize,
        n: usize,
        k: usize,
    },
    Nvfp4 {
        buf: CudaSlice<u8>,
        gs_row: CudaSlice<f32>,
        ntiles: usize,
        n: usize,
        k: usize,
    },
}

impl ErgoDenseDev {
    pub fn upload(dev: &Arc<CudaDevice>, packed: &ErgoDensePacked, n_valid: usize) -> Result<Self> {
        match packed {
            ErgoDensePacked::Bf12(p) => Ok(Self::Bf12 {
                buf: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                e_base: p.e_base,
                ntiles: p.ntiles,
                k: p.k,
                n_valid,
            }),
            ErgoDensePacked::Bf16 { buf, ntiles, k } => Ok(Self::Bf16 {
                buf: dev.htod_sync_copy(buf)?,
                ntiles: *ntiles,
                k: *k,
                n_valid,
            }),
            ErgoDensePacked::Mxfp8 { buf, ntiles, n, k } => Ok(Self::Mxfp8 {
                buf: dev.htod_sync_copy(buf)?,
                ntiles: *ntiles,
                n: *n,
                k: *k,
            }),
            ErgoDensePacked::Nvfp4 { buf, gs_row, ntiles, n, k } => Ok(Self::Nvfp4 {
                buf: dev.htod_sync_copy(buf)?,
                gs_row: dev.htod_sync_copy(gs_row)?,
                ntiles: *ntiles,
                n: *n,
                k: *k,
            }),
        }
    }

    pub fn pack_and_upload_staged(
        dev: &Arc<CudaDevice>,
        bf16_rowmajor: &[u16],
        n: usize,
        k: usize,
        dtype: ErgoDenseDtype,
        stage_name: &str,
        sw: &mut Option<StageWriter>,
    ) -> Result<(Self, u64)> {
        let packed = ErgoDensePacked::pack(bf16_rowmajor, n, k, dtype);
        let bytes = packed.byte_len() as u64;
        if let Some(ref mut w) = sw {
            let blob = packed.to_stage_bytes();
            w.write_blob(stage_name, &blob)?;
        }
        let d = Self::upload(dev, &packed, n)?;
        Ok((d, bytes))
    }

    pub fn upload_from_stage(
        dev: &Arc<CudaDevice>,
        sr: &mut StageReader,
        stage_name: &str,
        n_valid: usize,
    ) -> Result<(Self, u64)> {
        let blob = sr.next_blob(stage_name)?;
        let packed = ErgoDensePacked::from_stage_bytes(&blob)?;
        let bytes = packed.byte_len() as u64;
        let d = Self::upload(dev, &packed, n_valid)?;
        Ok((d, bytes))
    }

    pub fn n_out(&self) -> usize {
        match self {
            Self::Bf12 { n_valid, .. } | Self::Bf16 { n_valid, .. } => *n_valid,
            Self::Mxfp8 { n, .. } | Self::Nvfp4 { n, .. } => *n,
        }
    }

    pub fn k_in(&self) -> usize {
        match self {
            Self::Bf12 { k, .. }
            | Self::Bf16 { k, .. }
            | Self::Mxfp8 { k, .. }
            | Self::Nvfp4 { k, .. } => *k,
        }
    }
}

/// Device-resident `PWV5` shared codebook tables (`4 KiB` FP16 + `2 KiB` E4M3FN).
pub struct ErgoTfq5TablesDev {
    pub lut_fp16: CudaSlice<u16>,
    pub lut_e4m3: CudaSlice<u8>,
}

/// Device-resident Buddy-Mirrored EP routing tables (`256 B` each, L2-resident).
pub struct ErgoEpMirrorDev {
    pub slot_of_e: CudaSlice<u8>,   // [>=256] local slot index or 0xFF
    pub owner_of_e: CudaSlice<u8>,  // [>=256] primary owner rank
    pub mirror_of_e: CudaSlice<u8>, // [>=256] buddy mirror rank or 0xFF
    pub n_total_local: usize,
}

impl ErgoEpMirrorDev {
    pub fn upload(dev: &Arc<CudaDevice>, plan: &EpMirrorPlan) -> Result<Self> {
        let pad = |src: &[u8], fill: u8| -> Vec<u8> {
            let mut v = vec![fill; src.len().max(256)];
            v[..src.len()].copy_from_slice(src);
            v
        };
        Ok(Self {
            slot_of_e: dev.htod_sync_copy(&pad(&plan.slot_of_global_e, 0xFF))?,
            owner_of_e: dev.htod_sync_copy(&pad(&plan.owner_of_e, 0xFF))?,
            mirror_of_e: dev.htod_sync_copy(&pad(&plan.mirror_of_e, 0xFF))?,
            n_total_local: plan.n_total_local(),
        })
    }
}

/// Device-resident routed MoE expert weights (native Blackwell MXFP4 OR TensorFold `TFQ5`).
pub enum ErgoMoeWeightsDev {
    Mxfp4 {
        up_mx1: CudaSlice<u8>,
        down_mx1: CudaSlice<u8>,
        geom: ErgoExpertGeom,
    },
    Tfq5 {
        up_w: CudaSlice<u32>,
        down_w: CudaSlice<u32>,
        up_scales: CudaSlice<u16>,
        down_scales: CudaSlice<u16>,
        up_su: CudaSlice<u16>,
        up_sv: CudaSlice<u16>,
        down_su: CudaSlice<u16>,
        down_sv: CudaSlice<u16>,
        up_w_stride: u64,
        dn_w_stride: u64,
        up_rate_x2: u32,
        down_rate_x2: u32,
        moe_ns: usize,
    },
}

pub enum ErgoFfnDev {
    Dense {
        up: ErgoDenseDev,
        down: ErgoDenseDev,
    },
    Moe {
        gate_t: CudaSlice<u16>,       // [E, H] BF16 (transposed on load)
        router_bias: CudaSlice<f32>,  // [E] F32
        experts: ErgoMoeWeightsDev,
        expert_norm: CudaSlice<f32>,  // [n_total_local * H] F32
        shared_up: ErgoDenseDev,      // [shared_cn, H]
        shared_down: ErgoDenseDev,    // [H, shared_cn]
        shared_norm: CudaSlice<f32>,  // [H] F32
    },
}

pub struct ErgoLayerDev {
    pub layer_idx: usize,
    pub is_global: bool,
    pub attention_norm: CudaSlice<f32>,
    pub post_attention_norm: CudaSlice<f32>,
    pub post_attn_b: CudaSlice<f32>,
    pub post_attn_r: CudaSlice<f32>,
    pub ffn_norm: CudaSlice<f32>,
    pub post_ffn_norm: CudaSlice<f32>,
    pub post_ffn_b: CudaSlice<f32>,
    pub post_ffn_r: CudaSlice<f32>,
    pub wqkv: ErgoDenseDev,
    pub wo: ErgoDenseDev,
    pub q_norm: CudaSlice<f32>,
    pub k_norm: CudaSlice<f32>,
    pub ffn: ErgoFfnDev,
}

pub struct ErgoModelDev {
    pub cfg: ErgoConfig,
    pub rank: ErgoRank,
    pub pack_kind: ErgoPackKind,
    pub tfq5_tables: Option<ErgoTfq5TablesDev>,
    pub ep_mirror: Option<ErgoEpMirrorDev>,
    pub tok_embeddings: CudaSlice<f32>, // [vn, H] F32 vocab-sharded
    pub norm: CudaSlice<f32>,           // [H] F32
    pub output: ErgoDenseDev,           // [vn, H] vocab-parallel target head (lossless bf12 default)
    pub draft_output: Option<ErgoDenseDev>, // optional [vn, H] 4/6-MSE NVFP4 draft head (-252 MB/round!)
    pub inv_freq: CudaSlice<f32>,       // [head_dim / 2] F32
    pub q_to_kvh: CudaSlice<i32>,       // [q_nh] i32
    pub layers: Vec<ErgoLayerDev>,
    pub total_weight_bytes: u64,
}

impl ErgoModelDev {
    #[inline]
    pub fn moe_n_total_local(&self) -> usize {
        self.ep_mirror
            .as_ref()
            .map(|m| m.n_total_local)
            .unwrap_or(self.rank.n_local_experts)
    }
}

/// Slice rows `[q_h0..+q_nh, kv_h0..+kv_nh, kv_h0..+kv_nh]` out of full `wqkv` `[qkv_full, H]`.
fn slice_wqkv_bf16(full: &[u16], cfg: &ErgoConfig, rk: &ErgoRank) -> Vec<u16> {
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let q_total = cfg.q_dim();
    let kv_total = cfg.kv_dim();
    let mut out = Vec::with_capacity(rk.qkv_dim() * h);
    let q0 = rk.q_h0 * hd;
    let qn = rk.q_dim();
    out.extend_from_slice(&full[q0 * h..(q0 + qn) * h]);
    let k0 = q_total + rk.kv_h0 * hd;
    let kn = rk.kv_dim();
    out.extend_from_slice(&full[k0 * h..(k0 + kn) * h]);
    let v0 = q_total + kv_total + rk.kv_h0 * hd;
    out.extend_from_slice(&full[v0 * h..(v0 + kn) * h]);
    out
}

/// Slice columns `[c0..c0+cn)` of a row-major `[rows, cols]` BF16 matrix.
fn slice_cols_bf16(src: &[u16], rows: usize, cols: usize, c0: usize, cn: usize) -> Vec<u16> {
    if c0 == 0 && cn == cols {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(rows * cn);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        out.extend_from_slice(&row[c0..c0 + cn]);
    }
    out
}

fn upload_f32_staged(
    dev: &Arc<CudaDevice>,
    vals: &[f32],
    name: &str,
    sw: &mut Option<StageWriter>,
) -> Result<CudaSlice<f32>> {
    if let Some(ref mut w) = sw {
        w.write_f32_slice(name, vals)?;
    }
    Ok(dev.htod_sync_copy(vals)?)
}

fn upload_u16_staged(
    dev: &Arc<CudaDevice>,
    vals: &[u16],
    name: &str,
    sw: &mut Option<StageWriter>,
) -> Result<CudaSlice<u16>> {
    if let Some(ref mut w) = sw {
        w.write_u16_slice(name, vals)?;
    }
    Ok(dev.htod_sync_copy(vals)?)
}

fn estimate_rank_stage_bytes(
    cfg: &ErgoConfig,
    rank: &ErgoRank,
    pack_kind: ErgoPackKind,
    n_total_local: usize,
) -> u64 {
    let h = cfg.hidden_size as u64;
    let tok_bytes = (rank.vn as u64) * h * 4;
    let moe_bytes = if pack_kind == ErgoPackKind::Tfq5 {
        // TFQ5 `.tffp5` files are already pre-packed; stage_cache stores dense/non-MoE tensors ONLY
        // so Rank-0 NVMe never duplicates the 426 GiB TFQ5 weights!
        0u64
    } else {
        let geom = rank.expert_geom(cfg);
        let moe_layers = cfg.num_hidden_layers.saturating_sub(cfg.num_dense_blocks) as u64;
        moe_layers * (n_total_local as u64) * ((geom.up_bytes() + geom.down_bytes()) as u64)
    };
    let dense_est = (cfg.num_hidden_layers as u64)
        * h
        * (rank.qkv_dim() as u64 + rank.q_dim() as u64 + rank.shared_cn as u64 * 2)
        * 2;
    let out_est = (rank.vn as u64) * h * 2;
    tok_bytes + moe_bytes + dense_est + out_est + (512 << 20)
}

fn upload_tfq5_layer_host(
    dev: &Arc<CudaDevice>,
    host: &Tfq5LayerHost,
) -> Result<(ErgoMoeWeightsDev, u64)> {
    let bytes = (host.up_w.len() * 4
        + host.down_w.len() * 4
        + host.up_scales.len() * 2
        + host.down_scales.len() * 2
        + host.up_su.len() * 2
        + host.up_sv.len() * 2
        + host.down_su.len() * 2
        + host.down_sv.len() * 2) as u64;
    let dev_w = ErgoMoeWeightsDev::Tfq5 {
        up_w: dev.htod_sync_copy(&host.up_w)?,
        down_w: dev.htod_sync_copy(&host.down_w)?,
        up_scales: dev.htod_sync_copy(&host.up_scales)?,
        down_scales: dev.htod_sync_copy(&host.down_scales)?,
        up_su: dev.htod_sync_copy(&host.up_su)?,
        up_sv: dev.htod_sync_copy(&host.up_sv)?,
        down_su: dev.htod_sync_copy(&host.down_su)?,
        down_sv: dev.htod_sync_copy(&host.down_sv)?,
        up_w_stride: host.up_words_per_e as u64,
        dn_w_stride: host.down_words_per_e as u64,
        up_rate_x2: host.up_rate_x2,
        down_rate_x2: host.down_rate_x2,
        moe_ns: host.moe_ns,
    };
    Ok((dev_w, bytes))
}

/// Load one `TFQ5` MoE layer from EITHER a direct `moe_L{l:02}.tffp5` file OR a shipped peer
/// `seg/L{l:02}.safetensors` segment via `ErgoIndex` (`ShardReader`). Evicts page cache immediately!
pub(crate) fn load_tfq5_layer_host(
    dir: &Path,
    idx_ref: Option<&ErgoIndex>,
    lazy_idx: &mut Option<ErgoIndex>,
    cfg: &ErgoConfig,
    rank: &ErgoRank,
    ep_plan: Option<&EpMirrorPlan>,
    l: usize,
    verify_hash: bool,
) -> Result<Tfq5LayerHost> {
    let direct = tfq5_layer_path(dir, l);
    if direct.is_file() {
        let reader = Tfq5LayerReader::open(&direct)?;
        reader.verify_matches_cfg(cfg)?;
        return match rank.layout {
            ErgoMoeLayout::Ep => {
                let gids: Vec<usize> = match ep_plan {
                    Some(ep) => ep.local_gids.clone(),
                    None => (rank.e_first..rank.e_first + rank.n_local_experts).collect(),
                };
                reader.load_experts_ep(&gids, verify_hash)
            }
            ErgoMoeLayout::InnerTp => reader.load_inner_tp(rank.moe_i0, rank.moe_ns),
        };
    }

    // Shipped peer shard path (`seg/L{l:02}.safetensors` emitted by `ergo::tp::ship::plan_with_mirror`)
    let idx = match idx_ref {
        Some(r) => r,
        None => {
            if lazy_idx.is_none() {
                *lazy_idx = Some(ErgoIndex::open(dir)?);
            }
            lazy_idx.as_ref().unwrap()
        }
    };
    let pfx = format!("layers.{l}.feed_forward");
    let h = cfg.hidden_size;

    let host = match rank.layout {
        ErgoMoeLayout::Ep => {
            let full_i = cfg.moe_intermediate_size;
            let n_sc_mat = (full_i / TFQ5_BLOCK) * (h / TFQ5_BLOCK);
            let n_sc_exp = 2 * n_sc_mat;
            let su_sv_exp = 2 * (h + full_i);

            let mut sc_raw = idx.read_u16_exact(&format!("{pfx}.tfq5_scales"))?;
            let mut ss_raw = idx.read_u16_exact(&format!("{pfx}.tfq5_su_sv"))?;
            let mut w_raw = idx.read_u32_exact(&format!("{pfx}.tfq5_weights"))?;
            let n_owned = rank.n_local_experts;
            let mir_n = ep_plan.map(|ep| ep.mir_n).unwrap_or(0);
            let mir2_n = ep_plan.map(|ep| ep.mir2_n).unwrap_or(0);
            if mir_n > 0 {
                sc_raw.extend_from_slice(&idx.read_u16_exact(&format!("{pfx}.tfq5_scales_mir"))?);
                ss_raw.extend_from_slice(&idx.read_u16_exact(&format!("{pfx}.tfq5_su_sv_mir"))?);
                w_raw.extend_from_slice(&idx.read_u32_exact(&format!("{pfx}.tfq5_weights_mir"))?);
            }
            if mir2_n > 0 {
                sc_raw.extend_from_slice(&idx.read_u16_exact(&format!("{pfx}.tfq5_scales_mir2"))?);
                ss_raw.extend_from_slice(&idx.read_u16_exact(&format!("{pfx}.tfq5_su_sv_mir2"))?);
                w_raw.extend_from_slice(&idx.read_u32_exact(&format!("{pfx}.tfq5_weights_mir2"))?);
            }
            let n_loc = n_owned + mir_n + mir2_n;
            ensure!(sc_raw.len() == n_loc * n_sc_exp, "shipped tfq5_scales len mismatch L{l}");
            ensure!(ss_raw.len() == n_loc * su_sv_exp, "shipped tfq5_su_sv len mismatch L{l}");
            let meta01_key = format!("{pfx}.tfq5_meta01");
            let (up_rate_x2, down_rate_x2, up_w_mat, dn_w_mat) = if idx.contains(&meta01_key) {
                let mbytes = idx.read_raw(&meta01_key)?;
                ensure!(mbytes.len() == 256, "shipped tfq5_meta01 len mismatch L{l}");
                let m0 = Tfp5TensorMeta::from_bytes(&mbytes[0..128])?;
                let m1 = Tfp5TensorMeta::from_bytes(&mbytes[128..256])?;
                let ur = m0.rate_x2;
                let dr = m1.rate_x2;
                let uw = n_sc_mat * TFQ5_TILES_PER_BLK * 4 * (ur as usize);
                let dw = n_sc_mat * TFQ5_TILES_PER_BLK * 4 * (dr as usize);
                ensure!(w_raw.len() == n_loc * (uw + dw), "shipped asym tfq5_weights len mismatch L{l}");
                (ur, dr, uw, dw)
            } else {
                ensure!(w_raw.len() % (n_loc * 2) == 0, "shipped tfq5_weights len mismatch L{l}");
                let w_mat = w_raw.len() / (n_loc * 2);
                let blk_words = w_mat / n_sc_mat;
                ensure!(blk_words % (TFQ5_TILES_PER_BLK * 4) == 0, "bad shipped tfq5 blk_words={blk_words}");
                let r = (blk_words / (TFQ5_TILES_PER_BLK * 4)) as u32;
                (r, r, w_mat, w_mat)
            };

            let mut up_w = Vec::with_capacity(n_loc * up_w_mat);
            let mut down_w = Vec::with_capacity(n_loc * dn_w_mat);
            let mut up_scales = Vec::with_capacity(n_loc * n_sc_mat);
            let mut down_scales = Vec::with_capacity(n_loc * n_sc_mat);
            let mut up_su = Vec::with_capacity(n_loc * h);
            let mut up_sv = Vec::with_capacity(n_loc * full_i);
            let mut down_su = Vec::with_capacity(n_loc * full_i);
            let mut down_sv = Vec::with_capacity(n_loc * h);

            let w_exp = up_w_mat + dn_w_mat;
            for i in 0..n_loc {
                let sb = i * n_sc_exp;
                up_scales.extend_from_slice(&sc_raw[sb..sb + n_sc_mat]);
                down_scales.extend_from_slice(&sc_raw[sb + n_sc_mat..sb + n_sc_exp]);
                let vb = i * su_sv_exp;
                up_su.extend_from_slice(&ss_raw[vb..vb + h]);
                up_sv.extend_from_slice(&ss_raw[vb + h..vb + h + full_i]);
                down_su.extend_from_slice(&ss_raw[vb + h + full_i..vb + h + 2 * full_i]);
                down_sv.extend_from_slice(&ss_raw[vb + h + 2 * full_i..vb + su_sv_exp]);
                let wb = i * w_exp;
                up_w.extend_from_slice(&w_raw[wb..wb + up_w_mat]);
                down_w.extend_from_slice(&w_raw[wb + up_w_mat..wb + w_exp]);
            }
            Tfq5LayerHost {
                n_local_experts: n_loc,
                moe_ns: full_i,
                hidden: h,
                up_rate_x2,
                down_rate_x2,
                up_w,
                down_w,
                up_scales,
                down_scales,
                up_su,
                up_sv,
                down_su,
                down_sv,
                up_words_per_e: up_w_mat,
                down_words_per_e: dn_w_mat,
            }
        }
        ErgoMoeLayout::InnerTp => {
            let n_exp = cfg.num_experts;
            let nbr_sub = rank.moe_ns / TFQ5_BLOCK;
            let nbc_up = h / TFQ5_BLOCK;
            let n_sc_sub = nbr_sub * nbc_up;

            let up_scales = idx.read_u16_exact(&format!("{pfx}.tfq5_up_scales"))?;
            let mut down_scales = Vec::with_capacity(n_exp * n_sc_sub);
            for e in 0..n_exp {
                down_scales.extend_from_slice(&idx.read_u16_exact(&format!("{pfx}.tfq5_dn_scales_e{e:03}"))?);
            }
            let up_su = idx.read_u16_exact(&format!("{pfx}.tfq5_up_su"))?;
            let up_sv = idx.read_u16_exact(&format!("{pfx}.tfq5_up_sv"))?;
            let down_su = idx.read_u16_exact(&format!("{pfx}.tfq5_dn_su"))?;
            let down_sv = idx.read_u16_exact(&format!("{pfx}.tfq5_dn_sv"))?;

            let w0 = idx.read_u32_exact(&format!("{pfx}.tfq5_up_w_e000"))?;
            let d0 = idx.read_u32_exact(&format!("{pfx}.tfq5_dn_w_e000"))?;
            let up_words_per_e = w0.len();
            let down_words_per_e = d0.len();
            let up_blk_words = up_words_per_e / n_sc_sub;
            let dn_blk_words = down_words_per_e / n_sc_sub;
            ensure!(
                up_blk_words % (TFQ5_TILES_PER_BLK * 4) == 0 && dn_blk_words % (TFQ5_TILES_PER_BLK * 4) == 0,
                "bad shipped inner tfq5 blk_words=({up_blk_words}, {dn_blk_words})"
            );
            let up_rate_x2 = (up_blk_words / (TFQ5_TILES_PER_BLK * 4)) as u32;
            let down_rate_x2 = (dn_blk_words / (TFQ5_TILES_PER_BLK * 4)) as u32;

            let mut up_w = Vec::with_capacity(n_exp * up_words_per_e);
            let mut down_w = Vec::with_capacity(n_exp * down_words_per_e);
            up_w.extend_from_slice(&w0);
            down_w.extend_from_slice(&d0);
            for e in 1..n_exp {
                up_w.extend_from_slice(&idx.read_u32_exact(&format!("{pfx}.tfq5_up_w_e{e:03}"))?);
                down_w.extend_from_slice(&idx.read_u32_exact(&format!("{pfx}.tfq5_dn_w_e{e:03}"))?);
            }
            Tfq5LayerHost {
                n_local_experts: n_exp,
                moe_ns: rank.moe_ns,
                hidden: h,
                up_rate_x2,
                down_rate_x2,
                up_w,
                down_w,
                up_scales,
                down_scales,
                up_su,
                up_sv,
                down_su,
                down_sv,
                up_words_per_e,
                down_words_per_e,
            }
        }
    };
    idx.evict_all();
    Ok(host)
}

impl ErgoModelDev {
    /// Resolve optional dedicated `draft_output` (`output.weight`) format for `Ergo-dspark`
    /// deterministically across all TP ranks:
    ///   - `Auto`: selects `Mxfp8` (`~277 MB/rank` @ TP=8, `UE8M0` per-32 exponent = zero outlier crush,
    ///     `~1.1 ms/round` vs `2.4 ms` `BF12`) whenever a drafter is configured and estimated rank weights
    ///     leave ample GB10 UMA headroom (`<= 92 GiB/rank`), else borrows `target.output` (`0` extra VRAM).
    ///   - Explicit `Bf12` / `Mxfp8` / `Nvfp4`: allocates `Some(...)` iff distinct from `target.output`'s dtype.
    fn resolved_draft_head_dtype(
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        opts: &ErgoOptions,
        pack_kind: ErgoPackKind,
        n_total_local: usize,
    ) -> Option<ErgoDenseDtype> {
        let target_dt = opts.resolved_head_dtype();
        let chosen = match opts.draft_head_dtype {
            ErgoDraftHeadDtype::Auto => {
                if opts.draft_path.is_none() {
                    return None;
                }
                let est = estimate_rank_stage_bytes(cfg, rank, pack_kind, n_total_local);
                if est <= (92u64 << 30) {
                    ErgoDenseDtype::Mxfp8
                } else {
                    ErgoDenseDtype::Bf12
                }
            }
            ErgoDraftHeadDtype::Bf12 => ErgoDenseDtype::Bf12,
            ErgoDraftHeadDtype::Mxfp8 => ErgoDenseDtype::Mxfp8,
            ErgoDraftHeadDtype::Nvfp4 => ErgoDenseDtype::Nvfp4,
        };
        if chosen == target_dt {
            None
        } else {
            Some(chosen)
        }
    }

    fn stage_key(
        dir: &Path,
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        opts: &ErgoOptions,
        pack_kind: ErgoPackKind,
        ep_mirror_eff: usize,
        draft_head_dt: Option<ErgoDenseDtype>,
    ) -> StageKey {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let dh = match draft_head_dt {
            Some(dt) => format!("+d{}", dt.as_str()),
            None => String::new(),
        };
        let moe_layout_tag = if ep_mirror_eff > 0 && EpMirrorPlan::chord2(rank.world, ep_mirror_eff) > 0 {
            "ep-ch".to_string()
        } else {
            rank.layout.as_str().to_string()
        };
        StageKey {
            model_dir: canon.to_string_lossy().into_owned(),
            dense_dtype: opts.dense_dtype.as_str().to_string(),
            head_dtype: format!("{}{dh}", opts.resolved_head_dtype().as_str()),
            moe_layout: moe_layout_tag,
            rank: rank.rank,
            world: rank.world,
            num_layers: cfg.num_hidden_layers,
            kernel_build_id: env!("KERNEL_BUILD_ID").to_string(),
            pack_kind: pack_kind.as_str().to_string(),
            ep_mirror: ep_mirror_eff,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_from_stage(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        mut sr: StageReader,
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        pack_kind: ErgoPackKind,
        tfq5_tables: Option<ErgoTfq5TablesDev>,
        ep_plan: Option<&EpMirrorPlan>,
        ep_mirror: Option<ErgoEpMirrorDev>,
        want_draft_head: bool,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let tok_emb_host = sr.next_f32_vec("tok_embeddings")?;
        let tok_embeddings = dev.htod_sync_copy(&tok_emb_host)?;
        let norm_host = sr.next_f32_vec("norm")?;
        let norm = dev.htod_sync_copy(&norm_host)?;
        let (output, out_bytes) = ErgoDenseDev::upload_from_stage(dev, &mut sr, "output", rank.vn)?;
        let (draft_output, dout_bytes) = if want_draft_head {
            let (d, b) = ErgoDenseDev::upload_from_stage(dev, &mut sr, "draft_output", rank.vn)?;
            (Some(d), b)
        } else {
            (None, 0u64)
        };

        let half = cfg.head_dim / 2;
        let inv_freq_host: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_theta as f64).powf(-(2.0 * (i as f64)) / (cfg.head_dim as f64)) as f32)
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_freq_host)?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_kvh(cfg))?;

        let prog = layer_load_progress(cfg.num_hidden_layers, rank.rank);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut total_weight_bytes = (tok_emb_host.len() * 4 + norm_host.len() * 4) as u64 + out_bytes + dout_bytes;
        let mut lazy_idx: Option<ErgoIndex> = None;

        for l in 0..cfg.num_hidden_layers {
            let p = format!("L{l}");
            let attention_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.an"))?)?;
            let post_attention_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.pan"))?)?;
            let post_attn_b = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.pab"))?)?;
            let post_attn_r = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.par"))?)?;
            let ffn_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.fn"))?)?;
            let post_ffn_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.pfn"))?)?;
            let post_ffn_b = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.pfb"))?)?;
            let post_ffn_r = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.pfr"))?)?;
            let q_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.qn"))?)?;
            let k_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.kn"))?)?;

            let (wqkv, b1) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.wqkv"), rank.qkv_dim())?;
            let (wo, b2) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.wo"), h)?;
            total_weight_bytes += b1 + b2;

            let ffn = if cfg.is_dense_layer(l) {
                let (up, bu) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.up"), rank.dense_cn)?;
                let (down, bd) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.down"), h)?;
                total_weight_bytes += bu + bd;
                ErgoFfnDev::Dense { up, down }
            } else {
                let gate_t = dev.htod_sync_copy(&sr.next_u16_vec(&format!("{p}.gate_t"))?)?;
                let router_bias = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.rbias"))?)?;
                let experts = match pack_kind {
                    ErgoPackKind::Mxfp4Native => {
                        let geom = rank.expert_geom(cfg);
                        let up_b = sr.next_blob(&format!("{p}.up_mx1"))?;
                        let dn_b = sr.next_blob(&format!("{p}.dn_mx1"))?;
                        total_weight_bytes += (up_b.len() + dn_b.len()) as u64;
                        let up_mx1 = dev.htod_sync_copy(&up_b)?;
                        let down_mx1 = dev.htod_sync_copy(&dn_b)?;
                        ErgoMoeWeightsDev::Mxfp4 { up_mx1, down_mx1, geom }
                    }
                    ErgoPackKind::Tfq5 => {
                        let host = load_tfq5_layer_host(dir, None, &mut lazy_idx, cfg, rank, ep_plan, l, false)?;
                        let (w, tb) = upload_tfq5_layer_host(dev, &host)?;
                        total_weight_bytes += tb;
                        w
                    }
                };
                let expert_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.enorm"))?)?;
                let (shared_up, bsu) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.sup"), rank.shared_cn)?;
                let (shared_down, bsd) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{p}.sdown"), h)?;
                let shared_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{p}.snorm"))?)?;
                total_weight_bytes += bsu + bsd;
                ErgoFfnDev::Moe {
                    gate_t,
                    router_bias,
                    experts,
                    expert_norm,
                    shared_up,
                    shared_down,
                    shared_norm,
                }
            };

            layers.push(ErgoLayerDev {
                layer_idx: l,
                is_global: cfg.is_global_layer(l),
                attention_norm,
                post_attention_norm,
                post_attn_b,
                post_attn_r,
                ffn_norm,
                post_ffn_norm,
                post_ffn_b,
                post_ffn_r,
                wqkv,
                wo,
                q_norm,
                k_norm,
                ffn,
            });
            if let Some(ref bar) = prog {
                bar.add(1);
            }
        }
        if let Some(bar) = prog {
            bar.finish();
        }
        if let Some(ref idx) = lazy_idx {
            idx.evict_all();
        }
        sr.finish()?;
        Ok(Self {
            cfg: cfg.clone(),
            rank: rank.clone(),
            pack_kind,
            tfq5_tables,
            ep_mirror,
            tok_embeddings,
            norm,
            output,
            draft_output,
            inv_freq,
            q_to_kvh,
            layers,
            total_weight_bytes,
        })
    }

    /// Load Ergo weights onto GPU for `rank` using NVMe `stage_cache` (warm hit) or `ErgoIndex`
    /// (`ShardReader` with `PREFETCH_WINDOW_UMA`, streaming into `StageWriter` on cold miss).
    /// Supports both native OCP MXFP4 (`Amazon-FMR/Ergo`) AND TensorFold `TFQ5`
    /// (`TensorFold/Ergo-TFQ-Balanced`), direct checkpoints & shipped peer shards, and Buddy-Mirrored `EP`!
    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        opts: &ErgoOptions,
    ) -> Result<Self> {
        let pack_kind = detect_ergo_pack_kind(dir, cfg)?;
        let ep_plan = if rank.layout == ErgoMoeLayout::Ep && opts.ep_mirror > 0 && rank.world > 1 {
            let idx_probe = ErgoIndex::open(dir)?;
            Some(EpMirrorPlan::build_from_index(&idx_probe, cfg, rank.world, rank.rank, opts.ep_mirror)?)
        } else {
            None
        };
        let ep_mirror_eff = ep_plan.as_ref().map(|p| p.mir_n + p.mir2_n).unwrap_or(0);
        let n_total_local = ep_plan.as_ref().map(|p| p.n_total_local()).unwrap_or(rank.n_local_experts);

        let load_tables = || -> Result<Option<ErgoTfq5TablesDev>> {
            if pack_kind == ErgoPackKind::Tfq5 {
                let t = Tfq5Tables::load(dir)?;
                Ok(Some(ErgoTfq5TablesDev {
                    lut_fp16: dev.htod_sync_copy(&t.lut_fp16)?,
                    lut_e4m3: dev.htod_sync_copy(&t.lut_e4m3)?,
                }))
            } else {
                Ok(None)
            }
        };
        let load_ep_dev = || -> Result<Option<ErgoEpMirrorDev>> {
            match ep_plan.as_ref() {
                Some(p) if p.mir_n > 0 => Ok(Some(ErgoEpMirrorDev::upload(dev, p)?)),
                _ => Ok(None),
            }
        };

        let draft_head_dt = Self::resolved_draft_head_dtype(cfg, rank, opts, pack_kind, n_total_local);
        let want_draft_head = draft_head_dt.is_some();
        let stg_mode = stage_cache::mode();
        let stg_key = Self::stage_key(dir, cfg, rank, opts, pack_kind, ep_mirror_eff, draft_head_dt);
        let stg_path = stg_key.default_path();

        if stg_mode != StageCacheMode::Off && stg_path.is_file() {
            if let Ok(sr) = StageReader::open(&stg_path, &stg_key) {
                let t0 = std::time::Instant::now();
                let tables = load_tables()?;
                let ep_dev = load_ep_dev()?;
                match Self::load_from_stage(
                    dev,
                    dir,
                    sr,
                    cfg,
                    rank,
                    pack_kind,
                    tables,
                    ep_plan.as_ref(),
                    ep_dev,
                    want_draft_head,
                ) {
                    Ok(m) => {
                        if rank.rank == 0 {
                            crate::boot_report::notice(&format!(
                                "ergo stage_cache HIT ({}, {}) — loaded {:.2} GiB in {:.2}s",
                                pack_kind.as_str(),
                                stg_path.display(),
                                m.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                t0.elapsed().as_secs_f64()
                            ));
                        }
                        return Ok(m);
                    }
                    Err(e) => {
                        if rank.rank == 0 {
                            crate::boot_report::notice(&format!(
                                "ergo stage_cache invalidated ({e:#}) — repacking from checkpoint"
                            ));
                        }
                    }
                }
            }
        }

        let tfq5_tables = load_tables()?;
        let ep_mirror = load_ep_dev()?;

        let mut sw = if stg_mode != StageCacheMode::Off {
            let need = estimate_rank_stage_bytes(cfg, rank, pack_kind, n_total_local);
            if has_nvme_headroom(&stg_path, need) {
                StageWriter::create(&stg_path, &stg_key).ok()
            } else {
                None
            }
        } else {
            None
        };

        let idx = ErgoIndex::open(dir)?;
        let h = cfg.hidden_size;
        let dense_dt = opts.dense_dtype;
        let head_dt = opts.resolved_head_dtype();

        // Vocab-parallel token embeddings ([vn, H] F32: saves 7 GiB/box @ TP=8 & 6.67 GiB/box @ TP=6!)
        let tok_entry = idx.get("tok_embeddings.weight")?;
        let tok_emb_host = if tok_entry.shape[0] == rank.vn {
            idx.read_f32("tok_embeddings.weight")?
        } else {
            idx.read_f32_rows("tok_embeddings.weight", rank.v0, rank.vn)?
        };
        let tok_embeddings = upload_f32_staged(dev, &tok_emb_host, "tok_embeddings", &mut sw)?;
        let norm_host = idx.read_f32("norm.weight")?;
        let norm = upload_f32_staged(dev, &norm_host, "norm", &mut sw)?;

        // Vocab-parallel output head (protected by head_dt = bf12 when dense=nvfp4 + head=auto!)
        let out_entry = idx.get("output.weight")?;
        let out_bf16 = if out_entry.shape[0] == rank.vn {
            idx.read_bf16("output.weight")?
        } else {
            idx.read_bf16_rows("output.weight", rank.v0, rank.vn)?
        };
        let (output, out_bytes) =
            ErgoDenseDev::pack_and_upload_staged(dev, &out_bf16, rank.vn, h, head_dt, "output", &mut sw)?;
        let (draft_output, dout_bytes) = if let Some(dh_dt) = draft_head_dt {
            let (d, b) = ErgoDenseDev::pack_and_upload_staged(
                dev, &out_bf16, rank.vn, h, dh_dt, "draft_output", &mut sw,
            )?;
            (Some(d), b)
        } else {
            (None, 0u64)
        };

        let half = cfg.head_dim / 2;
        let inv_freq_host: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_theta as f64).powf(-(2.0 * (i as f64)) / (cfg.head_dim as f64)) as f32)
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_freq_host)?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_kvh(cfg))?;

        let prog = layer_load_progress(cfg.num_hidden_layers, rank.rank);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut total_weight_bytes = (tok_emb_host.len() * 4 + norm_host.len() * 4) as u64 + out_bytes + dout_bytes;

        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let sp = format!("L{l}");
            let attention_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.attention_norm.weight"))?, &format!("{sp}.an"), &mut sw)?;
            let post_attention_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.post_attention_norm.weight"))?, &format!("{sp}.pan"), &mut sw)?;
            let (pab, par) = ergo_residual_coeffs(&idx.read_f32(&format!("{p}.post_attention_residual.scale"))?);
            let post_attn_b = upload_f32_staged(dev, &pab, &format!("{sp}.pab"), &mut sw)?;
            let post_attn_r = upload_f32_staged(dev, &par, &format!("{sp}.par"), &mut sw)?;
            let ffn_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.ffn_norm.weight"))?, &format!("{sp}.fn"), &mut sw)?;
            let post_ffn_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.post_ffn_norm.weight"))?, &format!("{sp}.pfn"), &mut sw)?;
            let (pfb, pfr) = ergo_residual_coeffs(&idx.read_f32(&format!("{p}.post_ffn_residual.scale"))?);
            let post_ffn_b = upload_f32_staged(dev, &pfb, &format!("{sp}.pfb"), &mut sw)?;
            let post_ffn_r = upload_f32_staged(dev, &pfr, &format!("{sp}.pfr"), &mut sw)?;
            let q_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.attention.q_norm.weight"))?, &format!("{sp}.qn"), &mut sw)?;
            let k_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.attention.k_norm.weight"))?, &format!("{sp}.kn"), &mut sw)?;

            let wqkv_full = idx.read_bf16(&format!("{p}.attention.wqkv.weight"))?;
            let wqkv_local = if wqkv_full.len() == rank.qkv_dim() * h {
                wqkv_full
            } else {
                slice_wqkv_bf16(&wqkv_full, cfg, rank)
            };
            let (wqkv, b1) = ErgoDenseDev::pack_and_upload_staged(dev, &wqkv_local, rank.qkv_dim(), h, dense_dt, &format!("{sp}.wqkv"), &mut sw)?;

            let wo_name = format!("{p}.attention.wo.weight");
            let wo_e = idx.get(&wo_name)?;
            let wo_raw = idx.read_bf16(&wo_name)?;
            let wo_local = if wo_e.shape[1] == rank.q_dim() {
                wo_raw
            } else {
                slice_cols_bf16(&wo_raw, h, cfg.q_dim(), rank.q_h0 * cfg.head_dim, rank.q_dim())
            };
            let (wo, b2) = ErgoDenseDev::pack_and_upload_staged(dev, &wo_local, h, rank.q_dim(), dense_dt, &format!("{sp}.wo"), &mut sw)?;
            total_weight_bytes += b1 + b2;

            let ffn = if cfg.is_dense_layer(l) {
                let up_name = format!("{p}.feed_forward.up.weight");
                let up_e = idx.get(&up_name)?;
                let up_local = if up_e.shape[0] == rank.dense_cn {
                    idx.read_bf16(&up_name)?
                } else {
                    idx.read_bf16_rows(&up_name, rank.dense_c0, rank.dense_cn)?
                };
                let (up, bu) = ErgoDenseDev::pack_and_upload_staged(dev, &up_local, rank.dense_cn, h, dense_dt, &format!("{sp}.up"), &mut sw)?;

                let dn_name = format!("{p}.feed_forward.down.weight");
                let dn_e = idx.get(&dn_name)?;
                let dn_raw = idx.read_bf16(&dn_name)?;
                let dn_local = if dn_e.shape[1] == rank.dense_cn {
                    dn_raw
                } else {
                    slice_cols_bf16(&dn_raw, h, cfg.first_dense_intermediate_size, rank.dense_c0, rank.dense_cn)
                };
                let (down, bd) = ErgoDenseDev::pack_and_upload_staged(dev, &dn_local, h, rank.dense_cn, dense_dt, &format!("{sp}.down"), &mut sw)?;
                total_weight_bytes += bu + bd;
                ErgoFfnDev::Dense { up, down }
            } else {
                let gate_raw = idx.read_bf16(&format!("{p}.feed_forward.gate_kernel"))?;
                let gate_t_host = transpose_bf16(&gate_raw, h, cfg.num_experts);
                let gate_t = upload_u16_staged(dev, &gate_t_host, &format!("{sp}.gate_t"), &mut sw)?;
                let router_bias = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.feed_forward.router_bias"))?, &format!("{sp}.rbias"), &mut sw)?;

                let experts = match pack_kind {
                    ErgoPackKind::Tfq5 => {
                        let mut dummy_lazy: Option<ErgoIndex> = None;
                        let host = load_tfq5_layer_host(
                            dir,
                            Some(&idx),
                            &mut dummy_lazy,
                            cfg,
                            rank,
                            ep_plan.as_ref(),
                            l,
                            true,
                        )?;
                        let (w, tb) = upload_tfq5_layer_host(dev, &host)?;
                        total_weight_bytes += tb;
                        w
                    }
                    ErgoPackKind::Mxfp4Native => {
                        let geom = rank.expert_geom(cfg);
                        let up_name = format!("{p}.feed_forward.up_proj");
                        let ups_name = format!("{p}.feed_forward.up_proj_scale");
                        let dn_name = format!("{p}.feed_forward.down_proj");
                        let dns_name = format!("{p}.feed_forward.down_proj_scale");

                        let up_e = idx.get(&up_name)?;
                        let dn_e = idx.get(&dn_name)?;
                        let up_rows_per_e = up_e.shape[1];
                        let dn_k_per_e = dn_e.shape[2] * 2;
                        let e_start_in_tensor = if up_e.shape[0] == rank.n_local_experts { 0 } else { rank.e_first };
                        let mir_n = ep_plan.as_ref().map(|ep| ep.mir_n).unwrap_or(0);
                        let mir_e_first = ep_plan.as_ref().map(|ep| ep.mir_e_first).unwrap_or(0);
                        let mir2_n = ep_plan.as_ref().map(|ep| ep.mir2_n).unwrap_or(0);
                        let mir2_e_first = ep_plan.as_ref().map(|ep| ep.mir2_e_first).unwrap_or(0);
                        let n_threads = std::thread::available_parallelism()
                            .map(|v| v.get())
                            .unwrap_or(8)
                            .min(16)
                            .max(1);

                        // Phase 1: Stream & parallel-pack `up_proj` (primary + optional buddy mirror)
                        let up_mx1 = {
                            let up_b = geom.up_bytes();
                            let mut up_mx1_host = vec![0u8; n_total_local * up_b];
                            let up_w_stride = up_rows_per_e * (h / 2);
                            let up_s_stride = up_rows_per_e * (h / 32);
                            let slice_up_on_read = up_rows_per_e == geom.inter && geom.ns < geom.inter;
                            const EXP_CHUNK: usize = 32;
                            for e0 in (0..rank.n_local_experts).step_by(EXP_CHUNK) {
                                let n_ch = (rank.n_local_experts - e0).min(EXP_CHUNK);
                                let (w_ch, s_ch, rows_in_ch) = if slice_up_on_read {
                                    let w_one = geom.ns * (h / 2);
                                    let s_one = geom.ns * (h / 32);
                                    let mut wb = Vec::with_capacity(n_ch * w_one);
                                    let mut sb = Vec::with_capacity(n_ch * s_one);
                                    for i in 0..n_ch {
                                        let se = e_start_in_tensor + e0 + i;
                                        let w_off = (se * up_w_stride + geom.i0 * (h / 2)) as u64;
                                        let s_off = (se * up_s_stride + geom.i0 * (h / 32)) as u64;
                                        wb.extend_from_slice(&idx.read_raw_slice(&up_name, w_off, w_one)?);
                                        sb.extend_from_slice(&idx.read_raw_slice(&ups_name, s_off, s_one)?);
                                    }
                                    (wb, sb, geom.ns)
                                } else {
                                    let se0 = e_start_in_tensor + e0;
                                    let wb = idx.read_raw_slice(&up_name, (se0 * up_w_stride) as u64, n_ch * up_w_stride)?;
                                    let sb = idx.read_raw_slice(&ups_name, (se0 * up_s_stride) as u64, n_ch * up_s_stride)?;
                                    (wb, sb, up_rows_per_e)
                                };
                                let w_per = rows_in_ch * (h / 2);
                                let s_per = rows_in_ch * (h / 32);
                                let dst_slice = &mut up_mx1_host[e0 * up_b..(e0 + n_ch) * up_b];
                                let per_th = n_ch.div_ceil(n_threads).max(1);
                                std::thread::scope(|sc| -> Result<()> {
                                    let mut handles = Vec::new();
                                    for (ti, dst_chunk) in dst_slice.chunks_mut(per_th * up_b).enumerate() {
                                        let lo = ti * per_th;
                                        let cnt = dst_chunk.len() / up_b;
                                        let w_ref = &w_ch;
                                        let s_ref = &s_ch;
                                        handles.push(sc.spawn(move || -> Result<()> {
                                            for j in 0..cnt {
                                                let idx_e = lo + j;
                                                pack_ergo_mxfp4_up(
                                                    &mut dst_chunk[j * up_b..(j + 1) * up_b],
                                                    &w_ref[idx_e * w_per..(idx_e + 1) * w_per],
                                                    &s_ref[idx_e * s_per..(idx_e + 1) * s_per],
                                                    rows_in_ch,
                                                    &geom,
                                                )?;
                                            }
                                            Ok(())
                                        }));
                                    }
                                    for hdl in handles {
                                        hdl.join().map_err(|_| anyhow::anyhow!("up_mx1 pack thread panicked"))??;
                                    }
                                    Ok(())
                                })?;
                            }
                            for &(suf, m_first, m_cnt, slot_base) in &[
                                ("_mir", mir_e_first, mir_n, rank.n_local_experts),
                                ("_mir2", mir2_e_first, mir2_n, rank.n_local_experts + mir_n),
                            ] {
                                if m_cnt > 0 {
                                    let up_mir = format!("{up_name}{suf}");
                                    let ups_mir = format!("{ups_name}{suf}");
                                    let (wm, sm) = if idx.contains(&up_mir) {
                                        (idx.read_raw(&up_mir)?, idx.read_raw(&ups_mir)?)
                                    } else {
                                        (
                                            idx.read_raw_slice(&up_name, (m_first * up_w_stride) as u64, m_cnt * up_w_stride)?,
                                            idx.read_raw_slice(&ups_name, (m_first * up_s_stride) as u64, m_cnt * up_s_stride)?,
                                        )
                                    };
                                    for j in 0..m_cnt {
                                        let dst_slot = slot_base + j;
                                        pack_ergo_mxfp4_up(
                                            &mut up_mx1_host[dst_slot * up_b..(dst_slot + 1) * up_b],
                                            &wm[j * up_w_stride..(j + 1) * up_w_stride],
                                            &sm[j * up_s_stride..(j + 1) * up_s_stride],
                                            up_rows_per_e,
                                            &geom,
                                        )?;
                                    }
                                }
                            }
                            if let Some(ref mut w) = sw {
                                w.write_blob(&format!("{sp}.up_mx1"), &up_mx1_host)?;
                            }
                            total_weight_bytes += up_mx1_host.len() as u64;
                            dev.htod_sync_copy(&up_mx1_host)?
                        };

                        // Phase 2: Stream & parallel-pack `down_proj` (primary + optional buddy mirror)
                        let down_mx1 = {
                            let dn_b = geom.down_bytes();
                            let mut dn_mx1_host = vec![0u8; n_total_local * dn_b];
                            let dn_w_stride = h * (dn_k_per_e / 2);
                            let dn_s_stride = h * (dn_k_per_e / 32);
                            const EXP_CHUNK: usize = 32;
                            for e0 in (0..rank.n_local_experts).step_by(EXP_CHUNK) {
                                let n_ch = (rank.n_local_experts - e0).min(EXP_CHUNK);
                                let se0 = e_start_in_tensor + e0;
                                let w_ch = idx.read_raw_slice(&dn_name, (se0 * dn_w_stride) as u64, n_ch * dn_w_stride)?;
                                let s_ch = idx.read_raw_slice(&dns_name, (se0 * dn_s_stride) as u64, n_ch * dn_s_stride)?;
                                let dst_slice = &mut dn_mx1_host[e0 * dn_b..(e0 + n_ch) * dn_b];
                                let per_th = n_ch.div_ceil(n_threads).max(1);
                                std::thread::scope(|sc| -> Result<()> {
                                    let mut handles = Vec::new();
                                    for (ti, dst_chunk) in dst_slice.chunks_mut(per_th * dn_b).enumerate() {
                                        let lo = ti * per_th;
                                        let cnt = dst_chunk.len() / dn_b;
                                        let w_ref = &w_ch;
                                        let s_ref = &s_ch;
                                        handles.push(sc.spawn(move || -> Result<()> {
                                            for j in 0..cnt {
                                                let idx_e = lo + j;
                                                pack_ergo_mxfp4_down(
                                                    &mut dst_chunk[j * dn_b..(j + 1) * dn_b],
                                                    &w_ref[idx_e * dn_w_stride..(idx_e + 1) * dn_w_stride],
                                                    &s_ref[idx_e * dn_s_stride..(idx_e + 1) * dn_s_stride],
                                                    dn_k_per_e,
                                                    &geom,
                                                )?;
                                            }
                                            Ok(())
                                        }));
                                    }
                                    for hdl in handles {
                                        hdl.join().map_err(|_| anyhow::anyhow!("down_mx1 pack thread panicked"))??;
                                    }
                                    Ok(())
                                })?;
                            }
                            for &(suf, m_first, m_cnt, slot_base) in &[
                                ("_mir", mir_e_first, mir_n, rank.n_local_experts),
                                ("_mir2", mir2_e_first, mir2_n, rank.n_local_experts + mir_n),
                            ] {
                                if m_cnt > 0 {
                                    let dn_mir = format!("{dn_name}{suf}");
                                    let dns_mir = format!("{dns_name}{suf}");
                                    let (wm, sm) = if idx.contains(&dn_mir) {
                                        (idx.read_raw(&dn_mir)?, idx.read_raw(&dns_mir)?)
                                    } else {
                                        (
                                            idx.read_raw_slice(&dn_name, (m_first * dn_w_stride) as u64, m_cnt * dn_w_stride)?,
                                            idx.read_raw_slice(&dns_name, (m_first * dn_s_stride) as u64, m_cnt * dn_s_stride)?,
                                        )
                                    };
                                    for j in 0..m_cnt {
                                        let dst_slot = slot_base + j;
                                        pack_ergo_mxfp4_down(
                                            &mut dn_mx1_host[dst_slot * dn_b..(dst_slot + 1) * dn_b],
                                            &wm[j * dn_w_stride..(j + 1) * dn_w_stride],
                                            &sm[j * dn_s_stride..(j + 1) * dn_s_stride],
                                            dn_k_per_e,
                                            &geom,
                                        )?;
                                    }
                                }
                            }
                            if let Some(ref mut w) = sw {
                                w.write_blob(&format!("{sp}.dn_mx1"), &dn_mx1_host)?;
                            }
                            total_weight_bytes += dn_mx1_host.len() as u64;
                            dev.htod_sync_copy(&dn_mx1_host)?
                        };
                        ErgoMoeWeightsDev::Mxfp4 { up_mx1, down_mx1, geom }
                    }
                };
                // Keep GB10 UMA Linux page cache strictly bounded after each MoE layer.
                idx.evict_all();

                let en_name = format!("{p}.feed_forward.expert_output_norm.scale");
                let en_e = idx.get(&en_name)?;
                let en_host = match rank.layout {
                    ErgoMoeLayout::InnerTp => idx.read_f32(&en_name)?,
                    ErgoMoeLayout::Ep => {
                        let mut v = if en_e.shape[0] == rank.n_local_experts {
                            idx.read_f32(&en_name)?
                        } else {
                            idx.read_f32_rows(&en_name, rank.e_first, rank.n_local_experts)?
                        };
                        if let Some(ep) = ep_plan.as_ref() {
                            for &(suf, m_first, m_cnt) in &[
                                ("_mir", ep.mir_e_first, ep.mir_n),
                                ("_mir2", ep.mir2_e_first, ep.mir2_n),
                            ] {
                                if m_cnt > 0 {
                                    let mir_name = format!("{en_name}{suf}");
                                    let mv = if idx.contains(&mir_name) {
                                        idx.read_f32(&mir_name)?
                                    } else {
                                        idx.read_f32_rows(&en_name, m_first, m_cnt)?
                                    };
                                    v.extend_from_slice(&mv);
                                }
                            }
                        }
                        v
                    }
                };
                let expert_norm = upload_f32_staged(dev, &en_host, &format!("{sp}.enorm"), &mut sw)?;

                let su_name = format!("{p}.feed_forward.shared_up_proj");
                let su_e = idx.get(&su_name)?;
                let su_raw = idx.read_bf16(&su_name)?;
                let su_sliced = if su_e.shape[1] == rank.shared_cn {
                    su_raw
                } else {
                    slice_cols_bf16(&su_raw, h, cfg.shared_intermediate_size, rank.shared_c0, rank.shared_cn)
                };
                let su_t = transpose_bf16(&su_sliced, h, rank.shared_cn);
                let (shared_up, bsu) = ErgoDenseDev::pack_and_upload_staged(dev, &su_t, rank.shared_cn, h, dense_dt, &format!("{sp}.sup"), &mut sw)?;

                let sd_name = format!("{p}.feed_forward.shared_down_proj");
                let sd_e = idx.get(&sd_name)?;
                let sd_raw = if sd_e.shape[0] == rank.shared_cn {
                    idx.read_bf16(&sd_name)?
                } else {
                    idx.read_bf16_rows(&sd_name, rank.shared_c0, rank.shared_cn)?
                };
                let sd_t = transpose_bf16(&sd_raw, rank.shared_cn, h);
                let (shared_down, bsd) = ErgoDenseDev::pack_and_upload_staged(dev, &sd_t, h, rank.shared_cn, dense_dt, &format!("{sp}.sdown"), &mut sw)?;
                let shared_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{p}.feed_forward.shared_expert_output_norm.scale"))?, &format!("{sp}.snorm"), &mut sw)?;
                total_weight_bytes += bsu + bsd;

                ErgoFfnDev::Moe {
                    gate_t,
                    router_bias,
                    experts,
                    expert_norm,
                    shared_up,
                    shared_down,
                    shared_norm,
                }
            };

            layers.push(ErgoLayerDev {
                layer_idx: l,
                is_global: cfg.is_global_layer(l),
                attention_norm,
                post_attention_norm,
                post_attn_b,
                post_attn_r,
                ffn_norm,
                post_ffn_norm,
                post_ffn_b,
                post_ffn_r,
                wqkv,
                wo,
                q_norm,
                k_norm,
                ffn,
            });
            if let Some(ref bar) = prog {
                bar.add(1);
            }
        }
        if let Some(bar) = prog {
            bar.finish();
        }
        idx.evict_all();

        if let Some(writer) = sw {
            if let Ok(written) = writer.finish() {
                if rank.rank == 0 {
                    crate::boot_report::notice(&format!(
                        "ergo stage_cache SAVED ({:.2} GiB -> {})",
                        written as f64 / (1024.0 * 1024.0 * 1024.0),
                        stg_path.display()
                    ));
                }
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            rank: rank.clone(),
            pack_kind,
            tfq5_tables,
            ep_mirror,
            tok_embeddings,
            norm,
            output,
            draft_output,
            inv_freq,
            q_to_kvh,
            layers,
            total_weight_bytes,
        })
    }

    pub fn hot_router_ptr_bytes(&self) -> Option<(u64, usize)> {
        self.layers.iter().find_map(|l| match &l.ffn {
            ErgoFfnDev::Moe { gate_t, .. } => Some((dp(gate_t), gate_t.len() * 2)),
            _ => None,
        })
    }
}

// =============================================================================
// Device-Resident `Amazon-FMR/Ergo-dspark` (`4/6-MSE NVFP4` / `BF12` / `BF16`)
// Lever 2 upgrades:
//   - Output-row-sharded `fc` ([fc_hn, tap_concat_dim] = 23.6 MB/rank @ TP=8)
//   - Fused `all_kv_proj` ([num_layers * 2 * kvd, H]) + `k_norm_all` (15 -> 2 commit launches!)
//   - Fused per-layer `qkv_proj` & `gate_up_proj` (25 -> 10 draft GEMMs!)
//   - Full Rank-0 `markov_w2_full` (134 MB) for 0-RTT persistent `ergo_dspark_chain8_gpu`!
// =============================================================================

pub struct ErgoDsparkLayerDev {
    pub qkv_proj: ErgoDenseDev,
    pub o_proj: ErgoDenseDev,
    pub q_norm: CudaSlice<f32>,
    pub k_norm: CudaSlice<f32>,
    pub input_ln: CudaSlice<f32>,
    pub post_ln: CudaSlice<f32>,
    pub gate_up_proj: ErgoDenseDev,
    pub down_proj: ErgoDenseDev,
}

pub struct ErgoDsparkDev {
    pub cfg: ErgoDsparkConfig,
    pub rank: ErgoDsparkRank,
    pub fc_h0: usize,
    pub fc_hn: usize,
    pub fc: ErgoDenseDev,                       // [fc_hn, tap_concat_dim] output-row-sharded
    pub all_kv_proj: ErgoDenseDev,              // [num_layers * 2 * kvd, H] fused context KV proj
    pub k_norm_all: CudaSlice<f32>,             // [num_layers * head_dim] F32
    pub hidden_norm: CudaSlice<f32>,
    pub norm: CudaSlice<f32>,
    pub markov_w1: CudaSlice<u16>,              // [V, rank] BF16
    pub markov_w2: CudaSlice<u16>,              // [vn, rank] BF16 vocab-parallel shard (top_s==0 fallback)
    pub markov_w2_full: Option<CudaSlice<u16>>, // [V, rank] BF16 replicated on Rank 0 for 0-RTT chain8!
    pub conf_w: CudaSlice<f32>,                 // [H + rank] F32
    pub conf_b: f32,
    pub inv_freq: CudaSlice<f32>,               // [head_dim / 2] F32
    pub q_to_kvh: CudaSlice<i32>,               // [q_nh]
    pub layers: Vec<ErgoDsparkLayerDev>,
}

impl ErgoDsparkDev {
    fn stage_key(dir: &Path, cfg: &ErgoDsparkConfig, rank: &ErgoDsparkRank, draft_dtype: ErgoDraftDtype) -> StageKey {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        StageKey {
            model_dir: format!("dspark2:{}", canon.to_string_lossy()),
            dense_dtype: draft_dtype.as_str().to_string(),
            head_dtype: String::new(),
            moe_layout: "dspark2".to_string(),
            rank: rank.rank,
            world: rank.world,
            num_layers: cfg.num_hidden_layers,
            kernel_build_id: env!("KERNEL_BUILD_ID").to_string(),
            pack_kind: "dspark".to_string(),
            ep_mirror: 0,
        }
    }

    fn load_from_stage(
        dev: &Arc<CudaDevice>,
        mut sr: StageReader,
        cfg: ErgoDsparkConfig,
        rank: &ErgoDsparkRank,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let (fc_h0, fc_hn) = crate::ergo::tp::shard::split_aligned(h, rank.world, rank.rank, 16)?;
        let (fc, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, "fc", fc_hn)?;
        let all_kv_rows = cfg.num_hidden_layers * 2 * rank.kv_nh * hd;
        let (all_kv_proj, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, "all_kv", all_kv_rows)?;
        let k_norm_all = dev.htod_sync_copy(&sr.next_f32_vec("k_norm_all")?)?;
        let hidden_norm = dev.htod_sync_copy(&sr.next_f32_vec("hidden_norm")?)?;
        let norm = dev.htod_sync_copy(&sr.next_f32_vec("norm")?)?;
        let markov_w1 = dev.htod_sync_copy(&sr.next_u16_vec("markov_w1")?)?;
        let markov_w2 = dev.htod_sync_copy(&sr.next_u16_vec("markov_w2")?)?;
        let markov_w2_full = if rank.rank == 0 {
            Some(dev.htod_sync_copy(&sr.next_u16_vec("markov_w2_full")?)?)
        } else {
            None
        };
        let conf_w = dev.htod_sync_copy(&sr.next_f32_vec("conf_w")?)?;
        let conf_b = sr.next_f32_vec("conf_b")?[0];

        let half = hd / 2;
        let inv_freq_host: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_theta as f64).powf(-(2.0 * (i as f64)) / (hd as f64)) as f32)
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_freq_host)?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_kvh(&cfg))?;

        let qkv_rows = (rank.q_nh + 2 * rank.kv_nh) * hd;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("D{i}");
            let (qkv_proj, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{lp}.qkv"), qkv_rows)?;
            let (o_proj, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{lp}.o"), h)?;
            let q_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{lp}.qn"))?)?;
            let k_norm = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{lp}.kn"))?)?;
            let input_ln = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{lp}.iln"))?)?;
            let post_ln = dev.htod_sync_copy(&sr.next_f32_vec(&format!("{lp}.pln"))?)?;
            let (gate_up_proj, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{lp}.gu"), 2 * rank.inter_cn)?;
            let (down_proj, _) = ErgoDenseDev::upload_from_stage(dev, &mut sr, &format!("{lp}.down"), h)?;
            layers.push(ErgoDsparkLayerDev {
                qkv_proj, o_proj, q_norm, k_norm, input_ln, post_ln, gate_up_proj, down_proj,
            });
        }
        sr.finish()?;
        Ok(Self {
            cfg,
            rank: rank.clone(),
            fc_h0,
            fc_hn,
            fc,
            all_kv_proj,
            k_norm_all,
            hidden_norm,
            norm,
            markov_w1,
            markov_w2,
            markov_w2_full,
            conf_w,
            conf_b,
            inv_freq,
            q_to_kvh,
            layers,
        })
    }

    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        rank: &ErgoDsparkRank,
        draft_dtype: ErgoDraftDtype,
    ) -> Result<Self> {
        let cfg = ErgoDsparkConfig::from_dir(dir)?;
        let stg_mode = stage_cache::mode();
        let stg_key = Self::stage_key(dir, &cfg, rank, draft_dtype);
        let stg_path = stg_key.default_path();

        if stg_mode != StageCacheMode::Off && stg_path.is_file() {
            if let Ok(sr) = StageReader::open(&stg_path, &stg_key) {
                if let Ok(d) = Self::load_from_stage(dev, sr, cfg.clone(), rank) {
                    if rank.rank == 0 {
                        crate::boot_report::notice(&format!(
                            "ergo-dspark stage_cache HIT ({})",
                            stg_path.display()
                        ));
                    }
                    return Ok(d);
                }
            }
        }

        let mut sw = if stg_mode != StageCacheMode::Off && has_nvme_headroom(&stg_path, 4u64 << 30) {
            StageWriter::create(&stg_path, &stg_key).ok()
        } else {
            None
        };

        let idx = ErgoIndex::open(dir)?;
        idx.verify_dspark_census(&cfg)?;

        let dense_dt = match draft_dtype {
            ErgoDraftDtype::Nvfp4 => ErgoDenseDtype::Nvfp4,
            ErgoDraftDtype::Bf12 => ErgoDenseDtype::Bf12,
            ErgoDraftDtype::Bf16 => ErgoDenseDtype::Bf16,
        };
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let (fc_h0, fc_hn) = crate::ergo::tp::shard::split_aligned(h, rank.world, rank.rank, 16)?;

        let fc_bf16 = idx.read_bf16_rows("fc.weight", fc_h0, fc_hn)?;
        let (fc, _) = ErgoDenseDev::pack_and_upload_staged(dev, &fc_bf16, fc_hn, cfg.tap_concat_dim(), dense_dt, "fc", &mut sw)?;

        // Gather all layers' K/V projections & k_norms into ONE fused matrix for 2-launch commit_taps!
        let kvd = rank.kv_nh * hd;
        let mut all_kv_bf16 = Vec::with_capacity(cfg.num_hidden_layers * 2 * kvd * h);
        let mut k_norm_all_host = Vec::with_capacity(cfg.num_hidden_layers * hd);
        let mut layer_k_rows = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_v_rows = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_kn_host = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{i}");
            let k_rows = idx.read_bf16_rows(&format!("{lp}.self_attn.k_proj.weight"), rank.kv_h0 * hd, kvd)?;
            let v_rows = idx.read_bf16_rows(&format!("{lp}.self_attn.v_proj.weight"), rank.kv_h0 * hd, kvd)?;
            let kn = idx.read_f32(&format!("{lp}.self_attn.k_norm.weight"))?;
            all_kv_bf16.extend_from_slice(&k_rows);
            all_kv_bf16.extend_from_slice(&v_rows);
            k_norm_all_host.extend_from_slice(&kn);
            layer_k_rows.push(k_rows);
            layer_v_rows.push(v_rows);
            layer_kn_host.push(kn);
        }
        let (all_kv_proj, _) = ErgoDenseDev::pack_and_upload_staged(
            dev, &all_kv_bf16, cfg.num_hidden_layers * 2 * kvd, h, dense_dt, "all_kv", &mut sw,
        )?;
        let k_norm_all = upload_f32_staged(dev, &k_norm_all_host, "k_norm_all", &mut sw)?;
        let hidden_norm = upload_f32_staged(dev, &idx.read_f32("hidden_norm.weight")?, "hidden_norm", &mut sw)?;
        let norm = upload_f32_staged(dev, &idx.read_f32("norm.weight")?, "norm", &mut sw)?;
        let markov_w1 = upload_u16_staged(dev, &idx.read_bf16("markov_head.markov_w1.weight")?, "markov_w1", &mut sw)?;
        let w2_local = idx.read_bf16_rows("markov_head.markov_w2.weight", rank.v0, rank.vn)?;
        let markov_w2 = upload_u16_staged(dev, &w2_local, "markov_w2", &mut sw)?;
        let markov_w2_full = if rank.rank == 0 {
            let w2_all = idx.read_bf16("markov_head.markov_w2.weight")?;
            Some(upload_u16_staged(dev, &w2_all, "markov_w2_full", &mut sw)?)
        } else {
            None
        };
        let conf_w = upload_f32_staged(dev, &idx.read_f32("confidence_head.proj.weight")?, "conf_w", &mut sw)?;
        let conf_b = idx.read_f32("confidence_head.proj.bias")?[0];
        if let Some(ref mut w) = sw {
            w.write_f32_slice("conf_b", &[conf_b])?;
        }

        let half = hd / 2;
        let inv_freq_host: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_theta as f64).powf(-(2.0 * (i as f64)) / (hd as f64)) as f32)
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_freq_host)?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_kvh(&cfg))?;

        let qd = rank.q_nh * hd;
        let qkv_rows = qd + 2 * kvd;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{i}");
            let sp = format!("D{i}");
            let q_rows = idx.read_bf16_rows(&format!("{lp}.self_attn.q_proj.weight"), rank.q_h0 * hd, qd)?;
            let mut qkv_bf16 = Vec::with_capacity(qkv_rows * h);
            qkv_bf16.extend_from_slice(&q_rows);
            qkv_bf16.extend_from_slice(&layer_k_rows[i]);
            qkv_bf16.extend_from_slice(&layer_v_rows[i]);

            let o_full = idx.read_bf16(&format!("{lp}.self_attn.o_proj.weight"))?;
            let o_local = slice_cols_bf16(&o_full, h, cfg.num_attention_heads * hd, rank.q_h0 * hd, qd);

            let gate_rows = idx.read_bf16_rows(&format!("{lp}.mlp.gate_proj.weight"), rank.inter_c0, rank.inter_cn)?;
            let up_rows = idx.read_bf16_rows(&format!("{lp}.mlp.up_proj.weight"), rank.inter_c0, rank.inter_cn)?;
            let mut gu_bf16 = Vec::with_capacity(2 * rank.inter_cn * h);
            gu_bf16.extend_from_slice(&gate_rows);
            gu_bf16.extend_from_slice(&up_rows);

            let dn_full = idx.read_bf16(&format!("{lp}.mlp.down_proj.weight"))?;
            let dn_local = slice_cols_bf16(&dn_full, h, cfg.intermediate_size, rank.inter_c0, rank.inter_cn);

            let (qkv_proj, _) = ErgoDenseDev::pack_and_upload_staged(dev, &qkv_bf16, qkv_rows, h, dense_dt, &format!("{sp}.qkv"), &mut sw)?;
            let (o_proj, _) = ErgoDenseDev::pack_and_upload_staged(dev, &o_local, h, qd, dense_dt, &format!("{sp}.o"), &mut sw)?;
            let q_norm = upload_f32_staged(dev, &idx.read_f32(&format!("{lp}.self_attn.q_norm.weight"))?, &format!("{sp}.qn"), &mut sw)?;
            let k_norm = upload_f32_staged(dev, &layer_kn_host[i], &format!("{sp}.kn"), &mut sw)?;
            let input_ln = upload_f32_staged(dev, &idx.read_f32(&format!("{lp}.input_layernorm.weight"))?, &format!("{sp}.iln"), &mut sw)?;
            let post_ln = upload_f32_staged(dev, &idx.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?, &format!("{sp}.pln"), &mut sw)?;
            let (gate_up_proj, _) = ErgoDenseDev::pack_and_upload_staged(dev, &gu_bf16, 2 * rank.inter_cn, h, dense_dt, &format!("{sp}.gu"), &mut sw)?;
            let (down_proj, _) = ErgoDenseDev::pack_and_upload_staged(dev, &dn_local, h, rank.inter_cn, dense_dt, &format!("{sp}.down"), &mut sw)?;

            layers.push(ErgoDsparkLayerDev {
                qkv_proj, o_proj, q_norm, k_norm, input_ln, post_ln, gate_up_proj, down_proj,
            });
        }
        ensure!(layers.len() == cfg.num_hidden_layers);
        idx.evict_all();
        if let Some(writer) = sw {
            let _ = writer.finish();
        }
        Ok(Self {
            cfg,
            rank: rank.clone(),
            fc_h0,
            fc_hn,
            fc,
            all_kv_proj,
            k_norm_all,
            hidden_norm,
            norm,
            markov_w1,
            markov_w2,
            markov_w2_full,
            conf_w,
            conf_b,
            inv_freq,
            q_to_kvh,
            layers,
        })
    }
}
