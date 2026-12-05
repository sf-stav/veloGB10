//! `kimi31::gpu::weights` — GPU weight containers & TP/EP rank-sharded loader for `Kimi-K3.1-Pro`.
//!
//! Supports all projections seamlessly in BOTH EXL3 (`MCG` `0xCBAC1FED` & `MUL1` `0x83DCD12D`, K=1..8)
//! and BF16 (`original` core view, indexer, `kv_b_proj`, L0 dense MLP, routers), plus MXFP4 routed experts.

use super::dp;
use crate::exl3::Codebook;
use crate::kimi31::config::Kimi31Config;
use crate::kimi31::pack::{Kimi31Pack, LinearStorage};
use crate::kimi31::tp::shard::Rank;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

/// Unified linear projection (`[out_features, in_features]` logical semantics).
pub enum LinearWeight {
    Exl3 {
        trellis: CudaSlice<u32>, // [kb, nb, 8*bits] u32
        suh: CudaSlice<u16>,     // [in_features] f16
        svh: CudaSlice<u16>,     // [out_features] f16
        in_features: usize,
        out_features: usize,
        bits: usize,
        codebook: Codebook,
    },
    Bf16 {
        weight: CudaSlice<u16>, // [out_features, in_features] bf16
        in_features: usize,
        out_features: usize,
    },
}

impl LinearWeight {
    pub fn out_features(&self) -> usize {
        match self {
            LinearWeight::Exl3 { out_features, .. } | LinearWeight::Bf16 { out_features, .. } => *out_features,
        }
    }
    pub fn in_features(&self) -> usize {
        match self {
            LinearWeight::Exl3 { in_features, .. } | LinearWeight::Bf16 { in_features, .. } => *in_features,
        }
    }
}

/// Pre-folded Block AttnRes weights: `score_w = res_norm * res_proj` (FP32 [H]) + post-mix `out_norm` (BF16 [H]).
pub struct AttnResNormPair {
    pub score_w: CudaSlice<f32>, // [H] FP32
    pub out_norm: CudaSlice<u16>, // [H] BF16
}

pub struct KdaLayerWeights {
    pub q_proj: LinearWeight,      // [H_local * 128, H]
    pub k_proj: LinearWeight,      // [H_local * 128, H]
    pub v_proj: LinearWeight,      // [H_local * 128, H]
    pub g_proj: LinearWeight,      // [H_local * 128, H]
    pub f_a_proj: LinearWeight,    // [128, H] (replicated)
    pub f_b_proj: LinearWeight,    // [H_local * 128, 128]
    pub b_proj: LinearWeight,      // [H_local, H]
    pub o_proj: LinearWeight,      // [H, H_local * 128]
    pub q_conv1d: CudaSlice<f32>,  // [H_local * 128 * 4]
    pub k_conv1d: CudaSlice<f32>,  // [H_local * 128 * 4]
    pub v_conv1d: CudaSlice<f32>,  // [H_local * 128 * 4]
    pub a_log: CudaSlice<f32>,     // [H_local] (sliced from [128] at h0..h1)
    pub dt_bias: CudaSlice<f32>,   // [H_local * 128]
    pub o_norm: CudaSlice<f32>,    // [128]
}

pub struct DsaLayerWeights {
    pub q_a_proj: LinearWeight,        // [1536, H]
    pub q_a_norm: CudaSlice<u16>,      // [1536] BF16
    pub q_b_proj: LinearWeight,        // [H_local * 192, 1536]
    pub kv_a_proj: LinearWeight,       // [576, H]
    pub kv_a_norm: CudaSlice<u16>,     // [512] BF16
    pub w_uk: CudaSlice<u16>,          // [H_local, 128, 512] BF16 (extracted from kv_b_proj)
    pub w_uv: CudaSlice<u16>,          // [H_local, 128, 512] BF16 (extracted from kv_b_proj)
    pub g_proj: LinearWeight,          // [H_local * 128, H] (element-wise output gate)
    pub o_proj: LinearWeight,          // [H, H_local * 128]
    // Lightning Indexer (all replicated BF16)
    pub idx_wq_b: LinearWeight,        // [4096, 1536]
    pub idx_wk: LinearWeight,          // [128, H]
    pub idx_weights_proj: LinearWeight, // [32, H]
    pub idx_k_norm_w: CudaSlice<u16>,  // [128] BF16
    pub idx_k_norm_b: CudaSlice<u16>,  // [128] BF16
}

pub enum AttentionWeights {
    Kda(KdaLayerWeights),
    Dsa(DsaLayerWeights),
}

pub struct DenseMlpWeights {
    pub gate_proj: LinearWeight, // [dense_local, H]
    pub up_proj: LinearWeight,   // [dense_local, H]
    pub down_proj: LinearWeight, // [H, dense_local]
}

/// EP-owned routed experts `[e0, e1)` stored in contiguous per-layer GPU slabs with device pointer tables.
pub enum RoutedExpertsBank {
    Exl3 {
        codebook: Codebook,
        bits: usize,
        // Contiguous per-layer slabs (9 allocs/layer instead of 1,008!)
        _w1_tr_slab: CudaSlice<u32>,
        _w1_suh_slab: CudaSlice<u16>,
        _w1_svh_slab: CudaSlice<u16>,
        _w3_tr_slab: CudaSlice<u32>,
        _w3_suh_slab: CudaSlice<u16>,
        _w3_svh_slab: CudaSlice<u16>,
        _w2_tr_slab: CudaSlice<u32>,
        _w2_suh_slab: CudaSlice<u16>,
        _w2_svh_slab: CudaSlice<u16>,
        // Device pointer arrays [n_local]
        w1_tr_ptrs: CudaSlice<u64>,
        w1_suh_ptrs: CudaSlice<u64>,
        w1_svh_ptrs: CudaSlice<u64>,
        w3_tr_ptrs: CudaSlice<u64>,
        w3_suh_ptrs: CudaSlice<u64>,
        w3_svh_ptrs: CudaSlice<u64>,
        w2_tr_ptrs: CudaSlice<u64>,
        w2_suh_ptrs: CudaSlice<u64>,
        w2_svh_ptrs: CudaSlice<u64>,
    },
    Mxfp4 {
        _w1_p_slab: CudaSlice<u8>,
        _w1_s_slab: CudaSlice<u8>,
        _w3_p_slab: CudaSlice<u8>,
        _w3_s_slab: CudaSlice<u8>,
        _w2_p_slab: CudaSlice<u8>,
        _w2_s_slab: CudaSlice<u8>,
        w1_p_ptrs: CudaSlice<u64>,
        w1_s_ptrs: CudaSlice<u64>,
        w3_p_ptrs: CudaSlice<u64>,
        w3_s_ptrs: CudaSlice<u64>,
        w2_p_ptrs: CudaSlice<u64>,
        w2_s_ptrs: CudaSlice<u64>,
    },
}

pub struct LatentMoeWeights {
    pub gate_w: CudaSlice<u16>,             // [E, H / world] BF16 (K-sharded across TP!)
    pub gate_in_local: usize,               // H / world (896 at TP=8, 7168 at TP=1)
    pub gate_bias: CudaSlice<f32>,          // [E] F32
    pub routed_down: LinearWeight,          // [3584, H / world] (K-sharded across TP!)
    pub routed_norm: CudaSlice<u16>,        // [3584] BF16
    pub routed_up: LinearWeight,            // [H / world, 3584] (N-sharded across TP!)
    pub shared_gate: LinearWeight,          // [shared_local, 7168]
    pub shared_up: LinearWeight,            // [shared_local, 7168]
    pub shared_down: LinearWeight,          // [7168, shared_local]
    pub experts: RoutedExpertsBank,
}

pub enum MlpWeights {
    Dense(DenseMlpWeights),
    LatentMoe(LatentMoeWeights),
}

pub struct LayerWeights {
    pub pre_attn_res: AttnResNormPair,
    pub attn: AttentionWeights,
    pub pre_mlp_res: AttnResNormPair,
    pub mlp: MlpWeights,
}

pub struct Kimi31Weights {
    pub cfg: Kimi31Config,
    pub rank: Rank,
    pub embed_tokens: CudaSlice<u16>,       // [V_local, H] BF16
    pub layers: Vec<LayerWeights>,
    pub output_res: AttnResNormPair,
    pub lm_head: LinearWeight,              // [V_local, H]
}

impl Kimi31Weights {
    /// Load rank-local weights from the O_DIRECT NVMe stage cache (when warm) or fall back to
    /// reading the full checkpoint / pre-shipped per-rank shard directory.
    pub fn load(pack: &Kimi31Pack, dev: &Arc<CudaDevice>, rank: Rank) -> Result<Self> {
        let st_weights = crate::boot_report::Stage::begin("weights");
        let cfg = pack.cfg.clone();
        if let Ok(Some(cached)) = super::stage::try_load(&pack.dir, &cfg, dev, &rank) {
            st_weights.ok();
            return Ok(cached);
        }
        let h = cfg.hidden_size;

        // 1. Vocab-sharded embeddings
        let embed_tokens = load_bf16_rows(
            pack,
            dev,
            "language_model.model.embed_tokens.weight",
            rank.v0,
            rank.v1,
            h,
        )?;

        // 2. Layers 0..93 with live boot progress bar + periodic UMA page-cache eviction
        let prog = crate::boot_report::Progress::new(
            format!("loading kimi31 rank {}/{}", rank.rank, rank.world),
            cfg.num_hidden_layers as u64,
            crate::boot_report::Unit::Items("layers"),
        );
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("language_model.model.layers.{l}");
            let pre_attn_res = load_attnres_pair(
                pack,
                dev,
                &format!("{p}.self_attention_res_norm.weight"),
                &format!("{p}.self_attention_res_proj.weight"),
                &format!("{p}.input_layernorm.weight"),
            )?;
            let pre_mlp_res = load_attnres_pair(
                pack,
                dev,
                &format!("{p}.mlp_res_norm.weight"),
                &format!("{p}.mlp_res_proj.weight"),
                &format!("{p}.post_attention_layernorm.weight"),
            )?;

            let attn = if cfg.is_kda(l) {
                AttentionWeights::Kda(load_kda_layer(pack, dev, &format!("{p}.self_attn"), &rank, h)?)
            } else {
                AttentionWeights::Dsa(load_dsa_layer(pack, dev, &format!("{p}.self_attn"), &rank, &cfg)?)
            };

            let mlp = if !cfg.is_moe(l) {
                MlpWeights::Dense(DenseMlpWeights {
                    gate_proj: load_linear(pack, dev, &format!("{p}.mlp.gate_proj"), Some((rank.d0, rank.d1)), None)?,
                    up_proj: load_linear(pack, dev, &format!("{p}.mlp.up_proj"), Some((rank.d0, rank.d1)), None)?,
                    down_proj: load_linear(pack, dev, &format!("{p}.mlp.down_proj"), None, Some((rank.d0, rank.d1)))?,
                })
            } else {
                MlpWeights::LatentMoe(load_latent_moe_layer(
                    pack,
                    dev,
                    &format!("{p}.block_sparse_moe"),
                    &rank,
                    &cfg,
                )?)
            };

            layers.push(LayerWeights {
                pre_attn_res,
                attn,
                pre_mlp_res,
                mlp,
            });
            prog.add(1);
            if (l + 1) % 8 == 0 {
                pack.evict_cache();
            }
        }
        prog.finish();

        // 3. Final Block AttnRes + output norm + vocab-sharded lm_head
        let output_res = load_attnres_pair(
            pack,
            dev,
            "language_model.model.output_attn_res_norm.weight",
            "language_model.model.output_attn_res_proj.weight",
            "language_model.model.norm.weight",
        )?;
        let lm_head = load_linear(pack, dev, "language_model.lm_head", Some((rank.v0, rank.v1)), None)?;

        // Drop page-cache pages and trim CUDA pool + host heap so UMA MemAvailable stays maximal!
        pack.evict_cache();
        crate::uma_mem::trim(dev);
        st_weights.ok();

        let weights = Self {
            cfg,
            rank,
            embed_tokens,
            layers,
            output_res,
            lm_head,
        };
        super::stage::save(&pack.dir, dev, &weights);
        Ok(weights)
    }
}

fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn load_bf16_vec(pack: &Kimi31Pack, dev: &Arc<CudaDevice>, name: &str) -> Result<CudaSlice<u16>> {
    let raw = pack.read_raw(name)?;
    Ok(dev.htod_sync_copy(&bytes_to_u16(&raw))?)
}

fn load_f32_slice(pack: &Kimi31Pack, dev: &Arc<CudaDevice>, name: &str, start: usize, end: usize) -> Result<CudaSlice<f32>> {
    let vals = pack.read_f32(name)?;
    let slice = if vals.len() == end - start {
        &vals[..]
    } else {
        ensure!(end <= vals.len(), "{name}: slice {start}..{end} > len {}", vals.len());
        &vals[start..end]
    };
    Ok(dev.htod_sync_copy(slice)?)
}

fn load_bf16_rows(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<CudaSlice<u16>> {
    let ti = pack.info(name)?;
    let rows_on_disk = ti.shape[0];
    let want_rows = r1 - r0;
    let raw = if rows_on_disk == want_rows {
        // Pre-sliced in shipped rank shard!
        pack.read_raw(name)?
    } else {
        let row_bytes = (cols * 2) as u64;
        pack.read_raw_range(name, (r0 as u64) * row_bytes, want_rows * cols * 2)?
    };
    Ok(dev.htod_sync_copy(&bytes_to_u16(&raw))?)
}

fn load_bf16_cols(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    name: &str,
    c0: usize,
    c1: usize,
) -> Result<CudaSlice<u16>> {
    let ti = pack.info(name)?;
    ensure!(ti.shape.len() == 2, "{name}: expected 2D BF16 tensor, got {:?}", ti.shape);
    let rows = ti.shape[0];
    let disk_cols = ti.shape[1];
    let want_cols = c1 - c0;
    let data_u16 = if disk_cols == want_cols {
        bytes_to_u16(&pack.read_raw(name)?)
    } else {
        ensure!(c1 <= disk_cols, "{name}: col slice {c0}..{c1} > disk_cols {disk_cols}");
        let full = bytes_to_u16(&pack.read_raw(name)?);
        let mut sliced = Vec::with_capacity(rows * want_cols);
        for r in 0..rows {
            let base = r * disk_cols;
            sliced.extend_from_slice(&full[base + c0..base + c1]);
        }
        sliced
    };
    Ok(dev.htod_sync_copy(&data_u16)?)
}

fn load_attnres_pair(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    res_norm_key: &str,
    res_proj_key: &str,
    out_norm_key: &str,
) -> Result<AttnResNormPair> {
    let rn = pack.read_f32(res_norm_key)?;
    let rp = pack.read_f32(res_proj_key)?;
    ensure!(rn.len() == rp.len(), "AttnRes norm/proj len mismatch: {} vs {}", rn.len(), rp.len());
    let folded: Vec<f32> = rn.iter().zip(rp.iter()).map(|(&a, &b)| a * b).collect();
    let score_w = dev.htod_sync_copy(&folded)?;
    let out_norm = load_bf16_vec(pack, dev, out_norm_key)?;
    Ok(AttnResNormPair { score_w, out_norm })
}

/// Load a linear projection (EXL3 MCG/MUL1 or BF16), optionally slicing `out` (`row_range`) or `in` (`col_range`).
/// Handles BOTH full unsharded checkpoints AND pre-sliced shipped rank shards automatically!
fn load_linear(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    prefix: &str,
    row_range: Option<(usize, usize)>,
    col_range: Option<(usize, usize)>,
) -> Result<LinearWeight> {
    match pack.linear_storage(prefix)? {
        LinearStorage::Exl3 { codebook, bits } => {
            let tr_key = format!("{prefix}.trellis");
            let suh_key = format!("{prefix}.suh");
            let svh_key = format!("{prefix}.svh");
            let ti = pack.info(&tr_key)?;
            // ExLlamaV3 trellis layout: [kb = K/16, nb = N/16, 16*bits] int16
            let disk_k = ti.shape[0] * 16;
            let disk_n = ti.shape[1] * 16;
            let words_u16 = ti.shape[2];
            let words_u32 = words_u16 / 2;

            let (c0, c1) = col_range.unwrap_or((0, disk_k));
            let (r0, r1) = row_range.unwrap_or((0, disk_n));
            let want_k = c1 - c0;
            let want_n = r1 - r0;

            let (tr_u32, suh_u16, svh_u16) = if disk_k == want_k && disk_n == want_n {
                // Whole tensor or pre-sliced on disk!
                let tr = bytes_to_u32(&pack.read_raw(&tr_key)?);
                let suh = bytes_to_u16(&pack.read_raw(&suh_key)?);
                let svh = bytes_to_u16(&pack.read_raw(&svh_key)?);
                (tr, suh, svh)
            } else {
                ensure!(c0 % 128 == 0 && c1 % 128 == 0 && r0 % 128 == 0 && r1 % 128 == 0,
                    "{prefix}: EXL3 slice must be 128-aligned (got cols {c0}..{c1}, rows {r0}..{r1})");
                let kb0 = c0 / 16;
                let kb1 = c1 / 16;
                let nb0 = r0 / 16;
                let nb1 = r1 / 16;
                let disk_nb = disk_n / 16;
                let tile_bytes = (words_u16 * 2) as u64;
                let tr_u32 = if nb0 == 0 && nb1 == disk_nb {
                    // Contiguous K-slice (e.g. o_proj, shared_down): ONE single bulk read!
                    let off = ((kb0 * disk_nb) as u64) * tile_bytes;
                    let len = (kb1 - kb0) * disk_nb * (tile_bytes as usize);
                    bytes_to_u32(&pack.read_raw_range(&tr_key, off, len)?)
                } else {
                    // Bulk read the kb0..kb1 band once and slice N-tiles in RAM (avoids 448 tiny preads on head!)
                    let off = ((kb0 * disk_nb) as u64) * tile_bytes;
                    let band_len = (kb1 - kb0) * disk_nb * (tile_bytes as usize);
                    let raw_all = pack.read_raw_range(&tr_key, off, band_len)?;
                    let row_bytes = disk_nb * (tile_bytes as usize);
                    let slice_off = nb0 * (tile_bytes as usize);
                    let slice_len = (nb1 - nb0) * (tile_bytes as usize);
                    let mut v = Vec::with_capacity((kb1 - kb0) * (nb1 - nb0) * words_u32);
                    for kb_rel in 0..(kb1 - kb0) {
                        let start = kb_rel * row_bytes + slice_off;
                        v.extend_from_slice(&bytes_to_u32(&raw_all[start..start + slice_len]));
                    }
                    v
                };
                let suh_raw = pack.read_raw_range(&suh_key, (c0 * 2) as u64, want_k * 2)?;
                let svh_raw = pack.read_raw_range(&svh_key, (r0 * 2) as u64, want_n * 2)?;
                (tr_u32, bytes_to_u16(&suh_raw), bytes_to_u16(&svh_raw))
            };

            Ok(LinearWeight::Exl3 {
                trellis: dev.htod_sync_copy(&tr_u32)?,
                suh: dev.htod_sync_copy(&suh_u16)?,
                svh: dev.htod_sync_copy(&svh_u16)?,
                in_features: want_k,
                out_features: want_n,
                bits,
                codebook,
            })
        }
        LinearStorage::Bf16 => {
            let w_key = format!("{prefix}.weight");
            let ti = pack.info(&w_key)?;
            ensure!(ti.shape.len() == 2, "{w_key}: expected 2D BF16 weight, got {:?}", ti.shape);
            let disk_n = ti.shape[0];
            let disk_k = ti.shape[1];
            let (r0, r1) = row_range.unwrap_or((0, disk_n));
            let (c0, c1) = col_range.unwrap_or((0, disk_k));
            let want_n = r1 - r0;
            let want_k = c1 - c0;

            let data_u16 = if disk_n == want_n && disk_k == want_k {
                bytes_to_u16(&pack.read_raw(&w_key)?)
            } else if disk_k == want_k {
                let row_bytes = (disk_k * 2) as u64;
                bytes_to_u16(&pack.read_raw_range(&w_key, (r0 as u64) * row_bytes, want_n * disk_k * 2)?)
            } else {
                // Column slice (row-major [N, K])
                let full = bytes_to_u16(&pack.read_raw(&w_key)?);
                let mut sliced = Vec::with_capacity(want_n * want_k);
                for r in r0..r1 {
                    let base = r * disk_k;
                    sliced.extend_from_slice(&full[base + c0..base + c1]);
                }
                sliced
            };
            Ok(LinearWeight::Bf16 {
                weight: dev.htod_sync_copy(&data_u16)?,
                in_features: want_k,
                out_features: want_n,
            })
        }
        LinearStorage::Mxfp4 => bail!("load_linear({prefix}): MXFP4 is supported only for routed MoE experts"),
    }
}

fn load_kda_layer(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    p: &str,
    rank: &Rank,
    _h: usize,
) -> Result<KdaLayerWeights> {
    let c0 = rank.h0 * 128;
    let c1 = rank.h1 * 128;
    Ok(KdaLayerWeights {
        q_proj: load_linear(pack, dev, &format!("{p}.q_proj"), Some((c0, c1)), None)?,
        k_proj: load_linear(pack, dev, &format!("{p}.k_proj"), Some((c0, c1)), None)?,
        v_proj: load_linear(pack, dev, &format!("{p}.v_proj"), Some((c0, c1)), None)?,
        g_proj: load_linear(pack, dev, &format!("{p}.g_proj"), Some((c0, c1)), None)?,
        f_a_proj: load_linear(pack, dev, &format!("{p}.f_a_proj"), None, None)?,
        f_b_proj: load_linear(pack, dev, &format!("{p}.f_b_proj"), Some((c0, c1)), None)?,
        b_proj: load_linear(pack, dev, &format!("{p}.b_proj"), Some((rank.h0, rank.h1)), None)?,
        o_proj: load_linear(pack, dev, &format!("{p}.o_proj"), None, Some((c0, c1)))?,
        q_conv1d: load_f32_slice(pack, dev, &format!("{p}.q_conv1d.weight"), c0 * 4, c1 * 4)?,
        k_conv1d: load_f32_slice(pack, dev, &format!("{p}.k_conv1d.weight"), c0 * 4, c1 * 4)?,
        v_conv1d: load_f32_slice(pack, dev, &format!("{p}.v_conv1d.weight"), c0 * 4, c1 * 4)?,
        a_log: load_f32_slice(pack, dev, &format!("{p}.A_log"), rank.h0, rank.h1)?,
        dt_bias: load_f32_slice(pack, dev, &format!("{p}.dt_bias"), c0, c1)?,
        o_norm: load_f32_slice(pack, dev, &format!("{p}.o_norm.weight"), 0, 128)?,
    })
}

fn load_dsa_layer(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    p: &str,
    rank: &Rank,
    cfg: &Kimi31Config,
) -> Result<DsaLayerWeights> {
    let h_local = rank.local_heads();
    let qb0 = rank.h0 * cfg.qk_head_dim();
    let qb1 = rank.h1 * cfg.qk_head_dim();
    let g0 = rank.h0 * cfg.v_head_dim;
    let g1 = rank.h1 * cfg.v_head_dim;

    // Extract W_uk [H_local, 128, 512] and W_uv [H_local, 128, 512] from kv_b_proj.weight [H*256, 512] BF16
    let kvb_key = format!("{p}.kv_b_proj.weight");
    let kvb_ti = pack.info(&kvb_key)?;
    let kvb_rows_disk = kvb_ti.shape[0];
    let want_rows = h_local * 256;
    let kvb_raw = if kvb_rows_disk == want_rows {
        pack.read_raw(&kvb_key)?
    } else {
        let row_bytes = (512 * 2) as u64;
        pack.read_raw_range(&kvb_key, (rank.h0 * 256) as u64 * row_bytes, want_rows * 512 * 2)?
    };
    let kvb_u16 = bytes_to_u16(&kvb_raw);
    let mut w_uk_host = Vec::with_capacity(h_local * 128 * 512);
    let mut w_uv_host = Vec::with_capacity(h_local * 128 * 512);
    for h in 0..h_local {
        let base = h * 256 * 512;
        w_uk_host.extend_from_slice(&kvb_u16[base..base + 128 * 512]);
        w_uv_host.extend_from_slice(&kvb_u16[base + 128 * 512..base + 256 * 512]);
    }

    Ok(DsaLayerWeights {
        q_a_proj: load_linear(pack, dev, &format!("{p}.q_a_proj"), None, None)?,
        q_a_norm: load_bf16_vec(pack, dev, &format!("{p}.q_a_layernorm.weight"))?,
        q_b_proj: load_linear(pack, dev, &format!("{p}.q_b_proj"), Some((qb0, qb1)), None)?,
        kv_a_proj: load_linear(pack, dev, &format!("{p}.kv_a_proj_with_mqa"), None, None)?,
        kv_a_norm: load_bf16_vec(pack, dev, &format!("{p}.kv_a_layernorm.weight"))?,
        w_uk: dev.htod_sync_copy(&w_uk_host)?,
        w_uv: dev.htod_sync_copy(&w_uv_host)?,
        g_proj: load_linear(pack, dev, &format!("{p}.g_proj"), Some((g0, g1)), None)?,
        o_proj: load_linear(pack, dev, &format!("{p}.o_proj"), None, Some((g0, g1)))?,
        idx_wq_b: load_linear(pack, dev, &format!("{p}.indexer.wq_b"), None, None)?,
        idx_wk: load_linear(pack, dev, &format!("{p}.indexer.wk"), None, None)?,
        idx_weights_proj: load_linear(pack, dev, &format!("{p}.indexer.weights_proj"), None, None)?,
        idx_k_norm_w: load_bf16_vec(pack, dev, &format!("{p}.indexer.k_norm.weight"))?,
        idx_k_norm_b: load_bf16_vec(pack, dev, &format!("{p}.indexer.k_norm.bias"))?,
    })
}

fn load_latent_moe_layer(
    pack: &Kimi31Pack,
    dev: &Arc<CudaDevice>,
    p: &str,
    rank: &Rank,
    cfg: &Kimi31Config,
) -> Result<LatentMoeWeights> {
    // K-shard BOTH router `gate.weight` [896, H/world] AND `routed_expert_down_proj` [3584, H/world]
    // along columns `[ru0, ru1)` (7168 / {1,2,4,8} = {7168,3584,1792,896}, always 128-aligned!):
    // saves 2.58 GiB GPU RAM + 2.58 GB/step DRAM reads per rank at TP=8 with ONE fused BF16 AllReduce!
    // Also N-slice `routed_expert_up_proj` [H/world, 3584] saving another 1.55 GiB/rank.
    let ru_local = cfg.hidden_size / rank.world;
    let ru0 = rank.rank * ru_local;
    let ru1 = ru0 + ru_local;
    let gate_w = load_bf16_cols(pack, dev, &format!("{p}.gate.weight"), ru0, ru1)?;
    let gate_bias = load_f32_slice(pack, dev, &format!("{p}.gate.e_score_correction_bias"), 0, cfg.num_experts)?;
    let routed_down = load_linear(pack, dev, &format!("{p}.routed_expert_down_proj"), None, Some((ru0, ru1)))?;
    let routed_norm = load_bf16_vec(pack, dev, &format!("{p}.routed_expert_norm.weight"))?;
    let routed_up = load_linear(pack, dev, &format!("{p}.routed_expert_up_proj"), Some((ru0, ru1)), None)?;
    let shared_gate = load_linear(pack, dev, &format!("{p}.shared_experts.gate_proj"), Some((rank.s0, rank.s1)), None)?;
    let shared_up = load_linear(pack, dev, &format!("{p}.shared_experts.up_proj"), Some((rank.s0, rank.s1)), None)?;
    let shared_down = load_linear(pack, dev, &format!("{p}.shared_experts.down_proj"), None, Some((rank.s0, rank.s1)))?;

    let probe_e0 = format!("{p}.experts.{}.w1", rank.e0);
    let experts = match pack.linear_storage(&probe_e0).with_context(|| format!("expert bank {probe_e0}"))? {
        LinearStorage::Exl3 { codebook, bits } => {
            let n_loc = rank.local_experts();
            let load_exl3_bank = |wname: &str| -> Result<(
                CudaSlice<u32>,
                CudaSlice<u16>,
                CudaSlice<u16>,
                CudaSlice<u64>,
                CudaSlice<u64>,
                CudaSlice<u64>,
            )> {
                let mut tr_host: Vec<u32> = Vec::new();
                let mut suh_host: Vec<u16> = Vec::new();
                let mut svh_host: Vec<u16> = Vec::new();
                let mut tr_off = Vec::with_capacity(n_loc);
                let mut suh_off = Vec::with_capacity(n_loc);
                let mut svh_off = Vec::with_capacity(n_loc);
                for e in rank.e0..rank.e1 {
                    let ep = format!("{p}.experts.{e}.{wname}");
                    tr_off.push(tr_host.len());
                    tr_host.extend_from_slice(&bytes_to_u32(&pack.read_raw(&format!("{ep}.trellis"))?));
                    suh_off.push(suh_host.len());
                    suh_host.extend_from_slice(&bytes_to_u16(&pack.read_raw(&format!("{ep}.suh"))?));
                    svh_off.push(svh_host.len());
                    svh_host.extend_from_slice(&bytes_to_u16(&pack.read_raw(&format!("{ep}.svh"))?));
                }
                let tr_slab = dev.htod_sync_copy(&tr_host)?;
                let suh_slab = dev.htod_sync_copy(&suh_host)?;
                let svh_slab = dev.htod_sync_copy(&svh_host)?;
                let tr_base = dp(&tr_slab);
                let suh_base = dp(&suh_slab);
                let svh_base = dp(&svh_slab);
                let tr_ptrs: Vec<u64> = tr_off.iter().map(|&o| tr_base + (o as u64) * 4).collect();
                let suh_ptrs: Vec<u64> = suh_off.iter().map(|&o| suh_base + (o as u64) * 2).collect();
                let svh_ptrs: Vec<u64> = svh_off.iter().map(|&o| svh_base + (o as u64) * 2).collect();
                Ok((
                    tr_slab,
                    suh_slab,
                    svh_slab,
                    dev.htod_sync_copy(&tr_ptrs)?,
                    dev.htod_sync_copy(&suh_ptrs)?,
                    dev.htod_sync_copy(&svh_ptrs)?,
                ))
            };
            let (_w1_tr_slab, _w1_suh_slab, _w1_svh_slab, w1_tr_ptrs, w1_suh_ptrs, w1_svh_ptrs) =
                load_exl3_bank("w1")?;
            let (_w3_tr_slab, _w3_suh_slab, _w3_svh_slab, w3_tr_ptrs, w3_suh_ptrs, w3_svh_ptrs) =
                load_exl3_bank("w3")?;
            let (_w2_tr_slab, _w2_suh_slab, _w2_svh_slab, w2_tr_ptrs, w2_suh_ptrs, w2_svh_ptrs) =
                load_exl3_bank("w2")?;
            RoutedExpertsBank::Exl3 {
                codebook,
                bits,
                _w1_tr_slab,
                _w1_suh_slab,
                _w1_svh_slab,
                _w3_tr_slab,
                _w3_suh_slab,
                _w3_svh_slab,
                _w2_tr_slab,
                _w2_suh_slab,
                _w2_svh_slab,
                w1_tr_ptrs,
                w1_suh_ptrs,
                w1_svh_ptrs,
                w3_tr_ptrs,
                w3_suh_ptrs,
                w3_svh_ptrs,
                w2_tr_ptrs,
                w2_suh_ptrs,
                w2_svh_ptrs,
            }
        }
        LinearStorage::Mxfp4 => {
            let n_loc = rank.local_experts();
            let load_mxfp4_bank = |wname: &str| -> Result<(
                CudaSlice<u8>,
                CudaSlice<u8>,
                CudaSlice<u64>,
                CudaSlice<u64>,
            )> {
                let mut p_host: Vec<u8> = Vec::new();
                let mut s_host: Vec<u8> = Vec::new();
                let mut p_off = Vec::with_capacity(n_loc);
                let mut s_off = Vec::with_capacity(n_loc);
                for e in rank.e0..rank.e1 {
                    let ep = format!("{p}.experts.{e}.{wname}");
                    p_off.push(p_host.len());
                    p_host.extend_from_slice(&pack.read_raw(&format!("{ep}.weight_packed"))?);
                    s_off.push(s_host.len());
                    s_host.extend_from_slice(&pack.read_raw(&format!("{ep}.weight_scale"))?);
                }
                let p_slab = dev.htod_sync_copy(&p_host)?;
                let s_slab = dev.htod_sync_copy(&s_host)?;
                let p_base = dp(&p_slab);
                let s_base = dp(&s_slab);
                let p_ptrs: Vec<u64> = p_off.iter().map(|&o| p_base + o as u64).collect();
                let s_ptrs: Vec<u64> = s_off.iter().map(|&o| s_base + o as u64).collect();
                Ok((p_slab, s_slab, dev.htod_sync_copy(&p_ptrs)?, dev.htod_sync_copy(&s_ptrs)?))
            };
            let (_w1_p_slab, _w1_s_slab, w1_p_ptrs, w1_s_ptrs) = load_mxfp4_bank("w1")?;
            let (_w3_p_slab, _w3_s_slab, w3_p_ptrs, w3_s_ptrs) = load_mxfp4_bank("w3")?;
            let (_w2_p_slab, _w2_s_slab, w2_p_ptrs, w2_s_ptrs) = load_mxfp4_bank("w2")?;
            RoutedExpertsBank::Mxfp4 {
                _w1_p_slab,
                _w1_s_slab,
                _w3_p_slab,
                _w3_s_slab,
                _w2_p_slab,
                _w2_s_slab,
                w1_p_ptrs,
                w1_s_ptrs,
                w3_p_ptrs,
                w3_s_ptrs,
                w2_p_ptrs,
                w2_s_ptrs,
            }
        }
        LinearStorage::Bf16 => bail!("BF16 routed experts not supported in Kimi-K3.1"),
    };

    Ok(LatentMoeWeights {
        gate_w,
        gate_in_local: ru_local,
        gate_bias,
        routed_down,
        routed_norm,
        routed_up,
        shared_gate,
        shared_up,
        shared_down,
        experts,
    })
}
