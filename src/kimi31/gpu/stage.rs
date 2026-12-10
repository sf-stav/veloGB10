//! Kimi-K3.1-Pro post-repack O_DIRECT flat-binary NVMe stage cache adapter (`crate::stage_cache`).
//!
//! Serializes all rank-local GPU weight slabs (`embed_tokens`, 93 layers of Block AttnRes +
//! KDA/DSA + Dense/LatentMoE contiguous expert slabs, `output_res`, and `lm_head`) into a single
//! sequential `GB10STG1` file under `<tp-cache>/stage_v1/` for ~6.6 GB/s O_DIRECT fast reboots.

use super::dp;
use super::vmm::{VmmArena, WeightBuf};
use super::weights::{
    AttentionWeights, AttnResNormPair, DenseMlpWeights, DsaLayerWeights, KdaLayerWeights,
    Kimi31Weights, LatentMoeWeights, LayerWeights, LinearWeight, MlpWeights, RoutedExpertsBank,
};
use crate::exl3::Codebook;
use crate::kimi31::config::{Kimi31Config, KimiBf16PackMode, KimiHeadDtype};
use crate::kimi31::tp::shard::Rank;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0 = Exl3, 1 = Bf16, 2 = Nvfp4, 3 = Bf12
    in_features: usize,
    out_features: usize,
    bits: usize,
    codebook: u8, // 0 = Mul1, 1 = Mcg
    #[serde(default)]
    gs: f32,
    #[serde(default)]
    eb: u32,
}

#[derive(Serialize, Deserialize, Debug)]
enum AttnMeta {
    Kda {
        q_proj: LinMeta,
        k_proj: LinMeta,
        v_proj: LinMeta,
        g_proj: LinMeta,
        f_a_proj: LinMeta,
        f_b_proj: LinMeta,
        b_proj: LinMeta,
        o_proj: LinMeta,
    },
    Dsa {
        q_a_proj: LinMeta,
        q_b_proj: LinMeta,
        kv_a_proj: LinMeta,
        g_proj: LinMeta,
        o_proj: LinMeta,
        idx_wq_b: LinMeta,
        idx_wk: LinMeta,
        idx_weights_proj: LinMeta,
    },
}

#[derive(Serialize, Deserialize, Debug)]
enum RoutedBankMeta {
    Exl3 {
        codebook: u8,
        bits: usize,
        w1_tr_offs: Vec<u64>,
        w1_suh_offs: Vec<u64>,
        w1_svh_offs: Vec<u64>,
        w3_tr_offs: Vec<u64>,
        w3_suh_offs: Vec<u64>,
        w3_svh_offs: Vec<u64>,
        w2_tr_offs: Vec<u64>,
        w2_suh_offs: Vec<u64>,
        w2_svh_offs: Vec<u64>,
    },
    Mxfp4 {
        w1_p_offs: Vec<u64>,
        w1_s_offs: Vec<u64>,
        w3_p_offs: Vec<u64>,
        w3_s_offs: Vec<u64>,
        w2_p_offs: Vec<u64>,
        w2_s_offs: Vec<u64>,
    },
    Tfq5 {
        i_local: usize,
        e0: usize,
        e1: usize,
    },
}

#[derive(Serialize, Deserialize, Debug)]
enum MlpMeta {
    Dense {
        gate_proj: LinMeta,
        up_proj: LinMeta,
        down_proj: LinMeta,
    },
    LatentMoe {
        gate_w: LinMeta,
        gate_in_local: usize,
        routed_down: LinMeta,
        routed_up: LinMeta,
        shared_gate: LinMeta,
        shared_up: LinMeta,
        shared_down: LinMeta,
        experts: RoutedBankMeta,
    },
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    attn: AttnMeta,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct Kimi31StageMeta {
    n_layers: usize,
    hidden_size: usize,
    #[serde(default)]
    has_tfq5_luts: bool,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
}

fn cb_to_u8(cb: Codebook) -> u8 {
    match cb {
        Codebook::Mul1 => 0,
        Codebook::Mcg => 1,
    }
}

fn u8_to_cb(v: u8) -> Result<Codebook> {
    match v {
        0 => Ok(Codebook::Mul1),
        1 => Ok(Codebook::Mcg),
        other => bail!("kimi31 stage_cache: unknown codebook tag {other}"),
    }
}

fn rank_words(rank: &Rank) -> [u64; 14] {
    [
        rank.world as u64,
        rank.rank as u64,
        rank.h0 as u64,
        rank.h1 as u64,
        rank.e0 as u64,
        rank.e1 as u64,
        rank.mi0 as u64,
        rank.mi1 as u64,
        rank.d0 as u64,
        rank.d1 as u64,
        rank.s0 as u64,
        rank.s1 as u64,
        rank.v0 as u64,
        rank.v1 as u64,
    ]
}

fn stage_tag(cfg: &Kimi31Config, bf16_pack: KimiBf16PackMode, head_dtype: KimiHeadDtype) -> String {
    format!(
        "kimi31-v3-tpmoe-{}-L{}-{}-{}",
        cfg.pack_format.label(),
        cfg.num_hidden_layers,
        bf16_pack.label(),
        head_dtype.label(),
    )
}

fn plan_lin(l: &LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match l {
        LinearWeight::Exl3 {
            trellis,
            suh,
            svh,
            in_features,
            out_features,
            bits,
            codebook,
        } => {
            lens.push(trellis.len() * 4);
            lens.push(suh.len() * 2);
            lens.push(svh.len() * 2);
            LinMeta {
                kind: 0,
                in_features: *in_features,
                out_features: *out_features,
                bits: *bits,
                codebook: cb_to_u8(*codebook),
                gs: 0.0,
                eb: 0,
            }
        }
        LinearWeight::Bf16 {
            weight,
            in_features,
            out_features,
        } => {
            lens.push(weight.len() * 2);
            LinMeta {
                kind: 1,
                in_features: *in_features,
                out_features: *out_features,
                bits: 0,
                codebook: 0,
                gs: 0.0,
                eb: 0,
            }
        }
        LinearWeight::Nvfp4 {
            w,
            s,
            gs,
            in_features,
            out_features,
        } => {
            lens.push(w.len());
            lens.push(s.len());
            LinMeta {
                kind: 2,
                in_features: *in_features,
                out_features: *out_features,
                bits: 4,
                codebook: 0,
                gs: *gs,
                eb: 0,
            }
        }
        LinearWeight::Bf12 {
            w12,
            esc_off,
            esc_kv,
            eb,
            in_features,
            out_features,
        } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            LinMeta {
                kind: 3,
                in_features: *in_features,
                out_features: *out_features,
                bits: 12,
                codebook: 0,
                gs: 0.0,
                eb: *eb,
            }
        }
    }
}

fn write_lin(wr: &mut StageWriter, dev: &Arc<CudaDevice>, l: &LinearWeight) -> Result<()> {
    match l {
        LinearWeight::Exl3 { trellis, suh, svh, .. } => {
            wr.write_slice(dev, trellis)?;
            wr.write_slice(dev, suh)?;
            wr.write_slice(dev, svh)
        }
        LinearWeight::Bf16 { weight, .. } => wr.write_slice(dev, weight),
        LinearWeight::Nvfp4 { w, s, .. } => {
            w.write_stage(wr, dev)?;
            wr.write_slice(dev, s)
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            w12.write_stage(wr, dev)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
    }
}

fn read_lin(rd: &mut StageReader, dev: &Arc<CudaDevice>, vmm: Option<&Arc<VmmArena>>, m: &LinMeta) -> Result<LinearWeight> {
    match m.kind {
        0 => Ok(LinearWeight::Exl3 {
            trellis: rd.next_slice::<u32>(dev)?,
            suh: rd.next_slice::<u16>(dev)?,
            svh: rd.next_slice::<u16>(dev)?,
            in_features: m.in_features,
            out_features: m.out_features,
            bits: m.bits,
            codebook: u8_to_cb(m.codebook)?,
        }),
        1 => Ok(LinearWeight::Bf16 {
            weight: rd.next_slice::<u16>(dev)?,
            in_features: m.in_features,
            out_features: m.out_features,
        }),
        2 => Ok(LinearWeight::Nvfp4 {
            w: WeightBuf::from_stage(rd, dev, vmm)?,
            s: rd.next_slice::<u8>(dev)?,
            gs: m.gs,
            in_features: m.in_features,
            out_features: m.out_features,
        }),
        3 => Ok(LinearWeight::Bf12 {
            w12: WeightBuf::from_stage(rd, dev, vmm)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            in_features: m.in_features,
            out_features: m.out_features,
        }),
        other => bail!("kimi31 stage_cache: unknown linear kind {other}"),
    }
}

fn plan_pair(p: &AttnResNormPair, lens: &mut Vec<usize>) {
    lens.push(p.score_w.len() * 4);
    lens.push(p.out_norm.len() * 2);
}

fn write_pair(wr: &mut StageWriter, dev: &Arc<CudaDevice>, p: &AttnResNormPair) -> Result<()> {
    wr.write_slice(dev, &p.score_w)?;
    wr.write_slice(dev, &p.out_norm)
}

fn read_pair(rd: &mut StageReader, dev: &Arc<CudaDevice>) -> Result<AttnResNormPair> {
    Ok(AttnResNormPair {
        score_w: rd.next_slice::<f32>(dev)?,
        out_norm: rd.next_slice::<u16>(dev)?,
    })
}

fn rel_offs(dev: &Arc<CudaDevice>, slab_base: u64, ptrs: &CudaSlice<u64>) -> Result<Vec<u64>> {
    let host = dev.dtoh_sync_copy(ptrs)?;
    Ok(host.into_iter().map(|p| p.saturating_sub(slab_base)).collect())
}

fn rebuild_ptrs(dev: &Arc<CudaDevice>, slab_base: u64, offs: &[u64]) -> Result<CudaSlice<u64>> {
    let ptrs: Vec<u64> = offs.iter().map(|&o| slab_base + o).collect();
    Ok(dev.htod_sync_copy(&ptrs)?)
}

/// Attempt to load rank-local `Kimi31Weights` from the O_DIRECT flat binary NVMe stage cache.
/// Returns `Ok(None)` on miss, `--stage-cache off`, or any corruption (clean fallback to pack load).
pub fn try_load(
    dir: &Path,
    cfg: &Kimi31Config,
    dev: &Arc<CudaDevice>,
    rank: &Rank,
    bf16_pack: KimiBf16PackMode,
    head_dtype: KimiHeadDtype,
) -> Result<Option<Kimi31Weights>> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off {
        return Ok(None);
    }
    let fp = stage_cache::compute_fingerprint(
        dir,
        "kimi31",
        &rank_words(rank),
        &stage_tag(cfg, bf16_pack, head_dtype),
    );
    let path = stage_cache::stage_path("kimi31", rank.world, rank.rank, &fp);
    if !path.is_file() {
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    let (meta, mut rd) = match StageReader::open::<Kimi31StageMeta>(&path, &fp) {
        Ok(Some(v)) => v,
        Ok(None) => return Ok(None),
        Err(e) => {
            crate::boot_report::warn(&format!("kimi31 stage_cache read error ({e:#}); falling back to pack"));
            return Ok(None);
        }
    };
    if meta.n_layers != cfg.num_hidden_layers || meta.hidden_size != cfg.hidden_size {
        return Ok(None);
    }

    let vmm = VmmArena::new(dev).ok();
    let (tfq5_lut_fp16, tfq5_lut_e4m3) = if meta.has_tfq5_luts {
        (Some(rd.next_slice::<u16>(dev)?), Some(rd.next_slice::<u8>(dev)?))
    } else {
        (None, None)
    };
    let embed_tokens = WeightBuf::from_stage(&mut rd, dev, vmm.as_ref())?;
    let mut layers = Vec::with_capacity(meta.n_layers);
    for lm in &meta.layers {
        let pre_attn_res = read_pair(&mut rd, dev)?;
        let pre_mlp_res = read_pair(&mut rd, dev)?;
        let attn = match &lm.attn {
            AttnMeta::Kda {
                q_proj,
                k_proj,
                v_proj,
                g_proj,
                f_a_proj,
                f_b_proj,
                b_proj,
                o_proj,
            } => AttentionWeights::Kda(KdaLayerWeights {
                q_proj: read_lin(&mut rd, dev, vmm.as_ref(), q_proj)?,
                k_proj: read_lin(&mut rd, dev, vmm.as_ref(), k_proj)?,
                v_proj: read_lin(&mut rd, dev, vmm.as_ref(), v_proj)?,
                g_proj: read_lin(&mut rd, dev, vmm.as_ref(), g_proj)?,
                f_a_proj: read_lin(&mut rd, dev, vmm.as_ref(), f_a_proj)?,
                f_b_proj: read_lin(&mut rd, dev, vmm.as_ref(), f_b_proj)?,
                b_proj: read_lin(&mut rd, dev, vmm.as_ref(), b_proj)?,
                o_proj: read_lin(&mut rd, dev, vmm.as_ref(), o_proj)?,
                q_conv1d: rd.next_slice::<f32>(dev)?,
                k_conv1d: rd.next_slice::<f32>(dev)?,
                v_conv1d: rd.next_slice::<f32>(dev)?,
                a_log: rd.next_slice::<f32>(dev)?,
                dt_bias: rd.next_slice::<f32>(dev)?,
                o_norm: rd.next_slice::<f32>(dev)?,
            }),
            AttnMeta::Dsa {
                q_a_proj,
                q_b_proj,
                kv_a_proj,
                g_proj,
                o_proj,
                idx_wq_b,
                idx_wk,
                idx_weights_proj,
            } => AttentionWeights::Dsa(DsaLayerWeights {
                q_a_proj: read_lin(&mut rd, dev, vmm.as_ref(), q_a_proj)?,
                q_a_norm: rd.next_slice::<u16>(dev)?,
                q_b_proj: read_lin(&mut rd, dev, vmm.as_ref(), q_b_proj)?,
                kv_a_proj: read_lin(&mut rd, dev, vmm.as_ref(), kv_a_proj)?,
                kv_a_norm: rd.next_slice::<u16>(dev)?,
                w_uk: rd.next_slice::<u16>(dev)?,
                w_uv: rd.next_slice::<u16>(dev)?,
                g_proj: read_lin(&mut rd, dev, vmm.as_ref(), g_proj)?,
                o_proj: read_lin(&mut rd, dev, vmm.as_ref(), o_proj)?,
                idx_wq_b: read_lin(&mut rd, dev, vmm.as_ref(), idx_wq_b)?,
                idx_wk: read_lin(&mut rd, dev, vmm.as_ref(), idx_wk)?,
                idx_weights_proj: read_lin(&mut rd, dev, vmm.as_ref(), idx_weights_proj)?,
                idx_k_norm_w: rd.next_slice::<u16>(dev)?,
                idx_k_norm_b: rd.next_slice::<u16>(dev)?,
            }),
        };
        let mlp = match &lm.mlp {
            MlpMeta::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } => MlpWeights::Dense(DenseMlpWeights {
                gate_proj: read_lin(&mut rd, dev, vmm.as_ref(), gate_proj)?,
                up_proj: read_lin(&mut rd, dev, vmm.as_ref(), up_proj)?,
                down_proj: read_lin(&mut rd, dev, vmm.as_ref(), down_proj)?,
            }),
            MlpMeta::LatentMoe {
                gate_w,
                gate_in_local,
                routed_down,
                routed_up,
                shared_gate,
                shared_up,
                shared_down,
                experts,
            } => {
                let gate_w = read_lin(&mut rd, dev, vmm.as_ref(), gate_w)?;
                let gate_bias = rd.next_slice::<f32>(dev)?;
                let routed_down = read_lin(&mut rd, dev, vmm.as_ref(), routed_down)?;
                let routed_norm = rd.next_slice::<u16>(dev)?;
                let routed_up = read_lin(&mut rd, dev, vmm.as_ref(), routed_up)?;
                let shared_gate = read_lin(&mut rd, dev, vmm.as_ref(), shared_gate)?;
                let shared_up = read_lin(&mut rd, dev, vmm.as_ref(), shared_up)?;
                let shared_down = read_lin(&mut rd, dev, vmm.as_ref(), shared_down)?;
                let experts = match experts {
                    RoutedBankMeta::Exl3 {
                        codebook,
                        bits,
                        w1_tr_offs,
                        w1_suh_offs,
                        w1_svh_offs,
                        w3_tr_offs,
                        w3_suh_offs,
                        w3_svh_offs,
                        w2_tr_offs,
                        w2_suh_offs,
                        w2_svh_offs,
                    } => {
                        let _w1_tr_slab = rd.next_slice::<u32>(dev)?;
                        let _w1_suh_slab = rd.next_slice::<u16>(dev)?;
                        let _w1_svh_slab = rd.next_slice::<u16>(dev)?;
                        let _w3_tr_slab = rd.next_slice::<u32>(dev)?;
                        let _w3_suh_slab = rd.next_slice::<u16>(dev)?;
                        let _w3_svh_slab = rd.next_slice::<u16>(dev)?;
                        let _w2_tr_slab = rd.next_slice::<u32>(dev)?;
                        let _w2_suh_slab = rd.next_slice::<u16>(dev)?;
                        let _w2_svh_slab = rd.next_slice::<u16>(dev)?;
                        let w1_tr_ptrs = rebuild_ptrs(dev, dp(&_w1_tr_slab), w1_tr_offs)?;
                        let w1_suh_ptrs = rebuild_ptrs(dev, dp(&_w1_suh_slab), w1_suh_offs)?;
                        let w1_svh_ptrs = rebuild_ptrs(dev, dp(&_w1_svh_slab), w1_svh_offs)?;
                        let w3_tr_ptrs = rebuild_ptrs(dev, dp(&_w3_tr_slab), w3_tr_offs)?;
                        let w3_suh_ptrs = rebuild_ptrs(dev, dp(&_w3_suh_slab), w3_suh_offs)?;
                        let w3_svh_ptrs = rebuild_ptrs(dev, dp(&_w3_svh_slab), w3_svh_offs)?;
                        let w2_tr_ptrs = rebuild_ptrs(dev, dp(&_w2_tr_slab), w2_tr_offs)?;
                        let w2_suh_ptrs = rebuild_ptrs(dev, dp(&_w2_suh_slab), w2_suh_offs)?;
                        let w2_svh_ptrs = rebuild_ptrs(dev, dp(&_w2_svh_slab), w2_svh_offs)?;
                        RoutedExpertsBank::Exl3 {
                            codebook: u8_to_cb(*codebook)?,
                            bits: *bits,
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
                    RoutedBankMeta::Mxfp4 {
                        w1_p_offs,
                        w1_s_offs,
                        w3_p_offs,
                        w3_s_offs,
                        w2_p_offs,
                        w2_s_offs,
                    } => {
                        let _w1_p_slab = rd.next_slice::<u8>(dev)?;
                        let _w1_s_slab = rd.next_slice::<u8>(dev)?;
                        let _w3_p_slab = rd.next_slice::<u8>(dev)?;
                        let _w3_s_slab = rd.next_slice::<u8>(dev)?;
                        let _w2_p_slab = rd.next_slice::<u8>(dev)?;
                        let _w2_s_slab = rd.next_slice::<u8>(dev)?;
                        let w1_p_ptrs = rebuild_ptrs(dev, dp(&_w1_p_slab), w1_p_offs)?;
                        let w1_s_ptrs = rebuild_ptrs(dev, dp(&_w1_s_slab), w1_s_offs)?;
                        let w3_p_ptrs = rebuild_ptrs(dev, dp(&_w3_p_slab), w3_p_offs)?;
                        let w3_s_ptrs = rebuild_ptrs(dev, dp(&_w3_s_slab), w3_s_offs)?;
                        let w2_p_ptrs = rebuild_ptrs(dev, dp(&_w2_p_slab), w2_p_offs)?;
                        let w2_s_ptrs = rebuild_ptrs(dev, dp(&_w2_s_slab), w2_s_offs)?;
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
                    RoutedBankMeta::Tfq5 { i_local, e0, e1 } => RoutedExpertsBank::Tfq5 {
                        i_local: *i_local,
                        e0: *e0,
                        e1: *e1,
                        w1_w_slab: WeightBuf::from_stage(&mut rd, dev, vmm.as_ref())?,
                        w1_word_offs: rd.next_slice::<u64>(dev)?,
                        w1_rx2: rd.next_slice::<u8>(dev)?,
                        w1_scales: rd.next_slice::<u16>(dev)?,
                        w1_su: rd.next_slice::<u16>(dev)?,
                        w1_sv: rd.next_slice::<u16>(dev)?,
                        w3_w_slab: WeightBuf::from_stage(&mut rd, dev, vmm.as_ref())?,
                        w3_word_offs: rd.next_slice::<u64>(dev)?,
                        w3_rx2: rd.next_slice::<u8>(dev)?,
                        w3_scales: rd.next_slice::<u16>(dev)?,
                        w3_su: rd.next_slice::<u16>(dev)?,
                        w3_sv: rd.next_slice::<u16>(dev)?,
                        w2_w_slab: WeightBuf::from_stage(&mut rd, dev, vmm.as_ref())?,
                        w2_word_offs: rd.next_slice::<u64>(dev)?,
                        w2_rx2: rd.next_slice::<u8>(dev)?,
                        w2_scales: rd.next_slice::<u16>(dev)?,
                        w2_su: rd.next_slice::<u16>(dev)?,
                        w2_sv: rd.next_slice::<u16>(dev)?,
                    },
                };
                MlpWeights::LatentMoe(LatentMoeWeights {
                    gate_w,
                    gate_in_local: *gate_in_local,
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
        };
        layers.push(LayerWeights {
            pre_attn_res,
            attn,
            pre_mlp_res,
            mlp,
        });
    }
    let output_res = read_pair(&mut rd, dev)?;
    let lm_head = read_lin(&mut rd, dev, vmm.as_ref(), &meta.lm_head)?;
    let total_bytes = rd.total_payload_bytes;
    rd.finish()?;
    let dt = t0.elapsed().as_secs_f64();
    crate::uma_mem::trim(dev);
    let vmm_msg = vmm
        .as_ref()
        .map(|a| {
            let (u, m) = a.stats_bytes();
            format!(", vmm_2m={:.2}/{:.2} GiB", u as f64 / (1u64 << 30) as f64, m as f64 / (1u64 << 30) as f64)
        })
        .unwrap_or_default();
    crate::boot_report::notice(&format!(
        "kimi31 stage_cache HIT rank {}/{}: {:.2} GiB in {:.2}s ({:.2} GB/s O_DIRECT{vmm_msg})",
        rank.rank,
        rank.world,
        total_bytes as f64 / (1u64 << 30) as f64,
        dt,
        if dt > 1e-6 { total_bytes as f64 / 1e9 / dt } else { 0.0 },
    ));
    Ok(Some(Kimi31Weights {
        cfg: cfg.clone(),
        rank: rank.clone(),
        bf16_pack,
        head_dtype,
        tfq5_lut_fp16,
        tfq5_lut_e4m3,
        embed_tokens,
        layers,
        output_res,
        lm_head,
    }))
}

/// Write rank-local `Kimi31Weights` to the O_DIRECT flat binary NVMe stage cache when enabled
/// and NVMe has >= 25 GiB headroom. Non-fatal on any I/O or headroom skip.
pub fn save(dir: &Path, dev: &Arc<CudaDevice>, w: &Kimi31Weights) {
    let mode = stage_cache::mode();
    if mode == StageMode::Off {
        return;
    }
    let fp = stage_cache::compute_fingerprint(
        dir,
        "kimi31",
        &rank_words(&w.rank),
        &stage_tag(&w.cfg, w.bf16_pack, w.head_dtype),
    );
    let path = stage_cache::stage_path("kimi31", w.rank.world, w.rank.rank, &fp);
    if mode == StageMode::Auto && path.is_file() {
        return;
    }

    let res: Result<()> = (|| {
        let mut lens: Vec<usize> = Vec::with_capacity(w.layers.len() * 40 + 12);
        let has_tfq5_luts = w.tfq5_lut_fp16.is_some() && w.tfq5_lut_e4m3.is_some();
        if let (Some(l16), Some(l8)) = (&w.tfq5_lut_fp16, &w.tfq5_lut_e4m3) {
            lens.push(l16.len() * 2);
            lens.push(l8.len());
        }
        lens.push(w.embed_tokens.len() * 2);
        let mut layer_metas = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            plan_pair(&l.pre_attn_res, &mut lens);
            plan_pair(&l.pre_mlp_res, &mut lens);
            let attn = match &l.attn {
                AttentionWeights::Kda(k) => {
                    let q_proj = plan_lin(&k.q_proj, &mut lens);
                    let k_proj = plan_lin(&k.k_proj, &mut lens);
                    let v_proj = plan_lin(&k.v_proj, &mut lens);
                    let g_proj = plan_lin(&k.g_proj, &mut lens);
                    let f_a_proj = plan_lin(&k.f_a_proj, &mut lens);
                    let f_b_proj = plan_lin(&k.f_b_proj, &mut lens);
                    let b_proj = plan_lin(&k.b_proj, &mut lens);
                    let o_proj = plan_lin(&k.o_proj, &mut lens);
                    lens.push(k.q_conv1d.len() * 4);
                    lens.push(k.k_conv1d.len() * 4);
                    lens.push(k.v_conv1d.len() * 4);
                    lens.push(k.a_log.len() * 4);
                    lens.push(k.dt_bias.len() * 4);
                    lens.push(k.o_norm.len() * 4);
                    AttnMeta::Kda {
                        q_proj,
                        k_proj,
                        v_proj,
                        g_proj,
                        f_a_proj,
                        f_b_proj,
                        b_proj,
                        o_proj,
                    }
                }
                AttentionWeights::Dsa(d) => {
                    let q_a_proj = plan_lin(&d.q_a_proj, &mut lens);
                    lens.push(d.q_a_norm.len() * 2);
                    let q_b_proj = plan_lin(&d.q_b_proj, &mut lens);
                    let kv_a_proj = plan_lin(&d.kv_a_proj, &mut lens);
                    lens.push(d.kv_a_norm.len() * 2);
                    lens.push(d.w_uk.len() * 2);
                    lens.push(d.w_uv.len() * 2);
                    let g_proj = plan_lin(&d.g_proj, &mut lens);
                    let o_proj = plan_lin(&d.o_proj, &mut lens);
                    let idx_wq_b = plan_lin(&d.idx_wq_b, &mut lens);
                    let idx_wk = plan_lin(&d.idx_wk, &mut lens);
                    let idx_weights_proj = plan_lin(&d.idx_weights_proj, &mut lens);
                    lens.push(d.idx_k_norm_w.len() * 2);
                    lens.push(d.idx_k_norm_b.len() * 2);
                    AttnMeta::Dsa {
                        q_a_proj,
                        q_b_proj,
                        kv_a_proj,
                        g_proj,
                        o_proj,
                        idx_wq_b,
                        idx_wk,
                        idx_weights_proj,
                    }
                }
            };
            let mlp = match &l.mlp {
                MlpWeights::Dense(d) => MlpMeta::Dense {
                    gate_proj: plan_lin(&d.gate_proj, &mut lens),
                    up_proj: plan_lin(&d.up_proj, &mut lens),
                    down_proj: plan_lin(&d.down_proj, &mut lens),
                },
                MlpWeights::LatentMoe(m) => {
                    let gate_w = plan_lin(&m.gate_w, &mut lens);
                    lens.push(m.gate_bias.len() * 4);
                    let routed_down = plan_lin(&m.routed_down, &mut lens);
                    lens.push(m.routed_norm.len() * 2);
                    let routed_up = plan_lin(&m.routed_up, &mut lens);
                    let shared_gate = plan_lin(&m.shared_gate, &mut lens);
                    let shared_up = plan_lin(&m.shared_up, &mut lens);
                    let shared_down = plan_lin(&m.shared_down, &mut lens);
                    let experts = match &m.experts {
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
                        } => {
                            lens.push(_w1_tr_slab.len() * 4);
                            lens.push(_w1_suh_slab.len() * 2);
                            lens.push(_w1_svh_slab.len() * 2);
                            lens.push(_w3_tr_slab.len() * 4);
                            lens.push(_w3_suh_slab.len() * 2);
                            lens.push(_w3_svh_slab.len() * 2);
                            lens.push(_w2_tr_slab.len() * 4);
                            lens.push(_w2_suh_slab.len() * 2);
                            lens.push(_w2_svh_slab.len() * 2);
                            RoutedBankMeta::Exl3 {
                                codebook: cb_to_u8(*codebook),
                                bits: *bits,
                                w1_tr_offs: rel_offs(dev, dp(_w1_tr_slab), w1_tr_ptrs)?,
                                w1_suh_offs: rel_offs(dev, dp(_w1_suh_slab), w1_suh_ptrs)?,
                                w1_svh_offs: rel_offs(dev, dp(_w1_svh_slab), w1_svh_ptrs)?,
                                w3_tr_offs: rel_offs(dev, dp(_w3_tr_slab), w3_tr_ptrs)?,
                                w3_suh_offs: rel_offs(dev, dp(_w3_suh_slab), w3_suh_ptrs)?,
                                w3_svh_offs: rel_offs(dev, dp(_w3_svh_slab), w3_svh_ptrs)?,
                                w2_tr_offs: rel_offs(dev, dp(_w2_tr_slab), w2_tr_ptrs)?,
                                w2_suh_offs: rel_offs(dev, dp(_w2_suh_slab), w2_suh_ptrs)?,
                                w2_svh_offs: rel_offs(dev, dp(_w2_svh_slab), w2_svh_ptrs)?,
                            }
                        }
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
                        } => {
                            lens.push(_w1_p_slab.len());
                            lens.push(_w1_s_slab.len());
                            lens.push(_w3_p_slab.len());
                            lens.push(_w3_s_slab.len());
                            lens.push(_w2_p_slab.len());
                            lens.push(_w2_s_slab.len());
                            RoutedBankMeta::Mxfp4 {
                                w1_p_offs: rel_offs(dev, dp(_w1_p_slab), w1_p_ptrs)?,
                                w1_s_offs: rel_offs(dev, dp(_w1_s_slab), w1_s_ptrs)?,
                                w3_p_offs: rel_offs(dev, dp(_w3_p_slab), w3_p_ptrs)?,
                                w3_s_offs: rel_offs(dev, dp(_w3_s_slab), w3_s_ptrs)?,
                                w2_p_offs: rel_offs(dev, dp(_w2_p_slab), w2_p_ptrs)?,
                                w2_s_offs: rel_offs(dev, dp(_w2_s_slab), w2_s_ptrs)?,
                            }
                        }
                        RoutedExpertsBank::Tfq5 {
                            i_local,
                            e0,
                            e1,
                            w1_w_slab,
                            w1_word_offs,
                            w1_rx2,
                            w1_scales,
                            w1_su,
                            w1_sv,
                            w3_w_slab,
                            w3_word_offs,
                            w3_rx2,
                            w3_scales,
                            w3_su,
                            w3_sv,
                            w2_w_slab,
                            w2_word_offs,
                            w2_rx2,
                            w2_scales,
                            w2_su,
                            w2_sv,
                        } => {
                            lens.push(w1_w_slab.len() * 4);
                            lens.push(w1_word_offs.len() * 8);
                            lens.push(w1_rx2.len());
                            lens.push(w1_scales.len() * 2);
                            lens.push(w1_su.len() * 2);
                            lens.push(w1_sv.len() * 2);
                            lens.push(w3_w_slab.len() * 4);
                            lens.push(w3_word_offs.len() * 8);
                            lens.push(w3_rx2.len());
                            lens.push(w3_scales.len() * 2);
                            lens.push(w3_su.len() * 2);
                            lens.push(w3_sv.len() * 2);
                            lens.push(w2_w_slab.len() * 4);
                            lens.push(w2_word_offs.len() * 8);
                            lens.push(w2_rx2.len());
                            lens.push(w2_scales.len() * 2);
                            lens.push(w2_su.len() * 2);
                            lens.push(w2_sv.len() * 2);
                            RoutedBankMeta::Tfq5 {
                                i_local: *i_local,
                                e0: *e0,
                                e1: *e1,
                            }
                        }
                    };
                    MlpMeta::LatentMoe {
                        gate_w,
                        gate_in_local: m.gate_in_local,
                        routed_down,
                        routed_up,
                        shared_gate,
                        shared_up,
                        shared_down,
                        experts,
                    }
                }
            };
            layer_metas.push(LayerMeta { attn, mlp });
        }
        plan_pair(&w.output_res, &mut lens);
        let lm_head = plan_lin(&w.lm_head, &mut lens);

        let meta = Kimi31StageMeta {
            n_layers: w.layers.len(),
            hidden_size: w.cfg.hidden_size,
            has_tfq5_luts,
            lm_head,
            layers: layer_metas,
        };
        let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, true)? else {
            return Ok(());
        };
        if let (Some(l16), Some(l8)) = (&w.tfq5_lut_fp16, &w.tfq5_lut_e4m3) {
            wr.write_slice(dev, l16)?;
            wr.write_slice(dev, l8)?;
        }
        w.embed_tokens.write_stage(&mut wr, dev)?;
        for l in &w.layers {
            write_pair(&mut wr, dev, &l.pre_attn_res)?;
            write_pair(&mut wr, dev, &l.pre_mlp_res)?;
            match &l.attn {
                AttentionWeights::Kda(k) => {
                    write_lin(&mut wr, dev, &k.q_proj)?;
                    write_lin(&mut wr, dev, &k.k_proj)?;
                    write_lin(&mut wr, dev, &k.v_proj)?;
                    write_lin(&mut wr, dev, &k.g_proj)?;
                    write_lin(&mut wr, dev, &k.f_a_proj)?;
                    write_lin(&mut wr, dev, &k.f_b_proj)?;
                    write_lin(&mut wr, dev, &k.b_proj)?;
                    write_lin(&mut wr, dev, &k.o_proj)?;
                    wr.write_slice(dev, &k.q_conv1d)?;
                    wr.write_slice(dev, &k.k_conv1d)?;
                    wr.write_slice(dev, &k.v_conv1d)?;
                    wr.write_slice(dev, &k.a_log)?;
                    wr.write_slice(dev, &k.dt_bias)?;
                    wr.write_slice(dev, &k.o_norm)?;
                }
                AttentionWeights::Dsa(d) => {
                    write_lin(&mut wr, dev, &d.q_a_proj)?;
                    wr.write_slice(dev, &d.q_a_norm)?;
                    write_lin(&mut wr, dev, &d.q_b_proj)?;
                    write_lin(&mut wr, dev, &d.kv_a_proj)?;
                    wr.write_slice(dev, &d.kv_a_norm)?;
                    wr.write_slice(dev, &d.w_uk)?;
                    wr.write_slice(dev, &d.w_uv)?;
                    write_lin(&mut wr, dev, &d.g_proj)?;
                    write_lin(&mut wr, dev, &d.o_proj)?;
                    write_lin(&mut wr, dev, &d.idx_wq_b)?;
                    write_lin(&mut wr, dev, &d.idx_wk)?;
                    write_lin(&mut wr, dev, &d.idx_weights_proj)?;
                    wr.write_slice(dev, &d.idx_k_norm_w)?;
                    wr.write_slice(dev, &d.idx_k_norm_b)?;
                }
            }
            match &l.mlp {
                MlpWeights::Dense(d) => {
                    write_lin(&mut wr, dev, &d.gate_proj)?;
                    write_lin(&mut wr, dev, &d.up_proj)?;
                    write_lin(&mut wr, dev, &d.down_proj)?;
                }
                MlpWeights::LatentMoe(m) => {
                    write_lin(&mut wr, dev, &m.gate_w)?;
                    wr.write_slice(dev, &m.gate_bias)?;
                    write_lin(&mut wr, dev, &m.routed_down)?;
                    wr.write_slice(dev, &m.routed_norm)?;
                    write_lin(&mut wr, dev, &m.routed_up)?;
                    write_lin(&mut wr, dev, &m.shared_gate)?;
                    write_lin(&mut wr, dev, &m.shared_up)?;
                    write_lin(&mut wr, dev, &m.shared_down)?;
                    match &m.experts {
                        RoutedExpertsBank::Exl3 {
                            _w1_tr_slab,
                            _w1_suh_slab,
                            _w1_svh_slab,
                            _w3_tr_slab,
                            _w3_suh_slab,
                            _w3_svh_slab,
                            _w2_tr_slab,
                            _w2_suh_slab,
                            _w2_svh_slab,
                            ..
                        } => {
                            wr.write_slice(dev, _w1_tr_slab)?;
                            wr.write_slice(dev, _w1_suh_slab)?;
                            wr.write_slice(dev, _w1_svh_slab)?;
                            wr.write_slice(dev, _w3_tr_slab)?;
                            wr.write_slice(dev, _w3_suh_slab)?;
                            wr.write_slice(dev, _w3_svh_slab)?;
                            wr.write_slice(dev, _w2_tr_slab)?;
                            wr.write_slice(dev, _w2_suh_slab)?;
                            wr.write_slice(dev, _w2_svh_slab)?;
                        }
                        RoutedExpertsBank::Mxfp4 {
                            _w1_p_slab,
                            _w1_s_slab,
                            _w3_p_slab,
                            _w3_s_slab,
                            _w2_p_slab,
                            _w2_s_slab,
                            ..
                        } => {
                            wr.write_slice(dev, _w1_p_slab)?;
                            wr.write_slice(dev, _w1_s_slab)?;
                            wr.write_slice(dev, _w3_p_slab)?;
                            wr.write_slice(dev, _w3_s_slab)?;
                            wr.write_slice(dev, _w2_p_slab)?;
                            wr.write_slice(dev, _w2_s_slab)?;
                        }
                        RoutedExpertsBank::Tfq5 {
                            w1_w_slab,
                            w1_word_offs,
                            w1_rx2,
                            w1_scales,
                            w1_su,
                            w1_sv,
                            w3_w_slab,
                            w3_word_offs,
                            w3_rx2,
                            w3_scales,
                            w3_su,
                            w3_sv,
                            w2_w_slab,
                            w2_word_offs,
                            w2_rx2,
                            w2_scales,
                            w2_su,
                            w2_sv,
                            ..
                        } => {
                            w1_w_slab.write_stage(&mut wr, dev)?;
                            wr.write_slice(dev, w1_word_offs)?;
                            wr.write_slice(dev, w1_rx2)?;
                            wr.write_slice(dev, w1_scales)?;
                            wr.write_slice(dev, w1_su)?;
                            wr.write_slice(dev, w1_sv)?;
                            w3_w_slab.write_stage(&mut wr, dev)?;
                            wr.write_slice(dev, w3_word_offs)?;
                            wr.write_slice(dev, w3_rx2)?;
                            wr.write_slice(dev, w3_scales)?;
                            wr.write_slice(dev, w3_su)?;
                            wr.write_slice(dev, w3_sv)?;
                            w2_w_slab.write_stage(&mut wr, dev)?;
                            wr.write_slice(dev, w2_word_offs)?;
                            wr.write_slice(dev, w2_rx2)?;
                            wr.write_slice(dev, w2_scales)?;
                            wr.write_slice(dev, w2_su)?;
                            wr.write_slice(dev, w2_sv)?;
                        }
                    }
                }
            }
        }
        write_pair(&mut wr, dev, &w.output_res)?;
        write_lin(&mut wr, dev, &w.lm_head)?;
        let bytes = wr.finish()?;
        crate::boot_report::notice(&format!(
            "kimi31 stage_cache SAVED rank {}/{}: {:.2} GiB -> {}",
            w.rank.rank,
            w.rank.world,
            bytes as f64 / (1u64 << 30) as f64,
            path.display()
        ));
        Ok(())
    })();
    if let Err(e) = res {
        crate::boot_report::warn(&format!("kimi31 stage_cache save skipped ({e:#})"));
    }
}
