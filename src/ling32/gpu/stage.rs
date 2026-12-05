//! Ling-3.2 post-repack O_DIRECT flat-binary NVMe stage cache adapter (backed by `crate::stage_cache`).
//!
//! Caches all rank-local GPU-ready tensors of `ModelWeights` (including repacked MXFP8/NVFP4/B32
//! fragments, fused 5-proj KDA, paired gate|up SwiGLU tiles, absorbed MLA `w_uk`/`w_uv`, Layer-42
//! MTP weights, and on-load `lm_head_mx8` / `lm_head_err` / `lm_head_nv4`) so warm reboots skip
//! all safetensors reading and CPU repacking with 100% byte-identical GPU weights.

use super::weights::{
    AttnWeights, KdaQkvfg, KdaWeights, LayerWeights, LinearWeight, MlaWeights, MlpWeights, ModelWeights,
    MtpWeights, Nv4LmHead, RoutedExpertsWeight, SwigluPairWeight,
};
use crate::ling32::config::Ling32Config;
use crate::ling32::tp::shard::Rank;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0=Mx8, 1=Fp8B128, 2=Bf16
    n: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct SwigluMeta {
    kind: u8, // 0=Mx8, 1=Fp8B128
    ni: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct RoutedMeta {
    kind: u8, // 0=Nv4, 1=Fp8B128Ep
    e0: usize,
    e1: usize,
    ni: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
enum KdaQkvfgMeta {
    FusedMx8 { kda_c: usize, k: usize },
    Separate { q: LinMeta, k: LinMeta, v: LinMeta, f: LinMeta, g: LinMeta },
}

#[derive(Serialize, Deserialize, Debug)]
struct KdaMeta {
    qkvfg: KdaQkvfgMeta,
    o_proj: LinMeta,
    b_proj: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct MlaMeta {
    q_proj: LinMeta,
    kv_a_proj: LinMeta,
    g_proj: Option<LinMeta>,
    dense: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
enum AttnMeta {
    Kda(KdaMeta),
    Mla(MlaMeta),
}

#[derive(Serialize, Deserialize, Debug)]
enum MlpMeta {
    Dense {
        gu: SwigluMeta,
        down: LinMeta,
        swiglu_limit_bits: u32,
    },
    Moe {
        routed: RoutedMeta,
        shared: Option<(SwigluMeta, LinMeta)>,
        expert_limit_bits: u32,
        shared_limit_bits: u32,
    },
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    attn: AttnMeta,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct MtpMeta {
    eh_proj: LinMeta,
    eh_proj_mx8: Option<LinMeta>,
    attn: MlaMeta,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct Nv4HeadMeta {
    gs_bits: u32,
    n: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct Ling32StageMeta {
    n_layers: usize,
    hidden_size: usize,
    device_bytes: u64,
    lm_head: LinMeta,
    lm_head_mx8: Option<LinMeta>,
    has_lm_head_err: bool,
    lm_head_nv4: Option<Nv4HeadMeta>,
    layers: Vec<LayerMeta>,
    mtp: Option<MtpMeta>,
}

fn rank_words(rank: &Rank) -> [u64; 12] {
    [
        rank.world as u64,
        rank.rank as u64,
        rank.h0 as u64,
        rank.nh as u64,
        rank.d0 as u64,
        rank.d1 as u64,
        rank.c0 as u64,
        rank.c1 as u64,
        rank.v0 as u64,
        rank.vn as u64,
        rank.e0 as u64,
        rank.e1 as u64,
    ]
}

fn plan_lin(l: &LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match l {
        LinearWeight::Mx8 { w, s, n, k } => {
            lens.push(w.len());
            lens.push(s.len());
            LinMeta { kind: 0, n: *n, k: *k }
        }
        LinearWeight::Fp8B128 { w, s, n, k } => {
            lens.push(w.len());
            lens.push(s.len() * 4);
            LinMeta { kind: 1, n: *n, k: *k }
        }
        LinearWeight::Bf16 { w, n, k } => {
            lens.push(w.len() * 2);
            LinMeta { kind: 2, n: *n, k: *k }
        }
    }
}

fn write_lin(wr: &mut StageWriter, dev: &Arc<CudaDevice>, l: &LinearWeight) -> Result<()> {
    match l {
        LinearWeight::Mx8 { w, s, .. } => {
            wr.write_slice(dev, w)?;
            wr.write_slice(dev, s)
        }
        LinearWeight::Fp8B128 { w, s, .. } => {
            wr.write_slice(dev, w)?;
            wr.write_slice(dev, s)
        }
        LinearWeight::Bf16 { w, .. } => wr.write_slice(dev, w),
    }
}

fn read_lin(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &LinMeta) -> Result<LinearWeight> {
    match m.kind {
        0 => Ok(LinearWeight::Mx8 { w: rd.next_slice::<u8>(dev)?, s: rd.next_slice::<u8>(dev)?, n: m.n, k: m.k }),
        1 => Ok(LinearWeight::Fp8B128 { w: rd.next_slice::<u8>(dev)?, s: rd.next_slice::<f32>(dev)?, n: m.n, k: m.k }),
        2 => Ok(LinearWeight::Bf16 { w: rd.next_slice::<u16>(dev)?, n: m.n, k: m.k }),
        other => bail!("ling32 stage_cache: unknown linear kind {other}"),
    }
}

fn plan_swiglu(g: &SwigluPairWeight, lens: &mut Vec<usize>) -> SwigluMeta {
    match g {
        SwigluPairWeight::Mx8 { w13, s13, ni, k } => {
            lens.push(w13.len());
            lens.push(s13.len());
            SwigluMeta { kind: 0, ni: *ni, k: *k }
        }
        SwigluPairWeight::Fp8B128 { w13, sg, su, ni, k } => {
            lens.push(w13.len());
            lens.push(sg.len() * 4);
            lens.push(su.len() * 4);
            SwigluMeta { kind: 1, ni: *ni, k: *k }
        }
    }
}

fn write_swiglu(wr: &mut StageWriter, dev: &Arc<CudaDevice>, g: &SwigluPairWeight) -> Result<()> {
    match g {
        SwigluPairWeight::Mx8 { w13, s13, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, s13)
        }
        SwigluPairWeight::Fp8B128 { w13, sg, su, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, sg)?;
            wr.write_slice(dev, su)
        }
    }
}

fn read_swiglu(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &SwigluMeta) -> Result<SwigluPairWeight> {
    match m.kind {
        0 => Ok(SwigluPairWeight::Mx8 { w13: rd.next_slice::<u8>(dev)?, s13: rd.next_slice::<u8>(dev)?, ni: m.ni, k: m.k }),
        1 => Ok(SwigluPairWeight::Fp8B128 {
            w13: rd.next_slice::<u8>(dev)?,
            sg: rd.next_slice::<f32>(dev)?,
            su: rd.next_slice::<f32>(dev)?,
            ni: m.ni,
            k: m.k,
        }),
        other => bail!("ling32 stage_cache: unknown swiglu kind {other}"),
    }
}

fn plan_mla(m: &MlaWeights, lens: &mut Vec<usize>) -> MlaMeta {
    let q_proj = plan_lin(&m.q_proj, lens);
    let kv_a_proj = plan_lin(&m.kv_a_proj, lens);
    lens.push(m.kv_a_norm.len() * 2);
    lens.push(m.w_uk.len() * 2);
    lens.push(m.w_uv.len() * 2);
    let g_proj = m.g_proj.as_ref().map(|g| plan_lin(g, lens));
    let dense = plan_lin(&m.dense, lens);
    MlaMeta { q_proj, kv_a_proj, g_proj, dense }
}

fn write_mla(wr: &mut StageWriter, dev: &Arc<CudaDevice>, m: &MlaWeights) -> Result<()> {
    write_lin(wr, dev, &m.q_proj)?;
    write_lin(wr, dev, &m.kv_a_proj)?;
    wr.write_slice(dev, &m.kv_a_norm)?;
    wr.write_slice(dev, &m.w_uk)?;
    wr.write_slice(dev, &m.w_uv)?;
    if let Some(g) = &m.g_proj {
        write_lin(wr, dev, g)?;
    }
    write_lin(wr, dev, &m.dense)
}

fn read_mla(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &MlaMeta) -> Result<MlaWeights> {
    let q_proj = read_lin(rd, dev, &m.q_proj)?;
    let kv_a_proj = read_lin(rd, dev, &m.kv_a_proj)?;
    let kv_a_norm = rd.next_slice::<u16>(dev)?;
    let w_uk = rd.next_slice::<u16>(dev)?;
    let w_uv = rd.next_slice::<u16>(dev)?;
    let g_proj = match &m.g_proj {
        Some(g) => Some(read_lin(rd, dev, g)?),
        None => None,
    };
    let dense = read_lin(rd, dev, &m.dense)?;
    Ok(MlaWeights { q_proj, kv_a_proj, kv_a_norm, w_uk, w_uv, g_proj, dense })
}

fn plan_mlp(m: &MlpWeights, lens: &mut Vec<usize>) -> MlpMeta {
    match m {
        MlpWeights::Dense { gu, down, swiglu_limit } => MlpMeta::Dense {
            gu: plan_swiglu(gu, lens),
            down: plan_lin(down, lens),
            swiglu_limit_bits: swiglu_limit.to_bits(),
        },
        MlpWeights::Moe { router_w, expert_bias, routed, shared, expert_limit, shared_limit } => {
            lens.push(router_w.len() * 2);
            lens.push(expert_bias.len() * 4);
            let rm = match routed {
                RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, ni, k } => {
                    lens.push(w13.len());
                    lens.push(s13.len());
                    lens.push(gs13.len() * 4);
                    lens.push(w2.len());
                    lens.push(s2.len());
                    lens.push(gs2.len() * 4);
                    RoutedMeta { kind: 0, e0: 0, e1: 0, ni: *ni, k: *k }
                }
                RoutedExpertsWeight::Fp8B128Ep { w13, sg, su, w2, s2, e0, e1, ni, k } => {
                    lens.push(w13.len());
                    lens.push(sg.len() * 4);
                    lens.push(su.len() * 4);
                    lens.push(w2.len());
                    lens.push(s2.len() * 4);
                    RoutedMeta { kind: 1, e0: *e0, e1: *e1, ni: *ni, k: *k }
                }
            };
            let sm = shared.as_ref().map(|(gu, dn)| (plan_swiglu(gu, lens), plan_lin(dn, lens)));
            MlpMeta::Moe {
                routed: rm,
                shared: sm,
                expert_limit_bits: expert_limit.to_bits(),
                shared_limit_bits: shared_limit.to_bits(),
            }
        }
    }
}

fn write_mlp(wr: &mut StageWriter, dev: &Arc<CudaDevice>, m: &MlpWeights) -> Result<()> {
    match m {
        MlpWeights::Dense { gu, down, .. } => {
            write_swiglu(wr, dev, gu)?;
            write_lin(wr, dev, down)
        }
        MlpWeights::Moe { router_w, expert_bias, routed, shared, .. } => {
            wr.write_slice(dev, router_w)?;
            wr.write_slice(dev, expert_bias)?;
            match routed {
                RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, .. } => {
                    wr.write_slice(dev, w13)?;
                    wr.write_slice(dev, s13)?;
                    wr.write_slice(dev, gs13)?;
                    wr.write_slice(dev, w2)?;
                    wr.write_slice(dev, s2)?;
                    wr.write_slice(dev, gs2)?;
                }
                RoutedExpertsWeight::Fp8B128Ep { w13, sg, su, w2, s2, .. } => {
                    wr.write_slice(dev, w13)?;
                    wr.write_slice(dev, sg)?;
                    wr.write_slice(dev, su)?;
                    wr.write_slice(dev, w2)?;
                    wr.write_slice(dev, s2)?;
                }
            }
            if let Some((gu, dn)) = shared {
                write_swiglu(wr, dev, gu)?;
                write_lin(wr, dev, dn)?;
            }
            Ok(())
        }
    }
}

fn read_mlp(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &MlpMeta) -> Result<MlpWeights> {
    match m {
        MlpMeta::Dense { gu, down, swiglu_limit_bits } => Ok(MlpWeights::Dense {
            gu: read_swiglu(rd, dev, gu)?,
            down: read_lin(rd, dev, down)?,
            swiglu_limit: f32::from_bits(*swiglu_limit_bits),
        }),
        MlpMeta::Moe { routed, shared, expert_limit_bits, shared_limit_bits } => {
            let router_w = rd.next_slice::<u16>(dev)?;
            let expert_bias = rd.next_slice::<f32>(dev)?;
            let rw = match routed.kind {
                0 => RoutedExpertsWeight::Nv4 {
                    w13: rd.next_slice::<u8>(dev)?,
                    s13: rd.next_slice::<u8>(dev)?,
                    gs13: rd.next_slice::<f32>(dev)?,
                    w2: rd.next_slice::<u8>(dev)?,
                    s2: rd.next_slice::<u8>(dev)?,
                    gs2: rd.next_slice::<f32>(dev)?,
                    ni: routed.ni,
                    k: routed.k,
                },
                1 => RoutedExpertsWeight::Fp8B128Ep {
                    w13: rd.next_slice::<u8>(dev)?,
                    sg: rd.next_slice::<f32>(dev)?,
                    su: rd.next_slice::<f32>(dev)?,
                    w2: rd.next_slice::<u8>(dev)?,
                    s2: rd.next_slice::<f32>(dev)?,
                    e0: routed.e0,
                    e1: routed.e1,
                    ni: routed.ni,
                    k: routed.k,
                },
                other => bail!("ling32 stage_cache: unknown routed kind {other}"),
            };
            let sh = match shared {
                Some((gu, dn)) => Some((read_swiglu(rd, dev, gu)?, read_lin(rd, dev, dn)?)),
                None => None,
            };
            Ok(MlpWeights::Moe {
                router_w,
                expert_bias,
                routed: rw,
                shared: sh,
                expert_limit: f32::from_bits(*expert_limit_bits),
                shared_limit: f32::from_bits(*shared_limit_bits),
            })
        }
    }
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &Ling32Config,
    rank: &Rank,
    has_mtp: bool,
) -> Result<Option<ModelWeights>> {
    if stage_cache::mode() != StageMode::Auto {
        return Ok(None);
    }
    let tag = format!("v1-mtp{}", has_mtp as u8);
    let fp = stage_cache::compute_fingerprint(dir, "ling32", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("ling32", rank.world, rank.rank, &fp);
    let t0 = std::time::Instant::now();
    let Some((meta, mut rd)) = StageReader::open::<Ling32StageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    if meta.n_layers != cfg.num_hidden_layers || meta.hidden_size != cfg.hidden_size || meta.mtp.is_some() != has_mtp {
        return Ok(None);
    }
    let embed = rd.next_slice::<u16>(dev)?;
    let norm = rd.next_slice::<u16>(dev)?;
    let lm_head = read_lin(&mut rd, dev, &meta.lm_head)?;
    let lm_head_mx8 = match &meta.lm_head_mx8 {
        Some(m) => Some(read_lin(&mut rd, dev, m)?),
        None => None,
    };
    let lm_head_err = if meta.has_lm_head_err { Some(rd.next_slice::<f32>(dev)?) } else { None };
    let lm_head_nv4 = match &meta.lm_head_nv4 {
        Some(nm) => Some(Nv4LmHead {
            w: rd.next_slice::<u8>(dev)?,
            s: rd.next_slice::<u8>(dev)?,
            gs: f32::from_bits(nm.gs_bits),
            n: nm.n,
            k: nm.k,
        }),
        None => None,
    };
    let mut layers = Vec::with_capacity(meta.n_layers);
    for lm in &meta.layers {
        let input_norm = rd.next_slice::<u16>(dev)?;
        let post_attn_norm = rd.next_slice::<u16>(dev)?;
        let attn = match &lm.attn {
            AttnMeta::Kda(km) => {
                let qkvfg = match &km.qkvfg {
                    KdaQkvfgMeta::FusedMx8 { kda_c, k } => KdaQkvfg::FusedMx8 {
                        w: rd.next_slice::<u8>(dev)?,
                        s: rd.next_slice::<u8>(dev)?,
                        kda_c: *kda_c,
                        k: *k,
                    },
                    KdaQkvfgMeta::Separate { q, k, v, f, g } => KdaQkvfg::Separate {
                        q_proj: read_lin(&mut rd, dev, q)?,
                        k_proj: read_lin(&mut rd, dev, k)?,
                        v_proj: read_lin(&mut rd, dev, v)?,
                        f_proj: read_lin(&mut rd, dev, f)?,
                        g_proj: read_lin(&mut rd, dev, g)?,
                    },
                };
                let o_proj = read_lin(&mut rd, dev, &km.o_proj)?;
                let b_proj = read_lin(&mut rd, dev, &km.b_proj)?;
                let q_conv1d = rd.next_slice::<u16>(dev)?;
                let k_conv1d = rd.next_slice::<u16>(dev)?;
                let v_conv1d = rd.next_slice::<u16>(dev)?;
                let a_log = rd.next_slice::<f32>(dev)?;
                let dt_bias = rd.next_slice::<f32>(dev)?;
                let o_norm = rd.next_slice::<u16>(dev)?;
                AttnWeights::Kda(KdaWeights { qkvfg, o_proj, b_proj, q_conv1d, k_conv1d, v_conv1d, a_log, dt_bias, o_norm })
            }
            AttnMeta::Mla(mm) => AttnWeights::Mla(read_mla(&mut rd, dev, mm)?),
        };
        let mlp = read_mlp(&mut rd, dev, &lm.mlp)?;
        layers.push(LayerWeights { input_norm, post_attn_norm, attn, mlp });
    }
    let mtp = match &meta.mtp {
        Some(mm) => {
            let enorm = rd.next_slice::<u16>(dev)?;
            let hnorm = rd.next_slice::<u16>(dev)?;
            let eh_proj = read_lin(&mut rd, dev, &mm.eh_proj)?;
            let eh_proj_mx8 = match &mm.eh_proj_mx8 {
                Some(em) => Some(read_lin(&mut rd, dev, em)?),
                None => None,
            };
            let input_norm = rd.next_slice::<u16>(dev)?;
            let post_attn_norm = rd.next_slice::<u16>(dev)?;
            let final_norm = rd.next_slice::<u16>(dev)?;
            let attn = read_mla(&mut rd, dev, &mm.attn)?;
            let mlp = read_mlp(&mut rd, dev, &mm.mlp)?;
            Some(MtpWeights { enorm, hnorm, eh_proj, eh_proj_mx8, input_norm, post_attn_norm, final_norm, attn, mlp })
        }
        None => None,
    };
    let bytes = rd.total_payload_bytes;
    let direct = rd.used_direct;
    rd.finish()?;
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    crate::boot_report::notice(&format!(
        "Ling-3.2 stage cache HIT (rank {}/{}, {:.2} GB in {:.2}s, {:.2} GB/s, O_DIRECT={direct})",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        dt,
        (bytes as f64 / 1e9) / dt,
    ));
    Ok(Some(ModelWeights {
        embed,
        norm,
        lm_head,
        lm_head_mx8,
        lm_head_err,
        lm_head_nv4,
        layers,
        mtp,
        device_bytes: meta.device_bytes,
    }))
}

pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &Ling32Config,
    rank: &Rank,
    mw: &ModelWeights,
) -> Result<()> {
    let m = stage_cache::mode();
    if m == StageMode::Off {
        return Ok(());
    }
    let tag = format!("v1-mtp{}", mw.mtp.is_some() as u8);
    let fp = stage_cache::compute_fingerprint(dir, "ling32", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("ling32", rank.world, rank.rank, &fp);
    if m == StageMode::Auto && path.is_file() {
        return Ok(());
    }
    let mut lens = Vec::with_capacity(mw.layers.len() * 28 + 32);
    lens.push(mw.embed.len() * 2);
    lens.push(mw.norm.len() * 2);
    let lm_head = plan_lin(&mw.lm_head, &mut lens);
    let lm_head_mx8 = mw.lm_head_mx8.as_ref().map(|x| plan_lin(x, &mut lens));
    if let Some(e) = &mw.lm_head_err {
        lens.push(e.len() * 4);
    }
    let lm_head_nv4 = mw.lm_head_nv4.as_ref().map(|h| {
        lens.push(h.w.len());
        lens.push(h.s.len());
        Nv4HeadMeta { gs_bits: h.gs.to_bits(), n: h.n, k: h.k }
    });
    let mut layer_metas = Vec::with_capacity(mw.layers.len());
    for l in &mw.layers {
        lens.push(l.input_norm.len() * 2);
        lens.push(l.post_attn_norm.len() * 2);
        let attn = match &l.attn {
            AttnWeights::Kda(k) => {
                let qkvfg = match &k.qkvfg {
                    KdaQkvfg::FusedMx8 { w, s, kda_c, k } => {
                        lens.push(w.len());
                        lens.push(s.len());
                        KdaQkvfgMeta::FusedMx8 { kda_c: *kda_c, k: *k }
                    }
                    KdaQkvfg::Separate { q_proj, k_proj, v_proj, f_proj, g_proj } => KdaQkvfgMeta::Separate {
                        q: plan_lin(q_proj, &mut lens),
                        k: plan_lin(k_proj, &mut lens),
                        v: plan_lin(v_proj, &mut lens),
                        f: plan_lin(f_proj, &mut lens),
                        g: plan_lin(g_proj, &mut lens),
                    },
                };
                let o_proj = plan_lin(&k.o_proj, &mut lens);
                let b_proj = plan_lin(&k.b_proj, &mut lens);
                lens.push(k.q_conv1d.len() * 2);
                lens.push(k.k_conv1d.len() * 2);
                lens.push(k.v_conv1d.len() * 2);
                lens.push(k.a_log.len() * 4);
                lens.push(k.dt_bias.len() * 4);
                lens.push(k.o_norm.len() * 2);
                AttnMeta::Kda(KdaMeta { qkvfg, o_proj, b_proj })
            }
            AttnWeights::Mla(ml) => AttnMeta::Mla(plan_mla(ml, &mut lens)),
        };
        let mlp = plan_mlp(&l.mlp, &mut lens);
        layer_metas.push(LayerMeta { attn, mlp });
    }
    let mtp = mw.mtp.as_ref().map(|mt| {
        lens.push(mt.enorm.len() * 2);
        lens.push(mt.hnorm.len() * 2);
        let eh_proj = plan_lin(&mt.eh_proj, &mut lens);
        let eh_proj_mx8 = mt.eh_proj_mx8.as_ref().map(|x| plan_lin(x, &mut lens));
        lens.push(mt.input_norm.len() * 2);
        lens.push(mt.post_attn_norm.len() * 2);
        lens.push(mt.final_norm.len() * 2);
        let attn = plan_mla(&mt.attn, &mut lens);
        let mlp = plan_mlp(&mt.mlp, &mut lens);
        MtpMeta { eh_proj, eh_proj_mx8, attn, mlp }
    });
    let meta = Ling32StageMeta {
        n_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        device_bytes: mw.device_bytes,
        lm_head,
        lm_head_mx8,
        has_lm_head_err: mw.lm_head_err.is_some(),
        lm_head_nv4,
        layers: layer_metas,
        mtp,
    };
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, m == StageMode::Auto)? else {
        return Ok(());
    };
    let t0 = std::time::Instant::now();
    wr.write_slice(dev, &mw.embed)?;
    wr.write_slice(dev, &mw.norm)?;
    write_lin(&mut wr, dev, &mw.lm_head)?;
    if let Some(x) = &mw.lm_head_mx8 {
        write_lin(&mut wr, dev, x)?;
    }
    if let Some(e) = &mw.lm_head_err {
        wr.write_slice(dev, e)?;
    }
    if let Some(h) = &mw.lm_head_nv4 {
        wr.write_slice(dev, &h.w)?;
        wr.write_slice(dev, &h.s)?;
    }
    for l in &mw.layers {
        wr.write_slice(dev, &l.input_norm)?;
        wr.write_slice(dev, &l.post_attn_norm)?;
        match &l.attn {
            AttnWeights::Kda(k) => {
                match &k.qkvfg {
                    KdaQkvfg::FusedMx8 { w, s, .. } => {
                        wr.write_slice(dev, w)?;
                        wr.write_slice(dev, s)?;
                    }
                    KdaQkvfg::Separate { q_proj, k_proj, v_proj, f_proj, g_proj } => {
                        write_lin(&mut wr, dev, q_proj)?;
                        write_lin(&mut wr, dev, k_proj)?;
                        write_lin(&mut wr, dev, v_proj)?;
                        write_lin(&mut wr, dev, f_proj)?;
                        write_lin(&mut wr, dev, g_proj)?;
                    }
                }
                write_lin(&mut wr, dev, &k.o_proj)?;
                write_lin(&mut wr, dev, &k.b_proj)?;
                wr.write_slice(dev, &k.q_conv1d)?;
                wr.write_slice(dev, &k.k_conv1d)?;
                wr.write_slice(dev, &k.v_conv1d)?;
                wr.write_slice(dev, &k.a_log)?;
                wr.write_slice(dev, &k.dt_bias)?;
                wr.write_slice(dev, &k.o_norm)?;
            }
            AttnWeights::Mla(ml) => write_mla(&mut wr, dev, ml)?,
        }
        write_mlp(&mut wr, dev, &l.mlp)?;
    }
    if let Some(mt) = &mw.mtp {
        wr.write_slice(dev, &mt.enorm)?;
        wr.write_slice(dev, &mt.hnorm)?;
        write_lin(&mut wr, dev, &mt.eh_proj)?;
        if let Some(x) = &mt.eh_proj_mx8 {
            write_lin(&mut wr, dev, x)?;
        }
        wr.write_slice(dev, &mt.input_norm)?;
        wr.write_slice(dev, &mt.post_attn_norm)?;
        wr.write_slice(dev, &mt.final_norm)?;
        write_mla(&mut wr, dev, &mt.attn)?;
        write_mlp(&mut wr, dev, &mt.mlp)?;
    }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "Ling-3.2 stage cache saved (rank {}/{}, {:.2} GB in {:.2}s)",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
    ));
    Ok(())
}
