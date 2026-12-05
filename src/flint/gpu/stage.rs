//! Flint 1.1 post-repack O_DIRECT flat-binary NVMe stage cache adapter (`crate::stage_cache`).

use super::weights::{
    AttnWeights, LayerWeights, LinearWeight, MlpWeights, ModelWeights, RoutedExpertsWeight,
    StockWeightMode, SwigluPairWeight,
};
use crate::flint::config::FlintConfig;
use crate::flint::tp::shard::Rank;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0=Nv4, 1=Bf12, 2=Bf16B32
    has_gs_tiles: bool,
    gs_bits: u32,
    eb: u32,
    n: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct SwigluMeta {
    kind: u8, // 0=Nv4, 1=Bf12, 2=Bf16B32
    gs_gate_bits: u32,
    gs_up_bits: u32,
    eb: u32,
    ni: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct RoutedMeta {
    kind: u8, // 0=Nv4, 1=Bf12, 2=Bf16B32
    e0: usize,
    e1: usize,
    ni: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
enum MlpMeta {
    Dense {
        gu: SwigluMeta,
        down: LinMeta,
    },
    Moe {
        has_bias: bool,
        shared_gu: SwigluMeta,
        shared_down: LinMeta,
        routed: RoutedMeta,
    },
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    qkv: LinMeta,
    o_proj: LinMeta,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct FlintStageMeta {
    n_layers: usize,
    hidden_size: usize,
    uses_f16_act: bool,
    device_bytes: u64,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
}

fn rank_words(rank: &Rank) -> [u64; 12] {
    [
        rank.world as u64,
        rank.rank as u64,
        rank.h0 as u64,
        rank.nh as u64,
        rank.kv0 as u64,
        rank.nkv as u64,
        rank.d0 as u64,
        rank.d1 as u64,
        rank.s0 as u64,
        rank.s1 as u64,
        rank.e0 as u64,
        rank.e1 as u64,
    ]
}

fn plan_lin(l: &LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match l {
        LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, n, k } => {
            lens.push(w.len());
            lens.push(s.len());
            if let Some(gt) = gs_tiles {
                lens.push(gt.len() * 4);
            }
            LinMeta { kind: 0, has_gs_tiles: gs_tiles.is_some(), gs_bits: gs_scalar.to_bits(), eb: 0, n: *n, k: *k }
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, n, k } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            LinMeta { kind: 1, has_gs_tiles: false, gs_bits: 0, eb: *eb, n: *n, k: *k }
        }
        LinearWeight::Bf16B32 { w16, n, k } => {
            lens.push(w16.len());
            LinMeta { kind: 2, has_gs_tiles: false, gs_bits: 0, eb: 0, n: *n, k: *k }
        }
    }
}

fn write_lin(wr: &mut StageWriter, dev: &Arc<CudaDevice>, l: &LinearWeight) -> Result<()> {
    match l {
        LinearWeight::Nv4 { w, s, gs_tiles, .. } => {
            wr.write_slice(dev, w)?;
            wr.write_slice(dev, s)?;
            if let Some(gt) = gs_tiles {
                wr.write_slice(dev, gt)?;
            }
            Ok(())
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            wr.write_slice(dev, w12)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
        LinearWeight::Bf16B32 { w16, .. } => wr.write_slice(dev, w16),
    }
}

fn read_lin(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &LinMeta) -> Result<LinearWeight> {
    match m.kind {
        0 => Ok(LinearWeight::Nv4 {
            w: rd.next_slice::<u8>(dev)?,
            s: rd.next_slice::<u8>(dev)?,
            gs_tiles: if m.has_gs_tiles { Some(rd.next_slice::<f32>(dev)?) } else { None },
            gs_scalar: f32::from_bits(m.gs_bits),
            n: m.n,
            k: m.k,
        }),
        1 => Ok(LinearWeight::Bf12 {
            w12: rd.next_slice::<u8>(dev)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            n: m.n,
            k: m.k,
        }),
        2 => Ok(LinearWeight::Bf16B32 { w16: rd.next_slice::<u8>(dev)?, n: m.n, k: m.k }),
        other => bail!("flint stage_cache: unknown linear kind {other}"),
    }
}

fn plan_swiglu(g: &SwigluPairWeight, lens: &mut Vec<usize>) -> SwigluMeta {
    match g {
        SwigluPairWeight::Nv4 { w13, s13, gs_gate, gs_up, ni, k } => {
            lens.push(w13.len());
            lens.push(s13.len());
            SwigluMeta { kind: 0, gs_gate_bits: gs_gate.to_bits(), gs_up_bits: gs_up.to_bits(), eb: 0, ni: *ni, k: *k }
        }
        SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, eb, ni, k } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            SwigluMeta { kind: 1, gs_gate_bits: 0, gs_up_bits: 0, eb: *eb, ni: *ni, k: *k }
        }
        SwigluPairWeight::Bf16B32 { w16, ni, k } => {
            lens.push(w16.len());
            SwigluMeta { kind: 2, gs_gate_bits: 0, gs_up_bits: 0, eb: 0, ni: *ni, k: *k }
        }
    }
}

fn write_swiglu(wr: &mut StageWriter, dev: &Arc<CudaDevice>, g: &SwigluPairWeight) -> Result<()> {
    match g {
        SwigluPairWeight::Nv4 { w13, s13, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, s13)
        }
        SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            wr.write_slice(dev, w12)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
        SwigluPairWeight::Bf16B32 { w16, .. } => wr.write_slice(dev, w16),
    }
}

fn read_swiglu(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &SwigluMeta) -> Result<SwigluPairWeight> {
    match m.kind {
        0 => Ok(SwigluPairWeight::Nv4 {
            w13: rd.next_slice::<u8>(dev)?,
            s13: rd.next_slice::<u8>(dev)?,
            gs_gate: f32::from_bits(m.gs_gate_bits),
            gs_up: f32::from_bits(m.gs_up_bits),
            ni: m.ni,
            k: m.k,
        }),
        1 => Ok(SwigluPairWeight::Bf12 {
            w12: rd.next_slice::<u8>(dev)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            ni: m.ni,
            k: m.k,
        }),
        2 => Ok(SwigluPairWeight::Bf16B32 { w16: rd.next_slice::<u8>(dev)?, ni: m.ni, k: m.k }),
        other => bail!("flint stage_cache: unknown swiglu kind {other}"),
    }
}

fn plan_routed(r: &RoutedExpertsWeight, lens: &mut Vec<usize>) -> RoutedMeta {
    match r {
        RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, e0, e1, ni, k } => {
            lens.push(w13.len());
            lens.push(s13.len());
            lens.push(gs13.len() * 4);
            lens.push(w2.len());
            lens.push(s2.len());
            lens.push(gs2.len() * 4);
            RoutedMeta { kind: 0, e0: *e0, e1: *e1, ni: *ni, k: *k }
        }
        RoutedExpertsWeight::Bf12 { w13, esc_off13, esc_kv13, ebs13, w2, esc_off2, esc_kv2, ebs2, e0, e1, ni, k } => {
            lens.push(w13.len());
            lens.push(esc_off13.len() * 4);
            lens.push(esc_kv13.len() * 8);
            lens.push(ebs13.len() * 4);
            lens.push(w2.len());
            lens.push(esc_off2.len() * 4);
            lens.push(esc_kv2.len() * 8);
            lens.push(ebs2.len() * 4);
            RoutedMeta { kind: 1, e0: *e0, e1: *e1, ni: *ni, k: *k }
        }
        RoutedExpertsWeight::Bf16B32 { w13, w2, e0, e1, ni, k } => {
            lens.push(w13.len());
            lens.push(w2.len());
            RoutedMeta { kind: 2, e0: *e0, e1: *e1, ni: *ni, k: *k }
        }
        RoutedExpertsWeight::Tfq5 { e0, e1, ni, k, .. } => {
            RoutedMeta { kind: 3, e0: *e0, e1: *e1, ni: *ni, k: *k }
        }
    }
}

fn write_routed(wr: &mut StageWriter, dev: &Arc<CudaDevice>, r: &RoutedExpertsWeight) -> Result<()> {
    match r {
        RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, s13)?;
            wr.write_slice(dev, gs13)?;
            wr.write_slice(dev, w2)?;
            wr.write_slice(dev, s2)?;
            wr.write_slice(dev, gs2)
        }
        RoutedExpertsWeight::Bf12 { w13, esc_off13, esc_kv13, ebs13, w2, esc_off2, esc_kv2, ebs2, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, esc_off13)?;
            wr.write_slice(dev, esc_kv13)?;
            wr.write_slice(dev, ebs13)?;
            wr.write_slice(dev, w2)?;
            wr.write_slice(dev, esc_off2)?;
            wr.write_slice(dev, esc_kv2)?;
            wr.write_slice(dev, ebs2)
        }
        RoutedExpertsWeight::Bf16B32 { w13, w2, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, w2)
        }
        RoutedExpertsWeight::Tfq5 { .. } => bail!("AsymTfq5 streams directly from .tffp5"),
    }
}

fn read_routed(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &RoutedMeta) -> Result<RoutedExpertsWeight> {
    match m.kind {
        0 => Ok(RoutedExpertsWeight::Nv4 {
            w13: rd.next_slice::<u8>(dev)?,
            s13: rd.next_slice::<u8>(dev)?,
            gs13: rd.next_slice::<f32>(dev)?,
            w2: rd.next_slice::<u8>(dev)?,
            s2: rd.next_slice::<u8>(dev)?,
            gs2: rd.next_slice::<f32>(dev)?,
            e0: m.e0,
            e1: m.e1,
            ni: m.ni,
            k: m.k,
        }),
        1 => Ok(RoutedExpertsWeight::Bf12 {
            w13: rd.next_slice::<u8>(dev)?,
            esc_off13: rd.next_slice::<i32>(dev)?,
            esc_kv13: rd.next_slice::<u64>(dev)?,
            ebs13: rd.next_slice::<u32>(dev)?,
            w2: rd.next_slice::<u8>(dev)?,
            esc_off2: rd.next_slice::<i32>(dev)?,
            esc_kv2: rd.next_slice::<u64>(dev)?,
            ebs2: rd.next_slice::<u32>(dev)?,
            e0: m.e0,
            e1: m.e1,
            ni: m.ni,
            k: m.k,
        }),
        2 => Ok(RoutedExpertsWeight::Bf16B32 {
            w13: rd.next_slice::<u8>(dev)?,
            w2: rd.next_slice::<u8>(dev)?,
            e0: m.e0,
            e1: m.e1,
            ni: m.ni,
            k: m.k,
        }),
        other => bail!("flint stage_cache: unknown routed kind {other}"),
    }
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &FlintConfig,
    rank: &Rank,
    stock_mode: StockWeightMode,
) -> Result<Option<ModelWeights>> {
    if stage_cache::mode() != StageMode::Auto {
        return Ok(None);
    }
    let tag = format!("v2-{}-{}", cfg.pack_format.label(), stock_mode.label());
    let fp = stage_cache::compute_fingerprint(dir, "flint", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("flint", rank.world, rank.rank, &fp);
    let t0 = std::time::Instant::now();
    let Some((meta, mut rd)) = StageReader::open::<FlintStageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    if meta.n_layers != cfg.num_hidden_layers || meta.hidden_size != cfg.hidden_size {
        return Ok(None);
    }
    let embed = rd.next_slice::<u16>(dev)?;
    let norm = rd.next_slice::<u16>(dev)?;
    let inv_freq = rd.next_slice::<f32>(dev)?;
    let q_to_kvh = rd.next_slice::<i32>(dev)?;
    let lm_head = read_lin(&mut rd, dev, &meta.lm_head)?;

    let mut layers = Vec::with_capacity(meta.n_layers);
    for lm in &meta.layers {
        let input_norm = rd.next_slice::<u16>(dev)?;
        let post_attn_norm = rd.next_slice::<u16>(dev)?;
        let q_norm = rd.next_slice::<u16>(dev)?;
        let k_norm = rd.next_slice::<u16>(dev)?;
        let sink = rd.next_slice::<u16>(dev)?;
        let qkv = read_lin(&mut rd, dev, &lm.qkv)?;
        let o_proj = read_lin(&mut rd, dev, &lm.o_proj)?;
        let mlp = match &lm.mlp {
            MlpMeta::Dense { gu, down } => MlpWeights::Dense {
                gu: read_swiglu(&mut rd, dev, gu)?,
                down: read_lin(&mut rd, dev, down)?,
            },
            MlpMeta::Moe { has_bias, shared_gu, shared_down, routed } => {
                let router_w = rd.next_slice::<u16>(dev)?;
                let expert_bias = if *has_bias { Some(rd.next_slice::<f32>(dev)?) } else { None };
                let sgu = read_swiglu(&mut rd, dev, shared_gu)?;
                let sdn = read_lin(&mut rd, dev, shared_down)?;
                let rt = read_routed(&mut rd, dev, routed)?;
                MlpWeights::Moe { router_w, expert_bias, shared_gu: sgu, shared_down: sdn, routed: rt }
            }
        };
        layers.push(LayerWeights {
            input_norm,
            post_attn_norm,
            attn: AttnWeights { qkv, o_proj, q_norm, k_norm, sink },
            mlp,
        });
    }
    let bytes = rd.total_payload_bytes;
    let direct = rd.used_direct;
    rd.finish()?;
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    crate::boot_report::notice(&format!(
        "Flint stage cache HIT (rank {}/{}, {:.2} GB in {:.2}s, {:.2} GB/s, O_DIRECT={direct})",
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
        layers,
        inv_freq,
        q_to_kvh,
        uses_f16_act: meta.uses_f16_act,
        device_bytes: meta.device_bytes,
    }))
}

pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &FlintConfig,
    rank: &Rank,
    stock_mode: StockWeightMode,
    mw: &ModelWeights,
) -> Result<()> {
    let m = stage_cache::mode();
    if m == StageMode::Off {
        return Ok(());
    }
    let tag = format!("v2-{}-{}", cfg.pack_format.label(), stock_mode.label());
    let fp = stage_cache::compute_fingerprint(dir, "flint", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("flint", rank.world, rank.rank, &fp);
    if m == StageMode::Auto && path.is_file() {
        return Ok(());
    }

    let mut lens = Vec::with_capacity(mw.layers.len() * 24 + 16);
    lens.push(mw.embed.len() * 2);
    lens.push(mw.norm.len() * 2);
    lens.push(mw.inv_freq.len() * 4);
    lens.push(mw.q_to_kvh.len() * 4);
    let lm_head = plan_lin(&mw.lm_head, &mut lens);

    let mut layer_metas = Vec::with_capacity(mw.layers.len());
    for l in &mw.layers {
        lens.push(l.input_norm.len() * 2);
        lens.push(l.post_attn_norm.len() * 2);
        lens.push(l.attn.q_norm.len() * 2);
        lens.push(l.attn.k_norm.len() * 2);
        lens.push(l.attn.sink.len() * 2);
        let qkv = plan_lin(&l.attn.qkv, &mut lens);
        let o_proj = plan_lin(&l.attn.o_proj, &mut lens);
        let mlp = match &l.mlp {
            MlpWeights::Dense { gu, down } => MlpMeta::Dense {
                gu: plan_swiglu(gu, &mut lens),
                down: plan_lin(down, &mut lens),
            },
            MlpWeights::Moe { router_w, expert_bias, shared_gu, shared_down, routed } => {
                lens.push(router_w.len() * 2);
                if let Some(b) = expert_bias {
                    lens.push(b.len() * 4);
                }
                let sgu = plan_swiglu(shared_gu, &mut lens);
                let sdn = plan_lin(shared_down, &mut lens);
                let rt = plan_routed(routed, &mut lens);
                MlpMeta::Moe {
                    has_bias: expert_bias.is_some(),
                    shared_gu: sgu,
                    shared_down: sdn,
                    routed: rt,
                }
            }
        };
        layer_metas.push(LayerMeta { qkv, o_proj, mlp });
    }

    let meta = FlintStageMeta {
        n_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        uses_f16_act: mw.uses_f16_act,
        device_bytes: mw.device_bytes,
        lm_head,
        layers: layer_metas,
    };
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, m == StageMode::Auto)? else {
        return Ok(());
    };
    let t0 = std::time::Instant::now();
    wr.write_slice(dev, &mw.embed)?;
    wr.write_slice(dev, &mw.norm)?;
    wr.write_slice(dev, &mw.inv_freq)?;
    wr.write_slice(dev, &mw.q_to_kvh)?;
    write_lin(&mut wr, dev, &mw.lm_head)?;
    for l in &mw.layers {
        wr.write_slice(dev, &l.input_norm)?;
        wr.write_slice(dev, &l.post_attn_norm)?;
        wr.write_slice(dev, &l.attn.q_norm)?;
        wr.write_slice(dev, &l.attn.k_norm)?;
        wr.write_slice(dev, &l.attn.sink)?;
        write_lin(&mut wr, dev, &l.attn.qkv)?;
        write_lin(&mut wr, dev, &l.attn.o_proj)?;
        match &l.mlp {
            MlpWeights::Dense { gu, down } => {
                write_swiglu(&mut wr, dev, gu)?;
                write_lin(&mut wr, dev, down)?;
            }
            MlpWeights::Moe { router_w, expert_bias, shared_gu, shared_down, routed } => {
                wr.write_slice(dev, router_w)?;
                if let Some(b) = expert_bias {
                    wr.write_slice(dev, b)?;
                }
                write_swiglu(&mut wr, dev, shared_gu)?;
                write_lin(&mut wr, dev, shared_down)?;
                write_routed(&mut wr, dev, routed)?;
            }
        }
    }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "Flint stage cache saved (rank {}/{}, {:.2} GB in {:.2}s)",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
    ));
    Ok(())
}
