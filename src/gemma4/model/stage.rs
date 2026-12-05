//! Gemma-4 post-repack O_DIRECT flat-binary NVMe stage cache adapter (backed by `crate::stage_cache`).
//!
//! Caches all rank-local GPU tensors of `G4Model` (`embed_tokens`, `final_norm`, `lm_head`, and
//! every `G4Layer`'s norms, EXL3/NVFP4/BF16 linears, and repacked OMMA NVFP4 MoE experts) in one
//! sequential flat binary file so warm boots skip safetensors reads, slicing, and 128-expert OMMA
//! repacking with 100% byte-for-byte identical GPU weights.

use super::{G4Layer, G4LinKind, G4Linear, G4MoeBlock};
use crate::dsv41::census::classify::{Role, TensorClass};
use crate::dsv41::census::LinearFormat;
use crate::dsv41::weights::{DenseWeight, DevPtr, DevTensor, Shard};
use crate::gemma4::config::{Gemma4Config, LayerType};
use crate::gemma4::gpu::dp;
use crate::gemma4::tp::shard::Rank;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0=Exl3, 1=Nvfp4, 2=PlainBf16
    local_out: usize,
    local_in: usize,
    bytes: u64,
    key: String,
    bits: i32,
    tr_shape: [u64; 3],
    w_gs_bits: u32,
    x_gs_bits: u32,
}

#[derive(Serialize, Deserialize, Debug)]
struct MoeMeta {
    bytes: u64,
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    layer_type: u8, // 0=Sliding, 1=Full
    pool_idx: usize,
    layer_scalar_bits: u32,
    has_wv: bool,
    wq: LinMeta,
    wk: LinMeta,
    wv: Option<LinMeta>,
    wo: LinMeta,
    w_gate: LinMeta,
    w_up: LinMeta,
    w_down: LinMeta,
    moe: Option<MoeMeta>,
}

#[derive(Serialize, Deserialize, Debug)]
struct G4StageMeta {
    n_layers: usize,
    hidden_size: usize,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
}

pub struct G4StagedWeights {
    pub embed_tokens: CudaSlice<u16>,
    pub final_norm: CudaSlice<u16>,
    pub lm_head: G4Linear,
    pub layers: Vec<G4Layer>,
}

fn rank_words(rank: &Rank) -> [u64; 12] {
    [
        rank.world as u64,
        rank.rank as u64,
        rank.c0 as u64,
        rank.c1 as u64,
        rank.v0 as u64,
        rank.vn as u64,
        rank.e0 as u64,
        rank.e1 as u64,
        rank.sliding.q0 as u64,
        rank.sliding.nq as u64,
        rank.global.q0 as u64,
        rank.global.nq as u64,
    ]
}

fn lin_meta_and_lens(lin: &G4Linear, lens: &mut Vec<usize>) -> LinMeta {
    match &lin.kind {
        G4LinKind::Exl3 { w, bits, .. } => {
            for b in &lin._bufs {
                lens.push(b.len());
            }
            let ts = w.tensors.first().map(|t| t.shape.as_slice()).unwrap_or(&[]);
            let tr_shape = [
                ts.first().copied().unwrap_or(0),
                ts.get(1).copied().unwrap_or(0),
                ts.get(2).copied().unwrap_or(0),
            ];
            LinMeta {
                kind: 0,
                local_out: lin.local_out,
                local_in: lin.local_in,
                bytes: lin.bytes,
                key: w.key.clone(),
                bits: *bits,
                tr_shape,
                w_gs_bits: 0,
                x_gs_bits: 0,
            }
        }
        G4LinKind::Nvfp4 { w_gs, x_gs, .. } => {
            for b in &lin._bufs {
                lens.push(b.len());
            }
            LinMeta {
                kind: 1,
                local_out: lin.local_out,
                local_in: lin.local_in,
                bytes: lin.bytes,
                key: String::new(),
                bits: 0,
                tr_shape: [0; 3],
                w_gs_bits: w_gs.to_bits(),
                x_gs_bits: x_gs.to_bits(),
            }
        }
        G4LinKind::PlainBf16 { .. } => {
            for b in &lin._bufs {
                lens.push(b.len());
            }
            LinMeta {
                kind: 2,
                local_out: lin.local_out,
                local_in: lin.local_in,
                bytes: lin.bytes,
                key: String::new(),
                bits: 0,
                tr_shape: [0; 3],
                w_gs_bits: 0,
                x_gs_bits: 0,
            }
        }
    }
}

fn write_lin(w: &mut StageWriter, dev: &Arc<CudaDevice>, lin: &G4Linear) -> Result<()> {
    for b in &lin._bufs {
        w.write_slice(dev, b)?;
    }
    Ok(())
}

fn read_lin(rd: &mut StageReader, dev: &Arc<CudaDevice>, lm: &LinMeta) -> Result<G4Linear> {
    match lm.kind {
        0 => {
            let d_tr = rd.next_slice::<u8>(dev)?;
            let d_suh = rd.next_slice::<u8>(dev)?;
            let d_svh = rd.next_slice::<u8>(dev)?;
            let suh_ptr = dp(&d_suh);
            let tensors = vec![
                DevTensor {
                    role: Role::Trellis,
                    ptr: DevPtr(dp(&d_tr)),
                    bytes: d_tr.len() as u64,
                    shape: lm.tr_shape.to_vec(),
                    dtype: "I16".into(),
                },
                DevTensor {
                    role: Role::Suh,
                    ptr: DevPtr(suh_ptr),
                    bytes: d_suh.len() as u64,
                    shape: vec![lm.local_in as u64],
                    dtype: "F16".into(),
                },
                DevTensor {
                    role: Role::Svh,
                    ptr: DevPtr(dp(&d_svh)),
                    bytes: d_svh.len() as u64,
                    shape: vec![lm.local_out as u64],
                    dtype: "F16".into(),
                },
            ];
            let w = DenseWeight {
                key: lm.key.clone(),
                class: TensorClass::AttnWqA,
                layer: None,
                sub: None,
                format: LinearFormat::Exl3 {
                    k: lm.bits.clamp(0, 255) as u8,
                    mul1: true,
                    suh: true,
                    svh: true,
                },
                out: lm.local_out as u64,
                inn: lm.local_in as u64,
                shard: Shard::Whole,
                tensors,
            };
            Ok(G4Linear {
                _bufs: vec![d_tr, d_suh, d_svh],
                kind: G4LinKind::Exl3 { w, bits: lm.bits, suh_ptr },
                bytes: lm.bytes,
                local_out: lm.local_out,
                local_in: lm.local_in,
            })
        }
        1 => {
            let d_aimg = rd.next_slice::<u8>(dev)?;
            let d_sfa = rd.next_slice::<u8>(dev)?;
            let aimg_ptr = dp(&d_aimg);
            let sfa_ptr = dp(&d_sfa);
            Ok(G4Linear {
                _bufs: vec![d_aimg, d_sfa],
                kind: G4LinKind::Nvfp4 {
                    aimg_ptr,
                    sfa_ptr,
                    w_gs: f32::from_bits(lm.w_gs_bits),
                    x_gs: f32::from_bits(lm.x_gs_bits),
                },
                bytes: lm.bytes,
                local_out: lm.local_out,
                local_in: lm.local_in,
            })
        }
        2 => {
            let d_w = rd.next_slice::<u8>(dev)?;
            let w_ptr = dp(&d_w);
            Ok(G4Linear {
                _bufs: vec![d_w],
                kind: G4LinKind::PlainBf16 { w_ptr },
                bytes: lm.bytes,
                local_out: lm.local_out,
                local_in: lm.local_in,
            })
        }
        other => bail!("gemma4 stage_cache: unknown linear kind {other}"),
    }
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &Gemma4Config,
    rank: &Rank,
) -> Result<Option<G4StagedWeights>> {
    if stage_cache::mode() != StageMode::Auto {
        return Ok(None);
    }
    let fp = stage_cache::compute_fingerprint(dir, "gemma4", &rank_words(rank), "v1");
    let path = stage_cache::stage_path("gemma4", rank.world, rank.rank, &fp);
    let t0 = std::time::Instant::now();
    let Some((meta, mut rd)) = StageReader::open::<G4StageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    if meta.n_layers != cfg.text.num_hidden_layers || meta.hidden_size != cfg.text.hidden_size {
        return Ok(None);
    }
    let embed_tokens = rd.next_slice::<u16>(dev)?;
    let final_norm = rd.next_slice::<u16>(dev)?;
    let lm_head = read_lin(&mut rd, dev, &meta.lm_head)?;
    let mut layers = Vec::with_capacity(meta.n_layers);
    for lm in &meta.layers {
        let input_norm = rd.next_slice::<u16>(dev)?;
        let post_attn_norm = rd.next_slice::<u16>(dev)?;
        let pre_ffn_norm = rd.next_slice::<u16>(dev)?;
        let post_ffn_norm = rd.next_slice::<u16>(dev)?;
        let q_norm = rd.next_slice::<u16>(dev)?;
        let k_norm = rd.next_slice::<u16>(dev)?;
        let wq = read_lin(&mut rd, dev, &lm.wq)?;
        let wk = read_lin(&mut rd, dev, &lm.wk)?;
        let wv = match &lm.wv {
            Some(wm) => Some(read_lin(&mut rd, dev, wm)?),
            None => None,
        };
        let wo = read_lin(&mut rd, dev, &lm.wo)?;
        let w_gate = read_lin(&mut rd, dev, &lm.w_gate)?;
        let w_up = read_lin(&mut rd, dev, &lm.w_up)?;
        let w_down = read_lin(&mut rd, dev, &lm.w_down)?;
        let moe = match &lm.moe {
            Some(mm) => Some(G4MoeBlock {
                post_ffn_norm_1: rd.next_slice::<u16>(dev)?,
                pre_ffn_norm_2: rd.next_slice::<u16>(dev)?,
                post_ffn_norm_2: rd.next_slice::<u16>(dev)?,
                router_proj: rd.next_slice::<u16>(dev)?,
                router_scale: rd.next_slice::<u16>(dev)?,
                per_expert_scale: rd.next_slice::<u16>(dev)?,
                gu_aimg: rd.next_slice::<u8>(dev)?,
                gu_sfa: rd.next_slice::<u8>(dev)?,
                gu_out_scale: rd.next_slice::<f32>(dev)?,
                gu_x_gs: rd.next_slice::<f32>(dev)?,
                dn_aimg: rd.next_slice::<u8>(dev)?,
                dn_sfa: rd.next_slice::<u8>(dev)?,
                dn_out_scale: rd.next_slice::<f32>(dev)?,
                dn_x_gs: rd.next_slice::<f32>(dev)?,
                bytes: mm.bytes,
            }),
            None => None,
        };
        layers.push(G4Layer {
            layer_type: if lm.layer_type == 0 { LayerType::Sliding } else { LayerType::Full },
            pool_idx: lm.pool_idx,
            layer_scalar: f32::from_bits(lm.layer_scalar_bits),
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q_norm,
            k_norm,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
            moe,
        });
    }
    let bytes = rd.total_payload_bytes;
    let direct = rd.used_direct;
    rd.finish()?;
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    crate::boot_report::notice(&format!(
        "Gemma-4 stage cache HIT (rank {}/{}, {:.2} GB in {:.2}s, {:.2} GB/s, O_DIRECT={direct})",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        dt,
        (bytes as f64 / 1e9) / dt,
    ));
    Ok(Some(G4StagedWeights { embed_tokens, final_norm, lm_head, layers }))
}

#[allow(clippy::too_many_arguments)]
pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &Gemma4Config,
    rank: &Rank,
    embed_tokens: &CudaSlice<u16>,
    final_norm: &CudaSlice<u16>,
    lm_head: &G4Linear,
    layers: &[G4Layer],
) -> Result<()> {
    let m = stage_cache::mode();
    if m == StageMode::Off {
        return Ok(());
    }
    let fp = stage_cache::compute_fingerprint(dir, "gemma4", &rank_words(rank), "v1");
    let path = stage_cache::stage_path("gemma4", rank.world, rank.rank, &fp);
    if m == StageMode::Auto && path.is_file() {
        return Ok(());
    }
    let mut lens = Vec::with_capacity(layers.len() * 24 + 8);
    lens.push(embed_tokens.len() * 2);
    lens.push(final_norm.len() * 2);
    let lm_meta = lin_meta_and_lens(lm_head, &mut lens);
    let mut layer_metas = Vec::with_capacity(layers.len());
    for l in layers {
        for s in [&l.input_norm, &l.post_attn_norm, &l.pre_ffn_norm, &l.post_ffn_norm, &l.q_norm, &l.k_norm] {
            lens.push(s.len() * 2);
        }
        let wq = lin_meta_and_lens(&l.wq, &mut lens);
        let wk = lin_meta_and_lens(&l.wk, &mut lens);
        let wv = l.wv.as_ref().map(|x| lin_meta_and_lens(x, &mut lens));
        let wo = lin_meta_and_lens(&l.wo, &mut lens);
        let w_gate = lin_meta_and_lens(&l.w_gate, &mut lens);
        let w_up = lin_meta_and_lens(&l.w_up, &mut lens);
        let w_down = lin_meta_and_lens(&l.w_down, &mut lens);
        let moe = l.moe.as_ref().map(|mb| {
            for s in [
                &mb.post_ffn_norm_1,
                &mb.pre_ffn_norm_2,
                &mb.post_ffn_norm_2,
                &mb.router_proj,
                &mb.router_scale,
                &mb.per_expert_scale,
            ] {
                lens.push(s.len() * 2);
            }
            lens.push(mb.gu_aimg.len());
            lens.push(mb.gu_sfa.len());
            lens.push(mb.gu_out_scale.len() * 4);
            lens.push(mb.gu_x_gs.len() * 4);
            lens.push(mb.dn_aimg.len());
            lens.push(mb.dn_sfa.len());
            lens.push(mb.dn_out_scale.len() * 4);
            lens.push(mb.dn_x_gs.len() * 4);
            MoeMeta { bytes: mb.bytes }
        });
        layer_metas.push(LayerMeta {
            layer_type: match l.layer_type {
                LayerType::Sliding => 0,
                LayerType::Full => 1,
            },
            pool_idx: l.pool_idx,
            layer_scalar_bits: l.layer_scalar.to_bits(),
            has_wv: l.wv.is_some(),
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
            moe,
        });
    }
    let meta = G4StageMeta {
        n_layers: cfg.text.num_hidden_layers,
        hidden_size: cfg.text.hidden_size,
        lm_head: lm_meta,
        layers: layer_metas,
    };
    let Some(mut w) = StageWriter::create(&path, &fp, &meta, lens, m == StageMode::Auto)? else {
        return Ok(());
    };
    let t0 = std::time::Instant::now();
    w.write_slice(dev, embed_tokens)?;
    w.write_slice(dev, final_norm)?;
    write_lin(&mut w, dev, lm_head)?;
    for l in layers {
        for s in [&l.input_norm, &l.post_attn_norm, &l.pre_ffn_norm, &l.post_ffn_norm, &l.q_norm, &l.k_norm] {
            w.write_slice(dev, s)?;
        }
        write_lin(&mut w, dev, &l.wq)?;
        write_lin(&mut w, dev, &l.wk)?;
        if let Some(wv) = &l.wv {
            write_lin(&mut w, dev, wv)?;
        }
        write_lin(&mut w, dev, &l.wo)?;
        write_lin(&mut w, dev, &l.w_gate)?;
        write_lin(&mut w, dev, &l.w_up)?;
        write_lin(&mut w, dev, &l.w_down)?;
        if let Some(mb) = &l.moe {
            for s in [
                &mb.post_ffn_norm_1,
                &mb.pre_ffn_norm_2,
                &mb.post_ffn_norm_2,
                &mb.router_proj,
                &mb.router_scale,
                &mb.per_expert_scale,
            ] {
                w.write_slice(dev, s)?;
            }
            w.write_slice(dev, &mb.gu_aimg)?;
            w.write_slice(dev, &mb.gu_sfa)?;
            w.write_slice(dev, &mb.gu_out_scale)?;
            w.write_slice(dev, &mb.gu_x_gs)?;
            w.write_slice(dev, &mb.dn_aimg)?;
            w.write_slice(dev, &mb.dn_sfa)?;
            w.write_slice(dev, &mb.dn_out_scale)?;
            w.write_slice(dev, &mb.dn_x_gs)?;
        }
    }
    let bytes = w.finish()?;
    crate::boot_report::notice(&format!(
        "Gemma-4 stage cache saved (rank {}/{}, {:.2} GB in {:.2}s)",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
    ));
    Ok(())
}
