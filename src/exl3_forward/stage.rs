//! EXL3 / FP4L post-gather O_DIRECT flat-binary NVMe stage cache for routed MoE expert slabs
//! (backed by `crate::stage_cache`).
//!
//! Routed experts account for >90% of a 125B EXL3 / FP4L pack's weight bytes and CPU gather /
//! gate|up interleave / CSF-decode cost. Caching each rank's post-dealt, post-interleaved routed
//! expert slabs in a single sequential flat binary file lets warm reboots stream them straight
//! from NVMe via `O_DIRECT` into GPU VRAM with 100% byte-identical device tensors.

use super::{fp4l_fwd, xtp, LayerDev, SplitGu};
use crate::qwen::Config;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct MoeLayerMeta {
    kind: u8, // 0=Exl3Fused, 1=Exl3Split, 2=Fp4lFx
    gu_words: u64,
    d_words: u64,
    bits: usize,
    k2: usize,
    n_local: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct Exl3MoeStageMeta {
    n_layers: usize,
    num_experts: usize,
    moe_inter: usize,
    layers: Vec<MoeLayerMeta>,
}

pub(super) struct StagedExl3Fused {
    pub gu_tr: CudaSlice<u16>,
    pub d_tr: CudaSlice<u16>,
    pub suh_gu: CudaSlice<u16>,
    pub svh_gu: CudaSlice<u16>,
    pub suh_d: CudaSlice<u16>,
    pub svh_d: CudaSlice<u16>,
    pub gu_words: u64,
    pub d_words: u64,
    pub bits: usize,
    pub k2: usize,
}

pub(super) struct StagedExl3Split {
    pub gu_tr: CudaSlice<u16>,
    pub up_tr: CudaSlice<u16>,
    pub d_tr: CudaSlice<u16>,
    pub suh_gu: CudaSlice<u16>,
    pub svh_gu: CudaSlice<u16>,
    pub suh_u: CudaSlice<u16>,
    pub svh_u: CudaSlice<u16>,
    pub suh_d: CudaSlice<u16>,
    pub svh_d: CudaSlice<u16>,
    pub gu_words: u64,
    pub d_words: u64,
    pub bits: usize,
    pub k2: usize,
}

fn deal_tag(cfg: &Config, ep_rw: Option<(usize, usize)>, is_fp4l: bool, split_moe: bool) -> Result<String> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        for b in v.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    mix(&mut h, is_fp4l as u64);
    mix(&mut h, split_moe as u64);
    if let Some((r, w)) = ep_rw {
        for li in 0..cfg.layer_types.len() {
            let local = xtp::ep_local_experts(cfg.num_experts, r, w, li)?;
            mix(&mut h, li as u64);
            mix(&mut h, local.len() as u64);
            for &e in &local {
                mix(&mut h, e as u64);
            }
        }
    }
    Ok(format!("v1-{h:016x}"))
}

fn rank_words(cfg: &Config, ep_rw: Option<(usize, usize)>, is_fp4l: bool, split_moe: bool) -> [u64; 7] {
    let (r, w) = ep_rw.unwrap_or((0, 1));
    [
        w as u64,
        r as u64,
        cfg.layer_types.len() as u64,
        cfg.num_experts as u64,
        cfg.moe_intermediate_size as u64,
        is_fp4l as u64,
        split_moe as u64,
    ]
}

pub(super) struct MoeStageReader {
    meta: Exl3MoeStageMeta,
    rd: StageReader,
    next_li: usize,
    rank: usize,
    world: usize,
    t0: std::time::Instant,
}

impl MoeStageReader {
    pub fn try_open(
        pack_dir: &str,
        cfg: &Config,
        ep_rw: Option<(usize, usize)>,
        is_fp4l: bool,
        split_moe: bool,
    ) -> Result<Option<Self>> {
        if stage_cache::mode() != StageMode::Auto {
            return Ok(None);
        }
        let (rank, world) = ep_rw.unwrap_or((0, 1));
        let tag = deal_tag(cfg, ep_rw, is_fp4l, split_moe)?;
        let fp = stage_cache::compute_fingerprint(
            Path::new(pack_dir),
            "exl3_moe",
            &rank_words(cfg, ep_rw, is_fp4l, split_moe),
            &tag,
        );
        let path = stage_cache::stage_path("exl3_moe", world, rank, &fp);
        let t0 = std::time::Instant::now();
        let Some((meta, rd)) = StageReader::open::<Exl3MoeStageMeta>(&path, &fp)? else {
            return Ok(None);
        };
        if meta.n_layers != cfg.layer_types.len()
            || meta.num_experts != cfg.num_experts
            || meta.moe_inter != cfg.moe_intermediate_size
            || meta.layers.len() != cfg.layer_types.len()
        {
            return Ok(None);
        }
        Ok(Some(Self { meta, rd, next_li: 0, rank, world, t0 }))
    }

    pub fn next_fx(&mut self, dev: &Arc<CudaDevice>, li: usize, expect_local: usize) -> Result<fp4l_fwd::FxMoe> {
        ensure!(li == self.next_li, "exl3 stage_cache order mismatch: got L{li}, want L{}", self.next_li);
        let lm = &self.meta.layers[li];
        ensure!(lm.kind == 2 && lm.n_local == expect_local, "exl3 stage_cache L{li}: expected Fp4lFx(n={expect_local})");
        self.next_li += 1;
        Ok(fp4l_fwd::FxMoe {
            gu_w: self.rd.next_slice::<u8>(dev)?,
            gu_s: self.rd.next_slice::<u8>(dev)?,
            dn_w: self.rd.next_slice::<u8>(dev)?,
            dn_s: self.rd.next_slice::<u8>(dev)?,
            gs: self.rd.next_slice::<f32>(dev)?,
            n_local: lm.n_local,
        })
    }

    pub fn next_split(&mut self, dev: &Arc<CudaDevice>, li: usize, expect_local: usize) -> Result<StagedExl3Split> {
        ensure!(li == self.next_li, "exl3 stage_cache order mismatch: got L{li}, want L{}", self.next_li);
        let lm = &self.meta.layers[li];
        ensure!(lm.kind == 1 && lm.n_local == expect_local, "exl3 stage_cache L{li}: expected Exl3Split(n={expect_local})");
        self.next_li += 1;
        Ok(StagedExl3Split {
            gu_tr: self.rd.next_slice::<u16>(dev)?,
            up_tr: self.rd.next_slice::<u16>(dev)?,
            d_tr: self.rd.next_slice::<u16>(dev)?,
            suh_gu: self.rd.next_slice::<u16>(dev)?,
            svh_gu: self.rd.next_slice::<u16>(dev)?,
            suh_u: self.rd.next_slice::<u16>(dev)?,
            svh_u: self.rd.next_slice::<u16>(dev)?,
            suh_d: self.rd.next_slice::<u16>(dev)?,
            svh_d: self.rd.next_slice::<u16>(dev)?,
            gu_words: lm.gu_words,
            d_words: lm.d_words,
            bits: lm.bits,
            k2: lm.k2,
        })
    }

    pub fn next_fused(&mut self, dev: &Arc<CudaDevice>, li: usize, expect_local: usize) -> Result<StagedExl3Fused> {
        ensure!(li == self.next_li, "exl3 stage_cache order mismatch: got L{li}, want L{}", self.next_li);
        let lm = &self.meta.layers[li];
        ensure!(lm.kind == 0 && lm.n_local == expect_local, "exl3 stage_cache L{li}: expected Exl3Fused(n={expect_local})");
        self.next_li += 1;
        Ok(StagedExl3Fused {
            gu_tr: self.rd.next_slice::<u16>(dev)?,
            d_tr: self.rd.next_slice::<u16>(dev)?,
            suh_gu: self.rd.next_slice::<u16>(dev)?,
            svh_gu: self.rd.next_slice::<u16>(dev)?,
            suh_d: self.rd.next_slice::<u16>(dev)?,
            svh_d: self.rd.next_slice::<u16>(dev)?,
            gu_words: lm.gu_words,
            d_words: lm.d_words,
            bits: lm.bits,
            k2: lm.k2,
        })
    }

    pub fn finish(self) -> Result<()> {
        let bytes = self.rd.total_payload_bytes;
        let direct = self.rd.used_direct;
        let dt = self.t0.elapsed().as_secs_f64().max(1e-6);
        let (rank, world) = (self.rank, self.world);
        self.rd.finish()?;
        crate::boot_report::notice(&format!(
            "EXL3/FP4L MoE stage cache HIT (rank {rank}/{world}, {:.2} GB in {:.2}s, {:.2} GB/s, O_DIRECT={direct})",
            bytes as f64 / 1e9,
            dt,
            (bytes as f64 / 1e9) / dt,
        ));
        Ok(())
    }
}

pub(super) fn try_save_moe(
    dev: &Arc<CudaDevice>,
    pack_dir: &str,
    cfg: &Config,
    ep_rw: Option<(usize, usize)>,
    is_fp4l: bool,
    split_moe: bool,
    layers: &[LayerDev],
) -> Result<()> {
    let m = stage_cache::mode();
    if m == StageMode::Off || layers.is_empty() || layers[0].moe.dense {
        return Ok(());
    }
    let (rank, world) = ep_rw.unwrap_or((0, 1));
    let tag = deal_tag(cfg, ep_rw, is_fp4l, split_moe)?;
    let fp = stage_cache::compute_fingerprint(
        Path::new(pack_dir),
        "exl3_moe",
        &rank_words(cfg, ep_rw, is_fp4l, split_moe),
        &tag,
    );
    let path = stage_cache::stage_path("exl3_moe", world, rank, &fp);
    if m == StageMode::Auto && path.is_file() {
        return Ok(());
    }
    let mut lens = Vec::with_capacity(layers.len() * 9);
    let mut metas = Vec::with_capacity(layers.len());
    for l in layers {
        let moe = &l.moe;
        let n_local = match &moe.ep {
            Some(ep) => ep.n_local,
            None => cfg.num_experts,
        };
        if let Some(fx) = &moe.fx {
            lens.push(fx.gu_w.len());
            lens.push(fx.gu_s.len());
            lens.push(fx.dn_w.len());
            lens.push(fx.dn_s.len());
            lens.push(fx.gs.len() * 4);
            metas.push(MoeLayerMeta { kind: 2, gu_words: 0, d_words: 0, bits: 0, k2: 0, n_local: fx.n_local });
        } else if let Some(sp) = &moe.split {
            let sp: &SplitGu = sp;
            for s in [&moe.gu_tr, &sp.up_tr, &moe.d_tr, &moe.suh_gu, &moe.svh_gu, &sp.suh_u, &sp.svh_u, &moe.suh_d, &moe.svh_d] {
                lens.push(s.len() * 2);
            }
            metas.push(MoeLayerMeta {
                kind: 1,
                gu_words: moe.gu_words,
                d_words: moe.d_words,
                bits: moe.bits,
                k2: moe.k2,
                n_local,
            });
        } else {
            for s in [&moe.gu_tr, &moe.d_tr, &moe.suh_gu, &moe.svh_gu, &moe.suh_d, &moe.svh_d] {
                lens.push(s.len() * 2);
            }
            metas.push(MoeLayerMeta {
                kind: 0,
                gu_words: moe.gu_words,
                d_words: moe.d_words,
                bits: moe.bits,
                k2: moe.k2,
                n_local,
            });
        }
    }
    let meta = Exl3MoeStageMeta {
        n_layers: cfg.layer_types.len(),
        num_experts: cfg.num_experts,
        moe_inter: cfg.moe_intermediate_size,
        layers: metas,
    };
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, m == StageMode::Auto)? else {
        return Ok(());
    };
    let t0 = std::time::Instant::now();
    for l in layers {
        let moe = &l.moe;
        if let Some(fx) = &moe.fx {
            wr.write_slice(dev, &fx.gu_w)?;
            wr.write_slice(dev, &fx.gu_s)?;
            wr.write_slice(dev, &fx.dn_w)?;
            wr.write_slice(dev, &fx.dn_s)?;
            wr.write_slice(dev, &fx.gs)?;
        } else if let Some(sp) = &moe.split {
            wr.write_slice(dev, &moe.gu_tr)?;
            wr.write_slice(dev, &sp.up_tr)?;
            wr.write_slice(dev, &moe.d_tr)?;
            wr.write_slice(dev, &moe.suh_gu)?;
            wr.write_slice(dev, &moe.svh_gu)?;
            wr.write_slice(dev, &sp.suh_u)?;
            wr.write_slice(dev, &sp.svh_u)?;
            wr.write_slice(dev, &moe.suh_d)?;
            wr.write_slice(dev, &moe.svh_d)?;
        } else if !moe.dense {
            wr.write_slice(dev, &moe.gu_tr)?;
            wr.write_slice(dev, &moe.d_tr)?;
            wr.write_slice(dev, &moe.suh_gu)?;
            wr.write_slice(dev, &moe.svh_gu)?;
            wr.write_slice(dev, &moe.suh_d)?;
            wr.write_slice(dev, &moe.svh_d)?;
        } else {
            bail!("exl3 stage_cache: unexpected dense layer");
        }
    }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "EXL3/FP4L MoE stage cache saved (rank {rank}/{world}, {:.2} GB in {:.2}s)",
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
    ));
    Ok(())
}
