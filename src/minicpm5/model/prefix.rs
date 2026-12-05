//! `minicpm5::model::prefix` — UMA-bounded multi-slot KV prefix cache (`--prefix-cache`).
//! Stores per-layer device-copied KV snapshots keyed by FNV-1a hash of prompt tokens.

use super::kv::{Mc5LayerKv, MiniCpm5KvPool, SEALKV_BLK_TOKS, SEALKV_K2V2_BLK_BYTES, SEALKV_K4V2_BLK_BYTES, SEALKV_SINK_CAP, SEALKV_TAIL_CAP};
use crate::minicpm5::config::MiniCpm5KvDtype;
use crate::minicpm5::gpu::MiniCpm5Kernels;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, DevicePtr};
use std::collections::HashMap;

pub fn hash_tokens(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

struct LayerSnap {
    k_or_sink: Vec<u8>,
    v_or_sink: Vec<u8>,
    k_tail: Vec<u8>,
    v_tail: Vec<u8>,
    sealed: Vec<u8>,
}

struct PrefixSnap {
    seq_len: usize,
    seal_end: i32,
    last_used: u64,
    bytes: usize,
    layers: Vec<LayerSnap>,
}

pub struct MiniCpm5PrefixCache {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    snaps: HashMap<u64, PrefixSnap>,
}

impl MiniCpm5PrefixCache {
    pub fn new(max_bytes: usize) -> Self {
        Self { max_bytes, used_bytes: 0, clock: 0, snaps: HashMap::new() }
    }

    pub fn contains(&self, key: u64) -> bool {
        self.snaps.contains_key(&key)
    }

    pub fn clear(&mut self) {
        self.snaps.clear();
        self.used_bytes = 0;
    }

    fn evict_to(&mut self, need: usize) {
        while self.used_bytes + need > self.max_bytes && !self.snaps.is_empty() {
            if let Some(k) = self.snaps.iter().min_by_key(|(_, s)| s.last_used).map(|(&k, _)| k) {
                if let Some(rm) = self.snaps.remove(&k) {
                    self.used_bytes = self.used_bytes.saturating_sub(rm.bytes);
                }
            } else {
                break;
            }
        }
    }

    pub fn save_lane(
        &mut self,
        kernels: &MiniCpm5Kernels,
        kv: &MiniCpm5KvPool,
        lane_id: usize,
        key: u64,
        seq_len: usize,
    ) -> Result<bool> {
        if self.max_bytes == 0 || seq_len == 0 || lane_id >= kv.max_lanes {
            return Ok(false);
        }
        kernels.sync()?;
        let hd = 128usize;
        let nkv = kv.nkv;
        let seal_end = kv.seal_end_host[lane_id];
        let mut layers = Vec::with_capacity(kv.n_layers);
        let mut total_b = 0usize;

        for layer in &kv.layers {
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    let row_b = nkv * hd * 2;
                    let copy_b = seq_len * row_b;
                    let lane_off = (lane_id * kv.kv_cap * row_b) as u64;
                    let kb = dtoh_bytes(*k.device_ptr() + lane_off, copy_b)?;
                    let vb = dtoh_bytes(*v.device_ptr() + lane_off, copy_b)?;
                    total_b += 2 * copy_b;
                    layers.push(LayerSnap { k_or_sink: kb, v_or_sink: vb, k_tail: Vec::new(), v_tail: Vec::new(), sealed: Vec::new() });
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf } => {
                    let row_b = nkv * hd * 2;
                    let sink_n = seq_len.min(SEALKV_SINK_CAP) * row_b;
                    let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                    let ks = dtoh_bytes(*k_sink.device_ptr() + sink_off, sink_n)?;
                    let vs = dtoh_bytes(*v_sink.device_ptr() + sink_off, sink_n)?;
                    let tail_b = SEALKV_TAIL_CAP * row_b;
                    let tail_off = (lane_id * tail_b) as u64;
                    let kt = dtoh_bytes(*k_tail.device_ptr() + tail_off, tail_b)?;
                    let vt = dtoh_bytes(*v_tail.device_ptr() + tail_off, tail_b)?;
                    let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 { SEALKV_K4V2_BLK_BYTES } else { SEALKV_K2V2_BLK_BYTES };
                    let n_blks = (seal_end as usize).saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                    let sb_bytes = n_blks * nkv * blk_b;
                    let sb_off = (lane_id * kv.max_blocks * nkv * blk_b) as u64;
                    let sb = if sb_bytes > 0 { dtoh_bytes(*sealed_buf.device_ptr() + sb_off, sb_bytes)? } else { Vec::new() };
                    total_b += ks.len() + vs.len() + kt.len() + vt.len() + sb.len();
                    layers.push(LayerSnap { k_or_sink: ks, v_or_sink: vs, k_tail: kt, v_tail: vt, sealed: sb });
                }
            }
        }
        if total_b > self.max_bytes {
            return Ok(false);
        }
        self.evict_to(total_b);
        self.clock += 1;
        if let Some(old) = self.snaps.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        self.used_bytes += total_b;
        self.snaps.insert(key, PrefixSnap { seq_len, seal_end, last_used: self.clock, bytes: total_b, layers });
        Ok(true)
    }

    pub fn restore_lane(
        &mut self,
        kernels: &MiniCpm5Kernels,
        kv: &mut MiniCpm5KvPool,
        lane_id: usize,
        key: u64,
    ) -> Result<Option<usize>> {
        self.clock += 1;
        let Some(snap) = self.snaps.get_mut(&key) else { return Ok(None); };
        snap.last_used = self.clock;
        let hd = 128usize;
        let nkv = kv.nkv;
        let row_b = nkv * hd * 2;
        for (layer, s) in kv.layers.iter().zip(snap.layers.iter()) {
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    let lane_off = (lane_id * kv.kv_cap * row_b) as u64;
                    kernels.htod_async(&s.k_or_sink, *k.device_ptr() + lane_off)?;
                    kernels.htod_async(&s.v_or_sink, *v.device_ptr() + lane_off)?;
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf } => {
                    let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                    kernels.htod_async(&s.k_or_sink, *k_sink.device_ptr() + sink_off)?;
                    kernels.htod_async(&s.v_or_sink, *v_sink.device_ptr() + sink_off)?;
                    let tail_off = (lane_id * SEALKV_TAIL_CAP * row_b) as u64;
                    kernels.htod_async(&s.k_tail, *k_tail.device_ptr() + tail_off)?;
                    kernels.htod_async(&s.v_tail, *v_tail.device_ptr() + tail_off)?;
                    if !s.sealed.is_empty() {
                        let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 { SEALKV_K4V2_BLK_BYTES } else { SEALKV_K2V2_BLK_BYTES };
                        let sb_off = (lane_id * kv.max_blocks * nkv * blk_b) as u64;
                        kernels.htod_async(&s.sealed, *sealed_buf.device_ptr() + sb_off)?;
                    }
                }
            }
        }
        kv.seal_end_host[lane_id] = snap.seal_end;
        kernels.htod_async(&kv.seal_end_host, *kv.seal_end_dev.device_ptr())?;
        Ok(Some(snap.seq_len))
    }
}

fn dtoh_bytes(src: u64, n: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; n];
    if n > 0 {
        let r = unsafe { sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut std::ffi::c_void, src, n) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "prefix dtoh_bytes: {r:?}");
    }
    Ok(out)
}
