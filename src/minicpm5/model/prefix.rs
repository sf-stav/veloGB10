//! `minicpm5::model::prefix` — GPU-resident DtoD LRU `PrefixPool` (`--prefix-cache`, `ST-PF-001`):
//!   - Async GPU `cuMemcpyDtoDAsync_v2` snapshots (zero `kernels.sync()`, zero host-RAM DtoH bounce!)
//!   - Snapshots BOTH Target KV (`Bf16` OR compact active-tail `SealKv`) AND 5-layer DWarp 4K context KV ring!
//!   - Longest-prefix matching (`find_longest_prefix`) in a single O(n) 128-bit double-hash pass
//!     so VeloBench (`1K→2K→4K→8K→16K→32K→64K→128K→192K`) & multi-turn chat hit WITH DWarp active!

use super::dwarp::{MiniCpm5DwarpGpu, DWARP_RING_CAP};
use super::kv::{
    Mc5LayerKv, MiniCpm5KvPool, SEALKV_BLK_TOKS, SEALKV_K2V2_BLK_BYTES, SEALKV_K4V2_BLK_BYTES,
    SEALKV_SINK_CAP, SEALKV_TAIL_CAP,
};
use crate::minicpm5::config::MiniCpm5KvDtype;
use crate::minicpm5::gpu::MiniCpm5Kernels;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

#[inline]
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

/// Secondary independent 64-bit hash (splitmix-mixed) paired with `hash_tokens` for 128-bit collision safety.
#[inline]
fn hash_tokens_alt(toks: &[u32]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    for &t in toks {
        let mut x = (t as u64).wrapping_add(0x517c_c1b7_2722_0a95);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = h.rotate_left(13) ^ x;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^ (h >> 31)
}

#[inline]
fn d2d_async(st: sys::CUstream, dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, st) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 prefix cuMemcpyDtoDAsync_v2({bytes}): {r:?}");
    Ok(())
}

enum LayerSnapGpu {
    Bf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    SealKv {
        k_sink: CudaSlice<u8>,
        v_sink: CudaSlice<u8>,
        /// Compact active unsealed tail `[seal_end .. seq_len)` stored linearly starting at offset 0.
        k_tail_act: Option<CudaSlice<u8>>,
        v_tail_act: Option<CudaSlice<u8>>,
        tail_cnt: usize,
        sealed: Option<CudaSlice<u8>>,
    },
}

struct DwarpSnapGpu {
    ctx_len: i32,
    valid_rows: usize,
    /// Per-layer `(ctx_k_slice, ctx_v_slice)` of `valid_rows * nkv * 128 * 2` bytes.
    layers: Vec<(CudaSlice<u8>, CudaSlice<u8>)>,
}

struct PrefixSnap {
    seq_len: usize,
    alt_hash: u64,
    seal_end: i32,
    last_used: u64,
    bytes: usize,
    layers: Vec<LayerSnapGpu>,
    dwarp: Option<DwarpSnapGpu>,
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

    /// Find the longest cached prefix of `prompt_ids` (`64 <= len <= prompt_ids.len() - 1`) in a single O(n) pass.
    /// When `require_dwarp` is true, only matches snapshots that include a valid 5-layer DWarp context ring!
    pub fn find_longest_prefix(&self, prompt_ids: &[u32], require_dwarp: bool) -> Option<(u64, usize)> {
        if self.snaps.is_empty() || prompt_ids.len() < 65 {
            return None;
        }
        let max_len = prompt_ids.len() - 1;
        let mut lengths: BTreeSet<usize> = BTreeSet::new();
        for snap in self.snaps.values() {
            if snap.seq_len >= 64
                && snap.seq_len <= max_len
                && (!require_dwarp || snap.dwarp.is_some())
            {
                lengths.insert(snap.seq_len);
            }
        }
        if lengths.is_empty() {
            return None;
        }

        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut cur = 0usize;
        let mut best: Option<(u64, usize)> = None;

        for target_len in lengths {
            for &t in &prompt_ids[cur..target_len] {
                for b in t.to_le_bytes() {
                    h1 ^= b as u64;
                    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                }
                let mut x = (t as u64).wrapping_add(0x517c_c1b7_2722_0a95);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                h2 = h2.rotate_left(13) ^ x;
                h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
            }
            cur = target_len;
            let alt = h2 ^ (h2 >> 31);
            if let Some(snap) = self.snaps.get(&h1) {
                if snap.seq_len == target_len
                    && snap.alt_hash == alt
                    && (!require_dwarp || snap.dwarp.is_some())
                {
                    best = Some((h1, target_len));
                }
            }
        }
        best
    }

    fn evict_to(&mut self, kernels: &MiniCpm5Kernels, need: usize) -> Result<()> {
        let mut evicted_any = false;
        while self.used_bytes + need > self.max_bytes && !self.snaps.is_empty() {
            if let Some(k) = self.snaps.iter().min_by_key(|(_, s)| s.last_used).map(|(&k, _)| k) {
                if !evicted_any {
                    // Ensure no in-flight async DtoD restore is still reading evicted buffers before freeing.
                    kernels.sync()?;
                    evicted_any = true;
                }
                if let Some(rm) = self.snaps.remove(&k) {
                    self.used_bytes = self.used_bytes.saturating_sub(rm.bytes);
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Snapshot target KV (and optional 5-layer DWarp 4K context ring) asynchronously via GPU DtoD.
    #[allow(clippy::too_many_arguments)]
    pub fn save_lane(
        &mut self,
        dev: &Arc<CudaDevice>,
        kernels: &MiniCpm5Kernels,
        kv: &MiniCpm5KvPool,
        dwarp: Option<&MiniCpm5DwarpGpu>,
        lane_id: usize,
        key: u64,
        alt_hash: u64,
        seq_len: usize,
    ) -> Result<bool> {
        if self.max_bytes == 0 || seq_len == 0 || lane_id >= kv.max_lanes {
            return Ok(false);
        }
        let hd = 128usize;
        let nkv = kv.nkv;
        let row_b = nkv * hd * 2;
        let seal_end = kv.seal_end_host[lane_id];
        let seal_end_u = (seal_end as usize).min(seq_len);
        let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            SEALKV_K4V2_BLK_BYTES
        } else {
            SEALKV_K2V2_BLK_BYTES
        };

        // Pre-calculate exact bytes before allocating anything on GPU.
        let kv_bytes: usize = match kv.dtype {
            MiniCpm5KvDtype::Bf16 => kv.n_layers * 2 * seq_len * row_b,
            MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                let sink_b = seq_len.min(SEALKV_SINK_CAP) * row_b;
                let tail_cnt = seq_len.saturating_sub(seal_end_u.max(SEALKV_SINK_CAP)).min(SEALKV_TAIL_CAP);
                let tail_b = tail_cnt * row_b;
                let n_blks = seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                let sb_b = n_blks * nkv * blk_b;
                kv.n_layers * (2 * sink_b + 2 * tail_b + sb_b)
            }
        };
        let dw_bytes: usize = if let Some(dw) = dwarp {
            let (dw_nkv, ctx_len, ptrs) = dw.lane_ring_ptrs(lane_id);
            let valid_rows = (ctx_len.max(0) as usize).min(DWARP_RING_CAP);
            ptrs.len() * 2 * valid_rows * dw_nkv * hd * 2
        } else {
            0
        };
        let total_b = kv_bytes + dw_bytes;
        if total_b == 0 || total_b > self.max_bytes {
            return Ok(false);
        }

        if let Some(old) = self.snaps.remove(&key) {
            kernels.sync()?;
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        self.evict_to(kernels, total_b)?;

        kernels.bind_ctx()?;
        let st = kernels.stream;
        let mut layers = Vec::with_capacity(kv.n_layers);

        for layer in &kv.layers {
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    let copy_b = seq_len * row_b;
                    let lane_off = (lane_id * kv.kv_cap * row_b) as u64;
                    let dk: CudaSlice<u8> = unsafe { dev.alloc(copy_b)? };
                    let dv: CudaSlice<u8> = unsafe { dev.alloc(copy_b)? };
                    d2d_async(st, *dk.device_ptr(), *k.device_ptr() + lane_off, copy_b)?;
                    d2d_async(st, *dv.device_ptr(), *v.device_ptr() + lane_off, copy_b)?;
                    layers.push(LayerSnapGpu::Bf16 { k: dk, v: dv });
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf } => {
                    let sink_b = seq_len.min(SEALKV_SINK_CAP) * row_b;
                    let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                    let dks: CudaSlice<u8> = unsafe { dev.alloc(sink_b.max(1))? };
                    let dvs: CudaSlice<u8> = unsafe { dev.alloc(sink_b.max(1))? };
                    d2d_async(st, *dks.device_ptr(), *k_sink.device_ptr() + sink_off, sink_b)?;
                    d2d_async(st, *dvs.device_ptr(), *v_sink.device_ptr() + sink_off, sink_b)?;

                    // Compact active unsealed tail `[tail_start .. seq_len)` in ring `k_tail/v_tail`
                    let tail_start = seal_end_u.max(SEALKV_SINK_CAP);
                    let tail_cnt = seq_len.saturating_sub(tail_start).min(SEALKV_TAIL_CAP);
                    let (k_tail_act, v_tail_act) = if tail_cnt > 0 {
                        let tail_b = tail_cnt * row_b;
                        let dkt: CudaSlice<u8> = unsafe { dev.alloc(tail_b)? };
                        let dvt: CudaSlice<u8> = unsafe { dev.alloc(tail_b)? };
                        let lane_base = (lane_id * SEALKV_TAIL_CAP * row_b) as u64;
                        let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                        let first = tail_cnt.min(SEALKV_TAIL_CAP - slot0);
                        let first_b = first * row_b;
                        d2d_async(st, *dkt.device_ptr(), *k_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, first_b)?;
                        d2d_async(st, *dvt.device_ptr(), *v_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, first_b)?;
                        if tail_cnt > first {
                            let rem_b = (tail_cnt - first) * row_b;
                            d2d_async(st, *dkt.device_ptr() + first_b as u64, *k_tail.device_ptr() + lane_base, rem_b)?;
                            d2d_async(st, *dvt.device_ptr() + first_b as u64, *v_tail.device_ptr() + lane_base, rem_b)?;
                        }
                        (Some(dkt), Some(dvt))
                    } else {
                        (None, None)
                    };

                    let n_blks = seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                    let sb_b = n_blks * nkv * blk_b;
                    let sealed = if sb_b > 0 {
                        let dsb: CudaSlice<u8> = unsafe { dev.alloc(sb_b)? };
                        let sb_off = (lane_id * kv.max_blocks * nkv * blk_b) as u64;
                        d2d_async(st, *dsb.device_ptr(), *sealed_buf.device_ptr() + sb_off, sb_b)?;
                        Some(dsb)
                    } else {
                        None
                    };

                    layers.push(LayerSnapGpu::SealKv {
                        k_sink: dks,
                        v_sink: dvs,
                        k_tail_act,
                        v_tail_act,
                        tail_cnt,
                        sealed,
                    });
                }
            }
        }

        let dw_snap = if let Some(dw) = dwarp {
            let (dw_nkv, ctx_len, ptrs) = dw.lane_ring_ptrs(lane_id);
            let valid_rows = (ctx_len.max(0) as usize).min(DWARP_RING_CAP);
            let copy_b = valid_rows * dw_nkv * hd * 2;
            let mut dlayers = Vec::with_capacity(ptrs.len());
            for (kp, vp) in ptrs {
                let dk: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                let dv: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                d2d_async(st, *dk.device_ptr(), kp, copy_b)?;
                d2d_async(st, *dv.device_ptr(), vp, copy_b)?;
                dlayers.push((dk, dv));
            }
            Some(DwarpSnapGpu { ctx_len, valid_rows, layers: dlayers })
        } else {
            None
        };

        self.clock += 1;
        self.used_bytes += total_b;
        self.snaps.insert(
            key,
            PrefixSnap {
                seq_len,
                alt_hash,
                seal_end,
                last_used: self.clock,
                bytes: total_b,
                layers,
                dwarp: dw_snap,
            },
        );
        Ok(true)
    }

    /// Restore target KV (and optional 5-layer DWarp 4K context ring) asynchronously via GPU DtoD.
    pub fn restore_lane(
        &mut self,
        kernels: &MiniCpm5Kernels,
        kv: &mut MiniCpm5KvPool,
        dwarp: Option<&mut MiniCpm5DwarpGpu>,
        lane_id: usize,
        key: u64,
    ) -> Result<Option<usize>> {
        self.clock += 1;
        let Some(snap) = self.snaps.get_mut(&key) else {
            return Ok(None);
        };
        if dwarp.is_some() && snap.dwarp.is_none() {
            return Ok(None);
        }
        snap.last_used = self.clock;
        kernels.bind_ctx()?;
        let st = kernels.stream;
        let hd = 128usize;
        let nkv = kv.nkv;
        let row_b = nkv * hd * 2;
        let seal_end_u = (snap.seal_end as usize).min(snap.seq_len);
        let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            SEALKV_K4V2_BLK_BYTES
        } else {
            SEALKV_K2V2_BLK_BYTES
        };

        for (layer, s) in kv.layers.iter().zip(snap.layers.iter()) {
            match (layer, s) {
                (Mc5LayerKv::Bf16 { k, v }, LayerSnapGpu::Bf16 { k: sk, v: sv }) => {
                    let lane_off = (lane_id * kv.kv_cap * row_b) as u64;
                    let copy_b = snap.seq_len * row_b;
                    d2d_async(st, *k.device_ptr() + lane_off, *sk.device_ptr(), copy_b)?;
                    d2d_async(st, *v.device_ptr() + lane_off, *sv.device_ptr(), copy_b)?;
                }
                (
                    Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf },
                    LayerSnapGpu::SealKv { k_sink: sks, v_sink: svs, k_tail_act, v_tail_act, tail_cnt, sealed },
                ) => {
                    let sink_b = snap.seq_len.min(SEALKV_SINK_CAP) * row_b;
                    let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                    d2d_async(st, *k_sink.device_ptr() + sink_off, *sks.device_ptr(), sink_b)?;
                    d2d_async(st, *v_sink.device_ptr() + sink_off, *svs.device_ptr(), sink_b)?;

                    if let (Some(skt), Some(svt)) = (k_tail_act, v_tail_act) {
                        let tail_start = seal_end_u.max(SEALKV_SINK_CAP);
                        let lane_base = (lane_id * SEALKV_TAIL_CAP * row_b) as u64;
                        let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                        let first = (*tail_cnt).min(SEALKV_TAIL_CAP - slot0);
                        let first_b = first * row_b;
                        d2d_async(st, *k_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, *skt.device_ptr(), first_b)?;
                        d2d_async(st, *v_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, *svt.device_ptr(), first_b)?;
                        if *tail_cnt > first {
                            let rem_b = (*tail_cnt - first) * row_b;
                            d2d_async(st, *k_tail.device_ptr() + lane_base, *skt.device_ptr() + first_b as u64, rem_b)?;
                            d2d_async(st, *v_tail.device_ptr() + lane_base, *svt.device_ptr() + first_b as u64, rem_b)?;
                        }
                    }

                    if let Some(ssb) = sealed {
                        let n_blks = seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                        let sb_b = n_blks * nkv * blk_b;
                        let sb_off = (lane_id * kv.max_blocks * nkv * blk_b) as u64;
                        d2d_async(st, *sealed_buf.device_ptr() + sb_off, *ssb.device_ptr(), sb_b)?;
                    }
                }
                _ => {}
            }
        }
        kv.seal_end_host[lane_id] = snap.seal_end;
        kernels.htod_async(&kv.seal_end_host, *kv.seal_end_dev.device_ptr())?;

        if let (Some(dw), Some(dws)) = (dwarp, snap.dwarp.as_ref()) {
            let (dw_nkv, _, ptrs) = dw.lane_ring_ptrs(lane_id);
            let copy_b = dws.valid_rows * dw_nkv * hd * 2;
            for ((kp, vp), (sk, sv)) in ptrs.into_iter().zip(dws.layers.iter()) {
                d2d_async(st, kp, *sk.device_ptr(), copy_b)?;
                d2d_async(st, vp, *sv.device_ptr(), copy_b)?;
            }
            dw.set_lane_ctx_len(lane_id, dws.ctx_len)?;
        }

        Ok(Some(snap.seq_len))
    }

    pub fn hash_pair(toks: &[u32]) -> (u64, u64) {
        (hash_tokens(toks), hash_tokens_alt(toks))
    }
}
