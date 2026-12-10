//! `kimi31::model::prefix` — Multi-turn KDA + DSA (BF16/BF12) + DSpark prefix-cache snapshot
//! pool for `moonshotai/Kimi-K3.1-Pro`.
//!
//! Saves & restores all 69 KDA recurrent + 3× conv1d states, all 24 DSA compressed MLA KV
//! prefixes (BF16 or lossless BF12) + Lightning Indexer key caches up to `pos` tokens, and
//! optional DSpark SWA ring states via stream-ordered async D2D copies.
//!
//! Uses shared cross-family policies:
//!   * `crate::prefix_pool::hash_vl_tag` for deterministic VL vision-splice isolation
//!   * PFXPOOL3 cost-weighted victim selection (`pick_cost_weighted_victim`)
//!   * Live UMA pressure eviction (`crate::prefix_pool::uma_pressure_deficit_live`)
//!   * Lockstep TP slot indexing (`Op::SavePrefix` / `Op::RestorePrefix` / `Op::EvictPrefix`).

use super::state::{DsaKvMode, SeqState};
use crate::kimi31::gpu::{dp, KArgs, Kimi31Kernels};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

/// K16 StateTier resting KDA snapshot: per-(h, dk) row-wise symmetric INT8 + BF16 scale
/// (`13.79 MiB/rank` vs `54.3 MiB/rank` FP32 = `3.94x` smaller, `>42 dB` SNR, canonical across TP ranks).
struct KdaSnap {
    rec_q: CudaSlice<i8>,
    rec_sc: CudaSlice<u16>,
    q_conv: CudaSlice<u16>,
    k_conv: CudaSlice<u16>,
    v_conv: CudaSlice<u16>,
}

struct DsaSnap {
    kv_cache: Option<CudaSlice<u16>>,
    kv_cache_bf12: Option<CudaSlice<u8>>,
    kv_cache_nvfp4: Option<CudaSlice<u8>>,
    kv_base: Option<CudaSlice<u16>>,
    idx_k_cache: Option<CudaSlice<u16>>,
    idx_k_cache_i8: Option<CudaSlice<i8>>,
    idx_k_scale: Option<CudaSlice<u16>>,
}

struct DsparkSnap {
    ctx_len: usize,
    k_ring: Vec<CudaSlice<u16>>,
    v_ring: Vec<CudaSlice<u16>>,
    k_arch_fp8: Vec<CudaSlice<u8>>,
    k_arch_sc: Vec<CudaSlice<u16>>,
    v_arch_fp8: Vec<CudaSlice<u8>>,
    v_arch_sc: Vec<CudaSlice<u16>>,
}

/// One cached prefix checkpoint sized tightly to `pos` tokens (avoiding `max_seq_len` over-allocation).
pub struct Snap {
    pub pos: usize,
    pub tokens: Vec<u32>,
    /// Deterministic VL vision-splice digest (`0` for text-only).
    pub img_digest: u64,
    kv_mode: DsaKvMode,
    kda: Vec<KdaSnap>,
    dsa: Vec<DsaSnap>,
    dspark: Option<DsparkSnap>,
}

impl Snap {
    /// Allocate and capture an async stream-ordered snapshot of `state` at `pos = state.seq_len`.
    pub fn capture(
        dev: &Arc<CudaDevice>,
        k: &Kimi31Kernels,
        state: &SeqState,
        tokens: Vec<u32>,
        img_digest: u64,
    ) -> Result<Self> {
        let pos = state.seq_len;
        ensure!(pos > 0 && pos <= state.max_seq_len, "kimi31 prefix capture invalid pos={pos}");

        let mut kda = Vec::with_capacity(state.kda.len());
        for s in &state.kda {
            let n_rec = s.recurrent.len();
            let rows = n_rec / 128;
            let rec_q = dev.alloc_zeros::<i8>(n_rec)?;
            let rec_sc = dev.alloc_zeros::<u16>(rows.max(1))?;
            let q_conv = dev.alloc_zeros::<u16>(s.q_conv.len())?;
            let k_conv = dev.alloc_zeros::<u16>(s.k_conv.len())?;
            let v_conv = dev.alloc_zeros::<u16>(s.v_conv.len())?;
            if rows > 0 {
                k.launch(
                    "k31_kda_snap_pack_i8",
                    (rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.recurrent))
                        .v(dp(&rec_q))
                        .v(dp(&rec_sc))
                        .v(rows as i32),
                )?;
            }
            k.dtod_async(dp(&q_conv), dp(&s.q_conv), s.q_conv.len() * 2)?;
            k.dtod_async(dp(&k_conv), dp(&s.k_conv), s.k_conv.len() * 2)?;
            k.dtod_async(dp(&v_conv), dp(&s.v_conv), s.v_conv.len() * 2)?;
            kda.push(KdaSnap {
                rec_q,
                rec_sc,
                q_conv,
                k_conv,
                v_conv,
            });
        }

        let kv_b = state.kv_base;
        let mut dsa = Vec::with_capacity(state.dsa.len());
        for d in state.dsa.iter() {
            let (kv_cache, kv_cache_bf12, kv_cache_nvfp4, kv_base) = match state.kv_mode {
                DsaKvMode::Bf16 => {
                    let src = d.kv_cache.as_ref().expect("bf16 kv_cache");
                    let dst = dev.alloc_zeros::<u16>(pos * 576)?;
                    k.dtod_async(dp(&dst), dp(src) + (kv_b * 576 * 2) as u64, pos * 576 * 2)?;
                    (Some(dst), None, None, None)
                }
                DsaKvMode::Bf12 => {
                    let src12 = d.kv_cache_bf12.as_ref().expect("bf12 kv_cache");
                    let srcb = d.kv_base.as_ref().expect("bf12 kv_base");
                    let dst12 = dev.alloc_zeros::<u8>(pos * 864)?;
                    let dstb = dev.alloc_zeros::<u16>(pos)?;
                    k.dtod_async(dp(&dst12), dp(src12) + (kv_b * 864) as u64, pos * 864)?;
                    k.dtod_async(dp(&dstb), dp(srcb) + (kv_b * 2) as u64, pos * 2)?;
                    (None, Some(dst12), None, Some(dstb))
                }
                DsaKvMode::Nvfp4Mla => {
                    let src4 = d.kv_cache_nvfp4.as_ref().expect("nvfp4 kv_cache");
                    let srcb = d.kv_base.as_ref().expect("nvfp4 kv_base");
                    let dst4 = dev.alloc_zeros::<u8>(pos * 384)?;
                    let dstb = dev.alloc_zeros::<u16>(pos)?;
                    k.dtod_async(dp(&dst4), dp(src4) + (kv_b * 384) as u64, pos * 384)?;
                    k.dtod_async(dp(&dstb), dp(srcb) + (kv_b * 2) as u64, pos * 2)?;
                    (None, None, Some(dst4), Some(dstb))
                }
            };
            let (idx_k_cache, idx_k_cache_i8, idx_k_scale) =
                if let (Some(ref src_i8), Some(ref src_sc)) = (&d.idx_k_cache_i8, &d.idx_k_scale) {
                    let dst_i8 = dev.alloc_zeros::<i8>(pos * 128)?;
                    let dst_sc = dev.alloc_zeros::<u16>(pos)?;
                    k.dtod_async(dp(&dst_i8), dp(src_i8) + (kv_b * 128) as u64, pos * 128)?;
                    k.dtod_async(dp(&dst_sc), dp(src_sc) + (kv_b * 2) as u64, pos * 2)?;
                    (None, Some(dst_i8), Some(dst_sc))
                } else {
                    let src_bf = d.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
                    let dst_bf = dev.alloc_zeros::<u16>(pos * 128)?;
                    k.dtod_async(dp(&dst_bf), dp(src_bf) + (kv_b * 128 * 2) as u64, pos * 128 * 2)?;
                    (Some(dst_bf), None, None)
                };
            dsa.push(DsaSnap {
                kv_cache,
                kv_cache_bf12,
                kv_cache_nvfp4,
                kv_base,
                idx_k_cache,
                idx_k_cache_i8,
                idx_k_scale,
            });
        }

        let dspark = if let Some(ref ds) = state.dspark {
            let mut k_ring = Vec::with_capacity(ds.k_ring.len());
            let mut v_ring = Vec::with_capacity(ds.v_ring.len());
            for (kr, vr) in ds.k_ring.iter().zip(ds.v_ring.iter()) {
                let kd = dev.alloc_zeros::<u16>(kr.len())?;
                let vd = dev.alloc_zeros::<u16>(vr.len())?;
                k.dtod_async(dp(&kd), dp(kr), kr.len() * 2)?;
                k.dtod_async(dp(&vd), dp(vr), vr.len() * 2)?;
                k_ring.push(kd);
                v_ring.push(vd);
            }
            let n_arch = ds.ctx_len.min(ds.max_seq_len);
            let kv_dim = ds.kv_heads_local * ds.head_dim;
            let mut k_arch_fp8 = Vec::with_capacity(ds.k_arch_fp8.len());
            let mut k_arch_sc = Vec::with_capacity(ds.k_arch_sc.len());
            let mut v_arch_fp8 = Vec::with_capacity(ds.v_arch_fp8.len());
            let mut v_arch_sc = Vec::with_capacity(ds.v_arch_sc.len());
            if n_arch > 0 {
                for l in 0..ds.k_arch_fp8.len() {
                    let kf = dev.alloc_zeros::<u8>(n_arch * kv_dim)?;
                    let ks = dev.alloc_zeros::<u16>(n_arch * ds.kv_heads_local)?;
                    let vf = dev.alloc_zeros::<u8>(n_arch * kv_dim)?;
                    let vs = dev.alloc_zeros::<u16>(n_arch * ds.kv_heads_local)?;
                    k.dtod_async(dp(&kf), dp(&ds.k_arch_fp8[l]), n_arch * kv_dim)?;
                    k.dtod_async(dp(&ks), dp(&ds.k_arch_sc[l]), n_arch * ds.kv_heads_local * 2)?;
                    k.dtod_async(dp(&vf), dp(&ds.v_arch_fp8[l]), n_arch * kv_dim)?;
                    k.dtod_async(dp(&vs), dp(&ds.v_arch_sc[l]), n_arch * ds.kv_heads_local * 2)?;
                    k_arch_fp8.push(kf);
                    k_arch_sc.push(ks);
                    v_arch_fp8.push(vf);
                    v_arch_sc.push(vs);
                }
            }
            Some(DsparkSnap {
                ctx_len: ds.ctx_len,
                k_ring,
                v_ring,
                k_arch_fp8,
                k_arch_sc,
                v_arch_fp8,
                v_arch_sc,
            })
        } else {
            None
        };

        k.sync()?;
        Ok(Self {
            pos,
            tokens,
            img_digest,
            kv_mode: state.kv_mode,
            kda,
            dsa,
            dspark,
        })
    }

    /// Restore this cached prefix into `state` via stream-ordered async D2D copies.
    pub fn restore(&self, k: &Kimi31Kernels, state: &mut SeqState) -> Result<()> {
        ensure!(self.kv_mode == state.kv_mode, "kimi31 prefix restore kv_mode mismatch");
        ensure!(self.pos <= state.max_seq_len, "kimi31 prefix pos {} > max_seq_len {}", self.pos, state.max_seq_len);
        for (dst, src) in state.kda.iter().zip(self.kda.iter()) {
            let rows = src.rec_q.len() / 128;
            if rows > 0 {
                k.launch(
                    "k31_kda_snap_unpack_i8",
                    (rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&src.rec_q))
                        .v(dp(&src.rec_sc))
                        .v(dp(&dst.recurrent))
                        .v(rows as i32),
                )?;
            }
            k.dtod_async(dp(&dst.q_conv), dp(&src.q_conv), src.q_conv.len() * 2)?;
            k.dtod_async(dp(&dst.k_conv), dp(&src.k_conv), src.k_conv.len() * 2)?;
            k.dtod_async(dp(&dst.v_conv), dp(&src.v_conv), src.v_conv.len() * 2)?;
        }
        let kv_b = state.kv_base;
        let p0 = kv_b / super::state::DSA_PAGE_SIZE;
        let p1 = (kv_b + self.pos) / super::state::DSA_PAGE_SIZE;
        for (dst, src) in state.dsa.iter().zip(self.dsa.iter()) {
            if let (Some(d), Some(s)) = (&dst.kv_cache, &src.kv_cache) {
                k.dtod_async(dp(d) + (kv_b * 576 * 2) as u64, dp(s), s.len() * 2)?;
            }
            if let (Some(d), Some(s)) = (&dst.kv_cache_bf12, &src.kv_cache_bf12) {
                k.dtod_async(dp(d) + (kv_b * 864) as u64, dp(s), s.len())?;
            }
            if let (Some(d), Some(s)) = (&dst.kv_cache_nvfp4, &src.kv_cache_nvfp4) {
                k.dtod_async(dp(d) + (kv_b * 384) as u64, dp(s), s.len())?;
            }
            if let (Some(d), Some(s)) = (&dst.kv_base, &src.kv_base) {
                k.dtod_async(dp(d) + (kv_b * 2) as u64, dp(s), s.len() * 2)?;
            }
            if let (Some(d), Some(s)) = (&dst.idx_k_cache, &src.idx_k_cache) {
                k.dtod_async(dp(d) + (kv_b * 128 * 2) as u64, dp(s), s.len() * 2)?;
            }
            if let (Some(d), Some(s)) = (&dst.idx_k_cache_i8, &src.idx_k_cache_i8) {
                k.dtod_async(dp(d) + (kv_b * 128) as u64, dp(s), s.len())?;
            }
            if let (Some(d), Some(s)) = (&dst.idx_k_scale, &src.idx_k_scale) {
                k.dtod_async(dp(d) + (kv_b * 2) as u64, dp(s), s.len() * 2)?;
            }
            // Rebuild W4 Certified Page Pruning bounds `[p0..p1)` for the restored KV prefix so
            // slab reuse / cross-lane restores never feed stale or zero bounds into `k31_dsa_page_ub`.
            if p1 > p0 && p1 <= dst.max_pages {
                let n_p = (p1 - p0) as u32;
                if let (Some(ref idx_i8), Some(ref idx_sc)) = (&dst.idx_k_cache_i8, &dst.idx_k_scale) {
                    k.launch(
                        "k31_dsa_page_bounds_build_i8",
                        (n_p, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(idx_i8))
                            .v(dp(idx_sc))
                            .v(dp(&dst.idx_page_bounds))
                            .v(0u64)
                            .v(p0 as i32)
                            .v(0i32)
                            .v(dst.max_pages as i32),
                    )?;
                } else if let Some(ref idx_bf) = dst.idx_k_cache {
                    k.launch(
                        "k31_dsa_page_bounds_build",
                        (n_p, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(idx_bf))
                            .v(dp(&dst.idx_page_bounds))
                            .v(0u64)
                            .v(p0 as i32)
                            .v(0i32)
                            .v(dst.max_pages as i32),
                    )?;
                }
            }
        }
        if let (Some(ref mut dst_ds), Some(ref src_ds)) = (&mut state.dspark, &self.dspark) {
            for (dk, sk) in dst_ds.k_ring.iter().zip(src_ds.k_ring.iter()) {
                k.dtod_async(dp(dk), dp(sk), sk.len() * 2)?;
            }
            for (dv, sv) in dst_ds.v_ring.iter().zip(src_ds.v_ring.iter()) {
                k.dtod_async(dp(dv), dp(sv), sv.len() * 2)?;
            }
            // Guard FreeLong archive restore against restoring a >block_cap Lane-0 snapshot onto a
            // smaller Lane 1..7 DSpark archive (FreeLong checks `arch_cap >= ctx_len` and falls
            // back cleanly to the SWA ring when `ctx_len > dst_ds.max_seq_len`).
            if src_ds.ctx_len <= dst_ds.max_seq_len {
                for l in 0..src_ds.k_arch_fp8.len().min(dst_ds.k_arch_fp8.len()) {
                    if src_ds.k_arch_fp8[l].len() <= dst_ds.k_arch_fp8[l].len()
                        && src_ds.k_arch_sc[l].len() <= dst_ds.k_arch_sc[l].len()
                        && src_ds.v_arch_fp8[l].len() <= dst_ds.v_arch_fp8[l].len()
                        && src_ds.v_arch_sc[l].len() <= dst_ds.v_arch_sc[l].len()
                    {
                        k.dtod_async(dp(&dst_ds.k_arch_fp8[l]), dp(&src_ds.k_arch_fp8[l]), src_ds.k_arch_fp8[l].len())?;
                        k.dtod_async(dp(&dst_ds.k_arch_sc[l]), dp(&src_ds.k_arch_sc[l]), src_ds.k_arch_sc[l].len() * 2)?;
                        k.dtod_async(dp(&dst_ds.v_arch_fp8[l]), dp(&src_ds.v_arch_fp8[l]), src_ds.v_arch_fp8[l].len())?;
                        k.dtod_async(dp(&dst_ds.v_arch_sc[l]), dp(&src_ds.v_arch_sc[l]), src_ds.v_arch_sc[l].len() * 2)?;
                    }
                }
            }
            dst_ds.ctx_len = src_ds.ctx_len;
        }
        state.seq_len = self.pos;
        state.last_dsa_score_row = None;
        state.last_dsa_score_kv_len = 0;
        state.last_dsa_verify_scored = false;
        Ok(())
    }

    /// Total GPU device bytes owned by this snapshot (used for live UMA pressure eviction).
    pub fn bytes(&self) -> u64 {
        let mut b = 0u64;
        for s in &self.kda {
            b += (s.rec_q.len() + s.rec_sc.len() * 2 + (s.q_conv.len() + s.k_conv.len() + s.v_conv.len()) * 2) as u64;
        }
        for d in &self.dsa {
            if let Some(ref s) = d.kv_cache {
                b += (s.len() * 2) as u64;
            }
            if let Some(ref s) = d.kv_cache_bf12 {
                b += s.len() as u64;
            }
            if let Some(ref s) = d.kv_cache_nvfp4 {
                b += s.len() as u64;
            }
            if let Some(ref s) = d.kv_base {
                b += (s.len() * 2) as u64;
            }
            if let Some(ref s) = d.idx_k_cache {
                b += (s.len() * 2) as u64;
            }
            if let Some(ref s) = d.idx_k_cache_i8 {
                b += s.len() as u64;
            }
            if let Some(ref s) = d.idx_k_scale {
                b += (s.len() * 2) as u64;
            }
        }
        if let Some(ref ds) = self.dspark {
            for kr in &ds.k_ring {
                b += (kr.len() * 2) as u64;
            }
            for vr in &ds.v_ring {
                b += (vr.len() * 2) as u64;
            }
            for kf in &ds.k_arch_fp8 {
                b += kf.len() as u64;
            }
            for ks in &ds.k_arch_sc {
                b += (ks.len() * 2) as u64;
            }
            for vf in &ds.v_arch_fp8 {
                b += vf.len() as u64;
            }
            for vs in &ds.v_arch_sc {
                b += (vs.len() * 2) as u64;
            }
        }
        b.max(1)
    }
}

/// Deterministic 64-bit digest over VL `(span_start, bf16_embeddings)` splices (`0` when text-only).
pub fn hash_vis_splices(vis_splices: &[(usize, Vec<u16>)]) -> u64 {
    if vis_splices.is_empty() {
        return 0;
    }
    let mut parts_owned: Vec<Vec<u8>> = Vec::with_capacity(vis_splices.len());
    for (start, emb) in vis_splices {
        let mut v = Vec::with_capacity(8 + emb.len() * 2);
        v.extend_from_slice(&(*start as u64).to_le_bytes());
        for &w in emb {
            v.extend_from_slice(&w.to_le_bytes());
        }
        parts_owned.push(v);
    }
    let refs: Vec<&[u8]> = parts_owned.iter().map(|v| v.as_slice()).collect();
    crate::prefix_pool::hash_vl_tag(&refs)
}

/// Pure PFXPOOL3 cost-weighted victim selection over slot descriptors `(pos, lru)`:
/// refuses to evict a slot deeper than `entrant_len` so a short helper never displaces a deep session.
pub fn pick_cost_weighted_victim(slots: &[(usize, u64)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _))| pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru))| (pos, lru))
        .map(|(i, _)| i)
}

/// Pure PFXPOOL3 cost-weighted victim selection with K6 non-evictable pinning (`2612.00909`):
/// skips all `pinned == true` slots so shared system/tool prefixes are never displaced by
/// normal session traffic.
pub fn pick_cost_weighted_victim_unpinned(slots: &[(usize, u64, bool)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _, pinned))| !pinned && pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru, _))| (pos, lru))
        .map(|(i, _)| i)
}

/// Multi-entry cost-weighted, VL-safe, UMA-pressure-aware prefix-cache pool (`slot`-indexed for TP lockstep)
/// with K6 Shared System Prompt Pinning (`2612.00909`).
pub struct PrefixCache {
    slots: Vec<Option<Snap>>,
    lru: Vec<u64>,
    pinned: Vec<bool>,
    hits: Vec<u64>,
    max_pinned: usize,
    tick: u64,
}

impl PrefixCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let max_pinned = if cap >= 8 {
            (cap / 4).clamp(2, 4)
        } else if cap >= 2 {
            (cap / 2).min(2).max(1)
        } else {
            0
        };
        Self {
            slots: (0..cap).map(|_| None).collect(),
            lru: vec![0u64; cap],
            pinned: vec![false; cap],
            hits: vec![0u64; cap],
            max_pinned,
            tick: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub fn is_pinned(&self, slot: usize) -> bool {
        self.pinned.get(slot).copied().unwrap_or(false)
    }

    pub fn pinned_count(&self) -> usize {
        self.slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| s.is_some() && self.pinned[i])
            .count()
    }

    /// Find the longest exact cached prefix STRICTLY SHORTER than `prompt.len()` matching `img_digest`,
    /// ensuring at least 1 prompt token remains to produce next-token logits.
    pub fn lookup(&mut self, prompt: &[u32], img_digest: u64) -> Option<(usize, usize)> {
        self.lookup_with_pin(prompt, img_digest).map(|(slot, pos, _)| (slot, pos))
    }

    /// Same as `lookup`, also reporting whether the matched slot is pinned (and auto-promoting
    /// hot prefixes hit `>= 2` times into the pinned tier when capacity permits).
    pub fn lookup_with_pin(&mut self, prompt: &[u32], img_digest: u64) -> Option<(usize, usize, bool)> {
        self.lookup_with_pin_prefix_digest(prompt, |_| img_digest)
    }

    /// VL-aware prefix lookup matching each cached snapshot `sn` against `digest_for_len(sn.pos)`:
    /// allows text-only system prompts (`digest = 0`) and prior-turn multimodal prefixes to hit
    /// cleanly even when later turns introduce additional images, while strictly isolating
    /// distinct images at overlapping spans.
    pub fn lookup_with_pin_prefix_digest(
        &mut self,
        prompt: &[u32],
        digest_for_len: impl Fn(usize) -> u64,
    ) -> Option<(usize, usize, bool)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos > 0
                    && sn.pos < prompt.len()
                    && sn.img_digest == digest_for_len(sn.pos)
                    && prompt[..sn.pos] == sn.tokens[..sn.pos]
                {
                    if best.map_or(true, |(_, bp)| sn.pos > bp) {
                        best = Some((i, sn.pos));
                    }
                }
            }
        }
        let (slot, pos) = best?;
        self.tick += 1;
        self.lru[slot] = self.tick;
        self.hits[slot] = self.hits[slot].saturating_add(1);
        if !self.pinned[slot] && self.hits[slot] >= 2 && self.pinned_count() < self.max_pinned {
            self.pinned[slot] = true;
        }
        Some((slot, pos, self.pinned[slot]))
    }

    pub fn get(&self, slot: usize) -> Option<&Snap> {
        self.slots.get(slot).and_then(|s| s.as_ref())
    }

    /// Choose a slot for saving `(prompt, img_digest)` using PFXPOOL3 cost-weighted retention
    /// (unpinned session checkpoint; never displaces a pinned system/tool prefix).
    pub fn pick_slot(&mut self, prompt: &[u32], img_digest: u64) -> Option<usize> {
        self.pick_slot_with_pin(prompt, img_digest, false)
    }

    /// Choose a slot for saving `(prompt, img_digest)`.
    /// When `pin == true` (shared system/tool preamble), caps pinned slots at `max_pinned`
    /// (rotating oldest-LRU pinned slot if full) so pinned prefixes never starve session slots.
    pub fn pick_slot_with_pin(&mut self, prompt: &[u32], img_digest: u64, pin: bool) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.img_digest == img_digest && sn.tokens == prompt {
                    self.tick += 1;
                    self.lru[i] = self.tick;
                    if pin && !self.pinned[i] && self.pinned_count() < self.max_pinned {
                        self.pinned[i] = true;
                    }
                    return Some(i);
                }
            }
        }
        if pin {
            if self.max_pinned == 0 {
                return None;
            }
            if self.pinned_count() >= self.max_pinned {
                // Rotate oldest-LRU pinned slot so pinned tier never consumes session capacity
                let victim = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| (s.is_some() && self.pinned[i]).then_some((i, self.lru[i])))
                    .min_by_key(|&(_, u)| u)
                    .map(|(i, _)| i)?;
                self.tick += 1;
                self.lru[victim] = self.tick;
                return Some(victim);
            }
            if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
                self.tick += 1;
                self.lru[i] = self.tick;
                return Some(i);
            }
            // Pool full but below max_pinned: reclaim shortest/oldest unpinned slot for the shared prefix
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| {
                    if !self.pinned[i] {
                        Some((i, s.as_ref().map_or(0, |sn| sn.pos), self.lru[i]))
                    } else {
                        None
                    }
                })
                .min_by_key(|&(_, pos, u)| (pos, u))
                .map(|(i, _, _)| i)?;
            self.tick += 1;
            self.lru[victim] = self.tick;
            return Some(victim);
        }

        if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
            self.tick += 1;
            self.lru[i] = self.tick;
            return Some(i);
        }
        let desc: Vec<(usize, u64, bool)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_ref().map_or(0, |sn| sn.pos), self.lru[i], self.pinned[i]))
            .collect();
        let victim = pick_cost_weighted_victim_unpinned(&desc, prompt.len())?;
        self.tick += 1;
        self.lru[victim] = self.tick;
        Some(victim)
    }

    pub fn store_slot(&mut self, slot: usize, snap: Snap) {
        self.store_slot_pinned(slot, snap, false);
    }

    pub fn store_slot_pinned(&mut self, slot: usize, snap: Snap, pin: bool) {
        if slot >= self.slots.len() {
            self.slots.resize_with(slot + 1, || None);
            self.lru.resize(slot + 1, 0);
            self.pinned.resize(slot + 1, false);
            self.hits.resize(slot + 1, 0);
        }
        self.tick += 1;
        self.lru[slot] = self.tick;
        self.pinned[slot] = pin;
        self.hits[slot] = 0;
        self.slots[slot] = Some(snap);
    }

    pub fn drop_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if let Some(s) = self.slots.get_mut(slot) {
                *s = None;
            }
            if let Some(p) = self.pinned.get_mut(slot) {
                *p = false;
            }
            if let Some(h) = self.hits.get_mut(slot) {
                *h = 0;
            }
        }
    }

    /// Two-tier UMA pressure eviction: evicts oldest-LRU UNPINNED slots first, and only touches
    /// pinned system/tool prefixes as an absolute OOM last resort.
    /// Returns the evicted slot indices so TP ranks drop the identical slots in lockstep.
    pub fn evict_for_pressure(&mut self, deficit: u64) -> Vec<usize> {
        if deficit == 0 {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        for allow_pinned in [false, true] {
            while freed < deficit {
                let victim = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| {
                        if s.is_some() && (allow_pinned || !self.pinned[i]) {
                            Some((i, self.lru[i]))
                        } else {
                            None
                        }
                    })
                    .min_by_key(|&(_, u)| u)
                    .map(|(i, _)| i);
                let Some(slot) = victim else { break };
                if let Some(old) = self.slots[slot].take() {
                    self.pinned[slot] = false;
                    self.hits[slot] = 0;
                    freed = freed.saturating_add(old.bytes());
                    evicted.push(slot);
                }
            }
            if freed >= deficit {
                break;
            }
        }
        evicted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_weighted_victim_protects_deep_sessions_from_short_prompts() {
        let slots = vec![(100_000, 1), (50_000, 2), (2_000, 5), (2_000, 3)];
        assert_eq!(pick_cost_weighted_victim(&slots, 500), None);
        assert_eq!(pick_cost_weighted_victim(&slots, 4_000), Some(3));
    }

    #[test]
    fn cost_weighted_victim_unpinned_never_evicts_pinned_system_prefix() {
        // Slot 0 is a short (256-tok) pinned system prefix with oldest LRU; slot 1 is deeper unpinned.
        let slots = vec![(256, 1, true), (2_000, 2, false), (50_000, 3, false)];
        // A 1000-tok entrant cannot displace slot 0 (pinned) or slot 1 (deeper)
        assert_eq!(pick_cost_weighted_victim_unpinned(&slots, 1_000), None);
        // A 4000-tok entrant displaces slot 1, leaving pinned slot 0 untouched
        assert_eq!(pick_cost_weighted_victim_unpinned(&slots, 4_000), Some(1));
        // Even if all slots are pinned, returns None
        let all_pinned = vec![(128, 1, true), (256, 2, true)];
        assert_eq!(pick_cost_weighted_victim_unpinned(&all_pinned, 100_000), None);
    }

    #[test]
    fn vis_splice_digest_isolates_distinct_images_and_matches_identical() {
        assert_eq!(hash_vis_splices(&[]), 0);
        let a = vec![(10usize, vec![1u16, 2, 3, 4])];
        let b = vec![(10usize, vec![1u16, 2, 3, 5])];
        let da = hash_vis_splices(&a);
        let db = hash_vis_splices(&b);
        assert_ne!(da, 0);
        assert_ne!(da, db);
        assert_eq!(da, hash_vis_splices(&a));
    }
}
