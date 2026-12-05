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
use crate::kimi31::gpu::{dp, Kimi31Kernels};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

struct KdaSnap {
    recurrent: CudaSlice<f32>,
    q_conv: CudaSlice<u16>,
    k_conv: CudaSlice<u16>,
    v_conv: CudaSlice<u16>,
}

struct DsaSnap {
    kv_cache: Option<CudaSlice<u16>>,
    kv_cache_bf12: Option<CudaSlice<u8>>,
    kv_base: Option<CudaSlice<u16>>,
    idx_k_cache: CudaSlice<u16>,
}

struct DsparkSnap {
    ctx_len: usize,
    k_ring: Vec<CudaSlice<u16>>,
    v_ring: Vec<CudaSlice<u16>>,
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
            let recurrent = dev.alloc_zeros::<f32>(s.recurrent.len())?;
            let q_conv = dev.alloc_zeros::<u16>(s.q_conv.len())?;
            let k_conv = dev.alloc_zeros::<u16>(s.k_conv.len())?;
            let v_conv = dev.alloc_zeros::<u16>(s.v_conv.len())?;
            k.dtod_async(dp(&recurrent), dp(&s.recurrent), s.recurrent.len() * 4)?;
            k.dtod_async(dp(&q_conv), dp(&s.q_conv), s.q_conv.len() * 2)?;
            k.dtod_async(dp(&k_conv), dp(&s.k_conv), s.k_conv.len() * 2)?;
            k.dtod_async(dp(&v_conv), dp(&s.v_conv), s.v_conv.len() * 2)?;
            kda.push(KdaSnap {
                recurrent,
                q_conv,
                k_conv,
                v_conv,
            });
        }

        let mut dsa = Vec::with_capacity(state.dsa.len());
        for d in &state.dsa {
            let (kv_cache, kv_cache_bf12, kv_base) = match state.kv_mode {
                DsaKvMode::Bf16 => {
                    let src = d.kv_cache.as_ref().expect("bf16 kv_cache");
                    let dst = dev.alloc_zeros::<u16>(pos * 576)?;
                    k.dtod_async(dp(&dst), dp(src), pos * 576 * 2)?;
                    (Some(dst), None, None)
                }
                DsaKvMode::Bf12 => {
                    let src12 = d.kv_cache_bf12.as_ref().expect("bf12 kv_cache");
                    let srcb = d.kv_base.as_ref().expect("bf12 kv_base");
                    let dst12 = dev.alloc_zeros::<u8>(pos * 864)?;
                    let dstb = dev.alloc_zeros::<u16>(pos)?;
                    k.dtod_async(dp(&dst12), dp(src12), pos * 864)?;
                    k.dtod_async(dp(&dstb), dp(srcb), pos * 2)?;
                    (None, Some(dst12), Some(dstb))
                }
            };
            let idx_k_cache = dev.alloc_zeros::<u16>(pos * 128)?;
            k.dtod_async(dp(&idx_k_cache), dp(&d.idx_k_cache), pos * 128 * 2)?;
            dsa.push(DsaSnap {
                kv_cache,
                kv_cache_bf12,
                kv_base,
                idx_k_cache,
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
            Some(DsparkSnap {
                ctx_len: ds.ctx_len,
                k_ring,
                v_ring,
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
            k.dtod_async(dp(&dst.recurrent), dp(&src.recurrent), src.recurrent.len() * 4)?;
            k.dtod_async(dp(&dst.q_conv), dp(&src.q_conv), src.q_conv.len() * 2)?;
            k.dtod_async(dp(&dst.k_conv), dp(&src.k_conv), src.k_conv.len() * 2)?;
            k.dtod_async(dp(&dst.v_conv), dp(&src.v_conv), src.v_conv.len() * 2)?;
        }
        for (dst, src) in state.dsa.iter().zip(self.dsa.iter()) {
            if let (Some(d), Some(s)) = (&dst.kv_cache, &src.kv_cache) {
                k.dtod_async(dp(d), dp(s), s.len() * 2)?;
            }
            if let (Some(d), Some(s)) = (&dst.kv_cache_bf12, &src.kv_cache_bf12) {
                k.dtod_async(dp(d), dp(s), s.len())?;
            }
            if let (Some(d), Some(s)) = (&dst.kv_base, &src.kv_base) {
                k.dtod_async(dp(d), dp(s), s.len() * 2)?;
            }
            k.dtod_async(dp(&dst.idx_k_cache), dp(&src.idx_k_cache), src.idx_k_cache.len() * 2)?;
        }
        if let (Some(ref mut dst_ds), Some(ref src_ds)) = (&mut state.dspark, &self.dspark) {
            for (dk, sk) in dst_ds.k_ring.iter().zip(src_ds.k_ring.iter()) {
                k.dtod_async(dp(dk), dp(sk), sk.len() * 2)?;
            }
            for (dv, sv) in dst_ds.v_ring.iter().zip(src_ds.v_ring.iter()) {
                k.dtod_async(dp(dv), dp(sv), sv.len() * 2)?;
            }
            dst_ds.ctx_len = src_ds.ctx_len;
        }
        state.seq_len = self.pos;
        Ok(())
    }

    /// Total GPU device bytes owned by this snapshot (used for live UMA pressure eviction).
    pub fn bytes(&self) -> u64 {
        let mut b = 0u64;
        for s in &self.kda {
            b += (s.recurrent.len() * 4 + (s.q_conv.len() + s.k_conv.len() + s.v_conv.len()) * 2) as u64;
        }
        for d in &self.dsa {
            if let Some(ref s) = d.kv_cache {
                b += (s.len() * 2) as u64;
            }
            if let Some(ref s) = d.kv_cache_bf12 {
                b += s.len() as u64;
            }
            if let Some(ref s) = d.kv_base {
                b += (s.len() * 2) as u64;
            }
            b += (d.idx_k_cache.len() * 2) as u64;
        }
        if let Some(ref ds) = self.dspark {
            for kr in &ds.k_ring {
                b += (kr.len() * 2) as u64;
            }
            for vr in &ds.v_ring {
                b += (vr.len() * 2) as u64;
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

/// Multi-entry cost-weighted, VL-safe, UMA-pressure-aware prefix-cache pool (`slot`-indexed for TP lockstep).
pub struct PrefixCache {
    slots: Vec<Option<Snap>>,
    lru: Vec<u64>,
    tick: u64,
}

impl PrefixCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: (0..cap).map(|_| None).collect(),
            lru: vec![0u64; cap],
            tick: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// Find the longest exact cached prefix STRICTLY SHORTER than `prompt.len()` matching `img_digest`,
    /// ensuring at least 1 prompt token remains to produce next-token logits.
    pub fn lookup(&mut self, prompt: &[u32], img_digest: u64) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos > 0
                    && sn.img_digest == img_digest
                    && sn.pos < prompt.len()
                    && prompt[..sn.pos] == sn.tokens[..sn.pos]
                {
                    if best.map_or(true, |(_, bp)| sn.pos > bp) {
                        best = Some((i, sn.pos));
                    }
                }
            }
        }
        if let Some((slot, _)) = best {
            self.tick += 1;
            self.lru[slot] = self.tick;
        }
        best
    }

    pub fn get(&self, slot: usize) -> Option<&Snap> {
        self.slots.get(slot).and_then(|s| s.as_ref())
    }

    /// Choose a slot for saving `(prompt, img_digest)` using PFXPOOL3 cost-weighted retention.
    pub fn pick_slot(&mut self, prompt: &[u32], img_digest: u64) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.img_digest == img_digest && sn.tokens == prompt {
                    self.tick += 1;
                    self.lru[i] = self.tick;
                    return Some(i);
                }
            }
        }
        if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
            self.tick += 1;
            self.lru[i] = self.tick;
            return Some(i);
        }
        let desc: Vec<(usize, u64)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_ref().map_or(0, |sn| sn.pos), self.lru[i]))
            .collect();
        let victim = pick_cost_weighted_victim(&desc, prompt.len())?;
        self.tick += 1;
        self.lru[victim] = self.tick;
        Some(victim)
    }

    pub fn store_slot(&mut self, slot: usize, snap: Snap) {
        if slot >= self.slots.len() {
            self.slots.resize_with(slot + 1, || None);
            self.lru.resize(slot + 1, 0);
        }
        self.tick += 1;
        self.lru[slot] = self.tick;
        self.slots[slot] = Some(snap);
    }

    pub fn drop_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if let Some(s) = self.slots.get_mut(slot) {
                *s = None;
            }
        }
    }

    /// Evict oldest-LRU slots until at least `deficit` device bytes are freed (for UMA pressure relief).
    /// Returns the evicted slot indices so TP ranks drop the identical slots in lockstep.
    pub fn evict_for_pressure(&mut self, deficit: u64) -> Vec<usize> {
        if deficit == 0 {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        while freed < deficit {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|_| (i, self.lru[i])))
                .min_by_key(|&(_, u)| u)
                .map(|(i, _)| i);
            let Some(slot) = victim else { break };
            if let Some(old) = self.slots[slot].take() {
                freed = freed.saturating_add(old.bytes());
                evicted.push(slot);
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
