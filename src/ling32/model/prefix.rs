//! Hybrid prefix-cache snapshot & multi-entry LRU pool for Ling-3.2:
//! saves & restores all 35 KDA recurrent states + 3× conv1d rings + 7 compressed MLA latent KV prefixes
//! (BF16 or FP8) + Layer-42 MTP latent KV prefix via stream-ordered async D2D copies (AGENTS §2.3).

use super::Lane;
use crate::ling32::gpu::{dp, Ling32Kernels};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

pub struct Snap {
    pub pos: usize,
    pub last_pos_3d: [i32; 3],
    pub tokens: Vec<u32>,
    /// Deterministic VL vision-splice digest (`0` for text-only; isolates distinct images cleanly).
    pub img_digest: u64,
    pub kda_state: CudaSlice<f32>,
    pub kda_conv: CudaSlice<f32>,
    pub mla_kv: Option<CudaSlice<u16>>,
    pub mtp_kv: Option<CudaSlice<u16>>,
    pub mla_kv_u8: Option<CudaSlice<u8>>,
    pub mla_kv_scale: Option<CudaSlice<f32>>,
    pub mla_kv_base: Option<CudaSlice<u16>>,
    pub mla_kv_nv4_meta: Option<CudaSlice<u64>>,
    pub mtp_kv_u8: Option<CudaSlice<u8>>,
    pub mtp_kv_scale: Option<CudaSlice<f32>>,
    pub mtp_kv_base: Option<CudaSlice<u16>>,
    pub mtp_kv_nv4_meta: Option<CudaSlice<u64>>,
    pub last_hidden: CudaSlice<u16>,
}

impl Snap {
    pub fn alloc(dev: &Arc<CudaDevice>, lane: &Lane) -> Result<Self> {
        let mla_kv = match &lane.mla_kv {
            Some(s) => Some(dev.alloc_zeros::<u16>(s.len())?),
            None => None,
        };
        let mtp_kv = match &lane.mtp_kv {
            Some(s) => Some(dev.alloc_zeros::<u16>(s.len())?),
            None => None,
        };
        let mla_kv_u8 = match &lane.mla_kv_u8 {
            Some(s) => Some(dev.alloc_zeros::<u8>(s.len())?),
            None => None,
        };
        let mla_kv_scale = match &lane.mla_kv_scale {
            Some(s) => Some(dev.alloc_zeros::<f32>(s.len())?),
            None => None,
        };
        let mla_kv_base = match &lane.mla_kv_base {
            Some(s) => Some(dev.alloc_zeros::<u16>(s.len())?),
            None => None,
        };
        let mla_kv_nv4_meta = match &lane.mla_kv_nv4_meta {
            Some(s) => Some(dev.alloc_zeros::<u64>(s.len())?),
            None => None,
        };
        let mtp_kv_u8 = match &lane.mtp_kv_u8 {
            Some(s) => Some(dev.alloc_zeros::<u8>(s.len())?),
            None => None,
        };
        let mtp_kv_scale = match &lane.mtp_kv_scale {
            Some(s) => Some(dev.alloc_zeros::<f32>(s.len())?),
            None => None,
        };
        let mtp_kv_base = match &lane.mtp_kv_base {
            Some(s) => Some(dev.alloc_zeros::<u16>(s.len())?),
            None => None,
        };
        let mtp_kv_nv4_meta = match &lane.mtp_kv_nv4_meta {
            Some(s) => Some(dev.alloc_zeros::<u64>(s.len())?),
            None => None,
        };
        Ok(Self {
            pos: 0,
            last_pos_3d: [0, 0, 0],
            tokens: Vec::new(),
            img_digest: 0,
            kda_state: dev.alloc_zeros::<f32>(lane.kda_state.len())?,
            kda_conv: dev.alloc_zeros::<f32>(lane.kda_conv.len())?,
            mla_kv,
            mtp_kv,
            mla_kv_u8,
            mla_kv_scale,
            mla_kv_base,
            mla_kv_nv4_meta,
            mtp_kv_u8,
            mtp_kv_scale,
            mtp_kv_base,
            mtp_kv_nv4_meta,
            last_hidden: dev.alloc_zeros::<u16>(lane.last_hidden.len())?,
        })
    }

    pub fn save(&mut self, k: &Ling32Kernels, lane: &Lane) -> Result<()> {
        k.dtod_async(dp(&self.kda_state), dp(&lane.kda_state), lane.kda_state.len() * 4)?;
        k.dtod_async(dp(&self.kda_conv), dp(&lane.kda_conv), lane.kda_conv.len() * 4)?;
        if let (Some(dst), Some(src)) = (&self.mla_kv, &lane.mla_kv) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv, &lane.mtp_kv) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_u8, &lane.mla_kv_u8) {
            k.dtod_async(dp(dst), dp(src), src.len())?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_scale, &lane.mla_kv_scale) {
            k.dtod_async(dp(dst), dp(src), src.len() * 4)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_base, &lane.mla_kv_base) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_nv4_meta, &lane.mla_kv_nv4_meta) {
            k.dtod_async(dp(dst), dp(src), src.len() * 8)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_u8, &lane.mtp_kv_u8) {
            k.dtod_async(dp(dst), dp(src), src.len())?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_scale, &lane.mtp_kv_scale) {
            k.dtod_async(dp(dst), dp(src), src.len() * 4)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_base, &lane.mtp_kv_base) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_nv4_meta, &lane.mtp_kv_nv4_meta) {
            k.dtod_async(dp(dst), dp(src), src.len() * 8)?;
        }
        k.dtod_async(dp(&self.last_hidden), dp(&lane.last_hidden), lane.last_hidden.len() * 2)?;
        self.pos = lane.pos;
        self.last_pos_3d = lane.last_pos_3d;
        Ok(())
    }

    pub fn restore(&self, k: &Ling32Kernels, lane: &mut Lane, pos: usize) -> Result<()> {
        k.dtod_async(dp(&lane.kda_state), dp(&self.kda_state), lane.kda_state.len() * 4)?;
        k.dtod_async(dp(&lane.kda_conv), dp(&self.kda_conv), lane.kda_conv.len() * 4)?;
        if let (Some(dst), Some(src)) = (&lane.mla_kv, &self.mla_kv) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv, &self.mtp_kv) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_u8, &self.mla_kv_u8) {
            k.dtod_async(dp(dst), dp(src), src.len())?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_scale, &self.mla_kv_scale) {
            k.dtod_async(dp(dst), dp(src), src.len() * 4)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_base, &self.mla_kv_base) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_nv4_meta, &self.mla_kv_nv4_meta) {
            k.dtod_async(dp(dst), dp(src), src.len() * 8)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_u8, &self.mtp_kv_u8) {
            k.dtod_async(dp(dst), dp(src), src.len())?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_scale, &self.mtp_kv_scale) {
            k.dtod_async(dp(dst), dp(src), src.len() * 4)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_base, &self.mtp_kv_base) {
            k.dtod_async(dp(dst), dp(src), src.len() * 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_nv4_meta, &self.mtp_kv_nv4_meta) {
            k.dtod_async(dp(dst), dp(src), src.len() * 8)?;
        }
        k.dtod_async(dp(&lane.last_hidden), dp(&self.last_hidden), lane.last_hidden.len() * 2)?;
        lane.pos = pos;
        lane.last_pos_3d = self.last_pos_3d;
        Ok(())
    }

    /// Total GPU device bytes owned by this snapshot (for UMA pressure eviction).
    pub fn bytes(&self) -> u64 {
        let mut b = (self.kda_state.len() * 4 + self.kda_conv.len() * 4 + self.last_hidden.len() * 2) as u64;
        if let Some(s) = &self.mla_kv { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mtp_kv { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mla_kv_u8 { b += s.len() as u64; }
        if let Some(s) = &self.mla_kv_scale { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.mla_kv_base { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mla_kv_nv4_meta { b += (s.len() * 8) as u64; }
        if let Some(s) = &self.mtp_kv_u8 { b += s.len() as u64; }
        if let Some(s) = &self.mtp_kv_scale { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.mtp_kv_base { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mtp_kv_nv4_meta { b += (s.len() * 8) as u64; }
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

/// Multi-entry cost-weighted, VL-safe, UMA-pressure-aware prefix-cache pool (`slot`-indexed for exact head/node lockstep).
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

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// Find the longest exact cached prefix (`<= prompt.len()`) matching `img_digest`, returning `(slot, pos)`.
    pub fn lookup(&mut self, prompt: &[u32], img_digest: u64) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos > 0
                    && sn.img_digest == img_digest
                    && sn.pos <= prompt.len()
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

    /// Choose a slot for saving `(prompt, img_digest)` using PFXPOOL3 cost-weighted retention:
    /// reuses an exact match, else an empty slot, else the shallowest (tiebreak: oldest LRU) slot
    /// with `pos <= prompt.len()`. Returns `None` when every occupied slot is deeper than `prompt`.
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

    /// Evict oldest-LRU slots until at least `deficit` device bytes are freed (for UMA pressure relief).
    /// Returns the evicted slot indices so TP ranks can drop the identical slots in lockstep.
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

    pub fn ensure_slot<'a>(&'a mut self, slot: usize, dev: &Arc<CudaDevice>, lane: &Lane) -> Result<&'a mut Snap> {
        if self.slots[slot].is_none() {
            self.slots[slot] = Some(Snap::alloc(dev, lane)?);
        }
        Ok(self.slots[slot].as_mut().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_weighted_victim_protects_deep_sessions_from_short_prompts() {
        let slots = vec![(100_000, 1), (50_000, 2), (2_000, 5), (2_000, 3)];
        // A 500-token helper cannot displace any deeper entry
        assert_eq!(pick_cost_weighted_victim(&slots, 500), None);
        // A 4,000-token prompt evicts the older 2,000-token slot (index 3), never the 100K/50K ones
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
