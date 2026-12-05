//! Prefix-cache snapshot & cost-weighted, UMA-pressure-aware LRU pool for Flint 1.1:
//! saves & restores ONLY `[0..pos]` on the 14 full-attention layers and `[0..pos.min(SWA_RING_CAP)]`
//! on the 35 sliding-window layers + `last_hidden` via stream-ordered async D2D copies (AGENTS §2.3).

use super::{KvMode, KvSlab, Lane};
use crate::flint::gpu::{dp, FlintKernels};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

pub struct LayerSnap {
    pub k_bf16: Option<CudaSlice<u16>>,
    pub v_bf16: Option<CudaSlice<u16>>,
    pub k_u8: Option<CudaSlice<u8>>,
    pub v_u8: Option<CudaSlice<u8>>,
    pub k_meta: Option<CudaSlice<u8>>,
    pub v_meta: Option<CudaSlice<u8>>,
    pub k_f32: Option<CudaSlice<f32>>,
    pub v_f32: Option<CudaSlice<f32>>,
    pub cap: usize,
    pub nkv: usize,
    pub kv_mode: KvMode,
}

impl LayerSnap {
    fn alloc(dev: &Arc<CudaDevice>, cap: usize, nkv: usize, kv_mode: KvMode) -> Result<Self> {
        let heads = cap * nkv;
        match kv_mode {
            KvMode::Bf16 => Ok(Self {
                k_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                v_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                k_u8: None,
                v_u8: None,
                k_meta: None,
                v_meta: None,
                k_f32: None,
                v_f32: None,
                cap,
                nkv,
                kv_mode,
            }),
            KvMode::Bf12 => Ok(Self {
                k_bf16: None,
                v_bf16: None,
                k_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                v_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                k_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                v_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                k_f32: None,
                v_f32: None,
                cap,
                nkv,
                kv_mode,
            }),
            KvMode::Fp8 => Ok(Self {
                k_bf16: None,
                v_bf16: None,
                k_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                v_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                k_meta: None,
                v_meta: None,
                k_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                v_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                cap,
                nkv,
                kv_mode,
            }),
        }
    }

    fn bytes(&self) -> u64 {
        let mut b = 0u64;
        if let Some(s) = &self.k_bf16 { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.v_bf16 { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.k_u8 { b += s.len() as u64; }
        if let Some(s) = &self.v_u8 { b += s.len() as u64; }
        if let Some(s) = &self.k_meta { b += s.len() as u64; }
        if let Some(s) = &self.v_meta { b += s.len() as u64; }
        if let Some(s) = &self.k_f32 { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.v_f32 { b += (s.len() * 4) as u64; }
        b
    }
}

pub struct Snap {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerSnap>,
    pub last_hidden: CudaSlice<u16>,
    pub df2: Option<crate::flint::dflash2::Df2Snap>,
}

impl Snap {
    pub fn alloc(dev: &Arc<CudaDevice>, lane: &Lane) -> Result<Self> {
        let slab: &KvSlab = &lane.slab;
        let mut layers = Vec::with_capacity(slab.layers.len());
        for lk in &slab.layers {
            layers.push(LayerSnap::alloc(dev, lk.kv_cap, slab.nkv, slab.kv_mode)?);
        }
        let last_hidden = dev.alloc_zeros::<u16>(lane.last_hidden.len())?;
        dev.synchronize()?;
        Ok(Self {
            pos: 0,
            tokens: Vec::new(),
            layers,
            last_hidden,
            df2: None,
        })
    }

    pub fn save(&mut self, k: &FlintKernels, lane: &Lane) -> Result<()> {
        let pos = lane.pos;
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter_mut().zip(lane.slab.layers.iter()) {
            let slots = if lk.is_sliding { pos.min(lk.kv_cap) } else { pos.min(lk.kv_cap) };
            let heads = slots * ls.nkv;
            if heads > 0 {
                let base_h = lid * lk.kv_cap * ls.nkv;
                match ls.kv_mode {
                    KvMode::Bf16 => {
                        let off_b = (base_h * 128 * 2) as u64;
                        let len_b = heads * 128 * 2;
                        k.dtod_async(dp(ls.k_bf16.as_ref().unwrap()), dp(lk.k_bf16.as_ref().unwrap()) + off_b, len_b)?;
                        k.dtod_async(dp(ls.v_bf16.as_ref().unwrap()), dp(lk.v_bf16.as_ref().unwrap()) + off_b, len_b)?;
                    }
                    KvMode::Bf12 => {
                        let off_u8 = (base_h * 192) as u64;
                        let off_m = base_h as u64;
                        k.dtod_async(dp(ls.k_u8.as_ref().unwrap()), dp(lk.k_u8.as_ref().unwrap()) + off_u8, heads * 192)?;
                        k.dtod_async(dp(ls.v_u8.as_ref().unwrap()), dp(lk.v_u8.as_ref().unwrap()) + off_u8, heads * 192)?;
                        k.dtod_async(dp(ls.k_meta.as_ref().unwrap()), dp(lk.k_meta.as_ref().unwrap()) + off_m, heads)?;
                        k.dtod_async(dp(ls.v_meta.as_ref().unwrap()), dp(lk.v_meta.as_ref().unwrap()) + off_m, heads)?;
                    }
                    KvMode::Fp8 => {
                        let off_u8 = (base_h * 128) as u64;
                        let off_f = (base_h * 4) as u64;
                        k.dtod_async(dp(ls.k_u8.as_ref().unwrap()), dp(lk.k_u8.as_ref().unwrap()) + off_u8, heads * 128)?;
                        k.dtod_async(dp(ls.v_u8.as_ref().unwrap()), dp(lk.v_u8.as_ref().unwrap()) + off_u8, heads * 128)?;
                        k.dtod_async(dp(ls.k_f32.as_ref().unwrap()), dp(lk.k_f32.as_ref().unwrap()) + off_f, heads * 4)?;
                        k.dtod_async(dp(ls.v_f32.as_ref().unwrap()), dp(lk.v_f32.as_ref().unwrap()) + off_f, heads * 4)?;
                    }
                }
            }
        }
        k.dtod_async(dp(&self.last_hidden), dp(&lane.last_hidden), lane.last_hidden.len() * 2)?;
        self.pos = pos;
        Ok(())
    }

    pub fn restore(&self, k: &FlintKernels, lane: &mut Lane, pos: usize) -> Result<()> {
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter().zip(lane.slab.layers.iter()) {
            let slots = if lk.is_sliding { self.pos.min(lk.kv_cap) } else { pos.min(lk.kv_cap) };
            let heads = slots * ls.nkv;
            if heads > 0 {
                let base_h = lid * lk.kv_cap * ls.nkv;
                match ls.kv_mode {
                    KvMode::Bf16 => {
                        let off_b = (base_h * 128 * 2) as u64;
                        let len_b = heads * 128 * 2;
                        k.dtod_async(dp(lk.k_bf16.as_ref().unwrap()) + off_b, dp(ls.k_bf16.as_ref().unwrap()), len_b)?;
                        k.dtod_async(dp(lk.v_bf16.as_ref().unwrap()) + off_b, dp(ls.v_bf16.as_ref().unwrap()), len_b)?;
                    }
                    KvMode::Bf12 => {
                        let off_u8 = (base_h * 192) as u64;
                        let off_m = base_h as u64;
                        k.dtod_async(dp(lk.k_u8.as_ref().unwrap()) + off_u8, dp(ls.k_u8.as_ref().unwrap()), heads * 192)?;
                        k.dtod_async(dp(lk.v_u8.as_ref().unwrap()) + off_u8, dp(ls.v_u8.as_ref().unwrap()), heads * 192)?;
                        k.dtod_async(dp(lk.k_meta.as_ref().unwrap()) + off_m, dp(ls.k_meta.as_ref().unwrap()), heads)?;
                        k.dtod_async(dp(lk.v_meta.as_ref().unwrap()) + off_m, dp(ls.v_meta.as_ref().unwrap()), heads)?;
                    }
                    KvMode::Fp8 => {
                        let off_u8 = (base_h * 128) as u64;
                        let off_f = (base_h * 4) as u64;
                        k.dtod_async(dp(lk.k_u8.as_ref().unwrap()) + off_u8, dp(ls.k_u8.as_ref().unwrap()), heads * 128)?;
                        k.dtod_async(dp(lk.v_u8.as_ref().unwrap()) + off_u8, dp(ls.v_u8.as_ref().unwrap()), heads * 128)?;
                        k.dtod_async(dp(lk.k_f32.as_ref().unwrap()) + off_f, dp(ls.k_f32.as_ref().unwrap()), heads * 4)?;
                        k.dtod_async(dp(lk.v_f32.as_ref().unwrap()) + off_f, dp(ls.v_f32.as_ref().unwrap()), heads * 4)?;
                    }
                }
            }
        }
        if pos == self.pos {
            k.dtod_async(dp(&lane.last_hidden), dp(&self.last_hidden), lane.last_hidden.len() * 2)?;
        }
        lane.pos = pos;
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        let kv_b: u64 = self.layers.iter().map(LayerSnap::bytes).sum();
        let df2_b: u64 = self.df2.as_ref().map_or(0, |d| d.bytes());
        (kv_b + df2_b + (self.last_hidden.len() * 2) as u64).max(1)
    }
}

/// PFXPOOL3 cost-weighted victim selection over `(pos, lru)`: refuses to evict a deeper session.
pub fn pick_cost_weighted_victim(slots: &[(usize, u64)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _))| pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru))| (pos, lru))
        .map(|(i, _)| i)
}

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

    pub fn lookup(&mut self, prompt: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == 0 {
                    continue;
                }
                let max_cmp = sn.pos.min(prompt.len()).min(sn.tokens.len());
                let common = prompt[..max_cmp]
                    .iter()
                    .zip(&sn.tokens[..max_cmp])
                    .take_while(|(a, b)| a == b)
                    .count();
                if common == 0 {
                    continue;
                }
                // SWA ring-wrap safety: if `sn` wrapped past `SWA_RING_CAP`, slots `[common..sn.pos)` must not
                // have overwritten `[common - 512 .. common)` inside the `SWA_RING_CAP` ring!
                let ring_safe = sn.pos <= super::SWA_RING_CAP
                    || (sn.pos - common) <= (super::SWA_RING_CAP - 513);
                let df2_safe = sn.df2.as_ref().map_or(true, |d| {
                    sn.pos <= d.ring_cap || (sn.pos - common) <= d.ring_cap.saturating_sub(d.sliding_window)
                });
                if ring_safe && df2_safe && best.map_or(true, |(_, bp)| common > bp) {
                    best = Some((i, common));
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

    pub fn pick_slot(&mut self, prompt: &[u32]) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.tokens == prompt {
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
