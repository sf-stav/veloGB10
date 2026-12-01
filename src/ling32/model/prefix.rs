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
}

/// Multi-entry LRU prefix-cache pool (`slot`-indexed for exact head/node lockstep).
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

    /// Find the longest exact cached prefix (`<= prompt.len()`), returning `(slot, pos)`.
    pub fn lookup(&mut self, prompt: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos > 0 && sn.pos <= prompt.len() && prompt[..sn.pos] == sn.tokens[..sn.pos] {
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

    /// Choose a slot for saving `prompt` (reuses an exact match, else an empty slot, else the LRU slot).
    pub fn pick_slot(&mut self, prompt: &[u32]) -> usize {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.tokens == prompt {
                    self.tick += 1;
                    self.lru[i] = self.tick;
                    return i;
                }
            }
        }
        if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
            self.tick += 1;
            self.lru[i] = self.tick;
            return i;
        }
        let mut victim = 0usize;
        for i in 1..self.slots.len() {
            if self.lru[i] < self.lru[victim] {
                victim = i;
            }
        }
        self.tick += 1;
        self.lru[victim] = self.tick;
        victim
    }

    pub fn ensure_slot<'a>(&'a mut self, slot: usize, dev: &Arc<CudaDevice>, lane: &Lane) -> Result<&'a mut Snap> {
        if self.slots[slot].is_none() {
            self.slots[slot] = Some(Snap::alloc(dev, lane)?);
        }
        Ok(self.slots[slot].as_mut().unwrap())
    }
}
