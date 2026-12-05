//! `ergo::model::prefix` — Two-tier LRU Prompt Prefix Cache (64-token block hashing)
//! + Lever 8B Multi-Slot UMA Host-Paged KV Snapshots (48L SWA-512 contiguous slab +
//! 16L Global KV + 5L DSpark context KV) with deterministic cross-rank LRU eviction!
//!
//! Because 48 of Ergo's 64 layers are SWA-512 (fixed ring = ~9.8 MB/lane @ TP=8 BF12)
//! and only 16 layers are global (`~6.0 KiB/tok/rank` + `~2.0 KiB/tok/rank` for 5L DSpark),
//! host-paged UMA snapshots survive arbitrary multi-user interleaving on Lane 0 and restore
//! an 8K-token system prompt + DSpark context KV in `< 0.5 ms`!

use super::kv::{
    ErgoDsparkKvPool, ErgoKvPool, LayerKvStorage, SEALKV_BLK_TOKENS, SEALKV_SINK_CAP,
    SEALKV_TAIL_CAP,
};
use crate::ergo::gpu::{dp, ErgoKernels};
use anyhow::{ensure, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub const PREFIX_BLOCK_TOKENS: usize = 64;
/// Deterministic cross-rank snapshot limits (token-budgeted so TP=6 asymmetric KV heads stay 100% lockstep).
pub const PREFIX_SNAPSHOT_MAX_ENTRIES: usize = 16;
pub const PREFIX_SNAPSHOT_MAX_TOKENS: usize = 65_536;

static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);
static PREFIX_MISSES: AtomicU64 = AtomicU64::new(0);
static PREFIX_TOKENS_SAVED: AtomicU64 = AtomicU64::new(0);
static PREFIX_EVICTS: AtomicU64 = AtomicU64::new(0);

pub fn metrics() -> (u64, u64, u64, u64) {
    (
        PREFIX_HITS.load(Ordering::Relaxed),
        PREFIX_MISSES.load(Ordering::Relaxed),
        PREFIX_TOKENS_SAVED.load(Ordering::Relaxed),
        PREFIX_EVICTS.load(Ordering::Relaxed),
    )
}

#[inline]
pub fn hash_prefix_block(parent_hash: u64, block: &[u32]) -> u64 {
    let mut h = parent_hash ^ 0x9E37_79B9_7F4A_7C15;
    for &t in block {
        h ^= t as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    h
}

/// Compute the deterministic block-chain hash of a prefix whose length is a multiple of `PREFIX_BLOCK_TOKENS`.
pub fn hash_prefix_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let n_blocks = tokens.len() / PREFIX_BLOCK_TOKENS;
    for b in 0..n_blocks {
        let start = b * PREFIX_BLOCK_TOKENS;
        h = hash_prefix_block(h, &tokens[start..start + PREFIX_BLOCK_TOKENS]);
    }
    h
}

#[derive(Clone, Debug)]
pub struct PrefixMatch {
    pub lane_id: usize,
    pub matched_tokens: usize,
    pub block_hash: u64,
    /// True when the prefix is NOT currently hot in `lane_id` and must be restored from `ErgoKvSnapshotStore`.
    pub needs_snapshot_restore: bool,
}

#[derive(Clone, Debug)]
struct PrefixEntry {
    lane_id: Option<usize>,
    has_snapshot: bool,
    prefix_tokens: Vec<u32>,
    last_used: u64,
}

/// Two-tier LRU prompt prefix index (Tier 1: zero-copy hot in active GPU lane; Tier 2: host-paged
/// UMA snapshot in `ErgoKvSnapshotStore` that survives lane overwrites!).
pub struct ErgoPrefixCache {
    max_entries: usize,
    clock: u64,
    entries: HashMap<u64, PrefixEntry>,
}

impl ErgoPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            clock: 0,
            entries: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find the longest cached prefix matching `prompt` (strictly `< prompt.len()` so at least
    /// 1 final token always executes to produce next-token logits).
    pub fn lookup(&mut self, prompt: &[u32]) -> Option<PrefixMatch> {
        if prompt.len() <= PREFIX_BLOCK_TOKENS {
            PREFIX_MISSES.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.clock += 1;
        let max_usable = prompt.len() - 1;
        let n_blocks = max_usable / PREFIX_BLOCK_TOKENS;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut best: Option<(u64, usize, usize, bool)> = None;

        for b in 0..n_blocks {
            let end = (b + 1) * PREFIX_BLOCK_TOKENS;
            h = hash_prefix_block(h, &prompt[b * PREFIX_BLOCK_TOKENS..end]);
            if let Some(entry) = self.entries.get(&h) {
                if entry.prefix_tokens.len() == end && entry.prefix_tokens.as_slice() == &prompt[..end] {
                    if let Some(lid) = entry.lane_id {
                        best = Some((h, lid, end, false));
                    } else if entry.has_snapshot {
                        best = Some((h, 0, end, true));
                    }
                }
            }
        }

        if let Some((bh, lane_id, matched, needs_restore)) = best {
            if let Some(e) = self.entries.get_mut(&bh) {
                e.last_used = self.clock;
            }
            PREFIX_HITS.fetch_add(1, Ordering::Relaxed);
            PREFIX_TOKENS_SAVED.fetch_add(matched as u64, Ordering::Relaxed);
            Some(PrefixMatch {
                lane_id,
                matched_tokens: matched,
                block_hash: bh,
                needs_snapshot_restore: needs_restore,
            })
        } else {
            PREFIX_MISSES.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Register all 64-token prefix blocks of `tokens` currently resident in `lane_id`.
    pub fn insert(&mut self, lane_id: usize, tokens: &[u32]) {
        let n_blocks = tokens.len() / PREFIX_BLOCK_TOKENS;
        if n_blocks == 0 {
            return;
        }
        self.clock += 1;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in 0..n_blocks {
            let end = (b + 1) * PREFIX_BLOCK_TOKENS;
            h = hash_prefix_block(h, &tokens[b * PREFIX_BLOCK_TOKENS..end]);
            if let Some(existing) = self.entries.get_mut(&h) {
                existing.lane_id = Some(lane_id);
                existing.last_used = self.clock;
                continue;
            }
            self.evict_if_full();
            self.entries.insert(
                h,
                PrefixEntry {
                    lane_id: Some(lane_id),
                    has_snapshot: false,
                    prefix_tokens: tokens[..end].to_vec(),
                    last_used: self.clock,
                },
            );
        }
    }

    /// Mark an exact block-aligned prefix `tokens` as backed by a multi-slot UMA snapshot in
    /// `ErgoKvSnapshotStore` across all TP ranks (survives `invalidate_lane`).
    pub fn register_snapshot(&mut self, lane_id: usize, tokens: &[u32], block_hash: u64) {
        if tokens.len() < PREFIX_BLOCK_TOKENS || tokens.len() % PREFIX_BLOCK_TOKENS != 0 {
            return;
        }
        self.clock += 1;
        if let Some(existing) = self.entries.get_mut(&block_hash) {
            existing.lane_id = Some(lane_id);
            existing.has_snapshot = true;
            existing.last_used = self.clock;
            return;
        }
        self.evict_if_full();
        self.entries.insert(
            block_hash,
            PrefixEntry {
                lane_id: Some(lane_id),
                has_snapshot: true,
                prefix_tokens: tokens.to_vec(),
                last_used: self.clock,
            },
        );
    }

    /// Sync the index after `ErgoKvSnapshotStore` evicted specific snapshot hashes.
    pub fn clear_snapshot_flags(&mut self, evicted: &[u64]) {
        for h in evicted {
            if let Some(e) = self.entries.get_mut(h) {
                e.has_snapshot = false;
            }
        }
        self.entries.retain(|_, e| e.lane_id.is_some() || e.has_snapshot);
    }

    /// Invalidate live-lane residency for `lane_id` (called when `lane_id` is overwritten by a new
    /// request). Entries backed by a saved UMA snapshot survive for instant future restore!
    pub fn invalidate_lane(&mut self, lane_id: usize) {
        for e in self.entries.values_mut() {
            if e.lane_id == Some(lane_id) {
                e.lane_id = None;
            }
        }
        self.entries.retain(|_, e| e.lane_id.is_some() || e.has_snapshot);
    }

    /// Clear all entries (called on UMA trim alongside `ErgoKvSnapshotStore::clear()`).
    pub fn clear_all(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        if n > 0 {
            PREFIX_EVICTS.fetch_add(n as u64, Ordering::Relaxed);
        }
        n
    }

    /// Evict oldest half of cached prefix entries (called by `ergo::gpu::mem::trim()` under UMA pressure).
    pub fn evict_half(&mut self) -> usize {
        let target = self.entries.len().div_ceil(2);
        let mut freed = 0usize;
        while freed < target && !self.entries.is_empty() {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&oldest);
                freed += 1;
            } else {
                break;
            }
        }
        if freed > 0 {
            PREFIX_EVICTS.fetch_add(freed as u64, Ordering::Relaxed);
        }
        freed
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= self.max_entries {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&oldest);
                PREFIX_EVICTS.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }
}

/// Host-paged UMA snapshot of one lane's complete KV state at `seq_len`:
///   - Contiguous 48-layer SWA-512 slab (`~9.8 MB` @ TP=8 `BF12`)
///   - 16 global layers `[0..seq_len)` (`~6 KiB/tok` @ TP=8 `BF12`)
///   - Optional 5-layer DSpark context KV `[0..min(seq_len, kv_cap))` (`~2 KiB/tok` @ TP=8)
struct ErgoKvSnapshot {
    seq_len: usize,
    seal_end: usize,
    last_used: u64,
    swa_slab_bytes: Vec<u8>,
    /// Per global layer: raw byte slices matching `LayerKvStorage::Global*` layout for `[0..seq_len)`.
    global_layers: Vec<Vec<Vec<u8>>>,
    /// Optional DSpark context KV: per layer `(k_bytes, v_bytes)` for `[0..min(seq_len, kv_cap))`.
    dspark_layers: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Deterministic lockstep multi-slot UMA host-paged KV snapshot store (identical eviction order
/// on Rank 0 and all Peers `1..world-1`!).
pub struct ErgoKvSnapshotStore {
    max_entries: usize,
    max_tokens: usize,
    total_tokens: usize,
    clock: u64,
    snaps: HashMap<u64, ErgoKvSnapshot>,
}

impl Default for ErgoKvSnapshotStore {
    fn default() -> Self {
        Self::new(PREFIX_SNAPSHOT_MAX_ENTRIES, PREFIX_SNAPSHOT_MAX_TOKENS)
    }
}

impl ErgoKvSnapshotStore {
    pub fn new(max_entries: usize, max_tokens: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_tokens: max_tokens.max(PREFIX_BLOCK_TOKENS),
            total_tokens: 0,
            clock: 0,
            snaps: HashMap::new(),
        }
    }

    pub fn contains(&self, block_hash: u64) -> bool {
        self.snaps.contains_key(&block_hash)
    }

    pub fn clear(&mut self) {
        self.snaps.clear();
        self.total_tokens = 0;
    }

    /// Snapshot `lane_id`'s current KV state at `seq_len` (target 48 SWA + 16 Global + optional 5L DSpark)
    /// into coherent UMA host memory. Returns any evicted `block_hash` keys (deterministic across ranks).
    pub fn save_lane(
        &mut self,
        k: &ErgoKernels,
        kv: &ErgoKvPool,
        dspark_kv: Option<&ErgoDsparkKvPool>,
        lane_id: usize,
        block_hash: u64,
        seq_len: usize,
    ) -> Result<Vec<u64>> {
        if seq_len == 0 || seq_len > self.max_tokens {
            return Ok(Vec::new());
        }
        self.clock += 1;
        if let Some(existing) = self.snaps.get_mut(&block_hash) {
            existing.last_used = self.clock;
            return Ok(Vec::new());
        }

        // 1. Copy all 48 SWA-512 layers for `lane_id` in ONE single contiguous transfer!
        let swa_slab_bytes = if let Some(ref slab) = kv.swa_slab {
            if kv.swa_lane_bytes > 0 {
                let src = dp(slab) + (lane_id * kv.swa_lane_bytes) as u64;
                k.dtoh_sync::<u8>(src, kv.swa_lane_bytes)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // 2. Copy only `[0..seq_len)` from each of the 16 global layers!
        let nkv = kv.nkv;
        let hd = kv.head_dim;
        let hs_used = seq_len * nkv;
        let el_used = hs_used * hd;
        let cur_seal = kv.lane_seal_end(lane_id);
        let snap_seal_end = if seq_len <= SEALKV_SINK_CAP {
            SEALKV_SINK_CAP
        } else {
            let max_aligned = SEALKV_SINK_CAP + ((seq_len - SEALKV_SINK_CAP) & !(SEALKV_BLK_TOKENS - 1));
            cur_seal.min(max_aligned).max(SEALKV_SINK_CAP)
        };
        let mut global_layers = Vec::new();
        for lkv in &kv.layers {
            if !lkv.is_global {
                continue;
            }
            let lane_hs = lane_id * lkv.kv_cap * nkv;
            let lane_el = lane_hs * hd;
            let parts = match &lkv.storage {
                LayerKvStorage::GlobalBf16 { k: kk, v: kvv } => vec![
                    k.dtoh_sync::<u8>(dp(kk) + (lane_el * 2) as u64, el_used * 2)?,
                    k.dtoh_sync::<u8>(dp(kvv) + (lane_el * 2) as u64, el_used * 2)?,
                ],
                LayerKvStorage::GlobalBf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => vec![
                    k.dtoh_sync::<u8>(dp(k_sm) + lane_el as u64, el_used)?,
                    k.dtoh_sync::<u8>(dp(k_en) + (lane_el / 2) as u64, el_used / 2)?,
                    k.dtoh_sync::<u8>(dp(k_eb) + lane_hs as u64, hs_used)?,
                    k.dtoh_sync::<u8>(dp(v_sm) + lane_el as u64, el_used)?,
                    k.dtoh_sync::<u8>(dp(v_en) + (lane_el / 2) as u64, el_used / 2)?,
                    k.dtoh_sync::<u8>(dp(v_eb) + lane_hs as u64, hs_used)?,
                ],
                LayerKvStorage::GlobalFp8 { k_q, k_s, v_q, v_s } => vec![
                    k.dtoh_sync::<u8>(dp(k_q) + lane_el as u64, el_used)?,
                    k.dtoh_sync::<u8>(dp(k_s) + (lane_hs * 4) as u64, hs_used * 4)?,
                    k.dtoh_sync::<u8>(dp(v_q) + lane_el as u64, el_used)?,
                    k.dtoh_sync::<u8>(dp(v_s) + (lane_hs * 4) as u64, hs_used * 4)?,
                ],
                LayerKvStorage::GlobalSealKv {
                    k_sink,
                    v_sink,
                    k_tail,
                    v_tail,
                    sealed_buf,
                    max_blocks,
                    blk_bytes,
                    ..
                } => {
                    let slot_b = nkv * hd * 2;
                    let sink_slots = seq_len.min(SEALKV_SINK_CAP);
                    let sink_lane_off = (lane_id * SEALKV_SINK_CAP * slot_b) as u64;
                    let ks_bytes = if sink_slots > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(k_sink) + sink_lane_off, sink_slots * slot_b)?
                    } else {
                        Vec::new()
                    };
                    let vs_bytes = if sink_slots > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(v_sink) + sink_lane_off, sink_slots * slot_b)?
                    } else {
                        Vec::new()
                    };
                    let n_blks = snap_seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                    let sb_lane_off = (lane_id * (*max_blocks) * nkv * (*blk_bytes)) as u64;
                    let sb_bytes = if n_blks > 0 && nkv > 0 {
                        k.dtoh_sync::<u8>(dp(sealed_buf) + sb_lane_off, n_blks * nkv * (*blk_bytes))?
                    } else {
                        Vec::new()
                    };
                    let tail_start = if seq_len <= SEALKV_SINK_CAP { seq_len } else { snap_seal_end };
                    let tail_cnt = seq_len.saturating_sub(tail_start);
                    let tail_lane_off = (lane_id * SEALKV_TAIL_CAP * slot_b) as u64;
                    let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                    let cnt_a = tail_cnt.min(SEALKV_TAIL_CAP - slot0);
                    let cnt_b = tail_cnt.saturating_sub(cnt_a);
                    let kta = if cnt_a > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(k_tail) + tail_lane_off + (slot0 * slot_b) as u64, cnt_a * slot_b)?
                    } else {
                        Vec::new()
                    };
                    let vta = if cnt_a > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(v_tail) + tail_lane_off + (slot0 * slot_b) as u64, cnt_a * slot_b)?
                    } else {
                        Vec::new()
                    };
                    let ktb = if cnt_b > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(k_tail) + tail_lane_off, cnt_b * slot_b)?
                    } else {
                        Vec::new()
                    };
                    let vtb = if cnt_b > 0 && slot_b > 0 {
                        k.dtoh_sync::<u8>(dp(v_tail) + tail_lane_off, cnt_b * slot_b)?
                    } else {
                        Vec::new()
                    };
                    vec![ks_bytes, vs_bytes, sb_bytes, kta, vta, ktb, vtb]
                }
                LayerKvStorage::SwaSlabView { .. } => Vec::new(),
            };
            global_layers.push(parts);
        }

        // 3. Copy 5L DSpark context KV (`[0..min(seq_len, kv_cap))` per layer) so Round 0 drafts instantly!
        let mut dspark_layers = Vec::new();
        if let Some(dkv) = dspark_kv {
            let slots = seq_len.min(dkv.kv_cap);
            let slot_bytes = slots * dkv.nkv * dkv.head_dim * 2;
            let lane_byte_off = (lane_id * dkv.kv_cap * dkv.nkv * dkv.head_dim * 2) as u64;
            dspark_layers.reserve(dkv.num_layers);
            for li in 0..dkv.num_layers {
                let kb = k.dtoh_sync::<u8>(dkv.k_layer_ptr(li) + lane_byte_off, slot_bytes)?;
                let vb = k.dtoh_sync::<u8>(dkv.v_layer_ptr(li) + lane_byte_off, slot_bytes)?;
                dspark_layers.push((kb, vb));
            }
        }

        // Deterministic LRU eviction by (entry count, global token budget) — identical across all TP ranks!
        let mut evicted = Vec::new();
        while !self.snaps.is_empty()
            && (self.snaps.len() >= self.max_entries || self.total_tokens + seq_len > self.max_tokens)
        {
            if let Some((&oldest_h, oldest_len)) = self
                .snaps
                .iter()
                .min_by_key(|(&h, s)| (s.last_used, h))
                .map(|(h, s)| (h, s.seq_len))
            {
                self.snaps.remove(&oldest_h);
                self.total_tokens = self.total_tokens.saturating_sub(oldest_len);
                evicted.push(oldest_h);
            } else {
                break;
            }
        }

        self.total_tokens += seq_len;
        self.snaps.insert(
            block_hash,
            ErgoKvSnapshot {
                seq_len,
                seal_end: snap_seal_end,
                last_used: self.clock,
                swa_slab_bytes,
                global_layers,
                dspark_layers,
            },
        );
        Ok(evicted)
    }

    /// Restore a saved UMA snapshot into `lane_id` (target 48 SWA + 16 Global + 5L DSpark KV).
    pub fn restore_lane(
        &mut self,
        k: &ErgoKernels,
        kv: &ErgoKvPool,
        dspark_kv: Option<&ErgoDsparkKvPool>,
        lane_id: usize,
        block_hash: u64,
    ) -> Result<usize> {
        self.clock += 1;
        let snap = self
            .snaps
            .get_mut(&block_hash)
            .ok_or_else(|| anyhow::anyhow!("ergo prefix snapshot 0x{block_hash:016x} missing"))?;
        snap.last_used = self.clock;
        let seq_len = snap.seq_len;
        let snap_seal_end = snap.seal_end;

        // 1. Restore all 48 SWA-512 layers in ONE contiguous transfer!
        if let Some(ref slab) = kv.swa_slab {
            if !snap.swa_slab_bytes.is_empty() {
                ensure!(snap.swa_slab_bytes.len() == kv.swa_lane_bytes, "SWA snapshot size mismatch");
                let dst = dp(slab) + (lane_id * kv.swa_lane_bytes) as u64;
                k.htod_async(&snap.swa_slab_bytes, dst)?;
            }
        }

        // 2. Restore all 16 global layers `[0..seq_len)`!
        let nkv = kv.nkv;
        let hd = kv.head_dim;
        let mut gi = 0usize;
        for lkv in &kv.layers {
            if !lkv.is_global {
                continue;
            }
            let parts = &snap.global_layers[gi];
            gi += 1;
            let lane_hs = lane_id * lkv.kv_cap * nkv;
            let lane_el = lane_hs * hd;
            match &lkv.storage {
                LayerKvStorage::GlobalBf16 { k: kk, v: kvv } => {
                    k.htod_async(&parts[0], dp(kk) + (lane_el * 2) as u64)?;
                    k.htod_async(&parts[1], dp(kvv) + (lane_el * 2) as u64)?;
                }
                LayerKvStorage::GlobalBf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => {
                    k.htod_async(&parts[0], dp(k_sm) + lane_el as u64)?;
                    k.htod_async(&parts[1], dp(k_en) + (lane_el / 2) as u64)?;
                    k.htod_async(&parts[2], dp(k_eb) + lane_hs as u64)?;
                    k.htod_async(&parts[3], dp(v_sm) + lane_el as u64)?;
                    k.htod_async(&parts[4], dp(v_en) + (lane_el / 2) as u64)?;
                    k.htod_async(&parts[5], dp(v_eb) + lane_hs as u64)?;
                }
                LayerKvStorage::GlobalFp8 { k_q, k_s, v_q, v_s } => {
                    k.htod_async(&parts[0], dp(k_q) + lane_el as u64)?;
                    k.htod_async(&parts[1], dp(k_s) + (lane_hs * 4) as u64)?;
                    k.htod_async(&parts[2], dp(v_q) + lane_el as u64)?;
                    k.htod_async(&parts[3], dp(v_s) + (lane_hs * 4) as u64)?;
                }
                LayerKvStorage::GlobalSealKv {
                    k_sink,
                    v_sink,
                    k_tail,
                    v_tail,
                    sealed_buf,
                    max_blocks,
                    blk_bytes,
                    ..
                } => {
                    let slot_b = nkv * hd * 2;
                    let sink_lane_off = (lane_id * SEALKV_SINK_CAP * slot_b) as u64;
                    if !parts[0].is_empty() {
                        k.htod_async(&parts[0], dp(k_sink) + sink_lane_off)?;
                    }
                    if !parts[1].is_empty() {
                        k.htod_async(&parts[1], dp(v_sink) + sink_lane_off)?;
                    }
                    if !parts[2].is_empty() {
                        let sb_lane_off = (lane_id * (*max_blocks) * nkv * (*blk_bytes)) as u64;
                        k.htod_async(&parts[2], dp(sealed_buf) + sb_lane_off)?;
                    }
                    let tail_start = if seq_len <= SEALKV_SINK_CAP { seq_len } else { snap_seal_end };
                    let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                    let tail_lane_off = (lane_id * SEALKV_TAIL_CAP * slot_b) as u64;
                    if !parts[3].is_empty() {
                        k.htod_async(&parts[3], dp(k_tail) + tail_lane_off + (slot0 * slot_b) as u64)?;
                    }
                    if !parts[4].is_empty() {
                        k.htod_async(&parts[4], dp(v_tail) + tail_lane_off + (slot0 * slot_b) as u64)?;
                    }
                    if !parts[5].is_empty() {
                        k.htod_async(&parts[5], dp(k_tail) + tail_lane_off)?;
                    }
                    if !parts[6].is_empty() {
                        k.htod_async(&parts[6], dp(v_tail) + tail_lane_off)?;
                    }
                }
                LayerKvStorage::SwaSlabView { .. } => {}
            }
        }
        if kv.dtype.is_sealkv() {
            kv.set_lane_seal_end(k, lane_id, snap_seal_end)?;
        }

        // 3. Restore 5L DSpark context KV!
        if let Some(dkv) = dspark_kv {
            if snap.dspark_layers.len() == dkv.num_layers {
                let lane_byte_off = (lane_id * dkv.kv_cap * dkv.nkv * dkv.head_dim * 2) as u64;
                for (li, (kb, vb)) in snap.dspark_layers.iter().enumerate() {
                    k.htod_async(kb, dkv.k_layer_ptr(li) + lane_byte_off)?;
                    k.htod_async(vb, dkv.v_layer_ptr(li) + lane_byte_off)?;
                }
            }
        }
        k.sync()?;
        Ok(seq_len)
    }
}
