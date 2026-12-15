//! Request admission and prefill: `admit` and the chunked prefill cursor (`pf_advance`, `pf_finish`).
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

/// Multi-scale anchor positions kept permanently in ring slots `0..9` (never evicted by rolling
/// tail slots `9..RING_CKPT_K`). Guarantees a long prompt (`> 8,192` tokens, up to `256K+`) never
/// overwrites system-prompt or multi-scale prefix checkpoints (`512..131072`), while keeping `7`
/// rolling 512-stride tail slots (`3,584` tokens behind the frontier) with ZERO extra GPU memory!
const RING_ANCHORS: [usize; 9] = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];

/// Pure two-tier ring slot picker (SPMD-deterministic across all TP ranks):
/// - Fixed multi-scale anchors (`512, 1024, ..., 131072`) land in dedicated slots `0..9`.
/// - Every other 512-aligned position rolls through tail slots `9..RING_CKPT_K` (7 × 512 = 3,584
///   tokens of exact 512-stride resolution right behind the frontier).
pub(super) fn pick_ring_slot_idx(len: usize, slot_lens: &[usize], cursor: &mut usize) -> usize {
    debug_assert!(len > 0 && len % RING_CKPT_STRIDE == 0);
    if let Some(a) = RING_ANCHORS.iter().position(|&x| x == len) {
        return a;
    }
    let base = RING_ANCHORS.len();
    let tail_n = RING_CKPT_K - base;
    if let Some(existing) = slot_lens[base..].iter().position(|&x| x == len) {
        return base + existing;
    }
    let j = base + (*cursor % tail_n);
    *cursor = (*cursor + 1) % tail_n;
    j
}

/// Phase P3: Plan zero-split in-chunk 512-grid ring snapshots for prefill window `[w0 .. w1)`.
/// Simulates `pick_ring_slot_idx` for every 512-aligned position `p` strictly inside `(w0 .. w1)`,
/// deduplicating rolling tail slots that get overwritten later in the same window so each GPU ring
/// slot is written at most once per chunk. Returns `(sorted_snaps, next_slot_lens, next_cursor)`
/// where each snap is `(rel_len = p - w0, ring_ckpt_base + j)`.
pub(super) fn plan_in_chunk_ring_snaps(
    w0: usize,
    w1: usize,
    ring_ckpt_base: usize,
    slot_lens: &[usize],
    cursor: usize,
) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
    let mut sim_lens = slot_lens.to_vec();
    let mut sim_cursor = cursor;
    let mut by_slot: [Option<usize>; RING_CKPT_K] = [None; RING_CKPT_K];
    let mut p = ((w0 / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
    while p < w1 {
        let j = pick_ring_slot_idx(p, &sim_lens, &mut sim_cursor);
        sim_lens[j] = p;
        by_slot[j] = Some(p);
        p += RING_CKPT_STRIDE;
    }
    let mut snaps: Vec<(usize, usize)> = by_slot
        .iter()
        .enumerate()
        .filter_map(|(j, &opt_p)| opt_p.map(|pos| (pos - w0, ring_ckpt_base + j)))
        .collect();
    snaps.sort_by_key(|&(rel_len, _)| rel_len);
    (snaps, sim_lens, sim_cursor)
}

/// Pick a physical slot from `free_slots` on a prefix-cache miss (`best == None`).
/// - With prefix cache off: `pop()` keeps reusing slot 0 for page-fault locality.
/// - With prefix cache on: never evict a hot cached slot while unused slots exist! Pick the
///   empty slot (`slot_cache[sl].is_empty()`) with the lowest physical slot id (so cold boot
///   still allocates 0, 1, 2, ... in ascending order); once every free slot holds a cached
///   sequence, evict index 0 (exact LRU, since completed lanes `push()` to the back).
/// Pure function of `free_slots` and `slot_cache` — SPMD-deterministic across all TP ranks.
pub(super) fn pick_miss_slot(
    free_slots: &mut Vec<usize>,
    slot_cache: &[Vec<u32>],
    prefix_cache: bool,
) -> Option<usize> {
    if !prefix_cache {
        return free_slots.pop();
    }
    if free_slots.is_empty() {
        return None;
    }
    if let Some((idx, _)) = free_slots.iter().enumerate()
        .filter(|&(_, &sl)| slot_cache[sl].is_empty())
        .min_by_key(|&(_, &sl)| sl)
    {
        Some(free_slots.remove(idx))
    } else {
        Some(free_slots.remove(0))
    }
}

impl BatchScheduler {
    /// Phase P3: Lazily allocate full-size `mtp_kc`/`mtp_vc` buffers on first request that actually
    /// primes the MTP head (keeps ~4.4 GiB free at 327K context while DWarp-v2 serves every lane).
    fn ensure_mtp_kv_allocated(&mut self) {
        if self.mtp_kv_allocated || !self.mtp.head_present() {
            return;
        }
        let cfg = self.gpu.cfg();
        let nkv = self.gpu.mtp_kv_heads();
        let hd = cfg.head_dim;
        let kv_stride = self.kv_stride;
        let kc_elems = self.gpu.mtp_kc_elems(kv_stride);
        let vc_elems = nkv * kv_stride * hd;
        let dev = self.gpu.dev().clone();
        for s in 0..self.max_batch {
            let k = dev.alloc_zeros::<half::bf16>(kc_elems).unwrap();
            let v = dev.alloc_zeros::<half::bf16>(vc_elems).unwrap();
            self.gpu.memset_compute_stream(*k.device_ptr(), kc_elems * 2);
            self.gpu.memset_compute_stream(*v.device_ptr(), vc_elems * 2);
            self.mtp_kc[s] = k;
            self.mtp_vc[s] = v;
        }
        self.gpu.sync_stream();
        self.mtp_kv_allocated = true;
        crate::reprintln!("[mtp] lazily allocated full MTP KV buffers ({} slots × kv_stride={kv_stride})", self.max_batch);
    }

    /// Snapshot a 512-aligned GDN state (`src_slot`) into `phys`'s two-tier checkpoint ring at
    /// absolute token length `len`. No-op unless `self.prefix_cache` is enabled.
    pub(super) fn record_ring_ckpt(&mut self, phys: usize, src_slot: usize, len: usize) {
        if !self.prefix_cache || len == 0 || len % RING_CKPT_STRIDE != 0 { return; }
        let j = pick_ring_slot_idx(len, &self.slot_ring_len[phys], &mut self.ring_cursor[phys]);
        self.gpu.copy_gdn_slot(&self.state, src_slot, self.ring_ckpt_slot + phys * RING_CKPT_K + j);
        self.slot_ring_len[phys][j] = len;
    }

    /// Record any 512-aligned ring checkpoints crossed by a chain verify step (`[main_pos .. main_pos + nacc + 1]`).
    /// Must be called AFTER rollback (`phys` holds column `nacc`; `snapshot + k` holds column `k < nacc`).
    pub(super) fn record_decode_ring_ckpts(&mut self, phys: usize, main_pos: usize, nacc: usize, snapshot: usize) {
        if !self.prefix_cache { return; }
        let new_len = main_pos + nacc + 1;
        let mut len = ((main_pos / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
        while len <= new_len {
            let k = len - main_pos - 1;
            let src = if k == nacc { phys } else { snapshot + k };
            self.record_ring_ckpt(phys, src, len);
            len += RING_CKPT_STRIDE;
        }
    }

    /// Tree-verify twin of `record_decode_ring_ckpts` (`path` has length `nacc + 1`).
    pub(super) fn record_decode_ring_ckpts_path(&mut self, phys: usize, main_pos: usize, path: &[usize], ckpt: usize) {
        if !self.prefix_cache || path.is_empty() { return; }
        let nacc = path.len() - 1;
        let new_len = main_pos + nacc + 1;
        let mut len = ((main_pos / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
        while len <= new_len {
            let k = len - main_pos - 1;
            let src = if k == nacc { phys } else { ckpt + path[k] };
            self.record_ring_ckpt(phys, src, len);
            len += RING_CKPT_STRIDE;
        }
    }

    /// This scheduler does not compute log probabilities (the EXL3 serve path does). PR #30 port, owner rule
    /// (fall back, never refuse): the request is served without them. The HTTP layer already decides this
    /// (AppState logprobs_ok = false: `logprobs: null`, counted); this is the backstop for direct callers.
    pub(super) fn refuse_logprobs(mut req: BatchRequest) -> Option<BatchRequest> {
        if !req.prompt_logprobs && req.logprobs.take().is_some() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::reprintln!("[serve] logprobs: this scheduler computes prompt logprobs only; decode-only requests are served \
without them (this line prints once per boot)"));
        }
        Some(req)
    }

    /// Phase P4: Estimate transient UMA headroom needed before starting or advancing a prefill
    /// chunk on TP=1 128 GiB UMA so `prefix_pool` evicts LRU entries (and trims CUDA's default
    /// mempool via `uma_mem::trim`) BEFORE transient activations + KV page faults trip `memwatch`.
    fn estimate_prefill_uma_headroom(&self, chunk_n: usize, target_pos: usize) -> u64 {
        let act_bytes = (chunk_n as u64).saturating_mul(2 << 20).saturating_add(2u64 << 30);
        let kv_bytes = if target_pos >= 8192 {
            (target_pos as u64).saturating_mul(160 << 10).min(12u64 << 30)
        } else {
            0
        };
        act_bytes.saturating_add(kv_bytes).min(22u64 << 30)
    }

    /// Phase P4: Proactively reclaim LRU `prefix_pool` entries AND return freed CUDA mempool pages
    /// back to Linux `MemAvailable` via `uma_mem::trim` whenever TP=1 UMA headroom falls below
    /// `floor + extra_need`. Strictly TP=1 only (TP>1 uses deterministic `--prefix-pool-gb` cap
    /// so all ranks evict in SPMD lockstep).
    fn reclaim_prefix_pool_for_uma(&mut self, extra_need: u64, protect_id: Option<u64>) -> bool {
        if self.gpu.tp_world() > 1 {
            return true;
        }
        let watchdog_base = crate::memwatch::watchdog_floor_bytes()
            .saturating_add(crate::prefix_pool::UMA_PRESSURE_MARGIN_BYTES);
        let target_avail = watchdog_base
            .saturating_add(extra_need)
            .max(self.prefix_pool_floor_bytes);
        let Some(mut avail) = crate::memwatch::mem_available_bytes() else {
            return true;
        };
        if avail >= target_avail {
            return true;
        }
        if self.prefix_pool.is_empty() {
            return false;
        }
        let mut evicted_n: u64 = 0;
        let mut freed_total: u64 = 0;
        while avail < target_avail && !self.prefix_pool.is_empty() {
            if protect_id.is_some() && self.prefix_pool.lru() == protect_id {
                break;
            }
            let evicted = self.prefix_pool.pop_lru();
            if evicted.is_empty() { break; }
            let freed: u64 = evicted.iter().map(|e| e.bytes).sum();
            evicted_n += evicted.len() as u64;
            freed_total = freed_total.saturating_add(freed);
            crate::metrics::pfx_pool_emergency(evicted.len() as u64);
            avail = avail.saturating_add(freed);
        }
        if evicted_n > 0 {
            crate::uma_mem::trim(self.gpu.dev());
            let avail_after = crate::memwatch::mem_available_bytes().unwrap_or(avail);
            crate::reprintln!(
                "[prefix-pool] UMA trim: evicted {} entries ({:.2} GiB) for headroom (MemAvailable {:.2} GiB, target {:.2} GiB)",
                evicted_n,
                freed_total as f64 / (1024.0 * 1024.0 * 1024.0),
                avail_after as f64 / (1024.0 * 1024.0 * 1024.0),
                target_avail as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            crate::metrics::pfx_pool_state(
                self.prefix_pool.cap_bytes(),
                self.prefix_pool.bytes(),
                self.prefix_pool.len() as u64,
            );
            avail = avail_after;
        }
        avail >= target_avail
    }

    /// Wave 4C: Archive a free physical slot's cached prompt checkpoint (and verbatim end-of-gen
    /// live state when longer) into `self.prefix_pool` BEFORE the slot is overwritten by another
    /// conversation. Captures KV + QSA + GDN + PLE + DWarp ring snapshot so later turns hitting
    /// the pool restore onto ANY free slot with full DWarp carry (`mtp = 0`).
    pub(super) fn archive_slot_to_pool(&mut self, phys: usize, protect_id: Option<u64>) {
        if !self.prefix_cache || !self.prefix_pool.on() { return; }
        const MIN_POOL_TOKS: usize = 256;
        // Build up to 2 deduplicated candidates:
        //   1) prompt-end checkpoint (`slot_ckpt_seq[phys]`): hits even when clients strip `<think>`
        //      or re-render tool turns; matches `prompt_rings[phys]` at ANY length.
        //   2) verbatim live frontier (`slot_cache[phys]`): hits when clients replay replies verbatim.
        let mut cands: Vec<(Vec<u32>, Vec<ImageIdentity>, usize, Option<u32>, Option<Vec<half::bf16>>)> = Vec::with_capacity(2);
        if self.slot_ckpt_seq[phys].len() >= MIN_POOL_TOKS {
            cands.push((
                self.slot_ckpt_seq[phys].clone(),
                self.slot_ckpt_images[phys].clone(),
                self.prompt_ckpt_slot + phys,
                self.slot_ckpt_first_tok[phys],
                self.slot_ckpt_mtp_h[phys].clone(),
            ));
        }
        if self.slot_cache[phys].len() >= MIN_POOL_TOKS
            && self.slot_cache[phys] != self.slot_ckpt_seq[phys]
        {
            cands.push((
                self.slot_cache[phys].clone(),
                self.slot_cache_images[phys].clone(),
                phys,
                None,
                None,
            ));
        }
        if cands.is_empty() { return; }

        let df2_ring_est: u64 = self.df2.as_ref().map_or(0, |d| d.pool_ring_bytes());

        for (toks, imgs, state_slot, first_tok, mtp_h) in cands {
            if self.prefix_pool.contains(&toks) {
                crate::metrics::pfx_pool_skip();
                continue;
            }
            // Phase P3: collect valid multi-scale ring checkpoints (`RING_ANCHORS` + deepest tail)
            // strictly shorter than `toks.len()` so archived long documents can satisfy ANY shorter
            // prefix or modified-suffix follow-up directly from `prefix_pool`!
            let mut ring_entries: Vec<(usize, usize)> = if toks.len() >= 1024 {
                let mut entries: Vec<(usize, usize)> = Vec::new();
                for (j, &rlen) in self.slot_ring_len[phys].iter().enumerate().take(RING_ANCHORS.len()) {
                    if rlen > 0 && rlen < toks.len() {
                        entries.push((rlen, self.ring_ckpt_slot + phys * RING_CKPT_K + j));
                    }
                }
                if let Some((j_tail, &rlen_tail)) = self.slot_ring_len[phys]
                    .iter()
                    .enumerate()
                    .skip(RING_ANCHORS.len())
                    .filter(|&(_, &rl)| rl > 0 && rl < toks.len())
                    .max_by_key(|&(_, &rl)| rl)
                {
                    if !entries.iter().any(|&(rl, _)| rl == rlen_tail) {
                        entries.push((rlen_tail, self.ring_ckpt_slot + phys * RING_CKPT_K + j_tail));
                    }
                }
                entries.sort_by_key(|&(rl, _)| rl);
                entries
            } else {
                Vec::new()
            };
            let mut est_bytes = self.gpu.estimate_prefix_snap_bytes_with_rings(
                &self.state, phys, toks.len(), ring_entries.len(),
            ).saturating_add(df2_ring_est);
            if !self.prefix_pool.fits(est_bytes) && !ring_entries.is_empty() {
                ring_entries.clear();
                est_bytes = self.gpu.estimate_prefix_snap_bytes(&self.state, phys, toks.len())
                    .saturating_add(df2_ring_est);
            }
            if !self.prefix_pool.fits(est_bytes) {
                crate::metrics::pfx_pool_refused();
                continue;
            }
            // Never evict the entry we are about to restore during a pool-hit victim archive!
            if protect_id.is_some()
                && self.prefix_pool.bytes().saturating_add(est_bytes) > self.prefix_pool.cap_bytes()
            {
                crate::metrics::pfx_pool_refused();
                continue;
            }
            // TP=1 UMA safety floor: proactively reclaim LRU entries (and trim CUDA's default
            // mempool back to Linux `MemAvailable`) before approaching host OOM.
            // (TP>1 uses the deterministic `--prefix-pool-gb` cap so all ranks evict in strict lockstep.)
            if !self.reclaim_prefix_pool_for_uma(est_bytes, protect_id) {
                crate::metrics::pfx_pool_refused();
                continue;
            }

            let Some(evicted) = self.prefix_pool.make_room(est_bytes, toks.len()) else {
                crate::metrics::pfx_pool_refused();
                continue;
            };
            if !evicted.is_empty() {
                crate::metrics::pfx_pool_evict(evicted.len() as u64);
            }

            let t0 = std::time::Instant::now();
            let snap = match self.gpu.capture_slot_prefix_snap_with_rings(
                &self.state, phys, state_slot, self.kv_stride, toks.len(), &ring_entries,
            ) {
                Ok(s) => s,
                Err(_) => {
                    crate::metrics::pfx_pool_refused();
                    continue;
                }
            };
            let df2_ring = if let Some(df2) = self.df2.as_mut() {
                self.gpu.record_df2_pack_and_wait_on(df2.stream_raw());
                df2.clone_slot_ring_for_pool(phys, toks.len())
            } else {
                None
            };
            let real_bytes = snap.bytes().saturating_add(df2_ring.as_ref().map_or(0, |r| r.bytes()));
            let _replaced = self.prefix_pool.insert(
                toks,
                real_bytes,
                BatchPoolEntry { snap, df2_ring, imgs, first_tok, mtp_h },
            );
            crate::metrics::pfx_pool_capture(t0.elapsed().as_micros() as u64);
            crate::metrics::pfx_pool_state(
                self.prefix_pool.cap_bytes(),
                self.prefix_pool.bytes(),
                self.prefix_pool.len() as u64,
            );
        }
    }

    pub(super) fn admit(&mut self, req: BatchRequest) {
        crate::think_budget::note_unsupported(req.thinking_budget, "NVFP4"); // THINKBUDGET1: the EXL3 server enforces it
        let Some(req) = Self::refuse_logprobs(req) else { return };
        // W2: the request's compiled schema (moved into the lane below).
        let req_schema = req.schema.clone();
        // R9: register the live gpu+state once so net::agree's mismatch path can dump GDN state.
        if crate::opts::var(crate::opt!("tp-diag")).is_ok() { r9_register_state(&self.gpu, &self.state); }
        // Each free slot offers TWO points we could resume from, because we hold the GDN state at two
        // moments of its last request:
        //
        //   LIVE  — the slot's current state, at the end of the last GENERATION (`slot_cache`).
        //           Hits when the client replays our tokens verbatim (opencode does).
        //   CKPT  — the prompt checkpoint, at the end of the last PREFILL (`slot_ckpt_seq`).
        //           Hits when the client re-renders our turn instead (every tool-calling agent does),
        //           and when a new conversation reuses the same system/tool preamble.
        //
        // Either is usable only if its sequence is a STRICT prefix of this prompt: the recurrent state
        // sits immediately after its last token, so we need at least one token left to prefill and we
        // cannot resume from a point the state never occupied. Prefer the longer.
        #[derive(Clone, Copy, PartialEq)]
        enum From_ { Live, Ckpt, Ring(usize), Pool, CopyRing, Fork }
        // Image-content identities for this request (empty for text-only). A prefix candidate whose
        // reused range includes a DIFFERENT image is discarded below, so the visual content of the
        // shared prefix is never replayed from a stale image.
        let req_imgs = request_image_identities(req.image_embeds.as_ref(), &req.image_spans);
        // Part-B (load invariance): reuse ONLY at ring-grid points (absolute-position multiples of
        // RING_CKPT_STRIDE). A Live/Ckpt hit resumes at an arbitrary length, which puts the first
        // prefill window's start mid-grid — its width differs run-to-run with the cache state, and
        // window width perturbs the prefill hiddens by ulps (the documented chunked-prefill caveat).
        // That made the SAME request's token stream depend on WHO ELSE had used the box: the
        // load-invariance failure. Ring-only reuse makes the window decomposition a pure function
        // of plen — [0,512),[512,1024),...,[512k,plen) — identical for cold, warm, solo, and
        // loaded runs, because the ring snapshot at 512k was itself produced by that same
        // window sequence (snapshots are bit-exact). Cost: reuse precision drops from token-exact
        // to the 512-token grid — a hit re-prefills up to RING_CKPT_STRIDE-1 extra tokens
        // (<=0.75 s at ~690 tok/s TP2 prefill; typical ~0.35 s), and verbatim-replay clients
        // (opencode) re-prefill the round-down remainder instead of skipping 100%.
        // --prefix-grid-reuse=0 restores token-exact Live/Ckpt reuse (diagnostics-only A/B).
        let grid_reuse = crate::opts::var(crate::opt!("prefix-grid-reuse")).map_or(true, |v| v != "0");
        // Phase P4: proactive TP=1 UMA pressure trim BEFORE allocating prefill/pool buffers
        // (accounts for transient chunk activations + lazy KV/QSA page commit and trims CUDA mempool).
        let init_headroom = self.estimate_prefill_uma_headroom(
            req.prompt.len().min(self.prefill_chunk),
            req.prompt.len(),
        );
        self.reclaim_prefix_pool_for_uma(init_headroom, None);
        // Phase P0: prompt_logprobs MUST prefill from pos 0 (reuse = 0) so every prompt token is scored.
        let best = if !self.prefix_cache || req.prompt_logprobs { None } else {
            let mut ring_cands = Vec::new();
            let mut exact_cands = Vec::new();
            for (i, &sl) in self.free_slots.iter().enumerate() {
                let live = common_prefix_len(&self.slot_cache[sl], &req.prompt);
                let ckpt = common_prefix_len(&self.slot_ckpt_seq[sl], &req.prompt);
                if live > 0 && live == self.slot_cache[sl].len() && live < req.prompt.len()
                    && images_compatible(&self.slot_cache_images[sl], &req_imgs, live)
                {
                    exact_cands.push((i, sl, live, From_::Live, live));
                }
                if ckpt > 0 && ckpt == self.slot_ckpt_seq[sl].len()
                    && (ckpt < req.prompt.len()
                        || (ckpt == req.prompt.len() && self.slot_ckpt_first_tok[sl].is_some()))
                    && images_compatible(&self.slot_ckpt_images[sl], &req_imgs, ckpt)
                {
                    exact_cands.push((i, sl, ckpt, From_::Ckpt, live));
                }
                // A6 ring checkpoints: entry j holds the GDN state at absolute length
                // slot_ring_len[sl][j] — reusable when that whole prefix matches (lcp ≥ len).
                if live > 0 {
                    for (j, &rlen) in self.slot_ring_len[sl].iter().enumerate() {
                        if rlen > 0 && rlen <= live && rlen < req.prompt.len()
                            && images_compatible(&self.slot_cache_images[sl], &req_imgs, rlen)
                        {
                            ring_cands.push((i, sl, rlen, From_::Ring(j), live));
                        }
                    }
                }
            }
            if grid_reuse {
                // Prefer 512-grid ring checkpoints for load-invariant chunk decomposition, UNLESS an
                // exact Live/Ckpt hit covers >= plen - 1 tokens (verbatim prompt replay!) or no ring
                // checkpoint matches (short prompts/turns < 512 tokens).
                let best_ring = ring_cands.into_iter().max_by_key(|&(_, _, l, _, _)| l);
                let best_exact = exact_cands.into_iter().max_by_key(|&(_, _, l, _, _)| l);
                match (best_ring, best_exact) {
                    (Some(r), Some(e)) if e.2 > r.2 && e.2 + 1 >= req.prompt.len() => Some(e),
                    (Some(r), _) => Some(r),
                    (None, e) => e,
                }
            } else {
                ring_cands.into_iter().chain(exact_cands)
                    .max_by_key(|&(_, _, l, _, _)| l)
            }
        };

        // Wave 4C + Phase P3: Also search `self.prefix_pool` for a strictly deeper archived prefix
        // across previously evicted conversations — checking BOTH full archived entries AND their
        // multi-scale `ring_snaps` (so a shorter prompt or modified-suffix follow-up still hits an
        // archived 209K document at 2K/4K/8K/16K/32K/64K/128K/tail!).
        // Active-lane fork candidate (lazy KV pool only): a still-decoding
        // lane's checkpoint deeper than every free slot. The PrefixPool must
        // beat it too, so it counts toward the bar below.
        let fork_cand = self.active_fork_candidate(&req, &req_imgs);
        let slot_reuse_best = best.map_or(0, |(_, _, l, _, _)| l)
            .max(fork_cand.as_ref().map_or(0, |f| f.reuse));
        let pool_hit: Option<(usize, u64, usize, Option<usize>)> = if self.prefix_cache && !req.prompt_logprobs && self.prefix_pool.on() {
            let plen_req = req.prompt.len();
            let mut best_p: Option<(usize, u64, usize, Option<usize>)> = None;
            for i in 0..self.prefix_pool.len() {
                if let Some(e) = self.prefix_pool.get(i) {
                    let lcp = common_prefix_len(&e.toks, &req.prompt);
                    if lcp <= slot_reuse_best {
                        continue;
                    }
                    let n = e.toks.len();
                    let full_ok = lcp == n && (n < plen_req || (n == plen_req && e.buf.first_tok.is_some()));
                    if full_ok && images_compatible(&e.buf.imgs, &req_imgs, n) {
                        if best_p.map_or(true, |(_, _, b, _)| n > b) {
                            best_p = Some((i, e.id, n, None));
                        }
                    } else if !e.buf.snap.ring_snaps.is_empty() {
                        for (ri, rs) in e.buf.snap.ring_snaps.iter().enumerate() {
                            let rlen = rs.pos_len;
                            if rlen > slot_reuse_best && rlen <= lcp && rlen < plen_req
                                && images_compatible(&e.buf.imgs, &req_imgs, rlen)
                            {
                                if best_p.map_or(true, |(_, _, b, _)| rlen > b) {
                                    best_p = Some((i, e.id, rlen, Some(ri)));
                                }
                            }
                        }
                    }
                }
            }
            best_p
        } else {
            None
        };

        let (phys, mut reuse, from, live_at_admit) = if let Some((pidx, pid, pat, ring_idx)) = pool_hit {
            let Some(s) = pick_miss_slot(&mut self.free_slots, &self.slot_cache, self.prefix_cache) else {
                crate::reprintln!("[req] DROPPED: no free physical slot (free_slots=0) — caller capacity accounting disagrees with the slot table");
                let _ = req.tx.send(TokEvent::Finish { reason: "capacity".to_string() });
                return;
            };
            self.prefix_pool.touch(pidx);
            // Archive victim `s` before overwriting it (protecting `pid` from eviction).
            self.archive_slot_to_pool(s, Some(pid));
            // The restore overwrites the slot: break any page aliasing first so
            // the copy cannot disturb another lane sharing those pages. A
            // failed write barrier must not fall through to the copy.
            if let Err(e) = self.gpu.kv_pool_privatize_past(&mut self.state, s, 0) {
                crate::reprintln!("[kv-vmm] privatize slot {s} before prefix-pool restore failed ({e:#}) — finish=length");
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.kv_pool_invalidate_slot(s);
                self.free_slots.push(s);
                let _ = req.tx.send(TokEvent::Finish { reason: "length".to_string() });
                return;
            }
            // Shared KV pool: ensure the destination extent BEFORE the restore copy
            // writes it (evicting idle slots, never the entry being restored).
            if !self.kv_pool_room(s, pat, Some(pid)) {
                crate::reprintln!(
                    "[kv-vmm] pool full: {}-token prompt (prefix-pool restore of {pat}) \
                     cannot fit — finish=length", req.prompt.len());
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.kv_pool_invalidate_slot(s);
                self.free_slots.push(s);
                let _ = req.tx.send(TokEvent::Finish { reason: "length".to_string() });
                return;
            }
            if let Some(cur_idx) = self.prefix_pool.index_of(pid) {
                let t_res = std::time::Instant::now();
                let (toks_restored, imgs_restored, first_tok_restored, mtp_h_restored, restored_ok, restored_rings) = {
                    let e = self.prefix_pool.get(cur_idx).unwrap();
                    let ok = self.gpu.restore_slot_prefix_snap_at(
                        &mut self.state, s, s, self.kv_stride, &e.buf.snap, pat, ring_idx,
                    ).is_ok();
                    let mut r_restored: Vec<(usize, usize)> = Vec::new();
                    if ok {
                        if ring_idx.is_none() {
                            if let (Some(df2), Some(ring_snap)) = (self.df2.as_mut(), e.buf.df2_ring.as_ref()) {
                                df2.restore_pool_ring_into_slot(s, ring_snap, pat);
                            }
                        } else if let Some(df2) = self.df2.as_mut() {
                            df2.invalidate_slot_ring(s);
                        }
                        let mut sim_lens = vec![0usize; RING_CKPT_K];
                        let mut sim_cursor = 0usize;
                        for rs in &e.buf.snap.ring_snaps {
                            if rs.pos_len > 0 && rs.pos_len <= pat && rs.pos_len % RING_CKPT_STRIDE == 0 {
                                let j = pick_ring_slot_idx(rs.pos_len, &sim_lens, &mut sim_cursor);
                                if self.gpu.restore_ring_state_snap_into(
                                    &self.state, self.ring_ckpt_slot + s * RING_CKPT_K + j, rs,
                                ).is_ok() {
                                    sim_lens[j] = rs.pos_len;
                                    r_restored.push((j, rs.pos_len));
                                }
                            }
                        }
                    }
                    let toks_cut = e.toks[..pat].to_vec();
                    let imgs_cut: Vec<ImageIdentity> = e.buf.imgs.iter().filter(|x| x.start < pat).copied().collect();
                    let (ft, mh) = if ring_idx.is_none() {
                        (e.buf.first_tok, e.buf.mtp_h.clone())
                    } else {
                        (None, None)
                    };
                    (toks_cut, imgs_cut, ft, mh, ok, r_restored)
                };
                if restored_ok {
                    self.gpu.copy_gdn_slot(&self.state, s, self.prompt_ckpt_slot + s);
                    self.slot_cache[s] = toks_restored.clone();
                    self.slot_cache_images[s] = imgs_restored.clone();
                    self.slot_ckpt_seq[s] = toks_restored;
                    self.slot_ckpt_images[s] = imgs_restored;
                    self.slot_ckpt_first_tok[s] = first_tok_restored;
                    self.slot_ckpt_mtp_h[s] = mtp_h_restored;
                    self.slot_ring_len[s].fill(0);
                    self.ring_cursor[s] = 0;
                    for (j, rlen) in restored_rings {
                        self.slot_ring_len[s][j] = rlen;
                    }
                    self.slot_dspark_len[s] = 0;
                    self.slot_mtp_primed_len[s] = 0;
                    crate::metrics::pfx_pool_hit(pat as u64, t_res.elapsed().as_micros() as u64);
                    (s, pat, Some(From_::Pool), pat)
                } else {
                    (s, 0, None, 0)
                }
            } else {
                (s, 0, None, 0)
            }
        } else if let Some(fork) = fork_cand {
            // Active-lane fork: resume from a still-decoding lane's checkpoint
            // in a free slot, aliasing only completely filled pages. The
            // source lane is untouched and keeps decoding.
            let Some(dst) = pick_miss_slot(&mut self.free_slots, &self.slot_cache, self.prefix_cache) else {
                crate::reprintln!("[req] DROPPED: no free physical slot (free_slots=0) — caller capacity accounting disagrees with the slot table");
                let _ = req.tx.send(TokEvent::Finish { reason: "capacity".to_string() });
                return;
            };
            self.archive_slot_to_pool(dst, None);
            let seal_end = self.gpu.sealkv_seal_end(&self.state, fork.src);
            match self.gpu.kv_pool_alias_fork(&mut self.state, fork.src, dst, fork.reuse, seal_end) {
                Ok(plan) => {
                    if !self.kv_pool_room(dst, fork.reuse, None) {
                        crate::reprintln!(
                            "[kv-vmm] pool full: {}-token prompt (active-lane fork of {}) \
                             cannot fit its private tail — finish=length",
                            req.prompt.len(), fork.reuse);
                        crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.gpu.kv_pool_alias_rollback(&mut self.state, dst, &plan);
                        self.kv_pool_invalidate_slot(dst);
                        self.free_slots.push(dst);
                        let _ = req.tx.send(TokEvent::Finish { reason: "length".to_string() });
                        return;
                    }
                    match self.gpu.kv_pool_copy_fork_tail(
                        &mut self.state, fork.src, dst, fork.reuse, seal_end, &plan,
                    ) {
                        Ok(()) => {
                            self.gpu.copy_gdn_slot(&self.state, fork.gdn_slot, dst);
                            self.gpu.copy_gdn_slot(&self.state, dst, self.prompt_ckpt_slot + dst);
                            self.slot_ring_len[dst].fill(0);
                            self.ring_cursor[dst] = 0;
                            for rj in 0..RING_CKPT_K {
                                let rlen = self.slot_ring_len[fork.src][rj];
                                if rlen > 0 && rlen <= fork.reuse {
                                    self.gpu.copy_gdn_slot(
                                        &self.state,
                                        self.ring_ckpt_slot + fork.src * RING_CKPT_K + rj,
                                        self.ring_ckpt_slot + dst * RING_CKPT_K + rj,
                                    );
                                    self.slot_ring_len[dst][rj] = rlen;
                                }
                            }
                            let toks_cut = req.prompt[..fork.reuse].to_vec();
                            let imgs_cut: Vec<ImageIdentity> = fork.images.iter()
                                .filter(|x| x.start < fork.reuse).copied().collect();
                            self.slot_cache[dst] = toks_cut.clone();
                            self.slot_cache_images[dst] = imgs_cut.clone();
                            self.slot_ckpt_seq[dst] = toks_cut;
                            self.slot_ckpt_images[dst] = imgs_cut;
                            self.slot_ckpt_first_tok[dst] = None;
                            self.slot_ckpt_mtp_h[dst] = None;
                            self.slot_dspark_len[dst] = 0;
                            self.slot_mtp_primed_len[dst] = 0;
                            self.gpu.frontier_clamp(&mut self.state, dst, 0);
                            if let Some(df2) = self.df2.as_mut() {
                                df2.invalidate_slot_ring(dst);
                            }
                            crate::kv_vmm::FORKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            crate::reprintln!(
                                "[kv-vmm] active-lane fork ({}): slot {} -> {dst}, reuse {} of {} tokens, \
                                 {} pages aliased, {:.1} MiB tail copied",
                                fork.kind, fork.src, fork.reuse, req.prompt.len(),
                                plan.shared_pages(), plan.copy_bytes() as f64 / (1024.0 * 1024.0));
                            (dst, fork.reuse, Some(From_::Fork), fork.reuse)
                        }
                        Err(e) => {
                            crate::reprintln!("[kv-vmm] active-lane fork tail copy failed ({e:#}); cold prefill");
                            self.gpu.kv_pool_alias_rollback(&mut self.state, dst, &plan);
                            self.kv_pool_invalidate_slot(dst);
                            (dst, 0, None, 0)
                        }
                    }
                }
                Err(e) => {
                    crate::reprintln!("[kv-vmm] active-lane fork failed ({e:#}); cold prefill");
                    self.kv_pool_invalidate_slot(dst);
                    (dst, 0, None, 0)
                }
            }
        } else {
            match best {
                Some((idx, sl, l, f, live)) => {
                    // Phase P3: Zero-pool-overhead Copy-On-Short-Hit slot preservation!
                    // If a short query hits a ring anchor inside a much longer live slot `sl`
                    // (e.g. a 2K/4K/8K query hitting a 209K slot), copy ONLY `0..l` KV+QSA+ring
                    // (~10 MB, < 0.1 ms) into another empty/shorter free slot `dst_sl`, keeping
                    // the 209K slot `sl` 100% intact in live VRAM (works even if prefix_pool == 0)!
                    let preserve_long = self.slot_cache[sl].len() > req.prompt.len().saturating_add(RING_CKPT_STRIDE);
                    let copy_target = if preserve_long && l > 0 {
                        if let From_::Ring(j) = f {
                            let sl_len = self.slot_cache[sl].len();
                            self.free_slots.iter().enumerate()
                                .filter(|&(k, &s)| k != idx && s != sl && self.slot_cache[s].len() < sl_len)
                                .min_by_key(|&(_, &s)| self.slot_cache[s].len())
                                .map(|(k, &s)| (k, s, j))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((alt_idx, dst_sl, ring_j)) = copy_target {
                        self.free_slots.remove(alt_idx);
                        self.archive_slot_to_pool(dst_sl, None);
                        // The copy overwrites the destination: break page aliasing
                        // first; on failure fall back to the source slot below
                        // rather than copying into possibly shared pages.
                        let privatized = self.gpu.kv_pool_privatize_past(&mut self.state, dst_sl, 0)
                            .map_err(|e| crate::reprintln!(
                                "[kv-vmm] privatize CopyRing destination {dst_sl} failed ({e:#})"))
                            .is_ok();
                        // Shared KV pool: destination extent mapped before the copy
                        // (source extent is already mapped — its cache claims `l` rows).
                        if privatized && self.kv_pool_room(dst_sl, l, None)
                            && self.gpu.copy_prefix_slot_range(&mut self.state, sl, dst_sl, self.kv_stride, l).is_ok() {
                            self.gpu.copy_gdn_slot(&self.state, self.ring_ckpt_slot + sl * RING_CKPT_K + ring_j, dst_sl);
                            self.gpu.copy_gdn_slot(&self.state, dst_sl, self.prompt_ckpt_slot + dst_sl);
                            self.slot_ring_len[dst_sl].fill(0);
                            self.ring_cursor[dst_sl] = 0;
                            for rj in 0..RING_CKPT_K {
                                let rlen = self.slot_ring_len[sl][rj];
                                if rlen > 0 && rlen <= l {
                                    self.gpu.copy_gdn_slot(
                                        &self.state,
                                        self.ring_ckpt_slot + sl * RING_CKPT_K + rj,
                                        self.ring_ckpt_slot + dst_sl * RING_CKPT_K + rj,
                                    );
                                    self.slot_ring_len[dst_sl][rj] = rlen;
                                }
                            }
                            let toks_cut = self.slot_cache[sl][..l].to_vec();
                            let imgs_cut: Vec<ImageIdentity> = self.slot_cache_images[sl].iter()
                                .filter(|x| x.start < l).copied().collect();
                            self.slot_cache[dst_sl] = toks_cut.clone();
                            self.slot_cache_images[dst_sl] = imgs_cut.clone();
                            self.slot_ckpt_seq[dst_sl] = toks_cut;
                            self.slot_ckpt_images[dst_sl] = imgs_cut;
                            self.slot_ckpt_first_tok[dst_sl] = None;
                            self.slot_ckpt_mtp_h[dst_sl] = None;
                            self.slot_dspark_len[dst_sl] = 0;
                            self.slot_mtp_primed_len[dst_sl] = 0;
                            if let Some(df2) = self.df2.as_mut() {
                                df2.invalidate_slot_ring(dst_sl);
                            }
                            (dst_sl, l, Some(From_::CopyRing), l)
                        } else {
                            // Destination may be partly copied / privatized: its old
                            // cached-prefix claim no longer describes its pages.
                            self.kv_pool_invalidate_slot(dst_sl);
                            self.free_slots.push(dst_sl);
                            let sl_idx = self.free_slots.iter().position(|&s| s == sl).unwrap();
                            self.free_slots.remove(sl_idx);
                            self.archive_slot_to_pool(sl, None);
                            (sl, l, Some(f), live)
                        }
                    } else {
                        self.free_slots.remove(idx);
                        if preserve_long {
                            self.archive_slot_to_pool(sl, None);
                        }
                        (sl, l, Some(f), live)
                    }
                }
                None => match pick_miss_slot(&mut self.free_slots, &self.slot_cache, self.prefix_cache) {
                    Some(s) => {
                        let live = common_prefix_len(&self.slot_cache[s], &req.prompt);
                        // Archive outgoing victim slot `s` into `prefix_pool` before overwriting it!
                        self.archive_slot_to_pool(s, None);
                        if self.prefix_pool.on() && !self.prefix_pool.is_empty() {
                            crate::metrics::pfx_pool_miss();
                        }
                        (s, 0, None, live)
                    }
                    None => {
                        // NO SILENT DROPS (P10 lesson): dropping a BatchRequest drops its `tx`, which
                        // closes the client's SSE stream with no tokens and no error — the same
                        // client-visible symptom as the pf8 OOB class. Capacity is the CALLER's job, so
                        // reaching here means the caller's accounting and the slot table disagree;
                        // say so, and tell the client instead of hanging it.
                        crate::reprintln!("[req] DROPPED: no free physical slot (free_slots=0) — caller capacity                                accounting disagrees with the slot table");
                        let _ = req.tx.send(TokEvent::Finish { reason: "capacity".to_string() });
                        return;
                    }
                },
            }
        };

        // Resuming from the checkpoint (or a ring entry) means winding the slot's GDN state BACK
        // to that point. (KV is untouched: positions 0..reuse still hold this very prefix's keys,
        // and the suffix prefill overwrites everything after.)
        match from {
            Some(From_::Ckpt) => {
                self.gpu.copy_gdn_slot(&self.state, self.prompt_ckpt_slot + phys, phys);
            }
            Some(From_::Ring(j)) => {
                self.gpu.copy_gdn_slot(&self.state, self.ring_ckpt_slot + phys * RING_CKPT_K + j, phys);
                if crate::opts::var(crate::opt!("dump-pfhash")).is_ok() {
                    // Phase-8 [pfhash]: state ACTUALLY sitting in the slot right after the ring
                    // restore — compare against [ring-hash] printed at snapshot time (cold run).
                    eprintln!("[pre-hash] reuse={}{}", reuse, self.gpu.pf_hash(&self.state, phys, None));
                }
                // Milestone 4 (Item #7): FrontierReplay — advance GDN + PLE state from the 512-grid
                // ring checkpoint `reuse` up to `target` (<= live, <= valid_end, < plen) via
                // state-only conv1d + GDN recurrence + PLE conv state, skipping up to 511 full
                // 40-layer MoE+FA+HC prefill tokens!
                if let Some(target) = self.gpu.frontier_replay_target(
                    &self.state, phys, reuse, live_at_admit, req.prompt.len(),
                ) {
                    if images_compatible(&self.slot_cache_images[phys], &req_imgs, target) {
                        let t_fr = std::time::Instant::now();
                        let old_reuse = reuse;
                        self.gpu.frontier_replay_slot(
                            &mut self.pool, &mut self.state, phys, old_reuse, target, &req.prompt[..target],
                        );
                        reuse = target;
                        crate::reprintln!(
                            "[req] frontier-replay: slot={phys} {old_reuse} -> {target} (+{} toks state-only in {:.2}ms, plen={})",
                            target - old_reuse,
                            t_fr.elapsed().as_secs_f64() * 1000.0,
                            req.prompt.len(),
                        );
                    }
                }
            }
            _ => {}
        }
        // Ring entries past the reuse point are invalidated: their positions get re-occupied by
        // the new prefill's snapshots. Entries at lengths ≤ reuse stay valid (state is a pure
        // function of the token prefix, which did not change).
        let src_early = self.mtp.spec_source();
        if reuse == 0 {
            self.ring_cursor[phys] = 0;
        }
        for rlen in self.slot_ring_len[phys].iter_mut() {
            if *rlen > reuse { *rlen = 0; }
        }
        // A6: the DSpark ring rows [0, reuse) are exactly valid when the previous dspark lane in
        // THIS slot covered them (single-tenant b==1 ring; rows are a pure function of the token
        // prefix). Carry the ring over (rewind nprev) instead of degrading the lane to MTP.
        // IDENTITY (PLAN/DSPARK_RING_IDENTITY_SPEC.md): length alone is NOT sufficient — the round
        // is ONE shared buffer while this bookkeeping is per slot, so an interleaved request on
        // another slot can leave the ring holding a foreign prefix. Require the claim to name THIS
        // slot; otherwise `rewind` would preserve rows that are not this prefix's and the lane
        // would draft from them (a tau loss, invisible to every losslessness gate).
        let dspark_ring_slot = self.dspark.as_ref().and_then(|d| d.ring_slot());
        // Diagnostics-only negative control (PLAN/DSPARK_RING_IDENTITY_SPEC.md §4 gate 2): drop
        // ONLY the identity term, reproducing the pre-guard length-only carry so the hazard can be
        // made to bite (the twin of DF2's --df2-carry-len-only). Never set outside a gate run.
        let dspark_ring_blind = crate::opts::var(crate::opt!("dspark-ring-blind")).is_ok();
        let dspark_carry = reuse > 0 && src_early == SpecSource::Dspark
            && self.slot_dspark_len[phys] >= reuse
            && (dspark_ring_slot == Some(phys) || dspark_ring_blind);
        if !dspark_carry {
            self.slot_dspark_len[phys] = 0;
            // The claim must be dropped alongside the length — every path that today zeroes the
            // length invalidates the identity too (mirrors `Df2Round::invalidate_ring`).
            if let Some(d) = self.dspark.as_mut() { d.invalidate_ring(); }
        }

        // On a miss, report the prefix we COULD have reused. This is the only way to see the size of
        // the opportunity we are leaving on the floor — and it is what exposed the 88% waste.
        if reuse == 0 {            if let Some((best, cached)) = self.free_slots.iter().chain(std::iter::once(&phys))
                .flat_map(|&sl| [(common_prefix_len(&self.slot_cache[sl], &req.prompt), self.slot_cache[sl].len()),
                                 (common_prefix_len(&self.slot_ckpt_seq[sl], &req.prompt), self.slot_ckpt_seq[sl].len())])
                .max_by_key(|&(l, _)| l) {
                if best > 64 {
                    crate::reprintln!("[req] prefix MISS: {} of {} prompt tokens match a cached sequence of {} \
                               — unusable, the GDN recurrent state only exists at token {}",
                              best, req.prompt.len(), cached, cached);
                }
            }
        }
        let greedy = req.temperature < 1e-6;
        let temperature = req.temperature;
        let top_p = req.top_p;
        let top_k = req.top_k;
        let min_p = req.min_p;
        // TOPKM1 (PR #29 follow-up): on the batched GPU samplers a request's top_k 0 ("no top-k
        // truncation", also what the server maps a negative top_k to) and any top_k above their
        // candidate limit are served as top-64 (crate::sampler::gpu_top_k). Count it and say so once
        // per boot, so a client that asked for the full law can see what it got. The CPU sampler
        // (--cpu-sample) applies no limit; greedy and top_k 1 never reach a sampler.
        if self.gpu_sample && !greedy && top_k != 1 && crate::sampler::gpu_top_k_capped(top_k) {
            crate::metrics::top_k_capped();
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::reprintln!("[req] top_k {} requested ({}): this model family's GPU sampler keeps the {} most likely tokens \
                                   per step (its candidate limit), so this request and every later one like it is served with \
                                   top_k {}; the CPU sampler (--cpu-sample) applies no limit. Counted in \
                                   velogb10_top_k_capped_total; this line prints once per boot.",
                                  top_k, if top_k == 0 { "no top-k truncation" } else { "above the limit" },
                                  crate::sampler::GPU_SAMPLE_K_MAX, crate::sampler::GPU_SAMPLE_K_MAX);
            }
        }
        let req_prompt_logprobs = req.prompt_logprobs;
        let domain = req.domain;
        let tx = req.tx;
        let plen = req.prompt.len();
        let prompt = req.prompt;
        let max_new = req.max_new;
        let min_new = req.min_new;
        let ignore_eos = req.ignore_eos;
        let req_ckpt_at = req.ckpt_at;
        let rep_penalty = req.rep_penalty;
        let presence_penalty = req.presence_penalty;
        let frequency_penalty = req.frequency_penalty;
        let _has_penalty = rep_penalty > 1.0 || presence_penalty > 0.0 || frequency_penalty > 0.0;
        let will_use_mtp = self.mtp.active();
        if mtp_dispatch_trace() {
            crate::reprintln!("[b31-trace] admit: active={} depth={} src={:?} reuse={} plen={}",
                      will_use_mtp, self.mtp.depth(), self.mtp.spec_source(), reuse, plen);
        }
        // S5F: does THIS lane take the DFlash2 path? Requires the source + a resident round + a
        // full prompt prime (reuse == 0 — a prefix-hit lane's ring cannot be trusted for the
        // reused prefix, so it falls back to MTP/batched; prefix-cache + DFlash2 is out of scope
        // for S5F and documented as such).
        let src = self.mtp.spec_source();
        // DF2_CARRY: the DFlash2 twin of the A6 prefix-cache carve-out. The exact conditions —
        // and why a length-only copy of DSpark's check would be wrong (the DF2 ring is MODULO,
        // DSpark's is LINEAR) — are documented on `df2_carry_ok` and unit-tested in `mod df2_carry`.
        // Capture the ring state BEFORE any invalidation below: the log must report the guard's
        // INPUTS, not the state it leaves behind (reading it after made a refused carry print as
        // if the ring had never been bound).
        let (ring_slot_in, ring_len_in, use_prompt_snap) = self.df2.as_ref()
            .map(|d| d.select_carry_ring_for_slot(phys, reuse, plen)).unwrap_or((None, 0, false));
        let df2_carry = self.df2.is_some() && df2_carry_ok(
            self.df2_carry_enabled, is_df2_src(src), reuse, plen, phys,
            ring_slot_in, ring_len_in, crate::opts::var(crate::opt!("df2-carry-len-only")).is_ok());
        // Does the ring's claim on THIS slot survive this admit?
        let ring_claim_survives = ring_len_in > 0 && live_at_admit >= ring_len_in.min(plen);
        if !df2_carry {
            if let Some(d) = self.df2.as_mut() {
                d.invalidate_slot_ring_if_diverged(phys, live_at_admit, plen);
            }
        }
        if reuse > 0 {
            let kind = match from {
                Some(From_::Live) => "live",
                Some(From_::Ckpt) => "ckpt",
                Some(From_::Ring(_)) => "ring",
                Some(From_::Pool) => "pool",
                Some(From_::CopyRing) => "copy-ring",
                Some(From_::Fork) => "fork",
                None => unreachable!(),
            };
            // DF2_CARRY telemetry (spec §6.7): print the guard's own INPUTS, so a refusal is
            // diagnosable rather than inferred. `ring_len` is the frontier N that `N <= plen`
            // bounds. All four booleans are what `df2_carry_ok` actually evaluated.
            crate::reprintln!("[req] prefix HIT: reuse={reuse} of plen={plen} ({kind}, dspark_carry={dspark_carry}, blind={dspark_ring_blind}, \
                       df2_carry={df2_carry} [enabled={} df2_src={} ring_slot={ring_slot_in:?} phys={phys} \
                       ring_len={ring_len_in} reuse<=len={} len<=plen={} live={live_at_admit} claim_kept={}])",
                      self.df2_carry_enabled, is_df2_src(src),
                      ring_len_in >= reuse, ring_len_in <= plen, ring_claim_survives);
            // S2 (REL_V0_7_3): tell the HANDLER too, not just the log — `cached_tokens` was
            // always 0 on the NVFP4 server because this event was never sent from this HIT
            // path (EXL3 sends it at its admit; see exl3_serve.rs `Admitted`). Once, right
            // here at admission, before any token is generated.
            let _ = tx.send(TokEvent::Admitted { cached_tokens: reuse as u32 });
        }
        // W2: the DFlash2 round is not schema-masked in this release — a schema request keeps the
        // plain decode path instead of an unmasked draft/verify round.
        // Wave 3 (#3) + Wave 4D: with the per-slot ring bank enabled, prime DWarp for any live lane
        // up to `max_batch` — lanes `b = 2..4` run packed DWarp immediately, while lanes admitted
        // during a `b >= 5` burst lazily stage Phase-B taps and seamlessly engage DWarp once `b <= 4`!
        let live_count = self.lanes.iter().filter(|l| l.is_some()).count();
        let df2_bank_on = self.df2.as_ref().is_some_and(|d| d.slot_ring_bank_enabled());
        // Phase P3: when a prefix hit leaves >= ring() (2048) uncached suffix tokens, suffix priming
        // completely refills 100% of the modulo DWarp ring `[plen-2048..plen)` from scratch — so
        // DWarp stays active even on multi-scale pool/ring-anchor hits without `df2_carry`!
        let df2_suffix_refill = !df2_carry && reuse > 0 && plen.saturating_sub(reuse) >= crate::dflash2::sliding_window();
        let will_use_df2 = will_use_mtp && is_df2_src(src)
            && self.df2.is_some() && self.df2_prime.is_some()
            && (live_count == 0 || (df2_bank_on && live_count < self.max_batch && !self.cov_trace && self.step_dump.is_none()))
            && (reuse == 0 || df2_carry || df2_suffix_refill)
            && (req_schema.is_none() || crate::batch::gaad::gaad_enabled());
        // WI1: the DSpark twin of will_use_df2. A6 softens the prefix carve-out: a prefix-hit
        // lane whose slot carries a valid DSpark ring for the reused range (dspark_carry) keeps
        // the DSpark path — the ring rows [0, reuse) are exactly valid and only the suffix gets
        // primed. Without a carried ring the old rule stands (the ring cannot be rebuilt from
        // stored trunk state: the drafter consumes trunk tap hiddens, which are not retained).
        // P14: the v1 lane runs only on a lane whose ctx feature covers the WHOLE prompt (the
        // drafter conditions on every committed position, and a prefix-cache hit skips the prefill
        // that fills it) and only for greedy requests (v1 is greedy-only by construction).
        let will_use_dflash = will_use_mtp && src == SpecSource::DFlash && self.dflash.is_some()
            && reuse == 0 && greedy && req_schema.is_none();
        self.dflash_prime_done = false;
        self.dflash_prime_armed = will_use_dflash;
        if src == SpecSource::DFlash && self.dflash.is_none() && !self.dflash_fallback_logged {
            eprintln!("[dflash] SpecSource=dflash but no v1 lane is resident — serving via MTP \
                       (install the artifact with --draft-dir <dir>, or --spec-source without a drafter to serve MTP)");
            self.dflash_fallback_logged = true;
        }
        if src == SpecSource::DFlash && self.dflash.is_some() && !will_use_dflash
            && !self.dflash_carry_logged {
            eprintln!("[dflash] v1 lane NOT primed for this request (prefix reuse {reuse}, greedy \
                       {greedy}): serving it with MTP — the v1 lane never runs on a partial ctx");
            self.dflash_carry_logged = true;
        }
        let will_use_dspark = will_use_mtp && src == SpecSource::Dspark
            && self.dspark.is_some() && self.dspark_prime.is_some() && (reuse == 0 || dspark_carry)
            && req_schema.is_none();
        if src == SpecSource::Dspark && self.dspark.is_none() && !self.dspark_fallback_logged {
            crate::reprintln!("[dspark] SpecSource=dspark but the DSpark round is NOT resident — serving via \
                       MTP per the standing-directive fallback (absent/failed artifact is never a \
                       hard failure)");
            self.dspark_fallback_logged = true;
        }
        if is_df2_src(src) && self.df2.is_none() && !self.df2_fallback_logged {
            crate::reprintln!("[df2] SpecSource=DFlash2 but the DFlash2 round is NOT resident — serving via \
                       MTP per the standing-directive fallback (absent/failed artifact is never a \
                       hard failure)");
            self.df2_fallback_logged = true;
        }
        // TTFT fix 0 attribution (--prefill-trace): admission-phase wall times. The window's
        // prefill_batch and mtp_prime_prompt each end with a sync, so their timers are honest
        // without extra syncs; `other` is the residue (pool trim, slot zeroing, lane bookkeeping).
        let received_at = req.received_at;
        let trace_pf = crate::opts::var(crate::opt!("prefill-trace")).ok().is_some();
        let admit_t0 = std::time::Instant::now();
        let mut pf_mark = admit_t0;
        let mut t_memsets = 0.0f64;
        let mut t_prefill = 0.0f64;
        let mut t_prime = 0.0f64;

        let cfg = self.gpu.cfg().clone();
        let h = cfg.hidden_size;

        // The KV cache is exactly `kv_stride` positions deep. `write_kv_prefill` had no bound check, so
        // an over-long prompt wrote past the end of it and corrupted the neighbouring allocation. The
        // server rejects these before they get here; this is the backstop for every other caller (the
        // bench paths admit requests directly).
        // B8 blocker B: the MTP draft/verify/re-prime step writes rows up to plen + max_new + depth,
        // so the PLAIN bound (max_new <= kv_stride - plen) is short by `depth` — a request that exactly
        // fills the context OOBs the MTP KV (the mtp_draft_step assert fires = a worker PANIC). Reserve
        // depth + 8 (the τ floor's slop) when MTP is active, using the policy MAX depth so a later
        // depth-upswitch can't cross the line mid-request. Plain decode needs no such headroom (1 slot
        // of slop). All inputs are replicated state, so both TP ranks reject identically.
        // (PR #4 expresses this as `decode_headroom(will_use_mtp)`; the depth it reserved is the
        // same MAX_AUTO_DEPTH + 8 — dev's clamp-before-reject refinement below is kept.)
        let mtp_headroom = decode_headroom(will_use_mtp);
        // BUG2 fix (2026-09-06, PLAN/FIX_8192_CHAT_TRUNCATION): CLAMP before rejecting. The server
        // grants room = max_seq_len - plen and cannot see this spec headroom, so with
        // --max-tokens >= max_seq_len every request that omitted max_tokens asked for the full
        // room and was REJECTED outright: completion_tokens=0, finish mapped to "length" — a
        // dead server for every default client (reproduced on master @ 286fdbd: plen 17 +
        // max_new 65519 + depth 8 + 8 > 65536). A request whose budget doesn't fit must still
        // generate what the KV cache holds (finish_reason: "length" is the contract for running
        // short); reject only when NOTHING fits (prompt + headroom alone fill the cache). The
        // bound this clamp enforces is exactly the one the reject used to enforce, so the
        // OOB-corruption protection is unchanged.
        let asked_max_new = max_new;
        let max_new = max_new.min(self.kv_stride.saturating_sub(plen + mtp_headroom));
        if max_new < asked_max_new {
            crate::reprintln!("[req] max_tokens clamped {} -> {} (KV stride {} − plen {plen} − spec headroom \
                       {mtp_headroom}; finish=length if generation runs out)",
                      asked_max_new, max_new, self.kv_stride);
        }
        let reject_msg = if plen >= self.kv_stride {
            Some(format!("prompt is {plen} tokens but the KV cache holds {} — raise --max-seq-len",
                         self.kv_stride))
        } else if max_new == 0 {
            Some(format!("plen {plen} + spec headroom {mtp_headroom} leaves no generation room in the \
                          KV stride {} (asked {asked_max_new}) — raise --max-seq-len",
                         self.kv_stride))
        } else {
            None
        };
        if let Some(msg) = reject_msg {
            crate::reprintln!("[req] REJECTED: {msg}");
            // Return the physical slot — it was popped above and losing it here permanently shrinks
            // capacity (handoff 6.10). Two consistency rules: (1) the push-back is deterministic, so
            // both TP ranks make the same next pick; (2) if the CKPT restore already ran, the slot's
            // LIVE state was wound back to the prompt checkpoint — the live metadata must follow it,
            // or a later Live pick would resume from a state the slot no longer holds.
            if from == Some(From_::Ckpt) {
                self.slot_cache[phys] = self.slot_ckpt_seq[phys].clone();
                self.slot_cache_images[phys] = self.slot_ckpt_images[phys].clone();
            }
            self.free_slots.push(phys);
            let _ = tx.send(TokEvent::Finish { reason: "context_length_exceeded".to_string() });
            return;
        }
        // (max_new was already clamped to the KV budget above the reject — BUG2 fix, 2026-09-06.)

        // Write barrier for aliased pages: the suffix prefill (or a cold
        // prefill at reuse 0) writes everything past `reuse`, including the
        // straddling page. Unmap any aliased pages there so the writes land
        // in private pages and cannot disturb a lane still sharing them.
        // Pages wholly inside the kept prefix stay aliased. When the seal
        // frontier already reached the 16-aligned boundary below `reuse`,
        // suffix prefill also reseals the partial block containing `reuse`,
        // so the sealed write barrier starts at that boundary (the COW in
        // privatize preserves kept bytes in the straddling page).
        let aligned_below = if reuse <= crate::gpu::SEALKV_SINK_CAP {
            crate::gpu::SEALKV_SINK_CAP
        } else {
            crate::gpu::SEALKV_SINK_CAP
                + ((reuse - crate::gpu::SEALKV_SINK_CAP) & !(crate::gpu::SEALKV_BLK_TOKENS - 1))
        };
        let sealed_keep = if self.gpu.sealkv_seal_end(&self.state, phys) >= aligned_below {
            aligned_below
        } else {
            reuse
        };
        if let Err(e) = self.gpu.kv_pool_privatize_past_split(&mut self.state, phys, sealed_keep, reuse) {
            // Continuing would write the suffix into pages another lane may
            // still alias — cross-lane KV corruption. End the request instead.
            crate::reprintln!("[kv-vmm] privatize slot {phys} past {reuse} failed ({e:#}) — finish=length");
            crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.kv_pool_invalidate_slot(phys);
            self.free_slots.push(phys);
            let _ = tx.send(TokEvent::Finish { reason: "length".to_string() });
            return;
        }

        // Shared KV pool: map the prompt's whole extent up front (evicting idle slots),
        // before any prefill window writes it. The run-loop gate already queued this
        // request while running lanes held the pool, so reaching here exhausted means
        // the prompt cannot fit the pool at all — finish `length`, never wait forever
        // and never prefill into unmapped rows.
        if !self.kv_pool_room(phys, plen, None) {
            crate::reprintln!(
                "[kv-vmm] pool full: {plen}-token prompt cannot fit the shared KV pool \
                 — finish=length (raise --kv-pool-gb or lower --max-seq-len)");
            crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.kv_pool_invalidate_slot(phys);
            self.free_slots.push(phys);
            let _ = tx.send(TokEvent::Finish { reason: "length".to_string() });
            return;
        }

        // Bound the pool. Safe here: `trim` synchronizes before freeing, and this runs before any GPU
        // work for this request. Without it the pool grows forever — see Pool::trim.
        self.pool.trim();

        // On a cache MISS, wipe the slot. On a HIT we must NOT: the GDN recurrent state and the conv1d
        // tail are exactly what we are reusing, and they only exist at the point the last request left
        // them. (KV beyond `reuse` is stale but unreachable — attention never reads past `pos`.)
        if reuse == 0 {
            self.gpu.zero_slot_state(&mut self.state, phys, self.kv_stride);
        } else {
            // E2 Fix 2: the hit leaves the slot's q4 dequant mirror intact and valid for [0, reuse),
            // but its rows PAST reuse are the previous request's — clamp the watermarks so this
            // request's windows re-dequant their own tail (KV past reuse gets overwritten).
            self.gpu.clamp_kv_mirrors(&mut self.state, phys, reuse);
            self.gpu.frontier_clamp(&mut self.state, phys, reuse);
        }
        let suffix = &prompt[reuse..];
        if reuse > 0 {
            crate::reprintln!("[req] prefix hit ({}): {}/{} tokens cached, prefilling {} ({:.0}% skipped)",
                      match from { Some(From_::Ckpt) => "prompt checkpoint",
                                   Some(From_::Ring(_)) | Some(From_::CopyRing) => "ring grid",
                                   Some(From_::Fork) => "active-lane fork",
                                   _ => "live state" },
                      reuse, plen, suffix.len(), 100.0 * reuse as f32 / plen as f32);
        }

        // Phase P3: Skip redundant MTP prompt priming (~9 s at 262K, +15-18% cold prefill speed)
        // when DWarp-v2 is active on this lane (non-schema, non-cov_trace). Also require that any
        // reused prefix `[0..reuse)` was actually primed into `mtp_kc[phys]` before priming a suffix!
        let skip_mtp_prime = will_use_df2
            && !self.cov_trace
            && req_schema.is_none();
        let mtp_prefix_valid = reuse == 0
            || (from != Some(From_::Pool) && from != Some(From_::CopyRing) && from != Some(From_::Fork)
                && self.slot_mtp_primed_len[phys] >= reuse);
        let prime_mtp = will_use_mtp && !skip_mtp_prime && mtp_prefix_valid;
        if prime_mtp {
            self.ensure_mtp_kv_allocated();
        }
        // MTP prompt-prime: over main positions 0..plen-2, step t writes (h_t, embed(prompt[t+1]))
        // into the lane's MTP KV at position t. Then seed the cursor hidden h_prev = h at plen-1.
        if prime_mtp && reuse == 0 {
            // Miss: a previously-finished lane may have left speculative KV here. alloc_zeros doesn't
            // zero, and stale KV → nondeterministic drafts. Compute-stream memset.
            // (b3, EXPERT_TTFT_PREFILL_RESPONSE): zero only the positions the prime will write,
            // [0, plen) — positions >= plen are written by drafting before it attends. The cache is
            // head-major ([nkv, kv_stride, hd] bf16, head h at h·kv_stride·hd·2), so a contiguous
            // `nkv·plen·...` memset would only reach head 0 — one memset per head. The old full-cache
            // memset was 1.07 GB ≈ 4.2 ms of every MTP-on admission's TTFT; the full extent stays on
            // any path with `reuse > 0` (the CKPT-restore case, where the safe bound is less obvious).
            if trace_pf { pf_mark = std::time::Instant::now(); }
            let pos_bytes = plen * cfg.head_dim * 2;
            let head_stride = self.kv_stride * cfg.head_dim * 2;
            let kc_ptr = *self.mtp_kc[phys].device_ptr();
            let vc_ptr = *self.mtp_vc[phys].device_ptr();
            // §4.1b ROOT-CAUSE FIX: iterate the SHARD-AWARE head count. Under --tp-shard-mtp the
            // draft cache holds mtp_kv_heads() heads (1 at world=4), but this loop ran
            // cfg.num_kv_heads (4) — memsets at +8/+16/+24 MB past the buffer, corrupting whatever
            // followed in the VA layout (TP flags/rings/pools). That corruption WAS the entire
            // "first-MTP-step transport stall": proxies wedged, payloads arrived empty, K2' tails
            // timed out, and the memsets themselves faulted at ...aa000 when they crossed unmapped
            // VA (GPU coredumps: memset32, 8704 B = plen·hd·2, deterministic grid). Every alloc
            // site must use mtp_kv_heads() — this was the one loop that didn't.
            let nkv = self.gpu.mtp_kv_heads();
            for h in 0..nkv {
                self.gpu.memset_compute_stream(kc_ptr + (h * head_stride) as u64, pos_bytes);
                self.gpu.memset_compute_stream(vc_ptr + (h * head_stride) as u64, pos_bytes);
            }
            if trace_pf { t_memsets += pf_mark.elapsed().as_secs_f64(); }
        }
        let mtp_kc_ptr = *self.mtp_kc[phys].device_ptr();
        let mtp_vc_ptr = *self.mtp_vc[phys].device_ptr();

        // CHUNKED PREFILL. Prefill activation memory is O(prompt length) — ~1.2 MiB/token on 9B,
        // more on 27B — so a single-shot prefill of a long prompt OOMs (256K on 27B ≈ 400 GB). Process
        // the suffix in windows of PREFILL_CHUNK: each window's buffers are bounded by the chunk, and
        // the KV/GDN/conv state carries across windows via pos_start (the same mechanism prefix reuse
        // already uses). A prompt <= PREFILL_CHUNK is ONE window == the old single-shot path, so short
        // prompts are byte-identical to before; only long prompts (which would otherwise OOM) get
        // re-chunked, which perturbs their prefill hiddens by ulps — outside the batch-invariance
        // contract (prefill feeds decode and verify identically), so greedy MTP stays lossless.
        //
        // The message-boundary checkpoint (prefix cache) is honoured by snapshotting the GDN state
        // at `c` when a window ends there. Part-B (load invariance): under grid reuse a window is
        // NEVER SPLIT at `c` — window ends stay a pure function of absolute position (the next
        // RING_CKPT_STRIDE multiple, then plen), never of cache state. The snapshot still fires
        // when `c` coincides with a window end; otherwise slot_ckpt_seq is refreshed at prompt end
        // (it is diagnostics-only now — Ckpt no longer resumes anything under grid reuse).
        // Under grid_reuse, do not split short prompts (ckpt_at < 256) into two separate 40-layer
        // prefill passes (which adds ~28 ms solo and ~160 ms concurrent decode-interleave delay per
        // admission while pf_finish still saves the full prompt-end checkpoint for instant replay).
        let ckpt_at = req_ckpt_at
            .filter(|_| self.prefix_cache)
            .filter(|&c| c > reuse && c < plen)
            .filter(|&c| !grid_reuse || c >= 256);
        let mut first_sent = false;
        let mut w0 = reuse;
        // window by window (the prefill captures them into the wide prime sink; the round consumes
        // failure).
        // Community report 2026-10-02 (27B + DFlash2, --max-batch 2: "df2 ring nprev 512 != lane
        // pos 713", scheduler panic, exit 70): the round drafters (DFlash2 / DSpark / DFlash v1) own
        // ONE shared ring, and the reset/rewind below hands it to THIS request. A live lane still
        // drafting from it would read this request's prime as its own frontier; it goes stale here
        // and takes the MTP fallback (the standing degrade path, never a panic).
        if (will_use_df2 && !df2_bank_on) || will_use_dspark || will_use_dflash {
            let mut taken = 0usize;
            for l in self.lanes.iter_mut().flatten() {
                if l.df2_primed && !l.df2_stale { l.df2_stale = true; taken += 1; }
            }
            if taken > 0 {
                crate::reprintln!("[spec] round-drafter ring handed to the new request; {taken} live lane(s) continue on MTP");
            }
        }
        if will_use_df2 {
            if let Some(df2) = self.df2.as_mut() {
                // DF2_CARRY: on a carry, move the frontier to the reuse point and KEEP the ring
                // rows [0, reuse) — the suffix prime below only writes [reuse, plen), and its
                // ring rows are the complementary residues of the draft's read band, so the two
                // halves tile the band exactly. Cold start: full reset (which also drops the
                // identity claim). The window loop below already starts at w0 = reuse, and
                // prime_window sets nprev absolutely, so nothing else needs to change.
                if df2_carry {
                    df2.activate_slot_ring_ex(phys, reuse, use_prompt_snap);
                } else if reuse > 0 {
                    df2.prepare_suffix_refill_slot(phys, reuse);
                } else {
                    df2.prepare_cold_slot(phys);
                }
            }
            if let Some(ps) = self.df2_prime.as_ref() {
                self.gpu.set_df2_prime_sink(ps.clone());
            }
        }
        if will_use_dspark {
            if let Some(ds) = self.dspark.as_mut() {
                // A6 carry: rewind to the reuse point (rows [0, reuse) are this very prefix's
                // drafter KV); cold start: full reset.
                if dspark_carry {
                    ds.rewind(reuse);
                } else {
                    ds.reset();
                }
            }
            if let Some(ps) = self.dspark_prime.as_ref() {
                self.gpu.set_dspark_prime_sink(ps.clone());
            }
        }
        // ---------------------------------------------------------------------------------------
        // PLAN/SCHEDULER_2LANE_WORKDOC.md §3.1 — hand the WINDOW LOOP to a per-lane cursor.
        //
        // Everything above this line is the DECISION half of admission and stays here: capacity,
        // the context-length reject, the prefix-cache/reuse pick, `will_use_*`/carry, the slot
        // wipe/zero, the MTP memsets, the DF2/DSpark reset-or-rewind and the prime-sink arming.
        // Everything below moves into `PfCursor` and is advanced by the step loop, so a long
        // prompt's prefill no longer runs to completion inside one scheduler iteration.
        //
        // ORDERING NOTE (the reason arming stays here): at most ONE cursor exists at a time
        // (`BatchScheduler::pf`), so admission can never overlap an in-flight prime — the shared
        // `df2`/`dspark` rounds are reset and armed exactly where they always were relative to
        // their own lane's windows.
        // ---------------------------------------------------------------------------------------
        //
        // V3 vision: upload the merged image embeddings. The splice is armed per WINDOW (in
        // `pf_advance`), never for the whole prefill: `state.vision_embeds` is a GLOBAL field, and
        // a co-resident lane's window or decode step must never see this request's splice (§3.4).
        let vision = match req.image_embeds {
            Some(emb) if !req.image_spans.is_empty() && !emb.is_empty() => {
                let hb: Vec<half::bf16> = emb.iter().map(|&x| half::bf16::from_f32(x)).collect();
                let buf = self.gpu.dev().htod_sync_copy(&hb).expect("vision htod");
                Some((buf, req.image_spans.clone()))
            }
            _ => None,
        };
        // Seed: the request's (a seedless request got a random one at `intake`), else — only under
        // --seedless-seed prompt-hash — a hash of the prompt (identical request => identical text).
        // (Kept at admission so the cursor owns the whole lane-install payload.)
        let seed = req.seed.unwrap_or_else(|| {
            use std::hash::{Hash, Hasher};
            let mut sh = std::collections::hash_map::DefaultHasher::new();
            prompt.hash(&mut sh);
            sh.finish()
        });
        debug_assert!(self.pf.is_none(),
                      "one prefill cursor at a time — see BatchScheduler::pf (the shared df2/dspark \
                       rounds are primed window-by-window and cannot be interleaved)");
        let exact_first_tok = if reuse == plen {
            self.slot_ckpt_first_tok[phys]
        } else {
            None
        };
        let mtp_primed_ok = if !prime_mtp {
            false
        } else if reuse == plen {
            if from == Some(From_::Ckpt) {
                if let Some(ref h_saved) = self.slot_ckpt_mtp_h[phys] {
                    let ok = self.gpu.dev().htod_sync_copy_into(h_saved, &mut self.mtp_h_prev[phys]).is_ok();
                    if ok { self.gpu.dev().synchronize().unwrap(); }
                    ok
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            true
        };
        self.pf = Some(Box::new(PfCursor {
            phys, plen, reuse, w0: reuse, ckpt_at, grid_reuse, req_imgs,
            schema: req_schema.clone(),
            will_use_mtp, mtp_primed_ok, will_use_df2, will_use_dspark, df2_carry, dspark_carry,
            first_tok: exact_first_tok.unwrap_or(0), first_sent: false,
            prompt_logprobs: req_prompt_logprobs,
            prompt_lps: if req_prompt_logprobs { Vec::with_capacity(plen) } else { Vec::new() },
            pf_hash_str: String::new(),
            df2_primed_ok: true, dspark_primed_ok: true,
            tx, greedy, domain, temperature, top_p, top_k, min_p, max_new, min_new, ignore_eos,
            rep_penalty, presence_penalty, frequency_penalty, seed, received_at,
            trace_pf, admit_t0, t_memsets, t_prefill, t_prime, vision,
            prompt,
        }));
        // P11 W5a (--prefill-sched inline, owner-blessed escape): drain the whole prefill inside
        // this admission — the pre-P10 schedule. Decode lanes wait the FULL prompt (max gap = the
        // entire prefill, the posture the cursor replaced). A/B + emergency use; the cursor stays
        // the default. The window formula/order is untouched — schedule-only.
        if self.pf_inline {
            while self.pf.is_some() { self.pf_advance(); }
        }
    }

    /// Advance the in-flight prefill cursor by ONE window (SCHEDULER_2LANE §3.1/§3.3).
    ///
    /// This is the `while w0 < plen` body of `admit()` moved VERBATIM (§3.2 — the window formula is
    /// a NUMERIC contract, not a schedule: the pf8 padding family fails only when the pool's
    /// power-of-two capacity lands in a width gap, so "same windows, different order" is the whole
    /// safety argument and a re-derived formula would silently re-open the §0.2 counter-case #2
    /// class). No-op when nothing is prefilling.
    ///
    /// Budget policy (§3.3 option 1): ONE window per loop iteration, no knob. Deterministic — a
    /// pure function of scheduler state — which is what `run_tp_mirror`'s replay-by-wire contract
    /// requires (a wall-clock or memory-pressure budget would desync the ranks).
    pub(super) fn pf_advance(&mut self) {
        let Some(mut c) = self.pf.take() else { return };
        let phys = c.phys;
        let (plen, w0) = (c.plen, c.w0);
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        if w0 >= plen {
            // reuse == plen (a full prefix hit): today's inline loop never ran either, so the
            // post-loop tail must still execute (it streams the first token and installs the lane).
            self.pf_finish(*c);
            return;
        }
        // Shrink concurrent prefill chunks whenever another lane is actively decoding so
        // interleaved streaming gap stays <= ~0.7s while allowing incoming prefills to join
        // batched decode quickly (PREFILL_CHUNK_CONC = 4096 is 512-aligned for ring checkpoints;
        // dense non-QSA models past 32K drop to 2048; solo cold prefill keeps the full 8192 chunk).
        let chunk_cap = if self.lanes.iter().any(|l| l.is_some()) {
            let conc = if self.gpu.cfg().is_q4() || w0 < 32768 {
                PREFILL_CHUNK_CONC
            } else {
                PREFILL_CHUNK_CONC_DENSE_LONG
            };
            conc.min(self.prefill_chunk)
        } else {
            self.prefill_chunk
        };
        let mut w1 = (w0 + chunk_cap).min(plen);
        if !c.grid_reuse || plen <= RING_CKPT_STRIDE {
            // Token-exact reuse or short prompt (<= 512 tokens, where no ring checkpoint can fire):
            // honour the message boundary by splitting a window at `c` so Turn 2 (including
            // thinking-stripped turns) hits `From_::Ckpt` instead of missing.
            if let Some(ck) = c.ckpt_at { if w0 < ck && ck < w1 { w1 = ck; } }   // stop at the boundary
        }
        // Phase P3: Zero-split in-chunk multi-scale 512-grid checkpoints!
        // Cold prefill (`w0 == 0`) and grid-aligned windows (`w0 % 32 == 0`) keep the FULL `8192`-token
        // SM121a Tensor Core / TFQ5 window while capturing every `512`-grid anchor (`512..131072`) and
        // rolling tail directly inside `gdn_chunk_tc_v2_b`, `conv1d_prefill_state`, and `ple_forward_snaps`.
        // If `w0` starts off the 32-token grid (e.g. after FrontierReplay or a `< 512` prompt ckpt),
        // align ONLY that single leading window to the next `512`-boundary so every remaining 8K chunk
        // runs on-grid with zero splits.
        if self.prefix_cache && !c.prompt_logprobs {
            if w0 % 32 != 0 {
                let next_grid = ((w0 / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
                if next_grid < w1 {
                    w1 = next_grid;
                }
            } else if let Some(&anc) = RING_ANCHORS.iter().find(|&&a| a >= chunk_cap && w0 < a && a < w1) {
                w1 = anc;
            }
        }
        let (in_chunk_snaps, next_ring_lens, next_ring_cursor) =
            if self.prefix_cache
                && !c.prompt_logprobs
                && (w1 - w0) >= 256
                && w0 % 32 == 0
                && self.gpu.gdn_in_chunk_snap_supported()
            {
                let (snaps, nl, nc) = plan_in_chunk_ring_snaps(
                    w0, w1, self.ring_ckpt_slot + phys * RING_CKPT_K,
                    &self.slot_ring_len[phys], self.ring_cursor[phys],
                );
                if snaps.is_empty() { (snaps, None, 0) } else { (snaps, Some(nl), nc) }
            } else {
                (Vec::new(), None, 0)
            };
        // PLAN/TRIPWIRE_SPEC.md §3.2 + SCHEDULER_2LANE §5 gate 4: the WINDOW CENSUS. `--pool-census`
        // only, and NEVER on for a timing run. This is the artifact the scheduler's P4 gate diffs:
        // the multiset of `n = w1 - w0` values `prefill_batch` is presented for a fixed prompt mix,
        // plus the pf8 pad arithmetic each one implies (the pool-luck class of §0.2 counter-case #2).
        crate::gpu::pf_census_window(w0, w1, h);

        // V3 vision: arm the splice for THIS window only. `state.vision_embeds` is global (the
        // splice is consumed host-side inside `prefill_batch`), so it is armed immediately before
        // and disarmed immediately after — a co-resident lane's window must never inherit it.
        match c.vision.as_ref() {
            Some((buf, spans)) => {
                self.state.vision_embeds = Some(buf.clone());
                self.state.vision_spans = spans.clone();
            }
            None => { self.state.vision_embeds = None; self.state.vision_spans.clear(); }
        }

        let mut pf_mark = std::time::Instant::now();
        // P14: the v1 lane's ctx feature is filled by the trunk's own tap capture during the REAL
        // prefill (a position-addressed D2D per tapped layer per window, inside
        // `prefill_batch_range`) — no token-by-token prefill anywhere. NOTE: that capture site was
        // MISSING until the P14 repair; this comment described the design while the code primed the
        // lane from a surface no forward had written (see the capture site's comment in gpu.rs).
        if self.dflash_prime_armed { self.gpu.set_dflash_wide_pos(w0); }
        let lp_targets: Option<Vec<i32>> = if c.prompt_logprobs {
            let n_win = w1 - w0;
            let mut tgts = Vec::with_capacity(n_win);
            for r in 0..n_win {
                let next_pos = w0 + r + 1;
                if next_pos < plen {
                    tgts.push(c.prompt[next_pos] as i32);
                } else {
                    tgts.push(-1); // final row: score argmax first generated token
                }
            }
            Some(tgts)
        } else {
            None
        };
        // Phase P4: Reclaim LRU `prefix_pool` entries + trim CUDA mempool BEFORE large prefill chunks
        // (`>= 1024` tokens) on TP=1 128 GiB UMA so transient activations + KV page faults never trip
        // `memwatch` mid-prefill (`327K × 8` + `16 GiB` pool stays 100% crash-proof through 262K!).
        if w1 - w0 >= 1024 {
            let need = self.estimate_prefill_uma_headroom(w1 - w0, w1);
            self.reclaim_prefix_pool_for_uma(need, None);
        }

        let need_residual = (c.will_use_mtp && c.mtp_primed_ok)
            || (w1 == plen && crate::opts::var(crate::opt!("dump-pfhash")).is_ok());
        let (tok, hw, chunk_lps) = self.gpu.prefill_batch_ex_snaps(
            &mut self.pool, &c.prompt[w0..w1], &mut self.state, phys, self.kv_stride, w0,
            w1 == plen, lp_targets.as_deref(), &in_chunk_snaps, need_residual);
        if let Some(nl) = next_ring_lens {
            self.slot_ring_len[phys] = nl;
            self.ring_cursor[phys] = next_ring_cursor;
        }
        if let Some(lps) = chunk_lps {
            c.prompt_lps.extend_from_slice(&lps);
        }
        self.state.vision_embeds = None;
        self.state.vision_spans.clear();
        if c.trace_pf { c.t_prefill += pf_mark.elapsed().as_secs_f64(); }
        c.first_tok = tok;   // only the LAST window's token (at plen-1) is the prompt's next token
        if w1 == plen && self.dflash_prime_armed {
            // The prompt's columns [0, plen) are captured: hand them to the drafter (its KV append
            // happens lazily in the first draft step) and mark the lane primed.
            self.dflash_prime(w1);
            // The lane struct is created later in the admit path, so record the prime on the
            // scheduler and let the dispatch accept either flag (the v1 lane is b == 1 only).
            if let Some(l) = self.lanes[0].as_mut() { l.df2_primed = true; }
            self.dflash_prime_done = true;
            self.dflash_prime_armed = false;
        }
        if w1 == plen && crate::opts::var(crate::opt!("dump-pfhash")).is_ok() {
            // Phase-8 [pfhash]: warm-vs-cold prefill equality probe (diagnostics).
            c.pf_hash_str = self.gpu.pf_hash(&self.state, phys, Some((&hw, h, w1 - w0)));
        }

        // TTFT (b2, EXPERT_TTFT_PREFILL_RESPONSE): stream the first token the moment the last
        // window's prefill produced it — BEFORE the MTP prime + cursor copy below. The prime
        // only gates DRAFTING, which runs in decode_step after admission completes, so ordering
        // is preserved and semantics are unchanged; the client just sees its first chunk
        // ~6-9 ms earlier on MTP-on servers (P10 removed from the TTFT window).
        if w1 == plen && !c.first_sent {
            // W2 (Phase 13): a schema-constrained lane does NOT emit the prefill's own first
            // token. The prefill selection has no schema mask (it is a different code path), so
            // that token is unconstrained — observed as a leading '```' in the first W2 boot.
            // It becomes the FEED token of the first masked decode step instead, which means
            // every token the client sees came from a masked selection.
            if c.schema.is_some() {
                c.first_sent = true;
            } else {
                if c.prompt_logprobs && c.prompt_lps.len() == plen {
                    let _ = c.tx.send(TokEvent::PromptLogprobs(c.prompt_lps[..plen.saturating_sub(1)].to_vec()));
                    if let Some(&gen0_lp) = c.prompt_lps.last() {
                        let _ = c.tx.send(TokEvent::Logprob {
                            logprob: gen0_lp,
                            top: vec![(c.first_tok, gen0_lp)],
                        });
                    }
                }
                let _ = c.tx.send(TokEvent::Tok(c.first_tok));
                c.first_sent = true;
            }
            // The mirror replays the same admit and prints its own line to the node log;
            // the head's line is the measurement's signal. (tp_serving is true on BOTH ranks
            // in TP serving mode, so it cannot gate this — only rank selection could, and
            // the two lines are harmless in separate logs.)
            crate::reprintln!("[req] ttft={:.1}ms plen={}",
                      c.received_at.elapsed().as_secs_f64() * 1000.0, plen);
        }

        if c.will_use_mtp && c.mtp_primed_ok {
            // MTP prime pairs hidden[t] with token[t+1] for t in [w0, min(w1, plen-1)); position
            // plen-1 is never primed (no token plen to pair). hw's columns 0.. map to positions w0..
            let tok_end = w1.min(plen - 1);
            if tok_end > w0 {
                let mtp_kc_ptr = *self.mtp_kc[phys].device_ptr();
                let mtp_vc_ptr = *self.mtp_vc[phys].device_ptr();
                if c.trace_pf { pf_mark = std::time::Instant::now(); }
                self.gpu.mtp_prime_prompt(&mut self.pool, &hw, &c.prompt[w0 + 1..tok_end + 1],
                                          mtp_kc_ptr, mtp_vc_ptr, self.kv_stride, w0);
                if c.trace_pf { c.t_prime += pf_mark.elapsed().as_secs_f64(); }
            }
            // Cursor hidden = pre-norm h at the LAST prompt position, i.e. last column of the
            // final window.
            if w1 == plen {
                self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &hw, (w1 - w0) - 1);
            }
        }
        if c.will_use_dspark {
            // WI1: the DSpark prime twin — same window taps (dspark::TAP_LAYERS captures),
            // same large-M gemm_tiled path, same fail-soft contract.
            if let (Some(ds), Some(ps)) = (self.dspark.as_mut(), self.dspark_prime.as_ref()) {
                if let Err(e) = ds.prime_window(&ps.taps, w1 - w0, w0) {
                    crate::reprintln!("[dspark] prompt prime window {w0}..{w1} FAILED ({e:#}) — this lane \
                               will NOT take the DSpark path (falls back to MTP/batched)");
                    c.dspark_primed_ok = false;
                }
            }
        }
        if c.will_use_df2 && c.df2_primed_ok {
            // S5F + Wave 3 (#3): prime the DFlash2 ring with THIS window's taps. Under chunked
            // prefill interleaved with concurrent decode steps, another lane may have swapped into
            // the active ring between windows — restore `phys`'s partial ring first, then bind it.
            if let (Some(df2), Some(ps)) = (self.df2.as_mut(), self.df2_prime.as_ref()) {
                if df2.ring_slot() != Some(phys) || df2.nprev() != w0 {
                    if w0 == 0 {
                        df2.prepare_cold_slot(phys);
                    } else if !c.df2_carry && w0 == c.reuse {
                        df2.prepare_suffix_refill_slot(phys, w0);
                    } else {
                        df2.activate_slot_ring_ex(phys, w0, false);
                    }
                }
                if let Err(e) = df2.prime_window(&ps.taps, w1 - w0, w0) {
                    crate::reprintln!("[df2] prompt prime window {w0}..{w1} FAILED ({e:#}) — this lane \
                               will NOT take the DFlash2 path (falls back to MTP/batched)");
                    c.df2_primed_ok = false;
                    // DF2_CARRY: a failed prime can leave the ring half-overwritten, so the
                    // identity claim is no longer true — drop it rather than let a later
                    // request carry a partially primed ring.
                    df2.invalidate_slot_ring(phys);
                } else {
                    df2.note_ring(phys);
                }
            }
        }
        self.pool.release_bf16(hw, h * (w1 - w0));

        // Snapshot the GDN state at the message boundary (prefix cache), before the next window.
        if Some(w1) == c.ckpt_at {
            self.gpu.copy_gdn_slot(&self.state, phys, self.prompt_ckpt_slot + phys);
            self.slot_ckpt_seq[phys] = c.prompt[..w1].to_vec();
            self.slot_ckpt_images[phys] = c.req_imgs.iter()
                .filter(|x| x.start < w1).copied().collect();
            self.slot_ckpt_first_tok[phys] = None;
            self.slot_ckpt_mtp_h[phys] = None;
        }
        // A6: two-tier ring checkpoint at every 512-aligned boundary (including w1 == plen when
        // plen is an exact multiple of 512 so Turn 2 hits plen on the grid instead of plen - 512)
        // — fixed multi-scale anchors in slots 0..8 + rolling tail in slots 8..16.
        if self.prefix_cache && w1 > 0 && w1 % RING_CKPT_STRIDE == 0 {
            let j = pick_ring_slot_idx(w1, &self.slot_ring_len[phys], &mut self.ring_cursor[phys]);
            self.gpu.copy_gdn_slot(&self.state, phys,
                self.ring_ckpt_slot + phys * RING_CKPT_K + j);
            self.slot_ring_len[phys][j] = w1;
            if crate::opts::var(crate::opt!("dump-pfhash")).is_ok() && (w1 % 1024 == 0 || w1 >= plen - 512) {
                // Phase-8 [pfhash]: what the ring entry ACTUALLY holds at snapshot time, plus
                // the live slot state it was copied from — both hashed after the copy lands.
                crate::reprintln!("[ring-hash] w1={} j={} src{} ring{}",
                          w1, j, self.gpu.pf_hash(&self.state, phys, None),
                          self.gpu.pf_hash(&self.state, self.ring_ckpt_slot + phys * RING_CKPT_K + j, None));
            }
        }
        crate::metrics::sched_touch(); // H3: prefill chunk COMPLETE (long prefill stays live)
        c.w0 = w1;
        if c.w0 >= plen {   // the last window completed: the lane becomes visible NOW (§3.4)
            self.pf_finish(*c);
        } else {
            self.pf = Some(c);
        }
    }

    /// Complete an admission whose last window has run: `admit()`'s post-loop tail, moved verbatim.
    ///
    /// This is the ONLY place a partially-prefilled request becomes visible to the rest of the
    /// scheduler (§3.4): the prefix-cache entry (`slot_cache`/`slot_ckpt_seq`) is written here, not
    /// per window, so the matcher can never see a half-prefilled length; and the lane itself is
    /// installed here, so `num_active()`/`b`, the speculation gates and the cancel sweep all treat
    /// a mid-prefill request as if it did not exist.
    fn pf_finish(&mut self, mut c: PfCursor) {
        let phys = c.phys;
        self.state.vision_embeds = None;
        self.state.vision_spans.clear();

        if !c.pf_hash_str.is_empty() {
            crate::reprintln!("[pfhash] plen={} reuse={} phys={} a0={}{}",
                      c.plen, c.reuse, phys, c.first_tok, c.pf_hash_str);
        }

        if self.prefix_cache && c.reuse < c.plen
            && (c.ckpt_at.is_none() || (c.grid_reuse && c.plen > RING_CKPT_STRIDE))
        {
            // No boundary snapshot fired inside the suffix (a raw/non-chat request, or — grid
            // reuse on a >512 prompt — a boundary that is not a window end). Snapshot where we
            // ended; it is the prompt-end boundary for THIS prompt, enabling instant verbatim replay.
            self.gpu.copy_gdn_slot(&self.state, phys, self.prompt_ckpt_slot + phys);
            self.slot_ckpt_seq[phys] = c.prompt.clone();
            self.slot_ckpt_images[phys] = c.req_imgs.clone();
            self.slot_ckpt_first_tok[phys] = Some(c.first_tok);
            self.slot_ckpt_mtp_h[phys] = if c.will_use_mtp && c.mtp_primed_ok {
                self.gpu.sync_stream();
                self.gpu.dev().dtoh_sync_copy(&self.mtp_h_prev[phys]).ok()
            } else {
                None
            };
        }
        self.slot_mtp_primed_len[phys] = if c.will_use_mtp && c.mtp_primed_ok { c.plen } else { 0 };

        // The slot's state now reflects the whole prompt. Decode extends this as tokens commit.
        self.slot_cache[phys] = c.prompt.clone();
        self.slot_cache_images[phys] = c.req_imgs.clone();
        // S5F: the DFlash2 prime is done — the prefill capture must not run for later lanes or
        // requests (it is a per-admit arm, disarmed here regardless of success).
        if c.will_use_df2 {
            self.gpu.set_df2_prime_off();
            if c.df2_primed_ok {
                if let Some(df2) = self.df2.as_mut() {
                    if df2.ring_slot() != Some(phys) || df2.nprev() != c.plen {
                        df2.activate_slot_ring_ex(phys, c.plen, false);
                    }
                    df2.note_ring(phys);
                    if self.prefix_cache && self.df2_carry_enabled && c.reuse < c.plen {
                        df2.snapshot_prompt_ring(phys);
                    }
                }
            }
        }

        let slot = self.num_active();
        if !c.first_sent {
            // No window ran (reuse == plen full-hit edge) — the loop never produced a token.
            if c.schema.is_some() {
                // W2: same rule as the w1 == plen site — the token stays internal (feed), the
                // client's first token comes from the masked decode path.
                c.first_sent = true;
            } else {
                let _ = c.tx.send(TokEvent::Tok(c.first_tok));
            }
            crate::reprintln!("[req] ttft={:.1}ms plen={}",
                      c.received_at.elapsed().as_secs_f64() * 1000.0, c.plen);
        }
        if c.trace_pf {
            let other = c.admit_t0.elapsed().as_secs_f64() - c.t_memsets - c.t_prefill - c.t_prime;
            crate::reprintln!("[pf-admit] plen={} memsets={:.2}ms prefill={:.2}ms prime={:.2}ms other={:.2}ms",
                      c.plen, c.t_memsets * 1000.0, c.t_prefill * 1000.0, c.t_prime * 1000.0,
                      other * 1000.0);
        }

        // PLAN/25 Phase 0: serving-side job marker. Only opens when no job is open (the bench
        // harness emits its own markers; a job left open by a mid-admit reject self-heals at the
        // next lane finish). Records interleave if lanes overlap — max-batch 1 is the clean case.
        if let Some(d) = self.step_dump.as_mut() {
            if !d.job_open() {
                self.cov_req_n += 1;
                let tag = format!("req{:04}", self.cov_req_n);
                d.job_start(&tag, &c.prompt, self.gpu.dev());
                d.job_prime(c.plen, self.df2_prime.as_ref(), self.gpu.dev());
            }
        }
        // LOOPFIX: a penalized lane starts its slot's whole-output penalty state from scratch —
        // zero output counts, and the prompt's tokens marked when its repetition penalty is on
        // (vLLM applies repetition to prompt + output). Unpenalized lanes never touch the state.
        let pen_on = c.rep_penalty > 1.0 || c.presence_penalty > 0.0 || c.frequency_penalty > 0.0;
        if pen_on {
            let prompt: &[u32] = if c.rep_penalty > 1.0 { &c.prompt } else { &[] };
            self.gpu.pen_slot_init(&mut self.bufs, phys, prompt);
        }
        self.lanes[slot] = Some(Lane {
            phys, pos: c.plen, last_tok: c.first_tok, max_new: c.max_new,
            // W2: a schema lane emitted nothing yet (its prefill token is internal) — count from 0.
            generated: if c.schema.is_some() { 0 } else { 1 },
            greedy: c.greedy, domain: c.domain, temperature: c.temperature,
            top_p: c.top_p, top_k: c.top_k, min_p: c.min_p,
            rep_penalty: c.rep_penalty, presence_penalty: c.presence_penalty,
            frequency_penalty: c.frequency_penalty, min_new: c.min_new, ignore_eos: c.ignore_eos,
            history: vec![c.first_tok], tx: c.tx,
            // The prefill token is the first output token; a penalized lane counts it at its first sync.
            pen_total: 1, pen_synced: if pen_on { 0 } else { 1 },
            schema_state: c.schema.as_ref().map(|sm| sm.start_state()).unwrap_or(0),
            schema: c.schema.clone(),
            mtp_pos: c.plen.saturating_sub(1),
            mtp_primed: c.will_use_mtp && c.mtp_primed_ok,
            mtp_stale: false,
            df2_primed: (c.will_use_df2 && c.df2_primed_ok) || (c.will_use_dspark && c.dspark_primed_ok),
            df2_stale: false,
            df2_carry_tail: Vec::new(),
            df2_burst_b16: false,
            seed: c.seed,
            tp_cancelled: false,
            copy: None,
            in_reason: think_state_after(think_state_after(false, &c.prompt), &[c.first_tok]),
            acct: [[(0, 0, 0); 3]; 2],
            acct_depth: [[0; MAX_AUTO_DEPTH + 1]; 2],
        });
        if mtp_dispatch_trace() {
            crate::reprintln!("[b31-trace] lane install: slot={} pos={} mtp_primed={} df2_primed={} greedy={} schema={}",
                      slot, c.plen, c.will_use_mtp,
                      (c.will_use_df2 && c.df2_primed_ok) || (c.will_use_dspark && c.dspark_primed_ok),
                      c.greedy, c.schema.is_some());
        }
        // Device-resident loop: the lane composition changed — the next batched step must
        // re-upload the full buffer set (tokens/pos/slot_ids/ring/keys).
        self.resident_dirty = true;
        // S-B16: (re)arm the audit cursor for this request from the lane's INSTALL state —
        // gt_last/gt_pos must be the prefill token and its position, captured BEFORE any MTP step
        // advances the lane. The shadow's zero+prime decode is deferred to the first audited step
        // (the cursor is only consumed by lanes that actually take the MTP path).
        if self.audit_on {
            // The shadow must start from a REAL prefill of this request's prompt. Zeroed KV rows
            // are NOT softmax-neutral (exp(0)=1 per unwritten key): the v2 auditor's zero-only
            // shadow predicted token 0 at every request's first token (false divergence, caught
            // in the first v2 run). This mirrors bench_mtp_steps' slot-1 ground-truth prefill.
            self.gpu.zero_slot_state(&mut self.state, self.audit_slot, self.kv_stride);
            self.gpu.zero_slot_kv(&mut self.state, self.audit_slot, self.kv_stride);
            let (a0s, hs) = self.gpu.prefill_batch(&mut self.pool, &c.prompt, &mut self.state,
                                                   self.audit_slot, self.kv_stride, 0);
            let mw = self.gpu.mtp_hidden_width();
            self.pool.release_bf16(hs, mw * c.plen);
            if a0s != c.first_tok {
                crate::reprintln!("[lossless-audit] WARN req={} shadow prefill a0={} != lane a0={}",
                          self.audit_req_n, a0s, c.first_tok);
            }
            // The cursor's FIRST prediction must be real: with pred left at 0 the request's first
            // emission compares against token 0 (run4's false "seq=0" divergence at emitted#0).
            let pred0 = self.audit_shadow_decode(c.first_tok, c.plen, self.kv_stride);
            self.audit_cur[slot] = Some(MtpAuditCursor {
                gt_last: c.first_tok, gt_pos: c.plen, pred: pred0, idx: 0,
                tag: self.audit_req_n, diverged: false, primed: true,
            });
            self.audit_req_n += 1;
        }
    }

    /// Phase P4: True iff packed multi-prompt short-prompt prefill is enabled (default ON;
    /// escape hatch `GB10_PACKED_SHORT_PREFILL=0`).
    fn packed_short_prefill_enabled() -> bool {
        true
    }

    /// True iff `req` currently has a usable prefix-cache hit in `free_slots` or `prefix_pool`
    /// (pure read-only probe so prefix-hit turns stay on `admit()`'s 0-prefill cache path).
    fn has_prefix_cache_hit_readonly(&self, req: &BatchRequest) -> bool {
        if !self.prefix_cache || req.prompt_logprobs {
            return false;
        }
        for &sl in &self.free_slots {
            let live = common_prefix_len(&self.slot_cache[sl], &req.prompt);
            let ckpt = common_prefix_len(&self.slot_ckpt_seq[sl], &req.prompt);
            if live > 0 && live == self.slot_cache[sl].len() && live < req.prompt.len() {
                return true;
            }
            if ckpt > 0 && ckpt == self.slot_ckpt_seq[sl].len()
                && (ckpt < req.prompt.len()
                    || (ckpt == req.prompt.len() && self.slot_ckpt_first_tok[sl].is_some()))
            {
                return true;
            }
            if live > 0 && self.slot_ring_len[sl].iter().any(|&rlen| rlen > 0 && rlen <= live && rlen < req.prompt.len()) {
                return true;
            }
        }
        if self.prefix_pool.on() {
            let plen_req = req.prompt.len();
            for i in 0..self.prefix_pool.len() {
                if let Some(e) = self.prefix_pool.get(i) {
                    let lcp = common_prefix_len(&e.toks, &req.prompt);
                    if lcp > 0 && lcp == e.toks.len()
                        && (lcp < plen_req || (lcp == plen_req && e.buf.first_tok.is_some()))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Phase P4: Count how many leading queued requests in `pending` can be admitted together in
    /// ONE packed multi-prompt short-prompt prefill pass (`k ∈ 2..=8`, each `plen <= 511`,
    /// total tokens `<= packed_short_max_tokens()`, cold misses only). Pure function of scheduler
    /// state — 100% SPMD-deterministic across `TP=1..8`.
    pub(super) fn count_packable_short_prefix(&self, pending: &[BatchRequest], avail_slots: usize) -> usize {
        if !Self::packed_short_prefill_enabled()
            || !self.gpu.supports_packed_short_prefill()
            || self.pf.is_some()
            || avail_slots < 2
            || pending.len() < 2
            || self.audit_on
            || self.cov_trace
            || self.step_dump.is_some()
            || self.dflash.is_some()
            || self.dspark.is_some()
        {
            return 0;
        }
        let src = self.mtp.spec_source();
        if is_df2_src(src) && self.df2.is_some() && !self.df2.as_ref().unwrap().slot_ring_bank_enabled() {
            return 0;
        }
        let max_toks = self.gpu.packed_short_max_tokens();
        let mtp_headroom = decode_headroom(self.mtp.active());
        let cap = avail_slots.min(pending.len()).min(8).min(self.free_slots.len());
        let mut tot = 0usize;
        let mut k = 0usize;
        for req in pending.iter().take(cap) {
            let plen = req.prompt.len();
            if plen == 0 || plen > 511 || plen + mtp_headroom >= self.kv_stride {
                break;
            }
            if req.prompt_logprobs
                || req.image_embeds.is_some()
                || !req.image_spans.is_empty()
                || req.max_new == 0
                || self.has_prefix_cache_hit_readonly(req)
            {
                break;
            }
            if tot + plen > max_toks {
                break;
            }
            tot += plen;
            k += 1;
        }
        if k >= 2 { k } else { 0 }
    }

    /// Phase P4: Admit `k ∈ 2..=8` cold short prompts (`plen <= 511`, total `N <= 2048`) in ONE
    /// packed 40-layer forward + ONE `k`-row LM head, then prime each lane's DWarp-v2/MTP state
    /// and install all `k` lanes simultaneously so packed decode/DWarp starts on step 0!
    pub(super) fn admit_packed_short_batch(&mut self, reqs: Vec<BatchRequest>) {
        let k = reqs.len();
        if k == 0 { return; }
        if k == 1 {
            self.admit(reqs.into_iter().next().unwrap());
            return;
        }
        debug_assert!(self.pf.is_none(), "admit_packed_short_batch requires no active pf cursor");
        let t_batch0 = std::time::Instant::now();
        let cfg = self.gpu.cfg().clone();
        let rw = self.gpu.mtp_hidden_width();
        let src = self.mtp.spec_source();
        let will_use_mtp = self.mtp.active();
        let df2_bank_on = self.df2.as_ref().is_some_and(|d| d.slot_ring_bank_enabled());

        // 1. Normalize requests, allocate `k` distinct physical slots, archive victims, zero state.
        let mut norm_reqs: Vec<BatchRequest> = Vec::with_capacity(k);
        let mut phys_slots: Vec<usize> = Vec::with_capacity(k);
        let mut req_will_df2: Vec<bool> = Vec::with_capacity(k);
        let mut req_prime_mtp: Vec<bool> = Vec::with_capacity(k);
        let mut req_max_new: Vec<usize> = Vec::with_capacity(k);
        let mut req_seeds: Vec<u64> = Vec::with_capacity(k);
        let mtp_headroom = decode_headroom(will_use_mtp);

        for req in reqs {
            crate::think_budget::note_unsupported(req.thinking_budget, "NVFP4");
            let Some(req) = Self::refuse_logprobs(req) else { continue };
            let phys = pick_miss_slot(&mut self.free_slots, &self.slot_cache, self.prefix_cache)
                .expect("admit_packed_short_batch: no free physical slot");
            if self.prefix_cache && !self.slot_cache[phys].is_empty() {
                self.archive_slot_to_pool(phys, None);
            }
            // Cold reuse overwrites the slot: break page aliasing and remap
            // private pages before zeroing/prefilling. A failed write barrier
            // ends the request rather than writing into shared pages.
            if let Err(e) = self.gpu.kv_pool_privatize_past(&mut self.state, phys, 0) {
                crate::reprintln!("[kv-vmm] privatize packed slot {phys} failed ({e:#}) — finish=length");
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.kv_pool_invalidate_slot(phys);
                self.free_slots.push(phys);
                let _ = req.tx.send(TokEvent::Finish { reason: "length".to_string() });
                continue;
            }
            if !self.kv_pool_room(phys, req.prompt.len(), None) {
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.kv_pool_invalidate_slot(phys);
                self.free_slots.push(phys);
                let _ = req.tx.send(TokEvent::Finish { reason: "length".to_string() });
                continue;
            }
            self.slot_cache[phys].clear();
            self.slot_ckpt_seq[phys].clear();
            self.slot_cache_images[phys].clear();
            self.slot_ckpt_images[phys].clear();
            self.slot_ckpt_first_tok[phys] = None;
            self.slot_ckpt_mtp_h[phys] = None;
            self.slot_ring_len[phys].fill(0);
            self.ring_cursor[phys] = 0;
            self.slot_dspark_len[phys] = 0;
            self.slot_mtp_primed_len[phys] = 0;
            self.gpu.zero_slot_state(&mut self.state, phys, self.kv_stride);

            let plen = req.prompt.len();
            let greedy = req.temperature < 1e-6;
            if self.gpu_sample && !greedy && req.top_k != 1 && crate::sampler::gpu_top_k_capped(req.top_k) {
                crate::metrics::top_k_capped();
            }
            let will_df2 = will_use_mtp && is_df2_src(src)
                && self.df2.is_some() && self.df2_prime.is_some()
                && df2_bank_on
                && (req.schema.is_none() || crate::batch::gaad::gaad_enabled());
            let skip_mtp_prime = will_df2
                && !self.cov_trace
                && req.schema.is_none();
            let prime_mtp = will_use_mtp && !skip_mtp_prime;
            if prime_mtp {
                self.ensure_mtp_kv_allocated();
                let pos_bytes = plen * cfg.head_dim * 2;
                let head_stride = self.kv_stride * cfg.head_dim * 2;
                let kc_ptr = *self.mtp_kc[phys].device_ptr();
                let vc_ptr = *self.mtp_vc[phys].device_ptr();
                let nkv = self.gpu.mtp_kv_heads();
                for hh in 0..nkv {
                    self.gpu.memset_compute_stream(kc_ptr + (hh * head_stride) as u64, pos_bytes);
                    self.gpu.memset_compute_stream(vc_ptr + (hh * head_stride) as u64, pos_bytes);
                }
            }
            let clamped_max_new = req.max_new.min(self.kv_stride.saturating_sub(plen + mtp_headroom)).max(1);
            let seed = req.seed.unwrap_or_else(|| {
                use std::hash::{Hash, Hasher};
                let mut sh = std::collections::hash_map::DefaultHasher::new();
                req.prompt.hash(&mut sh);
                sh.finish()
            });
            phys_slots.push(phys);
            req_will_df2.push(will_df2);
            req_prime_mtp.push(prime_mtp);
            req_max_new.push(clamped_max_new);
            req_seeds.push(seed);
            norm_reqs.push(req);
        }

        let k_real = norm_reqs.len();
        if k_real == 0 { return; }
        let total_n: usize = norm_reqs.iter().map(|r| r.prompt.len()).sum();
        let any_df2 = req_will_df2.iter().any(|&b| b);
        if any_df2 {
            if let Some(ps) = self.df2_prime.as_ref() {
                self.gpu.set_df2_prime_sink(ps.clone());
            }
        }

        // 2. Execute ONE packed 40-layer forward + ONE k-row LM head across all k prompts!
        let (first_toks, hw) = {
            let slices: Vec<&[u32]> = norm_reqs.iter().map(|r| r.prompt.as_slice()).collect();
            self.gpu.prefill_batch_packed_short(&mut self.pool, &slices, &phys_slots, &mut self.state, self.kv_stride)
        };
        if any_df2 {
            self.gpu.set_df2_prime_off();
        }
        let batch_ms = t_batch0.elapsed().as_secs_f64() * 1000.0;

        // 3. Stream all k first tokens immediately (minimizes TTFT across the entire burst!).
        for (j, req) in norm_reqs.iter().enumerate() {
            if req.schema.is_none() {
                let _ = req.tx.send(TokEvent::Tok(first_toks[j]));
            }
            crate::reprintln!(
                "[req] ttft={:.1}ms plen={} (packed {}/{}, batch={:.1}ms, N={})",
                req.received_at.elapsed().as_secs_f64() * 1000.0,
                req.prompt.len(),
                j + 1,
                k_real,
                batch_ms,
                total_n,
            );
        }

        // 4. Prime DWarp-v2 / MTP per segment, snapshot prompt checkpoints, init penalties, install lanes.
        let mut seg_start = 0usize;
        for (j, req) in norm_reqs.into_iter().enumerate() {
            let phys = phys_slots[j];
            let plen = req.prompt.len();
            let first_tok = first_toks[j];
            let will_df2 = req_will_df2[j];
            let prime_mtp = req_prime_mtp[j];
            let max_new = req_max_new[j];
            let seed = req_seeds[j];
            let greedy = req.temperature < 1e-6;

            let mut df2_primed_ok = false;
            if will_df2 {
                if let (Some(df2), Some(ps)) = (self.df2.as_mut(), self.df2_prime.as_ref()) {
                    df2.prepare_cold_slot(phys);
                    match df2.prime_window_at(&ps.taps, seg_start, plen, 0) {
                        Ok(()) => {
                            df2.note_ring(phys);
                            if self.prefix_cache && self.df2_carry_enabled {
                                df2.snapshot_prompt_ring(phys);
                            }
                            df2_primed_ok = true;
                        }
                        Err(e) => {
                            crate::reprintln!("[df2] packed prompt prime FAILED for slot {phys} ({e:#})");
                            df2.invalidate_slot_ring(phys);
                        }
                    }
                }
            }
            if prime_mtp {
                if plen > 1 {
                    let mtp_kc_ptr = *self.mtp_kc[phys].device_ptr();
                    let mtp_vc_ptr = *self.mtp_vc[phys].device_ptr();
                    self.gpu.mtp_prime_prompt_at(
                        &mut self.pool, &hw, seg_start, &req.prompt[1..plen],
                        mtp_kc_ptr, mtp_vc_ptr, self.kv_stride, 0,
                    );
                }
                self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &hw, seg_start + plen - 1);
            }

            if self.prefix_cache {
                self.gpu.copy_gdn_slot(&self.state, phys, self.prompt_ckpt_slot + phys);
                self.slot_ckpt_seq[phys] = req.prompt.clone();
                self.slot_ckpt_images[phys].clear();
                self.slot_ckpt_first_tok[phys] = Some(first_tok);
                self.slot_ckpt_mtp_h[phys] = if prime_mtp {
                    self.gpu.sync_stream();
                    self.gpu.dev().dtoh_sync_copy(&self.mtp_h_prev[phys]).ok()
                } else {
                    None
                };
            }
            self.slot_mtp_primed_len[phys] = if prime_mtp { plen } else { 0 };
            self.slot_cache[phys] = req.prompt.clone();
            self.slot_cache_images[phys].clear();

            let pen_on = req.rep_penalty > 1.0 || req.presence_penalty > 0.0 || req.frequency_penalty > 0.0;
            if pen_on {
                let pr_slice: &[u32] = if req.rep_penalty > 1.0 { &req.prompt } else { &[] };
                self.gpu.pen_slot_init(&mut self.bufs, phys, pr_slice);
            }
            let slot = self.num_active();
            let in_reason = think_state_after(think_state_after(false, &req.prompt), &[first_tok]);
            self.lanes[slot] = Some(Lane {
                phys,
                pos: plen,
                last_tok: first_tok,
                max_new,
                generated: if req.schema.is_some() { 0 } else { 1 },
                greedy,
                domain: req.domain,
                temperature: req.temperature,
                top_p: req.top_p,
                top_k: req.top_k,
                min_p: req.min_p,
                rep_penalty: req.rep_penalty,
                presence_penalty: req.presence_penalty,
                frequency_penalty: req.frequency_penalty,
                min_new: req.min_new,
                ignore_eos: req.ignore_eos,
                history: vec![first_tok],
                tx: req.tx,
                pen_total: 1,
                pen_synced: if pen_on { 0 } else { 1 },
                schema_state: req.schema.as_ref().map(|sm| sm.start_state()).unwrap_or(0),
                schema: req.schema,
                mtp_pos: plen.saturating_sub(1),
                mtp_primed: prime_mtp,
                mtp_stale: false,
                df2_primed: will_df2 && df2_primed_ok,
                df2_stale: false,
                df2_carry_tail: Vec::new(),
                df2_burst_b16: false,
                seed,
                tp_cancelled: false,
                copy: None,
                in_reason,
                acct: [[(0, 0, 0); 3]; 2],
                acct_depth: [[0; MAX_AUTO_DEPTH + 1]; 2],
            });
            seg_start += plen;
        }
        self.pool.release_bf16(hw, rw * total_n);
        self.resident_dirty = true;
        crate::metrics::sched_touch();
    }
}
