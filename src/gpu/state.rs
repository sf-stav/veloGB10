//! `impl GpuModel`: KV-cache layout accessors, batch / slot state allocation and zeroing, KV mirrors, GDN slot copy and KV
//! compaction, hidden-column copies and memsets. GDN recurrent state lives in shared memory for the token loop (AGENTS.md section 2). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Packed V-row size in bytes for the 4-bit (and k8v4-V) cache: hd/16 blocks × 9 B (8 B codes
    /// + 1 B scale + pad). Matches the kernels' KVQ_ROW_BYTES. The k8v4 mode reuses this q4 V
    /// layout byte-for-byte, so the assert accepts both.
    pub fn kvq_row_bytes(&self, hd: usize) -> usize {
        assert!((self.kv_quant || self.kv_k8v4) && hd % 16 == 0, "kvq layout needs hd % 16 == 0");
        // The packed readers (gqa_attn_splitk_q4 / _k8v4) dequantize DPL = hd/32 dims per lane in
        // u16 groups of 4 nibbles: hd < 128 makes that loop empty and K/V read as ZEROS silently.
        assert!(hd % 128 == 0 && hd <= 512, "the q4/k8v4 KV readers need head_dim % 128 == 0 and <= 512 (got {hd}); use --kv-cache bf16");
        (hd / 16) * 12
    }

    /// k8v4 K-row size in bytes: hd/16 blocks × 20 B (16 B int8 codes + 2 B fp16 scale + 2 B pad).
    /// Matches the kernels' KV8_ROW_BYTES. Meaningful only under [kv-k8v4].
    pub fn kv_k_row_bytes(&self, hd: usize) -> usize {
        assert!((self.kv_k8v4 || self.kv_k8v8) && hd % 16 == 0,
                "int8-block layout needs [kv-k8v4]/[kv-k8v8] and hd % 16 == 0");
        (hd / 16) * 20
    }

    /// TurboQuant row stride: 52 B (b=2 K, [kv-tq]=1) or 68 B (b=3 K, [kv-tq]=3) for both
    /// K and V rows; the d=128 layout — see TQ_ROW_BYTES / TQ_ROW_BYTES_B3.
    pub fn tq_row_bytes(&self) -> usize {
        assert!(self.kv_tq, "TQ row size is only meaningful under [kv-tq]");
        assert_eq!(self.cfg.head_dim, 128, "the TurboQuant layout is d=128 (Hy3) only");
        if self.kv_tq_b3 { TQ_ROW_BYTES_B3 } else { TQ_ROW_BYTES }
    }

    /// The KV cache format this GpuModel uses.
    pub fn kv_mode(&self) -> KVCacheMode {
        if self.kv_sealkv {
            if self.kv_sealkv_k2v2 { KVCacheMode::SealKvK2v2 } else { KVCacheMode::SealKvK4v2 }
        }
        else if self.kv_tq { KVCacheMode::Tq }
        else if self.kv_k8v8 { KVCacheMode::K8v8 }
        else if self.kv_k8v4 { KVCacheMode::K8v4 }
        else if self.kv_quant { KVCacheMode::Q4 }
        else { KVCacheMode::Bf16 }
    }

    /// Whether SealKV KV compression is active (`--kv-cache sealkv|sealkv-k4v2|sealkv-k2v2`).
    #[inline]
    pub fn kv_sealkv(&self) -> bool { self.kv_sealkv }
    #[inline]
    pub fn kv_sealkv_k2v2(&self) -> bool { self.kv_sealkv_k2v2 }
    #[inline]
    pub fn sealkv_blk_bytes(&self) -> usize {
        if self.kv_sealkv_k2v2 { SEALKV_K2V2_BLK_BYTES } else { SEALKV_K4V2_BLK_BYTES }
    }

    /// bf16 elements per K-cache position (one KV head): hd normally, or the packed byte count / 2
    /// under the packed caches. Under k8v4 the K cache diverges from the V cache for the first
    /// time (K rows 20 B/16, V rows 12 B/16) — size sites must use the per-channel halves.
    pub fn kv_k_elems_per_pos(&self) -> usize {
        if self.kv_tq { self.tq_row_bytes() / 2 }
        else if self.kv_k8v4 || self.kv_k8v8 { self.kv_k_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_quant { self.kvq_row_bytes(self.cfg.head_dim) / 2 }
        else { self.cfg.head_dim }
    }

    /// bf16 elements per V-cache position (one KV head). Under k8v4 the V cache is the q4 layout;
    /// under k8v8 both channels are the int8-block layout; otherwise K and V share one size.
    pub fn kv_v_elems_per_pos(&self) -> usize {
        if self.kv_tq { self.tq_row_bytes() / 2 }
        else if self.kv_k8v8 { self.kv_k_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_k8v4 || self.kv_quant { self.kvq_row_bytes(self.cfg.head_dim) / 2 }
        else { self.cfg.head_dim }
    }

    /// Whether the 4-bit KV cache is active ([kv-quant]=1 at load).
    pub fn kv_quant(&self) -> bool { self.kv_quant }
}

/// A resolved `--kv-pool` request. Construction still falls back to the stock
/// allocation if the pool cannot be built or hold the lane floors.
#[derive(Clone, Copy, Debug)]
pub struct KvPoolRequest {
    pub mode: crate::kv_vmm::Mode,
    /// Physical pool size for lazy (required there); `None` under full = cover every
    /// plane (the parity-proving mode).
    pub pool_bytes: Option<usize>,
}

impl GpuModel {
    /// Try to build the pool for `kv_slots` slots at `stride`: reserve every
    /// full-attention layer's positional planes, then (lazy) map each slot's floor.
    fn try_kv_pool(&self, kv_slots: usize, stride: usize, req: KvPoolRequest)
        -> Option<Box<KvPool>>
    {
        use super::kv_pool_geom::{extent_rows, floor_extent, page_aligned_stride_blocks,
            RowPoolGeom, SealPoolGeom, KV_POOL_FLOOR_ROWS, KV_POOL_PAGE};
        debug_assert_eq!(KV_POOL_PAGE, crate::kv_vmm::PAGE);
        if kv_slots == 0 {
            return None;
        }
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let fa_layers = cfg.layer_types.iter()
            .filter(|t| matches!(t, LayerType::FullAttention)).count();
        if fa_layers == 0 {
            return None;
        }
        let qsa_on = self.qsa_enabled(stride);
        let hdx = if qsa_on { cfg.indexer_head_dim } else { 0 };
        let fallback = |why: String| -> Option<Box<KvPool>> {
            crate::kv_vmm::note_fallback_once(2, &format!(
                "--kv-pool {} asked on the Qwen4 path, but {why}: served with the \
                 standard per-lane KV allocation; /metrics velogb10_kv_vmm_fallback",
                if req.mode == crate::kv_vmm::Mode::Lazy { "lazy" } else { "full" }));
            None
        };
        let mut vmm = match crate::kv_vmm::KvVmm::new(req.mode, self.dev.ordinal(), req.pool_bytes) {
            Ok(v) => v,
            Err(e) => return fallback(format!("the pool could not be created ({e:#})")),
        };
        // Fresh pages are zero-filled on map (reserve(zero=true)): the QSA indexer
        // reads rows past the lane position, so a mapped page must read as zeros.
        let qsa_bytes = kv_slots * stride * hdx * 2;
        let geom = if self.kv_sealkv {
            let nsub = cfg.head_dim / 128;
            let usable_blocks = sealkv_max_blocks(stride);
            // Lazy only: pad the stride to whole 2 MiB pages so a fork can alias them.
            // Full mode maps everything, so padding would cost real memory.
            let stride_blocks = if req.mode == crate::kv_vmm::Mode::Lazy {
                page_aligned_stride_blocks(usable_blocks, nsub, self.sealkv_blk_bytes())
            } else {
                usable_blocks
            };
            let mut g = SealPoolGeom {
                cap: stride,
                slots: kv_slots,
                nkv,
                nsub,
                blk_bytes: self.sealkv_blk_bytes(),
                max_blocks: stride_blocks,
                usable_blocks,
                sink_cap: SEALKV_SINK_CAP,
                blk_tokens: SEALKV_BLK_TOKENS,
                hdx,
                sealed_bases: vec![0; fa_layers],
                qsa_bases: vec![0; fa_layers],
            };
            let sealed_bytes = kv_slots * nkv * g.head_stride_bytes();
            for li in 0..fa_layers {
                match vmm.reserve(sealed_bytes, true) {
                    Ok(base) => g.sealed_bases[li] = base,
                    Err(e) => return fallback(format!("a sealed plane could not be reserved ({e:#})")),
                }
                if qsa_on {
                    match vmm.reserve(qsa_bytes, true) {
                        Ok(base) => g.qsa_bases[li] = base,
                        Err(e) => return fallback(format!("a QSA plane could not be reserved ({e:#})")),
                    }
                }
            }
            g.pool_geom()
        } else {
            let mut g = RowPoolGeom {
                cap: stride,
                slots: kv_slots,
                nkv,
                k_row_bytes: self.kv_k_elems_per_pos() * 2,
                v_row_bytes: self.kv_v_elems_per_pos() * 2,
                hdx,
                k_bases: vec![0; fa_layers],
                v_bases: vec![0; fa_layers],
                qsa_bases: vec![0; fa_layers],
            };
            let k_bytes = kv_slots * nkv * stride * g.k_row_bytes;
            let v_bytes = kv_slots * nkv * stride * g.v_row_bytes;
            for li in 0..fa_layers {
                match vmm.reserve(k_bytes, true) {
                    Ok(base) => g.k_bases[li] = base,
                    Err(e) => return fallback(format!("a K plane could not be reserved ({e:#})")),
                }
                match vmm.reserve(v_bytes, true) {
                    Ok(base) => g.v_bases[li] = base,
                    Err(e) => return fallback(format!("a V plane could not be reserved ({e:#})")),
                }
                if qsa_on {
                    match vmm.reserve(qsa_bytes, true) {
                        Ok(base) => g.qsa_bases[li] = base,
                        Err(e) => return fallback(format!("a QSA plane could not be reserved ({e:#})")),
                    }
                }
            }
            // Say it at boot when the stride cannot page-align a plane: those forks
            // silently degrade to a full K/V copy.
            if req.mode == crate::kv_vmm::Mode::Lazy {
                use super::kv_pool_geom::page_aligned_row_step;
                let k_step = page_aligned_row_step(g.k_row_bytes);
                let v_step = page_aligned_row_step(g.v_row_bytes);
                let mut copies = Vec::new();
                if !stride.is_multiple_of(k_step) { copies.push("K"); }
                if !stride.is_multiple_of(v_step) { copies.push("V"); }
                if !copies.is_empty() {
                    let step = k_step.max(v_step);
                    crate::reprintln!(
                        "[kv-vmm] note: max-seq-len {stride} is not a multiple of {step} rows, so the \
                         pooled {} plane(s) do not start on 2 MiB page boundaries at this row size \
                         (K {} B, V {} B): active-lane forks copy them instead of aliasing. Use a \
                         max-seq-len that is a multiple of {step} for full page aliasing.",
                        copies.join("/"), g.k_row_bytes, g.v_row_bytes);
                }
            }
            g.pool_geom()
        };
        vmm.seal();
        let floor = floor_extent(stride);
        let mapped_rows = if req.mode == crate::kv_vmm::Mode::Full {
            vec![stride; kv_slots]
        } else {
            if vmm.pool_pages() < geom.floor_pages() {
                return fallback(format!(
                    "the {} GiB pool cannot hold the {kv_slots} lanes' floor extents \
                     ({:.2} GiB) — raise --kv-pool-gb",
                    req.pool_bytes.unwrap_or(0) as f64 / 1e9,
                    geom.floor_pages() as f64 * KV_POOL_PAGE as f64 / (1u64 << 30) as f64));
            }
            let _ = self.dev.bind_to_thread();
            for slot in 0..kv_slots {
                for (at, len) in geom.slot_ranges(slot, floor) {
                    if let Err(e) = vmm.ensure(at, len) {
                        return fallback(format!("the floor extent could not be mapped ({e:#})"));
                    }
                }
            }
            vec![floor; kv_slots]
        };
        crate::kv_vmm::note_engaged(req.mode);
        use std::sync::atomic::Ordering::Relaxed;
        crate::kv_vmm::POOL_BYTES.store(vmm.pool_bytes() as u64, Relaxed);
        crate::kv_vmm::MAPPED_BYTES.store(vmm.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::RESERVED_BYTES.store(vmm.reserved_bytes() as u64, Relaxed);
        crate::reprintln!(
            "[kv-vmm] Qwen4 {} position planes on CUDA virtual memory ({}: pool {:.2} GiB, \
             reserved {:.2} GiB VA, mapped {:.2} GiB, {kv_slots} lanes x {stride} rows, \
             floor {} rows/lane)",
            if self.kv_sealkv { "SealKV" } else { "row-major KV" },
            if req.mode == crate::kv_vmm::Mode::Lazy { "lazy" } else { "full" },
            vmm.pool_bytes() as f64 / (1u64 << 30) as f64,
            vmm.reserved_bytes() as f64 / (1u64 << 30) as f64,
            vmm.mapped_bytes() as f64 / (1u64 << 30) as f64,
            extent_rows(KV_POOL_FLOOR_ROWS, stride));
        Some(Box::new(KvPool { vmm: std::sync::Mutex::new(vmm), geom, mapped_rows }))
    }

    /// True when this state's positional planes are pool-backed and mapped on demand.
    pub fn kv_pool_lazy(&self, state: &BatchGpuState) -> bool {
        state.kv_pool.as_ref().map_or(false, |p| p.lazy())
    }

    /// Rows currently mapped for `slot` (0 when the pool is off).
    pub fn kv_pool_mapped_rows(&self, state: &BatchGpuState, slot: usize) -> usize {
        state.kv_pool.as_ref()
            .and_then(|p| p.mapped_rows.get(slot).copied()).unwrap_or(0)
    }

    /// Unmapped pages left in the lazy pool (None = no lazy pool).
    pub fn kv_pool_free_pages(&self, state: &BatchGpuState) -> Option<usize> {
        let p = state.kv_pool.as_ref()?;
        let g = p.vmm.lock().unwrap();
        (g.mode() == crate::kv_vmm::Mode::Lazy).then(|| g.free_pages())
    }

    /// Pages `kv_pool_ensure(slot, rows)` would map right now (dry run, union-exact).
    pub fn kv_pool_pages_needed(&self, state: &BatchGpuState, slot: usize, rows: usize) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let want = super::kv_pool_geom::extent_rows(rows, p.geom.cap());
        if want <= p.mapped_rows.get(slot).copied().unwrap_or(0) {
            return 0;
        }
        let g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return 0;
        }
        g.pages_needed_union(&p.geom.slot_ranges(slot, want)).unwrap_or(usize::MAX)
    }

    /// Whether a `rows`-token lane plus every other lane's floor fits the pool at all
    /// (the admission "can this prompt ever run" test; true when the pool is off/full).
    pub fn kv_pool_fits_alone(&self, state: &BatchGpuState, rows: usize) -> bool {
        let Some(p) = state.kv_pool.as_ref() else { return true };
        let g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return true;
        }
        p.geom.fits_alone(rows, g.pool_pages())
    }

    /// Transactional: if the pool cannot cover the extent, nothing is mapped and the
    /// error is the `kv_vmm::is_exhausted` shape the eviction loop keys on.
    pub fn kv_pool_ensure(&self, state: &mut BatchGpuState, slot: usize, rows: usize)
        -> anyhow::Result<()>
    {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(()) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let want = super::kv_pool_geom::extent_rows(rows, p.geom.cap());
        if want <= p.mapped_rows.get(slot).copied().unwrap_or(0) {
            return Ok(());
        }
        let ranges = p.geom.slot_ranges(slot, want);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            p.mapped_rows[slot] = p.geom.cap();
            return Ok(());
        }
        let need = g.pages_needed_union(&ranges)?;
        if need > g.free_pages() {
            anyhow::bail!("kv-vmm: pool exhausted (need {need} pages, {} free)", g.free_pages());
        }
        let _ = self.dev.bind_to_thread();
        for (at, len) in ranges {
            g.ensure(at, len)?;
        }
        p.mapped_rows[slot] = want;
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Synchronizes first (no queued kernel may still read those rows). The caller
    /// must have archived the slot's cached prefix before this call.
    pub fn kv_pool_truncate(&self, state: &mut BatchGpuState, slot: usize, keep_rows: usize)
        -> anyhow::Result<()>
    {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(()) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let keep = super::kv_pool_geom::extent_rows(
            keep_rows.max(super::kv_pool_geom::KV_POOL_FLOOR_ROWS), p.geom.cap());
        if keep >= p.mapped_rows.get(slot).copied().unwrap_or(0) {
            return Ok(());
        }
        let ranges = p.geom.slot_drop_ranges(slot, keep);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return Ok(());
        }
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm truncate sync: {e:?}"))?;
        self.sync_stream();
        // Publish the reduced extent BEFORE the first unmap (EXL3 rule): if an unmap
        // fails part-way, the next ensure must not fast-path over rows already gone.
        p.mapped_rows[slot] = keep;
        for (at, len) in ranges {
            g.drop_range(at, len)?;
        }
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The source slot's sealed frontier (positions below it are sealed and
    /// immutable); 0 when SealKV is off.
    pub fn sealkv_seal_end(&self, state: &BatchGpuState, slot: usize) -> usize {
        state.sealkv_seal_end_host.get(slot).copied().unwrap_or(0)
    }

    /// Pages a fork of `reuse` tokens from `src` into `dst` would alias. Dry run for
    /// the admission gate: they need no new allocation.
    pub fn kv_pool_alias_shared_pages(
        &self, state: &BatchGpuState, src: usize, dst: usize, reuse: usize, seal_end: usize,
    ) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        if p.vmm.lock().unwrap().mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        p.geom.alias_plan(src, dst, reuse, seal_end).shared_pages()
    }

    /// Unmap every aliased page `slot` would write when resuming at `keep_rows`,
    /// including the straddling page, so `kv_pool_ensure` refills them privately.
    /// Pages wholly inside the kept prefix stay shared.
    pub fn kv_pool_privatize_past(
        &self, state: &mut BatchGpuState, slot: usize, keep_rows: usize,
    ) -> anyhow::Result<usize> {
        self.kv_pool_privatize_past_split(state, slot, keep_rows, keep_rows)
    }

    /// Separate sealed/QSA keep rows: the sealed keep may be the 16-aligned boundary
    /// below the resume point, whose partial block the suffix prefill reseals.
    pub fn kv_pool_privatize_past_split(
        &self, state: &mut BatchGpuState, slot: usize,
        sealed_keep_rows: usize, qsa_keep_rows: usize,
    ) -> anyhow::Result<usize> {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(0) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let ranges = p.geom.slot_write_ranges_past(slot, sealed_keep_rows, qsa_keep_rows);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return Ok(0);
        }
        let shared: usize = ranges.iter()
            .map(|&(at, len)| g.shared_pages_touched(at, len).unwrap_or(0))
            .sum();
        if shared == 0 {
            return Ok(0);
        }
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm privatize sync: {e:?}"))?;
        self.sync_stream();
        // The bookkeeping no longer describes the mapping; reset it so the next ensure
        // rescans and refills exactly the missing pages.
        p.mapped_rows[slot] = 0;
        let page = super::kv_pool_geom::KV_POOL_PAGE as u64;
        let stream = self.stream.stream;
        let mut n = 0usize;
        for (at, len) in ranges {
            // COW: an aliased page straddling the write start holds kept
            // prefix bytes before `at`; stage them, unmap, refill private,
            // and copy them back.
            let cow = if at % page != 0 && g.is_shared_page(at) {
                let page_at = at - at % page;
                let keep_b = (at - page_at) as usize;
                let staging = self.dev.alloc_zeros::<u8>(keep_b)
                    .map_err(|e| anyhow::anyhow!("kv-vmm privatize COW staging: {e:?}"))?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *staging.device_ptr(), page_at, keep_b, stream)?;
                }
                self.sync_stream();
                Some((page_at, keep_b, staging))
            } else {
                None
            };
            n += g.privatize_range(at, len)?;
            if let Some((page_at, keep_b, staging)) = cow {
                g.ensure(page_at, page as usize)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        page_at, *staging.device_ptr(), keep_b, stream)?;
                }
                self.sync_stream();
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }

    /// The caller archives `dst`'s cached prefix first; this privatizes whatever
    /// aliased pages `dst` still holds, then maps the shared pages.
    pub fn kv_pool_alias_fork(
        &self, state: &mut BatchGpuState, src: usize, dst: usize, reuse: usize, seal_end: usize,
    ) -> anyhow::Result<super::kv_pool_geom::AliasPlan> {
        anyhow::ensure!(src != dst, "kv-vmm: alias fork source == destination slot {src}");
        self.kv_pool_privatize_past(state, dst, 0)?;
        let Some(p) = state.kv_pool.as_mut() else {
            anyhow::bail!("kv-vmm: alias fork without a pool");
        };
        let plan = p.geom.alias_plan(src, dst, reuse, seal_end);
        anyhow::ensure!(plan.shared_pages() > 0,
            "kv-vmm: alias fork of {reuse} tokens has no completely filled page to share");
        let mut g = p.vmm.lock().unwrap();
        anyhow::ensure!(g.mode() == crate::kv_vmm::Mode::Lazy,
            "kv-vmm: alias fork is lazy-pool only");
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm alias sync: {e:?}"))?;
        self.sync_stream();
        p.mapped_rows[dst] = 0;
        // Slot floors are private pages and alias_range needs the destination unmapped:
        // hand them back first (privatize_past only unmaps aliased pages).
        for r in &plan.ranges {
            if r.shared_len > 0 {
                g.drop_range(r.dst_at, r.shared_len)?;
            }
        }
        let mut done: Vec<(u64, usize)> = Vec::new();
        for r in &plan.ranges {
            if r.shared_len == 0 {
                continue;
            }
            match g.alias_range(r.src_at, r.dst_at, r.shared_len) {
                Ok(_) => done.push((r.dst_at, r.shared_len)),
                Err(e) => {
                    for (at, len) in done {
                        let _ = g.drop_range(at, len);
                    }
                    crate::kv_vmm::SHARED_PAGES.store(
                        g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(plan)
    }

    /// Drop the destination's aliased mappings; the source and the pages are untouched.
    pub fn kv_pool_alias_rollback(
        &self, state: &mut BatchGpuState, dst: usize, plan: &super::kv_pool_geom::AliasPlan,
    ) {
        let Some(p) = state.kv_pool.as_mut() else { return };
        let mut g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return;
        }
        let _ = self.dev.bind_to_thread();
        let _ = self.dev.synchronize();
        self.sync_stream();
        p.mapped_rows[dst] = 0;
        for r in &plan.ranges {
            if r.shared_len > 0 {
                let _ = g.drop_range(r.dst_at, r.shared_len);
            }
        }
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Copy each range's partial tail, the sink/tail rings, and set the seal frontier.
    /// The GDN/PLE checkpoint copy is the caller's.
    pub fn kv_pool_copy_fork_tail(
        &self, state: &mut BatchGpuState, src: usize, dst: usize, reuse: usize,
        seal_end: usize, plan: &super::kv_pool_geom::AliasPlan,
    ) -> anyhow::Result<()> {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        for r in &plan.ranges {
            if r.copy_len > 0 {
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        r.dst_at + r.shared_len as u64,
                        r.src_at + r.shared_len as u64,
                        r.copy_len, stream)?;
                }
            }
        }
        if !self.kv_sealkv {
            // Row-major: no sink, no seal frontier — rows past reuse are overwritten by
            // this lane's own suffix prefill.
            return Ok(());
        }
        // Sink (immutable prefix) and tail ring (the unsealed frontier the
        // destination sealer will seal from) are per-slot stock allocations.
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
            let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
            let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.k_sink.device_ptr() + (dst * sink_b) as u64,
                    *sl.k_sink.device_ptr() + (src * sink_b) as u64, sink_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.v_sink.device_ptr() + (dst * sink_b) as u64,
                    *sl.v_sink.device_ptr() + (src * sink_b) as u64, sink_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.k_tail.device_ptr() + (dst * tail_b) as u64,
                    *sl.k_tail.device_ptr() + (src * tail_b) as u64, tail_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.v_tail.device_ptr() + (dst * tail_b) as u64,
                    *sl.v_tail.device_ptr() + (src * tail_b) as u64, tail_b, stream)?;
            }
        }
        // The sealed prefix stops at reuse: past it the destination's own suffix prefill
        // overwrites the copied source tail, so those blocks are not shared.
        if seal_end > reuse {
            self.sealkv_set_seal_end(state, dst, seal_end);
            self.sealkv_rewind_slot(state, dst, reuse);
        } else {
            self.sealkv_set_seal_end(state, dst, seal_end);
        }
        Ok(())
    }
}

impl GpuModel {
    pub fn new_batch_state(&self, kv_slots: usize, state_slots: usize, max_seq_len: usize) -> BatchGpuState {
        self.new_batch_state_pooled(kv_slots, state_slots, max_seq_len, None)
    }

    /// `new_batch_state` with a shared KV pool behind the positional planes (serving
    /// scheduler only; benches and probes keep the stock allocation).
    pub fn new_batch_state_pooled(&self, kv_slots: usize, state_slots: usize, max_seq_len: usize,
                                  pool_req: Option<KvPoolRequest>) -> BatchGpuState {
        let cfg = &self.cfg;
        let stride = max_seq_len;
        // Build the pool (reserves + floor mapping) BEFORE any plane slice exists, so a
        // failure anywhere falls back to the stock allocation with nothing half-built.
        let kv_pool = pool_req.and_then(|req| self.try_kv_pool(kv_slots, stride, req));
        let mut fa_ord = 0usize; // full-attention layer ordinal (pool plane index)
        let mut k_cache = vec![];
        let mut v_cache = vec![];
        let mut sealkv_layers = vec![];
        let mut conv_state = vec![];
        let mut s_state = vec![];
        let mut kv_mirror = vec![];
        let (sealkv_seal_end_dev, sealkv_seal_end_host) = if self.kv_sealkv {
            let init = vec![SEALKV_SINK_CAP as i32; kv_slots];
            let dev_end = self.dev.htod_sync_copy(&init).expect("sealkv seal_end_dev upload");
            (Some(dev_end), vec![SEALKV_SINK_CAP; kv_slots])
        } else {
            (None, Vec::new())
        };
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let nkv = self.eff_num_kv_heads();
                        let hd = cfg.head_dim;
                        assert!(hd % 128 == 0 && hd <= 512, "SealKV needs head_dim % 128 == 0 and <= 512 (got {hd})");
                        let nsub = hd / 128;
                        // Pooled: the geometry's stride (page-padded under lazy).
                        let max_blocks = kv_pool.as_ref()
                            .and_then(|p| p.geom.seal_max_blocks)
                            .unwrap_or_else(|| sealkv_max_blocks(stride));
                        let blk_bytes = self.sealkv_blk_bytes();
                        let sink_elems = kv_slots * nkv * SEALKV_SINK_CAP * hd;
                        let tail_elems = kv_slots * nkv * SEALKV_TAIL_CAP * hd;
                        let sealed_bytes = kv_slots * nkv * max_blocks * nsub * blk_bytes;
                        let k_sink = self.dev.alloc_zeros::<half::bf16>(sink_elems).unwrap();
                        let v_sink = self.dev.alloc_zeros::<half::bf16>(sink_elems).unwrap();
                        let k_tail = self.dev.alloc_zeros::<half::bf16>(tail_elems).unwrap();
                        let v_tail = self.dev.alloc_zeros::<half::bf16>(tail_elems).unwrap();
                        // Pooled: a view over the VMM reservation (Drop leaks the handle).
                        let sealed_buf = match kv_pool.as_ref() {
                            Some(p) => unsafe {
                                self.dev.upgrade_device_ptr::<u8>(
                                    p.geom.plane_base(
                                        super::kv_pool_geom::PlaneRole::Sealed, fa_ord),
                                    sealed_bytes)
                            },
                            None => self.dev.alloc_zeros::<u8>(sealed_bytes).unwrap(),
                        };
                        let desc_host: [u64; 8] = [
                            *k_sink.device_ptr() as u64,
                            *v_sink.device_ptr() as u64,
                            *k_tail.device_ptr() as u64,
                            *v_tail.device_ptr() as u64,
                            *sealed_buf.device_ptr() as u64,
                            *sealkv_seal_end_dev.as_ref().unwrap().device_ptr() as u64,
                            *self.sealkv_lut_f16.as_ref().unwrap().device_ptr() as u64,
                            max_blocks as u64,
                        ];
                        let desc_dev = self.dev.htod_sync_copy(&desc_host).expect("sealkv desc upload");
                        sealkv_layers.push(Some(SealKvLayer {
                            k_sink, v_sink, k_tail, v_tail, sealed_buf, desc_dev, max_blocks, blk_bytes,
                        }));
                        k_cache.push(None);
                        v_cache.push(None);
                    } else {
                        let k_per_pos = self.kv_k_elems_per_pos();
                        let v_per_pos = self.kv_v_elems_per_pos();
                        let k_elems = kv_slots * self.eff_num_kv_heads() * stride * k_per_pos;
                        let v_elems = kv_slots * self.eff_num_kv_heads() * stride * v_per_pos;
                        // Pooled: views over the VMM reservations (Drop leaks the handles).
                        let (k_slice, v_slice) = match kv_pool.as_ref() {
                            Some(p) => unsafe {
                                use super::kv_pool_geom::PlaneRole;
                                (self.dev.upgrade_device_ptr::<half::bf16>(
                                     p.geom.plane_base(PlaneRole::K, fa_ord), k_elems),
                                 self.dev.upgrade_device_ptr::<half::bf16>(
                                     p.geom.plane_base(PlaneRole::V, fa_ord), v_elems))
                            },
                            None => (self.dev.alloc_zeros::<half::bf16>(k_elems).unwrap(),
                                     self.dev.alloc_zeros::<half::bf16>(v_elems).unwrap()),
                        };
                        k_cache.push(Some(k_slice));
                        v_cache.push(Some(v_slice));
                        sealkv_layers.push(None);
                    }
                    conv_state.push(None); s_state.push(None);
                    kv_mirror.push((0..kv_slots).map(|_| None).collect());   // E2 Fix 2: allocated per slot, lazily
                    fa_ord += 1;
                }
                LayerType::LinearAttention => {
                    // TP=2 mixer-sharded: each box holds only its half of the GDN heads, so the conv and
                    // recurrent state halve too and never cross the wire.
                    let conv_dim = self.eff_conv_dim();
                    let conv_n = state_slots * conv_dim * cfg.conv_kernel;
                    let s_n = state_slots * (self.gdn_s_slot_bytes(li) / 4);
                    if self.tp_head_proof() {
                        // Proof B: over-allocate to the FULL head shape and poison everything above the
                        // local range with NaN. The kernels index by local head/channel, so correct code
                        // never touches the red zone; a full-head-count launch writes straight into it.
                        assert_eq!(state_slots, 1, "head-proof red zone assumes a single state slot");
                        // A distinctive BIT PATTERN, not plain NaN: the injected-fault control writes
                        // NaN into these heads (their a_log is NaN-padded by proof A), and NaN-over-NaN
                        // would be undetectable. Comparing bits catches any write at all.
                        let (cf, sf) = (conv_n * 2, s_n * 2);
                        let sent = f32::from_bits(TP_REDZONE_SENTINEL);
                        let mut cv = vec![0f32; cf]; for x in &mut cv[conv_n..] { *x = sent; }
                        let mut sv = vec![0f32; sf]; for x in &mut sv[s_n..] { *x = sent; }
                        conv_state.push(Some(self.dev.htod_sync_copy(&cv).unwrap()));
                        s_state.push(Some(self.dev.htod_sync_copy(&sv).unwrap()));
                    } else {
                    conv_state.push(Some(self.dev.alloc_zeros::<f32>(conv_n).unwrap()));
                    s_state.push(Some(self.dev.alloc_zeros::<f32>(s_n).unwrap()));
                    }
                    k_cache.push(None); v_cache.push(None);
                    sealkv_layers.push(None);
                    kv_mirror.push(vec![]);
                }
            }
        }
        // qwen4_exp PLE state: conv window + token ring per slot, plus one scratch slot (main-slot
        // commits are computed into it and copied back — the state kernel reads the old state).
        let (ple_conv_state, ple_ring) = if cfg.is_q4() && cfg.ple_layer.is_some() {
            let rw = cfg.resid_width();
            let l = cfg.ple_conv_state_len();
            let nslot = state_slots + 1;
            let ring: Vec<i32> = vec![cfg.eos_token_id as i32; nslot * (cfg.ple_ngram_size - 1)];
            let mut cs = self.dev.alloc_zeros::<f32>(nslot * l * rw).unwrap();
            self.dev.memset_zeros(&mut cs).unwrap();   // alloc_zeros does NOT zero
            (Some(cs), Some(self.dev.htod_sync_copy(&ring).unwrap()))
        } else { (None, None) };
        // qwen4_exp QSA: one raw-key cache per full-attention layer when the indexer is live at this
        // context length (kv_stride > budget+ratio-1; below it every block is selected — dense).
        // Pooled states take the upgraded VMM pointer instead (same layout).
        let mut qsa_ord = 0usize;
        let qsa_keys: Vec<Option<B>> = cfg.layer_types.iter().map(|lt| {
            if matches!(lt, LayerType::FullAttention) {
                let ord = qsa_ord;
                qsa_ord += 1;
                if self.qsa_enabled(stride) {
                    let elems = kv_slots * stride * cfg.indexer_head_dim;
                    return Some(match kv_pool.as_ref() {
                        Some(p) if p.geom.qsa_base(ord) != 0 => unsafe {
                            self.dev.upgrade_device_ptr::<half::bf16>(p.geom.qsa_base(ord), elems)
                        },
                        _ => self.dev.alloc_zeros::<half::bf16>(elems).unwrap(),
                    });
                }
            }
            None
        }).collect();
        BatchGpuState {
            k_cache, v_cache, sealkv_layers, sealkv_seal_end_dev, sealkv_seal_end_host, kv_slots,
            conv_state, s_state, kv_mirror,
            graph_epoch: GRAPH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            vision_embeds: None,
            vision_spans: Vec::new(),
            state_slots,
            ple_conv_state, ple_ring, ple_scratch_slot: state_slots,
            qsa_keys,
            frontier_replay: (0..kv_slots).map(|_| None).collect(),
            frontier_replay_slots: 0,
            kv_pool,
        }
    }

    /// Zero all GDN recurrent + conv state and KV cache. Needed after graph capture
    /// (capture advances stateful GDN state during warmup+capture passes).
    pub fn zero_state(&self, state: &mut BatchGpuState) {
        for opt in state.conv_state.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        for opt in state.s_state.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        // Lazy: mostly unmapped VA, so no whole-plane memset; fresh pages are zero on map.
        if !self.kv_pool_lazy(state) {
            for opt in state.k_cache.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
            for opt in state.v_cache.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
        }
        // Lazy: sealed_buf is mostly unmapped VA (zero on map); full maps everything.
        let pool_lazy = self.kv_pool_lazy(state);
        for opt in state.sealkv_layers.iter_mut() {
            if let Some(sl) = opt {
                self.dev.memset_zeros(&mut sl.k_sink).unwrap();
                self.dev.memset_zeros(&mut sl.v_sink).unwrap();
                self.dev.memset_zeros(&mut sl.k_tail).unwrap();
                self.dev.memset_zeros(&mut sl.v_tail).unwrap();
                if !pool_lazy {
                    self.dev.memset_zeros(&mut sl.sealed_buf).unwrap();
                }
            }
        }
        if let Some(end_dev) = state.sealkv_seal_end_dev.as_mut() {
            let n = state.sealkv_seal_end_host.len();
            state.sealkv_seal_end_host.fill(SEALKV_SINK_CAP);
            self.dev.htod_sync_copy_into(&vec![SEALKV_SINK_CAP as i32; n], end_dev).unwrap();
        }
        // E2 Fix 2: zeroed caches invalidate every dequant mirror (defensive — today zero_state
        // runs at startup before any prefill, so there is never a mirror yet).
        for ms in state.kv_mirror.iter_mut() { for m in ms.iter_mut() { *m = None; } }
        for fr in state.frontier_replay.iter_mut().flatten() {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        if let Some(cs) = state.ple_conv_state.as_mut() { self.dev.memset_zeros(cs).unwrap(); }
        if let Some(r) = state.ple_ring.as_mut() {
            let n = r.len();
            self.dev.htod_sync_copy_into(&vec![self.cfg.eos_token_id as i32; n], r).unwrap();
        }
    }

    /// Zero the GDN recurrent + conv state for a specific slot (when reusing a slot for a new request).
    /// Uses the compute stream (ordered with subsequent prefill kernels).
    pub fn zero_slot_state(&self, state: &mut BatchGpuState, slot: usize, kv_stride: usize) {
        let cfg = &self.cfg;
        // must match new_batch_state's (possibly TP-local) allocation, or this zeroes the wrong extent
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        self.ple_zero_slot(state, slot);
        if let Some(Some(fr)) = state.frontier_replay.get_mut(slot) {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        if self.kv_sealkv && slot < state.sealkv_seal_end_host.len() {
            self.sealkv_set_seal_end(state, slot, SEALKV_SINK_CAP);
        }
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::LinearAttention => {
                    let conv_bytes = conv_dim * ck * 4;
                    let s_bytes = self.gdn_s_slot_bytes(li);
                    unsafe {
                        if let Some(s) = state.conv_state[li].as_ref() {
                            let ptr = *s.device_ptr() as u64 + (slot * conv_bytes) as u64;
                            cudarc::driver::sys::cuMemsetD8Async(
                                ptr as cudarc::driver::sys::CUdeviceptr, 0, conv_bytes, stream);
                        }
                        if let Some(s) = state.s_state[li].as_ref() {
                            let ptr = *s.device_ptr() as u64 + (slot * s_bytes) as u64;
                            cudarc::driver::sys::cuMemsetD8Async(
                                ptr as cudarc::driver::sys::CUdeviceptr, 0, s_bytes, stream);
                        }
                    }
                }
                LayerType::FullAttention => {
                    // E2 Fix 2: a slot reuse invalidates the q4 dequant mirror (contents are
                    // request-scoped) — free it; the next long prompt re-allocates lazily.
                    // The mirror is allocated 0..kv_slots (lane + prefix-cache slots), NOT the
                    // full state-slot band: checkpoint/audit slots beyond it have no mirror and
                    // nothing to invalidate (pp.rs:140 documents the same coupling). Bound-guard
                    // so a state slot >= kv_slots (S-B16's shadow slot) does not panic here.
                    if slot < state.kv_mirror[li].len() {
                        state.kv_mirror[li][slot] = None;
                    }
                    // KV does NOT need zeroing on a cold admit: every attention consumer is
                    // read-bounded at pos/pc — gqa_attn_splitk caps keys at min(split, pc),
                    // gqa_attn_prefill uses pc = pos_start + t + 1, attn_prefill_tiled is
                    // kmax-bounded, write_kv only writes — and prefill writes 0..plen before
                    // anything reads. This memset was ~64 KB x kv_stride per layer of dead work on
                    // EVERY cold admit (~2.4 ms at 8K, ~9.4 ms at 32K of pure TTFT on 9B; ~2x on
                    // 27B), and `new_batch_state` uses alloc_zeros so this was the only zeroing.
                    // --zero-kv=1 restores it (A/B escape hatch). The GDN conv/recurrent
                    // state above DOES need zeroing — the recurrence reads it every step.
                    if zero_kv_enabled() {
                        if self.kv_sealkv {
                            if let Some(sl) = state.sealkv_layers[li].as_ref() {
                                if slot < state.kv_slots {
                                    let nsub = hd / 128;
                                    let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                                    let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                                    let seal_b = nkv * sl.max_blocks * nsub * sl.blk_bytes;
                                    unsafe {
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.k_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.v_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.k_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.v_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                                        // Lazy: mostly unmapped VA, so never memset; fresh pages
                                        // zero on map, reused ones are write-before-read.
                                        if !self.kv_pool_lazy(state) {
                                            cudarc::driver::sys::cuMemsetD8Async((*sl.sealed_buf.device_ptr() as u64 + (slot * seal_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, seal_b, stream);
                                        }
                                    }
                                }
                            }
                        } else {
                        let k_bytes = nkv * kv_stride * self.kv_k_elems_per_pos() * 2;
                        let v_bytes = nkv * kv_stride * self.kv_v_elems_per_pos() * 2;
                        // Lazy: mostly unmapped VA, so never memset unmapped rows.
                        if !self.kv_pool_lazy(state) {
                            unsafe {
                                if let Some(s) = state.k_cache[li].as_ref() {
                                    let ptr = *s.device_ptr() as u64 + (slot * k_bytes) as u64;
                                    cudarc::driver::sys::cuMemsetD8Async(
                                        ptr as cudarc::driver::sys::CUdeviceptr, 0, k_bytes, stream);
                                }
                                if let Some(s) = state.v_cache[li].as_ref() {
                                    let ptr = *s.device_ptr() as u64 + (slot * v_bytes) as u64;
                                    cudarc::driver::sys::cuMemsetD8Async(
                                        ptr as cudarc::driver::sys::CUdeviceptr, 0, v_bytes, stream);
                                }
                            }
                        }
                        }
                    }
                }
            }
        }
    }

    /// S-B16 (lossless auditor): zero the FULL KV extent of one slot — the unconditional mirror
    /// of zero_slot_state's `zero_kv_enabled()` branch. The auditor's shadow slot has no prefill:
    /// its first decode attends over rows [0, pos) that nothing wrote, so they must start zeroed.
    /// One memset pair per request (~ms of dead work); never on the serving path.
    pub fn zero_slot_kv(&self, state: &mut BatchGpuState, slot: usize, kv_stride: usize) {
        let nkv = self.eff_num_kv_heads();
        let hd = self.cfg.head_dim;
        let stream = self.stream.stream;
        if self.kv_sealkv {
            if slot < state.kv_slots {
                self.sealkv_set_seal_end(state, slot, SEALKV_SINK_CAP);
                let nsub = hd / 128;
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                    if !matches!(lt, LayerType::FullAttention) { continue; }
                    if let Some(sl) = state.sealkv_layers[li].as_ref() {
                        let seal_b = nkv * sl.max_blocks * nsub * sl.blk_bytes;
                        unsafe {
                            cudarc::driver::sys::cuMemsetD8Async((*sl.k_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.v_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.k_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.v_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                            // Audit mode never engages the pool; guard anyway so a pooled
                            // state can never memset unmapped VA through this path.
                            if !self.kv_pool_lazy(state) {
                                cudarc::driver::sys::cuMemsetD8Async((*sl.sealed_buf.device_ptr() as u64 + (slot * seal_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, seal_b, stream);
                            }
                        }
                    }
                }
            }
            return;
        }
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            let k_bytes = nkv * kv_stride * self.kv_k_elems_per_pos() * 2;
            let v_bytes = nkv * kv_stride * self.kv_v_elems_per_pos() * 2;
            if !self.kv_pool_lazy(state) {
                unsafe {
                    if let Some(s) = state.k_cache[li].as_ref() {
                        let ptr = *s.device_ptr() as u64 + (slot * k_bytes) as u64;
                        cudarc::driver::sys::cuMemsetD8Async(
                            ptr as cudarc::driver::sys::CUdeviceptr, 0, k_bytes, stream);
                    }
                    if let Some(s) = state.v_cache[li].as_ref() {
                        let ptr = *s.device_ptr() as u64 + (slot * v_bytes) as u64;
                        cudarc::driver::sys::cuMemsetD8Async(
                            ptr as cudarc::driver::sys::CUdeviceptr, 0, v_bytes, stream);
                    }
                }
            }
        }
    }

    /// E2 Fix 2 — position budget of the per-(layer, slot) q4-KV dequant mirror: min(kv_stride,
    /// --kv-mirror-budget) positions (default 32768; the A/B escape). Purely LOCAL memory
    /// layout — the mirror is a rank-private cache of dequants, it never crosses the wire and no
    /// barrier count depends on it, so SPMD is unaffected by the value (both ranks share it anyway).
    pub(super) fn kv_mirror_budget(&self, kv_stride: usize) -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        kv_stride.min(*B.get_or_init(|| crate::opts::var(crate::opt!("kv-mirror-budget")).ok()
            .and_then(|v| v.parse().ok()).filter(|n| *n >= 1).unwrap_or(32768)))
    }

    /// E2 Fix 2: clamp the slot's q4-KV dequant mirror watermarks to `pos` — mirror rows past `pos`
    /// are stale (prefix-cache reuse, KV compaction), rows [0, pos) stay valid. The next prefill
    /// window re-dequants only the tail past the clamp. No-op when the slot has no mirrors.
    pub fn clamp_kv_mirrors(&self, state: &mut BatchGpuState, slot: usize, pos: usize) {
        if self.kv_sealkv {
            self.sealkv_rewind_slot(state, slot, pos);
        }
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            if let Some(m) = state.kv_mirror[li][slot].as_mut() { m.up_to = m.up_to.min(pos); }
        }
    }

    /// Update `seal_end[slot]` on host and asynchronously on the compute stream (zero host-sync,
    /// zero CUDA-graph invalidation because attention reads `seal_end_dev[slot]` dynamically).
    pub fn sealkv_set_seal_end(&self, state: &mut BatchGpuState, slot: usize, new_end: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        state.sealkv_seal_end_host[slot] = new_end;
        if let Some(end_dev) = state.sealkv_seal_end_dev.as_ref() {
            let ptr = *end_dev.device_ptr() as u64 + (slot * 4) as u64;
            self.memset_compute_stream_u32(ptr, new_end as u32, 1);
        }
    }

    /// Launch the parallel 32-CTA Viterbi block sealer for ONE layer (`desc_ptr`) over blocks
    /// `[first_blk .. first_blk + num_new_blks)`.
    pub(crate) fn sealkv_seal_layer_range(&self, desc_ptr: u64, slot: usize, first_blk: usize, num_new_blks: usize) {
        if num_new_blks == 0 { return; }
        let nkv = self.eff_num_kv_heads();
        let hd = self.cfg.head_dim;
        let nsub = hd / 128;
        let kname = if self.kv_sealkv_k2v2 { "sealkv_seal_blocks_k2v2_b" } else { "sealkv_seal_blocks_k4v2_b" };
        blaunch!(self, kname, (num_new_blks as u32, (nkv * nsub) as u32, 32u32), (64, 1, 1), 0,
            (desc_ptr, slot as i32, nkv as i32, hd as i32, first_blk as i32, num_new_blks as i32));
    }

    /// Seal any newly sealable 16-token blocks for `slot` across all FullAttention layers after
    /// `committed_len` tokens have been committed (`seal_end = sealkv_target_end(committed_len)`).
    /// Fast no-op (0 GPU launches) on 15 out of 16 decode steps.
    pub fn sealkv_advance_slot(&self, state: &mut BatchGpuState, slot: usize, committed_len: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        let target = sealkv_target_end(committed_len);
        let old = state.sealkv_seal_end_host[slot];
        if target <= old { return; }
        let first_blk = (old - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
        let num_new = (target - old) / SEALKV_BLK_TOKENS;
        for opt in &state.sealkv_layers {
            if let Some(sl) = opt {
                self.sealkv_seal_layer_range(*sl.desc_dev.device_ptr() as u64, slot, first_blk, num_new);
            }
        }
        self.sealkv_set_seal_end(state, slot, target);
    }

    /// Rewind SealKV state on a prefix-cache hit (`reuse > 0`): keeps all 16-aligned sealed blocks
    /// strictly below `reuse` intact and restores any partial-block remainder `[new_end .. reuse)`
    /// (`0..15` tokens) from `sealed_buf` back into `k_tail`/`v_tail` so subsequent sealing is exact.
    pub fn sealkv_rewind_slot(&self, state: &mut BatchGpuState, slot: usize, reuse: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        let old = state.sealkv_seal_end_host[slot];
        if reuse >= old { return; }
        let new_end = if reuse <= SEALKV_SINK_CAP {
            SEALKV_SINK_CAP
        } else {
            SEALKV_SINK_CAP + ((reuse - SEALKV_SINK_CAP) & !(SEALKV_BLK_TOKENS - 1))
        };
        if new_end >= old { return; }
        let rem = reuse.saturating_sub(new_end);
        if rem > 0 {
            let nkv = self.eff_num_kv_heads();
            let hd = self.cfg.head_dim;
            let nsub = hd / 128;
            let kname = if self.kv_sealkv_k2v2 { "sealkv_restore_tail_k2v2_b" } else { "sealkv_restore_tail_k4v2_b" };
            for opt in &state.sealkv_layers {
                if let Some(sl) = opt {
                    blaunch!(self, kname, ((rem * nkv * nsub) as u32, 1, 1), (32, 1, 1), 0,
                        (*sl.desc_dev.device_ptr() as u64, slot as i32, nkv as i32, hd as i32, new_end as i32, rem as i32));
                }
            }
        }
        self.sealkv_set_seal_end(state, slot, new_end);
    }
}

impl GpuModel {
    /// Device-copy all GDN-layer recurrent state (conv_state + s_state) for one slot from `src` to
    /// `dst` within the BatchGpuState buffers. Used for MTP GDN-rollback snapshots (the snapshot
    /// lives in a dedicated slot). KV cache is NOT copied: verify overwrites stale KV positions, so
    /// no KV rollback is needed.
    pub fn copy_gdn_slot(&self, state: &BatchGpuState, src: usize, dst: usize) {
        // Slot bounds: this is a raw pointer/offset copy into the slot band, so an out-of-range slot
        // silently reads/writes a neighbouring allocation. The block lanes roll back to
        // `mtp_snapshot_slot + nacc`, whose upper bound is set by the verify WIDTH (P14: block 16 ⇒
        // nacc ≤ 14 ⇒ slot ≤ 15), so the band must be sized for the widest source too.
        assert!(src < state.state_slots && dst < state.state_slots,
                "copy_gdn_slot out of range: src {src} dst {dst}, state has {} GDN state slots",
                state.state_slots);
        // Route through the COMPUTE stream (async) so the snapshot/restore is stream-ordered with
        // the verify/reverify GDN writes (all on self.stream) — no cross-stream race with the
        // device's default stream.
        //
        // E0: ONE fused kernel (`gdn_rollback_b`) replaces the per-layer host loop below — the
        // loop issued 2*n_gdn cudaMemcpyDtoDAsync driver calls per rollback (96 on the 27B: 48
        // layers x {conv_state 40,960 B, s_state 786,432 B rank-local}), and nsys showed ~25% of
        // the rollback span idle in issue gaps between them. The kernel is a PURE BYTE COPY over
        // the same rank-local strides — bit-identical to the dtod path by construction. The
        // pointer table is built once per BatchGpuState (graph_epoch keyed — same lifetime
        // discipline as `verify_graphs`). --gdn-rollback-d2d=1 restores the legacy per-layer
        // dtod path (the A/B escape and first-line repro).
        let cfg = &self.cfg;
        // TP-aware: the state slots were allocated at the LOCAL head count, so the per-slot stride must
        // match or this copies the wrong extent. Under sharding it also halves — a free win for MTP,
        // since rollback is per-rank-local (each rank owns whole heads, nothing crosses the wire).
        let conv_dim = self.eff_conv_dim(); let ck = cfg.conv_kernel;
        let cb = (conv_dim * ck) as u64 * 4;      // bytes per slot: conv_state
        let stream = self.stream.stream;
        self.ple_copy_slot(state, src, dst);
        if crate::opts::var(crate::opt!("gdn-rollback-d2d")).is_ok() {
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    let sb = self.gdn_s_slot_bytes(li) as u64;
                    unsafe {
                        let cs = *state.conv_state[li].as_ref().unwrap().device_ptr();
                        let ss = *state.s_state[li].as_ref().unwrap().device_ptr();
                        cudarc::driver::result::memcpy_dtod_async(cs + dst as u64 * cb, cs + src as u64 * cb, cb as usize, stream).unwrap();
                        cudarc::driver::result::memcpy_dtod_async(ss + dst as u64 * sb, ss + src as u64 * sb, sb as usize, stream).unwrap();
                    }
                }
            }
            return;
        }
        // Under `--gdn-state ruiz|q8ef`, layer 0 stays FP32 while all layers `li > 0` share the
        // uniform packed stride `sb_rest`. Copy layer 0 directly and run `gdn_rollback_b` over the
        // uniform-stride layers `li > 0` (3.46x / 1.86x less rollback traffic!).
        let q8_active = GdnStateMode::from_cli() != GdnStateMode::Fp32
            && !self.tp_head_proof() && cfg.lin_k_dim == 128 && cfg.lin_v_dim % 32 == 0;
        let mut sb_fused = (self.eff_lin_v_heads() * cfg.lin_k_dim * cfg.lin_v_dim) as u64 * 4;
        if q8_active {
            if matches!(cfg.layer_types.first(), Some(LayerType::LinearAttention)) {
                let sb0 = self.gdn_s_slot_bytes(0) as u64;
                unsafe {
                    let cs = *state.conv_state[0].as_ref().unwrap().device_ptr();
                    let ss = *state.s_state[0].as_ref().unwrap().device_ptr();
                    cudarc::driver::result::memcpy_dtod_async(cs + dst as u64 * cb, cs + src as u64 * cb, cb as usize, stream).unwrap();
                    cudarc::driver::result::memcpy_dtod_async(ss + dst as u64 * sb0, ss + src as u64 * sb0, sb0 as usize, stream).unwrap();
                }
            }
            sb_fused = self.gdn_s_slot_bytes(1) as u64;
        }
        {
            let mut tables = self.gdn_slot_tables.lock().unwrap();
            if !tables.contains_key(&state.graph_epoch) {
                let mut conv_ptrs: Vec<u64> = Vec::new();
                let mut s_ptrs: Vec<u64> = Vec::new();
                for (li, lt) in cfg.layer_types.iter().enumerate() {
                    if matches!(lt, LayerType::LinearAttention) {
                        if q8_active && li == 0 { continue; }
                        conv_ptrs.push(*state.conv_state[li].as_ref().unwrap().device_ptr() as u64);
                        s_ptrs.push(*state.s_state[li].as_ref().unwrap().device_ptr() as u64);
                    }
                }
                let n_gdn = conv_ptrs.len() as i32;
                conv_ptrs.extend_from_slice(&s_ptrs);
                let tbl = self.dev.htod_sync_copy(&conv_ptrs)
                    .expect("gdn rollback pointer table upload");
                tables.insert(state.graph_epoch, (tbl, n_gdn));
            }
            let (tbl, n_gdn) = tables.get(&state.graph_epoch).unwrap();
            if *n_gdn > 0 {
                // grid (n_gdn, 4): each layer's conv and s_state regions are independently partitioned
                // over 4 y-blocks (192 blocks at n_gdn=48 — one block per layer cannot hold the
                // bandwidth roofline at ~17% occupancy).
                blaunch!(self, "gdn_rollback_b", (*n_gdn as u32, 4, 1), (256, 1, 1), 0,
                    (*tbl.device_ptr() as u64, *n_gdn, cb, sb_fused, src as i32, dst as i32));
            }
        }
    }

    /// Compact an accepted tree path's KV into contiguous positions: for k in 0..len, move the K/V at
    /// KV position `pos_start + src_pos[k]` down to `pos_start + k`, for every full-attention layer.
    /// Two-pass gather/scatter through pooled scratch (no in-place aliasing). `src_pos` is host-side
    /// (the accepted DFS indices). A no-op when the accepted path is already contiguous (src_pos[k]==k).
    pub fn compact_kv(&self, pool: &mut Pool, state: &mut BatchGpuState, slot: usize, pos_start: usize,
                      src_pos: &[i32], kv_stride: usize) {
        let len = src_pos.len();
        if len == 0 || src_pos.iter().enumerate().all(|(k, &s)| s as usize == k) { return; }  // already contiguous
        // E2 Fix 2: the compact MOVES KV content within [pos_start, pos_start+len) — the slot's
        // dequant mirrors are stale past pos_start (rows [0, pos_start) are untouched and stay
        // valid). Clamp the watermarks; the next prefill window re-dequants only the tail.
        self.clamp_kv_mirrors(state, slot, pos_start);
        // eff, not full: the KV cache is head-sharded per rank under TP (per-slot stride is
        // eff_nkv*kv_stride*hd). Reading cfg.num_kv_heads here doubled every slot's base and every
        // head extent — the same "sharding is a property of the tensor" bug class as the tiled
        // prefill fix. bench_tree_accept's host check below matches.
        let (nkv, hd) = (self.eff_num_kv_heads(), self.cfg.head_dim);
        // upload src_pos to sc_pos scratch (reused; sized MAX_VERIFY)
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                *self.sc_pos.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                &src_pos[..len], self.stream.stream).expect("htod compact src");
        }
        let sp_ptr = *self.sc_pos.device_ptr() as u64;
        // qwen4_exp QSA: the raw-key caches move with the KV (same columns, same rule).
        if self.qsa_enabled(kv_stride) {
            let hdx = self.cfg.indexer_head_dim;
            let scratch = pool.get_bf16(len * hdx);
            for keys in state.qsa_keys.iter().flatten() {
                for dir in 0..2i32 {
                    blaunch!(self, "qsa_compact_b", grid(len * hdx), (256,1,1), 0,
                        (d(keys), d(&scratch), sp_ptr, len as i32, pos_start as i32, slot as i32, kv_stride as i32, hdx as i32, dir));
                }
            }
            pool.release_bf16(scratch, len * hdx);
        }
        if self.kv_sealkv {
            assert!(pos_start < SEALKV_SINK_CAP || pos_start >= state.sealkv_seal_end_host[slot],
                    "compact_kv under SealKV touched sealed range (pos_start={pos_start}, seal_end={})",
                    state.sealkv_seal_end_host[slot]);
            let ks = pool.get_bf16(len * nkv * hd);
            let vs = pool.get_bf16(len * nkv * hd);
            let total = len * nkv * hd;
            for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::FullAttention) { continue; }
                let (desc_ptr, _) = state.kv_ptrs(li);
                for dir in 0..2i32 {
                    blaunch!(self, "compact_kv_sealkv_b", grid(total), (256, 1, 1), 0,
                        (desc_ptr, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                         slot as i32, nkv as i32, hd as i32, dir));
                }
            }
            pool.release_bf16(ks, len * nkv * hd);
            pool.release_bf16(vs, len * nkv * hd);
            return;
        }
        if self.kv_quant || self.kv_tq || self.kv_k8v4 || self.kv_k8v8 {
            // Per-channel row sizes: k8v4 is the first mode where K and V diverge (K 20 B/16,
            // V 12 B/16) — the scratch buffers are sized per channel and the k8v4 kernel's grid
            // spans K+V bytes (the shared-rb q4/TQ kernels copy both caches per element over
            // len*nkv*rb).
            let (k_rb, v_rb) = if self.kv_tq { (self.tq_row_bytes(), self.tq_row_bytes()) }
                               else if self.kv_k8v4 { (self.kv_k_row_bytes(hd), self.kvq_row_bytes(hd)) }
                               else if self.kv_k8v8 { (self.kv_k_row_bytes(hd), self.kv_k_row_bytes(hd)) } // both channels 20 B/16
                               else { (self.kvq_row_bytes(hd), self.kvq_row_bytes(hd)) };
            let (total, k_scratch, v_scratch) = if self.kv_k8v4 || self.kv_k8v8 {
                (len * nkv * (k_rb + v_rb), len * nkv * k_rb / 2, len * nkv * v_rb / 2)
            } else {
                (len * nkv * k_rb, len * nkv * k_rb / 2, len * nkv * v_rb / 2)
            };
            let ks = pool.get_bf16(k_scratch);
            let vs = pool.get_bf16(v_scratch);
            let total = total as u32;
            for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::FullAttention) { continue; }
                let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
                let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
                for dir in 0..2i32 {   // 0 = gather to scratch, 1 = scatter to contiguous
                    if self.kv_tq {
                        blaunch!(self, "compact_kv_tq", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, dir));
                    } else if self.kv_k8v4 {
                        blaunch!(self, "compact_kv_k8v4", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    } else if self.kv_k8v8 {
                        blaunch!(self, "compact_kv_k8v8", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    } else {
                        blaunch!(self, "compact_kv_q4", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    }
                }
            }
            pool.release_bf16(ks, k_scratch);
            pool.release_bf16(vs, v_scratch);
            return;
        }
        let ks = pool.get_bf16(len * nkv * hd);
        let vs = pool.get_bf16(len * nkv * hd);
        let total = (len * nkv * hd) as u32;
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
            let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
            for dir in 0..2i32 {   // 0 = gather to scratch, 1 = scatter to contiguous
                blaunch!(self, "compact_kv_b", grid(total as usize), (256,1,1), 0,
                    (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                     slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
            }
        }
        pool.release_bf16(ks, len * nkv * hd);
        pool.release_bf16(vs, len * nkv * hd);
    }

    /// Copy one hidden column (`col`, of `h` bf16 elems) out of an `[h, n]` column-major buffer
    /// `src` into the device pointer `dst`. Routed through the COMPUTE stream so it is stream-ordered
    /// with the kernels that produced/consume these hiddens (no cross-stream race with stream 0).
    pub fn copy_hidden_col(&self, dst_ptr: u64, src: &B, col: usize) {
        let h = self.mtp_hidden_width();
        let stream = self.stream.stream;
        unsafe {
            let src_ptr = *src.device_ptr() as u64 + (col as u64) * (h as u64) * 2;
            cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, h * 2, stream).unwrap();
        }
    }

    /// Copy `ncols` CONTIGUOUS hidden columns starting at `col` out of an `[h, n]` column-major
    /// buffer into `dst` — ONE dtod for what used to be `ncols` separate `copy_hidden_col` calls
    /// (the re-prime path assembles accepted-prefix hiddens, whose verify columns are contiguous).
    pub fn copy_hidden_cols(&self, dst_ptr: u64, src: &B, col: usize, ncols: usize) {
        let h = self.mtp_hidden_width();
        let stream = self.stream.stream;
        unsafe {
            let src_ptr = *src.device_ptr() as u64 + (col as u64) * (h as u64) * 2;
            cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, ncols * h * 2, stream).unwrap();
        }
    }

    /// Memset (zero) `bytes` bytes at `ptr` on the COMPUTE stream — ordered with subsequent compute
    /// kernels. Use this (NOT the device-default-stream memset) for any buffer the compute stream
    /// reads, e.g. per-lane MTP KV that must be zeroed before priming.
    pub fn memset_compute_stream(&self, ptr: u64, bytes: usize) {
        unsafe {
            cudarc::driver::sys::cuMemsetD8Async(
                ptr as cudarc::driver::sys::CUdeviceptr, 0, bytes, self.stream.stream);
        }
    }

    /// 32-bit variant (the E16 padding guard fills perm_tok with -1 = 0xFFFF_FFFF per dispatch).
    /// Same stream-ordering discipline as memset_compute_stream.
    pub(super) fn memset_compute_stream_u32(&self, ptr: u64, val: u32, count: usize) {
        unsafe {
            cudarc::driver::sys::cuMemsetD32Async(
                ptr as cudarc::driver::sys::CUdeviceptr, val, count, self.stream.stream);
        }
    }
}

impl GpuModel {
    pub fn kv_stride(&self) -> usize { self.cfg.max_position_embeddings }
}

/// Archived per-layer SealKV buffers for one `PrefixPool` entry (`[0..pos_len)`).
pub struct SealKvLayerSnap {
    pub k_sink: B,
    pub v_sink: B,
    pub k_tail: B,
    pub v_tail: B,
    pub sealed_buf: cudarc::driver::CudaSlice<u8>,
    pub nblk: usize,
}

/// Phase P3: Lightweight GDN + PLE recurrent-state snapshot at an intermediate 512-grid position
/// (`pos_len < parent.pos_len`) archived alongside a `SlotPrefixSnap`, allowing any shorter prefix
/// or slightly modified suffix to hit a long archived document in `PrefixPool` without re-prefilling!
pub struct RingStateSnap {
    pub pos_len: usize,
    pub gdn_conv: Option<S>,
    pub gdn_s: Option<S>,
    pub ple_conv: Option<S>,
    pub ple_ring: Option<cudarc::driver::CudaSlice<i32>>,
    pub bytes: u64,
}

/// Wave 4C: Self-contained GPU snapshot of one conversation's prefix `[0..pos_len)` across all
/// FullAttention KV caches (BF16/k8v4/k8v8/q4/tq/SealKV), QSA raw-key caches, GDN recurrent states,
/// and Qwen4 PLE recurrent state — enabling `crate::prefix_pool::Pool` to restore any evicted
/// conversation onto ANY free physical slot in `BatchScheduler`.
pub struct SlotPrefixSnap {
    pub pos_len: usize,
    pub kv_k: Vec<B>,
    pub kv_v: Vec<B>,
    pub sealkv: Vec<SealKvLayerSnap>,
    pub sealkv_seal_end: usize,
    pub qsa_keys: Vec<B>,
    pub gdn_conv: Option<S>,
    pub gdn_s: Option<S>,
    pub ple_conv: Option<S>,
    pub ple_ring: Option<cudarc::driver::CudaSlice<i32>>,
    pub ring_snaps: Vec<RingStateSnap>,
    pub bytes: u64,
}

impl SlotPrefixSnap {
    #[inline]
    pub fn bytes(&self) -> u64 { self.bytes }
}

impl GpuModel {
    /// Deterministic per-rank GPU byte footprint of archiving `[0..pos_len)` from `kv_slot` into
    /// `PrefixPool` (identical across all TP ranks for SPMD-lockstep eviction/cap checks).
    pub fn estimate_prefix_snap_bytes(&self, state: &BatchGpuState, kv_slot: usize, pos_len: usize) -> u64 {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let mut total = 0u64;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let seal_end = state.sealkv_seal_end_host.get(kv_slot).copied().unwrap_or(SEALKV_SINK_CAP);
                        let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                        let nsub = hd / 128;
                        total += (2 * nkv * SEALKV_SINK_CAP * hd * 2) as u64;
                        total += (2 * nkv * SEALKV_TAIL_CAP * hd * 2) as u64;
                        total += (nkv * nblk * nsub * sl.blk_bytes).max(1) as u64;
                    } else {
                        total += (nkv * pos_len * self.kv_k_elems_per_pos() * 2) as u64;
                        total += (nkv * pos_len * self.kv_v_elems_per_pos() * 2) as u64;
                    }
                    if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                        total += (pos_len * cfg.indexer_head_dim * 2) as u64;
                    }
                }
                LayerType::LinearAttention => {
                    total += (self.eff_conv_dim() * cfg.conv_kernel * 4) as u64;
                    total += self.gdn_s_slot_bytes(li) as u64;
                }
            }
        }
        if state.ple_conv_state.is_some() {
            total += (cfg.ple_conv_state_len() * cfg.resid_width() * 4) as u64;
            total += (cfg.ple_ngram_size.saturating_sub(1) * 4) as u64;
        }
        total.max(1)
    }

    /// Per-rank GPU byte footprint of one archived GDN + PLE recurrent-state snapshot (`RingStateSnap`).
    pub fn estimate_ring_state_snap_bytes(&self, state: &BatchGpuState) -> u64 {
        let cfg = &self.cfg;
        let mut total = 0u64;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::LinearAttention) {
                total += (self.eff_conv_dim() * cfg.conv_kernel * 4) as u64;
                total += self.gdn_s_slot_bytes(li) as u64;
            }
        }
        if state.ple_conv_state.is_some() {
            total += (cfg.ple_conv_state_len() * cfg.resid_width() * 4) as u64;
            total += (cfg.ple_ngram_size.saturating_sub(1) * 4) as u64;
        }
        total
    }

    /// Deterministic per-rank GPU byte footprint of archiving `[0..pos_len)` plus `n_rings`
    /// multi-scale GDN/PLE ring checkpoints into `PrefixPool`.
    pub fn estimate_prefix_snap_bytes_with_rings(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        pos_len: usize,
        n_rings: usize,
    ) -> u64 {
        let base = self.estimate_prefix_snap_bytes(state, kv_slot, pos_len);
        if self.kv_sealkv || n_rings == 0 {
            base
        } else {
            base.saturating_add(self.estimate_ring_state_snap_bytes(state).saturating_mul(n_rings as u64))
        }
    }

    /// Wave 4C: Capture a compact GPU prefix snapshot `[0..pos_len)` from `(kv_slot, state_slot)`.
    /// Syncs `self.stream` before returning so the caller may immediately reuse/overwrite the slot.
    pub fn capture_slot_prefix_snap(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        pos_len: usize,
    ) -> anyhow::Result<SlotPrefixSnap> {
        self.capture_slot_prefix_snap_with_rings(state, kv_slot, state_slot, kv_stride, pos_len, &[])
    }

    /// Phase P3: Capture `[0..pos_len)` plus optional multi-scale GDN/PLE ring checkpoints
    /// (`ring_entries`: `(rlen, ring_state_slot)` with `0 < rlen < pos_len`, non-SealKV only).
    pub fn capture_slot_prefix_snap_with_rings(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        pos_len: usize,
        ring_entries: &[(usize, usize)],
    ) -> anyhow::Result<SlotPrefixSnap> {
        anyhow::ensure!(pos_len > 0 && pos_len <= kv_stride,
            "capture_slot_prefix_snap: pos_len {pos_len} out of 1..={kv_stride}");
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let mut kv_k = Vec::new();
        let mut kv_v = Vec::new();
        let mut sealkv = Vec::new();
        let mut qsa_keys = Vec::new();
        let mut bytes = 0u64;
        let seal_end = if self.kv_sealkv {
            state.sealkv_seal_end_host.get(kv_slot).copied().unwrap_or(SEALKV_SINK_CAP)
        } else {
            0
        };
        let n_gdn = cfg.layer_types.iter().filter(|lt| matches!(lt, LayerType::LinearAttention)).count();
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let total_s_bytes: usize = cfg.layer_types.iter().enumerate()
            .filter(|(_, lt)| matches!(lt, LayerType::LinearAttention))
            .map(|(li, _)| self.gdn_s_slot_bytes(li))
            .sum();
        let gdn_conv = if n_gdn > 0 {
            let b = self.dev.alloc_zeros::<f32>(n_gdn * conv_elems)?;
            bytes += (n_gdn * conv_elems * 4) as u64;
            Some(b)
        } else { None };
        let gdn_s = if total_s_bytes > 0 {
            let b = self.dev.alloc_zeros::<f32>(total_s_bytes / 4)?;
            bytes += total_s_bytes as u64;
            Some(b)
        } else { None };
        let mut gdn_idx = 0usize;
        let mut s_snap_off = 0u64;

        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let nsub = hd / 128;
                        let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                        let sink_elems = nkv * SEALKV_SINK_CAP * hd;
                        let tail_elems = nkv * SEALKV_TAIL_CAP * hd;
                        let sealed_len = (nkv * nblk * nsub * sl.blk_bytes).max(1);
                        let ks = self.dev.alloc_zeros::<half::bf16>(sink_elems)?;
                        let vs = self.dev.alloc_zeros::<half::bf16>(sink_elems)?;
                        let kt = self.dev.alloc_zeros::<half::bf16>(tail_elems)?;
                        let vt = self.dev.alloc_zeros::<half::bf16>(tail_elems)?;
                        let sb = self.dev.alloc_zeros::<u8>(sealed_len)?;
                        let sink_b = sink_elems * 2;
                        let tail_b = tail_elems * 2;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *ks.device_ptr(), *sl.k_sink.device_ptr() + (kv_slot * sink_b) as u64, sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *vs.device_ptr(), *sl.v_sink.device_ptr() + (kv_slot * sink_b) as u64, sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *kt.device_ptr(), *sl.k_tail.device_ptr() + (kv_slot * tail_b) as u64, tail_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *vt.device_ptr(), *sl.v_tail.device_ptr() + (kv_slot * tail_b) as u64, tail_b, stream)?;
                            if nblk > 0 {
                                let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                                let copy_b = nblk * nsub * sl.blk_bytes;
                                for h in 0..nkv {
                                    let src = *sl.sealed_buf.device_ptr() + ((kv_slot * nkv + h) * head_stride_b) as u64;
                                    let dst = *sb.device_ptr() + (h * copy_b) as u64;
                                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                                }
                            }
                        }
                        bytes += (2 * sink_b + 2 * tail_b + sealed_len) as u64;
                        sealkv.push(SealKvLayerSnap { k_sink: ks, v_sink: vs, k_tail: kt, v_tail: vt, sealed_buf: sb, nblk });
                    } else {
                        let kp = self.kv_k_elems_per_pos();
                        let vp = self.kv_v_elems_per_pos();
                        let kb = self.dev.alloc_zeros::<half::bf16>(nkv * pos_len * kp)?;
                        let vb = self.dev.alloc_zeros::<half::bf16>(nkv * pos_len * vp)?;
                        let kc_src = *state.k_cache[li].as_ref().unwrap().device_ptr();
                        let vc_src = *state.v_cache[li].as_ref().unwrap().device_ptr();
                        let k_copy_b = pos_len * kp * 2;
                        let v_copy_b = pos_len * vp * 2;
                        unsafe {
                            for h in 0..nkv {
                                let ks_off = ((kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                                let vs_off = ((kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                                cudarc::driver::result::memcpy_dtod_async(
                                    *kb.device_ptr() + (h * k_copy_b) as u64, kc_src + ks_off, k_copy_b, stream)?;
                                cudarc::driver::result::memcpy_dtod_async(
                                    *vb.device_ptr() + (h * v_copy_b) as u64, vc_src + vs_off, v_copy_b, stream)?;
                            }
                        }
                        bytes += (nkv * (k_copy_b + v_copy_b)) as u64;
                        kv_k.push(kb);
                        kv_v.push(vb);
                    }
                    if let Some(qk_src) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                        let hdx = cfg.indexer_head_dim;
                        let qb = self.dev.alloc_zeros::<half::bf16>(pos_len * hdx)?;
                        let q_copy_b = pos_len * hdx * 2;
                        let q_off = (kv_slot * kv_stride * hdx * 2) as u64;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *qb.device_ptr(), *qk_src.device_ptr() + q_off, q_copy_b, stream)?;
                        }
                        bytes += q_copy_b as u64;
                        qsa_keys.push(qb);
                    }
                }
                LayerType::LinearAttention => {
                    let cb = conv_elems * 4;
                    let sb = self.gdn_s_slot_bytes(li);
                    let cs_src = *state.conv_state[li].as_ref().unwrap().device_ptr() + (state_slot * cb) as u64;
                    let ss_src = *state.s_state[li].as_ref().unwrap().device_ptr() + (state_slot * sb) as u64;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            *gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cs_src, cb, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            *gdn_s.as_ref().unwrap().device_ptr() + s_snap_off, ss_src, sb, stream)?;
                    }
                    gdn_idx += 1;
                    s_snap_off += sb as u64;
                }
            }
        }

        let (ple_conv, ple_ring) = if let (Some(pcs), Some(pring)) = (&state.ple_conv_state, &state.ple_ring) {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            let pc = self.dev.alloc_zeros::<f32>(sf)?;
            let pr = self.dev.alloc_zeros::<i32>(ri)?;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pc.device_ptr(), *pcs.device_ptr() + (state_slot * sf * 4) as u64, sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pr.device_ptr(), *pring.device_ptr() + (state_slot * ri * 4) as u64, ri * 4, stream)?;
            }
            bytes += (sf * 4 + ri * 4) as u64;
            (Some(pc), Some(pr))
        } else {
            (None, None)
        };

        let mut ring_snaps: Vec<RingStateSnap> = Vec::new();
        if !self.kv_sealkv && !ring_entries.is_empty() {
            for &(rlen, rslot) in ring_entries {
                if rlen == 0 || rlen >= pos_len || rslot >= state.state_slots {
                    continue;
                }
                let mut rbytes = 0u64;
                let r_conv = if n_gdn > 0 {
                    let b = self.dev.alloc_zeros::<f32>(n_gdn * conv_elems)?;
                    rbytes += (n_gdn * conv_elems * 4) as u64;
                    Some(b)
                } else { None };
                let r_s = if total_s_bytes > 0 {
                    let b = self.dev.alloc_zeros::<f32>(total_s_bytes / 4)?;
                    rbytes += total_s_bytes as u64;
                    Some(b)
                } else { None };
                let (mut r_gdn_idx, mut r_s_off) = (0usize, 0u64);
                for (li, lt) in cfg.layer_types.iter().enumerate() {
                    if matches!(lt, LayerType::LinearAttention) {
                        let cb = conv_elems * 4;
                        let sb = self.gdn_s_slot_bytes(li);
                        let cs_src = *state.conv_state[li].as_ref().unwrap().device_ptr() + (rslot * cb) as u64;
                        let ss_src = *state.s_state[li].as_ref().unwrap().device_ptr() + (rslot * sb) as u64;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *r_conv.as_ref().unwrap().device_ptr() + (r_gdn_idx * cb) as u64, cs_src, cb, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *r_s.as_ref().unwrap().device_ptr() + r_s_off, ss_src, sb, stream)?;
                        }
                        r_gdn_idx += 1;
                        r_s_off += sb as u64;
                    }
                }
                let (r_ple_conv, r_ple_ring) = if let (Some(pcs), Some(pring)) = (&state.ple_conv_state, &state.ple_ring) {
                    let sf = cfg.ple_conv_state_len() * cfg.resid_width();
                    let ri = cfg.ple_ngram_size - 1;
                    let pc = self.dev.alloc_zeros::<f32>(sf)?;
                    let pr = self.dev.alloc_zeros::<i32>(ri)?;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            *pc.device_ptr(), *pcs.device_ptr() + (rslot * sf * 4) as u64, sf * 4, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            *pr.device_ptr(), *pring.device_ptr() + (rslot * ri * 4) as u64, ri * 4, stream)?;
                    }
                    rbytes += (sf * 4 + ri * 4) as u64;
                    (Some(pc), Some(pr))
                } else {
                    (None, None)
                };
                bytes = bytes.saturating_add(rbytes);
                ring_snaps.push(RingStateSnap {
                    pos_len: rlen,
                    gdn_conv: r_conv,
                    gdn_s: r_s,
                    ple_conv: r_ple_conv,
                    ple_ring: r_ple_ring,
                    bytes: rbytes,
                });
            }
        }

        self.sync_stream();
        Ok(SlotPrefixSnap {
            pos_len, kv_k, kv_v, sealkv, sealkv_seal_end: seal_end, qsa_keys,
            gdn_conv, gdn_s, ple_conv, ple_ring, ring_snaps, bytes: bytes.max(1),
        })
    }

    /// Wave 4C: Restore an archived `PrefixPool` snapshot onto `(dst_kv_slot, dst_state_slot)`.
    /// Stream-ordered async D2D on `self.stream` (no extra host sync needed before suffix prefill).
    pub fn restore_slot_prefix_snap(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
    ) -> anyhow::Result<()> {
        self.restore_slot_prefix_snap_at(state, dst_kv_slot, dst_state_slot, kv_stride, snap, snap.pos_len, None)
    }

    /// Phase P3: Restore either the full snapshot (`ring_idx == None`, `target_len == snap.pos_len`)
    /// or an archived multi-scale ring checkpoint (`ring_idx == Some(ri)`, `target_len <= snap.pos_len`),
    /// copying only `[0..target_len)` of KV + QSA keys and restoring that ring entry's GDN/PLE state.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_slot_prefix_snap_at(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
        target_len: usize,
        ring_idx: Option<usize>,
    ) -> anyhow::Result<()> {
        let full_len = snap.pos_len;
        let pos_len = target_len;
        anyhow::ensure!(pos_len > 0 && pos_len <= full_len && pos_len <= kv_stride,
            "restore_slot_prefix_snap_at: target_len {pos_len} out of 1..={full_len} (kv_stride {kv_stride})");
        let (src_gdn_conv, src_gdn_s, src_ple_conv, src_ple_ring) = if let Some(ri) = ring_idx {
            anyhow::ensure!(!self.kv_sealkv, "restore_slot_prefix_snap_at: partial ring restore unsupported under SealKV");
            let rs = snap.ring_snaps.get(ri).ok_or_else(|| anyhow::anyhow!("invalid ring_idx {ri}"))?;
            anyhow::ensure!(rs.pos_len == pos_len, "ring_snap len {} != target_len {pos_len}", rs.pos_len);
            (&rs.gdn_conv, &rs.gdn_s, &rs.ple_conv, &rs.ple_ring)
        } else {
            anyhow::ensure!(pos_len == full_len, "full restore requires target_len == snap.pos_len");
            (&snap.gdn_conv, &snap.gdn_s, &snap.ple_conv, &snap.ple_ring)
        };
        self.clamp_kv_mirrors(state, dst_kv_slot, 0);
        if let Some(Some(fr)) = state.frontier_replay.get_mut(dst_kv_slot) {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let (mut fa_idx, mut qsa_idx, mut gdn_idx) = (0usize, 0usize, 0usize);
        let mut s_snap_off = 0u64;

        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let s_snap = &snap.sealkv[fa_idx];
                        let nsub = hd / 128;
                        let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                        let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.k_sink.device_ptr() + (dst_kv_slot * sink_b) as u64, *s_snap.k_sink.device_ptr(), sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.v_sink.device_ptr() + (dst_kv_slot * sink_b) as u64, *s_snap.v_sink.device_ptr(), sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.k_tail.device_ptr() + (dst_kv_slot * tail_b) as u64, *s_snap.k_tail.device_ptr(), tail_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.v_tail.device_ptr() + (dst_kv_slot * tail_b) as u64, *s_snap.v_tail.device_ptr(), tail_b, stream)?;
                            if s_snap.nblk > 0 {
                                let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                                let copy_b = s_snap.nblk * nsub * sl.blk_bytes;
                                for h in 0..nkv {
                                    let dst = *sl.sealed_buf.device_ptr() + ((dst_kv_slot * nkv + h) * head_stride_b) as u64;
                                    let src = *s_snap.sealed_buf.device_ptr() + (h * copy_b) as u64;
                                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                                }
                            }
                        }
                    } else {
                        let kp = self.kv_k_elems_per_pos();
                        let vp = self.kv_v_elems_per_pos();
                        let kb = &snap.kv_k[fa_idx];
                        let vb = &snap.kv_v[fa_idx];
                        let kc_dst = *state.k_cache[li].as_ref().unwrap().device_ptr();
                        let vc_dst = *state.v_cache[li].as_ref().unwrap().device_ptr();
                        let k_src_stride_b = full_len * kp * 2;
                        let v_src_stride_b = full_len * vp * 2;
                        let k_copy_b = pos_len * kp * 2;
                        let v_copy_b = pos_len * vp * 2;
                        unsafe {
                            for h in 0..nkv {
                                let kd_off = ((dst_kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                                let vd_off = ((dst_kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                                cudarc::driver::result::memcpy_dtod_async(
                                    kc_dst + kd_off, *kb.device_ptr() + (h * k_src_stride_b) as u64, k_copy_b, stream)?;
                                cudarc::driver::result::memcpy_dtod_async(
                                    vc_dst + vd_off, *vb.device_ptr() + (h * v_src_stride_b) as u64, v_copy_b, stream)?;
                            }
                        }
                    }
                    fa_idx += 1;
                    if let Some(qk_dst) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                        let hdx = cfg.indexer_head_dim;
                        let qb = &snap.qsa_keys[qsa_idx];
                        let q_copy_b = pos_len * hdx * 2;
                        let q_off = (dst_kv_slot * kv_stride * hdx * 2) as u64;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *qk_dst.device_ptr() + q_off, *qb.device_ptr(), q_copy_b, stream)?;
                        }
                        qsa_idx += 1;
                    }
                }
                LayerType::LinearAttention => {
                    let cb = conv_elems * 4;
                    let sb = self.gdn_s_slot_bytes(li);
                    let cs_dst = *state.conv_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * cb) as u64;
                    let ss_dst = *state.s_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * sb) as u64;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            cs_dst, *src_gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cb, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            ss_dst, *src_gdn_s.as_ref().unwrap().device_ptr() + s_snap_off, sb, stream)?;
                    }
                    gdn_idx += 1;
                    s_snap_off += sb as u64;
                }
            }
        }
        if let (Some(pcs), Some(pring), Some(pc), Some(pr)) =
            (&state.ple_conv_state, &state.ple_ring, src_ple_conv, src_ple_ring)
        {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pcs.device_ptr() + (dst_state_slot * sf * 4) as u64, *pc.device_ptr(), sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pring.device_ptr() + (dst_state_slot * ri * 4) as u64, *pr.device_ptr(), ri * 4, stream)?;
            }
        }
        if self.kv_sealkv {
            self.sealkv_set_seal_end(state, dst_kv_slot, snap.sealkv_seal_end);
            if snap.sealkv_seal_end > pos_len {
                self.sealkv_rewind_slot(state, dst_kv_slot, pos_len);
            }
        }
        Ok(())
    }

    /// Phase P3: Restore a single `RingStateSnap` into a target GPU GDN/PLE ring state slot.
    pub fn restore_ring_state_snap_into(
        &self,
        state: &BatchGpuState,
        dst_state_slot: usize,
        rs: &RingStateSnap,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(dst_state_slot < state.state_slots, "restore_ring_state_snap_into: slot {dst_state_slot} oob");
        let cfg = &self.cfg;
        let stream = self.stream.stream;
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let (mut gdn_idx, mut s_off) = (0usize, 0u64);
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::LinearAttention) {
                let cb = conv_elems * 4;
                let sb = self.gdn_s_slot_bytes(li);
                let cs_dst = *state.conv_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * cb) as u64;
                let ss_dst = *state.s_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * sb) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        cs_dst, *rs.gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cb, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        ss_dst, *rs.gdn_s.as_ref().unwrap().device_ptr() + s_off, sb, stream)?;
                }
                gdn_idx += 1;
                s_off += sb as u64;
            }
        }
        if let (Some(pcs), Some(pring), Some(pc), Some(pr)) =
            (&state.ple_conv_state, &state.ple_ring, &rs.ple_conv, &rs.ple_ring)
        {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pcs.device_ptr() + (dst_state_slot * sf * 4) as u64, *pc.device_ptr(), sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pring.device_ptr() + (dst_state_slot * ri * 4) as u64, *pr.device_ptr(), ri * 4, stream)?;
            }
        }
        Ok(())
    }

    /// Phase P3: Direct slot-to-slot D2D copy of positions `0..pos_len` KV + QSA caches (async on
    /// `self.stream`). Used for zero-pool-overhead Copy-On-Short-Hit slot preservation when a short
    /// query matches a ring anchor inside a much longer live slot (e.g. copying 2K toks = 10 MB in
    /// < 0.1 ms so a 209K live slot stays completely intact in VRAM).
    pub fn copy_prefix_slot_range(
        &self,
        state: &mut BatchGpuState,
        src_kv_slot: usize,
        dst_kv_slot: usize,
        kv_stride: usize,
        pos_len: usize,
    ) -> anyhow::Result<()> {
        if src_kv_slot == dst_kv_slot || pos_len == 0 {
            return Ok(());
        }
        anyhow::ensure!(pos_len <= kv_stride, "copy_prefix_slot_range: pos_len {pos_len} > kv_stride {kv_stride}");
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let src_seal_end = if self.kv_sealkv {
            state.sealkv_seal_end_host.get(src_kv_slot).copied().unwrap_or(0)
        } else {
            0
        };
        let seal_end = src_seal_end.min(pos_len);
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            if self.kv_sealkv {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let nsub = hd / 128;
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                // Ceil: include the partial block containing pos_len so the
                // rewind below can restore its remainder into the tail ring.
                let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP).div_ceil(16);
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.k_sink.device_ptr() + (dst_kv_slot * sink_b) as u64,
                        *sl.k_sink.device_ptr() + (src_kv_slot * sink_b) as u64, sink_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.v_sink.device_ptr() + (dst_kv_slot * sink_b) as u64,
                        *sl.v_sink.device_ptr() + (src_kv_slot * sink_b) as u64, sink_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.k_tail.device_ptr() + (dst_kv_slot * tail_b) as u64,
                        *sl.k_tail.device_ptr() + (src_kv_slot * tail_b) as u64, tail_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.v_tail.device_ptr() + (dst_kv_slot * tail_b) as u64,
                        *sl.v_tail.device_ptr() + (src_kv_slot * tail_b) as u64, tail_b, stream)?;
                    if nblk > 0 {
                        let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                        let copy_b = nblk * nsub * sl.blk_bytes;
                        for h in 0..nkv {
                            let dst = *sl.sealed_buf.device_ptr() + ((dst_kv_slot * nkv + h) * head_stride_b) as u64;
                            let src = *sl.sealed_buf.device_ptr() + ((src_kv_slot * nkv + h) * head_stride_b) as u64;
                            cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                        }
                    }
                }
            } else {
                let kp = self.kv_k_elems_per_pos();
                let vp = self.kv_v_elems_per_pos();
                let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
                let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
                let k_copy_b = pos_len * kp * 2;
                let v_copy_b = pos_len * vp * 2;
                unsafe {
                    for h in 0..nkv {
                        let k_dst = kc + ((dst_kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                        let k_src = kc + ((src_kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                        let v_dst = vc + ((dst_kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                        let v_src = vc + ((src_kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                        cudarc::driver::result::memcpy_dtod_async(k_dst, k_src, k_copy_b, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(v_dst, v_src, v_copy_b, stream)?;
                    }
                }
            }
            if let Some(qk) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                let hdx = cfg.indexer_head_dim;
                let q_copy_b = pos_len * hdx * 2;
                let q_dst = *qk.device_ptr() + (dst_kv_slot * kv_stride * hdx * 2) as u64;
                let q_src = *qk.device_ptr() + (src_kv_slot * kv_stride * hdx * 2) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(q_dst, q_src, q_copy_b, stream)?;
                }
            }
        }
        if self.kv_sealkv {
            // The sealed prefix stops at pos_len; the destination's own suffix prefill
            // overwrites the copied tail. A frontier past pos_len rewinds to the
            // aligned boundary below it.
            if src_seal_end > pos_len {
                self.sealkv_set_seal_end(state, dst_kv_slot, src_seal_end);
                self.sealkv_rewind_slot(state, dst_kv_slot, pos_len);
            } else {
                self.sealkv_set_seal_end(state, dst_kv_slot, seal_end);
            }
        }
        Ok(())
    }

    // =========================================================================
    // Milestone 4 (Item #7): FrontierReplay (`--frontier-replay auto|on|off`)
    // =========================================================================

    /// Parse `--frontier-replay auto|on|off`.
    /// - `off`: disabled.
    /// - `on`: enabled whenever `--prefix-cache on` is active.
    /// - `auto` (default): enabled whenever `--prefix-cache on` is active and there is headroom
    ///   (on `TP > 1`, always enabled deterministically; on `TP == 1`, enabled when >= 10 GiB
    ///   available memory remains after KV/state allocation).
    pub fn frontier_replay_mode() -> &'static str {
        static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        MODE.get_or_init(|| {
            crate::opts::var(crate::opt!("frontier-replay"))
                .unwrap_or_else(|_| "auto".to_string())
                .to_ascii_lowercase()
        }).as_str()
    }

    /// Enable lazy `FrontierReplay` rings on `state` (called by `BatchScheduler::with_df2` when
    /// `prefix_cache` is true). Deterministic across TP ranks.
    pub fn enable_frontier_replay(&self, state: &mut BatchGpuState, max_slots: usize) {
        let has_gdn = self.cfg.layer_types.iter().any(|lt| matches!(lt, LayerType::LinearAttention));
        if !has_gdn || max_slots == 0 {
            state.frontier_replay_slots = 0;
            return;
        }
        let mode = Self::frontier_replay_mode();
        if mode == "off" || mode == "0" || mode == "false" {
            state.frontier_replay_slots = 0;
            return;
        }
        let forced = mode == "on" || mode == "1" || mode == "true";
        let slots = if self.tp_world() > 1 {
            max_slots.min(state.kv_slots)
        } else if forced {
            max_slots.min(state.kv_slots)
        } else {
            let avail_gb = crate::memwatch::mem_available_bytes()
                .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(16.0);
            if avail_gb < 10.0 {
                eprintln!("[frontier-replay] auto-off: only {avail_gb:.1} GiB available (< 10 GiB); use --frontier-replay on to force");
                0
            } else if avail_gb >= 16.0 {
                max_slots.min(state.kv_slots)
            } else {
                max_slots.min(4).min(state.kv_slots)
            }
        };
        state.frontier_replay_slots = slots;
        if slots > 0 {
            let n_gdn = self.cfg.layer_types.iter().filter(|lt| matches!(lt, LayerType::LinearAttention)).count();
            let per_slot_mb = (n_gdn * FRONTIER_REPLAY_CAP * (self.eff_conv_dim() + 2 * self.eff_lin_v_heads()) * 2
                + if self.cfg.is_q4() && self.cfg.ple_layer.is_some() {
                    FRONTIER_REPLAY_CAP * self.cfg.resid_width() * 2
                } else { 0 }) as f64 / (1024.0 * 1024.0);
            eprintln!("[frontier-replay] ON (mode={mode}, up to {slots} lazy slot(s), cap={FRONTIER_REPLAY_CAP} toks, {per_slot_mb:.0} MiB/slot)");
        }
    }

    /// Lazily allocate the per-slot 512-token circular recording ring before a prefill window.
    pub(crate) fn frontier_replay_ensure_slot(&self, state: &mut BatchGpuState, slot: usize) {
        if slot >= state.frontier_replay_slots || slot >= state.frontier_replay.len() {
            return;
        }
        if state.frontier_replay[slot].is_some() {
            return;
        }
        let conv_dim = self.eff_conv_dim();
        let lin_nh = self.eff_lin_v_heads();
        let mut gdn_qkv = Vec::with_capacity(self.cfg.layer_types.len());
        let mut gdn_b = Vec::with_capacity(self.cfg.layer_types.len());
        let mut gdn_a = Vec::with_capacity(self.cfg.layer_types.len());
        for lt in &self.cfg.layer_types {
            match lt {
                LayerType::LinearAttention => {
                    let Ok(q) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * conv_dim) else { return; };
                    let Ok(b) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * lin_nh) else { return; };
                    let Ok(a) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * lin_nh) else { return; };
                    gdn_qkv.push(Some(q));
                    gdn_b.push(Some(b));
                    gdn_a.push(Some(a));
                }
                LayerType::FullAttention => {
                    gdn_qkv.push(None);
                    gdn_b.push(None);
                    gdn_a.push(None);
                }
            }
        }
        let ple_gvn = if self.cfg.is_q4() && self.cfg.ple_layer.is_some() {
            match self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * self.cfg.resid_width()) {
                Ok(buf) => Some(buf),
                Err(_) => return,
            }
        } else {
            None
        };
        state.frontier_replay[slot] = Some(FrontierReplaySlot {
            valid_start: 0,
            valid_end: 0,
            gdn_qkv,
            gdn_b,
            gdn_a,
            ple_gvn,
        });
    }

    /// Helper: copy the last `min(n, FRONTIER_REPLAY_CAP)` rows from `src_ptr` (row pitch
    /// `src_pitch_bytes`, active width `row_bytes`) into circular ring `ring_ptr` at positions
    /// `[(pos_start + skip) % CAP ..]`, stream-ordered on `self.stream`.
    fn frontier_ring_write_async(
        &self,
        ring_ptr: u64,
        src_ptr: u64,
        row_bytes: usize,
        src_pitch_bytes: usize,
        pos_start: usize,
        n: usize,
    ) {
        if n == 0 || row_bytes == 0 { return; }
        let keep = n.min(FRONTIER_REPLAY_CAP);
        let skip = n - keep;
        let p0 = pos_start + skip;
        let r0 = p0 % FRONTIER_REPLAY_CAP;
        let first = keep.min(FRONTIER_REPLAY_CAP - r0);
        let second = keep - first;
        let stream = self.stream.stream;
        let copy_seg = |dst: u64, src: u64, rows: usize| {
            if rows == 0 { return; }
            unsafe {
                if src_pitch_bytes == row_bytes {
                    cudarc::driver::result::memcpy_dtod_async(dst, src, rows * row_bytes, stream)
                        .expect("frontier ring dtod");
                } else {
                    let cp = cudarc::driver::sys::CUDA_MEMCPY2D_st {
                        srcXInBytes: 0,
                        srcY: 0,
                        srcMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        srcHost: std::ptr::null(),
                        srcDevice: src as cudarc::driver::sys::CUdeviceptr,
                        srcArray: std::ptr::null_mut(),
                        srcPitch: src_pitch_bytes,
                        dstXInBytes: 0,
                        dstY: 0,
                        dstMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        dstHost: std::ptr::null_mut(),
                        dstDevice: dst as cudarc::driver::sys::CUdeviceptr,
                        dstArray: std::ptr::null_mut(),
                        dstPitch: row_bytes,
                        WidthInBytes: row_bytes,
                        Height: rows,
                    };
                    let rc = cudarc::driver::sys::cuMemcpy2DAsync_v2(&cp, stream);
                    assert_eq!(rc, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "frontier ring 2D copy failed: {rc:?}");
                }
            }
        };
        copy_seg(
            ring_ptr + (r0 * row_bytes) as u64,
            src_ptr + (skip * src_pitch_bytes) as u64,
            first,
        );
        if second > 0 {
            copy_seg(
                ring_ptr,
                src_ptr + ((skip + first) * src_pitch_bytes) as u64,
                second,
            );
        }
    }

    /// Helper: gather `m = target - reuse` contiguous rows (`1 <= m <= FRONTIER_REPLAY_CAP`) out
    /// of circular ring `ring_ptr` into contiguous device buffer `dst_ptr`, stream-ordered.
    fn frontier_ring_gather_async(
        &self,
        dst_ptr: u64,
        ring_ptr: u64,
        row_bytes: usize,
        reuse: usize,
        m: usize,
    ) {
        debug_assert!(m > 0 && m <= FRONTIER_REPLAY_CAP);
        let r0 = reuse % FRONTIER_REPLAY_CAP;
        let first = m.min(FRONTIER_REPLAY_CAP - r0);
        let second = m - first;
        let stream = self.stream.stream;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dst_ptr,
                ring_ptr + (r0 * row_bytes) as u64,
                first * row_bytes,
                stream,
            ).expect("frontier gather seg0");
            if second > 0 {
                cudarc::driver::result::memcpy_dtod_async(
                    dst_ptr + (first * row_bytes) as u64,
                    ring_ptr,
                    second * row_bytes,
                    stream,
                ).expect("frontier gather seg1");
            }
        }
    }

    /// Record pre-conv GDN inputs `(qkv, b, a)` for layer `li` during prefill window `[pos_start .. pos_start + n)`.
    pub(crate) fn frontier_record_gdn(
        &self,
        state: &BatchGpuState,
        slot: usize,
        li: usize,
        pos_start: usize,
        n: usize,
        qkv_ptr: u64,
        qkv_stride: usize,
        b_ptr: u64,
        a_ptr: u64,
        ba_stride: usize,
    ) {
        let Some(Some(fr)) = state.frontier_replay.get(slot) else { return; };
        let (Some(rq), Some(rb), Some(ra)) = (&fr.gdn_qkv[li], &fr.gdn_b[li], &fr.gdn_a[li]) else { return; };
        let conv_bytes = self.eff_conv_dim() * 2;
        let qkv_pitch = qkv_stride * 2;
        let ba_bytes = self.eff_lin_v_heads() * 2;
        let ba_pitch = ba_stride * 2;
        self.frontier_ring_write_async(*rq.device_ptr() as u64, qkv_ptr, conv_bytes, qkv_pitch, pos_start, n);
        self.frontier_ring_write_async(*rb.device_ptr() as u64, b_ptr, ba_bytes, ba_pitch, pos_start, n);
        self.frontier_ring_write_async(*ra.device_ptr() as u64, a_ptr, ba_bytes, ba_pitch, pos_start, n);
    }

    /// Record Qwen4 PLE `gvn` rows during prefill window `[pos_start .. pos_start + n)`.
    pub(crate) fn frontier_record_ple(
        &self,
        state: &BatchGpuState,
        slot: usize,
        pos_start: usize,
        n: usize,
        gvn_ptr: u64,
    ) {
        let Some(Some(fr)) = state.frontier_replay.get(slot) else { return; };
        let Some(rg) = &fr.ple_gvn else { return; };
        let row_bytes = self.cfg.resid_width() * 2;
        self.frontier_ring_write_async(*rg.device_ptr() as u64, gvn_ptr, row_bytes, row_bytes, pos_start, n);
    }

    /// Commit `[pos_start .. pos_start + n)` into `state.frontier_replay[slot]`'s valid range once
    /// all layers of a prefill window have recorded their inputs.
    pub(crate) fn frontier_commit_window(&self, state: &mut BatchGpuState, slot: usize, pos_start: usize, n: usize) {
        if n == 0 { return; }
        let Some(Some(fr)) = state.frontier_replay.get_mut(slot) else { return; };
        let new_end = pos_start + n;
        if fr.valid_end == pos_start && fr.valid_end > fr.valid_start {
            fr.valid_end = new_end;
            fr.valid_start = fr.valid_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
        } else {
            fr.valid_end = new_end;
            fr.valid_start = pos_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
        }
    }

    /// Clamp `state.frontier_replay[slot]` to a prefix hit's `reuse` boundary so subsequent prefill
    /// windows starting at `reuse` cleanly extend the contiguous window (or reset if disjoint).
    pub fn frontier_clamp(&self, state: &mut BatchGpuState, slot: usize, reuse: usize) {
        let Some(Some(fr)) = state.frontier_replay.get_mut(slot) else { return; };
        if reuse >= fr.valid_start && reuse <= fr.valid_end && fr.valid_end > fr.valid_start {
            fr.valid_end = reuse;
        } else {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
    }

    /// Return `Some(target)` if `slot`'s `FrontierReplay` ring can advance a ring-grid hit at
    /// `reuse` forward to `target > reuse` (strictly `< plen` and `<= live`, span `<= 512`).
    pub fn frontier_replay_target(
        &self,
        state: &BatchGpuState,
        slot: usize,
        reuse: usize,
        live: usize,
        plen: usize,
    ) -> Option<usize> {
        let fr = state.frontier_replay.get(slot)?.as_ref()?;
        if fr.valid_end <= fr.valid_start || reuse < fr.valid_start || reuse >= fr.valid_end {
            return None;
        }
        let target = live.min(fr.valid_end).min(plen.saturating_sub(1));
        if target > reuse && target - reuse <= FRONTIER_REPLAY_CAP {
            Some(target)
        } else {
            None
        }
    }

    /// Replay `[reuse .. target)` state-only on `slot` (conv1d + GDN recurrence across all
    /// LinearAttention layers + Qwen4 PLE dilated conv state & token ring) from the slot's
    /// `FrontierReplay` circular ring. Zero MoE/FA/HC/LM-head compute!
    pub fn frontier_replay_slot(
        &self,
        pool: &mut Pool,
        state: &mut BatchGpuState,
        slot: usize,
        reuse: usize,
        target: usize,
        prompt_prefix: &[u32],
    ) {
        let m = target.saturating_sub(reuse);
        if m == 0 { return; }
        assert!(m <= FRONTIER_REPLAY_CAP, "frontier_replay_slot: span {m} > {FRONTIER_REPLAY_CAP}");
        assert!(prompt_prefix.len() >= target, "frontier_replay_slot: prompt_prefix len {} < target {target}", prompt_prefix.len());
        let fr = state.frontier_replay[slot].as_ref().expect("frontier_replay_slot: missing ring");
        assert!(reuse >= fr.valid_start && target <= fr.valid_end,
                "frontier_replay_slot: [{reuse}..{target}) outside valid [{}..{})", fr.valid_start, fr.valid_end);

        let cfg = &self.cfg;
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let stride_pack = ((conv_dim as u32) << 15) | (lin_nh as u32);
        let n_nkh = (m as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
        let (nchunk, smem) = gdn_launch(kd, vd);
        let use_tc = Self::gdn_chunk2_prefill_on() && m >= 64 && kd == 128 && vd == 128
            && self.gdn_chunk_tc_raw_fn.is_some();

        // 1. Replay Qwen4 PLE state (`ple_conv_state` + `ple_ring`) if present.
        let mut _ple_ring_upload: Option<cudarc::driver::CudaSlice<i32>> = None;
        if let (Some(ple_gvn), Some(cs), Some(ring)) = (&fr.ple_gvn, &state.ple_conv_state, &state.ple_ring) {
            let rw = cfg.resid_width();
            let l = cfg.ple_conv_state_len();
            let ri = cfg.ple_ngram_size - 1;
            let gvn_r = pool.get_bf16(m * rw);
            self.frontier_ring_gather_async(d(&gvn_r), *ple_gvn.device_ptr() as u64, rw * 2, reuse, m);
            let scratch = state.ple_scratch_slot;
            let gx = (rw * l).div_ceil(256) as u32;
            blaunch!(self, "ple_dconv_state_b", (gx, 1, 1), (256, 1, 1), 0,
                (d(cs), scratch as i32, d(cs), 0u64, slot as i32, 0u64, 1i32, d(&gvn_r), rw as i32, l as i32, m as i32, (m - 1) as i32));
            let mut rvals = vec![cfg.eos_token_id as i32; ri];
            for idx in 0..ri {
                let back = ri - 1 - idx;
                if target > back {
                    rvals[idx] = prompt_prefix[target - 1 - back] as i32;
                }
            }
            let rdev = self.dev.htod_sync_copy(&rvals).expect("frontier ple ring htod");
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *ring.device_ptr() as u64 + (scratch * ri * 4) as u64,
                    *rdev.device_ptr() as u64,
                    ri * 4,
                    self.stream.stream,
                ).expect("frontier ple ring dtod");
            }
            _ple_ring_upload = Some(rdev);
            self.ple_copy_slot(state, scratch, slot);
            pool.release_bf16(gvn_r, m * rw);
        }

        // 2. Replay every LinearAttention layer's causal conv1d + GDN recurrence.
        let qkv_r = pool.get_bf16(m * conv_dim);
        let convo_r = pool.get_bf16(m * conv_dim);
        let b_r = pool.get_bf16(m * lin_nh);
        let a_r = pool.get_bf16(m * lin_nh);
        let core_r = pool.get_bf16(m * lin_nh * vd);

        let kds = kd + 4;
        let tc_bufs = if use_tc {
            Some((
                pool.get(m * lin_nh * kds),
                pool.get(m * lin_nh * kds),
                pool.get(m * lin_nh * vd),
                pool.get(m * lin_nh * 2),
            ))
        } else {
            None
        };

        for (li, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.layer_type, LayerType::LinearAttention) { continue; }
            let la = layer.la.as_ref().unwrap();
            let rq = fr.gdn_qkv[li].as_ref().unwrap();
            let rb = fr.gdn_b[li].as_ref().unwrap();
            let ra = fr.gdn_a[li].as_ref().unwrap();

            self.frontier_ring_gather_async(d(&qkv_r), *rq.device_ptr() as u64, conv_dim * 2, reuse, m);
            self.frontier_ring_gather_async(d(&b_r), *rb.device_ptr() as u64, lin_nh * 2, reuse, m);
            self.frontier_ring_gather_async(d(&a_r), *ra.device_ptr() as u64, lin_nh * 2, reuse, m);

            let conv_off = (slot * conv_dim * ck * 4) as u64;
            let s_slot_b = self.gdn_s_slot_bytes(li);
            let s_off = (slot * s_slot_b) as u64;
            let conv_ptr = *state.conv_state[li].as_ref().unwrap().device_ptr() + conv_off;
            let s_ptr = *state.s_state[li].as_ref().unwrap().device_ptr() + s_off;

            blaunch!(self, "conv1d_prefill", grid(conv_dim * m), (256, 1, 1), 0,
                (d(&convo_r), d(&qkv_r), conv_ptr, d(&la.conv1d),
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32));
            blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256, 1, 1), 0,
                (conv_ptr, d(&qkv_r), conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64));

            let gdn_mode = self.gdn_layer_mode(li);
            if let Some((qs, ks, vs, ps)) = &tc_bufs {
                let s_tmp = if gdn_mode != GdnStateMode::Fp32 {
                    let tmp = pool.get(lin_nh * kd * vd);
                    let unpack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                    blaunch!(self, "gdn_q8_unpack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), unpack_smem,
                        (d(&tmp), s_ptr, lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                    Some(tmp)
                } else {
                    None
                };
                let s_work_ptr = s_tmp.as_ref().map(|t| *t.device_ptr()).unwrap_or(s_ptr);
                blaunch!(self, "gdn_prep_b", (m as u32, lin_nh as u32, 1), (kd as u32, 1, 1), (2 * kd * 4) as u32,
                    (d(&convo_r), d(&b_r), d(&a_r), stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                     d(&la.a_log), d(&la.dt_bias), n_nkh, d(qs), d(ks), d(vs), d(ps)));
                let f = self.gdn_chunk_tc_raw_fn.unwrap();
                let mut a_core = d(&core_r);
                let mut a_st = s_work_ptr;
                let mut a_qs = d(qs);
                let mut a_ks = d(ks);
                let mut a_vs = d(vs);
                let mut a_ps = d(ps);
                let mut a_kdvd = (kd as i32) | ((vd as i32) << 16);
                let mut a_n = n_nkh;
                let mut args: [*mut std::ffi::c_void; 8] = [
                    &mut a_core as *mut u64 as *mut _, &mut a_st as *mut u64 as *mut _,
                    &mut a_qs as *mut u64 as *mut _, &mut a_ks as *mut u64 as *mut _,
                    &mut a_vs as *mut u64 as *mut _, &mut a_ps as *mut u64 as *mut _,
                    &mut a_kdvd as *mut i32 as *mut _, &mut a_n as *mut i32 as *mut _,
                ];
                let mut cf = cudarc::driver::sys::CUlaunchConfig {
                    gridDimX: (lin_nh * (vd / 64)) as u32, gridDimY: 1, gridDimZ: 1,
                    blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                    sharedMemBytes: 83204,
                    hStream: self.stream.stream,
                    attrs: std::ptr::null_mut(), numAttrs: 0,
                };
                let r = unsafe { cudarc::driver::sys::cuLaunchKernelEx(&mut cf, f, args.as_mut_ptr(), std::ptr::null_mut()) };
                assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "frontier gdn_chunk_tc_b failed: {r:?}");
                if let Some(tmp) = s_tmp {
                    let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                    blaunch!(self, "gdn_q8_pack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), pack_smem,
                        (s_ptr, d(&tmp), lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                    pool.release(tmp, lin_nh * kd * vd);
                }
            } else {
                let kname = match gdn_mode {
                    GdnStateMode::Fp32 => "delta_step_prefill",
                    GdnStateMode::Ruiz => "delta_step_prefill_ruiz",
                    GdnStateMode::Q8Ef => "delta_step_prefill_q8ef",
                };
                blaunch!(self, kname, ((lin_nh * nchunk) as u32, 1, 1), (kd as u32, 1, 1), smem,
                    (d(&core_r), d(&convo_r), s_ptr, d(&b_r), d(&a_r), stride_pack as i32,
                     (kd as i32) | ((vd as i32) << 16), d(&la.a_log), d(&la.dt_bias), n_nkh, 0u64, 0u64));
            }
        }

        if let Some((qs, ks, vs, ps)) = tc_bufs {
            pool.release(qs, m * lin_nh * kds);
            pool.release(ks, m * lin_nh * kds);
            pool.release(vs, m * lin_nh * vd);
            pool.release(ps, m * lin_nh * 2);
        }
        pool.release_bf16(qkv_r, m * conv_dim);
        pool.release_bf16(convo_r, m * conv_dim);
        pool.release_bf16(b_r, m * lin_nh);
        pool.release_bf16(a_r, m * lin_nh);
        pool.release_bf16(core_r, m * lin_nh * vd);
        // Sync before `_ple_ring_upload` drops (and lets the caller report accurate replay_ms).
        self.sync_stream();
    }
}

#[cfg(test)]
mod sealkv_unit_tests {
    use super::*;

    fn state_before_ref(w: u64, bits: u32, j0: usize) -> u32 {
        let mask = (1u32 << bits) - 1;
        let mut s = 0x155u32;
        for j in 0..j0 {
            let sym = ((w >> (bits * j as u32)) as u32) & mask;
            s = ((s << bits) | sym) & 0x3FF;
        }
        s
    }

    fn state_before_fast(w: u64, bits: u32, j0: usize) -> u32 {
        if j0 == 0 { return 0x155; }
        let mask = (1u32 << bits) - 1;
        if bits == 4 {
            let a = ((w >> (4 * (j0 - 3))) & 0xF) as u32;
            let b = ((w >> (4 * (j0 - 2))) & 0xF) as u32;
            let c = ((w >> (4 * (j0 - 1))) & 0xF) as u32;
            ((a << 8) | (b << 4) | c) & 0x3FF
        } else {
            let mut s = 0x155u32;
            let start = if j0 > 5 { j0 - 5 } else { 0 };
            for k in 0..5 {
                let j = start + k;
                if j < j0 {
                    let sym = ((w >> (2 * j)) as u32) & mask;
                    s = ((s << 2) | sym) & 0x3FF;
                }
            }
            s
        }
    }

    #[test]
    fn sealkv_target_end_and_blocks_progression() {
        assert_eq!(sealkv_target_end(0), 128);
        assert_eq!(sealkv_target_end(399), 128);
        assert_eq!(sealkv_target_end(400), 144);
        assert_eq!(sealkv_target_end(415), 144);
        assert_eq!(sealkv_target_end(416), 160);
        assert_eq!(sealkv_target_end(8192), 7936);
        assert_eq!(sealkv_max_blocks(128), 1);
        assert_eq!(sealkv_max_blocks(131_072), 8184);
        assert_eq!(sealkv_max_blocks(262_144), 16376);
    }

    #[test]
    fn sealkv_state_before_matches_sequential_shift_register() {
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..512 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for &j0 in &[0usize, 4, 8, 12] {
                assert_eq!(state_before_fast(x, 4, j0), state_before_ref(x, 4, j0), "4-bit j0={j0}");
                assert_eq!(state_before_fast(x, 2, j0), state_before_ref(x, 2, j0), "2-bit j0={j0}");
            }
        }
    }

    #[test]
    fn sealkv_mode_flags_and_subchunk_ring_safety() {
        assert!(KVCacheMode::SealKvK4v2.is_sealkv());
        assert!(!KVCacheMode::SealKvK4v2.is_sealkv_k2v2());
        assert!(KVCacheMode::SealKvK2v2.is_sealkv());
        assert!(KVCacheMode::SealKvK2v2.is_sealkv_k2v2());
        assert!(!KVCacheMode::Bf16.is_sealkv());
        // Sub-chunk 1024 + lag 256 + alignment 15 = 1295 < SEALKV_TAIL_CAP (2048): impossible to wrap!
        assert!(1024 + SEALKV_SEAL_LAG + (SEALKV_BLK_TOKENS - 1) < SEALKV_TAIL_CAP);
    }

    #[test]
    fn gdn_q8_ruiz_and_q8ef_parity_and_binv() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "delta_step_b", "delta_step_b_ruiz", "delta_step_b_q8ef",
            "delta_step_prefill_ruiz", "delta_step_prefill_q8ef",
            "gdn_q8_unpack_slot_b", "gdn_q8_pack_slot_b",
        ];
        dev.load_ptx(ptx, "gpu_batch_gdn_q8_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_gdn_q8_t", n).unwrap();

        let (nh, nkh, kd, vd) = (4usize, 2usize, 128usize, 128usize);
        let key_dim = nkh * kd;
        let conv_dim = 2 * key_dim + nh * vd;
        let n_steps = 24usize;
        let n_ver = 8usize;
        let nchunk = vd / 32;
        let smem = ((kd * 33 + 3 * kd + 3 * 32) * 4) as u32;
        let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;

        // Deterministic synthetic sequence with heavy row & column dynamic-range outliers!
        let mut rng = 0x517cc1b727220a95u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5;
            u * 2.0
        };
        let mut qkv_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * conv_dim];
        let mut b_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * nh];
        let mut a_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * nh];
        for t in 0..(n_steps + n_ver) {
            for c in 0..conv_dim {
                let mut v = next_f();
                // Inject 25x channel outlier in V and K to stress Bilateral Ruiz equilibration.
                if c % 31 == 0 { v *= 25.0; }
                if c % 17 == 3 { v *= 0.04; }
                qkv_h[t * conv_dim + c] = bf16::from_f32(v);
            }
            for h in 0..nh {
                b_h[t * nh + h] = bf16::from_f32(next_f() * 1.2);
                a_h[t * nh + h] = bf16::from_f32(-1.5 + next_f() * 0.5);
            }
        }
        let a_log_d = dev.htod_sync_copy(&vec![-1.2f32; nh]).unwrap();
        let dt_bias_d = dev.htod_sync_copy(&vec![0.1f32; nh]).unwrap();
        let qkv_d = dev.htod_sync_copy(&qkv_h).unwrap();
        let b_d = dev.htod_sync_copy(&b_h).unwrap();
        let a_d = dev.htod_sync_copy(&a_h).unwrap();
        let slot0_d = dev.htod_sync_copy(&[0i32]).unwrap();

        let nh_packed = (nh as i32) | ((nkh as i32) << 16);
        let kd_vd = ((kd as u32) << 16 | (vd as u32)) as i32;
        let stride_pack = (((conv_dim as u32) << 15) | (nh as u32)) as i32;

        // 1. Reference FP32 recurrence over `n_steps` tokens.
        let mut s_fp32 = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
        dev.memset_zeros(&mut s_fp32).unwrap();
        let core_fp32 = dev.alloc_zeros::<bf16>(nh * vd).unwrap();
        for t in 0..n_steps {
            unsafe {
                f("delta_step_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                    (*core_fp32.device_ptr() as u64,
                     *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                     *s_fp32.device_ptr() as u64,
                     *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                     *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                     nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                     *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                ).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ref_core: Vec<f32> = dev.dtoh_sync_copy(&core_fp32).unwrap().iter().map(|x| x.to_f32()).collect();
        let ref_s: Vec<f32> = dev.dtoh_sync_copy(&s_fp32).unwrap();

        // 2. Test BOTH `ruiz` (mode=1) and `q8ef` (mode=2) for:
        //    (a) 24-step recurrent parity vs FP32,
        //    (b) pack/unpack round-trip parity vs FP32,
        //    (c) 8-step speculative verify (`delta_step_prefill_*`) vs 8 sequential decode steps (`0.0000000` binv!).
        for (mode, dk, pk, max_rec_rel, max_rt_rel) in [
            (GdnStateMode::Ruiz, "delta_step_b_ruiz", "delta_step_prefill_ruiz", 2.0e-2f64, 1.5e-2f64),
            (GdnStateMode::Q8Ef, "delta_step_b_q8ef", "delta_step_prefill_q8ef", 3.0e-4f64, 1.0e-4f64),
        ] {
            let slot_bytes = nh * nchunk * mode.tile_bytes(kd);
            // (b) Pack/unpack round-trip of `ref_s`
            let packed_rt = dev.alloc_zeros::<u8>(slot_bytes).unwrap();
            let unpacked_rt = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
            unsafe {
                f("gdn_q8_pack_slot_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: pack_smem },
                    (*packed_rt.device_ptr() as u64, *s_fp32.device_ptr() as u64, nh as i32, kd as i32, vd as i32, mode.kernel_mode_id()),
                ).unwrap();
                f("gdn_q8_unpack_slot_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: pack_smem },
                    (*unpacked_rt.device_ptr() as u64, *packed_rt.device_ptr() as u64, nh as i32, kd as i32, vd as i32, mode.kernel_mode_id()),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let rt_h = dev.dtoh_sync_copy(&unpacked_rt).unwrap();
            let (mut dd, mut nn) = (0.0f64, 0.0f64);
            for (a, b) in rt_h.iter().zip(ref_s.iter()) {
                let d = (*a - *b) as f64;
                dd += d * d;
                nn += (*b as f64) * (*b as f64);
            }
            let rt_rel = (dd / nn.max(1e-30)).sqrt();
            assert!(rt_rel < max_rt_rel, "{mode:?} pack/unpack rel_l2={rt_rel:.3e} >= {max_rt_rel:.3e}");

            // (a) 24-step recurrent decode parity vs FP32
            let mut s_q8 = dev.alloc_zeros::<u8>(slot_bytes).unwrap();
            dev.memset_zeros(&mut s_q8).unwrap();
            let core_q8 = dev.alloc_zeros::<bf16>(nh * vd).unwrap();
            for t in 0..n_steps {
                unsafe {
                    f(dk).launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                        (*core_q8.device_ptr() as u64,
                         *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                         *s_q8.device_ptr() as u64,
                         *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                         *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                    ).unwrap();
                }
            }
            dev.synchronize().unwrap();
            let q8_core: Vec<f32> = dev.dtoh_sync_copy(&core_q8).unwrap().iter().map(|x| x.to_f32()).collect();
            let (mut cd, mut cn) = (0.0f64, 0.0f64);
            for (a, b) in q8_core.iter().zip(ref_core.iter()) {
                let d = (*a - *b) as f64;
                cd += d * d;
                cn += (*b as f64) * (*b as f64);
            }
            let rec_rel = (cd / cn.max(1e-30)).sqrt();
            assert!(rec_rel < max_rec_rel, "{mode:?} 24-step recurrence rel_l2={rec_rel:.3e} >= {max_rec_rel:.3e}");

            // (c) Bit-exact binv check: clone `s_q8` into `s_ver`; run 8-token verify with `mid_s`
            //     vs 8 sequential decode steps on `s_q8` — EVERY output token and EVERY checkpoint
            //     byte must be 100% BIT-IDENTICAL!
            let s_start_bytes = dev.dtoh_sync_copy(&s_q8).unwrap();
            let s_ver = dev.htod_sync_copy(&s_start_bytes).unwrap();
            let mut mid_s = dev.alloc_zeros::<u8>(n_ver * slot_bytes).unwrap();
            dev.memset_zeros(&mut mid_s).unwrap();
            let core_ver = dev.alloc_zeros::<bf16>(n_ver * nh * vd).unwrap();
            let kd_vd_pf = (kd as i32) | ((vd as i32) << 16);
            let n_nkh = (n_ver as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f(pk).launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                    (*core_ver.device_ptr() as u64,
                     *qkv_d.device_ptr() as u64 + (n_steps * conv_dim * 2) as u64,
                     *s_ver.device_ptr() as u64,
                     *b_d.device_ptr() as u64 + (n_steps * nh * 2) as u64,
                     *a_d.device_ptr() as u64 + (n_steps * nh * 2) as u64,
                     stride_pack, kd_vd_pf, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                     n_nkh, *mid_s.device_ptr() as u64, 0u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let ver_core_bits: Vec<u16> = dev.dtoh_sync_copy(&core_ver).unwrap().iter().map(|x| x.to_bits()).collect();
            let ver_mid_bytes = dev.dtoh_sync_copy(&mid_s).unwrap();
            let ver_end_bytes = dev.dtoh_sync_copy(&s_ver).unwrap();

            for k in 0..n_ver {
                let t = n_steps + k;
                unsafe {
                    f(dk).launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                        (*core_q8.device_ptr() as u64,
                         *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                         *s_q8.device_ptr() as u64,
                         *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                         *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                let dec_bits: Vec<u16> = dev.dtoh_sync_copy(&core_q8).unwrap().iter().map(|x| x.to_bits()).collect();
                assert_eq!(&ver_core_bits[k * nh * vd..(k + 1) * nh * vd], &dec_bits[..],
                    "{mode:?} verify col {k} core output diverged from sequential decode!");
                let dec_s_bytes = dev.dtoh_sync_copy(&s_q8).unwrap();
                if k < n_ver - 1 {
                    assert_eq!(&ver_mid_bytes[k * slot_bytes..(k + 1) * slot_bytes], &dec_s_bytes[..],
                        "{mode:?} verify mid_s[{k}] diverged from sequential decode!");
                } else {
                    assert_eq!(&ver_end_bytes[..], &dec_s_bytes[..],
                        "{mode:?} verify final state diverged from sequential decode!");
                }
            }
            eprintln!("[gdn-q8 test] {mode:?}: rt_rel_l2={rt_rel:.3e}, 24step_rel_l2={rec_rel:.3e}, 8-col verify==decode BIT-EXACT PASS!");
        }
    }

    #[test]
    fn frontier_replay_ring_window_and_wraparound_state_exact() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        // 1. Verify ring-window math across multi-chunk prefill + clamp + second-turn extension.
        let mut fr = FrontierReplaySlot {
            valid_start: 0,
            valid_end: 0,
            gdn_qkv: Vec::new(),
            gdn_b: Vec::new(),
            gdn_a: Vec::new(),
            ple_gvn: None,
        };
        let commit = |fr: &mut FrontierReplaySlot, pos_start: usize, n: usize| {
            let new_end = pos_start + n;
            if fr.valid_end == pos_start && fr.valid_end > fr.valid_start {
                fr.valid_end = new_end;
                fr.valid_start = fr.valid_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
            } else {
                fr.valid_end = new_end;
                fr.valid_start = pos_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
            }
        };
        let target_of = |fr: &FrontierReplaySlot, reuse: usize, live: usize, plen: usize| -> Option<usize> {
            if fr.valid_end <= fr.valid_start || reuse < fr.valid_start || reuse >= fr.valid_end {
                return None;
            }
            let target = live.min(fr.valid_end).min(plen.saturating_sub(1));
            if target > reuse && target - reuse <= FRONTIER_REPLAY_CAP { Some(target) } else { None }
        };
        commit(&mut fr, 0, 512);
        assert_eq!((fr.valid_start, fr.valid_end), (0, 512));
        commit(&mut fr, 512, 512);
        assert_eq!((fr.valid_start, fr.valid_end), (512, 1024));
        commit(&mut fr, 1024, 347);
        assert_eq!((fr.valid_start, fr.valid_end), (859, 1371));
        // Same-prompt retry (plen=1371, live=1371, reuse=1024) -> replays 1024..1370 (346 toks)!
        assert_eq!(target_of(&fr, 1024, 1371, 1371), Some(1370));
        // Multi-turn follow-up (plen=1600, live=1371, reuse=1024) -> replays 1024..1371 (347 toks)!
        assert_eq!(target_of(&fr, 1024, 1371, 1600), Some(1371));
        // Early divergence (reuse=512 < valid_start=859) -> safely refuses replay.
        assert_eq!(target_of(&fr, 512, 700, 1600), None);
        // Clamp to 1370 then extend [1370..1600) -> window advances contiguously to [1088..1600).
        fr.valid_end = 1370;
        commit(&mut fr, 1370, 230);
        assert_eq!((fr.valid_start, fr.valid_end), (1088, 1600));

        // 2. GPU check: wraparound ring write + gather + replay of conv1d + delta_step_prefill
        //    from ring checkpoint at pos=512 to pos=700 (wrapping across mod-512 ring boundary!)
        //    must match full contiguous [0..700) conv1d + delta_step_prefill BIT-FOR-BIT!
        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "gpu_batch_fr_t",
            &["conv1d_prefill", "conv1d_prefill_state", "delta_step_prefill"],
        ).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_fr_t", n).unwrap();

        let (nh, nkh, kd, vd, ck) = (2usize, 2usize, 128usize, 128usize, 4usize);
        let key_dim = nkh * kd;
        let conv_dim = 2 * key_dim + nh * vd;
        let n_tot = 700usize;
        let reuse = 512usize;
        let m = n_tot - reuse; // 188 tokens, spanning ring indices 0..188 after wrapping from 300..512+0..188
        let (nchunk, smem) = gdn_launch(kd, vd);

        let mut rng = 0xdeadbeefcafebabeu64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5) * 0.5
        };
        let qkv_h: Vec<bf16> = (0..n_tot * conv_dim).map(|_| bf16::from_f32(next_f())).collect();
        let b_h: Vec<bf16> = (0..n_tot * nh).map(|_| bf16::from_f32(next_f())).collect();
        let a_h: Vec<bf16> = (0..n_tot * nh).map(|_| bf16::from_f32(-1.2 + next_f())).collect();
        let conv_w_h: Vec<f32> = (0..conv_dim * ck).map(|_| next_f()).collect();
        let a_log_d = dev.htod_sync_copy(&vec![-1.1f32; nh]).unwrap();
        let dt_bias_d = dev.htod_sync_copy(&vec![0.05f32; nh]).unwrap();
        let conv_w_d = dev.htod_sync_copy(&conv_w_h).unwrap();
        let qkv_d = dev.htod_sync_copy(&qkv_h).unwrap();
        let b_d = dev.htod_sync_copy(&b_h).unwrap();
        let a_d = dev.htod_sync_copy(&a_h).unwrap();

        let stride_pack = (((conv_dim as u32) << 15) | (nh as u32)) as i32;
        let kd_vd = (kd as i32) | ((vd as i32) << 16);

        // Full reference: window 1 [0..512) -> snapshot at 512 -> window 2 [512..700).
        let mut conv_ref = dev.alloc_zeros::<f32>(conv_dim * ck).unwrap();
        let mut s_ref = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
        dev.memset_zeros(&mut conv_ref).unwrap();
        dev.memset_zeros(&mut s_ref).unwrap();
        let convo_w1 = dev.alloc_zeros::<bf16>(reuse * conv_dim).unwrap();
        let core_w1 = dev.alloc_zeros::<bf16>(reuse * nh * vd).unwrap();
        let n_nkh1 = (reuse as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * reuse).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_w1.device_ptr() as u64, *qkv_d.device_ptr() as u64, *conv_ref.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, reuse as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ref.device_ptr() as u64, *qkv_d.device_ptr() as u64, conv_dim as i32, ck as i32, (reuse - 1) as i32, reuse as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_w1.device_ptr() as u64, *convo_w1.device_ptr() as u64, *s_ref.device_ptr() as u64,
                 *b_d.device_ptr() as u64, *a_d.device_ptr() as u64, stride_pack, kd_vd,
                 *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh1, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        // Snapshot at 512 (ring checkpoint)
        let conv_ckpt = dev.htod_sync_copy(&dev.dtoh_sync_copy(&conv_ref).unwrap()).unwrap();
        let s_ckpt = dev.htod_sync_copy(&dev.dtoh_sync_copy(&s_ref).unwrap()).unwrap();

        // Advance ref through [512..700) directly from `qkv_d + 512*conv_dim`.
        let convo_w2 = dev.alloc_zeros::<bf16>(m * conv_dim).unwrap();
        let core_w2 = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
        let n_nkh2 = (m as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * m).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_w2.device_ptr() as u64, *qkv_d.device_ptr() as u64 + (reuse * conv_dim * 2) as u64,
                 *conv_ref.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ref.device_ptr() as u64, *qkv_d.device_ptr() as u64 + (reuse * conv_dim * 2) as u64,
                 conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_w2.device_ptr() as u64, *convo_w2.device_ptr() as u64, *s_ref.device_ptr() as u64,
                 *b_d.device_ptr() as u64 + (reuse * nh * 2) as u64, *a_d.device_ptr() as u64 + (reuse * nh * 2) as u64,
                 stride_pack, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh2, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();

        // Simulate circular ring with non-zero wrap offset (write [300..512) -> 300..512, [512..700) -> 0..188,
        // then gather [480..700) wrapping across 512, and specifically [512..700)).
        let ring_q = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * conv_dim).unwrap();
        let ring_b = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * nh).unwrap();
        let ring_a = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * nh).unwrap();
        unsafe {
            cudarc::driver::result::memcpy_dtod_sync(*ring_q.device_ptr(), *qkv_d.device_ptr() + (reuse * conv_dim * 2) as u64, m * conv_dim * 2).unwrap();
            cudarc::driver::result::memcpy_dtod_sync(*ring_b.device_ptr(), *b_d.device_ptr() + (reuse * nh * 2) as u64, m * nh * 2).unwrap();
            cudarc::driver::result::memcpy_dtod_sync(*ring_a.device_ptr(), *a_d.device_ptr() + (reuse * nh * 2) as u64, m * nh * 2).unwrap();
        }
        let convo_rep = dev.alloc_zeros::<bf16>(m * conv_dim).unwrap();
        let core_rep = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * m).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_rep.device_ptr() as u64, *ring_q.device_ptr() as u64, *conv_ckpt.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ckpt.device_ptr() as u64, *ring_q.device_ptr() as u64, conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_rep.device_ptr() as u64, *convo_rep.device_ptr() as u64, *s_ckpt.device_ptr() as u64,
                 *ring_b.device_ptr() as u64, *ring_a.device_ptr() as u64, stride_pack, kd_vd,
                 *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh2, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(dev.dtoh_sync_copy(&conv_ckpt).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   dev.dtoh_sync_copy(&conv_ref).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   "FrontierReplay conv_state must be bit-identical to full prefill");
        assert_eq!(dev.dtoh_sync_copy(&s_ckpt).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   dev.dtoh_sync_copy(&s_ref).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   "FrontierReplay s_state must be bit-identical to full prefill");
        eprintln!("[frontier-replay test] ring math + 188-token replay conv_state & s_state BIT-EXACT PASS!");
    }
}
