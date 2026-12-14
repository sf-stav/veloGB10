//! `impl GpuModel`: decode path: penalties, verify masks, decode buffers, `forward_decode*` (logits / select / sample),
//! the device-resident loop and decode-graph helpers. Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Decode-row penalties (vLLM semantics) over `batch` lanes: row k uses slot `slot_ids_dev[k]`'s
    /// committed output + prompt; no extra tokens. 2D grid `(batch, gy, 1)` saturates all 48 SMs.
    pub fn pen_apply_decode(&self, bufs: &DecodeBuffers, logits: u64, f32_logits: bool, batch: usize) {
        let v = self.cfg.vocab_size;
        let name = if f32_logits { "pen_apply_f32_b" } else { "pen_apply_b" };
        let gy = (GB10_SMS / batch.max(1)).clamp(1, 12) as u32;
        blaunch!(self, name, (batch as u32, gy, 1), (256,1,1), 0,
            (logits, *bufs.slot_ids_dev.device_ptr() as u64, 0u64, 0i32,
             *bufs.pen_cnt_dev.device_ptr() as u64, *bufs.pen_pbits_dev.device_ptr() as u64,
             *bufs.rep_pen_dev.device_ptr() as u64, *bufs.presence_dev.device_ptr() as u64,
             *bufs.frequency_dev.device_ptr() as u64, v as i32, pen_words_for(v) as i32, batch as i32));
    }

    /// Verify-column penalties (vLLM semantics): 2D grid `(n, gy, 1)` saturates all 48 SMs.
    pub fn pen_apply_verify(&self, p: &VerifyPenalty, logits: u64, f32_logits: bool, n: usize) {
        let v = self.cfg.vocab_size;
        let name = if f32_logits { "pen_apply_f32_b" } else { "pen_apply_b" };
        let gy = (GB10_SMS / n.max(1)).clamp(1, 12) as u32;
        blaunch!(self, name, (n as u32, gy, 1), (256,1,1), 0,
            (logits, p.slots_ptr, p.extra_ptr, PEN_EXTRA as i32, p.cnt_ptr, p.pbits_ptr,
             p.rep_pen_ptr, p.presence_ptr, p.freq_ptr, v as i32, pen_words_for(v) as i32, n as i32));
    }

    /// Wave 2: true when this forward can execute the distributed vocab-parallel tail (rank-local
    /// `lm_head` + `pen_apply_local_b` + `topk64/argmax_local_pack_b` + 1-RTT 4 KB gather + merge)
    /// without materializing the 4 MB full-vocab logits buffer.
    #[inline]
    pub(super) fn can_dist_vocab_tail(&self, batch: usize, f32_logits: bool, blocked: bool) -> bool {
        !blocked
            && !f32_logits
            && batch >= 1
            && batch <= 32
            && self.tp_world > 1
            && self.tp_world <= 8
            && self.lm_head_sharded
            && self.vocab_shard_factor() > 1
            && self.lm_head.is_some()
            && self.tp_fabric.is_some()
            && !xchain_active()
    }

    /// Compute rank-local BF16 logits `[v_local, batch]` (no all-gather!).
    pub(super) fn logits_batch_local_bf16(&self, pool: &mut Pool, hidden: &B, batch: usize) -> (B, usize, usize) {
        let h = self.cfg.hidden_size;
        let rank = self.tp_rank.max(0) as usize;
        let (v_off, v_local) = self.vocab_span_for_rank(rank);
        let w = self.lm_head.as_ref().expect("dist vocab tail requires sharded lm_head");
        let mut local = pool.get_bf16(v_local * batch);
        self.gemm_act(w, hidden, &mut local, h, v_local, batch);
        (local, v_off, v_local)
    }

    /// Rank-local decode penalties over `[v_off .. v_off + v_local)`.
    pub(super) fn pen_apply_local_decode(&self, bufs: &DecodeBuffers, logits: u64, v_off: usize, v_local: usize, batch: usize) {
        let v = self.cfg.vocab_size;
        let gy = (GB10_SMS / batch.max(1)).clamp(1, 8) as u32;
        let voff_vloc = ((v_off as u64) << 32) | (v_local as u64);
        let vfull_words = ((v as u64) << 32) | (pen_words_for(v) as u64);
        let b_ex = (batch as u64) << 32;
        blaunch!(self, "pen_apply_local_b", (batch as u32, gy, 1), (256,1,1), 0,
            (logits, *bufs.slot_ids_dev.device_ptr() as u64, 0u64,
             *bufs.pen_cnt_dev.device_ptr() as u64, *bufs.pen_pbits_dev.device_ptr() as u64,
             *bufs.rep_pen_dev.device_ptr() as u64, *bufs.presence_dev.device_ptr() as u64,
             *bufs.frequency_dev.device_ptr() as u64, voff_vloc, vfull_words, b_ex));
    }

    /// Rank-local verify penalties over `[v_off .. v_off + v_local)`.
    pub(super) fn pen_apply_local_verify(&self, p: &VerifyPenalty, logits: u64, v_off: usize, v_local: usize, n: usize) {
        let v = self.cfg.vocab_size;
        let gy = (GB10_SMS / n.max(1)).clamp(1, 8) as u32;
        let voff_vloc = ((v_off as u64) << 32) | (v_local as u64);
        let vfull_words = ((v as u64) << 32) | (pen_words_for(v) as u64);
        let b_ex = ((n as u64) << 32) | (PEN_EXTRA as u64);
        blaunch!(self, "pen_apply_local_b", (n as u32, gy, 1), (256,1,1), 0,
            (logits, p.slots_ptr, p.extra_ptr, p.cnt_ptr, p.pbits_ptr,
             p.rep_pen_ptr, p.presence_ptr, p.freq_ptr, voff_vloc, vfull_words, b_ex));
    }

    /// Distributed vocab-parallel greedy argmax (1-RTT 16–64 B gather + `argmax_merge_b`, bit-exact).
    pub(super) fn dist_argmax_bf16(&self, dst_tokens_ptr: u64, local_logits: u64, v_off: usize, v_local: usize, batch: usize) {
        let fab = self.tp_fabric.as_ref().expect("dist_argmax_bf16 requires tp_fabric");
        let rank = self.tp_rank.max(0) as usize;
        let world = self.tp_world as usize;
        // Pad per-rank stride to even u64 count so byte span is 16-B aligned for all_gather_bytes_raw!
        let stride_u64 = (batch + 1) & !1;
        let per_rank_bytes = stride_u64 * 8;
        let stage_ptr = *self.tp_topk_stage.device_ptr() as u64;
        let own_ptr = stage_ptr + (rank * per_rank_bytes) as u64;
        let voff_vloc = ((v_off as u64) << 32) | (v_local as u64);
        blaunch!(self, "argmax_local_pack_b", (batch as u32, 1, 1), (256, 1, 1), 0,
            (own_ptr, local_logits, voff_vloc, batch as i32));
        let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * per_rank_bytes, per_rank_bytes)).collect();
        fab.all_gather_bytes_raw(self.stream.stream, &self.stream, stage_ptr, &spans)
            .expect("velo-fabric dist argmax all-gather");
        blaunch!(self, "argmax_merge_b", (batch as u32, 1, 1), (32, 1, 1), 0,
            (dst_tokens_ptr, stage_ptr, world as i32, stride_u64 as i32, batch as i32));
    }

    /// Distributed vocab-parallel top-64 gather helper (shared by `sample_merge_b`, `spec_verify_merge_b`, `spec_verify_realq_merge_b`, `spec_verify_dist_merge_b`).
    pub(super) fn dist_gather_topk64_bf16_gk(&self, local_logits: u64, temps_ptr: u64, topk_ptr: u64,
                                             v_off: usize, v_local: usize, batch: usize, greedy_k: usize) -> u64 {
        let fab = self.tp_fabric.as_ref().expect("dist_gather_topk64_bf16 requires tp_fabric");
        let rank = self.tp_rank.max(0) as usize;
        let world = self.tp_world as usize;
        let per_rank_bytes = batch * 64 * 8; // 512 B/row, always 16-B aligned
        let stage_ptr = *self.tp_topk_stage.device_ptr() as u64;
        let own_ptr = stage_ptr + (rank * per_rank_bytes) as u64;
        let voff_vloc = ((v_off as u64) << 32) | (v_local as u64);
        let batch_gk = ((greedy_k as i32) << 16) | (batch as i32);
        blaunch!(self, "topk64_local_pack_b", (batch as u32, 1, 1), (256, 1, 1), 0,
            (own_ptr, local_logits, temps_ptr, topk_ptr, voff_vloc, batch_gk));
        let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * per_rank_bytes, per_rank_bytes)).collect();
        fab.all_gather_bytes_raw(self.stream.stream, &self.stream, stage_ptr, &spans)
            .expect("velo-fabric dist topk64 all-gather");
        stage_ptr
    }

    pub(super) fn dist_gather_topk64_bf16(&self, local_logits: u64, temps_ptr: u64, topk_ptr: u64,
                                          v_off: usize, v_local: usize, batch: usize) -> u64 {
        self.dist_gather_topk64_bf16_gk(local_logits, temps_ptr, topk_ptr, v_off, v_local, batch, 1)
    }

    /// Distributed vocab-parallel target distribution emission for Sun Exact Block Verification
    /// & opt-in `--spec-profile fast` relaxed accept (`spec_verify_dist_merge_b` -> `sv_blk`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dist_spec_verify_dist_bf16(&self, local_logits: u64, v_off: usize, v_local: usize,
                                             minp_ptr: u64, temps_ptr: u64, topk_ptr: u64, topp_ptr: u64,
                                             n: usize, greedy_k: usize) {
        let stage_ptr = self.dist_gather_topk64_bf16_gk(local_logits, temps_ptr, topk_ptr, v_off, v_local, n, greedy_k);
        let blk = self.sv_block_bufs();
        let dk_packed = ((greedy_k as i32) << 16) | (n as i32);
        blaunch!(self, "spec_verify_dist_merge_b", (n as u32, 1, 1), (256, 1, 1), 0,
            (*blk.dist_packed.device_ptr() as u64, *blk.dist_n.device_ptr() as u64,
             stage_ptr, minp_ptr, temps_ptr, topk_ptr, topp_ptr,
             self.tp_world, dk_packed));
    }

    /// Distributed vocab-parallel decode sampling (`topk64_local_pack_b` + 1-RTT gather + `sample_merge_b`).
    pub(super) fn dist_sample_bf16(&self, bufs: &DecodeBuffers, local_logits: u64, v_off: usize, v_local: usize, batch: usize) {
        let stage_ptr = self.dist_gather_topk64_bf16(
            local_logits, *bufs.temps_dev.device_ptr() as u64, *bufs.topk_dev.device_ptr() as u64,
            v_off, v_local, batch);
        blaunch!(self, "sample_merge_b", (batch as u32, 1, 1), (256, 1, 1), 0,
            (*bufs.token_ids_dev.device_ptr() as u64, stage_ptr,
             *bufs.temps_dev.device_ptr() as u64, *bufs.topk_dev.device_ptr() as u64,
             *bufs.topp_dev.device_ptr() as u64, *bufs.minp_dev.device_ptr() as u64,
             *bufs.seeds_dev.device_ptr() as u64, self.tp_world, batch as i32));
    }

    /// Distributed vocab-parallel spec verify (both pragmatic `rq_cand_k=0` and exact real-q `rq_cand_k=16|64`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dist_spec_verify_bf16(&self, local_logits: u64, v_off: usize, v_local: usize,
                                        dtok_ptr: u64, minp_ptr: u64, cand_ptr: u64,
                                        temps_ptr: u64, topk_ptr: u64, topp_ptr: u64,
                                        n: usize, rq_cand_k: usize, is_tree2: bool) {
        let stage_ptr = self.dist_gather_topk64_bf16(local_logits, temps_ptr, topk_ptr, v_off, v_local, n);
        if rq_cand_k > 0 {
            let mut depth_packed = if rq_cand_k == 16 { n as i32 } else { ((rq_cand_k as i32) << 16) | (n as i32) };
            if is_tree2 { depth_packed |= 1 << 30; }
            blaunch!(self, "spec_verify_realq_merge_b", (n as u32, 1, 1), (256, 1, 1), 0,
                (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                 stage_ptr, dtok_ptr, minp_ptr, cand_ptr,
                 temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                 self.tp_world, depth_packed));
        } else {
            blaunch!(self, "spec_verify_merge_b", (n as u32, 1, 1), (256, 1, 1), 0,
                (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                 stage_ptr, dtok_ptr, minp_ptr,
                 temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                 self.tp_world, n as i32));
        }
    }

    /// A lane takes over `slot`: zero its output counts; mark its prompt tokens when the lane's
    /// repetition penalty is active (`prompt` empty = leave the bitset clear).
    pub fn pen_slot_init(&self, bufs: &mut DecodeBuffers, slot: usize, prompt: &[u32]) {
        assert!(slot < bufs.pen_slots, "pen_slot_init: slot {slot} >= {}", bufs.pen_slots);
        let v = self.cfg.vocab_size;
        let w = pen_words_for(v);
        let blocks = ((v.max(w) + 255) / 256).min(1024) as u32;
        blaunch!(self, "pen_slot_reset_b", (blocks,1,1), (256,1,1), 0,
            (*bufs.pen_cnt_dev.device_ptr() as u64, *bufs.pen_pbits_dev.device_ptr() as u64,
             slot as i32, v as i32, w as i32));
        if !prompt.is_empty() {
            let toks: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            let dev_toks = self.dev.htod_sync_copy(&toks).unwrap();
            blaunch!(self, "pen_prompt_set_b", (((toks.len() + 255) / 256) as u32,1,1), (256,1,1), 0,
                (*bufs.pen_pbits_dev.device_ptr() as u64, slot as i32, *dev_toks.device_ptr() as u64,
                 toks.len() as i32, v as i32, w as i32));
            // dev_toks is read by the kernel above: keep it alive until the stream passes it.
            self.sync_stream();
            drop(dev_toks);
        }
    }

    /// Count newly committed output tokens: `(slot, token)` pairs into pen_cnt_dev.
    pub fn pen_count_add(&self, bufs: &mut DecodeBuffers, pairs: &[(i32, i32)]) {
        let v = self.cfg.vocab_size;
        let total_chunks = (pairs.len() + PEN_ADD_CAP - 1) / PEN_ADD_CAP;
        for (ci, chunk) in pairs.chunks(PEN_ADD_CAP).enumerate() {
            let n = chunk.len();
            for (j, &(sl, tk)) in chunk.iter().enumerate() {
                bufs.pen_add_slots_host[j] = sl;
                bufs.pen_add_toks_host[j] = tk;
            }
            // Stream-ordered async H2D on `self.stream`: avoids NULL-stream `CU_CTX_SCHED_SPIN`
            // host blocking while preserving exact ordering before `pen_count_add_b`.
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    *bufs.pen_add_slots_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &bufs.pen_add_slots_host[..n],
                    self.stream.stream,
                ).expect("htod_async pen_add_slots");
                cudarc::driver::result::memcpy_htod_async(
                    *bufs.pen_add_toks_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &bufs.pen_add_toks_host[..n],
                    self.stream.stream,
                ).expect("htod_async pen_add_toks");
            }
            blaunch!(self, "pen_count_add_b", (((n + 255) / 256) as u32,1,1), (256,1,1), 0,
                (*bufs.pen_cnt_dev.device_ptr() as u64, *bufs.pen_add_slots_dev.device_ptr() as u64,
                 *bufs.pen_add_toks_dev.device_ptr() as u64, n as i32, v as i32));
            if ci + 1 < total_chunks { self.sync_stream(); } // next chunk reuses host+device staging
        }
    }

    pub fn new_decode_buffers(&self, max_batch: usize) -> DecodeBuffers {
        let rdim = self.cfg.rotary_dim;
        DecodeBuffers {
            pos_dev: self.dev.htod_sync_copy(&vec![0i32; max_batch]).unwrap(),
            tokens_dev: self.dev.htod_sync_copy(&vec![0i32; max_batch]).unwrap(),
            slot_ids_dev: self.dev.htod_sync_copy(&(0..max_batch as i32).collect::<Vec<_>>()).unwrap(),
            cos_dev: self.dev.alloc_zeros::<f32>(max_batch * rdim).unwrap(),
            sin_dev: self.dev.alloc_zeros::<f32>(max_batch * rdim).unwrap(),
            token_ids_dev: self.dev.alloc_zeros::<i32>(max_batch).unwrap(),
            // LOOPFIX: whole-output penalty state, htod zero-initialized (invariant 2).
            pen_cnt_dev: self.dev.htod_sync_copy(&vec![0u32; max_batch * self.cfg.vocab_size]).unwrap(),
            pen_pbits_dev: self.dev.htod_sync_copy(&vec![0u32; max_batch * pen_words_for(self.cfg.vocab_size)]).unwrap(),
            pen_add_slots_dev: self.dev.htod_sync_copy(&vec![-1i32; PEN_ADD_CAP]).unwrap(),
            pen_add_toks_dev: self.dev.htod_sync_copy(&vec![-1i32; PEN_ADD_CAP]).unwrap(),
            pen_add_slots_host: vec![-1i32; PEN_ADD_CAP],
            pen_add_toks_host: vec![-1i32; PEN_ADD_CAP],
            tokens_host: vec![0i32; max_batch],
            pos_host: vec![0i32; max_batch],
            slot_ids_host: (0..max_batch as i32).collect(),
            rep_pen_host: vec![1.0f32; max_batch],
            presence_host: vec![0.0f32; max_batch],
            frequency_host: vec![0.0f32; max_batch],
            temps_host: vec![1.0f32; max_batch],
            topk_host: vec![1i32; max_batch],
            topp_host: vec![1.0f32; max_batch],
            minp_host: vec![0.0f32; max_batch],
            seeds_host: vec![0u32; max_batch],
            seeds_key_host: vec![0u64; max_batch],
            pen_slots: max_batch,
            temps_dev: self.dev.htod_sync_copy(&vec![1.0f32; max_batch]).unwrap(),
            topk_dev: self.dev.htod_sync_copy(&vec![1i32; max_batch]).unwrap(),
            topp_dev: self.dev.htod_sync_copy(&vec![1.0f32; max_batch]).unwrap(),
            minp_dev: self.dev.htod_sync_copy(&vec![0.0f32; max_batch]).unwrap(),
            seeds_dev: self.dev.htod_sync_copy(&vec![0u32; max_batch]).unwrap(),
            rep_pen_dev: self.dev.htod_sync_copy(&vec![1.0f32; max_batch]).unwrap(),
            // Resident-loop keys: htod-initialized (0). alloc_zeros does NOT zero (AGENTS.md
            // invariant 2) and the graph head reads these before any dirty upload on the first step.
            seeds_key_dev: self.dev.htod_sync_copy(&vec![0u64; max_batch]).unwrap(),
            presence_dev: self.dev.htod_sync_copy(&vec![0.0f32; max_batch]).unwrap(),
            frequency_dev: self.dev.htod_sync_copy(&vec![0.0f32; max_batch]).unwrap(),
            // W2: schema-mask buffers. The words are initialized to ZERO, which would mean
            // "nothing allowed" if a flag were set — but the flags start at 0 (unconstrained) and
            // `mask_any` starts false, so the kernel is never launched from this state.
            mask_words_dev: self.dev.htod_sync_copy(&vec![0u32; mask_words_for(self.cfg.vocab_size) * max_batch]).unwrap(),
            mask_flags_dev: self.dev.htod_sync_copy(&vec![0i32; max_batch]).unwrap(),
            mask_any: false,
        }
    }

    /// W2: upload the per-lane DECODE masks in `batch_idx` order and arm/disarm the kernel.
    /// `flags[k] == 0` marks an unconstrained lane (its words are ignored by the kernel).
    pub fn upload_decode_masks(&self, bufs: &mut DecodeBuffers,
                               words: &[u32], flags: &[i32], active: bool) {
        if !active { bufs.mask_any = false; return; }
        // Active sub-batch `batch_idx.len()` may be `< max_batch` (the capacity of `mask_*_dev`),
        // so copy only the active prefix instead of asserting exact equality with `max_batch`.
        assert!(words.len() <= bufs.mask_words_dev.len(),
                "decode mask words overflow: {} > {}", words.len(), bufs.mask_words_dev.len());
        assert!(flags.len() <= bufs.mask_flags_dev.len(),
                "decode mask flags overflow: {} > {}", flags.len(), bufs.mask_flags_dev.len());
        unsafe {
            let words_dst = *bufs.mask_words_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_sync(words_dst, words)
                .expect("htod decode mask words");
            let flags_dst = *bufs.mask_flags_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_sync(flags_dst, flags)
                .expect("htod decode mask flags");
        }
        bufs.mask_any = true;
        // W2 diagnostic (one-shot): how restrictive is the first armed decode mask?
        if !MASK_DIAG_ON.load(std::sync::atomic::Ordering::Relaxed) {
            MASK_DIAG_ON.store(true, std::sync::atomic::Ordering::Relaxed);
            let allowed: u32 = words.iter().map(|w| w.count_ones()).sum();
            eprintln!("[schema] decode mask armed: lanes={} words={} allowed_tokens={} flags={:?}",
                      flags.len(), words.len(), allowed, &flags[..flags.len().min(4)]);
        }
    }

    /// W2: arm the per-POSITION verify mask (one slot per verify column, `MAX_VERIFY` max) and
    /// apply it to whatever verify runs next; `clear_verify_mask` disarms. `masks[j] = None`
    /// leaves position j unconstrained. Returns false when the scratch could not be allocated.
    pub fn set_verify_mask(&self, masks: &[Option<std::sync::Arc<Vec<u32>>>]) -> bool {
        use std::sync::atomic::Ordering;
        let words = mask_words_for(self.cfg.vocab_size);
        let n = masks.len().min(MAX_VERIFY);
        let mut w = vec![0u32; words * MAX_VERIFY];
        let mut f = vec![0i32; MAX_VERIFY];
        for j in 0..n {
            if let Some(m) = &masks[j] {
                let src: &Vec<u32> = m;
                let len = src.len().min(words);
                w[j * words..j * words + len].copy_from_slice(&src[..len]);
                f[j] = 1;
            }
        }
        unsafe {
            let words_dst = *self.vmask_words.device_ptr() as cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(words_dst, &w, self.stream.stream)
                .expect("htod vmask words");
            let flags_dst = *self.vmask_flags.device_ptr() as cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(flags_dst, &f, self.stream.stream)
                .expect("htod vmask flags");
        }
        self.vmask_words_ptr.store(*self.vmask_words.device_ptr(), Ordering::Relaxed);
        self.vmask_flags_ptr.store(*self.vmask_flags.device_ptr(), Ordering::Relaxed);
        if !VMASK_DIAG_ON.load(Ordering::Relaxed) {
            VMASK_DIAG_ON.store(true, Ordering::Relaxed);
            let allowed: u32 = w.iter().map(|x| x.count_ones()).sum();
            eprintln!("[schema] verify mask armed: positions={} words={} allowed_tokens_pos0={} flags={:?}",
                      n, words, w[..words].iter().map(|x| x.count_ones()).sum::<u32>(), &f[..n.min(4)]);
        }
        true
    }

    /// W2: disarm the verify mask (the kernel launch is skipped when the words pointer is 0).
    pub fn clear_verify_mask(&self) {
        self.vmask_words_ptr.store(0, std::sync::atomic::Ordering::Relaxed);
        self.vmask_flags_ptr.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// W2: the armed verify-mask device pointers, or None when no mask is set.
    #[inline]
    pub(super) fn verify_mask_ptrs(&self) -> Option<(u64, u64)> {
        let w = self.vmask_words_ptr.load(std::sync::atomic::Ordering::Relaxed);
        let f = self.vmask_flags_ptr.load(std::sync::atomic::Ordering::Relaxed);
        if w == 0 { None } else { Some((w, f)) }
    }

    /// W2: launch the vocabulary mask over a [vocab, B] logits column block (bf16).
    #[inline]
    fn launch_mask_bf16(&self, logits_ptr: u64, vocab: usize, b: usize) {
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let nw = mask_words_for(vocab);
            let gy = ((nw as u32) + 255) / 256;
            blaunch!(self, "logit_mask_b", (b as u32, gy, 1), (256,1,1), 0,
                (logits_ptr, mw, mf, vocab as i32, b as i32));
        }
    }

    /// W2: same for the fp32 (hy_v3) arm.
    #[inline]
    fn launch_mask_f32(&self, logits_ptr: u64, vocab: usize, b: usize) {
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let nw = mask_words_for(vocab);
            let gy = ((nw as u32) + 255) / 256;
            blaunch!(self, "logit_mask_f32_b", (b as u32, gy, 1), (256,1,1), 0,
                (logits_ptr, mw, mf, vocab as i32, b as i32));
        }
    }

    /// One fully device-side decode step using pre-computed RoPE tables and persistent buffers.
    /// Caller must write `tokens` and `pos` to bufs before calling.
    /// GPU-only decode step — writes to bufs.token_ids_dev. Fully graph-capturable (no host sync).
    pub fn forward_decode_gpu(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                          state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) {
        self.forward_decode_logits_and_select(pool, bufs, state, kv_stride, max_pc, batch, false);
    }

    /// Combined decode forward + penalty + selection using distributed vocab-parallel tail when eligible
    /// (skips full-vocab all-gather on TP=2..8; 100% CUDA-graph capturable, bit-exact).
    pub(super) fn forward_decode_logits_and_select(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                                   state: &mut BatchGpuState, kv_stride: usize,
                                                   max_pc: usize, batch: usize, sampling: bool) {
        if self.can_dist_vocab_tail(batch, self.cfg.lm_head_fp32, bufs.mask_any || f9_xhash_active()) {
            let cfg = &self.cfg;
            let h = cfg.hidden_size;
            let rdim = cfg.rotary_dim;
            let hidden = pool.get_bf16(cfg.resid_width() * batch);
            self.embed_gather_resid(pool, *hidden.device_ptr() as u64,
                                    *bufs.tokens_dev.device_ptr() as u64, batch);
            blaunch!(self, "gather_rope_b", grid(batch*rdim), (256,1,1), 0,
                (d(&bufs.cos_dev), d(&bufs.sin_dev),
                 d(&self.cos_table), d(&self.sin_table),
                 *bufs.pos_dev.device_ptr() as u64, rdim as i32, batch as i32));
            let out = self.forward_batch_dev(pool, hidden, &bufs.pos_dev, &bufs.cos_dev, &bufs.sin_dev,
                                             max_pc, state, *bufs.slot_ids_dev.device_ptr(), kv_stride, batch,
                                             *bufs.tokens_dev.device_ptr() as u64);
            let (local, v_off, v_local) = self.logits_batch_local_bf16(pool, &out, batch);
            pool.release_bf16(out, h * batch);
            self.pen_apply_local_decode(bufs, d(&local), v_off, v_local, batch);
            if sampling {
                self.dist_sample_bf16(bufs, d(&local), v_off, v_local, batch);
            } else {
                self.dist_argmax_bf16(*bufs.token_ids_dev.device_ptr() as u64, d(&local), v_off, v_local, batch);
            }
            pool.release_bf16(local, v_local * batch);
            return;
        }
        let logits = self.forward_decode_logits(pool, bufs, state, kv_stride, max_pc, batch);
        self.forward_decode_select(pool, bufs, logits, batch, sampling);
    }

    /// Device-resident token loop (EXPERT_DEVICE_ARGMAX_LOOP_RESPONSE): is it enabled?
    /// CLI `--device-loop=on|off` rides TpConfig to the node (which installs [device-loop]
    /// from the shipped config before load); the env var is the node-side + bench override.
    /// Default OFF until the token-identity A/B + full gate chain pass; then flip to ON.
    pub(crate) fn device_loop_on() -> bool {
        static D: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            if let Ok(v) = crate::opts::var(crate::opt!("device-loop")) {
                return matches!(v.as_str(), "1" | "on" | "true");
            }
            crate::tp::tp_config().map(|c| c.device_loop).unwrap_or(false)
        });
        *D
    }

    /// The serving decode sequence WITH the device-resident token loop: the four bookkeeping
    /// kernels around the two forward halves. A clean step runs entirely on the GPU:
    ///   ids_advance -> logits -> penalty_window -> select -> ring_push (+ seed_advance for
    ///   sampling), then the host reads back [batch] i32 only.
    /// The new kernels are pool-free persistent-buffer launches (capture-safe); the selection
    /// and penalty-application kernels are byte-identical, so the token stream is identical to
    /// the host-bookkeeping path — the dirty-upload logic in batched_decode keeps the ring/keys
    /// current across admissions/finishes/MTP steps/param changes.
    pub fn decode_step_resident(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                state: &mut BatchGpuState, kv_stride: usize, max_pc: usize,
                                batch: usize, sampling: bool) {
        // 1. graph head: last step's selected id becomes this step's embed input; pos advances.
        blaunch!(self, "ids_advance_b", (1,1,1), (batch as u32,1,1), 0,
            (*bufs.tokens_dev.device_ptr() as u64, *bufs.token_ids_dev.device_ptr() as u64,
             *bufs.pos_dev.device_ptr() as u64, batch as i32));
        // 2 & 3. embed .. logits + penalty + selection (distributed vocab-parallel tail when eligible).
        self.forward_decode_logits_and_select(pool, bufs, state, kv_stride, max_pc, batch, sampling);
        // 4. epilogue: advance the sample seed keys once.
        if sampling {
            blaunch!(self, "seed_advance_b", (1,1,1), (batch as u32,1,1), 0,
                (*bufs.seeds_dev.device_ptr() as u64, *bufs.seeds_key_dev.device_ptr() as u64,
                 batch as i32));
        }
    }

    /// Graph-capturable half 1: embed -> rope -> forward_batch_dev (64 layers, TP all-reduces
    /// inside) -> LM-head logits. Returns the logits buffer UNRELEASED — the select half owns it.
    pub fn forward_decode_logits(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                          state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) -> DecodeLogits {
        if f9_xhash_active() { f9_x_new_call(); F9X_ATTN.with(|c| c.set(usize::MAX)); }
        // Caller must sync NULL stream before calling (after htod copies into bufs, incl. per-lane
        // rep/presence/frequency in bufs). Fully graph-capturable (no host sync).
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let rdim = cfg.rotary_dim;
        let v = cfg.vocab_size;

        let hidden = pool.get_bf16(cfg.resid_width() * batch);
        self.embed_gather_resid(pool, *hidden.device_ptr() as u64,
                          *bufs.tokens_dev.device_ptr() as u64, batch);
        blaunch!(self, "gather_rope_b", grid(batch*rdim), (256,1,1), 0,
            (d(&bufs.cos_dev), d(&bufs.sin_dev),
             d(&self.cos_table), d(&self.sin_table),
             *bufs.pos_dev.device_ptr() as u64, rdim as i32, batch as i32));
        let out = self.forward_batch_dev(pool, hidden, &bufs.pos_dev, &bufs.cos_dev, &bufs.sin_dev,
                                         max_pc, state, *bufs.slot_ids_dev.device_ptr(), kv_stride, batch,
                                         *bufs.tokens_dev.device_ptr() as u64);
        if f9_xhash_active() && batch <= 8 {
            let host = self.dev.dtoh_sync_copy(&out).unwrap_or_default();
            let mut hs = Vec::with_capacity(batch);
            for c in 0..batch {
                let mut hv: u64 = 0xcbf29ce484222325;
                for i in 0..h { let b = host.get(c * h + i).map(|v| v.to_bits()).unwrap_or(0); hv ^= b as u64; hv = hv.wrapping_mul(0x100000001b3); }
                hs.push(hv);
            }
            F9XHASH.lock().unwrap().push((0u8, F9X_CUR.with(|c| c.get()), usize::MAX, hs));
        }
        if cfg.lm_head_fp32 {
            // hy_v3: fp32 logits end-to-end (gemm_binv_f32_b + the f32 penalty/argmax twins).
            let logits = self.logits_batch_f32(pool, &out, batch);
            pool.release_bf16(out, h * batch);
            return DecodeLogits::F32(logits);
        }
        let logits = self.logits_batch(pool, &out, batch);
        // Cross-chain probe capture: the RAW (pre-penalty) logits.
        if xchain_active() { xchain_capture(|c| c.logits = {
            // capture-safe (R9): during graph capture the dtoh is illegal — record empty, don't panic
            match self.dev.dtoh_sync_copy(&logits) {
                Ok(mut lh) => { lh.truncate(v * batch); lh.iter().map(|b| half::bf16::to_f32(*b)).collect() }
                Err(_) => Vec::new(),
            }
        }); }
        pool.release_bf16(out, h * batch);
        DecodeLogits::Bf16(logits)
    }

    /// Graph-capturable half 2: rep_penalty + selection (argmax greedy | sample_b stochastic)
    /// over the logits from `forward_decode_logits`. Consumes (releases) the logits buffer.
    /// `sampling` selects sample_*_b (with the greedy arm inside) vs argmax_*_b — the serving
    /// route is unchanged: mixed batches ride the sample path exactly as before.
    pub fn forward_decode_select(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                 logits: DecodeLogits, batch: usize, sampling: bool) {
        let cfg = &self.cfg;
        let v = cfg.vocab_size;
        let nthr = 256u32;
        let smem = ((2 * 64usize + 2 * nthr as usize) * 4) as u32;
        match logits {
            DecodeLogits::F32(logits) => {
                self.pen_apply_decode(bufs, d(&logits), true, batch);
                // W2: JSON-schema mask — applied to the logits column AFTER the penalties and
                // BEFORE selection, so every downstream reduction sees the same fixed order it
                // always did (allowed entries stay byte-identical).
                if bufs.mask_any {
                    let gy = ((mask_words_for(v) as u32) + 255) / 256;
                    blaunch!(self, "logit_mask_f32_b", (batch as u32, gy, 1), (256,1,1), 0,
                        (d(&logits), *bufs.mask_words_dev.device_ptr() as u64,
                         *bufs.mask_flags_dev.device_ptr() as u64, v as i32, batch as i32));
                }
                lp_capture::lp_capture_store_f32(&self.dev, &logits, v * batch);
                if sampling {
                    blaunch!(self, "sample_f32_b", (batch as u32,1,1), (nthr,1,1), smem,
                        (*bufs.token_ids_dev.device_ptr() as u64, d(&logits),
                         *bufs.temps_dev.device_ptr() as u64, *bufs.topk_dev.device_ptr() as u64,
                         *bufs.topp_dev.device_ptr() as u64, *bufs.minp_dev.device_ptr() as u64,
                         *bufs.seeds_dev.device_ptr() as u64,
                         v as i32, batch as i32));
                } else {
                    let block = 1024u32;
                    blaunch!(self, "argmax_f32_b", (batch as u32, 1, 1), (block, 1, 1), (block as u32 * 8),
                        (*bufs.token_ids_dev.device_ptr() as u64, d(&logits), v as i32, batch as i32));
                }
                pool.release(logits, v * batch);
            }
            DecodeLogits::Bf16(logits) => {
                self.pen_apply_decode(bufs, d(&logits), false, batch);
                // W2: JSON-schema mask — applied to the logits column AFTER the penalties and
                // BEFORE selection, so every downstream reduction sees the same fixed order it
                // always did (allowed entries stay byte-identical).
                if bufs.mask_any {
                    let gy = ((mask_words_for(v) as u32) + 255) / 256;
                    blaunch!(self, "logit_mask_b", (batch as u32, gy, 1), (256,1,1), 0,
                        (d(&logits), *bufs.mask_words_dev.device_ptr() as u64,
                         *bufs.mask_flags_dev.device_ptr() as u64, v as i32, batch as i32));
                }
                lp_capture::lp_capture_store_bf16(&self.dev, &logits, v * batch);
                if sampling {
                    blaunch!(self, "sample_b", (batch as u32,1,1), (nthr,1,1), smem,
                        (*bufs.token_ids_dev.device_ptr() as u64, d(&logits),
                         *bufs.temps_dev.device_ptr() as u64, *bufs.topk_dev.device_ptr() as u64,
                         *bufs.topp_dev.device_ptr() as u64, *bufs.minp_dev.device_ptr() as u64,
                         *bufs.seeds_dev.device_ptr() as u64,
                         v as i32, batch as i32));
                } else {
                    let block = 1024u32;
                    blaunch!(self, "argmax_b", (batch as u32, 1, 1), (block, 1, 1), (block as u32 * 8),
                        (*bufs.token_ids_dev.device_ptr() as u64, d(&logits), v as i32, batch as i32));
                }
                pool.release_bf16(logits, v * batch);
            }
        }
    }

    /// Full decode step: GPU forward + readback. Non-graph path.
    pub fn forward_decode(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                          state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) -> Vec<u32> {
        if Self::device_loop_on() {
            self.decode_step_resident(pool, bufs, state, kv_stride, max_pc, batch, false);
        } else {
            self.forward_decode_gpu(pool, bufs, state, kv_stride, max_pc, batch);
        }
        self.sync_stream();
        self.dev.dtoh_sync_copy(&bufs.token_ids_dev).unwrap()
            .into_iter().take(batch).map(|x| x as u32).collect()
    }

    /// `forward_decode` without the device-resident loop: the batch scheduler's non-resident path (schema and
    /// decode-logprobs batches under `--device-loop on`) uploads the CURRENT token and position, which the resident
    /// head (`ids_advance_b`) would overwrite and advance a second time. Identical to `forward_decode` with the loop off.
    pub fn forward_decode_eager(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) -> Vec<u32> {
        self.forward_decode_gpu(pool, bufs, state, kv_stride, max_pc, batch);
        self.sync_stream();
        self.dev.dtoh_sync_copy(&bufs.token_ids_dev).unwrap()
            .into_iter().take(batch).map(|x| x as u32).collect()
    }

    /// `forward_decode_sample_gpu` without the device-resident loop (see `forward_decode_eager`).
    pub fn forward_decode_sample_gpu_eager(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                           state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) -> Vec<u32> {
        self.decode_sample_gpu_core(pool, bufs, state, kv_stride, max_pc, batch);
        self.sync_stream();
        let ids: Vec<i32> = self.dev.dtoh_sync_copy(&bufs.token_ids_dev).unwrap();
        ids.into_iter().take(batch).map(|x| x as u32).collect()
    }

    /// Decode with CPU sampling (for non-greedy requests). Reads logits to host,
    /// applies temperature + top_k + min_p + top_p, samples per-lane.
    pub fn forward_decode_sample(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                 state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize,
                                 temps: &[f32], top_ks: &[usize], top_ps: &[f32], min_ps: &[f32]) -> Vec<u32> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let rdim = cfg.rotary_dim;
        let v = cfg.vocab_size;

        // Forward pass (same as forward_decode_gpu but without argmax)
        let hidden = pool.get_bf16(cfg.resid_width() * batch);
        self.embed_gather_resid(pool, *hidden.device_ptr() as u64,
                          *bufs.tokens_dev.device_ptr() as u64, batch);
        blaunch!(self, "gather_rope_b", grid(batch*rdim), (256,1,1), 0,
            (d(&bufs.cos_dev), d(&bufs.sin_dev),
             d(&self.cos_table), d(&self.sin_table),
             *bufs.pos_dev.device_ptr() as u64, rdim as i32, batch as i32));
        let out = self.forward_batch_dev(pool, hidden, &bufs.pos_dev, &bufs.cos_dev, &bufs.sin_dev,
                                         max_pc, state, *bufs.slot_ids_dev.device_ptr(), kv_stride, batch,
                                         *bufs.tokens_dev.device_ptr() as u64);
        if cfg.lm_head_fp32 {
            // hy_v3: fp32 logits, penalized on-GPU, read to host UNROUNDED (the f32 twin kernels).
            let logits = self.logits_batch_f32(pool, &out, batch);
            pool.release_bf16(out, h * batch);
            self.pen_apply_decode(bufs, d(&logits), true, batch);
            self.sync_stream();
            let lh: Vec<f32> = self.dev.dtoh_sync_copy(&logits).unwrap();
            pool.release(logits, v * batch);
            lp_capture::lp_capture_store_host(|| lh[..v * batch].to_vec());
            return (0..batch).map(|i| {
                crate::sampler::sample_with_min_p(&lh[i*v..(i+1)*v], temps[i], top_ks[i], top_ps[i], min_ps[i])
            }).collect();
        }
        let logits = self.logits_batch(pool, &out, batch);
        pool.release_bf16(out, h * batch);
        self.pen_apply_decode(bufs, d(&logits), false, batch);

        // Read logits to host and sample per-lane
        self.sync_stream();
        let lh: Vec<half::bf16> = self.dev.dtoh_sync_copy(&logits).unwrap();
        pool.release_bf16(logits, v * batch);
        lp_capture::lp_capture_store_host(|| lh[..v * batch].iter().map(|x| x.to_f32()).collect());

        (0..batch).map(|i| {
            let col: Vec<f32> = lh[i*v..(i+1)*v].iter().map(|x| half::bf16::to_f32(*x)).collect();
            crate::sampler::sample_with_min_p(&col, temps[i], top_ks[i], top_ps[i], min_ps[i])
        }).collect()
    }

    /// Decode + on-GPU sampling. Assumes the caller has already htod'd tokens/pos/penalty
    /// (rep_pen/presence/frequency) AND the sampling params (temps/topk/topp/seeds) into `bufs`
    /// and synced the NULL stream. Non-graph path: runs the core, syncs, reads back token ids.
    pub fn forward_decode_sample_gpu(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                                  state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) -> Vec<u32> {
        if Self::device_loop_on() {
            self.decode_step_resident(pool, bufs, state, kv_stride, max_pc, batch, true);
        } else {
            self.decode_sample_gpu_core(pool, bufs, state, kv_stride, max_pc, batch);
        }
        self.sync_stream();
        let ids: Vec<i32> = self.dev.dtoh_sync_copy(&bufs.token_ids_dev).unwrap();
        ids.into_iter().take(batch).map(|x| x as u32).collect()
    }

    /// Pure-GPU decode + sample kernel sequence (embed → rope → forward → logits → rep_penalty →
    /// sample_b; the f32 twins rep_penalty_f32_b/sample_f32_b when `cfg.lm_head_fp32`, hy_v3).
    /// Reads every input from persistent `bufs` and writes `bufs.token_ids_dev`. No host
    /// sync, so it is CUDA-graph capturable. Caller must htod all inputs first.
    pub(super) fn decode_sample_gpu_core(&self, pool: &mut Pool, bufs: &mut DecodeBuffers,
                              state: &mut BatchGpuState, kv_stride: usize, max_pc: usize, batch: usize) {
        self.forward_decode_logits_and_select(pool, bufs, state, kv_stride, max_pc, batch, true);
    }
}
