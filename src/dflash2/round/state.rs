//! `Df2Round` state: tap-sink attach and staging sync, TP all-reduce helper, ring bookkeeping, reset / rewind and probes.
//! Siblings: `inject.rs` writes the ring this tracks; `mod.rs` has the map.

use super::*;

impl Df2Round {
    /// Attach the TRUNK's tap sink as this round's fc input (the capture staging is then read
    /// directly by [`inject_dev`] — no intermediate copy).
    pub fn attach_sink(&mut self, sink: &Arc<Df2TapSink>) {
        // S5F3 fix: cudarc's CudaSlice::clone() is a DEEP copy (try_clone = fresh alloc +
        // dtod), NOT a shared handle. Cloning here snapshot the sink's then-zeroed buffer and
        // the trunk's live captures never reached the round: every inject consumed ZERO taps.
        // Keep the Arc; the serving lanes call `sync_staging_from_sink` before each inject.
        self.sink = Some(sink.clone());
    }

    /// S5F3: copy the attached sink's LIVE staging (the trunk's capture columns [0..8)) into
    /// the round's own staging, stream-ordered on the round's stream. The caller must have
    /// synced the trunk's capture first (the lane calls this after the verify returns).
    /// No-op when no sink is attached (the probe's upload_chunk path writes self.staging).
    pub fn sync_staging_from_sink(&mut self) -> Result<()> {
        if let Some(sink) = &self.sink {
            use cudarc::driver::sys;
            let cp = sys::CUDA_MEMCPY2D {
                srcXInBytes: 0, srcY: 0,
                srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                srcHost: std::ptr::null(), srcDevice: *sink.staging.device_ptr() as u64,
                srcArray: std::ptr::null_mut(), srcPitch: tap_concat_dim() * 2,
                dstXInBytes: 0, dstY: 0,
                dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                dstHost: std::ptr::null_mut(), dstDevice: *self.staging.device_ptr() as u64,
                dstArray: std::ptr::null_mut(), dstPitch: tap_concat_dim() * 2,
                WidthInBytes: tap_concat_dim() * 2, Height: block(),
            };
            unsafe {
                let r = sys::cuMemcpy2DAsync_v2(&cp, self.stream.stream);
                if r != sys::CUresult::CUDA_SUCCESS {
                    anyhow::bail!("df2 sync staging D2D failed: {r:?}");
                }
            }
            self.dsync()?;
        }
        Ok(())
    }

    pub fn nprev(&self) -> usize { self.nprev }

    /// P2: the rank-local kv-head count (NUM_KV_HEADS / world when sharded).
    pub fn nkv(&self) -> usize { self.nkv_l }

    /// P2 — world>2 all-reduce of a bf16 buffer ON THE ROUND'S STREAM: the faithful mirror of
    /// `GpuModel::tp_all_reduce_bf16`'s world>2 branch — one-shot (P3-1 predicate permitting)
    /// or the recursive-doubling tree (K1 `tp_gate_copy_signal` + K2 `tp_wait_add{,_g}`, fp32
    /// accumulate in the persistent scratch, ONE bf16 rounding per chunk via `f32tobf16`, the
    /// canonical fold that keeps the sum bitwise rank-identical). The round's payloads
    /// ([5120×8] bf16 = 80 KB) always fit a single chunk (slot ~1 MB). Launched inside
    /// `layer_forward`, so the sites capture into the round's CUDA graph exactly like the
    /// trunk's verify-graph ARs; the device-side epoch counter (not a kernel arg) advances
    /// identically on every rank — SPMD by construction.
    pub(super) fn tp_ar_bf16(&self, ptr: u64, n: usize) {
        let Some(ar) = &self.ar else { panic!("df2 tp_ar_bf16: no AR ctx (unsharded round)") };
        debug_assert!(ar.world >= 2, "df2 round shard engages only at world >= 2");
        if let Some(fab) = &ar.fabric {
            let chunk = (fab.graph_safe_floats_b16() & !7).max(8);
            let mut off = 0usize;
            while off < n {
                let c = (n - off).min(chunk);
                let bp = ptr + (off * 2) as u64;
                if c % 8 == 0 && fab.all_reduce_bf16_io_raw(self.stream.stream, &self.stream, bp, c)
                    .expect("df2 velo-fabric native bf16_io all-reduce")
                {
                    off += c;
                    continue;
                }
                let sp = ar.f32_scratch;
                let c_fb = c.min(((crate::tp::TP_SLOT_BYTES - 64) & !7) / 4);
                klaunch!(self, "bf16tof32", grid(c_fb), (256, 1, 1), 0, (sp, bp, c_fb as i32));
                fab.all_reduce_raw_b16(self.stream.stream, &self.stream, sp, c_fb, None)
                    .expect("df2 velo-fabric bf16 all-reduce");
                klaunch!(self, "f32tobf16", grid(c_fb), (256, 1, 1), 0, (bp, sp, c_fb as i32));
                off += c_fb;
            }
            return;
        }
        if ar.oneshot && n * 2 <= ar.payload_bytes.max(1) {
            klaunch!(self, "tp_gate_copy_signal", (1u32, 1, 1), (1024, 1, 1), 0,
                (ar.ctx_dptr, ptr, (n * 2) as u32));
            klaunch!(self, "tp_wait_add_4way", (1u32, 1, 1), (1024, 1, 1), 0,
                (ar.ctx_dptr, ptr, ptr, n as i32, 0i32));
            return;
        }
        let sp = ar.f32_scratch;
        let rounds = ar.world.trailing_zeros() as usize;   // log2(world); world>2 ⇒ ≥2
        let chunk = ((crate::tp::TP_SLOT_BYTES - 64) & !7) / 4;   // fp32 elems per ring slot
        let k2: &str = if ar.k2_gpu_recv { "tp_wait_add_g" } else { "tp_wait_add" };
        let mut off = 0usize;
        while off < n {
            let c = (n - off).min(chunk);
            let bp = ptr + (off * 2) as u64;   // bf16 partial source (round-0 K1 input)
            klaunch!(self, "tp_gate_copy_signal", (1u32, 1, 1), (1024, 1, 1), 0,
                (ar.ctx_dptr, bp, (c * 2) as u32));
            klaunch!(self, k2, (1u32, 1, 1), (1024, 1, 1), 0,
                (ar.ctx_dptr, sp, bp, c as i32, 3i32));
            for _ in 1..rounds {
                klaunch!(self, "tp_gate_copy_signal", (1u32, 1, 1), (1024, 1, 1), 0,
                    (ar.ctx_dptr, sp, (c * 4) as u32));
                klaunch!(self, k2, (1u32, 1, 1), (1024, 1, 1), 0,
                    (ar.ctx_dptr, sp, sp, c as i32, 2i32));
            }
            // Round this chunk's fp32 sum to bf16 ONCE (the single rounding boundary).
            klaunch!(self, "f32tobf16", grid(c), (256, 1, 1), 0, (bp, sp, c as i32));
            off += c;
        }
    }

    /// The drafter's ring-KV allocation ranges (ptr, bytes) per layer — the S5F no-alias probe
    /// asserts these never intersect the trunk's KV-cache ranges (the drafter's ring is
    /// drafter-private; an overlap would corrupt trunk KV on write).
    pub fn ring_kv_ptr_ranges(&self) -> Vec<(u64, u64)> {
        let bytes = self.nkv_l * ring_stride() * head_dim() * 2;
        (0..n_layers()).flat_map(|li| {
            [(d(&self.k_ring[li]), bytes as u64), (d(&self.v_ring[li]), bytes as u64)]
        }).collect()
    }

    /// Gather ONLY the block input (anchor + 7×MASK) from the trunk's embed — the probe's
    /// embed gate, isolated from the layer stack.
    pub fn embed_probe(&mut self, anchor: u32) -> Result<Vec<f32>> {
        let toks: Vec<i32> = [anchor as i32].iter().copied()
            .chain(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1)).collect();
        self.dev.htod_sync_copy_into(&toks, &mut self.toks_blk)?;
        self.embed_gather();
        self.dev.synchronize()?;
        let h: Vec<bf16> = self.dev.dtoh_sync_copy(&self.blk.h)?;
        Ok(h.iter().map(|x| x.to_f32()).collect())
    }

    /// DFLASH2-GEN (mask sub-item): one-boot measurement of the trunk's QUANTIZED mask row
    /// vs the artifact's shipped BF16 copy (`mask_embedding.safetensors` — an exact copy of
    /// the target's pre-quant row). The incoai card documents the failure class: the row's
    /// values are ~1e-6-scale and a format that zeroes tiny block scales destroys it, halving
    /// acceptance. Our own NVFP4 pack has two-level scales and *should* survive, but that is
    /// a measurement, not an assumption: this runs the SERVED gather path (the borrowed
    /// embed's dequant) once for the mask token and reports rel-L2 / max-abs. Verdict bands:
    /// rel-L2 <= 0.05 healthy (normal NVFP4 quant noise); 0.05..0.25 elevated (logged, no
    /// action); > 0.25 DAMAGED — surfaced loudly as an owner decision with this receipt
    /// (the fix is reading this override file into the round, per the findings doc).
    pub(super) fn mask_row_check(&mut self, dir: &str) {
        use safetensors::SafeTensors;
        if self.embed.is_none() {
            return; // no borrowed embed (e.g. the GPTQ calibration load) — nothing to measure.
        }
        let p = std::path::Path::new(dir).join("mask_embedding.safetensors");
        let buf = match std::fs::read(&p) {
            Ok(b) => b,
            Err(_) => return, // artifact ships no override copy — nothing to compare against.
        };
        let st = match SafeTensors::deserialize(&buf) {
            Ok(s) => s,
            Err(e) => {
                crate::reprintln!("[df2] mask row: unreadable {} — {e}", p.display());
                return;
            }
        };
        let Some(name) = st.names().first().map(|s| s.to_string()) else { return };
        let Ok(view) = st.tensor(&name) else { return };
        let h = hidden();
        if view.dtype() != safetensors::Dtype::BF16 || view.shape() != [h] {
            crate::reprintln!(
                "[df2] mask row: override {name} dtype {:?} shape {:?} != BF16 [{h},] — ignored",
                view.dtype(), view.shape());
            return;
        }
        let ref_row: Vec<f32> = view.data()
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let gathered = match self.embed_probe(crate::dflash2::mask_token_id()) {
            Ok(v) => v,
            Err(e) => {
                crate::reprintln!("[df2] mask row: gather probe failed — {e:#}");
                return;
            }
        };
        // Row 0 of the probe block IS the mask row exactly as serving gathers it.
        let g = &gathered[..h];
        let mut num = 0f64;
        let mut den = 0f64;
        let mut mx = 0f64;
        for i in 0..h {
            let d = (g[i] - ref_row[i]) as f64;
            num += d * d;
            den += (ref_row[i] as f64) * (ref_row[i] as f64);
            mx = mx.max(d.abs());
        }
        let rel = if den > 0.0 { (num / den).sqrt() } else { f64::INFINITY };
        let verdict = if rel > 0.25 {
            "DAMAGED — see the override line below for whether the artifact's BF16 copy serves"
        } else if rel > 0.05 {
            "elevated (logged; within quant-noise-plus; no action)"
        } else {
            "healthy (normal quant noise)"
        };
        crate::reprintln!(
            "[df2] mask row {}: rel-L2 {rel:.4} max-abs {mx:.5} vs {name} in mask_embedding.safetensors — {verdict}",
            crate::dflash2::mask_token_id());
        if rel > 0.25 && !crate::dflash2::mask_override() {
            crate::reprintln!(
                "[df2] mask row OVERRIDE suppressed by --df2-mask-override off — the DAMAGED \
                 quantized row serves MASK positions (the measured A/B arm)");
            return;
        }
        if rel > 0.25 {
            // DFLASH2-GEN: the row is destroyed by quantization — read the artifact's exact
            // BF16 copy into the round (the sanctioned fix): every block's MASK rows embed
            // the copy instead of the trunk's quantized row. One-time staging; the broadcast
            // rides embed_gather (graph-stable: staged at load, before any capture).
            let ovr_bf: Vec<bf16> = ref_row.iter().map(|&x| bf16::from_f32(x)).collect();
            let toks: Vec<i32> = vec![0i32; block() - 1];
            if let (Ok(t), Ok(r)) = (self.dev.htod_sync_copy(&toks),
                                     self.dev.htod_sync_copy(&ovr_bf)) {
                self.mask_ovr_toks = Some(t);
                self.mask_ovr_row = Some(r);
                crate::metrics::df2_mask_override(true);
                crate::reprintln!(
                    "[df2] mask row OVERRIDE engaged: the block's MASK rows now embed the artifact's exact BF16 copy");
            } else {
                crate::reprintln!(
                    "[df2] mask row OVERRIDE staging FAILED — serving continues with the damaged quantized row");
            }
        }
    }

    /// Embed `n_cols` token ids from `toks_ptr` (`[n_cols]` i32) into `dst_ptr` (`[hidden, n_cols]` bf16).
    /// When `mask_start < n_cols` and the quantized mask row override is active, overwrites rows
    /// `mask_start..n_cols` with the artifact's exact BF16 mask embedding (`mask_start = 1` for
    /// Pass-1 `[anchor, MASK..]`, `mask_start = 2` for Pass-2 `[anchor, B1, MASK, MASK]`,
    /// `mask_start = n_cols` to skip mask override such as `carry_emb`).
    pub(super) fn embed_gather_into_n(&self, dst_ptr: u64, toks_ptr: u64, n_cols: usize, mask_start: usize) {
        let gather_w = self.narrow.as_ref().map_or(hidden(), |_| trunk_hidden());
        let gather_dst = self.narrow.as_ref().map_or(dst_ptr, |ns| d(&ns.emb_trunk_scratch));
        match self.embed.expect("embed ptrs") {
            BorrowedW::TwoStage { .. } | BorrowedW::ShortlistNvfp4 { .. } => {
                // df2_borrow only ever wraps the HEAD in TwoStage/ShortlistNvfp4; never embed.
                panic!("TwoStage/ShortlistNvfp4 borrow on the embed (contract violation)");
            }
            BorrowedW::Fp8 { .. } => {
                panic!("Fp8 borrow on the embed (contract violation)");
            }
            BorrowedW::Nvfp4(p) => {
                klaunch!(self, "embed_gather_fp4_tiled_b", grid(gather_w * n_cols), (256, 1, 1), 0,
                    (gather_dst, p.qweight, p.scales, p.gs, toks_ptr, gather_w as i32, n_cols as i32));
            }
            BorrowedW::Bf16 { ptr } => {
                klaunch!(self, "embed_gather_b", grid(gather_w * n_cols), (256, 1, 1), 0,
                    (gather_dst, ptr, toks_ptr, gather_w as i32, n_cols as i32));
            }
        }
        if let Some(ns) = &self.narrow {
            // NarrowSpec: project borrowed trunk embeddings [trunk_hidden, n_cols] -> [hidden, n_cols].
            self.gemm_dsp_ptr_n(dst_ptr, &ns.embed_proj, gather_dst, hidden(), trunk_hidden(), n_cols);
        }
        if mask_start < n_cols {
            if let (Some(row), Some(toks)) = (&self.mask_ovr_row, &self.mask_ovr_toks) {
                let rows = n_cols - mask_start;
                let row_off = (std::mem::size_of::<bf16>() * hidden() * mask_start) as u64;
                klaunch!(self, "embed_gather_b", grid(hidden() * rows), (256, 1, 1), 0,
                    (dst_ptr + row_off, d(row), d(toks), hidden() as i32, rows as i32));
            }
        }
    }

    /// Embed token ids from `toks_ptr` (`[block()]` i32) into `dst_ptr` (`[hidden, block()]` bf16).
    pub(super) fn embed_gather_into(&self, dst_ptr: u64, toks_ptr: u64, apply_mask_ovr: bool) {
        let mask_start = if apply_mask_ovr { 1 } else { block() };
        self.embed_gather_into_n(dst_ptr, toks_ptr, block(), mask_start);
    }

    /// Embed the block input `toks_blk` from the TRUNK's embed, dispatching on the borrowed
    /// dtype: NVFP4 (the MMA-repacked serving embed) or BF16 (the plain-BF16 trunk class).
    pub(super) fn embed_gather(&self) {
        self.embed_gather_into(d(&self.blk.h), d(&self.toks_blk), true);
    }

    /// True if this loaded round is a Qwen4 DWarp-v1 artifact (`qwen4-dwarp-v1`).
    pub fn is_dwarp_v1(&self) -> bool {
        self.dwarp.is_some()
    }

    /// True if Dual-Block `B=8` CUDA graphs were captured on a `block() >= 16` DWarp round.
    pub fn has_dual_b8(&self) -> bool {
        self.round_graph_sample_b8.is_some() || self.round_graph_b8.is_some()
    }

    /// True if Real Pass-2 `B=4` Pivot-Tree Branch-B CUDA graphs were captured.
    pub fn has_pass2_b4(&self) -> bool {
        self.round_graph_b4_sample.is_some() && self.round_graph_b4_greedy.is_some()
    }

    /// Wave 4A: True if tiny `B=4` Pass-1 packed draft CUDA graphs were captured (for `c=4` `m_cap=4`).
    pub fn has_packed_b4(&self) -> bool {
        self.round_graph_sample_b4_packed.is_some() && self.round_graph_b4_packed.is_some()
    }

    /// Raw CUDA stream handle for zero-host-stall cross-stream event ordering with `GpuModel`.
    #[inline]
    pub fn stream_raw(&self) -> cudarc::driver::sys::CUstream {
        self.stream.stream
    }

    /// True iff Carry-Over Draft Edit is enabled AND at least one slot in `1..eff_block` carries a token.
    pub fn has_active_carry(&self, eff_block: usize) -> bool {
        if !crate::dflash2::dwarp_edit_enabled() {
            return false;
        }
        self.dwarp.as_ref().is_some_and(|dw| {
            dw.host_is_carry.iter().skip(1).take(eff_block.saturating_sub(1)).any(|&c| c == 1)
        })
    }

    /// Read back the first `eff_l` per-slot calibrated Leviathan confidence probabilities computed
    /// by `dwarp_conf_head_b` during the most recent draft round. Returns `None` on stock DFlash2.
    pub fn dwarp_conf_probs_n(&self, eff_l: usize) -> Option<Vec<f32>> {
        let dw = self.dwarp.as_ref()?;
        self.dev.dtoh_sync_copy(&dw.conf_probs).ok().map(|v| v[..eff_l.min(v.len())].to_vec())
    }

    /// Read back the per-slot calibrated Leviathan confidence probabilities `[levels()]` computed
    /// by `dwarp_conf_head_b` during the most recent draft round (60 B D2H). Returns `None` on
    /// stock DFlash2 artifacts.
    pub fn dwarp_conf_probs(&self) -> Option<Vec<f32>> {
        self.dwarp_conf_probs_n(levels())
    }

    /// Configure per-step DWarp-v1 sampler conditioning (`temp`, `top_p`) and Carry-Over Draft
    /// Edit tail tokens (`carry_tail` populates slots `1..=carry_tail.len()`). No-op for stock DFlash2.
    /// `(temp, top_p)` is host-cached so steady-state rounds at fixed temperature incur zero extra H2D!
    pub fn set_dwarp_cond(&mut self, temp: f32, top_p: f32, carry_tail: &[u32]) {
        let Some(dw) = self.dwarp.as_mut() else { return };
        if dw.encode_sampler_host(temp, top_p) {
            // Stream-ordered async H2D on `self.stream`: avoids NULL-stream host-spin blocking
            // under CU_CTX_SCHED_SPIN when mixed-temperature batches change sampler conditioning.
            // `dw.host_s16` and `dw.host_samp_h` are persistent fields on `DwarpDev`.
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    *dw.s16.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &dw.host_s16,
                    self.stream.stream,
                ).expect("dwarp htod_async s16");
                cudarc::driver::result::memcpy_htod_async(
                    *dw.samp_h.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &dw.host_samp_h,
                    self.stream.stream,
                ).expect("dwarp htod_async samp_h");
            }
        }
        dw.host_carry_toks.fill(0);
        dw.host_is_carry.fill(0);
        if crate::dflash2::dwarp_edit_enabled() && !carry_tail.is_empty() {
            let max_slots = block().saturating_sub(1);
            let cl = carry_tail.len().min(max_slots);
            for j in 0..cl {
                dw.host_carry_toks[1 + j] = carry_tail[j] as i32;
                dw.host_is_carry[1 + j] = 1;
            }
        }
    }

    /// Milestone 5 (Item #8): Register the trunk's last FullAttention layer QSA selection buffers
    /// (`sel`, `pos_sel`) for `DFly2` selected-KV sharing on `qwen4-dwarp-v3` artifacts.
    pub fn set_dfly2_qsa_sel(&mut self, sel_ptr: u64, pos_ptr: u64) {
        if crate::dflash2::dwarp_dfly2_enabled() {
            self.dfly2_qsa_sel_ptr = sel_ptr;
            self.dfly2_qsa_pos_ptr = pos_ptr;
        }
    }

    /// Return the currently bound `DFly2` QSA selection pointers `(sel_ptr, pos_ptr)` (`0` when unbound).
    #[inline]
    pub fn dfly2_qsa_sel(&self) -> (u64, u64) {
        (self.dfly2_qsa_sel_ptr, self.dfly2_qsa_pos_ptr)
    }

    /// Width- and start-column-parameterized borrowed LM head (`h_final[col_start .. col_start + eff_levels]`).
    /// Used by Pass-1 `B=16` (`col_start=1, eff_levels=15`), Dual-Block `B=8` (`col_start=1, eff_levels=7`),
    /// and Pass-2 `B=4` (`col_start=2, eff_levels=2`).
    /// On `NarrowSpec` (`DWarp-v3`), uses the load-time folded BF16 head (`W_lm_head @ head_proj`,
    /// `K = hidden()` = 4x less bandwidth!) when available, otherwise up-projects `h_final` via `head_proj`.
    pub(super) fn head_logits_at(&self, col_start: usize, eff_levels: usize) {
        let h_raw_ptr = d(&self.blk.h_final) + (col_start * hidden() * 2) as u64;
        self.head_logits_from(h_raw_ptr, eff_levels);
    }

    pub(super) fn head_logits_from(&self, h_raw_ptr: u64, eff_levels: usize) {
        let v_rows = self.vocab_tp.as_ref().map_or(vocab(), |vt| vt.v_local);
        if let Some(ns) = &self.narrow {
            if let Some(fh) = &ns.folded_head {
                let d_draft = hidden();
                if v_rows >= 16 && d_draft % 8 == 0 {
                    klaunch!(self, "gemm_bf16_vec_b",
                        (v_rows.div_ceil(4) as u32, eff_levels.div_ceil(16) as u32, 1), (128, 1, 1), 0,
                        (d(&self.logits), d(fh), h_raw_ptr,
                         v_rows as i32, d_draft as i32, eff_levels as i32));
                } else {
                    let smem = (eff_levels * 256 * 4) as u32;
                    klaunch!(self, "gemm_binv_b", (v_rows as u32, 1, 1), (256, 1, 1), smem,
                        (d(&self.logits), d(fh), h_raw_ptr,
                         v_rows as i32, d_draft as i32, eff_levels as i32));
                }
                return;
            }
            self.gemm_dsp_n(&ns.h_up_scratch, &ns.head_proj, h_raw_ptr, trunk_hidden(), hidden(), eff_levels);
        }
        let (h_ptr, k_dim) = match &self.narrow {
            Some(ns) => (d(&ns.h_up_scratch), trunk_hidden()),
            None => (h_raw_ptr, hidden()),
        };
        match self.head.expect("head ptrs") {
            BorrowedW::TwoStage { q, bf16_ptr } => {
                let persistent = (crate::gpu::GB10_SMS * 6).min(v_rows / 16) as u32;
                klaunch!(self, "gemm_mma_fp4_b", (persistent, 1, 1), (256, 1, 1), 0,
                    (d(&self.logits), q.qweight, q.scales, q.gs,
                     h_ptr, v_rows as i32, k_dim as i32, eff_levels as i32, 0u64, 0i32));
                klaunch!(self, "df2_top256_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.coarse_idx), d(&self.logits), v_rows as i32, eff_levels as i32));
                klaunch!(self, "df2_head_rerank_b", (eff_levels as u32 * 256, 1, 1), (256, 1, 1), 0,
                    (d(&self.logits), d(&self.coarse_idx), bf16_ptr,
                     h_ptr, v_rows as i32, k_dim as i32, eff_levels as i32));
            }
            BorrowedW::ShortlistNvfp4 { q, rows, .. } => {
                let persistent = (crate::gpu::GB10_SMS * 6).min(rows / 16) as u32;
                klaunch!(self, "gemm_mma_fp4_b", (persistent, 1, 1), (256, 1, 1), 0,
                    (d(&self.logits), q.qweight, q.scales, q.gs,
                     h_ptr, rows as i32, k_dim as i32, eff_levels as i32, 0u64, 0i32));
            }
            BorrowedW::Nvfp4(p) => {
                let persistent = (crate::gpu::GB10_SMS * 6).min(v_rows / 16) as u32;
                klaunch!(self, "gemm_mma_fp4_b", (persistent, 1, 1), (256, 1, 1), 0,
                    (d(&self.logits), p.qweight, p.scales, p.gs,
                     h_ptr, v_rows as i32, k_dim as i32, eff_levels as i32, 0u64, 0i32));
            }
            BorrowedW::Fp8 { data, row_scale } => {
                klaunch!(self, "gemm_mma_fp8_b", ((v_rows / 16) as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.logits), data, row_scale,
                     h_ptr, v_rows as i32, k_dim as i32, eff_levels as i32, 0u64));
            }
            BorrowedW::Bf16 { ptr } => {
                if v_rows >= 16 && k_dim % 8 == 0 {
                    klaunch!(self, "gemm_bf16_vec_b",
                        (v_rows.div_ceil(4) as u32, eff_levels.div_ceil(16) as u32, 1), (128, 1, 1), 0,
                        (d(&self.logits), ptr, h_ptr,
                         v_rows as i32, k_dim as i32, eff_levels as i32));
                } else if k_dim % 16 == 0 {
                    klaunch!(self, "gemm_bf16_mma_det_b",
                        (v_rows.div_ceil(16) as u32, eff_levels.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                        (d(&self.logits), ptr, h_ptr,
                         v_rows as i32, k_dim as i32, eff_levels as i32));
                } else {
                    let smem = (eff_levels * 256 * 4) as u32;
                    klaunch!(self, "gemm_binv_b", (v_rows as u32, 1, 1), (256, 1, 1), smem,
                        (d(&self.logits), ptr, h_ptr,
                         v_rows as i32, k_dim as i32, eff_levels as i32));
                }
            }
        }
    }

    /// The borrowed head at N=levels() on h_final cols 1..block().
    pub(super) fn head_logits(&self) {
        self.head_logits_at(1, levels());
    }

    /// Wave 2: Run borrowed `lm_head` + top-K (16 for stock DFlash2, 64 for DWarp-v1) on
    /// `h_final[col_start .. col_start + eff_levels]` into `(self.out_vals, self.out_ids)`.
    pub(super) fn head_and_top16_at(&self, col_start: usize, eff_levels: usize) {
        let h_raw_ptr = d(&self.blk.h_final) + (col_start * hidden() * 2) as u64;
        self.head_and_top16_from(h_raw_ptr, eff_levels);
    }

    pub(super) fn head_and_top16_from(&self, h_raw_ptr: u64, eff_levels: usize) {
        self.head_logits_from(h_raw_ptr, eff_levels);
        let sel_k = selector_top_k();
        if let Some(vt) = &self.vocab_tp {
            let stage = self.tp_top16_stage.as_ref().expect("tp_top16_stage");
            let stage_ptr = d(stage);
            let per_rank_u64 = eff_levels * sel_k;
            let per_rank_bytes = per_rank_u64 * 8;
            let own_ptr = stage_ptr + (vt.rank * per_rank_bytes) as u64;
            let pack_k = if sel_k == 64 { "top64_pack_local_b" } else { "top16_pack_local_b" };
            klaunch!(self, pack_k, (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                (own_ptr, d(&self.logits), vt.v_local as i32, vt.v_off as i32, eff_levels as i32));
            let spans: Vec<(usize, usize)> = (0..vt.world)
                .map(|r| (r * per_rank_bytes, per_rank_bytes))
                .collect();
            vt.fabric.all_gather_bytes_raw(self.stream.stream, &self.stream, stage_ptr, &spans)
                .expect("df2 vocab-parallel topK all-gather");
            if sel_k == 64 {
                klaunch!(self, "df2_merge_top64_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), stage_ptr, vt.world as i32, eff_levels as i32));
            } else {
                klaunch!(self, "df2_merge_top16_b", (eff_levels as u32, 1, 1), (128, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), stage_ptr, vt.world as i32, eff_levels as i32));
            }
        } else if let Some(BorrowedW::ShortlistNvfp4 { rows, split, shift, .. }) = self.head {
            if sel_k == 64 {
                klaunch!(self, "top64_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), d(&self.logits), rows as i32, eff_levels as i32));
            } else {
                klaunch!(self, "top16_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), d(&self.logits), rows as i32, eff_levels as i32));
            }
            let cnt = eff_levels * sel_k;
            klaunch!(self, "df2_shortlist_remap_ids_b", (cnt.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_ids), cnt as i32, split as u32, shift as u32));
        } else if sel_k == 64 {
            klaunch!(self, "top64_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_vals), d(&self.out_ids), d(&self.logits), vocab() as i32, eff_levels as i32));
        } else {
            klaunch!(self, "top16_b", (eff_levels as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_vals), d(&self.out_ids), d(&self.logits), vocab() as i32, eff_levels as i32));
        }
    }

    pub(super) fn head_and_top16(&self) {
        self.head_and_top16_at(1, levels());
    }

    /// Restart the round at position 0 (the ring contents are simply re-overwritten in
    /// position order; un-committed rows are never read).
    pub fn reset(&mut self) {
        self.nprev = 0;
        // DF2_CARRY: a reset drops the ring's identity claim as well as its frontier. Any
        // rows still physically present must not be carried by a later request.
        self.ring_slot = None;
        self.ring_len = 0;
    }

    /// DF2_CARRY: the slot whose committed prefix the ring currently reflects (None = unproven).
    pub fn ring_slot(&self) -> Option<usize> { self.ring_slot }
    /// DF2_CARRY: the committed frontier `nprev` the ring is valid up to.
    pub fn ring_len(&self) -> usize { self.ring_len }

    /// Enable the per-slot backing ring bank + prefill-end snapshot bank (`--df2-carry on` +
    /// `--prefix-cache on`). Backing buffers (~6–22 MiB/slot) are allocated lazily on first save.
    pub fn enable_slot_ring_bank(&mut self, max_batch: usize) {
        self.slot_ring_bank_enabled = max_batch > 0;
        if self.slot_ring_bank_enabled {
            if self.slot_rings.len() < max_batch {
                self.slot_rings.resize_with(max_batch, || None);
            }
            if self.prompt_rings.len() < max_batch {
                self.prompt_rings.resize_with(max_batch, || None);
            }
            if self.pending_taps.len() < max_batch {
                self.pending_taps.resize_with(max_batch, || None);
            }
        }
    }

    /// DF2_CARRY + per-slot & prefill-end ring bank: pick the best valid ring for `(phys, reuse, plen)`.
    /// Returns `(ring_slot, ring_len, use_prompt_snap)`:
    ///   1. Live/post-gen ring for `phys` if it satisfies the carry frontier guard (`reuse <= len <= plen`
    ///      or unwrapped `len <= ring()`).
    ///   2. Prefill-end snapshot `prompt_rings[phys]` (survives stripped `<think>` reasoning & exact retries!).
    ///   3. Otherwise diagnostic `(ring_slot, ring_len, false)`.
    pub fn select_carry_ring_for_slot(&self, phys: usize, reuse: usize, plen: usize) -> (Option<usize>, usize, bool) {
        let r_cap = ring();
        let live_len = if self.ring_slot == Some(phys) {
            Some(self.ring_len)
        } else if self.slot_ring_bank_enabled {
            self.slot_rings.get(phys).and_then(|o| o.as_ref()).filter(|s| s.ring_len > 0).map(|s| s.ring_len)
        } else {
            None
        };
        if let Some(len) = live_len {
            if reuse > 0 && len >= reuse && (len <= plen || len <= r_cap) {
                return (Some(phys), len, false);
            }
        }
        if self.slot_ring_bank_enabled {
            if let Some(Some(ps)) = self.prompt_rings.get(phys) {
                let len = ps.ring_len;
                if reuse > 0 && len >= reuse && (len <= plen || len <= r_cap) {
                    return (Some(phys), len, true);
                }
            }
        }
        if let Some(len) = live_len {
            return (Some(phys), len, false);
        }
        if self.slot_ring_bank_enabled {
            if let Some(Some(ps)) = self.prompt_rings.get(phys) {
                if ps.ring_len > 0 {
                    return (Some(phys), ps.ring_len, true);
                }
            }
        }
        (self.ring_slot, self.ring_len, false)
    }

    /// Async D2D copy of the active ring into `bank[owner]` (lazy alloc on first use).
    fn save_active_into_bank(
        dev: &Arc<CudaDevice>,
        stream: cudarc::driver::sys::CUstream,
        nkv_l: usize,
        k_ring: &[CudaSlice<bf16>],
        v_ring: &[CudaSlice<bf16>],
        dwarp: Option<&DwarpDev>,
        bank: &mut Vec<Option<SavedSlotRing>>,
        owner: usize,
        save_len: usize,
    ) {
        if save_len == 0 { return; }
        if owner >= bank.len() {
            bank.resize_with(owner + 1, || None);
        }
        let kv_elems = nkv_l * ring_stride() * head_dim();
        let kv_bytes = kv_elems * 2;
        let dr_elems = ring() * delta_rank();
        let dr_bytes = dr_elems * 2;
        if bank[owner].is_none() {
            let mut ks = Vec::with_capacity(n_layers());
            let mut vs = Vec::with_capacity(n_layers());
            for _ in 0..n_layers() {
                ks.push(dev.alloc_zeros::<bf16>(kv_elems).expect("alloc slot_ring k"));
                vs.push(dev.alloc_zeros::<bf16>(kv_elems).expect("alloc slot_ring v"));
            }
            let dr = if dwarp.is_some() {
                Some(dev.alloc_zeros::<bf16>(dr_elems).expect("alloc slot_ring delta"))
            } else {
                None
            };
            bank[owner] = Some(SavedSlotRing {
                k_ring: ks, v_ring: vs, delta_ring: dr, ring_len: 0,
            });
        }
        let saved = bank[owner].as_mut().unwrap();
        unsafe {
            for li in 0..n_layers() {
                cudarc::driver::result::memcpy_dtod_async(
                    d(&saved.k_ring[li]), d(&k_ring[li]), kv_bytes, stream,
                ).expect("save slot_ring k");
                cudarc::driver::result::memcpy_dtod_async(
                    d(&saved.v_ring[li]), d(&v_ring[li]), kv_bytes, stream,
                ).expect("save slot_ring v");
            }
            if let (Some(dw), Some(dst_dr)) = (dwarp, &saved.delta_ring) {
                cudarc::driver::result::memcpy_dtod_async(
                    d(dst_dr), d(&dw.delta_ring), dr_bytes, stream,
                ).expect("save slot_ring delta");
            }
        }
        saved.ring_len = save_len;
    }

    /// Async D2D save of the currently active ring (`self.ring_slot`) into `self.slot_rings[owner]`.
    fn save_active_ring_to_bank(&mut self) {
        if !self.slot_ring_bank_enabled { return; }
        let Some(owner) = self.ring_slot else { return; };
        Self::save_active_into_bank(
            &self.dev, self.stream.stream, self.nkv_l,
            &self.k_ring, &self.v_ring, self.dwarp.as_ref(),
            &mut self.slot_rings, owner, self.ring_len,
        );
    }

    /// Snapshot the active ring at prefill-end (`nprev == plen`, before generation starts) into
    /// `self.prompt_rings[phys]`, so stripped `<think>` reasoning or exact retries never break carry!
    pub fn snapshot_prompt_ring(&mut self, phys: usize) {
        if !self.slot_ring_bank_enabled || self.nprev == 0 { return; }
        Self::save_active_into_bank(
            &self.dev, self.stream.stream, self.nkv_l,
            &self.k_ring, &self.v_ring, self.dwarp.as_ref(),
            &mut self.prompt_rings, phys, self.nprev,
        );
    }

    /// DF2_CARRY: activate `phys`'s ring at `reuse` (from active ring, `slot_rings[phys]`, or
    /// prefill-end `prompt_rings[phys]`), preserving any different active slot into `slot_rings`.
    pub fn activate_slot_ring_ex(&mut self, phys: usize, reuse: usize, use_prompt_snap: bool) {
        if !use_prompt_snap && self.ring_slot == Some(phys) {
            self.rewind(reuse);
            return;
        }
        if self.ring_slot != Some(phys) {
            self.save_active_ring_to_bank();
        }
        let bank = if use_prompt_snap { &self.prompt_rings } else { &self.slot_rings };
        let saved = bank.get(phys).and_then(|o| o.as_ref())
            .expect("activate_slot_ring_ex called without banked ring for phys");
        let saved_len = saved.ring_len;
        debug_assert!(saved_len >= reuse, "banked ring_len {saved_len} < reuse {reuse}");
        let kv_bytes = self.nkv_l * ring_stride() * head_dim() * 2;
        let dr_bytes = ring() * delta_rank() * 2;
        let stream = self.stream.stream;
        unsafe {
            for li in 0..n_layers() {
                cudarc::driver::result::memcpy_dtod_async(
                    d(&self.k_ring[li]), d(&saved.k_ring[li]), kv_bytes, stream,
                ).expect("load slot_ring k");
                cudarc::driver::result::memcpy_dtod_async(
                    d(&self.v_ring[li]), d(&saved.v_ring[li]), kv_bytes, stream,
                ).expect("load slot_ring v");
            }
            if let (Some(dw), Some(src_dr)) = (&self.dwarp, &saved.delta_ring) {
                cudarc::driver::result::memcpy_dtod_async(
                    d(&dw.delta_ring), d(src_dr), dr_bytes, stream,
                ).expect("load slot_ring delta");
            }
        }
        self.ring_slot = Some(phys);
        self.ring_len = saved_len;
        self.nprev = reuse;
        self.slot_ring_swaps += 1;
    }

    /// DF2_CARRY: prepare the active ring for a cold prime (`reuse == 0`) on `phys`, preserving
    /// any DIFFERENT slot's active ring into the slot bank before resetting.
    pub fn prepare_cold_slot(&mut self, phys: usize) {
        if self.ring_slot != Some(phys) {
            self.save_active_ring_to_bank();
        }
        if let Some(Some(s)) = self.slot_rings.get_mut(phys) { s.ring_len = 0; }
        if let Some(Some(s)) = self.prompt_rings.get_mut(phys) { s.ring_len = 0; }
        if let Some(Some(p)) = self.pending_taps.get_mut(phys) { p.len = 0; }
        self.reset();
    }

    /// Phase P3: Prepare `phys` to refill the entire modulo ring from `start_pos` when a prefix
    /// hit's uncached suffix `plen - start_pos >= ring()` (guaranteed to overwrite 100% of ring
    /// rows before decode starts, so DWarp stays active even on pool/ring-anchor hits without carry).
    pub fn prepare_suffix_refill_slot(&mut self, phys: usize, start_pos: usize) {
        self.prepare_cold_slot(phys);
        self.ring_slot = Some(phys);
        self.ring_len = start_pos;
        self.nprev = start_pos;
    }

    /// DF2_CARRY: invalidate `phys`'s ring claim(s) whose prefix no longer matches `live_at_admit`
    /// without touching any other slot's banked rings. Pass `live_at_admit = 0` to drop both.
    pub fn invalidate_slot_ring_if_diverged(&mut self, phys: usize, live_at_admit: usize, plen: usize) {
        if self.ring_slot == Some(phys) && !(self.ring_len > 0 && live_at_admit >= self.ring_len.min(plen)) {
            self.invalidate_ring();
        }
        if let Some(Some(s)) = self.slot_rings.get_mut(phys) {
            if !(s.ring_len > 0 && live_at_admit >= s.ring_len.min(plen)) {
                s.ring_len = 0;
            }
        }
        if let Some(Some(s)) = self.prompt_rings.get_mut(phys) {
            if !(s.ring_len > 0 && live_at_admit >= s.ring_len.min(plen)) {
                s.ring_len = 0;
            }
        }
        if let Some(Some(p)) = self.pending_taps.get_mut(phys) {
            p.len = 0;
        }
    }

    /// Drop all ring claims for `phys` (e.g. after a failed prime).
    pub fn invalidate_slot_ring(&mut self, phys: usize) {
        self.invalidate_slot_ring_if_diverged(phys, 0, usize::MAX);
    }

    /// Number of per-slot ring bank swaps performed on this boot.
    pub fn slot_ring_swaps(&self) -> u64 { self.slot_ring_swaps }

    /// True iff the per-slot ring bank is enabled (supports multi-session carry & concurrent DWarp).
    pub fn slot_ring_bank_enabled(&self) -> bool { self.slot_ring_bank_enabled }

    /// True iff physical slot `phys` has an active or banked ring whose committed frontier is `pos`.
    pub fn has_ring_at(&self, phys: usize, pos: usize) -> bool {
        if self.ring_slot == Some(phys) && self.nprev == pos {
            return true;
        }
        if self.slot_ring_bank_enabled {
            if let Some(Some(s)) = self.slot_rings.get(phys) {
                if s.ring_len == pos {
                    return true;
                }
            }
        }
        false
    }

    /// Wave 4D: Base committed ring frontier of `phys` (excluding unflushed `pending_taps`).
    fn base_slot_ring_len(&self, phys: usize) -> usize {
        if self.ring_slot == Some(phys) {
            self.nprev
        } else if self.slot_ring_bank_enabled {
            self.slot_rings.get(phys).and_then(|o| o.as_ref()).map_or(0, |s| s.ring_len)
        } else {
            0
        }
    }

    /// Wave 4D: Effective committed frontier of `phys`, including any deferred Phase-B tap rows.
    pub fn slot_frontier(&self, phys: usize) -> usize {
        let base = self.base_slot_ring_len(phys);
        if base == 0 { return 0; }
        if let Some(Some(pt)) = self.pending_taps.get(phys) {
            if pt.len > 0 && pt.start_pos == base {
                return base + pt.len;
            }
        }
        base
    }

    /// Wave 4D: True iff `phys`'s ring (plus any buffered Phase-B taps) ends cleanly at `pos`.
    pub fn has_ring_or_pending_at(&self, phys: usize, pos: usize) -> bool {
        pos > 0 && self.slot_frontier(phys) == pos
    }

    /// Wave 4D: Lazily stage one Phase-B `batched_decode` causal tap row (`20 KiB` async D2D on
    /// `copy_stream = gpu.stream`, strictly FIFO with `batched_decode` writes to `sink.staging`!)
    /// into `pending_taps[phys]` so `c >= 5` bursts NEVER permanently degrade DWarp lanes to stale.
    /// Auto-flushes via one batched `prime_window` every `PENDING_TAP_CAP` (256) Phase-B steps.
    pub fn append_pending_tap_from_sink(
        &mut self,
        phys: usize,
        pos: usize,
        sink: &Df2TapSink,
        col: usize,
        copy_stream: cudarc::driver::sys::CUstream,
    ) -> Result<bool> {
        if !self.slot_ring_bank_enabled || pos == 0 || pos + 1 > self.max_c {
            return Ok(false);
        }
        if !self.has_ring_or_pending_at(phys, pos) {
            return Ok(false);
        }
        if phys >= self.pending_taps.len() {
            self.pending_taps.resize_with(phys + 1, || None);
        }
        let tdim = tap_concat_dim();
        if self.pending_taps[phys].is_none() {
            let buf = self.dev.alloc_zeros::<bf16>(PENDING_TAP_CAP * tdim)
                .context("alloc df2 pending_taps")?;
            self.pending_taps[phys] = Some(PendingTaps { buf, start_pos: pos, len: 0 });
        }
        let pt = self.pending_taps[phys].as_mut().unwrap();
        if pt.len == 0 {
            pt.start_pos = pos;
        }
        debug_assert_eq!(pt.start_pos + pt.len, pos);
        let dst = d(&pt.buf) + (pt.len * tdim * 2) as u64;
        let src = *sink.staging.device_ptr() as u64 + (col * tdim * 2) as u64;
        copy_row_into(&self.dev, copy_stream, dst, src, tdim);
        pt.len += 1;
        let full = pt.len >= PENDING_TAP_CAP;
        if full {
            crate::host_wait::stream_wait(copy_stream)
                .context("stream_wait(copy_stream) before pending tap flush")?;
            self.flush_pending_slot(phys)?;
        }
        Ok(true)
    }

    /// Wave 4D: Flush any buffered Phase-B tap rows for `phys` into its DWarp ring in ONE
    /// batched `prime_window` pass (~0.1–0.3 ms), bringing `slot_rings[phys]` to exact `lane.pos`.
    pub fn flush_pending_slot(&mut self, phys: usize) -> Result<()> {
        let Some(slot_opt) = self.pending_taps.get_mut(phys) else { return Ok(()); };
        let has_work = slot_opt.as_ref().is_some_and(|p| p.len > 0);
        if !has_work { return Ok(()); }
        let mut pt = slot_opt.take().unwrap();
        let (start_pos, len) = (pt.start_pos, pt.len);
        let res = if self.has_ring_at(phys, start_pos) && start_pos + len <= self.max_c {
            self.activate_slot_ring_ex(phys, start_pos, false);
            let r = self.prime_window(&pt.buf, len, start_pos);
            if r.is_ok() {
                self.note_ring(phys);
            }
            r
        } else {
            Ok(())
        };
        pt.len = 0;
        self.pending_taps[phys] = Some(pt);
        res
    }

    /// Wave 4C: Deterministic per-rank GPU byte cost of one archived `SavedSlotRing` entry.
    pub fn pool_ring_bytes(&self) -> u64 {
        let kv_b = (n_layers() * 2 * self.nkv_l * ring_stride() * head_dim() * 2) as u64;
        let dr_b = if self.dwarp.is_some() { (ring() * delta_rank() * 2) as u64 } else { 0 };
        kv_b + dr_b
    }

    /// Wave 4C: Clone a self-contained DWarp ring snapshot for `phys` at exact frontier `target_len`
    /// into a `PrefixPool` entry (returns `None` if `phys` has no valid ring covering `target_len`
    /// without modulo-ring wrap corruption).
    pub fn clone_slot_ring_for_pool(&mut self, phys: usize, target_len: usize) -> Option<SavedSlotRing> {
        if target_len == 0 { return None; }
        let _ = self.flush_pending_slot(phys);
        let r_cap = ring();
        let valid = |len: usize| len >= target_len && (len == target_len || len <= r_cap);
        let src_kind: Option<u8> = if self.ring_slot == Some(phys) && valid(self.ring_len) {
            Some(0)
        } else if self.slot_rings.get(phys).and_then(|o| o.as_ref()).is_some_and(|s| valid(s.ring_len)) {
            Some(1)
        } else if self.prompt_rings.get(phys).and_then(|o| o.as_ref()).is_some_and(|s| valid(s.ring_len)) {
            Some(2)
        } else {
            None
        };
        let kind = src_kind?;
        let kv_elems = self.nkv_l * ring_stride() * head_dim();
        let kv_bytes = kv_elems * 2;
        let dr_elems = r_cap * delta_rank();
        let dr_bytes = dr_elems * 2;
        let mut ks = Vec::with_capacity(n_layers());
        let mut vs = Vec::with_capacity(n_layers());
        for _ in 0..n_layers() {
            ks.push(self.dev.alloc_zeros::<bf16>(kv_elems).ok()?);
            vs.push(self.dev.alloc_zeros::<bf16>(kv_elems).ok()?);
        }
        let dr = if self.dwarp.is_some() {
            Some(self.dev.alloc_zeros::<bf16>(dr_elems).ok()?)
        } else {
            None
        };
        let stream = self.stream.stream;
        let (src_k, src_v, src_dr): (&[CudaSlice<bf16>], &[CudaSlice<bf16>], Option<&CudaSlice<bf16>>) = match kind {
            0 => (&self.k_ring, &self.v_ring, self.dwarp.as_ref().map(|dw| &dw.delta_ring)),
            1 => {
                let s = self.slot_rings[phys].as_ref().unwrap();
                (&s.k_ring, &s.v_ring, s.delta_ring.as_ref())
            }
            _ => {
                let s = self.prompt_rings[phys].as_ref().unwrap();
                (&s.k_ring, &s.v_ring, s.delta_ring.as_ref())
            }
        };
        unsafe {
            for li in 0..n_layers() {
                cudarc::driver::result::memcpy_dtod_async(d(&ks[li]), d(&src_k[li]), kv_bytes, stream).ok()?;
                cudarc::driver::result::memcpy_dtod_async(d(&vs[li]), d(&src_v[li]), kv_bytes, stream).ok()?;
            }
            if let (Some(dst_d), Some(src_d)) = (&dr, src_dr) {
                cudarc::driver::result::memcpy_dtod_async(d(dst_d), d(src_d), dr_bytes, stream).ok()?;
            }
        }
        let _ = self.dsync();
        Some(SavedSlotRing { k_ring: ks, v_ring: vs, delta_ring: dr, ring_len: target_len })
    }

    /// Wave 4C: Restore an archived `PrefixPool` DWarp ring snapshot directly onto physical slot
    /// `phys` at `reuse`, keeping active CUDA graphs bound and enabling immediate `df2_carry`!
    pub fn restore_pool_ring_into_slot(&mut self, phys: usize, saved: &SavedSlotRing, reuse: usize) {
        if let Some(Some(p)) = self.pending_taps.get_mut(phys) { p.len = 0; }
        if self.ring_slot != Some(phys) {
            self.save_active_ring_to_bank();
        }
        let kv_bytes = self.nkv_l * ring_stride() * head_dim() * 2;
        let dr_bytes = ring() * delta_rank() * 2;
        let stream = self.stream.stream;
        unsafe {
            for li in 0..n_layers() {
                cudarc::driver::result::memcpy_dtod_async(
                    d(&self.k_ring[li]), d(&saved.k_ring[li]), kv_bytes, stream,
                ).expect("restore pool_ring k");
                cudarc::driver::result::memcpy_dtod_async(
                    d(&self.v_ring[li]), d(&saved.v_ring[li]), kv_bytes, stream,
                ).expect("restore pool_ring v");
            }
            if let (Some(dw), Some(src_dr)) = (&self.dwarp, &saved.delta_ring) {
                cudarc::driver::result::memcpy_dtod_async(
                    d(&dw.delta_ring), d(src_dr), dr_bytes, stream,
                ).expect("restore pool_ring delta");
            }
        }
        self.ring_slot = Some(phys);
        self.ring_len = saved.ring_len;
        self.nprev = reuse;
        if self.slot_ring_bank_enabled {
            self.save_active_ring_to_bank();
        }
    }

    /// Device pointers for zero-bounce GPU-direct `sv_cand` packing on `GpuModel.stream`.
    pub fn walk_out_ptrs(&self) -> (u64, u64) { (d(&self.walk_out_tok), d(&self.walk_out_q)) }
    pub fn walk_b_ptrs(&self) -> (u64, u64) { (d(&self.walk_b_tok), d(&self.walk_b_q)) }

    /// DF2_CARRY: bind the ring to `slot` at the CURRENT committed frontier. Called after the
    /// lane has primed and stepped, so `nprev` is the whole committed sequence this ring holds.
    pub fn note_ring(&mut self, slot: usize) {
        self.ring_slot = Some(slot);
        self.ring_len = self.nprev;
    }

    /// DF2_CARRY: drop the identity claim — the ring's contents can no longer be attributed to
    /// any slot's prefix (a failed prime can leave it half-overwritten).
    pub fn invalidate_ring(&mut self) {
        self.ring_slot = None;
        self.ring_len = 0;
    }

    /// DF2_CARRY: move the committed frontier back to `nprev` keeping rows `[0, nprev)` — the
    /// exact twin of `DsparkRound::rewind`. NOTE this only moves the frontier: it does not make
    /// the rows valid. The caller must have PROVEN them still resident (a modulo ring recycles
    /// rows, so `ring_len >= nprev` alone is not sufficient — see the scheduler's guard).
    /// The first `prime_window` overwrites `nprev` absolutely, so this is bookkeeping, not data.
    pub fn rewind(&mut self, nprev: usize) {
        self.nprev = nprev;
    }

    /// Probe-only: decode tile-row `mt` of an NVFP4 tensor via the trunk's OWN
    /// `dequant_fp4_tiled_b` (fp4_tiled_at over the repacked tiles), rows [0,16) x K.
    pub fn dequant_probe(&self, mt: usize, w: u64, sc: u64, gs: u64, k: usize) -> Result<Vec<f32>> {
        let out = self.dev.alloc_zeros::<bf16>(16 * k).context("dequant probe alloc")?;
        let base = (mt * (k / 16) * 128) as u64;
        let sbase = (mt * (k / 16) * 16) as u64;
        klaunch!(self, "dequant_fp4_tiled_b", grid((16 * k + 255) / 256), (256, 1, 1), 0,
            (d(&out), w + base, sc + sbase, gs, 16i32, k as i32));
        self.dev.synchronize()?;
        let o: Vec<bf16> = self.dev.dtoh_sync_copy(&out)?;
        Ok(o.iter().map(|x| x.to_f32()).collect())
    }

    /// The ring-vs-linear control pair (layer 0): (ring reference, S3F linear) attn outputs.
    /// Requires the last round to have run with `ctl_dual_write`.
    pub fn dump_ctl_pair(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let r: Vec<bf16> = self.dev.dtoh_sync_copy(&self.ctl_attn_ref)?;
        let l: Vec<bf16> = self.dev.dtoh_sync_copy(&self.ctl_attn)?;
        Ok((r.iter().map(|x| x.to_f32()).collect(), l.iter().map(|x| x.to_f32()).collect()))
    }

    /// The last chunk's k/v scratch AFTER inject (layer N-1's k post-rope / raw v),
    /// `[8, nkv*hd]` row-major — the probe's k-path gate.
    pub fn dump_kvc(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let k: Vec<bf16> = self.dev.dtoh_sync_copy(&self.kc)?;
        let v: Vec<bf16> = self.dev.dtoh_sync_copy(&self.vc)?;
        Ok((k.iter().map(|x| x.to_f32()).collect(), v.iter().map(|x| x.to_f32()).collect()))
    }

    /// Probe-only: rewind the committed position (the perf loop's steady-state cycle).
    pub fn rollback_nprev(&mut self, n: usize) {
        assert!(n <= self.nprev);
        self.nprev = n;
    }

    /// The committed th rows `[nprev, 5120]` (bf16 values as f32; probe gate).
    pub fn dump_th(&self) -> Result<Vec<f32>> {
        let t: Vec<bf16> = self.dev.dtoh_sync_copy(&self.th)?;
        Ok(t.iter().map(|x| x.to_f32()).collect())
    }
    pub fn max_c(&self) -> usize { self.max_c }

}
