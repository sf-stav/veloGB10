//! `Df2Round` draft rounds (host / device / sampled / graph variants, tree tables) and the 5-layer `layer_forward`.
//! Siblings: `inject.rs` (the ctx it attends), `state.rs`; `mod.rs` has the map.

use super::*;

impl Df2Round {
    /// NIGHT1 follow-up (PR #47): the DFlash2 twin of `FwdModel::dsync` — wait for this round's stream through
    /// `host_wait` (`--gpu-wait`), THEN the original device synchronize, unchanged. The round's kernels and graph
    /// replays run on `self.stream`, so the driver call that follows only waits for whatever is still queued
    /// elsewhere. A stream error is reported by the first wait instead of by the synchronize. `#[track_caller]`:
    /// each call site keeps its own prediction.
    #[track_caller]
    pub(crate) fn dsync(&self) -> std::result::Result<(), cudarc::driver::DriverError> {
        crate::host_wait::stream_wait(self.stream.stream)?;
        self.dev.synchronize()
    }
    /// One draft round. Requires `nprev ≥ 1`. `window` = the attention band (2048; the
    /// negative control passes a huge value). `flip_unary` negates the unary term inside the
    /// walk (the selector sign-flip control). `ctl_dual_write` additionally writes the block
    /// k/v at LINEAR rows `[nprev, nprev+8)` so the S3F `gqa_attn_band_b` control can read
    /// the same cache. `dump` collects probe surfaces (logits, hp) + stage timings.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_round(&mut self, anchor: u32, window: usize, flip_unary: bool,
                       ctl_dual_write: bool, dump: bool) -> Result<Df2RoundOut> {
        self.draft_round_depth(anchor, window, flip_unary, ctl_dual_write, dump, n_layers())
    }

    /// Probe-only layer bisect: run the round with the first `nlayers` block layers (the
    /// block h after the last run layer is what the head/top16 see — for the determinism
    /// hunt we only compare `h_final`).
    pub fn draft_round_depth(&mut self, anchor: u32, window: usize, flip_unary: bool,
                             ctl_dual_write: bool, dump: bool, nlayers: usize) -> Result<Df2RoundOut> {
        self.draft_round_stages(anchor, window, flip_unary, ctl_dual_write, dump, nlayers, true)
    }

    /// Determinism bisection: `post` = false stops after the final norm (no head/top16/hp/walk).
    pub fn draft_round_stages(&mut self, anchor: u32, window: usize, flip_unary: bool,
                              ctl_dual_write: bool, dump: bool, nlayers: usize, post: bool)
                              -> Result<Df2RoundOut> {
        let ntot = self.nprev + block();
        let mut timer = EvTimer::new();
        timer.mark(self.stream.stream);

        // ---- block input: [anchor, MASK×(B-1)] from the TRUNK's real embed table ----
        let toks: Vec<i32> = [anchor as i32].iter().copied()
            .chain(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1)).collect();
        self.dev.htod_sync_copy_into(&toks, &mut self.toks_blk)?;
        if let Some(dw) = &mut self.dwarp {
            self.dev.htod_sync_copy_into(&dw.host_carry_toks, &mut dw.carry_toks)?;
            self.dev.htod_sync_copy_into(&dw.host_is_carry, &mut dw.is_carry)?;
        }
        self.embed_gather();
        self.dwarp_apply_block_in();

        // ---- 5-layer backbone (S3F sequence; ring attention) ----
        for li in 0..nlayers.min(n_layers()) {
            self.layer_forward(li, ntot, window, ctl_dual_write);
        }
        // final norm
        self.rmsnorm(&self.blk.h_final, &self.blk.h, &self.glob.norm, hidden(), block());
        timer.mark(self.stream.stream);
        let sel_k = selector_top_k();
        if !post {
            let mut hf: Vec<bf16> = self.dev.dtoh_sync_copy(&self.blk.h_final)?;
            hf.truncate(hidden() * block());   // the 9th row is the guard row — not part of the output
            return Ok(Df2RoundOut {
                tokens: vec![0; levels()], candidates: vec![0; levels() * sel_k], unary: vec![0.0; levels() * sel_k],
                scores: vec![0.0; levels() * sel_k], h_final: hf.iter().map(|x| x.to_f32()).collect(),
                layer_hiddens: Vec::new(),
                logits: None, hp: None, stage_ms: None,
            });
        }

        // ---- borrowed head + top-K on the MASK rows (vocab-parallel when TP fabric attached) ----
        self.head_logits();
        timer.mark(self.stream.stream);
        if let Some(vt) = &self.vocab_tp {
            let stage = self.tp_top16_stage.as_ref().expect("tp_top16_stage");
            let stage_ptr = d(stage);
            let per_rank_bytes = levels() * sel_k * 8;
            let own_ptr = stage_ptr + (vt.rank * per_rank_bytes) as u64;
            let pack_k = if sel_k == 64 { "top64_pack_local_b" } else { "top16_pack_local_b" };
            klaunch!(self, pack_k, (levels() as u32, 1, 1), (256, 1, 1), 0,
                (own_ptr, d(&self.logits), vt.v_local as i32, vt.v_off as i32, levels() as i32));
            let spans: Vec<(usize, usize)> = (0..vt.world).map(|r| (r * per_rank_bytes, per_rank_bytes)).collect();
            vt.fabric.all_gather_bytes_raw(self.stream.stream, &self.stream, stage_ptr, &spans)
                .expect("df2 vocab-parallel topK all-gather");
            if sel_k == 64 {
                klaunch!(self, "df2_merge_top64_b", (levels() as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), stage_ptr, vt.world as i32, levels() as i32));
            } else {
                klaunch!(self, "df2_merge_top16_b", (levels() as u32, 1, 1), (128, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), stage_ptr, vt.world as i32, levels() as i32));
            }
        } else if let Some(BorrowedW::ShortlistNvfp4 { rows, split, shift, .. }) = self.head {
            if sel_k == 64 {
                klaunch!(self, "top64_b", (levels() as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), d(&self.logits), rows as i32, levels() as i32));
            } else {
                klaunch!(self, "top16_b", (levels() as u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.out_vals), d(&self.out_ids), d(&self.logits), rows as i32, levels() as i32));
            }
            let cnt = levels() * sel_k;
            klaunch!(self, "df2_shortlist_remap_ids_b", (cnt.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_ids), cnt as i32, split as u32, shift as u32));
        } else if sel_k == 64 {
            klaunch!(self, "top64_b", (levels() as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_vals), d(&self.out_ids), d(&self.logits), vocab() as i32, levels() as i32));
        } else {
            klaunch!(self, "top16_b", (levels() as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.out_vals), d(&self.out_ids), d(&self.logits), vocab() as i32, levels() as i32));
        }
        timer.mark(self.stream.stream);

        // ---- hidden_projection [256,D] × h_sel [D,L] (rows 1..B-1) → hp (or DWarp hp_mod) ----
        self.gemm_dsp(&self.hp_bf16, &self.hp_w, d(&self.blk.h_final) + (hidden() * 2) as u64, selector_rank(), hidden());
        self.compute_hp_f32(ntot, false);

        // ---- the greedy chain (sign-flip control negates the unary term) ----
        let unary_src: &CudaSlice<f32> = if flip_unary {
            let vals: Vec<f32> = self.dev.dtoh_sync_copy(&self.out_vals)?;
            let neg: Vec<f32> = vals.iter().map(|&v| -v).collect();
            self.dev.htod_sync_copy_into(&neg, &mut self.unary_ctl)?;
            &self.unary_ctl
        } else {
            &self.out_vals
        };
        let walk_k = if sel_k == 64 {
            if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_b" } else { "df2_sel_walk64_b" }
        } else {
            "df2_sel_walk_b"
        };
        klaunch!(self, walk_k, (1u32, 1, 1), (256, 1, 1), 0,
            (d(&self.walk_tokens), d(&self.walk_scores), d(&self.hp_f32), d(&self.out_ids),
             d(unary_src), d(&self.pred_cb), d(&self.succ_cb), anchor, self.anchor_dev,
             selector_rank() as i32, levels() as i32));
        self.dwarp_compute_conf(anchor, ntot, false, false);
        timer.mark(self.stream.stream);

        // ---- read back ----
        let tokens: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_tokens)?.to_vec();
        let scores: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_scores)?.to_vec();
        let candidates: Vec<u32> = self.dev.dtoh_sync_copy(&self.out_ids)?.to_vec();
        let unary: Vec<f32> = self.dev.dtoh_sync_copy(&self.out_vals)?.to_vec();
        let mut hf: Vec<bf16> = self.dev.dtoh_sync_copy(&self.blk.h_final)?;
        hf.truncate(hidden() * block());   // guard row never leaves the device
        let h_final: Vec<f32> = hf.iter().map(|x| x.to_f32()).collect();
        let (logits, hp) = if dump {
            let lg: Vec<bf16> = self.dev.dtoh_sync_copy(&self.logits)?;
            let hp_out = if self.dwarp.is_some() {
                let mut hpf: Vec<f32> = self.dev.dtoh_sync_copy(&self.hp_f32)?;
                hpf.truncate(selector_rank() * levels());
                hpf
            } else {
                let mut hp16: Vec<bf16> = self.dev.dtoh_sync_copy(&self.hp_bf16)?;
                hp16.truncate(selector_rank() * levels());   // 8th gemm column never leaves the device
                hp16.iter().map(|x| x.to_f32()).collect()
            };
            (Some(lg.iter().map(|x| x.to_f32()).collect()), Some(hp_out))
        } else {
            (None, None)
        };
        // marks: 0 start, 1 block-end, 2 head-end, 3 top16-end, 4 walk-end
        let stage_ms = Some([timer.elapsed_ms(0), timer.elapsed_ms(1), timer.elapsed_ms(2), timer.elapsed_ms(3)]);
        Ok(Df2RoundOut { tokens, candidates, unary, scores, h_final, layer_hiddens: Vec::new(),
                         logits, hp, stage_ms })
    }

    /// S5F — the ENGINE draft round (lean): the same kernel sequence as `draft_round` with the
    /// probe-only surfaces removed (no EvTimer, no dumps, no ctl/dual-write, no flip) and ONLY the
    /// 7 walk tokens read back. This is the serving-callable round the decode loop drives.
    /// Requires `nprev >= 1` (the committed prefix incl. the prompt prime). The block pass reads
    /// the ring() (ctx) — the sink staging is NOT read here (its fresh contents are consumed by
    /// [`inject_dev`] after the trunk verify). Stream-ordered on the round's stream.
    pub fn draft_round_dev(&mut self, anchor: u32) -> Result<Vec<u32>> {
        // ---- block input: [anchor, MASK×(B-1)] from the TRUNK's real embed table ----
        let toks: Vec<i32> = [anchor as i32].iter().copied()
            .chain(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1)).collect();
        self.dev.htod_sync_copy_into(&toks, &mut self.toks_blk)?;
        if let Some(dw) = &mut self.dwarp {
            self.dev.htod_sync_copy_into(&dw.host_carry_toks, &mut dw.carry_toks)?;
            self.dev.htod_sync_copy_into(&dw.host_is_carry, &mut dw.is_carry)?;
        }
        let (ntot_save, anchor_save) = (self.ntot_dev, self.anchor_dev);
        self.ntot_dev = 0;
        self.anchor_dev = 0;
        let r = self.draft_round_kernels(anchor, false, None);
        self.ntot_dev = ntot_save;
        self.anchor_dev = anchor_save;
        r?;
        // ---- read back ONLY the L tokens ----
        self.dsync()?;
        let tokens: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_tokens)?.to_vec();
        Ok(tokens)
    }

    /// DWarp-v1/v2 block-input adapter (`carry_emb` gather + `edit_proj` + `dwarp_block_in_b`).
    /// No-op on stock DFlash2. Graph-capture safe (all fixed persistent device buffers).
    /// - Cold Pass-1 (`!with_edit && !pass2`): skips `carry_emb` + `edit_proj` AND passes `is_carry = nullptr`
    ///   so stale `is_carry` bytes can never leak across cold/edit/pass2 steps (~0.5 ms/round saved).
    /// - Edit Pass-1 (`with_edit && !pass2`): runs `carry_emb` + `edit_proj` + `dwarp_block_in_b(is_carry)`.
    /// - Pass-2 Branch-B (`pass2`): skips `carry_emb` + `edit_proj` and passes constant `pass2_is_carry = [0, 2, 0, 0]`
    ///   with `commit_embed` (exact match to `qwen4_dwarp_model.py:356`).
    pub(super) fn dwarp_apply_block_in_ex(&self, with_edit: bool, pass2: bool, eff_block: usize) {
        let Some(dw) = &self.dwarp else { return };
        if with_edit && !pass2 {
            self.embed_gather_into_n(d(&dw.carry_emb), d(&dw.carry_toks), eff_block, eff_block);
            self.gemm_dsp_n(&dw.edit_proj_out, &dw.edit_proj, d(&dw.carry_emb), hidden(), hidden(), eff_block);
        }
        let commit_ptr = if pass2 { d(&dw.commit_embed) } else { 0u64 };
        let is_carry_ptr = if pass2 {
            d(&dw.pass2_is_carry)
        } else if with_edit {
            d(&dw.is_carry)
        } else {
            0u64
        };
        klaunch!(self, "dwarp_block_in_b", grid(hidden() * eff_block), (256, 1, 1), 0,
            (d(&self.blk.h), d(&dw.carry_emb), d(&dw.edit_proj_out), d(&dw.edit_gate_tanh),
             d(&dw.slot_pos_embed), d(&dw.samp_h), commit_ptr, is_carry_ptr,
             hidden() as i32, eff_block as i32));
    }

    pub(super) fn dwarp_apply_block_in(&self) {
        self.dwarp_apply_block_in_ex(self.has_active_carry(block()), false, block());
    }

    /// Compute DWarp-v1 per-slot Leviathan confidence probabilities (`conf_probs[0..eff_block-1]`).
    /// Runs inside both eager and CUDA-graphed rounds (<15 us, 0 local spills).
    pub(super) fn dwarp_compute_conf_n(&self, anchor: u32, ntot: usize, graph_mode: bool,
                                       is_sample: bool, eff_block: usize) {
        let Some(dw) = &self.dwarp else { return };
        let eff_l = eff_block - 1;
        let toks_ptr = if is_sample { d(&self.walk_out_tok) } else { d(&self.walk_tokens) };
        // In graph_mode, imm_hi carries eff_block (8 or 16) so dual-block graphs compute
        // exact anchor_prev = *ntot_dev - eff_block - 1 = nprev - 1.
        let imm_hi = if graph_mode { eff_block as u64 } else { ntot as u64 };
        let imm_anchor_ntot = (imm_hi << 32) | (anchor as u64);
        klaunch!(self, "dwarp_conf_head_b", (eff_l as u32, 1, 1), (256, 1, 1), 0,
            (d(&dw.conf_probs),
             d(&self.blk.h_final) + (hidden() * 2) as u64,
             d(&self.hp_f32), d(&self.pred_cb), d(&dw.delta_ring), d(&dw.s16),
             d(&dw.conf_fc1_w_dev), d(&dw.conf_meta_dev), toks_ptr,
             if graph_mode { self.anchor_dev } else { 0u64 },
             if graph_mode { self.ntot_dev } else { 0u64 },
             imm_anchor_ntot));
    }

    pub(super) fn dwarp_compute_conf(&self, anchor: u32, ntot: usize, graph_mode: bool, is_sample: bool) {
        self.dwarp_compute_conf_n(anchor, ntot, graph_mode, is_sample, block());
    }

    /// Populate `self.hp_f32` for `eff_levels` columns starting at `h_final[col_start..]`:
    /// plain `bf16tof32(hp_bf16)` for stock DFlash2, or
    /// `hp_bf16 * (1 + tanh(pair_gate([fin_pred, delta_256, s16])))` for DWarp-v1/v2.
    pub(super) fn compute_hp_f32_at(&self, ntot: usize, graph_mode: bool,
                                    eff_block: usize, col_start: usize, eff_levels: usize) {
        if let Some(dw) = &self.dwarp {
            let h_ptr = d(&self.blk.h_final) + (col_start * hidden() * 2) as u64;
            self.gemm_dsp_n(&dw.pg_h, &dw.pg_w_h, h_ptr, selector_rank(), hidden(), eff_levels);
            let packed = ((ntot as u64) << 32) | ((ring() as u64) << 16) | (eff_block as u64);
            let rank_dr = ((selector_rank() << 16) | delta_rank()) as i32;
            klaunch!(self, "dwarp_pair_gate_mod_b", (selector_rank() as u32, 1, 1), (32, 1, 1), 0,
                (d(&self.hp_f32), d(&self.hp_bf16), d(&dw.pg_h), d(&dw.pg_w_d), d(&dw.pg_w_s),
                 d(&dw.pg_bias), d(&dw.delta_ring), d(&dw.s16),
                 if graph_mode { self.ntot_dev } else { 0u64 },
                 packed, rank_dr, eff_levels as i32));
        } else {
            klaunch!(self, "bf16tof32", grid(selector_rank() * eff_block), (256, 1, 1), 0,
                (d(&self.hp_f32), d(&self.hp_bf16), (selector_rank() * eff_block) as i32));
        }
    }

    pub(super) fn compute_hp_f32(&self, ntot: usize, graph_mode: bool) {
        self.compute_hp_f32_at(ntot, graph_mode, block(), 1, levels());
    }

    /// S5F3 — the DUMP draft round: the same eager kernel sequence as `draft_round_dev` (incl.
    /// the packed-arg zeroing so a captured graph's stale device ints can't leak in) with the
    /// FULL probe surfaces read back: the 7 tokens, the top-16 candidates/unary, the chain
    /// scores, the block h_final `[8, 5120]` f32, and (dump=true) the [7, vocab] logits + hp.
    /// The step-dump analysis compares these against the S2F oracle's run_round surfaces on the
    /// same taps (the S1 bisect). Behavior-neutral vs `draft_round_dev`: same kernels, same
    /// inputs — only the readbacks differ. Callers must refresh_block_pos() first (as the
    /// serving eager path does).
    pub fn draft_round_full(&mut self, anchor: u32) -> Result<Df2RoundOut> {
        let (ntot_save, anchor_save) = (self.ntot_dev, self.anchor_dev);
        self.ntot_dev = 0;
        self.anchor_dev = 0;
        let r = self.draft_round_stages(anchor, crate::dflash2::sliding_window(), false, false,
                                        true, crate::dflash2::n_layers(), true);
        self.ntot_dev = ntot_save;
        self.anchor_dev = anchor_save;
        r
    }

    /// The kernel-only draft-round sequence (embed gather -> 5 layers -> final norm -> head ->
    /// top16 -> hp -> walk). All inputs must be device-resident: `toks_blk` (anchor+MASK),
    /// `pos_blk` + `cos8`/`sin8` (refreshed by `refresh_block_pos`), the ring() (ctx), and the
    /// per-replay device ints (`ntot_dev`, `anchor_dev` — 0 on the eager path). Shared by the
    /// eager path and the CUDA-graph capture (the capture records exactly this sequence).
    /// `graph_mode` = true for the capture/replay (the walk reads the anchor from `anchor_dev`);
    /// the eager path passes the real `anchor` as the launch arg with `anchor_dev` = 0.
    /// `sample` = Some((seeds, temperature)) runs the S5F2 SAMPLED selector walk
    /// (`df2_sel_walk_sample_b` — multinomial at temperature, q_rows + candidate table out)
    /// instead of the greedy chain; the sampled path is EAGER-only (per-step seeds are host
    /// inputs, not graph-replay-safe) — callers must pass None when capturing.
    /// Width- and edit-parameterized draft-round kernel sequence (`eff_block` in `{8, 16}`,
    /// `with_edit` toggles Carry-Over Draft Edit `carry_emb` + `edit_proj`). Shared verbatim
    /// by eager execution and CUDA-graph capture.
    fn draft_round_kernels_ex(
        &mut self, anchor: u32, graph_mode: bool,
        sample: Option<(&[u32], f32, usize, f32, f32)>,
        eff_block: usize, with_edit: bool,
    ) -> Result<()> {
        let eff_l = eff_block - 1;
        let ntot = self.nprev + eff_block;
        self.embed_gather_into_n(d(&self.blk.h), d(&self.toks_blk), eff_block, 1);
        self.dwarp_apply_block_in_ex(with_edit, false, eff_block);
        for li in 0..n_layers() {
            self.layer_forward_n(li, ntot, crate::dflash2::sliding_window(), false, eff_block);
        }
        self.rmsnorm(&self.blk.h_final, &self.blk.h, &self.glob.norm, hidden(), eff_block);
        self.head_and_top16_at(1, eff_l);
        self.gemm_dsp_n(&self.hp_bf16, &self.hp_w, d(&self.blk.h_final) + (hidden() * 2) as u64,
                        selector_rank(), hidden(), eff_l);
        self.compute_hp_f32_at(ntot, graph_mode, eff_block, 1, eff_l);
        let sel_k = selector_top_k();
        match sample {
            Some((seeds, temperature, top_k, top_p, min_p)) => {
                if !graph_mode {
                    let mut sw = Vec::with_capacity(eff_l + 4);
                    sw.extend_from_slice(&seeds[..eff_l]);
                    sw.push(temperature.to_bits());
                    sw.push(crate::sampler::gpu_top_k(top_k) as u32);
                    sw.push(top_p.to_bits());
                    sw.push(min_p.to_bits());
                    unsafe {
                        cudarc::driver::result::memcpy_htod_async(
                            d(&self.walk_seeds), &sw[..], self.stream.stream,
                        ).expect("htod walk seeds");
                    }
                    let _ = self.dsync();
                }
                let k_temp = if graph_mode { -1.0f32 } else { temperature };
                let walk_s = if sel_k == 64 {
                    if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_sample_b" } else { "df2_sel_walk64_sample_b" }
                } else {
                    "df2_sel_walk_sample_b"
                };
                klaunch!(self, walk_s, (1u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.walk_out_tok), d(&self.walk_out_q),
                     d(&self.hp_f32), d(&self.out_ids), d(&self.out_vals),
                     d(&self.pred_cb), d(&self.succ_cb),
                     anchor, if graph_mode { self.anchor_dev } else { 0 },
                     d(&self.walk_seeds), k_temp,
                     ((selector_rank() as i32) << 8) | eff_l as i32));
            }
            None => {
                let walk_k = if sel_k == 64 {
                    if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_b" } else { "df2_sel_walk64_b" }
                } else {
                    "df2_sel_walk_b"
                };
                klaunch!(self, walk_k, (1u32, 1, 1), (256, 1, 1), 0,
                    (d(&self.walk_tokens), d(&self.walk_scores), d(&self.hp_f32), d(&self.out_ids),
                     d(&self.out_vals), d(&self.pred_cb), d(&self.succ_cb),
                     anchor, if graph_mode { self.anchor_dev } else { 0 },
                     selector_rank() as i32, eff_l as i32));
            }
        }
        self.dwarp_compute_conf_n(anchor, ntot, graph_mode, sample.is_some(), eff_block);
        if sample.is_some() {
            let conf_ptr = self.dwarp.as_ref().map_or(0u64, |dw| d(&dw.conf_probs));
            klaunch!(self, "dwarp_pack_sample_host_b", (1u32, 1, 1), (256, 1, 1), 0,
                (d(&self.sample_host_pack), d(&self.walk_out_tok), d(&self.walk_out_q),
                 conf_ptr, eff_l as i32, sel_k as i32));
        }
        Ok(())
    }

    fn draft_round_kernels(&mut self, anchor: u32, graph_mode: bool,
                           sample: Option<(&[u32], f32, usize, f32, f32)>) -> Result<()> {
        let with_edit = !graph_mode && self.has_active_carry(block());
        self.draft_round_kernels_ex(anchor, graph_mode, sample, block(), with_edit)
    }

    /// Wave 2 (#7): Real Pass-2 tiny `B=4` Pivot-Tree Branch-B forward (`[anchor, B1, MASK, MASK]`
    /// with `commit_embed` added to slot 1, 2 `lm_head` rows `h_final[2..4]`, exact op-for-op
    /// match to DWarp-v2 training). Writes directly into `walk_b_tok`/`walk_b_q` (leaving Pass-1
    /// `walk_out_tok`/`walk_out_q` untouched for zero-bounce GPU `sv_cand` packing!).
    fn pass2_branch_b_kernels(&mut self, graph_mode: bool, is_sample: bool) -> Result<()> {
        const EFF_B: usize = 4;
        const COL_START: usize = 2;
        const EFF_L: usize = 2;
        let ntot = self.nprev + EFF_B;
        // mask_start = 2 so slot 0 (anchor) and slot 1 (B1) keep their true token embeddings!
        self.embed_gather_into_n(d(&self.blk.h), d(&self.toks_blk), EFF_B, COL_START);
        self.dwarp_apply_block_in_ex(false, true, EFF_B);
        for li in 0..n_layers() {
            self.layer_forward_n(li, ntot, crate::dflash2::sliding_window(), false, EFF_B);
        }
        self.rmsnorm(&self.blk.h_final, &self.blk.h, &self.glob.norm, hidden(), EFF_B);
        self.head_and_top16_at(COL_START, EFF_L);
        let h_ptr = d(&self.blk.h_final) + (COL_START * hidden() * 2) as u64;
        self.gemm_dsp_n(&self.hp_bf16, &self.hp_w, h_ptr, selector_rank(), hidden(), EFF_L);
        self.compute_hp_f32_at(ntot, graph_mode, EFF_B, COL_START, EFF_L);
        let sel_k = selector_top_k();
        if is_sample {
            let walk_s = if sel_k == 64 {
                if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_sample_b" } else { "df2_sel_walk64_sample_b" }
            } else {
                "df2_sel_walk_sample_b"
            };
            klaunch!(self, walk_s, (1u32, 1, 1), (256, 1, 1), 0,
                (d(&self.walk_b_tok), d(&self.walk_b_q),
                 d(&self.hp_f32), d(&self.out_ids), d(&self.out_vals),
                 d(&self.pred_cb), d(&self.succ_cb),
                 0u32, self.anchor_dev,
                 d(&self.walk_seeds), -1.0f32,
                 ((selector_rank() as i32) << 8) | EFF_L as i32));
        } else {
            let walk_k = if sel_k == 64 {
                if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_b" } else { "df2_sel_walk64_b" }
            } else {
                "df2_sel_walk_b"
            };
            klaunch!(self, walk_k, (1u32, 1, 1), (256, 1, 1), 0,
                (d(&self.walk_b_tok), d(&self.walk_scores),
                 d(&self.hp_f32), d(&self.out_ids), d(&self.out_vals),
                 d(&self.pred_cb), d(&self.succ_cb),
                 0u32, self.anchor_dev,
                 selector_rank() as i32, EFF_L as i32));
        }
        Ok(())
    }

    /// S5F2 — the SAMPLED draft round (backward-compatible wrapper with default full-shortlist nucleus).
    pub fn draft_round_dev_sample(&mut self, anchor: u32, seeds: &[u32], temperature: f32)
        -> Result<Df2SampleOut> {
        self.draft_round_dev_sample_full(anchor, seeds, temperature, 0, 1.0, 0.0)
    }

    /// Full-nucleus SAMPLED draft round (`dflash2-rq` & DWarp-v1 `T > 0`): runs the selector walk
    /// with target-matched `(temperature, top_k, top_p, min_p)` truncation (exact Top-64 on DWarp-v1,
    /// Top-16 on stock DFlash2), 100% CUDA-graphed when `round_graph_sample` is captured!
    pub fn draft_round_dev_sample_full(&mut self, anchor: u32, seeds: &[u32], temperature: f32,
                                       top_k: usize, top_p: f32, min_p: f32)
        -> Result<Df2SampleOut> {
        let l_ = levels();
        let sel_k = selector_top_k();
        assert_eq!(seeds.len(), l_,
            "draft_round_dev_sample needs block()-1 = {l_} selector seeds");
        let with_edit = self.has_active_carry(block());
        let graph_opt = if with_edit {
            self.round_graph_sample_edit.as_ref().or(self.round_graph_sample.as_ref())
        } else {
            self.round_graph_sample.as_ref()
        };
        if let Some(g) = graph_opt {
            let ntot = self.nprev + block();
            let mut stage: Vec<i32> = Vec::with_capacity(4 * block() + 2 + l_ + 4);
            stage.push(anchor as i32);
            stage.extend(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1));
            stage.extend((0..block()).map(|b| (self.nprev + b) as i32));
            stage.push(ntot as i32);
            stage.push(anchor as i32);
            for &s in seeds { stage.push(s as i32); }
            stage.push(temperature.to_bits() as i32);
            stage.push(crate::sampler::gpu_top_k(top_k));
            stage.push(top_p.to_bits() as i32);
            stage.push(min_p.to_bits() as i32);
            if with_edit {
                if let Some(dw) = &self.dwarp {
                    stage.extend_from_slice(&dw.host_carry_toks);
                    stage.extend_from_slice(&dw.host_is_carry);
                }
            }
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    d(&self.h2d_stage), &stage[..], self.stream.stream,
                ).expect("df2 sample h2d_stage async");
            }
            {
                let sbase = d(&self.h2d_stage);
                let stream = self.stream.stream;
                let cpy = |dst: u64, src_byte_off: u64, bytes: usize| unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst, sbase + src_byte_off, bytes, stream)
                        .unwrap();
                };
                cpy(d(&self.toks_blk), 0, block() * 4);
                cpy(d(&self.pos_blk), block() as u64 * 4, block() * 4);
                cpy(d(self.ntot_buf.as_ref().expect("ntot")), 2 * block() as u64 * 4, 4);
                cpy(d(self.anchor_buf.as_ref().expect("anchor")), (2 * block() + 1) as u64 * 4, 4);
                cpy(d(&self.walk_seeds), (2 * block() + 2) as u64 * 4, (l_ + 4) * 4);
                if with_edit {
                    if let Some(dw) = &self.dwarp {
                        let off0 = (2 * block() + 2 + l_ + 4) as u64 * 4;
                        cpy(d(&dw.carry_toks), off0, block() * 4);
                        cpy(d(&dw.is_carry), off0 + block() as u64 * 4, block() * 4);
                    }
                }
            }
            self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), block());
            g.launch();
            self.dsync()?;
            drop(stage);
            let out_tok: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_out_tok)?.to_vec();
            let out_q: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_out_q)?.to_vec();
            let tokens: Vec<u32> = out_tok[..l_].to_vec();
            let cand_tok: Vec<u32> = out_tok[l_..l_ + l_ * sel_k].to_vec();
            let q_rows: Vec<f32> = out_q[..l_].to_vec();
            let cand_q: Vec<f32> = out_q[l_..l_ + l_ * sel_k].to_vec();
            return Ok(Df2SampleOut { tokens, q_rows, cand_tok, cand_q });
        }
        let toks: Vec<i32> = [anchor as i32].iter().copied()
            .chain(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1)).collect();
        self.dev.htod_sync_copy_into(&toks, &mut self.toks_blk)?;
        if let Some(dw) = &mut self.dwarp {
            self.dev.htod_sync_copy_into(&dw.host_carry_toks, &mut dw.carry_toks)?;
            self.dev.htod_sync_copy_into(&dw.host_is_carry, &mut dw.is_carry)?;
        }
        let (ntot_save, anchor_save) = (self.ntot_dev, self.anchor_dev);
        self.ntot_dev = 0;
        self.anchor_dev = 0;
        let r = self.draft_round_kernels(anchor, false, Some((seeds, temperature, top_k, top_p, min_p)));
        self.ntot_dev = ntot_save;
        self.anchor_dev = anchor_save;
        r?;
        self.dsync()?;
        let out_tok: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_out_tok)?.to_vec();
        let out_q: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_out_q)?.to_vec();
        let tokens: Vec<u32> = out_tok[..l_].to_vec();
        let cand_tok: Vec<u32> = out_tok[l_..l_ + l_ * sel_k].to_vec();
        let q_rows: Vec<f32> = out_q[..l_].to_vec();
        let cand_q: Vec<f32> = out_q[l_..l_ + l_ * sel_k].to_vec();
        Ok(Df2SampleOut { tokens, q_rows, cand_tok, cand_q })
    }

    /// Zero-bounce coalesced-D2H sampled draft round (`T > 0` hot path) with Dual-Block `B=8`/`B=16`
    /// and Conditional `edit_proj` CUDA-graph selection! Reads back ONE tiny coalesced buffer
    /// (`820 B` at `B=8` / `1,172 B` at `B=16`) while leaving `[eff_l * sel_k]` on GPU for
    /// `pack_sv_cand_from_df2` (caller passes `src_elem_off = eff_l = out.tokens.len()`!).
    pub fn draft_round_dev_sample_lean_ex(
        &mut self, anchor: u32, seeds: &[u32], temperature: f32,
        top_k: usize, top_p: f32, min_p: f32, req_eff_block: usize,
    ) -> Result<Df2SampleLeanOut> {
        let sel_k = selector_top_k();
        let use_b4 = req_eff_block == 4 && block() >= 8 && self.round_graph_sample_b4_packed.is_some();
        let use_b8 = !use_b4 && req_eff_block == 8 && block() >= 16 && self.round_graph_sample_b8.is_some();
        let eff_b = if use_b4 { 4usize } else if use_b8 { 8usize } else { block() };
        let eff_l = eff_b - 1;
        assert!(seeds.len() >= eff_l,
            "draft_round_dev_sample_lean_ex needs >= {eff_l} seeds, got {}", seeds.len());
        let with_edit = self.has_active_carry(eff_b);
        let graph_opt = match (use_b4, use_b8, with_edit) {
            (true, _, true) => self.round_graph_sample_b4_packed_edit.as_ref().or(self.round_graph_sample_b4_packed.as_ref()),
            (true, _, false) => self.round_graph_sample_b4_packed.as_ref(),
            (false, true, true) => self.round_graph_sample_b8_edit.as_ref().or(self.round_graph_sample_b8.as_ref()),
            (false, true, false) => self.round_graph_sample_b8.as_ref(),
            (false, false, true) => self.round_graph_sample_edit.as_ref().or(self.round_graph_sample.as_ref()),
            (false, false, false) => self.round_graph_sample.as_ref(),
        };
        if let Some(g) = graph_opt {
            let ntot = self.nprev + eff_b;
            let mut stage: Vec<i32> = Vec::with_capacity(4 * eff_b + 2 + eff_l + 4);
            stage.push(anchor as i32);
            stage.extend(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(eff_b - 1));
            stage.extend((0..eff_b).map(|b| (self.nprev + b) as i32));
            stage.push(ntot as i32);
            stage.push(anchor as i32);
            for &s in &seeds[..eff_l] { stage.push(s as i32); }
            stage.push(temperature.to_bits() as i32);
            stage.push(crate::sampler::gpu_top_k(top_k));
            stage.push(top_p.to_bits() as i32);
            stage.push(min_p.to_bits() as i32);
            if with_edit {
                if let Some(dw) = &self.dwarp {
                    stage.extend_from_slice(&dw.host_carry_toks[..eff_b]);
                    stage.extend_from_slice(&dw.host_is_carry[..eff_b]);
                }
            }
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    d(&self.h2d_stage), &stage[..], self.stream.stream,
                ).expect("df2 sample lean h2d_stage async");
            }
            {
                let sbase = d(&self.h2d_stage);
                let stream = self.stream.stream;
                let cpy = |dst: u64, src_byte_off: u64, bytes: usize| unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst, sbase + src_byte_off, bytes, stream)
                        .unwrap();
                };
                cpy(d(&self.toks_blk), 0, eff_b * 4);
                cpy(d(&self.pos_blk), eff_b as u64 * 4, eff_b * 4);
                cpy(d(self.ntot_buf.as_ref().expect("ntot")), 2 * eff_b as u64 * 4, 4);
                cpy(d(self.anchor_buf.as_ref().expect("anchor")), (2 * eff_b + 1) as u64 * 4, 4);
                cpy(d(&self.walk_seeds), (2 * eff_b + 2) as u64 * 4, (eff_l + 4) * 4);
                if with_edit {
                    if let Some(dw) = &self.dwarp {
                        let off0 = (2 * eff_b + 2 + eff_l + 4) as u64 * 4;
                        cpy(d(&dw.carry_toks), off0, eff_b * 4);
                        cpy(d(&dw.is_carry), off0 + eff_b as u64 * 4, eff_b * 4);
                    }
                }
            }
            self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), eff_b);
            g.launch();
            let mut pack = vec![0u32; 11 * eff_l + 2 * sel_k];
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    &mut pack[..], d(&self.sample_host_pack), self.stream.stream,
                ).expect("df2 sample lean dtoh pack");
            }
            self.dsync()?;
            drop(stage);
            return Ok(Self::unpack_sample_lean(&pack, eff_l, sel_k, self.dwarp.is_some()));
        } else {
            let toks: Vec<i32> = [anchor as i32].iter().copied()
                .chain(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(block() - 1)).collect();
            self.dev.htod_sync_copy_into(&toks, &mut self.toks_blk)?;
            if with_edit {
                if let Some(dw) = &mut self.dwarp {
                    self.dev.htod_sync_copy_into(&dw.host_carry_toks, &mut dw.carry_toks)?;
                    self.dev.htod_sync_copy_into(&dw.host_is_carry, &mut dw.is_carry)?;
                }
            }
            let (ntot_save, anchor_save) = (self.ntot_dev, self.anchor_dev);
            self.ntot_dev = 0;
            self.anchor_dev = 0;
            let r = self.draft_round_kernels_ex(
                anchor, false, Some((&seeds[..levels()], temperature, top_k, top_p, min_p)),
                block(), with_edit);
            self.ntot_dev = ntot_save;
            self.anchor_dev = anchor_save;
            r?;
            let l_ = levels();
            let mut pack = vec![0u32; 11 * l_ + 2 * sel_k];
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    &mut pack[..], d(&self.sample_host_pack), self.stream.stream,
                ).expect("df2 sample lean eager dtoh pack");
            }
            self.dsync()?;
            Ok(Self::unpack_sample_lean(&pack, l_, sel_k, self.dwarp.is_some()))
        }
    }

    pub fn draft_round_dev_sample_lean(
        &mut self, anchor: u32, seeds: &[u32], temperature: f32,
        top_k: usize, top_p: f32, min_p: f32,
    ) -> Result<Df2SampleLeanOut> {
        self.draft_round_dev_sample_lean_ex(anchor, seeds, temperature, top_k, top_p, min_p, block())
    }

    fn unpack_sample_lean(pack: &[u32], l_: usize, sel_k: usize, has_dwarp: bool) -> Df2SampleLeanOut {
        let tokens = pack[0..l_].to_vec();
        let q_rows: Vec<f32> = pack[l_..2 * l_].iter().map(|&u| f32::from_bits(u)).collect();
        let conf_probs = if has_dwarp {
            Some(pack[2 * l_..3 * l_].iter().map(|&u| f32::from_bits(u)).collect())
        } else {
            None
        };
        let o_l0_t = 3 * l_;
        let o_l0_q = o_l0_t + sel_k;
        let o_t4_t = o_l0_q + sel_k;
        let o_t4_q = o_t4_t + 4 * l_;
        let l0_tok = pack[o_l0_t..o_l0_q].to_vec();
        let l0_q: Vec<f32> = pack[o_l0_q..o_t4_t].iter().map(|&u| f32::from_bits(u)).collect();
        let top4_tok = pack[o_t4_t..o_t4_q].to_vec();
        let top4_q: Vec<f32> = pack[o_t4_q..o_t4_q + 4 * l_].iter().map(|&u| f32::from_bits(u)).collect();
        Df2SampleLeanOut { tokens, q_rows, conf_probs, l0_tok, l0_q, top4_tok, top4_q }
    }

    /// PLAN/25 Phase 1 (tree-verify spike): read back the per-level candidate table the
    /// selector walk ALREADY wrote — `walk_out_tok[7..7+112]` / `walk_out_q[7..7+112]`, the
    /// top-16 (token, q) pairs for each of the 7 MASK levels. Zero extra GPU work: the buffers
    /// are populated by the same round replay (graph or eager) that produced the chain; this is
    /// one ~760 B dtoh readback. Valid only between a round run and the next one.
    pub fn tree_tables(&self) -> Result<(Vec<u32>, Vec<f32>)> {
        // Only reachable at block 8: `df2_tree_step` hard-refuses block 16 (31 columns > MAX_VERIFY).
        let l_ = levels();
        let sel_k = selector_top_k();
        let cand_tok: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_out_tok)?.to_vec();
        let cand_q: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_out_q)?.to_vec();
        Ok((cand_tok[l_..l_ + l_ * sel_k].to_vec(), cand_q[l_..l_ + l_ * sel_k].to_vec()))
    }

    /// PLAN/25 Phase 1: gather the accepted tree path's tap columns out of the WIDE tree sink
    /// into this round's 8-column staging, in ring order at cols [0..path.len()) —
    /// `inject_dev(path.len())` then works unchanged (path.len() <= BLOCK: the accepted path
    /// spans at most one branch's depth). Stream-ordered 2D copies, no sync.
    pub fn sync_staging_from_wide(&mut self, wide: &Df2TapSink, path: &[usize]) -> Result<()> {
        let k = path.len();
        assert!(k >= 1 && k <= block(), "sync_staging_from_wide path len {k}");
        let dst = *self.staging.device_ptr() as u64;
        let src = *wide.staging.device_ptr() as u64;
        // Staging layout is [token][TAP_CONCAT_DIM] row-major (token t's features = row t); the
        // gather is a whole-row copy per accepted token — one driver call each.
        for j in 0..k {
            copy_row_into(&self.dev, self.stream.stream,
                          dst + (j * tap_concat_dim() * 2) as u64,
                          src + (path[j] * tap_concat_dim() * 2) as u64,
                          tap_concat_dim());
        }
        Ok(())
    }

    /// S5F — capture the draft-round kernel sequence as a CUDA graph (the MTP verify-graph
    /// pattern): the captured region is kernel-only (embed -> layers -> norm -> head -> top16 ->
    /// hp -> walk); per-replay inputs (anchor, nprev) are device ints written before each replay.
    /// The attention smem is allocated at the MAX ntot (max_c + BLOCK) so every replay fits.
    /// Returns None when capture is unsupported (the eager path stays).
    pub(super) fn capture_stream_graph(&mut self, label: &str, f: impl FnOnce(&mut Self) -> Result<()>)
        -> Option<crate::gpu::CudaGraph> {
        use cudarc::driver::sys;
        let stream = self.stream.stream;
        let nprev_save = self.nprev;
        self.nprev = self.max_c;
        let r = unsafe { sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if r != sys::CUresult::CUDA_SUCCESS {
            self.nprev = nprev_save;
            crate::metrics::graph_capture_lost("df2-draft-round", label, &format!("BeginCapture {r:?}"));
            return None;
        }
        let ok = f(self).is_ok();
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        self.nprev = nprev_save;
        if !ok || r != sys::CUresult::CUDA_SUCCESS {
            crate::metrics::graph_capture_lost(
                "df2-draft-round", label,
                &if r != sys::CUresult::CUDA_SUCCESS { format!("{r:?}") } else { "body error".to_string() },
            );
            return None;
        }
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r = unsafe { sys::cuGraphInstantiate_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        unsafe { sys::cuGraphDestroy(graph); }
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::metrics::graph_capture_lost("df2-draft-round", label, &format!("instantiate {r:?}"));
            return None;
        }
        Some(crate::gpu::CudaGraph::from_exec(exec, stream))
    }

    pub fn capture_round_graph(&mut self) -> bool {
        if self.round_graph.is_some() { return true; }
        let dev = self.dev.clone();
        let (mut ntot_int, mut anchor_buf) = match (dev.alloc_zeros::<i32>(1), dev.alloc_zeros::<u32>(1)) {
            (Ok(a), Ok(b)) => (a, b),
            _ => return false,
        };
        if dev.htod_sync_copy_into(&[(self.max_c + block()) as i32], &mut ntot_int).is_err() { return false; }
        if dev.htod_sync_copy_into(&[0u32], &mut anchor_buf).is_err() { return false; }
        self.ntot_dev = *ntot_int.device_ptr() as u64;
        self.anchor_dev = *anchor_buf.device_ptr() as u64;
        let pos_max: Vec<i32> = (0..block()).map(|b| (self.max_c + b) as i32).collect();
        self.pos_at = None;
        if dev.htod_sync_copy_into(&pos_max, &mut self.pos_blk).is_err() { return false; }
        self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), block());
        if dev.synchronize().is_err() { return false; }

        let b_full = block();
        let Some(g_cold) = self.capture_stream_graph("draft round graph", |s| {
            s.draft_round_kernels_ex(0, true, None, b_full, false)
        }) else {
            return false;
        };
        self.round_graph = Some(g_cold);
        self.ntot_buf = Some(ntot_int);
        self.anchor_buf = Some(anchor_buf);

        self.round_graph_sample = self.capture_stream_graph("draft round sample graph", |s| {
            s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), b_full, false)
        });

        if self.dwarp.is_some() {
            let edit_on = crate::dflash2::dwarp_edit_enabled();
            if edit_on {
                self.round_graph_edit = self.capture_stream_graph("dwarp edit greedy graph", |s| {
                    s.draft_round_kernels_ex(0, true, None, b_full, true)
                });
                self.round_graph_sample_edit = self.capture_stream_graph("dwarp edit sample graph", |s| {
                    s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), b_full, true)
                });
            }
            if b_full >= 16 && crate::dflash2::dwarp_dual_block_enabled() {
                self.round_graph_b8 = self.capture_stream_graph("dwarp b8 greedy graph", |s| {
                    s.draft_round_kernels_ex(0, true, None, 8, false)
                });
                self.round_graph_sample_b8 = self.capture_stream_graph("dwarp b8 sample graph", |s| {
                    s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), 8, false)
                });
                if edit_on {
                    self.round_graph_b8_edit = self.capture_stream_graph("dwarp b8 edit greedy graph", |s| {
                        s.draft_round_kernels_ex(0, true, None, 8, true)
                    });
                    self.round_graph_sample_b8_edit = self.capture_stream_graph("dwarp b8 edit sample graph", |s| {
                        s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), 8, true)
                    });
                }
            }
            if b_full >= 8 && self.slot_ring_bank_enabled() {
                self.round_graph_b4_packed = self.capture_stream_graph("dwarp b4 packed greedy graph", |s| {
                    s.draft_round_kernels_ex(0, true, None, 4, false)
                });
                self.round_graph_sample_b4_packed = self.capture_stream_graph("dwarp b4 packed sample graph", |s| {
                    s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), 4, false)
                });
                if edit_on {
                    self.round_graph_b4_packed_edit = self.capture_stream_graph("dwarp b4 packed edit greedy graph", |s| {
                        s.draft_round_kernels_ex(0, true, None, 4, true)
                    });
                    self.round_graph_sample_b4_packed_edit = self.capture_stream_graph("dwarp b4 packed edit sample graph", |s| {
                        s.draft_round_kernels_ex(0, true, Some((&[], -1.0f32, 0, 1.0, 0.0)), 4, true)
                    });
                }
            }
            self.round_graph_b4_greedy = self.capture_stream_graph("dwarp pass2 b4 greedy graph", |s| {
                s.pass2_branch_b_kernels(true, false)
            });
            self.round_graph_b4_sample = self.capture_stream_graph("dwarp pass2 b4 sample graph", |s| {
                s.pass2_branch_b_kernels(true, true)
            });
            crate::reprintln!(
                "[df2] DWarp CUDA graphs captured: B{}={}, B8={}, B4_packed={}, edit_twins={}, pass2_B4={}",
                b_full,
                self.round_graph_sample.is_some(),
                self.round_graph_sample_b8.is_some(),
                self.round_graph_sample_b4_packed.is_some(),
                self.round_graph_sample_edit.is_some(),
                self.round_graph_b4_sample.is_some()
            );
        }
        true
    }

    /// S5F — replay the captured draft round with the given anchor. Host writes the per-replay
    /// device inputs (anchor, nprev, block positions) + gathers the block RoPE eagerly, then ONE
    /// graph launch, then the 7-token readback. Bit-identical to the eager path (same kernels,
    /// same order — the graph determinism is asserted by the probe). Falls back to the eager
    /// path when no graph is captured.
    /// PLAN/25 Phase 1: the top-16 candidate table ([7][16] u32, head-logit rank order) — the
    /// tree lane's B-branch source. Written by the top16 stage on EVERY round path (the graph
    /// replay included), so the tree lane can run the CAPTURED graph and pay one 448 B dtoh
    /// instead of the eager full round's ~640 KB `h_final` readback.
    pub fn candidate_table(&self) -> Result<Vec<u32>> {
        Ok(self.dev.dtoh_sync_copy(&self.out_ids)?.to_vec())
    }

    /// Ultra-fast (~15 us) greedy Branch-B selector walk starting from `b1_tok` across levels
    /// `1..=b_cont` using the already-resident Pass-1 `hp_f32`, `out_ids`, `out_vals`, `pred_cb`,
    /// `succ_cb`. Zero extra 5-layer draft forward or `lm_head` GEMM!
    pub fn walk_branch_b_greedy(&mut self, b1_tok: u32, b_cont: usize) -> Result<Vec<u32>> {
        if b_cont == 0 { return Ok(Vec::new()); }
        let sel_k = selector_top_k();
        assert!(1 + b_cont <= levels(), "walk_branch_b_greedy b_cont={b_cont} exceeds levels");
        let hp_off = (selector_rank() * 4) as u64;
        let cand_off = (sel_k * 4) as u64;
        let walk_k = if sel_k == 64 {
            if crate::dflash2::dwarp_cpa_enabled() { "df2_sel_walk64_cpa_b" } else { "df2_sel_walk64_b" }
        } else {
            "df2_sel_walk_b"
        };
        klaunch!(self, walk_k, (1u32, 1, 1), (256, 1, 1), 0,
            (d(&self.walk_tokens), d(&self.walk_scores),
             d(&self.hp_f32) + hp_off, d(&self.out_ids) + cand_off,
             d(&self.out_vals) + cand_off, d(&self.pred_cb), d(&self.succ_cb),
             b1_tok, 0u64, selector_rank() as i32, b_cont as i32));
        self.dsync()?;
        let toks: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_tokens)?.to_vec();
        Ok(toks[..b_cont].to_vec())
    }

    /// Ultra-fast (~15 us) sampled Branch-B selector walk starting from `b1_tok` across levels
    /// `1..=b_cont` using the already-resident Pass-1 `hp_f32`, `out_ids`, `out_vals`, `pred_cb`,
    /// `succ_cb`. Returns exact `(tokens, q_rows, cand_tok, cand_q)` for `b_cont` continuation slots!
    pub fn walk_branch_b_sample(
        &mut self, b1_tok: u32, seeds: &[u32], temperature: f32,
        top_k: usize, top_p: f32, min_p: f32,
    ) -> Result<Df2SampleOut> {
        let b_cont = seeds.len();
        if b_cont == 0 {
            return Ok(Df2SampleOut { tokens: Vec::new(), q_rows: Vec::new(), cand_tok: Vec::new(), cand_q: Vec::new() });
        }
        let sel_k = selector_top_k();
        assert!(1 + b_cont <= levels(), "walk_branch_b_sample b_cont={b_cont} exceeds levels");
        let mut sw = Vec::with_capacity(b_cont + 4);
        sw.extend_from_slice(seeds);
        sw.push(temperature.to_bits());
        sw.push(crate::sampler::gpu_top_k(top_k) as u32);
        sw.push(top_p.to_bits());
        sw.push(min_p.to_bits());
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                d(&self.walk_seeds), &sw[..], self.stream.stream,
            ).expect("df2 branch_b walk_seeds async");
        }
        let hp_off = (selector_rank() * 4) as u64;
        let cand_off = (sel_k * 4) as u64;
        let walk_s = if sel_k == 64 { "df2_sel_walk64_sample_b" } else { "df2_sel_walk_sample_b" };
        assert!(b_cont <= 4, "walk_branch_b_sample b_cont={b_cont} exceeds 4");
        klaunch!(self, walk_s, (1u32, 1, 1), (256, 1, 1), 0,
            (d(&self.walk_b_tok), d(&self.walk_b_q),
             d(&self.hp_f32) + hp_off, d(&self.out_ids) + cand_off,
             d(&self.out_vals) + cand_off, d(&self.pred_cb), d(&self.succ_cb),
             b1_tok, 0u64, d(&self.walk_seeds), temperature,
             ((selector_rank() as i32) << 8) | b_cont as i32));
        self.dsync()?;
        drop(sw);
        let out_tok: Vec<u32> = self.dev.dtoh_sync_copy(&self.walk_b_tok)?.to_vec();
        let out_q: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_b_q)?.to_vec();
        Ok(Df2SampleOut {
            tokens: out_tok[..b_cont].to_vec(),
            q_rows: out_q[..b_cont].to_vec(),
            cand_tok: out_tok[b_cont..b_cont + b_cont * sel_k].to_vec(),
            cand_q: out_q[b_cont..b_cont + b_cont * sel_k].to_vec(),
        })
    }

    /// Lean Branch-B sampled walk: writes into dedicated `walk_b_tok`/`walk_b_q` (leaving Pass-1
    /// `walk_out_tok`/`walk_out_q` untouched) and reads back ONLY `(tokens, q_rows)` (<= 32 B)
    /// while `pack_sv_cand_from_df2` packs Branch B's `[b_cont * sel_k]` table directly on GPU!
    pub fn walk_branch_b_sample_lean(
        &mut self, b1_tok: u32, seeds: &[u32], temperature: f32,
        top_k: usize, top_p: f32, min_p: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let b_cont = seeds.len();
        if b_cont == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let sel_k = selector_top_k();
        assert!(1 + b_cont <= levels() && b_cont <= 4,
            "walk_branch_b_sample_lean b_cont={b_cont} exceeds limits");
        let mut sw = Vec::with_capacity(b_cont + 4);
        sw.extend_from_slice(seeds);
        sw.push(temperature.to_bits());
        sw.push(crate::sampler::gpu_top_k(top_k) as u32);
        sw.push(top_p.to_bits());
        sw.push(min_p.to_bits());
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                d(&self.walk_seeds), &sw[..], self.stream.stream,
            ).expect("df2 branch_b lean walk_seeds async");
        }
        let hp_off = (selector_rank() * 4) as u64;
        let cand_off = (sel_k * 4) as u64;
        let walk_s = if sel_k == 64 { "df2_sel_walk64_sample_b" } else { "df2_sel_walk_sample_b" };
        klaunch!(self, walk_s, (1u32, 1, 1), (256, 1, 1), 0,
            (d(&self.walk_b_tok), d(&self.walk_b_q),
             d(&self.hp_f32) + hp_off, d(&self.out_ids) + cand_off,
             d(&self.out_vals) + cand_off, d(&self.pred_cb), d(&self.succ_cb),
             b1_tok, 0u64, d(&self.walk_seeds), temperature,
             ((selector_rank() as i32) << 8) | b_cont as i32));
        let mut tokens = vec![0u32; b_cont];
        let mut q_rows = vec![0.0f32; b_cont];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut tokens[..], d(&self.walk_b_tok), self.stream.stream,
            ).expect("df2 branch_b lean dtoh tok");
            cudarc::driver::result::memcpy_dtoh_async(
                &mut q_rows[..], d(&self.walk_b_q), self.stream.stream,
            ).expect("df2 branch_b lean dtoh q");
        }
        self.dsync()?;
        drop(sw);
        Ok((tokens, q_rows))
    }

    /// Read back the level-0 selector scores (`[sel_k]` f32) after a greedy draft round so Tree-2
    /// can select the exact #2 distinct root token `B1` and its softmax probability mass!
    pub fn level0_scores(&self) -> Result<(Vec<u32>, Vec<f32>)> {
        let sel_k = selector_top_k();
        let ids: Vec<u32> = self.dev.dtoh_sync_copy(&self.out_ids)?.to_vec();
        let sc: Vec<f32> = self.dev.dtoh_sync_copy(&self.walk_scores)?.to_vec();
        Ok((ids[..sel_k].to_vec(), sc[..sel_k].to_vec()))
    }

    /// Wave 2 (#7): Real Pass-2 tiny `B=4` Pivot-Tree Branch-B forward (`T > 0`, CUDA-graphed).
    /// Runs `[anchor, B1, MASK, MASK]` with `commit_embed` on slot 1 and 2 `lm_head` rows, writing
    /// `[B2, B3]` + candidate tables directly into `walk_b_tok`/`walk_b_q` (at `src_elem_off = 2`)
    /// without touching Pass-1 `walk_out_tok`/`walk_out_q`.
    pub fn pass2_branch_b_sample(
        &mut self, anchor: u32, b1_tok: u32, seeds: &[u32], temperature: f32,
        top_k: usize, top_p: f32, min_p: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let b_cont = seeds.len();
        if b_cont == 0 { return Ok((Vec::new(), Vec::new())); }
        assert!(b_cont <= 2, "pass2_branch_b_sample supports b_cont <= 2, got {b_cont}");
        let g = self.round_graph_b4_sample.as_ref().expect("round_graph_b4_sample");
        let ntot = self.nprev + 4;
        let mask_id = crate::dflash2::mask_token_id() as i32;
        let stage: [i32; 16] = [
            anchor as i32, b1_tok as i32, mask_id, mask_id,
            self.nprev as i32, (self.nprev + 1) as i32, (self.nprev + 2) as i32, (self.nprev + 3) as i32,
            ntot as i32, b1_tok as i32,
            seeds[0] as i32, seeds.get(1).copied().unwrap_or(0) as i32,
            temperature.to_bits() as i32, crate::sampler::gpu_top_k(top_k),
            top_p.to_bits() as i32, min_p.to_bits() as i32,
        ];
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                d(&self.h2d_stage), &stage[..], self.stream.stream,
            ).expect("df2 pass2 sample h2d_stage async");
        }
        {
            let sbase = d(&self.h2d_stage);
            let stream = self.stream.stream;
            let cpy = |dst: u64, src_byte_off: u64, bytes: usize| unsafe {
                cudarc::driver::result::memcpy_dtod_async(dst, sbase + src_byte_off, bytes, stream).unwrap();
            };
            cpy(d(&self.toks_blk), 0, 4 * 4);
            cpy(d(&self.pos_blk), 4 * 4, 4 * 4);
            cpy(d(self.ntot_buf.as_ref().expect("ntot")), 8 * 4, 4);
            cpy(d(self.anchor_buf.as_ref().expect("anchor")), 9 * 4, 4);
            cpy(d(&self.walk_seeds), 10 * 4, 6 * 4);
        }
        self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), 4);
        g.launch();
        let mut tokens = vec![0u32; b_cont];
        let mut q_rows = vec![0.0f32; b_cont];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut tokens[..], d(&self.walk_b_tok), self.stream.stream,
            ).expect("df2 pass2 dtoh tok");
            cudarc::driver::result::memcpy_dtoh_async(
                &mut q_rows[..], d(&self.walk_b_q), self.stream.stream,
            ).expect("df2 pass2 dtoh q");
        }
        self.dsync()?;
        Ok((tokens, q_rows))
    }

    /// Wave 2 (#7): Real Pass-2 tiny `B=4` Pivot-Tree Branch-B forward (greedy `T == 0`, CUDA-graphed).
    pub fn pass2_branch_b_greedy(&mut self, anchor: u32, b1_tok: u32, b_cont: usize) -> Result<Vec<u32>> {
        if b_cont == 0 { return Ok(Vec::new()); }
        assert!(b_cont <= 2, "pass2_branch_b_greedy supports b_cont <= 2, got {b_cont}");
        let g = self.round_graph_b4_greedy.as_ref().expect("round_graph_b4_greedy");
        let ntot = self.nprev + 4;
        let mask_id = crate::dflash2::mask_token_id() as i32;
        let stage: [i32; 10] = [
            anchor as i32, b1_tok as i32, mask_id, mask_id,
            self.nprev as i32, (self.nprev + 1) as i32, (self.nprev + 2) as i32, (self.nprev + 3) as i32,
            ntot as i32, b1_tok as i32,
        ];
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                d(&self.h2d_stage), &stage[..], self.stream.stream,
            ).expect("df2 pass2 greedy h2d_stage async");
        }
        {
            let sbase = d(&self.h2d_stage);
            let stream = self.stream.stream;
            let cpy = |dst: u64, src_byte_off: u64, bytes: usize| unsafe {
                cudarc::driver::result::memcpy_dtod_async(dst, sbase + src_byte_off, bytes, stream).unwrap();
            };
            cpy(d(&self.toks_blk), 0, 4 * 4);
            cpy(d(&self.pos_blk), 4 * 4, 4 * 4);
            cpy(d(self.ntot_buf.as_ref().expect("ntot")), 8 * 4, 4);
            cpy(d(self.anchor_buf.as_ref().expect("anchor")), 9 * 4, 4);
        }
        self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), 4);
        g.launch();
        let mut tokens = vec![0u32; b_cont];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut tokens[..], d(&self.walk_b_tok), self.stream.stream,
            ).expect("df2 pass2 greedy dtoh tok");
        }
        self.dsync()?;
        Ok(tokens)
    }

    pub fn draft_round_graph_ex(&mut self, anchor: u32, req_eff_block: usize) -> Result<Vec<u32>> {
        let use_b4 = req_eff_block == 4 && block() >= 8 && self.round_graph_b4_packed.is_some();
        let use_b8 = !use_b4 && req_eff_block == 8 && block() >= 16 && self.round_graph_b8.is_some();
        let eff_b = if use_b4 { 4usize } else if use_b8 { 8usize } else { block() };
        let eff_l = eff_b - 1;
        let with_edit = self.has_active_carry(eff_b);
        let graph_opt = match (use_b4, use_b8, with_edit) {
            (true, _, true) => self.round_graph_b4_packed_edit.as_ref().or(self.round_graph_b4_packed.as_ref()),
            (true, _, false) => self.round_graph_b4_packed.as_ref(),
            (false, true, true) => self.round_graph_b8_edit.as_ref().or(self.round_graph_b8.as_ref()),
            (false, true, false) => self.round_graph_b8.as_ref(),
            (false, false, true) => self.round_graph_edit.as_ref().or(self.round_graph.as_ref()),
            (false, false, false) => self.round_graph.as_ref(),
        };
        let Some(g) = graph_opt else {
            return self.draft_round_dev(anchor);
        };
        let tr = crate::opts::var(crate::opt!("round-trace")).is_ok();
        let mut t = std::time::Instant::now();
        let ntot = self.nprev + eff_b;
        let mut stage: Vec<i32> = Vec::with_capacity(4 * eff_b + 2);
        stage.push(anchor as i32);
        stage.extend(std::iter::repeat(crate::dflash2::mask_token_id() as i32).take(eff_b - 1));
        stage.extend((0..eff_b).map(|b| (self.nprev + b) as i32));
        stage.push(ntot as i32);
        stage.push(anchor as i32);
        if with_edit {
            if let Some(dw) = &self.dwarp {
                stage.extend_from_slice(&dw.host_carry_toks[..eff_b]);
                stage.extend_from_slice(&dw.host_is_carry[..eff_b]);
            }
        }
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                d(&self.h2d_stage), &stage[..], self.stream.stream,
            ).expect("df2 h2d_stage async");
        }
        {
            let sbase = d(&self.h2d_stage);
            let stream = self.stream.stream;
            let cpy = |dst: u64, src_byte_off: u64, bytes: usize| unsafe {
                cudarc::driver::result::memcpy_dtod_async(dst, sbase + src_byte_off, bytes, stream)
                    .unwrap();
            };
            cpy(d(&self.toks_blk), 0, eff_b * 4);
            cpy(d(&self.pos_blk), eff_b as u64 * 4, eff_b * 4);
            cpy(d(self.ntot_buf.as_ref().expect("ntot")), 2 * eff_b as u64 * 4, 4);
            cpy(d(self.anchor_buf.as_ref().expect("anchor")), (2 * eff_b + 1) as u64 * 4, 4);
            if with_edit {
                if let Some(dw) = &self.dwarp {
                    let off0 = (2 * eff_b + 2) as u64 * 4;
                    cpy(d(&dw.carry_toks), off0, eff_b * 4);
                    cpy(d(&dw.is_carry), off0 + eff_b as u64 * 4, eff_b * 4);
                }
            }
        }
        if tr { eprintln!("[round-trace] h2d inputs: {:.3} ms", t.elapsed().as_secs_f32() * 1e3); t = std::time::Instant::now(); }
        self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), eff_b);
        if tr { eprintln!("[round-trace] gather_rope launch: {:.3} ms", t.elapsed().as_secs_f32() * 1e3); t = std::time::Instant::now(); }
        g.launch();
        if tr { eprintln!("[round-trace] graph launch (async): {:.3} ms", t.elapsed().as_secs_f32() * 1e3); t = std::time::Instant::now(); }
        let mut tokens = vec![0u32; eff_l];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut tokens[..], d(&self.walk_tokens), self.stream.stream,
            ).expect("df2 greedy dtoh tokens");
        }
        self.dsync()?;
        drop(stage);
        if tr { eprintln!("[round-trace] replay wait+dtoh: {:.3} ms", t.elapsed().as_secs_f32() * 1e3); }
        Ok(tokens)
    }

    pub fn draft_round_graph(&mut self, anchor: u32) -> Result<Vec<u32>> {
        self.draft_round_graph_ex(anchor, block())
    }

    fn layer_forward_n(&self, li: usize, ntot: usize, window: usize, ctl_dual_write: bool, eff_block: usize) {
        let l = &self.layers[li];
        let blk = &self.blk;
        let base1_off = (conv_kernel() * hidden() * 2) as u64;
        let (nq, nkv, ni) = (self.nq_l, self.nkv_l, self.ni_l);
        let sharded = self.ar.is_some();
        // attention sublayer
        self.rmsnorm(&blk.normed, &blk.h, &l.input_ln, hidden(), eff_block);
        self.gemm_lin_n(&blk.dyn_attn, &l.attn_kp, d(&blk.normed), 2 * conv_kernel() * conv_groups(), hidden(), eff_block);
        self.conv2(&blk.x_conv, &blk.normed, &blk.dyn_attn, d(&l.attn_base), eff_block, 0);
        self.gemm_lin_n(&blk.q, &l.q_proj, d(&blk.x_conv), nq * head_dim(), hidden(), eff_block);
        self.rmsnorm_perhead(&blk.q, &l.q_norm, nq, eff_block);
        self.rope(&blk.q, &blk.cos8, &blk.sin8, nq, eff_block);
        self.gemm_lin_n(&blk.k, &l.k_proj, d(&blk.x_conv), nkv * head_dim(), hidden(), eff_block);
        self.rmsnorm_perhead(&blk.k, &l.k_norm, nkv, eff_block);
        self.rope(&blk.k, &blk.cos8, &blk.sin8, nkv, eff_block);
        self.gemm_lin_n(&blk.v, &l.v_proj, d(&blk.x_conv), nkv * head_dim(), hidden(), eff_block);
        klaunch!(self, "write_kv_b", grid(eff_block * nkv * head_dim()), (256, 1, 1), 0,
            (d(&self.k_ring[li]), d(&self.v_ring[li]), d(&blk.k), d(&blk.v),
             d(&self.wrow_blk), ring_stride() as i32, nkv as i32, head_dim() as i32,
             eff_block as i32, d(&blk.slot_ids)));
        if ctl_dual_write && ntot <= ring() {
            klaunch!(self, "write_kv_b", grid(eff_block * nkv * head_dim()), (256, 1, 1), 0,
                (d(&self.k_ring[li]), d(&self.v_ring[li]), d(&blk.k), d(&blk.v),
                 d(&self.wrow_ctl), ring_stride() as i32, nkv as i32, head_dim() as i32,
                 eff_block as i32, d(&blk.slot_ids)));
        }
        let scale = 1.0f32 / (head_dim() as f32).sqrt();
        let smem = crate::dflash2::band_smem(window, ntot);
        let nh_packed = ((nq << 20) | (head_dim() << 10) | nkv) as i32;
        let packed = (((ntot as u64) << 32) | ((ring() as u64) << 16) | ring_stride() as u64);
        let causal_bit = if crate::dflash2::is_causal() { crate::dflash2::DF2_WB_CAUSAL } else { 0 };
        let window_b = (causal_bit | (window << crate::dflash2::DF2_WB_SHIFT) | eff_block) as i32;
        klaunch!(self, "gqa_attn_band_ring_b", ((eff_block * nq) as u32, 1, 1), (head_dim() as u32, 1, 1), smem as u32,
            (d(&blk.attn), d(&blk.q), d(&self.k_ring[li]), d(&self.v_ring[li]),
             d(&self.pos_blk), packed, self.ntot_dev, nh_packed, window_b, fbits(scale)));
        if ctl_dual_write && li == 0 {
            klaunch!(self, "gqa_attn_band_ring_b", ((eff_block * nq) as u32, 1, 1), (head_dim() as u32, 1, 1), smem as u32,
                (d(&self.ctl_attn_ref), d(&blk.q), d(&self.k_ring[li]), d(&self.v_ring[li]),
                 d(&self.pos_blk), packed, self.ntot_dev, nh_packed, window_b, fbits(scale)));
            let lin_stride = (((ntot as u64) << 16) | ring_stride() as u64) as i64;
            klaunch!(self, "gqa_attn_band_b", ((eff_block * nq) as u32, 1, 1), (head_dim() as u32, 1, 1), smem as u32,
                (d(&self.ctl_attn), d(&blk.q), d(&self.k_ring[li]), d(&self.v_ring[li]),
                 d(&self.pos_blk), lin_stride, nh_packed, window_b, fbits(scale)));
        }
        self.gemm_lin_n(&blk.attn_out, &l.o_proj, d(&blk.attn), hidden(), nq * head_dim(), eff_block);
        if sharded {
            self.tp_ar_bf16(d(&blk.attn_out), hidden() * eff_block);
        }
        self.conv2(&blk.fin, &blk.attn_out, &blk.dyn_attn, d(&l.attn_base) + base1_off, eff_block, 1);
        klaunch!(self, "add_residual_b", grid(hidden() * eff_block), (256, 1, 1), 0,
            (d(&blk.h), d(&blk.h), d(&blk.fin), (hidden() * eff_block) as i32));
        // mlp sublayer
        self.rmsnorm(&blk.normed2, &blk.h, &l.post_ln, hidden(), eff_block);
        self.gemm_lin_n(&blk.dyn_mlp, &l.mlp_kp, d(&blk.normed2), 2 * conv_kernel() * conv_groups(), hidden(), eff_block);
        self.conv2(&blk.x_conv2, &blk.normed2, &blk.dyn_mlp, d(&l.mlp_base), eff_block, 0);
        self.gemm_lin_n(&blk.gate, &l.gate_proj, d(&blk.x_conv2), ni, hidden(), eff_block);
        self.gemm_lin_n(&blk.up, &l.up_proj, d(&blk.x_conv2), ni, hidden(), eff_block);
        klaunch!(self, "silu_mul_b", grid(ni * eff_block), (256, 1, 1), 0,
            (d(&blk.gate), d(&blk.gate), d(&blk.up), (ni * eff_block) as i32));
        self.gemm_lin_n(&blk.mlp_out, &l.down_proj, d(&blk.gate), hidden(), ni, eff_block);
        if sharded {
            self.tp_ar_bf16(d(&blk.mlp_out), hidden() * eff_block);
        }
        self.conv2(&blk.fin2, &blk.mlp_out, &blk.dyn_mlp, d(&l.mlp_base) + base1_off, eff_block, 1);
        klaunch!(self, "add_residual_b", grid(hidden() * eff_block), (256, 1, 1), 0,
            (d(&blk.h), d(&blk.h), d(&blk.fin2), (hidden() * eff_block) as i32));
    }

    fn layer_forward(&self, li: usize, ntot: usize, window: usize, ctl_dual_write: bool) {
        self.layer_forward_n(li, ntot, window, ctl_dual_write, block());
    }

}
