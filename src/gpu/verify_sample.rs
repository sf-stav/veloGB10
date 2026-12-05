//! `impl GpuModel`: sampled verify (`verify_forward_sample*`), window NLL / argmax helpers and `probe_moe`.
//! Greedy MTP stays bitwise lossless; stochastic paths do not touch `mtp_lane_step` (AGENTS.md section 2.7). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Stochastic MTP verify forward: like verify_forward but instead of argmax on every column,
    /// computes per-position target probabilities + residual resamples + bonus token for the
    /// speculative rejection-sampling accept loop. Returns (VerifySample, vout [h, n]).
    pub fn verify_forward_sample(&self, pool: &mut Pool, tokens: &[u32],
                                  state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                                  pos_start: usize, ckpt_slot: Option<usize>,
                                  penalty: Option<VerifyPenalty>,
                                  draft_tokens: &[u32], draft_qprobs: &[f32],
                                  temp: f32, top_k: usize, top_p: f32, min_p: f32,
                                  seeds: &[u32],
                                  t20_out: Option<&mut Vec<u64>>) -> (VerifySample, B) {
        let cfg = &self.cfg;
        let _h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert_eq!(draft_tokens.len(), n - 1, "draft_tokens must be length depth-1");
        assert_eq!(draft_qprobs.len(), n - 1, "draft_qprobs must be length depth-1");
        assert_eq!(seeds.len(), n, "seeds must be length depth");
        assert!(n <= MAX_VERIFY, "verify width {} exceeds MAX_VERIFY {}", n, MAX_VERIFY);

        let use_graph = t20_out.is_none()
            && self.verify_mask_ptrs().is_none()
            && crate::opts::var(crate::opt!("no-verify-graph")).is_err()
            && self.decode_graphs_supported();
        let gkey = (n, 0usize, ckpt_slot.unwrap_or(usize::MAX), penalty.is_some(), 0usize, state.graph_epoch);
        if use_graph && self.verify_sample_graphs.lock().unwrap().contains_key(&gkey) {
            let params = [pos_start as i32, slot as i32, n as i32, self.cfg.conv_kernel as i32, 0i32];
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let mut pf = vec![0.0f32; 3 * MAX_VERIFY];
            let mut ki = vec![0i32; 2 * MAX_VERIFY];
            for j in 0..n {
                pf[j] = temp;
                pf[MAX_VERIFY + j] = top_p;
                pf[2 * MAX_VERIFY + j] = min_p;
                ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_k);
            }
            for j in 0..n - 1 {
                ki[j] = draft_tokens[j] as i32;
            }
            unsafe {
                use cudarc::driver::sys::CUdeviceptr;
                cudarc::driver::result::memcpy_htod_async(*self.verify_params.device_ptr() as CUdeviceptr, &params, self.stream.stream).expect("htod verify params");
                cudarc::driver::result::memcpy_htod_async(*self.sc_tok.device_ptr() as CUdeviceptr, &toks_i32[..], self.stream.stream).expect("htod verify tokens");
                cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
                cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
                cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
            }
            {
                let graphs = self.verify_sample_graphs.lock().unwrap();
                graphs.get(&gkey).unwrap().launch();
                VERIFY_GRAPH_REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.sync_stream();
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            let mw = self.mtp_hidden_width();
            let vout = pool.get_bf16(mw * n);
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *vout.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    *self.verify_resid.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    mw * n * 2,
                    self.stream.stream,
                ).expect("dtod verify sample resid");
            }
            let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
            let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
            let bonus_tok = r_vec[n - 1] as u32;
            return (VerifySample { p_of_draft, resid_tok, bonus_tok }, vout);
        }

        // hy_v3 (E21): the verify columns ARE the target distribution the rejection-sampling accept
        // loop judges against — keep them UNROUNDED fp32 (enable_lm_head_fp32) and run the f32 kernel
        // twins (rep_penalty_f32_b, spec_verify_f32_b). A bf16 round perturbs near-tie p(x) values
        // and the p/q accept ratio — a measurable distribution bias at temp>0. qwen keeps bf16.
        let allow_local = self.can_dist_vocab_tail(n, cfg.lm_head_fp32, t20_out.is_some() || self.verify_mask_ptrs().is_some());
        let (logits, residual) = self.verify_forward_core_topo_int(pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, None, cfg.lm_head_fp32, false, allow_local, 0);

        // Apply penalty (same as verify_forward).
        if let Some(p) = &penalty {
            match &logits {
                VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => self.pen_apply_local_verify(p, d(l), *v_off, *v_local, n),
                VerifyLogitsInt::Full(VerifyLogits::F32(l)) => self.pen_apply_verify(p, d(l), true, n),
                VerifyLogitsInt::Full(VerifyLogits::B16(l)) => self.pen_apply_verify(p, d(l), false, n),
            }
        }

        // Persistent scratch, packed and uploaded on the COMPUTE stream. Everything here used to be
        // a fresh alloc_zeros + a synchronous NULL-stream htod + a drop, per decode step; against a
        // blocking compute stream each of those serializes the pipeline. Two packed async uploads
        // and one readback replace six of each.
        assert!(n <= MAX_VERIFY, "verify width {} exceeds MAX_VERIFY {}", n, MAX_VERIFY);
        let mut pf = vec![0.0f32; 3 * MAX_VERIFY];   // temps | top_ps | min_ps
        let mut ki = vec![0i32; 2 * MAX_VERIFY];     // draft_tokens | top_ks
        for j in 0..n {
            pf[j] = temp;
            pf[MAX_VERIFY + j] = top_p;
            pf[2 * MAX_VERIFY + j] = min_p;
            ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_k);   // TOPKM1: 0 / >64 -> the kernels' 64-candidate law, not argmax
        }
        for j in 0..n - 1 {
            ki[j] = draft_tokens[j] as i32;
        }
        let dptr = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr() as u64;
        unsafe {
            use cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
        }
        let temps_ptr  = dptr(&self.sv_pf);
        let topp_ptr   = temps_ptr + (MAX_VERIFY * 4) as u64;
        let minp_ptr   = temps_ptr + (2 * MAX_VERIFY * 4) as u64;
        let dtok_ptr   = *self.sv_ki.device_ptr() as u64;
        let topk_ptr   = dtok_ptr + (MAX_VERIFY * 4) as u64;

        let smem = ((2 * 64usize + 2 * 256usize) * 4) as u32;
        // S5F3 dump: the top-20 (token, renorm-p) table — run on the UNROUNDED logits BEFORE
        // spec_verify_b (which masks them destructively). Dump-only; t20_out None = free path.
        let dump_ptrs: Option<(u64, u64)> = if t20_out.is_some() {
            let vocab_cap = self.cfg.vocab_size;
            let tbl = self.sv_t20.get_or_init(|| {
                self.dev.alloc_zeros::<u64>(MAX_VERIFY * crate::dflash2::stepdump::DUMP_TOPK)
                    .expect("sv_t20 alloc")
            });
            let scr = self.sv_t20_scratch.get_or_init(|| {
                self.dev.alloc_zeros::<half::bf16>(MAX_VERIFY * vocab_cap)
                    .expect("sv_t20 scratch alloc")
            });
            Some((*tbl.device_ptr() as u64, *scr.device_ptr() as u64))
        } else { None };
        // W2 (Phase 13): JSON-schema mask over the verify logits [vocab, n] BEFORE
        // spec_verify_* selects anything, so the p(draft)/residual draws AND the host accept
        // rule see the masked distribution (allowed entries byte-identical).
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let gy = ((mask_words_for(vocab) as u32) + 255) / 256;
            match &logits {
                VerifyLogitsInt::Full(VerifyLogits::B16(lg)) => blaunch!(self, "logit_mask_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::Full(VerifyLogits::F32(lg)) => blaunch!(self, "logit_mask_f32_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::LocalB16 { .. } => unreachable!("mask disables allow_local"),
            }
        }
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, minp_ptr, 0u64, temps_ptr, topk_ptr, topp_ptr, n, 0, false);
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(l)) => {
                blaunch!(self, "spec_verify_f32_b", (n as u32,1,1), (256,1,1), smem,
                    (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                     d(&l), dtok_ptr, minp_ptr,
                     temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                     vocab as i32, n as i32));
                pool.release(l, vocab*n);
            }
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                if let Some((tbl, scr)) = dump_ptrs {
                    blaunch!(self, "df2_topk20_dump_b", (n as u32,1,1), (256,1,1), smem,
                        (tbl, scr, d(&l), temps_ptr, topk_ptr, topp_ptr, minp_ptr, vocab as i32, n as i32));
                }
                blaunch!(self, "spec_verify_b", (n as u32,1,1), (256,1,1), smem,
                    (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                     d(&l), dtok_ptr, minp_ptr,
                     temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                     vocab as i32, n as i32));
                pool.release_bf16(l, vocab*n);
            }
        }
        self.sync_stream();

        // One readback each for the f32 and i32 outputs (the bonus rides in resid_tok[n-1]).
        let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
        let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
        if let Some(out) = t20_out {
            let t20 = self.dev.dtoh_sync_copy(self.sv_t20.get().expect("t20 alloc")).unwrap();
            out.clear();
            out.extend_from_slice(&t20[..n * crate::dflash2::stepdump::DUMP_TOPK]);
        }

        let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
        let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
        let bonus_tok = r_vec[n - 1] as u32;
        if use_graph {
            if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, 0, ckpt_slot, penalty.as_ref(), 0) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (VerifySample { p_of_draft, resid_tok, bonus_tok }, residual)
    }

    /// S5F2 L2 — `verify_forward_sample` with the REAL-q rejection-sampling residual (the
    /// SGLang `speculative_sampling_classic_kernel` semantics): same nucleus p_of_draft, but the
    /// rejection resample draws from the exact relu(p − q)+ renormalized (q = the selector's
    /// candidate-table weight at every candidate position, 0 elsewhere) instead of the pragmatic
    /// p \ {draft}. Combined with the host's accept rule `u·q < p` (q = the DRAWN candidate's
    /// weight), the emitted distribution is EXACTLY the target p — the L2 chi-square gate's
    /// contract. `cand_tok`/`cand_q` are the per-position candidate tables `[n-1][16]` row-major
    /// (from the sampled selector walk). qwen/bf16 only (the f32 hy_v3 twin is not needed — the
    /// DFlash2 path is Qwen-family).
    /// Deterministic SPMD-identical DWarp verify cost profile `(fixed_ms, ms_per_exp, attn_8k_ms)`
    /// derived from this trunk's actual TP world, average MoE weight bits-per-weight (`Asym-TFQ5`
    /// `2.33 / 3.00 / 4.00 bpw`, `NVFP4`, `FP8`, `BF16`), and KV cache compression (`k8v4`, `k8v8`,
    /// `sealkv`, `tq`, `bf16`). All TP ranks read the exact same model metadata -> bit-identical
    /// `DwarpAction` selection across ranks with zero collective overhead.
    pub fn dwarp_cost_profile(&self) -> (f32, f32, f32) {
        let tp_world = self.tp_world().max(1) as usize;
        // Baseline calibrated on GB10 for Asym-TFQ5-3.00bpw + k8v4:
        let (fixed_ms, base_ms_per_exp, base_attn_8k_ms) = match tp_world {
            1 => (19.3f32, 0.265f32, 5.2f32),
            2 => (14.0f32, 0.165f32, 3.4f32),
            3 | 4 => (12.6f32, 0.098f32, 2.6f32),
            _ => (10.9f32, 0.088f32, 2.1f32),
        };
        // Average MoE routed-expert bits-per-weight across all MoE layers.
        let mut bpw_sum = 0.0f32;
        let mut moe_n = 0usize;
        for layer in &self.layers {
            if let Ffn::Moe(moe) = &layer.mlp {
                let bpw = if let Some(tfq5) = &moe.tfq5 {
                    (tfq5.gt_rx2 + tfq5.up_rx2 + tfq5.dn_rx2) as f32 / 6.0f32
                } else {
                    match &moe.gate_up {
                        W::Nvfp4 { .. } | W::Nvfp4Raw { .. } => 4.35f32,
                        W::Fp8 { .. } | W::Fp8Blk { .. } => 7.20f32,
                        W::Bf16(_) => 13.50f32,
                    }
                };
                bpw_sum += bpw;
                moe_n += 1;
            }
        }
        let bpw_scale = if moe_n > 0 { (bpw_sum / moe_n as f32) / 3.0f32 } else { 1.0f32 };
        let kv_scale = if self.kv_k8v4 {
            1.00f32
        } else if self.kv_k8v8 {
            1.25f32
        } else if self.kv_sealkv || self.kv_tq || self.kv_quant {
            0.70f32
        } else {
            1.75f32
        };
        (fixed_ms, base_ms_per_exp * bpw_scale, base_attn_8k_ms * kv_scale)
    }

    /// Zero-bounce GPU-direct pack into `self.sv_cand[dst_col .. dst_col + n_cols]` directly from
    /// `Df2Round`'s device buffers (`walk_out_tok`/`walk_out_q` or `walk_b_tok`/`walk_b_q`).
    /// Eliminates per-step CPU `cand_tok`/`cand_q` packing and 8 KB H2D upload on `T > 0`!
    pub fn pack_sv_cand_from_df2(
        &self, dst_col: usize, walk_tok_ptr: u64, walk_q_ptr: u64,
        src_elem_off: usize, n_cols: usize, cand_k: usize,
    ) {
        if n_cols == 0 { return; }
        let total = n_cols * cand_k;
        let blocks = ((total + 255) / 256) as u32;
        blaunch!(self, "pack_df2_cand_b", (blocks, 1, 1), (256, 1, 1), 0,
            (*self.sv_cand.device_ptr() as u64, walk_tok_ptr, walk_q_ptr,
             dst_col as i32, src_elem_off as i32, n_cols as i32, cand_k as i32));
    }

    /// Zero-bounce device-resident variant of `verify_forward_sample_rq`: caller has already packed
    /// `self.sv_cand[0 .. (n-1)*cand_k]` on GPU via `pack_sv_cand_from_df2`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_sample_rq_dev(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, slot: usize, kv_stride: usize,
        pos_start: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        draft_tokens: &[u32], cand_k: usize,
        temp: f32, top_k: usize, top_p: f32, min_p: f32,
        seeds: &[u32],
        t20_out: Option<&mut Vec<u64>>,
    ) -> (VerifySample, B) {
        self.verify_forward_sample_rq_int(
            pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, penalty,
            draft_tokens, None, cand_k, temp, top_k, top_p, min_p, seeds, t20_out,
        )
    }

    /// Zero-bounce device-resident variant of `verify_forward_sample_rq_tree2`: caller has already
    /// packed Branch A (`0..a_len`) and Branch B (`1+a_len..n-1`) into `self.sv_cand` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_sample_rq_tree2_dev(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, slot: usize, kv_stride: usize,
        pos_start: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        a_len: usize, col_drafts: &[i32], b1_tok: u32, cand_k: usize,
        temp: f32, top_k: usize, top_p: f32, min_p: f32,
        seeds: &[u32],
    ) -> (VerifySampleTree2, B) {
        self.verify_forward_sample_rq_tree2_int(
            pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, penalty,
            a_len, col_drafts, b1_tok, None, cand_k, temp, top_k, top_p, min_p, seeds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_sample_rq(&self, pool: &mut Pool, tokens: &[u32],
                                    state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                                    pos_start: usize, ckpt_slot: Option<usize>,
                                    penalty: Option<VerifyPenalty>,
                                    draft_tokens: &[u32], cand_tok: &[u32], cand_q: &[f32],
                                    temp: f32, top_k: usize, top_p: f32, min_p: f32,
                                    seeds: &[u32],
                                    t20_out: Option<&mut Vec<u64>>) -> (VerifySample, B) {
        let n = tokens.len();
        let cand_k = cand_tok.len() / (n - 1);
        assert_eq!(cand_tok.len(), (n - 1) * cand_k, "cand_tok must be [depth-1][{cand_k}]");
        assert_eq!(cand_q.len(), (n - 1) * cand_k, "cand_q must be [depth-1][{cand_k}]");
        self.verify_forward_sample_rq_int(
            pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, penalty,
            draft_tokens, Some((cand_tok, cand_q)), cand_k, temp, top_k, top_p, min_p, seeds, t20_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_forward_sample_rq_int(&self, pool: &mut Pool, tokens: &[u32],
                                    state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                                    pos_start: usize, ckpt_slot: Option<usize>,
                                    penalty: Option<VerifyPenalty>,
                                    draft_tokens: &[u32],
                                    cand_host: Option<(&[u32], &[f32])>, cand_k: usize,
                                    temp: f32, top_k: usize, top_p: f32, min_p: f32,
                                    seeds: &[u32],
                                    t20_out: Option<&mut Vec<u64>>) -> (VerifySample, B) {
        let cfg = &self.cfg;
        let _h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert_eq!(draft_tokens.len(), n - 1, "draft_tokens must be length depth-1");
        assert!(cand_k == 16 || cand_k == 64, "cand_tok width must be 16 or 64 (got {cand_k})");
        assert_eq!(seeds.len(), n, "seeds must be length depth");
        assert!(n <= MAX_VERIFY, "verify width {} exceeds MAX_VERIFY {}", n, MAX_VERIFY);

        let use_graph = t20_out.is_none()
            && !cfg.lm_head_fp32
            && self.verify_mask_ptrs().is_none()
            && crate::opts::var(crate::opt!("no-verify-graph")).is_err()
            && self.decode_graphs_supported();
        let gkey = (n, 0usize, ckpt_slot.unwrap_or(usize::MAX), penalty.is_some(), cand_k, state.graph_epoch);
        if use_graph && self.verify_sample_graphs.lock().unwrap().contains_key(&gkey) {
            let params = [pos_start as i32, slot as i32, n as i32, self.cfg.conv_kernel as i32, 0i32];
            let mut toks_i32 = [0i32; MAX_VERIFY];
            let mut pf = [0.0f32; 3 * MAX_VERIFY];
            let mut ki = [0i32; 2 * MAX_VERIFY];
            for j in 0..n {
                toks_i32[j] = tokens[j] as i32;
                pf[j] = temp;
                pf[MAX_VERIFY + j] = top_p;
                pf[2 * MAX_VERIFY + j] = min_p;
                ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_k);
            }
            for j in 0..n - 1 {
                ki[j] = draft_tokens[j] as i32;
            }
            let cand_opt = cand_host.map(|(cand_tok, cand_q)| {
                let mut cand = vec![0u64; MAX_VERIFY * cand_k];
                for j in 0..n - 1 {
                    for k in 0..cand_k {
                        let qbits = cand_q[j * cand_k + k].to_bits() as u64;
                        cand[j * cand_k + k] = (qbits << 32) | cand_tok[j * cand_k + k] as u64;
                    }
                }
                cand
            });
            unsafe {
                use cudarc::driver::sys::CUdeviceptr;
                cudarc::driver::result::memcpy_htod_async(*self.verify_params.device_ptr() as CUdeviceptr, &params, self.stream.stream).expect("htod verify params");
                cudarc::driver::result::memcpy_htod_async(*self.sc_tok.device_ptr() as CUdeviceptr, &toks_i32[..n], self.stream.stream).expect("htod verify tokens");
                cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
                cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
                if let Some(cand) = &cand_opt {
                    cudarc::driver::result::memcpy_htod_async(*self.sv_cand.device_ptr() as CUdeviceptr, &cand[..], self.stream.stream).expect("htod cand");
                }
                cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
            }
            {
                let graphs = self.verify_sample_graphs.lock().unwrap();
                graphs.get(&gkey).unwrap().launch();
                VERIFY_GRAPH_REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.sync_stream();
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            let mw = self.mtp_hidden_width();
            let vout = pool.get_bf16(mw * n);
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *vout.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    *self.verify_resid.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    mw * n * 2,
                    self.stream.stream,
                ).expect("dtod verify sample rq resid");
            }
            let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
            let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
            let bonus_tok = r_vec[n - 1] as u32;
            return (VerifySample { p_of_draft, resid_tok, bonus_tok }, vout);
        }

        let allow_local = self.can_dist_vocab_tail(n, cfg.lm_head_fp32, t20_out.is_some() || self.verify_mask_ptrs().is_some());
        let (logits, residual) = self.verify_forward_core_topo_int(pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, None, cfg.lm_head_fp32, false, allow_local, 0);

        if let Some(p) = &penalty {
            match &logits {
                VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => self.pen_apply_local_verify(p, d(l), *v_off, *v_local, n),
                VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_sample_rq: the f32 (hy_v3) arm is not wired (Qwen-only path)"),
                VerifyLogitsInt::Full(VerifyLogits::B16(l)) => self.pen_apply_verify(p, d(l), false, n),
            }
        }

        assert!(n <= MAX_VERIFY, "verify width {} exceeds MAX_VERIFY {}", n, MAX_VERIFY);
        // Packed scratch: pf (temps | top_ps | draft_qprobs), ki (draft_tokens | top_ks),
        // cand (packed (q<<32)|tok u64 pairs per column — ONE pointer keeps the kernel launch
        // at the 12-arg cudarc cap), sd (seeds).
        let mut pf = [0.0f32; 3 * MAX_VERIFY];
        let mut ki = [0i32; 2 * MAX_VERIFY];
        for j in 0..n {
            pf[j] = temp;
            pf[MAX_VERIFY + j] = top_p;
            pf[2 * MAX_VERIFY + j] = min_p;
            ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_k);   // TOPKM1: 0 / >64 -> the kernels' 64-candidate law, not argmax
        }
        for j in 0..n - 1 {
            ki[j] = draft_tokens[j] as i32;
        }
        let cand_opt = cand_host.map(|(cand_tok, cand_q)| {
            let mut cand = vec![0u64; MAX_VERIFY * cand_k];
            for j in 0..n - 1 {
                for k in 0..cand_k {
                    let qbits = cand_q[j * cand_k + k].to_bits() as u64;
                    cand[j * cand_k + k] = (qbits << 32) | cand_tok[j * cand_k + k] as u64;
                }
            }
            cand
        });
        let dptr = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr() as u64;
        unsafe {
            use cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
            if let Some(cand) = &cand_opt {
                cudarc::driver::result::memcpy_htod_async(
                    *self.sv_cand.device_ptr() as CUdeviceptr, &cand[..], self.stream.stream).expect("htod cand");
            }
            cudarc::driver::result::memcpy_htod_async(
                *self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
        }
        let temps_ptr  = dptr(&self.sv_pf);
        let topp_ptr   = temps_ptr + (MAX_VERIFY * 4) as u64;
        let qprob_ptr  = temps_ptr + (2 * MAX_VERIFY * 4) as u64;
        let dtok_ptr   = *self.sv_ki.device_ptr() as u64;
        let topk_ptr   = dtok_ptr + (MAX_VERIFY * 4) as u64;
        let cand_ptr   = *self.sv_cand.device_ptr() as u64;

        let smem = ((2 * 64usize + 2 * 256usize) * 4) as u32;
        // S5F3 dump: the top-20 table BEFORE the destructive realq kernel (same as the
        // q=1 arm). Dump-only; t20_out None = free path.
        // W2 (Phase 13): JSON-schema mask over the verify logits [vocab, n] BEFORE
        // spec_verify_* selects anything, so the p(draft)/residual draws AND the host accept
        // rule see the masked distribution (allowed entries byte-identical).
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let gy = ((mask_words_for(vocab) as u32) + 255) / 256;
            match &logits {
                VerifyLogitsInt::Full(VerifyLogits::B16(lg)) => blaunch!(self, "logit_mask_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::Full(VerifyLogits::F32(lg)) => blaunch!(self, "logit_mask_f32_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::LocalB16 { .. } => unreachable!("mask disables allow_local"),
            }
        }
        let dump_ptrs: Option<(u64, u64)> = if t20_out.is_some() {
            let vocab_cap = self.cfg.vocab_size;
            let tbl = self.sv_t20.get_or_init(|| {
                self.dev.alloc_zeros::<u64>(MAX_VERIFY * crate::dflash2::stepdump::DUMP_TOPK)
                    .expect("sv_t20 alloc")
            });
            let scr = self.sv_t20_scratch.get_or_init(|| {
                self.dev.alloc_zeros::<half::bf16>(MAX_VERIFY * vocab_cap)
                    .expect("sv_t20 scratch alloc")
            });
            Some((*tbl.device_ptr() as u64, *scr.device_ptr() as u64))
        } else { None };
        let depth_packed = if cand_k == 16 { n as i32 } else { ((cand_k as i32) << 16) | (n as i32) };
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, qprob_ptr, cand_ptr, temps_ptr, topk_ptr, topp_ptr, n, cand_k, false);
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_sample_rq: f32 arm not wired"),
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                if let Some((tbl, scr)) = dump_ptrs {
                    blaunch!(self, "df2_topk20_dump_b", (n as u32,1,1), (256,1,1), smem,
                        (tbl, scr, d(&l), temps_ptr, topk_ptr, topp_ptr, qprob_ptr, vocab as i32, n as i32));
                }
                blaunch!(self, "spec_verify_realq_b", (n as u32,1,1), (256,1,1), smem,
                    (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                     d(&l), dtok_ptr, qprob_ptr, cand_ptr,
                     temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                     vocab as i32, depth_packed));
                pool.release_bf16(l, vocab*n);
            }
        }
        self.sync_stream();

        let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
        let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
        if let Some(out) = t20_out {
            let t20 = self.dev.dtoh_sync_copy(self.sv_t20.get().expect("t20 alloc")).unwrap();
            out.clear();
            out.extend_from_slice(&t20[..n * crate::dflash2::stepdump::DUMP_TOPK]);
        }

        let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
        let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
        let bonus_tok = r_vec[n - 1] as u32;
        if use_graph {
            if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, 0, ckpt_slot, penalty.as_ref(), cand_k) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (VerifySample { p_of_draft, resid_tok, bonus_tok }, residual)
    }

    /// CUDA-graphed lossless 2-branch Pivot-Tree real-q verification (`[anchor, A1..A_{a_len}, B1..B_{b_len}]`).
    /// Root col 0 executes exact 2-stage without-replacement Leviathan rejection sampling for `(A1, B1)`;
    /// leaf cols `a_len` and `n-1` draw exact bonus tokens; works identically on TP=1 and multi-box TP!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_sample_rq_tree2(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, slot: usize, kv_stride: usize,
        pos_start: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        a_len: usize, col_drafts: &[i32], b1_tok: u32,
        col_cand_tok: &[u32], col_cand_q: &[f32], cand_k: usize,
        temp: f32, top_k: usize, top_p: f32, min_p: f32,
        seeds: &[u32],
    ) -> (VerifySampleTree2, B) {
        let n = tokens.len();
        assert_eq!(col_cand_tok.len(), n * cand_k);
        assert_eq!(col_cand_q.len(), n * cand_k);
        self.verify_forward_sample_rq_tree2_int(
            pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, penalty,
            a_len, col_drafts, b1_tok, Some((col_cand_tok, col_cand_q)), cand_k,
            temp, top_k, top_p, min_p, seeds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_forward_sample_rq_tree2_int(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, slot: usize, kv_stride: usize,
        pos_start: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        a_len: usize, col_drafts: &[i32], b1_tok: u32,
        cand_host: Option<(&[u32], &[f32])>, cand_k: usize,
        temp: f32, top_k: usize, top_p: f32, min_p: f32,
        seeds: &[u32],
    ) -> (VerifySampleTree2, B) {
        let cfg = &self.cfg;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert!(a_len >= 1 && a_len + 1 < n && n < MAX_VERIFY, "tree2 shape n={n} a_len={a_len}");
        assert_eq!(col_drafts.len(), n);
        assert_eq!(seeds.len(), n);

        let mut pf = [0.0f32; 3 * MAX_VERIFY];
        let mut ki = [-1i32; 2 * MAX_VERIFY];
        for j in 0..n {
            pf[j] = temp;
            pf[MAX_VERIFY + j] = top_p;
            pf[2 * MAX_VERIFY + j] = min_p;
            ki[j] = col_drafts[j];
            ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_k);
        }
        ki[n] = b1_tok as i32; // Stage-2 root branch B1 token
        let cand_opt = cand_host.map(|(col_cand_tok, col_cand_q)| {
            let mut cand = vec![0u64; MAX_VERIFY * cand_k];
            for j in 0..n {
                if col_drafts[j] >= 0 {
                    for k in 0..cand_k {
                        let qbits = col_cand_q[j * cand_k + k].to_bits() as u64;
                        cand[j * cand_k + k] = (qbits << 32) | col_cand_tok[j * cand_k + k] as u64;
                    }
                }
            }
            cand
        });

        let use_graph = !cfg.lm_head_fp32
            && self.verify_mask_ptrs().is_none()
            && crate::opts::var(crate::opt!("no-verify-graph")).is_err()
            && self.decode_graphs_supported();
        let gkey = (n, a_len, ckpt_slot.unwrap_or(usize::MAX), penalty.is_some(), cand_k, state.graph_epoch);
        if use_graph && self.verify_sample_graphs.lock().unwrap().contains_key(&gkey) {
            let params = [pos_start as i32, slot as i32, n as i32, self.cfg.conv_kernel as i32, a_len as i32];
            let mut toks_i32 = [0i32; MAX_VERIFY];
            for j in 0..n { toks_i32[j] = tokens[j] as i32; }
            unsafe {
                use cudarc::driver::sys::CUdeviceptr;
                cudarc::driver::result::memcpy_htod_async(*self.verify_params.device_ptr() as CUdeviceptr, &params, self.stream.stream).expect("htod tree2 params");
                cudarc::driver::result::memcpy_htod_async(*self.sc_tok.device_ptr() as CUdeviceptr, &toks_i32[..n], self.stream.stream).expect("htod tree2 tokens");
                cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
                cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
                if let Some(cand) = &cand_opt {
                    cudarc::driver::result::memcpy_htod_async(*self.sv_cand.device_ptr() as CUdeviceptr, &cand[..], self.stream.stream).expect("htod cand");
                }
                cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
            }
            {
                let graphs = self.verify_sample_graphs.lock().unwrap();
                graphs.get(&gkey).unwrap().launch();
                VERIFY_GRAPH_REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.sync_stream();
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            let mw = self.mtp_hidden_width();
            let vout = pool.get_bf16(mw * n);
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *vout.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    *self.verify_resid.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    mw * n * 2, self.stream.stream,
                ).expect("dtod tree2 resid");
            }
            return (VerifySampleTree2 {
                p_of_draft: p_vec[..=n].to_vec(),
                resid_tok: r_vec[..n].iter().map(|&x| x as u32).collect(),
            }, vout);
        }

        let mut parent = vec![-1i32; n];
        for t in 1..=a_len { parent[t] = (t - 1) as i32; }
        parent[1 + a_len] = 0;
        for t in (2 + a_len)..n { parent[t] = (t - 1) as i32; }
        let topo = self.topo_from_parent(&parent, pos_start);
        let allow_local = self.can_dist_vocab_tail(n, cfg.lm_head_fp32, self.verify_mask_ptrs().is_some());
        let (logits, residual) = self.verify_forward_core_topo_int(
            pool, tokens, state, slot, kv_stride, pos_start, ckpt_slot, Some(&topo), cfg.lm_head_fp32, false, allow_local, a_len);

        if let Some(p) = &penalty {
            match &logits {
                VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => self.pen_apply_local_verify(p, d(l), *v_off, *v_local, n),
                VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_sample_rq_tree2: f32 not wired"),
                VerifyLogitsInt::Full(VerifyLogits::B16(l)) => self.pen_apply_verify(p, d(l), false, n),
            }
        }
        unsafe {
            use cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod pf");
            cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod ki");
            if let Some(cand) = &cand_opt {
                cudarc::driver::result::memcpy_htod_async(*self.sv_cand.device_ptr() as CUdeviceptr, &cand[..], self.stream.stream).expect("htod cand");
            }
            cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod sd");
        }
        let dptr = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr() as u64;
        let temps_ptr  = dptr(&self.sv_pf);
        let topp_ptr   = temps_ptr + (MAX_VERIFY * 4) as u64;
        let qprob_ptr  = temps_ptr + (2 * MAX_VERIFY * 4) as u64;
        let dtok_ptr   = *self.sv_ki.device_ptr() as u64;
        let topk_ptr   = dtok_ptr + (MAX_VERIFY * 4) as u64;
        let cand_ptr   = *self.sv_cand.device_ptr() as u64;
        let smem = ((2 * 64usize + 2 * 256usize) * 4) as u32;
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let gy = ((mask_words_for(vocab) as u32) + 255) / 256;
            match &logits {
                VerifyLogitsInt::Full(VerifyLogits::B16(lg)) => blaunch!(self, "logit_mask_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::Full(VerifyLogits::F32(lg)) => blaunch!(self, "logit_mask_f32_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::LocalB16 { .. } => unreachable!("mask disables allow_local"),
            }
        }
        let depth_packed = (1i32 << 30) | if cand_k == 16 { n as i32 } else { ((cand_k as i32) << 16) | (n as i32) };
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, qprob_ptr, cand_ptr, temps_ptr, topk_ptr, topp_ptr, n, cand_k, true);
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_sample_rq_tree2: f32 not wired"),
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                blaunch!(self, "spec_verify_realq_b", (n as u32,1,1), (256,1,1), smem,
                    (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                     d(&l), dtok_ptr, qprob_ptr, cand_ptr,
                     temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                     vocab as i32, depth_packed));
                pool.release_bf16(l, vocab * n);
            }
        }
        self.sync_stream();
        let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
        let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
        if use_graph {
            if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, a_len, ckpt_slot, penalty.as_ref(), cand_k) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (VerifySampleTree2 {
            p_of_draft: p_vec[..=n].to_vec(),
            resid_tok: r_vec[..n].iter().map(|&x| x as u32).collect(),
        }, residual)
    }

    /// Raw CUDA compute stream handle for stream-ordered tap staging without cross-stream races.
    #[inline]
    pub fn stream_raw(&self) -> cudarc::driver::sys::CUstream {
        self.stream.stream
    }

    /// Wave 4A: Record a lightweight GPU-only CUDA event on `self.stream` (after `pack_sv_cand_from_df2`)
    /// and make `dst_stream` (`df2.stream`) wait on it — zero host CPU stall, guaranteeing lane `k+1`
    /// cannot overwrite `df2.walk_out_*` before lane `k`'s GPU-direct candidate pack finishes reading it.
    pub fn record_df2_pack_and_wait_on(&self, dst_stream: cudarc::driver::sys::CUstream) {
        let ev = self.df2_pack_ev.get_or_init(CudaEvent::new).raw();
        unsafe {
            let r1 = cudarc::driver::sys::cuEventRecord(ev, self.stream.stream);
            assert_eq!(r1, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuEventRecord(df2_pack_ev): {r1:?}");
            let r2 = cudarc::driver::sys::cuStreamWaitEvent(dst_stream, ev, 0);
            assert_eq!(r2, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(df2_pack_ev): {r2:?}");
        }
    }

    /// Wave 3 (#3) + Wave 4A: CUDA-graphed multi-lane packed DWarp forest verification (`b = 2..=4`,
    /// both `T > 0` real-q and `T == 0` greedy, mixed-temperature batches supported across TP=1..8!).
    /// Caller has already packed each sampled lane's candidate rows into `self.sv_cand[col..]`
    /// via `pack_sv_cand_from_df2`, set `col_drafts[leaf] = -1` at every lane's leaf bonus column,
    /// and built `TreeTopo` with per-column `slot` and `col_pos_start`.
    /// Parameterized by width `n` (one graph per `n` serves arbitrary `b=2..4` lane counts, slot IDs,
    /// positions, and width splits via async H2D of `sc_*` pre-replay).
    /// Returns `(p_of_draft[0..n], resid_tok[0..n])` — for greedy columns (`temps[j] < 1e-6`),
    /// `resid_tok[j]` is exact target argmax!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_forest_sample_rq_dev(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, kv_stride: usize,
        pos_start_max: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        topo: &TreeTopo,
        col_drafts: &[i32], cand_k: usize,
        temps: &[f32], top_ks: &[usize], top_ps: &[f32], min_ps: &[f32],
        seeds: &[u32],
    ) -> (Vec<f32>, Vec<u32>) {
        let cfg = &self.cfg;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert!(n >= 2 && n <= MAX_VERIFY, "forest verify width {n} out of 2..={MAX_VERIFY}");
        assert!(cand_k == 16 || cand_k == 64, "forest cand_k {cand_k} must be 16 or 64");
        assert_eq!(col_drafts.len(), n);
        assert_eq!(temps.len(), n);
        assert_eq!(top_ks.len(), n);
        assert_eq!(top_ps.len(), n);
        assert_eq!(min_ps.len(), n);
        assert_eq!(seeds.len(), n);

        let mut pf = [0.0f32; 3 * MAX_VERIFY];
        let mut ki = [-1i32; 2 * MAX_VERIFY];
        for j in 0..n {
            pf[j] = temps[j];
            pf[MAX_VERIFY + j] = top_ps[j];
            pf[2 * MAX_VERIFY + j] = min_ps[j];
            ki[j] = col_drafts[j];
            ki[MAX_VERIFY + j] = crate::sampler::gpu_top_k(top_ks[j]);
        }

        let use_graph = !cfg.lm_head_fp32
            && ckpt_slot.is_some()
            && self.verify_mask_ptrs().is_none()
            && crate::opts::var(crate::opt!("no-verify-graph")).is_err()
            && self.decode_graphs_supported();
        let gkey = (n, VERIFY_MODE_FOREST, ckpt_slot.unwrap_or(usize::MAX), penalty.is_some(), cand_k, state.graph_epoch);
        if use_graph && self.verify_sample_graphs.lock().unwrap().contains_key(&gkey) {
            let ck = cfg.conv_kernel;
            let slot_ids = topo.slot.as_ref().expect("forest graph requires topo.slot");
            let cps = topo.col_pos_start.as_ref().expect("forest graph requires topo.col_pos_start");
            let mut toks_i32 = [0i32; MAX_VERIFY];
            let mut par_packed = [0i32; MAX_VERIFY];
            for j in 0..n {
                toks_i32[j] = tokens[j] as i32;
                par_packed[j] = (((slot_ids[j] as u32 & 0xFFFF) << 16) | (topo.parent[j] as u32 & 0xFFFF)) as i32;
            }
            unsafe {
                use cudarc::driver::sys::CUdeviceptr;
                let st = self.stream.stream;
                cudarc::driver::result::memcpy_htod_async(*self.sc_tok.device_ptr() as CUdeviceptr, &toks_i32[..n], st).expect("htod forest tok");
                cudarc::driver::result::memcpy_htod_async(*self.sc_pos.device_ptr() as CUdeviceptr, &topo.kv_pos[..n], st).expect("htod forest pos");
                cudarc::driver::result::memcpy_htod_async(*self.sc_rope.device_ptr() as CUdeviceptr, &topo.rope[..n], st).expect("htod forest rope");
                cudarc::driver::result::memcpy_htod_async(*self.sc_slot.device_ptr() as CUdeviceptr, &slot_ids[..n], st).expect("htod forest slot");
                cudarc::driver::result::memcpy_htod_async(*self.sc_pstart.device_ptr() as CUdeviceptr, &cps[..n], st).expect("htod forest pstart");
                cudarc::driver::result::memcpy_htod_async(*self.sc_winsrc.device_ptr() as CUdeviceptr, &topo.winsrc[..n * ck], st).expect("htod forest winsrc");
                cudarc::driver::result::memcpy_htod_async(*self.sc_parent.device_ptr() as CUdeviceptr, &par_packed[..n], st).expect("htod forest parent");
                cudarc::driver::result::memcpy_htod_async(*self.sc_path.device_ptr() as CUdeviceptr, &topo.path[..n * MAX_VERIFY], st).expect("htod forest path");
                cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], st).expect("htod forest pf");
                cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], st).expect("htod forest ki");
                cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], st).expect("htod forest sd");
            }
            {
                let graphs = self.verify_sample_graphs.lock().unwrap();
                graphs.get(&gkey).unwrap().launch();
                VERIFY_GRAPH_REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.sync_stream();
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            return (p_vec[..n].to_vec(), r_vec[..n].iter().map(|&x| x as u32).collect());
        }

        let allow_local = self.can_dist_vocab_tail(n, cfg.lm_head_fp32, self.verify_mask_ptrs().is_some());
        let (logits, residual) = self.verify_forward_core_topo_int(
            pool, tokens, state, 0, kv_stride, pos_start_max, ckpt_slot,
            Some(topo), cfg.lm_head_fp32, false, allow_local, 0,
        );
        pool.release_bf16(residual, self.mtp_hidden_width() * n);

        if let Some(p) = &penalty {
            match &logits {
                VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => self.pen_apply_local_verify(p, d(l), *v_off, *v_local, n),
                VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_forest_sample_rq_dev: f32 not wired"),
                VerifyLogitsInt::Full(VerifyLogits::B16(l)) => self.pen_apply_verify(p, d(l), false, n),
            }
        }

        unsafe {
            use cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(*self.sv_pf.device_ptr() as CUdeviceptr, &pf[..], self.stream.stream).expect("htod forest pf");
            cudarc::driver::result::memcpy_htod_async(*self.sv_ki.device_ptr() as CUdeviceptr, &ki[..], self.stream.stream).expect("htod forest ki");
            cudarc::driver::result::memcpy_htod_async(*self.sv_sd.device_ptr() as CUdeviceptr, &seeds[..n], self.stream.stream).expect("htod forest sd");
        }
        let dptr = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr() as u64;
        let temps_ptr  = dptr(&self.sv_pf);
        let topp_ptr   = temps_ptr + (MAX_VERIFY * 4) as u64;
        let minp_ptr   = temps_ptr + (2 * MAX_VERIFY * 4) as u64;
        let dtok_ptr   = *self.sv_ki.device_ptr() as u64;
        let topk_ptr   = dtok_ptr + (MAX_VERIFY * 4) as u64;
        let cand_ptr   = *self.sv_cand.device_ptr() as u64;
        let smem = ((2 * 64usize + 2 * 256usize) * 4) as u32;
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let gy = ((mask_words_for(vocab) as u32) + 255) / 256;
            match &logits {
                VerifyLogitsInt::Full(VerifyLogits::B16(lg)) => blaunch!(self, "logit_mask_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::Full(VerifyLogits::F32(lg)) => blaunch!(self, "logit_mask_f32_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32)),
                VerifyLogitsInt::LocalB16 { .. } => unreachable!("mask disables allow_local"),
            }
        }
        let depth_packed = if cand_k == 16 { n as i32 } else { ((cand_k as i32) << 16) | (n as i32) };
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, minp_ptr, cand_ptr, temps_ptr, topk_ptr, topp_ptr, n, cand_k, false);
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_forest_sample_rq_dev: f32 not wired"),
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                blaunch!(self, "spec_verify_realq_b", (n as u32,1,1), (256,1,1), smem,
                    (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                     d(&l), dtok_ptr, minp_ptr, cand_ptr,
                     temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                     vocab as i32, depth_packed));
                pool.release_bf16(l, vocab * n);
            }
        }
        self.sync_stream();
        let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
        let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
        if use_graph {
            if let Some(g) = self.capture_verify_sample_graph(
                pool, state, 0, kv_stride, pos_start_max, n, VERIFY_MODE_FOREST, ckpt_slot, penalty.as_ref(), cand_k,
            ) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (p_vec[..n].to_vec(), r_vec[..n].iter().map(|&x| x as u32).collect())
    }
}

impl GpuModel {
    /// End-to-end MTP speculative-decoding probe (single lane, slot 0). Full loop: prefill →
    /// MTP prompt-prime → repeat { draft K-1 → verify K → accept longest prefix → GDN rollback →
    /// re-prime accepted prefix with real hiddens } → compare token-for-token against sequential
    /// greedy on slot 1 (lossless gate). Returns (mtp_tokens, seq_tokens, mtp_tok_s, seq_tok_s,
    /// accept_rate). MTP KV position and RoPE position both track the main model's position.
    /// Mean negative log-likelihood over a token window — the basis of perplexity.
    ///
    /// This is the quality gate for quantization. "The output still looks coherent" is not a gate:
    /// 4-bit round-to-nearest damage shows up as rare-token degradation and long-context drift long
    /// before fluency breaks. Perplexity on held-out text is the standard, sensitive measure, and it
    /// is cheap here — one prefill gives logits for every position at once, and the softmax stays on
    /// device (a [248320, N] logits block would be ~0.5 GB to move per window).
    ///
    /// Position i's logits predict token i+1, so a window of N tokens yields N-1 scored positions.
    pub fn window_nll(&self, pool: &mut Pool, state: &mut BatchGpuState, tokens: &[u32],
                      kv_stride: usize) -> (f64, usize) {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert!(n >= 2, "need at least 2 tokens to score one position");

        self.zero_slot_state(state, 0, kv_stride);
        let (_first, residual) = self.prefill_batch(pool, tokens, state, 0, kv_stride, 0);

        // prefill returns the PRE-final-norm hidden; logits_batch expects post-norm. On qwen4_exp
        // the residual is the hyper-connected stream [n, rw] and the "final norm" is the
        // hyper_connection_mixer (the serving path's branch in prefill_batch_range) — applying
        // rmsnorm_b(final_norm) to it scored NaN on every window.
        let rw = cfg.resid_width();
        let out = pool.get_bf16(h * n);
        if let Some(m) = self.hc_mixer.as_ref() {
            self.hc_pre(pool, &out, None, d(&residual), m, n);
        } else {
            blaunch!(self, "rmsnorm_b", (n as u32,1,1), (1024,1,1), (4096) as u32,
                (d(&out), d(&residual), d(&self.final_norm), h as i32, n as i32, fbits(cfg.rms_eps)));
        }
        pool.release_bf16(residual, rw * n);

        let logits = self.logits_batch(pool, &out, n);
        pool.release_bf16(out, h * n);

        // Score positions 0..n-2 against targets tokens[1..n-1].
        let ns = n - 1;
        let tgt: Vec<i32> = tokens[1..].iter().map(|&t| t as i32).collect();
        let mut tgt_dev = self.dev.alloc_zeros::<i32>(ns).unwrap();
        self.dev.memset_zeros(&mut tgt_dev).unwrap();
        self.dev.htod_sync_copy_into(&tgt, &mut tgt_dev).unwrap();
        let nll = pool.get(ns);
        self.dev.synchronize().unwrap();

        let nthr = 1024u32;
        blaunch!(self, "nll_b", (ns as u32,1,1), (nthr,1,1), (nthr * 4),
            (d(&nll), d(&logits), d(&tgt_dev), vocab as i32, ns as i32));
        pool.release_bf16(logits, vocab * n);
        self.sync_stream();

        let v = self.dev.dtoh_sync_copy(&nll).unwrap();
        pool.release(nll, ns);
        let sum: f64 = v.iter().take(ns).map(|&x| x as f64).sum();
        (sum, ns)
    }

    /// DEBUG PROBE (MoE correctness oracle). Run `moe_batch` for the FIRST MoE layer on a caller-given
    /// input `x_host` [hidden*batch] (col-major, bf16) and return `(layer_index, output [hidden*batch])`.
    /// A numpy reference over that layer's checkpoint weights + the same input validates the block.
    pub fn probe_moe(&self, x_host: &[half::bf16], batch: usize) -> (usize, Vec<half::bf16>) {
        let (li, moe) = self.layers.iter().enumerate()
            .find_map(|(i, l)| match &l.mlp { Ffn::Moe(m) => Some((i, m)), _ => None })
            .expect("no MoE layer in this model");
        let mut pool = Pool::new(self.dev.clone());
        let x = self.dev.htod_sync_copy(x_host).unwrap();
        let ReduceOut::Full(out) = self.moe_batch(&mut pool, &x, moe, batch, false) else {
            unreachable!("AR landing 2: the MoE probe never fuses")
        };
        let ov = self.dev.dtoh_sync_copy(&out).unwrap();
        self.sync_stream();
        (li, ov)
    }
}

impl GpuModel {
    /// DEBUG PROBE (cross-model spec-decode acceptance study). Teacher-force `tokens` and return the
    /// per-position greedy argmax: `pred[i] = argmax(logits at position i)` = the model's greedy
    /// next-token given `tokens[..=i]`, for i in 0..n. Mirrors `window_nll` exactly (same prefill +
    /// logits) but reads out argmax via the existing `argmax_b` kernel instead of scoring NLL. Purely
    /// observational — no serving path, no behaviour change. Used by `--dump-argmax`.
    pub fn window_argmax(&self, pool: &mut Pool, state: &mut BatchGpuState, tokens: &[u32],
                         kv_stride: usize) -> Vec<u32> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        assert!(n >= 1, "need at least 1 token");

        self.zero_slot_state(state, 0, kv_stride);
        let (_first, residual) = self.prefill_batch(pool, tokens, state, 0, kv_stride, 0);

        let out = pool.get_bf16(h * n);
        blaunch!(self, "rmsnorm_b", (n as u32,1,1), (1024,1,1), (4096) as u32,
            (d(&out), d(&residual), d(&self.final_norm), h as i32, n as i32, fbits(cfg.rms_eps)));
        pool.release_bf16(residual, h * n);

        let logits = self.logits_batch(pool, &out, n);
        pool.release_bf16(out, h * n);

        let mut tok_dev = self.dev.alloc_zeros::<i32>(n).unwrap();
        self.dev.memset_zeros(&mut tok_dev).unwrap();
        let block = 1024u32;
        blaunch!(self, "argmax_b", (n as u32,1,1), (block,1,1), (block*8),
            (*tok_dev.device_ptr() as u64, d(&logits), vocab as i32, n as i32));
        pool.release_bf16(logits, vocab * n);
        self.sync_stream();

        let ids = self.dev.dtoh_sync_copy(&tok_dev).unwrap();
        ids.into_iter().take(n).map(|x| x as u32).collect()
    }
}
