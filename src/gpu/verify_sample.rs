//! `impl GpuModel`: sampled verify (`verify_forward_sample*`), window NLL / argmax helpers and `probe_moe`.
//! Greedy MTP stays bitwise lossless; stochastic paths do not touch `mtp_lane_step` (AGENTS.md section 2.7). Map: `mod.rs`.

use super::*;

/// Phase Q4 / FN2: Unified speculative serving profile (`--spec-profile exact|fast` + overrides).
/// Default (`exact`): 100% lossless full MoE routing, exact Sun Block Verification (`T > 0`),
/// and exact argmax (`T == 0`). Opt-in (`fast`): budgeted expert sharing (`--moe-budget` with
/// Parseval/James-Stein renorm) + gated relaxed acceptance on both `T == 0` and `T > 0`.
#[derive(Clone, Copy, Debug)]
pub struct SpecProfileCfg {
    pub fast: bool,
    pub moe_per_req: usize,
    pub moe_max_cap: usize,
    pub moe_keep: usize,
    pub moe_parseval: bool,
    pub moe_parseval_beta: f32,
    pub accept_top_k: usize,
    pub accept_margin: f32,
    pub accept_soft: f32,
    pub soft_gate_k: usize,
    pub soft_gate_margin: f32,
}

impl SpecProfileCfg {
    #[inline]
    pub fn moe_budget_active(&self) -> bool {
        self.moe_max_cap > 0
    }

    #[inline]
    pub fn budget_for_lanes(&self, n_lanes: usize) -> usize {
        if self.moe_max_cap == 0 {
            return 0;
        }
        let nl = n_lanes.max(1);
        if self.moe_per_req == 0 {
            self.moe_max_cap
        } else {
            self.moe_max_cap.min(self.moe_per_req.saturating_mul(nl)).max(self.moe_keep.max(1))
        }
    }

    /// Pack `(relax_packed, greedy_top_k)` for `spec_verify_dist_b` + `spec_block_verify_b`.
    /// Returns `(0, 1)` when strictly exact lossless.
    #[inline]
    pub fn pack_relax(&self) -> (i64, usize) {
        let g_active = self.accept_top_k > 1 && self.accept_margin > 0.0;
        let s_active = self.accept_soft > 0.0;
        if !g_active && !s_active {
            return (0i64, 1usize);
        }
        let gk = if g_active { self.accept_top_k.min(64) } else { 1 };
        let m_f16 = half::f16::from_f32(if g_active { self.accept_margin.clamp(0.0, 64.0) } else { 0.0 }).to_bits() as u64;
        let s_f16 = half::f16::from_f32(if s_active { self.accept_soft.clamp(0.0, 8.0) } else { 0.0 }).to_bits() as u64;
        let sgk = if s_active { self.soft_gate_k.min(64) as u64 } else { 0u64 };
        let sgm_f16 = half::f16::from_f32(if s_active { self.soft_gate_margin.clamp(0.0, 64.0) } else { 0.0 }).to_bits() as u64;
        let packed = (gk as u64 & 0xFF)
            | ((m_f16 & 0xFFFF) << 8)
            | ((s_f16 & 0xFFFF) << 24)
            | ((sgk & 0xFF) << 40)
            | ((sgm_f16 & 0xFFFF) << 48);
        (packed as i64, gk)
    }
}

fn parse_budget_spec(raw: &str, default_per_req: usize, default_max: usize) -> (usize, usize) {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("auto") || s.is_empty() {
        return (default_per_req, default_max);
    }
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return (0, 0);
    }
    if let Some((a, b)) = s.split_once(':') {
        let p = a.trim().parse::<usize>().unwrap_or(default_per_req);
        let m = b.trim().parse::<usize>().unwrap_or(default_max);
        return (p, m);
    }
    let m = s.parse::<usize>().unwrap_or(default_max);
    (0, m)
}

fn parse_soft_gate(raw: &str, default_k: usize, default_m: f32) -> (usize, f32) {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("auto") || s.is_empty() {
        return (default_k, default_m);
    }
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return (0, 0.0);
    }
    if let Some((a, b)) = s.split_once(':') {
        let k = a.trim().parse::<usize>().unwrap_or(default_k);
        let m = b.trim().parse::<f32>().unwrap_or(default_m);
        return (k, m);
    }
    (default_k, default_m)
}

pub fn spec_profile_cfg(is_exl3: bool) -> SpecProfileCfg {
    static CFG_Q4: std::sync::OnceLock<SpecProfileCfg> = std::sync::OnceLock::new();
    static CFG_EXL3: std::sync::OnceLock<SpecProfileCfg> = std::sync::OnceLock::new();
    let slot = if is_exl3 { &CFG_EXL3 } else { &CFG_Q4 };
    *slot.get_or_init(|| {
        let fast = crate::opts::get(crate::opt!("spec-profile"))
            .map(|v| v.trim().eq_ignore_ascii_case("fast"))
            .unwrap_or(false);
        let (def_pr, def_max) = if fast {
            if is_exl3 { (18usize, 40usize) } else { (16usize, 48usize) }
        } else {
            (0usize, 0usize)
        };
        let (moe_per_req, moe_max_cap) = crate::opts::get(crate::opt!("moe-budget"))
            .map(|v| parse_budget_spec(&v, def_pr, def_max))
            .unwrap_or((def_pr, def_max));
        let moe_keep = crate::opts::ranged(crate::opt!("moe-keep"))
            .map(|v| v as usize)
            .unwrap_or(4);
        let (moe_parseval, moe_parseval_beta) = match crate::opts::get(crate::opt!("moe-parseval")) {
            Some(v) if v.trim().eq_ignore_ascii_case("off") || v.trim().eq_ignore_ascii_case("none") => (false, 0.0f32),
            Some(v) => (true, v.trim().parse::<f32>().unwrap_or(-0.25f32)),
            None => (true, -0.25f32),
        };
        let def_ak = if fast { 3usize } else { 1usize };
        let def_am = if fast { 2.0f32 } else { 0.0f32 };
        let def_as = if fast { 0.35f32 } else { 0.0f32 };
        let (def_gk, def_gm) = if fast { (3usize, 2.0f32) } else { (0usize, 0.0f32) };

        let accept_top_k = crate::opts::get(crate::opt!("accept-top-k"))
            .and_then(|v| if v.trim().eq_ignore_ascii_case("auto") { None } else { v.trim().parse::<usize>().ok() })
            .unwrap_or(def_ak);
        let accept_margin = crate::opts::get(crate::opt!("accept-margin"))
            .and_then(|v| if v.trim().eq_ignore_ascii_case("auto") { None } else { v.trim().parse::<f32>().ok() })
            .unwrap_or(def_am);
        let accept_soft = crate::opts::get(crate::opt!("accept-soft"))
            .and_then(|v| if v.trim().eq_ignore_ascii_case("auto") { None } else { v.trim().parse::<f32>().ok() })
            .unwrap_or(def_as);
        let (soft_gate_k, soft_gate_margin) = crate::opts::get(crate::opt!("accept-soft-gate"))
            .map(|v| parse_soft_gate(&v, def_gk, def_gm))
            .unwrap_or((def_gk, def_gm));

        let cfg = SpecProfileCfg {
            fast, moe_per_req, moe_max_cap, moe_keep, moe_parseval, moe_parseval_beta,
            accept_top_k, accept_margin, accept_soft, soft_gate_k, soft_gate_margin,
        };
        if cfg.fast || cfg.moe_budget_active() || cfg.pack_relax().0 != 0 {
            let tok_ver = !is_exl3
                && crate::opts::get(crate::opt!("spec-verify"))
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("token"));
            crate::reprintln!(
                "[spec-profile] {} profile ENGAGED: moe_budget={}:{} (keep={}, parseval={}:{:.2}), greedy_relax=top-{}:{:.1}, sampled_soft={:.2} (gate={}:{:.1}){}",
                if cfg.fast { "FAST (explicit opt-in)" } else { "CUSTOM" },
                cfg.moe_per_req, cfg.moe_max_cap, cfg.moe_keep,
                if cfg.moe_parseval { "on" } else { "off" }, cfg.moe_parseval_beta,
                cfg.accept_top_k, cfg.accept_margin, cfg.accept_soft,
                cfg.soft_gate_k, cfg.soft_gate_margin,
                if tok_ver && cfg.pack_relax().0 != 0 {
                    " [NOTE: --spec-verify token disables relaxed accept; remove --spec-verify token to enable]"
                } else { "" }
            );
        }
        cfg
    })
}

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
        self.set_verify_moe_budget(1);

        let all_q1 = draft_qprobs.iter().all(|&q| (q - 1.0).abs() < 1e-6);
        let use_blk = self.spec_verify_block_enabled() && t20_out.is_none() && all_q1;
        let graph_rk: usize = if use_blk { 1 } else { 0 };
        let use_graph = t20_out.is_none()
            && self.verify_mask_ptrs().is_none()
            && crate::opts::var(crate::opt!("no-verify-graph")).is_err()
            && self.decode_graphs_supported();
        let gkey = (n, 0usize, ckpt_slot.unwrap_or(usize::MAX), penalty.is_some(), graph_rk, state.graph_epoch);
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
            if use_blk {
                let (relax, _) = self.spec_relax_packed();
                self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], 0, relax);
            }
            self.sync_stream();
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
            if use_blk {
                let blk = self.sv_block_bufs();
                let nacc_v = self.dev.dtoh_sync_copy(&blk.out_nacc).unwrap();
                let term_v = self.dev.dtoh_sync_copy(&blk.out_term).unwrap();
                let nacc = nacc_v[0] as usize;
                let term = term_v[0] as u32;
                return (VerifySample { p_of_draft: Vec::new(), resid_tok: Vec::new(), bonus_tok: term, block_result: Some((nacc, term)) }, vout);
            }
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
            let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
            let bonus_tok = r_vec[n - 1] as u32;
            return (VerifySample { p_of_draft, resid_tok, bonus_tok, block_result: None }, vout);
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
                if use_blk {
                    let (relax, greedy_k) = self.spec_relax_packed();
                    self.dist_spec_verify_dist_bf16(d(&l), v_off, v_local, minp_ptr, temps_ptr, topk_ptr, topp_ptr, n, greedy_k);
                    self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], 0, relax);
                } else {
                    self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, minp_ptr, 0u64, temps_ptr, topk_ptr, topp_ptr, n, 0, false);
                }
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
                if use_blk {
                    let blk = self.sv_block_bufs();
                    let (relax, greedy_k) = self.spec_relax_packed();
                    let dk_packed = ((greedy_k as i32) << 16) | (n as i32);
                    blaunch!(self, "spec_verify_dist_b", (n as u32,1,1), (256,1,1), 0,
                        (*blk.dist_packed.device_ptr() as u64, *blk.dist_n.device_ptr() as u64,
                         d(&l), minp_ptr, temps_ptr, topk_ptr, topp_ptr,
                         vocab as i32, dk_packed));
                    self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], 0, relax);
                } else {
                    blaunch!(self, "spec_verify_b", (n as u32,1,1), (256,1,1), smem,
                        (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                         d(&l), dtok_ptr, minp_ptr,
                         temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                         vocab as i32, n as i32));
                }
                pool.release_bf16(l, vocab*n);
            }
        }
        self.sync_stream();

        if use_blk {
            let blk = self.sv_block_bufs();
            let nacc_v = self.dev.dtoh_sync_copy(&blk.out_nacc).unwrap();
            let term_v = self.dev.dtoh_sync_copy(&blk.out_term).unwrap();
            let nacc = nacc_v[0] as usize;
            let term = term_v[0] as u32;
            if use_graph {
                if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, 0, ckpt_slot, penalty.as_ref(), graph_rk) {
                    self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
                }
            }
            return (VerifySample { p_of_draft: Vec::new(), resid_tok: Vec::new(), bonus_tok: term, block_result: Some((nacc, term)) }, residual);
        }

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
            if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, 0, ckpt_slot, penalty.as_ref(), graph_rk) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (VerifySample { p_of_draft, resid_tok, bonus_tok, block_result: None }, residual)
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
    /// Whether Sun et al. Exact Block Verification (`--spec-verify block`, default on TP=1..8)
    /// is enabled for speculative verification (both exact lossless `T > 0` and opt-in `--spec-profile fast`).
    pub fn spec_verify_block_enabled(&self) -> bool {
        if self.cfg.lm_head_fp32 || self.tp_world() > 8 {
            return false;
        }
        // NUMERICS-BITWISE: block verification decides a whole block jointly (bytes follow the split).
        if crate::exl3_forward::numerics_bitwise() {
            return false;
        }
        static BLK_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *BLK_ON.get_or_init(|| {
            crate::opts::get(crate::opt!("spec-verify"))
                .map(|v| !v.trim().eq_ignore_ascii_case("token"))
                .unwrap_or(true)
        })
    }

    /// Phase Q4: Parsed speculative serving profile (`--spec-profile exact|fast` + overrides).
    /// Shared across both Qwen4 (`is_exl3=false`) and Flash-Next (`is_exl3=true`).
    pub fn spec_profile_cfg(is_exl3: bool) -> SpecProfileCfg {
        spec_profile_cfg(is_exl3)
    }

    /// Effective per-verify MoE expert cap for `n_lanes` concurrent requests (`0` = disabled).
    pub fn moe_budget_for_lanes(&self, n_lanes: usize) -> usize {
        spec_profile_cfg(false).budget_for_lanes(n_lanes)
    }

    /// Effective c=1 MoE expert cap (`Some(cap)` when `--moe-budget` is active, else `None`).
    pub fn moe_budget_c1(&self) -> Option<usize> {
        let b = self.moe_budget_for_lanes(1);
        if b > 0 { Some(b) } else { None }
    }

    /// Lazily allocate the 1-element device `int` holding this verify replay's `--moe-budget` cap.
    pub(crate) fn moe_budget_dev_buf(&self) -> &cudarc::driver::CudaSlice<i32> {
        self.moe_budget_dev.get_or_init(|| {
            let init = self.moe_budget_for_lanes(1) as i32;
            self.dev.htod_sync_copy(&[init]).expect("moe_budget_dev alloc")
        })
    }

    /// Asynchronously stage this verify replay's MoE budget cap (`min(max_cap, per_req * n_lanes)`)
    /// into `self.moe_budget_dev` (zero-sync, CUDA-graph replay safe).
    pub(crate) fn set_verify_moe_budget(&self, n_lanes: usize) {
        let cap = self.moe_budget_for_lanes(n_lanes);
        if cap == 0 {
            return;
        }
        let buf = self.moe_budget_dev_buf();
        let val = [cap as i32];
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                *buf.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                &val,
                self.stream.stream,
            ).expect("htod moe_budget_dev");
        }
    }

    /// Packed relaxed-acceptance parameters `(relax_packed, greedy_top_k)` for `spec_block_verify_b`.
    /// Default (`--spec-profile exact`): `(0, 1)` -> 100% lossless exact Sun Alg. 2 & exact greedy argmax!
    pub fn spec_relax_packed(&self) -> (i64, usize) {
        spec_profile_cfg(false).pack_relax()
    }

    pub(super) fn sv_block_bufs(&self) -> &SvBlockBufs {
        self.sv_blk.get_or_init(|| SvBlockBufs {
            dist_packed: self.dev.alloc_zeros::<u64>(MAX_VERIFY * 64).expect("sv_blk dist_packed"),
            dist_n: self.dev.alloc_zeros::<i32>(MAX_VERIFY).expect("sv_blk dist_n"),
            lane_meta: self.dev.alloc_zeros::<i32>(MAX_VERIFY * 2).expect("sv_blk lane_meta"),
            lane_seeds: self.dev.alloc_zeros::<u32>(MAX_VERIFY).expect("sv_blk lane_seeds"),
            out_nacc: self.dev.alloc_zeros::<i32>(MAX_VERIFY).expect("sv_blk out_nacc"),
            out_term: self.dev.alloc_zeros::<i32>(MAX_VERIFY).expect("sv_blk out_term"),
        })
    }

    /// Run `spec_block_verify_b` on device over `sv_blk.dist_{packed,n}` for `n_lanes` chains
    /// (both single-lane Chain and multi-lane Forest) with ZERO extra stream syncs.
    pub(super) fn launch_spec_block_verify(
        &self, lane_starts: &[usize], lane_lens: &[usize], lane_seeds: &[u32],
        cand_k: usize, relax_packed: i64,
    ) {
        let nl = lane_starts.len();
        debug_assert!(nl >= 1 && nl <= MAX_VERIFY);
        let blk = self.sv_block_bufs();
        let mut meta = [0i32; MAX_VERIFY * 2];
        for l in 0..nl {
            meta[2 * l] = lane_starts[l] as i32;
            meta[2 * l + 1] = lane_lens[l] as i32;
        }
        unsafe {
            use cudarc::driver::sys::CUdeviceptr;
            cudarc::driver::result::memcpy_htod_async(
                *blk.lane_meta.device_ptr() as CUdeviceptr, &meta[..nl * 2], self.stream.stream,
            ).expect("htod sv_blk lane_meta");
            cudarc::driver::result::memcpy_htod_async(
                *blk.lane_seeds.device_ptr() as CUdeviceptr, &lane_seeds[..nl], self.stream.stream,
            ).expect("htod sv_blk lane_seeds");
        }
        let dtok_ptr = *self.sv_ki.device_ptr() as u64;
        let temps_ptr = *self.sv_pf.device_ptr() as u64;
        let cand_ptr = if cand_k > 0 { *self.sv_cand.device_ptr() as u64 } else { 0u64 };
        let ckl = ((cand_k as i32) << 16) | (nl as i32);
        blaunch!(self, "spec_block_verify_b", (nl as u32, 1, 1), (32, 1, 1), 0,
            (*blk.out_nacc.device_ptr() as u64, *blk.out_term.device_ptr() as u64,
             *blk.dist_packed.device_ptr() as u64, *blk.dist_n.device_ptr() as u64,
             cand_ptr, dtok_ptr, temps_ptr,
             *blk.lane_meta.device_ptr() as u64, *blk.lane_seeds.device_ptr() as u64,
             ckl, relax_packed));
    }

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
                    // SPMD-invariant across 2D EP×IT ranks (TP=3/6/8): variable-rate VeloQ1 packs
                    // have slightly different rank-local `tfq5.avg_bpw()` per EP half (e.g. 2.24
                    // vs 2.25 on 2xEP), which would diverge adaptive DWarp block selection across
                    // ranks. Always prefer the pack-global BPW from config.json / quant_manifest.json.
                    self.tfq5_global_bpw.unwrap_or_else(|| tfq5.avg_bpw())
                } else {
                    match &moe.gate_up {
                        W::Nvfp4 { .. } | W::Nvfp4Raw { .. } => 4.35f32,
                        W::Fp8 { .. } | W::Fp8Blk { .. } => 7.20f32,
                        W::Bf16(_) => 13.50f32,
                        W::Bf12 { .. } => 10.20f32,
                    }
                };
                bpw_sum += bpw;
                moe_n += 1;
            }
        }
        let bpw_scale = if moe_n > 0 { (bpw_sum / moe_n as f32) / 3.0f32 } else { 1.0f32 };
        let kv_scale = if self.cfg.is_q4() && self.cfg.indexer_budget > 0 {
            // Phase Q3: Qwen4 QSA with `_gq` GQA-packed decode/verify is O(1) capped at 2,051 keys
            // (~0.68 ms across all 10 QSA layers regardless of 2K..1M context length!).
            0.15f32
        } else if self.kv_k8v4 {
            1.00f32
        } else if self.kv_k8v8 {
            1.25f32
        } else if self.kv_sealkv || self.kv_tq || self.kv_quant {
            0.70f32
        } else {
            1.75f32
        };
        // Phase Q3: 131K NVFP4 draft shortlist cuts fixed draft overhead by ~1.5 ms on TP=1
        // (only when trunk lm_head is not W::Nvfp4, matching `want_shortlist` in df2_capture.rs).
        let fixed_adj = if tp_world == 1 && self.df2_shortlist_rows() > 0 && !matches!(self.lm_head, Some(W::Nvfp4 { .. })) {
            (fixed_ms - 1.5f32).max(12.0f32)
        } else {
            fixed_ms
        };
        (fixed_adj, base_ms_per_exp * bpw_scale, base_attn_8k_ms * kv_scale)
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
        self.set_verify_moe_budget(1);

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
            let use_blk = self.spec_verify_block_enabled() && t20_out.is_none();
            if use_blk {
                let (relax, _) = self.spec_relax_packed();
                self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], cand_k, relax);
            }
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
            if use_blk {
                // Phase P0: coalesce 3 host-GPU syncs into ONE stream sync after async DtoH!
                let blk = self.sv_block_bufs();
                let mut nacc_h = [0i32; 1];
                let mut term_h = [0i32; 1];
                unsafe {
                    cudarc::driver::result::memcpy_dtoh_async(
                        &mut nacc_h, *blk.out_nacc.device_ptr() as cudarc::driver::sys::CUdeviceptr, self.stream.stream,
                    ).expect("dtoh blk nacc");
                    cudarc::driver::result::memcpy_dtoh_async(
                        &mut term_h, *blk.out_term.device_ptr() as cudarc::driver::sys::CUdeviceptr, self.stream.stream,
                    ).expect("dtoh blk term");
                }
                self.sync_stream();
                let nacc = nacc_h[0] as usize;
                let term = term_h[0] as u32;
                return (VerifySample { p_of_draft: Vec::new(), resid_tok: Vec::new(), bonus_tok: term, block_result: Some((nacc, term)) }, vout);
            }
            self.sync_stream();
            let p_vec = self.dev.dtoh_sync_copy(&self.sv_p).unwrap();
            let r_vec = self.dev.dtoh_sync_copy(&self.sv_r).unwrap();
            let p_of_draft: Vec<f32> = p_vec[..n - 1].to_vec();
            let resid_tok: Vec<u32> = r_vec[..n - 1].iter().map(|&x| x as u32).collect();
            let bonus_tok = r_vec[n - 1] as u32;
            return (VerifySample { p_of_draft, resid_tok, bonus_tok, block_result: None }, vout);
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
        let use_blk = self.spec_verify_block_enabled() && t20_out.is_none();
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                if use_blk {
                    let (relax, greedy_k) = self.spec_relax_packed();
                    self.dist_spec_verify_dist_bf16(d(&l), v_off, v_local, qprob_ptr, temps_ptr, topk_ptr, topp_ptr, n, greedy_k);
                    self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], cand_k, relax);
                } else {
                    self.dist_spec_verify_bf16(d(&l), v_off, v_local, dtok_ptr, qprob_ptr, cand_ptr, temps_ptr, topk_ptr, topp_ptr, n, cand_k, false);
                }
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(_)) => panic!("verify_forward_sample_rq: f32 arm not wired"),
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                if let Some((tbl, scr)) = dump_ptrs {
                    blaunch!(self, "df2_topk20_dump_b", (n as u32,1,1), (256,1,1), smem,
                        (tbl, scr, d(&l), temps_ptr, topk_ptr, topp_ptr, qprob_ptr, vocab as i32, n as i32));
                }
                if use_blk {
                    let blk = self.sv_block_bufs();
                    let (relax, greedy_k) = self.spec_relax_packed();
                    let dk_packed = ((greedy_k as i32) << 16) | (n as i32);
                    blaunch!(self, "spec_verify_dist_b", (n as u32,1,1), (256,1,1), 0,
                        (*blk.dist_packed.device_ptr() as u64, *blk.dist_n.device_ptr() as u64,
                         d(&l), qprob_ptr, temps_ptr, topk_ptr, topp_ptr,
                         vocab as i32, dk_packed));
                    self.launch_spec_block_verify(&[0], &[n], &[seeds[0]], cand_k, relax);
                } else {
                    blaunch!(self, "spec_verify_realq_b", (n as u32,1,1), (256,1,1), smem,
                        (*self.sv_p.device_ptr() as u64, *self.sv_r.device_ptr() as u64,
                         d(&l), dtok_ptr, qprob_ptr, cand_ptr,
                         temps_ptr, topk_ptr, topp_ptr, *self.sv_sd.device_ptr() as u64,
                         vocab as i32, depth_packed));
                }
                pool.release_bf16(l, vocab*n);
            }
        }
        self.sync_stream();

        if use_blk {
            let blk = self.sv_block_bufs();
            let nacc_v = self.dev.dtoh_sync_copy(&blk.out_nacc).unwrap();
            let term_v = self.dev.dtoh_sync_copy(&blk.out_term).unwrap();
            let nacc = nacc_v[0] as usize;
            let term = term_v[0] as u32;
            if use_graph {
                if let Some(g) = self.capture_verify_sample_graph(pool, state, slot, kv_stride, pos_start, n, 0, ckpt_slot, penalty.as_ref(), cand_k) {
                    self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
                }
            }
            return (VerifySample { p_of_draft: Vec::new(), resid_tok: Vec::new(), bonus_tok: term, block_result: Some((nacc, term)) }, residual);
        }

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
        (VerifySample { p_of_draft, resid_tok, bonus_tok, block_result: None }, residual)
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
        self.set_verify_moe_budget(1);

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
        let nl = topo.slot.as_ref().map(|s| {
            let mut u = s.clone(); u.sort_unstable(); u.dedup(); u.len().max(1)
        }).unwrap_or(1);
        self.set_verify_moe_budget(nl);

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

    /// Phase Q3: Multi-lane Forest verify with Sun et al. Exact Block Verification (`--spec-verify block`),
    /// 100% CUDA-graphed (`spec_verify_dist_b` inside graph + 1-warp/lane `spec_block_verify_b` before
    /// the single stream sync). Returns `(nacc, terminal_tok)` per lane (exact Sun Alg. 2 for sampled
    /// lanes, exact argmax for greedy lanes, or opt-in `--spec-profile fast` relaxed accept).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_forward_forest_sample_rq_dev_block(
        &self, pool: &mut Pool, tokens: &[u32],
        state: &mut BatchGpuState, kv_stride: usize,
        pos_start_max: usize, ckpt_slot: Option<usize>,
        penalty: Option<VerifyPenalty>,
        topo: &TreeTopo,
        col_drafts: &[i32], cand_k: usize,
        temps: &[f32], top_ks: &[usize], top_ps: &[f32], min_ps: &[f32],
        seeds: &[u32],
        lane_starts: &[usize], lane_lens: &[usize], lane_seeds: &[u32],
    ) -> Vec<(usize, u32)> {
        let cfg = &self.cfg;
        let vocab = cfg.vocab_size;
        let n = tokens.len();
        let nl = lane_starts.len();
        assert!(n >= 2 && n <= MAX_VERIFY);
        self.set_verify_moe_budget(nl);
        let (relax, greedy_k) = self.spec_relax_packed();
        let _ = self.sv_block_bufs();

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
            self.launch_spec_block_verify(lane_starts, lane_lens, lane_seeds, cand_k, relax);
            self.sync_stream();
            let blk = self.sv_block_bufs();
            let nacc_v = self.dev.dtoh_sync_copy(&blk.out_nacc).unwrap();
            let term_v = self.dev.dtoh_sync_copy(&blk.out_term).unwrap();
            return (0..nl).map(|l| (nacc_v[l] as usize, term_v[l] as u32)).collect();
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
                VerifyLogitsInt::Full(VerifyLogits::B16(l)) => self.pen_apply_verify(p, d(l), false, n),
                VerifyLogitsInt::Full(VerifyLogits::F32(l)) => self.pen_apply_verify(p, d(l), true, n),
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
        if let Some((mw, mf)) = self.verify_mask_ptrs() {
            let gy = ((mask_words_for(vocab) as u32) + 255) / 256;
            if let VerifyLogitsInt::Full(VerifyLogits::B16(lg)) = &logits {
                blaunch!(self, "logit_mask_b", (n as u32, gy, 1), (256,1,1), 0,
                    (d(lg), mw, mf, vocab as i32, n as i32));
            }
        }
        match logits {
            VerifyLogitsInt::LocalB16 { buf: l, v_off, v_local } => {
                self.dist_spec_verify_dist_bf16(d(&l), v_off, v_local, minp_ptr, temps_ptr, topk_ptr, topp_ptr, n, greedy_k);
                pool.release_bf16(l, v_local * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::B16(l)) => {
                let blk = self.sv_block_bufs();
                let dk_packed = ((greedy_k as i32) << 16) | (n as i32);
                blaunch!(self, "spec_verify_dist_b", (n as u32,1,1), (256,1,1), 0,
                    (*blk.dist_packed.device_ptr() as u64, *blk.dist_n.device_ptr() as u64,
                     d(&l), minp_ptr, temps_ptr, topk_ptr, topp_ptr,
                     vocab as i32, dk_packed));
                pool.release_bf16(l, vocab * n);
            }
            VerifyLogitsInt::Full(VerifyLogits::F32(_)) => {
                panic!("verify_forward_forest_sample_rq_dev_block requires B16 logits");
            }
        }
        self.launch_spec_block_verify(lane_starts, lane_lens, lane_seeds, cand_k, relax);
        self.sync_stream();
        let blk = self.sv_block_bufs();
        let nacc_v = self.dev.dtoh_sync_copy(&blk.out_nacc).unwrap();
        let term_v = self.dev.dtoh_sync_copy(&blk.out_term).unwrap();
        if use_graph {
            if let Some(g) = self.capture_verify_sample_graph(
                pool, state, 0, kv_stride, pos_start_max, n, VERIFY_MODE_FOREST, ckpt_slot, penalty.as_ref(), cand_k,
            ) {
                self.verify_sample_graphs.lock().unwrap().insert(gkey, g);
            }
        }
        (0..nl).map(|l| (nacc_v[l] as usize, term_v[l] as u32)).collect()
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

#[cfg(test)]
mod sun_block_verify_tests {
    use super::*;

    /// Rigorous Monte Carlo proof that `spec_verify_dist_b` + `spec_block_verify_b` (Sun et al.,
    /// arXiv 2403.10444 Algorithm 2) preserves the EXACT joint target distribution `P(x_0, x_1)`
    /// across arbitrary mismatched proposal `Q != P` while achieving strictly higher expected
    /// accepted length than standard Leviathan token-by-token verification!
    #[test]
    fn sun_block_verify_distribution_exact() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = ["spec_verify_dist_b", "spec_block_verify_b"];
        dev.load_ptx(ptx, "gpu_batch_sun_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_sun_t", n).unwrap();

        // 2-step chain (extent = 2, depth = 3 columns: col 0, col 1, bonus col 2), V = 8 tokens.
        // Deliberately construct P0 != Q0 and P1 != Q1 where Q0 slightly overestimates token 0
        // (p0/q0 < 1) while Q1 underestimates token 1 (p1/q1 > 1) so Block Verification rescues
        // token 0 using column 1's excess ratio, boosting E[tau] while remaining 100% EXACT!
        let vocab = 8usize;
        let extent = 2usize;
        let depth = extent + 1;
        let cand_k = 8usize;

        // Exact target distributions P_0, P_1 (independent of x_0 for clean joint verification) and P_2:
        let p_laws: [[f32; 8]; 3] = [
            [0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02],
            [0.50, 0.20, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02],
            [0.40, 0.30, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03],
        ];
        let q_laws: [[f32; 8]; 2] = [
            [0.50, 0.15, 0.10, 0.08, 0.07, 0.04, 0.03, 0.03], // overestimates tok 0 (0.35/0.50=0.70)
            [0.25, 0.35, 0.15, 0.10, 0.05, 0.04, 0.03, 0.03], // underestimates tok 0 (0.50/0.25=2.0!)
        ];

        // Build BF16 logits `ln(p)` -> run `spec_verify_dist_b` once to populate `dist_packed` & `dist_n`!
        let mut logits_h = vec![bf16::from_f32(0.0); depth * vocab];
        for j in 0..depth {
            for t in 0..vocab {
                logits_h[j * vocab + t] = bf16::from_f32(p_laws[j][t].ln());
            }
        }
        let logits_d = dev.htod_sync_copy(&logits_h).unwrap();
        let temps_d = dev.htod_sync_copy(&vec![1.0f32; depth]).unwrap();
        let topks_d = dev.htod_sync_copy(&vec![64i32; depth]).unwrap();
        let topps_d = dev.htod_sync_copy(&vec![1.0f32; depth]).unwrap();
        let minps_d = dev.htod_sync_copy(&vec![0.0f32; depth]).unwrap();
        let dist_p_d = dev.alloc_zeros::<u64>(depth * 64).unwrap();
        let dist_n_d = dev.alloc_zeros::<i32>(depth).unwrap();
        unsafe {
            f("spec_verify_dist_b").launch(
                LaunchConfig { grid_dim: (depth as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*dist_p_d.device_ptr() as u64, *dist_n_d.device_ptr() as u64,
                 *logits_d.device_ptr() as u64, *minps_d.device_ptr() as u64,
                 *temps_d.device_ptr() as u64, *topks_d.device_ptr() as u64,
                 *topps_d.device_ptr() as u64, vocab as i32, ((1i32 << 16) | depth as i32)),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let dist_p_h = dev.dtoh_sync_copy(&dist_p_d).unwrap();
        let dist_n_h = dev.dtoh_sync_copy(&dist_n_d).unwrap();
        // Extract exact quantized P_0, P_1 from `dist_packed` (exact BF16-rounded target law).
        let mut p_exact = [[0.0f64; 8]; 2];
        for j in 0..2 {
            for s in 0..dist_n_h[j] as usize {
                let pk = dist_p_h[j * 64 + s];
                let tok = (pk & 0xFFFF_FFFF) as usize;
                let pr = f32::from_bits((pk >> 32) as u32) as f64;
                p_exact[j][tok] = pr;
            }
        }

        // Batch N_TRIALS = 40,000 independent trials in ONE GPU launch (`n_lanes = 2000` x 20 rounds)!
        let n_lanes = 2000usize;
        let n_rounds = 20usize;
        let total_trials = n_lanes * n_rounds;

        // Replicate `dist_packed` / `dist_n` / `cand` / `temps` across `n_lanes` chains of length `depth`!
        let mut big_dist = vec![0u64; n_lanes * depth * 64];
        let mut big_dn = vec![0i32; n_lanes * depth];
        let mut big_cand = vec![0u64; n_lanes * depth * cand_k];
        let mut big_temps = vec![1.0f32; n_lanes * depth];
        let mut lane_meta = vec![0i32; n_lanes * 2];
        for l in 0..n_lanes {
            lane_meta[2 * l] = (l * depth) as i32;
            lane_meta[2 * l + 1] = depth as i32;
            for j in 0..depth {
                let col = l * depth + j;
                big_dn[col] = dist_n_h[j];
                for s in 0..64 { big_dist[col * 64 + s] = dist_p_h[j * 64 + s]; }
                if j < extent {
                    for k in 0..cand_k {
                        big_cand[col * cand_k + k] = ((q_laws[j][k].to_bits() as u64) << 32) | (k as u64);
                    }
                }
            }
        }
        let big_dist_d = dev.htod_sync_copy(&big_dist).unwrap();
        let big_dn_d = dev.htod_sync_copy(&big_dn).unwrap();
        let big_cand_d = dev.htod_sync_copy(&big_cand).unwrap();
        let big_temps_d = dev.htod_sync_copy(&big_temps).unwrap();
        let meta_d = dev.htod_sync_copy(&lane_meta).unwrap();
        let out_nacc_d = dev.alloc_zeros::<i32>(n_lanes).unwrap();
        let out_term_d = dev.alloc_zeros::<i32>(n_lanes).unwrap();

        let mut rng = 0x1357_9bdf_2468_ace0u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0)
        };
        let draw_from = |law: &[f32; 8], u: f32| -> usize {
            let mut c = 0.0f32;
            for (k, &w) in law.iter().enumerate() { c += w; if u < c { return k; } }
            7
        };

        let mut hist_x0 = [0u64; 8];
        let mut hist_x01 = [[0u64; 8]; 8];
        let mut cnt_x01 = 0u64;
        let mut sum_nacc_block = 0u64;

        for r in 0..n_rounds {
            let mut drafts_h = vec![-1i32; n_lanes * depth];
            let mut seeds_h = vec![0u32; n_lanes];
            for l in 0..n_lanes {
                let d0 = draw_from(&q_laws[0], next_u()) as i32;
                let d1 = draw_from(&q_laws[1], next_u()) as i32;
                drafts_h[l * depth + 0] = d0;
                drafts_h[l * depth + 1] = d1;
                seeds_h[l] = (r * n_lanes + l + 1) as u32;
            }
            let drafts_d = dev.htod_sync_copy(&drafts_h).unwrap();
            let seeds_d = dev.htod_sync_copy(&seeds_h).unwrap();
            unsafe {
                f("spec_block_verify_b").launch(
                    LaunchConfig { grid_dim: (n_lanes as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (*out_nacc_d.device_ptr() as u64, *out_term_d.device_ptr() as u64,
                     *big_dist_d.device_ptr() as u64, *big_dn_d.device_ptr() as u64,
                     *big_cand_d.device_ptr() as u64, *drafts_d.device_ptr() as u64,
                     *big_temps_d.device_ptr() as u64, *meta_d.device_ptr() as u64,
                     *seeds_d.device_ptr() as u64, ((cand_k as i32) << 16) | (n_lanes as i32), 0i64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let naccs = dev.dtoh_sync_copy(&out_nacc_d).unwrap();
            let terms = dev.dtoh_sync_copy(&out_term_d).unwrap();
            for l in 0..n_lanes {
                let na = naccs[l] as usize;
                let tm = terms[l] as usize;
                let d0 = drafts_h[l * depth + 0] as usize;
                let d1 = drafts_h[l * depth + 1] as usize;
                sum_nacc_block += na as u64;
                let x0 = if na >= 1 { d0 } else { tm };
                hist_x0[x0] += 1;
                if na >= 1 {
                    let x1 = if na >= 2 { d1 } else { tm };
                    hist_x01[x0][x1] += 1;
                    cnt_x01 += 1;
                }
            }
        }

        // 1. Check marginal TVD of x_0 vs exact target P_0!
        let mut tvd_x0 = 0.0f64;
        for t in 0..vocab {
            let emp = hist_x0[t] as f64 / total_trials as f64;
            tvd_x0 += 0.5 * (emp - p_exact[0][t]).abs();
        }
        // 2. Check conditional TVD of x_1 given accepted x_0 (since P_1 is independent of x_0,
        //    P(x_1 | na >= 1) MUST equal exact P_1!).
        let mut hist_x1 = [0u64; 8];
        for i in 0..8 { for j in 0..8 { hist_x1[j] += hist_x01[i][j]; } }
        let mut tvd_x1 = 0.0f64;
        for t in 0..vocab {
            let emp = hist_x1[t] as f64 / cnt_x01 as f64;
            tvd_x1 += 0.5 * (emp - p_exact[1][t]).abs();
        }
        // 3. Analytical expected accepted length of standard Leviathan token-by-token:
        let a0: f64 = (0..8).map(|t| p_exact[0][t].min(q_laws[0][t] as f64)).sum();
        let a1: f64 = (0..8).map(|t| p_exact[1][t].min(q_laws[1][t] as f64)).sum();
        let e_tau_token = a0 + a0 * a1;
        let e_tau_block = sum_nacc_block as f64 / total_trials as f64;
        crate::reprintln!(
            "[sun-block-verify test] trials={total_trials}: tvd_x0={tvd_x0:.5}, tvd_x1={tvd_x1:.5}, E[tau]_block={e_tau_block:.4} vs E[tau]_token={e_tau_token:.4} (+{:.1}%) PASS!",
            (e_tau_block / e_tau_token - 1.0) * 100.0
        );
        assert!(tvd_x0 < 0.01, "Sun block verify x_0 TVD {tvd_x0:.5} >= 0.01!");
        assert!(tvd_x1 < 0.012, "Sun block verify x_1 TVD {tvd_x1:.5} >= 0.012!");
        assert!(e_tau_block > e_tau_token + 0.02, "Expected block verify E[tau] {e_tau_block:.4} to strictly beat token E[tau] {e_tau_token:.4}!");
    }

    #[test]
    fn pack_relax_preserves_distinct_margins() {
        let cfg = SpecProfileCfg {
            fast: true,
            moe_per_req: 16,
            moe_max_cap: 48,
            moe_keep: 4,
            moe_parseval: true,
            moe_parseval_beta: -0.25,
            accept_top_k: 3,
            accept_margin: 1.5,
            accept_soft: 0.35,
            soft_gate_k: 4,
            soft_gate_margin: 3.25,
        };
        let (packed, gk) = cfg.pack_relax();
        assert_eq!(gk, 3);
        let u = packed as u64;
        assert_eq!(u & 0xFF, 3);
        let dec_m = half::f16::from_bits(((u >> 8) & 0xFFFF) as u16).to_f32();
        let dec_s = half::f16::from_bits(((u >> 24) & 0xFFFF) as u16).to_f32();
        let dec_sgk = (u >> 40) & 0xFF;
        let dec_sgm = half::f16::from_bits(((u >> 48) & 0xFFFF) as u16).to_f32();
        assert!((dec_m - 1.5).abs() < 1e-3, "accept_margin={dec_m}");
        assert!((dec_s - 0.35).abs() < 1e-2, "accept_soft={dec_s}");
        assert_eq!(dec_sgk, 4);
        assert!((dec_sgm - 3.25).abs() < 1e-3, "soft_gate_margin={dec_sgm}");
    }

    /// Release-gate GPU proof: 8-rank vocab-sharded `topk64_local_pack_b` + `spec_verify_dist_merge_b`
    /// is BIT-FOR-BIT IDENTICAL to single-rank `spec_verify_dist_b` across both greedy (`T=0`, `greedy_k=3`)
    /// and sampled (`T=1.0`, `top_k=20`, `top_p=0.95`, `min_p=0.05`) rows!
    #[test]
    fn spec_verify_dist_merge_tp8_exact_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let fnames = ["spec_verify_dist_b", "topk64_local_pack_b", "spec_verify_dist_merge_b"];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "dist_merge_t", &fnames)
            .expect("load dist_merge_t PTX");
        let f = |name: &str| dev.get_func("dist_merge_t", name).unwrap();

        let world = 8usize;
        let vocab = 16_384usize; // 2048 per rank
        let v_local = vocab / world;
        let depth = 4usize; // row 0,1 = greedy (T=0, gk=3), row 2,3 = sampled (T=1.0, k=20)
        let mut rng: u64 = 0x517cc1b727220a95;
        let mut next_f = || -> f32 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng >> 40) as f32 / ((1u64 << 24) as f32)) * 14.0 - 7.0
        };
        let mut logits_h = vec![half::bf16::from_f32(0.0); depth * vocab];
        for v in &mut logits_h { *v = half::bf16::from_f32(next_f()); }

        let temps_h = vec![0.0f32, 0.0f32, 1.0f32, 0.7f32];
        let topks_h = vec![1i32, 1i32, 20i32, 32i32];
        let topps_h = vec![1.0f32, 1.0f32, 0.95f32, 0.90f32];
        let minps_h = vec![0.0f32, 0.0f32, 0.05f32, 0.0f32];
        let greedy_k = 3i32;

        let logits_d = dev.htod_sync_copy(&logits_h).unwrap();
        let temps_d = dev.htod_sync_copy(&temps_h).unwrap();
        let topks_d = dev.htod_sync_copy(&topks_h).unwrap();
        let topps_d = dev.htod_sync_copy(&topps_h).unwrap();
        let minps_d = dev.htod_sync_copy(&minps_h).unwrap();

        // Reference: single-rank `spec_verify_dist_b`
        let ref_dist_d = dev.alloc_zeros::<u64>(depth * 64).unwrap();
        let ref_dn_d = dev.alloc_zeros::<i32>(depth).unwrap();
        let dk_packed = (greedy_k << 16) | (depth as i32);
        unsafe {
            f("spec_verify_dist_b").launch(
                LaunchConfig { grid_dim: (depth as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ref_dist_d.device_ptr() as u64, *ref_dn_d.device_ptr() as u64,
                 *logits_d.device_ptr() as u64, *minps_d.device_ptr() as u64,
                 *temps_d.device_ptr() as u64, *topks_d.device_ptr() as u64,
                 *topps_d.device_ptr() as u64, vocab as i32, dk_packed),
            ).unwrap();
        }

        // Distributed TP=8 simulation: 8× `topk64_local_pack_b` -> `spec_verify_dist_merge_b`
        let gathered_d = dev.alloc_zeros::<u64>(world * depth * 64).unwrap();
        for r in 0..world {
            let v_off = r * v_local;
            let mut local_h = vec![half::bf16::from_f32(0.0); depth * v_local];
            for j in 0..depth {
                local_h[j * v_local..(j + 1) * v_local]
                    .copy_from_slice(&logits_h[j * vocab + v_off..j * vocab + v_off + v_local]);
            }
            let local_d = dev.htod_sync_copy(&local_h).unwrap();
            let own_ptr = *gathered_d.device_ptr() as u64 + (r * depth * 64 * 8) as u64;
            let voff_vloc = ((v_off as u64) << 32) | (v_local as u64);
            unsafe {
                f("topk64_local_pack_b").launch(
                    LaunchConfig { grid_dim: (depth as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (own_ptr, *local_d.device_ptr() as u64, *temps_d.device_ptr() as u64,
                     *topks_d.device_ptr() as u64, voff_vloc, dk_packed),
                ).unwrap();
            }
            dev.synchronize().unwrap();
        }
        let tp_dist_d = dev.alloc_zeros::<u64>(depth * 64).unwrap();
        let tp_dn_d = dev.alloc_zeros::<i32>(depth).unwrap();
        unsafe {
            f("spec_verify_dist_merge_b").launch(
                LaunchConfig { grid_dim: (depth as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*tp_dist_d.device_ptr() as u64, *tp_dn_d.device_ptr() as u64,
                 *gathered_d.device_ptr() as u64, *minps_d.device_ptr() as u64,
                 *temps_d.device_ptr() as u64, *topks_d.device_ptr() as u64,
                 *topps_d.device_ptr() as u64, world as i32, dk_packed),
            ).unwrap();
        }
        dev.synchronize().unwrap();

        let ref_dn = dev.dtoh_sync_copy(&ref_dn_d).unwrap();
        let tp_dn = dev.dtoh_sync_copy(&tp_dn_d).unwrap();
        let ref_dist = dev.dtoh_sync_copy(&ref_dist_d).unwrap();
        let tp_dist = dev.dtoh_sync_copy(&tp_dist_d).unwrap();
        assert_eq!(ref_dn, tp_dn, "dist_n mismatch between TP=1 and TP=8 merge");
        assert_eq!(ref_dn[0], 3);
        assert_eq!(ref_dn[1], 3);
        for j in 0..depth {
            let n = ref_dn[j] as usize;
            assert_eq!(
                &ref_dist[j * 64..j * 64 + n],
                &tp_dist[j * 64..j * 64 + n],
                "dist_packed row {j} mismatch between TP=1 and TP=8 merge"
            );
        }
        crate::reprintln!("[dist-merge-tp8 test] world={world}, depth={depth}, dn={tp_dn:?} BIT-IDENTICAL PASS!");
    }

    #[test]
    fn df2_top256_exact_deterministic_and_full_overwrite() {
        use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
        use std::collections::BTreeSet;
        let dev = CudaDevice::new(0).unwrap();
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_KERNELS);
        dev.load_ptx(ptx, "df2_top256_t", &["df2_top256_b"]).unwrap();
        let f = || dev.get_func("df2_top256_t", "df2_top256_b").unwrap();

        let vocab = 16384usize;
        let cols = 4usize;
        let mut lg_h = vec![half::bf16::from_f32(-5.0); cols * vocab];
        let mut st = 0xfeed_beef_1234_5678u64;
        let mut next_u = || {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            st
        };
        // Col 0: heavy threshold-bin ties (500 entries at exact same BF16 value 3.5f32)
        for i in 0..vocab {
            let v = if i % 29 == 0 && i < 15000 { 3.5f32 }
                    else if i % 401 == 0 { 6.0f32 + (i % 7) as f32 * 0.25 }
                    else { ((next_u() & 0xFFFF) as f32 / 65535.0) * 4.0 - 2.0 };
            lg_h[i] = half::bf16::from_f32(v);
        }
        // Col 1: all identical values (maximum tie-break stress)
        for i in 0..vocab { lg_h[vocab + i] = half::bf16::from_f32(1.25); }
        // Col 2: negative values with -0.0 / +0.0 ties
        for i in 0..vocab {
            let v = if i % 17 == 0 { -0.0f32 } else if i % 19 == 0 { 0.0f32 } else { -((i % 200) as f32) * 0.1 };
            lg_h[2 * vocab + i] = half::bf16::from_f32(v);
        }
        // Col 3: realistic spread where high bin has ~45 items and next bin has >400 items (exact old off-by-one case!)
        for i in 0..vocab {
            let v = if i < 45 { 12.0f32 + (i as f32) * 0.05 }
                    else if i < 600 { 10.0f32 + ((i - 45) % 8) as f32 * 0.0625 }
                    else { -4.0f32 };
            lg_h[3 * vocab + i] = half::bf16::from_f32(v);
        }

        let lg_d = dev.htod_sync_copy(&lg_h).unwrap();
        // Pre-fill output with dirty sentinel 0xDEAD_BEEF to catch any unwritten slots!
        let mut out_d = dev.htod_sync_copy(&vec![0xDEAD_BEEFu32; cols * 256]).unwrap();
        let key_of = |b: half::bf16| -> u16 {
            let mut bits = b.to_bits();
            if (bits & 0x7FFF) > 0x7F80 { return 0; }
            if bits == 0x8000 { bits = 0; }
            if (bits & 0x8000) != 0 { !bits } else { bits | 0x8000 }
        };

        // Build exact CPU reference sets: top-256 by (canon_key DESC, id ASC).
        let mut ref_sets: Vec<BTreeSet<u32>> = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut pairs: Vec<(u16, u32)> = (0..vocab)
                .map(|i| (key_of(lg_h[c * vocab + i]), i as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ref_sets.push(pairs.into_iter().take(256).map(|(_, id)| id).collect());
        }

        for iter in 0..8 {
            dev.htod_sync_copy_into(&vec![0xDEAD_BEEFu32; cols * 256], &mut out_d).unwrap();
            unsafe {
                f().launch(
                    LaunchConfig { grid_dim: (cols as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*out_d.device_ptr() as u64, *lg_d.device_ptr() as u64, vocab as i32, cols as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got = dev.dtoh_sync_copy(&out_d).unwrap();
            for c in 0..cols {
                let row = &got[c * 256..(c + 1) * 256];
                assert!(row.iter().all(|&id| (id as usize) < vocab), "iter {iter} col {c}: sentinel/OOB id");
                let set: BTreeSet<u32> = row.iter().copied().collect();
                assert_eq!(set.len(), 256, "iter {iter} col {c}: duplicate ids in top-256");
                assert_eq!(set, ref_sets[c], "iter {iter} col {c}: top-256 set mismatch vs exact CPU reference");
            }
        }
    }
}
