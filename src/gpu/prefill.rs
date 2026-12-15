//! `impl GpuModel`: `prefill_batch_range`, the chunked prefill (one function, kept whole: a single item over the file
//! budget). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Layer-range prefill (PP-prefill, PLAN/14): runs layers [lo, hi) over the window.
    ///
    /// - `lo == 0`: embeds `prompt` (plus vision splice) as usual — the normal entry.
    /// - `lo > 0`:  takes the INCOMING residual stream (`incoming`, the bf16 [n, h] hidden the
    ///   lower-range box produced at its layer hi' == this lo) and continues the per-layer loop
    ///   from it. Everything the loop touches — KV cache rows, GDN s_state, conv state — is
    ///   LAYER-LOCAL, so the only value that crosses a range boundary is `residual` itself, in
    ///   bf16, value-exactly. The rope tables are still built (upper-range FA layers need them).
    /// - `hi < layers.len()`: skips the final norm + LM head tail and returns `(0, residual)` —
    ///   the caller ships the residual (2-box PP) or resumes in-process (on-box validation).
    /// - `hi == layers.len()`: the full tail — identical to the monolithic path.
    pub fn prefill_batch_range(&self, pool: &mut Pool, prompt: &[u32],
                         state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                         pos_start: usize, lo: usize, hi: usize, incoming: Option<B>) -> (u32, B) {
        let (tok, res, _) = self.prefill_batch_range_core(
            pool, prompt, state, slot, kv_stride, pos_start, lo, hi, incoming, true, None, &[], true);
        (tok, res)
    }

    /// True iff `prefill_batch_range_ex_snaps` will execute `gdn_chunk_tc_v2_b` (which supports
    /// zero-split in-chunk 32-aligned GDN/conv1d/PLE ring checkpoint capture inside 8K windows).
    pub fn gdn_in_chunk_snap_supported(&self) -> bool {
        let cfg = &self.cfg;
        cfg.lin_k_dim == 128
            && cfg.lin_v_dim == 128
            && Self::gdn_chunk2_prefill_on()
            && !(Self::gdn_split_prefill_on() && gdn_split_fns().is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_batch_range_ex(&self, pool: &mut Pool, prompt: &[u32],
                         state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                         pos_start: usize, lo: usize, hi: usize, incoming: Option<B>,
                         need_logits: bool, prompt_lp_targets: Option<&[i32]>) -> (u32, B, Option<Vec<f32>>) {
        self.prefill_batch_range_core(pool, prompt, state, slot, kv_stride, pos_start,
                                      lo, hi, incoming, need_logits, prompt_lp_targets, &[], false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_batch_range_ex_snaps(&self, pool: &mut Pool, prompt: &[u32],
                         state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                         pos_start: usize, lo: usize, hi: usize, incoming: Option<B>,
                         need_logits: bool, prompt_lp_targets: Option<&[i32]>,
                         in_chunk_snaps: &[(usize, usize)],
                         return_full_residual: bool) -> (u32, B, Option<Vec<f32>>) {
        self.prefill_batch_range_core(pool, prompt, state, slot, kv_stride, pos_start,
                                      lo, hi, incoming, need_logits, prompt_lp_targets, in_chunk_snaps, return_full_residual)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_batch_range_core(&self, pool: &mut Pool, prompt: &[u32],
                         state: &mut BatchGpuState, slot: usize, kv_stride: usize,
                         pos_start: usize, lo: usize, hi: usize, incoming: Option<B>,
                         need_logits: bool, prompt_lp_targets: Option<&[i32]>,
                         in_chunk_snaps: &[(usize, usize)],
                         return_full_residual: bool) -> (u32, B, Option<Vec<f32>>) {
        crate::thermal::pace(); // NIGHT1: the thermal governor (once per prefill range)
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false); // Phase Q2: 0 MiB persisting L2 during prefill GEMMs
        // F8 diagnostic (--trace-prefill): every call's shape + caller. The decode-phase
        // prefill-class kernels (conv1d_prefill/gdn_chunk/attn_prefill_fa/dequant) needed a
        // caller attribution — this is the front door of that whole family.
        static PF_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if crate::opts::var(crate::opt!("trace-prefill")).is_ok() {
            use std::sync::atomic::Ordering::Relaxed;
            let c = PF_N.fetch_add(1, Relaxed);
            if c < 6 || c % 200 == 0 {
                let bt = std::backtrace::Backtrace::force_capture();
                let frames: Vec<String> = format!("{bt}").lines()
                    .filter(|l| l.contains("gb10_inference"))
                    .map(|l| l.trim().to_string()).take(6).collect();
                eprintln!("[pf-trace #{c}] n={} pos_start={} slot={}\n   {}", prompt.len(), pos_start, slot,
                          frames.join("\n   "));
            }
        }
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        // TP-local attention heads when the mixers are sharded (matches the sharded qkv/o_proj and the
        // head-sharded KV cache these paths write into).
        let nh = self.eff_num_heads(); let nkv = self.eff_num_kv_heads(); let hd = cfg.head_dim; let rdim = cfg.rotary_dim;
        // TP-local GDN geometry (see eff_lin_v_heads). Same rule as the decode path: every dim on a
        // sharded path comes from an eff_* accessor, never from cfg directly.
        let lin_nh = self.eff_lin_v_heads(); let kd = cfg.lin_k_dim; let vd = cfg.lin_v_dim;
        let conv_dim = self.eff_conv_dim(); let ck = cfg.conv_kernel;
        let value_dim = self.eff_value_dim();
        let v = cfg.vocab_size;
        let n = prompt.len();
        let _max_pc = n;

        // --prefill-trace (TTFT fix 0, EXPERT_TTFT_PREFILL_RESPONSE §3.4): per-phase wall
        // attribution for the hy3/qwen prefill path (until this landing the knob fired only in
        // the DSV4 code). The boundary syncs distort — this pass is for attribution only; the
        // knob is off by default.
        let trace_pf = crate::opts::var(crate::opt!("prefill-trace")).ok().is_some();
        let pf_t0 = std::time::Instant::now();
        let mut pf_phase = pf_t0;
        let mut pf_prologue = 0.0f64;
        let mut pf_mixer = 0.0f64;
        let mut pf_ffn = 0.0f64;
        let mut pf_tail = 0.0f64;
        let mut pf_layer_mixer = vec![0.0f64; self.layers.len()];
        let mut pf_layer_ffn = vec![0.0f64; self.layers.len()];

        let pos_i32: Vec<i32> = (0..n).map(|i| (pos_start + i) as i32).collect();
        let pos_dev = self.dev.htod_sync_copy(&pos_i32).expect("htod pos");
        // Phase P3: prepare in-chunk multi-scale GDN/conv1d/PLE snapshot metadata ONCE before the
        // layer loop (piggybacks on the single NULL-stream synchronize right below — zero extra sync!).
        let active_snaps: &[(usize, usize)] = if !in_chunk_snaps.is_empty()
            && n >= 256
            && self.gdn_in_chunk_snap_supported()
        {
            debug_assert!(in_chunk_snaps.iter().all(|&(rl, ds)| rl >= ck && rl < n && rl % 32 == 0 && ds != slot && ds < state.state_slots));
            debug_assert!(in_chunk_snaps.windows(2).all(|w| w[0].0 < w[1].0));
            in_chunk_snaps
        } else {
            &[]
        };
        let n_snaps = active_snaps.len();
        let snap_ends_dev: Option<cudarc::driver::CudaSlice<i32>> = if n_snaps > 0 {
            let ends: Vec<i32> = active_snaps.iter().map(|&(rl, _)| rl as i32).collect();
            Some(self.dev.htod_sync_copy(&ends).expect("htod snap_ends"))
        } else { None };
        let gdn_fp32_all = GdnStateMode::from_cli() == GdnStateMode::Fp32;
        let mut gdn_layer_snap_idx: Vec<usize> = vec![usize::MAX; self.layers.len()];
        let snap_ptrs_dev: Option<cudarc::driver::CudaSlice<u64>> = if n_snaps > 0 && gdn_fp32_all {
            let mut ptrs: Vec<u64> = Vec::new();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    if let Some(ss) = state.s_state.get(li).and_then(|o| o.as_ref()) {
                        gdn_layer_snap_idx[li] = ptrs.len();
                        let base = *ss.device_ptr();
                        let sb = self.gdn_s_slot_bytes(li) as u64;
                        for &(_, dst_slot) in active_snaps {
                            ptrs.push(base + dst_slot as u64 * sb);
                        }
                    }
                }
            }
            if ptrs.is_empty() { None } else { Some(self.dev.htod_sync_copy(&ptrs).expect("htod snap_ptrs")) }
        } else { None };
        let cos = pool.get(n * rdim);
        let sin = pool.get(n * rdim);
        self.dev.synchronize().unwrap(); // NULL stream htod must complete before non-blocking stream reads
        blaunch!(self, "gather_rope_b", grid(n*rdim), (256,1,1), 0,
            (d(&cos), d(&sin), d(&self.cos_table), d(&self.sin_table),
             *pos_dev.device_ptr() as u64, rdim as i32, n as i32));

        // qwen4_exp: the PLE hash reads the window's token ids on device (kept alive over the loop).
        let q4 = cfg.is_q4();
        let rw = cfg.resid_width();
        let hcn = cfg.hc_count.max(1);
        let q4_toks: Option<cudarc::driver::CudaSlice<i32>> = if q4 {
            Some(self.dev.htod_sync_copy(&prompt.iter().map(|&t| t as i32).collect::<Vec<_>>()).expect("htod q4 tokens"))
        } else { None };
        let inj: Option<S> = if q4 { Some(pool.get(hcn * n)) } else { None };
        let residual = if lo == 0 {
            if xchain_active() { xchain_new(n); }
            // V3 vision-embed splice: overwrite the image_pad span rows of the embedded hidden with the
            // merged image embeddings (width == text hidden). Must run BEFORE the layer loop — and, on
            // qwen4_exp, before the hyper-connection expansion (inside embed_batch_resid_vision).
            let vision = state.vision_embeds.as_ref().map(|ve| (ve, state.vision_spans.as_slice()));
            self.embed_batch_resid_vision(prompt, vision, pos_start)
        } else {
            // PP-prefill: continue from the lower range's residual stream (bf16, value-exact).
            incoming.expect("prefill_batch_range: lo > 0 requires the incoming hidden")
        };
        let normed = pool.get_bf16_fp("prefill_batch_range:normed", h * self.pf8_pad(n), h * self.pf8_pad(n));
        let ckpt_slot: Option<usize> = None; // prefill never needs the MTP ping-pong checkpoint
        if trace_pf {
            self.sync_stream();
            let now = std::time::Instant::now();
            pf_prologue += now.duration_since(pf_phase).as_secs_f64();
            pf_phase = now;
        }
        let mut hc_pend: Option<B> = None;
        self.frontier_replay_ensure_slot(state, slot);
        let seed_plan = if prompt_lp_targets.is_some() {
            None
        } else {
            self.seed_prefill_should_engage(n, lo, hi)
        };
        let loop_hi = if let Some((cut, _)) = seed_plan { cut + 1 } else { hi };
        // Sequence-Parallel HC-4 across ALL Velo-Fabric worlds {2, 3, 4, 6, 8} (1/W HC-4 compute & DRAM traffic,
        // 0.0 extra wire bytes!): engages right after the last PLE layer (L1 on Qwen4-35B-A3B). Every Reduce-Scatter
        // feeds 1/W-token HC-4 followed by All-Gather, keeping `normed[0..n]` bit-identical across all W ranks.
        let last_ple_layer: Option<usize> = self.layers.iter().enumerate().rev()
            .find(|(_, l)| l.ple.is_some()).map(|(i, _)| i);
        let sp_hc_start = last_ple_layer.unwrap_or(0).max(1);
        let sp_world = self.tp_world.max(1) as usize;
        let sp_rank = self.tp_rank.max(0) as usize;
        let sp_hc_can = q4
            && sp_world >= 2
            && self.tp_fabric.is_some()
            && n >= 256
            && (sp_world >= 3 || n % 2 == 0 || !return_full_residual)
            && h % 8 == 0
            && lo == 0
            && hi == self.layers.len()
            && loop_hi == hi
            && sp_hc_start < hi
            && prompt_lp_targets.is_none()
            && !xchain_active()
            && seed_plan.is_none()
            && crate::opts::var(crate::opt!("layer-csum")).is_err()
            && crate::opts::var(crate::opt!("layer-fullhash")).is_err()
            && crate::opts::var(crate::opt!("dump-pfhash")).is_err()
            && crate::opts::var(crate::opt!("tail-fixed")).is_err()
            && self.dflash_tap.as_ref().map_or(true, |t| t.wide.is_none())
            && self.dspark_prime.is_none()
            && (self.df2_prime.is_none() || crate::dflash2::is_causal())
            && self.gdn_shard_factor() > 1
            && self.attn_shard_factor() > 1
            && self.layers.iter().skip(sp_hc_start)
                .all(|l| matches!(&l.mlp, Ffn::Moe(m) if m.experts_sharded && m.shared_sharded));
        if q4 && sp_world >= 2 && n >= 256 {
            static SP_HC_LOG: std::sync::Once = std::sync::Once::new();
            SP_HC_LOG.call_once(|| {
                if sp_hc_can {
                    crate::reprintln!("[sp-hc] TP={sp_world} Sequence-Parallel HC-4 ENGAGED (start=L{sp_hc_start}, n={n}, ret_res={return_full_residual})");
                } else {
                    let all_sh = self.layers.iter().skip(sp_hc_start)
                        .all(|l| matches!(&l.mlp, Ffn::Moe(m) if m.experts_sharded && m.shared_sharded));
                    crate::reprintln!("[sp-hc] TP={sp_world} Sequence-Parallel HC-4 SKIPPED (n={n} ret_res={return_full_residual} fab={} df2_ok={} gdn={} attn={} moe_sh={all_sh})",
                        self.tp_fabric.is_some(), self.df2_prime.is_none() || crate::dflash2::is_causal(),
                        self.gdn_shard_factor(), self.attn_shard_factor());
                }
            });
        }
        let sp_blocks: Vec<(usize, usize)> = if sp_world >= 3 {
            (0..sp_world).map(|r| crate::tp_xport::row_block(n, r, sp_world)).collect()
        } else {
            let n0 = n.div_ceil(2);
            vec![(0, n0), (n0, n)]
        };
        let (sp_base, sp_n) = if sp_world >= 2 && sp_rank < sp_blocks.len() {
            let (r0, r1) = sp_blocks[sp_rank];
            (r0, r1 - r0)
        } else {
            (0usize, n)
        };
        let peer_base = if sp_world == 2 {
            if sp_rank == 0 { sp_blocks[1].0 } else { 0usize }
        } else {
            0usize
        };
        let sp_ag_elems = sp_blocks[0].1 * h;
        let sp_last_owner = if sp_world >= 2 {
            sp_blocks.iter().position(|&(r0, r1)| n - 1 >= r0 && n - 1 < r1).unwrap_or(sp_world - 1)
        } else {
            0usize
        };
        let sp_all_gather = |base_ptr: u64, row_elems: usize, w2_elems: usize, label: &str| {
            let fab = self.tp_fabric.as_ref().unwrap();
            if sp_world == 2 {
                let own_p = base_ptr + (sp_base * row_elems * 2) as u64;
                let peer_p = base_ptr + (peer_base * row_elems * 2) as u64;
                fab.all_gather_bf16_w2_raw(self.stream.stream, &self.stream, own_p, peer_p, w2_elems)
                    .expect(label);
            } else {
                fab.all_gather_bf16_rows_wn_raw(self.stream.stream, &self.stream, base_ptr, row_elems, &sp_blocks)
                    .expect(label);
            }
        };
        let mut sp_hc_on = false;
        struct SpHcGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for SpHcGuard<'_> {
            fn drop(&mut self) { self.0.store(0, std::sync::atomic::Ordering::Relaxed); }
        }
        let sp_guard = SpHcGuard(&self.sp_hc_rs_elems);
        for (li, layer) in self.layers.iter().enumerate().skip(lo).take(loop_hi - lo) {
            if q4 {
                if let Some(ple) = &layer.ple {
                    if let Some(p) = hc_pend.take() {
                        self.hc_post(d(&residual), &p, inj.as_ref().unwrap(), n);
                        pool.release_bf16(p, h * n);
                    }
                    self.ple_forward_snaps(pool, d(&residual), ple, state, *q4_toks.as_ref().unwrap().device_ptr() as u64,
                                     0, slot, 0, true, n, None, false, Some(pos_start), active_snaps);
                }
                if sp_hc_can && !sp_hc_on && li == sp_hc_start {
                    sp_hc_on = true;
                    self.sp_hc_rs_elems.store(n * h, std::sync::atomic::Ordering::Relaxed);
                }
                if sp_hc_on {
                    let resid_sp = d(&residual) + (sp_base * rw * 2) as u64;
                    let inj_sp = d(inj.as_ref().unwrap()) + (sp_base * hcn * 4) as u64;
                    let out_sp = d(&normed) + (sp_base * h * 2) as u64;
                    let pend_sp = hc_pend.as_ref().map(|p| d(p) + (sp_base * h * 2) as u64).unwrap_or(0);
                    self.hc_pre_p_ptrs(pool, out_sp, inj_sp, resid_sp, &layer.hc.as_ref().unwrap().0, sp_n, pend_sp);
                    if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
                    sp_all_gather(d(&normed), h, sp_ag_elems, "sp_hc pre-mixer all_gather");
                } else {
                    self.hc_pre_p(pool, &normed, inj.as_ref(), d(&residual), &layer.hc.as_ref().unwrap().0, n, hc_pend.as_ref());
                    if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
                }
                if let Some(ps) = &self.df2_prime {
                    if crate::dflash2::is_causal() {
                        if let Some(k) = crate::dflash2::tap_layers().iter().position(|&l| l + 1 == li) {
                            crate::dflash2::capture::capture_cols_into(&self.dev, &self.stream,
                                *ps.taps.device_ptr() as u64, crate::dflash2::tap_concat_dim(),
                                d(&normed), h, 1, n, k);
                        }
                    }
                }
            } else {
            blaunch!(self, "rmsnorm_b", (n as u32,1,1), (1024,1,1), (4096) as u32,
                (d(&normed), d(&residual), d(&layer.input_ln), h as i32, n as i32, fbits(cfg.rms_eps)));
            }
            self.gptq_profile_layer(li, &normed, h, n);
            let mixer = match layer.layer_type {
                LayerType::LinearAttention => {
                    let la = layer.la.as_ref().unwrap();
                    let gdn_mode = self.gdn_layer_mode(li);
                    let s_slot_b = self.gdn_s_slot_bytes(li);
                    let conv_off = (slot * conv_dim * ck * 4) as u64;
                    let s_off = (slot * s_slot_b) as u64;
                    let conv_ptr = *state.conv_state[li].as_ref().unwrap().device_ptr() + conv_off;
                    let s_ptr = *state.s_state[li].as_ref().unwrap().device_ptr() + s_off;
                    // MTP depth-2 ping-pong: if a checkpoint slot is given, the GDN kernels snapshot
                    // the recurrent state after the always-accepted committed token (S1) into that
                    // slot, so a rejected draft restores S1 with no second model forward.
                    let mid_conv_ptr: u64 = match ckpt_slot {
                        Some(ss) => *state.conv_state[li].as_ref().unwrap().device_ptr()
                            + (ss as u64 * conv_dim as u64 * ck as u64 * 4),
                        None => 0,
                    };
                    let mid_s_ptr: u64 = match ckpt_slot {
                        Some(ss) => *state.s_state[li].as_ref().unwrap().device_ptr()
                            + (ss as u64 * s_slot_b as u64),
                        None => 0,
                    };
                    let np = self.pf8_pad(n);
                    // Phase P2: zero-copy GDN fused view — when `in_proj` is `GdnIn::Fused` and
                    // fits the 15-bit stride/offset fields (`mtot <= 32767 && conv_dim <= 32767`),
                    // `conv1d_prefill`, `gdn_prep_b`, `delta_step_prefill*`, `rmsnorm_gated*_b`, and
                    // `frontier_record_gdn` read directly from `fused` with zero `split_gdn_b` copy!
                    enum GdnInHold {
                        FusedZeroCopy { fused: B, mtot: usize },
                        Materialized { qkv: B, z: B, b: B, a: B, ba_cap: usize },
                    }
                    let (mut hold, qkv_pre_ptr, qkv_pre_stride, z_ptr, z_off, z_stride, b_ptr, a_ptr, ba_stride_pf) = match &la.in_proj {
                        GdnIn::Fused(w) => {
                            let mtot = self.eff_gdn_fused_m();
                            let mut fused = pool.get_bf16_fp("prefill_batch_range:fused_qkv", mtot * np, mtot * np);
                            self.gemm_act(w, &normed, &mut fused, h, mtot, n);
                            let nh_src = self.cfg.lin_num_v_heads;
                            let h0 = self.gdn_head0();
                            if mtot <= 0x7FFF && conv_dim <= 0x7FFF {
                                let fp = d(&fused);
                                let bp = fp + ((conv_dim + value_dim + h0) * 2) as u64;
                                let ap = fp + ((conv_dim + value_dim + nh_src + h0) * 2) as u64;
                                (GdnInHold::FusedZeroCopy { fused, mtot }, fp, mtot, fp, conv_dim, mtot, bp, ap, mtot)
                            } else {
                                let qkv = pool.get_bf16(conv_dim * np);
                                let z = pool.get_bf16(value_dim * np);
                                let b = pool.get_bf16(lin_nh * np);
                                let a = pool.get_bf16(lin_nh * np);
                                blaunch!(self, "split_gdn_b", grid(mtot * n), (256, 1, 1), 0,
                                    (d(&qkv), d(&z), d(&b), d(&a), d(&fused),
                                     conv_dim as i32, value_dim as i32, lin_nh as i32, n as i32,
                                     nh_src as i32, h0 as i32));
                                pool.release_bf16(fused, mtot * np);
                                let (qp, zp, bp, ap) = (d(&qkv), d(&z), d(&b), d(&a));
                                (GdnInHold::Materialized { qkv, z, b, a, ba_cap: lin_nh * np }, qp, conv_dim, zp, 0, value_dim, bp, ap, lin_nh)
                            }
                        }
                        GdnIn::Split { qkv: pq, z: pz, b: pb, a: pa } => {
                            let nh_src = self.cfg.lin_num_v_heads;
                            let mut qkv = pool.get_bf16(conv_dim * np);
                            let mut z = pool.get_bf16(value_dim * np);
                            self.gemm_act(pq, &normed, &mut qkv, h, conv_dim, n);
                            self.gemm_act(pz, &normed, &mut z, h, value_dim, n);
                            let mut bb = pool.get_bf16_fp("prefill_batch_range:mixer_bb", nh_src * np, nh_src * np);
                            let mut ab = pool.get_bf16_fp("prefill_batch_range:mixer_ab", nh_src * np, nh_src * np);
                            self.gemm_act(pb, &normed, &mut bb, h, nh_src, n);
                            self.gemm_act(pa, &normed, &mut ab, h, nh_src, n);
                            let boff = (self.gdn_head0() * 2) as u64;
                            let (qp, zp, bp, ap) = (d(&qkv), d(&z), d(&bb) + boff, d(&ab) + boff);
                            (GdnInHold::Materialized { qkv, z, b: bb, a: ab, ba_cap: nh_src * np }, qp, conv_dim, zp, 0, value_dim, bp, ap, nh_src)
                        }
                    };
                    // Milestone 4 (Item #7): record pre-conv GDN inputs into the slot's 512-token
                    // FrontierReplay circular ring before conv1d_prefill produces packed `qkv`.
                    self.frontier_record_gdn(state, slot, li, pos_start, n,
                                             qkv_pre_ptr, qkv_pre_stride, b_ptr, a_ptr, ba_stride_pf);
                    // conv1d is a causal depthwise STENCIL, not a recurrence: out[t] reads in[t-3..t].
                    let qkv = pool.get_bf16(conv_dim * n);
                    if ck == 4 && mid_conv_ptr == 0 && n >= 64 {
                        blaunch!(self, "conv1d_prefill_k4_tile", (conv_dim.div_ceil(256) as u32, n.div_ceil(64) as u32, 1), (256,1,1), 0,
                            (d(&qkv), qkv_pre_ptr, conv_ptr, d(&la.conv1d),
                             conv_dim as i32, n as i32, qkv_pre_stride as i32));
                    } else {
                        blaunch!(self, "conv1d_prefill", grid(conv_dim * n), (256,1,1), 0,
                            (d(&qkv), qkv_pre_ptr, conv_ptr, d(&la.conv1d),
                             conv_dim as i32, ck as i32, n as i32, mid_conv_ptr, 0u64, 0u64, qkv_pre_stride as i32));
                    }
                    // Phase P3: capture exact conv_state for each in-chunk multi-scale ring snapshot
                    // before updating `conv_ptr` (rel_len >= 32 >= ck=4 reads purely from qkv_pre_ptr).
                    if !active_snaps.is_empty() {
                        let base_cs = *state.conv_state[li].as_ref().unwrap().device_ptr();
                        let cb_slot = (conv_dim * ck * 4) as u64;
                        for &(rel_len, dst_slot) in active_snaps {
                            let dst_conv_ptr = base_cs + dst_slot as u64 * cb_slot;
                            blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256,1,1), 0,
                                (dst_conv_ptr, qkv_pre_ptr, conv_dim as i32, ck as i32,
                                 (rel_len - 1) as i32, rel_len as i32, 0u64, qkv_pre_stride as i32, 0u64));
                        }
                    }
                    blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256,1,1), 0,
                        (conv_ptr, qkv_pre_ptr, conv_dim as i32, ck as i32, (n - 1) as i32, n as i32, 0u64, qkv_pre_stride as i32, 0u64));
                    if let GdnInHold::Materialized { qkv: old_qkv, .. } = &mut hold {
                        let dummy = pool.get_bf16(1);
                        let orig = std::mem::replace(old_qkv, dummy);
                        pool.release_bf16(orig, conv_dim * np);
                    }
                    let core = pool.get_bf16(lin_nh * vd * n);
                    let (nchunk, smem) = gdn_launch(kd, vd);
                    // F0: packed qkv/z/b/a strides — (qkv_stride<<15)|ba_stride = (conv_dim<<15)|lin_nh.
                    let stride_pack = ((conv_dim as u32) << 15) | (ba_stride_pf as u32);
                    let use_chunked = (Self::gdn_split_prefill_on() && n >= 256 && kd == 128 && vd == 128 && gdn_split_fns().is_some())
                        || (Self::gdn_chunk2_prefill_on() && n >= 256 && kd == 128 && vd == 128)
                        || (Self::gdn_chunk_prefill_on() && n >= 256);
                    let s_q8_fp32_tmp: Option<S> = if use_chunked && gdn_mode != GdnStateMode::Fp32 {
                        let tmp = pool.get(lin_nh * kd * vd);
                        let unpack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                        blaunch!(self, "gdn_q8_unpack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), unpack_smem,
                            (d(&tmp), s_ptr, lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                        Some(tmp)
                    } else {
                        None
                    };
                    let s_work_ptr = s_q8_fp32_tmp.as_ref().map(|t| *t.device_ptr()).unwrap_or(s_ptr);
                    // S-A3-w: --gdn-xcheck snapshot of S_in (before any chunked arm mutates it).
                    let gx_on = crate::opts::var(crate::opt!("gdn-xcheck")).is_ok() && n >= 256 && mid_s_ptr == 0;
                    let gx_snap = |pool: &mut Pool| -> Option<S> {
                        if !gx_on { return None; }
                        let w = lin_nh * kd * vd;
                        let buf = pool.get(w);
                        unsafe { cudarc::driver::result::memcpy_dtod_async(
                            *buf.device_ptr(), s_work_ptr, w * 4, self.stream.stream).expect("xcheck S snapshot dtod"); }
                        Some(buf)
                    };
                    let gx_nkh = (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
                    // P4 B3: chunked WY/UT scan for prefill (--gdn-chunk). Prefill-only —
                    // decode/verify keep delta_step_prefill (bit-exact contract). VC=16 columns
                    // per block keeps dynamic smem (~33KB) under the 48KB default: plain launch.
                    // Validated on metal vs the sequential scan: o/S rel-L2 ~7.6e-5.
                    // --gdn-chunk2 (2026-08-26): TENSOR-CORE chunked GDN scan (gdn_chunk_tc_b).
                    // 21x over the sequential scan (9.4 vs 198 ms/layer at 8K); consumes the
                    // same gdn_prep_b P0 scratch; bf16 mma phases (o/S rel-L2 ~2.2e-2 vs the
                    // f32 seq oracle — the bf16-operand envelope, non-compounding over N).
                    // Prefill-only; decode/verify keep delta_step_prefill (bit-exact contract).
                    // F8 P2c': SPLIT chunked GDN — H (serial, lean state recurrence +
                    // per-chunk entry states) then WUO (per-chunk-parallel grams/W/subst/O).
                    // When the raw fns are absent (stale PTX), the condition below is false and
                    // the fused gdn_chunk_tc_b branch takes over unchanged.
                    if Self::gdn_split_prefill_on() && n >= 256 && kd == 128 && vd == 128
                        && gdn_split_fns().is_some() {
                        let (h_fn, wuo_fn) = gdn_split_fns().unwrap();
                        static SPLIT_MARK: std::sync::Once = std::sync::Once::new();
                        SPLIT_MARK.call_once(|| eprintln!("[gsc] SPLIT chunked GDN ENGAGED (--gdn-split, n={n})"));
                        debug_assert!(mid_s_ptr == 0, "chunked GDN cannot snapshot mid-state");
                        {
                            let kds = kd + 4;
                            let Qs = pool.get(n * lin_nh * kds);
                            let Ks = pool.get(n * lin_nh * kds);
                            let Vs = pool.get(n * lin_nh * vd);
                            let Ps = pool.get(n * lin_nh * 2);
                            blaunch!(self, "gdn_prep_b", (n as u32, lin_nh as u32, 1), (kd as u32,1,1), (2*kd*4) as u32,
                                (d(&qkv), b_ptr, a_ptr, stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                                 d(&la.a_log), d(&la.dt_bias),
                                 (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                                 d(&Qs), d(&Ks), d(&Vs), d(&Ps)));
                            let gdn_time = crate::opts::var(crate::opt!("gdn-time")).is_ok();
                            if gdn_time { self.sync_stream(); }
                            let t_split = std::time::Instant::now();
                            const GSC_C: usize = 32;
                            let nc = n.div_ceil(GSC_C);
                            let vcb = vd / 64;                 // v-chunks per head (2)
                            // states scratch [chunk][head][KD][VD] bf16
                            let states = pool.get_bf16(nc * lin_nh * kd * vd);
                            let n_nkh = (n as i32 & 0xFFFFFF)
                                | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
                            let gx_s = gx_snap(pool);
                            // --- H ---
                            let mut a_st = s_work_ptr;
                            let mut a_ks = d(&Ks); let mut a_vs = d(&Vs); let mut a_ps = d(&Ps);
                            let mut a_scr = *states.device_ptr() as u64;
                            let mut a_kdvd_h = (kd as i32) | ((vd as i32) << 16);
                            let mut a_n = n_nkh;
                            let mut args_h: [*mut std::ffi::c_void; 7] = [
                                &mut a_st as *mut u64 as *mut _, &mut a_ks as *mut u64 as *mut _,
                                &mut a_vs as *mut u64 as *mut _, &mut a_ps as *mut u64 as *mut _,
                                &mut a_scr as *mut u64 as *mut _,
                                &mut a_kdvd_h as *mut i32 as *mut _, &mut a_n as *mut i32 as *mut _,
                            ];
                            let mut cf = cudarc::driver::sys::CUlaunchConfig {
                                gridDimX: lin_nh as u32 * vcb as u32, gridDimY: 1, gridDimZ: 1,
                                blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                                sharedMemBytes: 34816,
                                hStream: self.stream.stream,
                                attrs: std::ptr::null_mut(), numAttrs: 0,
                            };
                            let r = unsafe {
                                cudarc::driver::sys::cuLaunchKernelEx(&mut cf, h_fn,
                                    args_h.as_mut_ptr(), std::ptr::null_mut())
                            };
                            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                                panic!("gdn_chunk_states_b launch failed ({r:?})");
                            }
                            // --- WUO ---
                            let mut a_core2 = d(&core);
                            let mut a_qs2 = d(&Qs); let mut a_ks2 = d(&Ks);
                            let mut a_vs2 = d(&Vs); let mut a_ps2 = d(&Ps);
                            let mut a_scr2 = *states.device_ptr() as u64;
                            let mut a_n2 = n_nkh;
                            let mut args_w: [*mut std::ffi::c_void; 7] = [
                                &mut a_core2 as *mut u64 as *mut _, &mut a_qs2 as *mut u64 as *mut _,
                                &mut a_ks2 as *mut u64 as *mut _, &mut a_vs2 as *mut u64 as *mut _,
                                &mut a_ps2 as *mut u64 as *mut _,
                                &mut a_scr2 as *mut u64 as *mut _, &mut a_n2 as *mut i32 as *mut _,
                            ];
                            let mut cf2 = cudarc::driver::sys::CUlaunchConfig {
                                gridDimX: nc as u32, gridDimY: lin_nh as u32, gridDimZ: vcb as u32,
                                blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                                sharedMemBytes: 83204,
                                hStream: self.stream.stream,
                                attrs: std::ptr::null_mut(), numAttrs: 0,
                            };
                            let r = unsafe {
                                cudarc::driver::sys::cuLaunchKernelEx(&mut cf2, wuo_fn,
                                    args_w.as_mut_ptr(), std::ptr::null_mut())
                            };
                            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                                panic!("gdn_chunk_wuo_b launch failed ({r:?})");
                            }
                            pool.release_bf16(states, nc * lin_nh * kd * vd);
                            if let Some(sc) = gx_s {
                                self.gdn_xcheck_seq(pool, li, "split", &core, sc, s_work_ptr, d(&qkv), b_ptr, a_ptr,
                                    stride_pack, kd, vd, d(&la.a_log), d(&la.dt_bias), gx_nkh, n, lin_nh, nchunk, smem);
                            }
                            pool.release(Qs, n * lin_nh * kds);
                            pool.release(Ks, n * lin_nh * kds);
                            pool.release(Vs, n * lin_nh * vd);
                            pool.release(Ps, n * lin_nh * 2);
                            if gdn_time {
                                self.sync_stream();
                                eprintln!("[gdn-time] layer {li} SPLIT kernels: {:.2} ms",
                                          t_split.elapsed().as_secs_f32()*1e3);
                            }
                        }
                    } else
                    if Self::gdn_chunk2_prefill_on() && n >= 256 && kd == 128 && vd == 128 {
                        static CHUNK2_MARK: std::sync::Once = std::sync::Once::new();
                        let use_v1 = false;
                        CHUNK2_MARK.call_once(|| {
                            if use_v1 {
                                crate::reprintln!("[gtc] tensor-core chunked GDN v1 ENGAGED (v1 fallback, n={n})");
                            } else {
                                crate::reprintln!("[gtc] tensor-core chunked GDN v2 ENGAGED (fused 2-CTA/SM zero-prep, n={n})");
                            }
                        });
                        debug_assert!(mid_s_ptr == 0, "chunked GDN cannot snapshot mid-state");
                        let gdn_time = crate::opts::var(crate::opt!("gdn-time")).is_ok();
                        if !use_v1 {
                            if gdn_time { self.sync_stream(); }
                            let t_gtc = std::time::Instant::now();
                            let gx_s = gx_snap(pool);
                            let grid = (lin_nh * 4) as u32;
                            let smem_v2: u32 = 31504;
                            let (snap_ends_ptr, snap_ptrs_ptr, snap_cnt_i, snap_q8_tmp, _snap_q8_ptrs_hold): (
                                u64, u64, i32, Option<S>, Option<cudarc::driver::CudaSlice<u64>>
                            ) = if !active_snaps.is_empty() {
                                let se_ptr = *snap_ends_dev.as_ref().unwrap().device_ptr();
                                if gdn_mode == GdnStateMode::Fp32 {
                                    if let (Some(sp_dev), idx) = (snap_ptrs_dev.as_ref(), gdn_layer_snap_idx[li]) {
                                        if idx != usize::MAX {
                                            (se_ptr, *sp_dev.device_ptr() + (idx * 8) as u64, active_snaps.len() as i32, None, None)
                                        } else {
                                            (0, 0, 0, None, None)
                                        }
                                    } else {
                                        // Mixed layer-0 FP32 under global ruiz/q8ef mode: upload layer-0 direct pointers.
                                        let base = *state.s_state[li].as_ref().unwrap().device_ptr();
                                        let sb = self.gdn_s_slot_bytes(li) as u64;
                                        let pts: Vec<u64> = active_snaps.iter().map(|&(_, ds)| base + ds as u64 * sb).collect();
                                        let hold = self.dev.htod_sync_copy(&pts).expect("htod snap_ptrs l0");
                                        self.dev.synchronize().unwrap();
                                        let p = *hold.device_ptr();
                                        (se_ptr, p, active_snaps.len() as i32, None, Some(hold))
                                    }
                                } else {
                                    // Quantized GDN state mode (`ruiz`/`q8ef`): write FP32 snapshots to pool slab then pack.
                                    let per_slot_f32 = lin_nh * kd * vd;
                                    let tmp = pool.get(active_snaps.len() * per_slot_f32);
                                    let base = *tmp.device_ptr();
                                    let pts: Vec<u64> = (0..active_snaps.len()).map(|k| base + (k * per_slot_f32 * 4) as u64).collect();
                                    let hold = self.dev.htod_sync_copy(&pts).expect("htod snap_ptrs q8");
                                    self.dev.synchronize().unwrap();
                                    let p = *hold.device_ptr();
                                    (se_ptr, p, active_snaps.len() as i32, Some(tmp), Some(hold))
                                }
                            } else {
                                (0, 0, 0, None, None)
                            };
                            let core_p = d(&core);
                            let qkv_p = d(&qkv);
                            let stride_i = stride_pack as i32;
                            let kd_vd_i = (kd as i32) | ((vd as i32) << 16);
                            let alog_p = d(&la.a_log);
                            let dtb_p = d(&la.dt_bias);
                            let n_nk_i = (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
                            let mut gdn_params: [*mut std::ffi::c_void; 13] = [
                                (&core_p as *const u64) as *mut _,
                                (&s_work_ptr as *const u64) as *mut _,
                                (&qkv_p as *const u64) as *mut _,
                                (&b_ptr as *const u64) as *mut _,
                                (&a_ptr as *const u64) as *mut _,
                                (&stride_i as *const i32) as *mut _,
                                (&kd_vd_i as *const i32) as *mut _,
                                (&alog_p as *const u64) as *mut _,
                                (&dtb_p as *const u64) as *mut _,
                                (&n_nk_i as *const i32) as *mut _,
                                (&snap_ends_ptr as *const u64) as *mut _,
                                (&snap_ptrs_ptr as *const u64) as *mut _,
                                (&snap_cnt_i as *const i32) as *mut _,
                            ];
                            self.tfq5_launch_raw_smem("gdn_chunk_tc_v2_b", (grid, 1, 1), (256, 1, 1), smem_v2, &mut gdn_params);
                            if let Some(tmp) = snap_q8_tmp {
                                let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                                let per_slot_f32 = lin_nh * kd * vd;
                                let base_ss = *state.s_state[li].as_ref().unwrap().device_ptr();
                                let sb = self.gdn_s_slot_bytes(li) as u64;
                                for (k, &(_, dst_slot)) in active_snaps.iter().enumerate() {
                                    let dst_p = base_ss + dst_slot as u64 * sb;
                                    let src_p = *tmp.device_ptr() + (k * per_slot_f32 * 4) as u64;
                                    blaunch!(self, "gdn_q8_pack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), pack_smem,
                                        (dst_p, src_p, lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                                }
                                self.sync_stream();
                                pool.release(tmp, active_snaps.len() * per_slot_f32);
                            } else if _snap_q8_ptrs_hold.is_some() {
                                self.sync_stream();
                            }
                            if let Some(sc) = gx_s {
                                self.gdn_xcheck_seq(pool, li, "tc-v2", &core, sc, s_work_ptr, d(&qkv), b_ptr, a_ptr,
                                    stride_pack, kd, vd, d(&la.a_log), d(&la.dt_bias), gx_nkh, n, lin_nh, nchunk, smem);
                            }
                            if gdn_time {
                                self.sync_stream();
                                crate::reprintln!("[gdn-time] layer {li} TC-v2 kernel: {:.2} ms", t_gtc.elapsed().as_secs_f32()*1e3);
                            }
                        } else {
                        let kds = kd + 4;
                        let Qs = pool.get(n * lin_nh * kds);
                        let Ks = pool.get(n * lin_nh * kds);
                        let Vs = pool.get(n * lin_nh * vd);
                        let Ps = pool.get(n * lin_nh * 2);
                        blaunch!(self, "gdn_prep_b", (n as u32, lin_nh as u32, 1), (kd as u32,1,1), (2*kd*4) as u32,
                            (d(&qkv), b_ptr, a_ptr, stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                             d(&la.a_log), d(&la.dt_bias),
                             (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                             d(&Qs), d(&Ks), d(&Vs), d(&Ps)));
                        if gdn_time { self.sync_stream(); }
                        let t_gtc = std::time::Instant::now();
                        let gx_s = gx_snap(pool);
                        let f = self.gdn_chunk_tc_raw_fn.expect("gdn_chunk_tc raw fn (load-time failure?)");
                        let mut a_core = d(&core); let mut a_st = s_work_ptr;
                        let mut a_qs = d(&Qs); let mut a_ks = d(&Ks);
                        let mut a_vs = d(&Vs); let mut a_ps = d(&Ps);
                        let mut a_kdvd = (kd as i32) | ((vd as i32) << 16);
                        let mut a_n = (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
                        let mut args: [*mut std::ffi::c_void; 8] = [
                            &mut a_core as *mut u64 as *mut _, &mut a_st as *mut u64 as *mut _,
                            &mut a_qs as *mut u64 as *mut _, &mut a_ks as *mut u64 as *mut _,
                            &mut a_vs as *mut u64 as *mut _, &mut a_ps as *mut u64 as *mut _,
                            &mut a_kdvd as *mut i32 as *mut _, &mut a_n as *mut i32 as *mut _,
                        ];
                        let grid = (lin_nh * (vd / 64)) as u32;      // 48*2 = 96 blocks
                        let mut cf = cudarc::driver::sys::CUlaunchConfig {
                            gridDimX: grid, gridDimY: 1, gridDimZ: 1,
                            blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                            sharedMemBytes: 83204,
                            hStream: self.stream.stream,
                            attrs: std::ptr::null_mut(), numAttrs: 0,
                        };
                        let r = unsafe {
                            cudarc::driver::sys::cuLaunchKernelEx(&mut cf, f, args.as_mut_ptr(),
                                std::ptr::null_mut())
                        };
                        if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                            panic!("gdn_chunk_tc_b launch failed ({r:?})");
                        }
                        if let Some(sc) = gx_s {
                            self.gdn_xcheck_seq(pool, li, "tc", &core, sc, s_work_ptr, d(&qkv), b_ptr, a_ptr,
                                stride_pack, kd, vd, d(&la.a_log), d(&la.dt_bias), gx_nkh, n, lin_nh, nchunk, smem);
                        }
                        pool.release(Qs, n * lin_nh * kds);
                        pool.release(Ks, n * lin_nh * kds);
                        pool.release(Vs, n * lin_nh * vd);
                        pool.release(Ps, n * lin_nh * 2);
                        if gdn_time {
                            self.sync_stream();
                            eprintln!("[gdn-time] layer {li} TC kernel: {:.2} ms", t_gtc.elapsed().as_secs_f32()*1e3);
                        }
                        }
                    } else
                    if Self::gdn_chunk_prefill_on() && n >= 256 {
                        // Positive engagement marker (once per process): benches MUST see this
                        // line in the flag-on arm — an A/B without it measured two identical
                        // configurations (the =0-means-ON parse bug did exactly that).
                        static CHUNK_MARK: std::sync::Once = std::sync::Once::new();
                        CHUNK_MARK.call_once(|| eprintln!("[gdn] chunked prefill path ENGAGED (--gdn-chunk, n={n})"));
                        // P0 (F step 3): prep pass normalizes q/k + beta/log-g ONCE per layer
                        // at full occupancy, writing dense scratch; the scan stages by pure
                        // coalesced copies. Scratch ~ N*nh*(2*(kd+4) + vd + 2) f32.
                        let kds = kd + 4;
                        let Qs = pool.get(n * lin_nh * kds);
                        let Ks = pool.get(n * lin_nh * kds);
                        let Vs = pool.get(n * lin_nh * vd);
                        let Ps = pool.get(n * lin_nh * 2);
                        let gdn_time = crate::opts::var(crate::opt!("gdn-time")).is_ok();
                        if gdn_time { self.sync_stream(); }   // F: drain the queue BEFORE the stopwatch
                        let t_p = std::time::Instant::now();
                        blaunch!(self, "gdn_prep_b", (n as u32, lin_nh as u32, 1), (kd as u32,1,1), (2*kd*4) as u32,
                            (d(&qkv), b_ptr, a_ptr, stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                             d(&la.a_log), d(&la.dt_bias),
                             (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                             d(&Qs), d(&Ks), d(&Vs), d(&Ps)));
                        if gdn_time {
                            self.sync_stream();
                            eprintln!("[gdn-time] layer {} prep kernel: {:.2} ms", li, t_p.elapsed().as_secs_f32()*1e3);
                        }
                        // VC=64 needs ~86KB dynamic smem — over the 48KB default: raw launch on
                        // a CUfunction whose attribute was opted in once at load (E9 pattern).
                        let vcb = 64usize;
                        debug_assert!(mid_s_ptr == 0, "chunked GDN cannot snapshot mid-state");
                        let smem_c = (kd * vcb + 32*(kd+4) + 32*(kd+4) + 32*vcb + 32*vcb
                                      + 32*32 + 32*32 + 32 + 33) as u32 * 4;
                        let t_k = std::time::Instant::now();
                        let f = self.gdn_chunk_raw_fn.expect("gdn_chunk raw fn (load-time failure?)");
                        // --gdn-xcheck: cross-chain check on real activations (AGENTS §3) —
                        // snapshot S_in BEFORE the chunked scan mutates it, so the seq reference
                        // below runs from the identical starting state.
                        let xcheck = crate::opts::var(crate::opt!("gdn-xcheck")).is_ok();
                        let s_words = lin_nh * kd * vd;
                        let s_copy = if xcheck {
                            let buf = pool.get(s_words);
                            unsafe { cudarc::driver::result::memcpy_dtod_async(
                                *buf.device_ptr(), s_work_ptr, s_words * 4, self.stream.stream)
                                .expect("xcheck S snapshot dtod"); }
                            Some(buf)
                        } else { None };
                        let mut a_core = d(&core); let mut a_qkv = d(&qkv); let mut a_sp = s_work_ptr;
                        let mut a_b = b_ptr; let mut a_a = a_ptr;
                        let mut a_stride = stride_pack as i32;
                        let mut a_kdvd = (kd as i32) | ((vd as i32) << 16);
                        let mut a_alog = d(&la.a_log); let mut a_dtb = d(&la.dt_bias);
                        let mut a_n = (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
                        let mut a_qs = d(&Qs); let mut a_ks = d(&Ks);
                        let mut a_vs = d(&Vs); let mut a_ps = d(&Ps);
                        // ONE array, exactly as many entries as the kernel has params (14), every
                        // entry pointing at a named `let` binding that outlives the launch (the E9
                        // rule at ~1283: never point kernelParams at temporaries). The P0 segfault
                        // was launching with a 12-entry array while the kernel takes 14 params —
                        // cuLaunchKernelEx read kernelParams[12..14] past the array's end and
                        // dereferenced stack garbage as param pointers (host SIGSEGV).
                        let mut args: [*mut std::ffi::c_void; 14] = [
                            &mut a_core as *mut u64 as *mut _, &mut a_qkv as *mut u64 as *mut _,
                            &mut a_sp as *mut u64 as *mut _, &mut a_b as *mut u64 as *mut _,
                            &mut a_a as *mut u64 as *mut _, &mut a_stride as *mut i32 as *mut _,
                            &mut a_kdvd as *mut i32 as *mut _, &mut a_alog as *mut u64 as *mut _,
                            &mut a_dtb as *mut u64 as *mut _, &mut a_n as *mut i32 as *mut _,
                            &mut a_qs as *mut u64 as *mut _, &mut a_ks as *mut u64 as *mut _,
                            &mut a_vs as *mut u64 as *mut _, &mut a_ps as *mut u64 as *mut _,
                        ];
                        unsafe {
                            self.launch_plain_raw(f, ((lin_nh * (vd / vcb)) as u32, 1, 1),
                                                  (256, 1, 1), smem_c, args.as_mut_slice());
                        }
                        pool.release(Qs, n * lin_nh * kds);
                        pool.release(Ks, n * lin_nh * kds);
                        pool.release(Vs, n * lin_nh * vd);
                        pool.release(Ps, n * lin_nh * 2);
                        if gdn_time {
                            self.sync_stream();
                            eprintln!("[gdn-time] layer {} chunked kernel: {:.2} ms", li, t_k.elapsed().as_secs_f32()*1e3);
                        }
                        if let Some(s_copy) = s_copy {
                            // Reference chain: seq kernel from the SAME S_in (the snapshot) and the
                            // same qkv/b/a, into a fresh core. Compares per-layer LOCAL divergence
                            // (chunked vs seq), not compounding: o rel-L2 and S rel-L2. Drift class
                            // is ~1e-4 (metal validation: 7.6e-5); 1e-2+ means a staging bug.
                            let core2 = pool.get_bf16(lin_nh * vd * n);
                            blaunch!(self, "delta_step_prefill", ((lin_nh*nchunk) as u32,1,1), (kd as u32,1,1), smem,
                                (d(&core2), d(&qkv), *s_copy.device_ptr(), b_ptr, a_ptr, stride_pack as i32,
                                 (kd as i32) | ((vd as i32) << 16), d(&la.a_log), d(&la.dt_bias),
                                 (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                                 0u64, 0u64));
                            let s_real = pool.get(s_words);
                            unsafe { cudarc::driver::result::memcpy_dtod_async(
                                *s_real.device_ptr(), s_work_ptr, s_words * 4, self.stream.stream)
                                .expect("xcheck S readback dtod"); }
                            self.sync_stream();
                            let o1 = self.dev.dtoh_sync_copy(&core).expect("xcheck core dtoh");
                            let o2 = self.dev.dtoh_sync_copy(&core2).expect("xcheck core2 dtoh");
                            let m = lin_nh * vd * n;
                            let (mut dd, mut nn) = (0f64, 0f64);
                            for i in 0..m {
                                let a = o1[i].to_f32() as f64; let b = o2[i].to_f32() as f64;
                                dd += (a - b) * (a - b); nn += b * b;
                            }
                            let s1 = self.dev.dtoh_sync_copy(&s_real).expect("xcheck s_real dtoh");
                            let s2 = self.dev.dtoh_sync_copy(&s_copy).expect("xcheck s_copy dtoh");
                            let (mut sd, mut sn) = (0f64, 0f64);
                            for i in 0..s_words {
                                let a = s1[i] as f64; let b = s2[i] as f64;
                                sd += (a - b) * (a - b); sn += b * b;
                            }
                            eprintln!("[gdn-xcheck] layer {:>2}  o rel-L2 {:.3e}   S rel-L2 {:.3e}",
                                      li, (dd / nn.max(1e-30)).sqrt(), (sd / sn.max(1e-30)).sqrt());
                            pool.release_bf16(core2, lin_nh * vd * n);
                            pool.release(s_real, s_words);
                            pool.release(s_copy, s_words);
                        }
                    } else {
                    let gdn_time = crate::opts::var(crate::opt!("gdn-time")).is_ok();
                    if gdn_time { self.sync_stream(); }   // F: drain the queue BEFORE the stopwatch
                    let t_k = std::time::Instant::now();
                    let (gdn_k, gdn_c) = match gdn_mode {
                        GdnStateMode::Fp32 => gdn_prefill_c(lin_nh, vd),
                        GdnStateMode::Ruiz => ("delta_step_prefill_ruiz", 32usize),
                        GdnStateMode::Q8Ef => ("delta_step_prefill_q8ef", 32usize),
                    };
                    let (nchunk_c, smem_c) = gdn_launch_c(kd, vd, gdn_c);
                    blaunch!(self, gdn_k, ((lin_nh*nchunk_c) as u32,1,1), (kd as u32,1,1), smem_c,
                        (d(&core), d(&qkv), s_ptr, b_ptr, a_ptr, stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                         d(&la.a_log), d(&la.dt_bias), (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                         mid_s_ptr, 0u64));
                    if gdn_time {
                        self.sync_stream();
                        eprintln!("[gdn-time] layer {} seq kernel: {:.2} ms", li, t_k.elapsed().as_secs_f32()*1e3);
                    }
                    }
                    if let Some(tmp) = s_q8_fp32_tmp {
                        let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                        blaunch!(self, "gdn_q8_pack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), pack_smem,
                            (s_ptr, d(&tmp), lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                        pool.release(tmp, lin_nh * kd * vd);
                    }
                    let gnormed = pool.get_bf16(value_dim * n);
                    let z_off_z_stride = ((z_stride as u32) << 15) | (z_off as u32);   // packed z: (z_stride<<15)|z_off
                    blaunch!(self, self.gdn_gate_kernel(), ((n*lin_nh) as u32,1,1), (vd as u32,1,1), (vd*4) as u32,
                        (d(&gnormed), d(&core), z_ptr, d(&la.norm), vd as i32, lin_nh as i32, n as i32, fbits(cfg.rms_eps), z_off_z_stride as i32));
                    let mut out = pool.get_bf16_fp("prefill_batch_range:o_proj", h * self.pf8_pad(n), h * self.pf8_pad(n));
                    if self.gdn_shard_factor() > 1 {
                        // AR landing 2: prefill is never fused (chunked, and its FFN epilogue is the
                        // unfused add_residual_b chain — §4) — the fused outcome is impossible.
                        let _ = self.tp_reduce_site(pool, &la.out_proj, &gnormed, &mut out, value_dim, h, n, false);
                    } else {
                        self.gemm_act(&la.out_proj, &gnormed, &mut out, value_dim, h, n);
                    }
                    pool.release_bf16(qkv, conv_dim * n);
                    match hold {
                        GdnInHold::FusedZeroCopy { fused, mtot } => {
                            pool.release_bf16(fused, mtot * np);
                        }
                        GdnInHold::Materialized { qkv: dummy, z, b, a, ba_cap } => {
                            pool.release_bf16(dummy, 1);
                            pool.release_bf16(z, value_dim * np);
                            pool.release_bf16(b, ba_cap);
                            pool.release_bf16(a, ba_cap);
                        }
                    }
                    pool.release_bf16(core, lin_nh*vd*n); pool.release_bf16(gnormed, value_dim*n);
                    out
                }
                LayerType::FullAttention => {
                    let fa = layer.fa.as_ref().unwrap();
                    let (kc_ptr, vc_ptr) = if self.kv_sealkv {
                        state.kv_ptrs(li)
                    } else {
                        // K and V slot bases diverge under k8v4 (K rows 20 B/16, V rows 12 B/16) —
                        // the prefill write/dequant kernels address each cache with its own row size.
                        let k_off = (slot * nkv * kv_stride * self.kv_k_elems_per_pos() * 2) as u64;
                        let v_off = (slot * nkv * kv_stride * self.kv_v_elems_per_pos() * 2) as u64;
                        (
                            *state.k_cache[li].as_ref().unwrap().device_ptr() + k_off,
                            *state.v_cache[li].as_ref().unwrap().device_ptr() + v_off,
                        )
                    };
                    // qwen3_5 fuses a sigmoid output-gate into q_proj ([q|gate]); hy_v3's q_proj is bare.
                    let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
                    let np = self.pf8_pad(n);
                    let mut k = pool.get_bf16(nkv*hd*np);
                    let mut v = pool.get_bf16(nkv*hd*np);
                    let (q, gate) = match &fa.qkv {
                        AttnIn::Fused(w) if qmul == 2 && hd % 8 == 0 => {
                            let mtot = if self.attn_shard_factor() > 1 { nh*hd*qmul + 2*nkv*hd } else { AttnIn::fused_m(cfg) };
                            let mut fused = pool.get_bf16_fp("prefill_batch_range:fused_qkv_2", mtot * self.pf8_pad(n), mtot * self.pf8_pad(n));
                            self.gemm_act(w, &normed, &mut fused, h, mtot, n);
                            let q = pool.get_bf16(nh*hd*n);
                            let g = pool.get_bf16(nh*hd*n);
                            let total8 = (mtot / 8) * n;
                            blaunch!(self, "split_qkv_qgate_vec8_b", grid(total8), (256,1,1), 0,
                                (d(&q), d(&g), d(&k), d(&v), d(&fused), nh as i32, nkv as i32, hd as i32, n as i32));
                            pool.release_bf16(fused, mtot * n);
                            (q, Some(g))
                        }
                        AttnIn::Fused(w) => {
                            let mut qg = pool.get_bf16(nh*hd*qmul*np);
                            let mtot = if self.attn_shard_factor() > 1 { nh*hd*qmul + 2*nkv*hd } else { AttnIn::fused_m(cfg) };
                            let mut fused = pool.get_bf16_fp("prefill_batch_range:fused_qkv_2", mtot * self.pf8_pad(n), mtot * self.pf8_pad(n));
                            self.gemm_act(w, &normed, &mut fused, h, mtot, n);
                            blaunch!(self, "split_qkv_b", grid(mtot*n), (256,1,1), 0,
                                (d(&qg), d(&k), d(&v), d(&fused),
                                 (nh*hd*qmul) as i32, (nkv*hd) as i32, n as i32));
                            pool.release_bf16(fused, mtot * n);
                            if qmul == 2 {
                                let q = pool.get_bf16(nh*hd*n);
                                let g = pool.get_bf16(nh*hd*n);
                                blaunch!(self, "split_qgate_b", grid(nh*hd*n), (256,1,1), 0, (d(&q), d(&g), d(&qg), nh as i32, hd as i32, n as i32, (nh*hd*2) as i32));
                                pool.release_bf16(qg, nh*hd*2*n);
                                (q, Some(g))
                            } else { (qg, None) }
                        }
                        AttnIn::Split { q: qp, k: kp, v: vp } => {
                            let mut qg = pool.get_bf16(nh*hd*qmul*np);
                            self.gemm_act(qp, &normed, &mut qg, h, nh*hd*qmul, n);
                            self.gemm_act(kp, &normed, &mut k, h, nkv*hd, n);
                            self.gemm_act(vp, &normed, &mut v, h, nkv*hd, n);
                            if qmul == 2 {
                                let q = pool.get_bf16(nh*hd*n);
                                let g = pool.get_bf16(nh*hd*n);
                                blaunch!(self, "split_qgate_b", grid(nh*hd*n), (256,1,1), 0, (d(&q), d(&g), d(&qg), nh as i32, hd as i32, n as i32, (nh*hd*2) as i32));
                                pool.release_bf16(qg, nh*hd*2*n);
                                (q, Some(g))
                            } else { (qg, None) }
                        }
                    };
                    // E14: fused per-head norm+rope (byte-identical; see full_attn_batch).
                    if crate::opts::var(crate::opt!("no-fused-perhead-rope")).is_ok() {
                        blaunch!(self, "rmsnorm_perhead_b", ((n*nh) as u32,1,1), (hd as u32,1,1), (hd*4) as u32, (d(&q), d(&q), d(&fa.q_norm), nh as i32, hd as i32, n as i32, fbits(cfg.rms_eps)));
                        blaunch!(self, "rmsnorm_perhead_b", ((n*nkv) as u32,1,1), (hd as u32,1,1), (hd*4) as u32, (d(&k), d(&k), d(&fa.k_norm), nkv as i32, hd as i32, n as i32, fbits(cfg.rms_eps)));
                        blaunch!(self, "rope_b", grid(n*nh*(rdim/2)), (256,1,1), 0, (d(&q), d(&cos), d(&sin), nh as i32, hd as i32, rdim as i32, n as i32));
                        blaunch!(self, "rope_b", grid(n*nkv*(rdim/2)), (256,1,1), 0, (d(&k), d(&cos), d(&sin), nkv as i32, hd as i32, rdim as i32, n as i32));
                    } else {
                        // F0 packed q/k row pitches: (off, stride) = (0, nh*hd) / (0, nkv*hd).
                        blaunch!(self, "rmsnorm_rope_b", ((n*nh) as u32,1,1), (hd as u32,1,1), (hd*4) as u32, (d(&q), d(&fa.q_norm), d(&cos), d(&sin), nh as i32, hd as i32, rdim as i32, n as i32, fbits(cfg.rms_eps), 0i32, (nh*hd) as i32));
                        blaunch!(self, "rmsnorm_rope_b", ((n*nkv) as u32,1,1), (hd as u32,1,1), (hd*4) as u32, (d(&k), d(&fa.k_norm), d(&cos), d(&sin), nkv as i32, hd as i32, rdim as i32, n as i32, fbits(cfg.rms_eps), 0i32, (nkv*hd) as i32));
                    }
                    let mut attn = pool.get_bf16(nh*hd*n);
                    let scale = 1.0f32/(hd as f32).sqrt();
                    // [NW][hd] partial accumulators + [NW] m + [NW] l, for the final softmax merge.
                    // The INNER loop needs no shared memory at all — it is warp shuffles and registers.
                    let nw = (hd / 32) as u32;                 // warps per block (blockDim = hd)
                    let smem = (nw * hd as u32 + 2 * nw) * 4;
                    if self.kv_quant || self.kv_tq || self.kv_k8v4 || self.kv_k8v8 || self.kv_nvfp4 || self.kv_sealkv {
                        let sealkv_old_end = if self.kv_sealkv { state.sealkv_seal_end_host[slot] } else { 0 };
                        let mut sealkv_cur_end = sealkv_old_end;
                        if self.kv_sealkv {
                            // Sub-chunk write + seal (<= 1024 tokens per sub-chunk) so the 2048-entry
                            // tail ring can never wrap around an unsealed token even at PREFILL_CHUNK=8192.
                            let nsub = hd / 128;
                            for off in (0..n).step_by(1024) {
                                let sub_n = (n - off).min(1024);
                                let sub_ps = pos_start + off;
                                let kp = d(&k) + (off * nkv * hd * 2) as u64;
                                let vp = d(&v) + (off * nkv * hd * 2) as u64;
                                blaunch!(self, "write_kv_prefill_sealkv_b", ((sub_n * nkv * nsub) as u32, 1, 1), (32, 1, 1), 0,
                                    (kc_ptr, kp, vp, slot as i32, nkv as i32, hd as i32, sub_n as i32, sub_ps as i32));
                                let next_end = sealkv_target_end(sub_ps + sub_n);
                                if next_end > sealkv_cur_end {
                                    let first_blk = (sealkv_cur_end - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                                    let num_new = (next_end - sealkv_cur_end) / SEALKV_BLK_TOKENS;
                                    self.sealkv_seal_layer_range(kc_ptr, slot, first_blk, num_new);
                                    sealkv_cur_end = next_end;
                                }
                            }
                        } else if self.kv_tq {
                            blaunch!(self, "write_kv_prefill_tq", ((n*nkv) as u32,1,1), (128,1,1),
                                if self.kv_tq_b3 { TQ_ENCODE_SMEM_BYTES_B3 } else { TQ_ENCODE_SMEM_BYTES },
                                (kc_ptr, vc_ptr, d(&k), d(&v), d(&self.tq_tables), kv_stride as i32, nkv as i32, n as i32, pos_start as i32));
                        } else if self.kv_k8v8 {
                            blaunch!(self, "write_kv_prefill_k8v8", grid(n*nkv*(hd/16)), (256,1,1), 0,
                                (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n as i32, pos_start as i32));
                        } else if self.kv_nvfp4 {
                            blaunch!(self, "write_kv_prefill_nvfp4", grid(n*nkv*(hd/16)), (256,1,1), 0,
                                (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n as i32, pos_start as i32));
                        } else if self.kv_k8v4 {
                            blaunch!(self, "write_kv_prefill_k8v4", grid(n*nkv*(hd/16)), (256,1,1), 0,
                                (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n as i32, pos_start as i32));
                        } else {
                            blaunch!(self, "write_kv_prefill_q4", grid(n*nkv*(hd/16)), (256,1,1), 0,
                                (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n as i32, pos_start as i32));
                        }
                        let npos = pos_start + n;
                        let budget = self.kv_mirror_budget(kv_stride);
                        // qwen4_exp QSA on a packed cache (k8v4/SealKV; qsa_enabled refuses q4/tq/k8v8): raw keys
                        // -> the slot's indexer cache, then per-query block selection. The selected
                        // attention below reads the bf16 dequant (mirror or scratch), never the
                        // packed rows — the same values the tiled path would read.
                        let qsa_sel_p: Option<(S, S, bool)> = self.qsa_in(state, fa, li, kv_stride, 0, 0, 0).and_then(|qs| {
                            let keys_ptr = qs.keys_ptr + (slot * kv_stride * self.qsa_key_row_bytes()) as u64;
                            self.qsa_select_prefill(pool, qs.idx, &normed, keys_ptr, qs.fp8_keys, kv_stride, pos_start, n, &cos, &sin)
                        });
                        // Direct on-the-fly quantized QSA prefill (`k8v4` & `SealKV`): reads ONLY
                        // the `<= 2,051` selected positions straight from compressed KV, eliminating
                        // BOTH the `kv_mirror` allocation AND the `> 32K` O(L^2) `1 GiB` `kdq`/`vdq`
                        // re-dequant cliff (scales O(1) KV traffic up to 1M tokens!).
                        if let Some((sel, pos_sel, ad_grp)) = &qsa_sel_p {
                            if (self.kv_k8v4 || self.kv_nvfp4) && self.can_qsa_direct_tc(nh, nkv, hd) {
                                self.qsa_attn_prefill_direct_tc_ptrs(&mut attn, &q, kc_ptr, vc_ptr, kv_stride, nh, nkv, hd, scale, n, pos_start, d(sel), d(pos_sel), *ad_grp);
                            } else if self.kv_sealkv && self.can_qsa_direct_tc(nh, nkv, hd) {
                                self.qsa_attn_prefill_sealkv_ptrs(&mut attn, &q, kc_ptr, slot, nh, nkv, hd, scale, n, d(sel), d(pos_sel), sealkv_cur_end);
                            } else if npos <= budget && (pos_start > 0 || state.kv_mirror[li][slot].is_some()) {
                                let m = state.kv_mirror[li][slot].get_or_insert_with(|| KvMirror {
                                    k: self.dev.alloc_zeros::<half::bf16>(nkv * budget * hd).unwrap(),
                                    v: self.dev.alloc_zeros::<half::bf16>(nkv * budget * hd).unwrap(),
                                    up_to: 0,
                                });
                                let wm = if self.kv_sealkv && sealkv_cur_end > sealkv_old_end {
                                    m.up_to.min(sealkv_old_end)
                                } else {
                                    m.up_to
                                };
                                let (mk, mv) = (d(&m.k), d(&m.v));
                                if npos > wm {
                                    let len = npos - wm;
                                    if self.kv_sealkv {
                                        let nsub = hd / 128;
                                        let dq_k = if self.kv_sealkv_k2v2 { "dequant_kv_sealkv_k2v2_b" } else { "dequant_kv_sealkv_k4v2_b" };
                                        blaunch!(self, dq_k, ((len.div_ceil(4) * nkv * nsub) as u32, 1, 1), (128, 1, 1), 0,
                                            (mk + (wm * hd * 2) as u64, mv + (wm * hd * 2) as u64, kc_ptr,
                                             slot as i32, nkv as i32, hd as i32, len as i32, wm as i32, budget as i32, sealkv_cur_end as i32));
                                    } else {
                                        // k8v4: K int8 / V q4. nvfp4: both channels nvfp4.
                                        let (dq_k, dq_v) = if self.kv_nvfp4 { ("dequant_kv_nvfp4", "dequant_kv_nvfp4") } else { ("dequant_kv_k8v4", "dequant_kv_q4") };
                                        blaunch!(self, dq_k, grid(len*nkv*(hd/16)), (256,1,1), 0,
                                            (mk + (wm * hd * 2) as u64, kc_ptr, nkv as i32, kv_stride as i32,
                                             hd as i32, len as i32, wm as i32, budget as i32));
                                        blaunch!(self, dq_v, grid(len*nkv*(hd/16)), (256,1,1), 0,
                                            (mv + (wm * hd * 2) as u64, vc_ptr, nkv as i32, kv_stride as i32,
                                             hd as i32, len as i32, wm as i32, budget as i32));
                                    }
                                    m.up_to = npos;
                                }
                                self.qsa_attn_prefill_ptrs(&mut attn, &q, mk, mv, budget, nh, nkv, hd, scale, n, d(sel), d(pos_sel));
                            } else {
                                let mut kdq = pool.get_bf16(nkv * npos * hd);
                                let mut vdq = pool.get_bf16(nkv * npos * hd);
                                if self.kv_sealkv {
                                    let nsub = hd / 128;
                                    let dq_k = if self.kv_sealkv_k2v2 { "dequant_kv_sealkv_k2v2_b" } else { "dequant_kv_sealkv_k4v2_b" };
                                    blaunch!(self, dq_k, ((npos.div_ceil(4) * nkv * nsub) as u32, 1, 1), (128, 1, 1), 0,
                                        (d(&kdq), d(&vdq), kc_ptr, slot as i32, nkv as i32, hd as i32, npos as i32, 0i32, npos as i32, sealkv_cur_end as i32));
                                } else {
                                    let (dq_k, dq_v) = if self.kv_nvfp4 { ("dequant_kv_nvfp4", "dequant_kv_nvfp4") } else { ("dequant_kv_k8v4", "dequant_kv_q4") };
                                    blaunch!(self, dq_k, grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                        (d(&kdq), kc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                                    blaunch!(self, dq_v, grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                        (d(&vdq), vc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                                }
                                self.qsa_attn_prefill_ptrs(&mut attn, &q, d(&kdq), d(&vdq), npos, nh, nkv, hd, scale, n, d(sel), d(pos_sel));
                                pool.release_bf16(kdq, nkv*npos*hd); pool.release_bf16(vdq, nkv*npos*hd);
                            }
                        } else if npos <= budget && (pos_start > 0 || state.kv_mirror[li][slot].is_some()) {
                            // Mirror arm. The watermark is the whole rule: rows [0, up_to) are
                            // valid, so the range to dequant is [up_to, npos) — a fresh mirror
                            // catches up [0, npos) once (== the old full dequant), a contiguous
                            // window only its own tokens (up_to == pos_start), a prefix-hit clamp
                            // only the tail past the clamp. Invalidation keeps [0, up_to) honest.
                            let m = state.kv_mirror[li][slot].get_or_insert_with(|| KvMirror {
                                k: self.dev.alloc_zeros::<half::bf16>(nkv * budget * hd).unwrap(),
                                v: self.dev.alloc_zeros::<half::bf16>(nkv * budget * hd).unwrap(),
                                up_to: 0,
                            });
                            // Under SealKV, rows [sealkv_old_end .. pos_start) may have just been
                            // sealed in this window; rewind wm to sealkv_old_end so mirror rows match
                            // the sealed cache bit-for-bit (at most ~256 extra tokens).
                            let wm = if self.kv_sealkv && sealkv_cur_end > sealkv_old_end {
                                m.up_to.min(sealkv_old_end)
                            } else {
                                m.up_to
                            };
                            let (mk, mv) = (d(&m.k), d(&m.v));
                            if npos > wm {
                                let len = npos - wm;
                                // Rows land at (head*budget + wm + t): out head-stride = budget,
                                // base shifted by wm rows (head-uniform shift — see the kernel).
                                if self.kv_sealkv {
                                    let nsub = hd / 128;
                                    let dq_k = if self.kv_sealkv_k2v2 { "dequant_kv_sealkv_k2v2_b" } else { "dequant_kv_sealkv_k4v2_b" };
                                    blaunch!(self, dq_k, ((len.div_ceil(4) * nkv * nsub) as u32, 1, 1), (128, 1, 1), 0,
                                        (mk + (wm * hd * 2) as u64, mv + (wm * hd * 2) as u64, kc_ptr,
                                         slot as i32, nkv as i32, hd as i32, len as i32, wm as i32, budget as i32, sealkv_cur_end as i32));
                                } else if self.kv_tq {
                                    blaunch!(self, "dequant_kv_tq", ((len*nkv) as u32,1,1), (128,1,1), TQ_DEQ_SMEM_BYTES,
                                        (mk + (wm * hd * 2) as u64, mv + (wm * hd * 2) as u64, kc_ptr, vc_ptr,
                                         d(&self.tq_tables), nkv as i32, kv_stride as i32,
                                         len as i32, wm as i32, budget as i32));
                                } else if self.kv_nvfp4 {
                                    blaunch!(self, "dequant_kv_nvfp4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mk + (wm * hd * 2) as u64, kc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                    blaunch!(self, "dequant_kv_nvfp4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mv + (wm * hd * 2) as u64, vc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                } else if self.kv_k8v8 {
                                    // K AND V at int8+fp16 blocks — channel-agnostic reader, twice.
                                    blaunch!(self, "dequant_kv_k8v4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mk + (wm * hd * 2) as u64, kc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                    blaunch!(self, "dequant_kv_k8v4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mv + (wm * hd * 2) as u64, vc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                } else if self.kv_k8v4 {
                                    // K at int8+fp16, V at q4 — the two dequants share one watermark.
                                    blaunch!(self, "dequant_kv_k8v4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mk + (wm * hd * 2) as u64, kc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                    blaunch!(self, "dequant_kv_q4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mv + (wm * hd * 2) as u64, vc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                } else {
                                    blaunch!(self, "dequant_kv_q4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mk + (wm * hd * 2) as u64, kc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                    blaunch!(self, "dequant_kv_q4", grid(len*nkv*(hd/16)), (256,1,1), 0,
                                        (mv + (wm * hd * 2) as u64, vc_ptr, nkv as i32, kv_stride as i32,
                                         hd as i32, len as i32, wm as i32, budget as i32));
                                }
                                m.up_to = npos;
                            }
                            if let Some((sel, pos_sel, _)) = &qsa_sel_p {
                                self.qsa_attn_prefill_ptrs(&mut attn, &q, mk, mv, budget, nh, nkv, hd, scale, n, d(sel), d(pos_sel));
                            } else if n >= PF_MIN && !prefill_scalar() {
                                self.attn_prefill_tiled(pool, &q, mk, mv, budget, nh, nkv, n, pos_start, &mut attn);
                            } else {
                                let qt = (hd / 32).max(1);
                                let ntile = n.div_ceil(qt);
                                blaunch!(self, "gqa_attn_prefill", ((ntile*nh) as u32,1,1), (hd as u32,1,1), 0,
                                    (d(&attn), d(&q), mk, mv, budget as i32, nh as i32, nkv as i32, hd as i32,
                                     fbits(scale), n as i32, pos_start as i32));
                            }
                        } else {
                        // Full re-dequant scratch: a slot's FIRST window (mirror not yet paid for)
                        // and every window past the budget — the 128K case keeps the old O(L²)
                        // beyond 32K, trading bounded memory for it; the 26K-class win is entirely
                        // in the mirror arm above.
                        let mut kdq = pool.get_bf16(nkv * npos * hd);
                        let mut vdq = pool.get_bf16(nkv * npos * hd);
                        if self.kv_sealkv {
                            let nsub = hd / 128;
                            let dq_k = if self.kv_sealkv_k2v2 { "dequant_kv_sealkv_k2v2_b" } else { "dequant_kv_sealkv_k4v2_b" };
                            blaunch!(self, dq_k, ((npos.div_ceil(4) * nkv * nsub) as u32, 1, 1), (128, 1, 1), 0,
                                (d(&kdq), d(&vdq), kc_ptr, slot as i32, nkv as i32, hd as i32, npos as i32, 0i32, npos as i32, sealkv_cur_end as i32));
                        } else if self.kv_tq {
                            blaunch!(self, "dequant_kv_tq", ((npos*nkv) as u32,1,1), (128,1,1), TQ_DEQ_SMEM_BYTES,
                                (d(&kdq), d(&vdq), kc_ptr, vc_ptr, d(&self.tq_tables),
                                 nkv as i32, kv_stride as i32, npos as i32, 0i32, npos as i32));
                        } else if self.kv_nvfp4 {
                            blaunch!(self, "dequant_kv_nvfp4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&kdq), kc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                            blaunch!(self, "dequant_kv_nvfp4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&vdq), vc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                        } else if self.kv_k8v8 {
                            // K AND V at int8+fp16 blocks — dequant_kv_k8v4 is channel-agnostic.
                            blaunch!(self, "dequant_kv_k8v4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&kdq), kc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                            blaunch!(self, "dequant_kv_k8v4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&vdq), vc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                        } else if self.kv_k8v4 {
                            // K at int8+fp16, V at q4 — the same pair the mirror arm launches.
                            blaunch!(self, "dequant_kv_k8v4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&kdq), kc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                            blaunch!(self, "dequant_kv_q4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&vdq), vc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                        } else {
                            blaunch!(self, "dequant_kv_q4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&kdq), kc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                            blaunch!(self, "dequant_kv_q4", grid(npos*nkv*(hd/16)), (256,1,1), 0,
                                (d(&vdq), vc_ptr, nkv as i32, kv_stride as i32, hd as i32, npos as i32, 0i32, npos as i32));
                        }
                        let (kqs, vqs) = (d(&kdq), d(&vdq));
                        if let Some((sel, pos_sel, _)) = &qsa_sel_p {
                            self.qsa_attn_prefill_ptrs(&mut attn, &q, kqs, vqs, npos, nh, nkv, hd, scale, n, d(sel), d(pos_sel));
                        } else if n >= PF_MIN && !prefill_scalar() {
                            self.attn_prefill_tiled(pool, &q, kqs, vqs, npos, nh, nkv, n, pos_start, &mut attn);
                        } else {
                            let qt = (hd / 32).max(1);
                            let ntile = n.div_ceil(qt);
                            blaunch!(self, "gqa_attn_prefill", ((ntile*nh) as u32,1,1), (hd as u32,1,1), 0,
                                (d(&attn), d(&q), kqs, vqs, npos as i32, nh as i32, nkv as i32, hd as i32,
                                 fbits(scale), n as i32, pos_start as i32));
                        }
                        pool.release_bf16(kdq, nkv*npos*hd); pool.release_bf16(vdq, nkv*npos*hd);
                        }
                        if let Some((a, b, _)) = qsa_sel_p { self.qsa_release(pool, a, b, n); }
                    } else {
                    blaunch!(self, "write_kv_prefill", grid(n*nkv*hd), (256,1,1), 0, (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n as i32, pos_start as i32));
                    // qwen4_exp QSA: raw keys → the slot's cache, then per-query block selection.
                    let qsa_sel: Option<(S, S, bool)> = self.qsa_in(state, fa, li, kv_stride, 0, 0, 0).and_then(|qs| {
                        let keys_ptr = qs.keys_ptr + (slot * kv_stride * self.qsa_key_row_bytes()) as u64;
                        self.qsa_select_prefill(pool, qs.idx, &normed, keys_ptr, qs.fp8_keys, kv_stride, pos_start, n, &cos, &sin)
                    });
                    if let Some((sel, pos_sel, ad_grp)) = &qsa_sel {
                        let ta = std::time::Instant::now();
                        if self.can_qsa_g8_tc(nh, nkv, hd, n, *ad_grp) {
                            self.qsa_attn_prefill_g8_ptrs(&mut attn, &q, kc_ptr, vc_ptr, kv_stride, nh, nkv, hd, scale, n, pos_start, d(sel), d(pos_sel));
                        } else {
                            self.qsa_attn_prefill_ptrs(&mut attn, &q, kc_ptr, vc_ptr, kv_stride, nh, nkv, hd, scale, n, d(sel), d(pos_sel));
                        }
                        if crate::opts::var(crate::opt!("qsa-time")).is_ok() { self.sync_stream(); eprintln!("[qsa-time] prefill n={n}: selected attention {:.2} ms", ta.elapsed().as_secs_f32()*1e3); }
                    } else if n >= PF_MIN && !prefill_scalar() {
                        self.attn_prefill_tiled(pool, &q, kc_ptr, vc_ptr, kv_stride, nh, nkv, n, pos_start, &mut attn);
                    } else {
                        let qt = (hd / 32).max(1);              // one query per warp (GQA_PF_QT at hd=256)
                        let ntile = n.div_ceil(qt);
                        blaunch!(self, "gqa_attn_prefill", ((ntile*nh) as u32,1,1), (hd as u32,1,1), 0, (d(&attn), d(&q), kc_ptr, vc_ptr, kv_stride as i32, nh as i32, nkv as i32, hd as i32, fbits(scale), n as i32, pos_start as i32));
                    }
                    if let Some((a, b, _)) = qsa_sel { self.qsa_release(pool, a, b, n); }
                    }
                    if let Some(g) = &gate {
                        blaunch!(self, "sigmoid_gate_b", grid(nh*hd*n), (256,1,1), 0, (d(&attn), d(g), (nh*hd*n) as i32));
                    }
                    // FIX #3 (2026-09-11): pad to pf8_pad(n) — the pf8 prefill lane writes
                    // tp64 = ceil(n/64)*64 rows (gemm_fp8_prefill_e asserts out covers them);
                    // an unpadded h*n alloc panics whenever the pool's power-of-2 capacity
                    // lands below tp64*h (observed: prefix-hit tail chunk n=408 -> tp64=448,
                    // out 2^21 < 448*5120, ladder d0 8.6k_r2 deterministic panic). Mirrors the
                    // gdn out_proj / batch-mixer pad from 74a4611; the downstream release at
                    // h*n is capacity-keyed, not length-keyed, so it stays as-is.
                    let mut out = pool.get_bf16_fp("prefill_batch_range:o_proj_fullattn", h * self.pf8_pad(n), h * self.pf8_pad(n));
                    if self.attn_shard_factor() > 1 {
                        // AR landing 2: prefill is never fused (chunked, and its FFN epilogue is the
                        // unfused add_residual_b chain — §4) — the fused outcome is impossible.
                        let _ = self.tp_reduce_site(pool, &fa.o_proj, &attn, &mut out, nh*hd, h, n, false);
                    } else {
                        self.gemm_act(&fa.o_proj, &attn, &mut out, nh*hd, h, n);
                    }
                    pool.release_bf16(k, nkv*hd*n); pool.release_bf16(v, nkv*hd*n);
                    pool.release_bf16(q, nh*hd*n); pool.release_bf16(attn, nh*hd*n);
                    if let Some(g) = gate { pool.release_bf16(g, nh*hd*n); }
                    out
                }
            };
            if trace_pf {
                self.sync_stream();
                let now = std::time::Instant::now();
                let dt = now.duration_since(pf_phase).as_secs_f64();
                pf_mixer += dt; pf_layer_mixer[li] += dt;
                pf_phase = now;
            }
            if q4 {
                if sp_hc_on {
                    let resid_sp = d(&residual) + (sp_base * rw * 2) as u64;
                    let inj_sp = d(inj.as_ref().unwrap()) + (sp_base * hcn * 4) as u64;
                    let out_sp = d(&normed) + (sp_base * h * 2) as u64;
                    let pend_sp = d(&mixer) + (sp_base * h * 2) as u64;
                    self.hc_pre_p_ptrs(pool, out_sp, inj_sp, resid_sp, &layer.hc.as_ref().unwrap().1, sp_n, pend_sp);
                    sp_all_gather(d(&normed), h, sp_ag_elems, "sp_hc pre-ffn all_gather");
                } else {
                    self.hc_pre_p(pool, &normed, inj.as_ref(), d(&residual), &layer.hc.as_ref().unwrap().1, n, Some(&mixer));
                }
            } else {
            blaunch!(self, "fused_res_rmsnorm_b", (n as u32,1,1), (1024,1,1), (4096) as u32,
                (d(&normed), d(&residual), d(&mixer), d(&layer.post_ln), h as i32, n as i32, fbits(cfg.rms_eps)));
            // --layer-csum: post-MIXER residual (pre-FFN) — splits GDN/attn corruption from MLP.
            if crate::opts::var(crate::opt!("layer-csum")).is_ok() {
                let base = *residual.device_ptr() as cudarc::driver::sys::CUdeviceptr;
                let mut acc = String::new();
                for r in [0usize, n / 2, n - 1] {
                    let mut tmp = vec![0u8; h * 2];
                    unsafe {
                        cudarc::driver::result::memcpy_dtoh_sync(&mut tmp, base + (r * h * 2) as u64)
                    }.expect("csum dtoh");
                    let (mut s, mut mx) = (0.0f64, 0.0f32);
                    for ch in tmp.chunks_exact(2) {
                        let f = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                        s += f as f64; if f.abs() > mx { mx = f.abs(); }
                    }
                    acc.push_str(&format!(" MX{s}:{s:.4}/{mx:.4}"));
                }
                eprintln!("[csum] L{li} n{n}{acc}");
            }
            // Phase-8 [fh]: WHOLE-buffer FNV of the residual at both per-layer points — the
            // 3-row csum can miss a divergence that starts between the sampled rows.
            if crate::opts::var(crate::opt!("layer-fullhash")).is_ok() {
                let host = self.dev.dtoh_sync_copy(&residual).unwrap_or_default();
                let n_real = (h * n).min(host.len());
                let mut x: u64 = 1469598103934665603;
                for v in host.iter().take(n_real) { for b in v.to_bits().to_le_bytes() { x ^= b as u64; x = x.wrapping_mul(1099511628211); } }
                let host2 = self.dev.dtoh_sync_copy(&normed).unwrap_or_default();
                let mut x2: u64 = 1469598103934665603;
                for v in host2.iter().take(n_real) { for b in v.to_bits().to_le_bytes() { x2 ^= b as u64; x2 = x2.wrapping_mul(1099511628211); } }
                eprintln!("[fh] L{li} n{n} MX {:012x} nx {:012x}", x & 0xFFFFFFFFFFFF, x2 & 0xFFFFFFFFFFFF);
            }
            }
            let ReduceOut::Full(mlp_out) = self.ffn_batch(pool, &normed, &layer.mlp, n, self.ffn_shard_factor() > 1, false) else {
                unreachable!("AR landing 2: prefill never fuses the FFN epilogue")
            };
            if trace_pf {
                self.sync_stream();
                let now = std::time::Instant::now();
                let dt = now.duration_since(pf_phase).as_secs_f64();
                pf_ffn += dt; pf_layer_ffn[li] += dt;
                pf_phase = now;
            }
            let tot = h * n;
            if q4 {
                let needs_res_now = xchain_active()
                    || crate::opts::var(crate::opt!("layer-csum")).is_ok()
                    || crate::opts::var(crate::opt!("layer-fullhash")).is_ok()
                    || self.dflash_tap.as_ref().is_some_and(|t| t.wide.is_some() && t.tap_index(li).is_some())
                    || (self.df2_prime.is_some() && !crate::dflash2::is_causal()
                        && crate::dflash2::tap_layers().contains(&li))
                    || (self.dspark_prime.is_some()
                        && crate::dspark::TAP_LAYERS.iter().any(|&l| (l as i32 + Self::dspark_tap_shift()) == li as i32));
                if needs_res_now {
                    self.hc_post(d(&residual), &mlp_out, inj.as_ref().unwrap(), n);
                    pool.release_bf16(mlp_out, h * n);
                } else {
                    hc_pend = Some(mlp_out);
                }
            } else {
                blaunch!(self, "add_residual_b", grid(tot), (256,1,1), 0, (d(&residual), d(&residual), d(&mlp_out), tot as i32));
                pool.release_bf16(mlp_out, h * n);
            }
            // Flake hunt (2026-08-26): fingerprint the post-FFN residual per layer (rows
            // 0 / n/2 / n-1 as f32) so a dual-prefill divergence names its FIRST layer.
            if xchain_active() {
                let rows = [0usize, n / 2, n - 1];
                let mut fp = Vec::with_capacity(rows.len() * h);
                let base = *residual.device_ptr() as cudarc::driver::sys::CUdeviceptr;
                for r in rows {
                    let mut tmp = vec![0u8; h * 2];
                    unsafe {
                        cudarc::driver::result::memcpy_dtoh_sync(&mut tmp, base + (r * h * 2) as u64)
                    }.expect("fp dtoh");
                    for ch in tmp.chunks_exact(2) {
                        fp.push(half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                    }
                }
                xchain_capture(|c| c.layer_outputs.push(fp));
            }
            // --layer-csum (diagnostic): 3-row checksum of the post-FFN residual per layer —
            // TP bring-up bisect: same prompt at TP=1 vs TP=N, first divergent layer names the
            // corrupt stage. Rows (not the whole buffer) keep the per-layer cost trivial.
            if crate::opts::var(crate::opt!("layer-csum")).is_ok() {
                let base = *residual.device_ptr() as cudarc::driver::sys::CUdeviceptr;
                let mut acc = String::new();
                for r in [0usize, n / 2, n - 1] {
                    let mut tmp = vec![0u8; h * 2];
                    unsafe {
                        cudarc::driver::result::memcpy_dtoh_sync(&mut tmp, base + (r * h * 2) as u64)
                    }.expect("csum dtoh");
                    let (mut s, mut mx) = (0.0f64, 0.0f32);
                    for ch in tmp.chunks_exact(2) {
                        let f = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                        s += f as f64; if f.abs() > mx { mx = f.abs(); }
                    }
                    acc.push_str(&format!(" r{s}:{s:.4}/{mx:.4}"));
                }
                eprintln!("[csum] L{li} n{n}{acc}");
            }
            if crate::opts::var(crate::opt!("layer-fullhash")).is_ok() {
                let host = self.dev.dtoh_sync_copy(&residual).unwrap_or_default();
                let n_real = (h * n).min(host.len());
                let mut x: u64 = 1469598103934665603;
                for v in host.iter().take(n_real) { for b in v.to_bits().to_le_bytes() { x ^= b as u64; x = x.wrapping_mul(1099511628211); } }
                eprintln!("[fh] L{li} n{n} r {:012x}", x & 0xFFFFFFFFFFFF);
            }
            // P14 DFlash v1 PROMPT capture. The post-FFN-add residual IS hidden_states[l+1] — the
            // same tap source the decode/verify paths capture — written POSITION-ADDRESSED into the
            // wide ctx feature at the window's absolute column (`wide_pos`, set per window by the
            // scheduler). This is the ONLY site allowed to use the wide surface: the prefill is
            // EAGER, so the destination column is a live host value, whereas inside a captured graph
            // it would be baked at capture time (see the verify site below).
            //
            // This site did not exist before the P14 repair. Without it the serving lane's ctx
            // feature was NEVER written by any forward: `dflash_prime` D2D'd an `alloc_zeros`
            // surface (`alloc_zeros` does not zero — it is an async alloc) into the lane's feature,
            // so the drafter conditioned on garbage for every prompt position. The single-process
            // probe never showed it because it primes token-by-token through the ring staging.
            if let Some(tap) = &self.dflash_tap {
                if let Some(w) = &tap.wide {
                    if let Some(k) = tap.tap_index(li) {
                        let p0 = tap.wide_pos.load(std::sync::atomic::Ordering::Relaxed);
                        if p0 + n <= tap.wide_stride {
                            crate::dflash::tap_capture_to(&self.dev, self.stream.stream,
                                *w.device_ptr() as u64, tap.nctx * h, p0,
                                *residual.device_ptr() as u64, h, n, k);
                        } else {
                            crate::dflash::warn_wide_skip(p0, n, tap.wide_stride);
                        }
                    }
                }
            }
            // S5F DFlash2 prompt-prime capture: the post-FFN-add residual IS hidden_states[l+1] —
            // the same tap source the decode/verify path captures. The prefill runs at window
            // width n (up to PREFILL_CHUNK ≫ 8), so the tap lands in the WIDE prime sink, not the
            // 8-column staging. DEFAULT OFF (df2_prime == None): one Option read per layer — free.
            if let Some(ps) = &self.df2_prime {
                if !(q4 && crate::dflash2::is_causal()) {
                    if let Some(k) = crate::dflash2::tap_layers().iter().position(|&l| l == li) {
                        crate::dflash2::capture::capture_cols_into(&self.dev, &self.stream,
                            *ps.taps.device_ptr() as u64, crate::dflash2::tap_concat_dim(),
                            *residual.device_ptr() as u64, h, hcn, n, k);
                    }
                }
            }
            // WI1 DSpark prompt-prime twin (same wide buffer shape, dspark taps).
            if let Some(ps) = &self.dspark_prime {
                if let Some(k) = crate::dspark::TAP_LAYERS.iter().position(|&l| (l as i32 + Self::dspark_tap_shift()) == li as i32) {
                    crate::dflash2::capture::capture_cols_into(&self.dev, &self.stream,
                        *ps.taps.device_ptr() as u64, crate::dspark::TAP_CONCAT_DIM,
                        *residual.device_ptr() as u64, h, hcn, n, k);
                }
            }
            pool.release_bf16(mixer, h*n);
        }
        drop(sp_guard);
        // Milestone 5 (Item #9): SEED shallow prefill emitters — when engaged (`lo == 0`,
        // `seed_emitters.safetensors` loaded), emit deep layers `(cut+1)..hi` for bulk tokens
        // `0..n_bulk` directly from `h_cut`, then run exact full-precision `(cut+1)..hi` on the
        // final `frontier` tokens (`n_bulk..n`).
        if let Some((cut, frontier)) = seed_plan {
            if let Some(p) = hc_pend.take() {
                self.hc_post(d(&residual), &p, inj.as_ref().unwrap(), n);
                pool.release_bf16(p, h * n);
            }
            let n_bulk = n - frontier;
            let h_cut = pool.get_bf16(h * self.pf8_pad(n_bulk));
            if q4 {
                self.hc_pre(pool, &h_cut, None, d(&residual), &self.layers[cut + 1].hc.as_ref().unwrap().0, n_bulk);
            } else {
                blaunch!(self, "rmsnorm_b", (n_bulk as u32, 1, 1), (1024, 1, 1), 4096u32,
                    (d(&h_cut), d(&residual), d(&self.layers[cut + 1].input_ln), h as i32, n_bulk as i32, fbits(cfg.rms_eps)));
            }
            self.seed_emit_deep_bulk(pool, &h_cut, state, slot, kv_stride, pos_start, n_bulk, &cos, &sin);
            pool.release_bf16(h_cut, h * self.pf8_pad(n_bulk));
            if let Some(i) = inj { pool.release(i, hcn * n); }
            pool.release(cos, n * rdim);
            pool.release(sin, n * rdim);
            pool.release_bf16(normed, h * self.pf8_pad(n));
            let res_front = self.dev.alloc_zeros::<half::bf16>(rw * frontier).expect("seed res_front");
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *res_front.device_ptr(),
                    *residual.device_ptr() + (n_bulk * rw * 2) as u64,
                    frontier * rw * 2,
                    self.stream.stream,
                ).expect("seed copy frontier in");
            }
            let (tok, res_front_out) = self.prefill_batch_range(
                pool, &prompt[n_bulk..], state, slot, kv_stride, pos_start + n_bulk, cut + 1, hi, Some(res_front),
            );
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *residual.device_ptr() + (n_bulk * rw * 2) as u64,
                    *res_front_out.device_ptr(),
                    frontier * rw * 2,
                    self.stream.stream,
                ).expect("seed copy frontier out");
            }
            self.sync_stream();
            self.frontier_commit_window(state, slot, pos_start, n);
            return (tok, residual, None);
        }
        if hi < self.layers.len() {
            if let Some(p) = hc_pend.take() {
                self.hc_post(d(&residual), &p, inj.as_ref().unwrap(), n);
                pool.release_bf16(p, h * n);
            }
            if let Some(i) = inj { pool.release(i, hcn * n); }
            pool.release(cos, n * rdim);
            pool.release(sin, n * rdim);
            // PP-prefill lower range: no final norm / LM head here. The residual stream is the
            // chunk's crossing artifact (bf16 [n, h]) — return it; the caller ships it to the
            // upper-range box or resumes in-process (on-box split validation).
            pool.release_bf16(normed, h*n);
            return (0u32, residual, None);
        }
        if lo == 0 {
            self.frontier_commit_window(state, slot, pos_start, n);
        }
        if self.kv_sealkv {
            let target = sealkv_target_end(pos_start + n);
            if target > state.sealkv_seal_end_host[slot] {
                self.sealkv_set_seal_end(state, slot, target);
            }
        }
        pool.release(cos, n * rdim);
        pool.release(sin, n * rdim);
        // Phase P0 / P5: intermediate prefill chunks (`w1 < plen`) need neither final norm/lm_head
        // nor argmax/sync/dtoh — flush pending HC post into `residual` only if MTP prime or caller reads it.
        let need_full_res = return_full_residual;
        if !need_logits && prompt_lp_targets.is_none() && !xchain_active() {
            if sp_hc_on {
                if need_full_res {
                    if let Some(p) = hc_pend.take() {
                        let resid_sp = d(&residual) + (sp_base * rw * 2) as u64;
                        let inj_sp = d(inj.as_ref().unwrap()) + (sp_base * hcn * 4) as u64;
                        let pend_sp = d(&p) + (sp_base * h * 2) as u64;
                        self.hc_post_ptrs(resid_sp, pend_sp, inj_sp, sp_n);
                        pool.release_bf16(p, h * n);
                    }
                    sp_all_gather(d(&residual), rw, sp_n * rw, "sp_hc mtp residual all_gather");
                } else if let Some(p) = hc_pend.take() {
                    pool.release_bf16(p, h * n);
                }
            } else if let Some(p) = hc_pend.take() {
                if need_full_res || crate::opts::var(crate::opt!("dump-pfhash")).is_ok() {
                    self.hc_post(d(&residual), &p, inj.as_ref().unwrap(), n);
                }
                pool.release_bf16(p, h * n);
            }
            if let Some(i) = inj { pool.release(i, hcn * n); }
            pool.release_bf16(normed, h * n);
            if n_snaps > 0 { self.sync_stream(); }
            return (0u32, residual, None);
        }
        // Phase P5: Fast last-token-only final HC-4 norm when only the final token's logits are needed
        // (avoids running `hc_pre_p` across all 8,192 tokens + avoids `out[n, h]` alloc!).
        let fast_q4_last_only = q4
            && prompt_lp_targets.is_none()
            && !xchain_active()
            && crate::opts::var(crate::opt!("tail-fixed")).is_err()
            && crate::opts::var(crate::opt!("dump-pfhash")).is_err()
            && !need_full_res;
        if fast_q4_last_only {
            let mut last = pool.get_bf16(h);
            let resid_last = d(&residual) + ((n - 1) * rw * 2) as u64;
            let inj_last = inj.as_ref().map(|i| d(i) + ((n - 1) * hcn * 4) as u64).unwrap_or(0);
            let pend_last = hc_pend.as_ref().map(|p| d(p) + ((n - 1) * h * 2) as u64).unwrap_or(0);
            if sp_hc_on {
                // Token `n - 1` belongs to `sp_last_owner`; other ranks zero `last` and 4 KiB all-reduce broadcasts exact result.
                if sp_rank == sp_last_owner {
                    self.hc_pre_p_ptrs(pool, d(&last), inj_last, resid_last, self.hc_mixer.as_ref().unwrap(), 1, pend_last);
                } else {
                    self.memset_compute_stream(d(&last), h * 2);
                }
                self.tp_all_reduce_bf16(&mut last, h);
            } else {
                self.hc_pre_p_ptrs(pool, d(&last), inj_last, resid_last, self.hc_mixer.as_ref().unwrap(), 1, pend_last);
            }
            if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
            if let Some(i) = inj { pool.release(i, hcn * n); }
            pool.release_bf16(normed, h * n);
            let block = 1024u32;
            let token_id_dev = self.dev.alloc_zeros::<i32>(1).unwrap();
            if self.cfg.lm_head_fp32 {
                let logits = self.logits_batch_f32(pool, &last, 1);
                blaunch!(self, "argmax_f32_b", (1,1,1), (block,1,1), (block*8),
                    (*token_id_dev.device_ptr() as u64, d(&logits), v as i32, 1));
                pool.release(logits, v);
            } else {
                let logits = self.logits_batch(pool, &last, 1);
                blaunch!(self, "argmax_b", (1,1,1), (block,1,1), (block*8),
                    (*token_id_dev.device_ptr() as u64, d(&logits), v as i32, 1));
                pool.release_bf16(logits, v);
            }
            pool.release_bf16(last, h);
            self.sync_stream();
            let tid = self.dev.dtoh_sync_copy(&token_id_dev).unwrap();
            return (tid[0] as u32, residual, None);
        }
        if sp_hc_on {
            // MTP-only fallback: materialize full `residual` across both ranks before standard final norm.
            if let Some(p) = hc_pend.take() {
                let resid_sp = d(&residual) + (sp_base * rw * 2) as u64;
                let inj_sp = d(inj.as_ref().unwrap()) + (sp_base * hcn * 4) as u64;
                let pend_sp = d(&p) + (sp_base * h * 2) as u64;
                self.hc_post_ptrs(resid_sp, pend_sp, inj_sp, sp_n);
                pool.release_bf16(p, h * n);
            }
            sp_all_gather(d(&residual), rw, sp_n * rw, "sp_hc final mtp residual all_gather");
        }
        let out = pool.get_bf16(h * n);
        if q4 {
            self.hc_pre_p(pool, &out, inj.as_ref(), d(&residual), self.hc_mixer.as_ref().unwrap(), n, hc_pend.as_ref());
            if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
        } else {
        blaunch!(self, "rmsnorm_b", (n as u32,1,1), (1024,1,1), (4096) as u32,
            (d(&out), d(&residual), d(&self.final_norm), h as i32, n as i32, fbits(cfg.rms_eps)));
        }
        if let Some(i) = inj { pool.release(i, hcn * n); }
        let _ = rw;
        pool.release_bf16(normed, h*n);

        // Phase P0: OOM-free sub-chunked (`L_CHUNK=128`, <= 64 MiB transient!) FP64 prompt logprobs.
        // Supports BOTH TP=1 and TP=2..8 (vocab-parallel 32 B/row RDMA all-gather — zero full-vocab gather!).
        if let Some(targets) = prompt_lp_targets {
            assert_eq!(targets.len(), n, "prompt_lp_targets len mismatch");
            const L_CHUNK: usize = 128;
            let mut lps_out = Vec::with_capacity(n);
            let mut last_tok: u32 = 0;
            let use_vp = self.tp_world > 1 && self.lm_head_sharded && self.vocab_shard_factor() > 1 && self.tp_fabric.is_some();
            let sub_h = pool.get_bf16(h * L_CHUNK);
            let lp_dev = self.dev.alloc_zeros::<f32>(L_CHUNK).unwrap();
            let am_dev = self.dev.alloc_zeros::<i32>(L_CHUNK).unwrap();
            for c0 in (0..n).step_by(L_CHUNK) {
                let cb = L_CHUNK.min(n - c0);
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *sub_h.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                        (*out.device_ptr() as cudarc::driver::sys::CUdeviceptr) + (c0 * h * 2) as u64,
                        cb * h * 2,
                        self.stream.stream,
                    ).expect("prompt_lp sub_h dtod");
                }
                let tgt_dev = self.dev.htod_sync_copy(&targets[c0..c0 + cb]).expect("htod prompt_lp targets");
                self.dev.synchronize().unwrap();
                if use_vp {
                    let (local_logits, v_off, v_local) = self.logits_batch_local_bf16(pool, &sub_h, cb);
                    let world = self.tp_world as usize;
                    let rank = self.tp_rank.max(0) as usize;
                    let per_rank_bytes = cb * 4 * 8;
                    let stage = self.dev.alloc_zeros::<f64>(world * cb * 4).unwrap();
                    self.dev.synchronize().unwrap(); // NULL-stream alloc/memset must complete before self.stream writes
                    let stage_ptr = *stage.device_ptr() as u64;
                    let own_ptr = stage_ptr + (rank * per_rank_bytes) as u64;
                    blaunch!(self, "prompt_lse_local_fp64_b", (cb as u32, 1, 1), (256, 1, 1), 0,
                        (own_ptr, d(&local_logits), *tgt_dev.device_ptr() as u64,
                         v_off as i32, v_local as i32, cb as i32));
                    pool.release_bf16(local_logits, v_local * cb);
                    let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * per_rank_bytes, per_rank_bytes)).collect();
                    self.tp_fabric.as_ref().unwrap()
                        .all_gather_bytes_raw(self.stream.stream, &self.stream, stage_ptr, &spans)
                        .expect("prompt_lp vp all_gather");
                    self.sync_stream();
                    let gathered = self.dev.dtoh_sync_copy(&stage).unwrap();
                    for r in 0..cb {
                        let mut gmax = f64::NEG_INFINITY;
                        let mut gbest_pk: u64 = 0;
                        let mut tgt_val = f64::NAN;
                        for rk in 0..world {
                            let base = (rk * cb + r) * 4;
                            let lm = gathered[base];
                            let tv = gathered[base + 2];
                            let pk = gathered[base + 3].to_bits();
                            if lm > gmax { gmax = lm; }
                            if pk > gbest_pk { gbest_pk = pk; }
                            if !tv.is_nan() { tgt_val = tv; }
                        }
                        let mut gsum = 0.0f64;
                        for rk in 0..world {
                            let base = (rk * cb + r) * 4;
                            let lm = gathered[base];
                            let ls = gathered[base + 1];
                            gsum += ls * (lm - gmax).exp();
                        }
                        let best_id = 0xFFFF_FFFFu32.wrapping_sub((gbest_pk & 0xFFFF_FFFF) as u32);
                        let score_v = if targets[c0 + r] < 0 { gmax } else { tgt_val };
                        lps_out.push((score_v - gmax - gsum.ln()) as f32);
                        if c0 + r == n - 1 { last_tok = best_id; }
                    }
                } else {
                    let logits = self.logits_batch(pool, &sub_h, cb);
                    blaunch!(self, "prompt_logprobs_fp64_b", (cb as u32, 1, 1), (256, 1, 1), 0,
                        (*lp_dev.device_ptr() as u64, *am_dev.device_ptr() as u64,
                         d(&logits), *tgt_dev.device_ptr() as u64, v as i32, cb as i32));
                    pool.release_bf16(logits, v * cb);
                    self.sync_stream();
                    let lph = self.dev.dtoh_sync_copy(&lp_dev).unwrap();
                    let amh = self.dev.dtoh_sync_copy(&am_dev).unwrap();
                    lps_out.extend_from_slice(&lph[..cb]);
                    if c0 + cb == n { last_tok = amh[cb - 1] as u32; }
                }
            }
            pool.release_bf16(sub_h, h * L_CHUNK);
            pool.release_bf16(out, h * n);
            return (last_tok, residual, Some(lps_out));
        }
        // NOTE: `residual` (the pre-final-RMSNorm backbone hidden) is kept and returned — the MTP
        // head consumes the PRE-norm hidden (it applies its own pre_fc_norm_hidden). Returning the
        // post-norm `out` would double-normalize and materially cut MTP acceptance.

        // Argmax at last position only — so run the LM head (the model's single largest GEMM) on
        // the LAST hidden column alone, not on all n positions. Previously this computed full-vocab
        // logits for every prompt position and discarded columns 0..n-2 unread: at an 8K window that
        // is a 248320×8192 GEMM of waste plus a multi-GB logits buffer and its first-touch memset,
        // paid PER prefill window. Column n-1 of `out` ([h, n] column-major) is contiguous.
        // Flake-hunt fix candidate (2026-08-26): persistent NON-pooled tail buffers. The
        // dual-prefill divergence corrupted `last`/`logits` with foreign real values
        // (timing-dependent flavor: uniform NaN one run, wrong-row data the next) — the
        // signature of two live pool slices aliasing one allocation. --tail-fixed=1
        // takes the whole first-token tail out of the pool.
        if crate::opts::var(crate::opt!("tail-fixed")).is_ok() {
            static TL: std::sync::OnceLock<std::sync::Mutex<Option<B>>> = std::sync::OnceLock::new();
            let cell = TL.get_or_init(|| std::sync::Mutex::new(None));
            let mut gtl = cell.lock().unwrap();
            if gtl.is_none() { *gtl = Some(self.dev.alloc_zeros::<half::bf16>(h).unwrap()); }
            let tl = gtl.as_ref().unwrap();
            self.copy_col_w(*tl.device_ptr() as u64, &out, n - 1, h);
            static TG: std::sync::OnceLock<std::sync::Mutex<Option<B>>> = std::sync::OnceLock::new();
            let cellg = TG.get_or_init(|| std::sync::Mutex::new(None));
            let mut gtg = cellg.lock().unwrap();
            if gtg.is_none() { *gtg = Some(self.dev.alloc_zeros::<half::bf16>(v).unwrap()); }
            let tlog = gtg.as_mut().unwrap();
            let w = self.lm_head.as_ref().unwrap_or(&self.embed);
            self.gemm_act(w, tl, tlog, h, v, 1);
            let token_id_dev = self.dev.alloc_zeros::<i32>(1).unwrap();
            let block = 1024u32;
            blaunch!(self, "argmax_b", (1,1,1), (block,1,1), (block*8),
                (*token_id_dev.device_ptr() as u64, d(tlog), v as i32, 1));
            pool.release_bf16(out, h*n);
            self.sync_stream();
            let tid = self.dev.dtoh_sync_copy(&token_id_dev).unwrap();
            if xchain_active() {
                let pl: Vec<f32> = self.dev.dtoh_sync_copy(tlog).unwrap()[..v].iter().map(|b| half::bf16::to_f32(*b)).collect();
                let mut g = XCHAIN.get_or_init(|| parking_lot::Mutex::new(Vec::new())).lock();
                if let Some(e) = g.last_mut() { e.prefill_logits = pl; }
            }
            return (tid[0] as u32, residual, None);
        }
        let mut last = pool.get_bf16(h);
        if xchain_active() {
            // capture `out` row n-1 (the copy SOURCE) BEFORE the dtod
            let mut tmp = vec![0u8; h * 2];
            unsafe {
                cudarc::driver::result::memcpy_dtoh_sync(&mut tmp,
                    (*out.device_ptr() as cudarc::driver::sys::CUdeviceptr) + ((n - 1) * h * 2) as u64)
            }.expect("out row dtoh");
            let src_bits: Vec<u32> = tmp.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect();
            let mut g = XCHAIN.get_or_init(|| parking_lot::Mutex::new(Vec::new())).lock();
            if let Some(e) = g.last_mut() { e.layer_inputs.push(src_bits.iter().map(|&b| f32::from_bits(b << 16)).collect()); }
        }
        self.copy_col_w(d(&last), &out, n - 1, h);
        let block = 1024u32;
        let token_id_dev = self.dev.alloc_zeros::<i32>(1).unwrap();
        if self.cfg.lm_head_fp32 {
            // hy_v3: the first generated token comes from UNROUNDED fp32 logits (f32 twin kernels).
            let logits = self.logits_batch_f32(pool, &last, 1);
            blaunch!(self, "argmax_f32_b", (1,1,1), (block,1,1), (block*8),
                (*token_id_dev.device_ptr() as u64, d(&logits), v as i32, 1));
            pool.release(logits, v);
        } else {
            let logits = self.logits_batch(pool, &last, 1);
            // R9: capture the PREFILL logits (the last-position argmax input) so the cross-rank diff
            // can prove/disprove "prefill is bit-identical end-to-end" — isolating the decode-side
            // divergence to the recurrent GDN state vs the sampled first token.
            if xchain_active() {
                // Flake hunt: fingerprint the GEMV INPUT (the `last` row) as raw u16 bits —
                // if this differs, the divergence is upstream of the head; if identical while
                // logits differ, the head GEMV / logits buffer is the culprit.
                let last_bits: Vec<u32> = {
                    let raw = self.dev.dtoh_sync_copy(&last).unwrap();
                    raw.iter().map(|b| b.to_bits() as u32).collect()
                };
                let pl = match self.dev.dtoh_sync_copy(&logits) {
                    Ok(mut lh) => { lh.truncate(v); lh.iter().map(|b| half::bf16::to_f32(*b)).collect() }
                    Err(_) => Vec::new(),
                };
                let post_last: Vec<u32> = {
                    let raw = self.dev.dtoh_sync_copy(&last).unwrap();
                    raw.iter().map(|b| b.to_bits() as u32).collect()
                };
                if !pl.is_empty() {
                    let mut g = XCHAIN.get_or_init(|| parking_lot::Mutex::new(Vec::new())).lock();
                    if let Some(e) = g.last_mut() { e.layer_inputs.push(post_last.iter().map(|&b| f32::from_bits(b << 16)).collect()); }
                    // prefill_batch has no per-forward sink entry — attach to the most recent entry
                    // (or create one) under a dedicated field.
                    if g.is_empty() { g.push(XChainCapture::default()); }
                    if let Some(last) = g.last_mut() {
                        last.prefill_logits = pl;
                        last.final_hidden = last_bits.iter().map(|&b| f32::from_bits(b)).collect();
                        last.logits = vec![last_bits.iter().map(|&b| b as f64).sum::<f64>() as f32];
                    }
                }
            }
            blaunch!(self, "argmax_b", (1,1,1), (block,1,1), (block*8),
                (*token_id_dev.device_ptr() as u64, d(&logits), v as i32, 1));
            pool.release_bf16(logits, v);
        }
        pool.release_bf16(last, h);
        pool.release_bf16(out, h*n);
        self.sync_stream();
        let tid = self.dev.dtoh_sync_copy(&token_id_dev).unwrap();
        if trace_pf {
            let now = std::time::Instant::now();
            pf_tail += now.duration_since(pf_phase).as_secs_f64();
            let total = now.duration_since(pf_t0).as_secs_f64() * 1000.0;
            eprintln!("[pf] prefill n={n} pos_start={pos_start} prologue={:.2}ms mixer={:.2}ms ffn={:.2}ms tail={:.2}ms total={:.2}ms",
                      pf_prologue * 1000.0, pf_mixer * 1000.0, pf_ffn * 1000.0, pf_tail * 1000.0, total);
            for (li, (m, f)) in pf_layer_mixer.iter().zip(&pf_layer_ffn).enumerate() {
                if *m > 1e-6 || *f > 1e-6 {
                    eprintln!("[pf]   layer {li}: mixer={:.2}ms ffn={:.2}ms", m * 1000.0, f * 1000.0);
                }
            }
        }
        // Return first token AND the pre-final-norm [h, n] backbone hidden (MTP consumes the
        // PRE-norm hidden; caller extracts h at the last position to seed drafting).
        (tid[0] as u32, residual, None)
    }

    /// Phase P4: True iff this model's KV cache mode supports packed multi-prompt short-prompt
    /// prefill (`k8v4`, `k8v8`, or plain `bf16` KV; covers 100% of default Qwen4 & Qwen3.5 configs).
    pub fn supports_packed_short_prefill(&self) -> bool {
        !self.kv_tq && !self.kv_sealkv && (!self.kv_quant || self.kv_k8v4 || self.kv_k8v8 || self.kv_nvfp4)
    }

    /// Maximum total packed tokens supported in one `prefill_batch_packed_short` forward
    /// (bounded by `2048` and any PLE staging cap).
    pub fn packed_short_max_tokens(&self) -> usize {
        let ple_cap = self.layers.iter()
            .filter_map(|l| l.ple.as_ref().map(|p| p.stage_rows))
            .min()
            .unwrap_or(2048);
        2048usize.min(ple_cap)
    }

    /// Phase P4: Packed Multi-Prompt Short-Prompt Prefill Admission (`k ∈ 2..=8` cold prompts,
    /// each `1 <= plen <= 511`, total `N = sum(plen) <= 2048`, `pos_start == 0`).
    ///
    /// Executes ALL `k` prompts in ONE 40-layer weight sweep (PLE, HC, GDN `in_proj`/`out_proj`,
    /// FullAttn `qkv`/`o_proj`, MoE FFN, QSA raw keys, `df2_prime` tap capture, and `lm_head`),
    /// reading the 35B MoE weights ONCE instead of `k` times (`4–6×` faster `C=8` burst TTFT,
    /// works identically across `TP=1..8` via SPMD collectives, 100% lossless!).
    pub fn prefill_batch_packed_short(
        &self,
        pool: &mut Pool,
        prompts: &[&[u32]],
        slots: &[usize],
        state: &mut BatchGpuState,
        kv_stride: usize,
    ) -> (Vec<u32>, B) {
        crate::thermal::pace();
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
        let k_batch = prompts.len();
        assert!(k_batch >= 2 && slots.len() == k_batch,
            "prefill_batch_packed_short requires k >= 2 matching slots");
        assert!(self.supports_packed_short_prefill(), "unsupported KV mode for packed short prefill");

        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nh = self.eff_num_heads();
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let rdim = cfg.rotary_dim;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let value_dim = self.eff_value_dim();
        let v = cfg.vocab_size;
        let q4 = cfg.is_q4();
        let hcn = cfg.hc_count.max(1);

        let n: usize = prompts.iter().map(|p| p.len()).sum();
        assert!(n >= 2 && n <= self.packed_short_max_tokens(),
            "packed short prefill total tokens {n} out of bounds");

        // Build per-token packed topology metadata once on host (<5 us for N <= 2048).
        let mut flat_toks: Vec<u32> = Vec::with_capacity(n);
        let mut pos_i32: Vec<i32> = Vec::with_capacity(n);
        let mut slot_ids_i32: Vec<i32> = Vec::with_capacity(n);
        let mut parent_packed: Vec<i32> = Vec::with_capacity(n);
        let mut winsrc_i32: Vec<i32> = Vec::with_capacity(n * ck);
        let mut segs: Vec<(usize, usize, usize)> = Vec::with_capacity(k_batch);
        let mut ple_commits: Vec<(usize, usize)> = Vec::with_capacity(k_batch);
        for (s_idx, (&pr, &phys)) in prompts.iter().zip(slots.iter()).enumerate() {
            let plen = pr.len();
            assert!(plen >= 1 && plen <= 511 && plen < kv_stride,
                "packed short prefill seg {s_idx} len {plen} invalid (kv_stride={kv_stride})");
            let seg_start = flat_toks.len();
            segs.push((seg_start, plen, phys));
            ple_commits.push((seg_start + plen - 1, phys));
            for (loc, &tok) in pr.iter().enumerate() {
                let t = seg_start + loc;
                flat_toks.push(tok);
                pos_i32.push(loc as i32);
                slot_ids_i32.push(phys as i32);
                let raw_par: i32 = if loc == 0 { -1 } else { (t - 1) as i32 };
                parent_packed.push((((phys as u32 & 0xFFFF) << 16) | (raw_par as u32 & 0xFFFF)) as i32);
                for j in 0..ck {
                    let v_loc = (loc as i32) + (j as i32) - (ck as i32 - 1);
                    winsrc_i32.push(if v_loc < 0 { v_loc } else { (seg_start as i32) + v_loc });
                }
            }
        }
        let flat_toks_i32: Vec<i32> = flat_toks.iter().map(|&t| t as i32).collect();

        let pos_dev = self.dev.htod_sync_copy(&pos_i32).expect("packed htod pos");
        let slot_ids_dev = self.dev.htod_sync_copy(&slot_ids_i32).expect("packed htod slot_ids");
        let parent_dev = self.dev.htod_sync_copy(&parent_packed).expect("packed htod parent");
        let winsrc_dev = self.dev.htod_sync_copy(&winsrc_i32).expect("packed htod winsrc");
        let q4_toks: Option<cudarc::driver::CudaSlice<i32>> = if q4 {
            Some(self.dev.htod_sync_copy(&flat_toks_i32).expect("packed htod q4_toks"))
        } else { None };
        let pos_ptr = *pos_dev.device_ptr() as u64;
        let slot_ids_ptr = *slot_ids_dev.device_ptr() as u64;
        let parent_ptr = *parent_dev.device_ptr() as u64;
        let winsrc_ptr = *winsrc_dev.device_ptr() as u64;

        let cos = pool.get(n * rdim);
        let sin = pool.get(n * rdim);
        self.dev.synchronize().unwrap();
        blaunch!(self, "gather_rope_b", grid(n * rdim), (256, 1, 1), 0,
            (d(&cos), d(&sin), d(&self.cos_table), d(&self.sin_table),
             pos_ptr, rdim as i32, n as i32));

        let inj: Option<S> = if q4 { Some(pool.get(hcn * n)) } else { None };
        let residual = self.embed_batch_resid(&flat_toks);
        let normed = pool.get_bf16_fp("packed_short:normed", h * self.pf8_pad(n), h * self.pf8_pad(n));
        let mut hc_pend: Option<B> = None;

        for (li, layer) in self.layers.iter().enumerate() {
            if q4 {
                if let Some(ple) = &layer.ple {
                    if let Some(p) = hc_pend.take() {
                        self.hc_post(d(&residual), &p, inj.as_ref().unwrap(), n);
                        pool.release_bf16(p, h * n);
                    }
                    self.ple_forward_snaps_ex(
                        pool, d(&residual), ple, state,
                        *q4_toks.as_ref().unwrap().device_ptr() as u64,
                        slot_ids_ptr, slots[0], parent_ptr, true, n, None, false, None,
                        &[], &ple_commits,
                    );
                }
                self.hc_pre_p(pool, &normed, inj.as_ref(), d(&residual), &layer.hc.as_ref().unwrap().0, n, hc_pend.as_ref());
                if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
                if let Some(ps) = &self.df2_prime {
                    if crate::dflash2::is_causal() {
                        if let Some(k) = crate::dflash2::tap_layers().iter().position(|&l| l + 1 == li) {
                            crate::dflash2::capture::capture_cols_into(&self.dev, &self.stream,
                                *ps.taps.device_ptr() as u64, crate::dflash2::tap_concat_dim(),
                                d(&normed), h, 1, n, k);
                        }
                    }
                }
            } else {
                blaunch!(self, "rmsnorm_b", (n as u32, 1, 1), (1024, 1, 1), 4096u32,
                    (d(&normed), d(&residual), d(&layer.input_ln), h as i32, n as i32, fbits(cfg.rms_eps)));
            }

            let mixer = match layer.layer_type {
                LayerType::LinearAttention => {
                    let la = layer.la.as_ref().unwrap();
                    let gdn_mode = self.gdn_layer_mode(li);
                    let conv_base = *state.conv_state[li].as_ref().unwrap().device_ptr();
                    let s_base = *state.s_state[li].as_ref().unwrap().device_ptr();
                    let np = self.pf8_pad(n);
                    enum GdnHold {
                        FusedZeroCopy { fused: B, mtot: usize },
                        Materialized { qkv: B, z: B, b: B, a: B, ba_cap: usize },
                    }
                    let (mut hold, qkv_pre_ptr, qkv_pre_stride, z_ptr, z_off, z_stride, b_ptr, a_ptr, ba_stride_pf) = match &la.in_proj {
                        GdnIn::Fused(w) => {
                            let mtot = self.eff_gdn_fused_m();
                            let mut fused = pool.get_bf16_fp("packed_short:fused_qkv", mtot * np, mtot * np);
                            self.gemm_act(w, &normed, &mut fused, h, mtot, n);
                            let nh_src = self.cfg.lin_num_v_heads;
                            let h0 = self.gdn_head0();
                            if mtot <= 0x7FFF && conv_dim <= 0x7FFF {
                                let fp = d(&fused);
                                let bp = fp + ((conv_dim + value_dim + h0) * 2) as u64;
                                let ap = fp + ((conv_dim + value_dim + nh_src + h0) * 2) as u64;
                                (GdnHold::FusedZeroCopy { fused, mtot }, fp, mtot, fp, conv_dim, mtot, bp, ap, mtot)
                            } else {
                                let qkv = pool.get_bf16(conv_dim * np);
                                let z = pool.get_bf16(value_dim * np);
                                let b = pool.get_bf16(lin_nh * np);
                                let a = pool.get_bf16(lin_nh * np);
                                blaunch!(self, "split_gdn_b", grid(mtot * n), (256, 1, 1), 0,
                                    (d(&qkv), d(&z), d(&b), d(&a), d(&fused),
                                     conv_dim as i32, value_dim as i32, lin_nh as i32, n as i32,
                                     nh_src as i32, h0 as i32));
                                pool.release_bf16(fused, mtot * np);
                                let (qp, zp, bp, ap) = (d(&qkv), d(&z), d(&b), d(&a));
                                (GdnHold::Materialized { qkv, z, b, a, ba_cap: lin_nh * np }, qp, conv_dim, zp, 0, value_dim, bp, ap, lin_nh)
                            }
                        }
                        GdnIn::Split { qkv: pq, z: pz, b: pb, a: pa } => {
                            let nh_src = self.cfg.lin_num_v_heads;
                            let mut qkv = pool.get_bf16(conv_dim * np);
                            let mut z = pool.get_bf16(value_dim * np);
                            self.gemm_act(pq, &normed, &mut qkv, h, conv_dim, n);
                            self.gemm_act(pz, &normed, &mut z, h, value_dim, n);
                            let mut bb = pool.get_bf16_fp("packed_short:mixer_bb", nh_src * np, nh_src * np);
                            let mut ab = pool.get_bf16_fp("packed_short:mixer_ab", nh_src * np, nh_src * np);
                            self.gemm_act(pb, &normed, &mut bb, h, nh_src, n);
                            self.gemm_act(pa, &normed, &mut ab, h, nh_src, n);
                            let boff = (self.gdn_head0() * 2) as u64;
                            let (qp, zp, bp, ap) = (d(&qkv), d(&z), d(&bb) + boff, d(&ab) + boff);
                            (GdnHold::Materialized { qkv, z, b: bb, a: ab, ba_cap: nh_src * np }, qp, conv_dim, zp, 0, value_dim, bp, ap, nh_src)
                        }
                    };
                    let qkv = pool.get_bf16(conv_dim * n);
                    blaunch!(self, "conv1d_prefill", grid(conv_dim * n), (256, 1, 1), 0,
                        (d(&qkv), qkv_pre_ptr, conv_base, d(&la.conv1d),
                         conv_dim as i32, ck as i32, n as i32, 0u64, winsrc_ptr, slot_ids_ptr, qkv_pre_stride as i32));
                    for &(seg_start, seg_len, _) in &segs {
                        blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256, 1, 1), 0,
                            (conv_base, qkv_pre_ptr, conv_dim as i32, ck as i32,
                             (seg_start + seg_len - 1) as i32, seg_len as i32, slot_ids_ptr, qkv_pre_stride as i32, 0u64));
                    }
                    if let GdnHold::Materialized { qkv: old_qkv, .. } = &mut hold {
                        let dummy = pool.get_bf16(1);
                        let orig = std::mem::replace(old_qkv, dummy);
                        pool.release_bf16(orig, conv_dim * np);
                    }
                    let core = pool.get_bf16(lin_nh * vd * n);
                    let stride_pack = ((conv_dim as u32) << 15) | (ba_stride_pf as u32);
                    let (gdn_k, gdn_c) = match gdn_mode {
                        GdnStateMode::Fp32 => gdn_prefill_c(lin_nh, vd),
                        GdnStateMode::Ruiz => ("delta_step_prefill_ruiz", 32usize),
                        GdnStateMode::Q8Ef => ("delta_step_prefill_q8ef", 32usize),
                    };
                    let (nchunk_c, smem_c) = gdn_launch_c(kd, vd, gdn_c);
                    blaunch!(self, gdn_k, ((lin_nh * nchunk_c) as u32, 1, 1), (kd as u32, 1, 1), smem_c,
                        (d(&core), d(&qkv), s_base, b_ptr, a_ptr, stride_pack as i32,
                         (kd as i32) | ((vd as i32) << 16), d(&la.a_log), d(&la.dt_bias),
                         (n as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24),
                         0u64, parent_ptr));
                    let gnormed = pool.get_bf16(value_dim * n);
                    let z_off_z_stride = ((z_stride as u32) << 15) | (z_off as u32);
                    blaunch!(self, self.gdn_gate_kernel(), ((n * lin_nh) as u32, 1, 1), (vd as u32, 1, 1), (vd * 4) as u32,
                        (d(&gnormed), d(&core), z_ptr, d(&la.norm), vd as i32, lin_nh as i32, n as i32,
                         fbits(cfg.rms_eps), z_off_z_stride as i32));
                    let mut out = pool.get_bf16_fp("packed_short:gdn_o", h * self.pf8_pad(n), h * self.pf8_pad(n));
                    if self.gdn_shard_factor() > 1 {
                        let _ = self.tp_reduce_site(pool, &la.out_proj, &gnormed, &mut out, value_dim, h, n, false);
                    } else {
                        self.gemm_act(&la.out_proj, &gnormed, &mut out, value_dim, h, n);
                    }
                    pool.release_bf16(qkv, conv_dim * n);
                    match hold {
                        GdnHold::FusedZeroCopy { fused, mtot } => pool.release_bf16(fused, mtot * np),
                        GdnHold::Materialized { qkv: dummy, z, b, a, ba_cap } => {
                            pool.release_bf16(dummy, 1);
                            pool.release_bf16(z, value_dim * np);
                            pool.release_bf16(b, ba_cap);
                            pool.release_bf16(a, ba_cap);
                        }
                    }
                    pool.release_bf16(core, lin_nh * vd * n);
                    pool.release_bf16(gnormed, value_dim * n);
                    out
                }
                LayerType::FullAttention => {
                    let fa = layer.fa.as_ref().unwrap();
                    let kc_base = *state.k_cache[li].as_ref().unwrap().device_ptr();
                    let vc_base = *state.v_cache[li].as_ref().unwrap().device_ptr();
                    let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
                    let np = self.pf8_pad(n);
                    let mut qg = pool.get_bf16(nh * hd * qmul * np);
                    let mut k = pool.get_bf16(nkv * hd * np);
                    let mut v_buf = pool.get_bf16(nkv * hd * np);
                    match &fa.qkv {
                        AttnIn::Fused(w) => {
                            let mtot = if self.attn_shard_factor() > 1 { nh * hd * qmul + 2 * nkv * hd } else { AttnIn::fused_m(cfg) };
                            let mut fused = pool.get_bf16_fp("packed_short:fused_qkv_fa", mtot * np, mtot * np);
                            self.gemm_act(w, &normed, &mut fused, h, mtot, n);
                            blaunch!(self, "split_qkv_b", grid(mtot * n), (256, 1, 1), 0,
                                (d(&qg), d(&k), d(&v_buf), d(&fused),
                                 (nh * hd * qmul) as i32, (nkv * hd) as i32, n as i32));
                            pool.release_bf16(fused, mtot * n);
                        }
                        AttnIn::Split { q: qp, k: kp, v: vp } => {
                            self.gemm_act(qp, &normed, &mut qg, h, nh * hd * qmul, n);
                            self.gemm_act(kp, &normed, &mut k, h, nkv * hd, n);
                            self.gemm_act(vp, &normed, &mut v_buf, h, nkv * hd, n);
                        }
                    }
                    let (q, gate) = if qmul == 2 {
                        let q = pool.get_bf16(nh * hd * n);
                        let g = pool.get_bf16(nh * hd * n);
                        blaunch!(self, "split_qgate_b", grid(nh * hd * n), (256, 1, 1), 0,
                            (d(&q), d(&g), d(&qg), nh as i32, hd as i32, n as i32, (nh * hd * 2) as i32));
                        pool.release_bf16(qg, nh * hd * 2 * n);
                        (q, Some(g))
                    } else { (qg, None) };
                    blaunch!(self, "rmsnorm_rope_b", ((n * nh) as u32, 1, 1), (hd as u32, 1, 1), (hd * 4) as u32,
                        (d(&q), d(&fa.q_norm), d(&cos), d(&sin), nh as i32, hd as i32, rdim as i32, n as i32, fbits(cfg.rms_eps), 0i32, (nh * hd) as i32));
                    blaunch!(self, "rmsnorm_rope_b", ((n * nkv) as u32, 1, 1), (hd as u32, 1, 1), (hd * 4) as u32,
                        (d(&k), d(&fa.k_norm), d(&cos), d(&sin), nkv as i32, hd as i32, rdim as i32, n as i32, fbits(cfg.rms_eps), 0i32, (nkv * hd) as i32));

                    // Single multi-slot KV write across all k packed prompts.
                    if self.kv_k8v8 {
                        blaunch!(self, "write_kv_b_k8v8", grid(n * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_base, vc_base, d(&k), d(&v_buf), pos_ptr, kv_stride as i32, nkv as i32, hd as i32, n as i32, slot_ids_ptr));
                    } else if self.kv_nvfp4 {
                        blaunch!(self, "write_kv_b_nvfp4", grid(n * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_base, vc_base, d(&k), d(&v_buf), pos_ptr, kv_stride as i32, nkv as i32, hd as i32, n as i32, slot_ids_ptr));
                    } else if self.kv_k8v4 {
                        blaunch!(self, "write_kv_b_k8v4", grid(n * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_base, vc_base, d(&k), d(&v_buf), pos_ptr, kv_stride as i32, nkv as i32, hd as i32, n as i32, slot_ids_ptr));
                    } else {
                        blaunch!(self, "write_kv_b", grid(n * nkv * hd), (256, 1, 1), 0,
                            (kc_base, vc_base, d(&k), d(&v_buf), pos_ptr, kv_stride as i32, nkv as i32, hd as i32, n as i32, slot_ids_ptr));
                    }
                    // Single batched QSA raw key write across all k prompts (plen <= 511 <= qsa_limit,
                    // so raw keys are cached for later decode/follow-up turns without selection).
                    if let Some(qs) = self.qsa_in(state, fa, li, kv_stride, 0, 0, 0) {
                        let (hdx, heads) = (cfg.indexer_head_dim, cfg.indexer_n_heads);
                        let (qk, qk_dim) = self.qsa_qk(pool, qs.idx, &normed, &cos, &sin, n);
                        blaunch!(self, if qs.fp8_keys { "qsa_key_write_fp8_b" } else { "qsa_key_write_b" }, grid(n * hdx), (256, 1, 1), 0,
                            (qs.keys_ptr, d(&qk), pos_ptr, slot_ids_ptr, kv_stride as i32, 0i32,
                             qk_dim as i32, (heads * hdx) as i32, hdx as i32, n as i32));
                        pool.release_bf16(qk, qk_dim * n);
                    }

                    // Per-segment causal attention (exact same quantized-KV roundtrip as single-prompt prefill).
                    let attn = pool.get_bf16(nh * hd * n);
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let qt = (hd / 32).max(1);
                    let k_slot_bytes = (nkv * kv_stride * self.kv_k_elems_per_pos() * 2) as u64;
                    let v_slot_bytes = (nkv * kv_stride * self.kv_v_elems_per_pos() * 2) as u64;
                    for &(seg_start, seg_len, phys_s) in &segs {
                        let q_seg = d(&q) + (seg_start * nh * hd * 2) as u64;
                        let a_seg = d(&attn) + (seg_start * nh * hd * 2) as u64;
                        let kc_s = kc_base + phys_s as u64 * k_slot_bytes;
                        let vc_s = vc_base + phys_s as u64 * v_slot_bytes;
                        let ntile = seg_len.div_ceil(qt);
                        if self.kv_k8v4 || self.kv_k8v8 || self.kv_nvfp4 {
                            let kdq = pool.get_bf16(nkv * seg_len * hd);
                            let vdq = pool.get_bf16(nkv * seg_len * hd);
                            let k_dq_k = if self.kv_nvfp4 { "dequant_kv_nvfp4" } else { "dequant_kv_k8v4" };
                            blaunch!(self, k_dq_k, grid(seg_len * nkv * (hd / 16)), (256, 1, 1), 0,
                                (d(&kdq), kc_s, nkv as i32, kv_stride as i32, hd as i32, seg_len as i32, 0i32, seg_len as i32));
                            let v_dq_k = if self.kv_nvfp4 { "dequant_kv_nvfp4" } else if self.kv_k8v8 { "dequant_kv_k8v4" } else { "dequant_kv_q4" };
                            blaunch!(self, v_dq_k, grid(seg_len * nkv * (hd / 16)), (256, 1, 1), 0,
                                (d(&vdq), vc_s, nkv as i32, kv_stride as i32, hd as i32, seg_len as i32, 0i32, seg_len as i32));
                            blaunch!(self, "gqa_attn_prefill", ((ntile * nh) as u32, 1, 1), (hd as u32, 1, 1), 0,
                                (a_seg, q_seg, d(&kdq), d(&vdq), seg_len as i32, nh as i32, nkv as i32, hd as i32,
                                 fbits(scale), seg_len as i32, 0i32));
                            pool.release_bf16(kdq, nkv * seg_len * hd);
                            pool.release_bf16(vdq, nkv * seg_len * hd);
                        } else {
                            blaunch!(self, "gqa_attn_prefill", ((ntile * nh) as u32, 1, 1), (hd as u32, 1, 1), 0,
                                (a_seg, q_seg, kc_s, vc_s, kv_stride as i32, nh as i32, nkv as i32, hd as i32,
                                 fbits(scale), seg_len as i32, 0i32));
                        }
                    }

                    if let Some(g) = &gate {
                        blaunch!(self, "sigmoid_gate_b", grid(nh * hd * n), (256, 1, 1), 0,
                            (d(&attn), d(g), (nh * hd * n) as i32));
                    }
                    let mut out = pool.get_bf16_fp("packed_short:o_proj_fa", h * np, h * np);
                    if self.attn_shard_factor() > 1 {
                        let _ = self.tp_reduce_site(pool, &fa.o_proj, &attn, &mut out, nh * hd, h, n, false);
                    } else {
                        self.gemm_act(&fa.o_proj, &attn, &mut out, nh * hd, h, n);
                    }
                    pool.release_bf16(k, nkv * hd * n);
                    pool.release_bf16(v_buf, nkv * hd * n);
                    pool.release_bf16(q, nh * hd * n);
                    pool.release_bf16(attn, nh * hd * n);
                    if let Some(g) = gate { pool.release_bf16(g, nh * hd * n); }
                    out
                }
            };

            if q4 {
                self.hc_pre_p(pool, &normed, inj.as_ref(), d(&residual), &layer.hc.as_ref().unwrap().1, n, Some(&mixer));
            } else {
                blaunch!(self, "fused_res_rmsnorm_b", (n as u32, 1, 1), (1024, 1, 1), 4096u32,
                    (d(&normed), d(&residual), d(&mixer), d(&layer.post_ln), h as i32, n as i32, fbits(cfg.rms_eps)));
            }
            let ReduceOut::Full(mlp_out) = self.ffn_batch(pool, &normed, &layer.mlp, n, self.ffn_shard_factor() > 1, false) else {
                unreachable!("packed short prefill never fuses the FFN epilogue")
            };
            if q4 {
                let needs_res_now = self.df2_prime.is_some()
                    && !crate::dflash2::is_causal()
                    && crate::dflash2::tap_layers().contains(&li);
                if needs_res_now {
                    self.hc_post(d(&residual), &mlp_out, inj.as_ref().unwrap(), n);
                    pool.release_bf16(mlp_out, h * n);
                } else {
                    hc_pend = Some(mlp_out);
                }
            } else {
                let tot = h * n;
                blaunch!(self, "add_residual_b", grid(tot), (256, 1, 1), 0,
                    (d(&residual), d(&residual), d(&mlp_out), tot as i32));
                pool.release_bf16(mlp_out, h * n);
            }
            if let Some(ps) = &self.df2_prime {
                if !(q4 && crate::dflash2::is_causal()) {
                    if let Some(k) = crate::dflash2::tap_layers().iter().position(|&l| l == li) {
                        crate::dflash2::capture::capture_cols_into(&self.dev, &self.stream,
                            *ps.taps.device_ptr() as u64, crate::dflash2::tap_concat_dim(),
                            *residual.device_ptr() as u64, h, hcn, n, k);
                    }
                }
            }
            pool.release_bf16(mixer, h * n);
        }

        pool.release(cos, n * rdim);
        pool.release(sin, n * rdim);
        let out = pool.get_bf16(h * n);
        if q4 {
            self.hc_pre_p(pool, &out, inj.as_ref(), d(&residual), self.hc_mixer.as_ref().unwrap(), n, hc_pend.as_ref());
            if let Some(p) = hc_pend.take() { pool.release_bf16(p, h * n); }
        } else {
            blaunch!(self, "rmsnorm_b", (n as u32, 1, 1), (1024, 1, 1), 4096u32,
                (d(&out), d(&residual), d(&self.final_norm), h as i32, n as i32, fbits(cfg.rms_eps)));
        }
        if let Some(i) = inj { pool.release(i, hcn * n); }
        pool.release_bf16(normed, h * n);

        // Gather the k final columns [seg_start + seg_len - 1] -> ONE k-row LM head + argmax!
        let last_k = pool.get_bf16(h * k_batch);
        let last_k_base = *last_k.device_ptr() as u64;
        for (s_idx, &(seg_start, seg_len, _)) in segs.iter().enumerate() {
            self.copy_col_w(last_k_base + (s_idx * h * 2) as u64, &out, seg_start + seg_len - 1, h);
        }
        pool.release_bf16(out, h * n);

        let token_ids_dev = self.dev.alloc_zeros::<i32>(k_batch).unwrap();
        let block = 1024u32;
        if self.can_dist_vocab_tail(k_batch, self.cfg.lm_head_fp32, false) {
            let (local, v_off, v_local) = self.logits_batch_local_bf16(pool, &last_k, k_batch);
            self.dist_argmax_bf16(*token_ids_dev.device_ptr() as u64, d(&local), v_off, v_local, k_batch);
            pool.release_bf16(local, v_local * k_batch);
        } else if self.cfg.lm_head_fp32 {
            let logits = self.logits_batch_f32(pool, &last_k, k_batch);
            blaunch!(self, "argmax_f32_b", (k_batch as u32, 1, 1), (block, 1, 1), block * 8,
                (*token_ids_dev.device_ptr() as u64, d(&logits), v as i32, k_batch as i32));
            pool.release(logits, v * k_batch);
        } else {
            let logits = self.logits_batch(pool, &last_k, k_batch);
            blaunch!(self, "argmax_b", (k_batch as u32, 1, 1), (block, 1, 1), block * 8,
                (*token_ids_dev.device_ptr() as u64, d(&logits), v as i32, k_batch as i32));
            pool.release_bf16(logits, v * k_batch);
        }
        pool.release_bf16(last_k, h * k_batch);
        self.sync_stream();
        let tids = self.dev.dtoh_sync_copy(&token_ids_dev).unwrap();
        let first_toks: Vec<u32> = tids.iter().take(k_batch).map(|&x| x as u32).collect();
        (first_toks, residual)
    }
}
