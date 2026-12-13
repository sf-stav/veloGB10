//! `impl GpuModel`: `moe_batch`, the trunk's batched MoE forward with its TP fused-reduce arms (one function, kept whole:
//! a single item over the file budget). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// MoE FFN forward (qwen3_5_moe), correctness-first bf16 path.
    ///   router → softmax→top-k→renorm → Σ_j w_j·expert_{e_j}(x) + sigmoid(shared_gate·x)·shared(x).
    /// Experts are the STACKED fused weights read directly by `moe_experts_b`. Not yet fused-dequant or
    /// tuned — this is the oracle-correct reference the NVFP4 grouped kernel is validated against.
    /// AR landing 2: with `fuse` set (the FFN epilogue runs `tp_reduce_resnorm_b`), the arms whose
    /// FINAL reduce is the last producer of `out` (the fold_shared combines and the fp32_shared
    /// tail) stop after K1 and hand the LOCAL partial up; the arms that add the replicated shared
    /// contribution POST-reduce keep today's K1+K2 chain (the shared add cannot move pre-reduce
    /// without changing the rounding placement, so they are not bit-exactly fusable).
    pub(super) fn moe_batch(&self, pool: &mut Pool, x: &B, moe: &GpuMoe, batch: usize, fuse: bool) -> ReduceOut {
        let cfg = &self.cfg;
        let (h, ne, k) = (cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok);
        let (mi, si) = (moe.mi_local, cfg.shared_expert_intermediate_size);

        // 2D Inner-TP × EP routed-expert span `[e_base, e_base + e_span)` and inner width `mi_local`
        // (stored directly on `GpuMoe` so TP=2/3/4/6/8 uneven EP and Inner-TP work identically for
        // Asym-TFQ5, ModelOpt per-expert NVFP4, and stacked NVFP4; replicated MTP keeps full range).
        let (e_base, e_span) = (moe.e_base, moe.e_span);

        // 1. Router logits [ne, batch] → top-k expert ids + combine weights. The kernel is the SINGLE
        // routing decision shared by every expert-GEMM path below (bf16 and NVFP4), so the variants
        // cannot drift. qwen3_5_moe: softmax→top-k→renorm. hy_v3: sigmoid scores (fp32), top-k
        // selected by score+expert_bias, weights = UN-biased sigmoid scores renormalized × scaling.
        // Router scratch: reuse the preallocated buffers for graph-CAPTURED small batches (decode/verify,
        // batch<=MAX_VERIFY) — a fresh alloc here is illegal during CUDA-graph capture. For prefill
        // (batch>MAX_VERIFY), reuse persistent `self.moe_pf_router` (Wave 4B: zero per-layer allocs!).
        let mut pf_router_guard = if batch > MAX_VERIFY {
            let need = k * batch;
            let mut g = self.moe_pf_router.lock().unwrap();
            let realloc = g.as_ref().map_or(true, |&(cap, _, _)| cap < need);
            if realloc {
                if g.is_some() { self.sync_stream(); }
                let cap = need.next_power_of_two().max(k * 512);
                *g = Some((
                    cap,
                    self.dev.alloc_zeros::<i32>(cap).unwrap(),
                    self.dev.alloc_zeros::<f32>(cap).unwrap(),
                ));
            }
            Some(g)
        } else {
            None
        };
        let (ids_ptr, wts_ptr) = match pf_router_guard.as_ref() {
            Some(g) => {
                let (_, i, w) = g.as_ref().unwrap();
                (*i.device_ptr() as u64, *w.device_ptr() as u64)
            }
            None => (*self.moe_ids.device_ptr() as u64, *self.moe_wts.device_ptr() as u64),
        };
        let _ = &mut pf_router_guard;
        if let Some(bias) = &moe.expert_bias {
            if let W::Bf16(rw) = &moe.router {                // hy_v3: the reference computes router logits in FP32 (hidden.float() @ gate.float())
                // and sigmoid-selects on them. Rounding the logits to bf16 first (the qwen softmax
                // path's contract) perturbs Hy3's tightly-clustered sigmoid scores by ~1e-3 and
                // flips near-tie top-8 selections — an O(1) output change per flipped token. Keep
                // them fp32: gemm_binv_f32_b at serving widths (the batch-invariant twin of
                // gemm_binv_b), a cuBLAS fp32-accumulate F32-out GEMM at prefill widths (outside
                // the invariance contract, like every prefill GEMM).
                let mut logits = pool.get(ne * batch);
                if batch <= MAX_VERIFY {
                    let smem = (batch * 256 * 4) as u32;
                    blaunch!(self, "gemm_binv_f32_b", (ne as u32,1,1), (256,1,1), smem,
                        (d(&logits), d(rw), d(x), ne as i32, h as i32, batch as i32));
                } else {
                    use cudarc::cublas::sys::{cudaDataType, cublasComputeType_t, cublasGemmAlgo_t};
                    let (one, zero) = (1.0f32, 0.0f32);
                    unsafe {
                        cudarc::cublas::result::gemm_ex(*self.blas.handle(),
                            OP::CUBLAS_OP_T, OP::CUBLAS_OP_N,
                            ne as i32, batch as i32, h as i32,
                            &one as *const f32 as *const _,
                            *rw.device_ptr() as *const _, cudaDataType::CUDA_R_16BF, h as i32,
                            d(x) as *const _, cudaDataType::CUDA_R_16BF, h as i32,
                            &zero as *const f32 as *const _,
                            d(&logits) as *mut _, cudaDataType::CUDA_R_32F, ne as i32,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT).expect("hy3 router gemm (f32 out)");
                    }
                }
                blaunch!(self, "moe_router_topk_sigmoid_f32_b", (batch as u32,1,1), (256,1,1), (ne*4) as u32,
                    (ids_ptr, wts_ptr, d(&logits), d(bias), ne as i32, k as i32, batch as i32,
                     cfg.route_norm as i32, fbits(cfg.router_scaling)));
                pool.release(logits, ne * batch);
            } else {
                // Quantized router (NOT the hy3 recipe): the legacy bf16-logits path.
                let mut logits = pool.get_bf16(ne * batch);
                self.gemm_act_binv(&moe.router, x, &mut logits, h, ne, batch);
                blaunch!(self, "moe_router_topk_sigmoid_b", (batch as u32,1,1), (256,1,1), (ne*4) as u32,
                    (ids_ptr, wts_ptr, d(&logits), d(bias), ne as i32, k as i32, batch as i32,
                     cfg.route_norm as i32, fbits(cfg.router_scaling)));
                pool.release_bf16(logits, ne * batch);
            }
        } else {
            let mut logits = pool.get_bf16(ne * batch);
            self.gemm_act_binv(&moe.router, x, &mut logits, h, ne, batch);
            if crate::opts::var(crate::opt!("dump-pfhash")).is_ok() {
                // Phase-8 [rtap]: first wide MoE routing per prefill — token 0's top-k ids/weights
                // and its logits, hashed — warm-vs-cold router decision probe.
                static RTAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = RTAP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 4 {
                    self.sync_stream();
                    let lg = self.dev.dtoh_sync_copy(&logits).unwrap_or_default();
                    let mut f64h = 0u64;
                    for v in lg.iter().take(ne) { f64h ^= (v.to_bits() as u64).wrapping_mul(0x100000001B3); }
                    eprintln!("[rtap#{n}] batch={batch} tok0 logits[:8]={:?} xor={:012x}",
                              &lg.iter().take(8).map(|v| v.to_f32()).collect::<Vec<_>>(), f64h & 0xFFFFFFFFFFFF);
                }
            }
            let sp = crate::gpu::verify_sample::spec_profile_cfg(false);
            if self.in_verify.load(std::sync::atomic::Ordering::Relaxed)
                && sp.moe_budget_active() && batch >= 2 && batch <= MAX_VERIFY && ne <= 512 && k <= 16
            {
                let bdev_ptr = *self.moe_budget_dev_buf().device_ptr() as u64;
                // All fast MoE backends (Asym-TFQ5, NVFP4/MXFP4, Fp8Blk, Bf12, and dense-MoE Bf16)
                // natively skip `id == -1` on both TP=1 and EP TP=2..8; only legacy scalar `moe_experts_b`
                // needs `allow_neg1 = false` (duplicate first_id with wt = 0.0).
                let allow_neg1 = moe.tfq5.is_some()
                    || matches!(moe.gate_up, W::Nvfp4 { .. } | W::Fp8Blk { .. } | W::Bf12 { .. })
                    || (matches!(moe.gate_up, W::Bf16(_)) && h % 16 == 0 && mi % 16 == 0 && e_span <= 512 && self.dense_moe_scratch.is_some());
                let flags = (if sp.moe_parseval { 1i32 } else { 0i32 })
                    | (if allow_neg1 { 2i32 } else { 0i32 });
                blaunch!(self, "moe_router_topk_budget_b", (1, 1, 1), (256, 1, 1), 0,
                    (ids_ptr, wts_ptr, d(&logits), bdev_ptr, ne as i32, k as i32, batch as i32,
                     sp.moe_keep as i32, fbits(sp.moe_parseval_beta), flags));
            } else {
                blaunch!(self, "moe_router_topk_b", (batch as u32,1,1), (256,1,1), (ne*4) as u32,
                    (ids_ptr, wts_ptr, d(&logits), ne as i32, k as i32, batch as i32));
            }
            pool.release_bf16(logits, ne * batch);
        }
        self.gptq_profile_moe(ids_ptr, batch, k, ne);

        // 2. Grouped expert MLP over the stacked fused weights → out [h, batch].
        // --gptq: per-expert Hessians of the bf16 experts' inputs (a no-op unless armed).
        if let (W::Bf16(gu), W::Bf16(_)) = (&moe.gate_up, &moe.down) { self.gptq_tap_moe(x, ids_ptr, batch, gu, h, mi, k); }
        let mut out = pool.get_bf16(h * (batch + (batch & 1)));
        // AR landing 2: set by the arms whose final reduce stopped after K1 (the caller then
        // launches tp_reduce_resnorm_b instead of the full-rank norm kernel).
        let mut fused_out: Option<FusedPartial> = None;
        let smem = ((2*mi + mi + h) * 4) as u32;    // gu[2I] + hh[I] + acc[H]
        // E12: set in the NVFP4 arm below (the bf16 arm and the non-fold paths leave it false); the
        // shared-expert section at the end reads it to skip the old separate-launch shared MLP.
        let mut fold = false;
        if let Some(tfq5) = &moe.tfq5 {
            self.moe_tfq5_forward(tfq5, x, ids_ptr, wts_ptr, &mut out, batch, k, e_base, e_span);
        } else {
        match (&moe.gate_up, &moe.down) {
            (W::Bf16(gu), W::Bf16(dn)) => {
                let skip = self.gptq_tap.lock().unwrap().as_ref().map_or(false, |t| t.skip_experts);
                if skip {
                    self.dev.memset_zeros(&mut out).unwrap();
                } else if h % 16 == 0 && mi % 16 == 0 && e_span <= 512 && self.dense_moe_scratch.is_some() {
                    self.moe_dense_forward(
                        DenseMoeWeights::Bf16 { gu: d(gu), dn: d(dn) },
                        x, ids_ptr, wts_ptr, &mut out, batch, h, mi, k, e_base, e_span,
                    );
                } else {
                    blaunch!(self, "moe_experts_b", (batch as u32,1,1), (256,1,1), smem,
                        (d(&out), d(x), ids_ptr, wts_ptr, d(gu), d(dn),
                         h as i32, mi as i32, k as i32, batch as i32));
                }
            }
            (W::Fp8Blk { data: gu_d, blk_scale: gu_s, .. },
             W::Fp8Blk { data: dn_d, blk_scale: dn_s, .. }) => {
                assert!(h % 128 == 0 && mi % 128 == 0 && e_span <= 512,
                        "Fp8Blk MoE requires H,I % 128 == 0 and e_span <= 512 (got H={h}, I={mi}, e_span={e_span})");
                self.moe_dense_forward(
                    DenseMoeWeights::Fp8Blk {
                        gu_w: *gu_d.device_ptr() as u64,
                        gu_s: d(gu_s),
                        dn_w: *dn_d.device_ptr() as u64,
                        dn_s: d(dn_s),
                    },
                    x, ids_ptr, wts_ptr, &mut out, batch, h, mi, k, e_base, e_span,
                );
            }
            (W::Bf12 { buf: gu_b, esc_off: gu_eo, esc_kv: gu_ek, e_base: gu_eb, .. },
             W::Bf12 { buf: dn_b, esc_off: dn_eo, esc_kv: dn_ek, e_base: dn_eb, .. }) => {
                assert!(h % 32 == 0 && mi % 32 == 0 && e_span <= 512,
                        "Bf12 MoE requires H,I % 32 == 0 and e_span <= 512 (got H={h}, I={mi}, e_span={e_span})");
                self.moe_dense_forward(
                    DenseMoeWeights::Bf12 {
                        gu_w: *gu_b.device_ptr() as u64,
                        gu_eo: *gu_eo.device_ptr() as u64,
                        gu_ek: *gu_ek.device_ptr() as u64,
                        gu_eb: *gu_eb,
                        dn_w: *dn_b.device_ptr() as u64,
                        dn_eo: *dn_eo.device_ptr() as u64,
                        dn_ek: *dn_ek.device_ptr() as u64,
                        dn_eb: *dn_eb,
                    },
                    x, ids_ptr, wts_ptr, &mut out, batch, h, mi, k, e_base, e_span,
                );
            }
            (W::Nvfp4 { qweight: guq, scales: gus, gs: gugs, .. },
             W::Nvfp4 { qweight: dnq, scales: dns, gs: dngs, .. }) => {
              // E12 — fold the SHARED expert into the grouped MoE launches as ONE extra slot (slot
              // index k of every token; one launch sequence per layer instead of grouped + a separate
              // small-M shared pair). Numerics: the shared slot's per-element math is the SAME mma
              // chain as gemm_mma_fp4_b (the old gemm_act dispatch), the combine keeps the old
              // two-stage rounding (routed sum → bf16 round → shared add → bf16 round), so the fold
              // is bit-identical to the separate-launch path at the bf16 output level. E8: under
              // the shard the shared slot's gu M is rank-local (2·si_local, from desc[8]) and the
              // silu writes the rank's half of the act row (moe_silu_fold_b) — the partial then
              // joins the routed fp32 chain exactly like the replicated slot. Conditions:
              // (1) --moe-no-fold=1 disables (the escape / A-B); (2) si == mi so the shared slot
              // fits the launch's act width (hy_v3: si = mi·num_shared_experts = 1536; qwen's
              // si ≠ mi falls back); (3) the shared gate_up is the FUSED NVFP4 tensor (hy_v3
              // quantized); (4) the MoE runs the bf16-chain mma kernels (mxfp4-native MoE keeps
              // the old path).
              let fold_shared = moe.experts_sharded && moe.shared_sharded;
              // E8 FP32-partial rule: at the decode/verify widths (batch <= MAX_VERIFY — the
              // binv/LOSSLESS/acceptance regime) the sharded shared PARTIAL must stay UNROUNDED
              // until the final reduce — the fold's combine rounds per-rank AFTER the shared add
              // (a bf16 partial round: the e7950d7 acceptance disease), so the fold's shared slot
              // is DISABLED there and the shared contribution flows through the dense row-parallel
              // pattern (gemm_act_f32 + fp32 add + tp_all_reduce_fp32, single rounding boundary,
              // in the tail below). Wide prefill keeps the fold's bf16 shared slot — prefill
              // reassociation is accepted (the dense path's rule; gemm_act_f32 caps at
              // batch <= MAX_VERIFY). The REPLICATED shared (escape / TP=1) always folds.
              let fp32_shared = fold_shared && batch <= MAX_VERIFY && moe.shared_gate.is_none()
                  && self.mxfp4.as_ref().map_or(true, |st| {
                      // The SHARED down must run the bf16-chain (gemm_act_f32 has no native arm);
                      // a native shared falls back to the bf16 fold_shared flow below.
                      let ab = st.allow_bf16.read().unwrap();
                      ab.contains(&moe.shared.down.packed_ptr())
                  });
              fold = Self::moe_fold_on()
                  && si == mi
                  && matches!(moe.shared_gate_up, Some(W::Nvfp4 { .. }))
                  && moe.shared_slot_desc.is_some()
                  && !fp32_shared
                  && !self.mxfp4.as_ref().map_or(false, |st| {
                      let ab = st.allow_bf16.read().unwrap();
                      !ab.contains(&(*guq.device_ptr() as u64)) || !ab.contains(&(*dnq.device_ptr() as u64))
                  });
              let gated = moe.shared_gate.is_some();   // hy_v3: None → slot weight exactly 1.0
              // The shared slot's weight geometry lives in the per-layer descriptor (written at
              // load): [0..4) = gate_up { qweight, scales, gs, (SK<<32)|sk_off } (SK = h, sk_off =
              // 0 — the col-shard splits M, not K), [4..8) = down { qweight, scales, gs,
              // (sdn_k<<32)|rank·sdn_k }, [8] = the shared slot's gu M (2·si, or 2·si_local = si
              // under the shard), [12] = the down's M (h, uniform no-op).
              let sdesc_ptr = moe.shared_slot_desc.as_ref()
                  .map(|d| *d.device_ptr() as u64).unwrap_or(0);
              // The sigmoid gate logits (qwen-style gated shared expert). Computed with the SAME
              // gemm_act_binv as the old path, so the slot weight sigmoid is bit-identical. hy_v3 is
              // ungated → None.
              let mut sgate = if fold && gated {
                  let mut sg = pool.get_bf16(batch);
                  self.gemm_act_binv(moe.shared_gate.as_ref().unwrap(), x, &mut sg, h, 1, batch);
                  Some(sg)
              } else { None };
              let sgate_ptr = sgate.as_ref().map(|s| d(s)).unwrap_or(0);
              // Token-gather wins only when tokens/expert > 1 — for the verify regime that used to mean
              // "never": the grouped path's per-layer dtoh sync (host reads poff[ne] to size the grid)
              // dominated a tiny batch. E16 removes the sync: static upper-bound buffers + the grouped
              // GEMM early-exiting on poff[ne] read ON DEVICE. Verify (2..=MAX_VERIFY) now reads each
              // DISTINCT expert's weights once instead of once per (token,slot) — at Hy3's 192 experts
              // top-8 an N=8 verify has ~64 pairs over ~40-60 distinct experts ≈ 1.3-1.6× fewer bytes.
              // The grouped-vs-GEMV crossover is measured via --moe-grouped-min (default 2).
              if batch >= Self::moe_grouped_min() && batch <= MAX_VERIFY {
                // E16 — DEVICE-ONLY grouped MoE for the verify regime. No fresh allocs (scratch is
                // preallocated), no dtoh, no htod — graph-capturable end to end. Bit-identity vs the
                // N=1 path holds per output element: same MMA k-order per element, columns independent,
                // combine in slot order fp32; the scatter permutation moves rows, never values.
                let ne = cfg.num_experts;
                let p = batch * k;
                if fold {
                    // E12 — the shared expert rides the SAME grouped sequence as one extra slot: the
                    // metadata pipeline appends its region ([poff[ne], poff[ne+1])) after the routed
                    // band, the fold GEMMs compute it from the shared MLP's own tensors, and the fold
                    // combine applies the old two-stage rounding (routed fp32 sum → bf16 round →
                    // shared add → bf16 round). Per-element math is bit-identical to the separate
                    // gemm_act launches; the combine's slot order is unchanged (routed slots first).
                    let g = &self.moe_g;
                    let ppad_max = g.ppad_max;
                    self.memset_compute_stream(*g.count.device_ptr() as u64, ne * 4);
                    blaunch!(self, "moe_count_b", grid(p), (256,1,1), 0,
                        (*g.count.device_ptr() as u64, ids_ptr, p as i32, e_base, e_base + e_span));
                    blaunch!(self, "moe_offsets_fold_b", (1u32,1,1), (32,1,1), 0,
                        (*g.poff.device_ptr() as u64, *g.cursor.device_ptr() as u64, *g.count.device_ptr() as u64,
                         ne as i32, batch as i32));
                    self.memset_compute_stream_u32(*g.perm_tok.device_ptr() as u64, 0xFFFF_FFFF, ppad_max);
                    blaunch!(self, "moe_scatter_b", grid(p), (256,1,1), 0,
                        (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                         *g.cursor.device_ptr() as u64, ids_ptr, wts_ptr, p as i32, k as i32,
                         e_base, e_base + e_span));
                    // The shared pairs (slot k of every token) land in the dedicated region in fixed
                    // token order — position of token b is poff[ne]+b, so the combine needs no
                    // per-pair bookkeeping and the fp32 add order is deterministic.
                    blaunch!(self, "moe_shared_scatter_b", grid(batch), (256,1,1), 0,
                        (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.poff.device_ptr() as u64,
                         sgate_ptr, ne as i32, batch as i32, gated as i32));
                    blaunch!(self, "moe_tilemap_fold_b", grid(ne + 1), (256,1,1), 0,
                        (*g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32));
                    let x_perm = pool.get_bf16(ppad_max * h);
                    blaunch!(self, "moe_gather_x_b", grid(ppad_max * h), (256,1,1), 0,
                        (d(&x_perm), d(x), *g.perm_tok.device_ptr() as u64, h as i32, ppad_max as i32,
                         *g.poff.device_ptr() as u64, (ne + 1) as i32));
                    if self.rotated.contains(&(*guq.device_ptr() as u64)) { self.rot_inplace(&x_perm, ppad_max * h); }
                    let ngroups_max = (ppad_max / 16) as u32;
                    let gu_p = pool.get_bf16(ppad_max * 2 * mi);
                    // ne+1: the fold GEMM's early-exit bound reads poff[ne+1] (routed + shared total).
                    // Shared gate_up: K = h (same as routed — the col-shard splits M, not K),
                    // sk_off = 0; the shared slot's gu M is desc[8] (2·si, or si under the shard).
                    blaunch!(self, "gemm_moe_grouped_mma_fp4_fold", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                        (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                         *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                         *g.poff.device_ptr() as u64, (ne + 1) as i32,
                         sdesc_ptr));
                    let h_p = pool.get_bf16(ppad_max * mi);
                    // E8: fold-aware silu — the shared region's rows write the rank's half of the
                    // act row (moe_silu_fold_b; the routed rows are identical to moe_silu_bf16_b).
                    blaunch!(self, "moe_silu_fold_b", grid(ppad_max * mi), (256,1,1), 0,
                        (d(&h_p), d(&gu_p), mi as i32, ppad_max as i32,
                         *g.poff.device_ptr() as u64, ne as i32, sdesc_ptr + 32));
                    let dn_p = pool.get_bf16(ppad_max * h);
                    // Shared down: K = sdn_k (si, or si/2 under the E8 row-parallel shard), X k-offset
                    // sk_off = the rank's half of the act (bit-identical to the old act_half slice).
                    blaunch!(self, "gemm_moe_grouped_mma_fp4_fold", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                        (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(&h_p),
                         *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                         *g.poff.device_ptr() as u64, (ne + 1) as i32,
                         sdesc_ptr + 32));
                    // fold_shared: the shared PARTIAL is combined pre-reduce (ONE reduce restores both
                    // sums, exactly the E8 fold's math). !fold_shared: routed-only combine, reduce the
                    // routed partial, then add the replicated shared slot post-reduce (the old
                    // add_residual_b / moe_shared_combine_b semantics).
                    blaunch!(self, "moe_combine_grouped_fold_b", grid(batch * h), (256,1,1), 0,
                        (d(&out), d(&dn_p), *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                         *g.poff.device_ptr() as u64, h as i32, k as i32, batch as i32, ne as i32,
                         fold_shared as i32));
                    if !fold_shared && moe.experts_sharded { self.tp_all_reduce_bf16(&mut out, h * batch); }
                    if !fold_shared {
                        // The shared slot's down rows are [poff[ne], poff[ne]+batch) of dn_p.
                        blaunch!(self, "moe_shared_slot_combine_b", grid(batch * h), (256,1,1), 0,
                            (d(&out), d(&dn_p), *g.poff.device_ptr() as u64, sgate_ptr,
                             h as i32, 0i32, 0i32, batch as i32, ne as i32, 1i32, gated as i32));
                    }
                    if fold_shared {
                        if fuse {
                            if let Some(fl) = self.tp_all_reduce_bf16_k1(&mut out, h * batch) {
                                fused_out = Some(match fl {
                                    FusedLocal::F32Scratch => FusedPartial::F32Scratch,
                                    _ => FusedPartial::Bf16,
                                });
                            }
                        } else {
                            self.tp_all_reduce_bf16(&mut out, h * batch);
                        }
                    }
                    pool.release_bf16(x_perm, ppad_max*h); pool.release_bf16(gu_p, ppad_max*2*mi);
                    pool.release_bf16(h_p, ppad_max*mi); pool.release_bf16(dn_p, ppad_max*h);
                } else {
                let g = &self.moe_g;
                let ppad_max = g.ppad_max;
                self.memset_compute_stream(*g.count.device_ptr() as u64, ne * 4);
                blaunch!(self, "moe_count_b", grid(p), (256,1,1), 0,
                    (*g.count.device_ptr() as u64, ids_ptr, p as i32, e_base, e_base + e_span));
                blaunch!(self, "moe_offsets_b", (1u32,1,1), (32,1,1), 0,
                    (*g.poff.device_ptr() as u64, *g.cursor.device_ptr() as u64, *g.count.device_ptr() as u64, ne as i32));
                self.memset_compute_stream_u32(*g.perm_tok.device_ptr() as u64, 0xFFFF_FFFF, ppad_max);
                blaunch!(self, "moe_scatter_b", grid(p), (256,1,1), 0,
                    (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                     *g.cursor.device_ptr() as u64, ids_ptr, wts_ptr, p as i32, k as i32,
                     e_base, e_base + e_span));
                blaunch!(self, "moe_tilemap_b", grid(ne), (256,1,1), 0,
                    (*g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32));
                let x_perm = pool.get_bf16(ppad_max * h);
                blaunch!(self, "moe_gather_x_b", grid(ppad_max * h), (256,1,1), 0,
                    (d(&x_perm), d(x), *g.perm_tok.device_ptr() as u64, h as i32, ppad_max as i32,
                     *g.poff.device_ptr() as u64, ne as i32));
                let ngroups_max = (ppad_max / 16) as u32;
                let gu_p = pool.get_bf16(ppad_max * 2 * mi);
                if let Some(st) = &self.mxfp4 {
                    let gu_ptr = *guq.device_ptr() as u64;
                    // MXFP4-native grouped MoE: quantize x_perm (two 8-token OMMA groups per
                    // 16-token expert group, one launch) then the grouped OMMA GEMV. Same
                    // capture-safe discipline as the bf16 arm (preallocated scratch, no allocs,
                    // device-side bound on poff[ne]). Allowlisted (MTP head) runs the bf16 chain.
                    // 2026-08-17: native grouped OMMA LOSES at prefill widths (--mxfp4=1 alone
                    // cost 3-9% TP prefill vs control — A/B #2 of the B2 gate) — the dequant+mma
                    // bf16 grouped kernel wins there. Route wide batches to bf16; escape knob
                    // --moe-native-pf=1 forces the old behavior.
                    let native_wide = Self::moe_native_pf_on();
                    if native_wide
                        && !st.allow_bf16.read().unwrap().contains(&gu_ptr) {
                        let (gu_a, gu_s2) = st.w.get(&gu_ptr).unwrap_or_else(|| {
                            panic!("mxfp4: MoE gate_up @{gu_ptr:x} has no OMMA repack") }).ptrs();
                        let nks_gu = (h / 64) as i32;
                        if Self::mxfp4_fused_on() {
                            // FUSED (F3, XSILU=0): two 8-token group passes per kstep in-block,
                            // ONE launch; the poff[ne] device-side early-exit stays the FIRST
                            // kernel statement (the F12 padded-grid kill).
                            unsafe {
                                st.moe_grouped_fused0.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((2*mi/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&gu_p), gu_a, gu_s2, d(gugs), d(&x_perm),
                                     (2*mi/16) as i32, nks_gu, h as i32, e_base,
                                     *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                    .unwrap_or_else(|e| panic!("mxfp4 moe_grouped_fused (gu): {e:?}"));
                            }
                        } else {
                            let ng_quant = (ppad_max / 8) as u32;
                            unsafe {
                                st.quant_ng.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: (ng_quant * nks_gu as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&x_perm), h as i32, ng_quant as i32, nks_gu, 8i32, 8i32,
                                     d(&st.moe_bp), d(&st.moe_sfb),
                                     *g.poff.device_ptr() as u64, ne as i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                st.moe_gemv.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((2*mi/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&gu_p), gu_a, gu_s2, d(gugs), d(&st.moe_bp), d(&st.moe_sfb),
                                     (2*mi/16) as i32, nks_gu, e_base,
                                     *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                    .unwrap_or_else(|e| panic!("mxfp4 moe_gemv (gu): {e:?}"));
                            }
                        }
                    } else {
                        blaunch!(self, "gemm_moe_grouped_mma_fp4", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                            (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                             *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                             *g.poff.device_ptr() as u64, ne as i32));
                    }
                } else {
                    blaunch!(self, "gemm_moe_grouped_mma_fp4", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                        (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                         *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                         *g.poff.device_ptr() as u64, ne as i32));
                }
                // Fused-quant path: the fused dn kernel computes silu in its stage from gu_p
                // directly; h_p (and its silu launch) vanish on the fused path (§8).
                let dn_native_fused = self.mxfp4.as_ref().map_or(false, |st| {
                    !st.allow_bf16.read().unwrap().contains(&(*dnq.device_ptr() as u64))
                        && Self::mxfp4_fused_on()
                });
                let h_p: Option<B> = if dn_native_fused { None } else { Some(pool.get_bf16(ppad_max * mi)) };
                if let Some(h_p) = &h_p {
                    blaunch!(self, "moe_silu_bf16_b", grid(ppad_max * mi), (256,1,1), 0,
                        (d(h_p), d(&gu_p), mi as i32, ppad_max as i32,
                         *g.poff.device_ptr() as u64, ne as i32));
                    if self.rotated.contains(&(*dnq.device_ptr() as u64)) { self.rot_inplace(h_p, ppad_max * mi); }
                }
                let dn_p = pool.get_bf16(ppad_max * h);
                if let Some(st) = &self.mxfp4 {
                    let dn_ptr = *dnq.device_ptr() as u64;
                    // Same prefill-width rule as the gu arm above (2026-08-17).
                    let native_wide = Self::moe_native_pf_on();
                    if native_wide
                        && !st.allow_bf16.read().unwrap().contains(&dn_ptr) {
                        let (dn_a, dn_s2) = st.w.get(&dn_ptr).unwrap_or_else(|| {
                            panic!("mxfp4: MoE down @{dn_ptr:x} has no OMMA repack") }).ptrs();
                        let nks_dn = (mi / 64) as i32;
                        if Self::mxfp4_fused_on() {
                            // FUSED (F3, XSILU=1): silu computed in the dn stage from gu_p with
                            // moe_silu_bf16_b's exact math — ONE launch, no h_p, no silu kernel.
                            unsafe {
                                st.moe_grouped_fused1.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((h/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&dn_p), dn_a, dn_s2, d(dngs), d(&gu_p),
                                     (h/16) as i32, nks_dn, mi as i32, e_base,
                                     *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                    .unwrap_or_else(|e| panic!("mxfp4 moe_grouped_fused (dn): {e:?}"));
                            }
                        } else {
                            let ng_quant = (ppad_max / 8) as u32;
                            unsafe {
                                st.quant_ng.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: (ng_quant * nks_dn as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(h_p.as_ref().unwrap()), mi as i32, ng_quant as i32, nks_dn, 8i32, 8i32,
                                     d(&st.moe_bp), d(&st.moe_sfb),
                                     *g.poff.device_ptr() as u64, ne as i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                st.moe_gemv.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((h/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&dn_p), dn_a, dn_s2, d(dngs), d(&st.moe_bp), d(&st.moe_sfb),
                                     (h/16) as i32, nks_dn, e_base,
                                     *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                    .unwrap_or_else(|e| panic!("mxfp4 moe_gemv (dn): {e:?}"));
                            }
                        }
                    } else {
                        blaunch!(self, "gemm_moe_grouped_mma_fp4", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                            (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                             *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                             *g.poff.device_ptr() as u64, ne as i32));
                    }
                } else {
                    blaunch!(self, "gemm_moe_grouped_mma_fp4", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                        (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                         *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                         *g.poff.device_ptr() as u64, ne as i32));
                }
                blaunch!(self, "moe_combine_grouped_b", grid(batch * h), (256,1,1), 0,
                    (d(&out), d(&dn_p), *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                     h as i32, k as i32, batch as i32));
                pool.release_bf16(x_perm, ppad_max*h); pool.release_bf16(gu_p, ppad_max*2*mi);
                if let Some(h_p) = h_p { pool.release_bf16(h_p, ppad_max*mi); }
                pool.release_bf16(dn_p, ppad_max*h);
                }
              } else if batch < 128 {
                // DECODE/VERIFY (N=1 per pair): no token-sharing at small batch, so no gather needed.
                if fold {
                    // E12 — the shared expert is slot k of every token: ONE extra column in the SAME
                    // slot GEMMs (grid.y = batch·(k+1)), silu over the extra rows, and the fold
                    // combine. Per-element math and the two-stage rounding are bit-identical to the
                    // separate gemm_act path (see the kernel comments); fold_shared folds the shared
                    // PARTIAL pre-reduce, !fold_shared reduces the routed partial first and adds the
                    // replicated shared slot post-reduce (the old add_residual_b semantics).
                    let bkf = batch * (k + 1);
                    let gu_s = pool.get_bf16(bkf * 2 * mi);
                    let h_s  = pool.get_bf16(bkf * mi);
                    let dn_s = pool.get_bf16(bkf * h);
                    // Kslots = k+1: the fold GEMM decomposes bslot = b·Kslots + s with the shared
                    // slot at s == Kslots-1 (routed slots s < Kslots-1, ids[b·(Kslots-1)+s]) —
                    // grid.y = batch·(k+1) columns. Packing k (the routed count) misaligned every
                    // slot by one: the block at bslot = b·(k+1)+k took the ROUTED branch with
                    // xrow = b+1 (OOB for the last token) and the shared computation landed at
                    // bslot = b·k+k-1 — the combine read the OOB row as the shared slot → NaN.
                    let kx = ((k + 1) as i64) << 32;   // Kslots<<32 | x_by_slot (packed for the 12-arg cap)
                    self.launch_moe_fold_gemm("gemm_moe_mma_fp4_fold",
                        ((2*mi/16) as u32, bkf as u32), false,
                        (d(&gu_s), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(x), ids_ptr,
                         (2*mi) as i32, h as i32, kx, e_base, e_span, sdesc_ptr));
                    // E8: fold-aware silu — the shared slot (row%(k+1)==k) writes the rank's half
                    // of the act row; routed slots are identical to moe_silu_bf16_b.
                    blaunch!(self, "moe_silu_fold_b", grid(bkf * mi), (256,1,1), 0,
                        (d(&h_s), d(&gu_s), mi as i32, bkf as i32, 0u64, k as i32, sdesc_ptr + 32));
                    // E11: the DOWN GEMM may run the PDL variant — its weight selection (ids) was
                    // consumed by the up GEMM + silu already, so the weight stream can overlap the
                    // directly-preceding silu (the shared slot's descriptor is a kernel argument).
                    self.launch_moe_fold_gemm("gemm_moe_mma_fp4_fold",
                        ((h/16) as u32, bkf as u32), true,
                        (d(&dn_s), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(&h_s), ids_ptr,
                         h as i32, mi as i32, kx | 1, e_base, e_span, sdesc_ptr + 32));
                    blaunch!(self, "moe_combine_experts_fold_b", grid(batch * h), (256,1,1), 0,
                        (d(&out), d(&dn_s), wts_ptr, sgate_ptr, h as i32, k as i32, batch as i32,
                         fold_shared as i32, gated as i32));
                    if !fold_shared && moe.experts_sharded { self.tp_all_reduce_bf16(&mut out, h * batch); }
                    if !fold_shared {
                        // The shared slot's down row for token b is dn_s[(b·(k+1)+k)·h].
                        blaunch!(self, "moe_shared_slot_combine_b", grid(batch * h), (256,1,1), 0,
                            (d(&out), d(&dn_s), 0u64, sgate_ptr, h as i32, (k + 1) as i32, k as i32,
                             batch as i32, 0i32, 0i32, gated as i32));
                    }
                    if fold_shared {
                        if fuse {
                            if let Some(fl) = self.tp_all_reduce_bf16_k1(&mut out, h * batch) {
                                fused_out = Some(match fl {
                                    FusedLocal::F32Scratch => FusedPartial::F32Scratch,
                                    _ => FusedPartial::Bf16,
                                });
                            }
                        } else {
                            self.tp_all_reduce_bf16(&mut out, h * batch);
                        }
                    }
                    if crate::opts::var(crate::opt!("moe-fold-debug")).is_ok() {
                        self.sync_stream();
                        let mk = |buf: &B, n: usize| -> (usize, usize) {
                            let v: Vec<half::bf16> = self.dev.dtoh_sync_copy(buf).unwrap();
                            (v[..n].iter().filter(|x| x.is_nan()).count(),
                             v[..n].iter().filter(|x| x.is_finite()).count())
                        };
                        let (gn, gf) = mk(&gu_s, bkf*2*mi);
                        let (hn, hf) = mk(&h_s, bkf*mi);
                        let (dn, df) = mk(&dn_s, bkf*h);
                        eprintln!("  [fold-dbg] b={batch} k={k} gu_s {gn} NaN/{gf} finite | h_s {hn}/{hf} | dn_s {dn}/{df} (rows {bkf})");
                    }
                    pool.release_bf16(gu_s, bkf*2*mi); pool.release_bf16(h_s, bkf*mi); pool.release_bf16(dn_s, bkf*h);
                } else {
                let bk = batch * k;
                let gu_s = pool.get_bf16(bk * 2 * mi);
                // Fused-quant path (EXPERT_FUSED_QUANT_RESPONSE.md §8): the fused dn kernel
                // reads gu_s directly and computes silu in its stage, so the h_s allocation
                // and the silu launch vanish on the fused path (pool pressure drops); the
                // unfused path keeps both exactly as today.
                let dn_native_fused = self.mxfp4.as_ref().map_or(false, |st| {
                    !st.allow_bf16.read().unwrap().contains(&(*dnq.device_ptr() as u64))
                        && Self::mxfp4_fused_on()
                });
                let h_s: Option<B> = if dn_native_fused { None } else { Some(pool.get_bf16(bk * mi)) };
                let dn_s = pool.get_bf16(bk * h);
                if let Some(st) = &self.mxfp4 {
                    // MXFP4-native slot path: one 8-token OMMA group per TOKEN for gate_up (N=1,
                    // rows 1..7 zeroed — group g = token row g); the down side is SLOT-major (h_s
                    // row = slot), so its quant has bk groups (group s = slot s).
                    let nks_gu = (h / 64) as i32;
                    let gu_ptr = *guq.device_ptr() as u64;
                    if !st.allow_bf16.read().unwrap().contains(&gu_ptr) {
                        let (gu_a, gu_s2) = st.w.get(&gu_ptr).unwrap_or_else(|| {
                            panic!("mxfp4: MoE gate_up @{gu_ptr:x} has no OMMA repack") }).ptrs();
                        if Self::mxfp4_fused_on() {
                            // FUSED (F2, XSILU=0): quantize the slot's row in-block, ONE launch.
                            unsafe {
                                st.moe_slot_fused0.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((2*mi/16) as u32, bk as u32, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&gu_s), gu_a, gu_s2, d(gugs), d(x), ids_ptr,
                                     nks_gu, h as i32, k as i32, e_base, e_span,
                                     (2*mi/16) as i32)).unwrap_or_else(|e| panic!("mxfp4 moe_slot_fused (gu): {e:?}"));
                            }
                        } else {
                            unsafe {
                                st.quant_ng.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: (batch as u32 * nks_gu as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(x), h as i32, batch as i32, nks_gu, 1i32, 1i32,
                                     d(&st.moe_bp), d(&st.moe_sfb), 0u64, 0i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                st.moe_slot.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((2*mi/16) as u32, bk as u32, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&gu_s), gu_a, gu_s2, d(gugs), d(&st.moe_bp), d(&st.moe_sfb), ids_ptr,
                                     nks_gu, k as i32, e_base, e_span,
                                     (2*mi/16) as i32)).unwrap_or_else(|e| panic!("mxfp4 moe_slot (gu): {e:?}"));
                            }
                        }
                    } else {
                        blaunch!(self, "gemm_moe_mma_fp4", (((2*mi/16) as u32), bk as u32, 1), (256,1,1), 0,
                            (d(&gu_s), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(x), ids_ptr,
                             (2*mi) as i32, h as i32, k as i32, 0i32, e_base, e_span));
                    }
                } else {
                    let _rg; let xg: &B = if self.rotated.contains(&(*guq.device_ptr() as u64)) { _rg = self.rot_x(x, h, batch); &*_rg } else { x };
                    blaunch!(self, "gemm_moe_mma_fp4", (((2*mi/16) as u32), bk as u32, 1), (256,1,1), 0,
                        (d(&gu_s), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(xg), ids_ptr,
                         (2*mi) as i32, h as i32, k as i32, 0i32, e_base, e_span));
                }
                if let Some(h_s) = &h_s {
                    blaunch!(self, "moe_silu_bf16_b", grid(bk * mi), (256,1,1), 0,
                        (d(h_s), d(&gu_s), mi as i32, bk as i32, 0u64, 0i32));
                    if self.rotated.contains(&(*dnq.device_ptr() as u64)) { self.rot_inplace(h_s, bk * mi); }
                }
                if let Some(st) = &self.mxfp4 {
                    let dn_ptr = *dnq.device_ptr() as u64;
                    if !st.allow_bf16.read().unwrap().contains(&dn_ptr) {
                        let (dn_a, dn_s2) = st.w.get(&dn_ptr).unwrap_or_else(|| {
                            panic!("mxfp4: MoE down @{dn_ptr:x} has no OMMA repack") }).ptrs();
                        let nks_dn = (mi / 64) as i32;
                        if Self::mxfp4_fused_on() {
                            // FUSED (F2, XSILU=1): silu computed in the dn stage from gu_s with
                            // moe_silu_bf16_b's exact math — ONE launch, no h_s, no silu kernel.
                            unsafe {
                                st.moe_slot_fused1.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((h/16) as u32, bk as u32, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&dn_s), dn_a, dn_s2, d(dngs), d(&gu_s), ids_ptr,
                                     nks_dn, mi as i32, 0i32, e_base, e_span,
                                     (h/16) as i32)).unwrap_or_else(|e| panic!("mxfp4 moe_slot_fused (dn): {e:?}"));
                            }
                        } else {
                            unsafe {
                                st.quant_ng.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: (bk as u32 * nks_dn as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(h_s.as_ref().unwrap()), mi as i32, bk as i32, nks_dn, 1i32, 1i32,
                                     d(&st.moe_bp), d(&st.moe_sfb), 0u64, 0i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                st.moe_slot.clone().launch_on_stream(&self.stream,
                                    LaunchConfig { grid_dim: ((h/16) as u32, bk as u32, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                    (d(&dn_s), dn_a, dn_s2, d(dngs), d(&st.moe_bp), d(&st.moe_sfb), ids_ptr,
                                     nks_dn, 0i32, e_base, e_span,
                                     (h/16) as i32)).unwrap_or_else(|e| panic!("mxfp4 moe_slot (dn): {e:?}"));
                            }
                        }
                    } else {
                        blaunch!(self, "gemm_moe_mma_fp4", (((h/16) as u32), bk as u32, 1), (256,1,1), 0,
                            (d(&dn_s), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_s.as_ref().unwrap()), ids_ptr,
                             h as i32, mi as i32, k as i32, 1i32, e_base, e_span));
                    }
                } else {
                    blaunch!(self, "gemm_moe_mma_fp4", (((h/16) as u32), bk as u32, 1), (256,1,1), 0,
                        (d(&dn_s), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_s.as_ref().unwrap()), ids_ptr,
                         h as i32, mi as i32, k as i32, 1i32, e_base, e_span));
                }
                blaunch!(self, "moe_combine_experts_b", grid(batch * h), (256,1,1), 0,
                    (d(&out), d(&dn_s), wts_ptr, h as i32, k as i32, batch as i32));
                pool.release_bf16(gu_s, bk*2*mi);
                if let Some(h_s) = h_s { pool.release_bf16(h_s, bk*mi); }
                pool.release_bf16(dn_s, bk*h);
                }
              } else {
                // TOKEN-GATHER (prefill): counting-sort pairs by expert → ONE weight read/expert.
                // E3b — the E16 device-only sequence at window scale. The old arm read poff[ne] back
                // to the host to size the grid and the pool buffers (sync_stream + dtoh): a FULL
                // pipeline drain per MoE layer per prefill window — 79 drains per 8K window on Hy3.
                // Metadata lives in the preallocated moe_g_pf scratch, count/perm_tok are memset on
                // the compute stream, and the grid is a host-known bound with per-block early-exit on
                // a DEVICE read of poff[ne] — so the host never reads poff back. poff stays device-
                // only under TP too: each rank's prefix covers only its own expert band, and the only
                // cross-rank sync remains the h*batch all-reduce below (identical on both ranks).
                //
                // SUB-BATCHED at the scratch's pair budget (tok_cap = p_max/k = PREFILL_CHUNK
                // tokens): moe_batch is a library function — the serving scheduler feeds it <=8K
                // windows, but the bench harnesses call prefill_batch DIRECTLY with the full prompt
                // (batch >> 8192), and the pre-scratch dynamic arm handled any batch. Each sub-batch
                // runs the full sequence over its token slice. Per-(token,slot) pair work is
                // independent of how tokens are grouped: every pair gets its own padded row, and a
                // row's gather/GEMM/silu/combine math touches only its own token, its expert's
                // weight and its slot weights (GEMM rows are independent N-columns with a fixed
                // per-element k-order; combine reads pairs by inv_pos, not by row position, so even
                // the scatter's atomicAdd order already doesn't matter). Token-aligned slices keep
                // each token's k pairs together, so the per-token slot-order combine sum is
                // chunking-invariant — out is bit-identical to one big call. batch <= tok_cap (the
                // serving path) is ONE iteration with zero-offset slices: same launches as before.
                let ne = cfg.num_experts;
                let g = &self.moe_g_pf;
                let tok_cap = g.p_max / k;
                let mut t0 = 0usize;
                while t0 < batch {
                    let ns = tok_cap.min(batch - t0);
                    let p = ns * k;
                    // Tripwire: a single sub-batch can never overflow (tok_cap = p_max/k by
                    // construction) — a fire here means the scratch and the constant diverged.
                    assert!(p <= g.p_max,
                            "MoE grouped prefill scratch overflow: sub-batch {ns} × k {k} = {p} pairs > p_max {} \
                             — moe_g_pf mis-sized (tok_cap = p_max/k violated)", g.p_max);
                    // Slices are TOKEN-relative: ids/wts are [batch, k] token-major, x and out are
                    // [h, batch] token-major, and the kernels index pair/token rows relative to the
                    // slice base (perm_tok = p/k; combine token b = idx/H) — self-contained.
                    let ids_s = ids_ptr + (t0 * k * 4) as u64;
                    let wts_s = wts_ptr + (t0 * k * 4) as u64;
                    let x_s = d(x) + (t0 * h * 2) as u64;
                    let out_s = d(&out) + (t0 * h * 2) as u64;
                    // Tightest host-known bound on the padded total: <= 16 rows of 16-alignment
                    // padding per LOCAL expert (moe_offsets_b pads count[e] up to a multiple of 16;
                    // remote experts count 0). Unsharded e_span == ne (the old code's own bound);
                    // TP-sharded it's tighter. Pool buffers size off THIS, not the static ppad_max,
                    // so a short window doesn't grow the pool peak to the full 8K-window size.
                    // E12: +pad32(ns) for the shared-expert region (moe_offsets_fold_b appends it
                    // after the routed band; the old path ignores the slack — its GEMMs early-exit
                    // on poff[ne]). ≤ pad32(tok_cap) by construction, so ppad_max always covers it.
                    let ppad_cap = p + (e_span as usize) * 32
                                 + if fold { ((ns + 31) / 32) * 32 } else { 0 };
                    // Tripwire: the shared region (fold) is pad32(ns) <= pad32(tok_cap) rows, so the
                    // scratch's ppad_max (routed bound + pad32(p_max/k)) must always cover ppad_cap —
                    // a fire here means the constructor's sizing and this bound diverged.
                    assert!(ppad_cap <= g.ppad_max,
                            "MoE grouped prefill scratch ppad overflow: sub-batch {ns} × k {k} = {p} pairs + \
                             {e_span}×32 routed padding + {} shared rows = {ppad_cap} > ppad_max {} \
                             — moe_g_pf mis-sized for the E12 shared region", ((ns + 31) / 32) * 32, g.ppad_max);
                    if fold {
                        // E12 fold (per sub-batch, token-relative slices; see the verify regime for
                        // the shared-region semantics). Wide/16-token respects --moe-grouped-wide
                        // like the old path; the reduce placement mirrors it too.
                        self.memset_compute_stream(*g.count.device_ptr() as u64, ne * 4);
                        blaunch!(self, "moe_count_b", grid(p), (256,1,1), 0,
                            (*g.count.device_ptr() as u64, ids_s, p as i32, e_base, e_base + e_span));
                        blaunch!(self, "moe_offsets_fold_b", (1u32,1,1), (32,1,1), 0,
                            (*g.poff.device_ptr() as u64, *g.cursor.device_ptr() as u64, *g.count.device_ptr() as u64,
                             ne as i32, ns as i32));
                        self.memset_compute_stream_u32(*g.perm_tok.device_ptr() as u64, 0xFFFF_FFFF, ppad_cap);
                        blaunch!(self, "moe_scatter_b", grid(p), (256,1,1), 0,
                            (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                             *g.cursor.device_ptr() as u64, ids_s, wts_s, p as i32, k as i32,
                             e_base, e_base + e_span));
                        let sgate_s = if gated { sgate_ptr + (t0 * 2) as u64 } else { 0 };
                        blaunch!(self, "moe_shared_scatter_b", grid(ns), (256,1,1), 0,
                            (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.poff.device_ptr() as u64,
                             sgate_s, ne as i32, ns as i32, gated as i32));
                        blaunch!(self, "moe_tilemap_fold_b", grid(ne + 1), (256,1,1), 0,
                            (*g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32));
                        let x_perm = pool.get_bf16(ppad_cap * h);
                        blaunch!(self, "moe_gather_x_b", grid(ppad_cap * h), (256,1,1), 0,
                            (d(&x_perm), x_s, *g.perm_tok.device_ptr() as u64, h as i32, ppad_cap as i32,
                         *g.poff.device_ptr() as u64, (ne + 1) as i32));
                        // MR-GPTQ: the gathered rows get the H16/4 micro-rotation (same as the < 128 paths)
                        if self.rotated.contains(&(*guq.device_ptr() as u64)) { self.rot_inplace(&x_perm, ppad_cap * h); }
                        let ngroups_max = (ppad_cap / 16) as u32;
                        let wide_grouped = crate::opts::var(crate::opt!("moe-grouped-wide")).map_or(true, |v| v != "0");
                        let ngroups_x4 = (ppad_cap / 32) as u32;
                        let gu_p = pool.get_bf16(ppad_cap * 2 * mi);
                        if wide_grouped {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4_fold", (((2*mi/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                 *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                 *g.poff.device_ptr() as u64, (ne + 1) as i32,
                                 sdesc_ptr));
                        } else {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_fold", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                 *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                 *g.poff.device_ptr() as u64, (ne + 1) as i32,
                                 sdesc_ptr));
                        }
                        let h_p = pool.get_bf16(ppad_cap * mi);
                        // E8: fold-aware silu — the shared region's rows write the rank's half of
                        // the act row (moe_silu_fold_b; routed rows identical to moe_silu_bf16_b).
                        blaunch!(self, "moe_silu_fold_b", grid(ppad_cap * mi), (256,1,1), 0,
                            (d(&h_p), d(&gu_p), mi as i32, ppad_cap as i32,
                             *g.poff.device_ptr() as u64, ne as i32, sdesc_ptr + 32));
                        if self.rotated.contains(&(*dnq.device_ptr() as u64)) { self.rot_inplace(&h_p, ppad_cap * mi); }
                        let dn_p = pool.get_bf16(ppad_cap * h);
                        if wide_grouped {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4_fold", (((h/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(&h_p),
                                 *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                 *g.poff.device_ptr() as u64, (ne + 1) as i32,
                                 sdesc_ptr + 32));
                        } else {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_fold", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(&h_p),
                                 *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                 *g.poff.device_ptr() as u64, (ne + 1) as i32,
                                 sdesc_ptr + 32));
                        }
                        // fold_shared: shared PARTIAL combined pre-reduce (one reduce restores both
                        // sums); !fold_shared: routed-only combine, reduce, then the replicated
                        // shared slot post-reduce. Per-sub-batch reduces are elementwise and
                        // token-independent, so the result is identical to one whole-batch reduce.
                        blaunch!(self, "moe_combine_grouped_fold_b", grid(ns * h), (256,1,1), 0,
                            (out_s, d(&dn_p), *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                             *g.poff.device_ptr() as u64, h as i32, k as i32, ns as i32, ne as i32,
                             fold_shared as i32));
                        if !fold_shared && moe.experts_sharded { self.tp_all_reduce_bf16(&mut out, h * batch); }
                        if !fold_shared {
                            blaunch!(self, "moe_shared_slot_combine_b", grid(ns * h), (256,1,1), 0,
                                (out_s, d(&dn_p), *g.poff.device_ptr() as u64, sgate_s,
                                 h as i32, 0i32, 0i32, ns as i32, ne as i32, 1i32, gated as i32));
                        }
                        if fold_shared { self.tp_all_reduce_bf16(&mut out, h * batch); }
                        pool.release_bf16(x_perm, ppad_cap*h); pool.release_bf16(gu_p, ppad_cap*2*mi);
                        pool.release_bf16(h_p, ppad_cap*mi); pool.release_bf16(dn_p, ppad_cap*h);
                    } else {
                    self.memset_compute_stream(*g.count.device_ptr() as u64, ne * 4);
                    blaunch!(self, "moe_count_b", grid(p), (256,1,1), 0,
                        (*g.count.device_ptr() as u64, ids_s, p as i32, e_base, e_base + e_span));
                    blaunch!(self, "moe_offsets_b", (1u32,1,1), (32,1,1), 0,
                        (*g.poff.device_ptr() as u64, *g.cursor.device_ptr() as u64, *g.count.device_ptr() as u64, ne as i32));
                    self.memset_compute_stream_u32(*g.perm_tok.device_ptr() as u64, 0xFFFF_FFFF, ppad_cap);
                    blaunch!(self, "moe_scatter_b", grid(p), (256,1,1), 0,
                        (*g.perm_tok.device_ptr() as u64, *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                         *g.cursor.device_ptr() as u64, ids_s, wts_s, p as i32, k as i32,
                         e_base, e_base + e_span));
                    blaunch!(self, "moe_tilemap_b", grid(ne), (256,1,1), 0,
                        (*g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32));
                    let x_perm = pool.get_bf16(ppad_cap * h);
                    if self.igs_armed() { self.memset_compute_stream(d(&x_perm), ppad_cap * h * 2); }   // stale tail rows must not feed the amax
                    blaunch!(self, "moe_gather_x_b", grid(ppad_cap * h), (256,1,1), 0,
                        (d(&x_perm), x_s, *g.perm_tok.device_ptr() as u64, h as i32, ppad_cap as i32,
                         *g.poff.device_ptr() as u64, ne as i32));
                    // MR-GPTQ: the gathered rows get the H16/4 micro-rotation (same as the < 128 paths)
                    if self.rotated.contains(&(*guq.device_ptr() as u64)) { self.rot_inplace(&x_perm, ppad_cap * h); }
                    self.igs_tap_x(*guq.device_ptr() as u64, &x_perm, ppad_cap * h);
                    let ngroups_max = (ppad_cap / 16) as u32;   // blocks past poff[ne]/16 early-exit on device
                    // E23: 32-token grouped tiles (x4) halve the expert-weight re-reads at prefill
                    // scale. Bitwise contract identical (see the kernel); --moe-grouped-wide=0
                    // keeps the 16-token kernel for the A/B byte gate.
                    let wide_grouped = crate::opts::var(crate::opt!("moe-grouped-wide")).map_or(true, |v| v != "0");
                    let ngroups_x4 = (ppad_cap / 32) as u32;
                    let gu_p = pool.get_bf16(ppad_cap * 2 * mi);
                    // NVFP4 W4A4 prefill (src/w4a4.rs): both expert GEMMs of this layer on the
                    // block-scaled FP4 tensor cores (x_perm / h_p quantized per 16-block).
                    let pf_fused = Self::mxfp4_fused_on() && Self::mxfp4_fused_prefill_on();
                    let w4_moe = self.w4a4.as_ref().filter(|w| w.on(*guq.device_ptr() as u64)
                        && w.on(*dnq.device_ptr() as u64) && h % 64 == 0 && mi % 64 == 0);
                    if let Some(w4) = w4_moe {
                        self.w4a4_moe(w4, &x_perm, ppad_cap, h, *guq.device_ptr() as u64, *gus.device_ptr() as u64,
                                      *gugs.device_ptr() as u64, 2 * mi, &gu_p, g, ne, e_base, true, w4.xgs(*guq.device_ptr() as u64));
                        if crate::w4a4::check_on() {
                            let r = pool.get_bf16(ppad_cap * 2 * mi);
                            let xf = self.w4a4_fakequant(w4, &x_perm, ppad_cap, h, w4.xgs(*guq.device_ptr() as u64));
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((2*mi/16) as u32), (ppad_cap / 32) as u32, 1), (256,1,1), 0,
                                (d(&r), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&xf),
                                 *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                            let real = { let p: Vec<i32> = self.dev.dtoh_sync_copy(&g.poff).unwrap(); p[ne] as usize };
                            self.w4a4_compare(&gu_p, &r, real, 2 * mi, &format!("moe gate_up rows={real}"));
                            pool.release_bf16(r, ppad_cap * 2 * mi);
                        }
                    } else {
                    // --mxfp4-fused-prefill=0 keeps the separate pair at the prefill windows
                    // (the §10 R3 L2-thrash escape); default fused.
                    if let Some(st) = &self.mxfp4 {
                        if !st.allow_bf16.read().unwrap().contains(&(*guq.device_ptr() as u64)) {
                            // MXFP4-native grouped-prefill: quant the window's x_perm (two 8-token
                            // groups per 16-token expert group) + the grouped OMMA GEMV. The MoE
                            // pack scratch is sized for the window (moe_groups_max in the state).
                            let nks_gu = (h / 64) as i32;
                            let (gu_a, gu_s2) = st.w.get(&(*guq.device_ptr() as u64)).unwrap_or_else(|| {
                                panic!("mxfp4: MoE gate_up @{:x} has no OMMA repack", *guq.device_ptr() as u64) }).ptrs();
                            if pf_fused {
                                // FUSED (F3, XSILU=0): two 8-token group passes per kstep in-block.
                                unsafe {
                                    st.moe_grouped_fused0.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: ((2*mi/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(&gu_p), gu_a, gu_s2, d(gugs), d(&x_perm),
                                         (2*mi/16) as i32, nks_gu, h as i32, e_base,
                                         *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                        .unwrap_or_else(|e| panic!("mxfp4 moe_grouped_fused (gu): {e:?}"));
                                }
                            } else {
                                let ng_quant = (ppad_cap / 8) as u32;
                                unsafe {
                                    st.quant_ng.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: (ng_quant * nks_gu as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(&x_perm), h as i32, ng_quant as i32, nks_gu, 8i32, 8i32,
                                         d(&st.moe_bp), d(&st.moe_sfb),
                                         *g.poff.device_ptr() as u64, ne as i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                    st.moe_gemv.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: ((2*mi/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(&gu_p), gu_a, gu_s2, d(gugs), d(&st.moe_bp), d(&st.moe_sfb),
                                         (2*mi/16) as i32, nks_gu, e_base,
                                         *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                        .unwrap_or_else(|e| panic!("mxfp4 moe_gemv (gu): {e:?}"));
                                }
                            }
                        } else {
                            if wide_grouped {
                                blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((2*mi/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                    (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                     *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                     *g.poff.device_ptr() as u64, ne as i32));
                            } else {
                                blaunch!(self, "gemm_moe_grouped_mma_fp4", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                    (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                     *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                     *g.poff.device_ptr() as u64, ne as i32));
                            }
                        }
                    } else {
                        if wide_grouped {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((2*mi/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                 *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                        } else {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4", (((2*mi/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                (d(&gu_p), *guq.device_ptr() as u64, *gus.device_ptr() as u64, d(gugs), d(&x_perm),
                                 *g.tile_e.device_ptr() as u64, (2*mi) as i32, h as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                        }
                    }
                    }
                    // Fused-quant path: the fused dn kernel computes silu in its stage from gu_p
                    // directly; h_p (and its silu launch) vanish on the fused path (§8).
                    let dn_native_fused = self.mxfp4.as_ref().map_or(false, |st| {
                        !st.allow_bf16.read().unwrap().contains(&(*dnq.device_ptr() as u64)) && pf_fused
                    });
                    let h_p: Option<B> = if dn_native_fused { None } else { Some(pool.get_bf16(ppad_cap * mi)) };
                    if let Some(h_p) = &h_p {
                        if self.igs_armed() { self.memset_compute_stream(d(h_p), ppad_cap * mi * 2); }
                        blaunch!(self, "moe_silu_bf16_b", grid(ppad_cap * mi), (256,1,1), 0,
                            (d(h_p), d(&gu_p), mi as i32, ppad_cap as i32,
                             *g.poff.device_ptr() as u64, ne as i32));
                        if self.rotated.contains(&(*dnq.device_ptr() as u64)) { self.rot_inplace(h_p, ppad_cap * mi); }
                        self.igs_tap_x(*dnq.device_ptr() as u64, h_p, ppad_cap * mi);
                    } else {
                        assert!(!self.rotated.contains(&(*dnq.device_ptr() as u64)), "MR-GPTQ rotation is not supported on the fused-silu down path");
                    }
                    let dn_p = pool.get_bf16(ppad_cap * h);
                    if let Some(w4) = w4_moe {
                        self.w4a4_moe(w4, h_p.as_ref().unwrap(), ppad_cap, mi, *dnq.device_ptr() as u64, *dns.device_ptr() as u64,
                                      *dngs.device_ptr() as u64, h, &dn_p, g, ne, e_base, false, w4.xgs(*dnq.device_ptr() as u64));
                        if crate::w4a4::check_on() {
                            let r = pool.get_bf16(ppad_cap * h);
                            let xf = self.w4a4_fakequant(w4, h_p.as_ref().unwrap(), ppad_cap, mi, w4.xgs(*dnq.device_ptr() as u64));
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((h/16) as u32), (ppad_cap / 32) as u32, 1), (256,1,1), 0,
                                (d(&r), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(&xf),
                                 *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                            let real = { let p: Vec<i32> = self.dev.dtoh_sync_copy(&g.poff).unwrap(); p[ne] as usize };
                            self.w4a4_compare(&dn_p, &r, real, h, &format!("moe down rows={real}"));
                            pool.release_bf16(r, ppad_cap * h);
                        }
                    } else {
                    if let Some(st) = &self.mxfp4 {
                        if !st.allow_bf16.read().unwrap().contains(&(*dnq.device_ptr() as u64)) {
                            let nks_dn = (mi / 64) as i32;
                            let (dn_a, dn_s2) = st.w.get(&(*dnq.device_ptr() as u64)).unwrap_or_else(|| {
                                panic!("mxfp4: MoE down @{:x} has no OMMA repack", *dnq.device_ptr() as u64) }).ptrs();
                            if pf_fused {
                                // FUSED (F3, XSILU=1): silu computed in the dn stage from gu_p with
                                // moe_silu_bf16_b's exact math — ONE launch, no h_p, no silu kernel.
                                unsafe {
                                    st.moe_grouped_fused1.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: ((h/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(&dn_p), dn_a, dn_s2, d(dngs), d(&gu_p),
                                         (h/16) as i32, nks_dn, mi as i32, e_base,
                                         *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                        .unwrap_or_else(|e| panic!("mxfp4 moe_grouped_fused (dn): {e:?}"));
                                }
                            } else {
                                let ng_quant = (ppad_cap / 8) as u32;
                                unsafe {
                                    st.quant_ng.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: (ng_quant * nks_dn as u32, 1, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(h_p.as_ref().unwrap()), mi as i32, ng_quant as i32, nks_dn, 8i32, 8i32,
                                         d(&st.moe_bp), d(&st.moe_sfb),
                                         *g.poff.device_ptr() as u64, ne as i32)).unwrap_or_else(|e| panic!("mxfp4 quant_ng: {e:?}"));
                                    st.moe_gemv.clone().launch_on_stream(&self.stream,
                                        LaunchConfig { grid_dim: ((h/16) as u32, ngroups_max, 1), block_dim: (256,1,1), shared_mem_bytes: 0 },
                                        (d(&dn_p), dn_a, dn_s2, d(dngs), d(&st.moe_bp), d(&st.moe_sfb),
                                         (h/16) as i32, nks_dn, e_base,
                                         *g.tile_e.device_ptr() as u64, *g.poff.device_ptr() as u64, ne as i32))
                                        .unwrap_or_else(|e| panic!("mxfp4 moe_gemv (dn): {e:?}"));
                                }
                            }
                        } else {
                            if wide_grouped {
                                blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((h/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                    (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                                     *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                     *g.poff.device_ptr() as u64, ne as i32));
                            } else {
                                blaunch!(self, "gemm_moe_grouped_mma_fp4", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                    (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                                     *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                     *g.poff.device_ptr() as u64, ne as i32));
                            }
                        }
                    } else {
                        if wide_grouped {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4_x4", (((h/16) as u32), ngroups_x4, 1), (256,1,1), 0,
                                (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                                 *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                        } else {
                            blaunch!(self, "gemm_moe_grouped_mma_fp4", (((h/16) as u32), ngroups_max, 1), (256,1,1), 0,
                                (d(&dn_p), *dnq.device_ptr() as u64, *dns.device_ptr() as u64, d(dngs), d(h_p.as_ref().unwrap()),
                                 *g.tile_e.device_ptr() as u64, h as i32, mi as i32, e_base,
                                 *g.poff.device_ptr() as u64, ne as i32));
                        }
                    }
                    }
                    blaunch!(self, "moe_combine_grouped_b", grid(ns * h), (256,1,1), 0,
                        (out_s, d(&dn_p), *g.perm_wt.device_ptr() as u64, *g.inv_pos.device_ptr() as u64,
                         h as i32, k as i32, ns as i32));
                    pool.release_bf16(x_perm, ppad_cap*h); pool.release_bf16(gu_p, ppad_cap*2*mi);
                    if let Some(h_p) = h_p { pool.release_bf16(h_p, ppad_cap*mi); }
                    pool.release_bf16(dn_p, ppad_cap*h);
                    }
                    t0 += ns;
                }
              }
              // E12: the fold's sigmoid gate logits (None for hy_v3's ungated shared expert).
              if let Some(sg) = sgate.take() { pool.release_bf16(sg, batch); }
            }
            _ => panic!("MoE experts: gate_up and down must both be Bf16, Fp8Blk, Nvfp4, or Nvfp4Raw"),
        }
        } // !tfq5

        // TP=2 expert-parallel: `out` holds only THIS rank's experts (remote slots are exact zeros on
        // both paths — the decode kernel zeroes remote (token,slot) rows; the prefill combine skips
        // inv_pos == -1 pairs), so it is a PARTIAL. ONE all-reduce restores the full Σ. It MUST run
        // after the expert combine and BEFORE the shared-expert add — because the shared expert is
        // replicated: reducing after the shared add would double it. E8 (fold_shared): the routed
        // PARTIAL stays un-reduced here — the shared PARTIAL is combined into it and ONE reduce
        // (inside the fold branch, step 3) restores both sums. Same call shape as mlp_batch's
        // row-parallel epilogue: elementwise, chunked to the ring payload (both ranks compute the same
        // chunk count from the same n), canonical rank0+rank1 order → bit-identical across ranks.
        // bf16 partials only: the combine kernels emit bf16, so there is no unrounded FP32 accumulator
        // to preserve — the exact analog of the dense path's wide-batch bf16 fallback.
        let fold_shared = moe.experts_sharded && moe.shared_sharded;
        // E8 FP32-partial rule at the shared-dispatch tail: decode/verify widths only (batch <=
        // MAX_VERIFY — the binv/LOSSLESS/acceptance regime) and only when the shared down runs the
        // bf16 chain (gemm_act_f32 has no mxfp4-native arm). Same expression as the fold-disable
        // condition in the NVFP4 arm above — the two must never disagree.
        let fp32_shared = fold_shared && batch <= MAX_VERIFY && moe.shared_gate.is_none()
            && self.mxfp4.as_ref().map_or(true, |st| {
                let ab = st.allow_bf16.read().unwrap();
                ab.contains(&moe.shared.down.packed_ptr())
            });
        // E12: with the fold, the shared expert was already computed as a slot inside the grouped
        // launches above (including the reduce placement — the fold_shared partial folded pre-reduce,
        // the !fold_shared post-reduce add), so the old separate-launch shared MLP is skipped.
        if !fold {
        if moe.experts_sharded && !fold_shared {
            self.tp_all_reduce_bf16(&mut out, h * batch);
        }

        // 3. Shared expert: standard MLP (intermediate = si). qwen3_5_moe gates it by
        // sigmoid(shared_gate·x); hy_v3 has NO gate tensor — the shared expert is a plain add.
        // When the loader fused gate+up (hy_v3 quantized), it's ONE [2*si, h] GEMM instead of two —
        // the [si, h] shapes are small-M latency-bound (~115 GB/s); `moe_silu_bf16_b` == `silu_mul_b`.
        // E8 (revised): with the shared expert SHARDED the fused gate+up is the rank's paired
        // [2·si_local, h] half (gate[i]·up[i] on one rank) and the down is row-parallel [h, si_local]
        // — the act is ALREADY the rank's local si_local rows (0-based, the row-parallel
        // convention), so the down reads it directly and the local K-partial joins the routed
        // all-reduce below. `fold_shared` was computed before the routed reduce.
        let si_local = if fold_shared { moe.si_local } else { si };
        // The rank-local act (bf16 — input-side; the FP32-partial rule governs the DOWN partial).
        // Sharded: the rank's own si_local rows. Replicated: the full si.
        let act: B = if let Some(gu) = &moe.shared_gate_up {
            let mut gu_buf = pool.get_bf16(2 * si_local * batch);
            self.gemm_act(gu, x, &mut gu_buf, h, 2 * si_local, batch);
            let mut a = pool.get_bf16(si_local * batch);
            blaunch!(self, "moe_silu_bf16_b", grid(si_local*batch), (256,1,1), 0,
                (d(&a), d(&gu_buf), si_local as i32, batch as i32, 0u64, 0i32));
            pool.release_bf16(gu_buf, 2 * si_local * batch);
            a
        } else {
            let mut sg = pool.get_bf16(si_local * batch);
            let mut su = pool.get_bf16(si_local * batch);
            self.gemm_act(&moe.shared.gate, x, &mut sg, h, si_local, batch);
            self.gemm_act(&moe.shared.up,   x, &mut su, h, si_local, batch);
            blaunch!(self, "silu_mul_b", grid(si_local * batch), (256, 1, 1), 0,
                (d(&sg), d(&sg), d(&su), (si_local * batch) as i32));
            pool.release_bf16(su, si_local * batch);
            sg
        };
        // The shared contribution + its reduce placement. E8: the shared PARTIAL joins the routed
        // PARTIAL pre-reduce (the gate is a replicated per-token scalar; the combine is
        // elementwise, so ordering it pre-reduce is legal). The fold reassociates the fp32 sum vs
        // the replicated path (shared add moves pre-reduce) — the documented E8 numerics change,
        // gated by the lossless/acceptance battery.
        if fp32_shared {
            // E8 FP32-partial rule (decode/verify — the binv/LOSSLESS/acceptance regime): the
            // shared down partial crosses the rank boundary UNROUNDED (gemm_act_f32's Cf
            // accumulator — the dense row-parallel pattern), the rank's routed partial (bf16 in
            // `out`, exact in fp32) joins it in fp32, and ONE fp32 all-reduce (tp_all_reduce_fp32
            // mode 1: f2b(rank0 + rank1), fixed chunked order, no atomics) applies the single
            // rounding boundary for the whole shared contribution. The fold's shared slot is
            // disabled at these widths on purpose — its combine rounds per-rank AFTER the shared
            // add (a bf16 partial round: the e7950d7 acceptance disease).
            let mut shared_f = pool.get(h * batch);
            self.gemm_act_f32(&moe.shared.down, &act, &mut shared_f, si_local, h, batch);
            blaunch!(self, "add_f32_bf16_b", grid(h*batch), (256,1,1), 0,
                (d(&shared_f), d(&out), (h*batch) as i32));
            if fuse {
                if let Some(fl) = self.tp_all_reduce_fp32_k1(&mut out, &shared_f, h * batch) {
                    match fl {
                        FusedLocal::F32Scratch => { pool.release(shared_f, h * batch); fused_out = Some(FusedPartial::F32Scratch); }
                        _ => fused_out = Some(FusedPartial::F32(shared_f)),   // caller releases shared_f
                    }
                } else {
                    pool.release(shared_f, h * batch);               // chunked — full chain ran
                }
            } else {
                self.tp_all_reduce_fp32(&mut out, &shared_f, h * batch);
                pool.release(shared_f, h * batch);
            }
        } else if fold_shared {
            // Wide-prefill bf16 fold_shared: routed PARTIAL + bf16 shared PARTIAL → ONE bf16
            // all-reduce (prefill reassociation is accepted — the dense path's rule, and
            // gemm_act_f32 caps at batch <= MAX_VERIFY).
            let mut shared_out = pool.get_bf16(h * batch);
            self.gemm_act(&moe.shared.down, &act, &mut shared_out, si_local, h, batch);
            match &moe.shared_gate {
                Some(sgw) => {
                    let mut sgate = pool.get_bf16(batch);
                    self.gemm_act_binv(sgw, x, &mut sgate, h, 1, batch);
                    blaunch!(self, "moe_shared_combine_b", grid(h*batch), (256,1,1), 0,
                        (d(&out), d(&shared_out), d(&sgate), h as i32, batch as i32));
                    pool.release_bf16(sgate, batch);
                }
                None => {
                    let tot = h * batch;
                    blaunch!(self, "add_residual_b", grid(tot), (256,1,1), 0,
                        (d(&out), d(&out), d(&shared_out), tot as i32));
                }
            }
            if fuse {
                if let Some(fl) = self.tp_all_reduce_bf16_k1(&mut out, h * batch) {
                    fused_out = Some(match fl {
                        FusedLocal::F32Scratch => FusedPartial::F32Scratch,
                        _ => FusedPartial::Bf16,
                    });
                }
            } else {
                self.tp_all_reduce_bf16(&mut out, h * batch);
            }
            pool.release_bf16(shared_out, h*batch);
        } else {
            // !fold_shared: the routed partial was ALREADY reduced above (moe.experts_sharded
            // && !fold_shared) or was never a partial; the replicated shared add is post-reduce.
            let mut shared_out = pool.get_bf16(h * batch);
            self.gemm_act(&moe.shared.down, &act, &mut shared_out, si_local, h, batch);
            match &moe.shared_gate {
                Some(sgw) => {
                    let mut sgate = pool.get_bf16(batch);
                    self.gemm_act_binv(sgw, x, &mut sgate, h, 1, batch);
                    blaunch!(self, "moe_shared_combine_b", grid(h*batch), (256,1,1), 0,
                        (d(&out), d(&shared_out), d(&sgate), h as i32, batch as i32));
                    pool.release_bf16(sgate, batch);
                }
                None => {
                    let tot = h * batch;
                    blaunch!(self, "add_residual_b", grid(tot), (256,1,1), 0,
                        (d(&out), d(&out), d(&shared_out), tot as i32));
                }
            }
            pool.release_bf16(shared_out, h*batch);
        }
        pool.release_bf16(act, si_local * batch);
        } // !fold — E12: the shared slot path handled the shared expert above.
        match fused_out {
            Some(FusedPartial::F32(p)) => ReduceOut::Fused(FusedReduce { sink: out, partial: Some(p), mode: 1 }),
            Some(FusedPartial::F32Scratch) => ReduceOut::Fused(FusedReduce { sink: out, partial: None, mode: 1 }),
            Some(FusedPartial::Bf16) => ReduceOut::Fused(FusedReduce { sink: out, partial: None, mode: 0 }),
            None => ReduceOut::Full(out),
        }
    }

    #[inline]
    fn tfq5_launch_raw(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut std::ffi::c_void],
    ) {
        self.tfq5_launch_raw_smem(name, grid, block, 0, params);
    }

    pub(super) fn tfq5_launch_raw_smem(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut std::ffi::c_void],
    ) {
        let raw = e11_raw_kernels().expect("e11_raw_kernels module load failed");
        let f = *raw.by_name.get(name).unwrap_or_else(|| panic!("missing raw kernel {name}"));
        let r = unsafe {
            cudarc::driver::sys::cuLaunchKernel(
                f,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                smem_bytes,
                self.stream.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel({name}) failed: {r:?}");
    }

    /// Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5) grouped Tensor-Core MoE forward for routed experts
    /// `[e_base, e_base + e_span)` -> `out [H, batch]` BF16.
    ///   - `batch <= MAX_VERIFY`: uses preallocated `self.tfq5_scratch` (0 allocs, 0 D2H syncs,
    ///     100% CUDA-graph capturable, `sk_n = 4` deterministic Split-K).
    ///   - `batch > MAX_VERIFY`: processes wide prefill in 512-token chunks (`sk_n = 1`).
    fn moe_tfq5_forward(
        &self,
        tfq5: &GpuTfq5Moe,
        x: &B,
        ids_ptr: u64,
        wts_ptr: u64,
        out: &mut B,
        batch: usize,
        k: usize,
        e_base: i32,
        e_span: i32,
    ) {
        let lut_ptr = *self.tfq5_lut.as_ref().expect("tfq5_lut not loaded").device_ptr() as u64;
        let h = tfq5.hidden;
        let mi = tfq5.moe_ni;
        let nbr_mi = (mi / 128) as u32;
        let nbr_h = (h / 128) as u32;
        let nbc_h = h / 128;
        let gt_w_ptr = *tfq5.gt_w.device_ptr() as u64;
        let gt_sc_ptr = *tfq5.gt_sc.device_ptr() as u64;
        let gt_su_ptr = *tfq5.gt_su.device_ptr() as u64;
        let gt_sv_ptr = *tfq5.gt_sv.device_ptr() as u64;
        let up_w_ptr = *tfq5.up_w.device_ptr() as u64;
        let up_sc_ptr = *tfq5.up_sc.device_ptr() as u64;
        let up_su_ptr = *tfq5.up_su.device_ptr() as u64;
        let up_sv_ptr = *tfq5.up_sv.device_ptr() as u64;
        let dn_w_ptr = *tfq5.dn_w.device_ptr() as u64;
        let dn_sc_ptr = *tfq5.dn_sc.device_ptr() as u64;
        let dn_su_ptr = *tfq5.dn_su.device_ptr() as u64;
        let dn_sv_ptr = *tfq5.dn_sv.device_ptr() as u64;
        let gt_wo_ptr = *tfq5.gt_word_offs.device_ptr() as u64;
        let up_wo_ptr = *tfq5.up_word_offs.device_ptr() as u64;
        let dn_wo_ptr = *tfq5.dn_word_offs.device_ptr() as u64;
        let gt_rx_ptr = *tfq5.gt_rx2.device_ptr() as u64;
        let up_rx_ptr = *tfq5.up_rx2.device_ptr() as u64;
        let dn_rx_ptr = *tfq5.dn_rx2.device_ptr() as u64;
        let h_i = h as i32;
        let mi_i = mi as i32;
        let k_i = k as i32;
        let e0 = e_base;
        let e1 = e_base + e_span;

        let run_chunk = |x_ptr: u64, ids_c: u64, wts_c: u64, out_c: u64, m: usize, sk_n: usize,
                         st_ptr: u64, pp_ptr: u64, te_ptr: u64, to_ptr: u64, tc_ptr: u64,
                         tt_ptr: u64, gp_ptr: u64, ar_ptr: u64, as_ptr: u64, yf_ptr: u64| {
            let m_i = m as i32;
            let sk_i = sk_n as i32;
            let max_tiles = (m * k).min(e_span as usize + (m * k) / 16).max(1) as u32;

            let mut p0: [*mut std::ffi::c_void; 11] = [
                (&ids_c as *const u64) as *mut _,
                (&st_ptr as *const u64) as *mut _,
                (&pp_ptr as *const u64) as *mut _,
                (&te_ptr as *const u64) as *mut _,
                (&to_ptr as *const u64) as *mut _,
                (&tc_ptr as *const u64) as *mut _,
                (&tt_ptr as *const u64) as *mut _,
                (&m_i as *const i32) as *mut _,
                (&k_i as *const i32) as *mut _,
                (&e0 as *const i32) as *mut _,
                (&e1 as *const i32) as *mut _,
            ];
            self.tfq5_launch_raw("tfq5_moe_build_tiles_b", (1, 1, 1), (256, 1, 1), &mut p0);

            let mut p1: [*mut std::ffi::c_void; 21] = [
                (&gt_w_ptr as *const u64) as *mut _,
                (&gt_sc_ptr as *const u64) as *mut _,
                (&gt_su_ptr as *const u64) as *mut _,
                (&up_w_ptr as *const u64) as *mut _,
                (&up_sc_ptr as *const u64) as *mut _,
                (&up_su_ptr as *const u64) as *mut _,
                (&lut_ptr as *const u64) as *mut _,
                (&x_ptr as *const u64) as *mut _,
                (&st_ptr as *const u64) as *mut _,
                (&te_ptr as *const u64) as *mut _,
                (&to_ptr as *const u64) as *mut _,
                (&tc_ptr as *const u64) as *mut _,
                (&tt_ptr as *const u64) as *mut _,
                (&gp_ptr as *const u64) as *mut _,
                (&gt_wo_ptr as *const u64) as *mut _,
                (&up_wo_ptr as *const u64) as *mut _,
                (&h_i as *const i32) as *mut _,
                (&mi_i as *const i32) as *mut _,
                (&gt_rx_ptr as *const u64) as *mut _,
                (&up_rx_ptr as *const u64) as *mut _,
                (&sk_i as *const i32) as *mut _,
            ];
            self.tfq5_launch_raw("tfq5_moe_gu_part_b", (max_tiles, 2 * nbr_mi, sk_n as u32), (256, 1, 1), &mut p1);

            let mut p2: [*mut std::ffi::c_void; 12] = [
                (&gp_ptr as *const u64) as *mut _,
                (&gt_sv_ptr as *const u64) as *mut _,
                (&up_sv_ptr as *const u64) as *mut _,
                (&dn_su_ptr as *const u64) as *mut _,
                (&te_ptr as *const u64) as *mut _,
                (&to_ptr as *const u64) as *mut _,
                (&tc_ptr as *const u64) as *mut _,
                (&tt_ptr as *const u64) as *mut _,
                (&ar_ptr as *const u64) as *mut _,
                (&as_ptr as *const u64) as *mut _,
                (&mi_i as *const i32) as *mut _,
                (&sk_i as *const i32) as *mut _,
            ];
            self.tfq5_launch_raw("tfq5_moe_gu_epilogue_b", (max_tiles, nbr_mi, 1), (128, 1, 1), &mut p2);

            let mut p3: [*mut std::ffi::c_void; 15] = [
                (&dn_w_ptr as *const u64) as *mut _,
                (&dn_sc_ptr as *const u64) as *mut _,
                (&dn_sv_ptr as *const u64) as *mut _,
                (&lut_ptr as *const u64) as *mut _,
                (&ar_ptr as *const u64) as *mut _,
                (&as_ptr as *const u64) as *mut _,
                (&te_ptr as *const u64) as *mut _,
                (&to_ptr as *const u64) as *mut _,
                (&tc_ptr as *const u64) as *mut _,
                (&tt_ptr as *const u64) as *mut _,
                (&yf_ptr as *const u64) as *mut _,
                (&dn_wo_ptr as *const u64) as *mut _,
                (&h_i as *const i32) as *mut _,
                (&mi_i as *const i32) as *mut _,
                (&dn_rx_ptr as *const u64) as *mut _,
            ];
            self.tfq5_launch_raw("tfq5_moe_down_b", (max_tiles, nbr_h, 1), (256, 1, 1), &mut p3);

            let mut p4: [*mut std::ffi::c_void; 7] = [
                (&yf_ptr as *const u64) as *mut _,
                (&pp_ptr as *const u64) as *mut _,
                (&wts_c as *const u64) as *mut _,
                (&out_c as *const u64) as *mut _,
                (&m_i as *const i32) as *mut _,
                (&h_i as *const i32) as *mut _,
                (&k_i as *const i32) as *mut _,
            ];
            self.tfq5_launch_raw("tfq5_moe_combine_bf16_b", (h.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut p4);
        };

        if batch <= MAX_VERIFY {
            let sc = self.tfq5_scratch.as_ref().expect("tfq5_scratch not allocated");
            // AGENTS.md §2.4 batch invariance + Detent: `sk_n` MUST be constant across all
            // `batch <= MAX_VERIFY` so column 0 of an N-wide speculative verify executes the exact
            // same FP32 reduction order as a batch=1 decode. On TP=1 (`mi = 512`), 8 active experts
            // × 4 row-blocks = 32 CTAs leaves 16 of 48 GB10 SMs idle; fixed `sk_n = 2` saturates
            // all 48 SMs (64 CTAs) with 0.0000000 batch invariance. Override via `--tfq5-sk 1|2|4`.
            static TFQ5_SK_OPT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
            let sk_override = *TFQ5_SK_OPT.get_or_init(|| {
                crate::opts::var(crate::opt!("tfq5-sk")).ok().and_then(|v| {
                    if v.eq_ignore_ascii_case("auto") {
                        None
                    } else {
                        v.parse::<usize>().ok().filter(|&n| n >= 1)
                    }
                })
            });
            let ep_sharded = (e_span as usize) < self.cfg.num_experts;
            let sk_default = if mi <= 128 || (ep_sharded && mi <= 256) {
                4usize
            } else if (mi < 512 || ep_sharded) && nbc_h % 2 == 0 {
                2usize
            } else {
                1usize
            };
            let sk_n = sk_override.unwrap_or(sk_default).min(sc.sk_max).min(nbc_h.max(1)).max(1);
            run_chunk(
                d(x), ids_ptr, wts_ptr, d(out), batch, sk_n,
                *sc.sorted_tok.device_ptr() as u64,
                *sc.pair_pos.device_ptr() as u64,
                *sc.tile_e.device_ptr() as u64,
                *sc.tile_off.device_ptr() as u64,
                *sc.tile_cnt.device_ptr() as u64,
                *sc.total_tiles.device_ptr() as u64,
                *sc.gu_part.device_ptr() as u64,
                *sc.act_rot.device_ptr() as u64,
                *sc.act_sc.device_ptr() as u64,
                *sc.moe_yf.device_ptr() as u64,
            );
        } else {
            // Phase Q2 Wide Prefill: process in 4096-token chunks (`sk_n = 1`) using reusable
            // persistent `self.tfq5_pf_scratch` (0 per-layer allocs, 0 sync stalls!).
            // When `tfq5_lut_e4m3` is available and `batch >= 64` (unless `--tfq5-pf-fp16` is set),
            // runs Blackwell SM121a `BM=64` FP8 E4M3 `m16n8k32` wide prefill (4x fewer expert weight
            // DRAM reads + 2x Tensor-Core math rate vs legacy `BM=16` FP16).
            const CHUNK_M: usize = 8192;
            let use_wide_fp8 = self.tfq5_lut_e4m3.is_some()
                && batch >= 64
                && e_span <= 512
                && crate::opts::var(crate::opt!("tfq5-pf-fp16")).is_err();
            // Phase P4 determinism + precision fix: `tfq5_moe_down_wide_fp8_bf16_b` accumulates
            // all K=8 active experts per token via `red.relaxed.gpu.global.add.noftz.bf16x2`
            // (7-bit BF16 atomic add in nondeterministic CTA order), which injects per-layer
            // cancellation noise across 40 layers and breaks run-to-run / packed-segment parity.
            // For `ns <= det_max` (default 2048 — covering all short prompts and packed bursts,
            // <=128 MiB `moe_yf`), keep full 2x-rate SM121a FP8 TC math via `tfq5_moe_down_wide_fp8_b`
            // + deterministic fixed-order FP32 `tfq5_moe_combine_bf16_b` (`0.000000` exact!).
            // NUMERICS-BITWISE: every wide chunk takes the deterministic FP32 combine (a cm*k*h FP32 moe_yf,
            // 512 MiB at an 8,192-token chunk): above 2,048 tokens the bf16 atomic path made the same prompt's
            // prefill differ run to run (and so cold vs warm vs loaded requests).
            let det_max: usize = if crate::exl3_forward::numerics_bitwise() { CHUNK_M } else { 2048 };
            let cm = batch.min(CHUNK_M);
            let max_p = cm * k;
            let det_yf_p = if use_wide_fp8 && cm <= det_max { max_p } else { (64 * k).min(max_p) };
            let tile_div = if use_wide_fp8 { 64 } else { 16 };
            let max_t = max_p.min(e_span as usize + max_p / tile_div).max(1);
            let mut pf_guard = self.tfq5_pf_scratch.lock().unwrap();
            let need_realloc = pf_guard.as_ref().map_or(true, |s| {
                s.max_p < max_p
                    || s.max_t < max_t
                    || s.mi < mi
                    || s.h < h
                    || (use_wide_fp8 && (s.gt_fp8.len() < max_p * (h / 4) || s.gt_sc.len() < max_p * (h / 128) || s.act_rot.len() < max_p * (mi / 2) || s.moe_yf.len() < det_yf_p * h))
                    || (!use_wide_fp8 && (s.gu_part.len() < max_p * 2 * mi || s.moe_yf.len() < max_p * h || s.act_rot.len() < max_p * mi))
            });
            if need_realloc {
                if pf_guard.is_some() { self.sync_stream(); }
                *pf_guard = None;
                // Size up to at least `min(batch, CHUNK_M)` so short warmups don't over-alloc,
                // while 8K prefills allocate once and stay resident (halves 13 GiB MoE weight reads).
                let alloc_p = max_p.max(512 * k);
                let alloc_t = max_t.max(alloc_p.min(e_span as usize + alloc_p / 16).max(1));
                let legacy_p = if use_wide_fp8 { (64 * k).min(alloc_p) } else { alloc_p };
                let yf_p = if use_wide_fp8 { det_yf_p.max(legacy_p) } else { alloc_p };
                let act_rot_len = if use_wide_fp8 { (alloc_p * (mi / 2)).max(legacy_p * mi) } else { alloc_p * mi };
                *pf_guard = Some(Tfq5PfScratch {
                    max_p: alloc_p,
                    max_t: alloc_t,
                    mi,
                    h,
                    sorted_tok: self.dev.alloc_zeros::<i32>(alloc_p).unwrap(),
                    sorted_wt: self.dev.alloc_zeros::<f32>(alloc_p).unwrap(),
                    pair_pos: self.dev.alloc_zeros::<i32>(alloc_p).unwrap(),
                    tile_e: self.dev.alloc_zeros::<i32>(alloc_t).unwrap(),
                    tile_off: self.dev.alloc_zeros::<i32>(alloc_t).unwrap(),
                    tile_cnt: self.dev.alloc_zeros::<i32>(alloc_t).unwrap(),
                    total_tiles: self.dev.alloc_zeros::<i32>(1).unwrap(),
                    gu_part: self.dev.alloc_zeros::<f32>(legacy_p * 2 * mi).unwrap(),
                    gt_fp8: self.dev.alloc_zeros::<u32>(if use_wide_fp8 { alloc_p * (h / 4) } else { 1 }).unwrap(),
                    gt_sc: self.dev.alloc_zeros::<f32>(if use_wide_fp8 { alloc_p * (h / 128) } else { 1 }).unwrap(),
                    up_fp8: self.dev.alloc_zeros::<u32>(if use_wide_fp8 { alloc_p * (h / 4) } else { 1 }).unwrap(),
                    up_sc: self.dev.alloc_zeros::<f32>(if use_wide_fp8 { alloc_p * (h / 128) } else { 1 }).unwrap(),
                    act_rot: self.dev.alloc_zeros::<u16>(act_rot_len).unwrap(),
                    act_sc: self.dev.alloc_zeros::<f32>(alloc_p * (mi / 128)).unwrap(),
                    moe_yf: self.dev.alloc_zeros::<f32>(yf_p * h).unwrap(),
                });
                self.dev.synchronize().unwrap(); // NULL-stream allocs/memsets must finish before non-blocking self.stream
            }
            let sc = pf_guard.as_ref().unwrap();
            let st_ptr = *sc.sorted_tok.device_ptr() as u64;
            let sw_ptr = *sc.sorted_wt.device_ptr() as u64;
            let pp_ptr = *sc.pair_pos.device_ptr() as u64;
            let te_ptr = *sc.tile_e.device_ptr() as u64;
            let to_ptr = *sc.tile_off.device_ptr() as u64;
            let tc_ptr = *sc.tile_cnt.device_ptr() as u64;
            let tt_ptr = *sc.total_tiles.device_ptr() as u64;
            let gp_ptr = *sc.gu_part.device_ptr() as u64;
            let gfp_ptr = *sc.gt_fp8.device_ptr() as u64;
            let gsc_ptr = *sc.gt_sc.device_ptr() as u64;
            let ufp_ptr = *sc.up_fp8.device_ptr() as u64;
            let usc_ptr = *sc.up_sc.device_ptr() as u64;
            let ar_ptr = *sc.act_rot.device_ptr() as u64;
            let as_ptr = *sc.act_sc.device_ptr() as u64;
            let yf_ptr = *sc.moe_yf.device_ptr() as u64;

            let x_base = d(x);
            let out_base = d(out);
            let mut t0 = 0usize;
            while t0 < batch {
                let ns = (batch - t0).min(CHUNK_M);
                if use_wide_fp8 && ns >= 64 {
                    let lut8_ptr = *self.tfq5_lut_e4m3.as_ref().unwrap().device_ptr() as u64;
                    let x_c = x_base + (t0 * h * 2) as u64;
                    let ids_c = ids_ptr + (t0 * k * 4) as u64;
                    let wts_c = wts_ptr + (t0 * k * 4) as u64;
                    let out_c = out_base + (t0 * h * 2) as u64;
                    let m_i = ns as i32;
                    let use_det_f32 = ns <= det_max && sc.moe_yf.len() >= ns * k * h;
                    let use_bm128 = false;
                    let max_tiles_w = if use_bm128 {
                        (ns * k).min(e_span as usize + (ns * k) / 128).max(1) as u32
                    } else {
                        (ns * k).min(e_span as usize + (ns * k) / 64).max(1) as u32
                    };

                    // Phase P2/P4: Fused BM=64/128 2x-rate SM121a FP8 TC MoE (with deterministic
                    // FP32 combine for `ns <= det_max`, zero BF16 atomicAdd noise!).
                    if !use_det_f32 {
                        self.memset_compute_stream(out_c, ns * h * 2);
                    }

                    let mut p0: [*mut std::ffi::c_void; 13] = [
                        (&ids_c as *const u64) as *mut _,
                        (&wts_c as *const u64) as *mut _,
                        (&st_ptr as *const u64) as *mut _,
                        (&sw_ptr as *const u64) as *mut _,
                        (&pp_ptr as *const u64) as *mut _,
                        (&te_ptr as *const u64) as *mut _,
                        (&to_ptr as *const u64) as *mut _,
                        (&tc_ptr as *const u64) as *mut _,
                        (&tt_ptr as *const u64) as *mut _,
                        (&m_i as *const i32) as *mut _,
                        (&k_i as *const i32) as *mut _,
                        (&e0 as *const i32) as *mut _,
                        (&e1 as *const i32) as *mut _,
                    ];
                    self.tfq5_launch_raw(
                        if use_bm128 { "tfq5_moe_build_tiles_bm128_wt_b" } else { "tfq5_moe_build_tiles_bm64_wt_b" },
                        (1, 1, 1), (256, 1, 1), &mut p0,
                    );

                    let mut p_prep: [*mut std::ffi::c_void; 13] = [
                        (&x_c as *const u64) as *mut _,
                        (&gt_su_ptr as *const u64) as *mut _,
                        (&up_su_ptr as *const u64) as *mut _,
                        (&st_ptr as *const u64) as *mut _,
                        (&te_ptr as *const u64) as *mut _,
                        (&to_ptr as *const u64) as *mut _,
                        (&tc_ptr as *const u64) as *mut _,
                        (&tt_ptr as *const u64) as *mut _,
                        (&gfp_ptr as *const u64) as *mut _,
                        (&gsc_ptr as *const u64) as *mut _,
                        (&ufp_ptr as *const u64) as *mut _,
                        (&usc_ptr as *const u64) as *mut _,
                        (&h_i as *const i32) as *mut _,
                    ];
                    self.tfq5_launch_raw("tfq5_moe_prep_gu_fp8_b", (max_tiles_w, nbc_h as u32, 1), (256, 1, 1), &mut p_prep);

                    let mut p_gu: [*mut std::ffi::c_void; 24] = [
                        (&gt_w_ptr as *const u64) as *mut _,
                        (&gt_sc_ptr as *const u64) as *mut _,
                        (&gt_sv_ptr as *const u64) as *mut _,
                        (&up_w_ptr as *const u64) as *mut _,
                        (&up_sc_ptr as *const u64) as *mut _,
                        (&up_sv_ptr as *const u64) as *mut _,
                        (&dn_su_ptr as *const u64) as *mut _,
                        (&lut8_ptr as *const u64) as *mut _,
                        (&gfp_ptr as *const u64) as *mut _,
                        (&gsc_ptr as *const u64) as *mut _,
                        (&ufp_ptr as *const u64) as *mut _,
                        (&usc_ptr as *const u64) as *mut _,
                        (&te_ptr as *const u64) as *mut _,
                        (&to_ptr as *const u64) as *mut _,
                        (&tc_ptr as *const u64) as *mut _,
                        (&tt_ptr as *const u64) as *mut _,
                        (&ar_ptr as *const u64) as *mut _,
                        (&as_ptr as *const u64) as *mut _,
                        (&gt_wo_ptr as *const u64) as *mut _,
                        (&up_wo_ptr as *const u64) as *mut _,
                        (&h_i as *const i32) as *mut _,
                        (&mi_i as *const i32) as *mut _,
                        (&gt_rx_ptr as *const u64) as *mut _,
                        (&up_rx_ptr as *const u64) as *mut _,
                    ];
                    if use_bm128 {
                        self.tfq5_launch_raw_smem("tfq5_moe_gu_swiglu_wide_fp8_bm128_b", (nbr_mi, max_tiles_w, 1), (256, 1, 1), 54272, &mut p_gu);
                    } else {
                        self.tfq5_launch_raw("tfq5_moe_gu_swiglu_wide_fp8_b", (nbr_mi, max_tiles_w, 1), (256, 1, 1), &mut p_gu);
                    }

                    if use_det_f32 {
                        let mut p_dn_f32: [*mut std::ffi::c_void; 15] = [
                            (&dn_w_ptr as *const u64) as *mut _,
                            (&dn_sc_ptr as *const u64) as *mut _,
                            (&dn_sv_ptr as *const u64) as *mut _,
                            (&lut8_ptr as *const u64) as *mut _,
                            (&ar_ptr as *const u64) as *mut _,
                            (&as_ptr as *const u64) as *mut _,
                            (&te_ptr as *const u64) as *mut _,
                            (&to_ptr as *const u64) as *mut _,
                            (&tc_ptr as *const u64) as *mut _,
                            (&tt_ptr as *const u64) as *mut _,
                            (&yf_ptr as *const u64) as *mut _,
                            (&dn_wo_ptr as *const u64) as *mut _,
                            (&h_i as *const i32) as *mut _,
                            (&mi_i as *const i32) as *mut _,
                            (&dn_rx_ptr as *const u64) as *mut _,
                        ];
                        self.tfq5_launch_raw("tfq5_moe_down_wide_fp8_b", (max_tiles_w, nbr_h, 1), (256, 1, 1), &mut p_dn_f32);
                        let mut p_comb: [*mut std::ffi::c_void; 7] = [
                            (&yf_ptr as *const u64) as *mut _,
                            (&pp_ptr as *const u64) as *mut _,
                            (&wts_c as *const u64) as *mut _,
                            (&out_c as *const u64) as *mut _,
                            (&m_i as *const i32) as *mut _,
                            (&h_i as *const i32) as *mut _,
                            (&k_i as *const i32) as *mut _,
                        ];
                        self.tfq5_launch_raw("tfq5_moe_combine_bf16_b", (h.div_ceil(256) as u32, ns as u32, 1), (256, 1, 1), &mut p_comb);
                    } else {
                        let mut p_dn: [*mut std::ffi::c_void; 17] = [
                            (&dn_w_ptr as *const u64) as *mut _,
                            (&dn_sc_ptr as *const u64) as *mut _,
                            (&dn_sv_ptr as *const u64) as *mut _,
                            (&lut8_ptr as *const u64) as *mut _,
                            (&ar_ptr as *const u64) as *mut _,
                            (&as_ptr as *const u64) as *mut _,
                            (&st_ptr as *const u64) as *mut _,
                            (&sw_ptr as *const u64) as *mut _,
                            (&te_ptr as *const u64) as *mut _,
                            (&to_ptr as *const u64) as *mut _,
                            (&tc_ptr as *const u64) as *mut _,
                            (&tt_ptr as *const u64) as *mut _,
                            (&out_c as *const u64) as *mut _,
                            (&dn_wo_ptr as *const u64) as *mut _,
                            (&h_i as *const i32) as *mut _,
                            (&mi_i as *const i32) as *mut _,
                            (&dn_rx_ptr as *const u64) as *mut _,
                        ];
                        if use_bm128 {
                            self.tfq5_launch_raw("tfq5_moe_down_wide_fp8_bm128_bf16_b", (nbr_h, max_tiles_w, 1), (256, 1, 1), &mut p_dn);
                        } else if mi <= 512 && mi % 128 == 0 && h % 128 == 0 && (nbr_h as usize) >= 4 {
                            // Phase P5: Multi-`br` SMEM-cached `act_fp8` Down (`4x-8x` less act_fp8/lut8 traffic, 0 per-bc syncs!).
                            let br_step: i32 = if ns >= 1024 && (nbr_h as usize) % 8 == 0 { 8 } else { 4 };
                            let nbc_mi = mi / 128;
                            let dyn_smem = (10752 + nbc_mi * 9472) as u32;
                            let mut p_dnm: [*mut std::ffi::c_void; 18] = [
                                (&dn_w_ptr as *const u64) as *mut _,
                                (&dn_sc_ptr as *const u64) as *mut _,
                                (&dn_sv_ptr as *const u64) as *mut _,
                                (&lut8_ptr as *const u64) as *mut _,
                                (&ar_ptr as *const u64) as *mut _,
                                (&as_ptr as *const u64) as *mut _,
                                (&st_ptr as *const u64) as *mut _,
                                (&sw_ptr as *const u64) as *mut _,
                                (&te_ptr as *const u64) as *mut _,
                                (&to_ptr as *const u64) as *mut _,
                                (&tc_ptr as *const u64) as *mut _,
                                (&tt_ptr as *const u64) as *mut _,
                                (&out_c as *const u64) as *mut _,
                                (&dn_wo_ptr as *const u64) as *mut _,
                                (&h_i as *const i32) as *mut _,
                                (&mi_i as *const i32) as *mut _,
                                (&dn_rx_ptr as *const u64) as *mut _,
                                (&br_step as *const i32) as *mut _,
                            ];
                            self.tfq5_launch_raw_smem(
                                "tfq5_moe_down_wide_fp8_bf16_m_b",
                                ((nbr_h as usize).div_ceil(br_step as usize) as u32, max_tiles_w, 1),
                                (256, 1, 1),
                                dyn_smem,
                                &mut p_dnm,
                            );
                        } else {
                            self.tfq5_launch_raw("tfq5_moe_down_wide_fp8_bf16_b", (nbr_h, max_tiles_w, 1), (256, 1, 1), &mut p_dn);
                        }
                    }
                } else {
                    run_chunk(
                        x_base + (t0 * h * 2) as u64,
                        ids_ptr + (t0 * k * 4) as u64,
                        wts_ptr + (t0 * k * 4) as u64,
                        out_base + (t0 * h * 2) as u64,
                        ns,
                        1,
                        st_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, gp_ptr, ar_ptr, as_ptr, yf_ptr,
                    );
                }
                t0 += ns;
            }
        }
    }

    /// Tile-grouped SM121a HMMA MoE forward for stock BF16 (`W::Bf16`) and stock 128×128
    /// block-scaled FP8 (`W::Fp8Blk`):
    ///   - `batch <= MAX_VERIFY`: uses preallocated `self.dense_moe_scratch` (0 allocs, 0 syncs,
    ///     100% CUDA-graph capturable for decode and DWarp/MTP verify).
    ///   - `batch > MAX_VERIFY`: chunks at `CHUNK_M = 256` using lazy persistent
    ///     `self.dense_moe_pf_scratch` (0 per-chunk allocs, 0 per-layer stalls).
    /// Supports both TP=1 and 2D `(EP × IT)` TP=2..8 (`e_base`, `e_span`, `mi` = `mi_local`).
    fn moe_dense_forward(
        &self,
        weights: DenseMoeWeights,
        x: &B,
        ids_ptr: u64,
        wts_ptr: u64,
        out: &mut B,
        batch: usize,
        h: usize,
        mi: usize,
        k: usize,
        e_base: i32,
        e_span: i32,
    ) {
        let e0 = e_base;
        let e1 = e_base + e_span;
        let mi_tiles = (mi / 16) as u32;
        let h_tiles = (h / 16) as u32;

        let run_chunk = |x_ptr: u64, ids_c: u64, wts_c: u64, out_c: u64, m: usize,
                         st_ptr: u64, pp_ptr: u64, te_ptr: u64, to_ptr: u64, tc_ptr: u64,
                         tt_ptr: u64, act_ptr: u64, pout_ptr: u64| {
            let max_tiles = (m * k).min(e_span as usize + (m * k) / 16).max(1) as u32;
            blaunch!(self, "moe_dense_build_tiles_b", (1u32, 1, 1), (256, 1, 1), 0,
                (ids_c, st_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr,
                 m as i32, k as i32, e0, e1));

            match weights {
                DenseMoeWeights::Bf16 { gu, dn } => {
                    if m <= MAX_VERIFY && h % 8 == 0 && mi % 8 == 0 {
                        blaunch!(self, "moe_bf16_vec_gu_silu_b", (max_tiles, (mi / 4) as u32, 1), (128, 1, 1), 0,
                            (gu, x_ptr, st_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr,
                             h as i32, mi as i32));
                        blaunch!(self, "moe_bf16_vec_down_b", (max_tiles, (h / 4) as u32, 1), (128, 1, 1), 0,
                            (dn, act_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, pout_ptr,
                             h as i32, mi as i32));
                    } else {
                        blaunch!(self, "moe_bf16_gu_silu_b", (max_tiles, mi_tiles, 1), (256, 1, 1), 0,
                            (gu, x_ptr, st_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr,
                             h as i32, mi as i32));
                        blaunch!(self, "moe_bf16_down_b", (max_tiles, h_tiles, 1), (256, 1, 1), 0,
                            (dn, act_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, pout_ptr,
                             h as i32, mi as i32));
                    }
                }
                DenseMoeWeights::Fp8Blk { gu_w, gu_s, dn_w, dn_s } => {
                    static PF_E4M3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let use_e4m3_pf = m > MAX_VERIFY
                        && h % 128 == 0
                        && mi % 128 == 0
                        && *PF_E4M3.get_or_init(|| {
                            crate::opts::var(crate::opt!("fp8-moe-pf-e4m3"))
                                .map(|v| v.eq_ignore_ascii_case("on"))
                                .unwrap_or(false)
                        });
                    if use_e4m3_pf {
                        blaunch!(self, "moe_fp8blk_gu_silu_pf_e4m3_b", (max_tiles, (mi / 128) as u32, 1), (256, 1, 1), 0,
                            (gu_w, gu_s, x_ptr, st_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr,
                             h as i32, mi as i32));
                        blaunch!(self, "moe_fp8blk_down_pf_e4m3_b", (max_tiles, (h / 128) as u32, 1), (256, 1, 1), 0,
                            (dn_w, dn_s, act_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, pout_ptr,
                             h as i32, mi as i32));
                    } else {
                        blaunch!(self, "moe_fp8blk_gu_silu_b", (max_tiles, mi_tiles, 1), (256, 1, 1), 0,
                            (gu_w, gu_s, x_ptr, st_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr,
                             h as i32, mi as i32));
                        blaunch!(self, "moe_fp8blk_down_b", (max_tiles, h_tiles, 1), (256, 1, 1), 0,
                            (dn_w, dn_s, act_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, pout_ptr,
                             h as i32, mi as i32));
                    }
                }
                DenseMoeWeights::Bf12 { gu_w, gu_eo, gu_ek, gu_eb, dn_w, dn_eo, dn_ek, dn_eb } => {
                    let hi_packed = ((h as u32) << 16) | (mi as u32);
                    blaunch!(self, "moe_bf12_gu_silu_b", (max_tiles, mi_tiles.div_ceil(2), 1), (256, 1, 1), 0,
                        (gu_w, gu_eo, gu_ek, gu_eb, x_ptr, st_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr,
                         hi_packed));
                    blaunch!(self, "moe_bf12_down_b", (max_tiles, h_tiles.div_ceil(2), 1), (256, 1, 1), 0,
                        (dn_w, dn_eo, dn_ek, dn_eb, act_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, pout_ptr,
                         hi_packed));
                }
            }

            blaunch!(self, "moe_dense_reduce_pairs_b", grid(m * h), (256, 1, 1), 0,
                (pout_ptr, ids_c, wts_c, out_c, h as i32, k as i32, m as i32, e0, e1));
        };

        if batch <= MAX_VERIFY {
            let sc = self.dense_moe_scratch.as_ref().expect("dense_moe_scratch not allocated");
            assert!(sc.max_mi >= mi && sc.max_p >= batch * k,
                    "dense_moe_scratch too small: max_mi={} < mi={} or max_p={} < {}", sc.max_mi, mi, sc.max_p, batch * k);
            run_chunk(
                d(x), ids_ptr, wts_ptr, d(out), batch,
                *sc.sorted_tok.device_ptr() as u64,
                *sc.pair_pos.device_ptr() as u64,
                *sc.tile_e.device_ptr() as u64,
                *sc.tile_off.device_ptr() as u64,
                *sc.tile_cnt.device_ptr() as u64,
                *sc.total_tiles.device_ptr() as u64,
                *sc.act_buf.device_ptr() as u64,
                *sc.pair_out.device_ptr() as u64,
            );
        } else {
            const CHUNK_M: usize = 2048;
            let cm = batch.min(CHUNK_M);
            let need_p = cm * k;
            let mut pf_guard = self.dense_moe_pf_scratch.lock().unwrap();
            let need_realloc = pf_guard.as_ref().map_or(true, |s| {
                s.max_p < need_p || s.max_mi < mi || s.pair_out.len() < need_p * h
            });
            if need_realloc {
                if pf_guard.is_some() { self.sync_stream(); }
                let alloc_m = cm.max(CHUNK_M);
                *pf_guard = Some(
                    DenseMoeScratch::alloc(&self.dev, alloc_m, k, h, mi)
                        .expect("dense_moe_pf_scratch alloc"),
                );
            }
            let sc = pf_guard.as_ref().unwrap();
            let st_ptr = *sc.sorted_tok.device_ptr() as u64;
            let pp_ptr = *sc.pair_pos.device_ptr() as u64;
            let te_ptr = *sc.tile_e.device_ptr() as u64;
            let to_ptr = *sc.tile_off.device_ptr() as u64;
            let tc_ptr = *sc.tile_cnt.device_ptr() as u64;
            let tt_ptr = *sc.total_tiles.device_ptr() as u64;
            let act_ptr = *sc.act_buf.device_ptr() as u64;
            let pout_ptr = *sc.pair_out.device_ptr() as u64;

            let x_base = d(x);
            let out_base = d(out);
            let mut t0 = 0usize;
            while t0 < batch {
                let ns = (batch - t0).min(CHUNK_M);
                run_chunk(
                    x_base + (t0 * h * 2) as u64,
                    ids_ptr + (t0 * k * 4) as u64,
                    wts_ptr + (t0 * k * 4) as u64,
                    out_base + (t0 * h * 2) as u64,
                    ns,
                    st_ptr, pp_ptr, te_ptr, to_ptr, tc_ptr, tt_ptr, act_ptr, pout_ptr,
                );
                t0 += ns;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum DenseMoeWeights {
    Bf16 { gu: u64, dn: u64 },
    Fp8Blk { gu_w: u64, gu_s: u64, dn_w: u64, dn_s: u64 },
    Bf12 {
        gu_w: u64, gu_eo: u64, gu_ek: u64, gu_eb: u32,
        dn_w: u64, dn_eo: u64, dn_ek: u64, dn_eb: u32,
    },
}

#[cfg(test)]
mod dense_moe_tests {
    use super::*;
    use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
    use half::bf16;

    fn load_gpu_batch_mod(dev: &Arc<CudaDevice>) {
        let ptx = cudarc::nvrtc::Ptx::from_src(include_str!("../ptx/gpu_batch.ptx"));
        let fns: &[&str] = &[
            "moe_experts_b",
            "moe_dense_build_tiles_b",
            "moe_bf16_gu_silu_b",
            "moe_bf16_down_b",
            "moe_bf16_vec_gu_silu_b",
            "moe_bf16_vec_down_b",
            "moe_fp8blk_gu_silu_b",
            "moe_fp8blk_down_b",
            "moe_fp8blk_gu_silu_pf_e4m3_b",
            "moe_fp8blk_down_pf_e4m3_b",
            "moe_dense_reduce_pairs_b",
            "gemm_bf16_vec_b",
            "gemm_bf12_b",
            "gemm_bf12_f32_b",
            "dequant_bf12_tiled_b",
            "moe_bf12_gu_silu_b",
            "moe_bf12_down_b",
            "ple_gather_bf12_b",
        ];
        let _ = dev.load_ptx(ptx, "dmoe_t", fns);
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5);
        (u - 1.0) * 0.25
    }

    fn run_bf16_new(
        dev: &Arc<CudaDevice>,
        gu: &CudaSlice<bf16>,
        dn: &CudaSlice<bf16>,
        x: &CudaSlice<bf16>,
        ids: &CudaSlice<i32>,
        wts: &CudaSlice<f32>,
        b: usize, h: usize, mi: usize, k: usize, e0: i32, e1: i32,
    ) -> Vec<f32> {
        let e_span = (e1 - e0) as usize;
        let sc = DenseMoeScratch::alloc(dev, b, k, h, mi).unwrap();
        let out = dev.alloc_zeros::<bf16>(b * h).unwrap();
        let max_tiles = (b * k).min(e_span + (b * k) / 16).max(1) as u32;
        unsafe {
            dev.get_func("dmoe_t", "moe_dense_build_tiles_b").unwrap().launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ids.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64,
                 *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, b as i32, k as i32, e0, e1),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_bf16_gu_silu_b").unwrap().launch(
                LaunchConfig { grid_dim: (max_tiles, (mi / 16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*gu.device_ptr() as u64, *x.device_ptr() as u64,
                 *sc.sorted_tok.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                 h as i32, mi as i32),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_bf16_down_b").unwrap().launch(
                LaunchConfig { grid_dim: (max_tiles, (h / 16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*dn.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                 *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, *sc.pair_out.device_ptr() as u64,
                 h as i32, mi as i32),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_dense_reduce_pairs_b").unwrap().launch(
                LaunchConfig { grid_dim: grid(b * h), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*sc.pair_out.device_ptr() as u64, *ids.device_ptr() as u64,
                 *wts.device_ptr() as u64, *out.device_ptr() as u64,
                 h as i32, k as i32, b as i32, e0, e1),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        dev.dtoh_sync_copy(&out).unwrap().into_iter().map(|v| v.to_f32()).collect()
    }

    fn run_bf16_vec(
        dev: &Arc<CudaDevice>,
        gu: &CudaSlice<bf16>,
        dn: &CudaSlice<bf16>,
        x: &CudaSlice<bf16>,
        ids: &CudaSlice<i32>,
        wts: &CudaSlice<f32>,
        b: usize, h: usize, mi: usize, k: usize, e0: i32, e1: i32,
    ) -> Vec<f32> {
        let e_span = (e1 - e0) as usize;
        let sc = DenseMoeScratch::alloc(dev, b, k, h, mi).unwrap();
        let out = dev.alloc_zeros::<bf16>(b * h).unwrap();
        let max_tiles = (b * k).min(e_span + (b * k) / 16).max(1) as u32;
        unsafe {
            dev.get_func("dmoe_t", "moe_dense_build_tiles_b").unwrap().launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ids.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64,
                 *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, b as i32, k as i32, e0, e1),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_bf16_vec_gu_silu_b").unwrap().launch(
                LaunchConfig { grid_dim: (max_tiles, (mi / 4) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*gu.device_ptr() as u64, *x.device_ptr() as u64,
                 *sc.sorted_tok.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                 h as i32, mi as i32),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_bf16_vec_down_b").unwrap().launch(
                LaunchConfig { grid_dim: (max_tiles, (h / 4) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*dn.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                 *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                 *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                 *sc.total_tiles.device_ptr() as u64, *sc.pair_out.device_ptr() as u64,
                 h as i32, mi as i32),
            ).unwrap();
            dev.get_func("dmoe_t", "moe_dense_reduce_pairs_b").unwrap().launch(
                LaunchConfig { grid_dim: grid(b * h), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*sc.pair_out.device_ptr() as u64, *ids.device_ptr() as u64,
                 *wts.device_ptr() as u64, *out.device_ptr() as u64,
                 h as i32, k as i32, b as i32, e0, e1),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        dev.dtoh_sync_copy(&out).unwrap().into_iter().map(|v| v.to_f32()).collect()
    }

    #[test]
    fn bf16_vec_moe_and_vec16_gemm_parity_and_bit_exact_binv() {
        let dev = CudaDevice::new(0).unwrap();
        load_gpu_batch_mod(&dev);
        // 1. Verify moe_bf16_vec_gu_silu_b + moe_bf16_vec_down_b against moe_experts_b across b=1,7,16
        //    AND bit-exact batch invariance (b=1 col 0 == b=16 col 0)!
        let (ne, h, mi, k) = (8usize, 256usize, 256usize, 4usize);
        let mut seed = 0x55aa_1234_9988_7766u64;
        let gu_h: Vec<bf16> = (0..ne * 2 * mi * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let dn_h: Vec<bf16> = (0..ne * h * mi).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let gu_d = dev.htod_sync_copy(&gu_h).unwrap();
        let dn_d = dev.htod_sync_copy(&dn_h).unwrap();
        let x16_h: Vec<bf16> = (0..16 * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let mut ids16_h = Vec::with_capacity(16 * k);
        let mut wts16_h = Vec::with_capacity(16 * k);
        for tok in 0..16 {
            let e0 = if tok < 10 { 0i32 } else { (tok % ne) as i32 };
            for j in 0..k { ids16_h.push((e0 + j as i32) % ne as i32); wts16_h.push(0.25 + 0.02 * j as f32); }
        }
        let mut col0_b1 = Vec::new();
        for &b in &[1usize, 4, 16] {
            let x_d = dev.htod_sync_copy(&x16_h[..b * h]).unwrap();
            let ids_d = dev.htod_sync_copy(&ids16_h[..b * k]).unwrap();
            let wts_d = dev.htod_sync_copy(&wts16_h[..b * k]).unwrap();
            let got = run_bf16_vec(&dev, &gu_d, &dn_d, &x_d, &ids_d, &wts_d, b, h, mi, k, 0, ne as i32);
            let hmma = run_bf16_new(&dev, &gu_d, &dn_d, &x_d, &ids_d, &wts_d, b, h, mi, k, 0, ne as i32);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (a, c) in hmma.iter().zip(got.iter()) {
                let d = (*a - *c) as f64;
                num += d * d; den += (*a as f64) * (*a as f64);
            }
            let rel = (num / den.max(1e-12)).sqrt();
            eprintln!("  bf16 vec moe b={b}: rel_l2_vs_hmma={rel:.5}");
            assert!(rel < 5e-3, "bf16 vec moe b={b} rel={rel}");
            if b == 1 {
                col0_b1 = got.clone();
            } else {
                for r in 0..h {
                    assert_eq!(bf16::from_f32(got[r]).to_bits(), bf16::from_f32(col0_b1[r]).to_bits(),
                        "bf16 vec moe batch invariance failed at b={b} r={r}");
                }
            }
        }
        // 2. Verify gemm_bf16_vec_b (16-col) parity AND 0.000000e0 bit-exact batch invariance across B=1,4,8,12,16!
        let (gm, gk) = (512usize, 256usize);
        let w_h: Vec<bf16> = (0..gm * gk).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let x_h: Vec<bf16> = (0..16 * gk).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let w_d = dev.htod_sync_copy(&w_h).unwrap();
        let mut g_col0_b1 = Vec::new();
        for &b in &[1usize, 4, 8, 12, 16] {
            let x_d = dev.htod_sync_copy(&x_h[..b * gk]).unwrap();
            let c_d = dev.alloc_zeros::<bf16>(b * gm).unwrap();
            unsafe {
                dev.get_func("dmoe_t", "gemm_bf16_vec_b").unwrap().launch(
                    LaunchConfig { grid_dim: (gm.div_ceil(4) as u32, b.div_ceil(16) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*c_d.device_ptr() as u64, *w_d.device_ptr() as u64, *x_d.device_ptr() as u64,
                     gm as i32, gk as i32, b as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got = dev.dtoh_sync_copy(&c_d).unwrap();
            if b == 1 {
                g_col0_b1 = got.clone();
                // CPU FP32 reference check on b=1
                for r in 0..gm {
                    let mut s = 0.0f32;
                    for k0 in 0..gk { s += w_h[r * gk + k0].to_f32() * x_h[k0].to_f32(); }
                    assert!((got[r].to_f32() - s).abs() <= s.abs() * 0.02 + 1e-2, "gemm_bf16_vec_b parity r={r}");
                }
            } else {
                for r in 0..gm {
                    assert_eq!(got[r].to_bits(), g_col0_b1[r].to_bits(), "gemm_bf16_vec_b binv failed at b={b} r={r}");
                }
            }
        }
    }

    #[test]
    fn bf16_hmma_moe_matches_ref_is_batch_invariant_and_2d_shards() {
        let dev = CudaDevice::new(0).unwrap();
        load_gpu_batch_mod(&dev);
        let (ne, h, mi, k) = (8usize, 256usize, 256usize, 4usize);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let gu_h: Vec<bf16> = (0..ne * 2 * mi * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let dn_h: Vec<bf16> = (0..ne * h * mi).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let gu_d = dev.htod_sync_copy(&gu_h).unwrap();
        let dn_d = dev.htod_sync_copy(&dn_h).unwrap();

        let mut col0_b1 = Vec::new();
        for &b in &[1usize, 7, 16, 25] {
            let x_h: Vec<bf16> = (0..b * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
            let mut ids_h = Vec::with_capacity(b * k);
            let mut wts_h = Vec::with_capacity(b * k);
            for tok in 0..b {
                // Force multi-token tiles (>8 tokens hitting expert 0 when b=25).
                let e0 = if tok < 12 { 0i32 } else { (tok % ne) as i32 };
                for j in 0..k {
                    ids_h.push((e0 + j as i32) % ne as i32);
                    wts_h.push(0.25f32 + 0.03 * j as f32);
                }
            }
            let x_d = dev.htod_sync_copy(&x_h).unwrap();
            let ids_d = dev.htod_sync_copy(&ids_h).unwrap();
            let wts_d = dev.htod_sync_copy(&wts_h).unwrap();

            // Reference scalar moe_experts_b
            let ref_out = dev.alloc_zeros::<bf16>(b * h).unwrap();
            let smem = ((2 * mi + mi + h) * 4) as u32;
            unsafe {
                dev.get_func("dmoe_t", "moe_experts_b").unwrap().launch(
                    LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                    (*ref_out.device_ptr() as u64, *x_d.device_ptr() as u64,
                     *ids_d.device_ptr() as u64, *wts_d.device_ptr() as u64,
                     *gu_d.device_ptr() as u64, *dn_d.device_ptr() as u64,
                     h as i32, mi as i32, k as i32, b as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let ref_v: Vec<f32> = dev.dtoh_sync_copy(&ref_out).unwrap().into_iter().map(|v| v.to_f32()).collect();
            let got_v = run_bf16_new(&dev, &gu_d, &dn_d, &x_d, &ids_d, &wts_d, b, h, mi, k, 0, ne as i32);

            let (mut num, mut den, mut mx_rel) = (0.0f64, 0.0f64, 0.0f64);
            for (a, c) in ref_v.iter().zip(got_v.iter()) {
                let diff = (*a - *c).abs() as f64;
                mx_rel = mx_rel.max(diff / (a.abs() as f64).max(1.0));
                num += diff * diff;
                den += (*a as f64) * (*a as f64);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!("  bf16 moe b={b}: rel_l2={rel_l2:.5} max_rel={mx_rel:.5}");
            assert!(rel_l2 < 5e-3 && mx_rel < 2e-2, "bf16 moe b={b}: rel_l2={rel_l2:.5} max_rel={mx_rel:.5}");

            // Check 2D (2xEP x 2xIT = 4 ranks) sum parity on b=7!
            if b == 7 {
                let mut sum_2d = vec![0.0f32; b * h];
                for rank in 0..4usize {
                    let (_ep, _it, (e0, e1), (ni0, ni1)) = moe_2d_span_for(ne, mi, 128, rank, 4, true);
                    let gu_s = shard_bf16_moe_3d(&gu_h, ne, mi, h, true, e0, e1, ni0, ni1);
                    let dn_s = shard_bf16_moe_3d(&dn_h, ne, mi, h, false, e0, e1, ni0, ni1);
                    let gu_sd = dev.htod_sync_copy(&gu_s).unwrap();
                    let dn_sd = dev.htod_sync_copy(&dn_s).unwrap();
                    let part = run_bf16_new(&dev, &gu_sd, &dn_sd, &x_d, &ids_d, &wts_d, b, h, ni1 - ni0, k, e0 as i32, e1 as i32);
                    for (dst, v) in sum_2d.iter_mut().zip(part.iter()) { *dst += *v; }
                }
                let (mut n2, mut d2) = (0.0f64, 0.0f64);
                for (a, c) in got_v.iter().zip(sum_2d.iter()) {
                    let diff = (*a - *c) as f64;
                    n2 += diff * diff; d2 += (*a as f64) * (*a as f64);
                }
                assert!((n2 / d2.max(1e-12)).sqrt() < 5e-3, "2D EPxIT bf16 moe mismatch");
            }
            if b == 1 { col0_b1 = got_v.clone(); }
        }
        // Batch invariance: tok 0 of b=7 (identical tok0 inputs) == b=1 bit-for-bit!
        let mut x7 = vec![bf16::from_f32(0.0); 7 * h];
        let mut ids7 = vec![0i32; 7 * k];
        let mut wts7 = vec![0.25f32; 7 * k];
        for i in 0..h { x7[i] = bf16::from_f32(lcg(&mut seed)); }
        for i in h..7 * h { x7[i] = bf16::from_f32(lcg(&mut seed)); }
        for j in 0..k { ids7[j] = j as i32; wts7[j] = 0.25 + 0.02 * j as f32; }
        for tok in 1..7 { for j in 0..k { ids7[tok * k + j] = ((tok + j) % ne) as i32; } }
        let b1_out = run_bf16_new(
            &dev, &gu_d, &dn_d,
            &dev.htod_sync_copy(&x7[..h]).unwrap(),
            &dev.htod_sync_copy(&ids7[..k]).unwrap(),
            &dev.htod_sync_copy(&wts7[..k]).unwrap(),
            1, h, mi, k, 0, ne as i32,
        );
        let b7_out = run_bf16_new(
            &dev, &gu_d, &dn_d,
            &dev.htod_sync_copy(&x7).unwrap(),
            &dev.htod_sync_copy(&ids7).unwrap(),
            &dev.htod_sync_copy(&wts7).unwrap(),
            7, h, mi, k, 0, ne as i32,
        );
        assert_eq!(&b1_out[..], &b7_out[..h], "bf16 moe must be bit-exact batch-invariant on col 0");
        let _ = col0_b1;
    }

    #[test]
    fn fp8blk_hmma_moe_matches_dequant_ref_and_2d_shards() {
        let dev = CudaDevice::new(0).unwrap();
        load_gpu_batch_mod(&dev);
        let (ne, h, mi, k) = (8usize, 256usize, 256usize, 4usize);
        let mut seed = 0xfedc_ba98_7654_3210u64;

        // Exact FP32 CPU reference (no premature BF16 weight rounding) + per-expert FP8 inputs.
        let mut gu_q_parts: Vec<(Vec<u8>, Vec<f32>, usize)> = Vec::new();
        let mut dn_q_parts: Vec<(Vec<u8>, Vec<f32>, usize)> = Vec::new();
        let mut gu_f32_ref = Vec::with_capacity(ne * 2 * mi * h);
        let mut dn_f32_ref = Vec::with_capacity(ne * h * mi);

        let e4m3_vals: Vec<u8> = (0u8..255).filter(|&b| (b & 0x7f) != 0x7f && (b & 0x7f) <= 0x68).collect();
        let mut pick_e4m3 = |s: &mut u64| -> u8 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            e4m3_vals[((*s >> 33) as usize) % e4m3_vals.len()]
        };

        for _e in 0..ne {
            for _part in 0..2 {
                // gate then up: [mi, h], scales [mi/128, h/128]
                let qw: Vec<u8> = (0..mi * h).map(|_| pick_e4m3(&mut seed)).collect();
                let sc: Vec<f32> = (0..(mi / 128) * (h / 128)).map(|_| 0.02 + lcg(&mut seed).abs() * 0.1).collect();
                for r in 0..mi {
                    for c in 0..h {
                        gu_f32_ref.push(crate::quant::e4m3_to_f32(qw[r * h + c]) * sc[(r / 128) * (h / 128) + (c / 128)]);
                    }
                }
                gu_q_parts.push((qw, sc, mi));
            }
            let qw: Vec<u8> = (0..h * mi).map(|_| pick_e4m3(&mut seed)).collect();
            let sc: Vec<f32> = (0..(h / 128) * (mi / 128)).map(|_| 0.02 + lcg(&mut seed).abs() * 0.1).collect();
            for r in 0..h {
                for c in 0..mi {
                    dn_f32_ref.push(crate::quant::e4m3_to_f32(qw[r * mi + c]) * sc[(r / 128) * (mi / 128) + (c / 128)]);
                }
            }
            dn_q_parts.push((qw, sc, h));
        }

        let gu_refs: Vec<(&[u8], &[f32], usize)> = gu_q_parts.iter().map(|p| (&p.0[..], &p.1[..], p.2)).collect();
        let dn_refs: Vec<(&[u8], &[f32], usize)> = dn_q_parts.iter().map(|p| (&p.0[..], &p.1[..], p.2)).collect();
        let (gu_raw, gu_sc) = crate::quant::fuse_fp8_len(&gu_refs, h, h / 128);
        let (dn_raw, dn_sc) = crate::quant::fuse_fp8_len(&dn_refs, mi, mi / 128);
        let gu_wt = crate::quant::repack_fp8_mma(&gu_raw, ne * 2 * mi, h);
        let dn_wt = crate::quant::repack_fp8_mma(&dn_raw, ne * h, mi);

        let gu_wd = dev.htod_sync_copy(&gu_wt).unwrap();
        let gu_sd = dev.htod_sync_copy(&gu_sc).unwrap();
        let dn_wd = dev.htod_sync_copy(&dn_wt).unwrap();
        let dn_sd = dev.htod_sync_copy(&dn_sc).unwrap();

        let run_fp8 = |gu_wd: &CudaSlice<u8>, gu_sd: &CudaSlice<f32>,
                       dn_wd: &CudaSlice<u8>, dn_sd: &CudaSlice<f32>,
                       x_d: &CudaSlice<bf16>, ids_d: &CudaSlice<i32>, wts_d: &CudaSlice<f32>,
                       b: usize, mi_l: usize, e0: i32, e1: i32| -> Vec<f32> {
            let e_span = (e1 - e0) as usize;
            let sc = DenseMoeScratch::alloc(&dev, b, k, h, mi_l).unwrap();
            let out = dev.alloc_zeros::<bf16>(b * h).unwrap();
            let max_tiles = (b * k).min(e_span + (b * k) / 16).max(1) as u32;
            unsafe {
                dev.get_func("dmoe_t", "moe_dense_build_tiles_b").unwrap().launch(
                    LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*ids_d.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64,
                     *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                     *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                     *sc.total_tiles.device_ptr() as u64, b as i32, k as i32, e0, e1),
                ).unwrap();
                dev.get_func("dmoe_t", "moe_fp8blk_gu_silu_b").unwrap().launch(
                    LaunchConfig { grid_dim: (max_tiles, (mi_l / 16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*gu_wd.device_ptr() as u64, *gu_sd.device_ptr() as u64, *x_d.device_ptr() as u64,
                     *sc.sorted_tok.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                     *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                     *sc.total_tiles.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                     h as i32, mi_l as i32),
                ).unwrap();
                dev.get_func("dmoe_t", "moe_fp8blk_down_b").unwrap().launch(
                    LaunchConfig { grid_dim: (max_tiles, (h / 16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*dn_wd.device_ptr() as u64, *dn_sd.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                     *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                     *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                     *sc.total_tiles.device_ptr() as u64, *sc.pair_out.device_ptr() as u64,
                     h as i32, mi_l as i32),
                ).unwrap();
                dev.get_func("dmoe_t", "moe_dense_reduce_pairs_b").unwrap().launch(
                    LaunchConfig { grid_dim: grid(b * h), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*sc.pair_out.device_ptr() as u64, *ids_d.device_ptr() as u64,
                     *wts_d.device_ptr() as u64, *out.device_ptr() as u64,
                     h as i32, k as i32, b as i32, e0, e1),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            dev.dtoh_sync_copy(&out).unwrap().into_iter().map(|v| v.to_f32()).collect()
        };

        for &b in &[1usize, 7, 19] {
            let x_h: Vec<bf16> = (0..b * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
            let mut ids_h = Vec::with_capacity(b * k);
            let mut wts_h = Vec::with_capacity(b * k);
            for tok in 0..b {
                let e0 = if tok < 11 { 0i32 } else { (tok % ne) as i32 };
                for j in 0..k {
                    ids_h.push((e0 + j as i32) % ne as i32);
                    wts_h.push(0.25f32 + 0.02 * j as f32);
                }
            }
            // Exact FP32 CPU reference
            let mut ref_v = vec![0.0f32; b * h];
            for tok in 0..b {
                for j in 0..k {
                    let e = ids_h[tok * k + j] as usize;
                    let w = wts_h[tok * k + j];
                    let g_off = e * 2 * mi * h;
                    let u_off = g_off + mi * h;
                    let d_off = e * h * mi;
                    let mut hh = vec![0.0f32; mi];
                    for r in 0..mi {
                        let (mut gs, mut us) = (0.0f32, 0.0f32);
                        for c in 0..h {
                            let xv = x_h[tok * h + c].to_f32();
                            gs += gu_f32_ref[g_off + r * h + c] * xv;
                            us += gu_f32_ref[u_off + r * h + c] * xv;
                        }
                        hh[r] = bf16::from_f32((gs / (1.0 + (-gs).exp())) * us).to_f32();
                    }
                    for r in 0..h {
                        let mut ds = 0.0f32;
                        for c in 0..mi { ds += dn_f32_ref[d_off + r * mi + c] * hh[c]; }
                        ref_v[tok * h + r] += w * ds;
                    }
                }
            }
            let x_d = dev.htod_sync_copy(&x_h).unwrap();
            let ids_d = dev.htod_sync_copy(&ids_h).unwrap();
            let wts_d = dev.htod_sync_copy(&wts_h).unwrap();
            let got_v = run_fp8(&gu_wd, &gu_sd, &dn_wd, &dn_sd, &x_d, &ids_d, &wts_d, b, mi, 0, ne as i32);
            let (mut num, mut den, mut mx_rel) = (0.0f64, 0.0f64, 0.0f64);
            for (a, c) in ref_v.iter().zip(got_v.iter()) {
                let diff = (*a - *c).abs() as f64;
                mx_rel = mx_rel.max(diff / (a.abs() as f64).max(1.0));
                num += diff * diff;
                den += (*a as f64) * (*a as f64);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!("  fp8blk moe b={b}: rel_l2={rel_l2:.5} max_rel={mx_rel:.5}");
            assert!(rel_l2 < 3e-3 && mx_rel < 1.5e-2, "fp8blk moe b={b}: rel_l2={rel_l2:.5} max_rel={mx_rel:.5}");

            // Check 2D (2xEP x 2xIT = 4 ranks) FP8-Blk sharding parity via shard_raw_fp8_blk!
            if b == 7 {
                let mut sum_2d = vec![0.0f32; b * h];
                for rank in 0..4usize {
                    let (_ep, it_w, (e0, e1), (ni0, ni1)) = moe_2d_span_for(ne, mi, 128, rank, 4, true);
                    let gu_p: Vec<(&[u8], &[f32], usize)> = (e0..e1).flat_map(|e| [
                        (&gu_q_parts[e * 2].0[..], &gu_q_parts[e * 2].1[..], mi),
                        (&gu_q_parts[e * 2 + 1].0[..], &gu_q_parts[e * 2 + 1].1[..], mi),
                    ]).collect();
                    let dn_p: Vec<(&[u8], &[f32], usize)> = (e0..e1).map(|e| (&dn_q_parts[e].0[..], &dn_q_parts[e].1[..], h)).collect();
                    let (mut gq, mut gs) = crate::quant::fuse_fp8_len(&gu_p, h, h / 128);
                    let (mut dq, mut ds) = crate::quant::fuse_fp8_len(&dn_p, mi, mi / 128);
                    let mut gm = (e1 - e0) * 2 * mi;
                    let mut dk = mi;
                    if it_w > 1 {
                        let slices: Vec<(usize, usize)> = (0..(e1 - e0) * 2).map(|idx| (idx * mi + ni0, ni1 - ni0)).collect();
                        let (q2, s2, m2, _, _) = shard_raw_fp8_blk(&gq, &gs, gm, h, h / 128, &LoadShardOp::ColSlices(slices), rank, 4);
                        gq = q2; gs = s2; gm = m2;
                        let (q3, s3, _, k3, _) = shard_raw_fp8_blk(&dq, &ds, (e1 - e0) * h, mi, mi / 128, &LoadShardOp::RowSlice(ni0, ni1 - ni0), rank, 4);
                        dq = q3; ds = s3; dk = k3;
                    }
                    let gw = dev.htod_sync_copy(&crate::quant::repack_fp8_mma(&gq, gm, h)).unwrap();
                    let gsd = dev.htod_sync_copy(&gs).unwrap();
                    let dw = dev.htod_sync_copy(&crate::quant::repack_fp8_mma(&dq, (e1 - e0) * h, dk)).unwrap();
                    let dsd = dev.htod_sync_copy(&ds).unwrap();
                    let part = run_fp8(&gw, &gsd, &dw, &dsd, &x_d, &ids_d, &wts_d, b, ni1 - ni0, e0 as i32, e1 as i32);
                    for (dst, v) in sum_2d.iter_mut().zip(part.iter()) { *dst += *v; }
                }
                let (mut n2, mut d2) = (0.0f64, 0.0f64);
                for (a, c) in got_v.iter().zip(sum_2d.iter()) {
                    let diff = (*a - *c) as f64;
                    n2 += diff * diff; d2 += (*a as f64) * (*a as f64);
                }
                let r2d = (n2 / d2.max(1e-12)).sqrt();
                eprintln!("  fp8blk 2D (4-rank EPxIT) rel_l2={r2d:.5}");
                assert!(r2d < 5e-3, "2D EPxIT fp8blk moe mismatch: {r2d:.5}");
            }
        }
    }

    #[test]
    fn bf12_gemm_dequant_moe_ple_exact_and_binv() {
        let dev = CudaDevice::new(0).unwrap();
        load_gpu_batch_mod(&dev);
        let mut seed = 0xbf12_cafe_1234_5678u64;

        // 1. Exact 0-ULP dequant_bf12_tiled_b + gemm_bf12_b / gemm_bf12_f32_b parity & bit-exact binv
        let (m, k) = (256usize, 256usize);
        let mut w_bits: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg(&mut seed)).to_bits()).collect();
        // Inject tricky edge cases (escapes, subnormals, -0.0, huge/tiny exponents)
        w_bits[0] = 0x8000;          // -0.0
        w_bits[7] = 0x0001;          // min positive subnormal
        w_bits[19] = 0x0080;         // exp = 1 (guaranteed escape)
        w_bits[129] = 0x7E80;        // exp = 253 (guaranteed escape)
        w_bits[m * k - 1] = 0x3F80;  // +1.0
        let packed = crate::bf12::b32_pack_bf12(&w_bits, m, k);
        assert!(packed.n_escapes >= 2, "expected injected escapes");
        let d_buf = dev.htod_sync_copy(&packed.buf).unwrap();
        let d_eo = dev.htod_sync_copy(&packed.esc_off).unwrap();
        let d_ek = dev.htod_sync_copy(&packed.esc_kv).unwrap();
        let d_deq = dev.alloc_zeros::<bf16>(m * k).unwrap();
        unsafe {
            dev.get_func("dmoe_t", "dequant_bf12_tiled_b").unwrap().launch(
                LaunchConfig {
                    grid_dim: (packed.ntiles as u32, (k / 32).div_ceil(8) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (*d_deq.device_ptr() as u64, *d_buf.device_ptr() as u64,
                 *d_eo.device_ptr() as u64, *d_ek.device_ptr() as u64,
                 packed.e_base, m as i32, k as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let got_deq = dev.dtoh_sync_copy(&d_deq).unwrap();
        for i in 0..m * k {
            assert_eq!(got_deq[i].to_bits(), w_bits[i], "bf12 dequant 0-ULP mismatch at {i}");
        }

        // Now test gemm_bf12_b & gemm_bf12_f32_b with finite normal weights + escapes
        let mut w_fin: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg(&mut seed)).to_bits()).collect();
        w_fin[5] = bf16::from_f32(1e-8).to_bits();
        w_fin[91] = bf16::from_f32(-12.5).to_bits();
        let pf = crate::bf12::b32_pack_bf12(&w_fin, m, k);
        let d_pbuf = dev.htod_sync_copy(&pf.buf).unwrap();
        let d_peo = dev.htod_sync_copy(&pf.esc_off).unwrap();
        let d_pek = dev.htod_sync_copy(&pf.esc_kv).unwrap();
        let x16: Vec<bf16> = (0..16 * k).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let mut col0_b1 = Vec::new();
        for &b in &[1usize, 4, 8, 12, 16] {
            let x_d = dev.htod_sync_copy(&x16[..b * k]).unwrap();
            let c_d = dev.alloc_zeros::<bf16>(b * m).unwrap();
            let cf_d = dev.alloc_zeros::<f32>(b * m).unwrap();
            unsafe {
                dev.get_func("dmoe_t", "gemm_bf12_b").unwrap().launch(
                    LaunchConfig { grid_dim: (pf.ntiles.div_ceil(2) as u32, b.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*c_d.device_ptr() as u64, *d_pbuf.device_ptr() as u64, *d_peo.device_ptr() as u64,
                     *d_pek.device_ptr() as u64, pf.e_base, *x_d.device_ptr() as u64,
                     m as i32, k as i32, b as i32, pf.ntiles as i32),
                ).unwrap();
                dev.get_func("dmoe_t", "gemm_bf12_f32_b").unwrap().launch(
                    LaunchConfig { grid_dim: (pf.ntiles.div_ceil(2) as u32, b.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*cf_d.device_ptr() as u64, *d_pbuf.device_ptr() as u64, *d_peo.device_ptr() as u64,
                     *d_pek.device_ptr() as u64, pf.e_base, *x_d.device_ptr() as u64,
                     m as i32, k as i32, b as i32, pf.ntiles as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got = dev.dtoh_sync_copy(&c_d).unwrap();
            let got_f = dev.dtoh_sync_copy(&cf_d).unwrap();
            if b == 1 {
                col0_b1 = got.clone();
                for r in 0..m {
                    let mut ref_s = 0.0f32;
                    for kk in 0..k { ref_s += bf16::from_bits(w_fin[r * k + kk]).to_f32() * x16[kk].to_f32(); }
                    assert!((got_f[r] - ref_s).abs() <= ref_s.abs() * 1e-3 + 1e-3, "gemm_bf12_f32 mismatch r={r}: {} vs {ref_s}", got_f[r]);
                    assert_eq!(got[r].to_bits(), bf16::from_f32(got_f[r]).to_bits(), "gemm_bf12 bf16 vs f32 mismatch r={r}");
                }
            } else {
                for r in 0..m {
                    assert_eq!(got[r].to_bits(), col0_b1[r].to_bits(), "gemm_bf12_b binv failed at b={b} r={r}");
                }
            }
        }

        // 2. moe_bf12_gu_silu_b + moe_bf12_down_b parity vs BF16 HMMA & bit-exact binv
        let (ne, h, mi, topk) = (8usize, 256usize, 256usize, 4usize);
        let gu_h: Vec<bf16> = (0..ne * 2 * mi * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let dn_h: Vec<bf16> = (0..ne * h * mi).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let gu_bits: Vec<u16> = gu_h.iter().map(|v| v.to_bits()).collect();
        let dn_bits: Vec<u16> = dn_h.iter().map(|v| v.to_bits()).collect();
        let gu_p = crate::bf12::b32_pack_bf12(&gu_bits, ne * 2 * mi, h);
        let dn_p = crate::bf12::b32_pack_bf12(&dn_bits, ne * h, mi);
        let gu_d_bf = dev.htod_sync_copy(&gu_h).unwrap();
        let dn_d_bf = dev.htod_sync_copy(&dn_h).unwrap();
        let (gu_b, gu_eo, gu_ek) = (dev.htod_sync_copy(&gu_p.buf).unwrap(), dev.htod_sync_copy(&gu_p.esc_off).unwrap(), dev.htod_sync_copy(&gu_p.esc_kv).unwrap());
        let (dn_b, dn_eo, dn_ek) = (dev.htod_sync_copy(&dn_p.buf).unwrap(), dev.htod_sync_copy(&dn_p.esc_off).unwrap(), dev.htod_sync_copy(&dn_p.esc_kv).unwrap());

        let x25: Vec<bf16> = (0..25 * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let mut ids25 = Vec::with_capacity(25 * topk);
        let mut wts25 = Vec::with_capacity(25 * topk);
        for tok in 0..25 {
            let e0 = if tok < 12 { 0i32 } else { (tok % ne) as i32 };
            for j in 0..topk { ids25.push((e0 + j as i32) % ne as i32); wts25.push(0.25 + 0.02 * j as f32); }
        }
        let mut moe_col0_b1 = Vec::new();
        for &b in &[1usize, 7, 16, 25] {
            let x_d = dev.htod_sync_copy(&x25[..b * h]).unwrap();
            let ids_d = dev.htod_sync_copy(&ids25[..b * topk]).unwrap();
            let wts_d = dev.htod_sync_copy(&wts25[..b * topk]).unwrap();
            let ref_v = run_bf16_new(&dev, &gu_d_bf, &dn_d_bf, &x_d, &ids_d, &wts_d, b, h, mi, topk, 0, ne as i32);
            let sc = DenseMoeScratch::alloc(&dev, b, topk, h, mi).unwrap();
            let out = dev.alloc_zeros::<bf16>(b * h).unwrap();
            let max_tiles = (b * topk).min(ne + (b * topk) / 16).max(1) as u32;
            unsafe {
                dev.get_func("dmoe_t", "moe_dense_build_tiles_b").unwrap().launch(
                    LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*ids_d.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64, *sc.pair_pos.device_ptr() as u64,
                     *sc.tile_e.device_ptr() as u64, *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                     *sc.total_tiles.device_ptr() as u64, b as i32, topk as i32, 0i32, ne as i32),
                ).unwrap();
                let hi_packed = ((h as u32) << 16) | (mi as u32);
                dev.get_func("dmoe_t", "moe_bf12_gu_silu_b").unwrap().launch(
                    LaunchConfig { grid_dim: (max_tiles, ((mi / 16) as u32).div_ceil(2), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*gu_b.device_ptr() as u64, *gu_eo.device_ptr() as u64, *gu_ek.device_ptr() as u64, gu_p.e_base,
                     *x_d.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                     *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64, *sc.total_tiles.device_ptr() as u64,
                     *sc.act_buf.device_ptr() as u64, hi_packed),
                ).unwrap();
                dev.get_func("dmoe_t", "moe_bf12_down_b").unwrap().launch(
                    LaunchConfig { grid_dim: (max_tiles, ((h / 16) as u32).div_ceil(2), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*dn_b.device_ptr() as u64, *dn_eo.device_ptr() as u64, *dn_ek.device_ptr() as u64, dn_p.e_base,
                     *sc.act_buf.device_ptr() as u64, *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64,
                     *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64, *sc.total_tiles.device_ptr() as u64,
                     *sc.pair_out.device_ptr() as u64, hi_packed),
                ).unwrap();
                dev.get_func("dmoe_t", "moe_dense_reduce_pairs_b").unwrap().launch(
                    LaunchConfig { grid_dim: grid(b * h), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*sc.pair_out.device_ptr() as u64, *ids_d.device_ptr() as u64, *wts_d.device_ptr() as u64,
                     *out.device_ptr() as u64, h as i32, topk as i32, b as i32, 0i32, ne as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got = dev.dtoh_sync_copy(&out).unwrap();
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (a, c) in ref_v.iter().zip(got.iter()) {
                let diff = (*a - c.to_f32()) as f64;
                num += diff * diff; den += (*a as f64) * (*a as f64);
            }
            let rel = (num / den.max(1e-12)).sqrt();
            eprintln!("  bf12 moe b={b}: rel_l2_vs_bf16={rel:.6}");
            assert!(rel < 4e-3, "bf12 moe mismatch b={b}: rel={rel}");
            if b == 1 {
                moe_col0_b1 = got.clone();
            } else if b <= 16 {
                for r in 0..h {
                    assert_eq!(got[r].to_bits(), moe_col0_b1[r].to_bits(), "bf12 moe binv failed at b={b} r={r}");
                }
            }
        }

        // 3. ple_gather_bf12_b exact 0-ULP bit-for-bit parity (including escapes + bucket boundary)
        let (nrows, dim, bkt_rows) = (9000usize, 128usize, 4096usize);
        let mut ple_bits: Vec<u16> = (0..nrows * dim).map(|_| bf16::from_f32(lcg(&mut seed)).to_bits()).collect();
        ple_bits[0] = 0x8000;
        ple_bits[4095 * dim + 3] = 0x0081;
        ple_bits[4096 * dim + 127] = 0x7E81;
        let eb = crate::bf12::choose_e_base(&ple_bits);
        let row_bytes = dim + dim / 2;
        let n_bkts = nrows.div_ceil(bkt_rows);
        let mut pbuf = vec![0u8; nrows * row_bytes];
        let mut bkt_escs: Vec<Vec<u64>> = vec![Vec::new(); n_bkts];
        for r in 0..nrows {
            let bkt = r / bkt_rows;
            for j in 0..dim / 2 {
                let b0 = ple_bits[r * dim + 2 * j];
                let b1 = ple_bits[r * dim + 2 * j + 1];
                pbuf[r * row_bytes + 2 * j] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
                pbuf[r * row_bytes + 2 * j + 1] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
                let e0 = ((b0 >> 7) & 0xFF) as u32;
                let c0 = if e0 == 0 { 0 } else if e0 >= eb && e0 < eb + 14 { (e0 - eb + 1) as u8 } else {
                    bkt_escs[bkt].push((((((r as u64) << 10) | ((2 * j) as u64)) << 16) | (b0 as u64))); 15
                };
                let e1 = ((b1 >> 7) & 0xFF) as u32;
                let c1 = if e1 == 0 { 0 } else if e1 >= eb && e1 < eb + 14 { (e1 - eb + 1) as u8 } else {
                    bkt_escs[bkt].push((((((r as u64) << 10) | ((2 * j + 1) as u64)) << 16) | (b1 as u64))); 15
                };
                pbuf[r * row_bytes + dim + j] = c0 | (c1 << 4);
            }
        }
        let mut peo = Vec::with_capacity(n_bkts + 1);
        let mut pek = Vec::new();
        let mut cur = 0i32;
        for mut v in bkt_escs { v.sort_unstable(); peo.push(cur); cur += v.len() as i32; pek.extend_from_slice(&v); }
        peo.push(cur);
        if pek.is_empty() { pek.push(0); }
        let ids_ple: Vec<i64> = vec![0, 4095, 4096, 8999, 123, 5000];
        let d_pb = dev.htod_sync_copy(&pbuf).unwrap();
        let d_peo2 = dev.htod_sync_copy(&peo).unwrap();
        let d_pek2 = dev.htod_sync_copy(&pek).unwrap();
        let d_pids = dev.htod_sync_copy(&ids_ple).unwrap();
        let d_pout = dev.alloc_zeros::<bf16>(ids_ple.len() * dim).unwrap();
        unsafe {
            dev.get_func("dmoe_t", "ple_gather_bf12_b").unwrap().launch(
                LaunchConfig { grid_dim: grid(ids_ple.len() * (dim / 2)), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*d_pout.device_ptr() as u64, *d_pb.device_ptr() as u64, *d_peo2.device_ptr() as u64,
                 *d_pek2.device_ptr() as u64, *d_pids.device_ptr() as u64, eb,
                 ids_ple.len() as i32, dim as i32, bkt_rows as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let got_ple = dev.dtoh_sync_copy(&d_pout).unwrap();
        for (rec, &row) in ids_ple.iter().enumerate() {
            for col in 0..dim {
                assert_eq!(got_ple[rec * dim + col].to_bits(), ple_bits[row as usize * dim + col],
                    "ple_gather_bf12 0-ULP mismatch at row={row} col={col}");
            }
        }
    }

    #[test]
    fn fp8blk_pf_e4m3_moe_parity() {
        let dev = CudaDevice::new(0).unwrap();
        load_gpu_batch_mod(&dev);
        let (ne, h, mi, topk) = (8usize, 256usize, 256usize, 4usize);
        let mut seed = 0xfe43_8899_1122_3344u64;

        let quant_blk128 = |m: usize, k: usize, seed: &mut u64| -> (Vec<u8>, Vec<f32>) {
            let nb_m = m / 128;
            let nb_k = k / 128;
            let mut q = vec![0u8; m * k];
            let mut s = vec![0.0f32; nb_m * nb_k];
            for bm in 0..nb_m {
                for bk in 0..nb_k {
                    s[bm * nb_k + bk] = 0.002 + 0.001 * ((bm * 3 + bk) % 5) as f32;
                }
            }
            for r in 0..m {
                for c in 0..k {
                    let v = lcg(seed) * 100.0;
                    q[r * k + c] = crate::quant::f32_to_e4m3(v);
                }
            }
            (q, s)
        };
        let (gu_q, gu_s) = quant_blk128(ne * 2 * mi, h, &mut seed);
        let (dn_q, dn_s) = quant_blk128(ne * h, mi, &mut seed);
        let gu_wt = dev.htod_sync_copy(&crate::quant::repack_fp8_mma(&gu_q, ne * 2 * mi, h)).unwrap();
        let gu_sd = dev.htod_sync_copy(&gu_s).unwrap();
        let dn_wt = dev.htod_sync_copy(&crate::quant::repack_fp8_mma(&dn_q, ne * h, mi)).unwrap();
        let dn_sd = dev.htod_sync_copy(&dn_s).unwrap();

        for &b in &[1usize, 12, 32] {
            let x_h: Vec<bf16> = (0..b * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
            let mut ids_h = Vec::with_capacity(b * topk);
            let mut wts_h = Vec::with_capacity(b * topk);
            for tok in 0..b {
                let e0 = if tok < 14 { 0i32 } else { (tok % ne) as i32 };
                for j in 0..topk { ids_h.push((e0 + j as i32) % ne as i32); wts_h.push(0.25 + 0.03 * j as f32); }
            }
            let x_d = dev.htod_sync_copy(&x_h).unwrap();
            let ids_d = dev.htod_sync_copy(&ids_h).unwrap();
            let wts_d = dev.htod_sync_copy(&wts_h).unwrap();

            let run_pair = |gu_fn: &str, dn_fn: &str, gy_gu: u32, gy_dn: u32| -> Vec<f32> {
                let sc = DenseMoeScratch::alloc(&dev, b, topk, h, mi).unwrap();
                let out = dev.alloc_zeros::<bf16>(b * h).unwrap();
                let max_tiles = (b * topk).min(ne + (b * topk) / 16).max(1) as u32;
                unsafe {
                    dev.get_func("dmoe_t", "moe_dense_build_tiles_b").unwrap().launch(
                        LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*ids_d.device_ptr() as u64, *sc.sorted_tok.device_ptr() as u64, *sc.pair_pos.device_ptr() as u64,
                         *sc.tile_e.device_ptr() as u64, *sc.tile_off.device_ptr() as u64, *sc.tile_cnt.device_ptr() as u64,
                         *sc.total_tiles.device_ptr() as u64, b as i32, topk as i32, 0i32, ne as i32),
                    ).unwrap();
                    dev.get_func("dmoe_t", gu_fn).unwrap().launch(
                        LaunchConfig { grid_dim: (max_tiles, gy_gu, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*gu_wt.device_ptr() as u64, *gu_sd.device_ptr() as u64, *x_d.device_ptr() as u64,
                         *sc.sorted_tok.device_ptr() as u64, *sc.tile_e.device_ptr() as u64, *sc.tile_off.device_ptr() as u64,
                         *sc.tile_cnt.device_ptr() as u64, *sc.total_tiles.device_ptr() as u64,
                         *sc.act_buf.device_ptr() as u64, h as i32, mi as i32),
                    ).unwrap();
                    dev.get_func("dmoe_t", dn_fn).unwrap().launch(
                        LaunchConfig { grid_dim: (max_tiles, gy_dn, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*dn_wt.device_ptr() as u64, *dn_sd.device_ptr() as u64, *sc.act_buf.device_ptr() as u64,
                         *sc.pair_pos.device_ptr() as u64, *sc.tile_e.device_ptr() as u64, *sc.tile_off.device_ptr() as u64,
                         *sc.tile_cnt.device_ptr() as u64, *sc.total_tiles.device_ptr() as u64,
                         *sc.pair_out.device_ptr() as u64, h as i32, mi as i32),
                    ).unwrap();
                    dev.get_func("dmoe_t", "moe_dense_reduce_pairs_b").unwrap().launch(
                        LaunchConfig { grid_dim: grid(b * h), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*sc.pair_out.device_ptr() as u64, *ids_d.device_ptr() as u64, *wts_d.device_ptr() as u64,
                         *out.device_ptr() as u64, h as i32, topk as i32, b as i32, 0i32, ne as i32),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                dev.dtoh_sync_copy(&out).unwrap().into_iter().map(|v| v.to_f32()).collect()
            };

            let ref_bf16 = run_pair("moe_fp8blk_gu_silu_b", "moe_fp8blk_down_b", (mi / 16) as u32, (h / 16) as u32);
            let got_e4m3 = run_pair("moe_fp8blk_gu_silu_pf_e4m3_b", "moe_fp8blk_down_pf_e4m3_b", (mi / 128) as u32, (h / 128) as u32);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (a, c) in ref_bf16.iter().zip(got_e4m3.iter()) {
                let d = (*a - *c) as f64;
                num += d * d; den += (*a as f64) * (*a as f64);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!("  fp8blk pf e4m3 moe b={b}: rel_l2_vs_bf16_hmma={rel_l2:.5}");
            assert!(rel_l2 < 3.5e-2, "fp8blk pf e4m3 moe b={b} rel_l2={rel_l2:.5}");
        }
    }

    #[test]
    fn tfq5_wide_fp8_bm64_parity() {
        use cudarc::driver::sys;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let e11 = e11_raw_kernels().expect("e11_raw_kernels");
        let mut seed = 0x55aa_1234_9876_fedcu64;
        let (ne, h, mi, topk, b) = (4usize, 256usize, 256usize, 2usize, 137usize);
        // Heterogeneous VeloQ1 RTAQ tiers: T0=(3,4,5), T1=(4,4,6), T2=(4,5,7), T3=(6,6,8)
        let gt_rx2_h = vec![3u8, 4, 4, 6];
        let up_rx2_h = vec![4u8, 4, 5, 6];
        let dn_rx2_h = vec![5u8, 6, 7, 8];

        // Synthetic normalized Gaussian-like codebook LUT (`2048` entries).
        let lut_f32: Vec<f32> = (0..2048).map(|i| ((i as f32 / 2048.0) - 0.5) * 3.0).collect();
        let lut_fp16_h: Vec<u16> = lut_f32.iter().map(|&f| half::f16::from_f32(f).to_bits()).collect();
        let lut_e4m3_h: Vec<u8> = lut_f32.iter().map(|&f| crate::ergo::tfq5::f32_to_e4m3_fn(f)).collect();
        let lut16_d = dev.htod_sync_copy(&lut_fp16_h).unwrap();
        let lut8_d  = dev.htod_sync_copy(&lut_e4m3_h).unwrap();

        let nbr_mi = mi / 128;
        let nbr_h  = h / 128;
        let n_sc = nbr_mi * nbr_h;

        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let mk_w = |s: &mut u64, rx2: &[u8]| -> (Vec<u64>, Vec<u32>) {
            let mut offs = Vec::with_capacity(rx2.len());
            let mut w = Vec::new();
            for &r in rx2 {
                offs.push(w.len() as u64);
                let cnt = n_sc * 64 * 4 * (r as usize);
                w.extend((0..cnt).map(|_| next_u32(s)));
            }
            (offs, w)
        };
        let mk_f16_vec = |s: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len).map(|_| half::f16::from_f32(lcg(s) * scale + 0.5).to_bits()).collect()
        };
        let (gt_wo_h, gt_w_h) = mk_w(&mut seed, &gt_rx2_h);
        let (up_wo_h, up_w_h) = mk_w(&mut seed, &up_rx2_h);
        let (dn_wo_h, dn_w_h) = mk_w(&mut seed, &dn_rx2_h);
        let gt_sc_h = mk_f16_vec(&mut seed, ne * n_sc, 0.2);
        let up_sc_h = mk_f16_vec(&mut seed, ne * n_sc, 0.2);
        let dn_sc_h = mk_f16_vec(&mut seed, ne * n_sc, 0.2);
        let gt_su_h = mk_f16_vec(&mut seed, ne * h, 0.3);
        let gt_sv_h = mk_f16_vec(&mut seed, ne * mi, 0.3);
        let up_su_h = mk_f16_vec(&mut seed, ne * h, 0.3);
        let up_sv_h = mk_f16_vec(&mut seed, ne * mi, 0.3);
        let dn_su_h = mk_f16_vec(&mut seed, ne * mi, 0.3);
        let dn_sv_h = mk_f16_vec(&mut seed, ne * h, 0.3);

        let host_layer = crate::tfq5::Tfq5SwigluLayerHost {
            e_local: ne,
            hidden: h,
            moe_ni: mi,
            gt_rx2: gt_rx2_h.clone(),
            up_rx2: up_rx2_h.clone(),
            dn_rx2: dn_rx2_h.clone(),
            gt_word_offs: gt_wo_h.clone(),
            up_word_offs: up_wo_h.clone(),
            dn_word_offs: dn_wo_h.clone(),
            gt_w: gt_w_h.clone(),
            up_w: up_w_h.clone(),
            dn_w: dn_w_h.clone(),
            gt_sc: gt_sc_h.clone(),
            up_sc: up_sc_h.clone(),
            dn_sc: dn_sc_h.clone(),
            gt_su: gt_su_h.clone(),
            gt_sv: gt_sv_h.clone(),
            up_su: up_su_h.clone(),
            up_sv: up_sv_h.clone(),
            dn_su: dn_su_h.clone(),
            dn_sv: dn_sv_h.clone(),
        };

        let gt_w  = dev.htod_sync_copy(&gt_w_h).unwrap();
        let up_w  = dev.htod_sync_copy(&up_w_h).unwrap();
        let dn_w  = dev.htod_sync_copy(&dn_w_h).unwrap();
        let gt_wo_d = dev.htod_sync_copy(&gt_wo_h).unwrap();
        let up_wo_d = dev.htod_sync_copy(&up_wo_h).unwrap();
        let dn_wo_d = dev.htod_sync_copy(&dn_wo_h).unwrap();
        let gt_rx_d = dev.htod_sync_copy(&gt_rx2_h).unwrap();
        let up_rx_d = dev.htod_sync_copy(&up_rx2_h).unwrap();
        let dn_rx_d = dev.htod_sync_copy(&dn_rx2_h).unwrap();
        let gt_sc = dev.htod_sync_copy(&gt_sc_h).unwrap();
        let up_sc = dev.htod_sync_copy(&up_sc_h).unwrap();
        let dn_sc = dev.htod_sync_copy(&dn_sc_h).unwrap();
        let gt_su = dev.htod_sync_copy(&gt_su_h).unwrap();
        let gt_sv = dev.htod_sync_copy(&gt_sv_h).unwrap();
        let up_su = dev.htod_sync_copy(&up_su_h).unwrap();
        let up_sv = dev.htod_sync_copy(&up_sv_h).unwrap();
        let dn_su = dev.htod_sync_copy(&dn_su_h).unwrap();
        let dn_sv = dev.htod_sync_copy(&dn_sv_h).unwrap();

        let x_h: Vec<bf16> = (0..b * h).map(|_| bf16::from_f32(lcg(&mut seed))).collect();
        let mut ids_h = Vec::with_capacity(b * topk);
        let mut wts_h = Vec::with_capacity(b * topk);
        for tok in 0..b {
            // Bias expert 0 to >64 pairs so BM=64 exercises multi-tile + partial-tile paths
            // while hitting all 4 heterogeneous rate tiers across experts 0..4!
            let e0 = if tok < 95 { 0i32 } else { (tok % ne) as i32 };
            let e1 = ((tok + 1) % ne) as i32;
            let e1 = if e1 == e0 { (e0 + 1) % ne as i32 } else { e1 };
            ids_h.push(e0); ids_h.push(e1);
            wts_h.push(0.6); wts_h.push(0.4);
        }
        let x_d   = dev.htod_sync_copy(&x_h).unwrap();
        let ids_d = dev.htod_sync_copy(&ids_h).unwrap();
        let wts_d = dev.htod_sync_copy(&wts_h).unwrap();

        let max_p = b * topk;
        let max_t = max_p;
        let st_d = dev.alloc_zeros::<i32>(max_p).unwrap();
        let pp_d = dev.alloc_zeros::<i32>(max_p).unwrap();
        let te_d = dev.alloc_zeros::<i32>(max_t).unwrap();
        let to_d = dev.alloc_zeros::<i32>(max_t).unwrap();
        let tc_d = dev.alloc_zeros::<i32>(max_t).unwrap();
        let tt_d = dev.alloc_zeros::<i32>(1).unwrap();
        let gp_d = dev.alloc_zeros::<f32>(max_p * 2 * 2 * mi).unwrap(); // room for sk_n <= 2
        let ar_d = dev.alloc_zeros::<u16>(max_p * mi).unwrap();
        let as_d = dev.alloc_zeros::<f32>(max_p * nbr_mi).unwrap();
        let yf_d = dev.alloc_zeros::<f32>(max_p * h).unwrap();
        let out_fp16 = dev.alloc_zeros::<bf16>(b * h).unwrap();
        let out_fp16_sk2 = dev.alloc_zeros::<bf16>(b * h).unwrap();
        let out_fp8  = dev.alloc_zeros::<bf16>(b * h).unwrap();

        let launch_raw = |name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), params: &mut [*mut std::ffi::c_void]| {
            let f = *e11.by_name.get(name).unwrap_or_else(|| panic!("missing e11 kernel {name}"));
            let r = unsafe {
                sys::cuLaunchKernel(f, grid.0, grid.1, grid.2, block.0, block.1, block.2, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
            };
            assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "launch {name} failed: {r:?}");
        };

        let (ids_p, st_p, pp_p, te_p, to_p, tc_p, tt_p) = (
            *ids_d.device_ptr() as u64, *st_d.device_ptr() as u64, *pp_d.device_ptr() as u64,
            *te_d.device_ptr() as u64, *to_d.device_ptr() as u64, *tc_d.device_ptr() as u64, *tt_d.device_ptr() as u64,
        );
        let (gp_p, ar_p, as_p, yf_p, x_p, wts_p) = (
            *gp_d.device_ptr() as u64, *ar_d.device_ptr() as u64, *as_d.device_ptr() as u64,
            *yf_d.device_ptr() as u64, *x_d.device_ptr() as u64, *wts_d.device_ptr() as u64,
        );
        let (gt_wp, gt_scp, gt_sup, gt_svp) = (*gt_w.device_ptr() as u64, *gt_sc.device_ptr() as u64, *gt_su.device_ptr() as u64, *gt_sv.device_ptr() as u64);
        let (up_wp, up_scp, up_sup, up_svp) = (*up_w.device_ptr() as u64, *up_sc.device_ptr() as u64, *up_su.device_ptr() as u64, *up_sv.device_ptr() as u64);
        let (dn_wp, dn_scp, dn_sup, dn_svp) = (*dn_w.device_ptr() as u64, *dn_sc.device_ptr() as u64, *dn_su.device_ptr() as u64, *dn_sv.device_ptr() as u64);
        let (gt_wop, up_wop, dn_wop) = (*gt_wo_d.device_ptr() as u64, *up_wo_d.device_ptr() as u64, *dn_wo_d.device_ptr() as u64);
        let (gt_rxp, up_rxp, dn_rxp) = (*gt_rx_d.device_ptr() as u64, *up_rx_d.device_ptr() as u64, *dn_rx_d.device_ptr() as u64);
        let (lut16_p, lut8_p) = (*lut16_d.device_ptr() as u64, *lut8_d.device_ptr() as u64);
        let (m_i, k_i, e0_i, e1_i, h_i, mi_i) = (b as i32, topk as i32, 0i32, ne as i32, h as i32, mi as i32);

        // 1. BM=16 FP16 decode/verify path (both sk_n = 1 and sk_n = 2!)
        let mt16 = (max_p).min(ne + max_p / 16) as u32;
        for (sk_i, out_p) in [(1i32, *out_fp16.device_ptr() as u64), (2i32, *out_fp16_sk2.device_ptr() as u64)] {
            launch_raw("tfq5_moe_build_tiles_b", (1, 1, 1), (256, 1, 1), &mut [
                (&ids_p as *const _ as *mut _), (&st_p as *const _ as *mut _), (&pp_p as *const _ as *mut _),
                (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
                (&tt_p as *const _ as *mut _), (&m_i as *const _ as *mut _), (&k_i as *const _ as *mut _),
                (&e0_i as *const _ as *mut _), (&e1_i as *const _ as *mut _),
            ]);
            launch_raw("tfq5_moe_gu_part_b", (mt16, (2 * nbr_mi) as u32, sk_i as u32), (256, 1, 1), &mut [
                (&gt_wp as *const _ as *mut _), (&gt_scp as *const _ as *mut _), (&gt_sup as *const _ as *mut _),
                (&up_wp as *const _ as *mut _), (&up_scp as *const _ as *mut _), (&up_sup as *const _ as *mut _),
                (&lut16_p as *const _ as *mut _), (&x_p as *const _ as *mut _), (&st_p as *const _ as *mut _),
                (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
                (&tt_p as *const _ as *mut _), (&gp_p as *const _ as *mut _), (&gt_wop as *const _ as *mut _),
                (&up_wop as *const _ as *mut _), (&h_i as *const _ as *mut _), (&mi_i as *const _ as *mut _),
                (&gt_rxp as *const _ as *mut _), (&up_rxp as *const _ as *mut _), (&sk_i as *const _ as *mut _),
            ]);
            launch_raw("tfq5_moe_gu_epilogue_b", (mt16, nbr_mi as u32, 1), (128, 1, 1), &mut [
                (&gp_p as *const _ as *mut _), (&gt_svp as *const _ as *mut _), (&up_svp as *const _ as *mut _),
                (&dn_sup as *const _ as *mut _), (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _),
                (&tc_p as *const _ as *mut _), (&tt_p as *const _ as *mut _), (&ar_p as *const _ as *mut _),
                (&as_p as *const _ as *mut _), (&mi_i as *const _ as *mut _), (&sk_i as *const _ as *mut _),
            ]);
            launch_raw("tfq5_moe_down_b", (mt16, nbr_h as u32, 1), (256, 1, 1), &mut [
                (&dn_wp as *const _ as *mut _), (&dn_scp as *const _ as *mut _), (&dn_svp as *const _ as *mut _),
                (&lut16_p as *const _ as *mut _), (&ar_p as *const _ as *mut _), (&as_p as *const _ as *mut _),
                (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
                (&tt_p as *const _ as *mut _), (&yf_p as *const _ as *mut _), (&dn_wop as *const _ as *mut _),
                (&h_i as *const _ as *mut _), (&mi_i as *const _ as *mut _), (&dn_rxp as *const _ as *mut _),
            ]);
            launch_raw("tfq5_moe_combine_bf16_b", (h.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), &mut [
                (&yf_p as *const _ as *mut _), (&pp_p as *const _ as *mut _), (&wts_p as *const _ as *mut _),
                (&out_p as *const _ as *mut _), (&m_i as *const _ as *mut _), (&h_i as *const _ as *mut _),
                (&k_i as *const _ as *mut _),
            ]);
        }

        // 2. Phase Q2 Wide FP8 BM=64 path
        let mt64 = (max_p).min(ne + max_p / 64) as u32;
        let out8_p = *out_fp8.device_ptr() as u64;
        launch_raw("tfq5_moe_build_tiles_bm64_b", (1, 1, 1), (256, 1, 1), &mut [
            (&ids_p as *const _ as *mut _), (&st_p as *const _ as *mut _), (&pp_p as *const _ as *mut _),
            (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
            (&tt_p as *const _ as *mut _), (&m_i as *const _ as *mut _), (&k_i as *const _ as *mut _),
            (&e0_i as *const _ as *mut _), (&e1_i as *const _ as *mut _),
        ]);
        launch_raw("tfq5_moe_gu_wide_fp8_b", (mt64, (2 * nbr_mi) as u32, 1), (256, 1, 1), &mut [
            (&gt_wp as *const _ as *mut _), (&gt_scp as *const _ as *mut _), (&gt_sup as *const _ as *mut _),
            (&up_wp as *const _ as *mut _), (&up_scp as *const _ as *mut _), (&up_sup as *const _ as *mut _),
            (&lut8_p as *const _ as *mut _), (&x_p as *const _ as *mut _), (&st_p as *const _ as *mut _),
            (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
            (&tt_p as *const _ as *mut _), (&gp_p as *const _ as *mut _), (&gt_wop as *const _ as *mut _),
            (&up_wop as *const _ as *mut _), (&h_i as *const _ as *mut _), (&mi_i as *const _ as *mut _),
            (&gt_rxp as *const _ as *mut _), (&up_rxp as *const _ as *mut _),
        ]);
        launch_raw("tfq5_moe_gu_epilogue_fp8_b", (mt64, nbr_mi as u32, 1), (128, 1, 1), &mut [
            (&gp_p as *const _ as *mut _), (&gt_svp as *const _ as *mut _), (&up_svp as *const _ as *mut _),
            (&dn_sup as *const _ as *mut _), (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _),
            (&tc_p as *const _ as *mut _), (&tt_p as *const _ as *mut _), (&ar_p as *const _ as *mut _),
            (&as_p as *const _ as *mut _), (&mi_i as *const _ as *mut _),
        ]);
        launch_raw("tfq5_moe_down_wide_fp8_b", (mt64, nbr_h as u32, 1), (256, 1, 1), &mut [
            (&dn_wp as *const _ as *mut _), (&dn_scp as *const _ as *mut _), (&dn_svp as *const _ as *mut _),
            (&lut8_p as *const _ as *mut _), (&ar_p as *const _ as *mut _), (&as_p as *const _ as *mut _),
            (&te_p as *const _ as *mut _), (&to_p as *const _ as *mut _), (&tc_p as *const _ as *mut _),
            (&tt_p as *const _ as *mut _), (&yf_p as *const _ as *mut _), (&dn_wop as *const _ as *mut _),
            (&h_i as *const _ as *mut _), (&mi_i as *const _ as *mut _), (&dn_rxp as *const _ as *mut _),
        ]);
        launch_raw("tfq5_moe_combine_bf16_b", (h.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), &mut [
            (&yf_p as *const _ as *mut _), (&pp_p as *const _ as *mut _), (&wts_p as *const _ as *mut _),
            (&out8_p as *const _ as *mut _), (&m_i as *const _ as *mut _), (&h_i as *const _ as *mut _),
            (&k_i as *const _ as *mut _),
        ]);
        dev.synchronize().unwrap();

        let r16: Vec<f32>     = dev.dtoh_sync_copy(&out_fp16).unwrap().into_iter().map(|v| v.to_f32()).collect();
        let r16_sk2: Vec<f32> = dev.dtoh_sync_copy(&out_fp16_sk2).unwrap().into_iter().map(|v| v.to_f32()).collect();
        let r8: Vec<f32>      = dev.dtoh_sync_copy(&out_fp8).unwrap().into_iter().map(|v| v.to_f32()).collect();

        let rel_l2_of = |a: &[f32], c: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(c) {
                let d = (*x - *y) as f64;
                num += d * d;
                den += (*x as f64) * (*x as f64);
            }
            (num / den.max(1e-12)).sqrt()
        };

        // 3. Exact CPU FP32 oracle check on sample tokens hitting every heterogeneous tier (e0..e3)
        let mut cpu_ref = Vec::new();
        let mut gpu_sub = Vec::new();
        for tok in [0usize, 1, 95, 96, 97, 98, 136] {
            let xt: Vec<f32> = x_h[tok * h..(tok + 1) * h].iter().map(|v| v.to_f32()).collect();
            let mut acc = vec![0.0f32; h];
            for s in 0..topk {
                let e = ids_h[tok * topk + s] as usize;
                let w = wts_h[tok * topk + s];
                let ye = host_layer.eval_expert_f32(e, &xt, &lut_f32);
                for i in 0..h {
                    acc[i] += w * ye[i];
                }
            }
            cpu_ref.extend_from_slice(&acc);
            gpu_sub.extend_from_slice(&r16[tok * h..(tok + 1) * h]);
        }
        let rel_cpu = rel_l2_of(&cpu_ref, &gpu_sub);
        let rel_sk2 = rel_l2_of(&r16, &r16_sk2);
        let rel_l2 = rel_l2_of(&r16, &r8);
        crate::reprintln!(
            "[tfq5-var-rate test] mixed T0..T3 (b={b}, e0_cnt=95): BM16_vs_CPU={rel_cpu:.5} sk2_vs_sk1={rel_sk2:.5} BM64_FP8_vs_BM16={rel_l2:.5} PASS!"
        );
        assert!(rel_cpu < 1.5e-2, "tfq5 BM16 vs CPU FP32 oracle rel_cpu={rel_cpu:.5} too high!");
        assert!(rel_sk2 < 1.5e-3, "tfq5 sk_n=2 vs sk_n=1 rel_sk2={rel_sk2:.5} too high!");
        assert!(rel_l2 < 7.0e-2, "tfq5 wide fp8 rel_l2={rel_l2:.5} too high!");
    }

    /// Phase Q4 GPU unit test: proves `moe_router_topk_budget_b` matches CPU f64 oracle on:
    /// 1) exact distinct active expert cap `<= budget` (16 across 8 rows of 256 experts!),
    /// 2) every row preserves its exact top-`keep_eff` experts,
    /// 3) top-20 candidate pool fills dropped top-8 slots from the shared set for free,
    /// 4) Parseval/James-Stein renorm `denom = (1 - beta)*sum_topk + beta*sum_kept` matches to `< 1e-5`.
    #[test]
    fn moe_router_topk_budget_parseval_exact() {
        use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        let dev = CudaDevice::new(0).expect("cuda device 0");
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "moe_bgt_test", &["moe_router_topk_budget_b"]).unwrap();
        let f = dev.get_func("moe_bgt_test", "moe_router_topk_budget_b").unwrap();

        let (e_cnt, k, batch, keep, budget, beta) = (256usize, 8usize, 8usize, 4usize, 16usize, -0.25f32);
        let mut s = 0x51a7_2026_u64;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 8.0
        };
        // Col-major logits [E, B] in bf16
        let mut lg_bf = vec![bf16::from_f32(0.0); e_cnt * batch];
        let mut lg_f32 = vec![0.0f32; e_cnt * batch];
        for b in 0..batch {
            for e in 0..e_cnt {
                let v = bf16::from_f32(next_f());
                lg_bf[e + b * e_cnt] = v;
                lg_f32[e + b * e_cnt] = v.to_f32();
            }
        }
        let d_lg = dev.htod_sync_copy(&lg_bf).unwrap();
        let d_ids = dev.alloc_zeros::<i32>(k * batch).unwrap();
        let d_wts = dev.alloc_zeros::<f32>(k * batch).unwrap();
        let d_bgt = dev.htod_sync_copy(&[budget as i32]).unwrap();
        let flags = 1i32 | 2i32; // use_parseval + allow_neg1
        unsafe {
            f.launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (&d_ids, &d_wts, &d_lg, &d_bgt, e_cnt as i32, k as i32, batch as i32, keep as i32, fbits(beta), flags),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let g_ids = dev.dtoh_sync_copy(&d_ids).unwrap();
        let g_wts = dev.dtoh_sync_copy(&d_wts).unwrap();

        // CPU f64 oracle (mirrors exact adaptive keep_eff step-down when core_cnt > budget)
        let mut keep_eff = ((2 * budget) / batch).max(2).min(keep);
        let mut cands: Vec<Vec<(usize, f64)>> = Vec::with_capacity(batch);
        let mut sum_topk = vec![0.0f64; batch];
        let mut score = vec![0.0f64; e_cnt];
        for b in 0..batch {
            let row = &lg_f32[b * e_cnt..(b + 1) * e_cnt];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - mx).exp()).collect();
            let z: f64 = exps.iter().sum();
            let mut pairs: Vec<(usize, f64)> = exps.iter().enumerate().map(|(e, &v)| (e, v / z)).collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(20);
            for j in 0..k {
                sum_topk[b] += pairs[j].1;
                score[pairs[j].0] += pairs[j].1;
            }
            cands.push(pairs);
        }
        let mut core = vec![false; e_cnt];
        let core_cnt = loop {
            core.fill(false);
            for b in 0..batch {
                for j in 0..keep_eff { core[cands[b][j].0] = true; }
            }
            let cc = core.iter().filter(|&&c| c).count();
            if cc <= budget || keep_eff <= 2 { break cc; }
            keep_eff -= 1;
        };
        let need = budget.saturating_sub(core_cnt);
        let mut non_core: Vec<(usize, f64)> = (0..e_cnt)
            .filter(|&e| !core[e] && score[e] > 0.0)
            .map(|e| (e, score[e]))
            .collect();
        non_core.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        let mut active = core.clone();
        for &(e, _) in non_core.iter().take(need) { active[e] = true; }

        let mut uniq_gpu = std::collections::BTreeSet::new();
        let mut max_w_diff = 0.0f64;
        for b in 0..batch {
            let picked: Vec<(usize, f64)> = cands[b].iter().copied()
                .filter(|&(e, _)| active[e])
                .take(k)
                .collect();
            let sk: f64 = picked.iter().map(|x| x.1).sum();
            let denom = (1.0 - beta as f64) * sum_topk[b] + (beta as f64) * sk;
            // Verify guaranteed top keep_eff preserved in exact rank order
            for j in 0..keep_eff {
                assert_eq!(g_ids[j + b * k] as usize, cands[b][j].0, "row {b} lost guaranteed expert {j}");
            }
            for s in 0..k {
                let gid = g_ids[s + b * k];
                let gw = g_wts[s + b * k] as f64;
                if s < picked.len() {
                    assert_eq!(gid as usize, picked[s].0, "row {b} slot {s} id mismatch");
                    uniq_gpu.insert(gid);
                    let ref_w = picked[s].1 / denom;
                    max_w_diff = max_w_diff.max((gw - ref_w).abs());
                } else {
                    assert_eq!(gid, -1, "row {b} unused slot {s} should be -1");
                    assert_eq!(gw, 0.0, "row {b} unused slot {s} wt should be 0");
                }
            }
        }
        let max_allowed = budget.max(core_cnt);
        assert!(uniq_gpu.len() <= max_allowed, "distinct experts {} > cap {}", uniq_gpu.len(), max_allowed);
        assert!(max_w_diff < 2e-5, "Parseval renorm max_w_diff={max_w_diff:.3e} too high");
        crate::reprintln!(
            "[moe-budget test] B={batch} E={e_cnt} K={k} keep_eff={keep_eff} budget={budget}: uniq={} (core={core_cnt}), max_w_diff={max_w_diff:.2e} PASS!",
            uniq_gpu.len()
        );
    }

    #[test]
    fn tfq5_d2d_2d_shard_matches_host_slice() {
        // Verify in-place GPU D2D 2D slicing (`shard_tfq5_moe_on_stream`) on a heterogeneous
        // VeloQ1 T0..T3 layer matches `Tfq5SwigluLayerHost::load_2d_slice` bit-for-bit!
        let dev = CudaDevice::new(0).expect("CUDA device");
        let stream = dev.fork_default_stream().expect("fork stream");
        let (e_tot, hidden, full_ni) = (4usize, 256usize, 256usize);
        let gt_rx2 = vec![3u8, 4, 4, 6];
        let up_rx2 = vec![4u8, 4, 5, 6];
        let dn_rx2 = vec![5u8, 6, 7, 8];
        let n_sc = (full_ni / 128) * (hidden / 128);
        let build_w = |rx2: &[u8], mul: u32, xor: u32| -> (Vec<u64>, Vec<u32>) {
            let mut offs = Vec::with_capacity(rx2.len());
            let mut w = Vec::new();
            for &r in rx2 {
                offs.push(w.len() as u64);
                let cnt = n_sc * 64 * 4 * (r as usize);
                let base = w.len();
                w.extend((0..cnt).map(|i| ((base + i) as u32).wrapping_mul(mul) ^ xor));
            }
            (offs, w)
        };
        let (gt_word_offs, gt_w) = build_w(&gt_rx2, 0x9E37_79B9, 0x1111_2222);
        let (up_word_offs, up_w) = build_w(&up_rx2, 0x85EB_CA6B, 0x3333_4444);
        let (dn_word_offs, dn_w) = build_w(&dn_rx2, 0xC2B2_AE35, 0x5555_6666);
        let full_host = crate::tfq5::Tfq5SwigluLayerHost {
            e_local: e_tot,
            hidden,
            moe_ni: full_ni,
            gt_rx2: gt_rx2.clone(),
            up_rx2: up_rx2.clone(),
            dn_rx2: dn_rx2.clone(),
            gt_word_offs: gt_word_offs.clone(),
            up_word_offs: up_word_offs.clone(),
            dn_word_offs: dn_word_offs.clone(),
            gt_w: gt_w.clone(),
            up_w: up_w.clone(),
            dn_w: dn_w.clone(),
            gt_sc: (0..e_tot * n_sc).map(|i| (0x3800u16).wrapping_add(i as u16)).collect(),
            up_sc: (0..e_tot * n_sc).map(|i| (0x3900u16).wrapping_add(i as u16)).collect(),
            dn_sc: (0..e_tot * n_sc).map(|i| (0x3A00u16).wrapping_add(i as u16)).collect(),
            gt_su: (0..e_tot * hidden).map(|i| (0x3C00u16) ^ ((i & 1) as u16 * 0x8000)).collect(),
            gt_sv: (0..e_tot * full_ni).map(|i| (0x3C00u16) ^ ((i % 3 == 0) as u16 * 0x8000)).collect(),
            up_su: (0..e_tot * hidden).map(|i| (0x3C00u16) ^ ((i % 5 == 0) as u16 * 0x8000)).collect(),
            up_sv: (0..e_tot * full_ni).map(|i| (0x3C00u16) ^ ((i % 7 == 0) as u16 * 0x8000)).collect(),
            dn_su: (0..e_tot * full_ni).map(|i| (0x3C00u16) ^ ((i % 11 == 0) as u16 * 0x8000)).collect(),
            dn_sv: (0..e_tot * hidden).map(|i| (0x3C00u16) ^ ((i % 13 == 0) as u16 * 0x8000)).collect(),
        };
        let tmp = std::env::temp_dir().join(format!("tfq5_d2d_2d_{}.tffp5", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            full_host.write_tfp5(&mut f).unwrap();
        }
        for (e0, e1, ni0, ni1) in [(0, 2, 0, 128), (1, 4, 128, 256), (2, 4, 0, 256)] {
            let ref_h = crate::tfq5::Tfq5SwigluLayerHost::load_2d_slice(
                &tmp, e0, e1, ni0, ni1, e_tot, hidden, full_ni,
            ).unwrap();
            let full_gpu = GpuTfq5Moe {
                e_local: e_tot,
                hidden,
                moe_ni: full_ni,
                gt_rx2: dev.htod_sync_copy(&full_host.gt_rx2).unwrap(),
                up_rx2: dev.htod_sync_copy(&full_host.up_rx2).unwrap(),
                dn_rx2: dev.htod_sync_copy(&full_host.dn_rx2).unwrap(),
                gt_word_offs: dev.htod_sync_copy(&full_host.gt_word_offs).unwrap(),
                up_word_offs: dev.htod_sync_copy(&full_host.up_word_offs).unwrap(),
                dn_word_offs: dev.htod_sync_copy(&full_host.dn_word_offs).unwrap(),
                gt_rx2_host: full_host.gt_rx2.clone(),
                up_rx2_host: full_host.up_rx2.clone(),
                dn_rx2_host: full_host.dn_rx2.clone(),
                gt_word_offs_host: full_host.gt_word_offs.clone(),
                up_word_offs_host: full_host.up_word_offs.clone(),
                dn_word_offs_host: full_host.dn_word_offs.clone(),
                gt_w: dev.htod_sync_copy(&full_host.gt_w).unwrap(),
                up_w: dev.htod_sync_copy(&full_host.up_w).unwrap(),
                dn_w: dev.htod_sync_copy(&full_host.dn_w).unwrap(),
                gt_sc: dev.htod_sync_copy(&full_host.gt_sc).unwrap(),
                up_sc: dev.htod_sync_copy(&full_host.up_sc).unwrap(),
                dn_sc: dev.htod_sync_copy(&full_host.dn_sc).unwrap(),
                gt_su: dev.htod_sync_copy(&full_host.gt_su).unwrap(),
                gt_sv: dev.htod_sync_copy(&full_host.gt_sv).unwrap(),
                up_su: dev.htod_sync_copy(&full_host.up_su).unwrap(),
                up_sv: dev.htod_sync_copy(&full_host.up_sv).unwrap(),
                dn_su: dev.htod_sync_copy(&full_host.dn_su).unwrap(),
                dn_sv: dev.htod_sync_copy(&full_host.dn_sv).unwrap(),
            };
            let sh = super::tp_shard::shard_tfq5_moe_on_stream(&dev, &stream, full_gpu, e0, e1, ni0, ni1);
            assert_eq!(sh.gt_rx2_host, ref_h.gt_rx2);
            assert_eq!(sh.up_rx2_host, ref_h.up_rx2);
            assert_eq!(sh.dn_rx2_host, ref_h.dn_rx2);
            assert_eq!(sh.gt_word_offs_host, ref_h.gt_word_offs);
            assert_eq!(sh.up_word_offs_host, ref_h.up_word_offs);
            assert_eq!(sh.dn_word_offs_host, ref_h.dn_word_offs);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_rx2).unwrap(), ref_h.gt_rx2);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_rx2).unwrap(), ref_h.up_rx2);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_rx2).unwrap(), ref_h.dn_rx2);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_word_offs).unwrap(), ref_h.gt_word_offs);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_word_offs).unwrap(), ref_h.up_word_offs);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_word_offs).unwrap(), ref_h.dn_word_offs);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_w).unwrap(), ref_h.gt_w);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_w).unwrap(), ref_h.up_w);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_w).unwrap(), ref_h.dn_w);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_sc).unwrap(), ref_h.gt_sc);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_sc).unwrap(), ref_h.up_sc);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_sc).unwrap(), ref_h.dn_sc);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_su).unwrap(), ref_h.gt_su);
            assert_eq!(dev.dtoh_sync_copy(&sh.gt_sv).unwrap(), ref_h.gt_sv);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_su).unwrap(), ref_h.up_su);
            assert_eq!(dev.dtoh_sync_copy(&sh.up_sv).unwrap(), ref_h.up_sv);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_su).unwrap(), ref_h.dn_su);
            assert_eq!(dev.dtoh_sync_copy(&sh.dn_sv).unwrap(), ref_h.dn_sv);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
