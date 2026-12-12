//! `impl GpuModel`: stream sync, DFlash2 / DSpark capture and prime-sink setters and the `df2_*` borrow helpers that hand
//! the trunk dimensions and device pointers to the drafter. Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Synchronize the inference stream (blocks until all GPU work on our stream completes).
    /// CPUIDLE: the wait follows --gpu-wait (crate::host_wait); each call site keeps its own prediction.
    #[track_caller]
    pub fn sync_stream(&self) {
        crate::host_wait::stream_wait(self.stream.stream).unwrap();
    }

    /// S4F: install the DFlash2 tap-capture sink on a model loaded WITHOUT `--df2-capture`
    /// (the single-process `--probe-df2-round` path — the trunk and drafter load as two
    /// independent objects; the probe owns the sink and hands the trunk its writer twin).
    /// After this, the trunk's decode/verify forwards copy the DFlash2 tap layers.
    pub fn set_df2_capture(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2TapSink>) {
        self.df2_capture = Some(sink);
    }

    /// S4F: disarm the DFlash2 tap capture (the probe's capture-off control).
    pub fn set_df2_capture_off(&mut self) {
        self.df2_capture = None;
    }
    /// PLAN/25 Phase 1: arm the WIDE tree sink (the topo verify's n > BLOCK columns).
    pub fn set_df2_capture_tree(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2TapSink>) {
        self.df2_capture_tree = Some(sink);
    }

    /// S4F: is the DFlash2 tap capture armed? (the probe's negative controls toggle it).
    pub fn df2_capture_armed(&self) -> bool {
        self.df2_capture.is_some()
    }

    /// S5F: install the DFlash2 PROMPT-PRIME sink (the prefill path's wide tap buffer). Armed
    /// only while a DFlash2 lane is being admitted; `cols` = the max prefill window width.
    pub fn set_df2_prime_sink(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2PrimeSink>) {
        self.df2_prime = Some(sink);
    }

    /// S5F: disarm the prompt-prime capture (after the DFlash2 lane's admit completes — the
    /// prefill capture must not run for non-DFlash2 lanes or other requests).
    pub fn set_df2_prime_off(&mut self) {
        self.df2_prime = None;
    }

    // ---- WI1: the DSpark twins (same shapes, dspark::TAP_LAYERS layers) ----

    /// Diagnostic: the DSpark tap-layer index shift (--dspark-tap-shift, default 0). The
    /// artifact's target_layer_ids semantics (post-FFN residual of layer l = hidden_states[l+1])
    /// vs (the layer's input = hidden_states[l]) differ by exactly one capture site; the shift
    /// lets the serving acceptance measurement decide which the trainer used.
    pub fn dspark_tap_shift() -> i32 {
        static S: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
        *S.get_or_init(|| {
            crate::opts::var(crate::opt!("dspark-tap-shift")).ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0)
        })
    }

    pub fn set_dspark_capture(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2TapSink>) {
        self.dspark_capture = Some(sink);
    }
    pub fn set_dspark_capture_off(&mut self) {
        self.dspark_capture = None;
    }
    pub fn set_dspark_capture_tree(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2TapSink>) {
        self.dspark_capture_tree = Some(sink);
    }
    pub fn set_dspark_prime_sink(&mut self, sink: std::sync::Arc<crate::dflash2::capture::Df2PrimeSink>) {
        self.dspark_prime = Some(sink);
    }
    pub fn set_dspark_prime_off(&mut self) {
        self.dspark_prime = None;
    }

    /// S4F: the TRUNK's lm_head + embed_tokens as device pointers for the DFlash2 round's
    /// borrowed head / block-input embed gather, in either supported trunk dtype:
    /// `BorrowedW::Nvfp4` (MMA-repacked qweight/scales + per-tile f32 gs — the serving quant's
    /// contract) or `BorrowedW::Bf16` (the plain-BF16 trunk class — the S5F2 L0 dtype
    /// diagnostic; the round dispatches to `embed_gather_b` / `gemm_binv_b`). Returns None
    /// when either tensor is neither NVFP4 nor BF16.
    ///
    /// S9F (TP-DF2 leg): under TP with [df2-tp]=1 the round gets the FULL pre-shard lm_head
    /// (`df2_full_head` — the rank-local half is vocab-sharded and would draft from v/world
    /// rows); single-node and non-DF2 TP fall back to the plain `lm_head`.
    pub fn df2_borrow(&self) -> Option<(crate::dflash2::round::BorrowedW, crate::dflash2::round::BorrowedW)> {
        use crate::dflash2::round::BorrowedW;
        let ptrs = |w: &W| -> Option<BorrowedW> {
            match w {
                W::Nvfp4 { qweight, scales, gs, .. } => Some(BorrowedW::Nvfp4(crate::dflash2::round::Nvfp4Ptrs {
                    qweight: *qweight.device_ptr() as u64,
                    scales: *scales.device_ptr() as u64,
                    gs: *gs.device_ptr() as u64,
                })),
                W::Fp8 { data, row_scale, .. } => Some(BorrowedW::Fp8 {
                    data: *data.device_ptr() as u64,
                    row_scale: *row_scale.device_ptr() as u64,
                }),
                W::Bf16(b) => Some(BorrowedW::Bf16 { ptr: *b.device_ptr() as u64 }),
                _ => None,
            }
        };
        // F8-CATCHUP two-stage draft head (DEFAULT ON since the 2026-09-06 battery): a Bf16
        // borrow costs the round a 2.54 GB `gemm_binv_b` pass (measured 13.5 ms = 45% of the
        // round). The two-stage path (coarse NVFP4 0.68 GB -> top-256 shortlist -> EXACT bf16
        // re-rank vs the original hiddens) measured OUTPUT-EXACT (served-text sha byte-identical
        // to the bf16 head) on FOUR paired cells — cod1 chat ×3 (+3.1%), synthetic (+4.7%),
        // gsm1 math (+4.2%), ~4.6K-token long-context (+3.3%) — with acceptance/τ at bf16 level.
        // The plain NVFP4-head path (no re-rank) measured a τ wash and is NOT used by default.
        // Escape hatch (diagnostic): --no-df2-q2stage=1 keeps the bf16 `gemm_binv_b` path;
        // --df2-qhead alone (without Q2STAGE) still selects the plain NVFP4 head for A/B.
        let head_w: &W = match &self.df2_full_head {
            Some(h) => h,
            None => self.lm_head.as_ref()?,
        };
        // Semantics:
        //   - Phase Q3: `--df2-shortlist auto|N|0` builds a draft-only 131K NVFP4 shortlist
        //     (`130,560` common BPE + `512` Qwen4 special/thinking/tool tokens = `131,072` rows,
        //     only `~136 MiB` vs `509 MiB` FP8 / `1017 MiB` BF16!) for BF16/BF12/FP8/FP8Blk
        //     single-rank full heads (verify ALWAYS runs the full exact target head -> 100% lossless!).
        //   - When shortlist is off (`0`), BF16 uses TwoStage (unless `--df2-qhead`), and
        //     BF12/FP8/FP8Blk use full-vocab in-memory NVFP4 (`~254 MiB`).
        let is_bf16_borrow = matches!(head_w, W::Bf16(_));
        let is_bf12_borrow = matches!(head_w, W::Bf12 { .. });
        let is_fp8_borrow = matches!(head_w, W::Fp8 { .. } | W::Fp8Blk { .. });
        let q2s_off = crate::opts::var(crate::opt!("no-df2-q2stage")).is_ok();
        let shortlist_rows = self.df2_shortlist_rows();
        let want_shortlist = shortlist_rows > 0 && !q2s_off && !self.lm_head_sharded
            && (is_bf16_borrow || is_bf12_borrow || is_fp8_borrow);
        let want_2stage = !want_shortlist && is_bf16_borrow && !q2s_off;
        let want_plain_q = !want_shortlist && !q2s_off
            && (is_bf12_borrow || is_fp8_borrow || (is_bf16_borrow && crate::opts::var(crate::opt!("df2-qhead")).is_ok()));
        let head = if want_shortlist || want_2stage || want_plain_q {
            match self.df2_q_head_borrow() {
                Some(W::Nvfp4 { qweight, scales, gs, m: qm, .. }) if want_shortlist && *qm == shortlist_rows => {
                    let special_tail = 512usize.min(shortlist_rows);
                    let split = shortlist_rows - special_tail;
                    let shift = self.cfg.vocab_size - shortlist_rows;
                    BorrowedW::ShortlistNvfp4 {
                        q: crate::dflash2::round::Nvfp4Ptrs {
                            qweight: *qweight.device_ptr() as u64,
                            scales: *scales.device_ptr() as u64,
                            gs: *gs.device_ptr() as u64,
                        },
                        rows: shortlist_rows,
                        split,
                        shift,
                    }
                }
                Some(W::Nvfp4 { qweight, scales, gs, .. }) if want_2stage => {
                    let W::Bf16(b) = head_w else {
                        unreachable!("TwoStage arm requires a Bf16 borrow");
                    };
                    BorrowedW::TwoStage {
                        q: crate::dflash2::round::Nvfp4Ptrs {
                            qweight: *qweight.device_ptr() as u64,
                            scales: *scales.device_ptr() as u64,
                            gs: *gs.device_ptr() as u64,
                        },
                        bf16_ptr: *b.device_ptr() as u64,
                    }
                }
                Some(w) => ptrs(w)?,
                None => ptrs(head_w)?,
            }
        } else {
            ptrs(head_w)?
        };
        let embed = ptrs(&self.embed)?;
        Some((head, embed))
    }

    /// Resolved draft-only shortlist row count (`--df2-shortlist auto|N|0`).
    /// Auto enables 131,072 rows (`130,560` common BPE + `512` special tokens) on `vocab >= 200K`
    /// single-rank models (cutting draft lm_head read 509 MiB -> 136 MiB; verify stays full vocab).
    pub(super) fn df2_shortlist_rows(&self) -> usize {
        let v = self.cfg.vocab_size;
        if self.tp_world() > 1 || self.lm_head_sharded || v < 65_536 {
            return 0;
        }
        let raw = crate::opts::get(crate::opt!("df2-shortlist")).unwrap_or_else(|| "auto".to_string());
        let s = raw.trim();
        let want = if s.eq_ignore_ascii_case("auto") {
            if v >= 200_000 { 131_072 } else { 0 }
        } else if s.eq_ignore_ascii_case("off") || s == "0" {
            0
        } else {
            s.parse::<usize>().unwrap_or(0)
        };
        if want == 0 || want >= v { return 0; }
        let aligned = (want / 16) * 16;
        if aligned >= 4096 && aligned < v { aligned } else { 0 }
    }

    /// F8-CATCHUP / Phase Q3: lazily-built NVFP4-MMA copy (or 131K shortlist) of a Bf16/Bf12/Fp8/Fp8Blk
    /// borrowed head. One ~0.7–2s host round-trip at first borrow; every later draft round reads
    /// ~136–254 MiB instead of 509–1017 MiB. Target verify ALWAYS uses the original exact lm_head.
    fn df2_q_head_borrow(&self) -> Option<&W> {
        self.df2_q_head.get_or_init(|| self.build_df2_q_head()).as_ref()
    }

    fn build_df2_q_head(&self) -> Option<W> {
        let head_src: &W = match &self.df2_full_head {
            Some(h) => h,
            None => self.lm_head.as_ref()?,
        };
        let (m, k) = (self.cfg.vocab_size, self.cfg.hidden_size);
        if m % 16 != 0 || k % 16 != 0 {
            return None;
        }
        let mut host: Vec<half::bf16> = match head_src {
            W::Bf16(b) => {
                crate::reprintln!("[df2] quantizing borrowed bf16 head -> NVFP4-mma in memory ({m} x {k}) — one-time");
                self.dev.dtoh_sync_copy(b).ok()?
            }
            W::Bf12 { buf, esc_off, esc_kv, e_base, m: bm, k: bk, ntiles } => {
                if *bm != m || *bk != k {
                    crate::reprintln!("[df2] build_df2_q_head: skipping sharded bf12 head ({bm}x{bk} != {m}x{k})");
                    return None;
                }
                crate::reprintln!("[df2] unpacking borrowed bf12 head -> NVFP4-mma in memory ({m} x {k}) — one-time");
                let tmp = self.dev.alloc_zeros::<half::bf16>(m * k).ok()?;
                let g_cnt = k / 32;
                blaunch!(self, "dequant_bf12_tiled_b",
                    (*ntiles as u32, g_cnt.div_ceil(8) as u32, 1), (256, 1, 1), 0,
                    (*tmp.device_ptr() as u64, *buf.device_ptr() as u64, *esc_off.device_ptr() as u64,
                     *esc_kv.device_ptr() as u64, *e_base, m as i32, k as i32));
                self.sync_stream();
                let h = self.dev.dtoh_sync_copy(&tmp).ok()?;
                drop(tmp);
                h
            }
            W::Fp8 { data, row_scale, m: fm, k: fk, k32 } => {
                if *fm != m || *fk != k {
                    return None;
                }
                crate::reprintln!("[df2] dequanting borrowed fp8 head -> NVFP4-mma in memory ({m} x {k}) — one-time");
                let tmp = self.dev.alloc_zeros::<half::bf16>(m * k).ok()?;
                let grid = ((m * k).div_ceil(256) as u32, 1, 1);
                let dk = if *k32 { "dequant_fp8_k32_b" } else { "dequant_fp8_tiled_b" };
                blaunch!(self, dk, grid, (256, 1, 1), 0,
                    (*tmp.device_ptr() as u64, *data.device_ptr() as u64, d(row_scale), m as i32, k as i32));
                self.sync_stream();
                let h = self.dev.dtoh_sync_copy(&tmp).ok()?;
                drop(tmp);
                h
            }
            W::Fp8Blk { data, blk_scale, nb_k, m: fm, k: fk } => {
                if *fm != m || *fk != k {
                    return None;
                }
                crate::reprintln!("[df2] dequanting borrowed fp8-blk head -> NVFP4-mma in memory ({m} x {k}) — one-time");
                let tmp = self.dev.alloc_zeros::<half::bf16>(m * k).ok()?;
                let grid = ((m * k).div_ceil(256) as u32, 1, 1);
                blaunch!(self, "dequant_fp8_blk_tiled_b", grid, (256, 1, 1), 0,
                    (*tmp.device_ptr() as u64, *data.device_ptr() as u64, d(blk_scale), *nb_k as i32, m as i32, k as i32));
                self.sync_stream();
                let h = self.dev.dtoh_sync_copy(&tmp).ok()?;
                drop(tmp);
                h
            }
            _ => return None,
        };
        let shortlist = self.df2_shortlist_rows();
        let eff_m = if shortlist > 0 && shortlist < m {
            let tail = 512usize.min(shortlist);
            let split = shortlist - tail;
            let mut compact = Vec::with_capacity(shortlist * k);
            compact.extend_from_slice(&host[..split * k]);
            compact.extend_from_slice(&host[(m - tail) * k..m * k]);
            host = compact;
            shortlist
        } else {
            m
        };
        let t0 = std::time::Instant::now();
        crate::quant::set_repack_threading(true);
        let t = crate::quant::quantize_nvfp4_46mse_bf16(&host, eff_m, k);
        drop(host);
        let (wt, st) = crate::quant::repack_nvfp4_mma(&t.qweight, &t.scales, eff_m, k);
        let inv_gs = 1.0 / t.global_scale; // kernel convention: gs = 1/global_scale per 16-row tile
        let gsv = vec![inv_gs; eff_m / 16];
        let qweight = self.dev.htod_sync_copy(&wt).ok()?;
        let scales = self.dev.htod_sync_copy(&st).ok()?;
        let gs = self.dev.htod_sync_copy(&gsv).ok()?;
        let packed_mb = (wt.len() + st.len() + gsv.len() * 4) / 1_000_000;
        crate::reprintln!(
            "[df2] draft head quantized in {:.1}s ({} MB NVFP4, rows={}/{}) — target verify stays exact full-vocab",
            t0.elapsed().as_secs_f32(), packed_mb, eff_m, m
        );
        Some(W::Nvfp4 { qweight, scales, gs, m: eff_m, k })
    }

    /// Whether the exact lm_head borrowed by DFlash2 is marked Hadamard16-rotated.
    pub fn df2_head_hadamard16(&self) -> bool {
        self.df2_full_head.as_ref().or(self.lm_head.as_ref())
            .map(|w| self.is_rotated(w))
            .unwrap_or(false)
    }

    /// S10' §4 — is this trunk dimension-compatible with the DFlash2 round? The round (the
    /// 3.8-27B drafter artifact) is hard-wired to HIDDEN=5120 (tap concat + fc + head GEMM),
    /// VOCAB=248320 (the borrowed lm_head's row count the head GEMM reads), and TAP_LAYERS
    /// [5,19,33,47,61] (the captured trunk layers). A smaller/different trunk (any older model)
    /// would OOB the borrowed head/embed at the first round — the round must simply not load.
    /// The check is dimension-only by design: a dimension-compatible trunk (e.g. 3.6-27B) may
    /// load the round (lossless by construction — the verify checks every draft); only its τ
    /// quality is the user's choice.
    pub fn df2_round_compatible(&self) -> bool {
        crate::dflash2::geom().trunk_compatible(
            self.cfg.hidden_size,
            self.cfg.vocab_size,
            self.cfg.num_layers,
        )
    }

    /// S10' §4 — the trunk's (hidden, vocab, layers) for the compat-guard WARN line.
    pub fn df2_trunk_dims(&self) -> (usize, usize, usize) {
        (self.cfg.hidden_size, self.cfg.vocab_size, self.cfg.num_layers)
    }

    /// S4F: the dtype-generic borrow narrowed to the NVFP4 pair (the probes that require the
    /// MMA-repacked head/embed contract, e.g. the mirror probes that decode the packed bytes).
    pub fn df2_borrow_ptrs(&self) -> Option<(crate::dflash2::round::Nvfp4Ptrs, crate::dflash2::round::Nvfp4Ptrs)> {
        use crate::dflash2::round::BorrowedW;
        match self.df2_borrow()? {
            (BorrowedW::Nvfp4(h), BorrowedW::Nvfp4(e)) => Some((h, e)),
            _ => None,
        }
    }

    /// P2 (round sharding): the DFlash2 round's TP all-reduce context — a rank-local snapshot
    /// of the transport surfaces the round's sharded path drives (the faithful mirror of
    /// `tp_all_reduce_bf16`'s world>2 branch, launched on the ROUND's stream). The buffers are
    /// process-lifetime (the transport ctx device struct + the persistent fp32 scratch), so the
    /// handle stays valid across the round's CUDA-graph capture/replays. None when TP is not
    /// attached or world <= 2 (the round shard engages only at world > 2 — the quad target;
    /// TP=2 qwen+DF2 is not a shipped configuration).
    /// Wave 2: Borrow trunk `lm_head` + `embed` for `Df2Round`, preferring the trunk's ALREADY-SHARDED
    /// `lm_head` (`Df2VocabTp`) whenever Velo-Fabric is attached and `lm_head` is vocab-sharded!
    /// Drops full-vocab 248K DFlash2 head GEMM from 2.16 ms -> 0.28 ms at TP=8 (1-RTT 896 B top-16 gather).
    pub fn df2_borrow_for_round(
        &self,
    ) -> Option<(crate::dflash2::round::BorrowedW, crate::dflash2::round::BorrowedW, Option<crate::dflash2::round::Df2VocabTp>)> {
        use crate::dflash2::round::{BorrowedW, Df2VocabTp, Nvfp4Ptrs};
        if let Some(fab) = &self.tp_fabric {
            if self.tp_world > 1 && self.lm_head_sharded && self.vocab_shard_factor() > 1 {
                if let Some(w) = &self.lm_head {
                    let head_sh = match w {
                        W::Nvfp4 { qweight, scales, gs, .. } => Some(BorrowedW::Nvfp4(Nvfp4Ptrs {
                            qweight: *qweight.device_ptr() as u64,
                            scales: *scales.device_ptr() as u64,
                            gs: *gs.device_ptr() as u64,
                        })),
                        W::Fp8 { data, row_scale, .. } => Some(BorrowedW::Fp8 {
                            data: *data.device_ptr() as u64,
                            row_scale: *row_scale.device_ptr() as u64,
                        }),
                        W::Bf16(b) => Some(BorrowedW::Bf16 { ptr: *b.device_ptr() as u64 }),
                        _ => None,
                    };
                    if let Some(head_sh) = head_sh {
                        let embed = match &self.embed {
                            W::Nvfp4 { qweight, scales, gs, .. } => Some(BorrowedW::Nvfp4(Nvfp4Ptrs {
                                qweight: *qweight.device_ptr() as u64,
                                scales: *scales.device_ptr() as u64,
                                gs: *gs.device_ptr() as u64,
                            })),
                            W::Fp8 { data, row_scale, .. } => Some(BorrowedW::Fp8 {
                                data: *data.device_ptr() as u64,
                                row_scale: *row_scale.device_ptr() as u64,
                            }),
                            W::Bf16(b) => Some(BorrowedW::Bf16 { ptr: *b.device_ptr() as u64 }),
                            _ => None,
                        }?;
                        let rank = self.tp_rank.max(0) as usize;
                        let world = self.tp_world as usize;
                        let (v_off, v_local) = self.vocab_span_for_rank(rank);
                        let vt = Df2VocabTp { fabric: fab.clone(), world, rank, v_off, v_local };
                        return Some((head_sh, embed, Some(vt)));
                    }
                }
            }
        }
        let (h, e) = self.df2_borrow()?;
        Some((h, e, None))
    }

    pub fn df2_ar_ctx(&self) -> Option<crate::dflash2::round::Df2ArCtx> {
        if self.tp_world <= 1 || self.tp_ctx_dptr == 0 {
            return None;
        }
        // Legacy non-fabric transport keeps world > 2 power-of-two gate; Velo-Fabric supports ALL {2,3,4,6,8}!
        if self.tp_fabric.is_none() && (self.tp_world <= 2 || !(self.tp_world as usize).is_power_of_two()) {
            return None;
        }
        let w = self.tp_world as usize;
        let r = self.tp_rank.max(0) as usize;
        if crate::dflash2::round::df2_attn_span(crate::dflash2::num_heads(), crate::dflash2::num_kv_heads(), r, w).is_none()
            || crate::dflash2::round::df2_inter_span(crate::dflash2::inter(), r, w).is_none()
        {
            return None;
        }
        Some(crate::dflash2::round::Df2ArCtx {
            ctx_dptr: self.tp_ctx_dptr,
            f32_scratch: self.tp_f32_scratch_ptr(),
            fabric: self.tp_fabric.clone(),
            world: self.tp_world,
            rank: self.tp_rank,
            k2_gpu_recv: self.tp_gpu_recv_on(),
            oneshot: self.tp_oneshot_on(),
            payload_bytes: self.tp_default_payload_bytes(),
        })
    }
}
