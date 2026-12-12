//! `Df2Round` construction: weights, scratch and RoPE tables for the plain, pinned and tensor-parallel loaders.
//! Siblings: `state.rs` / `inject.rs` / `draft.rs` operate on the loaded round; `mod.rs` has the map.

use super::*;

impl Df2Round {
    /// Load the DFlash2 artifact + upload (per-tensor bf16, norms f32 w−1 — the S3F layout
    /// freeze) + allocate the ring KV + scratch. `head`/`embed` are the TRUNK's borrowed
    /// tensors in either supported dtype (`GpuModel::df2_borrow`). The pre-P2 replicated load
    /// (single-box probes and every non-sharded path).
    pub fn load(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize)
        -> Result<Self> {
        Self::load_tp(dir, head, embed, max_c, None)
    }

    /// S9F+ (2026-08-29): load with an explicit artifact sha256 pin override.
    /// `None` = the published REAL_SHA256; `Some("off")` = no sha check (inventory/shape/
    /// dtype guard still runs); `Some(hex)` = pin to that hash. Used by the serve path so a
    /// retrained selector artifact (new sha) loads without weakening the default.
    pub fn load_pinned(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                       sha_pin: Option<&str>) -> Result<Self> {
        Self::load_tp_pinned(dir, head, embed, max_c, None, sha_pin)
    }

    /// P2 — the TP load: `load` plus an all-reduce context (`GpuModel::df2_ar_ctx`, Some only
    /// at world > 2 with `--df2-round-shard on`). When `ar` is Some the BIG per-layer weights
    /// are sliced at load (the proven trunk shard-at-load pattern) and the round carries two
    /// all-reduce sites per layer:
    ///
    /// * q/k/v_proj — HEAD-split rows (q: NUM_HEADS/world heads; k/v: NUM_KV_HEADS/world kv
    ///   heads; GQA's 4:1 ratio is preserved locally). Full-K on the replicated x_conv.
    /// * gate/up_proj — row bands (INTER/world rows), full-K on the replicated normed2.
    /// * o_proj/down_proj — K-split column bands: the rank computes a [5120×B] PARTIAL of the
    ///   true output over its input slice; the all-reduce lands the full sum.
    /// * Everything else (fc, norms, conv kp/base, head/embed borrow, selector) stays
    ///   REPLICATED: the conv coefficients are channel-group-local and the projections after
    ///   them need the full hidden — splitting them would force K-split qkv and extra
    ///   all-reduces for ~0.1 ms/layer of reads; the head must see full-dim inputs (the S9F
    ///   garbage-drafts hazard dies by construction).
    ///
    /// The ring KV shrinks to the rank's kv-heads (`[NUM_KV_HEADS/world, RING_STRIDE, hd]` —
    /// compile-time 2056×128 rows, ctx-free by construction post-S10R). Scratch buffers keep
    /// their FULL sizes (the local slices are prefixes — stale tails are never read by any
    /// consumer, same discipline as `upload_chunk`'s m-padding).
    pub fn load_tp(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                   ar: Option<Df2ArCtx>) -> Result<Self> {
        Self::load_tp_pinned(dir, head, embed, max_c, ar, None)
    }

    /// `load_tp` with an explicit artifact sha256 pin override (see `load_pinned`).
    pub fn load_tp_pinned(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                          ar: Option<Df2ArCtx>, sha_pin: Option<&str>) -> Result<Self> {
        Self::load_tp_pinned_v(dir, head, embed, max_c, ar, sha_pin, None)
    }

    /// Wave 2: `load_tp_pinned` with optional vocab-parallel borrowed trunk `lm_head` (`Df2VocabTp`).
    pub fn load_tp_pinned_v(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                            ar: Option<Df2ArCtx>, sha_pin: Option<&str>,
                            vocab_tp: Option<Df2VocabTp>) -> Result<Self> {
        // DFLASH2-GEN: install the artifact geometry (from its config.json) BEFORE anything is
        // sized, then pin it — after this point the process cannot silently re-shape the round.
        crate::dflash2::geom::install_geom_from_dir(dir)?;
        crate::dflash2::geom::pin_geom();
        let pin: Option<&str> = match sha_pin {
            Some("off") => None,
            Some(hex) => Some(hex),
            None => Some(crate::dflash2::REAL_SHA256),
        };
        // PLAN/25 §1a: a baked (NVFP4/FP8 weight-only) artifact loads through the quantized sidecar;
        // the BF16 original keeps its exact loader. PLAN/ROUND_SHARD_W2_WORKDOC.md §3 lifts the old
        // "packed-tile sharding not supported yet" refusal: the sharded branch now slices the PACKED
        // sidecar (load.rs `slice_rows`/`slice_k`) and uploads per-rank through the same
        // `upload_nvfp4`/`upload_fp8` path. The flag stays the gate; a *geometry* that cannot be
        // sharded still refuses loudly below (never a silent redundant round).
        let baked = crate::dflash2::load::is_baked(dir);
        let (art_weights, quant): (crate::dflash2::oracle::Dflash2Weights,
                                   Option<Vec<crate::dflash2::load::QuantTensor>>) = if baked {
            let (a, q) = crate::dflash2::load::load_quantized(dir)?;
            // The BF16 artifact's default pin is the source checkpoint's sha — the baked config
            // carries the same value under df2_quant_source_sha256; honor a requested pin vs it.
            if let Some(p) = pin {
                if p != "off" {
                    // Multi-pin rule (12528992): a published, owner-validated artifact must never
                    // be orphaned by re-pinning. A pin that names a KNOWN published hash accepts
                    // any KNOWN source stamp; an exotic explicit pin stays strict.
                    let pin_known = crate::dflash2::KNOWN_SHA256.iter().any(|k| p.eq_ignore_ascii_case(k));
                    let src_known = crate::dflash2::KNOWN_SHA256.iter().any(|k| q.source_sha256.eq_ignore_ascii_case(k));
                    let ok = q.source_sha256.eq_ignore_ascii_case(p) || (pin_known && src_known);
                    anyhow::ensure!(ok,
                        "baked artifact source sha {} != pin {p} (accepted: KNOWN_SHA256 when the pin is a published hash)", q.source_sha256);
                }
            }
            (a.weights, Some(q.tensors))
        } else {
            let a = crate::dflash2::load::load(dir, pin)?;
            (a.weights, None)
        };
        let w = &art_weights;
        let cfg = crate::dflash2::oracle::Dflash2Config::default();
        let max_pos = max_c + block() + 1;

        // Resolve the shard geometry ONCE (supports ALL Velo-Fabric worlds {2, 3, 4, 6, 8} via
        // KV-head replication + uneven Q-per-KV + 128-aligned MLP intermediate spans).
        let (sharded, shard_rank, world, q0_l, nq_l, kv0_l, nkv_l, ni0_l, ni_l) = match &ar {
            Some(a) => {
                let world = a.world as usize;
                let sr = a.rank as usize;
                anyhow::ensure!(world > 1, "df2 round shard: world {} <= 1", world);
                anyhow::ensure!((0..world).contains(&sr),
                    "df2 round shard: rank {} out of range for world {world}", a.rank);
                let ((q0, nq), (kv0, nkv)) = df2_attn_span(num_heads(), num_kv_heads(), sr, world)
                    .ok_or_else(|| anyhow::anyhow!(
                        "df2 round shard: world {world} cannot partition attn heads {}/{}",
                        num_heads(), num_kv_heads()))?;
                let (ni0, ni) = df2_inter_span(inter(), sr, world)
                    .ok_or_else(|| anyhow::anyhow!(
                        "df2 round shard: world {world} cannot partition inter {}", inter()))?;
                (true, sr, world, q0, nq, kv0, nkv, ni0, ni)
            }
            None => (false, 0, 1, 0, num_heads(), 0, num_kv_heads(), 0, inter()),
        };

        let dev = CudaDevice::new(0).context("CudaDevice")?;
        let stream = fork_blocking_stream(&dev);

        let bptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let mut bfnames = ["rmsnorm_b", "rmsnorm_perhead_b", "rope_b", "gather_rope_b",
            "write_kv_b", "add_residual_b", "silu_mul_b", "kernel_build_id",
            "gemm_mma_fp4_b", "gemm_mma_fp8_b", "embed_gather_fp4_tiled_b", "dequant_fp4_tiled_b",
            "embed_gather_b", "gemm_binv_b", "gemm_bf16_mma_det_b", "gemm_bf16_vec_b"].to_vec();
        // P2: the all-reduce handshake kernels live in gpu_batch.cu (the trunk AR path's module);
        // f32tobf16 lives in gpu_kernels.cu — it joins kfnames below (a name from the wrong
        // module is a load-time CUDA_ERROR_NOT_FOUND, caught live at the first SHARD=on boot).
        if ar.is_some() {
            bfnames.extend(["tp_gate_copy_signal", "tp_wait_add", "tp_wait_add_g",
                "tp_wait_add_4way"]);
        }
        // bf16tof32 lives in gpu_kernels.cu (next to the df2 kernels).
        dev.load_ptx(bptx, "gpu_batch", &bfnames)?;
        crate::gpu::GpuModel::assert_kernel_build_id(&dev, "gpu_batch")?;
        let kptx = Ptx::from_src(crate::ptx_embed::GPU_KERNELS);
        // S5F adds gemm_tiled_b (the S3F large-M ctx GEMM) for the prompt-prime path
        // (prime_window runs fc + per-layer k/v at M = the whole prefill window).
        let kfnames = ["gemm_dsp_b_m8_r4", "gemm_tiled_b", "gqa_attn_band_b", "gqa_attn_band_ring_b",
            "top16_b", "top16_pack_local_b", "df2_merge_top16_b",
            "top64_b", "top64_pack_local_b", "df2_merge_top64_b", "df2_shortlist_remap_ids_b",
            "df2_sel_walk_b", "df2_sel_walk_sample_b",
            "df2_sel_walk64_b", "df2_sel_walk64_sample_b",
            "df2_sel_walk64_cpa_b", "df2_sel_walk64_cpa_sample_b",
            "dwarp_block_in_b", "dwarp_tap_delta_norm_b", "dwarp_delta_scatter_b",
            "dwarp_pair_gate_mod_b", "dwarp_conf_head_b", "dwarp_pack_sample_host_b",
            "dwarp_block_in_packed_b", "conv2_dynamic_packed_b", "write_kv_packed_b",
            "gqa_attn_band_ring_packed_b", "dwarp_pack_mask_cols_b",
            "dwarp_delta_scatter_packed_b", "dwarp_pair_gate_mod_packed_b",
            "dwarp_conf_head_packed_b", "df2_sel_walk64_packed_b",
            "bf16tof32", "conv2_dynamic_b",
            "f32tobf16", "kernel_build_id",
            // F8-CATCHUP two-stage draft head (coarse NVFP4 + exact bf16 re-rank)
            "df2_top256_b", "df2_head_rerank_b",
            // FLASHNEXT-DF2-B: the trunk's hc-mean tap capture (hyper-connection trunks)
            "df2_tap_hcmean_b"];
        dev.load_ptx(kptx, "gpu_kernels", &kfnames)?;
        crate::gpu::GpuModel::assert_kernel_build_id(&dev, "gpu_kernels")?;
        let mut bk = HashMap::new();
        for n in bfnames.iter().chain(kfnames.iter()) {
            let module = if kfnames.contains(n) { "gpu_kernels" } else { "gpu_batch" };
            bk.insert(n.to_string(), dev.get_func(module, n).with_context(|| format!("kernel {n} not in ptx"))?);
        }

        let up_b = |data: &[f32]| -> CudaSlice<bf16> {
            let b: Vec<bf16> = data.iter().map(|&x| bf16::from_f32(x)).collect();
            dev.htod_sync_copy(&b).expect("upload bf16")
        };
        let mut layers = Vec::with_capacity(n_layers());
        for (li, l) in w.layers.iter().enumerate() {
            // P2 shard-at-load (host-side slices BEFORE the bf16 upload — the trunk's proven
            // pattern). Row-major [out, in]: head/row bands are contiguous row slices; the
            // K-split (o/down) takes a per-row column band. Full-K everywhere a band is an
            // OUTPUT band; K-sliced bands produce PARTIAL outputs the all-reduce lands.
            //
            // K1 fix (2026-09-12, found by the A0s gate arm): this arm is the **bf16-domain**
            // shard and must not claim a BAKED artifact. It sliced `l.q_proj` and friends, whose
            // f32 linear fields are EMPTY for a baked draft (the quant arm below says so itself:
            // "never touch them"), so `--df2-round-shard on` + a baked draft panicked on the
            // ranks with `range start index 5242880 out of range for slice of length 0`
            // (round.rs:499) ~31 s into the boot, and the packed-domain shard below (line ~558)
            // was UNREACHABLE. Guard on `quant.is_none()` so the baked case falls through to the
            // packed-domain branch, which is what commit 000951e intended.
            if sharded && quant.is_none() {
                let rows = |v: &[f32], cols: usize, r0: usize, r1: usize| v[r0 * cols..r1 * cols].to_vec();
                let cols = |v: &[f32], rows_n: usize, cols_n: usize, c0: usize, c1: usize| -> Vec<f32> {
                    let mut o = Vec::with_capacity(rows_n * (c1 - c0));
                    for r in 0..rows_n { o.extend_from_slice(&v[r * cols_n + c0..r * cols_n + c1]); }
                    o
                };
                let (rq0, rq1) = (q0_l * head_dim(), (q0_l + nq_l) * head_dim());
                let (rk0, rk1) = (kv0_l * head_dim(), (kv0_l + nkv_l) * head_dim());
                let (ri0, ri1) = (ni0_l, ni0_l + ni_l);
                layers.push(GpuLayer {
                    q_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.q_proj, hidden(), rq0, rq1))),
                    k_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.k_proj, hidden(), rk0, rk1))),
                    k_proj_bf16: None,
                    v_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.v_proj, hidden(), rk0, rk1))),
                    v_proj_bf16: None,
                    o_proj: Df2W::Bf16(upload_bf16(&dev, &cols(&l.o_proj, hidden(), num_heads() * head_dim(), rq0, rq1))),
                    gate_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.gate_proj, hidden(), ri0, ri1))),
                    up_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.up_proj, hidden(), ri0, ri1))),
                    down_proj: Df2W::Bf16(upload_bf16(&dev, &cols(&l.down_proj, hidden(), inter(), ri0, ri1))),
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)),
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)),
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            } else if let Some(q) = &quant {
                // PLAN/25 §1a: the 9 block linears come off the packed sidecar (MMA-repacked at
                // upload); k/v keep BF16 twins for prime_window; norms/bases come off the kept
                // bf16 side (the f32 struct's linear fields are EMPTY here — never touch them).
                // PLAN/ROUND_SHARD_W2_WORKDOC.md §3.1: when `sharded`, every packed tensor is
                // sliced in the PACKED domain first (M-band = row slice; K-band = aligned byte
                // slice) and the bf16 k/v twins are row-sliced with them (§3.2: a replicated twin
                // would still compute full k/v and throw the rest away).
                let _ = l;
                use crate::dflash2::load::QuantTensor as QT;
                let pick = |name: &str| -> QT {
                    q.iter().find(|t| t.name() == name)
                        .unwrap_or_else(|| panic!("baked artifact missing packed tensor {name}"))
                        .clone()
                };
                let up4 = |t: QT| -> Df2W {
                    match t {
                        QT::Nvfp4(p) => Df2W::Nvfp4(upload_nvfp4(&dev, &p)),
                        QT::Fp8(p) => Df2W::Fp8(upload_fp8(&dev, &p)),
                    }
                };
                let sl_rows = |t: QT, r0: usize, r1: usize| -> QT {
                    match t { QT::Nvfp4(p) => QT::Nvfp4(p.slice_rows(r0, r1)),
                              QT::Fp8(p) => QT::Fp8(p.slice_rows(r0, r1)) }
                };
                let sl_k = |t: QT, k0: usize, k1: usize| -> QT {
                    match t { QT::Nvfp4(p) => QT::Nvfp4(p.slice_k(k0, k1)),
                              QT::Fp8(p) => QT::Fp8(p.slice_k(k0, k1)) }
                };
                let ln = |sfx: &str| format!("layers.{li}.{sfx}");
                let attn_pfx = if is_dwarp_v1() { "" } else { "self_attn." };
                let mlp_pfx = if is_dwarp_v1() { "" } else { "mlp." };
                let la = |s: &str| ln(&format!("{attn_pfx}{s}"));
                let lm = |s: &str| ln(&format!("{mlp_pfx}{s}"));
                if sharded {
                    let rows16 = |v: &[f32], cols: usize, r0: usize, r1: usize| -> Vec<f32> {
                        assert!(r1 <= v.len() / cols, "bf16 twin slice {r0}..{r1} out of range");
                        v[r0 * cols..r1 * cols].to_vec()
                    };
                    let (rq0, rq1) = (q0_l * head_dim(), (q0_l + nq_l) * head_dim());
                    let (rk0, rk1) = (kv0_l * head_dim(), (kv0_l + nkv_l) * head_dim());
                    let (ri0, ri1) = (ni0_l, ni0_l + ni_l);
                    layers.push(GpuLayer {
                        q_proj: up4(sl_rows(pick(&la("q_proj.weight")), rq0, rq1)),
                        k_proj: up4(sl_rows(pick(&la("k_proj.weight")), rk0, rk1)),
                        k_proj_bf16: Some(upload_bf16(&dev, &rows16(&l.k_proj, hidden(), rk0, rk1))),
                        v_proj: up4(sl_rows(pick(&la("v_proj.weight")), rk0, rk1)),
                        v_proj_bf16: Some(upload_bf16(&dev, &rows16(&l.v_proj, hidden(), rk0, rk1))),
                        o_proj: up4(sl_k(pick(&la("o_proj.weight")), rq0, rq1)),
                        gate_proj: up4(sl_rows(pick(&lm("gate_proj.weight")), ri0, ri1)),
                        up_proj: up4(sl_rows(pick(&lm("up_proj.weight")), ri0, ri1)),
                        down_proj: up4(sl_k(pick(&lm("down_proj.weight")), ri0, ri1)),
                        q_norm: upload_norm(&dev, &l.q_norm),
                        k_norm: upload_norm(&dev, &l.k_norm),
                        input_ln: upload_norm(&dev, &l.input_ln),
                        post_ln: upload_norm(&dev, &l.post_ln),
                        attn_kp: up4(pick(&ln("attention_conv.kernel_projection.weight"))),
                        attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                        mlp_kp: up4(pick(&ln("mlp_conv.kernel_projection.weight"))),
                        mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                    });
                    continue;
                }
                layers.push(GpuLayer {
                    q_proj: up4(pick(&la("q_proj.weight"))),
                    k_proj: up4(pick(&la("k_proj.weight"))),
                    k_proj_bf16: Some(up_b(&l.k_proj)),
                    v_proj: up4(pick(&la("v_proj.weight"))),
                    v_proj_bf16: Some(up_b(&l.v_proj)),
                    o_proj: up4(pick(&la("o_proj.weight"))),
                    gate_proj: up4(pick(&lm("gate_proj.weight"))),
                    up_proj: up4(pick(&lm("up_proj.weight"))),
                    down_proj: up4(pick(&lm("down_proj.weight"))),
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: up4(pick(&ln("attention_conv.kernel_projection.weight"))),
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: up4(pick(&ln("mlp_conv.kernel_projection.weight"))),
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            } else {
                layers.push(GpuLayer {
                    q_proj: Df2W::Bf16(upload_bf16(&dev, &l.q_proj)),
                    k_proj: Df2W::Bf16(upload_bf16(&dev, &l.k_proj)),
                    k_proj_bf16: None,
                    v_proj: Df2W::Bf16(upload_bf16(&dev, &l.v_proj)),
                    v_proj_bf16: None,
                    o_proj: Df2W::Bf16(upload_bf16(&dev, &l.o_proj)),
                    gate_proj: Df2W::Bf16(upload_bf16(&dev, &l.gate_proj)),
                    up_proj: Df2W::Bf16(upload_bf16(&dev, &l.up_proj)),
                    down_proj: Df2W::Bf16(upload_bf16(&dev, &l.down_proj)),
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)),
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)),
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            }
        }
        let glob = match &quant {
            Some(q) => {
                let p = q.iter().find(|t| t.name() == "fc.weight").expect("baked: fc.weight packed");
                let fc_w = match p {
                    crate::dflash2::load::QuantTensor::Nvfp4(p) => Df2W::Nvfp4(upload_nvfp4(&dev, p)),
                    crate::dflash2::load::QuantTensor::Fp8(p) => Df2W::Fp8(upload_fp8(&dev, p)),
                };
                GpuGlobal {
                    fc: fc_w,
                    fc_bf16: Some(up_b(&w.fc)),
                    hidden_norm: upload_norm(&dev, &w.hidden_norm),
                    norm: upload_norm(&dev, &w.norm),
                }
            }
            None => GpuGlobal {
                fc: Df2W::Bf16(upload_bf16(&dev, &w.fc)),
                fc_bf16: None,
                hidden_norm: upload_norm(&dev, &w.hidden_norm),
                norm: upload_norm(&dev, &w.norm),
            },
        };
        let hp_w = up_b(&w.hidden_projection);
        let pred_cb = up_b(&w.predecessor_codebook);
        let succ_cb = up_b(&w.successor_codebook);
        anyhow::ensure!(head.is_some(), "Df2Round needs the trunk's lm_head (df2_borrow)");
        anyhow::ensure!(embed.is_some(), "Df2Round needs the trunk's embed (df2_borrow)");

        let inv = crate::dflash2::mirror::inv_freq(&cfg);
        let (cos_t, sin_t) = crate::dflash2::mirror::rope_tables(&cfg, &inv, max_pos);
        let cos_table = dev.htod_sync_copy(&cos_t)?;
        let sin_table = dev.htod_sync_copy(&sin_t)?;

        let dev2 = dev.clone();
        let alloc_z = move |n: usize| dev2.alloc_zeros::<bf16>(n).expect("alloc bf16");
        let dev3 = dev.clone();
        let alloc_zf = move |n: usize| dev3.alloc_zeros::<f32>(n).expect("alloc f32");
        let dev4 = dev.clone();
        let alloc_zi = move |n: usize| dev4.alloc_zeros::<i32>(n).expect("alloc i32");
        let dev5 = dev.clone();
        let dev6 = dev.clone();
        let mut k_ring = Vec::with_capacity(n_layers());
        let mut v_ring = Vec::with_capacity(n_layers());
        // P7-TP2: the ring KV is read partially before its rows are written (block-16 decode
        // spans ahead of the ring head). alloc_zeros does NOT zero (AGENTS §2.2) — at TP=1 the
        // stale bytes were locally deterministic so every gate stayed green, but the two TP
        // ranks hold DIFFERENT stale bytes and the first mtp-round digest diverges (agree()
        // FAIL at lockstep step 8, run-varying digests = uninitialized reads). Zero the whole
        // ring at install: both ranks read identical zeros wherever a row is unwritten.
        // (~21 MB one-time boot cost.)
        let ring_zero = vec![bf16::default(); nkv_l * ring_stride() * head_dim()];
        for _ in 0..n_layers() {
            // P2: the ring holds ONLY this rank's kv-heads post-shard (heads are independent —
            // no cross-rank attention traffic; the ring rows stay compile-time 2056×128,
            // ctx-free by construction post-S10R).
            k_ring.push(dev.htod_sync_copy(&ring_zero)?);
            v_ring.push(dev.htod_sync_copy(&ring_zero)?);
        }
        // Explicit zeroing of the persistent buffers a first round might read partially
        // (AGENTS §2.2: alloc_zeros does NOT zero).
        let zero8: Vec<bf16> = vec![bf16::default(); tap_concat_dim() * block()];
        let staging = dev.htod_sync_copy(&zero8)?;
        let blk = BlkScratch {
            h: alloc_z(hidden() * block()),
            normed: alloc_z(hidden() * block()),
            x_conv: alloc_z(hidden() * block()),
            dyn_attn: alloc_z(2 * conv_kernel() * conv_groups() * block()),
            q: alloc_z(num_heads() * head_dim() * block()),
            k: alloc_z(num_kv_heads() * head_dim() * block()),
            v: alloc_z(num_kv_heads() * head_dim() * block()),
            attn: alloc_z(num_heads() * head_dim() * block()),
            attn_out: alloc_z(hidden() * block()),
            fin: alloc_z(hidden() * block()),
            normed2: alloc_z(hidden() * block()),
            x_conv2: alloc_z(hidden() * block()),
            dyn_mlp: alloc_z(2 * conv_kernel() * conv_groups() * block()),
            gate: alloc_z(inter() * block()),
            up: alloc_z(inter() * block()),
            mlp_out: alloc_z(hidden() * block()),
            fin2: alloc_z(hidden() * block()),
            // gemm_dsp (m8) reads 8 columns starting at col 1 (Pass-1) or col 2 (Pass-2 B=4):
            // allocate `block() + 2` zero-padded rows so col 2..10 is strictly in bounds even at block=8.
            h_final: dev6.htod_sync_copy(&vec![bf16::default(); hidden() * (block() + 2)])
                .expect("h_final zeroed guard rows"),
            cos8: alloc_zf(block() * head_dim()),
            sin8: alloc_zf(block() * head_dim()),
            slot_ids: dev.htod_sync_copy(&vec![0i32; block()])?,
        };
        let pos_blk: Vec<i32> = (0..block()).map(|b| b as i32).collect();
        let pos_blk = dev.htod_sync_copy(&pos_blk)?;
        let wrow_blk: Vec<i32> = (0..block()).map(|b| (ring() + b) as i32).collect();
        let wrow_blk = dev.htod_sync_copy(&wrow_blk)?;
        let wrow_ctl: Vec<i32> = (0..block()).map(|b| b as i32).collect();
        let wrow_ctl = dev.htod_sync_copy(&wrow_ctl)?;
        let toks_blk = dev.htod_sync_copy(&vec![0i32; block()])?;

        dev.synchronize()?;
        if sharded {
            eprintln!("[df2] round SHARDED across {world} ranks (rank {shard_rank}): \
                       qkv/gate/up col-split ({}q/{}kv heads, {} inter rows/rank), o/down K-split, \
                       ring KV [{} x {} x {}]/layer, 2 all-reduce sites/layer on the round stream",
                      nq_l, nkv_l, ni_l, nkv_l, ring_stride(), head_dim());
        }
        let sel_k = selector_top_k();
        anyhow::ensure!(sel_k == 16 || sel_k == 64, "unsupported df2 selector_top_k={sel_k} (expected 16 or 64)");
        let dwarp: Option<DwarpDev> = if let Some(dw) = &w.dwarp {
            let h_dim = hidden();
            let r_dim = selector_rank();
            let dr_dim = delta_rank();
            // Precompute tanh(bf16(edit_gate)) matching qwen4_dwarp_model.py:351
            let gate_tanh: Vec<f32> = dw.edit_gate.iter()
                .map(|&g| bf16::from_f32(g).to_f32().tanh())
                .collect();
            // Split pair_gate.weight [R, H + DR + 16] into [R, H], [R, DR], [R, 16]
            let pg_cols = h_dim + dr_dim + 16;
            let mut pg_h_v = Vec::with_capacity(r_dim * h_dim);
            let mut pg_d_v = Vec::with_capacity(r_dim * dr_dim);
            let mut pg_s_v = Vec::with_capacity(r_dim * 16);
            for r in 0..r_dim {
                let row = &dw.pair_gate_w[r * pg_cols..(r + 1) * pg_cols];
                pg_h_v.extend_from_slice(&row[..h_dim]);
                pg_d_v.extend_from_slice(&row[h_dim..h_dim + dr_dim]);
                pg_s_v.extend_from_slice(&row[h_dim + dr_dim..pg_cols]);
            }
            let mut conf_meta_host = vec![bf16::default(); 144];
            for (idx, &v) in dw.conf_fc1_b.iter().take(64).enumerate() {
                conf_meta_host[idx] = bf16::from_f32(v);
            }
            for (idx, &v) in dw.conf_fc2_w.iter().take(64).enumerate() {
                conf_meta_host[64 + idx] = bf16::from_f32(v);
            }
            if let Some(&b2) = dw.conf_fc2_b.first() {
                conf_meta_host[128] = bf16::from_f32(b2);
            }
            let conf_hdr = [h_dim as i32, r_dim as i32, dr_dim as i32, ring() as i32, block() as i32];
            for (idx, &v) in conf_hdr.iter().enumerate() {
                let bits = v as u32;
                conf_meta_host[130 + idx * 2] = bf16::from_bits((bits & 0xFFFF) as u16);
                conf_meta_host[130 + idx * 2 + 1] = bf16::from_bits((bits >> 16) as u16);
            }
            let mut dw_dev = DwarpDev {
                slot_pos_embed: up_b(&dw.slot_pos_embed),
                commit_embed: up_b(&dw.commit_embed),
                edit_gate_tanh: up_b(&gate_tanh),
                edit_proj: up_b(&dw.edit_proj),
                delta_down: up_b(&dw.delta_down),
                pg_w_h: up_b(&pg_h_v),
                pg_w_d: up_b(&pg_d_v),
                pg_w_s: up_b(&pg_s_v),
                pg_bias: up_b(&dw.pair_gate_b),
                conf_fc1_w_dev: up_b(&dw.conf_fc1_w),
                conf_meta_dev: dev.htod_sync_copy(&conf_meta_host)?,
                conf_probs: alloc_zf(levels()),
                samp_fc1_w: dw.samp_fc1_w.clone(),
                samp_fc1_b: dw.samp_fc1_b.clone(),
                samp_fc2_w: dw.samp_fc2_w.clone(),
                samp_fc2_b: dw.samp_fc2_b.clone(),
                samp_to_h: dw.samp_to_h.clone(),
                delta_ring: dev.htod_sync_copy(&vec![bf16::default(); ring() * dr_dim])?,
                delta_raw: alloc_z(h_dim * block()),
                delta_tmp: alloc_z(dr_dim * block()),
                carry_toks: dev.htod_sync_copy(&vec![0i32; block()])?,
                is_carry: dev.htod_sync_copy(&vec![0i32; block()])?,
                pass2_is_carry: dev.htod_sync_copy(&[0i32, 2, 0, 0])?,
                carry_emb: alloc_z(h_dim * block()),
                edit_proj_out: alloc_z(h_dim * block()),
                s16: dev.htod_sync_copy(&vec![bf16::default(); 16])?,
                samp_h: dev.htod_sync_copy(&vec![bf16::default(); h_dim])?,
                pg_h: alloc_z(r_dim * block()),
                last_samp_key: None,
                host_s16: Vec::with_capacity(16),
                host_samp_h: Vec::with_capacity(h_dim),
                host_carry_toks: vec![0i32; block()],
                host_is_carry: vec![0i32; block()],
            };
            // Pre-populate greedy (T=0.0, top_p=1.0) sampler conditioning so even unconditioned
            // probes read exact initialized device tensors.
            dw_dev.encode_sampler_host(0.0, 1.0);
            dev.htod_sync_copy_into(&dw_dev.host_s16, &mut dw_dev.s16)?;
            dev.htod_sync_copy_into(&dw_dev.host_samp_h, &mut dw_dev.samp_h)?;
            crate::reprintln!(
                "[df2] DWarp ENGAGED ({}): block={} (K={}), top-{}, delta_rank={}, edit={:?}, adapt={}, tree={}, pass2={}, dual_block={}, cpa={}, dfly2={}",
                if is_dwarp_v3() { "qwen4-dwarp-v3" } else { "qwen4-dwarp-v1" },
                block(), levels(), sel_k, dr_dim,
                crate::dflash2::dwarp_edit_mode(),
                if crate::dflash2::dwarp_adapt_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_tree_adapt_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_tree_pass2_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_dual_block_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_cpa_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_dfly2_enabled() { "on" } else { "off" },
            );
            Some(dw_dev)
        } else {
            None
        };

        let logits_rows = vocab_tp.as_ref().map_or(vocab(), |vt| vt.v_local);
        let narrow: Option<NarrowSpecDev> = if is_narrow_spec() {
            let dw = w.dwarp.as_ref().expect("NarrowSpec requires DWarp weights");
            let d_draft = hidden();
            let d_trunk = trunk_hidden();
            anyhow::ensure!(
                dw.embed_proj.len() == d_draft * d_trunk && dw.head_proj.len() == d_trunk * d_draft,
                "NarrowSpec adapter shape mismatch: embed_proj={} head_proj={} expected {}x{}",
                dw.embed_proj.len(), dw.head_proj.len(), d_draft, d_trunk
            );
            let embed_proj = up_b(&dw.embed_proj);
            let head_proj = up_b(&dw.head_proj);
            let cols_pad = block().max(8);
            let emb_trunk_scratch = alloc_z(d_trunk * cols_pad);
            let h_up_scratch = alloc_z(d_trunk * cols_pad);
            // Load-time folded lm_head (`F = W_lm_head [v_rows, d_trunk] @ head_proj [d_trunk, d_draft]`):
            // whenever a raw BF16 trunk head is borrowed, fold it ONCE via cuBLAS so every draft step
            // reads only `d_draft / d_trunk` (e.g. 25%) of the LM-head bytes!
            let folded_head = if let Some(BorrowedW::Bf16 { ptr: w_ptr }) = head {
                let fh = dev.alloc_zeros::<bf16>(logits_rows * d_draft)?;
                let blas = cudarc::cublas::CudaBlas::new(dev.clone())?;
                unsafe {
                    blas.set_stream(Some(&stream))?;
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    cudarc::cublas::sys::cublasGemmEx(
                        *blas.handle(),
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        d_draft as i32,
                        logits_rows as i32,
                        d_trunk as i32,
                        &alpha as *const f32 as *const _,
                        *head_proj.device_ptr() as *const _,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                        d_draft as i32,
                        w_ptr as *const _,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                        d_trunk as i32,
                        &beta as *const f32 as *const _,
                        *fh.device_ptr() as *mut _,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                        d_draft as i32,
                        cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    );
                }
                dev.synchronize()?;
                Some(fh)
            } else {
                None
            };
            crate::reprintln!(
                "[df2] NarrowSpec ENGAGED (d_draft={d_draft}, d_trunk={d_trunk}, folded_head={}, v_rows={logits_rows})",
                folded_head.is_some()
            );
            Some(NarrowSpecDev {
                embed_proj,
                head_proj,
                emb_trunk_scratch,
                h_up_scratch,
                folded_head,
            })
        } else {
            None
        };
        let tp_top16_stage = vocab_tp.as_ref().map(|vt| {
            dev5.alloc_zeros::<u64>(vt.world * levels() * sel_k).expect("alloc tp_top16_stage")
        });
        if let Some(vt) = &vocab_tp {
            crate::reprintln!("[df2] vocab-parallel head ENGAGED (world={}, rank={}, v_off={}, v_local={}) — 1-RTT {}B top-{} gather",
                      vt.world, vt.rank, vt.v_off, vt.v_local, levels() * sel_k * 8, sel_k);
        }
        let blas = cudarc::cublas::CudaBlas::new(dev5.clone()).context("df2 cublas init")?;
        unsafe { blas.set_stream(Some(&stream)).context("df2 cublas set_stream")?; }
        let mut me = Self {
            dev, stream, bk, layers, glob, hp_w, pred_cb, succ_cb, head, embed,
            cos_table, sin_table, k_ring, v_ring, nprev: 0, ring_slot: None, ring_len: 0,
            slot_rings: Vec::new(),
            prompt_rings: Vec::new(),
            pending_taps: Vec::new(),
            slot_ring_bank_enabled: false,
            slot_ring_swaps: 0,
            staging,
            sink: None,
            mask_ovr_row: None,
            mask_ovr_toks: None,
            th_raw: alloc_z(hidden() * block()),
            th: alloc_z(hidden() * block()),
            kc: alloc_z(num_kv_heads() * head_dim() * block()),
            vc: alloc_z(num_kv_heads() * head_dim() * block()),
            cos_c: alloc_zf(block() * head_dim()),
            sin_c: alloc_zf(block() * head_dim()),
            pos_c: alloc_zi(block()),
            wrow_c: alloc_zi(block()),
            slot_c: dev5.htod_sync_copy(&vec![0i32; block()])?,
            blk, pos_blk, wrow_blk, wrow_ctl, toks_blk,
            logits: alloc_z(logits_rows * levels()),
            coarse_idx: dev5.alloc_zeros::<u32>(levels() * 256).expect("alloc coarse_idx"),
            // [toks(B) | pos(B) | ntot(1) | anchor(1) | seeds(L+4) | carry_toks(B) | is_carry(B)]
            h2d_stage: dev5.alloc_zeros::<i32>(4 * block() + 2 + levels() + 4).expect("alloc h2d_stage"),
            out_vals: alloc_zf(levels() * sel_k),
            out_ids: dev5.alloc_zeros::<u32>(levels() * sel_k).expect("alloc u32"),
            hp_bf16: alloc_z(selector_rank() * block()),  // the hp GEMM is launched per m8 tile; block() cols
            hp_f32: alloc_zf(selector_rank() * block()),
            unary_ctl: alloc_zf(levels() * sel_k),
            walk_tokens: dev5.alloc_zeros::<u32>(levels()).expect("alloc u32"),
            ctl_attn_ref: alloc_z(num_heads() * head_dim() * block()),
            ctl_attn: alloc_z(num_heads() * head_dim() * block()),
            walk_scores: alloc_zf(levels() * sel_k),
            walk_out_tok: dev5.alloc_zeros::<u32>(levels() + levels() * sel_k).expect("alloc u32"),
            walk_out_q: alloc_zf(levels() + levels() * sel_k),
            walk_b_tok: dev5.alloc_zeros::<u32>(4 + 4 * sel_k).expect("alloc walk_b_tok"),
            walk_b_q: alloc_zf(4 + 4 * sel_k),
            sample_host_pack: dev5.alloc_zeros::<u32>(11 * levels() + 2 * sel_k).expect("alloc sample_host_pack"),
            // slots [levels..levels+4) hold (temp_bits, top_k, top_p_bits, min_p_bits) for graphed sampled walks.
            walk_seeds: dev5.alloc_zeros::<u32>(levels() + 4).expect("alloc u32"),
            max_c,
            ntot_dev: 0,
            anchor_dev: 0,
            round_graph: None,
            round_graph_sample: None,
            round_graph_edit: None,
            round_graph_sample_edit: None,
            round_graph_b8: None,
            round_graph_b8_edit: None,
            round_graph_sample_b8: None,
            round_graph_sample_b8_edit: None,
            round_graph_b4_greedy: None,
            round_graph_b4_sample: None,
            round_graph_b4_packed: None,
            round_graph_b4_packed_edit: None,
            round_graph_sample_b4_packed: None,
            round_graph_sample_b4_packed_edit: None,
            pos_at: None,
            inject_graphs: std::collections::HashMap::new(),
            ntot_buf: None,
            anchor_buf: None,
            ar,
            nq_l,
            nkv_l,
            ni_l,
            vocab_tp,
            tp_top16_stage,
            dwarp,
            narrow,
            dfly2_qsa_sel_ptr: 0,
            dfly2_qsa_pos_ptr: 0,
            packed: None,
            blas,
        };
        // DFLASH2-GEN (mask sub-item): measure the trunk's quantized mask row against the
        // artifact's shipped BF16 copy ONCE at boot; logs, never fails the load.
        me.mask_row_check(dir);
        Ok(me)
    }

}
