use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::process::Command;

/// Compile every kernel the binary actually loads at runtime, and FAIL LOUDLY if nvcc does.
///
/// This file used to compile four .cu files that nothing loads (gemm_nvfp4, fused_decode, rms_norm,
/// silu_gate) while skipping the only two that `GpuModel::load` actually reads -- gpu_batch.ptx and
/// gpu_kernels.ptx. So `cargo build` did not rebuild the main kernel file. A .cu edit was invisible
/// until someone remembered to run nvcc by hand, and the resulting binary ran OLD KERNELS against NEW
/// launch parameters. That is not a theoretical hazard: it cost a debugging cycle on the day this was
/// written, when a rewritten kernel that uses no shared memory was launched with smem=0 while the
/// stale PTX still contained the version that writes to it -- CUDA_ERROR_ILLEGAL_ADDRESS, and the
/// deployed stable_build was silently running pre-fix kernels.
///
/// It also swallowed nvcc failures with an eprintln and let the build go green on the stale PTX.
/// A kernel that does not compile is now a build error, as it should always have been.
fn main() {
    println!("cargo:rustc-env=CUDA_ARCH=sm_121");
    println!("cargo:rustc-env=CUDA_ARCHITECTURES=121");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cudart");

    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    println!("cargo:include={}/include", cuda_home);

    // ---- TP=2 comm transport shim (native/net_shim.c): flat C ABI over libibverbs + cudaHostAlloc ----
    // Keeps ibverbs struct complexity in C; src/net.rs is a thin FFI. Links libibverbs (data plane) and
    // cudart (already linked) for cudaHostAlloc. Compiled into the crate; a compile error fails the build.
    println!("cargo:rerun-if-changed=native/net_shim.c");
    // SPLIT1 Wave 3: net_shim.c is include-split (`native/net_shim/*.inc`, one translation unit).
    for f in net_shim_sections() { println!("cargo:rerun-if-changed={f}"); }
    println!("cargo:rerun-if-changed=native/tp_doorbell.h");
    cc::Build::new()
        .file("native/net_shim.c")
        .include("native")
        .include(format!("{cuda_home}/include"))
        .flag("-O3")
        .warnings(false)
        .compile("net_shim");
    println!("cargo:rustc-link-lib=ibverbs");
    println!("cargo:rustc-link-lib=mlx5");

    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let kernel_dir = PathBuf::from("kernels");
    let out_dir = PathBuf::from("src/ptx");
    let _ = std::fs::create_dir_all(&out_dir);

    // Exactly the modules gpu.rs loads. If you add a load_ptx, add it here.
    // mxfp4_bench.cu is the Phase-0 standalone OMMA microbench (probe-only, loaded lazily by
    // --probe-mxfp4): the mxf4nvf4 mma and cvt.e2m1x2 are sm_121a family-specific features that
    // plain sm_121 REJECTS, so it gets its own arch per file (the serving manifest stays sm_121
    // and byte-identical — the non-destruction contract).
    let kernels = [
        ("gpu_batch.cu", "gpu_batch.ptx", "sm_121a"),
        ("gpu_kernels.cu", "gpu_kernels.ptx", "sm_121"),
        ("gpu_dsv4.cu", "gpu_dsv4.ptx", "sm_121"),
        ("gpu_dsv4_attn.cu", "gpu_dsv4_attn.ptx", "sm_121"),
        ("gpu_dsv4_comp.cu", "gpu_dsv4_comp.ptx", "sm_121"),
        ("gpu_dflash.cu", "gpu_dflash.ptx", "sm_121"),
        ("gpu_dspark.cu", "gpu_dspark.ptx", "sm_121"),
        ("gpu_vision.cu", "gpu_vision.ptx", "sm_121"),
        ("mxfp4_bench.cu", "mxfp4_bench.ptx", "sm_121a"),
        ("gpu_mxfp4.cu", "gpu_mxfp4.ptx", "sm_121a"),
        ("gpu_mxfp4_moe.cu", "gpu_mxfp4_moe.ptx", "sm_121a"),
        // PR veloGB10#4: NVFP4 W4A4 prefill kernels. Self-contained module (own helpers,
        // own kernel_build_id), sm_121a like the other mxf4nvf4 OMMA users.
        ("gpu_w4a4.cu", "gpu_w4a4.ptx", "sm_121a"),
        // S-A3-c: EXL3 weight-path GEMM (trellis decode fused into fp16 HMMA).
        // Probe/bench-only module — loaded lazily by --probe-exl3-kernel / --probe-exl3-binv /
        // --bench-exl3-gemm (mxfp4_bench precedent); NOT in the serving manifest.
        // sm_121: fp16 mma.m16n8k16 + dp4a are baseline CC 12.1.
        ("exl3_bench.cu", "exl3_bench.ptx", "sm_121"),
        // CF-P1g (4.05 bpw): the same source with a `case 6` in every bit-width switch (see the file).
        // NAIVE (PLAN/NAIVE_N05_PORT.md S3): the Naive-N0.5-Flash family module — copies of the EXL3
        // kernels with half-integer trellis rates; loaded by src/naive/gpu.rs only.
        ("gpu_naive.cu", "gpu_naive.ptx", "sm_121"),
        // NAIVE S8: the DSpark drafter round (plain f16 weights, small-M mma GEMM, Markov + confidence);
        // loaded by src/naive/drafter_gpu.rs only.
        ("gpu_naive_draft.cu", "gpu_naive_draft.ptx", "sm_121"),
        // DSV41 (PLAN/DSV41_PLAN_2026-11-18.md, leg I0): the DeepSeek-V4.1-Flash module; its sections are
        // kernels/gpu_dsv41/*.cuh (bands per leg, see the .cu). sm_121a for the FP4 / FP8 block-scaled MMA.
        ("gpu_dsv41.cu", "gpu_dsv41.ptx", "sm_121a"),
        // FP4L (PLAN/FP4L_DESIGN.md): nvidia/Qwen3.8-Flash-Next-FP4-Local weight kernels (MXFP8 W8A16,
        // f16-weight, NVFP4 experts) for the EXL3 trunk; sm_121a for the e2m1x2 -> f16x2 cvt (SM12x family form).
        ("gpu_fp4l.cu", "gpu_fp4l.ptx", "sm_121a"),
        // INKLING2 (PLAN/INKLING2_MINI_PORT.md): the Inkling-2 family module; sections are kernels/gpu_inkling2/*.cuh
        // (bands per leg, see the .cu). sm_121a for the FP4 / FP8 expert paths. Loaded by src/inkling2/gpu/ only.
        ("gpu_inkling2.cu", "gpu_inkling2.ptx", "sm_121a"),
        // GEMMA4: Google Gemma 4 family module (kernels/gpu_gemma4/*.cuh, sm_121a PDL). Loaded by src/gemma4/gpu/ only.
        ("gpu_gemma4.cu", "gpu_gemma4.ptx", "sm_121a"),
        // LING32: inclusionAI/Ling-3.2-air (`bailing_moe_v3_vl`) module (ModelOpt MXFP8+NVFP4 + Stock FP8-b128 + KDA + Gated MLA).
        ("gpu_ling32.cu", "gpu_ling32.ptx", "sm_121a"),
        // ERGO: Amazon-FMR/Ergo (1.1T / 55B MXFP4 MoE) + Amazon-FMR/Ergo-dspark (3.24B block-8 DSpark) module.
        ("gpu_ergo.cu", "gpu_ergo.ptx", "sm_121a"),
        // MINICPM5: openbmb/MiniCPM5-15B-A2.5B (Asym-TFQ5 + Raw BF16) + DotH-DWarp-v1 (block-16 Markov/Conf/Edit/Tree) module.
        ("gpu_minicpm5.cu", "gpu_minicpm5.ptx", "sm_121a"),
        // FLINT: RecursiveSI/flint-v1.1 & flint-v1.1-nvfp4 (`model_type: "flint"`, ModelOpt NVFP4 + Lossless BF12/BF16 + SWA/Full + Sinks).
        ("gpu_flint.cu", "gpu_flint.ptx", "sm_121a"),
        // KIMI31: moonshotai/Kimi-K3.1-Pro (`kimi_k31` / `kimi_linear`) module (EXL3 MCG/MUL1 + BF16 + AttnRes + KDA + DSA + BF12 + SiTU + MoonViT + DSpark).
        ("gpu_kimi31.cu", "gpu_kimi31.ptx", "sm_121a"),
    ];

    for (src_name, _, _) in &kernels {
        println!("cargo:rerun-if-changed={}", kernel_dir.join(src_name).display());
        // SPLIT1 Wave 3: a .cu may be an include-split (`kernels/<stem>/*.cuh`); every section file is a source too.
        for f in kernel_sections(src_name) { println!("cargo:rerun-if-changed={f}"); }
    }
    println!("cargo:rerun-if-changed=build.rs");

    // ---- Make a stale PTX STRUCTURALLY IMPOSSIBLE, not merely checked ----
    //
    // A deploy is three files (binary + two PTX) and the PTX is loaded from disk at runtime, so a
    // fresh binary can sit next to old kernels. That shipped once: new Rust launched an old kernel and
    // the result was CUDA_ERROR_ILLEGAL_ADDRESS from correct code. scripts/deploy.sh checks it, but a
    // procedural check only protects the paths it is run on.
    //
    // So: hash the exact .cu bytes we are about to compile, bake that ID into the PTX as a global, and
    // have GpuModel::load assert the PTX's ID equals the one compiled into the binary. Now a mismatched
    // pair fails LOUDLY at startup, on any box, however it was assembled -- including ones this repo's
    // deploy script never touched.
    let mut hasher = DefaultHasher::new();
    for (src_name, _, _) in &kernels {
        std::fs::read(kernel_dir.join(src_name))
            .unwrap_or_else(|e| panic!("cannot read kernels/{src_name}: {e}"))
            .hash(&mut hasher);
        // SPLIT1 Wave 3: the section files of an include-split .cu are part of its text (sorted path = include
        // order). Without them a .cuh edit would leave KERNEL_BUILD_ID unchanged -- the stale-PTX hazard above.
        for f in kernel_sections(src_name) {
            std::fs::read(&f).unwrap_or_else(|e| panic!("cannot read {f}: {e}")).hash(&mut hasher);
        }
    }
    // gpu_batch.cu #includes native/tp_doorbell.h (the TP=2 wire layout, shared with net_shim.c). It is
    // NOT a .cu, so hashing only the kernel sources would let an offset change slip through with an
    // unchanged build ID -- exactly the stale-PTX failure this scheme exists to prevent.
    std::fs::read("native/tp_doorbell.h")
        .expect("cannot read native/tp_doorbell.h")
        .hash(&mut hasher);
    let build_id = format!("{:016x}", hasher.finish());
    println!("cargo:rustc-env=KERNEL_BUILD_ID={build_id}");

    // ---- TUNE T0 (PLAN/AUTOTUNE_DESIGN.md §7.2): TUNE_BUILD_ID, the autotune table's build stamp ----
    // Narrower than SOURCE_BUILD_ID (every src/*.rs, so a server.rs edit would needlessly invalidate
    // a tuned table): a content hash over exactly the files that decide kernel code and decode-graph
    // composition. FNV-1a 64 over (name, len, bytes) — a stable algorithm, NOT std's DefaultHasher,
    // so a toolchain upgrade can never alias or silently change it. Missing files hash as absent.
    {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |b: &[u8]| {
            for &x in b {
                h ^= x as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        // T2 (review): + the files that decide which graphs are captured and how (the WP27 capture
        // DAG, the DHEAD draft tail, the served posture / precapture in exl3_serve, MODULE_FNS and
        // smem opt-ins in exl3_bench).
        // SPLIT1 Wave 3: exl3_bench.cu / gpu_batch.cu are include-split; their section files decide kernel code too.
        let mut tune_files: Vec<String> = ["kernels/exl3_bench.cu", "kernels/gpu_batch.cu"].iter().map(|s| s.to_string()).collect();
        tune_files.extend(kernel_sections("exl3_bench.cu"));
        tune_files.extend(kernel_sections("gpu_batch.cu"));
        tune_files.extend(["native/tp_doorbell.h",
                  "src/exl3_forward/mod.rs",
                  "src/exl3_forward/attn.rs",
                  "src/exl3_forward/attn_gates.rs",
                  "src/exl3_forward/bench.rs",
                  "src/exl3_forward/chain.rs",
                  "src/exl3_forward/consts.rs",
                  "src/exl3_forward/cublaslt.rs",
                  "src/exl3_forward/df2.rs",
                  "src/exl3_forward/draft.rs",
                  "src/exl3_forward/forward_step.rs",
                  "src/exl3_forward/graph_keys.rs",
                  "src/exl3_forward/hc.rs",
                  "src/exl3_forward/ladder.rs",
                  "src/exl3_forward/lmh.rs",
                  "src/exl3_forward/load.rs",
                  "src/exl3_forward/moe.rs",
                  "src/exl3_forward/moe_wp20.rs",
                  "src/exl3_forward/mpk.rs",
                  "src/exl3_forward/mtp_tap.rs",
                  "src/exl3_forward/pack.rs",
                  "src/exl3_forward/ple.rs",
                  "src/exl3_forward/prefill.rs",
                  "src/exl3_forward/prefill_attn.rs",
                  "src/exl3_forward/prefill_hc.rs",
                  "src/exl3_forward/prefill_moe.rs",
                  "src/exl3_forward/prefill_warmup.rs",
                  "src/exl3_forward/probes_lt.rs",
                  "src/exl3_forward/probes_pack23.rs",
                  "src/exl3_forward/probes_packstate.rs",
                  "src/exl3_forward/probes_prefillx.rs",
                  "src/exl3_forward/psk.rs",
                  "src/exl3_forward/reprime.rs",
                  "src/exl3_forward/rounds.rs",
                  "src/exl3_forward/router_r16.rs",
                  "src/exl3_forward/sampling.rs",
                  "src/exl3_forward/scratch.rs",
                  "src/exl3_forward/slot_state.rs",
                  "src/exl3_forward/spec_pass.rs",
                  "src/exl3_forward/tensors.rs",
                  "src/exl3_forward/tune_hc.rs",
                  "src/exl3_forward/verify.rs",
                  "src/exl3_forward/vision.rs",
                  "src/exl3_forward/widths.rs",
                  "src/exl3_forward/wp21.rs",
                  "src/exl3_forward/wp_levers.rs",
                  "src/exl3_forward/dsplitk_tests.rs",
                  "src/exl3_forward/flash256_stage_tests.rs",
                  "src/exl3_forward/l10_prefillx_tests.rs",
                  "src/exl3_forward/pfx1_tests.rs",
                  "src/exl3_forward/ple_headroom_tests.rs",
                  "src/exl3_forward/ple_k_tests.rs",
                  "src/exl3_forward/ple_ngram_tests.rs",
                  "src/exl3_forward/qsaregime_tests.rs",
                  "src/exl3_forward/rel_fixb_router_selection.rs",
                  "src/exl3_forward/rel_gates2_reprime_words_tests.rs",
                  "src/exl3_forward/reprime_tests.rs",
                  "src/exl3_forward/rope_tests.rs",
                  "src/exl3_forward/served_window_tests.rs",
                  "src/exl3_forward/spill_region_tests.rs",
                  "src/exl3_forward/tp4g_dv3_tests.rs",
                  "src/exl3_forward/vis2_tests.rs",
                  "src/exl3_forward/wide_bits_guard_tests.rs",
                  "src/exl3_forward/wp05_tests.rs",
                  "src/exl3_forward/wp18_tests.rs",
                  "src/exl3_forward/wp20_b5_tests.rs",
                  "src/exl3_forward/wp24_key_tests.rs",
                  "src/exl3_tune/mod.rs", "src/exl3_tune/boot.rs", "src/exl3_tune/order.rs", "src/exl3_tune/registry.rs", "src/exl3_tune/report.rs", "src/exl3_tune/state.rs", "src/exl3_tune/stats.rs", "src/exl3_tune/table.rs", "src/exl3_tune/tests.rs", "src/exl3.rs", "src/exl3_wp27.rs",
                  "src/exl3_forward/dhead.rs",
                  "src/exl3_serve/admission.rs",
                  "src/exl3_serve/agree16b_tests.rs",
                  "src/exl3_serve/builder.rs",
                  "src/exl3_serve/copy.rs",
                  "src/exl3_serve/copy_span_arm_tests.rs",
                  "src/exl3_serve/ctx_clamp_tests.rs",
                  "src/exl3_serve/dds.rs",
                  "src/exl3_serve/dds_prior_w4_tests.rs",
                  "src/exl3_serve/df2.rs",
                  "src/exl3_serve/df2_gate_tests.rs",
                  "src/exl3_serve/fit.rs",
                  "src/exl3_serve/fit_tests.rs",
                  "src/exl3_serve/lane_pack_penalty_warning_tests.rs",
                  "src/exl3_serve/lane_pack_sampled_tp_tests.rs",
                  "src/exl3_serve/lane_pack_wiring_tests.rs",
                  "src/exl3_serve/lanes.rs",
                  "src/exl3_serve/lockstep.rs",
                  "src/exl3_serve/mod.rs",
                  "src/exl3_serve/mtp_round.rs",
                  "src/exl3_serve/mtp_switch_tests.rs",
                  "src/exl3_serve/pack.rs",
                  "src/exl3_serve/pack_prefill.rs",
                  "src/exl3_serve/policy.rs",
                  "src/exl3_serve/pool.rs",
                  "src/exl3_serve/prefill.rs",
                  "src/exl3_serve/prefill_interleave_tests.rs",
                  "src/exl3_serve/regime_sched_tests.rs",
                  "src/exl3_serve/review_p0_pins.rs",
                  "src/exl3_serve/s1_eq_aware_arg_tests.rs",
                  "src/exl3_serve/scheduler.rs",
                  "src/exl3_serve/serve.rs",
                  "src/exl3_serve/spec_lanes_tests.rs",
                  "src/exl3_serve/spec_program.rs",
                  "src/exl3_serve/spill_agree_tests.rs",
                  "src/exl3_serve/step.rs",
                  "src/exl3_serve/step_image_payload_tests.rs",
                  "src/exl3_serve/stop_info_tests.rs",
                  "src/exl3_serve/token_logprobs_tests.rs",
                  "src/exl3_serve/tp_agree_width_tests.rs",
                  "src/exl3_serve/tp_hub_tests.rs",
                  "src/exl3_serve/tp_preflight_tests.rs",
                  "src/exl3_serve/tp_serve.rs",
                  "src/exl3_serve/tpship_kv_tests.rs",
                  "src/exl3_serve/vision_drill_flag_tests.rs",
                  "src/exl3_serve/wp23_tests.rs",
                  "src/exl3_serve/wp24_gate.rs",
                  "src/exl3_bench/attn.rs",
                  "src/exl3_bench/bitwidths.rs",
                  "src/exl3_bench/dense.rs",
                  "src/exl3_bench/gemm.rs",
                  "src/exl3_bench/hc.rs",
                  "src/exl3_bench/k23_kernel_wheel_golden.rs",
                  "src/exl3_bench/k23_serving_gemm_layout_golden.rs",
                  "src/exl3_bench/k23_serving_gemm_wheel_golden.rs",
                  "src/exl3_bench/k23_serving_real_call.rs",
                  "src/exl3_bench/k35_kernel_wheel_golden.rs",
                  "src/exl3_bench/lmh_tests.rs",
                  "src/exl3_bench/mod.rs",
                  "src/exl3_bench/moe_epi.rs",
                  "src/exl3_bench/moe_epi_k4.rs",
                  "src/exl3_bench/moe_pf.rs",
                  "src/exl3_bench/mpk_tests.rs",
                  "src/exl3_bench/pf_ring_source_tests.rs",
                  "src/exl3_bench/rel_fixb_accept_rule.rs",
                  "src/exl3_bench/router.rs",
                  "src/exl3_bench/sampler.rs",
                  "src/exl3_bench/select.rs",
                  "src/exl3_bench/tp4.rs",
                  "src/exl3_bench/wide.rs",
                  "src/exl3_bench/wp20_suh_tests.rs",
                  // T0c (p5e): the W4 packages' host sides (dispatch, grids, registry entries)
                  "src/exl3_forward/dense.rs", "src/exl3_forward/w4s.rs"].iter().map(|s| s.to_string()));
        for f in &tune_files {
            println!("cargo:rerun-if-changed={f}");
            let bytes = std::fs::read(f).unwrap_or_default();
            feed(f.as_bytes());
            feed(&(bytes.len() as u64).to_le_bytes());
            feed(&bytes);
        }
        println!("cargo:rustc-env=TUNE_BUILD_ID={h:016x}");
        // Provenance only (receipts / table provenance.commit): the HEAD commit and dirty flag AS OF
        // THIS build-script run (cargo reruns it on any tracked source change, not on a bare commit).
        let git = |a: &[&str]| Command::new("git").args(a).output().ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        // T2 (review): rerun on a bare commit / checkout too, so the stamp never cites a stale commit
        // (only paths that exist: a missing rerun-if-changed path would rerun on every build).
        let mut watch: Vec<String> = Vec::new();
        if let Some(p) = git(&["rev-parse", "--git-path", "HEAD"]) { watch.push(p); }
        if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
            if let Some(p) = git(&["rev-parse", "--git-path", &r]) { watch.push(p); }
        }
        if let Some(p) = git(&["rev-parse", "--git-path", "packed-refs"]) { watch.push(p); }
        for p in watch {
            if std::path::Path::new(&p).exists() { println!("cargo:rerun-if-changed={p}"); }
        }
        let commit = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
        let dirty = match git(&["status", "--porcelain", "--untracked-files=no"]) {
            Some(s) if s.is_empty() => "0",
            Some(_) => "1",
            None => "unknown",
        };
        println!("cargo:rustc-env=TUNE_GIT_COMMIT={commit}");
        println!("cargo:rustc-env=TUNE_GIT_DIRTY={dirty}");
    }

    // Rust-side sources change wire/compute behavior (weight sharders, the cluster protocol, the
    // scheduler) WITHOUT touching the kernels — so the KERNEL_BUILD_ID handshake can't see them.
    // That hole shipped a wrong model once: TP legs with NO_STAGE=1 after a Rust-only change ran a
    // stale peer binary past the version check (the "garbage token-11" legs, 2026-07-20). Cover
    // the engine's Rust sources + the C shim with a second stamp, appended to the handshake token.
    //
    // S-B9-CF-AGREE16B (W1): the stamp used to read the `.rs` FILES OF `src/` ONLY, so the 20 engine
    // files in subdirectories (src/exl3_forward/** with the EXL3 TP sharder and forward, src/dflash2/*,
    // src/dspark/*), the data baked in with include_str!/include_bytes!, Cargo.lock and this script
    // were outside it: a head and a node that differed only there paired and ran different code.
    // Now: every `.rs` under src/ at any depth, except src/ptx (this script writes it) and src/bin
    // (separate executables), plus the included data files, the manifests and this script. Each
    // file is hashed as (relative path, bytes) in sorted order, and watched PER FILE. `src/` itself
    // is never watched as a directory (this script writes src/ptx: it would rerun on every build);
    // the subdirectories are, so a file added to one reruns the script and joins the list.
    // The list is baked in for the unit test `cluster::build_id_tests`, which walks the tree itself
    // and fails on an engine source or an included file that is in neither stamp.
    let mut src_files: Vec<String> = Vec::new();
    let mut src_dirs: Vec<String> = Vec::new();
    let mut stack = vec![PathBuf::from("src")];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())).filter_map(|e| e.ok()) {
            let p = e.path();
            let rel = p.to_string_lossy().replace('\\', "/");
            if p.is_dir() {
                if rel == "src/ptx" || rel == "src/bin" { continue; }
                src_dirs.push(rel);
                stack.push(p);
            } else if p.is_file() && p.extension().map(|x| x == "rs").unwrap_or(false) {
                // `is_file()`: a dangling symlink or an editor lock file (`src/x/.#y.rs`) is not a source
                // and must not be read (the read below would panic the build).
                src_files.push(rel);
            }
        }
    }
    // the data compiled into the binary (include_str! / include_bytes! targets outside the kernels)
    for (dir, ext) in [("data/ep_deal", "json"), ("src/tq_consts", "bin")] {
        src_dirs.push(dir.to_string());
        for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {dir}: {e}")).filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_file() && p.extension().map(|x| x == ext).unwrap_or(false) {
                src_files.push(p.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    for f in ["native/net_shim.c", "Cargo.lock", "Cargo.toml", "build.rs"] {
        src_files.push(f.to_string());
    }
    // DSV41 (leg INT1): the Engram layout reference dump is compiled in by src/dsv41/engram/manifest.rs
    // (include_str!), so it is an input of the binary: it belongs to the source stamp. (kernels/gpu_dsv41/*.cuh
    // are already covered by the kernel stamp via kernel_sections("gpu_dsv41.cu").)
    src_files.push("tools/dsv41_ref/engram_layout_1017.json".to_string());
    // SPLIT1 Wave 3: the section files of the include-split C shim are part of its text (so of the version stamp).
    src_files.extend(net_shim_sections());
    // NOT in the stamp: tests/fixtures/loop_detect_vectors.txt (included by src/loop_detect.rs inside
    // `#[cfg(test)]`). It is not an engine input, and a stamp that hashed it "when present" gave one tree
    // two tokens depending on build history (with / without tests/); the include-target test
    // (`cluster::build_id_tests`) names it as its one stated `#[cfg(test)]` exception.
    src_files.sort();           // byte order of the relative path: stable order → stable hash
    src_files.dedup();
    src_dirs.sort();
    src_dirs.dedup();
    // FNV-1a 64 over (path, len, bytes) per file, in sorted order -- a stable, specified algorithm (as
    // TUNE_BUILD_ID above), NOT std's DefaultHasher, whose output is unspecified across Rust releases: two
    // machines that build the same commit with different toolchains must get the same token or they
    // would be refused at the Hello. (KERNEL_BUILD_ID keeps DefaultHasher on purpose: it is baked into the
    // PTX bytes, and moving it would change every PTX file without a kernel change.)
    let mut sh: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |b: &[u8]| {
        for &x in b {
            sh ^= x as u64;
            sh = sh.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for f in &src_files {
        println!("cargo:rerun-if-changed={f}");
        let bytes = std::fs::read(f).unwrap_or_else(|e| panic!("cannot read {f}: {e}"));
        feed(f.as_bytes());
        feed(&(bytes.len() as u64).to_le_bytes());
        feed(&bytes);
    }
    for d in &src_dirs { println!("cargo:rerun-if-changed={d}"); }
    let source_id = format!("{sh:016x}");
    println!("cargo:rustc-env=SOURCE_BUILD_ID={source_id}");
    println!("cargo:rustc-env=SOURCE_BUILD_FILES={}", src_files.join(";"));
    // what KERNEL_BUILD_ID hashes (the other half of `cluster::binary_version`), for the same test
    let mut kernel_files: Vec<String> = kernels.iter().map(|(s, _, _)| format!("kernels/{s}")).collect();
    for (s, _, _) in &kernels { kernel_files.extend(kernel_sections(s)); } // SPLIT1 Wave 3: include-split sections
    kernel_files.push("native/tp_doorbell.h".to_string());
    println!("cargo:rustc-env=KERNEL_BUILD_FILES={}", kernel_files.join(";"));
    // EMB1: cu:ptx pairs for every module this script emits (the loaders embed via src/ptx_embed.rs).
    // cluster.rs build-id test exempts exactly these include targets as derived artifacts.
    let mut manifest: Vec<String> = kernels.iter().map(|(s, d, _)| format!("{s}:{d}")).collect();
    manifest.push(String::from("gpu_batch.cu:gpu_batch_b3.ptx")); // -DTQ_B3 variant of the first entry
    println!("cargo:rustc-env=EMBEDDED_PTX_MANIFEST={}", manifest.join(";"));

    if !nvcc.exists() {
        // No nvcc: the only buildable path is off the src/ptx/*.ptx a PREVIOUS build left in the
        // tree (nothing is checked in; .gitignore has *.ptx). Since EMB1 embeds those bytes, that
        // bakes possibly-stale kernels into the binary -- the KERNEL_BUILD_ID handshake refuses
        // a mismatch at boot, but fail HERE when a target file is missing at all, because the
        // include_str! compile error is otherwise a confusing rustc message.
        let missing: Vec<&str> = kernels.iter()
            .filter(|(_, dst, _)| !out_dir.join(dst).exists())
            .map(|(_, dst, _)| *dst).collect();
        if !missing.is_empty() {
            panic!("nvcc not found at {} and src/ptx/ is missing {:?} -- cannot build: EMB1 embeds \
                    these bytes (build once on a box with nvcc, or install CUDA)",
                   nvcc.display(), missing);
        }
        println!("cargo:warning=nvcc not found at {}; embedding the src/ptx/*.ptx a previous \
                  build left in the tree. Any kernels/*.cu edit will NOT take effect.",
                 nvcc.display());
        return;
    }

    // Parallel per-module cached PTX builder:
    // - Computes a per-target input hash `(src, sections, tp_doorbell.h, arch, extra_flags, nvcc_ver)`
    //   stored in `src/ptx/<dst>.meta.ptx` (ignored by `.gitignore` `*.ptx`, shared across profiles!).
    // - Fast Path A (Rust-only edit): `mod_hash` & `build_id` match and `dst` exists -> 0 nvcc calls (~0.01s)!
    // - Fast Path B (other `.cu` edited, THIS `.cu` unchanged): `mod_hash` matches and `dst` exists ->
    //   re-stamps the single `mov.b64 %rd, <i64>;` literal inside `.entry *kernel_build_id(` in ~2 ms
    //   (byte-identical to nvcc; falls back to full nvcc if not uniquely matched).
    // - Compile Path C (`.cu`/`.cuh` changed or cold): runs nvcc in parallel across Grace cores (largest first!).
    let nvcc_ver = Command::new(&nvcc)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let doorbell_bytes = std::fs::read("native/tp_doorbell.h").unwrap_or_default();
    let build_id_u64 = u64::from_str_radix(&build_id, 16).expect("build_id hex");

    struct PtxJob {
        src_name: &'static str,
        dst_name: &'static str,
        arch: &'static str,
        extra: &'static [&'static str],
        mod_hash: String,
        uses_build_id: bool,
        weight: u64,
    }
    let mut jobs: Vec<PtxJob> = Vec::with_capacity(kernels.len() + 1);
    let mut push_job = |src_name: &'static str, dst_name: &'static str, arch: &'static str, extra: &'static [&'static str]| {
        let src_path = kernel_dir.join(src_name);
        if !src_path.exists() {
            panic!("{} is missing but the binary loads {}", src_path.display(), dst_name);
        }
        let mut mh: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |b: &[u8]| {
            for &x in b {
                mh ^= x as u64;
                mh = mh.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(arch.as_bytes());
        for f in extra { mix(f.as_bytes()); }
        mix(nvcc_ver.as_bytes());
        mix(&doorbell_bytes);
        let main_bytes = std::fs::read(&src_path).unwrap_or_else(|e| panic!("read {}: {e}", src_path.display()));
        let mut uses_build_id = main_bytes.windows(15).any(|w| w == b"KERNEL_BUILD_ID");
        let mut weight = main_bytes.len() as u64;
        mix(&main_bytes);
        for sec in kernel_sections(src_name) {
            let sb = std::fs::read(&sec).unwrap_or_else(|e| panic!("read {sec}: {e}"));
            if !uses_build_id && sb.windows(15).any(|w| w == b"KERNEL_BUILD_ID") {
                uses_build_id = true;
            }
            weight += sb.len() as u64;
            mix(sec.as_bytes());
            mix(&sb);
        }
        jobs.push(PtxJob {
            src_name,
            dst_name,
            arch,
            extra,
            mod_hash: format!("{mh:016x}"),
            uses_build_id,
            weight,
        });
    };
    for &(src_name, dst_name, arch) in &kernels {
        push_job(src_name, dst_name, arch, &[]);
    }
    // TurboQuant b=3 K variant (GB10_KV_TQ=3): `gpu_batch.cu -DTQ_B3`
    push_job("gpu_batch.cu", "gpu_batch_b3.ptx", "sm_121a", &["-DTQ_B3"]);

    // Largest source trees first so heavy modules (`exl3_bench.cu`, `gpu_dsv41.cu`, `gpu_inkling2.cu`) start immediately.
    jobs.sort_by(|a, b| b.weight.cmp(&a.weight));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(12)
        .min(jobs.len().max(1));

    let errors: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..max_workers {
            sc.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= jobs.len() { break; }
                let job = &jobs[i];
                let src = kernel_dir.join(job.src_name);
                let dst = out_dir.join(job.dst_name);
                let meta = out_dir.join(format!("{}.meta.ptx", job.dst_name));

                if dst.exists() {
                    if let Ok(mtxt) = std::fs::read_to_string(&meta) {
                        let mut parts = mtxt.split_whitespace();
                        if let (Some(prev_mod), Some(prev_bid)) = (parts.next(), parts.next()) {
                            if prev_mod == job.mod_hash {
                                if prev_bid == build_id || !job.uses_build_id {
                                    // Fast Path A: exact hit — touch nothing!
                                    continue;
                                }
                                if let Ok(old_u64) = u64::from_str_radix(prev_bid, 16) {
                                    if let Ok(ptx_txt) = std::fs::read_to_string(&dst) {
                                        if let Some(patched) = restamp_ptx_build_id(&ptx_txt, old_u64, build_id_u64) {
                                            if std::fs::write(&dst, patched).is_ok() {
                                                let _ = std::fs::write(&meta, format!("{} {}\n", job.mod_hash, build_id));
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Compile Path C: run nvcc into a temp file then rename atomically so interrupted builds never leave truncated PTX.
                let tmp = out_dir.join(format!("{}.tmp.{}.ptx", job.dst_name, std::process::id()));
                let mut cmd = Command::new(&nvcc);
                cmd.args([
                    &format!("--gpu-architecture={}", job.arch),
                    "--ptx",
                    "--default-stream=per-thread",
                    "-O3",
                    "-Inative",
                ]);
                for f in job.extra { cmd.arg(f); }
                cmd.arg(format!("-DKERNEL_BUILD_ID=0x{build_id}ULL"))
                    .arg("-o")
                    .arg(&tmp)
                    .arg(&src);
                match cmd.output() {
                    Ok(out) if out.status.success() => {
                        if let Err(e) = std::fs::rename(&tmp, &dst) {
                            let _ = std::fs::remove_file(&tmp);
                            errors.lock().unwrap().push(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
                        } else {
                            let _ = std::fs::write(&meta, format!("{} {}\n", job.mod_hash, build_id));
                        }
                    }
                    Ok(out) => {
                        let _ = std::fs::remove_file(&tmp);
                        errors.lock().unwrap().push(format!(
                            "nvcc failed on {} ({:?}) -- the build must NOT proceed on stale {}:\n{}",
                            src.display(),
                            job.extra,
                            dst.display(),
                            String::from_utf8_lossy(&out.stderr)
                        ));
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&tmp);
                        errors.lock().unwrap().push(format!("failed to run {} for {}: {e}", nvcc.display(), job.dst_name));
                    }
                }
            });
        }
    });
    let errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        panic!("{}", errs.join("\n\n"));
    }
}

/// Safely re-stamp the single 64-bit `KERNEL_BUILD_ID` immediate inside `.entry *kernel_build_id(...) { ... }`
/// when a module's `.cu`/`.cuh` sources are byte-for-byte unchanged and only another module changed the global stamp.
/// Returns `None` unless the old literal matches uniquely inside the entry body (triggering a full `nvcc` fallback).
fn restamp_ptx_build_id(ptx: &str, old_id: u64, new_id: u64) -> Option<String> {
    let mut search_from = 0usize;
    let mut entry_at = None;
    while let Some(pos) = ptx[search_from..].find("kernel_build_id(") {
        let abs = search_from + pos;
        let line_start = ptx[..abs].rfind('\n').map_or(0, |n| n + 1);
        if ptx[line_start..abs].contains(".entry ") {
            if entry_at.is_some() {
                return None; // ambiguous: >1 kernel_build_id entry -> fall back to nvcc
            }
            entry_at = Some(abs);
        }
        search_from = abs + "kernel_build_id(".len();
    }
    let at = entry_at?;
    let body_start = at + ptx[at..].find('{')?;
    let body_end = body_start + ptx[body_start..].find('}')?;
    let body = &ptx[body_start..body_end];
    let old_lit = format!("{};", old_id as i64);
    let new_lit = format!("{};", new_id as i64);
    if body.matches(&old_lit).count() != 1 {
        return None;
    }
    let rel = body.find(&old_lit)?;
    let abs = body_start + rel;
    let mut out = String::with_capacity(ptx.len() + 4);
    out.push_str(&ptx[..abs]);
    out.push_str(&new_lit);
    out.push_str(&ptx[abs + old_lit.len()..]);
    Some(out)
}

/// SPLIT1 Wave 3: the section files of an include-split kernel, `kernels/<stem>/*.cuh` for `<stem>.cu`, as
/// `kernels/<stem>/<name>.cuh` strings in sorted (= include) order. Empty for a kernel that is one file.
fn kernel_sections(src_name: &str) -> Vec<String> {
    let stem = src_name.strip_suffix(".cu").unwrap_or(src_name);
    let dir = format!("kernels/{stem}");
    let mut v: Vec<String> = match std::fs::read_dir(&dir) {
        Ok(rd) => rd.filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".cuh"))
            .map(|n| format!("{dir}/{n}")).collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}

/// SPLIT1 Wave 3: the section files of the include-split C shim, `native/net_shim/*.inc`, as
/// `native/net_shim/<name>.inc` strings in sorted (= include) order.
fn net_shim_sections() -> Vec<String> {
    let dir = "native/net_shim";
    let mut v: Vec<String> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".inc"))
            .map(|n| format!("{dir}/{n}")).collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}
