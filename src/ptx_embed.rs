//! EMB1: every PTX module the engine can load, embedded in the binary at compile time.
//!
//! build.rs compiles `kernels/*.cu` into `src/ptx/*.ptx` BEFORE the crate compiles; the
//! `include_str!` targets below embed those bytes into the executable, so a deploy is ONE
//! file and no serving box needs `src/ptx/` on disk (no CWD dependence).
//!
//! Freshness: `include_str!` targets enter rustc's dep-info, so a `.cu` edit -> build.rs
//! rerun -> new PTX bytes -> the crate recompiles. The embedded modules can never be stale
//! against the binary that carries them. The KERNEL_BUILD_ID handshake stays as the runtime
//! guard: build.rs bakes the same stamp into the PTX (`-DKERNEL_BUILD_ID`) and the binary
//! (`env!("KERNEL_BUILD_ID")`), and `assert_kernel_build_id` / `Dsv4Kernels::load` refuse a
//! mismatch loudly -- which, with embedding, is only possible across a mixed head/node.
//!
//! Module-identity note (S-B9-CF-R16): several paths load the SAME PTX text as separate
//! CUmodules on purpose (the raw-module copy that can carry dynamic-smem opt-ins / PDL
//! launches vs the cudarc copy). The consts below are just bytes: every loader still builds
//! its own module from them, so per-function attributes keep affecting only the copy they
//! were set on. Do not "share" a CUmodule across loader sites.

/// `gpu_batch.cu` (sm_121): the trunk batch kernels, TurboQuant b=2 golden-anchored build
/// (the `[kv-tq]=1` default).
/// Stored as `pub static` (not `pub const`) so LLVM emits ONE `.rodata` copy per PTX module
/// instead of inlining duplicate copies into every codegen unit (~350 MB binary & link savings!).
pub static GPU_BATCH: &str = include_str!("ptx/gpu_batch.ptx");
/// `gpu_batch.cu -DTQ_B3` (sm_121): same kernel names, 3-bit K codes / 68-B TQ rows,
/// selected by `--kv-tq=3`. Same KERNEL_BUILD_ID (same .cu bytes).
pub static GPU_BATCH_B3: &str = include_str!("ptx/gpu_batch_b3.ptx");
/// `gpu_kernels.cu` (sm_121): per-token decode kernels (Qwen trunk, DFlash2, DSpark).
pub static GPU_KERNELS: &str = include_str!("ptx/gpu_kernels.ptx");
/// `gpu_dsv4.cu` (sm_121): DSV4 spine (raw-module load with the build-id stamp assert).
pub static GPU_DSV4: &str = include_str!("ptx/gpu_dsv4.ptx");
/// `gpu_dsv4_attn.cu` (sm_121): DSV4 lane-3A/3C attention kernels.
pub static GPU_DSV4_ATTN: &str = include_str!("ptx/gpu_dsv4_attn.ptx");
/// `gpu_dsv4_comp.cu` (sm_121): DSV4 compressor/indexer kernels.
pub static GPU_DSV4_COMP: &str = include_str!("ptx/gpu_dsv4_comp.ptx");
/// `gpu_dflash.cu` (sm_121): DFlash kernels.
pub static GPU_DFLASH: &str = include_str!("ptx/gpu_dflash.ptx");
/// `gpu_dspark.cu` (sm_121): DSpark ring-attention kernels.
pub static GPU_DSPARK: &str = include_str!("ptx/gpu_dspark.ptx");
/// `gpu_vision.cu` (sm_121): FP32 vision-tower kernels.
pub static GPU_VISION: &str = include_str!("ptx/gpu_vision.ptx");
/// `gpu_fp4l.cu` (sm_121a): FP4L weight kernels (MXFP8 / f16 / NVFP4 experts) for the EXL3 trunk,
/// loaded only for an nvidia/Qwen3.8-Flash-Next-FP4-Local pack (src/exl3_forward/fp4l_fwd.rs).
pub static GPU_FP4L: &str = include_str!("ptx/gpu_fp4l.ptx");
/// `gpu_inkling2.cu` (sm_121a): the Inkling-2 family kernels (src/inkling2/gpu/).
pub static GPU_INKLING2: &str = include_str!("ptx/gpu_inkling2.ptx");
/// `mxfp4_bench.cu` (sm_121a): standalone OMMA microbench (probe-only, lazy).
pub static MXFP4_BENCH: &str = include_str!("ptx/mxfp4_bench.ptx");
/// `gpu_mxfp4.cu` (sm_121a): NVFP4 native GEMV kernels.
pub static GPU_MXFP4: &str = include_str!("ptx/gpu_mxfp4.ptx");
/// `gpu_mxfp4_moe.cu` (sm_121a): NVFP4 MoE grouped/slot GEMVs.
pub static GPU_MXFP4_MOE: &str = include_str!("ptx/gpu_mxfp4_moe.ptx");
/// `gpu_w4a4.cu` (sm_121a): NVFP4 W4A4 prefill kernels.
pub static GPU_W4A4: &str = include_str!("ptx/gpu_w4a4.ptx");
/// `exl3_bench.cu` (sm_121): EXL3 weight-path GEMM -- the SERVING module of the EXL3
/// trunk (raw copy for xq_* / PDL + cudarc copy), not probe-only.
pub static EXL3_BENCH: &str = include_str!("ptx/exl3_bench.ptx");
/// `gpu_naive.cu` (sm_121): the Naive-N0.5-Flash family kernels (half-K trellis GEMM, ...; PLAN/NAIVE_N05_PORT.md).
pub static GPU_NAIVE: &str = include_str!("ptx/gpu_naive.ptx");
/// `gpu_naive_draft.cu` (sm_121): the Naive DSpark drafter round (src/naive/drafter_gpu.rs).
pub static GPU_NAIVE_DRAFT: &str = include_str!("ptx/gpu_naive_draft.ptx");

/// `gpu_dsv41.cu` (sm_121a): the DeepSeek-V4.1-Flash family kernels (src/dsv41/gpu/mod.rs only).
pub static GPU_DSV41: &str = include_str!("ptx/gpu_dsv41.ptx");
/// `gpu_gemma4.cu` (sm_121a): the Google Gemma 4 family kernels (src/gemma4/gpu/mod.rs only).
pub static GPU_GEMMA4: &str = include_str!("ptx/gpu_gemma4.ptx");
/// `gpu_ling32.cu` (sm_121a): the inclusionAI/Ling-3.2-air family kernels (src/ling32/gpu/mod.rs only).
pub static GPU_LING32: &str = include_str!("ptx/gpu_ling32.ptx");
/// `gpu_ergo.cu` (sm_121a): Amazon-FMR/Ergo + Ergo-dspark family kernels (src/ergo/gpu/mod.rs only).
pub static GPU_ERGO: &str = include_str!("ptx/gpu_ergo.ptx");
/// `gpu_minicpm5.cu` (sm_121a): openbmb/MiniCPM5-15B-A2.5B + DotH-DWarp-v1 family kernels (src/minicpm5/gpu/mod.rs only).
pub static GPU_MINICPM5: &str = include_str!("ptx/gpu_minicpm5.ptx");
/// `gpu_flint.cu` (sm_121a): the RecursiveSI/flint-v1.1 family kernels (src/flint/gpu/mod.rs only).
pub static GPU_FLINT: &str = include_str!("ptx/gpu_flint.ptx");
/// `gpu_kimi31.cu` (sm_121a): the moonshotai/Kimi-K3.1-Pro family kernels (src/kimi31/gpu/mod.rs only).
pub static GPU_KIMI31: &str = include_str!("ptx/gpu_kimi31.ptx");
