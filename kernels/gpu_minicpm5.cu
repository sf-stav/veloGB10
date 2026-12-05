// =============================================================================
// kernels/gpu_minicpm5.cu — Blackwell `sm_121a` Speed-Showcase Kernels for
// `MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw` + `MiniCPM5-15B-A2.5B-DotH-DWarp-v1`.
//
// Invariants (enforced mechanically by `src/parity_guards.rs`):
//   - 0 `.local` stack frames across every `__global__` kernel (`ptx_local_spill_ratchet = 0`)
//   - 100% Blackwell Programmatic Dependent Launch (`griddepcontrol.wait`)
//   - Fixed-order Split-K & MoE reductions (0-ULP batch-invariant across M = 1..64)
//   - First-class `temperature > 0` GPU sampling, penalty application, and lossless
//     exact Leviathan + 2-branch Pivot-Tree verification up to c = 32 parallel lanes.
// =============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

#include "gpu_minicpm5/00_abi.cuh"
#include "gpu_minicpm5/10_norms_rope.cuh"
#include "gpu_minicpm5/20_dense_gemm.cuh"
#include "gpu_minicpm5/30_attn_sealkv.cuh"
#include "gpu_minicpm5/40_router_dynep.cuh"
#include "gpu_minicpm5/45_moe_tfq5.cuh"
#include "gpu_minicpm5/50_dwarp.cuh"
#include "gpu_minicpm5/60_sample_verify.cuh"
