// =============================================================================
// kernels/gpu_ling32.cu — inclusionAI/Ling-3.2-air (`bailing_moe_v3_vl`) kernel module `gpu_ling32` (sm_121a).
// Supports BOTH:
//   - Primary target: timbuksu/Ling-3.2-Air-NVFP4 (ModelOpt MXFP8 dense/attn/shared + stacked 3D NVFP4 routed experts + BF16)
//   - Secondary target: Stock inclusionAI/Ling-3.2-air (block-128x128 E4M3 FP8 + F32 weight_scale_inv + BF16)
//
// Section bands (all *.cuh under kernels/gpu_ling32/ are hashed into KERNEL_BUILD_ID by build.rs):
//   00_common.cuh          — build-id stamp, PDL macros, SM121a FP4/FP8/MMA primitives, SwiGLU clamp
//   10_weights_mx8_nv4.cuh — ModelOpt MXFP8 F64 dense/shared, BF16 B32 dense/LM-head, NVFP4 F128 MoE (decode/verify/prefill)
//   15_weights_fp8_b128.cuh— Stock block-128x128 E4M3+F32-scale dense GEMV/GEMM & routed MoE (decode/verify/prefill)
//   20_kda.cuh             — Kimi Delta Attention (3x Conv1d+SiLU, lower-bound gate, fused recurrent decode/verify, chunked prefill, sigmoid-gated o_norm)
//   30_mla.cuh             — Gated Multi-Head Latent Attention (3D M-RoPE [8,12,12], compressed KV write, absorbed split-K decode, tiled prefill, head-wise sigmoid gate)
//   40_moe_norm_head.cuh   — T5 RMSNorm, group-limited 512-expert sigmoid router, MoE combine, MTP concat-norm, vocab-parallel argmax/sampling, speculative accept
//   50_vision.cuh          — Vision linear_proj (4608->2560->2560 GELU) & image token splice
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ void ling32_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = KERNEL_BUILD_ID;
}

#define LING32_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

__device__ __forceinline__ void ling32_l2_prefetch(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

#define LING32_PDL_ENTRY_PREFETCH(ptr, bytes) do { \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    if (threadIdx.x == 0 && (bytes) > 0) ling32_l2_prefetch((ptr), (bytes)); \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
} while (0)

#include "gpu_ling32/00_common.cuh"
#include "gpu_ling32/10_weights_mx8_nv4.cuh"
#include "gpu_ling32/15_weights_fp8_b128.cuh"
#include "gpu_ling32/20_kda.cuh"
#include "gpu_ling32/30_mla.cuh"
#include "gpu_ling32/40_moe_norm_head.cuh"
#include "gpu_ling32/50_vision.cuh"
