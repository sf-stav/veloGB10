// =============================================================================
// kernels/gpu_kimi31.cu — moonshotai/Kimi-K3.1-Pro (`kimi_k31` / `kimi_linear`, sm_121a).
// Primary target: wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC (MCG codebook, k6-compact / k8-compact / original BF16)
// Secondary targets: bullix/kimi-k3.1-pro-exl3-1.0bpw (MUL1 codebook), MXFP4 checkpoints (e.g. pruned75).
//
// Section bands (all *.cuh under kernels/gpu_kimi31/ are hashed into KERNEL_BUILD_ID by build.rs):
//   00_common.cuh         — build-id stamp, PDL macros, RMSNorm, LayerNorm+bias, SiTU-GLU, element-wise gate, embed/argmax
//   10_exl3_mcg_mul1.cuh  — EXL3 trellis GEMV/GEMM & Latent MoE kernels supporting BOTH MCG (0xCBAC1FED) and MUL1 (0x83DCD12D),
//                           K=1..8 integer + BF16 dense GEMM + MXFP4 routed MoE fallback
//   20_attnres.cuh        — Block Attention Residuals (attn_res_block_size=12) fused with residual update + RMSNorm
//   30_kda.cuh            — Kimi Delta Attention (96 heads / 12 per TP8 rank, low-rank f_a->f_b decay, A_log[128], full-rank g_proj)
//   40_dsa.cuh            — Gated NoPE MLA + Lightning Indexer (24 layers, index_num_heads=32, index_topk=2048, element-wise gate)
//   50_moe_router.cuh     — 896-expert sigmoid + e_score_correction_bias top-16 router (renormalized)
//   60_moonvit.cuh        — MoonViT 27-block vision primitives + 2x2 sd2_tpool merge & mm_projector
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ void kimi31_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = KERNEL_BUILD_ID;
}

#define K31_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

#include "gpu_kimi31/00_common.cuh"
#include "gpu_kimi31/10_exl3_mcg_mul1.cuh"
#include "gpu_kimi31/12_nvfp4_dense.cuh"
#include "gpu_kimi31/14_bf12_gemm.cuh"
#include "gpu_kimi31/15_tfq5_moe.cuh"
#include "gpu_kimi31/20_attnres.cuh"
#include "gpu_kimi31/30_kda.cuh"
#include "gpu_kimi31/40_dsa.cuh"
#include "gpu_kimi31/50_moe_router.cuh"
#include "gpu_kimi31/60_moonvit.cuh"
#include "gpu_kimi31/70_dspark.cuh"
