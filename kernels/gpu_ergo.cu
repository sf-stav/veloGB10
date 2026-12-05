// =============================================================================
// kernels/gpu_ergo.cu — Amazon Ergo (`ErgoForCausalLM`, 1.1T / 55B active MXFP4 MoE)
// + Amazon Ergo-DSpark (`DSparkDraftModel`, 3.24B block-8 speculator) kernel module.
//
// Compiled for Blackwell `sm_121a` with Programmatic Dependent Launch (PDL) on every
// entry point, embedded into the static binary via `src/ptx_embed.rs`, guarded by
// `KERNEL_BUILD_ID` handshake and automated zero-`.local` PTX spill verification.
//
// Sections:
//   00_abi.cuh         build-id handshake, PDL macros, zero-stack sincos, E2M1/E8M0/E4M3 helpers
//   10_norms_res.cuh   FP32 residual stream, fused post_norm+ErgoResidual+pre_norm+tap, ReLU^2, embed
//   20_dense_gemm.cuh  Lossless BF12 B32, BF16 B32, opt-in MXFP8, 4/6-MSE NVFP4 GEMMs + VP sampler
//   30_attn.cuh        HD=128 QK-norm + GPT-J RoPE (48 local SWA-512) / NoPE (16 global), BF16/BF12/FP8 KV, Ulysses
//   40_moe_mxfp4.cuh   FP32 sigmoid-topk router, OCP MXFP4 non-gated ReLU^2 MoE (Inner-TP & EP), per-expert RMSNorm
//   45_moe_tfq5.cuh    TensorFold TFQ5 (PWV5+TFP5 v5) Blackwell MoE decode/verify & wide FP8/FP16 prefill
//   50_dspark.cuh      5L NeoX-RoPE SWA-32K DSpark draft, Top-S L2 Markov shortlist, confidence head, VP accept
// =============================================================================
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

#include "gpu_ergo/00_abi.cuh"
#include "gpu_ergo/10_norms_res.cuh"
#include "gpu_ergo/20_dense_gemm.cuh"
#include "gpu_ergo/30_attn.cuh"
#include "gpu_ergo/40_moe_mxfp4.cuh"
#include "gpu_ergo/45_moe_tfq5.cuh"
#include "gpu_ergo/50_dspark.cuh"
