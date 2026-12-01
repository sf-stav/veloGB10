// =============================================================================
// kernels/gpu_gemma4.cu — Google Gemma 4 family kernel module (`sm_121a`, PDL, embedded PTX).
//
// EXL3 2..=8 bit (+ fractional) dense GEMMs reuse `gpu_dsv41`'s proven Stream-K decode
// (`d41x_dd_a{8,16,24,32}_k{2..8}`) and 2-CTA/SM prefill (`d41x_dw_tr/recon/f16/post`)
// kernels read-only; this module provides every Gemma-4-specific fused kernel:
//   00_abi.cuh       build-id handshake, PDL macros, zero-stack sincos, exact .rn H128
//   10_norms_mlp.cuh Gemma4RMSNorm, fused normrot, fused post_norm+res+scalar, GeGLU+rot, softcap sampler
//   20_rope_kv.cuh   fused QK/V-norm + full/p-RoPE + sliding ring / global k_eq_v KV + Ulysses pack/unpack
//   30_attn.cuh      HD=256 sliding & HD=512 global attention (scale=1.0, split-KV decode + vision-mask prefill)
//   40_dflash.cuh    DFlash / DFlash2 block-diffusion drafter kernels + greedy/sampled accept
//   50_vision.cuh    550M ViT 2D RoPE, HD=72 bidirectional attention, 3x3 spatial pooling, standardization
//   60_nvfp4.cuh     Blackwell sm_121a NVFP4 (W4A4) OMMA prefill (128x128) & grouped decode/verify GEMV
//   70_moe.cuh       Blackwell sm_121a NVFP4 MoE (router, decode GEMV, prefill 128x128 grouped OMMA, fused combine)
// =============================================================================
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

#include "gpu_gemma4/00_abi.cuh"
#include "gpu_gemma4/10_norms_mlp.cuh"
#include "gpu_gemma4/20_rope_kv.cuh"
#include "gpu_gemma4/30_attn.cuh"
#include "gpu_gemma4/40_dflash.cuh"
#include "gpu_gemma4/50_vision.cuh"
#include "gpu_gemma4/60_nvfp4.cuh"
#include "gpu_gemma4/70_moe.cuh"
