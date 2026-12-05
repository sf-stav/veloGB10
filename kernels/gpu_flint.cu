// =============================================================================
// kernels/gpu_flint.cu — RecursiveSI Flint 1.1 (`model_type: "flint"`) kernel module `gpu_flint` (sm_121a).
// Supports BOTH checkpoints behind one unified high-throughput Blackwell kernel suite:
//   1. `RecursiveSI/flint-v1.1-nvfp4` (ModelOpt W4A16_NVFP4: E2M1 + F8_E4M3 block-16 + F32 weight_scale_2, BF16 embed/router)
//   2. `RecursiveSI/flint-v1.1` (Lossless Stock BF16 via 0-ULP `Bf12B32` 12-bit exponent-window packing + raw B32 BF16)
//
// Architecture features:
//   - 49 layers: 2 dense SwiGLU layers (0..=1) + 47 sparse MoE layers (2..=48, E=256, topk=6 sigmoid + ungated shared expert)
//   - Hybrid attention: 35 sliding-window layers (window=513 incl. current token, NeoX RoPE theta=10000) +
//     14 full-attention NoPE layers (`no_rope_layer_indices`), GQA 32Q / 4KV, HD=128, QK RMSNorm,
//     and learned per-head attention sinks (`softmax_offset` [32]).
//   - Strictly 0 `.local` stack frames across every kernel, 100% PDL (`griddepcontrol.wait`), batch-invariant
//     decode/verify (`M <= 16`), and CUDA-Graph capturable across both `temperature == 0` and `temperature > 0`.
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ void flint_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = KERNEL_BUILD_ID;
}

#define FLINT_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

__device__ __forceinline__ void flint_l2_prefetch(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

#define FLINT_PDL_ENTRY_PREFETCH(ptr, bytes) do { \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    if (threadIdx.x == 0 && (bytes) > 0) flint_l2_prefetch((ptr), (bytes)); \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
} while (0)

#include "gpu_flint/00_common.cuh"
#include "gpu_flint/10_nvfp4_gemm.cuh"
#include "gpu_flint/20_bf12_gemm.cuh"
#include "gpu_flint/30_attn_kv.cuh"
#include "gpu_flint/40_router_moe_sample.cuh"
#include "gpu_flint/45_moe_tfq5.cuh"
#include "gpu_flint/50_dflash2.cuh"
