#pragma once
// gpu_kimi31/60_moonvit.cuh — MoonViT (`moonvit_v2` / `patchmergerv2`) vision kernels for Kimi-K3.1-Pro:
//   - 27 blocks, vt_hidden = 1024, 12 heads (head_dim = 128, qkv_hidden_size = 1536), inter = 4096
//   - GELU-tanh activation, RMSNorm, 2x2 sd2_tpool spatial merge (4 * 1024 = 4096) -> mm_projector (4096 -> 7168) + post_norm
//   - Image token splice into text embedding stream [M, 7168] BF16.

extern "C" __global__ __launch_bounds__(256) void k31_gelu_tanh_bf16(
        __nv_bfloat16* __restrict__ x, int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float v = __bfloat162float(x[idx]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

// Splice vision embeddings [n_vis, H] into text embeddings [M, H] at token positions `vis_positions [n_vis]`.
// grid: (n_vis, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_vision_splice_bf16(
        __nv_bfloat16* __restrict__ hidden,          // [M, H]
        const __nv_bfloat16* __restrict__ vis_emb,   // [n_vis, H]
        const int* __restrict__ vis_positions,       // [n_vis]
        int n_vis, int H) {
    K31_PDL_ENTRY();
    const int v = blockIdx.x;
    if (v >= n_vis) return;
    const int pos = vis_positions[v];
    __nv_bfloat16* dst = hidden + (size_t)pos * H;
    const __nv_bfloat16* src = vis_emb + (size_t)v * H;
    for (int i = threadIdx.x; i < H; i += 256) dst[i] = src[i];
}
