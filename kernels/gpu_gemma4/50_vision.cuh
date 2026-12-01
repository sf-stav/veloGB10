// 50_vision.cuh — Gemma 4 550M Vision Transformer kernels:
//   - 2D positional embedding add + optional standardization (std_bias, std_scale)
//   - QK-norm + unscaled V-norm + 2D axial RoPE (HD = 72, theta = 100.0)
//   - Bidirectional 16-head HD = 72 attention (scale = 1.0)
//   - 3x3 spatial average pooling (9 patches -> 1 soft visual token)
// Linear projections (patch_embedder, 27 ViT layers, embed_vision) call the same EXL3 2..=8b
// dense prefill kernels (`d41x_dw_*`) to serve `V6` EXL3 packs at full Blackwell TC speed!
#pragma once

// Add factorized 2D learned position embeddings (`position_embedding_table [2, pos_size, dim]` bf16):
//   out[p][j] += pos_table[0][coord_x[p]][j] + pos_table[1][coord_y[p]][j]
extern "C" __global__ void __launch_bounds__(256) g4_vit_add_pos(
    float* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_table,
    const uint32_t* __restrict__ coord_x, // [n_patches]
    const uint32_t* __restrict__ coord_y, // [n_patches]
    int n_patches, int pos_size, int dim
) {
    G4_PDL_ENTRY();
    const int p = blockIdx.y;
    if (p >= n_patches) return;
    const uint32_t px = coord_x[p];
    const uint32_t py = coord_y[p];
    float* dst = x + (size_t)p * dim;
    const __nv_bfloat16* pex = pos_table + (size_t)px * dim;
    const __nv_bfloat16* pey = pos_table + ((size_t)pos_size + (size_t)py) * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        dst[j] = __fadd_rn(dst[j], __fadd_rn(__bfloat162float(pex[j]), __bfloat162float(pey[j])));
    }
}

// 2D axial RoPE + QK-norm + unscaled V-norm for ViT HD=72 (split 36 dims for Y, 36 dims for X;
// rotate-half within each 36-dim half -> 18 pairs for Y, 18 pairs for X).
// Grid: (3 * n_heads, n_patches, 1), block: 32 (1 warp per head; lanes 0..23 hold 3 elems each = 72).
extern "C" __global__ void __launch_bounds__(32) g4_vit_qkv_rope2d(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,  // [18] for 36-dim axial half (theta = 100.0)
    const uint32_t* __restrict__ coord_y, // [n_patches]
    const uint32_t* __restrict__ coord_x, // [n_patches]
    int n_patches, int n_heads, float eps
) {
    G4_PDL_ENTRY();
    const int idx_h = blockIdx.x, p = blockIdx.y, lane = threadIdx.x;
    if (p >= n_patches) return;
    const int kind = idx_h / n_heads; // 0=Q, 1=K, 2=V
    const int h = idx_h - kind * n_heads;
    if (kind >= 3) return;
    float* ptr = ((kind == 0) ? q : (kind == 1 ? k : v)) + ((size_t)p * n_heads + h) * 72;
    const __nv_bfloat16* nw = (kind == 0) ? q_norm_w : ((kind == 1) ? k_norm_w : nullptr);

    // Load 72 elements across 32 lanes (lanes 0..23 hold indices lane, lane+24, lane+48)
    float r0 = (lane < 24) ? ptr[lane] : 0.f;
    float r1 = (lane < 24) ? ptr[lane + 24] : 0.f;
    float r2 = (lane < 24) ? ptr[lane + 48] : 0.f;
    float ss = __fmaf_rn(r0, r0, __fmaf_rn(r1, r1, __fmul_rn(r2, r2)));
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), 72.0f), eps));
    if (lane < 24) {
        r0 = __fmul_rn(r0, inv);
        r1 = __fmul_rn(r1, inv);
        r2 = __fmul_rn(r2, inv);
        if (nw) {
            r0 = __fmul_rn(r0, __bfloat162float(nw[lane]));
            r1 = __fmul_rn(r1, __bfloat162float(nw[lane + 24]));
            r2 = __fmul_rn(r2, __bfloat162float(nw[lane + 48]));
        }
        ptr[lane] = r0;
        ptr[lane + 24] = r1;
        ptr[lane + 48] = r2;
    }
    __syncwarp();
    // Apply 2D axial RoPE to Q and K (not V).
    // Matches Google's Gemma4VisionRotaryEmbedding: pixel_position_ids[..., 0] = X rotates
    // dims [0..36) and pixel_position_ids[..., 1] = Y rotates dims [36..72).
    if (kind < 2 && lane < 18) {
        const float freq = inv_freq[lane];
        // X half: dims [0..36) -> pair (lane, lane + 18)
        float sx, cx;
        g4_sincos(__fmul_rn((float)coord_x[p], freq), sx, cx);
        const float x0 = ptr[lane], x1 = ptr[lane + 18];
        ptr[lane] = __fmaf_rn(x0, cx, -__fmul_rn(x1, sx));
        ptr[lane + 18] = __fmaf_rn(x1, cx, __fmul_rn(x0, sx));
        // Y half: dims [36..72) -> pair (36 + lane, 54 + lane)
        float sy, cy;
        g4_sincos(__fmul_rn((float)coord_y[p], freq), sy, cy);
        const float y0 = ptr[36 + lane], y1 = ptr[54 + lane];
        ptr[36 + lane] = __fmaf_rn(y0, cy, -__fmul_rn(y1, sy));
        ptr[54 + lane] = __fmaf_rn(y1, cy, __fmul_rn(y0, sy));
    }
}

// Bidirectional HD=72 attention for the 550M ViT (scale = 1.0, 1 warp per (head, patch)).
extern "C" __global__ void __launch_bounds__(32) g4_vit_attn_hd72(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int n_patches, int n_heads
) {
    G4_PDL_ENTRY();
    const int h = blockIdx.x, p = blockIdx.y, lane = threadIdx.x;
    if (h >= n_heads || p >= n_patches) return;
    const float* qv = q + ((size_t)p * n_heads + h) * 72;
    float q0 = (lane < 24) ? qv[lane] : 0.f;
    float q1 = (lane < 24) ? qv[lane + 24] : 0.f;
    float q2 = (lane < 24) ? qv[lane + 48] : 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    float m_max = -3.402823466e+38f, l_sum = 0.f;

    for (int kp_i = 0; kp_i < n_patches; ++kp_i) {
        const float* kv = k + ((size_t)kp_i * n_heads + h) * 72;
        const float* vv = v + ((size_t)kp_i * n_heads + h) * 72;
        float dot = 0.f;
        if (lane < 24) {
            dot = __fmaf_rn(q0, kv[lane], __fmaf_rn(q1, kv[lane + 24], __fmul_rn(q2, kv[lane + 48])));
        }
        const float score = g4_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        if (lane < 24) {
            a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vv[lane]));
            a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vv[lane + 24]));
            a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vv[lane + 48]));
        }
    }
    if (lane < 24) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        float* dst = out + ((size_t)p * n_heads + h) * 72;
        dst[lane] = __fmul_rn(a0, inv_l);
        dst[lane + 24] = __fmul_rn(a1, inv_l);
        dst[lane + 48] = __fmul_rn(a2, inv_l);
    }
}

// 3x3 spatial average pooling + optional standardization (`(x - std_bias) * std_scale`):
// Input: `[pool_h * 3][pool_w * 3][dim]` f32 -> Output: `[pool_h * pool_w][dim]` f32.
extern "C" __global__ void __launch_bounds__(256) g4_vit_pool3x3(
    const float* __restrict__ patches,
    const __nv_bfloat16* __restrict__ std_bias,  // nullable
    const __nv_bfloat16* __restrict__ std_scale, // nullable
    float* __restrict__ out,
    int pool_h, int pool_w, int dim
) {
    G4_PDL_ENTRY();
    const int tok = blockIdx.y;
    if (tok >= pool_h * pool_w) return;
    const int py0 = (tok / pool_w) * 3;
    const int px0 = (tok % pool_w) * 3;
    const int patch_w = pool_w * 3;
    float* dst = out + (size_t)tok * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        float sum = 0.f;
        #pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 3; ++dx) {
                sum = __fadd_rn(sum, patches[((size_t)(py0 + dy) * patch_w + (px0 + dx)) * dim + j]);
            }
        }
        // Gemma4VisionPooler averages the 3x3 patches and scales by sqrt(hidden_size) in fp32
        // BEFORE Gemma4VisionModel applies standardization `(x - std_bias) * std_scale`.
        float v = __fmul_rn(__fmul_rn(sum, 1.0f / 9.0f), sqrtf((float)dim));
        if (std_bias && std_scale) {
            v = __fmul_rn(__fsub_rn(v, __bfloat162float(std_bias[j])), __bfloat162float(std_scale[j]));
        }
        dst[j] = v;
    }
}
