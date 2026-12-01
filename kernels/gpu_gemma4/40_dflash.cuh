// 40_dflash.cuh — Unified DFlash (`z-lab`, HD=128, B=16) & DFlash2 (`RedHatAI`, HD=256, B=8)
// block-diffusion speculative drafter kernels + greedy/sampled exact acceptance.
#pragma once

// Copy a tapped target hidden state [rows][D] f32 into tap slot `tap_idx` of `taps [rows][n_taps * D]` bf16.
extern "C" __global__ void __launch_bounds__(256) g4_dflash_tap_store(
    const float* __restrict__ hidden,
    __nv_bfloat16* __restrict__ taps,
    int rows, int dim, int tap_idx, int n_taps
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows) return;
    const float* src = hidden + (size_t)row * dim;
    __nv_bfloat16* dst = taps + ((size_t)row * n_taps + tap_idx) * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        dst[j] = __float2bfloat16_rn(src[j]);
    }
}

// SwiGLU activation (`silu(gate) * up`) writing BF16 directly for cuBLAS Tensor Core `w_down`.
extern "C" __global__ void __launch_bounds__(256) g4_dflash_silu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int dim
) {
    G4_PDL_ENTRY();
    const size_t total = (size_t)rows * dim;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < total; i += (size_t)gridDim.x * 256) {
        const float g = gate[i];
        const float sg = __fdiv_rn(g, __fadd_rn(1.0f, __expf(-g)));
        out_bf16[i] = __float2bfloat16_rn(__fmul_rn(sg, up[i]));
    }
}

// Fast F32 -> BF16 conversion to feed cuBLAS Tensor Core GEMMs (`attn_out -> wo`, etc.).
extern "C" __global__ void __launch_bounds__(256) g4_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    G4_PDL_ENTRY();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// Residual add: res[i] += sub[i]
extern "C" __global__ void __launch_bounds__(256) g4_dflash_res_add(
    float* __restrict__ res,
    const float* __restrict__ sub,
    int n
) {
    G4_PDL_ENTRY();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        res[i] = __fadd_rn(res[i], sub[i]);
    }
}

// Batch-invariant BF16 weight GEMM for DFlash / DFlash2 (arbitrary K, 1 warp per (row, out_col),
// zero stack frames): y[r][n] = sum_{k=0..K-1} x[r][k] * W[n][k].
// Grid: (N.div_ceil(8), rows, 1), block: 256 (8 warps per block = 8 output cols per block).
// x_is_bf16: 0 = x is f32, 1 = x is bf16.
extern "C" __global__ void __launch_bounds__(256) g4_bf16_gemm(
    const void* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w, // [N][K] bf16
    float* __restrict__ y,               // [rows][N] f32
    int rows, int n_out, int k_dim, int x_is_bf16
) {
    G4_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp;
    const int row = blockIdx.y;
    if (col >= n_out || row >= rows) return;

    const __nv_bfloat16* wr = w + (size_t)col * k_dim;
    float acc = 0.f;
    if (x_is_bf16) {
        const __nv_bfloat16* xr = (const __nv_bfloat16*)x_ptr + (size_t)row * k_dim;
        for (int k = lane; k < k_dim; k += 32) {
            acc = __fmaf_rn(__bfloat162float(xr[k]), __bfloat162float(wr[k]), acc);
        }
    } else {
        const float* xr = (const float*)x_ptr + (size_t)row * k_dim;
        for (int k = lane; k < k_dim; k += 32) {
            acc = __fmaf_rn(xr[k], __bfloat162float(wr[k]), acc);
        }
    }
    const float sum = g4_warp_sum(acc);
    if (lane == 0) {
        y[(size_t)row * n_out + col] = sum;
    }
}

// DFlash / DFlash2 QK-norm + rotate-half RoPE (HD=128 or HD=256) in-place on Q/K, and optional
// context KV ring append (no V-norm in Qwen3-style drafter layers).
// Grid: (nq + nkv, rows, 1), block: 32.
template <int HD>
__device__ __forceinline__ void g4_dflash_qk_rope_body(
    float* __restrict__ q,                // [rows][nq * HD] f32 (in-place)
    float* __restrict__ k,                // [rows][nkv * HD] f32 (in-place)
    const float* __restrict__ v,          // [rows][nkv * HD] f32 (only used if write_ctx != 0)
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,   // [HD/2]
    __nv_bfloat16* __restrict__ ctx_k,    // nullable ([ctx_cap][nkv * HD])
    __nv_bfloat16* __restrict__ ctx_v,    // nullable
    int rows, int nq, int nkv, int pos0, int ctx_cap, int write_ctx, float eps
) {
    constexpr int EPT = HD / 32; // 4 (HD=128) or 8 (HD=256)
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows || h >= nq + nkv) return;
    const int pos = pos0 + row;
    const bool is_q = (h < nq);
    const int hi = is_q ? h : (h - nq);
    float* ptr = is_q ? (q + ((size_t)row * nq + hi) * HD) : (k + ((size_t)row * nkv + hi) * HD);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float reg[EPT];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const float val = ptr[i * 32 + lane];
        reg[i] = val;
        ss = __fmaf_rn(val, val, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), (float)HD), eps));
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        reg[i] = __fmul_rn(__fmul_rn(reg[i], inv), __bfloat162float(nw[idx]));
    }
    constexpr int HALF_ITERS = EPT / 2;
    #pragma unroll
    for (int i = 0; i < HALF_ITERS; ++i) {
        const int j = i * 32 + lane;
        float s, c;
        g4_sincos(__fmul_rn((float)pos, inv_freq[j]), s, c);
        const float x0 = reg[i];
        const float x1 = reg[i + HALF_ITERS];
        reg[i] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
        reg[i + HALF_ITERS] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
    }
    #pragma unroll
    for (int i = 0; i < EPT; ++i) ptr[i * 32 + lane] = reg[i];

    if (!is_q && write_ctx && ctx_k && ctx_v && ctx_cap > 0) {
        const int slot = pos % ctx_cap;
        const size_t dst_off = ((size_t)slot * nkv + hi) * HD;
        const float* vp = v + ((size_t)row * nkv + hi) * HD;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            const int idx = i * 32 + lane;
            ctx_k[dst_off + idx] = __float2bfloat16_rn(reg[i]);
            ctx_v[dst_off + idx] = __float2bfloat16_rn(vp[idx]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_qk_rope_hd128(
    float* q, float* k, const float* v,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    __nv_bfloat16* ctx_k, __nv_bfloat16* ctx_v,
    int rows, int nq, int nkv, int pos0, int ctx_cap, int write_ctx, float eps
) {
    G4_PDL_ENTRY();
    g4_dflash_qk_rope_body<128>(q, k, v, q_norm_w, k_norm_w, inv_freq, ctx_k, ctx_v,
                                rows, nq, nkv, pos0, ctx_cap, write_ctx, eps);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_qk_rope_hd256(
    float* q, float* k, const float* v,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    __nv_bfloat16* ctx_k, __nv_bfloat16* ctx_v,
    int rows, int nq, int nkv, int pos0, int ctx_cap, int write_ctx, float eps
) {
    G4_PDL_ENTRY();
    g4_dflash_qk_rope_body<256>(q, k, v, q_norm_w, k_norm_w, inv_freq, ctx_k, ctx_v,
                                rows, nq, nkv, pos0, ctx_cap, write_ctx, eps);
}

// DFlash2 dynamic grouped depthwise conv (k=2, group_size=16) over a `B`-token block:
//   base_kernel: [2, 2, dim] bf16 (dir 0 = backward offset -1..0, dir 1 = forward offset 0..+1)
//   dyn_proj:    [B][2 * 2 * (dim / group_size)] f32 (from `x @ kernel_projection.T`)
//   out[b][c] = sum_{k=0..1} (base[0][k][c] + dyn[b][0][k][c/g]) * x[b - k][c]
//             + sum_{k=0..1} (base[1][k][c] + dyn[b][1][k][c/g]) * x[b + k][c]
extern "C" __global__ void __launch_bounds__(256) g4_dflash2_conv(
    const float* __restrict__ x,              // [B][dim] f32
    const __nv_bfloat16* __restrict__ base_k, // [2][2][dim] bf16
    const float* __restrict__ dyn_k,          // [B][4 * n_groups] f32
    float* __restrict__ out,                  // [B][dim] f32
    int block_sz, int dim, int group_size
) {
    G4_PDL_ENTRY();
    const int b = blockIdx.y;
    if (b >= block_sz) return;
    const int n_groups = dim / group_size;
    const float* dk = dyn_k + (size_t)b * (4 * n_groups);
    for (int c = blockIdx.x * 256 + threadIdx.x; c < dim; c += gridDim.x * 256) {
        const int g = c / group_size;
        const float w_b0 = __fadd_rn(__bfloat162float(base_k[(0 * 2 + 0) * dim + c]), dk[0 * n_groups + g]);
        const float w_b1 = __fadd_rn(__bfloat162float(base_k[(0 * 2 + 1) * dim + c]), dk[1 * n_groups + g]);
        const float w_f0 = __fadd_rn(__bfloat162float(base_k[(1 * 2 + 0) * dim + c]), dk[2 * n_groups + g]);
        const float w_f1 = __fadd_rn(__bfloat162float(base_k[(1 * 2 + 1) * dim + c]), dk[3 * n_groups + g]);
        const float x0 = x[(size_t)b * dim + c];
        const float xm = (b > 0) ? x[(size_t)(b - 1) * dim + c] : 0.f;
        const float xp = (b + 1 < block_sz) ? x[(size_t)(b + 1) * dim + c] : 0.f;
        out[(size_t)b * dim + c] = __fmaf_rn(w_b0, x0, __fmaf_rn(w_b1, xm, __fmaf_rn(w_f0, x0, __fmul_rn(w_f1, xp))));
    }
}

// Non-causal block-diffusion draft attention (block B = 2..=16 attends bidirectionally to prefix
// target-tap KV context `[ctx_lo..ctx_len)` + all `B` draft block KV tokens; standard 1/sqrt(HD) scale).
template <int HD>
__device__ __forceinline__ void g4_dflash_attn_body(
    const float* __restrict__ q,          // [B][nq * HD] f32
    const __nv_bfloat16* __restrict__ ctx_k, // [ctx_cap][nkv * HD] bf16
    const __nv_bfloat16* __restrict__ ctx_v,
    const float* __restrict__ blk_k,      // [B][nkv * HD] f32
    const float* __restrict__ blk_v,
    float* __restrict__ out,              // [B][nq * HD] f32
    int block_sz, int ctx_lo, int ctx_len, int nq, int nkv, int ctx_cap, float scale
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= block_sz) return;
    const int kvh = h / (nq / nkv);
    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }
    float m_max = -3.402823466e+38f, l_sum = 0.f;

    // 1. Attend over sliding/full target context KV
    for (int p = ctx_lo; p < ctx_len; ++p) {
        const int slot = p % ctx_cap;
        const size_t off = ((size_t)slot * nkv + kvh) * HD;
        const __nv_bfloat16* kp = ctx_k + off;
        const __nv_bfloat16* vp = ctx_v + off;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], __bfloat162float(kp[i * 32 + lane]), dot);
        const float score = __fmul_rn(g4_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, __bfloat162float(vp[i * 32 + lane])));
    }
    // 2. Bidirectional self-attention over all B block positions
    for (int b = 0; b < block_sz; ++b) {
        const size_t off = ((size_t)b * nkv + kvh) * HD;
        const float* kp = blk_k + off;
        const float* vp = blk_v + off;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], kp[i * 32 + lane], dot);
        const float score = __fmul_rn(g4_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, vp[i * 32 + lane]));
    }
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_attn_hd128(
    const float* q, const __nv_bfloat16* ctx_k, const __nv_bfloat16* ctx_v,
    const float* blk_k, const float* blk_v, float* out,
    int block_sz, int ctx_lo, int ctx_len, int nq, int nkv, int ctx_cap, float scale
) {
    G4_PDL_ENTRY();
    g4_dflash_attn_body<128>(q, ctx_k, ctx_v, blk_k, blk_v, out, block_sz, ctx_lo, ctx_len, nq, nkv, ctx_cap, scale);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_attn_hd256(
    const float* q, const __nv_bfloat16* ctx_k, const __nv_bfloat16* ctx_v,
    const float* blk_k, const float* blk_v, float* out,
    int block_sz, int ctx_lo, int ctx_len, int nq, int nkv, int ctx_cap, float scale
) {
    G4_PDL_ENTRY();
    g4_dflash_attn_body<256>(q, ctx_k, ctx_v, blk_k, blk_v, out, block_sz, ctx_lo, ctx_len, nq, nkv, ctx_cap, scale);
}

// =============================================================================
// Batched Multi-Lane & CUDA-Graph-Capturable DFlash / DFlash2 Kernels
//   - All lane KV rings live in ONE contiguous `[max_lanes][ctx_cap][nkv * HD]` pool per layer.
//   - Dynamic per-row `(row_pos[row], row_lane[row])` and per-lane `(lane_ctx_lo[l], lane_ctx_len[l])`
//     are read from persistent device buffers -> ONE captured CUDA Graph replays for ANY positions,
//     ANY lane subset, and `1..=8` concurrent lanes packed into `n_lanes * block_sz <= 32` rows!
// =============================================================================

// Gather accepted target tap rows (`src_row_idx[0..n_out]`) and slice this rank's column band
// `[fc_k0 .. fc_k0 + fc_k_loc)` of `taps_src [total_rows][k_in]` into contiguous `taps_dst [n_out][fc_k_loc]`.
// Grid: (ceil(fc_k_loc / 256), n_out, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) g4_dflash_gather_taps(
    const __nv_bfloat16* __restrict__ taps_src,
    const int* __restrict__ src_row_idx,
    __nv_bfloat16* __restrict__ taps_dst,
    int n_out, int k_in, int fc_k0, int fc_k_loc
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= n_out) return;
    const int src_r = src_row_idx[row];
    const __nv_bfloat16* src = taps_src + (size_t)src_r * k_in + fc_k0;
    __nv_bfloat16* dst = taps_dst + (size_t)row * fc_k_loc;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < fc_k_loc; j += gridDim.x * 256) {
        dst[j] = src[j];
    }
}

// Extract the `n_lanes * (block_sz - 1)` non-anchor draft hidden states from `blk_h [n_lanes * block_sz][dim]`
// into contiguous `out_h [n_lanes * (block_sz - 1)][dim]` for ONE batched `norm_and_lm_head + sample`.
// Grid: (ceil(dim / 256), n_lanes * (block_sz - 1), 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) g4_dflash_extract_draft_hidden(
    const float* __restrict__ blk_h,
    float* __restrict__ out_h,
    int n_lanes, int block_sz, int dim
) {
    G4_PDL_ENTRY();
    const int out_r = blockIdx.y;
    const int per = block_sz - 1;
    if (out_r >= n_lanes * per) return;
    const int li = out_r / per;
    const int j = out_r - li * per;
    const int src_r = li * block_sz + (j + 1);
    const float* src = blk_h + (size_t)src_r * dim;
    float* dst = out_h + (size_t)out_r * dim;
    for (int c = blockIdx.x * 256 + threadIdx.x; c < dim; c += gridDim.x * 256) {
        dst[c] = src[c];
    }
}

template <int HD>
__device__ __forceinline__ void g4_dflash_qk_rope_batch_body(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    __nv_bfloat16* __restrict__ ctx_k_pool, // [max_lanes][ctx_cap][nkv * HD] (nullable when write_ctx == 0)
    __nv_bfloat16* __restrict__ ctx_v_pool,
    int rows, int nq, int nkv, int ctx_cap, int write_ctx, float eps
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows || h >= nq + nkv) return;
    const int pos = row_pos[row];
    const bool is_q = (h < nq);
    const int hi = is_q ? h : (h - nq);
    float* ptr = is_q ? (q + ((size_t)row * nq + hi) * HD) : (k + ((size_t)row * nkv + hi) * HD);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float reg[EPT];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const float val = ptr[i * 32 + lane];
        reg[i] = val;
        ss = __fmaf_rn(val, val, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), (float)HD), eps));
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        reg[i] = __fmul_rn(__fmul_rn(reg[i], inv), __bfloat162float(nw[idx]));
    }
    constexpr int HALF_ITERS = EPT / 2;
    #pragma unroll
    for (int i = 0; i < HALF_ITERS; ++i) {
        const int j = i * 32 + lane;
        float s, c;
        g4_sincos(__fmul_rn((float)pos, inv_freq[j]), s, c);
        const float x0 = reg[i];
        const float x1 = reg[i + HALF_ITERS];
        reg[i] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
        reg[i + HALF_ITERS] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
    }
    #pragma unroll
    for (int i = 0; i < EPT; ++i) ptr[i * 32 + lane] = reg[i];

    if (!is_q && write_ctx && ctx_k_pool && ctx_v_pool && ctx_cap > 0) {
        const int l_id = row_lane[row];
        const int slot = pos % ctx_cap;
        const size_t lane_off = (size_t)l_id * ctx_cap * (size_t)(nkv * HD);
        const size_t dst_off = lane_off + ((size_t)slot * nkv + hi) * HD;
        const float* vp = v + ((size_t)row * nkv + hi) * HD;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            const int idx = i * 32 + lane;
            ctx_k_pool[dst_off + idx] = __float2bfloat16_rn(reg[i]);
            ctx_v_pool[dst_off + idx] = __float2bfloat16_rn(vp[idx]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_qk_rope_batch_hd128(
    float* q, float* k, const float* v,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    __nv_bfloat16* ctx_k_pool, __nv_bfloat16* ctx_v_pool,
    int rows, int nq, int nkv, int ctx_cap, int write_ctx, float eps
) {
    G4_PDL_ENTRY();
    g4_dflash_qk_rope_batch_body<128>(q, k, v, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                      ctx_k_pool, ctx_v_pool, rows, nq, nkv, ctx_cap, write_ctx, eps);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_qk_rope_batch_hd256(
    float* q, float* k, const float* v,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    __nv_bfloat16* ctx_k_pool, __nv_bfloat16* ctx_v_pool,
    int rows, int nq, int nkv, int ctx_cap, int write_ctx, float eps
) {
    G4_PDL_ENTRY();
    g4_dflash_qk_rope_batch_body<256>(q, k, v, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                      ctx_k_pool, ctx_v_pool, rows, nq, nkv, ctx_cap, write_ctx, eps);
}

// Batched DFlash2 dynamic grouped depthwise conv over `n_lanes` independent blocks of `block_sz`
// packed into `[n_lanes * block_sz][dim]` (clamped strictly to each lane's own block boundaries).
extern "C" __global__ void __launch_bounds__(256) g4_dflash2_conv_batch(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const float* __restrict__ dyn_k,
    float* __restrict__ out,
    int total_rows, int block_sz, int dim, int group_size
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= total_rows) return;
    const int blk_idx = row / block_sz;
    const int b = row - blk_idx * block_sz;
    const int row0 = blk_idx * block_sz;
    const int n_groups = dim / group_size;
    const float* dk = dyn_k + (size_t)row * (4 * n_groups);
    for (int c = blockIdx.x * 256 + threadIdx.x; c < dim; c += gridDim.x * 256) {
        const int g = c / group_size;
        const float w_b0 = __fadd_rn(__bfloat162float(base_k[(0 * 2 + 0) * dim + c]), dk[0 * n_groups + g]);
        const float w_b1 = __fadd_rn(__bfloat162float(base_k[(0 * 2 + 1) * dim + c]), dk[1 * n_groups + g]);
        const float w_f0 = __fadd_rn(__bfloat162float(base_k[(1 * 2 + 0) * dim + c]), dk[2 * n_groups + g]);
        const float w_f1 = __fadd_rn(__bfloat162float(base_k[(1 * 2 + 1) * dim + c]), dk[3 * n_groups + g]);
        const float x0 = x[(size_t)row * dim + c];
        const float xm = (b > 0) ? x[(size_t)(row0 + b - 1) * dim + c] : 0.f;
        const float xp = (b + 1 < block_sz) ? x[(size_t)(row0 + b + 1) * dim + c] : 0.f;
        out[(size_t)row * dim + c] = __fmaf_rn(w_b0, x0, __fmaf_rn(w_b1, xm, __fmaf_rn(w_f0, x0, __fmul_rn(w_f1, xp))));
    }
}

template <int HD>
__device__ __forceinline__ void g4_dflash_attn_batch_body(
    const float* __restrict__ q,               // [total_rows][nq * HD] f32
    const __nv_bfloat16* __restrict__ ctx_k_pool, // [max_lanes][ctx_cap][nkv * HD] bf16
    const __nv_bfloat16* __restrict__ ctx_v_pool,
    const float* __restrict__ blk_k,           // [total_rows][nkv * HD] f32
    const float* __restrict__ blk_v,
    const int* __restrict__ row_lane,          // [total_rows]
    const int* __restrict__ lane_ctx_lo,       // [max_lanes]
    const int* __restrict__ lane_ctx_len,      // [max_lanes]
    float* __restrict__ out,                   // [total_rows][nq * HD] f32
    int total_rows, int block_sz, int nq, int nkv, int ctx_cap, float scale
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= total_rows) return;
    const int kvh = h / (nq / nkv);
    const int l_id = row_lane[row];
    const int ctx_lo = lane_ctx_lo[l_id];
    const int ctx_len = lane_ctx_len[l_id];
    const int blk_row0 = (row / block_sz) * block_sz;
    const size_t lane_off = (size_t)l_id * ctx_cap * (size_t)(nkv * HD);

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }
    float m_max = -3.402823466e+38f, l_sum = 0.f;

    // 1. Attend over this lane's sliding/full target-tap context KV ring
    for (int p = ctx_lo; p < ctx_len; ++p) {
        const int slot = p % ctx_cap;
        const size_t off = lane_off + ((size_t)slot * nkv + kvh) * HD;
        const __nv_bfloat16* kp = ctx_k_pool + off;
        const __nv_bfloat16* vp = ctx_v_pool + off;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], __bfloat162float(kp[i * 32 + lane]), dot);
        const float score = __fmul_rn(g4_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, __bfloat162float(vp[i * 32 + lane])));
    }
    // 2. Bidirectional self-attention strictly within this lane's `block_sz` draft block
    for (int b = 0; b < block_sz; ++b) {
        const size_t off = ((size_t)(blk_row0 + b) * nkv + kvh) * HD;
        const float* kp = blk_k + off;
        const float* vp = blk_v + off;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], kp[i * 32 + lane], dot);
        const float score = __fmul_rn(g4_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, vp[i * 32 + lane]));
    }
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_attn_batch_hd128(
    const float* q, const __nv_bfloat16* ctx_k_pool, const __nv_bfloat16* ctx_v_pool,
    const float* blk_k, const float* blk_v,
    const int* row_lane, const int* lane_ctx_lo, const int* lane_ctx_len,
    float* out,
    int total_rows, int block_sz, int nq, int nkv, int ctx_cap, float scale
) {
    G4_PDL_ENTRY();
    g4_dflash_attn_batch_body<128>(q, ctx_k_pool, ctx_v_pool, blk_k, blk_v, row_lane, lane_ctx_lo, lane_ctx_len,
                                   out, total_rows, block_sz, nq, nkv, ctx_cap, scale);
}

extern "C" __global__ void __launch_bounds__(32) g4_dflash_attn_batch_hd256(
    const float* q, const __nv_bfloat16* ctx_k_pool, const __nv_bfloat16* ctx_v_pool,
    const float* blk_k, const float* blk_v,
    const int* row_lane, const int* lane_ctx_lo, const int* lane_ctx_len,
    float* out,
    int total_rows, int block_sz, int nq, int nkv, int ctx_cap, float scale
) {
    G4_PDL_ENTRY();
    g4_dflash_attn_batch_body<256>(q, ctx_k_pool, ctx_v_pool, blk_k, blk_v, row_lane, lane_ctx_lo, lane_ctx_len,
                                   out, total_rows, block_sz, nq, nkv, ctx_cap, scale);
}

// Blackwell BF16 Tensor-Core Split-KV DFlash Context + Block Attention (HD=128, 0 spills!).
// Reads the 2048-token DFlash BF16 context KV ring ONCE per 64-Q-row tile (64x less HBM read
// than scalar 1-warp-per-head!) and distributes context across `n_splits` SMs (sp==0 includes blk_k/v).
// Grid: (ceil(total_rows / tile_rows), nkv, n_splits), block: 128 (4 warps = 64 Q-rows/CTA), smem: 16384 B.
extern "C" __global__ void __launch_bounds__(128, 2) g4_dflash_attn_tc_hd128(
    const float* __restrict__ Q,                 // [total_rows][nq * 128] f32
    const __nv_bfloat16* __restrict__ ctx_k_pool,// [max_lanes][ctx_cap][nkv * 128] bf16
    const __nv_bfloat16* __restrict__ ctx_v_pool,
    const float* __restrict__ blk_k,             // [total_rows][nkv * 128] f32
    const float* __restrict__ blk_v,
    const int* __restrict__ row_lane,            // [total_rows]
    const int* __restrict__ lane_ctx_lo,         // [max_lanes]
    const int* __restrict__ lane_ctx_len,        // [max_lanes]
    float* __restrict__ part_o,                  // [n_splits][total_rows][nq][128] f32
    float* __restrict__ part_lse,                // [n_splits][total_rows][nq][2] f32
    int total_rows, int block_sz, int tile_rows, int nq, int nkv, int ctx_cap, int n_splits, float scale
) {
    G4_PDL_ENTRY();
    constexpr int HD = 128, BC = 32, NT = 128;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* Ksm = smem;                   // 8 KiB
    __nv_bfloat16* Vsm = smem + BC * HD;         // 8 KiB

    const int g = nq / nkv;
    const int kvh = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int t0 = (int)blockIdx.x * tile_rows;
    if (t0 >= total_rows) return;
    const int t_end = min(t0 + tile_rows, total_rows);
    const int l_id = row_lane[t0];
    const int blk_row0 = (t0 / block_sz) * block_sz;
    const int ctx_lo = lane_ctx_lo[l_id];
    const int ctx_len = lane_ctx_len[l_id];
    const int ctx_cnt = (ctx_len > ctx_lo) ? (ctx_len - ctx_lo) : 0;

    const int n_active = (t_end - t0) * g;
    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const bool act0 = (rr0 < n_active && ttok0 < t_end);
    const bool act1 = (rr1 < n_active && ttok1 < t_end);

    const int n_ctx_tiles = (ctx_cnt + BC - 1) / BC;
    const int tiles_per_sp = (n_ctx_tiles + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_ctx_tiles, ti_lo + tiles_per_sp);
    const bool do_blk = (sp == 0);

    if (ti_lo >= ti_hi && !do_blk) {
        if (act0) {
            const size_t ob = (((size_t)sp * total_rows + ttok0) * nq + hed0) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * total_rows + ttok0) * nq + hed0) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * total_rows + ttok1) * nq + hed1) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * total_rows + ttok1) * nq + hed1) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, total_rows - 1), ctok1 = min(ttok1, total_rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD, qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    const size_t kv_lane_off = (size_t)l_id * ctx_cap * (size_t)(nkv * HD);
    const size_t kv_h_off = (size_t)kvh * HD;
    const size_t kv_stride = (size_t)(nkv * HD);

    auto run_tile = [&](int valid_n) {
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 8) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(Ksm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = 8 * j + 2 * (lane & 3) + (e & 1);
                float v = (key < valid_n) ? (s[j][e] * scale) : -1e30f;
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 8) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(Vsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
    };

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int p0 = ctx_lo + ti * BC;
        const int vn = min(BC, ctx_len - p0);
        #pragma unroll 4
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key = c >> 4, chunk = c & 15;
            const bool valid = (key < vn);
            const int slot = (valid ? (p0 + key) : (ctx_len - 1)) % ctx_cap;
            const int cs = (chunk & 8) | ((chunk & 7) ^ (key & 7));
            const size_t off = kv_lane_off + (size_t)slot * kv_stride + kv_h_off + (chunk << 3);
            g4_cp16(Ksm + key * HD + (cs << 3), ctx_k_pool + off, valid);
            g4_cp16(Vsm + key * HD + (cs << 3), ctx_v_pool + off, valid);
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        run_tile(vn);
        __syncthreads();
    }

    if (do_blk) {
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key = c >> 4, chunk = c & 15;
            const int cs = (chunk & 8) | ((chunk & 7) ^ (key & 7));
            __nv_bfloat16* kd = Ksm + key * HD + (cs << 3);
            __nv_bfloat16* vd = Vsm + key * HD + (cs << 3);
            if (key < block_sz) {
                const size_t off = ((size_t)(blk_row0 + key) * nkv + kvh) * HD + (chunk << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kd[i] = __float2bfloat16_rn(blk_k[off + i]);
                    vd[i] = __float2bfloat16_rn(blk_v[off + i]);
                }
            } else {
                *reinterpret_cast<uint4*>(kd) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vd) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        run_tile(block_sz);
    }

    if (act0) {
        const size_t ob = (((size_t)sp * total_rows + ttok0) * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][0]; part_o[ob + d + 1] = o[j][1]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * total_rows + ttok0) * nq + hed0) * 2;
            part_lse[li + 0] = (l0 > 0.f) ? m0 : -3.402823466e+38f; part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * total_rows + ttok1) * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][2]; part_o[ob + d + 1] = o[j][3]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * total_rows + ttok1) * nq + hed1) * 2;
            part_lse[li + 0] = (l1 > 0.f) ? m1 : -3.402823466e+38f; part_lse[li + 1] = l1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_combine_hd128(
    const float* part_o, const float* part_lse, float* out, int rows, int nq, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_combine_body<128>(part_o, part_lse, out, rows, nq, n_splits);
}
