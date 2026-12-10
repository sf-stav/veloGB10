#pragma once
// gpu_kimi31/00_common.cuh — Common primitives for Kimi-K3.1-Pro:
//   - warp/block reductions
//   - RMSNorm (BF16 rounding matching kimi3/pointwise.py)
//   - LayerNorm with weight + bias (FP32 stats, for DSA indexer.k_norm)
//   - SiTU-GLU: beta * tanh(gate / beta) * sigmoid(gate) * (linear_beta * tanh(up / linear_beta))
//   - Element-wise sigmoid gate (DSA output gate g_proj)
//   - Embedding gather, residual/vector add, dtype conversions, argmax

__device__ __forceinline__ float k31_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float k31_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float k31_situ_pair(float gate, float up, float beta, float linear_beta) {
    const float sig = 1.0f / (1.0f + expf(-gate));
    const float g = beta * tanhf(gate / beta) * sig;
    const float u = (linear_beta > 0.0f) ? (linear_beta * tanhf(up / linear_beta)) : up;
    return g * u;
}

// RMSNorm matching canonical kimi3/pointwise.py:
//   normalized = bf16(x * rsqrt(mean(x^2) + eps))
//   out = bf16(weight * float(normalized))
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const float ws = k31_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = k31_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) * inv));
        y[i] = __float2bfloat16_rn(n_bf * __bfloat162float(weight[i]));
    }
}

// FP32 LayerNorm with weight + bias (used by Kimi-K3.1 DSA indexer.k_norm, D=128).
// grid: (M, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_layernorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 128) sum += __bfloat162float(x[i]);
    __shared__ float s_w[4];
    __shared__ float s_val;
    float ws = k31_warp_sum(sum);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float mean = (tid < 4) ? s_w[tid] : 0.0f;
    mean = k31_warp_sum(mean) / (float)D;
    if (tid == 0) s_val = mean;
    __syncthreads();
    mean = s_val;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < D; i += 128) {
        const float d = __bfloat162float(x[i]) - mean;
        var = fmaf(d, d, var);
    }
    ws = k31_warp_sum(var);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float inv = (tid < 4) ? s_w[tid] : 0.0f;
    inv = rsqrtf(k31_warp_sum(inv) / (float)D + eps);
    if (tid == 0) s_val = inv;
    __syncthreads();
    inv = s_val;

    for (int i = tid; i < D; i += 128) {
        const float v = (__bfloat162float(x[i]) - mean) * inv;
        const float res = fmaf(v, __bfloat162float(weight[i]), __bfloat162float(bias[i]));
        y[i] = __float2bfloat16_rn(res);
    }
}

// Element-wise SiTU-GLU on separate gate [M, W] and up [M, W] buffers -> out [M, W].
// grid: ((M * W + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_situ_mul_bf16(
        const __nv_bfloat16* __restrict__ gate,
        const __nv_bfloat16* __restrict__ up,
        __nv_bfloat16* __restrict__ out,
        int N, float beta, float linear_beta) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn(k31_situ_pair(g, u, beta, linear_beta));
}

// Element-wise sigmoid gate: x[i] = bf16(float(x[i]) * sigmoid(float(g[i]))).
extern "C" __global__ __launch_bounds__(256) void k31_sigmoid_gate_elemwise_bf16(
        __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ g,
        int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float xv = __bfloat162float(x[idx]);
    const float gv = __bfloat162float(g[idx]);
    const float s = 1.0f / (1.0f + expf(-gv));
    x[idx] = __float2bfloat16_rn(xv * s);
}

// BF16 vector add: dst[i] = bf16(float(dst[i]) + float(src[i])).
extern "C" __global__ __launch_bounds__(256) void k31_bf16_add_inplace(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

// Add TP-sliced routed_up [M, n_local] directly into dst [M, H] at columns [col0, col0 + n_local).
// Lets ONE single AllReduce(H) sum BOTH routed_up AND shared_experts together while cutting routed_up BW by 8x!
// grid: ((M * n_local + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_bf16_add_slice_inplace(
        __nv_bfloat16* __restrict__ dst,       // [M, H]
        const __nv_bfloat16* __restrict__ src, // [M, n_local]
        int M, int H, int col0, int n_local) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * n_local;
    if (idx >= tot) return;
    const int row = idx / n_local;
    const int col = idx - row * n_local;
    const size_t d_idx = (size_t)row * H + col0 + col;
    dst[d_idx] = __float2bfloat16_rn(__bfloat162float(dst[d_idx]) + __bfloat162float(src[idx]));
}

extern "C" __global__ __launch_bounds__(256) void k31_bf16_to_f32(
        const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __bfloat162float(src[idx]);
}

extern "C" __global__ __launch_bounds__(256) void k31_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

// Embedding gather (handles vocab-sharded or full embed_tokens):
// Writes row `ids[t] - v0` when `v0 <= ids[t] < v1`, else zeros (for AllReduce combine).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_embed_gather_bf16(
        const __nv_bfloat16* __restrict__ table,
        const int* __restrict__ ids,
        __nv_bfloat16* __restrict__ out,
        int M, int H, int v0, int v1) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int id = ids[t];
    __nv_bfloat16* dst = out + (size_t)t * H;
    if (id >= v0 && id < v1) {
        const __nv_bfloat16* src = table + (size_t)(id - v0) * H;
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = src[i];
    } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = z;
    }
}

// Argmax over local logits [M, V_local] BF16 -> (val_f32, global_idx_i32) per row.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_argmax_bf16(
        const __nv_bfloat16* __restrict__ logits,
        float* __restrict__ out_val,
        int* __restrict__ out_idx,
        int M, int V_local, int v_offset) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* l = logits + (size_t)row * V_local;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V_local; i += 256) {
        const float v = __bfloat162float(l[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        out_val[row] = bv;
        out_idx[row] = v_offset + bi;
    }
}

// Exact descending top-K (K <= 64) over local logits [M, V_local] BF16 -> (out_val[M, K], out_idx[M, K]).
// Zero .local stack frames; O(K * V_local / 256) in L1 cache (~15 us for V_local=20480, K=64).
// out_val[row*K + 0]/out_idx[row*K + 0] is also the exact greedy argmax for `row`!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_topk64_bf16(
        const __nv_bfloat16* __restrict__ logits,
        float* __restrict__ out_val,
        int* __restrict__ out_idx,
        int V_local, int v_offset, int K) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    const __nv_bfloat16* row_logits = logits + (size_t)row * (size_t)V_local;
    float* row_out_val = out_val + (size_t)row * (size_t)K;
    int* row_out_idx = out_idx + (size_t)row * (size_t)K;
    const int tid = threadIdx.x;
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float s_ceil_v;
    __shared__ int s_ceil_i;
    if (tid == 0) { s_ceil_v = 1e30f; s_ceil_i = -1; }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        const float ceil_v = s_ceil_v;
        const int ceil_i = s_ceil_i;
        float best_v = -1e30f;
        int best_i = -1;
        for (int i = tid; i < V_local; i += 256) {
            const float v = __bfloat162float(row_logits[i]);
            if (v < ceil_v || (v == ceil_v && i > ceil_i)) {
                if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = -1e30f;
            int bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (si[w] >= 0 && (bi < 0 || sv[w] > bv || (sv[w] == bv && si[w] < bi))) {
                    bv = sv[w];
                    bi = si[w];
                }
            }
            row_out_val[k] = bv;
            row_out_idx[k] = (bi >= 0) ? (v_offset + bi) : 0;
            s_ceil_v = bv;
            s_ceil_i = bi;
        }
        __syncthreads();
    }
}

// Sparse OpenAI sampling penalties (repetition / frequency / presence) applied directly on local
// vocab-sharded BF16 logits [rows, vn] covering global token IDs [v0, v0 + vn) BEFORE top-K/argmax.
// Zero .local stack frames; 100% exact across the full 163,840 vocabulary (even at TP=8!).
// grid: ((nnz + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_apply_penalties_sparse(
        __nv_bfloat16* __restrict__ logits,       // [rows, vn]
        const int* __restrict__ p_rows,           // [nnz]
        const uint32_t* __restrict__ p_toks,      // [nnz] global token ID
        const int* __restrict__ p_cnts,           // [nnz]
        const float* __restrict__ rep_p,          // [rows]
        const float* __restrict__ freq_p,         // [rows]
        const float* __restrict__ pres_p,         // [rows]
        int nnz, int v0, int vn) {
    K31_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= nnz) return;
    const int tok = (int)p_toks[i] - v0;
    if (tok < 0 || tok >= vn) return;
    const int r = p_rows[i];
    const int cnt = p_cnts[i];
    if (cnt <= 0) return;
    float l = __bfloat162float(logits[(size_t)r * (size_t)vn + (size_t)tok]);
    const float rp = rep_p[r];
    if (rp != 1.0f && rp > 0.0f) {
        l = (l > 0.0f) ? (l / rp) : (l * rp);
    }
    l -= freq_p[r] * (float)cnt + pres_p[r];
    logits[(size_t)r * (size_t)vn + (size_t)tok] = __float2bfloat16_rn(l);
}

// JSON-schema FSM bitset logit masking on local vocab-sharded BF16 logits [rows, vn] covering
// global token IDs [v0, v0 + vn). Disallowed tokens are set to -1e32f (below k31_topk64_bf16 /
// k31_argmax_bf16 / reduce_topk thresholds). Works identically for T == 0 and T > 0!
// grid: ((vn + 255) / 256, rows), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_apply_schema_mask(
        __nv_bfloat16* __restrict__ logits,       // [rows, vn]
        const uint32_t* __restrict__ words,       // [rows, nw]
        const int* __restrict__ active_flags,     // [rows]
        int rows, int v0, int vn, int nw) {
    K31_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= vn || r >= rows) return;
    if (active_flags[r] == 0) return;
    const int g = v0 + c;
    const int w_idx = g >> 5;
    const uint32_t bit = 1u << (g & 31);
    const bool allowed = (w_idx < nw) && ((words[(size_t)r * (size_t)nw + (size_t)w_idx] & bit) != 0u);
    if (!allowed) {
        logits[(size_t)r * (size_t)vn + (size_t)c] = __float2bfloat16_rn(-1.0e32f);
    }
}

// K10: Zero-host-bounce GPU pack of local top-K `(val, bits(id))` pairs into `[world, m, k, 2]` FP32
// AllReduce buffer (zeros all non-local rank slots on-GPU, eliminating 2x dtoh + 1x htod + host alloc!).
// grid: ((world * m * k + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_pack_topk_ar(
        const float* __restrict__ local_vals,     // [m * k] F32
        const int* __restrict__ local_idxs,       // [m * k] I32
        float* __restrict__ ar_buf,               // [world * m * k * 2] F32
        int rank, int world, int mk) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = world * mk;
    if (idx >= total) return;
    const int r = idx / mk;
    const int j = idx - r * mk;
    if (r == rank) {
        ar_buf[(size_t)idx * 2 + 0] = local_vals[j];
        ar_buf[(size_t)idx * 2 + 1] = __uint_as_float((uint32_t)local_idxs[j]);
    } else {
        ar_buf[(size_t)idx * 2 + 0] = 0.0f;
        ar_buf[(size_t)idx * 2 + 1] = 0.0f;
    }
}
