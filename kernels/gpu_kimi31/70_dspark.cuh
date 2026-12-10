// =============================================================================
// 70_dspark.cuh — DSpark block-parallel + sequential Markov drafter kernels
//                 for moonshotai/Kimi-K3.1-Pro (`Inferact/Kimi-K3.1-Pro-DSpark`
//                 BF16 & `darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6` MUL1).
//
// All kernels follow sm_121a PDL discipline (K31_PDL_ENTRY()), 0 spills,
// 0 .local memory, and dedicated __shared__ scalar slots + __syncthreads().
// =============================================================================

extern "C" __global__ void k31_dspark_tap_add_bf16(
    const __nv_bfloat16* __restrict__ partial_block,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ taps,
    int m, int h, int tap_idx, int n_taps)
{
    K31_PDL_ENTRY();
    int total = m * h;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = idx / h;
    int col = idx - row * h;
    float v = __bfloat162float(partial_block[idx]) + __bfloat162float(delta[idx]);
    taps[(size_t)row * (size_t)(n_taps * h) + (size_t)tap_idx * (size_t)h + (size_t)col] =
        __float2bfloat16(v);
}

// Extract column slice [rows, dst_cols] at `col_off` from row-major [rows, src_cols]
extern "C" __global__ void k31_dspark_slice_cols_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows, int src_cols, int col_off, int dst_cols)
{
    K31_PDL_ENTRY();
    int total = rows * dst_cols;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / dst_cols;
    int c = idx - r * dst_cols;
    dst[idx] = src[(size_t)r * (size_t)src_cols + (size_t)(col_off + c)];
}

// Plain Qwen3RMSNorm: out[r, i] = (x[r, i] / sqrt(mean(x^2) + eps)) * w[i]
extern "C" __global__ void k31_dspark_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int h, float eps)
{
    K31_PDL_ENTRY();
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)h;
    __nv_bfloat16* orow = out + (size_t)r * (size_t)h;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float s_w[8];
    __shared__ float s_inv;
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += s_w[i];
        s_inv = rsqrtf(tot / (float)h + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        orow[i] = __float2bfloat16(v);
    }
}

// Per-head Qwen3RMSNorm + NeoX half-split RoPE (supports head_dim == 64, blockDim.x == 64).
// If ring_cap > 0, stores into dst[(pos % ring_cap), head, d]; else dst[r, head, d] (in-place safe).
extern "C" __global__ void k31_dspark_qknorm_rope_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst,
    int rows, int heads, int head_dim, int pos_start, int ring_cap,
    float rope_theta, float eps)
{
    K31_PDL_ENTRY();
    int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int r = rh / heads;
    int h = rh - r * heads;
    int pos = pos_start + r;
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    float v = __bfloat162float(sr[d]);
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    __shared__ float s_w[2];
    __shared__ float s_inv;
    __shared__ float s_normed[64];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    s_normed[d] = v * s_inv * __bfloat162float(norm_w[d]);
    __syncthreads();

    int half = head_dim >> 1;
    int j = (d < half) ? d : (d - half);
    float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float angle = (float)pos * inv_freq;
    float c, s;
    __sincosf(angle, &s, &c);
    float x1 = s_normed[j];
    float x2 = s_normed[j + half];
    float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    size_t dst_row = (ring_cap > 0) ? (size_t)(pos % ring_cap) : (size_t)r;
    dst[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16(rot);
}

// Store V rows [rows, heads, head_dim] into 2048-slot ring buffer at (pos_start + r) % ring_cap
extern "C" __global__ void k31_dspark_ring_store_v_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_ring,
    int rows, int heads, int head_dim, int pos_start, int ring_cap)
{
    K31_PDL_ENTRY();
    int stride = heads * head_dim;
    int total = rows * stride;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / stride;
    int rem = idx - r * stride;
    int slot = (pos_start + r) % ring_cap;
    dst_ring[(size_t)slot * (size_t)stride + (size_t)rem] = src[idx];
}

// Causal/non-causal Sliding-Window GQA attention for DSpark block (block_len <= 16, head_dim == 64).
// Grid: (block_len * q_heads, 1, 1), Block: (64, 1, 1).
__device__ __forceinline__ float2 k31_ldg_bf162_f2(const __nv_bfloat16* p) {
    union {
        uint32_t u;
        __nv_bfloat162 b;
    } cvt;
    cvt.u = __ldg(reinterpret_cast<const uint32_t*>(p));
    return __bfloat1622float2(cvt.b);
}

// Vectorized 8-way in-CTA Split-KV SWA GQA attention (head_dim == 64 fast path):
//   * 1 warp (32 lanes) owns all 64 dims (2 dims/lane via bf162 __ldg coalesced 128B reads)
//   * Up to 8 warps (block=256) split context ring [c_start, ctx_len) and block [0, j_end)
//     with ZERO __syncthreads() inside the entire 2048-token loop!
//   * Single epilogue __syncthreads() merges per-warp online softmax (m, l, acc0, acc1) in warp 0.
__device__ __forceinline__ void k31_dspark_swa_attn_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int block_len, int q_heads, int kv_heads, int head_dim,
    int ctx_len, int ring_cap, int window, int is_causal)
{
    int bqh = blockIdx.x;
    if (bqh >= block_len * q_heads) return;

    int b = bqh / q_heads;
    int qh = bqh - b * q_heads;
    int q_per_kv = q_heads / kv_heads;
    int kvh = qh / q_per_kv;

    int q_pos = ctx_len + b;
    int c_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    int j_end = is_causal ? (b + 1) : block_len;

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc0[8][32];
    __shared__ float s_acc1[8][32];

    if (head_dim == 64 && (blockDim.x & 31) == 0 && blockDim.x <= 256) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int nwarps = blockDim.x >> 5;

        // Pre-scale q by 1/sqrt(64) = 0.125 (exact power of 2 -> bit-exact, saves mul per token)
        float2 qf = k31_ldg_bf162_f2(q + (size_t)bqh * 64 + (size_t)(lane * 2));
        qf.x *= 0.125f;
        qf.y *= 0.125f;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        const size_t kv_stride = (size_t)kv_heads * 64;
        const size_t kvh_off = (size_t)kvh * 64 + (size_t)(lane * 2);
        const __nv_bfloat16* kr = k_ring + kvh_off;
        const __nv_bfloat16* vr = v_ring + kvh_off;
        const int mask_cap = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;

        // 1. Committed context KV ring: strided across all warps, ZERO barriers in loop
        for (int c = c_start + warp; c < ctx_len; c += nwarps) {
            size_t slot = (mask_cap >= 0) ? (size_t)(c & mask_cap) : (size_t)(c % ring_cap);
            size_t off = slot * kv_stride;
            float2 kf = k31_ldg_bf162_f2(kr + off);
            float prod = fmaf(qf.x, kf.x, qf.y * kf.y);
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, sh);
            float m_new = fmaxf(m_max, prod);
            float alpha = __expf(m_max - m_new);
            float p = __expf(prod - m_new);
            float2 vf = k31_ldg_bf162_f2(vr + off);
            acc0 = fmaf(acc0, alpha, p * vf.x);
            acc1 = fmaf(acc1, alpha, p * vf.y);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;
        }

        // 2. Current block KV: distributed across warps, ZERO barriers in loop
        const __nv_bfloat16* kb = k_blk + kvh_off;
        const __nv_bfloat16* vb = v_blk + kvh_off;
        for (int j = warp; j < j_end; j += nwarps) {
            size_t off = (size_t)j * kv_stride;
            float2 kf = k31_ldg_bf162_f2(kb + off);
            float prod = fmaf(qf.x, kf.x, qf.y * kf.y);
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, sh);
            float m_new = fmaxf(m_max, prod);
            float alpha = __expf(m_max - m_new);
            float p = __expf(prod - m_new);
            float2 vf = k31_ldg_bf162_f2(vb + off);
            acc0 = fmaf(acc0, alpha, p * vf.x);
            acc1 = fmaf(acc1, alpha, p * vf.y);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;
        }

        if (nwarps == 1) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out + (size_t)bqh * 64);
            out2[lane] = __float22bfloat162_rn(make_float2(acc0 * inv_l, acc1 * inv_l));
            return;
        }

        if (lane == 0) {
            s_m[warp] = m_max;
            s_l[warp] = l_sum;
        }
        s_acc0[warp][lane] = acc0;
        s_acc1[warp][lane] = acc1;
        __syncthreads();

        if (warp == 0) {
            float g_m = s_m[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w < nwarps) g_m = fmaxf(g_m, s_m[w]);
            }
            float g_l = 0.0f;
            float g_acc0 = 0.0f;
            float g_acc1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < nwarps) {
                    float wl = s_l[w];
                    if (wl > 0.0f) {
                        float corr = __expf(s_m[w] - g_m);
                        g_l = fmaf(wl, corr, g_l);
                        g_acc0 = fmaf(s_acc0[w][lane], corr, g_acc0);
                        g_acc1 = fmaf(s_acc1[w][lane], corr, g_acc1);
                    }
                }
            }
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out + (size_t)bqh * 64);
            out2[lane] = __float22bfloat162_rn(make_float2(g_acc0 * inv_l, g_acc1 * inv_l));
        }
        return;
    }

    // Generic fallback for non-64 head_dim
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int lane = d & 31;
    int warp = d >> 5;
    float qd = __bfloat162float(q[(size_t)bqh * (size_t)head_dim + (size_t)d]);
    float scale = rsqrtf((float)head_dim);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    size_t kv_stride = (size_t)kv_heads * (size_t)head_dim;

    for (int c = c_start; c < ctx_len; ++c) {
        size_t slot = (size_t)(c % ring_cap);
        size_t base = slot * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_ring[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_m[warp] = prod;
        __syncthreads();
        if (d == 0) s_l[0] = (s_m[0] + (head_dim > 32 ? s_m[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_l[0];
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = __bfloat162float(v_ring[base]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    for (int j = 0; j < j_end; ++j) {
        size_t base = (size_t)j * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_blk[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_m[warp] = prod;
        __syncthreads();
        if (d == 0) s_l[0] = (s_m[0] + (head_dim > 32 ? s_m[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_l[0];
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = __bfloat162float(v_blk[base]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[(size_t)bqh * (size_t)head_dim + (size_t)d] = __float2bfloat16(acc * inv_l);
}

extern "C" __global__ __launch_bounds__(256) void k31_dspark_swa_attn_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int block_len, int q_heads, int kv_heads, int head_dim,
    int ctx_len, int ring_cap, int window, int is_causal)
{
    K31_PDL_ENTRY();
    k31_dspark_swa_attn_impl(
        q, k_ring, v_ring, k_blk, v_blk, out,
        block_len, q_heads, kv_heads, head_dim,
        ctx_len, ring_cap, window, is_causal);
}

// Standard SwiGLU: out[i] = silu(gate[i]) * up[i]
extern "C" __global__ void k31_dspark_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    K31_PDL_ENTRY();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float s = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(s * u);
}

// In-place residual add: dst[i] += add[i]
extern "C" __global__ void k31_dspark_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ add,
    int n)
{
    K31_PDL_ENTRY();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(add[idx]));
}

// Fused FP32 (base_row[v] + bias_row[v]) local argmax over [0..v_local).
// Deterministic tie-break: strictly greater value, or equal value with smaller global index.
extern "C" __global__ void k31_dspark_add_argmax_bf16(
    const __nv_bfloat16* __restrict__ base_row,
    const __nv_bfloat16* __restrict__ bias_row,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int v_local, int v_offset)
{
    K31_PDL_ENTRY();
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < v_local; i += blockDim.x) {
        float v = __bfloat162float(base_row[i]) + __bfloat162float(bias_row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_v[0];
        int fi = s_i[0];
        int nwarps = blockDim.x >> 5;
        for (int w = 1; w < nwarps; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_val[0] = fv;
        out_idx[0] = fi + v_offset;
    }
}

// Fused FP32 (base_row[v] + bias_row[v]) exact descending top-K (K <= 64) over [0..v_local).
// Used for probabilistic DSpark drafting (temperature > 0 / top_p / min_p / top_k).
extern "C" __global__ __launch_bounds__(256) void k31_dspark_add_topk64_bf16(
    const __nv_bfloat16* __restrict__ base_row,
    const __nv_bfloat16* __restrict__ bias_row,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int v_local, int v_offset, int K)
{
    K31_PDL_ENTRY();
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
        for (int i = tid; i < v_local; i += 256) {
            const float v = __bfloat162float(base_row[i]) + __bfloat162float(bias_row[i]);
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
            out_val[k] = bv;
            out_idx[k] = (bi >= 0) ? (v_offset + bi) : 0;
            s_ceil_v = bv;
            s_ceil_i = bi;
        }
        __syncthreads();
    }
}

// Per-position confidence probability: sigmoid(w_h . h_final[b] + w_m . markov_w1[prev_ids[b]] + conf_b)
extern "C" __global__ void k31_dspark_confidence_bf16(
    const __nv_bfloat16* __restrict__ h_final,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int* __restrict__ prev_ids,
    const __nv_bfloat16* __restrict__ conf_w,
    float conf_b,
    float* __restrict__ out_probs,
    int block_len, int h, int markov_rank, int with_markov)
{
    K31_PDL_ENTRY();
    int b = blockIdx.x;
    if (b >= block_len) return;
    const __nv_bfloat16* hr = h_final + (size_t)b * (size_t)h;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        sum += __bfloat162float(hr[i]) * __bfloat162float(conf_w[i]);
    }
    if (with_markov && markov_rank > 0) {
        int pid = prev_ids[b];
        const __nv_bfloat16* mr = markov_w1 + (size_t)pid * (size_t)markov_rank;
        const __nv_bfloat16* mw = conf_w + h;
        for (int i = threadIdx.x; i < markov_rank; i += blockDim.x) {
            sum += __bfloat162float(mr[i]) * __bfloat162float(mw[i]);
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = conf_b;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += s_w[i];
        out_probs[b] = 1.0f / (1.0f + expf(-tot));
    }
}

// =============================================================================
// CUDA-Graph-safe ptr variants & Rank-0 Shortlist Markov kernels (Opt 4)
// =============================================================================

// Per-head Qwen3RMSNorm + NeoX half-split RoPE reading `pos_start` from device pointer `pos_start_ptr`
// so ONE static CUDA graph covers every `ctx_len` without recapture!
extern "C" __global__ void k31_dspark_qknorm_rope_ptr_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst,
    int rows, int heads, int head_dim, const int* __restrict__ pos_start_ptr, int ring_cap,
    float rope_theta, float eps)
{
    K31_PDL_ENTRY();
    int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int r = rh / heads;
    int h = rh - r * heads;
    int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    float v = __bfloat162float(sr[d]);
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    __shared__ float s_w[2];
    __shared__ float s_inv;
    __shared__ float s_normed[64];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    s_normed[d] = v * s_inv * __bfloat162float(norm_w[d]);
    __syncthreads();

    int half = head_dim >> 1;
    int j = (d < half) ? d : (d - half);
    float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float angle = (float)pos * inv_freq;
    float c, s;
    __sincosf(angle, &s, &c);
    float x1 = s_normed[j];
    float x2 = s_normed[j + half];
    float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    size_t dst_row = (ring_cap > 0) ? (size_t)(pos % ring_cap) : (size_t)r;
    dst[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16(rot);
}

// Causal/non-causal SWA GQA attention reading `ctx_len` from device pointer `ctx_len_ptr` (CUDA-graph safe!).
extern "C" __global__ __launch_bounds__(256) void k31_dspark_swa_attn_ptr_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int block_len, int q_heads, int kv_heads, int head_dim,
    const int* __restrict__ ctx_len_ptr, int ring_cap, int window, int is_causal)
{
    K31_PDL_ENTRY();
    int ctx_len = ctx_len_ptr[0];
    k31_dspark_swa_attn_impl(
        q, k_ring, v_ring, k_blk, v_blk, out,
        block_len, q_heads, kv_heads, head_dim,
        ctx_len, ring_cap, window, is_causal);
}

// Rank-0 Top-K Shortlist Markov step (K <= 256, R = 512):
//   out_vals[k] = base_vals[k] + dot(markov_w2_full[cand_ids[k], 0..R], markov_w1[prev_id, 0..R])
// Runs all 7 sequential Markov steps locally on rank 0 in ~40 us total with ZERO inter-step RDMA!
// grid: (K, 1, 1), block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void k31_dspark_shortlist_markov_bf16(
    const __nv_bfloat16* __restrict__ markov_w2_full, // [V, R] BF16
    const __nv_bfloat16* __restrict__ markov_w1,      // [V, R] BF16
    const int* __restrict__ cand_ids,                 // [K]
    const float* __restrict__ base_vals,              // [K]
    float* __restrict__ out_vals,                     // [K]
    int prev_id, int K, int R)
{
    K31_PDL_ENTRY();
    int k = blockIdx.x;
    if (k >= K) return;
    int cid = cand_ids[k];
    const __nv_bfloat16* w2r = markov_w2_full + (size_t)cid * (size_t)R;
    const __nv_bfloat16* w1r = markov_w1 + (size_t)prev_id * (size_t)R;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        sum += __bfloat162float(w2r[i]) * __bfloat162float(w1r[i]);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        out_vals[k] = base_vals[k] + dot;
    }
}

// Store V rows [rows, heads, head_dim] into 2048-slot ring buffer reading `pos_start` from device pointer
// (CUDA-graph-safe variant for static `dspark_ingest_taps` graph replay!).
extern "C" __global__ void k31_dspark_ring_store_v_ptr_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_ring,
    int rows, int heads, int head_dim, const int* __restrict__ pos_start_ptr, int ring_cap)
{
    K31_PDL_ENTRY();
    int stride = heads * head_dim;
    int total = rows * stride;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / stride;
    int rem = idx - r * stride;
    int slot = (pos_start_ptr[0] + r) % ring_cap;
    dst_ring[(size_t)slot * (size_t)stride + (size_t)rem] = src[idx];
}

__device__ __forceinline__ bool k31_dspark_cand_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Single-launch 1-CTA (256-thread) Rank-0 sequential Markov chain + OpenAI penalties +
// exact greedy or top_k/min_p/top_p sampling over the B (<= 16) shortlist slots (K <= 256, R = 512).
// Collapses 28+ host-GPU syncs in `dspark_propose` into ONE ~10 us kernel launch!
// Also outputs `out_prev[0..B]` directly on device so `k31_dspark_confidence_bf16` chains with ZERO sync,
// and exports exact `(out_q_ids, out_q_probs, out_q_len)` for 100% lossless Leviathan rejection sampling!
// grid: (1, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void k31_dspark_markov_chain_rank0_bf16(
    const __nv_bfloat16* __restrict__ markov_w2_full, // [V, R] BF16
    const __nv_bfloat16* __restrict__ markov_w1,      // [V, R] BF16
    const int* __restrict__ cand_ids,                 // [B, 256]
    const float* __restrict__ base_vals,              // [B, 256]
    const int* __restrict__ base_counts,              // [B, 256] prior token counts for penalties
    const int* __restrict__ k_lens,                   // [B] valid candidates per slot (<= 256)
    const float* __restrict__ u_rand,                 // [B] pre-drawn uniform [0, 1) samples
    int* __restrict__ out_tokens,                     // [B]
    int* __restrict__ out_prev,                       // [B] prev_id fed to each slot (for confidence head)
    int* __restrict__ out_q_ids,                      // [B, 64]
    float* __restrict__ out_q_probs,                  // [B, 64]
    int* __restrict__ out_q_len,                      // [B]
    int B, int R, int anchor_token,
    int is_sampled, float temperature, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen)
{
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w1[512];
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    __shared__ float s_prob[64];
    __shared__ int s_emitted[16];
    __shared__ float s_red_v[8];
    __shared__ int s_red_i[8];
    __shared__ int s_prev;

    if (tid == 0) s_prev = anchor_token;
    __syncthreads();

    const bool has_rep = (fabsf(rep_pen - 1.0f) >= 1e-6f && rep_pen > 0.0f);
    const bool has_freq = (fabsf(freq_pen) >= 1e-6f);
    const bool has_pres = (fabsf(pres_pen) >= 1e-6f);
    const bool any_pen = has_rep || has_freq || has_pres;

    for (int s = 0; s < B; ++s) {
        const int prev = s_prev;
        const int k_cur_raw = k_lens[s];
        const int k_cur = (k_cur_raw > 256) ? 256 : ((k_cur_raw < 0) ? 0 : k_cur_raw);
        const int* ids_s = cand_ids + (size_t)s * 256;
        const float* base_s = base_vals + (size_t)s * 256;
        const int* cnt_s = base_counts + (size_t)s * 256;

        // 1. Score all k_cur shortlist candidates: dot(w2[cid], w1[prev]) tiled over R in 512-chunks
        //    8 warps process 8 candidates in parallel with 100% coalesced 32-lane loads!
        for (int k = tid; k < 256; k += 256) {
            s_val[k] = (k < k_cur) ? base_s[k] : -1e30f;
            s_id[k] = (k < k_cur) ? ids_s[k] : 0x7fffffff;
        }
        __syncthreads();

        const __nv_bfloat16* w1_row = markov_w1 + (size_t)prev * (size_t)R;
        for (int r0 = 0; r0 < R; r0 += 512) {
            const int rlen = ((R - r0) < 512) ? (R - r0) : 512;
            for (int i = tid; i < rlen; i += 256) {
                s_w1[i] = __bfloat162float(w1_row[r0 + i]);
            }
            __syncthreads();

            for (int k = warp; k < k_cur; k += 8) {
                const int cid = s_id[k];
                const __nv_bfloat16* w2_row = markov_w2_full + (size_t)cid * (size_t)R + (size_t)r0;
                float sum = 0.0f;
                if ((rlen & 7) == 0 && (r0 & 7) == 0 && (R & 7) == 0) {
                    const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_row);
                    const int n8 = rlen >> 3;
                    for (int g = lane; g < n8; g += 32) {
                        const uint4 v4 = w2_4[g];
                        const int bi = g << 3;
                        const unsigned short u0 = (unsigned short)(v4.x & 0xFFFFu);
                        const unsigned short u1 = (unsigned short)(v4.x >> 16);
                        const unsigned short u2 = (unsigned short)(v4.y & 0xFFFFu);
                        const unsigned short u3 = (unsigned short)(v4.y >> 16);
                        const unsigned short u4 = (unsigned short)(v4.z & 0xFFFFu);
                        const unsigned short u5 = (unsigned short)(v4.z >> 16);
                        const unsigned short u6 = (unsigned short)(v4.w & 0xFFFFu);
                        const unsigned short u7 = (unsigned short)(v4.w >> 16);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u0)), s_w1[bi + 0], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u1)), s_w1[bi + 1], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u2)), s_w1[bi + 2], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u3)), s_w1[bi + 3], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u4)), s_w1[bi + 4], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u5)), s_w1[bi + 5], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u6)), s_w1[bi + 6], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16(u7)), s_w1[bi + 7], sum);
                    }
                } else {
                    for (int i = lane; i < rlen; i += 32) {
                        sum = fmaf(__bfloat162float(w2_row[i]), s_w1[i], sum);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    s_val[k] += sum;
                }
            }
            __syncthreads();
        }

        // 2. Apply OpenAI penalties (including tokens already drafted in steps 0..s-1) & sanitize non-finite
        if (tid < k_cur) {
            float v = s_val[tid];
            if (!isfinite(v) || v <= -1e29f) {
                s_val[tid] = -1e30f;
                s_id[tid] = 0x7fffffff;
            } else if (any_pen) {
                int cnt = cnt_s[tid];
                const int cid = s_id[tid];
                for (int ps = 0; ps < s; ++ps) {
                    if (s_emitted[ps] == cid) cnt += 1;
                }
                if (cnt > 0) {
                    if (has_rep) {
                        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    }
                    if (has_freq) {
                        v -= freq_pen * (float)cnt;
                    }
                    if (has_pres) {
                        v -= pres_pen;
                    }
                    s_val[tid] = v;
                }
            }
        }
        __syncthreads();

        // 3. Select token: fast parallel argmax (greedy) OR exact bitonic-sort + top_k/min_p/top_p sampling
        if (!is_sampled || temperature <= 0.0f) {
            float bv = (tid < k_cur) ? s_val[tid] : -1e30f;
            int bi = (tid < k_cur) ? s_id[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (k31_dspark_cand_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float fv = s_red_v[0];
                int fi = s_red_i[0];
                for (int w = 1; w < 8; ++w) {
                    if (k31_dspark_cand_better(s_red_v[w], s_red_i[w], fv, fi)) {
                        fv = s_red_v[w];
                        fi = s_red_i[w];
                    }
                }
                const int chosen = (fi == 0x7fffffff) ? prev : fi;
                out_prev[s] = prev;
                out_tokens[s] = chosen;
                out_q_len[s] = 1;
                out_q_ids[(size_t)s * 64] = chosen;
                out_q_probs[(size_t)s * 64] = 1.0f;
                s_emitted[s] = chosen;
                s_prev = chosen;
            }
            __syncthreads();
        } else {
            // Exact 256-element parallel bitonic sort descending by (val desc, id asc)
            for (int k_len = 2; k_len <= 256; k_len <<= 1) {
                for (int j_step = k_len >> 1; j_step > 0; j_step >>= 1) {
                    const int ixj = tid ^ j_step;
                    if (ixj > tid) {
                        const bool want_better_at_tid = ((tid & k_len) == 0);
                        const float va = s_val[tid];
                        const int ia = s_id[tid];
                        const float vb = s_val[ixj];
                        const int ib = s_id[ixj];
                        const bool b_better = k31_dspark_cand_better(vb, ib, va, ia);
                        if (want_better_at_tid ? b_better : !b_better) {
                            s_val[tid] = vb; s_id[tid] = ib;
                            s_val[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                int n_cand = (k_cur < 64) ? k_cur : 64;
                while (n_cand > 0 && (s_id[n_cand - 1] == 0x7fffffff || s_val[n_cand - 1] <= -1e29f)) {
                    --n_cand;
                }
                if (n_cand == 0) {
                    out_prev[s] = prev;
                    out_tokens[s] = prev;
                    out_q_len[s] = 1;
                    out_q_ids[(size_t)s * 64] = prev;
                    out_q_probs[(size_t)s * 64] = 1.0f;
                    s_emitted[s] = prev;
                    s_prev = prev;
                } else {
                    if (top_k > 0 && top_k < n_cand) n_cand = top_k;
                    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
                    const float max_l = s_val[0];
                    float sum_p = 0.0f;
                    for (int j = 0; j < n_cand; ++j) {
                        const float p = expf((s_val[j] - max_l) * inv_t);
                        s_prob[j] = p;
                        sum_p += p;
                    }
                    int keep = n_cand;
                    if (sum_p <= 0.0f || !isfinite(sum_p)) {
                        keep = 1;
                        s_prob[0] = 1.0f;
                    } else {
                        const float inv_sum = 1.0f / sum_p;
                        for (int j = 0; j < n_cand; ++j) s_prob[j] *= inv_sum;
                        if (min_p > 0.0f && min_p < 1.0f) {
                            const float thresh = s_prob[0] * min_p;
                            int mk = 0;
                            for (int j = 0; j < keep; ++j) {
                                if (s_prob[j] >= thresh) mk = j + 1;
                                else break;
                            }
                            keep = (mk > 0) ? mk : 1;
                        }
                        if (top_p > 0.0f && top_p < 1.0f) {
                            float cum = 0.0f;
                            int pk = 0;
                            for (int j = 0; j < keep; ++j) {
                                cum += s_prob[j];
                                pk = j + 1;
                                if (cum >= top_p) break;
                            }
                            keep = (pk > 0) ? pk : 1;
                        }
                        float norm = 0.0f;
                        for (int j = 0; j < keep; ++j) norm += s_prob[j];
                        if (norm <= 0.0f || !isfinite(norm)) {
                            keep = 1;
                            s_prob[0] = 1.0f;
                        } else {
                            const float inv_norm = 1.0f / norm;
                            for (int j = 0; j < keep; ++j) s_prob[j] *= inv_norm;
                        }
                    }
                    const float r = u_rand[s];
                    float acc = 0.0f;
                    int chosen = s_id[keep - 1];
                    for (int j = 0; j < keep; ++j) {
                        acc += s_prob[j];
                        if (acc >= r) {
                            chosen = s_id[j];
                            break;
                        }
                    }
                    out_prev[s] = prev;
                    out_tokens[s] = chosen;
                    out_q_len[s] = keep;
                    int* qid_dst = out_q_ids + (size_t)s * 64;
                    float* qp_dst = out_q_probs + (size_t)s * 64;
                    for (int j = 0; j < keep; ++j) {
                        qid_dst[j] = s_id[j];
                        qp_dst[j] = s_prob[j];
                    }
                    s_emitted[s] = chosen;
                    s_prev = chosen;
                }
            }
            __syncthreads();
        }
    }
}

// Simple BF16 2D transpose: dst[c, r] = src[r, c] for one-shot startup materialization of EXL3 markov_w2_full.
// grid: (((rows * cols) + 255) / 256, 1, 1), block: (256, 1, 1)
extern "C" __global__ void k31_bf16_transpose(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows, int cols)
{
    K31_PDL_ENTRY();
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * (size_t)cols;
    if (idx >= total) return;
    size_t r = idx / (size_t)cols;
    size_t c = idx - r * (size_t)cols;
    dst[c * (size_t)rows + r] = src[idx];
}

// One-shot row-wise BF16 -> OCP FP8 E4M3FN quantization (`scale[r] = amax / 448.0f`) for Rank-0
// DSpark Markov bias table (`markov_w2_full`: 167.8 MB BF16 -> 83.9 MB FP8 + 0.65 MB scale).
// 1 warp per row, 8 warps/CTA (`block = 256`, `grid = ((rows + 7) / 8, 1, 1)`).
extern "C" __global__ __launch_bounds__(256) void k31_quant_rows_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int rows, int cols)
{
    K31_PDL_ENTRY();
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const __nv_bfloat16* sr = src + (size_t)row * (size_t)cols;
    float amax = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        const float v = fabsf(__bfloat162float(sr[c]));
        if (v > amax) amax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) dst_scale[row] = sc;

    uint8_t* dr = dst_fp8 + (size_t)row * (size_t)cols;
    for (int c = lane; c < cols; c += 32) {
        const float qv = __bfloat162float(sr[c]) * inv;
        dr[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
    }
}

__device__ __forceinline__ float k31_fp8x4_dot_smem(uint32_t w4, const float* __restrict__ s_w1) {
    uint32_t h01, h23;
    const uint16_t lo16 = (uint16_t)(w4 & 0xFFFFu);
    const uint16_t hi16 = (uint16_t)(w4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi16));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    float acc = fmaf(f01.x, s_w1[0], 0.0f);
    acc = fmaf(f01.y, s_w1[1], acc);
    acc = fmaf(f23.x, s_w1[2], acc);
    acc = fmaf(f23.y, s_w1[3], acc);
    return acc;
}

// K4 (`LinearSpec` §E.1): Single-launch 1-CTA Rank-0 sequential Markov chain using row-wise scaled
// FP8 E4M3 `markov_w2_fp8` (`83.9 MB` vs `167.8 MB` BF16 — 2x lower DRAM BW & 2x better L2 hit rate!).
// For `R = 512`, each lane loads 16 FP8 bytes (`uint4`) in ONE memory transaction per candidate row!
// grid: (1, 1, 1), block: (256, 1, 1)
__device__ __forceinline__ void k31_dspark_markov_chain_fp8_body(
    const uint8_t* __restrict__ markov_w2_fp8,        // [V, R] OCP E4M3FN
    const float* __restrict__ markov_w2_scale,        // [V] F32 row scale (amax / 448)
    const __nv_bfloat16* __restrict__ markov_w1,      // [V, R] BF16
    const int* __restrict__ cand_ids,                 // [B, 256]
    const float* __restrict__ base_vals,              // [B, 256]
    const int* __restrict__ base_counts,              // [B, 256]
    const int* __restrict__ k_lens,                   // [B]
    const float* __restrict__ u_rand,                 // [B]
    int* __restrict__ out_tokens,                     // [B]
    int* __restrict__ out_prev,                       // [B]
    int* __restrict__ out_q_ids,                      // [B, 64]
    float* __restrict__ out_q_probs,                  // [B, 64]
    int* __restrict__ out_q_len,                      // [B]
    int B, int R, int anchor_token,
    int is_sampled, float temperature, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w1[512];
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    __shared__ float s_prob[64];
    __shared__ int s_emitted[16];
    __shared__ float s_red_v[8];
    __shared__ int s_red_i[8];
    __shared__ int s_prev;

    if (tid == 0) s_prev = anchor_token;
    __syncthreads();

    const bool has_rep = (fabsf(rep_pen - 1.0f) >= 1e-6f && rep_pen > 0.0f);
    const bool has_freq = (fabsf(freq_pen) >= 1e-6f);
    const bool has_pres = (fabsf(pres_pen) >= 1e-6f);
    const bool any_pen = has_rep || has_freq || has_pres;

    for (int s = 0; s < B; ++s) {
        const int prev = s_prev;
        const int k_cur_raw = k_lens[s];
        const int k_cur = (k_cur_raw > 256) ? 256 : ((k_cur_raw < 0) ? 0 : k_cur_raw);
        const int* ids_s = cand_ids + (size_t)s * 256;
        const float* base_s = base_vals + (size_t)s * 256;
        const int* cnt_s = base_counts + (size_t)s * 256;

        for (int k = tid; k < 256; k += 256) {
            s_val[k] = (k < k_cur) ? base_s[k] : -1e30f;
            s_id[k] = (k < k_cur) ? ids_s[k] : 0x7fffffff;
        }
        __syncthreads();

        const __nv_bfloat16* w1_row = markov_w1 + (size_t)prev * (size_t)R;
        for (int r0 = 0; r0 < R; r0 += 512) {
            const int rlen = ((R - r0) < 512) ? (R - r0) : 512;
            for (int i = tid; i < rlen; i += 256) {
                s_w1[i] = __bfloat162float(w1_row[r0 + i]);
            }
            __syncthreads();

            for (int k = warp; k < k_cur; k += 8) {
                const int cid = s_id[k];
                const uint8_t* w2_row = markov_w2_fp8 + (size_t)cid * (size_t)R + (size_t)r0;
                float sum = 0.0f;
                if ((rlen & 15) == 0 && (r0 & 15) == 0 && (R & 15) == 0) {
                    const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_row);
                    const int n16 = rlen >> 4;
                    for (int g = lane; g < n16; g += 32) {
                        const uint4 v4 = __ldg(&w2_4[g]);
                        const int bi = g << 4;
                        sum += k31_fp8x4_dot_smem(v4.x, s_w1 + bi +  0);
                        sum += k31_fp8x4_dot_smem(v4.y, s_w1 + bi +  4);
                        sum += k31_fp8x4_dot_smem(v4.z, s_w1 + bi +  8);
                        sum += k31_fp8x4_dot_smem(v4.w, s_w1 + bi + 12);
                    }
                } else {
                    for (int i = lane; i < rlen; i += 32) {
                        uint32_t h01;
                        const uint16_t lo16 = (uint16_t)w2_row[i];
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo16));
                        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                        sum = fmaf(f01.x, s_w1[i], sum);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    s_val[k] += sum * __ldg(&markov_w2_scale[cid]);
                }
            }
            __syncthreads();
        }

        if (tid < k_cur) {
            float v = s_val[tid];
            if (!isfinite(v) || v <= -1e29f) {
                s_val[tid] = -1e30f;
                s_id[tid] = 0x7fffffff;
            } else if (any_pen) {
                int cnt = cnt_s[tid];
                const int cid = s_id[tid];
                for (int ps = 0; ps < s; ++ps) {
                    if (s_emitted[ps] == cid) cnt += 1;
                }
                if (cnt > 0) {
                    if (has_rep) {
                        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    }
                    if (has_freq) {
                        v -= freq_pen * (float)cnt;
                    }
                    if (has_pres) {
                        v -= pres_pen;
                    }
                    s_val[tid] = v;
                }
            }
        }
        __syncthreads();

        if (!is_sampled || temperature <= 0.0f) {
            float bv = (tid < k_cur) ? s_val[tid] : -1e30f;
            int bi = (tid < k_cur) ? s_id[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (k31_dspark_cand_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float fv = s_red_v[0];
                int fi = s_red_i[0];
                for (int w = 1; w < 8; ++w) {
                    if (k31_dspark_cand_better(s_red_v[w], s_red_i[w], fv, fi)) {
                        fv = s_red_v[w];
                        fi = s_red_i[w];
                    }
                }
                const int chosen = (fi == 0x7fffffff) ? prev : fi;
                out_prev[s] = prev;
                out_tokens[s] = chosen;
                out_q_len[s] = 1;
                out_q_ids[(size_t)s * 64] = chosen;
                out_q_probs[(size_t)s * 64] = 1.0f;
                s_emitted[s] = chosen;
                s_prev = chosen;
            }
            __syncthreads();
        } else {
            for (int k_len = 2; k_len <= 256; k_len <<= 1) {
                for (int j_step = k_len >> 1; j_step > 0; j_step >>= 1) {
                    const int ixj = tid ^ j_step;
                    if (ixj > tid) {
                        const bool want_better_at_tid = ((tid & k_len) == 0);
                        const float va = s_val[tid];
                        const int ia = s_id[tid];
                        const float vb = s_val[ixj];
                        const int ib = s_id[ixj];
                        const bool b_better = k31_dspark_cand_better(vb, ib, va, ia);
                        if (want_better_at_tid ? b_better : !b_better) {
                            s_val[tid] = vb; s_id[tid] = ib;
                            s_val[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                int n_cand = (k_cur < 64) ? k_cur : 64;
                while (n_cand > 0 && (s_id[n_cand - 1] == 0x7fffffff || s_val[n_cand - 1] <= -1e29f)) {
                    --n_cand;
                }
                if (n_cand == 0) {
                    out_prev[s] = prev;
                    out_tokens[s] = prev;
                    out_q_len[s] = 1;
                    out_q_ids[(size_t)s * 64] = prev;
                    out_q_probs[(size_t)s * 64] = 1.0f;
                    s_emitted[s] = prev;
                    s_prev = prev;
                } else {
                    if (top_k > 0 && top_k < n_cand) n_cand = top_k;
                    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
                    const float max_l = s_val[0];
                    float sum_p = 0.0f;
                    for (int j = 0; j < n_cand; ++j) {
                        const float p = expf((s_val[j] - max_l) * inv_t);
                        s_prob[j] = p;
                        sum_p += p;
                    }
                    int keep = n_cand;
                    if (sum_p <= 0.0f || !isfinite(sum_p)) {
                        keep = 1;
                        s_prob[0] = 1.0f;
                    } else {
                        const float inv_sum = 1.0f / sum_p;
                        for (int j = 0; j < n_cand; ++j) s_prob[j] *= inv_sum;
                        if (min_p > 0.0f && min_p < 1.0f) {
                            const float thresh = s_prob[0] * min_p;
                            int mk = 0;
                            for (int j = 0; j < keep; ++j) {
                                if (s_prob[j] >= thresh) mk = j + 1;
                                else break;
                            }
                            keep = (mk > 0) ? mk : 1;
                        }
                        if (top_p > 0.0f && top_p < 1.0f) {
                            float cum = 0.0f;
                            int pk = 0;
                            for (int j = 0; j < keep; ++j) {
                                cum += s_prob[j];
                                pk = j + 1;
                                if (cum >= top_p) break;
                            }
                            keep = (pk > 0) ? pk : 1;
                        }
                        float norm = 0.0f;
                        for (int j = 0; j < keep; ++j) norm += s_prob[j];
                        if (norm > 0.0f) {
                            const float inv_norm = 1.0f / norm;
                            for (int j = 0; j < keep; ++j) s_prob[j] *= inv_norm;
                        }
                    }
                    const float r = u_rand[s];
                    float acc = 0.0f;
                    int chosen = s_id[keep - 1];
                    for (int j = 0; j < keep; ++j) {
                        acc += s_prob[j];
                        if (acc >= r) {
                            chosen = s_id[j];
                            break;
                        }
                    }
                    out_prev[s] = prev;
                    out_tokens[s] = chosen;
                    out_q_len[s] = keep;
                    int* qid_dst = out_q_ids + (size_t)s * 64;
                    float* qp_dst = out_q_probs + (size_t)s * 64;
                    for (int j = 0; j < keep; ++j) {
                        qid_dst[j] = s_id[j];
                        qp_dst[j] = s_prob[j];
                    }
                    s_emitted[s] = chosen;
                    s_prev = chosen;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void k31_dspark_markov_chain_rank0_fp8(
    const uint8_t* __restrict__ markov_w2_fp8,
    const float* __restrict__ markov_w2_scale,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int* __restrict__ cand_ids,
    const float* __restrict__ base_vals,
    const int* __restrict__ base_counts,
    const int* __restrict__ k_lens,
    const float* __restrict__ u_rand,
    int* __restrict__ out_tokens,
    int* __restrict__ out_prev,
    int* __restrict__ out_q_ids,
    float* __restrict__ out_q_probs,
    int* __restrict__ out_q_len,
    int B, int R, int anchor_token,
    int is_sampled, float temperature, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen)
{
    K31_PDL_ENTRY();
    k31_dspark_markov_chain_fp8_body(
        markov_w2_fp8, markov_w2_scale, markov_w1,
        cand_ids, base_vals, base_counts, k_lens, u_rand,
        out_tokens, out_prev, out_q_ids, out_q_probs, out_q_len,
        B, R, anchor_token,
        is_sampled, temperature, top_p, top_k, min_p,
        rep_pen, freq_pen, pres_pen);
}

// W7: 1-launch parallel multi-lane Markov chain across `n_prop` lanes (`grid = (n_prop, 1, 1)`).
// Runs all active lanes concurrently across `n_prop` SMs with ONE packed HtoD + ONE packed DtoH!
extern "C" __global__ __launch_bounds__(256, 1) void k31_dspark_markov_chain_packed_fp8(
    const uint8_t* __restrict__ markov_w2_fp8,
    const float* __restrict__ markov_w2_scale,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int* __restrict__ cand_ids,           // [n_prop * B, 256]
    const float* __restrict__ base_vals,        // [n_prop * B, 256]
    const int* __restrict__ base_counts,        // [n_prop * B, 256]
    const int* __restrict__ k_lens,             // [n_prop * B]
    const float* __restrict__ u_rand,           // [n_prop * B]
    const int* __restrict__ lane_anchor,        // [n_prop]
    const int* __restrict__ lane_is_sampled,    // [n_prop]
    const float* __restrict__ lane_temp,        // [n_prop]
    const float* __restrict__ lane_top_p,       // [n_prop]
    const int* __restrict__ lane_top_k,         // [n_prop]
    const float* __restrict__ lane_min_p,       // [n_prop]
    const float* __restrict__ lane_rep,         // [n_prop]
    const float* __restrict__ lane_freq,        // [n_prop]
    const float* __restrict__ lane_pres,        // [n_prop]
    int* __restrict__ out_tokens,               // [n_prop * B]
    int* __restrict__ out_prev,                 // [n_prop * B]
    int* __restrict__ out_q_ids,                // [n_prop * B, 64]
    float* __restrict__ out_q_probs,            // [n_prop * B, 64]
    int* __restrict__ out_q_len,                // [n_prop * B]
    int n_prop, int B, int R)
{
    K31_PDL_ENTRY();
    const int q = (int)blockIdx.x;
    if (q >= n_prop) return;
    const size_t row0 = (size_t)q * (size_t)B;
    k31_dspark_markov_chain_fp8_body(
        markov_w2_fp8, markov_w2_scale, markov_w1,
        cand_ids + row0 * 256,
        base_vals + row0 * 256,
        base_counts + row0 * 256,
        k_lens + row0,
        u_rand + row0,
        out_tokens + row0,
        out_prev + row0,
        out_q_ids + row0 * 64,
        out_q_probs + row0 * 64,
        out_q_len + row0,
        B, R, lane_anchor[q],
        lane_is_sampled[q], lane_temp[q], lane_top_p[q], lane_top_k[q], lane_min_p[q],
        lane_rep[q], lane_freq[q], lane_pres[q]);
}


// =============================================================================
// K12: FreeLong (2612.03576) x Native L91 DSA Lightning Indexer for DSpark SWA-2048
// =============================================================================

// Fused K ingest: per-head Qwen3RMSNorm -> FP8 E4M3 pre-RoPE archive + NeoX RoPE into 2048-slot ring.
// 100% CUDA-graph-safe (reads pos_start from device ptr, fixed archive ptrs).
// grid: (rows * heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_k_ingest_archive_ptr_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst_ring,
    uint8_t* __restrict__ arch_fp8,
    __half* __restrict__ arch_sc,
    int rows, int heads, int head_dim,
    const int* __restrict__ pos_start_ptr,
    int ring_cap, int arch_cap,
    float rope_theta, float eps)
{
    K31_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    const float v = __bfloat162float(sr[d]);
    float sq = v * v;
    const int lane = d & 31;
    const int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    __shared__ float s_am[2];
    __shared__ float s_inv;
    __shared__ float s_normed[64];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        const float tot = s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    const float kn = v * s_inv * __bfloat162float(norm_w[d]);
    s_normed[d] = kn;

    // Pre-RoPE per-head amax -> OCP FP8 E4M3FN archive
    float am = fabsf(kn);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, am, off);
        if (o > am) am = o;
    }
    if (lane == 0) s_am[warp] = am;
    __syncthreads();

    if (pos >= 0 && pos < arch_cap) {
        const float amax = (head_dim > 32) ? fmaxf(s_am[0], s_am[1]) : s_am[0];
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        const size_t arch_head = (size_t)pos * (size_t)heads + (size_t)h;
        if (d == 0) arch_sc[arch_head] = __float2half_rn(sc);
        arch_fp8[arch_head * (size_t)head_dim + (size_t)d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(kn * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }

    const int half_d = head_dim >> 1;
    const int j = (d < half_d) ? d : (d - half_d);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float c, s;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x1 = s_normed[j];
    const float x2 = s_normed[j + half_d];
    const float rot = (d < half_d) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    const size_t dst_row = (size_t)(pos % ring_cap);
    dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16(rot);
}

// Fused V ingest: store into 2048-slot ring + OCP FP8 E4M3FN archive (100% CUDA-graph-safe).
// grid: (rows * heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_v_ingest_archive_ptr_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_ring,
    uint8_t* __restrict__ arch_fp8,
    __half* __restrict__ arch_sc,
    int rows, int heads, int head_dim,
    const int* __restrict__ pos_start_ptr,
    int ring_cap, int arch_cap)
{
    K31_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16 vb = src[(size_t)rh * (size_t)head_dim + (size_t)d];
    const size_t dst_row = (size_t)(pos % ring_cap);
    dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] = vb;

    const float v = __bfloat162float(vb);
    float am = fabsf(v);
    const int lane = d & 31;
    const int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, am, off);
        if (o > am) am = o;
    }
    __shared__ float s_am[2];
    if (lane == 0) s_am[warp] = am;
    __syncthreads();

    if (pos >= 0 && pos < arch_cap) {
        const float amax = (head_dim > 32) ? fmaxf(s_am[0], s_am[1]) : s_am[0];
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        const size_t arch_head = (size_t)pos * (size_t)heads + (size_t)h;
        if (d == 0) arch_sc[arch_head] = __float2half_rn(sc);
        arch_fp8[arch_head * (size_t)head_dim + (size_t)d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }
}

// K12 FreeLong working-set selector (1 CTA, 256 threads): reads Kimi L91 DSA Lightning Indexer scores
// for the anchor row [0..score_len) and assembles an exact contiguous 2040-slot working set:
//   [32 sink] + [25 x 32-tok chronological top distant blocks] + [2x 3 x 32-tok hot blocks] + [n_recent (1016)]
// Writes `out_pos[0..eff_len]` and sets `out_ctx_len_dev[0] = eff_len` directly on GPU (0 sync, bit-exact across TP=8!).
// grid: (1, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void k31_dspark_freelong_select(
    const float* __restrict__ idx_scores_row,
    int* __restrict__ out_pos,
    int* __restrict__ out_ctx_len_dev,
    int ctx_len, int score_len, int n_recent)
{
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int K_DIST = 25;
    __shared__ float s_top_val[K_DIST];
    __shared__ int s_top_blk[K_DIST];
    __shared__ int s_hot_blk[3];
    __shared__ float s_cand_val[8];
    __shared__ int s_cand_blk[8];
    __shared__ float s_min_val;
    __shared__ int s_min_idx;
    __shared__ int s_any_hit;

    if (tid < K_DIST) {
        s_top_val[tid] = -1e30f;
        s_top_blk[tid] = -1;
    }
    if (tid == 0) {
        s_min_val = -1e30f;
        s_min_idx = 0;
    }
    __syncthreads();

    const int mid_end = ctx_len - n_recent;
    const int score_end = (mid_end < score_len) ? mid_end : score_len;
    const int n_blocks = (score_end > 32) ? ((score_end - 32) / 32) : 0;

    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        if (tid == 0) s_any_hit = 0;
        __syncthreads();

        const int bi = b0 + warp;
        if (bi < n_blocks) {
            float v = __ldg(&idx_scores_row[32 + bi * 32 + lane]);
            if (!isfinite(v)) v = -1e30f;
            float bmax = v;
            float bsum = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, bmax, off);
                const float os = __shfl_xor_sync(0xffffffffu, bsum, off);
                if (om > bmax) bmax = om;
                bsum += os;
            }
            const float bscore = bmax + 0.25f * (bsum * (1.0f / 32.0f));
            if (lane == 0) {
                s_cand_val[warp] = bscore;
                s_cand_blk[warp] = bi;
                const float mv = s_min_val;
                const int mb = s_top_blk[s_min_idx];
                if (bscore > mv || (bscore == mv && (mb < 0 || bi < mb))) {
                    atomicExch(&s_any_hit, 1);
                }
            }
        } else if (lane == 0) {
            s_cand_val[warp] = -1e30f;
            s_cand_blk[warp] = -1;
        }
        __syncthreads();

        if (s_any_hit != 0 && tid == 0) {
            int mi = s_min_idx;
            float mv = s_min_val;
            for (int w = 0; w < 8; ++w) {
                const int cb = s_cand_blk[w];
                if (cb < 0) continue;
                const float cv = s_cand_val[w];
                const int mb = s_top_blk[mi];
                if (cv > mv || (cv == mv && (mb < 0 || cb < mb))) {
                    s_top_val[mi] = cv;
                    s_top_blk[mi] = cb;
                    int w_idx = 0;
                    float w_val = s_top_val[0];
                    int w_blk = s_top_blk[0];
                    for (int j = 1; j < K_DIST; ++j) {
                        const float jv = s_top_val[j];
                        const int jb = s_top_blk[j];
                        bool j_worse = false;
                        if (jb < 0 && w_blk >= 0) {
                            j_worse = true;
                        } else if (jb >= 0 && w_blk >= 0) {
                            j_worse = (jv < w_val) || (jv == w_val && jb > w_blk);
                        }
                        if (j_worse) {
                            w_idx = j;
                            w_val = jv;
                            w_blk = jb;
                        }
                    }
                    mi = w_idx;
                    mv = w_val;
                }
            }
            s_min_idx = mi;
            s_min_val = mv;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int used0 = -1, used1 = -1;
        for (int h = 0; h < 3; ++h) {
            int bi_slot = -1;
            float bv = -1e30f;
            int b_id = 0x7fffffff;
            for (int j = 0; j < K_DIST; ++j) {
                if (j == used0 || j == used1) continue;
                const int jb = s_top_blk[j];
                if (jb < 0) continue;
                const float jv = s_top_val[j];
                if (bi_slot < 0 || jv > bv || (jv == bv && jb < b_id)) {
                    bi_slot = j;
                    bv = jv;
                    b_id = jb;
                }
            }
            s_hot_blk[h] = (bi_slot >= 0) ? b_id : 0;
            if (h == 0) used0 = bi_slot;
            else if (h == 1) used1 = bi_slot;
        }
        if (s_hot_blk[0] > s_hot_blk[1]) { int t = s_hot_blk[0]; s_hot_blk[0] = s_hot_blk[1]; s_hot_blk[1] = t; }
        if (s_hot_blk[1] > s_hot_blk[2]) { int t = s_hot_blk[1]; s_hot_blk[1] = s_hot_blk[2]; s_hot_blk[2] = t; }
        if (s_hot_blk[0] > s_hot_blk[1]) { int t = s_hot_blk[0]; s_hot_blk[0] = s_hot_blk[1]; s_hot_blk[1] = t; }

        for (int i = 1; i < K_DIST; ++i) {
            const int key = s_top_blk[i];
            int j = i - 1;
            while (j >= 0 && s_top_blk[j] > key) {
                s_top_blk[j + 1] = s_top_blk[j];
                --j;
            }
            s_top_blk[j + 1] = key;
        }
        out_ctx_len_dev[0] = 32 + K_DIST * 32 + 6 * 32 + n_recent;
    }
    __syncthreads();

    constexpr int DIST_END = 32 + K_DIST * 32; // 832
    constexpr int HOT1_END = DIST_END + 96;    // 928
    constexpr int HOT2_END = HOT1_END + 96;    // 1024
    const int eff_len = HOT2_END + n_recent;
    for (int i = tid; i < eff_len; i += 256) {
        int pos;
        if (i < 32) {
            pos = i;
        } else if (i < DIST_END) {
            const int r = i - 32;
            const int bk = s_top_blk[r >> 5];
            pos = 32 + ((bk >= 0) ? bk : 0) * 32 + (r & 31);
        } else if (i < HOT1_END) {
            const int r = i - DIST_END;
            pos = 32 + s_hot_blk[r >> 5] * 32 + (r & 31);
        } else if (i < HOT2_END) {
            const int r = i - HOT1_END;
            pos = 32 + s_hot_blk[r >> 5] * 32 + (r & 31);
        } else {
            pos = (ctx_len - n_recent) + (i - HOT2_END);
        }
        out_pos[i] = pos;
    }
}

// K12 FreeLong ring packer: gathers FP8 pre-RoPE (K_normed, V) at `freelong_pos[0..eff_len)`,
// applies NeoX half-split RoPE at contiguous renumbered positions `0..eff_len-1`, and writes
// directly into `k_ring` / `v_ring` (~3 us/layer -> ~15 us total for 5 layers!).
// grid: (eff_len * kv_heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_freelong_pack_ring(
    const uint8_t* __restrict__ k_arch_fp8,
    const __half* __restrict__ k_arch_sc,
    const uint8_t* __restrict__ v_arch_fp8,
    const __half* __restrict__ v_arch_sc,
    const int* __restrict__ freelong_pos,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int eff_len, int kv_heads, int head_dim, float rope_theta)
{
    K31_PDL_ENTRY();
    const int sh = blockIdx.x;
    if (sh >= eff_len * kv_heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int slot = sh / kv_heads;
    const int h = sh - slot * kv_heads;
    const int src_pos = freelong_pos[slot];
    const size_t arch_head = (size_t)src_pos * (size_t)kv_heads + (size_t)h;
    const size_t arch_off = arch_head * (size_t)head_dim + (size_t)d;

    uint32_t kh01;
    const uint16_t kq16 = (uint16_t)k_arch_fp8[arch_off];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh01) : "h"(kq16));
    const float kf = __half22float2(*reinterpret_cast<const __half2*>(&kh01)).x * __half2float(k_arch_sc[arch_head]);
    __shared__ float s_k[64];
    s_k[d] = kf;
    __syncthreads();

    const int half_d = head_dim >> 1;
    const int j = (d < half_d) ? d : (d - half_d);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float c, s;
    __sincosf((float)slot * inv_freq, &s, &c);
    const float x1 = s_k[j];
    const float x2 = s_k[j + half_d];
    const float rot = (d < half_d) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    const size_t ring_off = ((size_t)slot * (size_t)kv_heads + (size_t)h) * (size_t)head_dim + (size_t)d;
    k_ring[ring_off] = __float2bfloat16(rot);

    uint32_t vh01;
    const uint16_t vq16 = (uint16_t)v_arch_fp8[arch_off];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh01) : "h"(vq16));
    const float vf = __half22float2(*reinterpret_cast<const __half2*>(&vh01)).x * __half2float(v_arch_sc[arch_head]);
    v_ring[ring_off] = __float2bfloat16(vf);
}

// =============================================================================
// W2: Direct-Slice Tap Capture + Packed Multi-Lane BatchDSpark Kernels
// =============================================================================

// W2a: Directly add partial_block[row, src_col0..+seg_len] + delta[row, src_col0..+seg_len]
//      into fc_in_slice[row, dst_col0..+seg_len] (8x less tap DRAM, eliminates slice_cols!).
// grid: ((m * seg_len + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dspark_tap_add_slice_bf16(
    const __nv_bfloat16* __restrict__ partial_block,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ fc_in_slice,
    int m, int h, int fc_in_local,
    int src_col0, int dst_col0, int seg_len)
{
    K31_PDL_ENTRY();
    const int total = m * seg_len;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = idx / seg_len;
    const int c = idx - row * seg_len;
    const size_t s_idx = (size_t)row * (size_t)h + (size_t)(src_col0 + c);
    const float v = __bfloat162float(partial_block[s_idx]) + __bfloat162float(delta[s_idx]);
    fc_in_slice[(size_t)row * (size_t)fc_in_local + (size_t)(dst_col0 + c)] = __float2bfloat16(v);
}

// W6+/Step6: CUDA-Graph-safe packed multi-lane DSpark tap capture (1 launch for all N active lanes!).
// grid: ((m * seg_len + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dspark_tap_add_slice_packed_bf16(
    const __nv_bfloat16* __restrict__ partial_block,
    const __nv_bfloat16* __restrict__ delta,
    const uint64_t* __restrict__ lane_fc_ptrs,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    int m, int h, int fc_in_local,
    int src_col0, int dst_col0, int seg_len)
{
    K31_PDL_ENTRY();
    const int total = m * seg_len;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = idx / seg_len;
    const int c = idx - row * seg_len;
    const int l = row_lane[row];
    const uint64_t dst_u64 = lane_fc_ptrs[l];
    if (dst_u64 == 0ULL) return;
    const int off = row_off[row];
    const size_t s_idx = (size_t)row * (size_t)h + (size_t)(src_col0 + c);
    const float v = __bfloat162float(partial_block[s_idx]) + __bfloat162float(delta[s_idx]);
    __nv_bfloat16* fc_in_slice = reinterpret_cast<__nv_bfloat16*>(dst_u64);
    fc_in_slice[(size_t)off * (size_t)fc_in_local + (size_t)(dst_col0 + c)] = __float2bfloat16(v);
}

// W2b-1: Gather `total_rows` kept rows across N active lanes into contiguous `batch_fc_in[total_rows, fc_in_local]`.
// grid: ((total_rows * fc_in_local + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dspark_pack_fc_rows_bf16(
    const uint64_t* __restrict__ lane_fc_ptrs,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    __nv_bfloat16* __restrict__ dst_batch_fc,
    int total_rows, int fc_in_local)
{
    K31_PDL_ENTRY();
    const int total = total_rows * fc_in_local;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / fc_in_local;
    const int c = idx - r * fc_in_local;
    const int lane = row_lane[r];
    const int ro = row_off[r];
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(lane_fc_ptrs[lane]);
    dst_batch_fc[idx] = src[(size_t)ro * (size_t)fc_in_local + (size_t)c];
}

// W2b-2: Packed multi-lane K ingest (k_norm + pre-RoPE FP8 archive + NeoX RoPE -> per-lane k_ring).
// grid: (total_rows * kv_heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_k_ingest_packed_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    const uint64_t* __restrict__ k_ring_ptrs,
    const uint64_t* __restrict__ k_arch_ptrs,
    const uint64_t* __restrict__ k_arch_sc_ptrs,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    const int* __restrict__ lane_pos_start,
    const int* __restrict__ lane_arch_cap,
    int total_rows, int heads, int head_dim, int ring_cap,
    float rope_theta, float eps)
{
    K31_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= total_rows * heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int li = row_lane[r];
    const int pos = lane_pos_start[li] + row_off[r];
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    const float v = __bfloat162float(sr[d]);
    float sq = v * v;
    const int lane = d & 31;
    const int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    __shared__ float s_am[2];
    __shared__ float s_inv;
    __shared__ float s_normed[64];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        const float tot = s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    const float kn = v * s_inv * __bfloat162float(norm_w[d]);
    s_normed[d] = kn;

    float am = fabsf(kn);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, am, off);
        if (o > am) am = o;
    }
    if (lane == 0) s_am[warp] = am;
    __syncthreads();

    const int arch_cap = lane_arch_cap[li];
    const uint64_t arch_p = k_arch_ptrs[li];
    if (arch_p != 0ull && pos >= 0 && pos < arch_cap) {
        uint8_t* arch_fp8 = reinterpret_cast<uint8_t*>(arch_p);
        __half* arch_sc = reinterpret_cast<__half*>(k_arch_sc_ptrs[li]);
        const float amax = (head_dim > 32) ? fmaxf(s_am[0], s_am[1]) : s_am[0];
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        const size_t arch_head = (size_t)pos * (size_t)heads + (size_t)h;
        if (d == 0) arch_sc[arch_head] = __float2half_rn(sc);
        arch_fp8[arch_head * (size_t)head_dim + (size_t)d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(kn * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }

    const int half_d = head_dim >> 1;
    const int j = (d < half_d) ? d : (d - half_d);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float c, s;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x1 = s_normed[j];
    const float x2 = s_normed[j + half_d];
    const float rot = (d < half_d) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    __nv_bfloat16* dst_ring = reinterpret_cast<__nv_bfloat16*>(k_ring_ptrs[li]);
    const size_t dst_row = (size_t)(pos % ring_cap);
    dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16(rot);
}

// W2b-3: Packed multi-lane V ingest (ring store + optional FP8 archive).
// grid: (total_rows * kv_heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_v_ingest_packed_bf16(
    const __nv_bfloat16* __restrict__ src,
    const uint64_t* __restrict__ v_ring_ptrs,
    const uint64_t* __restrict__ v_arch_ptrs,
    const uint64_t* __restrict__ v_arch_sc_ptrs,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    const int* __restrict__ lane_pos_start,
    const int* __restrict__ lane_arch_cap,
    int total_rows, int heads, int head_dim, int ring_cap)
{
    K31_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= total_rows * heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int li = row_lane[r];
    const int pos = lane_pos_start[li] + row_off[r];
    const __nv_bfloat16 vb = src[(size_t)rh * (size_t)head_dim + (size_t)d];
    __nv_bfloat16* dst_ring = reinterpret_cast<__nv_bfloat16*>(v_ring_ptrs[li]);
    const size_t dst_row = (size_t)(pos % ring_cap);
    dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] = vb;

    const float v = __bfloat162float(vb);
    float am = fabsf(v);
    const int lane = d & 31;
    const int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, am, off);
        if (o > am) am = o;
    }
    __shared__ float s_am[2];
    if (lane == 0) s_am[warp] = am;
    __syncthreads();

    const int arch_cap = lane_arch_cap[li];
    const uint64_t arch_p = v_arch_ptrs[li];
    if (arch_p != 0ull && pos >= 0 && pos < arch_cap) {
        uint8_t* arch_fp8 = reinterpret_cast<uint8_t*>(arch_p);
        __half* arch_sc = reinterpret_cast<__half*>(v_arch_sc_ptrs[li]);
        const float amax = (head_dim > 32) ? fmaxf(s_am[0], s_am[1]) : s_am[0];
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        const size_t arch_head = (size_t)pos * (size_t)heads + (size_t)h;
        if (d == 0) arch_sc[arch_head] = __float2half_rn(sc);
        arch_fp8[arch_head * (size_t)head_dim + (size_t)d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }
}

// W2b-4: Packed multi-lane in-place QK RMSNorm + NeoX RoPE for BatchDSpark backbone.
// grid: (total_b * heads, 1, 1), block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k31_dspark_qknorm_rope_packed_bf16(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ norm_w,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    const int* __restrict__ lane_ctx_len,
    int total_rows, int heads, int head_dim,
    float rope_theta, float eps)
{
    K31_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= total_rows * heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int r = rh / heads;
    const int li = row_lane[r];
    const int pos = lane_ctx_len[li] + row_off[r];
    __nv_bfloat16* sr = qk + (size_t)rh * (size_t)head_dim;

    const float v = __bfloat162float(sr[d]);
    float sq = v * v;
    const int lane = d & 31;
    const int warp = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    __shared__ float s_inv;
    __shared__ float s_normed[64];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        const float tot = s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    s_normed[d] = v * s_inv * __bfloat162float(norm_w[d]);
    __syncthreads();

    const int half_d = head_dim >> 1;
    const int j = (d < half_d) ? d : (d - half_d);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float c, s;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x1 = s_normed[j];
    const float x2 = s_normed[j + half_d];
    const float rot = (d < half_d) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    sr[d] = __float2bfloat16(rot);
}

// W2b-5: Packed multi-lane vectorized 8-warp Split-KV SWA GQA attention (`head_dim == 64`).
// Zero barriers in the 2048-token loop; each row attends strictly to its own lane's ring + block slice!
// grid: (total_b * q_heads, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void k31_dspark_swa_attn_packed_bf16(
    const __nv_bfloat16* __restrict__ q,
    const uint64_t* __restrict__ k_ring_ptrs,
    const uint64_t* __restrict__ v_ring_ptrs,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_off,
    const int* __restrict__ lane_row_start,
    const int* __restrict__ lane_row_len,
    const int* __restrict__ lane_ctx_len,
    int total_rows, int q_heads, int kv_heads, int head_dim,
    int ring_cap, int window, int is_causal)
{
    K31_PDL_ENTRY();
    const int bqh = blockIdx.x;
    if (bqh >= total_rows * q_heads || head_dim != 64) return;

    const int r = bqh / q_heads;
    const int qh = bqh - r * q_heads;
    const int li = row_lane[r];
    const int b = row_off[r];
    const int row_start = lane_row_start[li];
    const int block_len = lane_row_len[li];
    const int ctx_len = lane_ctx_len[li];
    const __nv_bfloat16* k_ring = reinterpret_cast<const __nv_bfloat16*>(k_ring_ptrs[li]);
    const __nv_bfloat16* v_ring = reinterpret_cast<const __nv_bfloat16*>(v_ring_ptrs[li]);

    const int q_per_kv = q_heads / kv_heads;
    const int kvh = qh / q_per_kv;
    const int q_pos = ctx_len + b;
    const int c_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const int j_end = is_causal ? (b + 1) : block_len;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    float2 qf = k31_ldg_bf162_f2(q + (size_t)bqh * 64 + (size_t)(lane * 2));
    qf.x *= 0.125f;
    qf.y *= 0.125f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const size_t kv_stride = (size_t)kv_heads * 64;
    const size_t kvh_off = (size_t)kvh * 64 + (size_t)(lane * 2);
    const __nv_bfloat16* kr = k_ring + kvh_off;
    const __nv_bfloat16* vr = v_ring + kvh_off;
    const int mask_cap = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;

    for (int c = c_start + warp; c < ctx_len; c += nwarps) {
        const size_t slot = (mask_cap >= 0) ? (size_t)(c & mask_cap) : (size_t)(c % ring_cap);
        const size_t off = slot * kv_stride;
        const float2 kf = k31_ldg_bf162_f2(kr + off);
        float prod = fmaf(qf.x, kf.x, qf.y * kf.y);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, sh);
        const float m_new = fmaxf(m_max, prod);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(prod - m_new);
        const float2 vf = k31_ldg_bf162_f2(vr + off);
        acc0 = fmaf(acc0, alpha, p * vf.x);
        acc1 = fmaf(acc1, alpha, p * vf.y);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    }

    const __nv_bfloat16* kb = k_blk + (size_t)row_start * kv_stride + kvh_off;
    const __nv_bfloat16* vb = v_blk + (size_t)row_start * kv_stride + kvh_off;
    for (int j = warp; j < j_end; j += nwarps) {
        const size_t off = (size_t)j * kv_stride;
        const float2 kf = k31_ldg_bf162_f2(kb + off);
        float prod = fmaf(qf.x, kf.x, qf.y * kf.y);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, sh);
        const float m_new = fmaxf(m_max, prod);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(prod - m_new);
        const float2 vf = k31_ldg_bf162_f2(vb + off);
        acc0 = fmaf(acc0, alpha, p * vf.x);
        acc1 = fmaf(acc1, alpha, p * vf.y);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc0[8][32];
    __shared__ float s_acc1[8][32];
    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_acc0[warp][lane] = acc0;
    s_acc1[warp][lane] = acc1;
    __syncthreads();

    if (warp == 0) {
        float g_m = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (w < nwarps) g_m = fmaxf(g_m, s_m[w]);
        }
        float g_l = 0.0f, g_acc0 = 0.0f, g_acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < nwarps) {
                const float wl = s_l[w];
                if (wl > 0.0f) {
                    const float corr = __expf(s_m[w] - g_m);
                    g_l = fmaf(wl, corr, g_l);
                    g_acc0 = fmaf(s_acc0[w][lane], corr, g_acc0);
                    g_acc1 = fmaf(s_acc1[w][lane], corr, g_acc1);
                }
            }
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out + (size_t)bqh * 64);
        out2[lane] = __float22bfloat162_rn(make_float2(g_acc0 * inv_l, g_acc1 * inv_l));
    }
}
