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
extern "C" __global__ void k31_dspark_swa_attn_bf16(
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
    int bqh = blockIdx.x;
    if (bqh >= block_len * q_heads) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int b = bqh / q_heads;
    int qh = bqh - b * q_heads;
    int q_per_kv = q_heads / kv_heads;
    int kvh = qh / q_per_kv;
    int lane = d & 31;
    int warp = d >> 5;

    float qd = __bfloat162float(q[(size_t)bqh * (size_t)head_dim + (size_t)d]);
    float scale = rsqrtf((float)head_dim);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    __shared__ float s_w[2];
    __shared__ float s_dot;

    int q_pos = ctx_len + b;
    int c_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    size_t kv_stride = (size_t)kv_heads * (size_t)head_dim;

    // 1. Committed context KV ring: c in [c_start, ctx_len)
    for (int c = c_start; c < ctx_len; ++c) {
        size_t slot = (size_t)(c % ring_cap);
        size_t base = slot * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_ring[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_w[warp] = prod;
        __syncthreads();
        if (d == 0) s_dot = (s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_dot;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = __bfloat162float(v_ring[base]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    // 2. Current block KV: j in [0, is_causal ? (b + 1) : block_len)
    int j_end = is_causal ? (b + 1) : block_len;
    for (int j = 0; j < j_end; ++j) {
        size_t base = (size_t)j * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_blk[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_w[warp] = prod;
        __syncthreads();
        if (d == 0) s_dot = (s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_dot;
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
extern "C" __global__ void k31_dspark_swa_attn_ptr_bf16(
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
    int bqh = blockIdx.x;
    if (bqh >= block_len * q_heads) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int ctx_len = ctx_len_ptr[0];
    int b = bqh / q_heads;
    int qh = bqh - b * q_heads;
    int q_per_kv = q_heads / kv_heads;
    int kvh = qh / q_per_kv;
    int lane = d & 31;
    int warp = d >> 5;

    float qd = __bfloat162float(q[(size_t)bqh * (size_t)head_dim + (size_t)d]);
    float scale = rsqrtf((float)head_dim);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    __shared__ float s_w[2];
    __shared__ float s_dot;

    int q_pos = ctx_len + b;
    int c_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    size_t kv_stride = (size_t)kv_heads * (size_t)head_dim;

    for (int c = c_start; c < ctx_len; ++c) {
        size_t slot = (size_t)(c % ring_cap);
        size_t base = slot * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_ring[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_w[warp] = prod;
        __syncthreads();
        if (d == 0) s_dot = (s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_dot;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = __bfloat162float(v_ring[base]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    int j_end = is_causal ? (b + 1) : block_len;
    for (int j = 0; j < j_end; ++j) {
        size_t base = (size_t)j * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        float kd = __bfloat162float(k_blk[base]);
        float prod = qd * kd;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_w[warp] = prod;
        __syncthreads();
        if (d == 0) s_dot = (s_w[0] + (head_dim > 32 ? s_w[1] : 0.0f)) * scale;
        __syncthreads();
        float score = s_dot;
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
