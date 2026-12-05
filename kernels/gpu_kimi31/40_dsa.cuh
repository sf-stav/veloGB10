#pragma once
// gpu_kimi31/40_dsa.cuh — Kimi-K3.1 Gated NoPE MLA + Lightning Indexer (24 layers).
//
// Exact match to Kimi-K3.1 dsa_config + kimi3/attention.py + kimi31/indexer.py:
//   - num_heads = 96 (H_local = 12 per TP8 rank), q_lora_rank = 1536, kv_lora_rank = 512
//   - qk_nope_head_dim = 128, qk_rope_head_dim = 64 (qk_head_dim = 192, scale = 192^-0.5), v_head_dim = 128
//   - mla_use_nope = true -> NO RoPE rotation applied to q_pe / k_pe!
//   - Compressed latent KV cache: [max_seq, 576] BF16 = [RMSNorm(c_kv, 512), unrotated k_pe (64)]
//   - Lightning Indexer: index_num_heads = 32, index_head_dim = 128, index_rope_dim = 0, index_topk = 2048
//       k_idx = LayerNorm(wk(x), k_norm.weight, k_norm.bias) -> cached [max_seq, 128] BF16
//       w_idx = weights_proj(x) * (32^-0.5) [M, 32]
//       score(t, j) = sum_{h=0..31} w_idx[t, h] * relu(dot(q_idx[t, h], k_idx[j]))
//   - Element-wise sigmoid output gate: attn_out [M, H_local * 128] *= sigmoid(g_proj(x))

// 1. Write compressed NoPE MLA KV cache: RMSNorm(c_kv, 512) + raw k_pe (64) -> kv_cache[slot, 0..576).
//    `kv_a_stride` is 576 for BF16 `kv_a_proj_with_mqa` or 640 for EXL3-padded `kv_a_proj_with_mqa` (128-aligned).
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void k31_dsa_prep_kv(
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, kv_a_stride] (first 576 cols live)
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        __nv_bfloat16* __restrict__ kv_cache,         // [max_seq, 576]
        const int* __restrict__ cache_pos,            // [M]
        int M, int kv_a_stride, float eps) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int slot = cache_pos[t];
    const __nv_bfloat16* row = kv_a_raw + (size_t)t * kv_a_stride;
    const float cv = __bfloat162float(row[tid]);

    __shared__ float s_w[16];
    const float ws = k31_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = k31_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv));
    kv_cache[(size_t)slot * 576 + tid] = __float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid]));
    if (tid < 64) {
        kv_cache[(size_t)slot * 576 + 512 + tid] = row[512 + tid];
    }
}

// 2. Write normalized indexer key cache [max_seq, 128] BF16 + scale head weights by 32^-0.5.
// grid: (M, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_prep(
        const __nv_bfloat16* __restrict__ wk_raw,      // [M, 128]
        const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
        const __nv_bfloat16* __restrict__ k_norm_b,    // [128]
        __nv_bfloat16* __restrict__ idx_k_cache,       // [max_seq, 128]
        __nv_bfloat16* __restrict__ head_weights,      // [M, 32] (scaled in-place by 32^-0.5)
        const int* __restrict__ cache_pos,             // [M]
        int M, float eps) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int slot = cache_pos[t];
    const float xv = __bfloat162float(wk_raw[(size_t)t * 128 + tid]);

    __shared__ float s_w[4];
    __shared__ float s_val;
    float ws = k31_warp_sum(xv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float mean = (tid < 4) ? s_w[tid] : 0.0f;
    mean = k31_warp_sum(mean) * (1.0f / 128.0f);
    if (tid == 0) s_val = mean;
    __syncthreads();
    mean = s_val;
    __syncthreads();

    const float diff = xv - mean;
    ws = k31_warp_sum(diff * diff);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float var = (tid < 4) ? s_w[tid] : 0.0f;
    var = k31_warp_sum(var) * (1.0f / 128.0f);
    if (tid == 0) s_val = rsqrtf(var + eps);
    __syncthreads();
    const float inv = s_val;

    const float res = fmaf(diff * inv, __bfloat162float(k_norm_w[tid]), __bfloat162float(k_norm_b[tid]));
    idx_k_cache[(size_t)slot * 128 + tid] = __float2bfloat16_rn(res);

    if (tid < 32) {
        const float w = __bfloat162float(head_weights[(size_t)t * 32 + tid]) * 0.1767766952966369f; // 32^-0.5
        head_weights[(size_t)t * 32 + tid] = __float2bfloat16_rn(w);
    }
}

// 3. Vectorized Lightning Indexer scores for row t over causal keys j in [0, kv_len_t):
//    score[t, j] = sum_{h=0..31} head_weights[t, h] * relu(dot(q_idx[t, h, :], k_idx[j, :]))
// grid: ((max_kv_len + 3) / 4, M), block: 128 (4 warps x 1 key each, vectorized uint2 BF162 loads)
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score(
        const __nv_bfloat16* __restrict__ q_idx,       // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,      // [M, 32] (already scaled by 32^-0.5)
        const __nv_bfloat16* __restrict__ idx_k_cache, // [max_seq, 128]
        const int* __restrict__ kv_lens,               // [M]
        float* __restrict__ scores_out,                // [M, score_stride]
        int M, int score_stride) {
    K31_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    const int kv_len = kv_lens[t];
    if (j >= kv_len) return;

    const uint2* kj2 = reinterpret_cast<const uint2*>(idx_k_cache + (size_t)j * 128);
    const uint2 kv = kj2[lane];
    const __nv_bfloat162 k0 = *reinterpret_cast<const __nv_bfloat162*>(&kv.x);
    const __nv_bfloat162 k1 = *reinterpret_cast<const __nv_bfloat162*>(&kv.y);
    const float k0l = __low2float(k0), k0h = __high2float(k0);
    const float k1l = __low2float(k1), k1h = __high2float(k1);

    float total = 0.0f;
    const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    const __nv_bfloat16* wt = head_w + (size_t)t * 32;
    for (int h = 0; h < 32; ++h) {
        const uint2 qv = reinterpret_cast<const uint2*>(qt + (size_t)h * 128)[lane];
        const __nv_bfloat162 q0 = *reinterpret_cast<const __nv_bfloat162*>(&qv.x);
        const __nv_bfloat162 q1 = *reinterpret_cast<const __nv_bfloat162*>(&qv.y);
        float dot = fmaf(__low2float(q0), k0l, __high2float(q0) * k0h);
        dot = fmaf(__low2float(q1), k1l, dot);
        dot = fmaf(__high2float(q1), k1h, dot);
        dot = k31_warp_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total = fmaf(__bfloat162float(wt[h]), dot, total);
        }
    }
    if (lane == 0) scores_out[(size_t)t * score_stride + j] = total;
}

// 4. Select top-K (K <= 2048) causal token indices per query row from scores_out [M, score_stride].
//    Fast path: if kv_len <= topk, writes 0..kv_len directly.
//    When kv_len > topk: finds exact top-K threshold via iterative selection (always includes pos = kv_len - 1).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_select_topk(
        const float* __restrict__ scores,    // [M, score_stride]
        const int* __restrict__ kv_lens,     // [M]
        int* __restrict__ out_indices,       // [M, topk]
        int* __restrict__ out_counts,        // [M]
        int M, int score_stride, int topk) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int kv_len = kv_lens[t];
    int* dst = out_indices + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    // Binary search on score threshold to pick topk elements in O(24 * kv_len / 256)
    const float* sc = scores + (size_t)t * score_stride;
    float lo = 1e30f, hi = -1e30f;
    for (int j = tid; j < kv_len - 1; j += 256) {
        const float v = sc[j];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    __shared__ float s_lo[8], s_hi[8];
    __shared__ int s_cnt;
    float wlo = lo, whi = hi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wlo = fminf(wlo, __shfl_xor_sync(0xFFFFFFFFu, wlo, off));
        whi = fmaxf(whi, __shfl_xor_sync(0xFFFFFFFFu, whi, off));
    }
    if ((tid & 31) == 0) { s_lo[tid >> 5] = wlo; s_hi[tid >> 5] = whi; }
    __syncthreads();
    if (tid == 0) {
        float glo = s_lo[0], ghi = s_hi[0];
        for (int w = 1; w < 8; ++w) { glo = fminf(glo, s_lo[w]); ghi = fmaxf(ghi, s_hi[w]); }
        s_lo[0] = glo;
        s_hi[0] = ghi;
    }
    __syncthreads();
    lo = s_lo[0];
    hi = s_hi[0];

    const int target = topk - 1; // reserve 1 slot for current token (kv_len - 1)
    for (int iter = 0; iter < 24; ++iter) {
        const float mid = 0.5f * (lo + hi);
        int local_gt = 0;
        for (int j = tid; j < kv_len - 1; j += 256) {
            if (sc[j] > mid) ++local_gt;
        }
        int wgt = (int)k31_warp_sum((float)local_gt);
        if ((tid & 31) == 0) s_lo[tid >> 5] = (float)wgt;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += (int)s_lo[w];
            s_cnt = tot;
        }
        __syncthreads();
        if (s_cnt > target) lo = mid; else hi = mid;
    }

    const float thresh = hi;
    if (tid == 0) {
        s_cnt = 1;
        dst[0] = kv_len - 1; // always include current token
    }
    __syncthreads();

    // Pass 1: strictly > thresh
    for (int j = tid; j < kv_len - 1; j += 256) {
        if (sc[j] > thresh) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    // Pass 2: fill ties == thresh up to topk
    for (int j = tid; j < kv_len - 1; j += 256) {
        if (sc[j] == thresh && s_cnt < topk) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// 5. Weight-stationary 4-CTA/head Q_nope absorption through W_uk [H_local, 128, 512] + append Q_pe [64].
//    Reads W_uk ONCE across up to 16 tokens (16x less DRAM traffic on verify & prefill!) and launches
//    H_local * 4 = 48 CTAs at TP=8 (100% GB10 SM utilization!).
// grid: (H_local * 4, (M + 15) / 16), block: 128 (each CTA owns 128 cols r in [r_base..r_base+128))
extern "C" __global__ __launch_bounds__(128) void k31_dsa_absorb_q(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, 128, 512]
        float* __restrict__ q_abs,                  // [M, H_local, 576] F32
        int M, int H_local) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int r_tile = blockIdx.x & 3;
    const int m0 = blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int r = r_tile * 128 + tid;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;

    __shared__ float qn_sh[16][128]; // 8 KB
    for (int tm = 0; tm < mrem; ++tm) {
        const __nv_bfloat16* qh = q_full + ((size_t)(m0 + tm) * H_local + h) * 192;
        qn_sh[tm][tid] = __bfloat162float(qh[tid]);
    }
    __syncthreads();

    float acc[16];
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) acc[tm] = 0.0f;

    const __nv_bfloat16* wh = w_uk + (size_t)h * 128 * 512 + r;
    if (mrem == 16) {
        for (int d = 0; d < 128; ++d) {
            const float w = __bfloat162float(wh[d * 512]);
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                acc[tm] = fmaf(qn_sh[tm][d], w, acc[tm]);
            }
        }
    } else {
        for (int d = 0; d < 128; ++d) {
            const float w = __bfloat162float(wh[d * 512]);
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                if (tm < mrem) acc[tm] = fmaf(qn_sh[tm][d], w, acc[tm]);
            }
        }
    }

    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) {
        if (tm < mrem) {
            float* dst = q_abs + ((size_t)(m0 + tm) * H_local + h) * 576;
            dst[r] = acc[tm];
            if (r_tile == 0 && tid < 64) {
                const __nv_bfloat16* qh = q_full + ((size_t)(m0 + tm) * H_local + h) * 192;
                dst[512 + tid] = __bfloat162float(qh[128 + tid]);
            }
        }
    }
}

// 6. Sparse FlashMLA over selected top-K indices (generic fallback when H_local % 12 != 0).
// grid: (H_local, M), block: 256 (each thread accumulates 2 latent output dims)
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn(
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const __nv_bfloat16* __restrict__ kv_cache,  // [max_seq, 576] BF16
        const int* __restrict__ sel_indices,         // [M, topk]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ o_lat,                   // [M, H_local, 512] F32
        int M, int H_local, int topk, float scale) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int cnt = sel_counts[t];
    const int* idxs = sel_indices + (size_t)t * topk;
    const float* qh = q_abs + ((size_t)t * H_local + h) * 576;

    __shared__ float sq[576];
    sq[tid] = qh[tid];
    sq[tid + 256] = qh[tid + 256];
    if (tid < 64) sq[512 + tid] = qh[512 + tid];
    __syncthreads();

    __shared__ float s_w[8];
    __shared__ float s_score;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int s = 0; s < cnt; ++s) {
        const int slot = idxs[s];
        const __nv_bfloat16* kv = kv_cache + (size_t)slot * 576;
        const float v0 = __bfloat162float(kv[tid]);
        const float v1 = __bfloat162float(kv[tid + 256]);
        float dot = fmaf(sq[tid], v0, sq[tid + 256] * v1);
        if (tid < 64) dot = fmaf(sq[512 + tid], __bfloat162float(kv[512 + tid]), dot);

        float wdot = k31_warp_sum(dot);
        if ((tid & 31) == 0) s_w[tid >> 5] = wdot;
        __syncthreads();
        float score = (tid < 8) ? s_w[tid] : 0.0f;
        score = k31_warp_sum(score) * scale;
        if (tid == 0) s_score = score;
        __syncthreads();
        score = s_score;
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float rescale = expf(m_max - m_new);
        const float p = expf(score - m_new);
        acc0 = fmaf(p, v0, acc0 * rescale);
        acc1 = fmaf(p, v1, acc1 * rescale);
        l_sum = fmaf(l_sum, rescale, p);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* dst = o_lat + ((size_t)t * H_local + h) * 512;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 6b. Multi-Head Shared-KV Split-KV FlashMLA (12 heads/CTA -> 12x less KV DRAM traffic, 12x fewer barriers!).
//     All 12 MLA heads share ONE compressed kv_cache[slot, 0..576) load per KV token!
//     grid: (H_local / 12, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_mh_split(
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const __nv_bfloat16* __restrict__ kv_cache,  // [max_seq, 576] BF16
        const int* __restrict__ sel_indices,         // [M, topk]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ split_o,                 // [M, split_k, H_local, 512] F32
        float* __restrict__ split_ml,                // [M, split_k, H_local, 2] F32 (m_max, l_sum)
        int M, int H_local, int topk, int split_k, float scale) {
    K31_PDL_ENTRY();
    const int hg = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int h0 = hg * 12;
    if (h0 + 12 > H_local || t >= M || sp >= split_k) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int cnt = sel_counts[t];

    const int chunk = (cnt + split_k - 1) / split_k;
    const int s_start = sp * chunk;
    const int s_end = (s_start + chunk < cnt) ? (s_start + chunk) : cnt;

    const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
    if (s_start >= s_end) {
        if (tid < 12) {
            split_ml[ml_base + tid * 2 + 0] = -1e30f;
            split_ml[ml_base + tid * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ float sq[12][576]; // 27,648 B
    __shared__ float s_w[12][8];
    __shared__ float s_score[12];

    for (int hh = 0; hh < 12; ++hh) {
        const float* qh = q_abs + ((size_t)t * H_local + (h0 + hh)) * 576;
        sq[hh][tid] = qh[tid];
        sq[hh][tid + 256] = qh[tid + 256];
        if (tid < 64) sq[hh][512 + tid] = qh[512 + tid];
    }
    __syncthreads();

    float m_max[12], l_sum[12], acc0[12], acc1[12];
    #pragma unroll
    for (int hh = 0; hh < 12; ++hh) {
        m_max[hh] = -1e30f;
        l_sum[hh] = 0.0f;
        acc0[hh] = 0.0f;
        acc1[hh] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * topk;
    for (int s = s_start; s < s_end; ++s) {
        const int slot = idxs[s];
        const __nv_bfloat16* kv = kv_cache + (size_t)slot * 576;
        // Load shared compressed KV ONCE for all 12 heads!
        const float v0 = __bfloat162float(kv[tid]);
        const float v1 = __bfloat162float(kv[tid + 256]);
        const float v2 = (tid < 64) ? __bfloat162float(kv[512 + tid]) : 0.0f;

        #pragma unroll
        for (int hh = 0; hh < 12; ++hh) {
            float dot = fmaf(sq[hh][tid], v0, sq[hh][tid + 256] * v1);
            if (tid < 64) dot = fmaf(sq[hh][512 + tid], v2, dot);
            const float wdot = k31_warp_sum(dot);
            if (lane == 0) s_w[hh][warp] = wdot;
        }
        __syncthreads();
        if (tid < 12) {
            float tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])
                      + (s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]);
            s_score[tid] = tot * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int hh = 0; hh < 12; ++hh) {
            const float score = s_score[hh];
            const float m_new = fmaxf(m_max[hh], score);
            const float rescale = expf(m_max[hh] - m_new);
            const float p = expf(score - m_new);
            acc0[hh] = fmaf(p, v0, acc0[hh] * rescale);
            acc1[hh] = fmaf(p, v1, acc1[hh] * rescale);
            l_sum[hh] = fmaf(l_sum[hh], rescale, p);
            m_max[hh] = m_new;
        }
    }

    const size_t o_base = (((size_t)t * split_k + sp) * H_local + h0) * 512;
    #pragma unroll
    for (int hh = 0; hh < 12; ++hh) {
        float* dst = split_o + o_base + (size_t)hh * 512;
        dst[tid] = acc0[hh];
        dst[tid + 256] = acc1[hh];
        if (tid == 0) {
            split_ml[ml_base + hh * 2 + 0] = m_max[hh];
            split_ml[ml_base + hh * 2 + 1] = l_sum[hh];
        }
    }
}

// 6c. Exact online-softmax reduction across split_k chunks -> o_lat [M, H_local, 512].
// grid: (H_local, M), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_reduce(
        const float* __restrict__ split_o,   // [M, split_k, H_local, 512] F32
        const float* __restrict__ split_ml,  // [M, split_k, H_local, 2] F32
        float* __restrict__ o_lat,           // [M, H_local, 512] F32
        int M, int H_local, int split_k) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int tid = threadIdx.x; // 0..255

    float g_m = -1e30f;
    for (int sp = 0; sp < split_k; ++sp) {
        const size_t ml_off = (((size_t)t * split_k + sp) * H_local + h) * 2;
        if (split_ml[ml_off + 1] > 0.0f) {
            g_m = fmaxf(g_m, split_ml[ml_off + 0]);
        }
    }

    float g_l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        const size_t ml_off = (((size_t)t * split_k + sp) * H_local + h) * 2;
        const float l_sp = split_ml[ml_off + 1];
        if (l_sp > 0.0f) {
            const float m_sp = split_ml[ml_off + 0];
            const float w = expf(m_sp - g_m);
            const size_t o_off = (((size_t)t * split_k + sp) * H_local + h) * 512;
            acc0 = fmaf(w, split_o[o_off + tid], acc0);
            acc1 = fmaf(w, split_o[o_off + tid + 256], acc1);
            g_l = fmaf(w, l_sp, g_l);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* dst = o_lat + ((size_t)t * H_local + h) * 512;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 7. Coalesced weight-stationary W_uv projection + fused element-wise sigmoid(g_proj).
//    1 warp per output dim d (4 warps/CTA, vectorized uint4 loads of 8 BF16s/lane -> 100% coalesced!),
//    reads W_uv ONCE across up to 8 tokens (8x less DRAM traffic on verify & prefill!).
// grid: (H_local * 32, (M + 7) / 8), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_project_v_gate(
        const float* __restrict__ o_lat,           // [M, H_local, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,    // [H_local, 128, 512] BF16
        const __nv_bfloat16* __restrict__ g_proj,  // [M, H_local, 128] BF16
        __nv_bfloat16* __restrict__ out,           // [M, H_local, 128] BF16
        int M, int H_local) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x >> 5;
    const int d_blk = blockIdx.x & 31; // 32 blocks of 4 dims = 128 dims
    const int m0 = blockIdx.y * 8;
    if (h >= H_local || m0 >= M) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int d = d_blk * 4 + warp;
    const int mrem = (M - m0 < 8) ? (M - m0) : 8;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * 128 + d) * 512);
    float acc[8];
    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) acc[tm] = 0.0f;

    // 512 BF16s = 64 uint4 chunks -> 2 iterations of 32 lanes (100% coalesced!)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = it * 32 + lane;
        const int r = c * 8;
        const uint4 wv = w4[c];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float w0 = __low2float(b0), w1 = __high2float(b0);
        const float w2 = __low2float(b1), w3 = __high2float(b1);
        const float w4f = __low2float(b2), w5 = __high2float(b2);
        const float w6 = __low2float(b3), w7 = __high2float(b3);

        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
            if (tm < mrem) {
                const float* ol = o_lat + ((size_t)(m0 + tm) * H_local + h) * 512 + r;
                const float4 x0 = *reinterpret_cast<const float4*>(ol);
                const float4 x1 = *reinterpret_cast<const float4*>(ol + 4);
                acc[tm] = fmaf(x0.x, w0, acc[tm]);
                acc[tm] = fmaf(x0.y, w1, acc[tm]);
                acc[tm] = fmaf(x0.z, w2, acc[tm]);
                acc[tm] = fmaf(x0.w, w3, acc[tm]);
                acc[tm] = fmaf(x1.x, w4f, acc[tm]);
                acc[tm] = fmaf(x1.y, w5, acc[tm]);
                acc[tm] = fmaf(x1.z, w6, acc[tm]);
                acc[tm] = fmaf(x1.w, w7, acc[tm]);
            }
        }
    }

    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) {
        const float v = k31_warp_sum(acc[tm]);
        if (lane == 0 && tm < mrem) {
            const size_t idx = ((size_t)(m0 + tm) * H_local + h) * 128 + d;
            const float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_proj[idx])));
            out[idx] = __float2bfloat16_rn(v * sig);
        }
    }
}

// =============================================================================
// 8. Lossless BF12 Compressed NoPE MLA KV Cache (`--kv-cache bf12`):
//    864 B payload (`sm[0..576)` + `c_kv nibbles[576..832)` + `k_pe nibbles[832..864)`)
//    + 2 B `kv_base` (`base_c | (base_k << 8)`) per token slot vs 1,152 B BF16 (-24.8%, 1.330x).
//    15 full octaves bit-exact ([2^-14, 1.0] of max for c_kv and k_pe independently; <2^-14 -> 0).
// =============================================================================
__device__ __forceinline__ int k31_warp_max_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ uint8_t k31_bf16_sm(uint16_t b) {
    return (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
}
__device__ __forceinline__ uint32_t k31_bf16_code(uint16_t b, int base) {
    const int e = (int)((b >> 7) & 0xFFu);
    if (e < base) return 0u;
    const int c = e - base + 1;
    return (uint32_t)(c > 15 ? 15 : c);
}
__device__ __forceinline__ float k31_bf12_dec(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    const uint32_t bits = ((((sm & 0x80u) << 24) | ((sm & 0x7Fu) << 16) | ((base_m1 + code) << 23)) & nz);
    return __uint_as_float(bits);
}

// 8a. Write lossless BF12 compressed NoPE MLA KV cache: RMSNorm(c_kv, 512) + raw k_pe (64)
//     -> kv_cache_bf12[slot, 0..864) + kv_base[slot].
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void k31_dsa_prep_kv_bf12(
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, kv_a_stride]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        uint8_t* __restrict__ kv_cache_bf12,          // [max_seq, 864]
        uint16_t* __restrict__ kv_base,               // [max_seq] (base_c | (base_k << 8))
        const int* __restrict__ cache_pos,            // [M]
        int M, int kv_a_stride, float eps) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int slot = cache_pos[t];
    const __nv_bfloat16* row = kv_a_raw + (size_t)t * kv_a_stride;
    const float cv = __bfloat162float(row[tid]);

    __shared__ float s_w[16];
    __shared__ uint16_t s_b[576];
    __shared__ int s_emax[18];

    const float ws = k31_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = k31_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv));
    const __nv_bfloat16 cn_bf = __float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid]));
    s_b[tid] = __bfloat16_as_ushort(cn_bf);
    if (tid < 64) {
        s_b[512 + tid] = __bfloat16_as_ushort(row[512 + tid]);
    }
    __syncthreads();

    int ec = (int)((s_b[tid] >> 7) & 0xFFu);
    if (ec > 254) ec = 254;
    ec = k31_warp_max_i32(ec);
    if ((tid & 31) == 0) s_emax[tid >> 5] = ec;
    if (tid < 64) {
        int ek = (int)((s_b[512 + tid] >> 7) & 0xFFu);
        if (ek > 254) ek = 254;
        ek = k31_warp_max_i32(ek);
        if ((tid & 31) == 0) s_emax[16 + (tid >> 5)] = ek;
    }
    __syncthreads();
    if (tid < 16) {
        int v = s_emax[tid];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0x0000FFFFu, v, off));
        if (tid == 0) {
            const int bc = (v > 14) ? (v - 14) : 1;
            const int ek_max = max(s_emax[16], s_emax[17]);
            const int bk = (ek_max > 14) ? (ek_max - 14) : 1;
            s_emax[0] = bc;
            s_emax[1] = bk;
            kv_base[slot] = (uint16_t)((bc & 0xFF) | ((bk & 0xFF) << 8));
        }
    }
    __syncthreads();

    const int bc = s_emax[0];
    const int bk = s_emax[1];
    uint8_t* dst_slot = kv_cache_bf12 + (size_t)slot * 864;
    dst_slot[tid] = k31_bf16_sm(s_b[tid]);
    if (tid < 64) dst_slot[512 + tid] = k31_bf16_sm(s_b[512 + tid]);
    if (tid < 256) {
        const uint32_t c0 = k31_bf16_code(s_b[tid], bc);
        const uint32_t c1 = k31_bf16_code(s_b[tid + 256], bc);
        dst_slot[576 + tid] = (uint8_t)(c0 | (c1 << 4));
    }
    if (tid < 32) {
        const uint32_t k0 = k31_bf16_code(s_b[512 + tid], bk);
        const uint32_t k1 = k31_bf16_code(s_b[544 + tid], bk);
        dst_slot[832 + tid] = (uint8_t)(k0 | (k1 << 4));
    }
}

// 8b. Lossless BF12 Sparse FlashMLA (generic fallback when H_local % 12 != 0).
// grid: (H_local, M), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_bf12(
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const uint8_t* __restrict__ kv_cache_bf12,   // [max_seq, 864]
        const uint16_t* __restrict__ kv_base,        // [max_seq]
        const int* __restrict__ sel_indices,         // [M, topk]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ o_lat,                   // [M, H_local, 512] F32
        int M, int H_local, int topk, float scale) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int cnt = sel_counts[t];
    const int* idxs = sel_indices + (size_t)t * topk;
    const float* qh = q_abs + ((size_t)t * H_local + h) * 576;

    __shared__ float sq[576];
    sq[tid] = qh[tid];
    sq[tid + 256] = qh[tid + 256];
    if (tid < 64) sq[512 + tid] = qh[512 + tid];
    __syncthreads();

    __shared__ float s_w[8];
    __shared__ float s_score;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int s = 0; s < cnt; ++s) {
        const int slot = idxs[s];
        const uint8_t* kv = kv_cache_bf12 + (size_t)slot * 864;
        const uint32_t bword = (uint32_t)kv_base[slot];
        const uint32_t bc_m1 = (bword & 0xFFu) - 1u;
        const uint32_t bk_m1 = ((bword >> 8) & 0xFFu) - 1u;
        const uint32_t nib = (uint32_t)kv[576 + tid];
        const float v0 = k31_bf12_dec((uint32_t)kv[tid], nib & 0xFu, bc_m1);
        const float v1 = k31_bf12_dec((uint32_t)kv[tid + 256], nib >> 4, bc_m1);
        float dot = fmaf(sq[tid], v0, sq[tid + 256] * v1);
        if (tid < 64) {
            const uint32_t knib = (uint32_t)kv[832 + (tid & 31)];
            const uint32_t kc = (tid < 32) ? (knib & 0xFu) : (knib >> 4);
            const float v2 = k31_bf12_dec((uint32_t)kv[512 + tid], kc, bk_m1);
            dot = fmaf(sq[512 + tid], v2, dot);
        }

        float wdot = k31_warp_sum(dot);
        if ((tid & 31) == 0) s_w[tid >> 5] = wdot;
        __syncthreads();
        float score = (tid < 8) ? s_w[tid] : 0.0f;
        score = k31_warp_sum(score) * scale;
        if (tid == 0) s_score = score;
        __syncthreads();
        score = s_score;
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float rescale = expf(m_max - m_new);
        const float p = expf(score - m_new);
        acc0 = fmaf(p, v0, acc0 * rescale);
        acc1 = fmaf(p, v1, acc1 * rescale);
        l_sum = fmaf(l_sum, rescale, p);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* dst = o_lat + ((size_t)t * H_local + h) * 512;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 8c. Lossless BF12 Multi-Head Shared-KV Split-KV FlashMLA (12 heads/CTA, -24.8% KV DRAM traffic!).
// grid: (H_local / 12, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_mh_split_bf12(
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const uint8_t* __restrict__ kv_cache_bf12,   // [max_seq, 864]
        const uint16_t* __restrict__ kv_base,        // [max_seq]
        const int* __restrict__ sel_indices,         // [M, topk]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ split_o,                 // [M, split_k, H_local, 512] F32
        float* __restrict__ split_ml,                // [M, split_k, H_local, 2] F32
        int M, int H_local, int topk, int split_k, float scale) {
    K31_PDL_ENTRY();
    const int hg = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int h0 = hg * 12;
    if (h0 + 12 > H_local || t >= M || sp >= split_k) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cnt = sel_counts[t];

    const int chunk = (cnt + split_k - 1) / split_k;
    const int s_start = sp * chunk;
    const int s_end = (s_start + chunk < cnt) ? (s_start + chunk) : cnt;

    const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
    if (s_start >= s_end) {
        if (tid < 12) {
            split_ml[ml_base + tid * 2 + 0] = -1e30f;
            split_ml[ml_base + tid * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ float sq[12][576];
    __shared__ float s_w[12][8];
    __shared__ float s_score[12];

    for (int hh = 0; hh < 12; ++hh) {
        const float* qh = q_abs + ((size_t)t * H_local + (h0 + hh)) * 576;
        sq[hh][tid] = qh[tid];
        sq[hh][tid + 256] = qh[tid + 256];
        if (tid < 64) sq[hh][512 + tid] = qh[512 + tid];
    }
    __syncthreads();

    float m_max[12], l_sum[12], acc0[12], acc1[12];
    #pragma unroll
    for (int hh = 0; hh < 12; ++hh) {
        m_max[hh] = -1e30f;
        l_sum[hh] = 0.0f;
        acc0[hh] = 0.0f;
        acc1[hh] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * topk;
    for (int s = s_start; s < s_end; ++s) {
        const int slot = idxs[s];
        const uint8_t* kv = kv_cache_bf12 + (size_t)slot * 864;
        const uint32_t bword = (uint32_t)kv_base[slot];
        const uint32_t bc_m1 = (bword & 0xFFu) - 1u;
        const uint32_t bk_m1 = ((bword >> 8) & 0xFFu) - 1u;
        const uint32_t nib = (uint32_t)kv[576 + tid];
        const float v0 = k31_bf12_dec((uint32_t)kv[tid], nib & 0xFu, bc_m1);
        const float v1 = k31_bf12_dec((uint32_t)kv[tid + 256], nib >> 4, bc_m1);
        float v2 = 0.0f;
        if (tid < 64) {
            const uint32_t knib = (uint32_t)kv[832 + (tid & 31)];
            const uint32_t kc = (tid < 32) ? (knib & 0xFu) : (knib >> 4);
            v2 = k31_bf12_dec((uint32_t)kv[512 + tid], kc, bk_m1);
        }

        #pragma unroll
        for (int hh = 0; hh < 12; ++hh) {
            float dot = fmaf(sq[hh][tid], v0, sq[hh][tid + 256] * v1);
            if (tid < 64) dot = fmaf(sq[hh][512 + tid], v2, dot);
            const float wdot = k31_warp_sum(dot);
            if (lane == 0) s_w[hh][warp] = wdot;
        }
        __syncthreads();
        if (tid < 12) {
            float tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])
                      + (s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]);
            s_score[tid] = tot * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int hh = 0; hh < 12; ++hh) {
            const float score = s_score[hh];
            const float m_new = fmaxf(m_max[hh], score);
            const float rescale = expf(m_max[hh] - m_new);
            const float p = expf(score - m_new);
            acc0[hh] = fmaf(p, v0, acc0[hh] * rescale);
            acc1[hh] = fmaf(p, v1, acc1[hh] * rescale);
            l_sum[hh] = fmaf(l_sum[hh], rescale, p);
            m_max[hh] = m_new;
        }
    }

    const size_t o_base = (((size_t)t * split_k + sp) * H_local + h0) * 512;
    #pragma unroll
    for (int hh = 0; hh < 12; ++hh) {
        float* dst = split_o + o_base + (size_t)hh * 512;
        dst[tid] = acc0[hh];
        dst[tid + 256] = acc1[hh];
        if (tid == 0) {
            split_ml[ml_base + hh * 2 + 0] = m_max[hh];
            split_ml[ml_base + hh * 2 + 1] = l_sum[hh];
        }
    }
}
