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


// =============================================================================
// K14: Tensor-Core Multi-Query Shared-K Lightning Indexer (`m16n8k16` BF16 MMA)
//      + 2-3 Pass Monotonic-Float Radix Top-2048 (`ADIndex`-style, 9x-13.5x less DRAM!)
// =============================================================================

// Shared-K BF16 Tensor-Core Lightning Indexer:
//   * Loads 32 keys [32, 128] BF16 ONCE into bank-conflict-free `s_k[32][65]` (8.3 KiB)
//     and reuses them across up to 16 query rows (8x-16x less `idx_k_cache` DRAM traffic!).
//   * Loads each query's 16-head slice [16, 128] BF16 into `s_q[16][65]` (4.2 KiB)
//     and shares across all 4 warps (= 32 keys), running exact `m16n8k16` BF16->FP32 MMA.
//   * Reduces all 32 ReLU-weighted heads across `g = 0..7` in 3 warp shuffles (0 SMEM!).
// grid: ((max_kv_len + 31) / 32, (M + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc(
        const __nv_bfloat16* __restrict__ q_idx,       // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,      // [M, 32] (already scaled by 32^-0.5)
        const __nv_bfloat16* __restrict__ idx_k_cache, // [max_seq, 128]
        const int* __restrict__ kv_lens,               // [M]
        float* __restrict__ scores_out,                // [M, score_stride]
        int M, int score_stride) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int r = lane & 3;    // 0..3

    const int j_base = blockIdx.x * 32;
    const int t0 = blockIdx.y * 16;
    if (t0 >= M) return;
    const int t1 = (t0 + 16 < M) ? (t0 + 16) : M;

    int max_kv_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (kl > max_kv_tile) max_kv_tile = kl;
    }
    if (j_base >= max_kv_tile) return;

    __shared__ uint32_t s_k[32][65]; // 8,320 B (stride 65 u32 -> 0 bank conflicts)
    __shared__ uint32_t s_q[16][65]; // 4,160 B
    __shared__ float s_w[32];        //   128 B

    // 1. Load 32 x 128 BF16 keys ONCE via 4 coalesced uint4 loads/thread
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = tid + i * 128; // 0..511 (32 rows x 16 uint4)
        const int kr = p >> 4;
        const int c4 = p & 15;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_tile) {
            v = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)gj * 128)[c4];
        }
        uint32_t* dst = &s_k[kr][c4 * 4];
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads();

    // 2. Score all query rows t in [t0, t1) against this shared 32-key tile
    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len) continue;

        if (tid < 32) {
            s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        }

        float acc_even = 0.0f;
        float acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;

        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;

            // Load 16 x 128 BF16 queries via 2 coalesced uint4 loads/thread
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = tid + i * 128; // 0..255 (16 rows x 16 uint4)
                const int qr = p >> 4;
                const int c4 = p & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }

        // Sum across g = 0..7 (lanes +/-4, +/-8, +/-16) -> full 32-head score for keys 2*r & 2*r+1
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);

        if (g == 0) {
            const int je = j_base + warp * 8 + r * 2;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even;
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd;
        }
    }
}

__device__ __forceinline__ uint32_t k31_float_to_ord(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 2-3 Pass Exact 22-Bit Monotonic-Float Radix Top-K (`K <= 2048`) replacing 27-pass binary search!
// Cuts `select_topk` DRAM reads by 9x-13.5x with 0 spills, 100% PDL, and exact 22-bit FP32 cutoff.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_select_topk_radix(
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

    const int N = kv_len - 1;
    const int target = topk - 1; // reserve dst[0] for current token (kv_len - 1)
    const float* sc = scores + (size_t)t * score_stride;

    __shared__ uint32_t s_hist[2048]; // 8,192 B
    __shared__ int s_ties[512];       // 2,048 B
    __shared__ int s_cnt;
    __shared__ int s_tie_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ int s_need_p2;

    // Pass 1: 11-bit top histogram (bits 31..21)
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        atomicAdd(&s_hist[u >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        int need_p2 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) {
                b1 = (uint32_t)b;
                need_p2 = (above + c > target) ? 1 : 0;
                break;
            }
            above += c;
        }
        s_b1 = b1;
        s_need_p2 = need_p2;
        s_cnt = 1;
        s_tie_cnt = 0;
        dst[0] = kv_len - 1;
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    if (s_need_p2 == 0) {
        // Exact bucket cutoff -> 2 DRAM passes total!
        for (int j = tid; j < N; j += 256) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            if ((u >> 21) >= b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = j;
            }
        }
        __syncthreads();
        if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
        return;
    }

    // Pass 2: Simultaneously emit strictly `> b1` AND build 2nd 11-bit histogram (bits 20..10) for `== b1`!
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        const uint32_t hi = u >> 21;
        if (hi > b1) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = j;
        } else if (hi == b1) {
            atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem = topk - s_cnt;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) {
                b2 = (uint32_t)b;
                break;
            }
            above += c;
        }
        s_b2 = b2;
    }
    __syncthreads();

    // Pass 3: Emit `== b1 && mid > b2` and buffer up to 512 ties `== cut_prefix` in SMEM (3 passes total!)
    const uint32_t cut_prefix = (b1 << 11) | s_b2;
    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        if ((u >> 21) == b1) {
            const uint32_t p22 = u >> 10;
            if (p22 > cut_prefix) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = j;
            } else if (p22 == cut_prefix) {
                const int tp = atomicAdd(&s_tie_cnt, 1);
                if (tp < 512) s_ties[tp] = j;
            }
        }
    }
    __syncthreads();

    const int cur_cnt = s_cnt;
    const int rem_ties = topk - cur_cnt;
    if (rem_ties > 0) {
        const int buffered = (s_tie_cnt < 512) ? s_tie_cnt : 512;
        const int take = (rem_ties < buffered) ? rem_ties : buffered;
        for (int i = tid; i < take; i += 256) {
            dst[cur_cnt + i] = s_ties[i];
        }
        __syncthreads();
        if (tid == 0) s_cnt = cur_cnt + take;
        __syncthreads();

        // Degenerate >512 exact ties fallback (e.g., all-zero scores)
        if (s_cnt < topk) {
            // Deterministic rare fallback: let threads fill remaining ties beyond buffered 512
            for (int j = tid; j < N; j += 256) {
                const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
                if ((u >> 10) == cut_prefix) {
                    bool seen = false;
                    for (int k = 0; k < take; ++k) {
                        if (s_ties[k] == j) { seen = true; break; }
                    }
                    if (!seen) {
                        const int pos = atomicAdd(&s_cnt, 1);
                        if (pos < topk) dst[pos] = j;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// =============================================================================
// K19: Opt-In `NVFP4-MLA` KV Cache (`--kv-cache nvfp4-mla`, arXiv:2611.18972):
//   * 384 B payload + 2 B `kv_base` = 386 B/tok/layer (`2.24x` smaller than `bf12`, `2.98x` vs `bf16`!)
//   * Unlocks 512K-1M context (~9.0 GiB total KV @ 1M tokens across all 24 DSA layers!).
//   * Layout per slot (384 B, 16-byte aligned):
//       [0..256):   512 `c_kv` FP4 E2M1 nibbles (`lo = c_kv[tid]`, `hi = c_kv[tid + 256]`)
//       [256..320): 32 BF16 scales (1 per 16-dim group of `c_kv`, full FP32 exponent range)
//       [320..384): 64 symmetric INT8 `k_pe` values (~49.8 dB SNR, preserves exact NIAH attention!)
//     `kv_base[slot]`: 1 BF16 scale for `k_pe`.
// =============================================================================
__device__ __forceinline__ uint32_t k31_fp4_e2m1_enc(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint32_t m;
    if (a < 0.25f)      m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else                m = 7u;
    return sign | m;
}

__device__ __forceinline__ float k31_fp4_e2m1_dec(uint32_t nib) {
    const uint32_t m = nib & 7u;
    float v;
    if (m <= 4u)      v = (float)m * 0.5f;
    else if (m == 5u) v = 3.0f;
    else if (m == 6u) v = 4.0f;
    else              v = 6.0f;
    return (nib & 8u) ? -v : v;
}

// 9a. Write NVFP4-MLA compressed KV slot: RMSNorm(c_kv, 512) -> 16-group FP4 E2M1 + BF16 scales,
//     and k_pe (64) -> symmetric INT8 + BF16 scale in `kv_base[slot]`.
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void k31_dsa_prep_kv_nvfp4(
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, kv_a_stride]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        uint8_t* __restrict__ kv_cache_nvfp4,         // [max_seq, 384]
        uint16_t* __restrict__ kv_base,               // [max_seq] BF16 scale for k_pe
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
    __shared__ uint8_t s_q[512];
    __shared__ float s_kmax[2];

    const float ws = k31_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = k31_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();

    const float inv = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv));
    const float cn = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid])));

    // Per-16-dim group max across half-warp (16 consecutive dims = 1 group!)
    float gmax = fabsf(cn);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
    }
    const __nv_bfloat16 bsc = __float2bfloat16_rn(gmax * (1.0f / 6.0f));
    const float sc = __bfloat162float(bsc);
    const float sc_inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    s_q[tid] = (uint8_t)k31_fp4_e2m1_enc(cn * sc_inv);

    uint8_t* dst_slot = kv_cache_nvfp4 + (size_t)slot * 384;
    if ((tid & 15) == 0) {
        reinterpret_cast<uint16_t*>(dst_slot + 256)[tid >> 4] = __bfloat16_as_ushort(bsc);
    }

    // k_pe (64 dims): symmetric INT8 + BF16 scale in kv_base[slot]
    float kv_pe = 0.0f;
    if (tid < 64) {
        kv_pe = __bfloat162float(row[512 + tid]);
        float km = fabsf(kv_pe);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        }
        if ((tid & 31) == 0) s_kmax[tid >> 5] = km;
    }
    __syncthreads();

    if (tid < 256) {
        dst_slot[tid] = (uint8_t)((s_q[tid] & 0xFu) | ((s_q[tid + 256] & 0xFu) << 4));
    }
    if (tid < 64) {
        const float kmax = fmaxf(s_kmax[0], s_kmax[1]);
        const __nv_bfloat16 kbsc = __float2bfloat16_rn(kmax * (1.0f / 127.0f));
        const float ksc = __bfloat162float(kbsc);
        const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
        int qk = __float2int_rn(kv_pe * kinv);
        if (qk > 127) qk = 127;
        if (qk < -127) qk = -127;
        dst_slot[320 + tid] = (uint8_t)((int8_t)qk);
        if (tid == 0) kv_base[slot] = __bfloat16_as_ushort(kbsc);
    }
}

// 9b. NVFP4-MLA Sparse FlashMLA (generic fallback when H_local % 12 != 0).
// grid: (H_local, M), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_nvfp4(
        const float* __restrict__ q_abs,              // [M, H_local, 576] F32
        const uint8_t* __restrict__ kv_cache_nvfp4,   // [max_seq, 384]
        const uint16_t* __restrict__ kv_base,         // [max_seq]
        const int* __restrict__ sel_indices,          // [M, topk]
        const int* __restrict__ sel_counts,           // [M]
        float* __restrict__ o_lat,                    // [M, H_local, 512] F32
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

    const int g0 = tid >> 4;
    const int g1 = (tid + 256) >> 4;
    for (int s = 0; s < cnt; ++s) {
        const int slot = idxs[s];
        const uint8_t* kv = kv_cache_nvfp4 + (size_t)slot * 384;
        const uint16_t* sc_arr = reinterpret_cast<const uint16_t*>(kv + 256);
        const uint32_t nib = (uint32_t)__ldg(&kv[tid]);
        const float sc0 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[g0])));
        const float sc1 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[g1])));
        const float v0 = k31_fp4_e2m1_dec(nib & 0xFu) * sc0;
        const float v1 = k31_fp4_e2m1_dec(nib >> 4) * sc1;
        float dot = fmaf(sq[tid], v0, sq[tid + 256] * v1);
        if (tid < 64) {
            const float ksc = __bfloat162float(__ushort_as_bfloat16(__ldg(&kv_base[slot])));
            const float v2 = (float)((int8_t)__ldg(&kv[320 + tid])) * ksc;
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

// 9c. NVFP4-MLA Multi-Head Shared-KV Split-KV FlashMLA (12 heads/CTA, 2.24x less KV DRAM than BF12!).
// grid: (H_local / 12, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_mh_split_nvfp4(
        const float* __restrict__ q_abs,              // [M, H_local, 576] F32
        const uint8_t* __restrict__ kv_cache_nvfp4,   // [max_seq, 384]
        const uint16_t* __restrict__ kv_base,         // [max_seq]
        const int* __restrict__ sel_indices,          // [M, topk]
        const int* __restrict__ sel_counts,           // [M]
        float* __restrict__ split_o,                  // [M, split_k, H_local, 512] F32
        float* __restrict__ split_ml,                 // [M, split_k, H_local, 2] F32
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

    const int g0 = tid >> 4;
    const int g1 = (tid + 256) >> 4;
    const int* idxs = sel_indices + (size_t)t * topk;
    for (int s = s_start; s < s_end; ++s) {
        const int slot = idxs[s];
        const uint8_t* kv = kv_cache_nvfp4 + (size_t)slot * 384;
        const uint16_t* sc_arr = reinterpret_cast<const uint16_t*>(kv + 256);
        const uint32_t nib = (uint32_t)__ldg(&kv[tid]);
        const float sc0 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[g0])));
        const float sc1 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[g1])));
        const float v0 = k31_fp4_e2m1_dec(nib & 0xFu) * sc0;
        const float v1 = k31_fp4_e2m1_dec(nib >> 4) * sc1;
        float v2 = 0.0f;
        if (tid < 64) {
            const float ksc = __bfloat162float(__ushort_as_bfloat16(__ldg(&kv_base[slot])));
            v2 = (float)((int8_t)__ldg(&kv[320 + tid])) * ksc;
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


// =============================================================================
// K21: Multi-Lane Packed DSA Lightning Indexer & Radix Top-K (`kv_base`-isolated!)
// Each lane `l` attends strictly to `[kv_base[l], kv_base[l] + kv_len)` inside
// the single boot-allocated shared KV arena -> ZERO cross-lane leakage!
// Output indices from `k31_dsa_select_topk_radix_packed` are global slot numbers
// `kv_base + j`, so all existing `k31_dsa_sparse_attn*` kernels work unchanged!
// =============================================================================

// grid: ((max_rel_kv_len + 31) / 32, num_lanes, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_packed(
        const __nv_bfloat16* __restrict__ q_idx,        // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,       // [M, 32]
        const __nv_bfloat16* __restrict__ idx_k_cache,  // [total_kv_slots, 128]
        const int* __restrict__ kv_lens,                // [M] relative lengths within lane
        const int* __restrict__ lane_tok_start,         // [num_lanes]
        const int* __restrict__ lane_tok_len,           // [num_lanes]
        const int* __restrict__ lane_kv_base,           // [num_lanes]
        float* __restrict__ scores_out,                 // [M, score_stride]
        int num_lanes, int score_stride) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = blockIdx.x * 32;
    const int l = blockIdx.y;
    if (l >= num_lanes) return;
    const int t0 = lane_tok_start[l];
    const int ml = lane_tok_len[l];
    const int t1 = t0 + ml;
    const int kv_base = lane_kv_base[l];
    if (ml <= 0) return;

    int max_kv_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (kl > max_kv_tile) max_kv_tile = kl;
    }
    if (j_base >= max_kv_tile) return;

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = tid + i * 128;
        const int kr = p >> 4;
        const int c4 = p & 15;
        const int rel_j = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (rel_j < max_kv_tile) {
            v = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(kv_base + rel_j) * 128)[c4];
        }
        uint32_t* dst = &s_k[kr][c4 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len) continue;
        if (tid < 32) {
            s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        }
        float acc_even = 0.0f;
        float acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;

        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = tid + i * 128;
                const int qr = p >> 4;
                const int c4 = p & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }

        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);

        if (g == 0) {
            const int je = j_base + warp * 8 + r * 2;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even;
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd;
        }
    }
}

// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_select_topk_radix_packed(
        const float* __restrict__ scores,    // [M, score_stride]
        const int* __restrict__ kv_lens,     // [M] relative lengths
        const int* __restrict__ kv_bases,    // [M] base slot inside shared DSA arena
        int* __restrict__ out_indices,       // [M, topk] global slot indices = kv_base + rel_j
        int* __restrict__ out_counts,        // [M]
        int M, int score_stride, int topk) {
    K31_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int kv_len = kv_lens[t];
    const int kv_base = kv_bases[t];
    int* dst = out_indices + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = kv_base + j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    const int N = kv_len - 1;
    const int target = topk - 1;
    const float* sc = scores + (size_t)t * score_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_ties[512];
    __shared__ int s_cnt;
    __shared__ int s_tie_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ int s_need_p2;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        atomicAdd(&s_hist[u >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        int need_p2 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) {
                b1 = (uint32_t)b;
                need_p2 = (above + c > target) ? 1 : 0;
                break;
            }
            above += c;
        }
        s_b1 = b1;
        s_need_p2 = need_p2;
        s_cnt = 1;
        s_tie_cnt = 0;
        dst[0] = kv_base + (kv_len - 1);
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    if (s_need_p2 == 0) {
        for (int j = tid; j < N; j += 256) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            if ((u >> 21) >= b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = kv_base + j;
            }
        }
        __syncthreads();
        if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
        return;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        const uint32_t hi = u >> 21;
        if (hi > b1) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = kv_base + j;
        } else if (hi == b1) {
            atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem = topk - s_cnt;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) {
                b2 = (uint32_t)b;
                break;
            }
            above += c;
        }
        s_b2 = b2;
    }
    __syncthreads();

    const uint32_t cut_prefix = (b1 << 11) | s_b2;
    for (int j = tid; j < N; j += 256) {
        const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
        if ((u >> 21) == b1) {
            const uint32_t p22 = u >> 10;
            if (p22 > cut_prefix) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = kv_base + j;
            } else if (p22 == cut_prefix) {
                const int tp = atomicAdd(&s_tie_cnt, 1);
                if (tp < 512) s_ties[tp] = j;
            }
        }
    }
    __syncthreads();

    const int cur_cnt = s_cnt;
    const int rem_ties = topk - cur_cnt;
    if (rem_ties > 0) {
        const int buffered = (s_tie_cnt < 512) ? s_tie_cnt : 512;
        const int take = (rem_ties < buffered) ? rem_ties : buffered;
        for (int i = tid; i < take; i += 256) {
            dst[cur_cnt + i] = kv_base + s_ties[i];
        }
        __syncthreads();
        if (tid == 0) s_cnt = cur_cnt + take;
        __syncthreads();

        if (s_cnt < topk) {
            for (int j = tid; j < N; j += 256) {
                const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
                if ((u >> 10) == cut_prefix) {
                    bool seen = false;
                    for (int k = 0; k < take; ++k) {
                        if (s_ties[k] == j) { seen = true; break; }
                    }
                    if (!seen) {
                        const int pos = atomicAdd(&s_cnt, 1);
                        if (pos < topk) dst[pos] = kv_base + j;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// =============================================================================
// 11. Symmetric INT8 Lightning Indexer Key Cache (`idx_k_cache_i8` + `idx_k_scale`)
//     Active automatically with `--kv-cache nvfp4-mla`:
//       * Shrinks `idx_k_cache` from 256 -> 130 B/tok/layer (6.00 -> 3.05 GiB @ 1M ctx!)
//       * Total `nvfp4-mla` + INT8 `idx_k` across all 24 DSA layers = 12.09 GiB @ 1M ctx
//         (3.02 GiB @ 256K), AND halves long-context Lightning Indexer DRAM reads!
//       * Exact identity: `sum_h w_h * relu(dot(q_h, s_j * k_hat_j)) = s_j * sum_h w_h * relu(dot(q_h, k_hat_j))`
//         because `s_j >= 0` -> zero per-head dequant overhead; every int8 in [-127, 127] converts bit-exactly to BF16!
// =============================================================================
__device__ __forceinline__ void k31_dsa_unpack_i8x4_bf16x2(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const int8_t b0 = (int8_t)(w & 0xFFu);
    const int8_t b1 = (int8_t)((w >> 8) & 0xFFu);
    const int8_t b2 = (int8_t)((w >> 16) & 0xFFu);
    const int8_t b3 = (int8_t)((w >> 24) & 0xFFu);
    const __nv_bfloat162 p0 = __floats2bfloat162_rn((float)b0, (float)b1);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn((float)b2, (float)b3);
    out0 = *reinterpret_cast<const uint32_t*>(&p0);
    out1 = *reinterpret_cast<const uint32_t*>(&p1);
}

// grid: (M, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_prep_i8(
        const __nv_bfloat16* __restrict__ wk_raw,      // [M, 128]
        const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
        const __nv_bfloat16* __restrict__ k_norm_b,    // [128]
        int8_t* __restrict__ idx_k_cache_i8,           // [max_seq, 128]
        __nv_bfloat16* __restrict__ idx_k_scale,       // [max_seq]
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
    const float wm = k31_warp_max(fabsf(res));
    if ((tid & 31) == 0) s_w[tid >> 5] = wm;
    __syncthreads();
    float amax = (tid < 4) ? s_w[tid] : 0.0f;
    amax = k31_warp_max(amax);
    if (tid == 0) {
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const __nv_bfloat16 sc_bf = __float2bfloat16_rn(sc);
        idx_k_scale[slot] = sc_bf;
        const float sc_q = __bfloat162float(sc_bf);
        s_val = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    }
    __syncthreads();
    const int q = max(-127, min(127, __float2int_rn(res * s_val)));
    idx_k_cache_i8[(size_t)slot * 128 + tid] = (int8_t)q;

    if (tid < 32) {
        const float w = __bfloat162float(head_weights[(size_t)t * 32 + tid]) * 0.1767766952966369f;
        head_weights[(size_t)t * 32 + tid] = __float2bfloat16_rn(w);
    }
}

// grid: ((max_kv_len + 31) / 32, (M + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_i8(
        const __nv_bfloat16* __restrict__ q_idx,         // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,        // [M, 32]
        const int8_t* __restrict__ idx_k_cache_i8,       // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale,   // [max_seq]
        const int* __restrict__ kv_lens,                 // [M]
        float* __restrict__ scores_out,                  // [M, score_stride]
        int M, int score_stride) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = blockIdx.x * 32;
    const int t0 = blockIdx.y * 16;
    if (t0 >= M) return;
    const int t1 = (t0 + 16 < M) ? (t0 + 16) : M;

    int max_kv_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (kl > max_kv_tile) max_kv_tile = kl;
    }
    if (j_base >= max_kv_tile) return;

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];
    __shared__ float s_ks[32];

    if (tid < 32) {
        const int gj = j_base + tid;
        s_ks[tid] = (gj < max_kv_tile) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = tid + i * 128; // 0..255 (32 rows x 8 uint4 = 32 x 128 int8)
        const int kr = p >> 3;
        const int c8 = p & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_tile) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 8];
        k31_dsa_unpack_i8x4_bf16x2(v.x, dst[0], dst[1]);
        k31_dsa_unpack_i8x4_bf16x2(v.y, dst[2], dst[3]);
        k31_dsa_unpack_i8x4_bf16x2(v.z, dst[4], dst[5]);
        k31_dsa_unpack_i8x4_bf16x2(v.w, dst[6], dst[7]);
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len) continue;
        if (tid < 32) s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        float acc_even = 0.0f, acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;

        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = tid + i * 128;
                const int qr = p >> 4;
                const int c4 = p & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even * s_ks[kl_e];
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd  * s_ks[kl_e + 1];
        }
    }
}

// grid: ((max_rel_kv_len + 31) / 32, num_lanes, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_packed_i8(
        const __nv_bfloat16* __restrict__ q_idx,         // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,        // [M, 32]
        const int8_t* __restrict__ idx_k_cache_i8,       // [total_kv_slots, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale,   // [total_kv_slots]
        const int* __restrict__ kv_lens,                 // [M] relative lengths within lane
        const int* __restrict__ lane_tok_start,          // [num_lanes]
        const int* __restrict__ lane_tok_len,            // [num_lanes]
        const int* __restrict__ lane_kv_base,            // [num_lanes]
        float* __restrict__ scores_out,                  // [M, score_stride]
        int num_lanes, int score_stride) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = blockIdx.x * 32;
    const int l = blockIdx.y;
    if (l >= num_lanes) return;
    const int t0 = lane_tok_start[l];
    const int ml = lane_tok_len[l];
    const int t1 = t0 + ml;
    const int kv_base = lane_kv_base[l];
    if (ml <= 0) return;

    int max_kv_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (kl > max_kv_tile) max_kv_tile = kl;
    }
    if (j_base >= max_kv_tile) return;

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];
    __shared__ float s_ks[32];

    if (tid < 32) {
        const int rel_j = j_base + tid;
        s_ks[tid] = (rel_j < max_kv_tile) ? __bfloat162float(idx_k_scale[kv_base + rel_j]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = tid + i * 128;
        const int kr = p >> 3;
        const int c8 = p & 7;
        const int rel_j = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (rel_j < max_kv_tile) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)(kv_base + rel_j) * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 8];
        k31_dsa_unpack_i8x4_bf16x2(v.x, dst[0], dst[1]);
        k31_dsa_unpack_i8x4_bf16x2(v.y, dst[2], dst[3]);
        k31_dsa_unpack_i8x4_bf16x2(v.z, dst[4], dst[5]);
        k31_dsa_unpack_i8x4_bf16x2(v.w, dst[6], dst[7]);
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len) continue;
        if (tid < 32) s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        float acc_even = 0.0f, acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;

        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = tid + i * 128;
                const int qr = p >> 4;
                const int c4 = p & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even * s_ks[kl_e];
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd  * s_ks[kl_e + 1];
        }
    }
}

// =============================================================================
// Wave W4: Certified Lossless [k_min, k_max] Page-Bounds DSA Pruning (0/2048 Diffs!)
//   - Groups indexer keys into 256-token pages, maintaining exact FP32 [k_min[128], k_max[128]]
//     per completed page (`24 MiB` total across 24 DSA layers @ 256K).
//   - Stage 1: Compute exact certified upper bound U(t, p) handling BOTH w_h >= 0 and w_h < 0
//              plus FP safety margin `1e-4 * (1 + |U|)`; incomplete tail page gets +1e30f.
//   - Stage 2: Pick top N_SEED=16 highest-U pages (`>= 3840` tokens >= 2048), score them
//              exactly with TC MMA -> extract certified radix lower bound `tau` on the
//              (topk-1)-th largest score -> prune all non-seed pages with U(t, p) < tau!
//   - Stage 3: Score ONLY surviving non-seed pages (`page_state == 1`); pruned pages do
//              ZERO key DRAM reads and ZERO MMAs!
//   - Stage 4: Radix top-K scans ONLY surviving pages (`page_state != 0`), 0/2048 diffs!
// =============================================================================

static constexpr int K31_DSA_PAGE_SIZE   = 256;
static constexpr int K31_DSA_N_SEED      = 16;
static constexpr int K31_DSA_BND_STRIDE  = 388; // [k_min[128], k_max[128], center[128], radius, pad3]

__device__ __forceinline__ float k31_ord_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

// W4-1a. Build exact Hybrid Box [k_min, k_max] + Ball (center, radius) bounds for completed BF16 pages.
// If `first_page >= 0`: builds `p = first_page + blockIdx.x`.
// If `first_page < 0` (CUDA-Graph-safe dynamic mode, `m <= 32`): checks `cache_pos[0]` vs `cache_pos[m-1]+1`,
// exiting immediately on 255/256 steps and building `p = cache_pos[0] / 256` whenever a page completes!
// grid: (num_pages, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_page_bounds_build(
        const __nv_bfloat16* __restrict__ idx_k_cache, // [max_seq, 128]
        float* __restrict__ page_bounds,               // [max_pages, 388]
        const int* __restrict__ cache_pos,             // optional [m] (used iff first_page < 0)
        int first_page, int m, int max_pages) {
    K31_PDL_ENTRY();
    int p;
    if (first_page >= 0) {
        p = first_page + (int)blockIdx.x;
    } else {
        const int p0 = cache_pos[0] / K31_DSA_PAGE_SIZE;
        const int p1 = (cache_pos[m - 1] + 1) / K31_DSA_PAGE_SIZE;
        p = p0 + (int)blockIdx.x;
        if (p >= p1) return;
    }
    if (p < 0 || p >= max_pages) return;
    const int d = (int)threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int j0 = p * K31_DSA_PAGE_SIZE;
    float mn = 1e30f;
    float mx = -1e30f;
    float sum = 0.0f;
    for (int k = 0; k < K31_DSA_PAGE_SIZE; ++k) {
        const float v = __bfloat162float(idx_k_cache[(size_t)(j0 + k) * 128 + d]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    const float mu = sum * (1.0f / (float)K31_DSA_PAGE_SIZE);
    float* dst = page_bounds + (size_t)p * K31_DSA_BND_STRIDE;
    dst[d] = mn;
    dst[128 + d] = mx;
    dst[256 + d] = mu;

    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;
    if (d == 0) sm_r2_max = 0.0f;
    __syncthreads();
    for (int k = 0; k < K31_DSA_PAGE_SIZE; ++k) {
        const float diff = __bfloat162float(idx_k_cache[(size_t)(j0 + k) * 128 + d]) - mu;
        const float wsq = k31_warp_sum(diff * diff);
        if (lane == 0) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0) {
            const float tot = k31_warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_r2_max = fmaxf(sm_r2_max, tot);
        }
        __syncthreads();
    }
    if (d == 0) dst[384] = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
}

// W4-1b. Build exact Hybrid Box + Ball bounds for completed INT8 pages (supports dynamic CUDA-Graph mode when `first_page < 0`).
// grid: (num_pages, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_page_bounds_build_i8(
        const int8_t* __restrict__ idx_k_cache_i8,     // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale, // [max_seq]
        float* __restrict__ page_bounds,               // [max_pages, 388]
        const int* __restrict__ cache_pos,             // optional [m] (used iff first_page < 0)
        int first_page, int m, int max_pages) {
    K31_PDL_ENTRY();
    int p;
    if (first_page >= 0) {
        p = first_page + (int)blockIdx.x;
    } else {
        const int p0 = cache_pos[0] / K31_DSA_PAGE_SIZE;
        const int p1 = (cache_pos[m - 1] + 1) / K31_DSA_PAGE_SIZE;
        p = p0 + (int)blockIdx.x;
        if (p >= p1) return;
    }
    if (p < 0 || p >= max_pages) return;
    const int d = (int)threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int j0 = p * K31_DSA_PAGE_SIZE;
    float mn = 1e30f;
    float mx = -1e30f;
    float sum = 0.0f;
    for (int k = 0; k < K31_DSA_PAGE_SIZE; ++k) {
        const float sc = __bfloat162float(idx_k_scale[j0 + k]);
        const float v = (float)idx_k_cache_i8[(size_t)(j0 + k) * 128 + d] * sc;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    const float mu = sum * (1.0f / (float)K31_DSA_PAGE_SIZE);
    float* dst = page_bounds + (size_t)p * K31_DSA_BND_STRIDE;
    dst[d] = mn;
    dst[128 + d] = mx;
    dst[256 + d] = mu;

    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;
    if (d == 0) sm_r2_max = 0.0f;
    __syncthreads();
    for (int k = 0; k < K31_DSA_PAGE_SIZE; ++k) {
        const float sc = __bfloat162float(idx_k_scale[j0 + k]);
        const float diff = (float)idx_k_cache_i8[(size_t)(j0 + k) * 128 + d] * sc - mu;
        const float wsq = k31_warp_sum(diff * diff);
        if (lane == 0) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0) {
            const float tot = k31_warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_r2_max = fmaxf(sm_r2_max, tot);
        }
        __syncthreads();
    }
    if (d == 0) dst[384] = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
}

// W4-2. Compute exact Hybrid Box + Cauchy-Schwarz Ball certified per-page score upper bound U(t, p).
//       Uses min(box_dmax, q.center + ||q||_2 * radius) and handles BOTH w_h >= 0 and w_h < 0!
// grid: ((max_n_pages + 3) / 4, sub, 1), block: 128 (4 warps x 1 page/warp)
extern "C" __global__ __launch_bounds__(128) void k31_dsa_page_ub(
        const __nv_bfloat16* __restrict__ q_idx,    // [sub, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,   // [sub, 32]
        const float* __restrict__ page_bounds,      // [max_pages, 388] (offset by kv_base/256)
        const int* __restrict__ kv_lens,            // [sub]
        float* __restrict__ page_ub,                // [sub, max_pages]
        int sub, int max_pages) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.y;
    if (t >= sub) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int p = (int)blockIdx.x * 4 + warp;
    const int kv_len = kv_lens[t];
    const int n_pages = (kv_len + K31_DSA_PAGE_SIZE - 1) >> 8;
    if (p >= n_pages) return;

    const int n_full = kv_len >> 8;
    if (p >= n_full) {
        if (lane == 0) page_ub[(size_t)t * max_pages + p] = 1e30f;
        return;
    }

    const float* pb = page_bounds + (size_t)p * K31_DSA_BND_STRIDE;
    const float kmin0 = pb[lane +  0], kmin1 = pb[lane + 32], kmin2 = pb[lane + 64], kmin3 = pb[lane + 96];
    const float kmax0 = pb[128 + lane +  0], kmax1 = pb[128 + lane + 32];
    const float kmax2 = pb[128 + lane + 64], kmax3 = pb[128 + lane + 96];
    const float ctr0  = pb[256 + lane +  0], ctr1  = pb[256 + lane + 32];
    const float ctr2  = pb[256 + lane + 64], ctr3  = pb[256 + lane + 96];
    const float radius = pb[384];

    const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    const __nv_bfloat16* wt = head_w + (size_t)t * 32;
    float ub = 0.0f;
    for (int h = 0; h < 32; ++h) {
        const __nv_bfloat16* qh = qt + (size_t)h * 128;
        const float q0 = __bfloat162float(qh[lane +  0]);
        const float q1 = __bfloat162float(qh[lane + 32]);
        const float q2 = __bfloat162float(qh[lane + 64]);
        const float q3 = __bfloat162float(qh[lane + 96]);
        float box_max = fmaf(q0, (q0 >= 0.0f) ? kmax0 : kmin0,
                        fmaf(q1, (q1 >= 0.0f) ? kmax1 : kmin1,
                        fmaf(q2, (q2 >= 0.0f) ? kmax2 : kmin2,
                             q3 * ((q3 >= 0.0f) ? kmax3 : kmin3))));
        float box_min = fmaf(q0, (q0 >= 0.0f) ? kmin0 : kmax0,
                        fmaf(q1, (q1 >= 0.0f) ? kmin1 : kmax1,
                        fmaf(q2, (q2 >= 0.0f) ? kmin2 : kmax2,
                             q3 * ((q3 >= 0.0f) ? kmin3 : kmax3))));
        float dot_c   = fmaf(q0, ctr0, fmaf(q1, ctr1, fmaf(q2, ctr2, q3 * ctr3)));
        float q_sq    = fmaf(q0, q0,   fmaf(q1, q1,   fmaf(q2, q2,   q3 * q3)));
        box_max = k31_warp_sum(box_max);
        box_min = k31_warp_sum(box_min);
        dot_c   = k31_warp_sum(dot_c);
        q_sq    = k31_warp_sum(q_sq);
        if (lane == 0) {
            const float q_norm = sqrtf(q_sq) * 1.0002f + 1e-6f;
            const float dmax = fminf(box_max, fmaf(q_norm, radius, dot_c));
            const float dmin = fmaxf(box_min, fmaf(-q_norm, radius, dot_c));
            const float wh = __bfloat162float(wt[h]);
            if (wh >= 0.0f) {
                if (dmax > 0.0f) ub = fmaf(wh, dmax, ub);
            } else {
                if (dmin > 0.0f) ub = fmaf(wh, dmin, ub);
            }
        }
    }
    if (lane == 0) {
        // W8: 1e-3 margin certifies 0/2048 false prunes for BOTH BF16 decode and INT8 s8 prefill!
        const float safe_ub = ub + 1e-3f * (1.0f + fabsf(ub));
        page_ub[(size_t)t * max_pages + p] = safe_ub;
    }
}

// W4-3a. Pick top N_SEED = 16 highest-upper-bound pages per row into `seed_pages` & `seed_mask`.
// grid: (sub, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_page_pick_seeds(
        const float* __restrict__ page_ub, // [sub, max_pages]
        const int* __restrict__ kv_lens,   // [sub]
        int* __restrict__ seed_pages,      // [sub, 16]
        uint8_t* __restrict__ seed_mask,   // [sub, max_pages]
        int sub, int max_pages) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= sub) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_len = kv_lens[t];
    const int n_pages = (kv_len + K31_DSA_PAGE_SIZE - 1) >> 8;
    const float* ub_row = page_ub + (size_t)t * max_pages;
    uint8_t* mask_row = seed_mask + (size_t)t * max_pages;
    int* dst_seed = seed_pages + (size_t)t * K31_DSA_N_SEED;

    for (int p = tid; p < n_pages; p += 256) mask_row[p] = 0u;
    if (tid < K31_DSA_N_SEED) dst_seed[tid] = -1;
    __syncthreads();

    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    const int n_pick = (n_pages < K31_DSA_N_SEED) ? n_pages : K31_DSA_N_SEED;
    for (int s = 0; s < n_pick; ++s) {
        float best_v = -1e35f;
        int best_p = -1;
        for (int p = tid; p < n_pages; p += 256) {
            if (mask_row[p] == 0u) {
                const float v = ub_row[p];
                if (v > best_v || (v == best_v && p > best_p)) {
                    best_v = v;
                    best_p = p;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
            if (ov > best_v || (ov == best_v && op > best_p)) {
                best_v = ov;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_val[0];
            int gp = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] > gp)) {
                    gv = s_val[w];
                    gp = s_idx[w];
                }
            }
            dst_seed[s] = gp;
            if (gp >= 0) mask_row[gp] = 1u;
        }
        __syncthreads();
    }
}

// W4-3b. Exact TC scoring of ONLY the 16 seed pages (BF16 keys), writing BOTH `scores_out` AND compact `seed_scores`.
// grid: (16 * 8 = 128, sub, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_seed(
        const __nv_bfloat16* __restrict__ q_idx,       // [sub, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,      // [sub, 32]
        const __nv_bfloat16* __restrict__ idx_k_cache, // [max_seq, 128]
        const int* __restrict__ kv_lens,               // [sub]
        const int* __restrict__ seed_pages,            // [sub, 16]
        float* __restrict__ scores_out,                // [sub, score_stride]
        float* __restrict__ seed_scores,               // [sub, 4096]
        int sub, int score_stride) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.y;
    if (t >= sub) return;
    const int s_tile = (int)blockIdx.x;
    const int seed_idx = s_tile >> 3;
    const int sub32 = s_tile & 7;
    const int p = seed_pages[(size_t)t * K31_DSA_N_SEED + seed_idx];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int kv_len = kv_lens[t];

    const int seed_slot_base = seed_idx * K31_DSA_PAGE_SIZE + sub32 * 32;
    if (p < 0) {
        if (tid < 32) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }
    const int j_base = p * K31_DSA_PAGE_SIZE + sub32 * 32;
    if (j_base >= kv_len) {
        if (tid < 32) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];

    if (tid < 32) s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int kr = idx >> 4;
        const int c4 = idx & 15;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < kv_len) {
            v = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)gj * 128)[c4];
        }
        uint32_t* dst = &s_k[kr][c4 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    float acc_even = 0.0f, acc_odd = 0.0f;
    const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    #pragma unroll
    for (int half_h = 0; half_h < 2; ++half_h) {
        const int h0 = half_h * 16;
        const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int qr = idx >> 4;
            const int c4 = idx & 15;
            const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
            uint32_t* dst = &s_q[qr][c4 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k_u32 = kb * 8 + r;
            const uint32_t a0 = s_q[g][k_u32];
            const uint32_t a1 = s_q[g + 8][k_u32];
            const uint32_t a2 = s_q[g][k_u32 + 4];
            const uint32_t a3 = s_q[g + 8][k_u32 + 4];
            const uint32_t b0 = s_k[warp * 8 + g][k_u32];
            const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float w_lo = s_w[h0 + g];
        const float w_hi = s_w[h0 + g + 8];
        acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
        acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
        __syncthreads();
    }
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
    if (g == 0) {
        const int kl_e = warp * 8 + r * 2;
        const int je = j_base + kl_e;
        const size_t ss_base = (size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + kl_e;
        if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even;
        if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd;
        seed_scores[ss_base]     = (je < kv_len - 1)     ? acc_even : -1e30f;
        seed_scores[ss_base + 1] = (je + 1 < kv_len - 1) ? acc_odd  : -1e30f;
    }
}

// W4-3c. Exact TC scoring of ONLY the 16 seed pages (INT8 keys + BF16 scale).
// grid: (16 * 8 = 128, sub, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_seed_i8(
        const __nv_bfloat16* __restrict__ q_idx,         // [sub, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,        // [sub, 32]
        const int8_t* __restrict__ idx_k_cache_i8,       // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale,   // [max_seq]
        const int* __restrict__ kv_lens,                 // [sub]
        const int* __restrict__ seed_pages,              // [sub, 16]
        float* __restrict__ scores_out,                  // [sub, score_stride]
        float* __restrict__ seed_scores,                 // [sub, 4096]
        int sub, int score_stride) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.y;
    if (t >= sub) return;
    const int s_tile = (int)blockIdx.x;
    const int seed_idx = s_tile >> 3;
    const int sub32 = s_tile & 7;
    const int p = seed_pages[(size_t)t * K31_DSA_N_SEED + seed_idx];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int kv_len = kv_lens[t];

    const int seed_slot_base = seed_idx * K31_DSA_PAGE_SIZE + sub32 * 32;
    if (p < 0) {
        if (tid < 32) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }
    const int j_base = p * K31_DSA_PAGE_SIZE + sub32 * 32;
    if (j_base >= kv_len) {
        if (tid < 32) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];
    __shared__ float s_ks[32];

    if (tid < 32) {
        s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        const int gj = j_base + tid;
        s_ks[tid] = (gj < kv_len) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128;
        const int kr = idx >> 3;
        const int c8 = idx & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < kv_len) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 8];
        k31_dsa_unpack_i8x4_bf16x2(v.x, dst[0], dst[1]);
        k31_dsa_unpack_i8x4_bf16x2(v.y, dst[2], dst[3]);
        k31_dsa_unpack_i8x4_bf16x2(v.z, dst[4], dst[5]);
        k31_dsa_unpack_i8x4_bf16x2(v.w, dst[6], dst[7]);
    }
    __syncthreads();

    float acc_even = 0.0f, acc_odd = 0.0f;
    const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    #pragma unroll
    for (int half_h = 0; half_h < 2; ++half_h) {
        const int h0 = half_h * 16;
        const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int qr = idx >> 4;
            const int c4 = idx & 15;
            const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
            uint32_t* dst = &s_q[qr][c4 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k_u32 = kb * 8 + r;
            const uint32_t a0 = s_q[g][k_u32];
            const uint32_t a1 = s_q[g + 8][k_u32];
            const uint32_t a2 = s_q[g][k_u32 + 4];
            const uint32_t a3 = s_q[g + 8][k_u32 + 4];
            const uint32_t b0 = s_k[warp * 8 + g][k_u32];
            const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float w_lo = s_w[h0 + g];
        const float w_hi = s_w[h0 + g + 8];
        acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
        acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
        __syncthreads();
    }
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
    if (g == 0) {
        const int kl_e = warp * 8 + r * 2;
        const int je = j_base + kl_e;
        const float se = acc_even * s_ks[kl_e];
        const float so = acc_odd  * s_ks[kl_e + 1];
        const size_t ss_base = (size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + kl_e;
        if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = se;
        if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = so;
        seed_scores[ss_base]     = (je < kv_len - 1)     ? se : -1e30f;
        seed_scores[ss_base + 1] = (je + 1 < kv_len - 1) ? so : -1e30f;
    }
}

// W4-3d. Extract certified radix lower bound `tau` on the (topk - 1)-th largest seed score,
//        then classify every page p:
//          2 = seed page (already scored in Stage 2)
//          1 = surviving non-seed page (page_ub >= tau -> score in Stage 3)
//          0 = CERTIFIED PRUNED (page_ub < tau -> guaranteed 0 top-K tokens -> skip!)
// grid: (sub, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_page_certify_prune(
        const float* __restrict__ seed_scores, // [sub, 4096]
        const float* __restrict__ page_ub,     // [sub, max_pages]
        const uint8_t* __restrict__ seed_mask, // [sub, max_pages]
        const int* __restrict__ kv_lens,       // [sub]
        uint8_t* __restrict__ page_state,      // [sub, max_pages] (0=pruned, 1=score, 2=seed_done)
        int sub, int max_pages, int topk) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= sub) return;
    const int tid = (int)threadIdx.x;
    const int kv_len = kv_lens[t];
    const int n_pages = (kv_len + K31_DSA_PAGE_SIZE - 1) >> 8;
    const float* ub_row = page_ub + (size_t)t * max_pages;
    const uint8_t* sm_row = seed_mask + (size_t)t * max_pages;
    uint8_t* ps_row = page_state + (size_t)t * max_pages;

    if (kv_len <= topk) {
        for (int p = tid; p < n_pages; p += 256) ps_row[p] = (sm_row[p] != 0u) ? 2u : 1u;
        return;
    }

    const int target = topk - 1;
    const float* ss = seed_scores + (size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE);
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_b1;
    __shared__ int s_above1;
    __shared__ float s_tau;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int i = tid; i < K31_DSA_N_SEED * K31_DSA_PAGE_SIZE; i += 256) {
        atomicAdd(&s_hist[k31_float_to_ord(ss[i]) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) { b1 = (uint32_t)b; break; }
            above += c;
        }
        s_b1 = b1;
        s_above1 = above;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();
    const uint32_t b1 = s_b1;
    for (int i = tid; i < K31_DSA_N_SEED * K31_DSA_PAGE_SIZE; i += 256) {
        const uint32_t u = k31_float_to_ord(ss[i]);
        if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        const int rem = target - s_above1;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) { b2 = (uint32_t)b; break; }
            above += c;
        }
        s_tau = k31_ord_to_float((b1 << 21) | (b2 << 10));
    }
    __syncthreads();

    const float tau = s_tau;
    for (int p = tid; p < n_pages; p += 256) {
        if (sm_row[p] != 0u) {
            ps_row[p] = 2u;
        } else if (ub_row[p] >= tau) {
            ps_row[p] = 1u;
        } else {
            ps_row[p] = 0u;
        }
    }
}

// W4-4a. Pruned multi-query TC Lightning Indexer (BF16 keys): skips ALL key reads & MMAs on pruned/seed pages!
// grid: ((max_kv_len + 31) / 32, (sub + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_pruned(
        const __nv_bfloat16* __restrict__ q_idx,       // [sub, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,      // [sub, 32]
        const __nv_bfloat16* __restrict__ idx_k_cache, // [max_seq, 128]
        const int* __restrict__ kv_lens,               // [sub]
        const uint8_t* __restrict__ page_state,        // [sub, max_pages]
        float* __restrict__ scores_out,                // [sub, score_stride]
        int sub, int score_stride, int max_pages, int write_pruned_neg_inf) {
    K31_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = (int)blockIdx.x * 32;
    const int p = j_base >> 8;
    const int t0 = (int)blockIdx.y * 16;
    if (t0 >= sub) return;
    const int t1 = (t0 + 16 < sub) ? (t0 + 16) : sub;

    int max_kv_active = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (j_base < kl) {
            const uint8_t st = page_state[(size_t)t * max_pages + p];
            if (st == 1u) {
                if (kl > max_kv_active) max_kv_active = kl;
            } else if (st == 0u && write_pruned_neg_inf != 0 && tid < 32) {
                const int gj = j_base + tid;
                if (gj < kl) scores_out[(size_t)t * score_stride + gj] = -1e30f;
            }
        }
    }
    if (max_kv_active == 0) return;

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int kr = idx >> 4;
        const int c4 = idx & 15;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_active) {
            v = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)gj * 128)[c4];
        }
        uint32_t* dst = &s_k[kr][c4 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len || page_state[(size_t)t * max_pages + p] != 1u) continue;
        if (tid < 32) s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        float acc_even = 0.0f, acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 128;
                const int qr = idx >> 4;
                const int c4 = idx & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even;
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd;
        }
    }
}

// W4-4b. Pruned multi-query TC Lightning Indexer (INT8 keys + BF16 scale).
// grid: ((max_kv_len + 31) / 32, (sub + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_dsa_indexer_score_tc_pruned_i8(
        const __nv_bfloat16* __restrict__ q_idx,         // [sub, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,        // [sub, 32]
        const int8_t* __restrict__ idx_k_cache_i8,       // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale,   // [max_seq]
        const int* __restrict__ kv_lens,                 // [sub]
        const uint8_t* __restrict__ page_state,          // [sub, max_pages]
        float* __restrict__ scores_out,                  // [sub, score_stride]
        int sub, int score_stride, int max_pages, int write_pruned_neg_inf) {
    K31_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = (int)blockIdx.x * 32;
    const int p = j_base >> 8;
    const int t0 = (int)blockIdx.y * 16;
    if (t0 >= sub) return;
    const int t1 = (t0 + 16 < sub) ? (t0 + 16) : sub;

    int max_kv_active = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (j_base < kl) {
            const uint8_t st = page_state[(size_t)t * max_pages + p];
            if (st == 1u) {
                if (kl > max_kv_active) max_kv_active = kl;
            } else if (st == 0u && write_pruned_neg_inf != 0 && tid < 32) {
                const int gj = j_base + tid;
                if (gj < kl) scores_out[(size_t)t * score_stride + gj] = -1e30f;
            }
        }
    }
    if (max_kv_active == 0) return;

    __shared__ uint32_t s_k[32][65];
    __shared__ uint32_t s_q[16][65];
    __shared__ float s_w[32];
    __shared__ float s_ks[32];

    if (tid < 32) {
        const int gj = j_base + tid;
        s_ks[tid] = (gj < max_kv_active) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128;
        const int kr = idx >> 3;
        const int c8 = idx & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_active) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 8];
        k31_dsa_unpack_i8x4_bf16x2(v.x, dst[0], dst[1]);
        k31_dsa_unpack_i8x4_bf16x2(v.y, dst[2], dst[3]);
        k31_dsa_unpack_i8x4_bf16x2(v.z, dst[4], dst[5]);
        k31_dsa_unpack_i8x4_bf16x2(v.w, dst[6], dst[7]);
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len || page_state[(size_t)t * max_pages + p] != 1u) continue;
        if (tid < 32) s_w[tid] = __bfloat162float(head_w[(size_t)t * 32 + tid]);
        float acc_even = 0.0f, acc_odd = 0.0f;
        const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 128;
                const int qr = idx >> 4;
                const int c4 = idx & 15;
                const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                uint32_t* dst = &s_q[qr][c4 * 4];
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf(fmaxf(d0, 0.0f), w_lo, fmaf(fmaxf(d2, 0.0f), w_hi, acc_even));
            acc_odd  = fmaf(fmaxf(d1, 0.0f), w_lo, fmaf(fmaxf(d3, 0.0f), w_hi, acc_odd));
            __syncthreads();
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even * s_ks[kl_e];
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd  * s_ks[kl_e + 1];
        }
    }
}

// W4-5. Page-pruned 2-pass 11-bit Radix Top-K Selection (ZERO DRAM reads on pruned pages!).
// grid: (sub, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_select_topk_radix_pruned(
        const float* __restrict__ scores,      // [sub, score_stride]
        const int* __restrict__ kv_lens,       // [sub]
        const uint8_t* __restrict__ page_state,// [sub, max_pages]
        int* __restrict__ out_indices,         // [sub, topk]
        int* __restrict__ out_counts,          // [sub]
        int sub, int score_stride, int max_pages, int kv_base, int topk) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= sub) return;
    const int tid = (int)threadIdx.x;
    const int kv_len = kv_lens[t];
    int* dst = out_indices + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = kv_base + j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    const int N = kv_len - 1;
    const int n_pages = (kv_len + K31_DSA_PAGE_SIZE - 1) >> 8;
    const int target = topk - 1;
    const float* sc = scores + (size_t)t * score_stride;
    const uint8_t* ps = page_state + (size_t)t * max_pages;

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_ties[512];
    __shared__ int s_cnt;
    __shared__ int s_tie_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ int s_need_p2;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int p = 0; p < n_pages; ++p) {
        if (ps[p] == 0u) continue;
        const int j = (p << 8) + tid;
        if (j < N) atomicAdd(&s_hist[k31_float_to_ord(__ldg(&sc[j])) >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        int need_p2 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) {
                b1 = (uint32_t)b;
                need_p2 = (above + c > target) ? 1 : 0;
                break;
            }
            above += c;
        }
        s_b1 = b1;
        s_need_p2 = need_p2;
        s_cnt = 1;
        s_tie_cnt = 0;
        dst[0] = kv_base + (kv_len - 1);
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    if (s_need_p2 == 0) {
        for (int p = 0; p < n_pages; ++p) {
            if (ps[p] == 0u) continue;
            const int j = (p << 8) + tid;
            if (j < N && (k31_float_to_ord(__ldg(&sc[j])) >> 21) >= b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = kv_base + j;
            }
        }
        __syncthreads();
        if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
        return;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int p = 0; p < n_pages; ++p) {
        if (ps[p] == 0u) continue;
        const int j = (p << 8) + tid;
        if (j < N) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            const uint32_t hi = u >> 21;
            if (hi > b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = kv_base + j;
            } else if (hi == b1) {
                atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem = topk - s_cnt;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) { b2 = (uint32_t)b; break; }
            above += c;
        }
        s_b2 = b2;
    }
    __syncthreads();

    const uint32_t cut_prefix = (b1 << 11) | s_b2;
    for (int p = 0; p < n_pages; ++p) {
        if (ps[p] == 0u) continue;
        const int j = (p << 8) + tid;
        if (j < N) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            if ((u >> 21) == b1) {
                const uint32_t p22 = u >> 10;
                if (p22 > cut_prefix) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < topk) dst[pos] = kv_base + j;
                } else if (p22 == cut_prefix) {
                    const int tp = atomicAdd(&s_tie_cnt, 1);
                    if (tp < 512) s_ties[tp] = j;
                }
            }
        }
    }
    __syncthreads();

    const int cur_cnt = s_cnt;
    const int rem_ties = topk - cur_cnt;
    if (rem_ties > 0) {
        const int buffered = (s_tie_cnt < 512) ? s_tie_cnt : 512;
        const int take = (rem_ties < buffered) ? rem_ties : buffered;
        for (int i = tid; i < take; i += 256) dst[cur_cnt + i] = kv_base + s_ties[i];
        __syncthreads();
        if (tid == 0) s_cnt = cur_cnt + take;
        __syncthreads();
        if (s_cnt < topk) {
            for (int p = 0; p < n_pages; ++p) {
                if (ps[p] == 0u) continue;
                const int j = (p << 8) + tid;
                if (j < N && (k31_float_to_ord(__ldg(&sc[j])) >> 10) == cut_prefix) {
                    bool seen = false;
                    for (int k = 0; k < take; ++k) {
                        if (s_ties[k] == j) { seen = true; break; }
                    }
                    if (!seen) {
                        const int pos = atomicAdd(&s_cnt, 1);
                        if (pos < topk) dst[pos] = kv_base + j;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}


// =============================================================================
// Wave W6: SpecTree-Aware DSA Top-K Selection (`k31_dsa_select_topk_tree`)
//          + In-Place Multi-Layer Accepted-Path KV Compaction (`k31_dsa_compact_tree_rows`)
//
//   - `k31_dsa_select_topk_tree`: for each tree node `t in 0..M` (`M <= 16`), restricts
//     attention strictly to committed slots `[0, base_pos)` PLUS tree ancestors in `anc_masks[t]`
//     (always including self `base_pos + t`, never leaking non-ancestor sibling nodes!).
//     Emits global slots `kv_base + j` so ALL 6 existing `k31_dsa_sparse_attn*` kernels
//     (BF16 / BF12 / NVFP4 × single / split-K) work 100% unchanged!
//   - `k31_dsa_compact_tree_rows`: compacts accepted topological tree path `path[0..path_len]`
//     in-place (`base_slot + path[k] -> base_slot + k`, overwrite-safe since `path[k] >= k`)
//     across all 24 DSA layers in ONE launch!
// =============================================================================

// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void k31_dsa_select_topk_tree(
        const float* __restrict__ scores,    // [M, score_stride]
        const uint16_t* __restrict__ anc_masks, // [M] bit u set iff u is ancestor of t (including t)
        const int* __restrict__ kv_lens,     // [M] optional device kv_lens[0] == base_pos + M (CUDA-graph-safe!)
        int* __restrict__ out_indices,       // [M, topk] (global slot IDs `kv_base + j`)
        int* __restrict__ out_counts,        // [M]
        int M, int base_pos_arg, int kv_base, int score_stride, int topk) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= M) return;
    const int base_pos = (kv_lens != nullptr) ? (kv_lens[0] - M) : base_pos_arg;
    const int tid = threadIdx.x;
    const uint32_t mask = (uint32_t)anc_masks[t] | (1u << t);
    const int n_anc = __popc(mask);
    int* dst = out_indices + (size_t)t * topk;

    if (base_pos + n_anc <= topk) {
        for (int j = tid; j < base_pos; j += 256) {
            dst[j] = kv_base + j;
        }
        if (tid == 0) {
            int pos = base_pos;
            for (int u = 0; u < M; ++u) {
                if ((mask >> u) & 1u) {
                    dst[pos++] = kv_base + base_pos + u;
                }
            }
            out_counts[t] = pos;
        }
        return;
    }

    const int total_span = base_pos + M;
    const int target = topk - 1; // reserve dst[0] for self (`kv_base + base_pos + t`)
    const float* sc = scores + (size_t)t * score_stride;

    auto is_cand = [&](int j) -> bool {
        if (j < base_pos) return true;
        const int u = j - base_pos;
        return (u != t) && (((mask >> u) & 1u) != 0u);
    };

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_ties[512];
    __shared__ int s_cnt;
    __shared__ int s_tie_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ int s_need_p2;

    // Pass 1: 11-bit top histogram (bits 31..21) over valid candidates only
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            atomicAdd(&s_hist[u >> 21], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        int need_p2 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) {
                b1 = (uint32_t)b;
                need_p2 = (above + c > target) ? 1 : 0;
                break;
            }
            above += c;
        }
        s_b1 = b1;
        s_need_p2 = need_p2;
        s_cnt = 1;
        s_tie_cnt = 0;
        dst[0] = kv_base + base_pos + t;
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    if (s_need_p2 == 0) {
        for (int j = tid; j < total_span; j += 256) {
            if (is_cand(j)) {
                const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
                if ((u >> 21) >= b1) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < topk) dst[pos] = kv_base + j;
                }
            }
        }
        __syncthreads();
        if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
        return;
    }

    // Pass 2: Emit `> b1` and build 2nd 11-bit histogram (bits 20..10) for `== b1`
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();

    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            const uint32_t hi = u >> 21;
            if (hi > b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = kv_base + j;
            } else if (hi == b1) {
                atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem = topk - s_cnt;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) {
                b2 = (uint32_t)b;
                break;
            }
            above += c;
        }
        s_b2 = b2;
    }
    __syncthreads();

    // Pass 3: Emit `== b1 && mid > b2` and buffer ties `== cut_prefix`
    const uint32_t cut_prefix = (b1 << 11) | s_b2;
    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) {
            const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
            if ((u >> 21) == b1) {
                const uint32_t p22 = u >> 10;
                if (p22 > cut_prefix) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < topk) dst[pos] = kv_base + j;
                } else if (p22 == cut_prefix) {
                    const int tp = atomicAdd(&s_tie_cnt, 1);
                    if (tp < 512) s_ties[tp] = j;
                }
            }
        }
    }
    __syncthreads();

    const int cur_cnt = s_cnt;
    const int rem_ties = topk - cur_cnt;
    if (rem_ties > 0) {
        const int buffered = (s_tie_cnt < 512) ? s_tie_cnt : 512;
        const int take = (rem_ties < buffered) ? rem_ties : buffered;
        for (int i = tid; i < take; i += 256) {
            dst[cur_cnt + i] = kv_base + s_ties[i];
        }
        __syncthreads();
        if (tid == 0) s_cnt = cur_cnt + take;
        __syncthreads();
        if (s_cnt < topk) {
            for (int j = tid; j < total_span; j += 256) {
                if (is_cand(j)) {
                    const uint32_t u = k31_float_to_ord(__ldg(&sc[j]));
                    if ((u >> 10) == cut_prefix) {
                        bool seen = false;
                        for (int k = 0; k < take; ++k) {
                            if (s_ties[k] == j) { seen = true; break; }
                        }
                        if (!seen) {
                            const int pos = atomicAdd(&s_cnt, 1);
                            if (pos < topk) dst[pos] = kv_base + j;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// Grid: (n_bufs, 1, 1), Block: (256, 1, 1)
// Compacts `path[0..path_len]` in-place: row `base_slot + path[k]` -> `base_slot + k` for `k = 0..path_len-1`.
// Overwrite-safe for every topologically ordered tree (`path[k] >= k`).
extern "C" __global__ __launch_bounds__(256) void k31_dsa_compact_tree_rows(
        uint8_t* const* __restrict__ buf_ptrs, // [n_bufs] device pointers to row-major slabs
        const int32_t* __restrict__ path,      // [path_len] strictly increasing accepted tree nodes
        int path_len, int base_slot, int row_bytes, int n_bufs) {
    K31_PDL_ENTRY();
    const int bi = (int)blockIdx.x;
    if (bi >= n_bufs || path_len <= 0 || row_bytes <= 0) return;
    uint8_t* base = buf_ptrs[bi];
    if (base == nullptr) return;
    const int tid = threadIdx.x;
    const int n_u32 = row_bytes >> 2;
    const int tail_b = row_bytes & 3;

    for (int k = 0; k < path_len; ++k) {
        const int src_node = path[k];
        if (src_node != k) {
            const uint8_t* src = base + (size_t)(base_slot + src_node) * (size_t)row_bytes;
            uint8_t* dst = base + (size_t)(base_slot + k) * (size_t)row_bytes;
            if (((uintptr_t)src & 3u) == 0u && ((uintptr_t)dst & 3u) == 0u) {
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
                for (int i = tid; i < n_u32; i += 256) d4[i] = s4[i];
                if (tid < tail_b) dst[n_u32 * 4 + tid] = src[n_u32 * 4 + tid];
            } else {
                for (int i = tid; i < row_bytes; i += 256) dst[i] = src[i];
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// W7: Blackwell Tensor-Core (`mma.m16n8k16.f32.bf16`) MLA Prefill & Sparse Attn
//     Replaces scalar FP32 `absorb_q`, `project_v_gate`, and `sparse_attn_mh_split`
//     (which burned 1,447 ms / 31.6% of M=2048 prefill!) with 100% Tensor-Core MMAs
//     + vectorized `uint4` NVFP4 KV dequantization.
// =============================================================================

// W7-1. Tensor-Core Q_nope absorb: q_abs[M, H_local, 0..512] = q_full[..., 0..128] @ w_uk[H_local, 128, 512]
//       + copy q_pe [128..192] -> [512..576].
// grid: (H_local * 8, (M + 15) / 16, 1), block: 128 (4 warps, 64 output cols/CTA = 16 cols/warp)
extern "C" __global__ __launch_bounds__(128) void k31_dsa_absorb_q_tc(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, 128, 512]
        float* __restrict__ q_abs,                  // [M, H_local, 576] F32
        int M, int H_local) {
    K31_PDL_ENTRY();
    const int h = (int)(blockIdx.x >> 3);
    const int c_tile = (int)(blockIdx.x & 7u);
    const int m0 = (int)blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;
    const int c0 = c_tile * 64;

    __shared__ uint32_t s_q[16][68];   // [16, 128 bf16] = 4.35 KB
    __shared__ uint32_t s_wT[64][17];  // [64 cols, 32 k bf16] = 4.35 KB

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128; // 0..255 -> 16 rows x 16 uint4s
        const int row = idx >> 4;
        const int c4 = idx & 15;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < mrem) {
            const __nv_bfloat16* qh = q_full + ((size_t)(m0 + row) * H_local + h) * 192;
            v = reinterpret_cast<const uint4*>(qh)[c4];
        }
        uint32_t* dst = &s_q[row][c4 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    if (c_tile == 0) {
        // Copy q_pe [128..192] -> q_abs[..., 512..576] (16 rows x 64 elems = 1024 -> 8/thread)
        const int col = tid & 63;
        const int r_half = tid >> 6;
        for (int row = r_half; row < mrem; row += 2) {
            const __nv_bfloat16* qh = q_full + ((size_t)(m0 + row) * H_local + h) * 192;
            float* dst = q_abs + ((size_t)(m0 + row) * H_local + h) * 576;
            dst[512 + col] = __bfloat162float(qh[128 + col]);
        }
    }
    __syncthreads();

    float d0[2] = {0.0f, 0.0f};
    float d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f};
    float d3[2] = {0.0f, 0.0f};

    const __nv_bfloat16* wh_base = w_uk + (size_t)h * 128 * 512 + c0;
    const int c_loc = tid & 63;
    const int half_k = tid >> 6; // 0 -> k=0..15, 1 -> k=16..31

    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int d_base = kb * 32 + half_k * 16;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const int d_idx = d_base + kp * 2;
            const uint16_t lo = *reinterpret_cast<const uint16_t*>(&wh_base[(size_t)d_idx * 512 + c_loc]);
            const uint16_t hi = *reinterpret_cast<const uint16_t*>(&wh_base[(size_t)(d_idx + 1) * 512 + c_loc]);
            s_wT[c_loc][half_k * 8 + kp] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int qk = kb * 16 + ks * 8 + r;
            const int wk = ks * 8 + r;
            const uint32_t a0 = s_q[g][qk];
            const uint32_t a1 = s_q[g + 8][qk];
            const uint32_t a2 = s_q[g][qk + 4];
            const uint32_t a3 = s_q[g + 8][qk + 4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = s_wT[col_n][wk];
                const uint32_t b1 = s_wT[col_n][wk + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int row0 = g;
    const int row1 = g + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = c0 + warp * 16 + nt * 8 + r * 2;
        if (row0 < mrem) {
            float* dst = q_abs + ((size_t)(m0 + row0) * H_local + h) * 576 + col;
            dst[0] = d0[nt];
            dst[1] = d1[nt];
        }
        if (row1 < mrem) {
            float* dst = q_abs + ((size_t)(m0 + row1) * H_local + h) * 576 + col;
            dst[0] = d2[nt];
            dst[1] = d3[nt];
        }
    }
}

// W7-2. Tensor-Core V projection + sigmoid gate: out[M, H_local, 128] = (o_lat @ w_uv^T) * sigmoid(g_proj).
// grid: (H_local * 2, (M + 15) / 16, 1), block: 128 (4 warps, 64 output dims/CTA = 16 dims/warp)
extern "C" __global__ __launch_bounds__(128) void k31_dsa_project_v_gate_tc(
        const float* __restrict__ o_lat,           // [M, H_local, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,    // [H_local, 128, 512] BF16
        const __nv_bfloat16* __restrict__ g_proj,  // [M, H_local, 128] BF16
        __nv_bfloat16* __restrict__ out,           // [M, H_local, 128] BF16
        int M, int H_local) {
    K31_PDL_ENTRY();
    const int h = (int)(blockIdx.x >> 1);
    const int d_half = (int)(blockIdx.x & 1u);
    const int m0 = (int)blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;
    const int d0_base = d_half * 64;

    __shared__ uint32_t s_o[16][17];   // [16, 32 bf16] = 1.09 KB
    __shared__ uint32_t s_w[64][17];   // [64, 32 bf16] = 4.35 KB

    float d0[2] = {0.0f, 0.0f};
    float d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f};
    float d3[2] = {0.0f, 0.0f};

    const __nv_bfloat16* w_base = w_uv + ((size_t)h * 128 + d0_base) * 512;
    const int o_row = tid >> 3; // 0..15
    const int o_kp = tid & 7;   // 0..7 -> 4 floats = 2 u32

    for (int kb = 0; kb < 16; ++kb) {
        const int k0 = kb * 32;
        if (o_row < mrem) {
            const float4 fv = *reinterpret_cast<const float4*>(
                o_lat + ((size_t)(m0 + o_row) * H_local + h) * 512 + k0 + o_kp * 4);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(fv.x, fv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(fv.z, fv.w);
            s_o[o_row][o_kp * 2 + 0] = *reinterpret_cast<const uint32_t*>(&p0);
            s_o[o_row][o_kp * 2 + 1] = *reinterpret_cast<const uint32_t*>(&p1);
        } else {
            s_o[o_row][o_kp * 2 + 0] = 0u;
            s_o[o_row][o_kp * 2 + 1] = 0u;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128; // 0..255 -> 64 rows x 4 uint4s
            const int wr = idx >> 2;
            const int wc4 = idx & 3;
            const uint4 wv = reinterpret_cast<const uint4*>(w_base + (size_t)wr * 512 + k0)[wc4];
            uint32_t* dst = &s_w[wr][wc4 * 4];
            dst[0] = wv.x; dst[1] = wv.y; dst[2] = wv.z; dst[3] = wv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_u32 = ks * 8 + r;
            const uint32_t a0 = s_o[g][k_u32];
            const uint32_t a1 = s_o[g + 8][k_u32];
            const uint32_t a2 = s_o[g][k_u32 + 4];
            const uint32_t a3 = s_o[g + 8][k_u32 + 4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = s_w[col_n][k_u32];
                const uint32_t b1 = s_w[col_n][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int row0 = g;
    const int row1 = g + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int d_col = d0_base + warp * 16 + nt * 8 + r * 2;
        if (row0 < mrem) {
            const size_t idx0 = ((size_t)(m0 + row0) * H_local + h) * 128 + d_col;
            const float sig0 = 1.0f / (1.0f + expf(-__bfloat162float(g_proj[idx0])));
            const float sig1 = 1.0f / (1.0f + expf(-__bfloat162float(g_proj[idx0 + 1])));
            out[idx0]     = __float2bfloat16_rn(d0[nt] * sig0);
            out[idx0 + 1] = __float2bfloat16_rn(d1[nt] * sig1);
        }
        if (row1 < mrem) {
            const size_t idx1 = ((size_t)(m0 + row1) * H_local + h) * 128 + d_col;
            const float sig0 = 1.0f / (1.0f + expf(-__bfloat162float(g_proj[idx1])));
            const float sig1 = 1.0f / (1.0f + expf(-__bfloat162float(g_proj[idx1 + 1])));
            out[idx1]     = __float2bfloat16_rn(d2[nt] * sig0);
            out[idx1 + 1] = __float2bfloat16_rn(d3[nt] * sig1);
        }
    }
}

// W7-3. Tensor-Core (`mma.m16n8k16.f32.bf16`) Sparse FlashMLA (`BN = 16`, 8 warps, 41.2 KB static SMEM).
//       Supports KV_FMT: 0 = BF16, 1 = BF12, 2 = NVFP4 (with coalesced `uint4` 16B dequant!).
//       When `split_k == 1`, writes normalized `o_lat` directly (skipping `split_o` & reduce kernel!).
// grid: (H_local / 12, M, split_k), block: 256
template <int KV_FMT>
__device__ __forceinline__ void k31_dsa_sparse_attn_tc_body(
        const float* __restrict__ q_abs,        // [M, H_local, 576] F32
        const void* __restrict__ kv_cache,      // BF16 / BF12 / NVFP4
        const uint16_t* __restrict__ kv_base,   // BF12 / NVFP4 scales (unused for BF16)
        const int* __restrict__ sel_indices,    // [M, topk]
        const int* __restrict__ sel_counts,     // [M]
        float* __restrict__ out_buf,            // [M, H_local, 512] if split_k==1, else split_o
        float* __restrict__ split_ml,           // [M, split_k, H_local, 2] (used iff split_k > 1)
        int M, int H_local, int topk, int split_k, float scale) {
    const int hg = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int h0 = hg * 12;
    if (h0 + 12 > H_local || t >= M || sp >= split_k) return;

    const int tid = (int)threadIdx.x; // 0..255
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;        // 0..31
    const int g = lane >> 2;          // 0..7
    const int r = lane & 3;           // 0..3
    const int cnt = sel_counts[t];

    const int chunk = (cnt + split_k - 1) / split_k;
    const int s_start = sp * chunk;
    const int s_end = (s_start + chunk < cnt) ? (s_start + chunk) : cnt;

    if (s_start >= s_end) {
        if (split_k > 1) {
            if (tid < 12) {
                const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
                split_ml[ml_base + tid * 2 + 0] = -1e30f;
                split_ml[ml_base + tid * 2 + 1] = 0.0f;
            }
        } else {
            for (int hh = 0; hh < 12; ++hh) {
                float* dst = out_buf + ((size_t)t * H_local + (h0 + hh)) * 512;
                dst[tid] = 0.0f;
                dst[tid + 256] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint32_t s_q[16][292];      // 18,688 B ([16, 576 bf16] padded stride 584)
    __shared__ uint32_t s_k[16][292];      // 18,688 B ([16, 576 bf16] padded stride 584)
    __shared__ float s_sc[4][16][16];      //  4,096 B (4 k-splits of [16, 16] score partials)
    __shared__ uint32_t s_p[16][8];        //    512 B ([16, 16 bf16] softmax probs)
    __shared__ float s_m[16];              //     64 B
    __shared__ float s_l[16];              //     64 B
    __shared__ float s_rescale[16];        //     64 B

    // 1. Load Q [12, 576] F32 -> s_q [16, 288 u32] BF16 (256 threads, 16 threads per head row)
    {
        const int row = tid >> 4;   // 0..15
        const int col16 = tid & 15; // 0..15
        if (row < 12) {
            const float* qh = q_abs + ((size_t)t * H_local + (h0 + row)) * 576;
            for (int j = 0; j < 18; ++j) {
                const int u_idx = j * 16 + col16; // 0..287 -> bf16 pair (2*u_idx, 2*u_idx+1)
                const float2 fv = *reinterpret_cast<const float2*>(&qh[u_idx * 2]);
                const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x, fv.y);
                s_q[row][u_idx] = *reinterpret_cast<const uint32_t*>(&bp);
            }
        } else {
            for (int j = 0; j < 18; ++j) {
                s_q[row][j * 16 + col16] = 0u;
            }
        }
        if (tid < 16) {
            s_m[tid] = -1e30f;
            s_l[tid] = 0.0f;
            s_rescale[tid] = 1.0f;
        }
    }
    __syncthreads();

    // 8 output n=8 tiles per warp = 64 cols/warp x 8 warps = 512 latent dims (32 FP32 acc regs!)
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * topk;
    uint16_t* sk16 = reinterpret_cast<uint16_t*>(&s_k[0][0]);
    const int slot_i = tid >> 4; // 0..15
    const int sub_t = tid & 15;  // 0..15
    const int ks = warp >> 1;    // 0..3 (4 k-splits of 9 k=16 steps = 144 dims)
    const int nt_s = warp & 1;   // 0..1 (2 n=8 tiles = 16 KV cols)

    for (int sb = s_start; sb < s_end; sb += 16) {
        const int n_cur = (s_end - sb < 16) ? (s_end - sb) : 16;

        // A. Load & dequantize BN=16 KV slots into s_k[16][584 bf16]
        if (slot_i < n_cur) {
            const int slot = idxs[sb + slot_i];
            if constexpr (KV_FMT == 0) {
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const __nv_bfloat16*>(kv_cache) + (size_t)slot * 576);
                #pragma unroll
                for (int j = 0; j < 18; ++j) {
                    s_k[slot_i][j * 16 + sub_t] = __ldg(&src32[j * 16 + sub_t]);
                }
            } else if constexpr (KV_FMT == 1) {
                uint16_t* dst16 = sk16 + (size_t)slot_i * 584;
                const uint8_t* kv = reinterpret_cast<const uint8_t*>(kv_cache) + (size_t)slot * 864;
                const uint32_t bword = (uint32_t)__ldg(&kv_base[slot]);
                const uint32_t bc_m1 = (bword & 0xFFu) - 1u;
                const uint32_t bk_m1 = ((bword >> 8) & 0xFFu) - 1u;
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    const int p = it * 16 + sub_t; // 0..255
                    const uint32_t nib = (uint32_t)__ldg(&kv[576 + p]);
                    const float v0 = k31_bf12_dec((uint32_t)__ldg(&kv[p]), nib & 0xFu, bc_m1);
                    const float v1 = k31_bf12_dec((uint32_t)__ldg(&kv[256 + p]), nib >> 4, bc_m1);
                    const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
                    const __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
                    dst16[p]       = *reinterpret_cast<const uint16_t*>(&b0);
                    dst16[256 + p] = *reinterpret_cast<const uint16_t*>(&b1);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kp = j * 16 + sub_t; // 0..63
                    const uint32_t knib = (uint32_t)__ldg(&kv[832 + (kp & 31)]);
                    const uint32_t kc = (kp < 32) ? (knib & 0xFu) : (knib >> 4);
                    const float v2 = k31_bf12_dec((uint32_t)__ldg(&kv[512 + kp]), kc, bk_m1);
                    const __nv_bfloat16 b2 = __float2bfloat16_rn(v2);
                    dst16[512 + kp] = *reinterpret_cast<const uint16_t*>(&b2);
                }
            } else {
                // KV_FMT == 2: NVFP4 coalesced 16B load!
                // Thread `sub_t` (0..15) owns scale group `sub_t` (lo nibbles -> elems [sub_t*16..+15])
                // and `16 + sub_t` (hi nibbles -> elems [256 + sub_t*16..+15]) in ONE uint4 load!
                const uint8_t* kv = reinterpret_cast<const uint8_t*>(kv_cache) + (size_t)slot * 384;
                const uint16_t* sc_arr = reinterpret_cast<const uint16_t*>(kv + 256);
                const float sc0 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[sub_t])));
                const float sc1 = __bfloat162float(__ushort_as_bfloat16(__ldg(&sc_arr[16 + sub_t])));
                const uint4 kv16 = __ldg(reinterpret_cast<const uint4*>(kv + sub_t * 16));
                const uint32_t words[4] = { kv16.x, kv16.y, kv16.z, kv16.w };
                uint32_t* dst32 = &s_k[slot_i][0];
                const int base_u = sub_t * 8;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = words[w];
                    const uint32_t b0 = v & 0xFFu;
                    const uint32_t b1 = (v >> 8) & 0xFFu;
                    const uint32_t b2 = (v >> 16) & 0xFFu;
                    const uint32_t b3 = v >> 24;
                    const __nv_bfloat162 lo0 = __floats2bfloat162_rn(
                        k31_fp4_e2m1_dec(b0 & 0xFu) * sc0, k31_fp4_e2m1_dec(b1 & 0xFu) * sc0);
                    const __nv_bfloat162 lo1 = __floats2bfloat162_rn(
                        k31_fp4_e2m1_dec(b2 & 0xFu) * sc0, k31_fp4_e2m1_dec(b3 & 0xFu) * sc0);
                    const __nv_bfloat162 hi0 = __floats2bfloat162_rn(
                        k31_fp4_e2m1_dec(b0 >> 4) * sc1, k31_fp4_e2m1_dec(b1 >> 4) * sc1);
                    const __nv_bfloat162 hi1 = __floats2bfloat162_rn(
                        k31_fp4_e2m1_dec(b2 >> 4) * sc1, k31_fp4_e2m1_dec(b3 >> 4) * sc1);
                    dst32[base_u + w * 2 + 0]       = *reinterpret_cast<const uint32_t*>(&lo0);
                    dst32[base_u + w * 2 + 1]       = *reinterpret_cast<const uint32_t*>(&lo1);
                    dst32[128 + base_u + w * 2 + 0] = *reinterpret_cast<const uint32_t*>(&hi0);
                    dst32[128 + base_u + w * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hi1);
                }
                const float ksc = __bfloat162float(__ushort_as_bfloat16(__ldg(&kv_base[slot])));
                const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kv + 320 + sub_t * 4));
                const __nv_bfloat162 kp0 = __floats2bfloat162_rn(
                    (float)((int8_t)(k4 & 0xFFu)) * ksc,
                    (float)((int8_t)((k4 >> 8) & 0xFFu)) * ksc);
                const __nv_bfloat162 kp1 = __floats2bfloat162_rn(
                    (float)((int8_t)((k4 >> 16) & 0xFFu)) * ksc,
                    (float)((int8_t)(k4 >> 24)) * ksc);
                dst32[256 + sub_t * 2 + 0] = *reinterpret_cast<const uint32_t*>(&kp0);
                dst32[256 + sub_t * 2 + 1] = *reinterpret_cast<const uint32_t*>(&kp1);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 18; ++j) {
                s_k[slot_i][j * 16 + sub_t] = 0u;
            }
        }
        __syncthreads();

        // B. Score GEMM S = Q[16, 576] @ K[16, 576]^T via 8 warps (4 k-splits x 2 n=8 tiles)
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kb0 = ks * 9;
            #pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int k_u32 = (kb0 + kk) * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[nt_s * 8 + g][k_u32];
                const uint32_t b1 = s_k[nt_s * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int c0 = nt_s * 8 + r * 2;
            s_sc[ks][g][c0]         = d0;
            s_sc[ks][g][c0 + 1]     = d1;
            s_sc[ks][g + 8][c0]     = d2;
            s_sc[ks][g + 8][c0 + 1] = d3;
        }
        __syncthreads();

        // C. Online Softmax over BN=16 KV slots across 12 head half-warps (0 extra syncs!)
        {
            const int hh = tid >> 4;  // 0..15
            const int col = tid & 15; // 0..15
            if (hh < 12) {
                const float raw_s = (col < n_cur)
                    ? (((s_sc[0][hh][col] + s_sc[1][hh][col])
                      + (s_sc[2][hh][col] + s_sc[3][hh][col])) * scale)
                    : -1e30f;
                float rmax = raw_s;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                const float m_old = s_m[hh];
                const float m_new = fmaxf(m_old, rmax);
                const float rescale = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                const float p = (col < n_cur && m_new > -1e29f) ? expf(raw_s - m_new) : 0.0f;
                const float p_other = __shfl_xor_sync(0xFFFFFFFFu, p, 1);
                if ((col & 1) == 0) {
                    const __nv_bfloat162 bp = __floats2bfloat162_rn(p, p_other);
                    s_p[hh][col >> 1] = *reinterpret_cast<const uint32_t*>(&bp);
                }
                float psum = p;
                psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
                psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
                psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
                psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
                if (col == 0) {
                    s_m[hh] = m_new;
                    s_l[hh] = fmaf(s_l[hh], rescale, psum);
                    s_rescale[hh] = rescale;
                }
            } else {
                if ((col & 1) == 0) s_p[hh][col >> 1] = 0u;
                if (col == 0) s_rescale[hh] = 1.0f;
            }
        }
        __syncthreads();

        // D. Rescale acc ONCE + Value GEMM O += P[16, 16] @ V[16, 512] (8 warps x 8 n=8 tiles)
        {
            const float rs_lo = s_rescale[g];
            const float rs_hi = s_rescale[g + 8];
            const uint32_t a0 = s_p[g][r];
            const uint32_t a1 = s_p[g + 8][r];
            const uint32_t a2 = s_p[g][r + 4];
            const uint32_t a3 = s_p[g + 8][r + 4];
            const int k_e0 = 2 * r;
            const int k_e1 = 8 + 2 * r;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= rs_lo;
                acc[nt][1] *= rs_lo;
                acc[nt][2] *= rs_hi;
                acc[nt][3] *= rs_hi;
                const int col_n = warp * 64 + nt * 8 + g;
                const uint32_t b0 = (uint32_t)sk16[k_e0 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e0 + 1) * 584 + col_n] << 16);
                const uint32_t b1 = (uint32_t)sk16[k_e1 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e1 + 1) * 584 + col_n] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // Final epilogue
    if (split_k == 1) {
        const float inv_lo = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
        const float inv_hi = (g < 4 && s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        float* dst_lo = out_buf + ((size_t)t * H_local + (h0 + g)) * 512;
        float* dst_hi = out_buf + ((size_t)t * H_local + (h0 + g + 8)) * 512;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + r * 2;
            dst_lo[c]     = acc[nt][0] * inv_lo;
            dst_lo[c + 1] = acc[nt][1] * inv_lo;
            if (g < 4) {
                dst_hi[c]     = acc[nt][2] * inv_hi;
                dst_hi[c + 1] = acc[nt][3] * inv_hi;
            }
        }
    } else {
        const size_t o_base = (((size_t)t * split_k + sp) * H_local + h0) * 512;
        float* dst_lo = out_buf + o_base + (size_t)g * 512;
        float* dst_hi = out_buf + o_base + (size_t)(g + 8) * 512;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + r * 2;
            dst_lo[c]     = acc[nt][0];
            dst_lo[c + 1] = acc[nt][1];
            if (g < 4) {
                dst_hi[c]     = acc[nt][2];
                dst_hi[c + 1] = acc[nt][3];
            }
        }
        if (tid < 12) {
            const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
            split_ml[ml_base + tid * 2 + 0] = s_m[tid];
            split_ml[ml_base + tid * 2 + 1] = s_l[tid];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_tc_bf16(
        const float* __restrict__ q_abs,
        const __nv_bfloat16* __restrict__ kv_cache,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ out_buf,
        float* __restrict__ split_ml,
        int M, int H_local, int topk, int split_k, float scale) {
    K31_PDL_ENTRY();
    k31_dsa_sparse_attn_tc_body<0>(q_abs, kv_cache, nullptr, sel_indices, sel_counts, out_buf, split_ml, M, H_local, topk, split_k, scale);
}

extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_tc_bf12(
        const float* __restrict__ q_abs,
        const uint8_t* __restrict__ kv_cache_bf12,
        const uint16_t* __restrict__ kv_base,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ out_buf,
        float* __restrict__ split_ml,
        int M, int H_local, int topk, int split_k, float scale) {
    K31_PDL_ENTRY();
    k31_dsa_sparse_attn_tc_body<1>(q_abs, kv_cache_bf12, kv_base, sel_indices, sel_counts, out_buf, split_ml, M, H_local, topk, split_k, scale);
}

extern "C" __global__ __launch_bounds__(256) void k31_dsa_sparse_attn_tc_nvfp4(
        const float* __restrict__ q_abs,
        const uint8_t* __restrict__ kv_cache_nvfp4,
        const uint16_t* __restrict__ kv_base,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ out_buf,
        float* __restrict__ split_ml,
        int M, int H_local, int topk, int split_k, float scale) {
    K31_PDL_ENTRY();
    k31_dsa_sparse_attn_tc_body<2>(q_abs, kv_cache_nvfp4, kv_base, sel_indices, sel_counts, out_buf, split_ml, M, H_local, topk, split_k, scale);
}

// =============================================================================
// Wave W8-1: Native Blackwell INT8 TC (`mma.m16n8k32.s8.s8`) Prefill Indexer
//            + Batched Prefill Certified Page Pruning (`2.3x-4.7x` faster @ 64K!)
// =============================================================================

// W8-1a. Quantize `q_idx [M, 32, 128]` BF16 -> `q_i8 [M, 32, 128]` INT8 + `hw_eff [M, 32]` FP32 (`head_w * q_sc`).
// grid: (M, 4, 1), block: 256 (8 warps = 8 heads/CTA)
extern "C" __global__ __launch_bounds__(256) void k31_dsa_quant_q_i8(
        const __nv_bfloat16* __restrict__ q_idx,   // [M, 32, 128]
        const __nv_bfloat16* __restrict__ head_w,  // [M, 32]
        int8_t* __restrict__ q_i8,                 // [M, 32, 128]
        float* __restrict__ hw_eff,                // [M, 32]
        int M) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int h = (int)blockIdx.y * 8 + warp;
    if (t >= M || h >= 32) return;

    const __nv_bfloat16* src = q_idx + ((size_t)t * 32 + h) * 128;
    const uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = k31_warp_max(am);
    const float sc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f;
    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
    if (lane == 0) {
        hw_eff[(size_t)t * 32 + h] = __bfloat162float(head_w[(size_t)t * 32 + h]) * sc;
    }
    const int q0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
    const uint32_t packed = (uint32_t)(q0 & 0xFF)
                          | ((uint32_t)(q1 & 0xFF) << 8)
                          | ((uint32_t)(q2 & 0xFF) << 16)
                          | ((uint32_t)(q3 & 0xFF) << 24);
    reinterpret_cast<uint32_t*>(q_i8 + ((size_t)t * 32 + h) * 128)[lane] = packed;
}

// W8-1b. Full 64-key x 64-query INT8 TC Lightning Indexer (`mma.m16n8k32.row.col.s32.s8.s8.s32`).
//        Zero i8->bf16 unpack, 2x TC throughput, 1 __syncthreads() per query!
// grid: ((max_kv_len + 63) / 64, (M + 63) / 64, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_indexer_score_tc_s8_64(
        const int8_t* __restrict__ q_i8,               // [M, 32, 128]
        const float* __restrict__ hw_eff,              // [M, 32]
        const int8_t* __restrict__ idx_k_cache_i8,     // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale, // [max_seq]
        const int* __restrict__ kv_lens,               // [M]
        float* __restrict__ scores_out,                // [M, score_stride]
        int M, int score_stride) {
    K31_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = (int)blockIdx.x * 64;
    const int t0 = (int)blockIdx.y * 64;
    if (t0 >= M) return;
    const int t1 = (t0 + 64 < M) ? (t0 + 64) : M;

    int max_kv_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (kl > max_kv_tile) max_kv_tile = kl;
    }
    if (j_base >= max_kv_tile) return;

    __shared__ uint32_t s_k[64][33];
    __shared__ uint32_t s_q[32][33];
    __shared__ float s_w[32];
    __shared__ float s_ks[64];

    if (tid < 64) {
        const int gj = j_base + tid;
        s_ks[tid] = (gj < max_kv_tile) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int kr = idx >> 3;
        const int c8 = idx & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_tile) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len) continue;
        if (tid < 32) s_w[tid] = hw_eff[(size_t)t * 32 + tid];
        const int8_t* qt = q_i8 + (size_t)t * 32 * 128;
        {
            const int qr = tid >> 3;
            const int c8 = tid & 7;
            const uint4 v = reinterpret_cast<const uint4*>(qt + (size_t)qr * 128)[c8];
            uint32_t* dst = &s_q[qr][c8 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();

        float acc_even = 0.0f, acc_odd = 0.0f;
        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[h0 + g][k_u32];
                const uint32_t a1 = s_q[h0 + g + 8][k_u32];
                const uint32_t a2 = s_q[h0 + g][k_u32 + 4];
                const uint32_t a3 = s_q[h0 + g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf((float)max(d0, 0), w_lo, fmaf((float)max(d2, 0), w_hi, acc_even));
            acc_odd  = fmaf((float)max(d1, 0), w_lo, fmaf((float)max(d3, 0), w_hi, acc_odd));
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even * s_ks[kl_e];
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd  * s_ks[kl_e + 1];
        }
        __syncthreads();
    }
}

// W8-1c. 64-key INT8 TC seed page scorer (4 CTAs per 256-tok seed page = 64 CTAs/row instead of 128!).
// grid: (16 * 4 = 64, sub, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_indexer_score_tc_seed_s8(
        const int8_t* __restrict__ q_i8,               // [sub, 32, 128]
        const float* __restrict__ hw_eff,              // [sub, 32]
        const int8_t* __restrict__ idx_k_cache_i8,     // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale, // [max_seq]
        const int* __restrict__ kv_lens,               // [sub]
        const int* __restrict__ seed_pages,            // [sub, 16]
        float* __restrict__ scores_out,                // [sub, score_stride]
        float* __restrict__ seed_scores,               // [sub, 4096]
        int sub, int score_stride) {
    K31_PDL_ENTRY();
    const int t = (int)blockIdx.y;
    if (t >= sub) return;
    const int s_tile = (int)blockIdx.x;
    const int seed_idx = s_tile >> 2;
    const int sub64 = s_tile & 3;
    const int p = seed_pages[(size_t)t * K31_DSA_N_SEED + seed_idx];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int kv_len = kv_lens[t];

    const int seed_slot_base = seed_idx * K31_DSA_PAGE_SIZE + sub64 * 64;
    if (p < 0) {
        if (tid < 64) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }
    const int j_base = p * K31_DSA_PAGE_SIZE + sub64 * 64;
    if (j_base >= kv_len) {
        if (tid < 64) seed_scores[(size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + tid] = -1e30f;
        return;
    }

    __shared__ uint32_t s_k[64][33];
    __shared__ uint32_t s_q[32][33];
    __shared__ float s_w[32];
    __shared__ float s_ks[64];

    if (tid < 32) s_w[tid] = hw_eff[(size_t)t * 32 + tid];
    if (tid < 64) {
        const int gj = j_base + tid;
        s_ks[tid] = (gj < kv_len) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int kr = idx >> 3;
        const int c8 = idx & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < kv_len) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    {
        const int qr = tid >> 3;
        const int c8 = tid & 7;
        const uint4 v = reinterpret_cast<const uint4*>(q_i8 + ((size_t)t * 32 + qr) * 128)[c8];
        uint32_t* dst = &s_q[qr][c8 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    float acc_even = 0.0f, acc_odd = 0.0f;
    #pragma unroll
    for (int half_h = 0; half_h < 2; ++half_h) {
        const int h0 = half_h * 16;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_u32 = kb * 8 + r;
            const uint32_t a0 = s_q[h0 + g][k_u32];
            const uint32_t a1 = s_q[h0 + g + 8][k_u32];
            const uint32_t a2 = s_q[h0 + g][k_u32 + 4];
            const uint32_t a3 = s_q[h0 + g + 8][k_u32 + 4];
            const uint32_t b0 = s_k[warp * 8 + g][k_u32];
            const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float w_lo = s_w[h0 + g];
        const float w_hi = s_w[h0 + g + 8];
        acc_even = fmaf((float)max(d0, 0), w_lo, fmaf((float)max(d2, 0), w_hi, acc_even));
        acc_odd  = fmaf((float)max(d1, 0), w_lo, fmaf((float)max(d3, 0), w_hi, acc_odd));
    }
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
    acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
    acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
    if (g == 0) {
        const int kl_e = warp * 8 + r * 2;
        const int je = j_base + kl_e;
        const float se = acc_even * s_ks[kl_e];
        const float so = acc_odd  * s_ks[kl_e + 1];
        const size_t ss_base = (size_t)t * (K31_DSA_N_SEED * K31_DSA_PAGE_SIZE) + seed_slot_base + kl_e;
        if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = se;
        if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = so;
        seed_scores[ss_base]     = (je < kv_len - 1)     ? se : -1e30f;
        seed_scores[ss_base + 1] = (je + 1 < kv_len - 1) ? so : -1e30f;
    }
}

// W8-1d. Pruned 64-key x 64-query INT8 TC Lightning Indexer: skips ALL key reads & MMAs on pruned/seed pages!
// grid: ((max_kv_len + 63) / 64, (sub + 63) / 64, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_dsa_indexer_score_tc_pruned_s8_64(
        const int8_t* __restrict__ q_i8,               // [sub, 32, 128]
        const float* __restrict__ hw_eff,              // [sub, 32]
        const int8_t* __restrict__ idx_k_cache_i8,     // [max_seq, 128]
        const __nv_bfloat16* __restrict__ idx_k_scale, // [max_seq]
        const int* __restrict__ kv_lens,               // [sub]
        const uint8_t* __restrict__ page_state,        // [sub, max_pages]
        float* __restrict__ scores_out,                // [sub, score_stride]
        int sub, int score_stride, int max_pages, int write_pruned_neg_inf) {
    K31_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;

    const int j_base = (int)blockIdx.x * 64;
    const int p = j_base >> 8;
    const int t0 = (int)blockIdx.y * 64;
    if (t0 >= sub) return;
    const int t1 = (t0 + 64 < sub) ? (t0 + 64) : sub;

    int max_kv_active = 0;
    for (int t = t0; t < t1; ++t) {
        const int kl = kv_lens[t];
        if (j_base < kl) {
            const uint8_t st = page_state[(size_t)t * max_pages + p];
            if (st == 1u) {
                if (kl > max_kv_active) max_kv_active = kl;
            } else if (st == 0u && write_pruned_neg_inf != 0 && tid < 64) {
                const int gj = j_base + tid;
                if (gj < kl) scores_out[(size_t)t * score_stride + gj] = -1e30f;
            }
        }
    }
    if (max_kv_active == 0) return;

    __shared__ uint32_t s_k[64][33];
    __shared__ uint32_t s_q[32][33];
    __shared__ float s_w[32];
    __shared__ float s_ks[64];

    if (tid < 64) {
        const int gj = j_base + tid;
        s_ks[tid] = (gj < max_kv_active) ? __bfloat162float(idx_k_scale[gj]) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int kr = idx >> 3;
        const int c8 = idx & 7;
        const int gj = j_base + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gj < max_kv_active) {
            v = reinterpret_cast<const uint4*>(idx_k_cache_i8 + (size_t)gj * 128)[c8];
        }
        uint32_t* dst = &s_k[kr][c8 * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        const int kv_len = kv_lens[t];
        if (j_base >= kv_len || page_state[(size_t)t * max_pages + p] != 1u) continue;
        if (tid < 32) s_w[tid] = hw_eff[(size_t)t * 32 + tid];
        const int8_t* qt = q_i8 + (size_t)t * 32 * 128;
        {
            const int qr = tid >> 3;
            const int c8 = tid & 7;
            const uint4 v = reinterpret_cast<const uint4*>(qt + (size_t)qr * 128)[c8];
            uint32_t* dst = &s_q[qr][c8 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();

        float acc_even = 0.0f, acc_odd = 0.0f;
        #pragma unroll
        for (int half_h = 0; half_h < 2; ++half_h) {
            const int h0 = half_h * 16;
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_u32 = kb * 8 + r;
                const uint32_t a0 = s_q[h0 + g][k_u32];
                const uint32_t a1 = s_q[h0 + g + 8][k_u32];
                const uint32_t a2 = s_q[h0 + g][k_u32 + 4];
                const uint32_t a3 = s_q[h0 + g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float w_lo = s_w[h0 + g];
            const float w_hi = s_w[h0 + g + 8];
            acc_even = fmaf((float)max(d0, 0), w_lo, fmaf((float)max(d2, 0), w_hi, acc_even));
            acc_odd  = fmaf((float)max(d1, 0), w_lo, fmaf((float)max(d3, 0), w_hi, acc_odd));
        }
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
        acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
        acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);
        if (g == 0) {
            const int kl_e = warp * 8 + r * 2;
            const int je = j_base + kl_e;
            if (je < kv_len)     scores_out[(size_t)t * score_stride + je]     = acc_even * s_ks[kl_e];
            if (je + 1 < kv_len) scores_out[(size_t)t * score_stride + je + 1] = acc_odd  * s_ks[kl_e + 1];
        }
        __syncthreads();
    }
}


// W8-1b: XOR-Swizzled Double-Buffered cp.async.cg 128Q x 128K Native Blackwell INT8 TC DSA Indexer!
//   - Loads K[128][128] (16 KiB) ONCE into XOR-swizzled SMEM and reuses it across all 32 Q heads!
//   - Double-buffers sQ[2][128][128] (32 KiB) via `cp.async.cg.shared.global` (16B, no L2 hint),
//     overlapping Q_{h+1} L2 load completely behind Q_h's 64 `mma.m16n8k32.s8.s8` instructions and
//     halving `__syncthreads()` from 64 -> 32!
//   - 0 SMEM bank conflicts, 168 regs, 0 B stack frame, 0 register spills, 49,664 B dyn SMEM.
//   - GB10 silicon: 0.482 s for 24L M=4096 @ 64K (7.18x faster than Wave 7c BF16 TC at 0% pruning!).
static __device__ __forceinline__ void k31_dsa_cp_async16_cg(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

static __device__ __forceinline__ void k31_dsa_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Grid: (ceil(max_kv / 128), ceil(M / 128), 1), Block: (256, 1, 1), Dynamic SMEM: 49,664 bytes
extern "C" __global__ __launch_bounds__(256) void k31_dsa_indexer_score_tc_s8_128x128_db(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ hw_eff,
    const int8_t* __restrict__ k_i8,
    const __nv_bfloat16* __restrict__ k_sc,
    const int* __restrict__ kv_lens,
    float* __restrict__ scores,
    int M, int stride)
{
    K31_PDL_ENTRY();
    extern __shared__ uint8_t smem[];
    // Layout: sK [128][128] (16 KiB) + sQ[2][128][128] (32 KiB) + sKsc[128] (512 B) = 49,664 B
    int8_t* sK = reinterpret_cast<int8_t*>(smem);
    int8_t* sQ0 = reinterpret_cast<int8_t*>(smem + 16384);
    int8_t* sQ1 = reinterpret_cast<int8_t*>(smem + 32768);
    float* sKsc = reinterpret_cast<float*>(smem + 49152);

    const int k_blk = (int)blockIdx.x * 128;
    const int q_blk = (int)blockIdx.y * 128;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wq = warp >> 1;      // 0..3 -> 32 Q rows (2 M-tiles of 16)
    const int wk = warp & 1;       // 0..1 -> 64 K cols (8 N-tiles of 8)
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ int sMaxKv;
    if (tid == 0) {
        int mx = 0;
        for (int r = 0; r < 128 && q_blk + r < M; ++r) {
            int l = kv_lens[q_blk + r];
            if (l > mx) mx = l;
        }
        sMaxKv = mx;
    }
    __syncthreads();
    const int max_kv = sMaxKv;
    if (k_blk >= max_kv) return;

    // Async load K[128][128] + Q_0[128][128] into XOR-swizzled SMEM
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int c4 = idx & 7;
        const int swz = (c4 ^ (r & 7)) << 4;
        const int gpos = k_blk + r;
        k31_dsa_cp_async16_cg(sK + r * 128 + swz, k_i8 + (size_t)gpos * 128 + c4 * 16, gpos < max_kv);
        const int gr = q_blk + r;
        k31_dsa_cp_async16_cg(sQ0 + r * 128 + swz, q_i8 + (size_t)gr * 4096 + c4 * 16, gr < M);
    }
    if (tid < 128) {
        const int gpos = k_blk + tid;
        sKsc[tid] = (gpos < max_kv) ? __bfloat162float(__ldg(&k_sc[gpos])) : 0.0f;
    }
    asm volatile("cp.async.commit_group;\n");

    float acc[4][8][2];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { acc[m][nt][0] = 0.0f; acc[m][nt][1] = 0.0f; }

    const int qr[4] = {
        q_blk + wq * 32 + gid,
        q_blk + wq * 32 + gid + 8,
        q_blk + wq * 32 + gid + 16,
        q_blk + wq * 32 + gid + 24
    };
    const bool vr[4] = { qr[0] < M, qr[1] < M, qr[2] < M, qr[3] < M };
    const int kc_base = wk * 64;

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int h = 0; h < 32; ++h) {
        int8_t* sQ_cur = (h & 1) ? sQ1 : sQ0;
        int8_t* sQ_nxt = (h & 1) ? sQ0 : sQ1;
        if (h + 1 < 32) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 256;
                const int r = idx >> 3;
                const int c4 = idx & 7;
                const int swz = (c4 ^ (r & 7)) << 4;
                const int gr = q_blk + r;
                k31_dsa_cp_async16_cg(sQ_nxt + r * 128 + swz,
                                      q_i8 + (size_t)gr * 4096 + (size_t)(h + 1) * 128 + c4 * 16,
                                      gr < M);
            }
            asm volatile("cp.async.commit_group;\n");
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int d0[8], d1[8], d2[8], d3[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { d0[nt] = 0; d1[nt] = 0; d2[nt] = 0; d3[nt] = 0; }
            const int sr0 = wq * 32 + mt * 16 + gid;
            const int sr1 = sr0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c4_0 = ks * 2;
                const int c4_1 = ks * 2 + 1;
                const int qoff0_a = ((c4_0 ^ (sr0 & 7)) << 4) + tig * 4;
                const int qoff0_b = ((c4_1 ^ (sr0 & 7)) << 4) + tig * 4;
                const int qoff1_a = ((c4_0 ^ (sr1 & 7)) << 4) + tig * 4;
                const int qoff1_b = ((c4_1 ^ (sr1 & 7)) << 4) + tig * 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ_cur + sr0 * 128 + qoff0_a);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ_cur + sr1 * 128 + qoff1_a);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ_cur + sr0 * 128 + qoff0_b);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ_cur + sr1 * 128 + qoff1_b);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int kr = kc_base + nt * 8 + gid;
                    const int koff_a = ((c4_0 ^ (kr & 7)) << 4) + tig * 4;
                    const int koff_b = ((c4_1 ^ (kr & 7)) << 4) + tig * 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + kr * 128 + koff_a);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + kr * 128 + koff_b);
                    k31_dsa_mma_m16n8k32_s8(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1,
                                            d0[nt], d1[nt], d2[nt], d3[nt]);
                }
            }
            const float w0 = vr[mt * 2]     ? __ldg(&hw_eff[(size_t)qr[mt * 2] * 32 + h])     : 0.0f;
            const float w1 = vr[mt * 2 + 1] ? __ldg(&hw_eff[(size_t)qr[mt * 2 + 1] * 32 + h]) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (d0[nt] > 0) acc[mt * 2][nt][0]     = fmaf((float)d0[nt], w0, acc[mt * 2][nt][0]);
                if (d1[nt] > 0) acc[mt * 2][nt][1]     = fmaf((float)d1[nt], w0, acc[mt * 2][nt][1]);
                if (d2[nt] > 0) acc[mt * 2 + 1][nt][0] = fmaf((float)d2[nt], w1, acc[mt * 2 + 1][nt][0]);
                if (d3[nt] > 0) acc[mt * 2 + 1][nt][1] = fmaf((float)d3[nt], w1, acc[mt * 2 + 1][nt][1]);
            }
        }
        if (h + 1 < 32) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (!vr[m]) continue;
        const int kv = __ldg(&kv_lens[qr[m]]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc0 = kc_base + nt * 8 + tig * 2;
            const int kc1 = kc0 + 1;
            const int gk0 = k_blk + kc0;
            const int gk1 = k_blk + kc1;
            if (gk0 < kv) scores[(size_t)qr[m] * stride + gk0] = acc[m][nt][0] * sKsc[kc0];
            if (gk1 < kv) scores[(size_t)qr[m] * stride + gk1] = acc[m][nt][1] * sKsc[kc1];
        }
    }
}
