// gpu_flint/40_router_moe_sample.cuh — Flint 1.1 Sigmoid MoE Router, GPU Tile Scheduler, Combine,
// Penalties, JSON Schema Masking, and Exact Top-K / Draft-Logit Extraction (`T == 0` & `T > 0`).
//   - Strictly 0 `.local` stack frames, 100% PDL (`griddepcontrol.wait`), CUDA-Graph-capturable.
#pragma once

// =============================================================================
// 1. Router Logits (`M <= 16` Vectorized FP32 & `M > 16` Tensor-Core BF16 `m16n8k16`)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_router_logits(
        const __nv_bfloat16* __restrict__ x,      // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [E, D] (E = 256, D = 2048)
        float* __restrict__ logits,               // [M, E]
        int M, int D, int E) {
    FLINT_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w_per_cta = blockDim.x >> 5;
    const int e = blockIdx.x * w_per_cta + warp;
    const int m0 = blockIdx.y * 8;
    if (e >= E || m0 >= M) return;
    const int tm = min(8, M - m0);

    const uint4* wr4 = reinterpret_cast<const uint4*>(w + (size_t)e * D);
    const int d8 = D >> 3;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    for (int i = lane; i < d8; i += 32) {
        const uint4 wv = fl_ldw4(wr4 + i);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const float2 wf2 = __bfloat1622float2(wb[2]);
        const float2 wf3 = __bfloat1622float2(wb[3]);

        #define FL_RTR_ROW(R, ACC) \
            if ((R) < tm) { \
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + (R)) * D) + i); \
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv); \
                const float2 xf0 = __bfloat1622float2(xb[0]); \
                const float2 xf1 = __bfloat1622float2(xb[1]); \
                const float2 xf2 = __bfloat1622float2(xb[2]); \
                const float2 xf3 = __bfloat1622float2(xb[3]); \
                float p = fmaf(xf0.x, wf0.x, xf0.y * wf0.y); \
                p = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, p)); \
                p = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, p)); \
                p = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, p)); \
                (ACC) += p; \
            }
        FL_RTR_ROW(0, a0) FL_RTR_ROW(1, a1) FL_RTR_ROW(2, a2) FL_RTR_ROW(3, a3)
        FL_RTR_ROW(4, a4) FL_RTR_ROW(5, a5) FL_RTR_ROW(6, a6) FL_RTR_ROW(7, a7)
        #undef FL_RTR_ROW
    }

    #define FL_RTR_OUT(R, ACC) \
        if ((R) < tm) { \
            const float s = fl_warp_sum(ACC); \
            if (lane == 0) logits[(size_t)(m0 + (R)) * E + e] = s; \
        }
    FL_RTR_OUT(0, a0) FL_RTR_OUT(1, a1) FL_RTR_OUT(2, a2) FL_RTR_OUT(3, a3)
    FL_RTR_OUT(4, a4) FL_RTR_OUT(5, a5) FL_RTR_OUT(6, a6) FL_RTR_OUT(7, a7)
    #undef FL_RTR_OUT
}

extern "C" __global__ __launch_bounds__(128) void flint_router_logits_tc_pf(
        const __nv_bfloat16* __restrict__ x,      // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [E, D]
        float* __restrict__ logits,               // [M, E]
        int M, int D, int E) {
    FLINT_PDL_ENTRY();
    const int m0 = blockIdx.x * 64;
    const int e0 = blockIdx.y * 64;
    if (m0 >= M || e0 >= E) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;

    __shared__ __nv_bfloat16 As[64][72];
    __shared__ __nv_bfloat16 Bs[64][72];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.f; acc[mi][ni][1] = 0.f;
            acc[mi][ni][2] = 0.f; acc[mi][ni][3] = 0.f;
        }
    }

    const int r_base = tid >> 3;
    const int c8 = (tid & 7) * 8;

    for (int k0 = 0; k0 < D; k0 += 64) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = r_base + s * 16;
            const int gm = m0 + r;
            const int ge = e0 + r;
            *reinterpret_cast<uint4*>(&As[r][c8]) = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gm * D + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&Bs[r][c8]) = (ge < E)
                ? __ldg(reinterpret_cast<const uint4*>(w + (size_t)ge * D + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ra = wm + mi * 16 + gid;
                const int rb = ra + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&As[ra][kk + 2 * tig]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&As[rb][kk + 2 * tig]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&As[ra][kk + 8 + 2 * tig]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&As[rb][kk + 8 + 2 * tig]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rn = wn + ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[rn][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[rn][kk + 8 + 2 * tig]);
                fl_mma_bf16(acc[0][ni], a0[0], a1[0], a2[0], a3[0], b0, b1);
                fl_mma_bf16(acc[1][ni], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int ra = m0 + wm + mi * 16 + gid;
        const int rb = ra + 8;
        const bool va = (ra < M), vb = (rb < M);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = e0 + wn + ni * 8 + 2 * tig;
            if (col + 1 < E) {
                if (va) *reinterpret_cast<float2*>(&logits[(size_t)ra * E + col]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                if (vb) *reinterpret_cast<float2*>(&logits[(size_t)rb * E + col]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

// =============================================================================
// 2. Flint 256-Expert Sigmoid Top-K Router (`flint_router_topk256`)
//    Matches `flint_sglang/model.py` `sigmoid_routing` verbatim:
//      `scores = sigmoid(logits.float())`
//      `scores_for_choice = scores + expert_bias`
//      `topk_ids = topk(scores_for_choice, k=K)`
//      `topk_weights = scores[topk_ids] / (sum + 1e-20)`
//    Grid: `(M, 1, 1)`, Block: `256` (1 thread per expert `0..255`).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_router_topk256(
        const float* __restrict__ logits,         // [M, E] (E <= 256)
        const float* __restrict__ expert_bias,    // nullable [E]
        int* __restrict__ topk_idx,               // [M, K]
        float* __restrict__ topk_w,               // [M, K]
        int M, int E, int K) {
    FLINT_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    float my_score = 0.0f;
    float my_choice = -1e30f;
    if (tid < E) {
        my_score = 1.0f / (1.0f + expf(-logits[(size_t)t * E + tid]));
        my_choice = my_score + (expert_bias ? expert_bias[tid] : 0.0f);
    }

    __shared__ float sw_v[8];
    __shared__ int   sw_i[8];
    __shared__ float sw_s[8];
    __shared__ int   sel_i[16];
    __shared__ float sel_w[16];

    for (int pick = 0; pick < K; ++pick) {
        float v = my_choice;
        int   idx = tid;
        float sc = my_score;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, sc, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov; idx = oi; sc = os;
            }
        }
        if (lane == 0) {
            sw_v[warp] = v;
            sw_i[warp] = idx;
            sw_s[warp] = sc;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? sw_v[lane] : -1e30f;
            int   bi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
            float bs = (lane < 8) ? sw_s[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bs = os;
                }
            }
            if (lane == 0) {
                sel_i[pick] = (bi >= 0 && bi < E) ? bi : (pick % max(1, E));
                sel_w[pick] = bs;
            }
        }
        __syncthreads();

        if (tid == sel_i[pick]) {
            my_choice = -1e30f;
        }
    }

    if (tid == 0) {
        float sum_w = 1e-20f;
        for (int k = 0; k < K; ++k) sum_w += sel_w[k];
        const float inv = 1.0f / sum_w;
        for (int k = 0; k < K; ++k) {
            topk_idx[(size_t)t * K + k] = sel_i[k];
            topk_w[(size_t)t * K + k]   = sel_w[k] * inv;
        }
    }
}

// =============================================================================
// 3. GPU-Resident Grouped-Tile Builder for Routed MoE (`flint_moe_build_tiles`)
//    Filters `topk_idx[M, K]` to rank's EP slice `[e0, e1)` (`E_local = e1 - e0 <= 256`),
//    packs active `(tok, k_slot)` pairs contiguously by local expert `0..E_local-1`, and
//    emits 16-row MMA tiles `(tile_e, tile_off, tile_cnt)` + `total_tiles[0]`.
//    100% GPU-resident (zero D2H sync -> CUDA-Graph-capturable for `M <= 16`!).
//    Grid: `(1, 1, 1)`, Block: `256`.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_moe_build_tiles(
        const int* __restrict__ topk_idx,         // [M, K]
        int* __restrict__ sorted_tok,             // [M * K]
        int* __restrict__ pair_pos,               // [M * K] (-1 if off-rank expert)
        int* __restrict__ tile_e,                 // [max_tiles]
        int* __restrict__ tile_off,               // [max_tiles]
        int* __restrict__ tile_cnt,               // [max_tiles]
        int* __restrict__ total_tiles,            // [1]
        int M, int K, int e0, int e1) {
    FLINT_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_cur[256];
    __shared__ int s_tbase[256];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    // Prefix sum over `0..E_local` on thread 0 (<= 256 iterations in shared memory = ~0.4 us!)
    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 15) >> 4;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    // Scatter `(tok)` into `sorted_tok` and record `pair_pos`
    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            pair_pos[p] = dst;
        }
    }

    // Emit tile descriptors `(tile_e, tile_off, tile_cnt)` in parallel across experts `le = tid`
    if (tid < E_local) {
        const int c = s_cnt[tid];
        if (c > 0) {
            const int base_p = s_off[tid];
            const int base_t = s_tbase[tid];
            const int nt = (c + 15) >> 4;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 16;
                tile_e[base_t + ti]   = tid;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(16, c - sub);
            }
        }
    }
}

// =============================================================================
// 4. Routed MoE Weighted Combine (`flint_moe_combine`)
//    Sums `k = 0 .. K - 1` in fixed ascending order (batch-invariant!) and either
//    adds onto `out_f32` (`add_to_out == 1`, fusing with `shared_expert` output!) or writes `out_f32`.
//    Grid: `(ceil(D / 256), M, 1)`, Block: `256`.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_moe_combine(
        const float* __restrict__ Yf,             // [M * K, D]
        const int* __restrict__ pair_pos,         // [M * K]
        const float* __restrict__ topk_w,         // [M, K]
        float* __restrict__ out_f32,              // [M, D]
        int M, int D, int K, int add_to_out) {
    FLINT_PDL_ENTRY();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= D || m >= M) return;

    float sum = add_to_out ? out_f32[(size_t)m * D + d] : 0.0f;
    const size_t base = (size_t)m * K;
    for (int k = 0; k < K; ++k) {
        const int p = pair_pos[base + k];
        if (p >= 0) {
            sum = __fmaf_rn(topk_w[base + k], Yf[(size_t)p * D + d], sum);
        }
    }
    out_f32[(size_t)m * D + d] = sum;
}

// =============================================================================
// 5. Logit Penalties, JSON Schema Masking, and Exact GPU Top-64 / Draft-Logit Extractor
// =============================================================================

// Sparse per-row repetition / frequency / presence penalty kernel (supports vocab-parallel `[v0, v0 + vn)`!):
// Each entry `i in 0..nnz`: `(rows[i], tok_ids[i], counts[i])`, applying row's `(rep_p[r], freq_p[r], pres_p[r])`.
extern "C" __global__ void flint_apply_penalties_sparse(
        float* __restrict__ logits,               // [M, vn]
        const int* __restrict__ p_rows,           // [nnz]
        const uint32_t* __restrict__ p_toks,      // [nnz] global token ID
        const int* __restrict__ p_cnts,           // [nnz]
        const float* __restrict__ rep_p,          // [M]
        const float* __restrict__ freq_p,         // [M]
        const float* __restrict__ pres_p,         // [M]
        int nnz, int v0, int vn) {
    FLINT_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nnz) return;
    const int tok = (int)p_toks[i] - v0;
    if (tok < 0 || tok >= vn) return;
    const int r = p_rows[i];
    const int cnt = p_cnts[i];
    if (cnt <= 0) return;
    float l = logits[(size_t)r * vn + tok];
    const float rp = rep_p[r];
    if (rp != 1.0f && rp > 0.0f) {
        l = (l > 0.0f) ? (l / rp) : (l * rp);
    }
    l -= freq_p[r] * (float)cnt + pres_p[r];
    logits[(size_t)r * vn + tok] = l;
}

// Apply packed bitset mask `words[rows, nw]` (`nw = ceil(full_vocab / 32)`) onto local shard `[v0, v0 + vn)`:
// If `active_flags[r] != 0`, any global token `g = v0 + c` with bit `0` in `words[r, g >> 5]` gets `-INFINITY`.
extern "C" __global__ void flint_apply_schema_mask(
        float* __restrict__ logits,               // [rows, vn]
        const uint32_t* __restrict__ words,       // [rows, nw]
        const int* __restrict__ active_flags,     // [rows]
        int rows, int v0, int vn, int nw) {
    FLINT_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= vn || r >= rows) return;
    if (active_flags[r] == 0) return;
    const int g = v0 + c;
    const int w_idx = g >> 5;
    const uint32_t bit = 1u << (g & 31);
    const bool allowed = (w_idx < nw) && ((words[(size_t)r * nw + w_idx] & bit) != 0u);
    if (!allowed) {
        logits[(size_t)r * vn + c] = -3.402823466e+38f;
    }
}

// Exact GPU Top-K (`k_need` in `1..=64`) + Draft-Token Logit Extractor (`flint_extract_row_top64`):
//   - Scans `logits[r, 0..vn]` ONCE from DRAM, keeping per-thread top-8 in explicit scalar registers
//     (`v0..v7`, `i0..i7` — 0 `.local` arrays!) + `ninth_val` overflow sentinel.
//   - Reduces `256 * 8 = 2048` candidates in shared memory to exact sorted `out_vals[r, 0..k_need]`,
//     `out_ids[r, 0..k_need]` (global IDs `v0 + col`!).
//   - If `k_need > 8` and `out_vals[k_need - 1] < max_tid(ninth_val)` (rarer than 10^-13 on random data,
//     possible on ties/uniform logits), runs exact L2-resident masked pass so top-`k_need` is 100.000%
//     mathematically exact on ALL inputs!
//   - Also writes `out_draft_logits[r]`: if `draft_ids` is non-null and `draft_ids[r]` lies in `[v0, v0 + vn)`,
//     writes `logits[r, draft_ids[r] - v0]`, else `-3.402823466e+38f`.
//   Grid: `(M, 1, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void flint_extract_row_top64(
        const float* __restrict__ logits,         // [M, vn]
        const uint32_t* __restrict__ draft_ids,   // nullable [M]
        float* __restrict__ out_vals,             // [M, 64]
        int* __restrict__ out_ids,                // [M, 64] (global token IDs!)
        float* __restrict__ out_draft_logits,     // nullable [M]
        int M, int v0, int vn, int k_need) {
    FLINT_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)r * vn;
    const int K = min(64, max(1, k_need));

    if (tid == 0 && out_draft_logits != nullptr) {
        if (draft_ids != nullptr) {
            const int d_loc = (int)draft_ids[r] - v0;
            out_draft_logits[r] = (d_loc >= 0 && d_loc < vn) ? row[d_loc] : -3.402823466e+38f;
        } else {
            out_draft_logits[r] = -3.402823466e+38f;
        }
    }

    // Fast path for `K == 1` (greedy decode/verify): single pass, 1 warp-tree reduction!
    if (K == 1) {
        float bv = -3.402823466e+38f;
        int   bi = 0x7fffffff;
        for (int c = tid; c < vn; c += 256) {
            const float x = row[c];
            const int   gi = v0 + c;
            if (x > bv || (x == bv && gi < bi)) {
                bv = x; bi = gi;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float sw_v1[8];
        __shared__ int   sw_i1[8];
        if (lane == 0) { sw_v1[warp] = bv; sw_i1[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float fv = (lane < 8) ? sw_v1[lane] : -3.402823466e+38f;
            int   fi = (lane < 8) ? sw_i1[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                out_vals[(size_t)r * 64] = fv;
                out_ids[(size_t)r * 64]  = (fi >= v0 && fi < v0 + vn) ? fi : v0;
            }
        }
        return;
    }

    // General `K in 2..=64`: per-thread top-8 in explicit scalar registers (0 `.local` arrays!)
    float tv0 = -3.402823466e+38f, tv1 = -3.402823466e+38f, tv2 = -3.402823466e+38f, tv3 = -3.402823466e+38f;
    float tv4 = -3.402823466e+38f, tv5 = -3.402823466e+38f, tv6 = -3.402823466e+38f, tv7 = -3.402823466e+38f;
    int   ti0 = 0x7fffffff, ti1 = 0x7fffffff, ti2 = 0x7fffffff, ti3 = 0x7fffffff;
    int   ti4 = 0x7fffffff, ti5 = 0x7fffffff, ti6 = 0x7fffffff, ti7 = 0x7fffffff;
    float ninth_val = -3.402823466e+38f;

    for (int c = tid; c < vn; c += 256) {
        float xv = row[c];
        int   xi = v0 + c;
        if (xv > tv7 || (xv == tv7 && xi < ti7)) {
            ninth_val = fmaxf(ninth_val, tv7);
            tv7 = xv; ti7 = xi;
            #define FL_SWAP_UP(VA, IA, VB, IB) \
                if ((VB) > (VA) || ((VB) == (VA) && (IB) < (IA))) { \
                    float _tv = (VA); (VA) = (VB); (VB) = _tv; \
                    int   _ti = (IA); (IA) = (IB); (IB) = _ti; \
                }
            FL_SWAP_UP(tv6, ti6, tv7, ti7)
            FL_SWAP_UP(tv5, ti5, tv6, ti6)
            FL_SWAP_UP(tv4, ti4, tv5, ti5)
            FL_SWAP_UP(tv3, ti3, tv4, ti4)
            FL_SWAP_UP(tv2, ti2, tv3, ti3)
            FL_SWAP_UP(tv1, ti1, tv2, ti2)
            FL_SWAP_UP(tv0, ti0, tv1, ti1)
            #undef FL_SWAP_UP
        } else if (xv > ninth_val) {
            ninth_val = xv;
        }
    }

    __shared__ float cand_v[2048];
    __shared__ int   cand_i[2048];
    __shared__ float sw_v[8];
    __shared__ int   sw_i[8];
    __shared__ int   sw_pos[8];
    __shared__ float s_max_ninth;

    cand_v[tid * 8 + 0] = tv0; cand_i[tid * 8 + 0] = ti0;
    cand_v[tid * 8 + 1] = tv1; cand_i[tid * 8 + 1] = ti1;
    cand_v[tid * 8 + 2] = tv2; cand_i[tid * 8 + 2] = ti2;
    cand_v[tid * 8 + 3] = tv3; cand_i[tid * 8 + 3] = ti3;
    cand_v[tid * 8 + 4] = tv4; cand_i[tid * 8 + 4] = ti4;
    cand_v[tid * 8 + 5] = tv5; cand_i[tid * 8 + 5] = ti5;
    cand_v[tid * 8 + 6] = tv6; cand_i[tid * 8 + 6] = ti6;
    cand_v[tid * 8 + 7] = tv7; cand_i[tid * 8 + 7] = ti7;

    float m9 = fl_warp_max(ninth_val);
    if (lane == 0) sw_v[warp] = m9;
    __syncthreads();
    if (warp == 0) {
        float x9 = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
        x9 = fl_warp_max(x9);
        if (lane == 0) s_max_ninth = x9;
    }
    __syncthreads();

    for (int pick = 0; pick < K; ++pick) {
        float bv = -3.402823466e+38f;
        int   bi = 0x7fffffff;
        int   bp = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = tid * 8 + j;
            const float v = cand_v[p];
            const int   gi = cand_i[p];
            if (v > bv || (v == bv && gi < bi)) {
                bv = v; bi = gi; bp = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int   op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; sw_pos[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float fv = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
            int   fi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
            int   fp = (lane < 8) ? sw_pos[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                const int   op = __shfl_xor_sync(0xFFFFFFFFu, fp, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; fp = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)r * 64 + pick] = fv;
                out_ids[(size_t)r * 64 + pick]  = (fi >= v0 && fi < v0 + vn) ? fi : (v0 + min(pick, max(0, vn - 1)));
                if (fp >= 0) cand_v[fp] = -3.402823466e+38f;
            }
        }
        __syncthreads();
    }

    // Exact overflow fallback (if >8 of top-K collided in the same residue mod 256):
    if (K > 8 && out_vals[(size_t)r * 64 + (K - 1)] <= s_max_ninth) {
        __shared__ float prev_v;
        __shared__ int   prev_i;
        if (tid == 0) { prev_v = 3.402823466e+38f; prev_i = -1; }
        __syncthreads();
        for (int pick = 0; pick < K; ++pick) {
            const float lim_v = prev_v;
            const int   lim_i = prev_i;
            float bv = -3.402823466e+38f;
            int   bi = 0x7fffffff;
            for (int c = tid; c < vn; c += 256) {
                const float x = row[c];
                const int   gi = v0 + c;
                const bool strictly_after = (x < lim_v) || (x == lim_v && gi > lim_i);
                if (strictly_after && (x > bv || (x == bv && gi < bi))) {
                    bv = x; bi = gi;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float fv = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
                int   fi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                    const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                if (lane == 0) {
                    const int safe_i = (fi >= v0 && fi < v0 + vn) ? fi : (v0 + min(pick, max(0, vn - 1)));
                    out_vals[(size_t)r * 64 + pick] = fv;
                    out_ids[(size_t)r * 64 + pick]  = safe_i;
                    prev_v = fv;
                    prev_i = safe_i;
                }
            }
            __syncthreads();
        }
    }
}
