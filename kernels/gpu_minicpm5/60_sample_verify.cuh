// =============================================================================
// kernels/gpu_minicpm5/60_sample_verify.cuh — First-Class `temperature > 0` &
// `temperature == 0` GPU Vocab-Parallel Top-S Extraction, Persistent Per-Lane
// Histograms (`max_lanes = 32`), Exact Prefix-Delta OpenAI Penalties, and
// DWarp Shortlist Packing for 1-RTT `all_gather_bytes_raw`.
//
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`).
// =============================================================================
#pragma once

// 1. Clear one lane's local vocab shard history counts (`[vn] i32`). Grid: ceil(vn/256), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_hist_clear(
    int32_t* __restrict__ counts, int vn
) {
    MC5_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < vn) counts[i] = 0;
}

// 2. Bump local vocab shard history counts for `n_toks` global token IDs. Grid: ceil(n_toks/256), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_hist_bump(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ toks,
    int n_toks, int v0, int vn
) {
    MC5_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_toks) return;
    const int t = toks[i] - v0;
    if (t >= 0 && t < vn) atomicAdd(&counts[t], 1);
}

// 3. Standalone Prefix-Delta OpenAI Penalties (`rep/freq/pres`) for full-vocab fallback (`rows <= 64`).
//    Grid: (ceil(vn/256), rows, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_apply_penalties_batch(
    float* __restrict__ logits,          // [rows][ld] F32 in-place
    const int32_t* __restrict__ lane_hist,// [max_lanes][hist_stride] i32
    const int32_t* __restrict__ row_toks, // [rows]
    const int32_t* __restrict__ row_lanes,// [rows]
    int rows, int ld, int v0, int vn, int hist_stride,
    float rep_pen, float freq_pen, float pres_pen,
    const uint16_t* __restrict__ tree_mask // nullable [rows]
) {
    MC5_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= vn || r >= rows) return;
    const int ln = row_lanes[r];
    const int gid = v0 + c;
    int cnt = lane_hist[(size_t)ln * hist_stride + c];
    const uint16_t tm = (tree_mask != nullptr && r < 16) ? tree_mask[r] : 0u;
    for (int p = 1; p <= r; ++p) {
        if (tree_mask != nullptr && (p >= 16 || ((tm >> p) & 1u) == 0u)) continue;
        if (row_lanes[p] == ln && row_toks[p] == gid) cnt += 1;
    }
    if (cnt <= 0) return;
    logits[(size_t)r * ld + c] = mc5_penalize_one(logits[(size_t)r * ld + c], cnt, rep_pen, freq_pen, pres_pen);
}

// 4. Ultra-Fast Greedy Argmax (`T == 0`) Local Shard Reduction (`[rows][4]` F32).
//    Tie-break: lowest global token ID wins.
//    Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_vp_argmax_row(
    const float* __restrict__ logits, // [rows][ld] F32
    float* __restrict__ out4,         // [rows][4] F32 = {max_v, bitcast(best_gid), sum_exp, 0}
    int rows, int ld, int v0, int vn, float inv_temp
) {
    MC5_PDL_ENTRY();
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ float sm_s[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* lr = logits + (size_t)row * ld;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float bv = -INFINITY; int bi = 0x7FFFFFFF;
    for (int c = tid; c < vn; c += 256) {
        const float v = lr[c];
        const int gid = v0 + c;
        if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        sm_v[0] = mv; sm_i[0] = mi;
    }
    __syncthreads();
    const float max_v = sm_v[0];
    const int best_id = sm_i[0];

    float se = 0.0f;
    if (inv_temp > 0.0f) {
        for (int c = tid; c < vn; c += 256) {
            se = __fadd_rn(se, expf(__fmul_rn(__fsub_rn(lr[c], max_v), inv_temp)));
        }
    }
    se = mc5_warp_sum(se);
    if (lane == 0) sm_s[warp] = se;
    __syncthreads();
    if (tid == 0) {
        float sum = sm_s[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) sum = __fadd_rn(sum, sm_s[w]);
        out4[row * 4 + 0] = max_v;
        out4[row * 4 + 1] = __int_as_float(best_id);
        out4[row * 4 + 2] = sum;
        out4[row * 4 + 3] = 0.0f;
    }
}

// 5. Exact Lossless Vocab-Parallel Top-S Extractor (`T > 0` & `T == 0`, inline OpenAI penalties!)
//    Per row writes `stride = 6 + 2 * k_loc` floats:
//      [0] = max_l, [1] = bitcast(best_gid), [2] = sum_exp_f64_lo, [3] = sum_exp_f64_hi,
//      [4] = cut_logit (strict upper bound on all omitted local tokens; -INF if all vn kept),
//      [5] = bitcast(kept_cnt), [6 + 2*i] = bitcast(gid_i), [6 + 2*i + 1] = logit_i.
//    Supports batched multi-lane verify up to `rows <= 64` (per-row `inv_temp` via `row_inv_temp`!).
//    Grid: (rows, 1, 1), Block: 256. Zero `.local` stack frames!
extern "C" __global__ void __launch_bounds__(256) mc5_vp_top_s_extract_batch(
    float* __restrict__ logits,              // [rows][ld] F32
    float* __restrict__ out_pack,            // [rows][6 + 2 * k_loc] F32
    int rows, int ld, int v0, int vn, int k_loc,
    const float* __restrict__ row_inv_temp,  // nullable [rows] (nullptr => scalar_inv_temp)
    float scalar_inv_temp,
    const int32_t* __restrict__ lane_hist,   // nullable [max_lanes][hist_stride] i32
    const int32_t* __restrict__ row_toks,    // nullable [rows]
    const int32_t* __restrict__ row_lanes,   // nullable [rows]
    int hist_stride,
    const float* __restrict__ lane_rep_pen,  // nullable [max_lanes]
    const float* __restrict__ lane_freq_pen, // nullable [max_lanes]
    const float* __restrict__ lane_pres_pen, // nullable [max_lanes]
    const uint16_t* __restrict__ tree_mask   // nullable [rows]
) {
    MC5_PDL_ENTRY();
    __shared__ float    sm_v[8];
    __shared__ int      sm_i[8];
    __shared__ double   sm_d[8];
    __shared__ int      sm_hist[32];
    __shared__ int      sm_pfx_toks[64];
    __shared__ int      sm_n_pfx;
    __shared__ int      sm_lane;
    __shared__ uint32_t sm_pfx_bloom;
    __shared__ float    sm_rep, sm_freq, sm_pres;
    __shared__ float    sm_cut;
    __shared__ int      sm_cnt;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* lr = logits + (size_t)row * ld;
    const int stride = (6 + 2 * k_loc + 3) & ~3; // 16B-aligned stride matching `MiniCpm5GpuEngine::tops_stride`
    float* dst = out_pack + (size_t)row * stride;

    if (tid < 32) sm_hist[tid] = 0;
    if (tid == 0) {
        const int ln = (row_lanes != nullptr) ? row_lanes[row] : 0;
        sm_lane = ln;
        sm_rep  = (lane_rep_pen  != nullptr) ? lane_rep_pen[ln]  : 1.0f;
        sm_freq = (lane_freq_pen != nullptr) ? lane_freq_pen[ln] : 0.0f;
        sm_pres = (lane_pres_pen != nullptr) ? lane_pres_pen[ln] : 0.0f;
        int np = 0;
        uint32_t bloom = 0u;
        if (lane_hist != nullptr && row_toks != nullptr && row_lanes != nullptr &&
            (sm_rep != 1.0f || sm_freq != 0.0f || sm_pres != 0.0f)) {
            const uint16_t tm = (tree_mask != nullptr && row < 16) ? tree_mask[row] : 0u;
            for (int p = 1; p <= row && p < 64; ++p) {
                if (tree_mask != nullptr && (p >= 16 || ((tm >> p) & 1u) == 0u)) continue;
                if (row_lanes[p] == ln) {
                    const int gt = row_toks[p];
                    sm_pfx_toks[np++] = gt;
                    const int lc = gt - v0;
                    if (lc >= 0 && lc < vn) bloom |= 1u << ((lc >> 2) & 31);
                }
            }
        }
        sm_n_pfx = np;
        sm_pfx_bloom = bloom;
    }
    __syncthreads();

    const float rep_pen = sm_rep, freq_pen = sm_freq, pres_pen = sm_pres;
    const bool has_pen = (lane_hist != nullptr) && (rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f);

    // Pass 1: inline sparse penalty writeback + exact shard max_l & lowest-ID best_gid
    float bv = -INFINITY; int bi = 0x7FFFFFFF;
    if (!has_pen) {
        if ((vn & 3) == 0 && (ld & 3) == 0) {
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            const int vn4 = vn >> 2;
            for (int c4 = tid; c4 < vn4; c4 += 256) {
                const float4 q = lr4[c4];
                const int g0 = v0 + (c4 << 2);
                if (q.x > bv || (q.x == bv && g0     < bi)) { bv = q.x; bi = g0; }
                if (q.y > bv || (q.y == bv && g0 + 1 < bi)) { bv = q.y; bi = g0 + 1; }
                if (q.z > bv || (q.z == bv && g0 + 2 < bi)) { bv = q.z; bi = g0 + 2; }
                if (q.w > bv || (q.w == bv && g0 + 3 < bi)) { bv = q.w; bi = g0 + 3; }
            }
        } else {
            for (int c = tid; c < vn; c += 256) {
                const float v = lr[c]; const int gid = v0 + c;
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        }
    } else {
        const int32_t* lh = lane_hist + (size_t)sm_lane * hist_stride;
        const int np = sm_n_pfx;
        const uint32_t bloom = sm_pfx_bloom;
        if ((vn & 3) == 0 && (ld & 3) == 0 && (hist_stride & 3) == 0) {
            float4* lr4 = reinterpret_cast<float4*>(lr);
            const int4* lh4 = reinterpret_cast<const int4*>(lh);
            const int vn4 = vn >> 2;
            for (int c4 = tid; c4 < vn4; c4 += 256) {
                float4 q = lr4[c4];
                int4 hc = lh4[c4];
                const int g0 = v0 + (c4 << 2);
                if (__builtin_expect((bloom & (1u << (c4 & 31))) != 0u, 0)) {
                    for (int j = 0; j < np; ++j) {
                        const int gt = sm_pfx_toks[j];
                        if (gt == g0)     hc.x += 1;
                        if (gt == g0 + 1) hc.y += 1;
                        if (gt == g0 + 2) hc.z += 1;
                        if (gt == g0 + 3) hc.w += 1;
                    }
                }
                if (__builtin_expect((hc.x | hc.y | hc.z | hc.w) != 0, 0)) {
                    q.x = mc5_penalize_one(q.x, hc.x, rep_pen, freq_pen, pres_pen);
                    q.y = mc5_penalize_one(q.y, hc.y, rep_pen, freq_pen, pres_pen);
                    q.z = mc5_penalize_one(q.z, hc.z, rep_pen, freq_pen, pres_pen);
                    q.w = mc5_penalize_one(q.w, hc.w, rep_pen, freq_pen, pres_pen);
                    lr4[c4] = q;
                }
                if (q.x > bv || (q.x == bv && g0     < bi)) { bv = q.x; bi = g0; }
                if (q.y > bv || (q.y == bv && g0 + 1 < bi)) { bv = q.y; bi = g0 + 1; }
                if (q.z > bv || (q.z == bv && g0 + 2 < bi)) { bv = q.z; bi = g0 + 2; }
                if (q.w > bv || (q.w == bv && g0 + 3 < bi)) { bv = q.w; bi = g0 + 3; }
            }
        } else {
            for (int c = tid; c < vn; c += 256) {
                const int gid = v0 + c;
                int cnt = lh[c];
                for (int j = 0; j < np; ++j) if (sm_pfx_toks[j] == gid) cnt += 1;
                float v = lr[c];
                if (cnt > 0) { v = mc5_penalize_one(v, cnt, rep_pen, freq_pen, pres_pen); lr[c] = v; }
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        sm_v[0] = mv; sm_i[0] = mi; sm_cnt = 0;
    }
    __syncthreads();

    const float max_v = sm_v[0];
    const int best_id = sm_i[0];
    const float raw_it = (row_inv_temp != nullptr) ? row_inv_temp[row] : scalar_inv_temp;
    if (raw_it <= 0.0f) {
        if (tid == 0) {
            const double one = 1.0;
            dst[0] = max_v;
            dst[1] = __int_as_float(best_id);
            dst[2] = __int_as_float(__double2loint(one));
            dst[3] = __int_as_float(__double2hiint(one));
            dst[4] = max_v;
            dst[5] = __int_as_float(0);
        }
        return;
    }
    const float it = raw_it;

    // Pass 2: fast hardware SFU `__expf` FP32 sum_exp (no 1:64 FP64 inner loop on sm_121a!) + 31-bucket histogram
    float se_f = 0.0f;
    auto accum_one = [&](float v) {
        const float gap = __fmul_rn(__fsub_rn(max_v, v), it);
        if (gap < 24.0f) {
            se_f = __fadd_rn(se_f, __expf(-gap));
            if (gap < 15.5f) {
                const int b = max(0, min(30, (int)(gap * 2.0f)));
                atomicAdd(&sm_hist[b], 1);
            }
        }
    };
    if ((vn & 3) == 0 && (ld & 3) == 0) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int vn4 = vn >> 2;
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 q = lr4[c4];
            accum_one(q.x); accum_one(q.y); accum_one(q.z); accum_one(q.w);
        }
    } else {
        for (int c = tid; c < vn; c += 256) accum_one(lr[c]);
    }
    se_f = mc5_warp_sum(se_f);
    if (lane == 0) sm_d[warp] = (double)se_f;
    __syncthreads();

    if (tid == 0) {
        double sum_d = sm_d[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) sum_d += sm_d[w];
        sm_d[0] = sum_d;
        if (vn <= k_loc) {
            sm_cut = -INFINITY;
        } else {
            int cum = 0, b_full = -1;
            for (int b = 0; b < 31; ++b) {
                if (cum + sm_hist[b] <= k_loc) { cum += sm_hist[b]; b_full = b; }
                else break;
            }
            sm_cut = (b_full < 0) ? (max_v + 1.0f) : (max_v - (0.5f * (float)(b_full + 1)) / it);
        }
    }
    __syncthreads();

    const float cut = sm_cut;
    if (cut == -INFINITY) {
        for (int c = tid; c < vn; c += 256) {
            dst[6 + 2 * c + 0] = __int_as_float(v0 + c);
            dst[6 + 2 * c + 1] = lr[c];
        }
        if (tid == 0) sm_cnt = vn;
    } else if (cut <= max_v) {
        auto emit_one = [&](int c, float v) {
            if (v > cut) {
                const int idx = atomicAdd(&sm_cnt, 1);
                if (idx < k_loc) {
                    dst[6 + 2 * idx + 0] = __int_as_float(v0 + c);
                    dst[6 + 2 * idx + 1] = v;
                }
            }
        };
        if ((vn & 3) == 0 && (ld & 3) == 0) {
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            const int vn4 = vn >> 2;
            for (int c4 = tid; c4 < vn4; c4 += 256) {
                const float4 q = lr4[c4]; const int c0 = c4 << 2;
                emit_one(c0 + 0, q.x); emit_one(c0 + 1, q.y);
                emit_one(c0 + 2, q.z); emit_one(c0 + 3, q.w);
            }
        } else {
            for (int c = tid; c < vn; c += 256) emit_one(c, lr[c]);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const double sum_d = sm_d[0];
        int final_cnt = sm_cnt;
        float final_cut = cut;
        if (final_cnt > k_loc) { final_cnt = 0; final_cut = max_v + 1.0f; }
        dst[0] = max_v;
        dst[1] = __int_as_float(best_id);
        dst[2] = __int_as_float(__double2loint(sum_d));
        dst[3] = __int_as_float(__double2hiint(sum_d));
        dst[4] = final_cut;
        dst[5] = __int_as_float(final_cnt);
    }
}

// 6. DWarp Base-Logit Local Top-S Extractor (`uint2[rows, s_loc] = {gid, bitcast(logit)}`)
//    Guaranteed to fill up to `s_loc <= 64` highest base logits from `[v0, v0+vn)` for 1-RTT AllGather!
//    Grid: (rows, 1, 1), Block: 256. Zero `.local` stack frames!
extern "C" __global__ void __launch_bounds__(256) mc5_dwarp_top_s_extract(
    const float* __restrict__ logits, // [rows][ld] F32
    uint2* __restrict__ out_cand,     // [rows][s_loc] uint2 = {gid, bitcast(val)} (unused slots: gid = 0xFFFFFFFF)
    int rows, int ld, int v0, int vn, int s_loc
) {
    MC5_PDL_ENTRY();
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ int   sm_hist[32];
    __shared__ float sm_cut;
    __shared__ int   sm_cnt;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * ld;
    uint2* dst = out_cand + (size_t)row * s_loc;

    if (tid < 32) sm_hist[tid] = 0;
    for (int i = tid; i < s_loc; i += 256) dst[i] = make_uint2(0xFFFFFFFFu, __float_as_uint(-INFINITY));

    float bv = -INFINITY; int bi = 0x7FFFFFFF;
    for (int c = tid; c < vn; c += 256) {
        const float v = lr[c]; const int gid = v0 + c;
        if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        sm_v[0] = mv; sm_i[0] = mi; sm_cnt = 0;
    }
    __syncthreads();
    const float max_v = sm_v[0];
    const int best_id = sm_i[0];

    for (int c = tid; c < vn; c += 256) {
        const float gap = __fsub_rn(max_v, lr[c]);
        if (gap < 15.5f) {
            const int b = max(0, min(30, (int)(gap * 2.0f)));
            atomicAdd(&sm_hist[b], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (vn <= s_loc) {
            sm_cut = -INFINITY;
        } else {
            int cum = 0, b_full = -1;
            for (int b = 0; b < 31; ++b) {
                if (cum + sm_hist[b] <= s_loc) { cum += sm_hist[b]; b_full = b; }
                else break;
            }
            sm_cut = (b_full < 0) ? (max_v - 0.001f) : (max_v - 0.5f * (float)(b_full + 1));
        }
    }
    __syncthreads();

    const float cut = sm_cut;
    for (int c = tid; c < vn; c += 256) {
        const float v = lr[c];
        if (cut == -INFINITY || v > cut) {
            const int idx = atomicAdd(&sm_cnt, 1);
            if (idx < s_loc) dst[idx] = make_uint2((uint32_t)(v0 + c), __float_as_uint(v));
        }
    }
    __syncthreads();
    if (tid == 0 && sm_cnt == 0 && s_loc > 0) {
        dst[0] = make_uint2((uint32_t)best_id, __float_as_uint(max_v));
    }
}
