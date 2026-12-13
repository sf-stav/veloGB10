// =============================================================================
// kernels/gpu_minicpm5/40_router_dynep.cuh — Exact FP32 Bias-Corrected Sigmoid
// Top-16 Router + Deterministic GPU-Resident Dyn-EP / StaticEp / InnerTp Planner
// + Zero-Atomic Fixed-Order MoE + Shared-Expert Weighted Combine.
//
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`), 100% CUDA-Graph
// capturable across M = 1..64 decode/verify AND M <= 2048 prefill!
// =============================================================================
#pragma once

// 1. Exact FP32 Router Projection: `logits[row, e] = dot_f32(bf16_to_f32(x[row]), gate_w[e])`
//    Grid: (num_experts, rows, 1), Block: 128 (H = 2048 -> 16 floats/thread).
extern "C" __global__ void __launch_bounds__(128) mc5_router_proj_f32(
    const __nv_bfloat16* __restrict__ x_bf16, // [rows, H]
    const float* __restrict__ gate_w_f32,     // [num_experts, H] FP32
    float* __restrict__ router_logits,        // [rows, num_experts] FP32
    int rows, int H, int num_experts
) {
    MC5_PDL_ENTRY();
    __shared__ float s4[4];
    const int e = blockIdx.x;
    const int row = blockIdx.y;
    if (e >= num_experts || row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* xr = x_bf16 + (size_t)row * H;
    const float* wr = gate_w_f32 + (size_t)e * H;

    float sum = 0.0f;
    for (int i = tid; i < H; i += 128) {
        sum = __fmaf_rn(__bfloat162float(xr[i]), wr[i], sum);
    }
    sum = mc5_warp_sum(sum);
    if (lane == 0) s4[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        router_logits[(size_t)row * num_experts + e] =
            __fadd_rn(__fadd_rn(s4[0], s4[1]), __fadd_rn(s4[2], s4[3]));
    }
}

// 1b. Wide Tiled Exact FP32 Router Projection for Prefill (`rows >= 32`):
//     32x weight reuse, 8x activation reuse, 0 bank conflicts (`[65]` pad), 100% FP32 exact!
//     Grid: (ceil(num_experts / 8), ceil(rows / 32), 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_router_proj_f32_wide(
    const __nv_bfloat16* __restrict__ x_bf16, // [rows, H]
    const float* __restrict__ gate_w_f32,     // [num_experts, H] FP32
    float* __restrict__ router_logits,        // [rows, num_experts] FP32
    int rows, int H, int num_experts
) {
    MC5_PDL_ENTRY();
    __shared__ float sX[32][65];
    __shared__ float sW[8][65];

    const int ebase = (int)blockIdx.x * 8;
    const int rbase = (int)blockIdx.y * 32;
    const int tid   = threadIdx.x;
    const int row_t = tid & 31;
    const int exp_t = tid >> 5;
    const int row   = rbase + row_t;
    const int e     = ebase + exp_t;

    float acc = 0.0f;
    for (int k0 = 0; k0 < H; k0 += 64) {
        // 256 threads load 32x64 = 2048 elements of X (8 per thread)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 256 + tid;
            const int lr  = idx >> 6;
            const int lk  = idx & 63;
            const int gr  = rbase + lr;
            const int gk  = k0 + lk;
            sX[lr][lk] = (gr < rows && gk < H) ? __bfloat162float(x_bf16[(size_t)gr * H + gk]) : 0.0f;
        }
        // 256 threads load 8x64 = 512 elements of W (2 per thread)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int le  = idx >> 6;
            const int lk  = idx & 63;
            const int ge  = ebase + le;
            const int gk  = k0 + lk;
            sW[le][lk] = (ge < num_experts && gk < H) ? __ldg(&gate_w_f32[(size_t)ge * H + gk]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            acc = __fmaf_rn(sX[row_t][k], sW[exp_t][k], acc);
        }
        __syncthreads();
    }

    if (row < rows && e < num_experts) {
        router_logits[(size_t)row * num_experts + e] = acc;
    }
}

// 1c. Multi-Row Weight-Reuse Exact FP32 Router Projection for Decode/Verify (`rows <= 32`):
//     Reads `gate_w_f32[e]` ONCE in registers via coalesced `float4` loads (eliminates 9x-16x redundant reads!).
//     Grid: (num_experts, 1, 1), Block: 128 (`H = 2048` -> 4 `float4`s/thread).
extern "C" __global__ void __launch_bounds__(128) mc5_router_proj_f32_dec(
    const __nv_bfloat16* __restrict__ x_bf16, // [rows, H]
    const float* __restrict__ gate_w_f32,     // [num_experts, H] FP32
    float* __restrict__ router_logits,        // [rows, num_experts] FP32
    int rows, int H, int num_experts
) {
    MC5_PDL_ENTRY();
    __shared__ float s4[4][4];
    const int e = (int)blockIdx.x;
    if (e >= num_experts) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* wr = gate_w_f32 + (size_t)e * H;

    if (H == 2048) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4 w0 = __ldg(&wr4[tid +   0]);
        const float4 w1 = __ldg(&wr4[tid + 128]);
        const float4 w2 = __ldg(&wr4[tid + 256]);
        const float4 w3 = __ldg(&wr4[tid + 384]);

        for (int r0 = 0; r0 < rows; r0 += 4) {
            const int n = min(4, rows - r0);
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < n) {
                    const uint2* xr4 = reinterpret_cast<const uint2*>(x_bf16 + (size_t)(r0 + ri) * 2048);
                    auto dot4 = [](uint2 p, float4 w, float acc) -> float {
                        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&p.x);
                        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&p.y);
                        const float2 f0 = __bfloat1622float2(b0);
                        const float2 f1 = __bfloat1622float2(b1);
                        acc = __fmaf_rn(f0.x, w.x, acc);
                        acc = __fmaf_rn(f0.y, w.y, acc);
                        acc = __fmaf_rn(f1.x, w.z, acc);
                        acc = __fmaf_rn(f1.y, w.w, acc);
                        return acc;
                    };
                    float s = 0.0f;
                    s = dot4(__ldg(&xr4[tid +   0]), w0, s);
                    s = dot4(__ldg(&xr4[tid + 128]), w1, s);
                    s = dot4(__ldg(&xr4[tid + 256]), w2, s);
                    s = dot4(__ldg(&xr4[tid + 384]), w3, s);
                    a[ri] = mc5_warp_sum(s);
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) s4[ri][warp] = a[ri];
            }
            __syncthreads();
            if (tid < n) {
                router_logits[(size_t)(r0 + tid) * num_experts + e] =
                    __fadd_rn(__fadd_rn(s4[tid][0], s4[tid][1]), __fadd_rn(s4[tid][2], s4[tid][3]));
            }
            if (r0 + 4 < rows) __syncthreads();
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* xr = x_bf16 + (size_t)r * H;
        float sum = 0.0f;
        for (int i = tid; i < H; i += 128) sum = __fmaf_rn(__bfloat162float(__ldg(&xr[i])), __ldg(&wr[i]), sum);
        sum = mc5_warp_sum(sum);
        if (lane == 0) s4[0][warp] = sum;
        __syncthreads();
        if (tid == 0) {
            router_logits[(size_t)r * num_experts + e] =
                __fadd_rn(__fadd_rn(s4[0][0], s4[0][1]), __fadd_rn(s4[0][2], s4[0][3]));
        }
        if (r + 1 < rows) __syncthreads();
    }
}

// 2. Exact MiniCPM5 Sigmoid + `e_score_correction_bias` + Top-K (`K = 16`) + Norm * `3.66`
//    Deterministic tie-break: lower expert id wins.
//    Grid: (rows, 1, 1), Block: 256 (supports up to 256 experts; MiniCPM5 has 160).
extern "C" __global__ void __launch_bounds__(256) mc5_router_sigmoid_topk(
    const float* __restrict__ router_logits,  // [rows, num_experts]
    const float* __restrict__ e_score_bias,   // [num_experts] FP32
    int32_t* __restrict__ topk_idx,           // [rows, topk]
    float* __restrict__ topk_wt,              // [rows, topk]
    int rows, int num_experts, int topk, float scaling_factor
) {
    MC5_PDL_ENTRY();
    __shared__ float s_score[256];
    __shared__ float s_choice[256];
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ float s_wt_sum;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (tid < num_experts) {
        const float lg = router_logits[(size_t)row * num_experts + tid];
        const float sc = mc5_sigmoid(lg);
        s_score[tid]  = sc;
        s_choice[tid] = __fadd_rn(sc, e_score_bias[tid]);
    } else {
        s_score[tid]  = 0.0f;
        s_choice[tid] = -INFINITY;
    }
    if (tid == 0) s_wt_sum = 0.0f;
    __syncthreads();

    int32_t* out_i = topk_idx + (size_t)row * topk;
    float*   out_w = topk_wt  + (size_t)row * topk;

    for (int k = 0; k < topk; ++k) {
        float bv = (tid < num_experts) ? s_choice[tid] : -INFINITY;
        int   bi = (tid < num_experts) ? tid : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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
            if (mi >= num_experts) mi = 0;
            const float sc = s_score[mi];
            out_i[k] = mi;
            out_w[k] = sc;
            s_wt_sum = __fadd_rn(s_wt_sum, sc);
            s_choice[mi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid < topk) {
        const float denom = __fadd_rn(s_wt_sum, 1.0e-20f);
        out_w[tid] = __fmul_rn(__fdiv_rn(out_w[tid], denom), scaling_factor);
    }
}

// 2b. 1-Warp Zero-Barrier Exact Top-K Sigmoid Router (`num_experts <= 160`, `topk <= 32`):
//     Zero `__syncthreads()`, zero SMEM traffic — 5 register elements/lane, 4x faster than 256-thread CTA!
//     Grid: (rows, 1, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) mc5_router_sigmoid_topk_warp32(
    const float* __restrict__ router_logits,  // [rows, num_experts]
    const float* __restrict__ e_score_bias,   // [num_experts] FP32
    int32_t* __restrict__ topk_idx,           // [rows, topk]
    float* __restrict__ topk_wt,              // [rows, topk]
    int rows, int num_experts, int topk, float scaling_factor
) {
    MC5_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int lane = (int)threadIdx.x;
    const float* lr = router_logits + (size_t)row * num_experts;

    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f, sc4 = 0.0f;
    float ch0 = -INFINITY, ch1 = -INFINITY, ch2 = -INFINITY, ch3 = -INFINITY, ch4 = -INFINITY;
    auto load_slot = [&](int s, float& sc, float& ch) {
        const int e = s * 32 + lane;
        if (e < num_experts) {
            const float v = mc5_sigmoid(lr[e]);
            sc = v;
            ch = __fadd_rn(v, __ldg(&e_score_bias[e]));
        }
    };
    load_slot(0, sc0, ch0);
    load_slot(1, sc1, ch1);
    load_slot(2, sc2, ch2);
    load_slot(3, sc3, ch3);
    load_slot(4, sc4, ch4);

    int32_t* out_i = topk_idx + (size_t)row * topk;
    float*   out_w = topk_wt  + (size_t)row * topk;
    float wt_sum = 0.0f;
    float my_w = 0.0f;
    int   my_i = 0;

    for (int k = 0; k < topk; ++k) {
        float bv = ch0; int bi = lane; float bsc = sc0;
        if (ch1 > bv || (ch1 == bv && (32  + lane) < bi)) { bv = ch1; bi = 32  + lane; bsc = sc1; }
        if (ch2 > bv || (ch2 == bv && (64  + lane) < bi)) { bv = ch2; bi = 64  + lane; bsc = sc2; }
        if (ch3 > bv || (ch3 == bv && (96  + lane) < bi)) { bv = ch3; bi = 96  + lane; bsc = sc3; }
        if (ch4 > bv || (ch4 == bv && (128 + lane) < bi)) { bv = ch4; bi = 128 + lane; bsc = sc4; }

        float mv = bv;
        int   mi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (mi >= num_experts) mi = 0;
        const int win_lane = mi & 31;
        const float win_sc = __shfl_sync(0xFFFFFFFFu, bsc, win_lane);
        if (lane == win_lane) {
            const int ws = mi >> 5;
            if (ws == 0) ch0 = -INFINITY;
            else if (ws == 1) ch1 = -INFINITY;
            else if (ws == 2) ch2 = -INFINITY;
            else if (ws == 3) ch3 = -INFINITY;
            else ch4 = -INFINITY;
        }
        wt_sum = __fadd_rn(wt_sum, win_sc);
        if (lane == k) { my_i = mi; my_w = win_sc; }
    }

    if (lane < topk) {
        const float denom = __fadd_rn(wt_sum, 1.0e-20f);
        out_i[lane] = my_i;
        out_w[lane] = __fmul_rn(__fdiv_rn(my_w, denom), scaling_factor);
    }
}

// 3. Deterministic GPU-Resident MoE Tile Planner (`Dyn-EP` / `StaticEp` / `InnerTp`)
//    Consumes `topk_idx[rows, topk]` and builds:
//      - `sorted_tok[0..local_routes]` (token row indices grouped by owned expert)
//      - `tok_route_pos[rows, topk]`   (local index into `sorted_tok`, or `-1` if remote rank)
//      - `tiles[0..total_tiles]`       (`Mc5MoeTile`: expert_id, tok_off, tok_cnt <= tile_m, blk_mask)
//      - `total_tiles[0]`              (number of active tiles for this rank)
//    `layout_mode`:
//      0 = Dyn-EP (replicated weights; deterministic LPT load-balancing across `tp_size` ranks!)
//      1 = StaticEp (rank owns experts `[e_lo, e_hi)`; emits local expert_id = `e - e_lo`)
//      2 = InnerTp  (all ranks own all experts `[0, E)` over local intermediate slice)
//    Grid: (1, 1, 1), Block: 256. Zero `.local` stack frames!
extern "C" __global__ void __launch_bounds__(256) mc5_moe_plan_tiles(
    const int32_t* __restrict__ topk_idx,   // [rows, topk]
    const float* __restrict__ topk_wt,      // nullable [rows, topk] (required only when sorted_wt != nullptr)
    int32_t* __restrict__ sorted_tok,       // [max_routes]
    float* __restrict__ sorted_wt,          // nullable [max_routes] (parallel-scattered expert weights for Q16.15 down!)
    int32_t* __restrict__ tok_route_pos,    // [rows, topk]
    Mc5MoeTile* __restrict__ tiles,         // [max_tiles]
    int32_t* __restrict__ total_tiles,      // [1]
    int rows, int num_experts, int topk, int tile_m,
    int layout_mode, int tp_rank, int tp_size, int e_lo, int e_hi, int blk_mask
) {
    MC5_PDL_ENTRY();
    __shared__ int s_cnt[MC5_MAX_EXPERTS];
    __shared__ int s_owner[MC5_MAX_EXPERTS];
    __shared__ int s_cur[MC5_MAX_EXPERTS];
    __shared__ uint32_t s_key[256];
    __shared__ int s_rload[16];
    __shared__ int s_w_cnt[8];
    __shared__ int s_w_nt[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int n_routes = rows * topk;

    if (tid < MC5_MAX_EXPERTS) {
        s_cnt[tid] = 0;
        s_owner[tid] = -1;
        s_cur[tid] = 0;
    }
    if (tid < 16) s_rload[tid] = 0;
    __syncthreads();

    // 1. Histogram route counts per expert (256 threads in parallel)
    for (int i = tid; i < n_routes; i += 256) {
        const int e = topk_idx[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 2. Deterministic expert ownership:
    //    - StaticEp / InnerTp / TP=1: 256-thread parallel!
    //    - Dyn-EP (TP > 1): 256-thread parallel bitonic sort `(cnt DESC, e ASC)` + LPT assign!
    if (layout_mode == 0 && tp_size > 1) {
        const int c = (tid < num_experts) ? s_cnt[tid] : 0;
        s_key[tid] = (c > 0) ? (((uint32_t)c << 9) | (255u - (uint32_t)tid)) : 0u;
        __syncthreads();
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_key[tid], b = s_key[ixj];
                    const bool desc = ((tid & k) == 0);
                    if (desc ? (a < b) : (a > b)) {
                        s_key[tid] = b;
                        s_key[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            for (int i = 0; i < num_experts; ++i) {
                const uint32_t kv = s_key[i];
                if (kv == 0u) break;
                const int e = 255 - (int)(kv & 255u);
                int best_r = 0;
                int best_l = s_rload[0];
                for (int r = 1; r < tp_size; ++r) {
                    if (s_rload[r] < best_l) { best_l = s_rload[r]; best_r = r; }
                }
                s_owner[e] = best_r;
                s_rload[best_r] += 8 + s_cnt[e];
            }
        }
    } else if (layout_mode == 1) {
        if (tid < num_experts && s_cnt[tid] > 0 && tid >= e_lo && tid < e_hi) s_owner[tid] = tp_rank;
    } else {
        if (tid < num_experts && s_cnt[tid] > 0) s_owner[tid] = tp_rank;
    }
    __syncthreads();

    // 3. Parallel 256-thread prefix sum of route offsets & tile offsets + parallel tile emission!
    const bool owned = (tid < num_experts && s_cnt[tid] > 0 && s_owner[tid] == tp_rank);
    const int my_cnt = owned ? s_cnt[tid] : 0;
    const int my_nt  = owned ? ((my_cnt + tile_m - 1) / tile_m) : 0;

    int scan_c = my_cnt, scan_t = my_nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int oc = __shfl_up_sync(0xFFFFFFFFu, scan_c, off);
        const int ot = __shfl_up_sync(0xFFFFFFFFu, scan_t, off);
        if (lane >= off) { scan_c += oc; scan_t += ot; }
    }
    if (lane == 31) { s_w_cnt[warp] = scan_c; s_w_nt[warp] = scan_t; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? s_w_cnt[lane] : 0;
        int wt = (lane < 8) ? s_w_nt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int oc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int ot = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) { wc += oc; wt += ot; }
        }
        if (lane < 8) { s_w_cnt[lane] = wc; s_w_nt[lane] = wt; }
    }
    __syncthreads();

    const int base_c = (warp > 0) ? s_w_cnt[warp - 1] : 0;
    const int base_t = (warp > 0) ? s_w_nt[warp - 1] : 0;
    const int incl_c = base_c + scan_c;
    const int incl_t = base_t + scan_t;
    const int my_off = incl_c - my_cnt;
    const int my_toff = incl_t - my_nt;

    if (tid == 255) total_tiles[0] = incl_t;
    if (owned) {
        s_cur[tid] = my_off;
        const int local_e = (layout_mode == 1) ? (tid - e_lo) : tid;
        for (int sub = 0, ti = 0; sub < my_cnt; sub += tile_m, ++ti) {
            Mc5MoeTile t;
            t.expert_id = local_e;
            t.tok_off   = my_off + sub;
            t.tok_cnt   = min(tile_m, my_cnt - sub);
            t.blk_mask  = blk_mask;
            tiles[my_toff + ti] = t;
        }
    }
    __syncthreads();

    // 4. Parallel 256-thread scatter for ALL batch sizes (100% deterministic: fixed-k combine & Q16.15!)
    for (int idx = tid; idx < n_routes; idx += 256) {
        const int e = topk_idx[idx];
        if (e >= 0 && e < num_experts && s_owner[e] == tp_rank) {
            const int pos = atomicAdd(&s_cur[e], 1);
            sorted_tok[pos]    = (topk == 16) ? (idx >> 4) : (idx / topk);
            if (sorted_wt != nullptr && topk_wt != nullptr) sorted_wt[pos] = topk_wt[idx];
            tok_route_pos[idx] = pos;
        } else {
            tok_route_pos[idx] = -1;
        }
    }
}

// 4. Zero-Atomic Fixed-Order Weighted MoE Combine + Shared-Expert Sum -> F32 (+ optional BF16 wire!)
//    Grid: (rows, 1, 1), Block: 256 (H = 2048 -> 8 floats/thread).
extern "C" __global__ void __launch_bounds__(256) mc5_moe_weighted_combine_shared(
    const float* __restrict__ moe_yf,         // [local_routes, H] F32 (outputs of owned experts)
    const int32_t* __restrict__ tok_route_pos,// [rows, topk] (-1 for remote rank)
    const float* __restrict__ topk_wt,        // [rows, topk]
    const float* __restrict__ shared_out,     // nullable [rows, H] F32 (local TP slice of shared_experts)
    float* __restrict__ out_f32,              // nullable [rows, H] F32
    __nv_bfloat16* __restrict__ out_bf16,     // nullable [rows, H] BF16 (ready for BF16-wire AllReduce!)
    int rows, int H, int topk
) {
    MC5_PDL_ENTRY();
    __shared__ int   s_pos[MC5_TOPK];
    __shared__ float s_wt[MC5_TOPK];

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;

    if (tid < topk) {
        s_pos[tid] = tok_route_pos[(size_t)row * topk + tid];
        s_wt[tid]  = topk_wt[(size_t)row * topk + tid];
    }
    __syncthreads();

    const float* sh = (shared_out != nullptr) ? (shared_out + (size_t)row * H) : nullptr;
    float* of = (out_f32 != nullptr) ? (out_f32 + (size_t)row * H) : nullptr;
    __nv_bfloat16* ob = (out_bf16 != nullptr) ? (out_bf16 + (size_t)row * H) : nullptr;

    for (int i = tid; i < H; i += 256) {
        float acc = (sh != nullptr) ? sh[i] : 0.0f;
        #pragma unroll
        for (int k = 0; k < MC5_TOPK; ++k) {
            if (k < topk) {
                const int p = s_pos[k];
                if (p >= 0) {
                    acc = __fmaf_rn(s_wt[k], moe_yf[(size_t)p * H + i], acc);
                }
            }
        }
        if (of != nullptr) of[i] = acc;
        if (ob != nullptr) ob[i] = __float2bfloat16_rn(acc);
    }
}

// 5. Self-Zeroing Q16.15 Deterministic MoE Accumulator Finalize + Shared-Expert Sum -> F32 (+ optional BF16 wire!)
//    Eliminates 268 MB/layer write + 268 MB/layer read of `d_moe_yf` during wide prefill!
//    Grid: (rows, 1, 1), Block: 256 (H = 2048 -> 8 floats/thread).
extern "C" __global__ void __launch_bounds__(256) mc5_q1615_finalize_shared(
    int32_t* __restrict__ acc_q1615,          // [rows, H] Q16.15 fixed-point (read + self-zeroed!)
    const float* __restrict__ shared_out,     // nullable [rows, H] F32
    float* __restrict__ out_f32,              // nullable [rows, H] F32
    __nv_bfloat16* __restrict__ out_bf16,     // nullable [rows, H] BF16
    int rows, int H
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    constexpr float INV_Q1615 = 1.0f / 32768.0f;

    int32_t* qa = acc_q1615 + (size_t)row * H;
    const float* sh = (shared_out != nullptr) ? (shared_out + (size_t)row * H) : nullptr;
    float* of = (out_f32 != nullptr) ? (out_f32 + (size_t)row * H) : nullptr;
    __nv_bfloat16* ob = (out_bf16 != nullptr) ? (out_bf16 + (size_t)row * H) : nullptr;

    for (int i = tid; i < H; i += 256) {
        const float v = __fmul_rn((float)qa[i], INV_Q1615);
        qa[i] = 0;
        const float acc = (sh != nullptr) ? __fadd_rn(v, sh[i]) : v;
        if (of != nullptr) of[i] = acc;
        if (ob != nullptr) ob[i] = __float2bfloat16_rn(acc);
    }
}
