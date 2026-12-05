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
    int32_t* __restrict__ sorted_tok,       // [max_routes]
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
    __shared__ int s_order[MC5_MAX_EXPERTS];
    __shared__ int s_rload[16];

    const int tid = threadIdx.x;
    const int n_routes = rows * topk;

    if (tid < num_experts) {
        s_cnt[tid] = 0;
        s_owner[tid] = -1;
        s_cur[tid] = 0;
    }
    if (tid < 16) s_rload[tid] = 0;
    __syncthreads();

    // 1. Histogram route counts per expert
    for (int i = tid; i < n_routes; i += 256) {
        const int e = topk_idx[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 2. Deterministic expert ownership + prefix offsets + tile emission (single thread, <= 160 items -> < 2 us!)
    if (tid == 0) {
        if (layout_mode == 0 && tp_size > 1) {
            // Replicated-Weights Dyn-EP: collect active experts, sort by (cnt DESC, id ASC), greedy LPT assign!
            int n_act = 0;
            for (int e = 0; e < num_experts; ++e) {
                if (s_cnt[e] > 0) s_order[n_act++] = e;
            }
            // Insertion sort on <= 160 active experts (deterministic, zero extra storage)
            for (int i = 1; i < n_act; ++i) {
                const int key_e = s_order[i];
                const int key_c = s_cnt[key_e];
                int j = i - 1;
                while (j >= 0) {
                    const int ej = s_order[j];
                    const int cj = s_cnt[ej];
                    if (cj < key_c || (cj == key_c && ej > key_e)) {
                        s_order[j + 1] = ej;
                        --j;
                    } else {
                        break;
                    }
                }
                s_order[j + 1] = key_e;
            }
            for (int i = 0; i < n_act; ++i) {
                const int e = s_order[i];
                int best_r = 0;
                int best_l = s_rload[0];
                for (int r = 1; r < tp_size; ++r) {
                    if (s_rload[r] < best_l) { best_l = s_rload[r]; best_r = r; }
                }
                s_owner[e] = best_r;
                // Weight cost = fixed weight-load cost (8) + per-token compute cost (cnt), so M=1 splits 2/rank
                // AND M=16..64 balances both unique weight reads and token-multiply work!
                s_rload[best_r] += 8 + s_cnt[e];
            }
        } else if (layout_mode == 1) {
            for (int e = 0; e < num_experts; ++e) {
                if (s_cnt[e] > 0 && e >= e_lo && e < e_hi) s_owner[e] = tp_rank;
            }
        } else {
            for (int e = 0; e < num_experts; ++e) {
                if (s_cnt[e] > 0) s_owner[e] = tp_rank;
            }
        }

        // Prefix-sum offsets for THIS rank's owned experts and emit `Mc5MoeTile`s
        int running_off = 0;
        int nt = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int cnt = s_cnt[e];
            if (cnt > 0 && s_owner[e] == tp_rank) {
                s_cur[e] = running_off;
                const int local_e = (layout_mode == 1) ? (e - e_lo) : e;
                for (int sub = 0; sub < cnt; sub += tile_m) {
                    const int tc = min(tile_m, cnt - sub);
                    Mc5MoeTile t;
                    t.expert_id = local_e;
                    t.tok_off   = running_off + sub;
                    t.tok_cnt   = tc;
                    t.blk_mask  = blk_mask;
                    tiles[nt++] = t;
                }
                running_off += cnt;
            }
        }
        total_tiles[0] = nt;

        // Deterministic scatter in strict `(row ASC, k ASC)` order so `sorted_tok` order is 100% invariant!
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < topk; ++k) {
                const int idx = r * topk + k;
                const int e = topk_idx[idx];
                if (e >= 0 && e < num_experts && s_owner[e] == tp_rank) {
                    const int pos = s_cur[e]++;
                    sorted_tok[pos]    = r;
                    tok_route_pos[idx] = pos;
                } else {
                    tok_route_pos[idx] = -1;
                }
            }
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
