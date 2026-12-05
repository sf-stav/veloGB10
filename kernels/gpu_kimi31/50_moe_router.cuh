#pragma once
// gpu_kimi31/50_moe_router.cuh — Kimi-K3.1 896-expert sigmoid + e_score_correction_bias top-16 router.
//
// Exact match to Kimi-K3.1 config:
//   - num_experts = 896 (or 224 for pruned75), num_experts_per_token = 16
//   - moe_router_activation_func = "sigmoid", topk_method = "noaux_tc", num_expert_group = 1
//   - Selection score = sigmoid(logit) + e_score_correction_bias[e]
//   - Routing weight = sigmoid(logit) (unbiased!), renormalized so sum(weights) = routed_scaling_factor (1.0)
//
// Parallel 256-thread top-K router (E <= 1024, topk = 16):
//   Replaces single-thread 16*896 serial loop (~40 us) with warp/block parallel argmax (~2 us),
//   preserving exact deterministic smaller-expert-ID tie-breaking!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_moe_router_topk(
        const __nv_bfloat16* __restrict__ logits,  // [M, E]
        const float* __restrict__ bias,            // [E] F32 (e_score_correction_bias)
        int* __restrict__ out_ids,                 // [M, topk]
        float* __restrict__ out_w,                 // [M, topk]
        int M, int E, int topk, float scaling_factor) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Each thread holds up to 4 experts in registers (4 * 256 = 1024 >= 896)
    float my_sc[4];
    float my_pr[4];
    int my_id[4];
    const __nv_bfloat16* lr = logits + (size_t)row * E;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 256;
        if (e < E) {
            const float v = __bfloat162float(lr[e]);
            const float p = 1.0f / (1.0f + expf(-v));
            my_pr[i] = p;
            my_sc[i] = p + bias[e];
            my_id[i] = e;
        } else {
            my_pr[i] = 0.0f;
            my_sc[i] = -1e30f;
            my_id[i] = E;
        }
    }

    __shared__ float s_val[8];
    __shared__ float s_pr[8];
    __shared__ int s_idx[8];
    __shared__ int s_win_e;
    __shared__ float s_win_w[32];
    __shared__ float s_inv;

    int* ids = out_ids + (size_t)row * topk;
    float* ws = out_w + (size_t)row * topk;

    for (int k = 0; k < topk; ++k) {
        // 1. Thread-local best across 4 register slots (exact smaller-ID tie-break)
        float bs = my_sc[0];
        float bp = my_pr[0];
        int be = my_id[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (my_sc[i] > bs || (my_sc[i] == bs && my_id[i] < be)) {
                bs = my_sc[i];
                bp = my_pr[i];
                be = my_id[i];
            }
        }
        // 2. Warp-level argmax reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            if (os > bs || (os == bs && oe < be)) {
                bs = os;
                bp = op;
                be = oe;
            }
        }
        if (lane == 0) {
            s_val[warp] = bs;
            s_pr[warp] = bp;
            s_idx[warp] = be;
        }
        __syncthreads();
        // 3. Block-level argmax across 8 warps
        if (tid == 0) {
            float gs = s_val[0];
            float gp = s_pr[0];
            int ge = s_idx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > gs || (s_val[w] == gs && s_idx[w] < ge)) {
                    gs = s_val[w];
                    gp = s_pr[w];
                    ge = s_idx[w];
                }
            }
            ids[k] = ge;
            s_win_w[k] = gp;
            s_win_e = ge;
        }
        __syncthreads();
        // 4. Mask winning expert in its owning thread's register slot
        const int win_e = s_win_e;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (my_id[i] == win_e) my_sc[i] = -1e30f;
        }
    }

    if (tid == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < topk; ++k) sum_w += s_win_w[k];
        s_inv = (sum_w > 1e-20f) ? (scaling_factor / sum_w) : (scaling_factor / (float)topk);
    }
    __syncthreads();
    if (tid < topk) {
        ws[tid] = s_win_w[tid] * s_inv;
    }
}
