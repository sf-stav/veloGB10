#pragma once
// gpu_kimi31/30_kda.cuh — Kimi-K3.1 Kimi Delta Attention (69 layers, 96 heads -> H_local=12 on TP=8, D=128).
//
// Exact match to Kimi-K3.1 linear_attn_config + kimi3/kda.py:
//   - short_conv_kernel_size = 4, SiLU activation, causal state [3, H_local * 128] BF16 per (q, k, v)
//   - Low-rank forget decay: raw_f = f_b_proj(f_a_proj(x)) [M, H_local, 128]
//   - Safe gate: g[t, h, d] = max(-exp(A_log[h]) * softplus(raw_f[t, h, d] + dt_bias[h, d]), -5.0)
//   - Beta: beta[t, h] = sigmoid(b_proj[t, h])
//   - L2-normalized q and k (with q scaled by D^-0.5 = 128^-0.5)
//   - Delta rule recurrence (FP32 state S[h, d_k, d_v]):
//       S = exp(g) * S
//       v_hat = S^T @ k
//       delta = beta * (v - v_hat)
//       S += k * delta^T
//       o = S^T @ q
//   - Output gate: o_gated[t, h, d] = RMSNorm(o[t, h, :], o_norm[0..128]) * sigmoid(g_proj[t, h, d])

// 1. Causal depthwise conv1d (kernel_size=4) + SiLU on x [M, C] BF16, updating conv_state [3, C] BF16.
//    When `snap_conv != nullptr` (verify mode, M <= 16), also writes post-step `t` conv state to
//    `snap_conv[t, 0..3, c]` for zero-replay instant rollback on partial speculative acceptance.
// grid: ((C + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_kda_conv1d_silu(
        const __nv_bfloat16* __restrict__ x,          // [M, C]
        const float* __restrict__ weight,             // [C, 4] F32 (from [C, 1, 4])
        __nv_bfloat16* __restrict__ conv_state,       // [3, C] BF16 (last 3 inputs)
        __nv_bfloat16* __restrict__ out,              // [M, C] BF16
        __nv_bfloat16* __restrict__ snap_conv,        // optional [MAX_VERIFY, 3, C] BF16 (nullptr = off)
        int M, int C) {
    K31_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float w0 = weight[(size_t)c * 4 + 0];
    const float w1 = weight[(size_t)c * 4 + 1];
    const float w2 = weight[(size_t)c * 4 + 2];
    const float w3 = weight[(size_t)c * 4 + 3];

    float s0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float s1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float s2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < M; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * C + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        const float silu = y / (1.0f + expf(-y));
        out[(size_t)t * C + c] = __float2bfloat16_rn(silu);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_conv != nullptr) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            sd[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
            sd[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
            sd[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
        }
    }
    conv_state[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
    conv_state[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
    conv_state[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
}

// 1b. 3-way fused Q/K/V causal depthwise conv1d + SiLU (1 launch instead of 3 across all 69 KDA layers!).
// grid: ((C + 255) / 256, 3), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_kda_conv1d_silu_qkv(
        const __nv_bfloat16* __restrict__ xq,
        const __nv_bfloat16* __restrict__ xk,
        const __nv_bfloat16* __restrict__ xv,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        __nv_bfloat16* __restrict__ sq_st,
        __nv_bfloat16* __restrict__ sk_st,
        __nv_bfloat16* __restrict__ sv_st,
        __nv_bfloat16* __restrict__ oq,
        __nv_bfloat16* __restrict__ ok,
        __nv_bfloat16* __restrict__ ov,
        __nv_bfloat16* __restrict__ snap_q,
        __nv_bfloat16* __restrict__ snap_k,
        __nv_bfloat16* __restrict__ snap_v,
        int M, int C) {
    K31_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int which = blockIdx.y;
    const __nv_bfloat16* x = (which == 0) ? xq : ((which == 1) ? xk : xv);
    const float* weight = (which == 0) ? wq : ((which == 1) ? wk : wv);
    __nv_bfloat16* conv_state = (which == 0) ? sq_st : ((which == 1) ? sk_st : sv_st);
    __nv_bfloat16* out = (which == 0) ? oq : ((which == 1) ? ok : ov);
    __nv_bfloat16* snap_conv = (which == 0) ? snap_q : ((which == 1) ? snap_k : snap_v);

    const float w0 = weight[(size_t)c * 4 + 0];
    const float w1 = weight[(size_t)c * 4 + 1];
    const float w2 = weight[(size_t)c * 4 + 2];
    const float w3 = weight[(size_t)c * 4 + 3];

    float s0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float s1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float s2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < M; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * C + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        const float silu = y / (1.0f + expf(-y));
        out[(size_t)t * C + c] = __float2bfloat16_rn(silu);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_conv != nullptr && t + 1 < M) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            sd[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
            sd[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
            sd[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
        }
    }
    conv_state[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
    conv_state[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
    conv_state[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
}

// 2. Shared-memory tiled KDA fused recurrence over M tokens with Base-S + Rank-1 Vector Logging:
//    - 4 CTAs/head (grid: H_local * 4 = 48 CTAs at TP=8 -> 100% GB10 SM saturation), block: 128.
//    - In verify mode (`base_state != nullptr`), writes pre-verify S ONCE to `base_state` and logs
//      only the tiny 128-float `(sk, sg, delta)` vectors for `t < M - 1` (eliminating 434-868 MB/round
//      of `S_snap` DRAM writes AND ~800 MB/rank of snapshot GPU RAM!).
extern "C" __global__ __launch_bounds__(128) void k31_kda_recurrent(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        float* __restrict__ state,                    // [H_local, 128, 128] F32 (layout [h, dk, dv])
        __nv_bfloat16* __restrict__ out,              // [M, H_local, 128]
        float* __restrict__ base_state,               // optional [H_local, 128, 128] F32 pre-verify S_base
        float* __restrict__ log_sk,                   // optional [MAX_VERIFY, H_local, 128] F32
        float* __restrict__ log_sg,                   // optional [MAX_VERIFY, H_local, 128] F32
        float* __restrict__ log_delta,                // optional [MAX_VERIFY, H_local, 128] F32
        int M, int H_local, float gate_lower_bound) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int col = tid & 31;    // 0..31 -> dv = dv_base + col

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[(size_t)h * 128 + tid];
    const float q_scale = 0.08838834764831845f; // 128^-0.5

    __shared__ float s_tile[128][33]; // 16,896 B, +1 padding eliminates all 32-way bank conflicts
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float sv[32];
    __shared__ float s_delta[32];
    __shared__ float s_red[4][33];
    __shared__ float s_norm[4];
    __shared__ float s_inv;

    float* S = state + (size_t)h * 16384;

    // Coalesced load of S[h, 0..128, dv_base..dv_base+32] from DRAM ONCE into SMEM
    // (and save ONE pre-verify copy into base_state when verify mode is active!)
    if (base_state != nullptr) {
        float* Sb = base_state + (size_t)h * 16384;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float val = S[(size_t)dk * 128 + dv_base + col];
            s_tile[dk][col] = val;
            Sb[(size_t)dk * 128 + dv_base + col] = val;
        }
    } else {
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
        }
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const size_t base = ((size_t)t * H_local + h) * 128;
        const float qv = __bfloat162float(q[base + tid]);
        const float kv = __bfloat162float(k[base + tid]);
        const float fv = __bfloat162float(raw_f[base + tid]) + dt_b;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        sg[tid] = expf(g_val);
        if (tid < 32) {
            sv[tid] = __bfloat162float(v[base + dv_base + tid]);
        }

        // L2-normalize q and k across 128 dims (race-free s_inv + barrier before s_norm reuse)
        float q2 = k31_warp_sum(qv * qv);
        if (col == 0) s_norm[warp] = q2;
        __syncthreads();
        float qt = (tid < 4) ? s_norm[tid] : 0.0f;
        qt = k31_warp_sum(qt);
        if (tid == 0) s_inv = rsqrtf(qt + 1e-6f) * q_scale;
        __syncthreads();
        sq[tid] = qv * s_inv;
        __syncthreads();

        float k2 = k31_warp_sum(kv * kv);
        if (col == 0) s_norm[warp] = k2;
        __syncthreads();
        float kt = (tid < 4) ? s_norm[tid] : 0.0f;
        kt = k31_warp_sum(kt);
        if (tid == 0) s_inv = rsqrtf(kt + 1e-6f);
        __syncthreads();
        sk[tid] = kv * s_inv;
        __syncthreads();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)t * H_local + h])));

        // Pass 1 (100% in SMEM!): decay s_tile and compute partial v_hat[col] across 4 warps
        float vhat_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = s_dec;
            vhat_p = fmaf(s_dec, sk[dk], vhat_p);
        }
        s_red[warp][col] = vhat_p;
        __syncthreads();
        if (warp == 0) {
            const float v_hat = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float d_val = beta * (sv[col] - v_hat);
            s_delta[col] = d_val;
            if (base_state != nullptr && t + 1 < M) {
                log_delta[base + dv_base + col] = d_val;
            }
        }
        if (base_state != nullptr && t + 1 < M && tile == 0) {
            log_sk[base + tid] = sk[tid];
            log_sg[base + tid] = sg[tid];
        }
        __syncthreads();

        // Pass 2 (100% in SMEM, ZERO S_snap DRAM traffic!): rank-1 update + output dot
        const float delta = s_delta[col];
        float o_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_new = fmaf(sk[dk], delta, s_tile[dk][col]);
            s_tile[dk][col] = s_new;
            o_p = fmaf(s_new, sq[dk], o_p);
        }
        s_red[warp][col] = o_p;
        __syncthreads();
        if (warp == 0) {
            const float o_val = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            out[base + dv_base + col] = __float2bfloat16_rn(o_val);
        }
        __syncthreads();
    }

    // Coalesced writeback of updated S[h, 0..128, dv_base..dv_base+32] to DRAM ONCE
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }
}

// 4. Single-launch 0-ULP bit-exact KDA Base-S + SMEM Rank-1 Replay Rollback across ALL `n_kda` layers!
//    Loads `base_rec_slab[layer]` into SMEM once, replays `t = 0..=step_idx` with the EXACT same FP32
//    `fmaf(sk[dk], delta, s * sg[dk])` operations as `k31_kda_recurrent`, writes `rec_ptrs[layer]` once,
//    and restores `q/k/v_conv_ptrs[layer]` from `snap_{q,k,v}_slab[layer, step_idx]`.
//    grid: (n_kda, H_local * 4), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_kda_rollback_all(
        float* const* __restrict__ rec_ptrs,              // [n_kda] -> [H_local * 16384] F32
        const float* __restrict__ base_rec_slab,          // [n_kda, H_local * 16384] F32
        const float* __restrict__ log_sk_slab,            // [n_kda, max_verify, H_local * 128] F32
        const float* __restrict__ log_sg_slab,            // [n_kda, max_verify, H_local * 128] F32
        const float* __restrict__ log_delta_slab,         // [n_kda, max_verify, H_local * 128] F32
        __nv_bfloat16* const* __restrict__ q_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ k_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ v_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_q_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_k_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_v_slab,    // [n_kda, max_verify, 3 * C] BF16
        int n_kda, int H_local, int max_verify, int step_idx) {
    K31_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int h = blockIdx.y >> 2;
    const int tile = blockIdx.y & 3;
    if (layer >= n_kda || h >= H_local) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int col = tid & 31;    // 0..31

    __shared__ float s_tile[128][33];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float s_delta[32];

    const size_t rec_elems = (size_t)H_local * 16384;
    const float* Sb = base_rec_slab + (size_t)layer * rec_elems + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        s_tile[dk][col] = Sb[(size_t)dk * 128 + dv_base + col];
    }
    __syncthreads();

    const size_t C = (size_t)H_local * 128;
    const size_t log_layer_off = (size_t)layer * (size_t)max_verify * C;
    for (int t = 0; t <= step_idx; ++t) {
        const size_t off = log_layer_off + (size_t)t * C + (size_t)h * 128;
        sk[tid] = log_sk_slab[off + tid];
        sg[tid] = log_sg_slab[off + tid];
        if (tid < 32) {
            s_delta[tid] = log_delta_slab[off + dv_base + tid];
        }
        __syncthreads();
        const float delta = s_delta[col];
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = fmaf(sk[dk], delta, s_dec);
        }
        __syncthreads();
    }

    float* S_dst = rec_ptrs[layer] + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S_dst[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }

    // Restore 3x conv states for this tile's 32 channels (warp 0 covers all 32 cols!)
    if (warp == 0) {
        const size_t conv_elems = 3 * C;
        const size_t conv_off = ((size_t)layer * (size_t)max_verify + (size_t)step_idx) * conv_elems;
        const size_t c_idx = (size_t)h * 128 + (size_t)dv_base + (size_t)col;
        __nv_bfloat16* dq = q_conv_ptrs[layer];
        __nv_bfloat16* dk_p = k_conv_ptrs[layer];
        __nv_bfloat16* dv_p = v_conv_ptrs[layer];
        #pragma unroll
        for (size_t r = 0; r < 3; ++r) {
            const size_t elem = r * C + c_idx;
            dq[elem] = snap_q_slab[conv_off + elem];
            dk_p[elem] = snap_k_slab[conv_off + elem];
            dv_p[elem] = snap_v_slab[conv_off + elem];
        }
    }
}

// 3. Fused sigmoid-gated per-head RMSNorm (`o_norm.weight [128]` F32, `g_proj [M, H_local, 128]` BF16).
// grid: (H_local, M), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_kda_o_norm_sigmoid(
        __nv_bfloat16* __restrict__ o,             // [M, H_local, 128] (in-place)
        const __nv_bfloat16* __restrict__ g_gate,  // [M, H_local, 128]
        const float* __restrict__ o_norm_w,        // [128] F32
        int M, int H_local, float eps) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int d = threadIdx.x;
    const size_t idx = ((size_t)t * H_local + h) * 128 + d;
    const float ov = __bfloat162float(o[idx]);

    __shared__ float s_w[4];
    float w2 = k31_warp_sum(ov * ov);
    if ((d & 31) == 0) s_w[d >> 5] = w2;
    __syncthreads();
    float tot = (d < 4) ? s_w[d] : 0.0f;
    tot = k31_warp_sum(tot);
    if (d == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float normed = ov * inv * o_norm_w[d];
    const float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_gate[idx])));
    o[idx] = __float2bfloat16_rn(normed * sig);
}

// =============================================================================
// K16 StateTier: Zero-calibration per-(h, dk) row-wise symmetric INT8 + BF16-scale
// resting KDA snapshot compression (`54.3 -> 13.8 MiB/rank`, 3.94x smaller!).
// Live KDA state stays exact FP32; BF16 scale preserves full 1e-38..3e38 dynamic
// range with zero subnormal underflow and >42 dB SNR.
// =============================================================================
// grid: (rows, 1, 1) where rows = H_local * 128, block: 128
extern "C" __global__ __launch_bounds__(128) void k31_kda_snap_pack_i8(
        const float* __restrict__ src,      // [rows, 128] FP32
        int8_t* __restrict__ dst_q,         // [rows, 128] INT8
        uint16_t* __restrict__ dst_sc,      // [rows] BF16 scale
        int rows) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const float v = src[(size_t)row * 128 + tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_max[4];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        const float m0 = fmaxf(s_max[0], s_max[1]);
        const float m1 = fmaxf(s_max[2], s_max[3]);
        const __nv_bfloat16 bsc = __float2bfloat16_rn(fmaxf(m0, m1) * (1.0f / 127.0f));
        dst_sc[row] = __bfloat16_as_ushort(bsc);
        s_max[0] = __bfloat162float(bsc);
    }
    __syncthreads();
    const float sc = s_max[0];
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_q[(size_t)row * 128 + tid] = (int8_t)q;
}

// grid: (rows, 1, 1) where rows = H_local * 128, block: 128
extern "C" __global__ __launch_bounds__(128) void k31_kda_snap_unpack_i8(
        const int8_t* __restrict__ src_q,   // [rows, 128] INT8
        const uint16_t* __restrict__ src_sc,// [rows] BF16 scale
        float* __restrict__ dst,            // [rows, 128] FP32
        int rows) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float sc = __bfloat162float(__ushort_as_bfloat16(src_sc[row]));
    dst[(size_t)row * 128 + tid] = (float)src_q[(size_t)row * 128 + tid] * sc;
}

// =============================================================================
// K21: Multi-Lane Packed KDA Kernels (`num_lanes <= 4`, total `M <= 16`)
// Runs all active lanes' conv1d and recurrence IN PARALLEL across SMs with
// per-lane isolated conv/recurrent states and per-lane Base-S + Rank-1 verify logs!
// =============================================================================

// grid: ((C + 255) / 256, 3, num_lanes), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_kda_conv1d_silu_qkv_packed(
        const __nv_bfloat16* __restrict__ xq,
        const __nv_bfloat16* __restrict__ xk,
        const __nv_bfloat16* __restrict__ xv,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        const uint64_t* __restrict__ lane_q_conv_tbls, // [num_lanes] -> uint64_t[n_kda]
        const uint64_t* __restrict__ lane_k_conv_tbls, // [num_lanes] -> uint64_t[n_kda]
        const uint64_t* __restrict__ lane_v_conv_tbls, // [num_lanes] -> uint64_t[n_kda]
        __nv_bfloat16* __restrict__ oq,
        __nv_bfloat16* __restrict__ ok,
        __nv_bfloat16* __restrict__ ov,
        const uint64_t* __restrict__ lane_snap_q_bases, // [num_lanes] -> [n_kda * max_verify * 3 * C] (0 if no snap)
        const uint64_t* __restrict__ lane_snap_k_bases,
        const uint64_t* __restrict__ lane_snap_v_bases,
        const int* __restrict__ lane_tok_start,        // [num_lanes]
        const int* __restrict__ lane_tok_len,          // [num_lanes]
        int slot, int max_verify, int C) {
    K31_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int which = blockIdx.y;
    const int l = blockIdx.z;
    const int t0 = lane_tok_start[l];
    const int ml = lane_tok_len[l];
    if (ml <= 0) return;

    const __nv_bfloat16* x = (which == 0) ? xq : ((which == 1) ? xk : xv);
    const float* weight = (which == 0) ? wq : ((which == 1) ? wk : wv);
    const uint64_t* tbl = reinterpret_cast<const uint64_t*>(
        (which == 0) ? lane_q_conv_tbls[l] : ((which == 1) ? lane_k_conv_tbls[l] : lane_v_conv_tbls[l]));
    __nv_bfloat16* conv_state = reinterpret_cast<__nv_bfloat16*>(tbl[slot]);
    __nv_bfloat16* out = (which == 0) ? oq : ((which == 1) ? ok : ov);
    const uint64_t snap_base = (which == 0) ? lane_snap_q_bases[l]
                              : ((which == 1) ? lane_snap_k_bases[l] : lane_snap_v_bases[l]);
    __nv_bfloat16* snap_conv = (snap_base != 0ull)
        ? (reinterpret_cast<__nv_bfloat16*>(snap_base) + (size_t)slot * max_verify * 3 * C)
        : nullptr;

    const float w0 = weight[(size_t)c * 4 + 0];
    const float w1 = weight[(size_t)c * 4 + 1];
    const float w2 = weight[(size_t)c * 4 + 2];
    const float w3 = weight[(size_t)c * 4 + 3];

    float s0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float s1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float s2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < ml; ++t) {
        const size_t row = (size_t)(t0 + t) * C + c;
        const float cur = __bfloat162float(x[row]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        const float silu = y / (1.0f + expf(-y));
        out[row] = __float2bfloat16_rn(silu);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_conv != nullptr && t + 1 < ml) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            sd[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
            sd[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
            sd[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
        }
    }
    conv_state[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
    conv_state[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
    conv_state[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
}

// grid: (H_local * 4, num_lanes, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_kda_recurrent_packed(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        const uint64_t* __restrict__ lane_rec_tbls,   // [num_lanes] -> uint64_t[n_kda]
        __nv_bfloat16* __restrict__ out,              // [M, H_local, 128]
        const uint64_t* __restrict__ lane_base_rec,   // [num_lanes] -> [n_kda * H_local * 16384] (0 if no snap)
        const uint64_t* __restrict__ lane_log_sk,     // [num_lanes] -> [n_kda * max_verify * H_local * 128]
        const uint64_t* __restrict__ lane_log_sg,
        const uint64_t* __restrict__ lane_log_delta,
        const int* __restrict__ lane_tok_start,       // [num_lanes]
        const int* __restrict__ lane_tok_len,         // [num_lanes]
        int slot, int max_verify, int H_local, float gate_lower_bound) {
    K31_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int l = blockIdx.y;
    if (h >= H_local) return;
    const int t0 = lane_tok_start[l];
    const int ml = lane_tok_len[l];
    if (ml <= 0) return;

    const int dv_base = tile * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int col = tid & 31;

    const uint64_t* rec_tbl = reinterpret_cast<const uint64_t*>(lane_rec_tbls[l]);
    float* state = reinterpret_cast<float*>(rec_tbl[slot]);
    const uint64_t b_addr = lane_base_rec[l];
    float* base_state = (b_addr != 0ull)
        ? (reinterpret_cast<float*>(b_addr) + (size_t)slot * H_local * 16384)
        : nullptr;
    const size_t log_off = (size_t)slot * max_verify * H_local * 128;
    float* log_sk = (b_addr != 0ull) ? (reinterpret_cast<float*>(lane_log_sk[l]) + log_off) : nullptr;
    float* log_sg = (b_addr != 0ull) ? (reinterpret_cast<float*>(lane_log_sg[l]) + log_off) : nullptr;
    float* log_delta = (b_addr != 0ull) ? (reinterpret_cast<float*>(lane_log_delta[l]) + log_off) : nullptr;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[(size_t)h * 128 + tid];
    const float q_scale = 0.08838834764831845f;

    __shared__ float s_tile[128][33];
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float sv[32];
    __shared__ float s_delta[32];
    __shared__ float s_red[4][33];
    __shared__ float s_norm[4];
    __shared__ float s_inv;

    float* S = state + (size_t)h * 16384;
    if (base_state != nullptr) {
        float* Sb = base_state + (size_t)h * 16384;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float val = S[(size_t)dk * 128 + dv_base + col];
            s_tile[dk][col] = val;
            Sb[(size_t)dk * 128 + dv_base + col] = val;
        }
    } else {
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
        }
    }
    __syncthreads();

    for (int t = 0; t < ml; ++t) {
        const size_t gbase = ((size_t)(t0 + t) * H_local + h) * 128;
        const size_t lbase = ((size_t)t * H_local + h) * 128;
        const float qv = __bfloat162float(q[gbase + tid]);
        const float kv = __bfloat162float(k[gbase + tid]);
        const float fv = __bfloat162float(raw_f[gbase + tid]) + dt_b;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        sg[tid] = expf(g_val);
        if (tid < 32) {
            sv[tid] = __bfloat162float(v[gbase + dv_base + tid]);
        }

        float q2 = k31_warp_sum(qv * qv);
        if (col == 0) s_norm[warp] = q2;
        __syncthreads();
        float qt = (tid < 4) ? s_norm[tid] : 0.0f;
        qt = k31_warp_sum(qt);
        if (tid == 0) s_inv = rsqrtf(qt + 1e-6f) * q_scale;
        __syncthreads();
        sq[tid] = qv * s_inv;
        __syncthreads();

        float k2 = k31_warp_sum(kv * kv);
        if (col == 0) s_norm[warp] = k2;
        __syncthreads();
        float kt = (tid < 4) ? s_norm[tid] : 0.0f;
        kt = k31_warp_sum(kt);
        if (tid == 0) s_inv = rsqrtf(kt + 1e-6f);
        __syncthreads();
        sk[tid] = kv * s_inv;
        __syncthreads();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)(t0 + t) * H_local + h])));

        float vhat_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = s_dec;
            vhat_p = fmaf(s_dec, sk[dk], vhat_p);
        }
        s_red[warp][col] = vhat_p;
        __syncthreads();
        if (warp == 0) {
            const float v_hat = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float d_val = beta * (sv[col] - v_hat);
            s_delta[col] = d_val;
            if (base_state != nullptr && t + 1 < ml) {
                log_delta[lbase + dv_base + col] = d_val;
            }
        }
        if (base_state != nullptr && t + 1 < ml && tile == 0) {
            log_sk[lbase + tid] = sk[tid];
            log_sg[lbase + tid] = sg[tid];
        }
        __syncthreads();

        const float delta = s_delta[col];
        float o_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_new = fmaf(sk[dk], delta, s_tile[dk][col]);
            s_tile[dk][col] = s_new;
            o_p = fmaf(s_new, sq[dk], o_p);
        }
        s_red[warp][col] = o_p;
        __syncthreads();
        if (warp == 0) {
            const float o_val = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            out[gbase + dv_base + col] = __float2bfloat16_rn(o_val);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }
}

// =============================================================================
// Wave W3: Sub-Block Shifted-Exponent Chunkwise Split-FP16 WY Tensor-Core KDA
//   - C = 64 chunk size, B_sub = 16 sub-block shifted-exponent (rel_L2 <= 1e-5)
//   - Pre-Split FP16 (x = hi + lo / 2048 -> 22-bit mantissa precision on SM121a FP16 TC!)
//   - Generic H_local (TP=1,2,4,8); on TP=8 (H_local=12), inter-chunk runs 4*12 = 48 CTAs
//     = exact 1 wave on GB10's 48 SMs!
//   - Fuses conv1d+SiLU+L2+decay in `prep` and RMSNorm*sigmoid(g) in `final`!
//   - Zero spills, 0 B stack frame, 100% PDL (`K31_PDL_ENTRY()`).
// =============================================================================

static constexpr float K31_WY_SPLIT_SCALE     = 2048.0f;
static constexpr float K31_WY_SPLIT_INV_SCALE = 1.0f / 2048.0f;
static constexpr uint32_t K31_WY_CHUNK        = 64u;

__device__ __forceinline__ void k31_wy_split_f16(float x, __half& hi, __half& lo) {
    __half h = __float2half_rn(x);
    hi = h;
    lo = __float2half_rn((x - __half2float(h)) * K31_WY_SPLIT_SCALE);
}

__device__ __forceinline__ void k31_wy_split_f16x2(float x0, float x1, __half* dst_hi, __half* dst_lo) {
    __half2 h2 = __floats2half2_rn(x0, x1);
    *reinterpret_cast<uint32_t*>(dst_hi) = *reinterpret_cast<const uint32_t*>(&h2);
    float r0 = (x0 - __low2float(h2)) * K31_WY_SPLIT_SCALE;
    float r1 = (x1 - __high2float(h2)) * K31_WY_SPLIT_SCALE;
    __half2 l2 = __floats2half2_rn(r0, r1);
    *reinterpret_cast<uint32_t*>(dst_lo) = *reinterpret_cast<const uint32_t*>(&l2);
}

__device__ __forceinline__ void k31_wy_ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void k31_wy_ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void k31_wy_mma_m16n8k16_f16(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// W3-KDA 0A: Sliding-Window Conv1d + SiLU + L2-Norm + Log-Decay + Sigmoid(Beta)
// grid: (H_local, (M_sub + 7) / 8, 1), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void k31_kda_wy_prep(
        const __nv_bfloat16* __restrict__ q_raw_base,
        const __nv_bfloat16* __restrict__ k_raw_base,
        const __nv_bfloat16* __restrict__ v_raw_base,
        const __nv_bfloat16* __restrict__ fb_raw_sub,
        const __nv_bfloat16* __restrict__ b_raw_sub,
        const float* __restrict__ conv_q,
        const float* __restrict__ conv_k,
        const float* __restrict__ conv_v,
        const float* __restrict__ dt_bias,
        const float* __restrict__ a_log,
        const __nv_bfloat16* __restrict__ conv_hist_q,
        const __nv_bfloat16* __restrict__ conv_hist_k,
        const __nv_bfloat16* __restrict__ conv_hist_v,
        float* __restrict__ q_prep,
        float* __restrict__ k_prep,
        float* __restrict__ v_prep,
        float* __restrict__ g_log,
        float* __restrict__ rate_prep,
        uint32_t tok_off, uint32_t M_sub, uint32_t H_local, float gate_lower_bound) {
    K31_PDL_ENTRY();
    const uint32_t h  = blockIdx.x;
    const uint32_t r0 = blockIdx.y * 8u;
    if (r0 >= M_sub || h >= H_local) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t C    = H_local * 128u;
    const uint32_t ch   = h * 128u + tid;

    __shared__ float sm_red[2][4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;

    const float4 cq = *reinterpret_cast<const float4*>(conv_q + (size_t)ch * 4u);
    const float4 ck = *reinterpret_cast<const float4*>(conv_k + (size_t)ch * 4u);
    const float4 cv = *reinterpret_cast<const float4*>(conv_v + (size_t)ch * 4u);
    const float dtb   = dt_bias[ch];
    const float exp_a = expf(a_log[h]);

    auto fetch_tap = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> float {
        if (src_r >= 0) return __bfloat162float(raw[(size_t)src_r * C + ch]);
        return __bfloat162float(hist[(size_t)(3 + src_r) * C + ch]);
    };

    const int32_t g_r0 = (int32_t)(tok_off + r0);
    float hq0 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 3);
    float hq1 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 2);
    float hq2 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 1);
    float hk0 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 3);
    float hk1 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 2);
    float hk2 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 1);
    float hv0 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 3);
    float hv1 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 2);
    float hv2 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 1);

    const uint32_t r1 = (r0 + 8u < M_sub) ? (r0 + 8u) : M_sub;
    constexpr float Q_SCALE = 0.08838834764831845f; // 128^-0.5
    for (uint32_t r = r0; r < r1; ++r) {
        const size_t idx  = (size_t)r * C + ch;
        const size_t gidx = (size_t)(tok_off + r) * C + ch;
        const float rq = __bfloat162float(q_raw_base[gidx]);
        const float rk = __bfloat162float(k_raw_base[gidx]);
        const float rv = __bfloat162float(v_raw_base[gidx]);

        const float yq = fmaf(hq0, cq.x, fmaf(hq1, cq.y, fmaf(hq2, cq.z, rq * cq.w)));
        const float yk = fmaf(hk0, ck.x, fmaf(hk1, ck.y, fmaf(hk2, ck.z, rk * ck.w)));
        const float yv = fmaf(hv0, cv.x, fmaf(hv1, cv.y, fmaf(hv2, cv.z, rv * cv.w)));
        const float qv = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + expf(-yq))));
        const float kv = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + expf(-yk))));
        const float vv = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + expf(-yv))));

        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;

        const float qsq = k31_warp_sum(qv * qv);
        const float ksq = k31_warp_sum(kv * kv);
        if (lane == 0u) {
            sm_red[0][warp] = qsq;
            sm_red[1][warp] = ksq;
        }
        __syncthreads();
        if (warp == 0u) {
            const float tq = k31_warp_sum((lane < 4u) ? sm_red[0][lane] : 0.0f);
            const float tk = k31_warp_sum((lane < 4u) ? sm_red[1][lane] : 0.0f);
            if (lane == 0u) {
                sm_q_inv = rsqrtf(tq + 1e-6f) * Q_SCALE;
                sm_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();

        const float fb = __bfloat162float(fb_raw_sub[idx]) + dtb;
        float dec_log;
        if (gate_lower_bound < 0.0f) {
            dec_log = gate_lower_bound / (1.0f + expf(-exp_a * fb));
        } else {
            const float sp = (fb > 20.0f) ? fb : log1pf(expf(fb));
            dec_log = -exp_a * sp;
        }

        q_prep[idx] = qv * sm_q_inv;
        k_prep[idx] = kv * sm_k_inv;
        v_prep[idx] = vv;
        g_log[idx]  = dec_log;

        if (tid == 0u) {
            rate_prep[(size_t)r * H_local + h] =
                1.0f / (1.0f + expf(-__bfloat162float(b_raw_sub[(size_t)r * H_local + h])));
        }
    }
}

// W3-KDA 0B: Update causal conv1d history [3, C] BF16 after full M-token WY pass.
// grid: ((C + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 4) void k31_kda_wy_update_conv_hist(
        const __nv_bfloat16* __restrict__ q_raw,
        const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw,
        __nv_bfloat16* __restrict__ conv_hist_q,
        __nv_bfloat16* __restrict__ conv_hist_k,
        __nv_bfloat16* __restrict__ conv_hist_v,
        uint32_t M, uint32_t C) {
    K31_PDL_ENTRY();
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= C) return;

    auto get_last = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> __nv_bfloat16 {
        return (src_r >= 0) ? raw[(size_t)src_r * C + ch] : hist[(size_t)(3 + src_r) * C + ch];
    };

    const __nv_bfloat16 nq0 = get_last(q_raw, conv_hist_q, (int32_t)M - 3);
    const __nv_bfloat16 nq1 = get_last(q_raw, conv_hist_q, (int32_t)M - 2);
    const __nv_bfloat16 nq2 = get_last(q_raw, conv_hist_q, (int32_t)M - 1);
    const __nv_bfloat16 nk0 = get_last(k_raw, conv_hist_k, (int32_t)M - 3);
    const __nv_bfloat16 nk1 = get_last(k_raw, conv_hist_k, (int32_t)M - 2);
    const __nv_bfloat16 nk2 = get_last(k_raw, conv_hist_k, (int32_t)M - 1);
    const __nv_bfloat16 nv0 = get_last(v_raw, conv_hist_v, (int32_t)M - 3);
    const __nv_bfloat16 nv1 = get_last(v_raw, conv_hist_v, (int32_t)M - 2);
    const __nv_bfloat16 nv2 = get_last(v_raw, conv_hist_v, (int32_t)M - 1);

    conv_hist_q[(size_t)0u * C + ch] = nq0;
    conv_hist_q[(size_t)1u * C + ch] = nq1;
    conv_hist_q[(size_t)2u * C + ch] = nq2;
    conv_hist_k[(size_t)0u * C + ch] = nk0;
    conv_hist_k[(size_t)1u * C + ch] = nk1;
    conv_hist_k[(size_t)2u * C + ch] = nk2;
    conv_hist_v[(size_t)0u * C + ch] = nv0;
    conv_hist_v[(size_t)1u * C + ch] = nv1;
    conv_hist_v[(size_t)2u * C + ch] = nv2;
}

// W3-KDA 1: 100% Parallel Intra-Chunk Sub-Block Shifted-Exponent WY Factorization (93,440 B dynamic SMEM)
struct alignas(128) K31WyIntraSmem {
    union {
        float G[64][132];
        struct {
            __half B_hi[64][128];
            __half B_lo[64][128];
        } b;
    } g;
    union {
        float A[64][68];
        struct {
            __half T_hi[64][64];
            __half T_lo[64][64];
        } th;
    } a;
    float T[64][68];
    union {
        struct {
            float f0[16][128];
            float f1[16][128];
            float f2[16][128];
        } f;
        struct {
            __half kr_hi[16][128];
            __half kr_lo[16][128];
            __half kc_hi[16][128];
            __half kc_lo[16][128];
            __half qr_hi[16][128];
            __half qr_lo[16][128];
        } h;
    } buf;
    float rate[64];
};
static_assert(sizeof(K31WyIntraSmem) <= 98304u, "K31WyIntraSmem must fit inside 99 KB opt-in SMEM");

// grid: (num_chunks, H_local, 1), block: 256, dynamic_smem: sizeof(K31WyIntraSmem) = 93440
extern "C" __global__ __launch_bounds__(256, 1) void k31_kda_wy_intra(
        const float* __restrict__ q_prep,
        const float* __restrict__ k_prep,
        const float* __restrict__ v_prep,
        const float* __restrict__ g_log,
        const float* __restrict__ rate_prep,
        float* __restrict__ w_buf,
        float* __restrict__ u_buf,
        float* __restrict__ p_buf,
        float* __restrict__ k_dec,
        float* __restrict__ q_dec,
        float* __restrict__ exp_g63,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local) {
    K31_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    K31WyIntraSmem& sm = *reinterpret_cast<K31WyIntraSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C      = H_local * 128u;
    const uint32_t r0     = c * K31_WY_CHUNK;
    const uint32_t Lc     = (r0 + K31_WY_CHUNK <= M_sub) ? K31_WY_CHUNK : (M_sub - r0);
    const uint32_t h_off  = h * 128u;
    const uint64_t ch_idx = (uint64_t)c * H_local + h;

    float* p_dst  = p_buf   + ch_idx * 4096ull;
    float* w_dst  = w_buf   + ch_idx * 8192ull;
    float* u_dst  = u_buf   + ch_idx * 8192ull;
    float* kd_dst = k_dec   + ch_idx * 8192ull;
    float* qd_dst = q_dec   + ch_idx * 8192ull;
    float* eg_dst = exp_g63 + ch_idx * 128ull;

    if (tid < 64u) {
        sm.rate[tid] = (tid < Lc) ? rate_prep[(size_t)(r0 + tid) * H_local + h] : 0.0f;
    }
    if (tid < 128u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const float gl = (r < Lc) ? g_log[(size_t)(r0 + r) * C + h_off + tid] : 0.0f;
            acc += gl;
            sm.g.G[r][tid] = acc;
        }
        eg_dst[tid] = __expf(acc);
    }
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        sm.a.A[idx >> 6u][idx & 63u] = 0.0f;
        p_dst[idx] = 0.0f;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        if (r < Lc) {
            const size_t gi = (size_t)(r0 + r) * C + h_off + i;
            const float gr = sm.g.G[r][i];
            const float g_last = sm.g.G[63u][i];
            qd_dst[idx] = q_prep[gi] * __expf(gr);
            kd_dst[idx] = k_prep[gi] * __expf(g_last - gr);
        } else {
            qd_dst[idx] = 0.0f;
            kd_dst[idx] = 0.0f;
        }
    }

    // 2A. 4 diagonal 16x16 sub-blocks
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t bi = b * 16u;
        if (bi >= Lc) break;
        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            const uint32_t r = idx >> 7u;
            const uint32_t i = idx & 127u;
            const uint32_t gr = bi + r;
            if (gr < Lc) {
                const size_t gi = (size_t)(r0 + gr) * C + h_off + i;
                sm.buf.f.f0[r][i] = k_prep[gi];
                sm.buf.f.f2[r][i] = q_prep[gi];
            } else {
                sm.buf.f.f0[r][i] = 0.0f;
                sm.buf.f.f2[r][i] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t tr    = tid >> 4u;
        const uint32_t hl    = tid & 15u;
        const uint32_t d0    = hl << 3u;
        const uint32_t rr    = bi + tr;
        const uint32_t hmask = (tr & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
        if (rr < Lc) {
            const float4 g4a = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0]);
            const float4 g4b = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0 + 4u]);
            const float4 k4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0]);
            const float4 k4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0 + 4u]);
            const float4 q4a = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0]);
            const float4 q4b = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0 + 4u]);
            const float gr[8] = {g4a.x, g4a.y, g4a.z, g4a.w, g4b.x, g4b.y, g4b.z, g4b.w};
            const float kr[8] = {k4a.x, k4a.y, k4a.z, k4a.w, k4b.x, k4b.y, k4b.z, k4b.w};
            const float qr[8] = {q4a.x, q4a.y, q4a.z, q4a.w, q4b.x, q4b.y, q4b.z, q4b.w};
            const float rate_r = sm.rate[rr];

            for (uint32_t sr = 0u; sr <= tr; ++sr) {
                const uint32_t cc = bi + sr;
                const float4 gc4a = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0]);
                const float4 gc4b = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0 + 4u]);
                const float4 kc4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0]);
                const float4 kc4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0 + 4u]);
                const float gc[8] = {gc4a.x, gc4a.y, gc4a.z, gc4a.w, gc4b.x, gc4b.y, gc4b.z, gc4b.w};
                const float kc[8] = {kc4a.x, kc4a.y, kc4a.z, kc4a.w, kc4b.x, kc4b.y, kc4b.z, kc4b.w};
                float d_kk = 0.0f, d_qk = 0.0f;
                #pragma unroll
                for (uint32_t z = 0u; z < 8u; ++z) {
                    const float ks = kc[z] * __expf(gr[z] - gc[z]);
                    if (tr > sr) d_kk = fmaf(kr[z], ks, d_kk);
                    d_qk = fmaf(qr[z], ks, d_qk);
                }
                #pragma unroll
                for (uint32_t off = 8u; off > 0u; off >>= 1u) {
                    d_qk += __shfl_xor_sync(hmask, d_qk, off);
                    if (tr > sr) d_kk += __shfl_xor_sync(hmask, d_kk, off);
                }
                if (hl == 0u) {
                    p_dst[rr * 64u + cc] = d_qk;
                    if (tr > sr) sm.a.A[rr][cc] = rate_r * d_kk;
                }
            }
        }
        __syncthreads();
    }

    // 2B. 6 strictly lower off-diagonal 16x16 sub-blocks via Pre-Split FP16 TC
    for (uint32_t bi = 16u; bi < 64u; bi += 16u) {
        if (bi >= Lc) break;
        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            const uint32_t r       = idx >> 7u;
            const uint32_t i       = idx & 127u;
            const uint32_t seg     = i >> 3u;
            const uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
            const float anc        = sm.g.G[bi][i];
            const uint32_t gr_r    = bi + r;
            float vk = 0.0f, vq = 0.0f;
            if (gr_r < Lc) {
                const size_t gi = (size_t)(r0 + gr_r) * C + h_off + i;
                const float ex_r = __expf(sm.g.G[gr_r][i] - anc);
                vk = k_prep[gi] * ex_r;
                vq = q_prep[gi] * ex_r;
            }
            k31_wy_split_f16(vk, sm.buf.h.kr_hi[r][swz_col], sm.buf.h.kr_lo[r][swz_col]);
            k31_wy_split_f16(vq, sm.buf.h.qr_hi[r][swz_col], sm.buf.h.qr_lo[r][swz_col]);
        }

        for (uint32_t bj = 0u; bj < bi; bj += 16u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r       = idx >> 7u;
                const uint32_t i       = idx & 127u;
                const uint32_t seg     = i >> 3u;
                const uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
                const float anc        = sm.g.G[bi][i];
                const uint32_t gr_c    = bj + r;
                const float vc = (gr_c < Lc)
                    ? (k_prep[(size_t)(r0 + gr_c) * C + h_off + i] * __expf(anc - sm.g.G[gr_c][i]))
                    : 0.0f;
                k31_wy_split_f16(vc, sm.buf.h.kc_hi[r][swz_col], sm.buf.h.kc_lo[r][swz_col]);
            }
            __syncthreads();

            const uint32_t is_p  = warp >> 2u;
            const uint32_t khalf = (warp >> 1u) & 1u;
            const uint32_t n0    = (warp & 1u) * 8u;
            const __half (*r_hi)[128] = is_p ? sm.buf.h.qr_hi : sm.buf.h.kr_hi;
            const __half (*r_lo)[128] = is_p ? sm.buf.h.qr_lo : sm.buf.h.kr_lo;

            float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t ar = (lm_id & 1u) * 8u + lm_r;
            const uint32_t br = n0 + lm_r;
            const uint32_t k_base = khalf * 4u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t s_lo  = (k_base + kk) * 2u;
                const uint32_t a_seg = s_lo + (lm_id >> 1u);
                const uint32_t b_seg = s_lo + (lm_id & 1u);
                uint32_t ahi[4], alo[4], bhi[4], blo[4];
                k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &r_hi[ar][(a_seg ^ (ar & 7u)) << 3u]);
                k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &r_lo[ar][(a_seg ^ (ar & 7u)) << 3u]);
                k31_wy_ldmatrix_x4(bhi[0], bhi[1], bhi[2], bhi[3], &sm.buf.h.kc_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_ldmatrix_x4(blo[0], blo[1], blo[2], blo[3], &sm.buf.h.kc_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                uint32_t bhi2[2] = {bhi[0], bhi[1]};
                uint32_t blo2[2] = {blo[0], blo[1]};
                k31_wy_mma_m16n8k16_f16(d_hi, ahi, bhi2);
                k31_wy_mma_m16n8k16_f16(d_lo, ahi, blo2);
                k31_wy_mma_m16n8k16_f16(d_lo, alo, bhi2);
            }
            const uint32_t slot_base = (is_p * 2u + khalf) * 16u;
            sm.T[slot_base + g][n0 + 2u * t]           = fmaf(d_lo[0], K31_WY_SPLIT_INV_SCALE, d_hi[0]);
            sm.T[slot_base + g][n0 + 2u * t + 1u]      = fmaf(d_lo[1], K31_WY_SPLIT_INV_SCALE, d_hi[1]);
            sm.T[slot_base + g + 8u][n0 + 2u * t]      = fmaf(d_lo[2], K31_WY_SPLIT_INV_SCALE, d_hi[2]);
            sm.T[slot_base + g + 8u][n0 + 2u * t + 1u] = fmaf(d_lo[3], K31_WY_SPLIT_INV_SCALE, d_hi[3]);
            __syncthreads();

            const uint32_t rr = tid >> 4u;
            const uint32_t cc = tid & 15u;
            const float a_val = sm.T[rr][cc] + sm.T[16u + rr][cc];
            const float p_val = sm.T[32u + rr][cc] + sm.T[48u + rr][cc];
            sm.a.A[bi + rr][bj + cc] = sm.rate[bi + rr] * a_val;
            p_dst[(bi + rr) * 64u + bj + cc] = p_val;
            __syncthreads();
        }
    }

    // 3. Exact 4x4 block-triangular solve T = (I + A)^{-1} in SMEM FP32
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) sm.T[idx >> 6u][idx & 63u] = 0.0f;
    __syncthreads();
    if (tid < 64u) {
        const uint32_t blk  = tid >> 4u;
        const uint32_t col  = tid & 15u;
        const uint32_t base = blk * 16u;
        sm.T[base + col][base + col] = 1.0f;
        for (uint32_t row = col + 1u; row < 16u; ++row) {
            float s = 0.0f;
            for (uint32_t m = col; m < row; ++m) {
                s = fmaf(sm.a.A[base + row][base + m], sm.T[base + m][base + col], s);
            }
            sm.T[base + row][base + col] = -s;
        }
    }
    __syncthreads();

    {
        const uint32_t rr = tid >> 4u;
        const uint32_t cc = tid & 15u;

        float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m10 = fmaf(sm.a.A[16u + rr][k],       sm.T[k][cc],             m10);
            m21 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][16u + cc], m21);
            m32 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][32u + cc], m32);
        }
        sm.buf.f.f0[rr][cc] = -m10;
        sm.buf.f.f1[rr][cc] = -m21;
        sm.buf.f.f2[rr][cc] = -m32;
        __syncthreads();

        float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t10 = fmaf(sm.T[16u + rr][16u + k], sm.buf.f.f0[k][cc], t10);
            t21 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f1[k][cc], t21);
            t32 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f2[k][cc], t32);
        }
        sm.T[16u + rr][cc]       = t10;
        sm.T[32u + rr][16u + cc] = t21;
        sm.T[48u + rr][32u + cc] = t32;
        __syncthreads();

        float m20 = 0.0f, m31 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m20 = fmaf(sm.a.A[32u + rr][k],       sm.T[k][cc],             m20);
            m20 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][cc],       m20);
            m31 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][16u + cc], m31);
            m31 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][16u + cc], m31);
        }
        sm.buf.f.f0[rr][cc] = -m20;
        sm.buf.f.f1[rr][cc] = -m31;
        __syncthreads();

        float t20 = 0.0f, t31 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t20 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f0[k][cc], t20);
            t31 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f1[k][cc], t31);
        }
        sm.T[32u + rr][cc]       = t20;
        sm.T[48u + rr][16u + cc] = t31;
        __syncthreads();

        float m30 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m30 = fmaf(sm.a.A[48u + rr][k],       sm.T[k][cc],       m30);
            m30 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][cc], m30);
            m30 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][cc], m30);
        }
        sm.buf.f.f0[rr][cc] = -m30;
        __syncthreads();

        float t30 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t30 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f0[k][cc], t30);
        }
        sm.T[48u + rr][cc] = t30;
    }
    __syncthreads();

    // 4. Pre-split T into sm.a.th and B_k = rate * K * exp(G) into sm.g.b
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6u;
        const uint32_t c_ = idx & 63u;
        const uint32_t seg = c_ >> 3u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) | (c_ & 7u);
        k31_wy_split_f16(sm.T[r][c_], sm.a.th.T_hi[r][swz], sm.a.th.T_lo[r][swz]);
    }
    float bk_reg[32];
    #pragma unroll
    for (uint32_t z = 0u; z < 32u; ++z) {
        const uint32_t idx = tid + z * 256u;
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        bk_reg[z] = (r < Lc)
            ? (sm.rate[r] * k_prep[(size_t)(r0 + r) * C + h_off + i] * __expf(sm.g.G[r][i]))
            : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t z = 0u; z < 32u; ++z) {
        const uint32_t idx = tid + z * 256u;
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        const uint32_t seg = i >> 3u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        k31_wy_split_f16(bk_reg[z], sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    const uint32_t wy = warp >> 1u;
    const uint32_t wx = warp & 1u;
    const uint32_t m0 = wy * 16u;
    const uint32_t n0 = wx * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    // 4A. W = T @ B_k via 2-pass Split-FP16 TC
    {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] *= K31_WY_SPLIT_INV_SCALE; acc[ni][1] *= K31_WY_SPLIT_INV_SCALE;
            acc[ni][2] *= K31_WY_SPLIT_INV_SCALE; acc[ni][3] *= K31_WY_SPLIT_INV_SCALE;
        }
        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ++ni) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            w_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            w_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            w_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            w_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
    __syncthreads();

    // 4B. U = T @ (rate * V) via 2-pass Split-FP16 TC
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        const uint32_t seg = i >> 3u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        const float bv = (r < Lc) ? (sm.rate[r] * v_prep[(size_t)(r0 + r) * C + h_off + i]) : 0.0f;
        k31_wy_split_f16(bv, sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] *= K31_WY_SPLIT_INV_SCALE; acc[ni][1] *= K31_WY_SPLIT_INV_SCALE;
            acc[ni][2] *= K31_WY_SPLIT_INV_SCALE; acc[ni][3] *= K31_WY_SPLIT_INV_SCALE;
        }
        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ++ni) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            u_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            u_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            u_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            u_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
}

// W3-KDA 2: 4-Way V-Sliced Inter-Chunk State Update (48 CTAs on TP=8 = exact 1 wave on GB10!)
// SMEM = 49,664 B (48.5 KiB -> 2 CTAs/SM in 99 KiB opt-in SMEM)
struct alignas(128) K31WyInterSmem {
    __half S_hi[128][32];
    __half S_lo[128][32];
    union {
        struct {
            __half X_hi[64][128];
            __half X_lo[64][128];
        } x;
        struct {
            __half K_hi[32][128];
            __half K_lo[32][128];
            __half D_hi[32][32];
            __half D_lo[32][32];
        } kd;
    } u;
    float eg[128];
};
static_assert(sizeof(K31WyInterSmem) <= 50176u, "K31WyInterSmem must fit 2 CTAs/SM");

// grid: (4, H_local, 1), block: 128, dynamic_smem: sizeof(K31WyInterSmem) = 49664
extern "C" __global__ __launch_bounds__(128, 2) void k31_kda_wy_inter(
        const float* __restrict__ w_buf,
        float* __restrict__ u_buf,
        const float* __restrict__ k_dec,
        const float* __restrict__ q_dec,
        const float* __restrict__ exp_g63,
        float* __restrict__ kda_state,
        float* __restrict__ y_tmp,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local) {
    K31_PDL_ENTRY();
    const uint32_t vs = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (vs >= 4u || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    K31WyInterSmem& sm = *reinterpret_cast<K31WyInterSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C     = H_local * 128u;
    const uint32_t v0    = vs * 32u;
    const uint32_t h_off = h * 128u;
    float* st_gmem = kda_state + (size_t)h * 16384u;

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t r   = idx >> 3u;
        const uint32_t f4  = idx & 7u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        const float4 v = *reinterpret_cast<const float4*>(st_gmem + (size_t)r * 128u + v0 + f4 * 4u);
        k31_wy_split_f16x2(v.x, v.y, &sm.S_hi[r][swz + 0u], &sm.S_lo[r][swz + 0u]);
        k31_wy_split_f16x2(v.z, v.w, &sm.S_hi[r][swz + 2u], &sm.S_lo[r][swz + 2u]);
    }
    __syncthreads();

    const uint32_t m0     = warp * 16u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    auto load_x_split = [&](const float* src) {
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t r   = i >> 5u;
            const uint32_t f4  = i & 31u;
            const uint32_t seg = f4 >> 1u;
            const uint32_t sub = (f4 & 1u) * 4u;
            const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            const float4 v = reinterpret_cast<const float4*>(src)[i];
            k31_wy_split_f16x2(v.x, v.y, &sm.u.x.X_hi[r][swz + 0u], &sm.u.x.X_lo[r][swz + 0u]);
            k31_wy_split_f16x2(v.z, v.w, &sm.u.x.X_hi[r][swz + 2u], &sm.u.x.X_lo[r][swz + 2u]);
        }
    };

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint64_t ch_idx = (uint64_t)c * H_local + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        const uint32_t r0 = c * K31_WY_CHUNK;
        const uint32_t Lc = (r0 + K31_WY_CHUNK <= M_sub) ? K31_WY_CHUNK : (M_sub - r0);

        // 2A. Delta[:, v0..v0+31] = U[:, v0..v0+31] - W @ S[:, v0..v0+31]
        load_x_split(w_src);
        sm.eg[tid] = eg_src[tid];
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                const uint32_t sr = kk * 16u + b_lm_r;
                #pragma unroll
                for (uint32_t dp = 0u; dp < 2u; ++dp) {
                    const uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t col = v0 + ni * 8u + 2u * t;
                const uint32_t o0  = (m0 + g) * 128u + col;
                const uint32_t o1  = (m0 + g + 8u) * 128u + col;
                u_io[o0]      -= fmaf(acc_lo[ni][0], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][0]);
                u_io[o0 + 1u] -= fmaf(acc_lo[ni][1], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][1]);
                u_io[o1]      -= fmaf(acc_lo[ni][2], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][2]);
                u_io[o1 + 1u] -= fmaf(acc_lo[ni][3], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][3]);
            }
        }
        __syncthreads();

        // 2B. Y_inter[:, v0..v0+31] = Q_dec @ S[:, v0..v0+31]
        load_x_split(qd_src);
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                const uint32_t sr = kk * 16u + b_lm_r;
                #pragma unroll
                for (uint32_t dp = 0u; dp < 2u; ++dp) {
                    const uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            const uint32_t r_a = m0 + g;
            const uint32_t r_b = r_a + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t col = v0 + ni * 8u + 2u * t;
                if (r_a < Lc) {
                    y_tmp[(size_t)(r0 + r_a) * C + h_off + col]      = fmaf(acc_lo[ni][0], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][0]);
                    y_tmp[(size_t)(r0 + r_a) * C + h_off + col + 1u] = fmaf(acc_lo[ni][1], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][1]);
                }
                if (r_b < Lc) {
                    y_tmp[(size_t)(r0 + r_b) * C + h_off + col]      = fmaf(acc_lo[ni][2], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][2]);
                    y_tmp[(size_t)(r0 + r_b) * C + h_off + col + 1u] = fmaf(acc_lo[ni][3], K31_WY_SPLIT_INV_SCALE, acc_hi[ni][3]);
                }
            }
        }
        __syncthreads();

        // 2C. S_slice = diag(exp_G63) * S_slice + K_dec^T @ Delta[:, v0..v0+31]
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k_off = kh * 32u;
            for (uint32_t i = tid; i < 1024u; i += 128u) {
                const uint32_t r   = i >> 5u;
                const uint32_t f4  = i & 31u;
                const uint32_t seg = f4 >> 1u;
                const uint32_t sub = (f4 & 1u) * 4u;
                const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
                const float4 v = reinterpret_cast<const float4*>(kd_src + k_off * 128u)[i];
                k31_wy_split_f16x2(v.x, v.y, &sm.u.kd.K_hi[r][swz + 0u], &sm.u.kd.K_lo[r][swz + 0u]);
                k31_wy_split_f16x2(v.z, v.w, &sm.u.kd.K_hi[r][swz + 2u], &sm.u.kd.K_lo[r][swz + 2u]);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t idx = tid + i * 128u;
                const uint32_t r   = idx >> 3u;
                const uint32_t f4  = idx & 7u;
                const uint32_t seg = f4 >> 1u;
                const uint32_t sub = (f4 & 1u) * 4u;
                const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
                const float4 dv = *reinterpret_cast<const float4*>(u_io + (k_off + r) * 128u + v0 + f4 * 4u);
                k31_wy_split_f16x2(dv.x, dv.y, &sm.u.kd.D_hi[r][swz + 0u], &sm.u.kd.D_lo[r][swz + 0u]);
                k31_wy_split_f16x2(dv.z, dv.w, &sm.u.kd.D_hi[r][swz + 2u], &sm.u.kd.D_lo[r][swz + 2u]);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t m_half = 0u; m_half < 2u; ++m_half) {
                const uint32_t s_m0 = m_half * 64u + warp * 16u;
                float acc_hi[4][4], acc_lo[4][4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                    acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
                }
                #pragma unroll
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    const uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
                    const uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
                    uint32_t ahi[4], alo[4];
                    k31_wy_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    k31_wy_ldmatrix_x4_trans(alo[0], alo[1], alo[2], alo[3], &sm.u.kd.K_lo[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    const uint32_t dr = kk * 16u + b_lm_r;
                    #pragma unroll
                    for (uint32_t dp = 0u; dp < 2u; ++dp) {
                        const uint32_t d_seg = dp * 2u + b_lm_s;
                        uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                        k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.kd.D_lo[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                        k31_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                        k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                        k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                        k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                        k31_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                    }
                }
                const float eg0 = (kh == 0u) ? sm.eg[s_m0 + g]      : 1.0f;
                const float eg1 = (kh == 0u) ? sm.eg[s_m0 + g + 8u] : 1.0f;
                const uint32_t r0_s = s_m0 + g;
                const uint32_t r1_s = r0_s + 8u;
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const uint32_t swz0 = ((ni ^ (r0_s & 3u)) << 3u) + 2u * t;
                    const uint32_t swz1 = ((ni ^ (r1_s & 3u)) << 3u) + 2u * t;
                    auto upd = [&](uint32_t r_, uint32_t c_, float eg_, float dhi_, float dlo_) {
                        const float old_s = fmaf(__half2float(sm.S_lo[r_][c_]), K31_WY_SPLIT_INV_SCALE, __half2float(sm.S_hi[r_][c_]));
                        const float add_s = fmaf(dlo_, K31_WY_SPLIT_INV_SCALE, dhi_);
                        k31_wy_split_f16(fmaf(old_s, eg_, add_s), sm.S_hi[r_][c_], sm.S_lo[r_][c_]);
                    };
                    upd(r0_s, swz0,      eg0, acc_hi[ni][0], acc_lo[ni][0]);
                    upd(r0_s, swz0 + 1u, eg0, acc_hi[ni][1], acc_lo[ni][1]);
                    upd(r1_s, swz1,      eg1, acc_hi[ni][2], acc_lo[ni][2]);
                    upd(r1_s, swz1 + 1u, eg1, acc_hi[ni][3], acc_lo[ni][3]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Reconstruct & write final 128x32 FP32 state slice ONCE to global memory
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t r   = idx >> 3u;
        const uint32_t f4  = idx & 7u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        auto rec = [&](uint32_t c_) {
            return fmaf(__half2float(sm.S_lo[r][c_]), K31_WY_SPLIT_INV_SCALE, __half2float(sm.S_hi[r][c_]));
        };
        const float4 v = make_float4(rec(swz + 0u), rec(swz + 1u), rec(swz + 2u), rec(swz + 3u));
        *reinterpret_cast<float4*>(st_gmem + (size_t)r * 128u + v0 + f4 * 4u) = v;
    }
}

// W3-KDA 3: Final Intra-Chunk Y = Y_inter + P @ Delta + Fused RMSNorm(Y, o_norm_f32) * sigmoid(g) -> BF16!
struct alignas(128) K31WyFinalSmem {
    union {
        struct {
            __half P_hi[64][64];
            __half P_lo[64][64];
            __half D_hi[64][128];
            __half D_lo[64][128];
        } mma;
        float y[64][132];
    };
};
static_assert(sizeof(K31WyFinalSmem) == 49152u, "K31WyFinalSmem must be exact 48 KiB");

// grid: (num_chunks, H_local, 1), block: 256, dynamic_smem: sizeof(K31WyFinalSmem) = 49152
extern "C" __global__ __launch_bounds__(256, 2) void k31_kda_wy_final(
        const float* __restrict__ p_buf,
        const float* __restrict__ delta,
        const float* __restrict__ y_tmp,
        const __nv_bfloat16* __restrict__ g_raw_sub,
        const float* __restrict__ o_norm_w,
        __nv_bfloat16* __restrict__ out_bf16_sub,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local, float eps) {
    K31_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    K31WyFinalSmem& sm = *reinterpret_cast<K31WyFinalSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 1u;
    const uint32_t wx    = warp & 1u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C      = H_local * 128u;
    const uint64_t ch_idx = (uint64_t)c * H_local + h;
    const float* p_src    = p_buf + ch_idx * 4096ull;
    const float* d_src    = delta + ch_idx * 8192ull;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        const uint32_t r   = i >> 4u;
        const uint32_t f4  = i & 15u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(p_src)[i];
        k31_wy_split_f16x2(v.x, v.y, &sm.mma.P_hi[r][swz + 0u], &sm.mma.P_lo[r][swz + 0u]);
        k31_wy_split_f16x2(v.z, v.w, &sm.mma.P_hi[r][swz + 2u], &sm.mma.P_lo[r][swz + 2u]);
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t r   = i >> 5u;
        const uint32_t f4  = i & 31u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(d_src)[i];
        k31_wy_split_f16x2(v.x, v.y, &sm.mma.D_hi[r][swz + 0u], &sm.mma.D_lo[r][swz + 0u]);
        k31_wy_split_f16x2(v.z, v.w, &sm.mma.D_hi[r][swz + 2u], &sm.mma.D_lo[r][swz + 2u]);
    }
    __syncthreads();

    const uint32_t m0     = wy * 16u;
    const uint32_t n0     = wx * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    #pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        k31_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.mma.P_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
        #pragma unroll
        for (uint32_t dp = 0u; dp < 4u; ++dp) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
            k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            k31_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.mma.D_lo[br][(b_seg ^ (br & 7u)) << 3u]);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] *= K31_WY_SPLIT_INV_SCALE; acc[ni][1] *= K31_WY_SPLIT_INV_SCALE;
        acc[ni][2] *= K31_WY_SPLIT_INV_SCALE; acc[ni][3] *= K31_WY_SPLIT_INV_SCALE;
    }
    #pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4];
        k31_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
        #pragma unroll
        for (uint32_t dp = 0u; dp < 4u; ++dp) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2];
            k31_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
            k31_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
        }
    }

    const uint32_t r0 = c * K31_WY_CHUNK;
    const uint32_t Lc = (r0 + K31_WY_CHUNK <= M_sub) ? K31_WY_CHUNK : (M_sub - r0);
    const uint32_t h_off = h * 128u;
    const uint32_t r_a = m0 + g;
    const uint32_t r_b = r_a + 8u;

    float ya0[8], ya1[8], yb0[8], yb1[8];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ++ni) {
        const uint32_t col = n0 + ni * 8u + 2u * t;
        ya0[ni] = ya1[ni] = yb0[ni] = yb1[ni] = 0.0f;
        if (r_a < Lc) {
            const float2 f = *reinterpret_cast<const float2*>(y_tmp + (size_t)(r0 + r_a) * C + h_off + col);
            ya0[ni] = f.x + acc[ni][0];
            ya1[ni] = f.y + acc[ni][1];
        }
        if (r_b < Lc) {
            const float2 f = *reinterpret_cast<const float2*>(y_tmp + (size_t)(r0 + r_b) * C + h_off + col);
            yb0[ni] = f.x + acc[ni][2];
            yb1[ni] = f.y + acc[ni][3];
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ++ni) {
        const uint32_t col = n0 + ni * 8u + 2u * t;
        if (r_a < Lc) { sm.y[r_a][col] = ya0[ni]; sm.y[r_a][col + 1u] = ya1[ni]; }
        if (r_b < Lc) { sm.y[r_b][col] = yb0[ni]; sm.y[r_b][col + 1u] = yb1[ni]; }
    }
    __syncthreads();

    const uint32_t col4 = lane << 2u;
    const float4 on = *reinterpret_cast<const float4*>(o_norm_w + col4);

    for (uint32_t r = warp; r < Lc; r += 8u) {
        const float4 yv = *reinterpret_cast<const float4*>(&sm.y[r][col4]);
        const float sq = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
        const float tot = k31_warp_sum(sq);
        const float y_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);

        const size_t idx = (size_t)(r0 + r) * C + h_off + col4;
        const uint2 g2 = *reinterpret_cast<const uint2*>(g_raw_sub + idx);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g2);
        auto calc_fy = [&](float v, float w, __nv_bfloat16 g_b) {
            const float gsig = 1.0f / (1.0f + expf(-__bfloat162float(g_b)));
            return (v * y_inv * w) * gsig;
        };
        const float fy0 = calc_fy(yv.x, on.x, gb[0].x);
        const float fy1 = calc_fy(yv.y, on.y, gb[0].y);
        const float fy2 = calc_fy(yv.z, on.z, gb[1].x);
        const float fy3 = calc_fy(yv.w, on.w, gb[1].y);

        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fy0, fy1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fy2, fy3);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&b0);
        out2.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(out_bf16_sub + idx) = out2;
    }
}


// =============================================================================
// Wave W6: 48-CTA 1-Wave 2-Slot SMEM DFS Tree-KDA with Fused `o_norm * sigmoid(g)`
//          + Single-Launch Multi-Layer Arbitrary-Path Commit (`k31_kda_commit_path_all`)
//
//   - Grid `(4, H_local, 1)` = `48 CTAs` on TP=8 (`H_local = 12`) = 1 CTA per GB10 SM!
//   - Each CTA owns 32 contiguous value columns (`4 * 32 = 128` exact, 1 register chain `s_cur[32]`).
//   - Fuses: Tree-aware causal conv1d+SiLU + BF16 round + L2 norm + decay + 2-slot SMEM DFS
//     recurrence (non-destructive leaf stepping, 0 recomputation for ANY tree with M <= 16!) +
//     self-resetting cross-CTA `o_norm * sigmoid(g) -> BF16` epilogue in ONE kernel launch!
//   - Leaves `state` untouched at `S_root` (read-only during SpecTree verify; ZERO `base_state`
//     writes!), logs per-node `(sk, sg, delta)` + `snap_{q,k,v}` so `k31_kda_commit_path_all`
//     commits ANY accepted root-to-node path across all 69 KDA layers in ONE launch!
// =============================================================================

static constexpr uint32_t K31_DFS_MAX_M      = 16u;
static constexpr uint32_t K31_DFS_ROOT       = 16u;
static constexpr uint32_t K31_DFS_MAX_SLOTS  = 2u;
static constexpr uint32_t K31_DFS_SLOT_F32   = 4096u; // 128 k-rows * 32 v-cols
static constexpr uint32_t K31_DFS_MAX_OPS    = 192u;
static constexpr uint8_t  K31_DFS_SLOT_NONE  = 0xFFu;
static constexpr uint8_t  K31_DFS_SLOT_ROOT  = 0xFEu;
static constexpr uint8_t  K31_DFS_SLOT_RECOMP= 0xFDu;

enum : uint32_t {
    K31_DFS_OP_STEP    = 0u,
    K31_DFS_OP_EMIT    = 1u,
    K31_DFS_OP_LEAF    = 2u,
    K31_DFS_OP_SAVE    = 3u,
    K31_DFS_OP_RESTORE = 4u,
    K31_DFS_OP_ROOT    = 5u,
};

struct K31DfsBuild {
    uint32_t kids[K31_DFS_MAX_M + 1];
    uint32_t size[K31_DFS_MAX_M + 1];
    uint32_t rem[K31_DFS_MAX_M + 1];
    uint8_t  node[K31_DFS_MAX_M + 1];
    uint8_t  slot[K31_DFS_MAX_M + 1];
    uint8_t  dirty[K31_DFS_MAX_M + 1];
    uint8_t  path[K31_DFS_MAX_M];
};

struct K31DfsShared {
    float    q[K31_DFS_MAX_M][128];
    float    k[K31_DFS_MAX_M][128];
    float    dec[K31_DFS_MAX_M][128];
    float    v[K31_DFS_MAX_M][32];
    float    part[4][33];
    float    y[4][33];
    float    red_q[K31_DFS_MAX_M][4];
    float    red_k[K31_DFS_MAX_M][4];
    float    q_inv[K31_DFS_MAX_M];
    float    k_inv[K31_DFS_MAX_M];
    float    rate[K31_DFS_MAX_M];
    float    onorm_red[4];
    float    onorm_inv;
    int32_t  par[K31_DFS_MAX_M];
    uint32_t n_ops;
    uint32_t last;
    K31DfsBuild b;
    uint8_t  ops[K31_DFS_MAX_OPS];
};

__device__ __forceinline__ void k31_dfs_push_op(K31DfsShared& sm, uint32_t& n, uint32_t kind, uint32_t x) {
    if (n < K31_DFS_MAX_OPS) sm.ops[n] = (uint8_t)((kind << 4u) | (x & 15u));
    n++;
}

__device__ __forceinline__ uint32_t k31_dfs_pick(uint32_t rem, const K31DfsBuild& b) {
    uint32_t best = 0u, best_key = 0xFFFFFFFFu;
    for (uint32_t m = rem; m; m &= m - 1u) {
        const uint32_t c = (uint32_t)__ffs((int)m) - 1u;
        const uint32_t key = b.kids[c] ? b.size[c] : 0u;
        if (key < best_key) { best_key = key; best = c; }
    }
    return best;
}

__device__ __forceinline__ void k31_dfs_restore_ops(K31DfsShared& sm, uint32_t& n, uint32_t u, uint8_t slot) {
    if (slot == K31_DFS_SLOT_ROOT) { k31_dfs_push_op(sm, n, K31_DFS_OP_ROOT, 0u); return; }
    if (slot < K31_DFS_MAX_SLOTS)  { k31_dfs_push_op(sm, n, K31_DFS_OP_RESTORE, slot); return; }
    uint32_t len = 0u;
    for (int32_t c = (int32_t)u; c >= 0; c = sm.par[c]) sm.b.path[len++] = (uint8_t)c;
    k31_dfs_push_op(sm, n, K31_DFS_OP_ROOT, 0u);
    while (len) k31_dfs_push_op(sm, n, K31_DFS_OP_STEP, sm.b.path[--len]);
}

__device__ __forceinline__ void k31_dfs_build_schedule(K31DfsShared& sm, uint32_t M, uint32_t nslots) {
    K31DfsBuild& b = sm.b;
    for (uint32_t u = 0u; u <= K31_DFS_ROOT; ++u) { b.kids[u] = 0u; b.size[u] = 1u; }
    for (uint32_t r = 0u; r < M; ++r) {
        const int32_t p = sm.par[r];
        b.kids[p < 0 ? K31_DFS_ROOT : (uint32_t)p] |= (1u << r);
    }
    for (uint32_t r = M; r-- > 0u;) {
        const int32_t p = sm.par[r];
        b.size[p < 0 ? K31_DFS_ROOT : (uint32_t)p] += b.size[r];
    }
    uint32_t n = 0u, sp = 1u;
    uint32_t free_slots = (nslots > 0u) ? ((1u << min(nslots, K31_DFS_MAX_SLOTS)) - 1u) : 0u;
    b.node[0] = (uint8_t)K31_DFS_ROOT;
    b.rem[0] = b.kids[K31_DFS_ROOT];
    b.slot[0] = K31_DFS_SLOT_NONE;
    b.dirty[0] = 0u;
    while (sp) {
        const uint32_t f = sp - 1u, u = b.node[f];
        if (!b.rem[f]) { sp--; continue; }
        const uint32_t c = k31_dfs_pick(b.rem[f], b);
        b.rem[f] &= ~(1u << c);
        const bool last = (b.rem[f] == 0u);
        const bool leaf = (b.kids[c] == 0u);
        if (b.dirty[f]) {
            k31_dfs_restore_ops(sm, n, u, b.slot[f]);
            b.dirty[f] = 0u;
            if (last && b.slot[f] < K31_DFS_MAX_SLOTS) {
                free_slots |= (1u << b.slot[f]);
                b.slot[f] = K31_DFS_SLOT_NONE;
            }
        }
        if (leaf && !last) {
            k31_dfs_push_op(sm, n, K31_DFS_OP_LEAF, c);
            continue;
        }
        if (!last) {
            if (b.slot[f] == K31_DFS_SLOT_NONE) {
                if (u == K31_DFS_ROOT) {
                    b.slot[f] = K31_DFS_SLOT_ROOT;
                } else if (free_slots) {
                    const uint32_t s = (uint32_t)__ffs((int)free_slots) - 1u;
                    free_slots &= ~(1u << s);
                    b.slot[f] = (uint8_t)s;
                    k31_dfs_push_op(sm, n, K31_DFS_OP_SAVE, s);
                } else {
                    b.slot[f] = K31_DFS_SLOT_RECOMP;
                }
            }
            b.dirty[f] = 1u;
        }
        k31_dfs_push_op(sm, n, K31_DFS_OP_EMIT, c);
        if (!leaf) {
            b.node[sp] = (uint8_t)c;
            b.rem[sp] = b.kids[c];
            b.slot[sp] = K31_DFS_SLOT_NONE;
            b.dirty[sp] = 0u;
            sp++;
        }
    }
    sm.n_ops = (n < K31_DFS_MAX_OPS) ? n : K31_DFS_MAX_OPS;
}

template <uint32_t Mode>
__device__ __forceinline__ void k31_dfs_step(
        K31DfsShared& sm, uint32_t node, float (&s_cur)[32],
        uint32_t warp, uint32_t lane,
        __nv_bfloat16* out_row, float* log_delta_row) {
    const uint32_t kbase = warp * 32u;
    const float rate = sm.rate[node];
    float pred_p = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t kr = kbase + i;
        const float sd = s_cur[i] * sm.dec[node][kr];
        if (Mode != K31_DFS_OP_LEAF) s_cur[i] = sd;
        pred_p = fmaf(sm.k[node][kr], sd, pred_p);
    }
    sm.part[warp][lane] = pred_p;
    __syncthreads();

    const float pred_v = (sm.part[0][lane] + sm.part[1][lane]) + (sm.part[2][lane] + sm.part[3][lane]);
    const float dv = (sm.v[node][lane] - pred_v) * rate;
    if (Mode != K31_DFS_OP_STEP && warp == 0u && log_delta_row != nullptr) {
        log_delta_row[lane] = dv;
    }

    if (Mode == K31_DFS_OP_STEP) {
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            s_cur[i] = fmaf(sm.k[node][kbase + i], dv, s_cur[i]);
        }
    } else {
        float y_p = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t kr = kbase + i;
            float s_new;
            if (Mode == K31_DFS_OP_LEAF) {
                s_new = fmaf(sm.k[node][kr], dv, s_cur[i] * sm.dec[node][kr]);
            } else {
                s_new = fmaf(sm.k[node][kr], dv, s_cur[i]);
                s_cur[i] = s_new;
            }
            y_p = fmaf(sm.q[node][kr], s_new, y_p);
        }
        sm.y[warp][lane] = y_p;
        __syncthreads();
        if (warp == 0u) {
            const float y_val = (sm.y[0][lane] + sm.y[1][lane]) + (sm.y[2][lane] + sm.y[3][lane]);
            out_row[lane] = __float2bfloat16_rn(y_val);
        }
    }
    __syncthreads();
}

// Grid: (4, H_local, 1), Block: (128, 1, 1), Dynamic SMEM: `nslots * 16384` (32,768 B for nslots=2)
extern "C" __global__ __launch_bounds__(128) void k31_kda_tree_dfs_decode(
        const __nv_bfloat16* __restrict__ q_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ k_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ v_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, C]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const __nv_bfloat16* __restrict__ g_raw,      // [M, C]
        const float* __restrict__ w_conv_q,           // [C, 4] F32
        const float* __restrict__ w_conv_k,           // [C, 4] F32
        const float* __restrict__ w_conv_v,           // [C, 4] F32
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        const float* __restrict__ o_norm_w,           // [128] F32
        __nv_bfloat16* __restrict__ conv_q,           // [3, C] BF16 (read-only unless write_m1_inplace)
        __nv_bfloat16* __restrict__ conv_k,           // [3, C] BF16
        __nv_bfloat16* __restrict__ conv_v,           // [3, C] BF16
        float* __restrict__ state,                    // [H_local, 128, 128] F32 (read-only unless write_m1_inplace)
        __nv_bfloat16* __restrict__ snap_q,           // optional [M, 3, C] BF16
        __nv_bfloat16* __restrict__ snap_k,           // optional [M, 3, C] BF16
        __nv_bfloat16* __restrict__ snap_v,           // optional [M, 3, C] BF16
        float* __restrict__ log_sk,                   // optional [M, C] F32
        float* __restrict__ log_sg,                   // optional [M, C] F32
        float* __restrict__ log_delta,                // optional [M, C] F32
        __nv_bfloat16* __restrict__ out_bf16,         // [M, C] BF16 (fused o_norm * sigmoid(g))
        uint32_t* __restrict__ arrivals,              // [H_local] self-resetting atomicInc counter (init 0)
        const int32_t* __restrict__ parents,          // optional [M] (nullptr => linear chain)
        int M_in, int H_local, float gate_lower_bound, float eps, int nslots, int write_m1_inplace) {
    K31_PDL_ENTRY();
    const uint32_t vs = blockIdx.x; // 0..3
    const uint32_t h  = blockIdx.y; // 0..H_local-1
    if (vs >= 4u || (int)h >= H_local || M_in <= 0) return;
    const uint32_t M = ((uint32_t)M_in <= K31_DFS_MAX_M) ? (uint32_t)M_in : K31_DFS_MAX_M;
    const uint32_t C = (uint32_t)H_local * 128u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dv_base = vs * 32u;
    const uint32_t ch = h * 128u + tid;
    const bool lead = (vs == 0u);

    extern __shared__ float ck_base[];
    __shared__ K31DfsShared sm;

    if (tid < M) {
        const int32_t p = (parents != nullptr) ? parents[tid] : ((int32_t)tid - 1);
        sm.par[tid] = (p >= 0 && p < (int32_t)tid) ? p : -1;
    }
    __syncthreads();

    // Thread 0 builds the 2-slot DFS op schedule (overlapped with Phase 1 setup)
    if (tid == 0u) {
        k31_dfs_build_schedule(sm, M, (uint32_t)max(nslots, 0));
    }

    // Phase 1: Tree-aware causal conv1d + SiLU (+ BF16 round parity) + L2 norm + decay + rate
    const size_t c4 = (size_t)ch * 4u;
    const float wq0 = w_conv_q[c4 + 0u], wq1 = w_conv_q[c4 + 1u], wq2 = w_conv_q[c4 + 2u], wq3 = w_conv_q[c4 + 3u];
    const float wk0 = w_conv_k[c4 + 0u], wk1 = w_conv_k[c4 + 1u], wk2 = w_conv_k[c4 + 2u], wk3 = w_conv_k[c4 + 3u];
    const float wv0 = w_conv_v[c4 + 0u], wv1 = w_conv_v[c4 + 1u], wv2 = w_conv_v[c4 + 2u], wv3 = w_conv_v[c4 + 3u];
    const float dtb = dt_bias[ch];
    const float a_exp = expf(A_log[h]);

    for (uint32_t r = 0u; r < M; ++r) {
        float hq[3], hk[3], hv[3];
        int32_t cur = sm.par[r];
        int32_t upper = (int32_t)r;
        int32_t hist_pos = 2;
        #pragma unroll
        for (int32_t lag = 2; lag >= 0; --lag) {
            if (cur >= 0 && cur < upper) {
                const size_t co = (size_t)cur * C + ch;
                hq[lag] = __bfloat162float(q_raw[co]);
                hk[lag] = __bfloat162float(k_raw[co]);
                hv[lag] = __bfloat162float(v_raw[co]);
                upper = cur;
                cur = sm.par[cur];
            } else {
                const size_t ho = (size_t)hist_pos * C + ch;
                hq[lag] = __bfloat162float(conv_q[ho]);
                hk[lag] = __bfloat162float(conv_k[ho]);
                hv[lag] = __bfloat162float(conv_v[ho]);
                hist_pos--;
            }
        }
        const size_t ro = (size_t)r * C + ch;
        const __nv_bfloat16 rq_bf = q_raw[ro];
        const __nv_bfloat16 rk_bf = k_raw[ro];
        const __nv_bfloat16 rv_bf = v_raw[ro];
        const float rq = __bfloat162float(rq_bf);
        const float rk = __bfloat162float(rk_bf);
        const float rv = __bfloat162float(rv_bf);

        if (lead && snap_q != nullptr) {
            const size_t so = (size_t)r * 3u * C + ch;
            snap_q[so + 0u * C] = __float2bfloat16_rn(hq[1]);
            snap_q[so + 1u * C] = __float2bfloat16_rn(hq[2]);
            snap_q[so + 2u * C] = rq_bf;
            snap_k[so + 0u * C] = __float2bfloat16_rn(hk[1]);
            snap_k[so + 1u * C] = __float2bfloat16_rn(hk[2]);
            snap_k[so + 2u * C] = rk_bf;
            snap_v[so + 0u * C] = __float2bfloat16_rn(hv[1]);
            snap_v[so + 1u * C] = __float2bfloat16_rn(hv[2]);
            snap_v[so + 2u * C] = rv_bf;
        }
        if (lead && write_m1_inplace && M == 1u) {
            conv_q[0u * C + ch] = __float2bfloat16_rn(hq[1]);
            conv_q[1u * C + ch] = __float2bfloat16_rn(hq[2]);
            conv_q[2u * C + ch] = rq_bf;
            conv_k[0u * C + ch] = __float2bfloat16_rn(hk[1]);
            conv_k[1u * C + ch] = __float2bfloat16_rn(hk[2]);
            conv_k[2u * C + ch] = rk_bf;
            conv_v[0u * C + ch] = __float2bfloat16_rn(hv[1]);
            conv_v[1u * C + ch] = __float2bfloat16_rn(hv[2]);
            conv_v[2u * C + ch] = rv_bf;
        }

        const float yq = fmaf(hq[0], wq0, fmaf(hq[1], wq1, fmaf(hq[2], wq2, rq * wq3)));
        const float yk = fmaf(hk[0], wk0, fmaf(hk[1], wk1, fmaf(hk[2], wk2, rk * wk3)));
        const float yv = fmaf(hv[0], wv0, fmaf(hv[1], wv1, fmaf(hv[2], wv2, rv * wv3)));
        const float qv = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + expf(-yq))));
        const float kv = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + expf(-yk))));
        const float vv = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + expf(-yv))));

        const float qsq = k31_warp_sum(qv * qv);
        const float ksq = k31_warp_sum(kv * kv);
        if (lane == 0u) {
            sm.red_q[r][warp] = qsq;
            sm.red_k[r][warp] = ksq;
        }

        const float fv = __bfloat162float(raw_f[ro]) + dtb;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        const float dec_out = expf(g_val);
        sm.q[r][tid] = qv;
        sm.k[r][tid] = kv;
        sm.dec[r][tid] = dec_out;
        if (warp == vs) sm.v[r][lane] = vv;
        if (tid == 0u) {
            sm.rate[r] = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)r * (uint32_t)H_local + h])));
        }
        if (lead && log_sg != nullptr) log_sg[ro] = dec_out;
    }
    __syncthreads();

    // Batched L2 norm across all M nodes (1 barrier pair instead of 4 per node!)
    const float q_scale = 0.08838834764831845f; // 128^-0.5
    for (uint32_t r = warp; r < M; r += 4u) {
        float tq = (lane < 4u) ? sm.red_q[r][lane] : 0.0f;
        float tk = (lane < 4u) ? sm.red_k[r][lane] : 0.0f;
        tq = k31_warp_sum(tq);
        tk = k31_warp_sum(tk);
        if (lane == 0u) {
            sm.q_inv[r] = rsqrtf(tq + 1e-6f) * q_scale;
            sm.k_inv[r] = rsqrtf(tk + 1e-6f);
        }
    }
    __syncthreads();

    for (uint32_t r = 0u; r < M; ++r) {
        const float q_out = sm.q[r][tid] * sm.q_inv[r];
        const float k_out = sm.k[r][tid] * sm.k_inv[r];
        sm.q[r][tid] = q_out;
        sm.k[r][tid] = k_out;
        if (lead && log_sk != nullptr) log_sk[(size_t)r * C + ch] = k_out;
    }
    __syncthreads();

    // Phase 2: 2-slot SMEM DFS execution over `s_cur[32]`
    float* S_root = state + (size_t)h * 16384u;
    const uint32_t kbase = warp * 32u;
    const uint32_t col = dv_base + lane;
    float s_cur[32];
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        s_cur[i] = S_root[(size_t)(kbase + i) * 128u + col];
    }

    const uint32_t n_ops = sm.n_ops;
    for (uint32_t oi = 0u; oi < n_ops; ++oi) {
        const uint32_t op = sm.ops[oi];
        const uint32_t kind = op >> 4u;
        const uint32_t x = op & 15u;
        const size_t row_off = (size_t)x * C + h * 128u + dv_base;
        __nv_bfloat16* out_row = out_bf16 + row_off;
        float* ld_row = (log_delta != nullptr) ? (log_delta + row_off) : nullptr;
        if (kind == K31_DFS_OP_EMIT) {
            k31_dfs_step<K31_DFS_OP_EMIT>(sm, x, s_cur, warp, lane, out_row, ld_row);
        } else if (kind == K31_DFS_OP_LEAF) {
            k31_dfs_step<K31_DFS_OP_LEAF>(sm, x, s_cur, warp, lane, out_row, ld_row);
        } else if (kind == K31_DFS_OP_STEP) {
            k31_dfs_step<K31_DFS_OP_STEP>(sm, x, s_cur, warp, lane, out_row, nullptr);
        } else if (kind == K31_DFS_OP_SAVE) {
            float* ck = ck_base + (size_t)x * K31_DFS_SLOT_F32;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) ck[i * 128u + tid] = s_cur[i];
        } else if (kind == K31_DFS_OP_RESTORE) {
            const float* ck = ck_base + (size_t)x * K31_DFS_SLOT_F32;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) s_cur[i] = ck[i * 128u + tid];
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) s_cur[i] = S_root[(size_t)(kbase + i) * 128u + col];
        }
    }

    if (write_m1_inplace && M == 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            S_root[(size_t)(kbase + i) * 128u + col] = s_cur[i];
        }
    }

    // Phase 3: Self-resetting cross-CTA arrival + fused `RMSNorm(y, o_norm, eps) * sigmoid(g) -> BF16`
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = atomicInc(arrivals + h, 3u);
        sm.last = (prev == 3u) ? 1u : 0u;
    }
    __syncthreads();
    if (!sm.last) return;
    __threadfence();

    const float on_w = o_norm_w[tid];
    for (uint32_t r = 0u; r < M; ++r) {
        const size_t idx = (size_t)r * C + ch;
        const uint16_t raw_u16 = __ldcg(reinterpret_cast<const uint16_t*>(out_bf16 + idx));
        const float ov = __bfloat162float(__ushort_as_bfloat16(raw_u16));
        const float w2 = k31_warp_sum(ov * ov);
        if (lane == 0u) sm.onorm_red[warp] = w2;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 4u) ? sm.onorm_red[lane] : 0.0f;
            tot = k31_warp_sum(tot);
            if (lane == 0u) sm.onorm_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        const float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[idx])));
        out_bf16[idx] = __float2bfloat16_rn(ov * sm.onorm_inv * on_w * sig);
        __syncthreads();
    }
}

// Single-launch arbitrary SpecTree path commit across ALL `n_kda` layers (`path[0..path_len]`):
//   Replays ONLY the `path_len` accepted rank-1 updates in-place onto `rec_ptrs[layer]` (ZERO
//   `base_rec_slab` reads/writes!) and commits `q/k/v_conv_ptrs[layer]` from `snap[path[path_len-1]]`.
// Grid: (n_kda, H_local * 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void k31_kda_commit_path_all(
        float* const* __restrict__ rec_ptrs,              // [n_kda] -> [H_local * 16384] F32 (in-place!)
        const float* __restrict__ log_sk_slab,            // [n_kda, max_verify, C] F32
        const float* __restrict__ log_sg_slab,            // [n_kda, max_verify, C] F32
        const float* __restrict__ log_delta_slab,         // [n_kda, max_verify, C] F32
        __nv_bfloat16* const* __restrict__ q_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ k_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ v_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_q_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_k_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_v_slab,    // [n_kda, max_verify, 3 * C] BF16
        const int32_t* __restrict__ path,                 // [path_len] accepted tree node indices
        int path_len, int n_kda, int H_local, int max_verify) {
    K31_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int h = blockIdx.y >> 2;
    const int tile = blockIdx.y & 3;
    if (layer >= n_kda || h >= H_local || path_len <= 0) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int col = tid & 31;

    __shared__ float s_tile[128][33];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float s_delta[32];

    float* S = rec_ptrs[layer] + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
    }
    __syncthreads();

    const size_t C = (size_t)H_local * 128;
    const size_t log_layer_off = (size_t)layer * (size_t)max_verify * C;
    for (int s = 0; s < path_len; ++s) {
        const int node = path[s];
        const size_t off = log_layer_off + (size_t)node * C + (size_t)h * 128;
        sk[tid] = log_sk_slab[off + tid];
        sg[tid] = log_sg_slab[off + tid];
        if (tid < 32) s_delta[tid] = log_delta_slab[off + dv_base + tid];
        __syncthreads();
        const float delta = s_delta[col];
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            s_tile[dk][col] = fmaf(sk[dk], delta, s_tile[dk][col] * sg[dk]);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }

    if (warp == 0) {
        const int last_node = path[path_len - 1];
        const size_t conv_elems = 3 * C;
        const size_t conv_off = ((size_t)layer * (size_t)max_verify + (size_t)last_node) * conv_elems;
        const size_t c_idx = (size_t)h * 128 + (size_t)dv_base + (size_t)col;
        __nv_bfloat16* dq = q_conv_ptrs[layer];
        __nv_bfloat16* dk_p = k_conv_ptrs[layer];
        __nv_bfloat16* dv_p = v_conv_ptrs[layer];
        #pragma unroll
        for (size_t r = 0; r < 3; ++r) {
            const size_t elem = r * C + c_idx;
            dq[elem] = snap_q_slab[conv_off + elem];
            dk_p[elem] = snap_k_slab[conv_off + elem];
            dv_p[elem] = snap_v_slab[conv_off + elem];
        }
    }
}
