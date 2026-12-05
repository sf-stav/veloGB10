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
