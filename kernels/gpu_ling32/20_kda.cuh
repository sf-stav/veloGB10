// gpu_ling32/20_kda.cuh: Kimi Delta Attention (35 of 42 layers in inclusionAI/Ling-3.2-air).
//
// Exact reference: BailingMoeV3KimiDeltaAttention (modeling_bailing_moe_v3_vl.py L1237-1441) + fla.ops.kda:
//   1. Separate causal ShortConvolution(k=4, activation='silu') on Q, K, V (proj_size = H_local * 128).
//      Conv state per stream: [C, 3] f32 holding the last 3 inputs.
//   2. Channel-wise decay gate g [T, H_local, 128]:
//        if lower_bound < 0 (Ling-3.2: -5.0):
//          g = lower_bound * sigmoid(exp(A_log[h]) * (f_proj + dt_bias[h, d]))
//        else:
//          g = -exp(A_log[h]) * softplus(f_proj + dt_bias[h, d])
//      Beta [T, H_local]: beta = sigmoid(b_proj).
//   3. L2-norm Q and K per head (eps=1e-6), scale Q by 1/sqrt(128).
//   4. Channel-wise delta recurrence on S[H_local, K=128, V=128] (kept in shared memory for the whole token loop!):
//        S[k, v] *= exp(g[k])
//        kv_mem[v] = sum_k k[k] * S[k, v]
//        delta[v] = beta * (v[v] - kv_mem[v])
//        S[k, v] += k[k] * delta[v]
//        o[v]     = sum_k q[k] * S[k, v]
//   5. Output norm: FusedRMSNormGated(head_dim=128, eps=1e-6, activation='sigmoid'):
//        o = rmsnorm(o) * o_norm_w * sigmoid(g_out).

// =============================================================================
// 1. Causal depthwise ShortConvolution(k=4, silu) — handles M >= 1 tokens sequentially per channel,
//    with optional checkpoint save at step `snap_at` (for speculative verify rollback).
//    grid: (ceil(C/256), 1), block: 256.
// =============================================================================
extern "C" __global__ void ling32_kda_conv1d(
        const __nv_bfloat16* __restrict__ x_in,   // [M, C]
        const __nv_bfloat16* __restrict__ w,      // [C, 4] (squeeze of [C, 1, 4])
        float* __restrict__ state,                // [C, 3] (in-place updated)
        float* __restrict__ snap_out,             // optional [C, 3] snapshot saved BEFORE processing (if non-null)
        __nv_bfloat16* __restrict__ y_out,        // [M, C]
        int M, int C) {
    LING32_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);
    float s0 = state[(size_t)c * 3 + 0];
    float s1 = state[(size_t)c * 3 + 1];
    float s2 = state[(size_t)c * 3 + 2];
    if (snap_out) {
        snap_out[(size_t)c * 3 + 0] = s0;
        snap_out[(size_t)c * 3 + 1] = s1;
        snap_out[(size_t)c * 3 + 2] = s2;
    }
    for (int t = 0; t < M; ++t) {
        const float xt = __bfloat162float(x_in[(size_t)t * C + c]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        const float y = acc / (1.0f + expf(-acc)); // SiLU
        y_out[(size_t)t * C + c] = __float2bfloat16_rn(y);
        s0 = s1; s1 = s2; s2 = xt;
    }
    state[(size_t)c * 3 + 0] = s0;
    state[(size_t)c * 3 + 1] = s1;
    state[(size_t)c * 3 + 2] = s2;
}

// =============================================================================
// 1b. Fused 3-stream ShortConvolution(k=4, silu) for Q, K, V in ONE launch!
//     grid: (ceil(C/256), 3, 1), block: 256 (blockIdx.y = 0:Q, 1:K, 2:V).
//     If `conv_mid != nullptr`, saves the exact post-token conv state [M, 3, C, 3] after each token `t`
//     so speculative verification rollback restores `lane.kda_conv` bit-exactly for any accepted count `0..=M-1`!
// =============================================================================
extern "C" __global__ void ling32_kda_conv1d_x3(
        const __nv_bfloat16* __restrict__ x_q,
        const __nv_bfloat16* __restrict__ x_k,
        const __nv_bfloat16* __restrict__ x_v,
        const __nv_bfloat16* __restrict__ w_q,
        const __nv_bfloat16* __restrict__ w_k,
        const __nv_bfloat16* __restrict__ w_v,
        float* __restrict__ state_base,         // [3, C, 3]
        float* __restrict__ conv_mid,           // optional [M/mid_stride, 3, C, 3]
        __nv_bfloat16* __restrict__ y_q,
        __nv_bfloat16* __restrict__ y_k,
        __nv_bfloat16* __restrict__ y_v,
        int M, int C, int mid_stride) {
    LING32_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (c >= C || s >= 3) return;
    const __nv_bfloat16* x_in = (s == 0) ? x_q : (s == 1) ? x_k : x_v;
    const __nv_bfloat16* w    = (s == 0) ? w_q : (s == 1) ? w_k : w_v;
    __nv_bfloat16* y_out      = (s == 0) ? y_q : (s == 1) ? y_k : y_v;
    float* state = state_base + (size_t)s * C * 3;
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + (size_t)c * 4));
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
    float s0 = state[(size_t)c * 3 + 0];
    float s1 = state[(size_t)c * 3 + 1];
    float s2 = state[(size_t)c * 3 + 2];
    const int ms = (mid_stride > 0) ? mid_stride : 1;
    for (int t = 0; t < M; ++t) {
        const float xt = __bfloat162float(x_in[(size_t)t * C + c]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        const float y = acc / (1.0f + expf(-acc));
        y_out[(size_t)t * C + c] = __float2bfloat16_rn(y);
        s0 = s1; s1 = s2; s2 = xt;
        if (conv_mid && ((t + 1) % ms == 0)) {
            const int slot = ((t + 1) / ms) - 1;
            float* dst = conv_mid + (((size_t)slot * 3 + s) * C + c) * 3;
            dst[0] = s0; dst[1] = s1; dst[2] = s2;
        }
    }
    state[(size_t)c * 3 + 0] = s0;
    state[(size_t)c * 3 + 1] = s1;
    state[(size_t)c * 3 + 2] = s2;
}

// =============================================================================
// 2. Fused KDA channel-wise decay gate + beta sigmoid
//    grid: (ceil(H_local * D / 256), M), block: 256.
// =============================================================================
extern "C" __global__ void ling32_kda_gate(
        const __nv_bfloat16* __restrict__ f_raw,   // [M, H_local * D]
        const __nv_bfloat16* __restrict__ b_raw,   // [M, H_local]
        const float* __restrict__ A_log,           // [H_local]
        const float* __restrict__ dt_bias,         // [H_local * D]
        float* __restrict__ g_out,                 // [M, H_local * D] (log-space decay)
        float* __restrict__ beta_out,              // [M, H_local]
        int M, int H, int D, float lower_bound) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int C = H * D;
    if (t >= M || idx >= C) return;
    const int h = idx / D;
    const float x = __bfloat162float(f_raw[(size_t)t * C + idx]) + dt_bias[idx];
    const float a = expf(A_log[h]);
    float g;
    if (lower_bound < 0.0f) {
        // fla.ops.kda.gate.naive_kda_lowerbound_gate: lower_bound * sigmoid(exp(A_log) * (g + dt_bias))
        const float z = a * x;
        const float sig = 1.0f / (1.0f + expf(-z));
        g = lower_bound * sig;
    } else {
        // softplus(x) = x > 20 ? x : log1p(exp(x))
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        g = -a * sp;
    }
    g_out[(size_t)t * C + idx] = g;
    if (idx % D == 0) {
        const float bv = __bfloat162float(b_raw[(size_t)t * H + h]);
        beta_out[(size_t)t * H + h] = 1.0f / (1.0f + expf(-bv));
    }
}

// =============================================================================
// 3. Register-Resident Coalesced `float4` KDA Recurrent Step (State layout: `[H, V=128, K=128]`)
//    Each warp (32 lanes) owns ONE V-row (`v_row in 0..127`), holding `float4 s = S[h, v_row, lane*4]`
//    ENTIRELY IN 4 REGISTERS (ZERO shared memory for `S`, 100% coalesced 512-B warp loads & stores,
//    100% warp active, ZERO `__syncthreads()` inside dot products!).
//    8 warps/CTA = 8 V-rows/CTA -> grid = (16, H_local, 1) = 64 blocks on TP8, 512 on TP1!
// =============================================================================
#define L32_KDA_D 128
#define L32_KDA_V_PER_CTA 8

__device__ __forceinline__ void l32_kda_load_qk_norm(
        const __nv_bfloat16* __restrict__ q_tok,
        const __nv_bfloat16* __restrict__ k_tok,
        const float* __restrict__ g_tok,
        float q_sh[L32_KDA_D],
        float k_sh[L32_KDA_D],
        float d_sh[L32_KDA_D],
        float sq_w[4],
        float sk_w[4],
        int tid) {
    if (tid < 128) {
        const float qv = __bfloat162float(q_tok[tid]);
        const float kv = __bfloat162float(k_tok[tid]);
        const float q2 = l32_warp_sum(qv * qv);
        const float k2 = l32_warp_sum(kv * kv);
        if ((tid & 31) == 0) { sq_w[tid >> 5] = q2; sk_w[tid >> 5] = k2; }
        q_sh[tid] = qv;
        k_sh[tid] = kv;
        d_sh[tid] = expf(g_tok[tid]);
    }
    __syncthreads();
    if (tid < 128) {
        const float q_inv = rsqrtf((sq_w[0] + sq_w[1]) + (sq_w[2] + sq_w[3]) + 1e-6f) * 0.08838834764831845f;
        const float k_inv = rsqrtf((sk_w[0] + sk_w[1]) + (sk_w[2] + sk_w[3]) + 1e-6f);
        q_sh[tid] *= q_inv;
        k_sh[tid] *= k_inv;
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256) void ling32_kda_recurrent(
        const __nv_bfloat16* __restrict__ q,      // [M, H * 128]
        const __nv_bfloat16* __restrict__ k,      // [M, H * 128]
        const __nv_bfloat16* __restrict__ v,      // [M, H * 128]
        const float* __restrict__ g,              // [M, H * 128]
        const float* __restrict__ beta,           // [M, H]
        float* __restrict__ state,                // [H, V=128, K=128] (in-place updated)
        float* __restrict__ mid_states,           // optional [M, H, V=128, K=128] per-step snapshots
        float* __restrict__ out,                  // [M, H * 128]
        int M, int H) {
    LING32_PDL_ENTRY();
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5, lane = tid & 31;
    const int v_row = blockIdx.x * L32_KDA_V_PER_CTA + warp;
    const int h = blockIdx.y;
    if (h >= H || v_row >= L32_KDA_D) return;

    __shared__ float q_sh[L32_KDA_D];
    __shared__ float k_sh[L32_KDA_D];
    __shared__ float d_sh[L32_KDA_D];
    __shared__ float sq_w[4], sk_w[4];

    float* S_row = state + ((size_t)h * L32_KDA_D + v_row) * L32_KDA_D;
    float4 s = *reinterpret_cast<const float4*>(S_row + lane * 4);

    const int C = H * L32_KDA_D;
    for (int t = 0; t < M; ++t) {
        const size_t h_base = (size_t)t * C + h * L32_KDA_D;
        l32_kda_load_qk_norm(q + h_base, k + h_base, g + h_base, q_sh, k_sh, d_sh, sq_w, sk_w, tid);
        const float4 d4 = *reinterpret_cast<const float4*>(d_sh + lane * 4);
        const float4 k4 = *reinterpret_cast<const float4*>(k_sh + lane * 4);
        const float4 q4 = *reinterpret_cast<const float4*>(q_sh + lane * 4);

        s.x *= d4.x; s.y *= d4.y; s.z *= d4.z; s.w *= d4.w;
        const float kv = l32_warp_sum(fmaf(s.x, k4.x, fmaf(s.y, k4.y, fmaf(s.z, k4.z, s.w * k4.w))));
        const float vt = __bfloat162float(v[h_base + v_row]);
        const float delta = (vt - kv) * beta[(size_t)t * H + h];
        s.x = fmaf(k4.x, delta, s.x);
        s.y = fmaf(k4.y, delta, s.y);
        s.z = fmaf(k4.z, delta, s.z);
        s.w = fmaf(k4.w, delta, s.w);
        const float o = l32_warp_sum(fmaf(s.x, q4.x, fmaf(s.y, q4.y, fmaf(s.z, q4.z, s.w * q4.w))));
        if (lane == 0) out[h_base + v_row] = o;
        if (mid_states && (t + 1 < M)) {
            float* ms_row = mid_states + (((size_t)t * H + h) * L32_KDA_D + v_row) * L32_KDA_D;
            *reinterpret_cast<float4*>(ms_row + lane * 4) = s;
        }
        __syncthreads();
    }
    *reinterpret_cast<float4*>(S_row + lane * 4) = s;
}

// =============================================================================
// 4. FusedRMSNormGated(head_dim=128, eps=1e-6, activation='sigmoid')
//    o_out[t, h, d] = (o_in[t, h, d] * rsqrt(mean(o_in^2) + eps)) * o_norm_w[d] * sigmoid(g_out[t, h, d])
//    Outputs F16 directly for MXFP8/FP8 o_proj GEMM (and optionally BF16).
//    grid: (H_local, M), block: 128.
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_kda_o_norm_sigmoid(
        const float* __restrict__ o_in,           // [M, H * 128]
        const __nv_bfloat16* __restrict__ g_out,  // [M, H * 128]
        const __nv_bfloat16* __restrict__ w_norm, // [128]
        __half* __restrict__ y_f16,               // [M, H * 128]
        __nv_bfloat16* __restrict__ y_bf16,       // optional [M, H * 128]
        int M, int H, float eps) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= H || t >= M) return;
    const size_t idx = ((size_t)t * H + h) * 128 + d;
    const float ov = o_in[idx];
    __shared__ float s_w[4];
    const float p = l32_warp_sum(ov * ov);
    if ((d & 31) == 0) s_w[d >> 5] = p;
    __syncthreads();
    const float inv = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 128.0f) + eps);
    const float gv = __bfloat162float(g_out[idx]);
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float y = ov * inv * __bfloat162float(w_norm[d]) * sig;
    if (y_f16) y_f16[idx] = __float2half_rn(y);
    if (y_bf16) y_bf16[idx] = __float2bfloat16_rn(y);
}

// =============================================================================
// 5. Phase 3 — Chunk-64 Tensor-Core KDA Prefill (WY-form delta rule, 64x fewer sequential steps!)
//    Matches `ling32_kda_recurrent` on arbitrary M >= 1 (including partial tail chunks),
//    and optionally saves per-chunk (every 64 tokens) KDA state checkpoints for Copy-Span Tier 2!
// =============================================================================
#define L32_KDA_CHUNK 64

// Step 5a: L2-norm Q/K, compute cumulative log-decay G[t, k], and emit F16 matrices:
//   k_dec[c, h, 64, 128], q_dec[c, h, 64, 128], k_end_t[c, h, 128, 64], g_last[c, h, 128],
//   plus k_norm[c, h, 64, 128] (f16), q_norm[c, h, 64, 128] (f16), G_cum[c, h, 64, 128] (f32).
// grid: (n_chunks, H_local), block: 128 (thread k owns key channel k in 0..127).
extern "C" __global__ __launch_bounds__(128) void ling32_kda_chunk_prep(
        const __nv_bfloat16* __restrict__ q,        // [M, H * 128]
        const __nv_bfloat16* __restrict__ k,        // [M, H * 128]
        const float* __restrict__ g,                // [M, H * 128]
        __half* __restrict__ q_norm_out,            // [n_chunks, H, 64, 128]
        __half* __restrict__ k_norm_out,            // [n_chunks, H, 64, 128]
        float* __restrict__ g_cum_out,              // [n_chunks, H, 64, 128]
        __half* __restrict__ q_dec_out,             // [n_chunks, H, 64, 128]
        __half* __restrict__ k_dec_out,             // [n_chunks, H, 64, 128]
        __half* __restrict__ k_end_t_out,           // [n_chunks, H, 128, 64]
        float* __restrict__ g_last_out,             // [n_chunks, H, 128]
        int M, int H) {
    LING32_PDL_ENTRY();
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int t0 = c * L32_KDA_CHUNK;
    const int L = min(L32_KDA_CHUNK, M - t0);
    if (h >= H || L <= 0) return;

    const size_t ch_base = ((size_t)c * H + h) * (L32_KDA_CHUNK * 128);
    __half* qn_dst = q_norm_out + ch_base;
    __half* kn_dst = k_norm_out + ch_base;
    float*  gc_dst = g_cum_out + ch_base;
    __half* qd_dst = q_dec_out + ch_base;
    __half* kd_dst = k_dec_out + ch_base;
    __half* ke_dst = k_end_t_out + ch_base;
    float*  gl_dst = g_last_out + ((size_t)c * H + h) * 128;

    __shared__ float sq_w[4], sk_w[4];
    const int warp = d >> 5, lane = d & 31;

    float g_cum = 0.0f;
    for (int t = 0; t < L32_KDA_CHUNK; ++t) {
        if (t < L) {
            const size_t idx = ((size_t)(t0 + t) * H + h) * 128 + d;
            const float qv = __bfloat162float(q[idx]);
            const float kv = __bfloat162float(k[idx]);
            const float q2 = l32_warp_sum(qv * qv);
            const float k2 = l32_warp_sum(kv * kv);
            if (lane == 0) { sq_w[warp] = q2; sk_w[warp] = k2; }
            __syncthreads();
            const float q_inv = rsqrtf((sq_w[0] + sq_w[1]) + (sq_w[2] + sq_w[3]) + 1e-6f) * 0.08838834764831845f;
            const float k_inv = rsqrtf((sk_w[0] + sk_w[1]) + (sk_w[2] + sk_w[3]) + 1e-6f);
            const float qn = qv * q_inv;
            const float kn = kv * k_inv;
            g_cum += g[idx];
            const float eg = expf(g_cum);
            qn_dst[t * 128 + d] = __float2half_rn(qn);
            kn_dst[t * 128 + d] = __float2half_rn(kn);
            gc_dst[t * 128 + d] = g_cum;
            qd_dst[t * 128 + d] = __float2half_rn(qn * eg);
            kd_dst[t * 128 + d] = __float2half_rn(kn * eg);
            __syncthreads();
        } else {
            qn_dst[t * 128 + d] = __float2half_rn(0.0f);
            kn_dst[t * 128 + d] = __float2half_rn(0.0f);
            gc_dst[t * 128 + d] = g_cum;
            qd_dst[t * 128 + d] = __float2half_rn(0.0f);
            kd_dst[t * 128 + d] = __float2half_rn(0.0f);
        }
    }
    const float g_last = g_cum;
    gl_dst[d] = expf(g_last);
    for (int t = 0; t < L32_KDA_CHUNK; ++t) {
        const float ke = (t < L) ? (__half2float(kn_dst[t * 128 + d]) * expf(g_last - gc_dst[t * 128 + d])) : 0.0f;
        ke_dst[d * L32_KDA_CHUNK + t] = __float2half_rn(ke);
    }
}

// Step 5b: Build strictly lower-triangular A[64, 64] & causal QK[64, 64] per (chunk, head) in parallel,
//          invert unit lower-triangular (I + A) -> T[64, 64] in shared memory, emit T_f16 & QK_f16.
// grid: (n_chunks, H_local), block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128) void ling32_kda_chunk_mat(
        const __half* __restrict__ q_norm,          // [n_chunks, H, 64, 128]
        const __half* __restrict__ k_norm,          // [n_chunks, H, 64, 128]
        const float* __restrict__ g_cum,            // [n_chunks, H, 64, 128]
        const float* __restrict__ beta,             // [M, H]
        __half* __restrict__ T_out,                 // [n_chunks, H, 64, 64]
        __half* __restrict__ QK_out,                // [n_chunks, H, 64, 64]
        int M, int H) {
    LING32_PDL_ENTRY();
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int t0 = c * L32_KDA_CHUNK;
    const int L = min(L32_KDA_CHUNK, M - t0);
    if (h >= H || L <= 0) return;

    const size_t ch_base = ((size_t)c * H + h) * (L32_KDA_CHUNK * 128);
    const __half* qn = q_norm + ch_base;
    const __half* kn = k_norm + ch_base;
    const float*  gc = g_cum + ch_base;

    __shared__ float A_sh[64][64];
    __shared__ float QK_sh[64][64];

    for (int idx = tid; idx < 64 * 64; idx += 128) {
        const int r = idx >> 6, col = idx & 63;
        A_sh[r][col] = (r == col && r < L) ? 1.0f : 0.0f;
        QK_sh[r][col] = 0.0f;
    }
    __syncthreads();

    // Compute all pairs (t, j) with 0 <= j <= t < L; each warp computes 1 pair across 128 dims (4 dims/lane).
    const int n_pairs = (L * (L + 1)) >> 1;
    for (int p = warp; p < n_pairs; p += 4) {
        // Recover triangular coordinates (t, j) from p = t*(t+1)/2 + j
        int t = (int)(floorf(0.5f * (sqrtf(8.0f * (float)p + 1.0f) - 1.0f)));
        while (((t + 1) * (t + 2)) / 2 <= p) ++t;
        while ((t * (t + 1)) / 2 > p) --t;
        const int j = p - ((t * (t + 1)) >> 1);

        const __half* qt = qn + t * 128;
        const __half* kt = kn + t * 128;
        const __half* kj = kn + j * 128;
        const float*  gt = gc + t * 128;
        const float*  gj = gc + j * 128;

        float acc_kk = 0.0f, acc_qk = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            const float dec = expf(gt[d] - gj[d]);
            const float kjd = __half2float(kj[d]) * dec;
            acc_qk = fmaf(__half2float(qt[d]), kjd, acc_qk);
            if (j < t) {
                acc_kk = fmaf(__half2float(kt[d]), kjd, acc_kk);
            }
        }
        acc_qk = l32_warp_sum(acc_qk);
        acc_kk = l32_warp_sum(acc_kk);
        if (lane == 0) {
            QK_sh[t][j] = acc_qk;
            if (j < t) {
                const float bt = beta[(size_t)(t0 + t) * H + h];
                A_sh[t][j] = bt * acc_kk;
            }
        }
    }
    __syncthreads();

    // Invert unit lower-triangular (I + A_strict) -> T in-place inside A_sh!
    // For row t = 1..L-1, for each j < t in parallel: T[t, j] = -A[t, j] - sum_{r=j+1..t-1} A[t, r] * T[r, j].
    // Must sync between reading original row `A_sh[t][r]` (r > j) and overwriting `A_sh[t][j]` so
    // warp 1 (tid >= 32) never clobbers `A_sh[t][32..t-1]` before warp 0 finishes reading it!
    for (int t = 1; t < L; ++t) {
        float s = 0.0f;
        if (tid < t) {
            const int j = tid;
            s = -A_sh[t][j];
            for (int r = j + 1; r < t; ++r) {
                s = fmaf(-A_sh[t][r], A_sh[r][j], s);
            }
        }
        __syncthreads();
        if (tid < t) {
            A_sh[t][tid] = s;
        }
        __syncthreads();
    }

    const size_t m_base = ((size_t)c * H + h) * (64 * 64);
    __half* t_dst = T_out + m_base;
    __half* qk_dst = QK_out + m_base;
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        const int r = idx >> 6, col = idx & 63;
        t_dst[idx] = __float2half_rn(A_sh[r][col]);
        qk_dst[idx] = __float2half_rn(QK_sh[r][col]);
    }
}

// Step 5c: Inter-chunk Tensor-Core KDA state scan (only ceil(M/64) steps instead of M!).
//   grid: (4, H_local), block: 128 (4 warps; each CTA owns 1 head and 32 V-columns).
//   Optional `ckpt_states`: [n_chunks, H, 128, 128] f32 post-chunk state snapshots (for Copy-Span Tier 2!).
extern "C" __global__ __launch_bounds__(128) void ling32_kda_chunk_scan(
        const __half* __restrict__ q_dec,           // [n_chunks, H, 64, 128]
        const __half* __restrict__ k_dec,           // [n_chunks, H, 64, 128]
        const __half* __restrict__ k_end_t,         // [n_chunks, H, 128, 64]
        const float* __restrict__ g_last,           // [n_chunks, H, 128]
        const __half* __restrict__ T_mat,           // [n_chunks, H, 64, 64]
        const __half* __restrict__ QK_mat,          // [n_chunks, H, 64, 64]
        const __nv_bfloat16* __restrict__ v,        // [M, H * 128]
        const float* __restrict__ beta,             // [M, H]
        float* __restrict__ state,                  // [H, 128, 128] (in-place updated)
        float* __restrict__ ckpt_states,            // optional [n_chunks, H, 128, 128]
        float* __restrict__ out,                    // [M, H * 128]
        int M, int H) {
    LING32_PDL_ENTRY();
    const int vc0 = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (h >= H) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int n_chunks = (M + L32_KDA_CHUNK - 1) / L32_KDA_CHUNK;

    __shared__ float S_sh[128][33];
    __shared__ __half S_f16[128][32];
    __shared__ __half U_f16[64][32];
    __shared__ float s_scale_w[4];
    __shared__ float g_sh[128];

    float* S_glob = state + (size_t)h * 128 * 128;
    // Transposed [H, V=128, K=128] state layout (100% coalesced across K=128!)
    #pragma unroll
    for (int col = 0; col < 32; ++col) {
        S_sh[tid][col] = S_glob[(vc0 + col) * 128 + tid];
    }
    __syncthreads();

    auto pack_h2 = [](__half a, __half b) -> uint32_t {
        __half2 h2 = __halves2half2(a, b);
        return *reinterpret_cast<uint32_t*>(&h2);
    };

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * L32_KDA_CHUNK;
        const int L = min(L32_KDA_CHUNK, M - t0);
        const size_t ch_base = ((size_t)c * H + h) * (L32_KDA_CHUNK * 128);
        const size_t m_base  = ((size_t)c * H + h) * (64 * 64);
        const __half* kd_c = k_dec + ch_base;
        const __half* qd_c = q_dec + ch_base;
        const __half* ke_c = k_end_t + ch_base;
        const __half* T_c  = T_mat + m_base;
        const __half* QK_c = QK_mat + m_base;
        g_sh[tid] = g_last[((size_t)c * H + h) * 128 + tid];

        // Scale S_sh into S_f16 safely (prevents FP16 overflow/underflow for any state magnitude!)
        float rmax = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; ++col) rmax = fmaxf(rmax, fabsf(S_sh[tid][col]));
        rmax = l32_warp_max(rmax);
        if (lane == 0) s_scale_w[warp] = rmax;
        __syncthreads();
        const float smax = fmaxf(fmaxf(s_scale_w[0], s_scale_w[1]), fmaxf(s_scale_w[2], s_scale_w[3]));
        const float s_scale = (smax > 1e-12f) ? (smax * (1.0f / 16.0f)) : 1.0f;
        const float s_inv = 1.0f / s_scale;
        #pragma unroll
        for (int col = 0; col < 32; ++col) {
            S_f16[tid][col] = __float2half_rn(S_sh[tid][col] * s_inv);
        }
        __syncthreads();

        // 1. kv_0[64, 32] = (k_dec[64, 128] @ S_f16[128, 32]) * s_scale
        //    Then rhs[t, col] = beta[t] * (v[t, vc0 + col] - kv_0[t, col]) -> U_f16[64, 32]
        {
            const int m0 = warp * 16;
            const int ra = m0 + gid, rb = m0 + gid + 8;
            float acc[4][4] = {{0}};
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&kd_c[ra * 128 + k0 + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&kd_c[rb * 128 + k0 + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&kd_c[ra * 128 + k0 + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&kd_c[rb * 128 + k0 + 8 + 2 * tig]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = j * 8 + gid;
                    const uint32_t b0 = pack_h2(S_f16[k0 + 2 * tig][col], S_f16[k0 + 2 * tig + 1][col]);
                    const uint32_t b1 = pack_h2(S_f16[k0 + 8 + 2 * tig][col], S_f16[k0 + 9 + 2 * tig][col]);
                    l32_mma_f16(acc[j], a0, a1, a2, a3, b0, b1);
                }
            }
            const float ba = (ra < L) ? beta[(size_t)(t0 + ra) * H + h] : 0.0f;
            const float bb = (rb < L) ? beta[(size_t)(t0 + rb) * H + h] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * tig;
                if (ra < L) {
                    const size_t va_base = ((size_t)(t0 + ra) * H + h) * 128 + vc0 + c0;
                    const float r0 = ba * (__bfloat162float(v[va_base])     - acc[j][0] * s_scale);
                    const float r1 = ba * (__bfloat162float(v[va_base + 1]) - acc[j][1] * s_scale);
                    U_f16[ra][c0]     = __float2half_rn(r0);
                    U_f16[ra][c0 + 1] = __float2half_rn(r1);
                } else {
                    U_f16[ra][c0] = __float2half_rn(0.0f); U_f16[ra][c0 + 1] = __float2half_rn(0.0f);
                }
                if (rb < L) {
                    const size_t vb_base = ((size_t)(t0 + rb) * H + h) * 128 + vc0 + c0;
                    const float r2 = bb * (__bfloat162float(v[vb_base])     - acc[j][2] * s_scale);
                    const float r3 = bb * (__bfloat162float(v[vb_base + 1]) - acc[j][3] * s_scale);
                    U_f16[rb][c0]     = __float2half_rn(r2);
                    U_f16[rb][c0 + 1] = __float2half_rn(r3);
                } else {
                    U_f16[rb][c0] = __float2half_rn(0.0f); U_f16[rb][c0 + 1] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // 2. U[64, 32] = T[64, 64] @ rhs[64, 32] -> write back into U_f16[64, 32]
        //    (All warps finish reading rhs before writing U into U_f16!)
        float u_acc[4][4] = {{0}};
        {
            const int m0 = warp * 16;
            const int ra = m0 + gid, rb = m0 + gid + 8;
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&T_c[ra * 64 + k0 + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&T_c[rb * 64 + k0 + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&T_c[ra * 64 + k0 + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&T_c[rb * 64 + k0 + 8 + 2 * tig]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = j * 8 + gid;
                    const uint32_t b0 = pack_h2(U_f16[k0 + 2 * tig][col], U_f16[k0 + 2 * tig + 1][col]);
                    const uint32_t b1 = pack_h2(U_f16[k0 + 8 + 2 * tig][col], U_f16[k0 + 9 + 2 * tig][col]);
                    l32_mma_f16(u_acc[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
        {
            const int m0 = warp * 16;
            const int ra = m0 + gid, rb = m0 + gid + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * tig;
                U_f16[ra][c0]     = __float2half_rn((ra < L) ? u_acc[j][0] : 0.0f);
                U_f16[ra][c0 + 1] = __float2half_rn((ra < L) ? u_acc[j][1] : 0.0f);
                U_f16[rb][c0]     = __float2half_rn((rb < L) ? u_acc[j][2] : 0.0f);
                U_f16[rb][c0 + 1] = __float2half_rn((rb < L) ? u_acc[j][3] : 0.0f);
            }
        }
        __syncthreads();

        // 3. O[64, 32] = (q_dec[64, 128] @ S_f16[128, 32]) * s_scale + QK[64, 64] @ U_f16[64, 32]
        {
            const int m0 = warp * 16;
            const int ra = m0 + gid, rb = m0 + gid + 8;
            float os[4][4] = {{0}};
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&qd_c[ra * 128 + k0 + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&qd_c[rb * 128 + k0 + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&qd_c[ra * 128 + k0 + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&qd_c[rb * 128 + k0 + 8 + 2 * tig]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = j * 8 + gid;
                    const uint32_t b0 = pack_h2(S_f16[k0 + 2 * tig][col], S_f16[k0 + 2 * tig + 1][col]);
                    const uint32_t b1 = pack_h2(S_f16[k0 + 8 + 2 * tig][col], S_f16[k0 + 9 + 2 * tig][col]);
                    l32_mma_f16(os[j], a0, a1, a2, a3, b0, b1);
                }
            }
            float oi[4][4] = {{0}};
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&QK_c[ra * 64 + k0 + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&QK_c[rb * 64 + k0 + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&QK_c[ra * 64 + k0 + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&QK_c[rb * 64 + k0 + 8 + 2 * tig]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = j * 8 + gid;
                    const uint32_t b0 = pack_h2(U_f16[k0 + 2 * tig][col], U_f16[k0 + 2 * tig + 1][col]);
                    const uint32_t b1 = pack_h2(U_f16[k0 + 8 + 2 * tig][col], U_f16[k0 + 9 + 2 * tig][col]);
                    l32_mma_f16(oi[j], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * tig;
                if (ra < L) {
                    const size_t oa = ((size_t)(t0 + ra) * H + h) * 128 + vc0 + c0;
                    out[oa]     = fmaf(os[j][0], s_scale, oi[j][0]);
                    out[oa + 1] = fmaf(os[j][1], s_scale, oi[j][1]);
                }
                if (rb < L) {
                    const size_t ob = ((size_t)(t0 + rb) * H + h) * 128 + vc0 + c0;
                    out[ob]     = fmaf(os[j][2], s_scale, oi[j][2]);
                    out[ob + 1] = fmaf(os[j][3], s_scale, oi[j][3]);
                }
            }
        }

        // 4. State update: S_sh[128, 32] = g_last[128] * S_sh[128, 32] + k_end_t[128, 64] @ U_f16[64, 32]
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const int m0 = (warp * 2 + kb) * 16;
            const int ra = m0 + gid, rb = m0 + gid + 8;
            float ds[4][4] = {{0}};
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ke_c[ra * 64 + k0 + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ke_c[rb * 64 + k0 + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ke_c[ra * 64 + k0 + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ke_c[rb * 64 + k0 + 8 + 2 * tig]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = j * 8 + gid;
                    const uint32_t b0 = pack_h2(U_f16[k0 + 2 * tig][col], U_f16[k0 + 2 * tig + 1][col]);
                    const uint32_t b1 = pack_h2(U_f16[k0 + 8 + 2 * tig][col], U_f16[k0 + 9 + 2 * tig][col]);
                    l32_mma_f16(ds[j], a0, a1, a2, a3, b0, b1);
                }
            }
            const float ga = g_sh[ra], gb = g_sh[rb];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * tig;
                S_sh[ra][c0]     = fmaf(S_sh[ra][c0],     ga, ds[j][0]);
                S_sh[ra][c0 + 1] = fmaf(S_sh[ra][c0 + 1], ga, ds[j][1]);
                S_sh[rb][c0]     = fmaf(S_sh[rb][c0],     gb, ds[j][2]);
                S_sh[rb][c0 + 1] = fmaf(S_sh[rb][c0 + 1], gb, ds[j][3]);
            }
        }
        __syncthreads();

        if (ckpt_states) {
            float* cs = ckpt_states + ((size_t)c * H + h) * 128 * 128;
            #pragma unroll
            for (int col = 0; col < 32; ++col) {
                cs[(vc0 + col) * 128 + tid] = S_sh[tid][col];
            }
        }
    }

    #pragma unroll
    for (int col = 0; col < 32; ++col) {
        S_glob[(vc0 + col) * 128 + tid] = S_sh[tid][col];
    }
}

// =============================================================================
// 6. Phase 3 — Multi-Lane Batched KDA kernels (continuous batching across B active lanes!)
// =============================================================================

// Batched 3-stream ShortConvolution(k=4, silu) across B active lanes in ONE launch.
// grid: (ceil(C/256), 3, B), block: 256.
extern "C" __global__ void ling32_kda_conv1d_x3_batched(
        const __nv_bfloat16* __restrict__ x_q,
        const __nv_bfloat16* __restrict__ x_k,
        const __nv_bfloat16* __restrict__ x_v,
        const __nv_bfloat16* __restrict__ w_q,
        const __nv_bfloat16* __restrict__ w_k,
        const __nv_bfloat16* __restrict__ w_v,
        const uint64_t* __restrict__ conv_ptrs, // [B] device pointers to each lane's [3, C, 3] for this KDA slot
        const int* __restrict__ lane_r0,        // [B] starting row offset in x/y
        const int* __restrict__ lane_cnt,       // [B] number of rows for this lane
        __nv_bfloat16* __restrict__ y_q,
        __nv_bfloat16* __restrict__ y_k,
        __nv_bfloat16* __restrict__ y_v,
        int B, int C) {
    LING32_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    const int b = blockIdx.z;
    if (c >= C || s >= 3 || b >= B) return;
    const int r0 = lane_r0[b];
    const int m = lane_cnt[b];
    if (m <= 0) return;
    const __nv_bfloat16* x_in = (s == 0) ? x_q : (s == 1) ? x_k : x_v;
    const __nv_bfloat16* w    = (s == 0) ? w_q : (s == 1) ? w_k : w_v;
    __nv_bfloat16* y_out      = (s == 0) ? y_q : (s == 1) ? y_k : y_v;
    float* state = reinterpret_cast<float*>(conv_ptrs[b]) + (size_t)s * C * 3;
    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);
    float s0 = state[(size_t)c * 3 + 0];
    float s1 = state[(size_t)c * 3 + 1];
    float s2 = state[(size_t)c * 3 + 2];
    for (int t = 0; t < m; ++t) {
        const float xt = __bfloat162float(x_in[(size_t)(r0 + t) * C + c]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        const float y = acc / (1.0f + expf(-acc));
        y_out[(size_t)(r0 + t) * C + c] = __float2bfloat16_rn(y);
        s0 = s1; s1 = s2; s2 = xt;
    }
    state[(size_t)c * 3 + 0] = s0;
    state[(size_t)c * 3 + 1] = s1;
    state[(size_t)c * 3 + 2] = s2;
}

// Batched register-resident `float4` KDA recurrent step across B active lanes (bit-exact to ling32_kda_recurrent!).
// grid: (16, H_local, B), block: 256.
extern "C" __global__ __launch_bounds__(256) void ling32_kda_recurrent_batched(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g,
        const float* __restrict__ beta,
        const uint64_t* __restrict__ state_ptrs, // [B] device pointers to each lane's [H, V=128, K=128]
        const int* __restrict__ lane_r0,         // [B]
        const int* __restrict__ lane_cnt,        // [B]
        float* __restrict__ out,
        int B, int H) {
    LING32_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int v_row = blockIdx.x * L32_KDA_V_PER_CTA + warp;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (h >= H || b >= B || v_row >= L32_KDA_D) return;
    const int r0 = lane_r0[b];
    const int m = lane_cnt[b];
    if (m <= 0) return;

    __shared__ float q_sh[L32_KDA_D];
    __shared__ float k_sh[L32_KDA_D];
    __shared__ float d_sh[L32_KDA_D];
    __shared__ float sq_w[4], sk_w[4];

    float* S_row = reinterpret_cast<float*>(state_ptrs[b]) + ((size_t)h * L32_KDA_D + v_row) * L32_KDA_D;
    float4 s = *reinterpret_cast<const float4*>(S_row + lane * 4);

    const int C = H * L32_KDA_D;
    for (int t = 0; t < m; ++t) {
        const int row = r0 + t;
        const size_t h_base = (size_t)row * C + h * L32_KDA_D;
        l32_kda_load_qk_norm(q + h_base, k + h_base, g + h_base, q_sh, k_sh, d_sh, sq_w, sk_w, tid);
        const float4 d4 = *reinterpret_cast<const float4*>(d_sh + lane * 4);
        const float4 k4 = *reinterpret_cast<const float4*>(k_sh + lane * 4);
        const float4 q4 = *reinterpret_cast<const float4*>(q_sh + lane * 4);

        s.x *= d4.x; s.y *= d4.y; s.z *= d4.z; s.w *= d4.w;
        const float kv = l32_warp_sum(fmaf(s.x, k4.x, fmaf(s.y, k4.y, fmaf(s.z, k4.z, s.w * k4.w))));
        const float vt = __bfloat162float(v[h_base + v_row]);
        const float delta = (vt - kv) * beta[(size_t)row * H + h];
        s.x = fmaf(k4.x, delta, s.x);
        s.y = fmaf(k4.y, delta, s.y);
        s.z = fmaf(k4.z, delta, s.z);
        s.w = fmaf(k4.w, delta, s.w);
        const float o = l32_warp_sum(fmaf(s.x, q4.x, fmaf(s.y, q4.y, fmaf(s.z, q4.z, s.w * q4.w))));
        if (lane == 0) out[h_base + v_row] = o;
        __syncthreads();
    }
    *reinterpret_cast<float4*>(S_row + lane * 4) = s;
}
