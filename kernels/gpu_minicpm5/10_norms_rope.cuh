// =============================================================================
// kernels/gpu_minicpm5/10_norms_rope.cuh — Exact MiniCPM5 RMSNorm, residual add,
// embedding lookup, SwiGLU activation, and BF16/F16/F32 conversions (0 spills, PDL).
// =============================================================================
#pragma once

// Exact MiniCPM5MoeRMSNorm: `weight * (fp32(x) * rsqrt(mean(x^2) + eps)).to(bf16)`
// Grid: (rows, 1, 1), Block: 256 (H = 2048 -> 8 floats/thread).
extern "C" __global__ void __launch_bounds__(256) mc5_rmsnorm_f32_to_bf16(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,          // optional (nullptr to skip)
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    __half* oh = (out_f16 != nullptr) ? (out_f16 + (size_t)row * H) : nullptr;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(xr[i], inv));
        const float y = __fmul_rn(n_bf16, __bfloat162float(w[i]));
        ob[i] = __float2bfloat16_rn(y);
        if (oh != nullptr) oh[i] = __float2half_rn(y);
    }
}

// Fused residual add (`res_f32 += delta_f32`) + RMSNorm -> `out_bf16` (and optional `out_f16`)
// + optional BF16 tap capture (`tap_bf16` if non-null).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_res_add_rmsnorm(
    float* __restrict__ res_f32,
    const float* __restrict__ delta_f32,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,
    __nv_bfloat16* __restrict__ tap_bf16,  // optional: capture updated residual (post-layer tap!)
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float* rr = res_f32 + (size_t)row * H;
    const float* dr = delta_f32 + (size_t)row * H;
    __nv_bfloat16* tr = (tap_bf16 != nullptr) ? (tap_bf16 + (size_t)row * H) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = mc5_bf16_round(__fadd_rn(rr[i], dr[i]));
        rr[i] = v;
        if (tr != nullptr) tr[i] = __float2bfloat16_rn(v);
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    __half* oh = (out_f16 != nullptr) ? (out_f16 + (size_t)row * H) : nullptr;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(rr[i], inv));
        const float y = __fmul_rn(n_bf16, __bfloat162float(w[i]));
        ob[i] = __float2bfloat16_rn(y);
        if (oh != nullptr) oh[i] = __float2half_rn(y);
    }
}

// BF16-wire residual add (`res_f32 += bf16(delta_bf16)`) + RMSNorm + optional tap capture.
// Used directly after 1-RTT dual-rail BF16 AllReduce (`all_reduce_bf16_io_raw`)!
extern "C" __global__ void __launch_bounds__(256) mc5_res_add_bf16_rmsnorm(
    float* __restrict__ res_f32,
    const __nv_bfloat16* __restrict__ delta_bf16,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,
    __nv_bfloat16* __restrict__ tap_bf16,
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float* rr = res_f32 + (size_t)row * H;
    const __nv_bfloat16* dr = delta_bf16 + (size_t)row * H;
    __nv_bfloat16* tr = (tap_bf16 != nullptr) ? (tap_bf16 + (size_t)row * H) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = mc5_bf16_round(__fadd_rn(rr[i], __bfloat162float(dr[i])));
        rr[i] = v;
        if (tr != nullptr) tr[i] = __float2bfloat16_rn(v);
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    __half* oh = (out_f16 != nullptr) ? (out_f16 + (size_t)row * H) : nullptr;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(rr[i], inv));
        const float y = __fmul_rn(n_bf16, __bfloat162float(w[i]));
        ob[i] = __float2bfloat16_rn(y);
        if (oh != nullptr) oh[i] = __float2half_rn(y);
    }
}

// Token embedding lookup: `embed_table[tok_ids[row]]` -> `out_f32` (and optional `out_bf16`).
// Supports vocab-sharded `embed_table` (`v_off, v_local`): writes 0 outside local range for AllReduce,
// or full table when `v_off == 0 && v_local >= vocab`.
extern "C" __global__ void __launch_bounds__(256) mc5_embed_lookup(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int H, int v_off, int v_local
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int id = tok_ids[row];
    const int rel = id - v_off;
    const bool hit = (rel >= 0 && rel < v_local);
    const __nv_bfloat16* src = hit ? (embed_table + (size_t)rel * H) : nullptr;
    float* of = (out_f32 != nullptr) ? (out_f32 + (size_t)row * H) : nullptr;
    __nv_bfloat16* ob = (out_bf16 != nullptr) ? (out_bf16 + (size_t)row * H) : nullptr;
    for (int i = tid; i < H; i += 256) {
        const __nv_bfloat16 bv = hit ? src[i] : __float2bfloat16_rn(0.0f);
        if (of != nullptr) of[i] = __bfloat162float(bv);
        if (ob != nullptr) ob[i] = bv;
    }
}

// Fused SwiGLU (`silu(gate) * up`) from stacked `[rows, 2 * inter]` F32 -> `[rows, inter]` BF16 + optional F16.
extern "C" __global__ void __launch_bounds__(256) mc5_swiglu_packed_f32_to_bf16(
    const float* __restrict__ gu_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,
    int rows, int inter
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* g = gu_f32 + (size_t)row * (2 * inter);
    const float* u = g + inter;
    __nv_bfloat16* ob = out_bf16 + (size_t)row * inter;
    __half* oh = (out_f16 != nullptr) ? (out_f16 + (size_t)row * inter) : nullptr;
    for (int i = tid; i < inter; i += 256) {
        const float y = mc5_silu_mul(g[i], u[i]);
        ob[i] = __float2bfloat16_rn(y);
        if (oh != nullptr) oh[i] = __float2half_rn(y);
    }
}

// F32 -> BF16 conversion (and optional F16) for BF16-wire AllReduce staging.
extern "C" __global__ void __launch_bounds__(256) mc5_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_bf16,
    __half* __restrict__ dst_f16,
    int n
) {
    MC5_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n) {
        const float v = src[idx];
        dst_bf16[idx] = __float2bfloat16_rn(v);
        if (dst_f16 != nullptr) dst_f16[idx] = __float2half_rn(v);
    }
}

// BF16 -> F32 conversion.
extern "C" __global__ void __launch_bounds__(256) mc5_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    MC5_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

// In-place F32 accumulate (`dst[i] += src[i]`).
extern "C" __global__ void __launch_bounds__(256) mc5_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    MC5_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n) dst[idx] = __fadd_rn(dst[idx], src[idx]);
}

// Capture 1 tap layer (`tap_idx in 0..5`) from `res_f32[rows, H]` into interleaved `taps_bf16[rows, 5, H]`.
extern "C" __global__ void __launch_bounds__(256) mc5_capture_tap_bf16(
    const float* __restrict__ res_f32,
    __nv_bfloat16* __restrict__ taps_bf16,
    int rows, int H, int tap_idx
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* src = res_f32 + (size_t)row * H;
    __nv_bfloat16* dst = taps_bf16 + ((size_t)row * 5 + tap_idx) * H;
    for (int i = tid; i < H; i += 256) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// =============================================================================
// BF16-Residual Stream Kernels (2x less residual DRAM BW on TP=1 & unlocks
// 1-RTT consumer-fused `d41x_xc_collect_k31_resnorm` on TP=2..8 — ST-TP-004!)
// Exact MiniCPM5 semantics: residual is already BF16-rounded at every layer!
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) mc5_rmsnorm_bf16_to_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(xr[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(__bfloat162float(xr[i]), inv));
        ob[i] = __float2bfloat16_rn(__fmul_rn(n_bf16, __bfloat162float(w[i])));
    }
}

extern "C" __global__ void __launch_bounds__(256) mc5_res_add_f32_to_bf16_rmsnorm(
    __nv_bfloat16* __restrict__ res_bf16,
    const float* __restrict__ delta_f32,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* rr = res_bf16 + (size_t)row * H;
    const float* dr = delta_f32 + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = mc5_bf16_round(__fadd_rn(__bfloat162float(rr[i]), dr[i]));
        rr[i] = __float2bfloat16_rn(v);
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(__bfloat162float(rr[i]), inv));
        ob[i] = __float2bfloat16_rn(__fmul_rn(n_bf16, __bfloat162float(w[i])));
    }
}

extern "C" __global__ void __launch_bounds__(256) mc5_res_add_bf16_to_bf16_rmsnorm(
    __nv_bfloat16* __restrict__ res_bf16,
    const __nv_bfloat16* __restrict__ delta_bf16,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int H, float eps
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* rr = res_bf16 + (size_t)row * H;
    const __nv_bfloat16* dr = delta_bf16 + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = mc5_bf16_round(__fadd_rn(__bfloat162float(rr[i]), __bfloat162float(dr[i])));
        rr[i] = __float2bfloat16_rn(v);
        ss = __fmaf_rn(v, v, ss);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    ss = mc5_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = sm[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFu, t, off));
        if (tid == 0) sm[0] = rsqrtf(__fmaf_rn(t, 1.0f / (float)H, eps));
    }
    __syncthreads();
    const float inv = sm[0];

    __nv_bfloat16* ob = out_bf16 + (size_t)row * H;
    for (int i = tid; i < H; i += 256) {
        const float n_bf16 = mc5_bf16_round(__fmul_rn(__bfloat162float(rr[i]), inv));
        ob[i] = __float2bfloat16_rn(__fmul_rn(n_bf16, __bfloat162float(w[i])));
    }
}

extern "C" __global__ void __launch_bounds__(256) mc5_capture_tap_bf16_direct(
    const __nv_bfloat16* __restrict__ res_bf16,
    __nv_bfloat16* __restrict__ taps_bf16,
    int rows, int H, int tap_idx
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(res_bf16 + (size_t)row * H);
    uint32_t* dst = reinterpret_cast<uint32_t*>(taps_bf16 + ((size_t)row * 5 + tap_idx) * H);
    const int h2 = H >> 1;
    for (int i = tid; i < h2; i += 256) {
        dst[i] = src[i];
    }
}
