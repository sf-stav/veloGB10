// gpu_ling32/10_weights_mx8_nv4.cuh: ModelOpt MIXED_PRECISION weight kernels (timbuksu/Ling-3.2-Air-NVFP4):
//   - MXFP8 "F64" dense GEMM/GEMV (K % 64 == 0, N % 16 == 0, batch-invariant for M <= 16 and tiled for wide M)
//   - MXFP8 "F64" fused SwiGLU gate|up GEMM (for dense MLPs L0-1 and shared experts L2-42 with swiglu_limit)
//   - BF16 "B32" dense GEMM/GEMV (for kv_b_proj, g_proj, b_proj, eh_proj, lm_head)
//   - NVFP4 "F128" (with optional 64-k half-block) stacked 3D MoE routed experts (decode/verify M<=16 & prefill)
//     supporting per-expert `weight_scale_2` (and fused `swiglu_limit` clamp in the GU epilogue).

// ---- 64-k MXFP8 F64 MMA step ----
__device__ __forceinline__ void l32_mx8_block(
        float acc[2][4], const uint4 w0, const uint4 w1, const uint2 sc,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    #pragma unroll
    for (int gs = 0; gs < 2; ++gs) {
        const uint4 ax = gs ? xa1 : xa0, bx = gs ? xb1 : xb0;
        const uint32_t c0lo = gs ? w0.z : w0.x, c0hi = gs ? w0.w : w0.y;
        const uint32_t c1lo = gs ? w1.z : w1.x, c1hi = gs ? w1.w : w1.y;
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
        l32_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(c0lo), l32_e4m3x2(c0lo >> 16));
        l32_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(c0hi), l32_e4m3x2(c0hi >> 16));
        l32_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(c1lo), l32_e4m3x2(c1lo >> 16));
        l32_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(c1hi), l32_e4m3x2(c1hi >> 16));
        const float f00 = l32_ue8m0((sc.x >> (8 * gs)) & 0xFFu);
        const float f01 = l32_ue8m0((sc.x >> (8 * (2 + gs))) & 0xFFu);
        const float f10 = l32_ue8m0((sc.y >> (8 * gs)) & 0xFFu);
        const float f11 = l32_ue8m0((sc.y >> (8 * (2 + gs))) & 0xFFu);
        acc[0][0] = fmaf(p0[0], f00, acc[0][0]); acc[0][1] = fmaf(p0[1], f01, acc[0][1]);
        acc[0][2] = fmaf(p0[2], f00, acc[0][2]); acc[0][3] = fmaf(p0[3], f01, acc[0][3]);
        acc[1][0] = fmaf(p1[0], f10, acc[1][0]); acc[1][1] = fmaf(p1[1], f11, acc[1][1]);
        acc[1][2] = fmaf(p1[2], f10, acc[1][2]); acc[1][3] = fmaf(p1[3], f11, acc[1][3]);
    }
}

// ---- 64-k NVFP4 F128 MMA step ----
__device__ __forceinline__ void l32_nv4_step(
        float acc[2][4], const uint32_t n0x, const uint32_t n0y, const uint32_t n1x, const uint32_t n1y,
        const uint32_t sb0, const uint32_t sb1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[8], b1[8];
    l32_e2m1x8(n0x, &b0[0]); l32_e2m1x8(n0y, &b0[4]);
    l32_e2m1x8(n1x, &b1[0]); l32_e2m1x8(n1y, &b1[4]);
    const uint32_t f0 = l32_e4m3_bcast(sb0), f1 = l32_e4m3_bcast(sb1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        b0[j] = l32_hmul2(b0[j], f0);
        b1[j] = l32_hmul2(b1[j], f1);
    }
    l32_mma_f16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    l32_mma_f16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    l32_mma_f16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[4], b0[5]);
    l32_mma_f16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[6], b0[7]);
    l32_mma_f16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    l32_mma_f16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    l32_mma_f16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[4], b1[5]);
    l32_mma_f16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[6], b1[7]);
}

// =============================================================================
// 1. MXFP8 F64 dense GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
//    WARPS=4 (block 128, 64 rows/CTA) for wide M/N; WARPS=1 (block 32, 16 rows/CTA) for small-N decode occupancy.
//    Batch-invariant: every 16-row M-tile computes the exact same k-loop order.
//    `out_mode`: 0 = BF16 (out_bf16), 1 = FP32 (out_f32), 2 = F16 (out_f16), 3 = add to FP32 (out_f32).
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void l32_mx8_gemm_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    const int KB = K >> 6;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_32 * 512;
    const size_t ts_stride = (size_t)KB * 32 + (size_t)has_32 * 16;
    const int nt_live = max(0, min(WARPS, (N + 15) / 16 - (int)blockIdx.x * WARPS));
    LING32_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));
    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const uint8_t* wbase = W + (size_t)tile * tw_stride;
    const uint8_t* sbase = S + (size_t)tile * ts_stride;
    const uint8_t* wt = wbase + lane * 16;
    const uint8_t* st = sbase + tig * 8;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint2 sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint2*>(st + (size_t)(b + u) * 32));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 64;
                const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 32);
                const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 32);
                l32_mx8_block(acc, w0[u], w1[u], sc[u], xa0, xa1, xb0, xb1);
            }
        }
    }
    if (has_32) {
        const int k = KB * 64;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + 256 + lane * 8));
        const uint32_t sch = __ldg(reinterpret_cast<const uint32_t*>(sbase + (size_t)KB * 32 + tig * 4));
        const uint4 ax = l32_lda4(xa + k), bx = m_le8 ? ax : l32_lda4(xb + k);
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
        l32_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(w0h.x), l32_e4m3x2(w0h.x >> 16));
        l32_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(w0h.y), l32_e4m3x2(w0h.y >> 16));
        l32_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(w1h.x), l32_e4m3x2(w1h.x >> 16));
        l32_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(w1h.y), l32_e4m3x2(w1h.y >> 16));
        const float f00 = l32_ue8m0(sch & 0xFFu);
        const float f01 = l32_ue8m0((sch >> 8) & 0xFFu);
        const float f10 = l32_ue8m0((sch >> 16) & 0xFFu);
        const float f11 = l32_ue8m0(sch >> 24);
        acc[0][0] = fmaf(p0[0], f00, acc[0][0]); acc[0][1] = fmaf(p0[1], f01, acc[0][1]);
        acc[0][2] = fmaf(p0[2], f00, acc[0][2]); acc[0][3] = fmaf(p0[3], f01, acc[0][3]);
        acc[1][0] = fmaf(p1[0], f10, acc[1][0]); acc[1][1] = fmaf(p1[1], f11, acc[1][1]);
        acc[1][2] = fmaf(p1[2], f10, acc[1][2]); acc[1][3] = fmaf(p1[3], f11, acc[1][3]);
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (out_mode == 0) {
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(acc[h][2], acc[h][3]);
        } else if (out_mode == 1) {
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(acc[h][2], acc[h][3]);
        } else if (out_mode == 2) {
            if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid) * N + n]) = __floats2half2_rn(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid + 8) * N + n]) = __floats2half2_rn(acc[h][2], acc[h][3]);
        } else {
            if (va) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(p.x + acc[h][0], p.y + acc[h][1]);
            }
            if (vb) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(p.x + acc[h][2], p.y + acc[h][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_mx8_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    l32_mx8_gemm_body<4>(W, S, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(32) void ling32_mx8_gemm_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    l32_mx8_gemm_body<1>(W, S, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

// =============================================================================
// 1b. Fused 5-projection KDA input MXFP8 GEMM: (q, k, v, f, g) in ONE launch!
//     W holds [5 * kda_c, K] concatenated (kda_c % 128 == 0, so each 16-row warp tile stays strictly inside 1 seg).
//     Writes directly to out_q, out_k, out_v, out_f, out_g [M, kda_c] BF16 (bit-identical to 5 separate GEMMs).
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void l32_mx8_kda5_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k,
        __nv_bfloat16* __restrict__ out_v, __nv_bfloat16* __restrict__ out_f,
        __nv_bfloat16* __restrict__ out_g,
        int M, int K, int kda_c) {
    const int N = 5 * kda_c;
    const int KB = K >> 6;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_32 * 512;
    const size_t ts_stride = (size_t)KB * 32 + (size_t)has_32 * 16;
    const int nt_live = max(0, min(WARPS, (N + 15) / 16 - (int)blockIdx.x * WARPS));
    LING32_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));
    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const uint8_t* wbase = W + (size_t)tile * tw_stride;
    const uint8_t* sbase = S + (size_t)tile * ts_stride;
    const uint8_t* wt = wbase + lane * 16;
    const uint8_t* st = sbase + tig * 8;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint2 sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint2*>(st + (size_t)(b + u) * 32));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 64;
                const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 32);
                const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 32);
                l32_mx8_block(acc, w0[u], w1[u], sc[u], xa0, xa1, xb0, xb1);
            }
        }
    }
    if (has_32) {
        const int k = KB * 64;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + 256 + lane * 8));
        const uint32_t sch = __ldg(reinterpret_cast<const uint32_t*>(sbase + (size_t)KB * 32 + tig * 4));
        const uint4 ax = l32_lda4(xa + k), bx = m_le8 ? ax : l32_lda4(xb + k);
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
        l32_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(w0h.x), l32_e4m3x2(w0h.x >> 16));
        l32_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(w0h.y), l32_e4m3x2(w0h.y >> 16));
        l32_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, l32_e4m3x2(w1h.x), l32_e4m3x2(w1h.x >> 16));
        l32_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, l32_e4m3x2(w1h.y), l32_e4m3x2(w1h.y >> 16));
        const float f00 = l32_ue8m0(sch & 0xFFu);
        const float f01 = l32_ue8m0((sch >> 8) & 0xFFu);
        const float f10 = l32_ue8m0((sch >> 16) & 0xFFu);
        const float f11 = l32_ue8m0(sch >> 24);
        acc[0][0] = fmaf(p0[0], f00, acc[0][0]); acc[0][1] = fmaf(p0[1], f01, acc[0][1]);
        acc[0][2] = fmaf(p0[2], f00, acc[0][2]); acc[0][3] = fmaf(p0[3], f01, acc[0][3]);
        acc[1][0] = fmaf(p1[0], f10, acc[1][0]); acc[1][1] = fmaf(p1[1], f11, acc[1][1]);
        acc[1][2] = fmaf(p1[2], f10, acc[1][2]); acc[1][3] = fmaf(p1[3], f11, acc[1][3]);
    }

    const int n0 = tile * 16;
    const int seg = n0 / kda_c;
    const int col0 = n0 - seg * kda_c;
    __nv_bfloat16* dst = (seg == 0) ? out_q : (seg == 1) ? out_k : (seg == 2) ? out_v : (seg == 3) ? out_f : out_g;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = col0 + h * 8 + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&dst[(size_t)(m0 + gid) * kda_c + col]) = __floats2bfloat162_rn(acc[h][0], acc[h][1]);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&dst[(size_t)(m0 + gid + 8) * kda_c + col]) = __floats2bfloat162_rn(acc[h][2], acc[h][3]);
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_mx8_kda5_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k,
        __nv_bfloat16* __restrict__ out_v, __nv_bfloat16* __restrict__ out_f,
        __nv_bfloat16* __restrict__ out_g,
        int M, int K, int kda_c) {
    l32_mx8_kda5_body<4>(W, S, X, out_q, out_k, out_v, out_f, out_g, M, K, kda_c);
}

extern "C" __global__ __launch_bounds__(32) void ling32_mx8_kda5_gemm_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k,
        __nv_bfloat16* __restrict__ out_v, __nv_bfloat16* __restrict__ out_f,
        __nv_bfloat16* __restrict__ out_g,
        int M, int K, int kda_c) {
    l32_mx8_kda5_body<1>(W, S, X, out_q, out_k, out_v, out_f, out_g, M, K, kda_c);
}

// =============================================================================
// 2. MXFP8 F64 fused gate|up SwiGLU GEMM (for dense MLPs L0-1 & shared experts L2-42)
//    W13 is tile-interleaved: in 16-row tile t, rows 0..7 = gate[8t..8t+7], rows 8..15 = up[8t..8t+7].
//    Writes F16 Din[M, NI] (NI = N/2) directly for down_proj.
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void l32_mx8_gu_swiglu_body(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        const __half* __restrict__ X, __half* __restrict__ Din,
        int M, int K, int NI, float swiglu_limit) {
    const int KB = K >> 6;
    const int nt_live = max(0, min(WARPS, (NI + 7) / 8 - (int)blockIdx.x * WARPS));
    LING32_PDL_ENTRY_PREFETCH(
        W13 + (size_t)blockIdx.x * WARPS * KB * 1024,
        min(32768u, (unsigned)nt_live * (unsigned)KB * 1024u));
    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st = S13 + (size_t)tile * KB * 32 + tig * 8;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint2 sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint2*>(st + (size_t)(b + u) * 32));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 64;
                const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 32);
                const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 32);
                l32_mx8_block(acc, w0[u], w1[u], sc[u], xa0, xa1, xb0, xb1);
            }
        }
    }
    const int i = tile * 8 + 2 * tig;
    if (va) {
        *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][0], acc[1][0], swiglu_limit),
            l32_swiglu_clamp(acc[0][1], acc[1][1], swiglu_limit));
    }
    if (vb) {
        *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][2], acc[1][2], swiglu_limit),
            l32_swiglu_clamp(acc[0][3], acc[1][3], swiglu_limit));
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_mx8_gu_swiglu(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        const __half* __restrict__ X, __half* __restrict__ Din,
        int M, int K, int NI, float swiglu_limit) {
    l32_mx8_gu_swiglu_body<4>(W13, S13, X, Din, M, K, NI, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(32) void ling32_mx8_gu_swiglu_w1(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        const __half* __restrict__ X, __half* __restrict__ Din,
        int M, int K, int NI, float swiglu_limit) {
    l32_mx8_gu_swiglu_body<1>(W13, S13, X, Din, M, K, NI, swiglu_limit);
}

// 8-warp in-CTA split-K MXFP8 fused gate|up SwiGLU for small-NI shared experts (saturates Little's Law on TP2..8!).
// grid: (ceil(NI/8), ceil(M/16), 1), block: 256 (8 warps splitting K, deterministic warp 0..7 reduce).
extern "C" __global__ __launch_bounds__(256) void ling32_mx8_gu_swiglu_sk(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        const __half* __restrict__ X, __half* __restrict__ Din,
        int M, int K, int NI, float swiglu_limit) {
    const int KB = K >> 6;
    const int tile = blockIdx.x;
    LING32_PDL_ENTRY_PREFETCH(
        W13 + (size_t)tile * KB * 1024,
        min(32768u, (unsigned)KB * 1024u));
    if (tile * 8 >= NI) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st = S13 + (size_t)tile * KB * 32 + tig * 8;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = warp; b < KB; b += 16) {
        const int b1 = b + 8;
        const uint4 w0a = l32_ldw4(wt + (size_t)b * 1024);
        const uint4 w1a = l32_ldw4(wt + (size_t)b * 1024 + 512);
        const uint2 sca = __ldg(reinterpret_cast<const uint2*>(st + (size_t)b * 32));
        uint4 w0b, w1b; uint2 scb;
        if (b1 < KB) {
            w0b = l32_ldw4(wt + (size_t)b1 * 1024);
            w1b = l32_ldw4(wt + (size_t)b1 * 1024 + 512);
            scb = __ldg(reinterpret_cast<const uint2*>(st + (size_t)b1 * 32));
        }
        {
            const int k = b * 64;
            const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 32);
            const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 32);
            l32_mx8_block(acc, w0a, w1a, sca, xa0, xa1, xb0, xb1);
        }
        if (b1 < KB) {
            const int k = b1 * 64;
            const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 32);
            const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 32);
            l32_mx8_block(acc, w0b, w1b, scb, xa0, xa1, xb0, xb1);
        }
    }
    __shared__ float sm[8][32][8];
    sm[warp][lane][0] = acc[0][0]; sm[warp][lane][1] = acc[0][1];
    sm[warp][lane][2] = acc[0][2]; sm[warp][lane][3] = acc[0][3];
    sm[warp][lane][4] = acc[1][0]; sm[warp][lane][5] = acc[1][1];
    sm[warp][lane][6] = acc[1][2]; sm[warp][lane][7] = acc[1][3];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            acc[0][0] += sm[w][lane][0]; acc[0][1] += sm[w][lane][1];
            acc[0][2] += sm[w][lane][2]; acc[0][3] += sm[w][lane][3];
            acc[1][0] += sm[w][lane][4]; acc[1][1] += sm[w][lane][5];
            acc[1][2] += sm[w][lane][6]; acc[1][3] += sm[w][lane][7];
        }
        const int i = tile * 8 + 2 * tig;
        if (va) {
            *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2half2_rn(
                l32_swiglu_clamp(acc[0][0], acc[1][0], swiglu_limit),
                l32_swiglu_clamp(acc[0][1], acc[1][1], swiglu_limit));
        }
        if (vb) {
            *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2half2_rn(
                l32_swiglu_clamp(acc[0][2], acc[1][2], swiglu_limit),
                l32_swiglu_clamp(acc[0][3], acc[1][3], swiglu_limit));
        }
    }
}

// =============================================================================
// 3. BF16 B32 dense GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (K % 32 == 0)
//    Used for BF16 projections (kv_b_proj, g_proj, b_proj, eh_proj, lm_head).
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void l32_bf16_gemm_body(
        const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_f32_flag) {
    const int KG = K >> 5;
    const int nt_live = max(0, min(WARPS, (N + 15) / 16 - (int)blockIdx.x * WARPS));
    LING32_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * WARPS * KG * 512,
        min(32768u, (unsigned)nt_live * (unsigned)KG * 1024u));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const __nv_bfloat16* wt = W + (size_t)tile * KG * 512 + lane * 8;
    const __nv_bfloat16* xa = X + (size_t)ta * K + 8 * tig;
    const __nv_bfloat16* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int g = 0; g < KG; ++g) {
        const uint4 w0 = l32_ldw4(wt + (size_t)g * 512);
        const uint4 w1 = l32_ldw4(wt + (size_t)g * 512 + 256);
        const uint4 ax = l32_ldbf4(xa + g * 32);
        const uint4 bx = m_le8 ? ax : l32_ldbf4(xb + g * 32);
        l32_mma_bf16(acc[0], ax.x, bx.x, ax.y, bx.y, w0.x, w0.y);
        l32_mma_bf16(acc[0], ax.z, bx.z, ax.w, bx.w, w0.z, w0.w);
        l32_mma_bf16(acc[1], ax.x, bx.x, ax.y, bx.y, w1.x, w1.y);
        l32_mma_bf16(acc[1], ax.z, bx.z, ax.w, bx.w, w1.z, w1.w);
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n >= N) continue;
        if (out_f32_flag) {
            if (va) {
                out_f32[(size_t)(m0 + gid) * N + n] = acc[h][0];
                if (n + 1 < N) out_f32[(size_t)(m0 + gid) * N + n + 1] = acc[h][1];
            }
            if (vb) {
                out_f32[(size_t)(m0 + gid + 8) * N + n] = acc[h][2];
                if (n + 1 < N) out_f32[(size_t)(m0 + gid + 8) * N + n + 1] = acc[h][3];
            }
        } else {
            if (va) {
                out_bf16[(size_t)(m0 + gid) * N + n] = __float2bfloat16_rn(acc[h][0]);
                if (n + 1 < N) out_bf16[(size_t)(m0 + gid) * N + n + 1] = __float2bfloat16_rn(acc[h][1]);
            }
            if (vb) {
                out_bf16[(size_t)(m0 + gid + 8) * N + n] = __float2bfloat16_rn(acc[h][2]);
                if (n + 1 < N) out_bf16[(size_t)(m0 + gid + 8) * N + n + 1] = __float2bfloat16_rn(acc[h][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_bf16_gemm(
        const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_f32_flag) {
    l32_bf16_gemm_body<4>(W, X, out_bf16, out_f32, M, K, N, out_f32_flag);
}

extern "C" __global__ __launch_bounds__(32) void ling32_bf16_gemm_w1(
        const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_f32_flag) {
    l32_bf16_gemm_body<1>(W, X, out_bf16, out_f32, M, K, N, out_f32_flag);
}

// 16-warp in-CTA split-K BF16 B32 GEMV for tiny-N projections (e.g. KDA b_proj N=4..32, K=2560).
// Eliminates single-warp latency stall (grid=(1,1) blk=32 -> 16 concurrent warps, deterministic 0..15 reduce).
// grid: (ceil(N/16), ceil(M/16), 1), block: 512.
extern "C" __global__ __launch_bounds__(512) void ling32_bf16_gemm_sk(
        const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_f32_flag) {
    const int KG = K >> 5;
    const int tile = blockIdx.x;
    LING32_PDL_ENTRY_PREFETCH(
        W + (size_t)tile * KG * 512,
        min(32768u, (unsigned)KG * 1024u));
    if (tile * 16 >= N) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int m0 = blockIdx.y * 16;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const __nv_bfloat16* wt = W + (size_t)tile * KG * 512 + lane * 8;
    const __nv_bfloat16* xa = X + (size_t)ta * K + 8 * tig;
    const __nv_bfloat16* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int g = warp; g < KG; g += 16) {
        const uint4 w0 = l32_ldw4(wt + (size_t)g * 512);
        const uint4 w1 = l32_ldw4(wt + (size_t)g * 512 + 256);
        const uint4 ax = l32_ldbf4(xa + g * 32);
        const uint4 bx = m_le8 ? ax : l32_ldbf4(xb + g * 32);
        l32_mma_bf16(acc[0], ax.x, bx.x, ax.y, bx.y, w0.x, w0.y);
        l32_mma_bf16(acc[0], ax.z, bx.z, ax.w, bx.w, w0.z, w0.w);
        l32_mma_bf16(acc[1], ax.x, bx.x, ax.y, bx.y, w1.x, w1.y);
        l32_mma_bf16(acc[1], ax.z, bx.z, ax.w, bx.w, w1.z, w1.w);
    }
    __shared__ float sm[16][32][8];
    sm[warp][lane][0] = acc[0][0]; sm[warp][lane][1] = acc[0][1];
    sm[warp][lane][2] = acc[0][2]; sm[warp][lane][3] = acc[0][3];
    sm[warp][lane][4] = acc[1][0]; sm[warp][lane][5] = acc[1][1];
    sm[warp][lane][6] = acc[1][2]; sm[warp][lane][7] = acc[1][3];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 16; ++w) {
            acc[0][0] += sm[w][lane][0]; acc[0][1] += sm[w][lane][1];
            acc[0][2] += sm[w][lane][2]; acc[0][3] += sm[w][lane][3];
            acc[1][0] += sm[w][lane][4]; acc[1][1] += sm[w][lane][5];
            acc[1][2] += sm[w][lane][6]; acc[1][3] += sm[w][lane][7];
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n >= N) continue;
            if (out_f32_flag) {
                if (va) {
                    out_f32[(size_t)(m0 + gid) * N + n] = acc[h][0];
                    if (n + 1 < N) out_f32[(size_t)(m0 + gid) * N + n + 1] = acc[h][1];
                }
                if (vb) {
                    out_f32[(size_t)(m0 + gid + 8) * N + n] = acc[h][2];
                    if (n + 1 < N) out_f32[(size_t)(m0 + gid + 8) * N + n + 1] = acc[h][3];
                }
            } else {
                if (va) {
                    out_bf16[(size_t)(m0 + gid) * N + n] = __float2bfloat16_rn(acc[h][0]);
                    if (n + 1 < N) out_bf16[(size_t)(m0 + gid) * N + n + 1] = __float2bfloat16_rn(acc[h][1]);
                }
                if (vb) {
                    out_bf16[(size_t)(m0 + gid + 8) * N + n] = __float2bfloat16_rn(acc[h][2]);
                    if (n + 1 < N) out_bf16[(size_t)(m0 + gid + 8) * N + n + 1] = __float2bfloat16_rn(acc[h][3]);
                }
            }
        }
    }
}

// =============================================================================
// 4. NVFP4 F128 MoE routed experts — decode/verify (M <= 32 via grid.z = ceil(M/16), union-of-experts)
//    GS[e]: FP32 `weight_scale_2` (per-expert global scale).
//    GU: W13 tile-interleaved [E, 2*NI, K/2], S13 [E, 2*NI, K/16] -> Din[slot, M, NI] f16 w/ swiglu_limit.
//    DN: W2 [E, D, NI/2], S2 [E, D, NI/16] (supports K % 128 == 64 half-block for TP8!) -> Yf[slot, M, D] fp32.
// =============================================================================
template <bool GU, int WARPS>
__device__ __forceinline__ void l32_nv4_moe_dec_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, long long x_slot_stride,
        __half* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int M, int K, int N, float swiglu_limit) {
    constexpr int U = 4;
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.z * 16;
    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512 + (size_t)has_32 * 256;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64 + (size_t)has_32 * 32;
    const uint8_t* we = W + (size_t)e * N * (K >> 1) + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)e * N * (K >> 4) + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const __half* Xs = X + (size_t)slot * x_slot_stride;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
    const __half* xa = Xs + (size_t)ta * K + 16 * tig;
    const __half* xb = Xs + (size_t)tb * K + 16 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 8);
                l32_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y, sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu,
                             xa0, xa1, xb0, xb1);
                const uint4 xa2 = l32_lda4(xa + k + 64), xa3 = l32_lda4(xa + k + 72);
                const uint4 xb2 = m_le8 ? xa2 : l32_lda4(xb + k + 64);
                const uint4 xb3 = m_le8 ? xa3 : l32_lda4(xb + k + 72);
                l32_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w, (sc[u] >> 8) & 0xFFu, sc[u] >> 24,
                             xa2, xa3, xb2, xb3);
            }
        }
    }
    if constexpr (!GU) {
        size_t woff = (size_t)KB * 1024;
        size_t soff = (size_t)KB * 128;
        int k = KB * 128;
        if (has_64) {
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
            const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
            const uint4 xa0 = l32_lda4(xa + k), xa1 = l32_lda4(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : l32_lda4(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : l32_lda4(xb + k + 8);
            l32_nv4_step(acc, w0h.x, w0h.y, w1h.x, w1h.y, sch & 0xFFu, sch >> 8,
                         xa0, xa1, xb0, xb1);
            woff += 512; soff += 64; k += 64;
        }
        if (has_32) {
            const uint32_t w0q = __ldg(reinterpret_cast<const uint32_t*>(we + woff + lane * 4));
            const uint32_t w1q = __ldg(reinterpret_cast<const uint32_t*>(we + woff + 128 + lane * 4));
            const uint16_t scq = __ldg(reinterpret_cast<const uint16_t*>(se + soff + gid * 4 + 0));
            const uint16_t scq1 = __ldg(reinterpret_cast<const uint16_t*>(se + soff + gid * 4 + 2));
            uint32_t b0[4], b1[4];
            l32_e2m1x8(w0q, b0);
            l32_e2m1x8(w1q, b1);
            const uint32_t f00 = l32_e4m3_bcast(scq & 0xFFu), f01 = l32_e4m3_bcast(scq >> 8);
            const uint32_t f10 = l32_e4m3_bcast(scq1 & 0xFFu), f11 = l32_e4m3_bcast(scq1 >> 8);
            b0[0] = l32_hmul2(b0[0], f00); b0[1] = l32_hmul2(b0[1], f00);
            b0[2] = l32_hmul2(b0[2], f01); b0[3] = l32_hmul2(b0[3], f01);
            b1[0] = l32_hmul2(b1[0], f10); b1[1] = l32_hmul2(b1[1], f10);
            b1[2] = l32_hmul2(b1[2], f11); b1[3] = l32_hmul2(b1[3], f11);
            const __half* xqa = Xs + (size_t)ta * K + k + 2 * tig;
            const __half* xqb = Xs + (size_t)tb * K + k + 2 * tig;
            const uint32_t a00 = *reinterpret_cast<const uint32_t*>(xqa), a01 = *reinterpret_cast<const uint32_t*>(xqb);
            const uint32_t a02 = *reinterpret_cast<const uint32_t*>(xqa + 8), a03 = *reinterpret_cast<const uint32_t*>(xqb + 8);
            const uint32_t a10 = *reinterpret_cast<const uint32_t*>(xqa + 16), a11 = *reinterpret_cast<const uint32_t*>(xqb + 16);
            const uint32_t a12 = *reinterpret_cast<const uint32_t*>(xqa + 24), a13 = *reinterpret_cast<const uint32_t*>(xqb + 24);
            l32_mma_f16(acc[0], a00, a01, a02, a03, b0[0], b0[1]);
            l32_mma_f16(acc[0], a10, a11, a12, a13, b0[2], b0[3]);
            l32_mma_f16(acc[1], a00, a01, a02, a03, b1[0], b1[1]);
            l32_mma_f16(acc[1], a10, a11, a12, a13, b1[2], b1[3]);
        }
    }
    const float gs = GS[e];
    const int row0 = slot * M;
    const bool va = (m0 + gid) < M, vb = (m0 + gid + 8) < M;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__half2*>(&Din[(size_t)(row0 + m0 + gid) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][0] * gs, acc[1][0] * gs, swiglu_limit),
            l32_swiglu_clamp(acc[0][1] * gs, acc[1][1] * gs, swiglu_limit));
        if (vb) *reinterpret_cast<__half2*>(&Din[(size_t)(row0 + m0 + gid + 8) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][2] * gs, acc[1][2] * gs, swiglu_limit),
            l32_swiglu_clamp(acc[0][3] * gs, acc[1][3] * gs, swiglu_limit));
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid) * N + n]) = make_float2(acc[h][0] * gs, acc[h][1] * gs);
            if (vb) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid + 8) * N + n]) = make_float2(acc[h][2] * gs, acc[h][3] * gs);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_moe_gu_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, __half* __restrict__ Din,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int M, int K, int N, float swiglu_limit) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_dec_body<true, 4>(W, S, GS, X, 0, Din, nullptr, idxmap, esel, M, K, N, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(32) void ling32_nv4_moe_gu_dec_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, __half* __restrict__ Din,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int M, int K, int N, float swiglu_limit) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_dec_body<true, 1>(W, S, GS, X, 0, Din, nullptr, idxmap, esel, M, K, N, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_moe_dn_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ Din, float* __restrict__ Y,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int M, int K, int N) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_dec_body<false, 4>(W, S, GS, Din, (long long)M * K, nullptr, Y, idxmap, esel, M, K, N, 0.0f);
}

extern "C" __global__ __launch_bounds__(32) void ling32_nv4_moe_dn_dec_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ Din, float* __restrict__ Y,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int M, int K, int N) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_dec_body<false, 1>(W, S, GS, Din, (long long)M * K, nullptr, Y, idxmap, esel, M, K, N, 0.0f);
}

// =============================================================================
// 5. NVFP4 F128 MoE routed experts — wide prefill (device-routed tile schedule)
//    `tiles`: array of (expert_id, start_pair, count) packed in `tile_e`, `tile_off`, `tile_cnt`, `n_tiles`.
//    `sorted_tok[p]` = token row index in X (for GU) or pair index p in Din (for DN).
// =============================================================================
template <bool GU>
__device__ __forceinline__ void l32_nv4_moe_pf_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, __half* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N, float swiglu_limit) {
    constexpr int U = 4;
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid];
    const int p0 = tile_off[tid];
    const int cnt = tile_cnt[tid];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512 + (size_t)has_32 * 256;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64 + (size_t)has_32 * 32;
    const uint8_t* we = W + (size_t)e * N * (K >> 1) + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)e * N * (K >> 4) + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    const int pa = p0 + min(gid, cnt - 1);
    const int pb = p0 + min(gid + 8, cnt - 1);
    const int ra = GU ? sorted_tok[pa] : pa;
    const int rb = GU ? sorted_tok[pb] : pb;
    const __half* xa = X + (size_t)ra * K + 16 * tig;
    const __half* xb = X + (size_t)rb * K + 16 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                l32_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y, sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu,
                             l32_lda4(xa + k), l32_lda4(xa + k + 8), l32_lda4(xb + k), l32_lda4(xb + k + 8));
                l32_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w, (sc[u] >> 8) & 0xFFu, sc[u] >> 24,
                             l32_lda4(xa + k + 64), l32_lda4(xa + k + 72), l32_lda4(xb + k + 64), l32_lda4(xb + k + 72));
            }
        }
    }
    if constexpr (!GU) {
        size_t woff = (size_t)KB * 1024;
        size_t soff = (size_t)KB * 128;
        int k = KB * 128;
        if (has_64) {
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
            const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
            l32_nv4_step(acc, w0h.x, w0h.y, w1h.x, w1h.y, sch & 0xFFu, sch >> 8,
                         l32_lda4(xa + k), l32_lda4(xa + k + 8), l32_lda4(xb + k), l32_lda4(xb + k + 8));
            woff += 512; soff += 64; k += 64;
        }
        if (has_32) {
            const uint32_t w0q = __ldg(reinterpret_cast<const uint32_t*>(we + woff + lane * 4));
            const uint32_t w1q = __ldg(reinterpret_cast<const uint32_t*>(we + woff + 128 + lane * 4));
            const uint16_t scq = __ldg(reinterpret_cast<const uint16_t*>(se + soff + gid * 4 + 0));
            const uint16_t scq1 = __ldg(reinterpret_cast<const uint16_t*>(se + soff + gid * 4 + 2));
            uint32_t b0[4], b1[4];
            l32_e2m1x8(w0q, b0);
            l32_e2m1x8(w1q, b1);
            const uint32_t f00 = l32_e4m3_bcast(scq & 0xFFu), f01 = l32_e4m3_bcast(scq >> 8);
            const uint32_t f10 = l32_e4m3_bcast(scq1 & 0xFFu), f11 = l32_e4m3_bcast(scq1 >> 8);
            b0[0] = l32_hmul2(b0[0], f00); b0[1] = l32_hmul2(b0[1], f00);
            b0[2] = l32_hmul2(b0[2], f01); b0[3] = l32_hmul2(b0[3], f01);
            b1[0] = l32_hmul2(b1[0], f10); b1[1] = l32_hmul2(b1[1], f10);
            b1[2] = l32_hmul2(b1[2], f11); b1[3] = l32_hmul2(b1[3], f11);
            const __half* xqa = X + (size_t)ra * K + k + 2 * tig;
            const __half* xqb = X + (size_t)rb * K + k + 2 * tig;
            const uint32_t a00 = *reinterpret_cast<const uint32_t*>(xqa), a01 = *reinterpret_cast<const uint32_t*>(xqb);
            const uint32_t a02 = *reinterpret_cast<const uint32_t*>(xqa + 8), a03 = *reinterpret_cast<const uint32_t*>(xqb + 8);
            const uint32_t a10 = *reinterpret_cast<const uint32_t*>(xqa + 16), a11 = *reinterpret_cast<const uint32_t*>(xqb + 16);
            const uint32_t a12 = *reinterpret_cast<const uint32_t*>(xqa + 24), a13 = *reinterpret_cast<const uint32_t*>(xqb + 24);
            l32_mma_f16(acc[0], a00, a01, a02, a03, b0[0], b0[1]);
            l32_mma_f16(acc[0], a10, a11, a12, a13, b0[2], b0[3]);
            l32_mma_f16(acc[1], a00, a01, a02, a03, b1[0], b1[1]);
            l32_mma_f16(acc[1], a10, a11, a12, a13, b1[2], b1[3]);
        }
    }
    const float gs = GS[e];
    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][0] * gs, acc[1][0] * gs, swiglu_limit),
            l32_swiglu_clamp(acc[0][1] * gs, acc[1][1] * gs, swiglu_limit));
        if (vb) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][2] * gs, acc[1][2] * gs, swiglu_limit),
            l32_swiglu_clamp(acc[0][3] * gs, acc[1][3] * gs, swiglu_limit));
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(acc[h][0] * gs, acc[h][1] * gs);
            if (vb) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(acc[h][2] * gs, acc[h][3] * gs);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_moe_gu_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, __half* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N, float swiglu_limit) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_pf_body<true>(W, S, GS, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_moe_dn_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ Din, float* __restrict__ Y,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    LING32_PDL_ENTRY();
    l32_nv4_moe_pf_body<false>(W, S, GS, Din, nullptr, Y, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N, 0.0f);
}

// =============================================================================
// 6. Phase 3 — Native SM121a Block-Scaled Tensor-Core Prefill GEMMs (ZERO duplicate weight VRAM!)
//    - MXFP8 W8A8 (`mma.m16n8k32.kind::mxf8f6f4.scale_vec::1X`) on existing F64 weights + compact 32-B SFB
//    - NVFP4 W4A4 (`mma.m16n8k64.kind::mxf4nvf4.scale_vec::4X`) on existing F128 weights
// =============================================================================
__device__ __forceinline__ void l32_repack_f64_to_b(
        uint32_t lo, uint32_t hi, int lane, uint32_t& b0, uint32_t& b1) {
    const int base = lane & ~3;
    const int tig = lane & 3;
    const int s0 = base | (tig >> 1);
    const int s1 = base | (2 + (tig >> 1));
    const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, lo, s0);
    const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, hi, s0);
    const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, lo, s1);
    const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, hi, s1);
    b0 = (tig & 1) ? hi0 : lo0;
    b1 = (tig & 1) ? hi1 : lo1;
}

__device__ __forceinline__ uint32_t l32_pack_sfb4(uint32_t my_s, int lane) {
    const int base = lane & ~3;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, my_s, base + 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, my_s, base + 1);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, my_s, base + 2);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, my_s, base + 3);
    return (s0 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
}

// Native SM121a MXFP8 W8A8 prefill GEMM (`BM=64`, L2-cached `__ldg`, M-major grid for 16x L2 weight broadcast!).
// Each warp processes 16 N-rows x 64 M-rows (4x16 subtiles sharing 1 weight load & repack -> 64x less DRAM traffic!).
// grid: (ceil(M/64), ceil(N/64), 1), block: 128.
extern "C" __global__ __launch_bounds__(128) void ling32_mx8_w8a8_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    LING32_PDL_ENTRY();
    const int KB = K >> 6;
    const int K32 = K >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st_base = S + (size_t)tile * KB * 32;
    const int sfb0_off = (gid >> 1) * 8 + (gid & 1) * 2;
    const int sfb1_off = (gid >> 1) * 8 + 4 + (gid & 1) * 2;
    const int ts_off = 8 * (tig & 1);
    const int x_col = 4 * tig;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sfb0 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb0_off));
        const uint32_t sfb1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb1_off));
        const int k = b * 64;

        uint32_t sfa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ts_row = min(m0 + mi * 16 + gid + ts_off, M - 1);
            sfa[mi] = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(Xs + (size_t)ts_row * K32 + b * 2));
        }

        // First 32-k half (gs = 0, BID = 0)
        uint32_t b00, b01, b10, b11;
        l32_repack_f64_to_b(w0.x, w0.y, lane, b00, b01);
        l32_repack_f64_to_b(w1.x, w1.y, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<0>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<0>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }

        // Second 32-k half (gs = 1, BID = 1)
        l32_repack_f64_to_b(w0.z, w0.w, lane, b00, b01);
        l32_repack_f64_to_b(w1.z, w1.w, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k + 32;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k + 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<1>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<1>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        const bool va = (ra < M);
        const bool vb = (rb < M);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n + 1 >= N) continue;
            if (out_mode == 0) {
                if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n]) = __floats2bfloat162_rn(acc[mi][h][0], acc[mi][h][1]);
                if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n]) = __floats2bfloat162_rn(acc[mi][h][2], acc[mi][h][3]);
            } else if (out_mode == 1) {
                if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]) = make_float2(acc[mi][h][0], acc[mi][h][1]);
                if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]) = make_float2(acc[mi][h][2], acc[mi][h][3]);
            } else if (out_mode == 2) {
                if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)ra * N + n]) = __floats2half2_rn(acc[mi][h][0], acc[mi][h][1]);
                if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)rb * N + n]) = __floats2half2_rn(acc[mi][h][2], acc[mi][h][3]);
            } else {
                if (va) {
                    float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]);
                    *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]) = make_float2(p.x + acc[mi][h][0], p.y + acc[mi][h][1]);
                }
                if (vb) {
                    float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]);
                    *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]) = make_float2(p.x + acc[mi][h][2], p.y + acc[mi][h][3]);
                }
            }
        }
    }
}

// Native SM121a MXFP8 W8A8 fused 5-projection KDA input GEMM (`BM=64`, L2-cached `__ldg`, M-major grid).
// grid: (ceil(M/64), ceil(5*kda_c/64), 1), block: 128.
extern "C" __global__ __launch_bounds__(128) void ling32_mx8_w8a8_kda5_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k,
        __nv_bfloat16* __restrict__ out_v, __nv_bfloat16* __restrict__ out_f,
        __nv_bfloat16* __restrict__ out_g,
        int M, int K, int kda_c) {
    LING32_PDL_ENTRY();
    const int N = 5 * kda_c;
    const int KB = K >> 6;
    const int K32 = K >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st_base = S + (size_t)tile * KB * 32;
    const int sfb0_off = (gid >> 1) * 8 + (gid & 1) * 2;
    const int sfb1_off = (gid >> 1) * 8 + 4 + (gid & 1) * 2;
    const int ts_off = 8 * (tig & 1);
    const int x_col = 4 * tig;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sfb0 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb0_off));
        const uint32_t sfb1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb1_off));
        const int k = b * 64;

        uint32_t sfa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ts_row = min(m0 + mi * 16 + gid + ts_off, M - 1);
            sfa[mi] = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(Xs + (size_t)ts_row * K32 + b * 2));
        }

        uint32_t b00, b01, b10, b11;
        l32_repack_f64_to_b(w0.x, w0.y, lane, b00, b01);
        l32_repack_f64_to_b(w1.x, w1.y, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<0>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<0>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }

        l32_repack_f64_to_b(w0.z, w0.w, lane, b00, b01);
        l32_repack_f64_to_b(w1.z, w1.w, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k + 32;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k + 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<1>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<1>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }
    }

    const int n0 = tile * 16;
    const int seg = n0 / kda_c;
    const int col0 = n0 - seg * kda_c;
    __nv_bfloat16* dst = (seg == 0) ? out_q : (seg == 1) ? out_k : (seg == 2) ? out_v : (seg == 3) ? out_f : out_g;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        const bool va = (ra < M);
        const bool vb = (rb < M);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = col0 + h * 8 + 2 * tig;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&dst[(size_t)ra * kda_c + col]) = __floats2bfloat162_rn(acc[mi][h][0], acc[mi][h][1]);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&dst[(size_t)rb * kda_c + col]) = __floats2bfloat162_rn(acc[mi][h][2], acc[mi][h][3]);
        }
    }
}

// Native SM121a MXFP8 W8A8 fused gate|up SwiGLU GEMM (`BM=64`, L2-cached `__ldg`, M-major grid).
// grid: (ceil(M/64), ceil(2*NI/64), 1), block: 128.
extern "C" __global__ __launch_bounds__(128) void ling32_mx8_w8a8_gu_swiglu(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        __half* __restrict__ Din, int M, int K, int NI, float swiglu_limit) {
    LING32_PDL_ENTRY();
    const int KB = K >> 6;
    const int K32 = K >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st_base = S13 + (size_t)tile * KB * 32;
    const int sfb0_off = (gid >> 1) * 8 + (gid & 1) * 2;
    const int sfb1_off = (gid >> 1) * 8 + 4 + (gid & 1) * 2;
    const int ts_off = 8 * (tig & 1);
    const int x_col = 4 * tig;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sfb0 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb0_off));
        const uint32_t sfb1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(st_base + (size_t)b * 32 + sfb1_off));
        const int k = b * 64;

        uint32_t sfa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ts_row = min(m0 + mi * 16 + gid + ts_off, M - 1);
            sfa[mi] = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(Xs + (size_t)ts_row * K32 + b * 2));
        }

        uint32_t b00, b01, b10, b11;
        l32_repack_f64_to_b(w0.x, w0.y, lane, b00, b01);
        l32_repack_f64_to_b(w1.x, w1.y, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<0>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<0>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }

        l32_repack_f64_to_b(w0.z, w0.w, lane, b00, b01);
        l32_repack_f64_to_b(w1.z, w1.w, lane, b10, b11);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint8_t* xa = Xc + (size_t)ta * K + x_col + k + 32;
            const uint8_t* xb = Xc + (size_t)tb * K + x_col + k + 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + 16);
            l32_mma_mx8<1>(acc[mi][0], a0, a1, a2, a3, b00, b01, sfa[mi], sfb0);
            l32_mma_mx8<1>(acc[mi][1], a0, a1, a2, a3, b10, b11, sfa[mi], sfb1);
        }
    }
    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        if (ra < M) {
            *reinterpret_cast<__half2*>(&Din[(size_t)ra * NI + i]) = __floats2half2_rn(
                l32_swiglu_clamp(acc[mi][0][0], acc[mi][1][0], swiglu_limit),
                l32_swiglu_clamp(acc[mi][0][1], acc[mi][1][1], swiglu_limit));
        }
        if (rb < M) {
            *reinterpret_cast<__half2*>(&Din[(size_t)rb * NI + i]) = __floats2half2_rn(
                l32_swiglu_clamp(acc[mi][0][2], acc[mi][1][2], swiglu_limit),
                l32_swiglu_clamp(acc[mi][0][3], acc[mi][1][3], swiglu_limit));
        }
    }
}

// Native SM121a NVFP4 W4A4 MoE prefill GEMM (K % 64 == 0, 4x FLOPs vs F16 HMMA, zero duplicate weights!).
template <bool GU>
__device__ __forceinline__ void l32_nv4_w4a4_moe_pf_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xgs,
        __half* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N, float swiglu_limit) {
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid];
    const int p0 = tile_off[tid];
    const int cnt = tile_cnt[tid];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const int K2 = K >> 1;
    const int K16 = K >> 4;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)e * N * K2 + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)e * N * K16 + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    const int pa = p0 + min(gid, cnt - 1);
    const int pb = p0 + min(gid + 8, cnt - 1);
    const int ps = p0 + min(gid + 8 * (tig & 1), cnt - 1);
    const int ra = GU ? sorted_tok[pa] : pa;
    const int rb = GU ? sorted_tok[pb] : pb;
    const int rs = GU ? sorted_tok[ps] : ps;
    const uint8_t* xa = Xc + (size_t)ra * K2 + 4 * tig;
    const uint8_t* xb = Xc + (size_t)rb * K2 + 4 * tig;
    const uint8_t* xs = Xs + (size_t)rs * K16;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; b += 2) {
        const uint4 w0a = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1a = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sca = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        uint4 w0b, w1b; uint32_t scb;
        const bool has_b1 = (b + 1 < KB);
        if (has_b1) {
            w0b = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)(b + 1) * 1024));
            w1b = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)(b + 1) * 1024 + 512));
            scb = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + 1) * 128));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !has_b1) break;
            const uint4 w0 = (u == 0) ? w0a : w0b;
            const uint4 w1 = (u == 0) ? w1a : w1b;
            const uint32_t sc = (u == 0) ? sca : scb;
            const int kb_byte = (b + u) * 64;
            const int kb_grp = (b + u) * 8;

            // First 64-k half (s2 = 0)
            uint32_t b00, b01, b10, b11;
            l32_repack_f64_to_b(w0.x, w0.y, lane, b00, b01);
            l32_repack_f64_to_b(w1.x, w1.y, lane, b10, b11);
            uint32_t sfb0 = l32_pack_sfb4(sc & 0xFFu, lane);
            uint32_t sfb1 = l32_pack_sfb4((sc >> 16) & 0xFFu, lane);
            uint32_t sfa  = __ldg(reinterpret_cast<const uint32_t*>(xs + kb_grp));
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa + kb_byte);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb + kb_byte);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + kb_byte + 16);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + kb_byte + 16);
            l32_mma_nv4(acc[0], a0, a1, a2, a3, b00, b01, sfa, sfb0);
            l32_mma_nv4(acc[1], a0, a1, a2, a3, b10, b11, sfa, sfb1);

            // Second 64-k half (s2 = 1)
            l32_repack_f64_to_b(w0.z, w0.w, lane, b00, b01);
            l32_repack_f64_to_b(w1.z, w1.w, lane, b10, b11);
            sfb0 = l32_pack_sfb4((sc >> 8) & 0xFFu, lane);
            sfb1 = l32_pack_sfb4(sc >> 24, lane);
            sfa  = __ldg(reinterpret_cast<const uint32_t*>(xs + kb_grp + 4));
            a0 = *reinterpret_cast<const uint32_t*>(xa + kb_byte + 32);
            a1 = *reinterpret_cast<const uint32_t*>(xb + kb_byte + 32);
            a2 = *reinterpret_cast<const uint32_t*>(xa + kb_byte + 48);
            a3 = *reinterpret_cast<const uint32_t*>(xb + kb_byte + 48);
            l32_mma_nv4(acc[0], a0, a1, a2, a3, b00, b01, sfa, sfb0);
            l32_mma_nv4(acc[1], a0, a1, a2, a3, b10, b11, sfa, sfb1);
        }
    }
    if constexpr (!GU) {
        if (has_64) {
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + (size_t)KB * 1024 + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + (size_t)KB * 1024 + 256 + lane * 8));
            const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + (size_t)KB * 128 + lane * 2));
            uint32_t b00, b01, b10, b11;
            l32_repack_f64_to_b(w0h.x, w0h.y, lane, b00, b01);
            l32_repack_f64_to_b(w1h.x, w1h.y, lane, b10, b11);
            const uint32_t sfb0 = l32_pack_sfb4(sch & 0xFFu, lane);
            const uint32_t sfb1 = l32_pack_sfb4(sch >> 8, lane);
            const int kb_byte = KB * 64;
            const uint32_t sfa = __ldg(reinterpret_cast<const uint32_t*>(xs + KB * 8));
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xa + kb_byte);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xb + kb_byte);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xa + kb_byte + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xb + kb_byte + 16);
            l32_mma_nv4(acc[0], a0, a1, a2, a3, b00, b01, sfa, sfb0);
            l32_mma_nv4(acc[1], a0, a1, a2, a3, b10, b11, sfa, sfb1);
        }
    }

    const float gs_w = GS[e];
    const float gsa = gs_w * Xgs[ra];
    const float gsb = gs_w * Xgs[rb];
    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][0] * gsa, acc[1][0] * gsa, swiglu_limit),
            l32_swiglu_clamp(acc[0][1] * gsa, acc[1][1] * gsa, swiglu_limit));
        if (vb) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2half2_rn(
            l32_swiglu_clamp(acc[0][2] * gsb, acc[1][2] * gsb, swiglu_limit),
            l32_swiglu_clamp(acc[0][3] * gsb, acc[1][3] * gsb, swiglu_limit));
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(acc[h][0] * gsa, acc[h][1] * gsa);
            if (vb) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(acc[h][2] * gsb, acc[h][3] * gsb);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_w4a4_moe_gu_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xgs,
        __half* __restrict__ Din, const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N, float swiglu_limit) {
    LING32_PDL_ENTRY();
    l32_nv4_w4a4_moe_pf_body<true>(W, S, GS, Xc, Xs, Xgs, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128) void ling32_nv4_w4a4_moe_dn_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xgs,
        float* __restrict__ Y, const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    LING32_PDL_ENTRY();
    l32_nv4_w4a4_moe_pf_body<false>(W, S, GS, Xc, Xs, Xgs, nullptr, Y, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N, 0.0f);
}

// =============================================================================
// 6. NVFP4 F128 Draft LM Head GEMV (`M = 1`, `K % 128 == 0`, `N % 16 == 0`)
//    Used exclusively for Layer-42 MTP drafting (~2x less DRAM than MXFP8 LM head);
//    target trunk verify keeps 100% bit-exact Certified Lazy MXFP8 + BF16 LM head.
//    grid: (ceil(N/64), 1, 1), block: 128 (4 warps x 16 rows = 64 rows/CTA).
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_nv4_lm_head_m1(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const __half* __restrict__ X_f16,
        float* __restrict__ Y_f32,
        int K, int N) {
    const int KB = K >> 7;
    const size_t tw_stride = (size_t)KB * 1024;
    const size_t ts_stride = (size_t)KB * 128;
    const int nt_live = max(0, min(4, (N + 15) / 16 - (int)blockIdx.x * 4));
    LING32_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * 4 * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));
    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;

    const uint8_t* wt = W + (size_t)tile * tw_stride + lane * 16;
    const uint8_t* st = S + (size_t)tile * ts_stride + lane * 4;
    const __half* xa = X_f16 + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = l32_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = l32_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 x0 = l32_lda4(xa + k);
                const uint4 x1 = l32_lda4(xa + k + 8);
                l32_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                             sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, x0, x1, x0, x1);
                const uint4 x2 = l32_lda4(xa + k + 64);
                const uint4 x3 = l32_lda4(xa + k + 72);
                l32_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                             (sc[u] >> 8) & 0xFFu, sc[u] >> 24, x2, x3, x2, x3);
            }
        }
    }
    if (gid == 0) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (n + 1 < N) {
                *reinterpret_cast<float2*>(&Y_f32[n]) = make_float2(acc[h][0] * gs, acc[h][1] * gs);
            }
        }
    }
}
