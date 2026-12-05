// gpu_flint/10_nvfp4_gemm.cuh — Blackwell SM121a W4A16_NVFP4 Tensor-Core GEMMs & MoE kernels:
//   - F128 (+ optional 64-k half-block for TP3/TP6 shared expert down_proj) layout (`nv4_frag_into`)
//   - Supports per-tile `gs_tiles` (fused QKV) or scalar `gs` (o_proj / down_proj / lm_head)
//   - Supports dual `(gs_gate, gs_up)` on tile-interleaved `gate|up` SwiGLU (dense L0-1, shared L2-48, routed MoE L2-48)
//   - `BM=64` M-major wide prefill (`4x` register weight reuse across 64 tokens!)
//   - Unified grouped-tile MoE (`flint_nv4_moe_gu`, `flint_nv4_moe_dn`) — 100% batch-invariant & CUDA-Graph-capturable!
//   - Zero `.local` stack frames, 100% PDL (`griddepcontrol.wait`).
#pragma once

__device__ __forceinline__ void fl_nv4_step(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t sb0, uint32_t sb1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[8], b1[8];
    fl_e2m1x8(n0x, &b0[0]); fl_e2m1x8(n0y, &b0[4]);
    fl_e2m1x8(n1x, &b1[0]); fl_e2m1x8(n1y, &b1[4]);
    const uint32_t f0 = fl_e4m3_bcast(sb0), f1 = fl_e4m3_bcast(sb1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        b0[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0[j], f0));
        b1[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1[j], f1));
    }
    fl_mma_bf16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    fl_mma_bf16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    fl_mma_bf16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[4], b0[5]);
    fl_mma_bf16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[6], b0[7]);
    fl_mma_bf16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    fl_mma_bf16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    fl_mma_bf16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[4], b1[5]);
    fl_mma_bf16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[6], b1[7]);
}

// =============================================================================
// 1. NVFP4 F128 Dense GEMM (decode/verify M <= 16, or general M via blockIdx.y)
//    Native BF16 activations (`X` as `uint16_t` BF16 bits) + `mma.bf16` — immune to FP16 65504 overflow!
//    `gs_tiles`: optional [N/16] per-tile global scale (for fused QKV); if null, uses `gs_scalar`.
//    `out_mode`: 0 = write BF16, 1 = write FP32, 2 = write F16, 3 = add to FP32 (`out_f32 += Y`).
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void fl_nv4_gemm_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles,
        float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const int nt_live = max(0, min(WARPS, (N + 15) / 16 - (int)blockIdx.x * WARPS));
    FLINT_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));

    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    if (m0 >= M) return;

    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = fl_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = fl_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : fl_lda4_u16(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
                fl_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                            sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
                const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
                const uint4 xb2 = m_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
                const uint4 xb3 = m_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
                fl_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                            (sc[u] >> 8) & 0xFFu, sc[u] >> 24, xa2, xa3, xb2, xb3);
            }
        }
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
        const uint4 xb0 = m_le8 ? xa0 : fl_lda4_u16(xb + k);
        const uint4 xb1 = m_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
        fl_nv4_step(acc, w0h.x, w0h.y, w1h.x, w1h.y, sch & 0xFFu, sch >> 8,
                    xa0, xa1, xb0, xb1);
    }

    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        const float r0 = acc[h][0] * gs, r1 = acc[h][1] * gs;
        const float r2 = acc[h][2] * gs, r3 = acc[h][3] * gs;
        if (out_mode == 0) {
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(r0, r1);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(r2, r3);
        } else if (out_mode == 1) {
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(r0, r1);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(r2, r3);
        } else if (out_mode == 2) {
            if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid) * N + n]) = __floats2half2_rn(r0, r1);
            if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid + 8) * N + n]) = __floats2half2_rn(r2, r3);
        } else {
            if (va) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(p.x + r0, p.y + r1);
            }
            if (vb) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(p.x + r2, p.y + r3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void flint_nv4_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    fl_nv4_gemm_body<4>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(32) void flint_nv4_gemm_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    fl_nv4_gemm_body<1>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

// Intra-CTA Split-K (`KS in {4, 8}`, `block = 256` = 8 warps = `(8/KS)` tiles x `KS` k-slices over `KB = K / 128`).
// Eliminates SM occupancy starvation on narrow-N (`2048..5120`) projections on 48-SM GB10 while summing
// warp partials in fixed ascending `j = 0..KS-1` order (`0.000000e0` batch-invariant across `M = 1..16`!).
template <int KS>
__device__ __forceinline__ void fl_nv4_gemm_ks_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m0 = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1);
        const int tb = min(m0 + gid + 8, M - 1);
        const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = fl_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = fl_ldw4(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const int k = b * 128;
            const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : fl_lda4_u16(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
            fl_nv4_step(acc, w0.x, w0.y, w1.x, w1.y, sc & 0xFFu, (sc >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
            const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
            const uint4 xb2 = m_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
            const uint4 xb3 = m_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
            fl_nv4_step(acc, w0.z, w0.w, w1.z, w1.w, (sc >> 8) & 0xFFu, sc >> 24, xa2, xa3, xb2, xb3);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc[0][r];
        red[warp][lane][4 + r] = acc[1][r];
    }
    __syncthreads();
    if (ks != 0 || !live) return;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[warp][lane][r];
        float s1 = red[warp][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 = __fadd_rn(s0, red[warp + j][lane][r]);
            s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
        }
        acc[0][r] = s0;
        acc[1][r] = s1;
    }

    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        const float r0 = acc[h][0] * gs, r1 = acc[h][1] * gs;
        const float r2 = acc[h][2] * gs, r3 = acc[h][3] * gs;
        if (out_mode == 0) {
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(r0, r1);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(r2, r3);
        } else if (out_mode == 1) {
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(r0, r1);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(r2, r3);
        } else if (out_mode == 2) {
            if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid) * N + n]) = __floats2half2_rn(r0, r1);
            if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid + 8) * N + n]) = __floats2half2_rn(r2, r3);
        } else {
            if (va) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(p.x + r0, p.y + r1);
            }
            if (vb) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(p.x + r2, p.y + r3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_gemm_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_nv4_gemm_ks_body<4>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_gemm_ks8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_nv4_gemm_ks_body<8>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

// =============================================================================
// 1b. NVFP4 Wide Prefill GEMM (`BM=64`, M-major grid: 4x weight reuse per load!)
//     grid: (ceil(M/64), ceil(N/64), 1), block: 128 (4 warps).
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void flint_nv4_gemm_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        const int k = b * 128;

        uint32_t b0a[8], b1a[8], b0b[8], b1b[8];
        fl_e2m1x8(w0.x, &b0a[0]); fl_e2m1x8(w0.y, &b0a[4]);
        fl_e2m1x8(w1.x, &b1a[0]); fl_e2m1x8(w1.y, &b1a[4]);
        fl_e2m1x8(w0.z, &b0b[0]); fl_e2m1x8(w0.w, &b0b[4]);
        fl_e2m1x8(w1.z, &b1b[0]); fl_e2m1x8(w1.w, &b1b[4]);
        const uint32_t f0a = fl_e4m3_bcast(sc & 0xFFu),       f1a = fl_e4m3_bcast((sc >> 16) & 0xFFu);
        const uint32_t f0b = fl_e4m3_bcast((sc >> 8) & 0xFFu), f1b = fl_e4m3_bcast(sc >> 24);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0a[j], f0a));
            b1a[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1a[j], f1a));
            b0b[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0b[j], f0b));
            b1b[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1b[j], f1b));
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + 16 * tig;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = fl_lda4_u16(xb + k), xb1 = fl_lda4_u16(xb + k + 8);
                fl_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                fl_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                fl_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                fl_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                fl_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                fl_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                fl_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                fl_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);

                const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
                const uint4 xb2 = fl_lda4_u16(xb + k + 64), xb3 = fl_lda4_u16(xb + k + 72);
                fl_mma_bf16(acc[mi][0], xa2.x, xb2.x, xa2.y, xb2.y, b0b[0], b0b[1]);
                fl_mma_bf16(acc[mi][0], xa2.z, xb2.z, xa2.w, xb2.w, b0b[2], b0b[3]);
                fl_mma_bf16(acc[mi][0], xa3.x, xb3.x, xa3.y, xb3.y, b0b[4], b0b[5]);
                fl_mma_bf16(acc[mi][0], xa3.z, xb3.z, xa3.w, xb3.w, b0b[6], b0b[7]);
                fl_mma_bf16(acc[mi][1], xa2.x, xb2.x, xa2.y, xb2.y, b1b[0], b1b[1]);
                fl_mma_bf16(acc[mi][1], xa2.z, xb2.z, xa2.w, xb2.w, b1b[2], b1b[3]);
                fl_mma_bf16(acc[mi][1], xa3.x, xb3.x, xa3.y, xb3.y, b1b[4], b1b[5]);
                fl_mma_bf16(acc[mi][1], xa3.z, xb3.z, xa3.w, xb3.w, b1b[6], b1b[7]);
            }
        }
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        uint32_t b0h[8], b1h[8];
        fl_e2m1x8(w0h.x, &b0h[0]); fl_e2m1x8(w0h.y, &b0h[4]);
        fl_e2m1x8(w1h.x, &b1h[0]); fl_e2m1x8(w1h.y, &b1h[4]);
        const uint32_t f0h = fl_e4m3_bcast(sch & 0xFFu), f1h = fl_e4m3_bcast(sch >> 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0h[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0h[j], f0h));
            b1h[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1h[j], f1h));
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + 16 * tig;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = fl_lda4_u16(xb + k), xb1 = fl_lda4_u16(xb + k + 8);
                fl_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0h[0], b0h[1]);
                fl_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0h[2], b0h[3]);
                fl_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0h[4], b0h[5]);
                fl_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0h[6], b0h[7]);
                fl_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1h[0], b1h[1]);
                fl_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1h[2], b1h[3]);
                fl_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1h[4], b1h[5]);
                fl_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1h[6], b1h[7]);
            }
        }
    }

    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        const bool va = (ra < M), vb = (rb < M);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n + 1 >= N) continue;
            const float r0 = acc[mi][h][0] * gs, r1 = acc[mi][h][1] * gs;
            const float r2 = acc[mi][h][2] * gs, r3 = acc[mi][h][3] * gs;
            if (out_mode == 0) {
                if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n]) = __floats2bfloat162_rn(r0, r1);
                if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n]) = __floats2bfloat162_rn(r2, r3);
            } else if (out_mode == 1) {
                if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]) = make_float2(r0, r1);
                if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]) = make_float2(r2, r3);
            } else if (out_mode == 2) {
                if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)ra * N + n]) = __floats2half2_rn(r0, r1);
                if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)rb * N + n]) = __floats2half2_rn(r2, r3);
            } else {
                if (va) {
                    float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]);
                    *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n]) = make_float2(p.x + r0, p.y + r1);
                }
                if (vb) {
                    float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]);
                    *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n]) = make_float2(p.x + r2, p.y + r3);
                }
            }
        }
    }
}

// =============================================================================
// 2. NVFP4 F128 Fused Gate|Up SwiGLU GEMM (dense MLPs L0-1 & shared experts L2-48)
//    `gs_gate`, `gs_up`: exact separate `weight_scale_2` for `gate_proj` and `up_proj`!
// =============================================================================
template <int WARPS>
__device__ __forceinline__ void fl_nv4_gu_swiglu_body(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    const int KB = K >> 7;
    const size_t tw_stride = (size_t)KB * 1024;
    const size_t ts_stride = (size_t)KB * 128;
    const int nt_live = max(0, min(WARPS, (NI + 7) / 8 - (int)blockIdx.x * WARPS));
    FLINT_PDL_ENTRY_PREFETCH(
        W13 + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));

    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.y * 16;
    if (m0 >= M) return;

    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;

    const uint8_t* wt = W13 + (size_t)tile * tw_stride + lane * 16;
    const uint8_t* st = S13 + (size_t)tile * ts_stride + lane * 4;
    const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = fl_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = fl_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : fl_lda4_u16(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
                fl_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                            sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
                const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
                const uint4 xb2 = m_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
                const uint4 xb3 = m_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
                fl_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                            (sc[u] >> 8) & 0xFFu, sc[u] >> 24, xa2, xa3, xb2, xb3);
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc[0][0] * gs_gate, acc[1][0] * gs_up),
        fl_silu_mul(acc[0][1] * gs_gate, acc[1][1] * gs_up));
    if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc[0][2] * gs_gate, acc[1][2] * gs_up),
        fl_silu_mul(acc[0][3] * gs_gate, acc[1][3] * gs_up));
}

extern "C" __global__ __launch_bounds__(128) void flint_nv4_gu_swiglu(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    fl_nv4_gu_swiglu_body<4>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(32) void flint_nv4_gu_swiglu_w1(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    fl_nv4_gu_swiglu_body<1>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

template <int KS>
__device__ __forceinline__ void fl_nv4_gu_swiglu_ks_body(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m0 = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1);
        const int tb = min(m0 + gid + 8, M - 1);
        const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S13 + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = fl_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = fl_ldw4(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const int k = b * 128;
            const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : fl_lda4_u16(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
            fl_nv4_step(acc, w0.x, w0.y, w1.x, w1.y, sc & 0xFFu, (sc >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
            const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
            const uint4 xb2 = m_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
            const uint4 xb3 = m_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
            fl_nv4_step(acc, w0.z, w0.w, w1.z, w1.w, (sc >> 8) & 0xFFu, sc >> 24, xa2, xa3, xb2, xb3);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc[0][r];
        red[warp][lane][4 + r] = acc[1][r];
    }
    __syncthreads();
    if (ks != 0 || !live) return;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[warp][lane][r];
        float s1 = red[warp][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 = __fadd_rn(s0, red[warp + j][lane][r]);
            s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
        }
        acc[0][r] = s0;
        acc[1][r] = s1;
    }

    const int i = tile * 8 + 2 * tig;
    if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc[0][0] * gs_gate, acc[1][0] * gs_up),
        fl_silu_mul(acc[0][1] * gs_gate, acc[1][1] * gs_up));
    if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc[0][2] * gs_gate, acc[1][2] * gs_up),
        fl_silu_mul(acc[0][3] * gs_gate, acc[1][3] * gs_up));
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_gu_swiglu_ks4(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    fl_nv4_gu_swiglu_ks_body<4>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_gu_swiglu_ks8(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    fl_nv4_gu_swiglu_ks_body<8>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

// Wide prefill Gate|Up SwiGLU (`BM=64`, M-major grid `(ceil(M/64), ceil(NI/32), 1)`, 4x weight reuse).
extern "C" __global__ __launch_bounds__(128) void flint_nv4_gu_swiglu_pf(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int KB = K >> 7;
    const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
    const uint8_t* st = S13 + (size_t)tile * KB * 128 + lane * 4;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        const int k = b * 128;

        uint32_t b0a[8], b1a[8], b0b[8], b1b[8];
        fl_e2m1x8(w0.x, &b0a[0]); fl_e2m1x8(w0.y, &b0a[4]);
        fl_e2m1x8(w1.x, &b1a[0]); fl_e2m1x8(w1.y, &b1a[4]);
        fl_e2m1x8(w0.z, &b0b[0]); fl_e2m1x8(w0.w, &b0b[4]);
        fl_e2m1x8(w1.z, &b1b[0]); fl_e2m1x8(w1.w, &b1b[4]);
        const uint32_t f0a = fl_e4m3_bcast(sc & 0xFFu),       f1a = fl_e4m3_bcast((sc >> 16) & 0xFFu);
        const uint32_t f0b = fl_e4m3_bcast((sc >> 8) & 0xFFu), f1b = fl_e4m3_bcast(sc >> 24);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0a[j], f0a));
            b1a[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1a[j], f1a));
            b0b[j] = fl_f16x2_to_bf16x2(fl_hmul2(b0b[j], f0b));
            b1b[j] = fl_f16x2_to_bf16x2(fl_hmul2(b1b[j], f1b));
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + 16 * tig;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = fl_lda4_u16(xb + k), xb1 = fl_lda4_u16(xb + k + 8);
                fl_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                fl_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                fl_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                fl_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                fl_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                fl_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                fl_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                fl_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);

                const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
                const uint4 xb2 = fl_lda4_u16(xb + k + 64), xb3 = fl_lda4_u16(xb + k + 72);
                fl_mma_bf16(acc[mi][0], xa2.x, xb2.x, xa2.y, xb2.y, b0b[0], b0b[1]);
                fl_mma_bf16(acc[mi][0], xa2.z, xb2.z, xa2.w, xb2.w, b0b[2], b0b[3]);
                fl_mma_bf16(acc[mi][0], xa3.x, xb3.x, xa3.y, xb3.y, b0b[4], b0b[5]);
                fl_mma_bf16(acc[mi][0], xa3.z, xb3.z, xa3.w, xb3.w, b0b[6], b0b[7]);
                fl_mma_bf16(acc[mi][1], xa2.x, xb2.x, xa2.y, xb2.y, b1b[0], b1b[1]);
                fl_mma_bf16(acc[mi][1], xa2.z, xb2.z, xa2.w, xb2.w, b1b[2], b1b[3]);
                fl_mma_bf16(acc[mi][1], xa3.x, xb3.x, xa3.y, xb3.y, b1b[4], b1b[5]);
                fl_mma_bf16(acc[mi][1], xa3.z, xb3.z, xa3.w, xb3.w, b1b[6], b1b[7]);
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        if (ra < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)ra * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[mi][0][0] * gs_gate, acc[mi][1][0] * gs_up),
            fl_silu_mul(acc[mi][0][1] * gs_gate, acc[mi][1][1] * gs_up));
        if (rb < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)rb * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[mi][0][2] * gs_gate, acc[mi][1][2] * gs_up),
            fl_silu_mul(acc[mi][0][3] * gs_gate, acc[mi][1][3] * gs_up));
    }
}

// =============================================================================
// 3. NVFP4 F128 Routed MoE Experts — Unified Grouped-Tile Schedule (Decode, Verify & Prefill!)
//    - `GU`: `GS2` holds `[E_local, 2]` (`[gs_gate, gs_up]`), `N = 2 * NI` (`1024`), `K = 2048`.
//    - `DN`: `GS` holds `[E_local]` (`gs_down`), `N = 2048`, `K = 512`.
//    - `tile_e[tid]` is the LOCAL expert index `0..E_local-1`.
//    - `grid`: `(ceil(N / (16 * WARPS)), max_tiles, 1)`, CUDA-Graph-capturable via `if (tid >= total_tiles[0]) return;`!
// =============================================================================
template <bool GU, int WARPS>
__device__ __forceinline__ void fl_nv4_moe_tiles_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    constexpr int U = 4;
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid];
    const int p0 = tile_off[tid];
    const int cnt = tile_cnt[tid];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;

    const int KB = K >> 7;
    const size_t tw_stride = (size_t)KB * 1024;
    const size_t ts_stride = (size_t)KB * 128;
    const uint8_t* we = W + (size_t)e * N * (K >> 1) + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)e * N * (K >> 4) + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    const bool cnt_le8 = (cnt <= 8);
    const int pa = p0 + min(gid, cnt - 1);
    const int pb = p0 + min(gid + 8, cnt - 1);
    const int ra = GU ? sorted_tok[pa] : pa;
    const int rb = GU ? sorted_tok[pb] : pb;
    const uint16_t* xa = X + (size_t)ra * K + 16 * tig;
    const uint16_t* xb = X + (size_t)rb * K + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = fl_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = fl_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
                const uint4 xb0 = cnt_le8 ? xa0 : fl_lda4_u16(xb + k);
                const uint4 xb1 = cnt_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
                fl_nv4_step(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                            sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
                const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
                const uint4 xb2 = cnt_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
                const uint4 xb3 = cnt_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
                fl_nv4_step(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                            (sc[u] >> 8) & 0xFFu, sc[u] >> 24, xa2, xa3, xb2, xb3);
            }
        }
    }

    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const float gs_g = GS[2 * e + 0];
        const float gs_u = GS[2 * e + 1];
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[0][0] * gs_g, acc[1][0] * gs_u),
            fl_silu_mul(acc[0][1] * gs_g, acc[1][1] * gs_u));
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[0][2] * gs_g, acc[1][2] * gs_u),
            fl_silu_mul(acc[0][3] * gs_g, acc[1][3] * gs_u));
    } else {
        const float gs = GS[e];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(acc[h][0] * gs, acc[h][1] * gs);
            if (vb) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(acc[h][2] * gs, acc[h][3] * gs);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void flint_nv4_moe_gu(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS2,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_body<true, 4>(W, S, GS2, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(32) void flint_nv4_moe_gu_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS2,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_body<true, 1>(W, S, GS2, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(128) void flint_nv4_moe_dn(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_body<false, 4>(W, S, GS, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(32) void flint_nv4_moe_dn_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_body<false, 1>(W, S, GS, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

template <bool GU, int KS>
__device__ __forceinline__ void fl_nv4_moe_tiles_ks_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;

    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int e = tile_e[tid];
    const int p0 = tile_off[tid];
    const int cnt = tile_cnt[tid];
    const int ntiles = N >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const bool live = (tile < ntiles);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const size_t tw_stride = (size_t)KB * 1024;
        const size_t ts_stride = (size_t)KB * 128;
        const uint8_t* wt = W + (size_t)e * N * (K >> 1) + (size_t)tile * tw_stride + lane * 16;
        const uint8_t* st = S + (size_t)e * N * (K >> 4) + (size_t)tile * ts_stride + lane * 4;

        const bool cnt_le8 = (cnt <= 8);
        const int pa = p0 + min(gid, cnt - 1);
        const int pb = p0 + min(gid + 8, cnt - 1);
        const int ra = GU ? sorted_tok[pa] : pa;
        const int rb = GU ? sorted_tok[pb] : pb;
        const uint16_t* xa = X + (size_t)ra * K + 16 * tig;
        const uint16_t* xb = X + (size_t)rb * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = fl_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = fl_ldw4(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const int k = b * 128;
            const uint4 xa0 = fl_lda4_u16(xa + k), xa1 = fl_lda4_u16(xa + k + 8);
            const uint4 xb0 = cnt_le8 ? xa0 : fl_lda4_u16(xb + k);
            const uint4 xb1 = cnt_le8 ? xa1 : fl_lda4_u16(xb + k + 8);
            fl_nv4_step(acc, w0.x, w0.y, w1.x, w1.y, sc & 0xFFu, (sc >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
            const uint4 xa2 = fl_lda4_u16(xa + k + 64), xa3 = fl_lda4_u16(xa + k + 72);
            const uint4 xb2 = cnt_le8 ? xa2 : fl_lda4_u16(xb + k + 64);
            const uint4 xb3 = cnt_le8 ? xa3 : fl_lda4_u16(xb + k + 72);
            fl_nv4_step(acc, w0.z, w0.w, w1.z, w1.w, (sc >> 8) & 0xFFu, sc >> 24, xa2, xa3, xb2, xb3);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc[0][r];
        red[warp][lane][4 + r] = acc[1][r];
    }
    __syncthreads();
    if (ks != 0 || !live) return;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[warp][lane][r];
        float s1 = red[warp][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 = __fadd_rn(s0, red[warp + j][lane][r]);
            s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
        }
        acc[0][r] = s0;
        acc[1][r] = s1;
    }

    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const float gs_g = GS[2 * e + 0];
        const float gs_u = GS[2 * e + 1];
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[0][0] * gs_g, acc[1][0] * gs_u),
            fl_silu_mul(acc[0][1] * gs_g, acc[1][1] * gs_u));
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc[0][2] * gs_g, acc[1][2] * gs_u),
            fl_silu_mul(acc[0][3] * gs_g, acc[1][3] * gs_u));
    } else {
        const float gs = GS[e];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 16 * tile + 8 * h + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(acc[h][0] * gs, acc[h][1] * gs);
            if (vb) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(acc[h][2] * gs, acc[h][3] * gs);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_moe_gu_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS2,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_ks_body<true, 4>(W, S, GS2, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(256) void flint_nv4_moe_dn_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_nv4_moe_tiles_ks_body<false, 4>(W, S, GS, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}
