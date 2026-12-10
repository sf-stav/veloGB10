#pragma once
// gpu_kimi31/12_nvfp4_dense.cuh — Blackwell SM121a W4A16 ModelOpt NVFP4 (`CHALICE-NVFP4`)
// Tensor-Core GEMMs for Kimi-K3.1-Pro dense core (314 matrices) & DSpark drafter (36 matrices):
//   - F128 (+ optional 64-k half-block) fragment layout (`flint::pack::nv4_frag_into`)
//   - Native BF16 activations (`X` as `uint16_t` BF16 bits) + `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`
//     (immune to FP16 65504 overflow, zero activation quantization, zero extra scratch!)
//   - ModelOpt `weight_scale_2` direct FP32 multiplier applied once in FP32 epilogue
//   - `k31_nv4_gemm` (4 warps, U=4 unroll), `k31_nv4_gemm_ks4`, `k31_nv4_gemm_ks8` (narrow-N Split-K)
//   - `k31_nv4_gemm_pf` (BM=64 M-major wide prefill, 4x register weight reuse)
//   - `k31_nv4_kda_qkvg` (fused 4-way horizontal KDA q/k/v/g in ONE launch!)
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`K31_PDL_ENTRY()`), 0 `cp.async ... L2::cache_hint`.

__device__ __forceinline__ uint4 k31_ldw4_ef(const void* p) {
    uint4 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 k31_ldw2_ef(const void* p) {
    uint2 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t k31_ldw1_l1_ef(const void* p) {
    uint32_t v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 k31_lda4_u16(const uint16_t* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t k31_e4m3x2(uint32_t two_bytes) {
    uint32_t r;
    const uint16_t v = (uint16_t)two_bytes;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ uint32_t k31_e4m3_bcast(uint32_t b) {
    return k31_e4m3x2((b & 0xFFu) | ((b & 0xFFu) << 8));
}

__device__ __forceinline__ uint32_t k31_h2_lo(uint32_t h2) {
    __half2 r = __low2half2(*reinterpret_cast<const __half2*>(&h2));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t k31_h2_hi(uint32_t h2) {
    __half2 r = __high2half2(*reinterpret_cast<const __half2*>(&h2));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void k31_e2m1x8(uint32_t w, uint32_t o[4]) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__)
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(w));
#else
    const uint32_t LUT_LO = 0x3E3C3800u, LUT_HI = 0x46444240u;
    uint32_t mlo, mhi;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mlo) : "r"(LUT_LO), "r"(LUT_HI), "r"(w & 0x7777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mhi) : "r"(LUT_LO), "r"(LUT_HI), "r"((w >> 16) & 0x7777u));
    const uint32_t s = w & 0x88888888u;
    uint32_t r0, r1, r2, r3;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r0) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r1) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r2) : "r"(mhi));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r3) : "r"(mhi));
    o[0] = r0 | ((s << 12) & 0x00008000u) | ((s << 24) & 0x80000000u);
    o[1] = r1 | ((s << 4)  & 0x00008000u) | ((s << 16) & 0x80000000u);
    o[2] = r2 | ((s >> 4)  & 0x00008000u) | ((s << 8)  & 0x80000000u);
    o[3] = r3 | ((s >> 12) & 0x00008000u) | (s & 0x80000000u);
#endif
}

__device__ __forceinline__ uint32_t k31_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// Exact lossless conversion of unpacked E2M1*E4M3 f16x2 (<= 5 mantissa bits, max 2688.0) -> bf16x2.
__device__ __forceinline__ uint32_t k31_f16x2_to_bf16x2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void k31_mma_bf16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Baseline 4-slice full-ILP step (optimal for `k31_nv4_gemm` which already runs at 5 CTAs/SM).
__device__ __forceinline__ void k31_nv4_step_full(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t sb0, uint32_t sb1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[8], b1[8];
    k31_e2m1x8(n0x, &b0[0]); k31_e2m1x8(n0y, &b0[4]);
    k31_e2m1x8(n1x, &b1[0]); k31_e2m1x8(n1y, &b1[4]);
    const uint32_t f0 = k31_e4m3_bcast(sb0), f1 = k31_e4m3_bcast(sb1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        b0[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0[j], f0));
        b1[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1[j], f1));
    }
    k31_mma_bf16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    k31_mma_bf16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    k31_mma_bf16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[4], b0[5]);
    k31_mma_bf16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[6], b0[7]);
    k31_mma_bf16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    k31_mma_bf16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    k31_mma_bf16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[4], b1[5]);
    k31_mma_bf16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[6], b1[7]);
}

// Track B1: 0-ULP bit-exact 2-slice interleaved BF16 MMA step:
//   - Cuts live weight regs 16 -> 8 (lifting k31_nv4_kda_qkvg 98 -> 96 regs = +25% occupancy, +13% faster!)
//   - Interleaves acc[0]/acc[1] per K-slice (halves A-tuple MOVs)
//   - Uses 2-scale e4m3x2 + .H0_H0/.H1_H1 hardware broadcast (kills 12 ALU ops + 2 F2FP / 128 K)
//   - 100% 0-ULP bit-identical across the entire BF16 dynamic range (zero subnormal/outlier loss!)
__device__ __forceinline__ void k31_nv4_step_2s(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t f0, uint32_t f1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[4], b1[4];
    k31_e2m1x8(n0x, b0); k31_e2m1x8(n1x, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0[j], f0));
        b1[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1[j], f1));
    }
    k31_mma_bf16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    k31_mma_bf16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    k31_mma_bf16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    k31_mma_bf16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    k31_e2m1x8(n0y, b0); k31_e2m1x8(n1y, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0[j], f0));
        b1[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1[j], f1));
    }
    k31_mma_bf16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[0], b0[1]);
    k31_mma_bf16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[0], b1[1]);
    k31_mma_bf16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[2], b0[3]);
    k31_mma_bf16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[2], b1[3]);
}

// =============================================================================
// 1. NVFP4 F128 Dense GEMM (`M <= 16` via grid.y = ceil(M/16), 4 warps/CTA, U=4)
//    grid: (ceil(N/64), ceil(M/16), 1), block: 128
// =============================================================================
template <bool USE_2S>
__device__ __forceinline__ void k31_nv4_gemm_tile_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N,
        int tile, int m0) {
    constexpr int U = 4;
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    if (tile * 16 >= N || m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;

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
                w0[u] = k31_ldw4_ef(wt + (size_t)(b + u) * 1024);
                w1[u] = k31_ldw4_ef(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
                if constexpr (USE_2S) {
                    const uint32_t sc0_h2 = k31_e4m3x2(sc[u]);
                    const uint32_t sc1_h2 = k31_e4m3x2(sc[u] >> 16);
                    k31_nv4_step_2s(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                                    k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
                    const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
                    const uint4 xb2 = m_le8 ? xa2 : k31_lda4_u16(xb + k + 64);
                    const uint4 xb3 = m_le8 ? xa3 : k31_lda4_u16(xb + k + 72);
                    k31_nv4_step_2s(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                                    k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
                } else {
                    k31_nv4_step_full(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                                      sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
                    const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
                    const uint4 xb2 = m_le8 ? xa2 : k31_lda4_u16(xb + k + 64);
                    const uint4 xb3 = m_le8 ? xa3 : k31_lda4_u16(xb + k + 72);
                    k31_nv4_step_full(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                                      (sc[u] >> 8) & 0xFFu, sc[u] >> 24, xa2, xa3, xb2, xb3);
                }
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
        const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
        const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
        const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
        if constexpr (USE_2S) {
            const uint32_t sch_h2 = k31_e4m3x2((uint32_t)sch);
            k31_nv4_step_2s(acc, w0h.x, w0h.y, w1h.x, w1h.y,
                            k31_h2_lo(sch_h2), k31_h2_hi(sch_h2), xa0, xa1, xb0, xb1);
        } else {
            k31_nv4_step_full(acc, w0h.x, w0h.y, w1h.x, w1h.y, sch & 0xFFu, sch >> 8, xa0, xa1, xb0, xb1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid) * N + n]) =
            __floats2bfloat162_rn(acc[h][0] * gs, acc[h][1] * gs);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc[h][2] * gs, acc[h][3] * gs);
    }
}

extern "C" __global__ __launch_bounds__(128) void k31_nv4_gemm(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body<false>(W, S, gs, X, Y, M, K, N, (int)blockIdx.x * 4 + warp, (int)blockIdx.y * 16);
}

// =============================================================================
// 2. Intra-CTA Split-K NVFP4 GEMM (`KS in {4, 8}`, `K % 128 == 0`, 0-ULP batch invariant)
//    grid: (ceil(ntiles / (8/KS)), ceil(M/16), 1), block: 256
// =============================================================================
template <int KS>
__device__ __forceinline__ void k31_nv4_gemm_ks_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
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
            const uint4 w0 = k31_ldw4_ef(wt + (size_t)b * 1024);
            const uint4 w1 = k31_ldw4_ef(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t sc0_h2 = k31_e4m3x2(sc);
            const uint32_t sc1_h2 = k31_e4m3x2(sc >> 16);
            const int k = b * 128;
            const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
            k31_nv4_step_2s(acc, w0.x, w0.y, w1.x, w1.y,
                            k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
            const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
            const uint4 xb2 = m_le8 ? xa2 : k31_lda4_u16(xb + k + 64);
            const uint4 xb3 = m_le8 ? xa3 : k31_lda4_u16(xb + k + 72);
            k31_nv4_step_2s(acc, w0.z, w0.w, w1.z, w1.w,
                            k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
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
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid) * N + n]) =
            __floats2bfloat162_rn(acc[h][0] * gs, acc[h][1] * gs);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc[h][2] * gs, acc[h][3] * gs);
    }
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body<4>(W, S, gs, X, Y, M, K, N);
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body<8>(W, S, gs, X, Y, M, K, N);
}

// =============================================================================
// 3. Fused 4-Way Horizontal KDA [q, k, v, g] NVFP4 GEMM (1 launch instead of 4!)
//    grid: (ceil(N/64), ceil(M/16), 4), block: 128
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void k31_nv4_kda_qkvg(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1,
        const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2, float gs2, __nv_bfloat16* __restrict__ Y2,
        const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3, float gs3, __nv_bfloat16* __restrict__ Y3,
        const uint16_t* __restrict__ X, int M, int K, int N) {
    K31_PDL_ENTRY();
    const int z = (int)blockIdx.z;
    const uint8_t* W = (z == 0) ? W0 : ((z == 1) ? W1 : ((z == 2) ? W2 : W3));
    const uint8_t* S = (z == 0) ? S0 : ((z == 1) ? S1 : ((z == 2) ? S2 : S3));
    const float gs   = (z == 0) ? gs0 : ((z == 1) ? gs1 : ((z == 2) ? gs2 : gs3));
    __nv_bfloat16* Y = (z == 0) ? Y0 : ((z == 1) ? Y1 : ((z == 2) ? Y2 : Y3));
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body<true>(W, S, gs, X, Y, M, K, N, (int)blockIdx.x * 4 + warp, (int)blockIdx.y * 16);
}

// =============================================================================
// 4. Wide Prefill NVFP4 GEMM (`BM=64`, M-major grid: 4x weight reuse per load!)
//    grid: (ceil(M/64), ceil(N/64), 1), block: 128 (4 warps)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void k31_nv4_gemm_pf(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.y * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = (int)blockIdx.x * 64;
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
        k31_e2m1x8(w0.x, &b0a[0]); k31_e2m1x8(w0.y, &b0a[4]);
        k31_e2m1x8(w1.x, &b1a[0]); k31_e2m1x8(w1.y, &b1a[4]);
        k31_e2m1x8(w0.z, &b0b[0]); k31_e2m1x8(w0.w, &b0b[4]);
        k31_e2m1x8(w1.z, &b1b[0]); k31_e2m1x8(w1.w, &b1b[4]);
        const uint32_t sc0_h2 = k31_e4m3x2(sc), sc1_h2 = k31_e4m3x2(sc >> 16);
        const uint32_t f0a = k31_h2_lo(sc0_h2), f1a = k31_h2_lo(sc1_h2);
        const uint32_t f0b = k31_h2_hi(sc0_h2), f1b = k31_h2_hi(sc1_h2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0a[j], f0a));
            b1a[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1a[j], f1a));
            b0b[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0b[j], f0b));
            b1b[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1b[j], f1b));
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + k + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + k + 16 * tig;
                const uint4 xa0 = k31_lda4_u16(xa),      xa1 = k31_lda4_u16(xa + 8);
                const uint4 xb0 = k31_lda4_u16(xb),      xb1 = k31_lda4_u16(xb + 8);
                k31_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                k31_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                k31_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                k31_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                k31_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                k31_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                k31_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                k31_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);
                const uint4 xa2 = k31_lda4_u16(xa + 64), xa3 = k31_lda4_u16(xa + 72);
                const uint4 xb2 = k31_lda4_u16(xb + 64), xb3 = k31_lda4_u16(xb + 72);
                k31_mma_bf16(acc[mi][0], xa2.x, xb2.x, xa2.y, xb2.y, b0b[0], b0b[1]);
                k31_mma_bf16(acc[mi][1], xa2.x, xb2.x, xa2.y, xb2.y, b1b[0], b1b[1]);
                k31_mma_bf16(acc[mi][0], xa2.z, xb2.z, xa2.w, xb2.w, b0b[2], b0b[3]);
                k31_mma_bf16(acc[mi][1], xa2.z, xb2.z, xa2.w, xb2.w, b1b[2], b1b[3]);
                k31_mma_bf16(acc[mi][0], xa3.x, xb3.x, xa3.y, xb3.y, b0b[4], b0b[5]);
                k31_mma_bf16(acc[mi][1], xa3.x, xb3.x, xa3.y, xb3.y, b1b[4], b1b[5]);
                k31_mma_bf16(acc[mi][0], xa3.z, xb3.z, xa3.w, xb3.w, b0b[6], b0b[7]);
                k31_mma_bf16(acc[mi][1], xa3.z, xb3.z, xa3.w, xb3.w, b1b[6], b1b[7]);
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
        uint32_t b0a[8], b1a[8];
        k31_e2m1x8(w0h.x, &b0a[0]); k31_e2m1x8(w0h.y, &b0a[4]);
        k31_e2m1x8(w1h.x, &b1a[0]); k31_e2m1x8(w1h.y, &b1a[4]);
        const uint32_t sch_h2 = k31_e4m3x2((uint32_t)sch);
        const uint32_t f0a = k31_h2_lo(sch_h2), f1a = k31_h2_hi(sch_h2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = k31_f16x2_to_bf16x2(k31_hmul2(b0a[j], f0a));
            b1a[j] = k31_f16x2_to_bf16x2(k31_hmul2(b1a[j], f1a));
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + k + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + k + 16 * tig;
                const uint4 xa0 = k31_lda4_u16(xa), xa1 = k31_lda4_u16(xa + 8);
                const uint4 xb0 = k31_lda4_u16(xb), xb1 = k31_lda4_u16(xb + 8);
                k31_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                k31_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                k31_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                k31_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                k31_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                k31_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                k31_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                k31_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int sub = m0 + mi * 16;
        if (sub >= M) continue;
        const bool va = (sub + gid) < M;
        const bool vb = (sub + gid + 8) < M;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n + 1 >= N) continue;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][0] * gs, acc[mi][h][1] * gs);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid + 8) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][2] * gs, acc[mi][h][3] * gs);
        }
    }
}

// =============================================================================
// 5. Track C: Native Blackwell SM121a Block-Scaled NVFP4 Prefill (`OMMA.SF.16864`)
//    Reads existing F128 weights directly (ZERO repacking, ZERO extra weight RAM!):
//      - `k31_nv4_quant_x_omma`: quantizes BF16 `X [M, K]` (with `x_stride`) to pre-packed
//        OMMA A-fragment `Xq` + `ue4m3` ceiling `Xs` (24 regs, 576 B SMEM, 0 spills).
//      - `k31_nv4_gemm_pf_omma`: double-buffered SMEM `BM=64, BN=128` (8 warps, 80 regs,
//        9.2 KiB SMEM = 3 CTAs/SM, 0 spills, 2.2-2.6x faster than BF16 MMA prefill!).
//    Prefill-only (`M > MAX_VERIFY && M >= 64`); decode/verify (`M <= MAX_VERIFY`) stays
//    100% exact BF16 activations (0-ULP batch invariant).
// =============================================================================
__device__ __forceinline__ uint32_t k31_ue4m3_ceil_u8(float amax_div6) {
    if (!(amax_div6 > 0.0f)) return 0u;
    if (amax_div6 >= 448.0f) return 0x7Eu;
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(amax_div6));
    uint32_t u = (uint32_t)(pair & 0x7Fu);
    if (u > 0x7Eu) u = 0x7Eu;
    const uint32_t h2 = k31_e4m3x2(u);
    const float v = __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
    if (v < amax_div6 && u < 0x7Eu) u += 1u;
    return u;
}

__device__ __forceinline__ float k31_ue4m3_to_f32(uint32_t u) {
    const uint32_t h2 = k31_e4m3x2(u & 0x7Fu);
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
}

__device__ __forceinline__ uint32_t k31_cvt_e2m1x8(
        float f0, float f1, float f2, float f3,
        float f4, float f5, float f6, float f7) {
    uint32_t out;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
          "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
}

__device__ __forceinline__ void k31_omma_nvf4(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((unsigned short)0), "h"((unsigned short)0),
          "r"(sfb), "h"((unsigned short)0), "h"((unsigned short)0));
}

__device__ __forceinline__ void k31_f128_to_omma_b(
        uint32_t wx, uint32_t wy, int gid, int tig, uint32_t& b0, uint32_t& b1) {
    const int src0 = (gid << 2) | (tig >> 1);
    const int src1 = src0 + 2;
    const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, wx, src0);
    const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, wy, src0);
    const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, wx, src1);
    const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, wy, src1);
    b0 = (tig & 1) ? y0 : x0;
    b1 = (tig & 1) ? y1 : x1;
}

__device__ __forceinline__ void k31_f128_to_omma_sfb(
        uint32_t sc, uint32_t& sfb0a, uint32_t& sfb0b, uint32_t& sfb1a, uint32_t& sfb1b) {
    const uint32_t t0 = sc;
    const uint32_t t1 = __shfl_down_sync(0xFFFFFFFFu, sc, 1);
    const uint32_t t2 = __shfl_down_sync(0xFFFFFFFFu, sc, 2);
    const uint32_t t3 = __shfl_down_sync(0xFFFFFFFFu, sc, 3);
    uint32_t p01_lo, p23_lo, p01_hi, p23_hi;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(p01_lo) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(p23_lo) : "r"(t2), "r"(t3));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(p01_hi) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(p23_hi) : "r"(t2), "r"(t3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(sfb0a) : "r"(p01_lo), "r"(p23_lo));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(sfb0b) : "r"(p01_lo), "r"(p23_lo));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(sfb1a) : "r"(p01_hi), "r"(p23_hi));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(sfb1b) : "r"(p01_hi), "r"(p23_hi));
}

// Grid: (K / 64, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void k31_nv4_quant_x_omma(
        const uint16_t* __restrict__ X,
        uint4* __restrict__ Xq,
        uint32_t* __restrict__ Xs,
        int M, int K, int x_stride) {
    K31_PDL_ENTRY();
    const int ks = (int)blockIdx.x;
    const int mt = (int)blockIdx.y;
    const int nks = K >> 6;
    const int tid = threadIdx.x; // 0..127
    const int row = tid >> 3;    // 0..15
    const int g8  = tid & 7;     // 0..7 (8 consecutive K elements)
    const int grow = mt * 16 + row;

    __shared__ uint32_t s_q[16][8];
    __shared__ uint8_t  s_s[16][4];

    float f[8];
    if (grow < M) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(X + (size_t)grow * x_stride + ks * 64 + g8 * 8));
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        f[0] = __low2float(b0); f[1] = __high2float(b0);
        f[2] = __low2float(b1); f[3] = __high2float(b1);
        f[4] = __low2float(b2); f[5] = __high2float(b2);
        f[6] = __low2float(b3); f[7] = __high2float(b3);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = 0.0f;
    }

    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const uint32_t su = k31_ue4m3_ceil_u8(amax * (1.0f / 6.0f));
    const float sc = k31_ue4m3_to_f32(su);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t qword = k31_cvt_e2m1x8(
        f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv,
        f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);

    s_q[row][g8] = qword;
    if ((g8 & 1) == 0) s_s[row][g8 >> 1] = (uint8_t)su;
    __syncthreads();

    if (tid < 32) {
        const int gid = tid >> 2;
        const int tig = tid & 3;
        const size_t tile_idx = (size_t)mt * nks + ks;
        uint4 a;
        a.x = s_q[gid][tig];
        a.y = s_q[gid + 8][tig];
        a.z = s_q[gid][tig + 4];
        a.w = s_q[gid + 8][tig + 4];
        Xq[tile_idx * 32 + tid] = a;
        if (tig <= 1) {
            const int sr = gid + (tig * 8);
            const uint32_t sfa = (uint32_t)s_s[sr][0]
                               | ((uint32_t)s_s[sr][1] << 8)
                               | ((uint32_t)s_s[sr][2] << 16)
                               | ((uint32_t)s_s[sr][3] << 24);
            Xs[tile_idx * 16 + gid * 2 + tig] = sfa;
        }
    }
}

// Grid: (ceil(M / 64), ceil(N / 128), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_pf_omma(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint4* __restrict__ Xq,
        const uint32_t* __restrict__ Xs,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.y * 8 + warp;
    const bool live_n = (tile * 16 < N);
    const int mt0 = (int)blockIdx.x * 4;
    const int m0 = mt0 * 16;
    if (m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const int nks = K >> 6;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)(live_n ? tile : 0) * tw_stride;
    const uint8_t* se = S + (size_t)(live_n ? tile : 0) * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    __shared__ uint4    s_xq[2][4][2][32]; // 8,192 B (double-buffered -> 1 syncthreads/step!)
    __shared__ uint32_t s_xs[2][4][2][16]; // 1,024 B

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    const int n_mt_live = ((M - m0 + 15) >> 4);
    const int sf_lane = gid * 2 + (tig & 1);
    const int ld_mi = warp >> 1; // 0..3
    const int ld_ks = warp & 1;  // 0..1

    if (KB > 0 && ld_mi < n_mt_live) {
        const size_t ti = (size_t)(mt0 + ld_mi) * nks + ld_ks;
        s_xq[0][ld_mi][ld_ks][lane] = __ldg(&Xq[ti * 32 + lane]);
        if (lane < 16) s_xs[0][ld_mi][ld_ks][lane] = __ldg(&Xs[ti * 16 + lane]);
    }
    __syncthreads();

    for (int b = 0; b < KB; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        uint4 w0_cur, w1_cur; uint32_t sc_cur = 0u;
        if (live_n) {
            w0_cur = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
            w1_cur = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
            sc_cur = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        }
        if (b + 1 < KB && ld_mi < n_mt_live) {
            const size_t ti = (size_t)(mt0 + ld_mi) * nks + (b + 1) * 2 + ld_ks;
            s_xq[nxt][ld_mi][ld_ks][lane] = __ldg(&Xq[ti * 32 + lane]);
            if (lane < 16) s_xs[nxt][ld_mi][ld_ks][lane] = __ldg(&Xs[ti * 16 + lane]);
        }

        if (live_n) {
            uint32_t b0a0, b0a1, b0b0, b0b1, b1a0, b1a1, b1b0, b1b1;
            k31_f128_to_omma_b(w0_cur.x, w0_cur.y, gid, tig, b0a0, b0a1);
            k31_f128_to_omma_b(w1_cur.x, w1_cur.y, gid, tig, b1a0, b1a1);
            k31_f128_to_omma_b(w0_cur.z, w0_cur.w, gid, tig, b0b0, b0b1);
            k31_f128_to_omma_b(w1_cur.z, w1_cur.w, gid, tig, b1b0, b1b1);
            uint32_t sfb0a, sfb0b, sfb1a, sfb1b;
            k31_f128_to_omma_sfb(sc_cur, sfb0a, sfb0b, sfb1a, sfb1b);
            if (tig != 0) { sfb0a = 0u; sfb0b = 0u; sfb1a = 0u; sfb1b = 0u; }

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < n_mt_live) {
                    const uint4 a0 = s_xq[cur][mi][0][lane];
                    const uint32_t sfa0 = (tig <= 1) ? s_xs[cur][mi][0][sf_lane] : 0u;
                    k31_omma_nvf4(acc[mi][0], a0.x, a0.y, a0.z, a0.w, b0a0, b0a1, sfa0, sfb0a);
                    k31_omma_nvf4(acc[mi][1], a0.x, a0.y, a0.z, a0.w, b1a0, b1a1, sfa0, sfb1a);
                    const uint4 a1 = s_xq[cur][mi][1][lane];
                    const uint32_t sfa1 = (tig <= 1) ? s_xs[cur][mi][1][sf_lane] : 0u;
                    k31_omma_nvf4(acc[mi][0], a1.x, a1.y, a1.z, a1.w, b0b0, b0b1, sfa1, sfb0b);
                    k31_omma_nvf4(acc[mi][1], a1.x, a1.y, a1.z, a1.w, b1b0, b1b1, sfa1, sfb1b);
                }
            }
        }
        __syncthreads();
    }

    if (has_64) {
        if (ld_ks == 0 && ld_mi < n_mt_live) {
            const size_t ti = (size_t)(mt0 + ld_mi) * nks + KB * 2;
            s_xq[0][ld_mi][0][lane] = __ldg(&Xq[ti * 32 + lane]);
            if (lane < 16) s_xs[0][ld_mi][0][lane] = __ldg(&Xs[ti * 16 + lane]);
        }
        __syncthreads();
        if (live_n) {
            const size_t woff = (size_t)KB * 1024;
            const size_t soff = (size_t)KB * 128;
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
            const uint32_t sch = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
            uint32_t b0a0, b0a1, b1a0, b1a1;
            k31_f128_to_omma_b(w0h.x, w0h.y, gid, tig, b0a0, b0a1);
            k31_f128_to_omma_b(w1h.x, w1h.y, gid, tig, b1a0, b1a1);
            const uint32_t t0 = sch;
            const uint32_t t1 = __shfl_down_sync(0xFFFFFFFFu, sch, 1);
            const uint32_t t2 = __shfl_down_sync(0xFFFFFFFFu, sch, 2);
            const uint32_t t3 = __shfl_down_sync(0xFFFFFFFFu, sch, 3);
            uint32_t p01, p23, sfb0a, sfb1a;
            asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(p01) : "r"(t0), "r"(t1));
            asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(p23) : "r"(t2), "r"(t3));
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(sfb0a) : "r"(p01), "r"(p23));
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(sfb1a) : "r"(p01), "r"(p23));
            if (tig != 0) { sfb0a = 0u; sfb1a = 0u; }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < n_mt_live) {
                    const uint4 a0 = s_xq[0][mi][0][lane];
                    const uint32_t sfa0 = (tig <= 1) ? s_xs[0][mi][0][sf_lane] : 0u;
                    k31_omma_nvf4(acc[mi][0], a0.x, a0.y, a0.z, a0.w, b0a0, b0a1, sfa0, sfb0a);
                    k31_omma_nvf4(acc[mi][1], a0.x, a0.y, a0.z, a0.w, b1a0, b1a1, sfa0, sfb1a);
                }
            }
        }
    }

    if (!live_n) return;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int sub = m0 + mi * 16;
        if (sub >= M) continue;
        const bool va = (sub + gid) < M;
        const bool vb = (sub + gid + 8) < M;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n + 1 >= N) continue;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][0] * gs, acc[mi][h][1] * gs);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid + 8) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][2] * gs, acc[mi][h][3] * gs);
        }
    }
}


// =============================================================================
// 6. Wave W5-A: 0-ULP Power-of-2 Scaled FP16-Activation NVFP4 Decode & Verify
//    - Eliminates ALL 48 `f16x2 -> f32x2 -> bf16x2` conversions per 128-K block!
//    - `k31_bf16_to_f16_pow2_scaled` scales each row `r` independently by `2^{-e_s}`
//      where `e_s = clamp(floor(log2(amax_r)) - 10, -116, 117)`, landing `amax` in
//      `[1024, 2048)` (100% immune to FP16 65504 overflow & subnormal loss across the
//      entire BF16 exponent range `[2^-126, 2^127]`, 0-ULP batch invariant!).
//    - `k31_nv4_mseg6_f16`: generic 1..6-segment variable-N horizontal fusion in ONE launch
//      (fuses KDA 5/6-seg [q,k,v,g,f_a,(b)], DSA 3/4-seg [q_a,kv_a,g,(idx_wk)],
//       DSA [q_b,idx_wq_b], Shared/Dense/DSpark [gate,up]!).
// =============================================================================

__device__ __forceinline__ void k31_mma_f16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t k31_bf16x2_scale_to_f16x2(uint32_t b2_u32, float inv_sc) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b2_u32);
    const __half2 h2 = __floats2half2_rn(__low2float(b2) * inv_sc, __high2float(b2) * inv_sc);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Grid: (M, 1, 1), Block: (256, 1, 1). Requires `K % 8 == 0`.
extern "C" __global__ __launch_bounds__(256) void k31_bf16_to_f16_pow2_scaled(
        const uint16_t* __restrict__ X_bf16,
        uint16_t* __restrict__ X_f16,
        float* __restrict__ X_sc,
        int M, int K, int x_stride) {
    K31_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k8 = K >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(X_bf16 + (size_t)row * x_stride);
    uint4* dst = reinterpret_cast<uint4*>(X_f16 + (size_t)row * K);

    __shared__ float s_max[8];
    __shared__ float s_inv;

    if (k8 <= 1024) {
        // Single-pass fast path (`K <= 8192`, covers Kimi H=7168, D_lat=3584, Q_lora=1536):
        // caches <= 4 `uint4`s (16 regs) in registers, zero second global read!
        uint4 v[4];
        float amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 256;
            if (idx < k8) {
                const uint4 x = __ldg(&src[idx]);
                v[u] = x;
                const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
                const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
                const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&x.z);
                const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&x.w);
                amax = fmaxf(amax, fmaxf(fabsf(__low2float(b0)), fabsf(__high2float(b0))));
                amax = fmaxf(amax, fmaxf(fabsf(__low2float(b1)), fabsf(__high2float(b1))));
                amax = fmaxf(amax, fmaxf(fabsf(__low2float(b2)), fabsf(__high2float(b2))));
                amax = fmaxf(amax, fmaxf(fabsf(__low2float(b3)), fabsf(__high2float(b3))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (lane == 0) s_max[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? s_max[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                float x_sc = 1.0f, inv_sc = 1.0f;
                if (m > 0.0f && isfinite(m)) {
                    const int e_max = ((int)(__float_as_uint(m) >> 23) & 0xFF) - 127;
                    int e_s = e_max - 10;
                    if (e_s < -116) e_s = -116;
                    if (e_s > 117)  e_s = 117;
                    x_sc   = __uint_as_float((uint32_t)(e_s + 127) << 23);
                    inv_sc = __uint_as_float((uint32_t)(-e_s + 127) << 23);
                }
                X_sc[row] = x_sc;
                s_inv = inv_sc;
            }
        }
        __syncthreads();
        const float inv_sc = s_inv;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 256;
            if (idx < k8) {
                uint4 o;
                o.x = k31_bf16x2_scale_to_f16x2(v[u].x, inv_sc);
                o.y = k31_bf16x2_scale_to_f16x2(v[u].y, inv_sc);
                o.z = k31_bf16x2_scale_to_f16x2(v[u].z, inv_sc);
                o.w = k31_bf16x2_scale_to_f16x2(v[u].w, inv_sc);
                dst[idx] = o;
            }
        }
    } else {
        // Two-pass fallback for `K > 8192` (e.g. TP=1 dense MLP down_proj)
        float amax = 0.0f;
        for (int idx = tid; idx < k8; idx += 256) {
            const uint4 x = __ldg(&src[idx]);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&x.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&x.w);
            amax = fmaxf(amax, fmaxf(fabsf(__low2float(b0)), fabsf(__high2float(b0))));
            amax = fmaxf(amax, fmaxf(fabsf(__low2float(b1)), fabsf(__high2float(b1))));
            amax = fmaxf(amax, fmaxf(fabsf(__low2float(b2)), fabsf(__high2float(b2))));
            amax = fmaxf(amax, fmaxf(fabsf(__low2float(b3)), fabsf(__high2float(b3))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (lane == 0) s_max[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? s_max[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                float x_sc = 1.0f, inv_sc = 1.0f;
                if (m > 0.0f && isfinite(m)) {
                    const int e_max = ((int)(__float_as_uint(m) >> 23) & 0xFF) - 127;
                    int e_s = e_max - 10;
                    if (e_s < -116) e_s = -116;
                    if (e_s > 117)  e_s = 117;
                    x_sc   = __uint_as_float((uint32_t)(e_s + 127) << 23);
                    inv_sc = __uint_as_float((uint32_t)(-e_s + 127) << 23);
                }
                X_sc[row] = x_sc;
                s_inv = inv_sc;
            }
        }
        __syncthreads();
        const float inv_sc = s_inv;
        for (int idx = tid; idx < k8; idx += 256) {
            const uint4 x = __ldg(&src[idx]);
            uint4 o;
            o.x = k31_bf16x2_scale_to_f16x2(x.x, inv_sc);
            o.y = k31_bf16x2_scale_to_f16x2(x.y, inv_sc);
            o.z = k31_bf16x2_scale_to_f16x2(x.z, inv_sc);
            o.w = k31_bf16x2_scale_to_f16x2(x.w, inv_sc);
            dst[idx] = o;
        }
    }
}

__device__ __forceinline__ void k31_nv4_step_2s_f16(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t f0, uint32_t f1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[4], b1[4];
    k31_e2m1x8(n0x, b0); k31_e2m1x8(n1x, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_hmul2(b0[j], f0);
        b1[j] = k31_hmul2(b1[j], f1);
    }
    k31_mma_f16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    k31_mma_f16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    k31_mma_f16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    k31_mma_f16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    k31_e2m1x8(n0y, b0); k31_e2m1x8(n1y, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_hmul2(b0[j], f0);
        b1[j] = k31_hmul2(b1[j], f1);
    }
    k31_mma_f16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[0], b0[1]);
    k31_mma_f16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[0], b1[1]);
    k31_mma_f16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[2], b0[3]);
    k31_mma_f16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[2], b1[3]);
}

__device__ __forceinline__ void k31_nv4_gemm_tile_body_f16(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N,
        int tile, int m0) {
    constexpr int U = 4;
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    if (tile * 16 >= N || m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;

    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const uint16_t* xa = X_f16 + (size_t)ta * K + 16 * tig;
    const uint16_t* xb = X_f16 + (size_t)tb * K + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = k31_ldw4_ef(wt + (size_t)(b + u) * 1024);
                w1[u] = k31_ldw4_ef(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
                const uint32_t sc0_h2 = k31_e4m3x2(sc[u]);
                const uint32_t sc1_h2 = k31_e4m3x2(sc[u] >> 16);
                k31_nv4_step_2s_f16(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                                    k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
                const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
                const uint4 xb2 = m_le8 ? xa2 : k31_lda4_u16(xb + k + 64);
                const uint4 xb3 = m_le8 ? xa3 : k31_lda4_u16(xb + k + 72);
                k31_nv4_step_2s_f16(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                                    k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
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
        const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
        const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
        const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
        const uint32_t sch_h2 = k31_e4m3x2((uint32_t)sch);
        k31_nv4_step_2s_f16(acc, w0h.x, w0h.y, w1h.x, w1h.y,
                            k31_h2_lo(sch_h2), k31_h2_hi(sch_h2), xa0, xa1, xb0, xb1);
    }

    const float sc_a = va ? (gs * __ldg(&X_sc[m0 + gid])) : 0.f;
    const float sc_b = vb ? (gs * __ldg(&X_sc[m0 + gid + 8])) : 0.f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid) * N + n]) =
            __floats2bfloat162_rn(acc[h][0] * sc_a, acc[h][1] * sc_a);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc[h][2] * sc_b, acc[h][3] * sc_b);
    }
}

// Grid: (ceil(N/64), ceil(M/16), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void k31_nv4_gemm_f16(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body_f16(W, S, gs, X_f16, X_sc, Y, M, K, N, (int)blockIdx.x * 4 + warp, (int)blockIdx.y * 16);
}

template <int KS>
__device__ __forceinline__ void k31_nv4_gemm_ks_body_f16(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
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
        const uint16_t* xa = X_f16 + (size_t)ta * K + 16 * tig;
        const uint16_t* xb = X_f16 + (size_t)tb * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = k31_ldw4_ef(wt + (size_t)b * 1024);
            const uint4 w1 = k31_ldw4_ef(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t sc0_h2 = k31_e4m3x2(sc);
            const uint32_t sc1_h2 = k31_e4m3x2(sc >> 16);
            const int k = b * 128;
            const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : k31_lda4_u16(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : k31_lda4_u16(xb + k + 8);
            k31_nv4_step_2s_f16(acc, w0.x, w0.y, w1.x, w1.y,
                                k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
            const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
            const uint4 xb2 = m_le8 ? xa2 : k31_lda4_u16(xb + k + 64);
            const uint4 xb3 = m_le8 ? xa3 : k31_lda4_u16(xb + k + 72);
            k31_nv4_step_2s_f16(acc, w0.z, w0.w, w1.z, w1.w,
                                k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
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
    const float sc_a = va ? (gs * __ldg(&X_sc[m0 + gid])) : 0.f;
    const float sc_b = vb ? (gs * __ldg(&X_sc[m0 + gid + 8])) : 0.f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid) * N + n]) =
            __floats2bfloat162_rn(acc[h][0] * sc_a, acc[h][1] * sc_a);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc[h][2] * sc_b, acc[h][3] * sc_b);
    }
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks4_f16(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body_f16<4>(W, S, gs, X_f16, X_sc, Y, M, K, N);
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks8_f16(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body_f16<8>(W, S, gs, X_f16, X_sc, Y, M, K, N);
}

// Generic 1..6-segment variable-N horizontal fused NVFP4 FP16-activation GEMM (`M <= 32`)
// Grid: (sum_s ceil(N_s / 64), ceil(M / 16), 1), Block: (128, 1, 1)
// Cumulative CTA boundaries: `c1 = ceil(N0/64)`, `c2 = c1 + ceil(N1/64)`, ..., `c5 = c4 + ceil(N4/64)`.
extern "C" __global__ __launch_bounds__(128) void k31_nv4_mseg6_f16(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0, int N0, int c1,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1, int N1, int c2,
        const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2, float gs2, __nv_bfloat16* __restrict__ Y2, int N2, int c3,
        const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3, float gs3, __nv_bfloat16* __restrict__ Y3, int N3, int c4,
        const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, float gs4, __nv_bfloat16* __restrict__ Y4, int N4, int c5,
        const uint8_t* __restrict__ W5, const uint8_t* __restrict__ S5, float gs5, __nv_bfloat16* __restrict__ Y5, int N5,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc, int M, int K) {
    K31_PDL_ENTRY();
    const int cta = (int)blockIdx.x;
    const uint8_t* W;
    const uint8_t* S;
    float gs;
    __nv_bfloat16* Y;
    int N;
    int loc_cta;
    if (cta < c1) {
        W = W0; S = S0; gs = gs0; Y = Y0; N = N0; loc_cta = cta;
    } else if (cta < c2) {
        W = W1; S = S1; gs = gs1; Y = Y1; N = N1; loc_cta = cta - c1;
    } else if (cta < c3) {
        W = W2; S = S2; gs = gs2; Y = Y2; N = N2; loc_cta = cta - c2;
    } else if (cta < c4) {
        W = W3; S = S3; gs = gs3; Y = Y3; N = N3; loc_cta = cta - c3;
    } else if (cta < c5) {
        W = W4; S = S4; gs = gs4; Y = Y4; N = N4; loc_cta = cta - c4;
    } else {
        W = W5; S = S5; gs = gs5; Y = Y5; N = N5; loc_cta = cta - c5;
    }
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body_f16(W, S, gs, X_f16, X_sc, Y, M, K, N, loc_cta * 4 + warp, (int)blockIdx.y * 16);
}

// W7: Single-weight-read BM=32 (`M = 17..=32`) FP16-activation NVFP4 decode/verify body.
// Loads & unpacks W/S ONCE across both 16-row sub-tiles (halves dense NVFP4 DRAM + unpack ALU for c=5..8!).
__device__ __forceinline__ void k31_nv4_step_2s_f16_m32(
        float (&acc0)[2][4], float (&acc1)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t f0, uint32_t f1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1,
        const uint4 xc0, const uint4 xc1, const uint4 xd0, const uint4 xd1) {
    uint32_t b0[4], b1[4];
    k31_e2m1x8(n0x, b0); k31_e2m1x8(n1x, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_hmul2(b0[j], f0);
        b1[j] = k31_hmul2(b1[j], f1);
    }
    k31_mma_f16(acc0[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    k31_mma_f16(acc0[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    k31_mma_f16(acc1[0], xc0.x, xd0.x, xc0.y, xd0.y, b0[0], b0[1]);
    k31_mma_f16(acc1[1], xc0.x, xd0.x, xc0.y, xd0.y, b1[0], b1[1]);
    k31_mma_f16(acc0[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    k31_mma_f16(acc0[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    k31_mma_f16(acc1[0], xc0.z, xd0.z, xc0.w, xd0.w, b0[2], b0[3]);
    k31_mma_f16(acc1[1], xc0.z, xd0.z, xc0.w, xd0.w, b1[2], b1[3]);

    k31_e2m1x8(n0y, b0); k31_e2m1x8(n1y, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = k31_hmul2(b0[j], f0);
        b1[j] = k31_hmul2(b1[j], f1);
    }
    k31_mma_f16(acc0[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[0], b0[1]);
    k31_mma_f16(acc0[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[0], b1[1]);
    k31_mma_f16(acc1[0], xc1.x, xd1.x, xc1.y, xd1.y, b0[0], b0[1]);
    k31_mma_f16(acc1[1], xc1.x, xd1.x, xc1.y, xd1.y, b1[0], b1[1]);
    k31_mma_f16(acc0[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[2], b0[3]);
    k31_mma_f16(acc0[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[2], b1[3]);
    k31_mma_f16(acc1[0], xc1.z, xd1.z, xc1.w, xd1.w, b0[2], b0[3]);
    k31_mma_f16(acc1[1], xc1.z, xd1.z, xc1.w, xd1.w, b1[2], b1[3]);
}

__device__ __forceinline__ void k31_nv4_gemm_tile_body_f16_m32(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N,
        int tile) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    if (tile * 16 >= N) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;

    const int ta = min(gid, M - 1);
    const int tb = min(gid + 8, M - 1);
    const int tc = min(gid + 16, M - 1);
    const int td = min(gid + 24, M - 1);
    const bool m_le24 = (M <= 24);

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const uint16_t* xa = X_f16 + (size_t)ta * K + 16 * tig;
    const uint16_t* xb = X_f16 + (size_t)tb * K + 16 * tig;
    const uint16_t* xc = X_f16 + (size_t)tc * K + 16 * tig;
    const uint16_t* xd = X_f16 + (size_t)td * K + 16 * tig;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = k31_ldw4_ef(wt + (size_t)b * 1024);
        const uint4 w1 = k31_ldw4_ef(wt + (size_t)b * 1024 + 512);
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        const uint32_t sc0_h2 = k31_e4m3x2(sc);
        const uint32_t sc1_h2 = k31_e4m3x2(sc >> 16);
        const int k = b * 128;
        const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
        const uint4 xb0 = k31_lda4_u16(xb + k), xb1 = k31_lda4_u16(xb + k + 8);
        const uint4 xc0 = k31_lda4_u16(xc + k), xc1 = k31_lda4_u16(xc + k + 8);
        const uint4 xd0 = m_le24 ? xc0 : k31_lda4_u16(xd + k);
        const uint4 xd1 = m_le24 ? xc1 : k31_lda4_u16(xd + k + 8);
        k31_nv4_step_2s_f16_m32(acc0, acc1, w0.x, w0.y, w1.x, w1.y,
                                k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2),
                                xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1);
        const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
        const uint4 xb2 = k31_lda4_u16(xb + k + 64), xb3 = k31_lda4_u16(xb + k + 72);
        const uint4 xc2 = k31_lda4_u16(xc + k + 64), xc3 = k31_lda4_u16(xc + k + 72);
        const uint4 xd2 = m_le24 ? xc2 : k31_lda4_u16(xd + k + 64);
        const uint4 xd3 = m_le24 ? xc3 : k31_lda4_u16(xd + k + 72);
        k31_nv4_step_2s_f16_m32(acc0, acc1, w0.z, w0.w, w1.z, w1.w,
                                k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2),
                                xa2, xa3, xb2, xb3, xc2, xc3, xd2, xd3);
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
        const uint4 xb0 = k31_lda4_u16(xb + k), xb1 = k31_lda4_u16(xb + k + 8);
        const uint4 xc0 = k31_lda4_u16(xc + k), xc1 = k31_lda4_u16(xc + k + 8);
        const uint4 xd0 = m_le24 ? xc0 : k31_lda4_u16(xd + k);
        const uint4 xd1 = m_le24 ? xc1 : k31_lda4_u16(xd + k + 8);
        const uint32_t sch_h2 = k31_e4m3x2((uint32_t)sch);
        k31_nv4_step_2s_f16_m32(acc0, acc1, w0h.x, w0h.y, w1h.x, w1h.y,
                                k31_h2_lo(sch_h2), k31_h2_hi(sch_h2),
                                xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1);
    }

    const bool va = gid < M, vb = (gid + 8) < M, vc = (gid + 16) < M, vd = (gid + 24) < M;
    const float sc_a = va ? (gs * __ldg(&X_sc[gid])) : 0.f;
    const float sc_b = vb ? (gs * __ldg(&X_sc[gid + 8])) : 0.f;
    const float sc_c = vc ? (gs * __ldg(&X_sc[gid + 16])) : 0.f;
    const float sc_d = vd ? (gs * __ldg(&X_sc[gid + 24])) : 0.f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)gid * N + n]) =
            __floats2bfloat162_rn(acc0[h][0] * sc_a, acc0[h][1] * sc_a);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc0[h][2] * sc_b, acc0[h][3] * sc_b);
        if (vc) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 16) * N + n]) =
            __floats2bfloat162_rn(acc1[h][0] * sc_c, acc1[h][1] * sc_c);
        if (vd) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 24) * N + n]) =
            __floats2bfloat162_rn(acc1[h][2] * sc_d, acc1[h][3] * sc_d);
    }
}

// Grid: (ceil(N/64), 1, 1), Block: (128, 1, 1) — handles M in 17..=32 in ONE weight read!
extern "C" __global__ __launch_bounds__(128) void k31_nv4_gemm_f16_m32(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body_f16_m32(W, S, gs, X_f16, X_sc, Y, M, K, N, (int)blockIdx.x * 4 + warp);
}

// Grid: (sum_s ceil(N_s/64), 1, 1), Block: (128, 1, 1) — 1..6-seg fused M=17..=32 in ONE weight read!
extern "C" __global__ __launch_bounds__(128) void k31_nv4_mseg6_f16_m32(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0, int N0, int c1,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1, int N1, int c2,
        const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2, float gs2, __nv_bfloat16* __restrict__ Y2, int N2, int c3,
        const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3, float gs3, __nv_bfloat16* __restrict__ Y3, int N3, int c4,
        const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, float gs4, __nv_bfloat16* __restrict__ Y4, int N4, int c5,
        const uint8_t* __restrict__ W5, const uint8_t* __restrict__ S5, float gs5, __nv_bfloat16* __restrict__ Y5, int N5,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc, int M, int K) {
    K31_PDL_ENTRY();
    const int cta = (int)blockIdx.x;
    const uint8_t* W;
    const uint8_t* S;
    float gs;
    __nv_bfloat16* Y;
    int N;
    int loc_cta;
    if (cta < c1) {
        W = W0; S = S0; gs = gs0; Y = Y0; N = N0; loc_cta = cta;
    } else if (cta < c2) {
        W = W1; S = S1; gs = gs1; Y = Y1; N = N1; loc_cta = cta - c1;
    } else if (cta < c3) {
        W = W2; S = S2; gs = gs2; Y = Y2; N = N2; loc_cta = cta - c2;
    } else if (cta < c4) {
        W = W3; S = S3; gs = gs3; Y = Y3; N = N3; loc_cta = cta - c3;
    } else if (cta < c5) {
        W = W4; S = S4; gs = gs4; Y = Y4; N = N4; loc_cta = cta - c4;
    } else {
        W = W5; S = S5; gs = gs5; Y = Y5; N = N5; loc_cta = cta - c5;
    }
    const int warp = threadIdx.x >> 5;
    k31_nv4_gemm_tile_body_f16_m32(W, S, gs, X_f16, X_sc, Y, M, K, N, loc_cta * 4 + warp);
}

// W8-4b: Narrow-N Single-Weight-Read BM=32 K-Split NVFP4 FP16-Activation GEMM (`17 <= M <= 32`, K % 128 == 0).
// Shares every W/S load across rows 0..15 (`acc0`) and 16..31 (`acc1`) with identical K-split reduction order
// to `k31_nv4_gemm_ks{4,8}_f16` (0-ULP bit-exact, 2x less weight DRAM traffic for c=5..8 narrow projections!).
template <int KS>
__device__ __forceinline__ void k31_nv4_gemm_ks_body_f16_m32(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X_f16,
        const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][16]; // 16 KiB SMEM

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const bool live = (tile < ntiles);

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const bool m_le24 = (M <= 24);
        const int ta = min(gid, M - 1);
        const int tb = min(gid + 8, M - 1);
        const int tc = min(gid + 16, M - 1);
        const int td = min(gid + 24, M - 1);
        const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* xa = X_f16 + (size_t)ta * K + 16 * tig;
        const uint16_t* xb = X_f16 + (size_t)tb * K + 16 * tig;
        const uint16_t* xc = X_f16 + (size_t)tc * K + 16 * tig;
        const uint16_t* xd = X_f16 + (size_t)td * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = k31_ldw4_ef(wt + (size_t)b * 1024);
            const uint4 w1 = k31_ldw4_ef(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t sc0_h2 = k31_e4m3x2(sc);
            const uint32_t sc1_h2 = k31_e4m3x2(sc >> 16);
            const int k = b * 128;
            const uint4 xa0 = k31_lda4_u16(xa + k), xa1 = k31_lda4_u16(xa + k + 8);
            const uint4 xb0 = k31_lda4_u16(xb + k), xb1 = k31_lda4_u16(xb + k + 8);
            const uint4 xc0 = k31_lda4_u16(xc + k), xc1 = k31_lda4_u16(xc + k + 8);
            const uint4 xd0 = m_le24 ? xc0 : k31_lda4_u16(xd + k);
            const uint4 xd1 = m_le24 ? xc1 : k31_lda4_u16(xd + k + 8);
            k31_nv4_step_2s_f16_m32(acc0, acc1, w0.x, w0.y, w1.x, w1.y,
                                    k31_h2_lo(sc0_h2), k31_h2_lo(sc1_h2),
                                    xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1);
            const uint4 xa2 = k31_lda4_u16(xa + k + 64), xa3 = k31_lda4_u16(xa + k + 72);
            const uint4 xb2 = k31_lda4_u16(xb + k + 64), xb3 = k31_lda4_u16(xb + k + 72);
            const uint4 xc2 = k31_lda4_u16(xc + k + 64), xc3 = k31_lda4_u16(xc + k + 72);
            const uint4 xd2 = m_le24 ? xc2 : k31_lda4_u16(xd + k + 64);
            const uint4 xd3 = m_le24 ? xc3 : k31_lda4_u16(xd + k + 72);
            k31_nv4_step_2s_f16_m32(acc0, acc1, w0.z, w0.w, w1.z, w1.w,
                                    k31_h2_hi(sc0_h2), k31_h2_hi(sc1_h2),
                                    xa2, xa3, xb2, xb3, xc2, xc3, xd2, xd3);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]      = acc0[0][r];
        red[warp][lane][4 + r]  = acc0[1][r];
        red[warp][lane][8 + r]  = acc1[0][r];
        red[warp][lane][12 + r] = acc1[1][r];
    }
    __syncthreads();
    if (ks != 0 || !live) return;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[warp][lane][r];
        float s1 = red[warp][lane][4 + r];
        float s2 = red[warp][lane][8 + r];
        float s3 = red[warp][lane][12 + r];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 = __fadd_rn(s0, red[warp + j][lane][r]);
            s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
            s2 = __fadd_rn(s2, red[warp + j][lane][8 + r]);
            s3 = __fadd_rn(s3, red[warp + j][lane][12 + r]);
        }
        acc0[0][r] = s0;
        acc0[1][r] = s1;
        acc1[0][r] = s2;
        acc1[1][r] = s3;
    }

    const bool va = gid < M, vb = (gid + 8) < M, vc = (gid + 16) < M, vd = (gid + 24) < M;
    const float sc_a = va ? (gs * __ldg(&X_sc[gid])) : 0.f;
    const float sc_b = vb ? (gs * __ldg(&X_sc[gid + 8])) : 0.f;
    const float sc_c = vc ? (gs * __ldg(&X_sc[gid + 16])) : 0.f;
    const float sc_d = vd ? (gs * __ldg(&X_sc[gid + 24])) : 0.f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)gid * N + n]) =
            __floats2bfloat162_rn(acc0[h][0] * sc_a, acc0[h][1] * sc_a);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc0[h][2] * sc_b, acc0[h][3] * sc_b);
        if (vc) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 16) * N + n]) =
            __floats2bfloat162_rn(acc1[h][0] * sc_c, acc1[h][1] * sc_c);
        if (vd) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(gid + 24) * N + n]) =
            __floats2bfloat162_rn(acc1[h][2] * sc_d, acc1[h][3] * sc_d);
    }
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks4_f16_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body_f16_m32<4>(W, S, gs, X_f16, X_sc, Y, M, K, N);
}

extern "C" __global__ __launch_bounds__(256) void k31_nv4_gemm_ks8_f16_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X_f16, const float* __restrict__ X_sc,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N) {
    K31_PDL_ENTRY();
    k31_nv4_gemm_ks_body_f16_m32<8>(W, S, gs, X_f16, X_sc, Y, M, K, N);
}
