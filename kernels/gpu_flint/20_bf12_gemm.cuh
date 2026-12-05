// gpu_flint/20_bf12_gemm.cuh — Lossless 0-ULP `Bf12B32` (& raw B32 `Bf16`) Blackwell Tensor-Core GEMMs & MoE:
//   - Serves Stock `RecursiveSI/flint-v1.1` (79.6 GB BF16 -> 59.7 GB lossless `bf12` on GPU, exact 0.0 ULP!)
//   - Intra-CTA Split-K (`KS=1, 4`) for narrow-N / wide-K decode & verify (`M <= 16`)
//   - `BM=64` M-major wide prefill (`4x` unpacked BF16 fragment reuse across 64 tokens!)
//   - Unified grouped-tile lossless `bf12` MoE (`flint_bf12_moe_gu`, `flint_bf12_moe_dn`)
//   - Raw B32 `Bf16` companion kernels (`flint_bf16_b32_*`) for `--flint-stock-weights bf16` 0-ULP verification
//   - Zero `.local` stack frames, 100% PDL (`griddepcontrol.wait`).
#pragma once

__device__ __forceinline__ void fl_bf12_store(
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int out_mode, int m0, int tile, int gid, int tig,
        const float (&a0)[4], const float (&a1)[4]) {
    const int ra = m0 + gid, rb = m0 + gid + 8;
    const bool va = (ra < M), vb = (rb < M);
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    if (out_mode == 0) {
        if (va) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n0]) = __floats2bfloat162_rn(a0[0], a0[1]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n1]) = __floats2bfloat162_rn(a1[0], a1[1]);
        }
        if (vb) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n0]) = __floats2bfloat162_rn(a0[2], a0[3]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n1]) = __floats2bfloat162_rn(a1[2], a1[3]);
        }
    } else if (out_mode == 1) {
        if (va) {
            if (n0 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]) = make_float2(a0[0], a0[1]);
            if (n1 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]) = make_float2(a1[0], a1[1]);
        }
        if (vb) {
            if (n0 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]) = make_float2(a0[2], a0[3]);
            if (n1 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]) = make_float2(a1[2], a1[3]);
        }
    } else {
        if (va) {
            if (n0 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]) = make_float2(p.x + a0[0], p.y + a0[1]);
            }
            if (n1 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]) = make_float2(p.x + a1[0], p.y + a1[1]);
            }
        }
        if (vb) {
            if (n0 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]) = make_float2(p.x + a0[2], p.y + a0[3]);
            }
            if (n1 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]) = make_float2(p.x + a1[2], p.y + a1[3]);
            }
        }
    }
}

// =============================================================================
// 1. Lossless BF12 B32 Dense GEMM (M <= 16 via grid.y = ceil(M/16), Split-K `KS in {1, 4}`)
//    NOTE: `KS == 1` sums `g = 0..G-1` sequentially; use `KS == 1` everywhere batch-invariance vs wide
//    prefill (`g = 0..G-1`) is checked, or `KS == 4` (fixed halving/ascending warp sum) for both M=1 and M<=16!
// =============================================================================
template <int KS>
__device__ __forceinline__ void fl_bf12_gemm_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m0 = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint4 b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        }
    }

    if constexpr (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]     = acc0[r];
            red[warp][lane][4 + r] = acc1[r];
        }
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r];
            float s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) {
                s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
            }
            acc0[r] = s0;
            acc1[r] = s1;
        }
    }
    if (!live) return;
    fl_bf12_store(out_bf16, out_f32, M, N, out_mode, m0, tile, gid, tig, acc0, acc1);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_gemm_ks1(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_bf12_gemm_body<1>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_gemm_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_bf12_gemm_body<4>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_gemm_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_bf12_gemm_body<8>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

// Wide prefill Lossless BF12 (`BM=64`, M-major grid `(ceil(M/64), ceil(ntiles/4), 1)`, 4 warps, 4x weight reuse).
extern "C" __global__ __launch_bounds__(128) void flint_bf12_gemm_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc0[mi][0] = 0.f; acc0[mi][1] = 0.f; acc0[mi][2] = 0.f; acc0[mi][3] = 0.f;
        acc1[mi][0] = 0.f; acc1[mi][1] = 0.f; acc1[mi][2] = 0.f; acc1[mi][3] = 0.f;
    }

    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
        uint4 b0, b1;
        if (__builtin_expect(e0 == e1, 1)) {
            b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
        } else {
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint4 a = fl_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                const uint4 b = fl_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                fl_bf_group(acc0[mi], a, b, b0);
                fl_bf_group(acc1[mi], a, b, b1);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (m0 + mi * 16 < M) {
            fl_bf12_store(out_bf16, out_f32, M, N, out_mode, m0 + mi * 16, tile, gid, tig, acc0[mi], acc1[mi]);
        }
    }
}

// =============================================================================
// 2. Lossless BF12 B32 Fused Gate|Up SwiGLU (dense MLPs L0-1 & shared experts L2-48)
//    Outputs BF16 `Din[M, NI]` directly for `flint_bf12_gemm_*`.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_bf12_gu_swiglu(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int m0 = blockIdx.y * 16;
    if (tile >= ntiles || m0 >= M) return;

    const int G = K >> 5;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (__builtin_expect(e0 == e1, 1)) {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = fl_ldw4(bg + lane * 16);
            const uint2 en = fl_ldw2(bg + 512 + lane * 8);
            const uint4 a  = fl_lda4_u16(xa + g * 32);
            const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
            const uint4 b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            const uint4 b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
            fl_bf_group(acc0, a, b, b0);
            fl_bf_group(acc1, a, b, b1);
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = fl_ldw4(bg + lane * 16);
            const uint2 en = fl_ldw2(bg + 512 + lane * 8);
            const uint4 a  = fl_lda4_u16(xa + g * 32);
            const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            fl_bf_group(acc0, a, b, b0);
            fl_bf_group(acc1, a, b, b1);
        }
    }

    const int i = tile * 8 + 2 * tig;
    if (m0 + gid < M) {
        *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
    }
    if (m0 + gid + 8 < M) {
        *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
    }
}

template <int KS>
__device__ __forceinline__ void fl_bf12_gu_swiglu_ks_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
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

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint4 b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0[r];
        red[warp][lane][4 + r] = acc1[r];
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
        acc0[r] = s0;
        acc1[r] = s1;
    }

    const int i = tile * 8 + 2 * tig;
    if (m0 + gid < M) {
        *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
    }
    if (m0 + gid + 8 < M) {
        *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
    }
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_gu_swiglu_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    fl_bf12_gu_swiglu_ks_body<4>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_gu_swiglu_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    fl_bf12_gu_swiglu_ks_body<8>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(128) void flint_bf12_gu_swiglu_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc0[mi][0] = 0.f; acc0[mi][1] = 0.f; acc0[mi][2] = 0.f; acc0[mi][3] = 0.f;
        acc1[mi][0] = 0.f; acc1[mi][1] = 0.f; acc1[mi][2] = 0.f; acc1[mi][3] = 0.f;
    }

    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
        uint4 b0, b1;
        if (__builtin_expect(e0 == e1, 1)) {
            b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
        } else {
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint4 a = fl_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                const uint4 b = fl_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                fl_bf_group(acc0[mi], a, b, b0);
                fl_bf_group(acc1[mi], a, b, b1);
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        if (ra < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)ra * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[mi][0], acc1[mi][0]), fl_silu_mul(acc0[mi][1], acc1[mi][1]));
        if (rb < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)rb * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[mi][2], acc1[mi][2]), fl_silu_mul(acc0[mi][3], acc1[mi][3]));
    }
}

// =============================================================================
// 3. Lossless BF12 B32 Routed MoE Experts — Unified Grouped-Tile Schedule
//    Contiguous stacked `W12[E_local, ntiles, G, 768]`, `esc_off[E_local * ntiles + 1]`,
//    `esc_kv[total_escapes]`, `ebs[E_local]`.
// =============================================================================
template <bool GU, int WARPS>
__device__ __forceinline__ void fl_bf12_moe_tiles_body(
        const uint8_t* __restrict__ W12,
        const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv,
        const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din,
        float* __restrict__ Yf,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        int K, int N) {
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid];
    const int p0 = tile_off[tid];
    const int cnt = tile_cnt[tid];

    const int ntiles = N >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= ntiles) return;

    const int G = K >> 5;
    const int global_tile = e * ntiles + tile;
    const int e0 = __ldg(esc_off + global_tile), e1 = __ldg(esc_off + global_tile + 1);
    const uint32_t eb_m1 = __ldg(ebs + e) - 1u;
    const uint8_t* wt = W12 + (size_t)global_tile * G * 768;

    const bool cnt_le8 = (cnt <= 8);
    const int pa = p0 + min(gid, cnt - 1);
    const int pb = p0 + min(gid + 8, cnt - 1);
    const int ra = GU ? sorted_tok[pa] : pa;
    const int rb = GU ? sorted_tok[pb] : pb;
    const uint16_t* xa = X + (size_t)ra * K + 8 * tig;
    const uint16_t* xb = X + (size_t)rb * K + 8 * tig;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (__builtin_expect(e0 == e1, 1)) {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = fl_ldw4(bg + lane * 16);
            const uint2 en = fl_ldw2(bg + 512 + lane * 8);
            const uint4 a  = fl_lda4_u16(xa + g * 32);
            const uint4 b  = cnt_le8 ? a : fl_lda4_u16(xb + g * 32);
            const uint4 b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            const uint4 b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
            fl_bf_group(acc0, a, b, b0);
            fl_bf_group(acc1, a, b, b1);
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = fl_ldw4(bg + lane * 16);
            const uint2 en = fl_ldw2(bg + 512 + lane * 8);
            const uint4 a  = fl_lda4_u16(xa + g * 32);
            const uint4 b  = cnt_le8 ? a : fl_lda4_u16(xb + g * 32);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            fl_bf_group(acc0, a, b, b0);
            fl_bf_group(acc1, a, b, b1);
        }
    }

    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
    } else {
        const int n0 = 16 * tile + 2 * tig;
        const int n1 = n0 + 8;
        if (va) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n0]) = make_float2(acc0[0], acc0[1]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n1]) = make_float2(acc1[0], acc1[1]);
        }
        if (vb) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n0]) = make_float2(acc0[2], acc0[3]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n1]) = make_float2(acc1[2], acc1[3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void flint_bf12_moe_gu(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf12_moe_tiles_body<true, 4>(W12, esc_off, esc_kv, ebs, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(128) void flint_bf12_moe_dn(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf12_moe_tiles_body<false, 4>(W12, esc_off, esc_kv, ebs, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

template <bool GU, int KS>
__device__ __forceinline__ void fl_bf12_moe_tiles_ks_body(
        const uint8_t* __restrict__ W12,
        const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv,
        const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din,
        float* __restrict__ Yf,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        int K, int N) {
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

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int global_tile = e * ntiles + tile;
        const int e0 = __ldg(esc_off + global_tile), e1 = __ldg(esc_off + global_tile + 1);
        const uint32_t eb_m1 = __ldg(ebs + e) - 1u;
        const uint8_t* wt = W12 + (size_t)global_tile * G * 768;

        const bool cnt_le8 = (cnt <= 8);
        const int pa = p0 + min(gid, cnt - 1);
        const int pb = p0 + min(gid + 8, cnt - 1);
        const int ra = GU ? sorted_tok[pa] : pa;
        const int rb = GU ? sorted_tok[pb] : pb;
        const uint16_t* xa = X + (size_t)ra * K + 8 * tig;
        const uint16_t* xb = X + (size_t)rb * K + 8 * tig;

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = cnt_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint4 b0 = fl_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = fl_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = fl_ldw4(bg + lane * 16);
                const uint2 en = fl_ldw2(bg + 512 + lane * 8);
                const uint4 a  = fl_lda4_u16(xa + g * 32);
                const uint4 b  = cnt_le8 ? a : fl_lda4_u16(xb + g * 32);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = fl_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = fl_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                fl_bf_group(acc0, a, b, b0);
                fl_bf_group(acc1, a, b, b1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0[r];
        red[warp][lane][4 + r] = acc1[r];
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
        acc0[r] = s0;
        acc1[r] = s1;
    }

    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
    } else {
        const int n0 = 16 * tile + 2 * tig;
        const int n1 = n0 + 8;
        if (va) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n0]) = make_float2(acc0[0], acc0[1]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n1]) = make_float2(acc1[0], acc1[1]);
        }
        if (vb) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n0]) = make_float2(acc0[2], acc0[3]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n1]) = make_float2(acc1[2], acc1[3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_moe_gu_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf12_moe_tiles_ks_body<true, 4>(W12, esc_off, esc_kv, ebs, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf12_moe_dn_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, const uint32_t* __restrict__ ebs,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf12_moe_tiles_ks_body<false, 4>(W12, esc_off, esc_kv, ebs, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

// =============================================================================
// 4. Raw B32 BF16 Dense & MoE Kernels (`--flint-stock-weights bf16` 0-ULP reference path)
//    B32 tile layout: `[ntiles][K/32][2 halves][32 lanes * 8 bf16 = 512 B] = 1024 B / (16x32) tile`.
// =============================================================================
template <int KS>
__device__ __forceinline__ void fl_bf16_b32_gemm_body(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m0 = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint8_t* wt = W16 + (size_t)tile * G * 1024;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 1024;
            const uint4 b0 = fl_ldw4(bg + lane * 16);
            const uint4 b1 = fl_ldw4(bg + 512 + lane * 16);
            const uint4 a  = fl_lda4_u16(xa + g * 32);
            const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
            fl_bf_group(acc0, a, b, b0);
            fl_bf_group(acc1, a, b, b1);
        }
    }
    if constexpr (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]     = acc0[r];
            red[warp][lane][4 + r] = acc1[r];
        }
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r];
            float s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) {
                s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
            }
            acc0[r] = s0;
            acc1[r] = s1;
        }
    }
    if (!live) return;
    fl_bf12_store(out_bf16, out_f32, M, N, out_mode, m0, tile, gid, tig, acc0, acc1);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf16_b32_gemm(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_bf16_b32_gemm_body<1>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf16_b32_gemm_ks4(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    FLINT_PDL_ENTRY();
    fl_bf16_b32_gemm_body<4>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256) void flint_bf16_b32_gu_swiglu(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    FLINT_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int m0 = blockIdx.y * 16;
    if (tile >= ntiles || m0 >= M) return;

    const int G = K >> 5;
    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const uint8_t* wt = W16 + (size_t)tile * G * 1024;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 1024;
        const uint4 b0 = fl_ldw4(bg + lane * 16);
        const uint4 b1 = fl_ldw4(bg + 512 + lane * 16);
        const uint4 a  = fl_lda4_u16(xa + g * 32);
        const uint4 b  = m_le8 ? a : fl_lda4_u16(xb + g * 32);
        fl_bf_group(acc0, a, b, b0);
        fl_bf_group(acc1, a, b, b1);
    }
    const int i = tile * 8 + 2 * tig;
    if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
    if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
        fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
}

template <bool GU>
__device__ __forceinline__ void fl_bf16_b32_moe_body(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid], p0 = tile_off[tid], cnt = tile_cnt[tid];
    const int ntiles = N >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile >= ntiles) return;

    const int G = K >> 5;
    const uint8_t* wt = W16 + (size_t)(e * ntiles + tile) * G * 1024;
    const bool cnt_le8 = (cnt <= 8);
    const int pa = p0 + min(gid, cnt - 1), pb = p0 + min(gid + 8, cnt - 1);
    const int ra = GU ? sorted_tok[pa] : pa, rb = GU ? sorted_tok[pb] : pb;
    const uint16_t* xa = X + (size_t)ra * K + 8 * tig;
    const uint16_t* xb = X + (size_t)rb * K + 8 * tig;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 1024;
        const uint4 b0 = fl_ldw4(bg + lane * 16);
        const uint4 b1 = fl_ldw4(bg + 512 + lane * 16);
        const uint4 a  = fl_lda4_u16(xa + g * 32);
        const uint4 b  = cnt_le8 ? a : fl_lda4_u16(xb + g * 32);
        fl_bf_group(acc0, a, b, b0);
        fl_bf_group(acc1, a, b, b1);
    }
    const bool va = gid < cnt, vb = (gid + 8) < cnt;
    if constexpr (GU) {
        const int NI = N >> 1, i = 8 * tile + 2 * tig;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[0], acc1[0]), fl_silu_mul(acc0[1], acc1[1]));
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            fl_silu_mul(acc0[2], acc1[2]), fl_silu_mul(acc0[3], acc1[3]));
    } else {
        const int n0 = 16 * tile + 2 * tig, n1 = n0 + 8;
        if (va) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n0]) = make_float2(acc0[0], acc0[1]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n1]) = make_float2(acc1[0], acc1[1]);
        }
        if (vb) {
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n0]) = make_float2(acc0[2], acc0[3]);
            *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n1]) = make_float2(acc1[2], acc1[3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void flint_bf16_b32_moe_gu(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf16_b32_moe_body<true>(W16, X, Din, nullptr, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}

extern "C" __global__ __launch_bounds__(128) void flint_bf16_b32_moe_dn(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles, int K, int N) {
    FLINT_PDL_ENTRY();
    fl_bf16_b32_moe_body<false>(W16, Din, nullptr, Yf, sorted_tok, tile_e, tile_off, tile_cnt, total_tiles, K, N);
}
