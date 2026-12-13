// =============================================================================
// kernels/gpu_minicpm5/20_dense_gemm.cuh — Blackwell `sm_121a` Dense GEMM Suite
// for `MiniCPM5-15B-A2.5B` + `MiniCPM5-DotH-DWarp-v1`:
//   1. Hardware FP8 E4M3 B32 W8A16 (`cvt.rn.f16x2.e4m3x2` + `m16n8k16` BF16 TC,
//      0-ULP exact E4M3->BF16 conversion, per-row FP32 scale) — DEFAULT target dense!
//   2. Lossless BF12 B32 (0-ULP exact match to `crate::bf12::b32_pack_bf12`)
//   3. Exact BF16 B32 (`b32_pack_bf16` — 1 KB per 16x32 tile) — `lm_head` & parity
//   4. 4/6-MSE NVFP4 B32 (288 B per 16x32 tile, coalesced) — DEFAULT DWarp-v1 + draft `lm_head`!
//
// All decode/verify kernels support `M = 1..64` via `blockIdx.y` (`mb = blockIdx.y * 16`)
// or `blockIdx.z` in cross-CTA Split-K (`dec_sk` with coherent L2 last-CTA finish).
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`), fixed K order!
// =============================================================================
#pragma once

__device__ __forceinline__ uint4 mc5_lda4(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void mc5_bf_group(
    float (&acc)[4], const uint4 xa, const uint4 xb, const uint4 w
) {
    mc5_mma_bf16(acc, xa.x, xb.x, xa.y, xb.y, w.x, w.y);
    mc5_mma_bf16(acc, xa.z, xb.z, xa.w, xb.w, w.z, w.w);
}

// 0-ULP exact E4M3x2 -> F16x2 (hardware) -> BF16x2 (every finite E4M3 is exact in BF16!).
__device__ __forceinline__ uint32_t mc5_e4m3x2_to_bf16x2(uint16_t pair) {
    const uint32_t h2 = mc5_e4m3x2_to_f16x2(pair);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint4 mc5_e4m3x8_to_bf16x8(uint32_t lo4, uint32_t hi4) {
    uint4 o;
    o.x = mc5_e4m3x2_to_bf16x2((uint16_t)(lo4 & 0xFFFFu));
    o.y = mc5_e4m3x2_to_bf16x2((uint16_t)(lo4 >> 16));
    o.z = mc5_e4m3x2_to_bf16x2((uint16_t)(hi4 & 0xFFFFu));
    o.w = mc5_e4m3x2_to_bf16x2((uint16_t)(hi4 >> 16));
    return o;
}

// ---- Shared Dense Store Epilogue --------------------------------------------
// `out_mode`: 0 = store F32, 1 = store BF16, 2 = add-accumulate into F32 (`Y += acc`).
__device__ __forceinline__ void mc5_dense_store_pair(
    void* __restrict__ Y_raw, int out_mode, int ldy, int M, int N_valid,
    int mb, int n0, int gid, const float (&a0)[4], const float (&a1)[4]
) {
    const int n1 = n0 + 8;
    const int ra = mb + gid, rb = mb + gid + 8;
    const bool aligned2 = ((ldy & 1) == 0);
    if (out_mode == 0) {
        float* Y = reinterpret_cast<float*>(Y_raw);
        if (ra < M) {
            if (n0 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<float2*>(&Y[(size_t)ra * ldy + n0]) = make_float2(a0[0], a0[1]);
                else { Y[(size_t)ra * ldy + n0] = a0[0]; Y[(size_t)ra * ldy + n0 + 1] = a0[1]; }
            } else if (n0 < N_valid) Y[(size_t)ra * ldy + n0] = a0[0];
            if (n1 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<float2*>(&Y[(size_t)ra * ldy + n1]) = make_float2(a1[0], a1[1]);
                else { Y[(size_t)ra * ldy + n1] = a1[0]; Y[(size_t)ra * ldy + n1 + 1] = a1[1]; }
            } else if (n1 < N_valid) Y[(size_t)ra * ldy + n1] = a1[0];
        }
        if (rb < M) {
            if (n0 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<float2*>(&Y[(size_t)rb * ldy + n0]) = make_float2(a0[2], a0[3]);
                else { Y[(size_t)rb * ldy + n0] = a0[2]; Y[(size_t)rb * ldy + n0 + 1] = a0[3]; }
            } else if (n0 < N_valid) Y[(size_t)rb * ldy + n0] = a0[2];
            if (n1 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<float2*>(&Y[(size_t)rb * ldy + n1]) = make_float2(a1[2], a1[3]);
                else { Y[(size_t)rb * ldy + n1] = a1[2]; Y[(size_t)rb * ldy + n1 + 1] = a1[3]; }
            } else if (n1 < N_valid) Y[(size_t)rb * ldy + n1] = a1[2];
        }
    } else if (out_mode == 1) {
        uint16_t* Y = reinterpret_cast<uint16_t*>(Y_raw);
        auto pack2 = [](float x, float y) -> uint32_t {
            const __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
            return *reinterpret_cast<const uint32_t*>(&p);
        };
        auto pack1 = [](float x) -> uint16_t {
            const __nv_bfloat16 b = __float2bfloat16_rn(x);
            return *reinterpret_cast<const uint16_t*>(&b);
        };
        if (ra < M) {
            if (n0 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)ra * ldy + n0]) = pack2(a0[0], a0[1]);
                else { Y[(size_t)ra * ldy + n0] = pack1(a0[0]); Y[(size_t)ra * ldy + n0 + 1] = pack1(a0[1]); }
            } else if (n0 < N_valid) Y[(size_t)ra * ldy + n0] = pack1(a0[0]);
            if (n1 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)ra * ldy + n1]) = pack2(a1[0], a1[1]);
                else { Y[(size_t)ra * ldy + n1] = pack1(a1[0]); Y[(size_t)ra * ldy + n1 + 1] = pack1(a1[1]); }
            } else if (n1 < N_valid) Y[(size_t)ra * ldy + n1] = pack1(a1[0]);
        }
        if (rb < M) {
            if (n0 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)rb * ldy + n0]) = pack2(a0[2], a0[3]);
                else { Y[(size_t)rb * ldy + n0] = pack1(a0[2]); Y[(size_t)rb * ldy + n0 + 1] = pack1(a0[3]); }
            } else if (n0 < N_valid) Y[(size_t)rb * ldy + n0] = pack1(a0[2]);
            if (n1 + 1 < N_valid) {
                if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)rb * ldy + n1]) = pack2(a1[2], a1[3]);
                else { Y[(size_t)rb * ldy + n1] = pack1(a1[2]); Y[(size_t)rb * ldy + n1 + 1] = pack1(a1[3]); }
            } else if (n1 < N_valid) Y[(size_t)rb * ldy + n1] = pack1(a1[2]);
        }
    } else {
        float* Y = reinterpret_cast<float*>(Y_raw);
        if (ra < M) {
            if (n0 < N_valid)     Y[(size_t)ra * ldy + n0]     = __fadd_rn(Y[(size_t)ra * ldy + n0],     a0[0]);
            if (n0 + 1 < N_valid) Y[(size_t)ra * ldy + n0 + 1] = __fadd_rn(Y[(size_t)ra * ldy + n0 + 1], a0[1]);
            if (n1 < N_valid)     Y[(size_t)ra * ldy + n1]     = __fadd_rn(Y[(size_t)ra * ldy + n1],     a1[0]);
            if (n1 + 1 < N_valid) Y[(size_t)ra * ldy + n1 + 1] = __fadd_rn(Y[(size_t)ra * ldy + n1 + 1], a1[1]);
        }
        if (rb < M) {
            if (n0 < N_valid)     Y[(size_t)rb * ldy + n0]     = __fadd_rn(Y[(size_t)rb * ldy + n0],     a0[2]);
            if (n0 + 1 < N_valid) Y[(size_t)rb * ldy + n0 + 1] = __fadd_rn(Y[(size_t)rb * ldy + n0 + 1], a0[3]);
            if (n1 < N_valid)     Y[(size_t)rb * ldy + n1]     = __fadd_rn(Y[(size_t)rb * ldy + n1],     a1[2]);
            if (n1 + 1 < N_valid) Y[(size_t)rb * ldy + n1 + 1] = __fadd_rn(Y[(size_t)rb * ldy + n1 + 1], a1[3]);
        }
    }
}

__device__ __forceinline__ void mc5_apply_row_scale(
    const float* __restrict__ Sc, int n0, int N_valid, float (&a0)[4], float (&a1)[4]
) {
    const float s0x = (n0     < N_valid) ? __ldg(Sc + n0)     : 0.0f;
    const float s0y = (n0 + 1 < N_valid) ? __ldg(Sc + n0 + 1) : 0.0f;
    const float s1x = (n0 + 8 < N_valid) ? __ldg(Sc + n0 + 8) : 0.0f;
    const float s1y = (n0 + 9 < N_valid) ? __ldg(Sc + n0 + 9) : 0.0f;
    a0[0] = __fmul_rn(a0[0], s0x);
    a0[1] = __fmul_rn(a0[1], s0y);
    a0[2] = __fmul_rn(a0[2], s0x);
    a0[3] = __fmul_rn(a0[3], s0y);
    a1[0] = __fmul_rn(a1[0], s1x);
    a1[1] = __fmul_rn(a1[1], s1y);
    a1[2] = __fmul_rn(a1[2], s1x);
    a1[3] = __fmul_rn(a1[3], s1y);
}

// Coherent L2 Last-CTA Deterministic Split-K Finish (0-ULP fixed order, stateless CUDA Graph replay!).
__device__ __forceinline__ void mc5_dense_sk_finish(
    float* __restrict__ partial,
    unsigned int* __restrict__ sk_done,
    const float* __restrict__ scale_opt,
    void* __restrict__ Y,
    int ldy, int M, int N_valid, int mb, int tile, int sk_tile, int s, int sk, int out_mode,
    int lane, const float (&s0)[4], const float (&s1)[4]
) {
    float* dst = partial + ((size_t)sk_tile * sk + s) * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        mc5_st_cg_f32(&dst[r],     s0[r]);
        mc5_st_cg_f32(&dst[4 + r], s1[r]);
    }
    __syncwarp();
    __threadfence();

    int is_last = 0;
    if (lane == 0) {
        const unsigned int prev = atomicAdd(&sk_done[sk_tile], 1u);
        if (prev + 1u == (unsigned int)sk) {
            atomicExch(&sk_done[sk_tile], 0u);
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (!is_last) return;

    __threadfence();
    const int gid = lane >> 2, tig = lane & 3;
    const float* base = partial + (size_t)sk_tile * sk * 256 + lane * 8;
    float a0[4], a1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        a0[r] = mc5_ld_cg_f32(&base[r]);
        a1[r] = mc5_ld_cg_f32(&base[4 + r]);
    }
    for (int sp = 1; sp < sk; ++sp) {
        const float* p = base + (size_t)sp * 256;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            a0[r] = __fadd_rn(a0[r], mc5_ld_cg_f32(&p[r]));
            a1[r] = __fadd_rn(a1[r], mc5_ld_cg_f32(&p[4 + r]));
        }
    }
    const int n0 = tile * 16 + 2 * tig;
    if (scale_opt != nullptr) {
        mc5_apply_row_scale(scale_opt, n0, N_valid, a0, a1);
    }
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mb, n0, gid, a0, a1);
}

// =============================================================================
// 1. Hardware FP8 E4M3 B32 W8A16 Dense GEMM (512 B per 16x32 tile + row_scale[N])
// =============================================================================
template <int KS>
__device__ __forceinline__ void mc5_fp8_b32_dec_body(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int mb = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (mb < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint8_t* wt = W8 + (size_t)tile * G * 512;

        if (g0 < g1) {
            uint4 w_cur = mc5_ldw4(wt + (size_t)g0 * 512 + lane * 16);
            for (int g = g0; g < g1; ++g) {
                uint4 w_nxt;
                if (g + 1 < g1) {
                    w_nxt = mc5_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
                }
                const uint4 a = mc5_lda4(xa + g * 32);
                const uint4 b = mc5_lda4(xb + g * 32);
                const uint4 b0 = mc5_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
                const uint4 b1 = mc5_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
                mc5_bf_group(acc0, a, b, b0);
                mc5_bf_group(acc1, a, b, b1);
                w_cur = w_nxt;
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

    const int n0 = tile * 16 + 2 * tig;
    mc5_apply_row_scale(Sc, n0, N_valid, acc0, acc1);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mb, n0, gid, acc0, acc1);
}

#define MC5_FP8_DEC(KS) \
extern "C" __global__ void __launch_bounds__(256) mc5_fp8_b32_dec_ks##KS( \
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc, \
    const uint16_t* __restrict__ X, void* __restrict__ Y, \
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode \
) { \
    MC5_PDL_ENTRY(); \
    mc5_fp8_b32_dec_body<KS>(W8, Sc, X, Y, ldy, M, K, ntiles, N_valid, out_mode); \
}
MC5_FP8_DEC(1)
MC5_FP8_DEC(2)
MC5_FP8_DEC(4)
MC5_FP8_DEC(8)
#undef MC5_FP8_DEC

// Cross-CTA Split-K FP8 E4M3 B32 Decode/Verify: Grid (ntiles, sk, ceil(M/16)), Block 256.
extern "C" __global__ void __launch_bounds__(256) mc5_fp8_b32_dec_sk(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint16_t* __restrict__ X, float* __restrict__ partial,
    unsigned int* __restrict__ sk_done, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int sk, int out_mode
) {
    MC5_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int tile = blockIdx.x;
    const int s = blockIdx.y;
    const int mt = blockIdx.z;
    const int mb = mt * 16;
    if (tile >= ntiles || s >= sk || mb >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;

    const int G = K >> 5;
    const int total_parts = sk * 8;
    const int part = s * 8 + warp;
    const int g0 = (part * G) / total_parts;
    const int g1 = ((part + 1) * G) / total_parts;
    const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const uint8_t* wt = W8 + (size_t)tile * G * 512;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (g0 < g1) {
        uint4 w_cur = mc5_ldw4(wt + (size_t)g0 * 512 + lane * 16);
        for (int g = g0; g < g1; ++g) {
            uint4 w_nxt;
            if (g + 1 < g1) w_nxt = mc5_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
            const uint4 a = mc5_lda4(xa + g * 32);
            const uint4 b = mc5_lda4(xb + g * 32);
            const uint4 b0 = mc5_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
            const uint4 b1 = mc5_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
            mc5_bf_group(acc0, a, b, b0);
            mc5_bf_group(acc1, a, b, b1);
            w_cur = w_nxt;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0[r];
        red[warp][lane][4 + r] = acc1[r];
    }
    __syncthreads();
    if (warp != 0) return;
    float s0[4], s1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v0 = red[0][lane][r], v1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            v0 = __fadd_rn(v0, red[j][lane][r]);
            v1 = __fadd_rn(v1, red[j][lane][4 + r]);
        }
        s0[r] = v0; s1[r] = v1;
    }
    mc5_dense_sk_finish(partial, sk_done, Sc, Y, ldy, M, N_valid, mb, tile, mt * ntiles + tile, s, sk, out_mode, lane, s0, s1);
}

// Wide FP8 E4M3 B32 Prefill: Grid (ceil(ntiles/8), ceil(M/64)), Block 256 (4x weight reuse!).
extern "C" __global__ void __launch_bounds__(256) mc5_fp8_b32_wide(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    MC5_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int mbase = blockIdx.y * 64;
    if (tile >= ntiles || mbase >= M) return;

    float c00[4] = {0,0,0,0}, c01[4] = {0,0,0,0};
    float c10[4] = {0,0,0,0}, c11[4] = {0,0,0,0};
    float c20[4] = {0,0,0,0}, c21[4] = {0,0,0,0};
    float c30[4] = {0,0,0,0}, c31[4] = {0,0,0,0};

    const int G = K >> 5;
    const uint8_t* wt = W8 + (size_t)tile * G * 512;
    const int r0a = min(mbase + 0  + gid, M - 1), r0b = min(mbase + 0  + gid + 8, M - 1);
    const int r1a = min(mbase + 16 + gid, M - 1), r1b = min(mbase + 16 + gid + 8, M - 1);
    const int r2a = min(mbase + 32 + gid, M - 1), r2b = min(mbase + 32 + gid + 8, M - 1);
    const int r3a = min(mbase + 48 + gid, M - 1), r3b = min(mbase + 48 + gid + 8, M - 1);

    if (G > 0) {
        uint4 w_cur = mc5_ldw4(wt + lane * 16);
        for (int g = 0; g < G; ++g) {
            uint4 w_nxt;
            if (g + 1 < G) w_nxt = mc5_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
            const uint4 b0 = mc5_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
            const uint4 b1 = mc5_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
            const int k_off = g * 32 + 8 * tig;
            { const uint4 a = mc5_lda4(X + (size_t)r0a * K + k_off), b = mc5_lda4(X + (size_t)r0b * K + k_off); mc5_bf_group(c00, a, b, b0); mc5_bf_group(c01, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r1a * K + k_off), b = mc5_lda4(X + (size_t)r1b * K + k_off); mc5_bf_group(c10, a, b, b0); mc5_bf_group(c11, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r2a * K + k_off), b = mc5_lda4(X + (size_t)r2b * K + k_off); mc5_bf_group(c20, a, b, b0); mc5_bf_group(c21, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r3a * K + k_off), b = mc5_lda4(X + (size_t)r3b * K + k_off); mc5_bf_group(c30, a, b, b0); mc5_bf_group(c31, a, b, b1); }
            w_cur = w_nxt;
        }
    }

    const int n0 = tile * 16 + 2 * tig;
    mc5_apply_row_scale(Sc, n0, N_valid, c00, c01);
    mc5_apply_row_scale(Sc, n0, N_valid, c10, c11);
    mc5_apply_row_scale(Sc, n0, N_valid, c20, c21);
    mc5_apply_row_scale(Sc, n0, N_valid, c30, c31);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 0,  n0, gid, c00, c01);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 16, n0, gid, c10, c11);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 32, n0, gid, c20, c21);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 48, n0, gid, c30, c31);
}

// Dynamic per-128-K block BF16 -> FP8 E4M3 activation quantizer for native W8A8 FP8 TC prefill!
// Grid: ((K + 127) / 128, M, 1), Block: 32 (1 warp per 128-element K block).
extern "C" __global__ void __launch_bounds__(32) mc5_quant_x_bf16_to_e4m3_b128(
    const uint16_t* __restrict__ X_bf16, // [M, K] BF16
    uint8_t* __restrict__ X_e4m3,        // [M, K] FP8 E4M3 (plain row-major!)
    float* __restrict__ X_sc,            // [M, (K + 127) / 128] FP32
    int M, int K
) {
    MC5_PDL_ENTRY();
    const int b   = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int nb  = (K + 127) >> 7;
    if (b >= nb || row >= M) return;
    const int lane = threadIdx.x;
    const int d0   = b * 128 + lane * 4;

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (d0 + 3 < K) {
        const uint2 raw = *reinterpret_cast<const uint2*>(X_bf16 + (size_t)row * K + d0);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    } else {
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(X_bf16) + (size_t)row * K;
        if (d0 + 0 < K) v0 = __bfloat162float(xp[d0 + 0]);
        if (d0 + 1 < K) v1 = __bfloat162float(xp[d0 + 1]);
        if (d0 + 2 < K) v2 = __bfloat162float(xp[d0 + 2]);
        if (d0 + 3 < K) v3 = __bfloat162float(xp[d0 + 3]);
    }

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = mc5_warp_max(am);
    const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
    const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
    if (lane == 0) X_sc[(size_t)row * nb + b] = sc;

    if (d0 + 3 < K) {
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(__fmul_rn(v0, inv), __fmul_rn(v1, inv)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(__fmul_rn(v2, inv), __fmul_rn(v3, inv)), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(X_e4m3 + (size_t)row * K + d0) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

// Native 2x W8A8 FP8 E4M3 Tensor-Core (`m16n8k32.e4m3.e4m3`) Wide Prefill directly on
// existing `Mc5DenseWeight::Fp8` B32 weights (ZERO weight repacking, ZERO extra weight VRAM!).
// Grid: (ceil(ntiles/8), ceil(M/64), 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_fp8_b32_wide_w8a8(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint8_t* __restrict__ X_e4m3, const float* __restrict__ X_sc,
    void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    MC5_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int mbase = blockIdx.y * 64;
    if (tile >= ntiles || mbase >= M) return;

    float c00[4] = {0,0,0,0}, c01[4] = {0,0,0,0};
    float c10[4] = {0,0,0,0}, c11[4] = {0,0,0,0};
    float c20[4] = {0,0,0,0}, c21[4] = {0,0,0,0};
    float c30[4] = {0,0,0,0}, c31[4] = {0,0,0,0};

    const int G  = K >> 5;
    const int nb = (K + 127) >> 7;
    const uint8_t* wt = W8 + (size_t)tile * G * 512;
    const int r0a = min(mbase + 0  + gid, M - 1), r0b = min(mbase + 0  + gid + 8, M - 1);
    const int r1a = min(mbase + 16 + gid, M - 1), r1b = min(mbase + 16 + gid + 8, M - 1);
    const int r2a = min(mbase + 32 + gid, M - 1), r2b = min(mbase + 32 + gid + 8, M - 1);
    const int r3a = min(mbase + 48 + gid, M - 1), r3b = min(mbase + 48 + gid + 8, M - 1);

    auto scale_acc = [](float (&c)[4], const float (&t)[4], float sa, float sb) {
        c[0] = __fmaf_rn(t[0], sa, c[0]);
        c[1] = __fmaf_rn(t[1], sa, c[1]);
        c[2] = __fmaf_rn(t[2], sb, c[2]);
        c[3] = __fmaf_rn(t[3], sb, c[3]);
    };

    for (int b = 0; b < nb; ++b) {
        const int g0 = b * 4;
        const int g1 = min(g0 + 4, G);
        float t00[4]={0,0,0,0}, t01[4]={0,0,0,0};
        float t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        float t20[4]={0,0,0,0}, t21[4]={0,0,0,0};
        float t30[4]={0,0,0,0}, t31[4]={0,0,0,0};

        uint4 w_cur = mc5_ldw4(wt + (size_t)g0 * 512 + lane * 16);
        for (int g = g0; g < g1; ++g) {
            uint4 w_nxt;
            if (g + 1 < g1) w_nxt = mc5_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
            const int k_off = g * 32 + 8 * tig;
            {
                const uint2 a = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r0a * K + k_off);
                const uint2 x = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r0b * K + k_off);
                mc5_mma_fp8(t00, a.x, x.x, a.y, x.y, w_cur.x, w_cur.y);
                mc5_mma_fp8(t01, a.x, x.x, a.y, x.y, w_cur.z, w_cur.w);
            }
            {
                const uint2 a = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r1a * K + k_off);
                const uint2 x = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r1b * K + k_off);
                mc5_mma_fp8(t10, a.x, x.x, a.y, x.y, w_cur.x, w_cur.y);
                mc5_mma_fp8(t11, a.x, x.x, a.y, x.y, w_cur.z, w_cur.w);
            }
            {
                const uint2 a = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r2a * K + k_off);
                const uint2 x = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r2b * K + k_off);
                mc5_mma_fp8(t20, a.x, x.x, a.y, x.y, w_cur.x, w_cur.y);
                mc5_mma_fp8(t21, a.x, x.x, a.y, x.y, w_cur.z, w_cur.w);
            }
            {
                const uint2 a = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r3a * K + k_off);
                const uint2 x = *reinterpret_cast<const uint2*>(X_e4m3 + (size_t)r3b * K + k_off);
                mc5_mma_fp8(t30, a.x, x.x, a.y, x.y, w_cur.x, w_cur.y);
                mc5_mma_fp8(t31, a.x, x.x, a.y, x.y, w_cur.z, w_cur.w);
            }
            w_cur = w_nxt;
        }

        const float s0a = __ldg(&X_sc[(size_t)r0a * nb + b]), s0b = __ldg(&X_sc[(size_t)r0b * nb + b]);
        const float s1a = __ldg(&X_sc[(size_t)r1a * nb + b]), s1b = __ldg(&X_sc[(size_t)r1b * nb + b]);
        const float s2a = __ldg(&X_sc[(size_t)r2a * nb + b]), s2b = __ldg(&X_sc[(size_t)r2b * nb + b]);
        const float s3a = __ldg(&X_sc[(size_t)r3a * nb + b]), s3b = __ldg(&X_sc[(size_t)r3b * nb + b]);
        scale_acc(c00, t00, s0a, s0b); scale_acc(c01, t01, s0a, s0b);
        scale_acc(c10, t10, s1a, s1b); scale_acc(c11, t11, s1a, s1b);
        scale_acc(c20, t20, s2a, s2b); scale_acc(c21, t21, s2a, s2b);
        scale_acc(c30, t30, s3a, s3b); scale_acc(c31, t31, s3a, s3b);
    }

    const int n0 = tile * 16 + 2 * tig;
    mc5_apply_row_scale(Sc, n0, N_valid, c00, c01);
    mc5_apply_row_scale(Sc, n0, N_valid, c10, c11);
    mc5_apply_row_scale(Sc, n0, N_valid, c20, c21);
    mc5_apply_row_scale(Sc, n0, N_valid, c30, c31);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 0,  n0, gid, c00, c01);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 16, n0, gid, c10, c11);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 32, n0, gid, c20, c21);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 48, n0, gid, c30, c31);
}

// =============================================================================
// 2. Lossless BF12 B32 Dense GEMM (exact inverse of `crate::bf12::b32_pack_bf12`)
// =============================================================================
// ST-PTX-023: Branchless SWAR `prmt.b32 + lop3.b32` BF12 pair decoder (0-ULP bit-exact!)
__device__ __forceinline__ uint32_t mc5_bf12_dec2_m1(uint32_t sm16, uint32_t en8, uint32_t eb_m1) {
    uint32_t sm_u;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(sm_u) : "r"(sm16));
    const uint32_t c0 = en8 & 0xFu, c1 = (en8 >> 4) & 0xFu;
    const uint32_t e0 = c0 ? (eb_m1 + c0) : 0u;
    const uint32_t e1 = c1 ? (eb_m1 + c1) : 0u;
    const uint32_t s_hi   = (sm_u & 0x00800080u) << 8;
    const uint32_t m_lo   = sm_u & 0x007F007Fu;
    const uint32_t e_pack = (e0 << 7) | (e1 << 23);
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xFE;" : "=r"(out) : "r"(s_hi), "r"(m_lo), "r"(e_pack));
    return out;
}

__device__ __forceinline__ uint4 mc5_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    uint4 o;
    o.x = mc5_bf12_dec2_m1(sm.x,        e_nib,       eb_m1);
    o.y = mc5_bf12_dec2_m1(sm.x >> 16,  e_nib >> 8,  eb_m1);
    o.z = mc5_bf12_dec2_m1(sm.y,        e_nib >> 16, eb_m1);
    o.w = mc5_bf12_dec2_m1(sm.y >> 16,  e_nib >> 24, eb_m1);
    return o;
}

__device__ __forceinline__ bool mc5_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t mc5_bf12_esc_find(
    const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk == key) return (uint16_t)(kv & 0xFFFFu);
        if (mk < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

__device__ __forceinline__ uint4 mc5_bf12_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb_m1,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o = mc5_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(mc5_bf12_has_esc(e_nib), 0)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)mc5_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
                if (j == 0)      o.x = (o.x & 0xFFFF0000u) | raw;
                else if (j == 1) o.x = (o.x & 0x0000FFFFu) | (raw << 16);
                else if (j == 2) o.y = (o.y & 0xFFFF0000u) | raw;
                else if (j == 3) o.y = (o.y & 0x0000FFFFu) | (raw << 16);
                else if (j == 4) o.z = (o.z & 0xFFFF0000u) | raw;
                else if (j == 5) o.z = (o.z & 0x0000FFFFu) | (raw << 16);
                else if (j == 6) o.w = (o.w & 0xFFFF0000u) | raw;
                else             o.w = (o.w & 0x0000FFFFu) | (raw << 16);
            }
        }
    }
    return o;
}

template <int KS>
__device__ __forceinline__ void mc5_bf12_dec_body(
    const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv, uint32_t eb,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int mb = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (mb < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mc5_ldw4(bg + lane * 16);
                const uint2 en = mc5_ldw2(bg + 512 + lane * 8);
                const uint4 a  = mc5_lda4(xa + g * 32);
                const uint4 b  = mc5_lda4(xb + g * 32);
                const uint4 b0 = mc5_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = mc5_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                mc5_bf_group(acc0, a, b, b0);
                mc5_bf_group(acc1, a, b, b1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mc5_ldw4(bg + lane * 16);
                const uint2 en = mc5_ldw2(bg + 512 + lane * 8);
                const uint4 a  = mc5_lda4(xa + g * 32);
                const uint4 b  = mc5_lda4(xb + g * 32);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = mc5_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = mc5_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                mc5_bf_group(acc0, a, b, b0);
                mc5_bf_group(acc1, a, b, b1);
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
            float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) {
                s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
            }
            acc0[r] = s0; acc1[r] = s1;
        }
    }
    if (!live) return;
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mb, tile * 16 + 2 * tig, gid, acc0, acc1);
}

#define MC5_BF12_DEC(KS) \
extern "C" __global__ void __launch_bounds__(256) mc5_bf12_dec_ks##KS( \
    const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, \
    const uint64_t* __restrict__ esc_kv, uint32_t eb, \
    const uint16_t* __restrict__ X, void* __restrict__ Y, \
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode \
) { \
    MC5_PDL_ENTRY(); \
    mc5_bf12_dec_body<KS>(W12, esc_off, esc_kv, eb, X, Y, ldy, M, K, ntiles, N_valid, out_mode); \
}
MC5_BF12_DEC(1)
MC5_BF12_DEC(2)
MC5_BF12_DEC(4)
MC5_BF12_DEC(8)
#undef MC5_BF12_DEC

extern "C" __global__ void __launch_bounds__(256) mc5_bf12_dec_sk(
    const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv, uint32_t eb,
    const uint16_t* __restrict__ X, float* __restrict__ partial,
    unsigned int* __restrict__ sk_done, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int sk, int out_mode
) {
    MC5_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int tile = blockIdx.x, s = blockIdx.y, mt = blockIdx.z, mb = mt * 16;
    if (tile >= ntiles || s >= sk || mb >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5, total_parts = sk * 8, part = s * 8 + warp;
    const int g0 = (part * G) / total_parts, g1 = ((part + 1) * G) / total_parts;
    const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (__builtin_expect(e0 == e1, 1)) {
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = mc5_ldw4(bg + lane * 16);
            const uint2 en = mc5_ldw2(bg + 512 + lane * 8);
            const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
            mc5_bf_group(acc0, a, b, mc5_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1));
            mc5_bf_group(acc1, a, b, mc5_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1));
        }
    } else {
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = mc5_ldw4(bg + lane * 16);
            const uint2 en = mc5_ldw2(bg + 512 + lane * 8);
            const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            mc5_bf_group(acc0, a, b, mc5_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb));
            mc5_bf_group(acc1, a, b, mc5_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp != 0) return;
    float s0[4], s1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v0 = red[0][lane][r], v1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) { v0 = __fadd_rn(v0, red[j][lane][r]); v1 = __fadd_rn(v1, red[j][lane][4 + r]); }
        s0[r] = v0; s1[r] = v1;
    }
    mc5_dense_sk_finish(partial, sk_done, nullptr, Y, ldy, M, N_valid, mb, tile, mt * ntiles + tile, s, sk, out_mode, lane, s0, s1);
}

extern "C" __global__ void __launch_bounds__(256) mc5_bf12_wide(
    const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv, uint32_t eb,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    MC5_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp, mbase = blockIdx.y * 64;
    if (tile >= ntiles || mbase >= M) return;

    float c00[4]={0,0,0,0}, c01[4]={0,0,0,0}, c10[4]={0,0,0,0}, c11[4]={0,0,0,0};
    float c20[4]={0,0,0,0}, c21[4]={0,0,0,0}, c30[4]={0,0,0,0}, c31[4]={0,0,0,0};
    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;
    const int r0a = min(mbase + 0  + gid, M - 1), r0b = min(mbase + 0  + gid + 8, M - 1);
    const int r1a = min(mbase + 16 + gid, M - 1), r1b = min(mbase + 16 + gid + 8, M - 1);
    const int r2a = min(mbase + 32 + gid, M - 1), r2b = min(mbase + 32 + gid + 8, M - 1);
    const int r3a = min(mbase + 48 + gid, M - 1), r3b = min(mbase + 48 + gid + 8, M - 1);

    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = mc5_ldw4(bg + lane * 16);
        const uint2 en = mc5_ldw2(bg + 512 + lane * 8);
        uint4 b0, b1;
        if (__builtin_expect(e0 == e1, 1)) {
            b0 = mc5_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            b1 = mc5_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
        } else {
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            b0 = mc5_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            b1 = mc5_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        }
        const int k_off = g * 32 + 8 * tig;
        { const uint4 a = mc5_lda4(X + (size_t)r0a * K + k_off), b = mc5_lda4(X + (size_t)r0b * K + k_off); mc5_bf_group(c00, a, b, b0); mc5_bf_group(c01, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r1a * K + k_off), b = mc5_lda4(X + (size_t)r1b * K + k_off); mc5_bf_group(c10, a, b, b0); mc5_bf_group(c11, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r2a * K + k_off), b = mc5_lda4(X + (size_t)r2b * K + k_off); mc5_bf_group(c20, a, b, b0); mc5_bf_group(c21, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r3a * K + k_off), b = mc5_lda4(X + (size_t)r3b * K + k_off); mc5_bf_group(c30, a, b, b0); mc5_bf_group(c31, a, b, b1); }
    }
    const int n0 = tile * 16 + 2 * tig;
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 0,  n0, gid, c00, c01);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 16, n0, gid, c10, c11);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 32, n0, gid, c20, c21);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 48, n0, gid, c30, c31);
}

// =============================================================================
// 3. Exact BF16 B32 Dense GEMM (1 KB per 16x32 tile — `lm_head` & parity mode)
// =============================================================================
template <int KS>
__device__ __forceinline__ void mc5_bf16_dec_body(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl, mb = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (mb < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS, g1 = ((ks + 1) * G) / KS;
        const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint16_t* wt = W + (size_t)tile * G * 512;
        if (g0 < g1) {
            const uint16_t* bg0 = wt + (size_t)g0 * 512;
            uint4 b0_cur = mc5_ldw4(bg0 + lane * 8);
            uint4 b1_cur = mc5_ldw4(bg0 + 256 + lane * 8);
            for (int g = g0; g < g1; ++g) {
                uint4 b0_nxt, b1_nxt;
                if (g + 1 < g1) {
                    const uint16_t* bgn = wt + (size_t)(g + 1) * 512;
                    b0_nxt = mc5_ldw4(bgn + lane * 8);
                    b1_nxt = mc5_ldw4(bgn + 256 + lane * 8);
                }
                const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
                mc5_bf_group(acc0, a, b, b0_cur);
                mc5_bf_group(acc1, a, b, b1_cur);
                b0_cur = b0_nxt; b1_cur = b1_nxt;
            }
        }
    }
    if constexpr (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) { s0 = __fadd_rn(s0, red[warp + j][lane][r]); s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
    }
    if (!live) return;
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mb, tile * 16 + 2 * tig, gid, acc0, acc1);
}

#define MC5_BF16_DEC(KS) \
extern "C" __global__ void __launch_bounds__(256) mc5_bf16_dec_ks##KS( \
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y, \
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode \
) { \
    MC5_PDL_ENTRY(); \
    mc5_bf16_dec_body<KS>(W, X, Y, ldy, M, K, ntiles, N_valid, out_mode); \
}
MC5_BF16_DEC(1)
MC5_BF16_DEC(2)
MC5_BF16_DEC(4)
MC5_BF16_DEC(8)
#undef MC5_BF16_DEC

extern "C" __global__ void __launch_bounds__(256) mc5_bf16_dec_sk(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X,
    float* __restrict__ partial, unsigned int* __restrict__ sk_done, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int sk, int out_mode
) {
    MC5_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int tile = blockIdx.x, s = blockIdx.y, mt = blockIdx.z, mb = mt * 16;
    if (tile >= ntiles || s >= sk || mb >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5, total_parts = sk * 8, part = s * 8 + warp;
    const int g0 = (part * G) / total_parts, g1 = ((part + 1) * G) / total_parts;
    const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const uint16_t* wt = W + (size_t)tile * G * 512;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (g0 < g1) {
        const uint16_t* bg0 = wt + (size_t)g0 * 512;
        uint4 b0_cur = mc5_ldw4(bg0 + lane * 8);
        uint4 b1_cur = mc5_ldw4(bg0 + 256 + lane * 8);
        for (int g = g0; g < g1; ++g) {
            uint4 b0_nxt, b1_nxt;
            if (g + 1 < g1) {
                const uint16_t* bgn = wt + (size_t)(g + 1) * 512;
                b0_nxt = mc5_ldw4(bgn + lane * 8);
                b1_nxt = mc5_ldw4(bgn + 256 + lane * 8);
            }
            const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
            mc5_bf_group(acc0, a, b, b0_cur);
            mc5_bf_group(acc1, a, b, b1_cur);
            b0_cur = b0_nxt; b1_cur = b1_nxt;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp != 0) return;
    float s0[4], s1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v0 = red[0][lane][r], v1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) { v0 = __fadd_rn(v0, red[j][lane][r]); v1 = __fadd_rn(v1, red[j][lane][4 + r]); }
        s0[r] = v0; s1[r] = v1;
    }
    mc5_dense_sk_finish(partial, sk_done, nullptr, Y, ldy, M, N_valid, mb, tile, mt * ntiles + tile, s, sk, out_mode, lane, s0, s1);
}

extern "C" __global__ void __launch_bounds__(256) mc5_bf16_wide(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    MC5_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp, mbase = blockIdx.y * 64;
    if (tile >= ntiles || mbase >= M) return;

    float c00[4]={0,0,0,0}, c01[4]={0,0,0,0}, c10[4]={0,0,0,0}, c11[4]={0,0,0,0};
    float c20[4]={0,0,0,0}, c21[4]={0,0,0,0}, c30[4]={0,0,0,0}, c31[4]={0,0,0,0};
    const int G = K >> 5;
    const uint16_t* wt = W + (size_t)tile * G * 512;
    const int r0a = min(mbase + 0  + gid, M - 1), r0b = min(mbase + 0  + gid + 8, M - 1);
    const int r1a = min(mbase + 16 + gid, M - 1), r1b = min(mbase + 16 + gid + 8, M - 1);
    const int r2a = min(mbase + 32 + gid, M - 1), r2b = min(mbase + 32 + gid + 8, M - 1);
    const int r3a = min(mbase + 48 + gid, M - 1), r3b = min(mbase + 48 + gid + 8, M - 1);

    for (int g = 0; g < G; ++g) {
        const uint16_t* bg = wt + (size_t)g * 512;
        const uint4 b0 = mc5_ldw4(bg + lane * 8);
        const uint4 b1 = mc5_ldw4(bg + 256 + lane * 8);
        const int k_off = g * 32 + 8 * tig;
        { const uint4 a = mc5_lda4(X + (size_t)r0a * K + k_off), b = mc5_lda4(X + (size_t)r0b * K + k_off); mc5_bf_group(c00, a, b, b0); mc5_bf_group(c01, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r1a * K + k_off), b = mc5_lda4(X + (size_t)r1b * K + k_off); mc5_bf_group(c10, a, b, b0); mc5_bf_group(c11, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r2a * K + k_off), b = mc5_lda4(X + (size_t)r2b * K + k_off); mc5_bf_group(c20, a, b, b0); mc5_bf_group(c21, a, b, b1); }
        { const uint4 a = mc5_lda4(X + (size_t)r3a * K + k_off), b = mc5_lda4(X + (size_t)r3b * K + k_off); mc5_bf_group(c30, a, b, b0); mc5_bf_group(c31, a, b, b1); }
    }
    const int n0 = tile * 16 + 2 * tig;
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 0,  n0, gid, c00, c01);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 16, n0, gid, c10, c11);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 32, n0, gid, c20, c21);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 48, n0, gid, c30, c31);
}

// =============================================================================
// 4. 4/6-MSE NVFP4 B32 Dense GEMM (288 B per 16x32 tile — DWarp-v1 + draft lm_head!)
// =============================================================================
__device__ __forceinline__ float mc5_e2m1_lut_init(int lane) {
    const int k = lane & 7;
    const float mag = (k == 0) ? 0.0f : (k == 1) ? 0.5f : (k == 2) ? 1.0f : (k == 3) ? 1.5f
                    : (k == 4) ? 2.0f : (k == 5) ? 3.0f : (k == 6) ? 4.0f : 6.0f;
    return (lane & 8) ? -mag : mag;
}

__device__ __forceinline__ float mc5_ue4m3_fast(unsigned c) {
    c &= 0x7Fu;
    return (c < 8u) ? ((float)c * 0.001953125f) : __uint_as_float((c << 20) + 0x3C000000u);
}

__device__ __forceinline__ uint32_t mc5_nv4_pair_to_bf16x2(unsigned byte_val, float sc, float lut_reg) {
    const float v0 = __fmul_rn(__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(byte_val & 0xFu)), sc);
    const float v1 = __fmul_rn(__shfl_sync(0xFFFFFFFFu, lut_reg, (int)((byte_val >> 4) & 0xFu)), sc);
    const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint4 mc5_nv4_u32_to_bf16x8(uint32_t q4b, float sc, float lut_reg) {
    uint4 o;
    o.x = mc5_nv4_pair_to_bf16x2( q4b        & 0xFFu, sc, lut_reg);
    o.y = mc5_nv4_pair_to_bf16x2((q4b >>  8) & 0xFFu, sc, lut_reg);
    o.z = mc5_nv4_pair_to_bf16x2((q4b >> 16) & 0xFFu, sc, lut_reg);
    o.w = mc5_nv4_pair_to_bf16x2((q4b >> 24) & 0xFFu, sc, lut_reg);
    return o;
}

template <int KS>
__device__ __forceinline__ void mc5_nvfp4_b32_dec_body(
    const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl, mb = blockIdx.y * 16;
    const bool live = (tile < ntiles) && (mb < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = mc5_e2m1_lut_init(lane);

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS, g1 = ((ks + 1) * G) / KS;
        const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint8_t* wt = W4 + (size_t)tile * G * 288;
        const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;

        if (g0 < g1) {
            const uint8_t* bg0 = wt + (size_t)g0 * 288;
            uint2 q_cur = mc5_ldw2(bg0 + lane * 8);
            uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
            for (int g = g0; g < g1; ++g) {
                uint2 q_nxt; uint16_t sp_nxt;
                if (g + 1 < g1) {
                    const uint8_t* bgn = wt + (size_t)(g + 1) * 288;
                    q_nxt = mc5_ldw2(bgn + lane * 8);
                    sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
                }
                const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
                const float sc0 = mc5_ue4m3_fast(sp_cur & 0xFFu);
                const float sc1 = mc5_ue4m3_fast(sp_cur >> 8);
                mc5_bf_group(acc0, a, b, mc5_nv4_u32_to_bf16x8(q_cur.x, sc0, lut_reg));
                mc5_bf_group(acc1, a, b, mc5_nv4_u32_to_bf16x8(q_cur.y, sc1, lut_reg));
                q_cur = q_nxt; sp_cur = sp_nxt;
            }
        }
    }
    if constexpr (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) { s0 = __fadd_rn(s0, red[warp + j][lane][r]); s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
    }
    if (!live) return;

    const int n0 = tile * 16 + 2 * tig;
    mc5_apply_row_scale(Gs, n0, N_valid, acc0, acc1);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mb, n0, gid, acc0, acc1);
}

#define MC5_NV4_DEC(KS) \
extern "C" __global__ void __launch_bounds__(256) mc5_nvfp4_b32_dec_ks##KS( \
    const uint8_t* __restrict__ W4, const float* __restrict__ Gs, \
    const uint16_t* __restrict__ X, void* __restrict__ Y, \
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode \
) { \
    MC5_PDL_ENTRY(); \
    mc5_nvfp4_b32_dec_body<KS>(W4, Gs, X, Y, ldy, M, K, ntiles, N_valid, out_mode); \
}
MC5_NV4_DEC(1)
MC5_NV4_DEC(2)
MC5_NV4_DEC(4)
MC5_NV4_DEC(8)
#undef MC5_NV4_DEC

extern "C" __global__ void __launch_bounds__(256) mc5_nvfp4_b32_dec_sk(
    const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
    const uint16_t* __restrict__ X, float* __restrict__ partial,
    unsigned int* __restrict__ sk_done, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int sk, int out_mode
) {
    MC5_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int tile = blockIdx.x, s = blockIdx.y, mt = blockIdx.z, mb = mt * 16;
    if (tile >= ntiles || s >= sk || mb >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5, total_parts = sk * 8, part = s * 8 + warp;
    const int g0 = (part * G) / total_parts, g1 = ((part + 1) * G) / total_parts;
    const int ta = min(mb + gid, M - 1), tb = min(mb + gid + 8, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const uint8_t* wt = W4 + (size_t)tile * G * 288;
    const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;
    const float lut_reg = mc5_e2m1_lut_init(lane);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (g0 < g1) {
        const uint8_t* bg0 = wt + (size_t)g0 * 288;
        uint2 q_cur = mc5_ldw2(bg0 + lane * 8);
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
        for (int g = g0; g < g1; ++g) {
            uint2 q_nxt; uint16_t sp_nxt;
            if (g + 1 < g1) {
                const uint8_t* bgn = wt + (size_t)(g + 1) * 288;
                q_nxt = mc5_ldw2(bgn + lane * 8);
                sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
            }
            const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
            mc5_bf_group(acc0, a, b, mc5_nv4_u32_to_bf16x8(q_cur.x, mc5_ue4m3_fast(sp_cur & 0xFFu), lut_reg));
            mc5_bf_group(acc1, a, b, mc5_nv4_u32_to_bf16x8(q_cur.y, mc5_ue4m3_fast(sp_cur >> 8), lut_reg));
            q_cur = q_nxt; sp_cur = sp_nxt;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp != 0) return;
    float s0[4], s1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v0 = red[0][lane][r], v1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) { v0 = __fadd_rn(v0, red[j][lane][r]); v1 = __fadd_rn(v1, red[j][lane][4 + r]); }
        s0[r] = v0; s1[r] = v1;
    }
    mc5_dense_sk_finish(partial, sk_done, Gs, Y, ldy, M, N_valid, mb, tile, mt * ntiles + tile, s, sk, out_mode, lane, s0, s1);
}

extern "C" __global__ void __launch_bounds__(256) mc5_nvfp4_b32_wide(
    const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
    const uint16_t* __restrict__ X, void* __restrict__ Y,
    int ldy, int M, int K, int ntiles, int N_valid, int out_mode
) {
    MC5_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp, mbase = blockIdx.y * 64;
    if (tile >= ntiles || mbase >= M) return;

    float c00[4]={0,0,0,0}, c01[4]={0,0,0,0}, c10[4]={0,0,0,0}, c11[4]={0,0,0,0};
    float c20[4]={0,0,0,0}, c21[4]={0,0,0,0}, c30[4]={0,0,0,0}, c31[4]={0,0,0,0};
    const int G = K >> 5;
    const uint8_t* wt = W4 + (size_t)tile * G * 288;
    const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;
    const float lut_reg = mc5_e2m1_lut_init(lane);

    const int r0a = min(mbase + 0  + gid, M - 1), r0b = min(mbase + 0  + gid + 8, M - 1);
    const int r1a = min(mbase + 16 + gid, M - 1), r1b = min(mbase + 16 + gid + 8, M - 1);
    const int r2a = min(mbase + 32 + gid, M - 1), r2b = min(mbase + 32 + gid + 8, M - 1);
    const int r3a = min(mbase + 48 + gid, M - 1), r3b = min(mbase + 48 + gid + 8, M - 1);

    if (G > 0) {
        uint2 q_cur = mc5_ldw2(wt + lane * 8);
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(wt + s_off));
        for (int g = 0; g < G; ++g) {
            uint2 q_nxt; uint16_t sp_nxt;
            if (g + 1 < G) {
                const uint8_t* bgn = wt + (size_t)(g + 1) * 288;
                q_nxt = mc5_ldw2(bgn + lane * 8);
                sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
            }
            const uint4 b0 = mc5_nv4_u32_to_bf16x8(q_cur.x, mc5_ue4m3_fast(sp_cur & 0xFFu), lut_reg);
            const uint4 b1 = mc5_nv4_u32_to_bf16x8(q_cur.y, mc5_ue4m3_fast(sp_cur >> 8), lut_reg);
            const int k_off = g * 32 + 8 * tig;
            { const uint4 a = mc5_lda4(X + (size_t)r0a * K + k_off), b = mc5_lda4(X + (size_t)r0b * K + k_off); mc5_bf_group(c00, a, b, b0); mc5_bf_group(c01, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r1a * K + k_off), b = mc5_lda4(X + (size_t)r1b * K + k_off); mc5_bf_group(c10, a, b, b0); mc5_bf_group(c11, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r2a * K + k_off), b = mc5_lda4(X + (size_t)r2b * K + k_off); mc5_bf_group(c20, a, b, b0); mc5_bf_group(c21, a, b, b1); }
            { const uint4 a = mc5_lda4(X + (size_t)r3a * K + k_off), b = mc5_lda4(X + (size_t)r3b * K + k_off); mc5_bf_group(c30, a, b, b0); mc5_bf_group(c31, a, b, b1); }
            q_cur = q_nxt; sp_cur = sp_nxt;
        }
    }
    const int n0 = tile * 16 + 2 * tig;
    mc5_apply_row_scale(Gs, n0, N_valid, c00, c01);
    mc5_apply_row_scale(Gs, n0, N_valid, c10, c11);
    mc5_apply_row_scale(Gs, n0, N_valid, c20, c21);
    mc5_apply_row_scale(Gs, n0, N_valid, c30, c31);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 0,  n0, gid, c00, c01);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 16, n0, gid, c10, c11);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 32, n0, gid, c20, c21);
    mc5_dense_store_pair(Y, out_mode, ldy, M, N_valid, mbase + 48, n0, gid, c30, c31);
}
