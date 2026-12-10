#pragma once
// gpu_kimi31/14_bf12_gemm.cuh — Lossless 0-ULP `Bf12B32` (`16b -> 12b`, exact -25.0% VRAM/DRAM)
// Blackwell SM121a Tensor-Core GEMMs for Kimi-K3.1-Pro Gold BF16 projections (`lm_head`, K-sharded
// `gate_w`, `routed_{down,up}`, `idx_wq_b`, `q_b_proj`, QDA-protected `o_proj` & `shared_*`).
//   - Exact 0-ULP inverse of `crate::bf12::b32_pack_bf12`
//   - Intra-CTA Split-K (`KS in {1, 4, 8}`) for M <= 16 decode/verify (0.0000000 batch invariant)
//   - `BM=64` M-major wide prefill (`k31_bf12_gemm_pf`, 4x unpacked weight reuse)
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`K31_PDL_ENTRY()`).

__device__ __forceinline__ void k31_bf12_group_pair(
        float (&acc0)[4], float (&acc1)[4],
        const uint4 xa, const uint4 xb, const uint4 w0, const uint4 w1) {
    k31_mma_bf16(acc0, xa.x, xb.x, xa.y, xb.y, w0.x, w0.y);
    k31_mma_bf16(acc1, xa.x, xb.x, xa.y, xb.y, w1.x, w1.y);
    k31_mma_bf16(acc0, xa.z, xb.z, xa.w, xb.w, w0.z, w0.w);
    k31_mma_bf16(acc1, xa.z, xb.z, xa.w, xb.w, w1.z, w1.w);
}

__device__ __forceinline__ uint32_t k31_bf12_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t k31_bf12_lop3_sel80(uint32_t a, uint32_t b) {
    // Exact bitwise mux: (a & 0x80808080u) | (b & 0x7F7F7F7Fu)  [LUT 0xE4 = (Ta&Tc)|(Tb&~Tc)]
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Track B2: Branchless 4-lane 8-bit SWAR + sm_121a PRMT/LOP3(0xE4) exact 0-ULP BF12 unpacker.
// Invariant: eb in 1..=241 => eb_m1 in 0..=240 => eb_m1 + c <= 255 for all c in 0..=15 (zero byte carry).
// Computes all 8 BF16 weights in ~29 SASS ops (0 ISETP, 0 SEL, 0 BRA) vs ~88 ops scalar.
__device__ __forceinline__ uint4 k31_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    const uint32_t lo_nibs = e_nib & 0x0F0F0F0Fu;                           // [c6, c4, c2, c0]
    const uint32_t hi_nibs = (e_nib >> 4) & 0x0F0F0F0Fu;                    // [c7, c5, c3, c1]
    const uint32_t nz_lo   = ((lo_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t nz_hi   = ((hi_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t exp_lo  = nz_lo * eb_m1 + lo_nibs;                       // [e6, e4, e2, e0]
    const uint32_t exp_hi  = nz_hi * eb_m1 + hi_nibs;                       // [e7, e5, e3, e1]

    const uint32_t sm_even = k31_bf12_prmt(sm.x, sm.y, 0x6420u);            // [s6, s4, s2, s0]
    const uint32_t sm_odd  = k31_bf12_prmt(sm.x, sm.y, 0x7531u);            // [s7, s5, s3, s1]

    const uint32_t ev_hi = k31_bf12_lop3_sel80(sm_even, exp_lo >> 1);       // [b6_hi, b4_hi, b2_hi, b0_hi]
    const uint32_t ev_lo = k31_bf12_lop3_sel80(exp_lo << 7, sm_even);       // [b6_lo, b4_lo, b2_lo, b0_lo]
    const uint32_t od_hi = k31_bf12_lop3_sel80(sm_odd,  exp_hi >> 1);       // [b7_hi, b5_hi, b3_hi, b1_hi]
    const uint32_t od_lo = k31_bf12_lop3_sel80(exp_hi << 7, sm_odd);        // [b7_lo, b5_lo, b3_lo, b1_lo]

    const uint32_t b_ev02 = k31_bf12_prmt(ev_lo, ev_hi, 0x5140u);           // [b2, b0]
    const uint32_t b_ev46 = k31_bf12_prmt(ev_lo, ev_hi, 0x7362u);           // [b6, b4]
    const uint32_t b_od13 = k31_bf12_prmt(od_lo, od_hi, 0x5140u);           // [b3, b1]
    const uint32_t b_od57 = k31_bf12_prmt(od_lo, od_hi, 0x7362u);           // [b7, b5]

    uint4 o;
    o.x = k31_bf12_prmt(b_ev02, b_od13, 0x5410u);                           // [b1, b0]
    o.y = k31_bf12_prmt(b_ev02, b_od13, 0x7632u);                           // [b3, b2]
    o.z = k31_bf12_prmt(b_ev46, b_od57, 0x5410u);                           // [b5, b4]
    o.w = k31_bf12_prmt(b_ev46, b_od57, 0x7632u);                           // [b7, b6]
    return o;
}

__device__ __forceinline__ bool k31_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t k31_bf12_esc_find(
        const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key) {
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

__device__ __forceinline__ uint4 k31_bf12_dec8(
        uint2 sm, uint32_t e_nib, uint32_t eb_m1,
        const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base) {
    uint4 o = k31_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(k31_bf12_has_esc(e_nib), 0)) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)k31_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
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

__device__ __forceinline__ void k31_bf12_store_bf16(
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int m0, int tile, int gid, int tig,
        const float (&a0)[4], const float (&a1)[4]) {
    const int ra = m0 + gid, rb = m0 + gid + 8;
    const bool va = (ra < M), vb = (rb < M);
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    if (va) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) = __floats2bfloat162_rn(a0[0], a0[1]);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) = __floats2bfloat162_rn(a1[0], a1[1]);
    }
    if (vb) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) = __floats2bfloat162_rn(a0[2], a0[3]);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) = __floats2bfloat162_rn(a1[2], a1[3]);
    }
}

template <int KS>
__device__ __forceinline__ void k31_bf12_gemm_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K_stride + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K_stride + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        if (__builtin_expect(e0 == e1, 1)) {
            if (g0 < g1) {
                const uint8_t* bg0 = wt + (size_t)g0 * 768;
                uint4 sm_cur = k31_ldw4_ef(bg0 + lane * 16);
                uint2 en_cur = k31_ldw2_ef(bg0 + 512 + lane * 8);
                uint4 a_cur  = k31_lda4_u16(xa + g0 * 32);
                uint4 b_cur  = m_le8 ? a_cur : k31_lda4_u16(xb + g0 * 32);
                for (int g = g0; g < g1; ++g) {
                    uint4 sm_nxt, a_nxt, b_nxt;
                    uint2 en_nxt;
                    if (g + 1 < g1) {
                        const uint8_t* bg_n = wt + (size_t)(g + 1) * 768;
                        sm_nxt = k31_ldw4_ef(bg_n + lane * 16);
                        en_nxt = k31_ldw2_ef(bg_n + 512 + lane * 8);
                        a_nxt  = k31_lda4_u16(xa + (g + 1) * 32);
                        b_nxt  = m_le8 ? a_nxt : k31_lda4_u16(xb + (g + 1) * 32);
                    }
                    const uint4 b0 = k31_bf12_dec8_fast(make_uint2(sm_cur.x, sm_cur.y), en_cur.x, eb_m1);
                    const uint4 b1 = k31_bf12_dec8_fast(make_uint2(sm_cur.z, sm_cur.w), en_cur.y, eb_m1);
                    k31_bf12_group_pair(acc0, acc1, a_cur, b_cur, b0, b1);
                    sm_cur = sm_nxt; en_cur = en_nxt; a_cur = a_nxt; b_cur = b_nxt;
                }
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = k31_ldw4_ef(bg + lane * 16);
                const uint2 en = k31_ldw2_ef(bg + 512 + lane * 8);
                const uint4 a  = k31_lda4_u16(xa + g * 32);
                const uint4 b  = m_le8 ? a : k31_lda4_u16(xb + g * 32);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = k31_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = k31_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                k31_bf12_group_pair(acc0, acc1, a, b, b0, b1);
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
    k31_bf12_store_bf16(Y, M, N, m0, tile, gid, tig, acc0, acc1);
}

extern "C" __global__ __launch_bounds__(256) void k31_bf12_gemm_ks1(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    K31_PDL_ENTRY();
    k31_bf12_gemm_body<1>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

extern "C" __global__ __launch_bounds__(256) void k31_bf12_gemm_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    K31_PDL_ENTRY();
    k31_bf12_gemm_body<4>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

extern "C" __global__ __launch_bounds__(256) void k31_bf12_gemm_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    K31_PDL_ENTRY();
    k31_bf12_gemm_body<8>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

// Wide Prefill Lossless BF12 (`BM=64`, M-major grid `(ceil(M/64), ceil(ntiles/4), 1)`, block: 128).
extern "C" __global__ __launch_bounds__(128) void k31_bf12_gemm_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    K31_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = (int)blockIdx.x * 64;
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
            b0 = k31_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            b1 = k31_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
        } else {
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            b0 = k31_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            b1 = k31_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint4 a = k31_lda4_u16(X + (size_t)ta * K_stride + g * 32 + 8 * tig);
                const uint4 b = k31_lda4_u16(X + (size_t)tb * K_stride + g * 32 + 8 * tig);
                k31_bf12_group_pair(acc0[mi], acc1[mi], a, b, b0, b1);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (m0 + mi * 16 < M) {
            k31_bf12_store_bf16(Y, M, N, m0 + mi * 16, tile, gid, tig, acc0[mi], acc1[mi]);
        }
    }
}
