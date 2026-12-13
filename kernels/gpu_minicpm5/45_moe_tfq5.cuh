// =============================================================================
// kernels/gpu_minicpm5/45_moe_tfq5.cuh — Asymmetric 3-Matrix SwiGLU `TFQ5`
// (`PWV5-2048` + `TFP5` v5: `gate` rx2=5, `up` rx2=6, `down` rx2=7) + Raw BF16
// Reference Grouped MoE Kernels for `MiniCPM5-15B-A2.5B`.
//
// Consumes `mc5_moe_plan_tiles` (`Mc5MoeTile`, `sorted_tok`, `total_tiles[0]`) —
// 100% GPU-resident & CUDA-Graph capturable across `M = 1..64` decode/verify and
// `M <= 2048` prefill, across `Dyn-EP`, `StaticEp`, and `InnerTp`!
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`), fixed K order.
// =============================================================================
#pragma once

__device__ __forceinline__ void mc5_fwht128_warp(float4& v) {
    {
        const float a0 = __fadd_rn(v.x, v.y), a1 = __fsub_rn(v.x, v.y);
        const float a2 = __fadd_rn(v.z, v.w), a3 = __fsub_rn(v.z, v.w);
        v.x = __fadd_rn(a0, a2);
        v.y = __fadd_rn(a1, a3);
        v.z = __fsub_rn(a0, a2);
        v.w = __fsub_rn(a1, a3);
    }
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool neg = (lane & (unsigned)d) != 0u;
        v.x = neg ? __fsub_rn(ox, v.x) : __fadd_rn(v.x, ox);
        v.y = neg ? __fsub_rn(oy, v.y) : __fadd_rn(v.y, oy);
        v.z = neg ? __fsub_rn(oz, v.z) : __fadd_rn(v.z, oz);
        v.w = neg ? __fsub_rn(ow, v.w) : __fadd_rn(v.w, ow);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v.x = __fmul_rn(v.x, INV_SQRT128);
    v.y = __fmul_rn(v.y, INV_SQRT128);
    v.z = __fmul_rn(v.z, INV_SQRT128);
    v.w = __fmul_rn(v.w, INV_SQRT128);
}

// Coalesced 1-Load Cache-Streaming + Warp-Shuffle PWV5 Decoder (`ST-PTX-020` / `ST-MOE-030`)
// Shared across BOTH decode (`mc5_tfq5_gu_part`, `mc5_tfq5_down`, `RATE_X2 <= 8`) AND wide prefill!
__device__ __forceinline__ uint32_t mc5_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t mc5_tfq5_load_w_cs(
    const uint32_t* __restrict__ w, uint32_t lane
) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? mc5_tfq5_ld_cs_u32(&w[lane]) : 0u;
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t mc5_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
    if constexpr (SH == 48u) {
        return hi32 >> 16;
    } else if constexpr (SH == 40u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH == 32u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH > 32u) {
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else if constexpr (SH == 16u) {
        return lo32 >> 16;
    } else if constexpr (SH == 8u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH == 0u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH < 16u) {
        return (lo32 >> SH) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t mc5_tfq5_pack4_u8(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3
) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
struct Mc5Tfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;

    uint32_t src0, src1, src2, off;
    bool widx_eq0, widx_le_nw, widx1_le_nw, widx2_le_nw;

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        src0 = (widx > 0u) ? (widx - 1u) : 0u;
        src1 = (widx < NW) ? widx : 0u;
        src2 = (widx + 1u < NW) ? (widx + 1u) : 0u;
        widx_eq0    = (widx == 0u);
        widx_le_nw  = (widx <= NW);
        widx1_le_nw = ((widx + 1u) <= NW);
        widx2_le_nw = ((widx + 2u) <= NW);
    }
};

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_extract_states_shfl(
    uint32_t w_reg, const Mc5Tfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]
) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = Mc5Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (Mc5Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = mc5_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = mc5_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = mc5_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = mc5_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = mc5_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = mc5_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = mc5_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = mc5_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_unpack_fp16_shfl(
    uint32_t w_reg, const uint16_t* __restrict__ sm_lut,
    const Mc5Tfq5LaneMeta<RATE_X2>& lm,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st[8];
    mc5_tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_load_lane_words(
    const uint32_t* __restrict__ w, uint32_t lane,
    uint32_t& t0, uint32_t& t1, uint32_t& t2
) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? mc5_ldw1_l1(&w[widx - 1u]) : 0u);
    t1 = ((widx + 1u) <= NW) ? mc5_ldw1_l1(&w[widx]) : 0u;
    t2 = ((widx + 2u) <= NW) ? mc5_ldw1_l1(&w[widx + 1u]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_unpack_lane_words_fp16(
    uint32_t t0, uint32_t t1, uint32_t t2,
    const uint16_t* __restrict__ sm_lut, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t off = b0 & 31u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    uint32_t st[8];
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

__device__ __forceinline__ void mc5_tfq5_mma_f16_16x16x16(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_mma_block_fp16(
    float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
    const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
    uint32_t warp, uint32_t lane
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    mc5_tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)warp * TW, lane, c0, c1, c2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        if (tc8 + 1u < 8u) {
            mc5_tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 1u) + warp) * TW, lane, n0, n1, n2);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        mc5_tfq5_unpack_lane_words_fp16<RATE_X2>(c0, c1, c2, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        mc5_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        c0 = n0; c1 = n1; c2 = n2;
    }
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_mma_block_fp16_cs(
    float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
    const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
    uint32_t warp, uint32_t lane, const Mc5Tfq5LaneMeta<RATE_X2>& lm,
    uint32_t& pf0, uint32_t& pf1, const uint32_t* __restrict__ W_nxt
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        const uint32_t cur = pf0;
        pf0 = pf1;
        if (tc8 + 2u < 8u) {
            pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
        } else if (W_nxt != nullptr) {
            pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W_nxt + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        mc5_tfq5_unpack_fp16_shfl<RATE_X2>(cur, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        mc5_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

#define MC5_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        switch (RATE_EXPR) { \
            case 5u:  { constexpr int R__ = 5;  __VA_ARGS__; break; } \
            case 6u:  { constexpr int R__ = 6;  __VA_ARGS__; break; } \
            case 7u:  { constexpr int R__ = 7;  __VA_ARGS__; break; } \
            case 4u:  { constexpr int R__ = 4;  __VA_ARGS__; break; } \
            case 8u:  { constexpr int R__ = 8;  __VA_ARGS__; break; } \
            case 3u:  { constexpr int R__ = 3;  __VA_ARGS__; break; } \
            case 9u:  { constexpr int R__ = 9;  __VA_ARGS__; break; } \
            default:  { constexpr int R__ = 10; __VA_ARGS__; break; } \
        } \
    } while (0)

// ST-PTX-020: 2-stage double-buffered SMEM (`a[2][16*136]`) -> cuts barriers 2-3x! (12.6 KiB -> 6 CTAs/SM!)
union Mc5Tfq5SmBuf {
    __half a[2][16 * 136];
    float  out[16 * 128];
};

struct alignas(16) Mc5Tfq5Sm {
    uint16_t      lut[2048];
    float         sc[2][16];
    Mc5Tfq5SmBuf  buf;
};

// 1. Joint Gate (`rx2=5`) + Up (`rx2=6`) Split-K Tensor-Core Pass (`mc5_tfq5_gu_part`)
//    Upgraded with ST-PTX-020: 1-load `cs+shfl32` + 2-stage weight prefetch + 2-stage double-buffered SMEM!
//    Grid: `(max_tiles, 2 * (moe_ni / 128), sk_n)`, Block: `256` (`8` warps).
template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_gu_part_body(
    const uint32_t* __restrict__ W_e,
    const uint16_t* __restrict__ sc_e,
    const uint16_t* __restrict__ su_e,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ sorted_tok,
    Mc5Tfq5Sm& sm, float (&acc)[8],
    int p0, int cnt, int hidden, int br, int nbc, int bc0, int bc1
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    Mc5Tfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (bc0 < bc1) {
            const uint32_t* W0 = W_rb + (size_t)bc0 * (64ull * TW);
            pf0 = mc5_tfq5_load_w_cs<RATE_X2>(W0 + (size_t)warp * TW, lane);
            pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W0 + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];

        // Load `su_e` directly via L1-cached `__ldg` (eliminates 1 `__syncthreads()` per `bc`!)
        const uint16_t su_r0 = __ldg(&su_e[bc * 128 + (int)lane +  0]);
        const uint16_t su_r1 = __ldg(&su_e[bc * 128 + (int)lane + 32]);
        const uint16_t su_r2 = __ldg(&su_e[bc * 128 + (int)lane + 64]);
        const uint16_t su_r3 = __ldg(&su_e[bc * 128 + (int)lane + 96]);
        const float su0 = __half2float(*reinterpret_cast<const __half*>(&su_r0));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&su_r1));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&su_r2));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&su_r3));

        for (int m = (int)warp; m < cnt; m += 8) {
            const int tok = sorted_tok[p0 + m];
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + (size_t)tok * hidden + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            mc5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = mc5_warp_max(am);
            const float sc_a  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sm_sc[m] = sc_a;
            __half* dst = sm_a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        __syncthreads();

        const float s_lo = sm_sc[r_lo], s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        if constexpr (RATE_X2 <= 8) {
            const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
            mc5_tfq5_mma_block_fp16_cs<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane, lm, pf0, pf1, W_nxt);
        } else {
            mc5_tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane);
        }

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo), fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mc5_tfq5_gu_part(
    const uint32_t* __restrict__ gt_w,
    const uint16_t* __restrict__ gt_sc,
    const uint16_t* __restrict__ gt_su,
    const uint32_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ up_su,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ sorted_tok,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ gu_part,
    unsigned long long gt_w_stride,
    unsigned long long up_w_stride,
    int hidden, int moe_ni, int gt_rx2, int up_rx2, int sk_n
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ Mc5Tfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int nbr = moe_ni >> 7, nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    const int sk = (int)blockIdx.z;
    if (gu >= 2 || sk >= sk_n) return;

    const int bc0 = (sk * nbc) / sk_n;
    const int bc1 = ((sk + 1) * nbc) / sk_n;

    const uint32_t* W_e  = (gu == 0) ? (gt_w  + (size_t)e * gt_w_stride) : (up_w  + (size_t)e * up_w_stride);
    const uint16_t* sc_e = (gu == 0) ? (gt_sc + (size_t)e * nbr * nbc)   : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0) ? (gt_su + (size_t)e * hidden)      : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? gt_rx2 : up_rx2);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    MC5_TFQ5_SWITCH_RATE(rx2, mc5_tfq5_gu_part_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, cnt, hidden, br, nbc, bc0, bc1));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float* dst = gu_part + (((size_t)(p0 + m) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        dst[lane +  0u] = ys[lane +  0u];
        dst[lane + 32u] = ys[lane + 32u];
        dst[lane + 64u] = ys[lane + 64u];
        dst[lane + 96u] = ys[lane + 96u];
    }
}

// 2. Deterministic Split-K Reduce + Inverse FWHT-128 + BF16 SwiGLU + `dn_su * FWHT-128` Epilogue
//    Grid: `(max_tiles, moe_ni / 128, 1)`, Block: `128` (`4` warps).
extern "C" __global__ __launch_bounds__(128) void mc5_tfq5_gu_epilogue(
    const float* __restrict__ gu_part,
    const uint16_t* __restrict__ gt_sv,
    const uint16_t* __restrict__ up_sv,
    const uint16_t* __restrict__ dn_su,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    __half* __restrict__ act_rot,
    float* __restrict__ act_sc,
    int moe_ni, int sk_n
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    const uint16_t* gsv_e = gt_sv + (size_t)e * moe_ni + off128;
    const uint16_t* usv_e = up_sv + (size_t)e * moe_ni + off128;
    const uint16_t* dsu_e = dn_su + (size_t)e * moe_ni + off128;

    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 96u]));

    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 96u]));

    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 96u]));

    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int sk = 0; sk < sk_n; ++sk) {
            const float* pg = gu_part + ((pair_idx * 2 + 0) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            const float* pu = gu_part + ((pair_idx * 2 + 1) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            g.x = __fadd_rn(g.x, pg[lane +  0u]); g.y = __fadd_rn(g.y, pg[lane + 32u]);
            g.z = __fadd_rn(g.z, pg[lane + 64u]); g.w = __fadd_rn(g.w, pg[lane + 96u]);
            u.x = __fadd_rn(u.x, pu[lane +  0u]); u.y = __fadd_rn(u.y, pu[lane + 32u]);
            u.z = __fadd_rn(u.z, pu[lane + 64u]); u.w = __fadd_rn(u.w, pu[lane + 96u]);
        }
        mc5_fwht128_warp(g);
        mc5_fwht128_warp(u);

        float4 z;
        z.x = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.x, gsv0), __fmul_rn(u.x, usv0))), dsu0);
        z.y = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.y, gsv1), __fmul_rn(u.y, usv1))), dsu1);
        z.z = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.z, gsv2), __fmul_rn(u.z, usv2))), dsu2);
        z.w = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.w, gsv3), __fmul_rn(u.w, usv3))), dsu3);
        mc5_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = mc5_warp_max(am);
        const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        __half* dst = act_rot + pair_idx * (size_t)moe_ni + off128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(z.x, inv_o));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(z.y, inv_o));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(z.z, inv_o));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(z.w, inv_o));
    }
}

// 3. Down Projection (`rx2=7`, `[2048, 512]`) Tensor-Core Pass (`mc5_tfq5_down`)
//    Upgraded with ST-PTX-020: 1-load `cs+shfl32` + 2-stage weight prefetch + 2-stage double-buffered SMEM!
//    Grid: `(max_tiles, hidden / 128, 1)`, Block: `256` (`8` warps).
template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_down_body(
    const uint32_t* __restrict__ W_e,
    const uint16_t* __restrict__ sc_e,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_sc,
    Mc5Tfq5Sm& sm, float (&acc)[8],
    int p0, int cnt, int moe_ni, int br, int nbc
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    Mc5Tfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = mc5_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair_idx = (size_t)(p0 + m);
            if (lane == 0u) sm_sc[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)moe_ni + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
        }
        __syncthreads();

        const float s_lo = sm_sc[r_lo], s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        if constexpr (RATE_X2 <= 8) {
            const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
            mc5_tfq5_mma_block_fp16_cs<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane, lm, pf0, pf1, W_nxt);
        } else {
            mc5_tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane);
        }

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo), fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mc5_tfq5_down(
    const uint32_t* __restrict__ dn_w,
    const uint16_t* __restrict__ dn_sc,
    const uint16_t* __restrict__ dn_sv,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_sc,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ moe_yf,
    unsigned long long dn_w_stride,
    int hidden, int moe_ni, int dn_rx2
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ Mc5Tfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)e * dn_w_stride;
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    MC5_TFQ5_SWITCH_RATE((uint32_t)dn_rx2, mc5_tfq5_down_body<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, moe_ni, br, nbc));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        mc5_fwht128_warp(y);
        float* dst = moe_yf + (size_t)(p0 + m) * (size_t)hidden + off128;
        dst[lane +  0u] = __fmul_rn(y.x, sv0);
        dst[lane + 32u] = __fmul_rn(y.y, sv1);
        dst[lane + 64u] = __fmul_rn(y.z, sv2);
        dst[lane + 96u] = __fmul_rn(y.w, sv3);
    }
}

// =============================================================================
// 3b. Wide Prefill `BM=64` Blackwell FP8 E4M3 TC (`m16n8k32.e4m3.e4m3`)
//     Reuses hoisted `Mc5Tfq5LaneMeta` + `mc5_tfq5_load_w_cs` + `mc5_tfq5_extract_states_shfl`!
// =============================================================================
template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_decode_b_e4m3_regs(
    uint32_t w_reg0, uint32_t w_reg1,
    const uint8_t* __restrict__ sm_lut8, const Mc5Tfq5LaneMeta<RATE_X2>& lm,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st[8];
    mc5_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = mc5_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = mc5_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    mc5_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = mc5_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = mc5_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

#define MC5_TFQ5_SWITCH_RATE_FP8(RATE_EXPR, ...) \
    do { \
        switch (RATE_EXPR) { \
            case 5u:  { constexpr int R__ = 5; __VA_ARGS__; break; } \
            case 6u:  { constexpr int R__ = 6; __VA_ARGS__; break; } \
            case 7u:  { constexpr int R__ = 7; __VA_ARGS__; break; } \
            case 4u:  { constexpr int R__ = 4; __VA_ARGS__; break; } \
            case 8u:  { constexpr int R__ = 8; __VA_ARGS__; break; } \
            default:  { constexpr int R__ = 3; __VA_ARGS__; break; } \
        } \
    } while (0)

union Mc5Tfq5WideFp8Buf {
    uint32_t a[64 * 36];   // 9,216 B
    float    out[16 * 128]; // 8,192 B (reused in 4-pass epilogue!)
};

struct alignas(16) Mc5Tfq5WideFp8Sm {
    uint8_t           lut8[2048];
    float             x_scale[64];
    Mc5Tfq5WideFp8Buf buf;
};

struct alignas(16) Mc5Tfq5GuWideFp8Sm {
    uint8_t           lut8[2048];
    float             x_scale[64];
    uint16_t          sv[128];
    uint16_t          dsu[128];
    __nv_bfloat16     g_bf16[64 * 128]; // 16,384 B (fused Gate -> Up SwiGLU, kills 7.2 GB/chunk gu_part!)
    Mc5Tfq5WideFp8Buf buf;              // 9,216 B (total = 27.75 KiB -> 3 CTAs/SM!)
};

// 3b-1. Fused pre-rotate `x * {gt_su, up_su} -> FWHT-128 -> amax/448 -> pre-swizzled E4M3` ONCE per (tile, bc)!
//       Reads `x_bf16[tok]` once for both gate and up; eliminates 4x redundant FWHT across `br` blocks!
//       Grid: (hidden / 128, max_tiles, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void mc5_tfq5_prep_gu_fp8(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gt_su,
    const uint16_t* __restrict__ up_su,
    const int32_t* __restrict__ sorted_tok,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    uint32_t* __restrict__ gt_fp8,   // [max_routes, hidden / 4]
    float* __restrict__ gt_sc_out,   // [max_routes, hidden / 128]
    uint32_t* __restrict__ up_fp8,   // [max_routes, hidden / 4]
    float* __restrict__ up_sc_out,   // [max_routes, hidden / 128]
    int hidden
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;
    const int bc  = (int)blockIdx.x;
    const int nbc = hidden >> 7;
    if (bc >= nbc) return;

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ uint16_t sm_gsu[128];
    __shared__ uint16_t sm_usu[128];
    __shared__ float    sm_row[8 * 128];

    if (tid < 128u) {
        const size_t off = (size_t)e * hidden + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&gt_su[off]);
        sm_usu[tid] = __ldg(&up_su[off]);
    }
    __syncthreads();

    const float g0 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane +  0u]));
    const float g1 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 32u]));
    const float g2 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 64u]));
    const float g3 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 96u]));

    const float u0 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane +  0u]));
    const float u1 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 32u]));
    const float u2 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 64u]));
    const float u3 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 96u]));

    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = hidden >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok  = sorted_tok[pair];
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + (size_t)tok * hidden + bc * 128;
        const float x0 = __bfloat162float(xr[lane +  0u]);
        const float x1 = __bfloat162float(xr[lane + 32u]);
        const float x2 = __bfloat162float(xr[lane + 64u]);
        const float x3 = __bfloat162float(xr[lane + 96u]);

        // Gate pre-rotation -> E4M3
        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            mc5_fwht128_warp(v);
            float am = mc5_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) gt_sc_out[(size_t)pair * nbc + bc] = sc;
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            gt_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
        // Up pre-rotation -> E4M3
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            mc5_fwht128_warp(v);
            float am = mc5_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) up_sc_out[(size_t)pair * nbc + bc] = sc;
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            up_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void mc5_tfq5_wide_fp8_gemm_body(
    const uint32_t* __restrict__ W_e,
    const uint16_t* __restrict__ sc_e,
    const uint32_t* __restrict__ act_u32,
    const float* __restrict__ act_sc,
    const uint8_t* __restrict__ sm_lut8,
    float* __restrict__ sm_xsc,
    uint32_t* __restrict__ sm_a,
    float (&acc)[4][8],
    int p0, int cnt, int K, int br
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) sm_xsc[m] = 0.0f;
            sm_a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Mc5Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    // 2-stage software prefetch across both `tc_pair` AND `bc -> bc+1`!
    uint32_t pf0 = (nbc > 0) ? mc5_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)warp * TW, lane) : 0u;
    uint32_t pf1 = (nbc > 0) ? mc5_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane) : 0u;

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair = (size_t)(p0 + m);
            if (lane == 0u) sm_xsc[m] = act_sc[pair * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t cur0 = pf0, cur1 = pf1;
            if (tc_pair + 1u < 4u) {
                const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                pf0 = mc5_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
            } else if (W_nxt != nullptr) {
                pf0 = mc5_tfq5_load_w_cs<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                pf1 = mc5_tfq5_load_w_cs<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
            }
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            mc5_tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_a[ra1 * 36u + tc1 * 4u + t];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
                }
            }
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

// 3b-2. Fused Wide Prefill `BM=64` FP8 TC Gate + Up + FWHT + SwiGLU + `dn_su * FWHT` -> E4M3!
//       Eliminates `d_tfq5_gu_part` (134 MB/layer write + 134 MB/layer read = 7.2 GB/chunk!)
//       AND eliminates `mc5_tfq5_gu_epilogue_fp8` kernel launch!
//       Grid: `(max_tiles, moe_ni / 128, 1)`, Block: `256` (3 CTAs/SM, 27.75 KiB SMEM).
extern "C" __global__ __launch_bounds__(256, 3) void mc5_tfq5_gu_swiglu_wide_fp8(
    const uint32_t* __restrict__ gt_w,
    const uint16_t* __restrict__ gt_sc,
    const uint16_t* __restrict__ gt_sv,
    const uint32_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ up_sv,
    const uint16_t* __restrict__ dn_su,
    const uint8_t* __restrict__ lut_e4m3,
    const uint32_t* __restrict__ gt_fp8,
    const float* __restrict__ gt_sc_in,
    const uint32_t* __restrict__ up_fp8,
    const float* __restrict__ up_sc_in,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    uint32_t* __restrict__ act_fp8,
    float* __restrict__ act_sc,
    unsigned long long gt_w_stride,
    unsigned long long up_w_stride,
    int hidden, int moe_ni, int gt_rx2, int up_rx2
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.y;
    if (br >= nbr) return;

    __shared__ Mc5Tfq5GuWideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    // Pass 1: Gate GEMM -> 4-pass FWHT-128 * gt_sv -> sm.g_bf16[64][128]
    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)e * gt_w_stride;
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        MC5_TFQ5_SWITCH_RATE_FP8((uint32_t)gt_rx2, mc5_tfq5_wide_fp8_gemm_body<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            mc5_fwht128_warp(g);
            __nv_bfloat16* gd = sm.g_bf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    // Pass 2: Up GEMM -> 4-pass FWHT-128 * up_sv + SwiGLU(sm.g_bf16, u) * dn_su -> FWHT-128 -> E4M3!
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)e * up_w_stride;
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        MC5_TFQ5_SWITCH_RATE_FP8((uint32_t)up_rx2, mc5_tfq5_wide_fp8_gemm_body<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&up_sv[idx]);
        sm.dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 96u]));

    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int stride_u32 = moe_ni >> 2;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            float* ys = sm.buf.out + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            mc5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm.g_bf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(mc5_bf16_round(mc5_silu_mul(g0, __fmul_rn(u.x, usv0))), dsu0);
            z.y = __fmul_rn(mc5_bf16_round(mc5_silu_mul(g1, __fmul_rn(u.y, usv1))), dsu1);
            z.z = __fmul_rn(mc5_bf16_round(mc5_silu_mul(g2, __fmul_rn(u.z, usv2))), dsu2);
            z.w = __fmul_rn(mc5_bf16_round(mc5_silu_mul(g3, __fmul_rn(u.w, usv3))), dsu3);
            mc5_fwht128_warp(z);

            float am = mc5_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
            const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            const size_t pair_idx = (size_t)(p0 + base_m + m);
            if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
            ys[lane +  0u] = __fmul_rn(z.x, inv_o);
            ys[lane + 32u] = __fmul_rn(z.y, inv_o);
            ys[lane + 64u] = __fmul_rn(z.z, inv_o);
            ys[lane + 96u] = __fmul_rn(z.w, inv_o);
            __syncwarp();
            const float* vp = ys + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            act_fp8[pair_idx * (size_t)stride_u32 + (size_t)br * 32u + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
        __syncthreads();
    }
}

// 3b-2b. Unfused Wide Prefill `BM=64` FP8 TC Gate + Up (kept for diagnostics/compat).
extern "C" __global__ __launch_bounds__(256, 2) void mc5_tfq5_gu_wide_fp8(
    const uint32_t* __restrict__ gt_w,
    const uint16_t* __restrict__ gt_sc,
    const uint32_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_sc,
    const uint8_t* __restrict__ lut_e4m3,
    const uint32_t* __restrict__ gt_fp8,
    const float* __restrict__ gt_sc_in,
    const uint32_t* __restrict__ up_fp8,
    const float* __restrict__ up_sc_in,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ gu_part,
    unsigned long long gt_w_stride,
    unsigned long long up_w_stride,
    int hidden, int moe_ni, int gt_rx2, int up_rx2
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu  = (int)blockIdx.y / nbr;
    const int br  = (int)blockIdx.y % nbr;
    if (gu >= 2) return;

    __shared__ Mc5Tfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;

    const uint32_t* W_e   = (gu == 0) ? (gt_w  + (size_t)e * gt_w_stride) : (up_w  + (size_t)e * up_w_stride);
    const uint16_t* sc_e  = (gu == 0) ? (gt_sc + (size_t)e * nbr * nbc)   : (up_sc + (size_t)e * nbr * nbc);
    const uint32_t* a_u32 = (gu == 0) ? gt_fp8   : up_fp8;
    const float*    a_sc  = (gu == 0) ? gt_sc_in : up_sc_in;
    const uint32_t  rx2   = (uint32_t)((gu == 0) ? gt_rx2 : up_rx2);

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    MC5_TFQ5_SWITCH_RATE_FP8(rx2, mc5_tfq5_wide_fp8_gemm_body<R__>(
        W_e, sc_e, a_u32, a_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, hidden, br));

    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int r0 = ms * 16 + (int)g;
        const int r1 = r0 + 8;
        if (r0 < cnt) {
            float* dst = gu_part + ((size_t)(p0 + r0) * 2 + (size_t)gu) * (size_t)moe_ni + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][0], acc[ms][1]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][4], acc[ms][5]);
        }
        if (r1 < cnt) {
            float* dst = gu_part + ((size_t)(p0 + r1) * 2 + (size_t)gu) * (size_t)moe_ni + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][2], acc[ms][3]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][6], acc[ms][7]);
        }
    }
}

// 3b-3. Wide Prefill Epilogue (`sk_n == 1`): Inverse FWHT-128 + SwiGLU + `dn_su * FWHT-128` -> pre-swizzled E4M3!
//       Grid: `(max_tiles, moe_ni / 128, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void mc5_tfq5_gu_epilogue_fp8(
    const float* __restrict__ gu_part,
    const uint16_t* __restrict__ gt_sv,
    const uint16_t* __restrict__ up_sv,
    const uint16_t* __restrict__ dn_su,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    uint32_t* __restrict__ act_fp8,
    float* __restrict__ act_sc,
    int moe_ni
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br  = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;

    __shared__ uint16_t sm_gsv[128], sm_usv[128], sm_dsu[128];
    __shared__ float    sm_row[8 * 128];
    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm_gsv[tid] = __ldg(&gt_sv[idx]);
        sm_usv[tid] = __ldg(&up_sv[idx]);
        sm_dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();

    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm_gsv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm_gsv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm_gsv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm_gsv[lane + 96u]));

    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm_usv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm_usv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm_usv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm_usv[lane + 96u]));

    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 96u]));

    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = moe_ni >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const size_t pair_idx = (size_t)(p0 + m);
        const float* pg = gu_part + (pair_idx * 2 + 0) * (size_t)moe_ni + off128;
        const float* pu = gu_part + (pair_idx * 2 + 1) * (size_t)moe_ni + off128;
        float4 g = make_float4(pg[lane + 0u], pg[lane + 32u], pg[lane + 64u], pg[lane + 96u]);
        float4 u = make_float4(pu[lane + 0u], pu[lane + 32u], pu[lane + 64u], pu[lane + 96u]);
        mc5_fwht128_warp(g);
        mc5_fwht128_warp(u);

        float4 z;
        z.x = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.x, gsv0), __fmul_rn(u.x, usv0))), dsu0);
        z.y = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.y, gsv1), __fmul_rn(u.y, usv1))), dsu1);
        z.z = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.z, gsv2), __fmul_rn(u.z, usv2))), dsu2);
        z.w = __fmul_rn(mc5_bf16_round(mc5_silu_mul(__fmul_rn(g.w, gsv3), __fmul_rn(u.w, usv3))), dsu3);
        mc5_fwht128_warp(z);

        float am = mc5_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
        const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        wrow[lane +  0u] = __fmul_rn(z.x, inv_o);
        wrow[lane + 32u] = __fmul_rn(z.y, inv_o);
        wrow[lane + 64u] = __fmul_rn(z.z, inv_o);
        wrow[lane + 96u] = __fmul_rn(z.w, inv_o);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        act_fp8[pair_idx * stride_u32 + br * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
        __syncwarp();
    }
}

// 3b-4. Wide Prefill `BM=64` FP8 TC Down + In-Place 4-Pass FWHT-128 * `dn_sv` Epilogue:
//       Grid: `(max_tiles, hidden / 128, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256, 2) void mc5_tfq5_down_wide_fp8(
    const uint32_t* __restrict__ dn_w,
    const uint16_t* __restrict__ dn_sc,
    const uint16_t* __restrict__ dn_sv,
    const uint8_t* __restrict__ lut_e4m3,
    const uint32_t* __restrict__ act_fp8,
    const float* __restrict__ act_sc,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ moe_yf,
    unsigned long long dn_w_stride,
    int hidden, int moe_ni, int dn_rx2
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br  = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ Mc5Tfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)e * dn_w_stride;
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    MC5_TFQ5_SWITCH_RATE_FP8((uint32_t)dn_rx2, mc5_tfq5_wide_fp8_gemm_body<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            mc5_fwht128_warp(y);
            float* dst = moe_yf + (size_t)(p0 + base_m + m) * (size_t)hidden + off128;
            dst[lane +  0u] = __fmul_rn(y.x, sv0);
            dst[lane + 32u] = __fmul_rn(y.y, sv1);
            dst[lane + 64u] = __fmul_rn(y.z, sv2);
            dst[lane + 96u] = __fmul_rn(y.w, sv3);
        }
        __syncthreads();
    }
}

// 3b-5. Fused Q16.15 Deterministic Atomic Combine `BM=64` FP8 TC Down:
//       Eliminates 268 MB/layer write + 268 MB/layer read of `d_moe_yf` (= 14.5 GB/chunk DRAM!)
//       with bit-exact commutative integer `red.global.add.s32` into L2-hot 16 MiB `out_q1615`!
//       Grid: `(max_tiles, hidden / 128, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256, 3) void mc5_tfq5_down_wide_fp8_q1615(
    const uint32_t* __restrict__ dn_w,
    const uint16_t* __restrict__ dn_sc,
    const uint16_t* __restrict__ dn_sv,
    const uint8_t* __restrict__ lut_e4m3,
    const uint32_t* __restrict__ act_fp8,
    const float* __restrict__ act_sc,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    int32_t* __restrict__ out_q1615,
    unsigned long long dn_w_stride,
    int hidden, int moe_ni, int dn_rx2
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br  = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ Mc5Tfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)e * dn_w_stride;
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    MC5_TFQ5_SWITCH_RATE_FP8((uint32_t)dn_rx2, mc5_tfq5_wide_fp8_gemm_body<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            mc5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);
            // Q16.15 fixed-point: 16 experts * 4095 * 32768 = 2,146,959,360 < INT32_MAX (0 overflow!)
            const int32_t q0 = __float2int_rn(__fmul_rn(fminf(fmaxf(y0, -4095.0f), 4095.0f), 32768.0f));
            const int32_t q1 = __float2int_rn(__fmul_rn(fminf(fmaxf(y1, -4095.0f), 4095.0f), 32768.0f));
            const int32_t q2 = __float2int_rn(__fmul_rn(fminf(fmaxf(y2, -4095.0f), 4095.0f), 32768.0f));
            const int32_t q3 = __float2int_rn(__fmul_rn(fminf(fmaxf(y3, -4095.0f), 4095.0f), 32768.0f));
            int32_t* dst = out_q1615 + (size_t)tok * (size_t)hidden + off128;
            asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane +  0u), "r"(q0) : "memory");
            asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 32u), "r"(q1) : "memory");
            asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 64u), "r"(q2) : "memory");
            asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 96u), "r"(q3) : "memory");
        }
        __syncthreads();
    }
}

// =============================================================================
// 4. Raw BF16 Grouped MoE Reference Kernels (for `/models/MiniCPM5-15B-A2.5B` parity!)
//    Weights stored in exact B32 BF16 layout per expert:
//      `gt_w, up_w`: `[num_local_e][moe_ni/16][hidden/32][512]` u16
//      `dn_w`:       `[num_local_e][hidden/16][moe_ni/32][512]` u16
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) mc5_bf16_moe_gu_swiglu(
    const uint16_t* __restrict__ gt_w,
    const uint16_t* __restrict__ up_w,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ sorted_tok,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    uint16_t* __restrict__ act_bf16,     // [local_routes, moe_ni] BF16
    int hidden, int moe_ni
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int ntile = (int)blockIdx.y * 8 + warp; // 16 output rows per warp -> 128 rows per CTA
    const int ntiles = moe_ni >> 4;
    if (ntile >= ntiles) return;

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int G = hidden >> 5;
    const size_t e_stride = (size_t)ntiles * G * 512;
    const uint16_t* gw = gt_w + (size_t)e * e_stride + (size_t)ntile * G * 512;
    const uint16_t* uw = up_w + (size_t)e * e_stride + (size_t)ntile * G * 512;

    const int ta = sorted_tok[p0 + min(gid, cnt - 1)];
    const int tb = sorted_tok[p0 + min(gid + 8, cnt - 1)];
    const uint16_t* xa = x_bf16 + (size_t)ta * hidden + 8 * tig;
    const uint16_t* xb = x_bf16 + (size_t)tb * hidden + 8 * tig;

    float g0[4]={0,0,0,0}, g1[4]={0,0,0,0}, u0[4]={0,0,0,0}, u1[4]={0,0,0,0};
    for (int g = 0; g < G; ++g) {
        const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
        const uint16_t* gbg = gw + (size_t)g * 512;
        const uint16_t* ubg = uw + (size_t)g * 512;
        mc5_bf_group(g0, a, b, mc5_ldw4(gbg + lane * 8));
        mc5_bf_group(g1, a, b, mc5_ldw4(gbg + 256 + lane * 8));
        mc5_bf_group(u0, a, b, mc5_ldw4(ubg + lane * 8));
        mc5_bf_group(u1, a, b, mc5_ldw4(ubg + 256 + lane * 8));
    }

    const int n0 = ntile * 16 + 2 * tig, n1 = n0 + 8;
    auto pack2 = [](float x, float y) -> uint32_t {
        const __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&p);
    };
    if (gid < cnt) {
        uint16_t* dst = act_bf16 + (size_t)(p0 + gid) * moe_ni;
        *reinterpret_cast<uint32_t*>(dst + n0) = pack2(mc5_silu_mul(g0[0], u0[0]), mc5_silu_mul(g0[1], u0[1]));
        *reinterpret_cast<uint32_t*>(dst + n1) = pack2(mc5_silu_mul(g1[0], u1[0]), mc5_silu_mul(g1[1], u1[1]));
    }
    if (gid + 8 < cnt) {
        uint16_t* dst = act_bf16 + (size_t)(p0 + gid + 8) * moe_ni;
        *reinterpret_cast<uint32_t*>(dst + n0) = pack2(mc5_silu_mul(g0[2], u0[2]), mc5_silu_mul(g0[3], u0[3]));
        *reinterpret_cast<uint32_t*>(dst + n1) = pack2(mc5_silu_mul(g1[2], u1[2]), mc5_silu_mul(g1[3], u1[3]));
    }
}

extern "C" __global__ void __launch_bounds__(256) mc5_bf16_moe_down(
    const uint16_t* __restrict__ dn_w,
    const uint16_t* __restrict__ act_bf16,
    const Mc5MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ moe_yf,          // [local_routes, hidden] F32
    int hidden, int moe_ni
) {
    MC5_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int ntile = (int)blockIdx.y * 8 + warp;
    const int ntiles = hidden >> 4;
    if (ntile >= ntiles) return;

    const Mc5MoeTile tile = tiles[tid_tile];
    const int e = tile.expert_id, p0 = tile.tok_off, cnt = tile.tok_cnt;
    const int G = moe_ni >> 5;
    const uint16_t* dw = dn_w + ((size_t)e * ntiles + ntile) * G * 512;

    const int ra = p0 + min(gid, cnt - 1);
    const int rb = p0 + min(gid + 8, cnt - 1);
    const uint16_t* xa = act_bf16 + (size_t)ra * moe_ni + 8 * tig;
    const uint16_t* xb = act_bf16 + (size_t)rb * moe_ni + 8 * tig;

    float d0[4]={0,0,0,0}, d1[4]={0,0,0,0};
    for (int g = 0; g < G; ++g) {
        const uint4 a = mc5_lda4(xa + g * 32), b = mc5_lda4(xb + g * 32);
        const uint16_t* bg = dw + (size_t)g * 512;
        mc5_bf_group(d0, a, b, mc5_ldw4(bg + lane * 8));
        mc5_bf_group(d1, a, b, mc5_ldw4(bg + 256 + lane * 8));
    }

    const int n0 = ntile * 16 + 2 * tig, n1 = n0 + 8;
    if (gid < cnt) {
        float* dst = moe_yf + (size_t)(p0 + gid) * hidden;
        *reinterpret_cast<float2*>(dst + n0) = make_float2(d0[0], d0[1]);
        *reinterpret_cast<float2*>(dst + n1) = make_float2(d1[0], d1[1]);
    }
    if (gid + 8 < cnt) {
        float* dst = moe_yf + (size_t)(p0 + gid + 8) * hidden;
        *reinterpret_cast<float2*>(dst + n0) = make_float2(d0[2], d0[3]);
        *reinterpret_cast<float2*>(dst + n1) = make_float2(d1[2], d1[3]);
    }
}
