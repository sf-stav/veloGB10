// =============================================================================
// gpu_batch/16_moe_tfq5.cuh — Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5 SwiGLU)
// Blackwell `sm_121a` Grouped Tensor-Core MoE Kernels for `GpuModel`
// (Qwen4-35B-A3B `Asym-TFQ5` 5-tier quality ladder: `rate_x2 in {3..10}` ->
// `1.50..5.00 bpw`, `ultra-4.00`, `pro-3.33`, `asym-3.00`, `compact-2.67`, `eco-2.33`).
//   - 100% GPU-resident & CUDA-Graph-capturable across `M <= MAX_VERIFY` (decode & MTP verify),
//     plus handles wide prefill (`M <= 512` per chunk) via multi-16-row tiles!
//   - Strictly 0 `.local` stack frames (verified by `parity_guards::ptx_local_spill_ratchet`).
//   - Fixed-order `sk = 0..sk_n-1` Split-K reduction and `k = 0..K-1` combine ->
//     `0.000000e0` batch-invariant!
// =============================================================================
#pragma once

__device__ __forceinline__ uint32_t tfq5_ldw1_l1(const void* p) {
    uint32_t v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// Phase P1: Coalesced 1-Load Cache-Streaming + Warp-Shuffle PWV5 Decoder (for all RATE_X2 <= 8).
__device__ __forceinline__ uint32_t tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t tfq5_load_w_cs(const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? tfq5_ld_cs_u32(&w[lane]) : 0u;
}

// Phase P2: L2-cached weight load for wide prefill where each expert has multiple tiles (4-6 tiles @ 8K)
// running back-to-back — prevents evicting expert weights between tiles!
template <int RATE_X2>
__device__ __forceinline__ uint32_t tfq5_load_w_l2(const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? __ldg(&w[lane]) : 0u;
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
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

__device__ __forceinline__ uint32_t tfq5_pack4_u8(
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
struct GbTfq5LaneMeta {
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
__device__ __forceinline__ void tfq5_extract_states_shfl(
        uint32_t w_reg, const GbTfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = GbTfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (GbTfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_unpack_fp16_shfl(
        uint32_t w_reg, const uint16_t* __restrict__ sm_lut,
        const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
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
__device__ __forceinline__ void tfq5_decode_b_e4m3_regs(
        uint32_t w_reg0, uint32_t w_reg1,
        const uint8_t* __restrict__ sm_lut8, const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

// Full 2x-rate SM121a FP8 MMA pair (16x16x32) via `kind::mxf8f6f4` with unit UE8M0 scales (0x7F = 1.0).
__device__ __forceinline__ void tfq5_mma_mx8_16x16x32(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi) {
    const uint32_t unit_sf = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
}

__device__ __forceinline__ float tfq5_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float tfq5_silu_mul(float g, float u) {
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, __expf(-g))), u);
}

__device__ __forceinline__ void tfq5_fwht128_warp(float4& v) {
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

template <int RATE_X2>
__device__ __forceinline__ void tfq5_load_lane_words(
        const uint32_t* __restrict__ w, uint32_t lane,
        uint32_t& t0, uint32_t& t1, uint32_t& t2) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? tfq5_ldw1_l1(&w[widx - 1u]) : 0u);
    t1 = ((widx + 1u) <= NW) ? tfq5_ldw1_l1(&w[widx]) : 0u;
    t2 = ((widx + 2u) <= NW) ? tfq5_ldw1_l1(&w[widx + 1u]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_unpack_lane_words_fp16(
        uint32_t t0, uint32_t t1, uint32_t t2,
        const uint16_t* __restrict__ sm_lut, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t off = b0 & 31u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    uint32_t st0 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st1 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st2 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st3 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st4 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st5 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st6 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st7 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    const uint32_t h0 = sm_lut[(st0 * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st1 * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st2 * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st3 * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st4 * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st5 * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st6 * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st7 * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16(
        float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane) {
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
__device__ __forceinline__ void tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)warp * TW, lane, c0, c1, c2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        if (tc8 + 1u < 8u) {
            tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 1u) + warp) * TW, lane, n0, n1, n2);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_unpack_lane_words_fp16<RATE_X2>(c0, c1, c2, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        c0 = n0; c1 = n1; c2 = n2;
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_mma_block_fp16_cs(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane, const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& pf0, uint32_t& pf1, const uint32_t* __restrict__ W_nxt) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        const uint32_t cur = pf0;
        pf0 = pf1;
        if (tc8 + 2u < 8u) {
            pf1 = tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
        } else if (W_nxt != nullptr) {
            pf1 = tfq5_load_w_cs<RATE_X2>(W_nxt + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_unpack_fp16_shfl<RATE_X2>(cur, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

#define GB_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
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

// 2-stage double-buffered SMEM (`a[2][16*136]`) -> cuts barriers 2-3x! (12.6 KiB -> 6 CTAs/SM!)
union GbTfq5SmBuf {
    __half a[2][16 * 136];
    float  out[16 * 128];
};

struct alignas(16) GbTfq5Sm {
    uint16_t    lut[2048];
    float       sc[2][16];
    GbTfq5SmBuf buf;
};

// 0. GPU-Resident Grouped-Tile Builder for Routed MoE (`tfq5_moe_build_tiles_b`)
//    Filters `topk_idx[M, K]` to rank's EP slice `[e0, e1)` (`E_local = e1 - e0 <= 512`),
//    packs active `(tok, k_slot)` pairs contiguously by local expert `0..E_local-1`, and
//    emits 16-row MMA tiles `(tile_e, tile_off, tile_cnt)` + `total_tiles[0]`.
//    Grid: `(1, 1, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_b(
        const int* __restrict__ topk_idx,         // [M, K]
        int* __restrict__ sorted_tok,             // [M * K]
        int* __restrict__ pair_pos,               // [M * K] (-1 if off-rank expert)
        int* __restrict__ tile_e,                 // [max_tiles]
        int* __restrict__ tile_off,               // [max_tiles]
        int* __restrict__ tile_cnt,               // [max_tiles]
        int* __restrict__ total_tiles,            // [1]
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 15) >> 4;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            pair_pos[p] = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 15) >> 4;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 16;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(16, c - sub);
            }
        }
    }
}

// 1. Joint Gate + Up Split-K Tensor-Core Pass (`tfq5_moe_gu_part_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_gu_part_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ su_e,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        GbTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int hidden, int br, int nbc, int bc0, int bc1) {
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
    GbTfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (bc0 < bc1) {
            const uint32_t* W0 = W_rb + (size_t)bc0 * (64ull * TW);
            pf0 = tfq5_load_w_cs<RATE_X2>(W0 + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_cs<RATE_X2>(W0 + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];

        const uint16_t rsu0 = __ldg(&su_e[bc * 128 + (int)lane +  0]);
        const uint16_t rsu1 = __ldg(&su_e[bc * 128 + (int)lane + 32]);
        const uint16_t rsu2 = __ldg(&su_e[bc * 128 + (int)lane + 64]);
        const uint16_t rsu3 = __ldg(&su_e[bc * 128 + (int)lane + 96]);
        const float su0 = __half2float(*reinterpret_cast<const __half*>(&rsu0));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&rsu1));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&rsu2));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&rsu3));

        for (int m = (int)warp; m < cnt; m += 8) {
            const int tok = sorted_tok[p0 + m];
            const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = tfq5_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sm_sc[m] = sc_a;
            __half* dst = sm_a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        __syncthreads();

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        if constexpr (RATE_X2 <= 8) {
            const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
            tfq5_mma_block_fp16_cs<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane, lm, pf0, pf1, W_nxt);
        } else {
            tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane);
        }

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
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

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_gu_part_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_su,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_su,
        const uint16_t* __restrict__ lut_fp16,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2,
        int sk_n) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    const int sk = (int)blockIdx.z;
    if (gu >= 2 || sk >= sk_n) return;

    const int bc0 = (sk * nbc) / sk_n;
    const int bc1 = ((sk + 1) * nbc) / sk_n;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (size_t)__ldg(&gt_word_offs[e]))
        : (up_w + (size_t)__ldg(&up_word_offs[e]));
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0)
        ? (gt_su + (size_t)e * hidden)
        : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? __ldg(&gt_rx2[e]) : __ldg(&up_rx2[e]));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE(rx2, tfq5_gu_part_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, cnt, hidden, br, nbc, bc0, bc1));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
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
extern "C" __global__ __launch_bounds__(128) void tfq5_moe_gu_epilogue_b(
        const float* __restrict__ gu_part,
        const uint16_t* __restrict__ gt_sv,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __half* __restrict__ act_rot,
        float* __restrict__ act_sc,
        int moe_ni, int sk_n) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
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
            g.x = __fadd_rn(g.x, pg[lane +  0u]);
            g.y = __fadd_rn(g.y, pg[lane + 32u]);
            g.z = __fadd_rn(g.z, pg[lane + 64u]);
            g.w = __fadd_rn(g.w, pg[lane + 96u]);
            u.x = __fadd_rn(u.x, pu[lane +  0u]);
            u.y = __fadd_rn(u.y, pu[lane + 32u]);
            u.z = __fadd_rn(u.z, pu[lane + 64u]);
            u.w = __fadd_rn(u.w, pu[lane + 96u]);
        }
        tfq5_fwht128_warp(g);
        tfq5_fwht128_warp(u);

        const float gx0 = __fmul_rn(g.x, gsv0), ux0 = __fmul_rn(u.x, usv0);
        const float gx1 = __fmul_rn(g.y, gsv1), ux1 = __fmul_rn(u.y, usv1);
        const float gx2 = __fmul_rn(g.z, gsv2), ux2 = __fmul_rn(u.z, usv2);
        const float gx3 = __fmul_rn(g.w, gsv3), ux3 = __fmul_rn(u.w, usv3);

        float4 z;
        z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx0, ux0))), dsu0);
        z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx1, ux1))), dsu1);
        z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx2, ux2))), dsu2);
        z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx3, ux3))), dsu3);
        tfq5_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = tfq5_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        __half* dst = act_rot + pair_idx * (size_t)moe_ni + off128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(z.x, inv_o));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(z.y, inv_o));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(z.z, inv_o));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(z.w, inv_o));
    }
}

// 3. Down Projection Tensor-Core Pass (`tfq5_moe_down_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_down_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        GbTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int moe_ni, int br, int nbc) {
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
    GbTfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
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

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        if constexpr (RATE_X2 <= 8) {
            const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
            tfq5_mma_block_fp16_cs<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane, lm, pf0, pf1, W_nxt);
        } else {
            tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane);
        }

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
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

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_down_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ GbTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e = dn_w + (size_t)__ldg(&dn_word_offs[e]);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_body<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, moe_ni, br, nbc));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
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
        tfq5_fwht128_warp(y);
        float* dst = moe_yf + (size_t)(p0 + m) * (size_t)hidden + off128;
        dst[lane +  0u] = __fmul_rn(y.x, sv0);
        dst[lane + 32u] = __fmul_rn(y.y, sv1);
        dst[lane + 64u] = __fmul_rn(y.z, sv2);
        dst[lane + 96u] = __fmul_rn(y.w, sv3);
    }
}

// 4. Deterministic Weighted Combine -> BF16 `[D, M]` (`tfq5_moe_combine_bf16_b`)
//    Sums `k = 0..K-1` in fixed ascending slot order (0.000000e0 batch-invariant!).
//    Grid: `(ceil(D / 256), M, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_combine_bf16_b(
        const float* __restrict__ Yf,             // [M * K, D]
        const int* __restrict__ pair_pos,         // [M * K]
        const float* __restrict__ topk_w,         // [M, K]
        __nv_bfloat16* __restrict__ out_bf16,     // [D, M] (token m at m*D + d)
        int M, int D, int K) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= D || m >= M) return;

    float sum = 0.0f;
    const size_t base = (size_t)m * K;
    for (int k = 0; k < K; ++k) {
        const int p = pair_pos[base + k];
        if (p >= 0) {
            sum = __fmaf_rn(topk_w[base + k], Yf[(size_t)p * D + d], sum);
        }
    }
    out_bf16[(size_t)m * D + d] = f2b(sum);
}

// =============================================================================
// 5. Phase Q2: Wide Prefill (`BM = 64` Rows/Tile) — Blackwell FP8 E4M3 TC
//    Ports Ergo's `m16n8k32.row.col.f32.e4m3.e4m3.f32` wide prefill (4x fewer
//    expert weight DRAM reads at CHUNK_M=4096 + 2x SM121a Tensor Core throughput,
//    0 .local spills). Used ONLY for `batch > MAX_VERIFY`; decode/verify keep
//    the exact FP16 `BM = 16` path (`0.000000e0` batch invariance).
// =============================================================================

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_lane_states(
        const uint32_t* __restrict__ w, uint32_t lane, uint32_t (&st)[8]) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? tfq5_ldw1_l1(&w[widx - 1u]) : 0u);
    const uint32_t t1 = ((widx + 1u) <= NW) ? tfq5_ldw1_l1(&w[widx]) : 0u;
    const uint32_t t2 = ((widx + 2u) <= NW) ? tfq5_ldw1_l1(&w[widx + 1u]) : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e4m3_pair(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut8, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st0[8], st1[8];
    tfq5_decode_lane_states<RATE_X2>(w0, lane, st0);
    tfq5_decode_lane_states<RATE_X2>(w1, lane, st1);
    b0_lo =  static_cast<uint32_t>(sm_lut8[(st0[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[3] * 0x61C88647u) >> 21]) << 24);
    b0_hi =  static_cast<uint32_t>(sm_lut8[(st0[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[7] * 0x61C88647u) >> 21]) << 24);
    b1_lo =  static_cast<uint32_t>(sm_lut8[(st1[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[3] * 0x61C88647u) >> 21]) << 24);
    b1_hi =  static_cast<uint32_t>(sm_lut8[(st1[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[7] * 0x61C88647u) >> 21]) << 24);
}

union GbTfq5WideFp8SmBuf {
    uint32_t a[64 * 36];
    float    out[32 * 128];
};

struct alignas(16) GbTfq5WideFp8Sm {
    uint8_t  lut8[2048];
    __half   su[128];
    float    x_scale[64];
    float    row[8 * 128];
    GbTfq5WideFp8SmBuf buf;
};

// 5a. BM=64 Grouped-Tile Builder for Wide Prefill (`tfq5_moe_build_tiles_bm64_b`)
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm64_b(
        const int* __restrict__ topk_idx,
        int* __restrict__ sorted_tok,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 63) >> 6;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            pair_pos[p] = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 63) >> 6;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 64;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(64, c - sub);
            }
        }
    }
}

// 5b. Wide BM=64 FP8 Gate/Up Pass (`tfq5_moe_gu_wide_fp8_b`, sk_n = 1)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_gu_wide_fp8_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ su_e,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        GbTfq5WideFp8Sm& sm,
        float (&acc)[4][8],
        int p0, int nb, int hidden, int br, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    float* const wrow = sm.row + warp * 128u;
    const uint32_t* W_rb = W_e + (size_t)br * (size_t)nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * (size_t)nbc;

    for (int bc = 0; bc < nbc; ++bc) {
        if (tid < 128u) {
            const uint16_t raw = __ldg(&su_e[bc * 128 + (int)tid]);
            sm.su[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        __syncthreads();

        const float su0 = __half2float(sm.su[lane +  0u]);
        const float su1 = __half2float(sm.su[lane + 32u]);
        const float su2 = __half2float(sm.su[lane + 64u]);
        const float su3 = __half2float(sm.su[lane + 96u]);

        for (int m = (int)warp; m < 64; m += 8) {
            if (m < nb) {
                const int tok = sorted_tok[p0 + m];
                const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
                float4 v;
                v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
                v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
                v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
                v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
                tfq5_fwht128_warp(v);
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = tfq5_warp_max(am);
                const float x_sc = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                const float inv_x = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                if (lane == 0u) sm.x_scale[m] = x_sc;
                wrow[lane +  0u] = __fmul_rn(v.x, inv_x);
                wrow[lane + 32u] = __fmul_rn(v.y, inv_x);
                wrow[lane + 64u] = __fmul_rn(v.z, inv_x);
                wrow[lane + 96u] = __fmul_rn(v.w, inv_x);
                __syncwarp();
                const float* vp = wrow + tc8_l * 16u;
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                sm.buf.a[m * 36 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            } else {
                if (lane == 0u) sm.x_scale[m] = 0.0f;
                sm.buf.a[m * 36 + lane] = 0u;
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.buf.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.buf.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.buf.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.buf.a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_gu_wide_fp8_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_su,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_su,
        const uint8_t* __restrict__ lut_e4m3,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int nb = tile_cnt[tid_tile];
    if (nb <= 0) return;

    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    if (gu >= 2) return;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (size_t)__ldg(&gt_word_offs[e]))
        : (up_w + (size_t)__ldg(&up_word_offs[e]));
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0)
        ? (gt_su + (size_t)e * hidden)
        : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? __ldg(&gt_rx2[e]) : __ldg(&up_rx2[e]));

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    GB_TFQ5_SWITCH_RATE(rx2, tfq5_gu_wide_fp8_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, nb, hidden, br, nbc));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const int off128 = br * 128;

    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm.buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm.buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm.buf.out + rp * 128;
            float* dst = gu_part + ((size_t)(p0 + m_base + rp) * 2 + (size_t)gu) * (size_t)moe_ni + off128;
            dst[lane +  0u] = ys[lane +  0u];
            dst[lane + 32u] = ys[lane + 32u];
            dst[lane + 64u] = ys[lane + 64u];
            dst[lane + 96u] = ys[lane + 96u];
        }
        __syncthreads();
    }
}

// 5c. Wide Epilogue: Inverse FWHT-128 + BF16 SwiGLU + `dn_su * FWHT-128` -> pre-swizzled E4M3 u32
extern "C" __global__ __launch_bounds__(128) void tfq5_moe_gu_epilogue_fp8_b(
        const float* __restrict__ gu_part,
        const uint16_t* __restrict__ gt_sv,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_rot_u32,
        float* __restrict__ act_sc,
        int moe_ni) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    __shared__ float sm_row[4 * 128];
    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;
    const int stride_u32 = moe_ni >> 2;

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

    float* const wrow = sm_row + warp * 128u;
    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        const float* pg = gu_part + (pair_idx * 2 + 0) * (size_t)moe_ni + off128;
        const float* pu = gu_part + (pair_idx * 2 + 1) * (size_t)moe_ni + off128;
        float4 g = make_float4(pg[lane + 0u], pg[lane + 32u], pg[lane + 64u], pg[lane + 96u]);
        float4 u = make_float4(pu[lane + 0u], pu[lane + 32u], pu[lane + 64u], pu[lane + 96u]);
        tfq5_fwht128_warp(g);
        tfq5_fwht128_warp(u);

        const float gx0 = __fmul_rn(g.x, gsv0), ux0 = __fmul_rn(u.x, usv0);
        const float gx1 = __fmul_rn(g.y, gsv1), ux1 = __fmul_rn(u.y, usv1);
        const float gx2 = __fmul_rn(g.z, gsv2), ux2 = __fmul_rn(u.z, usv2);
        const float gx3 = __fmul_rn(g.w, gsv3), ux3 = __fmul_rn(u.w, usv3);

        float4 z;
        z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx0, ux0))), dsu0);
        z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx1, ux1))), dsu1);
        z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx2, ux2))), dsu2);
        z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx3, ux3))), dsu3);
        tfq5_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = tfq5_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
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
        uint32_t* dst = act_rot_u32 + pair_idx * (size_t)stride_u32 + (size_t)br * 32u;
        dst[lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

// 5d. Wide BM=64 FP8 Down Pass (`tfq5_moe_down_wide_fp8_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_down_wide_fp8_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_rot_u32,
        const float* __restrict__ act_sc,
        GbTfq5WideFp8Sm& sm,
        float (&acc)[4][8],
        int p0, int nb, int moe_ni, int br, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int stride_u32 = moe_ni >> 2;
    const uint32_t* W_rb = W_e + (size_t)br * (size_t)nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * (size_t)nbc;

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < 64; m += 8) {
            if (m < nb) {
                const size_t pair_idx = (size_t)(p0 + m);
                if (lane == 0u) sm.x_scale[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
                sm.buf.a[m * 36 + lane] = act_rot_u32[pair_idx * (size_t)stride_u32 + (size_t)bc * 32u + lane];
            } else {
                if (lane == 0u) sm.x_scale[m] = 0.0f;
                sm.buf.a[m * 36 + lane] = 0u;
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.buf.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.buf.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.buf.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.buf.a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_down_wide_fp8_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_rot_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ GbTfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int nb = tile_cnt[tid_tile];
    if (nb <= 0) return;

    const int nbc = moe_ni >> 7;
    const uint32_t* W_e = dn_w + (size_t)__ldg(&dn_word_offs[e]);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_wide_fp8_body<R__>(
        W_e, sc_e, act_rot_u32, act_sc, sm, acc, p0, nb, moe_ni, br, nbc));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
    const int off128 = br * 128;

    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm.buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm.buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm.buf.out + rp * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(y);
            float* dst = moe_yf + (size_t)(p0 + m_base + rp) * (size_t)hidden + off128;
            dst[lane +  0u] = __fmul_rn(y.x, sv0);
            dst[lane + 32u] = __fmul_rn(y.y, sv1);
            dst[lane + 64u] = __fmul_rn(y.z, sv2);
            dst[lane + 96u] = __fmul_rn(y.w, sv3);
        }
        __syncthreads();
    }
}

// =============================================================================
// 6. Phase P1 Track A: Zero-Scratch Fused BM=64 2x-Rate SM121a FP8 TC Prefill
//    - 1-load coalesced `cs+shfl32` + 2-stage software prefetch (`RATE_X2 <= 8`)
//    - Full 2x-rate Blackwell `kind::mxf8f6f4` FP8 MMA (`sfa=sfb=0x7F7F7F7F`)
//    - Pre-rotate/quantize `X` ONCE (`tfq5_moe_prep_gu_fp8_b`, kills 8x redundancy)
//    - Fused Gate+Up+FWHT+SwiGLU+E4M3 (`3 CTAs/SM`, kills 10.7 GB/chunk `gu_part`!)
//    - Fused Down+FWHT+`red.relaxed.gpu.global.add.noftz.bf16x2` (`3 CTAs/SM`,
//      kills 21.4 GB/chunk `moe_yf` + `combine` launch!)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm64_wt_b(
        const int* __restrict__ topk_idx,
        const float* __restrict__ topk_wt,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 63) >> 6;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            sorted_wt[dst]  = topk_wt[p];
            pair_pos[p]     = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 63) >> 6;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 64;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(64, c - sub);
            }
        }
    }
}

// 6a. Pre-rotate `x * {gt_su, up_su} -> FWHT-128 -> amax/448 -> pre-swizzled E4M3` ONCE per (tile, bc)!
//     Phase P5: L2-hot grid `(max_tiles, nbc, 1)` so every SM wave shares ONE 2.0 MiB `x_bf16` `bc` slice
//     (100% L2 hit across all 8 expert copies!) + `__stcs` streaming stores so 256 MiB FP8 writes never evict L2!
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_prep_gu_fp8_b(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint16_t* __restrict__ gt_su,
        const uint16_t* __restrict__ up_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ gt_fp8,
        float* __restrict__ gt_sc_out,
        uint32_t* __restrict__ up_fp8,
        float* __restrict__ up_sc_out,
        int hidden) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbc = hidden >> 7;
    const int bc = (int)blockIdx.y;
    if (bc >= nbc) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ int      sm_tok[64];
    __shared__ uint16_t sm_gsu[128];
    __shared__ uint16_t sm_usu[128];
    __shared__ float    sm_row[8 * 132];

    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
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

    float* wrow = sm_row + warp * 132u;
    const int stride_u32 = hidden >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok  = sm_tok[m];
        const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
        const float x0 = __bfloat162float(__ldg(&xr[lane +  0u]));
        const float x1 = __bfloat162float(__ldg(&xr[lane + 32u]));
        const float x2 = __bfloat162float(__ldg(&xr[lane + 64u]));
        const float x3 = __bfloat162float(__ldg(&xr[lane + 96u]));

        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            tfq5_fwht128_warp(v);
            float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&gt_sc_out[(size_t)pair * nbc + bc], sc);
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
            __stcs(&gt_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            tfq5_fwht128_warp(v);
            float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&up_sc_out[(size_t)pair * nbc + bc], sc);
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
            __stcs(&up_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
    }
}

union GbTfq5FastWideBuf {
    uint32_t a[2][64 * 36]; // 18,432 B (double-buffered cp.async sm_a!)
    float    out[16 * 128]; // 8,192 B (4-pass epilogue)
};

struct alignas(16) GbTfq5GuFusedWideSm {
    uint8_t           lut8[2048];
    float             x_scale[2][64];
    uint16_t          sv[128];
    uint16_t          dsu[128];
    __nv_bfloat16     g_bf16[64 * 128]; // 16,384 B (total = 37.0 KiB -> 2 CTAs/SM!)
    GbTfq5FastWideBuf buf;
};

struct alignas(16) GbTfq5DnFusedWideSm {
    uint8_t           lut8[2048];
    float             x_scale[2][64];
    GbTfq5FastWideBuf buf;              // 21.0 KiB -> 3 CTAs/SM!
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_a)[64 * 36],
        float (&acc)[4][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f; }
            sm_a[0][m * 36 + lane] = 0u;
            sm_a[1][m * 36 + lane] = 0u;
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if ((int)tid < cnt) {
            sm_xsc[st][tid] = act_sc[(size_t)(p0 + (int)tid) * nbc + bc];
        }
        const int u4_i = (int)(lane & 7u);
        const int r_in_w = (int)(lane >> 3);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[st][m * 36 + u4_i * 4],
                       &act_u32[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            }
        }
        cp_commit_b();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) {
            issue_bc(cur ^ 1, bc + 1);
            cp_wait_b<1>();
        } else {
            cp_wait_b<0>();
        }
        __syncthreads();
        const uint32_t* sm_ac = sm_a[cur];

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (RATE_X2 <= 8) {
                const uint32_t cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            } else {
                const uint32_t* w0 = W_blk + (size_t)(8u * tc0 + warp) * TW;
                const uint32_t* w1 = W_blk + (size_t)(8u * tc1 + warp) * TW;
                tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm_lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g + 8]);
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

// Zero-sync SMEM-cached GEMM body for multi-`br` `tfq5_moe_down_wide_fp8_bf16_m_b` (`nbc <= 4`).
template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_cached(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ sm_lut8,
        const float* __restrict__ sm_xsc_all,
        const uint32_t* __restrict__ sm_a_all,
        float (&acc)[4][8],
        int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const uint32_t* sm_ac = sm_a_all + (size_t)bc * (64 * 36);
        const float* sm_xsc = sm_xsc_all + (size_t)bc * 64;

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (RATE_X2 <= 8) {
                const uint32_t cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            } else {
                const uint32_t* w0 = W_blk + (size_t)(8u * tc0 + warp) * TW;
                const uint32_t* w1 = W_blk + (size_t)(8u * tc1 + warp) * TW;
                tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm_lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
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
    }
}

// 6b. Fused Wide Prefill `BM=64` 2x-rate FP8 TC Gate + Up + FWHT + SwiGLU + `dn_su * FWHT -> E4M3`!
//     Grid: (max_tiles, moe_ni / 128, 1), Block: 256 (2 CTAs/SM, 128 regs/thr -> 0 SASS spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_gu_swiglu_wide_fp8_b(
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
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp8,
        float* __restrict__ act_sc,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5GuFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)__ldg(&gt_word_offs[e]);
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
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
            tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm.g_bf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)__ldg(&up_word_offs[e]);
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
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
            tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm.g_bf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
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

// 6c. Fused Wide Prefill `BM=64` 2x-rate FP8 TC Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Eliminates 21.4 GB/chunk `moe_yf` DRAM traffic + `tfq5_moe_combine_bf16_b` launch!
//     Grid: (max_tiles, hidden / 128, 1), Block: 256 (2 CTAs/SM, 128 regs/thr -> 0 SASS spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)__ldg(&dn_word_offs[e]);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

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
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// 6d. Phase P5: Multi-`br` SMEM-cached `act_fp8` Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Caches ALL `nbc <= 4` blocks of `act_fp8` + `act_sc` + `sm_tok` + `sm_wt` + `sm_lut8` ONCE per CTA
//     and loops over `br_step` (4 or 8) output blocks: 4x-8x less `act_fp8`/`lut8` traffic, ZERO per-`bc` syncs!
//     Grid: (ceil(nbr / br_step), max_tiles, 1), Block: 256, Dyn SMEM: 10752 + nbc * 9472 (<= 48,640 B -> 2-3 CTAs/SM!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_bf16_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step) {
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;
    const int stride_u32 = moe_ni >> 2;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut8    = smem_raw;                                        // 2,048 B
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut8 + 2048);          // 256 B
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);           // 256 B
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);            // 8,192 B (16 * 128)
    float*    sm_xsc_all = sm_out + 16 * 128;                               // nbc * 256 B
    uint32_t* sm_a_all   = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64); // nbc * 9,216 B

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 7u);
    const int r_in_w = (int)(lane >> 3);
    for (int bc = 0; bc < nbc; ++bc) {
        float* sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_a = sm_a_all + (size_t)bc * (64 * 36);
        if (tid < 64u) {
            sm_xsc[tid] = ((int)tid < cnt) ? act_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[m * 36 + u4_i * 4],
                       &act_fp8[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[m * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    cp_commit_b();
    cp_wait_b<0>();
    __syncthreads();

    const uint32_t* W_e  = dn_w  + (size_t)__ldg(&dn_word_offs[e]);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&dn_rx2[e]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GB_TFQ5_SWITCH_RATE(rx2, tfq5_wide_fp8_gemm_cached<R__>(
            W_e, sc_e, sm_lut8, sm_xsc_all, sm_a_all, acc, cnt, moe_ni, br));

        const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
                const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
                const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
                const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

                const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
                const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

                const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
                const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
                const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
                const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// 7. Phase P2: Wide BM=128 2x-Rate SM121a FP8 TC MoE Prefill (halves TFQ5 LUT
//    decodes + halves weight reads vs BM=64; uses L2-cached __ldg weight loads).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm128_wt_b(
        const int* __restrict__ topk_idx,
        const float* __restrict__ topk_wt,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 127) >> 7;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            sorted_wt[dst]  = topk_wt[p];
            pair_pos[p]     = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 127) >> 7;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 128;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(128, c - sub);
            }
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_body_bm128(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float* __restrict__ sm_xsc,
        uint32_t* __restrict__ sm_a,
        float (&acc)[8][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 128; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) sm_xsc[m] = 0.0f;
            sm_a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    uint32_t pf0 = 0u, pf1 = 0u;
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair = (size_t)(p0 + m);
            if (lane == 0u) sm_xsc[m] = act_sc[pair * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8][8];
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (RATE_X2 <= 8) {
                const uint32_t cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            } else {
                const uint32_t* w0 = W_blk + (size_t)(8u * tc0 + warp) * TW;
                const uint32_t* w1 = W_blk + (size_t)(8u * tc1 + warp) * TW;
                tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm_lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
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

// Dynamic SMEM = 54,272 B (lut8[2048] + x_scale[128] + sv[128] + dsu[128] + g_bf16[128*128] + buf[128*36 u32]).
// Grid: (moe_ni / 128, max_tiles_128, 1), Block: 256 (1 CTA/SM, 255 regs/thr -> 0 spills).
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_gu_swiglu_wide_fp8_bm128_b(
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
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp8,
        float* __restrict__ act_sc,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint8_t*       sm_lut8  = sm_raw + 0;                              // 2048 B
    float*         sm_xsc   = reinterpret_cast<float*>(sm_raw + 2048); // 512 B
    uint16_t*      sm_sv    = reinterpret_cast<uint16_t*>(sm_raw + 2560); // 256 B
    uint16_t*      sm_dsu   = reinterpret_cast<uint16_t*>(sm_raw + 2816); // 256 B
    __nv_bfloat16* sm_gbf16 = reinterpret_cast<__nv_bfloat16*>(sm_raw + 3072); // 32768 B
    uint32_t*      sm_a     = reinterpret_cast<uint32_t*>(sm_raw + 35840);     // 18432 B
    float*         sm_out   = reinterpret_cast<float*>(sm_raw + 35840);        // 8192 B (aliased)

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[8][8];
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)__ldg(&gt_word_offs[e]);
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm_sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm_out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm_out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm_out + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm_gbf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)__ldg(&up_word_offs[e]);
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm_sv[tid]  = __ldg(&up_sv[idx]);
        sm_dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 96u]));

    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int stride_u32 = moe_ni >> 2;

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm_out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm_out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            float* ys = sm_out + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm_gbf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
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

union GbTfq5FastWideBuf128 {
    uint32_t a[128 * 36];   // 18,432 B
    float    out[16 * 128]; // 8,192 B
};

struct alignas(16) GbTfq5DnFusedWideSm128 {
    uint8_t              lut8[2048];
    float                x_scale[128];
    GbTfq5FastWideBuf128 buf; // total = 20,992 B <= 48 KiB static!
};

// Grid: (hidden / 128, max_tiles_128, 1), Block: 256 (1 CTA/SM, 255 regs/thr -> 0 spills).
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_down_wide_fp8_bm128_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWideSm128 sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)__ldg(&dn_word_offs[e]);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8][8];
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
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
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}
