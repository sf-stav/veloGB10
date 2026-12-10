#pragma once
// gpu_kimi31/15_tfq5_moe.cuh — Variable-Rate Per-Expert Asymmetric `TFQ5` (`PWV5-2048` + `TFP5` v5)
// Blackwell SM121a Grouped Tensor-Core Latent MoE Kernels for `Kimi-K3.1-Pro-RTAQ-1.86-CHALICE`:
//   - Heterogeneous per-expert & per-projection `rate_x2 in {3, 4, 5, 6, 7, 8}` (`1.5..4.0 bpw`)
//   - Exact `SiTU-GLU(beta=4.0, linear_beta=25.0)` + per-expert FP16 `su`/`sv` + `FWHT-128`
//   - Decode / Verify (`M = 1..16`, FP16 TC `m16n8k16`, reuses `k31_exl3_moe_plan`):
//       1. `k31_tfq5_moe_prep_w13`      : fused w1/w3 `su * x -> FWHT-128 -> amax -> FP16` (1x per tile!)
//       2. `k31_tfq5_moe_w13_grouped`   : variable-rate w1+w3 (`blockIdx.z in {0,1}`), direct float2 scatter
//       3. `k31_tfq5_moe_situ_prep_w2`  : fused `FWHT-128 * sv -> SiTU-GLU -> *w2_su -> FWHT-128 -> FP16`
//       4. `k31_tfq5_moe_w2_grouped`    : variable-rate w2, direct float2 scatter
//       5. `k31_tfq5_moe_post_reduce`   : deterministic ascending `FWHT-128 * w2_sv * topk_w -> out_f32`
//   - Wide Prefill (`M = 17..64`, FP8 TC `m16n8k32.e4m3.e4m3`, `BM = 64` slots/tile!):
//       6. `k31_tfq5_moe_plan_w64`      : 64-slot tile planner per local expert
//       7. `k31_tfq5_moe_prep_w13_fp8`  : pre-swizzled E4M3 `su * x -> FWHT-128` (zero redundant FWHT!)
//       8. `k31_tfq5_moe_w13_wide_fp8`  : BM=64 FP8 TC w1+w3 using `lut_e4m3[2048]`
//       9. `k31_tfq5_moe_situ_prep_w2_fp8`: fused SiTU-GLU -> pre-swizzled E4M3 mid_act
//      10. `k31_tfq5_moe_w2_wide_fp8`   : BM=64 FP8 TC w2 -> `w2_raw` -> same `k31_tfq5_moe_post_reduce`!
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`K31_PDL_ENTRY()`), 0 `cp.async ... L2::cache_hint`.

#include <cuda_fp8.h>

// ---- 1. Strided Warp FWHT-128 (`lane + {0, 32, 64, 96}`) --------------------
__device__ __forceinline__ void k31_tfq5_fwht128_warp(float4& v) {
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

// ---- 2. Coalesced 1-Load Cache-Streaming + Warp-Shuffle 32-Bit PWV5 Decoders ----
__device__ __forceinline__ uint32_t k31_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t k31_tfq5_load_w_cs(
        const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? k31_tfq5_ld_cs_u32(&w[lane]) : 0u;
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t k31_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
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

__device__ __forceinline__ uint32_t k31_tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

// Track B3: Loop-invariant per-(lane, RATE_X2) shuffle & bit-extract metadata hoisted out of K-loop.
template <int RATE_X2>
struct K31Tfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;

    uint32_t src0, src1, src2;
    uint32_t off;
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
__device__ __forceinline__ void k31_tfq5_extract_states_shfl(
        uint32_t w_reg, const K31Tfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = K31Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (K31Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = k31_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = k31_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = k31_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = k31_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = k31_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = k31_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = k31_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = k31_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_unpack_lane_fp16(
        uint32_t w_reg,
        const uint16_t* __restrict__ sm_lut, const K31Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    k31_tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = k31_tfq5_pack_u16(h0, h1);
    b1_lo = k31_tfq5_pack_u16(h2, h3);
    b0_hi = k31_tfq5_pack_u16(h4, h5);
    b1_hi = k31_tfq5_pack_u16(h6, h7);
}

__device__ __forceinline__ uint32_t k31_tfq5_pack4_u8(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_decode_b_e4m3_pair(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut8, const K31Tfq5LaneMeta<RATE_X2>& lm, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    const uint32_t w_reg0 = k31_tfq5_load_w_cs<RATE_X2>(w0, lane);
    const uint32_t w_reg1 = k31_tfq5_load_w_cs<RATE_X2>(w1, lane);
    k31_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = k31_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = k31_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    k31_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = k31_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = k31_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

__device__ __forceinline__ void k31_tfq5_mma_f16_16x16x16(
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
}

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane, const K31Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& pf0, uint32_t& pf1,
        const uint32_t* __restrict__ W_next_blk) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    if constexpr (RATE_X2 != 7) {
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t pf2 = 0u;
            if (tc8 + 2u < 8u) {
                pf2 = k31_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
            } else if (W_next_blk != nullptr) {
                pf2 = k31_tfq5_load_w_cs<RATE_X2>(W_next_blk + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            k31_tfq5_unpack_lane_fp16<RATE_X2>(pf0, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            k31_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
            pf0 = pf1;
            pf1 = pf2;
        }
    } else {
        // Unused rate in Kimi-K3.1 RTAQ-1.86 (`0 / 247,296` tensors): keep compact for I-cache!
        #pragma unroll 1
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t pf2 = 0u;
            if (tc8 + 2u < 8u) {
                pf2 = k31_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
            } else if (W_next_blk != nullptr) {
                pf2 = k31_tfq5_load_w_cs<RATE_X2>(W_next_blk + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            k31_tfq5_unpack_lane_fp16<RATE_X2>(pf0, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            k31_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
            pf0 = pf1;
            pf1 = pf2;
        }
    }
}

// Fast-path switch prioritizing RTAQ-1.86 hot rates (`3` = 1.5 bpw, `4` = 2.0 bpw) while covering `3..=8`.
#define K31_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        const uint32_t _rx2 = (uint32_t)(RATE_EXPR); \
        if (_rx2 == 3u) { constexpr int R__ = 3; __VA_ARGS__; } \
        else if (_rx2 == 4u) { constexpr int R__ = 4; __VA_ARGS__; } \
        else { \
            switch (_rx2) { \
                case 5u: { constexpr int R__ = 5; __VA_ARGS__; break; } \
                case 6u: { constexpr int R__ = 6; __VA_ARGS__; break; } \
                case 7u: { constexpr int R__ = 7; __VA_ARGS__; break; } \
                default: { constexpr int R__ = 8; __VA_ARGS__; break; } \
            } \
        } \
    } while (0)

// =============================================================================
// 3. Decode / Verify Path (`M = 1..16`, FP16 TC `m16n8k16`)
// =============================================================================

// 3.0 (W1): Parallel 28-warp exclusive prefix-sum decode planner for up to 896 TP-sharded experts
//           (replaces tid==0 serial 896-loop: ~0.6 us vs ~3.5 us across 92 MoE layers!).
//           Splits counts > 16 into 16-row tiles; strictly ascending expert order.
//           grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_plan_dec(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    K31_PDL_ENTRY();
    const int n_loc = e1 - e0;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ int s_cnt[896];
    __shared__ int s_cur[896];
    __shared__ int s_tbase[896];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_loc; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    // 28-chunk warp-parallel exclusive prefix sum over BOTH pair counts (s_cur) AND tile counts (s_tbase)
    const int n_chunks = (n_loc + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_loc) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + 15) >> 4;
        int inc_c = cnt;
        int inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_loc) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_loc; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += 16) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < 16) ? (cnt - st) : 16;
                    tile_loc[tbase] = loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// 3a. Pre-rotate `z_latent * su -> FWHT-128 -> amax scale -> FP16 x_rot` ONCE per active (tile, bc, is_w3).
//     Persistent tile-strided loop (`ti += gridDim.y`) allows compact `grid_tiles` (4x fewer empty CTAs!).
//     grid: (D / 128, grid_tiles, 2), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_prep_w13(
        const __nv_bfloat16* __restrict__ z_latent,  // [M, D]
        const uint16_t* __restrict__ w1_su,          // [n_local * D] FP16
        const uint16_t* __restrict__ w3_su,          // [n_local * D] FP16
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ out1_rot,               // [M * topk, D] FP16
        __half* __restrict__ out3_rot,               // [M * topk, D] FP16
        float* __restrict__ out1_sc,                 // [M * topk, D / 128] F32
        float* __restrict__ out3_sc,                 // [M * topk, D / 128] F32
        int topk, int D) {
    K31_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    const int bc = (int)blockIdx.x;
    const int nbc = D >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ __half sm_su[128];
    __half* dst_base = is_w3 ? out3_rot : out1_rot;
    float* sc_base = is_w3 ? out3_sc : out1_sc;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * D + bc * 128;
        if (tid < 128u) {
            const uint16_t raw = __ldg(&su_src[tid]);
            sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        __syncthreads();

        const float su0 = __half2float(sm_su[lane +  0u]);
        const float su1 = __half2float(sm_su[lane + 32u]);
        const float su2 = __half2float(sm_su[lane + 64u]);
        const float su3 = __half2float(sm_su[lane + 96u]);

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const int row = pair / topk;
            const __nv_bfloat16* xr = z_latent + (size_t)row * D + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            k31_tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = k31_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
            __half* dst = dst_base + (size_t)pair * D + bc * 128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// Track B3: Double-buffered decode SMEM (`12,992 B` -> still 3 CTAs/SM guaranteed on SM121a,
// cuts `__syncthreads()` in half: 1 barrier/bc instead of 2!).
struct alignas(16) K31Tfq5DecSm {
    uint16_t lut[2048];
    float    a_scale[2][16];
    int      pairs[16];
    __half   a[2][16 * 136];
};

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_grouped_proj_persistent(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ x_rot,
        const float* __restrict__ x_sc,
        int len, int br, int N, int K,
        float* __restrict__ C_raw,
        K31Tfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    K31Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    uint32_t pf0 = (nbc > 0) ? k31_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)warp * TW, lane) : 0u;
    uint32_t pf1 = (nbc > 0) ? k31_tfq5_load_w_cs<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane) : 0u;

    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.a[stg];
        float* sm_sc = sm.a_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = x_sc[(size_t)pair * nbc + bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(x_rot + (size_t)pair * K + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
        }
        __syncthreads();

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        k31_tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm_a, warp, lane, lm, pf0, pf1, W_nxt);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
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

    const int off128 = br * 128;
    if ((int)r_lo < len) {
        const int p0 = sm.pairs[r_lo];
        float* dst = C_raw + (size_t)p0 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if ((int)r_hi < len) {
        const int p1 = sm.pairs[r_hi];
        float* dst = C_raw + (size_t)p1 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

// 3b. Grouped Variable-Rate TFQ5 w1+w3 (`blockIdx.z == 0 -> w1`, `1 -> w3`, persistent tile stride!).
//     grid: (I / 128, grid_tiles, 2), block: 256
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w13_grouped(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_rot,    const float* __restrict__ A1_sc,
        const __half* __restrict__ A3_rot,    const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int D) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int is_w3 = (int)blockIdx.z;
    const int nbr = I >> 7, nbc = D >> 7;
    const __half* x_rot = is_w3 ? A3_rot : A1_rot;
    const float* x_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
        const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, x_rot, x_sc, len, br, I, D, C_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3c. Fused `FWHT-128(g)*w1_sv`, `FWHT-128(u)*w3_sv` -> `SiTU-GLU` -> BF16 -> `*w2_su` -> `FWHT-128` -> FP16 + scale.
//     Persistent tile-strided loop (`ti += gridDim.y`).
//     grid: (I / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_situ_prep_w2(
        const float* __restrict__ g_raw,      // [M * topk, I]
        const float* __restrict__ u_raw,      // [M * topk, I]
        const uint16_t* __restrict__ w1_sv,   // [n_local * I] FP16
        const uint16_t* __restrict__ w3_sv,   // [n_local * I] FP16
        const uint16_t* __restrict__ w2_su,   // [n_local * I] FP16
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ mid_rot,         // [M * topk, I] FP16
        float* __restrict__ mid_sc,           // [M * topk, I / 128] F32
        int I, float beta, float linear_beta) {
    K31_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int off128 = br * 128;
    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        if (tid < 128u) {
            const size_t idx = (size_t)loc * I + off128 + (int)tid;
            const uint16_t r1 = __ldg(&w1_sv[idx]);
            const uint16_t r3 = __ldg(&w3_sv[idx]);
            const uint16_t r2 = __ldg(&w2_su[idx]);
            sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
            sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
            sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
        }
        __syncthreads();

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const float* gp = g_raw + (size_t)pair * I + off128;
            const float* up = u_raw + (size_t)pair * I + off128;
            float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
            float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
            k31_tfq5_fwht128_warp(vg);
            k31_tfq5_fwht128_warp(vu);

            float4 vm;
            vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.x, __half2float(sm_v1[lane +  0u])), __fmul_rn(vu.x, __half2float(sm_v3[lane +  0u])), beta, linear_beta))), __half2float(sm_u2[lane +  0u]));
            vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.y, __half2float(sm_v1[lane + 32u])), __fmul_rn(vu.y, __half2float(sm_v3[lane + 32u])), beta, linear_beta))), __half2float(sm_u2[lane + 32u]));
            vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.z, __half2float(sm_v1[lane + 64u])), __fmul_rn(vu.z, __half2float(sm_v3[lane + 64u])), beta, linear_beta))), __half2float(sm_u2[lane + 64u]));
            vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.w, __half2float(sm_v1[lane + 96u])), __fmul_rn(vu.w, __half2float(sm_v3[lane + 96u])), beta, linear_beta))), __half2float(sm_u2[lane + 96u]));
            k31_tfq5_fwht128_warp(vm);

            float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
            am = k31_warp_max(am);
            const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) mid_sc[(size_t)pair * nbr + br] = sc_o;
            __half* dst = mid_rot + (size_t)pair * I + off128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(vm.x, inv_o));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(vm.y, inv_o));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(vm.z, inv_o));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(vm.w, inv_o));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3d. Grouped Variable-Rate TFQ5 w2 (`D_lat = 3584, I_moe = 3072`).
//     Persistent tile-strided loop (`ti += gridDim.y`) loads 4 KiB LUT ONCE per CTA!
//     grid: (D / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w2_grouped(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ mid_rot,   const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int D, int I) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= D) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int nbr = D >> 7, nbc = I >> 7;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = w2_slab + w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)w2_rx2[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, mid_rot, mid_sc, len, br, D, I, w2_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3e. Deterministic zero-atomic zero-memset final reduce:
//     `out_f32[row, 0..D] = sum_{s=0..topk-1, local} topk_w[pair] * (w2_sv[loc] * FWHT-128(w2_raw[pair]))`.
//     Shared by BOTH the M<=16 FP16 path AND the M>16 FP8 wide prefill path!
//     grid: (D / 128, M, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_tfq5_moe_post_reduce(
        const float* __restrict__ w2_raw,     // [M * topk, D]
        const int* __restrict__ topk_ids,     // [M * topk]
        const float* __restrict__ topk_w,     // [M * topk]
        const uint16_t* __restrict__ w2_sv,   // [n_local * D] FP16
        float* __restrict__ out_f32,          // [M, D]
        int M, int topk, int D, int e0, int e1) {
    K31_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= M || br * 128 >= D) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const int loc = eid - e0;
        const float rw = topk_w[pair];
        const float* wp = w2_raw + (size_t)pair * D + off128;
        float4 v = make_float4(wp[lane], wp[lane + 32u], wp[lane + 64u], wp[lane + 96u]);
        k31_tfq5_fwht128_warp(v);
        const uint16_t* sv = w2_sv + (size_t)loc * D + off128;
        const float s0 = __half2float(*reinterpret_cast<const __half*>(&sv[lane +  0u]));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 32u]));
        const float s2 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 64u]));
        const float s3 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 96u]));
        acc.x = __fmaf_rn(__fmul_rn(v.x, s0), rw, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(v.y, s1), rw, acc.y);
        acc.z = __fmaf_rn(__fmul_rn(v.z, s2), rw, acc.z);
        acc.w = __fmaf_rn(__fmul_rn(v.w, s3), rw, acc.w);
    }
    float* dst = out_f32 + (size_t)row * D + off128;
    dst[lane +  0u] = acc.x;
    dst[lane + 32u] = acc.y;
    dst[lane + 64u] = acc.z;
    dst[lane + 96u] = acc.w;
}

// 3f (K10). Direct BF16 deterministic zero-atomic final reduce (`out_bf16 [M, D]`):
//           Eliminates 92 `k31_f32_to_bf16` launches/round, halves DRAM write, enables Direct RS+AG
//           for M=512 prefill and fused `d41x_xc_collect_k31_resnorm` for M<=16 decode/verify!
//           grid: (D / 128, M, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_tfq5_moe_post_reduce_bf16(
        const float* __restrict__ w2_raw,     // [M * topk, D]
        const int* __restrict__ topk_ids,     // [M * topk]
        const float* __restrict__ topk_w,     // [M * topk]
        const uint16_t* __restrict__ w2_sv,   // [n_local * D] FP16
        __nv_bfloat16* __restrict__ out_bf16, // [M, D]
        int M, int topk, int D, int e0, int e1) {
    K31_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= M || br * 128 >= D) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const int loc = eid - e0;
        const float rw = topk_w[pair];
        const float* wp = w2_raw + (size_t)pair * D + off128;
        float4 v = make_float4(wp[lane], wp[lane + 32u], wp[lane + 64u], wp[lane + 96u]);
        k31_tfq5_fwht128_warp(v);
        const uint16_t* sv = w2_sv + (size_t)loc * D + off128;
        const float s0 = __half2float(*reinterpret_cast<const __half*>(&sv[lane +  0u]));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 32u]));
        const float s2 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 64u]));
        const float s3 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 96u]));
        acc.x = __fmaf_rn(__fmul_rn(v.x, s0), rw, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(v.y, s1), rw, acc.y);
        acc.z = __fmaf_rn(__fmul_rn(v.z, s2), rw, acc.z);
        acc.w = __fmaf_rn(__fmul_rn(v.w, s3), rw, acc.w);
    }
    __nv_bfloat16* dst = out_bf16 + (size_t)row * D + off128;
    dst[lane +  0u] = __float2bfloat16_rn(acc.x);
    dst[lane + 32u] = __float2bfloat16_rn(acc.y);
    dst[lane + 64u] = __float2bfloat16_rn(acc.z);
    dst[lane + 96u] = __float2bfloat16_rn(acc.w);
}

// =============================================================================
// 4. Wide Prefill Path (`M = 17..64`, BM = 64 Slots/Tile, Blackwell FP8 E4M3 TC!)
// =============================================================================

// 4a. Routing compaction with 64-pair tiles per local expert (1 block x 256 threads).
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_plan_w64(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    K31_PDL_ENTRY();
    const int n_loc = e1 - e0;
    __shared__ int s_cnt[896];
    __shared__ int s_cur[896];
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < n_loc; i += 256) s_cnt[i] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, nt = 0;
        for (int loc = 0; loc < n_loc; ++loc) {
            const int c = s_cnt[loc];
            s_cur[loc] = off;
            if (c > 0) {
                for (int st = 0; st < c; st += 64) {
                    if (nt < max_tiles) {
                        const int len = (c - st < 64) ? (c - st) : 64;
                        tile_loc[nt] = loc;
                        tile_start[nt] = off + st;
                        tile_len[nt] = len;
                        nt++;
                    }
                }
                off += c;
            }
        }
        out_ntiles[0] = nt;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// 4b. Pre-rotate `z_latent * su -> FWHT-128 -> amax/448 -> pre-swizzled E4M3 uint32` ONCE per active (tile, bc, is_w3)!
//     Eliminates 24x redundant FWHT across `br` blocks during prefill!
//     grid: (D / 128, max_tiles, 2), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_prep_w13_fp8(
        const __nv_bfloat16* __restrict__ z_latent,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ out1_fp8,             // [M * topk, D / 4] packed pre-swizzled E4M3
        uint32_t* __restrict__ out3_fp8,             // [M * topk, D / 4]
        float* __restrict__ out1_sc,                 // [M * topk, D / 128]
        float* __restrict__ out3_sc,                 // [M * topk, D / 128]
        int topk, int D) {
    K31_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.x;
    const int nbc = D >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ __half sm_su[128];
    __shared__ float sm_row[8 * 128];
    const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * D + bc * 128;
    if (tid < 128u) {
        const uint16_t raw = __ldg(&su_src[tid]);
        sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
    }
    __syncthreads();

    const float su0 = __half2float(sm_su[lane +  0u]);
    const float su1 = __half2float(sm_su[lane + 32u]);
    const float su2 = __half2float(sm_su[lane + 64u]);
    const float su3 = __half2float(sm_su[lane + 96u]);

    uint32_t* dst_base = is_w3 ? out3_fp8 : out1_fp8;
    float* sc_base = is_w3 ? out3_sc : out1_sc;
    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = D >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const int row = pair / topk;
        const __nv_bfloat16* xr = z_latent + (size_t)row * D + bc * 128;
        float4 v;
        v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
        v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
        v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
        v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
        k31_tfq5_fwht128_warp(v);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = k31_warp_max(am);
        const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_a = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
        wrow[lane +  0u] = __fmul_rn(v.x, inv_a);
        wrow[lane + 32u] = __fmul_rn(v.y, inv_a);
        wrow[lane + 64u] = __fmul_rn(v.z, inv_a);
        wrow[lane + 96u] = __fmul_rn(v.w, inv_a);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        dst_base[(size_t)pair * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

struct alignas(16) K31Tfq5WideFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[64];
    int      pairs[64];
    uint32_t a[64 * 36];
};

// K9 Sparse-Tile BM=16 FP8 TC SMEM: double-buffered (1 barrier/bc!), 6.8 KB SMEM,
// 16 accumulator regs instead of 64 -> 3 CTAs/SM on SM121a for all len <= 16 expert tiles!
struct alignas(16) K31Tfq5NarrowFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[2][16];
    int      pairs[16];
    uint32_t a[2][16 * 36];
};

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_narrow_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        K31Tfq5NarrowFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 16u) {
        sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    }
    // Zero unused padding rows ONCE across both double-buffers
    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= len) {
            if (lane == 0u) { sm.x_scale[0][m] = 0.0f; sm.x_scale[1][m] = 0.0f; }
            sm.a[0][m * 36 + lane] = 0u;
            sm.a[1][m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    K31Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        uint32_t* sm_a = sm.a[stg];
        float* sm_sc = sm.x_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = act_sc[(size_t)pair * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        const uint32_t ra0 = g;
        const uint32_t ra1 = g + 8u;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            k31_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t a0 = sm_a[ra0 * 36u + tc0 * 4u + t];
            const uint32_t a1 = sm_a[ra1 * 36u + tc0 * 4u + t];
            const uint32_t a2 = sm_a[ra0 * 36u + tc1 * 4u + t];
            const uint32_t a3 = sm_a[ra1 * 36u + tc1 * 4u + t];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                : "+f"(b0[0]), "+f"(b0[1]), "+f"(b0[2]), "+f"(b0[3]),
                  "+f"(b0[4]), "+f"(b0[5]), "+f"(b0[6]), "+f"(b0[7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float sl = __fmul_rn(fsc, sm_sc[g]);
        const float sh = __fmul_rn(fsc, sm_sc[g + 8u]);
        acc[0] = __fmaf_rn(b0[0], sl, acc[0]);
        acc[1] = __fmaf_rn(b0[1], sl, acc[1]);
        acc[2] = __fmaf_rn(b0[2], sh, acc[2]);
        acc[3] = __fmaf_rn(b0[3], sh, acc[3]);
        acc[4] = __fmaf_rn(b0[4], sl, acc[4]);
        acc[5] = __fmaf_rn(b0[5], sl, acc[5]);
        acc[6] = __fmaf_rn(b0[6], sh, acc[6]);
        acc[7] = __fmaf_rn(b0[7], sh, acc[7]);
    }

    const int off128 = br * 128;
    const int r0 = (int)g;
    const int r1 = r0 + 8;
    if (r0 < len) {
        const int p0 = sm.pairs[r0];
        float* dst = C_raw + (size_t)p0 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if (r1 < len) {
        const int p1 = sm.pairs[r1];
        float* dst = C_raw + (size_t)p1 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void k31_tfq5_wide_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        K31Tfq5WideFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 64u) {
        sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    }
    // Zero unused padding rows ONCE before the K-loop (saves 28x redundant SMEM zeroing!)
    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= len) {
            if (lane == 0u) sm.x_scale[m] = 0.0f;
            sm.a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    K31Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm.x_scale[m] = act_sc[(size_t)pair * nbc + bc];
            sm.a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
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
            k31_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < len) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.a[ra1 * 36u + tc1 * 4u + t];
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
            if (ms * 16 < len) {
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
        }
        __syncthreads();
    }

    const int off128 = br * 128;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int r0 = ms * 16 + (int)g;
        const int r1 = r0 + 8;
        if (r0 < len) {
            const int p0 = sm.pairs[r0];
            float* dst = C_raw + (size_t)p0 * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][0], acc[ms][1]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][4], acc[ms][5]);
        }
        if (r1 < len) {
            const int p1 = sm.pairs[r1];
            float* dst = C_raw + (size_t)p1 * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][2], acc[ms][3]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][6], acc[ms][7]);
        }
    }
}

// 4c-1. Sparse-Tile BM=16 FP8 TC w1+w3 (handles len <= 16 tiles at 3 CTAs/SM occupancy!).
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w13_narrow_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int D) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = I >> 7, nbc = D >> 7;

    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    K31_TFQ5_SWITCH_RATE(rx2,
        k31_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I, D, C_raw, sm));
}

// 4c-2. Wide Prefill BM=64 FP8 TC w1+w3 (`len >= min_len`, `grid: (I / 128, max_tiles, 2)`, block: 256).
extern "C" __global__ __launch_bounds__(256, 2) void k31_tfq5_moe_w13_wide_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int D, int min_len) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = I >> 7, nbc = D >> 7;

    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    K31_TFQ5_SWITCH_RATE(rx2,
        k31_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I, D, C_raw, sm));
}

// 4d. Fused `SiTU-GLU` -> pre-swizzled E4M3 mid_fp8 (`grid: (I / 128, max_tiles, 1)`, block: 256).
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_situ_prep_w2_fp8(
        const float* __restrict__ g_raw,
        const float* __restrict__ u_raw,
        const uint16_t* __restrict__ w1_sv,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,       // [M * topk, I / 4]
        float* __restrict__ mid_sc,           // [M * topk, I / 128]
        int I, float beta, float linear_beta) {
    K31_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;

    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];
    __shared__ float sm_row[8 * 128];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * I + off128 + (int)tid;
        const uint16_t r1 = __ldg(&w1_sv[idx]);
        const uint16_t r3 = __ldg(&w3_sv[idx]);
        const uint16_t r2 = __ldg(&w2_su[idx]);
        sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
        sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
        sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
    }
    __syncthreads();

    const float v1_0 = __half2float(sm_v1[lane +  0u]), v1_1 = __half2float(sm_v1[lane + 32u]);
    const float v1_2 = __half2float(sm_v1[lane + 64u]), v1_3 = __half2float(sm_v1[lane + 96u]);
    const float v3_0 = __half2float(sm_v3[lane +  0u]), v3_1 = __half2float(sm_v3[lane + 32u]);
    const float v3_2 = __half2float(sm_v3[lane + 64u]), v3_3 = __half2float(sm_v3[lane + 96u]);
    const float u2_0 = __half2float(sm_u2[lane +  0u]), u2_1 = __half2float(sm_u2[lane + 32u]);
    const float u2_2 = __half2float(sm_u2[lane + 64u]), u2_3 = __half2float(sm_u2[lane + 96u]);

    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = I >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const float* gp = g_raw + (size_t)pair * I + off128;
        const float* up = u_raw + (size_t)pair * I + off128;
        float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
        float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
        k31_tfq5_fwht128_warp(vg);
        k31_tfq5_fwht128_warp(vu);

        float4 vm;
        vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.x, v1_0), __fmul_rn(vu.x, v3_0), beta, linear_beta))), u2_0);
        vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.y, v1_1), __fmul_rn(vu.y, v3_1), beta, linear_beta))), u2_1);
        vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.z, v1_2), __fmul_rn(vu.z, v3_2), beta, linear_beta))), u2_2);
        vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.w, v1_3), __fmul_rn(vu.w, v3_3), beta, linear_beta))), u2_3);
        k31_tfq5_fwht128_warp(vm);

        float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
        am = k31_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) mid_sc[(size_t)pair * nbr + br] = sc_o;
        wrow[lane +  0u] = __fmul_rn(vm.x, inv_o);
        wrow[lane + 32u] = __fmul_rn(vm.y, inv_o);
        wrow[lane + 64u] = __fmul_rn(vm.z, inv_o);
        wrow[lane + 96u] = __fmul_rn(vm.w, inv_o);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        mid_fp8[(size_t)pair * stride_u32 + br * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

// 4e-1. Sparse-Tile BM=16 FP8 TC w2 (handles len <= 16 tiles at 3 CTAs/SM occupancy!).
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w2_narrow_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int D, int I) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= D) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = D >> 7, nbc = I >> 7;

    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    K31_TFQ5_SWITCH_RATE(rx2,
        k31_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, D, I, w2_raw, sm));
}

// 4e-2. Wide Prefill BM=64 FP8 TC w2 (`len >= min_len`, `grid: (D / 128, max_tiles, 1)`, block: 256).
extern "C" __global__ __launch_bounds__(256, 2) void k31_tfq5_moe_w2_wide_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int D, int I, int min_len) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= D) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = D >> 7, nbc = I >> 7;

    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    K31_TFQ5_SWITCH_RATE(rx2,
        k31_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, D, I, w2_raw, sm));
}

// =============================================================================
// 5. Wave W3: Super-Batched L2-Hot Q14.17 TFQ5 MoE Prefill (`M = 33..2048`)
//    - Processes `n_sb = sb_e1 - sb_e0` experts (e.g. 112 of 896) per super-batch
//      so dense slot-indexed `[0..sb_pairs)` intermediates (`g_raw, u_raw, mid_fp8`)
//      stay hot in GB10's 24 MiB L2 cache!
//    - Fuses `W2 -> FWHT-128 -> *w2_sv * topk_w -> Q14.17 -> red.global.add.s32`
//      directly into `out_q1417 [M, D]`, ELIMINATING `moe_w2_raw` (896 MiB/layer DRAM!).
//    - Bitwise-deterministic integer reduction + 0 spills + 100% PDL.
// =============================================================================

// 5a. Parallel warp-prefix 64-slot tile planner for expert super-batch `[sb_e0, sb_e1)`.
//     Stores global local expert ID `tile_loc = (sb_e0 - e0) + loc` and dense slots `0..sb_pairs`.
//     grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_plan_w64_sb(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int sb_e0, int sb_e1, int max_tiles) {
    K31_PDL_ENTRY();
    const int n_sb = sb_e1 - sb_e0;
    const int loc_bias = sb_e0 - e0;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ int s_cnt[896];
    __shared__ int s_cur[896];
    __shared__ int s_tbase[896];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_sb; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= sb_e0 && eid < sb_e1) atomicAdd(&s_cnt[eid - sb_e0], 1);
    }
    __syncthreads();

    const int n_chunks = (n_sb + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_sb) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + 63) >> 6;
        int inc_c = cnt;
        int inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_sb) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_sb; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += 64) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < 64) ? (cnt - st) : 64;
                    tile_loc[tbase] = loc_bias + loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= sb_e0 && eid < sb_e1) {
            const int dst = atomicAdd(&s_cur[eid - sb_e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// 5b. W7b: Fused super-batched persistent pre-rotate `z_latent[row] * {w1_su, w3_su} -> FWHT-128 -> E4M3`
//     Reads `z_latent[row]` and `sorted_pairs` ONCE per slot for both w1 & w3 (`grid.z = 1`, 0-ULP exact!).
//     grid: (D / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_prep_w13_fp8_sb(
        const __nv_bfloat16* __restrict__ z_latent,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ out1_fp8,
        uint32_t* __restrict__ out3_fp8,
        float* __restrict__ out1_sc,
        float* __restrict__ out3_sc,
        int topk, int D) {
    K31_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int bc = (int)blockIdx.x;
    const int nbc = D >> 7;
    if (bc >= nbc) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    __shared__ __half sm_su1[128], sm_su3[128];
    __shared__ float sm_row[8 * 128];
    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = D >> 2;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        if (tid < 128u) {
            const size_t su_idx = (size_t)loc * D + bc * 128 + (int)tid;
            const uint16_t r1 = __ldg(&w1_su[su_idx]);
            const uint16_t r3 = __ldg(&w3_su[su_idx]);
            sm_su1[tid] = *reinterpret_cast<const __half*>(&r1);
            sm_su3[tid] = *reinterpret_cast<const __half*>(&r3);
        }
        __syncthreads();

        for (int m = (int)warp; m < len; m += 8) {
            const int slot = st + m;
            const int pair = sorted_pairs[slot];
            const int row = pair / topk;
            const __nv_bfloat16* xr = z_latent + (size_t)row * D + bc * 128;
            const float x0 = __bfloat162float(xr[lane +  0u]);
            const float x1 = __bfloat162float(xr[lane + 32u]);
            const float x2 = __bfloat162float(xr[lane + 64u]);
            const float x3 = __bfloat162float(xr[lane + 96u]);

            // W1 branch (reads sm_su1 from SMEM -> 0 live su regs -> 0 B stack / 0 spills!)
            {
                float4 v = make_float4(
                    __fmul_rn(x0, __half2float(sm_su1[lane +  0u])),
                    __fmul_rn(x1, __half2float(sm_su1[lane + 32u])),
                    __fmul_rn(x2, __half2float(sm_su1[lane + 64u])),
                    __fmul_rn(x3, __half2float(sm_su1[lane + 96u])));
                k31_tfq5_fwht128_warp(v);
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = k31_warp_max(am);
                const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                const float inv_a = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                if (lane == 0u) out1_sc[(size_t)slot * nbc + bc] = sc_a;
                wrow[lane +  0u] = __fmul_rn(v.x, inv_a);
                wrow[lane + 32u] = __fmul_rn(v.y, inv_a);
                wrow[lane + 64u] = __fmul_rn(v.z, inv_a);
                wrow[lane + 96u] = __fmul_rn(v.w, inv_a);
                __syncwarp();
                const float* vp = wrow + tc8_l * 16u;
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                out1_fp8[(size_t)slot * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
                __syncwarp();
            }
            // W3 branch (reuses x0..x3 registers!)
            {
                float4 v = make_float4(
                    __fmul_rn(x0, __half2float(sm_su3[lane +  0u])),
                    __fmul_rn(x1, __half2float(sm_su3[lane + 32u])),
                    __fmul_rn(x2, __half2float(sm_su3[lane + 64u])),
                    __fmul_rn(x3, __half2float(sm_su3[lane + 96u])));
                k31_tfq5_fwht128_warp(v);
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = k31_warp_max(am);
                const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                const float inv_a = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                if (lane == 0u) out3_sc[(size_t)slot * nbc + bc] = sc_a;
                wrow[lane +  0u] = __fmul_rn(v.x, inv_a);
                wrow[lane + 32u] = __fmul_rn(v.y, inv_a);
                wrow[lane + 64u] = __fmul_rn(v.z, inv_a);
                wrow[lane + 96u] = __fmul_rn(v.w, inv_a);
                __syncwarp();
                const float* vp = wrow + tc8_l * 16u;
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                out3_fp8[(size_t)slot * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
                __syncwarp();
            }
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

struct alignas(16) K31Tfq5NarrowFp8SbSm {
    uint8_t lut8[2048];
    int     pairs[16];
    __half  sv[128];
    union {
        struct {
            float    x_scale[2][16];
            uint32_t a[2][16 * 36];
        } gemm;
        float ep_row[8][128];
    } u;
};

struct alignas(16) K31Tfq5WideFp8SbSm {
    uint8_t lut8[2048];
    int     pairs[64];
    __half  sv[128];
    union {
        struct {
            float    x_scale[64];
            uint32_t a[64 * 36];
        } gemm;
        float ep_row[64][128]; // 32 KiB -> total 34.5 KiB <= 48 KiB static SMEM (2 CTAs/SM, kills all 32 acc regs!)
    } u;
};

__device__ __forceinline__ void k31_tfq5_q1417_red_row(
        const float* __restrict__ ep_row,
        const __half* __restrict__ sm_sv,
        int32_t* __restrict__ out_q1417,
        int tok, int off128, int D, float rw, uint32_t lane) {
    float4 v = make_float4(ep_row[lane], ep_row[lane + 32u], ep_row[lane + 64u], ep_row[lane + 96u]);
    k31_tfq5_fwht128_warp(v);
    const float s0 = __half2float(sm_sv[lane +  0u]);
    const float s1 = __half2float(sm_sv[lane + 32u]);
    const float s2 = __half2float(sm_sv[lane + 64u]);
    const float s3 = __half2float(sm_sv[lane + 96u]);
    const float y0 = __fmul_rn(__fmul_rn(v.x, s0), rw);
    const float y1 = __fmul_rn(__fmul_rn(v.y, s1), rw);
    const float y2 = __fmul_rn(__fmul_rn(v.z, s2), rw);
    const float y3 = __fmul_rn(__fmul_rn(v.w, s3), rw);
    // Q14.17 fixed-point: scale = 2^17 = 131072.0; clamp to [-1023, 1023] guarantees
    // sum of 16 experts <= 16 * 1023 * 2^17 = 2,145,386,496 < INT32_MAX (0 overflow!).
    const int32_t q0 = __float2int_rn(fminf(fmaxf(y0, -1023.0f), 1023.0f) * 131072.0f);
    const int32_t q1 = __float2int_rn(fminf(fmaxf(y1, -1023.0f), 1023.0f) * 131072.0f);
    const int32_t q2 = __float2int_rn(fminf(fmaxf(y2, -1023.0f), 1023.0f) * 131072.0f);
    const int32_t q3 = __float2int_rn(fminf(fmaxf(y3, -1023.0f), 1023.0f) * 131072.0f);
    int32_t* dst = out_q1417 + (size_t)tok * D + off128;
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane +  0u), "r"(q0) : "memory");
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 32u), "r"(q1) : "memory");
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 64u), "r"(q2) : "memory");
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst + lane + 96u), "r"(q3) : "memory");
}

__device__ __forceinline__ void k31_tfq5_f16x2_red_row(
        const float* __restrict__ ep_row,
        const __half* __restrict__ sm_sv,
        __half* __restrict__ out_f16,
        int tok, int off128, int D, float rw, uint32_t lane) {
    float4 v = make_float4(ep_row[lane], ep_row[lane + 32u], ep_row[lane + 64u], ep_row[lane + 96u]);
    k31_tfq5_fwht128_warp(v);
    const float y0 = fminf(fmaxf(__fmul_rn(__fmul_rn(v.x, __half2float(sm_sv[lane +  0u])), rw), -1023.0f), 1023.0f);
    const float y1 = fminf(fmaxf(__fmul_rn(__fmul_rn(v.y, __half2float(sm_sv[lane + 32u])), rw), -1023.0f), 1023.0f);
    const float y2 = fminf(fmaxf(__fmul_rn(__fmul_rn(v.z, __half2float(sm_sv[lane + 64u])), rw), -1023.0f), 1023.0f);
    const float y3 = fminf(fmaxf(__fmul_rn(__fmul_rn(v.w, __half2float(sm_sv[lane + 96u])), rw), -1023.0f), 1023.0f);
    const float y0_p = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
    const float y1_p = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
    const float y2_p = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
    const float y3_p = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);
    if ((lane & 1u) == 0u) {
        __half* dst = out_f16 + (size_t)tok * D + off128;
        __half2 p0 = __floats2half2_rn(y0, y0_p);
        __half2 p1 = __floats2half2_rn(y1, y1_p);
        __half2 p2 = __floats2half2_rn(y2, y2_p);
        __half2 p3 = __floats2half2_rn(y3, y3_p);
        uint32_t u0 = *reinterpret_cast<uint32_t*>(&p0);
        uint32_t u1 = *reinterpret_cast<uint32_t*>(&p1);
        uint32_t u2 = *reinterpret_cast<uint32_t*>(&p2);
        uint32_t u3 = *reinterpret_cast<uint32_t*>(&p3);
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(dst + lane +  0u), "r"(u0) : "memory");
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(dst + lane + 32u), "r"(u1) : "memory");
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(dst + lane + 64u), "r"(u2) : "memory");
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(dst + lane + 96u), "r"(u3) : "memory");
    }
}

// EP_MODE: 0 = raw float2 store to C_raw, 1 = Q14.17 int32 atomic, 2 = F16x2 native Blackwell L2 atomic
template <int RATE_X2, int EP_MODE>
__device__ __forceinline__ void k31_tfq5_narrow_fp8_sb_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        const float* __restrict__ topk_w,
        void* __restrict__ out_accum,
        int topk,
        K31Tfq5NarrowFp8SbSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= len) {
            if (lane == 0u) { sm.u.gemm.x_scale[0][m] = 0.0f; sm.u.gemm.x_scale[1][m] = 0.0f; }
            sm.u.gemm.a[0][m * 36 + lane] = 0u;
            sm.u.gemm.a[1][m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    K31Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        uint32_t* sm_a = sm.u.gemm.a[stg];
        float* sm_sc = sm.u.gemm.x_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int slot = st + m;
            if (lane == 0u) sm_sc[m] = act_sc[(size_t)slot * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[(size_t)slot * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        const uint32_t ra0 = g;
        const uint32_t ra1 = g + 8u;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            k31_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t a0 = sm_a[ra0 * 36u + tc0 * 4u + t];
            const uint32_t a1 = sm_a[ra1 * 36u + tc0 * 4u + t];
            const uint32_t a2 = sm_a[ra0 * 36u + tc1 * 4u + t];
            const uint32_t a3 = sm_a[ra1 * 36u + tc1 * 4u + t];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                : "+f"(b0[0]), "+f"(b0[1]), "+f"(b0[2]), "+f"(b0[3]),
                  "+f"(b0[4]), "+f"(b0[5]), "+f"(b0[6]), "+f"(b0[7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float sl = __fmul_rn(fsc, sm_sc[g]);
        const float sh = __fmul_rn(fsc, sm_sc[g + 8u]);
        acc[0] = __fmaf_rn(b0[0], sl, acc[0]);
        acc[1] = __fmaf_rn(b0[1], sl, acc[1]);
        acc[2] = __fmaf_rn(b0[2], sh, acc[2]);
        acc[3] = __fmaf_rn(b0[3], sh, acc[3]);
        acc[4] = __fmaf_rn(b0[4], sl, acc[4]);
        acc[5] = __fmaf_rn(b0[5], sl, acc[5]);
        acc[6] = __fmaf_rn(b0[6], sh, acc[6]);
        acc[7] = __fmaf_rn(b0[7], sh, acc[7]);
    }

    const int off128 = br * 128;
    if constexpr (EP_MODE == 0) {
        const int r0 = (int)g;
        const int r1 = r0 + 8;
        if (r0 < len) {
            float* dst = C_raw + (size_t)(st + r0) * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
        }
        if (r1 < len) {
            float* dst = C_raw + (size_t)(st + r1) * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
        }
    } else {
        // 2 passes of 8 rows reusing sm.u.ep_row[8][128] (0 extra SMEM!)
        __syncthreads();
        sm.u.ep_row[g][c_lo]      = acc[0];
        sm.u.ep_row[g][c_lo + 1u] = acc[1];
        sm.u.ep_row[g][c_hi]      = acc[4];
        sm.u.ep_row[g][c_hi + 1u] = acc[5];
        __syncthreads();
        if ((int)warp < len) {
            const int pair = sm.pairs[warp];
            if constexpr (EP_MODE == 1) {
                k31_tfq5_q1417_red_row(sm.u.ep_row[warp], sm.sv, reinterpret_cast<int32_t*>(out_accum), pair / topk, off128, N, topk_w[pair], lane);
            } else {
                k31_tfq5_f16x2_red_row(sm.u.ep_row[warp], sm.sv, reinterpret_cast<__half*>(out_accum), pair / topk, off128, N, topk_w[pair], lane);
            }
        }
        if (len > 8) {
            __syncthreads();
            sm.u.ep_row[g][c_lo]      = acc[2];
            sm.u.ep_row[g][c_lo + 1u] = acc[3];
            sm.u.ep_row[g][c_hi]      = acc[6];
            sm.u.ep_row[g][c_hi + 1u] = acc[7];
            __syncthreads();
            const int r = 8 + (int)warp;
            if (r < len) {
                const int pair = sm.pairs[r];
                if constexpr (EP_MODE == 1) {
                    k31_tfq5_q1417_red_row(sm.u.ep_row[warp], sm.sv, reinterpret_cast<int32_t*>(out_accum), pair / topk, off128, N, topk_w[pair], lane);
                } else {
                    k31_tfq5_f16x2_red_row(sm.u.ep_row[warp], sm.sv, reinterpret_cast<__half*>(out_accum), pair / topk, off128, N, topk_w[pair], lane);
                }
            }
        }
    }
}

template <int RATE_X2, bool TO_SMEM>
__device__ __forceinline__ void k31_tfq5_wide_fp8_sb_accum_to(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        K31Tfq5WideFp8SbSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= len) {
            if (lane == 0u) sm.u.gemm.x_scale[m] = 0.0f;
            sm.u.gemm.a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    K31Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < len; m += 8) {
            const int slot = st + m;
            if (lane == 0u) sm.u.gemm.x_scale[m] = act_sc[(size_t)slot * nbc + bc];
            sm.u.gemm.a[m * 36 + lane] = act_u32[(size_t)slot * stride_u32 + bc * 32 + lane];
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
            k31_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < len) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.u.gemm.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.u.gemm.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.u.gemm.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.u.gemm.a[ra1 * 36u + tc1 * 4u + t];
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
            if (ms * 16 < len) {
                const float sl = __fmul_rn(fsc, sm.u.gemm.x_scale[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm.u.gemm.x_scale[ms * 16 + (int)g + 8]);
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

    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
    if constexpr (!TO_SMEM) {
        const int off128 = br * 128;
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int r0 = ms * 16 + (int)g;
            const int r1 = r0 + 8;
            if (r0 < len) {
                float* dst = C_raw + (size_t)(st + r0) * N + off128;
                *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][0], acc[ms][1]);
                *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][4], acc[ms][5]);
            }
            if (r1 < len) {
                float* dst = C_raw + (size_t)(st + r1) * N + off128;
                *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][2], acc[ms][3]);
                *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][6], acc[ms][7]);
            }
        }
    } else {
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int r0 = ms * 16 + (int)g;
            const int r1 = r0 + 8;
            if (r0 < len) {
                sm.u.ep_row[r0][c_lo]      = acc[ms][0];
                sm.u.ep_row[r0][c_lo + 1u] = acc[ms][1];
                sm.u.ep_row[r0][c_hi]      = acc[ms][4];
                sm.u.ep_row[r0][c_hi + 1u] = acc[ms][5];
            }
            if (r1 < len) {
                sm.u.ep_row[r1][c_lo]      = acc[ms][2];
                sm.u.ep_row[r1][c_lo + 1u] = acc[ms][3];
                sm.u.ep_row[r1][c_hi]      = acc[ms][6];
                sm.u.ep_row[r1][c_hi + 1u] = acc[ms][7];
            }
        }
    }
}

__device__ __forceinline__ void k31_tfq5_wide_fp8_sb_epilogue_q1417_smem(
        int len, int br, int N, int topk,
        const float* __restrict__ topk_w, int32_t* __restrict__ out_q1417,
        K31Tfq5WideFp8SbSm& sm) {
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int off128 = br * 128;
    for (int r = (int)warp; r < len; r += 8) {
        const int pair = sm.pairs[r];
        k31_tfq5_q1417_red_row(sm.u.ep_row[r], sm.sv, out_q1417, pair / topk, off128, N, topk_w[pair], lane);
    }
}

__device__ __forceinline__ void k31_tfq5_wide_fp8_sb_epilogue_f16x2_smem(
        int len, int br, int N, int topk,
        const float* __restrict__ topk_w, __half* __restrict__ out_f16,
        K31Tfq5WideFp8SbSm& sm) {
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int off128 = br * 128;
    for (int r = (int)warp; r < len; r += 8) {
        const int pair = sm.pairs[r];
        k31_tfq5_f16x2_red_row(sm.u.ep_row[r], sm.sv, out_f16, pair / topk, off128, N, topk_w[pair], lane);
    }
}

// 5c-1. Super-batched persistent narrow BM=16 FP8 TC w1+w3 (slot-indexed, 3 CTAs/SM!).
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w13_narrow_fp8_sb(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int D) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5NarrowFp8SbSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int is_w3 = (int)blockIdx.z;
    const int nbr = I >> 7, nbc = D >> 7;
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int len = tile_len[ti];
        if (len > 16) continue;
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
        const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_narrow_fp8_sb_body<R__, 0>(W_e, sc_e, a_fp8, a_sc, st, len, br, I, D, C_raw, nullptr, nullptr, 1, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 5c-2. Super-batched persistent wide BM=64 FP8 TC w1+w3 (slot-indexed, 2 CTAs/SM!).
extern "C" __global__ __launch_bounds__(256, 2) void k31_tfq5_moe_w13_wide_fp8_sb(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int D, int min_len) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5WideFp8SbSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int is_w3 = (int)blockIdx.z;
    const int nbr = I >> 7, nbc = D >> 7;
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int len = tile_len[ti];
        if (len < min_len) continue;
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
        const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_wide_fp8_sb_accum_to<R__, false>(W_e, sc_e, a_fp8, a_sc, st, len, br, I, D, C_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 5d. Super-batched persistent SiTU-GLU -> E4M3 mid_fp8 (slot-indexed, 100% L2-hot!).
//     grid: (I / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_tfq5_moe_situ_prep_w2_fp8_sb(
        const float* __restrict__ g_raw,
        const float* __restrict__ u_raw,
        const uint16_t* __restrict__ w1_sv,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,
        float* __restrict__ mid_sc,
        int I, float beta, float linear_beta) {
    K31_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;
    const int stride_u32 = I >> 2;
    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];
    __shared__ float sm_row[8 * 128];
    float* wrow = sm_row + warp * 128u;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        if (tid < 128u) {
            const size_t idx = (size_t)loc * I + off128 + (int)tid;
            const uint16_t r1 = __ldg(&w1_sv[idx]);
            const uint16_t r3 = __ldg(&w3_sv[idx]);
            const uint16_t r2 = __ldg(&w2_su[idx]);
            sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
            sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
            sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
        }
        __syncthreads();

        for (int m = (int)warp; m < len; m += 8) {
            const int slot = st + m;
            const float* gp = g_raw + (size_t)slot * I + off128;
            const float* up = u_raw + (size_t)slot * I + off128;
            float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
            float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
            k31_tfq5_fwht128_warp(vg);
            k31_tfq5_fwht128_warp(vu);

            float4 vm;
            vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.x, __half2float(sm_v1[lane +  0u])), __fmul_rn(vu.x, __half2float(sm_v3[lane +  0u])), beta, linear_beta))), __half2float(sm_u2[lane +  0u]));
            vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.y, __half2float(sm_v1[lane + 32u])), __fmul_rn(vu.y, __half2float(sm_v3[lane + 32u])), beta, linear_beta))), __half2float(sm_u2[lane + 32u]));
            vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.z, __half2float(sm_v1[lane + 64u])), __fmul_rn(vu.z, __half2float(sm_v3[lane + 64u])), beta, linear_beta))), __half2float(sm_u2[lane + 64u]));
            vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(k31_situ_pair(__fmul_rn(vg.w, __half2float(sm_v1[lane + 96u])), __fmul_rn(vu.w, __half2float(sm_v3[lane + 96u])), beta, linear_beta))), __half2float(sm_u2[lane + 96u]));
            k31_tfq5_fwht128_warp(vm);

            float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
            am = k31_warp_max(am);
            const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) mid_sc[(size_t)slot * nbr + br] = sc_o;
            wrow[lane +  0u] = __fmul_rn(vm.x, inv_o);
            wrow[lane + 32u] = __fmul_rn(vm.y, inv_o);
            wrow[lane + 64u] = __fmul_rn(vm.z, inv_o);
            wrow[lane + 96u] = __fmul_rn(vm.w, inv_o);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            mid_fp8[(size_t)slot * stride_u32 + br * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 5e-1. Super-batched narrow BM=16 FP8 TC w2 with FUSED `FWHT-128 * w2_sv * topk_w -> Q14.17 red.global.add.s32`!
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w2_narrow_fp8_q1417_sb(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const float* __restrict__ topk_w,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        int32_t* __restrict__ out_q1417,
        int D, int I, int topk) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5NarrowFp8SbSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= D) return;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int nbr = D >> 7, nbc = I >> 7;
    const int off128 = br * 128;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int len = tile_len[ti];
        if (len > 16) continue;
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        if (tid < 128u) {
            const uint16_t raw = __ldg(&w2_sv[(size_t)loc * D + off128 + (int)tid]);
            sm.sv[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        const uint32_t* W_e = w2_slab + w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)w2_rx2[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_narrow_fp8_sb_body<R__, 1>(W_e, sc_e, mid_fp8, mid_sc, st, len, br, D, I, nullptr, topk_w, out_q1417, topk, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 5e-2. Super-batched persistent wide BM=64 FP8 TC w2 with FUSED `FWHT-128 * w2_sv * topk_w -> Q14.17 red.global.add.s32`!
//       Persistent `ti` loop loads `sm.lut8` ONCE per CTA (`grid: (D/128, min(max_tiles_sb, 32), 1)`)!
extern "C" __global__ __launch_bounds__(256, 2) void k31_tfq5_moe_w2_wide_fp8_q1417_sb(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const float* __restrict__ topk_w,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        int32_t* __restrict__ out_q1417,
        int D, int I, int topk, int min_len) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5WideFp8SbSm sm;
    __shared__ int s_ntiles;
    __shared__ int s_ti;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_ntiles = ntiles_ptr[0];
        s_ti = (int)blockIdx.y;
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();
    if ((int)blockIdx.y >= s_ntiles) return;
    if ((int)blockIdx.x * 128 >= D) return;

    while (s_ti < s_ntiles) {
        const int ti = s_ti;
        const int len = tile_len[ti];
        if (len >= min_len) {
            const int br = (int)blockIdx.x;
            const int loc = tile_loc[ti];
            const int st = tile_start[ti];
            const int nbr = D >> 7, nbc = I >> 7;
            if (tid < 64u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
            if (tid < 128u) {
                const uint16_t raw = __ldg(&w2_sv[(size_t)loc * D + br * 128 + (int)tid]);
                sm.sv[tid] = *reinterpret_cast<const __half*>(&raw);
            }
            const uint32_t* W_e = w2_slab + w2_offs[loc];
            const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
            const uint32_t rx2 = (uint32_t)w2_rx2[loc];
            K31_TFQ5_SWITCH_RATE(rx2,
                k31_tfq5_wide_fp8_sb_accum_to<R__, true>(W_e, sc_e, mid_fp8, mid_sc, st, len, br, D, I, nullptr, sm));
            k31_tfq5_wide_fp8_sb_epilogue_q1417_smem(len, br, D, topk, topk_w, out_q1417, sm);
        }
        __syncthreads();
        if (tid == 0u) s_ti += (int)gridDim.y;
        __syncthreads();
    }
}

// 5f. Convert Q14.17 `out_q1417[0..n)` -> `out_bf16[0..n)` AND self-zero `out_q1417` in 1 vectorized pass!
//     grid: (((n / 4) + 255) / 256, 1, 1), block: 256  (requires n % 4 == 0, D = 3584 is /128)
extern "C" __global__ __launch_bounds__(256) void k31_q1417_to_bf16_zero(
        int32_t* __restrict__ q1417_io,
        __nv_bfloat16* __restrict__ out_bf16,
        int n) {
    K31_PDL_ENTRY();
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int n4 = n >> 2;
    if (i4 >= n4) return;
    constexpr float INV_Q1417 = 1.0f / 131072.0f;
    int4* p_in = reinterpret_cast<int4*>(q1417_io);
    const int4 v = p_in[i4];
    p_in[i4] = make_int4(0, 0, 0, 0);
    __nv_bfloat162 b0 = __floats2bfloat162_rn((float)v.x * INV_Q1417, (float)v.y * INV_Q1417);
    __nv_bfloat162 b1 = __floats2bfloat162_rn((float)v.z * INV_Q1417, (float)v.w * INV_Q1417);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    reinterpret_cast<uint2*>(out_bf16)[i4] = u;
}

// 5g-1. W7b: Super-batched narrow BM=16 FP8 TC w2 with FUSED `FWHT-128 * w2_sv * topk_w -> red.global.add.noftz.f16x2`!
extern "C" __global__ __launch_bounds__(256, 3) void k31_tfq5_moe_w2_narrow_fp8_f16x2_sb(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const float* __restrict__ topk_w,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        __half* __restrict__ out_f16,
        int D, int I, int topk) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5NarrowFp8SbSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= D) return;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int nbr = D >> 7, nbc = I >> 7;
    const int off128 = br * 128;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int len = tile_len[ti];
        if (len > 16) continue;
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        if (tid < 128u) {
            const uint16_t raw = __ldg(&w2_sv[(size_t)loc * D + off128 + (int)tid]);
            sm.sv[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        const uint32_t* W_e = w2_slab + w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)w2_rx2[loc];
        K31_TFQ5_SWITCH_RATE(rx2,
            k31_tfq5_narrow_fp8_sb_body<R__, 2>(W_e, sc_e, mid_fp8, mid_sc, st, len, br, D, I, nullptr, topk_w, out_f16, topk, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 5g-2. W7b: Super-batched persistent wide BM=64 FP8 TC w2 with FUSED `red.global.add.noftz.f16x2` (2x smaller L2 buffer + 2x fewer atomics)!
extern "C" __global__ __launch_bounds__(256, 2) void k31_tfq5_moe_w2_wide_fp8_f16x2_sb(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const float* __restrict__ topk_w,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        __half* __restrict__ out_f16,
        int D, int I, int topk, int min_len) {
    K31_PDL_ENTRY();
    __shared__ K31Tfq5WideFp8SbSm sm;
    __shared__ int s_ntiles;
    __shared__ int s_ti;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_ntiles = ntiles_ptr[0];
        s_ti = (int)blockIdx.y;
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();
    if ((int)blockIdx.y >= s_ntiles) return;
    if ((int)blockIdx.x * 128 >= D) return;

    while (s_ti < s_ntiles) {
        const int ti = s_ti;
        const int len = tile_len[ti];
        if (len >= min_len) {
            const int br = (int)blockIdx.x;
            const int loc = tile_loc[ti];
            const int st = tile_start[ti];
            const int nbr = D >> 7, nbc = I >> 7;
            if (tid < 64u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
            if (tid < 128u) {
                const uint16_t raw = __ldg(&w2_sv[(size_t)loc * D + br * 128 + (int)tid]);
                sm.sv[tid] = *reinterpret_cast<const __half*>(&raw);
            }
            const uint32_t* W_e = w2_slab + w2_offs[loc];
            const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
            const uint32_t rx2 = (uint32_t)w2_rx2[loc];
            K31_TFQ5_SWITCH_RATE(rx2,
                k31_tfq5_wide_fp8_sb_accum_to<R__, true>(W_e, sc_e, mid_fp8, mid_sc, st, len, br, D, I, nullptr, sm));
            k31_tfq5_wide_fp8_sb_epilogue_f16x2_smem(len, br, D, topk, topk_w, out_f16, sm);
        }
        __syncthreads();
        if (tid == 0u) s_ti += (int)gridDim.y;
        __syncthreads();
    }
}

// 5h. W7b: Convert FP16 accumulator `f16_io[0..n)` -> `out_bf16[0..n)` AND self-zero `f16_io` in 1 vectorized pass!
//     grid: (((n / 4) + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_f16_to_bf16_zero(
        __half* __restrict__ f16_io,
        __nv_bfloat16* __restrict__ out_bf16,
        int n) {
    K31_PDL_ENTRY();
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int n4 = n >> 2;
    if (i4 >= n4) return;
    uint2* p_in = reinterpret_cast<uint2*>(f16_io);
    const uint2 v = p_in[i4];
    p_in[i4] = make_uint2(0u, 0u);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    reinterpret_cast<uint2*>(out_bf16)[i4] = u;
}
