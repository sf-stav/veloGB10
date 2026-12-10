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

union GbTfq5SmBuf {
    __half a[16 * 136];
    float  out[16 * 128];
};

struct alignas(16) GbTfq5Sm {
    uint16_t    lut[2048];
    uint16_t    su[128];
    float       sc[16];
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
            if (lane == 0u) sm.sc[m] = 0.0f;
            reinterpret_cast<uint2*>(sm.buf.a + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        if (tid < 128u) {
            sm.su[tid] = __ldg(&su_e[bc * 128 + (int)tid]);
        }
        __syncthreads();

        const float su0 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane +  0u]));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 32u]));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 64u]));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 96u]));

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
            if (lane == 0u) sm.sc[m] = sc_a;
            __half* dst = sm.buf.a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        __syncthreads();

        const float s_lo = sm.sc[r_lo];
        const float s_hi = sm.sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
        tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm.buf.a, warp, lane);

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
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_gu_part_b(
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
            if (lane == 0u) sm.sc[m] = 0.0f;
            reinterpret_cast<uint2*>(sm.buf.a + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair_idx = (size_t)(p0 + m);
            if (lane == 0u) sm.sc[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)moe_ni + bc * 128);
            reinterpret_cast<uint2*>(sm.buf.a + m * 136)[lane] = s2[lane];
        }
        __syncthreads();

        const float s_lo = sm.sc[r_lo];
        const float s_hi = sm.sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
        tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm.buf.a, warp, lane);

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
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_b(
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
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
                    );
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
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
                    );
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
