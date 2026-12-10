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

union Mc5Tfq5SmBuf {
    __half a[16 * 136];
    float  out[16 * 128];
};

struct alignas(16) Mc5Tfq5Sm {
    uint16_t      lut[2048];
    uint16_t      su[128];
    float         sc[16];
    Mc5Tfq5SmBuf  buf;
};

// 1. Joint Gate (`rx2=5`) + Up (`rx2=6`) Split-K Tensor-Core Pass (`mc5_tfq5_gu_part`)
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
            if (lane == 0u) sm.sc[m] = 0.0f;
            reinterpret_cast<uint2*>(sm.buf.a + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        if (tid < 128u) sm.su[tid] = __ldg(&su_e[bc * 128 + (int)tid]);
        __syncthreads();

        const float su0 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane +  0u]));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 32u]));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 64u]));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&sm.su[lane + 96u]));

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
            if (lane == 0u) sm.sc[m] = sc_a;
            __half* dst = sm.buf.a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        __syncthreads();

        const float s_lo = sm.sc[r_lo], s_hi = sm.sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
        mc5_tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm.buf.a, warp, lane);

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
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mc5_tfq5_gu_part(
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

        const float s_lo = sm.sc[r_lo], s_hi = sm.sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
        mc5_tfq5_mma_block_fp16<RATE_X2>(blk_acc, W_blk, sm.lut, sm.buf.a, warp, lane);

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
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mc5_tfq5_down(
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
// 4. Raw BF16 Grouped MoE Reference Kernels (for the MiniCPM5-15B-A2.5B reference pack parity!)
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
