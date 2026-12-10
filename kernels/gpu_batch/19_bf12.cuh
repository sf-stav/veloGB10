// =============================================================================
// Lossless `bf12` (`16b -> 12b`, exact -25.0% VRAM/DRAM, 0-ULP bit-identical to BF16)
// SM121a kernels for `GpuModel` dense projections, `lm_head`, stacked MoE, and PLE:
//   - gemm_bf12_b / gemm_bf12_f32_b : B32-native dense/lm_head GEMM (B=1..16, binv exact)
//   - dequant_bf12_tiled_b          : Exact 0-ULP unpack to BF16 scratch for cuBLAS prefill
//   - moe_bf12_gu_silu_b            : Tile-grouped fused Gate+Up+SiLU*Up MoE (B=1..256)
//   - moe_bf12_down_b               : Tile-grouped Down MoE -> FP32 pair_out (zero atomics)
//   - ple_gather_bf12_b             : Exact 0-ULP 192B/row PLE gather (40.96 GB -> 30.76 GB)
//
// Zero `.local` PTX spills; 100% CUDA-graph safe; 0.0000000 batch invariant.
// =============================================================================
#pragma once

__device__ __forceinline__ unsigned long long bf12_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 bf12_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 bf12_ldw2(const void* p) {
    uint2 v;
    const unsigned long long pol = bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 bf12_lda4(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ bool bf12_has_esc(uint32_t e) {
    const uint32_t x = e & (e >> 1);
    return ((x & (x >> 2)) & 0x11111111u) != 0u;
}
__device__ __forceinline__ uint32_t bf12_dec2(uint32_t sm2, uint32_t nib2, uint32_t eb) {
    const uint32_t c0 = nib2 & 0xFu, c1 = (nib2 >> 4) & 0xFu;
    const uint32_t e0 = c0 ? (eb + c0 - 1u) : 0u;
    const uint32_t e1 = c1 ? (eb + c1 - 1u) : 0u;
    const uint32_t s0 = sm2 & 0xFFu, s1 = (sm2 >> 8) & 0xFFu;
    const uint32_t b0 = ((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu);
    const uint32_t b1 = ((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu);
    return b0 | (b1 << 16);
}
__device__ __forceinline__ uint16_t bf12_esc_find_u32(
    const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk < key) lo = mid + 1;
        else if (mk > key) hi = mid;
        else return (uint16_t)(kv & 0xFFFFu);
    }
    return 0;
}
__device__ __forceinline__ uint16_t bf12_esc_find_u64(
    const uint64_t* __restrict__ esc, int lo, int hi, uint64_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint64_t mk = kv >> 16;
        if (mk < key) lo = mid + 1;
        else if (mk > key) hi = mid;
        else return (uint16_t)(kv & 0xFFFFu);
    }
    return 0;
}
__device__ __forceinline__ uint4 bf12_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o;
    o.x = bf12_dec2(sm.x,        e_nib,       eb);
    o.y = bf12_dec2(sm.x >> 16,  e_nib >> 8,  eb);
    o.z = bf12_dec2(sm.y,        e_nib >> 16, eb);
    o.w = bf12_dec2(sm.y >> 16,  e_nib >> 24, eb);
    if (__builtin_expect(bf12_has_esc(e_nib), 0)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)bf12_esc_find_u32(esc, e0, e1, key_base + (uint32_t)j);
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
__device__ __forceinline__ void bf12_mma_step(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bf12_mma_group(
    float acc[4], const uint4 xa, const uint4 xb, const uint4 w
) {
    bf12_mma_step(acc, xa.x, xb.x, xa.y, xb.y, w.x, w.y);
    bf12_mma_step(acc, xa.z, xb.z, xa.w, xb.w, w.z, w.w);
}

// =============================================================================
// 1. Dense / lm_head B32-native `bf12` GEMM (`gemm_bf12_b` / `gemm_bf12_f32_b`)
//    C[b, m] = sum_k X[b, k] * W[m, k] for b in [0, N), m in [0, M).
//    Grid: (ceil(ntiles / 2), ceil(N / 16), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
//    Requires K % 32 == 0. 0-ULP weights, 0.0000000 batch invariant across N=1..16.
// =============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void gemm_bf12_body(
    void* __restrict__ C_raw,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X_bf,
    int M, int K, int N, int ntiles
) {
    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const bool live = tile < ntiles;

    const int b_base = blockIdx.y * 16;
    const int b_rem  = min(16, N - b_base);
    if (b_rem <= 0) return;

    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int G  = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = b_base + min(gid, b_rem - 1);
        const int tb = b_base + ((b_rem > 8) ? min(gid + 8, b_rem - 1) : 0);
        const uint16_t* X  = reinterpret_cast<const uint16_t*>(X_bf);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile);
        const int e1 = __ldg(esc_off + tile + 1);
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        int g = g0;
        for (; g + 2 <= g1; g += 2) {
            uint4 sm[2];
            uint2 en[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint8_t* bg = wt + (size_t)(g + u) * 768;
                sm[u] = bf12_ldw4(bg + lane * 16);
                en[u] = bf12_ldw2(bg + 512 + lane * 8);
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 a = bf12_lda4(xa + (g + u) * 32);
                const uint4 b = (b_rem > 8) ? bf12_lda4(xb + (g + u) * 32) : a;
                const uint32_t kb = ((uint32_t)(g + u) << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb, esc_kv, e0, e1, kb);
                const uint4 b1 = bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb, esc_kv, e0, e1, kb | 256u);
                bf12_mma_group(acc[0], a, b, b0);
                bf12_mma_group(acc[1], a, b, b1);
            }
        }
        for (; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (b_rem > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = tile * 16 + 8 * h + 2 * tig;
        float s0 = red[warp][lane][h * 4 + 0];
        float s1 = red[warp][lane][h * 4 + 1];
        float s2 = red[warp][lane][h * 4 + 2];
        float s3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 += red[warp + j][lane][h * 4 + 0];
            s1 += red[warp + j][lane][h * 4 + 1];
            s2 += red[warp + j][lane][h * 4 + 2];
            s3 += red[warp + j][lane][h * 4 + 3];
        }
        if (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_raw);
            if (gid < b_rem) {
                const size_t base = (size_t)(b_base + gid) * M + col0;
                if (col0 < M)     C[base]     = s0;
                if (col0 + 1 < M) C[base + 1] = s1;
            }
            if (gid + 8 < b_rem) {
                const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                if (col0 < M)     C[base]     = s2;
                if (col0 + 1 < M) C[base + 1] = s3;
            }
        } else {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
            if (gid < b_rem) {
                const size_t base = (size_t)(b_base + gid) * M + col0;
                if (col0 < M)     C[base]     = f2b(s0);
                if (col0 + 1 < M) C[base + 1] = f2b(s1);
            }
            if (gid + 8 < b_rem) {
                const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                if (col0 < M)     C[base]     = f2b(s2);
                if (col0 + 1 < M) C[base + 1] = f2b(s3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void gemm_bf12_b(
    __nv_bfloat16* __restrict__ C,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X,
    int M, int K, int N, int ntiles
) {
    gemm_bf12_body<false>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 6) void gemm_bf12_f32_b(
    float* __restrict__ C,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X,
    int M, int K, int N, int ntiles
) {
    gemm_bf12_body<true>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

// =============================================================================
// 2. Exact 0-ULP Unpack to Row-Major BF16 Scratch for cuBLAS Prefill (`dequant_bf12_tiled_b`)
//    Grid: (ntiles, ceil((K/32) / 8), 1), Block: (256, 1, 1) -> 1 warp per (tile, g)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void dequant_bf12_tiled_b(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    int M, int K
) {
    const int tile = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int G    = K >> 5;
    const int g    = blockIdx.y * 8 + warp;
    if (g >= G) return;

    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int e0  = __ldg(esc_off + tile);
    const int e1  = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * G + (size_t)g) * 768;
    const uint4 sm = bf12_ldw4(bg + lane * 16);
    const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
    const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
    const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);

    const int row0 = tile * 16 + gid;
    const int row1 = row0 + 8;
    const int col  = g * 32 + tig * 8;
    if (row0 < M) *reinterpret_cast<uint4*>(out + (size_t)row0 * K + col) = b0;
    if (row1 < M) *reinterpret_cast<uint4*>(out + (size_t)row1 * K + col) = b1;
}

// =============================================================================
// 3. Tile-Grouped `bf12` MoE Fused Gate+Up+SiLU*Up (`moe_bf12_gu_silu_b`)
//    gate_up packed as ONE Bf12B32 of [e_span * 2*I, H] (each expert = 2*(I/16) tiles:
//    first I/16 tiles = gate, next I/16 tiles = up).
//    Grid: (max_tiles, ceil((I / 16) / 2), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_bf12_gu_silu_b(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    uint32_t hi_packed
) {
    const int H = (int)(hi_packed >> 16);
    const int I = (int)(hi_packed & 0xFFFFu);
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ int   s_tok[16];
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];
    if (threadIdx.x < 16) {
        s_tok[threadIdx.x] = sorted_tok[off + (threadIdx.x < cnt ? threadIdx.x : 0)];
    }
    __syncthreads();

    const int i_tiles = I >> 4;
    const int rt      = blockIdx.y * TPB + tl;
    const bool live   = rt < i_tiles;
    const int G       = H >> 5;
    const int g0      = (ks * G) / KS;
    const int g1      = ((ks + 1) * G) / KS;

    const uint16_t* X  = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* xa = X + (size_t)s_tok[gid]     * H + 8 * tig;
    const uint16_t* xb = X + (size_t)s_tok[gid + 8] * H + 8 * tig;

    const int exp_t0 = eloc * (2 * i_tiles);

    // ---- Pass 1: Gate ----
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int tg = exp_t0 + rt;
        const int e0 = __ldg(esc_off + tg);
        const int e1 = __ldg(esc_off + tg + 1);
        const uint8_t* wt = W12 + (size_t)tg * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    float gv[2][4];
    if (ks == 0 && live) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = red[warp][lane][h * 4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) s += red[warp + j][lane][h * 4 + r];
                gv[h][r] = s;
            }
    }
    __syncthreads();

    // ---- Pass 2: Up ----
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int tu = exp_t0 + i_tiles + rt;
        const int e0 = __ldg(esc_off + tu);
        const int e1 = __ldg(esc_off + tu + 1);
        const uint8_t* wt = W12 + (size_t)tu * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = rt * 16 + 8 * h + 2 * tig;
        float u0 = red[warp][lane][h * 4 + 0];
        float u1 = red[warp][lane][h * 4 + 1];
        float u2 = red[warp][lane][h * 4 + 2];
        float u3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            u0 += red[warp + j][lane][h * 4 + 0];
            u1 += red[warp + j][lane][h * 4 + 1];
            u2 += red[warp + j][lane][h * 4 + 2];
            u3 += red[warp + j][lane][h * 4 + 3];
        }
        if (gid < cnt) {
            const size_t base = (size_t)(off + gid) * I + col0;
            act_buf[base]     = f2b(silu_f(gv[h][0]) * u0);
            act_buf[base + 1] = f2b(silu_f(gv[h][1]) * u1);
        }
        if (gid + 8 < cnt) {
            const size_t base = (size_t)(off + gid + 8) * I + col0;
            act_buf[base]     = f2b(silu_f(gv[h][2]) * u2);
            act_buf[base + 1] = f2b(silu_f(gv[h][3]) * u3);
        }
    }
}

// =============================================================================
// 4. Tile-Grouped `bf12` MoE Down Projection (`moe_bf12_down_b`)
//    down packed as ONE Bf12B32 of [e_span * H, I].
//    Writes FP32 directly to pair_out[pair_pos[off + n] * H + r] (zero atomics!).
//    Grid: (max_tiles, ceil((H / 16) / 2), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_bf12_down_b(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    uint32_t hi_packed
) {
    const int H = (int)(hi_packed >> 16);
    const int I = (int)(hi_packed & 0xFFFFu);
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];

    const int h_tiles = H >> 4;
    const int rt      = blockIdx.y * TPB + tl;
    const bool live   = rt < h_tiles;
    const int G       = I >> 5;
    const int g0      = (ks * G) / KS;
    const int g1      = ((ks + 1) * G) / KS;

    const uint16_t* A  = reinterpret_cast<const uint16_t*>(act_buf);
    const uint16_t* xa = A + (size_t)(off + (gid     < cnt ? gid     : 0)) * I + 8 * tig;
    const uint16_t* xb = A + (size_t)(off + (gid + 8 < cnt ? gid + 8 : 0)) * I + 8 * tig;

    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int td = eloc * h_tiles + rt;
        const int e0 = __ldg(esc_off + td);
        const int e1 = __ldg(esc_off + td + 1);
        const uint8_t* wt = W12 + (size_t)td * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    const int pp0 = (gid     < cnt) ? pair_pos[off + gid]     : 0;
    const int pp1 = (gid + 8 < cnt) ? pair_pos[off + gid + 8] : 0;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = rt * 16 + 8 * h + 2 * tig;
        float s0 = red[warp][lane][h * 4 + 0];
        float s1 = red[warp][lane][h * 4 + 1];
        float s2 = red[warp][lane][h * 4 + 2];
        float s3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 += red[warp + j][lane][h * 4 + 0];
            s1 += red[warp + j][lane][h * 4 + 1];
            s2 += red[warp + j][lane][h * 4 + 2];
            s3 += red[warp + j][lane][h * 4 + 3];
        }
        if (gid < cnt) {
            const size_t base = (size_t)pp0 * H + col0;
            pair_out[base]     = s0;
            pair_out[base + 1] = s1;
        }
        if (gid + 8 < cnt) {
            const size_t base = (size_t)pp1 * H + col0;
            pair_out[base]     = s2;
            pair_out[base + 1] = s3;
        }
    }
}

// =============================================================================
// 5. Exact 0-ULP `bf12` PLE Row Gather (`ple_gather_bf12_b`)
//    Each row r in `buf` is `row_bytes = dim + dim/2` (= 192 B for dim=128):
//      [0 .. dim)             : sm[dim]  (1 byte/elem)
//      [dim .. dim + dim/2)   : exp[dim/2] (low nib = 2*j, high nib = 2*j+1)
//    Escapes stored sorted in `esc_kv`: ((row << 26) | (col << 16) | raw_bf16),
//    bucketed per `bucket_rows` rows in `esc_off[n_buckets + 1]`. (Supports dim <= 1024.)
//    Grid: grid(nrec * (dim / 2)), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void ple_gather_bf12_b(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ buf,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    const long long* __restrict__ ids,
    uint32_t eb,
    int nrec, int dim, int bucket_rows
) {
    const int half_d = dim >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrec * half_d) return;

    const int rec = idx / half_d;
    const int j   = idx - rec * half_d;
    const long long row = ids[rec];
    const size_t row_bytes = (size_t)dim + (size_t)half_d;
    const uint8_t* rp = buf + (size_t)row * row_bytes;

    const uint32_t sm2  = (uint32_t)rp[2 * j] | ((uint32_t)rp[2 * j + 1] << 8);
    const uint32_t nib2 = (uint32_t)rp[dim + j];
    uint32_t out2 = bf12_dec2(sm2, nib2, eb);

    if (__builtin_expect(((nib2 & 0xFu) == 0xFu) || ((nib2 >> 4) == 0xFu), 0)) {
        const int bkt = (int)(row / (long long)bucket_rows);
        const int e0  = __ldg(esc_off + bkt);
        const int e1  = __ldg(esc_off + bkt + 1);
        if ((nib2 & 0xFu) == 0xFu) {
            const uint64_t key = ((uint64_t)row << 10) | (uint64_t)(2 * j);
            const uint32_t raw = (uint32_t)bf12_esc_find_u64(esc_kv, e0, e1, key);
            out2 = (out2 & 0xFFFF0000u) | raw;
        }
        if ((nib2 >> 4) == 0xFu) {
            const uint64_t key = ((uint64_t)row << 10) | (uint64_t)(2 * j + 1);
            const uint32_t raw = (uint32_t)bf12_esc_find_u64(esc_kv, e0, e1, key);
            out2 = (out2 & 0x0000FFFFu) | (raw << 16);
        }
    }
    reinterpret_cast<uint32_t*>(out)[idx] = out2;
}
