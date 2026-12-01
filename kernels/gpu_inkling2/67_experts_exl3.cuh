// gpu_inkling2/67_experts_exl3.cuh — EXL3 mul1 grouped-expert kernels for Inkling-2-Small (and any EXL3 Inkling-2 pack).
// Section of gpu_inkling2.cu (copied & specialized from gpu_naive/01_decode_hadamard_gemm_wide.cuh; Flash-Next / Naive
// files untouched). Supports uniform-per-layer BPB in {40, 48, 56, 64, 80} = {2.5, 3, 3.5, 4, 5} bpw (mul1 codebook,
// half-integer mask 0xAAAA for 2.5 / 3.5 bpw), orthonormal 128-point Hadamard suh / svh, and fused Softcapped SwiGLU
// (gate cap 4.0, up cap 25.0). Batch-invariant across decode (M <= 16), verify (MT = 1), and prefill (MT = 4): identical
// K-ascending fp32 MMA accumulation and rounding points.

#define IK2X_MUL1 0x83DCD12Du
#define IK2X_WIDE_KS 8

__device__ __forceinline__ float ik2x_h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ __half ik2x_f2h(float f) { return __float2half_rn(f); }

__device__ __forceinline__ uint16_t ik2x_dq_from(const uint32_t* __restrict__ ring, int i0m, int i1m, int sf) {
    const unsigned lo = ring[i1m];
    const unsigned hi = ring[i0m];
    const unsigned idx = __funnelshift_r(lo, hi, (unsigned)sf) & 0xFFFFu;
    const unsigned sum = __dp4a(idx * IK2X_MUL1, 0x01010101u, 0x00006400u);
    const __half h = __ushort_as_half((unsigned short)sum);
    const __half w16 = __hfma(h, __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931));
    return (uint16_t)__half_as_ushort(w16);
}

template <int BPB>
__device__ __forceinline__ int ik2x_win_end(int t) {
    if constexpr (BPB % 16 == 0) {
        return (t + 257) * (BPB / 16);
    } else {
        constexpr int KA = BPB / 16;   // 2 for 2.5 bpw (40), 3 for 3.5 bpw (56)
        const int j = (t & 15) + 1;
        return (t >> 4) * BPB + KA * j + (j >> 1) + 16 * BPB;
    }
}

template <int BPB>
__device__ __forceinline__ void ik2x_win(int t, int& i0m, int& i1m, int& sf) {
    constexpr int WW = BPB / 2;
    const int b1 = ik2x_win_end<BPB>(t);
    const int i0 = (b1 - 16) >> 5;
    const int i1 = (b1 - 1) >> 5;
    i0m = i0 % WW;
    i1m = i1 % WW;
    sf = ((i1 + 1) << 5) - b1;
}

__device__ __forceinline__ int ik2x_tmap(int r, int c) {
    const int l = 8 * ((c >> 1) & 3) + ((r & 7) >> 1);
    return 8 * l + (r & 1) + 2 * ((r >> 3) & 1) + 4 * (c >> 3) + 32 * (c & 1);
}

template <int BPB>
__device__ __forceinline__ void ik2x_slot_windows(int lane, int* s_i0m, int* s_i1m, int* s_sf) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = 2 * (lane & 3) + (s & 1) + 8 * (s >> 1);
            const int c = 8 * h + (lane >> 2);
            ik2x_win<BPB>(ik2x_tmap(r, c), s_i0m[h * 4 + s], s_i1m[h * 4 + s], s_sf[h * 4 + s]);
        }
    }
}

__device__ __forceinline__ void ik2x_had128(float v[4], int lane) {
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int len = 1 << s;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & len) == 0) {
                const float a = v[r], b = v[r + len];
                v[r] = a + b;
                v[r + len] = a - b;
            }
        }
    }
    #pragma unroll
    for (int s = 2; s < 7; ++s) {
        const unsigned mask = (unsigned)(1u << (s - 2));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float t = __shfl_xor_sync(0xFFFFFFFFu, v[r], mask);
            v[r] = (lane & mask) ? (t - v[r]) : (v[r] + t);
        }
    }
    const float hnorm = 0.08838834764831845f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] *= hnorm;
}

#define IK2X_BPB_SWITCH(CALL)                          \
    switch (bpb) {                                     \
        case 40: { constexpr int BPB = 40; CALL; break; } \
        case 48: { constexpr int BPB = 48; CALL; break; } \
        case 56: { constexpr int BPB = 56; CALL; break; } \
        case 64: { constexpr int BPB = 64; CALL; break; } \
        case 80: { constexpr int BPB = 80; CALL; break; } \
        default: break;                                \
    }

// ---------------------------------------------------------------------------
// Decode Hadamard input prep (M <= 16): for every active slot 0..*esel,
//   xh_g[slot][m] = H128(x[m] * suh_g[idxmap[slot]]),
//   xh_u[slot][m] = H128(x[m] * suh_u[idxmap[slot]]).
// grid (emax, M), block 256 (8 warps sweep K/128 blocks).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink2_exl3_had_suh_dec(
        const __half* __restrict__ x, const __half* __restrict__ suh_g, const __half* __restrict__ suh_u,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        __half* __restrict__ xh_g, __half* __restrict__ xh_u, int M, int K) {
    INK2_PDL_ENTRY();
    const int slot = blockIdx.x;
    if (slot >= *esel) return;
    const int m = blockIdx.y;
    const int le = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const __half* xr = x + (size_t)m * K;
    const __half* sg = suh_g + (size_t)le * K;
    const __half* su = suh_u + (size_t)le * K;
    __half* og = xh_g + ((size_t)slot * M + m) * K;
    __half* ou = xh_u + ((size_t)slot * M + m) * K;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float xv[4], v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = ik2x_h2f(xr[off + q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = xv[q] * ik2x_h2f(sg[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) og[off + q] = ik2x_f2h(v[q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = xv[q] * ik2x_h2f(su[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) ou[off + q] = ik2x_f2h(v[q]);
    }
}

// ---------------------------------------------------------------------------
// Decode fused output Hadamard (gate & up) + Softcapped SwiGLU + down input Hadamard:
//   g = H128(g_raw) * svh_g[le], u = H128(u_raw) * svh_u[le],
//   act = ik2m_act(g, u), din = H128(act * suh_d[le]) -> f16 [esel][M][INTER].
// grid (emax, M), block 256 (8 warps sweep INTER/128 blocks).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink2_exl3_swiglu_had_dec(
        const __half* __restrict__ g_raw, const __half* __restrict__ u_raw,
        const __half* __restrict__ svh_g, const __half* __restrict__ svh_u, const __half* __restrict__ suh_d,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        __half* __restrict__ din, int M, int INTER) {
    INK2_PDL_ENTRY();
    const int slot = blockIdx.x;
    if (slot >= *esel) return;
    const int m = blockIdx.y;
    const int le = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = INTER >> 7;
    const size_t row_off = ((size_t)slot * M + m) * INTER;
    const __half* gr = g_raw + row_off;
    const __half* ur = u_raw + row_off;
    const __half* svg = svh_g + (size_t)le * INTER;
    const __half* svu = svh_u + (size_t)le * INTER;
    const __half* sud = suh_d + (size_t)le * INTER;
    __half* dst = din + row_off;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float gv[4], uv[4], av[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) gv[q] = ik2x_h2f(gr[off + q]);
        ik2x_had128(gv, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) uv[q] = ik2x_h2f(ur[off + q]);
        ik2x_had128(uv, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float g = gv[q] * ik2x_h2f(svg[off + q]);
            const float u = uv[q] * ik2x_h2f(svu[off + q]);
            const float act = ik2x_h2f(ik2x_f2h(ik2m_act(g, u)));
            av[q] = act * ik2x_h2f(sud[off + q]);
        }
        ik2x_had128(av, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) dst[off + q] = ik2x_f2h(av[q]);
    }
}

// ---------------------------------------------------------------------------
// Decode down output Hadamard -> fp32 Y [esel][M][H]:
//   y[slot][m] = H128(y_raw[slot][m]) * svh_d[le].
// grid (emax, M), block 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink2_exl3_had_svh_f32_dec(
        const __half* __restrict__ y_raw, const __half* __restrict__ svh_d,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        float* __restrict__ Y, int M, int H) {
    INK2_PDL_ENTRY();
    const int slot = blockIdx.x;
    if (slot >= *esel) return;
    const int m = blockIdx.y;
    const int le = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = H >> 7;
    const size_t row_off = ((size_t)slot * M + m) * H;
    const __half* yr = y_raw + row_off;
    const __half* svd = svh_d + (size_t)le * H;
    float* dst = Y + row_off;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = ik2x_h2f(yr[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) dst[off + q] = v[q] * ik2x_h2f(svd[off + q]);
    }
}

// ---------------------------------------------------------------------------
// Decode grouped EXL3 trellis GEMM (M <= 16):
//   Staged-A body when M*(K+8)*2 <= 96 KB (SM_121 dynamic smem opt-in: covers M <= 10 at K=4608,
//   all M <= 16 at K=2304; software-pipelined PIPE=4 ring loads + PF_D=8 L2 prefetch),
//   upgraded pipelined K-chunked body otherwise (bit-identical K-ascending fp32 MMA accumulation).
// grid (N / 128, emax), block 256 (8 warps x 16 cols = 128 cols per CTA).
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ bool ik2x_a1_fits(int M, int K) {
    return M >= 1 && M <= 16 && (K & 7) == 0 && (long long)M * (K + 8) * 2 <= 96 * 1024;
}

template <int BPB>
__device__ __forceinline__ void ik2x_gemm_body_small(
        const uint16_t* __restrict__ trellis, const __half* __restrict__ xh, __half* __restrict__ yraw,
        int M, int K, int N, int cta_tile) {
    extern __shared__ __half sm_raw[];
    constexpr int SA_STR = 136;
    constexpr int WW = BPB / 2;
    constexpr int KS = 8; // 8 K-blocks (128 cols) per shared-memory stage = 2 * PIPE
    constexpr int PIPE = 4;
    constexpr int PF_D = 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cta_n = cta_tile * 128;
    const int nb_col = cta_n / 16 + warp;
    const int KB = K >> 4, nb = N >> 4;
    int s_i0m[8], s_i1m[8], s_sf[8];
    ik2x_slot_windows<BPB>(lane, s_i0m, s_i1m, s_sf);
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.0f;
    const uint32_t* __restrict__ ring = (const uint32_t*)(trellis + (size_t)nb_col * BPB);
    const size_t ring_kstride = (size_t)nb * WW;
    const int gid = lane >> 2, tig = lane & 3;
    const bool pf_lane = lane * 32 < WW * 4;
    const size_t pf_step = ring_kstride * 4;
    if (pf_lane) {
        const char* p0 = (const char*)ring + lane * 32;
        #pragma unroll
        for (int d = 0; d < PF_D; ++d)
            if (d < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t)d * pf_step));
    }
    const char* pf_ptr = (const char*)(ring + (size_t)PF_D * ring_kstride) + lane * 32;
    for (int kb0 = 0; kb0 < KB; kb0 += KS) {
        constexpr int C8 = KS * 2; // 16 uint4s per row
        for (int i = tid; i < 16 * C8; i += blockDim.x) {
            const int row = i / C8, c8 = i - row * C8;
            const int col = kb0 * 16 + c8 * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < M && col < K) v = *(const uint4*)&xh[(size_t)row * K + col];
            *(uint4*)&sm_raw[row * SA_STR + c8 * 8] = v;
        }
        __syncthreads();
        for (int g = 0; g < KS; g += PIPE) {
            unsigned wc0[PIPE], wc1[PIPE];
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                const int kb = kb0 + g + i;
                const bool live = kb < KB;
                const uint32_t* rp = ring + (size_t)kb * ring_kstride;
                wc0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
                wc1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
            }
            if (pf_lane) {
                #pragma unroll
                for (int i = 0; i < PIPE; ++i) {
                    if (kb0 + g + i + PF_D < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr));
                    pf_ptr += pf_step;
                }
            }
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                const int kb = kb0 + g + i;
                if (kb >= KB) break;
                const unsigned w0 = wc0[i], w1 = wc1[i];
                uint32_t bfrag[2][2];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint16_t rv[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = h * 4 + q;
                        unsigned lo = __shfl_sync(0xFFFFFFFFu, w0, s_i1m[j] & 31);
                        unsigned hi = __shfl_sync(0xFFFFFFFFu, w0, s_i0m[j] & 31);
                        if (WW > 32) {
                            const unsigned lo2 = __shfl_sync(0xFFFFFFFFu, w1, s_i1m[j] & 31);
                            const unsigned hi2 = __shfl_sync(0xFFFFFFFFu, w1, s_i0m[j] & 31);
                            lo = s_i1m[j] >= 32 ? lo2 : lo;
                            hi = s_i0m[j] >= 32 ? hi2 : hi;
                        }
                        const unsigned idx = __funnelshift_r(lo, hi, (unsigned)s_sf[j]) & 0xFFFFu;
                        const unsigned sum = __dp4a(idx * IK2X_MUL1, 0x01010101u, 0x00006400u);
                        rv[q] = (uint16_t)__half_as_ushort(__hfma(__ushort_as_half((unsigned short)sum),
                                    __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
                    }
                    bfrag[h][0] = (uint32_t)rv[0] | ((uint32_t)rv[1] << 16);
                    bfrag[h][1] = (uint32_t)rv[2] | ((uint32_t)rv[3] << 16);
                }
                const int cs = (g + i) * 16;
                const uint32_t a0 = *(const uint32_t*)&sm_raw[gid * SA_STR + cs + 2 * tig];
                const uint32_t a1 = *(const uint32_t*)&sm_raw[(gid + 8) * SA_STR + cs + 2 * tig];
                const uint32_t a2 = *(const uint32_t*)&sm_raw[gid * SA_STR + cs + 2 * tig + 8];
                const uint32_t a3 = *(const uint32_t*)&sm_raw[(gid + 8) * SA_STR + cs + 2 * tig + 8];
                #pragma unroll
                for (int h = 0; h < 2; ++h) ik2m_mma(acc[h], a0, a1, a2, a3, bfrag[h][0], bfrag[h][1]);
            }
        }
        __syncthreads();
    }
    const int row0 = gid, row1 = gid + 8;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cta_n + 16 * warp + 8 * h + 2 * tig;
        if (row0 < M) *(__half2*)&yraw[(size_t)row0 * N + col] = __floats2half2_rn(acc[h][0], acc[h][1]);
        if (row1 < M) *(__half2*)&yraw[(size_t)row1 * N + col] = __floats2half2_rn(acc[h][2], acc[h][3]);
    }
}

template <int BPB>
__device__ __forceinline__ void ik2x_gemm_body_a1(
        const uint16_t* __restrict__ trellis, const __half* __restrict__ xh, __half* __restrict__ yraw,
        int M, int K, int N, int cta_tile) {
    extern __shared__ __half a1_sa[];
    constexpr int WW = BPB / 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cta_n = cta_tile * 128;
    const int nb_col = cta_n / 16 + warp;
    const int KB = K >> 4, nb = N >> 4;
    const int SK = K + 8;
    const int vn = K >> 3;
    for (int i = tid; i < M * vn; i += blockDim.x) {
        const int r = i / vn, c = i - r * vn;
        *(uint4*)&a1_sa[(size_t)r * SK + c * 8] = *(const uint4*)&xh[(size_t)r * K + c * 8];
    }
    __syncthreads();
    int s_i0m[8], s_i1m[8], s_sf[8];
    ik2x_slot_windows<BPB>(lane, s_i0m, s_i1m, s_sf);
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.0f;
    const uint32_t* __restrict__ ring = (const uint32_t*)(trellis + (size_t)nb_col * BPB);
    const size_t ring_kstride = (size_t)nb * WW;
    const int gid = lane >> 2, tig = lane & 3;
    const bool hi_rows = M > 8;
    const bool l0 = gid < M, l1 = (gid + 8) < M;
    const __half* ar0 = a1_sa + (size_t)gid * SK + 2 * tig;
    const __half* ar1 = a1_sa + (size_t)(gid + 8) * SK + 2 * tig;

    constexpr int PF_D = 8;
    const bool pf_lane = lane * 32 < WW * 4;
    const char* pf_ptr = (const char*)(ring + (size_t)PF_D * ring_kstride) + lane * 32;
    const size_t pf_step = ring_kstride * 4;
    if (pf_lane) {
        const char* p0 = (const char*)ring + lane * 32;
        #pragma unroll
        for (int d = 0; d < PF_D; ++d)
            if (d < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t)d * pf_step));
    }
    constexpr int PIPE = 4;
    unsigned wc0[PIPE], wc1[PIPE], wn0[PIPE], wn1[PIPE];
    #pragma unroll
    for (int i = 0; i < PIPE; ++i) {
        const bool live = i < KB;
        const uint32_t* rp = ring + (size_t)i * ring_kstride;
        wc0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
        wc1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
    }
    for (int kbg = 0; kbg < KB; kbg += PIPE) {
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) {
            const int kbn = kbg + PIPE + i;
            const bool live = kbn < KB;
            const uint32_t* rp = ring + (size_t)(PIPE + i) * ring_kstride;
            wn0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
            wn1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
        }
        if (pf_lane) {
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                if (kbg + i + PF_D < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr));
                pf_ptr += pf_step;
            }
        }
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) {
            const int kb = kbg + i;
            if (kb >= KB) break;
            const unsigned w0 = wc0[i], w1 = wc1[i];
            uint32_t bfrag[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint16_t rv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int j = h * 4 + q;
                    unsigned lo = __shfl_sync(0xFFFFFFFFu, w0, s_i1m[j] & 31);
                    unsigned hi = __shfl_sync(0xFFFFFFFFu, w0, s_i0m[j] & 31);
                    if (WW > 32) {
                        const unsigned lo2 = __shfl_sync(0xFFFFFFFFu, w1, s_i1m[j] & 31);
                        const unsigned hi2 = __shfl_sync(0xFFFFFFFFu, w1, s_i0m[j] & 31);
                        lo = s_i1m[j] >= 32 ? lo2 : lo;
                        hi = s_i0m[j] >= 32 ? hi2 : hi;
                    }
                    const unsigned idx = __funnelshift_r(lo, hi, (unsigned)s_sf[j]) & 0xFFFFu;
                    const unsigned sum = __dp4a(idx * IK2X_MUL1, 0x01010101u, 0x00006400u);
                    rv[q] = (uint16_t)__half_as_ushort(__hfma(__ushort_as_half((unsigned short)sum),
                                __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
                }
                bfrag[h][0] = (uint32_t)rv[0] | ((uint32_t)rv[1] << 16);
                bfrag[h][1] = (uint32_t)rv[2] | ((uint32_t)rv[3] << 16);
            }
            const int col = kb << 4;
            const uint32_t a0 = l0 ? *(const uint32_t*)(ar0 + col) : 0u;
            const uint32_t a2 = l0 ? *(const uint32_t*)(ar0 + col + 8) : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if (hi_rows) {
                a1 = l1 ? *(const uint32_t*)(ar1 + col) : 0u;
                a3 = l1 ? *(const uint32_t*)(ar1 + col + 8) : 0u;
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) ik2m_mma(acc[h], a0, a1, a2, a3, bfrag[h][0], bfrag[h][1]);
        }
        ring += (size_t)PIPE * ring_kstride;
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) { wc0[i] = wn0[i]; wc1[i] = wn1[i]; }
    }
    const int row0 = gid, row1 = gid + 8;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cta_n + 16 * warp + 8 * h + 2 * tig;
        if (row0 < M) *(__half2*)&yraw[(size_t)row0 * N + col] = __floats2half2_rn(acc[h][0], acc[h][1]);
        if (row1 < M) *(__half2*)&yraw[(size_t)row1 * N + col] = __floats2half2_rn(acc[h][2], acc[h][3]);
    }
}

// grid (N / 128, emax), block 256, dyn smem = M*(K+8)*2 if ik2x_a1_fits(M, K) else 16*136*2.
extern "C" __global__ __launch_bounds__(256) void ink2_exl3_gemm_dec(
        const uint16_t* __restrict__ tr_all, const __half* __restrict__ xh, __half* __restrict__ yraw,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, int bpb) {
    INK2_PDL_ENTRY();
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int le = idxmap[slot];
    const size_t tr_stride = (size_t)(K >> 4) * (N >> 4) * bpb;
    const uint16_t* tr = tr_all + (size_t)le * tr_stride;
    const __half* xs = xh + (size_t)slot * M * K;
    __half* ys = yraw + (size_t)slot * M * N;
    if (ik2x_a1_fits(M, K)) {
        IK2X_BPB_SWITCH((ik2x_gemm_body_a1<BPB>(tr, xs, ys, M, K, N, (int)blockIdx.x)));
    } else {
        IK2X_BPB_SWITCH((ik2x_gemm_body_small<BPB>(tr, xs, ys, M, K, N, (int)blockIdx.x)));
    }
}

// 4-warp (128 threads, N/64 CTAs) narrow-grid EXL3 decode for M <= 2 on TP6/TP8 (doubles CTAs/expert -> saturates 48 SMs).
template <int BPB>
__device__ __forceinline__ void ik2x_gemm_body_a1_w4(
        const uint16_t* __restrict__ trellis, const __half* __restrict__ xh, __half* __restrict__ yraw,
        int M, int K, int N, int cta_tile) {
    extern __shared__ __half a1_sa[];
    constexpr int WW = BPB / 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cta_n = cta_tile * 64;
    const int nb_col = cta_n / 16 + warp;
    const int KB = K >> 4, nb = N >> 4;
    const int SK = K + 8;
    const int vn = K >> 3;
    for (int i = tid; i < M * vn; i += blockDim.x) {
        const int r = i / vn, c = i - r * vn;
        *(uint4*)&a1_sa[(size_t)r * SK + c * 8] = *(const uint4*)&xh[(size_t)r * K + c * 8];
    }
    __syncthreads();
    int s_i0m[8], s_i1m[8], s_sf[8];
    ik2x_slot_windows<BPB>(lane, s_i0m, s_i1m, s_sf);
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.0f;
    const uint32_t* __restrict__ ring = (const uint32_t*)(trellis + (size_t)nb_col * BPB);
    const size_t ring_kstride = (size_t)nb * WW;
    const int gid = lane >> 2, tig = lane & 3;
    const bool l0 = gid < M;
    const __half* ar0 = a1_sa + (size_t)gid * SK + 2 * tig;

    constexpr int PF_D = 8;
    const bool pf_lane = lane * 32 < WW * 4;
    const char* pf_ptr = (const char*)(ring + (size_t)PF_D * ring_kstride) + lane * 32;
    const size_t pf_step = ring_kstride * 4;
    if (pf_lane) {
        const char* p0 = (const char*)ring + lane * 32;
        #pragma unroll
        for (int d = 0; d < PF_D; ++d)
            if (d < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t)d * pf_step));
    }
    constexpr int PIPE = 4;
    unsigned wc0[PIPE], wc1[PIPE], wn0[PIPE], wn1[PIPE];
    #pragma unroll
    for (int i = 0; i < PIPE; ++i) {
        const bool live = i < KB;
        const uint32_t* rp = ring + (size_t)i * ring_kstride;
        wc0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
        wc1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
    }
    for (int kbg = 0; kbg < KB; kbg += PIPE) {
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) {
            const int kbn = kbg + PIPE + i;
            const bool live = kbn < KB;
            const uint32_t* rp = ring + (size_t)(PIPE + i) * ring_kstride;
            wn0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
            wn1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
        }
        if (pf_lane) {
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                if (kbg + i + PF_D < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr));
                pf_ptr += pf_step;
            }
        }
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) {
            const int kb = kbg + i;
            if (kb >= KB) break;
            const unsigned w0 = wc0[i], w1 = wc1[i];
            uint32_t bfrag[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint16_t rv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int j = h * 4 + q;
                    unsigned lo = __shfl_sync(0xFFFFFFFFu, w0, s_i1m[j] & 31);
                    unsigned hi = __shfl_sync(0xFFFFFFFFu, w0, s_i0m[j] & 31);
                    if (WW > 32) {
                        const unsigned lo2 = __shfl_sync(0xFFFFFFFFu, w1, s_i1m[j] & 31);
                        const unsigned hi2 = __shfl_sync(0xFFFFFFFFu, w1, s_i0m[j] & 31);
                        lo = s_i1m[j] >= 32 ? lo2 : lo;
                        hi = s_i0m[j] >= 32 ? hi2 : hi;
                    }
                    const unsigned idx = __funnelshift_r(lo, hi, (unsigned)s_sf[j]) & 0xFFFFu;
                    const unsigned sum = __dp4a(idx * IK2X_MUL1, 0x01010101u, 0x00006400u);
                    rv[q] = (uint16_t)__half_as_ushort(__hfma(__ushort_as_half((unsigned short)sum),
                                __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
                }
                bfrag[h][0] = (uint32_t)rv[0] | ((uint32_t)rv[1] << 16);
                bfrag[h][1] = (uint32_t)rv[2] | ((uint32_t)rv[3] << 16);
            }
            const int col = kb << 4;
            const uint32_t a0 = l0 ? *(const uint32_t*)(ar0 + col) : 0u;
            const uint32_t a2 = l0 ? *(const uint32_t*)(ar0 + col + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) ik2m_mma(acc[h], a0, 0u, a2, 0u, bfrag[h][0], bfrag[h][1]);
        }
        ring += (size_t)PIPE * ring_kstride;
        #pragma unroll
        for (int i = 0; i < PIPE; ++i) { wc0[i] = wn0[i]; wc1[i] = wn1[i]; }
    }
    const int row0 = gid;
    if (row0 < M) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cta_n + 16 * warp + 8 * h + 2 * tig;
            *(__half2*)&yraw[(size_t)row0 * N + col] = __floats2half2_rn(acc[h][0], acc[h][1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ink2_exl3_gemm_dec_w4(
        const uint16_t* __restrict__ tr_all, const __half* __restrict__ xh, __half* __restrict__ yraw,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, int bpb) {
    INK2_PDL_ENTRY();
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int le = idxmap[slot];
    const size_t tr_stride = (size_t)(K >> 4) * (N >> 4) * bpb;
    const uint16_t* tr = tr_all + (size_t)le * tr_stride;
    const __half* xs = xh + (size_t)slot * M * K;
    __half* ys = yraw + (size_t)slot * M * N;
    IK2X_BPB_SWITCH((ik2x_gemm_body_a1_w4<BPB>(tr, xs, ys, M, K, N, (int)blockIdx.x)));
}

// ---------------------------------------------------------------------------
// Prefill & Verify compact-row kernels (compact rows 0..*rtot from ink2_moe_pf_route_ep).
// ---------------------------------------------------------------------------
// grid (R_cap), block 256 (8 warps sweep K/128 blocks). Exits if r >= *rtot.
extern "C" __global__ __launch_bounds__(256) void ink2_exl3_had_suh_pf(
        const __half* __restrict__ x, const __half* __restrict__ suh_g, const __half* __restrict__ suh_u,
        const int* __restrict__ rowtok, const int* __restrict__ row_e, const int* __restrict__ rtot,
        __half* __restrict__ xh_g, __half* __restrict__ xh_u, int K) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= *rtot) return;
    const int tok = rowtok[r], le = row_e[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const __half* xr = x + (size_t)tok * K;
    const __half* sg = suh_g + (size_t)le * K;
    const __half* su = suh_u + (size_t)le * K;
    __half* og = xh_g + (size_t)r * K;
    __half* ou = xh_u + (size_t)r * K;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float xv[4], v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = ik2x_h2f(xr[off + q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = xv[q] * ik2x_h2f(sg[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) og[off + q] = ik2x_f2h(v[q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = xv[q] * ik2x_h2f(su[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) ou[off + q] = ik2x_f2h(v[q]);
    }
}

extern "C" __global__ __launch_bounds__(256) void ink2_exl3_swiglu_had_pf(
        const __half* __restrict__ g_raw, const __half* __restrict__ u_raw,
        const __half* __restrict__ svh_g, const __half* __restrict__ svh_u, const __half* __restrict__ suh_d,
        const int* __restrict__ row_e, const int* __restrict__ rtot,
        __half* __restrict__ din, int INTER) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= *rtot) return;
    const int le = row_e[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = INTER >> 7;
    const size_t row_off = (size_t)r * INTER;
    const __half* gr = g_raw + row_off;
    const __half* ur = u_raw + row_off;
    const __half* svg = svh_g + (size_t)le * INTER;
    const __half* svu = svh_u + (size_t)le * INTER;
    const __half* sud = suh_d + (size_t)le * INTER;
    __half* dst = din + row_off;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float gv[4], uv[4], av[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) gv[q] = ik2x_h2f(gr[off + q]);
        ik2x_had128(gv, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) uv[q] = ik2x_h2f(ur[off + q]);
        ik2x_had128(uv, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float g = gv[q] * ik2x_h2f(svg[off + q]);
            const float u = uv[q] * ik2x_h2f(svu[off + q]);
            const float act = ik2x_h2f(ik2x_f2h(ik2m_act(g, u)));
            av[q] = act * ik2x_h2f(sud[off + q]);
        }
        ik2x_had128(av, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) dst[off + q] = ik2x_f2h(av[q]);
    }
}

extern "C" __global__ __launch_bounds__(256) void ink2_exl3_had_svh_f32_pf(
        const __half* __restrict__ y_raw, const __half* __restrict__ svh_d,
        const int* __restrict__ row_e, const int* __restrict__ rtot,
        float* __restrict__ Y, int H) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= *rtot) return;
    const int le = row_e[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = H >> 7;
    const size_t row_off = (size_t)r * H;
    const __half* yr = y_raw + row_off;
    const __half* svd = svh_d + (size_t)le * H;
    float* dst = Y + row_off;
    for (int blk = warp; blk < nblk; blk += 8) {
        const size_t off = (size_t)blk * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = ik2x_h2f(yr[off + q]);
        ik2x_had128(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) dst[off + q] = v[q] * ik2x_h2f(svd[off + q]);
    }
}

template <int BPB, int MT>
__device__ __forceinline__ void ik2x_gemm_body_wide(
        const uint16_t* __restrict__ trellis, const __half* __restrict__ xh, __half* __restrict__ yraw,
        int rows, int K, int N, int cta_tile) {
    extern __shared__ __half ik2x_wide_sa[];
    constexpr int SA_STRIDE = IK2X_WIDE_KS * 16 + 8;
    constexpr int WW = BPB / 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cta_n = cta_tile * 128;
    const int nb_col = cta_n / 16 + warp;
    const int KB = K >> 4, nb = N >> 4;
    int s_i0m[8], s_i1m[8], s_sf[8];
    ik2x_slot_windows<BPB>(lane, s_i0m, s_i1m, s_sf);
    float acc[MT][2][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mt][h][r] = 0.0f;
    const uint32_t* __restrict__ ring = (const uint32_t*)(trellis + (size_t)nb_col * BPB);
    const size_t ring_kstride = (size_t)nb * WW;
    const int gid = lane >> 2, tig = lane & 3;
    constexpr int PIPE = 4;
    constexpr int PF_D = 8;
    const bool pf_lane = lane * 32 < WW * 4;
    const size_t pf_step = ring_kstride * 4;
    if (pf_lane) {
        const char* p0 = (const char*)ring + lane * 32;
        #pragma unroll
        for (int d = 0; d < PF_D; ++d)
            if (d < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t)d * pf_step));
    }
    const char* pf_ptr = (const char*)(ring + (size_t)PF_D * ring_kstride) + lane * 32;
    for (int kb0 = 0; kb0 < KB; kb0 += IK2X_WIDE_KS) {
        {
            constexpr int C8 = IK2X_WIDE_KS * 2;
            const int active_rows = min(rows, MT * 16);
            for (int i = tid; i < active_rows * C8; i += blockDim.x) {
                const int row = i / C8, c8 = i - row * C8;
                const int col = kb0 * 16 + c8 * 8;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (col < K) v = *(const uint4*)&xh[(size_t)row * K + col];
                *(uint4*)&ik2x_wide_sa[row * SA_STRIDE + c8 * 8] = v;
            }
            for (int i = tid + active_rows * C8; i < MT * 16 * C8; i += blockDim.x) {
                const int row = i / C8, c8 = i - row * C8;
                *(uint4*)&ik2x_wide_sa[row * SA_STRIDE + c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        for (int s0 = 0; s0 < IK2X_WIDE_KS; s0 += PIPE) {
            unsigned wc0[PIPE], wc1[PIPE];
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                const int kb = kb0 + s0 + i;
                const bool live = kb < KB;
                const uint32_t* rp = ring + (size_t)kb * ring_kstride;
                wc0[i] = (live && lane < WW) ? __ldg(rp + lane) : 0u;
                wc1[i] = (live && WW > 32 && lane + 32 < WW) ? __ldg(rp + lane + 32) : 0u;
            }
            if (pf_lane) {
                #pragma unroll
                for (int i = 0; i < PIPE; ++i) {
                    if (kb0 + s0 + i + PF_D < KB) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr));
                    pf_ptr += pf_step;
                }
            }
            #pragma unroll
            for (int i = 0; i < PIPE; ++i) {
                const int kb = kb0 + s0 + i;
                if (kb >= KB) break;
                const unsigned w0 = wc0[i], w1 = wc1[i];
                uint32_t bfrag[2][2];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint16_t rv[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = h * 4 + q;
                        unsigned lo = __shfl_sync(0xFFFFFFFFu, w0, s_i1m[j] & 31);
                        unsigned hi = __shfl_sync(0xFFFFFFFFu, w0, s_i0m[j] & 31);
                        if (WW > 32) {
                            const unsigned lo2 = __shfl_sync(0xFFFFFFFFu, w1, s_i1m[j] & 31);
                            const unsigned hi2 = __shfl_sync(0xFFFFFFFFu, w1, s_i0m[j] & 31);
                            lo = s_i1m[j] >= 32 ? lo2 : lo;
                            hi = s_i0m[j] >= 32 ? hi2 : hi;
                        }
                        const unsigned idx = __funnelshift_r(lo, hi, (unsigned)s_sf[j]) & 0xFFFFu;
                        const unsigned sum = __dp4a(idx * IK2X_MUL1, 0x01010101u, 0x00006400u);
                        rv[q] = (uint16_t)__half_as_ushort(__hfma(__ushort_as_half((unsigned short)sum),
                                    __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
                    }
                    bfrag[h][0] = (uint32_t)rv[0] | ((uint32_t)rv[1] << 16);
                    bfrag[h][1] = (uint32_t)rv[2] | ((uint32_t)rv[3] << 16);
                }
                const int cs = (s0 + i) * 16;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r0 = mt * 16 + gid;
                    const uint32_t a0 = *(const uint32_t*)&ik2x_wide_sa[r0 * SA_STRIDE + cs + 2 * tig];
                    const uint32_t a1 = *(const uint32_t*)&ik2x_wide_sa[(r0 + 8) * SA_STRIDE + cs + 2 * tig];
                    const uint32_t a2 = *(const uint32_t*)&ik2x_wide_sa[r0 * SA_STRIDE + cs + 2 * tig + 8];
                    const uint32_t a3 = *(const uint32_t*)&ik2x_wide_sa[(r0 + 8) * SA_STRIDE + cs + 2 * tig + 8];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) ik2m_mma(acc[mt][h], a0, a1, a2, a3, bfrag[h][0], bfrag[h][1]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int row0 = mt * 16 + gid, row1 = row0 + 8;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cta_n + 16 * warp + 8 * h + 2 * tig;
            if (row0 < rows) *(__half2*)&yraw[(size_t)row0 * N + col] = __floats2half2_rn(acc[mt][h][0], acc[mt][h][1]);
            if (row1 < rows) *(__half2*)&yraw[(size_t)row1 * N + col] = __floats2half2_rn(acc[mt][h][2], acc[mt][h][3]);
        }
    }
}

// Prefill tile GEMM (64 compact rows/tile, MT = 4). grid (N / 128, max_tiles), block 256, dyn smem = 64*136*2 = 17408 B.
extern "C" __global__ __launch_bounds__(256, 1) void ink2_exl3_gemm_pf(
        const uint16_t* __restrict__ tr_all, const __half* __restrict__ xh, __half* __restrict__ yraw,
        const int* __restrict__ tiles, const int* __restrict__ ntiles, const int* __restrict__ offs,
        const int* __restrict__ cnt, int K, int N, int bpb) {
    INK2_PDL_ENTRY();
    const int tile = blockIdx.y;
    if (tile >= *ntiles) return;
    const int le = tiles[2 * tile], r0 = tiles[2 * tile + 1];
    const int rows = min(64, cnt[le] - r0);
    const int base = offs[le] + r0;
    const size_t tr_stride = (size_t)(K >> 4) * (N >> 4) * bpb;
    const uint16_t* tr = tr_all + (size_t)le * tr_stride;
    IK2X_BPB_SWITCH((ik2x_gemm_body_wide<BPB, 4>(tr, xh + (size_t)base * K, yraw + (size_t)base * N, rows, K, N, (int)blockIdx.x)));
}

// Verify tile GEMM (16 compact rows/tile, MT = 1). grid (N / 128, max_tiles_vt), block 256, dyn smem = 16*136*2 = 4352 B.
extern "C" __global__ __launch_bounds__(256, 1) void ink2_exl3_gemm_vt(
        const uint16_t* __restrict__ tr_all, const __half* __restrict__ xh, __half* __restrict__ yraw,
        const int* __restrict__ tiles, const int* __restrict__ ntiles, const int* __restrict__ offs,
        const int* __restrict__ cnt, int K, int N, int bpb) {
    INK2_PDL_ENTRY();
    const int tile = blockIdx.y;
    if (tile >= *ntiles) return;
    const int le = tiles[2 * tile], r0 = tiles[2 * tile + 1];
    const int rows = min(16, cnt[le] - r0);
    const int base = offs[le] + r0;
    const size_t tr_stride = (size_t)(K >> 4) * (N >> 4) * bpb;
    const uint16_t* tr = tr_all + (size_t)le * tr_stride;
    IK2X_BPB_SWITCH((ik2x_gemm_body_wide<BPB, 1>(tr, xh + (size_t)base * K, yraw + (size_t)base * N, rows, K, N, (int)blockIdx.x)));
}
