// gpu_inkling2/c2_actq_decode.cuh — leg Q1: native block-scaled expert GEMMs at decode / verify widths (M <= 16),
// the K2 union-of-experts schedule (62): every active slot streams its expert's weights once for all M tokens.
// Weights = MMA A (one 16-row tile per warp: w13 rows 0-7 gate / 8-15 up of 8 channels), tokens = MMA B (n8 tiles:
// tokens 0-7, 8-15). C: c0 (row g, tok 2t), c1 (row g, tok 2t+1), c2 (row g+8, tok 2t), c3 (row g+8, tok 2t+1).
// The tensor core accumulates across k (as the reference's CUTLASS / CuTe grouped GEMMs do); epilogues = c1's
// ink2q_gu_* / ink2q_dn_* (the reference's bf16 roundings and NVFP4 outer scales).
//
// GS [E][4] = {w13 amax, w13 denominator, w2 amax, w2 denominator} (NVFP4; MXFP8 ignores it).
// GU: Xc/Xs/Xa = the quantised token rows [M] -> Act [slot][M][N/2] bf16 (rows not routed to the slot: gamma 0).
// DN: Xc/Xs/Xa = the quantised Act rows [slot][M] -> Y [slot][M][N] fp32 (final bf16-valued rows; combined with
//     weight 1 by ink2_moe_combine: the routing weight is already inside Act).
// grid (N/64, emax), block 128 (4 warps x one 16-row tile).

template <bool GU>
__device__ __forceinline__ void ink2q_nv4_dec_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    constexpr int U = 8;
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    const int NS = K >> 6;
    const uint8_t* wt = W + (size_t)e * N * (K >> 1) + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * N * (K >> 4) + (size_t)tile * NS * 64 + (g + 8 * (t & 1)) * 4;
    const int xr0 = GU ? 0 : slot * M;
    const int tk0 = min(g, M - 1), tk1 = min(8 + g, M - 1);
    const uint8_t* xc0 = Xc + (size_t)(xr0 + tk0) * (K >> 1) + 4 * t;
    const uint8_t* xc1 = Xc + (size_t)(xr0 + tk1) * (K >> 1) + 4 * t;
    const uint8_t* xs0 = Xs + (size_t)(xr0 + tk0) * (K >> 4);
    const uint8_t* xs1 = Xs + (size_t)(xr0 + tk1) * (K >> 4);
    const bool two = M > 8;
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
    for (int s0 = 0; s0 < NS; s0 += U) {
        uint4 w[U];
        uint32_t sa[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s0 + u < NS) {
                w[u] = ink2q_ldw4(wt + (size_t)(s0 + u) * 512);
                sa[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(s0 + u) * 64));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u;
            if (s < NS) {
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s + 16));
                const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(xs0 + 4 * s));
                ink2q_mma_nv4(acc[0], w[u].x, w[u].y, w[u].z, w[u].w, b0, b1, sa[u], sb);
                if (two) {
                    const uint32_t c0 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s));
                    const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s + 16));
                    const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(xs1 + 4 * s));
                    ink2q_mma_nv4(acc[1], w[u].x, w[u].y, w[u].z, w[u].w, c0, c1, sa[u], sc);
                }
            }
        }
    }
    const float wam = GS[4 * e + (GU ? 0 : 2)], wden = GS[4 * e + (GU ? 1 : 3)];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int n = 8 * j + 2 * t + q;
            if (n >= M) continue;
            const int row = slot * M + n;
            if constexpr (GU) {
                const int NI = N >> 1, ch = 8 * tile + g;
                const float sc = ink2q_row_scale(Xa[n], wam, wden);
                Act[(size_t)row * NI + ch] = __float2bfloat16_rn(ink2q_gu_nv(acc[j][q], acc[j][2 + q], sc, gam[row], gcap, ucap));
            } else {
                const float rs = ink2q_row_scale(Xa[row], wam, wden);
                Y[(size_t)row * N + 16 * tile + g] = ink2q_dn_nv(acc[j][q], rs);
                Y[(size_t)row * N + 16 * tile + 8 + g] = ink2q_dn_nv(acc[j][2 + q], rs);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_gu_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_dec_body<true>(W, S, GS, Xc, Xs, Xa, gam, Act, nullptr, idxmap, esel, M, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_dn_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_dec_body<false>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, Y, idxmap, esel, M, K, N, 0.f, 0.f);
}

// 2-warp (N/32 CTAs, 64 threads) narrow-inner NVFP4 native decode for TP2/3/4/6/8 SM saturation.
template <bool GU>
__device__ __forceinline__ void ink2q_nv4_dec_body_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    constexpr int U = 8;
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * 2 + warp;
    const int NS = K >> 6;
    const uint8_t* wt = W + (size_t)e * N * (K >> 1) + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * N * (K >> 4) + (size_t)tile * NS * 64 + (g + 8 * (t & 1)) * 4;
    const int xr0 = GU ? 0 : slot * M;
    const int tk0 = min(g, M - 1), tk1 = min(8 + g, M - 1);
    const uint8_t* xc0 = Xc + (size_t)(xr0 + tk0) * (K >> 1) + 4 * t;
    const uint8_t* xc1 = Xc + (size_t)(xr0 + tk1) * (K >> 1) + 4 * t;
    const uint8_t* xs0 = Xs + (size_t)(xr0 + tk0) * (K >> 4);
    const uint8_t* xs1 = Xs + (size_t)(xr0 + tk1) * (K >> 4);
    const bool two = M > 8;
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
    for (int s0 = 0; s0 < NS; s0 += U) {
        uint4 w[U];
        uint32_t sa[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s0 + u < NS) {
                w[u] = ink2q_ldw4(wt + (size_t)(s0 + u) * 512);
                sa[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(s0 + u) * 64));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u;
            if (s < NS) {
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s + 16));
                const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(xs0 + 4 * s));
                ink2q_mma_nv4(acc[0], w[u].x, w[u].y, w[u].z, w[u].w, b0, b1, sa[u], sb);
                if (two) {
                    const uint32_t c0 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s));
                    const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s + 16));
                    const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(xs1 + 4 * s));
                    ink2q_mma_nv4(acc[1], w[u].x, w[u].y, w[u].z, w[u].w, c0, c1, sa[u], sc);
                }
            }
        }
    }
    const float wam = GS[4 * e + (GU ? 0 : 2)], wden = GS[4 * e + (GU ? 1 : 3)];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int n = 8 * j + 2 * t + q;
            if (n >= M) continue;
            const int row = slot * M + n;
            if constexpr (GU) {
                const int NI = N >> 1, ch = 8 * tile + g;
                const float sc = ink2q_row_scale(Xa[n], wam, wden);
                Act[(size_t)row * NI + ch] = __float2bfloat16_rn(ink2q_gu_nv(acc[j][q], acc[j][2 + q], sc, gam[row], gcap, ucap));
            } else {
                const float rs = ink2q_row_scale(Xa[row], wam, wden);
                Y[(size_t)row * N + 16 * tile + g] = ink2q_dn_nv(acc[j][q], rs);
                Y[(size_t)row * N + 16 * tile + 8 + g] = ink2q_dn_nv(acc[j][2 + q], rs);
            }
        }
    }
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_gu_dec_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_dec_body_w2<true>(W, S, GS, Xc, Xs, Xa, gam, Act, nullptr, idxmap, esel, M, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_dn_dec_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_dec_body_w2<false>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, Y, idxmap, esel, M, K, N, 0.f, 0.f);
}

// ---- MXFP8: 32-k MMA steps, scales one byte per (row, step), 4 steps per u32 (byte = step % 4) ----
// Safe for all K % 64 == 0 (when K % 128 == 64, row stride K/32 is 2-byte aligned, not 4-byte aligned).
__device__ __forceinline__ uint32_t ink2q_ld_mx8_sb(const uint8_t* p, int q, int ns) {
    const uint32_t lo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 4 * q));
    if (4 * q + 4 <= ns) {
        const uint32_t hi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 4 * q + 2));
        return lo | (hi << 16);
    }
    return lo;
}
template <bool GU, int WPB>
__device__ __forceinline__ void ink2q_mx8_dec_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * WPB + warp;
    const int NS = K >> 5, NQ = (NS + 3) >> 2;
    const uint8_t* wt = W + (size_t)e * N * K + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * (N >> 4) * NQ * 64 + (size_t)tile * NQ * 64 + (g + 8 * (t & 1)) * 4;
    const int xr0 = GU ? 0 : slot * M;
    const int tk0 = min(g, M - 1), tk1 = min(8 + g, M - 1);
    const uint8_t* xc0 = Xc + (size_t)(xr0 + tk0) * K + 4 * t;
    const uint8_t* xc1 = Xc + (size_t)(xr0 + tk1) * K + 4 * t;
    const uint8_t* xs0 = Xs + (size_t)(xr0 + tk0) * (K >> 5);
    const uint8_t* xs1 = Xs + (size_t)(xr0 + tk1) * (K >> 5);
    const bool two = M > 8;
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
    for (int q = 0; q < NQ; ++q) {
        uint4 w[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (4 * q + u < NS) w[u] = ink2q_ldw4(wt + (size_t)(4 * q + u) * 512);
        }
        const uint32_t sa = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)q * 64));
        const uint32_t sb0 = ink2q_ld_mx8_sb(xs0, q, NS);
        const uint32_t sb1 = two ? ink2q_ld_mx8_sb(xs1, q, NS) : 0u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s = 4 * q + u;
            if (s >= NS) break;
            const uint4 a = w[u];
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc0 + 32 * s + 16));
            ink2q_mma_mx8_v(u, acc[0], a.x, a.y, a.z, a.w, b0, b1, sa, sb0);
            if (two) {
                const uint32_t c0 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s));
                const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(xc1 + 32 * s + 16));
                ink2q_mma_mx8_v(u, acc[1], a.x, a.y, a.z, a.w, c0, c1, sa, sb1);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int n = 8 * j + 2 * t + q;
            if (n >= M) continue;
            const int row = slot * M + n;
            if constexpr (GU) {
                const int NI = N >> 1, ch = 8 * tile + g;
                Act[(size_t)row * NI + ch] = __float2bfloat16_rn(ink2q_gu_mx(acc[j][q], acc[j][2 + q], gam[row], gcap, ucap));
            } else {
                Y[(size_t)row * N + 16 * tile + g] = ink2q_dn_mx(acc[j][q]);
                Y[(size_t)row * N + 16 * tile + 8 + g] = ink2q_dn_mx(acc[j][2 + q]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_gu_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_dec_body<true, 4>(W, S, Xc, Xs, gam, Act, nullptr, idxmap, esel, M, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_dn_dec(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_dec_body<false, 4>(W, S, Xc, Xs, nullptr, nullptr, Y, idxmap, esel, M, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_gu_dec_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_dec_body<true, 2>(W, S, Xc, Xs, gam, Act, nullptr, idxmap, esel, M, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_dn_dec_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ idxmap, const int* __restrict__ esel, int M, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_dec_body<false, 2>(W, S, Xc, Xs, nullptr, nullptr, Y, idxmap, esel, M, K, N, 0.f, 0.f);
}

// ============================================================================================================
// Compact-row native block-scaled verify / multi-lane decode kernels (M = 4..=48, routed by ink2_moe_pf_route_ep).
// Each CTA handles one expert `e = blockIdx.y` (empty experts exit immediately) and processes ONLY its `cnt[e]`
// routed rows in 8-row n8 MMA groups (chunks of up to 32 rows per weight pass -> 1 MMA/step when cnt[e] <= 8,
// 0 bytes smem, 100% bit-identical to ink2q_*_dec). Eliminates 7x-14x wasted act/quant/Y HBM traffic at M=8..48!
// ============================================================================================================
template <bool GU, int WPB>
__device__ __forceinline__ void ink2q_nv4_vt_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    constexpr int U = 4;
    const int slot = blockIdx.y;
    if (idxmap != nullptr && slot >= *esel) return;
    const int e = (idxmap != nullptr) ? idxmap[slot] : slot;
    const int c = cnt[e];
    if (c == 0) return;
    const int base = offs[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * WPB + warp;
    const int NS = K >> 6;
    const int k2 = K >> 1, k16 = K >> 4;
    const uint8_t* wt = W + (size_t)e * N * k2 + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * N * k16 + (size_t)tile * NS * 64 + (g + 8 * (t & 1)) * 4;
    const float wam = GS[4 * e + (GU ? 0 : 2)], wden = GS[4 * e + (GU ? 1 : 3)];
    for (int r0 = 0; r0 < c; r0 += 32) {
        const int cc = min(32, c - r0);
        const int ng = (cc + 7) >> 3;
        const uint8_t* xc_p[4];
        const uint8_t* xs_p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lr = min(8 * j + g, cc - 1);
            const int rr = base + r0 + lr;
            const int src = GU ? rowtok[rr] : rr;
            xc_p[j] = Xc + (size_t)src * k2 + 4 * t;
            xs_p[j] = Xs + (size_t)src * k16;
        }
        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
        for (int s0 = 0; s0 < NS; s0 += U) {
            uint4 w[U];
            uint32_t sa[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (s0 + u < NS) {
                    w[u] = ink2q_ldw4(wt + (size_t)(s0 + u) * 512);
                    sa[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(s0 + u) * 64));
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int s = s0 + u;
                if (s < NS) {
                    const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[0] + 32 * s));
                    const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[0] + 32 * s + 16));
                    const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(xs_p[0] + 4 * s));
                    ink2q_mma_nv4(acc[0], w[u].x, w[u].y, w[u].z, w[u].w, b0, b1, sa[u], sb);
                    if (ng > 1) {
#pragma unroll
                        for (int j = 1; j < 4; ++j) {
                            if (j < ng) {
                                const uint32_t c0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[j] + 32 * s));
                                const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[j] + 32 * s + 16));
                                const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(xs_p[j] + 4 * s));
                                ink2q_mma_nv4(acc[j], w[u].x, w[u].y, w[u].z, w[u].w, c0, c1, sa[u], sc);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= ng) break;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int lr = 8 * j + 2 * t + q;
                if (lr >= cc) continue;
                const int R = base + r0 + lr;
                if constexpr (GU) {
                    const int NI = N >> 1, ch = 8 * tile + g;
                    const float sc = ink2q_row_scale(Xa[rowtok[R]], wam, wden);
                    Act[(size_t)R * NI + ch] = __float2bfloat16_rn(ink2q_gu_nv(acc[j][q], acc[j][2 + q], sc, gam[R], gcap, ucap));
                } else {
                    const float rs = ink2q_row_scale(Xa[R], wam, wden);
                    Y[(size_t)R * N + 16 * tile + g] = ink2q_dn_nv(acc[j][q], rs);
                    Y[(size_t)R * N + 16 * tile + 8 + g] = ink2q_dn_nv(acc[j][2 + q], rs);
                }
            }
        }
    }
}

template <bool GU, int WPB>
__device__ __forceinline__ void ink2q_mx8_vt_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    const int slot = blockIdx.y;
    if (idxmap != nullptr && slot >= *esel) return;
    const int e = (idxmap != nullptr) ? idxmap[slot] : slot;
    const int c = cnt[e];
    if (c == 0) return;
    const int base = offs[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * WPB + warp;
    const int NS = K >> 5, NQ = (NS + 3) >> 2;
    const int k32 = K >> 5;
    const uint8_t* wt = W + (size_t)e * N * K + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * (N >> 4) * NQ * 64 + (size_t)tile * NQ * 64 + (g + 8 * (t & 1)) * 4;
    for (int r0 = 0; r0 < c; r0 += 32) {
        const int cc = min(32, c - r0);
        const int ng = (cc + 7) >> 3;
        const uint8_t* xc_p[4];
        const uint8_t* xs_p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lr = min(8 * j + g, cc - 1);
            const int rr = base + r0 + lr;
            const int src = GU ? rowtok[rr] : rr;
            xc_p[j] = Xc + (size_t)src * K + 4 * t;
            xs_p[j] = Xs + (size_t)src * k32;
        }
        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
        for (int q = 0; q < NQ; ++q) {
            uint4 w[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (4 * q + u < NS) w[u] = ink2q_ldw4(wt + (size_t)(4 * q + u) * 512);
            }
            const uint32_t sa = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)q * 64));
            uint32_t sb[4];
            sb[0] = ink2q_ld_mx8_sb(xs_p[0], q, NS);
            if (ng > 1) {
#pragma unroll
                for (int j = 1; j < 4; ++j) sb[j] = (j < ng) ? ink2q_ld_mx8_sb(xs_p[j], q, NS) : 0u;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int s = 4 * q + u;
                if (s >= NS) break;
                const uint4 a = w[u];
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[0] + 32 * s));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[0] + 32 * s + 16));
                ink2q_mma_mx8_v(u, acc[0], a.x, a.y, a.z, a.w, b0, b1, sa, sb[0]);
                if (ng > 1) {
#pragma unroll
                    for (int j = 1; j < 4; ++j) {
                        if (j < ng) {
                            const uint32_t c0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[j] + 32 * s));
                            const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p[j] + 32 * s + 16));
                            ink2q_mma_mx8_v(u, acc[j], a.x, a.y, a.z, a.w, c0, c1, sa, sb[j]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= ng) break;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int lr = 8 * j + 2 * t + q;
                if (lr >= cc) continue;
                const int R = base + r0 + lr;
                if constexpr (GU) {
                    const int NI = N >> 1, ch = 8 * tile + g;
                    Act[(size_t)R * NI + ch] = __float2bfloat16_rn(ink2q_gu_mx(acc[j][q], acc[j][2 + q], gam[R], gcap, ucap));
                } else {
                    Y[(size_t)R * N + 16 * tile + g] = ink2q_dn_mx(acc[j][q]);
                    Y[(size_t)R * N + 16 * tile + 8 + g] = ink2q_dn_mx(acc[j][2 + q]);
                }
            }
        }
    }
}

// Wave 4B: Lean c <= 8 (m <= 8, c1 verify) compact-row NVFP4/MXFP8 kernels:
// single acc[4] (4 regs vs 16), single xc/xs ptr (4 regs vs 16), U=8 deep LPDDR5x weight prefetch,
// zero r0 outer loop and zero ng>1 branch -> closes 209 -> ~238 GB/s gap across 40 NVFP4 layers (0-ULP bit-exact!).
template <bool GU, int WPB>
__device__ __forceinline__ void ink2q_nv4_vt8_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    constexpr int U = 8;
    const int slot = blockIdx.y;
    if (idxmap != nullptr && slot >= *esel) return;
    const int e = (idxmap != nullptr) ? idxmap[slot] : slot;
    const int c = cnt[e];
    if (c == 0) return;
    const int base = offs[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * WPB + warp;
    const int NS = K >> 6;
    const int k2 = K >> 1, k16 = K >> 4;
    const uint8_t* wt = W + (size_t)e * N * k2 + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * N * k16 + (size_t)tile * NS * 64 + (g + 8 * (t & 1)) * 4;
    const int lr = min(g, c - 1);
    const int rr = base + lr;
    const int src = GU ? rowtok[rr] : rr;
    const uint8_t* xc_p = Xc + (size_t)src * k2 + 4 * t;
    const uint8_t* xs_p = Xs + (size_t)src * k16;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s0 = 0; s0 < NS; s0 += U) {
        uint4 w[U];
        uint32_t sa[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s0 + u < NS) {
                w[u] = ink2q_ldw4(wt + (size_t)(s0 + u) * 512);
                sa[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(s0 + u) * 64));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u;
            if (s < NS) {
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p + 32 * s));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p + 32 * s + 16));
                const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(xs_p + 4 * s));
                ink2q_mma_nv4(acc, w[u].x, w[u].y, w[u].z, w[u].w, b0, b1, sa[u], sb);
            }
        }
    }
    const float wam = GS[4 * e + (GU ? 0 : 2)], wden = GS[4 * e + (GU ? 1 : 3)];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r_loc = 2 * t + q;
        if (r_loc >= c) continue;
        const int R = base + r_loc;
        if constexpr (GU) {
            const int NI = N >> 1, ch = 8 * tile + g;
            const float sc = ink2q_row_scale(Xa[rowtok[R]], wam, wden);
            Act[(size_t)R * NI + ch] = __float2bfloat16_rn(ink2q_gu_nv(acc[q], acc[2 + q], sc, gam[R], gcap, ucap));
        } else {
            const float rs = ink2q_row_scale(Xa[R], wam, wden);
            Y[(size_t)R * N + 16 * tile + g] = ink2q_dn_nv(acc[q], rs);
            Y[(size_t)R * N + 16 * tile + 8 + g] = ink2q_dn_nv(acc[2 + q], rs);
        }
    }
}

template <bool GU, int WPB>
__device__ __forceinline__ void ink2q_mx8_vt8_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act, float* __restrict__ Y,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    const int slot = blockIdx.y;
    if (idxmap != nullptr && slot >= *esel) return;
    const int e = (idxmap != nullptr) ? idxmap[slot] : slot;
    const int c = cnt[e];
    if (c == 0) return;
    const int base = offs[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * WPB + warp;
    const int NS = K >> 5, NQ = (NS + 3) >> 2;
    const int k32 = K >> 5;
    const uint8_t* wt = W + (size_t)e * N * K + (size_t)tile * NS * 512 + lane * 16;
    const uint8_t* st = S + (size_t)e * (N >> 4) * NQ * 64 + (size_t)tile * NQ * 64 + (g + 8 * (t & 1)) * 4;
    const int lr = min(g, c - 1);
    const int rr = base + lr;
    const int src = GU ? rowtok[rr] : rr;
    const uint8_t* xc_p = Xc + (size_t)src * K + 4 * t;
    const uint8_t* xs_p = Xs + (size_t)src * k32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < NQ; ++q) {
        uint4 w[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (4 * q + u < NS) w[u] = ink2q_ldw4(wt + (size_t)(4 * q + u) * 512);
        }
        const uint32_t sa = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)q * 64));
        const uint32_t sb = ink2q_ld_mx8_sb(xs_p, q, NS);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s = 4 * q + u;
            if (s >= NS) break;
            const uint4 a = w[u];
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xc_p + 32 * s));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xc_p + 32 * s + 16));
            ink2q_mma_mx8_v(u, acc, a.x, a.y, a.z, a.w, b0, b1, sa, sb);
        }
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r_loc = 2 * t + q;
        if (r_loc >= c) continue;
        const int R = base + r_loc;
        if constexpr (GU) {
            const int NI = N >> 1, ch = 8 * tile + g;
            Act[(size_t)R * NI + ch] = __float2bfloat16_rn(ink2q_gu_mx(acc[q], acc[2 + q], gam[R], gcap, ucap));
        } else {
            Y[(size_t)R * N + 16 * tile + g] = ink2q_dn_mx(acc[q]);
            Y[(size_t)R * N + 16 * tile + 8 + g] = ink2q_dn_mx(acc[2 + q]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_gu_vt8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt8_body<true, 4>(W, S, GS, Xc, Xs, Xa, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_dn_vt8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt8_body<false, 4>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_gu_vt8_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt8_body<true, 2>(W, S, GS, Xc, Xs, Xa, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_dn_vt8_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt8_body<false, 2>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_gu_vt8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt8_body<true, 4>(W, S, Xc, Xs, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_dn_vt8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt8_body<false, 4>(W, S, Xc, Xs, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_gu_vt8_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt8_body<true, 2>(W, S, Xc, Xs, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_dn_vt8_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt8_body<false, 2>(W, S, Xc, Xs, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}

extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_gu_vt(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt_body<true, 4>(W, S, GS, Xc, Xs, Xa, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_nv4_dn_vt(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt_body<false, 4>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_gu_vt_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt_body<true, 2>(W, S, GS, Xc, Xs, Xa, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_nv4_dn_vt_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs, const float* __restrict__ Xa,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_nv4_vt_body<false, 2>(W, S, GS, Xc, Xs, Xa, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_gu_vt(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt_body<true, 4>(W, S, Xc, Xs, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(128) void ink2q_mx8_dn_vt(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt_body<false, 4>(W, S, Xc, Xs, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_gu_vt_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        const int* __restrict__ rowtok, const float* __restrict__ gam, __nv_bfloat16* __restrict__ Act,
        const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int K, int N, float gcap, float ucap) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt_body<true, 2>(W, S, Xc, Xs, rowtok, gam, Act, nullptr, cnt, offs, idxmap, esel, K, N, gcap, ucap);
}
extern "C" __global__ __launch_bounds__(64) void ink2q_mx8_dn_vt_w2(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const uint8_t* __restrict__ Xc, const uint8_t* __restrict__ Xs,
        float* __restrict__ Y, const int* __restrict__ cnt, const int* __restrict__ offs,
        const int* __restrict__ idxmap, const int* __restrict__ esel, int K, int N) {
    INK2_PDL_ENTRY();
    ink2q_mx8_vt_body<false, 2>(W, S, Xc, Xs, nullptr, nullptr, nullptr, Y, cnt, offs, idxmap, esel, K, N, 0.f, 0.f);
}
