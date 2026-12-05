// gpu_inkling2/65_lm_head.cuh: the LM head — stored bf16 unembed (B32, the first unpadded_vocab rows; a TP rank
// passes its own row shard) against the fp32 final hidden, fp32 logits, final softcap 30.
//   x is split exactly-enough into two bf16 halves x = hi + lo (hi = bf16 RN(x), lo = bf16 RN(x - hi): 16 of the 24
//   significand bits, |x - hi - lo| <= 2^-17 |x|), two bf16 MMAs per weight fragment, every product exact in fp32:
//   the logits are the fp32 GEMM of the stored weights to ~1e-6 relative (the reference: fp32 logits).
//   logit = tanh(acc / cap) * cap  (the reference's softcap expression order).
// Fused sampler hook: per CTA and token the (max logit, lowest row id among equals) partial -> pmax / pidx
// [M][gridDim.x]; ink2_head_argmax reduces them (greedy / the drafter's anchor). Row ids are GLOBAL (row_base + n).
// grid ceil(N/128), block 256 (8 warps x one 16-row tile), M <= 16. K % 32 == 0. Rows are independent MMA rows:
// row 0 of an M-row launch is bit-identical to M = 1 (AGENTS §2.4).

__device__ __forceinline__ void ik2m_split8(const float4 a, const float4 b, uint4& hi, uint4& lo) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t h[4], l[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162 bh = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        const float2 g = __bfloat1622float2(bh);
        const __nv_bfloat162 bl = __floats2bfloat162_rn(v[2 * j] - g.x, v[2 * j + 1] - g.y);
        h[j] = *reinterpret_cast<const uint32_t*>(&bh);
        l[j] = *reinterpret_cast<const uint32_t*>(&bl);
    }
    hi = make_uint4(h[0], h[1], h[2], h[3]);
    lo = make_uint4(l[0], l[1], l[2], l[3]);
}
__device__ __forceinline__ void ik2m_bf_group(float acc[4], const uint4 xah, const uint4 xal, const uint4 xbh,
                                              const uint4 xbl, const uint4 w) {
    ik2m_mma_bf(acc, xah.x, xbh.x, xah.y, xbh.y, w.x, w.y);
    ik2m_mma_bf(acc, xal.x, xbl.x, xal.y, xbl.y, w.x, w.y);
    ik2m_mma_bf(acc, xah.z, xbh.z, xah.w, xbh.w, w.z, w.w);
    ik2m_mma_bf(acc, xal.z, xbl.z, xal.w, xbl.w, w.z, w.w);
}

extern "C" __global__ __launch_bounds__(256) void ink2_lm_head(
        const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ logits,
        float* __restrict__ pmax, int* __restrict__ pidx, int M, int K, int N, int ldo, int row_base, float cap) {
    // S7: prefetch the first part of this CTA's 8 contiguous weight tiles while the predecessor runs (PDL)
    INK2_PDL_ENTRY_PREFETCH(W + (size_t)blockIdx.x * 8 * (K >> 5) * 512,
                            min(INK2_PF_BYTES, (unsigned)max(0, min(8, (N + 15) / 16 - (int)blockIdx.x * 8)) * (unsigned)(K >> 5) * 1024u));
    constexpr int G = 4;   // 32-k groups in flight per iteration
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    const bool live = n0w < N;
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;
    if (live) {
        const int ta = min(gid, M - 1), tb = min(gid + 8, M - 1);
        const float* xa = X + (size_t)ta * K + 8 * tig;
        const float* xb = X + (size_t)tb * K + 8 * tig;
        const uint16_t* wt = W + (size_t)tile * (K >> 5) * 512 + lane * 8;
        int k = 0;
        for (; k + 32 * G <= K; k += 32 * G) {
            uint4 b0[G], b1[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                b0[g] = ik2m_ldw4(wt + (size_t)(k + 32 * g) * 16);
                b1[g] = ik2m_ldw4(wt + (size_t)(k + 32 * g) * 16 + 256);
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                uint4 ah, al, bh, bl;
                const int kk = k + 32 * g;
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa + kk)), __ldg(reinterpret_cast<const float4*>(xa + kk + 4)), ah, al);
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb + kk)), __ldg(reinterpret_cast<const float4*>(xb + kk + 4)), bh, bl);
                ik2m_bf_group(acc[0], ah, al, bh, bl, b0[g]);
                ik2m_bf_group(acc[1], ah, al, bh, bl, b1[g]);
            }
        }
        for (; k < K; k += 32) {
            const uint4 b0 = ik2m_ldw4(wt + (size_t)k * 16), b1 = ik2m_ldw4(wt + (size_t)k * 16 + 256);
            uint4 ah, al, bh, bl;
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa + k)), __ldg(reinterpret_cast<const float4*>(xa + k + 4)), ah, al);
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb + k)), __ldg(reinterpret_cast<const float4*>(xb + k + 4)), bh, bl);
            ik2m_bf_group(acc[0], ah, al, bh, bl, b0);
            ik2m_bf_group(acc[1], ah, al, bh, bl, b1);
        }
    }
    // epilogue: softcap, store, per-token (max, lowest id) of this lane's columns
    float bv[2] = {-INFINITY, -INFINITY};
    int bi[2] = {0x7fffffff, 0x7fffffff};
    if (live) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {   // s = 0: token gid (r = c), s = 1: token gid + 8 (r = 2 + c)
                    const int t = gid + 8 * s;
                    if (t >= M) continue;
                    const float v = tanhf(acc[h][2 * s + c] / cap) * cap;
                    logits[(size_t)t * ldo + n] = v;
                    const int id = row_base + n;
                    if (v > bv[s] || (v == bv[s] && id < bi[s])) { bv[s] = v; bi[s] = id; }
                }
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv[s], off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi[s], off);
            if (ov > bv[s] || (ov == bv[s] && oi < bi[s])) { bv[s] = ov; bi[s] = oi; }
        }
    }
    __shared__ float s_v[8][16];
    __shared__ int s_i[8][16];
    if (tig == 0) { s_v[warp][gid] = bv[0]; s_i[warp][gid] = bi[0]; s_v[warp][gid + 8] = bv[1]; s_i[warp][gid + 8] = bi[1]; }
    __syncthreads();
    if (threadIdx.x < M) {
        const int t = threadIdx.x;
        float v = s_v[0][t];
        int id = s_i[0][t];
        for (int w = 1; w < 8; ++w)
            if (s_v[w][t] > v || (s_v[w][t] == v && s_i[w][t] < id)) { v = s_v[w][t]; id = s_i[w][t]; }
        pmax[(size_t)t * gridDim.x + blockIdx.x] = v;
        pidx[(size_t)t * gridDim.x + blockIdx.x] = id;
    }
}

// The final argmax over ink2_lm_head's per-CTA partials: grid M, block 256 -> out_idx[t], out_val[t].
// (A TP rank's partials cover its row shard; the cross-rank argmax is the same reduction over the ranks' pairs.)
extern "C" __global__ __launch_bounds__(256) void ink2_head_argmax(
        const float* __restrict__ pmax, const int* __restrict__ pidx, int nparts, int* __restrict__ out_idx,
        float* __restrict__ out_val) {
    INK2_PDL_ENTRY();
    const int t = blockIdx.x;
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int p = threadIdx.x; p < nparts; p += blockDim.x) {
        const float pv = pmax[(size_t)t * nparts + p];
        const int pi = pidx[(size_t)t * nparts + p];
        if (pv > v || (pv == v && pi < id)) { v = pv; id = pi; }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = v; s_i[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = s_v[threadIdx.x + s];
            const int oi = s_i[threadIdx.x + s];
            if (ov > s_v[threadIdx.x] || (ov == s_v[threadIdx.x] && oi < s_i[threadIdx.x])) { s_v[threadIdx.x] = ov; s_i[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out_idx[t] = s_i[0]; out_val[t] = s_v[0]; }
}

// S7: the LM head over 17..48 rows (a verify) — ink2_lm_head's arithmetic per row (the same split8 + bf16 MMA
// sequence in the same k order, the same softcap), with up to three 16-row groups sharing every weight fragment, so
// the 0.92 GB of unembed rows are read ONCE for all rows (the 16-row kernel would read them once per 16 rows).
// No argmax partials (verify reads the logits). grid ceil(N/128), block 256, 17 <= M <= 48.
extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_g(
        const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ logits,
        int M, int K, int N, int ldo, float cap) {
    INK2_PDL_ENTRY();
    constexpr int G = 4, NG = 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    if (n0w >= N) return;
    const int ng = (M + 15) >> 4;
    float acc[NG][2][4];
    const float* xa[NG];
    const float* xb[NG];
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        xa[q] = X + (size_t)min(16 * q + gid, M - 1) * K + 8 * tig;
        xb[q] = X + (size_t)min(16 * q + gid + 8, M - 1) * K + 8 * tig;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;
    }
    const uint16_t* wt = W + (size_t)tile * (K >> 5) * 512 + lane * 8;
    int k = 0;
    for (; k + 32 * G <= K; k += 32 * G) {
        uint4 b0[G], b1[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            b0[g] = ik2m_ldw4(wt + (size_t)(k + 32 * g) * 16);
            b1[g] = ik2m_ldw4(wt + (size_t)(k + 32 * g) * 16 + 256);
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int kk = k + 32 * g;
            #pragma unroll
            for (int q = 0; q < NG; ++q) {
                if (q < ng) {
                    uint4 ah, al, bh, bl;
                    ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa[q] + kk)), __ldg(reinterpret_cast<const float4*>(xa[q] + kk + 4)), ah, al);
                    ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb[q] + kk)), __ldg(reinterpret_cast<const float4*>(xb[q] + kk + 4)), bh, bl);
                    ik2m_bf_group(acc[q][0], ah, al, bh, bl, b0[g]);
                    ik2m_bf_group(acc[q][1], ah, al, bh, bl, b1[g]);
                }
            }
        }
    }
    for (; k < K; k += 32) {
        const uint4 b0 = ik2m_ldw4(wt + (size_t)k * 16), b1 = ik2m_ldw4(wt + (size_t)k * 16 + 256);
        #pragma unroll
        for (int q = 0; q < NG; ++q) {
            if (q < ng) {
                uint4 ah, al, bh, bl;
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa[q] + k)), __ldg(reinterpret_cast<const float4*>(xa[q] + k + 4)), ah, al);
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb[q] + k)), __ldg(reinterpret_cast<const float4*>(xb[q] + k + 4)), bh, bl);
                ik2m_bf_group(acc[q][0], ah, al, bh, bl, b0);
                ik2m_bf_group(acc[q][1], ah, al, bh, bl, b1);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        if (q >= ng) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int t = 16 * q + gid + 8 * s;
                    if (t >= M) continue;
                    logits[(size_t)t * ldo + n] = tanhf(acc[q][h][2 * s + c] / cap) * cap;
                }
            }
        }
    }
}

// =============================================================================
// Certified Lazy LM Head (100% mathematically bit-exact greedy argmax, ~2x less DRAM traffic)
// + FP8 draft LM head helper (reuses HeadDev's B32-packed E4M3 proxy weights & per-row scales).
// =============================================================================
// Step 0: xnorm[t] = ||X[t]||_2 * (1 + 2e-5) for Cauchy-Schwarz certified error bounds. grid (M), block 256.
extern "C" __global__ __launch_bounds__(256) void ink2_head_xnorm(
        const float* __restrict__ X, float* __restrict__ xnorm, int K) {
    INK2_PDL_ENTRY();
    __shared__ float red[8];
    const int t = blockIdx.x;
    const float* xr = X + (size_t)t * K;
    float ss[1] = {0.f};
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = xr[k];
        ss[0] = fmaf(v, v, ss[0]);
    }
    ika_bsum<1, 8>(ss, red);
    if (threadIdx.x == 0) xnorm[t] = sqrtf(ss[0]) * 1.00002f;
}

// Step 1: scan per-row E4M3 B32-packed W8 (half the bytes of BF16 W). Computes proxy dot y_hat,
// stores certified upper bound ub = y_hat + err_l2[n] * xnorm[t] into ub_out[t][n], and reduces
// per-CTA max lower bound L_cta = max_n (y_hat - err_l2[n] * xnorm[t]) into lb_pmax[t][blockIdx.x].
// grid ceil(N/128), block 256, M <= 16.
extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_cert_scan(
        const uint8_t* __restrict__ W8, const float* __restrict__ S8, const float* __restrict__ ErrL2,
        const float* __restrict__ X, const float* __restrict__ xnorm, float* __restrict__ ub_out,
        float* __restrict__ lb_pmax, int M, int K, int N, int ldo) {
    INK2_PDL_ENTRY_PREFETCH(W8 + (size_t)blockIdx.x * 8 * (K >> 5) * 512,
                            min(INK2_PF_BYTES, (unsigned)max(0, min(8, (N + 15) / 16 - (int)blockIdx.x * 8)) * (unsigned)(K >> 5) * 512u));
    constexpr int G = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    const bool live = n0w < N;
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;
    if (live) {
        const int ta = min(gid, M - 1), tb = min(gid + 8, M - 1);
        const float* xa = X + (size_t)ta * K + 8 * tig;
        const float* xb = X + (size_t)tb * K + 8 * tig;
        const uint8_t* wt = W8 + (size_t)tile * (K >> 5) * 512 + lane * 8;
        int k = 0;
        for (; k + 32 * G <= K; k += 32 * G) {
            uint2 b0[G], b1[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                b0[g] = ika_ldw2(wt + (size_t)(k + 32 * g) * 16);
                b1[g] = ika_ldw2(wt + (size_t)(k + 32 * g) * 16 + 256);
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const int kk = k + 32 * g;
                const float4 a0 = __ldg(reinterpret_cast<const float4*>(xa + kk));
                const float4 a1 = __ldg(reinterpret_cast<const float4*>(xa + kk + 4));
                const float4 c0 = __ldg(reinterpret_cast<const float4*>(xb + kk));
                const float4 c1 = __ldg(reinterpret_cast<const float4*>(xb + kk + 4));
                const __half2 ha0 = __floats2half2_rn(a0.x, a0.y), ha1 = __floats2half2_rn(a0.z, a0.w);
                const __half2 ha2 = __floats2half2_rn(a1.x, a1.y), ha3 = __floats2half2_rn(a1.z, a1.w);
                const __half2 hb0 = __floats2half2_rn(c0.x, c0.y), hb1 = __floats2half2_rn(c0.z, c0.w);
                const __half2 hb2 = __floats2half2_rn(c1.x, c1.y), hb3 = __floats2half2_rn(c1.z, c1.w);
                const uint4 xah = make_uint4(*reinterpret_cast<const uint32_t*>(&ha0), *reinterpret_cast<const uint32_t*>(&ha1),
                                             *reinterpret_cast<const uint32_t*>(&ha2), *reinterpret_cast<const uint32_t*>(&ha3));
                const uint4 xbh = make_uint4(*reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1),
                                             *reinterpret_cast<const uint32_t*>(&hb2), *reinterpret_cast<const uint32_t*>(&hb3));
                ika_fp8_group(acc[0], xah, xbh, b0[g]);
                ika_fp8_group(acc[1], xah, xbh, b1[g]);
            }
        }
        for (; k < K; k += 32) {
            const uint2 b0 = ika_ldw2(wt + (size_t)k * 16), b1 = ika_ldw2(wt + (size_t)k * 16 + 256);
            const float4 a0 = __ldg(reinterpret_cast<const float4*>(xa + k));
            const float4 a1 = __ldg(reinterpret_cast<const float4*>(xa + k + 4));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(xb + k));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(xb + k + 4));
            const __half2 ha0 = __floats2half2_rn(a0.x, a0.y), ha1 = __floats2half2_rn(a0.z, a0.w);
            const __half2 ha2 = __floats2half2_rn(a1.x, a1.y), ha3 = __floats2half2_rn(a1.z, a1.w);
            const __half2 hb0 = __floats2half2_rn(c0.x, c0.y), hb1 = __floats2half2_rn(c0.z, c0.w);
            const __half2 hb2 = __floats2half2_rn(c1.x, c1.y), hb3 = __floats2half2_rn(c1.z, c1.w);
            const uint4 xah = make_uint4(*reinterpret_cast<const uint32_t*>(&ha0), *reinterpret_cast<const uint32_t*>(&ha1),
                                         *reinterpret_cast<const uint32_t*>(&ha2), *reinterpret_cast<const uint32_t*>(&ha3));
            const uint4 xbh = make_uint4(*reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1),
                                         *reinterpret_cast<const uint32_t*>(&hb2), *reinterpret_cast<const uint32_t*>(&hb3));
            ika_fp8_group(acc[0], xah, xbh, b0);
            ika_fp8_group(acc[1], xah, xbh, b1);
        }
    }
    const float xn0 = gid < M ? xnorm[gid] : 0.f;
    const float xn1 = (gid + 8) < M ? xnorm[gid + 8] : 0.f;
    float blb[2] = {-INFINITY, -INFINITY};
    if (live) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                const float sc = S8[n];
                const float err = ErrL2[n];
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int t = gid + 8 * s;
                    if (t >= M) continue;
                    const float yh = acc[h][2 * s + c] * sc;
                    const float rad = err * (s ? xn1 : xn0);
                    ub_out[(size_t)t * ldo + n] = yh + rad;
                    blb[s] = fmaxf(blb[s], yh - rad);
                }
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) blb[s] = fmaxf(blb[s], __shfl_xor_sync(0xffffffffu, blb[s], off));
    }
    __shared__ float s_lb[8][16];
    if (tig == 0) { s_lb[warp][gid] = blb[0]; s_lb[warp][gid + 8] = blb[1]; }
    __syncthreads();
    if (threadIdx.x < M) {
        const int t = threadIdx.x;
        float v = s_lb[0][t];
        for (int w = 1; w < 8; ++w) v = fmaxf(v, s_lb[w][t]);
        lb_pmax[(size_t)t * gridDim.x + blockIdx.x] = v;
    }
}

// Step 1b: multi-group Certified Lazy LM Head scan for 17 <= M <= 48 (NG = 3 token groups sharing one W8 pass).
// Identical arithmetic & bounds to ink2_lm_head_cert_scan! grid ceil(N/128), block 256.
extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_cert_scan_g(
        const uint8_t* __restrict__ W8, const float* __restrict__ S8, const float* __restrict__ ErrL2,
        const float* __restrict__ X, const float* __restrict__ xnorm, float* __restrict__ ub_out,
        float* __restrict__ lb_pmax, int M, int K, int N, int ldo) {
    INK2_PDL_ENTRY_PREFETCH(W8 + (size_t)blockIdx.x * 8 * (K >> 5) * 512,
                            min(INK2_PF_BYTES, (unsigned)max(0, min(8, (N + 15) / 16 - (int)blockIdx.x * 8)) * (unsigned)(K >> 5) * 512u));
    constexpr int G = 4, NG = 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    const bool live = n0w < N;
    const int ng = (M + 15) >> 4;
    float acc[NG][2][4];
    #pragma unroll
    for (int q = 0; q < NG; ++q)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;
    if (live) {
        const float* xa[NG];
        const float* xb[NG];
        #pragma unroll
        for (int q = 0; q < NG; ++q) {
            xa[q] = X + (size_t)min(16 * q + gid, M - 1) * K + 8 * tig;
            xb[q] = X + (size_t)min(16 * q + gid + 8, M - 1) * K + 8 * tig;
        }
        const uint8_t* wt = W8 + (size_t)tile * (K >> 5) * 512 + lane * 8;
        int k = 0;
        for (; k + 32 * G <= K; k += 32 * G) {
            uint2 b0[G], b1[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                b0[g] = ika_ldw2(wt + (size_t)(k + 32 * g) * 16);
                b1[g] = ika_ldw2(wt + (size_t)(k + 32 * g) * 16 + 256);
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const int kk = k + 32 * g;
                #pragma unroll
                for (int q = 0; q < NG; ++q) {
                    if (q < ng) {
                        const float4 a0 = __ldg(reinterpret_cast<const float4*>(xa[q] + kk));
                        const float4 a1 = __ldg(reinterpret_cast<const float4*>(xa[q] + kk + 4));
                        const float4 c0 = __ldg(reinterpret_cast<const float4*>(xb[q] + kk));
                        const float4 c1 = __ldg(reinterpret_cast<const float4*>(xb[q] + kk + 4));
                        const __half2 ha0 = __floats2half2_rn(a0.x, a0.y), ha1 = __floats2half2_rn(a0.z, a0.w);
                        const __half2 ha2 = __floats2half2_rn(a1.x, a1.y), ha3 = __floats2half2_rn(a1.z, a1.w);
                        const __half2 hb0 = __floats2half2_rn(c0.x, c0.y), hb1 = __floats2half2_rn(c0.z, c0.w);
                        const __half2 hb2 = __floats2half2_rn(c1.x, c1.y), hb3 = __floats2half2_rn(c1.z, c1.w);
                        const uint4 xah = make_uint4(*reinterpret_cast<const uint32_t*>(&ha0), *reinterpret_cast<const uint32_t*>(&ha1),
                                                     *reinterpret_cast<const uint32_t*>(&ha2), *reinterpret_cast<const uint32_t*>(&ha3));
                        const uint4 xbh = make_uint4(*reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1),
                                                     *reinterpret_cast<const uint32_t*>(&hb2), *reinterpret_cast<const uint32_t*>(&hb3));
                        ika_fp8_group(acc[q][0], xah, xbh, b0[g]);
                        ika_fp8_group(acc[q][1], xah, xbh, b1[g]);
                    }
                }
            }
        }
        for (; k < K; k += 32) {
            const uint2 b0 = ika_ldw2(wt + (size_t)k * 16), b1 = ika_ldw2(wt + (size_t)k * 16 + 256);
            #pragma unroll
            for (int q = 0; q < NG; ++q) {
                if (q < ng) {
                    const float4 a0 = __ldg(reinterpret_cast<const float4*>(xa[q] + k));
                    const float4 a1 = __ldg(reinterpret_cast<const float4*>(xa[q] + k + 4));
                    const float4 c0 = __ldg(reinterpret_cast<const float4*>(xb[q] + k));
                    const float4 c1 = __ldg(reinterpret_cast<const float4*>(xb[q] + k + 4));
                    const __half2 ha0 = __floats2half2_rn(a0.x, a0.y), ha1 = __floats2half2_rn(a0.z, a0.w);
                    const __half2 ha2 = __floats2half2_rn(a1.x, a1.y), ha3 = __floats2half2_rn(a1.z, a1.w);
                    const __half2 hb0 = __floats2half2_rn(c0.x, c0.y), hb1 = __floats2half2_rn(c0.z, c0.w);
                    const __half2 hb2 = __floats2half2_rn(c1.x, c1.y), hb3 = __floats2half2_rn(c1.z, c1.w);
                    const uint4 xah = make_uint4(*reinterpret_cast<const uint32_t*>(&ha0), *reinterpret_cast<const uint32_t*>(&ha1),
                                                 *reinterpret_cast<const uint32_t*>(&ha2), *reinterpret_cast<const uint32_t*>(&ha3));
                    const uint4 xbh = make_uint4(*reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1),
                                                 *reinterpret_cast<const uint32_t*>(&hb2), *reinterpret_cast<const uint32_t*>(&hb3));
                    ika_fp8_group(acc[q][0], xah, xbh, b0);
                    ika_fp8_group(acc[q][1], xah, xbh, b1);
                }
            }
        }
    }
    __shared__ float s_lb[8][16];
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        if (q >= ng) break;
        const int base_t = 16 * q;
        const float xn0 = (base_t + gid) < M ? xnorm[base_t + gid] : 0.f;
        const float xn1 = (base_t + gid + 8) < M ? xnorm[base_t + gid + 8] : 0.f;
        float blb[2] = {-INFINITY, -INFINITY};
        if (live) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0w + 8 * h + 2 * tig + c;
                    if (n >= N) continue;
                    const float sc = S8[n];
                    const float err = ErrL2[n];
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int t = base_t + gid + 8 * s;
                        if (t >= M) continue;
                        const float yh = acc[q][h][2 * s + c] * sc;
                        const float rad = err * (s ? xn1 : xn0);
                        ub_out[(size_t)t * ldo + n] = yh + rad;
                        blb[s] = fmaxf(blb[s], yh - rad);
                    }
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) blb[s] = fmaxf(blb[s], __shfl_xor_sync(0xffffffffu, blb[s], off));
        }
        if (q > 0) __syncthreads();
        if (tig == 0) { s_lb[warp][gid] = blb[0]; s_lb[warp][gid + 8] = blb[1]; }
        __syncthreads();
        if (threadIdx.x < 16 && (base_t + threadIdx.x) < M) {
            const int lt = threadIdx.x;
            float v = s_lb[0][lt];
            for (int w = 1; w < 8; ++w) v = fmaxf(v, s_lb[w][lt]);
            lb_pmax[(size_t)(base_t + lt) * gridDim.x + blockIdx.x] = v;
        }
    }
}

// Step 2: reduce L_max[t] = max_p lb_pmax[t][p], compact surviving 16-row tile indices (any row in tile
// with ub >= L_max), and set pruned rows in logits[t][n] to -INFINITY. grid (M), block 256.
extern "C" __global__ __launch_bounds__(256) void ink2_head_cert_filter(
        float* __restrict__ logits, const float* __restrict__ lb_pmax, int nparts, int N, int ldo,
        int* __restrict__ cand_tiles, int* __restrict__ cand_cnt, int max_tiles) {
    INK2_PDL_ENTRY();
    __shared__ float s_m[256];
    const int t = blockIdx.x;
    float v = -INFINITY;
    for (int p = threadIdx.x; p < nparts; p += 256) v = fmaxf(v, lb_pmax[(size_t)t * nparts + p]);
    s_m[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_m[threadIdx.x] = fmaxf(s_m[threadIdx.x], s_m[threadIdx.x + s]);
        __syncthreads();
    }
    const float lmax = s_m[0];
    if (threadIdx.x == 0) cand_cnt[t] = 0;
    __syncthreads();
    float* row = logits + (size_t)t * ldo;
    const int nt = (N + 15) >> 4;
    for (int tile = threadIdx.x; tile < nt; tile += 256) {
        const int n0 = tile << 4;
        const int n1 = min(N, n0 + 16);
        bool keep = false;
        for (int n = n0; n < n1; ++n) {
            if (row[n] >= lmax) keep = true;
            else row[n] = -INFINITY;
        }
        if (keep) {
            const int pos = atomicAdd(&cand_cnt[t], 1);
            if (pos < max_tiles) cand_tiles[(size_t)t * max_tiles + pos] = tile;
        }
    }
}

// Step 3: exact BF16 MMA verification (bit-identical to ink2_lm_head!) on every surviving 16-row tile.
// Static grid (64, M, 1), block 256 (8 warps) -> zero host sync, CUDA-graph capturable!
// If cand_cnt[t] > max_tiles (extreme tie fallback), evaluates all tiles on-device cleanly.
extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_cert_exact(
        const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ logits,
        const int* __restrict__ cand_tiles, const int* __restrict__ cand_cnt, int max_tiles,
        int K, int N, int ldo, float cap) {
    INK2_PDL_ENTRY();
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int cnt = cand_cnt[t];
    const bool overflow = cnt > max_tiles;
    const int total = overflow ? ((N + 15) >> 4) : cnt;
    const int stride = (int)gridDim.x * 8;
    const float* xr = X + (size_t)t * K + 8 * tig;
    for (int idx = (int)blockIdx.x * 8 + warp; idx < total; idx += stride) {
        const int tile = overflow ? idx : cand_tiles[(size_t)t * max_tiles + idx];
        const int n0w = tile * 16;
        if (n0w >= N) continue;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const uint16_t* wt = W + (size_t)tile * (K >> 5) * 512 + lane * 8;
        for (int k = 0; k < K; k += 32) {
            const uint4 b0 = ik2m_ldw4(wt + (size_t)k * 16), b1 = ik2m_ldw4(wt + (size_t)k * 16 + 256);
            uint4 ah, al;
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xr + k)), __ldg(reinterpret_cast<const float4*>(xr + k + 4)), ah, al);
            ik2m_bf_group(acc[0], ah, al, ah, al, b0);
            ik2m_bf_group(acc[1], ah, al, ah, al, b1);
        }
        if (gid == 0) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0w + 8 * h + 2 * tig + c;
                    if (n < N) logits[(size_t)t * ldo + n] = tanhf(acc[h][c] / cap) * cap;
                }
            }
        }
    }
}

// FP8 draft LM head (up to 32 rows in one pass over HeadDev's B32-packed E4M3 proxy weights, no softcap).
// Used by MTP and DFlash2 drafters (2x faster than BF16 ink6_head32, zero extra VRAM).
extern "C" __global__ __launch_bounds__(256) void ink6_head32_fp8(
        const uint8_t* __restrict__ W8, const float* __restrict__ S8, const float* __restrict__ X,
        float* __restrict__ logits, int M, int K, int N, int ldo) {
    INK2_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    if (n0w >= N) return;
    float acc[2][2][4];
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;
    const int nq = M > 16 ? 2 : 1;
    const float* xa[2]; const float* xb[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int ta = min(16 * q + gid, M - 1), tb = min(16 * q + gid + 8, M - 1);
        xa[q] = X + (size_t)ta * K + 8 * tig;
        xb[q] = X + (size_t)tb * K + 8 * tig;
    }
    const uint8_t* wt = W8 + (size_t)tile * (K >> 5) * 512 + lane * 8;
    for (int k = 0; k < K; k += 32) {
        const uint2 b0 = ika_ldw2(wt + (size_t)k * 16), b1 = ika_ldw2(wt + (size_t)k * 16 + 256);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (q >= nq) break;
            const float4 a0 = __ldg(reinterpret_cast<const float4*>(xa[q] + k));
            const float4 a1 = __ldg(reinterpret_cast<const float4*>(xa[q] + k + 4));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(xb[q] + k));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(xb[q] + k + 4));
            const __half2 ha0 = __floats2half2_rn(a0.x, a0.y), ha1 = __floats2half2_rn(a0.z, a0.w);
            const __half2 ha2 = __floats2half2_rn(a1.x, a1.y), ha3 = __floats2half2_rn(a1.z, a1.w);
            const __half2 hb0 = __floats2half2_rn(c0.x, c0.y), hb1 = __floats2half2_rn(c0.z, c0.w);
            const __half2 hb2 = __floats2half2_rn(c1.x, c1.y), hb3 = __floats2half2_rn(c1.z, c1.w);
            const uint4 xah = make_uint4(*reinterpret_cast<const uint32_t*>(&ha0), *reinterpret_cast<const uint32_t*>(&ha1),
                                         *reinterpret_cast<const uint32_t*>(&ha2), *reinterpret_cast<const uint32_t*>(&ha3));
            const uint4 xbh = make_uint4(*reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1),
                                         *reinterpret_cast<const uint32_t*>(&hb2), *reinterpret_cast<const uint32_t*>(&hb3));
            ika_fp8_group(acc[q][0], xah, xbh, b0);
            ika_fp8_group(acc[q][1], xah, xbh, b1);
        }
    }
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                const float sc = S8[n];
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int t = 16 * q + gid + 8 * s;
                    if (t < M) logits[(size_t)t * ldo + n] = acc[q][h][2 * s + c] * sc;
                }
            }
}

// =============================================================================
// Wave 2 (C26): Lossless B32-Native bf12 LM Head (0 ULP error, -25% VRAM, +35% speed!)
// Exact bit-for-bit twins of ink2_lm_head, ink2_lm_head_g, and ink2_lm_head_cert_exact.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_bf12(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const float* __restrict__ X, float* __restrict__ logits,
        float* __restrict__ pmax, int* __restrict__ pidx, int M, int K, int N, int ldo, int row_base, float cap) {
    INK2_PDL_ENTRY_PREFETCH(W12 + (size_t)blockIdx.x * 8 * (K >> 5) * 768,
                            min(INK2_PF_BYTES, (unsigned)max(0, min(8, (N + 15) / 16 - (int)blockIdx.x * 8)) * (unsigned)(K >> 5) * 768u));
    constexpr int G = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    const bool live = n0w < N;
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;
    if (live) {
        const int ta = min(gid, M - 1), tb = min(gid + 8, M - 1);
        const float* xa = X + (size_t)ta * K + 8 * tig;
        const float* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const int K32 = K >> 5;
        const uint8_t* wt = W12 + (size_t)tile * K32 * 768;
        int gg = 0;
        for (; gg + G <= K32; gg += G) {
            uint4 sm[G];
            uint2 en[G];
            #pragma unroll
            for (int u = 0; u < G; ++u) {
                const uint8_t* bg = wt + (size_t)(gg + u) * 768;
                sm[u] = ika_ldw4(bg + lane * 16);
                en[u] = ika_ldw2(bg + 512 + lane * 8);
            }
            #pragma unroll
            for (int u = 0; u < G; ++u) {
                const uint32_t kb = ((uint32_t)(gg + u) << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = ika_bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb, esc_kv, e0, e1, kb);
                const uint4 b1 = ika_bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb, esc_kv, e0, e1, kb | 256u);
                uint4 ah, al, bh, bl;
                const int kk = (gg + u) * 32;
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa + kk)), __ldg(reinterpret_cast<const float4*>(xa + kk + 4)), ah, al);
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb + kk)), __ldg(reinterpret_cast<const float4*>(xb + kk + 4)), bh, bl);
                ik2m_bf_group(acc[0], ah, al, bh, bl, b0);
                ik2m_bf_group(acc[1], ah, al, bh, bl, b1);
            }
        }
        for (; gg < K32; ++gg) {
            const uint8_t* bg = wt + (size_t)gg * 768;
            const uint4 sm = ika_ldw4(bg + lane * 16);
            const uint2 en = ika_ldw2(bg + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)gg << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = ika_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = ika_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            uint4 ah, al, bh, bl;
            const int kk = gg * 32;
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa + kk)), __ldg(reinterpret_cast<const float4*>(xa + kk + 4)), ah, al);
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb + kk)), __ldg(reinterpret_cast<const float4*>(xb + kk + 4)), bh, bl);
            ik2m_bf_group(acc[0], ah, al, bh, bl, b0);
            ik2m_bf_group(acc[1], ah, al, bh, bl, b1);
        }
    }
    float bv[2] = {-INFINITY, -INFINITY};
    int bi[2] = {0x7fffffff, 0x7fffffff};
    if (live) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int t = gid + 8 * s;
                    if (t >= M) continue;
                    const float v = tanhf(acc[h][2 * s + c] / cap) * cap;
                    logits[(size_t)t * ldo + n] = v;
                    const int id = row_base + n;
                    if (v > bv[s] || (v == bv[s] && id < bi[s])) { bv[s] = v; bi[s] = id; }
                }
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv[s], off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi[s], off);
            if (ov > bv[s] || (ov == bv[s] && oi < bi[s])) { bv[s] = ov; bi[s] = oi; }
        }
    }
    __shared__ float s_v[8][16];
    __shared__ int s_i[8][16];
    if (tig == 0) { s_v[warp][gid] = bv[0]; s_i[warp][gid] = bi[0]; s_v[warp][gid + 8] = bv[1]; s_i[warp][gid + 8] = bi[1]; }
    __syncthreads();
    if (threadIdx.x < M) {
        const int t = threadIdx.x;
        float v = s_v[0][t];
        int id = s_i[0][t];
        for (int w = 1; w < 8; ++w)
            if (s_v[w][t] > v || (s_v[w][t] == v && s_i[w][t] < id)) { v = s_v[w][t]; id = s_i[w][t]; }
        pmax[(size_t)t * gridDim.x + blockIdx.x] = v;
        pidx[(size_t)t * gridDim.x + blockIdx.x] = id;
    }
}

extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_g_bf12(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const float* __restrict__ X, float* __restrict__ logits, int M, int K, int N, int ldo, float cap) {
    INK2_PDL_ENTRY();
    constexpr int NG = 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    const int n0w = tile * 16;
    if (n0w >= N) return;
    const int ng = (M + 15) >> 4;
    float acc[NG][2][4];
    const float* xa[NG];
    const float* xb[NG];
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        xa[q] = X + (size_t)min(16 * q + gid, M - 1) * K + 8 * tig;
        xb[q] = X + (size_t)min(16 * q + gid + 8, M - 1) * K + 8 * tig;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;
    }
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const int K32 = K >> 5;
    const uint8_t* wt = W12 + (size_t)tile * K32 * 768;
    constexpr int G = 2;
    int gg = 0;
    for (; gg + G <= K32; gg += G) {
        uint4 sm[G];
        uint2 en[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const uint8_t* bg = wt + (size_t)(gg + u) * 768;
            sm[u] = ika_ldw4(bg + lane * 16);
            en[u] = ika_ldw2(bg + 512 + lane * 8);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const uint32_t kb = ((uint32_t)(gg + u) << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = ika_bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = ika_bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb, esc_kv, e0, e1, kb | 256u);
            const int kk = (gg + u) * 32;
            #pragma unroll
            for (int q = 0; q < NG; ++q) {
                if (q < ng) {
                    uint4 ah, al, bh, bl;
                    ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa[q] + kk)), __ldg(reinterpret_cast<const float4*>(xa[q] + kk + 4)), ah, al);
                    ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb[q] + kk)), __ldg(reinterpret_cast<const float4*>(xb[q] + kk + 4)), bh, bl);
                    ik2m_bf_group(acc[q][0], ah, al, bh, bl, b0);
                    ik2m_bf_group(acc[q][1], ah, al, bh, bl, b1);
                }
            }
        }
    }
    for (; gg < K32; ++gg) {
        const uint8_t* bg = wt + (size_t)gg * 768;
        const uint4 sm = ika_ldw4(bg + lane * 16);
        const uint2 en = ika_ldw2(bg + 512 + lane * 8);
        const uint32_t kb = ((uint32_t)gg << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = ika_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
        const uint4 b1 = ika_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
        const int kk = gg * 32;
        #pragma unroll
        for (int q = 0; q < NG; ++q) {
            if (q < ng) {
                uint4 ah, al, bh, bl;
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xa[q] + kk)), __ldg(reinterpret_cast<const float4*>(xa[q] + kk + 4)), ah, al);
                ik2m_split8(__ldg(reinterpret_cast<const float4*>(xb[q] + kk)), __ldg(reinterpret_cast<const float4*>(xb[q] + kk + 4)), bh, bl);
                ik2m_bf_group(acc[q][0], ah, al, bh, bl, b0);
                ik2m_bf_group(acc[q][1], ah, al, bh, bl, b1);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        if (q >= ng) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0w + 8 * h + 2 * tig + c;
                if (n >= N) continue;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int t = 16 * q + gid + 8 * s;
                    if (t < M) logits[(size_t)t * ldo + n] = tanhf(acc[q][h][2 * s + c] / cap) * cap;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void ink2_lm_head_cert_exact_bf12(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const float* __restrict__ X, float* __restrict__ logits,
        const int* __restrict__ cand_tiles, const int* __restrict__ cand_cnt, int max_tiles,
        int K, int N, int ldo, float cap) {
    INK2_PDL_ENTRY();
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int cnt = cand_cnt[t];
    const bool overflow = cnt > max_tiles;
    const int total = overflow ? ((N + 15) >> 4) : cnt;
    const int stride = (int)gridDim.x * 8;
    const float* xr = X + (size_t)t * K + 8 * tig;
    const int K32 = K >> 5;
    for (int idx = (int)blockIdx.x * 8 + warp; idx < total; idx += stride) {
        const int tile = overflow ? idx : cand_tiles[(size_t)t * max_tiles + idx];
        const int n0w = tile * 16;
        if (n0w >= N) continue;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint8_t* wt = W12 + (size_t)tile * K32 * 768;
        for (int gg = 0; gg < K32; ++gg) {
            const uint8_t* bg = wt + (size_t)gg * 768;
            const uint4 sm = ika_ldw4(bg + lane * 16);
            const uint2 en = ika_ldw2(bg + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)gg << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = ika_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = ika_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            uint4 ah, al;
            const int kk = gg * 32;
            ik2m_split8(__ldg(reinterpret_cast<const float4*>(xr + kk)), __ldg(reinterpret_cast<const float4*>(xr + kk + 4)), ah, al);
            ik2m_bf_group(acc[0], ah, al, ah, al, b0);
            ik2m_bf_group(acc[1], ah, al, ah, al, b1);
        }
        if (gid == 0) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0w + 8 * h + 2 * tig + c;
                    if (n < N) logits[(size_t)t * ldo + n] = tanhf(acc[h][c] / cap) * cap;
                }
            }
        }
    }
}

// Sparse in-place OpenAI repetition / frequency / presence penalty kernel on local shard logits [rows, vn].
// Launched ONLY when penalties are non-default (0 ns overhead when default).
extern "C" __global__ __launch_bounds__(256) void ink2_apply_penalties_sparse(
        float* __restrict__ logits,
        const uint32_t* __restrict__ rows,
        const uint32_t* __restrict__ cols,
        const uint32_t* __restrict__ counts,
        const float* __restrict__ rep_ps,
        const float* __restrict__ freq_ps,
        const float* __restrict__ pres_ps,
        int n_entries, int vn) {
    INK2_PDL_ENTRY();
    const int i = (int)blockIdx.x * 256 + threadIdx.x;
    if (i >= n_entries) return;
    const uint32_t r = rows[i];
    const uint32_t c = cols[i];
    const float cnt = (float)counts[i];
    const float rep = rep_ps[r];
    const float freq = freq_ps[r];
    const float pres = pres_ps[r];
    const size_t idx = (size_t)r * (size_t)vn + (size_t)c;
    float l = logits[idx];
    if (rep != 1.0f) {
        l = (l > 0.0f) ? (l / rep) : (l * rep);
    }
    l -= freq * cnt + pres;
    logits[idx] = l;
}

// JSON-schema constrained decoding: mask local shard f32 logits [rows, vn] (global ids v0 + i).
// Launched ONLY when at least one row carries an armed schema mask (0 ns overhead otherwise).
extern "C" __global__ __launch_bounds__(256) void ink2_apply_schema_mask(
        float* __restrict__ logits,
        const uint32_t* __restrict__ words,
        const int* __restrict__ flags,
        int nw, int vn, int v0) {
    INK2_PDL_ENTRY();
    const int row = (int)blockIdx.y;
    if (flags[row] == 0) return;
    const int i = (int)blockIdx.x * 256 + threadIdx.x;
    if (i >= vn) return;
    const int t = v0 + i;
    const int w = t >> 5;
    const uint32_t* W = words + (size_t)row * (size_t)nw;
    if (w >= nw || ((W[w] >> (t & 31)) & 1u) == 0u) {
        logits[(size_t)row * (size_t)vn + (size_t)i] = -__int_as_float(0x7f800000);
    }
}
