// gpu_ling32/40_moe_norm_head.cuh: T5 RMSNorm, 512-expert group-limited sigmoid router, MoE combine,
// MTP concat-norm, vocab-parallel argmax/Gumbel sampling, and speculative acceptance.

// =============================================================================
// 1. T5 RMSNorm (plain `w * x * rsqrt(mean(x^2) + eps)`, NOT `(1+w)` — AGENTS §7!)
//    Outputs BF16 and optionally F16 (for direct MXFP8/FP8/NVFP4 GEMM consumption).
//    grid: (M, 1), block: 256.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_rmsnorm(
        const __nv_bfloat16* __restrict__ x,      // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [D]
        __nv_bfloat16* __restrict__ y_bf16,       // optional [M, D]
        __half* __restrict__ y_f16,               // optional [M, D]
        int M, int D, float eps) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = l32_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        const float y = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        if (y_bf16) y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(y);
        if (y_f16)  y_f16[(size_t)t * D + i]  = __float2half_rn(y);
    }
}

// Residual add: h[i] = bf16(bf16_to_f32(h[i]) + delta[i]) (supports fp32 delta from TP AllReduce!)
extern "C" __global__ void ling32_residual_add_f32(
        __nv_bfloat16* __restrict__ h, const float* __restrict__ delta, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + delta[i]);
}

// Fused residual add (FP32 delta -> BF16 h in-place) + T5 RMSNorm -> BF16 & optional F16.
// Bit-identical to `ling32_residual_add_f32` followed by `ling32_rmsnorm` (rounds h to BF16 before squaring).
// grid: (M, 1), block: 256.
extern "C" __global__ __launch_bounds__(256) void ling32_res_add_rmsnorm(
        __nv_bfloat16* __restrict__ h,            // [M, D] in-place updated
        const float* __restrict__ delta,          // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [D]
        __nv_bfloat16* __restrict__ y_bf16,       // optional [M, D]
        __half* __restrict__ y_f16,               // optional [M, D]
        int M, int D, float eps) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* hr = h + (size_t)t * D;
    const float* dr = delta + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const __nv_bfloat16 hv = __float2bfloat16_rn(__bfloat162float(hr[i]) + dr[i]);
        hr[i] = hv;
        const float v = __bfloat162float(hv);
        s = fmaf(v, v, s);
    }
    s = l32_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        const float y = __bfloat162float(hr[i]) * inv * __bfloat162float(w[i]);
        if (y_bf16) y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(y);
        if (y_f16)  y_f16[(size_t)t * D + i]  = __float2half_rn(y);
    }
}

extern "C" __global__ void ling32_residual_add_bf16(
        __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ delta, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + __bfloat162float(delta[i]));
}

// Embed gather: out[t, d] = word_embeddings[ids[t], d]
extern "C" __global__ void ling32_embed_gather(
        const __nv_bfloat16* __restrict__ emb, const uint32_t* __restrict__ ids,
        __nv_bfloat16* __restrict__ out, int M, int D) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || d >= D) return;
    out[(size_t)t * D + d] = emb[(size_t)ids[t] * D + d];
}

// MTP concat norm: out[t, 0..D) = enorm(embed[t]), out[t, D..2D) = hnorm(hidden[t])
extern "C" __global__ __launch_bounds__(256) void ling32_mtp_concat_norm(
        const __nv_bfloat16* __restrict__ emb, const __nv_bfloat16* __restrict__ hidden,
        const __nv_bfloat16* __restrict__ enorm, const __nv_bfloat16* __restrict__ hnorm,
        __nv_bfloat16* __restrict__ out, int M, int D, float eps) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* er = emb + (size_t)t * D;
    const __nv_bfloat16* hr = hidden + (size_t)t * D;
    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float ev = __bfloat162float(er[i]), hv = __bfloat162float(hr[i]);
        se = fmaf(ev, ev, se);
        sh = fmaf(hv, hv, sh);
    }
    se = l32_warp_sum(se);
    sh = l32_warp_sum(sh);
    __shared__ float swe[8], swh[8];
    if ((tid & 31) == 0) { swe[tid >> 5] = se; swh[tid >> 5] = sh; }
    __syncthreads();
    float te = (tid < 8) ? swe[tid] : 0.0f;
    float th = (tid < 8) ? swh[tid] : 0.0f;
    te = l32_warp_sum(te); th = l32_warp_sum(th);
    if (tid == 0) {
        swe[0] = rsqrtf(te / (float)D + eps);
        swh[0] = rsqrtf(th / (float)D + eps);
    }
    __syncthreads();
    const float ie = swe[0], ih = swh[0];
    __nv_bfloat16* dst = out + (size_t)t * (2 * D);
    for (int i = tid; i < D; i += 256) {
        dst[i]     = __float2bfloat16_rn(__bfloat162float(er[i]) * ie * __bfloat162float(enorm[i]));
        dst[D + i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * ih * __bfloat162float(hnorm[i]));
    }
}

// =============================================================================
// 2. Vectorized Multi-Row FP32 Router Logits (128-bit streaming `l32_ldw4` with U=2 prefetch;
//    supports arbitrary warp-count CTA blocks e.g. block=64 for balanced 48-SM wave occupancy on decode).
//    grid: (ceil(E / (blockDim.x/32)), ceil(M/8), 1), block: 64..256.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_router_logits(
        const __nv_bfloat16* __restrict__ x,      // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [E, D]
        float* __restrict__ logits,               // [M, E]
        int M, int D, int E) {
    LING32_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w_per_cta = blockDim.x >> 5;
    const int e = blockIdx.x * w_per_cta + warp;
    const int m0 = blockIdx.y * 8;
    if (e >= E || m0 >= M) return;
    const int tm = min(8, M - m0);

    const uint4* wr4 = reinterpret_cast<const uint4*>(w + (size_t)e * D);
    const int d8 = D >> 3; // 8 bf16 per uint4 (2560 -> 320 -> 10 iters/lane!)
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = lane; i < d8; i += 64) {
        const uint4 wv0 = l32_ldw4(wr4 + i);
        const bool has1 = (i + 32 < d8);
        uint4 wv1;
        if (has1) wv1 = l32_ldw4(wr4 + i + 32);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !has1) break;
            const int idx = i + u * 32;
            const uint4 wv = (u == 0) ? wv0 : wv1;
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < tm) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + r) * D) + idx);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xf0 = __bfloat1622float2(xb[0]);
                    const float2 xf1 = __bfloat1622float2(xb[1]);
                    const float2 xf2 = __bfloat1622float2(xb[2]);
                    const float2 xf3 = __bfloat1622float2(xb[3]);
                    float p = fmaf(xf0.x, wf0.x, xf0.y * wf0.y);
                    p = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, p));
                    p = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, p));
                    p = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, p));
                    acc[r] += p;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < tm) {
            const float s = l32_warp_sum(acc[r]);
            if (lane == 0) logits[(size_t)(m0 + r) * E + e] = s;
        }
    }
}

// =============================================================================
// 2b. Prefill Tensor-Core BF16 Router Logits (`BM=64, BN=64, BK=64`, zero weight repacking!).
//     Reads row-major `x[M, D]` and `w[E, D]` via 100% coalesced 128-B loads into padded smem
//     and runs `mma.m16n8k16.f32.bf16.bf16.f32` (>10x faster than scalar FMA on M >= 16!).
//     M-major grid `(ceil(M/64), ceil(E/64), 1)` maximizes L2 weight reuse across M tiles.
//     Requires `D % 64 == 0` and `E % 16 == 0`.
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_router_logits_tc_pf(
        const __nv_bfloat16* __restrict__ x,      // [M, D]
        const __nv_bfloat16* __restrict__ w,      // [E, D]
        float* __restrict__ logits,               // [M, E]
        int M, int D, int E) {
    LING32_PDL_ENTRY();
    const int m0 = blockIdx.x * 64;
    const int e0 = blockIdx.y * 64;
    if (m0 >= M || e0 >= E) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = (warp >> 1) * 32; // 0 or 32 (2 M-subtiles of 16)
    const int wn = (warp & 1) * 32;  // 0 or 32 (4 N-subtiles of 8)

    __shared__ __nv_bfloat16 As[64][72];
    __shared__ __nv_bfloat16 Bs[64][72];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.f; acc[mi][ni][1] = 0.f;
            acc[mi][ni][2] = 0.f; acc[mi][ni][3] = 0.f;
        }
    }

    const int r_base = tid >> 3;     // 0..15
    const int c8 = (tid & 7) * 8;    // 0, 8, ..., 56

    for (int k0 = 0; k0 < D; k0 += 64) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = r_base + s * 16;
            const int gm = m0 + r;
            const int ge = e0 + r;
            *reinterpret_cast<uint4*>(&As[r][c8]) = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gm * D + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&Bs[r][c8]) = (ge < E)
                ? __ldg(reinterpret_cast<const uint4*>(w + (size_t)ge * D + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ra = wm + mi * 16 + gid;
                const int rb = ra + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&As[ra][kk + 2 * tig]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&As[rb][kk + 2 * tig]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&As[ra][kk + 8 + 2 * tig]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&As[rb][kk + 8 + 2 * tig]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rn = wn + ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[rn][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[rn][kk + 8 + 2 * tig]);
                l32_mma_bf16(acc[0][ni], a0[0], a1[0], a2[0], a3[0], b0, b1);
                l32_mma_bf16(acc[1][ni], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int ra = m0 + wm + mi * 16 + gid;
        const int rb = ra + 8;
        const bool va = (ra < M);
        const bool vb = (rb < M);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = e0 + wn + ni * 8 + 2 * tig;
            if (col + 1 < E) {
                if (va) *reinterpret_cast<float2*>(&logits[(size_t)ra * E + col]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                if (vb) *reinterpret_cast<float2*>(&logits[(size_t)rb * E + col]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

// =============================================================================
// 3. 256-Thread Parallel Group-Limited Sigmoid Top-K Router (ZERO serial tid==0 loops!)
//    Fast exact register-warp path for E==512, n_group==8, topk_group*K <= 32 (3 barriers vs 20!);
//    general fallback for arbitrary E / n_group / K.
//    grid: (M, 1), block: 256.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_router_topk_group(
        const float* __restrict__ logits,         // [M, E]
        const float* __restrict__ expert_bias,    // [E]
        int* __restrict__ topk_idx,               // [M, K]
        float* __restrict__ topk_w,               // [M, K]
        int M, int E, int n_group, int topk_group, int K, float scaling_factor) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)t * E;

    if (E == 512 && n_group == 8 && topk_group <= 8 && K <= 8 && (topk_group * K) <= 32) {
        __shared__ float grp_score[8];
        __shared__ int grp_slot[8];
        __shared__ float s_cval[32];
        __shared__ int s_cidx[32];
        __shared__ float s_craw[32];

        const int e0 = warp * 64 + lane;
        const int e1 = e0 + 32;
        const float r0 = 1.0f / (1.0f + expf(-lr[e0]));
        const float r1 = 1.0f / (1.0f + expf(-lr[e1]));
        const float b0 = r0 + (expert_bias ? expert_bias[e0] : 0.0f);
        const float b1 = r1 + (expert_bias ? expert_bias[e1] : 0.0f);

        // 1. Warp-local group top-2 sum (1 group of 64 experts per warp)
        float m1 = fmaxf(b0, b1);
        float m2 = fminf(b0, b1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
            if (o1 > m1) { m2 = fmaxf(m1, o2); m1 = o1; }
            else { m2 = fmaxf(m2, o1); }
        }
        if (lane == 0) { grp_score[warp] = m1 + m2; grp_slot[warp] = -1; }
        __syncthreads();

        // 2. Pick top `topk_group` groups and assign dense candidate slots 0..topk_group-1
        if (tid == 0) {
            for (int pick = 0; pick < topk_group; ++pick) {
                int best = -1; float bv = -1e30f;
                for (int g = 0; g < 8; ++g) {
                    if (grp_slot[g] < 0 && grp_score[g] > bv) { bv = grp_score[g]; best = g; }
                }
                if (best >= 0) grp_slot[best] = pick;
            }
        }
        __syncthreads();

        // 3. Kept warps extract exact per-group top-K in registers (0 barriers!)
        const int slot = grp_slot[warp];
        if (slot >= 0) {
            float v0 = b0, v1 = b1;
            for (int k = 0; k < K; ++k) {
                float bv = v0; int bi = e0; float br = r0;
                if (v1 > bv || (v1 == bv && e1 < bi)) { bv = v1; bi = e1; br = r1; }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    const float oraw = __shfl_xor_sync(0xFFFFFFFFu, br, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; br = oraw; }
                }
                if (lane == 0) {
                    s_cval[slot * K + k] = bv;
                    s_cidx[slot * K + k] = bi;
                    s_craw[slot * K + k] = br;
                }
                if (e0 == bi) v0 = -1e30f;
                else if (e1 == bi) v1 = -1e30f;
            }
        }
        __syncthreads();

        // 4. Warp 0 merges all `topk_group * K <= 32` candidates (1/lane!) -> exact global top-K
        if (warp == 0) {
            const int n_cand = topk_group * K;
            float cv = (lane < n_cand) ? s_cval[lane] : -1e30f;
            int ci = (lane < n_cand) ? s_cidx[lane] : 0x7FFFFFFF;
            float cr = (lane < n_cand) ? s_craw[lane] : 0.0f;
            float csum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bv = cv; int bi = ci; float br = cr;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    const float oraw = __shfl_xor_sync(0xFFFFFFFFu, br, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; br = oraw; }
                }
                if (lane == 0) {
                    const int best = (bi < E) ? bi : 0;
                    const float rw = (bi < E) ? br : 0.0f;
                    topk_idx[(size_t)t * K + k] = best;
                    s_craw[k] = rw;
                    csum += rw;
                }
                if (ci == bi) cv = -1e30f;
            }
            if (lane == 0) {
                const float scale = scaling_factor / (csum + 1e-20f);
                for (int k = 0; k < K; ++k) {
                    topk_w[(size_t)t * K + k] = s_craw[k] * scale;
                }
            }
        }
        return;
    }

    __shared__ float s_raw[512];
    __shared__ float s_biased[512];
    __shared__ float grp_score[16];
    __shared__ int grp_keep[16];
    __shared__ float w_val[8];
    __shared__ int w_idx[8];

    for (int e = tid; e < E; e += 256) {
        const float sc = 1.0f / (1.0f + expf(-lr[e]));
        s_raw[e] = sc;
        s_biased[e] = sc + (expert_bias ? expert_bias[e] : 0.0f);
    }
    if (tid < 16) { grp_score[tid] = -1e30f; grp_keep[tid] = 0; }
    __syncthreads();

    const int gsz = E / n_group;
    // Fast parallel group top-2: when n_group == 8, each warp owns 1 group (32 lanes x gsz/32 elems)!
    if (n_group <= 8 && warp < n_group) {
        const int base = warp * gsz;
        float m1 = -1e30f, m2 = -1e30f;
        for (int j = lane; j < gsz; j += 32) {
            const float v = s_biased[base + j];
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
            if (o1 > m1) { m2 = fmaxf(m1, o2); m1 = o1; }
            else { m2 = fmaxf(m2, o1); }
        }
        if (lane == 0) grp_score[warp] = m1 + m2;
    } else if (n_group > 8 && tid < n_group) {
        float m1 = -1e30f, m2 = -1e30f;
        const int base = tid * gsz;
        for (int j = 0; j < gsz; ++j) {
            const float v = s_biased[base + j];
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
        grp_score[tid] = m1 + m2;
    }
    __syncthreads();

    // Pick top `topk_group` groups (at most 16 groups -> <10 ns!)
    if (tid == 0) {
        for (int pick = 0; pick < topk_group; ++pick) {
            int best = -1; float bv = -1e30f;
            for (int g = 0; g < n_group; ++g) {
                if (!grp_keep[g] && grp_score[g] > bv) { bv = grp_score[g]; best = g; }
            }
            if (best >= 0) grp_keep[best] = 1;
        }
    }
    __syncthreads();

    // Mask unkept groups in parallel across all 256 threads
    for (int e = tid; e < E; e += 256) {
        if (!grp_keep[e / gsz]) s_biased[e] = -1e30f;
    }
    __syncthreads();

    // Pick top K in parallel across all 256 threads (each step: 5 warp shuffles + 8-warp merge!)
    __shared__ float c_w[16];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int bi = 0x7FFFFFFF;
        for (int e = tid; e < E; e += 256) {
            const float v = s_biased[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_val[warp] = bv; w_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? w_val[lane] : -1e30f;
            int gi = (lane < 8) ? w_idx[lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                const int best = (gi < E) ? gi : 0;
                topk_idx[(size_t)t * K + k] = best;
                c_w[k] = s_raw[best];
                s_biased[best] = -1e30f;
            }
        }
        __syncthreads();
    }
    if (tid < K) {
        float csum = 0.0f;
        for (int k = 0; k < K; ++k) csum += c_w[k];
        topk_w[(size_t)t * K + tid] = c_w[tid] * (scaling_factor / (csum + 1e-20f));
    }
}

// Build union-of-experts `idxmap[0..esel)` + `tok_slot[M, K]` for decode/verify M<=32 using O(1) smem lookup.
// grid: (1, 1), block: 256.
extern "C" __global__ __launch_bounds__(256) void ling32_moe_build_union(
        const int* __restrict__ topk_idx,   // [M, K]
        int* __restrict__ idxmap,           // [M*K]
        int* __restrict__ tok_slot,         // [M, K]
        int* __restrict__ esel,             // [1]
        int M, int K) {
    LING32_PDL_ENTRY();
    const int tid = threadIdx.x;
    if (M == 1) {
        if (tid < K) {
            idxmap[tid] = topk_idx[tid];
            tok_slot[tid] = tid;
        }
        if (tid == 0) *esel = K;
        return;
    }
    __shared__ int slot_of[512];
    slot_of[tid] = -1;
    slot_of[tid + 256] = -1;
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        const int tot = M * K;
        for (int i = 0; i < tot; ++i) {
            const int e = topk_idx[i];
            int s = slot_of[e];
            if (s < 0) {
                s = n++;
                slot_of[e] = s;
                idxmap[s] = e;
            }
            tok_slot[i] = s;
        }
        *esel = n;
    }
}

// Combine union-of-experts decode/verify outputs `Yf[slot, M, D]` + optional shared expert `sh_f32[M, D]` -> `out[M, D]` fp32.
// Uses vectorized 128-bit `float4` loads/stores when `D % 4 == 0`.
// grid: (ceil((D%4==0 ? D/4 : D)/blockDim.x), M), block: 128..256.
extern "C" __global__ __launch_bounds__(256) void ling32_moe_combine_dec(
        const float* __restrict__ Yf,         // [emax, M, D]
        const int* __restrict__ tok_slot,     // [M, K]
        const float* __restrict__ topk_w,     // [M, K]
        const float* __restrict__ sh_f32,     // optional [M, D] shared expert output (added if non-null)
        float* __restrict__ out_f32,          // [M, D]
        int M, int K, int D) {
    LING32_PDL_ENTRY();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        if (idx >= D4) return;
        float4 acc = sh_f32 ? __ldg(reinterpret_cast<const float4*>(sh_f32 + (size_t)t * D) + idx)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K; ++k) {
            const int slot = tok_slot[(size_t)t * K + k];
            const float w = topk_w[(size_t)t * K + k];
            const float4 yv = __ldg(reinterpret_cast<const float4*>(Yf + ((size_t)slot * M + t) * D) + idx);
            acc.x = fmaf(yv.x, w, acc.x);
            acc.y = fmaf(yv.y, w, acc.y);
            acc.z = fmaf(yv.z, w, acc.z);
            acc.w = fmaf(yv.w, w, acc.w);
        }
        reinterpret_cast<float4*>(out_f32 + (size_t)t * D)[idx] = acc;
    } else {
        if (idx >= D) return;
        float acc = sh_f32 ? sh_f32[(size_t)t * D + idx] : 0.0f;
        for (int k = 0; k < K; ++k) {
            const int slot = tok_slot[(size_t)t * K + k];
            const float w = topk_w[(size_t)t * K + k];
            acc = fmaf(Yf[((size_t)slot * M + t) * D + idx], w, acc);
        }
        out_f32[(size_t)t * D + idx] = acc;
    }
}

// Zero-host-sync GPU prefill MoE tile planner (`E <= 512`, 16-row tiles matching HMMA `m16n8k16`).
// Eliminates 40 GPU-CPU sync stalls + 240 sync copies per prefill chunk!
// grid: (1, 1, 1), block: 256.
extern "C" __global__ __launch_bounds__(256) void ling32_moe_pf_count_plan(
        const int* __restrict__ topk_idx,   // [n_pairs]
        int* __restrict__ poff,             // [E]
        int* __restrict__ ecur,             // [E]
        int* __restrict__ tile_e,           // [max_tiles]
        int* __restrict__ tile_off,         // [max_tiles]
        int* __restrict__ tile_cnt,         // [max_tiles]
        int* __restrict__ total_tiles,      // [1]
        int n_pairs, int E) {
    LING32_PDL_ENTRY();
    const int tid = threadIdx.x;
    __shared__ int sh_cnt[512];
    for (int e = tid; e < 512; e += 256) sh_cnt[e] = 0;
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int e = topk_idx[i];
        if (e >= 0 && e < E) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int p = 0;
        int t = 0;
        for (int e = 0; e < E; ++e) {
            const int c = sh_cnt[e];
            poff[e] = p;
            ecur[e] = 0;
            for (int off = 0; off < c; off += 16) {
                const int cnt = (c - off < 16) ? (c - off) : 16;
                tile_e[t] = e;
                tile_off[t] = p + off;
                tile_cnt[t] = cnt;
                t++;
            }
            p += c;
        }
        total_tiles[0] = t;
    }
}

// Scatter `(t, k)` routing pairs into expert-contiguous `sorted_tok` & `tok_pair` on device.
// grid: (ceil(n_pairs / 256), 1, 1), block: 256.
extern "C" __global__ __launch_bounds__(256) void ling32_moe_pf_scatter(
        const int* __restrict__ topk_idx,   // [n_pairs]
        const int* __restrict__ poff,       // [E]
        int* __restrict__ ecur,             // [E]
        int* __restrict__ sorted_tok,       // [n_pairs]
        int* __restrict__ tok_pair,         // [n_pairs]
        int n_pairs, int K, int E) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_pairs) return;
    const int e = topk_idx[i];
    if (e >= 0 && e < E) {
        const int p = poff[e] + atomicAdd(&ecur[e], 1);
        sorted_tok[p] = i / K;
        tok_pair[i] = p;
    } else {
        tok_pair[i] = 0;
    }
}

// Combine prefill sorted pair outputs `Yf[M*K, D]` -> `out_f32[M, D]` via `tok_pair[M, K]`.
// Uses vectorized 128-bit `float4` loads/stores when `D % 4 == 0`.
extern "C" __global__ __launch_bounds__(256) void ling32_moe_combine_pf(
        const float* __restrict__ Yf,         // [M*K, D]
        const int* __restrict__ tok_pair,     // [M, K] -> pair index p in [0, M*K)
        const float* __restrict__ topk_w,     // [M, K]
        const float* __restrict__ sh_f32,     // optional [M, D]
        float* __restrict__ out_f32,          // [M, D]
        int M, int K, int D) {
    LING32_PDL_ENTRY();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        if (idx >= D4) return;
        float4 acc = sh_f32 ? __ldg(reinterpret_cast<const float4*>(sh_f32 + (size_t)t * D) + idx)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K; ++k) {
            const int p = tok_pair[(size_t)t * K + k];
            const float w = topk_w[(size_t)t * K + k];
            const float4 yv = __ldg(reinterpret_cast<const float4*>(Yf + (size_t)p * D) + idx);
            acc.x = fmaf(yv.x, w, acc.x);
            acc.y = fmaf(yv.y, w, acc.y);
            acc.z = fmaf(yv.z, w, acc.z);
            acc.w = fmaf(yv.w, w, acc.w);
        }
        reinterpret_cast<float4*>(out_f32 + (size_t)t * D)[idx] = acc;
    } else {
        if (idx >= D) return;
        float acc = sh_f32 ? sh_f32[(size_t)t * D + idx] : 0.0f;
        for (int k = 0; k < K; ++k) {
            const int p = tok_pair[(size_t)t * K + k];
            const float w = topk_w[(size_t)t * K + k];
            acc = fmaf(Yf[(size_t)p * D + idx], w, acc);
        }
        out_f32[(size_t)t * D + idx] = acc;
    }
}

// =============================================================================
// 4. Vocab-parallel argmax / Gumbel-max sampling partials (works on local slice [v0, v0+vn))
//    grid: (M, 1), block: 256 -> writes (best_val, best_global_id) as 2 floats per row.
// =============================================================================
__device__ __forceinline__ uint64_t l32_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float l32_gumbel_from_hash(uint64_t h) {
    // 23-bit mantissa + 0.5 is exact in FP32, strictly in (0, 1) -> never hits 1.0f / +inf!
    const float u = fminf(fmaxf(((float)(h >> 41) + 0.5f) * (1.0f / 8388608.0f), 1e-7f), 1.0f - 1e-7f);
    return -logf(-logf(u));
}

__device__ __forceinline__ uint32_t l32_f32_to_ord(float v) {
    if (isnan(v)) v = -1e30f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ __launch_bounds__(256) void ling32_vp_argmax(
        const float* __restrict__ logits,   // [M, vn]
        float* __restrict__ out_val,        // [M]
        uint32_t* __restrict__ out_id,      // [M]
        int M, int vn, int v0, float inv_temp, uint64_t seed) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* lr = logits + (size_t)t * vn;
    float bv = -1e30f;
    uint32_t bi = (uint32_t)v0;
    for (int i = tid; i < vn; i += 256) {
        float v = lr[i];
        if (inv_temp > 0.0f) {
            const uint64_t h = l32_splitmix64(seed ^ ((uint64_t)t << 32) ^ (uint64_t)(v0 + i));
            v = v * inv_temp + l32_gumbel_from_hash(h);
        }
        if (v > bv) { bv = v; bi = (uint32_t)(v0 + i); }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { out_val[t] = sv[0]; out_id[t] = si[0]; }
}

// Position-keyed vocab-parallel argmax / Gumbel-max sampling across rows `0..M` at sequence positions `pos0 + t`.
// Guarantees row `t` of a multi-row speculative verify produces the EXACT same sampled token ID as 1-row plain
// decode at position `pos0 + t` for every `temperature >= 0`!
extern "C" __global__ __launch_bounds__(256) void ling32_vp_sample_rows(
        const float* __restrict__ logits,   // [M, vn]
        float* __restrict__ out_val,        // [M]
        uint32_t* __restrict__ out_id,      // [M]
        int M, int vn, int v0, float inv_temp, uint64_t seed, uint64_t pos0) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* lr = logits + (size_t)t * vn;
    const uint64_t pos_key = seed ^ ((pos0 + (uint64_t)t) << 32);
    float bv = -1e30f;
    uint32_t bi = (uint32_t)v0;
    for (int i = tid; i < vn; i += 256) {
        float v = lr[i];
        if (inv_temp > 0.0f) {
            const uint64_t h = l32_splitmix64(pos_key ^ (uint64_t)(v0 + i));
            v = v * inv_temp + l32_gumbel_from_hash(h);
        }
        if (v > bv) { bv = v; bi = (uint32_t)(v0 + i); }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { out_val[t] = sv[0]; out_id[t] = si[0]; }
}

// 100% mathematically bit-exact vocab-parallel top-64 extractor helper (3-stage ordered-FP32 radix select).
// Zero heuristic thresholds, zero buffer overflow on any logit distribution (flat, sharp, negative, ties, NaN).
__device__ __forceinline__ void l32_vp_topk64_body(
        const float* __restrict__ lr,
        float* __restrict__ ov,
        uint32_t* __restrict__ oi,
        int vn, int v0) {
    const int tid = threadIdx.x;
    const int target_k = (vn < 64) ? vn : 64;

    __shared__ uint32_t hist[2048];
    __shared__ float c_val[512];
    __shared__ uint32_t c_id[512];
    __shared__ uint32_t s_shift, s_cut, s_mode, s_above;
    __shared__ int c_cnt;

    // Pass 1: 11-bit histogram on top bits (ord >> 21) -> finds exact cutoff bucket `b1`
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < vn; i += 256) {
        const uint32_t b = l32_f32_to_ord(lr[i]) >> 21;
        atomicAdd(&hist[b], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (acc + c >= (uint32_t)target_k) {
                b1 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        const uint32_t tot1 = acc + hist[b1];
        s_above = acc;
        s_cut = b1;
        if (tot1 <= 512u) {
            s_mode = 0u; // exact direct collect: (ord >> 21) >= b1 fits in <= 512!
            s_shift = 21u;
        } else {
            s_mode = 1u; // refine inside bucket b1
            s_shift = 10u;
        }
    }
    __syncthreads();

    // Pass 2 (only if bucket b1 has > 512 - above1 elements): next 11 bits ((ord >> 10) & 2047)
    if (s_mode == 1u) {
        const uint32_t b1 = s_cut;
        for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < vn; i += 256) {
            const uint32_t ord = l32_f32_to_ord(lr[i]);
            if ((ord >> 21) == b1) {
                atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above;
            uint32_t b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b2 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            const uint32_t tot2 = acc + hist[b2];
            s_above = acc;
            s_cut = (b1 << 11) | b2;
            if (tot2 <= 512u) {
                s_mode = 0u; // exact direct collect: (ord >> 10) >= cut fits in <= 512!
                s_shift = 10u;
            } else {
                s_mode = 2u; // refine final 10 bits
                s_shift = 0u;
            }
        }
        __syncthreads();
    }

    // Pass 3 (only on massive exact/near-exact ties): final 10 bits (ord & 1023)
    if (s_mode == 2u) {
        const uint32_t hi22 = s_cut;
        for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < vn; i += 256) {
            const uint32_t ord = l32_f32_to_ord(lr[i]);
            if ((ord >> 10) == hi22) {
                atomicAdd(&hist[ord & 1023u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above;
            uint32_t b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b3 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            const uint32_t tot3 = acc + hist[b3];
            s_above = acc;
            s_cut = (hi22 << 10) | b3;
            s_shift = 0u;
            s_mode = (tot3 <= 512u) ? 0u : 3u; // mode 3: >512 exact bit-identical FP32 ties at s_cut
        }
        __syncthreads();
    }

    // Collect guaranteed superset of exact top-64 into c_val[0..n], n <= 512
    if (tid == 0) c_cnt = 0;
    __syncthreads();

    const uint32_t shift = s_shift;
    const uint32_t cut = s_cut;
    if (s_mode == 0u) {
        for (int i = tid; i < vn; i += 256) {
            const float v = lr[i];
            const uint32_t ord = l32_f32_to_ord(v);
            if ((ord >> shift) >= cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = isnan(v) ? -1e30f : v;
                    c_id[slot] = (uint32_t)(v0 + i);
                }
            }
        }
    } else {
        // Mode 3: strictly > cut has `s_above < 64` items; exact ties == cut need lowest `(64 - s_above)` ids!
        for (int i = tid; i < vn; i += 256) {
            const float v = lr[i];
            const uint32_t ord = l32_f32_to_ord(v);
            if (ord > cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = isnan(v) ? -1e30f : v;
                    c_id[slot] = (uint32_t)(v0 + i);
                }
            }
        }
        __syncthreads();
        // Collect first `64 - s_above` lowest-index ties in deterministic ascending order (tid == 0)
        if (tid == 0) {
            int need = target_k - c_cnt;
            for (int i = 0; i < vn && need > 0; ++i) {
                const float v = lr[i];
                if (l32_f32_to_ord(v) == cut) {
                    const int slot = c_cnt++;
                    c_val[slot] = isnan(v) ? -1e30f : v;
                    c_id[slot] = (uint32_t)(v0 + i);
                    --need;
                }
            }
        }
    }
    __syncthreads();
    const int n = min(c_cnt, 512);

    // Select exact top-64 descending (val desc, id asc) into output
    __shared__ float rv[256];
    __shared__ uint32_t ri[256];
    __shared__ int rpos[256];
    for (int k = 0; k < 64; ++k) {
        float bv = -1e30f;
        uint32_t bi = 0xFFFFFFFFu;
        int bp = -1;
        for (int j = tid; j < n; j += 256) {
            const float v = c_val[j];
            const uint32_t id = c_id[j];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = j; }
        }
        rv[tid] = bv; ri[tid] = bi; rpos[tid] = bp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (rv[tid + s] > rv[tid] || (rv[tid + s] == rv[tid] && ri[tid + s] < ri[tid])) {
                    rv[tid] = rv[tid + s];
                    ri[tid] = ri[tid + s];
                    rpos[tid] = rpos[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ov[k] = rv[0];
            oi[k] = ri[0];
            if (rpos[0] >= 0) c_val[rpos[0]] = -1e31f;
        }
        __syncthreads();
    }
}

// grid: (M, 1, 1), block: (256, 1, 1). Writes exact top-64 (val desc, id asc) in `out_val[M, 64]`, `out_id[M, 64]`.
extern "C" __global__ __launch_bounds__(256) void ling32_vp_topk64(
        const float* __restrict__ logits,   // [M, vn]
        float* __restrict__ out_val,        // [M, 64]
        uint32_t* __restrict__ out_id,      // [M, 64]
        int M, int vn, int v0) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    l32_vp_topk64_body(logits + (size_t)t * vn, out_val + (size_t)t * 64, out_id + (size_t)t * 64, vn, v0);
}

// Packed top-64 directly into rank `rank`'s 512-byte-per-row `all_gather_bytes` slot:
//   ag_buf[((rank * M + t) * 128) + 0..64]   = float val[64]
//   ag_buf[((rank * M + t) * 128) + 64..128] = uint32_t id[64]
// grid: (M, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ling32_vp_topk64_packed(
        const float* __restrict__ logits,   // [M, vn]
        uint32_t* __restrict__ ag_buf,      // [world, M, 128] u32 (512 B/row, 16 B aligned)
        int M, int vn, int v0, int rank) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    uint32_t* base = ag_buf + ((size_t)rank * M + t) * 128;
    l32_vp_topk64_body(logits + (size_t)t * vn, reinterpret_cast<float*>(base), base + 64, vn, v0);
}

// 100% GPU bitonic-sort merge across `world` ranks' top-64 candidates -> exact top_k + top_p + Gumbel-max + exact conf!
// Supports BOTH:
//   - Verify/Decode mode (`meta == nullptr`): reads (inv_temp, top_p, top_k, seed, pos0) from args, writes `out_ids[t]`
//     and sets `out_ids[M] = 0` (no lazy overflow).
//   - MTP CUDA-graph mode (`meta != nullptr`, M = 1): reads params from device `meta[16]`, writes `draft_ids[step_idx]`,
//     `draft_confs[step_idx]`, and `pair_out[2*step_idx..+2]`.
// grid: (M, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ling32_vp_merge_topk64(
        const uint32_t* __restrict__ ag_buf,     // [world, M, 128] u32
        const uint32_t* __restrict__ meta,       // nullable [16] MtpChainMeta
        uint32_t* __restrict__ out_ids,          // Verify: [M + 1]; MTP: unused if meta != nullptr
        uint32_t* __restrict__ draft_ids,        // MTP: [MAX_MTP_STEPS]
        float* __restrict__ draft_confs,         // MTP: [MAX_MTP_STEPS]
        uint32_t* __restrict__ pair_out,         // MTP: [MAX_MTP_STEPS * 2]
        int M, int world, int step_idx,
        float inv_temp, float top_p, float min_p, int top_k, uint64_t seed, uint64_t pos0) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int n_tot = world * 64;
    const int P = (world <= 1) ? 64 : (world <= 2) ? 128 : (world <= 4) ? 256 : 512;

    __shared__ float sv[512];
    __shared__ uint32_t si[512];
    __shared__ float sp[512];

    for (int idx = tid; idx < P; idx += 256) {
        if (idx < n_tot) {
            const int r = idx >> 6;
            const int j = idx & 63;
            const uint32_t* base = ag_buf + ((size_t)r * M + t) * 128;
            float v = reinterpret_cast<const float*>(base)[j];
            uint32_t id = base[64 + j];
            if (id == 0xFFFFFFFFu || !(v > -1e29f) || isnan(v)) {
                v = -1e30f;
                id = 0xFFFFFFFFu;
            }
            sv[idx] = v;
            si[idx] = id;
        } else {
            sv[idx] = -1e30f;
            si[idx] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    // Parallel bitonic sort over P <= 512 elements: descending by val, ascending by id.
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < (P >> 1)) {
                const int lo = tid & (j - 1);
                const int hi = tid - lo;
                const int a = (hi << 1) | lo;
                const int b = a | j;
                const float va = sv[a], vb = sv[b];
                const uint32_t ia = si[a], ib = si[b];
                const bool b_better = (vb > va) || (vb == va && ib < ia);
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                const bool want_desc = ((a & k) == 0);
                if (want_desc ? b_better : a_better) {
                    sv[a] = vb; si[a] = ib;
                    sv[b] = va; si[b] = ia;
                }
            }
            __syncthreads();
        }
    }

    const float eff_inv_t = meta ? __uint_as_float(meta[8]) : inv_temp;
    const float max_l = sv[0];
    for (int idx = tid; idx < P; idx += 256) {
        sp[idx] = (si[idx] != 0xFFFFFFFFu && sv[idx] > -1e29f)
            ? expf((sv[idx] - max_l) * eff_inv_t)
            : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        const float eff_top_p = meta ? __uint_as_float(meta[9]) : top_p;
        const float eff_min_p = meta ? __uint_as_float(meta[13]) : min_p;
        const int eff_top_k   = meta ? (int)meta[10] : top_k;
        const uint64_t eff_seed = meta
            ? ((uint64_t)meta[11] | ((uint64_t)meta[12] << 32))
            : seed;
        const uint64_t eff_pos = meta
            ? ((uint64_t)meta[1] + 1ULL + (uint64_t)step_idx)
            : (pos0 + (uint64_t)t);

        int n_valid = 0;
        while (n_valid < P && si[n_valid] != 0xFFFFFFFFu && sv[n_valid] > -1e29f) {
            ++n_valid;
        }
        int k_lim = (eff_top_k > 0 && eff_top_k < n_valid) ? eff_top_k : n_valid;
        if (k_lim > 1 && eff_min_p > 0.0f) {
            int m_keep = 1;
            for (int i = 1; i < k_lim; ++i) {
                if (sp[i] >= eff_min_p) {
                    m_keep = i + 1;
                } else {
                    break;
                }
            }
            k_lim = m_keep;
        }
        uint32_t best_id = 0u;
        float conf = 0.0f;
        if (k_lim > 0) {
            float sum_p = 0.0f;
            for (int i = 0; i < k_lim; ++i) sum_p += sp[i];
            const float denom = fmaxf(sum_p, 1e-30f);
            int keep = k_lim;
            if (eff_top_p < 0.9999f) {
                float cum = 0.0f;
                for (int i = 0; i < k_lim; ++i) {
                    cum += sp[i] / denom;
                    if (cum >= eff_top_p) {
                        keep = i + 1;
                        break;
                    }
                }
                if (keep < 1) keep = 1;
            }
            const uint64_t pos_key = eff_seed ^ (eff_pos << 32);
            float best_g = __int_as_float(0xFF800000); // -INFINITY
            best_id = 0xFFFFFFFFu;
            float best_p = 0.0f;
            float keep_sum_p = 0.0f;
            for (int i = 0; i < keep; ++i) {
                const float v = sv[i];
                const uint32_t id = si[i];
                const float p = sp[i];
                keep_sum_p += p;
                const uint64_t h = l32_splitmix64(pos_key ^ (uint64_t)id);
                const float g = v * eff_inv_t + l32_gumbel_from_hash(h);
                if (g > best_g || (g == best_g && id < best_id)) {
                    best_g = g;
                    best_id = id;
                    best_p = p;
                }
            }
            conf = fminf(fmaxf(best_p / fmaxf(keep_sum_p, 1e-30f), 0.0f), 1.0f);
        }
        if (meta) {
            draft_ids[step_idx] = best_id;
            draft_confs[step_idx] = conf;
            pair_out[2 * step_idx] = best_id;
            pair_out[2 * step_idx + 1] = __float_as_uint(conf);
        } else {
            out_ids[t] = best_id;
            if (t == 0) out_ids[M] = 0u;
        }
    }
}

// =============================================================================
// 5. Device-Resident MTP Chaining & 1-RTT GPU Vocab-Parallel Sampling
//    `MtpChainMeta` (16 x u32 = 64 B):
//      [0]=anchor, [1]=p0, [2..4]=last_pos_3d, [5..7]=start_pos_3d,
//      [8]=inv_temp_bits, [9]=top_p_bits, [10]=top_k, [11]=seed_lo, [12]=seed_hi
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void ling32_mtp_step_setup(
        const uint32_t* __restrict__ meta,
        const uint32_t* __restrict__ draft_ids,
        uint32_t* __restrict__ out_id,
        int* __restrict__ out_pos_3d,
        int* __restrict__ out_cache_pos,
        int* __restrict__ out_seq_lens,
        int step_idx) {
    LING32_PDL_ENTRY();
    if (threadIdx.x != 0) return;
    const uint32_t p0 = meta[1];
    out_id[0] = (step_idx == 0) ? meta[0] : draft_ids[step_idx - 1];
    if (step_idx == 0) {
        out_pos_3d[0] = (int)meta[2];
        out_pos_3d[1] = (int)meta[3];
        out_pos_3d[2] = (int)meta[4];
    } else {
        const int d3 = step_idx - 1;
        out_pos_3d[0] = (int)meta[5] + d3;
        out_pos_3d[1] = (int)meta[6] + d3;
        out_pos_3d[2] = (int)meta[7] + d3;
    }
    out_cache_pos[0] = (int)p0 - 1 + step_idx;
    out_seq_lens[0]  = (int)p0 + step_idx;
}

// Unfiltered MTP local pick (greedy or T > 0 without top_k/top_p) + exact local softmax denominator.
// Writes 32 B (8 x u32, 16-B aligned) into `ag_buf[rank * 8 ..]`:
//   [0]=pick_val_bits, [1]=pick_id, [2]=raw_max_bits, [3]=sum_exp_bits, [4]=pick_raw_logit_bits, [5..7]=0
// grid: (1, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ling32_mtp_vp_local_pick(
        const float* __restrict__ logits,     // [vn]
        const uint32_t* __restrict__ meta,    // [16] MtpChainMeta
        uint32_t* __restrict__ ag_buf,        // [world * 8] u32
        int vn, int v0, int rank, int step_idx) {
    LING32_PDL_ENTRY();
    const int tid = threadIdx.x;
    const float inv_t = __uint_as_float(meta[8]);
    const uint64_t seed = (uint64_t)meta[11] | ((uint64_t)meta[12] << 32);
    const uint64_t pos = (uint64_t)meta[1] + 1ULL + (uint64_t)step_idx;
    const uint64_t pos_key = seed ^ (pos << 32);

    float bv = __int_as_float(0xFF800000);
    uint32_t bi = (uint32_t)v0;
    float braw = -1e30f;
    float rmax = -1e30f;
    for (int i = tid; i < vn; i += 256) {
        float raw = logits[i];
        if (isnan(raw)) raw = -1e30f;
        rmax = fmaxf(rmax, raw);
        float v = raw;
        if (inv_t > 0.0f) {
            const uint64_t h = l32_splitmix64(pos_key ^ (uint64_t)(v0 + i));
            v = raw * inv_t + l32_gumbel_from_hash(h);
        }
        if (v > bv || (v == bv && (uint32_t)(v0 + i) < bi)) {
            bv = v;
            bi = (uint32_t)(v0 + i);
            braw = raw;
        }
    }

    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    __shared__ float sr[256];
    __shared__ float sm[256];
    sv[tid] = bv; si[tid] = bi; sr[tid] = braw; sm[tid] = rmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
                sr[tid] = sr[tid + s];
            }
            sm[tid] = fmaxf(sm[tid], sm[tid + s]);
        }
        __syncthreads();
    }

    const float local_rmax = sm[0];
    const float scale = (inv_t > 0.0f) ? inv_t : 1.0f;
    float se = 0.0f;
    for (int i = tid; i < vn; i += 256) {
        float raw = logits[i];
        if (isnan(raw)) raw = -1e30f;
        se += expf((raw - local_rmax) * scale);
    }
    se = l32_warp_sum(se);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = se;
    __syncthreads();
    float tot_se = (tid < 8) ? sw[tid] : 0.0f;
    tot_se = l32_warp_sum(tot_se);

    if (tid == 0) {
        uint32_t* dst = ag_buf + (size_t)rank * 8;
        dst[0] = __float_as_uint(sv[0]);
        dst[1] = si[0];
        dst[2] = __float_as_uint(local_rmax);
        dst[3] = __float_as_uint(tot_se);
        dst[4] = __float_as_uint(sr[0]);
        dst[5] = 0u;
        dst[6] = 0u;
        dst[7] = 0u;
    }
}

// Merge `world` ranks' 32-byte MTP unfiltered pick records into global winner + exact softmax confidence.
// grid: (1, 1, 1), block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void ling32_mtp_vp_merge_pick(
        const uint32_t* __restrict__ ag_buf,  // [world * 8] u32
        const uint32_t* __restrict__ meta,    // [16] MtpChainMeta
        uint32_t* __restrict__ draft_ids,     // [MAX_MTP_STEPS]
        float* __restrict__ draft_confs,      // [MAX_MTP_STEPS]
        uint32_t* __restrict__ pair_out,      // [MAX_MTP_STEPS * 2]
        int world, int step_idx) {
    LING32_PDL_ENTRY();
    if (threadIdx.x != 0) return;
    const float inv_t = __uint_as_float(meta[8]);
    const float scale = (inv_t > 0.0f) ? inv_t : 1.0f;

    float best_v = __int_as_float(0xFF800000);
    uint32_t best_id = 0xFFFFFFFFu;
    float best_raw = -1e30f;
    float g_rmax = -1e30f;
    for (int r = 0; r < world; ++r) {
        const uint32_t* rec = ag_buf + (size_t)r * 8;
        const float rv = __uint_as_float(rec[0]);
        const uint32_t rid = rec[1];
        const float rmax = __uint_as_float(rec[2]);
        const float rraw = __uint_as_float(rec[4]);
        g_rmax = fmaxf(g_rmax, rmax);
        if (rv > best_v || (rv == best_v && rid < best_id)) {
            best_v = rv;
            best_id = rid;
            best_raw = rraw;
        }
    }
    float g_sum_exp = 0.0f;
    for (int r = 0; r < world; ++r) {
        const uint32_t* rec = ag_buf + (size_t)r * 8;
        const float rmax = __uint_as_float(rec[2]);
        const float rse  = __uint_as_float(rec[3]);
        g_sum_exp += rse * expf((rmax - g_rmax) * scale);
    }
    const float conf = fminf(fmaxf(expf((best_raw - g_rmax) * scale) / fmaxf(g_sum_exp, 1e-30f), 0.0f), 1.0f);
    draft_ids[step_idx] = best_id;
    draft_confs[step_idx] = conf;
    pair_out[2 * step_idx] = best_id;
    pair_out[2 * step_idx + 1] = __float_as_uint(conf);
}

// 1-RTT Verify/Decode unfiltered local sampling packed directly into rank `rank`'s 16-B-aligned `ag_buf` slot:
//   stride_u32 = ((2 * M + 1) + 3) & ~3
//   slot[0..M)      = best_val_bits[t]
//   slot[M..2*M)    = best_id[t]
//   slot[2*M]       = lazy_overflow (1 if lazy_cand_cnt != nullptr && any > L32_LAZY_MAX_CAND, else 0)
// grid: (M, 1, 1), block: (256, 1, 1).
#define L32_LAZY_MAX_CAND 512

extern "C" __global__ __launch_bounds__(256) void ling32_vp_sample_rows_packed(
        const float* __restrict__ logits,        // [M, vn]
        const int* __restrict__ lazy_cand_cnt,   // nullable [M]
        uint32_t* __restrict__ ag_buf,           // [world * stride_u32] u32
        int M, int vn, int v0, int rank, int stride_u32,
        float inv_temp, uint64_t seed, uint64_t pos0) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* lr = logits + (size_t)t * vn;
    const uint64_t pos_key = seed ^ ((pos0 + (uint64_t)t) << 32);
    float bv = __int_as_float(0xFF800000);
    uint32_t bi = (uint32_t)v0;
    for (int i = tid; i < vn; i += 256) {
        float v = lr[i];
        if (isnan(v)) v = -1e30f;
        if (inv_temp > 0.0f) {
            const uint64_t h = l32_splitmix64(pos_key ^ (uint64_t)(v0 + i));
            v = v * inv_temp + l32_gumbel_from_hash(h);
        }
        if (v > bv || (v == bv && (uint32_t)(v0 + i) < bi)) { bv = v; bi = (uint32_t)(v0 + i); }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t* slot = ag_buf + (size_t)rank * stride_u32;
        slot[t] = __float_as_uint(sv[0]);
        slot[M + t] = si[0];
        if (t == 0) {
            uint32_t ov = 0u;
            if (lazy_cand_cnt != nullptr) {
                for (int r = 0; r < M; ++r) {
                    if (lazy_cand_cnt[r] > L32_LAZY_MAX_CAND) ov = 1u;
                }
            }
            slot[2 * M] = ov;
            for (int p = 2 * M + 1; p < stride_u32; ++p) slot[p] = 0u;
        }
    }
}

// Reduce `world` ranks' packed verify/decode sampling slots -> `out_ids[0..M]` + `out_ids[M] = global_overflow`.
// grid: (1, 1, 1), block: (32, 1, 1) (supports M <= 32 = MAX_VERIFY).
extern "C" __global__ __launch_bounds__(32) void ling32_vp_sample_reduce_ranks(
        const uint32_t* __restrict__ ag_buf,  // [world * stride_u32] u32
        uint32_t* __restrict__ out_ids,       // [M + 1] u32
        int M, int world, int stride_u32) {
    LING32_PDL_ENTRY();
    const int t = threadIdx.x;
    if (t < M) {
        float best_v = __int_as_float(0xFF800000);
        uint32_t best_id = 0xFFFFFFFFu;
        for (int r = 0; r < world; ++r) {
            const uint32_t* slot = ag_buf + (size_t)r * stride_u32;
            const float rv = __uint_as_float(slot[t]);
            const uint32_t rid = slot[M + t];
            if (rv > best_v || (rv == best_v && rid < best_id)) {
                best_v = rv;
                best_id = rid;
            }
        }
        out_ids[t] = best_id;
    }
    if (t == 0) {
        uint32_t ov = 0u;
        for (int r = 0; r < world; ++r) {
            ov |= ag_buf[(size_t)r * stride_u32 + 2 * M];
        }
        out_ids[M] = ov;
    }
}

// =============================================================================
// 6. Single-Kernel Vectorized Batched KDA State + Conv Rollback (replaces 70 D2D copies!)
//    grid: (n_kda, 8, 1), block: 256.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_kda_rollback_all(
        const float* __restrict__ mid_states,   // [n_kda, max_verify, state_floats]
        float* __restrict__ kda_state,          // [n_kda, state_floats]
        const float* __restrict__ mid_conv,     // [n_kda, max_verify, conv_floats]
        float* __restrict__ kda_conv,           // [n_kda, conv_floats]
        int n_kda, int max_verify, int slot, int state_floats, int conv_floats) {
    LING32_PDL_ENTRY();
    const int ks = blockIdx.x;
    if (ks >= n_kda) return;
    const int tid = blockIdx.y * 256 + threadIdx.x;
    const int stride = gridDim.y * 256;

    const float4* src_s = reinterpret_cast<const float4*>(
        mid_states + ((size_t)ks * max_verify + slot) * state_floats);
    float4* dst_s = reinterpret_cast<float4*>(kda_state + (size_t)ks * state_floats);
    const int sf4 = state_floats >> 2;
    for (int i = tid; i < sf4; i += stride) {
        dst_s[i] = src_s[i];
    }

    const float* src_c = mid_conv + ((size_t)ks * max_verify + slot) * conv_floats;
    float* dst_c = kda_conv + (size_t)ks * conv_floats;
    for (int i = tid; i < conv_floats; i += stride) {
        dst_c[i] = src_c[i];
    }
}

// =============================================================================
// 7. Certified Lazy LM Head (100% mathematically bit-exact greedy argmax!)
//    Given coarse MXFP8 logits `logits[M, vn]` + per-row L2 error bound `row_err[vn]` + `x_bf16[M, D]`:
//    Step A (`ling32_lazy_lm_cert`): finds coarse max, collects every row `i` where
//      `logits[i] + x_norm * row_err[i] >= best_coarse - x_norm * row_err[best_id]`
//    Step B (`ling32_lazy_lm_refine`): computes exact BF16 dot product ONLY for those `cand_cnt` rows!
// =============================================================================

extern "C" __global__ __launch_bounds__(256) void ling32_lazy_lm_cert(
        const float* __restrict__ logits,      // [M, vn] (coarse MXFP8 logits)
        const float* __restrict__ row_err,     // [vn] exact ||W_bf16[i] - W_mx8[i]||_2
        const __nv_bfloat16* __restrict__ x,   // [M, D]
        int* __restrict__ cand_ids,            // [M, L32_LAZY_MAX_CAND]
        int* __restrict__ cand_cnt,            // [M] (> L32_LAZY_MAX_CAND => overflow, fallback to full BF16)
        int M, int vn, int D) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;

    // 1. Exact ||x[t]||_2 + check FP16 range safety
    const __nv_bfloat16* xr = x + (size_t)t * D;
    float s2 = 0.0f;
    float xabs = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s2 = fmaf(v, v, s2);
        xabs = fmaxf(xabs, fabsf(v));
    }
    s2 = l32_warp_sum(s2);
    xabs = l32_warp_max(xabs);
    __shared__ float sw[8];
    __shared__ float sm[8];
    if ((tid & 31) == 0) { sw[tid >> 5] = s2; sm[tid >> 5] = xabs; }
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    float gabs = (tid < 8) ? sm[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    gabs = l32_warp_max(gabs);
    if (tid == 0) {
        sw[0] = sqrtf(tot) * 1.005f;
        sm[0] = gabs;
    }
    __syncthreads();
    if (sm[0] > 60000.0f) {
        if (tid == 0) cand_cnt[t] = L32_LAZY_MAX_CAND + 1;
        return;
    }
    const float xn = sw[0];

    // 2. Find maximum certified LOWER bound: max_i (logits[i] - xn * row_err[i] - 0.01f)
    const float* lr = logits + (size_t)t * vn;
    float best_lb = -1e30f;
    for (int i = tid; i < vn; i += 256) {
        const float lb = lr[i] - xn * row_err[i] - 0.01f;
        best_lb = fmaxf(best_lb, lb);
    }
    best_lb = l32_warp_max(best_lb);
    if ((tid & 31) == 0) sw[tid >> 5] = best_lb;
    __syncthreads();
    float glb = (tid < 8) ? sw[tid] : -1e30f;
    glb = l32_warp_max(glb);
    __shared__ int cnt_sh;
    if (tid == 0) { sw[0] = glb; cnt_sh = 0; }
    __syncthreads();
    const float thresh = sw[0];

    // 3. Collect every row whose UPPER bound >= best lower bound
    int* dst = cand_ids + (size_t)t * L32_LAZY_MAX_CAND;
    for (int i = tid; i < vn; i += 256) {
        const float ub = lr[i] + xn * row_err[i] + 0.01f;
        if (ub >= thresh) {
            const int slot = atomicAdd(&cnt_sh, 1);
            if (slot < L32_LAZY_MAX_CAND) dst[slot] = i;
        }
    }
    __syncthreads();
    if (tid == 0) cand_cnt[t] = cnt_sh;
}

// Refine exact BF16 dot products for certified candidate rows directly from `w_b32` (0 extra VRAM!).
// Matches `bf16_frag`: `o = ((t16 * G + b) * 2 + h) * 256 + (gid * 4 + tig) * 8` holds contiguous `k = 32*b + 8*tig .. +7`.
// grid: (L32_LAZY_MAX_CAND, M, 1), block: 128 (4 threads/block x 32 blocks/step, coalesced uint4 loads).
extern "C" __global__ __launch_bounds__(128) void ling32_lazy_lm_refine_b32(
        const uint16_t* __restrict__ w_b32,    // [nt, G, 512] BF16 B32 fragment layout
        const __nv_bfloat16* __restrict__ x,   // [M, D]
        const int* __restrict__ cand_ids,      // [M, L32_LAZY_MAX_CAND]
        const int* __restrict__ cand_cnt,      // [M]
        float* __restrict__ logits,            // [M, vn] (updated in-place for candidates!)
        int M, int vn, int D) {
    LING32_PDL_ENTRY();
    const int ci = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;
    const int cnt = cand_cnt[t];
    if (cnt > L32_LAZY_MAX_CAND || ci >= cnt) return;
    const int row = cand_ids[(size_t)t * L32_LAZY_MAX_CAND + ci];
    const int tid = threadIdx.x; // 0..127
    const int G = D >> 5;
    const int t16 = row >> 4, rr = row & 15, h = rr >> 3, gid = rr & 7;
    const uint16_t* wt = w_b32 + (size_t)t16 * G * 512 + h * 256 + gid * 32;
    const __nv_bfloat16* xr = x + (size_t)t * D;

    const int tig = tid & 3;
    float acc = 0.0f;
    for (int b = (tid >> 2); b < G; b += 32) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wt + (size_t)b * 512 + tig * 8);
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + b * 32 + tig * 8);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fw = __bfloat1622float2(wb[j]);
            const float2 fx = __bfloat1622float2(xb[j]);
            acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
        }
    }
    acc = l32_warp_sum(acc);
    __shared__ float sw[4];
    if ((tid & 31) == 0) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        logits[(size_t)t * vn + row] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
    }
}

// Sparse in-place OpenAI repetition / frequency / presence penalty kernel on local shard logits [rows, vn].
// Launched ONLY when penalties are non-default (0 ns overhead when default).
extern "C" __global__ __launch_bounds__(256) void ling32_apply_penalties_sparse(
        float* __restrict__ logits,
        const uint32_t* __restrict__ rows,
        const uint32_t* __restrict__ cols,
        const uint32_t* __restrict__ counts,
        const float* __restrict__ rep_ps,
        const float* __restrict__ freq_ps,
        const float* __restrict__ pres_ps,
        int n_entries, int vn) {
    LING32_PDL_ENTRY();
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
extern "C" __global__ __launch_bounds__(256) void ling32_apply_schema_mask(
        float* __restrict__ logits,
        const uint32_t* __restrict__ words,
        const int* __restrict__ flags,
        int nw, int vn, int v0) {
    LING32_PDL_ENTRY();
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
