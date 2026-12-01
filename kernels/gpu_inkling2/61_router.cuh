// gpu_inkling2/61_router.cuh: the Inkling-2 MoE router (AGENTS §7: fp32 router).
//   logits = x @ W^T in fp32 from the stored bf16 gate weight and the fp32 MoE input x;
//   score = sigmoid(logit); selection = top-8 of (score + correction bias), ties -> lower expert id;
//   weight = score / (sum of the 8 selected scores + 1e-20) * route_scale (scores UN-biased).
// Batch invariance: every token's logits / picks depend only on its own x row (fixed per-lane k order, fixed
// butterfly reduction), so row 0 of an M-row launch is bit-identical to an M = 1 launch.

// ------------------------------------------------------------------------------------------------
// ink2_router_logits — grid (E/wpb, ceil(M/tpb)), block 32*wpb (warp = one expert). Decode: wpb 8 (16 CTAs; measured
//   faster than wpb 4 at M = 1..16); prefill: wpb 16 (each CTA re-reads its token rows for 16 experts, so the
//   fp32 activations cross L2 8 times instead of 32). The per-token arithmetic does not depend on wpb. K == 2304 (NW = 9 uint4 of bf16 per lane held in registers for the whole token loop).
//   Each token's chain is one fixed sequence (a lane's 72 k in order, then the xor butterfly), so the logits do not
//   depend on M, tpb or wpb.
//   X [M][K] fp32 -> logits [M][E] fp32; the blockIdx.x == 0 CTAs also write Xh [M][K] = f16(X) (the expert GEMMs'
//   A operand).
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float ik2m_router_dot(const uint4 (&w)[9], const float* __restrict__ xr, int lane) {
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int k = (i * 32 + lane) * 8;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xr + k));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + k + 4));
        const uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], acc);
            acc = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return acc;
}
// S4: four tokens' chains interleaved (four independent accumulators, each the exact ik2m_router_dot sequence):
// the one-token loop was latency bound (a 72-deep FMA chain + butterfly per token, 0.72 ms per 2,048-row visit).
__device__ __forceinline__ void ik2m_router_dot4(const uint4 (&w)[9], const float* __restrict__ xr, int K, int lane, float (&out)[4]) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int i = 0; i < 9; ++i) {
        const int k = (i * 32 + lane) * 8;
        const uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xr + (size_t)u * K + k));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + (size_t)u * K + k + 4));
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[u] = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], acc[u]);
                acc[u] = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], acc[u]);
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float a = acc[u];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        out[u] = a;
    }
}
extern "C" __global__ __launch_bounds__(256) void ink2_router_logits(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, float* __restrict__ logits,
        __half* __restrict__ Xh, int M, int E, int tpb) {
    INK2_PDL_ENTRY();
    constexpr int K = 2304, NW = K / 256;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * tpb, t1 = min(M, t0 + tpb);
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < (t1 - t0) * (K / 2); i += blockDim.x) {
            const int t = t0 + i / (K / 2), k = 2 * (i % (K / 2));
            const float2 v = *reinterpret_cast<const float2*>(&X[(size_t)t * K + k]);
            *reinterpret_cast<__half2*>(&Xh[(size_t)t * K + k]) = __floats2half2_rn(v.x, v.y);
        }
    }
    const int e = blockIdx.x * (blockDim.x >> 5) + warp;
    if (e >= E) return;
    uint4 w[NW];
    #pragma unroll
    for (int i = 0; i < NW; ++i) w[i] = __ldg(reinterpret_cast<const uint4*>(Wr + (size_t)e * K + (i * 32 + lane) * 8));
    int t = t0;
    for (; t + 4 <= t1; t += 4) {
        float a4[4];
        ik2m_router_dot4(w, X + (size_t)t * K, K, lane, a4);
        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) logits[(size_t)(t + u) * E + e] = a4[u];
        }
    }
    for (; t < t1; ++t) {
        const float a = ik2m_router_dot(w, X + (size_t)t * K, lane);
        if (lane == 0) logits[(size_t)t * E + e] = a;
    }
}

// Shared top-8 weight normalization + optional AdaMoE / Item-6 tail-skip pruning.
// Keeps ranks 0..5 always; drops tail ranks kk in 5..8 iff ps[kk] <= tail_skip * sum (and composes cleanly
// with adamoe_mass < 0.9999). Packs kept experts in ascending expert-ID order in [0..nkept) and writes
// (-1, 0.f) sentinels in [nkept..8). 100% 0-ULP bit-identical when tail_skip <= 0.f && adamoe_mass >= 0.9999f.
__device__ __forceinline__ void ik2m_router_select_weights(
        const int (&pick)[8], const float (&ps)[8], int lane,
        float rscale, float adamoe_mass, float tail_skip,
        int &myid, float &myw, int &myrank) {
    constexpr int TOPK = 8;
    float sum = 0.f;
    #pragma unroll
    for (int kk = 0; kk < TOPK; ++kk) sum += ps[kk];
    float sum_k = sum;
    unsigned keep_mask = 0xFFu;
    if (adamoe_mass < 0.9999f) {
        int k_keep = TOPK;
        float cum = 0.f;
        const float tgt = adamoe_mass * sum;
        #pragma unroll
        for (int kk = 0; kk < TOPK; ++kk) {
            cum += ps[kk];
            if (kk + 1 >= 4 && cum >= tgt) { k_keep = kk + 1; sum_k = cum; break; }
        }
        keep_mask = (1u << k_keep) - 1u;
    }
    if (tail_skip > 0.f) {
        const float cut = tail_skip * sum;
        unsigned m = keep_mask;
        float sk = 0.f;
        #pragma unroll
        for (int kk = 0; kk < TOPK; ++kk) {
            if (kk >= 5 && ((m >> kk) & 1u) && ps[kk] <= cut) m &= ~(1u << kk);
            if ((m >> kk) & 1u) sk += ps[kk];
        }
        keep_mask = m;
        sum_k = sk;
    }
    myid = -1;
    myw = 0.f;
    if (lane < TOPK) {
        const bool kept = ((keep_mask >> lane) & 1u) != 0u;
        if (kept) {
            #pragma unroll
            for (int kk = 0; kk < TOPK; ++kk) if (kk == lane) {
                myid = pick[kk];
                myw = ps[kk] / (sum_k + 1e-20f) * rscale;
            }
            int rank = 0;
            #pragma unroll
            for (int kk = 0; kk < TOPK; ++kk) {
                if (((keep_mask >> kk) & 1u) && pick[kk] < myid) ++rank;
            }
            myrank = rank;
        } else {
            const int nkept = __popc(keep_mask);
            const unsigned dropped_below = (~keep_mask) & ((1u << lane) - 1u);
            myrank = nkept + __popc(dropped_below);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// ink2_router_topk — grid ceil(M/16), block 512 (16 warps, warp = one token). E == 128, top-8.
//   ids / wts [M][8]: the kept picks in ASCENDING EXPERT ID order (the fixed combine order) with their final weights,
//   followed by (-1, 0.f) sentinels if tail_skip > 0 drops any of ranks 6..8.
//   build_slots != 0 (decode, gridDim.x == 1, M <= 16): also the union-of-experts slot map — esel = number of
//   distinct experts, idxmap[slot] = expert (ascending), rowidx[t][k] = slot(ids[t][k]) * M + t (or -1 if pruned).
//   Prefill builds rowidx in ink2_moe_pf_route.
// ------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512) void ink2_router_topk(
        const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
        int* __restrict__ rowidx, int* __restrict__ idxmap, int* __restrict__ esel, int M, float rscale, int build_slots,
        float tail_skip) {
    INK2_PDL_ENTRY();
    constexpr int E = 128, TOPK = 8, PER = E / 32;
    __shared__ int s_present[E], s_slot[E];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.x * 16 + warp;
    const bool live = t < M;
    int myid = -1, myrank = 0;
    if (build_slots && threadIdx.x < E) s_present[threadIdx.x] = 0;
    if (live) {
        float sc[PER], bs[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            const float s = 1.0f / (1.0f + expf(-logits[(size_t)t * E + e]));
            sc[j] = s;
            bs[j] = s + bias[e];
        }
        int pick[TOPK];
        float ps[TOPK];
        #pragma unroll
        for (int kk = 0; kk < TOPK; ++kk) {
            float bv = -INFINITY, sv = 0.f;
            int bi = E;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int e = lane + 32 * j;
                if (bs[j] > bv || (bs[j] == bv && e < bi)) { bv = bs[j]; bi = e; sv = sc[j]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const float os = __shfl_xor_sync(0xffffffffu, sv, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; sv = os; }
            }
            pick[kk] = bi;
            ps[kk] = sv;
            #pragma unroll
            for (int j = 0; j < PER; ++j) if (lane + 32 * j == bi) bs[j] = -INFINITY;
        }
        float myw = 0.f;
        ik2m_router_select_weights(pick, ps, lane, rscale, 1.0f, tail_skip, myid, myw, myrank);
        if (lane < TOPK) {
            ids[(size_t)t * TOPK + myrank] = myid;
            wts[(size_t)t * TOPK + myrank] = myw;
        }
    }
    if (!build_slots) return;
    __syncthreads();
    if (live && lane < TOPK && myid >= 0) s_present[myid] = 1;
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int e = 0; e < E; ++e) if (s_present[e]) { s_slot[e] = n; idxmap[n] = e; ++n; }
        *esel = n;
    }
    __syncthreads();
    if (live && lane < TOPK) rowidx[(size_t)t * TOPK + myrank] = (myid >= 0) ? (s_slot[myid] * M + t) : -1;
}

// =============================================================================
// Inkling-2-Small MoE router (K = 4608, E = 384, top-8, optional EP [e0, e0 + e_local) slot filtering).
// Mini's ink2_router_logits / ink2_router_topk above stay 100% untouched.
// =============================================================================
__device__ __forceinline__ float ik2m_router_dot_k4608(const uint4 (&w)[18], const float* __restrict__ xr, int lane) {
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
        const int k = (i * 32 + lane) * 8;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xr + k));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + k + 4));
        const uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], acc);
            acc = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return acc;
}
__device__ __forceinline__ void ik2m_router_dot4_k4608(const uint4 (&w)[18], const float* __restrict__ xr, int K, int lane, float (&out)[4]) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
        const int k = (i * 32 + lane) * 8;
        const uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xr + (size_t)u * K + k));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + (size_t)u * K + k + 4));
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[u] = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], acc[u]);
                acc[u] = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], acc[u]);
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float a = acc[u];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        out[u] = a;
    }
}
// grid (ceil(E/wpb), ceil(M/tpb)), block 32*wpb (wpb <= 8 -> block <= 256 -> zero spills with w[18]).
extern "C" __global__ __launch_bounds__(256) void ink2_router_logits_k4608(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, float* __restrict__ logits,
        __half* __restrict__ Xh, int M, int E, int tpb) {
    INK2_PDL_ENTRY();
    constexpr int K = 4608, NW = K / 256;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * tpb, t1 = min(M, t0 + tpb);
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < (t1 - t0) * (K / 2); i += blockDim.x) {
            const int t = t0 + i / (K / 2), k = 2 * (i % (K / 2));
            const float2 v = *reinterpret_cast<const float2*>(&X[(size_t)t * K + k]);
            *reinterpret_cast<__half2*>(&Xh[(size_t)t * K + k]) = __floats2half2_rn(v.x, v.y);
        }
    }
    const int e = blockIdx.x * (blockDim.x >> 5) + warp;
    if (e >= E) return;
    uint4 w[NW];
    #pragma unroll
    for (int i = 0; i < NW; ++i) w[i] = __ldg(reinterpret_cast<const uint4*>(Wr + (size_t)e * K + (i * 32 + lane) * 8));
    int t = t0;
    for (; t + 4 <= t1; t += 4) {
        float a4[4];
        ik2m_router_dot4_k4608(w, X + (size_t)t * K, K, lane, a4);
        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) logits[(size_t)(t + u) * E + e] = a4[u];
        }
    }
    for (; t < t1; ++t) {
        const float a = ik2m_router_dot_k4608(w, X + (size_t)t * K, lane);
        if (lane == 0) logits[(size_t)t * E + e] = a;
    }
}

// E == 384, top-8. Computes identical global (ids, wts) on every rank. When build_slots != 0 (M <= 16),
// filters the active expert union to this rank's owned range [e0, e0 + e_local):
//   idxmap[slot] = local expert index (e - e0 in 0..e_local), esel = count of owned active experts,
//   rowidx[t][rank] = (owned ? slot * M + t : -1).
extern "C" __global__ __launch_bounds__(512) void ink2_router_topk_e384(
        const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
        int* __restrict__ rowidx, int* __restrict__ idxmap, int* __restrict__ esel, int M, float rscale, int build_slots,
        int e0, int e_local, float adamoe_mass, float tail_skip) {
    INK2_PDL_ENTRY();
    constexpr int E = 384, TOPK = 8, PER = E / 32;
    __shared__ int s_present[E], s_slot[E];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.x * 16 + warp;
    const bool live = t < M;
    int myid = -1, myrank = 0;
    if (build_slots && threadIdx.x < e_local) s_present[threadIdx.x] = 0;
    if (live) {
        float sc[PER], bs[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            const float s = 1.0f / (1.0f + expf(-logits[(size_t)t * E + e]));
            sc[j] = s;
            bs[j] = s + bias[e];
        }
        int pick[TOPK];
        float ps[TOPK];
        #pragma unroll
        for (int kk = 0; kk < TOPK; ++kk) {
            float bv = -INFINITY, sv = 0.f;
            int bi = E;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int e = lane + 32 * j;
                if (bs[j] > bv || (bs[j] == bv && e < bi)) { bv = bs[j]; bi = e; sv = sc[j]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const float os = __shfl_xor_sync(0xffffffffu, sv, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; sv = os; }
            }
            pick[kk] = bi;
            ps[kk] = sv;
            #pragma unroll
            for (int j = 0; j < PER; ++j) if (lane + 32 * j == bi) bs[j] = -INFINITY;
        }
        float myw = 0.f;
        ik2m_router_select_weights(pick, ps, lane, rscale, adamoe_mass, tail_skip, myid, myw, myrank);
        if (lane < TOPK) {
            ids[(size_t)t * TOPK + myrank] = myid;
            wts[(size_t)t * TOPK + myrank] = myw;
        }
    }
    if (!build_slots) return;
    __syncthreads();
    const int le = myid - e0;
    const bool mine = live && lane < TOPK && myid >= 0 && le >= 0 && le < e_local;
    if (mine) s_present[le] = 1;
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int e = 0; e < e_local; ++e) if (s_present[e]) { s_slot[e] = n; idxmap[n] = e; ++n; }
        *esel = n;
    }
    __syncthreads();
    if (live && lane < TOPK) {
        rowidx[(size_t)t * TOPK + myrank] = mine ? (s_slot[le] * M + t) : -1;
    }
}

// Streaming 3-way weight prefetch helper for Mini router (K = 2304, NW = 9 = 3 x 3, E = 128).
// Keeps exact per-lane k order (0..8) and butterfly reduction (0-ULP bit-identical to ik2m_router_dot),
// while cutting register usage from 130 -> ~68 regs and using L2::evict_first on Wr!
template <int MT>
__device__ __forceinline__ void ik2m_router_e128_accum(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, float* __restrict__ logits,
        int M, int e, int lane) {
    constexpr int K = 2304, NW = K / 256, E = 128; // NW = 9 = 3 x 3
    float acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    const uint16_t* wr_e = Wr + (size_t)e * K;
    #pragma unroll 1
    for (int i0 = 0; i0 < NW; i0 += 3) {
        uint4 wv[3];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int k = ((i0 + u) * 32 + lane) * 8;
            wv[u] = ik2m_ldw4(wr_e + k);
        }
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int k = ((i0 + u) * 32 + lane) * 8;
            const uint32_t ww[4] = {wv[u].x, wv[u].y, wv[u].z, wv[u].w};
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < M) {
                    const float* xr = X + (size_t)t * K + k;
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(xr));
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + 4));
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float a = acc[t];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], a);
                        a = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], a);
                    }
                    acc[t] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < M) {
            float a = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) logits[(size_t)t * E + e] = a;
        }
    }
}

// =============================================================================
// Single-launch fused router (logits + distributed Xh + warp top-8 + slot table) for decode/verify M <= 16.
// Supports block = 64..256 (e.g. 64 CTAs x 2 warps = full 48-SM saturation on Mini E=128!), eliminates
// the blockIdx.x == 0 Xh straggler, cuts regs 130 -> ~68, and stays 0-ULP bit-identical!
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ink2_router_fused(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, const float* __restrict__ bias,
        float* __restrict__ logits, __half* __restrict__ Xh,
        int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ rowidx,
        int* __restrict__ idxmap, int* __restrict__ esel, int* __restrict__ done_cnt,
        int M, float rscale, float tail_skip) {
    INK2_PDL_ENTRY();
    constexpr int K = 2304, E = 128, TOPK = 8, PER = E / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int w_per_cta = blockDim.x >> 5;
    // Distribute X -> Xh f16 conversion across ALL CTAs (zero blockIdx.x == 0 straggler!)
    const int total_pairs = M * (K / 2);
    const int g_stride = (int)gridDim.x * (int)blockDim.x;
    for (int i = (int)blockIdx.x * (int)blockDim.x + tid; i < total_pairs; i += g_stride) {
        const int t = i / (K / 2), k = 2 * (i % (K / 2));
        const float2 v = *reinterpret_cast<const float2*>(&X[(size_t)t * K + k]);
        *reinterpret_cast<__half2*>(&Xh[(size_t)t * K + k]) = __floats2half2_rn(v.x, v.y);
    }
    const int e = (int)blockIdx.x * w_per_cta + warp;
    if (e < E) {
        if (M == 1) ik2m_router_e128_accum<1>(X, Wr, logits, M, e, lane);
        else if (M <= 4) ik2m_router_e128_accum<4>(X, Wr, logits, M, e, lane);
        else if (M <= 8) ik2m_router_e128_accum<8>(X, Wr, logits, M, e, lane);
        else ik2m_router_e128_accum<16>(X, Wr, logits, M, e, lane);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        const int old = atomicAdd(done_cnt, 1);
        s_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (s_last) *done_cnt = 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ int s_present[E], s_slot[E];
    __shared__ int s_ids[16 * TOPK];
    for (int i = tid; i < E; i += blockDim.x) s_present[i] = 0;
    __syncthreads();

    #pragma unroll 1
    for (int t = warp; t < M; t += w_per_cta) {
        float sc[PER], bs[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int ex = lane + 32 * j;
            const float lg = __ldcg(&logits[(size_t)t * E + ex]);
            const float s = 1.0f / (1.0f + expf(-lg));
            sc[j] = s;
            bs[j] = s + bias[ex];
        }
        int pick[TOPK];
        float ps[TOPK];
        #pragma unroll 1
        for (int kk = 0; kk < TOPK; ++kk) {
            float bv = -INFINITY, sv = 0.f;
            int bi = E;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int ex = lane + 32 * j;
                if (bs[j] > bv || (bs[j] == bv && ex < bi)) { bv = bs[j]; bi = ex; sv = sc[j]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const float os = __shfl_xor_sync(0xffffffffu, sv, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; sv = os; }
            }
            pick[kk] = bi;
            ps[kk] = sv;
            #pragma unroll
            for (int j = 0; j < PER; ++j) if (lane + 32 * j == bi) bs[j] = -INFINITY;
        }
        int myid = -1, myrank = 0;
        float myw = 0.f;
        ik2m_router_select_weights(pick, ps, lane, rscale, 1.0f, tail_skip, myid, myw, myrank);
        if (lane < TOPK) {
            const int p = t * TOPK + myrank;
            ids[p] = myid;
            wts[p] = myw;
            s_ids[p] = myid;
            if (myid >= 0) s_present[myid] = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int ex = 0; ex < E; ++ex) if (s_present[ex]) { s_slot[ex] = n; idxmap[n] = ex; ++n; }
        *esel = n;
    }
    __syncthreads();
    const int R = M * TOPK;
    for (int p = tid; p < R; p += blockDim.x) {
        const int ex = s_ids[p];
        const int t = p / TOPK;
        rowidx[p] = (ex >= 0) ? (s_slot[ex] * M + t) : -1;
    }
}

template <int MT>
__device__ __forceinline__ void ik2m_router_e384_accum(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, float* __restrict__ logits,
        int M, int e, int lane) {
    constexpr int K = 4608, NW = K / 256, E = 384; // NW = 18 = 6 x 3
    float acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    const uint16_t* wr_e = Wr + (size_t)e * K;
    #pragma unroll 1
    for (int i0 = 0; i0 < NW; i0 += 3) {
        uint4 wv[3];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int k = ((i0 + u) * 32 + lane) * 8;
            wv[u] = __ldg(reinterpret_cast<const uint4*>(wr_e + k));
        }
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int k = ((i0 + u) * 32 + lane) * 8;
            const uint32_t ww[4] = {wv[u].x, wv[u].y, wv[u].z, wv[u].w};
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < M) {
                    const float* xr = X + (size_t)t * K + k;
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(xr));
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + 4));
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float a = acc[t];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a = fmaf(__uint_as_float(ww[j] << 16), xs[2 * j], a);
                        a = fmaf(__uint_as_float(ww[j] & 0xFFFF0000u), xs[2 * j + 1], a);
                    }
                    acc[t] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < M) {
            float a = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) logits[(size_t)t * E + e] = a;
        }
    }
}

// Wave 4B: High-occupancy (96 CTAs x 4 warps = 2 CTAs/SM, 3-way weight prefetch) fused router + compact
// routing + gamma for native actq verify M in 4..=16 (e0=0, e_local=384). Eliminates 48 launches of
// 384-CTA ink2_moe_pf_route_ep + 48 launches of ink2q_gamma_pf + unused Xh conversion. 100% 0-ULP bit-exact!
extern "C" __global__ __launch_bounds__(128) void ink2_router_fused_e384_compact(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, const float* __restrict__ bias,
        float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts,
        int* __restrict__ cnt, int* __restrict__ offs, int* __restrict__ rowtok,
        int* __restrict__ rowidx, int* __restrict__ idxmap, int* __restrict__ esel,
        float* __restrict__ gam, int* __restrict__ done_cnt,
        int M, float rscale, float adamoe_mass, float tail_skip) {
    INK2_PDL_ENTRY();
    constexpr int E = 384, TOPK = 8, PER = E / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = blockIdx.x * 4 + warp;
    if (e < E) {
        if (M == 1) ik2m_router_e384_accum<1>(X, Wr, logits, M, e, lane);
        else if (M <= 4) ik2m_router_e384_accum<4>(X, Wr, logits, M, e, lane);
        else if (M <= 8) ik2m_router_e384_accum<8>(X, Wr, logits, M, e, lane);
        else ik2m_router_e384_accum<16>(X, Wr, logits, M, e, lane);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        const int old = atomicAdd(done_cnt, 1);
        s_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (s_last) *done_cnt = 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ int s_ids[16 * TOPK];
    __shared__ float s_wts[16 * TOPK];
    __shared__ int s_cnt[E];
    __shared__ int s_off[E];
    __shared__ int s_loc[16 * TOPK];

    for (int i = tid; i < E; i += 128) s_cnt[i] = 0;
    __syncthreads();

    // 4 warps x up to 4 passes cover M <= 16 tokens with exact identical top-8 arithmetic
    #pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int t = pass * 4 + warp;
        if (t < M) {
            float sc[PER], bs[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int ex = lane + 32 * j;
                const float lg = __ldcg(&logits[(size_t)t * E + ex]);
                const float s = 1.0f / (1.0f + expf(-lg));
                sc[j] = s;
                bs[j] = s + bias[ex];
            }
            int pick[TOPK];
            float ps[TOPK];
            #pragma unroll 1
            for (int kk = 0; kk < TOPK; ++kk) {
                float bv = -INFINITY, sv = 0.f;
                int bi = E;
                #pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const int ex = lane + 32 * j;
                    if (bs[j] > bv || (bs[j] == bv && ex < bi)) { bv = bs[j]; bi = ex; sv = sc[j]; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    const float os = __shfl_xor_sync(0xffffffffu, sv, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; sv = os; }
                }
                pick[kk] = bi;
                ps[kk] = sv;
                #pragma unroll
                for (int j = 0; j < PER; ++j) if (lane + 32 * j == bi) bs[j] = -INFINITY;
            }
            int myid = -1, myrank = 0;
            float myw = 0.f;
            ik2m_router_select_weights(pick, ps, lane, rscale, adamoe_mass, tail_skip, myid, myw, myrank);
            if (lane < TOPK) {
                const int p = t * TOPK + myrank;
                ids[p] = myid;
                wts[p] = myw;
                s_ids[p] = myid;
                s_wts[p] = myw;
            }
        }
    }
    __syncthreads();
    const int R = M * TOPK;
    if (tid == 0) {
        for (int p = 0; p < R; ++p) {
            const int ex = s_ids[p];
            if (ex >= 0 && ex < E) {
                s_loc[p] = s_cnt[ex]++;
            } else {
                s_loc[p] = -1;
            }
        }
        int off = 0, na = 0;
        for (int ex = 0; ex < E; ++ex) {
            const int c = s_cnt[ex];
            s_off[ex] = off;
            if (c > 0) idxmap[na++] = ex;
            off += c;
        }
        *esel = na;
    }
    __syncthreads();
    for (int ex = tid; ex < E; ex += 128) {
        cnt[ex] = s_cnt[ex];
        offs[ex] = s_off[ex];
    }
    if (tid < R) {
        const int ex = s_ids[tid];
        const int loc = s_loc[tid];
        if (loc >= 0) {
            const int pos = s_off[ex] + loc;
            rowtok[pos] = tid / TOPK;
            rowidx[tid] = pos;
            gam[pos] = s_wts[tid];
        } else {
            rowidx[tid] = -1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void ink2_router_fused_e384(
        const float* __restrict__ X, const uint16_t* __restrict__ Wr, const float* __restrict__ bias,
        float* __restrict__ logits, __half* __restrict__ Xh,
        int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ rowidx,
        int* __restrict__ idxmap, int* __restrict__ esel, int* __restrict__ done_cnt,
        int M, float rscale, int e0, int e_local, float adamoe_mass, float tail_skip) {
    INK2_PDL_ENTRY();
    constexpr int K = 4608, E = 384, TOPK = 8, PER = E / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < M * (K / 2); i += 256) {
            const int t = i / (K / 2), k = 2 * (i % (K / 2));
            const float2 v = *reinterpret_cast<const float2*>(&X[(size_t)t * K + k]);
            *reinterpret_cast<__half2*>(&Xh[(size_t)t * K + k]) = __floats2half2_rn(v.x, v.y);
        }
    }
    const int e = blockIdx.x * 8 + warp;
    if (e < E) {
        if (M == 1) ik2m_router_e384_accum<1>(X, Wr, logits, M, e, lane);
        else if (M <= 4) ik2m_router_e384_accum<4>(X, Wr, logits, M, e, lane);
        else if (M <= 8) ik2m_router_e384_accum<8>(X, Wr, logits, M, e, lane);
        else ik2m_router_e384_accum<16>(X, Wr, logits, M, e, lane);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) {
        const int old = atomicAdd(done_cnt, 1);
        s_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (s_last) *done_cnt = 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ int s_present[E], s_slot[E];
    for (int i = threadIdx.x; i < e_local; i += 256) s_present[i] = 0;
    __syncthreads();

    int myid_p[2] = {-1, -1}, myrank_p[2] = {0, 0};
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int t = pass * 8 + warp;
        if (t < M) {
            float sc[PER], bs[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int ex = lane + 32 * j;
                const float lg = __ldcg(&logits[(size_t)t * E + ex]);
                const float s = 1.0f / (1.0f + expf(-lg));
                sc[j] = s;
                bs[j] = s + bias[ex];
            }
            int pick[TOPK];
            float ps[TOPK];
            #pragma unroll 1
            for (int kk = 0; kk < TOPK; ++kk) {
                float bv = -INFINITY, sv = 0.f;
                int bi = E;
                #pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const int ex = lane + 32 * j;
                    if (bs[j] > bv || (bs[j] == bv && ex < bi)) { bv = bs[j]; bi = ex; sv = sc[j]; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    const float os = __shfl_xor_sync(0xffffffffu, sv, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; sv = os; }
                }
                pick[kk] = bi;
                ps[kk] = sv;
                #pragma unroll
                for (int j = 0; j < PER; ++j) if (lane + 32 * j == bi) bs[j] = -INFINITY;
            }
            float myw = 0.f;
            ik2m_router_select_weights(pick, ps, lane, rscale, adamoe_mass, tail_skip, myid_p[pass], myw, myrank_p[pass]);
            if (lane < TOPK) {
                ids[(size_t)t * TOPK + myrank_p[pass]] = myid_p[pass];
                wts[(size_t)t * TOPK + myrank_p[pass]] = myw;
                const int le = myid_p[pass] - e0;
                if (myid_p[pass] >= 0 && le >= 0 && le < e_local) s_present[le] = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int ex = 0; ex < e_local; ++ex) if (s_present[ex]) { s_slot[ex] = n; idxmap[n] = ex; ++n; }
        *esel = n;
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int t = pass * 8 + warp;
        if (t < M && lane < TOPK) {
            const int le = myid_p[pass] - e0;
            const bool mine = (myid_p[pass] >= 0 && le >= 0 && le < e_local);
            rowidx[(size_t)t * TOPK + myrank_p[pass]] = mine ? (s_slot[le] * M + t) : -1;
        }
    }
}
