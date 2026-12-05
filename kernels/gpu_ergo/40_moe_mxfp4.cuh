// =============================================================================
// kernels/gpu_ergo/40_moe_mxfp4.cuh — Amazon Ergo Native OCP MXFP4 MoE Suite
//   - Exact FP32 router projection + sigmoid_topk (bias for selection only,
//     unbiased gather + renorm * 2.8284271247461903, optional tail_skip)
//   - Block-32 FP8 E4M3 + UE8M0 activation quantizers (plain + k-permuted wide)
//   - Blackwell mma.m16n8k32.kind::mxf8f6f4.block_scale (zero-accumulator per
//     k-block + FP32 RNE accumulate => bit-exact & batch-invariant across classes)
//   - Non-gated ReLU^2 activation (`up_proj` [E, 4096, 8192] -> `down_proj` [E, 8192, 4096])
//   - Supports BOTH Inner-TP (slice % 32 == 0 for TP={1,2,3,4,6,8}) and EP!
//   - Per-expert output RMSNorm (`expert_output_norm.scale`, eps=1e-12) -> BF16
//     round -> FP32 weighted combine (+ distributed RS/scalar-AR/AG variant)
//
// Zero .local stack frames across every kernel.
// =============================================================================
#pragma once

#define ERGO_MX_CODES_UNIT 256
#define ERGO_MX_SCALES_UNIT 64
#define ERGO_MX_TT 64
#define ERGO_MX_BROW 160

// ---- Helpers for Blackwell MXFP4 x FP8 m16n8k32 MMA -------------------------
// Pre-interleaved "mx1" nibble layout (pack.rs `pack_ergo_mx_mtile`):
//   low nibbles of Q.a[v].x -> a0 (bits 5:2), high nibbles -> a1 (bits 5:2)
//   low nibbles of Q.a[v].y -> a2 (bits 5:2), high nibbles -> a3 (bits 5:2)
// Cuts nibble unpack from 24 ALU ops (__byte_perm + shifts) -> 8 pure bit ops!
__device__ __forceinline__ uint32_t ergo_mx_lo4(uint32_t v) {
    return (v & 0x0F0F0F0Fu) << 2;
}

__device__ __forceinline__ uint32_t ergo_mx_hi4(uint32_t v) {
    return (v >> 2) & 0x3C3C3C3Cu;
}

template <int BID>
__device__ __forceinline__ void ergo_mx_mma_acc(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}

__device__ __forceinline__ void ergo_mx_mma_acc_v(
    int v, float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    switch (v) {
    case 0:  ergo_mx_mma_acc<0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    case 1:  ergo_mx_mma_acc<1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    case 2:  ergo_mx_mma_acc<2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    default: ergo_mx_mma_acc<3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    }
}

__device__ __forceinline__ float ergo_relu2_bf16(float x) {
    const float r = (x > 0.0f) ? x : 0.0f;
    return ergo_bf16_round(__fmul_rn(r, r));
}

__device__ __forceinline__ int ergo_mx_kperm(int k) {
    return ((k & 15) >> 2) * 8 + (k >> 4) * 4 + (k & 3);
}

__device__ __forceinline__ void ergo_mx_cp16(void* smem, const void* g, bool ok) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sa), "l"(g), "r"(n));
}

__device__ __forceinline__ void ergo_mx_cp4(void* smem, const void* g, bool ok) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int n = ok ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(sa), "l"(g), "r"(n));
}

// ---- 1. Exact FP32 Multi-Row Tiled Router Projection + Sigmoid Top-K --------
// Exact match to `x.float() @ gate_kernel.float()` where `gate_w_t` is `[E, H]` BF16
// (transposed from HF checkpoint `[H, E]` at load time).
// Reads `gate_w_t` (4.19 MB) ONCE per 16 rows instead of `rows` times -> 9x-16x less DRAM!
// Grid: (ceil(E/8), ceil(rows/16), 1), Block: 256 (8 warps, 1 warp per expert).
template <int RM>
__device__ __forceinline__ void ergo_router_proj_tile(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wr,
    float* __restrict__ logits,
    int r0, int nr, int rows, int E, int H, int e, int lane
) {
    const __nv_bfloat16* xp[RM];
    float acc[RM];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        const int r = (m < nr) ? (r0 + m) : (rows - 1);
        xp[m] = x + (size_t)r * H;
        acc[m] = 0.0f;
    }
    if ((H & 7) == 0) {
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 w4 = ergo_ldw4(wr + c);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint4 x4 = ergo_lda4(xp[m] + c);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
                float a = acc[m];
                a = __fmaf_rn(x0.x, w0.x, a);
                a = __fmaf_rn(x0.y, w0.y, a);
                a = __fmaf_rn(x1.x, w1.x, a);
                a = __fmaf_rn(x1.y, w1.y, a);
                a = __fmaf_rn(x2.x, w2.x, a);
                a = __fmaf_rn(x2.y, w2.y, a);
                a = __fmaf_rn(x3.x, w3.x, a);
                a = __fmaf_rn(x3.y, w3.y, a);
                acc[m] = a;
            }
        }
    } else {
        for (int c = lane * 2; c < H; c += 64) {
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + c));
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp[m] + c));
                acc[m] = __fmaf_rn(xf.x, wf.x, acc[m]);
                acc[m] = __fmaf_rn(xf.y, wf.y, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        const float sum = ergo_warp_sum(acc[m]);
        if (lane == 0 && m < nr) {
            logits[(size_t)(r0 + m) * E + e] = sum;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) ergo_router_proj_f32(
    const __nv_bfloat16* __restrict__ x,        // [rows][H] BF16
    const __nv_bfloat16* __restrict__ gate_w_t, // [E][H] BF16
    float* __restrict__ logits,                 // [rows][E] F32
    int rows, int E, int H
) {
    ERGO_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (e >= E || r0 >= rows) return;
    const int nr = min(8, rows - r0);
    const __nv_bfloat16* wr = gate_w_t + (size_t)e * H;

    if (nr == 1) {
        ergo_router_proj_tile<1>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    } else if (nr <= 4) {
        ergo_router_proj_tile<4>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    } else {
        ergo_router_proj_tile<8>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    }
}

// Deterministic FP32 sigmoid + DeepSeek-style bias top-K selection + unbiased renorm.
// Grid: rows, Block: 256 (supports E <= 256 in 1 thread/expert; or looped for larger E).
extern "C" __global__ void __launch_bounds__(256) ergo_router_sigmoid_topk(
    const float* __restrict__ logits,      // [rows][E] F32
    const float* __restrict__ router_bias, // [E] F32 (nullable)
    int* __restrict__ out_ids,             // [rows][top_k] int
    float* __restrict__ out_w,             // [rows][top_k] F32
    int rows, int E, int top_k, float routed_scale, float tail_skip_ratio
) {
    ERGO_PDL_ENTRY();
    __shared__ float s_score[512];
    __shared__ float s_biased[512];
    __shared__ float s_red_v[8];
    __shared__ int   s_red_i[8];

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * E;

    for (int e = tid; e < E; e += 256) {
        const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lr[e])));
        const float b  = router_bias ? router_bias[e] : 0.0f;
        s_score[e]  = sc;
        s_biased[e] = __fadd_rn(sc, b);
    }
    __syncthreads();

    // Iteratively select top_k experts deterministically (lowest e on tie).
    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int   bi = 0x7FFFFFFF;
        for (int e = tid; e < E; e += 256) {
            const float v = s_biased[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = s_red_v[0];
            int   mi = s_red_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_red_v[w] > mv || (s_red_v[w] == mv && s_red_i[w] < mi)) {
                    mv = s_red_v[w]; mi = s_red_i[w];
                }
            }
            out_ids[(size_t)row * top_k + k] = mi;
            out_w[(size_t)row * top_k + k]   = s_score[mi];
            s_biased[mi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int*   id_row = out_ids + (size_t)row * top_k;
        float* w_row  = out_w   + (size_t)row * top_k;
        float max_w = 0.0f;
        for (int k = 0; k < top_k; ++k) max_w = fmaxf(max_w, w_row[k]);
        float sum = 0.0f;
        const float thresh = __fmul_rn(max_w, tail_skip_ratio);
        for (int k = 0; k < top_k; ++k) {
            if (tail_skip_ratio > 0.0f && w_row[k] < thresh) {
                id_row[k] = -1;
                w_row[k]  = 0.0f;
            } else {
                sum = __fadd_rn(sum, w_row[k]);
            }
        }
        const float denom = fmaxf(sum, 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            if (id_row[k] >= 0) {
                w_row[k] = __fmul_rn(__fdiv_rn(w_row[k], denom), routed_scale);
            }
        }
    }
}

// ---- 2. Activation Quantizers (BF16 -> FP8 E4M3 + UE8M0 block-32) -----------
extern "C" __global__ void __launch_bounds__(256) ergo_mx_act_quant(
    const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K,
    uint8_t* __restrict__ q, int ldq, uint8_t* __restrict__ s, int lds
) {
    ERGO_PDL_ENTRY();
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    const int gpr = K >> 5;
    if (gw >= rows * gpr) return;
    const int row = gw / gpr, grp = gw - row * gpr;
    const float v = __bfloat162float(x[(size_t)row * ldx + grp * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    const float sc = ergo_pow2_scale_e4m3(amax);
    q[(size_t)row * ldq + grp * 32 + lane] = ergo_cvt_e4m3(v, sc);
    if (lane == 0) s[(size_t)row * lds + grp] = ergo_e8m0_of(sc);
}

extern "C" __global__ void __launch_bounds__(256) ergo_mx_act_quant_p(
    const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K,
    uint8_t* __restrict__ q, int ldq, uint8_t* __restrict__ s, int lds
) {
    ERGO_PDL_ENTRY();
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    const int gpr = K >> 5;
    if (gw >= rows * gpr) return;
    const int row = gw / gpr, grp = gw - row * gpr;
    const float v = __bfloat162float(x[(size_t)row * ldx + grp * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    const float sc = ergo_pow2_scale_e4m3(amax);
    q[(size_t)row * ldq + grp * 32 + ergo_mx_kperm(lane)] = ergo_cvt_e4m3(v, sc);
    if (lane == 0) s[(size_t)row * lds + grp] = ergo_e8m0_of(sc);
}

// ---- 3. Grouped Route Plan (built ONCE per MoE layer into L2-resident scratch!) -
struct ErgoMxPlan {
    int n_dist;
    short e_of[ERGO_MX_MAXR];
    short dist_e[ERGO_MX_MAXR];
    short start[ERGO_MX_MAXR];
    short cnt[ERGO_MX_MAXR];
    short sorted[ERGO_MX_MAXR];
    unsigned char first[ERGO_MX_MAXR];
};

// Single-CTA global plan builder: eliminates 16,128 redundant O(nr^2) rebuilds/step & frees 3 KiB SMEM/CTA!
// Also supports deterministic Buddy-Mirrored EP water-filling load balancing when `slot_of_e != nullptr`
// (0 RDMA bytes, 0-ULP identical sum across all TP ranks, works for both MXFP4 and TFQ5!).
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_mx_build_plan_global(
    ErgoMxPlan* __restrict__ out_plan,
    const int* __restrict__ ids,
    int nr, int e_first, int n_local,
    const unsigned char* __restrict__ slot_of_e,   // nullable [256]: local storage slot or 0xFF
    const unsigned char* __restrict__ owner_of_e,  // nullable [256]: primary owner rank
    const unsigned char* __restrict__ mirror_of_e, // nullable [256]: mirror rank or 0xFF
    int* __restrict__ route_local_slot,            // nullable [nr]: resolved local slot or -1
    int my_rank, int world
) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoMxPlan P;
    __shared__ unsigned char s_hit[256];
    __shared__ unsigned char s_chosen[256];
    __shared__ unsigned char s_mir[256];
    __shared__ unsigned short s_load[16];
    __shared__ signed char s_par_r[16];
    __shared__ short s_par_e[16];
    __shared__ unsigned char s_q[16];
    const int tid = threadIdx.x, nth = blockDim.x;
    if (tid == 0) P.n_dist = 0;

    if (slot_of_e != nullptr) {
        s_hit[tid] = 0;
        s_chosen[tid] = 0xFFu;
        if (tid < 16) s_load[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < nr; ++r) {
                const int gid = ids[r];
                if (gid >= 0 && gid < 256) s_hit[gid] = 1;
            }
            // Pass 1: assign unmirrored hit experts to their primary owners
            for (int g = 0; g < 256; ++g) {
                if (s_hit[g] && mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)world) s_load[ow] += 1;
                }
            }
            // Pass 2: initial deterministic water-filling for mirrored hit experts
            int n_mir = 0;
            for (int g = 0; g < 256; ++g) {
                if (s_hit[g] && mirror_of_e[g] != 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    const unsigned char mi = mirror_of_e[g];
                    const unsigned char pick = (s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    s_mir[n_mir++] = (unsigned char)g;
                    if (pick < (unsigned char)world) s_load[pick] += 1;
                }
            }
            // Pass 3: exact deterministic min-max augmenting-path flow across the cyclic ring
            // (world <= 16). Shifts 1 expert along shortest path from any max-load rank to a rank
            // with load <= mx - 2 until global min-max optimum is reached (zero .local spills!).
            const int wlim = (world < 16) ? world : 16;
            if (n_mir > 0 && wlim >= 3) {
                for (int iter = 0; iter < 64; ++iter) {
                    unsigned short mx = 0;
                    for (int r = 0; r < wlim; ++r) {
                        if (s_load[r] > mx) mx = s_load[r];
                    }
                    if (mx <= 1) break;
                    bool improved = false;
                    for (int src = 0; src < wlim; ++src) {
                        if (s_load[src] != mx) continue;
                        for (int r = 0; r < wlim; ++r) {
                            s_par_r[r] = -1;
                            s_par_e[r] = -1;
                        }
                        s_par_r[src] = (signed char)src;
                        int qh = 0, qt = 0;
                        s_q[qt++] = (unsigned char)src;
                        int found = -1;
                        while (qh < qt && found < 0) {
                            const int u = (int)s_q[qh++];
                            for (int idx = 0; idx < n_mir; ++idx) {
                                const int g = (int)s_mir[idx];
                                if ((int)s_chosen[g] != u) continue;
                                const int ow = (int)owner_of_e[g];
                                const int mi = (int)mirror_of_e[g];
                                const int v = (u == ow) ? mi : ow;
                                if (v >= 0 && v < wlim && s_par_r[v] < 0) {
                                    s_par_r[v] = (signed char)u;
                                    s_par_e[v] = (short)g;
                                    if ((int)s_load[v] + 2 <= (int)mx) {
                                        found = v;
                                        break;
                                    }
                                    s_q[qt++] = (unsigned char)v;
                                }
                            }
                        }
                        if (found >= 0) {
                            int cur = found;
                            while (cur != src) {
                                const int u = (int)s_par_r[cur];
                                const int g = (int)s_par_e[cur];
                                s_chosen[g] = (unsigned char)cur;
                                s_load[u] -= 1;
                                s_load[cur] += 1;
                                cur = u;
                            }
                            improved = true;
                            break;
                        }
                    }
                    if (!improved) break;
                }
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += nth) {
            const int gid = ids[r];
            int le = -1;
            if (gid >= 0 && gid < 256 && s_chosen[gid] == (unsigned char)my_rank) {
                const unsigned char sl = slot_of_e[gid];
                if (sl != 0xFFu) le = (int)sl;
            }
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    } else {
        for (int r = tid; r < nr; r += nth) {
            const int gid = ids[r];
            const int e = (gid >= 0) ? (gid - e_first) : -1;
            const int le = (e >= 0 && e < n_local) ? e : -1;
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        const int e = P.e_of[r];
        if (e < 0) { P.first[r] = 0; continue; }
        int lt = 0, eqb = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            lt  += (f >= 0 && f < e);
            eqb += (s < r && f == e);
        }
        P.sorted[lt + eqb] = (short)r;
        P.first[r] = (eqb == 0) ? 1 : 0;
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        if (!P.first[r]) continue;
        const int e = P.e_of[r];
        int d = 0, st = 0, c = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            d  += (P.first[s] && f < e);
            st += (f >= 0 && f < e);
            c  += (f == e);
        }
        P.dist_e[d] = (short)e;
        P.start[d]  = (short)st;
        P.cnt[d]    = (short)c;
    }
    __syncthreads();
    if (tid == 0) {
        int nd = 0;
        for (int r = 0; r < nr; ++r) nd += P.first[r];
        P.n_dist = nd;
        out_plan->n_dist = nd;
    }
    __syncthreads();
    const int nd = P.n_dist;
    for (int i = tid; i < nd; i += nth) {
        out_plan->dist_e[i] = P.dist_e[i];
        out_plan->start[i]  = P.start[i];
        out_plan->cnt[i]    = P.cnt[i];
    }
    for (int i = tid; i < nr; i += nth) {
        out_plan->sorted[i] = P.sorted[i];
    }
}

// ---- 4. Grouped Decode/Verify MXFP4 Up (ReLU^2 + act_quant) & Down ----------
struct ErgoMxUpArgs {
    const uint8_t* w;              // packed up_proj ("mx1"), local expert 0
    unsigned long long e_stride;   // bytes per local expert
    unsigned long long mt_stride;  // bytes per 16-row m-tile
    const uint8_t* xq;             // e4m3 [rows][ldx]
    const uint8_t* xs;             // ue8m0 [rows][ldxs]
    const ErgoMxPlan* plan;        // prebuilt L2-resident ErgoMxPlan
    uint8_t* hq;                   // e4m3 [route][ldh]
    uint8_t* hs;                   // ue8m0 [route][ldhs]
    int rows, top_k, e_first, n_local;
    int nkb;                       // H / 32
    int slice;                     // inner slice width (multiple of 32)
    int ldx, ldxs, ldh, ldhs;
    int pad0, pad1;
};

struct ErgoMxDownArgs {
    const uint8_t* w;              // packed down_proj ("mx1"), local expert 0
    unsigned long long e_stride;
    unsigned long long mt_stride;
    const uint8_t* hq;             // e4m3 [route][ldh]
    const uint8_t* hs;             // ue8m0 [route][ldhs]
    const ErgoMxPlan* plan;        // prebuilt L2-resident ErgoMxPlan
    float* route_out;              // f32 [route][dim] (per-route output before expert_output_norm!)
    int rows, top_k, e_first, n_local;
    int nkb;                       // slice / 32
    int dim;                       // H
    int ldh, ldhs;
};

static_assert(sizeof(ErgoMxUpArgs)   == 112, "ErgoMxUpArgs ABI");
static_assert(sizeof(ErgoMxDownArgs) == 88,  "ErgoMxDownArgs ABI");

template <int NT>
struct ErgoMxQuad {
    uint2 a[4];
    uint32_t b[NT][4][2];
    uint32_t sfa;
    uint32_t sfb[NT];
    int live_nt;
};

template <int NT>
__device__ __forceinline__ void ergo_mx_load_quad(
    ErgoMxQuad<NT>& Q, const uint8_t* A, const uint8_t* As, int kq, int nkb,
    int lane, int g, int t, const uint8_t* (&brow_q)[NT], const uint8_t* (&brow_s)[NT], int live_nt
) {
    Q.live_nt = live_nt;
    Q.sfa = ergo_ldw1(As + (size_t)kq * ERGO_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int kb = 4 * kq + v;
        Q.a[v] = (kb < nkb) ? ergo_ldw2(A + (size_t)kb * ERGO_MX_CODES_UNIT + lane * 8) : make_uint2(0u, 0u);
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (NT > 1) { if (nt >= live_nt) break; }
        const uint8_t* bq = brow_q[nt];
        Q.sfb[nt] = bq ? ergo_lda1(brow_s[nt] + 4 * kq) : 0u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kb = 4 * kq + v;
            const bool ok = (bq != nullptr && kb < nkb);
            Q.b[nt][v][0] = ok ? ergo_lda1(bq + kb * 32 + 4 * t)      : 0u;
            Q.b[nt][v][1] = ok ? ergo_lda1(bq + kb * 32 + 16 + 4 * t) : 0u;
        }
    }
}

template <int NT>
__device__ __forceinline__ void ergo_mx_compute_quad(
    const ErgoMxQuad<NT>& Q, int kq, int nkb, float (&acc)[NT][4]
) {
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        if (4 * kq + v < nkb) {
            const uint32_t a0 = ergo_mx_lo4(Q.a[v].x), a1 = ergo_mx_hi4(Q.a[v].x);
            const uint32_t a2 = ergo_mx_lo4(Q.a[v].y), a3 = ergo_mx_hi4(Q.a[v].y);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (NT > 1) { if (nt >= Q.live_nt) break; }
                ergo_mx_mma_acc_v(v, acc[nt], a0, a1, a2, a3, Q.b[nt][v][0], Q.b[nt][v][1], Q.sfa, Q.sfb[nt]);
            }
        }
    }
}

// Grouped UP + ReLU^2 + act_quant: Block = 64 (2 warps = 32 inner outputs = 1 act_quant group).
// Consumes L2-resident ErgoMxPlan (0 plan rebuilds, 2-stage register prefetch for NT==1).
template <int NT>
__device__ __forceinline__ void ergo_mx_up_g_body(const ErgoMxUpArgs& p) {
    __shared__ float red[2][NT * 8];
    const ErgoMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    if (n_dist <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nq = p.slice >> 5, nkq = (p.nkb + 3) >> 2;
    const int nitems = n_dist * nq;

    for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
        const int d = item / nq, q = item - d * nq;
        const int e = (int)__ldg(&P->dist_e[d]);
        const int c = (int)__ldg(&P->cnt[d]);
        const int st = (int)__ldg(&P->start[d]);
        const int j = 2 * q + warp; // 16 rows per warp -> 32 inner rows across 2 warps
        const uint8_t* A  = p.w + (size_t)e * p.e_stride + (size_t)j * p.mt_stride;
        const uint8_t* As = A + (size_t)p.nkb * ERGO_MX_CODES_UNIT;

        const uint8_t* bq[NT];
        const uint8_t* bs[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int s = nt * 8 + g;
            const int row = (s < c) ? ((int)__ldg(&P->sorted[st + s]) / p.top_k) : -1;
            bq[nt] = (row >= 0) ? (p.xq + (size_t)row * p.ldx)  : nullptr;
            bs[nt] = (row >= 0) ? (p.xs + (size_t)row * p.ldxs) : nullptr;
        }
        const int live_nt = (c + 7) >> 3;
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        if constexpr (NT == 1) {
            if (nkq > 0) {
                ErgoMxQuad<NT> Q0, Q1;
                ergo_mx_load_quad<NT>(Q0, A, As, 0, p.nkb, lane, g, t, bq, bs, live_nt);
                int kq = 0;
                for (; kq + 1 < nkq; kq += 2) {
                    ergo_mx_load_quad<NT>(Q1, A, As, kq + 1, p.nkb, lane, g, t, bq, bs, live_nt);
                    ergo_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                    if (kq + 2 < nkq) {
                        ergo_mx_load_quad<NT>(Q0, A, As, kq + 2, p.nkb, lane, g, t, bq, bs, live_nt);
                    }
                    ergo_mx_compute_quad<NT>(Q1, kq + 1, p.nkb, acc);
                }
                if (kq < nkq) {
                    ergo_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                }
            }
        } else {
            for (int kq = 0; kq < nkq; ++kq) {
                ErgoMxQuad<NT> Q;
                ergo_mx_load_quad<NT>(Q, A, As, kq, p.nkb, lane, g, t, bq, bs, live_nt);
                ergo_mx_compute_quad<NT>(Q, kq, p.nkb, acc);
            }
        }

        // Non-gated ReLU^2 epilogue + block-32 act_quant across the 2 warps.
        float hlo[NT][2], hhi[NT][2];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = nt * 8 + 2 * t + i;
                const bool ok = (s < c);
                const float v0 = ok ? ergo_relu2_bf16(acc[nt][i])     : 0.0f;
                const float v1 = ok ? ergo_relu2_bf16(acc[nt][2 + i]) : 0.0f;
                hlo[nt][i] = v0;
                hhi[nt][i] = v1;
                float am = fmaxf(fabsf(v0), fabsf(v1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
                if (g == 0) red[warp][s] = am;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = nt * 8 + 2 * t + i;
                if (s < c) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    float am = fmaxf(fmaxf(red[0][s], red[1][s]), 1e-4f);
                    const float sc = ergo_pow2_scale_e4m3(am);
                    const int c0 = q * 32 + warp * 16 + g;
                    p.hq[(size_t)r * p.ldh + c0]     = ergo_cvt_e4m3(hlo[nt][i], sc);
                    p.hq[(size_t)r * p.ldh + c0 + 8] = ergo_cvt_e4m3(hhi[nt][i], sc);
                    if (warp == 0 && g == 0) {
                        p.hs[(size_t)r * p.ldhs + q] = ergo_e8m0_of(sc);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped DOWN: writes per-route FP32 output `route_out[r][dim]` (for exact per-expert RMSNorm!).
// Block = 128 (4 warps = 64 output cols per CTA). 0 SMEM, 2-stage register prefetch for NT<=2.
template <int NT>
__device__ __forceinline__ void ergo_mx_down_g_body(const ErgoMxDownArgs& p) {
    const ErgoMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    if (n_dist <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int j = blockIdx.x * 4 + warp;
    if (j * 16 >= p.dim) return;
    const int nkq = (p.nkb + 3) >> 2;

    for (int d = 0; d < n_dist; ++d) {
        const int e = (int)__ldg(&P->dist_e[d]);
        const int c = (int)__ldg(&P->cnt[d]);
        const int st = (int)__ldg(&P->start[d]);
        const int live_nt = (c + 7) >> 3;
        const uint8_t* A  = p.w + (size_t)e * p.e_stride + (size_t)j * p.mt_stride;
        const uint8_t* As = A + (size_t)p.nkb * ERGO_MX_CODES_UNIT;

        const uint8_t* bq[NT];
        const uint8_t* bs[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int s = nt * 8 + g;
            const int r = (s < c) ? (int)__ldg(&P->sorted[st + s]) : -1;
            bq[nt] = (r >= 0) ? (p.hq + (size_t)r * p.ldh)  : nullptr;
            bs[nt] = (r >= 0) ? (p.hs + (size_t)r * p.ldhs) : nullptr;
        }
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        if constexpr (NT == 1) {
            if (nkq > 0) {
                ErgoMxQuad<NT> Q0, Q1;
                ergo_mx_load_quad<NT>(Q0, A, As, 0, p.nkb, lane, g, t, bq, bs, live_nt);
                int kq = 0;
                for (; kq + 1 < nkq; kq += 2) {
                    ergo_mx_load_quad<NT>(Q1, A, As, kq + 1, p.nkb, lane, g, t, bq, bs, live_nt);
                    ergo_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                    if (kq + 2 < nkq) {
                        ergo_mx_load_quad<NT>(Q0, A, As, kq + 2, p.nkb, lane, g, t, bq, bs, live_nt);
                    }
                    ergo_mx_compute_quad<NT>(Q1, kq + 1, p.nkb, acc);
                }
                if (kq < nkq) {
                    ergo_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                }
            }
        } else {
            for (int kq = 0; kq < nkq; ++kq) {
                ErgoMxQuad<NT> Q;
                ergo_mx_load_quad<NT>(Q, A, As, kq, p.nkb, lane, g, t, bq, bs, live_nt);
                ergo_mx_compute_quad<NT>(Q, kq, p.nkb, acc);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int s = nt * 8 + 2 * t + (i & 1);
                const int col = j * 16 + g + 8 * (i >> 1);
                if (s < c && col < p.dim) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    p.route_out[(size_t)r * p.dim + col] = acc[nt][i];
                }
            }
        }
    }
}

#define ERGO_MX_GROUPED(NT) \
extern "C" __global__ void __launch_bounds__(64) ergo_mx_up_g##NT(const ErgoMxUpArgs p) { \
    ERGO_PDL_ENTRY(); \
    ergo_mx_up_g_body<NT>(p); \
} \
extern "C" __global__ void __launch_bounds__(128) ergo_mx_down_g##NT(const ErgoMxDownArgs p) { \
    ERGO_PDL_ENTRY(); \
    ergo_mx_down_g_body<NT>(p); \
}
ERGO_MX_GROUPED(1)
ERGO_MX_GROUPED(2)
ERGO_MX_GROUPED(3)
ERGO_MX_GROUPED(4)
#undef ERGO_MX_GROUPED

// ---- 5. Wide Prefill MXFP4 Plan / Up / Down (any M > 32, bit-exact) ---------
struct ErgoMxPlanWArgs {
    const int* ids;
    int* cnt;
    int* off;
    int* list;
    int* tile_e;
    int* tile_s;
    int* n_tiles;
    const unsigned char* slot_of_e;
    const unsigned char* owner_of_e;
    const unsigned char* mirror_of_e;
    int* route_local_slot;
    int rows, top_k, e_first, n_local;
    int max_tiles, tt, my_rank, world;
};

struct ErgoMxWideArgs {
    const uint8_t* w;
    unsigned long long e_stride, mt_stride;
    const uint8_t* aq;
    const uint8_t* as;
    const int* list;
    const int* off;
    const int* tile_e;
    const int* tile_s;
    const int* n_tiles;
    uint8_t* hq;
    uint8_t* hs;
    float* route_out;
    int top_k, nkb, slice, dim;
    int lda, ldas, ldh, ldhs;
};

extern "C" __global__ void __launch_bounds__(256) ergo_mx_plan_w(const ErgoMxPlanWArgs p) {
    ERGO_PDL_ENTRY();
    __shared__ int scnt[512];
    __shared__ int soff[513];
    __shared__ int gcnt[256];
    __shared__ unsigned char s_chosen[256];
    __shared__ int s_load[16];
    const int tid = threadIdx.x, nr = p.rows * p.top_k;
    const int tt = (p.tt > 0) ? p.tt : ERGO_MX_TT;

    for (int e = tid; e < p.n_local; e += 256) scnt[e] = 0;
    if (p.slot_of_e != nullptr) {
        gcnt[tid] = 0;
        s_chosen[tid] = 0xFFu;
        if (tid < 16) s_load[tid] = 0;
    }
    __syncthreads();

    if (p.slot_of_e != nullptr) {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            if (gid >= 0 && gid < 256) atomicAdd(&gcnt[gid], 1);
        }
        __syncthreads();
        if (tid == 0) {
            const int wlim = (p.world < 16) ? p.world : 16;
            // Pass 1: unmirrored active experts
            for (int g = 0; g < 256; ++g) {
                const int c = gcnt[g];
                if (c > 0 && p.mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = p.owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)wlim) s_load[ow] += (c + tt - 1) / tt;
                }
            }
            // Pass 2A + 2B: LPT water-filling (multi-tile hot experts first, then single-tile experts)
            for (int pass = 0; pass < 2; ++pass) {
                for (int g = 0; g < 256; ++g) {
                    const int c = gcnt[g];
                    if (c <= 0 || p.mirror_of_e[g] == 0xFFu) continue;
                    const int w = (c + tt - 1) / tt;
                    if ((pass == 0 && w < 2) || (pass == 1 && w >= 2)) continue;
                    const unsigned char ow = p.owner_of_e[g];
                    const unsigned char mi = p.mirror_of_e[g];
                    const unsigned char pick = (mi < (unsigned char)wlim && ow < (unsigned char)wlim && s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    if (pick < (unsigned char)wlim) s_load[pick] += w;
                }
            }
            // Pass 3: deterministic 1-hop min-max local refinement
            for (int iter = 0; iter < 16; ++iter) {
                bool moved = false;
                for (int g = 0; g < 256; ++g) {
                    const int c = gcnt[g];
                    if (c <= 0 || p.mirror_of_e[g] == 0xFFu) continue;
                    const int w = (c + tt - 1) / tt;
                    const int u = (int)s_chosen[g];
                    const int ow = (int)p.owner_of_e[g];
                    const int mi = (int)p.mirror_of_e[g];
                    const int v = (u == ow) ? mi : ow;
                    if (u >= 0 && u < wlim && v >= 0 && v < wlim && s_load[v] + w < s_load[u]) {
                        s_chosen[g] = (unsigned char)v;
                        s_load[u] -= w;
                        s_load[v] += w;
                        moved = true;
                    }
                }
                if (!moved) break;
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            int le = -1;
            if (gid >= 0 && gid < 256 && s_chosen[gid] == (unsigned char)p.my_rank) {
                const unsigned char sl = p.slot_of_e[gid];
                if (sl != 0xFFu) le = (int)sl;
            }
            if (p.route_local_slot != nullptr) p.route_local_slot[r] = le;
            if (le >= 0 && le < p.n_local) atomicAdd(&scnt[le], 1);
        }
    } else {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            const int e = (gid >= 0) ? (gid - p.e_first) : -1;
            if (e >= 0 && e < p.n_local) atomicAdd(&scnt[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, t = 0;
        for (int e = 0; e < p.n_local; ++e) {
            soff[e] = s;
            const int c = scnt[e];
            for (int k = 0; k < c; k += tt) {
                if (t < p.max_tiles) { p.tile_e[t] = e; p.tile_s[t] = s + k; }
                ++t;
            }
            s += c;
        }
        soff[p.n_local] = s;
        *p.n_tiles = (t < p.max_tiles) ? t : p.max_tiles;
    }
    __syncthreads();
    for (int e = tid; e < p.n_local; e += 256) {
        p.cnt[e] = scnt[e];
        p.off[e] = soff[e];
        scnt[e]  = soff[e];
    }
    if (tid == 0) p.off[p.n_local] = soff[p.n_local];
    __syncthreads();
    if (p.slot_of_e != nullptr) {
        for (int r = tid; r < nr; r += 256) {
            const int le = (p.route_local_slot != nullptr) ? p.route_local_slot[r] : -1;
            if (le >= 0 && le < p.n_local) p.list[atomicAdd(&scnt[le], 1)] = r;
        }
    } else {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            const int e = (gid >= 0) ? (gid - p.e_first) : -1;
            if (e >= 0 && e < p.n_local) p.list[atomicAdd(&scnt[e], 1)] = r;
        }
    }
}

// Wide UP (prefill): Grid (n_tiles, slice / 32), Block 64 (2 warps = 32 inner cols, TT=64 routes/tile).
// 2-stage SMEM cp.async ping-pong (20 KiB SMEM < 48 KiB) + direct TC accumulation!
extern "C" __global__ void __launch_bounds__(64) ergo_mx_up_w(const ErgoMxWideArgs p) {
    ERGO_PDL_ENTRY();
    __shared__ uint8_t  sbuf[2][ERGO_MX_TT * ERGO_MX_BROW];
    __shared__ uint32_t sscl[2][ERGO_MX_TT];
    __shared__ int      srow[ERGO_MX_TT];
    __shared__ int      sroute[ERGO_MX_TT];
    __shared__ float    red[2][ERGO_MX_TT];

    const int ti = blockIdx.x, q = blockIdx.y;
    if (ti >= *p.n_tiles || q >= (p.slice >> 5)) return;
    const int e  = p.tile_e[ti];
    const int s0 = p.tile_s[ti];
    const int c  = min(ERGO_MX_TT, p.off[e + 1] - s0);
    const int tid = threadIdx.x;
    if (tid < ERGO_MX_TT) {
        const int r = (tid < c) ? p.list[s0 + tid] : 0;
        sroute[tid] = r;
        srow[tid]   = r / p.top_k;
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int j = 2 * q + warp;
    const uint8_t* A  = p.w + (size_t)e * p.e_stride + (size_t)j * p.mt_stride;
    const uint8_t* As = A + (size_t)p.nkb * ERGO_MX_CODES_UNIT;
    const int nkq = (p.nkb + 3) >> 2;
    const int live_nt = (c + 7) >> 3;

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    auto issue_stage = [&](int kq, int stg) {
        const int nbytes = min(128, (p.nkb - 4 * kq) * 32);
        for (int i = tid; i < ERGO_MX_TT * 8; i += 64) {
            const int tok = i >> 3, ch = i & 7;
            const bool ok = (tok < c && ch * 16 < nbytes);
            const uint8_t* src = p.aq + (size_t)(ok ? srow[tok] : 0) * p.lda + kq * 128 + ch * 16;
            ergo_mx_cp16(sbuf[stg] + tok * ERGO_MX_BROW + ch * 16, ok ? src : p.aq, ok);
        }
        if (tid < ERGO_MX_TT) {
            const bool ok = (tid < c);
            ergo_mx_cp4(&sscl[stg][tid], ok ? (p.as + (size_t)srow[tid] * p.ldas + 4 * kq) : p.as, ok);
        }
        ergo_cp_commit();
    };

    if (nkq > 0) issue_stage(0, 0);
    for (int kq = 0; kq < nkq; ++kq) {
        const int stg = kq & 1;
        if (kq + 1 < nkq) {
            issue_stage(kq + 1, stg ^ 1);
            ergo_cp_wait<1>();
        } else {
            ergo_cp_wait<0>();
        }
        __syncthreads();

        const uint32_t sa = ergo_ldw1(As + (size_t)kq * ERGO_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
        const int nv = min(4, p.nkb - 4 * kq);
        for (int v = 0; v < nv; ++v) {
            const uint2 aw = ergo_ldw2(A + (size_t)(4 * kq + v) * ERGO_MX_CODES_UNIT + lane * 8);
            const uint32_t a0 = ergo_mx_lo4(aw.x), a1 = ergo_mx_hi4(aw.x);
            const uint32_t a2 = ergo_mx_lo4(aw.y), a3 = ergo_mx_hi4(aw.y);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= live_nt) break;
                const uint32_t sbw = sscl[stg][nt * 8 + g];
                const uint8_t* brow = sbuf[stg] + (nt * 8 + g) * ERGO_MX_BROW + v * 32 + 8 * t;
                const uint2 bb = *reinterpret_cast<const uint2*>(brow);
                ergo_mx_mma_acc_v(v, acc[nt], a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
            }
        }
        __syncthreads();
    }

    // Epilogue: ReLU^2 + block-32 act_quant writing k-permuted `hq` for ergo_mx_down_w!
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt >= live_nt) break;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s = nt * 8 + 2 * t + i;
            const bool ok = (s < c);
            const float v0 = ok ? ergo_relu2_bf16(acc[nt][i])     : 0.0f;
            const float v1 = ok ? ergo_relu2_bf16(acc[nt][2 + i]) : 0.0f;
            acc[nt][i]     = v0;
            acc[nt][2 + i] = v1;
            float am = fmaxf(fabsf(v0), fabsf(v1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
            if (g == 0) red[warp][s] = am;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt >= live_nt) break;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s = nt * 8 + 2 * t + i;
            if (s < c) {
                const int r = sroute[s];
                const float am = fmaxf(fmaxf(red[0][s], red[1][s]), 1e-4f);
                const float sc = ergo_pow2_scale_e4m3(am);
                const int k0 = warp * 16 + g;
                p.hq[(size_t)r * p.ldh + q * 32 + ergo_mx_kperm(k0)]     = ergo_cvt_e4m3(acc[nt][i], sc);
                p.hq[(size_t)r * p.ldh + q * 32 + ergo_mx_kperm(k0 + 8)] = ergo_cvt_e4m3(acc[nt][2 + i], sc);
                if (warp == 0 && g == 0) p.hs[(size_t)r * p.ldhs + q] = ergo_e8m0_of(sc);
            }
        }
    }
}

// Wide DOWN (prefill): Grid (n_tiles, ceil(dim / 64)), Block 128 (4 warps = 64 output cols).
// 2-stage SMEM cp.async ping-pong (20 KiB SMEM) + direct TC accumulation!
extern "C" __global__ void __launch_bounds__(128) ergo_mx_down_w(const ErgoMxWideArgs p) {
    ERGO_PDL_ENTRY();
    __shared__ uint8_t  sbuf[2][ERGO_MX_TT * ERGO_MX_BROW];
    __shared__ uint32_t sscl[2][ERGO_MX_TT];
    __shared__ int      sroute[ERGO_MX_TT];

    const int ti = blockIdx.x, cg = blockIdx.y;
    if (ti >= *p.n_tiles) return;
    const int e  = p.tile_e[ti];
    const int s0 = p.tile_s[ti];
    const int c  = min(ERGO_MX_TT, p.off[e + 1] - s0);
    const int tid = threadIdx.x;
    if (tid < ERGO_MX_TT) sroute[tid] = (tid < c) ? p.list[s0 + tid] : 0;
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int j = cg * 4 + warp;
    const bool live_col = (j * 16 < p.dim);
    const uint8_t* A  = live_col ? (p.w + (size_t)e * p.e_stride + (size_t)j * p.mt_stride) : p.w;
    const uint8_t* As = A + (size_t)p.nkb * ERGO_MX_CODES_UNIT;
    const int nkq = (p.nkb + 3) >> 2;
    const int live_nt = (c + 7) >> 3;

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    auto issue_stage = [&](int kq, int stg) {
        const int nbytes = min(128, (p.nkb - 4 * kq) * 32);
        for (int i = tid; i < ERGO_MX_TT * 8; i += 128) {
            const int tok = i >> 3, ch = i & 7;
            const bool ok = (tok < c && ch * 16 < nbytes);
            const uint8_t* src = p.aq + (size_t)(ok ? sroute[tok] : 0) * p.lda + kq * 128 + ch * 16;
            ergo_mx_cp16(sbuf[stg] + tok * ERGO_MX_BROW + ch * 16, ok ? src : p.aq, ok);
        }
        if (tid < ERGO_MX_TT) {
            const bool ok = (tid < c);
            ergo_mx_cp4(&sscl[stg][tid], ok ? (p.as + (size_t)sroute[tid] * p.ldas + 4 * kq) : p.as, ok);
        }
        ergo_cp_commit();
    };

    if (nkq > 0) issue_stage(0, 0);
    for (int kq = 0; kq < nkq; ++kq) {
        const int stg = kq & 1;
        if (kq + 1 < nkq) {
            issue_stage(kq + 1, stg ^ 1);
            ergo_cp_wait<1>();
        } else {
            ergo_cp_wait<0>();
        }
        __syncthreads();

        if (live_col) {
            const uint32_t sa = ergo_ldw1(As + (size_t)kq * ERGO_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
            const int nv = min(4, p.nkb - 4 * kq);
            for (int v = 0; v < nv; ++v) {
                const uint2 aw = ergo_ldw2(A + (size_t)(4 * kq + v) * ERGO_MX_CODES_UNIT + lane * 8);
                const uint32_t a0 = ergo_mx_lo4(aw.x), a1 = ergo_mx_hi4(aw.x);
                const uint32_t a2 = ergo_mx_lo4(aw.y), a3 = ergo_mx_hi4(aw.y);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt >= live_nt) break;
                    const uint32_t sbw = sscl[stg][nt * 8 + g];
                    const uint8_t* brow = sbuf[stg] + (nt * 8 + g) * ERGO_MX_BROW + v * 32 + 8 * t;
                    const uint2 bb = *reinterpret_cast<const uint2*>(brow);
                    ergo_mx_mma_acc_v(v, acc[nt], a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
                }
            }
        }
        __syncthreads();
    }

    if (live_col) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= live_nt) break;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int s = nt * 8 + 2 * t + (i & 1);
                const int col = j * 16 + g + 8 * (i >> 1);
                if (s < c && col < p.dim) {
                    p.route_out[(size_t)sroute[s] * p.dim + col] = acc[nt][i];
                }
            }
        }
    }
}

// ---- 6. Per-Expert Output RMSNorm + Weighted Combine (Inner-TP & EP) --------
// Step A: Normalize each live route `r in [0, rows*top_k)` with `expert_scale[ids[r]]` (eps=1e-12)
// and round to BF16 -> `route_bf16[r][H]`. Skips routes outside `[e_first, e_first + n_local)`.
// Grid: rows * top_k, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_expert_out_norm_bf16(
    const float* __restrict__ route_in,       // [n_routes][H] F32
    const float* __restrict__ expert_scale,   // [n_local][H] F32 (indexed by ids[r] - e_first)
    const int* __restrict__ ids,              // [n_routes]
    __nv_bfloat16* __restrict__ route_bf16,   // [n_routes][H] BF16
    int n_routes, int H, int e_first, int n_local, float eps
) {
    ERGO_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= n_routes) return;
    const int gid = ids[r];
    const int le = (gid >= 0) ? (gid - e_first) : -1;
    if (le < 0 || le >= n_local) return;

    const float* src = route_in + (size_t)r * H;
    const float* sc  = expert_scale + (size_t)le * H;
    __nv_bfloat16* dst = route_bf16 + (size_t)r * H;

    float ss = 0.0f;
    for (int c = threadIdx.x; c < H; c += 256) {
        const float v = src[c];
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fmaf_rn(ergo_block_sum256(ss), 1.0f / (float)H, eps));
    for (int c = threadIdx.x; c < H; c += 256) {
        dst[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(src[c], inv), sc[c]));
    }
}

// Step B: Deterministic weighted sum across top_k routes in ascending k order -> F32 `out[row][H]`.
// If `accumulate != 0`, adds into existing `out` (e.g., pre-populated with shared expert output!).
// Grid: (ceil(H/256), rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_expert_weighted_combine(
    const __nv_bfloat16* __restrict__ route_bf16, // [rows * top_k][H] BF16
    const int* __restrict__ ids,                  // [rows * top_k]
    const float* __restrict__ rw,                 // [rows * top_k]
    float* __restrict__ out,                      // [rows][H] F32
    int rows, int top_k, int H, int e_first, int n_local, int accumulate
) {
    ERGO_PDL_ENTRY();
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= H || row >= rows) return;

    float acc = accumulate ? out[(size_t)row * H + col] : 0.0f;
    const int base = row * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int r = base + k;
        const int gid = ids[r];
        const int le = (gid >= 0) ? (gid - e_first) : -1;
        if (le >= 0 && le < n_local) {
            const float v = __bfloat162float(route_bf16[(size_t)r * H + col]);
            acc = __fmaf_rn(rw[r], v, acc);
        }
    }
    out[(size_t)row * H + col] = acc;
}

// Distributed Inner-TP wide-prefill variant (ReduceScatter along H -> partial sqsum -> scalar AR -> norm+combine -> AllGather):
// 1) Partial sum of squares over `[0, h_local)` for each route. Grid: n_routes, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_inner_tp_sqsum(
    const float* __restrict__ route_sharded, // [n_routes][h_local] F32
    float* __restrict__ partial_sq,          // [n_routes] F32
    int n_routes, int h_local
) {
    ERGO_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= n_routes) return;
    const float* src = route_sharded + (size_t)r * h_local;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < h_local; c += 256) {
        const float v = src[c];
        ss = __fmaf_rn(v, v, ss);
    }
    const float total = ergo_block_sum256(ss);
    if (threadIdx.x == 0) partial_sq[r] = total;
}

// 2) Sharded norm + BF16 round + weighted combine using globally all-reduced `global_sq[r]`.
// Grid: (ceil(h_local/256), rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_inner_tp_norm_combine_sharded(
    const float* __restrict__ route_sharded, // [rows * top_k][h_local] F32
    const float* __restrict__ global_sq,     // [rows * top_k] F32
    const float* __restrict__ expert_scale,  // [E][H] F32 (full scale table; reads offset h0 + col)
    const int* __restrict__ ids,             // [rows * top_k]
    const float* __restrict__ rw,            // [rows * top_k]
    float* __restrict__ out_sharded,         // [rows][h_local] F32
    int rows, int top_k, int H, int h0, int h_local, float eps
) {
    ERGO_PDL_ENTRY();
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= h_local || row >= rows) return;

    float acc = 0.0f;
    const int base = row * top_k;
    const int gcol = h0 + col;
    for (int k = 0; k < top_k; ++k) {
        const int r = base + k;
        const int gid = ids[r];
        if (gid < 0) continue;
        const float inv = rsqrtf(__fmaf_rn(global_sq[r], 1.0f / (float)H, eps));
        const float v = ergo_bf16_round(__fmul_rn(__fmul_rn(route_sharded[(size_t)r * h_local + col], inv),
                                                  expert_scale[(size_t)gid * H + gcol]));
        acc = __fmaf_rn(rw[r], v, acc);
    }
    out_sharded[(size_t)row * h_local + col] = acc;
}

// Fused decode/verify (`rows <= 32`) single-CTA `sigmoid_topk + build_plan_global` (-63 launches/step!).
// Grid: 1, Block: 256. 0-ULP bit-identical to `ergo_router_sigmoid_topk` + `ergo_mx_build_plan_global`.
extern "C" __global__ void __launch_bounds__(256) ergo_router_topk_and_plan_global(
    const float* __restrict__ logits,      // [rows][E] F32
    const float* __restrict__ router_bias, // [E] F32 (nullable)
    int* __restrict__ out_ids,             // [rows][top_k] int
    float* __restrict__ out_w,             // [rows][top_k] F32
    int rows, int E, int top_k, float routed_scale, float tail_skip_ratio,
    ErgoMxPlan* __restrict__ out_plan,
    int e_first, int n_local,
    const unsigned char* __restrict__ slot_of_e,
    const unsigned char* __restrict__ owner_of_e,
    const unsigned char* __restrict__ mirror_of_e,
    int* __restrict__ route_local_slot,
    int my_rank, int world
) {
    ERGO_PDL_ENTRY();
    __shared__ float s_score[512];
    __shared__ float s_biased[512];
    __shared__ float s_red_v[8];
    __shared__ int   s_red_i[8];
    __shared__ int   s_ids[ERGO_MX_MAXR];
    __shared__ ErgoMxPlan P;
    __shared__ unsigned char s_hit[256];
    __shared__ unsigned char s_chosen[256];
    __shared__ unsigned char s_mir[256];
    __shared__ unsigned short s_load[16];
    __shared__ signed char s_par_r[16];
    __shared__ short s_par_e[16];
    __shared__ unsigned char s_q[16];

    const int tid = threadIdx.x, nth = blockDim.x, warp = tid >> 5, lane = tid & 31;
    const int nr = rows * top_k;

    for (int row = 0; row < rows; ++row) {
        const float* lr = logits + (size_t)row * E;
        for (int e = tid; e < E; e += 256) {
            const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lr[e])));
            const float b  = router_bias ? router_bias[e] : 0.0f;
            s_score[e]  = sc;
            s_biased[e] = __fadd_rn(sc, b);
        }
        __syncthreads();

        for (int k = 0; k < top_k; ++k) {
            float bv = -INFINITY;
            int   bi = 0x7FFFFFFF;
            for (int e = tid; e < E; e += 256) {
                const float v = s_biased[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float mv = s_red_v[0];
                int   mi = s_red_i[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_red_v[w] > mv || (s_red_v[w] == mv && s_red_i[w] < mi)) {
                        mv = s_red_v[w]; mi = s_red_i[w];
                    }
                }
                s_ids[row * top_k + k] = mi;
                out_w[(size_t)row * top_k + k] = s_score[mi];
                s_biased[mi] = -INFINITY;
            }
            __syncthreads();
        }

        if (tid == 0) {
            int*   id_sm  = s_ids + row * top_k;
            int*   id_out = out_ids + (size_t)row * top_k;
            float* w_row  = out_w   + (size_t)row * top_k;
            float max_w = 0.0f;
            for (int k = 0; k < top_k; ++k) max_w = fmaxf(max_w, w_row[k]);
            float sum = 0.0f;
            const float thresh = __fmul_rn(max_w, tail_skip_ratio);
            for (int k = 0; k < top_k; ++k) {
                if (tail_skip_ratio > 0.0f && w_row[k] < thresh) {
                    id_sm[k] = -1;
                    w_row[k] = 0.0f;
                } else {
                    sum = __fadd_rn(sum, w_row[k]);
                }
            }
            const float denom = fmaxf(sum, 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                const int gid = id_sm[k];
                id_out[k] = gid;
                if (gid >= 0) {
                    w_row[k] = __fmul_rn(__fdiv_rn(w_row[k], denom), routed_scale);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) P.n_dist = 0;
    if (slot_of_e != nullptr) {
        s_hit[tid] = 0;
        s_chosen[tid] = 0xFFu;
        if (tid < 16) s_load[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < nr; ++r) {
                const int gid = s_ids[r];
                if (gid >= 0 && gid < 256) s_hit[gid] = 1;
            }
            for (int g = 0; g < 256; ++g) {
                if (s_hit[g] && mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)world) s_load[ow] += 1;
                }
            }
            int n_mir = 0;
            for (int g = 0; g < 256; ++g) {
                if (s_hit[g] && mirror_of_e[g] != 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    const unsigned char mi = mirror_of_e[g];
                    const unsigned char pick = (s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    s_mir[n_mir++] = (unsigned char)g;
                    if (pick < (unsigned char)world) s_load[pick] += 1;
                }
            }
            const int wlim = (world < 16) ? world : 16;
            if (n_mir > 0 && wlim >= 3) {
                for (int iter = 0; iter < 64; ++iter) {
                    unsigned short mx = 0;
                    for (int r = 0; r < wlim; ++r) {
                        if (s_load[r] > mx) mx = s_load[r];
                    }
                    if (mx <= 1) break;
                    bool improved = false;
                    for (int src = 0; src < wlim; ++src) {
                        if (s_load[src] != mx) continue;
                        for (int r = 0; r < wlim; ++r) {
                            s_par_r[r] = -1;
                            s_par_e[r] = -1;
                        }
                        s_par_r[src] = (signed char)src;
                        int qh = 0, qt = 0;
                        s_q[qt++] = (unsigned char)src;
                        int found = -1;
                        while (qh < qt && found < 0) {
                            const int u = (int)s_q[qh++];
                            for (int idx = 0; idx < n_mir; ++idx) {
                                const int g = (int)s_mir[idx];
                                if ((int)s_chosen[g] != u) continue;
                                const int ow = (int)owner_of_e[g];
                                const int mi = (int)mirror_of_e[g];
                                const int v = (u == ow) ? mi : ow;
                                if (v >= 0 && v < wlim && s_par_r[v] < 0) {
                                    s_par_r[v] = (signed char)u;
                                    s_par_e[v] = (short)g;
                                    if ((int)s_load[v] + 2 <= (int)mx) {
                                        found = v;
                                        break;
                                    }
                                    s_q[qt++] = (unsigned char)v;
                                }
                            }
                        }
                        if (found >= 0) {
                            int cur = found;
                            while (cur != src) {
                                const int u = (int)s_par_r[cur];
                                const int g = (int)s_par_e[cur];
                                s_chosen[g] = (unsigned char)cur;
                                s_load[u] -= 1;
                                s_load[cur] += 1;
                                cur = u;
                            }
                            improved = true;
                            break;
                        }
                    }
                    if (!improved) break;
                }
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += nth) {
            const int gid = s_ids[r];
            int le = -1;
            if (gid >= 0 && gid < 256 && (int)s_chosen[gid] == my_rank) {
                const unsigned char sl = slot_of_e[gid];
                if (sl != 0xFFu) le = (int)sl;
            }
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    } else {
        for (int r = tid; r < nr; r += nth) {
            const int gid = s_ids[r];
            const int le = (gid >= 0) ? (gid - e_first) : -1;
            P.e_of[r] = (short)((le >= 0 && le < n_local) ? le : -1);
        }
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        const short e = P.e_of[r];
        unsigned char f = 0;
        if (e >= 0) {
            f = 1;
            for (int q = 0; q < r; ++q) {
                if (P.e_of[q] == e) { f = 0; break; }
            }
        }
        P.first[r] = f;
    }
    __syncthreads();
    if (tid == 0) {
        int nd = 0, pos = 0;
        for (int r = 0; r < nr; ++r) {
            if (!P.first[r]) continue;
            const short e = P.e_of[r];
            P.dist_e[nd] = e;
            P.start[nd]  = (short)pos;
            int c = 0;
            for (int q = r; q < nr; ++q) {
                if (P.e_of[q] == e) { P.sorted[pos++] = (short)q; ++c; }
            }
            P.cnt[nd] = (short)c;
            ++nd;
        }
        P.n_dist = nd;
    }
    __syncthreads();

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(&P);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_plan);
    constexpr int WORDS = (int)(sizeof(ErgoMxPlan) / 4);
    for (int i = tid; i < WORDS; i += nth) {
        dst_u32[i] = src_u32[i];
    }
}

// Fused active-route-only per-expert RMSNorm + BF16 round + deterministic weighted combine!
// Eliminates `route_norm_bf16` global writes/reads (~149 MB/step), skips all non-local EP slots,
// and reduces 360 CTAs across 2 launches -> `rows` CTAs in 1 launch (0.00000-ULP bit-identical!).
// Grid: rows, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_expert_norm_combine_fused(
    const float* __restrict__ route_in,      // [rows * top_k][H] F32
    const float* __restrict__ expert_scale,  // [n_local][H] F32 (or [E][H] in InnerTp)
    const int* __restrict__ ids,             // [rows * top_k]
    const float* __restrict__ rw,            // [rows * top_k]
    float* __restrict__ out,                 // [rows][H] F32
    int rows, int top_k, int H, int e_first, int n_local, float eps
) {
    ERGO_PDL_ENTRY();
    __shared__ int   sm_le[16];
    __shared__ float sm_rw[16];
    __shared__ float sm_inv[16];

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int base = row * top_k;
    const int tk = (top_k <= 16) ? top_k : 16;

    if (tid < tk) {
        const int gid = ids[base + tid];
        const int le = (gid >= 0) ? (gid - e_first) : -1;
        sm_le[tid]  = (le >= 0 && le < n_local) ? le : -1;
        sm_rw[tid]  = rw[base + tid];
        sm_inv[tid] = 0.0f;
    }
    __syncthreads();

    // Pass 1: Compute exact per-expert RMS inverse ONLY for locally active routes (`~1.5` routes in EP TP=8!)
    for (int k = 0; k < tk; ++k) {
        if (sm_le[k] < 0) continue;
        const float* src = route_in + (size_t)(base + k) * H;
        float ss = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float v = src[c];
            ss = __fmaf_rn(v, v, ss);
        }
        const float inv = rsqrtf(__fmaf_rn(ergo_block_sum256(ss), 1.0f / (float)H, eps));
        if (tid == 0) sm_inv[k] = inv;
        __syncthreads();
    }

    // Pass 2: Vectorized float4 BF16 round + canonical k=0..top_k-1 weighted combine directly to `out`!
    float* dst = out + (size_t)row * H;
    for (int c = tid * 4; c < H; c += 256 * 4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < tk; ++k) {
            const int le = sm_le[k];
            if (le < 0) continue;
            const float inv = sm_inv[k];
            const float w   = sm_rw[k];
            const float4 s4  = *reinterpret_cast<const float4*>(route_in + (size_t)(base + k) * H + c);
            const float4 sc4 = *reinterpret_cast<const float4*>(expert_scale + (size_t)le * H + c);
            const float v0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(s4.x, inv), sc4.x)));
            const float v1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(s4.y, inv), sc4.y)));
            const float v2 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(s4.z, inv), sc4.z)));
            const float v3 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(s4.w, inv), sc4.w)));
            acc.x = __fmaf_rn(w, v0, acc.x);
            acc.y = __fmaf_rn(w, v1, acc.y);
            acc.z = __fmaf_rn(w, v2, acc.z);
            acc.w = __fmaf_rn(w, v3, acc.w);
        }
        *reinterpret_cast<float4*>(dst + c) = acc;
    }
}
