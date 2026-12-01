// =============================================================================
// kernels/gpu_naive_draft.cu — the Naive-N0.5-Flash DSpark drafter round on the GPU
// (PLAN/NAIVE_N05_PORT.md §1.2, stage S8). Loaded by src/naive/drafter_gpu.rs only.
//
// The drafter is NOT quantized (bf16 checkpoint): every weight lives on the device as plain f16
// (bf16 -> f16 at load; the loader counts any value outside the f16 range). The semantics are those
// of the CPU reference `naive::drafter_cpu::CpuDrafter::round` (itself gated against the HF modules).
//
// Rounding points (every other value is f32):
//   * the GEMM inputs: normed activations, the tap concat (fc input), silu(g)*u, the final hidden
//     going to the lm_head — f16 (single rounding from f32);
//   * q / k / v after q/k RMSNorm + rope — f16 (the K/V ring holds f16);
//   * the attention output (o_proj input) — f16;
//   * the base logits — f16 (that is what the target's lm_head chain produces);
//   * GEMM accumulation is fp32 (mma.sync f16 x f16 -> f32), split-K partials summed in a FIXED
//     order by the combine kernels (batch / run invariant, no atomics).
//   The residual stream, the norms, softmax, the Markov bias, the corrected logits and the
//   confidence logit stay f32.
//
// Target: sm_121 baseline (fp16 mma.m16n8k16, shuffles). M (rows) is small: <= 16 for a round,
// up to 128 per launch for the context append (MT m16-tiles per warp share one weight load).
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif
extern "C" __global__ void nd_kernel_build_id(unsigned long long* out) { *out = KERNEL_BUILD_ID; }

// PDL entry (same contract as gpu_naive.cu: no-ops on a plain launch).
#define NV_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); \
                            asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)

__device__ __forceinline__ float nv_h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ __half nv_f2h(float f) { return __float2half_rn(f); }

// Weights are read exactly once per round: stream them past L1.
__device__ __forceinline__ uint4 nd_ld_stream(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void nd_mma(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// Small-M dense GEMM: part[ks][M][N] (f32) = X f16 [M][K] . W f16 [N][K]^T over K-chunk ks.
// One warp = one n8 column tile x MT m16 row tiles x one K chunk. grid (N/8/ND_WPB, KS), block
// ND_WPB*32. K % 128 == 0 per chunk (kchunk % 128 == 0), N % 8 == 0, X rows >= M read as zero.
//
// Why the K permutation: the m16n8k16 B fragment wants, per thread (g = lane/4, t = lane%4),
// W[n0+g][k0+2t+{0,1}] and W[n0+g][k0+2t+8+{0,1}] — 4-byte scattered loads. A dot product does not
// care about the ORDER of k, so the 32 k of one load step are relabelled: thread t reads the 16
// contiguous bytes W[n0+g][k0+8t .. 8t+7] (one 128-bit load) and the two mma k16 steps take halves
// {0..3} and {4..7} of it. The A fragment is loaded with the SAME relabelling (X[row][k0+8t..]), so
// every product pairs the same physical k on both sides. Fixed k order per thread + fixed shuffle-
// free mma reduction => deterministic.
// ---------------------------------------------------------------------------
#define ND_WPB 4

template <int MT>
__device__ __forceinline__ void nd_gemm_body(const __half* __restrict__ W, const __half* __restrict__ X,
                                             float* __restrict__ part, int M, int K, int N, int kchunk) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * ND_WPB + warp) * 8;
    if (n0 >= N) return;
    const int g = lane >> 2, t = lane & 3;
    const int kb = blockIdx.y * kchunk;
    const __half* wrow = W + (size_t)(n0 + g) * K + kb + t * 8;
    float c[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) { c[mt][0] = c[mt][1] = c[mt][2] = c[mt][3] = 0.f; }
    for (int k = 0; k < kchunk; k += 128) {
        uint4 b[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) b[u] = nd_ld_stream(wrow + k + 32 * u);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int ra = mt * 16 + g, rb = ra + 8;
            const __half* xa = X + (size_t)ra * K + kb + k + t * 8;
            const __half* xb = X + (size_t)rb * K + kb + k + t * 8;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 z = make_uint4(0, 0, 0, 0);
                const uint4 a0 = ra < M ? __ldg((const uint4*)(xa + 32 * u)) : z;
                const uint4 a1 = rb < M ? __ldg((const uint4*)(xb + 32 * u)) : z;
                nd_mma(c[mt], a0.x, a1.x, a0.y, a1.y, b[u].x, b[u].y);
                nd_mma(c[mt], a0.z, a1.z, a0.w, a1.w, b[u].z, b[u].w);
            }
        }
    }
    float* p = part + (size_t)blockIdx.y * M * N;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ra = mt * 16 + g, rb = ra + 8, col = n0 + 2 * t;
        if (ra < M) { p[(size_t)ra * N + col] = c[mt][0]; p[(size_t)ra * N + col + 1] = c[mt][1]; }
        if (rb < M) { p[(size_t)rb * N + col] = c[mt][2]; p[(size_t)rb * N + col + 1] = c[mt][3]; }
    }
}

#define ND_GEMM(MT) \
extern "C" __global__ void __launch_bounds__(ND_WPB * 32) nd_gemm_m##MT(const __half* __restrict__ W, const __half* __restrict__ X, \
        float* __restrict__ part, int M, int K, int N, int kchunk) { \
    NV_PDL_ENTRY(); nd_gemm_body<MT>(W, X, part, M, K, N, kchunk); }
ND_GEMM(1)
ND_GEMM(2)
ND_GEMM(4)
ND_GEMM(8)

// ---- split-K combine: r = sum_{s < KS} part[s][i] (fixed order); add != 0: out32[i] += r, else
// out32[i] = r (out32 may be null); out16 (may be null) = f16(final value). grid-stride, block 256.
extern "C" __global__ void nd_combine(const float* __restrict__ part, int KS, long long MN,
                                      float* __restrict__ out32, __half* __restrict__ out16, int add) {
    NV_PDL_ENTRY();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < MN; i += (long long)gridDim.x * blockDim.x) {
        float r = 0.f;
        for (int s = 0; s < KS; ++s) r += part[s * MN + i];
        if (add) r += out32[i];
        if (out32) out32[i] = r;
        if (out16) out16[i] = nv_f2h(r);
    }
}

// ---- combine of the fused gate|up GEMM (N = 2I: gate cols [0, I), up cols [I, 2I)) straight into
// the down_proj input: act f16 [M][I] = f16(silu(g) * u), g/u the f32 split-K sums.
extern "C" __global__ void nd_combine_silu(const float* __restrict__ part, int KS, int M, int I, __half* __restrict__ act) {
    NV_PDL_ENTRY();
    const long long MN = (long long)M * 2 * I;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (long long)M * I; i += (long long)gridDim.x * blockDim.x) {
        const long long m = i / I, n = i % I;
        float gs = 0.f, us = 0.f;
        for (int s = 0; s < KS; ++s) { gs += part[s * MN + m * 2 * I + n]; us += part[s * MN + m * 2 * I + I + n]; }
        act[i] = nv_f2h(gs / (1.f + __expf(-gs)) * us);
    }
}

// ---- block-wide f32 sum (blockDim.x a multiple of 32, <= 1024); `red` >= 32 floats.
__device__ __forceinline__ float nd_block_sum(float v, float* red) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < nw; ++w) s += red[w];   // every thread, same fixed order
    return s;
}
// ---- RMSNorm (Qwen3 / Llama): y = x * rsqrt(mean(x^2) + eps) * w; x f32 [M][H], w f32 [H].
// out16 f16 [M][H] (the next GEMM's input), out32 (may be null) the same values unrounded (the
// final hidden feeds the confidence head in f32, as the reference does). grid (M), block 256.
extern "C" __global__ void nd_rmsnorm(__half* __restrict__ out16, float* __restrict__ out32, const float* __restrict__ x,
                                      const float* __restrict__ w, int H, float eps) {
    NV_PDL_ENTRY();
    __shared__ float red[32];
    const int m = blockIdx.x;
    const float* xr = x + (size_t)m * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(nd_block_sum(ss, red) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float y = xr[i] * inv * w[i];
        if (out16) out16[(size_t)m * H + i] = nv_f2h(y);
        if (out32) out32[(size_t)m * H + i] = y;
    }
}

// ---- Fused residual add + RMSNorm for drafter backbone: x[m][i] += part[m][i]; out16/out32 = rmsnorm(x[m], w, eps).
extern "C" __global__ void nd_add_rmsnorm(__half* __restrict__ out16, float* __restrict__ out32,
                                          float* __restrict__ x, const float* __restrict__ part,
                                          const float* __restrict__ w, int H, float eps) {
    NV_PDL_ENTRY();
    __shared__ float red[32];
    const int m = blockIdx.x;
    float* xr = x + (size_t)m * H;
    const float* pr = part + (size_t)m * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xr[i] + pr[i];
        xr[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(nd_block_sum(ss, red) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float y = xr[i] * inv * w[i];
        if (out16) out16[(size_t)m * H + i] = nv_f2h(y);
        if (out32) out32[(size_t)m * H + i] = y;
    }
}

// ---- one target tap (f32 rows at pitch src_stride) -> its column block of the fc input
// dst f16 [rows][dst_stride] at column col_off (rounding point: the fc input). grid (rows), block 256.
extern "C" __global__ void nd_tap_f16(__half* __restrict__ dst, const float* __restrict__ src, long long src_stride,
                                      int dst_stride, int col_off, int H) {
    NV_PDL_ENTRY();
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        dst[(size_t)r * dst_stride + col_off + i] = nv_f2h(src[r * src_stride + i]);
}

__device__ __constant__ double ND_ROPE_INV_1E4_128[64] = {
    1.00000000000000000e+00, 8.65964323360065347e-01, 7.49894209332455874e-01, 6.49381631576211316e-01,
    5.62341325190349073e-01, 4.86967525165863113e-01, 4.21696503428582226e-01, 3.65174127254837722e-01,
    3.16227766016837941e-01, 2.73841963426436130e-01, 2.37137370566165517e-01, 2.05352502645714613e-01,
    1.77827941003892293e-01, 1.53992652605949187e-01, 1.33352143216332403e-01, 1.15478198468945817e-01,
    1.00000000000000006e-01, 8.65964323360065291e-02, 7.49894209332455791e-02, 6.49381631576211316e-02,
    5.62341325190349114e-02, 4.86967525165863113e-02, 4.21696503428582239e-02, 3.65174127254837694e-02,
    3.16227766016837913e-02, 2.73841963426436144e-02, 2.37137370566165538e-02, 2.05352502645714599e-02,
    1.77827941003892293e-02, 1.53992652605949194e-02, 1.33352143216332406e-02, 1.15478198468945813e-02,
    1.00000000000000002e-02, 8.65964323360065430e-03, 7.49894209332455791e-03, 6.49381631576211298e-03,
    5.62341325190349097e-03, 4.86967525165863096e-03, 4.21696503428582292e-03, 3.65174127254837711e-03,
    3.16227766016837939e-03, 2.73841963426436127e-03, 2.37137370566165538e-03, 2.05352502645714599e-03,
    1.77827941003892275e-03, 1.53992652605949203e-03, 1.33352143216332406e-03, 1.15478198468945813e-03,
    1.00000000000000002e-03, 8.65964323360065387e-04, 7.49894209332455856e-04, 6.49381631576211342e-04,
    5.62341325190349097e-04, 4.86967525165863096e-04, 4.21696503428582237e-04, 3.65174127254837700e-04,
    3.16227766016837939e-04, 2.73841963426436105e-04, 2.37137370566165538e-04, 2.05352502645714610e-04,
    1.77827941003892270e-04, 1.53992652605949192e-04, 1.33352143216332395e-04, 1.15478198468945822e-04,
};

// ---- full-dim NeoX rotary on one head held in smem f32 (rotate_half pairs (d, d + hd/2)), angle
// from double-precision sincos of pos * theta^(-2d/hd) (gpu_naive.cu's form: exact at 1M positions).
__device__ __forceinline__ void nd_rope_smem(float* v, int pos, float theta, int hd) {
    const int half = hd >> 1;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        const double inv = (hd == 128 && theta == 10000.0f) ? ND_ROPE_INV_1E4_128[d] : pow((double)theta, -(2.0 * d) / (double)hd);
        double sn, cs;
        sincos((double)pos * inv, &sn, &cs);
        const float c = (float)cs, s = (float)sn;
        const float x1 = v[d], x2 = v[d + half];
        v[d] = x1 * c - x2 * s;
        v[d + half] = x2 * c + x1 * s;
    }
    __syncthreads();
}

// per-head RMSNorm (weight [hd]) + rope of src f32 [hd] -> dst f16 [hd]; block of >= hd/2 threads
__device__ __forceinline__ void nd_head_norm_rope(__half* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ w,
                                                  int hd, float eps, int pos, float theta, float* sv, float* red) {
    float ss = 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { const float v = src[d]; sv[d] = v; ss += v * v; }
    const float inv = rsqrtf(nd_block_sum(ss, red) / (float)hd + eps);   // (the sum's syncs publish sv)
    for (int d = threadIdx.x; d < hd; d += blockDim.x) sv[d] = sv[d] * inv * w[d];
    __syncthreads();
    nd_rope_smem(sv, pos, theta, hd);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) dst[d] = nv_f2h(sv[d]);
}

// ---- context rows -> one layer's K/V ring: raw f32 [rows][2*kv*hd] (k cols then v cols) at
// positions pos0 + r; k: k_norm + rope at its position; slot = pos & (S-1); ring kc/vc f16
// [S][kv][hd]. grid (rows * kv), block 64 (hd <= 128).
extern "C" __global__ void nd_ctx_kv(__half* __restrict__ kc, __half* __restrict__ vc, const float* __restrict__ raw,
                                     const float* __restrict__ kn, int pos0, int kv, int hd, int S, float eps, float theta) {
    NV_PDL_ENTRY();
    __shared__ float sv[128];
    __shared__ float red[32];
    const int r = blockIdx.x / kv, g = blockIdx.x % kv;
    const int p = pos0 + r;
    const int slot = p & (S - 1);
    const float* kr = raw + (size_t)r * 2 * kv * hd + g * hd;
    const float* vr = kr + kv * hd;
    nd_head_norm_rope(kc + ((size_t)slot * kv + g) * hd, kr, kn, hd, eps, p, theta, sv, red);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) vc[((size_t)slot * kv + g) * hd + d] = nv_f2h(vr[d]);
}

// ---- block rows: x f32 [n][H] = anchor embedding (target table, bf16 bits) then the learned mask
// embedding (f32) for rows 1..n-1; tok[0] = anchor (the Markov chain's first `prev`). grid (n), block 256.
extern "C" __global__ void nd_block_init(float* __restrict__ x, const unsigned short* __restrict__ embed,
                                         const float* __restrict__ mask, int* __restrict__ tok, int anchor, int H) {
    NV_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m == 0 && threadIdx.x == 0) tok[0] = anchor;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        x[(size_t)m * H + i] = m == 0 ? __uint_as_float((unsigned)embed[(size_t)anchor * H + i] << 16) : mask[i];
}

// ---- block q/k/v: raw f32 [n][(nh + 2 kv) * hd] (q | k | v cols) -> q16 [n][nh][hd], kb16/vb16
// [n][kv][hd]; q/k: per-head RMSNorm + rope at position t + i. grid (n * (nh + 2 kv)), block 64.
extern "C" __global__ void nd_block_qkv(__half* __restrict__ q16, __half* __restrict__ kb16, __half* __restrict__ vb16,
                                        const float* __restrict__ raw, const float* __restrict__ qn, const float* __restrict__ kn,
                                        int t, int nh, int kv, int hd, float eps, float theta) {
    NV_PDL_ENTRY();
    __shared__ float sv[128];
    __shared__ float red[32];
    const int per = nh + 2 * kv;
    const int i = blockIdx.x / per, h = blockIdx.x % per;
    const float* src = raw + (size_t)i * per * hd + (size_t)h * hd;
    if (h < nh) {
        nd_head_norm_rope(q16 + ((size_t)i * nh + h) * hd, src, qn, hd, eps, t + i, theta, sv, red);
    } else if (h < nh + kv) {
        nd_head_norm_rope(kb16 + ((size_t)i * kv + (h - nh)) * hd, src, kn, hd, eps, t + i, theta, sv, red);
    } else {
        __half* dst = vb16 + ((size_t)i * kv + (h - nh - kv)) * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) dst[d] = nv_f2h(src[d]);
    }
}

// ---- the block's attention, NON-causal within the block (dflash_config.causal = false):
// query row i (position t + i) sees the context keys p in [max(0, t+i-W+1), t) from the ring and ALL
// n block keys; softmax(q.k * scale) . V; out f16 [n][nh][hd].
//
// Split-K (flash-decoding) over the key list of the WHOLE block: key j < nctx0 is ring position
// lo0 + j (lo0 = row 0's window start, the earliest any row sees), key j >= nctx0 is block row
// j - nctx0. One CTA = one kv group x one chunk of <= ND_CH keys, for ALL n rows x gqa heads of that
// group: every K/V row is read from L2 once per round instead of once per (row, head) (the first
// version, a CTA per (head, row), spent 0.44 ms a layer re-reading the ring 56 times).
// Rows whose window starts later mask the chunk's early context keys. Partials per (query, chunk):
// running max m, sum l, unnormalized acc[hd]; nd_attn_combine merges the chunks in fixed order.
// part layout (Q = n*nh queries, qid = i*nh + h, ns = gridDim.y): acc [Q][ns][hd], m [Q][ns], l [Q][ns].
// geo = nh | kv << 8 | hd << 16. grid (kv, ns), block 256, dynamic smem 2*ND_CH*(hd+8) halves +
// (n*gqa)*ND_CH floats.
#define ND_CH 32
extern "C" __global__ void __launch_bounds__(256)
nd_attn_part(float* __restrict__ part, const __half* __restrict__ q16, const __half* __restrict__ kc, const __half* __restrict__ vc,
             const __half* __restrict__ kb16, const __half* __restrict__ vb16, int t, int n, int geo, int S, int W, float scale) {
    NV_PDL_ENTRY();
    extern __shared__ float sm[];
    const int nh = geo & 0xFF, kv = (geo >> 8) & 0xFF, hd = geo >> 16;
    const int gqa = nh / kv, g = blockIdx.x, ns = gridDim.y, sp = blockIdx.y;
    const int lo0 = max(0, t - W + 1);
    const int nctx0 = t - lo0;
    const int L = nctx0 + n;
    const int chunk = (L + ns - 1) / ns;
    const int j0 = sp * chunk, cn = max(0, min(chunk, L - j0));
    const int pitch = hd + 8;                      // padded smem rows: 16-B reads of different rows spread over banks
    __half* ks = (__half*)sm;
    __half* vs = ks + ND_CH * pitch;
    float* sc = (float*)(vs + ND_CH * pitch);      // [Qg][ND_CH]
    const int Qg = n * gqa;
    for (int e = threadIdx.x; e < cn * (hd / 8); e += blockDim.x) {
        const int kk = e / (hd / 8), c8 = (e % (hd / 8)) * 8;
        const int j = j0 + kk;
        const size_t off = j < nctx0 ? ((size_t)((lo0 + j) & (S - 1)) * kv + g) * hd : ((size_t)(j - nctx0) * kv + g) * hd;
        const __half* kr = j < nctx0 ? kc : kb16;
        const __half* vr = j < nctx0 ? vc : vb16;
        *(uint4*)(ks + kk * pitch + c8) = *(const uint4*)(kr + off + c8);
        *(uint4*)(vs + kk * pitch + c8) = *(const uint4*)(vr + off + c8);
    }
    __syncthreads();
    // scores (q from global/L1: Qg rows of hd halves)
    for (int e = threadIdx.x; e < Qg * ND_CH; e += blockDim.x) {
        const int qq = e / ND_CH, kk = e % ND_CH;
        const int i = qq / gqa, h = g * gqa + qq % gqa;
        float s = -INFINITY;
        const int j = j0 + kk;
        if (kk < cn && (j >= nctx0 || lo0 + j >= max(0, t + i - W + 1))) {
            const __half* qr = q16 + ((size_t)i * nh + h) * hd;
            float a = 0.f;
            for (int d = 0; d < hd; d += 8) {
                const uint4 qa = __ldg((const uint4*)(qr + d));
                const uint4 ka = *(const uint4*)(ks + kk * pitch + d);
                const __half2* q2 = (const __half2*)&qa;
                const __half2* k2 = (const __half2*)&ka;
                #pragma unroll
                for (int u = 0; u < 4; ++u) { const float2 x = __half22float2(q2[u]), y = __half22float2(k2[u]); a += x.x * y.x + x.y * y.y; }
            }
            s = a * scale;
        }
        sc[qq * ND_CH + kk] = s;
    }
    __syncthreads();
    const int Q = n * nh;
    float* pacc = part;
    float* pm = part + (size_t)Q * ns * hd;
    float* pl = pm + (size_t)Q * ns;
    for (int qq = threadIdx.x; qq < Qg; qq += blockDim.x) {
        float m = -INFINITY;
        for (int kk = 0; kk < ND_CH; ++kk) m = fmaxf(m, sc[qq * ND_CH + kk]);
        float l = 0.f;
        for (int kk = 0; kk < ND_CH; ++kk) {
            const float p = m == -INFINITY ? 0.f : __expf(sc[qq * ND_CH + kk] - m);   // masked -> 0
            sc[qq * ND_CH + kk] = p; l += p;
        }
        const int qid = (qq / gqa) * nh + g * gqa + qq % gqa;
        pm[(size_t)qid * ns + sp] = m;
        pl[(size_t)qid * ns + sp] = l;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < Qg * hd; e += blockDim.x) {
        const int qq = e / hd, d = e % hd;
        float a = 0.f;
        for (int kk = 0; kk < cn; ++kk) a += sc[qq * ND_CH + kk] * nv_h2f(vs[kk * pitch + d]);
        const int qid = (qq / gqa) * nh + g * gqa + qq % gqa;
        pacc[((size_t)qid * ns + sp) * hd + d] = a;
    }
}

// ---- merge the key chunks: out f16 [Q][hd] = sum_s acc_s e^(m_s - M) / sum_s l_s e^(m_s - M), chunks
// in fixed order, fully-masked chunks (m = -inf) skipped. grid (Q), block hd.
extern "C" __global__ void nd_attn_combine(__half* __restrict__ out, const float* __restrict__ part, int Q, int ns, int hd) {
    NV_PDL_ENTRY();
    const int qid = blockIdx.x, d = threadIdx.x;
    const float* pm = part + (size_t)Q * ns * hd;
    const float* pl = pm + (size_t)Q * ns;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pm[(size_t)qid * ns + s]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float m = pm[(size_t)qid * ns + s];
        if (m == -INFINITY) continue;
        const float w = __expf(m - M);
        l += pl[(size_t)qid * ns + s] * w;
        a += part[((size_t)qid * ns + s) * hd + d] * w;
    }
    out[(size_t)qid * hd + d] = nv_f2h(a / l);
}

// Sampled-draft scratch layout inside the persistent `smb` buffer (must match QROWS/QB in
// drafter_gpu.rs): QROWS full-vocabulary q rows, then the per-block softmax max / sum-exp partials.
#define ND_QMARK 16
#define ND_QB 1024
// ---- Markov stage, row i, scan: corrected[j] = logits16[i][j] + markov_w2[j] . markov_w1[prev]
// (prev = tok[i]); per block the (max, argmax) over its rows -> pv/pi[blockIdx.x]. Ties keep the
// LOWEST id (the reference's strict `>` fold). The rank r is split over gs = r/8 lanes (one 128-bit
// load each), 32/gs rows per warp step. grid (nb), block 256.
//
// SAMPLED DRAFT (T > 0 and qs != null; work item A of PLAN/NAIVE_DRAFT2_PROMPT_2026-10-19.md): the
// same corrected logit scaled by 1/T is written to qs[i*V + j] -- the drafter's FULL-vocabulary q
// row, which the verify side needs for the ratio test and the residual -- accumulated into a
// per-block softmax (max, sum-exp) -> mxs/qsum, and the pick becomes a Gumbel-max draw
// d_j ~ softmax(corrected/T). T <= 0 keeps the greedy body bit-for-bit (no qs write, no sums).
__device__ __forceinline__ void nd_argmax_merge(float& v, int& ix, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
}
// splitmix64 / Gumbel: the same streams gpu_naive.cu draws, duplicated because each .cu is its own
// module (a distinct constant keeps the two modules' draws independent).
__device__ __forceinline__ unsigned long long nd_splitmix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float nd_gumbel(unsigned long long seed, int v, int row) {
    const unsigned long long r = nd_splitmix(seed ^ ((unsigned long long)v * 0xD1B54A32D192ED03ull)
                                                  ^ ((unsigned long long)(row + 1) << 48));
    const float u = ((float)(r >> 40) + 0.5f) * (1.f / 16777216.f);   // (0, 1)
    return -__logf(-__logf(u));
}
// online softmax merge: S holds the sum of exp(x - M) over the values merged so far
__device__ __forceinline__ void nd_merge_ms(float& M, float& S, float m2, float s2) {
    if (!(s2 > 0.f)) return;
    if (!(S > 0.f)) { M = m2; S = s2; return; }
    const float nm = fmaxf(M, m2);
    S = S * __expf(M - nm) + s2 * __expf(m2 - nm);
    M = nm;
}
extern "C" __global__ void __launch_bounds__(256)
nd_markov_scan(float* __restrict__ pv, int* __restrict__ pi, float* __restrict__ smb,
               const __half* __restrict__ logits16, const __half* __restrict__ w1,
               const __half* __restrict__ w2, const int* __restrict__ tok,
               int i, long long vv, int r, float T, unsigned long long rng) {
    NV_PDL_ENTRY();
    // vv = (v0 << 32) | V: this rank's vocabulary slice [v0, v0 + V) (the whole vocabulary at world 1).
    // logits16 / w2 / qrow are indexed by the LOCAL j; the argmax carries the GLOBAL id j + v0.
    const int V = (int)(vv & 0xffffffffll), v0 = (int)(vv >> 32);
    __shared__ float e[256];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ float smx[8], ssu[8];
    const int prev = tok[i];
    for (int k = threadIdx.x; k < r; k += blockDim.x) e[k] = nv_h2f(w1[(size_t)prev * r + k]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gs = r >> 3, rpw = 32 / gs;          // lanes per row, rows per warp step
    const int sub = lane / gs, gl = lane % gs;
    float ev[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) ev[k] = e[gl * 8 + k];
    const __half* lrow = logits16 + (size_t)i * V;
    const bool smp = (T > 0.f) && (smb != nullptr);
    const float inv = smp ? (1.f / T) : 0.f;
    float* qrow = smp ? smb + (size_t)i * V : nullptr;
    float* mxs = smp ? smb + (size_t)ND_QMARK * V : nullptr;
    float* qsum = smp ? mxs + ND_QB : nullptr;
    float best = -INFINITY; int bix = 0x7fffffff;
    float M = -INFINITY, S = 0.f;
    const int step = gridDim.x * 8 * rpw;
    for (int j0 = (blockIdx.x * 8 + warp) * rpw; j0 < V; j0 += step) {
        const int j = j0 + sub;
        float s = 0.f;
        if (j < V) {
            const uint4 u = nd_ld_stream(w2 + (size_t)j * r + gl * 8);
            const __half2* h2 = (const __half2*)&u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h2[k]); s += f.x * ev[2 * k] + f.y * ev[2 * k + 1]; }
        }
        for (int o = gs >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (j < V && gl == 0) {
            const float base = nv_h2f(lrow[j]) + s;
            if (smp) {
                const float x = base * inv;
                qrow[j] = x;
                if (x > M) { S = S * __expf(M - x) + 1.f; M = x; }
                else S += __expf(x - M);
                nd_argmax_merge(best, bix, x + nd_gumbel(rng, j + v0, i), j + v0);
            } else {
                nd_argmax_merge(best, bix, base, j + v0);
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, best, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bix, o);
        nd_argmax_merge(best, bix, v2, i2);
        if (smp) nd_merge_ms(M, S, __shfl_xor_sync(0xffffffffu, M, o), __shfl_xor_sync(0xffffffffu, S, o));
    }
    if (lane == 0) { rv[warp] = best; ri[warp] = bix; if (smp) { smx[warp] = M; ssu[warp] = S; } }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = rv[0]; int bi = ri[0];
        for (int w = 1; w < 8; ++w) nd_argmax_merge(b, bi, rv[w], ri[w]);
        pv[blockIdx.x] = b; pi[blockIdx.x] = bi;
        if (smp) {
            float M2 = smx[0], S2 = ssu[0];
            for (int w = 1; w < 8; ++w) nd_merge_ms(M2, S2, smx[w], ssu[w]);
            mxs[blockIdx.x] = M2; qsum[blockIdx.x] = S2;
        }
    }
}

// ---- Markov stage, row i, pick: tok[i+1] = the argmax over the scan partials; confidence[i] =
// sigmoid(b + w[:H] . hidden32[i] + w[H:] . markov_w1[prev]) with prev = tok[i] (the reference
// scores position i with the embedding it was conditioned on); cw == null: no confidence head.
// grid (1), block 256.
extern "C" __global__ void __launch_bounds__(256)
nd_markov_pick(int* __restrict__ tok, float* __restrict__ conf, const float* __restrict__ pv, const int* __restrict__ pi, int nb,
               const float* __restrict__ hidden32, const __half* __restrict__ w1, const float* __restrict__ cw, float cb,
               int i, int H, int r) {
    NV_PDL_ENTRY();
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ float red[32];
    float best = -INFINITY; int bix = 0x7fffffff;
    for (int k = threadIdx.x; k < nb; k += blockDim.x) nd_argmax_merge(best, bix, pv[k], pi[k]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, best, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bix, o);
        nd_argmax_merge(best, bix, v2, i2);
    }
    if (lane == 0) { rv[warp] = best; ri[warp] = bix; }
    __syncthreads();
    const int prev = tok[i];
    if (cw) {
        float s = 0.f;
        for (int k = threadIdx.x; k < H; k += blockDim.x) s += cw[k] * hidden32[(size_t)i * H + k];
        for (int k = threadIdx.x; k < r; k += blockDim.x) s += cw[H + k] * nv_h2f(w1[(size_t)prev * r + k]);
        s = nd_block_sum(s, red) + cb;
        if (threadIdx.x == 0) conf[i] = 1.f / (1.f + __expf(-s));
    }
    if (threadIdx.x == 0) {
        float b = rv[0]; int bi = ri[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) nd_argmax_merge(b, bi, rv[w], ri[w]);
        tok[i + 1] = bi;
    }
}

// Sampled draft, the normalisation fold for row i: the scan and pick above leave per-block softmax
// partials (max, sum-exp) at smb[ND_QMARK*V ..], which this kernel folds once (cheap: a few hundred
// iterations on one thread) into qstat[i] = (global max, Z), i.e. q_i(v) = exp(smb[i*V + v] - max)/Z.
// A separate kernel rather than extra args on nd_markov_pick: cudarc only launches 12-tuples.
// ---- work item B (sharded drafter) helpers ----
// scatter this rank's column block of a row-major f32 matrix into the exchange buffer: dst [m][H] gets
// src [m][hl] at columns [c0, c0 + hl) and ZEROS elsewhere, so an fp32 sum all-reduce is an all-gather.
// grid (m), block 256.
extern "C" __global__ void nd_scatter_cols(float* __restrict__ dst, const float* __restrict__ src, int m, int H, int hl, int c0) {
    NV_PDL_ENTRY();
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const int k = i - c0;
        dst[(size_t)r * H + i] = (k >= 0 && k < hl) ? src[(size_t)r * hl + k] : 0.f;
    }
}
// fold this rank's scan partials (pv/pi [nb]) into its slot of the exchange buffer xch [world][2] =
// (best, (float)global id), other slots zero (the all-reduce then gathers every rank's best). grid (1), block 256.
extern "C" __global__ void __launch_bounds__(256)
nd_markov_fold(const float* __restrict__ pv, const int* __restrict__ pi, int nb, float* __restrict__ xch, int rank, int world) {
    NV_PDL_ENTRY();
    __shared__ float rv[8];
    __shared__ int ri[8];
    float best = -INFINITY; int bix = 0x7fffffff;
    for (int k = threadIdx.x; k < nb; k += blockDim.x) nd_argmax_merge(best, bix, pv[k], pi[k]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, best, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bix, o);
        nd_argmax_merge(best, bix, v2, i2);
    }
    if (lane == 0) { rv[warp] = best; ri[warp] = bix; }
    __syncthreads();
    if (threadIdx.x < 2 * world) xch[threadIdx.x] = 0.f;
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = rv[0]; int bi = ri[0];
        for (int w = 1; w < 8; ++w) nd_argmax_merge(b, bi, rv[w], ri[w]);
        xch[2 * rank] = b; xch[2 * rank + 1] = (float)bi;    // ids < 2^24: exact as a float
    }
}
// the gathered slots back into (pv, pi) [world] for nd_markov_pick (nb = world). grid (1), block 32.
extern "C" __global__ void nd_markov_unpack(const float* __restrict__ xch, int world, float* __restrict__ pv, int* __restrict__ pi) {
    NV_PDL_ENTRY();
    const int k = threadIdx.x;
    if (k < world) { pv[k] = xch[2 * k]; pi[k] = (int)xch[2 * k + 1]; }
}

extern "C" __global__ void __launch_bounds__(32)
nd_markov_qnorm(const float* __restrict__ smb, int nb, int i, int V, float* __restrict__ qstat) {
    NV_PDL_ENTRY();
    if (threadIdx.x != 0 || smb == nullptr) return;
    const float* mxs = smb + (size_t)ND_QMARK * V;
    const float* qsum = mxs + ND_QB;
    float M = -INFINITY;
    for (int k = 0; k < nb; ++k) M = fmaxf(M, mxs[k]);
    float S = 0.f;
    for (int k = 0; k < nb; ++k) if (qsum[k] > 0.f) S += qsum[k] * __expf(mxs[k] - M);
    qstat[2 * i] = M; qstat[2 * i + 1] = S;
}

// =============================================================================
// Wave 1B: Device-parameterized CUDA-graphable drafter kernels.
// params[0] = anchor, params[1] = t, params[2] = pos0.
// kv_ptrs[2 * layer_idx] = kc, kv_ptrs[2 * layer_idx + 1] = vc (supports per-lane ctx swaps!).
// =============================================================================

// Fused multi-tap f32 -> f16 concat: reads tap pointers from device `tap_ptrs[0..nt)`.
// grid (rows * nt), block 256.
extern "C" __global__ void __launch_bounds__(256)
nd_taps_f16_d(__half* __restrict__ dst, const unsigned long long* __restrict__ tap_ptrs, int nt, int pitch, int H) {
    NV_PDL_ENTRY();
    const int r = blockIdx.x / nt;
    const int j = blockIdx.x % nt;
    const float* src = (const float*)tap_ptrs[j];
    const size_t doff = (size_t)r * ((size_t)nt * H) + (size_t)j * H;
    const size_t soff = (size_t)r * pitch;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        dst[doff + i] = nv_f2h(src[soff + i]);
}

// Context K/V write with device `pos0 = params[2]` and indirect `kv_ptrs[2*layer_idx + {0,1}]`.
// grid (rows * kv), block 64.
extern "C" __global__ void __launch_bounds__(64)
nd_ctx_kv_d(const unsigned long long* __restrict__ kv_ptrs, int layer_idx, const float* __restrict__ raw,
            const float* __restrict__ kn, const int* __restrict__ params, int kv, int hd, int S, float eps, float theta) {
    NV_PDL_ENTRY();
    __shared__ float sv[128];
    __shared__ float red[32];
    __half* kc = (__half*)kv_ptrs[2 * layer_idx];
    __half* vc = (__half*)kv_ptrs[2 * layer_idx + 1];
    const int pos0 = params[2];
    const int r = blockIdx.x / kv, g = blockIdx.x % kv;
    const int p = pos0 + r;
    const int slot = p & (S - 1);
    const float* kr = raw + (size_t)r * 2 * kv * hd + g * hd;
    const float* vr = kr + kv * hd;
    nd_head_norm_rope(kc + ((size_t)slot * kv + g) * hd, kr, kn, hd, eps, p, theta, sv, red);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) vc[((size_t)slot * kv + g) * hd + d] = nv_f2h(vr[d]);
}

// Block init with device `anchor = params[0]`. grid (n), block 256.
extern "C" __global__ void __launch_bounds__(256)
nd_block_init_d(float* __restrict__ x, const unsigned short* __restrict__ embed,
                const float* __restrict__ mask, int* __restrict__ tok, const int* __restrict__ params, int H) {
    NV_PDL_ENTRY();
    const int anchor = params[0];
    const int m = blockIdx.x;
    if (m == 0 && threadIdx.x == 0) tok[0] = anchor;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        x[(size_t)m * H + i] = m == 0 ? __uint_as_float((unsigned)embed[(size_t)anchor * H + i] << 16) : mask[i];
}

// Block Q/K/V norm+rope with device `t = params[1]`. grid (n * (nh + 2 kv)), block 64.
extern "C" __global__ void __launch_bounds__(64)
nd_block_qkv_d(__half* __restrict__ q16, __half* __restrict__ kb16, __half* __restrict__ vb16,
               const float* __restrict__ raw, const float* __restrict__ qn, const float* __restrict__ kn,
               const int* __restrict__ params, int nh, int kv, int hd, float eps, float theta) {
    NV_PDL_ENTRY();
    __shared__ float sv[128];
    __shared__ float red[32];
    const int t = params[1];
    const int per = nh + 2 * kv;
    const int i = blockIdx.x / per, h = blockIdx.x % per;
    const float* src = raw + (size_t)i * per * hd + (size_t)h * hd;
    if (h < nh) {
        nd_head_norm_rope(q16 + ((size_t)i * nh + h) * hd, src, qn, hd, eps, t + i, theta, sv, red);
    } else if (h < nh + kv) {
        nd_head_norm_rope(kb16 + ((size_t)i * kv + (h - nh)) * hd, src, kn, hd, eps, t + i, theta, sv, red);
    } else {
        __half* dst = vb16 + ((size_t)i * kv + (h - nh - kv)) * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) dst[d] = nv_f2h(src[d]);
    }
}

// Graph-stable split-K block attention: reads `t = params[1]` and `kc/vc = kv_ptrs[2*layer_idx + {0,1}]`.
// Fixed grid (kv, nsplit_max) where chunk = ND_CH (32); empty splits fast-exit writing pm=-INF, pl=0.
extern "C" __global__ void __launch_bounds__(256)
nd_attn_part_d(float* __restrict__ part, const __half* __restrict__ q16,
               const unsigned long long* __restrict__ kv_ptrs, int layer_idx,
               const __half* __restrict__ kb16, const __half* __restrict__ vb16,
               const int* __restrict__ params, int n, int geo, int S, int W, float scale) {
    NV_PDL_ENTRY();
    extern __shared__ float sm[];
    const int nh = geo & 0xFF, kv = (geo >> 8) & 0xFF, hd = geo >> 16;
    const int gqa = nh / kv, g = blockIdx.x, ns = gridDim.y, sp = blockIdx.y;
    const int t = params[1];
    const int lo0 = max(0, t - W + 1);
    const int nctx0 = t - lo0;
    const int L = nctx0 + n;
    const int j0 = sp * ND_CH;
    const int cn = max(0, min(ND_CH, L - j0));
    const int Qg = n * gqa;
    const int Q = n * nh;
    float* pacc = part;
    float* pm = part + (size_t)Q * ns * hd;
    float* pl = pm + (size_t)Q * ns;
    if (cn <= 0) {
        for (int qq = threadIdx.x; qq < Qg; qq += blockDim.x) {
            const int qid = (qq / gqa) * nh + g * gqa + qq % gqa;
            pm[(size_t)qid * ns + sp] = -INFINITY;
            pl[(size_t)qid * ns + sp] = 0.f;
        }
        return;
    }
    const __half* kc = (const __half*)kv_ptrs[2 * layer_idx];
    const __half* vc = (const __half*)kv_ptrs[2 * layer_idx + 1];
    const int pitch = hd + 8;
    __half* ks = (__half*)sm;
    __half* vs = ks + ND_CH * pitch;
    float* sc = (float*)(vs + ND_CH * pitch);
    for (int e = threadIdx.x; e < cn * (hd / 8); e += blockDim.x) {
        const int kk = e / (hd / 8), c8 = (e % (hd / 8)) * 8;
        const int j = j0 + kk;
        const size_t off = j < nctx0 ? ((size_t)((lo0 + j) & (S - 1)) * kv + g) * hd : ((size_t)(j - nctx0) * kv + g) * hd;
        const __half* kr = j < nctx0 ? kc : kb16;
        const __half* vr = j < nctx0 ? vc : vb16;
        *(uint4*)(ks + kk * pitch + c8) = *(const uint4*)(kr + off + c8);
        *(uint4*)(vs + kk * pitch + c8) = *(const uint4*)(vr + off + c8);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < Qg * ND_CH; e += blockDim.x) {
        const int qq = e / ND_CH, kk = e % ND_CH;
        const int i = qq / gqa, h = g * gqa + qq % gqa;
        float s = -INFINITY;
        const int j = j0 + kk;
        if (kk < cn && (j >= nctx0 || lo0 + j >= max(0, t + i - W + 1))) {
            const __half* qr = q16 + ((size_t)i * nh + h) * hd;
            float a = 0.f;
            for (int d = 0; d < hd; d += 8) {
                const uint4 qa = __ldg((const uint4*)(qr + d));
                const uint4 ka = *(const uint4*)(ks + kk * pitch + d);
                const __half2* q2 = (const __half2*)&qa;
                const __half2* k2 = (const __half2*)&ka;
                #pragma unroll
                for (int u = 0; u < 4; ++u) { const float2 x = __half22float2(q2[u]), y = __half22float2(k2[u]); a += x.x * y.x + x.y * y.y; }
            }
            s = a * scale;
        }
        sc[qq * ND_CH + kk] = s;
    }
    __syncthreads();
    for (int qq = threadIdx.x; qq < Qg; qq += blockDim.x) {
        float m = -INFINITY;
        for (int kk = 0; kk < ND_CH; ++kk) m = fmaxf(m, sc[qq * ND_CH + kk]);
        float l = 0.f;
        for (int kk = 0; kk < ND_CH; ++kk) {
            const float p = m == -INFINITY ? 0.f : __expf(sc[qq * ND_CH + kk] - m);
            sc[qq * ND_CH + kk] = p; l += p;
        }
        const int qid = (qq / gqa) * nh + g * gqa + qq % gqa;
        pm[(size_t)qid * ns + sp] = m;
        pl[(size_t)qid * ns + sp] = l;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < Qg * hd; e += blockDim.x) {
        const int qq = e / hd, d = e % hd;
        float a = 0.f;
        for (int kk = 0; kk < cn; ++kk) a += sc[qq * ND_CH + kk] * nv_h2f(vs[kk * pitch + d]);
        const int qid = (qq / gqa) * nh + g * gqa + qq % gqa;
        pacc[((size_t)qid * ns + sp) * hd + d] = a;
    }
}


// =============================================================================
// Wave 4B: Top-S L2 Shortlist Markov (6 -> 1 RDMA RTT, 6 -> 0 full-vocab w2 scans!).
// 1) nd_markov_top_s: exact 2-byte FP16 radix top-S per row over local logits16[i][0..vl),
//    writes (logit_f32, global_id_f32) into xch[i][rank*S .. (rank+1)*S] (other slots zeroed).
//    grid = (n, 1, 1), block = 256.
// 2) Single 1-RTT RDMA all-reduce of xch[0 .. n * world * S * 2].
// 3) nd_markov_shortlist: 1-CTA kernel running ALL n sequential Markov steps + confidence head
//    in L2 over the M_cand = world * S shortlisted candidates using replicated markov_w2.
//    grid = (1, 1, 1), block = 256.
// =============================================================================
__device__ __forceinline__ uint16_t nd_f16_order_key(uint16_t h) {
    return (h & 0x8000u) ? (uint16_t)(~h) : (uint16_t)(h ^ 0x8000u);
}

extern "C" __global__ void __launch_bounds__(256)
nd_markov_top_s(const __half* __restrict__ logits16, float* __restrict__ xch,
                long long vv, int S, int rank, int world) {
    NV_PDL_ENTRY();
    const int i = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int V = (int)(vv & 0xffffffffll), v0 = (int)(vv >> 32);
    const int m_cand = world * S;
    const uint16_t* lrow = (const uint16_t*)(logits16 + (size_t)i * V);
    float* xrow = xch + (size_t)i * m_cand * 2;
    for (int k = tid; k < m_cand * 2; k += 256) xrow[k] = 0.f;

    __shared__ int s_hist[256];
    __shared__ int s_bhi, s_gt_hi, s_ukey, s_gt, s_need_eq, s_w_gt, s_w_eq;
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < V; j += 256) {
        const uint16_t key = nd_f16_order_key(lrow[j]);
        atomicAdd(&s_hist[key >> 8], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, bhi = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= S) { bhi = b; break; }
            acc += s_hist[b];
        }
        s_bhi = bhi;
        s_gt_hi = acc;
    }
    __syncthreads();
    s_hist[tid] = 0;
    __syncthreads();
    const int bhi = s_bhi;
    for (int j = tid; j < V; j += 256) {
        const uint16_t key = nd_f16_order_key(lrow[j]);
        if ((int)(key >> 8) == bhi) atomicAdd(&s_hist[key & 0xFFu], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = s_gt_hi, blo = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= S) { blo = b; break; }
            acc += s_hist[b];
        }
        s_ukey = (bhi << 8) | blo;
        s_gt = acc;
        s_need_eq = S - acc;
        s_w_gt = 0;
        s_w_eq = 0;
    }
    __syncthreads();
    const int ukey = s_ukey, gt = s_gt, need_eq = s_need_eq;
    float* slot = xrow + (size_t)rank * S * 2;
    for (int j = tid; j < V; j += 256) {
        const uint16_t h = lrow[j];
        const int key = (int)nd_f16_order_key(h);
        if (key > ukey) {
            const int p = atomicAdd(&s_w_gt, 1);
            if (p < S) {
                slot[2 * p + 0] = nv_h2f(__ushort_as_half(h));
                slot[2 * p + 1] = (float)(v0 + j);
            }
        } else if (key == ukey) {
            const int p = atomicAdd(&s_w_eq, 1);
            if (p < need_eq && gt + p < S) {
                slot[2 * (gt + p) + 0] = nv_h2f(__ushort_as_half(h));
                slot[2 * (gt + p) + 1] = (float)(v0 + j);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
nd_markov_shortlist(int* __restrict__ tok, float* __restrict__ conf,
                    const float* __restrict__ xch, const __half* __restrict__ w1,
                    const __half* __restrict__ w2, const float* __restrict__ hidden32,
                    const float* __restrict__ cw, float cb,
                    int n, int m_cand, int H, int r) {
    NV_PDL_ENTRY();
    __shared__ float e[256];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ float red[32];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gs = r >> 3, rpw = 32 / gs;
    const int sub = lane / gs, gl = lane % gs;

    for (int i = 0; i < n; ++i) {
        const int prev = tok[i];
        for (int k = tid; k < r; k += 256) e[k] = nv_h2f(w1[(size_t)prev * r + k]);
        __syncthreads();

        // Confidence head for row i (matches nd_markov_pick exactly)
        if (cw) {
            float sc = 0.f;
            for (int k = tid; k < H; k += 256) sc += cw[k] * hidden32[(size_t)i * H + k];
            for (int k = tid; k < r; k += 256) sc += cw[H + k] * e[k];
            sc = nd_block_sum(sc, red) + cb;
            if (tid == 0) conf[i] = 1.f / (1.f + __expf(-sc));
        }

        float ev[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) ev[k] = e[gl * 8 + k];

        const float* xrow = xch + (size_t)i * m_cand * 2;
        float best = -INFINITY; int bix = 0x7fffffff;
        const int step = 8 * rpw;
        for (int c0 = warp * rpw; c0 < m_cand; c0 += step) {
            const int c = c0 + sub;
            float s = 0.f;
            int id = -1;
            float base = -INFINITY;
            if (c < m_cand) {
                base = xrow[2 * c + 0];
                id = (int)xrow[2 * c + 1];
                if (id >= 0) {
                    const uint4 u = __ldg((const uint4*)(w2 + (size_t)id * r + gl * 8));
                    const __half2* h2 = (const __half2*)&u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f = __half22float2(h2[k]);
                        s += f.x * ev[2 * k] + f.y * ev[2 * k + 1];
                    }
                }
            }
            for (int o = gs >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (c < m_cand && gl == 0 && id >= 0) {
                nd_argmax_merge(best, bix, base + s, id);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, best, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bix, o);
            nd_argmax_merge(best, bix, v2, i2);
        }
        if (lane == 0) { rv[warp] = best; ri[warp] = bix; }
        __syncthreads();
        if (tid == 0) {
            float b = rv[0]; int bi = ri[0];
            for (int w = 1; w < 8; ++w) nd_argmax_merge(b, bi, rv[w], ri[w]);
            tok[i + 1] = bi;
        }
        __syncthreads();
    }
}

// =============================================================================
// Wave 4C: Zero-Spill B32 NVFP4 (4/6-MSE, 0.5625 B/elem) Drafter Backbone GEMM
// Native FP16 activations -> cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + __hmul2 -> m16n8k16 FP16 HMMA!
// In-CTA SMEM split-K reduction (KS in {1, 2, 4, 8}): ZERO DRAM partials, ZERO nd_combine launches!
// Supports grid.y = ceil(M/16) (handles both decode M<=16 and prefill append_context M<=128).
// mode: 0 = store f32 to out32, 1 = add f32 to out32, 2 = fused interleaved gate|up -> f16 silu(g)*u to out16!
// =============================================================================
__device__ __forceinline__ uint2 nd_ldw2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t nd_e4m3_bcast(uint32_t b) {
    uint32_t r;
    const uint16_t v = (uint16_t)((b & 0xFFu) | ((b & 0xFFu) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}
__device__ __forceinline__ void nd_e2m1x8(uint32_t w, uint32_t o[4]) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__)
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(w));
#else
    const uint32_t LUT_LO = 0x3E3C3800u, LUT_HI = 0x46444240u;
    uint32_t mlo, mhi;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mlo) : "r"(LUT_LO), "r"(LUT_HI), "r"(w & 0x7777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mhi) : "r"(LUT_LO), "r"(LUT_HI), "r"((w >> 16) & 0x7777u));
    const uint32_t s = w & 0x88888888u;
    uint32_t r0, r1, r2, r3;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r0) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r1) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r2) : "r"(mhi));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r3) : "r"(mhi));
    o[0] = r0 | ((s << 12) & 0x00008000u) | ((s << 24) & 0x80000000u);
    o[1] = r1 | ((s << 4)  & 0x00008000u) | ((s << 16) & 0x80000000u);
    o[2] = r2 | ((s >> 4)  & 0x00008000u) | ((s << 8)  & 0x80000000u);
    o[3] = r3 | ((s >> 12) & 0x00008000u) | (s & 0x80000000u);
#endif
}
__device__ __forceinline__ uint32_t nd_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

template <int KS>
__device__ __forceinline__ void nd_gemm_nv4_body(
        const uint2* __restrict__ W, const uint16_t* __restrict__ S, const float* __restrict__ GS,
        const __half* __restrict__ X, float* __restrict__ out32, __half* __restrict__ out16,
        int M, int K, int N, int ntiles, int mode) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;
    if (live) {
        const int G = K >> 5, gs = G / KS;
        const int g0 = ks * gs, g1 = g0 + gs;
        const int ra = min(m0 + gid, M - 1);
        const int rb = min(m0 + gid + 8, M - 1);
        const __half* xa = X + (size_t)ra * K + 8 * tig;
        const __half* xb = X + (size_t)rb * K + 8 * tig;
        const uint2* wt = W + (size_t)tile * G * 32 + lane;
        const uint16_t* st = S + (size_t)tile * G * 16 + gid * 2 + (tig >> 1);
        for (int g = g0; g < g1; ++g) {
            const uint2 nib = nd_ldw2(wt + (size_t)g * 32);
            const uint16_t s16 = __ldg(st + (size_t)g * 16);
            const uint32_t f0 = nd_e4m3_bcast(s16 & 0xFFu);
            const uint32_t f1 = nd_e4m3_bcast(s16 >> 8);
            uint32_t b0[4], b1[4];
            nd_e2m1x8(nib.x, b0);
            nd_e2m1x8(nib.y, b1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                b0[i] = nd_hmul2(b0[i], f0);
                b1[i] = nd_hmul2(b1[i], f1);
            }
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(xa + g * 32));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 32));
            nd_mma(acc[0], a0.x, a1.x, a0.y, a1.y, b0[0], b0[1]);
            nd_mma(acc[0], a0.z, a1.z, a0.w, a1.w, b0[2], b0[3]);
            nd_mma(acc[1], a0.x, a1.x, a0.y, a1.y, b1[0], b1[1]);
            nd_mma(acc[1], a0.z, a1.z, a0.w, a1.w, b1[2], b1[3]);
        }
    }
    if constexpr (KS > 1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = red[warp][lane][h * 4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) s += red[warp + j][lane][h * 4 + r];
                acc[h][r] = s;
            }
    }
    if (!live) return;
    const int ra = m0 + gid, rb = m0 + gid + 8;
    if (mode == 2) {
        // Interleaved gate|up: h=0 is gate [8*tile..+7], h=1 is up [8*tile..+7], N = I
        const int col = tile * 8 + 2 * tig;
        const float2 gsg = *reinterpret_cast<const float2*>(&GS[tile * 16 + 2 * tig]);
        const float2 gsu = *reinterpret_cast<const float2*>(&GS[tile * 16 + 8 + 2 * tig]);
        if (ra < M) {
            const float g0 = acc[0][0] * gsg.x, u0 = acc[1][0] * gsu.x;
            const float g1 = acc[0][1] * gsg.y, u1 = acc[1][1] * gsu.y;
            const float y0 = g0 / (1.f + __expf(-g0)) * u0;
            const float y1 = g1 / (1.f + __expf(-g1)) * u1;
            *reinterpret_cast<__half2*>(&out16[(size_t)ra * N + col]) = __floats2half2_rn(y0, y1);
        }
        if (rb < M) {
            const float g0 = acc[0][2] * gsg.x, u0 = acc[1][2] * gsu.x;
            const float g1 = acc[0][3] * gsg.y, u1 = acc[1][3] * gsu.y;
            const float y0 = g0 / (1.f + __expf(-g0)) * u0;
            const float y1 = g1 / (1.f + __expf(-g1)) * u1;
            *reinterpret_cast<__half2*>(&out16[(size_t)rb * N + col]) = __floats2half2_rn(y0, y1);
        }
        return;
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = tile * 16 + 8 * h + 2 * tig;
        const float2 g2 = *reinterpret_cast<const float2*>(&GS[col]);
        if (ra < M) {
            float v0 = acc[h][0] * g2.x, v1 = acc[h][1] * g2.y;
            float2* dst = reinterpret_cast<float2*>(&out32[(size_t)ra * N + col]);
            if (mode == 1) { float2 cur = *dst; v0 += cur.x; v1 += cur.y; }
            *dst = make_float2(v0, v1);
        }
        if (rb < M) {
            float v0 = acc[h][2] * g2.x, v1 = acc[h][3] * g2.y;
            float2* dst = reinterpret_cast<float2*>(&out32[(size_t)rb * N + col]);
            if (mode == 1) { float2 cur = *dst; v0 += cur.x; v1 += cur.y; }
            *dst = make_float2(v0, v1);
        }
    }
}

#define ND_GEMM_NV4(KS) \
extern "C" __global__ void __launch_bounds__(256) \
nd_gemm_nv4_ks##KS(const uint2* __restrict__ W, const uint16_t* __restrict__ S, const float* __restrict__ GS, \
                   const __half* __restrict__ X, float* __restrict__ out32, __half* __restrict__ out16, \
                   int M, int K, int N, int ntiles, int mode) { \
    NV_PDL_ENTRY(); \
    nd_gemm_nv4_body<KS>(W, S, GS, X, out32, out16, M, K, N, ntiles, mode); \
}
ND_GEMM_NV4(1)
ND_GEMM_NV4(2)
ND_GEMM_NV4(4)
ND_GEMM_NV4(8)
