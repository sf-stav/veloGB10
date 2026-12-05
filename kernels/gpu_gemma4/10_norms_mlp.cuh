// 10_norms_mlp.cuh — Gemma 4 embedding gather, Gemma4RMSNorm (output * w, NOT 1 + w),
// fused normrot (Gemma4RMSNorm + up to 3 EXL3 suh*H128 rotations), fused post_norm + residual +
// layer_scalar, fused GeGLU + down_proj rotation, and softcapped vocab-parallel sampler.
#pragma once

// Input embedding gather: out[r][j] = bf16_to_f32(embed[ids[r]][j]) * scale (scale = sqrt(hidden))
extern "C" __global__ void __launch_bounds__(256) g4_embed_scale(
    const __nv_bfloat16* __restrict__ embed,
    const uint32_t* __restrict__ ids,
    float* __restrict__ out,
    int rows, int dim, float scale
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows) return;
    const uint32_t tok = ids[row];
    const __nv_bfloat16* src = embed + (size_t)tok * dim;
    float* dst = out + (size_t)row * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        dst[j] = __fmul_rn(__bfloat162float(src[j]), scale);
    }
}

// Splice pre-encoded vision feature rows [n_vis][dim] f32 into hidden [rows][dim] f32 at dst_row0.
extern "C" __global__ void __launch_bounds__(256) g4_splice_vision(
    const float* __restrict__ vis,
    float* __restrict__ hidden,
    int dst_row0, int n_vis, int dim
) {
    G4_PDL_ENTRY();
    const int r = blockIdx.y;
    if (r >= n_vis) return;
    const float* src = vis + (size_t)r * dim;
    float* dst = hidden + (size_t)(dst_row0 + r) * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        dst[j] = src[j];
    }
}

// Gather arbitrary row indices `row_idx[0..n_out]` from `src [rows][dim]` f32 into contiguous `dst [n_out][dim]` f32.
extern "C" __global__ void __launch_bounds__(256) g4_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ row_idx,
    float* __restrict__ dst,
    int n_out, int dim
) {
    G4_PDL_ENTRY();
    const int r = blockIdx.y;
    if (r >= n_out) return;
    const int srow = row_idx[r];
    const float* sp = src + (size_t)srow * dim;
    float* dp = dst + (size_t)r * dim;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < dim; j += gridDim.x * 256) {
        dp[j] = sp[j];
    }
}

// Gemma4RMSNorm (output * weight): x [rows][dim] f32 -> y [rows][dim] bf16 (or f32 if out_f32 != 0).
extern "C" __global__ void __launch_bounds__(256) g4_rmsnorm(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int rows, int dim, float eps
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    if ((dim & 3) == 0 && dim <= 6144) {
        const int d4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        // Constant-indexed #pragma unroll keeps reg[6] purely in registers (0 B .local spill).
        float4 reg[6];
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int j = (int)threadIdx.x + k * 256;
            if (j < d4) {
                const float4 v = x4[j];
                reg[k] = v;
                ss = __fmaf_rn(v.x, v.x, ss);
                ss = __fmaf_rn(v.y, v.y, ss);
                ss = __fmaf_rn(v.z, v.z, ss);
                ss = __fmaf_rn(v.w, v.w, ss);
            }
        }
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)dim), eps));
        const uint2* w4 = w ? reinterpret_cast<const uint2*>(w) : nullptr;
        uint2* yb4 = y_bf16 ? reinterpret_cast<uint2*>(y_bf16 + (size_t)row * dim) : nullptr;
        float4* yf4 = y_f32 ? reinterpret_cast<float4*>(y_f32 + (size_t)row * dim) : nullptr;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int j = (int)threadIdx.x + k * 256;
            if (j < d4) {
                const float4 v = reg[k];
                float g0 = 1.f, g1 = 1.f, g2 = 1.f, g3 = 1.f;
                if (w4) {
                    const uint2 wu = w4[j];
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                    g0 = f01.x; g1 = f01.y; g2 = f23.x; g3 = f23.y;
                }
                const float o0 = __fmul_rn(__fmul_rn(v.x, inv), g0);
                const float o1 = __fmul_rn(__fmul_rn(v.y, inv), g1);
                const float o2 = __fmul_rn(__fmul_rn(v.z, inv), g2);
                const float o3 = __fmul_rn(__fmul_rn(v.w, inv), g3);
                if (yb4) {
                    const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(o0, o1));
                    const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(o2, o3));
                    uint2 u;
                    u.x = *reinterpret_cast<const unsigned*>(&b01);
                    u.y = *reinterpret_cast<const unsigned*>(&b23);
                    yb4[j] = u;
                }
                if (yf4) yf4[j] = make_float4(o0, o1, o2, o3);
            }
        }
        return;
    }
    float ss = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float v = xr[j];
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)dim), eps));
    if (y_bf16) {
        __nv_bfloat16* yr = y_bf16 + (size_t)row * dim;
        for (int j = threadIdx.x; j < dim; j += 256) {
            const float g = w ? __bfloat162float(w[j]) : 1.0f;
            const float v = __fmul_rn(__fmul_rn(xr[j], inv), g);
            yr[j] = __float2bfloat16_rn(v);
        }
    }
    if (y_f32) {
        float* yr = y_f32 + (size_t)row * dim;
        for (int j = threadIdx.x; j < dim; j += 256) {
            const float g = w ? __bfloat162float(w[j]) : 1.0f;
            yr[j] = __fmul_rn(__fmul_rn(xr[j], inv), g);
        }
    }
}

// Fused Gemma4RMSNorm + up to 3 EXL3 producer-side rotations (suh * H128 -> fp16) in ONE launch!
// Feeds Q+K+V (nt=3 on sliding, nt=2 on global) or gate+up (nt=2) directly into d41x_dd (pre = 1).
struct G4NormRotArgs {
    const float* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* y_bf16;
    const __half* suh[3];
    __half* xh[3];
    int xld[3];
    int dim, rows, nt;
    float eps;
};

extern "C" __global__ void __launch_bounds__(256) g4_normrot(const __grid_constant__ G4NormRotArgs a) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= a.rows) return;
    const float* xr = a.x + (size_t)row * a.dim;
    __nv_bfloat16* yr = a.y_bf16 + (size_t)row * a.dim;
    float ss = 0.f;
    for (int j = threadIdx.x; j < a.dim; j += 256) {
        const float v = xr[j];
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)a.dim), a.eps));
    for (int j = threadIdx.x; j < a.dim; j += 256) {
        const float v = __fmul_rn(__fmul_rn(xr[j], inv), __bfloat162float(a.w[j]));
        yr[j] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.dim / 128;
    for (int t = 0; t < a.nt; ++t) {
        for (int blk = warp; blk < nb; blk += 8) {
            float v[4], sv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = __bfloat162float(yr[blk * 128 + lane * 4 + r]);
                sv[r] = __half2float(a.suh[t][blk * 128 + lane * 4 + r]);
            }
            g4_prep4(v, sv, lane);
            __half o[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) o[r] = __float2half_rn(v[r]);
            *(uint2*)(a.xh[t] + (size_t)row * a.xld[t] + blk * 128 + lane * 4) = *(const uint2*)o;
        }
    }
}

// Fused post-norm + residual add + layer_scalar:
//   res[r][j] = (res[r][j] + Gemma4RMSNorm(sub[r], w, eps)[j]) * layer_scalar
// Pass layer_scalar = 1.0f for post_attention_layernorm, and layer.layer_scalar for post_feedforward_layernorm.
// For SP prefill, launch with rows = local_rows and offset pointers by rank's row start!
extern "C" __global__ void __launch_bounds__(256) g4_post_norm_add_scalar(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const __nv_bfloat16* __restrict__ w,
    int rows, int dim, float eps, float layer_scalar
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* sr = sub + (size_t)row * dim;
    float* rr = res + (size_t)row * dim;
    if ((dim & 3) == 0 && dim <= 6144) {
        const int d4 = dim >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(sr);
        float4* r4 = reinterpret_cast<float4*>(rr);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        float4 reg[6];
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int j = k * 256 + threadIdx.x;
            if (j < d4) {
                const float4 v = s4[j];
                reg[k] = v;
                ss = __fmaf_rn(v.x, v.x, ss);
                ss = __fmaf_rn(v.y, v.y, ss);
                ss = __fmaf_rn(v.z, v.z, ss);
                ss = __fmaf_rn(v.w, v.w, ss);
            }
        }
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)dim), eps));
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int j = k * 256 + threadIdx.x;
            if (j < d4) {
                const float4 v = reg[k];
                const float4 rv = r4[j];
                const uint2 wu = w4[j];
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                float4 out;
                out.x = __fmul_rn(__fadd_rn(rv.x, __fmul_rn(__fmul_rn(v.x, inv), f01.x)), layer_scalar);
                out.y = __fmul_rn(__fadd_rn(rv.y, __fmul_rn(__fmul_rn(v.y, inv), f01.y)), layer_scalar);
                out.z = __fmul_rn(__fadd_rn(rv.z, __fmul_rn(__fmul_rn(v.z, inv), f23.x)), layer_scalar);
                out.w = __fmul_rn(__fadd_rn(rv.w, __fmul_rn(__fmul_rn(v.w, inv), f23.y)), layer_scalar);
                r4[j] = out;
            }
        }
        return;
    }
    float ss = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float v = sr[j];
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)dim), eps));
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float normed = __fmul_rn(__fmul_rn(sr[j], inv), __bfloat162float(w[j]));
        const float added = __fadd_rn(rr[j], normed);
        rr[j] = __fmul_rn(added, layer_scalar);
    }
}

// Fused GeGLU (gelu_pytorch_tanh(gate) * up) + optional EXL3 down_proj rotation (suh * H128 -> fp16)!
// Grid: (dim/128, rows, 1), block: 32 (1 warp per 128-element block).
// If suh != nullptr: writes rotated fp16 directly into xh_down (zero d41x_dd_prep launch for down_proj!).
// If act_bf16 != nullptr: also writes unrotated bf16 activation (for wide prefill / plain BF16 down_proj).
extern "C" __global__ void __launch_bounds__(32) g4_geglu_rot(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const __half* __restrict__ suh_down,
    __half* __restrict__ xh_down,
    __nv_bfloat16* __restrict__ act_bf16,
    int rows, int dim, int xld
) {
    G4_PDL_ENTRY();
    const int blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    const int col0 = blk * 128 + lane * 4;
    const size_t base = (size_t)row * dim + col0;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (col0 + r < dim) {
            const float g = gate[base + r];
            const float u = up[base + r];
            const float a = __fmul_rn(g4_gelu_tanh(g), u);
            v[r] = __bfloat162float(__float2bfloat16_rn(a));
            if (act_bf16) act_bf16[base + r] = __float2bfloat16_rn(a);
        }
    }
    if (suh_down && xh_down) {
        float sv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) sv[r] = __half2float(suh_down[blk * 128 + lane * 4 + r]);
        g4_prep4(v, sv, lane);
        __half o[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) o[r] = __float2half_rn(v[r]);
        *(uint2*)(xh_down + (size_t)row * xld + blk * 128 + lane * 4) = *(const uint2*)o;
    }
}

// In-place logit softcap `cap * tanh(x / cap)` on [rows][cols] f32.
extern "C" __global__ void __launch_bounds__(256) g4_logit_softcap(
    float* __restrict__ logits,
    int rows, int cols, float cap
) {
    G4_PDL_ENTRY();
    const size_t total = (size_t)rows * cols;
    const float inv_cap = 1.0f / cap;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < total; i += (size_t)gridDim.x * 256) {
        logits[i] = __fmul_rn(cap, tanhf(__fmul_rn(logits[i], inv_cap)));
    }
}

// Vocab-parallel softcap + Gumbel-max / greedy argmax local reduction:
// For each row r in 0..rows, reduces local vocab slice [v0, v0 + vn) and writes
// `(best_score, __uint_as_float(global_tok_id))` into `rec[(r * world + rank) * 2 .. +2]`
// (all other rank slots are zeroed so a single Velo-Fabric all_reduce of `rows * world * 2` floats
// delivers every rank's `(best_score, best_id)` to every rank!).
__device__ __forceinline__ float g4_gumbel(uint64_t seed, uint32_t tok) {
    uint64_t x = seed ^ ((uint64_t)tok * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    // Uniform u in (0, 1)
    const float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, (float)((x >> 40) + 1ULL) * (1.0f / 16777217.0f)));
    return -logf(-logf(u));
}

extern "C" __global__ void __launch_bounds__(256) g4_softcap_sample_part(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const uint64_t* __restrict__ seeds,
    float* __restrict__ rec,
    int rows, int vn, int v0, int rank, int world, float softcap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float temp = temps[row];
    const uint64_t seed = seeds[row];
    const float inv_cap = softcap > 0.f ? (1.0f / softcap) : 0.f;
    const float* lr = logits + (size_t)row * vn;

    float best_v = -3.402823466e+38f;
    uint32_t best_id = 0xFFFFFFFFu;
    if (temp <= 0.f) {
        // Greedy fast path: cap * tanh(x / cap) is strictly monotonic, so argmax(x) is identical
        // without paying 262K tanhf() calls per row! Vectorize 4x float4 loads when 4-aligned.
        const int vn4 = vn >> 2;
        const float4* lr4 = (const float4*)lr;
        for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
            const float4 q = lr4[j4];
            const uint32_t base_id = (uint32_t)(v0 + (j4 << 2));
            if (q.x > best_v || (q.x == best_v && base_id < best_id)) { best_v = q.x; best_id = base_id; }
            if (q.y > best_v || (q.y == best_v && (base_id + 1u) < best_id)) { best_v = q.y; best_id = base_id + 1u; }
            if (q.z > best_v || (q.z == best_v && (base_id + 2u) < best_id)) { best_v = q.z; best_id = base_id + 2u; }
            if (q.w > best_v || (q.w == best_v && (base_id + 3u) < best_id)) { best_v = q.w; best_id = base_id + 3u; }
        }
        for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
            const float v = lr[j];
            const uint32_t gid = (uint32_t)(v0 + j);
            if (v > best_v || (v == best_v && gid < best_id)) { best_v = v; best_id = gid; }
        }
    } else {
        for (int j = threadIdx.x; j < vn; j += 256) {
            float v = lr[j];
            if (softcap > 0.f) v = __fmul_rn(softcap, tanhf(__fmul_rn(v, inv_cap)));
            const uint32_t gid = (uint32_t)(v0 + j);
            v = __fadd_rn(__fdiv_rn(v, temp), g4_gumbel(seed, gid));
            if (v > best_v || (v == best_v && gid < best_id)) {
                best_v = v;
                best_id = gid;
            }
        }
    }
    // Warp + block deterministic argmax (tie-break: lowest global token id)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0]; uint32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        for (int r = 0; r < world; ++r) {
            rec[(row * world + r) * 2 + 0] = (r == rank) ? bv : 0.f;
            // Store token id as an exact normal FP32 integer (all Gemma 4 ids < 2^24 are bit-exact in FP32,
            // avoiding IEEE subnormal floats over RDMA reduction).
            rec[(row * world + r) * 2 + 1] = (r == rank) ? (float)bi : 0.f;
        }
    }
}

// Pick the global winner per row from the all-reduced `rec[rows][world][2]`.
extern "C" __global__ void __launch_bounds__(32) g4_sample_pick(
    const float* __restrict__ rec,
    uint32_t* __restrict__ out_ids,
    int rows, int world
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x * 32 + threadIdx.x;
    if (row >= rows) return;
    float bv = -3.402823466e+38f;
    uint32_t bi = 0xFFFFFFFFu;
    for (int r = 0; r < world; ++r) {
        const float v = rec[(row * world + r) * 2 + 0];
        const uint32_t id = __float2uint_rn(rec[(row * world + r) * 2 + 1]);
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    out_ids[row] = bi;
}

static __device__ __forceinline__ int g4_topk_bin(float row_max, float v) {
    const float d = __fsub_rn(row_max, v);
    if (!(d >= 0.f)) return 255;
    if (d >= 63.75f) return 255;
    const int b = (int)(__fmul_rn(d, 4.0f));
    return b < 0 ? 0 : (b > 255 ? 255 : b);
}

// Vocab-parallel exact local top-K extraction (K <= 64, zero stack frames) for top_k / top_p +
// coupled Gumbel-Max sampling across TP1/2/3/4/6/8!
// Because softcap(x) = cap * tanh(x / cap) is strictly monotonic, top-K on raw logits == top-K on
// softcapped logits — we only evaluate tanhf() on the K <= 64 winners (10x faster than full-vocab!).
// Writes `(softcap_v, (float)global_id)` into `rec[((row * world + rank) * k_cap + j) * 2 .. +2]`
// (zeroing all other rank slots so one Velo-Fabric all_reduce delivers all `world * k_cap` pairs).
extern "C" __global__ void __launch_bounds__(256) g4_softcap_topk_part(
    const float* __restrict__ logits,
    float* __restrict__ rec,
    int rows, int vn, int v0, int rank, int world, int k_cap, float softcap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* lr = logits + (size_t)row * vn;
    const int vn4 = vn >> 2;
    const float4* lr4 = (const float4*)lr;

    // Pass 1: exact local max (vectorized float4)
    float tmax = -3.402823466e+38f;
    for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
        const float4 q = lr4[j4];
        tmax = fmaxf(tmax, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
    }
    for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) tmax = fmaxf(tmax, lr[j]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = tmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = s_w[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_w[w]);
        s_w[0] = m;
    }
    __syncthreads();
    const float row_max = s_w[0];

    // Pass 2: 256-bin histogram (0.25 logit width covering [row_max - 63.75, row_max])
    __shared__ uint32_t s_hist[256];
    __shared__ float s_val[256];
    __shared__ uint32_t s_id[256];
    __shared__ uint32_t s_cnt;
    __shared__ int s_bcut;
    __shared__ uint32_t s_nstrict;
    s_hist[threadIdx.x] = 0u;
    s_val[threadIdx.x] = -3.402823466e+38f;
    s_id[threadIdx.x] = 0xFFFFFFFFu;
    if (threadIdx.x == 0) s_cnt = 0u;
    __syncthreads();

    for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
        const float4 q = lr4[j4];
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.x)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.y)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.z)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.w)], 1u);
    }
    for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
        atomicAdd(&s_hist[g4_topk_bin(row_max, lr[j])], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = 0u;
        int bc = 255;
        uint32_t ns = 0u;
        for (int b = 0; b < 256; ++b) {
            if (acc + s_hist[b] >= (uint32_t)k_cap) {
                bc = b;
                ns = acc;
                break;
            }
            acc += s_hist[b];
            ns = acc;
        }
        s_bcut = bc;
        s_nstrict = ns;
    }
    __syncthreads();

    const int bcut = s_bcut;
    const uint32_t nstrict = s_nstrict;
    const uint32_t total_cand = nstrict + s_hist[bcut];

    // Pass 3: collect all candidates <= bcut (fast path when <= 256; deterministic fallback on giant ties)
    if (total_cand <= 256u) {
        for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
            const float4 q = lr4[j4];
            const uint32_t base_id = (uint32_t)(v0 + (j4 << 2));
            if (g4_topk_bin(row_max, q.x) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.x; s_id[p] = base_id; } }
            if (g4_topk_bin(row_max, q.y) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.y; s_id[p] = base_id + 1u; } }
            if (g4_topk_bin(row_max, q.z) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.z; s_id[p] = base_id + 2u; } }
            if (g4_topk_bin(row_max, q.w) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.w; s_id[p] = base_id + 3u; } }
        }
        for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
            const float v = lr[j];
            if (g4_topk_bin(row_max, v) <= bcut) {
                uint32_t p = atomicAdd(&s_cnt, 1u);
                if (p < 256u) { s_val[p] = v; s_id[p] = (uint32_t)(v0 + j); }
            }
        }
        __syncthreads();
        // 256-element descending bitonic sort (tie-break: lower global token id first)
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = threadIdx.x ^ j;
                if (ixj > threadIdx.x) {
                    const bool asc = ((threadIdx.x & k) == 0);
                    const float va = s_val[threadIdx.x], vb = s_val[ixj];
                    const uint32_t ia = s_id[threadIdx.x], ib = s_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        s_val[threadIdx.x] = vb; s_id[threadIdx.x] = ib;
                        s_val[ixj] = va;         s_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Degenerate tie fallback (>256 elements in cutoff bin): collect strict (< bcut), sort, then
        // deterministically extract remaining slots from bcut.
        if (nstrict > 0u) {
            for (int j = threadIdx.x; j < vn; j += 256) {
                const float v = lr[j];
                if (g4_topk_bin(row_max, v) < bcut) {
                    uint32_t p = atomicAdd(&s_cnt, 1u);
                    if (p < 256u) { s_val[p] = v; s_id[p] = (uint32_t)(v0 + j); }
                }
            }
            __syncthreads();
            for (int k = 2; k <= 256; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = threadIdx.x ^ j;
                    if (ixj > threadIdx.x) {
                        const bool asc = ((threadIdx.x & k) == 0);
                        const float va = s_val[threadIdx.x], vb = s_val[ixj];
                        const uint32_t ia = s_id[threadIdx.x], ib = s_id[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (asc ? !a_better : a_better) {
                            s_val[threadIdx.x] = vb; s_id[threadIdx.x] = ib;
                            s_val[ixj] = va;         s_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        __shared__ float s_wv[8];
        __shared__ uint32_t s_wi[8];
        float prev_v = 3.402823466e+38f;
        uint32_t prev_id = 0u;
        bool has_prev = false;
        for (int slot = (int)nstrict; slot < k_cap; ++slot) {
            float bv = -3.402823466e+38f;
            uint32_t bi = 0xFFFFFFFFu;
            for (int j = threadIdx.x; j < vn; j += 256) {
                const float v = lr[j];
                if (g4_topk_bin(row_max, v) != bcut) continue;
                const uint32_t gid = (uint32_t)(v0 + j);
                if (has_prev && (v > prev_v || (v == prev_v && gid <= prev_id))) continue;
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
            __syncthreads();
            if (threadIdx.x == 0) {
                float gv = s_wv[0]; uint32_t gi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
                }
                s_val[slot] = gv;
                s_id[slot] = gi;
            }
            __syncthreads();
            prev_v = s_val[slot];
            prev_id = s_id[slot];
            has_prev = true;
        }
    }

    // Zero all rank slots for this row, then publish this rank's K softcapped (val, (float)gid) pairs.
    float* rec_row = rec + (size_t)row * world * k_cap * 2;
    const int tot_f = world * k_cap * 2;
    for (int i = threadIdx.x; i < tot_f; i += 256) rec_row[i] = 0.f;
    __syncthreads();
    if (threadIdx.x < k_cap) {
        const float inv_cap = softcap > 0.f ? (1.0f / softcap) : 0.f;
        float v = s_val[threadIdx.x];
        const uint32_t gid = s_id[threadIdx.x];
        if (softcap > 0.f && gid != 0xFFFFFFFFu) v = __fmul_rn(softcap, tanhf(__fmul_rn(v, inv_cap)));
        rec_row[(rank * k_cap + threadIdx.x) * 2 + 0] = (gid != 0xFFFFFFFFu) ? v : 0.f;
        rec_row[(rank * k_cap + threadIdx.x) * 2 + 1] = (gid != 0xFFFFFFFFu) ? (float)gid : -1.f;
    }
}

// Merge `world * k_cap <= 512` all-reduced softcapped candidates per row, bitonic-sort descending,
// apply exact global `top_k` + `top_p` nucleus truncation, and draw the coupled Gumbel-Max winner!
// Grid: (rows, 1, 1), block: 512.
extern "C" __global__ void __launch_bounds__(512) g4_topk_topp_sample(
    const float* __restrict__ rec,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int* __restrict__ top_ks,
    const uint64_t* __restrict__ seeds,
    uint32_t* __restrict__ out_ids,
    int rows, int world, int k_cap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int total = world * k_cap;
    const float* rec_row = rec + (size_t)row * total * 2;

    __shared__ float s_v[512];
    __shared__ uint32_t s_i[512];
    const int tid = threadIdx.x;
    if (tid < total) {
        const float v = rec_row[tid * 2 + 0];
        const float idf = rec_row[tid * 2 + 1];
        if (idf >= 0.f) {
            s_v[tid] = v;
            s_i[tid] = __float2uint_rn(idf);
        } else {
            s_v[tid] = -3.402823466e+38f;
            s_i[tid] = 0xFFFFFFFFu;
        }
    } else {
        s_v[tid] = -3.402823466e+38f;
        s_i[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    // 512-element descending bitonic sort (tie-break: lower global token id first)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const float va = s_v[tid], vb = s_v[ixj];
                const uint32_t ia = s_i[tid], ib = s_i[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float temp = temps[row];
        if (temp <= 0.f || s_i[0] == 0xFFFFFFFFu) {
            out_ids[row] = s_i[0];
            return;
        }
        const int req_k = top_ks[row];
        const float top_p = top_ps[row];
        const uint64_t seed = seeds[row];
        int eff_k = (req_k > 0 && req_k < total) ? req_k : total;
        int valid = 0;
        while (valid < eff_k && s_i[valid] != 0xFFFFFFFFu) ++valid;
        if (valid <= 1) {
            out_ids[row] = s_i[0];
            return;
        }

        // Exact softmax over top `valid` candidates for nucleus top_p cutoff
        const float inv_t = 1.0f / temp;
        const float max_v = s_v[0];
        float sum_p = 0.f;
        for (int m = 0; m < valid; ++m) {
            sum_p += expf(__fmul_rn(__fsub_rn(s_v[m], max_v), inv_t));
        }
        int cut = valid;
        if (top_p > 0.f && top_p < 1.0f && sum_p > 0.f) {
            const float thresh = __fmul_rn(top_p, sum_p);
            float cum = 0.f;
            for (int m = 0; m < valid; ++m) {
                cum += expf(__fmul_rn(__fsub_rn(s_v[m], max_v), inv_t));
                if (cum >= thresh) {
                    cut = m + 1;
                    break;
                }
            }
        }
        if (cut < 1) cut = 1;

        // Coupled Gumbel-Max over the filtered nucleus [0..cut)
        float best_g = -3.402823466e+38f;
        uint32_t best_id = s_i[0];
        for (int m = 0; m < cut; ++m) {
            const uint32_t gid = s_i[m];
            const float g = __fadd_rn(__fmul_rn(s_v[m], inv_t), g4_gumbel(seed, gid));
            if (g > best_g || (g == best_g && gid < best_id)) {
                best_g = g;
                best_id = gid;
            }
        }
        out_ids[row] = best_id;
    }
}

// =============================================================================
// 1-RTT All-Gather Vocab-Parallel Sampling (`all_gather_bytes`, 8x less RDMA
// traffic than zero-padded all-reduce, exact u32 global token IDs, zero zero-fill!)
// =============================================================================

// Packed per-rank local argmax / Gumbel-max into contiguous rank slice:
//   rec_u32[(rank * rows_aligned + row) * 2 + 0] = __float_as_uint(best_score)
//   rec_u32[(rank * rows_aligned + row) * 2 + 1] = best_id
// where `rows_aligned = (rows + 1) & ~1` so each rank's span (`rows_aligned * 8 B`) is 16 B aligned.
extern "C" __global__ void __launch_bounds__(256) g4_softcap_sample_part_ag(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const uint64_t* __restrict__ seeds,
    uint32_t* __restrict__ rec_u32,
    int rows, int rows_aligned, int vn, int v0, int rank, float softcap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float temp = temps[row];
    const uint64_t seed = seeds[row];
    const float inv_cap = softcap > 0.f ? (1.0f / softcap) : 0.f;
    const float* lr = logits + (size_t)row * vn;

    float best_v = -3.402823466e+38f;
    uint32_t best_id = 0xFFFFFFFFu;
    if (temp <= 0.f) {
        const int vn4 = vn >> 2;
        const float4* lr4 = (const float4*)lr;
        for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
            const float4 q = lr4[j4];
            const uint32_t base_id = (uint32_t)(v0 + (j4 << 2));
            if (q.x > best_v || (q.x == best_v && base_id < best_id)) { best_v = q.x; best_id = base_id; }
            if (q.y > best_v || (q.y == best_v && (base_id + 1u) < best_id)) { best_v = q.y; best_id = base_id + 1u; }
            if (q.z > best_v || (q.z == best_v && (base_id + 2u) < best_id)) { best_v = q.z; best_id = base_id + 2u; }
            if (q.w > best_v || (q.w == best_v && (base_id + 3u) < best_id)) { best_v = q.w; best_id = base_id + 3u; }
        }
        for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
            const float v = lr[j];
            const uint32_t gid = (uint32_t)(v0 + j);
            if (v > best_v || (v == best_v && gid < best_id)) { best_v = v; best_id = gid; }
        }
    } else {
        for (int j = threadIdx.x; j < vn; j += 256) {
            float v = lr[j];
            if (softcap > 0.f) v = __fmul_rn(softcap, tanhf(__fmul_rn(v, inv_cap)));
            const uint32_t gid = (uint32_t)(v0 + j);
            v = __fadd_rn(__fdiv_rn(v, temp), g4_gumbel(seed, gid));
            if (v > best_v || (v == best_v && gid < best_id)) { best_v = v; best_id = gid; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0]; uint32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        const size_t dst = ((size_t)rank * rows_aligned + row) * 2;
        rec_u32[dst + 0] = __float_as_uint(bv);
        rec_u32[dst + 1] = bi;
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_sample_pick_ag(
    const uint32_t* __restrict__ rec_u32,
    uint32_t* __restrict__ out_ids,
    int rows, int rows_aligned, int world
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x * 32 + threadIdx.x;
    if (row >= rows) return;
    float bv = -3.402823466e+38f;
    uint32_t bi = 0xFFFFFFFFu;
    for (int r = 0; r < world; ++r) {
        const size_t off = ((size_t)r * rows_aligned + row) * 2;
        const float v = __uint_as_float(rec_u32[off + 0]);
        const uint32_t id = rec_u32[off + 1];
        if (id != 0xFFFFFFFFu && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    }
    out_ids[row] = bi;
}

// Packed per-rank local exact top-K extraction (`K <= 64`) into contiguous rank slice:
//   rec_u32[((rank * rows + row) * k_cap + j) * 2 + {0,1}] = (__float_as_uint(softcap_v), gid)
// Each rank's slice is `rows * k_cap * 8 B` (`rows * 512 B`, always 16 B aligned -> 1-RTT all_gather_bytes!).
extern "C" __global__ void __launch_bounds__(256) g4_softcap_topk_part_ag(
    const float* __restrict__ logits,
    uint32_t* __restrict__ rec_u32,
    int rows, int vn, int v0, int rank, int k_cap, float softcap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* lr = logits + (size_t)row * vn;
    const int vn4 = vn >> 2;
    const float4* lr4 = (const float4*)lr;

    float tmax = -3.402823466e+38f;
    for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
        const float4 q = lr4[j4];
        tmax = fmaxf(tmax, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
    }
    for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) tmax = fmaxf(tmax, lr[j]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = tmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = s_w[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_w[w]);
        s_w[0] = m;
    }
    __syncthreads();
    const float row_max = s_w[0];

    __shared__ uint32_t s_hist[256];
    __shared__ float s_val[256];
    __shared__ uint32_t s_id[256];
    __shared__ uint32_t s_cnt;
    __shared__ int s_bcut;
    __shared__ uint32_t s_nstrict;
    s_hist[threadIdx.x] = 0u;
    s_val[threadIdx.x] = -3.402823466e+38f;
    s_id[threadIdx.x] = 0xFFFFFFFFu;
    if (threadIdx.x == 0) s_cnt = 0u;
    __syncthreads();

    for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
        const float4 q = lr4[j4];
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.x)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.y)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.z)], 1u);
        atomicAdd(&s_hist[g4_topk_bin(row_max, q.w)], 1u);
    }
    for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
        atomicAdd(&s_hist[g4_topk_bin(row_max, lr[j])], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = 0u;
        int bc = 255;
        uint32_t ns = 0u;
        for (int b = 0; b < 256; ++b) {
            if (acc + s_hist[b] >= (uint32_t)k_cap) { bc = b; ns = acc; break; }
            acc += s_hist[b];
            ns = acc;
        }
        s_bcut = bc;
        s_nstrict = ns;
    }
    __syncthreads();

    const int bcut = s_bcut;
    const uint32_t nstrict = s_nstrict;
    const uint32_t total_cand = nstrict + s_hist[bcut];

    if (total_cand <= 256u) {
        for (int j4 = threadIdx.x; j4 < vn4; j4 += 256) {
            const float4 q = lr4[j4];
            const uint32_t base_id = (uint32_t)(v0 + (j4 << 2));
            if (g4_topk_bin(row_max, q.x) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.x; s_id[p] = base_id; } }
            if (g4_topk_bin(row_max, q.y) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.y; s_id[p] = base_id + 1u; } }
            if (g4_topk_bin(row_max, q.z) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.z; s_id[p] = base_id + 2u; } }
            if (g4_topk_bin(row_max, q.w) <= bcut) { uint32_t p = atomicAdd(&s_cnt, 1u); if (p < 256u) { s_val[p] = q.w; s_id[p] = base_id + 3u; } }
        }
        for (int j = (vn4 << 2) + threadIdx.x; j < vn; j += 256) {
            const float v = lr[j];
            if (g4_topk_bin(row_max, v) <= bcut) {
                uint32_t p = atomicAdd(&s_cnt, 1u);
                if (p < 256u) { s_val[p] = v; s_id[p] = (uint32_t)(v0 + j); }
            }
        }
        __syncthreads();
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = threadIdx.x ^ j;
                if (ixj > threadIdx.x) {
                    const bool asc = ((threadIdx.x & k) == 0);
                    const float va = s_val[threadIdx.x], vb = s_val[ixj];
                    const uint32_t ia = s_id[threadIdx.x], ib = s_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        s_val[threadIdx.x] = vb; s_id[threadIdx.x] = ib;
                        s_val[ixj] = va;         s_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        if (nstrict > 0u) {
            for (int j = threadIdx.x; j < vn; j += 256) {
                const float v = lr[j];
                if (g4_topk_bin(row_max, v) < bcut) {
                    uint32_t p = atomicAdd(&s_cnt, 1u);
                    if (p < 256u) { s_val[p] = v; s_id[p] = (uint32_t)(v0 + j); }
                }
            }
            __syncthreads();
            for (int k = 2; k <= 256; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = threadIdx.x ^ j;
                    if (ixj > threadIdx.x) {
                        const bool asc = ((threadIdx.x & k) == 0);
                        const float va = s_val[threadIdx.x], vb = s_val[ixj];
                        const uint32_t ia = s_id[threadIdx.x], ib = s_id[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (asc ? !a_better : a_better) {
                            s_val[threadIdx.x] = vb; s_id[threadIdx.x] = ib;
                            s_val[ixj] = va;         s_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        __shared__ float s_wv[8];
        __shared__ uint32_t s_wi[8];
        float prev_v = 3.402823466e+38f;
        uint32_t prev_id = 0u;
        bool has_prev = false;
        for (int slot = (int)nstrict; slot < k_cap; ++slot) {
            float bv = -3.402823466e+38f;
            uint32_t bi = 0xFFFFFFFFu;
            for (int j = threadIdx.x; j < vn; j += 256) {
                const float v = lr[j];
                if (g4_topk_bin(row_max, v) != bcut) continue;
                const uint32_t gid = (uint32_t)(v0 + j);
                if (has_prev && (v > prev_v || (v == prev_v && gid <= prev_id))) continue;
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
            __syncthreads();
            if (threadIdx.x == 0) {
                float gv = s_wv[0]; uint32_t gi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
                }
                s_val[slot] = gv;
                s_id[slot] = gi;
            }
            __syncthreads();
            prev_v = s_val[slot];
            prev_id = s_id[slot];
            has_prev = true;
        }
    }

    if (threadIdx.x < k_cap) {
        const float inv_cap = softcap > 0.f ? (1.0f / softcap) : 0.f;
        float v = s_val[threadIdx.x];
        const uint32_t gid = s_id[threadIdx.x];
        if (softcap > 0.f && gid != 0xFFFFFFFFu) v = __fmul_rn(softcap, tanhf(__fmul_rn(v, inv_cap)));
        const size_t dst = (((size_t)rank * rows + row) * k_cap + threadIdx.x) * 2;
        rec_u32[dst + 0] = (gid != 0xFFFFFFFFu) ? __float_as_uint(v) : __float_as_uint(-3.402823466e+38f);
        rec_u32[dst + 1] = gid;
    }
}

extern "C" __global__ void __launch_bounds__(512) g4_topk_topp_sample_ag(
    const uint32_t* __restrict__ rec_u32,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const int* __restrict__ top_ks,
    const uint64_t* __restrict__ seeds,
    uint32_t* __restrict__ out_ids,
    int rows, int world, int k_cap
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int total = world * k_cap;

    __shared__ float s_v[512];
    __shared__ uint32_t s_i[512];
    const int tid = threadIdx.x;
    if (tid < total) {
        const int r = tid / k_cap;
        const int k = tid - r * k_cap;
        const size_t off = (((size_t)r * rows + row) * k_cap + k) * 2;
        const uint32_t gid = rec_u32[off + 1];
        if (gid != 0xFFFFFFFFu) {
            s_v[tid] = __uint_as_float(rec_u32[off + 0]);
            s_i[tid] = gid;
        } else {
            s_v[tid] = -3.402823466e+38f;
            s_i[tid] = 0xFFFFFFFFu;
        }
    } else {
        s_v[tid] = -3.402823466e+38f;
        s_i[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const float va = s_v[tid], vb = s_v[ixj];
                const uint32_t ia = s_i[tid], ib = s_i[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float temp = temps[row];
        if (temp <= 0.f || s_i[0] == 0xFFFFFFFFu) {
            out_ids[row] = s_i[0];
            return;
        }
        const int req_k = top_ks[row];
        const float top_p = top_ps[row];
        const float min_p = min_ps ? min_ps[row] : 0.f;
        const uint64_t seed = seeds[row];
        int eff_k = (req_k > 0 && req_k < total) ? req_k : total;
        int valid = 0;
        while (valid < eff_k && s_i[valid] != 0xFFFFFFFFu) ++valid;
        if (valid <= 1) {
            out_ids[row] = s_i[0];
            return;
        }
        const float inv_t = 1.0f / temp;
        const float max_v = s_v[0];
        if (min_p > 0.f) {
            int m_keep = 1;
            for (int m = 1; m < valid; ++m) {
                if (expf(__fmul_rn(__fsub_rn(s_v[m], max_v), inv_t)) >= min_p) {
                    m_keep = m + 1;
                } else {
                    break;
                }
            }
            valid = m_keep;
        }
        float sum_p = 0.f;
        for (int m = 0; m < valid; ++m) {
            sum_p += expf(__fmul_rn(__fsub_rn(s_v[m], max_v), inv_t));
        }
        int cut = valid;
        if (top_p > 0.f && top_p < 1.0f && sum_p > 0.f) {
            const float thresh = __fmul_rn(top_p, sum_p);
            float cum = 0.f;
            for (int m = 0; m < valid; ++m) {
                cum += expf(__fmul_rn(__fsub_rn(s_v[m], max_v), inv_t));
                if (cum >= thresh) { cut = m + 1; break; }
            }
        }
        if (cut < 1) cut = 1;
        float best_g = -3.402823466e+38f;
        uint32_t best_id = s_i[0];
        for (int m = 0; m < cut; ++m) {
            const uint32_t gid = s_i[m];
            const float g = __fadd_rn(__fmul_rn(s_v[m], inv_t), g4_gumbel(seed, gid));
            if (g > best_g || (g == best_g && gid < best_id)) { best_g = g; best_id = gid; }
        }
        out_ids[row] = best_id;
    }
}

// Sparse in-place OpenAI repetition / frequency / presence penalty kernel on local shard logits [rows, vn].
// Called ONLY when at least one row has active penalties (0 ns overhead when default).
extern "C" __global__ void __launch_bounds__(256) g4_apply_penalties_sparse(
    float* __restrict__ logits,
    const uint32_t* __restrict__ rows,
    const uint32_t* __restrict__ cols,
    const uint32_t* __restrict__ counts,
    const float* __restrict__ rep_ps,
    const float* __restrict__ freq_ps,
    const float* __restrict__ pres_ps,
    int n_entries, int vn
) {
    G4_PDL_ENTRY();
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
extern "C" __global__ void __launch_bounds__(256) g4_apply_schema_mask(
    float* __restrict__ logits,
    const uint32_t* __restrict__ words,
    const int* __restrict__ flags,
    int nw, int vn, int v0
) {
    G4_PDL_ENTRY();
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
