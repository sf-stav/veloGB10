// Elementwise + recurrent kernels for Qwen3.5-0.8B GPU forward (f32).
// All pointers are device pointers unless noted. Compiled to PTX for sm_121.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// DF2 block-16: window_B packs the sliding window and the draft block length. The low bits
// MUST hold BLOCK (8 today, 16 with --df2-block 16), so the field is 5 bits wide — at 4 bits
// BLOCK=16 would be truncated to 0 and every band-attention launch would read B=0.
#define DF2_WB_SHIFT  5
#define DF2_WB_MASK   0x1F
#define DF2_WB_CAUSAL (1 << 30)
#define DF2_WB_WMASK  0x3FFFFFFF

// ---- Build-ID stamp: makes a stale PTX impossible to run silently ----
// build.rs hashes the .cu bytes and passes the result as -DKERNEL_BUILD_ID. GpuModel::load reads this
// global back out of the loaded module and asserts it equals the ID compiled into the BINARY. A fresh
// binary next to old kernels then fails loudly at startup instead of launching a kernel whose ABI it no
// longer agrees with -- which is how we once got CUDA_ERROR_ILLEGAL_ADDRESS out of correct code.
#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif
extern "C" __global__ void kernel_build_id(unsigned long long* out) { *out = KERNEL_BUILD_ID; }


#define WARP 32

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---- RMSNorm (Qwen3.5): out = x * rsqrt(mean(x^2)+eps) * (1+w) ----
// one block per vector of length n (n <= 1024, single block reduce)
extern "C" __global__ void rmsnorm_qwen(float* out, const float* x, const float* w, int n, float eps) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float v = (tid < n) ? x[tid] : 0.0f;
    v = v * v;
    s[tid] = v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / (float)n + eps);
    if (tid < n) out[tid] = x[tid] * inv * (1.0f + w[tid]);
}

// ---- Gated RMSNorm (linear attn): out = rms(x) * w * silu(z) ----
// one block per head; normalize m elements at offset head*m.
extern "C" __global__ void rmsnorm_gated(float* out, const float* x, const float* z, const float* w, int m, float eps) {
    extern __shared__ float s[];
    int head = blockIdx.x;
    int tid = threadIdx.x;
    float v = (tid < m) ? x[head * m + tid] : 0.0f;
    v = v * v;
    s[tid] = v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / (float)m + eps);
    if (tid < m) out[head * m + tid] = x[head * m + tid] * inv * w[tid] * silu_f(z[head * m + tid]);
}

// ---- per-head RMSNorm on q/k: normalize each head's hd-vector with shared weight w[hd] ----
extern "C" __global__ void rmsnorm_perhead(float* out, const float* x, const float* w, int nh, int hd, float eps) {
    // one block per head, blockDim.x >= hd (hd=256)
    int head = blockIdx.x;
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float v = (tid < hd) ? x[head * hd + tid] : 0.0f;
    v = v * v;
    s[tid] = v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / (float)hd + eps);
    if (tid < hd) out[head * hd + tid] = x[head * hd + tid] * inv * (1.0f + w[tid]);
}

// ---- silu(gate)*up for MLP ----
extern "C" __global__ void silu_mul(float* out, const float* gate, const float* up, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = silu_f(gate[i]) * up[i];
}

// ---- residual add: out = a + b ----
extern "C" __global__ void add_residual(float* out, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ---- apply sigmoid gate to attention output (in place) ----
extern "C" __global__ void sigmoid_gate(float* attn, const float* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) attn[i] *= sigmoid_f(gate[i]);
}

// ---- rotate_half RoPE on first rdim of each head (in place) ----
// x layout: [nh, hd]; operates per head, first rdim dims.
extern "C" __global__ void rope_rot_half(float* x, const float* cos, const float* sin, int nh, int hd, int rdim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nh * (rdim / 2);
    if (idx >= total) return;
    int pair = idx % (rdim / 2);
    int head = idx / (rdim / 2);
    int half = rdim / 2;
    int base = head * hd;
    float x1 = x[base + pair];
    float x2 = x[base + pair + half];
    float c = cos[pair];
    float s = sin[pair];
    x[base + pair] = x1 * c - x2 * s;
    x[base + pair + half] = x2 * c + x1 * s;
}

// ---- GQA attention single-token decode ----
// q: [nh, hd]; k_cache/v_cache: [nkv, kv_stride, hd]; valid positions = pos_count (<= kv_stride).
// out: [nh, hd]; one block per query head, blockDim.x = hd (256).
extern "C" __global__ void gqa_attention(float* out, const float* q,
                                         const float* k_cache, const float* v_cache,
                                         int pos_count, int kv_stride, int nh, int nkv, int hd, float scale) {
    int qh = blockIdx.x;
    int kvh = qh / (nh / nkv);
    int d = threadIdx.x; // 0..hd-1
    extern __shared__ float sh[];
    float* scores = sh;          // pos_count
    float* red = sh + pos_count; // blockDim.x reduce scratch
    const float* qv = q + qh * hd;

    // scores[t] = scale * sum_d q[d]*k[t,d]
    for (int t = 0; t < pos_count; t++) {
        const float* kv = k_cache + (kvh * kv_stride + t) * hd;
        float dot = qv[d] * kv[d];
        red[d] = dot;
        __syncthreads();
        for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
            if (d < s2) red[d] += red[d + s2];
            __syncthreads();
        }
        if (d == 0) scores[t] = red[0] * scale;
        __syncthreads();
    }
    float mx = -1e30f;
    if (d == 0) {
        for (int t = 0; t < pos_count; t++) mx = fmaxf(mx, scores[t]);
        red[0] = mx;
    }
    __syncthreads();
    mx = red[0];
    if (d == 0) {
        float se = 0.0f;
        for (int t = 0; t < pos_count; t++) { scores[t] = __expf(scores[t] - mx); se += scores[t]; }
        red[0] = se;
    }
    __syncthreads();
    float inv = 1.0f / red[0];
    float acc = 0.0f;
    for (int t = 0; t < pos_count; t++) {
        acc += scores[t] * inv * v_cache[(kvh * kv_stride + t) * hd + d];
    }
    out[qh * hd + d] = acc;
}

// ---- write current k,v into cache at position pos (stride = kv_stride) ----
extern "C" __global__ void write_kv(float* k_cache, float* v_cache,
                                    const float* k_new, const float* v_new,
                                    int pos, int kv_stride, int nkv, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nkv * hd;
    if (idx >= total) return;
    int h = idx / hd;
    int d = idx % hd;
    k_cache[(h * kv_stride + pos) * hd + d] = k_new[idx];
    v_cache[(h * kv_stride + pos) * hd + d] = v_new[idx];
}

// ---- split q_proj output [nh, hd*2] into q[nh,hd] and gate[nh,hd] ----
extern "C" __global__ void split_qgate(float* q, float* gate, const float* qg, int nh, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nh * hd;
    if (idx >= total) return;
    int head = idx / hd;
    int d = idx % hd;
    q[idx] = qg[head * hd * 2 + d];
    gate[idx] = qg[head * hd * 2 + hd + d];
}

// ---- conv1d depthwise causal step (in place): shift state, conv, silu ----
// x: [conv_dim] new sample (in/out); state: [conv_dim, k]; w: [conv_dim, k]
extern "C" __global__ void conv1d_step(float* x, float* state, const float* w, int conv_dim, int k) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* st = state + c * k;
    for (int j = 1; j < k; j++) st[j - 1] = st[j];
    st[k - 1] = x[c];
    float acc = 0.0f;
    for (int j = 0; j < k; j++) acc += w[c * k + j] * st[j];
    x[c] = silu_f(acc);
}

// ---- Gated delta-rule recurrent step (linear attention), one block per head ----
// Inputs (post-conv): qkv: [conv_dim] split q[nh*kd],k[nh*kd],v[nh*vd]; b[nh],a[nh]
// state: [nh, kd, vd]; out: [nh, vd] (core attention output, pre-norm)
// one block per head, blockDim = kd (128). kd==vd here.
extern "C" __global__ void delta_step(float* out,
                                      const float* q_in, const float* k_in, const float* v_in,
                                      const float* b_in, const float* a_in,
                                      float* state,
                                      int nh, int kd, int vd,
                                      const float* a_log, const float* dt_bias) {
    int head = blockIdx.x;
    int a = threadIdx.x; // 0..kd-1
    extern __shared__ float sh[];
    float* Srow = sh;                 // kd
    float* kv_mem = sh + kd;          // vd
    float* vbuf = sh + kd + vd;       // vd
    float* delta = sh + kd + 2 * vd;  // vd
    float* qrow = sh + kd + 3 * vd;   // kd
    float* krow = sh + kd + 3 * vd + kd; // kd

    float* S = state + head * kd * vd; // [kd, vd]
    float beta = sigmoid_f(b_in[head]);
    float sp = a_in[head] + dt_bias[head];
    sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
    float gt = __expf(-__expf(a_log[head]) * sp);

    // q,k: l2norm per head; q *= scale
    float qv = q_in[head * kd + a];
    float kv = k_in[head * kd + a];
    Srow[a] = qv * qv;
    __syncthreads();
    for (int s2 = kd / 2; s2 > 0; s2 >>= 1) { if (a < s2) Srow[a] += Srow[a + s2]; __syncthreads(); }
    float qn = rsqrtf(Srow[0] + 1e-6f);
    __syncthreads(); // ensure all read Srow[0] before we reuse Srow
    qv *= qn;
    Srow[a] = kv * kv;
    __syncthreads();
    for (int s2 = kd / 2; s2 > 0; s2 >>= 1) { if (a < s2) Srow[a] += Srow[a + s2]; __syncthreads(); }
    float kn = rsqrtf(Srow[0] + 1e-6f);
    __syncthreads();
    kv *= kn;                       // normalized k
    float scale = 1.0f / sqrtf((float)kd);
    qv *= scale;
    qrow[a] = qv;
    krow[a] = kv;                   // store normalized k
    __syncthreads();

    // S *= gt
    for (int bb = 0; bb < vd; bb++) S[a * vd + bb] *= gt;
    __syncthreads();

    // kv_mem[bb] = sum_a S[a,bb]*k[a]  (normalized k)
    int bb = a;
    float km = 0.0f;
    for (int aa = 0; aa < kd; aa++) km += S[aa * vd + bb] * krow[aa];
    kv_mem[bb] = km;
    vbuf[bb] = v_in[head * vd + bb];
    __syncthreads();

    // delta[bb] = (v[bb]-kv_mem[bb])*beta
    delta[bb] = (vbuf[bb] - kv_mem[bb]) * beta;
    __syncthreads();

    // S[a,bb] += k[a]*delta[bb]  (normalized k)
    float kk = krow[a];
    for (int bbb = 0; bbb < vd; bbb++) S[a * vd + bbb] += kk * delta[bbb];
    __syncthreads();

    // out[bb] = sum_a S[a,bb]*q[a]
    float o = 0.0f;
    for (int aa = 0; aa < kd; aa++) o += S[aa * vd + bb] * qrow[aa];
    out[head * vd + bb] = o;
}

// argmax is done on device (two-pass) below.

// ---- bf16<->f32 conversions ----
extern "C" __global__ void f32tobf16(__nv_bfloat16* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}
extern "C" __global__ void bf16tof32(float* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// FLASHNEXT-DF2-B (2026-10-23): the DFlash2 tap capture for a HYPER-CONNECTION trunk
// (qwen4_exp, hc_count = 4): the drafter is trained on the completed layer's residual
// AVERAGED over the hc streams (the artifact's SGLang patch:
// hidden_states.unflatten(-1, (hc_count, hidden)).mean(dim=-2)). The trunk's residual is
// token-major and rw = h*hc wide (token m at m*rw, stream s at +s*h — hc_norm_b's layout),
// which a cuMemcpy2D can neither average nor (at n > 1) even stride correctly, so the
// hc > 1 capture is this kernel; hc == 1 trunks keep the bit-identical D2D copy
// (dflash2::capture::capture_cols_into). dst: the tap staging, column m at m*dst_pitch,
// this tap's rows [tap_li*h, +h). Ascending stream order, f32 accumulate, one bf16 rounding.
extern "C" __global__ void df2_tap_hcmean_b(__nv_bfloat16* __restrict__ dst,
                                            const __nv_bfloat16* __restrict__ src,
                                            long long n_elems, int h, int hc, int tap_li,
                                            long long dst_pitch) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long gs = (long long)gridDim.x * blockDim.x;
    const long long rw = (long long)h * hc;
    for (; i < n_elems; i += gs) {
        const long long m = i / h;
        const int c = (int)(i % h);
        const __nv_bfloat16* row = src + m * rw + c;
        float acc = __bfloat162float(row[0]);
        for (int s = 1; s < hc; ++s) acc += __bfloat162float(row[(long long)s * h]);
        dst[m * dst_pitch + (long long)tap_li * h + c] = __float2bfloat16(acc / (float)hc);
    }
}

// ---- fused: residual += mixer, then out = rmsnorm(residual, w) * (1+w) ----
// one block over vector length n.
extern "C" __global__ void fused_residual_rmsnorm(float* out, float* residual, const float* mixer,
                                                  const float* w, int n, float eps) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float v = (tid < n) ? (residual[tid] + mixer[tid]) : 0.0f;
    residual[tid] = v;
    s[tid] = v * v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) { if (tid < s2) s[tid] += s[tid + s2]; __syncthreads(); }
    float inv = rsqrtf(s[0] / (float)n + eps);
    if (tid < n) out[tid] = v * inv * (1.0f + w[tid]);
}

// ---- argmax pass 1: each block reduces a chunk of logits -> (val,idx) into globals ----
extern "C" __global__ void argmax_pass1(int* out_idx, float* out_val, const float* logits, int n) {
    int bid = blockIdx.x;
    int bs = blockDim.x;
    extern __shared__ float sv[];
    int* si = (int*)(sv + bs);
    int tid = threadIdx.x;
    int gid = bid * bs + tid;
    float val = -1e30f; int idx = -1;
    if (gid < n) { val = logits[gid]; idx = gid; }
    sv[tid] = val; si[tid] = idx;
    __syncthreads();
    for (int s2 = bs / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) { if (sv[tid + s2] > sv[tid]) { sv[tid] = sv[tid + s2]; si[tid] = si[tid + s2]; } }
        __syncthreads();
    }
    if (tid == 0) { out_val[bid] = sv[0]; out_idx[bid] = si[0]; }
}

// ---- argmax pass 2: reduce per-block winners (m of them) into one index ----
extern "C" __global__ void argmax_pass2(int* token, const int* idxs, const float* vals, int m) {
    extern __shared__ float sv[];
    int* si = (int*)(sv + blockDim.x);
    int tid = threadIdx.x;
    float val = -1e30f; int idx = -1;
    if (tid < m) { val = vals[tid]; idx = idxs[tid]; }
    sv[tid] = val; si[tid] = idx;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) { if (sv[tid + s2] > sv[tid]) { sv[tid] = sv[tid + s2]; si[tid] = si[tid + s2]; } }
        __syncthreads();
    }
    if (tid == 0) token[0] = si[0];
}


// ===========================================================================================
// S3F — DFlash2 draft-block kernels (additive; the gpu_batch.cu serving family is untouched).
// bf16 activations (col-major [dim, B]), bf16 weights (row-major [out, in]), fp32 accumulate,
// fixed reduction orders (cross-rank bit-identity), no atomics. Reused serving kernels:
// rmsnorm_b / rmsnorm_perhead_b / rope_b / gather_rope_b / add_residual_b / silu_mul_b /
// write_kv_b (gpu_batch.cu). New here: the skinny GEMM, the ctx-side tiled GEMM, the grouped
// dynamic causal conv, and the band-masked dual-source GQA attention.
// ===========================================================================================

// ---- S3F skinny GEMM (gemm_dsp_b): one block per R output rows, 256 threads, 16 B vectorized
// W loads (uint4 = 8 bf16), x col-major [inn, M] read as M uint4 column loads (8 consecutive k
// each, 16 B-aligned since inn % 8 == 0) reused across the R rows. Templated on M (batch columns)
// and R (output rows/block) so the acc[R][M] register arrays never land in local memory
// (AGENTS.md §4). Fixed-order reduce: warp shuffle down, then the 8 warp partials in ascending
// warp order. W row-major [outn, inn]; x col-major [inn, M]; out col-major [outn, M].
template <int M, int R>
__device__ __forceinline__ void gemm_dsp_impl(__nv_bfloat16* __restrict__ out,
                                              const __nv_bfloat16* __restrict__ w,
                                              const __nv_bfloat16* __restrict__ x,
                                              int outn, int inn) {
    const int n0 = blockIdx.x * R;
    const int nvec = inn >> 3;                       // inn % 8 == 0 for every DFlash2 tensor
    const uint4* wrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = n0 + r;
        wrow[r] = reinterpret_cast<const uint4*>(w + (long long)(n < outn ? n : outn - 1) * (long long)inn);
    }
    const uint4* xcol[M];
#pragma unroll
    for (int m = 0; m < M; ++m)
        xcol[m] = reinterpret_cast<const uint4*>(x + (long long)m * inn);   // column m, k-major
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
    for (int i = threadIdx.x; i < nvec; i += 256) {
        uint4 wp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wp[r] = wrow[r][i];
        uint4 xm[M];
#pragma unroll
        for (int m = 0; m < M; ++m) xm[m] = xcol[m][i];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const __nv_bfloat16* w8 = reinterpret_cast<const __nv_bfloat16*>(&wp[r]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wv = __bfloat162float(w8[j]);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const __nv_bfloat16* x8 = reinterpret_cast<const __nv_bfloat16*>(&xm[m]);
                    acc[r][m] = fmaf(wv, __bfloat162float(x8[j]), acc[r][m]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int off = 16; off; off >>= 1) acc[r][m] += __shfl_down_sync(0xffffffffu, acc[r][m], off);
    __shared__ float wsum[8][R][M];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) wsum[wid][r][m] = acc[r][m];
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        // Mask covers exactly lanes 0..7 (the 8 warp partials) — a full mask here would be UB.
        const unsigned mask8 = 0xFFu;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float t[M];
#pragma unroll
            for (int m = 0; m < M; ++m) t[m] = wsum[lane][r][m];
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int off = 4; off; off >>= 1) t[m] += __shfl_down_sync(mask8, t[m], off);
            if (lane == 0 && n0 + r < outn) {
#pragma unroll
                for (int m = 0; m < M; ++m) out[(long long)m * outn + n0 + r] = __float2bfloat16(t[m]);
            }
        }
    }
}

// The two R values measured (R=4 best — see PLAN/B8_S3F_REPORT.md R4). M=8 = the fixed draft block.
extern "C" __global__ void __launch_bounds__(256) gemm_dsp_b_m8_r2(
    __nv_bfloat16* out, const __nv_bfloat16* w, const __nv_bfloat16* x, int outn, int inn) {
    gemm_dsp_impl<8, 2>(out, w, x, outn, inn);
}
extern "C" __global__ void __launch_bounds__(256) gemm_dsp_b_m8_r4(
    __nv_bfloat16* out, const __nv_bfloat16* w, const __nv_bfloat16* x, int outn, int inn) {
    gemm_dsp_impl<8, 4>(out, w, x, outn, inn);
}

// ---- S3F ctx-side tiled GEMM (gemm_tiled_b): deterministic register-blocked bf16 GEMM for the
// large-M cases (fc [5120,25600] @ [25600,C], k/v_proj [1024,5120] @ [5120,C]). out [N, M]
// col-major; W [N, K] row-major; x [K, M] col-major (the engine convention, element (k,m) at
// m*K + k). 8x8 register blocking, block (16,16)=256 threads, TK=16 smem staging. Fixed
// ascending-k accumulation, no atomics.
#define DF2_TN 128
#define DF2_TM 128
#define DF2_TK 16
extern "C" __global__ void __launch_bounds__(256) gemm_tiled_b(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x, int N, int K, int M) {
    __shared__ __nv_bfloat16 sW[DF2_TN][DF2_TK];
    __shared__ __nv_bfloat16 sX[DF2_TK][DF2_TM];
    const int ty = threadIdx.y, tx = threadIdx.x;      // 0..15
    const int n0 = blockIdx.y * DF2_TN;
    const int m0 = blockIdx.x * DF2_TM;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += DF2_TK) {
        // cooperative load sW[TN][TK]
        for (int i = ty * 16 + tx; i < DF2_TN * DF2_TK; i += 256) {
            const int r = i / DF2_TK, c = i % DF2_TK;
            const int nr = n0 + r, kc = k0 + c;
            sW[r][c] = (nr < N && kc < K) ? w[(long long)nr * K + kc] : __float2bfloat16(0.f);
        }
        // cooperative load sX[TK][TM] — x is col-major [K, M] (element (kc, mc) at mc*K + kc).
        for (int i = ty * 16 + tx; i < DF2_TK * DF2_TM; i += 256) {
            const int r = i / DF2_TM, c = i % DF2_TM;
            const int kc = k0 + r, mc = m0 + c;
            sX[r][c] = (kc < K && mc < M) ? x[(long long)mc * K + kc] : __float2bfloat16(0.f);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < DF2_TK; ++kk) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float wv = __bfloat162float(sW[ty * 8 + i][kk]);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(wv, __bfloat162float(sX[kk][tx * 8 + j]), acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int nr = n0 + ty * 8 + i;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int mc = m0 + tx * 8 + j;
            if (nr < N && mc < M) out[(long long)mc * N + nr] = __float2bfloat16(acc[i][j]);
        }
    }
}

// ---- S3F grouped dynamic causal 2-tap conv (DECISION M; model.py _grouped_dynamic_convolve).
// out[r,c] = (base[0,c] + dyn[r,0,g])*x[r,c] + (r>=1 ? (base[1,c] + dyn[r,1,g])*x[r-1,c] : 0)
// with g = c / gs (grouped channel). x/out col-major [hidden, n]; base [k, hidden] row-major for
// ONE side; dyn_all col-major [2*k*groups, n] (the full kernel_projection output); dyn_side is the
// row offset into dyn_all for this side (0 = prepare/side 0, k*groups = finish/side 1). k=2.
extern "C" __global__ void conv2_dynamic_b(__nv_bfloat16* __restrict__ out,
                                           const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ dyn_all,
                                           const __nv_bfloat16* __restrict__ base,
                                           int hidden, int n, int groups, int gs,
                                           int dyn_side, int dyn_stride) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n * hidden;
    if (idx >= total) return;
    const int r = (int)(idx / hidden);
    const int c = (int)(idx % hidden);
    const int g = c / gs;
    const float b0 = __bfloat162float(base[c]);
    const float b1 = __bfloat162float(base[hidden + c]);
    // dyn_all is [2*k*groups, n] col-major; `dyn_side` is the SIDE's row offset (side * k * groups)
    // and each tap o adds o*groups rows. dyn_all[r, dyn_side + o*groups + g].
    const float d0 = __bfloat162float(dyn_all[(long long)r * dyn_stride + dyn_side + g]);
    const float d1 = __bfloat162float(dyn_all[(long long)r * dyn_stride + dyn_side + groups + g]);
    float acc = (b0 + d0) * __bfloat162float(x[(long long)r * hidden + c]);
    if (r >= 1) acc += (b1 + d1) * __bfloat162float(x[(long long)(r - 1) * hidden + c]);
    out[(long long)r * hidden + c] = __float2bfloat16(acc);
}

// ---- S3F band-masked dual-source GQA attention (DECISION C). One block per (query row, q head),
// blockDim = hd (128). q [nh*hd, B] col-major (post q_norm + RoPE); k/v cache [nkv, stride, hd]
// (ctx rows 0..C-1, block rows C..C+7; stride is the allocated row pitch). Band: visible keys
// j in [lo, ntot) where lo = max(0, pos[b] - (window-1)); the upper band side is vacuous
// (in-block separation <= 7). Two-pass fp32 softmax (fixed ascending key order), deterministic.
// Args packed to fit the 12-arg cudarc launch cap: ntot_stride = (ntot<<16)|stride (both <2^13),
// nh_packed = (nh<<20)|(hd<<10)|nkv, window_B = (window<<4)|B.
extern "C" __global__ void __launch_bounds__(128) gqa_attn_band_b(
    __nv_bfloat16* __restrict__ out,          // [nh*hd, B] col-major
    const __nv_bfloat16* __restrict__ q,      // [nh*hd, B] col-major
    const __nv_bfloat16* __restrict__ k_cache,// [nkv, stride, hd]
    const __nv_bfloat16* __restrict__ v_cache,// [nkv, stride, hd]
    const int* pos,                            // [B] block key positions (C..C+7)
    long long ntot_stride, int nh_packed, int window_B, float scale) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const int ntot   = (int)(ntot_stride >> 16);
    const int stride = (int)(ntot_stride & 0xFFFF);
    const int causal = (window_B >> 30) & 1;
    const int window = (window_B & DF2_WB_WMASK) >> DF2_WB_SHIFT;
    // VOLATILE smem is LOAD-BEARING: ptxas -O2/-O3 (CUDA 13.0.88, sm_121) miscompiles this
    // kernel's barrier-ordered scores/red pattern — sporadically reorders a shared access
    // across bar.sync, so one block reads stale smem and emits a whole-block wrong output
    // (~1 bad launch per 1e2..1e4, always the tail blocks). volatile forbids the reorder;
    // ptxas -O0/-O1 and volatile-at-O3 are bit-stable over 4x10k launches (repro:
    // kernels/tests/sm121_ptxas_race_repro.cu). Do NOT silently drop the volatile.
    extern __shared__ volatile float sm[];
    const int b = blockIdx.x / nh;
    const int qh = blockIdx.x % nh;
    const int kvh = qh / (nh / nkv);
    const int d = threadIdx.x;                 // 0..hd-1 (blockDim == hd)
    const int qp = pos[b];
    int lo = qp - (window - 1);
    if (lo < 0) lo = 0;

    const int B = window_B & DF2_WB_MASK;             // S10R: unpacked (scores bound; see ring twin)
    const int C = ntot - B;
    const int j_end = causal ? (C + b + 1) : ntot;
    volatile float* qs = sm;              // [hd]
    // S10R — WINDOW-BOUNDED scores region, relative index j - lo (same bound + proof as
    // gqa_attn_band_ring_b; PLAN/B8_S10R_DISSECTION.md §4): min(window+B, ntot) slots.
    const int scores_len = (window + B < ntot) ? (window + B) : ntot;
    volatile float* scores = qs + hd;     // [scores_len], relative index j - lo
    volatile float* red = scores + scores_len;  // [32]
    qs[d] = __bfloat162float(q[(long long)b * (nh * hd) + (long long)qh * hd + d]);
    __syncthreads();

    const __nv_bfloat16* kbase = k_cache + (long long)kvh * (long long)stride * hd;
    const __nv_bfloat16* vbase = v_cache + (long long)kvh * (long long)stride * hd;

    // pass 1: scores + block max over [lo, j_end) — thread d owns keys j == lo+d (mod hd).
    float mx = -1e30f;
    for (int j = lo + d; j < j_end; j += hd) {
        const __nv_bfloat16* kr = kbase + (long long)j * hd;
        float s = 0.f;
        for (int dd = 0; dd < hd; ++dd) s = fmaf(qs[dd], __bfloat162float(kr[dd]), s);
        s *= scale;
        scores[j - lo] = s;
        mx = fmaxf(mx, s);
    }
    // The cross-warp reduce runs on lanes 0..nw (nw = hd/32); its shuffle mask MUST cover exactly
    // those lanes (a full 0xffffffff mask with the rest of the warp outside the branch deadlocks).
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((d & 31) == 0) red[d >> 5] = mx;
    __syncthreads();
    // cross-warp reduce: SERIAL ASCENDING on thread 0 (fixed order = the host mirror's; no
    // partial-mask/runtime-offset shuffles under divergence — the sm_121 nondeterminism hunt)
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v = fmaxf(v, red[w]);
        red[0] = v;
    }
    __syncthreads();
    mx = red[0];

    // pass 2: exp + sum over [lo, j_end). The accurate expf (~2 ulp) keeps the softmax close to
    // the oracle's correctly-rounded exp (the fast __expf is ~2+floor(1.16|x|) ulp).
    float l = 0.f;
    for (int j = lo + d; j < j_end; j += hd) { const float e = expf(scores[j - lo] - mx); scores[j - lo] = e; l += e; }
    for (int off = 16; off; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
    if ((d & 31) == 0) red[d >> 5] = l;
    __syncthreads();
    // serial ascending sum on thread 0 — the mirror's exact association
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v += red[w];
        red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];

    // pass 3: PV, ascending over [lo, j_end) — thread d reads every score, accumulates out[d].
    float acc = 0.f;
    for (int j = lo; j < j_end; ++j)
        acc = fmaf(scores[j - lo] * inv, __bfloat162float(vbase[(long long)j * hd + d]), acc);
    out[(long long)b * (nh * hd) + (long long)qh * hd + d] = __float2bfloat16(acc);
}

// ===========================================================================================
// S4F (K-DF2-2/3) — additive kernels: ring-KV band attention, radix top-16, selector walk.
// No existing kernel body modified (S3F discipline). All fixed-order, no atomics except the
// order-INDEPENDENT radix histogram (min/max/add on integers — commutative, deterministic).
// ===========================================================================================

// ---- S4F ring-KV band attention (gqa_attn_band_ring_b) -----------------------
// The production attention for the incremental ctx-injection path (workdoc §3.2): ctx KV lives
// in a C_ring-deep RING (ctx seq position j at cache row j % C_ring), the 8 block rows at
// physical rows [C_ring, C_ring+8) of the [nkv, stride=C_ring+8, hd] cache. A query at absolute
// position q_pos sees the trailing band [max(0, q_pos-2047), ntot) — <= 2048 ctx keys + the 8
// block keys — WINDOW-BOUNDED (no unbounded growth; the dossier §6.2 bound). The visit order,
// two-pass fp32 softmax tree and PV accumulation are IDENTICAL to gqa_attn_band_b, so a
// non-wrapping C (C <= C_ring) reproduces S3F's numbers bit-for-bit (the probe's control).
//   physical row of key j:  j < C (ctx)  -> j % C_ring
//                           j >= C (blk) -> C_ring + (j - C)
// Args packed: ntot_stride = ((u64)ntot<<32)|((u64)C_ring<<16)|stride; window_B=(window<<4)|B.
// S5F: `ntot_dev` (optional device i32) OVERRIDES the packed ntot when non-NULL — the CUDA-graph
// replay path needs ntot to vary per replay while the launch config (smem, args) is frozen at
// capture, so the graph writes the current ntot to a device int and passes its address here.
// Pass NULL/0 to keep the exact packed-arg behavior (bit-identical — the S4F probe path).
extern "C" __global__ void __launch_bounds__(128) gqa_attn_band_ring_b(
    __nv_bfloat16* __restrict__ out,          // [nh*hd, B] col-major
    const __nv_bfloat16* __restrict__ q,      // [nh*hd, B] col-major
    const __nv_bfloat16* __restrict__ k_cache,// [nkv, stride, hd]
    const __nv_bfloat16* __restrict__ v_cache,
    const int* pos,                            // [B] block key positions (ABSOLUTE C..C+7)
    unsigned long long ntot_stride, const int* ntot_dev, int nh_packed, int window_B, float scale) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const int ntot    = ntot_dev ? *ntot_dev : (int)(ntot_stride >> 32);
    const int C_ring  = (int)((ntot_stride >> 16) & 0xFFFF);
    const int stride  = (int)(ntot_stride & 0xFFFF);
    const int causal  = (window_B >> 30) & 1;
    const int window  = (window_B & DF2_WB_WMASK) >> DF2_WB_SHIFT;
    const int B       = window_B & DF2_WB_MASK;
    const int C = ntot - B;                    // committed ctx rows
    // VOLATILE smem is LOAD-BEARING: ptxas -O2/-O3 (CUDA 13.0.88, sm_121) miscompiles this
    // kernel's barrier-ordered scores/red pattern — sporadically reorders a shared access
    // across bar.sync, so one block reads stale smem and emits a whole-block wrong output
    // (~1 bad launch per 1e2..1e4, always the tail blocks). volatile forbids the reorder;
    // ptxas -O0/-O1 and volatile-at-O3 are bit-stable over 4x10k launches (repro:
    // kernels/tests/sm121_ptxas_race_repro.cu). Do NOT silently drop the volatile.
    extern __shared__ volatile float sm[];
    const int b  = blockIdx.x / nh;
    const int qh = blockIdx.x % nh;
    const int kvh = qh / (nh / nkv);
    const int d = threadIdx.x;
    const int qp = pos[b];
    int lo = qp - (window - 1);
    if (lo < 0) lo = 0;
    const int j_end = causal ? (C + b + 1) : ntot;

    volatile float* qs = sm;              // [hd]
    // S10R — the scores region is WINDOW-BOUNDED, indexed RELATIVELY (scores[j - lo]): the
    // visit range [lo, ntot) spans at most window+B-1 entries (lo = max(0,qp-(window-1)),
    // qp >= C, ntot = C+B), so min(window+B, ntot) slots always suffice. The old absolute
    // layout ([ntot] slots) sized smem by TOTAL context and capped ctx at 12120 (the 48 KiB
    // dynamic-smem default); this bound is ctx-INDEPENDENT (PLAN/B8_S10R_DISSECTION.md §4).
    // Values stored/loaded and every reduction tree are UNCHANGED — only the base offset.
    const int scores_len = (window + B < ntot) ? (window + B) : ntot;
    volatile float* scores = qs + hd;     // [scores_len], relative index j - lo
    volatile float* red = scores + scores_len;  // [32]
    qs[d] = __bfloat162float(q[(long long)b * (nh * hd) + (long long)qh * hd + d]);
    __syncthreads();

    const __nv_bfloat16* kbase = k_cache + (long long)kvh * (long long)stride * hd;
    const __nv_bfloat16* vbase = v_cache + (long long)kvh * (long long)stride * hd;

    // pass 1: scores + band max, ascending key index (same schedule as gqa_attn_band_b).
    float mx = -1e30f;
    for (int j = lo + d; j < j_end; j += hd) {
        const int rj = (j < C) ? (j % C_ring) : (C_ring + (j - C));
        const __nv_bfloat16* kr = kbase + (long long)rj * hd;
        float s = 0.f;
        for (int dd = 0; dd < hd; ++dd) s = fmaf(qs[dd], __bfloat162float(kr[dd]), s);
        s *= scale;
        scores[j - lo] = s;
        mx = fmaxf(mx, s);
    }
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((d & 31) == 0) red[d >> 5] = mx;
    __syncthreads();
    // cross-warp reduce: SERIAL ASCENDING on thread 0 (fixed order = the host mirror's; no
    // partial-mask/runtime-offset shuffles under divergence — the sm_121 nondeterminism hunt)
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v = fmaxf(v, red[w]);
        red[0] = v;
    }
    __syncthreads();
    mx = red[0];

    // pass 2: exp + sum (accurate expf, ~2 ulp — the documented S3F tail).
    float l = 0.f;
    for (int j = lo + d; j < j_end; j += hd) { const float e = expf(scores[j - lo] - mx); scores[j - lo] = e; l += e; }
    for (int off = 16; off; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
    if ((d & 31) == 0) red[d >> 5] = l;
    __syncthreads();
    // serial ascending sum on thread 0 — the mirror's exact association
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v += red[w];
        red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];

    // pass 3: PV, ascending over the band.
    float acc = 0.f;
    for (int j = lo; j < j_end; ++j) {
        const int rj = (j < C) ? (j % C_ring) : (C_ring + (j - C));
        acc = fmaf(scores[j - lo] * inv, __bfloat162float(vbase[(long long)rj * hd + d]), acc);
    }
    out[(long long)b * (nh * hd) + (long long)qh * hd + d] = __float2bfloat16(acc);
}

// ---- S4F deterministic radix top-16 (top16_b) --------------------------------
// The total order (DECISION L): (logit DESC, token-id ASC) — the SGLang _radix_topk answer,
// bit-deterministic. Two-level radix over the 16-bit bf16 total-order key
//   key16 = (bits & 0x8000) ? (~bits & 0xFFFF) : (bits | 0x8000)
// (monotone in the float value; sign folded in). bf16 keys are VALUE-UNIQUE, so the level-2
// group is exactly the tie set (equal logits) — resolved by ascending id, which is precisely
// (logit desc, id asc). Histogram atomics are INTEGER adds — order-independent, so the output
// is a pure function of the input bytes (the probe asserts two runs identical).
// Documented divergence vs the oracle's f32 compare: -0.0 vs +0.0 compare equal in f32 but
// order +0 > -0 by key; the probe asserts no +-0 pair straddles a top-16 boundary.
// grid: one block per row; logits bf16 [vocab, rows] col-major; out_vals f32 + out_ids u32
// [16, rows] col-major (element (k, row) at k*rows + row).
#define TOP16_K 16
#define TOP16_MAX_ENT 24
__device__ __forceinline__ unsigned short df2_key16(unsigned short bits) {
    return (bits & 0x8000u) ? (unsigned short)((~bits) & 0xFFFFu) : (unsigned short)(bits | 0x8000u);
}
__device__ __forceinline__ float df2_key_to_f32(unsigned key) {
    // inverse of df2_key16, then bf16->f32 (low 16 bits zero)
    const unsigned b16 = (key & 0x8000u) ? (key & 0x7FFFu) : ((~key) & 0xFFFFu);
    return __uint_as_float(b16 << 16);
}
extern "C" __global__ void __launch_bounds__(256) top16_b(
    float* __restrict__ out_vals, unsigned* __restrict__ out_ids,
    const __nv_bfloat16* __restrict__ logits, int vocab, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* lg = logits + (long long)row * vocab;
    __shared__ int hist[256];
    __shared__ int hist2[256];
    __shared__ int sdata[256];
    __shared__ int sh_thr[2];
    __shared__ int sh_need;
    __shared__ int sh_nent;
    __shared__ unsigned tie_ids[256 * TOP16_K];
    __shared__ unsigned ent_id[TOP16_MAX_ENT * 16];   // strictly-above entries (<= 15 real)
    __shared__ unsigned ent_key[TOP16_MAX_ENT * 16];
    const int tid = threadIdx.x;

    // ---- level 1: histogram of key16 >> 8 ----
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < vocab; i += 256)
        atomicAdd(&hist[df2_key16(*reinterpret_cast<const unsigned short*>(lg + i)) >> 8], 1);
    __syncthreads();
    if (tid == 255) {
        int cum = 0, bin = 255;
        while (bin >= 0) { cum += hist[bin]; if (cum >= TOP16_K) break; --bin; }
        sh_thr[0] = bin;
    }
    __syncthreads();
    const int tbin = sh_thr[0];
    sdata[tid] = (tid > tbin) ? hist[tid] : 0;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1) {
        if (tid < s2) sdata[tid] += sdata[tid + s2];
        __syncthreads();
    }
    const int above1 = sdata[0];              // ids strictly above the threshold bin (< 16)

    // ---- level 2: sub-histogram (key16 & 0xFF) of the threshold bin ----
    hist2[tid] = 0;
    __syncthreads();
    for (int i = tid; i < vocab; i += 256) {
        const unsigned key = df2_key16(*reinterpret_cast<const unsigned short*>(lg + i));
        if ((int)(key >> 8) == tbin) atomicAdd(&hist2[key & 0xFF], 1);
    }
    __syncthreads();
    if (tid == 255) {
        int cum = above1, sub = 255;
        while (sub >= 0) { cum += hist2[sub]; if (cum >= TOP16_K) break; --sub; }
        sh_thr[1] = sub;
        sh_need = TOP16_K - (cum - hist2[sub]);   // ids to take from the tie sub-bin (>= 1)
    }
    __syncthreads();
    const int tsub = sh_thr[1];
    const unsigned thr_key16 = (((unsigned)tbin) << 8) | ((unsigned)tsub & 0xFFu);
    const int need = sh_need;

    // ---- collection pass ----
    int loc_key[TOP16_MAX_ENT]; int loc_id[TOP16_MAX_ENT]; int nloc = 0;
    unsigned loc_tie[TOP16_K]; int ntie = 0;
    for (int i = tid; i < vocab; i += 256) {
        const unsigned key = df2_key16(*reinterpret_cast<const unsigned short*>(lg + i));
        if (key > thr_key16) {
            int p = 0;
            while (p < nloc && ((unsigned)loc_key[p] > key ||
                   ((unsigned)loc_key[p] == key && (unsigned)loc_id[p] < (unsigned)i))) ++p;
            if (p < TOP16_MAX_ENT) {
                for (int q = nloc < TOP16_MAX_ENT ? nloc : TOP16_MAX_ENT-1; q > p; --q)
                    { loc_key[q] = loc_key[q-1]; loc_id[q] = loc_id[q-1]; }
                loc_key[p] = (int)key; loc_id[p] = i;
                if (nloc < TOP16_MAX_ENT) ++nloc;
            }
        } else if (key == thr_key16) {
            int p = 0;
            while (p < ntie && loc_tie[p] < (unsigned)i) ++p;
            if (p < need) {
                for (int q = ntie < TOP16_K ? ntie : TOP16_K-1; q > p; --q) loc_tie[q] = loc_tie[q-1];
                loc_tie[p] = (unsigned)i;
                if (ntie < TOP16_K) ++ntie;
            }
        }
    }
    if (tid == 0) sh_nent = 0;
    __syncthreads();
    for (int q = 0; q < nloc; ++q) {
        const int slot = atomicAdd(&sh_nent, 1);
        if (slot < TOP16_MAX_ENT * 16) { ent_key[slot] = (unsigned)loc_key[q]; ent_id[slot] = (unsigned)loc_id[q]; }
    }
    for (int q = 0; q < ntie; ++q) tie_ids[tid * TOP16_K + q] = loc_tie[q];
    for (int q = ntie; q < TOP16_K; ++q) tie_ids[tid * TOP16_K + q] = 0xFFFFFFFFu;
    __syncthreads();
    const int nent = sh_nent;

    // ---- final merge (thread 0, serial): the 16 winners by (key desc, id asc) ----
    if (tid == 0) {
        unsigned vk[TOP16_K]; unsigned id[TOP16_K]; int cnt = 0;
        for (int e = 0; e < nent && e < TOP16_MAX_ENT * 16; ++e) {
            const unsigned key = ent_key[e]; const unsigned i = ent_id[e];
            int p = 0;
            while (p < cnt && (vk[p] > key || (vk[p] == key && id[p] < i))) ++p;
            if (p < TOP16_K) {
                for (int q = cnt >= TOP16_K ? TOP16_K-1 : cnt; q > p; --q) { vk[q]=vk[q-1]; id[q]=id[q-1]; }
                vk[p] = key; id[p] = i;
                if (cnt < TOP16_K) ++cnt;
            }
        }
        for (int t = 0; t < need && cnt < TOP16_K; ++t) {
            unsigned best = 0xFFFFFFFFu;
            for (int th = 0; th < 256; ++th) {
                const unsigned cand = tie_ids[th * TOP16_K];
                if (cand < best) best = cand;
            }
            if (best == 0xFFFFFFFFu) break;
            for (int th = 0; th < 256; ++th) {
                if (tie_ids[th * TOP16_K] == best) {
                    for (int q = 0; q + 1 < TOP16_K; ++q)
                        tie_ids[th * TOP16_K + q] = tie_ids[th * TOP16_K + q + 1];
                    tie_ids[th * TOP16_K + TOP16_K - 1] = 0xFFFFFFFFu;
                    break;
                }
            }
            const unsigned key = thr_key16;
            int p = 0;
            while (p < cnt && (vk[p] > key || (vk[p] == key && id[p] < best))) ++p;
            if (p < TOP16_K) {
                for (int q = cnt >= TOP16_K ? TOP16_K-1 : cnt; q > p; --q) { vk[q]=vk[q-1]; id[q]=id[q-1]; }
                vk[p] = key; id[p] = best;
                if (cnt < TOP16_K) ++cnt;
            }
        }
        for (int k = 0; k < TOP16_K; ++k) {          // row-major [rows, 16] — the walk's layout
            out_vals[row * TOP16_K + k] = df2_key_to_f32(vk[k]);
            out_ids[row * TOP16_K + k] = id[k];
        }
    }
}

// ---- Wave 2: Zero-spill Vocab-Parallel DFlash2 Top-16 Pack + Merge -----------
// Packs `(key16 << 32) | (0xFFFFFFFFu - global_id)` descending u64s so a single unsigned
// comparison implements exact `(logit DESC, global_id ASC)`. Zero local arrays (0 spills!).
__device__ __forceinline__ unsigned df2_okey16_canon(unsigned short bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0u;
    if (bits == 0x8000u) bits = 0x0000u;
    return (unsigned)((bits & 0x8000u) ? ((~bits) & 0xFFFFu) : (bits | 0x8000u));
}
__device__ __forceinline__ unsigned long long df2_pack_key(unsigned okey, unsigned global_id) {
    return ((unsigned long long)okey << 32) | (unsigned long long)(0xFFFFFFFFu - global_id);
}
template <int N>
__device__ __forceinline__ void df2_bitonic_desc_u64(unsigned long long* arr) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) != 0);
                    const unsigned long long a = arr[i], b = arr[ixj];
                    if ((!asc && a < b) || (asc && a > b)) { arr[i] = b; arr[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
}

// Local top-16 over rank's vocab shard `[0..v_local)` with global ID offset `v_off`.
// Writes `out_packed[row * 16 + k]` (`rows * 16 * 8` bytes, 16-B aligned for all-gather).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) top16_pack_local_b(
    unsigned long long* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ logits, int v_local, int v_off, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* lg = logits + (long long)row * v_local;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int eff_k = (v_local < TOP16_K) ? v_local : TOP16_K;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[TOP16_K];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_tbin, sh_tsub, sh_cnt, sh_need_eq, sh_eq_got;

    hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < v_local; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        atomicAdd(&hist[ok >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, tb = 0;
        for (int b = 255; b >= 0; --b) {
            cum += (int)hist[b];
            if (cum >= eff_k) { tb = b; break; }
        }
        sh_tbin = tb;
        sh_cnt = 0;
    }
    sub_hist[tid] = 0u;
    __syncthreads();
    const int tbin = sh_tbin;

    for (int i = tid; i < v_local; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        const int hi = (int)(ok >> 8);
        if (hi > tbin) {
            const int p = atomicAdd(&sh_cnt, 1);
            if (p < eff_k) cands[p] = df2_pack_key(ok, (unsigned)(v_off + i));
        } else if (hi == tbin) {
            atomicAdd(&sub_hist[ok & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = sh_cnt, ts = 0, neq = 0;
        for (int s = 255; s >= 0; --s) {
            const int c = (int)sub_hist[s];
            if (cum + c >= eff_k) { ts = s; neq = eff_k - cum; break; }
            cum += c;
        }
        sh_tsub = ts;
        sh_need_eq = neq;
        sh_eq_got = 0;
    }
    __syncthreads();
    const int tsub = sh_tsub;
    const int need_eq = sh_need_eq;
    const int eq_start = eff_k - need_eq;
    const unsigned thr_key = ((unsigned)tbin << 8) | (unsigned)tsub;

    for (int base = 0; base < v_local; base += 256) {
        const int i = base + tid;
        unsigned ok = 0u;
        bool is_gt = false, is_eq = false;
        if (i < v_local) {
            ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
            is_gt = ((int)(ok >> 8) == tbin) && ((int)(ok & 0xFFu) > tsub);
            is_eq = (ok == thr_key);
        }
        if (is_gt) {
            const int p = atomicAdd(&sh_cnt, 1);
            if (p < eq_start) cands[p] = df2_pack_key(ok, (unsigned)(v_off + i));
        }
        const int got = sh_eq_got;
        if (got < need_eq && __syncthreads_or(is_eq)) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) sh_wcnt[warp] = (unsigned)__popc(mask);
            __syncthreads();
            if (is_eq) {
                int off = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < warp) off += (int)sh_wcnt[w];
                off += __popc(mask & ((1u << lane) - 1u));
                if (off < need_eq) cands[eq_start + off] = df2_pack_key(ok, (unsigned)(v_off + i));
            }
            __syncthreads();
            if (tid == 0) {
                int tot = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += (int)sh_wcnt[w];
                sh_eq_got = tot;
            }
            __syncthreads();
        }
    }
    if (tid >= eff_k && tid < TOP16_K) cands[tid] = 0ULL;
    __syncthreads();
    df2_bitonic_desc_u64<TOP16_K>(cands);
    if (tid < TOP16_K) out_packed[(long long)row * TOP16_K + tid] = cands[tid];
}

// Merge `world` ranks' `[rows][16]` packed top-16 candidates into global bit-exact `out_vals`/`out_ids`.
// `gathered` layout: `[rank][row][16]` (rank r at `r * rows * 16 + row * 16 + k`), world <= 8.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) df2_merge_top16_b(
    float* __restrict__ out_vals, unsigned* __restrict__ out_ids,
    const unsigned long long* __restrict__ gathered, int world, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[128];
    const int r = tid >> 4, k = tid & 15;
    pool[tid] = (r < world) ? gathered[((long long)r * rows + row) * TOP16_K + k] : 0ULL;
    __syncthreads();
    df2_bitonic_desc_u64<128>(pool);
    if (tid < TOP16_K) {
        const unsigned long long pk = pool[tid];
        const unsigned key16 = (unsigned)(pk >> 32);
        const unsigned gid = 0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu);
        out_vals[(long long)row * TOP16_K + tid] = df2_key_to_f32(key16);
        out_ids[(long long)row * TOP16_K + tid] = gid;
    }
}

// ---- S4F fused selector walk (df2_sel_walk_b) --------------------------------
// The greedy chain (DECISION L/E) in SGLang _selector_walk_kernel's shape: ONE block walks the
// 7 positions serially and computes the codebook dot products IN the kernel (the walk IS the
// consumer — no intermediate scores round-trip). Per position: a = pred_codebook[prev][tid] *
// hp[p][tid] (one product per lane); per candidate k: s_k = unary[k] + sum_r a*succ[cand_k][r]
// via a 256-lane shuffle-DOWN tree (offsets 16..1) then a SERIAL ASCENDING sum of the 8 warp
// partials on thread 0 — a single fixed order, mirrored exactly on the host. All barriers are
// block-uniform. The argmax is a strictly-greater scan (FIRST maximal index = the oracle's
// tie-break) computed redundantly by every lane — no divergence, no atomics, deterministic.
//   hp [7,256] f32; cand [7,16] u32; unary [7,16] f32; pred/succ [vocab,256] bf16 row-major;
//   tokens [7] u32; scores_out [7,16] f32 row-major [p*16+k].
// ===== F8-CATCHUP two-stage draft head =====
// Stage 1 of the quality-neutral head cut (13.5 ms bf16 full-vocab pass -> ~3 ms NVFP4 coarse
// pass + exact bf16 re-rank of a 256-token shortlist). The COARSE ranking only has to keep the
// true bf16 top-16 inside the shortlist (recall@256); the FINAL logits the tree consumes are
// recomputed EXACTLY in bf16 from the original head rows and original hiddens, so downstream
// (top16_b, walk) is bit-identical to the plain bf16 path whenever the shortlist contains the
// bf16 top-16. Both kernels are deterministic (fixed orders, no float atomics).

// Coarse shortlist: per token-column j, the EXACT 256 ids with the largest bf16 keys
// (2-level radix selection using canonical ordered keys `df2_okey16_canon`, with exact
// deterministic ascending-id tie-break on the threshold key — 100% bit-identical across
// all TP ranks and runs, and guaranteed to overwrite all 256 slots).
//   logits [vocab, cols] col-major (bf16); out_idx [cols, 256] u32.
extern "C" __global__ void __launch_bounds__(256) df2_top256_b(
    unsigned* __restrict__ out_idx, const __nv_bfloat16* __restrict__ logits,
    int vocab, int cols) {
    const int col = blockIdx.x;
    if (col >= cols) return;
    const __nv_bfloat16* lg = logits + (long long)col * vocab;
    unsigned* dst = out_idx + (long long)col * 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int eff_k = (vocab < 256) ? vocab : 256;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5]; // [0]=tbin, [1]=tsub, [2]=cnt, [3]=need_eq, [4]=eq_got

    hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < vocab; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        atomicAdd(&hist[ok >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, tb = 0;
        for (int b = 255; b >= 0; --b) {
            cum += (int)hist[b];
            if (cum >= eff_k) { tb = b; break; }
        }
        sh_meta[0] = tb;
        sh_meta[2] = 0;
    }
    sub_hist[tid] = 0u;
    __syncthreads();
    const int tbin = sh_meta[0];

    for (int i = tid; i < vocab; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        const int hi = (int)(ok >> 8);
        if (hi > tbin) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eff_k) dst[p] = (unsigned)i;
        } else if (hi == tbin) {
            atomicAdd(&sub_hist[ok & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = sh_meta[2], ts = 0, neq = 0;
        for (int s = 255; s >= 0; --s) {
            const int c = (int)sub_hist[s];
            if (cum + c >= eff_k) { ts = s; neq = eff_k - cum; break; }
            cum += c;
        }
        sh_meta[1] = ts;
        sh_meta[3] = neq;
        sh_meta[4] = 0;
    }
    __syncthreads();
    const int tsub     = sh_meta[1];
    const int need_eq  = sh_meta[3];
    const int eq_start = eff_k - need_eq;
    const unsigned thr_key = ((unsigned)tbin << 8) | (unsigned)tsub;

    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        unsigned ok = 0u;
        bool is_gt = false, is_eq = false;
        if (i < vocab) {
            ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
            is_gt = ((int)(ok >> 8) == tbin) && ((int)(ok & 0xFFu) > tsub);
            is_eq = (ok == thr_key);
        }
        if (is_gt) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eq_start) dst[p] = (unsigned)i;
        }
        const int got = sh_meta[4];
        if (got < need_eq && __syncthreads_or(is_eq)) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) sh_wcnt[warp] = (unsigned)__popc(mask);
            __syncthreads();
            if (is_eq) {
                int off = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < warp) off += (int)sh_wcnt[w];
                off += __popc(mask & ((1u << lane) - 1u));
                if (off < need_eq) dst[eq_start + off] = (unsigned)i;
            }
            __syncthreads();
            if (tid == 0) {
                int tot = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += (int)sh_wcnt[w];
                sh_meta[4] = tot;
            }
            __syncthreads();
        }
    }
    if (tid >= eff_k) dst[tid] = 0u;
}

// Stage 2: exact bf16 re-rank. Each block recomputes logits[col][idx] as the fp32 dot of the
// ORIGINAL bf16 head row with the ORIGINAL hidden column (identical accumulation order to
// gemm_binv_b's row-dot: 256 threads x 20 elements, ascending serial tree — bitwise equal is NOT
// required vs gemm_binv_b, only "the exact bf16 head applied to the exact hidden"; ties then
// resolve exactly as the plain path would on THESE logits).
//   logits [vocab, 7] col-major; idx [7,256] u32; W head [vocab, hidden] bf16 row-major;
//   x base = hidden col-0 pointer (col j at x + j*hidden).
extern "C" __global__ void __launch_bounds__(256) df2_head_rerank_b(
    __nv_bfloat16* __restrict__ logits, const unsigned* __restrict__ idx,
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
    int vocab, int hidden, int cols) {
    const int slot = blockIdx.x & 255;
    const int col = blockIdx.x >> 8;
    if (col >= cols) return;
    const unsigned row = idx[(long long)col * 256 + slot];
    const __nv_bfloat16* w = W + (long long)row * hidden;
    const __nv_bfloat16* xv = x + (long long)col * hidden;
    const int tid = threadIdx.x;
    float acc = 0.f;
    for (int i = tid; i < hidden; i += 256)
        acc += __bfloat162float(w[i]) * __bfloat162float(xv[i]);
    __shared__ float red[256];
    red[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) logits[(long long)col * vocab + row] = __float2bfloat16(red[0]);
}

extern "C" __global__ void __launch_bounds__(256) df2_sel_walk_b(
    unsigned* __restrict__ tokens, float* __restrict__ scores_out,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev, int rank, int nlevels) {
    __shared__ float sh_sc[16];
    __shared__ float sh_warp[8];
    const int tid = threadIdx.x;
    const int R = rank;                        // 256
    unsigned prev = anchor_dev ? *anchor_dev : anchor;
    // DF2 block-16: nlevels is the chain length (block-1: 7 today, 15 at block 16). The
    // per-position work below is unchanged; only the trip count is a parameter.
    for (int p = 0; p < nlevels; ++p) {
        const float a = __bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[p * R + tid];
        for (int k = 0; k < 16; ++k) {
            const float prod = a * __bfloat162float(succ_codebook[(long long)cand[p * 16 + k] * R + tid]);
            float t = prod;
            #pragma unroll
            for (int off = 16; off; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if ((tid & 31) == 0) sh_warp[tid >> 5] = t;      // 8 warp leaders write
            __syncthreads();                                  // ALL threads (uniform)
            if (tid == 0) {
                float w = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) w += sh_warp[i];  // serial ascending cross-warp sum
                sh_sc[k] = unary[p * 16 + k] + w;
            }
            __syncthreads();                                  // ALL threads (uniform)
        }
        float best = sh_sc[0]; int bi = 0;
        #pragma unroll
        for (int k = 1; k < 16; ++k) if (sh_sc[k] > best) { best = sh_sc[k]; bi = k; }
        const unsigned tok = cand[p * 16 + bi];
        if (tid == 0) {
            tokens[p] = tok;
            for (int k = 0; k < 16; ++k) scores_out[p * 16 + k] = sh_sc[k];
        }
        prev = tok;
        __syncthreads();
    }
}

// ---- S5F2 sampled selector walk (df2_sel_walk_sample_b) ----------------------
// The S4F walk's score computation (identical fixed-order reduction), but each position DRAWS
// a multinomial sample over the 16 candidates at `temperature` instead of the argmax — the
// SGLang `CandidateSelector.sample_path` semantics (softmax(scores/T), `uniforms.ge(cumsum)`
// multinomial pick). Outputs are packed to keep the launch at the 12-arg cudarc cap:
//   out_tok[0..7]           the DRAWN draft tokens; out_tok[7 + 16p + k] the candidate ids
//   out_q[0..7]             the drawn candidate's softmax weight per position (the q in the
//                           real-q RS accept u*q < p); out_q[7 + 16p + k] the candidate
//                           weights (the exact relu(p - q) verify residual's q table).
// RNG: per-position seeds (host-derived from the step key, RNG_DOM_DF2_SEL); the draw is the
// same LCG + (sr>>8) uniform class as spec_verify_b. The draw is a scalar computed by thread 0
// and broadcast through shared memory (the walk's predecessor must be warp-uniform).
extern "C" __global__ void __launch_bounds__(256) df2_sel_walk_sample_b(
    unsigned* __restrict__ out_tok, float* __restrict__ out_q,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev,
    const unsigned int* seeds, float temperature, int rank_nlevels) {
    // cudarc caps a launch at 12 arguments, so rank (8 bits) and nlevels (8 bits) ride packed.
    const int rank = rank_nlevels >> 8;
    const int nlevels = rank_nlevels & 0xFF;
    __shared__ float sh_sc[16];
    __shared__ float sh_warp[8];
    __shared__ unsigned sh_prev;
    const int tid = threadIdx.x;
    const int R = rank;                        // 256
    unsigned prev = anchor_dev ? *anchor_dev : anchor;
    // Graph-capture support: negative `temperature` reads float bits from `seeds[nlevels]`.
    float temp_val = (temperature < 0.0f) ? __uint_as_float(seeds[nlevels]) : temperature;
    float inv_t = (temp_val > 0.f) ? (1.0f / temp_val) : 1.0f;
    // DF2 block-16: nlevels = block-1 (7 today, 15 at block 16). The output layout keeps the
    // `[nlevels]` drawn-token/q prefix and the `[nlevels + 16p + k]` candidate tables, so the
    // host-side strides are nlevels-derived rather than the constant 7.
    for (int p = 0; p < nlevels; ++p) {
        const float a = __bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[p * R + tid];
        for (int k = 0; k < 16; ++k) {
            const float prod = a * __bfloat162float(succ_codebook[(long long)cand[p * 16 + k] * R + tid]);
            float t = prod;
            #pragma unroll
            for (int off = 16; off; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if ((tid & 31) == 0) sh_warp[tid >> 5] = t;      // 8 warp leaders write
            __syncthreads();                                  // ALL threads (uniform)
            if (tid == 0) {
                float w = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) w += sh_warp[i];  // serial ascending cross-warp sum
                sh_sc[k] = unary[p * 16 + k] + w;
            }
            __syncthreads();                                  // ALL threads (uniform)
        }
        if (tid == 0) {
            // softmax over the 16 candidates at `temperature`
            float mx = sh_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (sh_sc[k] > mx) mx = sh_sc[k];
            float sum = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float e = __expf((sh_sc[k] - mx) * inv_t);
                out_q[nlevels + p * 16 + k] = e;                    // unnormalized scratch
                sum += e;
            }
            // P3(b) fix: normalize ALL 16 entries BEFORE the draw. The prior code normalized
            // in-place inside the multinomial loop and `break`ed on the chosen candidate, leaving
            // the tail entries (k > chosen) at their RAW exp values — the candidate q table fed to
            // spec_verify_realq_b's exact relu(p-q) residual was then a MIX of normalized and raw
            // weights (qsum != 1), biasing the reject-side distribution. The draw itself is
            // bit-identical (same cumsum, same ru, same chosen); only the table is corrected.
            #pragma unroll
            for (int k = 0; k < 16; ++k) out_q[nlevels + p * 16 + k] /= sum;
            // multinomial draw: first candidate whose cumulative mass strictly exceeds u
            // (the vendor's `uniforms.ge(cumsum)` pick). q_rows = the drawn candidate's weight.
            unsigned int sr = seeds[p];
            sr = sr * 1664525u + 1013904223u;
            float ru = (sr >> 8) * (1.0f / 16777216.0f);
            float cum = 0.f; int chosen = 15;
            for (int k = 0; k < 16; ++k) {
                cum += out_q[nlevels + p * 16 + k];
                if (ru < cum) { chosen = k; break; }
            }
            const unsigned tok = cand[p * 16 + chosen];
            out_tok[p] = tok;
            out_q[p] = out_q[nlevels + p * 16 + chosen];
            for (int k = 0; k < 16; ++k) out_tok[nlevels + p * 16 + k] = cand[p * 16 + k];
            sh_prev = tok;
        }
        __syncthreads();
        prev = sh_prev;
        __syncthreads();
    }
}

// ============================================================================
// Qwen4-35B-A3B DWarp-v1 Kernels (Zero-Spill, CUDA-Graph-Safe, Top-64)
// Exact op-for-op match to qwen4_dwarp_model.py + eval_qwen4_dwarp.py.
// ============================================================================

// 1. Block input adapter: Carry-Over Edit blend (is_carry==1), Pass-2 commit_embed (is_carry==2),
//    slot_pos_embed, and samp_to_h(s16).
//    h / carry_emb / edit_proj_out: col-major [hidden, block]; slot_pos_embed: [max_block, hidden].
extern "C" __global__ void __launch_bounds__(256) dwarp_block_in_b(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ carry_emb,
    const __nv_bfloat16* __restrict__ edit_proj_out,
    const __nv_bfloat16* __restrict__ edit_gate_tanh,
    const __nv_bfloat16* __restrict__ slot_pos_embed,
    const __nv_bfloat16* __restrict__ samp_h,
    const __nv_bfloat16* __restrict__ commit_embed,
    const int* __restrict__ is_carry,
    int hidden, int block) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden * block) return;
    const int b = idx / hidden;
    const int d = idx - b * hidden;
    __nv_bfloat16 hv = h[idx];
    const int ic = is_carry ? is_carry[b] : 0;
    if (ic == 1) {
        const float hvf = __bfloat162float(hv);
        const float cef = __bfloat162float(carry_emb[idx]);
        const float gf  = __bfloat162float(edit_gate_tanh[d]);
        const float epf = __bfloat162float(edit_proj_out[idx]);
        const float diff = __bfloat162float(__float2bfloat16(cef - hvf));
        const float term = __bfloat162float(__float2bfloat16(gf * diff));
        const float b1   = __bfloat162float(__float2bfloat16(hvf + term));
        hv = __float2bfloat16(b1 + epf);
    } else if (ic == 2 && commit_embed) {
        hv = __float2bfloat16(__bfloat162float(hv) + __bfloat162float(commit_embed[d]));
    }
    hv = __float2bfloat16(__bfloat162float(hv) + __bfloat162float(slot_pos_embed[idx]));
    hv = __float2bfloat16(__bfloat162float(hv) + __bfloat162float(samp_h[d]));
    h[idx] = hv;
}

// 2. Late-depth convergence delta: delta_raw[:, c] = rmsnorm_no_weight(tap[last] - tap[0], eps).
//    Grid: (m, 1, 1), Block: (256, 1, 1). Zero spills.
extern "C" __global__ void __launch_bounds__(256) dwarp_tap_delta_norm_b(
    __nv_bfloat16* __restrict__ delta_raw,
    const __nv_bfloat16* __restrict__ taps,
    int hidden, int tap_concat, int n_taps, int m, float eps) {
    const int col = blockIdx.x;
    if (col >= m) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* t0 = taps + (long long)col * tap_concat;
    const __nv_bfloat16* tL = t0 + (long long)(n_taps - 1) * hidden;
    __nv_bfloat16* out = delta_raw + (long long)col * hidden;
    float ss = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        const float df = __bfloat162float(__float2bfloat16(__bfloat162float(tL[d]) - __bfloat162float(t0[d])));
        ss += df * df;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh_w[w];
        sh_w[0] = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();
    const float inv = sh_w[0];
    for (int d = tid; d < hidden; d += 256) {
        const float df = __bfloat162float(__float2bfloat16(__bfloat162float(tL[d]) - __bfloat162float(t0[d])));
        out[d] = __float2bfloat16(df * inv);
    }
}

// 3. Scatter projected delta_256 columns [delta_rank, m] into delta_ring[wrow[c], :].
extern "C" __global__ void __launch_bounds__(256) dwarp_delta_scatter_b(
    __nv_bfloat16* __restrict__ delta_ring,
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ wrow,
    int delta_rank, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * delta_rank) return;
    const int c = idx / delta_rank;
    const int r = idx - c * delta_rank;
    delta_ring[(long long)wrow[c] * delta_rank + r] = src[(long long)c * delta_rank + r];
}

// 4. Context/delta/sampler-modulated hidden projection:
//      hp_mod[k, r] = hp_bf16[k, r] * (1 + tanh(pg_h[k, r] + dot(pg_w_d[r], delta_256) + dot(pg_w_s[r], s16) + pg_bias[r]))
//    Reads anchor_prev = (ntot - B - 1) % C_ring from delta_ring (100% CUDA-graph safe!).
//    Grid: (rank, 1, 1), Block: (32, 1, 1). 12 args. Zero spills.
extern "C" __global__ void __launch_bounds__(32) dwarp_pair_gate_mod_b(
    float* __restrict__ hp_f32,
    const __nv_bfloat16* __restrict__ hp_bf16,
    const __nv_bfloat16* __restrict__ pg_h,
    const __nv_bfloat16* __restrict__ pg_w_d,
    const __nv_bfloat16* __restrict__ pg_w_s,
    const __nv_bfloat16* __restrict__ pg_bias,
    const __nv_bfloat16* __restrict__ delta_ring,
    const __nv_bfloat16* __restrict__ s16,
    const int* __restrict__ ntot_dev,
    unsigned long long ntot_ring_b,
    int rank_dr, int levels) {
    const int R  = rank_dr >> 16;
    const int DR = rank_dr & 0xFFFF;
    const int r  = blockIdx.x;
    if (r >= R) return;
    const int lane = threadIdx.x;

    const int ntot   = ntot_dev ? *ntot_dev : (int)(ntot_ring_b >> 32);
    const int C_ring = (int)((ntot_ring_b >> 16) & 0xFFFF);
    const int B      = (int)(ntot_ring_b & 0xFFFF);
    int anchor_prev  = ntot - B - 1;
    if (anchor_prev < 0) anchor_prev = 0;
    const int drow   = anchor_prev % C_ring;

    const __nv_bfloat16* dvec = delta_ring + (long long)drow * DR;
    const __nv_bfloat16* wd   = pg_w_d + (long long)r * DR;
    const __nv_bfloat16* ws   = pg_w_s + (long long)r * 16;

    float acc = 0.0f;
    for (int j = lane; j < DR; j += 32) {
        acc += __bfloat162float(wd[j]) * __bfloat162float(dvec[j]);
    }
    if (lane < 16) {
        acc += __bfloat162float(ws[lane]) * __bfloat162float(s16[lane]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    const float ds_bias = __shfl_sync(0xFFFFFFFFu, acc + __bfloat162float(pg_bias[r]), 0);

    if (lane < levels) {
        const long long off = (long long)lane * R + r;
        const float pre  = __bfloat162float(__float2bfloat16(__bfloat162float(pg_h[off]) + ds_bias));
        const float gate = __bfloat162float(__float2bfloat16(tanhf(pre)));
        const float hpv  = __bfloat162float(hp_bf16[off]);
        const float hpm  = __bfloat162float(__float2bfloat16(hpv * __bfloat162float(__float2bfloat16(1.0f + gate))));
        hp_f32[off] = hpm;
    }
}

// 4b. DWarp-v1 calibrated Leviathan confidence head (`conf_head`):
//     For each level j in [0..levels), computes:
//       x = [fin_pred[j] (hidden), a_vec[j] (R), delta_256 (DR), s16 (16)]
//       conf_probs[j] = sigmoid(conf_fc2(silu(conf_fc1(x))))
//     `conf_meta` packs: [0..64] fc1_b, [64..128] fc2_w, [128] fc2_b,
//     and at bf16 offset 130 (byte 260, 4-byte aligned): int32[5] = {hidden, R, DR, C_ring, B}.
//     Grid: (levels, 1, 1), Block: (256, 1, 1). Zero spills, graph-capture safe.
extern "C" __global__ void __launch_bounds__(256) dwarp_conf_head_b(
    float* __restrict__ conf_probs,
    const __nv_bfloat16* __restrict__ fin_pred,
    const float* __restrict__ hp_f32,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ delta_ring,
    const __nv_bfloat16* __restrict__ s16,
    const __nv_bfloat16* __restrict__ fc1_w,
    const __nv_bfloat16* __restrict__ conf_meta,
    const unsigned int* __restrict__ draft_toks,
    const unsigned int* __restrict__ anchor_dev,
    const int* __restrict__ ntot_dev,
    unsigned long long imm_anchor_ntot) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int* hdr = reinterpret_cast<const int*>(conf_meta + 130);
    const int hidden = hdr[0];
    const int R      = hdr[1];
    const int DR     = hdr[2];
    const int C_ring = hdr[3];
    const int imm_hi = (int)(imm_anchor_ntot >> 32);
    // In graph_mode (ntot_dev != nullptr), imm_hi carries eff_block (8 or 16) so dual-block
    // B=8/B=16 graphs resolve exact `anchor_prev = ntot - eff_block - 1 = nprev - 1`.
    const int B      = (ntot_dev && imm_hi > 0) ? imm_hi : hdr[4];

    const int ntot = ntot_dev ? *ntot_dev : imm_hi;
    const unsigned int anchor = anchor_dev ? *anchor_dev : (unsigned int)(imm_anchor_ntot & 0xFFFFFFFFull);
    const unsigned int prev_tok = (j == 0) ? anchor : draft_toks[j - 1];

    int anchor_prev = ntot - B - 1;
    if (anchor_prev < 0) anchor_prev = 0;
    const int drow = anchor_prev % C_ring;

    __shared__ float sh_a[256];
    __shared__ float sh_d[256];
    __shared__ float sh_s[16];
    __shared__ float sh_out[64];

    if (tid < R) {
        const float pv = __bfloat162float(pred_cb[(long long)prev_tok * R + tid]);
        const float hv = hp_f32[(long long)j * R + tid];
        sh_a[tid] = __bfloat162float(__float2bfloat16(pv * hv));
    }
    if (tid < DR) {
        sh_d[tid] = __bfloat162float(delta_ring[(long long)drow * DR + tid]);
    }
    if (tid < 16) {
        sh_s[tid] = __bfloat162float(s16[tid]);
    }
    __syncthreads();

    const int in_dim = hidden + R + DR + 16;
    const __nv_bfloat16* fp = fin_pred + (long long)j * hidden;
    for (int r = warp; r < 64; r += 8) {
        const __nv_bfloat16* wrow = fc1_w + (long long)r * in_dim;
        float acc = 0.0f;
        for (int d = lane; d < hidden; d += 32) {
            acc += __bfloat162float(wrow[d]) * __bfloat162float(fp[d]);
        }
        const __nv_bfloat16* wa = wrow + hidden;
        for (int d = lane; d < R; d += 32) {
            acc += __bfloat162float(wa[d]) * sh_a[d];
        }
        const __nv_bfloat16* wd = wa + R;
        for (int d = lane; d < DR; d += 32) {
            acc += __bfloat162float(wd[d]) * sh_d[d];
        }
        if (lane < 16) {
            acc += __bfloat162float(wd[DR + lane]) * sh_s[lane];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            const float pre = __bfloat162float(__float2bfloat16(acc + __bfloat162float(conf_meta[r])));
            const float act = __bfloat162float(__float2bfloat16(pre / (1.0f + expf(-pre))));
            sh_out[r] = act * __bfloat162float(conf_meta[64 + r]);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float v = sh_out[lane] + sh_out[lane + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            const float logit = v + __bfloat162float(conf_meta[128]);
            conf_probs[j] = 1.0f / (1.0f + expf(-logit));
        }
    }
}

// 4b. Coalesced tiny host readback pack at tail of round_graph_sample (<= 1,172 B single D2H):
//     [0..L)             = drafts[0..L]
//     [L..2*L)           = q_rows[0..L] (f32 bits)
//     [2*L..3*L)         = conf_probs[0..L] (f32 bits; 0 if conf_probs == nullptr)
//     [3*L..3*L+K)       = l0_cand_tok[0..K]
//     [3*L+K..3*L+2*K)   = l0_cand_q[0..K] (f32 bits)
//     [3*L+2*K..7*L+2*K) = top4_tok[j*4 + k] (j in 0..L, k in 0..4)
//     [7*L+2*K..11*L+2*K)= top4_q[j*4 + k]   (f32 bits)
extern "C" __global__ void __launch_bounds__(256) dwarp_pack_sample_host_b(
    unsigned int* __restrict__ out,
    const unsigned int* __restrict__ walk_out_tok,
    const float* __restrict__ walk_out_q,
    const float* __restrict__ conf_probs,
    int L, int K) {
    const int tid = threadIdx.x;
    const int total = 11 * L + 2 * K;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        unsigned int v = 0u;
        if (idx < L) {
            v = walk_out_tok[idx];
        } else if (idx < 2 * L) {
            v = __float_as_uint(walk_out_q[idx - L]);
        } else if (idx < 3 * L) {
            v = conf_probs ? __float_as_uint(conf_probs[idx - 2 * L]) : 0u;
        } else if (idx < 3 * L + K) {
            v = walk_out_tok[L + (idx - 3 * L)];
        } else if (idx < 3 * L + 2 * K) {
            v = __float_as_uint(walk_out_q[L + (idx - 3 * L - K)]);
        } else if (idx < 7 * L + 2 * K) {
            const int t = idx - (3 * L + 2 * K);
            const int j = t >> 2;
            const int k = t & 3;
            v = (k < K) ? walk_out_tok[L + j * K + k] : 0u;
        } else {
            const int t = idx - (7 * L + 2 * K);
            const int j = t >> 2;
            const int k = t & 3;
            v = (k < K) ? __float_as_uint(walk_out_q[L + j * K + k]) : 0u;
        }
        out[idx] = v;
    }
}

// 5. Zero-spill deterministic radix Top-64 (single-GPU + vocab-parallel pack/merge).
#define TOP64_K 64
__device__ __forceinline__ void df2_radix_top64_sh(
    const __nv_bfloat16* __restrict__ lg, int v_len, int v_off,
    unsigned long long* cands,
    unsigned* hist, unsigned* sub_hist,
    unsigned* sh_wcnt, int* sh_meta) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int eff_k = (v_len < TOP64_K) ? v_len : TOP64_K;

    hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < v_len; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        atomicAdd(&hist[ok >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, tb = 0;
        for (int b = 255; b >= 0; --b) {
            cum += (int)hist[b];
            if (cum >= eff_k) { tb = b; break; }
        }
        sh_meta[0] = tb;
        sh_meta[2] = 0;
    }
    sub_hist[tid] = 0u;
    __syncthreads();
    const int tbin = sh_meta[0];

    for (int i = tid; i < v_len; i += 256) {
        const unsigned ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
        const int hi = (int)(ok >> 8);
        if (hi > tbin) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eff_k) cands[p] = df2_pack_key(ok, (unsigned)(v_off + i));
        } else if (hi == tbin) {
            atomicAdd(&sub_hist[ok & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = sh_meta[2], ts = 0, neq = 0;
        for (int s = 255; s >= 0; --s) {
            const int c = (int)sub_hist[s];
            if (cum + c >= eff_k) { ts = s; neq = eff_k - cum; break; }
            cum += c;
        }
        sh_meta[1] = ts;
        sh_meta[3] = neq;
        sh_meta[4] = 0;
    }
    __syncthreads();
    const int tsub     = sh_meta[1];
    const int need_eq  = sh_meta[3];
    const int eq_start = eff_k - need_eq;
    const unsigned thr_key = ((unsigned)tbin << 8) | (unsigned)tsub;

    for (int base = 0; base < v_len; base += 256) {
        const int i = base + tid;
        unsigned ok = 0u;
        bool is_gt = false, is_eq = false;
        if (i < v_len) {
            ok = df2_okey16_canon(*reinterpret_cast<const unsigned short*>(lg + i));
            is_gt = ((int)(ok >> 8) == tbin) && ((int)(ok & 0xFFu) > tsub);
            is_eq = (ok == thr_key);
        }
        if (is_gt) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eq_start) cands[p] = df2_pack_key(ok, (unsigned)(v_off + i));
        }
        const int got = sh_meta[4];
        if (got < need_eq && __syncthreads_or(is_eq)) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) sh_wcnt[warp] = (unsigned)__popc(mask);
            __syncthreads();
            if (is_eq) {
                int off = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < warp) off += (int)sh_wcnt[w];
                off += __popc(mask & ((1u << lane) - 1u));
                if (off < need_eq) cands[eq_start + off] = df2_pack_key(ok, (unsigned)(v_off + i));
            }
            __syncthreads();
            if (tid == 0) {
                int tot = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += (int)sh_wcnt[w];
                sh_meta[4] = tot;
            }
            __syncthreads();
        }
    }
    if (tid >= eff_k && tid < TOP64_K) cands[tid] = 0ULL;
    __syncthreads();
    df2_bitonic_desc_u64<TOP64_K>(cands);
}

extern "C" __global__ void __launch_bounds__(256) df2_shortlist_remap_ids_b(
    unsigned* __restrict__ ids, int count, unsigned split, unsigned shift) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = ids[i];
    if (id >= split) ids[i] = id + shift;
}

extern "C" __global__ void __launch_bounds__(256) top64_b(
    float* __restrict__ out_vals, unsigned* __restrict__ out_ids,
    const __nv_bfloat16* __restrict__ logits, int vocab, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* lg = logits + (long long)row * vocab;
    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[TOP64_K];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    df2_radix_top64_sh(lg, vocab, 0, cands, hist, sub_hist, sh_wcnt, sh_meta);
    const int tid = threadIdx.x;
    if (tid < TOP64_K) {
        const unsigned long long pk = cands[tid];
        out_vals[(long long)row * TOP64_K + tid] = df2_key_to_f32((unsigned)(pk >> 32));
        out_ids[(long long)row * TOP64_K + tid]  = 0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu);
    }
}

extern "C" __global__ void __launch_bounds__(256) top64_pack_local_b(
    unsigned long long* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ logits, int v_local, int v_off, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* lg = logits + (long long)row * v_local;
    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[TOP64_K];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    df2_radix_top64_sh(lg, v_local, v_off, cands, hist, sub_hist, sh_wcnt, sh_meta);
    const int tid = threadIdx.x;
    if (tid < TOP64_K) out_packed[(long long)row * TOP64_K + tid] = cands[tid];
}

extern "C" __global__ void __launch_bounds__(256) df2_merge_top64_b(
    float* __restrict__ out_vals, unsigned* __restrict__ out_ids,
    const unsigned long long* __restrict__ gathered, int world, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[512];
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 6, k = i & 63;
        pool[i] = (r < world) ? gathered[((long long)r * rows + row) * TOP64_K + k] : 0ULL;
    }
    __syncthreads();
    df2_bitonic_desc_u64<512>(pool);
    if (tid < TOP64_K) {
        const unsigned long long pk = pool[tid];
        out_vals[(long long)row * TOP64_K + tid] = df2_key_to_f32((unsigned)(pk >> 32));
        out_ids[(long long)row * TOP64_K + tid]  = 0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu);
    }
}

// 6. Zero-spill Top-64 selector walks (greedy & exact nucleus-truncated sampled).
//    8 warps evaluate 8 candidates in parallel (each warp dots 256-dim in 8 FMAs + 5 shuffles).
__device__ __forceinline__ unsigned df2_f32_to_okey32(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(256) df2_sel_walk64_b(
    unsigned* __restrict__ tokens, float* __restrict__ scores_out,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev, int rank, int nlevels) {
    __shared__ float sh_a[256];
    __shared__ float sh_sc[TOP64_K];
    __shared__ unsigned sh_prev;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int R = rank; // 256
    unsigned prev = anchor_dev ? *anchor_dev : anchor;

    for (int p = 0; p < nlevels; ++p) {
        // Exact BF16 a_vec rounding matching qwen4_dwarp_model.py:276
        const float af = __bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[p * R + tid];
        sh_a[tid] = __bfloat162float(__float2bfloat16(af));
        __syncthreads();

        for (int k = warp; k < TOP64_K; k += 8) {
            const unsigned cid = cand[p * TOP64_K + k];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                acc += sh_a[d] * __bfloat162float(srow[d]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) sh_sc[k] = unary[p * TOP64_K + k] + acc;
        }
        __syncthreads();

        if (tid == 0) {
            float best = sh_sc[0];
            int bi = 0;
            for (int k = 1; k < TOP64_K; ++k) {
                if (sh_sc[k] > best) { best = sh_sc[k]; bi = k; }
            }
            const unsigned tok = cand[p * TOP64_K + bi];
            tokens[p] = tok;
            sh_prev = tok;
        }
        if (tid < TOP64_K) {
            scores_out[p * TOP64_K + tid] = sh_sc[tid];
        }
        __syncthreads();
        prev = sh_prev;
        __syncthreads();
    }
}

// Sampled Top-64 selector walk with exact target-matched (temp, top_k, top_p, min_p) truncation!
//   seeds[0..nlevels-1]  = per-position RNG seeds
//   seeds[nlevels + 0]   = temperature.to_bits()
//   seeds[nlevels + 1]   = top_k (clamped 1..=64; 0 -> 64)
//   seeds[nlevels + 2]   = top_p.to_bits()
//   seeds[nlevels + 3]   = min_p.to_bits()
// Outputs:
//   out_tok[0..nlevels)             = drawn draft tokens
//   out_tok[nlevels + p*64 + s]     = sorted candidate token ids
//   out_q[0..nlevels)               = drawn token probability q
//   out_q[nlevels + p*64 + s]       = normalized q (sums to 1.0 over nucleus, 0 outside)
extern "C" __global__ void __launch_bounds__(256) df2_sel_walk64_sample_b(
    unsigned* __restrict__ out_tok, float* __restrict__ out_q,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev,
    const unsigned int* seeds, float temperature, int rank_nlevels) {
    const int R       = rank_nlevels >> 8;
    const int nlevels = rank_nlevels & 0xFF;
    __shared__ float sh_a[256];
    __shared__ float sh_sc[TOP64_K];
    __shared__ unsigned long long sh_ord[TOP64_K];
    __shared__ float sh_probs[TOP64_K];
    __shared__ unsigned sh_prev;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned prev = anchor_dev ? *anchor_dev : anchor;

    const float temp_val = (temperature < 0.0f) ? __uint_as_float(seeds[nlevels]) : temperature;
    const float inv_t    = (temp_val > 1e-6f) ? (1.0f / temp_val) : 1.0f;
    int top_k_use        = (int)seeds[nlevels + 1];
    if (top_k_use <= 0 || top_k_use > TOP64_K) top_k_use = TOP64_K;
    const float top_p    = __uint_as_float(seeds[nlevels + 2]);
    const float min_p    = __uint_as_float(seeds[nlevels + 3]);

    for (int p = 0; p < nlevels; ++p) {
        const float af = __bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[p * R + tid];
        sh_a[tid] = __bfloat162float(__float2bfloat16(af));
        __syncthreads();

        for (int k = warp; k < TOP64_K; k += 8) {
            const unsigned cid = cand[p * TOP64_K + k];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                acc += sh_a[d] * __bfloat162float(srow[d]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) sh_sc[k] = unary[p * TOP64_K + k] + acc;
        }
        __syncthreads();

        // Parallel sort of all 64 candidates by (score DESC, k ASC) — zero local spills!
        if (tid < TOP64_K) {
            sh_ord[tid] = ((unsigned long long)df2_f32_to_okey32(sh_sc[tid]) << 32)
                        | (unsigned long long)(0xFFFFFFFFu - (unsigned)tid);
        }
        __syncthreads();
        df2_bitonic_desc_u64<TOP64_K>(sh_ord);

        if (tid == 0) {
            const int k0 = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[0] & 0xFFFFFFFFu));
            if (temp_val < 1e-6f) {
                const unsigned tok0 = cand[p * TOP64_K + k0];
                out_tok[p] = tok0;
                out_q[p] = 1.0f;
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[nlevels + p * TOP64_K + s] = cand[p * TOP64_K + ks];
                    out_q[nlevels + p * TOP64_K + s] = (s == 0) ? 1.0f : 0.0f;
                }
                sh_prev = tok0;
            } else {
                const float mx = sh_sc[k0] * inv_t;
                for (int s = 0; s < top_k_use; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    sh_probs[s] = __expf(sh_sc[ks] * inv_t - mx);
                }
                int eff_k = top_k_use;
                if (min_p > 0.0f) {
                    eff_k = 1;
                    while (eff_k < top_k_use && sh_probs[eff_k] >= min_p) eff_k++;
                }
                float sum = 0.0f;
                for (int s = 0; s < eff_k; ++s) sum += sh_probs[s];
                float cum = 0.0f;
                int nc = eff_k - 1;
                if (top_p > 0.0f && top_p < 1.0f) {
                    for (int s = 0; s < eff_k; ++s) {
                        cum += sh_probs[s];
                        if (cum >= top_p * sum) { nc = s; break; }
                    }
                } else {
                    cum = sum;
                }
                const float inv_cum = 1.0f / (cum > 1e-30f ? cum : 1.0f);
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[nlevels + p * TOP64_K + s] = cand[p * TOP64_K + ks];
                    const float qv = (s <= nc) ? (sh_probs[s] * inv_cum) : 0.0f;
                    out_q[nlevels + p * TOP64_K + s] = qv;
                    sh_probs[s] = qv;
                }
                unsigned int sr = seeds[p];
                sr = sr * 1664525u + 1013904223u;
                const float ru = (sr >> 8) * (1.0f / 16777216.0f);
                float acc = 0.0f;
                int chosen_s = nc;
                for (int s = 0; s <= nc; ++s) {
                    acc += sh_probs[s];
                    if (ru < acc) { chosen_s = s; break; }
                }
                const unsigned tok = out_tok[nlevels + p * TOP64_K + chosen_s];
                out_tok[p] = tok;
                out_q[p] = sh_probs[chosen_s];
                sh_prev = tok;
            }
        }
        __syncthreads();
        prev = sh_prev;
        __syncthreads();
    }
}

// =========================================================================
// Milestone 5 (Item #8): DWarp-v3 CPA (Co-Parallel All-Pairs 64x64) Selector
//   - `df2_sel_walk64_cpa_b`: exact global Viterbi over all 64^L paths (T == 0)
//   - `df2_sel_walk64_cpa_sample_b`: exact Backward Log-Sum-Exp CRF lookahead
//     + exact (temp, top_k, top_p, min_p) nucleus sampling (100% lossless real-q
//     Leviathan at T > 0!).
// Static SMEM <= 39 KiB (< 48 KiB default cap, 0 dynamic opt-in, 0 .local spills).
// =========================================================================
#define CPA_MAX_L 16

extern "C" __global__ void __launch_bounds__(256) df2_sel_walk64_cpa_b(
    unsigned* __restrict__ tokens, float* __restrict__ scores_out,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev, int rank, int nlevels)
{
    __shared__ unsigned sh_pred_hp[TOP64_K * 128]; // 32 KiB: [64][256] bf16 packed as u32 pairs
    __shared__ float sh_dp_prev[TOP64_K];
    __shared__ float sh_dp_cur[TOP64_K];
    __shared__ float sh_a[256];
    __shared__ unsigned char sh_bp[CPA_MAX_L][TOP64_K];
    __shared__ unsigned char sh_path[CPA_MAX_L];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int R = rank; // 256
    const int L = (nlevels > CPA_MAX_L) ? CPA_MAX_L : nlevels;
    if (L <= 0) return;

    const unsigned anc = anchor_dev ? *anchor_dev : anchor;

    // Level p = 0: single predecessor `anc`.
    {
        const float af = (tid < R) ? (__bfloat162float(pred_codebook[(long long)anc * R + tid]) * hp[tid]) : 0.0f;
        sh_a[tid] = __bfloat162float(__float2bfloat16(af));
        __syncthreads();
        for (int v = warp; v < TOP64_K; v += 8) {
            const unsigned cid = cand[v];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < R) acc += sh_a[d] * __bfloat162float(srow[d]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const float sc = unary[v] + acc;
                sh_dp_prev[v] = sc;
                sh_bp[0][v] = 0;
            }
        }
        __syncthreads();
        if (tid < TOP64_K) scores_out[tid] = sh_dp_prev[tid];
        __syncthreads();
    }

    // Levels p = 1..L-1: exact all-pairs 64x64 Viterbi transition.
    for (int p = 1; p < L; ++p) {
        // Cache hp[p] in sh_a and cooperatively stage sh_pred_hp[u, d] for all u in 0..63.
        sh_a[tid] = (tid < R) ? hp[p * R + tid] : 0.0f;
        __syncthreads();
        for (int idx = tid; idx < TOP64_K * 128; idx += 256) {
            const int u = idx >> 7;
            const int w = idx & 127;
            const int d0 = w << 1;
            const unsigned uid = cand[(p - 1) * TOP64_K + u];
            const __nv_bfloat16* prow = pred_codebook + (long long)uid * R;
            const __nv_bfloat16 b0 = (d0 < R) ? __float2bfloat16(__bfloat162float(prow[d0]) * sh_a[d0]) : __float2bfloat16(0.0f);
            const __nv_bfloat16 b1 = (d0 + 1 < R) ? __float2bfloat16(__bfloat162float(prow[d0 + 1]) * sh_a[d0 + 1]) : __float2bfloat16(0.0f);
            sh_pred_hp[idx] = ((unsigned)__bfloat16_as_ushort(b0)) | (((unsigned)__bfloat16_as_ushort(b1)) << 16);
        }
        __syncthreads();

        for (int v = warp; v < TOP64_K; v += 8) {
            const unsigned cid = cand[p * TOP64_K + v];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float sv0[4], sv1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = ((i << 5) + lane) << 1;
                sv0[i] = (d0 < R) ? __bfloat162float(srow[d0]) : 0.0f;
                sv1[i] = (d0 + 1 < R) ? __bfloat162float(srow[d0 + 1]) : 0.0f;
            }
            float best_val = -1e30f;
            int best_u = 0;
            for (int u = 0; u < TOP64_K; ++u) {
                const unsigned* pu = sh_pred_hp + (u << 7);
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned p2 = pu[(i << 5) + lane];
                    const float p0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(p2 & 0xFFFFu)));
                    const float p1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(p2 >> 16)));
                    acc += p0 * sv0[i] + p1 * sv1[i];
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
                if (lane == 0) {
                    const float tot = sh_dp_prev[u] + acc;
                    if (tot > best_val) { best_val = tot; best_u = u; }
                }
            }
            if (lane == 0) {
                sh_dp_cur[v] = unary[p * TOP64_K + v] + best_val;
                sh_bp[p][v] = (unsigned char)best_u;
            }
        }
        __syncthreads();
        if (tid < TOP64_K) {
            sh_dp_prev[tid] = sh_dp_cur[tid];
            scores_out[p * TOP64_K + tid] = sh_dp_cur[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float best = sh_dp_prev[0];
        int bv = 0;
        for (int v = 1; v < TOP64_K; ++v) {
            if (sh_dp_prev[v] > best) { best = sh_dp_prev[v]; bv = v; }
        }
        for (int p = L - 1; p >= 0; --p) {
            sh_path[p] = (unsigned char)bv;
            bv = (int)sh_bp[p][bv];
        }
        for (int p = 0; p < L; ++p) {
            tokens[p] = cand[p * TOP64_K + (int)sh_path[p]];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) df2_sel_walk64_cpa_sample_b(
    unsigned* __restrict__ out_tok, float* __restrict__ out_q,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    unsigned anchor, const unsigned* anchor_dev,
    const unsigned int* seeds, float temperature, int rank_nlevels)
{
    const int R       = rank_nlevels >> 8;
    const int nlevels = rank_nlevels & 0xFF;
    const int L       = (nlevels > CPA_MAX_L) ? CPA_MAX_L : nlevels;
    if (L <= 0) return;

    __shared__ unsigned sh_succ[TOP64_K * 128]; // 32 KiB: [64][256] bf16 packed as u32 pairs
    __shared__ float sh_logz[CPA_MAX_L][TOP64_K]; // 4 KiB: backward logZ / Viterbi value-to-go
    __shared__ float sh_a[256];
    __shared__ float sh_sc[TOP64_K];
    __shared__ unsigned long long sh_ord[TOP64_K];
    __shared__ float sh_probs[TOP64_K];
    __shared__ unsigned sh_prev;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned prev = anchor_dev ? *anchor_dev : anchor;

    const float temp_val = (temperature < 0.0f) ? __uint_as_float(seeds[nlevels]) : temperature;
    const bool is_greedy = (temp_val < 1e-6f);
    const float inv_t    = is_greedy ? 1.0f : (1.0f / temp_val);
    int top_k_use        = (int)seeds[nlevels + 1];
    if (top_k_use <= 0 || top_k_use > TOP64_K) top_k_use = TOP64_K;
    const float top_p    = __uint_as_float(seeds[nlevels + 2]);
    const float min_p    = __uint_as_float(seeds[nlevels + 3]);

    // 1. Exact Backward Pass (p = L - 1 down to 1):
    //    - T > 0: exact Backward Log-Sum-Exp `logZ[p-1, u] = log sum_v exp(inv_t*(unary[p,v]+pair(u,v)) + logZ[p,v])`
    //    - T == 0: exact Backward Viterbi `V[p-1, u] = max_v (unary[p,v] + pair(u,v) + V[p,v])`
    if (tid < TOP64_K) sh_logz[L - 1][tid] = 0.0f;
    __syncthreads();

    for (int p = L - 1; p >= 1; --p) {
        sh_a[tid] = (tid < R) ? hp[p * R + tid] : 0.0f;
        if (tid < TOP64_K) sh_sc[tid] = unary[p * TOP64_K + tid];
        for (int idx = tid; idx < TOP64_K * 128; idx += 256) {
            const int v = idx >> 7;
            const int w = idx & 127;
            const int d0 = w << 1;
            const unsigned vid = cand[p * TOP64_K + v];
            const __nv_bfloat16* srow = succ_codebook + (long long)vid * R;
            const __nv_bfloat16 b0 = (d0 < R) ? srow[d0] : __float2bfloat16(0.0f);
            const __nv_bfloat16 b1 = (d0 + 1 < R) ? srow[d0 + 1] : __float2bfloat16(0.0f);
            sh_succ[idx] = ((unsigned)__bfloat16_as_ushort(b0)) | (((unsigned)__bfloat16_as_ushort(b1)) << 16);
        }
        __syncthreads();

        for (int u = warp; u < TOP64_K; u += 8) {
            const unsigned uid = cand[(p - 1) * TOP64_K + u];
            const __nv_bfloat16* prow = pred_codebook + (long long)uid * R;
            float pv0[4], pv1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = ((i << 5) + lane) << 1;
                const float af0 = (d0 < R) ? (__bfloat162float(prow[d0]) * sh_a[d0]) : 0.0f;
                const float af1 = (d0 + 1 < R) ? (__bfloat162float(prow[d0 + 1]) * sh_a[d0 + 1]) : 0.0f;
                pv0[i] = __bfloat162float(__float2bfloat16(af0));
                pv1[i] = __bfloat162float(__float2bfloat16(af1));
            }
            float mx = -1e30f;
            float sum_e = 0.0f;
            for (int v = 0; v < TOP64_K; ++v) {
                const unsigned* sv = sh_succ + (v << 7);
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned s2 = sv[(i << 5) + lane];
                    const float s0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(s2 & 0xFFFFu)));
                    const float s1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(s2 >> 16)));
                    acc += pv0[i] * s0 + pv1[i] * s1;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
                if (lane == 0) {
                    const float e_uv = (sh_sc[v] + acc) * inv_t + sh_logz[p][v];
                    if (is_greedy) {
                        if (e_uv > mx) mx = e_uv;
                    } else {
                        if (e_uv > mx) {
                            sum_e = (sum_e > 0.0f) ? (sum_e * __expf(mx - e_uv) + 1.0f) : 1.0f;
                            mx = e_uv;
                        } else {
                            sum_e += __expf(e_uv - mx);
                        }
                    }
                }
            }
            if (lane == 0) {
                sh_logz[p - 1][u] = is_greedy ? mx : (mx + __logf(fmaxf(sum_e, 1e-30f)));
            }
        }
        __syncthreads();
        // Shift-invariant centering by max_u keeps sh_logz bounded in [-inf, 0].
        if (tid == 0) {
            float gmax = sh_logz[p - 1][0];
            for (int u = 1; u < TOP64_K; ++u) gmax = fmaxf(gmax, sh_logz[p - 1][u]);
            sh_probs[0] = gmax;
        }
        __syncthreads();
        if (tid < TOP64_K) sh_logz[p - 1][tid] -= sh_probs[0];
        __syncthreads();
    }

    // 2. Forward Exact Nucleus Sampling Pass (exact real-q distribution emitted in out_tok/out_q!).
    for (int p = 0; p < L; ++p) {
        const float af = (tid < R) ? (__bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[p * R + tid]) : 0.0f;
        sh_a[tid] = __bfloat162float(__float2bfloat16(af));
        __syncthreads();

        for (int k = warp; k < TOP64_K; k += 8) {
            const unsigned cid = cand[p * TOP64_K + k];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < R) acc += sh_a[d] * __bfloat162float(srow[d]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const float look = is_greedy ? sh_logz[p][k] : (temp_val * sh_logz[p][k]);
                sh_sc[k] = unary[p * TOP64_K + k] + acc + look;
            }
        }
        __syncthreads();

        if (tid < TOP64_K) {
            sh_ord[tid] = ((unsigned long long)df2_f32_to_okey32(sh_sc[tid]) << 32)
                        | (unsigned long long)(0xFFFFFFFFu - (unsigned)tid);
        }
        __syncthreads();
        df2_bitonic_desc_u64<TOP64_K>(sh_ord);

        if (tid == 0) {
            const int k0 = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[0] & 0xFFFFFFFFu));
            if (is_greedy) {
                const unsigned tok0 = cand[p * TOP64_K + k0];
                out_tok[p] = tok0;
                out_q[p] = 1.0f;
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[nlevels + p * TOP64_K + s] = cand[p * TOP64_K + ks];
                    out_q[nlevels + p * TOP64_K + s] = (s == 0) ? 1.0f : 0.0f;
                }
                sh_prev = tok0;
            } else {
                const float mx = sh_sc[k0] * inv_t;
                for (int s = 0; s < top_k_use; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    sh_probs[s] = __expf(sh_sc[ks] * inv_t - mx);
                }
                int eff_k = top_k_use;
                if (min_p > 0.0f) {
                    eff_k = 1;
                    while (eff_k < top_k_use && sh_probs[eff_k] >= min_p) eff_k++;
                }
                float sum = 0.0f;
                for (int s = 0; s < eff_k; ++s) sum += sh_probs[s];
                float cum = 0.0f;
                int nc = eff_k - 1;
                if (top_p > 0.0f && top_p < 1.0f) {
                    for (int s = 0; s < eff_k; ++s) {
                        cum += sh_probs[s];
                        if (cum >= top_p * sum) { nc = s; break; }
                    }
                } else {
                    cum = sum;
                }
                const float inv_cum = 1.0f / (cum > 1e-30f ? cum : 1.0f);
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[nlevels + p * TOP64_K + s] = cand[p * TOP64_K + ks];
                    const float qv = (s <= nc) ? (sh_probs[s] * inv_cum) : 0.0f;
                    out_q[nlevels + p * TOP64_K + s] = qv;
                    sh_probs[s] = qv;
                }
                unsigned int sr = seeds[p];
                sr = sr * 1664525u + 1013904223u;
                const float ru = (sr >> 8) * (1.0f / 16777216.0f);
                float acc = 0.0f;
                int chosen_s = nc;
                for (int s = 0; s <= nc; ++s) {
                    acc += sh_probs[s];
                    if (ru < acc) { chosen_s = s; break; }
                }
                const unsigned tok = out_tok[nlevels + p * TOP64_K + chosen_s];
                out_tok[p] = tok;
                out_q[p] = sh_probs[chosen_s];
                sh_prev = tok;
            }
        }
        __syncthreads();
        prev = sh_prev;
        __syncthreads();
    }
}

// =========================================================================
// Phase P3: Batched Multi-Lane DWarp-v2 Draft & Zero-Copy Packed Inject
//   Batches p in 2..=8 concurrent lanes (eff_b = p * b_lane <= 16) into ONE
//   5-layer drafter forward + ONE lm_head + ONE top-64 + ONE walk + ONE D2H,
//   and reads/writes each lane's SavedSlotRing directly via pointer tables
//   (0 B ring-swap copies; 4x-8x less drafter/lm_head BW; 100% lossless T>=0).
// =========================================================================

extern "C" __global__ void __launch_bounds__(256) dwarp_block_in_packed_b(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ carry_emb,
    const __nv_bfloat16* __restrict__ edit_proj_out,
    const __nv_bfloat16* __restrict__ edit_gate_tanh,
    const __nv_bfloat16* __restrict__ slot_pos_embed,
    const __nv_bfloat16* __restrict__ samp_h_lanes,
    const __nv_bfloat16* __restrict__ mask_ovr,
    const int* __restrict__ is_carry,
    int hidden, int eff_block, int b_lane) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden * eff_block) return;
    const int b = idx / hidden;
    const int d = idx - b * hidden;
    const int lane = b / b_lane;
    const int sub = b - lane * b_lane;
    __nv_bfloat16 hv = (sub >= 1 && mask_ovr) ? mask_ovr[d] : h[idx];
    const int ic = is_carry ? is_carry[b] : 0;
    if (ic == 1) {
        const float hvf = __bfloat162float(hv);
        const float cef = __bfloat162float(carry_emb[idx]);
        const float gf  = __bfloat162float(edit_gate_tanh[d]);
        const float epf = __bfloat162float(edit_proj_out[idx]);
        const float diff = __bfloat162float(__float2bfloat16(cef - hvf));
        const float term = __bfloat162float(__float2bfloat16(gf * diff));
        const float b1   = __bfloat162float(__float2bfloat16(hvf + term));
        hv = __float2bfloat16(b1 + epf);
    }
    hv = __float2bfloat16(__bfloat162float(hv) + __bfloat162float(slot_pos_embed[(long long)sub * hidden + d]));
    hv = __float2bfloat16(__bfloat162float(hv) + __bfloat162float(samp_h_lanes[(long long)lane * hidden + d]));
    h[idx] = hv;
}

extern "C" __global__ void __launch_bounds__(256) conv2_dynamic_packed_b(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn_all,
    const __nv_bfloat16* __restrict__ base,
    int hidden, int n, int groups, int gs,
    int dyn_side, int dyn_stride, int b_lane) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n * hidden;
    if (idx >= total) return;
    const int r = (int)(idx / hidden);
    const int c = (int)(idx % hidden);
    const int g = c / gs;
    const float b0 = __bfloat162float(base[c]);
    const float b1 = __bfloat162float(base[hidden + c]);
    const float d0 = __bfloat162float(dyn_all[(long long)r * dyn_stride + dyn_side + g]);
    const float d1 = __bfloat162float(dyn_all[(long long)r * dyn_stride + dyn_side + groups + g]);
    float acc = (b0 + d0) * __bfloat162float(x[(long long)r * hidden + c]);
    if ((r % b_lane) >= 1) acc += (b1 + d1) * __bfloat162float(x[(long long)(r - 1) * hidden + c]);
    out[(long long)r * hidden + c] = __float2bfloat16(acc);
}

extern "C" __global__ void __launch_bounds__(256) write_kv_packed_b(
    const unsigned long long* __restrict__ k_ptrs,
    const unsigned long long* __restrict__ v_ptrs,
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    const int* __restrict__ col_lane,
    const int* __restrict__ col_wrow,
    int stride, int nkv, int hd, int B) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * nkv * hd;
    if (idx >= total) return;
    const int b = idx / (nkv * hd);
    const int rem = idx - b * (nkv * hd);
    const int h = rem / hd;
    const int d = rem - h * hd;
    const int lane = col_lane[b];
    const int wrow = col_wrow[b];
    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_ptrs[lane]);
    __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_ptrs[lane]);
    const long long coff = (long long)h * stride + wrow;
    kc[coff * hd + d] = k_new[(long long)b * nkv * hd + h * hd + d];
    vc[coff * hd + d] = v_new[(long long)b * nkv * hd + h * hd + d];
}

extern "C" __global__ void __launch_bounds__(128) gqa_attn_band_ring_packed_b(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const unsigned long long* __restrict__ k_ptrs,
    const unsigned long long* __restrict__ v_ptrs,
    const int* __restrict__ pos,
    const int* __restrict__ lane_nprev,
    unsigned long long ring_stride_pack,
    int nh_packed, int window_B, int b_lane, float scale) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const int C_ring = (int)((ring_stride_pack >> 16) & 0xFFFF);
    const int stride = (int)(ring_stride_pack & 0xFFFF);
    const int causal = (window_B >> 30) & 1;
    const int window = (window_B & DF2_WB_WMASK) >> DF2_WB_SHIFT;

    // VOLATILE smem is LOAD-BEARING (SM121 ptxas race guard — mirrors gqa_attn_band_ring_b).
    extern __shared__ volatile float sm[];
    const int b  = blockIdx.x / nh;
    const int qh = blockIdx.x % nh;
    const int kvh = qh / (nh / nkv);
    const int d = threadIdx.x;
    const int lane = b / b_lane;
    const int sub  = b - lane * b_lane;
    const int C    = lane_nprev[lane];
    const int ntot = C + b_lane;
    const int qp   = pos[b];
    int lo = qp - (window - 1);
    if (lo < 0) lo = 0;
    const int j_end = causal ? (C + sub + 1) : ntot;

    volatile float* qs = sm;
    const int scores_len = (window + b_lane < ntot) ? (window + b_lane) : ntot;
    volatile float* scores = qs + hd;
    volatile float* red = scores + scores_len;
    qs[d] = __bfloat162float(q[(long long)b * (nh * hd) + (long long)qh * hd + d]);
    __syncthreads();

    const __nv_bfloat16* k_cache = reinterpret_cast<const __nv_bfloat16*>(k_ptrs[lane]);
    const __nv_bfloat16* v_cache = reinterpret_cast<const __nv_bfloat16*>(v_ptrs[lane]);
    const __nv_bfloat16* kbase = k_cache + (long long)kvh * (long long)stride * hd;
    const __nv_bfloat16* vbase = v_cache + (long long)kvh * (long long)stride * hd;

    float mx = -1e30f;
    for (int j = lo + d; j < j_end; j += hd) {
        const int rj = (j < C) ? (j % C_ring) : (C_ring + (j - C));
        const __nv_bfloat16* kr = kbase + (long long)rj * hd;
        float s = 0.f;
        for (int dd = 0; dd < hd; ++dd) s = fmaf(qs[dd], __bfloat162float(kr[dd]), s);
        s *= scale;
        scores[j - lo] = s;
        mx = fmaxf(mx, s);
    }
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((d & 31) == 0) red[d >> 5] = mx;
    __syncthreads();
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v = fmaxf(v, red[w]);
        red[0] = v;
    }
    __syncthreads();
    mx = red[0];

    float l = 0.f;
    for (int j = lo + d; j < j_end; j += hd) { const float e = expf(scores[j - lo] - mx); scores[j - lo] = e; l += e; }
    for (int off = 16; off; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
    if ((d & 31) == 0) red[d >> 5] = l;
    __syncthreads();
    if (d == 0) {
        float v = red[0];
        for (int w = 1; w < hd / 32; ++w) v += red[w];
        red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];

    float acc = 0.f;
    for (int j = lo; j < j_end; ++j) {
        const int rj = (j < C) ? (j % C_ring) : (C_ring + (j - C));
        acc = fmaf(scores[j - lo] * inv, __bfloat162float(vbase[(long long)rj * hd + d]), acc);
    }
    out[(long long)b * (nh * hd) + (long long)qh * hd + d] = __float2bfloat16(acc);
}

extern "C" __global__ void __launch_bounds__(256) dwarp_pack_mask_cols_b(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int hidden, int p_lanes, int b_lane) {
    const int ell = b_lane - 1;
    const int total_m = p_lanes * ell;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_m * hidden) return;
    const int m = idx / hidden;
    const int d = idx - m * hidden;
    const int lane = m / ell;
    const int sub  = (m - lane * ell) + 1;
    const int src_col = lane * b_lane + sub;
    dst[idx] = src[(long long)src_col * hidden + d];
}

extern "C" __global__ void __launch_bounds__(256) dwarp_delta_scatter_packed_b(
    const unsigned long long* __restrict__ d_ptrs,
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ col_lane,
    const int* __restrict__ col_wrow,
    int delta_rank, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * delta_rank) return;
    const int c = idx / delta_rank;
    const int r = idx - c * delta_rank;
    __nv_bfloat16* dr = reinterpret_cast<__nv_bfloat16*>(d_ptrs[col_lane[c]]);
    dr[(long long)col_wrow[c] * delta_rank + r] = src[(long long)c * delta_rank + r];
}

extern "C" __global__ void __launch_bounds__(32) dwarp_pair_gate_mod_packed_b(
    float* __restrict__ hp_f32,
    const __nv_bfloat16* __restrict__ hp_bf16,
    const __nv_bfloat16* __restrict__ pg_h,
    const __nv_bfloat16* __restrict__ pg_w_d,
    const __nv_bfloat16* __restrict__ pg_w_s,
    const __nv_bfloat16* __restrict__ pg_bias,
    const unsigned long long* __restrict__ d_ptrs,
    const __nv_bfloat16* __restrict__ s16_lanes,
    const int* __restrict__ lane_nprev,
    int c_ring, int rank_dr, int ell) {
    const int R  = rank_dr >> 16;
    const int DR = rank_dr & 0xFFFF;
    const int r  = blockIdx.x;
    const int l_id = blockIdx.y;
    if (r >= R) return;
    const int lane = threadIdx.x;

    int anchor_prev = lane_nprev[l_id] - 1;
    if (anchor_prev < 0) anchor_prev = 0;
    const int drow = anchor_prev % c_ring;
    const __nv_bfloat16* dvec = reinterpret_cast<const __nv_bfloat16*>(d_ptrs[l_id]) + (long long)drow * DR;
    const __nv_bfloat16* s16  = s16_lanes + (long long)l_id * 16;
    const __nv_bfloat16* wd   = pg_w_d + (long long)r * DR;
    const __nv_bfloat16* ws   = pg_w_s + (long long)r * 16;

    float acc = 0.0f;
    for (int j = lane; j < DR; j += 32) {
        acc += __bfloat162float(wd[j]) * __bfloat162float(dvec[j]);
    }
    if (lane < 16) {
        acc += __bfloat162float(ws[lane]) * __bfloat162float(s16[lane]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    const float ds_bias = __shfl_sync(0xFFFFFFFFu, acc + __bfloat162float(pg_bias[r]), 0);

    if (lane < ell) {
        const long long off = (long long)(l_id * ell + lane) * R + r;
        const float pre  = __bfloat162float(__float2bfloat16(__bfloat162float(pg_h[off]) + ds_bias));
        const float gate = __bfloat162float(__float2bfloat16(tanhf(pre)));
        const float hpv  = __bfloat162float(hp_bf16[off]);
        const float hpm  = __bfloat162float(__float2bfloat16(hpv * __bfloat162float(__float2bfloat16(1.0f + gate))));
        hp_f32[off] = hpm;
    }
}

extern "C" __global__ void __launch_bounds__(256) dwarp_conf_head_packed_b(
    float* __restrict__ conf_probs,
    const __nv_bfloat16* __restrict__ fin_pred,
    const float* __restrict__ hp_f32,
    const __nv_bfloat16* __restrict__ pred_cb,
    const unsigned long long* __restrict__ d_ptrs,
    const __nv_bfloat16* __restrict__ s16_lanes,
    const __nv_bfloat16* __restrict__ fc1_w,
    const __nv_bfloat16* __restrict__ conf_meta,
    const unsigned int* __restrict__ draft_toks,
    const unsigned int* __restrict__ anchors,
    const int* __restrict__ lane_nprev,
    int ell) {
    const int m = blockIdx.x;
    const int l_id = m / ell;
    const int j = m - l_id * ell;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int* hdr = reinterpret_cast<const int*>(conf_meta + 130);
    const int hidden = hdr[0];
    const int R      = hdr[1];
    const int DR     = hdr[2];
    const int C_ring = hdr[3];

    const unsigned int prev_tok = (j == 0) ? anchors[l_id] : draft_toks[m - 1];
    int anchor_prev = lane_nprev[l_id] - 1;
    if (anchor_prev < 0) anchor_prev = 0;
    const int drow = anchor_prev % C_ring;
    const __nv_bfloat16* delta_ring = reinterpret_cast<const __nv_bfloat16*>(d_ptrs[l_id]);
    const __nv_bfloat16* s16 = s16_lanes + (long long)l_id * 16;

    __shared__ float sh_a[256];
    __shared__ float sh_d[256];
    __shared__ float sh_s[16];
    __shared__ float sh_out[64];

    if (tid < R) {
        const float pv = __bfloat162float(pred_cb[(long long)prev_tok * R + tid]);
        const float hv = hp_f32[(long long)m * R + tid];
        sh_a[tid] = __bfloat162float(__float2bfloat16(pv * hv));
    }
    if (tid < DR) {
        sh_d[tid] = __bfloat162float(delta_ring[(long long)drow * DR + tid]);
    }
    if (tid < 16) {
        sh_s[tid] = __bfloat162float(s16[tid]);
    }
    __syncthreads();

    const int in_dim = hidden + R + DR + 16;
    const __nv_bfloat16* fp = fin_pred + (long long)m * hidden;
    for (int r = warp; r < 64; r += 8) {
        const __nv_bfloat16* wrow = fc1_w + (long long)r * in_dim;
        float acc = 0.0f;
        for (int d = lane; d < hidden; d += 32) {
            acc += __bfloat162float(wrow[d]) * __bfloat162float(fp[d]);
        }
        const __nv_bfloat16* wa = wrow + hidden;
        for (int d = lane; d < R; d += 32) {
            acc += __bfloat162float(wa[d]) * sh_a[d];
        }
        const __nv_bfloat16* wd = wa + R;
        for (int d = lane; d < DR; d += 32) {
            acc += __bfloat162float(wd[d]) * sh_d[d];
        }
        if (lane < 16) {
            acc += __bfloat162float(wd[DR + lane]) * sh_s[lane];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            const float pre = __bfloat162float(__float2bfloat16(acc + __bfloat162float(conf_meta[r])));
            const float act = __bfloat162float(__float2bfloat16(pre / (1.0f + expf(-pre))));
            sh_out[r] = act * __bfloat162float(conf_meta[64 + r]);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float v = sh_out[lane] + sh_out[lane + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            const float logit = v + __bfloat162float(conf_meta[128]);
            conf_probs[m] = 1.0f / (1.0f + expf(-logit));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) df2_sel_walk64_packed_b(
    unsigned* __restrict__ out_tok, float* __restrict__ out_q,
    const float* __restrict__ hp, const unsigned* __restrict__ cand,
    const float* __restrict__ unary,
    const __nv_bfloat16* __restrict__ pred_codebook, const __nv_bfloat16* __restrict__ succ_codebook,
    const unsigned* __restrict__ anchors,
    const unsigned int* __restrict__ lane_seeds,
    int rank_ell_stride, int total_m) {
    const int R           = rank_ell_stride >> 16;
    const int ell         = (rank_ell_stride >> 8) & 0xFF;
    const int seed_stride = rank_ell_stride & 0xFF;
    const int l_id        = blockIdx.x;
    const int m_base      = l_id * ell;
    const unsigned int* seeds = lane_seeds + (long long)l_id * seed_stride;

    __shared__ float sh_a[256];
    __shared__ float sh_sc[TOP64_K];
    __shared__ unsigned long long sh_ord[TOP64_K];
    __shared__ float sh_probs[TOP64_K];
    __shared__ unsigned sh_prev;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned prev = anchors[l_id];

    const float temp_val = __uint_as_float(seeds[ell]);
    const float inv_t    = (temp_val > 1e-6f) ? (1.0f / temp_val) : 1.0f;
    int top_k_use        = (int)seeds[ell + 1];
    if (top_k_use <= 0 || top_k_use > TOP64_K) top_k_use = TOP64_K;
    const float top_p    = __uint_as_float(seeds[ell + 2]);
    const float min_p    = __uint_as_float(seeds[ell + 3]);

    for (int p = 0; p < ell; ++p) {
        const int mp = m_base + p;
        const float af = __bfloat162float(pred_codebook[(long long)prev * R + tid]) * hp[mp * R + tid];
        sh_a[tid] = __bfloat162float(__float2bfloat16(af));
        __syncthreads();

        for (int k = warp; k < TOP64_K; k += 8) {
            const unsigned cid = cand[mp * TOP64_K + k];
            const __nv_bfloat16* srow = succ_codebook + (long long)cid * R;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                acc += sh_a[d] * __bfloat162float(srow[d]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) sh_sc[k] = unary[mp * TOP64_K + k] + acc;
        }
        __syncthreads();

        if (tid < TOP64_K) {
            sh_ord[tid] = ((unsigned long long)df2_f32_to_okey32(sh_sc[tid]) << 32)
                        | (unsigned long long)(0xFFFFFFFFu - (unsigned)tid);
        }
        __syncthreads();
        df2_bitonic_desc_u64<TOP64_K>(sh_ord);

        if (tid == 0) {
            const int k0 = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[0] & 0xFFFFFFFFu));
            if (temp_val < 1e-6f) {
                const unsigned tok0 = cand[mp * TOP64_K + k0];
                out_tok[mp] = tok0;
                out_q[mp] = 1.0f;
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[total_m + mp * TOP64_K + s] = cand[mp * TOP64_K + ks];
                    out_q[total_m + mp * TOP64_K + s] = (s == 0) ? 1.0f : 0.0f;
                }
                sh_prev = tok0;
            } else {
                const float mx = sh_sc[k0] * inv_t;
                for (int s = 0; s < top_k_use; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    sh_probs[s] = __expf(sh_sc[ks] * inv_t - mx);
                }
                int eff_k = top_k_use;
                if (min_p > 0.0f) {
                    eff_k = 1;
                    while (eff_k < top_k_use && sh_probs[eff_k] >= min_p) eff_k++;
                }
                float sum = 0.0f;
                for (int s = 0; s < eff_k; ++s) sum += sh_probs[s];
                float cum = 0.0f;
                int nc = eff_k - 1;
                if (top_p > 0.0f && top_p < 1.0f) {
                    for (int s = 0; s < eff_k; ++s) {
                        cum += sh_probs[s];
                        if (cum >= top_p * sum) { nc = s; break; }
                    }
                } else {
                    cum = sum;
                }
                const float inv_cum = 1.0f / (cum > 1e-30f ? cum : 1.0f);
                for (int s = 0; s < TOP64_K; ++s) {
                    const int ks = (int)(0xFFFFFFFFu - (unsigned)(sh_ord[s] & 0xFFFFFFFFu));
                    out_tok[total_m + mp * TOP64_K + s] = cand[mp * TOP64_K + ks];
                    const float qv = (s <= nc) ? (sh_probs[s] * inv_cum) : 0.0f;
                    out_q[total_m + mp * TOP64_K + s] = qv;
                    sh_probs[s] = qv;
                }
                unsigned int sr = seeds[p];
                sr = sr * 1664525u + 1013904223u;
                const float ru = (sr >> 8) * (1.0f / 16777216.0f);
                float acc = 0.0f;
                int chosen_s = nc;
                for (int s = 0; s <= nc; ++s) {
                    acc += sh_probs[s];
                    if (ru < acc) { chosen_s = s; break; }
                }
                const unsigned tok = out_tok[total_m + mp * TOP64_K + chosen_s];
                out_tok[mp] = tok;
                out_q[mp] = sh_probs[chosen_s];
                sh_prev = tok;
            }
        }
        __syncthreads();
        prev = sh_prev;
        __syncthreads();
    }
}
