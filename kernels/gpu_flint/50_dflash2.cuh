// gpu_flint/50_dflash2.cuh — SM121a Native DFlash2 Block-Diffusion Drafter Kernels (`incoai/Flint-DFlash2`):
//   - `flint_df2_store_tap`: stream-ordered / CUDA-Graph-safe target hidden-state tap capture (`[M, n_taps * D]`)
//   - `flint_df2_conv2`: exact 2-tap dynamic causal grouped convolution (`mode 0` prepare & `mode 1` finish)
//   - `flint_df2_ctx_kv_write`: fused context `K` (`k_norm` + NeoX FP64-wrapped RoPE) & `V` 2048-slot ring writer
//   - `flint_df2_qk_rope`: block `[B, (nh + 2*nkv)*128]` `q_norm`/`k_norm` + NeoX RoPE splitter
//   - `flint_df2_attn_ring`: exact non-causal sliding-window (`|qp - kp| < W`) split-KV block attention
//   - `flint_df2_sel_walk`: unified `T == 0` greedy & `T > 0` multinomial bilinear candidate-selector walk
//     emitting both drafted tokens and normalized 16-entry `q(v)` tables for exact Real-Q Leviathan verify!
//   - Strictly 0 `.local` stack frames, 100% PDL (`griddepcontrol.wait`), 100% CUDA-Graph-capturable!
#pragma once

// 1. Target tap capture: copies `h[M, D]` into `taps[M, n_taps * D]` at slice `tap_idx`.
extern "C" __global__ void flint_df2_store_tap(
        const __nv_bfloat16* __restrict__ h,
        __nv_bfloat16* __restrict__ taps,
        int M, int D, int tap_idx, int n_taps) {
    FLINT_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= D || r >= M) return;
    taps[((size_t)r * n_taps + tap_idx) * D + c] = h[(size_t)r * D + c];
}

// 2. 2-tap dynamic causal grouped convolution (`oracle.rs` DECISION M):
//    `o = 0` weights current row `x[r, c]`; `o = 1` weights previous row `x[r - 1, c]` (zero-padded at `r == 0`).
//    `mode == 0` (prepare): writes `out_bf16[B, D]`.
//    `mode == 1` (finish):  writes BF16-rounded `out_f32[B, D]` for fused `flint_res_add_rmsnorm`.
extern "C" __global__ __launch_bounds__(256) void flint_df2_conv2(
        const __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ base_w,         // [4 * D] f32: [(mode*2 + o) * D + c]
        const float* __restrict__ dyn_all,        // [B, 4 * ng] f32: [r, (mode*2 + o)*ng + g]
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int B, int D, int gsize, int mode) {
    FLINT_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= D || r >= B) return;
    const int ng = D / gsize;
    const int g = c / gsize;
    const float* dr = dyn_all + (size_t)r * (4 * ng);
    const float d0 = dr[(mode * 2 + 0) * ng + g];
    const float d1 = dr[(mode * 2 + 1) * ng + g];
    const float w0 = base_w[(size_t)(mode * 2 + 0) * D + c] + d0;
    const float w1 = base_w[(size_t)(mode * 2 + 1) * D + c] + d1;
    const float xr = __bfloat162float(x_bf16[(size_t)r * D + c]);
    const float xp = (r > 0) ? __bfloat162float(x_bf16[(size_t)(r - 1) * D + c]) : 0.0f;
    const float y = fmaf(w1, xp, w0 * xr);
    if (mode == 0) {
        out_bf16[(size_t)r * D + c] = __float2bfloat16_rn(y);
    } else {
        out_f32[(size_t)r * D + c] = __bfloat162float(__float2bfloat16_rn(y));
    }
}

// 3. Context KV ring writer (`oracle.rs` DECISION B & D):
//    `kv_bf16`: `[rows, 2 * nkv * 128]` (`K` in `0..nkv`, `V` in `nkv..2*nkv`).
//    `K` gets per-head `k_norm` + NeoX FP64-wrapped RoPE at `pos = p0 + row`; `V` is raw.
//    Grid: `(2 * nkv, rows, 1)`, Block: `32`.
extern "C" __global__ __launch_bounds__(32) void flint_df2_ctx_kv_write(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        __nv_bfloat16* __restrict__ kc,
        __nv_bfloat16* __restrict__ vc,
        int rows, int nkv, int ring_cap, int p0, float eps) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_h = 2 * nkv;
    if (h >= total_h || row >= rows) return;

    const int pos = p0 + row;
    const int slot = pos & (ring_cap - 1);
    const __nv_bfloat16* src = kv_bf16 + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nkv) {
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(fl_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(k_norm_w[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(k_norm_w[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(k_norm_w[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(k_norm_w[3 * 32 + lane])));

        {
            const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
            const double t0 = nearbyint(prod0 * 0.15915494309189533577);
            const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
            float s0, c0;
            __sincosf(ang0, &s0, &c0);
            const float x0 = r0, x2 = r2;
            r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
            r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
        }
        {
            const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
            const double t1 = nearbyint(prod1 * 0.15915494309189533577);
            const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
            float s1, c1;
            __sincosf(ang1, &s1, &c1);
            const float x1 = r1, x3 = r3;
            r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
            r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
        }

        __nv_bfloat16* dst = kc + ((size_t)slot * nkv + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    } else {
        const int kvh = h - nkv;
        __nv_bfloat16* dst = vc + ((size_t)slot * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

// 4. Block QKV `q_norm` / `k_norm` + NeoX RoPE splitter (`d_meta[0] = p0`, CUDA-Graph-safe!):
//    Grid: `(nh + 2 * nkv, B, 1)`, Block: `32`.
extern "C" __global__ __launch_bounds__(32) void flint_df2_qk_rope(
        const __nv_bfloat16* __restrict__ qkv_bf16,
        const __nv_bfloat16* __restrict__ q_norm_w,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const uint32_t* __restrict__ d_meta,      // d_meta[0] = p0
        __nv_bfloat16* __restrict__ q_out,        // [B, nh, 128]
        __nv_bfloat16* __restrict__ bk_out,       // [B, nkv, 128]
        __nv_bfloat16* __restrict__ bv_out,       // [B, nkv, 128]
        int B, int nh, int nkv, float eps) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_h = nh + 2 * nkv;
    if (h >= total_h || row >= B) return;

    const int pos = (int)d_meta[0] + row;
    const __nv_bfloat16* src = qkv_bf16 + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nh + nkv) {
        const __nv_bfloat16* nw = (h < nh) ? q_norm_w : k_norm_w;
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(fl_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(nw[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(nw[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(nw[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(nw[3 * 32 + lane])));

        {
            const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
            const double t0 = nearbyint(prod0 * 0.15915494309189533577);
            const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
            float s0, c0;
            __sincosf(ang0, &s0, &c0);
            const float x0 = r0, x2 = r2;
            r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
            r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
        }
        {
            const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
            const double t1 = nearbyint(prod1 * 0.15915494309189533577);
            const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
            float s1, c1;
            __sincosf(ang1, &s1, &c1);
            const float x1 = r1, x3 = r3;
            r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
            r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
        }

        if (h < nh) {
            __nv_bfloat16* dst = q_out + ((size_t)row * nh + h) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        } else {
            const int kvh = h - nh;
            __nv_bfloat16* dst = bk_out + ((size_t)row * nkv + kvh) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        }
    } else {
        const int kvh = h - nh - nkv;
        __nv_bfloat16* dst = bv_out + ((size_t)row * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

// 5. Non-causal (`is_causal == 0`) or causal (`is_causal != 0`) sliding-window block attention (`oracle.rs` DECISION C):
//    Visible context keys for block row `r` (`qp = P + r`): `kp in [max(0, qp - (sliding_window - 1)), P)`.
//    Visible block keys: `rb in [0, is_causal ? (r + 1) : B)`.
//    Grid: `(nh, B, n_splits)`, Block: `32` (0 `.local` arrays; merges via `flint_attn_dec_combine` when `n_splits > 1`).
extern "C" __global__ __launch_bounds__(32) void flint_df2_attn_ring(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ kc,
        const __nv_bfloat16* __restrict__ vc,
        const __nv_bfloat16* __restrict__ bk,
        const __nv_bfloat16* __restrict__ bv,
        const uint32_t* __restrict__ d_meta,      // d_meta[0] = P (anchor sequence position == ctx_len)
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int nh, int nkv, int ring_cap, int sliding_window,
        int is_causal, int n_splits, float scale) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nh || row >= B || sp >= n_splits) return;

    const int P = (int)d_meta[0];
    const int qp = P + row;
    const int kvh = h / (nh / nkv);
    const int c_lo = (sliding_window > 0 && qp >= sliding_window) ? (qp - (sliding_window - 1)) : 0;
    const int n_ctx = max(0, P - c_lo);
    const int n_blk = is_causal ? (row + 1) : B;
    const int total = n_ctx + n_blk;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int k0 = sp * chunk;
    const int k1 = min(total, k0 + chunk);

    const size_t lse_idx = (((size_t)sp * B + row) * nh + h) * 2;
    const size_t o_base  = (((size_t)sp * B + row) * nh + h) * 128;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    if (k0 < k1) {
        const __nv_bfloat16* qv = q + ((size_t)row * nh + h) * 128;
        const float qr0 = __bfloat162float(qv[0 * 32 + lane]) * scale;
        const float qr1 = __bfloat162float(qv[1 * 32 + lane]) * scale;
        const float qr2 = __bfloat162float(qv[2 * 32 + lane]) * scale;
        const float qr3 = __bfloat162float(qv[3 * 32 + lane]) * scale;
        const int ring_mask = ring_cap - 1;

        for (int ki = k0; ki < k1; ++ki) {
            const __nv_bfloat16* kp_ptr;
            const __nv_bfloat16* vp_ptr;
            if (ki < n_ctx) {
                const int slot = (c_lo + ki) & ring_mask;
                const size_t off = ((size_t)slot * nkv + kvh) * 128;
                kp_ptr = kc + off;
                vp_ptr = vc + off;
            } else {
                const int rb = ki - n_ctx;
                const size_t off = ((size_t)rb * nkv + kvh) * 128;
                kp_ptr = bk + off;
                vp_ptr = bv + off;
            }
            const float kk0 = __bfloat162float(kp_ptr[0 * 32 + lane]);
            const float kk1 = __bfloat162float(kp_ptr[1 * 32 + lane]);
            const float kk2 = __bfloat162float(kp_ptr[2 * 32 + lane]);
            const float kk3 = __bfloat162float(kp_ptr[3 * 32 + lane]);

            const float vv0 = __bfloat162float(vp_ptr[0 * 32 + lane]);
            const float vv1 = __bfloat162float(vp_ptr[1 * 32 + lane]);
            const float vv2 = __bfloat162float(vp_ptr[2 * 32 + lane]);
            const float vv3 = __bfloat162float(vp_ptr[3 * 32 + lane]);

            float dot = __fmaf_rn(qr0, kk0, __fmaf_rn(qr1, kk1, __fmaf_rn(qr2, kk2, __fmul_rn(qr3, kk3))));
            const float score = fl_warp_sum(dot);
            const float m_new = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
            const float beta  = expf(__fsub_rn(score, m_new));
            l_sum = __fmaf_rn(l_sum, alpha, beta);
            m_max = m_new;
            acc0 = __fmaf_rn(acc0, alpha, __fmul_rn(beta, vv0));
            acc1 = __fmaf_rn(acc1, alpha, __fmul_rn(beta, vv1));
            acc2 = __fmaf_rn(acc2, alpha, __fmul_rn(beta, vv2));
            acc3 = __fmaf_rn(acc3, alpha, __fmul_rn(beta, vv3));
        }
    }

    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        __nv_bfloat16* dst = out_bf16 + ((size_t)row * nh + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc0, inv_l));
        dst[1 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc1, inv_l));
        dst[2 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc2, inv_l));
        dst[3 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc3, inv_l));
    } else {
        part_o[o_base + 0 * 32 + lane] = acc0;
        part_o[o_base + 1 * 32 + lane] = acc1;
        part_o[o_base + 2 * 32 + lane] = acc2;
        part_o[o_base + 3 * 32 + lane] = acc3;
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

__device__ __forceinline__ unsigned long long fl_splitmix64_dev(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    unsigned long long z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// 6. Unified `T == 0` Greedy & `T > 0` Sampled Candidate Selector Walk (`oracle.rs` DECISION L + SGLang `sample_path`):
//    `a[r] = pred_cb[prev, r] * hp[p, r]`; `score[k] = unary[p, k] + sum_r a[r] * succ_cb[cand[p, k], r]`.
//    Reads `anchor = d_blk_ids[0]` and `(p0, l_steps, temp_bits, seed_lo, seed_hi)` from `d_meta[0..5]`
//    so the ENTIRE round is CUDA-Graph-capturable across BOTH `T == 0` AND `T > 0`!
//    Grid: `(1, 1, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void flint_df2_sel_walk(
        const int* __restrict__ cand_ids,         // [max_L, cand_stride]
        const float* __restrict__ unary,          // [max_L, cand_stride]
        const float* __restrict__ hp,             // [max_L, rank]
        const __nv_bfloat16* __restrict__ pred_cb,// [vocab_size, rank]
        const __nv_bfloat16* __restrict__ succ_cb,// [vocab_size, rank]
        const uint32_t* __restrict__ d_blk_ids,   // d_blk_ids[0] = anchor
        const uint32_t* __restrict__ d_meta,      // [p0, l_steps, temp_bits, seed_lo, seed_hi]
        uint32_t* __restrict__ out_toks,          // [max_L]
        uint32_t* __restrict__ out_cands,         // [max_L * 16]
        float* __restrict__ out_q,                // [max_L * 16] (exact normalized proposal probs!)
        int max_L, int rank, int cand_stride, int vocab_size) {
    FLINT_PDL_ENTRY();
    __shared__ float sh_sc[16];
    __shared__ float sh_q[16];
    __shared__ float sh_warp[8];
    __shared__ uint32_t sh_prev;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int p0 = (int)d_meta[0];
    const int L = min(max_L, max(0, (int)d_meta[1]));
    const float temperature = __uint_as_float(d_meta[2]);
    const unsigned long long seed = ((unsigned long long)d_meta[4] << 32) | (unsigned long long)d_meta[3];
    const float top_p = __uint_as_float(d_meta[5]);

    if (tid == 0) {
        const uint32_t a0 = d_blk_ids[0];
        sh_prev = (a0 < (uint32_t)vocab_size) ? a0 : 0u;
    }
    __syncthreads();

    for (int p = 0; p < L; ++p) {
        const uint32_t prev = sh_prev;
        const __nv_bfloat16* pr = pred_cb + (size_t)prev * rank;
        const float* hpr = hp + (size_t)p * rank;

        for (int k = 0; k < 16; ++k) {
            int cid = cand_ids[(size_t)p * cand_stride + k];
            if (cid < 0 || cid >= vocab_size) cid = 0;
            const __nv_bfloat16* sr = succ_cb + (size_t)cid * rank;
            float dot = 0.0f;
            for (int r = tid; r < rank; r += 256) {
                const float ar = __bfloat162float(pr[r]) * hpr[r];
                dot = __fmaf_rn(ar, __bfloat162float(sr[r]), dot);
            }
            dot = fl_warp_sum(dot);
            if (lane == 0) sh_warp[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                float w = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) w = __fadd_rn(w, sh_warp[i]);
                sh_sc[k] = __fadd_rn(unary[(size_t)p * cand_stride + k], w);
            }
            __syncthreads();
        }

        if (tid == 0) {
            float mx = sh_sc[0];
            int best_k = 0;
            for (int k = 1; k < 16; ++k) {
                if (sh_sc[k] > mx) {
                    mx = sh_sc[k];
                    best_k = k;
                }
            }
            int chosen = best_k;
            if (temperature <= 1e-5f || !isfinite(mx)) {
                for (int k = 0; k < 16; ++k) {
                    sh_q[k] = (k == best_k) ? 1.0f : 0.0f;
                }
            } else {
                const float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    const float e = __expf((sh_sc[k] - mx) * inv_t);
                    sh_q[k] = isfinite(e) ? e : 0.0f;
                    sum += sh_q[k];
                }
                if (sum <= 0.0f || !isfinite(sum)) {
                    for (int k = 0; k < 16; ++k) sh_q[k] = (k == best_k) ? 1.0f : 0.0f;
                } else {
                    for (int k = 0; k < 16; ++k) sh_q[k] /= sum;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        unsigned int used = 0u;
                        float cum_p = 0.0f;
                        for (int step = 0; step < 16; ++step) {
                            int bk = -1;
                            float bv = -1.0f;
                            for (int k = 0; k < 16; ++k) {
                                if (!(used & (1u << k)) && sh_q[k] > bv) {
                                    bv = sh_q[k];
                                    bk = k;
                                }
                            }
                            if (bk < 0 || bv <= 0.0f) break;
                            used |= (1u << bk);
                            cum_p += bv;
                            if (cum_p >= top_p) break;
                        }
                        if (used != 0u && cum_p > 0.0f) {
                            const float inv_nuc = 1.0f / cum_p;
                            for (int k = 0; k < 16; ++k) {
                                sh_q[k] = (used & (1u << k)) ? (sh_q[k] * inv_nuc) : 0.0f;
                            }
                        }
                    }
                    const unsigned long long h = fl_splitmix64_dev(
                        seed ^ ((unsigned long long)(p0 + p) * 0xD1B54A32D192ED03ull) ^ 0xDF205E1EC70Full);
                    const float ru = (float)(h >> 40) * (1.0f / 16777216.0f);
                    float cum = 0.0f;
                    chosen = best_k;
                    for (int k = 0; k < 16; ++k) {
                        if (sh_q[k] <= 0.0f) continue;
                        chosen = k;
                        cum += sh_q[k];
                        if (ru < cum) {
                            break;
                        }
                    }
                }
            }

            for (int k = 0; k < 16; ++k) {
                int cid = cand_ids[(size_t)p * cand_stride + k];
                if (cid < 0 || cid >= vocab_size) cid = 0;
                out_cands[p * 16 + k] = (uint32_t)cid;
                out_q[p * 16 + k] = sh_q[k];
            }
            int win_cid = cand_ids[(size_t)p * cand_stride + chosen];
            if (win_cid < 0 || win_cid >= vocab_size) win_cid = 0;
            out_toks[p] = (uint32_t)win_cid;
            sh_prev = (uint32_t)win_cid;
        }
        __syncthreads();
    }
}
