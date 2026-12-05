#pragma once
// gpu_kimi31/20_attnres.cuh — Kimi-K3.1 Block Attention Residuals (attn_res_block_size = 12).
//
// Exact match to hyperflare_recipes/recipes/kimi3/residual.py:
//   - delta_mode: 0 = KEEP (use prefix as-is), 1 = ADD (prefix = bf16(prefix + delta)), 2 = REPLACE (prefix = delta)
//   - write_idx:  >= 0 -> commit updated prefix to blocks[row, write_idx, :]
//   - sources:    number of committed blocks in blocks[row, 0..sources, :] to mix with current prefix
//                 (total candidates = sources + 1; when sources == 0, mixed = prefix directly)
//   - score_w:    FP32 [H] pre-folded `res_norm.weight * res_proj.weight`
//   - For each candidate v_s (s in 0..=sources):
//       score_s = dot(v_s, score_w) * rsqrt(mean(v_s^2) + eps)
//     alpha = softmax(score), mixed = bf16(sum_s alpha_s * v_s)
//   - Fused output RMSNorm:
//       out = bf16(norm_w * float(bf16(mixed * rsqrt(mean(mixed^2) + eps))))
//
// Fast 512-thread single-barrier-per-stage Block AttnRes + fused output RMSNorm:
//   - Cuts barriers from up to 29 -> 4 per call across 187 calls/step!
//   - Holds the 14 mixed elements/thread (H = 7168 / 512 = 14) in registers, eliminating dst write-then-reread!
// grid: (M, 1), block: 512 (requires H <= 7168, H % 2 == 0)
extern "C" __global__ __launch_bounds__(512) void k31_attnres_mix_norm(
        __nv_bfloat16* __restrict__ prefix,         // [M, H]
        const __nv_bfloat16* __restrict__ delta,    // [M, H] (unused when delta_mode == 0)
        __nv_bfloat16* __restrict__ blocks,         // [M, max_blocks, H]
        const float* __restrict__ score_w,          // [H] pre-folded res_norm * res_proj
        const __nv_bfloat16* __restrict__ norm_w,   // [H] input_layernorm / post_attention_layernorm / model.norm
        __nv_bfloat16* __restrict__ out,            // [M, H]
        int M, int H, int max_blocks,
        int delta_mode, int write_idx, int sources, float eps) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31

    __nv_bfloat16* pref = prefix + (size_t)row * H;
    const __nv_bfloat16* dlt = delta + (size_t)row * H;
    __nv_bfloat16* blk_base = blocks + (size_t)row * max_blocks * H;
    __nv_bfloat16* dst = out + (size_t)row * H;

    // 1. Update running prefix & hold updated prefix in registers (14 elems/thread for H=7168)
    float r_pref[14];
    #pragma unroll
    for (int k = 0; k < 14; ++k) {
        const int i = tid + k * 512;
        if (i < H) {
            __nv_bfloat16 cur;
            if (delta_mode == 2) {
                cur = dlt[i];
                pref[i] = cur;
            } else if (delta_mode == 1) {
                cur = __float2bfloat16_rn(__bfloat162float(pref[i]) + __bfloat162float(dlt[i]));
                pref[i] = cur;
            } else {
                cur = pref[i];
            }
            if (write_idx >= 0) blk_base[(size_t)write_idx * H + i] = cur;
            r_pref[k] = __bfloat162float(cur);
        } else {
            r_pref[k] = 0.0f;
        }
    }

    __shared__ float s_sq[16][16];   // [source][warp] -> 1 KB
    __shared__ float s_dot[16][16];  // [source][warp] -> 1 KB
    __shared__ float s_scores[16];
    __shared__ float s_alpha[16];
    __shared__ float s_w[16];
    __shared__ float s_out_inv;

    // 2. Compute all (sources + 1) AttnRes scores in ONE fused barrier!
    if (sources > 0) {
        // Load score_w into registers once (14 floats)
        float r_sw[14];
        #pragma unroll
        for (int k = 0; k < 14; ++k) {
            const int i = tid + k * 512;
            r_sw[k] = (i < H) ? score_w[i] : 0.0f;
        }
        // Prefix candidate (s == sources): zero global loads (already in r_pref!)
        {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 14; ++k) {
                sq = fmaf(r_pref[k], r_pref[k], sq);
                dot = fmaf(r_pref[k], r_sw[k], dot);
            }
            sq = k31_warp_sum(sq);
            dot = k31_warp_sum(dot);
            if (lane == 0) {
                s_sq[sources][warp] = sq;
                s_dot[sources][warp] = dot;
            }
        }
        // Committed block candidates (s in 0..sources)
        for (int s = 0; s < sources; ++s) {
            const __nv_bfloat16* src = blk_base + (size_t)s * H;
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 14; ++k) {
                const int i = tid + k * 512;
                if (i < H) {
                    const float v = __bfloat162float(src[i]);
                    sq = fmaf(v, v, sq);
                    dot = fmaf(v, r_sw[k], dot);
                }
            }
            sq = k31_warp_sum(sq);
            dot = k31_warp_sum(dot);
            if (lane == 0) {
                s_sq[s][warp] = sq;
                s_dot[s][warp] = dot;
            }
        }
        __syncthreads();

        // Thread 0 computes all softmax weights s_alpha[0..=sources] in one shot!
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s <= sources; ++s) {
                float tsq = 0.0f, tdot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    tsq += s_sq[s][w];
                    tdot += s_dot[s][w];
                }
                const float sc = tdot * rsqrtf(tsq / (float)H + eps);
                s_scores[s] = sc;
                mx = fmaxf(mx, sc);
            }
            float denom = 0.0f;
            for (int s = 0; s <= sources; ++s) {
                s_alpha[s] = expf(s_scores[s] - mx);
                denom += s_alpha[s];
            }
            const float inv_d = 1.0f / denom;
            for (int s = 0; s <= sources; ++s) s_alpha[s] *= inv_d;
        }
        __syncthreads();
    }

    // 3. Mix candidates into register buffer r_mix[14] (rounded to BF16 per canonical residual.py) & compute RMS
    float r_mix[14];
    float m_sq = 0.0f;
    if (sources == 0) {
        #pragma unroll
        for (int k = 0; k < 14; ++k) {
            r_mix[k] = r_pref[k];
            m_sq = fmaf(r_mix[k], r_mix[k], m_sq);
        }
    } else {
        const float a_pref = s_alpha[sources];
        #pragma unroll
        for (int k = 0; k < 14; ++k) r_mix[k] = a_pref * r_pref[k];
        for (int s = 0; s < sources; ++s) {
            const float a = s_alpha[s];
            const __nv_bfloat16* src = blk_base + (size_t)s * H;
            #pragma unroll
            for (int k = 0; k < 14; ++k) {
                const int i = tid + k * 512;
                if (i < H) r_mix[k] = fmaf(a, __bfloat162float(src[i]), r_mix[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 14; ++k) {
            const int i = tid + k * 512;
            if (i < H) {
                const float m = __bfloat162float(__float2bfloat16_rn(r_mix[k]));
                r_mix[k] = m;
                m_sq = fmaf(m, m, m_sq);
            }
        }
    }

    const float wmsq = k31_warp_sum(m_sq);
    if (lane == 0) s_w[warp] = wmsq;
    __syncthreads();
    if (tid == 0) {
        float tot_m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot_m += s_w[w];
        s_out_inv = rsqrtf(tot_m / (float)H + eps);
    }
    __syncthreads();
    const float out_inv = s_out_inv;

    // 4. Single fused write of normalized output (zero intermediate dst round-trip!)
    #pragma unroll
    for (int k = 0; k < 14; ++k) {
        const int i = tid + k * 512;
        if (i < H) {
            const float n_bf = __bfloat162float(__float2bfloat16_rn(r_mix[k] * out_inv));
            dst[i] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_w[i]));
        }
    }
}
