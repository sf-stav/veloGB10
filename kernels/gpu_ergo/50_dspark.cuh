// =============================================================================
// kernels/gpu_ergo/50_dspark.cuh — Amazon Ergo-DSpark (`DSparkDraftModel`,
// 3.24B, 5L Qwen3 SwiGLU, block_size=8, NeoX RoPE, SWA=32768, Markov rank=256,
// Confidence Head) GPU kernels.
//
// Features:
//   - NeoX half-split RoPE (i, i+64), theta=1e6, no YaRN, per-head QK-norm (1e-12)
//   - Zero-copy split-KV SWA-32768 attention over [ctx_kv_ring ; ephemeral_blk_kv]
//   - Exact SwiGLU (`silu(gate) * up -> bf16`)
//   - L2 Markov step (`logits0[k, v] + W2[v] . W1[prev]`) with both full-vocab
//     vocab-parallel Gumbel/argmax AND fast Top-S shortlist (`S=256`)
//   - Confidence head (`sigmoid(dot(conf_w, [h || W1[prev]]) + conf_b)`)
//   - Exact rejection sampling (vocab-parallel Gumbel + residual `max(q - alpha*p, 0)`)
//
// Zero .local stack frames across every kernel.
// =============================================================================
#pragma once

// ---- 1. NeoX Half-Split RoPE + QK-Norm for DSpark Context KV & Block Q/K ----
// Context KV write from `th`: K [m][nkv*128] (k_norm + NeoX RoPE -> ring kv_k) & V [m][nkv*128] (-> ring kv_v).
// Grid: (2 * nkv, rows, 1), Block: 64 (tid i owns NeoX half-split pair (i, i + 64)).
extern "C" __global__ void __launch_bounds__(64) ergo_dspark_ctx_kv_write(
    const float* __restrict__ k_in,      // [rows][nkv * 128] F32
    const float* __restrict__ v_in,      // [rows][nkv * 128] F32
    const float* __restrict__ k_norm_w,  // [128] F32
    const float* __restrict__ inv_freq,  // [64]  F32 (1e6^(-2i/128))
    const int* __restrict__ row_pos,     // [rows]
    const int* __restrict__ row_lane,    // [rows]
    __nv_bfloat16* __restrict__ ctx_k,   // [lanes][kv_cap][nkv * 128] BF16
    __nv_bfloat16* __restrict__ ctx_v,   // [lanes][kv_cap][nkv * 128] BF16
    int rows, int nkv, int kv_cap, float eps
) {
    ERGO_PDL_ENTRY();
    const int hb  = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 -> dims (tid, tid + 64)
    if (hb >= 2 * nkv || row >= rows) return;

    const bool is_k = (hb < nkv);
    const int kvh   = is_k ? hb : (hb - nkv);
    const float* src = (is_k ? k_in : v_in) + ((size_t)row * nkv + kvh) * 128;
    float v0 = src[tid];
    float v1 = src[tid + 64];

    if (is_k) {
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), k_norm_w[tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), k_norm_w[tid + 64]);
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        ergo_sincos(theta, s, c);
        ergo_rope_fwd(v0, v1, c, s);
    }

    const int pos  = row_pos[row];
    const int lid  = row_lane[row];
    const int slot = pos % kv_cap;
    __nv_bfloat16* dst = (is_k ? ctx_k : ctx_v) + (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128;
    dst[tid]      = __float2bfloat16_rn(v0);
    dst[tid + 64] = __float2bfloat16_rn(v1);
}

// Block Q/K QK-norm + NeoX RoPE (writes ephemeral `q_out` F32 and `blk_k`/`blk_v` BF16).
// Grid: (nq + 2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) ergo_dspark_blk_qkv_neox(
    const float* __restrict__ q_in,      // [rows][nq * 128]
    const float* __restrict__ k_in,      // [rows][nkv * 128]
    const float* __restrict__ v_in,      // [rows][nkv * 128]
    const float* __restrict__ q_norm_w,  // [128]
    const float* __restrict__ k_norm_w,  // [128]
    const float* __restrict__ inv_freq,  // [64]
    const int* __restrict__ row_pos,     // [rows]
    float* __restrict__ q_out,           // [rows][nq * 128] F32 (rounded BF16)
    __nv_bfloat16* __restrict__ blk_k,   // [rows][nkv * 128] BF16
    __nv_bfloat16* __restrict__ blk_v,   // [rows][nkv * 128] BF16
    int rows, int nq, int nkv, float eps
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    if (head >= nq + 2 * nkv || row >= rows) return;

    if (head < nq) {
        const float* src = q_in + ((size_t)row * nq + head) * 128;
        float v0 = src[tid], v1 = src[tid + 64];
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), q_norm_w[tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), q_norm_w[tid + 64]);
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        ergo_sincos(theta, s, c);
        ergo_rope_fwd(v0, v1, c, s);
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[tid]      = ergo_bf16_round(v0);
        dst[tid + 64] = ergo_bf16_round(v1);
    } else if (head < nq + nkv) {
        const int kvh = head - nq;
        const float* src = k_in + ((size_t)row * nkv + kvh) * 128;
        float v0 = src[tid], v1 = src[tid + 64];
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), k_norm_w[tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), k_norm_w[tid + 64]);
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        ergo_sincos(theta, s, c);
        ergo_rope_fwd(v0, v1, c, s);
        __nv_bfloat16* dst = blk_k + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
    } else {
        const int kvh = head - nq - nkv;
        const float* src = v_in + ((size_t)row * nkv + kvh) * 128;
        __nv_bfloat16* dst = blk_v + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(src[tid]);
        dst[tid + 64] = __float2bfloat16_rn(src[tid + 64]);
    }
}

// ---- 2. Split-KV SWA-32768 Block-8 Attention ([ctx_kv_ring ; blk_kv]) -------
// Each row `r` belongs to lane `row_lane[r]`, whose committed context covers `[0, lane_ctx_len[lid])`
// (clipped to SWA-32768 window), and whose ephemeral block rows live at `[blk_row0[lid], blk_row0[lid] + blk_len[lid])`.
// Split `sp` attends to its slice of committed ctx; the final split (`sp == n_splits - 1`) also attends
// bidirectionally to all `blk_len` ephemeral block rows! Merged by `ergo_attn_combine`.
// Grid: (nq, rows, n_splits), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ergo_dspark_attn_swa(
    const float* __restrict__ q,            // [rows][nq * 128]
    const __nv_bfloat16* __restrict__ ctx_k,// [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ ctx_v,// [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_k,// [rows][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_v,// [rows][nkv * 128]
    const int* __restrict__ row_lane,       // [rows]
    const int* __restrict__ lane_ctx_len,   // [lanes] committed ctx positions
    const int* __restrict__ lane_blk_r0,    // [lanes] first row index of this lane's block in blk_k/v
    const int* __restrict__ lane_blk_len,   // [lanes] block width (<= 8)
    const int* __restrict__ q_to_kvh,       // [nq]
    float* __restrict__ part_o,             // [n_splits][rows][nq][128]
    float* __restrict__ part_lse,           // [n_splits][rows][nq][2]
    __nv_bfloat16* __restrict__ direct_out, // nullable [rows][nq * 128] BF16 when n_splits == 1!
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, float scale
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int lid     = row_lane[row];
    const int ctx_len = lane_ctx_len[lid];
    const int br0     = lane_blk_r0[lid];
    const int blen    = lane_blk_len[lid];
    const int kvh     = q_to_kvh[h];

    const int min_pos = (sliding_window > 0 && ctx_len + blen > sliding_window)
                            ? (ctx_len + blen - sliding_window) : 0;
    const int ctx_cnt = max(0, ctx_len - min_pos);
    const int chunk   = (ctx_cnt + n_splits - 1) / n_splits;
    const int p_lo    = min_pos + sp * chunk;
    const int p_hi    = min(ctx_len, p_lo + chunk);
    const bool do_blk = (sp == n_splits - 1 && blen > 0);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;

    if (p_lo >= p_hi && !do_blk) {
        if (n_splits == 1 && direct_out != nullptr) {
            *reinterpret_cast<uint2*>(direct_out + ((size_t)row * nq + h) * 128 + lane * 4) = make_uint2(0u, 0u);
        } else {
            if (lane == 0) {
                part_lse[lse_idx + 0] = -3.402823466e+38f;
                part_lse[lse_idx + 1] = 0.0f;
            }
            *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    auto attend_one = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint2 k_raw = *reinterpret_cast<const uint2*>(kp);
        const uint2 v_raw = *reinterpret_cast<const uint2*>(vp);
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
        float dot = __fmaf_rn(q4.x, kf0.x, __fmul_rn(q4.y, kf0.y));
        dot = __fmaf_rn(q4.z, kf1.x, __fmaf_rn(q4.w, kf1.y, dot));
        const float score = __fmul_rn(ergo_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vf0.x));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vf0.y));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vf1.x));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, vf1.y));
    };

    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = p % kv_cap;
        const size_t off = (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128 + lane * 4;
        attend_one(ctx_k + off, ctx_v + off);
    }
    if (do_blk) {
        for (int b = 0; b < blen; ++b) {
            const size_t off = (((size_t)(br0 + b) * nkv) + kvh) * 128 + lane * 4;
            attend_one(blk_k + off, blk_v + off);
        }
    }

    if (n_splits == 1 && direct_out != nullptr) {
        const float inv = (l_sum > 0.f) ? __fdiv_rn(1.0f, l_sum) : 0.f;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fmul_rn(a0, inv), __fmul_rn(a1, inv));
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fmul_rn(a2, inv), __fmul_rn(a3, inv));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&p0);
        packed.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(direct_out + ((size_t)row * nq + h) * 128 + lane * 4) = packed;
    } else {
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

// ---- 2B. 8:1 Flash-GQA Tensor Core SWA-32768 Block-8 Attention --------------
// Replaces scalar SIMT `ergo_dspark_attn_swa` (`64x` redundant KV loads) with
// `mma.sync.aligned.m16n8k16` Tensor Core GQA8 tiles (`rows_per_cta = 2` -> 16 Q rows/CTA,
// 16x fewer DRAM KV loads + L2 lockstep reuse across the 4 y-CTAs, 24.4 KiB SMEM, 0 spills!).
// Grid: (nkv, ceil(rows / rows_per_cta), n_splits), Block: 128.
extern "C" __global__ void __launch_bounds__(128) ergo_dspark_attn_gqa8_tc(
    const float* __restrict__ q,             // [rows][nq * 128]
    const __nv_bfloat16* __restrict__ ctx_k, // [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ ctx_v, // [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_k, // [rows][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_v, // [rows][nkv * 128]
    const int* __restrict__ row_lane,        // [rows]
    const int* __restrict__ lane_ctx_len,    // [lanes]
    const int* __restrict__ lane_blk_r0,     // [lanes]
    const int* __restrict__ lane_blk_len,    // [lanes]
    float* __restrict__ part_o,              // [n_splits][rows][nq][128]
    float* __restrict__ part_lse,            // [n_splits][rows][nq][2]
    __nv_bfloat16* __restrict__ direct_out,  // nullable [rows][nq * 128] BF16 when n_splits == 1
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, int rows_per_cta, float scale
) {
    ERGO_PDL_ENTRY();
    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];

    const int kvh = blockIdx.x;
    const int r0  = blockIdx.y * rows_per_cta;
    const int sp  = blockIdx.z;
    if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int q_base_h = kvh * 8;
    const int n_r = min(rows_per_cta, rows - r0);
    const int q_row_cnt = n_r * 8;

    const int lid     = row_lane[r0];
    const int ctx_len = lane_ctx_len[lid];
    const int br0     = lane_blk_r0[lid];
    const int blen    = lane_blk_len[lid];

    const int min_pos = (sliding_window > 0 && ctx_len + blen > sliding_window)
                            ? (ctx_len + blen - sliding_window) : 0;
    const int ctx_cnt = max(0, ctx_len - min_pos);
    const int chunk   = (ctx_cnt + n_splits - 1) / n_splits;
    const int p_lo    = min_pos + sp * chunk;
    const int p_hi    = min(ctx_len, p_lo + chunk);
    const int n_ctx   = max(0, p_hi - p_lo);
    const bool do_blk = (sp == n_splits - 1 && blen > 0);
    const int total_keys = n_ctx + (do_blk ? blen : 0);

    if (total_keys <= 0) {
        for (int qr = warp; qr < q_row_cnt; qr += 4) {
            const int r_idx = r0 + (qr >> 3);
            const int h_idx = q_base_h + (qr & 7);
            if (n_splits == 1 && direct_out != nullptr) {
                *reinterpret_cast<uint2*>(direct_out + ((size_t)r_idx * nq + h_idx) * 128 + lane * 4) = make_uint2(0u, 0u);
            } else {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                const size_t o_base  = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
                if (lane == 0) {
                    part_lse[lse_idx + 0] = -3.402823466e+38f;
                    part_lse[lse_idx + 1] = 0.0f;
                }
                *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        return;
    }

    if (tid < 16) {
        sM[tid] = -3.402823466e+38f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = r0 + (qr >> 3);
            const int h_idx = q_base_h + (qr & 7);
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        for (int qidx = tid; qidx < 32 * 32; qidx += 128) {
            const int tk = qidx >> 5;
            const int d4 = (qidx & 31) * 4;
            const int ki = k0 + tk;
            if (ki >= total_keys) {
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = make_uint2(0u, 0u);
            } else if (ki < n_ctx) {
                const int p = p_lo + ki;
                const int slot = p % kv_cap;
                const size_t off = (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128 + d4;
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ctx_k) + off);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ctx_v) + off);
            } else {
                const int b = ki - n_ctx;
                const size_t off = (((size_t)(br0 + b) * nkv) + kvh) * 128 + d4;
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(blk_k) + off);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(blk_v) + off);
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kb_row = warp * 8 + gid;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 8 + 2 * tig]);
            ergo_mma_bf16(sc, a0, a1, a2, a3, b0, b1);
        }
        sS[gid][warp * 8 + 2 * tig]         = __fmul_rn(sc[0], scale);
        sS[gid][warp * 8 + 2 * tig + 1]     = __fmul_rn(sc[1], scale);
        sS[gid + 8][warp * 8 + 2 * tig]     = __fmul_rn(sc[2], scale);
        sS[gid + 8][warp * 8 + 2 * tig + 1] = __fmul_rn(sc[3], scale);
        __syncthreads();

        const int ki_lane = k0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            const bool valid = (r < q_row_cnt) && (ki_lane < total_keys);
            const float sv = valid ? sS[r][lane] : -3.402823466e+38f;
            const float tile_m = ergo_warp_max(sv);
            const float m_old = sM[r];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old > -1e37f && m_new > -1e37f) ? expf(__fsub_rn(m_old, m_new)) : 0.f;
            const float pv = (valid && m_new > -1e37f) ? expf(__fsub_rn(sv, m_new)) : 0.f;
            const float tile_l = ergo_warp_sum(pv);
            const __nv_bfloat16 pb = __float2bfloat16_rn(pv);
            sP[r][lane] = *reinterpret_cast<const uint16_t*>(&pb);
            if (lane == 0) {
                sM[r] = m_new;
                sL[r] = __fmaf_rn(sL[r], alpha, tile_l);
                sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        const float a_hi = sAlpha[gid];
        const float a_lo = sAlpha[gid + 8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[c][0] = __fmul_rn(o_acc[c][0], a_hi);
            o_acc[c][1] = __fmul_rn(o_acc[c][1], a_hi);
            o_acc[c][2] = __fmul_rn(o_acc[c][2], a_lo);
            o_acc[c][3] = __fmul_rn(o_acc[c][3], a_lo);
        }
        #pragma unroll
        for (int kb = 0; kb < 32; kb += 16) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 2 * tig]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 2 * tig]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 8 + 2 * tig]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 8 + 2 * tig]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + gid;
                const uint32_t vb0 = (uint32_t)sV[kb + 2 * tig][col]     | ((uint32_t)sV[kb + 2 * tig + 1][col] << 16);
                const uint32_t vb1 = (uint32_t)sV[kb + 8 + 2 * tig][col] | ((uint32_t)sV[kb + 9 + 2 * tig][col] << 16);
                ergo_mma_bf16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (gid < q_row_cnt) {
        const int r_idx = r0 + (gid >> 3);
        const int h_idx = q_base_h + (gid & 7);
        if (n_splits == 1 && direct_out != nullptr) {
            const float inv_l = (sL[gid] > 0.f) ? (1.0f / sL[gid]) : 0.f;
            __nv_bfloat16* dst = direct_out + ((size_t)r_idx * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                dst[col + 0] = __float2bfloat16_rn(__fmul_rn(o_acc[c][0], inv_l));
                dst[col + 1] = __float2bfloat16_rn(__fmul_rn(o_acc[c][1], inv_l));
            }
        } else {
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][0];
                part_o[o_base + col + 1] = o_acc[c][1];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[gid];
                part_lse[lse_idx + 1] = sL[gid];
            }
        }
    }
    if (gid + 8 < q_row_cnt) {
        const int qr = gid + 8;
        const int r_idx = r0 + (qr >> 3);
        const int h_idx = q_base_h + (qr & 7);
        if (n_splits == 1 && direct_out != nullptr) {
            const float inv_l = (sL[qr] > 0.f) ? (1.0f / sL[qr]) : 0.f;
            __nv_bfloat16* dst = direct_out + ((size_t)r_idx * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                dst[col + 0] = __float2bfloat16_rn(__fmul_rn(o_acc[c][2], inv_l));
                dst[col + 1] = __float2bfloat16_rn(__fmul_rn(o_acc[c][3], inv_l));
            }
        } else {
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][2];
                part_o[o_base + col + 1] = o_acc[c][3];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[qr];
                part_lse[lse_idx + 1] = sL[qr];
            }
        }
    }
}

// ---- 3. SwiGLU Epilogue (`silu(gate) * up -> bf16`) -------------------------
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_silu_mul_bf16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n
) {
    ERGO_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    out[i] = __float2bfloat16_rn(__fmul_rn(s, up[i]));
}

// ---- 4. Top-S Shortlist + L2 Markov Chain Step & Confidence Head ------------
// Extract top-S (S <= 256) local vocab candidates from `logits0[vn]` for fast L2-resident
// Markov step (avoids reading 134 MB of W2 across all 262K vocab per draft step!).
// Grid: rows, Block: 256 -> writes `cand_ids[rows][S]` (global token IDs) and `cand_val[rows][S]`.
// For full-vocab exactness, `ergo_dspark_markov_add_full` adds `W2 @ W1[prev]` over the full shard.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_markov_add_full(
    const float* __restrict__ logits0,     // [vn] F32 base logits for one draft position
    const __nv_bfloat16* __restrict__ w1,  // [V_full][rank] BF16 (only row `prev_tok` read!)
    const __nv_bfloat16* __restrict__ w2,  // [vn][rank] BF16 (vocab-sharded!)
    float* __restrict__ out_logits,        // [vn] F32
    int prev_tok, int vn, int rank
) {
    ERGO_PDL_ENTRY();
    __shared__ float s_w1[256];
    for (int d = threadIdx.x; d < rank; d += 256) {
        s_w1[d] = __bfloat162float(w1[(size_t)prev_tok * rank + d]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + warp;
    if (v >= vn) return;

    const __nv_bfloat16* w2r = w2 + (size_t)v * rank;
    float dot = 0.0f;
    for (int d = lane; d < rank; d += 32) {
        dot = __fmaf_rn(__bfloat162float(w2r[d]), s_w1[d], dot);
    }
    dot = ergo_warp_sum(dot);
    if (lane == 0) out_logits[v] = __fadd_rn(logits0[v], dot);
}

// Fast Top-S shortlist extractor (100% coalesced strided scan, 0 .local spills, <3 us):
// Each of 256 threads scans `c = tid, tid+256, ... < vn` keeping its top-2 (v0, i0, v1, i1),
// producing up to `S <= 512` high-logit local candidates guaranteed to contain the shard argmax.
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_top_s_extract(
    const float* __restrict__ logits0,     // [vn] F32
    int* __restrict__ cand_local_id,       // [S] local vocab index in [0, vn)
    float* __restrict__ cand_base,         // [S] base logit
    int vn, int S
) {
    ERGO_PDL_ENTRY();
    const int tid = threadIdx.x;
    float v0 = -INFINITY, v1 = -INFINITY;
    int   i0 = 0,         i1 = 0;
    for (int c = tid; c < vn; c += 256) {
        const float v = logits0[c];
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = c;
        } else if (v > v1) {
            v1 = v;  i1 = c;
        }
    }
    if (tid < S) {
        cand_local_id[tid] = i0;
        cand_base[tid]     = v0;
    }
    if (tid + 256 < S) {
        cand_local_id[tid + 256] = i1;
        cand_base[tid + 256]     = v1;
    }
}

// Fast deterministic argmax over the S shortlist candidates -> writes `out4 = {max_v, bitcast(best_gid), 0, 0}`
// in the exact same 4-float layout as `ergo_vp_argmax_row` for 1-RTT multi-rank AllGather merge!
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_shortlist_argmax(
    const float* __restrict__ cand_out,      // [S]
    const int* __restrict__ cand_local_id,   // [S]
    float* __restrict__ out4,                // [4]
    int S, int v0
) {
    ERGO_PDL_ENTRY();
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float bv = -INFINITY;
    int   bi = 0x7FFFFFFF;
    for (int i = tid; i < S; i += 256) {
        const float v = cand_out[i];
        const int gid = v0 + cand_local_id[i];
        if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        out4[0] = mv;
        out4[1] = __int_as_float(mi);
        out4[2] = 0.0f;
        out4[3] = 0.0f;
    }
}

// Fast Top-S shortlist Markov step (reads only S <= 512 rows of W2 — 100% L2 hit!).
// Grid: S, Block: 256 (1 warp per 8 candidates? No: 1 CTA per 8 candidates -> Grid: ceil(S/8)).
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_markov_shortlist(
    const float* __restrict__ cand_base,   // [S] base logits
    const int* __restrict__ cand_local_id, // [S] local vocab index in [0, vn)
    const __nv_bfloat16* __restrict__ w1,  // [V_full][rank]
    const __nv_bfloat16* __restrict__ w2,  // [vn][rank]
    float* __restrict__ cand_out,          // [S] adjusted logits
    int prev_tok, int S, int rank
) {
    ERGO_PDL_ENTRY();
    __shared__ float s_w1[256];
    for (int d = threadIdx.x; d < rank; d += 256) {
        s_w1[d] = __bfloat162float(w1[(size_t)prev_tok * rank + d]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= S) return;

    const int lv = cand_local_id[i];
    const __nv_bfloat16* w2r = w2 + (size_t)lv * rank;
    float dot = 0.0f;
    for (int d = lane; d < rank; d += 32) {
        dot = __fmaf_rn(__bfloat162float(w2r[d]), s_w1[d], dot);
    }
    dot = ergo_warp_sum(dot);
    if (lane == 0) cand_out[i] = __fadd_rn(cand_base[i], dot);
}

// Confidence head: `p_conf = sigmoid(dot(conf_w[0..H], h) + dot(conf_w[H..H+R], W1[prev]) + conf_b)`.
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_confidence(
    const __nv_bfloat16* __restrict__ h,   // [H] BF16 post-norm draft final hidden at position k
    const __nv_bfloat16* __restrict__ w1,  // [V_full][rank]
    const float* __restrict__ conf_w,      // [H + rank] F32
    float conf_b,
    float* __restrict__ out_prob,          // [1] F32
    int prev_tok, int H, int rank
) {
    ERGO_PDL_ENTRY();
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        acc = __fmaf_rn(__bfloat162float(h[i]), conf_w[i], acc);
    }
    const __nv_bfloat16* w1r = w1 + (size_t)prev_tok * rank;
    for (int i = threadIdx.x; i < rank; i += 256) {
        acc = __fmaf_rn(__bfloat162float(w1r[i]), conf_w[H + i], acc);
    }
    const float dot = ergo_block_sum256(acc);
    if (threadIdx.x == 0) {
        const float z = __fadd_rn(dot, conf_b);
        *out_prob = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z)));
    }
}

// ---- 5. Deterministic SplitMix64 + Gumbel Vocab-Parallel Rejection Helper ---
__device__ __forceinline__ unsigned long long ergo_sm64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float ergo_gumbel(unsigned long long key, int id) {
    const unsigned long long r = ergo_sm64(key + (unsigned long long)(unsigned)id * 0x9E3779B97F4A7C15ull);
    float u = __fmul_rn((float)r, 5.421010862427522e-20f);
    u = fmaxf(u, 1.1754943508222875e-38f);
    return -logf(-log1pf(-u));
}

// Computes local vocab shard's residual draw `argmax_v (log(max(q_v - alpha*p_v, 0)) + g_v)`
// for exact speculative rejection sampling when target rejects a draft token!
// Grid: 1, Block: 256 -> writes `out4 = {rsum, rmax, bitcast(rid), 0}`.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_vp_residual(
    const float* __restrict__ target_logits, // [vn] F32
    const float* __restrict__ draft_logits,  // [vn] F32
    float target_lse, float draft_lse, float inv_t, float alpha,
    unsigned long long key, int v0, int vn,
    float* __restrict__ out4
) {
    ERGO_PDL_ENTRY();
    __shared__ float sm_s[8], sm_m[8];
    __shared__ int   sm_i[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float rsum = 0.0f;
    float rmax = -INFINITY;
    int   rid  = 0x7FFFFFFF;

    for (int c = tid; c < vn; c += 256) {
        const float qt = expf(__fsub_rn(__fmul_rn(target_logits[c], inv_t), target_lse));
        const float pd = expf(__fsub_rn(__fmul_rn(draft_logits[c], inv_t),  draft_lse));
        const float rv = __fsub_rn(qt, __fmul_rn(alpha, pd));
        if (rv > 0.0f) {
            rsum = __fadd_rn(rsum, rv);
            const int gid = v0 + c;
            const float score = __fadd_rn(logf(rv), ergo_gumbel(key, gid));
            if (score > rmax || (score == rmax && gid < rid)) {
                rmax = score;
                rid  = gid;
            }
        }
    }

    rsum = ergo_warp_sum(rsum);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, rmax, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, rid, o);
        if (om > rmax || (om == rmax && oi < rid)) { rmax = om; rid = oi; }
    }
    if (lane == 0) { sm_s[warp] = rsum; sm_m[warp] = rmax; sm_i[warp] = rid; }
    __syncthreads();
    if (tid == 0) {
        float ts = sm_s[0], tm = sm_m[0];
        int   ti = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            ts = __fadd_rn(ts, sm_s[w]);
            if (sm_m[w] > tm || (sm_m[w] == tm && sm_i[w] < ti)) { tm = sm_m[w]; ti = sm_i[w]; }
        }
        out4[0] = ts;
        out4[1] = tm;
        out4[2] = __int_as_float(ti);
        out4[3] = 0.0f;
    }
}

// ---- 6. Lever 2: Fused DSpark Projections, Single-RTT Batch Top-S & Persistent 1-CTA Chain8 ----

// Batched 5-layer context KV write: reads ONE fused `[rows][num_layers * 2 * nkv * 128]` F32 GEMM output
// (`[K_0, V_0, K_1, V_1, ...]`) and writes all 5 layers' ring KV caches in ONE launch (15 -> 2 launches!).
// Grid: (num_layers * 2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) ergo_dspark_ctx_kv_write_all5(
    const float* __restrict__ kv_all_f32,   // [rows][num_layers * 2 * nkv * 128]
    const float* __restrict__ k_norm_all,   // [num_layers][128] F32
    const float* __restrict__ inv_freq,     // [64] F32
    const int* __restrict__ row_pos,        // [rows]
    const int* __restrict__ row_lane,       // [rows]
    __nv_bfloat16* __restrict__ ctx_k_all,  // [num_layers][lanes * kv_cap * nkv * 128] BF16
    __nv_bfloat16* __restrict__ ctx_v_all,  // [num_layers][lanes * kv_cap * nkv * 128] BF16
    int rows, int num_layers, int nkv, int kv_cap, unsigned long long layer_elem_stride, float eps
) {
    ERGO_PDL_ENTRY();
    const int idx = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int heads_per_layer = 2 * nkv;
    const int total_heads = num_layers * heads_per_layer;
    if (idx >= total_heads || row >= rows) return;

    const int li   = idx / heads_per_layer;
    const int rem  = idx - li * heads_per_layer;
    const bool is_k = (rem < nkv);
    const int kvh  = is_k ? rem : (rem - nkv);

    const float* src = kv_all_f32 + ((size_t)row * total_heads + idx) * 128;
    float v0 = src[tid];
    float v1 = src[tid + 64];

    if (is_k) {
        const float* kn = k_norm_all + (size_t)li * 128;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), kn[tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), kn[tid + 64]);
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        ergo_sincos(theta, s, c);
        ergo_rope_fwd(v0, v1, c, s);
    }

    const int pos  = row_pos[row];
    const int lid  = row_lane[row];
    const int slot = pos % kv_cap;
    __nv_bfloat16* base = (is_k ? ctx_k_all : ctx_v_all) + (size_t)li * layer_elem_stride;
    __nv_bfloat16* dst  = base + (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128;
    dst[tid]      = __float2bfloat16_rn(v0);
    dst[tid + 64] = __float2bfloat16_rn(v1);
}

// Fused packed QKV -> QK-norm + NeoX RoPE (`qkv_in` layout: [rows][(nq + 2*nkv) * 128]).
// Grid: (nq + 2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) ergo_dspark_blk_qkv_packed_neox(
    const float* __restrict__ qkv_in,    // [rows][(nq + 2*nkv) * 128]
    const float* __restrict__ q_norm_w,  // [128]
    const float* __restrict__ k_norm_w,  // [128]
    const float* __restrict__ inv_freq,  // [64]
    const int* __restrict__ row_pos,     // [rows]
    float* __restrict__ q_out,           // [rows][nq * 128]
    __nv_bfloat16* __restrict__ blk_k,   // [rows][nkv * 128]
    __nv_bfloat16* __restrict__ blk_v,   // [rows][nkv * 128]
    int rows, int nq, int nkv, float eps
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_in + ((size_t)row * total_h + head) * 128;
    float v0 = src[tid], v1 = src[tid + 64];

    if (head < nq + nkv) {
        const float* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), nw[tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), nw[tid + 64]);
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        ergo_sincos(theta, s, c);
        ergo_rope_fwd(v0, v1, c, s);
    }

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[tid]      = ergo_bf16_round(v0);
        dst[tid + 64] = ergo_bf16_round(v1);
    } else if (head < nq + nkv) {
        const int kvh = head - nq;
        __nv_bfloat16* dst = blk_k + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
    } else {
        const int kvh = head - nq - nkv;
        __nv_bfloat16* dst = blk_v + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
    }
}

// Fused packed SwiGLU (`gate_up` is [rows][2 * inter], writes `silu(gate) * up -> [rows][inter] bf16`).
// Grid: ceil(rows * inter / 256), Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_swiglu_packed_bf16(
    const float* __restrict__ gate_up, // [rows][2 * inter]
    __nv_bfloat16* __restrict__ out,   // [rows][inter]
    int rows, int inter
) {
    ERGO_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = rows * inter;
    if (idx >= total) return;
    const int r = idx / inter;
    const int c = idx - r * inter;
    const float g = gate_up[(size_t)r * (2 * inter) + c];
    const float u = gate_up[(size_t)r * (2 * inter) + inter + c];
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    out[idx] = __float2bfloat16_rn(__fmul_rn(s, u));
}

// Batched parallel Top-S base-logit extractor across ALL `blk` draft positions simultaneously!
// Ranks local candidates by post-`lane_hist` penalized score (so repeated tokens NEVER crowd out
// fresh candidates from each shard's shortlist!) while emitting RAW `base_l` for exact downstream
// `(base_l + dot)` Markov + penalty evaluation in `ergo_dspark_chain8_gpu`.
// Grid: blk, Block: 256. Zero .local stack frames.
extern "C" __global__ void __launch_bounds__(256) ergo_dspark_top_s_batch_pack(
    const float* __restrict__ logits0,       // [blk][ld] F32 base logits (before Markov)
    uint2* __restrict__ out_pack,            // [blk * s_loc] uint2 {gid, raw_float_bits}
    int blk, int ld, int v0, int vn, int s_loc,
    const int* __restrict__ lane_hist_base,  // nullable [max_lanes][vn] i32
    const int* __restrict__ blk_lane,        // nullable [blk] i32
    const int* __restrict__ pen_bits         // nullable [3] i32 = {rep_bits, freq_bits, pres_bits}
) {
    ERGO_PDL_ENTRY();
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ int   sm_hist[32];
    __shared__ float sm_cut;
    __shared__ int   sm_cnt;
    __shared__ int   sm_best_c;

    const int k = blockIdx.x;
    if (k >= blk) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits0 + (size_t)k * ld;
    uint2* dst = out_pack + (size_t)k * s_loc;

    float rep_pen = 1.0f, freq_pen = 0.0f, pres_pen = 0.0f;
    if (pen_bits != nullptr) {
        rep_pen  = __int_as_float(pen_bits[0]);
        freq_pen = __int_as_float(pen_bits[1]);
        pres_pen = __int_as_float(pen_bits[2]);
    }
    const bool has_pen = (lane_hist_base != nullptr && blk_lane != nullptr)
        && (rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f);
    const int* lh = has_pen ? (lane_hist_base + (size_t)blk_lane[k] * vn) : nullptr;

    auto score_of = [&](int c, float raw) -> float {
        return has_pen ? ergo_penalize_one(raw, lh[c], rep_pen, freq_pen, pres_pen) : raw;
    };

    if (tid < 32) sm_hist[tid] = 0;
    for (int i = tid; i < s_loc; i += 256) {
        dst[i] = make_uint2(0xFFFFFFFFu, __float_as_uint(-INFINITY));
    }

    float bv = -INFINITY;
    int   bi = 0x7FFFFFFF;
    for (int c = tid; c < vn; c += 256) {
        const float v = score_of(c, lr[c]);
        if (v > bv || (v == bv && c < bi)) { bv = v; bi = c; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        sm_v[0] = mv;
        sm_best_c = (mi == 0x7FFFFFFF) ? 0 : mi;
        sm_cnt = 1;
        if (s_loc > 0 && vn > 0) {
            dst[0] = make_uint2((uint32_t)(v0 + sm_best_c), __float_as_uint(lr[sm_best_c]));
        }
    }
    __syncthreads();
    const float max_v = sm_v[0];
    const int best_c = sm_best_c;

    if (vn <= s_loc) {
        for (int c = tid; c < vn; c += 256) {
            dst[c] = make_uint2((uint32_t)(v0 + c), __float_as_uint(lr[c]));
        }
        return;
    }

    for (int c = tid; c < vn; c += 256) {
        if (c == best_c) continue;
        const float gap = max_v - score_of(c, lr[c]);
        const int b = (gap < 15.5f) ? max(0, min(30, (int)(gap * 2.0f))) : 31;
        atomicAdd(&sm_hist[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 1, b_full = -1;
        for (int b = 0; b < 31; ++b) {
            if (cum + sm_hist[b] <= s_loc) {
                cum += sm_hist[b];
                b_full = b;
            } else {
                break;
            }
        }
        sm_cut = (b_full >= 0) ? (max_v - 0.5f * (float)(b_full + 1)) : (max_v + 1.0f);
        sm_hist[31] = b_full;
    }
    __syncthreads();

    // Pass 4A: Emit ALL strictly-qualifying bins (`<= s_loc` total -> zero highest-logit drops!).
    const float cut_strict = sm_cut;
    const int   b_full     = sm_hist[31];
    if (b_full >= 0) {
        for (int c = tid; c < vn; c += 256) {
            if (c == best_c) continue;
            const float raw = lr[c];
            const float v = score_of(c, raw);
            if (v >= cut_strict) {
                const int idx = atomicAdd(&sm_cnt, 1);
                if (idx < s_loc) {
                    dst[idx] = make_uint2((uint32_t)(v0 + c), __float_as_uint(raw));
                }
            }
        }
    }
    __syncthreads();

    // Pass 4B: Fill remaining slots from the boundary bin (`b_full + 1`) so all `s_loc` slots are 100% populated!
    if (sm_cnt < s_loc) {
        const float cut_part = (b_full < 30) ? (max_v - 0.5f * (float)(b_full + 2)) : -INFINITY;
        for (int c = tid; c < vn; c += 256) {
            if (c == best_c) continue;
            const float raw = lr[c];
            const float v = score_of(c, raw);
            if (v < cut_strict && v >= cut_part) {
                const int idx = atomicAdd(&sm_cnt, 1);
                if (idx < s_loc) {
                    dst[idx] = make_uint2((uint32_t)(v0 + c), __float_as_uint(raw));
                }
            }
        }
    }
}

// Persistent 1-CTA 8-step DSpark Chain Kernel (ZERO mid-loop syncs, ZERO per-step RDMA RTTs!).
// Runs on Rank 0 with full replicated `w2` [V_full][rank] BF16 (134 MB) + full `hist_full` [V_full] i32 (1 MB):
//   - For each position k = 0..blk-1:
//     1. Confidence head `sigmoid(dot(conf_w, [h_bf16[k] || w1[prev]]) + conf_b)` + survival truncation `tau`
//     2. Markov adjustment `base_l + dot(w2[gid], w1[prev])` across all `world * s_loc <= 512` candidates
//     3. Exact prefix-delta penalties (`hist_full[gid] + #{j < k : drafted[j] == gid}`)
//     4. Greedy deterministic argmax OR exact sampled top-k/top-p/min-p draw + sparse prob emission!
// Grid: 1, Block: 256 (8 warps). Zero .local stack frames!
__device__ __forceinline__ float ergo_gpu_u01(unsigned long long seed, int step_k) {
    unsigned long long z = seed ^ ((unsigned long long)(step_k + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

extern "C" __global__ void __launch_bounds__(256) ergo_dspark_chain8_gpu(
    const uint2* __restrict__ all_cand,    // [world][blk][s_loc] uint2 {gid, raw_base_logit_bits}
    const __nv_bfloat16* __restrict__ h,   // [blk][H] post-norm draft hidden
    const __nv_bfloat16* __restrict__ w1,  // [V_full][rank] BF16
    const __nv_bfloat16* __restrict__ w2,  // [V_full][rank] BF16 (replicated on Rank 0)
    const float* __restrict__ conf_w,      // [H + rank] F32
    float conf_b,
    const int* __restrict__ hist_full,     // [V_full] i32 (nullable if no penalties)
    int anchor_tok, int blk, int world, int s_loc, int H, int rank,
    float tau, float rep_pen, float freq_pen, float pres_pen,
    float inv_temp, float top_p, int top_k, float min_p, unsigned long long rng_seed,
    int* __restrict__ out_hdr,             // [64]: [len_a, len_b, len_c, 0, a[0..16), b[0..16), c[0..16), ...]
    float* __restrict__ out_confs,         // [16] Branch-A per-step confidence probs
    uint2* __restrict__ out_sparse,        // [16][64] uint2 {gid, prob_bits} (slots 0..7=A, 8..11=B, 12..15=C)
    int* __restrict__ out_sparse_cnt,      // [16] sparse counts per slot
    int tree_budget                        // 0 = pure linear, >=5 = fixed-budget 3-branch tree (1+LA+LB+LC <= tree_budget)
) {
    ERGO_PDL_ENTRY();
    __shared__ float s_w1[256];
    __shared__ int   s_cid[2048];
    __shared__ float s_cval[2048];
    __shared__ float s_cunpen[2048];
    __shared__ float s_cprob[2048];
    __shared__ int   s_drafted[16];
    __shared__ int   s_prev;
    __shared__ int   s_stop;
    __shared__ int   s_done_sel;
    __shared__ int   s_kept;
    __shared__ float s_cum_p;
    __shared__ float s_p_max;
    __shared__ float s_surv;
    __shared__ int   s_cap_a;
    __shared__ int   s_cap_b;
    __shared__ int   s_cap_c;
    __shared__ int   s_b0;
    __shared__ int   s_c0;
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ int   sm_idx[8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_cand = min(2048, world * s_loc);
    const bool has_pen = (hist_full != nullptr) && (rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f);
    const int d_max = (tree_budget >= 5) ? min(blk, min(11, tree_budget - 1)) : min(blk, 15);

    if (tid < 16 && out_sparse_cnt != nullptr) {
        out_sparse_cnt[tid] = 0;
    }
    if (tid == 0) {
        out_hdr[0] = 0;
        out_hdr[1] = 0;
        out_hdr[2] = 0;
        out_hdr[3] = 0;
        s_cap_a = d_max;
        s_cap_b = 0;
        s_cap_c = 0;
        s_b0 = 0;
        s_c0 = 0;
    }
    __syncthreads();

    for (int branch = 0; branch < 3; ++branch) {
        int k_start = 0;
        int hdr_len_idx = branch;
        int hdr_tok_base = 4 + branch * 16;
        int sp_slot_base = (branch == 0) ? 0 : ((branch == 1) ? 8 : 12);
        unsigned long long br_seed = rng_seed;

        if (branch == 0) {
            if (tid == 0) {
                s_prev = anchor_tok;
                s_stop = 0;
                s_surv = 1.0f;
            }
            __syncthreads();
        } else if (branch == 1) {
            if (s_cap_b <= 0) break;
            if (tid == 0) {
                out_hdr[20] = s_b0;
                out_hdr[1]  = 1;
                s_drafted[0] = s_b0;
                s_prev = s_b0;
                s_stop = (s_cap_b <= 1) ? 1 : 0;
                s_surv = 1.0f;
            }
            __syncthreads();
            k_start = 1;
            br_seed = rng_seed ^ 0x5EC7B0027E11D5A2ULL;
        } else {
            if (s_cap_c <= 0) continue;
            if (tid == 0) {
                out_hdr[36] = s_c0;
                out_hdr[2]  = 1;
                s_drafted[0] = s_c0;
                s_prev = s_c0;
                s_stop = (s_cap_c <= 1) ? 1 : 0;
                s_surv = 1.0f;
            }
            __syncthreads();
            k_start = 1;
            br_seed = rng_seed ^ 0x5EC7C004B39281D5ULL;
        }

        for (int k = k_start; k < blk; ++k) {
            const int cur_cap = (branch == 0) ? s_cap_a : ((branch == 1) ? s_cap_b : s_cap_c);
            if (s_stop || k >= cur_cap) break;
            const int prev = s_prev;

            for (int d = tid; d < rank; d += 256) {
                s_w1[d] = __bfloat162float(w1[(size_t)prev * rank + d]);
            }
            __syncthreads();

            const __nv_bfloat16* hk = h + (size_t)k * H;
            float c_acc = 0.0f;
            for (int i = tid; i < H; i += 256) {
                c_acc = __fmaf_rn(__bfloat162float(hk[i]), conf_w[i], c_acc);
            }
            for (int i = tid; i < rank; i += 256) {
                c_acc = __fmaf_rn(s_w1[i], conf_w[H + i], c_acc);
            }
            const float c_sum = ergo_block_sum256(c_acc);
            if (tid == 0) {
                const float z = __fadd_rn(c_sum, conf_b);
                const float p_conf = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z)));
                if (branch == 0 && k < 16) out_confs[k] = p_conf;
                if (k == 0) {
                    // Deterministic pre-draw fast-reject gate (`conf_0 < 0.08`): falls straight back to M=1 decode!
                    if (tau > 0.0f && p_conf < 0.08f) {
                        s_stop = 1;
                    }
                } else {
                    s_surv = __fmul_rn(s_surv, p_conf);
                    if (tau > 0.0f && s_surv < tau) {
                        s_stop = 1;
                    }
                }
            }
            __syncthreads();
            if (s_stop) break;

            for (int c = warp; c < n_cand; c += 8) {
                const int rk = c / s_loc;
                const int li = c - rk * s_loc;
                const uint2 entry = all_cand[((size_t)rk * blk + k) * s_loc + li];
                const int gid = (int)entry.x;
                float val = -INFINITY;
                float unpen = -INFINITY;
                if (gid >= 0) {
                    const float base_l = __uint_as_float(entry.y);
                    const __nv_bfloat16* w2r = w2 + (size_t)gid * rank;
                    float dot = 0.0f;
                    for (int d = lane; d < rank; d += 32) {
                        dot = __fmaf_rn(__bfloat162float(w2r[d]), s_w1[d], dot);
                    }
                    dot = ergo_warp_sum(dot);
                    if (lane == 0) {
                        unpen = __fadd_rn(base_l, dot);
                        val = unpen;
                        if (has_pen) {
                            int cnt = hist_full[gid];
                            for (int j = 0; j < k; ++j) {
                                if (s_drafted[j] == gid) cnt += 1;
                            }
                            val = ergo_penalize_one(val, cnt, rep_pen, freq_pen, pres_pen);
                        }
                    }
                }
                if (lane == 0) {
                    s_cid[c]    = gid;
                    s_cval[c]   = val;
                    s_cunpen[c] = unpen;
                }
            }
            __syncthreads();

            if (k > 0 && has_pen && tau > 0.0f) {
                float mu = -INFINITY;
                for (int c = tid; c < n_cand; c += 256) {
                    if (s_cid[c] >= 0) mu = fmaxf(mu, fmaxf(s_cunpen[c], s_cval[c]));
                }
                mu = ergo_warp_max(mu);
                if (lane == 0) sm_v[warp] = mu;
                __syncthreads();
                if (tid == 0) {
                    float m0 = sm_v[0];
                    #pragma unroll
                    for (int w = 1; w < 8; ++w) m0 = fmaxf(m0, sm_v[w]);
                    sm_v[0] = m0;
                }
                __syncthreads();
                const float m_ref = sm_v[0];
                const float it_p = (inv_temp > 0.0f) ? inv_temp : 1.0f;
                float zu = 0.0f, zp = 0.0f;
                for (int c = tid; c < n_cand; c += 256) {
                    if (s_cid[c] >= 0) {
                        zu = __fadd_rn(zu, expf(__fmul_rn(__fsub_rn(s_cunpen[c], m_ref), it_p)));
                        zp = __fadd_rn(zp, expf(__fmul_rn(__fsub_rn(s_cval[c],   m_ref), it_p)));
                    }
                }
                const float tot_zu = ergo_block_sum256(zu);
                __syncthreads();
                const float tot_zp = ergo_block_sum256(zp);
                if (tid == 0) {
                    const float rho = (tot_zu > 1e-20f) ? fminf(1.0f, fmaxf(0.25f, __fdiv_rn(tot_zp, tot_zu))) : 1.0f;
                    s_surv = __fmul_rn(s_surv, rho);
                    if (s_surv < tau) s_stop = 1;
                }
                __syncthreads();
                if (s_stop) break;
            }

            if (inv_temp <= 0.0f) {
                float bv = -INFINITY;
                int   bi = 0x7FFFFFFF;
                for (int c = tid; c < n_cand; c += 256) {
                    const int gid = s_cid[c];
                    const float v = s_cval[c];
                    if (gid >= 0 && (v > bv || (v == bv && gid < bi))) { bv = v; bi = gid; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
                __syncthreads();
                if (tid == 0) {
                    float mv = sm_v[0]; int mi = sm_i[0];
                    #pragma unroll
                    for (int w = 1; w < 8; ++w) {
                        if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
                    }
                    if (mi == 0x7FFFFFFF) mi = 0;
                    s_drafted[k]             = mi;
                    s_prev                   = mi;
                    out_hdr[hdr_tok_base + k]= mi;
                    out_hdr[hdr_len_idx]     = k + 1;
                    sm_v[0]                  = mv;
                }
                __syncthreads();

                // At root (branch == 0, k == 0) with fixed-budget tree enabled: deterministically select (L_A, L_B, L_C)
                if (branch == 0 && k == 0 && tree_budget >= 5) {
                    const int top1 = s_prev;
                    const float mv1 = sm_v[0];
                    float bv2 = -INFINITY; int bi2 = 0x7FFFFFFF;
                    for (int c = tid; c < n_cand; c += 256) {
                        const int gid = s_cid[c]; const float v = s_cval[c];
                        if (gid >= 0 && gid != top1 && (v > bv2 || (v == bv2 && gid < bi2))) { bv2 = v; bi2 = gid; }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv2, o);
                        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi2, o);
                        if (ov > bv2 || (ov == bv2 && oi < bi2)) { bv2 = ov; bi2 = oi; }
                    }
                    if (lane == 0) { sm_v[warp] = bv2; sm_i[warp] = bi2; }
                    __syncthreads();
                    if (tid == 0) {
                        float mv2 = sm_v[0]; int mi2 = sm_i[0];
                        #pragma unroll
                        for (int w = 1; w < 8; ++w) {
                            if (sm_v[w] > mv2 || (sm_v[w] == mv2 && sm_i[w] < mi2)) { mv2 = sm_v[w]; mi2 = sm_i[w]; }
                        }
                        sm_v[0] = mv2; sm_i[0] = mi2;
                    }
                    __syncthreads();
                    const float mv2 = sm_v[0];
                    const int top2 = sm_i[0];

                    float bv3 = -INFINITY; int bi3 = 0x7FFFFFFF;
                    for (int c = tid; c < n_cand; c += 256) {
                        const int gid = s_cid[c]; const float v = s_cval[c];
                        if (gid >= 0 && gid != top1 && gid != top2 && (v > bv3 || (v == bv3 && gid < bi3))) { bv3 = v; bi3 = gid; }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv3, o);
                        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi3, o);
                        if (ov > bv3 || (ov == bv3 && oi < bi3)) { bv3 = ov; bi3 = oi; }
                    }
                    if (lane == 0) { sm_v[warp] = bv3; sm_i[warp] = bi3; }
                    __syncthreads();
                    if (tid == 0) {
                        float mv3 = sm_v[0]; int top3 = sm_i[0];
                        #pragma unroll
                        for (int w = 1; w < 8; ++w) {
                            if (sm_v[w] > mv3 || (sm_v[w] == mv3 && sm_i[w] < top3)) { mv3 = sm_v[w]; top3 = sm_i[w]; }
                        }
                        const float margin_12 = mv1 - mv2;
                        if (top2 == 0x7FFFFFFF || margin_12 >= 2.5f) {
                            s_cap_a = d_max; s_cap_b = 0; s_cap_c = 0;
                        } else if (top3 == 0x7FFFFFFF || margin_12 >= 1.0f) {
                            const int lb = min(2, d_max / 3);
                            s_cap_a = d_max - lb; s_cap_b = lb; s_cap_c = 0;
                            s_b0 = top2;
                        } else {
                            const int lc = min(2, max(1, d_max - 5));
                            const int lb = 2;
                            s_cap_a = max(1, d_max - lb - lc); s_cap_b = lb; s_cap_c = lc;
                            s_b0 = top2; s_c0 = top3;
                        }
                    }
                    __syncthreads();
                }
            } else {
                float bv = -INFINITY;
                for (int c = tid; c < n_cand; c += 256) {
                    if (s_cid[c] >= 0) bv = fmaxf(bv, s_cval[c]);
                }
                bv = ergo_warp_max(bv);
                if (lane == 0) sm_v[warp] = bv;
                __syncthreads();
                if (tid == 0) {
                    float mv = sm_v[0];
                    #pragma unroll
                    for (int w = 1; w < 8; ++w) mv = fmaxf(mv, sm_v[w]);
                    sm_v[0] = mv;
                }
                __syncthreads();
                const float max_v = sm_v[0];

                float l_sum = 0.0f;
                for (int c = tid; c < n_cand; c += 256) {
                    float w = (s_cid[c] >= 0) ? expf(__fmul_rn(__fsub_rn(s_cval[c], max_v), inv_temp)) : 0.0f;
                    s_cprob[c] = w;
                    l_sum = __fadd_rn(l_sum, w);
                }
                const float tot_w = ergo_block_sum256(l_sum);
                const int m_cap = (top_k > 0 && top_k < 64) ? top_k : 64;
                const float inv_tot = (tot_w > 0.0f) ? (1.0f / tot_w) : 0.0f;
                const int sp_slot = sp_slot_base + k;

                if (tid == 0) {
                    s_done_sel = 0;
                    s_kept = 0;
                    s_cum_p = 0.0f;
                    s_p_max = 0.0f;
                }
                __syncthreads();

                for (int it = 0; it < m_cap; ++it) {
                    if (s_done_sel) break;
                    float bw = -1.0f;
                    int   bg = 0x7FFFFFFF;
                    int   bx = -1;
                    for (int c = tid; c < n_cand; c += 256) {
                        const int gid = s_cid[c];
                        const float w = s_cprob[c];
                        if (gid >= 0 && (w > bw || (w == bw && gid < bg))) {
                            bw = w; bg = gid; bx = c;
                        }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ow = __shfl_xor_sync(0xFFFFFFFFu, bw, o);
                        const int   og = __shfl_xor_sync(0xFFFFFFFFu, bg, o);
                        const int   ox = __shfl_xor_sync(0xFFFFFFFFu, bx, o);
                        if (ow > bw || (ow == bw && og < bg)) { bw = ow; bg = og; bx = ox; }
                    }
                    if (lane == 0) { sm_v[warp] = bw; sm_i[warp] = bg; sm_idx[warp] = bx; }
                    __syncthreads();
                    if (tid == 0) {
                        float best_w = sm_v[0];
                        int   best_gid = sm_i[0];
                        int   best_idx = sm_idx[0];
                        #pragma unroll
                        for (int w = 1; w < 8; ++w) {
                            if (sm_v[w] > best_w || (sm_v[w] == best_w && sm_i[w] < best_gid)) {
                                best_w = sm_v[w]; best_gid = sm_i[w]; best_idx = sm_idx[w];
                            }
                        }
                        if (best_idx < 0 || best_w <= 0.0f) {
                            s_done_sel = 1;
                        } else {
                            s_cprob[best_idx] = -1.0f;
                            const float pn = best_w * inv_tot;
                            const int kept = s_kept;
                            if (kept == 0) s_p_max = pn;
                            if (min_p > 0.0f && kept > 0 && pn < min_p * s_p_max) {
                                s_done_sel = 1;
                            } else {
                                out_sparse[(size_t)sp_slot * 64 + kept] = make_uint2((uint32_t)best_gid, __float_as_uint(best_w));
                                s_cum_p += pn;
                                s_kept = kept + 1;
                                if (top_p < 1.0f && s_cum_p >= top_p) s_done_sel = 1;
                            }
                        }
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    const int kept = s_kept;
                    float sum_kept = 0.0f;
                    for (int i = 0; i < kept; ++i) {
                        sum_kept += __uint_as_float(out_sparse[(size_t)sp_slot * 64 + i].y);
                    }
                    const float inv_k = (sum_kept > 0.0f) ? (1.0f / sum_kept) : 1.0f;
                    for (int i = 0; i < kept; ++i) {
                        const float pi = __uint_as_float(out_sparse[(size_t)sp_slot * 64 + i].y) * inv_k;
                        out_sparse[(size_t)sp_slot * 64 + i].y = __float_as_uint(pi);
                    }

                    // STRICT PRE-DRAW DETERMINISTIC GATING AT ROOT (`branch == 0 && k == 0`):
                    if (branch == 0 && k == 0 && tree_budget >= 5) {
                        const float p0_max = (kept > 0) ? __uint_as_float(out_sparse[0].y) : 1.0f;
                        if (kept < 2 || p0_max >= 0.65f) {
                            s_cap_a = d_max; s_cap_b = 0; s_cap_c = 0;
                        } else if (kept < 3 || p0_max >= 0.42f) {
                            const int lb = min(2, d_max / 3);
                            s_cap_a = d_max - lb; s_cap_b = lb; s_cap_c = 0;
                        } else {
                            const int lc = min(2, max(1, d_max - 5));
                            const int lb = 2;
                            s_cap_a = max(1, d_max - lb - lc); s_cap_b = lb; s_cap_c = lc;
                        }
                    }

                    const float u = ergo_gpu_u01(br_seed, k);
                    float cdf = 0.0f;
                    int picked = (kept > 0) ? (int)out_sparse[(size_t)sp_slot * 64].x : 0;
                    for (int i = 0; i < kept; ++i) {
                        cdf += __uint_as_float(out_sparse[(size_t)sp_slot * 64 + i].y);
                        if (u < cdf || i + 1 == kept) {
                            picked = (int)out_sparse[(size_t)sp_slot * 64 + i].x;
                            break;
                        }
                    }
                    s_drafted[k]              = picked;
                    s_prev                    = picked;
                    out_hdr[hdr_tok_base + k] = picked;
                    out_hdr[hdr_len_idx]      = k + 1;
                    out_sparse_cnt[sp_slot]   = kept;

                    // Duplicate-free without-replacement sibling draws `b0 ~ norm(sp0 \ {a0})` & `c0 ~ norm(sp0 \ {a0, b0})`!
                    if (branch == 0 && k == 0 && s_cap_b > 0) {
                        float sum_b = 0.0f;
                        int kb = 0;
                        for (int i = 0; i < kept; ++i) {
                            const uint2 e = out_sparse[i];
                            const float pr = __uint_as_float(e.y);
                            if ((int)e.x != picked && pr > 0.0f) {
                                out_sparse[8 * 64 + kb] = e;
                                sum_b += pr;
                                kb += 1;
                            }
                        }
                        if (kb > 0 && sum_b > 1e-12f) {
                            const float inv_b = 1.0f / sum_b;
                            const float ub = ergo_gpu_u01(rng_seed ^ 0x5EC7B0012B4A91C3ULL, 0);
                            float cdf_b = 0.0f;
                            int pick_b = (int)out_sparse[8 * 64].x;
                            bool done_b = false;
                            for (int i = 0; i < kb; ++i) {
                                const float pb = __uint_as_float(out_sparse[8 * 64 + i].y) * inv_b;
                                out_sparse[8 * 64 + i].y = __float_as_uint(pb);
                                cdf_b += pb;
                                if (!done_b && (ub < cdf_b || i + 1 == kb)) {
                                    pick_b = (int)out_sparse[8 * 64 + i].x;
                                    done_b = true;
                                }
                            }
                            s_b0 = pick_b;
                            out_sparse_cnt[8] = kb;
                        } else {
                            s_cap_b = 0;
                            s_cap_c = 0;
                        }

                        if (s_cap_c > 0) {
                            float sum_c = 0.0f;
                            int kc = 0;
                            for (int i = 0; i < kept; ++i) {
                                const uint2 e = out_sparse[i];
                                const float pr = __uint_as_float(e.y);
                                if ((int)e.x != picked && (int)e.x != s_b0 && pr > 0.0f) {
                                    out_sparse[12 * 64 + kc] = e;
                                    sum_c += pr;
                                    kc += 1;
                                }
                            }
                            if (kc > 0 && sum_c > 1e-12f) {
                                const float inv_c = 1.0f / sum_c;
                                const float uc = ergo_gpu_u01(rng_seed ^ 0x5EC7C0039F8142E7ULL, 0);
                                float cdf_c = 0.0f;
                                int pick_c = (int)out_sparse[12 * 64].x;
                                bool done_c = false;
                                for (int i = 0; i < kc; ++i) {
                                    const float pc = __uint_as_float(out_sparse[12 * 64 + i].y) * inv_c;
                                    out_sparse[12 * 64 + i].y = __float_as_uint(pc);
                                    cdf_c += pc;
                                    if (!done_c && (uc < cdf_c || i + 1 == kc)) {
                                        pick_c = (int)out_sparse[12 * 64 + i].x;
                                        done_c = true;
                                    }
                                }
                                s_c0 = pick_c;
                                out_sparse_cnt[12] = kc;
                            } else {
                                s_cap_c = 0;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}
