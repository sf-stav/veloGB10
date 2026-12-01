// gpu_ling32/30_mla.cuh: Gated Multi-Head Latent Attention (7 layers + MTP L42 in inclusionAI/Ling-3.2-air).
//
// Exact reference: BailingMoeV3MultiLatentAttention + BailingMoeV3VLRotaryEmbedding (modeling_bailing_moe_v3_vl.py):
//   - num_heads = 32 (sharded cleanly across TP=1/2/3/4/6/8 -> H_local heads per rank)
//   - kv_lora_rank = 512, qk_nope_head_dim = 128, qk_rope_head_dim = 64 (qk_head_dim = 192), v_head_dim = 128
//   - rope_theta = 6,000,000, mrope_section = [8, 12, 12] (apply_video_rope layout [H+W=24, T=8, H+W=24, T=8])
//   - rope_interleave = true (default in BailingMoeV3Config)
//   - Compressed KV cache per MLA layer: [max_seq, 576] BF16 = [c_kv(512), k_pe(64)] (only 1,152 B/token/layer!)
//   - Head-wise sigmoid gate: attn_out[t, h, d] *= sigmoid(g_proj[t, h]) before dense projection.

// Helper: compute cos/sin for 3D M-RoPE position (pt, ph, pw) at rotary pair index p in [0, 32).
// apply_video_rope layout for mrope_section=[8, 12, 12]:
//   first half [0..32): indices 0..24 are H+W interleaved (even=H, odd=W), indices 24..32 are T.
//   second half [32..64): identical mirror (cat([freqs, freqs])).
__device__ __forceinline__ void l32_mrope_sincos(
        int pt, int ph, int pw, int p, float rope_theta, float* c_out, float* s_out) {
    // inv_freq[p] = rope_theta^(-2*p / 64)
    const float inv_f = powf(rope_theta, -(float)(2 * p) / 64.0f);
    int pos;
    if (p < 24) {
        pos = ((p & 1) == 0) ? ph : pw;
    } else {
        pos = pt;
    }
    const float angle = (float)pos * inv_f;
    __sincosf(angle, s_out, c_out);
}

// =============================================================================
// 1. MLA prep: apply 3D M-RoPE to Q_pe [M, H_local, 64] & K_pe [M, 64], RMSNorm c_kv [M, 512],
//    and write [c_kv_normed (512), k_pe_roped (64)] into compressed latent KV cache at pos_t!
//    `pos_3d`: [M, 3] i32 = (pt, ph, pw) per token (for text-only tokens pt=ph=pw=seq_pos).
//    grid: (M, 1), block: 512.
// =============================================================================
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv(
        __nv_bfloat16* __restrict__ q_full,           // [M, H_local, 192] (in-place RoPE on last 64 dims)
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, 576] = [c_kv(512), k_pe(64)]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        __nv_bfloat16* __restrict__ kv_cache,         // [max_seq, 576]
        const int* __restrict__ cache_pos,            // [M] write slot index
        const int* __restrict__ pos_3d,               // [M, 3] (pt, ph, pw)
        int M, int H_local, float eps, float rope_theta, int rope_interleave) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int slot = cache_pos[t];

    // 1. RMSNorm c_kv (512 dims) and write to kv_cache[slot, 0..512)
    __shared__ float s_w[16];
    const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
    const float wsum = l32_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 16) tot = s_w[tid];
    tot = l32_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    kv_cache[(size_t)slot * 576 + tid] = __float2bfloat16_rn(cv * inv * __bfloat162float(kv_a_norm[tid]));

    // 2. Apply M-RoPE to k_pe (64 dims) -> kv_cache[slot, 512..576)
    if (tid < 32) {
        float c, s;
        l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
        const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
        __nv_bfloat16* kpe_out = kv_cache + (size_t)slot * 576 + 512;
        if (rope_interleave) {
            const float x0 = __bfloat162float(kpe_in[2 * tid]);
            const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
            kpe_out[2 * tid]     = __float2bfloat16_rn(x0 * c - x1 * s);
            kpe_out[2 * tid + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(kpe_in[tid]);
            const float x1 = __bfloat162float(kpe_in[tid + 32]);
            kpe_out[tid]      = __float2bfloat16_rn(x0 * c - x1 * s);
            kpe_out[tid + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }

    // 3. Apply M-RoPE in-place to q_pe of every local head [H_local, 64]
    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

// =============================================================================
// 2. Weight-absorbed MLA query projection:
//    q_abs[t, h, r] = sum_{d=0..127} q_nope[t, h, d] * W_uk[h, d, r]  (r in 0..512)
//    And copies q_pe[t, h, 0..64) into q_abs[t, h, 512..576).
//    W_uk is stored in BF16 [H_local, 128, 512] (extracted from kv_b_proj K-rows).
//    grid: (H_local, M), block: 512 (1 thread per latent dim r in 0..512).
// =============================================================================
// Vectorized `uint2` (4x BF16) absorbed Q projection: grid (H_local, M, 1), block 128 (each thread owns 4 contiguous latent cols).
extern "C" __global__ __launch_bounds__(128) void ling32_mla_absorb_q(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, 128, 512]
        float* __restrict__ q_abs,                  // [M, H_local, 576]
        int M, int H_local) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> r = 4*tid .. 4*tid+3
    if (h >= H_local || t >= M) return;
    __shared__ float qn_sh[128];
    const __nv_bfloat16* qh = q_full + ((size_t)t * H_local + h) * 192;
    qn_sh[tid] = __bfloat162float(qh[tid]);
    __syncthreads();
    const uint2* wh = reinterpret_cast<const uint2*>(w_uk + (size_t)h * 128 * 512) + tid;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        const float qv = qn_sh[d];
        const uint2 wv = __ldg(wh + (size_t)d * 128);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 f0 = __bfloat1622float2(wb[0]);
        const float2 f1 = __bfloat1622float2(wb[1]);
        a0 = fmaf(qv, f0.x, a0);
        a1 = fmaf(qv, f0.y, a1);
        a2 = fmaf(qv, f1.x, a2);
        a3 = fmaf(qv, f1.y, a3);
    }
    float* dst = q_abs + ((size_t)t * H_local + h) * 576;
    *reinterpret_cast<float4*>(dst + tid * 4) = make_float4(a0, a1, a2, a3);
    if (tid < 64) {
        dst[512 + tid] = __bfloat162float(qh[128 + tid]);
    }
}

// =============================================================================
// 3. Absorbed MLA split-K causal attention (works for decode M=1, verify M=2..16, and prefill!):
//    Attends q_abs[t, h, 0..576) against kv_cache[0..kv_len_t, 0..576), accumulating weighted c_kv[0..512).
//    Split-K across `n_splits` partitions along sequence length for full SM occupancy at long context!
//    grid: (H_local, M, n_splits), block: 256 (8 warps; each thread tracks 2 dims of the 512-dim latent V).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_mla_attn_splitk(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const __nv_bfloat16* __restrict__ kv_cache,  // [max_seq, 576]
        const int* __restrict__ seq_lens,            // [M] inclusive causal length (pos + 1)
        float* __restrict__ partial_o,               // [M, H_local, n_splits, 512]
        float* __restrict__ partial_ml,              // [M, H_local, n_splits, 2] = {max, sum_exp}
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x; // 0..255
    if (h >= H_local || t >= M || sp >= n_splits) return;

    const int kv_len = seq_lens[t];
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s0 = sp * chunk;
    const int s1 = min(s0 + chunk, kv_len);

    __shared__ float q_sh[576];
    const float* qh = q_abs + ((size_t)t * H_local + h) * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qh[i];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f; // tid owns latent dims (tid, tid+256)
    __shared__ float s_red[2][8];

    for (int pos = s0; pos < s1; ++pos) {
        const int rb = pos & 1;
        const __nv_bfloat16* kv = kv_cache + (size_t)pos * 576;
        // Dot product over 576 dims across 256 threads
        float dot = q_sh[tid] * __bfloat162float(kv[tid])
                  + q_sh[tid + 256] * __bfloat162float(kv[tid + 256]);
        if (tid < 64) {
            dot = fmaf(q_sh[512 + tid], __bfloat162float(kv[512 + tid]), dot);
        }
        dot = l32_warp_sum(dot);
        if ((tid & 31) == 0) s_red[rb][tid >> 5] = dot;
        __syncthreads();
        float score = 0.0f;
        if (tid < 8) score = s_red[rb][tid];
        score = l32_warp_sum(score);
        if (tid == 0) s_red[rb][0] = score * scale;
        __syncthreads();
        const float sc = s_red[rb][0];

        const float m_new = fmaxf(m_run, sc);
        const float alpha = expf(m_run - m_new);
        const float p = expf(sc - m_new);
        o0 = fmaf(o0, alpha, p * __bfloat162float(kv[tid]));
        o1 = fmaf(o1, alpha, p * __bfloat162float(kv[tid + 256]));
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    const size_t base = (((size_t)t * H_local + h) * n_splits + sp);
    float* po = partial_o + base * 512;
    po[tid] = o0;
    po[tid + 256] = o1;
    if (tid == 0) {
        partial_ml[base * 2 + 0] = m_run;
        partial_ml[base * 2 + 1] = l_run;
    }
}

// =============================================================================
// 4. Coalesced `uint4` Split-K merge + W_uv V-projection + head-wise sigmoid gate:
//    Each warp (32 lanes) owns 1 output dim `d`, reading `W_uv[h, d, 0..512]` in TWO coalesced
//    128-bit `uint4` loads/lane (100% coalesced vs old stride-1024B uncoalesced reads!).
//    8 warps/CTA = 8 d-dims/CTA -> grid: (H_local, 16, M), block: 256 (64-512 blocks on 48 SMs!).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ling32_mla_merge_uv_gate(
        const float* __restrict__ partial_o,         // [M, H_local, n_splits, 512]
        const float* __restrict__ partial_ml,        // [M, H_local, n_splits, 2]
        const __nv_bfloat16* __restrict__ w_uv,      // [H_local, 128, 512]
        const __nv_bfloat16* __restrict__ g_head,    // [M, H_local] (head-wise gate logits, or nullptr)
        __half* __restrict__ out_f16,                // [M, H_local * 128]
        __nv_bfloat16* __restrict__ out_bf16,        // optional [M, H_local * 128]
        int M, int H_local, int n_splits) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int d_tile = blockIdx.y; // 0..15 (each tile = 8 d-rows)
    const int t = blockIdx.z;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5, lane = tid & 31;
    const int d = d_tile * 8 + warp;
    if (h >= H_local || t >= M || d >= 128) return;

    const size_t hb = ((size_t)t * H_local + h) * n_splits;
    __shared__ float m_global, inv_l;
    if (tid == 0) {
        float mg = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) mg = fmaxf(mg, partial_ml[(hb + sp) * 2 + 0]);
        float lg = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float m = partial_ml[(hb + sp) * 2 + 0];
            const float l = partial_ml[(hb + sp) * 2 + 1];
            if (l > 0.0f) lg += l * expf(m - mg);
        }
        m_global = mg;
        inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    __shared__ float olat[512];
    const float mg = m_global, il = inv_l;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int r = tid + k * 256;
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float m = partial_ml[(hb + sp) * 2 + 0];
            const float l = partial_ml[(hb + sp) * 2 + 1];
            if (l > 0.0f) acc = fmaf(partial_o[(hb + sp) * 512 + r], expf(m - mg), acc);
        }
        olat[r] = acc * il;
    }
    __syncthreads();

    // Warp-coalesced `uint4` dot product: 32 lanes x 2 uint4 = 512 BF16s!
    const uint4* wrow4 = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * 128 + d) * 512);
    float y = 0.0f;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx4 = step * 32 + lane;
        const int r0 = idx4 * 8;
        const uint4 wv = __ldg(wrow4 + idx4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 f0 = __bfloat1622float2(wb[0]);
        const float2 f1 = __bfloat1622float2(wb[1]);
        const float2 f2 = __bfloat1622float2(wb[2]);
        const float2 f3 = __bfloat1622float2(wb[3]);
        y = fmaf(olat[r0 + 0], f0.x, fmaf(olat[r0 + 1], f0.y, y));
        y = fmaf(olat[r0 + 2], f1.x, fmaf(olat[r0 + 3], f1.y, y));
        y = fmaf(olat[r0 + 4], f2.x, fmaf(olat[r0 + 5], f2.y, y));
        y = fmaf(olat[r0 + 6], f3.x, fmaf(olat[r0 + 7], f3.y, y));
    }
    y = l32_warp_sum(y);
    if (lane == 0) {
        if (g_head) {
            const float gl = __bfloat162float(g_head[(size_t)t * H_local + h]);
            y *= 1.0f / (1.0f + expf(-gl));
        }
        const size_t out_idx = ((size_t)t * H_local + h) * 128 + d;
        if (out_f16) out_f16[out_idx] = __float2half_rn(y);
        if (out_bf16) out_bf16[out_idx] = __float2bfloat16_rn(y);
    }
}

// =============================================================================
// 5. Phase 3 — Optional FP8 Latent KV Cache (`--kv-cache fp8`)
//    Stores compressed latent KV [max_seq, 576] as E4M3 u8 + per-slot FP32 scale [max_seq] (2x smaller!).
// =============================================================================
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_fp8(
        __nv_bfloat16* __restrict__ q_full,           // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        uint8_t* __restrict__ kv_cache_fp8,           // [max_seq, 576] E4M3
        float* __restrict__ kv_scale,                 // [max_seq] FP32
        const int* __restrict__ cache_pos,            // [M]
        const int* __restrict__ pos_3d,               // [M, 3]
        int M, int H_local, float eps, float rope_theta, int rope_interleave) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int slot = cache_pos[t];

    __shared__ float s_w[16];
    __shared__ float s_lat[576];
    const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
    const float wsum = l32_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float c_norm = cv * inv * __bfloat162float(kv_a_norm[tid]);
    s_lat[tid] = c_norm;

    if (tid < 32) {
        float c, s;
        l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
        const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
        if (rope_interleave) {
            const float x0 = __bfloat162float(kpe_in[2 * tid]);
            const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
            s_lat[512 + 2 * tid]     = x0 * c - x1 * s;
            s_lat[512 + 2 * tid + 1] = x1 * c + x0 * s;
        } else {
            const float x0 = __bfloat162float(kpe_in[tid]);
            const float x1 = __bfloat162float(kpe_in[tid + 32]);
            s_lat[512 + tid]      = x0 * c - x1 * s;
            s_lat[512 + tid + 32] = x1 * c + x0 * s;
        }
    }
    __syncthreads();

    // Per-slot max-abs scale over all 576 dims -> E4M3
    float lmax = fabsf(s_lat[tid]);
    if (tid < 64) lmax = fmaxf(lmax, fabsf(s_lat[512 + tid]));
    lmax = l32_warp_max(lmax);
    if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
    __syncthreads();
    float amax = (tid < 16) ? s_w[tid] : 0.0f;
    amax = l32_warp_max(amax);
    if (tid == 0) {
        const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        s_w[0] = sc;
        kv_scale[slot] = sc;
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_w[0];
    uint8_t* dst = kv_cache_fp8 + (size_t)slot * 576;
    dst[tid] = l32_f32_to_e4m3(s_lat[tid] * inv_sc);
    if (tid < 64) dst[512 + tid] = l32_f32_to_e4m3(s_lat[512 + tid] * inv_sc);

    // Apply M-RoPE in-place to q_pe
    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

__device__ __forceinline__ float l32_e4m3_to_f32(uint8_t b) {
    const uint32_t h2 = l32_e4m3x2((uint32_t)b);
    return __half2float(__ushort_as_half(h2 & 0xFFFFu));
}

// =============================================================================
// 5b. Wave 5 (C28) — Lossless Exponent-Window BF12 Latent KV Cache (`--kv-cache bf12`)
//     Per 576-dim token slot = 864 B payload (576 B sign+mantissa + 288 B packed 4-bit exp)
//     + 2 B metadata (`base_c | (base_k << 8)`): 866 B vs 1,152 B BF16 (-24.8%, 1.330x)!
//     15 full octaves bit-exact ([2^-14, 1.0] of max for c_kv and k_pe independently; <2^-14 -> 0).
// =============================================================================
__device__ __forceinline__ int l32_warp_max_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ uint8_t l32_bf16_sm(uint16_t b) {
    return (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
}
__device__ __forceinline__ uint32_t l32_bf16_code(uint16_t b, int base) {
    const int e = (int)((b >> 7) & 0xFFu);
    if (e < base) return 0u;
    const int c = e - base + 1;
    return (uint32_t)(c > 15 ? 15 : c);
}
__device__ __forceinline__ float l32_bf12_dec(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    const uint32_t bits = ((((sm & 0x80u) << 24) | ((sm & 0x7Fu) << 16) | ((base_m1 + code) << 23)) & nz);
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint16_t l32_bf12_dec_u16(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    return (uint16_t)((((sm & 0x80u) << 8) | (sm & 0x7Fu) | ((base_m1 + code) << 7)) & nz);
}
__device__ __forceinline__ uint2 l32_pack4_u16(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return make_uint2((uint32_t)a | ((uint32_t)b << 16), (uint32_t)c | ((uint32_t)d << 16));
}

// Device helper: pack 576 bf16 words in `s_b[576]` into `kv_bf12[slot * 864]` + `kv_base[slot]` (block 512).
__device__ __forceinline__ void l32_pack_slot_bf12(
        const uint16_t* s_b, int* s_emax, uint8_t* dst_slot, uint16_t* dst_base, int tid) {
    // 1. max exponent over c_kv[0..512)
    int ec = (int)((s_b[tid] >> 7) & 0xFFu);
    if (ec > 254) ec = 254;
    ec = l32_warp_max_i32(ec);
    if ((tid & 31) == 0) s_emax[tid >> 5] = ec;
    // 2. max exponent over k_pe[512..576) (first 2 warps)
    if (tid < 64) {
        int ek = (int)((s_b[512 + tid] >> 7) & 0xFFu);
        if (ek > 254) ek = 254;
        ek = l32_warp_max_i32(ek);
        if ((tid & 31) == 0) s_emax[16 + (tid >> 5)] = ek;
    }
    __syncthreads();
    if (tid < 16) {
        int v = s_emax[tid];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0x0000ffffu, v, off));
        if (tid == 0) {
            const int bc = (v > 14) ? (v - 14) : 1;
            const int ek_max = max(s_emax[16], s_emax[17]);
            const int bk = (ek_max > 14) ? (ek_max - 14) : 1;
            s_emax[0] = bc;
            s_emax[1] = bk;
            *dst_base = (uint16_t)((bc & 0xFF) | ((bk & 0xFF) << 8));
        }
    }
    __syncthreads();
    const int bc = s_emax[0];
    const int bk = s_emax[1];
    // Write sm bytes [0..512) + [512..576)
    dst_slot[tid] = l32_bf16_sm(s_b[tid]);
    if (tid < 64) dst_slot[512 + tid] = l32_bf16_sm(s_b[512 + tid]);
    // Write packed nibbles: c_kv [576..832) pairing (i, i+256), k_pe [832..864) pairing (512+j, 544+j)
    if (tid < 256) {
        const uint32_t c0 = l32_bf16_code(s_b[tid], bc);
        const uint32_t c1 = l32_bf16_code(s_b[tid + 256], bc);
        dst_slot[576 + tid] = (uint8_t)(c0 | (c1 << 4));
    }
    if (tid < 32) {
        const uint32_t k0 = l32_bf16_code(s_b[512 + tid], bk);
        const uint32_t k1 = l32_bf16_code(s_b[544 + tid], bk);
        dst_slot[832 + tid] = (uint8_t)(k0 | (k1 << 4));
    }
}

extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_bf12(
        __nv_bfloat16* __restrict__ q_full,           // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        uint8_t* __restrict__ kv_cache_bf12,          // [max_seq, 864]
        uint16_t* __restrict__ kv_base,               // [max_seq] (base_c | (base_k << 8))
        const int* __restrict__ cache_pos,            // [M]
        const int* __restrict__ pos_3d,               // [M, 3]
        int M, int H_local, float eps, float rope_theta, int rope_interleave) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int slot = cache_pos[t];

    __shared__ float s_w[16];
    __shared__ uint16_t s_b[576];
    __shared__ int s_emax[18];

    const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
    const float wsum = l32_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const __nv_bfloat16 cn_bf = __float2bfloat16_rn(cv * s_w[0] * __bfloat162float(kv_a_norm[tid]));
    s_b[tid] = __bfloat16_as_ushort(cn_bf);

    if (tid < 32) {
        float c, s;
        l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
        const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
        if (rope_interleave) {
            const float x0 = __bfloat162float(kpe_in[2 * tid]);
            const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
            s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
            s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
        } else {
            const float x0 = __bfloat162float(kpe_in[tid]);
            const float x1 = __bfloat162float(kpe_in[tid + 32]);
            s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
            s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
        }
    }
    __syncthreads();

    l32_pack_slot_bf12(s_b, s_emax, kv_cache_bf12 + (size_t)slot * 864, kv_base + slot, tid);

    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

// 4-Head Shared-KV, 64-thread (2-warp), coalesced uint32_t (128 B/warp), single-barrier BF12 MLA Split-K!
// Grid: (ceil(H_local / 4), M, n_splits), block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void ling32_mla_attn_splitk_bf12(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const uint8_t* __restrict__ kv_cache_bf12,   // [max_seq, 864]
        const uint16_t* __restrict__ kv_base,        // [max_seq]
        const int* __restrict__ seq_lens,            // [M]
        float* __restrict__ partial_o,               // [M, H_local, n_splits, 512]
        float* __restrict__ partial_ml,              // [M, H_local, n_splits, 2]
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    const int h0 = (int)blockIdx.x * 4;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x; // 0..63
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h0 >= H_local || t >= M || sp >= n_splits) return;
    const int nh_cta = min(4, H_local - h0);

    const int kv_len = seq_lens[t];
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s0 = sp * chunk;
    const int s1 = min(s0 + chunk, kv_len);

    __shared__ float q_sh[4][576];
    __shared__ float s_red[2][2][4]; // double-buffered by (pos & 1) -> 1 barrier per token!

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < nh_cta) {
            const float4* qh4 = reinterpret_cast<const float4*>(q_abs + ((size_t)t * H_local + (h0 + g)) * 576);
            float4* qs4 = reinterpret_cast<float4*>(q_sh[g]);
            for (int i = tid; i < 144; i += 64) qs4[i] = qh4[i];
        } else {
            float4* qs4 = reinterpret_cast<float4*>(q_sh[g]);
            for (int i = tid; i < 144; i += 64) qs4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    __syncthreads();

    float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o0[4][4], o1[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { o0[g][j] = 0.0f; o1[g][j] = 0.0f; }
    }

    const int d0 = tid * 4;
    for (int pos = s0; pos < s1; ++pos) {
        const uint8_t* kv = kv_cache_bf12 + (size_t)pos * 864;
        const uint32_t bck = (uint32_t)__ldg(kv_base + pos);
        const uint32_t bc_m1 = (bck & 0xFFu) - 1u;
        const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
        const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
        const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));

        float k0[4], k1[4];
        k0[0] = l32_bf12_dec( sm0        & 0xFFu,  ex        & 0xFu, bc_m1);
        k0[1] = l32_bf12_dec((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1);
        k0[2] = l32_bf12_dec((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1);
        k0[3] = l32_bf12_dec((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1);
        k1[0] = l32_bf12_dec( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1);
        k1[1] = l32_bf12_dec((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1);
        k1[2] = l32_bf12_dec((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1);
        k1[3] = l32_bf12_dec((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1);

        float dot[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 q0v = *reinterpret_cast<const float4*>(&q_sh[g][d0]);
            const float4 q1v = *reinterpret_cast<const float4*>(&q_sh[g][256 + d0]);
            float d = fmaf(q0v.x, k0[0], fmaf(q0v.y, k0[1], fmaf(q0v.z, k0[2], q0v.w * k0[3])));
            d = fmaf(q1v.x, k1[0], fmaf(q1v.y, k1[1], fmaf(q1v.z, k1[2], fmaf(q1v.w, k1[3], d))));
            dot[g] = d;
        }
        if (tid < 8) {
            const uint32_t bk_m1 = ((bck >> 8) & 0xFFu) - 1u;
            const uint32_t smk0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + d0));
            const uint32_t smk1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + d0));
            const uint32_t exk  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + d0));
            const float kk00 = l32_bf12_dec( smk0        & 0xFFu,  exk        & 0xFu, bk_m1);
            const float kk01 = l32_bf12_dec((smk0 >>  8) & 0xFFu, (exk >>  8) & 0xFu, bk_m1);
            const float kk02 = l32_bf12_dec((smk0 >> 16) & 0xFFu, (exk >> 16) & 0xFu, bk_m1);
            const float kk03 = l32_bf12_dec((smk0 >> 24) & 0xFFu, (exk >> 24) & 0xFu, bk_m1);
            const float kk10 = l32_bf12_dec( smk1        & 0xFFu, (exk >>  4) & 0xFu, bk_m1);
            const float kk11 = l32_bf12_dec((smk1 >>  8) & 0xFFu, (exk >> 12) & 0xFu, bk_m1);
            const float kk12 = l32_bf12_dec((smk1 >> 16) & 0xFFu, (exk >> 20) & 0xFu, bk_m1);
            const float kk13 = l32_bf12_dec((smk1 >> 24) & 0xFFu, (exk >> 28) & 0xFu, bk_m1);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 qk0v = *reinterpret_cast<const float4*>(&q_sh[g][512 + d0]);
                const float4 qk1v = *reinterpret_cast<const float4*>(&q_sh[g][544 + d0]);
                float d = dot[g];
                d = fmaf(qk0v.x, kk00, fmaf(qk0v.y, kk01, fmaf(qk0v.z, kk02, fmaf(qk0v.w, kk03, d))));
                d = fmaf(qk1v.x, kk10, fmaf(qk1v.y, kk11, fmaf(qk1v.z, kk12, fmaf(qk1v.w, kk13, d))));
                dot[g] = d;
            }
        }
        const int buf = pos & 1;
        #pragma unroll
        for (int g = 0; g < 4; ++g) dot[g] = l32_warp_sum(dot[g]);
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) s_red[buf][warp][g] = dot[g];
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = (s_red[buf][0][g] + s_red[buf][1][g]) * scale;
            const float m_new = fmaxf(m_run[g], sc);
            const float alpha = __expf(m_run[g] - m_new);
            const float p = __expf(sc - m_new);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[g][j] = fmaf(o0[g][j], alpha, p * k0[j]);
                o1[g][j] = fmaf(o1[g][j], alpha, p * k1[j]);
            }
            l_run[g] = fmaf(l_run[g], alpha, p);
            m_run[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < nh_cta) {
            const size_t base = (((size_t)t * H_local + (h0 + g)) * n_splits + sp);
            float* po = partial_o + base * 512;
            *reinterpret_cast<float4*>(po + d0) = make_float4(o0[g][0], o0[g][1], o0[g][2], o0[g][3]);
            *reinterpret_cast<float4*>(po + 256 + d0) = make_float4(o1[g][0], o1[g][1], o1[g][2], o1[g][3]);
            if (tid == 0) {
                partial_ml[base * 2 + 0] = m_run[g];
                partial_ml[base * 2 + 1] = l_run[g];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void ling32_mla_attn_splitk_fp8(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const uint8_t* __restrict__ kv_cache_fp8,    // [max_seq, 576]
        const float* __restrict__ kv_scale,          // [max_seq]
        const int* __restrict__ seq_lens,            // [M]
        float* __restrict__ partial_o,               // [M, H_local, n_splits, 512]
        float* __restrict__ partial_ml,              // [M, H_local, n_splits, 2]
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    if (h >= H_local || t >= M || sp >= n_splits) return;

    const int kv_len = seq_lens[t];
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s0 = sp * chunk;
    const int s1 = min(s0 + chunk, kv_len);

    __shared__ float q_sh[576];
    const float* qh = q_abs + ((size_t)t * H_local + h) * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qh[i];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    __shared__ float s_red[2][8];

    for (int pos = s0; pos < s1; ++pos) {
        const int rb = pos & 1;
        const uint8_t* kv = kv_cache_fp8 + (size_t)pos * 576;
        const float ks = kv_scale[pos];
        const float k0 = l32_e4m3_to_f32(kv[tid]) * ks;
        const float k1 = l32_e4m3_to_f32(kv[tid + 256]) * ks;
        float dot = q_sh[tid] * k0 + q_sh[tid + 256] * k1;
        if (tid < 64) {
            dot = fmaf(q_sh[512 + tid], l32_e4m3_to_f32(kv[512 + tid]) * ks, dot);
        }
        dot = l32_warp_sum(dot);
        if ((tid & 31) == 0) s_red[rb][tid >> 5] = dot;
        __syncthreads();
        float score = (tid < 8) ? s_red[rb][tid] : 0.0f;
        score = l32_warp_sum(score);
        if (tid == 0) s_red[rb][0] = score * scale;
        __syncthreads();
        const float sc = s_red[rb][0];

        const float m_new = fmaxf(m_run, sc);
        const float alpha = expf(m_run - m_new);
        const float p = expf(sc - m_new);
        o0 = fmaf(o0, alpha, p * k0);
        o1 = fmaf(o1, alpha, p * k1);
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    const size_t base = (((size_t)t * H_local + h) * n_splits + sp);
    float* po = partial_o + base * 512;
    po[tid] = o0;
    po[tid + 256] = o1;
    if (tid == 0) {
        partial_ml[base * 2 + 0] = m_run;
        partial_ml[base * 2 + 1] = l_run;
    }
}

// =============================================================================
// 6. Phase 3 — Tensor-Core Tiled Causal MLA Prefill (16 queries x 16 KV tiles, BF16 / FP8 / BF12 KV)
//    Writes directly into `partial_o` (with n_splits = 1) & `partial_ml = {m, l}` so
//    `ling32_mla_merge_uv_gate` completes V-projection + sigmoid gate unchanged!
//    grid: (H_local, ceil(M / 16), 1), block: 128 (4 warps).
//    KV_MODE: 0 = BF16, 1 = FP8, 2 = BF12.
// =============================================================================
template <int KV_MODE>
__device__ __forceinline__ void l32_mla_prefill_tc_body(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const __nv_bfloat16* __restrict__ kv_bf16,   // [max_seq, 576] if KV_MODE==0
        const uint8_t* __restrict__ kv_u8,           // [max_seq, 576] if FP8, [max_seq, 864] if BF12
        const float* __restrict__ kv_scale,          // [max_seq] if FP8
        const uint16_t* __restrict__ kv_base,        // [max_seq] if BF12
        const int* __restrict__ seq_lens,            // [M]
        float* __restrict__ partial_o,               // [M, H_local, 1, 512]
        float* __restrict__ partial_ml,              // [M, H_local, 1, 2]
        int M, int H_local, float scale) {
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * 16;
    if (h >= H_local || q0 >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int nq = min(16, M - q0);

    __shared__ __half Q_sh[16][576];      // 18,432 B
    __shared__ __half KV_sh[16][576];     // 18,432 B
    __shared__ float  S_red[4][16][16];   //  4,096 B
    __shared__ __half P_sh[16][16];       //    512 B
    __shared__ float  m_sh[16];
    __shared__ float  l_sh[16];
    __shared__ float  alpha_sh[16];
    __shared__ int    qlen_sh[16];

    if (tid < 16) {
        qlen_sh[tid] = (tid < nq) ? seq_lens[q0 + tid] : 0;
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }
    for (int idx = tid; idx < 16 * 576; idx += 128) {
        const int r = idx / 576, c = idx % 576;
        const float v = (r < nq) ? q_abs[((size_t)(q0 + r) * H_local + h) * 576 + c] : 0.0f;
        Q_sh[r][c] = __float2half_rn(v);
    }
    __syncthreads();

    int max_kv = 0;
    for (int r = 0; r < nq; ++r) max_kv = max(max_kv, qlen_sh[r]);

    // Each warp owns 128 output latent columns (16 n8 tiles -> 64 fp32 accumulators in registers!)
    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    auto pack_h2 = [](__half a, __half b) -> uint32_t {
        __half2 h2 = __halves2half2(a, b);
        return *reinterpret_cast<uint32_t*>(&h2);
    };

    for (int k0 = 0; k0 < max_kv; k0 += 16) {
        const int nk = min(16, max_kv - k0);
        // Load KV tile [16, 576] into KV_sh
        if constexpr (KV_MODE == 2) {
            auto pack4_h = [](float a, float b, float c, float d) -> uint2 {
                __half2 h0 = __floats2half2_rn(a, b);
                __half2 h1 = __floats2half2_rn(c, d);
                return make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            };
            const uint2 z2 = make_uint2(0u, 0u);
            // c_kv [16, 512]: 16 * 64 = 1024 uint32_t-pairs / 128 threads = exactly 8 iters, zero div/mod!
            #pragma unroll 4
            for (int idx = tid; idx < 1024; idx += 128) {
                const int r = idx >> 6;
                const int d0 = (idx & 63) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(k0 + r) * 864;
                    const uint32_t bc_m1 = ((uint32_t)__ldg(kv_base + k0 + r) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));
                    u0 = pack4_h(
                        l32_bf12_dec( sm0        & 0xFFu,  ex        & 0xFu, bc_m1),
                        l32_bf12_dec((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1),
                        l32_bf12_dec((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1),
                        l32_bf12_dec((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1));
                    u1 = pack4_h(
                        l32_bf12_dec( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1),
                        l32_bf12_dec((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1),
                        l32_bf12_dec((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1),
                        l32_bf12_dec((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][d0]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][256 + d0]) = u1;
            }
            // k_pe [16, 64]: 16 * 8 = 128 uint32_t-pairs = exactly 1 step per thread!
            {
                const int r = tid >> 3;
                const int j = (tid & 7) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(k0 + r) * 864;
                    const uint32_t bk_m1 = (((uint32_t)__ldg(kv_base + k0 + r) >> 8) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + j));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + j));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + j));
                    u0 = pack4_h(
                        l32_bf12_dec( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                        l32_bf12_dec((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                        l32_bf12_dec((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                        l32_bf12_dec((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                    u1 = pack4_h(
                        l32_bf12_dec( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                        l32_bf12_dec((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                        l32_bf12_dec((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                        l32_bf12_dec((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][512 + j]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][544 + j]) = u1;
            }
        } else if constexpr (KV_MODE == 0) {
            // Coalesced 128-bit uint4 BF16 load -> FP16 tile (16 * 72 = 1152 uint4 / 128 = 9 iters, zero div/mod!)
            #pragma unroll 3
            for (unsigned int idx = (unsigned int)tid; idx < 1152u; idx += 128u) {
                const unsigned int r = idx / 72u;
                const unsigned int c8 = (idx - r * 72u) * 8u;
                uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
                if ((int)r < nk) {
                    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(kv_bf16 + (size_t)(k0 + r) * 576 + c8));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                    const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
                    const float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
                    __half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f1.x, f1.y);
                    __half2 h2 = __floats2half2_rn(f2.x, f2.y), h3 = __floats2half2_rn(f3.x, f3.y);
                    out4 = make_uint4(
                        *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                        *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
                }
                *reinterpret_cast<uint4*>(&KV_sh[r][c8]) = out4;
            }
        } else {
            for (int idx = tid; idx < 16 * 576; idx += 128) {
                const int r = idx / 576, c = idx - r * 576;
                float v = 0.0f;
                if (r < nk) {
                    v = l32_e4m3_to_f32(kv_u8[(size_t)(k0 + r) * 576 + c]) * kv_scale[k0 + r];
                }
                KV_sh[r][c] = __float2half_rn(v);
            }
        }
        __syncthreads();

        // 1. S[16, 16] = Q_sh[16, 576] @ KV_sh[16, 576]^T (4 warps split the 36 k16 steps: 9 steps/warp!)
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_start = warp * 9 * 16;
        const int k_end = k_start + 9 * 16;
        for (int kk = k_start; kk < k_end; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid + 8][kk + 8 + 2 * tig]);
            // B = KV_sh^T: col `gid` of B[16, 8] = row `gid` of KV_sh[16, 576]!
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid][kk + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid][kk + 8 + 2 * tig]);
            l32_mma_f16(s0, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid + 8][kk + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid + 8][kk + 8 + 2 * tig]);
            l32_mma_f16(s1, a0, a1, a2, a3, b10, b11);
        }
        S_red[warp][gid][2 * tig]         = s0[0];
        S_red[warp][gid][2 * tig + 1]     = s0[1];
        S_red[warp][gid + 8][2 * tig]     = s0[2];
        S_red[warp][gid + 8][2 * tig + 1] = s0[3];
        S_red[warp][gid][8 + 2 * tig]     = s1[0];
        S_red[warp][gid][8 + 2 * tig + 1] = s1[1];
        S_red[warp][gid + 8][8 + 2 * tig]     = s1[2];
        S_red[warp][gid + 8][8 + 2 * tig + 1] = s1[3];
        __syncthreads();

        // 2. Online softmax over the 16 scores of each query row (threads 0..15 handle rows 0..15)
        if (tid < 16) {
            const int qr = tid;
            const int ql = qlen_sh[qr];
            float row_s[16];
            float rmax = m_sh[qr];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int kp = k0 + c;
                if (qr < nq && kp < ql) {
                    const float sc = (S_red[0][qr][c] + S_red[1][qr][c] + S_red[2][qr][c] + S_red[3][qr][c]) * scale;
                    row_s[c] = sc;
                    rmax = fmaxf(rmax, sc);
                } else {
                    row_s[c] = -1e30f;
                }
            }
            const float m_old = m_sh[qr];
            const float alpha = (rmax > -1e29f) ? expf(m_old - rmax) : 1.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (row_s[c] > -1e29f) ? expf(row_s[c] - rmax) : 0.0f;
                P_sh[qr][c] = __float2half_rn(p);
                l_add += p;
            }
            m_sh[qr] = rmax;
            l_sh[qr] = l_sh[qr] * alpha + l_add;
            alpha_sh[qr] = alpha;
        }
        __syncthreads();

        // 3. Rescale O_acc and accumulate P_sh[16, 16] @ KV_sh[16, 512] on Tensor Cores!
        const float aa = alpha_sh[gid];
        const float ab = alpha_sh[gid + 8];
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&P_sh[gid][2 * tig]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&P_sh[gid + 8][2 * tig]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&P_sh[gid][8 + 2 * tig]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&P_sh[gid + 8][8 + 2 * tig]);
        const int col_base = warp * 128;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= aa; o_acc[j][1] *= aa;
            o_acc[j][2] *= ab; o_acc[j][3] *= ab;
            const int col = col_base + j * 8 + gid;
            const uint32_t b0 = pack_h2(KV_sh[2 * tig][col], KV_sh[2 * tig + 1][col]);
            const uint32_t b1 = pack_h2(KV_sh[8 + 2 * tig][col], KV_sh[9 + 2 * tig][col]);
            l32_mma_f16(o_acc[j], p0, p1, p2, p3, b0, b1);
        }
        __syncthreads();
    }

    // Write directly to partial_o (n_splits = 1) & partial_ml
    const int col_base = warp * 128;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = col_base + j * 8 + 2 * tig;
        if (gid < nq) {
            float* po = partial_o + ((size_t)(q0 + gid) * H_local + h) * 512;
            po[c0]     = o_acc[j][0];
            po[c0 + 1] = o_acc[j][1];
        }
        if (gid + 8 < nq) {
            float* po = partial_o + ((size_t)(q0 + gid + 8) * H_local + h) * 512;
            po[c0]     = o_acc[j][2];
            po[c0 + 1] = o_acc[j][3];
        }
    }
    if (tid < nq) {
        const size_t base = ((size_t)(q0 + tid) * H_local + h) * 2;
        partial_ml[base + 0] = m_sh[tid];
        partial_ml[base + 1] = l_sh[tid];
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_prefill_tc(
        const float* __restrict__ q_abs, const __nv_bfloat16* __restrict__ kv_cache,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc_body<0>(q_abs, kv_cache, nullptr, nullptr, nullptr, seq_lens, partial_o, partial_ml, M, H_local, scale);
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_prefill_tc_fp8(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_fp8, const float* __restrict__ kv_scale,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc_body<1>(q_abs, nullptr, kv_cache_fp8, kv_scale, nullptr, seq_lens, partial_o, partial_ml, M, H_local, scale);
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_prefill_tc_bf12(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_bf12, const uint16_t* __restrict__ kv_base,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc_body<2>(q_abs, nullptr, kv_cache_bf12, nullptr, kv_base, seq_lens, partial_o, partial_ml, M, H_local, scale);
}

// =============================================================================
// 6a. Blackwell 64-Query Flattened Shared-KV BF16-MMA Split-K Causal MLA Prefill!
//     Flattens all `N_Q = M * H_local` queries `(t, h)` into 64-row CTAs (4 Q-groups x 4 warps = 512 threads),
//     sharing ONE vectorized KV_sh[16][584] tile (+8 BF16 padding -> ZERO SMEM bank conflicts!) across all 64
//     queries with hardware `ldmatrix.x4` / `ldmatrix.x2` / `ldmatrix.x2.trans` + native BF16 MMA + per-Q-group
//     128-thread `bar.sync` + Split-K for 100% 48-SM saturation & L2 wave co-scheduling!
//     Dynamic SMEM: 100,608 B (98.25 KiB < 99 KiB opt-in), 0 B static SMEM, __launch_bounds__(512, 1) -> 0 spills!
//     Grid: `(ceil(M * H_local / 64), n_splits, 1)`, Block: `512`.
// =============================================================================
__device__ __forceinline__ void l32_ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void l32_ldmatrix_x2(
        uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void l32_ldmatrix_x2_trans(
        uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

template <int KV_MODE>
__device__ __forceinline__ void l32_mla_prefill_tc64_body(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const __nv_bfloat16* __restrict__ kv_bf16,   // [max_seq, 576] if KV_MODE==0
        const uint8_t* __restrict__ kv_u8,           // [max_seq, 576] if FP8, [max_seq, 864] if BF12
        const float* __restrict__ kv_scale,          // [max_seq] if FP8
        const uint16_t* __restrict__ kv_base,        // [max_seq] if BF12
        const int* __restrict__ seq_lens,            // [M]
        float* __restrict__ partial_o,               // [M * H_local, n_splits, 512]
        float* __restrict__ partial_ml,              // [M * H_local, n_splits, 2]
        int M, int H_local, int n_splits, float scale) {
    const int n_q_total = M * H_local;
    const int q0 = (int)blockIdx.x * 64;
    const int sp = (int)blockIdx.y;
    if (q0 >= n_q_total || sp >= n_splits) return;
    const int tid = (int)threadIdx.x; // 0..511
    const int warp = tid >> 5;        // 0..15
    const int lane = tid & 31;
    const int gid = lane >> 2;        // 0..7
    const int tig = lane & 3;         // 0..3
    const int qg = warp >> 2;         // 0..3 (which 16-row Q-group)
    const int kw = warp & 3;          // 0..3 (warp within Q-group)
    const int q_base = qg * 16;
    const int nq = min(64, n_q_total - q0);

    // Stride 584 (576 + 8 BF16 = 1,168 B = 36*32 + 16 B -> +4 banks/row -> 0 bank conflicts on ldmatrix!)
    constexpr int LD_SH = 584;
    extern __shared__ uint8_t dyn_smem[];
    uint16_t (*Q_sh)[LD_SH]    = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem + 0);      // 74,752 B
    uint16_t (*KV_sh)[LD_SH]   = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem + 74752);  // 18,688 B
    float    (*S_red)[16][16]  = reinterpret_cast<float (*)[16][16]>(dyn_smem + 93440);    //  4,096 B
    uint16_t (*P_sh)[16][16]   = reinterpret_cast<uint16_t (*)[16][16]>(dyn_smem + 97536); //  2,048 B
    float*   m_sh              = reinterpret_cast<float*>(dyn_smem + 99584);               //    256 B
    float*   l_sh              = reinterpret_cast<float*>(dyn_smem + 99840);               //    256 B
    float*   alpha_sh          = reinterpret_cast<float*>(dyn_smem + 100096);              //    256 B
    int*     qlen_sh           = reinterpret_cast<int*>(dyn_smem + 100352);                //    256 B

    if (tid < 64) {
        int ql = 0;
        if (tid < nq) {
            const int t = (q0 + tid) / H_local;
            ql = seq_lens[t];
        }
        qlen_sh[tid] = ql;
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }

    // Load Q_sh[64][576] as BF16: 64 * 144 = 9,216 float4 loads / 512 threads = 18 iters/thread.
    for (unsigned int idx = (unsigned int)tid; idx < 9216u; idx += 512u) {
        const unsigned int r = idx / 144u;
        const unsigned int c4 = (idx - r * 144u) * 4u;
        uint2 u = make_uint2(0u, 0u);
        if ((int)r < nq) {
            const float4 qv = *reinterpret_cast<const float4*>(q_abs + (size_t)(q0 + r) * 576 + c4);
            u = l32_pack4_u16(
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.x)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.y)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.z)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.w)));
        }
        *reinterpret_cast<uint2*>(&Q_sh[r][c4]) = u;
    }
    __syncthreads();

    int max_kv = 0;
    #pragma unroll 4
    for (int r = 0; r < 64; ++r) max_kv = max(max_kv, qlen_sh[r]);

    const int total_tiles = (max_kv + 15) >> 4;
    const int t_per_sp = (total_tiles + n_splits - 1) / n_splits;
    const int t0 = sp * t_per_sp;
    const int t1 = min(t0 + t_per_sp, total_tiles);

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    const uint2 z2 = make_uint2(0u, 0u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int k_start = (kw & 1) * 288;
    const int k_end = k_start + 288;
    const int n_off = (kw >> 1) * 8;
    const int col_base = kw * 128;
    const int qg_bar = qg + 1;
    const int a_row_ldm = q_base + (lane & 15);
    const int a_col_ldm = (lane >> 4) << 3;
    const int b_row_ldm = n_off + (lane & 7);
    const int b_col_ldm = ((lane >> 3) & 1) << 3;
    const int pv_row_ldm = lane & 15;

    for (int vt = t0; vt < t1; ++vt) {
        const int pk0 = vt << 4;
        const int nk = min(16, max_kv - pk0);

        // 0. Cooperative 512-thread vectorized load of KV_sh[16][576] (BF16, padded stride 584)
        if constexpr (KV_MODE == 2) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = tid + iter * 512;
                const int r = idx >> 6;
                const int d0 = (idx & 63) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(pk0 + r) * 864;
                    const uint32_t bc_m1 = ((uint32_t)__ldg(kv_base + pk0 + r) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][d0]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][256 + d0]) = u1;
            }
            if (tid < 128) {
                const int r = tid >> 3;
                const int j = (tid & 7) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(pk0 + r) * 864;
                    const uint32_t bk_m1 = (((uint32_t)__ldg(kv_base + pk0 + r) >> 8) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + j));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + j));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + j));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][512 + j]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][544 + j]) = u1;
            }
        } else if constexpr (KV_MODE == 0) {
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < 1152u; idx += 512u) {
                const unsigned int r = idx / 72u;
                const unsigned int c8 = (idx - r * 72u) * 8u;
                uint4 v = z4;
                if ((int)r < nk) {
                    v = __ldg(reinterpret_cast<const uint4*>(kv_bf16 + (size_t)(pk0 + r) * 576 + c8));
                }
                *reinterpret_cast<uint4*>(&KV_sh[r][c8]) = v;
            }
        } else {
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < 2304u; idx += 512u) {
                const unsigned int r = idx / 144u;
                const unsigned int c4 = (idx - r * 144u) * 4u;
                uint2 u = z2;
                if ((int)r < nk) {
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kv_u8 + (size_t)(pk0 + r) * 576 + c4));
                    const float ks = __ldg(kv_scale + pk0 + r);
                    const uint32_t h01 = l32_e4m3x2(w & 0xFFFFu);
                    const uint32_t h23 = l32_e4m3x2(w >> 16);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
                    u = l32_pack4_u16(
                        __bfloat16_as_ushort(__float2bfloat16_rn(f01.x * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f01.y * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f23.x * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f23.y * ks)));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][c4]) = u;
            }
        }
        __syncthreads();

        // 1. S[64, 16] = Q_sh[64, 576] @ KV_sh[16, 576]^T via zero-conflict ldmatrix + BF16 MMA
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 6
        for (int kk = k_start; kk < k_end; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            l32_ldmatrix_x4(a0, a1, a2, a3, &Q_sh[a_row_ldm][kk + a_col_ldm]);
            l32_ldmatrix_x2(b0, b1, &KV_sh[b_row_ldm][kk + b_col_ldm]);
            l32_mma_bf16(s, a0, a1, a2, a3, b0, b1);
        }
        if ((kw & 1) == 0) {
            S_red[qg][gid][n_off + 2 * tig]         = s[0];
            S_red[qg][gid][n_off + 2 * tig + 1]     = s[1];
            S_red[qg][gid + 8][n_off + 2 * tig]     = s[2];
            S_red[qg][gid + 8][n_off + 2 * tig + 1] = s[3];
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");
        if ((kw & 1) == 1) {
            S_red[qg][gid][n_off + 2 * tig]         += s[0];
            S_red[qg][gid][n_off + 2 * tig + 1]     += s[1];
            S_red[qg][gid + 8][n_off + 2 * tig]     += s[2];
            S_red[qg][gid + 8][n_off + 2 * tig + 1] += s[3];
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");

        // 2. Per-Q-group exact FP32 online softmax (kw == 0, lanes 0..15 own their Q-group's 16 rows)
        if (kw == 0 && lane < 16) {
            const int qr = lane;
            const int q_idx = q_base + qr;
            const int ql = qlen_sh[q_idx];
            float row_s[16];
            float rmax = m_sh[q_idx];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int kp = pk0 + c;
                if (q_idx < nq && c < nk && kp < ql) {
                    const float sc = S_red[qg][qr][c] * scale;
                    row_s[c] = sc;
                    rmax = fmaxf(rmax, sc);
                } else {
                    row_s[c] = -1e30f;
                }
            }
            const float m_old = m_sh[q_idx];
            const float alpha = (rmax > -1e29f) ? __expf(m_old - rmax) : 1.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (row_s[c] > -1e29f) ? __expf(row_s[c] - rmax) : 0.0f;
                P_sh[qg][qr][c] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                l_add += p;
            }
            m_sh[q_idx] = rmax;
            l_sh[q_idx] = fmaf(l_sh[q_idx], alpha, l_add);
            alpha_sh[q_idx] = alpha;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");

        // 3. Rescale O_acc and accumulate P_sh[qg][16, 16] @ KV_sh[16, 512] via ldmatrix.x2.trans + BF16 MMA
        const float aa = alpha_sh[q_base + gid];
        const float ab = alpha_sh[q_base + gid + 8];
        uint32_t p0, p1, p2, p3;
        l32_ldmatrix_x4(p0, p1, p2, p3, &P_sh[qg][lane & 15][(lane >> 4) << 3]);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= aa; o_acc[j][1] *= aa;
            o_acc[j][2] *= ab; o_acc[j][3] *= ab;
            uint32_t b0, b1;
            l32_ldmatrix_x2_trans(b0, b1, &KV_sh[pv_row_ldm][col_base + j * 8]);
            l32_mma_bf16(o_acc[j], p0, p1, p2, p3, b0, b1);
        }
        __syncthreads();
    }

    // Write directly to partial_o[M * H_local, n_splits, 512] & partial_ml[M * H_local, n_splits, 2]
    const int r0 = q_base + gid;
    const int r1 = q_base + gid + 8;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = col_base + j * 8 + 2 * tig;
        if (r0 < nq) {
            float* po = partial_o + ((size_t)(q0 + r0) * n_splits + sp) * 512;
            po[c0]     = o_acc[j][0];
            po[c0 + 1] = o_acc[j][1];
        }
        if (r1 < nq) {
            float* po = partial_o + ((size_t)(q0 + r1) * n_splits + sp) * 512;
            po[c0]     = o_acc[j][2];
            po[c0 + 1] = o_acc[j][3];
        }
    }
    if (tid < nq) {
        const size_t base = ((size_t)(q0 + tid) * n_splits + sp) * 2;
        partial_ml[base + 0] = m_sh[tid];
        partial_ml[base + 1] = l_sh[tid];
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ling32_mla_prefill_tc64(
        const float* __restrict__ q_abs, const __nv_bfloat16* __restrict__ kv_cache,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc64_body<0>(q_abs, kv_cache, nullptr, nullptr, nullptr, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale);
}

extern "C" __global__ __launch_bounds__(512, 1) void ling32_mla_prefill_tc64_fp8(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_fp8, const float* __restrict__ kv_scale,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc64_body<1>(q_abs, nullptr, kv_cache_fp8, kv_scale, nullptr, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale);
}

extern "C" __global__ __launch_bounds__(512, 1) void ling32_mla_prefill_tc64_bf12(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_bf12, const uint16_t* __restrict__ kv_base,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale) {
    LING32_PDL_ENTRY();
    l32_mla_prefill_tc64_body<2>(q_abs, nullptr, kv_cache_bf12, nullptr, kv_base, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale);
}

// =============================================================================
// 6b. Wave 5 (C2) — Blackwell BF16-MMA Multi-Q Shared-KV Split-K MLA + Zero-Overhead Sparse Sink+Recent!
//     Flattens all `N_Q = M * H_local` queries `(t, h)` into 16-row Tensor-Core tiles so ALL heads
//     and ALL speculative verify tokens share ONE KV load per tile (4x-16x fewer KV reads!).
//     Grid: `(ceil(M * H_local / 16), n_splits, 1)` (blockIdx.x = q_tile co-schedules tiles in L2!),
//     Block: 128 (4 warps, 41.7 KiB static SMEM -> 2 CTAs/SM, 0 spills).
//     `sparse_recent == 0`: 100% exact full KV `[0..kv_len)`.
//     `sparse_recent > 0`: Sink(64) + 16-aligned Recent(sparse_recent) `[0..64) U [recent_start..kv_len)`
//     for 100% lossless TriForce/MagicDec sparse-KV drafting (MTP L42 or trunk self-speculation).
// =============================================================================
template <int KV_MODE>
__device__ __forceinline__ void l32_mla_tc_splitk_body(
        const float* __restrict__ q_abs,             // [M, H_local, 576]
        const __nv_bfloat16* __restrict__ kv_bf16,   // [max_seq, 576] if KV_MODE==0
        const uint8_t* __restrict__ kv_u8,           // [max_seq, 576] if FP8, [max_seq, 864] if BF12
        const float* __restrict__ kv_scale,          // [max_seq] if FP8
        const uint16_t* __restrict__ kv_base,        // [max_seq] if BF12
        const int* __restrict__ seq_lens,            // [M]
        float* __restrict__ partial_o,               // [M, H_local, out_splits, 512]
        float* __restrict__ partial_ml,              // [M, H_local, out_splits, 2]
        int M, int H_local, int n_splits_arg, float scale, int sparse_recent) {
    const int n_splits = n_splits_arg & 0xFFFF;
    const int out_splits = (n_splits_arg >> 16) ? (n_splits_arg >> 16) : n_splits;
    const int n_q_total = M * H_local;
    const int q0 = (int)blockIdx.x * 16;
    const int sp = (int)blockIdx.y;
    if (q0 >= n_q_total || sp >= n_splits) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int nq = min(16, n_q_total - q0);

    __shared__ uint16_t Q_sh[16][576];    // 18,432 B (BF16)
    __shared__ uint16_t KV_sh[16][576];   // 18,432 B (BF16)
    __shared__ float    S_red[4][16][16]; //  4,096 B
    __shared__ uint16_t P_sh[16][16];     //    512 B (BF16)
    __shared__ float    m_sh[16];
    __shared__ float    l_sh[16];
    __shared__ float    alpha_sh[16];
    __shared__ int      qlen_sh[16];

    if (tid < 16) {
        int ql = 0;
        if (tid < nq) {
            const int t = (q0 + tid) / H_local;
            ql = seq_lens[t];
        }
        qlen_sh[tid] = ql;
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }
    // Load Q_sh[16][576] as BF16: 16 * 144 = 2304 float4 loads / 128 threads = 18 iters, zero div/mod!
    for (int idx = tid; idx < 16 * 144; idx += 128) {
        const int r = idx / 144;
        const int c4 = (idx - r * 144) * 4;
        uint2 u = make_uint2(0u, 0u);
        if (r < nq) {
            const float4 qv = *reinterpret_cast<const float4*>(q_abs + (size_t)(q0 + r) * 576 + c4);
            u = l32_pack4_u16(
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.x)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.y)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.z)),
                __bfloat16_as_ushort(__float2bfloat16_rn(qv.w)));
        }
        *reinterpret_cast<uint2*>(&Q_sh[r][c4]) = u;
    }
    __syncthreads();

    int max_kv = 0;
    #pragma unroll
    for (int r = 0; r < 16; ++r) max_kv = max(max_kv, qlen_sh[r]);

    constexpr int SINK = 64;
    int recent_start = SINK;
    int total_k = max_kv;
    if (sparse_recent > 0) {
        const int ref_kv = max(max_kv, seq_lens[M - 1]);
        if (ref_kv > SINK + sparse_recent) {
            recent_start = (ref_kv - sparse_recent) & ~15;
            if (recent_start < SINK) recent_start = SINK;
            total_k = SINK + max(0, max_kv - recent_start);
        }
    }
    const int total_tiles = (total_k + 15) >> 4;
    const int t_per_sp = (total_tiles + n_splits - 1) / n_splits;
    const int t0 = sp * t_per_sp;
    const int t1 = min(t0 + t_per_sp, total_tiles);

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    const uint2 z2 = make_uint2(0u, 0u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int vt = t0; vt < t1; ++vt) {
        const int vk0 = vt << 4;
        const int pk0 = (vk0 < SINK) ? vk0 : (recent_start + (vk0 - SINK));
        const int nk = min(16, max_kv - pk0);

        if constexpr (KV_MODE == 2) {
            // Pure integer BF12 -> BF16 unpack (ZERO float/half conversion!): 8 iters for c_kv + 1 iter for k_pe!
            #pragma unroll 4
            for (int idx = tid; idx < 1024; idx += 128) {
                const int r = idx >> 6;
                const int d0 = (idx & 63) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(pk0 + r) * 864;
                    const uint32_t bc_m1 = ((uint32_t)__ldg(kv_base + pk0 + r) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][d0]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][256 + d0]) = u1;
            }
            {
                const int r = tid >> 3;
                const int j = (tid & 7) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(pk0 + r) * 864;
                    const uint32_t bk_m1 = (((uint32_t)__ldg(kv_base + pk0 + r) >> 8) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + j));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + j));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + j));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][512 + j]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][544 + j]) = u1;
            }
        } else if constexpr (KV_MODE == 0) {
            // Direct 128-bit uint4 coalesced copy for native BF16 KV: 16 * 72 = 1152 uint4 / 128 = 9 iters!
            #pragma unroll 3
            for (int idx = tid; idx < 16 * 72; idx += 128) {
                const int r = idx / 72;
                const int c8 = (idx - r * 72) * 8;
                uint4 v = z4;
                if (r < nk) {
                    v = __ldg(reinterpret_cast<const uint4*>(kv_bf16 + (size_t)(pk0 + r) * 576 + c8));
                }
                *reinterpret_cast<uint4*>(&KV_sh[r][c8]) = v;
            }
        } else {
            for (int idx = tid; idx < 16 * 576; idx += 128) {
                const int r = idx / 576, c = idx - r * 576;
                float v = 0.0f;
                if (r < nk) {
                    v = l32_e4m3_to_f32(kv_u8[(size_t)(pk0 + r) * 576 + c]) * kv_scale[pk0 + r];
                }
                KV_sh[r][c] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
            }
        }
        __syncthreads();

        // 1. S[16, 16] = Q_sh[16, 576] @ KV_sh[16, 576]^T via BF16 MMA (9 k16 steps/warp)
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_start = warp * 9 * 16;
        const int k_end = k_start + 9 * 16;
        #pragma unroll 3
        for (int kk = k_start; kk < k_end; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Q_sh[gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid][kk + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid][kk + 8 + 2 * tig]);
            l32_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid + 8][kk + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&KV_sh[gid + 8][kk + 8 + 2 * tig]);
            l32_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
        }
        S_red[warp][gid][2 * tig]             = s0[0];
        S_red[warp][gid][2 * tig + 1]         = s0[1];
        S_red[warp][gid + 8][2 * tig]         = s0[2];
        S_red[warp][gid + 8][2 * tig + 1]     = s0[3];
        S_red[warp][gid][8 + 2 * tig]         = s1[0];
        S_red[warp][gid][8 + 2 * tig + 1]     = s1[1];
        S_red[warp][gid + 8][8 + 2 * tig]     = s1[2];
        S_red[warp][gid + 8][8 + 2 * tig + 1] = s1[3];
        __syncthreads();

        // 2. Exact FP32 online softmax over the 16 scores of each query row
        if (tid < 16) {
            const int qr = tid;
            const int ql = qlen_sh[qr];
            float row_s[16];
            float rmax = m_sh[qr];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int kp = pk0 + c;
                if (qr < nq && c < nk && kp < ql) {
                    const float sc = (S_red[0][qr][c] + S_red[1][qr][c] + S_red[2][qr][c] + S_red[3][qr][c]) * scale;
                    row_s[c] = sc;
                    rmax = fmaxf(rmax, sc);
                } else {
                    row_s[c] = -1e30f;
                }
            }
            const float m_old = m_sh[qr];
            const float alpha = (rmax > -1e29f) ? __expf(m_old - rmax) : 1.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (row_s[c] > -1e29f) ? __expf(row_s[c] - rmax) : 0.0f;
                P_sh[qr][c] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                l_add += p;
            }
            m_sh[qr] = rmax;
            l_sh[qr] = fmaf(l_sh[qr], alpha, l_add);
            alpha_sh[qr] = alpha;
        }
        __syncthreads();

        // 3. Rescale O_acc and accumulate P_sh[16, 16] @ KV_sh[16, 512] via BF16 MMA
        const float aa = alpha_sh[gid];
        const float ab = alpha_sh[gid + 8];
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&P_sh[gid][2 * tig]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&P_sh[gid + 8][2 * tig]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&P_sh[gid][8 + 2 * tig]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&P_sh[gid + 8][8 + 2 * tig]);
        const int col_base = warp * 128;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= aa; o_acc[j][1] *= aa;
            o_acc[j][2] *= ab; o_acc[j][3] *= ab;
            const int col = col_base + j * 8 + gid;
            const uint32_t b0 = (uint32_t)KV_sh[2 * tig][col] | ((uint32_t)KV_sh[2 * tig + 1][col] << 16);
            const uint32_t b1 = (uint32_t)KV_sh[8 + 2 * tig][col] | ((uint32_t)KV_sh[9 + 2 * tig][col] << 16);
            l32_mma_bf16(o_acc[j], p0, p1, p2, p3, b0, b1);
        }
        __syncthreads();
    }

    // Write directly to partial_o[M, H_local, out_splits, 512] & partial_ml[M, H_local, out_splits, 2]
    const int col_base = warp * 128;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = col_base + j * 8 + 2 * tig;
        if (gid < nq) {
            float* po = partial_o + ((size_t)(q0 + gid) * out_splits + sp) * 512;
            po[c0]     = o_acc[j][0];
            po[c0 + 1] = o_acc[j][1];
        }
        if (gid + 8 < nq) {
            float* po = partial_o + ((size_t)(q0 + gid + 8) * out_splits + sp) * 512;
            po[c0]     = o_acc[j][2];
            po[c0 + 1] = o_acc[j][3];
        }
    }
    if (tid < nq) {
        const size_t base = ((size_t)(q0 + tid) * out_splits + sp) * 2;
        partial_ml[base + 0] = m_sh[tid];
        partial_ml[base + 1] = l_sh[tid];
    }
}

// =============================================================================
// 6c. Wave 6 (C3) — Hydragen Private-Suffix & Fast 4-Head Shared-KV Batched Split-K MLA!
//     Scans ONLY `pos in [start_pos .. seq_lens[t])` on each lane's private KV cache `kv_ptrs[b]`,
//     writing partials into split slots `[sp_offset .. sp_offset + n_splits_s)` of `out_splits` so
//     existing `ling32_mla_merge_uv_gate` performs exact FP32 online-softmax LSE merge with the
//     shared-prefix TC pass `[0 .. start_pos)`!
//     Also serves as a 2.5x faster 4-head shared-KV batched kernel when `start_pos == 0`!
//     Grid: `(ceil(H_local / 4), M, n_splits_s)`, Block: `(64, 1, 1)` (2 warps, 0 spills).
// =============================================================================
extern "C" __global__ __launch_bounds__(64) void ling32_mla_attn_suffix_batched(
        const float* __restrict__ q_abs,
        const uint64_t* __restrict__ kv_ptrs,
        const uint64_t* __restrict__ kv_scale_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ seq_lens,
        float* __restrict__ partial_o,
        float* __restrict__ partial_ml,
        int M, int H_local, int start_pos, int n_splits_s, int sp_offset, int out_splits, float scale, int kv_mode) {
    LING32_PDL_ENTRY();
    const int h0 = (int)blockIdx.x * 4;
    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int tid = threadIdx.x; // 0..63
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h0 >= H_local || t >= M || sp >= n_splits_s) return;
    const int nh_cta = min(4, H_local - h0);

    const int b = row_lane[t];
    const int kv_len = seq_lens[t];
    const int s_base = min(start_pos, kv_len);
    const int suf_len = max(0, kv_len - s_base);
    const int chunk = (suf_len + n_splits_s - 1) / n_splits_s;
    const int s0 = s_base + sp * chunk;
    const int s1 = min(s0 + chunk, kv_len);

    __shared__ float q_sh[4][576];
    __shared__ float s_red[2][2][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < nh_cta) {
            const float4* qh4 = reinterpret_cast<const float4*>(q_abs + ((size_t)t * H_local + (h0 + g)) * 576);
            float4* qs4 = reinterpret_cast<float4*>(q_sh[g]);
            for (int i = tid; i < 144; i += 64) qs4[i] = qh4[i];
        } else {
            float4* qs4 = reinterpret_cast<float4*>(q_sh[g]);
            for (int i = tid; i < 144; i += 64) qs4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    __syncthreads();

    float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o0[4][4], o1[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { o0[g][j] = 0.0f; o1[g][j] = 0.0f; }
    }

    const int d0 = tid * 4;
    if (kv_mode == 2) {
        const uint8_t* kv_bf12 = reinterpret_cast<const uint8_t*>(kv_ptrs[b]);
        const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(kv_scale_ptrs[b]);
        for (int pos = s0; pos < s1; ++pos) {
            const uint8_t* kv = kv_bf12 + (size_t)pos * 864;
            const uint32_t bck = (uint32_t)__ldg(kv_base + pos);
            const uint32_t bc_m1 = (bck & 0xFFu) - 1u;
            const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
            const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
            const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));
            float k0[4], k1[4];
            k0[0] = l32_bf12_dec( sm0        & 0xFFu,  ex        & 0xFu, bc_m1);
            k0[1] = l32_bf12_dec((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1);
            k0[2] = l32_bf12_dec((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1);
            k0[3] = l32_bf12_dec((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1);
            k1[0] = l32_bf12_dec( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1);
            k1[1] = l32_bf12_dec((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1);
            k1[2] = l32_bf12_dec((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1);
            k1[3] = l32_bf12_dec((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1);
            float dot[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 q0v = *reinterpret_cast<const float4*>(&q_sh[g][d0]);
                const float4 q1v = *reinterpret_cast<const float4*>(&q_sh[g][256 + d0]);
                float d = fmaf(q0v.x, k0[0], fmaf(q0v.y, k0[1], fmaf(q0v.z, k0[2], q0v.w * k0[3])));
                dot[g] = fmaf(q1v.x, k1[0], fmaf(q1v.y, k1[1], fmaf(q1v.z, k1[2], fmaf(q1v.w, k1[3], d))));
            }
            if (tid < 8) {
                const uint32_t bk_m1 = ((bck >> 8) & 0xFFu) - 1u;
                const uint32_t smk0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + d0));
                const uint32_t smk1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + d0));
                const uint32_t exk  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + d0));
                const float kk00 = l32_bf12_dec( smk0        & 0xFFu,  exk        & 0xFu, bk_m1);
                const float kk01 = l32_bf12_dec((smk0 >>  8) & 0xFFu, (exk >>  8) & 0xFu, bk_m1);
                const float kk02 = l32_bf12_dec((smk0 >> 16) & 0xFFu, (exk >> 16) & 0xFu, bk_m1);
                const float kk03 = l32_bf12_dec((smk0 >> 24) & 0xFFu, (exk >> 24) & 0xFu, bk_m1);
                const float kk10 = l32_bf12_dec( smk1        & 0xFFu, (exk >>  4) & 0xFu, bk_m1);
                const float kk11 = l32_bf12_dec((smk1 >>  8) & 0xFFu, (exk >> 12) & 0xFu, bk_m1);
                const float kk12 = l32_bf12_dec((smk1 >> 16) & 0xFFu, (exk >> 20) & 0xFu, bk_m1);
                const float kk13 = l32_bf12_dec((smk1 >> 24) & 0xFFu, (exk >> 28) & 0xFu, bk_m1);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 qk0v = *reinterpret_cast<const float4*>(&q_sh[g][512 + d0]);
                    const float4 qk1v = *reinterpret_cast<const float4*>(&q_sh[g][544 + d0]);
                    float d = dot[g];
                    d = fmaf(qk0v.x, kk00, fmaf(qk0v.y, kk01, fmaf(qk0v.z, kk02, fmaf(qk0v.w, kk03, d))));
                    dot[g] = fmaf(qk1v.x, kk10, fmaf(qk1v.y, kk11, fmaf(qk1v.z, kk12, fmaf(qk1v.w, kk13, d))));
                }
            }
            const int buf = pos & 1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) dot[g] = l32_warp_sum(dot[g]);
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) s_red[buf][warp][g] = dot[g];
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (s_red[buf][0][g] + s_red[buf][1][g]) * scale;
                const float m_new = fmaxf(m_run[g], sc);
                const float alpha = __expf(m_run[g] - m_new);
                const float p = __expf(sc - m_new);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[g][j] = fmaf(o0[g][j], alpha, p * k0[j]);
                    o1[g][j] = fmaf(o1[g][j], alpha, p * k1[j]);
                }
                l_run[g] = fmaf(l_run[g], alpha, p);
                m_run[g] = m_new;
            }
        }
    } else if (kv_mode == 0) {
        const __nv_bfloat16* kv_bf16 = reinterpret_cast<const __nv_bfloat16*>(kv_ptrs[b]);
        for (int pos = s0; pos < s1; ++pos) {
            const __nv_bfloat16* kv = kv_bf16 + (size_t)pos * 576;
            const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(kv + d0));
            const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(kv + 256 + d0));
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
            const float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
            const float k0[4] = {f00.x, f00.y, f01.x, f01.y};
            const float k1[4] = {f10.x, f10.y, f11.x, f11.y};
            float dot[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 q0v = *reinterpret_cast<const float4*>(&q_sh[g][d0]);
                const float4 q1v = *reinterpret_cast<const float4*>(&q_sh[g][256 + d0]);
                float d = fmaf(q0v.x, k0[0], fmaf(q0v.y, k0[1], fmaf(q0v.z, k0[2], q0v.w * k0[3])));
                dot[g] = fmaf(q1v.x, k1[0], fmaf(q1v.y, k1[1], fmaf(q1v.z, k1[2], fmaf(q1v.w, k1[3], d))));
            }
            if (tid < 8) {
                const uint2 uk0 = __ldg(reinterpret_cast<const uint2*>(kv + 512 + d0));
                const uint2 uk1 = __ldg(reinterpret_cast<const uint2*>(kv + 544 + d0));
                const __nv_bfloat162* bk0 = reinterpret_cast<const __nv_bfloat162*>(&uk0);
                const __nv_bfloat162* bk1 = reinterpret_cast<const __nv_bfloat162*>(&uk1);
                const float2 fk00 = __bfloat1622float2(bk0[0]), fk01 = __bfloat1622float2(bk0[1]);
                const float2 fk10 = __bfloat1622float2(bk1[0]), fk11 = __bfloat1622float2(bk1[1]);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 qk0v = *reinterpret_cast<const float4*>(&q_sh[g][512 + d0]);
                    const float4 qk1v = *reinterpret_cast<const float4*>(&q_sh[g][544 + d0]);
                    float d = dot[g];
                    d = fmaf(qk0v.x, fk00.x, fmaf(qk0v.y, fk00.y, fmaf(qk0v.z, fk01.x, fmaf(qk0v.w, fk01.y, d))));
                    dot[g] = fmaf(qk1v.x, fk10.x, fmaf(qk1v.y, fk10.y, fmaf(qk1v.z, fk11.x, fmaf(qk1v.w, fk11.y, d))));
                }
            }
            const int buf = pos & 1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) dot[g] = l32_warp_sum(dot[g]);
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) s_red[buf][warp][g] = dot[g];
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (s_red[buf][0][g] + s_red[buf][1][g]) * scale;
                const float m_new = fmaxf(m_run[g], sc);
                const float alpha = __expf(m_run[g] - m_new);
                const float p = __expf(sc - m_new);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[g][j] = fmaf(o0[g][j], alpha, p * k0[j]);
                    o1[g][j] = fmaf(o1[g][j], alpha, p * k1[j]);
                }
                l_run[g] = fmaf(l_run[g], alpha, p);
                m_run[g] = m_new;
            }
        }
    } else {
        const uint8_t* kv_fp8 = reinterpret_cast<const uint8_t*>(kv_ptrs[b]);
        const float* kv_scale = reinterpret_cast<const float*>(kv_scale_ptrs[b]);
        for (int pos = s0; pos < s1; ++pos) {
            const uint8_t* kv = kv_fp8 + (size_t)pos * 576;
            const float ks = kv_scale[pos];
            const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
            const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
            float k0[4], k1[4];
            k0[0] = l32_e4m3_to_f32(w0 & 0xFFu) * ks;
            k0[1] = l32_e4m3_to_f32((w0 >> 8) & 0xFFu) * ks;
            k0[2] = l32_e4m3_to_f32((w0 >> 16) & 0xFFu) * ks;
            k0[3] = l32_e4m3_to_f32((w0 >> 24) & 0xFFu) * ks;
            k1[0] = l32_e4m3_to_f32(w1 & 0xFFu) * ks;
            k1[1] = l32_e4m3_to_f32((w1 >> 8) & 0xFFu) * ks;
            k1[2] = l32_e4m3_to_f32((w1 >> 16) & 0xFFu) * ks;
            k1[3] = l32_e4m3_to_f32((w1 >> 24) & 0xFFu) * ks;
            float dot[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 q0v = *reinterpret_cast<const float4*>(&q_sh[g][d0]);
                const float4 q1v = *reinterpret_cast<const float4*>(&q_sh[g][256 + d0]);
                float d = fmaf(q0v.x, k0[0], fmaf(q0v.y, k0[1], fmaf(q0v.z, k0[2], q0v.w * k0[3])));
                dot[g] = fmaf(q1v.x, k1[0], fmaf(q1v.y, k1[1], fmaf(q1v.z, k1[2], fmaf(q1v.w, k1[3], d))));
            }
            if (tid < 8) {
                const uint32_t wk0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + d0));
                const uint32_t wk1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + d0));
                const float kk00 = l32_e4m3_to_f32(wk0 & 0xFFu) * ks;
                const float kk01 = l32_e4m3_to_f32((wk0 >> 8) & 0xFFu) * ks;
                const float kk02 = l32_e4m3_to_f32((wk0 >> 16) & 0xFFu) * ks;
                const float kk03 = l32_e4m3_to_f32((wk0 >> 24) & 0xFFu) * ks;
                const float kk10 = l32_e4m3_to_f32(wk1 & 0xFFu) * ks;
                const float kk11 = l32_e4m3_to_f32((wk1 >> 8) & 0xFFu) * ks;
                const float kk12 = l32_e4m3_to_f32((wk1 >> 16) & 0xFFu) * ks;
                const float kk13 = l32_e4m3_to_f32((wk1 >> 24) & 0xFFu) * ks;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 qk0v = *reinterpret_cast<const float4*>(&q_sh[g][512 + d0]);
                    const float4 qk1v = *reinterpret_cast<const float4*>(&q_sh[g][544 + d0]);
                    float d = dot[g];
                    d = fmaf(qk0v.x, kk00, fmaf(qk0v.y, kk01, fmaf(qk0v.z, kk02, fmaf(qk0v.w, kk03, d))));
                    dot[g] = fmaf(qk1v.x, kk10, fmaf(qk1v.y, kk11, fmaf(qk1v.z, kk12, fmaf(qk1v.w, kk13, d))));
                }
            }
            const int buf = pos & 1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) dot[g] = l32_warp_sum(dot[g]);
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) s_red[buf][warp][g] = dot[g];
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (s_red[buf][0][g] + s_red[buf][1][g]) * scale;
                const float m_new = fmaxf(m_run[g], sc);
                const float alpha = __expf(m_run[g] - m_new);
                const float p = __expf(sc - m_new);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[g][j] = fmaf(o0[g][j], alpha, p * k0[j]);
                    o1[g][j] = fmaf(o1[g][j], alpha, p * k1[j]);
                }
                l_run[g] = fmaf(l_run[g], alpha, p);
                m_run[g] = m_new;
            }
        }
    }

    const int dst_sp = sp_offset + sp;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < nh_cta) {
            const size_t base = (((size_t)t * H_local + (h0 + g)) * out_splits + dst_sp);
            float* po = partial_o + base * 512;
            *reinterpret_cast<float4*>(po + d0) = make_float4(o0[g][0], o0[g][1], o0[g][2], o0[g][3]);
            *reinterpret_cast<float4*>(po + 256 + d0) = make_float4(o1[g][0], o1[g][1], o1[g][2], o1[g][3]);
            if (tid == 0) {
                partial_ml[base * 2 + 0] = m_run[g];
                partial_ml[base * 2 + 1] = l_run[g];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_attn_tc_splitk(
        const float* __restrict__ q_abs, const __nv_bfloat16* __restrict__ kv_cache,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale, int sparse_recent) {
    LING32_PDL_ENTRY();
    l32_mla_tc_splitk_body<0>(q_abs, kv_cache, nullptr, nullptr, nullptr, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale, sparse_recent);
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_attn_tc_splitk_fp8(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_fp8, const float* __restrict__ kv_scale,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale, int sparse_recent) {
    LING32_PDL_ENTRY();
    l32_mla_tc_splitk_body<1>(q_abs, nullptr, kv_cache_fp8, kv_scale, nullptr, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale, sparse_recent);
}

extern "C" __global__ __launch_bounds__(128) void ling32_mla_attn_tc_splitk_bf12(
        const float* __restrict__ q_abs, const uint8_t* __restrict__ kv_cache_bf12, const uint16_t* __restrict__ kv_base,
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale, int sparse_recent) {
    LING32_PDL_ENTRY();
    l32_mla_tc_splitk_body<2>(q_abs, nullptr, kv_cache_bf12, nullptr, kv_base, seq_lens, partial_o, partial_ml, M, H_local, n_splits, scale, sparse_recent);
}

// =============================================================================
// 7. Phase 3 — Multi-Lane Batched MLA kernels (kv_mode: 0=BF16, 1=FP8, 2=BF12)
// =============================================================================
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_batched(
        __nv_bfloat16* __restrict__ q_full,
        const __nv_bfloat16* __restrict__ kv_a_raw,
        const __nv_bfloat16* __restrict__ kv_a_norm,
        const uint64_t* __restrict__ kv_ptrs,         // [B] kv_cache pointers for this MLA slot
        const uint64_t* __restrict__ kv_scale_ptrs,   // [B] FP32 scale ptrs (FP8) or u16 base ptrs (BF12)
        const int* __restrict__ row_lane,             // [M] lane index in 0..B
        const int* __restrict__ cache_pos,            // [M]
        const int* __restrict__ pos_3d,               // [M, 3]
        int M, int H_local, float eps, float rope_theta, int rope_interleave, int kv_mode) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int b = row_lane[t];
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int slot = cache_pos[t];

    __shared__ float s_w[16];
    __shared__ float s_lat[576];
    __shared__ uint16_t s_b[576];
    __shared__ int s_emax[18];
    const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
    const float wsum = l32_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float c_norm = cv * inv * __bfloat162float(kv_a_norm[tid]);
    if (kv_mode == 0) {
        __nv_bfloat16* kv_cache = reinterpret_cast<__nv_bfloat16*>(kv_ptrs[b]);
        kv_cache[(size_t)slot * 576 + tid] = __float2bfloat16_rn(c_norm);
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            __nv_bfloat16* kpe_out = kv_cache + (size_t)slot * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                kpe_out[2 * tid]     = __float2bfloat16_rn(x0 * c - x1 * s);
                kpe_out[2 * tid + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                kpe_out[tid]      = __float2bfloat16_rn(x0 * c - x1 * s);
                kpe_out[tid + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
            }
        }
    } else if (kv_mode == 1) {
        s_lat[tid] = c_norm;
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                s_lat[512 + 2 * tid]     = x0 * c - x1 * s;
                s_lat[512 + 2 * tid + 1] = x1 * c + x0 * s;
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                s_lat[512 + tid]      = x0 * c - x1 * s;
                s_lat[512 + tid + 32] = x1 * c + x0 * s;
            }
        }
        __syncthreads();
        float lmax = fabsf(s_lat[tid]);
        if (tid < 64) lmax = fmaxf(lmax, fabsf(s_lat[512 + tid]));
        lmax = l32_warp_max(lmax);
        if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
        __syncthreads();
        float amax = (tid < 16) ? s_w[tid] : 0.0f;
        amax = l32_warp_max(amax);
        float* kv_scale = reinterpret_cast<float*>(kv_scale_ptrs[b]);
        if (tid == 0) {
            const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            s_w[0] = sc;
            kv_scale[slot] = sc;
        }
        __syncthreads();
        const float inv_sc = 1.0f / s_w[0];
        uint8_t* dst = reinterpret_cast<uint8_t*>(kv_ptrs[b]) + (size_t)slot * 576;
        dst[tid] = l32_f32_to_e4m3(s_lat[tid] * inv_sc);
        if (tid < 64) dst[512 + tid] = l32_f32_to_e4m3(s_lat[512 + tid] * inv_sc);
    } else {
        s_b[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(c_norm));
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            }
        }
        __syncthreads();
        uint8_t* dst = reinterpret_cast<uint8_t*>(kv_ptrs[b]) + (size_t)slot * 864;
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(kv_scale_ptrs[b]) + slot;
        l32_pack_slot_bf12(s_b, s_emax, dst, dst_base, tid);
    }

    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void ling32_mla_attn_splitk_batched(
        const float* __restrict__ q_abs,
        const uint64_t* __restrict__ kv_ptrs,
        const uint64_t* __restrict__ kv_scale_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ seq_lens,
        float* __restrict__ partial_o,
        float* __restrict__ partial_ml,
        int M, int H_local, int n_splits, float scale, int kv_mode) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    if (h >= H_local || t >= M || sp >= n_splits) return;

    const int b = row_lane[t];
    const int kv_len = seq_lens[t];
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s0 = sp * chunk;
    const int s1 = min(s0 + chunk, kv_len);

    __shared__ float q_sh[576];
    const float* qh = q_abs + ((size_t)t * H_local + h) * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qh[i];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    __shared__ float s_red[2][8];

    if (kv_mode == 0) {
        const __nv_bfloat16* kv_cache = reinterpret_cast<const __nv_bfloat16*>(kv_ptrs[b]);
        for (int pos = s0; pos < s1; ++pos) {
            const int rb = pos & 1;
            const __nv_bfloat16* kv = kv_cache + (size_t)pos * 576;
            const float k0 = __bfloat162float(kv[tid]);
            const float k1 = __bfloat162float(kv[tid + 256]);
            float dot = q_sh[tid] * k0 + q_sh[tid + 256] * k1;
            if (tid < 64) dot = fmaf(q_sh[512 + tid], __bfloat162float(kv[512 + tid]), dot);
            dot = l32_warp_sum(dot);
            if ((tid & 31) == 0) s_red[rb][tid >> 5] = dot;
            __syncthreads();
            float score = (tid < 8) ? s_red[rb][tid] : 0.0f;
            score = l32_warp_sum(score);
            if (tid == 0) s_red[rb][0] = score * scale;
            __syncthreads();
            const float sc = s_red[rb][0];
            const float m_new = fmaxf(m_run, sc);
            const float alpha = expf(m_run - m_new);
            const float p = expf(sc - m_new);
            o0 = fmaf(o0, alpha, p * k0);
            o1 = fmaf(o1, alpha, p * k1);
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    } else if (kv_mode == 1) {
        const uint8_t* kv_cache_fp8 = reinterpret_cast<const uint8_t*>(kv_ptrs[b]);
        const float* kv_scale = reinterpret_cast<const float*>(kv_scale_ptrs[b]);
        for (int pos = s0; pos < s1; ++pos) {
            const int rb = pos & 1;
            const uint8_t* kv = kv_cache_fp8 + (size_t)pos * 576;
            const float ks = kv_scale[pos];
            const float k0 = l32_e4m3_to_f32(kv[tid]) * ks;
            const float k1 = l32_e4m3_to_f32(kv[tid + 256]) * ks;
            float dot = q_sh[tid] * k0 + q_sh[tid + 256] * k1;
            if (tid < 64) dot = fmaf(q_sh[512 + tid], l32_e4m3_to_f32(kv[512 + tid]) * ks, dot);
            dot = l32_warp_sum(dot);
            if ((tid & 31) == 0) s_red[rb][tid >> 5] = dot;
            __syncthreads();
            float score = (tid < 8) ? s_red[rb][tid] : 0.0f;
            score = l32_warp_sum(score);
            if (tid == 0) s_red[rb][0] = score * scale;
            __syncthreads();
            const float sc = s_red[rb][0];
            const float m_new = fmaxf(m_run, sc);
            const float alpha = expf(m_run - m_new);
            const float p = expf(sc - m_new);
            o0 = fmaf(o0, alpha, p * k0);
            o1 = fmaf(o1, alpha, p * k1);
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    } else {
        const uint8_t* kv_cache_bf12 = reinterpret_cast<const uint8_t*>(kv_ptrs[b]);
        const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(kv_scale_ptrs[b]);
        const float q0 = q_sh[tid], q1 = q_sh[tid + 256];
        const float qk0 = (tid < 32) ? q_sh[512 + tid] : 0.0f;
        const float qk1 = (tid < 32) ? q_sh[544 + tid] : 0.0f;
        for (int pos = s0; pos < s1; ++pos) {
            const int rb = pos & 1;
            const uint8_t* kv = kv_cache_bf12 + (size_t)pos * 864;
            const uint32_t bck = (uint32_t)__ldg(kv_base + pos);
            const uint32_t bc_m1 = (bck & 0xFFu) - 1u;
            const uint8_t ex01 = __ldg(kv + 576 + tid);
            const float k0 = l32_bf12_dec(__ldg(kv + tid), ex01 & 0xFu, bc_m1);
            const float k1 = l32_bf12_dec(__ldg(kv + 256 + tid), ex01 >> 4, bc_m1);
            float dot = fmaf(q1, k1, q0 * k0);
            if (tid < 32) {
                const uint32_t bk_m1 = ((bck >> 8) & 0xFFu) - 1u;
                const uint8_t exk = __ldg(kv + 832 + tid);
                dot = fmaf(qk0, l32_bf12_dec(__ldg(kv + 512 + tid), exk & 0xFu, bk_m1), dot);
                dot = fmaf(qk1, l32_bf12_dec(__ldg(kv + 544 + tid), exk >> 4, bk_m1), dot);
            }
            dot = l32_warp_sum(dot);
            if ((tid & 31) == 0) s_red[rb][tid >> 5] = dot;
            __syncthreads();
            float score = (tid < 8) ? s_red[rb][tid] : 0.0f;
            score = l32_warp_sum(score);
            if (tid == 0) s_red[rb][0] = score * scale;
            __syncthreads();
            const float sc = s_red[rb][0];
            const float m_new = fmaxf(m_run, sc);
            const float alpha = expf(m_run - m_new);
            const float p = expf(sc - m_new);
            o0 = fmaf(o0, alpha, p * k0);
            o1 = fmaf(o1, alpha, p * k1);
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    }

    const size_t base = (((size_t)t * H_local + h) * n_splits + sp);
    float* po = partial_o + base * 512;
    po[tid] = o0;
    po[tid + 256] = o1;
    if (tid == 0) {
        partial_ml[base * 2 + 0] = m_run;
        partial_ml[base * 2 + 1] = l_run;
    }
}

// =============================================================================
// 8. KV-only compressed latent writer for Layer-42 MTP prefill & verify KV maintenance
//    (populates `lane.mtp_kv` with exact c_kv RMSNorm + M-RoPE k_pe, ZERO Q/MoE/AllReduce!).
//    kv_mode: 0=BF16, 1=FP8, 2=BF12 (reuses kv_u8 & kv_scale_or_base ptrs).
//    grid: (M, 1, 1), block: 512.
// =============================================================================
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_only(
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        __nv_bfloat16* __restrict__ kv_bf16,          // [max_seq, 576] if kv_mode==0
        uint8_t* __restrict__ kv_u8,                  // [max_seq, 576] if FP8, [max_seq, 864] if BF12
        void* __restrict__ kv_meta,                   // float* [max_seq] if FP8, uint16_t* [max_seq] if BF12
        const int* __restrict__ cache_pos,            // [M]
        const int* __restrict__ pos_3d,               // [M, 3]
        int M, float eps, float rope_theta, int rope_interleave, int kv_mode) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int slot = cache_pos[t];

    __shared__ float s_w[16];
    __shared__ float s_lat[576];
    __shared__ uint16_t s_b[576];
    __shared__ int s_emax[18];
    const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
    const float wsum = l32_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = l32_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float c_norm = cv * s_w[0] * __bfloat162float(kv_a_norm[tid]);

    if (kv_mode == 0) {
        kv_bf16[(size_t)slot * 576 + tid] = __float2bfloat16_rn(c_norm);
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            __nv_bfloat16* kpe_out = kv_bf16 + (size_t)slot * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                kpe_out[2 * tid]     = __float2bfloat16_rn(x0 * c - x1 * s);
                kpe_out[2 * tid + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                kpe_out[tid]      = __float2bfloat16_rn(x0 * c - x1 * s);
                kpe_out[tid + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
            }
        }
    } else if (kv_mode == 1) {
        float* kv_scale = reinterpret_cast<float*>(kv_meta);
        s_lat[tid] = c_norm;
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                s_lat[512 + 2 * tid]     = x0 * c - x1 * s;
                s_lat[512 + 2 * tid + 1] = x1 * c + x0 * s;
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                s_lat[512 + tid]      = x0 * c - x1 * s;
                s_lat[512 + tid + 32] = x1 * c + x0 * s;
            }
        }
        __syncthreads();
        float lmax = fabsf(s_lat[tid]);
        if (tid < 64) lmax = fmaxf(lmax, fabsf(s_lat[512 + tid]));
        lmax = l32_warp_max(lmax);
        if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
        __syncthreads();
        float amax = (tid < 16) ? s_w[tid] : 0.0f;
        amax = l32_warp_max(amax);
        if (tid == 0) {
            const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            s_w[0] = sc;
            kv_scale[slot] = sc;
        }
        __syncthreads();
        const float inv_sc = 1.0f / s_w[0];
        uint8_t* dst = kv_u8 + (size_t)slot * 576;
        dst[tid] = l32_f32_to_e4m3(s_lat[tid] * inv_sc);
        if (tid < 64) dst[512 + tid] = l32_f32_to_e4m3(s_lat[512 + tid] * inv_sc);
    } else if (kv_mode == 2) {
        uint16_t* kv_base = reinterpret_cast<uint16_t*>(kv_meta);
        s_b[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(c_norm));
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            }
        }
        __syncthreads();
        l32_pack_slot_bf12(s_b, s_emax, kv_u8 + (size_t)slot * 864, kv_base + slot, tid);
    } else {
        // kv_mode == 3: NVFP4 (384 B payload + 8 B uint2 meta: E2M1 block-16 c_kv + 100% lossless BF12 k_pe)
        s_lat[tid] = c_norm;
        if (tid < 32) {
            float c, s;
            l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
            const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
            if (rope_interleave) {
                const float x0 = __bfloat162float(kpe_in[2 * tid]);
                const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            } else {
                const float x0 = __bfloat162float(kpe_in[tid]);
                const float x1 = __bfloat162float(kpe_in[tid + 32]);
                s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
            }
        }
        __syncthreads();
        // Inline NVFP4 pack: c_kv[512] -> 256 B E2M1 + 32 B E4M3 scales; k_pe[64] -> 96 B lossless BF12
        float lmax = fabsf(s_lat[tid]);
        lmax = l32_warp_max(lmax);
        if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
        __syncthreads();
        float amax = (tid < 16) ? s_w[tid] : 0.0f;
        amax = l32_warp_max(amax);
        if (tid == 0) s_w[0] = fmaxf(amax * (1.0f / 2688.0f), 1e-30f);
        if (tid < 64) {
            int ek = (int)((s_b[512 + tid] >> 7) & 0xFFu);
            if (ek > 254) ek = 254;
            ek = l32_warp_max_i32(ek);
            if ((tid & 31) == 0) s_emax[tid >> 5] = ek;
        }
        __syncthreads();
        const float outer = s_w[0];
        const float inv_outer = 1.0f / outer;
        const int ek_max = max(s_emax[0], s_emax[1]);
        const int bk = (ek_max > 14) ? (ek_max - 14) : 1;
        uint8_t* dst = kv_u8 + (size_t)slot * 384;
        const int g = tid >> 4;
        const int lane16 = tid & 15;
        const float v = s_lat[tid];
        float gmax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
        const uint8_t sb = l32_f32_to_e4m3(fminf(gmax * inv_outer * (1.0f / 6.0f), 448.0f));
        const float sc_q = __half2float(__ushort_as_half(l32_e4m3x2((uint32_t)sb) & 0xFFFFu));
        const float denom = sc_q * outer;
        const float qv = (denom > 1e-30f) ? (v / denom) : 0.0f;
        const float qv_hi = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
        if ((lane16 & 1) == 0) dst[g * 8 + (lane16 >> 1)] = (uint8_t)l32_f32x2_to_e2m1x2(qv, qv_hi);
        if (lane16 == 0) dst[256 + g] = sb;
        if (tid < 64) dst[288 + tid] = l32_bf16_sm(s_b[512 + tid]);
        if (tid < 32) {
            const uint32_t k0 = l32_bf16_code(s_b[512 + tid], bk);
            const uint32_t k1 = l32_bf16_code(s_b[544 + tid], bk);
            dst[352 + tid] = (uint8_t)(k0 | (k1 << 4));
        }
        if (tid == 0) {
            reinterpret_cast<uint2*>(kv_meta)[slot] = make_uint2(__float_as_uint(outer), (uint32_t)bk);
        }
    }
}

// =============================================================================
// 9. High-BW Blackwell cp.async + ldmatrix MLA Decode/Verify/Batched/Prefill,
//    Vectorized FP8 + NVFP4 (392 B/tok) KV Cache, and C46-MLA Helix Parallelism!
// =============================================================================

__device__ __forceinline__ void l32_cp_async16_pred(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void l32_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void l32_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Exact number of local KV slots owned by `kv_rank` out of `kv_world` under 16-token striped Helix sharding
// (`blk = pos >> 4`, owner = `blk % kv_world`, local_slot = `((blk / kv_world) << 4) | (pos & 15)`).
__device__ __forceinline__ int l32_helix_local_len(int ql, int kv_rank, int kv_world) {
    if (kv_world <= 1) return ql;
    if (ql <= 0) return 0;
    const int full_blks = ql >> 4;
    const int rem = ql & 15;
    const int q = full_blks / kv_world;
    const int r_blk = full_blks - q * kv_world;
    int n = (q + (kv_rank < r_blk ? 1 : 0)) << 4;
    if (kv_rank == r_blk) n += rem;
    return n;
}

// Pack 512 f32 `c_kv` (in `s_c[512]`) + 64 bf16 `k_pe` (in `s_b[512..576]`) into NVFP4 384 B + 8 B uint2 meta.
__device__ __forceinline__ void l32_pack_slot_nvfp4(
        const float* s_c, const uint16_t* s_b, float* s_w, int* s_emax,
        uint8_t* dst_slot, uint2* dst_meta, int tid) {
    float lmax = fabsf(s_c[tid]);
    lmax = l32_warp_max(lmax);
    if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
    if (tid < 64) {
        int ek = (int)((s_b[512 + tid] >> 7) & 0xFFu);
        if (ek > 254) ek = 254;
        ek = l32_warp_max_i32(ek);
        if ((tid & 31) == 0) s_emax[tid >> 5] = ek;
    }
    __syncthreads();
    float amax = (tid < 16) ? s_w[tid] : 0.0f;
    amax = l32_warp_max(amax);
    if (tid == 0) s_w[0] = fmaxf(amax * (1.0f / 2688.0f), 1e-30f);
    __syncthreads();
    const float outer = s_w[0];
    const float inv_outer = 1.0f / outer;
    const int ek_max = max(s_emax[0], s_emax[1]);
    const int bk = (ek_max > 14) ? (ek_max - 14) : 1;

    const int g = tid >> 4;
    const int lane16 = tid & 15;
    const float v = s_c[tid];
    float gmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
    const uint8_t sb = l32_f32_to_e4m3(fminf(gmax * inv_outer * (1.0f / 6.0f), 448.0f));
    const float sc_q = __half2float(__ushort_as_half(l32_e4m3x2((uint32_t)sb) & 0xFFFFu));
    const float denom = sc_q * outer;
    const float qv = (denom > 1e-30f) ? (v / denom) : 0.0f;
    const float qv_hi = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
    if ((lane16 & 1) == 0) dst_slot[g * 8 + (lane16 >> 1)] = (uint8_t)l32_f32x2_to_e2m1x2(qv, qv_hi);
    if (lane16 == 0) dst_slot[256 + g] = sb;
    if (tid < 64) dst_slot[288 + tid] = l32_bf16_sm(s_b[512 + tid]);
    if (tid < 32) {
        const uint32_t k0 = l32_bf16_code(s_b[512 + tid], bk);
        const uint32_t k1 = l32_bf16_code(s_b[544 + tid], bk);
        dst_slot[352 + tid] = (uint8_t)(k0 | (k1 << 4));
    }
    if (tid == 0) *dst_meta = make_uint2(__float_as_uint(outer), (uint32_t)bk);
}

// Unified single-lane KV prep (kv_mode: 0=BF16, 1=FP8, 2=BF12, 3=NVFP4) with 16-token striped Helix support!
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_v2(
        __nv_bfloat16* __restrict__ q_full,           // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        void* __restrict__ kv_data,                   // bf16* (mode 0) or u8* (modes 1/2/3)
        void* __restrict__ kv_meta,                   // nullptr (0), f32* (1), u16* (2), uint2* (3)
        const int* __restrict__ cache_pos,            // [M] logical slot
        const int* __restrict__ pos_3d,               // [M, 3]
        int M, int H_local, float eps, float rope_theta, int rope_interleave,
        int kv_mode, int kv_rank, int kv_world) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int gslot = cache_pos[t];

    // Write compressed KV only if this rank owns `gslot`'s 16-token stripe (always true when kv_world <= 1)
    const int blk = gslot >> 4;
    const bool owns_kv = (kv_world <= 1) || ((blk % kv_world) == kv_rank);
    if (owns_kv) {
        const int slot = (kv_world <= 1) ? gslot : (((blk / kv_world) << 4) | (gslot & 15));
        __shared__ float s_w[16];
        __shared__ float s_lat[576];
        __shared__ uint16_t s_b[576];
        __shared__ int s_emax[18];
        const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
        const float wsum = l32_warp_sum(cv * cv);
        if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
        __syncthreads();
        float tot = (tid < 16) ? s_w[tid] : 0.0f;
        tot = l32_warp_sum(tot);
        if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
        __syncthreads();
        const float c_norm = cv * s_w[0] * __bfloat162float(kv_a_norm[tid]);

        if (kv_mode == 0) {
            __nv_bfloat16* kv_bf16 = reinterpret_cast<__nv_bfloat16*>(kv_data);
            kv_bf16[(size_t)slot * 576 + tid] = __float2bfloat16_rn(c_norm);
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                __nv_bfloat16* kpe_out = kv_bf16 + (size_t)slot * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    kpe_out[2 * tid]     = __float2bfloat16_rn(x0 * c - x1 * s);
                    kpe_out[2 * tid + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    kpe_out[tid]      = __float2bfloat16_rn(x0 * c - x1 * s);
                    kpe_out[tid + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
                }
            }
        } else if (kv_mode == 1) {
            s_lat[tid] = c_norm;
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_lat[512 + 2 * tid]     = x0 * c - x1 * s;
                    s_lat[512 + 2 * tid + 1] = x1 * c + x0 * s;
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_lat[512 + tid]      = x0 * c - x1 * s;
                    s_lat[512 + tid + 32] = x1 * c + x0 * s;
                }
            }
            __syncthreads();
            float lmax = fabsf(s_lat[tid]);
            if (tid < 64) lmax = fmaxf(lmax, fabsf(s_lat[512 + tid]));
            lmax = l32_warp_max(lmax);
            if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
            __syncthreads();
            float amax = (tid < 16) ? s_w[tid] : 0.0f;
            amax = l32_warp_max(amax);
            if (tid == 0) {
                const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                s_w[0] = sc;
                reinterpret_cast<float*>(kv_meta)[slot] = sc;
            }
            __syncthreads();
            const float inv_sc = 1.0f / s_w[0];
            uint8_t* dst = reinterpret_cast<uint8_t*>(kv_data) + (size_t)slot * 576;
            dst[tid] = l32_f32_to_e4m3(s_lat[tid] * inv_sc);
            if (tid < 64) dst[512 + tid] = l32_f32_to_e4m3(s_lat[512 + tid] * inv_sc);
        } else if (kv_mode == 2) {
            s_b[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(c_norm));
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                }
            }
            __syncthreads();
            l32_pack_slot_bf12(s_b, s_emax, reinterpret_cast<uint8_t*>(kv_data) + (size_t)slot * 864,
                               reinterpret_cast<uint16_t*>(kv_meta) + slot, tid);
        } else {
            s_lat[tid] = c_norm;
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                }
            }
            __syncthreads();
            l32_pack_slot_nvfp4(s_lat, s_b, s_w, s_emax,
                                reinterpret_cast<uint8_t*>(kv_data) + (size_t)slot * 384,
                                reinterpret_cast<uint2*>(kv_meta) + slot, tid);
        }
    }

    // Apply M-RoPE in-place to q_pe of every local head [H_local, 64]
    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

// Unified multi-lane batched KV prep (kv_mode 0..3 + Helix striped 16-token ownership).
extern "C" __global__ __launch_bounds__(512) void ling32_mla_prep_kv_batched_v2(
        __nv_bfloat16* __restrict__ q_full,
        const __nv_bfloat16* __restrict__ kv_a_raw,
        const __nv_bfloat16* __restrict__ kv_a_norm,
        const uint64_t* __restrict__ kv_ptrs,
        const uint64_t* __restrict__ kv_meta_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ cache_pos,
        const int* __restrict__ pos_3d,
        int M, int H_local, float eps, float rope_theta, int rope_interleave,
        int kv_mode, int kv_rank, int kv_world) {
    LING32_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int b = row_lane[t];
    const int pt = pos_3d[t * 3 + 0];
    const int ph = pos_3d[t * 3 + 1];
    const int pw = pos_3d[t * 3 + 2];
    const int gslot = cache_pos[t];

    const int blk = gslot >> 4;
    const bool owns_kv = (kv_world <= 1) || ((blk % kv_world) == kv_rank);
    if (owns_kv) {
        const int slot = (kv_world <= 1) ? gslot : (((blk / kv_world) << 4) | (gslot & 15));
        __shared__ float s_w[16];
        __shared__ float s_lat[576];
        __shared__ uint16_t s_b[576];
        __shared__ int s_emax[18];
        const float cv = __bfloat162float(kv_a_raw[(size_t)t * 576 + tid]);
        const float wsum = l32_warp_sum(cv * cv);
        if ((tid & 31) == 0) s_w[tid >> 5] = wsum;
        __syncthreads();
        float tot = (tid < 16) ? s_w[tid] : 0.0f;
        tot = l32_warp_sum(tot);
        if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
        __syncthreads();
        const float c_norm = cv * s_w[0] * __bfloat162float(kv_a_norm[tid]);

        if (kv_mode == 0) {
            __nv_bfloat16* kv_cache = reinterpret_cast<__nv_bfloat16*>(kv_ptrs[b]);
            kv_cache[(size_t)slot * 576 + tid] = __float2bfloat16_rn(c_norm);
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                __nv_bfloat16* kpe_out = kv_cache + (size_t)slot * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    kpe_out[2 * tid]     = __float2bfloat16_rn(x0 * c - x1 * s);
                    kpe_out[2 * tid + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    kpe_out[tid]      = __float2bfloat16_rn(x0 * c - x1 * s);
                    kpe_out[tid + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
                }
            }
        } else if (kv_mode == 1) {
            s_lat[tid] = c_norm;
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_lat[512 + 2 * tid]     = x0 * c - x1 * s;
                    s_lat[512 + 2 * tid + 1] = x1 * c + x0 * s;
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_lat[512 + tid]      = x0 * c - x1 * s;
                    s_lat[512 + tid + 32] = x1 * c + x0 * s;
                }
            }
            __syncthreads();
            float lmax = fabsf(s_lat[tid]);
            if (tid < 64) lmax = fmaxf(lmax, fabsf(s_lat[512 + tid]));
            lmax = l32_warp_max(lmax);
            if ((tid & 31) == 0) s_w[tid >> 5] = lmax;
            __syncthreads();
            float amax = (tid < 16) ? s_w[tid] : 0.0f;
            amax = l32_warp_max(amax);
            if (tid == 0) {
                const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                s_w[0] = sc;
                reinterpret_cast<float*>(kv_meta_ptrs[b])[slot] = sc;
            }
            __syncthreads();
            const float inv_sc = 1.0f / s_w[0];
            uint8_t* dst = reinterpret_cast<uint8_t*>(kv_ptrs[b]) + (size_t)slot * 576;
            dst[tid] = l32_f32_to_e4m3(s_lat[tid] * inv_sc);
            if (tid < 64) dst[512 + tid] = l32_f32_to_e4m3(s_lat[512 + tid] * inv_sc);
        } else if (kv_mode == 2) {
            s_b[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(c_norm));
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                }
            }
            __syncthreads();
            l32_pack_slot_bf12(s_b, s_emax,
                               reinterpret_cast<uint8_t*>(kv_ptrs[b]) + (size_t)slot * 864,
                               reinterpret_cast<uint16_t*>(kv_meta_ptrs[b]) + slot, tid);
        } else {
            s_lat[tid] = c_norm;
            if (tid < 32) {
                float c, s;
                l32_mrope_sincos(pt, ph, pw, tid, rope_theta, &c, &s);
                const __nv_bfloat16* kpe_in = kv_a_raw + (size_t)t * 576 + 512;
                if (rope_interleave) {
                    const float x0 = __bfloat162float(kpe_in[2 * tid]);
                    const float x1 = __bfloat162float(kpe_in[2 * tid + 1]);
                    s_b[512 + 2 * tid]     = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + 2 * tid + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                } else {
                    const float x0 = __bfloat162float(kpe_in[tid]);
                    const float x1 = __bfloat162float(kpe_in[tid + 32]);
                    s_b[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * c - x1 * s));
                    s_b[512 + tid + 32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * c + x0 * s));
                }
            }
            __syncthreads();
            l32_pack_slot_nvfp4(s_lat, s_b, s_w, s_emax,
                                reinterpret_cast<uint8_t*>(kv_ptrs[b]) + (size_t)slot * 384,
                                reinterpret_cast<uint2*>(kv_meta_ptrs[b]) + slot, tid);
        }
    }

    const int total_pairs = H_local * 32;
    for (int idx = tid; idx < total_pairs; idx += 512) {
        const int h = idx >> 5;
        const int p = idx & 31;
        float c, s;
        l32_mrope_sincos(pt, ph, pw, p, rope_theta, &c, &s);
        __nv_bfloat16* qpe = q_full + ((size_t)t * H_local + h) * 192 + 128;
        if (rope_interleave) {
            const float x0 = __bfloat162float(qpe[2 * p]);
            const float x1 = __bfloat162float(qpe[2 * p + 1]);
            qpe[2 * p]     = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[2 * p + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
        } else {
            const float x0 = __bfloat162float(qpe[p]);
            const float x1 = __bfloat162float(qpe[p + 32]);
            qpe[p]      = __float2bfloat16_rn(x0 * c - x1 * s);
            qpe[p + 32] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

// =============================================================================
// 9a. C46-MLA Helix Glue Kernels:
//     1) `ling32_mla_absorb_q_bf16_hm`: absorbs local `H_local` Q heads directly into BF16 head-major
//        `q_hm[(h0 + h) * M + t, 0..576]` so a single 1-RTT AllGather yields `[H_ALL, M, 576]` with 0 transpose!
//     2) `ling32_mla_helix_pack_oml`: merges local `n_splits` partials into unnormalized FP32 `(o[512], m, l)`
//        and packs into `a2a_src[dst_rank][t][dst_h_local]` (`516` floats = `2,064 B`, exact 16 B multiple).
//     3) `ling32_mla_helix_merge_uv_gate`: online-softmax merges `W` peer slices from `a2a_dst`, multiplies
//        `W_uv`, applies sigmoid gate `g_head`, and writes `out_f16[M, H_local * 128]`.
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_mla_absorb_q_bf16_hm(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 192]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, 128, 512]
        uint16_t* __restrict__ q_hm_bf16,           // [H_ALL, M, 576] (BF16)
        int M, int H_local, int h0) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> r = 4*tid .. 4*tid+3
    if (h >= H_local || t >= M) return;
    __shared__ float qn_sh[128];
    const __nv_bfloat16* qh = q_full + ((size_t)t * H_local + h) * 192;
    qn_sh[tid] = __bfloat162float(qh[tid]);
    __syncthreads();
    const uint2* wh = reinterpret_cast<const uint2*>(w_uk + (size_t)h * 128 * 512) + tid;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        const float qv = qn_sh[d];
        const uint2 wv = __ldg(wh + (size_t)d * 128);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 f0 = __bfloat1622float2(wb[0]);
        const float2 f1 = __bfloat1622float2(wb[1]);
        a0 = fmaf(qv, f0.x, a0);
        a1 = fmaf(qv, f0.y, a1);
        a2 = fmaf(qv, f1.x, a2);
        a3 = fmaf(qv, f1.y, a3);
    }
    uint16_t* dst = q_hm_bf16 + ((size_t)(h0 + h) * M + t) * 576;
    *reinterpret_cast<uint2*>(dst + tid * 4) = l32_pack4_u16(
        __bfloat16_as_ushort(__float2bfloat16_rn(a0)),
        __bfloat16_as_ushort(__float2bfloat16_rn(a1)),
        __bfloat16_as_ushort(__float2bfloat16_rn(a2)),
        __bfloat16_as_ushort(__float2bfloat16_rn(a3)));
    if (tid < 64) {
        dst[512 + tid] = __bfloat16_as_ushort(qh[128 + tid]);
    }
}

// Grid: (H_ALL, M, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ling32_mla_helix_pack_oml(
        const float* __restrict__ partial_o,         // [H_ALL, M, n_splits, 512]
        const float* __restrict__ partial_ml,        // [H_ALL, M, n_splits, 2]
        float* __restrict__ a2a_src,                 // [world, M, h_max, 516]
        int M, int H_ALL, int n_splits, int world, int h_max) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    if (h >= H_ALL || t >= M) return;

    const size_t hb = ((size_t)h * M + t) * n_splits;
    __shared__ float m_loc, l_loc;
    if (tid == 0) {
        float mg = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) mg = fmaxf(mg, partial_ml[(hb + sp) * 2 + 0]);
        float lg = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float m = partial_ml[(hb + sp) * 2 + 0];
            const float l = partial_ml[(hb + sp) * 2 + 1];
            if (l > 0.0f) lg += l * expf(m - mg);
        }
        m_loc = (lg > 0.0f) ? mg : -1e30f;
        l_loc = lg;
    }
    __syncthreads();

    // Exact inverse of `split_balanced(H_ALL, world, r)` (`src/ling32/tp/shard.rs`)
    const int base = H_ALL / world;
    const int rem = H_ALL - base * world;
    const int split_pt = rem * (base + 1);
    int dst_r, dst_hl;
    if (h < split_pt) {
        dst_r = h / (base + 1);
        dst_hl = h - dst_r * (base + 1);
    } else {
        const int off = h - split_pt;
        dst_r = rem + off / base;
        dst_hl = off - (dst_r - rem) * base;
    }

    const size_t slice_floats = (size_t)M * h_max * 516;
    float* out = a2a_src + (size_t)dst_r * slice_floats + ((size_t)t * h_max + dst_hl) * 516;
    const float mg = m_loc;
    const float lg = l_loc;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int r = tid + k * 256;
        float acc = 0.0f;
        if (lg > 0.0f) {
            for (int sp = 0; sp < n_splits; ++sp) {
                const float m = partial_ml[(hb + sp) * 2 + 0];
                const float l = partial_ml[(hb + sp) * 2 + 1];
                if (l > 0.0f) acc = fmaf(partial_o[(hb + sp) * 512 + r], expf(m - mg), acc);
            }
        }
        out[r] = acc;
    }
    if (tid == 0) {
        out[512] = mg;
        out[513] = lg;
        out[514] = 0.0f;
        out[515] = 0.0f;
    }
}

// Grid: (H_local, 16, M), Block: (256, 1, 1) — identical geometry to `ling32_mla_merge_uv_gate`!
extern "C" __global__ __launch_bounds__(256) void ling32_mla_helix_merge_uv_gate(
        const float* __restrict__ a2a_dst,           // [world, M, h_max, 516]
        const __nv_bfloat16* __restrict__ w_uv,      // [H_local, 128, 512]
        const __nv_bfloat16* __restrict__ g_head,    // [M, H_local] (or nullptr)
        __half* __restrict__ out_f16,                // [M, H_local * 128]
        __nv_bfloat16* __restrict__ out_bf16,        // optional [M, H_local * 128]
        int M, int H_local, int world, int h_max) {
    LING32_PDL_ENTRY();
    const int h = blockIdx.x;
    const int d_tile = blockIdx.y; // 0..15
    const int t = blockIdx.z;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5, lane = tid & 31;
    const int d = d_tile * 8 + warp;
    if (h >= H_local || t >= M || d >= 128) return;

    const size_t slice_floats = (size_t)M * h_max * 516;
    const size_t slot_off = ((size_t)t * h_max + h) * 516;
    __shared__ float m_global, inv_l;
    __shared__ float s_m[8], s_l[8];
    if (tid < world) {
        const float* p = a2a_dst + (size_t)tid * slice_floats + slot_off;
        s_m[tid] = p[512];
        s_l[tid] = p[513];
    }
    __syncthreads();
    if (tid == 0) {
        float mg = -1e30f;
        for (int r = 0; r < world; ++r) {
            if (s_l[r] > 0.0f) mg = fmaxf(mg, s_m[r]);
        }
        float lg = 0.0f;
        for (int r = 0; r < world; ++r) {
            if (s_l[r] > 0.0f) lg += s_l[r] * expf(s_m[r] - mg);
        }
        m_global = mg;
        inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    __shared__ float olat[512];
    const float mg = m_global, il = inv_l;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int r = tid + k * 256;
        float acc = 0.0f;
        for (int src_r = 0; src_r < world; ++src_r) {
            if (s_l[src_r] > 0.0f) {
                const float* p = a2a_dst + (size_t)src_r * slice_floats + slot_off;
                acc = fmaf(p[r], expf(s_m[src_r] - mg), acc);
            }
        }
        olat[r] = acc * il;
    }
    __syncthreads();

    const uint4* wrow4 = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * 128 + d) * 512);
    float y = 0.0f;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx4 = step * 32 + lane;
        const int r0 = idx4 * 8;
        const uint4 wv = __ldg(wrow4 + idx4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 f0 = __bfloat1622float2(wb[0]);
        const float2 f1 = __bfloat1622float2(wb[1]);
        const float2 f2 = __bfloat1622float2(wb[2]);
        const float2 f3 = __bfloat1622float2(wb[3]);
        y = fmaf(olat[r0 + 0], f0.x, fmaf(olat[r0 + 1], f0.y, y));
        y = fmaf(olat[r0 + 2], f1.x, fmaf(olat[r0 + 3], f1.y, y));
        y = fmaf(olat[r0 + 4], f2.x, fmaf(olat[r0 + 5], f2.y, y));
        y = fmaf(olat[r0 + 6], f3.x, fmaf(olat[r0 + 7], f3.y, y));
    }
    y = l32_warp_sum(y);
    if (lane == 0) {
        if (g_head) {
            const float gl = __bfloat162float(g_head[(size_t)t * H_local + h]);
            y *= 1.0f / (1.0f + expf(-gl));
        }
        const size_t out_idx = ((size_t)t * H_local + h) * 128 + d;
        if (out_f16) out_f16[out_idx] = __float2half_rn(y);
        if (out_bf16) out_bf16[out_idx] = __float2bfloat16_rn(y);
    }
}

// =============================================================================
// 9b. High-BW Blackwell cp.async.cg + Zero-Bank-Conflict ldmatrix Split-K MLA Attention!
//     Template params:
//       - `KV_MODE`: 0=BF16 (double-buffered KV_sh[2]), 1=FP8 (vectorized E4M3 + cp.async RawBuf),
//                    2=BF12 (lossless + cp.async RawBuf), 3=NVFP4 (native E2M1 + lossless BF12 k_pe + cp.async RawBuf)
//       - `QG`: 1 (16 Q-rows, 128 threads) or 2 (32 Q-rows, 256 threads — single KV read for M=5 TP8 & Helix 32H!)
//     Runtime flags (evaluated ONCE in prologue -> 0 inner-loop overhead):
//       - `q_bf16_hm`: 0 = F32 `[M, H, 576]`; 1 = BF16 head-major `[H, M, 576]` (Helix zero-transpose!)
//       - `is_batched`: 0 = single KV (`kv_src`/`meta_src` direct ptrs); 1 = multi-lane (`blockIdx.z = b`,
//                       `kv_src`/`meta_src` are `uint64_t[B]` pointer tables, `M = B` lanes, 1 token/lane!)
//       - `start_pos`: 16-aligned logical KV start (`0` = full, `shared_prefix` = Hydragen suffix!)
//       - `kv_rank`, `kv_world`: 16-token striped Helix ownership (`kv_world <= 1` = standard replicated!)
//       - `sparse_recent`: 0 = exact full KV; >0 = Sink(64)+Recent(W) (when `kv_world <= 1`, MTP L42!)
//       - `n_splits_arg`: `(out_splits << 24) | (sp_offset << 12) | n_splits` (or plain `n_splits` if upper bits 0!)
// =============================================================================
template <int KV_MODE, int QG>
__device__ __forceinline__ void l32_mla_tc_v2_body(
        const void* __restrict__ q_ptr,
        const void* __restrict__ kv_src,
        const void* __restrict__ meta_src,
        const int* __restrict__ seq_lens,
        float* __restrict__ partial_o,
        float* __restrict__ partial_ml,
        int M, int H_dim, int n_splits_arg, float scale,
        int start_pos, int sparse_recent,
        int q_bf16_hm, int is_batched, int kv_rank, int kv_world) {
    const int n_splits  = n_splits_arg & 0xFFFu;
    const int sp_offset = (n_splits_arg >> 12) & 0xFFFu;
    const int out_splits_hi = (n_splits_arg >> 24) & 0xFFu;
    const int out_splits = out_splits_hi ? out_splits_hi : n_splits;

    constexpr int NQ_CTA = QG * 16;
    constexpr int NTHREADS = QG * 128;
    constexpr int LD_SH = 584; // +8 BF16 padding -> zero SMEM bank conflicts on ldmatrix!
    constexpr int RAW_STRIDE = (KV_MODE == 1) ? 576 : (KV_MODE == 2) ? 864 : (KV_MODE == 3) ? 384 : 0;

    const int b_lane = is_batched ? (int)blockIdx.z : 0;
    const int n_q_total = is_batched ? H_dim : (M * H_dim);
    int tile_x = (int)blockIdx.x;
    // Token-major L2 wave swizzle for head-major Helix prefill: runs all H_dim heads of each token-block
    // simultaneously in lockstep across SMs so every 16-token KV tile is shared 32x in L2 cache!
    if (!is_batched && q_bf16_hm && H_dim > 1 && M >= NQ_CTA) {
        const int n_qtiles = (n_q_total + NQ_CTA - 1) / NQ_CTA;
        const int q_per_h = n_qtiles / H_dim;
        const int swiz_lim = q_per_h * H_dim;
        if (q_per_h > 1 && tile_x < swiz_lim) {
            const int tb = tile_x / H_dim;
            const int h  = tile_x - tb * H_dim;
            tile_x = h * q_per_h + tb;
        }
    }
    const int q0 = tile_x * NQ_CTA;
    const int sp = (int)blockIdx.y;
    if (q0 >= n_q_total || sp >= n_splits) return;
    if (is_batched && b_lane >= M) return;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int tig  = lane & 3;  // 0..3
    const int qg   = (QG == 1) ? 0 : (warp >> 2);
    const int kw   = warp & 3;
    const int q_base = qg * 16;
    const int nq   = min(NQ_CTA, n_q_total - q0);

    // Resolve lane's KV / metadata pointers once in prologue
    const void* kv_base_ptr = is_batched
        ? reinterpret_cast<const void*>(reinterpret_cast<const uint64_t*>(kv_src)[b_lane])
        : kv_src;
    const void* meta_base_ptr = (is_batched && meta_src)
        ? reinterpret_cast<const void*>(reinterpret_cast<const uint64_t*>(meta_src)[b_lane])
        : meta_src;

    extern __shared__ uint8_t dyn_smem[];
    constexpr size_t Q_BYTES = (size_t)NQ_CTA * LD_SH * 2;
    constexpr size_t KV_BYTES = (KV_MODE == 0) ? (2 * 16 * LD_SH * 2) : (16 * LD_SH * 2);
    constexpr size_t RAW_BYTES = (KV_MODE == 0) ? 0 : ((size_t)16 * RAW_STRIDE);
    uint16_t (*Q_sh)[LD_SH]   = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem);
    uint16_t (*KV_sh)[LD_SH]  = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem + Q_BYTES);
    uint8_t*  raw_sh          = dyn_smem + Q_BYTES + KV_BYTES;
    size_t off_s = Q_BYTES + KV_BYTES + RAW_BYTES;
    float    (*S_red)[16][16]  = reinterpret_cast<float (*)[16][16]>(dyn_smem + off_s); off_s += (size_t)QG * 1024;
    float    (*S_red2)[16][16] = reinterpret_cast<float (*)[16][16]>(dyn_smem + off_s); off_s += (size_t)QG * 1024;
    // Per-Q-group P_sh[16][16] (512 B) aliases S_red[qg] (1024 B) strictly within the SAME Q-group -> 0 cross-QG hazard!
    uint16_t (*P_sh_qg)[16]    = reinterpret_cast<uint16_t (*)[16]>(&S_red[qg][0][0]);
    float*    m_sh            = reinterpret_cast<float*>(dyn_smem + off_s); off_s += (size_t)NQ_CTA * 4;
    float*    l_sh            = reinterpret_cast<float*>(dyn_smem + off_s); off_s += (size_t)NQ_CTA * 4;
    float*    alpha_sh        = reinterpret_cast<float*>(dyn_smem + off_s); off_s += (size_t)NQ_CTA * 4;
    int*      qlen_sh         = reinterpret_cast<int*>(dyn_smem + off_s); off_s += (size_t)NQ_CTA * 4;
    uint2*    meta_sh         = reinterpret_cast<uint2*>(dyn_smem + off_s); // 16 * 8 B = 128 B

    if (tid < NQ_CTA) {
        int ql = 0;
        if (tid < nq) {
            if (is_batched) {
                ql = seq_lens[b_lane];
            } else if (q_bf16_hm) {
                ql = seq_lens[(q0 + tid) % M];
            } else {
                ql = seq_lens[(q0 + tid) / H_dim];
            }
        }
        qlen_sh[tid] = ql;
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }

    // Load Q_sh[NQ_CTA][576] (BF16)
    if (q_bf16_hm) {
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q_ptr);
        for (unsigned int idx = (unsigned int)tid; idx < (unsigned int)(NQ_CTA * 72); idx += (unsigned int)NTHREADS) {
            const unsigned int r = idx / 72u;
            const unsigned int c8 = (idx - r * 72u) * 8u;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if ((int)r < nq) {
                const size_t qrow = is_batched
                    ? ((size_t)(q0 + r) * M + b_lane)
                    : (size_t)(q0 + r);
                u = __ldg(reinterpret_cast<const uint4*>(q16 + qrow * 576 + c8));
            }
            *reinterpret_cast<uint4*>(&Q_sh[r][c8]) = u;
        }
    } else {
        const float* qf = reinterpret_cast<const float*>(q_ptr);
        for (unsigned int idx = (unsigned int)tid; idx < (unsigned int)(NQ_CTA * 144); idx += (unsigned int)NTHREADS) {
            const unsigned int r = idx / 144u;
            const unsigned int c4 = (idx - r * 144u) * 4u;
            uint2 u = make_uint2(0u, 0u);
            if ((int)r < nq) {
                const size_t qrow = is_batched
                    ? ((size_t)b_lane * H_dim + (q0 + r))
                    : (size_t)(q0 + r);
                const float4 qv = *reinterpret_cast<const float4*>(qf + qrow * 576 + c4);
                u = l32_pack4_u16(
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.x)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.y)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.z)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.w)));
            }
            *reinterpret_cast<uint2*>(&Q_sh[r][c4]) = u;
        }
    }
    __syncthreads();

    int max_kv = 0;
    #pragma unroll
    for (int r = 0; r < NQ_CTA; ++r) max_kv = max(max_kv, qlen_sh[r]);

    // Compute exact local tile range `[t0 .. t1)` accounting for start_pos, sparse_recent, and Helix sharding
    constexpr int SINK = 64;
    const bool use_sparse = (sparse_recent > 0) && (kv_world <= 1) && (start_pos == 0);
    int recent_start = SINK;
    int local_start_tok = 0;
    int local_end_tok = 0;
    int base_vt = 0;
    int total_tiles = 0;
    if (use_sparse) {
        const int ref_kv = is_batched ? max_kv : max(max_kv, seq_lens[M - 1]);
        if (ref_kv > SINK + sparse_recent) {
            recent_start = (ref_kv - sparse_recent) & ~15;
            if (recent_start < SINK) recent_start = SINK;
            const int total_k = SINK + max(0, max_kv - recent_start);
            total_tiles = (total_k + 15) >> 4;
        } else {
            local_end_tok = max_kv;
            total_tiles = (max_kv + 15) >> 4;
        }
    } else {
        local_start_tok = (start_pos > 0) ? l32_helix_local_len(min(start_pos, max_kv), kv_rank, kv_world) : 0;
        local_end_tok   = l32_helix_local_len(max_kv, kv_rank, kv_world);
        base_vt = local_start_tok >> 4;
        const int end_vt = (local_end_tok + 15) >> 4;
        total_tiles = max(0, end_vt - base_vt);
    }

    const int t_per_sp = (total_tiles + n_splits - 1) / n_splits;
    const int t0 = sp * t_per_sp;
    const int t1 = min(t0 + t_per_sp, total_tiles);

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    auto resolve_tile = [&](int vt, int& lpk0, int& gpk0, int& nk) {
        if (use_sparse && recent_start > SINK) {
            const int vk0 = vt << 4;
            lpk0 = (vk0 < SINK) ? vk0 : (recent_start + (vk0 - SINK));
            gpk0 = lpk0;
            nk = min(16, max_kv - lpk0);
        } else {
            const int lvt = base_vt + vt;
            lpk0 = lvt << 4;
            gpk0 = (kv_world <= 1) ? lpk0 : ((lvt * kv_world + kv_rank) << 4);
            nk = min(16, local_end_tok - lpk0);
        }
    };

    auto issue_cp_tile = [&](int lpk0, int nk, int dst_stage) {
        if constexpr (KV_MODE == 0) {
            uint16_t (*dst_kv)[LD_SH] = KV_sh + dst_stage * 16;
            const __nv_bfloat16* gkv = reinterpret_cast<const __nv_bfloat16*>(kv_base_ptr);
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < 1152u; idx += (unsigned int)NTHREADS) {
                const unsigned int r = idx / 72u;
                const unsigned int c8 = (idx - r * 72u) * 8u;
                const int valid = ((int)r < nk);
                const void* gp = valid ? (const void*)(gkv + (size_t)(lpk0 + r) * 576 + c8) : (const void*)gkv;
                l32_cp_async16_pred(&dst_kv[r][c8], gp, valid ? 16 : 0);
            }
        } else {
            constexpr unsigned int N16 = (unsigned int)(16 * (RAW_STRIDE / 16));
            constexpr unsigned int R16 = (unsigned int)(RAW_STRIDE / 16);
            const uint8_t* gu8 = reinterpret_cast<const uint8_t*>(kv_base_ptr);
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < N16; idx += (unsigned int)NTHREADS) {
                const unsigned int r = idx / R16;
                const unsigned int b16 = (idx - r * R16) << 4;
                const int valid = ((int)r < nk);
                const void* gp = valid ? (const void*)(gu8 + (size_t)(lpk0 + r) * RAW_STRIDE + b16) : (const void*)gu8;
                l32_cp_async16_pred(raw_sh + (size_t)r * RAW_STRIDE + b16, gp, valid ? 16 : 0);
            }
            if (tid < 16) {
                uint2 mv = make_uint2(0u, 0u);
                if (tid < nk) {
                    if constexpr (KV_MODE == 1) {
                        mv.x = __float_as_uint(__ldg(reinterpret_cast<const float*>(meta_base_ptr) + (lpk0 + tid)));
                    } else if constexpr (KV_MODE == 2) {
                        mv.x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(meta_base_ptr) + (lpk0 + tid));
                    } else if constexpr (KV_MODE == 3) {
                        mv = __ldg(reinterpret_cast<const uint2*>(meta_base_ptr) + (lpk0 + tid));
                    }
                }
                meta_sh[tid] = mv;
            }
        }
        l32_cp_commit();
    };

    const int k_start = kw * 144;
    const int k_end   = k_start + 144;
    const int col_base = kw * 128;
    const int qg_bar  = qg + 1;
    const int a_row_ldm  = q_base + (lane & 15);
    const int a_col_ldm  = (lane >> 4) << 3;
    const int b_row0_ldm = lane & 7;
    const int b_row1_ldm = 8 + (lane & 7);
    const int b_col_ldm  = ((lane >> 3) & 1) << 3;
    const int pv_row_ldm = lane & 15;
    const uint2 z2 = make_uint2(0u, 0u);

    if (t0 < t1) {
        int cur_lpk0, cur_gpk0, cur_nk;
        resolve_tile(t0, cur_lpk0, cur_gpk0, cur_nk);
        issue_cp_tile(cur_lpk0, cur_nk, 0);
        l32_cp_wait<0>();
        __syncthreads();

        for (int vt = t0; vt < t1; ++vt) {
            const int stage = (KV_MODE == 0) ? ((vt - t0) & 1) : 0;
            uint16_t (*cur_kv)[LD_SH] = KV_sh + stage * 16;

            int nxt_lpk0 = 0, nxt_gpk0 = 0, nxt_nk = 0;
            const bool has_nxt = (vt + 1 < t1);
            if (has_nxt) resolve_tile(vt + 1, nxt_lpk0, nxt_gpk0, nxt_nk);

            // For compressed KV modes: unpack RawBuf -> KV_sh (fast SMEM->SMEM), sync, then fire async prefetch of vt+1!
            if constexpr (KV_MODE == 2) {
                #pragma unroll
                for (int idx = tid; idx < 1024; idx += NTHREADS) {
                    const int r = idx >> 6;
                    const int d0 = (idx & 63) << 2;
                    uint2 u0 = z2, u1 = z2;
                    if (r < cur_nk) {
                        const uint8_t* raw = raw_sh + (size_t)r * 864;
                        const uint32_t bc_m1 = (meta_sh[r].x & 0xFFu) - 1u;
                        const uint32_t sm0 = *reinterpret_cast<const uint32_t*>(raw + d0);
                        const uint32_t sm1 = *reinterpret_cast<const uint32_t*>(raw + 256 + d0);
                        const uint32_t ex  = *reinterpret_cast<const uint32_t*>(raw + 576 + d0);
                        u0 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1));
                        u1 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1),
                            l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1));
                    }
                    *reinterpret_cast<uint2*>(&cur_kv[r][d0]) = u0;
                    *reinterpret_cast<uint2*>(&cur_kv[r][256 + d0]) = u1;
                }
                const int kpe_tid = (QG == 3) ? (tid - 256) : tid;
                if ((unsigned int)kpe_tid < 128u) {
                    const int r = kpe_tid >> 3;
                    const int j = (kpe_tid & 7) << 2;
                    uint2 u0 = z2, u1 = z2;
                    if (r < cur_nk) {
                        const uint8_t* raw = raw_sh + (size_t)r * 864;
                        const uint32_t bk_m1 = ((meta_sh[r].x >> 8) & 0xFFu) - 1u;
                        const uint32_t sm0 = *reinterpret_cast<const uint32_t*>(raw + 512 + j);
                        const uint32_t sm1 = *reinterpret_cast<const uint32_t*>(raw + 544 + j);
                        const uint32_t ex  = *reinterpret_cast<const uint32_t*>(raw + 832 + j);
                        u0 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                        u1 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                    }
                    *reinterpret_cast<uint2*>(&cur_kv[r][512 + j]) = u0;
                    *reinterpret_cast<uint2*>(&cur_kv[r][544 + j]) = u1;
                }
                __syncthreads();
                if (has_nxt) issue_cp_tile(nxt_lpk0, nxt_nk, 0);
            } else if constexpr (KV_MODE == 1) {
                #pragma unroll
                for (unsigned int idx = (unsigned int)tid; idx < 2304u; idx += (unsigned int)NTHREADS) {
                    const unsigned int r = idx / 144u;
                    const unsigned int c4 = (idx - r * 144u) * 4u;
                    uint2 u = z2;
                    if ((int)r < cur_nk) {
                        const uint32_t w = *reinterpret_cast<const uint32_t*>(raw_sh + (size_t)r * 576 + c4);
                        const float ks = __uint_as_float(meta_sh[r].x);
                        const uint32_t h01 = l32_e4m3x2(w & 0xFFFFu);
                        const uint32_t h23 = l32_e4m3x2(w >> 16);
                        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
                        u = l32_pack4_u16(
                            __bfloat16_as_ushort(__float2bfloat16_rn(f01.x * ks)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f01.y * ks)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f23.x * ks)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f23.y * ks)));
                    }
                    *reinterpret_cast<uint2*>(&cur_kv[r][c4]) = u;
                }
                __syncthreads();
                if (has_nxt) issue_cp_tile(nxt_lpk0, nxt_nk, 0);
            } else if constexpr (KV_MODE == 3) {
                // Native SM121a E2M1 -> BF16 for c_kv[0..512) (8 elems per uint32_t = 1,024 words) + lossless BF12 k_pe[512..576)!
                #pragma unroll
                for (int idx = tid; idx < 1024; idx += NTHREADS) {
                    const int r = idx >> 6;
                    const int w = idx & 63;
                    const int g = w >> 1;
                    const int d0 = w << 3;
                    uint4 u4 = make_uint4(0u, 0u, 0u, 0u);
                    if (r < cur_nk) {
                        const uint8_t* raw = raw_sh + (size_t)r * 384;
                        const uint32_t packed = *reinterpret_cast<const uint32_t*>(raw + w * 4);
                        const uint8_t sb = raw[256 + g];
                        const float sc = __half2float(__ushort_as_half(l32_e4m3x2((uint32_t)sb) & 0xFFFFu))
                                       * __uint_as_float(meta_sh[r].x);
                        uint32_t h2[4];
                        l32_e2m1x8(packed, h2);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h2[0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h2[1]));
                        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2[2]));
                        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h2[3]));
                        const uint2 lo = l32_pack4_u16(
                            __bfloat16_as_ushort(__float2bfloat16_rn(f0.x * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f0.y * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f1.x * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f1.y * sc)));
                        const uint2 hi = l32_pack4_u16(
                            __bfloat16_as_ushort(__float2bfloat16_rn(f2.x * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f2.y * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f3.x * sc)),
                            __bfloat16_as_ushort(__float2bfloat16_rn(f3.y * sc)));
                        u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
                    }
                    *reinterpret_cast<uint4*>(&cur_kv[r][d0]) = u4;
                }
                const int kpe_tid = (QG == 3) ? (tid - 256) : tid;
                if ((unsigned int)kpe_tid < 128u) {
                    const int r = kpe_tid >> 3;
                    const int j = (kpe_tid & 7) << 2;
                    uint2 u0 = z2, u1 = z2;
                    if (r < cur_nk) {
                        const uint8_t* raw = raw_sh + (size_t)r * 384;
                        const uint32_t bk_m1 = (meta_sh[r].y & 0xFFu) - 1u;
                        const uint32_t sm0 = *reinterpret_cast<const uint32_t*>(raw + 288 + j);
                        const uint32_t sm1 = *reinterpret_cast<const uint32_t*>(raw + 320 + j);
                        const uint32_t ex  = *reinterpret_cast<const uint32_t*>(raw + 352 + j);
                        u0 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                        u1 = l32_pack4_u16(
                            l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                            l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                    }
                    *reinterpret_cast<uint2*>(&cur_kv[r][512 + j]) = u0;
                    *reinterpret_cast<uint2*>(&cur_kv[r][544 + j]) = u1;
                }
                __syncthreads();
                if (has_nxt) issue_cp_tile(nxt_lpk0, nxt_nk, 0);
            } else {
                // KV_MODE == 0 (BF16): double-buffered KV_sh[2], prefetch vt+1 directly into KV_sh[stage^1]!
                if (has_nxt) issue_cp_tile(nxt_lpk0, nxt_nk, stage ^ 1);
            }

            // 1. S[NQ_CTA, 16] = Q_sh[NQ_CTA, 576] @ cur_kv[16, 576]^T via 4-way K-split + dual-accum MMA (2x fewer Q_sh loads, 2x MMA ILP!)
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = k_start; kk < k_end; kk += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, c0, c1;
                l32_ldmatrix_x4(a0, a1, a2, a3, &Q_sh[a_row_ldm][kk + a_col_ldm]);
                l32_ldmatrix_x2(b0, b1, &cur_kv[b_row0_ldm][kk + b_col_ldm]);
                l32_ldmatrix_x2(c0, c1, &cur_kv[b_row1_ldm][kk + b_col_ldm]);
                l32_mma_bf16(s0, a0, a1, a2, a3, b0, b1);
                l32_mma_bf16(s1, a0, a1, a2, a3, c0, c1);
            }
            if (kw == 0) {
                S_red[qg][gid][2 * tig]             = s0[0];
                S_red[qg][gid][2 * tig + 1]         = s0[1];
                S_red[qg][gid + 8][2 * tig]         = s0[2];
                S_red[qg][gid + 8][2 * tig + 1]     = s0[3];
                S_red[qg][gid][8 + 2 * tig]         = s1[0];
                S_red[qg][gid][8 + 2 * tig + 1]     = s1[1];
                S_red[qg][gid + 8][8 + 2 * tig]     = s1[2];
                S_red[qg][gid + 8][8 + 2 * tig + 1] = s1[3];
            } else if (kw == 1) {
                S_red2[qg][gid][2 * tig]             = s0[0];
                S_red2[qg][gid][2 * tig + 1]         = s0[1];
                S_red2[qg][gid + 8][2 * tig]         = s0[2];
                S_red2[qg][gid + 8][2 * tig + 1]     = s0[3];
                S_red2[qg][gid][8 + 2 * tig]         = s1[0];
                S_red2[qg][gid][8 + 2 * tig + 1]     = s1[1];
                S_red2[qg][gid + 8][8 + 2 * tig]     = s1[2];
                S_red2[qg][gid + 8][8 + 2 * tig + 1] = s1[3];
            }
            if constexpr (QG == 1) { __syncthreads(); } else { asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory"); }
            if (kw == 2) {
                S_red[qg][gid][2 * tig]             += s0[0];
                S_red[qg][gid][2 * tig + 1]         += s0[1];
                S_red[qg][gid + 8][2 * tig]         += s0[2];
                S_red[qg][gid + 8][2 * tig + 1]     += s0[3];
                S_red[qg][gid][8 + 2 * tig]         += s1[0];
                S_red[qg][gid][8 + 2 * tig + 1]     += s1[1];
                S_red[qg][gid + 8][8 + 2 * tig]     += s1[2];
                S_red[qg][gid + 8][8 + 2 * tig + 1] += s1[3];
            } else if (kw == 3) {
                S_red2[qg][gid][2 * tig]             += s0[0];
                S_red2[qg][gid][2 * tig + 1]         += s0[1];
                S_red2[qg][gid + 8][2 * tig]         += s0[2];
                S_red2[qg][gid + 8][2 * tig + 1]     += s0[3];
                S_red2[qg][gid][8 + 2 * tig]         += s1[0];
                S_red2[qg][gid][8 + 2 * tig + 1]     += s1[1];
                S_red2[qg][gid + 8][8 + 2 * tig]     += s1[2];
                S_red2[qg][gid + 8][8 + 2 * tig + 1] += s1[3];
            }
            if constexpr (QG == 1) { __syncthreads(); } else { asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory"); }

            // 2. Per-Q-group exact FP32 online softmax (16 rows in parallel per Q-group; P_sh aliases S_red!)
            if (kw == 0 && lane < 16) {
                const int qr = lane;
                const int q_idx = q_base + qr;
                const int ql = qlen_sh[q_idx];
                float row_s[16];
                float rmax = m_sh[q_idx];
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const int kp = cur_gpk0 + c;
                    if (q_idx < nq && c < cur_nk && kp < ql) {
                        const float sc = (S_red[qg][qr][c] + S_red2[qg][qr][c]) * scale;
                        row_s[c] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[c] = -1e30f;
                    }
                }
                const float m_old = m_sh[q_idx];
                const float alpha = (rmax > -1e29f) ? __expf(m_old - rmax) : 1.0f;
                float l_add = 0.0f;
                // Sync the 16 softmax lanes before writing P_sh over S_red (prevents row-alias hazard!)
                __syncwarp(0x0000FFFFu);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float p = (row_s[c] > -1e29f) ? __expf(row_s[c] - rmax) : 0.0f;
                    P_sh_qg[qr][c] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                    l_add += p;
                }
                m_sh[q_idx] = rmax;
                l_sh[q_idx] = fmaf(l_sh[q_idx], alpha, l_add);
                alpha_sh[q_idx] = alpha;
            }
            if constexpr (QG == 1) { __syncthreads(); } else { asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory"); }

            // 3. Rescale O_acc (fast-skip when alpha==1.0!) & accumulate P_sh @ cur_kv via zero-conflict ldmatrix.x2.trans + BF16 MMA
            const float aa = alpha_sh[q_base + gid];
            const float ab = alpha_sh[q_base + gid + 8];
            if (aa != 1.0f || ab != 1.0f) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    o_acc[j][0] *= aa; o_acc[j][1] *= aa;
                    o_acc[j][2] *= ab; o_acc[j][3] *= ab;
                }
            }
            uint32_t p0, p1, p2, p3;
            l32_ldmatrix_x4(p0, p1, p2, p3, &P_sh_qg[lane & 15][(lane >> 4) << 3]);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t b0, b1;
                l32_ldmatrix_x2_trans(b0, b1, &cur_kv[pv_row_ldm][col_base + j * 8]);
                l32_mma_bf16(o_acc[j], p0, p1, p2, p3, b0, b1);
            }

            if (has_nxt) {
                l32_cp_wait<0>();
                __syncthreads();
                cur_lpk0 = nxt_lpk0;
                cur_gpk0 = nxt_gpk0;
                cur_nk   = nxt_nk;
            }
        }
    }

    // Epilogue: write partials into `[row_out, out_splits, 512]` & `[row_out, out_splits, 2]`
    const int dst_sp = sp_offset + sp;
    const int r0 = q_base + gid;
    const int r1 = q_base + gid + 8;
    auto out_row = [&](int r_local) -> size_t {
        if (is_batched) {
            return q_bf16_hm ? ((size_t)(q0 + r_local) * M + b_lane) : ((size_t)b_lane * H_dim + (q0 + r_local));
        }
        return (size_t)(q0 + r_local);
    };
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = col_base + j * 8 + 2 * tig;
        if (r0 < nq) {
            float* po = partial_o + (out_row(r0) * out_splits + dst_sp) * 512;
            po[c0]     = o_acc[j][0];
            po[c0 + 1] = o_acc[j][1];
        }
        if (r1 < nq) {
            float* po = partial_o + (out_row(r1) * out_splits + dst_sp) * 512;
            po[c0]     = o_acc[j][2];
            po[c0 + 1] = o_acc[j][3];
        }
    }
    if (tid < nq) {
        const size_t base = (out_row(tid) * out_splits + dst_sp) * 2;
        partial_ml[base + 0] = m_sh[tid];
        partial_ml[base + 1] = l_sh[tid];
    }
}

#define L32_DEF_TC_V2(NAME, MODE, QG, LB) \
extern "C" __global__ __launch_bounds__(LB) void NAME( \
        const void* __restrict__ q_ptr, const void* __restrict__ kv_src, const void* __restrict__ meta_src, \
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml, \
        int M, int H_dim, int n_splits_arg, float scale, \
        int start_pos, int sparse_recent, int q_bf16_hm, int is_batched, int kv_rank, int kv_world) { \
    LING32_PDL_ENTRY(); \
    l32_mla_tc_v2_body<MODE, QG>(q_ptr, kv_src, meta_src, seq_lens, partial_o, partial_ml, \
        M, H_dim, n_splits_arg, scale, start_pos, sparse_recent, q_bf16_hm, is_batched, kv_rank, kv_world); \
}

L32_DEF_TC_V2(ling32_mla_tc16_v2_bf16,  0, 1, 128)
L32_DEF_TC_V2(ling32_mla_tc16_v2_fp8,   1, 1, 128)
L32_DEF_TC_V2(ling32_mla_tc16_v2_bf12,  2, 1, 128)
L32_DEF_TC_V2(ling32_mla_tc16_v2_nvfp4, 3, 1, 128)
L32_DEF_TC_V2(ling32_mla_tc32_v2_bf16,  0, 2, 256)
L32_DEF_TC_V2(ling32_mla_tc32_v2_fp8,   1, 2, 256)
L32_DEF_TC_V2(ling32_mla_tc32_v2_bf12,  2, 2, 256)
L32_DEF_TC_V2(ling32_mla_tc32_v2_nvfp4, 3, 2, 256)
L32_DEF_TC_V2(ling32_mla_tc48_v2_bf16,  0, 3, 384)
L32_DEF_TC_V2(ling32_mla_tc48_v2_fp8,   1, 3, 384)
L32_DEF_TC_V2(ling32_mla_tc48_v2_bf12,  2, 3, 384)
L32_DEF_TC_V2(ling32_mla_tc48_v2_nvfp4, 3, 3, 384)
#undef L32_DEF_TC_V2

// =============================================================================
// 9c. Upgraded 64-Query Split-K MLA Prefill (`tc64_v2`): adds NVFP4 (`KV_MODE=3`),
//     Helix striped 16-token KV (`kv_rank`, `kv_world`), and BF16 head-major Q (`q_bf16_hm`)!
//     Dynamic SMEM: 100,608 B (98.25 KiB < 99 KiB), Block: 512, 0 spills!
// =============================================================================
template <int KV_MODE>
__device__ __forceinline__ void l32_mla_prefill_tc64_v2_body(
        const void* __restrict__ q_ptr,
        const void* __restrict__ kv_src,
        const void* __restrict__ meta_src,
        const int* __restrict__ seq_lens,
        float* __restrict__ partial_o,
        float* __restrict__ partial_ml,
        int M, int H_dim, int n_splits_arg, float scale,
        int q_bf16_hm, int kv_rank, int kv_world) {
    const int n_splits = n_splits_arg & 0xFFFu;
    const int sp_offset = (n_splits_arg >> 12) & 0xFFFu;
    const int out_splits_hi = (n_splits_arg >> 24) & 0xFFu;
    const int out_splits = out_splits_hi ? out_splits_hi : n_splits;
    const int n_q_total = M * H_dim;
    int tile_x = (int)blockIdx.x;
    // Token-major L2 wave swizzle for head-major Helix prefill: runs all H_dim heads of each 64-token block
    // simultaneously across SMs so every 16-token KV tile is shared 32x in L2 cache (prevents L2 thrashing at 128K-256K!).
    if (q_bf16_hm && H_dim > 1 && M >= 64) {
        const int n_qtiles = (n_q_total + 63) >> 6;
        const int q_per_h = n_qtiles / H_dim;
        const int swiz_lim = q_per_h * H_dim;
        if (q_per_h > 1 && tile_x < swiz_lim) {
            const int tb = tile_x / H_dim;
            const int h  = tile_x - tb * H_dim;
            tile_x = h * q_per_h + tb;
        }
    }
    const int q0 = tile_x * 64;
    const int sp = (int)blockIdx.y;
    if (q0 >= n_q_total || sp >= n_splits) return;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int qg   = warp >> 2;
    const int kw   = warp & 3;
    const int q_base = qg * 16;
    const int nq   = min(64, n_q_total - q0);

    constexpr int LD_SH = 584;
    extern __shared__ uint8_t dyn_smem[];
    uint16_t (*Q_sh)[LD_SH]   = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem + 0);
    uint16_t (*KV_sh)[LD_SH]  = reinterpret_cast<uint16_t (*)[LD_SH]>(dyn_smem + 74752);
    float    (*S_red)[16][16] = reinterpret_cast<float (*)[16][16]>(dyn_smem + 93440);
    // Per-Q-group P_sh[16][16] (512 B) aliases S_red[qg] (1024 B) strictly within the SAME Q-group -> saves 2 KiB SMEM!
    uint16_t (*P_sh_qg)[16]   = reinterpret_cast<uint16_t (*)[16]>(&S_red[qg][0][0]);
    float*    m_sh            = reinterpret_cast<float*>(dyn_smem + 97536);
    float*    l_sh            = reinterpret_cast<float*>(dyn_smem + 97792);
    float*    alpha_sh        = reinterpret_cast<float*>(dyn_smem + 98048);
    int*      qlen_sh         = reinterpret_cast<int*>(dyn_smem + 98304);

    if (tid < 64) {
        int ql = 0;
        if (tid < nq) {
            const int t = q_bf16_hm ? ((q0 + tid) % M) : ((q0 + tid) / H_dim);
            ql = seq_lens[t];
        }
        qlen_sh[tid] = ql;
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }

    if (q_bf16_hm) {
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q_ptr);
        for (unsigned int idx = (unsigned int)tid; idx < 4608u; idx += 512u) {
            const unsigned int r = idx / 72u;
            const unsigned int c8 = (idx - r * 72u) * 8u;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if ((int)r < nq) u = __ldg(reinterpret_cast<const uint4*>(q16 + (size_t)(q0 + r) * 576 + c8));
            *reinterpret_cast<uint4*>(&Q_sh[r][c8]) = u;
        }
    } else {
        const float* qf = reinterpret_cast<const float*>(q_ptr);
        for (unsigned int idx = (unsigned int)tid; idx < 9216u; idx += 512u) {
            const unsigned int r = idx / 144u;
            const unsigned int c4 = (idx - r * 144u) * 4u;
            uint2 u = make_uint2(0u, 0u);
            if ((int)r < nq) {
                const float4 qv = *reinterpret_cast<const float4*>(qf + (size_t)(q0 + r) * 576 + c4);
                u = l32_pack4_u16(
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.x)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.y)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.z)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(qv.w)));
            }
            *reinterpret_cast<uint2*>(&Q_sh[r][c4]) = u;
        }
    }
    __syncthreads();

    int max_kv = 0;
    #pragma unroll 4
    for (int r = 0; r < 64; ++r) max_kv = max(max_kv, qlen_sh[r]);

    const int local_end_tok = l32_helix_local_len(max_kv, kv_rank, kv_world);
    const int total_tiles = (local_end_tok + 15) >> 4;
    const int t_per_sp = (total_tiles + n_splits - 1) / n_splits;
    const int t0 = sp * t_per_sp;
    const int t1 = min(t0 + t_per_sp, total_tiles);

    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    const uint2 z2 = make_uint2(0u, 0u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int k_start = (kw & 1) * 288;
    const int k_end = k_start + 288;
    const int n_off = (kw >> 1) * 8;
    const int col_base = kw * 128;
    const int qg_bar = qg + 1;
    const int a_row_ldm = q_base + (lane & 15);
    const int a_col_ldm = (lane >> 4) << 3;
    const int b_row_ldm = n_off + (lane & 7);
    const int b_col_ldm = ((lane >> 3) & 1) << 3;
    const int pv_row_ldm = lane & 15;

    for (int vt = t0; vt < t1; ++vt) {
        const int lpk0 = vt << 4;
        const int gpk0 = (kv_world <= 1) ? lpk0 : ((vt * kv_world + kv_rank) << 4);
        const int nk = min(16, local_end_tok - lpk0);

        if constexpr (KV_MODE == 2) {
            const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_src);
            const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(meta_src);
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = tid + iter * 512;
                const int r = idx >> 6;
                const int d0 = (idx & 63) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(lpk0 + r) * 864;
                    const uint32_t bc_m1 = ((uint32_t)__ldg(kv_base + lpk0 + r) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + d0));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 256 + d0));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 576 + d0));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bc_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bc_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bc_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][d0]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][256 + d0]) = u1;
            }
            if (tid < 128) {
                const int r = tid >> 3;
                const int j = (tid & 7) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(lpk0 + r) * 864;
                    const uint32_t bk_m1 = (((uint32_t)__ldg(kv_base + lpk0 + r) >> 8) & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 512 + j));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 544 + j));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 832 + j));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][512 + j]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][544 + j]) = u1;
            }
        } else if constexpr (KV_MODE == 0) {
            const __nv_bfloat16* kv_bf16 = reinterpret_cast<const __nv_bfloat16*>(kv_src);
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < 1152u; idx += 512u) {
                const unsigned int r = idx / 72u;
                const unsigned int c8 = (idx - r * 72u) * 8u;
                uint4 v = z4;
                if ((int)r < nk) v = __ldg(reinterpret_cast<const uint4*>(kv_bf16 + (size_t)(lpk0 + r) * 576 + c8));
                *reinterpret_cast<uint4*>(&KV_sh[r][c8]) = v;
            }
        } else if constexpr (KV_MODE == 1) {
            const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_src);
            const float* kv_scale = reinterpret_cast<const float*>(meta_src);
            #pragma unroll
            for (unsigned int idx = (unsigned int)tid; idx < 2304u; idx += 512u) {
                const unsigned int r = idx / 144u;
                const unsigned int c4 = (idx - r * 144u) * 4u;
                uint2 u = z2;
                if ((int)r < nk) {
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kv_u8 + (size_t)(lpk0 + r) * 576 + c4));
                    const float ks = __ldg(kv_scale + lpk0 + r);
                    const uint32_t h01 = l32_e4m3x2(w & 0xFFFFu);
                    const uint32_t h23 = l32_e4m3x2(w >> 16);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
                    u = l32_pack4_u16(
                        __bfloat16_as_ushort(__float2bfloat16_rn(f01.x * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f01.y * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f23.x * ks)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f23.y * ks)));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][c4]) = u;
            }
        } else {
            const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_src);
            const uint2* kv_meta = reinterpret_cast<const uint2*>(meta_src);
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = tid + iter * 512;
                const int r = idx >> 6;
                const int w = idx & 63;
                const int g = w >> 1;
                const int d0 = w << 3;
                uint4 u4 = z4;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(lpk0 + r) * 384;
                    const uint2 meta = __ldg(kv_meta + lpk0 + r);
                    const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(kv + w * 4));
                    const uint8_t sb = __ldg(kv + 256 + g);
                    const float sc = __half2float(__ushort_as_half(l32_e4m3x2((uint32_t)sb) & 0xFFFFu))
                                   * __uint_as_float(meta.x);
                    uint32_t h2[4];
                    l32_e2m1x8(packed, h2);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h2[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h2[1]));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2[2]));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h2[3]));
                    const uint2 lo = l32_pack4_u16(
                        __bfloat16_as_ushort(__float2bfloat16_rn(f0.x * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f0.y * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f1.x * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f1.y * sc)));
                    const uint2 hi = l32_pack4_u16(
                        __bfloat16_as_ushort(__float2bfloat16_rn(f2.x * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f2.y * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f3.x * sc)),
                        __bfloat16_as_ushort(__float2bfloat16_rn(f3.y * sc)));
                    u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
                *reinterpret_cast<uint4*>(&KV_sh[r][d0]) = u4;
            }
            if (tid < 128) {
                const int r = tid >> 3;
                const int j = (tid & 7) << 2;
                uint2 u0 = z2, u1 = z2;
                if (r < nk) {
                    const uint8_t* kv = kv_u8 + (size_t)(lpk0 + r) * 384;
                    const uint32_t bk_m1 = (__ldg(kv_meta + lpk0 + r).y & 0xFFu) - 1u;
                    const uint32_t sm0 = __ldg(reinterpret_cast<const uint32_t*>(kv + 288 + j));
                    const uint32_t sm1 = __ldg(reinterpret_cast<const uint32_t*>(kv + 320 + j));
                    const uint32_t ex  = __ldg(reinterpret_cast<const uint32_t*>(kv + 352 + j));
                    u0 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm0        & 0xFFu,  ex        & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >>  8) & 0xFFu, (ex >>  8) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 16) & 0xFFu, (ex >> 16) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm0 >> 24) & 0xFFu, (ex >> 24) & 0xFu, bk_m1));
                    u1 = l32_pack4_u16(
                        l32_bf12_dec_u16( sm1        & 0xFFu, (ex >>  4) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >>  8) & 0xFFu, (ex >> 12) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 16) & 0xFFu, (ex >> 20) & 0xFu, bk_m1),
                        l32_bf12_dec_u16((sm1 >> 24) & 0xFFu, (ex >> 28) & 0xFu, bk_m1));
                }
                *reinterpret_cast<uint2*>(&KV_sh[r][512 + j]) = u0;
                *reinterpret_cast<uint2*>(&KV_sh[r][544 + j]) = u1;
            }
        }
        __syncthreads();

        float s_a[4] = {0.f, 0.f, 0.f, 0.f};
        float s_b[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 3
        for (int kk = k_start; kk < k_end; kk += 32) {
            uint32_t a0, a1, a2, a3, b0, b1;
            l32_ldmatrix_x4(a0, a1, a2, a3, &Q_sh[a_row_ldm][kk + a_col_ldm]);
            l32_ldmatrix_x2(b0, b1, &KV_sh[b_row_ldm][kk + b_col_ldm]);
            l32_mma_bf16(s_a, a0, a1, a2, a3, b0, b1);
            l32_ldmatrix_x4(a0, a1, a2, a3, &Q_sh[a_row_ldm][kk + 16 + a_col_ldm]);
            l32_ldmatrix_x2(b0, b1, &KV_sh[b_row_ldm][kk + 16 + b_col_ldm]);
            l32_mma_bf16(s_b, a0, a1, a2, a3, b0, b1);
        }
        const float s[4] = { s_a[0] + s_b[0], s_a[1] + s_b[1], s_a[2] + s_b[2], s_a[3] + s_b[3] };
        if ((kw & 1) == 0) {
            S_red[qg][gid][n_off + 2 * tig]         = s[0];
            S_red[qg][gid][n_off + 2 * tig + 1]     = s[1];
            S_red[qg][gid + 8][n_off + 2 * tig]     = s[2];
            S_red[qg][gid + 8][n_off + 2 * tig + 1] = s[3];
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");
        if ((kw & 1) == 1) {
            S_red[qg][gid][n_off + 2 * tig]         += s[0];
            S_red[qg][gid][n_off + 2 * tig + 1]     += s[1];
            S_red[qg][gid + 8][n_off + 2 * tig]     += s[2];
            S_red[qg][gid + 8][n_off + 2 * tig + 1] += s[3];
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");

        if (kw == 0 && lane < 16) {
            const int qr = lane;
            const int q_idx = q_base + qr;
            const int ql = qlen_sh[q_idx];
            float row_s[16];
            float rmax = m_sh[q_idx];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int kp = gpk0 + c;
                if (q_idx < nq && c < nk && kp < ql) {
                    const float sc = S_red[qg][qr][c] * scale;
                    row_s[c] = sc;
                    rmax = fmaxf(rmax, sc);
                } else {
                    row_s[c] = -1e30f;
                }
            }
            const float m_old = m_sh[q_idx];
            const float alpha = (rmax > -1e29f) ? __expf(m_old - rmax) : 1.0f;
            float l_add = 0.0f;
            __syncwarp(0x0000FFFFu);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (row_s[c] > -1e29f) ? __expf(row_s[c] - rmax) : 0.0f;
                P_sh_qg[qr][c] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                l_add += p;
            }
            m_sh[q_idx] = rmax;
            l_sh[q_idx] = fmaf(l_sh[q_idx], alpha, l_add);
            alpha_sh[q_idx] = alpha;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(qg_bar) : "memory");

        const float aa = alpha_sh[q_base + gid];
        const float ab = alpha_sh[q_base + gid + 8];
        if (aa != 1.0f || ab != 1.0f) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= aa; o_acc[j][1] *= aa;
                o_acc[j][2] *= ab; o_acc[j][3] *= ab;
            }
        }
        uint32_t p0, p1, p2, p3;
        l32_ldmatrix_x4(p0, p1, p2, p3, &P_sh_qg[lane & 15][(lane >> 4) << 3]);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t b0, b1;
            l32_ldmatrix_x2_trans(b0, b1, &KV_sh[pv_row_ldm][col_base + j * 8]);
            l32_mma_bf16(o_acc[j], p0, p1, p2, p3, b0, b1);
        }
        __syncthreads();
    }

    const int dst_sp = sp_offset + sp;
    const int r0 = q_base + gid;
    const int r1 = q_base + gid + 8;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = col_base + j * 8 + 2 * tig;
        if (r0 < nq) {
            float* po = partial_o + ((size_t)(q0 + r0) * out_splits + dst_sp) * 512;
            po[c0]     = o_acc[j][0];
            po[c0 + 1] = o_acc[j][1];
        }
        if (r1 < nq) {
            float* po = partial_o + ((size_t)(q0 + r1) * out_splits + dst_sp) * 512;
            po[c0]     = o_acc[j][2];
            po[c0 + 1] = o_acc[j][3];
        }
    }
    if (tid < nq) {
        const size_t base = ((size_t)(q0 + tid) * out_splits + dst_sp) * 2;
        partial_ml[base + 0] = m_sh[tid];
        partial_ml[base + 1] = l_sh[tid];
    }
}

#define L32_DEF_TC64_V2(NAME, MODE) \
extern "C" __global__ __launch_bounds__(512, 1) void NAME( \
        const void* __restrict__ q_ptr, const void* __restrict__ kv_src, const void* __restrict__ meta_src, \
        const int* __restrict__ seq_lens, float* __restrict__ partial_o, float* __restrict__ partial_ml, \
        int M, int H_dim, int n_splits_arg, float scale, int q_bf16_hm, int kv_rank, int kv_world) { \
    LING32_PDL_ENTRY(); \
    l32_mla_prefill_tc64_v2_body<MODE>(q_ptr, kv_src, meta_src, seq_lens, partial_o, partial_ml, \
        M, H_dim, n_splits_arg, scale, q_bf16_hm, kv_rank, kv_world); \
}

L32_DEF_TC64_V2(ling32_mla_prefill_tc64_v2_bf16,  0)
L32_DEF_TC64_V2(ling32_mla_prefill_tc64_v2_fp8,   1)
L32_DEF_TC64_V2(ling32_mla_prefill_tc64_v2_bf12,  2)
L32_DEF_TC64_V2(ling32_mla_prefill_tc64_v2_nvfp4, 3)
#undef L32_DEF_TC64_V2
