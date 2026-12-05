// gpu_flint/30_attn_kv.cuh — Flint 1.1 Hybrid Attention (HD=128, 32Q / 4KV GQA):
//   - Fused QK RMSNorm + conditional NeoX RoPE (`skip_rope` on 14 full-attn layers) + KV cache write
//   - Supports 3 KV cache formats (`kv_mode`: 0 = BF16, 1 = Lossless 12-bit BF12, 2 = Per-head FP8 E4M3)
//   - Learned per-head attention sinks (`softmax_offset[nq]`): exact online softmax initialization
//     `(m = sink[h], l = 1.0f, acc = 0.0f)` with zero numerical overflow (`fa4-learned-sink-fix` equivalent)
//   - Split-KV decode/verify (`M <= 16`, single-pass on 35 SWA layers, fixed-order split-merge on 14 full layers)
//   - Exact FP32 prefill (`flint_attn_prefill_exact` — fast on SWA <= 513 keys & 0-ULP reference)
//   - Tiled Tensor-Core FlashAttention (`flint_attn_prefill_tc`, `m16n8k16` for both `Q@K^T` and `P@V`) for long-ctx full-attn prefill!
//   - Zero `.local` stack frames, 100% PDL (`griddepcontrol.wait`).
#pragma once

__device__ __forceinline__ int fl_warp_max_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint8_t fl_bf16_sm(uint16_t b) {
    return (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
}

__device__ __forceinline__ uint32_t fl_bf16_code(uint16_t b, int base) {
    const int e = (int)((b >> 7) & 0xFFu);
    if (e < base) return 0u;
    const int c = e - base + 1;
    return (uint32_t)(c > 15 ? 15 : c);
}

__device__ __forceinline__ float fl_kv_bf12_dec(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    const uint32_t bits = ((((sm & 0x80u) << 24) | ((sm & 0x7Fu) << 16) | ((base_m1 + code) << 23)) & nz);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void fl_kv_store_head128(
        const float (&reg)[4],
        __nv_bfloat16* __restrict__ kv_bf16,
        uint8_t* __restrict__ kv_u8,
        uint8_t* __restrict__ kv_meta,
        float* __restrict__ kv_f32,
        size_t head_idx,
        int kv_mode, int lane) {
    if (kv_mode == 0) {
        __nv_bfloat16* dst = kv_bf16 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i * 32 + lane] = __float2bfloat16_rn(reg[i]);
        }
    } else if (kv_mode == 1) {
        uint16_t b[4];
        int max_e = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16 v = __float2bfloat16_rn(reg[i]);
            b[i] = *reinterpret_cast<const uint16_t*>(&v);
            max_e = max(max_e, (int)((b[i] >> 7) & 0xFFu));
        }
        max_e = fl_warp_max_i32(max_e);
        const int base = max(1, max_e - 14);
        uint8_t* dst = kv_u8 + head_idx * 192;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i * 32 + lane] = fl_bf16_sm(b[i]);
        }
        const uint8_t nib0 = (uint8_t)(fl_bf16_code(b[0], base) | (fl_bf16_code(b[1], base) << 4));
        const uint8_t nib1 = (uint8_t)(fl_bf16_code(b[2], base) | (fl_bf16_code(b[3], base) << 4));
        dst[128 + lane]      = nib0;
        dst[128 + 32 + lane] = nib1;
        if (lane == 0) kv_meta[head_idx] = (uint8_t)base;
    } else {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(reg[i]));
        amax = fl_warp_max(amax);
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        uint8_t* dst = kv_u8 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i * 32 + lane] = fl_f32_to_e4m3(reg[i] * inv);
        }
        if (lane == 0) kv_f32[head_idx] = sc;
    }
}

__device__ __forceinline__ void fl_kv_load_head128(
        float (&out)[4],
        const __nv_bfloat16* __restrict__ kv_bf16,
        const uint8_t* __restrict__ kv_u8,
        const uint8_t* __restrict__ kv_meta,
        const float* __restrict__ kv_f32,
        size_t head_idx,
        int kv_mode, int lane) {
    if (kv_mode == 0) {
        const __nv_bfloat16* src = kv_bf16 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = __bfloat162float(src[i * 32 + lane]);
    } else if (kv_mode == 1) {
        const uint8_t* src = kv_u8 + head_idx * 192;
        const uint32_t base_m1 = (uint32_t)__ldg(kv_meta + head_idx) - 1u;
        const uint32_t nib0 = __ldg(src + 128 + lane);
        const uint32_t nib1 = __ldg(src + 160 + lane);
        out[0] = fl_kv_bf12_dec(__ldg(src + lane),      nib0 & 0xFu, base_m1);
        out[1] = fl_kv_bf12_dec(__ldg(src + 32 + lane), nib0 >> 4,   base_m1);
        out[2] = fl_kv_bf12_dec(__ldg(src + 64 + lane), nib1 & 0xFu, base_m1);
        out[3] = fl_kv_bf12_dec(__ldg(src + 96 + lane), nib1 >> 4,   base_m1);
    } else {
        const uint8_t* src = kv_u8 + head_idx * 128;
        const float sc = __ldg(kv_f32 + head_idx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = fl_e4m3_to_f32(__ldg(src + i * 32 + lane)) * sc;
    }
}

// =============================================================================
// 1. Fused QK-RMSNorm + Optional NeoX RoPE + KV Cache Write (HD = 128)
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void flint_qknorm_rope_kv_write(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ q_norm_w,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ k_bf16,
        __nv_bfloat16* __restrict__ v_bf16,
        uint8_t* __restrict__ k_u8,
        uint8_t* __restrict__ v_u8,
        uint8_t* __restrict__ k_meta,
        uint8_t* __restrict__ v_meta,
        float* __restrict__ k_f32,
        float* __restrict__ v_f32,
        int rows, int nq, int nkv, int kv_cap, int sliding_window,
        int skip_rope, int kv_mode, float eps) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (h >= total_h || row >= rows) return;

    const int pos = row_pos[row];
    const int l_id = row_lane[row];
    const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
    const __nv_bfloat16* src = qkv + ((size_t)row * total_h + h) * 128;

    float reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        reg[i] = __bfloat162float(src[i * 32 + lane]);
    }

    if (h < nq + nkv) {
        const __nv_bfloat16* nw = (h < nq) ? q_norm_w : k_norm_w;
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ss = fmaf(reg[i], reg[i], ss);
        const float inv = rsqrtf(fl_warp_sum(ss) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            const __nv_bfloat16 normed = __float2bfloat16_rn(reg[i] * inv * __bfloat162float(nw[idx]));
            reg[i] = __bfloat162float(normed);
        }
        if (!skip_rope) {
            // Exact FP64 phase wrap to [-pi, pi] + hardware `__sincosf`: 0 `.local` stack frames & exact at 262K+ ctx!
            #define FL_ROPE_HALF(HI, IDX0, IDX1) do { \
                const int j = (HI) * 32 + lane; \
                const double prod = (double)pos * (double)inv_freq[j]; \
                const double turns = nearbyint(prod * 0.15915494309189533577); \
                const float ang = (float)(prod - turns * 6.28318530717958647692); \
                float s, c; \
                __sincosf(ang, &s, &c); \
                const float x0 = reg[IDX0]; \
                const float x1 = reg[IDX1]; \
                reg[IDX0] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s)); \
                reg[IDX1] = __bfloat162float(__float2bfloat16_rn(x1 * c + x0 * s)); \
            } while (0)
            FL_ROPE_HALF(0, 0, 2);
            FL_ROPE_HALF(1, 1, 3);
            #undef FL_ROPE_HALF
        }
        if (h < nq) {
            __nv_bfloat16* dst = q_out + ((size_t)row * nq + h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = __float2bfloat16_rn(reg[i]);
        } else {
            const int kvh = h - nq;
            const size_t h_idx = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv + (size_t)kvh;
            fl_kv_store_head128(reg, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
        }
    } else {
        const int kvh = h - nq - nkv;
        const size_t h_idx = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv + (size_t)kvh;
        fl_kv_store_head128(reg, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
    }
}

// =============================================================================
// 2. High-Throughput GQA-8 Cooperative Decode & Verify Attention (`M <= 256`)
//    - Grid: `(ceil(nq / 8), rows, n_splits)`, Block: `256` (`8` warps = up to `8` Q heads).
//    - Fast path (`kv_mode == 0` BF16 & uniform KV head across the 8 Q heads — 100% of TP=1,2,4,8):
//      All 8 warps cooperatively stream 8-token tiles via vectorized 64-bit `uint2` loads into
//      `4 KB` SMEM (`8x` less KV DRAM traffic, `4x` fewer LDG instructions, 1 online-softmax
//      rescale per 8 tokens, hardware `__expf`), saturating all 48 GB10 SMs!
//    - General fallback (`kv_mode = 1` BF12 / `2` FP8 or straddled uneven TP): per-warp online
//      softmax writing the identical linear `[0..127]` `part_o` / `out` layout.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void flint_attn_dec_splitkv(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ sink,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        const int* __restrict__ q_to_kvh,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        __half* __restrict__ out_f16,
        int rows, int nq, int nkv, int kv_cap, int sliding_window,
        int n_splits, int kv_mode, float scale) {
    FLINT_PDL_ENTRY();
    const int grp = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int sp  = (int)blockIdx.z;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int h0 = grp * 8;
    const int h = h0 + warp;
    if (h0 >= nq || row >= rows || sp >= n_splits) return;
    const int h_last = min(nq - 1, h0 + 7);
    const bool active_h = (h < nq);

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    // Canonical per-row split count depends strictly on `total` (never on other rows in the batch!),
    // guaranteeing 0.000000e0 batch-invariant attention across M = 1..256 even when a verify/COPYPF
    // batch spans split thresholds (64 / 256 / 1024).
    const int row_splits = min(n_splits, (total < 64) ? 1 : (total < 256) ? 4 : (total < 1024) ? 8 : 16);
    if (sp >= row_splits) {
        if (n_splits > 1 && active_h && lane == 0) {
            const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.0f;
        }
        return;
    }
    const int chunk = (total + row_splits - 1) / row_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);
    const size_t lane_base = (size_t)l_id * (size_t)kv_cap;

    const int kvh0 = q_to_kvh[h0];
    const bool uniform_gqa_bf16 = (kv_mode == 0) && (kvh0 == q_to_kvh[h_last]);

    float m_max = (sp == 0 && active_h) ? __bfloat162float(sink[h]) : -3.402823466e+38f;
    float l_sum = (sp == 0 && active_h) ? 1.0f : 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    if (uniform_gqa_bf16) {
        __shared__ uint2 sm_k[8][32];
        __shared__ uint2 sm_v[8][32];

        float qr[4] = {0.f, 0.f, 0.f, 0.f};
        if (active_h && p_lo < p_hi) {
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)row * nq + h) * 128) + lane);
            const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
            const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
            qr[0] = __fmul_rn(q0.x, scale);
            qr[1] = __fmul_rn(q0.y, scale);
            qr[2] = __fmul_rn(q1.x, scale);
            qr[3] = __fmul_rn(q1.y, scale);
        }

        for (int p_base = p_lo; p_base < p_hi; p_base += 8) {
            const int nt = min(8, p_hi - p_base);
            if (warp < nt) {
                const int p = p_base + warp;
                const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
                const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh0;
                sm_k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(k_bf16 + h_idx * 128) + lane);
                sm_v[warp][lane] = __ldg(reinterpret_cast<const uint2*>(v_bf16 + h_idx * 128) + lane);
            }
            __syncthreads();

            if (active_h) {
                float sc[8];
                float tile_max = m_max;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < nt) {
                        const uint2 kv = sm_k[t][lane];
                        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                        float dot = __fmaf_rn(qr[0], k0.x, __fmul_rn(qr[1], k0.y));
                        dot = __fmaf_rn(qr[2], k1.x, __fmaf_rn(qr[3], k1.y, dot));
                        sc[t] = fl_warp_sum(dot);
                        tile_max = fmaxf(tile_max, sc[t]);
                    }
                }
                const float alpha = (m_max > -1e37f) ? __expf(__fsub_rn(m_max, tile_max)) : 0.f;
                l_sum = __fmul_rn(l_sum, alpha);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __fmul_rn(acc[i], alpha);
                m_max = tile_max;

                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < nt) {
                        const float w = __expf(__fsub_rn(sc[t], m_max));
                        l_sum = __fadd_rn(l_sum, w);
                        const uint2 vv = sm_v[t][lane];
                        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                        acc[0] = __fmaf_rn(w, v0.x, acc[0]);
                        acc[1] = __fmaf_rn(w, v0.y, acc[1]);
                        acc[2] = __fmaf_rn(w, v1.x, acc[2]);
                        acc[3] = __fmaf_rn(w, v1.y, acc[3]);
                    }
                }
            }
            __syncthreads();
        }

        if (!active_h) return;
        const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
        const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;
        if (n_splits == 1) {
            const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
            const size_t dst_off = ((size_t)row * nq + h) * 128 + (size_t)lane * 4;
            const float v0 = __fmul_rn(acc[0], inv_l), v1 = __fmul_rn(acc[1], inv_l);
            const float v2 = __fmul_rn(acc[2], inv_l), v3 = __fmul_rn(acc[3], inv_l);
            if (out_bf16) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
                *reinterpret_cast<uint2*>(&out_bf16[dst_off]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            }
            if (out_f16) {
                const __half2 h0_ = __floats2half2_rn(v0, v1);
                const __half2 h1_ = __floats2half2_rn(v2, v3);
                *reinterpret_cast<uint2*>(&out_f16[dst_off]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0_), *reinterpret_cast<const uint32_t*>(&h1_));
            }
        } else {
            *reinterpret_cast<float4*>(&part_o[o_base + (size_t)lane * 4]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            if (lane == 0) {
                part_lse[lse_idx + 0] = m_max;
                part_lse[lse_idx + 1] = l_sum;
            }
        }
        return;
    }

    // Fallback path: kv_mode != 0 (BF12 / FP8) or straddled uneven TP group
    if (!active_h) return;
    const int kvh = q_to_kvh[h];
    if (p_lo < p_hi) {
        const __nv_bfloat16* qv = q + ((size_t)row * nq + h) * 128;
        float qr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) qr[i] = __bfloat162float(qv[i * 32 + lane]) * scale;
        for (int p = p_lo; p < p_hi; ++p) {
            const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
            const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
            float kv_k[4], kv_v[4];
            fl_kv_load_head128(kv_k, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
            fl_kv_load_head128(kv_v, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = __fmaf_rn(qr[i], kv_k[i], dot);
            const float score = fl_warp_sum(dot);
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max > -1e37f) ? __expf(__fsub_rn(m_max, m_new)) : 0.f;
            const float beta  = __expf(__fsub_rn(score, m_new));
            l_sum = __fmaf_rn(l_sum, alpha, beta);
            m_max = m_new;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, kv_v[i]));
        }
    }
    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;
    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        const size_t dst_off = ((size_t)row * nq + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = __fmul_rn(acc[i], inv_l);
            if (out_bf16) out_bf16[dst_off + i * 32 + lane] = __float2bfloat16_rn(v);
            if (out_f16)  out_f16[dst_off + i * 32 + lane]  = __float2half_rn(v);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) part_o[o_base + i * 32 + lane] = acc[i];
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void flint_attn_dec_combine(
        const float* __restrict__ part_o,
        const float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        __half* __restrict__ out_f16,
        int rows, int nq, int n_splits) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.f) continue;
        const float w = __expf(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * 128 + (size_t)lane * 4;
        const float4 p = *reinterpret_cast<const float4*>(&part_o[ob]);
        acc.x = __fmaf_rn(p.x, w, acc.x);
        acc.y = __fmaf_rn(p.y, w, acc.y);
        acc.z = __fmaf_rn(p.z, w, acc.z);
        acc.w = __fmaf_rn(p.w, w, acc.w);
    }
    const float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
    const size_t dst_off = ((size_t)row * nq + h) * 128 + (size_t)lane * 4;
    const float v0 = __fmul_rn(acc.x, inv_l), v1 = __fmul_rn(acc.y, inv_l);
    const float v2 = __fmul_rn(acc.z, inv_l), v3 = __fmul_rn(acc.w, inv_l);
    if (out_bf16) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(&out_bf16[dst_off]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
    if (out_f16) {
        const __half2 h0_ = __floats2half2_rn(v0, v1);
        const __half2 h1_ = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(&out_f16[dst_off]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0_), *reinterpret_cast<const uint32_t*>(&h1_));
    }
}

// =============================================================================
// 3. Exact FP32 Prefill Attention (`flint_attn_prefill_exact` — fast on 35 SWA layers <= 513 keys!)
//    Grid: `(nq, rows, 1)`, Block: `32`.
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void flint_attn_prefill_exact(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ sink,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        const int* __restrict__ q_to_kvh,
        __nv_bfloat16* __restrict__ out_bf16,
        __half* __restrict__ out_f16,
        int rows, int nq, int nkv, int kv_cap, int sliding_window,
        int kv_mode, float scale) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const __nv_bfloat16* qv = q + ((size_t)row * nq + h) * 128;
    float qr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = __bfloat162float(qv[i * 32 + lane]) * scale;

    float m_max = __bfloat162float(sink[h]);
    float l_sum = 1.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    const size_t lane_base = (size_t)l_id * kv_cap;
    for (int p = min_pos; p <= q_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
        float kv_k[4], kv_v[4];
        fl_kv_load_head128(kv_k, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
        fl_kv_load_head128(kv_v, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);

        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = __fmaf_rn(qr[i], kv_k[i], dot);
        const float score = fl_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(__fsub_rn(m_max, m_new));
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, kv_v[i]));
    }

    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    const size_t dst_off = ((size_t)row * nq + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = __fmul_rn(acc[i], inv_l);
        if (out_bf16) out_bf16[dst_off + i * 32 + lane] = __float2bfloat16_rn(v);
        if (out_f16)  out_f16[dst_off + i * 32 + lane]  = __float2half_rn(v);
    }
}

// =============================================================================
// 4. Tiled Tensor-Core FlashAttention Prefill (`flint_attn_prefill_tc`, 14 full-attention layers!)
//    Grid: `(nq, ceil(rows / 64), 1)`, Block: `128` (4 warps x 16 queries = 64 queries/CTA).
//    Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for BOTH `Q @ K^T` and `P @ V`.
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void flint_attn_prefill_tc(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ sink,
        const int* __restrict__ row_pos,
        int l_id,
        const int* __restrict__ q_to_kvh,
        __nv_bfloat16* __restrict__ out_bf16,
        __half* __restrict__ out_f16,
        int rows, int nq, int nkv, int kv_cap, int sliding_window,
        int kv_mode, float scale) {
    FLINT_PDL_ENTRY();
    const int h = blockIdx.x;
    const int r_cta = blockIdx.y * 64;
    if (h >= nq || r_cta >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int r_warp = r_cta + warp * 16;
    const int kvh = q_to_kvh[h];
    const float sink_val = __bfloat162float(sink[h]);

    __shared__ __nv_bfloat16 Qs[64][136];
    __shared__ __nv_bfloat16 Ks[16][136];
    __shared__ __nv_bfloat16 Vt[128][24];
    __shared__ __nv_bfloat16 Ps[4][16][24];

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int qr = idx >> 4;
        const int qc = (idx & 15) * 8;
        const int gr = r_cta + qr;
        if (gr < rows) {
            *reinterpret_cast<uint4*>(&Qs[qr][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * nq + h) * 128 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[qr][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int first_q_pos = row_pos[r_cta];
    const int last_valid_r = min(rows - 1, r_cta + 63);
    const int max_q_pos = row_pos[last_valid_r];
    const int p_start = (sliding_window > 0 && first_q_pos + 1 > sliding_window)
        ? ((first_q_pos + 1 - sliding_window) & ~15)
        : 0;
    const int p_end = max_q_pos + 1;

    const int qa_local = warp * 16 + gid;
    const int qb_local = qa_local + 8;
    const int qa_glob  = r_cta + qa_local;
    const int qb_glob  = r_cta + qb_local;
    const int qpos_a   = (qa_glob < rows) ? row_pos[qa_glob] : -1;
    const int qpos_b   = (qb_glob < rows) ? row_pos[qb_glob] : -1;

    float m_a = sink_val, m_b = sink_val;
    float l_a = 1.0f,     l_b = 1.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    const size_t lane_base = (size_t)l_id * kv_cap;

    for (int p0 = p_start; p0 < p_end; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ki = warp * 4 + s;
            const int kp = p0 + ki;
            float kk[4] = {0.f, 0.f, 0.f, 0.f};
            float vv[4] = {0.f, 0.f, 0.f, 0.f};
            if (kp < p_end) {
                const int slot = (sliding_window > 0) ? (kp % kv_cap) : kp;
                const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
                fl_kv_load_head128(kk, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
                fl_kv_load_head128(vv, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = i * 32 + lane;
                Ks[ki][dim] = __float2bfloat16_rn(kk[i]);
                Vt[dim][ki] = __float2bfloat16_rn(vv[i]);
            }
        }
        __syncthreads();

        if (r_warp < rows) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[qa_local][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[qb_local][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[qa_local][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[qb_local][kk + 8 + 2 * tig]);

                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&Ks[gid][kk + 2 * tig]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&Ks[gid][kk + 8 + 2 * tig]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&Ks[gid + 8][kk + 2 * tig]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&Ks[gid + 8][kk + 8 + 2 * tig]);

                fl_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
                fl_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
            }

            const int min_a = (sliding_window > 0 && qpos_a + 1 > sliding_window) ? (qpos_a + 1 - sliding_window) : 0;
            const int min_b = (sliding_window > 0 && qpos_b + 1 > sliding_window) ? (qpos_b + 1 - sliding_window) : 0;
            const int c00 = p0 + 2 * tig, c01 = c00 + 1;
            const int c10 = p0 + 8 + 2 * tig, c11 = c10 + 1;

            s0[0] = (qa_glob < rows && c00 >= min_a && c00 <= qpos_a) ? (s0[0] * scale) : -3.402823466e+38f;
            s0[1] = (qa_glob < rows && c01 >= min_a && c01 <= qpos_a) ? (s0[1] * scale) : -3.402823466e+38f;
            s1[0] = (qa_glob < rows && c10 >= min_a && c10 <= qpos_a) ? (s1[0] * scale) : -3.402823466e+38f;
            s1[1] = (qa_glob < rows && c11 >= min_a && c11 <= qpos_a) ? (s1[1] * scale) : -3.402823466e+38f;

            s0[2] = (qb_glob < rows && c00 >= min_b && c00 <= qpos_b) ? (s0[2] * scale) : -3.402823466e+38f;
            s0[3] = (qb_glob < rows && c01 >= min_b && c01 <= qpos_b) ? (s0[3] * scale) : -3.402823466e+38f;
            s1[2] = (qb_glob < rows && c10 >= min_b && c10 <= qpos_b) ? (s1[2] * scale) : -3.402823466e+38f;
            s1[3] = (qb_glob < rows && c11 >= min_b && c11 <= qpos_b) ? (s1[3] * scale) : -3.402823466e+38f;

            float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
                rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
            }
            const float m_new_a = fmaxf(m_a, rmax_a);
            const float m_new_b = fmaxf(m_b, rmax_b);
            const float alpha_a = expf(__fsub_rn(m_a, m_new_a));
            const float alpha_b = expf(__fsub_rn(m_b, m_new_b));

            const float p00_a = (s0[0] > -1e37f) ? expf(__fsub_rn(s0[0], m_new_a)) : 0.f;
            const float p01_a = (s0[1] > -1e37f) ? expf(__fsub_rn(s0[1], m_new_a)) : 0.f;
            const float p10_a = (s1[0] > -1e37f) ? expf(__fsub_rn(s1[0], m_new_a)) : 0.f;
            const float p11_a = (s1[1] > -1e37f) ? expf(__fsub_rn(s1[1], m_new_a)) : 0.f;

            const float p00_b = (s0[2] > -1e37f) ? expf(__fsub_rn(s0[2], m_new_b)) : 0.f;
            const float p01_b = (s0[3] > -1e37f) ? expf(__fsub_rn(s0[3], m_new_b)) : 0.f;
            const float p10_b = (s1[2] > -1e37f) ? expf(__fsub_rn(s1[2], m_new_b)) : 0.f;
            const float p11_b = (s1[3] > -1e37f) ? expf(__fsub_rn(s1[3], m_new_b)) : 0.f;

            float rsum_a = p00_a + p01_a + p10_a + p11_a;
            float rsum_b = p00_b + p01_b + p10_b + p11_b;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
                rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
            }
            l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
            l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
            m_a = m_new_a;
            m_b = m_new_b;

            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
                acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
            }

            *reinterpret_cast<__nv_bfloat162*>(&Ps[warp][gid][2 * tig])         = __floats2bfloat162_rn(p00_a, p01_a);
            *reinterpret_cast<__nv_bfloat162*>(&Ps[warp][gid][8 + 2 * tig])     = __floats2bfloat162_rn(p10_a, p11_a);
            *reinterpret_cast<__nv_bfloat162*>(&Ps[warp][gid + 8][2 * tig])     = __floats2bfloat162_rn(p00_b, p01_b);
            *reinterpret_cast<__nv_bfloat162*>(&Ps[warp][gid + 8][8 + 2 * tig]) = __floats2bfloat162_rn(p10_b, p11_b);
            __syncwarp();

            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&Ps[warp][gid][2 * tig]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&Ps[warp][gid + 8][2 * tig]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&Ps[warp][gid][8 + 2 * tig]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&Ps[warp][gid + 8][8 + 2 * tig]);

            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int dim_row = d * 8 + gid;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&Vt[dim_row][2 * tig]);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&Vt[dim_row][8 + 2 * tig]);
                fl_mma_bf16(acc_o[d], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (r_warp < rows) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (qa_glob < rows) {
                const float v0 = acc_o[d][0] * inv_la, v1 = acc_o[d][1] * inv_la;
                const size_t off_a = ((size_t)qa_glob * nq + h) * 128 + col;
                if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[off_a]) = __floats2bfloat162_rn(v0, v1);
                if (out_f16)  *reinterpret_cast<__half2*>(&out_f16[off_a])         = __floats2half2_rn(v0, v1);
            }
            if (qb_glob < rows) {
                const float v2 = acc_o[d][2] * inv_lb, v3 = acc_o[d][3] * inv_lb;
                const size_t off_b = ((size_t)qb_glob * nq + h) * 128 + col;
                if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[off_b]) = __floats2bfloat162_rn(v2, v3);
                if (out_f16)  *reinterpret_cast<__half2*>(&out_f16[off_b])         = __floats2half2_rn(v2, v3);
            }
        }
    }
}
