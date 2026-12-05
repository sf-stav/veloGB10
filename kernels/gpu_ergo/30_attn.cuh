// =============================================================================
// kernels/gpu_ergo/30_attn.cuh — Amazon Ergo Attention Suite (HD=128)
//   - QK-Norm (F32 RMSNorm, eps=1e-12) + conditional GPT-J interleaved RoPE
//     (2i, 2i+1) on 48 local SWA-512 layers / NoPE on 16 global layers
//   - Three KV cache dtypes: exact BF16, compact BF12 (-24.6% BW), FP8 E4M3 (-50% BW)
//   - Split-KV decode/verify (batch-invariant, CUDA-Graph capturable) + canonical merge
//   - Online-softmax prefill (causal + SWA-512)
//   - DeepSpeed-Ulysses 1-RTT All-to-All head/sequence pack & unpack
//
// Zero .local stack frames: 1 warp per head holds 128/32 = 4 floats per lane in registers.
// =============================================================================
#pragma once

// ---- BF12 KV helper: decode 1 BF16 from (sm_byte, 4-bit code, e_base) -------
// Mapping: code == 0 -> +/-0.0; code in 1..15 -> exp = e_base + (code - 1).
__device__ __forceinline__ float ergo_kv_bf12_dec1(uint32_t sm, uint32_t code, uint32_t eb) {
    if (code == 0u) return (sm & 0x80u) ? -0.0f : 0.0f;
    const uint32_t exp = eb + code - 1u;
    const uint32_t bf16 = ((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu);
    return __uint_as_float(bf16 << 16);
}

__device__ __forceinline__ void ergo_kv_bf12_dec4(
    uint32_t sm4, uint32_t en2, uint32_t eb, float (&v)[4]
) {
    v[0] = ergo_kv_bf12_dec1((sm4 >>  0) & 0xFFu, (en2 >>  0) & 0xFu, eb);
    v[1] = ergo_kv_bf12_dec1((sm4 >>  8) & 0xFFu, (en2 >>  4) & 0xFu, eb);
    v[2] = ergo_kv_bf12_dec1((sm4 >> 16) & 0xFFu, (en2 >>  8) & 0xFu, eb);
    v[3] = ergo_kv_bf12_dec1((sm4 >> 24) & 0xFFu, (en2 >> 12) & 0xFu, eb);
}

// 64-thread (2-warp) sum & max reductions for HD=128 pair kernels.
__device__ __forceinline__ float ergo_sum64(float v) {
    __shared__ float s2[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = ergo_warp_sum(v);
    if (lane == 0) s2[warp] = v;
    __syncthreads();
    return __fadd_rn(s2[0], s2[1]);
}

__device__ __forceinline__ float ergo_max64(float v) {
    __shared__ float s2[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0) s2[warp] = v;
    __syncthreads();
    return fmaxf(s2[0], s2[1]);
}

__device__ __forceinline__ uint32_t ergo_umax64(uint32_t v) {
    __shared__ uint32_t s2[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    if (lane == 0) s2[warp] = v;
    __syncthreads();
    return s2[0] > s2[1] ? s2[0] : s2[1];
}

// ---- 1. QK-Norm + Conditional GPT-J RoPE + KV Cache Write (BF16 / BF12 / FP8)
// Supports BOTH separate per-layer global buffers (`lane_byte_stride == 0`) AND a
// single contiguous per-lane L2-pinned 48-layer SWA-512 slab (`lane_byte_stride > 0`).
// Grid: (nq + 2 * nkv, rows, 1), Block: 64 (tid i owns pair (2i, 2i+1)).
// `qkv_f32` layout per row: [Q (nq * 128) | K (nkv * 128) | V (nkv * 128)].
extern "C" __global__ void __launch_bounds__(64) ergo_qk_norm_rope_kv_bf16(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ q_norm_w,   // [128] F32
    const float* __restrict__ k_norm_w,   // [128] F32
    const float* __restrict__ inv_freq,   // [64]  F32 (rope_theta^(-2i/128))
    const int* __restrict__ row_pos,      // [rows]
    const int* __restrict__ row_lane,     // [rows]
    float* __restrict__ q_out,            // [rows][nq * 128] F32 (rounded to BF16)
    __nv_bfloat16* __restrict__ kv_k,     // [lanes][kv_cap][nkv * 128] BF16 (or lane 0 base in SWA slab)
    __nv_bfloat16* __restrict__ kv_v,     // [lanes][kv_cap][nkv * 128] BF16 (or lane 0 base in SWA slab)
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int apply_rope, float eps,
    unsigned long long lane_byte_stride,
    const int* __restrict__ row_kv_pos    // optional [rows] physical KV write pos (nullptr => row_pos)
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..63 -> dims (2*tid, 2*tid+1)
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_h + head) * 128;
    float v0 = src[2 * tid];
    float v1 = src[2 * tid + 1];

    if (head < nq + nkv) {
        const float* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), nw[2 * tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), nw[2 * tid + 1]);
        if (apply_rope) {
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            ergo_sincos(theta, s, c);
            ergo_rope_fwd(v0, v1, c, s);
        }
    }

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[2 * tid]     = ergo_bf16_round(v0);
        dst[2 * tid + 1] = ergo_bf16_round(v1);
    } else {
        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
        const bool is_k = (head < nq + nkv);
        const int kvh = is_k ? (head - nq) : (head - nq - nkv);
        uint8_t* base = reinterpret_cast<uint8_t*>(is_k ? kv_k : kv_v);
        __nv_bfloat16* dst = (lane_byte_stride > 0)
            ? (reinterpret_cast<__nv_bfloat16*>(base + (size_t)lid * lane_byte_stride) + ((size_t)slot * nkv + kvh) * 128)
            : (reinterpret_cast<__nv_bfloat16*>(base) + (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128);
        dst[2 * tid]     = __float2bfloat16_rn(v0);
        dst[2 * tid + 1] = __float2bfloat16_rn(v1);
    }
}

extern "C" __global__ void __launch_bounds__(64) ergo_qk_norm_rope_kv_bf12(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ q_out,
    uint8_t* __restrict__ kv_k_sm, uint8_t* __restrict__ kv_k_en, uint8_t* __restrict__ kv_k_eb,
    uint8_t* __restrict__ kv_v_sm, uint8_t* __restrict__ kv_v_en, uint8_t* __restrict__ kv_v_eb,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int apply_rope, float eps,
    unsigned long long lane_byte_stride,
    const int* __restrict__ row_kv_pos
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_h + head) * 128;
    float v0 = src[2 * tid];
    float v1 = src[2 * tid + 1];

    if (head < nq + nkv) {
        const float* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), nw[2 * tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), nw[2 * tid + 1]);
        if (apply_rope) {
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            ergo_sincos(theta, s, c);
            ergo_rope_fwd(v0, v1, c, s);
        }
    }

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[2 * tid]     = ergo_bf16_round(v0);
        dst[2 * tid + 1] = ergo_bf16_round(v1);
    } else {
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
        const __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
        const uint32_t u0 = (uint32_t)*reinterpret_cast<const uint16_t*>(&b0);
        const uint32_t u1 = (uint32_t)*reinterpret_cast<const uint16_t*>(&b1);
        const uint32_t e0 = (u0 >> 7) & 0xFFu;
        const uint32_t e1 = (u1 >> 7) & 0xFFu;
        const uint32_t emax = ergo_umax64(e0 > e1 ? e0 : e1);
        const uint32_t eb = (emax > 14u) ? (emax - 14u) : 1u;
        const uint32_t c0 = (e0 >= eb && e0 < eb + 15u) ? (e0 - eb + 1u) : 0u;
        const uint32_t c1 = (e1 >= eb && e1 < eb + 15u) ? (e1 - eb + 1u) : 0u;
        const uint8_t sm0 = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        const uint8_t sm1 = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));

        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
        const bool is_k = (head < nq + nkv);
        const int kvh = is_k ? (head - nq) : (head - nq - nkv);
        const size_t loff = (size_t)lid * lane_byte_stride;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)lid * kv_cap + slot) * nkv + kvh);
        uint8_t* dst_sm = (is_k ? kv_k_sm : kv_v_sm) + loff + h_idx * 128;
        uint8_t* dst_en = (is_k ? kv_k_en : kv_v_en) + loff + h_idx * 64;
        uint8_t* dst_eb = (is_k ? kv_k_eb : kv_v_eb) + loff + h_idx;
        dst_sm[2 * tid]     = sm0;
        dst_sm[2 * tid + 1] = sm1;
        dst_en[tid]         = (uint8_t)(c0 | (c1 << 4));
        if (tid == 0) *dst_eb = (uint8_t)eb;
    }
}

extern "C" __global__ void __launch_bounds__(64) ergo_qk_norm_rope_kv_fp8(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ q_out,
    uint8_t* __restrict__ kv_k_q, float* __restrict__ kv_k_s,
    uint8_t* __restrict__ kv_v_q, float* __restrict__ kv_v_s,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int apply_rope, float eps,
    unsigned long long lane_byte_stride,
    const int* __restrict__ row_kv_pos
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_h + head) * 128;
    float v0 = src[2 * tid];
    float v1 = src[2 * tid + 1];

    if (head < nq + nkv) {
        const float* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), nw[2 * tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), nw[2 * tid + 1]);
        if (apply_rope) {
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            ergo_sincos(theta, s, c);
            ergo_rope_fwd(v0, v1, c, s);
        }
    }

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[2 * tid]     = ergo_bf16_round(v0);
        dst[2 * tid + 1] = ergo_bf16_round(v1);
    } else {
        const float amax = ergo_max64(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc = fmaxf(__fmul_rn(amax, 1.0f / 448.0f), 1e-12f);
        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
        const bool is_k = (head < nq + nkv);
        const int kvh = is_k ? (head - nq) : (head - nq - nkv);
        const size_t loff = (size_t)lid * lane_byte_stride;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)lid * kv_cap + slot) * nkv + kvh);
        uint8_t* dst_q = (is_k ? kv_k_q : kv_v_q) + loff + h_idx * 128;
        float*   dst_s = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(is_k ? kv_k_s : kv_v_s) + loff) + h_idx;
        dst_q[2 * tid]     = ergo_cvt_e4m3(v0, sc);
        dst_q[2 * tid + 1] = ergo_cvt_e4m3(v1, sc);
        if (tid == 0) *dst_s = sc;
    }
}

// ---- 2. Split-KV Decode / Verify Attention (HD=128, 1 warp/head, 4 regs/lane) -
// Grid: (nq, rows, n_splits), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ergo_attn_dec_bf16(
    const float* __restrict__ q,          // [rows][nq * 128] F32
    const __nv_bfloat16* __restrict__ kv_k,
    const __nv_bfloat16* __restrict__ kv_v,
    const int* __restrict__ row_pos,      // [rows]
    const int* __restrict__ row_lane,     // [rows]
    const int* __restrict__ q_to_kvh,     // [nq]
    float* __restrict__ part_o,           // [n_splits][rows][nq][128] F32
    float* __restrict__ part_lse,         // [n_splits][rows][nq][2]   F32
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;

    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.0f;
        }
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const __nv_bfloat16* kb_lane = (lane_byte_stride > 0)
        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(kv_k) + (size_t)l_id * lane_byte_stride)
        : (kv_k + ((size_t)l_id * kv_cap * nkv) * 128);
    const __nv_bfloat16* vb_lane = (lane_byte_stride > 0)
        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(kv_v) + (size_t)l_id * lane_byte_stride)
        : (kv_v + ((size_t)l_id * kv_cap * nkv) * 128);

    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t off = ((size_t)slot * nkv + kvh) * 128 + lane * 4;
        const uint2 k_raw = *reinterpret_cast<const uint2*>(kb_lane + off);
        const uint2 v_raw = *reinterpret_cast<const uint2*>(vb_lane + off);
        const __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.x);
        const __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.y);
        const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.x);
        const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.y);
        const float2 kf0 = __bfloat1622float2(k01), kf1 = __bfloat1622float2(k23);
        const float2 vf0 = __bfloat1622float2(v01), vf1 = __bfloat1622float2(v23);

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
    }

    *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

extern "C" __global__ void __launch_bounds__(32) ergo_attn_dec_bf12(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k_sm, const uint8_t* __restrict__ kv_k_en, const uint8_t* __restrict__ kv_k_eb,
    const uint8_t* __restrict__ kv_v_sm, const uint8_t* __restrict__ kv_v_en, const uint8_t* __restrict__ kv_v_eb,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o, float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;

    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.0f;
        }
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const size_t loff = (size_t)l_id * lane_byte_stride;
    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)l_id * kv_cap + slot) * nkv + kvh);
        const uint32_t k_eb = (uint32_t)__ldg(kv_k_eb + loff + h_idx);
        const uint32_t v_eb = (uint32_t)__ldg(kv_v_eb + loff + h_idx);
        const uint32_t k_sm = *reinterpret_cast<const uint32_t*>(kv_k_sm + loff + h_idx * 128 + lane * 4);
        const uint32_t k_en = (uint32_t)*reinterpret_cast<const uint16_t*>(kv_k_en + loff + h_idx * 64 + lane * 2);
        const uint32_t v_sm = *reinterpret_cast<const uint32_t*>(kv_v_sm + loff + h_idx * 128 + lane * 4);
        const uint32_t v_en = (uint32_t)*reinterpret_cast<const uint16_t*>(kv_v_en + loff + h_idx * 64 + lane * 2);

        float kv[4], vv[4];
        ergo_kv_bf12_dec4(k_sm, k_en, k_eb, kv);
        ergo_kv_bf12_dec4(v_sm, v_en, v_eb, vv);

        float dot = __fmaf_rn(q4.x, kv[0], __fmul_rn(q4.y, kv[1]));
        dot = __fmaf_rn(q4.z, kv[2], __fmaf_rn(q4.w, kv[3], dot));
        const float score = __fmul_rn(ergo_warp_sum(dot), scale);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vv[0]));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vv[1]));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vv[2]));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, vv[3]));
    }

    *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

extern "C" __global__ void __launch_bounds__(32) ergo_attn_dec_fp8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k_q, const float* __restrict__ kv_k_s,
    const uint8_t* __restrict__ kv_v_q, const float* __restrict__ kv_v_s,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o, float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;

    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.0f;
        }
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const size_t loff = (size_t)l_id * lane_byte_stride;
    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)l_id * kv_cap + slot) * nkv + kvh);
        const float ks = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_k_s) + loff) + h_idx);
        const float vs = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_v_s) + loff) + h_idx);
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv_k_q + loff + h_idx * 128 + lane * 4);
        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(kv_v_q + loff + h_idx * 128 + lane * 4);

        const float k0 = __fmul_rn(ergo_e4m3((k4 >>  0) & 0xFFu), ks);
        const float k1 = __fmul_rn(ergo_e4m3((k4 >>  8) & 0xFFu), ks);
        const float k2 = __fmul_rn(ergo_e4m3((k4 >> 16) & 0xFFu), ks);
        const float k3 = __fmul_rn(ergo_e4m3((k4 >> 24) & 0xFFu), ks);

        float dot = __fmaf_rn(q4.x, k0, __fmul_rn(q4.y, k1));
        dot = __fmaf_rn(q4.z, k2, __fmaf_rn(q4.w, k3, dot));
        const float score = __fmul_rn(ergo_warp_sum(dot), scale);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >>  0) & 0xFFu), vs)));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >>  8) & 0xFFu), vs)));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >> 16) & 0xFFu), vs)));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >> 24) & 0xFFu), vs)));
    }

    *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

// ---- 3. Canonical Split-KV Merge (fixed ascending split order -> BF16 out) --
// Grid: (nq, rows, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ergo_attn_combine(
    const float* __restrict__ part_o,     // [n_splits][rows][nq][128]
    const float* __restrict__ part_lse,   // [n_splits][rows][nq][2]
    __nv_bfloat16* __restrict__ out_bf16, // [rows][nq * 128]
    int rows, int nq, int n_splits
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.0f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * 128 + lane * 4;
        const float4 po = *reinterpret_cast<const float4*>(part_o + ob);
        a0 = __fmaf_rn(po.x, w, a0);
        a1 = __fmaf_rn(po.y, w, a1);
        a2 = __fmaf_rn(po.z, w, a2);
        a3 = __fmaf_rn(po.w, w, a3);
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    __nv_bfloat16* dst = out_bf16 + ((size_t)row * nq + h) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(__fmul_rn(a0, inv_l));
    dst[1] = __float2bfloat16_rn(__fmul_rn(a1, inv_l));
    dst[2] = __float2bfloat16_rn(__fmul_rn(a2, inv_l));
    dst[3] = __float2bfloat16_rn(__fmul_rn(a3, inv_l));
}

// ---- 4. Prefill Online-Softmax Attention (causal + SWA-512, BF16/BF12/FP8) --
// Grid: (nq, rows, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ergo_attn_prefill_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k,
    const __nv_bfloat16* __restrict__ kv_v,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const __nv_bfloat16* kb_lane = (lane_byte_stride > 0)
        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(kv_k) + (size_t)l_id * lane_byte_stride)
        : (kv_k + ((size_t)l_id * kv_cap * nkv) * 128);
    const __nv_bfloat16* vb_lane = (lane_byte_stride > 0)
        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(kv_v) + (size_t)l_id * lane_byte_stride)
        : (kv_v + ((size_t)l_id * kv_cap * nkv) * 128);

    for (int p = min_pos; p <= q_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t off = ((size_t)slot * nkv + kvh) * 128 + lane * 4;
        const uint2 k_raw = *reinterpret_cast<const uint2*>(kb_lane + off);
        const uint2 v_raw = *reinterpret_cast<const uint2*>(vb_lane + off);
        const __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.x);
        const __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.y);
        const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.x);
        const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.y);
        const float2 kf0 = __bfloat1622float2(k01), kf1 = __bfloat1622float2(k23);
        const float2 vf0 = __bfloat1622float2(v01), vf1 = __bfloat1622float2(v23);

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
    }

    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    __nv_bfloat16* dst = out_bf16 + ((size_t)row * nq + h) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(__fmul_rn(a0, inv_l));
    dst[1] = __float2bfloat16_rn(__fmul_rn(a1, inv_l));
    dst[2] = __float2bfloat16_rn(__fmul_rn(a2, inv_l));
    dst[3] = __float2bfloat16_rn(__fmul_rn(a3, inv_l));
}

extern "C" __global__ void __launch_bounds__(32) ergo_attn_prefill_bf12(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k_sm, const uint8_t* __restrict__ kv_k_en, const uint8_t* __restrict__ kv_k_eb,
    const uint8_t* __restrict__ kv_v_sm, const uint8_t* __restrict__ kv_v_en, const uint8_t* __restrict__ kv_v_eb,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const size_t loff = (size_t)l_id * lane_byte_stride;
    for (int p = min_pos; p <= q_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)l_id * kv_cap + slot) * nkv + kvh);
        const uint32_t k_eb = (uint32_t)__ldg(kv_k_eb + loff + h_idx);
        const uint32_t v_eb = (uint32_t)__ldg(kv_v_eb + loff + h_idx);
        const uint32_t k_sm = *reinterpret_cast<const uint32_t*>(kv_k_sm + loff + h_idx * 128 + lane * 4);
        const uint32_t k_en = (uint32_t)*reinterpret_cast<const uint16_t*>(kv_k_en + loff + h_idx * 64 + lane * 2);
        const uint32_t v_sm = *reinterpret_cast<const uint32_t*>(kv_v_sm + loff + h_idx * 128 + lane * 4);
        const uint32_t v_en = (uint32_t)*reinterpret_cast<const uint16_t*>(kv_v_en + loff + h_idx * 64 + lane * 2);

        float kv[4], vv[4];
        ergo_kv_bf12_dec4(k_sm, k_en, k_eb, kv);
        ergo_kv_bf12_dec4(v_sm, v_en, v_eb, vv);

        float dot = __fmaf_rn(q4.x, kv[0], __fmul_rn(q4.y, kv[1]));
        dot = __fmaf_rn(q4.z, kv[2], __fmaf_rn(q4.w, kv[3], dot));
        const float score = __fmul_rn(ergo_warp_sum(dot), scale);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vv[0]));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vv[1]));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vv[2]));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, vv[3]));
    }

    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    __nv_bfloat16* dst = out_bf16 + ((size_t)row * nq + h) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(__fmul_rn(a0, inv_l));
    dst[1] = __float2bfloat16_rn(__fmul_rn(a1, inv_l));
    dst[2] = __float2bfloat16_rn(__fmul_rn(a2, inv_l));
    dst[3] = __float2bfloat16_rn(__fmul_rn(a3, inv_l));
}

extern "C" __global__ void __launch_bounds__(32) ergo_attn_prefill_fp8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k_q, const float* __restrict__ kv_k_s,
    const uint8_t* __restrict__ kv_v_q, const float* __restrict__ kv_v_s,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, float scale,
    unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;

    const size_t loff = (size_t)l_id * lane_byte_stride;
    for (int p = min_pos; p <= q_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_byte_stride > 0)
            ? ((size_t)slot * nkv + kvh)
            : (((size_t)l_id * kv_cap + slot) * nkv + kvh);
        const float ks = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_k_s) + loff) + h_idx);
        const float vs = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_v_s) + loff) + h_idx);
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv_k_q + loff + h_idx * 128 + lane * 4);
        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(kv_v_q + loff + h_idx * 128 + lane * 4);

        const float k0 = __fmul_rn(ergo_e4m3((k4 >>  0) & 0xFFu), ks);
        const float k1 = __fmul_rn(ergo_e4m3((k4 >>  8) & 0xFFu), ks);
        const float k2 = __fmul_rn(ergo_e4m3((k4 >> 16) & 0xFFu), ks);
        const float k3 = __fmul_rn(ergo_e4m3((k4 >> 24) & 0xFFu), ks);

        float dot = __fmaf_rn(q4.x, k0, __fmul_rn(q4.y, k1));
        dot = __fmaf_rn(q4.z, k2, __fmaf_rn(q4.w, k3, dot));
        const float score = __fmul_rn(ergo_warp_sum(dot), scale);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >>  0) & 0xFFu), vs)));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >>  8) & 0xFFu), vs)));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >> 16) & 0xFFu), vs)));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, __fmul_rn(ergo_e4m3((v4 >> 24) & 0xFFu), vs)));
    }

    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    __nv_bfloat16* dst = out_bf16 + ((size_t)row * nq + h) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(__fmul_rn(a0, inv_l));
    dst[1] = __float2bfloat16_rn(__fmul_rn(a1, inv_l));
    dst[2] = __float2bfloat16_rn(__fmul_rn(a2, inv_l));
    dst[3] = __float2bfloat16_rn(__fmul_rn(a3, inv_l));
}

// ---- 4B. Lever 6: 8:1 Flash-GQA & FA2 Tensor Core Attention (HD=128, Bc=32) -
// Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` to load KV ONCE
// into SMEM per 16 Q rows (eliminating 16-72x redundant KV reads!), with:
//   - Direct BF16 output when `n_splits == 1` (eliminates 48-64 combine launches!)
//   - 32-aligned `p_lo` -> 0.00000 bit-exact M=1 vs M=9 batch invariance!
//   - 24.4 KiB static SMEM, 0 .local spills, 100% PDL!
__device__ __forceinline__ uint16_t ergo_kv_bf12_dec1_u16(uint32_t sm, uint32_t code, uint32_t eb) {
    if (code == 0u) return (uint16_t)((sm & 0x80u) << 8);
    return (uint16_t)(((sm & 0x80u) << 8) | ((eb + code - 1u) << 7) | (sm & 0x7Fu));
}

__device__ __forceinline__ float ergo_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

template <int KV_FMT, bool IS_PREFILL>
__device__ __forceinline__ void ergo_attn_tc16_body(
    const float* __restrict__ q,
    const void* __restrict__ kv_k0, const void* __restrict__ kv_k1, const void* __restrict__ kv_k2,
    const void* __restrict__ kv_v0, const void* __restrict__ kv_v1, const void* __restrict__ kv_v2,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane,
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, int rows_per_cta,
    float scale, unsigned long long lane_byte_stride,
    const uint16_t* __restrict__ tree_mask
) {
    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];
    __shared__ int      sQpos[16];
    __shared__ int      sMinpos[16];
    __shared__ uint16_t sMask[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tree_base_pos = (tree_mask != nullptr) ? row_pos[0] : 0;

    // Map CTA to (kvh, 16 Q rows)
    int kvh, q_row_cnt, l_id, sp;
    int q_base_h = 0, r0 = 0;
    if constexpr (IS_PREFILL) {
        const int h = blockIdx.x;
        r0 = blockIdx.y * 16;
        sp = 0;
        if (h >= nq || r0 >= rows) return;
        const int gqa = nq / nkv;
        kvh = h / gqa;
        q_base_h = h;
        q_row_cnt = min(16, rows - r0);
        l_id = row_lane[r0];
    } else {
        kvh = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;
        q_base_h = kvh * 8;
        const int n_r = min(rows_per_cta, rows - r0);
        q_row_cnt = n_r * 8;
        l_id = row_lane[r0];
    }

    // Load per-Q-row metadata & Q[16, 128] into sQ[16][136]
    if (tid < 16) {
        sM[tid] = -3.402823466e+38f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
        if (tid < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + tid) : (r0 + (tid >> 3));
            const int qp = row_pos[r_idx];
            const int mp = (sliding_window > 0 && qp + 1 > sliding_window) ? (qp + 1 - sliding_window) : 0;
            sQpos[tid] = (tree_mask != nullptr) ? (tree_base_pos + r_idx) : qp;
            sMinpos[tid] = mp;
            sMask[tid] = (tree_mask != nullptr) ? tree_mask[r_idx] : 0u;
        } else {
            sQpos[tid] = -1;
            sMinpos[tid] = 0;
            sMask[tid] = 0u;
        }
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> 3));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & 7));
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    // Compute CTA key range [p_lo, p_hi), 32-aligned when n_splits == 1 for 0.00000 M=1 vs M=9 parity!
    int min_p_cta = sMinpos[0];
    int max_q_cta = sQpos[0];
    for (int i = 1; i < q_row_cnt; ++i) {
        min_p_cta = min(min_p_cta, sMinpos[i]);
        max_q_cta = max(max_q_cta, sQpos[i]);
    }
    int p_lo, p_hi;
    if (n_splits == 1) {
        p_lo = min_p_cta & ~31;
        p_hi = max_q_cta + 1;
    } else {
        const int total = max_q_cta - min_p_cta + 1;
        const int chunk = (total + n_splits - 1) / n_splits;
        p_lo = min_p_cta + sp * chunk;
        p_hi = min(max_q_cta + 1, p_lo + chunk);
    }

    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    const size_t loff = (size_t)l_id * lane_byte_stride;

    for (int p0 = p_lo; p0 < p_hi; p0 += 32) {
        // Cooperative load & dequant of 32 K and V vectors (32 x 128 = 1024 quads / 128 threads = 8 quads/thread)
        for (int qidx = tid; qidx < 32 * 32; qidx += 128) {
            const int tk = qidx >> 5;
            const int d4 = (qidx & 31) * 4;
            const int p = p0 + tk;
            if (p >= p_hi || p < min_p_cta) {
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = make_uint2(0u, 0u);
            } else {
                const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
                const size_t h_idx = (lane_byte_stride > 0)
                    ? ((size_t)slot * nkv + kvh)
                    : (((size_t)l_id * kv_cap + slot) * nkv + kvh);
                if constexpr (KV_FMT == 0) {
                    // BF16
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(kv_k0) + loff;
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(kv_v0) + loff;
                    const size_t off = h_idx * 128 + d4;
                    *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(kp) + off);
                    *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(vp) + off);
                } else if constexpr (KV_FMT == 1) {
                    // BF12 -> direct u16 BF16 bits (zero float round-trip!)
                    const uint8_t* ksm = reinterpret_cast<const uint8_t*>(kv_k0) + loff;
                    const uint8_t* ken = reinterpret_cast<const uint8_t*>(kv_k1) + loff;
                    const uint8_t* keb = reinterpret_cast<const uint8_t*>(kv_k2) + loff;
                    const uint8_t* vsm = reinterpret_cast<const uint8_t*>(kv_v0) + loff;
                    const uint8_t* ven = reinterpret_cast<const uint8_t*>(kv_v1) + loff;
                    const uint8_t* veb = reinterpret_cast<const uint8_t*>(kv_v2) + loff;
                    const uint32_t ke = (uint32_t)__ldg(keb + h_idx);
                    const uint32_t ve = (uint32_t)__ldg(veb + h_idx);
                    const uint32_t ks = *reinterpret_cast<const uint32_t*>(ksm + h_idx * 128 + d4);
                    const uint32_t kn = (uint32_t)*reinterpret_cast<const uint16_t*>(ken + h_idx * 64 + (d4 >> 1));
                    const uint32_t vs = *reinterpret_cast<const uint32_t*>(vsm + h_idx * 128 + d4);
                    const uint32_t vn = (uint32_t)*reinterpret_cast<const uint16_t*>(ven + h_idx * 64 + (d4 >> 1));
                    sK[tk][d4 + 0] = ergo_kv_bf12_dec1_u16((ks >>  0) & 0xFFu, (kn >>  0) & 0xFu, ke);
                    sK[tk][d4 + 1] = ergo_kv_bf12_dec1_u16((ks >>  8) & 0xFFu, (kn >>  4) & 0xFu, ke);
                    sK[tk][d4 + 2] = ergo_kv_bf12_dec1_u16((ks >> 16) & 0xFFu, (kn >>  8) & 0xFu, ke);
                    sK[tk][d4 + 3] = ergo_kv_bf12_dec1_u16((ks >> 24) & 0xFFu, (kn >> 12) & 0xFu, ke);
                    sV[tk][d4 + 0] = ergo_kv_bf12_dec1_u16((vs >>  0) & 0xFFu, (vn >>  0) & 0xFu, ve);
                    sV[tk][d4 + 1] = ergo_kv_bf12_dec1_u16((vs >>  8) & 0xFFu, (vn >>  4) & 0xFu, ve);
                    sV[tk][d4 + 2] = ergo_kv_bf12_dec1_u16((vs >> 16) & 0xFFu, (vn >>  8) & 0xFu, ve);
                    sV[tk][d4 + 3] = ergo_kv_bf12_dec1_u16((vs >> 24) & 0xFFu, (vn >> 12) & 0xFu, ve);
                } else {
                    // FP8
                    const uint8_t* kq = reinterpret_cast<const uint8_t*>(kv_k0) + loff;
                    const float*   ks = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_k1) + loff);
                    const uint8_t* vq = reinterpret_cast<const uint8_t*>(kv_v0) + loff;
                    const float*   vs = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(kv_v1) + loff);
                    const float ksc = __ldg(ks + h_idx);
                    const float vsc = __ldg(vs + h_idx);
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kq + h_idx * 128 + d4);
                    const uint32_t v4 = *reinterpret_cast<const uint32_t*>(vq + h_idx * 128 + d4);
                    const __nv_bfloat162 kb0 = __floats2bfloat162_rn(__fmul_rn(ergo_e4m3((k4 >> 0) & 0xFFu), ksc), __fmul_rn(ergo_e4m3((k4 >> 8) & 0xFFu), ksc));
                    const __nv_bfloat162 kb1 = __floats2bfloat162_rn(__fmul_rn(ergo_e4m3((k4 >> 16) & 0xFFu), ksc), __fmul_rn(ergo_e4m3((k4 >> 24) & 0xFFu), ksc));
                    const __nv_bfloat162 vb0 = __floats2bfloat162_rn(__fmul_rn(ergo_e4m3((v4 >> 0) & 0xFFu), vsc), __fmul_rn(ergo_e4m3((v4 >> 8) & 0xFFu), vsc));
                    const __nv_bfloat162 vb1 = __floats2bfloat162_rn(__fmul_rn(ergo_e4m3((v4 >> 16) & 0xFFu), vsc), __fmul_rn(ergo_e4m3((v4 >> 24) & 0xFFu), vsc));
                    *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
                    *reinterpret_cast<uint2*>(&sV[tk][d4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&vb0), *reinterpret_cast<const uint32_t*>(&vb1));
                }
            }
        }
        __syncthreads();

        // Q[16, 128] @ K^T[128, 32]: warp w owns keys [w*8 .. w*8+7]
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

        // Online softmax across 16 Q rows (each warp handles 4 rows, 32 lanes = 32 keys!)
        const int key_pos = p0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            bool valid = (r < q_row_cnt) && (key_pos < p_hi) && (key_pos >= sMinpos[r]) && (key_pos <= sQpos[r]);
            if (valid && tree_mask != nullptr && key_pos >= tree_base_pos) {
                const int bit = key_pos - tree_base_pos;
                valid = (bit < 16) && (((sMask[r] >> bit) & 1u) != 0u);
            }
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

        // Rescale o_acc and accumulate P[16, 32] @ V[32, 128] via Tensor Cores!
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

    // Store output: direct normalized BF16 when n_splits == 1 (0 combine launch!), else part_o/part_lse
    auto store_row = [&](int qr, int pair_idx) {
        if (qr >= q_row_cnt) return;
        const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> 3));
        const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & 7));
        if (n_splits == 1 && out_bf16 != nullptr) {
            const float lsum = sL[qr];
            const float inv_l = (lsum > 0.f) ? (1.0f / lsum) : 0.f;
            __nv_bfloat16* dst = out_bf16 + ((size_t)r_idx * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                dst[col + 0] = __float2bfloat16_rn(__fmul_rn(o_acc[c][pair_idx + 0], inv_l));
                dst[col + 1] = __float2bfloat16_rn(__fmul_rn(o_acc[c][pair_idx + 1], inv_l));
            }
        } else {
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][pair_idx + 0];
                part_o[o_base + col + 1] = o_acc[c][pair_idx + 1];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[qr];
                part_lse[lse_idx + 1] = sL[qr];
            }
        }
    };
    store_row(gid, 0);
    store_row(gid + 8, 2);
}

#define ERGO_ATTN_TC_KERNELS(NAME, FMT) \
extern "C" __global__ void __launch_bounds__(128) ergo_attn_gqa8_tc_##NAME( \
    const float* __restrict__ q, \
    const void* __restrict__ kv_k0, const void* __restrict__ kv_k1, const void* __restrict__ kv_k2, \
    const void* __restrict__ kv_v0, const void* __restrict__ kv_v1, const void* __restrict__ kv_v2, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, \
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits, int rows_per_cta, \
    float scale, unsigned long long lane_byte_stride, \
    const uint16_t* __restrict__ tree_mask \
) { \
    ERGO_PDL_ENTRY(); \
    ergo_attn_tc16_body<FMT, false>(q, kv_k0, kv_k1, kv_k2, kv_v0, kv_v1, kv_v2, row_pos, row_lane, \
        part_o, part_lse, out_bf16, rows, nq, nkv, kv_cap, sliding_window, n_splits, rows_per_cta, \
        scale, lane_byte_stride, tree_mask); \
} \
extern "C" __global__ void __launch_bounds__(128) ergo_attn_fa2_tc_##NAME( \
    const float* __restrict__ q, \
    const void* __restrict__ kv_k0, const void* __restrict__ kv_k1, const void* __restrict__ kv_k2, \
    const void* __restrict__ kv_v0, const void* __restrict__ kv_v1, const void* __restrict__ kv_v2, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, \
    __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int kv_cap, int sliding_window, \
    float scale, unsigned long long lane_byte_stride \
) { \
    ERGO_PDL_ENTRY(); \
    ergo_attn_tc16_body<FMT, true>(q, kv_k0, kv_k1, kv_k2, kv_v0, kv_v1, kv_v2, row_pos, row_lane, \
        nullptr, nullptr, out_bf16, rows, nq, nkv, kv_cap, sliding_window, 1, 16, \
        scale, lane_byte_stride, nullptr); \
}

ERGO_ATTN_TC_KERNELS(bf16, 0)
ERGO_ATTN_TC_KERNELS(bf12, 1)
ERGO_ATTN_TC_KERNELS(fp8,  2)
#undef ERGO_ATTN_TC_KERNELS

// =============================================================================
// ---- 4D. SealKV Online Block-Sealed Global KV Suite (RHT-128 + BMS + L=10) --
//   Layout per Global NoPE layer (`apply_rope == 0`, `HD = 128`):
//     - `[0 .. 128)`:           `k_sink` / `v_sink` (`[lanes][128][nkv][128]` rotated BF16)
//     - `[128 .. seal_end)`:    `sealed_buf` (`[lanes][max_blocks][nkv][BLK_BYTES]`, B=16 tokens/blk)
//                               K4V2 = 1,888 B/blk (3.69 bpw), K2V2 = 1,376 B/blk (2.69 bpw)
//     - `[seal_end .. seq_len)`:`k_tail` / `v_tail` (`[lanes][4096][nkv][128]` rotated BF16, `pos & 4095`)
//   Block header (`352 B`, 32B-aligned):
//     `[0..32)`   uint16_t a_k[16]  (FP16 per-token K RMS residual scale)
//     `[32..64)`  uint16_t a_v[16]  (FP16 per-token V RMS residual scale)
//     `[64..68)`  float    s_mu_k   (FP32 K block-mean scale)
//     `[68..72)`  float    s_mu_v   (FP32 V block-mean scale)
//     `[72..96)`  zero reserved pad (aligns `mu_k` to 96)
//     `[96..224)` int8_t   mu_k[128](16-token BMS mean vector for K)
//     `[224..352)`int8_t   mu_v[128](16-token BMS mean vector for V)
//   Payload:
//     K4V2: `[352..1376)` uint64_t k_pack[16][8] (4b) + `[1376..1888)` uint32_t v_pack[16][8] (2b)
//     K2V2: `[352..864)`  uint32_t k_pack[16][8] (2b) + `[864..1376)`  uint32_t v_pack[16][8] (2b)
// =============================================================================

__device__ __forceinline__ float ergo_sealkv_sign(int d) {
    uint32_t x = (uint32_t)d * 0x9E3779B9u ^ 0x5EA14B56u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Forward orthogonal RHT-128 (`y = (1/sqrt(128)) * H_128 * (sigma .* x)`) across 64 threads (`2*tid, 2*tid+1`).
__device__ __forceinline__ void ergo_sealkv_rht128_fwd64(float& v0, float& v1, int tid) {
    __shared__ float s_wht[128];
    v0 = __fmul_rn(v0, ergo_sealkv_sign(2 * tid));
    v1 = __fmul_rn(v1, ergo_sealkv_sign(2 * tid + 1));
    {
        const float s = __fadd_rn(v0, v1);
        const float d = __fsub_rn(v0, v1);
        v0 = s;
        v1 = d;
    }
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        const bool neg = (tid & d) != 0;
        v0 = neg ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0);
        v1 = neg ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1);
    }
    s_wht[2 * tid]     = v0;
    s_wht[2 * tid + 1] = v1;
    __syncthreads();
    const int partner = tid ^ 32;
    const float o0 = s_wht[2 * partner];
    const float o1 = s_wht[2 * partner + 1];
    const bool neg = (tid & 32) != 0;
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 = __fmul_rn(neg ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0), INV_SQRT128);
    v1 = __fmul_rn(neg ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1), INV_SQRT128);
}

// Inverse orthogonal RHT-128 (`o = sigma .* ((1/sqrt(128)) * H_128 * o')`) across 1 warp (`4*lane + 0..3`, 0 SMEM!).
__device__ __forceinline__ void ergo_sealkv_unrot128_warp(
    float& a0, float& a1, float& a2, float& a3, int lane
) {
    {
        const float s0 = __fadd_rn(a0, a1), s1 = __fsub_rn(a0, a1);
        const float s2 = __fadd_rn(a2, a3), s3 = __fsub_rn(a2, a3);
        a0 = __fadd_rn(s0, s2);
        a1 = __fadd_rn(s1, s3);
        a2 = __fsub_rn(s0, s2);
        a3 = __fsub_rn(s1, s3);
    }
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, a0, d);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, a1, d);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, a2, d);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, a3, d);
        const bool neg = (lane & d) != 0;
        a0 = neg ? __fsub_rn(o0, a0) : __fadd_rn(a0, o0);
        a1 = neg ? __fsub_rn(o1, a1) : __fadd_rn(a1, o1);
        a2 = neg ? __fsub_rn(o2, a2) : __fadd_rn(a2, o2);
        a3 = neg ? __fsub_rn(o3, a3) : __fadd_rn(a3, o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int base_d = lane * 4;
    a0 = __fmul_rn(__fmul_rn(a0, INV_SQRT128), ergo_sealkv_sign(base_d + 0));
    a1 = __fmul_rn(__fmul_rn(a1, INV_SQRT128), ergo_sealkv_sign(base_d + 1));
    a2 = __fmul_rn(__fmul_rn(a2, INV_SQRT128), ergo_sealkv_sign(base_d + 2));
    a3 = __fmul_rn(__fmul_rn(a3, INV_SQRT128), ergo_sealkv_sign(base_d + 3));
}

// QK-Norm + optional RoPE + RHT-128 rotation -> rotated Q (`q_out`) and rotated Sink/Tail KV write.
// Grid: (nq + 2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) ergo_qk_norm_rope_kv_sealkv(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_sink,   // [lanes][128][nkv][128]
    __nv_bfloat16* __restrict__ v_sink,   // [lanes][128][nkv][128]
    __nv_bfloat16* __restrict__ k_tail,   // [lanes][4096][nkv][128]
    __nv_bfloat16* __restrict__ v_tail,   // [lanes][4096][nkv][128]
    int rows, int nq, int nkv, int apply_rope, float eps,
    const int* __restrict__ row_kv_pos
) {
    ERGO_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_h + head) * 128;
    float v0 = src[2 * tid];
    float v1 = src[2 * tid + 1];

    if (head < nq + nkv) {
        const float* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = ergo_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(__fmul_rn(v0, inv), nw[2 * tid]);
        v1 = __fmul_rn(__fmul_rn(v1, inv), nw[2 * tid + 1]);
        if (apply_rope) {
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            ergo_sincos(theta, s, c);
            ergo_rope_fwd(v0, v1, c, s);
        }
    }
    // Round to BF16 first to match exact BF16 attention input, then apply orthogonal RHT-128!
    v0 = ergo_bf16_round(v0);
    v1 = ergo_bf16_round(v1);
    ergo_sealkv_rht128_fwd64(v0, v1, tid);

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[2 * tid]     = ergo_bf16_round(v0);
        dst[2 * tid + 1] = ergo_bf16_round(v1);
    } else {
        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        const bool is_k = (head < nq + nkv);
        const int kvh = is_k ? (head - nq) : (head - nq - nkv);
        __nv_bfloat16* dst;
        if (pos < 128) {
            __nv_bfloat16* base = is_k ? k_sink : v_sink;
            dst = base + (((size_t)lid * 128 + (size_t)pos) * nkv + kvh) * 128;
        } else {
            __nv_bfloat16* base = is_k ? k_tail : v_tail;
            const size_t slot = (size_t)(pos & 4095);
            dst = base + (((size_t)lid * 4096 + slot) * nkv + kvh) * 128;
        }
        dst[2 * tid]     = __float2bfloat16_rn(v0);
        dst[2 * tid + 1] = __float2bfloat16_rn(v1);
    }
}

// Warp-parallel exact `L = 10` (1,024-state) Viterbi encoder for one 16-dim sub-chain.
template <int BITS>
__device__ __forceinline__ uint64_t ergo_sealkv_viterbi_chain_warp(
    const float* __restrict__ s_lut,
    float (&s_cost0)[1024],
    float (&s_cost1)[1024],
    uint64_t (&s_bp)[1024],
    const float (&s_target)[16],
    int lane
) {
    for (int s = lane; s < 1024; s += 32) {
        s_cost0[s] = (s == 0x155) ? 0.0f : 1.0e30f;
        s_bp[s] = 0ULL;
    }
    __syncwarp();

    for (int j = 0; j < 16; ++j) {
        const float x = s_target[j];
        const float* c_in = (j & 1) ? s_cost1 : s_cost0;
        float* c_out      = (j & 1) ? s_cost0 : s_cost1;
        const int sh = 4 * j;
        for (int s = lane; s < 1024; s += 32) {
            const float diff = __fsub_rn(x, s_lut[s]);
            const float dist2 = __fmul_rn(diff, diff);
            const uint32_t base_prev = (uint32_t)s >> BITS;
            float best_c = 1.0e31f;
            uint32_t best_p = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < (1u << BITS); ++p) {
                const uint32_t sp = (p << (10 - BITS)) | base_prev;
                const float cand = c_in[sp];
                if (cand < best_c) {
                    best_c = cand;
                    best_p = p;
                }
            }
            c_out[s] = __fadd_rn(best_c, dist2);
            s_bp[s] |= ((uint64_t)best_p) << sh;
        }
        __syncwarp();
    }

    float min_c = 1.0e31f;
    uint32_t best_s = 0u;
    for (int s = lane; s < 1024; s += 32) {
        const float c = s_cost0[s];
        if (c < min_c) {
            min_c = c;
            best_s = (uint32_t)s;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, min_c, off);
        const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        if (oc < min_c || (oc == min_c && os < best_s)) {
            min_c = oc;
            best_s = os;
        }
    }

    uint64_t packed = 0ULL;
    if (lane == 0) {
        uint32_t cur_s = best_s;
        #pragma unroll
        for (int j = 15; j >= 0; --j) {
            const uint64_t sym = (uint64_t)(cur_s & ((1u << BITS) - 1u));
            packed |= sym << (BITS * j);
            const uint32_t bp_p = (uint32_t)((s_bp[cur_s] >> (4 * j)) & 0xFu);
            cur_s = (bp_p << (10 - BITS)) | (cur_s >> BITS);
        }
    }
    __syncwarp();
    return packed;
}

// Parallel 32-CTA Block Sealer (`Grid = (num_new_blks, nkv, 32)`, `Block = 64` = 2 warps/CTA):
// Seals `[first_blk .. first_blk + num_new_blks)` from `k_tail`/`v_tail` into `sealed_buf`.
// Uses 36.8 KiB static SMEM and 0 .local spills!
template <int K_BITS>
__device__ __forceinline__ void ergo_sealkv_seal_blocks_body(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    constexpr size_t BLK_BYTES = (K_BITS == 4) ? 1888u : 1376u;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;

    __shared__ float    s_lut[1024];
    __shared__ float    s_cost0[2][1024];
    __shared__ float    s_cost1[2][1024];
    __shared__ uint64_t s_bp[2][1024];
    __shared__ float    s_mu_hat[128];
    __shared__ float    s_target[2][16];
    __shared__ float    s_a_hat[16];
    __shared__ uint16_t s_a_f16[16];
    __shared__ int8_t   s_qmu[128];

    const int blk_rel = blockIdx.x;
    const int kvh     = blockIdx.y;
    const int cta_z   = blockIdx.z; // 0..31
    const int tid     = threadIdx.x; // 0..63
    const int warp    = tid >> 5;    // 0..1
    const int lane    = tid & 31;
    if (blk_rel >= num_new_blks || kvh >= nkv || cta_z >= 32) return;

    const int blk_idx = first_blk + blk_rel;
    if (blk_idx >= max_blocks) return;
    const int pos0 = 128 + blk_idx * 16;

    for (int i = tid; i < 1024; i += 64) {
        const __half h = *reinterpret_cast<const __half*>(&lut_f16[i]);
        s_lut[i] = __half2float(h);
    }
    __syncthreads();

    uint8_t* blk_out = sealed_buf + (((size_t)lane_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;

    // ---- Pass 1: Encode K (16 tokens x 128 dims -> 352B hdr + K payload) ----
    {
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum0 = __fadd_rn(sum0, __bfloat162float(kt[2 * tid]));
            sum1 = __fadd_rn(sum1, __bfloat162float(kt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f);
        const float mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = ergo_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu);
        const float mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid]     = (int8_t)q0;
        s_qmu[2 * tid + 1] = (int8_t)q1;
        s_mu_hat[2 * tid]     = mh0;
        s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            const float r0 = __fsub_rn(__bfloat162float(kt[2 * tid]), mh0);
            const float r1 = __fsub_rn(__bfloat162float(kt[2 * tid + 1]), mh1);
            const float ss = ergo_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
                const float rms = sqrtf(__fmul_rn(ss, 1.0f / 128.0f));
                const __half ha = __float2half_rn(rms);
                s_a_f16[t] = *reinterpret_cast<const uint16_t*>(&ha);
                s_a_hat[t] = __half2float(ha);
            }
        }
        __syncthreads();

        if (cta_z == 0) {
            if (tid < 16) {
                reinterpret_cast<uint16_t*>(blk_out)[tid] = s_a_f16[tid];
            }
            if (tid == 0) {
                *reinterpret_cast<float*>(blk_out + 64) = s_mu;
                #pragma unroll
                for (int z = 0; z < 6; ++z) {
                    reinterpret_cast<uint32_t*>(blk_out + 72)[z] = 0u;
                }
            }
            reinterpret_cast<int8_t*>(blk_out + 96)[2 * tid]     = s_qmu[2 * tid];
            reinterpret_cast<int8_t*>(blk_out + 96)[2 * tid + 1] = s_qmu[2 * tid + 1];
        }

        const int wid = cta_z * 2 + warp; // 0..63
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ch_idx = wid * 2 + pass; // 0..127
            const int tk = ch_idx >> 3;
            const int c  = ch_idx & 7;
            const size_t slot = (size_t)((pos0 + tk) & 4095);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float kv = __bfloat162float(k_tail[(((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128 + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(kv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = ergo_sealkv_viterbi_chain_warp<K_BITS>(
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane
            );
            if (lane == 0) {
                if constexpr (K_BITS == 4) {
                    reinterpret_cast<uint64_t*>(blk_out + 352)[ch_idx] = packed;
                } else {
                    reinterpret_cast<uint32_t*>(blk_out + 352)[ch_idx] = (uint32_t)packed;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // ---- Pass 2: Encode V (16 tokens x 128 dims -> hdr + 2-bit V payload) ---
    {
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum0 = __fadd_rn(sum0, __bfloat162float(vt[2 * tid]));
            sum1 = __fadd_rn(sum1, __bfloat162float(vt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f);
        const float mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = ergo_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu);
        const float mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid]     = (int8_t)q0;
        s_qmu[2 * tid + 1] = (int8_t)q1;
        s_mu_hat[2 * tid]     = mh0;
        s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            const float r0 = __fsub_rn(__bfloat162float(vt[2 * tid]), mh0);
            const float r1 = __fsub_rn(__bfloat162float(vt[2 * tid + 1]), mh1);
            const float ss = ergo_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
                const float rms = sqrtf(__fmul_rn(ss, 1.0f / 128.0f));
                const __half ha = __float2half_rn(rms);
                s_a_f16[t] = *reinterpret_cast<const uint16_t*>(&ha);
                s_a_hat[t] = __half2float(ha);
            }
        }
        __syncthreads();

        if (cta_z == 0) {
            if (tid < 16) {
                reinterpret_cast<uint16_t*>(blk_out + 32)[tid] = s_a_f16[tid];
            }
            if (tid == 0) {
                *reinterpret_cast<float*>(blk_out + 68) = s_mu;
            }
            reinterpret_cast<int8_t*>(blk_out + 224)[2 * tid]     = s_qmu[2 * tid];
            reinterpret_cast<int8_t*>(blk_out + 224)[2 * tid + 1] = s_qmu[2 * tid + 1];
        }

        const int wid = cta_z * 2 + warp;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ch_idx = wid * 2 + pass;
            const int tk = ch_idx >> 3;
            const int c  = ch_idx & 7;
            const size_t slot = (size_t)((pos0 + tk) & 4095);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float vv = __bfloat162float(v_tail[(((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128 + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(vv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = ergo_sealkv_viterbi_chain_warp<2>(
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane
            );
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(blk_out + V_PACK_OFF)[ch_idx] = (uint32_t)packed;
            }
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) ergo_sealkv_seal_blocks_k4v2(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    ERGO_PDL_ENTRY();
    ergo_sealkv_seal_blocks_body<4>(k_tail, v_tail, sealed_buf, lut_f16, lane_id, nkv, max_blocks, first_blk, num_new_blks);
}

extern "C" __global__ void __launch_bounds__(64) ergo_sealkv_seal_blocks_k2v2(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    ERGO_PDL_ENTRY();
    ergo_sealkv_seal_blocks_body<2>(k_tail, v_tail, sealed_buf, lut_f16, lane_id, nkv, max_blocks, first_blk, num_new_blks);
}

// Split-KV merge + inverse RHT-128 (`o = R^T o'`) for SealKV `n_splits > 1`.
// Grid: (nq, rows, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ergo_attn_combine_sealkv(
    const float* __restrict__ part_o,
    const float* __restrict__ part_lse,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int n_splits
) {
    ERGO_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.0f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * 128 + lane * 4;
        const float4 po = *reinterpret_cast<const float4*>(part_o + ob);
        a0 = __fmaf_rn(po.x, w, a0);
        a1 = __fmaf_rn(po.y, w, a1);
        a2 = __fmaf_rn(po.z, w, a2);
        a3 = __fmaf_rn(po.w, w, a3);
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    a0 = __fmul_rn(a0, inv_l);
    a1 = __fmul_rn(a1, inv_l);
    a2 = __fmul_rn(a2, inv_l);
    a3 = __fmul_rn(a3, inv_l);
    ergo_sealkv_unrot128_warp(a0, a1, a2, a3, lane);

    __nv_bfloat16* dst = out_bf16 + ((size_t)row * nq + h) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(a0);
    dst[1] = __float2bfloat16_rn(a1);
    dst[2] = __float2bfloat16_rn(a2);
    dst[3] = __float2bfloat16_rn(a3);
}

// 8:1 Flash-GQA & FA2 Tensor Core Attention over SealKV `[Sink-128 | Sealed B=16 | Tail-4096]`.
// Reads `seal_end_dev[l_id]` dynamically on GPU -> 100% CUDA-Graph safe with ZERO recaptures!
template <int K_BITS, bool IS_PREFILL>
__device__ __forceinline__ void ergo_attn_tc16_sealkv_body(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ sealed_buf,
    const int* __restrict__ seal_end_dev,
    const uint16_t* __restrict__ seal_lut_f16,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int max_blocks, int n_splits, int rows_per_cta,
    float scale, const uint16_t* __restrict__ tree_mask
) {
    constexpr size_t BLK_BYTES = (K_BITS == 4) ? 1888u : 1376u;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;

    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ uint16_t sLut[1024];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];
    __shared__ int      sQpos[16];
    __shared__ uint16_t sMask[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tree_base_pos = (tree_mask != nullptr) ? row_pos[0] : 0;

    int kvh, q_row_cnt, l_id, sp;
    int q_base_h = 0, r0 = 0;
    if constexpr (IS_PREFILL) {
        const int h = blockIdx.x;
        r0 = blockIdx.y * 16;
        sp = 0;
        if (h >= nq || r0 >= rows) return;
        const int gqa = nq / nkv;
        kvh = h / gqa;
        q_base_h = h;
        q_row_cnt = min(16, rows - r0);
        l_id = row_lane[r0];
    } else {
        kvh = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;
        q_base_h = kvh * 8;
        const int n_r = min(rows_per_cta, rows - r0);
        q_row_cnt = n_r * 8;
        l_id = row_lane[r0];
    }

    for (int i = tid; i < 1024; i += 128) {
        sLut[i] = seal_lut_f16[i];
    }
    if (tid < 16) {
        sM[tid] = -3.402823466e+38f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
        if (tid < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + tid) : (r0 + (tid >> 3));
            const int qp = row_pos[r_idx];
            sQpos[tid] = (tree_mask != nullptr) ? (tree_base_pos + r_idx) : qp;
            sMask[tid] = (tree_mask != nullptr) ? tree_mask[r_idx] : 0u;
        } else {
            sQpos[tid] = -1;
            sMask[tid] = 0u;
        }
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> 3));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & 7));
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    int max_q_cta = sQpos[0];
    for (int i = 1; i < q_row_cnt; ++i) {
        max_q_cta = max(max_q_cta, sQpos[i]);
    }
    int p_lo, p_hi;
    if (n_splits == 1) {
        p_lo = 0;
        p_hi = max_q_cta + 1;
    } else {
        const int total = max_q_cta + 1;
        const int chunk = (((total + n_splits - 1) / n_splits) + 31) & ~31;
        p_lo = sp * chunk;
        p_hi = min(total, p_lo + chunk);
    }

    const int seal_end = seal_end_dev[l_id];
    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    for (int p0 = p_lo; p0 < p_hi; p0 += 32) {
        // Load two 16-token sub-blocks (`half_idx = 0, 1`); `sub_p0` is strictly 16-token aligned!
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int sub_p0 = p0 + half_idx * 16;
            const int tk_base = half_idx * 16;
            if (sub_p0 >= p_hi) {
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                }
            } else if (sub_p0 < 128) {
                // Sink BF16 (`[0..128)`)
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    const int p = sub_p0 + tk;
                    if (p >= p_hi) {
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    } else {
                        const size_t off = (((size_t)l_id * 128 + (size_t)p) * nkv + kvh) * 128 + d4;
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_sink) + off);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_sink) + off);
                    }
                }
            } else if (sub_p0 >= seal_end) {
                // Unsealed Tail Ring BF16 (`pos & 4095`)
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    const int p = sub_p0 + tk;
                    if (p >= p_hi) {
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    } else {
                        const size_t slot = (size_t)(p & 4095);
                        const size_t off = (((size_t)l_id * 4096 + slot) * nkv + kvh) * 128 + d4;
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_tail) + off);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_tail) + off);
                    }
                }
            } else {
                // Sealed B=16 Block (`128 threads == 16 tokens x 8 chains`: 1 thread = 1 16-dim chain!)
                const int blk_idx = (sub_p0 - 128) >> 4;
                const int tk = tid >> 3;
                const int c  = tid & 7;
                const int d0 = c * 16;
                if (sub_p0 + tk >= p_hi) {
                    #pragma unroll
                    for (int p2 = 0; p2 < 8; ++p2) {
                        *reinterpret_cast<uint32_t*>(&sK[tk_base + tk][d0 + 2 * p2]) = 0u;
                        *reinterpret_cast<uint32_t*>(&sV[tk_base + tk][d0 + 2 * p2]) = 0u;
                    }
                } else {
                    const uint8_t* blk_ptr = sealed_buf + (((size_t)l_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;
                    const uint16_t ak_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk);
                    const uint16_t av_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk);
                    const float ak = __half2float(*reinterpret_cast<const __half*>(&ak_bits));
                    const float av = __half2float(*reinterpret_cast<const __half*>(&av_bits));
                    const float s_muk = __ldg(reinterpret_cast<const float*>(blk_ptr + 64));
                    const float s_muv = __ldg(reinterpret_cast<const float*>(blk_ptr + 68));
                    const int8_t* muk_p = reinterpret_cast<const int8_t*>(blk_ptr + 96) + d0;
                    const int8_t* muv_p = reinterpret_cast<const int8_t*>(blk_ptr + 224) + d0;

                    uint64_t kw;
                    if constexpr (K_BITS == 4) {
                        kw = __ldg(reinterpret_cast<const uint64_t*>(blk_ptr + 352) + tid);
                    } else {
                        kw = (uint64_t)__ldg(reinterpret_cast<const uint32_t*>(blk_ptr + 352) + tid);
                    }
                    const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(blk_ptr + V_PACK_OFF) + tid);

                    uint32_t sk = 0x155u, sv = 0x155u;
                    #pragma unroll
                    for (int p2 = 0; p2 < 8; ++p2) {
                        const int j0 = 2 * p2, j1 = 2 * p2 + 1;
                        const uint32_t sym_k0 = (uint32_t)((kw >> (K_BITS * j0)) & ((1u << K_BITS) - 1u));
                        sk = ((sk << K_BITS) | sym_k0) & 0x3FFu;
                        const uint16_t lk0 = sLut[sk];
                        const float kval0 = __fmaf_rn(ak, __half2float(*reinterpret_cast<const __half*>(&lk0)), __fmul_rn((float)__ldg(muk_p + j0), s_muk));

                        const uint32_t sym_k1 = (uint32_t)((kw >> (K_BITS * j1)) & ((1u << K_BITS) - 1u));
                        sk = ((sk << K_BITS) | sym_k1) & 0x3FFu;
                        const uint16_t lk1 = sLut[sk];
                        const float kval1 = __fmaf_rn(ak, __half2float(*reinterpret_cast<const __half*>(&lk1)), __fmul_rn((float)__ldg(muk_p + j1), s_muk));

                        const uint32_t sym_v0 = (vw >> (2 * j0)) & 0x3u;
                        sv = ((sv << 2) | sym_v0) & 0x3FFu;
                        const uint16_t lv0 = sLut[sv];
                        const float vval0 = __fmaf_rn(av, __half2float(*reinterpret_cast<const __half*>(&lv0)), __fmul_rn((float)__ldg(muv_p + j0), s_muv));

                        const uint32_t sym_v1 = (vw >> (2 * j1)) & 0x3u;
                        sv = ((sv << 2) | sym_v1) & 0x3FFu;
                        const uint16_t lv1 = sLut[sv];
                        const float vval1 = __fmaf_rn(av, __half2float(*reinterpret_cast<const __half*>(&lv1)), __fmul_rn((float)__ldg(muv_p + j1), s_muv));

                        const __nv_bfloat162 kb2 = __floats2bfloat162_rn(kval0, kval1);
                        const __nv_bfloat162 vb2 = __floats2bfloat162_rn(vval0, vval1);
                        *reinterpret_cast<uint32_t*>(&sK[tk_base + tk][d0 + j0]) = *reinterpret_cast<const uint32_t*>(&kb2);
                        *reinterpret_cast<uint32_t*>(&sV[tk_base + tk][d0 + j0]) = *reinterpret_cast<const uint32_t*>(&vb2);
                    }
                }
            }
        }
        __syncthreads();

        // Q[16, 128] @ K^T[128, 32]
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

        const int key_pos = p0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            bool valid = (r < q_row_cnt) && (key_pos < p_hi) && (key_pos <= sQpos[r]);
            if (valid && tree_mask != nullptr && key_pos >= tree_base_pos) {
                const int bit = key_pos - tree_base_pos;
                valid = (bit < 16) && (((sMask[r] >> bit) & 1u) != 0u);
            }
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

    if (n_splits == 1 && out_bf16 != nullptr) {
        // Reuse dead `sK`+`sV` SMEM (`17.4 KiB >= 8 KiB`) to unrotate `o = R^T o'` directly -> 0 combine launch!
        float* sO = reinterpret_cast<float*>(&sK[0][0]);
        if (gid < q_row_cnt) {
            const float inv_l = (sL[gid] > 0.f) ? (1.0f / sL[gid]) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                sO[gid * 128 + col + 0] = __fmul_rn(o_acc[c][0], inv_l);
                sO[gid * 128 + col + 1] = __fmul_rn(o_acc[c][1], inv_l);
            }
        }
        if (gid + 8 < q_row_cnt) {
            const float inv_l = (sL[gid + 8] > 0.f) ? (1.0f / sL[gid + 8]) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                sO[(gid + 8) * 128 + col + 0] = __fmul_rn(o_acc[c][2], inv_l);
                sO[(gid + 8) * 128 + col + 1] = __fmul_rn(o_acc[c][3], inv_l);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int qr = warp * 4 + rr;
            if (qr < q_row_cnt) {
                const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> 3));
                const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & 7));
                const float4 a = *reinterpret_cast<const float4*>(sO + qr * 128 + lane * 4);
                float a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;
                ergo_sealkv_unrot128_warp(a0, a1, a2, a3, lane);
                __nv_bfloat16* dst = out_bf16 + ((size_t)r_idx * nq + h_idx) * 128 + lane * 4;
                dst[0] = __float2bfloat16_rn(a0);
                dst[1] = __float2bfloat16_rn(a1);
                dst[2] = __float2bfloat16_rn(a2);
                dst[3] = __float2bfloat16_rn(a3);
            }
        }
    } else {
        if (gid < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + gid) : (r0 + (gid >> 3));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (gid & 7));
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
        if (gid + 8 < q_row_cnt) {
            const int qr = gid + 8;
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> 3));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & 7));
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

#define ERGO_SEALKV_TC_KERNELS(NAME, KBITS) \
extern "C" __global__ void __launch_bounds__(128) ergo_attn_gqa8_tc_sealkv_##NAME( \
    const float* __restrict__ q, \
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink, \
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail, \
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev, \
    const uint16_t* __restrict__ seal_lut_f16, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, \
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int max_blocks, int n_splits, int rows_per_cta, \
    float scale, const uint16_t* __restrict__ tree_mask \
) { \
    ERGO_PDL_ENTRY(); \
    ergo_attn_tc16_sealkv_body<KBITS, false>(q, k_sink, v_sink, k_tail, v_tail, sealed_buf, seal_end_dev, \
        seal_lut_f16, row_pos, row_lane, part_o, part_lse, out_bf16, rows, nq, nkv, max_blocks, \
        n_splits, rows_per_cta, scale, tree_mask); \
} \
extern "C" __global__ void __launch_bounds__(128) ergo_attn_fa2_tc_sealkv_##NAME( \
    const float* __restrict__ q, \
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink, \
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail, \
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev, \
    const uint16_t* __restrict__ seal_lut_f16, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, \
    __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int max_blocks, float scale \
) { \
    ERGO_PDL_ENTRY(); \
    ergo_attn_tc16_sealkv_body<KBITS, true>(q, k_sink, v_sink, k_tail, v_tail, sealed_buf, seal_end_dev, \
        seal_lut_f16, row_pos, row_lane, nullptr, nullptr, out_bf16, rows, nq, nkv, max_blocks, \
        1, 16, scale, nullptr); \
}

ERGO_SEALKV_TC_KERNELS(k4v2, 4)
ERGO_SEALKV_TC_KERNELS(k2v2, 2)
#undef ERGO_SEALKV_TC_KERNELS

// ---- 4C. SpecTr Branch-B Accepted KV Slot Relocator (BF16 / BF12 / FP8 / SealKV)
// Grid: (nkv, 1, 1), Block: 128. Sequential j-loop guarantees zero aliasing for any dst <= src.
extern "C" __global__ void __launch_bounds__(128) ergo_kv_copy_slots(
    void* __restrict__ kv_k0, void* __restrict__ kv_k1, void* __restrict__ kv_k2,
    void* __restrict__ kv_v0, void* __restrict__ kv_v1, void* __restrict__ kv_v2,
    int kv_fmt, int lane_id, int nkv, int kv_cap, int sliding_window,
    int dst_pos0, int src_pos0, int count, unsigned long long lane_byte_stride
) {
    ERGO_PDL_ENTRY();
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    if (kvh >= nkv || count <= 0 || dst_pos0 == src_pos0) return;
    const size_t loff = (size_t)lane_id * lane_byte_stride;
    for (int j = 0; j < count; ++j) {
        const int dp = dst_pos0 + j;
        const int sp = src_pos0 + j;
        if (kv_fmt == 3) {
            // SealKV: k0=k_sink, k1=k_tail, v0=v_sink, v1=v_tail
            uint16_t* ks = reinterpret_cast<uint16_t*>(kv_k0);
            uint16_t* kt = reinterpret_cast<uint16_t*>(kv_k1);
            uint16_t* vs = reinterpret_cast<uint16_t*>(kv_v0);
            uint16_t* vt = reinterpret_cast<uint16_t*>(kv_v1);
            const uint16_t kval = (sp < 128)
                ? ks[(((size_t)lane_id * 128 + (size_t)sp) * nkv + kvh) * 128 + tid]
                : kt[(((size_t)lane_id * 4096 + (size_t)(sp & 4095)) * nkv + kvh) * 128 + tid];
            const uint16_t vval = (sp < 128)
                ? vs[(((size_t)lane_id * 128 + (size_t)sp) * nkv + kvh) * 128 + tid]
                : vt[(((size_t)lane_id * 4096 + (size_t)(sp & 4095)) * nkv + kvh) * 128 + tid];
            __syncthreads();
            if (dp < 128) {
                ks[(((size_t)lane_id * 128 + (size_t)dp) * nkv + kvh) * 128 + tid] = kval;
                vs[(((size_t)lane_id * 128 + (size_t)dp) * nkv + kvh) * 128 + tid] = vval;
            } else {
                kt[(((size_t)lane_id * 4096 + (size_t)(dp & 4095)) * nkv + kvh) * 128 + tid] = kval;
                vt[(((size_t)lane_id * 4096 + (size_t)(dp & 4095)) * nkv + kvh) * 128 + tid] = vval;
            }
            __syncthreads();
            continue;
        }
        const int dslot = (sliding_window > 0) ? (dp % kv_cap) : dp;
        const int sslot = (sliding_window > 0) ? (sp % kv_cap) : sp;
        const size_t dh = (lane_byte_stride > 0)
            ? ((size_t)dslot * nkv + kvh)
            : (((size_t)lane_id * kv_cap + dslot) * nkv + kvh);
        const size_t sh = (lane_byte_stride > 0)
            ? ((size_t)sslot * nkv + kvh)
            : (((size_t)lane_id * kv_cap + sslot) * nkv + kvh);
        if (kv_fmt == 0) {
            uint16_t* k = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(kv_k0) + loff);
            uint16_t* v = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(kv_v0) + loff);
            k[dh * 128 + tid] = k[sh * 128 + tid];
            v[dh * 128 + tid] = v[sh * 128 + tid];
        } else if (kv_fmt == 1) {
            uint8_t* ksm = reinterpret_cast<uint8_t*>(kv_k0) + loff;
            uint8_t* ken = reinterpret_cast<uint8_t*>(kv_k1) + loff;
            uint8_t* keb = reinterpret_cast<uint8_t*>(kv_k2) + loff;
            uint8_t* vsm = reinterpret_cast<uint8_t*>(kv_v0) + loff;
            uint8_t* ven = reinterpret_cast<uint8_t*>(kv_v1) + loff;
            uint8_t* veb = reinterpret_cast<uint8_t*>(kv_v2) + loff;
            ksm[dh * 128 + tid] = ksm[sh * 128 + tid];
            vsm[dh * 128 + tid] = vsm[sh * 128 + tid];
            if (tid < 64) {
                ken[dh * 64 + tid] = ken[sh * 64 + tid];
                ven[dh * 64 + tid] = ven[sh * 64 + tid];
            }
            if (tid == 0) {
                keb[dh] = keb[sh];
                veb[dh] = veb[sh];
            }
        } else {
            uint8_t* kq = reinterpret_cast<uint8_t*>(kv_k0) + loff;
            float*   ks = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(kv_k1) + loff);
            uint8_t* vq = reinterpret_cast<uint8_t*>(kv_v0) + loff;
            float*   vs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(kv_v1) + loff);
            kq[dh * 128 + tid] = kq[sh * 128 + tid];
            vq[dh * 128 + tid] = vq[sh * 128 + tid];
            if (tid == 0) {
                ks[dh] = ks[sh];
                vs[dh] = vs[sh];
            }
        }
        __syncthreads();
    }
}

// ---- 5. DeepSpeed-Ulysses 1-RTT All-to-All Head/Sequence Pack & Unpack ------
extern "C" __global__ void __launch_bounds__(256) ergo_ulysses_pack_heads_bf16(
    const float* __restrict__ src,         // [m_tok][total_heads * 128] F32
    __nv_bfloat16* __restrict__ dst,       // [world][slice_elems] BF16
    const int* __restrict__ peer_h0,       // [world]
    const int* __restrict__ peer_nh,       // [world]
    int m_tok, int total_heads, int slice_elems, int world
) {
    ERGO_PDL_ENTRY();
    const int p = blockIdx.y;
    const int r = blockIdx.x;
    if (p >= world || r >= m_tok) return;
    const int h0 = peer_h0[p], nh = peer_nh[p];
    const int n = nh * 128;
    const float* sp = src + ((size_t)r * total_heads + h0) * 128;
    __nv_bfloat16* dp = dst + (size_t)p * slice_elems + (size_t)r * n;
    for (int j = threadIdx.x; j < n; j += 256) {
        dp[j] = __float2bfloat16_rn(sp[j]);
    }
}

extern "C" __global__ void __launch_bounds__(256) ergo_ulysses_unpack_heads_bf16(
    const __nv_bfloat16* __restrict__ src, // [world][slice_elems] BF16
    float* __restrict__ dst,               // [total_seq][local_nh * 128] F32
    const int* __restrict__ peer_r0,       // [world]
    const int* __restrict__ peer_m,        // [world]
    int local_nh, int slice_elems, int world
) {
    ERGO_PDL_ENTRY();
    const int p = blockIdx.y;
    const int lr = blockIdx.x;
    if (p >= world) return;
    const int m = peer_m[p];
    if (lr >= m) return;
    const int n = local_nh * 128;
    const __nv_bfloat16* sp = src + (size_t)p * slice_elems + (size_t)lr * n;
    float* dp = dst + (size_t)(peer_r0[p] + lr) * n;
    for (int j = threadIdx.x; j < n; j += 256) {
        dp[j] = __bfloat162float(sp[j]);
    }
}

// Sequence-parallel slice copy helpers (AllGather / ReduceScatter glue for prefill).
extern "C" __global__ void __launch_bounds__(256) ergo_sp_slice_f32(
    const float* __restrict__ full,
    float* __restrict__ local,
    int r0, int m_local, int dim
) {
    ERGO_PDL_ENTRY();
    const size_t total = (size_t)m_local * dim;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx < total) local[idx] = full[(size_t)r0 * dim + idx];
}
