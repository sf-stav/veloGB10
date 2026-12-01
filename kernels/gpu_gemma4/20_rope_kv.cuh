// 20_rope_kv.cuh — Fused QK-norm + unscaled V-norm + full/proportional RoPE + dual KV cache
// writes (sliding ring mod 1024 for HD=256; global linear k_eq_v for HD=512) + DeepSpeed-Ulysses
// 1-RTT All-to-All pack/unpack kernels (FP32 exact & BF16 wire compression).
#pragma once

// Helper: normalize a single head of length HD (multiple of 32: 256 or 512) inside one warp,
// apply rotate-half RoPE over the first `rot_dim` dims (using `inv_freq[0..rot_dim/2)`), and
// store to dst (f32 or bf16). Zero local memory!
template <int HD, bool WITH_SCALE, bool DO_ROPE>
__device__ __forceinline__ void g4_head_norm_rope(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_freq,
    float* __restrict__ dst_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int pos, int rot_dim, float eps, int lane
) {
    constexpr int EPT = HD / 32; // 8 for HD=256, 16 for HD=512
    float reg[EPT];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        const float v = src[idx];
        reg[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), (float)HD), eps));
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        float v = __fmul_rn(reg[i], inv);
        if constexpr (WITH_SCALE) v = __fmul_rn(v, __bfloat162float(w[idx]));
        reg[i] = v;
    }
    if constexpr (DO_ROPE) {
        // Official Gemma 4 proportional RoPE (transformers/models/gemma4/modeling_gemma4.py):
        // inv_freq is zero-padded from `rot_dim / 2` to `HD / 2`, and `rotate_half(x)` pairs
        // `(x[j], x[j + HD / 2])` for `j < rot_dim / 2` (dims 0..63 paired with 256..319 on HD=512;
        // dims 0..127 paired with 128..255 on HD=256), leaving all remaining dims unrotated!
        constexpr int HALF_HEAD = EPT / 2; // 4 (dim +128) for HD=256, 8 (dim +256) for HD=512
        const int rot_iters = (rot_dim / 2) / 32;
        #pragma unroll
        for (int i = 0; i < HALF_HEAD; ++i) {
            if (i < rot_iters) {
                const int j = i * 32 + lane;
                float s, c;
                g4_sincos(__fmul_rn((float)pos, inv_freq[j]), s, c);
                const float x0 = reg[i];
                const float x1 = reg[i + HALF_HEAD];
                reg[i] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
                reg[i + HALF_HEAD] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        if (dst_f32) dst_f32[idx] = reg[i];
        if (dst_bf16) dst_bf16[idx] = __float2bfloat16_rn(reg[i]);
    }
}

// Fused Q/K/V norm + RoPE + KV cache write for BOTH sliding (HD=256, ring mod sliding_window,
// separate v_in) and global (HD=512, linear pos, k_eq_v -> v_in == k_in).
// Grid: (nq + 2*nkv, rows, 1), block: 32 (1 warp per head!).
// - blockIdx.x in [0, nq): Q head -> writes q_out (f32)
// - blockIdx.x in [nq, nq + nkv): K head -> writes kv_k[slot * kv_stride + kvh * HD] (bf16)
// - blockIdx.x in [nq + nkv, nq + 2*nkv): V head (unscaled v_norm, NO RoPE!) -> writes kv_v[...] (bf16)
template <int HD>
__device__ __forceinline__ void g4_qkv_rope_kv_body(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,      // pass k_in when attention_k_eq_v = true!
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,     // absolute position per row [rows]
    const int* __restrict__ row_lane,    // lane index per row [rows]
    float* __restrict__ q_out,           // [rows][nq * HD] f32
    __nv_bfloat16* __restrict__ kv_k,    // [lanes][kv_cap][nkv * HD] bf16
    __nv_bfloat16* __restrict__ kv_v,    // [lanes][kv_cap][nkv * HD] bf16
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    const int pos = row_pos[row];
    const int l_id = row_lane[row];
    // Sliding ring uses `kv_cap = sliding_window + 512` (1536) so parallel prefill chunks (<= 512)
    // and DFlash verify/rollback blocks (<= 32) NEVER alias live keys inside `[q_pos + 1 - 1024 .. q_pos]`!
    const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
    const size_t kv_base = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)(nkv * HD);

    if (h < nq) {
        const size_t off = ((size_t)row * nq + h) * HD;
        g4_head_norm_rope<HD, true, true>(q_in + off, q_norm_w, inv_freq, q_out + off, nullptr, pos, rot_dim, eps, lane);
    } else if (h < nq + nkv) {
        const int kvh = h - nq;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        g4_head_norm_rope<HD, true, true>(k_in + in_off, k_norm_w, inv_freq, nullptr, kv_k + kv_base + (size_t)kvh * HD, pos, rot_dim, eps, lane);
    } else {
        const int kvh = h - nq - nkv;
        if (kvh >= nkv) return;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        // V-norm: unscaled (WITH_SCALE=false), NO RoPE (DO_ROPE=false)!
        g4_head_norm_rope<HD, false, false>(v_in + in_off, nullptr, nullptr, nullptr, kv_v + kv_base + (size_t)kvh * HD, pos, 0, eps, lane);
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_hd256(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, __nv_bfloat16* kv_k, __nv_bfloat16* kv_v,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_body<256>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                             q_out, kv_k, kv_v, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_hd512(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, __nv_bfloat16* kv_k, __nv_bfloat16* kv_v,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_body<512>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                             q_out, kv_k, kv_v, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

// =========================================================================
// Wave 5 (C28): Lossless Exponent-Window BF12 KV Cache (`--kv-cache bf12`)
//   - HD=256: 384 B/head (256 B sm + 128 B exp) + 1 B base = 385 B vs 512 B (-24.8%, 1.330x!)
//   - HD=512: 768 B/head (512 B sm + 256 B exp) + 1 B base = 769 B vs 1024 B (-24.9%, 1.332x!)
//   - 15 full octaves bit-exact ([2^-14, 1.0] of head max; < 2^-14 * max flushed to 0.0f).
// =========================================================================
__device__ __forceinline__ int g4_warp_max_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ uint8_t g4_bf16_sm(uint16_t b) {
    return (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
}
__device__ __forceinline__ uint32_t g4_bf16_code(uint16_t b, int base) {
    const int e = (int)((b >> 7) & 0xFFu);
    if (e < base) return 0u;
    const int c = e - base + 1;
    return (uint32_t)(c > 15 ? 15 : c);
}
__device__ __forceinline__ float g4_bf12_dec(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    const uint32_t bits = ((((sm & 0x80u) << 24) | ((sm & 0x7Fu) << 16) | ((base_m1 + code) << 23)) & nz);
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t g4_bf12_dec_u16(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    return ((((sm & 0x80u) << 8) | (sm & 0x7Fu) | ((base_m1 + code) << 7)) & nz);
}
__device__ __forceinline__ __nv_bfloat16 g4_bf12_dec_bf16(uint32_t sm, uint32_t code, uint32_t base_m1) {
    return __ushort_as_bfloat16((uint16_t)g4_bf12_dec_u16(sm, code, base_m1));
}

template <int HD, bool WITH_SCALE, bool DO_ROPE>
__device__ __forceinline__ void g4_head_norm_rope_bf12(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_freq,
    uint8_t* __restrict__ dst_bf12,
    uint8_t* __restrict__ dst_base,
    int pos, int rot_dim, float eps, int lane
) {
    constexpr int EPT = HD / 32; // 8 (HD=256) or 16 (HD=512)
    float reg[EPT];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        const float v = src[idx];
        reg[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), (float)HD), eps));
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        float v = __fmul_rn(reg[i], inv);
        if constexpr (WITH_SCALE) v = __fmul_rn(v, __bfloat162float(w[idx]));
        reg[i] = v;
    }
    if constexpr (DO_ROPE) {
        constexpr int HALF_HEAD = EPT / 2;
        const int rot_iters = (rot_dim / 2) / 32;
        #pragma unroll
        for (int i = 0; i < HALF_HEAD; ++i) {
            if (i < rot_iters) {
                const int j = i * 32 + lane;
                float s, c;
                g4_sincos(__fmul_rn((float)pos, inv_freq[j]), s, c);
                const float x0 = reg[i];
                const float x1 = reg[i + HALF_HEAD];
                reg[i] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
                reg[i + HALF_HEAD] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
            }
        }
    }
    uint16_t bf[EPT];
    int emax = 0;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(reg[i]));
        bf[i] = b;
        int e = (int)((b >> 7) & 0xFFu);
        if (e > 254) e = 254;
        emax = max(emax, e);
    }
    emax = g4_warp_max_i32(emax);
    const int base = (emax > 14) ? (emax - 14) : 1;
    if (lane == 0) *dst_base = (uint8_t)base;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        dst_bf12[i * 32 + lane] = g4_bf16_sm(bf[i]);
    }
    #pragma unroll
    for (int j = 0; j < EPT / 2; ++j) {
        const uint32_t c0 = g4_bf16_code(bf[2 * j], base);
        const uint32_t c1 = g4_bf16_code(bf[2 * j + 1], base);
        dst_bf12[HD + j * 32 + lane] = (uint8_t)(c0 | (c1 << 4));
    }
}

template <int HD>
__device__ __forceinline__ void g4_qkv_rope_kv_bf12_body(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ q_out,
    uint8_t* __restrict__ kv_k,
    uint8_t* __restrict__ kv_k_base,
    uint8_t* __restrict__ kv_v,
    uint8_t* __restrict__ kv_v_base,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    constexpr size_t HB = (size_t)HD + (size_t)(HD >> 1); // 384 (HD=256) or 768 (HD=512)
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    const int pos = row_pos[row];
    const int l_id = row_lane[row];
    const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
    const size_t head_slot = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv;

    if (h < nq) {
        const size_t off = ((size_t)row * nq + h) * HD;
        g4_head_norm_rope<HD, true, true>(q_in + off, q_norm_w, inv_freq, q_out + off, nullptr, pos, rot_dim, eps, lane);
    } else if (h < nq + nkv) {
        const int kvh = h - nq;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        const size_t hi = head_slot + (size_t)kvh;
        g4_head_norm_rope_bf12<HD, true, true>(k_in + in_off, k_norm_w, inv_freq, kv_k + hi * HB, kv_k_base + hi, pos, rot_dim, eps, lane);
    } else {
        const int kvh = h - nq - nkv;
        if (kvh >= nkv) return;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        const size_t hi = head_slot + (size_t)kvh;
        g4_head_norm_rope_bf12<HD, false, false>(v_in + in_off, nullptr, nullptr, kv_v + hi * HB, kv_v_base + hi, pos, 0, eps, lane);
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_bf12_hd256(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, uint8_t* kv_k, uint8_t* kv_k_base, uint8_t* kv_v, uint8_t* kv_v_base,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_bf12_body<256>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                  q_out, kv_k, kv_k_base, kv_v, kv_v_base, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_bf12_hd512(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, uint8_t* kv_k, uint8_t* kv_k_base, uint8_t* kv_v, uint8_t* kv_v_base,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_bf12_body<512>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                  q_out, kv_k, kv_k_base, kv_v, kv_v_base, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

// =========================================================================
// Wave 7 (C29): Per-Head Scaled FP8 E4M3 KV Cache (`--kv-cache fp8`)
//   - HD=256: 256 B payload + 4 B FP32 scale = 260 B vs 512 B BF16 (1.97x smaller!)
//   - HD=512: 512 B payload + 4 B FP32 scale = 516 B vs 1024 B BF16 (1.98x smaller!)
// =========================================================================
__device__ __forceinline__ float g4_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ uint8_t g4_f32_to_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float g4_e4m3_to_f32(uint8_t u) {
    return __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)u, __NV_E4M3).x));
}
__device__ __forceinline__ uint2 g4_fp8_unpack4_bf16(uint32_t u4, float sc) {
    const uint32_t b0 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g4_e4m3_to_f32((uint8_t)(u4 & 0xFFu)), sc)));
    const uint32_t b1 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g4_e4m3_to_f32((uint8_t)((u4 >> 8) & 0xFFu)), sc)));
    const uint32_t b2 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g4_e4m3_to_f32((uint8_t)((u4 >> 16) & 0xFFu)), sc)));
    const uint32_t b3 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g4_e4m3_to_f32((uint8_t)((u4 >> 24) & 0xFFu)), sc)));
    return make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

template <int HD, bool WITH_SCALE, bool DO_ROPE>
__device__ __forceinline__ void g4_head_norm_rope_fp8(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_freq,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int pos, int rot_dim, float eps, int lane
) {
    constexpr int EPT = HD / 32;
    float reg[EPT];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        const float v = src[idx];
        reg[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_warp_sum(ss), (float)HD), eps));
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int idx = i * 32 + lane;
        float v = __fmul_rn(reg[i], inv);
        if constexpr (WITH_SCALE) v = __fmul_rn(v, __bfloat162float(w[idx]));
        reg[i] = v;
    }
    if constexpr (DO_ROPE) {
        constexpr int HALF_HEAD = EPT / 2;
        const int rot_iters = (rot_dim / 2) / 32;
        #pragma unroll
        for (int i = 0; i < HALF_HEAD; ++i) {
            if (i < rot_iters) {
                const int j = i * 32 + lane;
                float s, c;
                g4_sincos(__fmul_rn((float)pos, inv_freq[j]), s, c);
                const float x0 = reg[i];
                const float x1 = reg[i + HALF_HEAD];
                reg[i] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
                reg[i + HALF_HEAD] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
            }
        }
    }
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) amax = fmaxf(amax, fabsf(reg[i]));
    amax = g4_warp_max_f32(amax);
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) *dst_scale = sc;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        dst_fp8[i * 32 + lane] = g4_f32_to_e4m3(__fmul_rn(reg[i], inv_sc));
    }
}

template <int HD>
__device__ __forceinline__ void g4_qkv_rope_kv_fp8_body(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ q_out,
    uint8_t* __restrict__ kv_k,
    float* __restrict__ kv_k_scale,
    uint8_t* __restrict__ kv_v,
    float* __restrict__ kv_v_scale,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    const int pos = row_pos[row];
    const int l_id = row_lane[row];
    const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
    const size_t head_slot = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv;

    if (h < nq) {
        const size_t off = ((size_t)row * nq + h) * HD;
        g4_head_norm_rope<HD, true, true>(q_in + off, q_norm_w, inv_freq, q_out + off, nullptr, pos, rot_dim, eps, lane);
    } else if (h < nq + nkv) {
        const int kvh = h - nq;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        const size_t hi = head_slot + (size_t)kvh;
        g4_head_norm_rope_fp8<HD, true, true>(k_in + in_off, k_norm_w, inv_freq, kv_k + hi * HD, kv_k_scale + hi, pos, rot_dim, eps, lane);
    } else {
        const int kvh = h - nq - nkv;
        if (kvh >= nkv) return;
        const size_t in_off = ((size_t)row * nkv + kvh) * HD;
        const size_t hi = head_slot + (size_t)kvh;
        g4_head_norm_rope_fp8<HD, false, false>(v_in + in_off, nullptr, nullptr, kv_v + hi * HD, kv_v_scale + hi, pos, 0, eps, lane);
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_fp8_hd256(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, uint8_t* kv_k, float* kv_k_scale, uint8_t* kv_v, float* kv_v_scale,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_fp8_body<256>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                 q_out, kv_k, kv_k_scale, kv_v, kv_v_scale, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

extern "C" __global__ void __launch_bounds__(32) g4_qkv_rope_kv_fp8_hd512(
    const float* q_in, const float* k_in, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float* inv_freq,
    const int* row_pos, const int* row_lane,
    float* q_out, uint8_t* kv_k, float* kv_k_scale, uint8_t* kv_v, float* kv_v_scale,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int rot_dim, float eps
) {
    G4_PDL_ENTRY();
    g4_qkv_rope_kv_fp8_body<512>(q_in, k_in, v_in, q_norm_w, k_norm_w, inv_freq, row_pos, row_lane,
                                 q_out, kv_k, kv_k_scale, kv_v, kv_v_scale, rows, nq, nkv, kv_cap, sliding_window, rot_dim, eps);
}

// ---- DeepSpeed-Ulysses 1-RTT All-to-All pack/unpack kernels (BF16 wire) ----
// Packs token-local `[m_tok][total_q * HD]` Q (and K/V) into per-peer contiguous slices
// `[world][slice_elems]` bf16 for Velo-Fabric `all_to_all` (`TP_LEN_FLAG_A2A`).
extern "C" __global__ void __launch_bounds__(256) g4_ulysses_pack_heads_bf16(
    const float* __restrict__ src,         // [m_tok][total_heads * HD] f32
    __nv_bfloat16* __restrict__ dst,       // [world][slice_elems] bf16
    const int* __restrict__ peer_h0,       // [world] first head for peer p
    const int* __restrict__ peer_nh,       // [world] head count for peer p
    int m_tok, int total_heads, int hd, int slice_elems, int world
) {
    G4_PDL_ENTRY();
    const int p = blockIdx.y;
    const int r = blockIdx.x;
    if (p >= world || r >= m_tok) return;
    const int h0 = peer_h0[p], nh = peer_nh[p];
    const int n = nh * hd;
    const float* sp = src + ((size_t)r * total_heads + h0) * hd;
    __nv_bfloat16* dp = dst + (size_t)p * slice_elems + (size_t)r * n;
    for (int j = threadIdx.x; j < n; j += 256) {
        dp[j] = __float2bfloat16_rn(sp[j]);
    }
}

extern "C" __global__ void __launch_bounds__(256) g4_ulysses_unpack_heads_bf16(
    const __nv_bfloat16* __restrict__ src, // [world][slice_elems] bf16 (received from all_to_all)
    float* __restrict__ dst,               // [total_seq][local_nh * HD] f32
    const int* __restrict__ peer_r0,       // [world] first sequence row owned by peer p
    const int* __restrict__ peer_m,        // [world] token count owned by peer p
    int local_nh, int hd, int slice_elems, int world
) {
    G4_PDL_ENTRY();
    const int p = blockIdx.y;
    const int lr = blockIdx.x;
    if (p >= world) return;
    const int m = peer_m[p];
    if (lr >= m) return;
    const int n = local_nh * hd;
    const __nv_bfloat16* sp = src + (size_t)p * slice_elems + (size_t)lr * n;
    float* dp = dst + (size_t)(peer_r0[p] + lr) * n;
    for (int j = threadIdx.x; j < n; j += 256) {
        dp[j] = __bfloat162float(sp[j]);
    }
}
