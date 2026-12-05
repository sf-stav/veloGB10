// gpu_flint/00_common.cuh — SM121a MMA, NVFP4 E2M1/E4M3, lossless BF12 B32, and T5 RMSNorm primitives.
#pragma once

__device__ __forceinline__ uint4 fl_ldw4(const void* p) {
    uint4 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 fl_ldw2(const void* p) {
    uint2 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t fl_ldw1_l1(const void* p) {
    uint32_t v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 fl_lda4_f16(const __half* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 fl_lda4_u16(const uint16_t* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

// Two E4M3 bytes -> f16x2
__device__ __forceinline__ uint32_t fl_e4m3x2(uint32_t two_bytes) {
    uint32_t r;
    const uint16_t v = (uint16_t)two_bytes;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ uint32_t fl_e4m3_bcast(uint32_t b) {
    return fl_e4m3x2((b & 0xFFu) | ((b & 0xFFu) << 8));
}

// Eight E2M1 nibbles (low nibble = even k) -> four f16x2 (SM121a native cvt).
__device__ __forceinline__ void fl_e2m1x8(uint32_t w, uint32_t o[4]) {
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

__device__ __forceinline__ uint32_t fl_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// Exact lossless conversion of unpacked E2M1*E4M3 f16x2 (<= 5 mantissa bits, max 2688.0) to bf16x2 (7 mantissa bits).
__device__ __forceinline__ uint32_t fl_f16x2_to_bf16x2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void fl_mma_f16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fl_mma_bf16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fl_bf_group(float (&acc)[4], const uint4 xa, const uint4 xb, const uint4 w) {
    fl_mma_bf16(acc, xa.x, xb.x, xa.y, xb.y, w.x, w.y);
    fl_mma_bf16(acc, xa.z, xb.z, xa.w, xb.w, w.z, w.w);
}

__device__ __forceinline__ float fl_silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float fl_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float fl_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint16_t fl_f32x2_to_e4m3x2(float lo, float hi) {
    lo = fminf(fmaxf(lo, -448.0f), 448.0f);
    hi = fminf(fmaxf(hi, -448.0f), 448.0f);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
    return pair;
}

__device__ __forceinline__ uint8_t fl_f32_to_e4m3(float v) {
    return (uint8_t)(fl_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
}

__device__ __forceinline__ float fl_e4m3_to_f32(uint8_t b) {
    const uint32_t h2 = fl_e4m3x2((uint32_t)b);
    const __half h = *reinterpret_cast<const __half*>(&h2);
    return __half2float(h);
}

// ---- Lossless BF12 B32 inline decoder (exact 0-ULP inverse of crate::bf12::b32_pack_bf12) ----
__device__ __forceinline__ uint32_t fl_bf12_dec2_m1(uint32_t sm16, uint32_t en8, uint32_t eb_m1) {
    const uint32_t s0 = sm16 & 0xFFu, s1 = (sm16 >> 8) & 0xFFu;
    const uint32_t c0 = en8 & 0xFu,   c1 = (en8 >> 4) & 0xFu;
    const uint32_t e0 = c0 ? (eb_m1 + c0) : 0u;
    const uint32_t e1 = c1 ? (eb_m1 + c1) : 0u;
    const uint32_t b0 = ((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu);
    const uint32_t b1 = ((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ uint4 fl_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    uint4 o;
    o.x = fl_bf12_dec2_m1(sm.x,        e_nib,       eb_m1);
    o.y = fl_bf12_dec2_m1(sm.x >> 16,  e_nib >> 8,  eb_m1);
    o.z = fl_bf12_dec2_m1(sm.y,        e_nib >> 16, eb_m1);
    o.w = fl_bf12_dec2_m1(sm.y >> 16,  e_nib >> 24, eb_m1);
    return o;
}

__device__ __forceinline__ bool fl_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t fl_bf12_esc_find(
    const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk == key) return (uint16_t)(kv & 0xFFFFu);
        if (mk < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

__device__ __forceinline__ uint4 fl_bf12_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb_m1,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o = fl_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(fl_bf12_has_esc(e_nib), 0)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)fl_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
                if (j == 0)      o.x = (o.x & 0xFFFF0000u) | raw;
                else if (j == 1) o.x = (o.x & 0x0000FFFFu) | (raw << 16);
                else if (j == 2) o.y = (o.y & 0xFFFF0000u) | raw;
                else if (j == 3) o.y = (o.y & 0x0000FFFFu) | (raw << 16);
                else if (j == 4) o.z = (o.z & 0xFFFF0000u) | raw;
                else if (j == 5) o.z = (o.z & 0x0000FFFFu) | (raw << 16);
                else if (j == 6) o.w = (o.w & 0xFFFF0000u) | raw;
                else             o.w = (o.w & 0x0000FFFFu) | (raw << 16);
            }
        }
    }
    return o;
}

// ---- Elementwise, Embed, Residual & Plain T5 RMSNorm (`w * x * rsqrt(mean(x^2) + eps)`) ----
extern "C" __global__ void flint_bf16_to_f16(
        const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    FLINT_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

extern "C" __global__ void flint_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    FLINT_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" __global__ void flint_f32_to_f16(
        const float* __restrict__ src, __half* __restrict__ dst, int n) {
    FLINT_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void flint_embed_gather(
        const __nv_bfloat16* __restrict__ emb, const uint32_t* __restrict__ ids,
        __nv_bfloat16* __restrict__ out, int M, int D) {
    FLINT_PDL_ENTRY();
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || d >= D) return;
    out[(size_t)t * D + d] = emb[(size_t)ids[t] * D + d];
}

extern "C" __global__ void flint_residual_add_f32(
        __nv_bfloat16* __restrict__ h, const float* __restrict__ delta, int n) {
    FLINT_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + delta[i]);
}

extern "C" __global__ __launch_bounds__(256) void flint_rmsnorm(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* __restrict__ y_bf16,
        __half* __restrict__ y_f16,
        int M, int D, float eps) {
    FLINT_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = fl_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = fl_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        const float y = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        if (y_bf16) y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(y);
        if (y_f16)  y_f16[(size_t)t * D + i]  = __float2half_rn(y);
    }
}

extern "C" __global__ __launch_bounds__(256) void flint_res_add_rmsnorm(
        __nv_bfloat16* __restrict__ h,
        const float* __restrict__ delta,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* __restrict__ y_bf16,
        __half* __restrict__ y_f16,
        int M, int D, float eps) {
    FLINT_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* hr = h + (size_t)t * D;
    const float* dr = delta + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const __nv_bfloat16 hv = __float2bfloat16_rn(__bfloat162float(hr[i]) + dr[i]);
        hr[i] = hv;
        const float v = __bfloat162float(hv);
        s = fmaf(v, v, s);
    }
    s = fl_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = fl_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        const float y = __bfloat162float(hr[i]) * inv * __bfloat162float(w[i]);
        if (y_bf16) y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(y);
        if (y_f16)  y_f16[(size_t)t * D + i]  = __float2half_rn(y);
    }
}
