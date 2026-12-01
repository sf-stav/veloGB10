// gpu_ling32/00_common.cuh: SM121a conversion, MMA, memory, and activation primitives.

__device__ __forceinline__ uint4 l32_ldw4(const void* p) {
    uint4 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 l32_lda4(const __half* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 l32_ldbf4(const __nv_bfloat16* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

// Two E4M3 bytes (low byte = element 0) -> f16x2.
__device__ __forceinline__ uint32_t l32_e4m3x2(uint32_t two_bytes) {
    uint32_t r;
    const uint16_t v = (uint16_t)two_bytes;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ uint32_t l32_e4m3_bcast(uint32_t b) {
    return l32_e4m3x2((b & 0xFFu) | ((b & 0xFFu) << 8));
}

// Eight E2M1 nibbles (low nibble = even k) -> four f16x2 (SM121a native cvt).
__device__ __forceinline__ void l32_e2m1x8(uint32_t w, uint32_t o[4]) {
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

// UE8M0 byte -> 2^(b - 127) as f32.
__device__ __forceinline__ float l32_ue8m0(uint32_t b) {
    return __int_as_float(b ? (int)(b << 23) : (1 << 22));
}

__device__ __forceinline__ void l32_mma_f16(
        float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void l32_mma_bf16(
        float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t l32_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// Ling-3.2 SwiGLU with optional per-layer clamp:
//   gate = silu(g); if limit > 0: gate = min(gate, limit), u = clamp(u, -limit, limit); return gate * u.
// Matches BailingMoeV3MLP.forward verbatim (modeling_bailing_moe_v3_vl.py L423-428).
__device__ __forceinline__ float l32_swiglu_clamp(float g, float u, float limit) {
    float sg = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
        sg = fminf(sg, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return sg * u;
}

__device__ __forceinline__ float l32_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float l32_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Convert BF16 [M, K] -> F16 [M, K] for F16 MMA paths (MXFP8 / NVFP4).
extern "C" __global__ void ling32_bf16_to_f16(
        const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

extern "C" __global__ void ling32_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" __global__ void ling32_f32_to_f16(
        const float* __restrict__ src, __half* __restrict__ dst, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void ling32_bf16_to_f32(
        const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    LING32_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// =============================================================================
// SM121a Native Block-Scaled Tensor-Core MMAs & E4M3 / NVFP4 Activation Quantizers
// =============================================================================

__device__ __forceinline__ uint16_t l32_f32x2_to_e4m3x2(float lo, float hi) {
    lo = fminf(fmaxf(lo, -448.0f), 448.0f);
    hi = fminf(fmaxf(hi, -448.0f), 448.0f);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
    return pair;
}

__device__ __forceinline__ uint8_t l32_f32_to_e4m3(float v) {
    return (uint8_t)(l32_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
}

__device__ __forceinline__ uint32_t l32_f32x2_to_e2m1x2(float lo, float hi) {
    uint32_t packed;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }"
        : "=r"(packed) : "f"(lo), "f"(hi));
    return packed;
}

// Native SM121a MXFP8 W8A8 MMA: m16n8k32 e4m3 x e4m3, ue8m0 scale_vec::1X (byte BID of sfa/sfb).
template <int BID>
__device__ __forceinline__ void l32_mma_mx8(
        float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BID));
}

// Native SM121a NVFP4 W4A4 MMA: m16n8k64 e2m1 x e2m1, ue4m3 scale_vec::4X.
__device__ __forceinline__ void l32_mma_nv4(
        float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Quantize F16 [M, K] -> MXFP8 E4M3 codes [M, K] + UE8M0 scales [M, K/32] (K % 32 == 0).
// grid: (M, ceil((K/32)/8), 1), block: 256 (each warp handles 1 32-element block; 1 thread per element!).
extern "C" __global__ __launch_bounds__(256) void ling32_act_quant_mx8(
        const __half* __restrict__ src,     // [M, K]
        uint8_t* __restrict__ dst_c,        // [M, K]
        uint8_t* __restrict__ dst_s,        // [M, K/32]
        int M, int K) {
    LING32_PDL_ENTRY();
    const int row = blockIdx.x;
    const int grp = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int k32 = K >> 5;
    if (row >= M || grp >= k32) return;
    const int idx = row * K + grp * 32 + lane;
    const float v = __half2float(src[idx]);
    const float amax = l32_warp_max(fabsf(v));
    const float min_scale = __int_as_float(0x00400000);
    const float raw = amax * (1.0f / 448.0f);
    int exp_u = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
    exp_u = (raw <= min_scale) ? 0 : min(exp_u, 254);
    const float scale = fmaxf(__int_as_float(exp_u << 23), min_scale);
    const float inv = (exp_u == 0) ? __int_as_float(0x7F000000) : __frcp_rn(scale);
    dst_c[idx] = l32_f32_to_e4m3(v * inv);
    if (lane == 0) dst_s[(size_t)row * k32 + grp] = (uint8_t)exp_u;
}

// Quantize F16 [M, K] -> NVFP4 E2M1 packed nibbles [M, K/2] + UE4M3 block-16 scales [M, K/16] + row outer scale [M].
// grid: (M, 1, 1), block: 256. Each row has one outer scale `amax / (6.0 * 448.0)` so all block scales stay in E4M3.
extern "C" __global__ __launch_bounds__(256) void ling32_act_quant_nv4(
        const __half* __restrict__ src,     // [M, K]
        uint8_t* __restrict__ dst_c,        // [M, K/2]
        uint8_t* __restrict__ dst_s,        // [M, K/16]
        float* __restrict__ dst_gs,         // [M] outer scale (amax / 2688.0)
        int M, int K) {
    LING32_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __half* xr = src + (size_t)row * K;
    float rmax = 0.0f;
    for (int i = tid; i < K; i += 256) {
        rmax = fmaxf(rmax, fabsf(__half2float(xr[i])));
    }
    rmax = l32_warp_max(rmax);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = rmax;
    __syncthreads();
    float amax = (tid < 8) ? sw[tid] : 0.0f;
    amax = l32_warp_max(amax);
    if (tid == 0) {
        sw[0] = amax;
        dst_gs[row] = amax * (1.0f / 2688.0f);
    }
    __syncthreads();
    amax = sw[0];
    const float outer = amax * (1.0f / 2688.0f);
    const float inv_outer = (outer > 1e-30f) ? (1.0f / outer) : 0.0f;

    // Each half-warp (16 threads) quantizes one 16-element group -> 8 packed bytes + 1 UE4M3 scale byte.
    const int k16 = K >> 4;
    const int lane16 = tid & 15;
    const int hg_per_cta = 16; // 256 / 16
    for (int g = (tid >> 4); g < k16; g += hg_per_cta) {
        const float v = __half2float(xr[g * 16 + lane16]);
        float gmax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
        const float sc_raw = fminf(gmax * inv_outer * (1.0f / 6.0f), 448.0f);
        const uint8_t sb = l32_f32_to_e4m3(sc_raw);
        // Exact round-tripped E4M3 scale value for quantization
        const uint32_t sh2 = l32_e4m3x2((uint32_t)sb);
        const float sc_q = __half2float(__ushort_as_half(sh2 & 0xFFFFu));
        const float denom = sc_q * outer;
        const float inv = (denom > 1e-30f) ? (1.0f / denom) : 0.0f;
        const float qv = v * inv;
        const float qv_hi = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
        if ((lane16 & 1) == 0) {
            const uint32_t b = l32_f32x2_to_e2m1x2(qv, qv_hi);
            dst_c[(size_t)row * (K >> 1) + g * 8 + (lane16 >> 1)] = (uint8_t)b;
        }
        if (lane16 == 0) {
            dst_s[(size_t)row * k16 + g] = sb;
        }
    }
}
