// =============================================================================
// kernels/gpu_ergo/00_abi.cuh — Amazon Ergo kernel ABI, PDL macros, zero-stack
// math helpers, deterministic reductions, and build-id handshake.
// =============================================================================
#pragma once

#define ERGO_ABI_VERSION 1u
#define ERGO_HEAD_DIM 128
#define ERGO_SWA_WINDOW 512
#define ERGO_SWA_SLOTS (ERGO_SWA_WINDOW + 16)
#define ERGO_DSPARK_SWA_WINDOW 32768
#define ERGO_DSPARK_SWA_SLOTS (ERGO_DSPARK_SWA_WINDOW + 16)
#define ERGO_DSPARK_BLOCK 8
#define ERGO_MX_GROWS 32
#define ERGO_MX_MAXR 256       // up to 32 rows x top-8 routes in grouped decode/verify

#define ERGO_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

#define ERGO_PDL_WAIT_ONLY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
} while (0)

#define ERGO_PDL_RELEASE() do { \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

extern "C" __global__ void ergo_kernel_build_id(unsigned long long* out) {
    ERGO_PDL_ENTRY();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = (unsigned long long)KERNEL_BUILD_ID;
    }
}

// ---- Exact scalar decoders (branchless / arithmetic, zero local memory) -----
__device__ __forceinline__ float ergo_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float ergo_e8m0(unsigned e) {
    e &= 0xFFu;
    if (e == 0xFFu) return __int_as_float(0x7FC00000);
    if (e == 0u) return __int_as_float(0x00400000);
    return __int_as_float((int)(e << 23));
}

__device__ __forceinline__ float ergo_e4m3(unsigned c) {
    c &= 0xFFu;
    unsigned s = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
    float v;
    if (e == 15u && m == 7u) v = __int_as_float(0x7FC00000);
    else if (e == 0u) v = (float)m * 0.001953125f;
    else v = __int_as_float((int)(((e + 120u) << 23) | (m << 20)));
    return s ? -v : v;
}

__device__ __forceinline__ float ergo_e2m1(unsigned code) {
    unsigned e = (code >> 1) & 3u, m = code & 1u;
    float v = e ? __int_as_float((int)(((e + 126u) << 23) | (m << 22))) : 0.5f * (float)m;
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float ergo_pow2_scale_e4m3(float amax) {
    const float v = amax * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(v);
    const int e = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ uint8_t ergo_cvt_e4m3(float v, float sc) {
    const float q = fminf(fmaxf(__fdiv_rn(v, sc), -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint8_t ergo_e8m0_of(float pow2) {
    return (uint8_t)((__float_as_uint(pow2) >> 23) & 0xFFu);
}

// ---- Streaming non-allocating global loads (L1 bypass + L2 evict_first) -----
__device__ __forceinline__ unsigned long long ergo_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 ergo_ldw4(const void* p) {
    uint4 r;
    const unsigned long long pol = ergo_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 ergo_ldw2(const void* p) {
    uint2 r;
    const unsigned long long pol = ergo_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t ergo_ldw1(const void* p) {
    uint32_t r;
    const unsigned long long pol = ergo_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t ergo_ldw1_l1(const void* p) {
    uint32_t r;
    const unsigned long long pol = ergo_l2_ef();
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint16_t ergo_relu2_bf16_u16(float x) {
    const float r = (x > 0.0f) ? __fmul_rn(x, x) : 0.0f;
    const __nv_bfloat16 b = __float2bfloat16(r);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint32_t ergo_relu2_bf16x2_u32(float x0, float x1) {
    const float r0 = (x0 > 0.0f) ? __fmul_rn(x0, x0) : 0.0f;
    const float r1 = (x1 > 0.0f) ? __fmul_rn(x1, x1) : 0.0f;
    const __nv_bfloat162 b = __floats2bfloat162_rn(r0, r1);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint4 ergo_lda4(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t ergo_lda1(const void* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}

// ---- Zero-local-memory sin/cos (matches torch.polar up to 1M+ positions) ----
__device__ __forceinline__ void ergo_sincos(float x, float& s, float& c) {
    float r;
    int k;
    if (fabsf(x) < 105615.0f) {
        const float kf = rintf(__fmul_rn(x, __uint_as_float(0x3F22F983u)));
        k = (int)kf;
        r = __fmaf_rn(kf, __uint_as_float(0xBFC90FDAu), x);
        r = __fmaf_rn(kf, __uint_as_float(0xB3A22168u), r);
        r = __fmaf_rn(kf, __uint_as_float(0xA7C234C5u), r);
    } else {
        const double xd = (double)x;
        const double kd = rint(xd * 0.63661977236758138);
        k = (int)(long long)kd;
        double rd = fma(-kd, 1.5707963267948966, xd);
        rd = fma(-kd, 6.123233995736766e-17, rd);
        r = (float)rd;
    }
    const float r2 = __fmul_rn(r, r);
    float pc = __fmaf_rn(r2, __uint_as_float(0x37CBAC00u), __uint_as_float(0xBAB607EDu));
    pc = __fmaf_rn(pc, r2, __uint_as_float(0x3D2AAABBu));
    pc = __fmaf_rn(pc, r2, __uint_as_float(0xBEFFFFFFu));
    pc = __fmaf_rn(pc, r2, 1.0f);
    const float r3 = __fmaf_rn(r2, r, 0.0f);
    float ps = __fmaf_rn(r2, __uint_as_float(0xB94D4153u), __uint_as_float(0x3C0885E4u));
    ps = __fmaf_rn(ps, r2, __uint_as_float(0xBE2AAAA8u));
    ps = __fmaf_rn(ps, r3, r);
    const float sv = (k & 1) ? pc : ps;
    const float cv = (k & 1) ? ps : pc;
    s = (k & 2) ? -sv : sv;
    c = ((k + 1) & 2) ? -cv : cv;
}

__device__ __forceinline__ void ergo_rope_fwd(float& a, float& b, float c, float s) {
    const float re = __fmaf_rn(a, c, -__fmul_rn(b, s));
    const float im = __fmaf_rn(b, c,  __fmul_rn(a, s));
    a = re;
    b = im;
}

// ---- Deterministic warp & 256-thread block reductions -----------------------
__device__ __forceinline__ float ergo_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float ergo_block_sum256(float v) {
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = ergo_warp_sum(v);
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float a = s_w[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) a = __fadd_rn(a, s_w[i]);
        s_w[0] = a;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ void ergo_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void ergo_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
