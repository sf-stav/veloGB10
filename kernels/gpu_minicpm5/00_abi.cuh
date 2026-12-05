// =============================================================================
// kernels/gpu_minicpm5/00_abi.cuh — MiniCPM5 kernel ABI, PDL macros, zero-stack
// math/FP8/NVFP4 helpers, deterministic warp reductions, and Dyn-EP tile structs.
// =============================================================================
#pragma once

#define MC5_ABI_VERSION      1u
#define MC5_HEAD_DIM         128
#define MC5_MAX_LANES        32
#define MC5_MAX_VERIFY       64     // Supports 32xB=2, 16xB=4, 8xB=8, 4xB=16, 1xB=16
#define MC5_MAX_EXPERTS      160
#define MC5_TOPK             16
#define MC5_MAX_ROUTES       (MC5_MAX_VERIFY * MC5_TOPK) // 1024 routes in decode/verify
#define MC5_DWARP_RING_CAP   4096   // Per-lane DWarp ctx ring (power of 2)
#define MC5_DWARP_MAX_BLOCK  16
#define MC5_TOP_S            64     // Radix Top-64 shortlist for both target & DWarp

#define MC5_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

extern "C" __global__ void mc5_kernel_build_id(unsigned long long* out) {
    MC5_PDL_ENTRY();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = (unsigned long long)KERNEL_BUILD_ID;
    }
}

// ---- Exact scalar & warp helpers (zero local memory) ------------------------
__device__ __forceinline__ float mc5_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float mc5_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-x)));
}

__device__ __forceinline__ float mc5_silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, __expf(-x)));
}

__device__ __forceinline__ float mc5_silu_mul(float g, float u) {
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, __expf(-g))), u);
}

__device__ __forceinline__ float mc5_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float mc5_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float mc5_sum64(float v) {
    __shared__ float s2[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = mc5_warp_sum(v);
    if (lane == 0) s2[warp] = v;
    __syncthreads();
    return __fadd_rn(s2[0], s2[1]);
}

__device__ __forceinline__ float mc5_max64(float v) {
    __shared__ float s2[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = mc5_warp_max(v);
    if (lane == 0) s2[warp] = v;
    __syncthreads();
    return fmaxf(s2[0], s2[1]);
}

// ---- Streaming non-allocating global loads (L1 bypass + L2 evict_first) -----
__device__ __forceinline__ unsigned long long mc5_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 mc5_ldw4(const void* p) {
    uint4 r;
    const unsigned long long pol = mc5_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 mc5_ldw2(const void* p) {
    uint2 r;
    const unsigned long long pol = mc5_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t mc5_ldw1(const void* p) {
    uint32_t r;
    const unsigned long long pol = mc5_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t mc5_ldw1_l1(const void* p) {
    uint32_t r;
    const unsigned long long pol = mc5_l2_ef();
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ void mc5_st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}

__device__ __forceinline__ float mc5_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// ---- Blackwell sm_121a hardware FP8 E4M3x2 -> F16x2 & NVFP4 E2M1x2 -> F16x2 -
__device__ __forceinline__ uint32_t mc5_e4m3x2_to_f16x2(uint16_t pair) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ uint32_t mc5_e2m1x2_to_f16x2(uint16_t nib_pair) {
    uint32_t out;
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out) : "h"(nib_pair));
    return out;
}

__device__ __forceinline__ float mc5_e4m3_f32(unsigned c) {
    c &= 0xFFu;
    unsigned s = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
    float v;
    if (e == 15u && m == 7u) v = __int_as_float(0x7FC00000);
    else if (e == 0u) v = (float)m * 0.001953125f;
    else v = __int_as_float((int)(((e + 120u) << 23) | (m << 20)));
    return s ? -v : v;
}

// ---- Zero-local-memory sin/cos (matches exact RoPE up to 512K+ positions) ---
__device__ __forceinline__ void mc5_sincos(float x, float& s, float& c) {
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
    pc = __fmaf_rn(r2, pc, __uint_as_float(0x3D2AAA7Eu));
    pc = __fmaf_rn(r2, pc, __uint_as_float(0xBF000000u));
    pc = __fmaf_rn(r2, pc, 1.0f);

    float ps = __fmaf_rn(r2, __uint_as_float(0xB94C8000u), __uint_as_float(0x3C088666u));
    ps = __fmaf_rn(r2, ps, __uint_as_float(0xBE2AAAA4u));
    ps = __fmaf_rn(r2, __fmul_rn(ps, r), r);

    const int q = k & 3;
    if (q == 0)      { s = ps;  c = pc;  }
    else if (q == 1) { s = pc;  c = -ps; }
    else if (q == 2) { s = -ps; c = -pc; }
    else             { s = -pc; c = ps;  }
}

// NeoX half-split RoPE on (x_lo = x[i], x_hi = x[i + 64])
__device__ __forceinline__ void mc5_neox_rope(float& x_lo, float& x_hi, float c, float s) {
    const float y_lo = __fsub_rn(__fmul_rn(x_lo, c), __fmul_rn(x_hi, s));
    const float y_hi = __fmaf_rn(x_hi, c, __fmul_rn(x_lo, s));
    x_lo = y_lo;
    x_hi = y_hi;
}

// ---- Tensor Core MMA primitives ---------------------------------------------
__device__ __forceinline__ void mc5_mma_bf16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mc5_mma_f16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mc5_mma_fp8(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- GPU-Resident Dyn-EP / Grouped MoE Tile Plan ABI ------------------------
// Mirrors `Mc5MoeTile` in `src/minicpm5/gpu/mod.rs` (16 bytes, 16-byte aligned).
struct alignas(16) Mc5MoeTile {
    int32_t expert_id;   // Global expert id [0..160) (or local slot for sharded EP)
    int32_t tok_off;     // Offset into `sorted_routes[]`
    int32_t tok_cnt;     // Number of routed tokens in this tile (1..16 decode, 1..64 prefill)
    int32_t blk_mask;    // Bitmask of active 128-row output blocks (0xF = all 4 blocks = 512)
};

// Packed Top-64 shortlist candidate (8 bytes, mirrors `Mc5TopCand` in Rust).
struct alignas(8) Mc5TopCand {
    float    val;
    uint32_t id;
};
