// gpu_inkling2/01_k1_common.cuh — K1 device helpers (prefix ika_). Section of gpu_inkling2.cu.
//
// Reduction contract (batch invariance, AGENTS §2.4): every reduction below has a FIXED order that
// depends only on the row length / thread geometry, never on how many rows a call carries. A row is
// always reduced by the same threads in the same order, so row 0 of an M-row call is bit-identical to
// the M = 1 call.
#pragma once

__device__ __forceinline__ float ika_b2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t ika_f2b(float v) {
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    return *reinterpret_cast<uint16_t*>(&h);
}
__device__ __forceinline__ float ika_sig(float v) { return 1.0f / (1.0f + __expf(-v)); }

// Streamed-once 16-B / 8-B load (weights): L1 bypass + L2 evict_first (sm_121a LDG.E.NA.CONSTANT).
__device__ __forceinline__ unsigned long long ika_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ika_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = ika_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 ika_ldw2(const void* p) {
    uint2 v;
    const unsigned long long pol = ika_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 ika_lda4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ uint32_t ika_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ika_cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(ika_smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0));
}

// E4M3 PTX encode/decode (sm_121a): low byte = first element, high byte = second element.
__device__ __forceinline__ uint16_t ika_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ uint32_t ika_e4m3x2_to_f16x2(uint16_t q) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(q));
    return out;
}
__device__ __forceinline__ uint32_t ika_bf16x2_to_f16x2(uint32_t b2) {
    const float f0 = fminf(fmaxf(ika_b2f((uint16_t)(b2 & 0xFFFFu)), -65504.f), 65504.f);
    const float f1 = fminf(fmaxf(ika_b2f((uint16_t)(b2 >> 16)), -65504.f), 65504.f);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void ika_mma_h(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Warp all-reduce sum / max, xor butterfly: every lane ends with the same value (fixed order).
__device__ __forceinline__ float ika_wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float ika_wmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block sum of NV values per thread (blockDim.x = 32 * NW): per-warp xor tree, then warp partials
// summed in ascending warp order by every thread. `red` = shared [NW][NV]. Result in v[].
template <int NV, int NW>
__device__ __forceinline__ void ika_bsum(float (&v)[NV], float* red) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = ika_wsum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) red[warp * NV + i] = v[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) s += red[w * NV + i];
        v[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ void ika_mma_bf(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Same sums as ika_bsum (per-warp xor tree, warp partials in ascending warp order), but the cross-warp pass is
// done ONCE per value (thread i sums value i) instead of redundantly by every thread: NV x NW shared loads per
// thread was the whole cost of a 30-value block reduction. `red` = shared [NW][NV], `tot` = shared [NV].
template <int NV, int NW>
__device__ __forceinline__ void ika_bsum_tot(float (&v)[NV], float* red, float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = ika_wsum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) red[warp * NV + i] = v[i];
    }
    __syncthreads();
    if (threadIdx.x < NV) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) s += red[w * NV + threadIdx.x];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}
