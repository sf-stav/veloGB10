// 00_abi.cuh — Gemma 4 kernel ABI, PDL helpers, zero-stack sincos, exact .rn Hadamard-128.
#pragma once

#define G4_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); \
                            asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#define G4_PDL_WAIT_ONLY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define G4_PDL_RELEASE() do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)

extern "C" __global__ void g4_kernel_build_id(unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = (unsigned long long)KERNEL_BUILD_ID;
}

// Exact .rn orthonormal Walsh-Hadamard-128 (bit-identical to d41x_had128 so fused normrot /
// geglu_rot producers feed d41x_dd with pre = 1!).
__device__ __forceinline__ void g4_had128(float v[4], int lane) {
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int len = 1 << s;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & len) == 0) {
                const float a = v[r], b = v[r + len];
                v[r] = __fadd_rn(a, b);
                v[r + len] = __fsub_rn(a, b);
            }
        }
    }
    #pragma unroll
    for (int s = 2; s < 7; ++s) {
        const unsigned mask = 1u << (s - 2);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float t = __shfl_xor_sync(0xFFFFFFFFu, v[r], mask);
            v[r] = (lane & mask) ? __fsub_rn(t, v[r]) : __fadd_rn(v[r], t);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(v[r], 0.08838834764831845f);
}

__device__ __forceinline__ void g4_prep4(float v[4], const float s[4], int lane) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(v[r], s[r]);
    g4_had128(v, lane);
}

// Zero-local-memory sin/cos (matches d41_sincos, no Payne-Hanek stack spill).
__device__ __forceinline__ void g4_sincos(float x, float& s, float& c) {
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

__device__ __forceinline__ float g4_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float g4_block_sum256(float v) {
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = g4_warp_sum(v);
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        // Fixed ascending reduction across the 8 warps for strict determinism
        float a = s_w[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) a = __fadd_rn(a, s_w[i]);
        s_w[0] = a;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ float g4_gelu_tanh(float x) {
    // exact gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float x3 = __fmul_rn(__fmul_rn(x, x), x);
    const float inner = __fmul_rn(0.7978845608028654f, __fmaf_rn(0.044715f, x3, x));
    return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, tanhf(inner)));
}
