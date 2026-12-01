// 60_nvfp4.cuh — Native Blackwell `sm_121a` NVFP4 (`W4A4`) OMMA kernels for Gemma 4:
//   - `g4_nvfp4_quant_pack_b`: online BF16/F32 -> E2M1 + UE4M3 activation quant+pack (with `x_gs`
//     and 0x7E finite saturation, zero-padded to 8-row groups for exact batch-invariance).
//   - `g4_nvfp4_gemm_prefill`: 4-stage `cp.async` 128x128 `OMMA.SF.16864` prefill GEMM (2 CTAs/SM,
//     43 KiB smem, token-fastest L2 raster, two-half coalesced F32 smem-transpose epilogue; ~213-253 TF/s).
//   - `g4_nvfp4_gemv_grp_g{1,2,4}`: grouped decode/verify (`rows = 1..=32`, up to 3 projections
//     sharing `Bp/SFB` in ONE launch — Q+K+V or gate+up — 4 warps/tile, streaming L1::no_allocate loads,
//     fixed k-order + fixed cross-warp reduction, 100% batch-invariant and CUDA-Graph capturable).
#pragma once

// Hardware two-f32 -> two-e2m1 byte (low nibble = lo), RNE + satfinite (`sm_121a`).
__device__ __forceinline__ unsigned char g4_cvt_e2m1x2(float lo, float hi) {
    unsigned tmp;
    asm volatile(
        "{\n.reg .b8 byte0, byte1, byte2, byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n}"
        : "=r"(tmp) : "f"(lo), "f"(hi));
    return (unsigned char)(tmp & 0xff);
}

// Fast exact IEEE-754 bit-op UE4M3 encode of |x| rounded UP (sign bit 0), saturated at 0x7E = 448.0.
__device__ __forceinline__ unsigned char g4_e4m3_ceil(float x) {
    if (!(x > 0.f)) return 0x00;
    if (x >= 448.0f) return 0x7E;
    const unsigned u = __float_as_uint(x);
    if (u < 0x3C800000u) { // subnormal < 2^-6 = 0.015625
        const int sm = (int)ceilf(x * 512.0f);
        return (unsigned char)(sm > 8 ? 8 : sm);
    }
    const unsigned code = ((u - 0x3C000000u) + 0x000FFFFFu) >> 20;
    return (unsigned char)(code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ float g4_ue4m3_f(unsigned char s) {
    if (s < 8) return (float)s * 0.001953125f;
    return __uint_as_float(((unsigned)s << 20) + 0x3C000000u);
}

__device__ __forceinline__ unsigned long long g4_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 g4_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = g4_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t g4_ldw1(const void* p) {
    uint32_t v;
    const unsigned long long pol = g4_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void g4_cp16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void g4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void g4_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void g4_mxf4_mma(
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sfa, unsigned sfb,
    float& d0, float& d1, float& d2, float& d3
) {
    const unsigned short z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

// =============================================================================
// 1. Online activation quant + OMMA B-layout pack (BF16 or F32 input)
//    Grid: (K / 64, ceil(M / 8), 1), block: 256 (8 rows x 32 lanes).
//    scale = e4m3_ceil(amax16 * x_gs / 6.0f), codes = rn(x * x_gs / ue4m3(scale)).
//    Rows >= M are zero-filled (exact 0 contributions -> batch-invariant!).
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_nvfp4_quant_pack_b(
    const void* __restrict__ X,
    int K, int M, int x_is_f32,
    uint32_t* __restrict__ Bp,
    uint32_t* __restrict__ SFB,
    float x_gs
) {
    G4_PDL_ENTRY();
    const int ks = blockIdx.x;
    const int q = blockIdx.y;
    const int nks = gridDim.x;
    const int n = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = q * 8 + n;

    __shared__ float sh[8][64];
    if (row < M) {
        if (x_is_f32) {
            const float* xr = reinterpret_cast<const float*>(X) + (size_t)row * K + (size_t)ks * 64;
            #pragma unroll
            for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = xr[lane * 2 + i] * x_gs;
        } else {
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)row * K + (size_t)ks * 64;
            #pragma unroll
            for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = __bfloat162float(xr[lane * 2 + i]) * x_gs;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = g4_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1];
    const uint8_t s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0,
            sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1,
            sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 1] = b1;

    if (t == 0) {
        const uint32_t sfb = (uint32_t)sc[g][0]
            | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16)
            | ((uint32_t)sc[g][3] << 24);
        SFB[((size_t)q * nks + ks) * 8 + g] = sfb;
    }
}

// =============================================================================
// 1b. Fused GeGLU (gelu_tanh(gate) * up) + NVFP4 OMMA B-pack (`down_proj` input!)
//     Eliminates BOTH `g4_geglu_rot` AND `g4_nvfp4_quant_pack_b` AND intermediate `act_bf16`
//     DRAM round-trip! Accepts BF16 (`in_is_f32 == 0`, from `g4_nvfp4_gemm_prefill_bf16`)
//     or F32 (`in_is_f32 == 1`, from decode/verify). 100% batch-invariant & graph-capturable!
//     Grid: (K / 64, ceil(M / 8), 1), block: 256.
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_geglu_nvfp4_quant_pack_b(
    const void* __restrict__ Gate,
    const void* __restrict__ Up,
    int K, int M, int in_is_f32,
    uint32_t* __restrict__ Bp,
    uint32_t* __restrict__ SFB,
    float x_gs
) {
    G4_PDL_ENTRY();
    const int ks = blockIdx.x;
    const int q = blockIdx.y;
    const int nks = gridDim.x;
    const int n = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = q * 8 + n;

    __shared__ float sh[8][64];
    if (row < M) {
        const size_t base = (size_t)row * K + (size_t)ks * 64 + lane * 2;
        if (in_is_f32) {
            const float2 gv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(Gate) + base);
            const float2 uv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(Up) + base);
            sh[n][lane * 2 + 0] = __fmul_rn(g4_gelu_tanh(gv.x), uv.x) * x_gs;
            sh[n][lane * 2 + 1] = __fmul_rn(g4_gelu_tanh(gv.y), uv.y) * x_gs;
        } else {
            const uint32_t gu = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(Gate) + base);
            const uint32_t uu = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(Up) + base);
            const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
            const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu));
            sh[n][lane * 2 + 0] = __fmul_rn(g4_gelu_tanh(gv.x), uv.x) * x_gs;
            sh[n][lane * 2 + 1] = __fmul_rn(g4_gelu_tanh(gv.y), uv.y) * x_gs;
        }
    } else {
        sh[n][lane * 2 + 0] = 0.0f;
        sh[n][lane * 2 + 1] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = g4_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1];
    const uint8_t s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0,
            sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1,
            sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 1] = b1;

    if (t == 0) {
        const uint32_t sfb = (uint32_t)sc[g][0]
            | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16)
            | ((uint32_t)sc[g][3] << 24);
        SFB[((size_t)q * nks + ks) * 8 + g] = sfb;
    }
}

// =============================================================================
// 1c. Fused SiLU (silu(gate) * up) + NVFP4 OMMA B-pack (`DFlash` / `DFlash2` down_proj!)
//     Eliminates `g4_dflash_silu_mul` AND `g4_nvfp4_quant_pack_b` AND `act_bf16` DRAM round-trip!
//     Grid: (K / 64, ceil(M / 8), 1), block: 256.
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_silu_nvfp4_quant_pack_b(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    int K, int M,
    uint32_t* __restrict__ Bp,
    uint32_t* __restrict__ SFB,
    float x_gs
) {
    G4_PDL_ENTRY();
    const int ks = blockIdx.x;
    const int q = blockIdx.y;
    const int nks = gridDim.x;
    const int n = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = q * 8 + n;

    __shared__ float sh[8][64];
    if (row < M) {
        const size_t base = (size_t)row * K + (size_t)ks * 64 + lane * 2;
        const float2 gv = *reinterpret_cast<const float2*>(Gate + base);
        const float2 uv = *reinterpret_cast<const float2*>(Up + base);
        const float s0 = gv.x / (1.0f + __expf(-gv.x));
        const float s1 = gv.y / (1.0f + __expf(-gv.y));
        sh[n][lane * 2 + 0] = __fmul_rn(s0, uv.x) * x_gs;
        sh[n][lane * 2 + 1] = __fmul_rn(s1, uv.y) * x_gs;
    } else {
        sh[n][lane * 2 + 0] = 0.0f;
        sh[n][lane * 2 + 1] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = g4_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1];
    const uint8_t s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0,
            sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1,
            sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 1] = b1;

    if (t == 0) {
        const uint32_t sfb = (uint32_t)sc[g][0]
            | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16)
            | ((uint32_t)sc[g][3] << 24);
        SFB[((size_t)q * nks + ks) * 8 + g] = sfb;
    }
}

// =============================================================================
// 2. Native Blackwell OMMA Prefill GEMM (`rows >= 33`, F32 token-major output)
//    4-stage cp.async, 128x128 CTA tile, 2 CTAs/SM (43,008 B dynamic smem),
//    token-fastest L2 raster (gw = 8), two-half coalesced F32 smem-transpose epilogue.
//    Grid: (ceil(tn / 8) * 8 * tm, 1, 1), block: 256, smem: 43,008 B.
//    Constraints: Mf % 16 == 0, K % 64 == 0, Nt arbitrary (>= 1).
// =============================================================================
#define G4_PF_BM 128
#define G4_PF_BN 128
#define G4_PF_STAGE_A 4096
#define G4_PF_STAGE_B 4096
#define G4_PF_STAGE_SFA 512
#define G4_PF_STAGE_SFB 512
#define G4_PF_STAGE_BYTES (G4_PF_STAGE_A + G4_PF_STAGE_B + G4_PF_STAGE_SFA + G4_PF_STAGE_SFB) // 9216
#define G4_PF_NSTAGES 4
#define G4_PF_SMEM (G4_PF_NSTAGES * G4_PF_STAGE_BYTES) // 36864

template <bool OUT_BF16>
__device__ __forceinline__ void g4_nvfp4_gemm_prefill_body(
    const uint8_t* __restrict__ Wt8,   // Aimg: [(Mf/16)*nks][128] u32
    const uint8_t* __restrict__ SFAw8, // [(Mf/16)*nks][16] u32
    const uint32_t* __restrict__ Bp,   // [(ceil(Nt/8))*nks][64] u32
    const uint32_t* __restrict__ SFBw, // [(ceil(Nt/8))*nks][8] u32 (compact 32B/tile!)
    void* __restrict__ OutVoid,        // token-major [Nt][Mf] f32 or bf16
    int Mf, int Nt, int K,
    float out_scale                    // w_gs / x_gs
) {
    const int tm = (Mf + G4_PF_BM - 1) / G4_PF_BM;
    const int gw = 8;
    const int per_ng = tm * gw;
    const int ng = blockIdx.x / per_ng, rem = blockIdx.x % per_ng;
    const int bm = (rem / gw) * G4_PF_BM;
    const int bn = (ng * gw + rem % gw) * G4_PF_BN;
    if (bn >= Nt) return;

    const uint32_t* Wt = reinterpret_cast<const uint32_t*>(Wt8);
    const uint32_t* SFAw = reinterpret_cast<const uint32_t*>(SFAw8);
    const int nks = K >> 6;
    const int tid = threadIdx.x;
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1; // 4m x 2n warps, 32x64 each

    extern __shared__ uint8_t g4_nv4_smem[];
    uint8_t* smem = g4_nv4_smem;
    auto load_stage = [&](int s, int ks) {
        uint8_t* base = smem + s * G4_PF_STAGE_BYTES;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            if (idx >= 576) break;
            if (idx < 256) {
                const int sl = idx >> 5, ch = idx & 31;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + sl * 512 + ch * 16;
                if (mt * 16 < Mf)
                    g4_cp16(dst, Wt + ((size_t)mt * nks + ks) * 128 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 512) {
                const int j = idx - 256, q = j >> 4, ch = j & 15;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + G4_PF_STAGE_A + q * 256 + ch * 16;
                if (qg * 8 < Nt)
                    g4_cp16(dst, Bp + ((size_t)qg * nks + ks) * 64 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 544) {
                const int j = idx - 512, sl = j >> 2, ch = j & 3;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + G4_PF_STAGE_A + G4_PF_STAGE_B + sl * 64 + ch * 16;
                if (mt * 16 < Mf)
                    g4_cp16(dst, SFAw + ((size_t)mt * nks + ks) * 16 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const int j = idx - 544, q = j >> 1, ch = j & 1;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + G4_PF_STAGE_A + G4_PF_STAGE_B + G4_PF_STAGE_SFA + q * 32 + ch * 16;
                if (qg * 8 < Nt)
                    g4_cp16(dst, SFBw + ((size_t)qg * nks + ks) * 8 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        g4_cp_commit();
    };

    load_stage(0, 0);
    if (nks > 1) load_stage(1, 1);
    if (nks > 2) load_stage(2, 2);

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    for (int kt = 0; kt < nks; ++kt) {
        const int s = kt % G4_PF_NSTAGES;
        const int committed = (kt + 3 < nks) ? (kt + 3) : nks;
        const int need = committed - kt - 1;
        if (need <= 0) g4_cp_wait<0>();
        else if (need == 1) g4_cp_wait<1>();
        else g4_cp_wait<2>();
        __syncthreads();
        if (kt + 3 < nks) load_stage((kt + 3) % G4_PF_NSTAGES, kt + 3);

        const uint8_t* st = smem + s * G4_PF_STAGE_BYTES;
        const uint32_t* sfa_s = reinterpret_cast<const uint32_t*>(st + G4_PF_STAGE_A + G4_PF_STAGE_B);
        const uint32_t* sfb_s = reinterpret_cast<const uint32_t*>(st + G4_PF_STAGE_A + G4_PF_STAGE_B + G4_PF_STAGE_SFA);

        uint32_t a[2][4], b[8][2], sfa[2], sfb[8];
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const uint4* p = reinterpret_cast<const uint4*>(st + ((wm * 2 + ma) * 128 + lane * 4) * 4);
            a[ma][0] = p->x; a[ma][1] = p->y; a[ma][2] = p->z; a[ma][3] = p->w;
        }
        #pragma unroll
        for (int na = 0; na < 8; ++na) {
            const uint2* p = reinterpret_cast<const uint2*>(st + G4_PF_STAGE_A + ((wn * 8 + na) * 32 + lane) * 8);
            b[na][0] = p->x; b[na][1] = p->y;
        }
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            sfa[ma] = (t <= 1) ? sfa_s[(wm * 2 + ma) * 16 + g * 2 + t] : 0u;
        #pragma unroll
        for (int na = 0; na < 8; ++na)
            sfb[na] = (t == 0) ? sfb_s[(wn * 8 + na) * 8 + g] : 0u;
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            #pragma unroll
            for (int na = 0; na < 8; ++na)
                g4_mxf4_mma(a[ma][0], a[ma][1], a[ma][2], a[ma][3],
                            b[na][0], b[na][1], sfa[ma], sfb[na],
                            acc[ma][na][0], acc[ma][na][1], acc[ma][na][2], acc[ma][na][3]);
    }

    if constexpr (OUT_BF16) {
        // Single-pass coalesced BF16 smem-transpose epilogue (aliases dead stages):
        // [128 tok][136 feat] bf16 = 34,816 B <= 43,008 B (1 syncthreads, 2x less DRAM write!)
        __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(OutVoid);
        __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int TSTRIDE = 136;
        __syncthreads();
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            #pragma unroll
            for (int na = 0; na < 8; ++na) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                    const int tl = wn * 64 + na * 8 + 2 * t + (c & 1); // 0..127
                    tile[tl * TSTRIDE + fl] = __float2bfloat16_rn(acc[ma][na][c] * out_scale);
                }
            }
        }
        __syncthreads();
        // 128 rows * 16 uint4 chunks (8 bf16 = 16 B) = 2048 chunks -> 8 chunks per thread
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 256;
            const int tl = idx >> 4;
            const int f8 = (idx & 15) * 8;
            const int tok = bn + tl;
            const int feat = bm + f8;
            if (tok >= Nt) continue;
            if (feat + 7 < Mf) {
                *reinterpret_cast<uint4*>(Out + (size_t)tok * Mf + feat) =
                    *reinterpret_cast<const uint4*>(tile + tl * TSTRIDE + f8);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (feat + e < Mf) Out[(size_t)tok * Mf + feat + e] = tile[tl * TSTRIDE + f8 + e];
                }
            }
        }
    } else {
        // Two-half coalesced F32 smem-transpose epilogue (aliases dead stages):
        // [64 tok][136 feat] f32 = 34,816 B <= 43,008 B (ZERO extra smem, 2 CTAs/SM!).
        float* Out = reinterpret_cast<float*>(OutVoid);
        float* tile = reinterpret_cast<float*>(smem);
        constexpr int TSTRIDE = 136;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (wn == half) {
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    #pragma unroll
                    for (int na = 0; na < 8; ++na) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                            const int tl = na * 8 + 2 * t + (c & 1); // 0..63
                            tile[tl * TSTRIDE + fl] = acc[ma][na][c] * out_scale;
                        }
                    }
                }
            }
            __syncthreads();
            // 64 rows * 32 float4 chunks = 2048 chunks -> 8 chunks per thread (16-B coalesced stores)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 256;
                const int tl = idx >> 5;
                const int f4 = (idx & 31) * 4;
                const int tok = bn + half * 64 + tl;
                const int feat = bm + f4;
                if (tok >= Nt) continue;
                if (feat + 3 < Mf) {
                    *reinterpret_cast<float4*>(Out + (size_t)tok * Mf + feat) =
                        *reinterpret_cast<const float4*>(tile + tl * TSTRIDE + f4);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (feat + e < Mf) Out[(size_t)tok * Mf + feat + e] = tile[tl * TSTRIDE + f4 + e];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) g4_nvfp4_gemm_prefill(
    const uint8_t* __restrict__ Wt8,
    const uint8_t* __restrict__ SFAw8,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw,
    float* __restrict__ Out,
    int Mf, int Nt, int K,
    float out_scale
) {
    G4_PDL_ENTRY();
    g4_nvfp4_gemm_prefill_body<false>(Wt8, SFAw8, Bp, SFBw, Out, Mf, Nt, K, out_scale);
}

extern "C" __global__ void __launch_bounds__(256, 2) g4_nvfp4_gemm_prefill_bf16(
    const uint8_t* __restrict__ Wt8,
    const uint8_t* __restrict__ SFAw8,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw,
    __nv_bfloat16* __restrict__ Out,
    int Mf, int Nt, int K,
    float out_scale
) {
    G4_PDL_ENTRY();
    g4_nvfp4_gemm_prefill_body<true>(Wt8, SFAw8, Bp, SFBw, Out, Mf, Nt, K, out_scale);
}

// =============================================================================
// 3. Grouped Decode / Verify OMMA GEMV (`rows = 1..=32`, up to 3 matrices sharing Bp/SFB)
//    4 warps (128 threads) per 16-row output tile -> saturates all 48 GB10 SMs even on small
//    projections (`k_proj` grouped with `q_proj`, `gate` grouped with `up`).
//    Fixed k-order (`ks = warp; ks < nks; ks += 4`), fixed cross-warp sum, zero atomics ->
//    100% batch-invariant (`decode == verify col 0`) and 100% CUDA-Graph capturable!
// =============================================================================
struct G4Nvfp4GroupArgs {
    const uint8_t* aimg[3];
    const uint8_t* sfa[3];
    float* out[3];
    float out_scale[3];
    int n_out[3];
    int tile_off[4]; // prefix sums of `n_out[m] / 16`; `tile_off[nt]` = total gridDim.x
    int nks;
    int rows;
    int nt;          // 1, 2, or 3
    int _pad;
};

template <int NG>
__device__ __forceinline__ void g4_nvfp4_gemv_grp_body(
    const G4Nvfp4GroupArgs& a,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw
) {
    const int gid_tile = blockIdx.x;
    if (gid_tile >= a.tile_off[a.nt]) return;

    // Select member m in {0, 1, 2} without dynamic array indexing into __grid_constant__ struct
    const int m = (gid_tile < a.tile_off[1]) ? 0 : ((a.nt > 2 && gid_tile >= a.tile_off[2]) ? 2 : 1);
    const int mt = gid_tile - ((m == 0) ? 0 : ((m == 1) ? a.tile_off[1] : a.tile_off[2]));
    const uint8_t* Wt8 = (m == 0) ? a.aimg[0] : ((m == 1) ? a.aimg[1] : a.aimg[2]);
    const uint8_t* SFA8 = (m == 0) ? a.sfa[0] : ((m == 1) ? a.sfa[1] : a.sfa[2]);
    float* Out = (m == 0) ? a.out[0] : ((m == 1) ? a.out[1] : a.out[2]);
    const float out_scale = (m == 0) ? a.out_scale[0] : ((m == 1) ? a.out_scale[1] : a.out_scale[2]);
    const int Mf = (m == 0) ? a.n_out[0] : ((m == 1) ? a.n_out[1] : a.n_out[2]);
    const int nks = a.nks;
    const int rows = a.rows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    float acc[NG][4];
    #pragma unroll
    for (int q = 0; q < NG; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;

    const uint32_t* wt = reinterpret_cast<const uint32_t*>(Wt8) + (size_t)mt * nks * 128;
    const uint32_t* sfa_base = reinterpret_cast<const uint32_t*>(SFA8) + (size_t)mt * nks * 16;

    // Software-pipeline 1 step ahead (prefetches ks+4 weight + scale while current OMMA executes).
    if (warp < nks) {
        uint4 av = g4_ldw4(wt + (size_t)warp * 128 + lane * 4);
        uint32_t sfa = (t <= 1) ? g4_ldw1(sfa_base + (size_t)warp * 16 + g * 2 + t) : 0u;
        for (int ks = warp; ks < nks; ks += 4) {
            const int nks_i = ks + 4;
            uint4 nav;
            uint32_t nsfa = 0u;
            if (nks_i < nks) {
                nav = g4_ldw4(wt + (size_t)nks_i * 128 + lane * 4);
                nsfa = (t <= 1) ? g4_ldw1(sfa_base + (size_t)nks_i * 16 + g * 2 + t) : 0u;
            }
            #pragma unroll
            for (int q = 0; q < NG; ++q) {
                const uint2 bv = __ldg(reinterpret_cast<const uint2*>(Bp + (((size_t)q * nks + ks) * 32 + lane) * 2));
                const uint32_t sfb = (t == 0) ? __ldg(SFBw + ((size_t)q * nks + ks) * 8 + g) : 0u;
                g4_mxf4_mma(av.x, av.y, av.z, av.w, bv.x, bv.y, sfa, sfb,
                            acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
            av = nav;
            sfa = nsfa;
        }
    }

    // Fixed-order cross-warp reduction (4 warps x 32 lanes x NG*4 slots)
    __shared__ float sh[NG * 4][4][32];
    #pragma unroll
    for (int q = 0; q < NG; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sh[q * 4 + i][warp][lane] = acc[q][i];
    __syncthreads();

    // 128 threads cover 4 slots in parallel (each warp takes 1 slot at a time across NG passes)
    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        const int i = warp; // 0..3
        const int tok = q * 8 + 2 * t + (i & 1);
        const int feat = mt * 16 + g + ((i >= 2) ? 8 : 0);
        if (tok < rows && feat < Mf) {
            const int slot = q * 4 + i;
            float v = sh[slot][0][lane];
            v += sh[slot][1][lane];
            v += sh[slot][2][lane];
            v += sh[slot][3][lane];
            Out[(size_t)tok * Mf + feat] = v * out_scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_nvfp4_gemv_grp_g1(
    const __grid_constant__ G4Nvfp4GroupArgs a,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw
) {
    G4_PDL_ENTRY();
    g4_nvfp4_gemv_grp_body<1>(a, Bp, SFBw);
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_nvfp4_gemv_grp_g2(
    const __grid_constant__ G4Nvfp4GroupArgs a,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw
) {
    G4_PDL_ENTRY();
    g4_nvfp4_gemv_grp_body<2>(a, Bp, SFBw);
}

extern "C" __global__ void __launch_bounds__(128, 4) g4_nvfp4_gemv_grp_g4(
    const __grid_constant__ G4Nvfp4GroupArgs a,
    const uint32_t* __restrict__ Bp,
    const uint32_t* __restrict__ SFBw
) {
    G4_PDL_ENTRY();
    g4_nvfp4_gemv_grp_body<4>(a, Bp, SFBw);
}

// =============================================================================
// 4. Batch-Invariant BF16 Decode / Verify Tensor-Core GEMM (`rows = 1..=32`, K % 16 == 0)
//    Used for BF16 `lm_head` (both RedHatAI & NVIDIA) and BF16 `self_attn` (NVIDIA ModelOpt)
//    so decode (N=1) and speculative verify (N=8/16/32) are 100% BIT-IDENTICAL and 100%
//    pure-PTX CUDA-Graph capturable (zero cuBLAS algo variance between N=1 and N=16!).
// =============================================================================
__device__ __forceinline__ void g4_bf16_mma_m16n8k16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t g4_load_x_bf16x2(
    const void* __restrict__ X, int tok, int rows, int K, int k_col, int x_is_f32
) {
    if (tok >= rows) return 0u;
    if (x_is_f32) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(
            reinterpret_cast<const float*>(X) + (size_t)tok * K + k_col));
        const __nv_bfloat162 b = __float22bfloat162_rn(v);
        return *reinterpret_cast<const uint32_t*>(&b);
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)tok * K + k_col));
    }
}

template <int NG>
__device__ __forceinline__ void g4_bf16_gemm_dec_body(
    const void* __restrict__ X,
    const __nv_bfloat16* __restrict__ W, // [N][K] bf16
    float* __restrict__ Out,             // [rows][N] f32
    int rows, int N, int K, int x_is_f32
) {
    const int mt = blockIdx.x;
    const int r_base = mt * 16;
    if (r_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    float acc[NG][4];
    #pragma unroll
    for (int q = 0; q < NG; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;

    // Shared memory union: warp-private bank-conflict-free 16x32 BF16 staging (stride 40 = 20 banks ->
    // 0 bank conflicts across g=0..7) during the K-loop, then reused for cross-warp reduction epilogue.
    __shared__ union {
        __nv_bfloat16 w_sm[4][16][40];
        float sh[NG * 4][4][32];
    } sm;

    const __nv_bfloat16* w0_base = W + (size_t)(v0 ? r0 : 0) * K;
    const __nv_bfloat16* w1_base = W + (size_t)(v1 ? r1 : 0) * K;

    if ((K & 31) == 0) {
        // Fast 64-byte coalesced path with 1-step software pipelining: prefetches ks+4 while running
        // the current 2 x NG MMAs so LPDDR5X latency is hidden (100% bit-identical ascending ks order).
        const int nks32 = K >> 5;
        const int lc = t * 8; // 0, 8, 16, 24 BF16 (16 B aligned)
        if (warp < nks32) {
            uint4 cur_lo = v0 ? g4_ldw4(w0_base + (size_t)warp * 32 + lc) : make_uint4(0u, 0u, 0u, 0u);
            uint4 cur_hi = v1 ? g4_ldw4(w1_base + (size_t)warp * 32 + lc) : make_uint4(0u, 0u, 0u, 0u);
            for (int ks = warp; ks < nks32; ks += 4) {
                const int k_base = ks * 32;
                *reinterpret_cast<uint4*>(&sm.w_sm[warp][g    ][lc]) = cur_lo;
                *reinterpret_cast<uint4*>(&sm.w_sm[warp][g + 8][lc]) = cur_hi;
                const int nks_i = ks + 4;
                if (nks_i < nks32) {
                    cur_lo = v0 ? g4_ldw4(w0_base + (size_t)nks_i * 32 + lc) : make_uint4(0u, 0u, 0u, 0u);
                    cur_hi = v1 ? g4_ldw4(w1_base + (size_t)nks_i * 32 + lc) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_sub = sub * 16;
                    const int k0 = k_base + k_sub + 2 * t;
                    const int k1 = k0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.w_sm[warp][g    ][k_sub + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.w_sm[warp][g + 8][k_sub + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.w_sm[warp][g    ][k_sub + 8 + 2 * t]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.w_sm[warp][g + 8][k_sub + 8 + 2 * t]);
                    #pragma unroll
                    for (int q = 0; q < NG; ++q) {
                        const int tok = q * 8 + g;
                        const uint32_t b0 = g4_load_x_bf16x2(X, tok, rows, K, k0, x_is_f32);
                        const uint32_t b1 = g4_load_x_bf16x2(X, tok, rows, K, k1, x_is_f32);
                        g4_bf16_mma_m16n8k16(a0, a1, a2, a3, b0, b1,
                                             acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
                    }
                }
                __syncwarp();
            }
        }
    } else {
        const int nks = K >> 4; // K / 16
        for (int ks = warp; ks < nks; ks += 4) {
            const int k0 = ks * 16 + 2 * t;
            const int k1 = k0 + 8;
            const uint32_t a0 = v0 ? g4_ldw1(w0_base + k0) : 0u;
            const uint32_t a1 = v1 ? g4_ldw1(w1_base + k0) : 0u;
            const uint32_t a2 = v0 ? g4_ldw1(w0_base + k1) : 0u;
            const uint32_t a3 = v1 ? g4_ldw1(w1_base + k1) : 0u;
            #pragma unroll
            for (int q = 0; q < NG; ++q) {
                const int tok = q * 8 + g;
                const uint32_t b0 = g4_load_x_bf16x2(X, tok, rows, K, k0, x_is_f32);
                const uint32_t b1 = g4_load_x_bf16x2(X, tok, rows, K, k1, x_is_f32);
                g4_bf16_mma_m16n8k16(a0, a1, a2, a3, b0, b1,
                                     acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int q = 0; q < NG; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sm.sh[q * 4 + i][warp][lane] = acc[q][i];
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < NG; ++q) {
        const int i = warp;
        const int tok = q * 8 + 2 * t + (i & 1);
        const int feat = r_base + g + ((i >= 2) ? 8 : 0);
        if (tok < rows && feat < N) {
            const int slot = q * 4 + i;
            float v = sm.sh[slot][0][lane];
            v += sm.sh[slot][1][lane];
            v += sm.sh[slot][2][lane];
            v += sm.sh[slot][3][lane];
            Out[(size_t)tok * N + feat] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_bf16_gemm_dec_g1(
    const void* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf16_gemm_dec_body<1>(X, W, Out, rows, N, K, x_is_f32);
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_bf16_gemm_dec_g2(
    const void* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf16_gemm_dec_body<2>(X, W, Out, rows, N, K, x_is_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) g4_bf16_gemm_dec_g4(
    const void* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf16_gemm_dec_body<4>(X, W, Out, rows, N, K, x_is_f32);
}
