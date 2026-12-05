#pragma once
// gpu_kimi31/10_exl3_mcg_mul1.cuh — EXL3 Trellis GEMV/GEMM & Latent MoE kernels for Kimi-K3.1-Pro.
//
// Supports BOTH EXL3 codebooks seamlessly via `cb` parameter:
//   - cb = 1: MCG  (0xCBAC1FED, wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC: K2 experts + K6/K8 core)
//   - cb = 2: MUL1 (0x83DCD12D, bullix/kimi-k3.1-pro-exl3-1.0bpw: K1 experts + K5/K6 core)
// Also includes BF16 dense GEMV/GEMM (retained BF16 layers / original view / indexer / L0 dense)
// and MXFP4 (E2M1 + UE8M0 group-32) routed MoE fallback (for pruned75 / stock MXFP4 smoke tests).

#define K31X_MCG  0xCBAC1FEDu
#define K31X_MUL1 0x83DCD12Du

// Exact MCG (cb=1) and MUL1 (cb=2) codeword decoders matching ExLlamaV3 codebook.cuh::decode_3inst.
template <int CB>
__device__ __forceinline__ uint16_t k31x_dq_val(unsigned idx) {
    if constexpr (CB == 1) {
        unsigned x = idx * K31X_MCG;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
        const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFFu));
        const __half hi = __ushort_as_half((unsigned short)(x >> 16));
        return (uint16_t)__half_as_ushort(__hadd(lo, hi));
    } else {
        const unsigned sum = __dp4a(idx * K31X_MUL1, 0x01010101u, 0x00006400u);
        const __half h = __ushort_as_half((unsigned short)sum);
        return (uint16_t)__half_as_ushort(
            __hfma(h, __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
    }
}

__device__ __forceinline__ unsigned k31x_dq_idx(unsigned lo, unsigned hi, int sf) {
    return __funnelshift_r(lo, hi, (unsigned)sf) & 0xFFFFu;
}

// Orthonormal Walsh-Hadamard transform over 128 floats, 4 per lane (matches d41x_had128 bit-for-bit).
__device__ __forceinline__ void k31x_had128(float v[4], int lane) {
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
            v[r] = (lane & mask) ? __fsub_rn(t, v[r]) : __fadd_rn(t, v[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(v[r], 0.08838834764831845f);
}

// EXL3 input Hadamard-128 prep: out_f16[row, k] = fp16(H128(x_bf16[row, :] * suh_f16[:]))
// grid: (K / 128, M), block: 32 (1 warp per 128-element block)
extern "C" __global__ __launch_bounds__(32) void k31_exl3_prep_h128(
        const __nv_bfloat16* __restrict__ x,
        const __half* __restrict__ suh,
        __half* __restrict__ out,
        int M, int K) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __nv_bfloat16* xr = x + (size_t)row * K + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        v[r] = __fmul_rn(__bfloat162float(xr[r]), __half2float(suh[base + r]));
    }
    k31x_had128(v, lane);
    __half* yr = out + (size_t)row * K + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) yr[r] = __float2half_rn(v[r]);
}

// EXL3 output Hadamard-128 + svh post (with grid split-K plane reduction):
//   out_bf16[row, n] = bf16(H128(sum_{g=0..g_splits-1} y_raw[g, row, :]) * svh_f16[:])
// grid: (N / 128, M), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_post_h128(
        const float* __restrict__ y_raw,
        const __half* __restrict__ svh,
        __nv_bfloat16* __restrict__ out,
        int M, int N, int g_splits) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const size_t plane_stride = (size_t)M * N;
    const size_t off = (size_t)row * N + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = y_raw[off + r];
    for (int g = 1; g < g_splits; ++g) {
        const float* yg = y_raw + (size_t)g * plane_stride + off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = __fadd_rn(v[r], yg[r]);
    }
    k31x_had128(v, lane);
    __nv_bfloat16* dst = out + off;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = __float2bfloat16_rn(__fmul_rn(v[r], __half2float(svh[base + r])));
    }
}

struct K31xSlots { int i0[8]; int i1[8]; int sf[8]; };

template <int KA>
__device__ __forceinline__ void k31x_slots(int lane, K31xSlots& S) {
    constexpr int WR = 8 * KA;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = 2 * (lane & 3) + (s & 1) + 8 * (s >> 1);
            const int c = 8 * h + (lane >> 2);
            const int l = 8 * ((c >> 1) & 3) + ((r & 7) >> 1);
            const int t = 8 * l + (r & 1) + 2 * ((r >> 3) & 1) + 4 * (c >> 3) + 32 * (c & 1);
            const int b1 = (t + 257) * KA;
            const int i0 = (b1 - 16) >> 5;
            const int i1 = (b1 - 1) >> 5;
            S.i0[h * 4 + s] = i0 % WR;
            S.i1[h * 4 + s] = i1 % WR;
            S.sf[h * 4 + s] = ((i1 + 1) << 5) - b1;
        }
    }
}

// Split-K (KS=4 warps per 16-col tile, block=128) EXL3 HMMA tile kernel helper with U=2 K-unroll
// and grid-level split-K (`g_idx` in `0..g_splits`).
//   - Dense: grid = (N/16, (M+15)/16, g_splits), block = 128 (4 split-K warps/CTA, 4 KB smem)
//   - MoE:   grid = (N/16, total_pairs, 1 or 2), block = 128 (4 split-K warps/CTA, 4 KB smem)
template <int KA, int CB>
__device__ __forceinline__ void k31x_gemm_tile16_sk(
        const uint32_t* __restrict__ trellis_u32, // [kb, nb, 8*KA] u32
        const __half* __restrict__ A,             // [M, K] fp16 (pre-suh+H128)
        float* __restrict__ C,                    // [g_splits, M, N] f32  (pre-H128+svh)
        float* __restrict__ s_red,                // shared scratch [4 * 8 * 32]
        int M, int N, int K, int m0, int n_tile, int g_idx, int g_splits) {
    const int kslot = threadIdx.x >> 5;       // 0..3
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    const int g_chunk = (nkb + g_splits - 1) / g_splits;
    const int g0 = g_idx * g_chunk;
    const int g1 = (g0 + g_chunk < nkb) ? (g0 + g_chunk) : nkb;
    const int g_len = (g1 > g0) ? (g1 - g0) : 0;

    const int w_chunk = (g_len + 3) >> 2;
    const int k0 = g0 + kslot * w_chunk;
    const int k1 = (k0 + w_chunk < g1) ? (k0 + w_chunk) : g1;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const bool ok0 = (r0 < M);
    const bool ok1 = (r1 < M);

    if (n_tile < nb && k0 < k1) {
        K31xSlots S;
        k31x_slots<KA>(lane, S);

        const uint32_t* ring = trellis_u32 + ((size_t)k0 * nb + n_tile) * WR;
        const __half* ap0 = A + (size_t)(ok0 ? r0 : 0) * K + tig * 2;
        const __half* ap1 = A + (size_t)(ok1 ? r1 : 0) * K + tig * 2;

        int kb = k0;
        // U=2 unrolled main loop: issues two K-blocks of trellis loads back-to-back to hide DRAM latency
        for (; kb + 1 < k1; kb += 2) {
            unsigned lo0[8], hi0[8], lo1[8], hi1[8];
            const uint32_t* ring1 = ring + kstride;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo0[q] = ring[S.i1[q]];
                hi0[q] = ring[S.i0[q]];
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo1[q] = ring1[S.i1[q]];
                hi1[q] = ring1[S.i0[q]];
            }
            ring = ring1 + kstride;

            unsigned bf0[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 0], hi0[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 1], hi0[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 2], hi0[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 3], hi0[h * 4 + 3], S.sf[h * 4 + 3]));
                bf0[h][0] = w0 | (w1 << 16);
                bf0[h][1] = w2 | (w3 << 16);
            }
            const int koff0 = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff0) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff0) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff0 + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff0 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0[h][0]), "r"(bf0[h][1]));
            }

            unsigned bf1[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 0], hi1[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 1], hi1[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 2], hi1[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 3], hi1[h * 4 + 3], S.sf[h * 4 + 3]));
                bf1[h][0] = w0 | (w1 << 16);
                bf1[h][1] = w2 | (w3 << 16);
            }
            const int koff1 = (kb + 1) << 4;
            const uint32_t b0 = ok0 ? *(const uint32_t*)(ap0 + koff1) : 0u;
            const uint32_t b1 = ok1 ? *(const uint32_t*)(ap1 + koff1) : 0u;
            const uint32_t b2 = ok0 ? *(const uint32_t*)(ap0 + koff1 + 8) : 0u;
            const uint32_t b3 = ok1 ? *(const uint32_t*)(ap1 + koff1 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf1[h][0]), "r"(bf1[h][1]));
            }
        }
        // Tail K-block if (k1 - k0) is odd
        if (kb < k1) {
            unsigned lo[8], hi[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo[q] = ring[S.i1[q]];
                hi[q] = ring[S.i0[q]];
            }
            unsigned bf[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
                bf[h][0] = w0 | (w1 << 16);
                bf[h][1] = w2 | (w3 << 16);
            }
            const int koff = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    // Shared-memory split-K reduction across the 4 kslot warps (4 KB total, zero .local spills!)
    const int base_off = (kslot * 8) * 32 + lane;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_red[base_off + (h * 4 + r) * 32] = acc[h][r];
        }
    }
    __syncthreads();

    if (kslot != 0 || n_tile >= nb) return;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        const int w_off = (j * 8) * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[h][r] = __fadd_rn(acc[h][r], s_red[w_off + (h * 4 + r) * 32]);
            }
        }
    }

    float* Cg = C + (size_t)g_idx * M * N;
    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) {
            Cg[(size_t)r0 * N + col + 0] = acc[h][0];
            Cg[(size_t)r0 * N + col + 1] = acc[h][1];
        }
        if (ok1) {
            Cg[(size_t)r1 * N + col + 0] = acc[h][2];
            Cg[(size_t)r1 * N + col + 1] = acc[h][3];
        }
    }
}

// Specialized high-occupancy KA=6 EXL3 dense GEMM (used by all 925 k6-compact dense projections!):
// avoids register inflation from the generic bits=1..8 switch (80 regs vs 114 -> 50% more CTAs/SM!).
//   grid: (N/16, (M+15)/16, g_splits), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void k31_exl3_dense_gemm_k6(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int cb, int g_splits) {
    K31_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int g_idx = blockIdx.z;
    if (n_tile * 16 >= N || m0 >= M || g_idx >= g_splits) return;
    if (cb == 1) {
        k31x_gemm_tile16_sk<6, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits);
    } else {
        k31x_gemm_tile16_sk<6, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits);
    }
}

// =============================================================================
// High-bandwidth coalesced cp.async.cg 128-col EXL3-K6 Dense GEMM (`M <= 16`)
// with fused H128 * svh -> BF16 epilogue when `g_splits == 1`!
//   - 8 warps/CTA = 1 contiguous 128-col block (1,536 contiguous bytes/k-step -> 100% coalesced!)
//   - Double-buffered 2-stage cp.async.cg ring (L1 bypass, zero L1 thrashing, 8 KB total SMEM!)
//   - When g_splits == 1: skips C_raw DRAM write/read and k31_exl3_post_h128 launch completely!
//   grid: (N / 128, 1, g_splits), block: 256 (requires M <= 16, N % 128 == 0, K % 16 == 0)
// =============================================================================
__device__ __forceinline__ void k31x_cp16(unsigned dst_smem, const void* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

union K31xDenseK6Smem {
    uint32_t tr[2][2 * 384];
    float out[16][128];
};

template <int CB>
__device__ __forceinline__ void k31x_dense_k6_fast_body(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        const __half* __restrict__ svh,
        float* __restrict__ C_raw,
        __nv_bfloat16* __restrict__ Y_bf16,
        K31xDenseK6Smem& smem,
        int M, int N, int K, int blk, int g_idx, int g_splits) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 48; // 8 * 6
    const size_t kstride_bytes = (size_t)nb * (size_t)(WR * 4);
    const unsigned char* tr_base = reinterpret_cast<const unsigned char*>(trellis_u32)
        + (size_t)(blk * 8) * (size_t)(WR * 4);

    const int g_chunk = (nkb + g_splits - 1) / g_splits;
    const int k0 = g_idx * g_chunk;
    const int k1 = (k0 + g_chunk < nkb) ? (k0 + g_chunk) : nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const int r0 = gid;
    const int r1 = gid + 8;
    const bool ok0 = (r0 < M);
    const bool ok1 = (r1 < M);
    const __half* ap0 = A_h128 + (size_t)(ok0 ? r0 : 0) * K + tig * 2;
    const __half* ap1 = A_h128 + (size_t)(ok1 ? r1 : 0) * K + tig * 2;

    if (k0 < k1) {
        K31xSlots S;
        k31x_slots<6>(lane, S);

        const int kk_cp = (tid >= 96) ? 1 : 0;
        const int cc_cp = tid - kk_cp * 96; // 0..95 -> 16-byte chunk inside 1,536 B contiguous run
        const unsigned smem_base0 = (unsigned)__cvta_generic_to_shared(&smem.tr[0][0]);
        const unsigned smem_base1 = (unsigned)__cvta_generic_to_shared(&smem.tr[1][0]);

        // Prologue: async prefetch stage 0 (kb = k0, k0 + 1)
        if (tid < 192 && k0 + kk_cp < k1) {
            const unsigned char* src = tr_base + (size_t)(k0 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
            k31x_cp16(smem_base0 + (unsigned)(tid * 16), src);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        int cur = 0;
        for (int kb = k0; kb < k1; kb += 2) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + 2 < k1);
            if (has_nxt) {
                if (tid < 192 && kb + 2 + kk_cp < k1) {
                    const unsigned char* src = tr_base + (size_t)(kb + 2 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
                    k31x_cp16((nxt ? smem_base1 : smem_base0) + (unsigned)(tid * 16), src);
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            // Decode k-step 0 from shared memory (1-cycle LDS!)
            const uint32_t* ring0 = &smem.tr[cur][warp * WR];
            unsigned bf0[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(ring0[S.i1[h * 4 + 0]], ring0[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(ring0[S.i1[h * 4 + 1]], ring0[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(ring0[S.i1[h * 4 + 2]], ring0[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(ring0[S.i1[h * 4 + 3]], ring0[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                bf0[h][0] = w0 | (w1 << 16);
                bf0[h][1] = w2 | (w3 << 16);
            }
            const int koff0 = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff0) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff0) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff0 + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff0 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0[h][0]), "r"(bf0[h][1]));
            }

            // Decode k-step 1 from shared memory
            if (kb + 1 < k1) {
                const uint32_t* ring1 = &smem.tr[cur][384 + warp * WR];
                unsigned bf1[2][2];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(ring1[S.i1[h * 4 + 0]], ring1[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                    const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(ring1[S.i1[h * 4 + 1]], ring1[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                    const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(ring1[S.i1[h * 4 + 2]], ring1[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                    const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(ring1[S.i1[h * 4 + 3]], ring1[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                    bf1[h][0] = w0 | (w1 << 16);
                    bf1[h][1] = w2 | (w3 << 16);
                }
                const int koff1 = (kb + 1) << 4;
                const uint32_t b0 = ok0 ? *(const uint32_t*)(ap0 + koff1) : 0u;
                const uint32_t b1 = ok1 ? *(const uint32_t*)(ap1 + koff1) : 0u;
                const uint32_t b2 = ok0 ? *(const uint32_t*)(ap0 + koff1 + 8) : 0u;
                const uint32_t b3 = ok1 ? *(const uint32_t*)(ap1 + koff1 + 8) : 0u;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf1[h][0]), "r"(bf1[h][1]));
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

    if (g_splits == 1) {
        // Fused H128 * svh -> BF16 epilogue directly in shared memory (zero C_raw DRAM traffic!)
        const int cbase = warp * 16 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (ok0) {
                smem.out[r0][col + 0] = acc[h][0];
                smem.out[r0][col + 1] = acc[h][1];
            }
            if (ok1) {
                smem.out[r1][col + 0] = acc[h][2];
                smem.out[r1][col + 1] = acc[h][3];
            }
        }
        __syncthreads();
        const int out_base = blk * 128 + lane * 4;
        for (int row = warp; row < M; row += 8) {
            float v[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = smem.out[row][lane * 4 + r];
            k31x_had128(v, lane);
            __nv_bfloat16* dst = Y_bf16 + (size_t)row * N + out_base;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst[r] = __float2bfloat16_rn(__fmul_rn(v[r], __half2float(svh[out_base + r])));
            }
        }
    } else {
        float* Cg = C_raw + (size_t)g_idx * M * N;
        const int cbase = blk * 128 + warp * 16 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (ok0) {
                Cg[(size_t)r0 * N + col + 0] = acc[h][0];
                Cg[(size_t)r0 * N + col + 1] = acc[h][1];
            }
            if (ok1) {
                Cg[(size_t)r1 * N + col + 0] = acc[h][2];
                Cg[(size_t)r1 * N + col + 1] = acc[h][3];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void k31_exl3_dense_k6_fast(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        const __half* __restrict__ svh,
        float* __restrict__ C_raw,
        __nv_bfloat16* __restrict__ Y_bf16,
        int M, int N, int K, int cb, int g_splits) {
    K31_PDL_ENTRY();
    __shared__ __align__(16) K31xDenseK6Smem smem;
    const int blk = blockIdx.x;
    const int g_idx = blockIdx.z;
    if (blk * 128 >= N || g_idx >= g_splits) return;
    if (cb == 1) {
        k31x_dense_k6_fast_body<1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits);
    } else {
        k31x_dense_k6_fast_body<2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits);
    }
}

// =============================================================================
// Horizontal Fused-5 KDA EXL3-K6 (q_proj, k_proj, v_proj, g_proj, f_a_proj):
//   - Prep loads X_bf16 [M, K] ONCE into registers and computes H128(X * suh_p)
//     for all 5 projections into A_multi [5, M, K] in 1 launch (replaces 5 preps).
//   - GEMM dispatches all N0/128 + N1/128 + N2/128 + N3/128 + N4/128 = 49 blocks
//     in 1 launch at g_splits = 1 with fused in-SMEM H128 * svh -> BF16 epilogue
//     (zero C_raw DRAM traffic, zero k31_exl3_post_h128 launches -> 15 -> 2 launches!).
// =============================================================================
__device__ __forceinline__ void k31x_prep_one(
        const float xv[4],
        const __half* __restrict__ suh,
        __half* __restrict__ dst,
        int base, int lane) {
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(xv[r], __half2float(suh[base + r]));
    k31x_had128(v, lane);
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[r] = __float2half_rn(v[r]);
}

// grid: (K / 128, M, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_prep_h128_qkvgf(
        const __nv_bfloat16* __restrict__ x,
        const __half* __restrict__ suh0,
        const __half* __restrict__ suh1,
        const __half* __restrict__ suh2,
        const __half* __restrict__ suh3,
        const __half* __restrict__ suh4,
        __half* __restrict__ out_multi, // [5, M, K]
        int M, int K) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __nv_bfloat16* xr = x + (size_t)row * K + base;
    float xv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) xv[r] = __bfloat162float(xr[r]);

    const size_t plane = (size_t)M * (size_t)K;
    const size_t roff = (size_t)row * (size_t)K + (size_t)base;
    k31x_prep_one(xv, suh0, out_multi + 0 * plane + roff, base, lane);
    k31x_prep_one(xv, suh1, out_multi + 1 * plane + roff, base, lane);
    k31x_prep_one(xv, suh2, out_multi + 2 * plane + roff, base, lane);
    k31x_prep_one(xv, suh3, out_multi + 3 * plane + roff, base, lane);
    k31x_prep_one(xv, suh4, out_multi + 4 * plane + roff, base, lane);
}

// grid: ((N0 + N1 + N2 + N3 + N4) / 128, 1, 1), block: 256 (requires M <= 16, each Ni % 128 == 0)
extern "C" __global__ __launch_bounds__(256, 3) void k31_exl3_dense_k6_fast_qkvgf(
        const uint32_t* __restrict__ tr0,
        const uint32_t* __restrict__ tr1,
        const uint32_t* __restrict__ tr2,
        const uint32_t* __restrict__ tr3,
        const uint32_t* __restrict__ tr4,
        const __half* __restrict__ svh0,
        const __half* __restrict__ svh1,
        const __half* __restrict__ svh2,
        const __half* __restrict__ svh3,
        const __half* __restrict__ svh4,
        __nv_bfloat16* __restrict__ Y0,
        __nv_bfloat16* __restrict__ Y1,
        __nv_bfloat16* __restrict__ Y2,
        __nv_bfloat16* __restrict__ Y3,
        __nv_bfloat16* __restrict__ Y4,
        const __half* __restrict__ A_multi, // [5, M, K]
        int N0, int N1, int N2, int N3, int N4,
        int M, int K, int cb) {
    K31_PDL_ENTRY();
    __shared__ __align__(16) K31xDenseK6Smem smem;
    const int gblk = blockIdx.x;
    const int b0 = N0 >> 7;
    const int b1 = N1 >> 7;
    const int b2 = N2 >> 7;
    const int b3 = N3 >> 7;
    const int b4 = N4 >> 7;
    const size_t plane = (size_t)M * (size_t)K;

    const uint32_t* tr;
    const __half* A_p;
    const __half* svh;
    __nv_bfloat16* Y;
    int N_p, blk;
    if (gblk < b0) {
        tr = tr0; A_p = A_multi + 0 * plane; svh = svh0; Y = Y0; N_p = N0; blk = gblk;
    } else if (gblk < b0 + b1) {
        tr = tr1; A_p = A_multi + 1 * plane; svh = svh1; Y = Y1; N_p = N1; blk = gblk - b0;
    } else if (gblk < b0 + b1 + b2) {
        tr = tr2; A_p = A_multi + 2 * plane; svh = svh2; Y = Y2; N_p = N2; blk = gblk - (b0 + b1);
    } else if (gblk < b0 + b1 + b2 + b3) {
        tr = tr3; A_p = A_multi + 3 * plane; svh = svh3; Y = Y3; N_p = N3; blk = gblk - (b0 + b1 + b2);
    } else if (gblk < b0 + b1 + b2 + b3 + b4) {
        tr = tr4; A_p = A_multi + 4 * plane; svh = svh4; Y = Y4; N_p = N4; blk = gblk - (b0 + b1 + b2 + b3);
    } else {
        return;
    }
    if (cb == 1) {
        k31x_dense_k6_fast_body<1>(tr, A_p, svh, nullptr, Y, smem, M, N_p, K, blk, 0, 1);
    } else {
        k31x_dense_k6_fast_body<2>(tr, A_p, svh, nullptr, Y, smem, M, N_p, K, blk, 0, 1);
    }
}

// Weight-stationary MT=4 (64 rows per CTA) prefill EXL3 dense GEMM:
// dequantizes each 16x16 trellis tile ONCE and executes 4 m16n8k16 HMMA tiles across rows [m0..m0+63],
// cutting dense EXL3 DRAM weight reads by 4x during prefill (M = 17..64)!
//   grid: ((N/16 + 3)/4, (M + 63)/64), block: 128 (4 warps x 1 n-tile each = 64 cols/CTA)
template <int KA, int CB>
__device__ __forceinline__ void k31x_gemm_m64(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A,
        float* __restrict__ C,
        int M, int N, int K, int m0, int n_tile) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    if (n_tile >= nb) return;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    float acc[4][2][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mt][h][r] = 0.f;

    K31xSlots S;
    k31x_slots<KA>(lane, S);
    const uint32_t* ring = trellis_u32 + (size_t)n_tile * WR;

    const __half* ap[4][2];
    bool ok[4][2];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = m0 + mt * 16 + gid;
        const int r1 = r0 + 8;
        ok[mt][0] = (r0 < M);
        ok[mt][1] = (r1 < M);
        ap[mt][0] = A + (size_t)(ok[mt][0] ? r0 : 0) * K + tig * 2;
        ap[mt][1] = A + (size_t)(ok[mt][1] ? r1 : 0) * K + tig * 2;
    }

    for (int kb = 0; kb < nkb; ++kb) {
        unsigned lo[8], hi[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            lo[q] = ring[S.i1[q]];
            hi[q] = ring[S.i0[q]];
        }
        ring += kstride;

        unsigned bf[2][2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
            const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
            const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
            const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
            bf[h][0] = w0 | (w1 << 16);
            bf[h][1] = w2 | (w3 << 16);
        }

        const int koff = kb << 4;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint32_t a0 = ok[mt][0] ? *(const uint32_t*)(ap[mt][0] + koff) : 0u;
            const uint32_t a1 = ok[mt][1] ? *(const uint32_t*)(ap[mt][1] + koff) : 0u;
            const uint32_t a2 = ok[mt][0] ? *(const uint32_t*)(ap[mt][0] + koff + 8) : 0u;
            const uint32_t a3 = ok[mt][1] ? *(const uint32_t*)(ap[mt][1] + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[mt][h][0]), "+f"(acc[mt][h][1]), "+f"(acc[mt][h][2]), "+f"(acc[mt][h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = m0 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (ok[mt][0]) {
                C[(size_t)r0 * N + col + 0] = acc[mt][h][0];
                C[(size_t)r0 * N + col + 1] = acc[mt][h][1];
            }
            if (ok[mt][1]) {
                C[(size_t)r1 * N + col + 0] = acc[mt][h][2];
                C[(size_t)r1 * N + col + 1] = acc[mt][h][3];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void k31_exl3_dense_gemm_m64(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int bits, int cb) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int n_tile = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 64;
    if (n_tile * 16 >= N || m0 >= M) return;
    if (cb == 1) {
        switch (bits) {
            case 2: k31x_gemm_m64<2, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 3: k31x_gemm_m64<3, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 4: k31x_gemm_m64<4, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 5: k31x_gemm_m64<5, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 6: k31x_gemm_m64<6, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: k31x_gemm_m64<2, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 3: k31x_gemm_m64<3, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 4: k31x_gemm_m64<4, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 5: k31x_gemm_m64<5, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 6: k31x_gemm_m64<6, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            default: break;
        }
    }
}

// Generic EXL3 dense GEMM (4-warp split-K x grid split-K, 1 n-tile/CTA):
//   grid: (N/16, (M+15)/16, g_splits), block: 128
// bits in {1, 2, 3, 4, 5, 6, 8}, cb: 1 = MCG, 2 = MUL1.
extern "C" __global__ __launch_bounds__(128, 3) void k31_exl3_dense_gemm(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int bits, int cb, int g_splits) {
    K31_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int g_idx = blockIdx.z;
    if (n_tile * 16 >= N || m0 >= M || g_idx >= g_splits) return;
    if (cb == 1) {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 2: k31x_gemm_tile16_sk<2, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: k31x_gemm_tile16_sk<3, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: k31x_gemm_tile16_sk<4, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: k31x_gemm_tile16_sk<5, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: k31x_gemm_tile16_sk<6, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: k31x_gemm_tile16_sk<8, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 2: k31x_gemm_tile16_sk<2, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: k31x_gemm_tile16_sk<3, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: k31x_gemm_tile16_sk<4, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: k31x_gemm_tile16_sk<5, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: k31x_gemm_tile16_sk<6, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: k31x_gemm_tile16_sk<8, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    }
}

// =============================================================================
// EXL3 Routed MoE kernels (EP-sharded experts [e0, e1), latent dim D=3584, inter I=3072)
// For each (token t, slot k in 0..topk): if expert_id in [e0, e1), compute
//   w1(z) & w3(z) -> SiTU(beta=4.0, linear_beta=25.0) -> w2 -> weighted atomic/accum into out[t, 0..D).
// Clean two-stage dispatch over active (token, slot) pairs so each active expert runs at full tile width:
//   Stage 1: k31_exl3_moe_w13_situ (prep z*suh -> H128 -> w1 & w3 -> H128*svh -> SiTU -> prep*suh2 -> H128)
//   Stage 2: k31_exl3_moe_w2_accum (w2 -> H128*svh2 -> multiply routing weight -> atomicAdd into out_f32)
// =============================================================================

// Stage 1a: per-(token, slot) input Hadamard prep for local experts (or skip if nonlocal).
// grid: (D / 128, M * topk), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_moe_prep_in(
        const __nv_bfloat16* __restrict__ z_latent,  // [M, D]
        const int* __restrict__ topk_ids,            // [M, topk]
        const __half* const* __restrict__ suh_ptrs,  // [n_local_experts] -> [D]
        __half* __restrict__ out_h128,               // [M * topk, D]
        int M, int topk, int D, int e0, int e1) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    if (pair >= M * topk) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int row = pair / topk;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __half* suh = suh_ptrs[eid - e0];
    const __nv_bfloat16* xr = z_latent + (size_t)row * D + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(__bfloat162float(xr[r]), __half2float(suh[base + r]));
    k31x_had128(v, lane);
    __half* yr = out_h128 + (size_t)pair * D + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) yr[r] = __float2half_rn(v[r]);
}

// Stage 1a (fused): prep both w1 and w3 inputs in one launch (`blockIdx.z == 0 -> w1`, `1 -> w3`).
// grid: (D / 128, M * topk, 2), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_moe_prep_w13(
        const __nv_bfloat16* __restrict__ z_latent,   // [M, D]
        const int* __restrict__ topk_ids,             // [M, topk]
        const __half* const* __restrict__ suh1_ptrs,  // [n_local_experts] -> [D]
        const __half* const* __restrict__ suh3_ptrs,  // [n_local_experts] -> [D]
        __half* __restrict__ out1_h128,               // [M * topk, D]
        __half* __restrict__ out3_h128,               // [M * topk, D]
        int M, int topk, int D, int e0, int e1) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    const int is_w3 = blockIdx.z;
    if (pair >= M * topk) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int row = pair / topk;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __half* suh = (is_w3 ? suh3_ptrs : suh1_ptrs)[eid - e0];
    const __nv_bfloat16* xr = z_latent + (size_t)row * D + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(__bfloat162float(xr[r]), __half2float(suh[base + r]));
    k31x_had128(v, lane);
    __half* yr = (is_w3 ? out3_h128 : out1_h128) + (size_t)pair * D + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) yr[r] = __float2half_rn(v[r]);
}

// Stage 1b: execute one trellis projection per active (token, slot) pair (w2, or single proj), 4-warp split-K + U=2!
// grid: (N / 16, M * topk), block: 128 (4 split-K warps per 16-col tile)
extern "C" __global__ __launch_bounds__(128, 3) void k31_exl3_moe_proj(
        const uint32_t* const* __restrict__ trellis_ptrs, // [n_local_experts] -> [K/16, N/16, 8*KA]
        const int* __restrict__ topk_ids,                 // [M * topk]
        const __half* __restrict__ A_h128,                // [M * topk, K]
        float* __restrict__ C_raw,                        // [M * topk, N]
        int total_pairs, int N, int K, int e0, int e1, int bits, int cb) {
    K31_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int pair = blockIdx.y;
    if (n_tile * 16 >= N || pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const uint32_t* tr = trellis_ptrs[eid - e0];
    const __half* ap = A_h128 + (size_t)pair * K;
    float* cp = C_raw + (size_t)pair * N;
    if (cb == 1) {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 2: k31x_gemm_tile16_sk<2, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 3: k31x_gemm_tile16_sk<3, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 4: k31x_gemm_tile16_sk<4, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 2: k31x_gemm_tile16_sk<2, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 3: k31x_gemm_tile16_sk<3, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 4: k31x_gemm_tile16_sk<4, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            default: break;
        }
    }
}

// Stage 1b (fused): execute BOTH w1 (`blockIdx.z == 0`) and w3 (`blockIdx.z == 1`) in one launch!
// Doubles active CTA count when only 1-2 local experts fire on this rank and removes 92 barriers/token.
// grid: (I / 16, M * topk, 2), block: 128
extern "C" __global__ __launch_bounds__(128, 3) void k31_exl3_moe_w13_proj(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ topk_ids,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int total_pairs, int I, int D, int e0, int e1, int bits, int cb) {
    K31_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int pair = blockIdx.y;
    const int is_w3 = blockIdx.z;
    if (n_tile * 16 >= I || pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[eid - e0];
    const __half* ap = (is_w3 ? A3_h128 : A1_h128) + (size_t)pair * D;
    float* cp = (is_w3 ? U_raw : G_raw) + (size_t)pair * I;
    if (cb == 1) {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 2: k31x_gemm_tile16_sk<2, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 3: k31x_gemm_tile16_sk<3, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 4: k31x_gemm_tile16_sk<4, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk<1, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 2: k31x_gemm_tile16_sk<2, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 3: k31x_gemm_tile16_sk<3, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 4: k31x_gemm_tile16_sk<4, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            default: break;
        }
    }
}

// =============================================================================
// Grouped / Deduplicated Expert-Centric EXL3 MoE (M = 2..64: verify & prefill!)
// Groups all active local (token, slot) pairs by `expert_id` into tiles of up to 16 pairs
// so each unique local expert's 2-bit EXL3 weights are loaded ONCE across all tokens routed to it,
// eliminating 7/8 dead CTAs AND 35-75% duplicate MoE weight DRAM reads!
// =============================================================================

// Routing compaction: 1 block x 256 threads (~2 us), 100% CUDA-graph safe.
extern "C" __global__ __launch_bounds__(256) void k31_exl3_moe_plan(
        const int* __restrict__ topk_ids,    // [total_pairs]
        int* __restrict__ sorted_pairs,      // [total_pairs]
        int* __restrict__ tile_loc,          // [max_tiles]
        int* __restrict__ tile_start,        // [max_tiles]
        int* __restrict__ tile_len,          // [max_tiles]
        int* __restrict__ out_ntiles,        // [1]
        int total_pairs, int e0, int e1, int max_tiles) {
    K31_PDL_ENTRY();
    const int n_loc = e1 - e0;
    __shared__ int s_cnt[896];
    __shared__ int s_cur[896];
    const int tid = threadIdx.x;
    for (int i = tid; i < n_loc; i += 256) s_cnt[i] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int nt = 0;
        for (int loc = 0; loc < n_loc; ++loc) {
            const int c = s_cnt[loc];
            s_cur[loc] = off;
            if (c > 0) {
                for (int st = 0; st < c; st += 16) {
                    if (nt < max_tiles) {
                        const int len = (c - st < 16) ? (c - st) : 16;
                        tile_loc[nt] = loc;
                        tile_start[nt] = off + st;
                        tile_len[nt] = len;
                        nt++;
                    }
                }
                off += c;
            }
        }
        out_ntiles[0] = nt;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// Grouped multi-row HMMA tile helper: computes `len` (`1..=16`) independent rows (`s_pairs[0..len]`)
// against ONE shared expert trellis weight load! Bit-identical per row to k31x_gemm_tile16_sk!
template <int KA, int CB>
__device__ __forceinline__ void k31x_gemm_tile16_sk_grouped(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_pairs,   // [total_pairs, K]
        float* __restrict__ C_pairs,          // [total_pairs, N]
        const int* __restrict__ s_pairs,      // [len] in smem
        float* __restrict__ s_red,            // [4 * 8 * 32]
        int len, int N, int K, int n_tile) {
    const int kslot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    const int w_chunk = (nkb + 3) >> 2;
    const int k0 = kslot * w_chunk;
    const int k1 = (k0 + w_chunk < nkb) ? (k0 + w_chunk) : nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const bool ok0 = (gid < len);
    const bool ok1 = (gid + 8 < len);
    const int p0 = ok0 ? s_pairs[gid] : 0;
    const int p1 = ok1 ? s_pairs[gid + 8] : 0;

    if (n_tile < nb && k0 < k1) {
        K31xSlots S;
        k31x_slots<KA>(lane, S);

        const uint32_t* ring = trellis_u32 + ((size_t)k0 * nb + n_tile) * WR;
        const __half* ap0 = A_pairs + (size_t)p0 * K + tig * 2;
        const __half* ap1 = A_pairs + (size_t)p1 * K + tig * 2;

        int kb = k0;
        for (; kb + 1 < k1; kb += 2) {
            unsigned lo0[8], hi0[8], lo1[8], hi1[8];
            const uint32_t* ring1 = ring + kstride;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo0[q] = ring[S.i1[q]];
                hi0[q] = ring[S.i0[q]];
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo1[q] = ring1[S.i1[q]];
                hi1[q] = ring1[S.i0[q]];
            }
            ring = ring1 + kstride;

            unsigned bf0[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 0], hi0[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 1], hi0[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 2], hi0[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo0[h * 4 + 3], hi0[h * 4 + 3], S.sf[h * 4 + 3]));
                bf0[h][0] = w0 | (w1 << 16);
                bf0[h][1] = w2 | (w3 << 16);
            }
            const int koff0 = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff0) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff0) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff0 + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff0 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0[h][0]), "r"(bf0[h][1]));
            }

            unsigned bf1[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 0], hi1[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 1], hi1[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 2], hi1[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo1[h * 4 + 3], hi1[h * 4 + 3], S.sf[h * 4 + 3]));
                bf1[h][0] = w0 | (w1 << 16);
                bf1[h][1] = w2 | (w3 << 16);
            }
            const int koff1 = (kb + 1) << 4;
            const uint32_t b0 = ok0 ? *(const uint32_t*)(ap0 + koff1) : 0u;
            const uint32_t b1 = ok1 ? *(const uint32_t*)(ap1 + koff1) : 0u;
            const uint32_t b2 = ok0 ? *(const uint32_t*)(ap0 + koff1 + 8) : 0u;
            const uint32_t b3 = ok1 ? *(const uint32_t*)(ap1 + koff1 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf1[h][0]), "r"(bf1[h][1]));
            }
        }
        if (kb < k1) {
            unsigned lo[8], hi[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo[q] = ring[S.i1[q]];
                hi[q] = ring[S.i0[q]];
            }
            unsigned bf[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
                bf[h][0] = w0 | (w1 << 16);
                bf[h][1] = w2 | (w3 << 16);
            }
            const int koff = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    const int base_off = (kslot * 8) * 32 + lane;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_red[base_off + (h * 4 + r) * 32] = acc[h][r];
    }
    __syncthreads();
    if (kslot != 0 || n_tile >= nb) return;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        const int w_off = (j * 8) * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[h][r] = __fadd_rn(acc[h][r], s_red[w_off + (h * 4 + r) * 32]);
        }
    }

    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) {
            C_pairs[(size_t)p0 * N + col + 0] = acc[h][0];
            C_pairs[(size_t)p0 * N + col + 1] = acc[h][1];
        }
        if (ok1) {
            C_pairs[(size_t)p1 * N + col + 0] = acc[h][2];
            C_pairs[(size_t)p1 * N + col + 1] = acc[h][3];
        }
    }
}

// Grouped w1 + w3 MoE projection (grid: (I / 16, max_tiles, 2), block: 128)
extern "C" __global__ __launch_bounds__(128, 3) void k31_exl3_moe_w13_grouped(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int I, int D, int bits, int cb) {
    K31_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int n_tile = blockIdx.x;
    if (n_tile * 16 >= I) return;

    __shared__ float s_red[4 * 8 * 32];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const int is_w3 = blockIdx.z;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[loc];
    const __half* ap = is_w3 ? A3_h128 : A1_h128;
    float* cp = is_w3 ? U_raw : G_raw;
    if (cb == 1) {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk_grouped<1, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 2: k31x_gemm_tile16_sk_grouped<2, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 3: k31x_gemm_tile16_sk_grouped<3, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 4: k31x_gemm_tile16_sk_grouped<4, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk_grouped<1, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 2: k31x_gemm_tile16_sk_grouped<2, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 3: k31x_gemm_tile16_sk_grouped<3, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 4: k31x_gemm_tile16_sk_grouped<4, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            default: break;
        }
    }
}

// Grouped w2 MoE projection (grid: (D / 16, max_tiles, 1), block: 128)
extern "C" __global__ __launch_bounds__(128, 3) void k31_exl3_moe_w2_grouped(
        const uint32_t* const* __restrict__ w2_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int D, int I, int bits, int cb) {
    K31_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int n_tile = blockIdx.x;
    if (n_tile * 16 >= D) return;

    __shared__ float s_red[4 * 8 * 32];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const uint32_t* tr = w2_tr_ptrs[loc];
    if (cb == 1) {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk_grouped<1, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 2: k31x_gemm_tile16_sk_grouped<2, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 3: k31x_gemm_tile16_sk_grouped<3, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 4: k31x_gemm_tile16_sk_grouped<4, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 1: k31x_gemm_tile16_sk_grouped<1, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 2: k31x_gemm_tile16_sk_grouped<2, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 3: k31x_gemm_tile16_sk_grouped<3, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 4: k31x_gemm_tile16_sk_grouped<4, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            default: break;
        }
    }
}

// =============================================================================
// High-bandwidth coalesced cp.async.cg 128-col EXL3-K2 Grouped MoE kernels!
//   - 8 warps/CTA = 1 contiguous 128-col block (512 B/kb x 4 kb = 2,048 B coalesced cp.async.cg!)
//   - Double-buffered 4 KB SMEM ring, zero split-K reduction overhead, ~64 regs -> high occupancy!
//   - Used for ALL 2-bit routed experts (M = 1 decode AND M = 2..64 verify/prefill)!
// =============================================================================
template <int CB>
__device__ __forceinline__ void k31x_moe_k2_fast_body(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_pairs,
        float* __restrict__ C_pairs,
        const int* __restrict__ s_pairs,
        uint32_t (*s_tr)[512],
        int len, int N, int K, int blk) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 16; // 8 * 2 u32s = 64 bytes per 16-col tile
    const size_t kstride_bytes = (size_t)nb * (size_t)(WR * 4);
    const unsigned char* tr_base = reinterpret_cast<const unsigned char*>(trellis_u32)
        + (size_t)(blk * 8) * (size_t)(WR * 4);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const bool ok0 = (gid < len);
    const bool ok1 = (gid + 8 < len);
    const int p0 = ok0 ? s_pairs[gid] : 0;
    const int p1 = ok1 ? s_pairs[gid + 8] : 0;
    const __half* ap0 = A_pairs + (size_t)p0 * K + tig * 2;
    const __half* ap1 = A_pairs + (size_t)p1 * K + tig * 2;

    if (nkb > 0) {
        K31xSlots S;
        k31x_slots<2>(lane, S);

        const int kk_cp = tid >> 5;   // 0..3 for tid < 128
        const int cc_cp = tid & 31;   // 0..31 -> 16-byte chunk inside 512 B contiguous run
        const unsigned smem_base0 = (unsigned)__cvta_generic_to_shared(&s_tr[0][0]);
        const unsigned smem_base1 = (unsigned)__cvta_generic_to_shared(&s_tr[1][0]);

        // Prologue: prefetch kb = 0..3
        if (tid < 128 && kk_cp < nkb) {
            const unsigned char* src = tr_base + (size_t)kk_cp * kstride_bytes + (size_t)cc_cp * 16;
            k31x_cp16(smem_base0 + (unsigned)(tid * 16), src);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        int cur = 0;
        for (int kb = 0; kb < nkb; kb += 4) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + 4 < nkb);
            if (has_nxt) {
                if (tid < 128 && kb + 4 + kk_cp < nkb) {
                    const unsigned char* src = tr_base + (size_t)(kb + 4 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
                    k31x_cp16((nxt ? smem_base1 : smem_base0) + (unsigned)(tid * 16), src);
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (kb + s < nkb) {
                    const uint32_t* ring = &s_tr[cur][s * 128 + warp * WR];
                    unsigned bf[2][2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned w0 = k31x_dq_val<CB>(k31x_dq_idx(ring[S.i1[h * 4 + 0]], ring[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                        const unsigned w1 = k31x_dq_val<CB>(k31x_dq_idx(ring[S.i1[h * 4 + 1]], ring[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                        const unsigned w2 = k31x_dq_val<CB>(k31x_dq_idx(ring[S.i1[h * 4 + 2]], ring[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                        const unsigned w3 = k31x_dq_val<CB>(k31x_dq_idx(ring[S.i1[h * 4 + 3]], ring[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                        bf[h][0] = w0 | (w1 << 16);
                        bf[h][1] = w2 | (w3 << 16);
                    }
                    const int koff = (kb + s) << 4;
                    const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
                    const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
                    const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
                    const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
                    }
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

    const int cbase = blk * 128 + warp * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) {
            C_pairs[(size_t)p0 * N + col + 0] = acc[h][0];
            C_pairs[(size_t)p0 * N + col + 1] = acc[h][1];
        }
        if (ok1) {
            C_pairs[(size_t)p1 * N + col + 0] = acc[h][2];
            C_pairs[(size_t)p1 * N + col + 1] = acc[h][3];
        }
    }
}

// Coalesced cp.async.cg 128-col EXL3-K2 Grouped w1 + w3 MoE (grid: (I / 128, max_tiles, 2), block: 256)
extern "C" __global__ __launch_bounds__(256, 3) void k31_exl3_moe_w13_grouped_k2(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int I, int D, int cb) {
    K31_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= I) return;

    __shared__ __align__(16) uint32_t s_tr[2][512];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const int is_w3 = blockIdx.z;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[loc];
    const __half* ap = is_w3 ? A3_h128 : A1_h128;
    float* cp = is_w3 ? U_raw : G_raw;
    if (cb == 1) {
        k31x_moe_k2_fast_body<1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk);
    } else {
        k31x_moe_k2_fast_body<2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk);
    }
}

// Coalesced cp.async.cg 128-col EXL3-K2 Grouped w2 MoE (grid: (D / 128, max_tiles, 1), block: 256)
extern "C" __global__ __launch_bounds__(256, 3) void k31_exl3_moe_w2_grouped_k2(
        const uint32_t* const* __restrict__ w2_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int D, int I, int cb) {
    K31_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= D) return;

    __shared__ __align__(16) uint32_t s_tr[2][512];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const uint32_t* tr = w2_tr_ptrs[loc];
    if (cb == 1) {
        k31x_moe_k2_fast_body<1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk);
    } else {
        k31x_moe_k2_fast_body<2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk);
    }
}

// Stage 1c: fused H128+svh on gate & up -> SiTU-GLU -> suh2 + H128 prep for w2!
// grid: (I / 128, M * topk), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_moe_situ_prep_w2(
        const float* __restrict__ g_raw,              // [M * topk, I]
        const float* __restrict__ u_raw,              // [M * topk, I]
        const int* __restrict__ topk_ids,             // [M * topk]
        const __half* const* __restrict__ svh1_ptrs,  // [n_local] -> [I]
        const __half* const* __restrict__ svh3_ptrs,  // [n_local] -> [I]
        const __half* const* __restrict__ suh2_ptrs,  // [n_local] -> [I]
        __half* __restrict__ mid_h128,                // [M * topk, I]
        int total_pairs, int I, int e0, int e1, float beta, float linear_beta) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    if (pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int loc = eid - e0;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __half* svh1 = svh1_ptrs[loc];
    const __half* svh3 = svh3_ptrs[loc];
    const __half* suh2 = suh2_ptrs[loc];

    float vg[4], vu[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        vg[r] = g_raw[(size_t)pair * I + base + r];
        vu[r] = u_raw[(size_t)pair * I + base + r];
    }
    k31x_had128(vg, lane);
    k31x_had128(vu, lane);
    float vm[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float g = __fmul_rn(vg[r], __half2float(svh1[base + r]));
        const float u = __fmul_rn(vu[r], __half2float(svh3[base + r]));
        const float act = __bfloat162float(__float2bfloat16_rn(k31_situ_pair(g, u, beta, linear_beta)));
        vm[r] = __fmul_rn(act, __half2float(suh2[base + r]));
    }
    k31x_had128(vm, lane);
    __half* dst = mid_h128 + (size_t)pair * I + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[r] = __float2half_rn(vm[r]);
}

// Stage 2b (deterministic, zero-atomic, zero-memset):
//   For each (row, 128-col block), loops over s in 0..topk in ascending order, applies H128 + svh2 * rw
//   for each local expert, and writes the final sum once into out_f32[row, base..base+4].
// grid: (D / 128, M), block: 32
extern "C" __global__ __launch_bounds__(32) void k31_exl3_moe_post_reduce(
        const float* __restrict__ w2_raw,             // [M * topk, D]
        const int* __restrict__ topk_ids,             // [M * topk]
        const float* __restrict__ topk_w,             // [M * topk]
        const __half* const* __restrict__ svh2_ptrs,  // [n_local] -> [D]
        float* __restrict__ out_f32,                  // [M, D] (overwritten cleanly; no memset!)
        int M, int topk, int D, int e0, int e1) {
    K31_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const __half* svh2 = svh2_ptrs[eid - e0];
        const float rw = topk_w[pair];
        float v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = w2_raw[(size_t)pair * D + base + r];
        k31x_had128(v, lane);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float val = __fmul_rn(__fmul_rn(v[r], __half2float(svh2[base + r])), rw);
            acc[r] = __fadd_rn(acc[r], val);
        }
    }
    float* dst = out_f32 + (size_t)row * D + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
}

// =============================================================================
__device__ __forceinline__ float k31_fma_bf162_u32(uint32_t xa, uint32_t wa, float acc) {
    const __nv_bfloat162 xb = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(xa & 0xFFFFu)),
                                                 __ushort_as_bfloat16((unsigned short)(xa >> 16)));
    const __nv_bfloat162 wb = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(wa & 0xFFFFu)),
                                                 __ushort_as_bfloat16((unsigned short)(wa >> 16)));
    const float2 xf = __bfloat1622float2(xb);
    const float2 wf = __bfloat1622float2(wb);
    return fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
}

// Plain BF16 dense GEMV/GEMM (Y = X @ W^T, X: [M, K] BF16, W: [N, K] BF16, Y: [M, N] BF16)
// Vectorized 128-bit (8 BF16/load) fast path when K % 8 == 0 (true for all Kimi-K3.1 projections!).
// grid: ((N + 3) / 4, M), block: 128 (4 warps, 1 output row per warp)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void k31_bf16_gemm(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const int k8 = K >> 3;
        int i = lane;
        for (; i + 32 < k8; i += 64) {
            const uint4 xv0 = x4[i];
            const uint4 wv0 = w4[i];
            const uint4 xv1 = x4[i + 32];
            const uint4 wv1 = w4[i + 32];
            acc = k31_fma_bf162_u32(xv0.x, wv0.x, acc);
            acc = k31_fma_bf162_u32(xv0.y, wv0.y, acc);
            acc = k31_fma_bf162_u32(xv0.z, wv0.z, acc);
            acc = k31_fma_bf162_u32(xv0.w, wv0.w, acc);
            acc = k31_fma_bf162_u32(xv1.x, wv1.x, acc);
            acc = k31_fma_bf162_u32(xv1.y, wv1.y, acc);
            acc = k31_fma_bf162_u32(xv1.z, wv1.z, acc);
            acc = k31_fma_bf162_u32(xv1.w, wv1.w, acc);
        }
        if (i < k8) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            acc = k31_fma_bf162_u32(xv.x, wv.x, acc);
            acc = k31_fma_bf162_u32(xv.y, wv.y, acc);
            acc = k31_fma_bf162_u32(xv.z, wv.z, acc);
            acc = k31_fma_bf162_u32(xv.w, wv.w, acc);
        }
    } else {
        for (int k = lane * 2; k < K; k += 64) {
            const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(xr + k);
            const __nv_bfloat162 wv = *reinterpret_cast<const __nv_bfloat162*>(wr + k);
            const float2 xf = __bfloat1622float2(xv);
            const float2 wf = __bfloat1622float2(wv);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    acc = k31_warp_sum(acc);
    if (lane == 0) Y[(size_t)m * N + n] = __float2bfloat16_rn(acc);
}

// Weight-stationary multi-row BF16 GEMM (8 rows per CTA along M, 4 output cols per CTA along N):
// Loads each 128-bit weight vector `w4[i]` ONCE and reuses it across up to 8 rows in registers!
// Cuts DRAM weight reads by up to 8x on the 92 MoE routers (1.18 GB) & lm_head (0.29 GB) during
// speculative verify (M = 2..16) and prefill (M = 17..64), with ZERO .local spills!
// grid: ((N + 3) / 4, (M + 7) / 8), block: 128 (requires K % 8 == 0)
extern "C" __global__ __launch_bounds__(128) void k31_bf16_gemm_m8(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;

    const int k8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x4_0 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 0 < M) ? (m0 + 0) : 0) * K);
    const uint4* x4_1 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 1 < M) ? (m0 + 1) : 0) * K);
    const uint4* x4_2 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 2 < M) ? (m0 + 2) : 0) * K);
    const uint4* x4_3 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 3 < M) ? (m0 + 3) : 0) * K);
    const uint4* x4_4 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 4 < M) ? (m0 + 4) : 0) * K);
    const uint4* x4_5 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 5 < M) ? (m0 + 5) : 0) * K);
    const uint4* x4_6 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 6 < M) ? (m0 + 6) : 0) * K);
    const uint4* x4_7 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 7 < M) ? (m0 + 7) : 0) * K);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    const int mrem = M - m0;
    #define K31_ACC_ROW(acc_v, xv_expr) do { \
        const uint4 _xv = (xv_expr); \
        acc_v = k31_fma_bf162_u32(_xv.x, wv.x, acc_v); \
        acc_v = k31_fma_bf162_u32(_xv.y, wv.y, acc_v); \
        acc_v = k31_fma_bf162_u32(_xv.z, wv.z, acc_v); \
        acc_v = k31_fma_bf162_u32(_xv.w, wv.w, acc_v); \
    } while (0)
    if (mrem >= 8) {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            K31_ACC_ROW(a0, x4_0[i]);
            K31_ACC_ROW(a1, x4_1[i]);
            K31_ACC_ROW(a2, x4_2[i]);
            K31_ACC_ROW(a3, x4_3[i]);
            K31_ACC_ROW(a4, x4_4[i]);
            K31_ACC_ROW(a5, x4_5[i]);
            K31_ACC_ROW(a6, x4_6[i]);
            K31_ACC_ROW(a7, x4_7[i]);
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            if (mrem > 0) { K31_ACC_ROW(a0, x4_0[i]); }
            if (mrem > 1) { K31_ACC_ROW(a1, x4_1[i]); }
            if (mrem > 2) { K31_ACC_ROW(a2, x4_2[i]); }
            if (mrem > 3) { K31_ACC_ROW(a3, x4_3[i]); }
            if (mrem > 4) { K31_ACC_ROW(a4, x4_4[i]); }
            if (mrem > 5) { K31_ACC_ROW(a5, x4_5[i]); }
            if (mrem > 6) { K31_ACC_ROW(a6, x4_6[i]); }
        }
    }
    #undef K31_ACC_ROW

    a0 = k31_warp_sum(a0); if (lane == 0 && mrem > 0) Y[(size_t)(m0 + 0) * N + n] = __float2bfloat16_rn(a0);
    a1 = k31_warp_sum(a1); if (lane == 0 && mrem > 1) Y[(size_t)(m0 + 1) * N + n] = __float2bfloat16_rn(a1);
    a2 = k31_warp_sum(a2); if (lane == 0 && mrem > 2) Y[(size_t)(m0 + 2) * N + n] = __float2bfloat16_rn(a2);
    a3 = k31_warp_sum(a3); if (lane == 0 && mrem > 3) Y[(size_t)(m0 + 3) * N + n] = __float2bfloat16_rn(a3);
    a4 = k31_warp_sum(a4); if (lane == 0 && mrem > 4) Y[(size_t)(m0 + 4) * N + n] = __float2bfloat16_rn(a4);
    a5 = k31_warp_sum(a5); if (lane == 0 && mrem > 5) Y[(size_t)(m0 + 5) * N + n] = __float2bfloat16_rn(a5);
    a6 = k31_warp_sum(a6); if (lane == 0 && mrem > 6) Y[(size_t)(m0 + 6) * N + n] = __float2bfloat16_rn(a6);
    a7 = k31_warp_sum(a7); if (lane == 0 && mrem > 7) Y[(size_t)(m0 + 7) * N + n] = __float2bfloat16_rn(a7);
}

// Weight-stationary 16-row BF16 GEMM (halves lm_head 293 MB traffic on M = 9..16 suffix/tree verify!).
// grid: ((N + 3) / 4, (M + 15) / 16), block: 128 (requires K % 8 == 0)
extern "C" __global__ __launch_bounds__(128) void k31_bf16_gemm_m16(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 16;
    if (n >= N || m0 >= M) return;

    const int k8 = K >> 3;
    const int mrem = M - m0;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x4_base = reinterpret_cast<const uint4*>(X + (size_t)m0 * K);

    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.f;

    if (mrem >= 16) {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint4 xv = x4_base[(size_t)r * k8 + i];
                acc[r] = k31_fma_bf162_u32(xv.x, wv.x, acc[r]);
                acc[r] = k31_fma_bf162_u32(xv.y, wv.y, acc[r]);
                acc[r] = k31_fma_bf162_u32(xv.z, wv.z, acc[r]);
                acc[r] = k31_fma_bf162_u32(xv.w, wv.w, acc[r]);
            }
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mrem) {
                    const uint4 xv = x4_base[(size_t)r * k8 + i];
                    acc[r] = k31_fma_bf162_u32(xv.x, wv.x, acc[r]);
                    acc[r] = k31_fma_bf162_u32(xv.y, wv.y, acc[r]);
                    acc[r] = k31_fma_bf162_u32(xv.z, wv.z, acc[r]);
                    acc[r] = k31_fma_bf162_u32(xv.w, wv.w, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float v = k31_warp_sum(acc[r]);
        if (lane == 0 && r < mrem) Y[(size_t)(m0 + r) * N + n] = __float2bfloat16_rn(v);
    }
}

// =============================================================================
// MXFP4 (E2M1 + UE8M0 group-32) dequant helper & fallback MoE matmul (for pruned75 / stock MXFP4)
// =============================================================================
__device__ __forceinline__ float k31_e2m1_lut(unsigned nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float k31_ue8m0_to_f32(uint8_t e) {
    const uint32_t bits = (uint32_t)e << 23;
    return __uint_as_float(bits);
}

// MXFP4 matrix-vector multiply for one expert projection: Y[row, n] = sum_k X[row, k] * W_mxfp4[n, k]
// grid: ((N + 3) / 4, total_pairs), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_mxfp4_moe_proj(
        const uint8_t* const* __restrict__ w_ptrs,     // [n_local] -> [N, K/2] packed e2m1
        const uint8_t* const* __restrict__ sc_ptrs,    // [n_local] -> [N, K/32] ue8m0
        const int* __restrict__ topk_ids,
        const __nv_bfloat16* __restrict__ X,           // [M, K] (when src_by_row=1) or [total_pairs, K]
        __nv_bfloat16* __restrict__ Y,                 // [total_pairs, N]
        int total_pairs, int topk, int N, int K, int e0, int e1, int src_by_row) {
    K31_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int pair = blockIdx.y;
    if (n >= N || pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int loc = eid - e0;
    const int xrow = src_by_row ? (pair / topk) : pair;
    const __nv_bfloat16* xr = X + (size_t)xrow * K;
    const uint8_t* wr = w_ptrs[loc] + (size_t)n * (K >> 1);
    const uint8_t* sr = sc_ptrs[loc] + (size_t)n * (K >> 5);
    const int ngrp = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ngrp; g += 32) {
        const float sc = k31_ue8m0_to_f32(sr[g]);
        const uint8_t* wb = wr + g * 16;
        const __nv_bfloat16* xb = xr + g * 32;
        float gsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = wb[i];
            gsum = fmaf(__bfloat162float(xb[2 * i]), k31_e2m1_lut(b & 15u), gsum);
            gsum = fmaf(__bfloat162float(xb[2 * i + 1]), k31_e2m1_lut(b >> 4), gsum);
        }
        acc = fmaf(gsum, sc, acc);
    }
    acc = k31_warp_sum(acc);
    if (lane == 0) Y[(size_t)pair * N + n] = __float2bfloat16_rn(acc);
}
