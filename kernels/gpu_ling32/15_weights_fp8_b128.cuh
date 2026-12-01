// gpu_ling32/15_weights_fp8_b128.cuh: Stock inclusionAI/Ling-3.2-air block-128x128 FP8 (E4M3 + F32 weight_scale_inv)
// kernels — dense GEMV/GEMM, fused gate|up SwiGLU, and routed MoE (decode/verify M<=16 & prefill).
//
// Weight layout ("F128_B128" host permutation in src/ling32/pack.rs):
//   Codes W: per 16-row tile t, per 128-k block b, per 2 halves h (rows 0..7, 8..15), per 32 lanes,
//            two 64-k halves (32 bytes per lane per 128-k block = 2048 B/tile/block, exact 16*128 B).
//   Scales S: F32 [ceil(N/128), ceil(K/128)] (or per-expert [E_local, ceil(N/128), ceil(K/128)]).
//   Because every 16-row tile t lies strictly inside a single 128-row scale block (sb_n = t >> 3),
//   all 16 rows of tile t share ONE scalar F32 scale `S[sb_n * KB + b]` per 128-k block!
//   That makes block-128 FP8 MMA extraordinarily clean and fast on SM121a.

__device__ __forceinline__ void l32_fp8_b128_k128(
        float acc[2][4], const uint8_t* __restrict__ wt_blk, float scale,
        const __half* __restrict__ xa_blk, const __half* __restrict__ xb_blk) {
    float p0[4] = {0.f, 0.f, 0.f, 0.f};
    float p1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const uint4 w0 = l32_ldw4(wt_blk + sub * 1024);
        const uint4 w1 = l32_ldw4(wt_blk + sub * 1024 + 512);
        {
            const uint4 ax0 = l32_lda4(xa_blk + sub * 64);
            const uint4 bx0 = l32_lda4(xb_blk + sub * 64);
            l32_mma_f16(p0, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w0.x), l32_e4m3x2(w0.x >> 16));
            l32_mma_f16(p0, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w0.y), l32_e4m3x2(w0.y >> 16));
            l32_mma_f16(p1, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w1.x), l32_e4m3x2(w1.x >> 16));
            l32_mma_f16(p1, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w1.y), l32_e4m3x2(w1.y >> 16));
        }
        {
            const uint4 ax1 = l32_lda4(xa_blk + sub * 64 + 32);
            const uint4 bx1 = l32_lda4(xb_blk + sub * 64 + 32);
            l32_mma_f16(p0, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w0.z), l32_e4m3x2(w0.z >> 16));
            l32_mma_f16(p0, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w0.w), l32_e4m3x2(w0.w >> 16));
            l32_mma_f16(p1, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w1.z), l32_e4m3x2(w1.z >> 16));
            l32_mma_f16(p1, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w1.w), l32_e4m3x2(w1.w >> 16));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[0][r] = fmaf(p0[r], scale, acc[0][r]);
        acc[1][r] = fmaf(p1[r], scale, acc[1][r]);
    }
}

// =============================================================================
// 1. Block-128 FP8 dense GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (K % 128 == 0, N % 16 == 0)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_gemm(
        const uint8_t* __restrict__ W, const float* __restrict__ S,
        const __half* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    LING32_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const int KB = K >> 7;
    const int sb_n = tile >> 3; // 16-row tile / 8 = 128-row scale block
    const uint8_t* wt = W + (size_t)tile * KB * 2048 + lane * 16;
    const float* sr = S + (size_t)sb_n * KB;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        const float sc = __ldg(sr + b);
        l32_fp8_b128_k128(acc, wt + (size_t)b * 2048, sc, xa + b * 128, xb + b * 128);
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (out_mode == 0) {
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(acc[h][2], acc[h][3]);
        } else if (out_mode == 1) {
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(acc[h][2], acc[h][3]);
        } else if (out_mode == 2) {
            if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid) * N + n]) = __floats2half2_rn(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid + 8) * N + n]) = __floats2half2_rn(acc[h][2], acc[h][3]);
        } else {
            if (va) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(p.x + acc[h][0], p.y + acc[h][1]);
            }
            if (vb) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(p.x + acc[h][2], p.y + acc[h][3]);
            }
        }
    }
}

// =============================================================================
// 2. Block-128 FP8 fused gate|up SwiGLU GEMM (for dense MLPs L0-1 & shared experts L2-42)
//    Note: gate and up have SEPARATE block-128 scale tables (Sg, Su), so half 0 uses Sg[tile/16, b]
//    and half 1 uses Su[tile/16, b] (8 channels per tile -> 16 tiles per 128-row scale block).
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_gu_swiglu(
        const uint8_t* __restrict__ W13, const float* __restrict__ Sg, const float* __restrict__ Su,
        const __half* __restrict__ X, __half* __restrict__ Din,
        int M, int K, int NI, float swiglu_limit) {
    LING32_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.y * 16;
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    const int KB = K >> 7;
    const int sb_n = (tile * 8) >> 7;
    const uint8_t* wt = W13 + (size_t)tile * KB * 2048 + lane * 16;
    const float* sg_r = Sg + (size_t)sb_n * KB;
    const float* su_r = Su + (size_t)sb_n * KB;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        const float scg = __ldg(sg_r + b);
        const float scu = __ldg(su_r + b);
        float p0[4] = {0.f,0.f,0.f,0.f}, p1[4] = {0.f,0.f,0.f,0.f};
        const uint8_t* wb = wt + (size_t)b * 2048;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 w0 = l32_ldw4(wb + sub * 1024);
            const uint4 w1 = l32_ldw4(wb + sub * 1024 + 512);
            const uint4 ax0 = l32_lda4(xa + b * 128 + sub * 64);
            const uint4 ax1 = l32_lda4(xa + b * 128 + sub * 64 + 32);
            const uint4 bx0 = l32_lda4(xb + b * 128 + sub * 64);
            const uint4 bx1 = l32_lda4(xb + b * 128 + sub * 64 + 32);
            l32_mma_f16(p0, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w0.x), l32_e4m3x2(w0.x >> 16));
            l32_mma_f16(p0, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w0.y), l32_e4m3x2(w0.y >> 16));
            l32_mma_f16(p0, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w0.z), l32_e4m3x2(w0.z >> 16));
            l32_mma_f16(p0, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w0.w), l32_e4m3x2(w0.w >> 16));
            l32_mma_f16(p1, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w1.x), l32_e4m3x2(w1.x >> 16));
            l32_mma_f16(p1, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w1.y), l32_e4m3x2(w1.y >> 16));
            l32_mma_f16(p1, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w1.z), l32_e4m3x2(w1.z >> 16));
            l32_mma_f16(p1, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w1.w), l32_e4m3x2(w1.w >> 16));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[0][r] = fmaf(p0[r], scg, acc[0][r]);
            acc[1][r] = fmaf(p1[r], scu, acc[1][r]);
        }
    }
    const int i = tile * 8 + 2 * tig;
    if (va) *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][0], acc[1][0], swiglu_limit),
        l32_swiglu_clamp(acc[0][1], acc[1][1], swiglu_limit));
    if (vb) *reinterpret_cast<__half2*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][2], acc[1][2], swiglu_limit),
        l32_swiglu_clamp(acc[0][3], acc[1][3], swiglu_limit));
}

// =============================================================================
// 3. Block-128 FP8 routed MoE experts — decode/verify (M <= 16, union-of-experts)
//    Supports Expert-Parallel (EP) ownership: `e_local = e - e_start`; skips experts outside `[e_start, e_end)`.
//    Under EP, every expert's 128x128 blocks stay 100% intact across TP=1/2/3/4/6/8!
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_moe_gu_dec(
        const uint8_t* __restrict__ W13, const float* __restrict__ Sg, const float* __restrict__ Su,
        const __half* __restrict__ X, __half* __restrict__ Din,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int e_start, int e_end, int M, int K, int NI, float swiglu_limit) {
    LING32_PDL_ENTRY();
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    if (e < e_start || e >= e_end) return;
    const int el = e - e_start;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 8 >= NI) return;
    const int m0 = blockIdx.z * 16;
    const int KB = K >> 7;
    const int NB_G = (NI + 127) >> 7;
    const int sb_n = (tile * 8) >> 7;
    const size_t e_wstride = (size_t)(NI * 2) * K;
    const size_t e_sstride = (size_t)NB_G * KB;
    const uint8_t* wt = W13 + (size_t)el * e_wstride + (size_t)tile * KB * 2048 + lane * 16;
    const float* sg_r = Sg + (size_t)el * e_sstride + (size_t)sb_n * KB;
    const float* su_r = Su + (size_t)el * e_sstride + (size_t)sb_n * KB;
    const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        const float scg = __ldg(sg_r + b), scu = __ldg(su_r + b);
        float p0[4] = {0.f,0.f,0.f,0.f}, p1[4] = {0.f,0.f,0.f,0.f};
        const uint8_t* wb = wt + (size_t)b * 2048;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 w0 = l32_ldw4(wb + sub * 1024);
            const uint4 w1 = l32_ldw4(wb + sub * 1024 + 512);
            const uint4 ax0 = l32_lda4(xa + b * 128 + sub * 64);
            const uint4 ax1 = l32_lda4(xa + b * 128 + sub * 64 + 32);
            const uint4 bx0 = l32_lda4(xb + b * 128 + sub * 64);
            const uint4 bx1 = l32_lda4(xb + b * 128 + sub * 64 + 32);
            l32_mma_f16(p0, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w0.x), l32_e4m3x2(w0.x >> 16));
            l32_mma_f16(p0, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w0.y), l32_e4m3x2(w0.y >> 16));
            l32_mma_f16(p0, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w0.z), l32_e4m3x2(w0.z >> 16));
            l32_mma_f16(p0, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w0.w), l32_e4m3x2(w0.w >> 16));
            l32_mma_f16(p1, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w1.x), l32_e4m3x2(w1.x >> 16));
            l32_mma_f16(p1, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w1.y), l32_e4m3x2(w1.y >> 16));
            l32_mma_f16(p1, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w1.z), l32_e4m3x2(w1.z >> 16));
            l32_mma_f16(p1, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w1.w), l32_e4m3x2(w1.w >> 16));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[0][r] = fmaf(p0[r], scg, acc[0][r]);
            acc[1][r] = fmaf(p1[r], scu, acc[1][r]);
        }
    }
    const int row0 = slot * M, i = tile * 8 + 2 * tig;
    if (m0 + gid < M) *reinterpret_cast<__half2*>(&Din[(size_t)(row0 + m0 + gid) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][0], acc[1][0], swiglu_limit),
        l32_swiglu_clamp(acc[0][1], acc[1][1], swiglu_limit));
    if (m0 + gid + 8 < M) *reinterpret_cast<__half2*>(&Din[(size_t)(row0 + m0 + gid + 8) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][2], acc[1][2], swiglu_limit),
        l32_swiglu_clamp(acc[0][3], acc[1][3], swiglu_limit));
}

extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_moe_dn_dec(
        const uint8_t* __restrict__ W2, const float* __restrict__ S2,
        const __half* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ idxmap, const int* __restrict__ esel,
        int e_start, int e_end, int M, int K, int N) {
    LING32_PDL_ENTRY();
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.z * 16;
    const int row0 = slot * M;
    if (e < e_start || e >= e_end) {
        // Non-owned expert under EP: zero this rank's slot contribution so AllReduce sums cleanly.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (m0 + gid < M) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid) * N + n]) = make_float2(0.f, 0.f);
            if (m0 + gid + 8 < M) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid + 8) * N + n]) = make_float2(0.f, 0.f);
        }
        return;
    }
    const int el = e - e_start;
    const int KB = K >> 7;
    const int NB_D = (N + 127) >> 7;
    const int sb_n = tile >> 3;
    const uint8_t* wt = W2 + (size_t)el * N * K + (size_t)tile * KB * 2048 + lane * 16;
    const float* sr = S2 + (size_t)el * NB_D * KB + (size_t)sb_n * KB;
    const __half* Xs = Din + (size_t)slot * M * K;
    const int ta = min(m0 + gid, M - 1), tb = min(m0 + gid + 8, M - 1);
    const __half* xa = Xs + (size_t)ta * K + 8 * tig;
    const __half* xb = Xs + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        l32_fp8_b128_k128(acc, wt + (size_t)b * 2048, __ldg(sr + b), xa + b * 128, xb + b * 128);
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (m0 + gid < M) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid) * N + n]) = make_float2(acc[h][0], acc[h][1]);
        if (m0 + gid + 8 < M) *reinterpret_cast<float2*>(&Yf[(size_t)(row0 + m0 + gid + 8) * N + n]) = make_float2(acc[h][2], acc[h][3]);
    }
}

// =============================================================================
// 4. Block-128 FP8 routed MoE experts — wide prefill (device-routed tile schedule)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_moe_gu_pf(
        const uint8_t* __restrict__ W13, const float* __restrict__ Sg, const float* __restrict__ Su,
        const __half* __restrict__ X, __half* __restrict__ Din,
        const int* __restrict__ sorted_tok, const int* __restrict__ tile_e,
        const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        int e_start, int e_end, const int* __restrict__ total_tiles, int K, int NI, float swiglu_limit) {
    LING32_PDL_ENTRY();
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid];
    if (e < e_start || e >= e_end) return;
    const int el = e - e_start;
    const int p0 = tile_off[tid], cnt = tile_cnt[tid];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 8 >= NI) return;
    const int KB = K >> 7, NB_G = (NI + 127) >> 7, sb_n = (tile * 8) >> 7;
    const uint8_t* wt = W13 + (size_t)el * (NI * 2) * K + (size_t)tile * KB * 2048 + lane * 16;
    const float* sg_r = Sg + (size_t)el * NB_G * KB + (size_t)sb_n * KB;
    const float* su_r = Su + (size_t)el * NB_G * KB + (size_t)sb_n * KB;
    const int ra = sorted_tok[p0 + min(gid, cnt - 1)];
    const int rb = sorted_tok[p0 + min(gid + 8, cnt - 1)];
    const __half* xa = X + (size_t)ra * K + 8 * tig;
    const __half* xb = X + (size_t)rb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        const float scg = __ldg(sg_r + b), scu = __ldg(su_r + b);
        float p0a[4] = {0.f,0.f,0.f,0.f}, p1a[4] = {0.f,0.f,0.f,0.f};
        const uint8_t* wb = wt + (size_t)b * 2048;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 w0 = l32_ldw4(wb + sub * 1024);
            const uint4 w1 = l32_ldw4(wb + sub * 1024 + 512);
            const uint4 ax0 = l32_lda4(xa + b * 128 + sub * 64);
            const uint4 ax1 = l32_lda4(xa + b * 128 + sub * 64 + 32);
            const uint4 bx0 = l32_lda4(xb + b * 128 + sub * 64);
            const uint4 bx1 = l32_lda4(xb + b * 128 + sub * 64 + 32);
            l32_mma_f16(p0a, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w0.x), l32_e4m3x2(w0.x >> 16));
            l32_mma_f16(p0a, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w0.y), l32_e4m3x2(w0.y >> 16));
            l32_mma_f16(p0a, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w0.z), l32_e4m3x2(w0.z >> 16));
            l32_mma_f16(p0a, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w0.w), l32_e4m3x2(w0.w >> 16));
            l32_mma_f16(p1a, ax0.x, bx0.x, ax0.y, bx0.y, l32_e4m3x2(w1.x), l32_e4m3x2(w1.x >> 16));
            l32_mma_f16(p1a, ax0.z, bx0.z, ax0.w, bx0.w, l32_e4m3x2(w1.y), l32_e4m3x2(w1.y >> 16));
            l32_mma_f16(p1a, ax1.x, bx1.x, ax1.y, bx1.y, l32_e4m3x2(w1.z), l32_e4m3x2(w1.z >> 16));
            l32_mma_f16(p1a, ax1.z, bx1.z, ax1.w, bx1.w, l32_e4m3x2(w1.w), l32_e4m3x2(w1.w >> 16));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[0][r] = fmaf(p0a[r], scg, acc[0][r]);
            acc[1][r] = fmaf(p1a[r], scu, acc[1][r]);
        }
    }
    const int i = tile * 8 + 2 * tig;
    if (gid < cnt) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][0], acc[1][0], swiglu_limit),
        l32_swiglu_clamp(acc[0][1], acc[1][1], swiglu_limit));
    if (gid + 8 < cnt) *reinterpret_cast<__half2*>(&Din[(size_t)(p0 + gid + 8) * NI + i]) = __floats2half2_rn(
        l32_swiglu_clamp(acc[0][2], acc[1][2], swiglu_limit),
        l32_swiglu_clamp(acc[0][3], acc[1][3], swiglu_limit));
}

extern "C" __global__ __launch_bounds__(128) void ling32_fp8_b128_moe_dn_pf(
        const uint8_t* __restrict__ W2, const float* __restrict__ S2,
        const __half* __restrict__ Din, float* __restrict__ Yf,
        const int* __restrict__ tile_e, const int* __restrict__ tile_off, const int* __restrict__ tile_cnt,
        int e_start, int e_end, const int* __restrict__ total_tiles, int K, int N) {
    LING32_PDL_ENTRY();
    const int tid = blockIdx.y;
    if (tid >= total_tiles[0]) return;
    const int e = tile_e[tid], p0 = tile_off[tid], cnt = tile_cnt[tid];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;
    if (e < e_start || e >= e_end) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (gid < cnt) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(0.f, 0.f);
            if (gid + 8 < cnt) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(0.f, 0.f);
        }
        return;
    }
    const int el = e - e_start;
    const int KB = K >> 7, NB_D = (N + 127) >> 7, sb_n = tile >> 3;
    const uint8_t* wt = W2 + (size_t)el * N * K + (size_t)tile * KB * 2048 + lane * 16;
    const float* sr = S2 + (size_t)el * NB_D * KB + (size_t)sb_n * KB;
    const int pa = p0 + min(gid, cnt - 1), pb = p0 + min(gid + 8, cnt - 1);
    const __half* xa = Din + (size_t)pa * K + 8 * tig;
    const __half* xb = Din + (size_t)pb * K + 8 * tig;

    float acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    for (int b = 0; b < KB; ++b) {
        l32_fp8_b128_k128(acc, wt + (size_t)b * 2048, __ldg(sr + b), xa + b * 128, xb + b * 128);
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (gid < cnt) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid) * N + n]) = make_float2(acc[h][0], acc[h][1]);
        if (gid + 8 < cnt) *reinterpret_cast<float2*>(&Yf[(size_t)(p0 + gid + 8) * N + n]) = make_float2(acc[h][2], acc[h][3]);
    }
}
