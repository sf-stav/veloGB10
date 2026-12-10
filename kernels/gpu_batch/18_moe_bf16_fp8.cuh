// =============================================================================
// gpu_batch/18_moe_bf16_fp8.cuh — High-performance tile-grouped SM121a HMMA
// (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) MoE kernels for
// stock BF16 (`W::Bf16`) and stock 128x128 block-scaled FP8 (`W::Fp8Blk`).
//
// Works uniformly across decode (B=1), DWarp/MTP verify (B=2..MAX_VERIFY),
// wide prefill (B=17..CHUNK_M), TP=1, and 2D (EP x IT) TP=2..8:
//   1. `moe_dense_build_tiles_b`: groups (tok, k_slot) pairs with e in [e0, e1)
//      into <=16-token tiles per local expert (CUDA-graph safe, fixed grid).
//   2. `moe_bf16_gu_silu_b` / `moe_fp8blk_gu_silu_b`: 2-pass fused Gate + Up +
//      SiLU*Up using 8 KiB smem and 0 PTX `.local` spills; writes contiguous
//      tile-ordered BF16 activations `act_buf[sorted_idx, mi]`.
//   3. `moe_bf16_down_b` / `moe_fp8blk_down_b`: Down projection writing unrounded
//      FP32 results to `pair_out[pair_pos, H]` (zero atomics, 100% deterministic).
//   4. `moe_dense_reduce_pairs_b`: fixed-order j=0..K-1 weighted FP32 sum over
//      local experts e in [e0, e1) -> BF16 `out[b, H]` (zero memset needed).
// =============================================================================

#define DMOE_MAX_E 512

extern "C" __global__ void moe_dense_build_tiles_b(
    const int* __restrict__ ids,      // [B * K]
    int* __restrict__ sorted_tok,     // [B * K]
    int* __restrict__ pair_pos,       // [B * K]
    int* __restrict__ tile_e,         // [max_tiles]
    int* __restrict__ tile_off,       // [max_tiles]
    int* __restrict__ tile_cnt,       // [max_tiles]
    int* __restrict__ total_tiles,    // [1]
    int B, int K, int e0, int e1
) {
    __shared__ int s_cnt[DMOE_MAX_E];
    __shared__ int s_off[DMOE_MAX_E];
    __shared__ int s_cur[DMOE_MAX_E];
    __shared__ int s_toff[DMOE_MAX_E];

    const int tid = threadIdx.x;
    const int e_span = e1 - e0;
    const int P = B * K;

    for (int e = tid; e < e_span; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += blockDim.x) {
        int e = ids[p];
        if (e >= e0 && e < e1) atomicAdd(&s_cnt[e - e0], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < e_span; e++) {
            int c = s_cnt[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_toff[e] = toff;
            off += c;
            toff += (c + 15) >> 4;
        }
        *total_tiles = toff;
    }
    __syncthreads();

    for (int e = tid; e < e_span; e += blockDim.x) {
        int c = s_cnt[e];
        int nt = (c + 15) >> 4;
        int t0 = s_toff[e];
        int o0 = s_off[e];
        for (int ti = 0; ti < nt; ti++) {
            int rem = c - (ti << 4);
            tile_e[t0 + ti]   = e;
            tile_off[t0 + ti] = o0 + (ti << 4);
            tile_cnt[t0 + ti] = rem < 16 ? rem : 16;
        }
    }

    for (int p = tid; p < P; p += blockDim.x) {
        int e = ids[p];
        if (e >= e0 && e < e1) {
            int pos = atomicAdd(&s_cur[e - e0], 1);
            sorted_tok[pos] = p / K;
            pair_pos[pos]   = p;
        }
    }
}

// Helper: 8-warp reduction over `sh[2048]` matching `mma_epilogue_prescaled`'s exact fixed order
// and lane-to-(r_local, n) mapping. Each thread receives its single reduced FP32 element `v`
// for `(r_local = g + (i>=2?8:0), n = sub*8 + 2*t + (i&1))`.
__device__ __forceinline__ float dmoe_reduce_mma(
    float* __restrict__ sh,
    const float acc0[4], const float acc1[4],
    int warp, int lane, int cnt
) {
    sh[0 * 256 + warp * 32 + lane] = acc0[0];
    sh[1 * 256 + warp * 32 + lane] = acc0[1];
    sh[2 * 256 + warp * 32 + lane] = acc0[2];
    sh[3 * 256 + warp * 32 + lane] = acc0[3];
    if (cnt > 8) {
        sh[4 * 256 + warp * 32 + lane] = acc1[0];
        sh[5 * 256 + warp * 32 + lane] = acc1[1];
        sh[6 * 256 + warp * 32 + lane] = acc1[2];
        sh[7 * 256 + warp * 32 + lane] = acc1[3];
    }
    __syncthreads();

    const int rlane = threadIdx.x & 31;
    const int rslot = threadIdx.x >> 5;
    float v = 0.0f;
    if (rslot < 4 || cnt > 8) {
        #pragma unroll
        for (int w = 0; w < MMA_NW; w++) v += sh[rslot * 256 + w * 32 + rlane];
    }
    return v;
}

// =============================================================================
// 1. Stock BF16 MoE: Fused Gate + Up + SiLU*Up (`moe_bf16_gu_silu_b`)
//    gate_up: [e_span, 2*I, H] row-major BF16 (0..I = gate, I..2I = up)
//    x:       [B, H] row-major (= [H, B] col-major) BF16
//    act_buf: [P, I] row-major BF16 indexed by sorted_idx = tile_off + n
//    Grid:    (max_tiles, I / 16, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_bf16_gu_silu_b(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int r_tile = blockIdx.y;
    const int r0     = r_tile << 4;
    const int eloc   = tile_e[tidx];
    const int off    = tile_off[tidx];
    const int cnt    = tile_cnt[tidx];
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int nblk   = H >> 4;

    __shared__ int   s_tok[16];
    __shared__ float sh[MMA_SMEM];
    if (threadIdx.x < 16) {
        s_tok[threadIdx.x] = sorted_tok[off + (threadIdx.x < cnt ? threadIdx.x : 0)];
    }
    __syncthreads();

    const long long xr0 = (long long)s_tok[g]     * H;
    const long long xr1 = (long long)s_tok[g + 8] * H;
    const __nv_bfloat16* W_exp = gate_up + (long long)eloc * (2 * I) * H;

    // Pass 1: Gate projection [r0..r0+15, H]
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* Wg_lo = W_exp + (long long)(r0 + g)     * H;
    const __nv_bfloat16* Wg_hi = W_exp + (long long)(r0 + g + 8) * H;
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        const int col = kb << 4;
        const uint32_t* Wlo = reinterpret_cast<const uint32_t*>(Wg_lo + col);
        const uint32_t* Whi = reinterpret_cast<const uint32_t*>(Wg_hi + col);
        uint32_t ra[4] = { Wlo[t], Whi[t], Wlo[t + 4], Whi[t + 4] };
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(x + xr0 + col);
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(acc0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(x + xr1 + col);
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(acc1, ra, rb1);
        }
    }
    const float g_val = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);
    __syncthreads();

    // Pass 2: Up projection [I + r0 .. I + r0 + 15, H]
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.f;
    const __nv_bfloat16* Wu_lo = W_exp + (long long)(I + r0 + g)     * H;
    const __nv_bfloat16* Wu_hi = W_exp + (long long)(I + r0 + g + 8) * H;
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        const int col = kb << 4;
        const uint32_t* Wlo = reinterpret_cast<const uint32_t*>(Wu_lo + col);
        const uint32_t* Whi = reinterpret_cast<const uint32_t*>(Wu_hi + col);
        uint32_t ra[4] = { Wlo[t], Whi[t], Wlo[t + 4], Whi[t + 4] };
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(x + xr0 + col);
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(acc0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(x + xr1 + col);
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(acc1, ra, rb1);
        }
    }
    const float u_val = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);

    const int rlane   = threadIdx.x & 31;
    const int rslot   = threadIdx.x >> 5;
    const int rg      = rlane >> 2;
    const int rt      = rlane & 3;
    const int sub     = rslot >> 2;
    const int ri      = rslot & 3;
    const int r_local = rg + ((ri >= 2) ? 8 : 0);
    const int n       = sub * 8 + 2 * rt + (ri & 1);
    if (n < cnt && (r0 + r_local) < I) {
        act_buf[(long long)(off + n) * I + r0 + r_local] = f2b(silu_f(g_val) * u_val);
    }
}

// =============================================================================
// 2. Stock BF16 MoE: Down Projection (`moe_bf16_down_b`)
//    down:     [e_span, H, I] row-major BF16
//    act_buf:  [P, I] contiguous tile-ordered BF16
//    pair_out: [B*K, H] FP32 indexed by original pair_pos (zero atomics!)
//    Grid:     (max_tiles, H / 16, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_bf16_down_b(
    const __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int r_tile = blockIdx.y;
    const int r0     = r_tile << 4;
    const int eloc   = tile_e[tidx];
    const int off    = tile_off[tidx];
    const int cnt    = tile_cnt[tidx];
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int nblk   = I >> 4;

    __shared__ float sh[MMA_SMEM];
    const long long xr0 = (long long)(off + (g     < cnt ? g     : 0)) * I;
    const long long xr1 = (long long)(off + (g + 8 < cnt ? g + 8 : 0)) * I;
    const __nv_bfloat16* W_exp = down + (long long)eloc * H * I;
    const __nv_bfloat16* Wd_lo = W_exp + (long long)(r0 + g)     * I;
    const __nv_bfloat16* Wd_hi = W_exp + (long long)(r0 + g + 8) * I;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        const int col = kb << 4;
        const uint32_t* Wlo = reinterpret_cast<const uint32_t*>(Wd_lo + col);
        const uint32_t* Whi = reinterpret_cast<const uint32_t*>(Wd_hi + col);
        uint32_t ra[4] = { Wlo[t], Whi[t], Wlo[t + 4], Whi[t + 4] };
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(act_buf + xr0 + col);
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(acc0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(act_buf + xr1 + col);
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(acc1, ra, rb1);
        }
    }
    const float v = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);

    const int rlane   = threadIdx.x & 31;
    const int rslot   = threadIdx.x >> 5;
    const int rg      = rlane >> 2;
    const int rt      = rlane & 3;
    const int sub     = rslot >> 2;
    const int ri      = rslot & 3;
    const int r_local = rg + ((ri >= 2) ? 8 : 0);
    const int n       = sub * 8 + 2 * rt + (ri & 1);
    if (n < cnt && (r0 + r_local) < H) {
        const int pp = pair_pos[off + n];
        pair_out[(long long)pp * H + r0 + r_local] = v;
    }
}

// =============================================================================
// 1b. Stock BF16 MoE Decode/Verify: Vectorized 128-bit `uint4` Warp-per-Row
//     Fused Gate + Up + SiLU*Up (`moe_bf16_vec_gu_silu_b`)
//     Matches `gemm_bf16_vec_b` (~250+ GB/s on GB10 LPDDR5X vs ~135 GB/s strided HMMA):
//     1 warp (32 lanes) per output row (4 rows/block), 512B coalesced `uint4` bursts
//     reading `x` ONCE for both Gate & Up, zero smem, zero `__syncthreads()`, zero spills,
//     and 0.000000e0 bit-exact batch-invariant across all `cnt = 1..16`!
//     Requires `H % 8 == 0 && I % 4 == 0`.
//     Grid: (max_tiles, I / 4, 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void moe_bf16_vec_gu_silu_b(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.y * 4 + warp;
    if (r >= I) return;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];
    const int k_u4 = H >> 3;

    const uint4* Wg = reinterpret_cast<const uint4*>(gate_up + ((long long)eloc * (2 * I) + r) * H);
    const uint4* Wu = reinterpret_cast<const uint4*>(gate_up + ((long long)eloc * (2 * I) + I + r) * H);
    const uint4* X8 = reinterpret_cast<const uint4*>(x);

    if (cnt == 1) {
        const uint4* X0 = X8 + (long long)sorted_tok[off] * k_u4;
        float g0 = 0.f, u0 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 xv = X0[k];
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
            const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
            const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
            const float xf0 = b2f(x0.x), xf1 = b2f(x0.y), xf2 = b2f(x1.x), xf3 = b2f(x1.y);
            const float xf4 = b2f(x2.x), xf5 = b2f(x2.y), xf6 = b2f(x3.x), xf7 = b2f(x3.y);

            const uint4 gv = Wg[k];
            const __nv_bfloat162 gw0 = *reinterpret_cast<const __nv_bfloat162*>(&gv.x);
            const __nv_bfloat162 gw1 = *reinterpret_cast<const __nv_bfloat162*>(&gv.y);
            const __nv_bfloat162 gw2 = *reinterpret_cast<const __nv_bfloat162*>(&gv.z);
            const __nv_bfloat162 gw3 = *reinterpret_cast<const __nv_bfloat162*>(&gv.w);
            g0 += b2f(gw0.x) * xf0 + b2f(gw0.y) * xf1 + b2f(gw1.x) * xf2 + b2f(gw1.y) * xf3
                + b2f(gw2.x) * xf4 + b2f(gw2.y) * xf5 + b2f(gw3.x) * xf6 + b2f(gw3.y) * xf7;

            const uint4 uv = Wu[k];
            const __nv_bfloat162 uw0 = *reinterpret_cast<const __nv_bfloat162*>(&uv.x);
            const __nv_bfloat162 uw1 = *reinterpret_cast<const __nv_bfloat162*>(&uv.y);
            const __nv_bfloat162 uw2 = *reinterpret_cast<const __nv_bfloat162*>(&uv.z);
            const __nv_bfloat162 uw3 = *reinterpret_cast<const __nv_bfloat162*>(&uv.w);
            u0 += b2f(uw0.x) * xf0 + b2f(uw0.y) * xf1 + b2f(uw1.x) * xf2 + b2f(uw1.y) * xf3
                + b2f(uw2.x) * xf4 + b2f(uw2.y) * xf5 + b2f(uw3.x) * xf6 + b2f(uw3.y) * xf7;
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, s);
            u0 += __shfl_down_sync(0xFFFFFFFFu, u0, s);
        }
        if (lane == 0) {
            act_buf[(long long)off * I + r] = f2b(silu_f(g0) * u0);
        }
        return;
    }

    for (int n0 = 0; n0 < cnt; n0 += 4) {
        const int nr = min(4, cnt - n0);
        const int t0 = sorted_tok[off + n0];
        const int t1 = (nr > 1) ? sorted_tok[off + n0 + 1] : t0;
        const int t2 = (nr > 2) ? sorted_tok[off + n0 + 2] : t0;
        const int t3 = (nr > 3) ? sorted_tok[off + n0 + 3] : t0;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 gv = Wg[k];
            const __nv_bfloat162 gw0 = *reinterpret_cast<const __nv_bfloat162*>(&gv.x);
            const __nv_bfloat162 gw1 = *reinterpret_cast<const __nv_bfloat162*>(&gv.y);
            const __nv_bfloat162 gw2 = *reinterpret_cast<const __nv_bfloat162*>(&gv.z);
            const __nv_bfloat162 gw3 = *reinterpret_cast<const __nv_bfloat162*>(&gv.w);
            const float gf0 = b2f(gw0.x), gf1 = b2f(gw0.y), gf2 = b2f(gw1.x), gf3 = b2f(gw1.y);
            const float gf4 = b2f(gw2.x), gf5 = b2f(gw2.y), gf6 = b2f(gw3.x), gf7 = b2f(gw3.y);

            const uint4 uv = Wu[k];
            const __nv_bfloat162 uw0 = *reinterpret_cast<const __nv_bfloat162*>(&uv.x);
            const __nv_bfloat162 uw1 = *reinterpret_cast<const __nv_bfloat162*>(&uv.y);
            const __nv_bfloat162 uw2 = *reinterpret_cast<const __nv_bfloat162*>(&uv.z);
            const __nv_bfloat162 uw3 = *reinterpret_cast<const __nv_bfloat162*>(&uv.w);
            const float uf0 = b2f(uw0.x), uf1 = b2f(uw0.y), uf2 = b2f(uw1.x), uf3 = b2f(uw1.y);
            const float uf4 = b2f(uw2.x), uf5 = b2f(uw2.y), uf6 = b2f(uw3.x), uf7 = b2f(uw3.y);

            auto acc_tok = [&](float& ga, float& ua, int tok) {
                const uint4 xv = X8[(long long)tok * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                const float xf0 = b2f(x0.x), xf1 = b2f(x0.y), xf2 = b2f(x1.x), xf3 = b2f(x1.y);
                const float xf4 = b2f(x2.x), xf5 = b2f(x2.y), xf6 = b2f(x3.x), xf7 = b2f(x3.y);
                ga += gf0 * xf0 + gf1 * xf1 + gf2 * xf2 + gf3 * xf3
                    + gf4 * xf4 + gf5 * xf5 + gf6 * xf6 + gf7 * xf7;
                ua += uf0 * xf0 + uf1 * xf1 + uf2 * xf2 + uf3 * xf3
                    + uf4 * xf4 + uf5 * xf5 + uf6 * xf6 + uf7 * xf7;
            };
            acc_tok(g0, u0, t0);
            if (nr > 1) acc_tok(g1, u1, t1);
            if (nr > 2) acc_tok(g2, u2, t2);
            if (nr > 3) acc_tok(g3, u3, t3);
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, s); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, s);
            if (nr > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, s); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, s); }
            if (nr > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, s); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, s); }
            if (nr > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, s); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, s); }
        }
        if (lane == 0) {
            act_buf[(long long)(off + n0 + 0) * I + r] = f2b(silu_f(g0) * u0);
            if (nr > 1) act_buf[(long long)(off + n0 + 1) * I + r] = f2b(silu_f(g1) * u1);
            if (nr > 2) act_buf[(long long)(off + n0 + 2) * I + r] = f2b(silu_f(g2) * u2);
            if (nr > 3) act_buf[(long long)(off + n0 + 3) * I + r] = f2b(silu_f(g3) * u3);
        }
    }
}

// =============================================================================
// 2b. Stock BF16 MoE Decode/Verify: Vectorized 128-bit `uint4` Warp-per-Row
//     Down Projection (`moe_bf16_vec_down_b`)
//     Requires `I % 8 == 0 && H % 4 == 0`.
//     Grid: (max_tiles, H / 4, 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void moe_bf16_vec_down_b(
    const __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.y * 4 + warp;
    if (r >= H) return;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];
    const int k_u4 = I >> 3;

    const uint4* Wd = reinterpret_cast<const uint4*>(down + ((long long)eloc * H + r) * I);
    const uint4* A8 = reinterpret_cast<const uint4*>(act_buf);

    if (cnt == 1) {
        const uint4* A0 = A8 + (long long)off * k_u4;
        float a0 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 wv = Wd[k];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const uint4 av = A0[k];
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&av.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&av.y);
            const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&av.z);
            const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&av.w);
            a0 += b2f(w0.x) * b2f(x0.x) + b2f(w0.y) * b2f(x0.y) + b2f(w1.x) * b2f(x1.x) + b2f(w1.y) * b2f(x1.y)
                + b2f(w2.x) * b2f(x2.x) + b2f(w2.y) * b2f(x2.y) + b2f(w3.x) * b2f(x3.x) + b2f(w3.y) * b2f(x3.y);
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
        if (lane == 0) {
            pair_out[(long long)pair_pos[off] * H + r] = a0;
        }
        return;
    }

    for (int n0 = 0; n0 < cnt; n0 += 4) {
        const int nr = min(4, cnt - n0);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 wv = Wd[k];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float f0 = b2f(w0.x), f1 = b2f(w0.y), f2 = b2f(w1.x), f3 = b2f(w1.y);
            const float f4 = b2f(w2.x), f5 = b2f(w2.y), f6 = b2f(w3.x), f7 = b2f(w3.y);
            auto acc_a = [&](float& acc, int row) {
                const uint4 av = A8[(long long)row * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&av.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&av.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&av.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&av.w);
                acc += f0 * b2f(x0.x) + f1 * b2f(x0.y) + f2 * b2f(x1.x) + f3 * b2f(x1.y)
                     + f4 * b2f(x2.x) + f5 * b2f(x2.y) + f6 * b2f(x3.x) + f7 * b2f(x3.y);
            };
            acc_a(a0, off + n0 + 0);
            if (nr > 1) acc_a(a1, off + n0 + 1);
            if (nr > 2) acc_a(a2, off + n0 + 2);
            if (nr > 3) acc_a(a3, off + n0 + 3);
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
            if (nr > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
            if (nr > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, s);
            if (nr > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, s);
        }
        if (lane == 0) {
            pair_out[(long long)pair_pos[off + n0 + 0] * H + r] = a0;
            if (nr > 1) pair_out[(long long)pair_pos[off + n0 + 1] * H + r] = a1;
            if (nr > 2) pair_out[(long long)pair_pos[off + n0 + 2] * H + r] = a2;
            if (nr > 3) pair_out[(long long)pair_pos[off + n0 + 3] * H + r] = a3;
        }
    }
}

// =============================================================================
// 3. Stock 128x128 Block-FP8 MoE: Fused Gate + Up + SiLU*Up (`moe_fp8blk_gu_silu_b`)
//    Wt:       MMA-repacked 16x16 FP8 tiles for stacked [e_span * 2*I, H]
//    BlkScale: [e_span * 2*(I/128), H/128] FP32 scale_inv (w = code * scale_inv)
//    Requires H % 128 == 0 && I % 128 == 0 (holds for Qwen4 TP=1,2,3,4,6,8).
//    Grid:     (max_tiles, I / 16, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_fp8blk_gu_silu_b(
    const uint8_t* __restrict__ Wt,
    const float* __restrict__ BlkScale,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int r_tile = blockIdx.y;
    const int r0     = r_tile << 4;
    const int eloc   = tile_e[tidx];
    const int off    = tile_off[tidx];
    const int cnt    = tile_cnt[tidx];
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int nblk   = H >> 4;
    const int nkbb   = H >> 7;
    const int mi_t   = I >> 4;

    __shared__ int   s_tok[16];
    __shared__ float sh[MMA_SMEM];
    if (threadIdx.x < 16) {
        s_tok[threadIdx.x] = sorted_tok[off + (threadIdx.x < cnt ? threadIdx.x : 0)];
    }
    __syncthreads();

    const long long xr0 = (long long)s_tok[g]     * H;
    const long long xr1 = (long long)s_tok[g + 8] * H;
    const uint2* Wt64   = reinterpret_cast<const uint2*>(Wt);

    // Pass 1: Gate tile mt_g
    const int mt_g   = eloc * (2 * mi_t) + r_tile;
    const int band_g = mt_g >> 3;
    float acc0[4]  = {0.f, 0.f, 0.f, 0.f};
    float acc1[4]  = {0.f, 0.f, 0.f, 0.f};
    float accb0[4] = {0.f, 0.f, 0.f, 0.f};
    float accb1[4] = {0.f, 0.f, 0.f, 0.f};
    int kbb = 0;
    float s = BlkScale[(long long)band_g * nkbb];
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        if ((kb >> 3) != kbb) {
            acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
            acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
            accb0[0] = accb0[1] = accb0[2] = accb0[3] = 0.f;
            if (cnt > 8) {
                acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
                acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
                accb1[0] = accb1[1] = accb1[2] = accb1[3] = 0.f;
            }
            kbb = kb >> 3;
            s = BlkScale[(long long)band_g * nkbb + kbb];
        }
        const long long tile = (long long)mt_g * nblk + kb;
        const uint2 w8 = Wt64[tile * 32 + lane];
        uint32_t ra[4];
        ra[0] = fp8_pair_bf16(w8.x,       w8.x >>  8);
        ra[1] = fp8_pair_bf16(w8.x >> 16, w8.x >> 24);
        ra[2] = fp8_pair_bf16(w8.y,       w8.y >>  8);
        ra[3] = fp8_pair_bf16(w8.y >> 16, w8.y >> 24);
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(x + xr0 + (kb << 4));
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(accb0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(x + xr1 + (kb << 4));
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(accb1, ra, rb1);
        }
    }
    acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
    acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
    if (cnt > 8) {
        acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
        acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
    }
    const float g_val = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);
    __syncthreads();

    // Pass 2: Up tile mt_u = mt_g + mi_t
    const int mt_u   = mt_g + mi_t;
    const int band_u = mt_u >> 3;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.f;
    accb0[0] = accb0[1] = accb0[2] = accb0[3] = 0.f;
    accb1[0] = accb1[1] = accb1[2] = accb1[3] = 0.f;
    kbb = 0;
    s = BlkScale[(long long)band_u * nkbb];
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        if ((kb >> 3) != kbb) {
            acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
            acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
            accb0[0] = accb0[1] = accb0[2] = accb0[3] = 0.f;
            if (cnt > 8) {
                acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
                acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
                accb1[0] = accb1[1] = accb1[2] = accb1[3] = 0.f;
            }
            kbb = kb >> 3;
            s = BlkScale[(long long)band_u * nkbb + kbb];
        }
        const long long tile = (long long)mt_u * nblk + kb;
        const uint2 w8 = Wt64[tile * 32 + lane];
        uint32_t ra[4];
        ra[0] = fp8_pair_bf16(w8.x,       w8.x >>  8);
        ra[1] = fp8_pair_bf16(w8.x >> 16, w8.x >> 24);
        ra[2] = fp8_pair_bf16(w8.y,       w8.y >>  8);
        ra[3] = fp8_pair_bf16(w8.y >> 16, w8.y >> 24);
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(x + xr0 + (kb << 4));
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(accb0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(x + xr1 + (kb << 4));
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(accb1, ra, rb1);
        }
    }
    acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
    acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
    if (cnt > 8) {
        acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
        acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
    }
    const float u_val = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);

    const int rlane   = threadIdx.x & 31;
    const int rslot   = threadIdx.x >> 5;
    const int rg      = rlane >> 2;
    const int rt      = rlane & 3;
    const int sub     = rslot >> 2;
    const int ri      = rslot & 3;
    const int r_local = rg + ((ri >= 2) ? 8 : 0);
    const int n       = sub * 8 + 2 * rt + (ri & 1);
    if (n < cnt && (r0 + r_local) < I) {
        act_buf[(long long)(off + n) * I + r0 + r_local] = f2b(silu_f(g_val) * u_val);
    }
}

// =============================================================================
// 4. Stock 128x128 Block-FP8 MoE: Down Projection (`moe_fp8blk_down_b`)
//    Wt:       MMA-repacked 16x16 FP8 tiles for stacked [e_span * H, I]
//    BlkScale: [e_span * (H/128), I/128] FP32 scale_inv
//    Grid:     (max_tiles, H / 16, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void moe_fp8blk_down_b(
    const uint8_t* __restrict__ Wt,
    const float* __restrict__ BlkScale,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int r_tile = blockIdx.y;
    const int r0     = r_tile << 4;
    const int eloc   = tile_e[tidx];
    const int off    = tile_off[tidx];
    const int cnt    = tile_cnt[tidx];
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int nblk   = I >> 4;
    const int nkbb   = I >> 7;
    const int h_t    = H >> 4;

    __shared__ float sh[MMA_SMEM];
    const long long xr0 = (long long)(off + (g     < cnt ? g     : 0)) * I;
    const long long xr1 = (long long)(off + (g + 8 < cnt ? g + 8 : 0)) * I;
    const uint2* Wt64   = reinterpret_cast<const uint2*>(Wt);

    const int mt_d   = eloc * h_t + r_tile;
    const int band_d = mt_d >> 3;
    float acc0[4]  = {0.f, 0.f, 0.f, 0.f};
    float acc1[4]  = {0.f, 0.f, 0.f, 0.f};
    float accb0[4] = {0.f, 0.f, 0.f, 0.f};
    float accb1[4] = {0.f, 0.f, 0.f, 0.f};
    int kbb = 0;
    float s = BlkScale[(long long)band_d * nkbb];
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        if ((kb >> 3) != kbb) {
            acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
            acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
            accb0[0] = accb0[1] = accb0[2] = accb0[3] = 0.f;
            if (cnt > 8) {
                acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
                acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
                accb1[0] = accb1[1] = accb1[2] = accb1[3] = 0.f;
            }
            kbb = kb >> 3;
            s = BlkScale[(long long)band_d * nkbb + kbb];
        }
        const long long tile = (long long)mt_d * nblk + kb;
        const uint2 w8 = Wt64[tile * 32 + lane];
        uint32_t ra[4];
        ra[0] = fp8_pair_bf16(w8.x,       w8.x >>  8);
        ra[1] = fp8_pair_bf16(w8.x >> 16, w8.x >> 24);
        ra[2] = fp8_pair_bf16(w8.y,       w8.y >>  8);
        ra[3] = fp8_pair_bf16(w8.y >> 16, w8.y >> 24);
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(act_buf + xr0 + (kb << 4));
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(accb0, ra, rb0);
        if (cnt > 8) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(act_buf + xr1 + (kb << 4));
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(accb1, ra, rb1);
        }
    }
    acc0[0] += accb0[0] * s; acc0[1] += accb0[1] * s;
    acc0[2] += accb0[2] * s; acc0[3] += accb0[3] * s;
    if (cnt > 8) {
        acc1[0] += accb1[0] * s; acc1[1] += accb1[1] * s;
        acc1[2] += accb1[2] * s; acc1[3] += accb1[3] * s;
    }
    const float v = dmoe_reduce_mma(sh, acc0, acc1, warp, lane, cnt);

    const int rlane   = threadIdx.x & 31;
    const int rslot   = threadIdx.x >> 5;
    const int rg      = rlane >> 2;
    const int rt      = rlane & 3;
    const int sub     = rslot >> 2;
    const int ri      = rslot & 3;
    const int r_local = rg + ((ri >= 2) ? 8 : 0);
    const int n       = sub * 8 + 2 * rt + (ri & 1);
    if (n < cnt && (r0 + r_local) < H) {
        const int pp = pair_pos[off + n];
        pair_out[(long long)pp * H + r0 + r_local] = v;
    }
}

// =============================================================================
// 5. Shared Deterministic FP32 Combine (`moe_dense_reduce_pairs_b`)
//    Sums local experts (e in [e0, e1)) in fixed j=0..K-1 order -> BF16 `out[b, H]`.
//    Zero memset needed, zero atomics, identical rounding boundary across runs.
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void moe_dense_reduce_pairs_b(
    const float* __restrict__ pair_out,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int H, int K, int B, int e0, int e1
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * H) return;
    const int b = (int)(idx / H);
    const int r = (int)(idx - (long long)b * H);
    const int base = b * K;
    float sum = 0.0f;
    for (int j = 0; j < K; j++) {
        const int e = ids[base + j];
        if (e >= e0 && e < e1) {
            sum += wts[base + j] * pair_out[(long long)(base + j) * H + r];
        }
    }
    out[idx] = f2b(sum);
}

// =============================================================================
// 6. Native SM121a FP8 (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
//    Prefill MoE kernels for `W::Fp8Blk` (Zero extra VRAM — repacks existing
//    16x16 `Wt` tiles warp-internally via 10-op shfl+prmt, and cooperatively
//    quantizes each 128-K activation span ONCE into 2.1 KiB SMEM for 128 rows
//    x Gate+Up!).
//    Grid: gu_silu -> (max_tiles, I / 128, 1), down -> (max_tiles, H / 128, 1)
//    Block: (256, 1, 1) (8 warps = 8 x 16-row tiles = 1 full 128-row scale band)
// =============================================================================
__device__ __forceinline__ void fp8_k16_to_k32_afrag(
    uint2 wa, uint2 wb, int t, int lane, unsigned a[4]
) {
    const int d  = (t < 2) ? t : (t - 4);
    const int L0 = lane + d;
    const int L1 = lane + d + 1;
    const unsigned msk = 0xFFFFFFFFu;
    const unsigned s0 = __shfl_sync(msk, wa.x, L0);
    const unsigned s1 = __shfl_sync(msk, wa.x, L1);
    const unsigned s2 = __shfl_sync(msk, wa.y, L0);
    const unsigned s3 = __shfl_sync(msk, wa.y, L1);
    const unsigned s4 = __shfl_sync(msk, wb.x, L0);
    const unsigned s5 = __shfl_sync(msk, wb.x, L1);
    const unsigned s6 = __shfl_sync(msk, wb.y, L0);
    const unsigned s7 = __shfl_sync(msk, wb.y, L1);
    if (t < 2) {
        a[0] = __byte_perm(s0, s1, 0x5410);
        a[1] = __byte_perm(s0, s1, 0x7632);
        a[2] = __byte_perm(s4, s5, 0x5410);
        a[3] = __byte_perm(s4, s5, 0x7632);
    } else {
        a[0] = __byte_perm(s2, s3, 0x5410);
        a[1] = __byte_perm(s2, s3, 0x7632);
        a[2] = __byte_perm(s6, s7, 0x5410);
        a[3] = __byte_perm(s6, s7, 0x7632);
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void moe_fp8blk_gu_silu_pf_e4m3_b(
    const uint8_t* __restrict__ Wt,
    const float* __restrict__ BlkScale,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int band  = blockIdx.y;
    const int eloc  = tile_e[tidx];
    const int off   = tile_off[tidx];
    const int cnt   = tile_cnt[tidx];
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int nblk  = H >> 4;
    const int nkbb  = H >> 7;
    const int mi_t  = I >> 4;

    __shared__ int   s_tok[16];
    __shared__ float s_xs[16];
    __shared__ union {
        unsigned      xq[16][33];
        __nv_bfloat16 out[16][136];
    } smem;

    if (tid < 16) {
        s_tok[tid] = sorted_tok[off + (tid < cnt ? tid : 0)];
    }
    __syncthreads();

    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);
    const int mt_g   = eloc * (2 * mi_t) + band * 8 + warp;
    const int mt_u   = mt_g + mi_t;
    const int band_g = mt_g >> 3;
    const int band_u = mt_u >> 3;

    float accg0[4] = {0.f, 0.f, 0.f, 0.f};
    float accg1[4] = {0.f, 0.f, 0.f, 0.f};
    float accu0[4] = {0.f, 0.f, 0.f, 0.f};
    float accu1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kspan = 0; kspan < nkbb; ++kspan) {
        // Cooperatively quantize <=16 tokens' 128-K span of X once into SMEM.
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp + rr * 8;
            if (r < cnt) {
                const __nv_bfloat16* xr = x + (long long)s_tok[r] * H + (long long)kspan * 128;
                const uint2 u = *reinterpret_cast<const uint2*>(xr + lane * 4);
                const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
                const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
                const float f0 = __bfloat162float(p0.x), f1 = __bfloat162float(p0.y);
                const float f2 = __bfloat162float(p1.x), f3 = __bfloat162float(p1.y);
                float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                const float sc = (am > 0.f) ? (am * (1.0f / 448.0f)) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) s_xs[r] = sc;
                const unsigned cr =
                      (unsigned)f32_to_e4m3(f0 * inv)
                    | ((unsigned)f32_to_e4m3(f1 * inv) << 8)
                    | ((unsigned)f32_to_e4m3(f2 * inv) << 16)
                    | ((unsigned)f32_to_e4m3(f3 * inv) << 24);
                smem.xq[r][lane] = cr;
            } else {
                if (lane == 0) s_xs[r] = 1.0f;
                smem.xq[r][lane] = 0u;
            }
        }
        __syncthreads();

        const float xs0 = s_xs[2 * t];
        const float xs1 = s_xs[2 * t + 1];
        const float xs2 = s_xs[8 + 2 * t];
        const float xs3 = s_xs[8 + 2 * t + 1];

        // Pass 1: Gate
        {
            float raw0[4] = {0.f, 0.f, 0.f, 0.f};
            float raw1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb16 = (kspan << 3) + (j << 1);
                const long long base = (long long)mt_g * nblk + kb16;
                const uint2 wa = Wt64[base * 32 + lane];
                const uint2 wb = Wt64[(base + 1) * 32 + lane];
                unsigned a[4];
                fp8_k16_to_k32_afrag(wa, wb, t, lane, a);
                const unsigned b0[2] = { smem.xq[g][8 * j + t], smem.xq[g][8 * j + t + 4] };
                mma_e4m3_k32(raw0, a, b0);
                if (cnt > 8) {
                    const unsigned b1[2] = { smem.xq[g + 8][8 * j + t], smem.xq[g + 8][8 * j + t + 4] };
                    mma_e4m3_k32(raw1, a, b1);
                }
            }
            const float w_s = BlkScale[(long long)band_g * nkbb + kspan];
            accg0[0] = fmaf(raw0[0], w_s * xs0, accg0[0]);
            accg0[1] = fmaf(raw0[1], w_s * xs1, accg0[1]);
            accg0[2] = fmaf(raw0[2], w_s * xs0, accg0[2]);
            accg0[3] = fmaf(raw0[3], w_s * xs1, accg0[3]);
            if (cnt > 8) {
                accg1[0] = fmaf(raw1[0], w_s * xs2, accg1[0]);
                accg1[1] = fmaf(raw1[1], w_s * xs3, accg1[1]);
                accg1[2] = fmaf(raw1[2], w_s * xs2, accg1[2]);
                accg1[3] = fmaf(raw1[3], w_s * xs3, accg1[3]);
            }
        }

        // Pass 2: Up (reuses smem.xq & s_xs!)
        {
            float raw0[4] = {0.f, 0.f, 0.f, 0.f};
            float raw1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb16 = (kspan << 3) + (j << 1);
                const long long base = (long long)mt_u * nblk + kb16;
                const uint2 wa = Wt64[base * 32 + lane];
                const uint2 wb = Wt64[(base + 1) * 32 + lane];
                unsigned a[4];
                fp8_k16_to_k32_afrag(wa, wb, t, lane, a);
                const unsigned b0[2] = { smem.xq[g][8 * j + t], smem.xq[g][8 * j + t + 4] };
                mma_e4m3_k32(raw0, a, b0);
                if (cnt > 8) {
                    const unsigned b1[2] = { smem.xq[g + 8][8 * j + t], smem.xq[g + 8][8 * j + t + 4] };
                    mma_e4m3_k32(raw1, a, b1);
                }
            }
            const float w_s = BlkScale[(long long)band_u * nkbb + kspan];
            accu0[0] = fmaf(raw0[0], w_s * xs0, accu0[0]);
            accu0[1] = fmaf(raw0[1], w_s * xs1, accu0[1]);
            accu0[2] = fmaf(raw0[2], w_s * xs0, accu0[2]);
            accu0[3] = fmaf(raw0[3], w_s * xs1, accu0[3]);
            if (cnt > 8) {
                accu1[0] = fmaf(raw1[0], w_s * xs2, accu1[0]);
                accu1[1] = fmaf(raw1[1], w_s * xs3, accu1[1]);
                accu1[2] = fmaf(raw1[2], w_s * xs2, accu1[2]);
                accu1[3] = fmaf(raw1[3], w_s * xs3, accu1[3]);
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM-transpose epilogue: fused SiLU(g)*u -> BF16 act_buf[off+n, band*128 + 0..127]
    const int r_lo = warp * 16 + g;
    const int r_hi = r_lo + 8;
    const int n0 = 2 * t;
    const int n1 = n0 + 1;
    smem.out[n0][r_lo] = f2b(silu_f(accg0[0]) * accu0[0]);
    smem.out[n1][r_lo] = f2b(silu_f(accg0[1]) * accu0[1]);
    smem.out[n0][r_hi] = f2b(silu_f(accg0[2]) * accu0[2]);
    smem.out[n1][r_hi] = f2b(silu_f(accg0[3]) * accu0[3]);
    if (cnt > 8) {
        smem.out[8 + n0][r_lo] = f2b(silu_f(accg1[0]) * accu1[0]);
        smem.out[8 + n1][r_lo] = f2b(silu_f(accg1[1]) * accu1[1]);
        smem.out[8 + n0][r_hi] = f2b(silu_f(accg1[2]) * accu1[2]);
        smem.out[8 + n1][r_hi] = f2b(silu_f(accg1[3]) * accu1[3]);
    }
    __syncthreads();

    // 256 threads = 16 rows x 16 groups of 8 BF16 (128-bit uint4 coalesced store)
    const int nr = tid >> 4;
    const int c8 = (tid & 15) * 8;
    if (nr < cnt) {
        const uint4* src = reinterpret_cast<const uint4*>(&smem.out[nr][c8]);
        uint4* dst = reinterpret_cast<uint4*>(act_buf + (long long)(off + nr) * I + band * 128 + c8);
        *dst = *src;
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void moe_fp8blk_down_pf_e4m3_b(
    const uint8_t* __restrict__ Wt,
    const float* __restrict__ BlkScale,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    int H, int I
) {
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    const int band = blockIdx.y;
    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nblk = I >> 4;
    const int nkbb = I >> 7;
    const int h_t  = H >> 4;

    __shared__ int   s_pp[16];
    __shared__ float s_xs[16];
    __shared__ union {
        unsigned xq[16][33];
        float    out[16][132];
    } smem;

    if (tid < cnt) {
        s_pp[tid] = pair_pos[off + tid];
    }
    __syncthreads();

    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);
    const int mt_d   = eloc * h_t + band * 8 + warp;
    const int band_d = mt_d >> 3;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kspan = 0; kspan < nkbb; ++kspan) {
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp + rr * 8;
            if (r < cnt) {
                const __nv_bfloat16* xr = act_buf + (long long)(off + r) * I + (long long)kspan * 128;
                const uint2 u = *reinterpret_cast<const uint2*>(xr + lane * 4);
                const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
                const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
                const float f0 = __bfloat162float(p0.x), f1 = __bfloat162float(p0.y);
                const float f2 = __bfloat162float(p1.x), f3 = __bfloat162float(p1.y);
                float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                const float sc = (am > 0.f) ? (am * (1.0f / 448.0f)) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) s_xs[r] = sc;
                const unsigned cr =
                      (unsigned)f32_to_e4m3(f0 * inv)
                    | ((unsigned)f32_to_e4m3(f1 * inv) << 8)
                    | ((unsigned)f32_to_e4m3(f2 * inv) << 16)
                    | ((unsigned)f32_to_e4m3(f3 * inv) << 24);
                smem.xq[r][lane] = cr;
            } else {
                if (lane == 0) s_xs[r] = 1.0f;
                smem.xq[r][lane] = 0u;
            }
        }
        __syncthreads();

        float raw0[4] = {0.f, 0.f, 0.f, 0.f};
        float raw1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb16 = (kspan << 3) + (j << 1);
            const long long base = (long long)mt_d * nblk + kb16;
            const uint2 wa = Wt64[base * 32 + lane];
            const uint2 wb = Wt64[(base + 1) * 32 + lane];
            unsigned a[4];
            fp8_k16_to_k32_afrag(wa, wb, t, lane, a);
            const unsigned b0[2] = { smem.xq[g][8 * j + t], smem.xq[g][8 * j + t + 4] };
            mma_e4m3_k32(raw0, a, b0);
            if (cnt > 8) {
                const unsigned b1[2] = { smem.xq[g + 8][8 * j + t], smem.xq[g + 8][8 * j + t + 4] };
                mma_e4m3_k32(raw1, a, b1);
            }
        }
        const float w_s = BlkScale[(long long)band_d * nkbb + kspan];
        const float xs0 = s_xs[2 * t];
        const float xs1 = s_xs[2 * t + 1];
        acc0[0] = fmaf(raw0[0], w_s * xs0, acc0[0]);
        acc0[1] = fmaf(raw0[1], w_s * xs1, acc0[1]);
        acc0[2] = fmaf(raw0[2], w_s * xs0, acc0[2]);
        acc0[3] = fmaf(raw0[3], w_s * xs1, acc0[3]);
        if (cnt > 8) {
            const float xs2 = s_xs[8 + 2 * t];
            const float xs3 = s_xs[8 + 2 * t + 1];
            acc1[0] = fmaf(raw1[0], w_s * xs2, acc1[0]);
            acc1[1] = fmaf(raw1[1], w_s * xs3, acc1[1]);
            acc1[2] = fmaf(raw1[2], w_s * xs2, acc1[2]);
            acc1[3] = fmaf(raw1[3], w_s * xs3, acc1[3]);
        }
        __syncthreads();
    }

    const int r_lo = warp * 16 + g;
    const int r_hi = r_lo + 8;
    const int n0 = 2 * t;
    const int n1 = n0 + 1;
    smem.out[n0][r_lo] = acc0[0];
    smem.out[n1][r_lo] = acc0[1];
    smem.out[n0][r_hi] = acc0[2];
    smem.out[n1][r_hi] = acc0[3];
    if (cnt > 8) {
        smem.out[8 + n0][r_lo] = acc1[0];
        smem.out[8 + n1][r_lo] = acc1[1];
        smem.out[8 + n0][r_hi] = acc1[2];
        smem.out[8 + n1][r_hi] = acc1[3];
    }
    __syncthreads();

    // 256 threads x 2 iterations = 16 rows x 32 float4 (128 floats/row) coalesced store
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int nr = (tid >> 5) + p * 8;
        const int c4 = (tid & 31) * 4;
        if (nr < cnt) {
            const float4* src = reinterpret_cast<const float4*>(&smem.out[nr][c4]);
            float4* dst = reinterpret_cast<float4*>(pair_out + (long long)s_pp[nr] * H + band * 128 + c4);
            *dst = *src;
        }
    }
}
