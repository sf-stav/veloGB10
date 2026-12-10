#pragma once
// gpu_kimi31/60_moonvit.cuh — MoonViT-V2 (`moonvit_v2` / `patchmergerv2`) vision kernels for Kimi-K3.1-Pro:
//   - 27 blocks, vt_hidden = 1024, 12 heads (head_dim = 128, qkv_hidden_size = 1536), inter = 4096
//   - RMSNorm, interleaved 2D RoPE (x_cis, y_cis), Blackwell TC FlashAttention-2 (O(N) memory, up to 65,536 patches),
//     GELU-tanh block MLP, 2x2 sd2_tpool spatial merge (4 * 1024 = 4096) -> mm_projector (exact GELU) + post_norm
//   - Zero-TCP RDMA vision splice (`k31_vision_splice_bf16` on rank 0 + `k31_vision_zero_rows_bf16` on ranks 1..W-1).

extern "C" __global__ __launch_bounds__(256) void k31_gelu_tanh_bf16(
        __nv_bfloat16* __restrict__ x, int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float v = __bfloat162float(x[idx]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

// Exact GELU (`nn.GELU()` / erf) for Kimi-K3.1 `mm_projector.proj` (`projector_hidden_act = "gelu"`).
extern "C" __global__ __launch_bounds__(256) void k31_gelu_exact_bf16(
        __nv_bfloat16* __restrict__ x, int N) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Splice vision embeddings [n_vis, H] into text embeddings [M, H] at token positions `vis_positions [n_vis]`.
// grid: (n_vis, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_vision_splice_bf16(
        __nv_bfloat16* __restrict__ hidden,          // [M, H]
        const __nv_bfloat16* __restrict__ vis_emb,   // [n_vis, H]
        const int* __restrict__ vis_positions,       // [n_vis]
        int n_vis, int H) {
    K31_PDL_ENTRY();
    const int v = blockIdx.x;
    if (v >= n_vis) return;
    const int pos = vis_positions[v];
    __nv_bfloat16* dst = hidden + (size_t)pos * H;
    const __nv_bfloat16* src = vis_emb + (size_t)v * H;
    if ((H & 7) == 0) {
        const int n4 = H >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int i = threadIdx.x; i < n4; i += 256) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = src[i];
    }
}

// Zero rows `vis_positions [n_vis]` in `hidden [M, H]` on non-zero TP ranks so the existing Layer-0
// embed AllReduce (`SUM` across all ranks) delivers Rank 0's spliced vision embeddings identically everywhere.
// grid: (n_vis, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_vision_zero_rows_bf16(
        __nv_bfloat16* __restrict__ hidden,          // [M, H]
        const int* __restrict__ vis_positions,       // [n_vis]
        int n_vis, int H) {
    K31_PDL_ENTRY();
    const int v = blockIdx.x;
    if (v >= n_vis) return;
    const int pos = vis_positions[v];
    __nv_bfloat16* dst = hidden + (size_t)pos * H;
    if ((H & 7) == 0) {
        const int n4 = H >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = threadIdx.x; i < n4; i += 256) d4[i] = z;
    } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = z;
    }
}

// Add interpolated FP32 2D positional embeddings [N * D] into BF16 patch projections [N * D] in-place.
extern "C" __global__ __launch_bounds__(256) void k31_moonvit_add_pos_bf16(
        __nv_bfloat16* __restrict__ x,
        const float* __restrict__ pos_emb,
        int N_elems) {
    K31_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N_elems) return;
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + pos_emb[idx]);
}

// RMSNorm BF16 -> BF16 with FP32 weight [D] and configurable eps (1 CTA = 256 threads per row).
// grid: (N, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_moonvit_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ x,
        const float* __restrict__ w,
        __nv_bfloat16* __restrict__ out,
        int N, int D, float eps) {
    K31_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_w[k];
        s_w[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int i = tid; i < D; i += 256) {
        yr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv * w[i]);
    }
}

// Split fused `qkv [N, 3, n_heads, hd]` BF16 -> contiguous `Q, K, V [n_heads, N, hd]` BF16
// while applying exact Kimi-K3.1 MoonViT interleaved 2D RoPE (`Rope2DPosEmbRepeated`):
//   for i in 0..hd/4:
//     freq = theta_base^(-4*i / hd)
//     pair (4*i, 4*i+1) rotated by x * freq   (col = p_idx % gw)
//     pair (4*i+2, 4*i+3) rotated by y * freq (row = p_idx / gw)
// grid: (N, n_heads), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_moonvit_rope2d_split_bf16(
        const __nv_bfloat16* __restrict__ qkv,  // [N, 3 * n_heads * hd]
        __nv_bfloat16* __restrict__ q_out,      // [n_heads, N, hd]
        __nv_bfloat16* __restrict__ k_out,      // [n_heads, N, hd]
        __nv_bfloat16* __restrict__ v_out,      // [n_heads, N, hd]
        int N, int gw, int n_heads, int hd, float theta_base) {
    K31_PDL_ENTRY();
    const int p_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (p_idx >= N || h >= n_heads) return;

    const int qkv_d = n_heads * hd;
    const __nv_bfloat16* src_q = qkv + ((size_t)p_idx * 3 * qkv_d) + (size_t)h * hd;
    const __nv_bfloat16* src_k = src_q + qkv_d;
    const __nv_bfloat16* src_v = src_k + qkv_d;

    const size_t dst_off = ((size_t)h * N + p_idx) * hd;
    __nv_bfloat16* dq = q_out + dst_off;
    __nv_bfloat16* dk = k_out + dst_off;
    __nv_bfloat16* dv = v_out + dst_off;

    const float x = (float)(p_idx % gw);
    const float y = (float)(p_idx / gw);
    const int quarter = hd >> 2;
    const float inv_hd = -4.0f / (float)hd;

    for (int i = threadIdx.x; i < quarter; i += 128) {
        const float freq = powf(theta_base, (float)i * inv_hd);
        float sx, cx, sy, cy;
        __sincosf(x * freq, &sx, &cx);
        __sincosf(y * freq, &sy, &cy);
        const int base = i << 2;

        // Q: x-pair (base, base+1), y-pair (base+2, base+3)
        const float q0 = __bfloat162float(src_q[base]);
        const float q1 = __bfloat162float(src_q[base + 1]);
        const float q2 = __bfloat162float(src_q[base + 2]);
        const float q3 = __bfloat162float(src_q[base + 3]);
        dq[base]     = __float2bfloat16_rn(q0 * cx - q1 * sx);
        dq[base + 1] = __float2bfloat16_rn(q0 * sx + q1 * cx);
        dq[base + 2] = __float2bfloat16_rn(q2 * cy - q3 * sy);
        dq[base + 3] = __float2bfloat16_rn(q2 * sy + q3 * cy);

        // K: x-pair (base, base+1), y-pair (base+2, base+3)
        const float k0 = __bfloat162float(src_k[base]);
        const float k1 = __bfloat162float(src_k[base + 1]);
        const float k2 = __bfloat162float(src_k[base + 2]);
        const float k3 = __bfloat162float(src_k[base + 3]);
        dk[base]     = __float2bfloat16_rn(k0 * cx - k1 * sx);
        dk[base + 1] = __float2bfloat16_rn(k0 * sx + k1 * cx);
        dk[base + 2] = __float2bfloat16_rn(k2 * cy - k3 * sy);
        dk[base + 3] = __float2bfloat16_rn(k2 * sy + k3 * cy);

        // V: direct copy
        dv[base]     = src_v[base];
        dv[base + 1] = src_v[base + 1];
        dv[base + 2] = src_v[base + 2];
        dv[base + 3] = src_v[base + 3];
    }
}

// 2x2 spatial patch merger (`tpool_patch_merger` for t=1):
// `[gh * gw, D]` BF16 -> `[(gh/2) * (gw/2), 4 * D]` BF16 in exact `(my, mx, dy, dx)` order.
// grid: ((gh/2)*(gw/2), 4), block: 256
extern "C" __global__ __launch_bounds__(256) void k31_moonvit_merge_2x2_bf16(
        const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ out,
        int gh, int gw, int D) {
    K31_PDL_ENTRY();
    const int tok = blockIdx.x;
    const int slot = blockIdx.y; // 0..3 -> dy = slot>>1, dx = slot&1
    const int mh = gh >> 1;
    const int mw = gw >> 1;
    if (tok >= mh * mw || slot >= 4) return;
    const int my = tok / mw;
    const int mx = tok % mw;
    const int py = (my << 1) + (slot >> 1);
    const int px = (mx << 1) + (slot & 1);
    const __nv_bfloat16* src = x + ((size_t)py * gw + px) * D;
    __nv_bfloat16* dst = out + ((size_t)tok * 4 + slot) * D;
    if ((D & 7) == 0) {
        const int n4 = D >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < n4; i += 256) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < D; i += 256) dst[i] = src[i];
    }
}

__device__ __forceinline__ uint32_t k31_mv_pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Blackwell Tensor-Core FlashAttention-2 (`mma.m16n8k16.row.col.f32.bf16`, `head_dim = 128`, bidirectional):
//   - Input:  Q, K, V `[n_heads, N, 128]` BF16
//   - Output: O       `[N, n_heads, 128]` BF16 (direct row-major layout ready for `wo` GEMM!)
//   - O(N) memory (ZERO O(N^2) global attention matrix — handles up to 65,536 patches / 4K native!)
//   - 4 warps (128 threads), BM = 64 query rows (16/warp), BN = 32 KV rows, 17 KiB SMEM, 0 spills.
// grid: (ceil(N / 64), n_heads), block: 128
extern "C" __global__ __launch_bounds__(128, 2) void k31_moonvit_flash_attn_tc128_bf16(
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        __nv_bfloat16* __restrict__ O,
        int N, int n_heads, float scale) {
    K31_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int r = lane & 3;  // 0..3
    const int h = blockIdx.y;
    const int q_blk = blockIdx.x * 64;
    if (h >= n_heads || q_blk >= N) return;

    const int q_w0 = q_blk + warp * 16;
    const int q_r0 = q_w0 + g;
    const int q_r1 = q_w0 + g + 8;

    const __nv_bfloat16* Qh = Q + (size_t)h * N * 128;
    const __nv_bfloat16* Kh = K + (size_t)h * N * 128;
    const __nv_bfloat16* Vh = V + (size_t)h * N * 128;

    // Load Q[16, 128] into 32 u32 registers per thread (8 k16 tiles x 4 mma-A regs)
    uint32_t q_reg[8][4];
    const uint32_t* q_u32_0 = (q_r0 < N) ? reinterpret_cast<const uint32_t*>(Qh + (size_t)q_r0 * 128) : nullptr;
    const uint32_t* q_u32_1 = (q_r1 < N) ? reinterpret_cast<const uint32_t*>(Qh + (size_t)q_r1 * 128) : nullptr;
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int ku = kb * 8 + r;
        q_reg[kb][0] = q_u32_0 ? q_u32_0[ku]     : 0u;
        q_reg[kb][1] = q_u32_1 ? q_u32_1[ku]     : 0u;
        q_reg[kb][2] = q_u32_0 ? q_u32_0[ku + 4] : 0u;
        q_reg[kb][3] = q_u32_1 ? q_u32_1[ku + 4] : 0u;
    }

    // Online softmax accumulators: O[16, 128] in 16 n8 tiles x 4 f32 regs
    float o_reg[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_reg[nt][0] = 0.0f; o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f; o_reg[nt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    // Padded SMEM tiles: sK[32][68 u32] (136 BF16s) and sV[32][136 u16] -> 17,408 B total
    __shared__ uint32_t sK[32][68];
    __shared__ uint16_t sV[32][136];

    for (int kv0 = 0; kv0 < N; kv0 += 32) {
        // Cooperative load sK[32][128] (128 threads x 4 uint4 = 32*128 BF16s = 8 KiB)
        // and sV[32][128] (same 4 uint4/thread).
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128; // 0..511 uint4s (16 uint4s per row x 32 rows)
            const int row = idx >> 4;
            const int col4 = idx & 15;      // 0..15 uint4s (each uint4 = 4 u32 = 8 BF16)
            const int kv = kv0 + row;
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
            if (kv < N) {
                kv4 = reinterpret_cast<const uint4*>(Kh + (size_t)kv * 128)[col4];
                vv4 = reinterpret_cast<const uint4*>(Vh + (size_t)kv * 128)[col4];
            }
            *reinterpret_cast<uint4*>(&sK[row][col4 * 4]) = kv4;
            *reinterpret_cast<uint4*>(&sV[row][col4 * 8]) = vv4;
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T (4 n8 tiles x 8 k16 steps)
        float s_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kr = nt * 8 + g;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int ku = kb * 8 + r;
                const uint32_t b0 = sK[kr][ku];
                const uint32_t b1 = sK[kr][ku + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(q_reg[kb][0]), "r"(q_reg[kb][1]), "r"(q_reg[kb][2]), "r"(q_reg[kb][3]),
                      "r"(b0), "r"(b1));
            }
            const int c0 = kv0 + nt * 8 + 2 * r;
            const int c1 = c0 + 1;
            s_reg[nt][0] = (c0 < N) ? (d0 * scale) : -1e30f;
            s_reg[nt][1] = (c1 < N) ? (d1 * scale) : -1e30f;
            s_reg[nt][2] = (c0 < N) ? (d2 * scale) : -1e30f;
            s_reg[nt][3] = (c1 < N) ? (d3 * scale) : -1e30f;
        }

        // 2. Online softmax row max across r = 0..3 (lanes sharing row0=g and row1=g+8)
        float tm0 = -1e30f, tm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float alpha0 = __expf(m0 - nm0);
        const float alpha1 = __expf(m1 - nm1);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_reg[nt][0] *= alpha0;
            o_reg[nt][1] *= alpha0;
            o_reg[nt][2] *= alpha1;
            o_reg[nt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = nm0;
        m1 = nm1;

        // 3. P = exp(S - nm), accumulate tile sum l, and pack P directly into 2 mma-A fragments!
        float tl0 = 0.0f, tl1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = __expf(s_reg[nt][0] - nm0);
            s_reg[nt][1] = __expf(s_reg[nt][1] - nm0);
            s_reg[nt][2] = __expf(s_reg[nt][2] - nm1);
            s_reg[nt][3] = __expf(s_reg[nt][3] - nm1);
            tl0 += s_reg[nt][0] + s_reg[nt][1];
            tl1 += s_reg[nt][2] + s_reg[nt][3];
        }
        tl0 += __shfl_xor_sync(0xffffffff, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffff, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffff, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffff, tl1, 2);
        l0 += tl0;
        l1 += tl1;

        const uint32_t p0_a0 = k31_mv_pack_bf16x2(s_reg[0][0], s_reg[0][1]);
        const uint32_t p0_a1 = k31_mv_pack_bf16x2(s_reg[0][2], s_reg[0][3]);
        const uint32_t p0_a2 = k31_mv_pack_bf16x2(s_reg[1][0], s_reg[1][1]);
        const uint32_t p0_a3 = k31_mv_pack_bf16x2(s_reg[1][2], s_reg[1][3]);

        const uint32_t p1_a0 = k31_mv_pack_bf16x2(s_reg[2][0], s_reg[2][1]);
        const uint32_t p1_a1 = k31_mv_pack_bf16x2(s_reg[2][2], s_reg[2][3]);
        const uint32_t p1_a2 = k31_mv_pack_bf16x2(s_reg[3][0], s_reg[3][1]);
        const uint32_t p1_a3 = k31_mv_pack_bf16x2(s_reg[3][2], s_reg[3][3]);

        // 4. O[16, 128] += P[16, 32] @ V[32, 128] (16 n8 output tiles x 2 k16 steps)
        const int r2 = 2 * r;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int vc = nt * 8 + g;
            // k = 0..15
            const uint32_t vb0 = (uint32_t)sV[r2][vc] | ((uint32_t)sV[r2 + 1][vc] << 16);
            const uint32_t vb1 = (uint32_t)sV[r2 + 8][vc] | ((uint32_t)sV[r2 + 9][vc] << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                : "r"(p0_a0), "r"(p0_a1), "r"(p0_a2), "r"(p0_a3), "r"(vb0), "r"(vb1));

            // k = 16..31
            const uint32_t vb2 = (uint32_t)sV[16 + r2][vc] | ((uint32_t)sV[16 + r2 + 1][vc] << 16);
            const uint32_t vb3 = (uint32_t)sV[16 + r2 + 8][vc] | ((uint32_t)sV[16 + r2 + 9][vc] << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                : "r"(p1_a0), "r"(p1_a1), "r"(p1_a2), "r"(p1_a3), "r"(vb2), "r"(vb3));
        }
        __syncthreads();
    }

    // 5. Final normalize & write directly to O[N, n_heads, 128]
    const float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (q_r0 < N) {
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(O + ((size_t)q_r0 * n_heads + h) * 128);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            dst0[nt * 4 + r] = k31_mv_pack_bf16x2(o_reg[nt][0] * inv_l0, o_reg[nt][1] * inv_l0);
        }
    }
    if (q_r1 < N) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(O + ((size_t)q_r1 * n_heads + h) * 128);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            dst1[nt * 4 + r] = k31_mv_pack_bf16x2(o_reg[nt][2] * inv_l1, o_reg[nt][3] * inv_l1);
        }
    }
}

// Generic online-softmax FlashAttention fallback for non-128 `hd` (used only by small synthetic unit tests).
// grid: (N, n_heads), block: 128
extern "C" __global__ __launch_bounds__(128) void k31_moonvit_flash_attn_generic_bf16(
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        __nv_bfloat16* __restrict__ O,
        int N, int n_heads, int hd, float scale) {
    K31_PDL_ENTRY();
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    if (qi >= N || h >= n_heads) return;
    const int tid = threadIdx.x;

    const __nv_bfloat16* q_row = Q + ((size_t)h * N + qi) * hd;
    const __nv_bfloat16* Kh = K + (size_t)h * N * hd;
    const __nv_bfloat16* Vh = V + (size_t)h * N * hd;
    __nv_bfloat16* o_row = O + ((size_t)qi * n_heads + h) * hd;

    __shared__ float s_dot[4];
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f; // supports hd <= 128 directly (1 dim/thread)
    const float qv = (tid < hd) ? __bfloat162float(q_row[tid]) : 0.0f;

    for (int ki = 0; ki < N; ++ki) {
        const __nv_bfloat16* k_row = Kh + (size_t)ki * hd;
        float prod = (tid < hd) ? (qv * __bfloat162float(k_row[tid])) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) s_dot[tid >> 5] = prod;
        __syncthreads();
        const float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        const float nm = fmaxf(m_run, score);
        const float alpha = __expf(m_run - nm);
        const float p = __expf(score - nm);
        const float vv = (tid < hd) ? __bfloat162float(Vh[(size_t)ki * hd + tid]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_run = l_run * alpha + p;
        m_run = nm;
        __syncthreads();
    }
    if (tid < hd) {
        o_row[tid] = __float2bfloat16_rn(acc / fmaxf(l_run, 1e-20f));
    }
}
