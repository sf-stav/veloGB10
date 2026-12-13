// =============================================================================
// kernels/gpu_minicpm5/30_attn_sealkv.cuh — MiniCPM5 Attention & SealKV Suite
//   - Fused `[Q_128 | Gate_128]` split + NeoX half-split RoPE (`theta=5e6`, NO qk_norm)
//     + BF16 or SealKV (`RHT-128` + `[Sink-128 | Sealed B=16 | Tail-4096]`) KV write
//   - Warp-parallel `L=10` (1,024-state) Viterbi sealers (`K4V2` 3.69 bpw, `K2V2` 2.69 bpw)
//   - Flash-GQA Tensor Core decode/verify (`gqa in {4, 8, 16}`) + FA2 prefill
//     + Split-KV / Subgroup CP-KV + Tree-Mask (`SpecTr` / Pivot-Tree)
//     + General warp-per-head fallback (`TP=3, 6` & heterogeneous batches)
//   - Fused per-head sigmoid gate `out = attn_out * sigmoid(Gate)` directly in epilogue!
//   - Speculative Branch-B KV slot relocator (`mc5_kv_relocate_slots`)
//
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`).
// =============================================================================
#pragma once

// ---- SealKV RHT-128 Orthogonal Rotation Helpers -----------------------------
__device__ __forceinline__ float mc5_sealkv_sign(int d) {
    uint32_t x = (uint32_t)d * 0x9E3779B9u ^ 0x5EA14B56u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Forward orthogonal RHT-128 (`y = (1/sqrt(128)) * H_128 * (sigma .* x)`) across 64 threads (`2*tid, 2*tid+1`).
__device__ __forceinline__ void mc5_sealkv_rht128_fwd64(float& v0, float& v1, int tid) {
    __shared__ float s_wht[128];
    v0 = __fmul_rn(v0, mc5_sealkv_sign(2 * tid));
    v1 = __fmul_rn(v1, mc5_sealkv_sign(2 * tid + 1));
    {
        const float s = __fadd_rn(v0, v1);
        const float d = __fsub_rn(v0, v1);
        v0 = s; v1 = d;
    }
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        const bool neg = (tid & d) != 0;
        v0 = neg ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0);
        v1 = neg ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1);
    }
    s_wht[2 * tid]     = v0;
    s_wht[2 * tid + 1] = v1;
    __syncthreads();
    const int partner = tid ^ 32;
    const float o0 = s_wht[2 * partner];
    const float o1 = s_wht[2 * partner + 1];
    const bool neg = (tid & 32) != 0;
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 = __fmul_rn(neg ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0), INV_SQRT128);
    v1 = __fmul_rn(neg ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1), INV_SQRT128);
}

// Inverse orthogonal RHT-128 (`o = sigma .* ((1/sqrt(128)) * H_128 * o')`) across 1 warp (`4*lane + 0..3`, 0 SMEM).
__device__ __forceinline__ void mc5_sealkv_unrot128_warp(
    float& a0, float& a1, float& a2, float& a3, int lane
) {
    {
        const float s0 = __fadd_rn(a0, a1), s1 = __fsub_rn(a0, a1);
        const float s2 = __fadd_rn(a2, a3), s3 = __fsub_rn(a2, a3);
        a0 = __fadd_rn(s0, s2);
        a1 = __fadd_rn(s1, s3);
        a2 = __fsub_rn(s0, s2);
        a3 = __fsub_rn(s1, s3);
    }
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, a0, d);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, a1, d);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, a2, d);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, a3, d);
        const bool neg = (lane & d) != 0;
        a0 = neg ? __fsub_rn(o0, a0) : __fadd_rn(a0, o0);
        a1 = neg ? __fsub_rn(o1, a1) : __fadd_rn(a1, o1);
        a2 = neg ? __fsub_rn(o2, a2) : __fadd_rn(a2, o2);
        a3 = neg ? __fsub_rn(o3, a3) : __fadd_rn(a3, o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int base_d = lane * 4;
    a0 = __fmul_rn(__fmul_rn(a0, INV_SQRT128), mc5_sealkv_sign(base_d + 0));
    a1 = __fmul_rn(__fmul_rn(a1, INV_SQRT128), mc5_sealkv_sign(base_d + 1));
    a2 = __fmul_rn(__fmul_rn(a2, INV_SQRT128), mc5_sealkv_sign(base_d + 2));
    a3 = __fmul_rn(__fmul_rn(a3, INV_SQRT128), mc5_sealkv_sign(base_d + 3));
}

// =============================================================================
// 1. Fused [Q_128 | Gate_128] Split + NeoX RoPE (NO qk_norm) + KV Write
//    `qkv_f32` per row: `[Q0, Gate0, Q1, Gate1, ..., Q_{nq-1}, Gate_{nq-1}, K0..K_{nkv-1}, V0..V_{nkv-1}]`
//    Total 128-dim head blocks = `2 * nq + 2 * nkv`.
//    Grid: (2 * nq + 2 * nkv, rows, 1), Block: 64.
// =============================================================================
extern "C" __global__ void __launch_bounds__(64) mc5_qkv_split_rope_kv_bf16(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ inv_freq,    // [64] F32 (5e6^(-2i/128))
    const int* __restrict__ row_pos,       // [rows] RoPE logical position
    const int* __restrict__ row_lane,      // [rows]
    const int* __restrict__ row_kv_pos,    // nullable [rows] physical KV write slot
    float* __restrict__ q_out,             // [rows][nq * 128] F32 (rounded BF16)
    __nv_bfloat16* __restrict__ gate_bf16, // [rows][nq * 128] BF16
    __nv_bfloat16* __restrict__ kv_k,      // [lanes][kv_cap][nkv * 128] BF16
    __nv_bfloat16* __restrict__ kv_v,      // [lanes][kv_cap][nkv * 128] BF16
    int rows, int nq, int nkv, int kv_cap
) {
    MC5_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 -> NeoX pair (tid, tid + 64)
    const int total_b = 2 * nq + 2 * nkv;
    if (blk >= total_b || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_b + blk) * 128;
    float v0 = mc5_bf16_round(src[tid]);
    float v1 = mc5_bf16_round(src[tid + 64]);

    if (blk < 2 * nq) {
        const int h = blk >> 1;
        if ((blk & 1) == 0) {
            // Q head: NeoX RoPE -> q_out
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            mc5_sincos(theta, s, c);
            mc5_neox_rope(v0, v1, c, s);
            float* dst = q_out + ((size_t)row * nq + h) * 128;
            dst[tid]      = mc5_bf16_round(v0);
            dst[tid + 64] = mc5_bf16_round(v1);
        } else {
            // Gate head: store unrotated BF16 directly
            __nv_bfloat16* dst = gate_bf16 + ((size_t)row * nq + h) * 128;
            dst[tid]      = __float2bfloat16_rn(v0);
            dst[tid + 64] = __float2bfloat16_rn(v1);
        }
    } else {
        const bool is_k = (blk < 2 * nq + nkv);
        const int kvh = is_k ? (blk - 2 * nq) : (blk - 2 * nq - nkv);
        if (is_k) {
            const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
            float s, c;
            mc5_sincos(theta, s, c);
            mc5_neox_rope(v0, v1, c, s);
        }
        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        if (pos >= 0 && pos < kv_cap) {
            __nv_bfloat16* dst = (is_k ? kv_k : kv_v) + (((size_t)lid * kv_cap + pos) * nkv + kvh) * 128;
            dst[tid]      = __float2bfloat16_rn(v0);
            dst[tid + 64] = __float2bfloat16_rn(v1);
        }
    }
}

// SealKV variant: NeoX RoPE on Q/K -> exact BF16 round -> orthogonal RHT-128 -> rotated Q & Sink/Tail KV.
// Gate is written UNROTATED to `gate_bf16` (applied after `RHT128_inv(O_rot)`!).
extern "C" __global__ void __launch_bounds__(64) mc5_qkv_split_rope_kv_sealkv(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ inv_freq,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ row_kv_pos,
    float* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_bf16,
    __nv_bfloat16* __restrict__ k_sink,   // [lanes][128][nkv][128]
    __nv_bfloat16* __restrict__ v_sink,   // [lanes][128][nkv][128]
    __nv_bfloat16* __restrict__ k_tail,   // [lanes][4096][nkv][128]
    __nv_bfloat16* __restrict__ v_tail,   // [lanes][4096][nkv][128]
    int rows, int nq, int nkv
) {
    MC5_PDL_ENTRY();
    __shared__ float s_reord[128];
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int total_b = 2 * nq + 2 * nkv;
    if (blk >= total_b || row >= rows) return;

    const float* src = qkv_f32 + ((size_t)row * total_b + blk) * 128;
    float v0 = mc5_bf16_round(src[tid]);
    float v1 = mc5_bf16_round(src[tid + 64]);

    if (blk < 2 * nq && (blk & 1) == 1) {
        // Gate: unrotated BF16, return immediately (no RHT-128 needed!)
        const int h = blk >> 1;
        __nv_bfloat16* dst = gate_bf16 + ((size_t)row * nq + h) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
        return;
    }

    const bool is_q = (blk < 2 * nq);
    const bool is_k = (!is_q) && (blk < 2 * nq + nkv);
    if (is_q || is_k) {
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        mc5_sincos(theta, s, c);
        mc5_neox_rope(v0, v1, c, s);
    }
    // Reorder NeoX `(tid, tid + 64)` -> contiguous `(2*tid, 2*tid + 1)` before RHT-128!
    s_reord[tid]      = mc5_bf16_round(v0);
    s_reord[tid + 64] = mc5_bf16_round(v1);
    __syncthreads();
    float r0 = s_reord[2 * tid];
    float r1 = s_reord[2 * tid + 1];
    mc5_sealkv_rht128_fwd64(r0, r1, tid);

    if (is_q) {
        const int h = blk >> 1;
        float* dst = q_out + ((size_t)row * nq + h) * 128;
        dst[2 * tid]     = mc5_bf16_round(r0);
        dst[2 * tid + 1] = mc5_bf16_round(r1);
    } else {
        const int kvh = is_k ? (blk - 2 * nq) : (blk - 2 * nq - nkv);
        const int pos = (row_kv_pos != nullptr) ? row_kv_pos[row] : row_pos[row];
        const int lid = row_lane[row];
        if (pos >= 0) {
            __nv_bfloat16* dst;
            if (pos < 128) {
                dst = (is_k ? k_sink : v_sink) + (((size_t)lid * 128 + (size_t)pos) * nkv + kvh) * 128;
            } else {
                const size_t slot = (size_t)(pos & 4095);
                dst = (is_k ? k_tail : v_tail) + (((size_t)lid * 4096 + slot) * nkv + kvh) * 128;
            }
            dst[2 * tid]     = __float2bfloat16_rn(r0);
            dst[2 * tid + 1] = __float2bfloat16_rn(r1);
        }
    }
}

// =============================================================================
// 2. Factored SealKV L=10 (1,024-state) Viterbi Block Sealers (`K4V2` 3.69 bpw, `K2V2` 2.69 bpw)
//    Exploits the exact mathematical invariance `base_prev = s >> BITS` (all `2^BITS` states
//    sharing `base_prev` share the EXACT same predecessor `min` & backpointer!):
//      - 16x fewer K4 inner-loop ops (`64 * 16` vs `1024 * 16`), 4x fewer V2 ops, 0 bank conflicts!
//      - In-place `s_cost` + compact `s_bp` (6 KB/warp vs 16 KB/warp -> 4 warps/CTA, 3 CTAs/SM = 3x occupancy!)
//      - Dynamic `gridDim.z` (`z=1` for prefill eliminates 32x redundant block stats; `z=16` for tiny decode seals!)
//      - 100% bit-for-bit identical Viterbi output!
// =============================================================================
union Mc5SealBp {
    uint64_t bp64[64];
    uint32_t bp32[256];
};

template <int BITS>
__device__ __forceinline__ uint64_t mc5_sealkv_viterbi_chain_warp(
    const float* __restrict__ s_lut,
    float (&s_cost)[1024],
    float (&s_best_c)[256],
    Mc5SealBp& s_bp,
    const float (&s_target)[16],
    int lane
) {
    constexpr int N_BASE = 1024 >> BITS;
    constexpr uint32_t N_P = 1u << BITS;

    for (int s = lane; s < 1024; s += 32) {
        s_cost[s] = (s == 0x155) ? 0.0f : 1.0e30f;
    }
    if constexpr (BITS == 4) {
        for (int b = lane; b < 64; b += 32) s_bp.bp64[b] = 0ULL;
    } else {
        for (int b = lane; b < 256; b += 32) s_bp.bp32[b] = 0u;
    }
    __syncwarp();

    for (int j = 0; j < 16; ++j) {
        const float x = s_target[j];
        // Phase A: Factor predecessor min over `base_prev = 0..N_BASE-1` (zero bank conflicts!)
        for (int b = lane; b < N_BASE; b += 32) {
            float best_c = 1.0e31f;
            uint32_t best_p = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < N_P; ++p) {
                const float cand = s_cost[(p << (10 - BITS)) | (uint32_t)b];
                if (cand < best_c) { best_c = cand; best_p = p; }
            }
            s_best_c[b] = best_c;
            if constexpr (BITS == 4) {
                s_bp.bp64[b] |= ((uint64_t)best_p) << (4 * j);
            } else {
                s_bp.bp32[b] |= best_p << (2 * j);
            }
        }
        __syncwarp();

        // Phase B: Update all 1,024 states in-place using broadcast `s_best_c[s >> BITS]`
        for (int s = lane; s < 1024; s += 32) {
            const float diff = __fsub_rn(x, s_lut[s]);
            const float dist2 = __fmul_rn(diff, diff);
            s_cost[s] = __fadd_rn(s_best_c[(uint32_t)s >> BITS], dist2);
        }
        __syncwarp();
    }

    float min_c = 1.0e31f;
    uint32_t best_s = 0u;
    for (int s = lane; s < 1024; s += 32) {
        const float c = s_cost[s];
        if (c < min_c) { min_c = c; best_s = (uint32_t)s; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, min_c, off);
        const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        if (oc < min_c || (oc == min_c && os < best_s)) { min_c = oc; best_s = os; }
    }

    uint64_t packed = 0ULL;
    if (lane == 0) {
        uint32_t cur_s = best_s;
        #pragma unroll
        for (int j = 15; j >= 0; --j) {
            const uint64_t sym = (uint64_t)(cur_s & ((1u << BITS) - 1u));
            packed |= sym << (BITS * j);
            const uint32_t b = cur_s >> BITS;
            uint32_t bp_p;
            if constexpr (BITS == 4) {
                bp_p = (uint32_t)((s_bp.bp64[b] >> (4 * j)) & 0xFu);
            } else {
                bp_p = (uint32_t)((s_bp.bp32[b] >> (2 * j)) & 0x3u);
            }
            cur_s = (bp_p << (10 - BITS)) | b;
        }
    }
    __syncwarp();
    return packed;
}

template <int K_BITS>
__device__ __forceinline__ void mc5_sealkv_seal_blocks_body(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    constexpr size_t BLK_BYTES = (K_BITS == 4) ? 1888u : 1376u;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;

    __shared__ float     s_lut[1024];
    __shared__ float     s_cost[4][1024];
    __shared__ float     s_best_c[4][256];
    __shared__ Mc5SealBp s_bp[4];
    __shared__ float     s_mu_hat[128];
    __shared__ float     s_target[4][16];
    __shared__ float     s_a_hat[16];
    __shared__ uint16_t  s_a_f16[16];
    __shared__ int8_t    s_qmu[128];
    __shared__ float     s_wmax[4];

    const int blk_rel = blockIdx.x, kvh = blockIdx.y, cta_z = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (blk_rel >= num_new_blks || kvh >= nkv) return;
    const int blk_idx = first_blk + blk_rel;
    if (blk_idx >= max_blocks) return;
    const int pos0 = 128 + blk_idx * 16;

    for (int i = tid; i < 1024; i += 128) {
        const __half h = *reinterpret_cast<const __half*>(&lut_f16[i]);
        s_lut[i] = __half2float(h);
    }
    __syncthreads();

    uint8_t* blk_out = sealed_buf + (((size_t)lane_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;
    const int total_warps = (int)gridDim.z * 4;
    const int wid = cta_z * 4 + warp;

    // Pass 1: K (K_BITS)
    {
        float sum = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum = __fadd_rn(sum, __bfloat162float(kt[tid]));
        }
        const float mean = __fmul_rn(sum, 1.0f / 16.0f);
        const float wmax = mc5_warp_max(fabsf(mean));
        if (lane == 0) s_wmax[warp] = wmax;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(__fmul_rn(mean, inv_smu))));
        const float mh = __fmul_rn((float)q, s_mu);
        s_qmu[tid] = (int8_t)q;
        s_mu_hat[tid] = mh;
        __syncthreads();

        // 4 warps compute all 16 token RMS norms in parallel with ZERO CTA barriers!
        for (int t = warp; t < 16; t += 4) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            float ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = lane + k * 32;
                const float r = __fsub_rn(__bfloat162float(kt[d]), s_mu_hat[d]);
                ss = __fmaf_rn(r, r, ss);
            }
            ss = mc5_warp_sum(ss);
            if (lane == 0) {
                const __half ha = __float2half_rn(sqrtf(__fmul_rn(ss, 1.0f / 128.0f)));
                s_a_f16[t] = *reinterpret_cast<const uint16_t*>(&ha);
                s_a_hat[t] = __half2float(ha);
            }
        }
        __syncthreads();

        if (cta_z == 0) {
            if (tid < 16) reinterpret_cast<uint16_t*>(blk_out)[tid] = s_a_f16[tid];
            if (tid == 0) {
                *reinterpret_cast<float*>(blk_out + 64) = s_mu;
                #pragma unroll
                for (int z = 0; z < 6; ++z) reinterpret_cast<uint32_t*>(blk_out + 72)[z] = 0u;
            }
            reinterpret_cast<int8_t*>(blk_out + 96)[tid] = s_qmu[tid];
        }
        for (int ch_idx = wid; ch_idx < 128; ch_idx += total_warps) {
            const int tk = ch_idx >> 3, c = ch_idx & 7;
            const size_t slot = (size_t)((pos0 + tk) & 4095);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float kv = __bfloat162float(k_tail[(((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128 + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(kv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = mc5_sealkv_viterbi_chain_warp<K_BITS>(
                s_lut, s_cost[warp], s_best_c[warp], s_bp[warp], s_target[warp], lane);
            if (lane == 0) {
                if constexpr (K_BITS == 4) reinterpret_cast<uint64_t*>(blk_out + 352)[ch_idx] = packed;
                else reinterpret_cast<uint32_t*>(blk_out + 352)[ch_idx] = (uint32_t)packed;
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Pass 2: V (2 bits)
    {
        float sum = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum = __fadd_rn(sum, __bfloat162float(vt[tid]));
        }
        const float mean = __fmul_rn(sum, 1.0f / 16.0f);
        const float wmax = mc5_warp_max(fabsf(mean));
        if (lane == 0) s_wmax[warp] = wmax;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(__fmul_rn(mean, inv_smu))));
        const float mh = __fmul_rn((float)q, s_mu);
        s_qmu[tid] = (int8_t)q;
        s_mu_hat[tid] = mh;
        __syncthreads();

        for (int t = warp; t < 16; t += 4) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            float ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = lane + k * 32;
                const float r = __fsub_rn(__bfloat162float(vt[d]), s_mu_hat[d]);
                ss = __fmaf_rn(r, r, ss);
            }
            ss = mc5_warp_sum(ss);
            if (lane == 0) {
                const __half ha = __float2half_rn(sqrtf(__fmul_rn(ss, 1.0f / 128.0f)));
                s_a_f16[t] = *reinterpret_cast<const uint16_t*>(&ha);
                s_a_hat[t] = __half2float(ha);
            }
        }
        __syncthreads();

        if (cta_z == 0) {
            if (tid < 16) reinterpret_cast<uint16_t*>(blk_out + 32)[tid] = s_a_f16[tid];
            if (tid == 0) *reinterpret_cast<float*>(blk_out + 68) = s_mu;
            reinterpret_cast<int8_t*>(blk_out + 224)[tid] = s_qmu[tid];
        }
        for (int ch_idx = wid; ch_idx < 128; ch_idx += total_warps) {
            const int tk = ch_idx >> 3, c = ch_idx & 7;
            const size_t slot = (size_t)((pos0 + tk) & 4095);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float vv = __bfloat162float(v_tail[(((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128 + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(vv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = mc5_sealkv_viterbi_chain_warp<2>(
                s_lut, s_cost[warp], s_best_c[warp], s_bp[warp], s_target[warp], lane);
            if (lane == 0) reinterpret_cast<uint32_t*>(blk_out + V_PACK_OFF)[ch_idx] = (uint32_t)packed;
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) mc5_sealkv_seal_blocks_k4v2(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    MC5_PDL_ENTRY();
    mc5_sealkv_seal_blocks_body<4>(k_tail, v_tail, sealed_buf, lut_f16, lane_id, nkv, max_blocks, first_blk, num_new_blks);
}

extern "C" __global__ void __launch_bounds__(128, 3) mc5_sealkv_seal_blocks_k2v2(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    MC5_PDL_ENTRY();
    mc5_sealkv_seal_blocks_body<2>(k_tail, v_tail, sealed_buf, lut_f16, lane_id, nkv, max_blocks, first_blk, num_new_blks);
}

// =============================================================================
// 3. Split-KV / Subgroup CP-KV Merge + Optional Inverse RHT-128 + Fused Sigmoid Gate!
//    Grid: (nq, rows, 1), Block: 32.
// =============================================================================
extern "C" __global__ void __launch_bounds__(32) mc5_attn_combine_gated(
    const float* __restrict__ part_o,      // [n_splits][rows][nq][128]
    const float* __restrict__ part_lse,    // [n_splits][rows][nq][2]
    const __nv_bfloat16* __restrict__ gate_bf16, // [rows][nq * 128] (nullable for ungated DWarp!)
    __nv_bfloat16* __restrict__ out_bf16,  // [rows][nq * 128]
    int rows, int nq, int n_splits, int do_unrot
) {
    MC5_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.0f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * 128 + lane * 4;
        const float4 po = *reinterpret_cast<const float4*>(part_o + ob);
        a0 = __fmaf_rn(po.x, w, a0);
        a1 = __fmaf_rn(po.y, w, a1);
        a2 = __fmaf_rn(po.z, w, a2);
        a3 = __fmaf_rn(po.w, w, a3);
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    a0 = __fmul_rn(a0, inv_l);
    a1 = __fmul_rn(a1, inv_l);
    a2 = __fmul_rn(a2, inv_l);
    a3 = __fmul_rn(a3, inv_l);
    if (do_unrot) {
        mc5_sealkv_unrot128_warp(a0, a1, a2, a3, lane);
    }
    const size_t out_off = ((size_t)row * nq + h) * 128 + lane * 4;
    if (gate_bf16 != nullptr) {
        const __nv_bfloat16* gp = gate_bf16 + out_off;
        a0 = __fmul_rn(a0, mc5_sigmoid(__bfloat162float(gp[0])));
        a1 = __fmul_rn(a1, mc5_sigmoid(__bfloat162float(gp[1])));
        a2 = __fmul_rn(a2, mc5_sigmoid(__bfloat162float(gp[2])));
        a3 = __fmul_rn(a3, mc5_sigmoid(__bfloat162float(gp[3])));
    }
    __nv_bfloat16* dst = out_bf16 + out_off;
    dst[0] = __float2bfloat16_rn(a0);
    dst[1] = __float2bfloat16_rn(a1);
    dst[2] = __float2bfloat16_rn(a2);
    dst[3] = __float2bfloat16_rn(a3);
}

// =============================================================================
// 4. Flash-GQA Tensor Core Attention (BF16 KV & SealKV K4V2 / K2V2)
//    Supports `gqa in {4, 8, 16}` (`gqa_shift in {2, 3, 4}`), `IS_PREFILL` (FA2),
//    Split-KV, Subgroup CP-KV (`cp_p_lo/cp_p_hi`), Tree-Mask, and fused `sigmoid(Gate)`!
// =============================================================================
template <bool IS_PREFILL>
__device__ __forceinline__ void mc5_attn_tc16_bf16_body(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k,
    const __nv_bfloat16* __restrict__ kv_v,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int n_splits, int rows_per_cta, int gqa_shift,
    float scale, const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi
) {
    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];
    __shared__ int      sQpos[16];
    __shared__ uint16_t sMask[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int gqa = 1 << gqa_shift;
    const int gqa_mask = gqa - 1;
    const int tree_base_pos = (tree_mask != nullptr) ? row_pos[0] : 0;

    int kvh, q_row_cnt, l_id, sp, q_base_h = 0, r0 = 0;
    if constexpr (IS_PREFILL) {
        const int h = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (h >= nq || r0 >= rows || sp >= n_splits) return;
        kvh = q_to_kvh[h];
        q_base_h = h;
        q_row_cnt = min(rows_per_cta, rows - r0);
        l_id = row_lane[r0];
    } else {
        kvh = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;
        q_base_h = kvh * gqa;
        const int n_r = min(rows_per_cta, rows - r0);
        q_row_cnt = n_r * gqa;
        l_id = row_lane[r0];
    }

    if (tid < 16) {
        sM[tid] = -3.402823466e+38f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
        if (tid < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + tid) : (r0 + (tid >> gqa_shift));
            sQpos[tid] = (tree_mask != nullptr) ? (tree_base_pos + r_idx) : row_pos[r_idx];
            sMask[tid] = (tree_mask != nullptr) ? tree_mask[r_idx] : 0u;
        } else {
            sQpos[tid] = -1;
            sMask[tid] = 0u;
        }
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> gqa_shift));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & gqa_mask));
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    int max_q_cta = sQpos[0];
    for (int i = 1; i < q_row_cnt; ++i) max_q_cta = max(max_q_cta, sQpos[i]);
    const int win_lo = (cp_p_hi > 0) ? cp_p_lo : 0;
    const int win_hi = (cp_p_hi > 0) ? min(cp_p_hi, max_q_cta + 1) : (max_q_cta + 1);
    int p_lo, p_hi;
    if (n_splits == 1) {
        p_lo = win_lo; p_hi = win_hi;
    } else {
        const int total = max(0, win_hi - win_lo);
        const int chunk = (((total + n_splits - 1) / n_splits) + 31) & ~31;
        p_lo = win_lo + sp * chunk;
        p_hi = min(win_hi, p_lo + chunk);
    }

    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    for (int p0 = p_lo; p0 < p_hi; p0 += 32) {
        for (int qidx = tid; qidx < 32 * 32; qidx += 128) {
            const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
            const int p = p0 + tk;
            if (p >= p_hi) {
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = make_uint2(0u, 0u);
            } else {
                const size_t off = (((size_t)l_id * kv_cap + (size_t)p) * nkv + kvh) * 128 + d4;
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(kv_k) + off);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(kv_v) + off);
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kb_row = warp * 8 + gid;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 8 + 2 * tig]);
            mc5_mma_bf16(sc, a0, a1, a2, a3, b0, b1);
        }
        sS[gid][warp * 8 + 2 * tig]         = __fmul_rn(sc[0], scale);
        sS[gid][warp * 8 + 2 * tig + 1]     = __fmul_rn(sc[1], scale);
        sS[gid + 8][warp * 8 + 2 * tig]     = __fmul_rn(sc[2], scale);
        sS[gid + 8][warp * 8 + 2 * tig + 1] = __fmul_rn(sc[3], scale);
        __syncthreads();

        const int key_pos = p0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            bool valid = (r < q_row_cnt) && (key_pos < p_hi) && (key_pos <= sQpos[r]);
            if (valid && tree_mask != nullptr && key_pos >= tree_base_pos) {
                const int bit = key_pos - tree_base_pos;
                valid = (bit < 16) && (((sMask[r] >> bit) & 1u) != 0u);
            }
            const float sv = valid ? sS[r][lane] : -3.402823466e+38f;
            const float tile_m = mc5_warp_max(sv);
            const float m_old = sM[r];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old > -1e37f && m_new > -1e37f) ? expf(__fsub_rn(m_old, m_new)) : 0.f;
            const float pv = (valid && m_new > -1e37f) ? expf(__fsub_rn(sv, m_new)) : 0.f;
            const float tile_l = mc5_warp_sum(pv);
            const __nv_bfloat16 pb = __float2bfloat16_rn(pv);
            sP[r][lane] = *reinterpret_cast<const uint16_t*>(&pb);
            if (lane == 0) { sM[r] = m_new; sL[r] = __fmaf_rn(sL[r], alpha, tile_l); sAlpha[r] = alpha; }
        }
        __syncthreads();

        const float a_hi = sAlpha[gid], a_lo = sAlpha[gid + 8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[c][0] = __fmul_rn(o_acc[c][0], a_hi);
            o_acc[c][1] = __fmul_rn(o_acc[c][1], a_hi);
            o_acc[c][2] = __fmul_rn(o_acc[c][2], a_lo);
            o_acc[c][3] = __fmul_rn(o_acc[c][3], a_lo);
        }
        #pragma unroll
        for (int kb = 0; kb < 32; kb += 16) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 2 * tig]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 2 * tig]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 8 + 2 * tig]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 8 + 2 * tig]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + gid;
                const uint32_t vb0 = (uint32_t)sV[kb + 2 * tig][col]     | ((uint32_t)sV[kb + 2 * tig + 1][col] << 16);
                const uint32_t vb1 = (uint32_t)sV[kb + 8 + 2 * tig][col] | ((uint32_t)sV[kb + 9 + 2 * tig][col] << 16);
                mc5_mma_bf16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    auto emit_row = [&](int qr, int idx0, int idx1) {
        if (qr >= q_row_cnt) return;
        const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> gqa_shift));
        const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & gqa_mask));
        if (n_splits == 1 && out_bf16 != nullptr && cp_p_hi <= 0) {
            const float inv_l = (sL[qr] > 0.f) ? (1.0f / sL[qr]) : 0.f;
            const size_t base = ((size_t)r_idx * nq + h_idx) * 128;
            __nv_bfloat16* dst = out_bf16 + base;
            const __nv_bfloat16* gp = (gate_bf16 != nullptr) ? (gate_bf16 + base) : nullptr;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                float y0 = __fmul_rn(o_acc[c][idx0], inv_l);
                float y1 = __fmul_rn(o_acc[c][idx1], inv_l);
                if (gp != nullptr) {
                    y0 = __fmul_rn(y0, mc5_sigmoid(__bfloat162float(gp[col + 0])));
                    y1 = __fmul_rn(y1, mc5_sigmoid(__bfloat162float(gp[col + 1])));
                }
                dst[col + 0] = __float2bfloat16_rn(y0);
                dst[col + 1] = __float2bfloat16_rn(y1);
            }
        } else {
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][idx0];
                part_o[o_base + col + 1] = o_acc[c][idx1];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[qr];
                part_lse[lse_idx + 1] = sL[qr];
            }
        }
    };
    emit_row(gid, 0, 1);
    emit_row(gid + 8, 2, 3);
}

extern "C" __global__ void __launch_bounds__(128) mc5_attn_gqa_tc_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k, const __nv_bfloat16* __restrict__ kv_v,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane,
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int n_splits, int rows_per_cta, int gqa_shift,
    float scale, const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi
) {
    MC5_PDL_ENTRY();
    mc5_attn_tc16_bf16_body<false>(q, kv_k, kv_v, gate_bf16, row_pos, row_lane, nullptr,
        part_o, part_lse, out_bf16, rows, nq, nkv, kv_cap, n_splits, rows_per_cta, gqa_shift,
        scale, tree_mask, cp_p_lo, cp_p_hi);
}

extern "C" __global__ void __launch_bounds__(128) mc5_attn_fa2_tc_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k, const __nv_bfloat16* __restrict__ kv_v,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int kv_cap, int n_splits, int rows_per_cta, float scale,
    const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi
) {
    MC5_PDL_ENTRY();
    mc5_attn_tc16_bf16_body<true>(q, kv_k, kv_v, gate_bf16, row_pos, row_lane, q_to_kvh,
        part_o, part_lse, out_bf16, rows, nq, nkv, kv_cap, n_splits, rows_per_cta, 4, scale,
        tree_mask, cp_p_lo, cp_p_hi);
}

// SealKV Tensor Core GQA & FA2 (`K_BITS in {4, 2}`) with fused `RHT128_inv` + `sigmoid(Gate)`!
template <int K_BITS, bool IS_PREFILL>
__device__ __forceinline__ void mc5_attn_tc16_sealkv_body(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev,
    const uint16_t* __restrict__ seal_lut_f16,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16,
    int rows, int nq, int nkv, int max_blocks, int n_splits, int rows_per_cta, int gqa_shift,
    float scale, const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi
) {
    constexpr size_t BLK_BYTES = (K_BITS == 4) ? 1888u : 1376u;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;

    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ uint16_t sLut[1024];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];
    __shared__ int      sQpos[16];
    __shared__ uint16_t sMask[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int gqa = 1 << gqa_shift;
    const int gqa_mask = gqa - 1;
    const int tree_base_pos = (tree_mask != nullptr) ? row_pos[0] : 0;

    int kvh, q_row_cnt, l_id, sp, q_base_h = 0, r0 = 0;
    if constexpr (IS_PREFILL) {
        const int h = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (h >= nq || r0 >= rows || sp >= n_splits) return;
        kvh = q_to_kvh[h];
        q_base_h = h;
        q_row_cnt = min(rows_per_cta, rows - r0);
        l_id = row_lane[r0];
    } else {
        kvh = blockIdx.x;
        r0 = blockIdx.y * rows_per_cta;
        sp = blockIdx.z;
        if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;
        q_base_h = kvh * gqa;
        const int n_r = min(rows_per_cta, rows - r0);
        q_row_cnt = n_r * gqa;
        l_id = row_lane[r0];
    }

    for (int i = tid; i < 1024; i += 128) sLut[i] = seal_lut_f16[i];
    if (tid < 16) {
        sM[tid] = -3.402823466e+38f; sL[tid] = 0.0f; sAlpha[tid] = 0.0f;
        if (tid < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + tid) : (r0 + (tid >> gqa_shift));
            sQpos[tid] = (tree_mask != nullptr) ? (tree_base_pos + r_idx) : row_pos[r_idx];
            sMask[tid] = (tree_mask != nullptr) ? tree_mask[r_idx] : 0u;
        } else {
            sQpos[tid] = -1; sMask[tid] = 0u;
        }
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> gqa_shift));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & gqa_mask));
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    int max_q_cta = sQpos[0];
    for (int i = 1; i < q_row_cnt; ++i) max_q_cta = max(max_q_cta, sQpos[i]);
    const int win_lo = (cp_p_hi > 0) ? (cp_p_lo & ~15) : 0;
    const int win_hi = (cp_p_hi > 0) ? min(cp_p_hi, max_q_cta + 1) : (max_q_cta + 1);
    int p_lo, p_hi;
    if (n_splits == 1) {
        p_lo = win_lo; p_hi = win_hi;
    } else {
        const int total = max(0, win_hi - win_lo);
        const int chunk = (((total + n_splits - 1) / n_splits) + 31) & ~31;
        p_lo = win_lo + sp * chunk;
        p_hi = min(win_hi, p_lo + chunk);
    }

    const int seal_end = seal_end_dev[l_id];
    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    for (int p0 = p_lo; p0 < p_hi; p0 += 32) {
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int sub_p0 = p0 + half_idx * 16;
            const int tk_base = half_idx * 16;
            if (sub_p0 >= p_hi) {
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                }
            } else if (sub_p0 < 128) {
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    const int p = sub_p0 + tk;
                    if (p >= p_hi) {
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    } else {
                        const size_t off = (((size_t)l_id * 128 + (size_t)p) * nkv + kvh) * 128 + d4;
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_sink) + off);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_sink) + off);
                    }
                }
            } else if (sub_p0 >= seal_end) {
                for (int qidx = tid; qidx < 16 * 32; qidx += 128) {
                    const int tk = qidx >> 5, d4 = (qidx & 31) * 4;
                    const int p = sub_p0 + tk;
                    if (p >= p_hi) {
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = make_uint2(0u, 0u);
                    } else {
                        const size_t slot = (size_t)(p & 4095);
                        const size_t off = (((size_t)l_id * 4096 + slot) * nkv + kvh) * 128 + d4;
                        *reinterpret_cast<uint2*>(&sK[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_tail) + off);
                        *reinterpret_cast<uint2*>(&sV[tk_base + tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_tail) + off);
                    }
                }
            } else {
                const int blk_idx = (sub_p0 - 128) >> 4;
                const int tk = tid >> 3, c = tid & 7, d0 = c * 16;
                if (sub_p0 + tk >= p_hi) {
                    #pragma unroll
                    for (int p2 = 0; p2 < 8; ++p2) {
                        *reinterpret_cast<uint32_t*>(&sK[tk_base + tk][d0 + 2 * p2]) = 0u;
                        *reinterpret_cast<uint32_t*>(&sV[tk_base + tk][d0 + 2 * p2]) = 0u;
                    }
                } else {
                    const uint8_t* blk_ptr = sealed_buf + (((size_t)l_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;
                    const uint16_t ak_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk);
                    const uint16_t av_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk);
                    const float ak = __half2float(*reinterpret_cast<const __half*>(&ak_bits));
                    const float av = __half2float(*reinterpret_cast<const __half*>(&av_bits));
                    const float s_muk = __ldg(reinterpret_cast<const float*>(blk_ptr + 64));
                    const float s_muv = __ldg(reinterpret_cast<const float*>(blk_ptr + 68));
                    const int8_t* muk_p = reinterpret_cast<const int8_t*>(blk_ptr + 96) + d0;
                    const int8_t* muv_p = reinterpret_cast<const int8_t*>(blk_ptr + 224) + d0;

                    uint64_t kw;
                    if constexpr (K_BITS == 4) kw = __ldg(reinterpret_cast<const uint64_t*>(blk_ptr + 352) + tid);
                    else kw = (uint64_t)__ldg(reinterpret_cast<const uint32_t*>(blk_ptr + 352) + tid);
                    const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(blk_ptr + V_PACK_OFF) + tid);

                    uint32_t sk = 0x155u, sv = 0x155u;
                    #pragma unroll
                    for (int p2 = 0; p2 < 8; ++p2) {
                        const int j0 = 2 * p2, j1 = 2 * p2 + 1;
                        sk = ((sk << K_BITS) | (uint32_t)((kw >> (K_BITS * j0)) & ((1u << K_BITS) - 1u))) & 0x3FFu;
                        const uint16_t lk0 = sLut[sk];
                        const float kval0 = __fmaf_rn(ak, __half2float(*reinterpret_cast<const __half*>(&lk0)), __fmul_rn((float)__ldg(muk_p + j0), s_muk));
                        sk = ((sk << K_BITS) | (uint32_t)((kw >> (K_BITS * j1)) & ((1u << K_BITS) - 1u))) & 0x3FFu;
                        const uint16_t lk1 = sLut[sk];
                        const float kval1 = __fmaf_rn(ak, __half2float(*reinterpret_cast<const __half*>(&lk1)), __fmul_rn((float)__ldg(muk_p + j1), s_muk));

                        sv = ((sv << 2) | ((vw >> (2 * j0)) & 0x3u)) & 0x3FFu;
                        const uint16_t lv0 = sLut[sv];
                        const float vval0 = __fmaf_rn(av, __half2float(*reinterpret_cast<const __half*>(&lv0)), __fmul_rn((float)__ldg(muv_p + j0), s_muv));
                        sv = ((sv << 2) | ((vw >> (2 * j1)) & 0x3u)) & 0x3FFu;
                        const uint16_t lv1 = sLut[sv];
                        const float vval1 = __fmaf_rn(av, __half2float(*reinterpret_cast<const __half*>(&lv1)), __fmul_rn((float)__ldg(muv_p + j1), s_muv));

                        const __nv_bfloat162 kb2 = __floats2bfloat162_rn(kval0, kval1);
                        const __nv_bfloat162 vb2 = __floats2bfloat162_rn(vval0, vval1);
                        *reinterpret_cast<uint32_t*>(&sK[tk_base + tk][d0 + j0]) = *reinterpret_cast<const uint32_t*>(&kb2);
                        *reinterpret_cast<uint32_t*>(&sV[tk_base + tk][d0 + j0]) = *reinterpret_cast<const uint32_t*>(&vb2);
                    }
                }
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kb_row = warp * 8 + gid;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 8 + 2 * tig]);
            mc5_mma_bf16(sc, a0, a1, a2, a3, b0, b1);
        }
        sS[gid][warp * 8 + 2 * tig]         = __fmul_rn(sc[0], scale);
        sS[gid][warp * 8 + 2 * tig + 1]     = __fmul_rn(sc[1], scale);
        sS[gid + 8][warp * 8 + 2 * tig]     = __fmul_rn(sc[2], scale);
        sS[gid + 8][warp * 8 + 2 * tig + 1] = __fmul_rn(sc[3], scale);
        __syncthreads();

        const int key_pos = p0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            bool valid = (r < q_row_cnt) && (key_pos < p_hi) && (key_pos <= sQpos[r]);
            if (valid && tree_mask != nullptr && key_pos >= tree_base_pos) {
                const int bit = key_pos - tree_base_pos;
                valid = (bit < 16) && (((sMask[r] >> bit) & 1u) != 0u);
            }
            const float sv = valid ? sS[r][lane] : -3.402823466e+38f;
            const float tile_m = mc5_warp_max(sv);
            const float m_old = sM[r];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old > -1e37f && m_new > -1e37f) ? expf(__fsub_rn(m_old, m_new)) : 0.f;
            const float pv = (valid && m_new > -1e37f) ? expf(__fsub_rn(sv, m_new)) : 0.f;
            const float tile_l = mc5_warp_sum(pv);
            const __nv_bfloat16 pb = __float2bfloat16_rn(pv);
            sP[r][lane] = *reinterpret_cast<const uint16_t*>(&pb);
            if (lane == 0) { sM[r] = m_new; sL[r] = __fmaf_rn(sL[r], alpha, tile_l); sAlpha[r] = alpha; }
        }
        __syncthreads();

        const float a_hi = sAlpha[gid], a_lo = sAlpha[gid + 8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[c][0] = __fmul_rn(o_acc[c][0], a_hi);
            o_acc[c][1] = __fmul_rn(o_acc[c][1], a_hi);
            o_acc[c][2] = __fmul_rn(o_acc[c][2], a_lo);
            o_acc[c][3] = __fmul_rn(o_acc[c][3], a_lo);
        }
        #pragma unroll
        for (int kb = 0; kb < 32; kb += 16) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 2 * tig]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 2 * tig]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 8 + 2 * tig]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 8 + 2 * tig]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + gid;
                const uint32_t vb0 = (uint32_t)sV[kb + 2 * tig][col]     | ((uint32_t)sV[kb + 2 * tig + 1][col] << 16);
                const uint32_t vb1 = (uint32_t)sV[kb + 8 + 2 * tig][col] | ((uint32_t)sV[kb + 9 + 2 * tig][col] << 16);
                mc5_mma_bf16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (n_splits == 1 && out_bf16 != nullptr && cp_p_hi <= 0) {
        // Reuse dead `sK`+`sV` SMEM (`17.4 KiB >= 8 KiB`) to unrotate + apply `sigmoid(Gate)`!
        float* sO = reinterpret_cast<float*>(&sK[0][0]);
        if (gid < q_row_cnt) {
            const float inv_l = (sL[gid] > 0.f) ? (1.0f / sL[gid]) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                sO[gid * 128 + col + 0] = __fmul_rn(o_acc[c][0], inv_l);
                sO[gid * 128 + col + 1] = __fmul_rn(o_acc[c][1], inv_l);
            }
        }
        if (gid + 8 < q_row_cnt) {
            const float inv_l = (sL[gid + 8] > 0.f) ? (1.0f / sL[gid + 8]) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                sO[(gid + 8) * 128 + col + 0] = __fmul_rn(o_acc[c][2], inv_l);
                sO[(gid + 8) * 128 + col + 1] = __fmul_rn(o_acc[c][3], inv_l);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int qr = warp * 4 + rr;
            if (qr < q_row_cnt) {
                const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> gqa_shift));
                const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & gqa_mask));
                const float4 a = *reinterpret_cast<const float4*>(sO + qr * 128 + lane * 4);
                float a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;
                mc5_sealkv_unrot128_warp(a0, a1, a2, a3, lane);
                const size_t base = ((size_t)r_idx * nq + h_idx) * 128 + lane * 4;
                if (gate_bf16 != nullptr) {
                    const __nv_bfloat16* gp = gate_bf16 + base;
                    a0 = __fmul_rn(a0, mc5_sigmoid(__bfloat162float(gp[0])));
                    a1 = __fmul_rn(a1, mc5_sigmoid(__bfloat162float(gp[1])));
                    a2 = __fmul_rn(a2, mc5_sigmoid(__bfloat162float(gp[2])));
                    a3 = __fmul_rn(a3, mc5_sigmoid(__bfloat162float(gp[3])));
                }
                __nv_bfloat16* dst = out_bf16 + base;
                dst[0] = __float2bfloat16_rn(a0);
                dst[1] = __float2bfloat16_rn(a1);
                dst[2] = __float2bfloat16_rn(a2);
                dst[3] = __float2bfloat16_rn(a3);
            }
        }
    } else {
        auto emit_part = [&](int qr, int idx0, int idx1) {
            if (qr >= q_row_cnt) return;
            const int r_idx = IS_PREFILL ? (r0 + qr) : (r0 + (qr >> gqa_shift));
            const int h_idx = IS_PREFILL ? q_base_h : (q_base_h + (qr & gqa_mask));
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][idx0];
                part_o[o_base + col + 1] = o_acc[c][idx1];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[qr];
                part_lse[lse_idx + 1] = sL[qr];
            }
        };
        emit_part(gid, 0, 1);
        emit_part(gid + 8, 2, 3);
    }
}

#define MC5_SEALKV_TC_KERNELS(NAME, KBITS) \
extern "C" __global__ void __launch_bounds__(128) mc5_attn_gqa_tc_sealkv_##NAME( \
    const float* __restrict__ q, \
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink, \
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail, \
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev, \
    const uint16_t* __restrict__ seal_lut_f16, const __nv_bfloat16* __restrict__ gate_bf16, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, \
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int max_blocks, int n_splits, int rows_per_cta, int gqa_shift, \
    float scale, const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi \
) { \
    MC5_PDL_ENTRY(); \
    mc5_attn_tc16_sealkv_body<KBITS, false>(q, k_sink, v_sink, k_tail, v_tail, sealed_buf, seal_end_dev, \
        seal_lut_f16, gate_bf16, row_pos, row_lane, nullptr, part_o, part_lse, out_bf16, rows, nq, nkv, \
        max_blocks, n_splits, rows_per_cta, gqa_shift, scale, tree_mask, cp_p_lo, cp_p_hi); \
} \
extern "C" __global__ void __launch_bounds__(128) mc5_attn_fa2_tc_sealkv_##NAME( \
    const float* __restrict__ q, \
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink, \
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail, \
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev, \
    const uint16_t* __restrict__ seal_lut_f16, const __nv_bfloat16* __restrict__ gate_bf16, \
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh, \
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ out_bf16, \
    int rows, int nq, int nkv, int max_blocks, int n_splits, int rows_per_cta, float scale, \
    const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi \
) { \
    MC5_PDL_ENTRY(); \
    mc5_attn_tc16_sealkv_body<KBITS, true>(q, k_sink, v_sink, k_tail, v_tail, sealed_buf, seal_end_dev, \
        seal_lut_f16, gate_bf16, row_pos, row_lane, q_to_kvh, part_o, part_lse, out_bf16, rows, nq, nkv, \
        max_blocks, n_splits, rows_per_cta, 4, scale, tree_mask, cp_p_lo, cp_p_hi); \
}

MC5_SEALKV_TC_KERNELS(k4v2, 4)
MC5_SEALKV_TC_KERNELS(k2v2, 2)
#undef MC5_SEALKV_TC_KERNELS

// =============================================================================
// 4b. High-Throughput GQA-Grouped FA2 Prefill (HD=128, 8 warps = 128 Q-rows/CTA,
//     Q in registers, cp.async double-buffered XOR-swizzled sK/sV, ldmatrix.x4)
//     + Zero-Unrot SealKV Dequant-Once (`mc5_sealkv_dequant_rot_{k4v2,k2v2}`).
//     Supports arbitrary per-rank GQA ratios (TP=1,2,3,4,6,8 via `q_to_kvh`),
//     reverse-causal tile scheduling, fused `RHT128_inv` + `sigmoid(Gate)`.
//     Strictly 0 `.local` stack spills, 32 KiB static SMEM, 100% PDL.
// =============================================================================
__device__ __forceinline__ unsigned mc5_cvt2_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ void mc5_ldm_x4(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mc5_ldm_x4_trans(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mc5_cp16(__nv_bfloat16* dst, const __nv_bfloat16* src, bool full) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    const int sz = full ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(sz));
}

// Exact L=10 trellis shift-register state immediately BEFORE symbol `j0` in a 16-symbol chain.
template <int BITS>
__device__ __forceinline__ uint32_t mc5_sealkv_state_before(uint64_t w, int j0) {
    if (j0 == 0) return 0x155u;
    constexpr uint32_t MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 4) {
        const uint32_t a = (uint32_t)((w >> (4 * (j0 - 3))) & 0xFu);
        const uint32_t b = (uint32_t)((w >> (4 * (j0 - 2))) & 0xFu);
        const uint32_t c = (uint32_t)((w >> (4 * (j0 - 1))) & 0xFu);
        return ((a << 8) | (b << 4) | c) & 0x3FFu;
    } else {
        uint32_t s = 0x155u;
        const int start = (j0 > 5) ? (j0 - 5) : 0;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int j = start + k;
            if (j < j0) {
                const uint32_t sym = (uint32_t)((w >> (2 * j)) & MASK);
                s = ((s << 2) | sym) & 0x3FFu;
            }
        }
        return s;
    }
}

// Dequantize [0 .. len) from SealKV (sink + sealed + tail) directly into rotated-space
// head-major BF16 scratch `out_k/out_v[nkv][out_stride][128]` (zero unrotation needed!).
// Grid: (ceil(len / 4), nkv, 1), Block: (128, 1, 1) (4 warps = 4 tokens/CTA).
template <int K_BITS>
__device__ __forceinline__ void mc5_sealkv_dequant_rot_body(
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ sealed_buf,
    const int* __restrict__ seal_end_dev,
    const uint16_t* __restrict__ seal_lut_f16,
    int lane_id, int nkv, int max_blocks, int len, int out_stride
) {
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? 1888u : 1376u;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;
    __shared__ uint16_t s_lut[1024];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_lut[tid + i * 128] = seal_lut_f16[tid + i * 128];
    __syncthreads();

    const int kvh  = blockIdx.y;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos  = (int)blockIdx.x * 4 + warp;
    if (kvh >= nkv || pos >= len) return;

    const int seal_end = seal_end_dev[lane_id];
    const int d_in = lane * 4;
    const size_t ooff = ((size_t)kvh * (size_t)out_stride + (size_t)pos) * 128 + d_in;

    if (pos < 128) {
        const size_t off = (((size_t)lane_id * 128 + (size_t)pos) * nkv + kvh) * 128 + d_in;
        *reinterpret_cast<uint2*>(out_k + ooff) = *reinterpret_cast<const uint2*>(k_sink + off);
        *reinterpret_cast<uint2*>(out_v + ooff) = *reinterpret_cast<const uint2*>(v_sink + off);
        return;
    }
    if (pos >= seal_end) {
        const size_t slot = (size_t)(pos & 4095);
        const size_t off = (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128 + d_in;
        *reinterpret_cast<uint2*>(out_k + ooff) = *reinterpret_cast<const uint2*>(k_tail + off);
        *reinterpret_cast<uint2*>(out_v + ooff) = *reinterpret_cast<const uint2*>(v_tail + off);
        return;
    }

    const int blk_idx = (pos - 128) >> 4;
    const int tk      = (pos - 128) & 15;
    const int c       = lane >> 2;
    const int j0      = (lane & 3) * 4;
    const int ch_idx  = (tk << 3) | c;
    const uint8_t* blk_ptr = sealed_buf + (((size_t)lane_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;

    const uint16_t ak_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk);
    const uint16_t av_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk);
    const float ak = __half2float(*reinterpret_cast<const __half*>(&ak_bits));
    const float av = __half2float(*reinterpret_cast<const __half*>(&av_bits));
    const float s_muk = __ldg(reinterpret_cast<const float*>(blk_ptr + 64));
    const float s_muv = __ldg(reinterpret_cast<const float*>(blk_ptr + 68));
    const int8_t* muk_p = reinterpret_cast<const int8_t*>(blk_ptr + 96) + d_in;
    const int8_t* muv_p = reinterpret_cast<const int8_t*>(blk_ptr + 224) + d_in;

    uint64_t kw;
    if constexpr (K_BITS == 4) {
        kw = __ldg(reinterpret_cast<const uint64_t*>(blk_ptr + 352) + ch_idx);
    } else {
        kw = (uint64_t)__ldg(reinterpret_cast<const uint32_t*>(blk_ptr + 352) + ch_idx);
    }
    const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(blk_ptr + V_PACK_OFF) + ch_idx);

    uint32_t sk = mc5_sealkv_state_before<K_BITS>(kw, j0);
    uint32_t sv = mc5_sealkv_state_before<2>((uint64_t)vw, j0);
    float kd[4], vd[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = j0 + i;
        sk = ((sk << K_BITS) | (uint32_t)((kw >> (K_BITS * j)) & ((1u << K_BITS) - 1u))) & 0x3FFu;
        const uint16_t lk = s_lut[sk];
        kd[i] = __fmaf_rn(ak, __half2float(*reinterpret_cast<const __half*>(&lk)),
                          __fmul_rn((float)__ldg(muk_p + i), s_muk));
        sv = ((sv << 2) | ((vw >> (2 * j)) & 0x3u)) & 0x3FFu;
        const uint16_t lv = s_lut[sv];
        vd[i] = __fmaf_rn(av, __half2float(*reinterpret_cast<const __half*>(&lv)),
                          __fmul_rn((float)__ldg(muv_p + i), s_muv));
    }
    const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kd[0], kd[1]);
    const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kd[2], kd[3]);
    const __nv_bfloat162 vb0 = __floats2bfloat162_rn(vd[0], vd[1]);
    const __nv_bfloat162 vb1 = __floats2bfloat162_rn(vd[2], vd[3]);
    *reinterpret_cast<uint2*>(out_k + ooff) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    *reinterpret_cast<uint2*>(out_v + ooff) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&vb0), *reinterpret_cast<const uint32_t*>(&vb1));
}

extern "C" __global__ void __launch_bounds__(128) mc5_sealkv_dequant_rot_k4v2(
    __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev,
    const uint16_t* __restrict__ seal_lut_f16,
    int lane_id, int nkv, int max_blocks, int len, int out_stride
) {
    MC5_PDL_ENTRY();
    mc5_sealkv_dequant_rot_body<4>(out_k, out_v, k_sink, v_sink, k_tail, v_tail,
        sealed_buf, seal_end_dev, seal_lut_f16, lane_id, nkv, max_blocks, len, out_stride);
}

extern "C" __global__ void __launch_bounds__(128) mc5_sealkv_dequant_rot_k2v2(
    __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    const __nv_bfloat16* __restrict__ k_sink, const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail, const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ sealed_buf, const int* __restrict__ seal_end_dev,
    const uint16_t* __restrict__ seal_lut_f16,
    int lane_id, int nkv, int max_blocks, int len, int out_stride
) {
    MC5_PDL_ENTRY();
    mc5_sealkv_dequant_rot_body<2>(out_k, out_v, k_sink, v_sink, k_tail, v_tail,
        sealed_buf, seal_end_dev, seal_lut_f16, lane_id, nkv, max_blocks, len, out_stride);
}

// High-throughput Blackwell BF16 Tensor-Core GQA-Grouped FlashAttention-2 Prefill (HD=128).
// Grid: (ceil(rows / (128 / max_g)), nkv, 1), Block: 256 (8 warps = 128 query rows/CTA).
// Static SMEM: 32 KiB (double-buffered K & V, reused in-place for warp RHT-128_inv when DO_UNROT).
template <bool HEAD_MAJOR_KV, bool DO_UNROT>
__device__ __forceinline__ void mc5_attn_prefill_gqa_tc_body(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap_or_stride, int pos0, int lane_id, float scale
) {
    constexpr int HD = 128;
    constexpr int BC = 32;
    constexpr int NT = 256;
    __shared__ alignas(16) __nv_bfloat16 smem[4 * BC * HD];

    const int kvh = blockIdx.y;
    if (kvh >= nkv) return;
    int q_lo = nq, q_hi = 0;
    for (int qh = 0; qh < nq; ++qh) {
        if (q_to_kvh[qh] == kvh) {
            if (qh < q_lo) q_lo = qh;
            q_hi = qh + 1;
        }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 128 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    // Reverse causal scheduling: launch longest causal tiles first to eliminate tail waves!
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int t_last = min(t0 + Br_t - 1, rows - 1);
    const int kmax   = pos0 + t_last;
    const int n_active = Br_t * g;

    const int rr0 = 16 * warp + gid;
    const int rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0  = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1  = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const int ctok0 = min(ttok0, rows - 1);
    const int ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = (ttok0 < rows) ? (pos0 + ttok0) : kmax;
    const int qpos1 = (ttok1 < rows) ? (pos0 + ttok1) : kmax;

    // Load Q fragments directly into registers (zero Q DRAM reloads across all K/V tiles!)
    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * tig;
        const float2 a0 = *reinterpret_cast<const float2*>(Q + qb0 + doff);
        const float2 a1 = *reinterpret_cast<const float2*>(Q + qb1 + doff);
        const float2 a2 = *reinterpret_cast<const float2*>(Q + qb0 + doff + 8);
        const float2 a3 = *reinterpret_cast<const float2*>(Q + qb1 + doff + 8);
        qf[ks][0] = mc5_cvt2_bf16(a0.x, a0.y);
        qf[ks][1] = mc5_cvt2_bf16(a1.x, a1.y);
        qf[ks][2] = mc5_cvt2_bf16(a2.x, a2.y);
        qf[ks][3] = mc5_cvt2_bf16(a3.x, a3.y);
    }

    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    const size_t kv_base = HEAD_MAJOR_KV
        ? ((size_t)kvh * (size_t)kv_cap_or_stride * HD)
        : (((size_t)lane_id * (size_t)kv_cap_or_stride * (size_t)nkv + (size_t)kvh) * HD);
    const size_t kv_stride = HEAD_MAJOR_KV ? (size_t)HD : ((size_t)nkv * HD);

    auto load_tile = [&](int stage, int s0g) {
        #pragma unroll
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key   = c >> 4;
            const int chunk = c & 15;
            const int gkey  = s0g + key;
            const bool valid = (gkey <= kmax);
            const int gk    = valid ? gkey : kmax;
            const int cs    = chunk ^ (key & 7);
            __nv_bfloat16* kd = smem + (stage * BC + key) * HD + (cs << 3);
            __nv_bfloat16* vd = smem + ((2 + stage) * BC + key) * HD + (cs << 3);
            const size_t off = kv_base + (size_t)gk * kv_stride + (chunk << 3);
            mc5_cp16(kd, K + off, valid);
            mc5_cp16(vd, V + off, valid);
        }
        asm volatile("cp.async.commit_group;");
    };

    const int n_tiles = kmax / BC + 1;
    load_tile(0, 0);
    if (n_tiles > 1) load_tile(1, BC);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = ti * BC;
        const int stage = ti & 1;
        if (ti + 1 < n_tiles) asm volatile("cp.async.wait_group 1;");
        else                  asm volatile("cp.async.wait_group 0;");
        __syncthreads();

        // 1. QK^T via mma.m16n8k16 + bank-conflict-free ldmatrix.x4
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const __nv_bfloat16* Kb = smem + stage * BC * HD;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3;
                const int cs    = chunk ^ (lkey & 7);
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Kb + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                mc5_ldm_x4(r0, r1, r2, r3, addr);
                mc5_mma_bf16(s[2 * j2],     qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], r0, r1);
                mc5_mma_bf16(s[2 * j2 + 1], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], r2, r3);
            }
        }

        // 2. Scale + Causal Mask + Online Softmax in registers
        const bool need_mask = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = __fmul_rn(s[j][e], scale);
                if (need_mask) {
                    const int key = s0 + 8 * j + 2 * tig + (e & 1);
                    const int qp  = (e < 2) ? qpos0 : qpos1;
                    if (key > qp || key > kmax) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const bool any0 = (mx0 > -1e29f), any1 = (mx1 > -1e29f);
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(__fsub_rn(m0, mn0)) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(__fsub_rn(m1, mn1)) : (any1 ? 0.f : 1.f);

        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(__fsub_rn(s[j][e], (e < 2) ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 = __fadd_rn(su0, p); else su1 = __fadd_rn(su1, p);
            }
        }
        su0 = __fadd_rn(su0, __shfl_xor_sync(0xFFFFFFFFu, su0, 1));
        su0 = __fadd_rn(su0, __shfl_xor_sync(0xFFFFFFFFu, su0, 2));
        su1 = __fadd_rn(su1, __shfl_xor_sync(0xFFFFFFFFu, su1, 1));
        su1 = __fadd_rn(su1, __shfl_xor_sync(0xFFFFFFFFu, su1, 2));
        l0 = __fmaf_rn(l0, al0, su0); m0 = mn0;
        l1 = __fmaf_rn(l1, al1, su1); m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                o[j][0] = __fmul_rn(o[j][0], al0);
                o[j][1] = __fmul_rn(o[j][1], al0);
            }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                o[j][2] = __fmul_rn(o[j][2], al1);
                o[j][3] = __fmul_rn(o[j][3], al1);
            }
        }

        // 3. P * V via mma.m16n8k16 + ldmatrix.x4.trans
        unsigned pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            pa[ks][0] = mc5_cvt2_bf16(s[2 * ks    ][0], s[2 * ks    ][1]);
            pa[ks][1] = mc5_cvt2_bf16(s[2 * ks    ][2], s[2 * ks    ][3]);
            pa[ks][2] = mc5_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            pa[ks][3] = mc5_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]);
        }
        const __nv_bfloat16* Vb = smem + (2 + stage) * BC * HD;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3;
                const int cs    = chunk ^ (lkey & 7);
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Vb + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                mc5_ldm_x4_trans(r0, r1, r2, r3, addr);
                mc5_mma_bf16(o[2 * jn],     pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], r0, r1);
                mc5_mma_bf16(o[2 * jn + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], r2, r3);
            }
        }
        __syncthreads();
        if (ti + 2 < n_tiles) load_tile(stage, (ti + 2) * BC);
    }

    const float il0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float il1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;

    if constexpr (!DO_UNROT) {
        if (ttok0 < rows) {
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD;
            __nv_bfloat16* dst = Out + ob;
            const __nv_bfloat16* gp = (gate_bf16 != nullptr) ? (gate_bf16 + ob) : nullptr;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                const int d = 8 * j + 2 * tig;
                float y0 = __fmul_rn(o[j][0], il0);
                float y1 = __fmul_rn(o[j][1], il0);
                if (gp != nullptr) {
                    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
                    y0 = __fmul_rn(y0, mc5_sigmoid(g2.x));
                    y1 = __fmul_rn(y1, mc5_sigmoid(g2.y));
                }
                *reinterpret_cast<__nv_bfloat162*>(dst + d) = __floats2bfloat162_rn(y0, y1);
            }
        }
        if (ttok1 < rows) {
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD;
            __nv_bfloat16* dst = Out + ob;
            const __nv_bfloat16* gp = (gate_bf16 != nullptr) ? (gate_bf16 + ob) : nullptr;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                const int d = 8 * j + 2 * tig;
                float y0 = __fmul_rn(o[j][2], il1);
                float y1 = __fmul_rn(o[j][3], il1);
                if (gp != nullptr) {
                    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
                    y0 = __fmul_rn(y0, mc5_sigmoid(g2.x));
                    y1 = __fmul_rn(y1, mc5_sigmoid(g2.y));
                }
                *reinterpret_cast<__nv_bfloat162*>(dst + d) = __floats2bfloat162_rn(y0, y1);
            }
        }
    } else {
        // Reuse dead 32 KiB SMEM (8 warps x 8 rows x 128 f32 = 32 KiB) for warp-local RHT-128_inv + sigmoid(Gate)
        __syncthreads();
        float* sO_w = reinterpret_cast<float*>(smem) + warp * (8 * HD);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float il = (half == 0) ? il0 : il1;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                const int d = 8 * j + 2 * tig;
                sO_w[gid * HD + d]     = __fmul_rn((half == 0) ? o[j][0] : o[j][2], il);
                sO_w[gid * HD + d + 1] = __fmul_rn((half == 0) ? o[j][1] : o[j][3], il);
            }
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 16 * warp + half * 8 + r;
                if (rr < n_active) {
                    const int ttok = t0 + rr / g;
                    if (ttok < rows) {
                        const int hed = q_lo + rr % g;
                        const float4 a = *reinterpret_cast<const float4*>(sO_w + r * HD + lane * 4);
                        float a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;
                        mc5_sealkv_unrot128_warp(a0, a1, a2, a3, lane);
                        const size_t base = ((size_t)ttok * nq + hed) * HD + lane * 4;
                        if (gate_bf16 != nullptr) {
                            const uint2 gr = *reinterpret_cast<const uint2*>(gate_bf16 + base);
                            const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
                            const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
                            a0 = __fmul_rn(a0, mc5_sigmoid(gf0.x));
                            a1 = __fmul_rn(a1, mc5_sigmoid(gf0.y));
                            a2 = __fmul_rn(a2, mc5_sigmoid(gf1.x));
                            a3 = __fmul_rn(a3, mc5_sigmoid(gf1.y));
                        }
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
                        *reinterpret_cast<uint2*>(Out + base) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&b0),
                            *reinterpret_cast<const uint32_t*>(&b1)
                        );
                    }
                }
            }
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) mc5_attn_prefill_gqa_tc_bf16(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id, float scale
) {
    MC5_PDL_ENTRY();
    mc5_attn_prefill_gqa_tc_body<false, false>(Q, K, V, gate_bf16, q_to_kvh, Out,
        rows, nq, nkv, kv_cap, pos0, lane_id, scale);
}

extern "C" __global__ void __launch_bounds__(256) mc5_attn_prefill_gqa_tc_sealkv_rot(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_rot,
    const __nv_bfloat16* __restrict__ V_rot,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const int* __restrict__ q_to_kvh,
    __nv_bfloat16* __restrict__ Out,
    int rows, int nq, int nkv, int pf_stride, int pos0, int lane_id, float scale
) {
    MC5_PDL_ENTRY();
    mc5_attn_prefill_gqa_tc_body<true, true>(Q, K_rot, V_rot, gate_bf16, q_to_kvh, Out,
        rows, nq, nkv, pf_stride, pos0, lane_id, scale);
}

// =============================================================================
// 5. General Warp-Per-Head Split-KV Decode Attention (BF16 KV)
//    Handles TP=3, TP=6 non-power-of-2 GQA AND heterogeneous multi-lane batches!
//    Grid: (nq, rows, n_splits), Block: 32.
// =============================================================================
extern "C" __global__ void __launch_bounds__(32) mc5_attn_dec_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k, const __nv_bfloat16* __restrict__ kv_v,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o, float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int n_splits, float scale,
    const uint16_t* __restrict__ tree_mask, int cp_p_lo, int cp_p_hi
) {
    MC5_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int tree_base = (tree_mask != nullptr) ? row_pos[0] : 0;
    const int q_pos = (tree_mask != nullptr) ? (tree_base + row) : row_pos[row];
    const uint16_t tmask = (tree_mask != nullptr) ? tree_mask[row] : 0u;
    const int l_id = row_lane[row];
    const int kvh  = q_to_kvh[h];
    const int win_lo = (cp_p_hi > 0) ? cp_p_lo : 0;
    const int win_hi = (cp_p_hi > 0) ? min(cp_p_hi, q_pos + 1) : (q_pos + 1);
    const int total = max(0, win_hi - win_lo);
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = win_lo + sp * chunk;
    const int p_hi = min(win_hi, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;

    if (p_lo >= p_hi) {
        if (lane == 0) { part_lse[lse_idx + 0] = -3.402823466e+38f; part_lse[lse_idx + 1] = 0.0f; }
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float m_max = -3.402823466e+38f, l_sum = 0.f;

    const __nv_bfloat16* kb = kv_k + ((size_t)l_id * kv_cap * nkv) * 128;
    const __nv_bfloat16* vb = kv_v + ((size_t)l_id * kv_cap * nkv) * 128;
    for (int p = p_lo; p < p_hi; ++p) {
        if (tree_mask != nullptr && p >= tree_base) {
            const int bit = p - tree_base;
            if (bit >= 16 || ((tmask >> bit) & 1u) == 0u) continue;
        }
        const size_t off = ((size_t)p * nkv + kvh) * 128 + lane * 4;
        const uint2 kr = *reinterpret_cast<const uint2*>(kb + off);
        const uint2 vr = *reinterpret_cast<const uint2*>(vb + off);
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
        float dot = __fmaf_rn(q4.x, kf0.x, __fmul_rn(q4.y, kf0.y));
        dot = __fmaf_rn(q4.z, kf1.x, __fmaf_rn(q4.w, kf1.y, dot));
        const float score = __fmul_rn(mc5_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vf0.x));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vf0.y));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vf1.x));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, vf1.y));
    }
    *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
    if (lane == 0) { part_lse[lse_idx + 0] = m_max; part_lse[lse_idx + 1] = l_sum; }
}

// =============================================================================
// 6. Speculative Branch-B Accepted KV Slot Relocator (`BF16` & `SealKV`)
//    Grid: (nkv, 1, 1), Block: 128. Sequential j-loop prevents aliasing when dst <= src.
// =============================================================================
extern "C" __global__ void __launch_bounds__(128) mc5_kv_relocate_slots(
    void* __restrict__ k0, void* __restrict__ k1,
    void* __restrict__ v0, void* __restrict__ v1,
    int is_sealkv, int lane_id, int nkv, int kv_cap,
    int dst_pos0, int src_pos0, int count
) {
    MC5_PDL_ENTRY();
    const int kvh = blockIdx.x, tid = threadIdx.x;
    if (kvh >= nkv || count <= 0 || dst_pos0 == src_pos0) return;
    for (int j = 0; j < count; ++j) {
        const int dp = dst_pos0 + j, sp = src_pos0 + j;
        if (is_sealkv) {
            uint16_t* ks = reinterpret_cast<uint16_t*>(k0);
            uint16_t* kt = reinterpret_cast<uint16_t*>(k1);
            uint16_t* vs = reinterpret_cast<uint16_t*>(v0);
            uint16_t* vt = reinterpret_cast<uint16_t*>(v1);
            const uint16_t kv = (sp < 128)
                ? ks[(((size_t)lane_id * 128 + (size_t)sp) * nkv + kvh) * 128 + tid]
                : kt[(((size_t)lane_id * 4096 + (size_t)(sp & 4095)) * nkv + kvh) * 128 + tid];
            const uint16_t vv = (sp < 128)
                ? vs[(((size_t)lane_id * 128 + (size_t)sp) * nkv + kvh) * 128 + tid]
                : vt[(((size_t)lane_id * 4096 + (size_t)(sp & 4095)) * nkv + kvh) * 128 + tid];
            __syncthreads();
            if (dp < 128) {
                ks[(((size_t)lane_id * 128 + (size_t)dp) * nkv + kvh) * 128 + tid] = kv;
                vs[(((size_t)lane_id * 128 + (size_t)dp) * nkv + kvh) * 128 + tid] = vv;
            } else {
                kt[(((size_t)lane_id * 4096 + (size_t)(dp & 4095)) * nkv + kvh) * 128 + tid] = kv;
                vt[(((size_t)lane_id * 4096 + (size_t)(dp & 4095)) * nkv + kvh) * 128 + tid] = vv;
            }
            __syncthreads();
        } else {
            uint16_t* kb = reinterpret_cast<uint16_t*>(k0);
            uint16_t* vb = reinterpret_cast<uint16_t*>(v0);
            const uint16_t kv = kb[(((size_t)lane_id * kv_cap + (size_t)sp) * nkv + kvh) * 128 + tid];
            const uint16_t vv = vb[(((size_t)lane_id * kv_cap + (size_t)sp) * nkv + kvh) * 128 + tid];
            __syncthreads();
            kb[(((size_t)lane_id * kv_cap + (size_t)dp) * nkv + kvh) * 128 + tid] = kv;
            vb[(((size_t)lane_id * kv_cap + (size_t)dp) * nkv + kvh) * 128 + tid] = vv;
            __syncthreads();
        }
    }
}
