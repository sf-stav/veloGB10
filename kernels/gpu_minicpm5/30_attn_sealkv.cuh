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
// 2. SealKV L=10 (1,024-state) Viterbi Block Sealers (`K4V2` 3.69 bpw, `K2V2` 2.69 bpw)
// =============================================================================
template <int BITS>
__device__ __forceinline__ uint64_t mc5_sealkv_viterbi_chain_warp(
    const float* __restrict__ s_lut,
    float (&s_cost0)[1024],
    float (&s_cost1)[1024],
    uint64_t (&s_bp)[1024],
    const float (&s_target)[16],
    int lane
) {
    for (int s = lane; s < 1024; s += 32) {
        s_cost0[s] = (s == 0x155) ? 0.0f : 1.0e30f;
        s_bp[s] = 0ULL;
    }
    __syncwarp();

    for (int j = 0; j < 16; ++j) {
        const float x = s_target[j];
        const float* c_in = (j & 1) ? s_cost1 : s_cost0;
        float* c_out      = (j & 1) ? s_cost0 : s_cost1;
        const int sh = 4 * j;
        for (int s = lane; s < 1024; s += 32) {
            const float diff = __fsub_rn(x, s_lut[s]);
            const float dist2 = __fmul_rn(diff, diff);
            const uint32_t base_prev = (uint32_t)s >> BITS;
            float best_c = 1.0e31f;
            uint32_t best_p = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < (1u << BITS); ++p) {
                const uint32_t sp = (p << (10 - BITS)) | base_prev;
                const float cand = c_in[sp];
                if (cand < best_c) { best_c = cand; best_p = p; }
            }
            c_out[s] = __fadd_rn(best_c, dist2);
            s_bp[s] |= ((uint64_t)best_p) << sh;
        }
        __syncwarp();
    }

    float min_c = 1.0e31f;
    uint32_t best_s = 0u;
    for (int s = lane; s < 1024; s += 32) {
        const float c = s_cost0[s];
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
            const uint32_t bp_p = (uint32_t)((s_bp[cur_s] >> (4 * j)) & 0xFu);
            cur_s = (bp_p << (10 - BITS)) | (cur_s >> BITS);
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

    __shared__ float    s_lut[1024];
    __shared__ float    s_cost0[2][1024];
    __shared__ float    s_cost1[2][1024];
    __shared__ uint64_t s_bp[2][1024];
    __shared__ float    s_mu_hat[128];
    __shared__ float    s_target[2][16];
    __shared__ float    s_a_hat[16];
    __shared__ uint16_t s_a_f16[16];
    __shared__ int8_t   s_qmu[128];

    const int blk_rel = blockIdx.x, kvh = blockIdx.y, cta_z = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (blk_rel >= num_new_blks || kvh >= nkv || cta_z >= 32) return;
    const int blk_idx = first_blk + blk_rel;
    if (blk_idx >= max_blocks) return;
    const int pos0 = 128 + blk_idx * 16;

    for (int i = tid; i < 1024; i += 64) {
        const __half h = *reinterpret_cast<const __half*>(&lut_f16[i]);
        s_lut[i] = __half2float(h);
    }
    __syncthreads();

    uint8_t* blk_out = sealed_buf + (((size_t)lane_id * max_blocks + blk_idx) * nkv + kvh) * BLK_BYTES;

    // Pass 1: K (K_BITS)
    {
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum0 = __fadd_rn(sum0, __bfloat162float(kt[2 * tid]));
            sum1 = __fadd_rn(sum1, __bfloat162float(kt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f), mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = mc5_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu), mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid] = (int8_t)q0; s_qmu[2 * tid + 1] = (int8_t)q1;
        s_mu_hat[2 * tid] = mh0; s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* kt = k_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            const float r0 = __fsub_rn(__bfloat162float(kt[2 * tid]), mh0);
            const float r1 = __fsub_rn(__bfloat162float(kt[2 * tid + 1]), mh1);
            const float ss = mc5_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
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
            reinterpret_cast<int8_t*>(blk_out + 96)[2 * tid]     = s_qmu[2 * tid];
            reinterpret_cast<int8_t*>(blk_out + 96)[2 * tid + 1] = s_qmu[2 * tid + 1];
        }
        const int wid = cta_z * 2 + warp;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ch_idx = wid * 2 + pass;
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
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane);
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
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            sum0 = __fadd_rn(sum0, __bfloat162float(vt[2 * tid]));
            sum1 = __fadd_rn(sum1, __bfloat162float(vt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f), mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = mc5_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu), mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid] = (int8_t)q0; s_qmu[2 * tid + 1] = (int8_t)q1;
        s_mu_hat[2 * tid] = mh0; s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t slot = (size_t)((pos0 + t) & 4095);
            const __nv_bfloat16* vt = v_tail + (((size_t)lane_id * 4096 + slot) * nkv + kvh) * 128;
            const float r0 = __fsub_rn(__bfloat162float(vt[2 * tid]), mh0);
            const float r1 = __fsub_rn(__bfloat162float(vt[2 * tid + 1]), mh1);
            const float ss = mc5_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
                const __half ha = __float2half_rn(sqrtf(__fmul_rn(ss, 1.0f / 128.0f)));
                s_a_f16[t] = *reinterpret_cast<const uint16_t*>(&ha);
                s_a_hat[t] = __half2float(ha);
            }
        }
        __syncthreads();
        if (cta_z == 0) {
            if (tid < 16) reinterpret_cast<uint16_t*>(blk_out + 32)[tid] = s_a_f16[tid];
            if (tid == 0) *reinterpret_cast<float*>(blk_out + 68) = s_mu;
            reinterpret_cast<int8_t*>(blk_out + 224)[2 * tid]     = s_qmu[2 * tid];
            reinterpret_cast<int8_t*>(blk_out + 224)[2 * tid + 1] = s_qmu[2 * tid + 1];
        }
        const int wid = cta_z * 2 + warp;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ch_idx = wid * 2 + pass;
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
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane);
            if (lane == 0) reinterpret_cast<uint32_t*>(blk_out + V_PACK_OFF)[ch_idx] = (uint32_t)packed;
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) mc5_sealkv_seal_blocks_k4v2(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    uint8_t* __restrict__ sealed_buf,
    const uint16_t* __restrict__ lut_f16,
    int lane_id, int nkv, int max_blocks, int first_blk, int num_new_blks
) {
    MC5_PDL_ENTRY();
    mc5_sealkv_seal_blocks_body<4>(k_tail, v_tail, sealed_buf, lut_f16, lane_id, nkv, max_blocks, first_blk, num_new_blks);
}

extern "C" __global__ void __launch_bounds__(64) mc5_sealkv_seal_blocks_k2v2(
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
