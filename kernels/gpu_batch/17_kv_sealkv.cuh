// ===================================================================================================
// 17_kv_sealkv.cuh — SealKV Lossy-Trellis KV Cache Compression for GpuModel (hd = 128 * nsub)
// ===================================================================================================
// Exact L=10 (1,024-state, 2 KiB FP16 bijective Gaussian quantile LUT) Viterbi trellis sealer +
// orthogonal RHT-128 block rotation (generalized to any head_dim = 128 * nsub, nsub in {1, 2, 4}:
// hd=128 -> nsub=1, Qwen4/Qwen3.5 hd=256 -> nsub=2, DeepSeek hd=512 -> nsub=4).
//
// 3-zone layout per (slot, kvh):
//   [0 .. 128)           : k_sink / v_sink  — exact rotated BF16 attention sinks
//   [128 .. seal_end)    : sealed_buf       — 16-token x 128-dim BMS + L=10 Viterbi blocks
//                          K4V2: 1888 B/blk (118 B/tok/subhead = 3.69 bpw, 4.34x vs BF16)
//                          K2V2: 1376 B/blk ( 86 B/tok/subhead = 2.69 bpw, 5.95x vs BF16)
//   [seal_end .. pos]    : k_tail / v_tail  — 2048-entry rotated BF16 ring buffer (pos & 2047)
//
// CUDA-graph safety: every attention kernel reads `sd->seal_end_dev[slot]` dynamically from fixed
// device memory, and `SEALKV_SEAL_LAG = 256 >> MAX_VERIFY = 16` guarantees speculative/tree verify
// writes always land in unsealed BF16 sink/tail (zero seal rollback ever needed).
// Zero .local spills across all kernels.
// ===================================================================================================

#define SEALKV_SINK_CAP       128
#define SEALKV_TAIL_CAP       2048
#define SEALKV_TAIL_MASK      2047
#define SEALKV_BLK_TOKENS     16
#define SEALKV_K4V2_BLK_BYTES 1888u
#define SEALKV_K2V2_BLK_BYTES 1376u

struct SealKvDesc {
    __nv_bfloat16*     k_sink;       // [kv_slots][nkv][128][hd]
    __nv_bfloat16*     v_sink;       // [kv_slots][nkv][128][hd]
    __nv_bfloat16*     k_tail;       // [kv_slots][nkv][2048][hd]
    __nv_bfloat16*     v_tail;       // [kv_slots][nkv][2048][hd]
    uint8_t*           sealed_buf;   // [kv_slots][nkv][max_blocks][nsub] * BLK_BYTES
    const int*         seal_end_dev; // [kv_slots]
    const uint16_t*    lut_f16;      // [1024] FP16 Gaussian quantile LUT
    unsigned long long max_blocks;
};

__device__ __forceinline__ float sealkv_sign(int d) {
    uint32_t x = (uint32_t)d * 0x9E3779B9u ^ 0x5EA14B56u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Forward orthogonal RHT-128: y = (1/sqrt(128)) * H_128 * (sigma .* x), 1 warp, 4 dims/lane, 0 SMEM.
__device__ __forceinline__ void sealkv_rht128_fwd_warp(
    float& a0, float& a1, float& a2, float& a3, int lane
) {
    const int base_d = lane * 4;
    a0 = __fmul_rn(a0, sealkv_sign(base_d + 0));
    a1 = __fmul_rn(a1, sealkv_sign(base_d + 1));
    a2 = __fmul_rn(a2, sealkv_sign(base_d + 2));
    a3 = __fmul_rn(a3, sealkv_sign(base_d + 3));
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
    a0 = __fmul_rn(a0, INV_SQRT128);
    a1 = __fmul_rn(a1, INV_SQRT128);
    a2 = __fmul_rn(a2, INV_SQRT128);
    a3 = __fmul_rn(a3, INV_SQRT128);
}

// Inverse orthogonal RHT-128: x = sigma .* ((1/sqrt(128)) * H_128 * y), 1 warp, 4 dims/lane, 0 SMEM.
__device__ __forceinline__ void sealkv_unrot128_warp(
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
    a0 = __fmul_rn(__fmul_rn(a0, INV_SQRT128), sealkv_sign(base_d + 0));
    a1 = __fmul_rn(__fmul_rn(a1, INV_SQRT128), sealkv_sign(base_d + 1));
    a2 = __fmul_rn(__fmul_rn(a2, INV_SQRT128), sealkv_sign(base_d + 2));
    a3 = __fmul_rn(__fmul_rn(a3, INV_SQRT128), sealkv_sign(base_d + 3));
}

// Exact L=10 trellis shift-register state immediately BEFORE symbol `j0` in a 16-symbol chain.
// Eliminates cross-lane serialization during SIMD warp decode for hd in {128, 256, 512}.
template <int BITS>
__device__ __forceinline__ uint32_t sealkv_state_before(uint64_t w, int j0) {
    if (j0 == 0) return 0x155u;
    constexpr uint32_t MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 4) {
        // j0 >= 4: 3 prior 4-bit symbols (>= 10 bits) completely determine the 10-bit shift register.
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

// 2-warp (64-thread) reductions used by the block sealer (0 .local spills).
__device__ __forceinline__ float sealkv_sum64(float v) {
    __shared__ float s_w[2];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if ((tid & 31) == 0) s_w[tid >> 5] = v;
    __syncthreads();
    const float tot = __fadd_rn(s_w[0], s_w[1]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float sealkv_max64(float v) {
    __shared__ float s_w[2];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if ((tid & 31) == 0) s_w[tid >> 5] = v;
    __syncthreads();
    const float tot = fmaxf(s_w[0], s_w[1]);
    __syncthreads();
    return tot;
}

// ---------------------------------------------------------------------------------------------------
// 1. write_kv_sealkv_b: Decode / verify RHT-128 rotation + sink/tail write.
//    Grid: (batch * nkv * nsub, 1, 1), Block: (32, 1, 1).
// ---------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) write_kv_sealkv_b(
    const SealKvDesc* __restrict__ sd,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int* __restrict__ pos,
    int nkv, int hd, int batch,
    const int* __restrict__ slot_ids
) {
    const int nsub = hd >> 7;
    const int blk = blockIdx.x;
    if (blk >= batch * nkv * nsub) return;
    const int sub = blk % nsub;
    const int tmp = blk / nsub;
    const int kvh = tmp % nkv;
    const int b   = tmp / nkv;
    const int lane = threadIdx.x;
    const int d0 = sub * 128 + lane * 4;
    const int p = pos[b];
    const int slot = slot_ids ? slot_ids[b] : 0;

    const __nv_bfloat16* ks = k + ((size_t)b * nkv + kvh) * hd + d0;
    const __nv_bfloat16* vs = v + ((size_t)b * nkv + kvh) * hd + d0;
    float k0 = b2f(ks[0]), k1 = b2f(ks[1]), k2 = b2f(ks[2]), k3 = b2f(ks[3]);
    float v0 = b2f(vs[0]), v1 = b2f(vs[1]), v2 = b2f(vs[2]), v3 = b2f(vs[3]);
    sealkv_rht128_fwd_warp(k0, k1, k2, k3, lane);
    sealkv_rht128_fwd_warp(v0, v1, v2, v3, lane);

    __nv_bfloat16* kd;
    __nv_bfloat16* vd;
    if (p < SEALKV_SINK_CAP) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP + (size_t)p) * hd + d0;
        kd = sd->k_sink + off;
        vd = sd->v_sink + off;
    } else {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(p & SEALKV_TAIL_MASK)) * hd + d0;
        kd = sd->k_tail + off;
        vd = sd->v_tail + off;
    }
    kd[0] = __float2bfloat16_rn(k0); kd[1] = __float2bfloat16_rn(k1);
    kd[2] = __float2bfloat16_rn(k2); kd[3] = __float2bfloat16_rn(k3);
    vd[0] = __float2bfloat16_rn(v0); vd[1] = __float2bfloat16_rn(v1);
    vd[2] = __float2bfloat16_rn(v2); vd[3] = __float2bfloat16_rn(v3);
}

// ---------------------------------------------------------------------------------------------------
// 2. write_kv_prefill_sealkv_b: Prefill sub-chunk RHT-128 rotation + sink/tail write.
//    Grid: (sub_n * nkv * nsub, 1, 1), Block: (32, 1, 1).
// ---------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) write_kv_prefill_sealkv_b(
    const SealKvDesc* __restrict__ sd,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int slot, int nkv, int hd, int sub_n, int sub_ps
) {
    const int nsub = hd >> 7;
    const int blk = blockIdx.x;
    if (blk >= sub_n * nkv * nsub) return;
    const int sub = blk % nsub;
    const int tmp = blk / nsub;
    const int kvh = tmp % nkv;
    const int t   = tmp / nkv;
    const int lane = threadIdx.x;
    const int d0 = sub * 128 + lane * 4;
    const int p = sub_ps + t;

    const __nv_bfloat16* ks = k + ((size_t)t * nkv + kvh) * hd + d0;
    const __nv_bfloat16* vs = v + ((size_t)t * nkv + kvh) * hd + d0;
    float k0 = b2f(ks[0]), k1 = b2f(ks[1]), k2 = b2f(ks[2]), k3 = b2f(ks[3]);
    float v0 = b2f(vs[0]), v1 = b2f(vs[1]), v2 = b2f(vs[2]), v3 = b2f(vs[3]);
    sealkv_rht128_fwd_warp(k0, k1, k2, k3, lane);
    sealkv_rht128_fwd_warp(v0, v1, v2, v3, lane);

    __nv_bfloat16* kd;
    __nv_bfloat16* vd;
    if (p < SEALKV_SINK_CAP) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP + (size_t)p) * hd + d0;
        kd = sd->k_sink + off;
        vd = sd->v_sink + off;
    } else {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(p & SEALKV_TAIL_MASK)) * hd + d0;
        kd = sd->k_tail + off;
        vd = sd->v_tail + off;
    }
    kd[0] = __float2bfloat16_rn(k0); kd[1] = __float2bfloat16_rn(k1);
    kd[2] = __float2bfloat16_rn(k2); kd[3] = __float2bfloat16_rn(k3);
    vd[0] = __float2bfloat16_rn(v0); vd[1] = __float2bfloat16_rn(v1);
    vd[2] = __float2bfloat16_rn(v2); vd[3] = __float2bfloat16_rn(v3);
}

// ---------------------------------------------------------------------------------------------------
// 3. rotate_q_sealkv_b: Rotate Q once per decode/verify attention call into packed FP32 [B, nh, hd].
//    Grid: (batch * nh * nsub, 1, 1), Block: (32, 1, 1).
// ---------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) rotate_q_sealkv_b(
    float* __restrict__ q_rot,
    const __nv_bfloat16* __restrict__ q,
    int nh, int hd, int batch, int q_pitch
) {
    const int nsub = hd >> 7;
    const int blk = blockIdx.x;
    if (blk >= batch * nh * nsub) return;
    const int sub = blk % nsub;
    const int tmp = blk / nsub;
    const int qh  = tmp % nh;
    const int b   = tmp / nh;
    const int lane = threadIdx.x;
    const int d0 = sub * 128 + lane * 4;

    const __nv_bfloat16* qs = q + (size_t)b * q_pitch + (size_t)qh * hd + d0;
    float a0 = b2f(qs[0]), a1 = b2f(qs[1]), a2 = b2f(qs[2]), a3 = b2f(qs[3]);
    sealkv_rht128_fwd_warp(a0, a1, a2, a3, lane);

    float* qd = q_rot + ((size_t)b * nh + qh) * hd + d0;
    qd[0] = a0; qd[1] = a1; qd[2] = a2; qd[3] = a3;
}

// ---------------------------------------------------------------------------------------------------
// 4. compact_kv_sealkv_b: Two-pass tree-verify KV compaction inside sink/tail (exact BF16).
//    Grid: grid(len * nkv * hd), Block: (256, 1, 1).
// ---------------------------------------------------------------------------------------------------
extern "C" __global__ void compact_kv_sealkv_b(
    const SealKvDesc* __restrict__ sd,
    __nv_bfloat16* __restrict__ ks,
    __nv_bfloat16* __restrict__ vs,
    const int* __restrict__ src_pos,
    int len, int pos_start, int slot, int nkv, int hd, int dir
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = len * nkv * hd;
    if (idx >= total) return;
    const int d   = idx % hd;
    const int tmp = idx / hd;
    const int kvh = tmp % nkv;
    const int k   = tmp / nkv;
    const int p   = (dir == 0) ? (pos_start + src_pos[k]) : (pos_start + k);

    __nv_bfloat16* kp;
    __nv_bfloat16* vp;
    if (p < SEALKV_SINK_CAP) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP + (size_t)p) * hd + d;
        kp = sd->k_sink + off;
        vp = sd->v_sink + off;
    } else {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(p & SEALKV_TAIL_MASK)) * hd + d;
        kp = sd->k_tail + off;
        vp = sd->v_tail + off;
    }
    if (dir == 0) {
        ks[idx] = *kp;
        vs[idx] = *vp;
    } else {
        *kp = ks[idx];
        *vp = vs[idx];
    }
}

// ---------------------------------------------------------------------------------------------------
// 5. Warp-parallel L=10 (1,024-state) Viterbi encoder + 32-CTA Block Sealer (0 .local spills!)
//    Grid: (num_new_blks, nkv * nsub, 32), Block: (64, 1, 1) = 2 warps/CTA, 36.8 KiB static SMEM.
// ---------------------------------------------------------------------------------------------------
template <int BITS>
__device__ __forceinline__ uint64_t sealkv_viterbi_chain_warp(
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
                if (cand < best_c) {
                    best_c = cand;
                    best_p = p;
                }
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
        if (c < min_c) {
            min_c = c;
            best_s = (uint32_t)s;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, min_c, off);
        const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        if (oc < min_c || (oc == min_c && os < best_s)) {
            min_c = oc;
            best_s = os;
        }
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
__device__ __forceinline__ void sealkv_seal_blocks_body(
    const SealKvDesc* __restrict__ sd,
    int slot, int nkv, int hd, int first_blk, int num_new_blks
) {
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? SEALKV_K4V2_BLK_BYTES : SEALKV_K2V2_BLK_BYTES;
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

    const int nsub     = hd >> 7;
    const int blk_rel  = blockIdx.x;
    const int sub_head = blockIdx.y;
    const int cta_z    = blockIdx.z;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    if (blk_rel >= num_new_blks || sub_head >= nkv * nsub || cta_z >= 32) return;

    const int kvh    = sub_head / nsub;
    const int sub    = sub_head % nsub;
    const int d_base = sub * 128;
    const int blk_idx = first_blk + blk_rel;
    if ((unsigned long long)blk_idx >= sd->max_blocks) return;
    const int pos0 = SEALKV_SINK_CAP + blk_idx * SEALKV_BLK_TOKENS;

    const uint16_t* lut_f16 = sd->lut_f16;
    for (int i = tid; i < 1024; i += 64) {
        s_lut[i] = __half2float(__ushort_as_half(lut_f16[i]));
    }
    __syncthreads();

    uint8_t* blk_out = sd->sealed_buf
        + ((((size_t)slot * nkv + kvh) * (size_t)sd->max_blocks + (size_t)blk_idx) * nsub + sub) * BLK_BYTES;
    const __nv_bfloat16* k_tail_h = sd->k_tail + ((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP * hd + d_base;
    const __nv_bfloat16* v_tail_h = sd->v_tail + ((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP * hd + d_base;

    // ---- Pass 1: Encode K (16 tokens x 128 dims) ----
    {
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t tslot = (size_t)((pos0 + t) & SEALKV_TAIL_MASK);
            const __nv_bfloat16* kt = k_tail_h + tslot * hd;
            sum0 = __fadd_rn(sum0, b2f(kt[2 * tid]));
            sum1 = __fadd_rn(sum1, b2f(kt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f);
        const float mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = sealkv_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu);
        const float mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid]        = (int8_t)q0;
        s_qmu[2 * tid + 1]    = (int8_t)q1;
        s_mu_hat[2 * tid]     = mh0;
        s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t tslot = (size_t)((pos0 + t) & SEALKV_TAIL_MASK);
            const __nv_bfloat16* kt = k_tail_h + tslot * hd;
            const float r0 = __fsub_rn(b2f(kt[2 * tid]), mh0);
            const float r1 = __fsub_rn(b2f(kt[2 * tid + 1]), mh1);
            const float ss = sealkv_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
                const float rms = sqrtf(__fmul_rn(ss, 1.0f / 128.0f));
                const __half ha = __float2half_rn(rms);
                s_a_f16[t] = __half_as_ushort(ha);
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
            const int tk = ch_idx >> 3;
            const int c  = ch_idx & 7;
            const size_t tslot = (size_t)((pos0 + tk) & SEALKV_TAIL_MASK);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float kv = b2f(k_tail_h[tslot * hd + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(kv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = sealkv_viterbi_chain_warp<K_BITS>(
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane
            );
            if (lane == 0) {
                if constexpr (K_BITS == 4) {
                    reinterpret_cast<uint64_t*>(blk_out + 352)[ch_idx] = packed;
                } else {
                    reinterpret_cast<uint32_t*>(blk_out + 352)[ch_idx] = (uint32_t)packed;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // ---- Pass 2: Encode V (16 tokens x 128 dims, always 2-bit) ----
    {
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const size_t tslot = (size_t)((pos0 + t) & SEALKV_TAIL_MASK);
            const __nv_bfloat16* vt = v_tail_h + tslot * hd;
            sum0 = __fadd_rn(sum0, b2f(vt[2 * tid]));
            sum1 = __fadd_rn(sum1, b2f(vt[2 * tid + 1]));
        }
        const float mean0 = __fmul_rn(sum0, 1.0f / 16.0f);
        const float mean1 = __fmul_rn(sum1, 1.0f / 16.0f);
        const float amax = sealkv_max64(fmaxf(fabsf(mean0), fabsf(mean1)));
        const float s_mu = (amax > 1.0e-12f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
        const float inv_smu = (amax > 1.0e-12f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(mean0, inv_smu))));
        const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(mean1, inv_smu))));
        const float mh0 = __fmul_rn((float)q0, s_mu);
        const float mh1 = __fmul_rn((float)q1, s_mu);
        s_qmu[2 * tid]        = (int8_t)q0;
        s_qmu[2 * tid + 1]    = (int8_t)q1;
        s_mu_hat[2 * tid]     = mh0;
        s_mu_hat[2 * tid + 1] = mh1;

        for (int t = 0; t < 16; ++t) {
            const size_t tslot = (size_t)((pos0 + t) & SEALKV_TAIL_MASK);
            const __nv_bfloat16* vt = v_tail_h + tslot * hd;
            const float r0 = __fsub_rn(b2f(vt[2 * tid]), mh0);
            const float r1 = __fsub_rn(b2f(vt[2 * tid + 1]), mh1);
            const float ss = sealkv_sum64(__fmaf_rn(r0, r0, __fmul_rn(r1, r1)));
            if (tid == 0) {
                const float rms = sqrtf(__fmul_rn(ss, 1.0f / 128.0f));
                const __half ha = __float2half_rn(rms);
                s_a_f16[t] = __half_as_ushort(ha);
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
            const int tk = ch_idx >> 3;
            const int c  = ch_idx & 7;
            const size_t tslot = (size_t)((pos0 + tk) & SEALKV_TAIL_MASK);
            const float ah = s_a_hat[tk];
            const float inv_a = (ah > 1.0e-12f) ? __fdiv_rn(1.0f, ah) : 0.0f;
            if (lane < 16) {
                const int d = c * 16 + lane;
                const float vv = b2f(v_tail_h[tslot * hd + d]);
                s_target[warp][lane] = __fmul_rn(__fsub_rn(vv, s_mu_hat[d]), inv_a);
            }
            __syncwarp();
            const uint64_t packed = sealkv_viterbi_chain_warp<2>(
                s_lut, s_cost0[warp], s_cost1[warp], s_bp[warp], s_target[warp], lane
            );
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(blk_out + V_PACK_OFF)[ch_idx] = (uint32_t)packed;
            }
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) sealkv_seal_blocks_k4v2_b(
    const SealKvDesc* __restrict__ sd, int slot, int nkv, int hd, int first_blk, int num_new_blks
) {
    sealkv_seal_blocks_body<4>(sd, slot, nkv, hd, first_blk, num_new_blks);
}

extern "C" __global__ void __launch_bounds__(64) sealkv_seal_blocks_k2v2_b(
    const SealKvDesc* __restrict__ sd, int slot, int nkv, int hd, int first_blk, int num_new_blks
) {
    sealkv_seal_blocks_body<2>(sd, slot, nkv, hd, first_blk, num_new_blks);
}

// ---------------------------------------------------------------------------------------------------
// 6. sealkv_restore_tail_{k4v2,k2v2}_b: Prefix-cache rewind helper (0 < rem < 16).
//    Restores rotated tokens `[pos_start .. pos_start + rem)` from sealed block `blk_idx` back into
//    `k_tail`/`v_tail` so subsequent sealing starts cleanly at `pos_start`.
//    Grid: (rem * nkv * nsub, 1, 1), Block: (32, 1, 1).
// ---------------------------------------------------------------------------------------------------
template <int K_BITS>
__device__ __forceinline__ void sealkv_restore_tail_body(
    const SealKvDesc* __restrict__ sd, int slot, int nkv, int hd, int pos_start, int rem
) {
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? SEALKV_K4V2_BLK_BYTES : SEALKV_K2V2_BLK_BYTES;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;
    const int nsub = hd >> 7;
    const int blk = blockIdx.x;
    if (blk >= rem * nkv * nsub) return;
    const int sub = blk % nsub;
    const int tmp = blk / nsub;
    const int kvh = tmp % nkv;
    const int r   = tmp / nkv;
    const int lane = threadIdx.x;

    const int pos = pos_start + r;
    const int blk_idx = (pos - SEALKV_SINK_CAP) >> 4;
    const int tk      = (pos - SEALKV_SINK_CAP) & 15;
    const int c       = lane >> 2;
    const int j0      = (lane & 3) * 4;
    const int d_in    = lane * 4;
    const int ch_idx  = (tk << 3) | c;

    const uint8_t* blk_ptr = sd->sealed_buf
        + ((((size_t)slot * nkv + kvh) * (size_t)sd->max_blocks + (size_t)blk_idx) * nsub + sub) * BLK_BYTES;
    const uint16_t* lut = sd->lut_f16;
    const float ak = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk)));
    const float av = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk)));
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

    uint32_t sk = sealkv_state_before<K_BITS>(kw, j0);
    uint32_t sv = sealkv_state_before<2>((uint64_t)vw, j0);
    const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(pos & SEALKV_TAIL_MASK)) * hd
                     + sub * 128 + d_in;
    __nv_bfloat16* kd = sd->k_tail + off;
    __nv_bfloat16* vd = sd->v_tail + off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = j0 + i;
        const uint32_t sym_k = (uint32_t)((kw >> (K_BITS * j)) & ((1u << K_BITS) - 1u));
        sk = ((sk << K_BITS) | sym_k) & 0x3FFu;
        const float kv = __fmaf_rn(ak, __half2float(__ushort_as_half(__ldg(lut + sk))),
                                   __fmul_rn((float)__ldg(muk_p + i), s_muk));
        const uint32_t sym_v = (vw >> (2 * j)) & 0x3u;
        sv = ((sv << 2) | sym_v) & 0x3FFu;
        const float vv = __fmaf_rn(av, __half2float(__ushort_as_half(__ldg(lut + sv))),
                                   __fmul_rn((float)__ldg(muv_p + i), s_muv));
        kd[i] = __float2bfloat16_rn(kv);
        vd[i] = __float2bfloat16_rn(vv);
    }
}

extern "C" __global__ void __launch_bounds__(32) sealkv_restore_tail_k4v2_b(
    const SealKvDesc* __restrict__ sd, int slot, int nkv, int hd, int pos_start, int rem
) {
    sealkv_restore_tail_body<4>(sd, slot, nkv, hd, pos_start, rem);
}

extern "C" __global__ void __launch_bounds__(32) sealkv_restore_tail_k2v2_b(
    const SealKvDesc* __restrict__ sd, int slot, int nkv, int hd, int pos_start, int rem
) {
    sealkv_restore_tail_body<2>(sd, slot, nkv, hd, pos_start, rem);
}

// ---------------------------------------------------------------------------------------------------
// 7. dequant_kv_sealkv_{k4v2,k2v2}_b: Unrotate + decode [pos_start .. pos_start + len) to BF16
//    mirror/scratch (`out_k`, `out_v`, head-stride = `out_stride`, starting at offset 0 of `out_k`).
//    Grid: (ceil(len / 4) * nkv * nsub, 1, 1), Block: (128, 1, 1) (4 warps = 4 tokens/CTA, 2 KiB SMEM).
// ---------------------------------------------------------------------------------------------------
template <int K_BITS>
__device__ __forceinline__ void dequant_kv_sealkv_body(
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    const SealKvDesc* __restrict__ sd,
    int slot, int nkv, int hd, int len, int pos_start, int out_stride, int seal_end
) {
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? SEALKV_K4V2_BLK_BYTES : SEALKV_K2V2_BLK_BYTES;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;
    __shared__ uint16_t s_lut[1024];

    const int tid = threadIdx.x;
    const uint16_t* lut_g = sd->lut_f16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_lut[tid + i * 128] = lut_g[tid + i * 128];
    __syncthreads();

    const int nsub   = hd >> 7;
    const int nt_blk = (len + 3) >> 2;
    const int blk    = blockIdx.x;
    if (blk >= nt_blk * nkv * nsub) return;
    const int sub   = blk % nsub;
    const int tmp   = blk / nsub;
    const int kvh   = tmp % nkv;
    const int t_grp = tmp / nkv;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = t_grp * 4 + warp;
    if (t >= len) return;

    const int pos  = pos_start + t;
    const int d_in = lane * 4;
    const int d0   = sub * 128 + d_in;

    float k0, k1, k2, k3;
    float v0, v1, v2, v3;
    if (pos < SEALKV_SINK_CAP) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP + (size_t)pos) * hd + d0;
        const __nv_bfloat16* kp = sd->k_sink + off;
        const __nv_bfloat16* vp = sd->v_sink + off;
        k0 = b2f(kp[0]); k1 = b2f(kp[1]); k2 = b2f(kp[2]); k3 = b2f(kp[3]);
        v0 = b2f(vp[0]); v1 = b2f(vp[1]); v2 = b2f(vp[2]); v3 = b2f(vp[3]);
    } else if (pos >= seal_end) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(pos & SEALKV_TAIL_MASK)) * hd + d0;
        const __nv_bfloat16* kp = sd->k_tail + off;
        const __nv_bfloat16* vp = sd->v_tail + off;
        k0 = b2f(kp[0]); k1 = b2f(kp[1]); k2 = b2f(kp[2]); k3 = b2f(kp[3]);
        v0 = b2f(vp[0]); v1 = b2f(vp[1]); v2 = b2f(vp[2]); v3 = b2f(vp[3]);
    } else {
        const int blk_idx = (pos - SEALKV_SINK_CAP) >> 4;
        const int tk      = (pos - SEALKV_SINK_CAP) & 15;
        const int c       = lane >> 2;
        const int j0      = (lane & 3) * 4;
        const int ch_idx  = (tk << 3) | c;
        const uint8_t* blk_ptr = sd->sealed_buf
            + ((((size_t)slot * nkv + kvh) * (size_t)sd->max_blocks + (size_t)blk_idx) * nsub + sub) * BLK_BYTES;
        const float ak = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk)));
        const float av = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk)));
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

        uint32_t sk = sealkv_state_before<K_BITS>(kw, j0);
        uint32_t sv = sealkv_state_before<2>((uint64_t)vw, j0);
        float kd[4], vd[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + i;
            const uint32_t sym_k = (uint32_t)((kw >> (K_BITS * j)) & ((1u << K_BITS) - 1u));
            sk = ((sk << K_BITS) | sym_k) & 0x3FFu;
            kd[i] = __fmaf_rn(ak, __half2float(__ushort_as_half(s_lut[sk])),
                              __fmul_rn((float)__ldg(muk_p + i), s_muk));
            const uint32_t sym_v = (vw >> (2 * j)) & 0x3u;
            sv = ((sv << 2) | sym_v) & 0x3FFu;
            vd[i] = __fmaf_rn(av, __half2float(__ushort_as_half(s_lut[sv])),
                              __fmul_rn((float)__ldg(muv_p + i), s_muv));
        }
        k0 = kd[0]; k1 = kd[1]; k2 = kd[2]; k3 = kd[3];
        v0 = vd[0]; v1 = vd[1]; v2 = vd[2]; v3 = vd[3];
    }

    sealkv_unrot128_warp(k0, k1, k2, k3, lane);
    sealkv_unrot128_warp(v0, v1, v2, v3, lane);

    const size_t ooff = ((size_t)kvh * out_stride + (size_t)t) * hd + d0;
    out_k[ooff + 0] = __float2bfloat16_rn(k0); out_k[ooff + 1] = __float2bfloat16_rn(k1);
    out_k[ooff + 2] = __float2bfloat16_rn(k2); out_k[ooff + 3] = __float2bfloat16_rn(k3);
    out_v[ooff + 0] = __float2bfloat16_rn(v0); out_v[ooff + 1] = __float2bfloat16_rn(v1);
    out_v[ooff + 2] = __float2bfloat16_rn(v2); out_v[ooff + 3] = __float2bfloat16_rn(v3);
}

extern "C" __global__ void __launch_bounds__(128) dequant_kv_sealkv_k4v2_b(
    __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    const SealKvDesc* __restrict__ sd,
    int slot, int nkv, int hd, int len, int pos_start, int out_stride, int seal_end
) {
    dequant_kv_sealkv_body<4>(out_k, out_v, sd, slot, nkv, hd, len, pos_start, out_stride, seal_end);
}

extern "C" __global__ void __launch_bounds__(128) dequant_kv_sealkv_k2v2_b(
    __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    const SealKvDesc* __restrict__ sd,
    int slot, int nkv, int hd, int len, int pos_start, int out_stride, int seal_end
) {
    dequant_kv_sealkv_body<2>(out_k, out_v, sd, slot, nkv, hd, len, pos_start, out_stride, seal_end);
}

// ---------------------------------------------------------------------------------------------------
// 8. Shared in-warp token decoder for attention readers (hd in {128, 256, 512}, DPL_T in {4, 8, 16}).
//    Decodes all DPL_T rotated K and V dims owned by `lane` for token `t` across sink/sealed/tail.
// ---------------------------------------------------------------------------------------------------
template <int K_BITS, int DPL_T>
__device__ __forceinline__ void sealkv_load_kv_lane(
    const SealKvDesc* __restrict__ sd,
    const uint16_t* __restrict__ s_lut,
    int slot, int nkv, int kvh, int hd, int seal_end, int t, int lane,
    float (&kdq)[DPL_T], float (&vdq)[DPL_T]
) {
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? SEALKV_K4V2_BLK_BYTES : SEALKV_K2V2_BLK_BYTES;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;
    const int d_global = lane * DPL_T;
    if (t < SEALKV_SINK_CAP) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP + (size_t)t) * hd + d_global;
        const __nv_bfloat16* kp = sd->k_sink + off;
        const __nv_bfloat16* vp = sd->v_sink + off;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) { kdq[i] = b2f(kp[i]); vdq[i] = b2f(vp[i]); }
    } else if (t >= seal_end) {
        const size_t off = (((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP + (size_t)(t & SEALKV_TAIL_MASK)) * hd + d_global;
        const __nv_bfloat16* kp = sd->k_tail + off;
        const __nv_bfloat16* vp = sd->v_tail + off;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) { kdq[i] = b2f(kp[i]); vdq[i] = b2f(vp[i]); }
    } else {
        const int blk_idx  = (t - SEALKV_SINK_CAP) >> 4;
        const int tk       = (t - SEALKV_SINK_CAP) & 15;
        const int nsub     = hd >> 7;
        const int sub      = d_global >> 7;
        const int d_in_sub = d_global & 127;
        const int c        = d_in_sub >> 4;
        const int j0       = d_in_sub & 15;
        const int ch_idx   = (tk << 3) | c;
        const uint8_t* blk_ptr = sd->sealed_buf
            + ((((size_t)slot * nkv + kvh) * (size_t)sd->max_blocks + (size_t)blk_idx) * nsub + sub) * BLK_BYTES;
        const float ak = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk)));
        const float av = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk)));
        const float s_muk = __ldg(reinterpret_cast<const float*>(blk_ptr + 64));
        const float s_muv = __ldg(reinterpret_cast<const float*>(blk_ptr + 68));
        const int8_t* muk_p = reinterpret_cast<const int8_t*>(blk_ptr + 96) + d_in_sub;
        const int8_t* muv_p = reinterpret_cast<const int8_t*>(blk_ptr + 224) + d_in_sub;
        uint64_t kw;
        if constexpr (K_BITS == 4) {
            kw = __ldg(reinterpret_cast<const uint64_t*>(blk_ptr + 352) + ch_idx);
        } else {
            kw = (uint64_t)__ldg(reinterpret_cast<const uint32_t*>(blk_ptr + 352) + ch_idx);
        }
        const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(blk_ptr + V_PACK_OFF) + ch_idx);

        uint32_t sk = sealkv_state_before<K_BITS>(kw, j0);
        uint32_t sv = sealkv_state_before<2>((uint64_t)vw, j0);
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) {
            const int j = j0 + i;
            const uint32_t sym_k = (uint32_t)((kw >> (K_BITS * j)) & ((1u << K_BITS) - 1u));
            sk = ((sk << K_BITS) | sym_k) & 0x3FFu;
            kdq[i] = __fmaf_rn(ak, __half2float(__ushort_as_half(s_lut[sk])),
                               __fmul_rn((float)__ldg(muk_p + i), s_muk));
            const uint32_t sym_v = (vw >> (2 * j)) & 0x3u;
            sv = ((sv << 2) | sym_v) & 0x3FFu;
            vdq[i] = __fmaf_rn(av, __half2float(__ushort_as_half(s_lut[sv])),
                               __fmul_rn((float)__ldg(muv_p + i), s_muv));
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// 9. Dense & QSA-Sparse Split-K Attention Readers (Per-Head + GQA-Packed `_gq`)
//    Outputs rotated-domain partials `(out_m, out_l, out_acc)`; `gqa_attn_reduce_sealkv` merges
//    splits and applies inverse RHT-128 ONCE per (b, qh)!
//    Dynamic SMEM: `(NW * hd + 2 * NW) * 4 + 2048` bytes (`sacc | sm | sl | s_lut[1024]`).
// ---------------------------------------------------------------------------------------------------
template <int K_BITS, int DPL_T, bool IS_SEL>
__device__ __forceinline__ void gqa_splitk_sealkv_impl(
    float* __restrict__ out_m, float* __restrict__ out_l, float* __restrict__ out_acc,
    const float* __restrict__ q_rot, const SealKvDesc* __restrict__ sd,
    const int* __restrict__ pos, long long bs_packed, int nh_packed,
    const int* __restrict__ slot_ids,
    const unsigned char* __restrict__ path,
    const int* __restrict__ col_pos_start,
    const int* __restrict__ sel, int sel_max
) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);

    const int blk = blockIdx.x;
    const int qh  = blk / (ns_grid * B);
    const int rem = blk % (ns_grid * B);
    const int split = rem / B;
    const int b   = rem % B;
    const int kvh = qh / gqa_ratio;
    const int pc  = pos[b] + 1;
    const int slot = slot_ids ? slot_ids[b] : 0;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end   = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW   = blockDim.x >> 5;
    const long long idx = ((long long)b * nh + qh) * ns_grid + split;
    if (start >= pc) {
        if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
        if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        return;
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    uint16_t* s_lut = reinterpret_cast<uint16_t*>(sl + NW);
    const uint16_t* lut_g = sd->lut_f16;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_lut[i] = lut_g[i];
    __syncthreads();

    const float* qrow = q_rot + ((long long)b * nh + qh) * hd + lane * DPL_T;
    float qv[DPL_T];
    #pragma unroll
    for (int i = 0; i < DPL_T; ++i) qv[i] = qrow[i];

    float m = -1e30f, l = 0.0f;
    float acc[DPL_T];
    #pragma unroll
    for (int i = 0; i < DPL_T; ++i) acc[i] = 0.0f;

    const int seal_end = sd->seal_end_dev[slot];
    const int pos_start = (!IS_SEL) ? (col_pos_start ? col_pos_start[b] : pos[0]) : 0;
    const int* srow = IS_SEL ? (sel + (long long)b * sel_max) : nullptr;

    for (int r = start + warp; r < end; r += NW) {
        int t;
        if constexpr (IS_SEL) {
            t = srow[r];
        } else {
            const int dd = r - pos_start;
            t = (!path || dd < 0) ? r : pos_start + (int)path[b * MAX_VERIFY + dd];
        }
        float kdq[DPL_T], vdq[DPL_T];
        sealkv_load_kv_lane<K_BITS, DPL_T>(sd, s_lut, slot, nkv, kvh, hd, seal_end, t, lane, kdq, vdq);

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) s += qv[i] * kdq[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        s *= scale;

        const float m_new = fmaxf(m, s);
        const float a_old = __expf(m - m_new), a_cur = __expf(s - m_new);
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) acc[i] = acc[i] * a_old + a_cur * vdq[i];
        m = m_new;
        l = l * a_old + a_cur;
    }

    #pragma unroll
    for (int i = 0; i < DPL_T; ++i) sacc[warp * hd + lane * DPL_T + i] = acc[i];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();

    if (threadIdx.x < hd) {
        const int d = threadIdx.x;
        float mg = -1e30f;
        for (int w = 0; w < NW; ++w) mg = fmaxf(mg, sm[w]);
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < NW; ++w) {
            const float a = __expf(sm[w] - mg);
            num += sacc[w * hd + d] * a;
            den += sl[w] * a;
        }
        out_acc[idx * hd + d] = num;
        if (d == 0) { out_m[idx] = mg; out_l[idx] = den; }
    }
}

// GQA-packed twin: one block per (b, kvh, split) decodes each SealKV token ONCE for all gqa_ratio
// query heads (8x less decode + bandwidth on Qwen4-35B-A3B!). Exact per-head arithmetic & order.
template <int K_BITS, int DPL_T, bool IS_SEL>
__device__ __forceinline__ void gqa_splitk_sealkv_gq_impl(
    float* __restrict__ out_m, float* __restrict__ out_l, float* __restrict__ out_acc,
    const float* __restrict__ q_rot, const SealKvDesc* __restrict__ sd,
    const int* __restrict__ pos, long long bs_packed, int nh_packed,
    const int* __restrict__ slot_ids,
    const unsigned char* __restrict__ path,
    const int* __restrict__ col_pos_start,
    const int* __restrict__ sel, int sel_max
) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);

    const int blk   = blockIdx.x;
    const int kvh   = blk / (ns_grid * B);
    const int rem   = blk % (ns_grid * B);
    const int split = rem / B;
    const int b     = rem % B;
    const int pc    = pos[b] + 1;
    const int slot  = slot_ids ? slot_ids[b] : 0;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end   = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW   = blockDim.x >> 5;
    if (start >= pc) {
        #pragma unroll
        for (int g = 0; g < SK_GQA_MAX; ++g) {
            if (g >= gqa_ratio) break;
            const long long idx = ((long long)b * nh + (kvh * gqa_ratio + g)) * ns_grid + split;
            if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
            if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        }
        return;
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    uint16_t* s_lut = reinterpret_cast<uint16_t*>(sl + NW);
    const uint16_t* lut_g = sd->lut_f16;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_lut[i] = lut_g[i];
    __syncthreads();

    float qv[SK_GQA_MAX][DPL_T];
    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; ++g) {
        const int gs = min(g, gqa_ratio - 1);
        const float* qrow = q_rot + ((long long)b * nh + (kvh * gqa_ratio + gs)) * hd + lane * DPL_T;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) qv[g][i] = (g < gqa_ratio) ? qrow[i] : 0.0f;
    }

    float m[SK_GQA_MAX], l[SK_GQA_MAX];
    float acc[SK_GQA_MAX][DPL_T];
    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; ++g) {
        m[g] = -1e30f; l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) acc[g][i] = 0.0f;
    }

    const int seal_end = sd->seal_end_dev[slot];
    const int pos_start = (!IS_SEL) ? (col_pos_start ? col_pos_start[b] : pos[0]) : 0;
    const int* srow = IS_SEL ? (sel + (long long)b * sel_max) : nullptr;

    for (int r = start + warp; r < end; r += NW) {
        int t;
        if constexpr (IS_SEL) {
            t = srow[r];
        } else {
            const int dd = r - pos_start;
            t = (!path || dd < 0) ? r : pos_start + (int)path[b * MAX_VERIFY + dd];
        }
        float kdq[DPL_T], vdq[DPL_T];
        sealkv_load_kv_lane<K_BITS, DPL_T>(sd, s_lut, slot, nkv, kvh, hd, seal_end, t, lane, kdq, vdq);

        #pragma unroll
        for (int g = 0; g < SK_GQA_MAX; ++g) {
            if (g >= gqa_ratio) break;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL_T; ++i) s += qv[g][i] * kdq[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            s *= scale;

            const float m_new = fmaxf(m[g], s);
            const float a_old = __expf(m[g] - m_new), a_cur = __expf(s - m_new);
            #pragma unroll
            for (int i = 0; i < DPL_T; ++i) acc[g][i] = acc[g][i] * a_old + a_cur * vdq[i];
            m[g] = m_new;
            l[g] = l[g] * a_old + a_cur;
        }
    }

    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; ++g) {
        if (g >= gqa_ratio) break;
        #pragma unroll
        for (int i = 0; i < DPL_T; ++i) sacc[warp * hd + lane * DPL_T + i] = acc[g][i];
        if (lane == 0) { sm[warp] = m[g]; sl[warp] = l[g]; }
        __syncthreads();
        const long long idx = ((long long)b * nh + (kvh * gqa_ratio + g)) * ns_grid + split;
        if (threadIdx.x < hd) {
            const int d = threadIdx.x;
            float mg = -1e30f;
            for (int w = 0; w < NW; ++w) mg = fmaxf(mg, sm[w]);
            float num = 0.0f, den = 0.0f;
            for (int w = 0; w < NW; ++w) {
                const float a = __expf(sm[w] - mg);
                num += sacc[w * hd + d] * a;
                den += sl[w] * a;
            }
            out_acc[idx * hd + d] = num;
            if (d == 0) { out_m[idx] = mg; out_l[idx] = den; }
        }
        __syncthreads();
    }
}

extern "C" __global__ void gqa_attn_splitk_sealkv_k4v2(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos, long long bs_packed, int nh_packed, const int* slot_ids,
    const unsigned char* path, const int* col_pos_start
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_impl<4, 4, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 256) gqa_splitk_sealkv_impl<4, 8, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 512) gqa_splitk_sealkv_impl<4, 16, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
}

extern "C" __global__ void gqa_attn_splitk_sealkv_k2v2(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos, long long bs_packed, int nh_packed, const int* slot_ids,
    const unsigned char* path, const int* col_pos_start
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_impl<2, 4, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 256) gqa_splitk_sealkv_impl<2, 8, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 512) gqa_splitk_sealkv_impl<2, 16, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
}

extern "C" __global__ void gqa_attn_splitk_sealkv_k4v2_gq(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos, long long bs_packed, int nh_packed, const int* slot_ids,
    const unsigned char* path, const int* col_pos_start
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_gq_impl<4, 4, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 256) gqa_splitk_sealkv_gq_impl<4, 8, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
}

extern "C" __global__ void gqa_attn_splitk_sealkv_k2v2_gq(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos, long long bs_packed, int nh_packed, const int* slot_ids,
    const unsigned char* path, const int* col_pos_start
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_gq_impl<2, 4, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
    else if (hd == 256) gqa_splitk_sealkv_gq_impl<2, 8, false>(out_m, out_l, out_acc, q_rot, sd, pos, bs_packed, nh_packed, slot_ids, path, col_pos_start, nullptr, 0);
}

extern "C" __global__ void gqa_attn_sel_splitk_sealkv_k4v2(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_impl<4, 4, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 256) gqa_splitk_sealkv_impl<4, 8, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 512) gqa_splitk_sealkv_impl<4, 16, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
}

extern "C" __global__ void gqa_attn_sel_splitk_sealkv_k2v2(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_impl<2, 4, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 256) gqa_splitk_sealkv_impl<2, 8, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 512) gqa_splitk_sealkv_impl<2, 16, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
}

extern "C" __global__ void gqa_attn_sel_splitk_sealkv_k4v2_gq(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_gq_impl<4, 4, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 256) gqa_splitk_sealkv_gq_impl<4, 8, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
}

extern "C" __global__ void gqa_attn_sel_splitk_sealkv_k2v2_gq(
    float* out_m, float* out_l, float* out_acc,
    const float* q_rot, const SealKvDesc* sd,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max
) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_splitk_sealkv_gq_impl<2, 4, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
    else if (hd == 256) gqa_splitk_sealkv_gq_impl<2, 8, true>(out_m, out_l, out_acc, q_rot, sd, pos_sel, bs_packed, nh_packed, slot_ids, nullptr, nullptr, sel, sel_max);
}

// ---------------------------------------------------------------------------------------------------
// 10. gqa_attn_reduce_sealkv_b: Split-K merge + inverse RHT-128 per 128-dim sub-block (0 SMEM!).
//     Grid: (batch * nh, 1, 1), Block: (32 * nsub, 1, 1).
// ---------------------------------------------------------------------------------------------------
extern "C" __global__ void gqa_attn_reduce_sealkv_b(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ in_m, const float* __restrict__ in_l, const float* __restrict__ in_acc,
    const int* __restrict__ pos, int ns_grid, int B, int nh_packed
) {
    const int nh = nh_packed >> 20;
    const int hd = (nh_packed >> 10) & 0x3FF;
    const int blk = blockIdx.x;
    const int b = blk / nh;
    if (b >= B) return;
    const int qh = blk % nh;
    const int sub  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = sub * 128 + lane * 4;
    const int ns   = sk_nsplits(pos[b] + 1);

    float m = -1e30f;
    for (int s = 0; s < ns; ++s) {
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        m = fmaxf(m, in_m[idx]);
    }
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        const float alpha = __expf(in_m[idx] - m);
        l += in_l[idx] * alpha;
        const float* p = in_acc + idx * hd + d0;
        a0 += p[0] * alpha;
        a1 += p[1] * alpha;
        a2 += p[2] * alpha;
        a3 += p[3] * alpha;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
    sealkv_unrot128_warp(a0, a1, a2, a3, lane);

    __nv_bfloat16* dst = out + ((long long)b * nh + qh) * hd + d0;
    dst[0] = f2b(a0); dst[1] = f2b(a1); dst[2] = f2b(a2); dst[3] = f2b(a3);
}

// ---------------------------------------------------------------------------------------------------
// 11. gqa_attn_sel_prefill_tc_sealkv_{k4v2,k2v2}: Direct on-the-fly SealKV Tensor-Core QSA prefill
//     (hd == 256, gqa <= 16). Applies orthogonal RHT-128 ONCE to the G<=16 query heads at CTA entry
//     and ONCE to the G<=16 output heads at CTA exit — zero per-key RHT, zero kv_mirror, and zero
//     O(L^2) full-cache BF16 dequant all the way to 1M context!
//     Grid: (N * nkv, 1, 1), Block: (128, 1, 1), 38.5 KiB static smem, 0 .local spills.
// ---------------------------------------------------------------------------------------------------
template <int K_BITS>
__device__ __forceinline__ void gqa_attn_sel_prefill_tc_sealkv_impl(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const SealKvDesc* __restrict__ sd, int slot, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max,
    int seal_end
) {
    constexpr int HD = 256, TE = QSA_TC_TE;
    constexpr size_t BLK_BYTES  = (K_BITS == 4) ? SEALKV_K4V2_BLK_BYTES : SEALKV_K2V2_BLK_BYTES;
    constexpr size_t V_PACK_OFF = (K_BITS == 4) ? 1376u : 864u;
    __shared__ __align__(16) __nv_bfloat16 Ks[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Vs[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Ps[16 * QSA_TC_PLD];
    __shared__ float Ss[16][TE + 1];
    __shared__ uint16_t s_lut[1024];
    __shared__ float s_al[16];
    __shared__ float s_l[16];
    __shared__ int s_ok[TE];

    const int nh  = nh_packed >> 20;
    const int nkv = nh_packed & 0x3FF;
    const int G   = nh / nkv;
    const int blk = blockIdx.x;
    const int t   = (N - 1) - (blk / nkv);
    const int kvh = blk % nkv;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int pc = pos_sel[t] + 1;
    const int* selrow = sel + (long long)t * sel_max;

    // 1. Load 2 KiB Gaussian quantile LUT into SMEM.
    const uint16_t* lut_g = sd->lut_f16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_lut[tid + i * 128] = lut_g[tid + i * 128];

    // 2. Forward RHT-128 on all G<=16 query heads into Ks[0..G*HD) (unswizzled scratch).
    for (int job = warp; job < G * 2; job += 4) {
        const int head = job >> 1;
        const int sub  = job & 1;
        const int d0   = sub * 128 + lane * 4;
        const __nv_bfloat16* qp = q + ((long long)t * nh + (long long)kvh * G + head) * HD + d0;
        float a0 = b2f(qp[0]), a1 = b2f(qp[1]), a2 = b2f(qp[2]), a3 = b2f(qp[3]);
        sealkv_rht128_fwd_warp(a0, a1, a2, a3, lane);
        *reinterpret_cast<uint2*>(Ks + head * HD + d0) = make_uint2(fa_cvt2(a0, a1), fa_cvt2(a2, a3));
    }
    __syncthreads();

    // Load rotated Q fragments from Ks into registers before key loop reuses Ks.
    const bool r0ok = g < G;
    const bool r1ok = (g + 8) < G;
    const __nv_bfloat16* q0 = Ks + (r0ok ? g : 0) * HD;
    const __nv_bfloat16* q1 = Ks + (r1ok ? (g + 8) : 0) * HD;
    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ks++) {
        const int doff = 16 * ks + 2 * tq;
        qf[ks][0] = r0ok ? *reinterpret_cast<const unsigned*>(q0 + doff)     : 0u;
        qf[ks][1] = r1ok ? *reinterpret_cast<const unsigned*>(q1 + doff)     : 0u;
        qf[ks][2] = r0ok ? *reinterpret_cast<const unsigned*>(q0 + doff + 8) : 0u;
        qf[ks][3] = r1ok ? *reinterpret_cast<const unsigned*>(q1 + doff + 8) : 0u;
    }

    float o[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    const int sh = tid >> 3, sub_s = tid & 7;
    float m_h = -INFINITY, l_h = 0.0f;

    const size_t sink_base   = ((size_t)slot * nkv + kvh) * SEALKV_SINK_CAP;
    const size_t tail_base   = ((size_t)slot * nkv + kvh) * SEALKV_TAIL_CAP;
    const size_t sealed_base = ((size_t)slot * nkv + kvh) * (size_t)sd->max_blocks;
    const int d_in = lane * 4;
    const int c_ch = lane >> 2;
    const int j0   = (lane & 3) * 4;

    for (int cb = 0; cb < pc; cb += TE) {
        __syncthreads();
        // 32 keys x 2 sub-blocks = 64 128-dim slices -> 16 slices per warp, 4 dims/lane.
        for (int sidx = warp; sidx < TE * 2; sidx += 4) {
            const int key = sidx >> 1;
            const int sub = sidx & 1;
            const int gidx = cb + key;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            const int d0 = sub * 128 + d_in;
            const int chunk = d0 >> 3;
            const int sub4  = d0 & 4;
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            uint2* kd = reinterpret_cast<uint2*>(Ks + key * HD + (cs << 3) + sub4);
            uint2* vd = reinterpret_cast<uint2*>(Vs + key * HD + (cs << 3) + sub4);
            if (tt < 0) {
                *kd = make_uint2(0u, 0u);
                *vd = make_uint2(0u, 0u);
            } else if (tt < SEALKV_SINK_CAP) {
                const size_t off = (sink_base + (size_t)tt) * HD + d0;
                *kd = *reinterpret_cast<const uint2*>(sd->k_sink + off);
                *vd = *reinterpret_cast<const uint2*>(sd->v_sink + off);
            } else if (tt >= seal_end) {
                const size_t off = (tail_base + (size_t)(tt & SEALKV_TAIL_MASK)) * HD + d0;
                *kd = *reinterpret_cast<const uint2*>(sd->k_tail + off);
                *vd = *reinterpret_cast<const uint2*>(sd->v_tail + off);
            } else {
                const int blk_idx = (tt - SEALKV_SINK_CAP) >> 4;
                const int tk      = (tt - SEALKV_SINK_CAP) & 15;
                const int ch_idx  = (tk << 3) | c_ch;
                const uint8_t* blk_ptr = sd->sealed_buf + ((sealed_base + (size_t)blk_idx) * 2 + sub) * BLK_BYTES;
                const float ak = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr) + tk)));
                const float av = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 32) + tk)));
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
                uint32_t sk = sealkv_state_before<K_BITS>(kw, j0);
                uint32_t sv = sealkv_state_before<2>((uint64_t)vw, j0);
                float kf[4], vf[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = j0 + i;
                    const uint32_t sym_k = (uint32_t)((kw >> (K_BITS * j)) & ((1u << K_BITS) - 1u));
                    sk = ((sk << K_BITS) | sym_k) & 0x3FFu;
                    kf[i] = __fmaf_rn(ak, __half2float(__ushort_as_half(s_lut[sk])),
                                      __fmul_rn((float)__ldg(muk_p + i), s_muk));
                    const uint32_t sym_v = (vw >> (2 * j)) & 0x3u;
                    sv = ((sv << 2) | sym_v) & 0x3FFu;
                    vf[i] = __fmaf_rn(av, __half2float(__ushort_as_half(s_lut[sv])),
                                      __fmul_rn((float)__ldg(muv_p + i), s_muv));
                }
                *kd = make_uint2(fa_cvt2(kf[0], kf[1]), fa_cvt2(kf[2], kf[3]));
                *vd = make_uint2(fa_cvt2(vf[0], vf[1]), fa_cvt2(vf[2], vf[3]));
            }
        }
        if (tid < TE) {
            const int gidx = cb + tid;
            s_ok[tid] = (gidx < pc && selrow[gidx] >= 0) ? 1 : 0;
        }
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ks += 2) {
            const int key = 8 * warp + (lane & 7);
            const int chunk = 2 * ks + (lane >> 3);
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            unsigned r0, r1, r2, r3;
            fa_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(Ks + key * HD + (cs << 3)));
            const unsigned b0[2] = {r0, r1}, b1[2] = {r2, r3};
            fa_mma_m16n8k16(s, qf[ks], b0);
            fa_mma_m16n8k16(s, qf[ks + 1], b1);
        }
        {
            const int k0 = 8 * warp + 2 * tq;
            const bool v0 = (cb + k0 < pc) && (s_ok[k0] != 0);
            const bool v1 = (cb + k0 + 1 < pc) && (s_ok[k0 + 1] != 0);
            Ss[g][k0]         = v0 ? s[0] * scale : -INFINITY;
            Ss[g][k0 + 1]     = v1 ? s[1] * scale : -INFINITY;
            Ss[g + 8][k0]     = v0 ? s[2] * scale : -INFINITY;
            Ss[g + 8][k0 + 1] = v1 ? s[3] * scale : -INFINITY;
        }
        __syncthreads();

        {
            float v[4], tmax = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                v[i] = (sh < G) ? Ss[sh][4 * sub_s + i] : -INFINITY;
                tmax = fmaxf(tmax, v[i]);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
            const float m_new = fmaxf(m_h, tmax);
            const float al = (m_new == -INFINITY) ? 1.0f : __expf(m_h - m_new);
            float ps = 0.0f, p[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                p[i] = (v[i] == -INFINITY) ? 0.0f : __expf(v[i] - m_new);
                ps += p[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            l_h = l_h * al + ps;
            m_h = m_new;
            *reinterpret_cast<uint2*>(Ps + sh * QSA_TC_PLD + 4 * sub_s) =
                make_uint2(fa_cvt2(p[0], p[1]), fa_cvt2(p[2], p[3]));
            if (sub_s == 0) s_al[sh] = al;
        }
        __syncthreads();

        {
            const float a0 = s_al[g], a1 = s_al[g + 8];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                o[j][0] *= a0; o[j][1] *= a0;
                o[j][2] *= a1; o[j][3] *= a1;
            }
        }
        #pragma unroll
        for (int kq = 0; kq < TE / 16; kq++) {
            unsigned pa[4];
            {
                const int mi = lane >> 3, rr = (lane & 7) + 8 * (mi & 1), cc = 16 * kq + 8 * (mi >> 1);
                fa_ldm_x4(pa[0], pa[1], pa[2], pa[3], (unsigned)__cvta_generic_to_shared(Ps + rr * QSA_TC_PLD + cc));
            }
            #pragma unroll
            for (int jn = 0; jn < 4; jn++) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * kq + lane;            ldim = 64 * warp + 16 * jn; }
                else if (lane < 16) { lkey = 16 * kq + 8 + lane - 8;    ldim = 64 * warp + 16 * jn; }
                else if (lane < 24) { lkey = 16 * kq + lane - 16;       ldim = 64 * warp + 16 * jn + 8; }
                else                { lkey = 16 * kq + 8 + lane - 24;   ldim = 64 * warp + 16 * jn + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                fa_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(Vs + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                fa_mma_m16n8k16(o[2 * jn], pa, ba);
                fa_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
    }

    // 4. Write rotated output to Ks[0..G*HD), then inverse RHT-128 per (head, sub) to global `out`.
    if (sub_s == 0 && sh < G) s_l[sh] = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int head = g + 8 * hh;
        if (head >= G) continue;
        const float inv = s_l[head];
        __nv_bfloat16* srow = Ks + head * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(srow + 8 * j) = fa_cvt2(o[j][2 * hh] * inv, o[j][2 * hh + 1] * inv);
        }
    }
    __syncthreads();
    for (int job = warp; job < G * 2; job += 4) {
        const int head = job >> 1;
        const int sub  = job & 1;
        const int d0   = sub * 128 + lane * 4;
        const __nv_bfloat16* sp = Ks + head * HD + d0;
        float a0 = b2f(sp[0]), a1 = b2f(sp[1]), a2 = b2f(sp[2]), a3 = b2f(sp[3]);
        sealkv_unrot128_warp(a0, a1, a2, a3, lane);
        *reinterpret_cast<uint2*>(out + ((long long)t * nh + (long long)kvh * G + head) * HD + d0) =
            make_uint2(fa_cvt2(a0, a1), fa_cvt2(a2, a3));
    }
}

extern "C" __global__ void __launch_bounds__(128) gqa_attn_sel_prefill_tc_sealkv_k4v2(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const SealKvDesc* __restrict__ sd, int slot, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max,
    int seal_end
) {
    gqa_attn_sel_prefill_tc_sealkv_impl<4>(out, q, sd, slot, nh_packed, scale, N, sel, pos_sel, sel_max, seal_end);
}

extern "C" __global__ void __launch_bounds__(128) gqa_attn_sel_prefill_tc_sealkv_k2v2(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const SealKvDesc* __restrict__ sd, int slot, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max,
    int seal_end
) {
    gqa_attn_sel_prefill_tc_sealkv_impl<2>(out, q, sd, slot, nh_packed, scale, N, sel, pos_sel, sel_max, seal_end);
}
