// 30_attn.cuh — Heterogeneous Gemma 4 attention kernels:
//   - HD = 256 (50 sliding-window layers, window = 1024, ring buffer slot = pos % window)
//   - HD = 512 (10 global layers, up to 256K context, linear slot = pos)
//   - Score scale = 1.0 (Gemma 4 uses QK-norm + unscaled V-norm instead of 1/sqrt(HD))
//   - Zero local stack frames: 1 warp per head holds HD/32 = 8 (HD=256) or 16 (HD=512) floats in registers!
//   - Split-KV decode/verify (batch-invariant, CUDA-Graph capturable) + canonical split merge
//   - Prefill with bidirectional vision span mask (`span_ids[q] == span_ids[k] && span_ids[q] != 0`)
#pragma once

// Split-KV decode / verify kernel:
// Grid: (nq, rows, n_splits), block: 32 (1 warp per (head, row, split)).
// Writes partial output `part_o[((s * rows + row) * nq + h) * HD]` and `(max, sum)` LSE into
// `part_lse[((s * rows + row) * nq + h) * 2]`.
template <int HD>
__device__ __forceinline__ void g4_attn_dec_body(
    const float* __restrict__ q,          // [rows][nq * HD] f32
    const __nv_bfloat16* __restrict__ kv_k, // [lanes][kv_cap][nkv * HD] bf16
    const __nv_bfloat16* __restrict__ kv_v, // [lanes][kv_cap][nkv * HD] bf16
    const int* __restrict__ row_pos,      // [rows] query absolute position
    const int* __restrict__ row_lane,     // [rows] lane id
    const int* __restrict__ q_to_kvh,     // [nq] local KV head index for each local Q head
    float* __restrict__ part_o,           // [n_splits][rows][nq][HD] f32
    float* __restrict__ part_lse,         // [n_splits][rows][nq][2] f32 (m, l)
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    constexpr int EPT = HD / 32; // 8 (HD=256) or 16 (HD=512)
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base = (((size_t)sp * rows + row) * nq + h) * HD;

    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.f;
        }
        #pragma unroll
        for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = 0.f;
        return;
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        qr[i] = qv[i * 32 + lane];
        acc[i] = 0.f;
    }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_off = (size_t)l_id * kv_cap * (size_t)(nkv * HD);
    const size_t h_off = (size_t)kvh * HD;

    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t off = lane_off + (size_t)slot * (size_t)(nkv * HD) + h_off;
        const __nv_bfloat16* kp = kv_k + off;
        const __nv_bfloat16* vp = kv_v + off;

        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            dot = __fmaf_rn(qr[i], __bfloat162float(kp[i * 32 + lane]), dot);
        }
        // Gemma 4 attention scale = 1.0!
        const float score = g4_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, __bfloat162float(vp[i * 32 + lane])));
        }
    }

    #pragma unroll
    for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = acc[i];
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_hd256(
    const float* q, const __nv_bfloat16* kv_k, const __nv_bfloat16* kv_v,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_body<256>(q, kv_k, kv_v, row_pos, row_lane, q_to_kvh, part_o, part_lse,
                          rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_hd512(
    const float* q, const __nv_bfloat16* kv_k, const __nv_bfloat16* kv_v,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_body<512>(q, kv_k, kv_v, row_pos, row_lane, q_to_kvh, part_o, part_lse,
                          rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

// Canonical fixed-order split-KV merge (ascending split index 0..n_splits):
// Grid: (nq, rows, 1), block: 32.
template <int HD>
__device__ __forceinline__ void g4_attn_combine_body(
    const float* __restrict__ part_o,
    const float* __restrict__ part_lse,
    float* __restrict__ out,
    int rows, int nq, int n_splits
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.f;
    float acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) acc[i] = 0.f;

    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.f) continue;
        const float w = expf(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * HD;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            acc[i] = __fmaf_rn(part_o[ob + i * 32 + lane], w, acc[i]);
        }
    }
    const float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_combine_hd256(
    const float* part_o, const float* part_lse, float* out, int rows, int nq, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_combine_body<256>(part_o, part_lse, out, rows, nq, n_splits);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_combine_hd512(
    const float* part_o, const float* part_lse, float* out, int rows, int nq, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_combine_body<512>(part_o, part_lse, out, rows, nq, n_splits);
}

// Prefill attention supporting BOTH sliding window AND bidirectional vision spans!
// Grid: (nq, rows, 1), block: 32. (For chunked prefill & Ulysses SP local heads.)
template <int HD>
__device__ __forceinline__ void g4_attn_prefill_body(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_k,
    const __nv_bfloat16* __restrict__ kv_v,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const uint32_t* __restrict__ lane_spans, // [lanes][max_seq_len] (nullable if text-only)
    const int* __restrict__ lane_total_len,  // [lanes] total populated KV positions after this chunk
    const int* __restrict__ q_to_kvh,
    float* __restrict__ out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    int max_pos = q_pos;
    if (bidir_vis && lane_spans != nullptr) {
        const uint32_t* sp_row = lane_spans + (size_t)l_id * max_seq_len;
        const uint32_t q_sp = sp_row[q_pos];
        if (q_sp != 0u) {
            const int lim = lane_total_len[l_id];
            while (max_pos + 1 < lim && sp_row[max_pos + 1] == q_sp) ++max_pos;
        }
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_off = (size_t)l_id * kv_cap * (size_t)(nkv * HD);
    const size_t h_off = (size_t)kvh * HD;

    for (int p = min_pos; p <= max_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t off = lane_off + (size_t)slot * (size_t)(nkv * HD) + h_off;
        const __nv_bfloat16* kp = kv_k + off;
        const __nv_bfloat16* vp = kv_v + off;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], __bfloat162float(kp[i * 32 + lane]), dot);
        const float score = g4_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, __bfloat162float(vp[i * 32 + lane])));
    }
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_hd256(
    const float* q, const __nv_bfloat16* kv_k, const __nv_bfloat16* kv_v,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_body<256>(q, kv_k, kv_v, row_pos, row_lane, lane_spans, lane_total_len,
                              q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_hd512(
    const float* q, const __nv_bfloat16* kv_k, const __nv_bfloat16* kv_v,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_body<512>(q, kv_k, kv_v, row_pos, row_lane, lane_spans, lane_total_len,
                              q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

// =========================================================================
// Blackwell BF16 Tensor-Core FlashAttention-2 Prefill & Split-KV Decode/Verify
// (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix + cp.async, scale = 1.0)
// =========================================================================
__device__ __forceinline__ unsigned g4_cvt2_bf16(float lo, float hi) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(lo, hi));
    return *reinterpret_cast<unsigned*>(&v);
}
__device__ __forceinline__ void g4_mma_m16n8k16(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void g4_ldm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void g4_ldm_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void g4_cp16(__nv_bfloat16* dst, const __nv_bfloat16* src, bool full) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    const int sz = full ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(sz));
}

// 1. TC FlashAttention-2 Prefill for HD=256 (50 sliding-window layers, ring mod kv_cap, scale=1.0).
//    Q fragments stay in registers (0 Q DRAM reloads!), double-buffered K & V, 0 spills!
// Grid: (ceil(rows / (96 / g)), nkv, 1), block: 192 (6 warps = 96 query rows/CTA), smem: 65536 B (64 KiB).
extern "C" __global__ void __launch_bounds__(192) g4_attn_prefill_tc_hd256(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 256;
    constexpr int BC = 32;
    constexpr int NT = 192;
    extern __shared__ __nv_bfloat16 smem[];

    const int g = nq / nkv;
    const int Br_t = 96 / g;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int kvh = blockIdx.y;
    const int t0 = (int)(gridDim.x - 1 - blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows;
    const int t_last = min(t0 + Br_t - 1, rows - 1);
    const int kmin = (sliding_window > 0 && pos0 + t0 + 1 > sliding_window) ? (pos0 + t0 + 1 - sliding_window) : 0;
    const int kmax = min(pos0 + t_last, pc - 1);

    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = pos0 + ttok0, qpos1 = pos0 + ttok1;
    const int qmin0 = (sliding_window > 0 && qpos0 + 1 > sliding_window) ? (qpos0 + 1 - sliding_window) : 0;
    const int qmin1 = (sliding_window > 0 && qpos1 + 1 > sliding_window) ? (qpos1 + 1 - sliding_window) : 0;

    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff],     Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff],     Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }

    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    const size_t kv_lane_off = (size_t)lane_id * kv_cap * (size_t)(nkv * HD);
    const size_t kv_h_off = (size_t)kvh * HD;
    const size_t kv_stride = (size_t)(nkv * HD);

    auto load_tile = [&](int stage, int s0g) {
        #pragma unroll 4
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key = c >> 5, chunk = c & 31;
            const int gkey = s0g + key;
            const bool valid = (gkey <= kmax);
            const int gk = valid ? gkey : kmax;
            const int slot = (sliding_window > 0) ? (gk % kv_cap) : gk;
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            __nv_bfloat16* kd = smem + (stage * BC + key) * HD + (cs << 3);
            __nv_bfloat16* vd = smem + ((2 + stage) * BC + key) * HD + (cs << 3);
            const size_t off = kv_lane_off + (size_t)slot * kv_stride + kv_h_off + (chunk << 3);
            g4_cp16(kd, K + off, valid);
            g4_cp16(vd, V + off, valid);
        }
        asm volatile("cp.async.commit_group;");
    };

    const int n_tiles = (kmax - kmin) / BC + 1;
    load_tile(0, kmin);
    if (n_tiles > 1) load_tile(1, kmin + BC);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = kmin + ti * BC;
        const int stage = ti & 1;
        if (ti + 1 < n_tiles) asm volatile("cp.async.wait_group 1;");
        else                  asm volatile("cp.async.wait_group 0;");
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const __nv_bfloat16* Kb = smem + stage * BC * HD;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;         ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;     ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Kb + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2],     qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }

        const bool need_mask = (s0 + BC > pos0 + t0) || (sliding_window > 0 && s0 < pos0 + t_last + 1 - sliding_window);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (need_mask) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    const int qp = (e < 2) ? qpos0 : qpos1;
                    const int qm = (e < 2) ? qmin0 : qmin1;
                    if (key > qp || key < qm) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        unsigned pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            pa[ks][0] = g4_cvt2_bf16(s[2 * ks    ][0], s[2 * ks    ][1]);
            pa[ks][1] = g4_cvt2_bf16(s[2 * ks    ][2], s[2 * ks    ][3]);
            pa[ks][2] = g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            pa[ks][3] = g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]);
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
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Vb + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn],     pa[ks], ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa[ks], bb);
            }
        }
        __syncthreads();
        if (ti + 2 < n_tiles) load_tile(stage, kmin + (ti + 2) * BC);
    }

    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
    const float il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (ttok0 < rows) {
        const size_t ob = ((size_t)ttok0 * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d]     = o[j][0] * il0;
            Out[ob + d + 1] = o[j][1] * il0;
        }
    }
    if (ttok1 < rows) {
        const size_t ob = ((size_t)ttok1 * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d]     = o[j][2] * il1;
            Out[ob + d + 1] = o[j][3] * il1;
        }
    }
}

// 2. TC FlashAttention-2 Prefill for HD=512 (global layers, split-HD 4-warp-per-16-rows, scale=1.0).
//    Supports arbitrary per-rank GQA ratios (including TP=3/TP=6 uneven global head splits via `q2kv`).
//    Q fragments stay in registers (H4=128/warp, ~150 regs <= 168 -> ZERO stack/spill, 12 warps/SM, Br=48!).
// Grid: (ceil(rows / (48 / max_g)), nkv, 1), block: 384 (3 warp-quads = 48 query rows/CTA), smem: 83968 B (82 KiB).
extern "C" __global__ void __launch_bounds__(384, 1) g4_attn_prefill_tc_hd512(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ q2kv,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512;
    constexpr int H4 = 128;
    constexpr int BC = 32;
    constexpr int NT = 384;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* Ksm = smem;
    __nv_bfloat16* Vsm = smem + BC * HD;
    // 3 quads x 3 partial score tiles x 512 f32 = 18,432 B -> 32K + 32K + 18K = 82 KiB <= 99 KiB!
    float* Sx = reinterpret_cast<float*>(smem + 2 * BC * HD);

    const int kvh = blockIdx.y;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) {
            if (q < q_lo) q_lo = q;
            q_hi = q + 1;
        }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 48 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2;
    const int part = warp & 3;
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows;
    const int t_last = min(t0 + Br_t - 1, rows - 1);
    const int kmax = min(pos0 + t_last, pc - 1);

    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = pos0 + ctok0, qpos1 = pos0 + ctok1;

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff],     Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff],     Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }

    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    const size_t kv_base_off = (size_t)lane_id * kv_cap * (size_t)(nkv * HD) + (size_t)kvh * HD;
    const size_t kv_stride = (size_t)(nkv * HD);
    const __nv_bfloat16* K_base = K + kv_base_off;
    const __nv_bfloat16* V_base = V + kv_base_off;

    auto load_mat = [&](__nv_bfloat16* dst_sm, const __nv_bfloat16* src_base, int s0g) {
        #pragma unroll 1
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key = c >> 6, chunk = c & 63;
            const int gkey = s0g + key;
            const bool valid = (gkey <= kmax);
            const int gk = valid ? gkey : kmax;
            const int cs = (chunk & 56) | ((chunk & 7) ^ (key & 7));
            g4_cp16(dst_sm + key * HD + (cs << 3), src_base + (size_t)gk * kv_stride + (chunk << 3), valid);
        }
        asm volatile("cp.async.commit_group;");
    };

    const int n_tiles = kmax / BC + 1;
    load_mat(Ksm, K_base, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = ti * BC;
        load_mat(Vsm, V_base, s0);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;         ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;     ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Ksm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2],     qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }

        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0]     = s[j][0];
                dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0]     = s[j][2];
                dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0];
                my_sx[i01] = s[j][1];
                my_sx[i10] = s[j][2];
                my_sx[i11] = s[j][3];
            }
        }
        __syncthreads();
        if (ti + 1 < n_tiles) load_mat(Ksm, K_base, (ti + 1) * BC);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0];
                s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0];
                s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }

        const bool masked_tile = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks    ][0], s[2 * ks    ][1]),
                g4_cvt2_bf16(s[2 * ks    ][2], s[2 * ks    ][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]),
                g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Vsm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn],     pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        __syncthreads();
    }

    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
    const float il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    const int e_rr0 = 16 * quad + (lane >> 2), e_rr1 = e_rr0 + 8;
    const int e_nact = Br_t * g;
    const int e_tok0 = (e_rr0 < e_nact) ? (t0 + e_rr0 / g) : rows;
    const int e_tok1 = (e_rr1 < e_nact) ? (t0 + e_rr1 / g) : rows;
    if (e_tok0 < rows) {
        const int e_hed0 = q_lo + e_rr0 % g;
        const size_t ob = ((size_t)e_tok0 * nq + e_hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d]     = o[j][0] * il0;
            Out[ob + d + 1] = o[j][1] * il0;
        }
    }
    if (e_tok1 < rows) {
        const int e_hed1 = q_lo + e_rr1 % g;
        const size_t ob = ((size_t)e_tok1 * nq + e_hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d]     = o[j][2] * il1;
            Out[ob + d + 1] = o[j][3] * il1;
        }
    }
}

// 3. TC Split-KV Decode/Verify for HD=512 (global layers, 2 warp-quads = 32 query rows/CTA,
//    supports arbitrary per-rank GQA ratios via `q2kv`, Q fragments in registers -> ZERO stack/spill!).
// Grid: (ceil(rows / (32 / max_g)), nkv, n_splits), block: 256, smem: 77824 B (76 KiB).
// 100% CUDA-Graph capturable! Writes partials for g4_attn_combine_hd512.
extern "C" __global__ void __launch_bounds__(256, 1) g4_attn_dec_tc_hd512(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q2kv,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512;
    constexpr int H4 = 128;
    constexpr int BC = 32;
    constexpr int NT = 256;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* Ksm = smem;
    __nv_bfloat16* Vsm = smem + BC * HD;
    // 2 quads x 3 partial score tiles x 512 f32 = 12,288 B -> 32K + 32K + 12K = 76 KiB!
    float* Sx = reinterpret_cast<float*>(smem + 2 * BC * HD);

    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) {
            if (q < q_lo) q_lo = q;
            q_hi = q + 1;
        }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 32 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2;
    const int part = warp & 3;
    const int t0 = (int)blockIdx.x * Br_t;
    if (t0 >= rows) return;

    const int t_end = min(t0 + Br_t, rows);
    const int lane0 = row_lane[t0];
    int u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        if (rp > u_max) u_max = rp;
    }

    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const bool act0 = (rr0 < n_active && ttok0 < t_end && hed0 < q_hi);
    const bool act1 = (rr1 < n_active && ttok1 < t_end && hed1 < q_hi);

    const int total = u_max + 1;
    const int n_tiles_tot = (total + BC - 1) / BC;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        if (act0) {
            const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f;
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f;
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = row_pos[ctok0], qpos1 = row_pos[ctok1];

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff],     Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff],     Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }

    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    const size_t kv_lane_off = (size_t)lane0 * kv_cap * (size_t)(nkv * HD);
    const size_t kv_h_off = (size_t)kvh * HD;
    const size_t kv_stride = (size_t)(nkv * HD);

    auto load_mat = [&](__nv_bfloat16* dst_sm, const __nv_bfloat16* src_gl, int s0g) {
        #pragma unroll 4
        for (int c = tid; c < BC * (HD >> 3); c += NT) {
            const int key = c >> 6, chunk = c & 63;
            const int gkey = s0g + key;
            const bool valid = (gkey <= u_max);
            const int gk = valid ? gkey : u_max;
            const int cs = (chunk & 56) | ((chunk & 7) ^ (key & 7));
            const size_t off = kv_lane_off + (size_t)gk * kv_stride + kv_h_off + (chunk << 3);
            g4_cp16(dst_sm + key * HD + (cs << 3), src_gl + off, valid);
        }
        asm volatile("cp.async.commit_group;");
    };

    load_mat(Ksm, K, ti_lo * BC);

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = ti * BC;
        load_mat(Vsm, V, s0);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;         ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;     ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Ksm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2],     qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }

        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0]     = s[j][0];
                dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0]     = s[j][2];
                dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0];
                my_sx[i01] = s[j][1];
                my_sx[i10] = s[j][2];
                my_sx[i11] = s[j][3];
            }
        }
        __syncthreads();
        if (ti + 1 < ti_hi) load_mat(Ksm, K, (ti + 1) * BC);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0];
                s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0];
                s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }

        const bool masked_tile = (s0 + BC > row_pos[t0]);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks    ][0], s[2 * ks    ][1]),
                g4_cvt2_bf16(s[2 * ks    ][2], s[2 * ks    ][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]),
                g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(Vsm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn],     pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        __syncthreads();
    }

    if (act0) {
        const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            part_o[ob + d]     = o[j][0];
            part_o[ob + d + 1] = o[j][1];
        }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
            part_lse[li + 0] = (l0 > 0.f) ? m0 : -3.402823466e+38f;
            part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            part_o[ob + d]     = o[j][2];
            part_o[ob + d + 1] = o[j][3];
        }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
            part_lse[li + 0] = (l1 > 0.f) ? m1 : -3.402823466e+38f;
            part_lse[li + 1] = l1;
        }
    }
}

// =========================================================================
// Wave 5 (C28): Lossless BF12 KV Attention Kernels (`--kv-cache bf12`)
//   - Split-KV Decode/Verify (`g4_attn_dec_bf12_hd{256,512}` & TC `g4_attn_dec_tc_bf12_hd512`)
//   - Prefill (`g4_attn_prefill_bf12_hd{256,512}` & TC `g4_attn_prefill_tc_bf12_hd{256,512}`)
//   - Reuses exact `g4_attn_combine_hd{256,512}` unchanged!
// =========================================================================
template <int HD>
__device__ __forceinline__ void g4_attn_dec_bf12_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v,
    const uint8_t* __restrict__ kv_v_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    constexpr int EPT = HD / 32;
    constexpr size_t HB = (size_t)HD + (size_t)(HD >> 1);
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base = (((size_t)sp * rows + row) * nq + h) * HD;

    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.f;
        }
        #pragma unroll
        for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = 0.f;
        return;
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_head_off = (size_t)l_id * kv_cap * (size_t)nkv;

    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        const uint8_t* kp = kv_k + hi * HB;
        const uint8_t* vp = kv_v + hi * HB;
        const uint32_t kb_m1 = (uint32_t)__ldg(kv_k_base + hi) - 1u;
        const uint32_t vb_m1 = (uint32_t)__ldg(kv_v_base + hi) - 1u;

        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < EPT / 2; ++j) {
            const uint8_t ex = __ldg(kp + HD + j * 32 + lane);
            const uint8_t sm0 = __ldg(kp + (2 * j) * 32 + lane);
            const uint8_t sm1 = __ldg(kp + (2 * j + 1) * 32 + lane);
            dot = __fmaf_rn(qr[2 * j],     g4_bf12_dec(sm0, ex & 0xFu, kb_m1), dot);
            dot = __fmaf_rn(qr[2 * j + 1], g4_bf12_dec(sm1, ex >> 4,   kb_m1), dot);
        }
        const float score = g4_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        #pragma unroll
        for (int j = 0; j < EPT / 2; ++j) {
            const uint8_t ex = __ldg(vp + HD + j * 32 + lane);
            const uint8_t sm0 = __ldg(vp + (2 * j) * 32 + lane);
            const uint8_t sm1 = __ldg(vp + (2 * j + 1) * 32 + lane);
            acc[2 * j]     = __fmaf_rn(acc[2 * j],     alpha, __fmul_rn(beta, g4_bf12_dec(sm0, ex & 0xFu, vb_m1)));
            acc[2 * j + 1] = __fmaf_rn(acc[2 * j + 1], alpha, __fmul_rn(beta, g4_bf12_dec(sm1, ex >> 4,   vb_m1)));
        }
    }

    #pragma unroll
    for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = acc[i];
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_bf12_hd256(
    const float* q, const uint8_t* kv_k, const uint8_t* kv_k_base, const uint8_t* kv_v, const uint8_t* kv_v_base,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_bf12_body<256>(q, kv_k, kv_k_base, kv_v, kv_v_base, row_pos, row_lane, q_to_kvh,
                               part_o, part_lse, rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_bf12_hd512(
    const float* q, const uint8_t* kv_k, const uint8_t* kv_k_base, const uint8_t* kv_v, const uint8_t* kv_v_base,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_bf12_body<512>(q, kv_k, kv_k_base, kv_v, kv_v_base, row_pos, row_lane, q_to_kvh,
                               part_o, part_lse, rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

template <int HD>
__device__ __forceinline__ void g4_attn_prefill_bf12_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v,
    const uint8_t* __restrict__ kv_v_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const uint32_t* __restrict__ lane_spans,
    const int* __restrict__ lane_total_len,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    constexpr int EPT = HD / 32;
    constexpr size_t HB = (size_t)HD + (size_t)(HD >> 1);
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    int max_pos = q_pos;
    if (bidir_vis && lane_spans != nullptr) {
        const uint32_t* sp_row = lane_spans + (size_t)l_id * max_seq_len;
        const uint32_t q_sp = sp_row[q_pos];
        if (q_sp != 0u) {
            const int lim = lane_total_len[l_id];
            while (max_pos + 1 < lim && sp_row[max_pos + 1] == q_sp) ++max_pos;
        }
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_head_off = (size_t)l_id * kv_cap * (size_t)nkv;

    for (int p = min_pos; p <= max_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        const uint8_t* kp = kv_k + hi * HB;
        const uint8_t* vp = kv_v + hi * HB;
        const uint32_t kb_m1 = (uint32_t)__ldg(kv_k_base + hi) - 1u;
        const uint32_t vb_m1 = (uint32_t)__ldg(kv_v_base + hi) - 1u;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < EPT / 2; ++j) {
            const uint8_t ex = __ldg(kp + HD + j * 32 + lane);
            dot = __fmaf_rn(qr[2 * j],     g4_bf12_dec(__ldg(kp + (2 * j) * 32 + lane),     ex & 0xFu, kb_m1), dot);
            dot = __fmaf_rn(qr[2 * j + 1], g4_bf12_dec(__ldg(kp + (2 * j + 1) * 32 + lane), ex >> 4,   kb_m1), dot);
        }
        const float score = g4_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int j = 0; j < EPT / 2; ++j) {
            const uint8_t ex = __ldg(vp + HD + j * 32 + lane);
            acc[2 * j]     = __fmaf_rn(acc[2 * j],     alpha, __fmul_rn(beta, g4_bf12_dec(__ldg(vp + (2 * j) * 32 + lane),     ex & 0xFu, vb_m1)));
            acc[2 * j + 1] = __fmaf_rn(acc[2 * j + 1], alpha, __fmul_rn(beta, g4_bf12_dec(__ldg(vp + (2 * j + 1) * 32 + lane), ex >> 4,   vb_m1)));
        }
    }
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_bf12_hd256(
    const float* q, const uint8_t* kv_k, const uint8_t* kv_k_base, const uint8_t* kv_v, const uint8_t* kv_v_base,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_bf12_body<256>(q, kv_k, kv_k_base, kv_v, kv_v_base, row_pos, row_lane, lane_spans, lane_total_len,
                                   q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_bf12_hd512(
    const float* q, const uint8_t* kv_k, const uint8_t* kv_k_base, const uint8_t* kv_v, const uint8_t* kv_v_base,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_bf12_body<512>(q, kv_k, kv_k_base, kv_v, kv_v_base, row_pos, row_lane, lane_spans, lane_total_len,
                                   q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

__device__ __forceinline__ void g4_cp16_u8(void* dst, const void* src, bool full) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    const int sz = full ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(sz));
}

// Vectorized helper: unpack 4 sm bytes + 4 nibbles (at bit offset `shift` = 0 or 4) -> 4 BF16s in uint2.
__device__ __forceinline__ uint2 g4_bf12_unpack4_bf16(uint32_t sm4, uint32_t ex4, int shift, uint32_t bm1) {
    const uint32_t b0 = g4_bf12_dec_u16( sm4        & 0xFFu, (ex4 >> (0  + shift)) & 0xFu, bm1);
    const uint32_t b1 = g4_bf12_dec_u16((sm4 >> 8)  & 0xFFu, (ex4 >> (8  + shift)) & 0xFu, bm1);
    const uint32_t b2 = g4_bf12_dec_u16((sm4 >> 16) & 0xFFu, (ex4 >> (16 + shift)) & 0xFu, bm1);
    const uint32_t b3 = g4_bf12_dec_u16((sm4 >> 24) & 0xFFu, (ex4 >> (24 + shift)) & 0xFu, bm1);
    return make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

// Stage 1: asynchronously cp.async raw BF12 tile [BC=32, HB] (25% smaller than BF16!) + 32 B base into shared memory!
template <int HD, int BC, int NT>
__device__ __forceinline__ void g4_cp_bf12_raw(
    uint8_t* raw_sm,
    uint8_t* base_sm,
    const uint8_t* src_gl,
    const uint8_t* src_base,
    size_t lane_head_off, int kvh, int nkv, int kv_cap, int sliding_window,
    int s0g, int kmax, int tid
) {
    constexpr size_t HB = (size_t)HD + (size_t)(HD >> 1); // 384 (HD=256) or 768 (HD=512)
    constexpr int CH16 = (int)(HB >> 4);                  // 24  (HD=256) or 48  (HD=512)
    #pragma unroll 2
    for (int c = tid; c < BC * CH16; c += NT) {
        const int key = c / CH16;
        const int ch  = c - key * CH16;
        const int gkey = s0g + key;
        const bool valid = (gkey <= kmax);
        const int gk = valid ? gkey : kmax;
        const int slot = (sliding_window > 0) ? (gk % kv_cap) : gk;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        g4_cp16_u8(raw_sm + (size_t)key * HB + (size_t)(ch << 4),
                   src_gl + hi * HB + (size_t)(ch << 4), valid);
    }
    if (tid < BC) {
        const int gkey = s0g + tid;
        if (gkey <= kmax) {
            const int slot = (sliding_window > 0) ? (gkey % kv_cap) : gkey;
            base_sm[tid] = __ldg(src_base + lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh);
        } else {
            base_sm[tid] = 1u;
        }
    }
    asm volatile("cp.async.commit_group;");
}

// Stage 2: unpack staged raw BF12 tile from on-chip shared memory -> swizzled BF16 KVsm via uint2/uint4!
template <int HD, int BC, int NT>
__device__ __forceinline__ void g4_unpack_bf12_from_raw(
    __nv_bfloat16* dst_sm,
    const uint8_t* raw_sm,
    const uint8_t* base_sm,
    int s0g, int kmax, int tid
) {
    constexpr size_t HB = (size_t)HD + (size_t)(HD >> 1);
    constexpr int GRP_PER_KEY = HD >> 4; // 16 (HD=256) or 32 (HD=512)
    constexpr int CHUNK_MASK = (HD == 512) ? 56 : 24;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 2
    for (int idx = tid; idx < BC * GRP_PER_KEY; idx += NT) {
        const int key = idx / GRP_PER_KEY;
        const int grp = idx & (GRP_PER_KEY - 1);
        const int j = grp >> 2;
        const int g = grp & 3;
        const int d0 = (2 * j) * 32 + g * 8;
        const int d1 = (2 * j + 1) * 32 + g * 8;
        const int p0 = j * 32 + g * 8;
        uint4 v0 = z4, v1 = z4;
        if (s0g + key <= kmax) {
            const uint8_t* sp = raw_sm + (size_t)key * HB;
            const uint32_t bm1 = (uint32_t)base_sm[key] - 1u;
            const uint2 sm0 = *reinterpret_cast<const uint2*>(sp + d0);
            const uint2 sm1 = *reinterpret_cast<const uint2*>(sp + d1);
            const uint2 ex  = *reinterpret_cast<const uint2*>(sp + HD + p0);
            const uint2 u0a = g4_bf12_unpack4_bf16(sm0.x, ex.x, 0, bm1);
            const uint2 u0b = g4_bf12_unpack4_bf16(sm0.y, ex.y, 0, bm1);
            const uint2 u1a = g4_bf12_unpack4_bf16(sm1.x, ex.x, 4, bm1);
            const uint2 u1b = g4_bf12_unpack4_bf16(sm1.y, ex.y, 4, bm1);
            v0 = make_uint4(u0a.x, u0a.y, u0b.x, u0b.y);
            v1 = make_uint4(u1a.x, u1a.y, u1b.x, u1b.y);
        }
        const int c0 = d0 >> 3, cs0 = (c0 & CHUNK_MASK) | ((c0 & 7) ^ (key & 7));
        const int c1 = d1 >> 3, cs1 = (c1 & CHUNK_MASK) | ((c1 & 7) ^ (key & 7));
        *reinterpret_cast<uint4*>(dst_sm + key * HD + (cs0 << 3)) = v0;
        *reinterpret_cast<uint4*>(dst_sm + key * HD + (cs1 << 3)) = v1;
    }
}

// Blackwell TC Split-KV Global Decode/Verify for HD=512 with Lossless BF12 KV (-24.9% HBM read!).
// Overlapped cp.async pipeline: KVsm (32 KiB) + RawBuf (24 KiB) + Sx (12 KiB) + BaseBuf (64 B) = 68 KiB!
// Grid: (ceil(rows / (32 / max_g)), nkv, n_splits), block: 256, smem: 77824 B (76 KiB).
extern "C" __global__ void __launch_bounds__(256, 1) g4_attn_dec_tc_bf12_hd512(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V,
    const uint8_t* __restrict__ V_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q2kv,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 256;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB (swizzled BF16 K or V)
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 24 KiB (cp.async raw BF12)
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * 768);          // 12 KiB (2 quads x 1536 f32)
    uint8_t* BaseBuf = reinterpret_cast<uint8_t*>(Sx + 3072);         // 32 B (per-key BF12 base)

    const int kvh = blockIdx.y, sp = blockIdx.z;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 32 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (int)blockIdx.x * Br_t;
    if (t0 >= rows) return;

    const int t_end = min(t0 + Br_t, rows);
    const int lane0 = row_lane[t0];
    int u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        if (rp > u_max) u_max = rp;
    }

    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const bool act0 = (rr0 < n_active && ttok0 < t_end && hed0 < q_hi);
    const bool act1 = (rr1 < n_active && ttok1 < t_end && hed1 < q_hi);

    const int total = u_max + 1;
    const int n_tiles_tot = (total + BC - 1) / BC;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        if (act0) {
            const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f;
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f;
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = row_pos[ctok0], qpos1 = row_pos[ctok1];

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff],     Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff],     Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane0 * kv_cap * (size_t)nkv;

    // Prologue: cp.async K_{ti_lo} -> RawBuf -> unpack into KVsm
    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, ti_lo * BC, u_max, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, ti_lo * BC, u_max, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = ti * BC;
        // Overlap V_{ti} cp.async (24 KiB) behind Q*K MMA + Sx reduce + softmax!
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, 0, s0, u_max, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2],     qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        // K in KVsm is dead & V raw tile has arrived in RawBuf -> unpack V into KVsm!
        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, u_max, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > row_pos[t0]);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        // Overlap K_{ti+1} cp.async (24 KiB) behind P*V MMA!
        if (ti + 1 < ti_hi) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, u_max, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr = (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_hi) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, (ti + 1) * BC, u_max, tid);
            __syncthreads();
        }
    }

    if (act0) {
        const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            part_o[ob + d] = o[j][0]; part_o[ob + d + 1] = o[j][1];
        }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
            part_lse[li + 0] = (l0 > 0.f) ? m0 : -3.402823466e+38f;
            part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            part_o[ob + d] = o[j][2]; part_o[ob + d + 1] = o[j][3];
        }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
            part_lse[li + 0] = (l1 > 0.f) ? m1 : -3.402823466e+38f;
            part_lse[li + 1] = l1;
        }
    }
}

// Blackwell TC FlashAttention-2 Prefill for HD=256 with Lossless BF12 KV.
// Overlapped cp.async pipeline: KVsm (16 KiB) + RawBuf (12 KiB) + BaseBuf (32 B) = 28 KiB <= 32 KiB!
// Grid: (ceil(rows / (96 / g)), nkv, 1), block: 192, smem: 32768 B (32 KiB).
extern "C" __global__ void __launch_bounds__(192, 1) g4_attn_prefill_tc_bf12_hd256(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V, const uint8_t* __restrict__ V_base,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 256, BC = 32, NT = 192;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 16 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 12 KiB
    uint8_t* BaseBuf = RawBuf + BC * 384;                             // 32 B
    const int g = nq / nkv, Br_t = 96 / g;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int kvh = blockIdx.y;
    const int t0 = (int)(gridDim.x - 1 - blockIdx.x) * Br_t;
    if (t0 >= rows) return;
    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1);
    const int kmin = (sliding_window > 0 && pos0 + t0 + 1 > sliding_window) ? (pos0 + t0 + 1 - sliding_window) : 0;
    const int kmax = min(pos0 + t_last, pc - 1);

    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD, qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = pos0 + ttok0, qpos1 = pos0 + ttok1;
    const int qmin0 = (sliding_window > 0 && qpos0 + 1 > sliding_window) ? (qpos0 + 1 - sliding_window) : 0;
    const int qmin1 = (sliding_window > 0 && qpos1 + 1 > sliding_window) ? (qpos1 + 1 - sliding_window) : 0;

    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    const int n_tiles = (kmax - kmin) / BC + 1;

    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, kmin, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, kmin, kmax, tid);
    __syncthreads();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = kmin + ti * BC;
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, s0, kmax, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        const bool need_mask = (s0 + BC > pos0 + t0) || (sliding_window > 0 && s0 < pos0 + t_last + 1 - sliding_window);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (need_mask) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1) || key < (e < 2 ? qmin0 : qmin1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, kmax, tid);
        __syncthreads();
        if (ti + 1 < n_tiles) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, kmin + (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]),
                g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]),
                g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, kmin + (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }
    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (ttok0 < rows) {
        const size_t ob = ((size_t)ttok0 * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0;
        }
    }
    if (ttok1 < rows) {
        const size_t ob = ((size_t)ttok1 * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1;
        }
    }
}

// Blackwell TC FlashAttention-2 Prefill for HD=512 with Lossless BF12 KV.
// Overlapped cp.async pipeline: KVsm (32 KiB) + RawBuf (24 KiB) + Sx (18 KiB) + BaseBuf (32 B) = 74 KiB!
// Grid: (ceil(rows / (48 / max_g)), nkv, 1), block: 384, smem: 83968 B (82 KiB).
extern "C" __global__ void __launch_bounds__(384, 1) g4_attn_prefill_tc_bf12_hd512(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V, const uint8_t* __restrict__ V_base,
    const int* __restrict__ q2kv,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 384;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 24 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * 768);          // 18 KiB (3 quads x 1536 f32)
    uint8_t* BaseBuf = reinterpret_cast<uint8_t*>(Sx + 4608);         // 32 B

    const int kvh = blockIdx.y;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 48 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1), kmax = min(pos0 + t_last, pc - 1);
    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = pos0 + ctok0, qpos1 = pos0 + ctok1;

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    const int n_tiles = kmax / BC + 1;

    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, 0, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, 0, kmax, tid);
    __syncthreads();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = ti * BC;
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, 0, s0, kmax, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, kmax, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        if (ti + 1 < n_tiles) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }
    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (ttok0 < rows) {
        const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0;
        }
    }
    if (ttok1 < rows) {
        const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) {
            const int d = 8 * j + 2 * (lane & 3);
            Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1;
        }
    }
}

// =========================================================================
// Wave 7 (C29): Per-Head Scaled FP8 E4M3 KV Attention Kernels (`--kv-cache fp8`)
//   - 2.0x KV VRAM & DRAM bandwidth reduction on HD=256 (sliding) & HD=512 (global)!
//   - Scalar split-KV decode/verify, scalar vision-mask prefill, and Blackwell TC MMA!
// =========================================================================
template <int HD>
__device__ __forceinline__ void g4_attn_dec_fp8_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k,
    const float* __restrict__ kv_k_scale,
    const uint8_t* __restrict__ kv_v,
    const float* __restrict__ kv_v_scale,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);

    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base = (((size_t)sp * rows + row) * nq + h) * HD;
    if (p_lo >= p_hi) {
        if (lane == 0) {
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.f;
        }
        #pragma unroll
        for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = 0.f;
        return;
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_head_off = (size_t)l_id * kv_cap * (size_t)nkv;

    for (int p = p_lo; p < p_hi; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        const uint8_t* kp = kv_k + hi * HD;
        const uint8_t* vp = kv_v + hi * HD;
        const float ksc = __ldg(kv_k_scale + hi);
        const float vsc = __ldg(kv_v_scale + hi);

        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            dot = __fmaf_rn(qr[i], g4_e4m3_to_f32(__ldg(kp + i * 32 + lane)), dot);
        }
        const float score = __fmul_rn(g4_warp_sum(dot), ksc);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        const float b_vsc = __fmul_rn(beta, vsc);
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;

        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(b_vsc, g4_e4m3_to_f32(__ldg(vp + i * 32 + lane))));
        }
    }

    #pragma unroll
    for (int i = 0; i < EPT; ++i) part_o[o_base + i * 32 + lane] = acc[i];
    if (lane == 0) {
        part_lse[lse_idx + 0] = m_max;
        part_lse[lse_idx + 1] = l_sum;
    }
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_fp8_hd256(
    const float* q, const uint8_t* kv_k, const float* kv_k_scale, const uint8_t* kv_v, const float* kv_v_scale,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_fp8_body<256>(q, kv_k, kv_k_scale, kv_v, kv_v_scale, row_pos, row_lane, q_to_kvh,
                              part_o, part_lse, rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_dec_fp8_hd512(
    const float* q, const uint8_t* kv_k, const float* kv_k_scale, const uint8_t* kv_v, const float* kv_v_scale,
    const int* row_pos, const int* row_lane, const int* q_to_kvh,
    float* part_o, float* part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int n_splits
) {
    G4_PDL_ENTRY();
    g4_attn_dec_fp8_body<512>(q, kv_k, kv_k_scale, kv_v, kv_v_scale, row_pos, row_lane, q_to_kvh,
                              part_o, part_lse, rows, nq, nkv, kv_cap, sliding_window, n_splits);
}

template <int HD>
__device__ __forceinline__ void g4_attn_prefill_fp8_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_k,
    const float* __restrict__ kv_k_scale,
    const uint8_t* __restrict__ kv_v,
    const float* __restrict__ kv_v_scale,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const uint32_t* __restrict__ lane_spans,
    const int* __restrict__ lane_total_len,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    constexpr int EPT = HD / 32;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int kvh = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    int max_pos = q_pos;
    if (bidir_vis && lane_spans != nullptr) {
        const uint32_t* sp_row = lane_spans + (size_t)l_id * max_seq_len;
        const uint32_t q_sp = sp_row[q_pos];
        if (q_sp != 0u) {
            const int lim = lane_total_len[l_id];
            while (max_pos + 1 < lim && sp_row[max_pos + 1] == q_sp) ++max_pos;
        }
    }

    const float* qv = q + ((size_t)row * nq + h) * HD;
    float qr[EPT], acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) { qr[i] = qv[i * 32 + lane]; acc[i] = 0.f; }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    const size_t lane_head_off = (size_t)l_id * kv_cap * (size_t)nkv;

    for (int p = min_pos; p <= max_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        const uint8_t* kp = kv_k + hi * HD;
        const uint8_t* vp = kv_v + hi * HD;
        const float ksc = __ldg(kv_k_scale + hi);
        const float vsc = __ldg(kv_v_scale + hi);
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) dot = __fmaf_rn(qr[i], g4_e4m3_to_f32(__ldg(kp + i * 32 + lane)), dot);
        const float score = __fmul_rn(g4_warp_sum(dot), ksc);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta = expf(__fsub_rn(score, m_new));
        const float b_vsc = __fmul_rn(beta, vsc);
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(b_vsc, g4_e4m3_to_f32(__ldg(vp + i * 32 + lane))));
    }
    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    float* dst = out + ((size_t)row * nq + h) * HD;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) dst[i * 32 + lane] = __fmul_rn(acc[i], inv_l);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_fp8_hd256(
    const float* q, const uint8_t* kv_k, const float* kv_k_scale, const uint8_t* kv_v, const float* kv_v_scale,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_fp8_body<256>(q, kv_k, kv_k_scale, kv_v, kv_v_scale, row_pos, row_lane, lane_spans, lane_total_len,
                                  q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

extern "C" __global__ void __launch_bounds__(32) g4_attn_prefill_fp8_hd512(
    const float* q, const uint8_t* kv_k, const float* kv_k_scale, const uint8_t* kv_v, const float* kv_v_scale,
    const int* row_pos, const int* row_lane, const uint32_t* lane_spans, const int* lane_total_len,
    const int* q_to_kvh, float* out,
    int rows, int nq, int nkv, int kv_cap, int max_seq_len, int sliding_window, int bidir_vis
) {
    G4_PDL_ENTRY();
    g4_attn_prefill_fp8_body<512>(q, kv_k, kv_k_scale, kv_v, kv_v_scale, row_pos, row_lane, lane_spans, lane_total_len,
                                  q_to_kvh, out, rows, nq, nkv, kv_cap, max_seq_len, sliding_window, bidir_vis);
}

// Stage 1 (FP8): asynchronously cp.async raw FP8 tile [BC=32, HD] (2.0x smaller than BF16!) + 32 f32 scales
template <int HD, int BC, int NT>
__device__ __forceinline__ void g4_cp_fp8_raw(
    uint8_t* raw_sm,
    float* scale_sm,
    const uint8_t* src_gl,
    const float* src_scale,
    size_t lane_head_off, int kvh, int nkv, int kv_cap, int sliding_window,
    int s0g, int kmax, int tid
) {
    constexpr int CH16 = HD >> 4; // 16 (HD=256) or 32 (HD=512)
    #pragma unroll 2
    for (int c = tid; c < BC * CH16; c += NT) {
        const int key = c / CH16;
        const int ch  = c - key * CH16;
        const int gkey = s0g + key;
        const bool valid = (gkey <= kmax);
        const int gk = valid ? gkey : kmax;
        const int slot = (sliding_window > 0) ? (gk % kv_cap) : gk;
        const size_t hi = lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh;
        g4_cp16_u8(raw_sm + (size_t)key * HD + (size_t)(ch << 4),
                   src_gl + hi * HD + (size_t)(ch << 4), valid);
    }
    if (tid < BC) {
        const int gkey = s0g + tid;
        if (gkey <= kmax) {
            const int slot = (sliding_window > 0) ? (gkey % kv_cap) : gkey;
            scale_sm[tid] = __ldg(src_scale + lane_head_off + (size_t)slot * (size_t)nkv + (size_t)kvh);
        } else {
            scale_sm[tid] = 0.0f;
        }
    }
    asm volatile("cp.async.commit_group;");
}

// Stage 2 (FP8): unpack staged raw FP8 tile -> swizzled BF16 KVsm via uint4!
template <int HD, int BC, int NT>
__device__ __forceinline__ void g4_unpack_fp8_from_raw(
    __nv_bfloat16* dst_sm,
    const uint8_t* raw_sm,
    const float* scale_sm,
    int s0g, int kmax, int tid
) {
    constexpr int CH8 = HD >> 3; // 32 (HD=256) or 64 (HD=512)
    constexpr int CHUNK_MASK = (HD == 512) ? 56 : 24;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 2
    for (int idx = tid; idx < BC * CH8; idx += NT) {
        const int key = idx / CH8;
        const int chunk = idx - key * CH8;
        uint4 v = z4;
        if (s0g + key <= kmax) {
            const uint2 u8 = *reinterpret_cast<const uint2*>(raw_sm + (size_t)key * HD + (size_t)(chunk << 3));
            const float sc = scale_sm[key];
            const uint2 lo = g4_fp8_unpack4_bf16(u8.x, sc);
            const uint2 hi = g4_fp8_unpack4_bf16(u8.y, sc);
            v = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
        const int cs = (chunk & CHUNK_MASK) | ((chunk & 7) ^ (key & 7));
        *reinterpret_cast<uint4*>(dst_sm + key * HD + (cs << 3)) = v;
    }
}

// Blackwell TC Split-KV Global Decode/Verify for HD=512 with FP8 E4M3 KV (-49.6% HBM read!).
// Grid: (ceil(rows / (32 / max_g)), nkv, n_splits), block: 256, smem: 65536 B (64 KiB).
extern "C" __global__ void __launch_bounds__(256, 1) g4_attn_dec_tc_fp8_hd512(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V, const float* __restrict__ V_scale,
    const int* __restrict__ row_pos, const int* __restrict__ row_lane, const int* __restrict__ q2kv,
    float* __restrict__ part_o, float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 256;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 16 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * HD);           // 12 KiB
    float* ScBuf = Sx + 3072;                                         // 128 B

    const int kvh = blockIdx.y, sp = blockIdx.z;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 32 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (int)blockIdx.x * Br_t;
    if (t0 >= rows) return;

    const int t_end = min(t0 + Br_t, rows);
    const int lane0 = row_lane[t0];
    int u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        if (rp > u_max) u_max = rp;
    }

    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const bool act0 = (rr0 < n_active && ttok0 < t_end && hed0 < q_hi);
    const bool act1 = (rr1 < n_active && ttok1 < t_end && hed1 < q_hi);

    const int total = u_max + 1;
    const int n_tiles_tot = (total + BC - 1) / BC;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        if (act0) {
            const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
                part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = row_pos[ctok0], qpos1 = row_pos[ctok1];

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff],     Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff],     Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane0 * kv_cap * (size_t)nkv;

    g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, ti_lo * BC, u_max, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, ti_lo * BC, u_max, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = ti * BC;
        g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, V, V_scale, lane_head_off, kvh, nkv, kv_cap, 0, s0, u_max, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, s0, u_max, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > min(qpos0, qpos1));
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        if (ti + 1 < ti_hi) {
            g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, u_max, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_hi) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, (ti + 1) * BC, u_max, tid);
            __syncthreads();
        }
    }
    if (act0) {
        const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][0]; part_o[ob + d + 1] = o[j][1]; }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
            part_lse[li] = (l0 > 0.f) ? m0 : -3.402823466e+38f; part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][2]; part_o[ob + d + 1] = o[j][3]; }
        if (part == 0 && (lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
            part_lse[li] = (l1 > 0.f) ? m1 : -3.402823466e+38f; part_lse[li + 1] = l1;
        }
    }
}

// Blackwell TC FlashAttention-2 Prefill for HD=256 with FP8 E4M3 KV (smem: 28 KiB!).
extern "C" __global__ void __launch_bounds__(192) g4_attn_prefill_tc_fp8_hd256(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V, const float* __restrict__ V_scale,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 256, BC = 32, NT = 192;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 16 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 8 KiB
    float* ScBuf = reinterpret_cast<float*>(RawBuf + BC * HD);        // 128 B

    const int g = nq / nkv, Br_t = 96 / g;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int kvh = blockIdx.y;
    const int t0 = (int)(gridDim.x - 1 - blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1);
    const int kmin = (sliding_window > 0 && pos0 + t0 + 1 > sliding_window) ? (pos0 + t0 + 1 - sliding_window) : 0;
    const int kmax = min(pos0 + t_last, pc - 1);

    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD, qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = pos0 + ttok0, qpos1 = pos0 + ttok1;
    const int qmin0 = (sliding_window > 0 && qpos0 + 1 > sliding_window) ? (qpos0 + 1 - sliding_window) : 0;
    const int qmin1 = (sliding_window > 0 && qpos1 + 1 > sliding_window) ? (qpos1 + 1 - sliding_window) : 0;

    unsigned qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    const int n_tiles = (kmax - kmin) / BC + 1;

    g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, kmin, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, kmin, kmax, tid);
    __syncthreads();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = kmin + ti * BC;
        g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, V, V_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, s0, kmax, tid);
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        const bool need_mask = (s0 + BC > pos0 + t0) || (sliding_window > 0 && s0 < pos0 + t_last + 1 - sliding_window);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (need_mask) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1) || key < (e < 2 ? qmin0 : qmin1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, s0, kmax, tid);
        __syncthreads();
        if (ti + 1 < n_tiles) {
            g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, kmin + (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, kmin + (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }
    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (ttok0 < rows) {
        const size_t ob = ((size_t)ttok0 * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0; }
    }
    if (ttok1 < rows) {
        const size_t ob = ((size_t)ttok1 * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1; }
    }
}

// Blackwell TC FlashAttention-2 Prefill for HD=512 with FP8 E4M3 KV (smem: 70 KiB!).
extern "C" __global__ void __launch_bounds__(384, 1) g4_attn_prefill_tc_fp8_hd512(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V, const float* __restrict__ V_scale,
    const int* __restrict__ q2kv,
    float* __restrict__ Out,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 384;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 16 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * HD);           // 18 KiB (3 quads x 1536 f32)
    float* ScBuf = Sx + 4608;                                         // 128 B

    const int kvh = blockIdx.y;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 48 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1), kmax = min(pos0 + t_last, pc - 1);
    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = pos0 + ctok0, qpos1 = pos0 + ctok1;

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    #pragma unroll
    for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    const int n_tiles = kmax / BC + 1;

    g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, 0, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, 0, kmax, tid);
    __syncthreads();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int s0 = ti * BC;
        g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, V, V_scale, lane_head_off, kvh, nkv, kv_cap, 0, s0, kmax, tid);
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, s0, kmax, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        if (ti + 1 < n_tiles) {
            g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }
    const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (ttok0 < rows) {
        const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0; }
    }
    if (ttok1 < rows) {
        const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1; }
    }
}

// =========================================================================
// Phase-1B High-BW Blackwell TC Upgrades (0 spills, all TP worlds 1/2/3/4/6/8):
//   1. L2-Superblocked Global Prefill (`g4_attn_prefill_tc_{bf12,fp8,}_hd512_sb`):
//      Pins 12 MiB KV superblocks inside GB10's 24 MiB L2 cache across all query waves,
//      cutting 128K-192K global KV DRAM traffic by ~4x-8x with cache-streaming Out I/O.
//   2. Sliding-Window TC Split-KV Decode/Verify (`g4_attn_dec_tc_{bf12,fp8,}_hd256`):
//      Reads the 1024-token sliding KV window ONCE across all 16-32 verify rows (32x less
//      HBM traffic across 50 sliding layers vs scalar 1-warp-per-row decode!).
//   3. Wide 64-Q-row Global TC Split-KV Decode (`g4_attn_dec_tc_bf12_hd512_q2`):
//      Handles all 16 verify tokens per CTA on TP8 (64 Q-rows, 1x global KV read vs 2x!).
// =========================================================================

// 1a. L2-Superblocked Blackwell TC FlashAttention-2 Prefill for HD=512 (BF12 KV)
extern "C" __global__ void __launch_bounds__(384, 1) g4_attn_prefill_tc_bf12_hd512_sb(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V, const uint8_t* __restrict__ V_base,
    const int* __restrict__ q2kv,
    float* __restrict__ Out,
    float* __restrict__ lse_buf,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id,
    int ti_lo, int ti_hi, int is_first, int is_last
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 384;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 24 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * 768);          // 18 KiB
    uint8_t* BaseBuf = reinterpret_cast<uint8_t*>(Sx + 4608);         // 32 B

    const int kvh = blockIdx.y;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 48 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1), kmax = min(pos0 + t_last, pc - 1);
    const int ti_end = min(ti_hi, kmax / BC + 1);
    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;

    if (ti_lo >= ti_end) {
        if (is_last) {
            if (ttok0 < rows) {
                const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
                const float l0 = is_first ? 0.f : lse_buf[((size_t)ttok0 * nq + hed0) * 2 + 1];
                const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) {
                    const int d = 8 * j + 2 * (lane & 3);
                    Out[ob + d]     = is_first ? 0.f : (__ldcs(&Out[ob + d]) * il0);
                    Out[ob + d + 1] = is_first ? 0.f : (__ldcs(&Out[ob + d + 1]) * il0);
                }
            }
            if (ttok1 < rows) {
                const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
                const float l1 = is_first ? 0.f : lse_buf[((size_t)ttok1 * nq + hed1) * 2 + 1];
                const float il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) {
                    const int d = 8 * j + 2 * (lane & 3);
                    Out[ob + d]     = is_first ? 0.f : (__ldcs(&Out[ob + d]) * il1);
                    Out[ob + d + 1] = is_first ? 0.f : (__ldcs(&Out[ob + d + 1]) * il1);
                }
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = pos0 + ctok0, qpos1 = pos0 + ctok1;

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    if (is_first) {
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    } else {
        if (ttok0 < rows) {
            const size_t li = ((size_t)ttok0 * nq + hed0) * 2;
            m0 = lse_buf[li + 0]; l0 = lse_buf[li + 1];
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                o[j][0] = __ldcs(&Out[ob + d]); o[j][1] = __ldcs(&Out[ob + d + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; }
        }
        if (ttok1 < rows) {
            const size_t li = ((size_t)ttok1 * nq + hed1) * 2;
            m1 = lse_buf[li + 0]; l1 = lse_buf[li + 1];
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                o[j][2] = __ldcs(&Out[ob + d]); o[j][3] = __ldcs(&Out[ob + d + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] = 0.f; o[j][3] = 0.f; }
        }
    }

    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, ti_lo * BC, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, ti_lo * BC, kmax, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_end; ++ti) {
        const int s0 = ti * BC;
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, 0, s0, kmax, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, kmax, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        if (ti + 1 < ti_end) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_end) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }

    if (is_last) {
        const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
        if (ttok0 < rows) {
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0;
            }
        }
        if (ttok1 < rows) {
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1;
            }
        }
    } else {
        if (ttok0 < rows) {
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                __stcs(&Out[ob + d], o[j][0]); __stcs(&Out[ob + d + 1], o[j][1]);
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = ((size_t)ttok0 * nq + hed0) * 2;
                lse_buf[li + 0] = m0; lse_buf[li + 1] = l0;
            }
        }
        if (ttok1 < rows) {
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                __stcs(&Out[ob + d], o[j][2]); __stcs(&Out[ob + d + 1], o[j][3]);
            }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = ((size_t)ttok1 * nq + hed1) * 2;
                lse_buf[li + 0] = m1; lse_buf[li + 1] = l1;
            }
        }
    }
}

// 1b. L2-Superblocked Blackwell TC FlashAttention-2 Prefill for HD=512 (FP8 E4M3 KV)
extern "C" __global__ void __launch_bounds__(384, 1) g4_attn_prefill_tc_fp8_hd512_sb(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V, const float* __restrict__ V_scale,
    const int* __restrict__ q2kv,
    float* __restrict__ Out,
    float* __restrict__ lse_buf,
    int rows, int nq, int nkv, int kv_cap, int pos0, int lane_id,
    int ti_lo, int ti_hi, int is_first, int is_last
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 384;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 16 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * HD);           // 18 KiB
    float* ScBuf = Sx + 4608;                                         // 128 B

    const int kvh = blockIdx.y;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 48 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (n_x - 1 - (int)blockIdx.x) * Br_t;
    if (t0 >= rows) return;

    const int pc = pos0 + rows, t_last = min(t0 + Br_t - 1, rows - 1), kmax = min(pos0 + t_last, pc - 1);
    const int ti_end = min(ti_hi, kmax / BC + 1);
    const int n_active = Br_t * g;
    const int rr0 = 16 * quad + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = (rr0 < n_active) ? (t0 + rr0 / g) : rows;
    const int ttok1 = (rr1 < n_active) ? (t0 + rr1 / g) : rows;
    const int hed0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
    const int hed1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;

    if (ti_lo >= ti_end) {
        if (is_last) {
            if (ttok0 < rows) {
                const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
                const float l0 = is_first ? 0.f : lse_buf[((size_t)ttok0 * nq + hed0) * 2 + 1];
                const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) {
                    const int d = 8 * j + 2 * (lane & 3);
                    Out[ob + d]     = is_first ? 0.f : (__ldcs(&Out[ob + d]) * il0);
                    Out[ob + d + 1] = is_first ? 0.f : (__ldcs(&Out[ob + d + 1]) * il0);
                }
            }
            if (ttok1 < rows) {
                const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
                const float l1 = is_first ? 0.f : lse_buf[((size_t)ttok1 * nq + hed1) * 2 + 1];
                const float il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) {
                    const int d = 8 * j + 2 * (lane & 3);
                    Out[ob + d]     = is_first ? 0.f : (__ldcs(&Out[ob + d]) * il1);
                    Out[ob + d + 1] = is_first ? 0.f : (__ldcs(&Out[ob + d + 1]) * il1);
                }
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD + (size_t)part * H4;
    const size_t qb1 = ((size_t)ctok1 * nq + hed1) * HD + (size_t)part * H4;
    const int qpos0 = pos0 + ctok0, qpos1 = pos0 + ctok1;

    unsigned qf[H4 / 16][4];
    #pragma unroll
    for (int ks = 0; ks < H4 / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        qf[ks][0] = g4_cvt2_bf16(Q[qb0 + doff], Q[qb0 + doff + 1]);
        qf[ks][1] = g4_cvt2_bf16(Q[qb1 + doff], Q[qb1 + doff + 1]);
        qf[ks][2] = g4_cvt2_bf16(Q[qb0 + doff + 8], Q[qb0 + doff + 9]);
        qf[ks][3] = g4_cvt2_bf16(Q[qb1 + doff + 8], Q[qb1 + doff + 9]);
    }
    float o[H4 / 8][4];
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    if (is_first) {
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    } else {
        if (ttok0 < rows) {
            const size_t li = ((size_t)ttok0 * nq + hed0) * 2;
            m0 = lse_buf[li + 0]; l0 = lse_buf[li + 1];
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                o[j][0] = __ldcs(&Out[ob + d]); o[j][1] = __ldcs(&Out[ob + d + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; }
        }
        if (ttok1 < rows) {
            const size_t li = ((size_t)ttok1 * nq + hed1) * 2;
            m1 = lse_buf[li + 0]; l1 = lse_buf[li + 1];
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) {
                const int d = 8 * j + 2 * (lane & 3);
                o[j][2] = __ldcs(&Out[ob + d]); o[j][3] = __ldcs(&Out[ob + d + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] = 0.f; o[j][3] = 0.f; }
        }
    }

    const size_t lane_head_off = (size_t)lane_id * kv_cap * (size_t)nkv;
    g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, ti_lo * BC, kmax, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, ti_lo * BC, kmax, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_end; ++ti) {
        const int s0 = ti * BC;
        g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, V, V_scale, lane_head_off, kvh, nkv, kv_cap, 0, s0, kmax, tid);
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf[ks], ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf[ks], bb);
            }
        }
        float* my_sx = Sx + quad * 1536;
        if (part > 0) {
            float* dst_sx = my_sx + (part - 1) * 512;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                dst_sx[r0 * 32 + c0] = s[j][0]; dst_sx[r0 * 32 + c0 + 1] = s[j][1];
                dst_sx[r1 * 32 + c0] = s[j][2]; dst_sx[r1 * 32 + c0 + 1] = s[j][3];
            }
        }
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                s[j][0] = (s[j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                s[j][1] = (s[j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                s[j][2] = (s[j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                s[j][3] = (s[j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                my_sx[i00] = s[j][0]; my_sx[i01] = s[j][1]; my_sx[i10] = s[j][2]; my_sx[i11] = s[j][3];
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, s0, kmax, tid);
        if (part > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                s[j][0] = my_sx[r0 * 32 + c0]; s[j][1] = my_sx[r0 * 32 + c0 + 1];
                s[j][2] = my_sx[r1 * 32 + c0]; s[j][3] = my_sx[r1 * 32 + c0 + 1];
            }
        }
        const bool masked_tile = (s0 + BC > pos0 + t0);
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                if (masked_tile) {
                    const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                    if (key > (e < 2 ? qpos0 : qpos1)) v = -1e30f;
                }
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        __syncthreads();
        if (ti + 1 < ti_end) {
            g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, kmax, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_end) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, (ti + 1) * BC, kmax, tid);
            __syncthreads();
        }
    }

    if (is_last) {
        const float il0 = (l0 > 0.f) ? 1.f / l0 : 0.f, il1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
        if (ttok0 < rows) {
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][0] * il0; Out[ob + d + 1] = o[j][1] * il0; }
        }
        if (ttok1 < rows) {
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); Out[ob + d] = o[j][2] * il1; Out[ob + d + 1] = o[j][3] * il1; }
        }
    } else {
        if (ttok0 < rows) {
            const size_t ob = ((size_t)ttok0 * nq + hed0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); __stcs(&Out[ob + d], o[j][0]); __stcs(&Out[ob + d + 1], o[j][1]); }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = ((size_t)ttok0 * nq + hed0) * 2;
                lse_buf[li + 0] = m0; lse_buf[li + 1] = l0;
            }
        }
        if (ttok1 < rows) {
            const size_t ob = ((size_t)ttok1 * nq + hed1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); __stcs(&Out[ob + d], o[j][2]); __stcs(&Out[ob + d + 1], o[j][3]); }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = ((size_t)ttok1 * nq + hed1) * 2;
                lse_buf[li + 0] = m1; lse_buf[li + 1] = l1;
            }
        }
    }
}

// 2a. Blackwell TC Split-KV Sliding Decode/Verify for HD=256 with Lossless BF12 KV!
// Grid: (ceil(rows / tile_rows), nkv, n_splits), block: 192 (6 warps = 96 Q-rows/CTA), smem: 32768 B.
extern "C" __global__ void __launch_bounds__(192, 1) g4_attn_dec_tc_bf12_hd256(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V, const uint8_t* __restrict__ V_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int tile_rows, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 256, BC = 32, NT = 192;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 16 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 12 KiB
    uint8_t* BaseBuf = RawBuf + BC * 384;                             // 32 B

    const int g = nq / nkv;
    const int kvh = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int t0 = (int)blockIdx.x * tile_rows;
    if (t0 >= rows) return;
    const int t_end = min(t0 + tile_rows, rows);
    const int lane0 = row_lane[t0];
    int u_min = 0x7FFFFFFF, u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        const int rm = (sliding_window > 0 && rp + 1 > sliding_window) ? (rp + 1 - sliding_window) : 0;
        if (rm < u_min) u_min = rm;
        if (rp > u_max) u_max = rp;
    }

    const int n_active = (t_end - t0) * g;
    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const bool act0 = (rr0 < n_active && ttok0 < t_end);
    const bool act1 = (rr1 < n_active && ttok1 < t_end);

    const int n_tiles_tot = (u_max >= u_min) ? ((u_max - u_min) / BC + 1) : 0;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        if (act0) {
            const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD, qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = row_pos[ctok0], qpos1 = row_pos[ctok1];
    const int qmin0 = (sliding_window > 0 && qpos0 + 1 > sliding_window) ? (qpos0 + 1 - sliding_window) : 0;
    const int qmin1 = (sliding_window > 0 && qpos1 + 1 > sliding_window) ? (qpos1 + 1 - sliding_window) : 0;

    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane0 * kv_cap * (size_t)nkv;

    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, u_min + ti_lo * BC, u_max, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, u_min + ti_lo * BC, u_max, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = u_min + ti * BC;
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, s0, u_max, tid);

        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            const int doff = 16 * ks + 2 * (lane & 3);
            const unsigned qf[4] = {
                g4_cvt2_bf16(__ldg(&Q[qb0 + doff]),     __ldg(&Q[qb0 + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb1 + doff]),     __ldg(&Q[qb1 + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb0 + doff + 8]), __ldg(&Q[qb0 + doff + 9])),
                g4_cvt2_bf16(__ldg(&Q[qb1 + doff + 8]), __ldg(&Q[qb1 + doff + 9])),
            };
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf, ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf, bb);
            }
        }
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                if (key > (e < 2 ? qpos0 : qpos1) || key < (e < 2 ? qmin0 : qmin1)) v = -1e30f;
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, u_max, tid);
        __syncthreads();
        if (ti + 1 < ti_hi) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, sliding_window, u_min + (ti + 1) * BC, u_max, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_hi) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, u_min + (ti + 1) * BC, u_max, tid);
            __syncthreads();
        }
    }

    if (act0) {
        const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][0]; part_o[ob + d + 1] = o[j][1]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
            part_lse[li + 0] = (l0 > 0.f) ? m0 : -3.402823466e+38f; part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][2]; part_o[ob + d + 1] = o[j][3]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
            part_lse[li + 0] = (l1 > 0.f) ? m1 : -3.402823466e+38f; part_lse[li + 1] = l1;
        }
    }
}

// 2b. Blackwell TC Split-KV Sliding Decode/Verify for HD=256 with FP8 E4M3 KV (smem: 28 KiB!)
extern "C" __global__ void __launch_bounds__(192, 1) g4_attn_dec_tc_fp8_hd256(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V, const float* __restrict__ V_scale,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int sliding_window, int tile_rows, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 256, BC = 32, NT = 192;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 16 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 8 KiB
    float* ScBuf = reinterpret_cast<float*>(RawBuf + BC * HD);        // 128 B

    const int g = nq / nkv;
    const int kvh = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int t0 = (int)blockIdx.x * tile_rows;
    if (t0 >= rows) return;
    const int t_end = min(t0 + tile_rows, rows);
    const int lane0 = row_lane[t0];
    int u_min = 0x7FFFFFFF, u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        const int rm = (sliding_window > 0 && rp + 1 > sliding_window) ? (rp + 1 - sliding_window) : 0;
        if (rm < u_min) u_min = rm;
        if (rp > u_max) u_max = rp;
    }

    const int n_active = (t_end - t0) * g;
    const int rr0 = 16 * warp + (lane >> 2), rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g, ttok1 = t0 + rr1 / g;
    const int hed0 = kvh * g + rr0 % g, hed1 = kvh * g + rr1 % g;
    const bool act0 = (rr0 < n_active && ttok0 < t_end);
    const bool act1 = (rr1 < n_active && ttok1 < t_end);

    const int n_tiles_tot = (u_max >= u_min) ? ((u_max - u_min) / BC + 1) : 0;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        if (act0) {
            const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        if (act1) {
            const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD;
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
            if ((lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
                part_lse[li + 0] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
            }
        }
        return;
    }

    const int ctok0 = min(ttok0, rows - 1), ctok1 = min(ttok1, rows - 1);
    const size_t qb0 = ((size_t)ctok0 * nq + hed0) * HD, qb1 = ((size_t)ctok1 * nq + hed1) * HD;
    const int qpos0 = row_pos[ctok0], qpos1 = row_pos[ctok1];
    const int qmin0 = (sliding_window > 0 && qpos0 + 1 > sliding_window) ? (qpos0 + 1 - sliding_window) : 0;
    const int qmin1 = (sliding_window > 0 && qpos1 + 1 > sliding_window) ? (qpos1 + 1 - sliding_window) : 0;

    float o[HD / 8][4];
    #pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const size_t lane_head_off = (size_t)lane0 * kv_cap * (size_t)nkv;

    g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, u_min + ti_lo * BC, u_max, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, u_min + ti_lo * BC, u_max, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = u_min + ti * BC;
        g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, V, V_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, s0, u_max, tid);
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            const int doff = 16 * ks + 2 * (lane & 3);
            const unsigned qf[4] = {
                g4_cvt2_bf16(__ldg(&Q[qb0 + doff]),     __ldg(&Q[qb0 + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb1 + doff]),     __ldg(&Q[qb1 + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb0 + doff + 8]), __ldg(&Q[qb0 + doff + 9])),
                g4_cvt2_bf16(__ldg(&Q[qb1 + doff + 8]), __ldg(&Q[qb1 + doff + 9])),
            };
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[2 * j2], qf, ba);
                g4_mma_m16n8k16(s[2 * j2 + 1], qf, bb);
            }
        }
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e];
                const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                if (key > (e < 2 ? qpos0 : qpos1) || key < (e < 2 ? qmin0 : qmin1)) v = -1e30f;
                s[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = (s[j][e] > -1e29f) ? __expf(s[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }

        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, s0, u_max, tid);
        __syncthreads();
        if (ti + 1 < ti_hi) {
            g4_cp_fp8_raw<HD, BC, NT>(RawBuf, ScBuf, K, K_scale, lane_head_off, kvh, nkv, kv_cap, sliding_window, u_min + (ti + 1) * BC, u_max, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa[4] = {
                g4_cvt2_bf16(s[2 * ks][0], s[2 * ks][1]), g4_cvt2_bf16(s[2 * ks][2], s[2 * ks][3]),
                g4_cvt2_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]), g4_cvt2_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = 16 * jn + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[2 * jn], pa, ba);
                g4_mma_m16n8k16(o[2 * jn + 1], pa, bb);
            }
        }
        if (ti + 1 < ti_hi) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_fp8_from_raw<HD, BC, NT>(KVsm, RawBuf, ScBuf, u_min + (ti + 1) * BC, u_max, tid);
            __syncthreads();
        }
    }

    if (act0) {
        const size_t ob = (((size_t)sp * rows + ttok0) * nq + hed0) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][0]; part_o[ob + d + 1] = o[j][1]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok0) * nq + hed0) * 2;
            part_lse[li + 0] = (l0 > 0.f) ? m0 : -3.402823466e+38f; part_lse[li + 1] = l0;
        }
    }
    if (act1) {
        const size_t ob = (((size_t)sp * rows + ttok1) * nq + hed1) * HD;
        #pragma unroll
        for (int j = 0; j < HD / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[j][2]; part_o[ob + d + 1] = o[j][3]; }
        if ((lane & 3) == 0) {
            const size_t li = (((size_t)sp * rows + ttok1) * nq + hed1) * 2;
            part_lse[li + 0] = (l1 > 0.f) ? m1 : -3.402823466e+38f; part_lse[li + 1] = l1;
        }
    }
}

// 3. Wide 64-Q-row Global TC Split-KV Decode/Verify for HD=512 (BF12 KV):
//    Processes 2 consecutive 32-Q-row tiles (64 Q-rows = ALL 16 DFlash verify tokens on TP8!)
//    per CTA, reading the multi-GB global KV cache ONCE instead of TWICE (-50% global KV DRAM BW!).
//    Loads Q on-the-fly from L1-resident Q buffer (16 KiB/warp) to keep registers << 255 (0 spills!).
// Grid: (ceil(rows / (64 / max_g)), nkv, n_splits), block: 256, smem: 77824 B.
extern "C" __global__ void __launch_bounds__(256, 1) g4_attn_dec_tc_bf12_hd512_q2(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K, const uint8_t* __restrict__ K_base,
    const uint8_t* __restrict__ V, const uint8_t* __restrict__ V_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_lane,
    const int* __restrict__ q2kv,
    float* __restrict__ part_o,
    float* __restrict__ part_lse,
    int rows, int nq, int nkv, int kv_cap, int n_splits
) {
    G4_PDL_ENTRY();
    constexpr int HD = 512, H4 = 128, BC = 32, NT = 256;
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* KVsm = smem;                                       // 32 KiB
    uint8_t* RawBuf = reinterpret_cast<uint8_t*>(smem + BC * HD);     // 24 KiB
    float* Sx = reinterpret_cast<float*>(RawBuf + BC * 768);          // 12 KiB
    uint8_t* BaseBuf = reinterpret_cast<uint8_t*>(Sx + 3072);         // 32 B

    const int kvh = blockIdx.y, sp = blockIdx.z;
    int q_lo = nq, q_hi = 0;
    for (int q = 0; q < nq; ++q) {
        if (q2kv[q] == kvh) { if (q < q_lo) q_lo = q; q_hi = q + 1; }
    }
    const int g = q_hi - q_lo;
    if (g <= 0) return;
    const int Br_t = 64 / g;
    const int n_x = (rows + Br_t - 1) / Br_t;
    if ((int)blockIdx.x >= n_x) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int quad = warp >> 2, part = warp & 3;
    const int t0 = (int)blockIdx.x * Br_t;
    if (t0 >= rows) return;

    const int t_end = min(t0 + Br_t, rows);
    const int lane0 = row_lane[t0];
    int u_max = -1;
    bool same_lane = true;
    for (int rr = t0; rr < t_end; ++rr) {
        if (row_lane[rr] != lane0) same_lane = false;
        const int rp = row_pos[rr];
        if (rp > u_max) u_max = rp;
    }

    const int n_active = (t_end - t0) * g;
    const int total = u_max + 1;
    const int n_tiles_tot = (total + BC - 1) / BC;
    const int tiles_per_sp = (n_tiles_tot + n_splits - 1) / n_splits;
    const int ti_lo = sp * tiles_per_sp;
    const int ti_hi = min(n_tiles_tot, ti_lo + tiles_per_sp);

    if (!same_lane || ti_lo >= ti_hi) {
        #pragma unroll
        for (int qs = 0; qs < 2; ++qs) {
            const int rr0 = 32 * qs + 16 * quad + (lane >> 2), rr1 = rr0 + 8;
            const int tk0 = t0 + rr0 / g, tk1 = t0 + rr1 / g;
            const int h0 = q_lo + rr0 % g, h1 = q_lo + rr1 % g;
            if (rr0 < n_active && tk0 < t_end && h0 < q_hi) {
                const size_t ob = (((size_t)sp * rows + tk0) * nq + h0) * HD + (size_t)part * H4;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
                if (part == 0 && (lane & 3) == 0) {
                    const size_t li = (((size_t)sp * rows + tk0) * nq + h0) * 2;
                    part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
                }
            }
            if (rr1 < n_active && tk1 < t_end && h1 < q_hi) {
                const size_t ob = (((size_t)sp * rows + tk1) * nq + h1) * HD + (size_t)part * H4;
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = 0.f; part_o[ob + d + 1] = 0.f; }
                if (part == 0 && (lane & 3) == 0) {
                    const size_t li = (((size_t)sp * rows + tk1) * nq + h1) * 2;
                    part_lse[li] = -3.402823466e+38f; part_lse[li + 1] = 0.f;
                }
            }
        }
        return;
    }

    int qpos0[2], qpos1[2];
    int qb0[2], qb1[2];
    #pragma unroll
    for (int qs = 0; qs < 2; ++qs) {
        const int rr0 = 32 * qs + 16 * quad + (lane >> 2), rr1 = rr0 + 8;
        const int ct0 = (rr0 < n_active) ? min(t0 + rr0 / g, rows - 1) : (rows - 1);
        const int ct1 = (rr1 < n_active) ? min(t0 + rr1 / g, rows - 1) : (rows - 1);
        const int h0 = (rr0 < n_active) ? (q_lo + rr0 % g) : q_lo;
        const int h1 = (rr1 < n_active) ? (q_lo + rr1 % g) : q_lo;
        qb0[qs] = (ct0 * nq + h0) * HD + part * H4;
        qb1[qs] = (ct1 * nq + h1) * HD + part * H4;
        qpos0[qs] = row_pos[ct0];
        qpos1[qs] = row_pos[ct1];
    }

    float o[2][H4 / 8][4];
    float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f};
    float l0[2] = {0.f, 0.f}, l1[2] = {0.f, 0.f};
    #pragma unroll
    for (int qs = 0; qs < 2; ++qs)
        #pragma unroll
        for (int j = 0; j < H4 / 8; ++j) o[qs][j][0] = o[qs][j][1] = o[qs][j][2] = o[qs][j][3] = 0.f;

    const size_t lane_head_off = (size_t)lane0 * kv_cap * (size_t)nkv;
    g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, ti_lo * BC, u_max, tid);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, ti_lo * BC, u_max, tid);
    __syncthreads();

    for (int ti = ti_lo; ti < ti_hi; ++ti) {
        const int s0 = ti * BC;
        g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, V, V_base, lane_head_off, kvh, nkv, kv_cap, 0, s0, u_max, tid);

        float s[2][4][4];
        #pragma unroll
        for (int qs = 0; qs < 2; ++qs)
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[qs][j][0] = s[qs][j][1] = s[qs][j][2] = s[qs][j][3] = 0.f;

        #pragma unroll 1
        for (int ks = 0; ks < H4 / 16; ++ks) {
            const int dbase = part * H4 + 16 * ks;
            const int doff = 16 * ks + 2 * (lane & 3);
            unsigned qf0[4] = {
                g4_cvt2_bf16(__ldg(&Q[qb0[0] + doff]),     __ldg(&Q[qb0[0] + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb1[0] + doff]),     __ldg(&Q[qb1[0] + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb0[0] + doff + 8]), __ldg(&Q[qb0[0] + doff + 9])),
                g4_cvt2_bf16(__ldg(&Q[qb1[0] + doff + 8]), __ldg(&Q[qb1[0] + doff + 9])),
            };
            unsigned qf1[4] = {
                g4_cvt2_bf16(__ldg(&Q[qb0[1] + doff]),     __ldg(&Q[qb0[1] + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb1[1] + doff]),     __ldg(&Q[qb1[1] + doff + 1])),
                g4_cvt2_bf16(__ldg(&Q[qb0[1] + doff + 8]), __ldg(&Q[qb0[1] + doff + 9])),
                g4_cvt2_bf16(__ldg(&Q[qb1[1] + doff + 8]), __ldg(&Q[qb1[1] + doff + 9])),
            };
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = dbase + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = dbase; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(s[0][2 * j2],     qf0, ba);
                g4_mma_m16n8k16(s[0][2 * j2 + 1], qf0, bb);
                g4_mma_m16n8k16(s[1][2 * j2],     qf1, ba);
                g4_mma_m16n8k16(s[1][2 * j2 + 1], qf1, bb);
            }
        }

        // Reduce both Q-subtiles through Sx sequentially (reuses the same 12 KiB Sx buffer!)
        float* my_sx = Sx + quad * 1536;
        #pragma unroll
        for (int qs = 0; qs < 2; ++qs) {
            if (part > 0) {
                float* dst_sx = my_sx + (part - 1) * 512;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                    dst_sx[r0 * 32 + c0] = s[qs][j][0]; dst_sx[r0 * 32 + c0 + 1] = s[qs][j][1];
                    dst_sx[r1 * 32 + c0] = s[qs][j][2]; dst_sx[r1 * 32 + c0 + 1] = s[qs][j][3];
                }
            }
            __syncthreads();
            if (part == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                    const int i00 = r0 * 32 + c0, i01 = i00 + 1, i10 = r1 * 32 + c0, i11 = i10 + 1;
                    s[qs][j][0] = (s[qs][j][0] + my_sx[i00]) + (my_sx[512 + i00] + my_sx[1024 + i00]);
                    s[qs][j][1] = (s[qs][j][1] + my_sx[i01]) + (my_sx[512 + i01] + my_sx[1024 + i01]);
                    s[qs][j][2] = (s[qs][j][2] + my_sx[i10]) + (my_sx[512 + i10] + my_sx[1024 + i10]);
                    s[qs][j][3] = (s[qs][j][3] + my_sx[i11]) + (my_sx[512 + i11] + my_sx[1024 + i11]);
                    my_sx[i00] = s[qs][j][0]; my_sx[i01] = s[qs][j][1]; my_sx[i10] = s[qs][j][2]; my_sx[i11] = s[qs][j][3];
                }
            }
            if (qs == 1) asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (part > 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r0 = lane >> 2, r1 = r0 + 8, c0 = 8 * j + 2 * (lane & 3);
                    s[qs][j][0] = my_sx[r0 * 32 + c0]; s[qs][j][1] = my_sx[r0 * 32 + c0 + 1];
                    s[qs][j][2] = my_sx[r1 * 32 + c0]; s[qs][j][3] = my_sx[r1 * 32 + c0 + 1];
                }
            }
            if (qs == 0) __syncthreads();
        }

        g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, s0, u_max, tid);
        const bool masked_tile = (s0 + BC > row_pos[t0]);
        #pragma unroll
        for (int qs = 0; qs < 2; ++qs) {
            float mx0 = -1e30f, mx1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = s[qs][j][e];
                    if (masked_tile) {
                        const int key = s0 + 8 * j + 2 * (lane & 3) + (e & 1);
                        if (key > (e < 2 ? qpos0[qs] : qpos1[qs])) v = -1e30f;
                    }
                    s[qs][j][e] = v;
                    if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
            const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
            const float mn0 = fmaxf(m0[qs], mx0), mn1 = fmaxf(m1[qs], mx1);
            const float al0 = (any0 && m0[qs] > -1e29f) ? __expf(m0[qs] - mn0) : (any0 ? 0.f : 1.f);
            const float al1 = (any1 && m1[qs] > -1e29f) ? __expf(m1[qs] - mn1) : (any1 ? 0.f : 1.f);
            float su0 = 0.f, su1 = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float p = (s[qs][j][e] > -1e29f) ? __expf(s[qs][j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                    s[qs][j][e] = p;
                    if (e < 2) su0 += p; else su1 += p;
                }
            }
            su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
            su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
            l0[qs] = l0[qs] * al0 + su0; m0[qs] = mn0;
            l1[qs] = l1[qs] * al1 + su1; m1[qs] = mn1;
            if (al0 != 1.0f) {
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) { o[qs][j][0] *= al0; o[qs][j][1] *= al0; }
            }
            if (al1 != 1.0f) {
                #pragma unroll
                for (int j = 0; j < H4 / 8; ++j) { o[qs][j][2] *= al1; o[qs][j][3] *= al1; }
            }
        }
        __syncthreads();
        if (ti + 1 < ti_hi) {
            g4_cp_bf12_raw<HD, BC, NT>(RawBuf, BaseBuf, K, K_base, lane_head_off, kvh, nkv, kv_cap, 0, (ti + 1) * BC, u_max, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const unsigned pa0[4] = {
                g4_cvt2_bf16(s[0][2 * ks][0], s[0][2 * ks][1]), g4_cvt2_bf16(s[0][2 * ks][2], s[0][2 * ks][3]),
                g4_cvt2_bf16(s[0][2 * ks + 1][0], s[0][2 * ks + 1][1]), g4_cvt2_bf16(s[0][2 * ks + 1][2], s[0][2 * ks + 1][3]),
            };
            const unsigned pa1[4] = {
                g4_cvt2_bf16(s[1][2 * ks][0], s[1][2 * ks][1]), g4_cvt2_bf16(s[1][2 * ks][2], s[1][2 * ks][3]),
                g4_cvt2_bf16(s[1][2 * ks + 1][0], s[1][2 * ks + 1][1]), g4_cvt2_bf16(s[1][2 * ks + 1][2], s[1][2 * ks + 1][3]),
            };
            #pragma unroll
            for (int jn = 0; jn < H4 / 16; ++jn) {
                const int dbase = part * H4 + 16 * jn;
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * ks + lane;          ldim = dbase; }
                else if (lane < 16) { lkey = 16 * ks + 8 + lane - 8;  ldim = dbase; }
                else if (lane < 24) { lkey = 16 * ks + lane - 16;     ldim = dbase + 8; }
                else                { lkey = 16 * ks + 8 + lane - 24; ldim = dbase + 8; }
                const int chunk = ldim >> 3, cs = (chunk & 56) | ((chunk & 7) ^ (lkey & 7));
                unsigned r0, r1, r2, r3;
                g4_ldm_x4_trans(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(KVsm + lkey * HD + (cs << 3)));
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                g4_mma_m16n8k16(o[0][2 * jn],     pa0, ba);
                g4_mma_m16n8k16(o[0][2 * jn + 1], pa0, bb);
                g4_mma_m16n8k16(o[1][2 * jn],     pa1, ba);
                g4_mma_m16n8k16(o[1][2 * jn + 1], pa1, bb);
            }
        }
        if (ti + 1 < ti_hi) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            g4_unpack_bf12_from_raw<HD, BC, NT>(KVsm, RawBuf, BaseBuf, (ti + 1) * BC, u_max, tid);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int qs = 0; qs < 2; ++qs) {
        const int rr0 = 32 * qs + 16 * quad + (lane >> 2), rr1 = rr0 + 8;
        const int tk0 = t0 + rr0 / g, tk1 = t0 + rr1 / g;
        const int h0 = q_lo + rr0 % g, h1 = q_lo + rr1 % g;
        if (rr0 < n_active && tk0 < t_end && h0 < q_hi) {
            const size_t ob = (((size_t)sp * rows + tk0) * nq + h0) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[qs][j][0]; part_o[ob + d + 1] = o[qs][j][1]; }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + tk0) * nq + h0) * 2;
                part_lse[li + 0] = (l0[qs] > 0.f) ? m0[qs] : -3.402823466e+38f; part_lse[li + 1] = l0[qs];
            }
        }
        if (rr1 < n_active && tk1 < t_end && h1 < q_hi) {
            const size_t ob = (((size_t)sp * rows + tk1) * nq + h1) * HD + (size_t)part * H4;
            #pragma unroll
            for (int j = 0; j < H4 / 8; ++j) { const int d = 8 * j + 2 * (lane & 3); part_o[ob + d] = o[qs][j][2]; part_o[ob + d + 1] = o[qs][j][3]; }
            if (part == 0 && (lane & 3) == 0) {
                const size_t li = (((size_t)sp * rows + tk1) * nq + h1) * 2;
                part_lse[li + 0] = (l1[qs] > 0.f) ? m1[qs] : -3.402823466e+38f; part_lse[li + 1] = l1[qs];
            }
        }
    }
}
