// gpu_inkling2/a1_dwarp.cuh — DWarp-v1 optional drafter kernels (band a1, prefix `ink7_*`).
// Host side: src/inkling2/mtp/dwarp.rs. Canonical reference: tools/inkling2/dwarp_model.py + dwarp_cpu.rs.
//
// Strictly opt-in (`--inkling2-dwarp <dir>`); zero interference with stock `a0_mtp.cuh` (`ink6_*`) or DFlash2 (`a5_dflash2.cuh`).
//
// Kernels:
//   ink7_delta13               cross-loop convergence delta RMSNorm_no_w(tap[3] - tap[1])
//   ink7_add_bf16_vec          out_b = bf16(base_b + bf16(add_f))  (f_rnn = f_rnn_base + loop_delta_proj(delta_13))
//   ink7_block_init            unified block input: Cold [MASK]+slot_pos+sD, Carry-Over Edit, Pass-2 Commit (M <= 16)
//   ink7_dconv2_apply          tree-aware DynConv2 (group_size=16, arbitrary parent_idx[M])
//   ink7_qk_rope_16            block Q/K head norm + Neox RoPE + V copy for M <= 16, TP1..TP8, arbitrary pos_blk[M]
//   ink7_dattn_16              split-K block attention for M <= 16, TP1..TP8, BF16/FP8 KV, optional u16 blk_mask[M]
//   ink7_dattn_comb_16         merge split-K partials -> bf16 [M][nq*128]
//   ink7_proj_nv4_dec_ks{1,2,4,8} / ink7_proj_nv4_wide
//                              Phase 2 B32 NVFP4 dense projection GEMM (E2M1 + E4M3 microblock + per-row outer gs)
//   ink7_pivot_cat             build [K, 2*D + 16] bf16 input for pivot_mlp.0
//   ink7_pivot_out             fused bias + SiLU + pivot_mlp.2 dot + bias -> logit & sigmoid prob
//   ink7_rnn_gates_pg          exact BF16 Micro-RNN gate update + build pair_gate input [fin_j || next_state]
//   ink7_apply_pair_gate       z = bf16(latent + bf16(tanh(pg_y + pg_b) * w1[tok[j]]))
//   ink7_copy_top_sub          copy [K, S] from ink2_vp_topk128 [K, 128] (TP1)
//   ink7_pack_top_sub          pack [K, 2*S] into rank slice of all-gather buffer (TP2..8)
//   ink7_merge_top_sub         merge world * S candidates per row -> global top-S (TP2..8)
//   ink7_top_fold_sample_local 1-CTA L1 top-S (64/128) fold + exact lse_q/conf + Gumbel/argmax draw (TP1, FP8 or BF16 fold)
//   ink7_top_fold_owned        1-CTA rank-owned top-S fold into S-float partial buffer (TP2..8, FP8 or BF16 fold)
//   ink7_sub_sample            1-CTA softmax + lse_q/conf + Gumbel/argmax draw over reduced S logits (TP2..8)
//   ink7_accept_sub            exact lossless sequential accept against S-token shortlist (TP1)
//   ink7_accept_sub_pack       vocab-parallel shortlist accept pack (TP2..8)
//   ink7_accept_sub_decide     vocab-parallel shortlist accept decide (TP2..8)
//   ink7_final_part_sub        256-slot SMEM hash-table exact (p - q)+ residual Gumbel draw (TP1 & TP2..8)

// ---------------------------------------------------------------------------------------------------------- loop delta
// Cross-loop convergence delta: RMSNorm_no_weight(bf16(tap[idx_hi] - tap[idx_lo])). grid (1), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_delta13(
        const uint16_t* __restrict__ taps, int D, int ntaps, float eps,
        uint16_t* __restrict__ ob, float* __restrict__ of) {
    INK2_PDL_ENTRY();
    __shared__ float red[8];
    const int idx_lo = ntaps >= 5 ? 1 : 0;
    const int idx_hi = ntaps >= 5 ? 3 : (ntaps - 1);
    float ss[1] = {0.f};
    for (int c = threadIdx.x; c < D; c += 256) {
        const float d = ika_b2f(ika_f2b(ika_b2f(taps[(size_t)idx_hi * D + c]) - ika_b2f(taps[(size_t)idx_lo * D + c])));
        ss[0] = fmaf(d, d, ss[0]);
    }
    ika_bsum<1, 8>(ss, red);
    const float rs = rsqrtf(ss[0] / (float)D + eps);
    for (int c = threadIdx.x; c < D; c += 256) {
        const float d = ika_b2f(ika_f2b(ika_b2f(taps[(size_t)idx_hi * D + c]) - ika_b2f(taps[(size_t)idx_lo * D + c])));
        const float y = d * rs;
        if (ob) ob[c] = ika_f2b(y);
        if (of) of[c] = ika_b2f(ika_f2b(y));
    }
}

// out_b[c] = bf16(base_b[c] + bf16(add_f[c])). grid (ceil(D/256)), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_add_bf16_vec(
        const uint16_t* __restrict__ base_b, const float* __restrict__ add_f,
        uint16_t* __restrict__ out_b, int D) {
    INK2_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c < D) {
        out_b[c] = ika_f2b(ika_b2f(base_b[c]) + ika_b2f(ika_f2b(add_f[c])));
    }
}

// ---------------------------------------------------------------------------------------------------------- block init
// Unified DWarp block input for rows 1..M-1 (row 0 = anchor_emb, already written by ink_embed_norm).
// mode[r]: 0 = Cold [MASK] + slot_pos[depth] + sD,
//          1 = Carry-Over Edit (Cold + sigmoid(edit_gate) * (aux_emb[r] + edit_embed)),
//          2 = Pass-2 Commit (aux_emb[r] + commit_embed + slot_pos[depth]).
// grid (M - 1), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_block_init(
        const float* __restrict__ mask, const float* __restrict__ slot_pos, const float* __restrict__ sD,
        const float* __restrict__ edit_embed, const float* __restrict__ edit_gate, const float* __restrict__ commit_embed,
        const float* __restrict__ aux_emb, const int* __restrict__ depths, const int* __restrict__ mode,
        float* __restrict__ h, int D) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x + 1;
    const int dep = depths[r];
    const int md = mode ? mode[r] : 0;
    const float* spe = slot_pos + (size_t)dep * D;
    float* out = h + (size_t)r * D;
    const float* ae = aux_emb ? (aux_emb + (size_t)r * D) : nullptr;
    for (int c = threadIdx.x; c < D; c += 256) {
        float y;
        if (md == 2 && ae != nullptr) {
            const float a = ika_b2f(ika_f2b(ae[c]));
            y = ika_b2f(ika_f2b(ika_b2f(ika_f2b(a + commit_embed[c])) + spe[c]));
        } else {
            const float hc = ika_b2f(ika_f2b(ika_b2f(ika_f2b(mask[c] + spe[c])) + sD[c]));
            if (md == 1 && ae != nullptr) {
                const float g = ika_b2f(ika_f2b(__frcp_rn(1.0f + expf(-edit_gate[c]))));
                const float a = ika_b2f(ika_f2b(ae[c]));
                const float ae_e = ika_b2f(ika_f2b(a + edit_embed[c]));
                y = ika_b2f(ika_f2b(hc + ika_b2f(ika_f2b(g * ae_e))));
            } else {
                y = hc;
            }
        }
        out[c] = y;
    }
}

// ---------------------------------------------------------------------------------------------------------- DynConv2
// Tree-aware DynConv2: x [M][D] bf16, dk [M][ld_dk] fp32 (from dyn_proj), base_w [2][D] fp32, parent_idx [M] i32.
// grid (ceil(D/256), M), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_dconv2_apply(
        const uint16_t* __restrict__ x, const float* __restrict__ dk, int ld_dk,
        const float* __restrict__ base_w, const int* __restrict__ parent_idx,
        uint16_t* __restrict__ out, int M, int D, int ng, int group_size) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= M || c >= D) return;
    const int g = c / group_size;
    const int p = parent_idx[r];
    const float dk0 = ika_b2f(ika_f2b(dk[(size_t)r * ld_dk + g]));
    const float dk1 = ika_b2f(ika_f2b(dk[(size_t)r * ld_dk + ng + g]));
    const float k0 = ika_b2f(ika_f2b(base_w[c] + dk0));
    const float k1 = ika_b2f(ika_f2b(base_w[D + c] + dk1));
    const float xr = ika_b2f(x[(size_t)r * D + c]);
    const float xp = p >= 0 ? ika_b2f(x[(size_t)p * D + c]) : 0.f;
    const float y = ika_b2f(ika_f2b(k0 * xr)) + ika_b2f(ika_f2b(k1 * xp));
    out[(size_t)r * D + c] = ika_f2b(y);
}

// ---------------------------------------------------------------------------------------------------------- B<=16 attn
// Block Q/K/V norm + Neox RoPE for M <= 16, TP1..TP8, arbitrary pos_blk[r].
// grid (M), block (nkv * 32).
extern "C" __global__ void ink7_qk_rope_16(
        const float* __restrict__ y, int ldy, int nq, int nkv, int gqa,
        const float* __restrict__ qn, const float* __restrict__ kn,
        float* __restrict__ qf, uint16_t* __restrict__ bk, uint16_t* __restrict__ bv,
        const int* __restrict__ pos_blk, float eps, float theta) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w >= nkv) return;
    const int pos = pos_blk[r];
    const int qw = nq * 128, kvw = nkv * 128;
    const float* yr = y + (size_t)r * ldy;
    for (int j = 0; j < gqa; ++j) {
        const int h = w * gqa + j;
        float q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ika_b2f(ika_f2b(yr[h * 128 + lane + 32 * i]));
        ink6_head_norm_rope(q, qn, eps, pos, theta, true);
        #pragma unroll
        for (int i = 0; i < 4; ++i) qf[((size_t)r * nq + h) * 128 + lane + 32 * i] = ika_b2f(ika_f2b(q[i]));
    }
    float k[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) k[i] = ika_b2f(ika_f2b(yr[qw + w * 128 + lane + 32 * i]));
    ink6_head_norm_rope(k, kn, eps, pos, theta, true);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bk[((size_t)r * nkv + w) * 128 + lane + 32 * i] = ika_f2b(k[i]);
        bv[((size_t)r * nkv + w) * 128 + lane + 32 * i] = ika_f2b(yr[qw + kvw + w * 128 + lane + 32 * i]);
    }
}

// Split-K block attention implementation for M <= 16, TP1..TP8, BF16/FP8 KV, optional u16 blk_mask[M].
// Shared by eager `ink7_dattn_16` and CUDA-graphed `ink7_dattn_16_g` (which reads (lo, P, per) from device meta).
// Zero register spills: identical register footprint to ink6_dattn_tp!
__device__ __forceinline__ void ink7_dattn_16_impl(
        const float* __restrict__ qf, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
        unsigned cap_mask, const uint16_t* __restrict__ bk, const uint16_t* __restrict__ bv,
        int M, int nq, int nkv, int gqa, int lo, int P, int per, int bz,
        const uint16_t* __restrict__ blk_mask,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
        const float* __restrict__ ks, const float* __restrict__ vs) {
    __shared__ __align__(16) uint16_t sk[32][128];
    __shared__ __align__(16) uint16_t sv[32][128];
    __shared__ float sp[8][3][32];
    const int nsub = gqa / 3;
    const int kvh = blockIdx.x / nsub, qhalf = blockIdx.x % nsub;
    const int s = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = bz * 8 + w;
    const bool r_live = r < M;
    const int r_safe = r_live ? r : (M - 1);
    const uint16_t bmask = (blk_mask && r_live) ? blk_mask[r] : (uint16_t)0xFFFFu;
    const int kvw = nkv * 128;
    const int nctx = P - lo, ntot = nctx + M;
    const int t0 = s * per, t1 = min(ntot, t0 + per);
    const float sc = 0.08838834764831845f * 1.4426950408889634f;
    float q[3][4];
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            q[j][i] = qf[((size_t)r_safe * nq + kvh * gqa + qhalf * 3 + j) * 128 + lane * 4 + i] * sc;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, lsum[3] = {0.f, 0.f, 0.f};
    float acc[3][4];
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
    for (int tb = t0; tb < t1; tb += 32) {
        const int nk = min(32, t1 - tb);
        __syncthreads();
        for (int e = threadIdx.x; e < 32 * 16; e += 256) {
            const int kk = e >> 4, ch = e & 15;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < nk) {
                const int t = tb + kk;
                if (t < nctx) {
                    const unsigned slot = (unsigned)(lo + t) & cap_mask;
                    const size_t row = (size_t)slot * kvw + kvh * 128;
                    if (ks == nullptr) {
                        kv = *reinterpret_cast<const uint4*>(kc + row + ch * 8);
                        vv = *reinterpret_cast<const uint4*>(vc + row + ch * 8);
                    } else {
                        const uint2 kq = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + row + ch * 8);
                        const uint2 vq = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + row + ch * 8);
                        const float ksc = ks[(size_t)slot * nkv + kvh], vsc = vs[(size_t)slot * nkv + kvh];
                        auto dq4 = [](uint32_t q4, float scf) -> uint2 {
                            const uint32_t h0 = ika_e4m3x2_to_f16x2((uint16_t)(q4 & 0xFFFFu));
                            const uint32_t h1 = ika_e4m3x2_to_f16x2((uint16_t)(q4 >> 16));
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                            return make_uint2((uint32_t)ika_f2b(f0.x * scf) | ((uint32_t)ika_f2b(f0.y * scf) << 16),
                                              (uint32_t)ika_f2b(f1.x * scf) | ((uint32_t)ika_f2b(f1.y * scf) << 16));
                        };
                        const uint2 ka = dq4(kq.x, ksc), kb_ = dq4(kq.y, ksc);
                        const uint2 va = dq4(vq.x, vsc), vb = dq4(vq.y, vsc);
                        kv = make_uint4(ka.x, ka.y, kb_.x, kb_.y);
                        vv = make_uint4(va.x, va.y, vb.x, vb.y);
                    }
                } else {
                    const size_t row = ((size_t)(t - nctx) * nkv + kvh) * 128;
                    kv = *reinterpret_cast<const uint4*>(bk + row + ch * 8);
                    vv = *reinterpret_cast<const uint4*>(bv + row + ch * 8);
                }
            }
            *reinterpret_cast<uint4*>(&sk[kk][ch * 8]) = kv;
            *reinterpret_cast<uint4*>(&sv[kk][ch * 8]) = vv;
        }
        __syncthreads();
        float d[3][32];
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const uint2 kr = *reinterpret_cast<const uint2*>(&sk[kk][lane * 4]);
            const float k0 = ika_b2f(kr.x & 0xffff), k1 = ika_b2f(kr.x >> 16), k2 = ika_b2f(kr.y & 0xffff), k3 = ika_b2f(kr.y >> 16);
            #pragma unroll
            for (int j = 0; j < 3; ++j) d[j][kk] = fmaf(q[j][0], k0, fmaf(q[j][1], k1, fmaf(q[j][2], k2, q[j][3] * k3)));
        }
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            #pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const bool up = (lane & o) != 0;
                #pragma unroll
                for (int kk = 0; kk < o; ++kk) {
                    const float send = up ? d[j][kk] : d[j][kk + o];
                    const float keep = up ? d[j][kk + o] : d[j][kk];
                    d[j][kk] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                }
            }
        }
        const int tk = tb + lane;
        const bool vis = (lane < nk) && (tk < nctx || ((bmask >> (tk - nctx)) & 1u) != 0u);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float sv_ = vis ? d[j][0] : -INFINITY;
            const float mt = ika_wmax(sv_);
            const float mn = fmaxf(m[j], mt);
            const float p = (vis && mn > -INFINITY) ? exp2f(sv_ - mn) : 0.f;
            const float corr = (m[j] > -INFINITY) ? exp2f(m[j] - mn) : 0.f;
            lsum[j] = lsum[j] * corr + ika_wsum(p);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= corr;
            m[j] = mn;
            sp[w][j][lane] = p;
        }
        __syncwarp();
        for (int kk = 0; kk < nk; ++kk) {
            const uint2 vr = *reinterpret_cast<const uint2*>(&sv[kk][lane * 4]);
            const float v0 = ika_b2f(vr.x & 0xffff), v1 = ika_b2f(vr.x >> 16), v2 = ika_b2f(vr.y & 0xffff), v3 = ika_b2f(vr.y >> 16);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float p = sp[w][j][kk];
                acc[j][0] = fmaf(p, v0, acc[j][0]); acc[j][1] = fmaf(p, v1, acc[j][1]);
                acc[j][2] = fmaf(p, v2, acc[j][2]); acc[j][3] = fmaf(p, v3, acc[j][3]);
            }
        }
        __syncwarp();
    }
    if (!r_live) return;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int h = kvh * gqa + qhalf * 3 + j;
        const size_t qi = ((size_t)s * M + r) * nq + h;
        if (lane == 0) { pm[qi] = m[j]; pl[qi] = lsum[j]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) pacc[qi * 128 + lane * 4 + i] = acc[j][i];
    }
}

extern "C" __global__ __launch_bounds__(256) void ink7_dattn_16(
        const float* __restrict__ qf, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
        unsigned cap_mask, const uint16_t* __restrict__ bk, const uint16_t* __restrict__ bv,
        int M, int nq, int nkv, int gqa, int lo, int P, int per,
        const uint16_t* __restrict__ blk_mask,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
        const float* __restrict__ ks, const float* __restrict__ vs) {
    INK2_PDL_ENTRY();
    ink7_dattn_16_impl(qf, kc, vc, cap_mask, bk, bv, M, nq, nkv, gqa, lo, P, per, (int)blockIdx.z, blk_mask, pm, pl, pacc, ks, vs);
}

// CUDA-graphable twin: reads (lo, per, P) from device int32 array `attn_meta` ([lo_0, per_0, ..., lo_7, per_7, P]).
extern "C" __global__ __launch_bounds__(256) void ink7_dattn_16_g(
        const float* __restrict__ qf, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
        unsigned cap_mask, const uint16_t* __restrict__ bk, const uint16_t* __restrict__ bv,
        int M, int nq, int nkv, int gqa, const int* __restrict__ attn_meta, int layer_idx,
        const uint16_t* __restrict__ blk_mask,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
        const float* __restrict__ ks, const float* __restrict__ vs) {
    INK2_PDL_ENTRY();
    const int lo = attn_meta[layer_idx * 2];
    const int per = attn_meta[layer_idx * 2 + 1];
    const int P = attn_meta[16];
    ink7_dattn_16_impl(qf, kc, vc, cap_mask, bk, bv, M, nq, nkv, gqa, lo, P, per, (int)blockIdx.z, blk_mask, pm, pl, pacc, ks, vs);
}

// Merge S splits -> bf16 [M][nq * 128]. grid (nq, M), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_dattn_comb_16(
        const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
        int M, int nq, int S, uint16_t* __restrict__ out) {
    INK2_PDL_ENTRY();
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float Mv = -INFINITY;
    for (int s = 0; s < S; ++s) Mv = fmaxf(Mv, pm[((size_t)s * M + r) * nq + h]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const size_t qi = ((size_t)s * M + r) * nq + h;
        const float mm = pm[qi];
        if (mm == -INFINITY) continue;
        const float c = exp2f(mm - Mv);
        L = fmaf(pl[qi], c, L);
        a = fmaf(pacc[qi * 128 + d], c, a);
    }
    out[(size_t)r * nq * 128 + h * 128 + d] = ika_f2b(a / L);
}

// ---------------------------------------------------------------------------------------------------------- Phase 2 NVFP4 dense GEMM
// B32 NVFP4 packed dense projection weight:
//   W:  uint2[ntiles * G * 32]  (per 16-row tile, 32-k group, lane 0..31: .x = 8 E2M1 nibbles for h=0, .y = 8 E2M1 nibbles for h=1)
//   S:  uint16_t[ntiles * G * 16] (per tile, group, gid=0..7, mb=0..1: lo byte = E4M3 scale h=0, hi byte = E4M3 scale h=1)
//   GS: float[ntiles * 16]      (per-row outer scale amax_seg / den_seg; supports fused segments like [q|k|v], [gate|up]!)
// Total storage = 0.5625 B/elem (3.55x smaller than BF16, 1.78x smaller than FP8!).
__device__ __forceinline__ uint4 ink7_nv4_deq8_to_bf16(uint32_t nib8, uint32_t f_e4m3) {
    uint32_t h[4];
    ik2m_e2m1x8(nib8, h);
    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p = ik2m_hmul2(h[i], f_e4m3);
        const float2 ff = __half22float2(*reinterpret_cast<const __half2*>(&p));
        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(ff.x, ff.y);
        o[i] = *reinterpret_cast<const uint32_t*>(&bf2);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

template <int KS>
__device__ __forceinline__ void ink7_proj_nv4_dec_body(
        const uint2* __restrict__ W, const uint16_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ X0, const uint16_t* __restrict__ X1, const uint16_t* __restrict__ X2,
        int t1, int t2, float* __restrict__ Y, int ldy, int M, int K, int ntiles) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const bool live = tile < ntiles;
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;
    if (live) {
        const uint16_t* X = ika_seg_x(X0, X1, X2, tile, t1, t2);
        const int G = K >> 5, gs = G / KS;
        const int g0 = ks * gs, g1 = g0 + gs;
        const int ta = min(gid, M - 1), tb = min(gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint2* wt = W + (size_t)tile * G * 32 + lane;
        const uint16_t* st = S + (size_t)tile * G * 16 + gid * 2 + (tig >> 1);
        for (int g = g0; g < g1; ++g) {
            const uint2 nib = ika_ldw2(wt + (size_t)g * 32);
            const uint16_t s16 = __ldg(st + (size_t)g * 16);
            const uint32_t f0 = ik2m_e4m3_bcast(s16 & 0xFFu);
            const uint32_t f1 = ik2m_e4m3_bcast(s16 >> 8);
            const uint4 b0 = ink7_nv4_deq8_to_bf16(nib.x, f0);
            const uint4 b1 = ink7_nv4_deq8_to_bf16(nib.y, f1);
            const uint4 a = ika_lda4(xa + g * 32), b = ika_lda4(xb + g * 32);
            ika_bf_group(acc[0], a, b, b0);
            ika_bf_group(acc[1], a, b, b1);
        }
    }
    if (KS > 1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = red[warp][lane][h * 4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) s += red[warp + j][lane][h * 4 + r];
                acc[h][r] = s;
            }
    }
    if (!live) return;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + 8 * h + 2 * tig;
        const float2 g2 = *reinterpret_cast<const float2*>(&GS[n]);
        if (gid < M) *reinterpret_cast<float2*>(&Y[(size_t)gid * ldy + n]) = make_float2(acc[h][0] * g2.x, acc[h][1] * g2.y);
        if (gid + 8 < M) *reinterpret_cast<float2*>(&Y[(size_t)(gid + 8) * ldy + n]) = make_float2(acc[h][2] * g2.x, acc[h][3] * g2.y);
    }
}

#define INK7_PROJ_NV4_DEC(KS)                                                                                           \
extern "C" __global__ __launch_bounds__(256) void ink7_proj_nv4_dec_ks##KS(                                             \
        const uint2* __restrict__ W, const uint16_t* __restrict__ S, const float* __restrict__ GS,                      \
        const uint16_t* __restrict__ X0, const uint16_t* __restrict__ X1, const uint16_t* __restrict__ X2,              \
        int t1, int t2, float* __restrict__ Y, int ldy, int M, int K, int ntiles) {                                     \
    INK2_PDL_ENTRY();                                                                                                   \
    ink7_proj_nv4_dec_body<KS>(W, S, GS, X0, X1, X2, t1, t2, Y, ldy, M, K, ntiles);                                     \
}
INK7_PROJ_NV4_DEC(1)
INK7_PROJ_NV4_DEC(2)
INK7_PROJ_NV4_DEC(4)
INK7_PROJ_NV4_DEC(8)

// Wide prefill NVFP4 projection (any M > 16, e.g. prompt ctx_kv commit chunks). grid (ceil(T/8), ceil(M/32)), block 256.
extern "C" __global__ __launch_bounds__(256) void ink7_proj_nv4_wide(
        const uint2* __restrict__ W, const uint16_t* __restrict__ S, const float* __restrict__ GS,
        const uint16_t* __restrict__ X0, const uint16_t* __restrict__ X1, const uint16_t* __restrict__ X2,
        int t1, int t2, float* __restrict__ Y, int ldy, int M, int K, int ntiles) {
    INK2_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 8 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.y * 32;
    if (m0 >= M) return;
    const uint16_t* X = ika_seg_x(X0, X1, X2, tile, t1, t2);
    const int G = K >> 5;
    float acc[2][2][4];
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;
    const uint16_t* xa[2]; const uint16_t* xb[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        xa[q] = X + (size_t)min(m0 + 16 * q + gid, M - 1) * K + 8 * tig;
        xb[q] = X + (size_t)min(m0 + 16 * q + gid + 8, M - 1) * K + 8 * tig;
    }
    const uint2* wt = W + (size_t)tile * G * 32 + lane;
    const uint16_t* st = S + (size_t)tile * G * 16 + gid * 2 + (tig >> 1);
    for (int g = 0; g < G; ++g) {
        const uint2 nib = ika_ldw2(wt + (size_t)g * 32);
        const uint16_t s16 = __ldg(st + (size_t)g * 16);
        const uint4 b0 = ink7_nv4_deq8_to_bf16(nib.x, ik2m_e4m3_bcast(s16 & 0xFFu));
        const uint4 b1 = ink7_nv4_deq8_to_bf16(nib.y, ik2m_e4m3_bcast(s16 >> 8));
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (m0 + 16 * q < M) {
                const uint4 a = ika_lda4(xa[q] + g * 32), b = ika_lda4(xb[q] + g * 32);
                ika_bf_group(acc[q][0], a, b, b0);
                ika_bf_group(acc[q][1], a, b, b1);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + 8 * h + 2 * tig;
        const float2 g2 = *reinterpret_cast<const float2*>(&GS[n]);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int ta = m0 + 16 * q + gid, tb = ta + 8;
            if (ta < M) *reinterpret_cast<float2*>(&Y[(size_t)ta * ldy + n]) = make_float2(acc[q][h][0] * g2.x, acc[q][h][1] * g2.y);
            if (tb < M) *reinterpret_cast<float2*>(&Y[(size_t)tb * ldy + n]) = make_float2(acc[q][h][2] * g2.x, acc[q][h][3] * g2.y);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------- pivot MLP & Markov pair_gate
// Build [K, ld_out] bf16 input for pivot_mlp.0: [finb[j + 1] || delta13b || s16 || 0-pad]. grid (ceil(ld_out/256), K), block 256.
extern "C" __global__ __launch_bounds__(256) void ink7_pivot_cat(
        const uint16_t* __restrict__ finb, const uint16_t* __restrict__ delta13b, const float* __restrict__ s16,
        uint16_t* __restrict__ out, int K, int D, int ld_out) {
    INK2_PDL_ENTRY();
    const int j = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int dim = 2 * D + 16;
    if (j >= K || c >= ld_out) return;
    uint16_t v;
    if (c < D) v = finb[(size_t)(j + 1) * D + c];
    else if (c < 2 * D) v = delta13b[c - D];
    else if (c < dim) v = ika_f2b(s16[c - 2 * D]);
    else v = 0;
    out[(size_t)j * ld_out + c] = v;
}

// Fused pivot_mlp.0 bias + SiLU + pivot_mlp.2 dot (512 -> 1) + bias -> logit & prob. grid (K), block 256.
extern "C" __global__ __launch_bounds__(256) void ink7_pivot_out(
        const float* __restrict__ y0, int ldy0, const float* __restrict__ b0,
        const float* __restrict__ w2, float b2,
        float* __restrict__ out_logits, float* __restrict__ out_probs, int K) {
    INK2_PDL_ENTRY();
    __shared__ float red[8];
    const int j = blockIdx.x;
    if (j >= K) return;
    const float* row = y0 + (size_t)j * ldy0;
    float s[1] = {0.f};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = threadIdx.x + 256 * i;
        const float h = ika_b2f(ika_f2b(row[c] + b0[c]));
        const float a = ika_b2f(ika_f2b(h * __frcp_rn(1.0f + expf(-h))));
        s[0] = fmaf(a, w2[c], s[0]);
    }
    ika_bsum<1, 8>(s, red);
    if (threadIdx.x == 0) {
        const float lg = ika_b2f(ika_f2b(s[0] + b2));
        if (out_logits) out_logits[j] = lg;
        if (out_probs) out_probs[j] = __frcp_rn(1.0f + expf(-lg));
    }
}

// Micro-RNN gate update (exact BF16 rounding) + build pair_gate input [finb_j || next_state] in one launch.
// grid (ceil((D + R)/256)), block (256). Block 0 handles R=256 gates and copies both finb & next_state; other blocks copy finb.
extern "C" __global__ __launch_bounds__(256) void ink7_rnn_gates_pg(
        const float* __restrict__ ry, const float* __restrict__ rb,
        const uint16_t* __restrict__ finb_j,
        uint16_t* __restrict__ state, uint16_t* __restrict__ latent,
        uint16_t* __restrict__ pg_in, int R, int D) {
    INK2_PDL_ENTRY();
    if (blockIdx.x == 0 && threadIdx.x < R) {
        const int c = threadIdx.x;
        const float g_raw = ika_b2f(ika_f2b(ry[c] + rb[c]));
        const float c_raw = ika_b2f(ika_f2b(ry[R + c] + rb[R + c]));
        const float o_raw = ika_b2f(ika_f2b(ry[2 * R + c] + rb[2 * R + c]));
        const float st = ika_b2f(state[c]);
        const float gate = ika_b2f(ika_f2b(__frcp_rn(1.0f + expf(-g_raw))));
        const float kept = ika_b2f(ika_f2b(gate * st));
        const float blend = ika_b2f(ika_f2b(ika_b2f(ika_f2b(1.0f - gate)) * ika_b2f(ika_f2b(tanhf(c_raw)))));
        const uint16_t ns = ika_f2b(kept + blend);
        state[c] = ns;
        latent[c] = ika_f2b(tanhf(o_raw));
        pg_in[D + c] = ns;
    }
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < D) {
        pg_in[idx] = finb_j[idx];
    }
}

// z[c] = bf16(latent[c] + bf16(bf16(tanh(bf16(pg_y[c] + pg_b[c]))) * w1[tok[j]][c])). grid (1), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_apply_pair_gate(
        const uint16_t* __restrict__ latent, const float* __restrict__ pg_y, const float* __restrict__ pg_b,
        const uint16_t* __restrict__ w1, const int* __restrict__ tok, int j,
        uint16_t* __restrict__ z_out, int R) {
    INK2_PDL_ENTRY();
    const int c = threadIdx.x;
    if (c >= R) return;
    const int t = tok[j];
    const float pg = ika_b2f(ika_f2b(tanhf(ika_b2f(ika_f2b(pg_y[c] + pg_b[c])))));
    const float wv = ika_b2f(w1[(size_t)t * R + c]);
    const float lt = ika_b2f(latent[c]);
    z_out[c] = ika_f2b(lt + ika_b2f(ika_f2b(pg * wv)));
}

// ---------------------------------------------------------------------------------------------------------- L1 Top-S shortlist
// Copy [K, S] from ink2_vp_topk128 [K, 128] (TP1). grid (K), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_copy_top_sub(
        const float* __restrict__ tk_val, const uint32_t* __restrict__ tk_id,
        float* __restrict__ sub_base, int* __restrict__ sub_id, int K, int S) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, c = threadIdx.x;
    if (r < K && c < S) {
        sub_base[(size_t)r * S + c] = tk_val[(size_t)r * 128 + c];
        sub_id[(size_t)r * S + c] = (int)tk_id[(size_t)r * 128 + c];
    }
}

// Pack this rank's [K, S] top pairs into gather_buf[(rank * K + r) * (2 * S) + ...] (TP2..8). grid (K), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_pack_top_sub(
        const float* __restrict__ tk_val, const uint32_t* __restrict__ tk_id,
        float* __restrict__ gather_buf, int rank, int K, int S) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, c = threadIdx.x;
    if (r < K && c < S) {
        float* dst = gather_buf + ((size_t)rank * K + r) * (2 * S);
        dst[c] = tk_val[(size_t)r * 128 + c];
        dst[S + c] = __uint_as_float(tk_id[(size_t)r * 128 + c]);
    }
}

// Merge world * S candidates (already sorted desc per rank) into global top-S per row r (TP2..8). grid (K), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_merge_top_sub(
        const float* __restrict__ gather_buf, float* __restrict__ sub_base, int* __restrict__ sub_id,
        int world, int K, int S) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= K) return;
    __shared__ int ptr[8];
    if (threadIdx.x == 0) {
        for (int w = 0; w < 8; ++w) ptr[w] = 0;
        for (int k = 0; k < S; ++k) {
            float best_v = -INFINITY;
            int best_id = 0x7fffffff;
            int best_w = 0;
            for (int w = 0; w < world; ++w) {
                const int p = ptr[w];
                if (p >= S) continue;
                const float* src = gather_buf + ((size_t)w * K + r) * (2 * S);
                const float v = src[p];
                const int id = (int)__float_as_uint(src[S + p]);
                if (v > best_v || (v == best_v && id < best_id)) {
                    best_v = v; best_id = id; best_w = w;
                }
            }
            sub_base[(size_t)r * S + k] = best_v;
            sub_id[(size_t)r * S + k] = best_id;
            ptr[best_w] += 1;
        }
    }
}

// Helper: 1-CTA softmax + lse_q + conf + Gumbel/argmax over s_val[0..S-1] / s_id[0..S-1].
// Uses threads 0..127 (blockDim.x >= 128).
__device__ __forceinline__ void ink7_sub_sample_device(
        const float* s_val, const int* s_id, int S, float it, float itc, unsigned long long seed,
        float* lse_q_out, float* conf_out, int* tok_out) {
    __shared__ float sm_v[128];
    __shared__ double sm_s[128];
    __shared__ float sm_g[128];
    __shared__ int sm_i[128];
    const int tid = threadIdx.x;
    if (tid < 128) {
        sm_v[tid] = (tid < S) ? (s_val[tid] * itc) : -INFINITY;
    }
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (tid < step) sm_v[tid] = fmaxf(sm_v[tid], sm_v[tid + step]);
        __syncthreads();
    }
    const float M = sm_v[0];
    if (tid < 128) {
        sm_s[tid] = (tid < S && M > -INFINITY) ? exp((double)(s_val[tid] * itc - M)) : 0.0;
        if (tid < S) {
            const int gid = s_id[tid];
            float score;
            if (it <= 0.f) {
                score = s_val[tid];
            } else {
                const unsigned long long h = ink3_mix(seed ^ ink3_mix((unsigned long long)(uint32_t)gid));
                const double wv = ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                const double e = -log1p(-wv);
                score = s_val[tid] * it - (float)log(e);
            }
            sm_g[tid] = score;
            sm_i[tid] = gid;
        } else {
            sm_g[tid] = -INFINITY;
            sm_i[tid] = 0x7fffffff;
        }
    }
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (tid < step) {
            sm_s[tid] += sm_s[tid + step];
            const float x = sm_g[tid], y = sm_g[tid + step];
            const int ix = sm_i[tid], iy = sm_i[tid + step];
            if (y > x || (y == x && iy < ix)) { sm_g[tid] = y; sm_i[tid] = iy; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double sum = sm_s[0];
        if (lse_q_out) *lse_q_out = M + (float)log(sum);
        if (conf_out) *conf_out = (float)(1.0 / sum);
        if (tok_out) *tok_out = sm_i[0];
    }
}

// Compute dot(z, fold_row) for 1 warp over R=256 (lane holds 8 elements). Supports FP8 (fw8!=nullptr) OR BF16 (fw16!=nullptr).
__device__ __forceinline__ float ink7_fold_row_dot(
        const uint8_t* fw8, const float* fs, const uint16_t* fw16, int local_id, const float lv[8], int lane) {
    float d;
    if (fw8 != nullptr) {
        const uint2 q = ika_ldw2(fw8 + (size_t)local_id * 256 + lane * 8);
        const uint32_t h0 = ika_e4m3x2_to_f16x2((uint16_t)(q.x & 0xFFFFu));
        const uint32_t h1 = ika_e4m3x2_to_f16x2((uint16_t)(q.x >> 16));
        const uint32_t h2 = ika_e4m3x2_to_f16x2((uint16_t)(q.y & 0xFFFFu));
        const uint32_t h3 = ika_e4m3x2_to_f16x2((uint16_t)(q.y >> 16));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        d = f0.x * lv[0];
        d = fmaf(f0.y, lv[1], d); d = fmaf(f1.x, lv[2], d); d = fmaf(f1.y, lv[3], d);
        d = fmaf(f2.x, lv[4], d); d = fmaf(f2.y, lv[5], d); d = fmaf(f3.x, lv[6], d); d = fmaf(f3.y, lv[7], d);
        d = ika_wsum(d) * fs[local_id];
    } else {
        const uint4 q = ika_ldw4(fw16 + (size_t)local_id * 256 + lane * 8);
        d = ika_b2f(q.x & 0xffff) * lv[0];
        d = fmaf(ika_b2f(q.x >> 16), lv[1], d); d = fmaf(ika_b2f(q.y & 0xffff), lv[2], d); d = fmaf(ika_b2f(q.y >> 16), lv[3], d);
        d = fmaf(ika_b2f(q.z & 0xffff), lv[4], d); d = fmaf(ika_b2f(q.z >> 16), lv[5], d); d = fmaf(ika_b2f(q.w & 0xffff), lv[6], d);
        d = fmaf(ika_b2f(q.w >> 16), lv[7], d);
        d = ika_wsum(d);
    }
    return d;
}

// TP=1 1-CTA L1 Top-S fold + lse_q + conf + sample! grid (1), block (256).
// invt[0] = it (<=0 greedy, else 1/T), invt[1] = itc (1/T or 1.0) — read from device for CUDA-graph capture!
extern "C" __global__ __launch_bounds__(256) void ink7_top_fold_sample_local(
        const uint8_t* __restrict__ fw8, const float* __restrict__ fs, const uint16_t* __restrict__ fw16,
        const float* __restrict__ fb,
        const float* __restrict__ sub_base, const int* __restrict__ sub_id,
        const uint16_t* __restrict__ z,
        float* __restrict__ sub_logit_out,
        int S, float cap, const float* __restrict__ invt, const unsigned long long* __restrict__ seed_ptr,
        float* __restrict__ lse_q_out, float* __restrict__ conf_out, int* __restrict__ tok_out) {
    INK2_PDL_ENTRY();
    __shared__ float s_val[128];
    __shared__ int s_id[128];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint4 zr = *reinterpret_cast<const uint4*>(z + lane * 8);
    float lv[8];
    lv[0] = ika_b2f(zr.x & 0xffff); lv[1] = ika_b2f(zr.x >> 16); lv[2] = ika_b2f(zr.y & 0xffff); lv[3] = ika_b2f(zr.y >> 16);
    lv[4] = ika_b2f(zr.z & 0xffff); lv[5] = ika_b2f(zr.z >> 16); lv[6] = ika_b2f(zr.w & 0xffff); lv[7] = ika_b2f(zr.w >> 16);
    for (int idx = w; idx < S; idx += 8) {
        const int gid = sub_id[idx];
        const float d = ink7_fold_row_dot(fw8, fs, fw16, gid, lv, lane);
        if (lane == 0) {
            const float v = tanhf((sub_base[idx] + fb[gid] + d) / cap) * cap;
            s_val[idx] = v;
            s_id[idx] = gid;
            sub_logit_out[idx] = v;
        }
    }
    __syncthreads();
    ink7_sub_sample_device(s_val, s_id, S, invt[0], invt[1], *seed_ptr, lse_q_out, conf_out, tok_out);
}

// TP=2..8 rank-owned Top-S fold: writes softcapped logit for candidates in [voff, voff+vn), else 0.0f.
// Follow with S-float tp.x.all_reduce(sub_part, S) + ink7_sub_sample! grid (1), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_top_fold_owned(
        const uint8_t* __restrict__ fw8, const float* __restrict__ fs, const uint16_t* __restrict__ fw16,
        const float* __restrict__ fb,
        const float* __restrict__ sub_base, const int* __restrict__ sub_id,
        const uint16_t* __restrict__ z,
        float* __restrict__ sub_part_out,
        int S, int voff, int vn, float cap) {
    INK2_PDL_ENTRY();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint4 zr = *reinterpret_cast<const uint4*>(z + lane * 8);
    float lv[8];
    lv[0] = ika_b2f(zr.x & 0xffff); lv[1] = ika_b2f(zr.x >> 16); lv[2] = ika_b2f(zr.y & 0xffff); lv[3] = ika_b2f(zr.y >> 16);
    lv[4] = ika_b2f(zr.z & 0xffff); lv[5] = ika_b2f(zr.z >> 16); lv[6] = ika_b2f(zr.w & 0xffff); lv[7] = ika_b2f(zr.w >> 16);
    for (int idx = w; idx < S; idx += 8) {
        const int gid = sub_id[idx];
        const int loc = gid - voff;
        if (loc >= 0 && loc < vn) {
            const float d = ink7_fold_row_dot(fw8, fs, fw16, loc, lv, lane);
            if (lane == 0) {
                sub_part_out[idx] = tanhf((sub_base[idx] + fb[loc] + d) / cap) * cap;
            }
        } else if (lane == 0) {
            sub_part_out[idx] = 0.f;
        }
    }
}

// TP=2..8 post-reduce 1-CTA copy + lse_q + conf + sample. grid (1), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_sub_sample(
        const float* __restrict__ sub_reduced, const int* __restrict__ sub_id,
        float* __restrict__ sub_logit_out, int S, const float* __restrict__ invt,
        const unsigned long long* __restrict__ seed_ptr,
        float* __restrict__ lse_q_out, float* __restrict__ conf_out, int* __restrict__ tok_out) {
    INK2_PDL_ENTRY();
    __shared__ float s_val[128];
    __shared__ int s_id[128];
    const int tid = threadIdx.x;
    if (tid < S) {
        const float v = sub_reduced[tid];
        s_val[tid] = v;
        s_id[tid] = sub_id[tid];
        sub_logit_out[tid] = v;
    }
    __syncthreads();
    ink7_sub_sample_device(s_val, s_id, S, invt[0], invt[1], *seed_ptr, lse_q_out, conf_out, tok_out);
}

// ---------------------------------------------------------------------------------------------------------- Lossless shortlist accept
// TP=1 sequential exact accept against S-token shortlist (greedy or sampled). grid (1), block (32).
extern "C" __global__ __launch_bounds__(32) void ink7_accept_sub(
        const int* __restrict__ tok, int c, const int* __restrict__ tgt,
        const float* __restrict__ tl, int ldl,
        const float* __restrict__ sub_logit, const int* __restrict__ sub_id, int S,
        const float* __restrict__ lse_p, const float* __restrict__ lse_q,
        float it, unsigned long long seed, int* __restrict__ res) {
    INK2_PDL_ENTRY();
    if (threadIdx.x || blockIdx.x) return;
    int a = 0;
    for (int j = 0; j < c; ++j) {
        const int d = tok[j + 1];
        bool ok;
        if (it <= 0.f) {
            ok = (d == tgt[j]);
        } else {
            float dl_d = -INFINITY;
            const int* ids = sub_id + (size_t)j * S;
            const float* lgs = sub_logit + (size_t)j * S;
            for (int s = 0; s < S; ++s) {
                if (ids[s] == d) { dl_d = lgs[s]; break; }
            }
            if (!isfinite(dl_d)) { ok = false; }
            else {
                const double lp = (double)(tl[(size_t)j * ldl + d] * it) - (double)lse_p[j];
                const double lq = (double)(dl_d * it) - (double)lse_q[j];
                const double u = ink6_u01(seed, (unsigned long long)j);
                ok = log(u) < lp - lq;
            }
        }
        if (!ok) break;
        ++a;
    }
    res[0] = a;
}

// TP=2..8 pack local (rmax, rsum, tl_d_owned, 0) into rec[(j * world + rank) * 4]. grid (c + 1), block (32).
extern "C" __global__ __launch_bounds__(32) void ink7_accept_sub_pack(
        const float* __restrict__ lpm, const float* __restrict__ lps, int G,
        const int* __restrict__ tok, int c,
        const float* __restrict__ tl, int ldl, int voff, int vn,
        float* __restrict__ rec, int rank, int world) {
    INK2_PDL_ENTRY();
    const int j = blockIdx.x;
    if (threadIdx.x != 0) return;
    float M = -INFINITY;
    for (int g = 0; g < G; ++g) M = fmaxf(M, lpm[j * G + g]);
    double S = 0.0;
    for (int g = 0; g < G; ++g) {
        const float m = lpm[j * G + g];
        if (m > -INFINITY) S += (double)lps[j * G + g] * exp((double)(m - M));
    }
    float tl_d = 0.f;
    if (j < c) {
        const int d = tok[j + 1];
        const int loc = d - voff;
        if (loc >= 0 && loc < vn) tl_d = tl[(size_t)j * ldl + loc];
    }
    for (int w = 0; w < world; ++w) {
        float* dst = rec + ((size_t)j * world + w) * 4;
        if (w == rank) { dst[0] = M; dst[1] = (float)S; dst[2] = tl_d; dst[3] = 0.f; }
        else { dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f; }
    }
}

// TP=2..8 decide exact shortlist accept from reduced rec[(j * world + w) * 4]. grid (1), block (32).
extern "C" __global__ __launch_bounds__(32) void ink7_accept_sub_decide(
        const float* __restrict__ rec, int world, int c,
        const int* __restrict__ tok,
        const float* __restrict__ sub_logit, const int* __restrict__ sub_id, int S,
        const float* __restrict__ lse_q, float* __restrict__ lse_p,
        float it, unsigned long long seed, int* __restrict__ res) {
    INK2_PDL_ENTRY();
    if (threadIdx.x != 0) return;
    for (int j = 0; j <= c; ++j) {
        float M = -INFINITY;
        for (int w = 0; w < world; ++w) M = fmaxf(M, rec[((size_t)j * world + w) * 4 + 0]);
        double sum = 0.0;
        for (int w = 0; w < world; ++w) {
            const float m = rec[((size_t)j * world + w) * 4 + 0];
            const float s = rec[((size_t)j * world + w) * 4 + 1];
            if (s > 0.f) sum += (double)s * exp((double)(m - M));
        }
        lse_p[j] = M + (float)log(sum);
    }
    int a = 0;
    for (int j = 0; j < c; ++j) {
        float tl_d = 0.f;
        for (int w = 0; w < world; ++w) tl_d += rec[((size_t)j * world + w) * 4 + 2];
        const int d = tok[j + 1];
        float dl_d = -INFINITY;
        const int* ids = sub_id + (size_t)j * S;
        const float* lgs = sub_logit + (size_t)j * S;
        for (int s = 0; s < S; ++s) {
            if (ids[s] == d) { dl_d = lgs[s]; break; }
        }
        if (!isfinite(dl_d)) break;
        const double lp = (double)(tl_d * it) - (double)lse_p[j];
        const double lq = (double)(dl_d * it) - (double)lse_q[j];
        const double u = ink6_u01(seed, (unsigned long long)j);
        if (!(log(u) < lp - lq)) break;
        ++a;
    }
    res[0] = a;
}

// Residual draw from (p_a - q_a)+ (a < c) or p_c (a == c) where q_a is supported ONLY on sub_id[a, 0..S].
// Uses a 256-slot open-addressed shared-memory hash table (load factor <= 0.5, 2 KB SMEM) so every vocab token
// checks q_a(gid) in O(1) (~1.5 SMEM reads) with ZERO full-vocab draft logit reads!
// Works identically for TP=1 (voff=0, n=V) and TP=2..8 (voff=rank.v0, n=rank.vn, returns global gid in pidx).
// grid (G), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_final_part_sub(
        const float* __restrict__ tl, int ldl,
        const float* __restrict__ sub_logit, const int* __restrict__ sub_id, int S,
        int n, int voff,
        const float* __restrict__ lse_p, const float* __restrict__ lse_q,
        float it, const int* __restrict__ res, int c, unsigned long long seed,
        float* __restrict__ pmax, int* __restrict__ pidx) {
    INK2_PDL_ENTRY();
    __shared__ int ht_id[256];
    __shared__ float ht_val[256];
    __shared__ float sv[256];
    __shared__ int si[256];
    const int a = res[0];
    const bool resid = a < c;
    ht_id[threadIdx.x] = -1;
    ht_val[threadIdx.x] = -INFINITY;
    __syncthreads();
    if (resid && threadIdx.x < S) {
        const int gid = sub_id[(size_t)a * S + threadIdx.x];
        const float val = sub_logit[(size_t)a * S + threadIdx.x];
        uint32_t slot = ((uint32_t)gid * 2654435761u) & 255u;
        while (atomicCAS(&ht_id[slot], -1, gid) != -1) {
            slot = (slot + 1u) & 255u;
        }
        ht_val[slot] = val;
    }
    __syncthreads();
    const int G = gridDim.x;
    const int per = (n + G - 1) / G;
    const int i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float* tr = tl + (size_t)a * ldl;
    const float lp0 = lse_p[a], lq0 = resid ? lse_q[a] : 0.f;
    const unsigned long long sd = ink3_mix(seed ^ (unsigned long long)(a + 1) * 0x9e3779b97f4a7c15ULL);
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const int gid = voff + i;
        const float lp = tr[i] * it - lp0;
        float lw = lp;
        if (resid) {
            uint32_t slot = ((uint32_t)gid * 2654435761u) & 255u;
            float dl_i = -INFINITY;
            for (int probe = 0; probe < 256; ++probe) {
                const int k = ht_id[slot];
                if (k == -1) break;
                if (k == gid) { dl_i = ht_val[slot]; break; }
                slot = (slot + 1u) & 255u;
            }
            if (isfinite(dl_i)) {
                const float lq = dl_i * it - lq0;
                if (lp <= lq) continue;
                lw = lp + log1pf(-expf(lq - lp));
            }
        }
        const unsigned long long h = ink3_mix(sd ^ ink3_mix((unsigned long long)(uint32_t)gid));
        const double wv = ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        const double e = -log1p(-wv);
        const float v = lw - (float)log(e);
        if (v > best) { best = v; bi = gid; }
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float x = sv[threadIdx.x], y = sv[threadIdx.x + step];
            const int ix = si[threadIdx.x], iy = si[threadIdx.x + step];
            if (y > x || (y == x && iy < ix)) { sv[threadIdx.x] = y; si[threadIdx.x] = iy; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pmax[blockIdx.x] = sv[0];
        pidx[blockIdx.x] = si[0];
    }
}

// ---------------------------------------------------------------------------------------------------------- Batched multi-lane draft_multi (c > 1)
// Unified block init for `nl` lanes x `B` rows. `aux_emb[l*B + 0]` holds anchor emb; `aux_emb[l*B + 1..B]` holds carry emb.
// grid (B, nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_block_init_batch(
        const float* __restrict__ mask, const float* __restrict__ slot_pos, const float* __restrict__ sD_batch,
        const float* __restrict__ edit_embed, const float* __restrict__ edit_gate,
        const float* __restrict__ aux_emb, const int* __restrict__ mode,
        float* __restrict__ h, int B, int D) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, l = blockIdx.y;
    const int row = l * B + r;
    float* out = h + (size_t)row * D;
    const float* ae = aux_emb + (size_t)row * D;
    if (r == 0) {
        for (int c = threadIdx.x; c < D; c += 256) out[c] = ae[c];
        return;
    }
    const int md = mode[row];
    const float* spe = slot_pos + (size_t)r * D;
    const float* sD = sD_batch + (size_t)l * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        const float hc = ika_b2f(ika_f2b(ika_b2f(ika_f2b(mask[c] + spe[c])) + sD[c]));
        if (md == 1) {
            const float g = ika_b2f(ika_f2b(__frcp_rn(1.0f + expf(-edit_gate[c]))));
            const float a = ika_b2f(ika_f2b(ae[c]));
            const float ae_e = ika_b2f(ika_f2b(a + edit_embed[c]));
            out[c] = ika_b2f(ika_f2b(hc + ika_b2f(ika_f2b(g * ae_e))));
        } else {
            out[c] = hc;
        }
    }
}

// Batched linear-block DynConv2 over `nl * B` rows (each lane `l` has independent linear chain `0..B-1`).
// grid (ceil(D/256), nl * B), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_dconv2_apply_batch(
        const uint16_t* __restrict__ x, const float* __restrict__ dk, int ld_dk,
        const float* __restrict__ base_w, uint16_t* __restrict__ out,
        int M, int B, int D, int ng, int group_size) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || c >= D) return;
    const int g = c / group_size;
    const int loc = row % B;
    const int p = (loc > 0) ? (row - 1) : -1;
    const float dk0 = ika_b2f(ika_f2b(dk[(size_t)row * ld_dk + g]));
    const float dk1 = ika_b2f(ika_f2b(dk[(size_t)row * ld_dk + ng + g]));
    const float k0 = ika_b2f(ika_f2b(base_w[c] + dk0));
    const float k1 = ika_b2f(ika_f2b(base_w[D + c] + dk1));
    const float xr = ika_b2f(x[(size_t)row * D + c]);
    const float xp = (p >= 0) ? ika_b2f(x[(size_t)p * D + c]) : 0.f;
    out[(size_t)row * D + c] = ika_f2b(ika_b2f(ika_f2b(k0 * xr)) + ika_b2f(ika_f2b(k1 * xp)));
}

// Batched split-K block attention for `nl` lanes x `B` rows.
// `kv_ptrs[l*4 + 0..4]` = (kc, vc, ks, vs); `attn_meta[l*4 + 0..4]` = (cap_mask, lo, per, P).
// grid (nkv * (gqa / 3), S, nl * gz) where gz = ceil(B / 8), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_dattn_16_batch(
        const float* __restrict__ qf, const unsigned long long* __restrict__ kv_ptrs,
        const int* __restrict__ attn_meta,
        const uint16_t* __restrict__ bk, const uint16_t* __restrict__ bv,
        int B, int nq, int nkv, int gqa, int S, int gz,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    INK2_PDL_ENTRY();
    const int l = blockIdx.z / gz;
    const int bz = blockIdx.z % gz;
    const uint16_t* kc = reinterpret_cast<const uint16_t*>(kv_ptrs[l * 4 + 0]);
    const uint16_t* vc = reinterpret_cast<const uint16_t*>(kv_ptrs[l * 4 + 1]);
    const float* ks = reinterpret_cast<const float*>(kv_ptrs[l * 4 + 2]);
    const float* vs = reinterpret_cast<const float*>(kv_ptrs[l * 4 + 3]);
    const unsigned cap_mask = (unsigned)attn_meta[l * 4 + 0];
    const int lo = attn_meta[l * 4 + 1];
    const int per = attn_meta[l * 4 + 2];
    const int P = attn_meta[l * 4 + 3];
    const size_t kvw = (size_t)nkv * 128;
    const size_t p_lane = (size_t)S * B * nq;
    ink7_dattn_16_impl(
        qf + (size_t)l * B * nq * 128, kc, vc, cap_mask,
        bk + (size_t)l * B * kvw, bv + (size_t)l * B * kvw,
        B, nq, nkv, gqa, lo, P, per, bz, nullptr,
        pm + (size_t)l * p_lane, pl + (size_t)l * p_lane, pacc + (size_t)l * p_lane * 128,
        ks, vs);
}

// Merge S splits for `nl` lanes x `B` rows. grid (nq, B, nl), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_dattn_comb_16_batch(
        const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
        int B, int nq, int S, uint16_t* __restrict__ out) {
    INK2_PDL_ENTRY();
    const int h = blockIdx.x, r = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
    const size_t base = (size_t)l * S * B * nq;
    float Mv = -INFINITY;
    for (int s = 0; s < S; ++s) Mv = fmaxf(Mv, pm[base + ((size_t)s * B + r) * nq + h]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const size_t qi = base + ((size_t)s * B + r) * nq + h;
        const float mm = pm[qi];
        if (mm == -INFINITY) continue;
        const float c = exp2f(mm - Mv);
        L = fmaf(pl[qi], c, L);
        a = fmaf(pacc[qi * 128 + d], c, a);
    }
    out[((size_t)(l * B + r) * nq + h) * 128 + d] = ika_f2b(a / L);
}

// Batched pivot MLP input builder: [nl * K, ld_out] bf16 where K = B - 1. grid (ceil(ld_out/256), nl * K), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_pivot_cat_batch(
        const uint16_t* __restrict__ finb, const unsigned long long* __restrict__ delta13_ptrs,
        const float* __restrict__ s16_batch, uint16_t* __restrict__ out,
        int nl, int B, int D, int ld_out) {
    INK2_PDL_ENTRY();
    const int K = B - 1;
    const int row = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (row >= nl * K || c >= ld_out) return;
    const int l = row / K, j = row % K;
    const int dim = 2 * D + 16;
    uint16_t v;
    if (c < D) v = finb[(size_t)(l * B + j + 1) * D + c];
    else if (c < 2 * D) v = reinterpret_cast<const uint16_t*>(delta13_ptrs[l])[c - D];
    else if (c < dim) v = ika_f2b(s16_batch[(size_t)l * 16 + (c - 2 * D)]);
    else v = 0;
    out[(size_t)row * ld_out + c] = v;
}

// Pack [nl, k_run, D] fp32 draft slots (slots 1..=k_run of each lane) contiguously for batched LM head.
// grid (ceil(D/256), nl * k_run), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_pack_draft_fin(
        const float* __restrict__ fin, float* __restrict__ out, int nl, int B, int k_run, int D) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (row >= nl * k_run || c >= D) return;
    const int l = row / k_run, j = row % k_run;
    out[(size_t)row * D + c] = fin[(size_t)(l * B + 1 + j) * D + c];
}

// Batched Markov RNN input builder for `nl` lanes at step `j`. grid (ceil((2*R + 2*D)/256), nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_rnn_in_batch(
        const uint16_t* __restrict__ state, const int* __restrict__ tok, int j,
        const uint16_t* __restrict__ w1, const uint16_t* __restrict__ finb,
        const unsigned long long* __restrict__ frnn_ptrs,
        uint16_t* __restrict__ rin, int B, int R, int D) {
    INK2_PDL_ENTRY();
    const int l = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int stride = 2 * R + 2 * D;
    if (i >= stride) return;
    uint16_t v;
    if (i < R) v = state[(size_t)l * R + i];
    else if (i < 2 * R) v = w1[(size_t)tok[l * B + j] * R + (i - R)];
    else if (i < 2 * R + D) v = finb[(size_t)(l * B + j + 1) * D + (i - 2 * R)];
    else v = reinterpret_cast<const uint16_t*>(frnn_ptrs[l])[i - (2 * R + D)];
    rin[(size_t)l * stride + i] = v;
}

// Batched Micro-RNN gate update + pair_gate input [finb || next_state] for `nl` lanes.
// grid (ceil((D + R)/256), nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_rnn_gates_pg_batch(
        const float* __restrict__ ry, int ldy, const float* __restrict__ rb,
        const uint16_t* __restrict__ finb, int j, int B,
        uint16_t* __restrict__ state, uint16_t* __restrict__ latent,
        uint16_t* __restrict__ pg_in, int R, int D) {
    INK2_PDL_ENTRY();
    const int l = blockIdx.y;
    const int pg_stride = D + R;
    if (blockIdx.x == 0 && threadIdx.x < R) {
        const int c = threadIdx.x;
        const float* yr = ry + (size_t)l * ldy;
        const float g_raw = ika_b2f(ika_f2b(yr[c] + rb[c]));
        const float c_raw = ika_b2f(ika_f2b(yr[R + c] + rb[R + c]));
        const float o_raw = ika_b2f(ika_f2b(yr[2 * R + c] + rb[2 * R + c]));
        const float st = ika_b2f(state[(size_t)l * R + c]);
        const float gate = ika_b2f(ika_f2b(__frcp_rn(1.0f + expf(-g_raw))));
        const float kept = ika_b2f(ika_f2b(gate * st));
        const float blend = ika_b2f(ika_f2b(ika_b2f(ika_f2b(1.0f - gate)) * ika_b2f(ika_f2b(tanhf(c_raw)))));
        const uint16_t ns = ika_f2b(kept + blend);
        state[(size_t)l * R + c] = ns;
        latent[(size_t)l * R + c] = ika_f2b(tanhf(o_raw));
        pg_in[(size_t)l * pg_stride + D + c] = ns;
    }
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < D) {
        pg_in[(size_t)l * pg_stride + idx] = finb[(size_t)(l * B + j + 1) * D + idx];
    }
}

// Batched pair_gate residual for `nl` lanes at step `j`. grid (nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_apply_pair_gate_batch(
        const uint16_t* __restrict__ latent, const float* __restrict__ pg_y, int ld_pg,
        const float* __restrict__ pg_b, const uint16_t* __restrict__ w1,
        const int* __restrict__ tok, int j, int B, uint16_t* __restrict__ z_out, int R) {
    INK2_PDL_ENTRY();
    const int l = blockIdx.x, c = threadIdx.x;
    if (c >= R) return;
    const int t = tok[l * B + j];
    const float pg = ika_b2f(ika_f2b(tanhf(ika_b2f(ika_f2b(pg_y[(size_t)l * ld_pg + c] + pg_b[c])))));
    const float wv = ika_b2f(w1[(size_t)t * R + c]);
    const float lt = ika_b2f(latent[(size_t)l * R + c]);
    z_out[(size_t)l * R + c] = ika_f2b(lt + ika_b2f(ika_f2b(pg * wv)));
}

// TP=1 batched L1 Top-S fold + lse_q + conf + sample for `nl` lanes at step `j`. grid (nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_top_fold_sample_local_batch(
        const uint8_t* __restrict__ fw8, const float* __restrict__ fs, const uint16_t* __restrict__ fw16,
        const float* __restrict__ fb,
        const float* __restrict__ sub_base, const int* __restrict__ sub_id,
        const uint16_t* __restrict__ z, float* __restrict__ sub_logit_out,
        int j, int k_run, int B, int S, float cap,
        const float* __restrict__ invt_batch, const unsigned long long* __restrict__ seeds,
        float* __restrict__ lse_q_out, float* __restrict__ conf_out, int* __restrict__ tok_out) {
    INK2_PDL_ENTRY();
    __shared__ float s_val[128];
    __shared__ int s_id[128];
    const int l = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = l * k_run + j;
    const float* sb = sub_base + (size_t)row * S;
    const int* si = sub_id + (size_t)row * S;
    float* sl_out = sub_logit_out + (size_t)row * S;
    const uint4 zr = *reinterpret_cast<const uint4*>(z + (size_t)l * 256 + lane * 8);
    float lv[8];
    lv[0] = ika_b2f(zr.x & 0xffff); lv[1] = ika_b2f(zr.x >> 16); lv[2] = ika_b2f(zr.y & 0xffff); lv[3] = ika_b2f(zr.y >> 16);
    lv[4] = ika_b2f(zr.z & 0xffff); lv[5] = ika_b2f(zr.z >> 16); lv[6] = ika_b2f(zr.w & 0xffff); lv[7] = ika_b2f(zr.w >> 16);
    for (int idx = w; idx < S; idx += 8) {
        const int gid = si[idx];
        const float d = ink7_fold_row_dot(fw8, fs, fw16, gid, lv, lane);
        if (lane == 0) {
            const float v = tanhf((sb[idx] + fb[gid] + d) / cap) * cap;
            s_val[idx] = v;
            s_id[idx] = gid;
            sl_out[idx] = v;
        }
    }
    __syncthreads();
    ink7_sub_sample_device(
        s_val, s_id, S, invt_batch[l * 2], invt_batch[l * 2 + 1], seeds[l * 16 + j],
        lse_q_out + row, conf_out + row, tok_out + (l * B + j + 1));
}

// TP=2..8 batched rank-owned Top-S fold for `nl` lanes at step `j`. grid (nl), block (256).
extern "C" __global__ __launch_bounds__(256) void ink7_top_fold_owned_batch(
        const uint8_t* __restrict__ fw8, const float* __restrict__ fs, const uint16_t* __restrict__ fw16,
        const float* __restrict__ fb,
        const float* __restrict__ sub_base, const int* __restrict__ sub_id,
        const uint16_t* __restrict__ z, float* __restrict__ sub_part_out,
        int j, int k_run, int S, int voff, int vn, float cap) {
    INK2_PDL_ENTRY();
    const int l = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = l * k_run + j;
    const float* sb = sub_base + (size_t)row * S;
    const int* si = sub_id + (size_t)row * S;
    float* sp = sub_part_out + (size_t)l * S;
    const uint4 zr = *reinterpret_cast<const uint4*>(z + (size_t)l * 256 + lane * 8);
    float lv[8];
    lv[0] = ika_b2f(zr.x & 0xffff); lv[1] = ika_b2f(zr.x >> 16); lv[2] = ika_b2f(zr.y & 0xffff); lv[3] = ika_b2f(zr.y >> 16);
    lv[4] = ika_b2f(zr.z & 0xffff); lv[5] = ika_b2f(zr.z >> 16); lv[6] = ika_b2f(zr.w & 0xffff); lv[7] = ika_b2f(zr.w >> 16);
    for (int idx = w; idx < S; idx += 8) {
        const int gid = si[idx];
        const int loc = gid - voff;
        if (loc >= 0 && loc < vn) {
            const float d = ink7_fold_row_dot(fw8, fs, fw16, loc, lv, lane);
            if (lane == 0) sp[idx] = tanhf((sb[idx] + fb[loc] + d) / cap) * cap;
        } else if (lane == 0) {
            sp[idx] = 0.f;
        }
    }
}

// TP=2..8 batched post-reduce 1-CTA-per-lane copy + lse_q + conf + sample. grid (nl), block (128).
extern "C" __global__ __launch_bounds__(128) void ink7_sub_sample_batch(
        const float* __restrict__ sub_reduced, const int* __restrict__ sub_id,
        float* __restrict__ sub_logit_out, int j, int k_run, int B, int S,
        const float* __restrict__ invt_batch, const unsigned long long* __restrict__ seeds,
        float* __restrict__ lse_q_out, float* __restrict__ conf_out, int* __restrict__ tok_out) {
    INK2_PDL_ENTRY();
    __shared__ float s_val[128];
    __shared__ int s_id[128];
    const int l = blockIdx.x, tid = threadIdx.x;
    const int row = l * k_run + j;
    const float* sr = sub_reduced + (size_t)l * S;
    const int* si = sub_id + (size_t)row * S;
    float* sl_out = sub_logit_out + (size_t)row * S;
    if (tid < S) {
        const float v = sr[tid];
        s_val[tid] = v;
        s_id[tid] = si[tid];
        sl_out[tid] = v;
    }
    __syncthreads();
    ink7_sub_sample_device(
        s_val, s_id, S, invt_batch[l * 2], invt_batch[l * 2 + 1], seeds[l * 16 + j],
        lse_q_out + row, conf_out + row, tok_out + (l * B + j + 1));
}
