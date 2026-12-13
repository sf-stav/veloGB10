// gpu_batch/08_attn_reduce_sample.cuh: register-staged attention tiles, split merge (gqa_attn_reduce), concat/sample/spec-verify/nll kernels.
// The merge recomputes ns from this column's pc exactly as gqa_attn_splitk did.
// Section 8 of 15 of gpu_batch.cu: included in order by gpu_batch.cu, one translation unit; text is moved verbatim.
// p3: 16-key tiles + register-staged pipeline (oracle-validated +18% bf16 @30K, SEG 56;
// numerics parity rel(f32-ref) 2.29e-3 == stock kernel class). See STEP3_PLAN round-20/21.
extern "C" __global__ void __launch_bounds__(192) gqa_attn_verify_e_p3(
    float* __restrict__ out_m, float* __restrict__ out_l, float* __restrict__ out_acc,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ pos, long long bs_packed, int nh_packed,
    const int* __restrict__ slot_ids, const int* __restrict__ col_pos_start) {
    (void)col_pos_start;                             // identity path: logical == physical
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gve_p3_impl<128>(out_m, out_l, out_acc, q, k_cache, v_cache, pos, bs_packed, nh_packed, slot_ids);
    else if (hd == 256) gve_p3_impl<256>(out_m, out_l, out_acc, q, k_cache, v_cache, pos, bs_packed, nh_packed, slot_ids);
}

extern "C" __global__ void __launch_bounds__(192) gqa_attn_verify_e(
    float* __restrict__ out_m, float* __restrict__ out_l, float* __restrict__ out_acc,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ pos, long long bs_packed, int nh_packed,
    const int* __restrict__ slot_ids, const int* __restrict__ col_pos_start) {
    (void)col_pos_start;                             // identity path: logical == physical
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gve_impl<128>(out_m, out_l, out_acc, q, k_cache, v_cache, pos, bs_packed, nh_packed, slot_ids);
    else if (hd == 256) gve_impl<256>(out_m, out_l, out_acc, q, k_cache, v_cache, pos, bs_packed, nh_packed, slot_ids);
}

extern "C" __global__ void gqa_attn_reduce_e(
    __nv_bfloat16* out,
    const float* in_m, const float* in_l, const float* in_acc,
    const int* pos, int ns_grid, int B, int nh_packed) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int blk = blockIdx.x;
    const int b = blk / nh;
    if (b >= B) return;
    const int qh = blk % nh;
    const int d = threadIdx.x;
    const int ns = ns_grid;                        // _e: SEG is the authority, no recompute

    float m = -1e30f;
    for (int s = 0; s < ns; s++) {
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        m = fmaxf(m, in_m[idx]);
    }
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < ns; s++) {                 // FIXED order -> deterministic
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        const float alpha = __expf(in_m[idx] - m);
        l   += in_l[idx] * alpha;
        acc += in_acc[idx * hd + d] * alpha;
    }
    out[(long long)b * (nh * hd) + (long long)qh * hd + d] = f2b(l > 0.0f ? acc / l : 0.0f);
}

// Merge a column's partial softmaxes. It recomputes ns from THIS COLUMN's pc, exactly as
// gqa_attn_splitk did -- the two must agree or the reduction reads partials that were never written.
// `ns_grid` is only the stride of the partial buffer, never the loop bound.
extern "C" __global__ void gqa_attn_reduce(
    __nv_bfloat16* out,
    const float* in_m, const float* in_l, const float* in_acc,
    const int* pos, int ns_grid, int B, int nh_packed) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int blk = blockIdx.x;
    const int b = blk / nh;
    if (b >= B) return;
    const int qh = blk % nh;
    const int d = threadIdx.x;
    const int ns = sk_nsplits(pos[b] + 1);

    float m = -1e30f;
    for (int s = 0; s < ns; s++) {
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        m = fmaxf(m, in_m[idx]);
    }

    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < ns; s++) {                 // FIXED order -> deterministic
        const long long idx = ((long long)b * nh + qh) * ns_grid + s;
        const float alpha = __expf(in_m[idx] - m);
        l   += in_l[idx] * alpha;
        acc += in_acc[idx * hd + d] * alpha;
    }

    out[(long long)b * (nh * hd) + (long long)qh * hd + d] = f2b(l > 0.0f ? acc / l : 0.0f);
}

#ifndef SAMPLE_K_MAX
#define SAMPLE_K_MAX 64
#endif

// ---- concat_b: interleave two [h, batch] bf16 tensors into one [2h, batch] ----
// out[b*2h + i] = (i < h) ? a[b*h + i] : b_in[b*h + (i - h)]. Used by the MTP FC fusion layer
// to build [norm(h_t), norm(e_{t+1})] without a host round-trip.
extern "C" __global__ void concat_b(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b_in,
                                    int h, int batch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 2 * h * batch;
    if (idx >= total) return;
    int brow = idx / (2 * h);
    int i = idx % (2 * h);
    out[idx] = (i < h) ? a[brow * h + i] : b_in[brow * h + (i - h)];
}

// ---- sample_b: on-GPU multinomial sampling (temperature -> top-k -> softmax -> top-p -> sample)
// logits:    [batch, v] bf16, row-major (lane i at i*v). MODIFIED in place: selected entries are
//            masked to -inf so the iterative top-k selection never repeats a token. Safe because the
//            logits buffer is freshly produced each decode step and released after this call.
// token_ids: [batch] i32 output. temps/top_ks/top_ps/seeds: per-lane [batch].
// One block per lane; blockDim.x must be a power of two. Fully on-GPU (no host sync) so it is
// graph-capturable. Shared memory layout: topv[K_MAX] floats, topi[K_MAX] ints, then a
// ---- Wave 2: Zero-Spill Radix Top-K + Bitonic Merge Helpers (BF16) ----
// Order-preserving 16-bit key for BF16: NaN -> 0, -0.0 canonicalized to +0.0 -> 0x8000, monotone
// in float value. Packing `(okey << 32) | (0xFFFFFFFFu - global_id)` turns exact `(logit DESC,
// global_id ASC)` ordering into a single unsigned 64-bit comparison! Zero `.local` arrays (0 spills!).
__device__ __forceinline__ unsigned bf16_to_okey(unsigned short bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0u;
    if (bits == 0x8000u) bits = 0x0000u;
    return (unsigned)((bits & 0x8000u) ? ((~bits) & 0xFFFFu) : (bits | 0x8000u));
}
__device__ __forceinline__ float okey_to_f32(unsigned key) {
    const unsigned b16 = (key & 0x8000u) ? (key & 0x7FFFu) : ((~key) & 0xFFFFu);
    return __uint_as_float(b16 << 16);
}
__device__ __forceinline__ unsigned long long pack_okey_id(unsigned okey, unsigned global_id) {
    return ((unsigned long long)okey << 32) | (unsigned long long)(0xFFFFFFFFu - global_id);
}
template <int N>
__device__ __forceinline__ void bitonic_sort_desc_u64(unsigned long long* arr) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) != 0);
                    const unsigned long long a = arr[i], b = arr[ixj];
                    if ((!asc && a < b) || (asc && a > b)) { arr[i] = b; arr[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
}

// 2-level radix top-K (1 <= K <= 64) over BF16 `row[0..len]` with global ID base `id_base`.
// Writes `SAMPLE_K_MAX` descending packed u64 keys into `cands[0..SAMPLE_K_MAX)` (padded with 0ULL).
// Requires `blockDim.x == 256`. Non-destructive (read-only `row`), 0 `.local` spills, 16x faster
// than 64-pass argmax even on TP=1, and 100% bit-exact on `(logit DESC, global_id ASC)`.
__device__ __forceinline__ void radix_topk_bf16_sh(
    const __nv_bfloat16* __restrict__ row, int len, int id_base, int K,
    unsigned long long* cands, unsigned* hist, unsigned* sub_hist, unsigned* sh_wcnt, int* sh_meta)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int eff_k = (len < K) ? len : K;
    if (eff_k <= 0) {
        if (tid < SAMPLE_K_MAX) cands[tid] = 0ULL;
        __syncthreads();
        return;
    }
    // Fast 1-pass argmax when K == 1 (greedy arm or top_k == 1).
    if (eff_k == 1) {
        unsigned long long best = 0ULL;
        for (int i = tid; i < len; i += 256) {
            const unsigned ok = bf16_to_okey(*reinterpret_cast<const unsigned short*>(row + i));
            const unsigned long long pk = pack_okey_id(ok, (unsigned)(id_base + i));
            if (pk > best) best = pk;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (o > best) best = o;
        }
        if (lane == 0) cands[warp] = best;
        __syncthreads();
        if (tid == 0) {
            unsigned long long gbest = cands[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (cands[w] > gbest) gbest = cands[w];
            cands[0] = gbest;
        }
        if (tid >= 1 && tid < SAMPLE_K_MAX) cands[tid] = 0ULL;
        __syncthreads();
        return;
    }

    hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < len; i += 256) {
        const unsigned ok = bf16_to_okey(*reinterpret_cast<const unsigned short*>(row + i));
        atomicAdd(&hist[ok >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, tb = 0;
        for (int b = 255; b >= 0; --b) {
            cum += (int)hist[b];
            if (cum >= eff_k) { tb = b; break; }
        }
        sh_meta[0] = tb;   // tbin
        sh_meta[2] = 0;    // cnt
    }
    sub_hist[tid] = 0u;
    __syncthreads();
    const int tbin = sh_meta[0];

    for (int i = tid; i < len; i += 256) {
        const unsigned ok = bf16_to_okey(*reinterpret_cast<const unsigned short*>(row + i));
        const int hi = (int)(ok >> 8);
        if (hi > tbin) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eff_k) cands[p] = pack_okey_id(ok, (unsigned)(id_base + i));
        } else if (hi == tbin) {
            atomicAdd(&sub_hist[ok & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = sh_meta[2], ts = 0, neq = 0;
        for (int s = 255; s >= 0; --s) {
            const int c = (int)sub_hist[s];
            if (cum + c >= eff_k) { ts = s; neq = eff_k - cum; break; }
            cum += c;
        }
        sh_meta[1] = ts;   // tsub
        sh_meta[3] = neq;  // need_eq
        sh_meta[4] = 0;    // eq_got
    }
    __syncthreads();
    const int tsub = sh_meta[1];
    const int need_eq = sh_meta[3];
    const int eq_start = eff_k - need_eq;
    const unsigned thr_key = ((unsigned)tbin << 8) | (unsigned)tsub;

    for (int base = 0; base < len; base += 256) {
        const int i = base + tid;
        unsigned ok = 0u;
        bool is_gt = false, is_eq = false;
        if (i < len) {
            ok = bf16_to_okey(*reinterpret_cast<const unsigned short*>(row + i));
            is_gt = ((int)(ok >> 8) == tbin) && ((int)(ok & 0xFFu) > tsub);
            is_eq = (ok == thr_key);
        }
        if (is_gt) {
            const int p = atomicAdd(&sh_meta[2], 1);
            if (p < eq_start) cands[p] = pack_okey_id(ok, (unsigned)(id_base + i));
        }
        const int got = sh_meta[4];
        if (got < need_eq && __syncthreads_or(is_eq)) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) sh_wcnt[warp] = (unsigned)__popc(mask);
            __syncthreads();
            if (is_eq) {
                int off = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < warp) off += (int)sh_wcnt[w];
                off += __popc(mask & ((1u << lane) - 1u));
                if (off < need_eq) cands[eq_start + off] = pack_okey_id(ok, (unsigned)(id_base + i));
            }
            __syncthreads();
            if (tid == 0) {
                int tot = got;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += (int)sh_wcnt[w];
                sh_meta[4] = tot;
            }
            __syncthreads();
        }
    }
    if (tid >= eff_k && tid < SAMPLE_K_MAX) cands[tid] = 0ULL;
    __syncthreads();
    bitonic_sort_desc_u64<SAMPLE_K_MAX>(cands);
}

// Shared thread-0 nucleus sampling helper from sorted descending packed u64 `cands[0..topk]`.
__device__ __forceinline__ int sample_from_sorted_cands(
    const unsigned long long* cands, float* probs_sh,
    float temp, int topk, float topp, float minp, unsigned int seed)
{
    if (temp < 1e-6f) {
        const unsigned long long pk = cands[0];
        if (pk == 0ULL || okey_to_f32((unsigned)(pk >> 32)) <= -1e30f) return 0;
        return (int)(0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu));
    }
    const float inv_temp = 1.0f / temp;
    int valid_k = 0;
    float mx = -1e30f;
    for (int s = 0; s < topk; ++s) {
        const unsigned long long pk = cands[s];
        if (pk == 0ULL) break;
        const float raw = okey_to_f32((unsigned)(pk >> 32));
        if (raw <= -1e30f) break;
        const float sv = raw * inv_temp;
        if (valid_k == 0) mx = sv;
        probs_sh[valid_k++] = sv;
    }
    if (valid_k < 1) return 0;
    for (int j = 0; j < valid_k; ++j) probs_sh[j] = __expf(probs_sh[j] - mx);
    int eff_k = valid_k;
    if (minp > 0.0f) {
        eff_k = 1;
        while (eff_k < valid_k && probs_sh[eff_k] >= minp) eff_k++;
    }
    float sum = 0.0f;
    for (int j = 0; j < eff_k; ++j) sum += probs_sh[j];
    float cum = 0.0f; int nc = eff_k - 1;
    for (int j = 0; j < eff_k; ++j) { cum += probs_sh[j]; if (cum >= topp * sum) { nc = j; break; } }
    unsigned int sr = seed * 1664525u + 1013904223u;
    float r = ((sr >> 8) * (1.0f / 16777216.0f)) * cum;
    float acc = 0.0f;
    int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
    for (int j = 0; j <= nc; ++j) {
        acc += probs_sh[j];
        if (r < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[j] & 0xFFFFFFFFu)); break; }
    }
    return chosen;
}

// Shared thread-0 spec_verify helper (both pragmatic `cand == nullptr` and exact real-q `cand != nullptr`).
__device__ __forceinline__ void spec_verify_from_sorted_cands(
    float* p_of_draft, int* resid_tok, int j, int depth,
    const unsigned long long* cands, float* probs_sh, float* resid_sh,
    const int* draft_tokens, const unsigned long long* cand,
    float temp, int topk, float topp, float minp, unsigned int seed, int cand_k = 16, int is_tree2 = 0)
{
    const bool is_leaf = (j == depth - 1) || (draft_tokens[j] < 0);
    if (temp < 1e-6f) {
        const unsigned long long pk = cands[0];
        const int argmax_tok = (pk == 0ULL || okey_to_f32((unsigned)(pk >> 32)) <= -1e30f)
            ? 0 : (int)(0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu));
        if (!is_leaf) p_of_draft[j] = (argmax_tok == draft_tokens[j]) ? 1.0f : 0.0f;
        if (is_tree2 && j == 0 && draft_tokens[depth] >= 0) {
            p_of_draft[depth] = (argmax_tok == draft_tokens[depth]) ? 1.0f : 0.0f;
        }
        resid_tok[j] = argmax_tok;
        return;
    }
    const float inv_temp = 1.0f / temp;
    int valid_k = 0;
    float mx = -1e30f;
    for (int s = 0; s < topk; ++s) {
        const unsigned long long pk = cands[s];
        if (pk == 0ULL) break;
        const float raw = okey_to_f32((unsigned)(pk >> 32));
        if (raw <= -1e30f) break;
        const float sv = raw * inv_temp;
        if (valid_k == 0) mx = sv;
        probs_sh[valid_k++] = sv;
    }
    if (valid_k < 1) {
        if (!is_leaf) p_of_draft[j] = 0.0f;
        if (is_tree2 && j == 0 && draft_tokens[depth] >= 0) p_of_draft[depth] = 0.0f;
        resid_tok[j] = 0;
        return;
    }
    for (int s = 0; s < valid_k; ++s) probs_sh[s] = __expf(probs_sh[s] - mx);
    int eff_k = valid_k;
    if (minp > 0.0f) {
        eff_k = 1;
        while (eff_k < valid_k && probs_sh[eff_k] >= minp) eff_k++;
    }
    float sum = 0.0f;
    for (int s = 0; s < eff_k; ++s) sum += probs_sh[s];
    float cum = 0.0f; int nc = eff_k - 1;
    for (int s = 0; s < eff_k; ++s) { cum += probs_sh[s]; if (cum >= topp * sum) { nc = s; break; } }

    if (!is_leaf) {
        const int draft_tok = draft_tokens[j];
        float p_draft = 0.0f;
        int draft_idx = -1;
        for (int s = 0; s <= nc; ++s) {
            const int tid_s = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu));
            if (tid_s == draft_tok) { draft_idx = s; p_draft = probs_sh[s] / cum; break; }
        }
        p_of_draft[j] = p_draft;

        unsigned int sr = seed * 1664525u + 1013904223u;
        float ru = (sr >> 8) * (1.0f / 16777216.0f);

        if (cand != nullptr) {
            float resid_sum = 0.0f;
            for (int s = 0; s <= nc; ++s) {
                const int tid_s = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu));
                const float ps = probs_sh[s] / cum;
                float qs = 0.0f;
                for (int k = 0; k < cand_k; ++k) {
                    const unsigned long long pair = cand[(long long)j * cand_k + k];
                    if (tid_s == (int)(pair & 0xffffffffull)) {
                        qs = __uint_as_float((unsigned)(pair >> 32));
                        break;
                    }
                }
                const float r = ps - qs;
                resid_sh[s] = (r > 0.0f) ? r : 0.0f;
                resid_sum += resid_sh[s];
            }
            // Exact 2-stage without-replacement root Leviathan verification for 2-branch Pivot-Trees:
            //   Stage 1 tested A1 = draft_tokens[0] against p_0 using q_0 -> p1 = norm(max(0, p_0 - q_0)).
            //   Stage 2 tests B1 = draft_tokens[depth] against p1 using q1(v) = q_0(v)/(1 - q_0(A1)) (v != A1).
            //   Writes p_of_draft[depth] = p1(B1) and samples resid_tok[0] from norm(max(0, p1 - q1)).
            if (is_tree2 && j == 0 && draft_tokens[depth] >= 0) {
                const int b1_tok = draft_tokens[depth];
                if (resid_sum <= 1e-30f) {
                    p_of_draft[depth] = 0.0f;
                } else {
                    float rem_q = 0.0f;
                    for (int k = 0; k < cand_k; ++k) {
                        const unsigned long long pair = cand[k];
                        if (draft_tok != (int)(pair & 0xffffffffull)) {
                            rem_q += __uint_as_float((unsigned)(pair >> 32));
                        }
                    }
                    if (rem_q <= 1e-12f) rem_q = 1.0f;
                    const float inv_z1 = 1.0f / resid_sum;
                    const float inv_rem = 1.0f / rem_q;
                    float p1_b1 = 0.0f;
                    float resid2_sum = 0.0f;
                    for (int s = 0; s <= nc; ++s) {
                        const int tid_s = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu));
                        const float p1s = resid_sh[s] * inv_z1;
                        if (tid_s == b1_tok) p1_b1 = p1s;
                        float q1s = 0.0f;
                        if (tid_s != draft_tok) {
                            for (int k = 0; k < cand_k; ++k) {
                                const unsigned long long pair = cand[k];
                                if (tid_s == (int)(pair & 0xffffffffull)) {
                                    q1s = __uint_as_float((unsigned)(pair >> 32)) * inv_rem;
                                    break;
                                }
                            }
                        }
                        const float r2 = p1s - q1s;
                        resid_sh[s] = (r2 > 0.0f) ? r2 : 0.0f;
                        resid2_sum += resid_sh[s];
                    }
                    p_of_draft[depth] = p1_b1;
                    resid_sum = resid2_sum;
                }
            }
            if (resid_sum <= 0.0f) {
                ru *= cum;
                float acc = 0.0f;
                int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
                for (int s = 0; s <= nc; ++s) {
                    acc += probs_sh[s];
                    if (ru < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu)); break; }
                }
                resid_tok[j] = chosen;
            } else {
                ru *= resid_sum;
                float acc = 0.0f;
                int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
                for (int s = 0; s <= nc; ++s) {
                    acc += resid_sh[s];
                    if (ru < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu)); break; }
                }
                resid_tok[j] = chosen;
            }
        } else {
            const float resid_cum = (draft_idx >= 0) ? (cum - probs_sh[draft_idx]) : cum;
            if (resid_cum <= 0.0f) {
                ru *= cum;
                float acc = 0.0f;
                int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
                for (int s = 0; s <= nc; ++s) {
                    acc += probs_sh[s];
                    if (ru < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu)); break; }
                }
                resid_tok[j] = chosen;
            } else {
                ru *= resid_cum;
                float acc = 0.0f;
                int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
                for (int s = 0; s <= nc; ++s) {
                    if (s == draft_idx) continue;
                    acc += probs_sh[s];
                    if (ru < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu)); break; }
                }
                resid_tok[j] = chosen;
            }
        }
    } else {
        unsigned int sb = seed * 1664525u + 1013904223u;
        float rb = ((sb >> 8) * (1.0f / 16777216.0f)) * cum;
        float acc = 0.0f;
        int chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[nc] & 0xFFFFFFFFu));
        for (int s = 0; s <= nc; ++s) {
            acc += probs_sh[s];
            if (rb < acc) { chosen = (int)(0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu)); break; }
        }
        resid_tok[j] = chosen;
    }
}

// Fast 2-pass radix BF16 sampler (zero spills, 16x faster than 64-pass scan even on TP=1, bit-exact).
extern "C" __global__ void __launch_bounds__(256) sample_b(int* token_ids, __nv_bfloat16* logits,
    const float* temps, const int* top_ks, const float* top_ps, const float* min_ps, const unsigned int* seeds,
    int v, int batch) {
    const int lane = blockIdx.x;
    if (lane >= batch) return;
    const __nv_bfloat16* row = logits + (long long)lane * v;
    const float temp = temps[lane];
    int topk = top_ks[lane];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    const float topp = top_ps[lane];
    const float minp = min_ps ? min_ps[lane] : 0.0f;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[SAMPLE_K_MAX];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    __shared__ float probs_sh[SAMPLE_K_MAX];

    const int k_req = (temp < 1e-6f) ? 1 : topk;
    radix_topk_bf16_sh(row, v, 0, k_req, cands, hist, sub_hist, sh_wcnt, sh_meta);
    if (threadIdx.x == 0) {
        token_ids[lane] = sample_from_sorted_cands(cands, probs_sh, temp, topk, topp, minp, seeds[lane]);
    }
}

// f32 twin of sample_b for hy_v3's `enable_lm_head_fp32` contract: IDENTICAL selection (same top-k
// passes, same in-place masking, same LCG draw) but over the UNROUNDED fp32 logits — a bf16 round of
// the row perturbs near-tie selections, which at temp>0 is a measurable distribution bias. `logits`
// stays DESTRUCTIVE (masked in place); the buffer is freshly produced each decode step and released
// after this call, exactly as sample_b's is.
extern "C" __global__ void sample_f32_b(int* token_ids, float* logits,
    const float* temps, const int* top_ks, const float* top_ps, const float* min_ps, const unsigned int* seeds,
    int v, int batch) {
    int lane = blockIdx.x;
    if (lane >= batch) return;
    int tid = threadIdx.x;
    int nthr = blockDim.x;
    float* row = logits + (long long)lane * v;
    float temp = temps[lane];
    int topk = top_ks[lane];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    float topp = top_ps[lane];
    float minp = min_ps ? min_ps[lane] : 0.0f;

    extern __shared__ float sh[];
    float* topv = sh;                                  // SAMPLE_K_MAX scaled logits (descending)
    int*   topi = (int*)(sh + SAMPLE_K_MAX);           // SAMPLE_K_MAX matching token indices
    float* red  = sh + SAMPLE_K_MAX + SAMPLE_K_MAX;    // red[2*tid]=value, red[2*tid+1]=index

    if (temp < 1e-6f) {
        float lmx = -1e30f; int lidx = 0;
        for (int j = tid; j < v; j += nthr) { float val = row[j]; if (val > lmx) { lmx = val; lidx = j; } }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) token_ids[lane] = (int)red[1];
        return;
    }

    float inv_temp = 1.0f / temp;
    for (int s = 0; s < topk; s++) {
        float lmx = -1e30f; int lidx = -1;
        for (int j = tid; j < v; j += nthr) { float val = row[j]; if (val > lmx) { lmx = val; lidx = j; } }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) {
            int idx = (int)red[1];
            topv[s] = red[0] * inv_temp;
            topi[s] = idx;
            if (idx >= 0) row[idx] = -1e30f;   // mask so the next pass skips it (guard <0 when schema leaves <topk)
        }
        __syncthreads();
    }

    if (tid == 0) {
        int valid_k = 0;
        while (valid_k < topk && topi[valid_k] >= 0) valid_k++;
        if (valid_k < 1) {
            token_ids[lane] = 0;
            return;
        }
        float mx = topv[0];
        float probs[SAMPLE_K_MAX];
        for (int j = 0; j < valid_k; j++) { probs[j] = __expf(topv[j] - mx); }
        int eff_k = valid_k;
        if (minp > 0.0f) {
            eff_k = 1;
            while (eff_k < valid_k && probs[eff_k] >= minp) eff_k++;
        }
        float sum = 0.0f;
        for (int j = 0; j < eff_k; j++) { sum += probs[j]; }
        // nucleus (top-p): smallest prefix whose normalized cumsum reaches topp
        float cum = 0.0f; int nc = eff_k - 1;
        for (int j = 0; j < eff_k; j++) { cum += probs[j]; if (cum >= topp * sum) { nc = j; break; } }
        unsigned int s = seeds[lane];
        s = s * 1664525u + 1013904223u;
        float r = (s >> 8) * (1.0f / 16777216.0f);   // [0,1)
        r *= cum;                                    // scale to the nucleus mass
        float acc = 0.0f; int chosen = topi[nc];
        for (int j = 0; j <= nc; j++) { acc += probs[j]; if (r < acc) { chosen = topi[j]; break; } }
        token_ids[lane] = chosen;
    }
}

// ===================== BATCH-INVARIANT GEMM =====================
// C[M, N] (col-major, ld=M) = W[M,K] (row-major) ^T-style @ X[K,N] (col-major, ld=K):
//   C[n*M + m] = sum_k W[m*K + k] * X[n*K + k]   (fp32 accumulate, bf16 round on write)
//
// BATCH-INVARIANT: C[m,0] is bit-identical for N=1 and any N, because each output element's
// k-reduction is performed by a fixed set of threads in a fixed order (one block per output row m;
// threads split K into a fixed strided pattern; tree-reduce in a fixed shape). No Split-K across
// blocks, no N-dependent tiling. This is what makes the MTP verify (N=K) numerically match the
// decode (N=1) — fixing the cuBLAS N=1-vs-N=2 divergence that broke 9B/27B MTP.
//
// Grid: (M,1,1). Block: (T,1,1) with T a fixed thread count (e.g. 256). Shared mem: Nmax*T*4 bytes.
// Nmax must be >= the largest N the kernel is launched with (acc is statically Nmax-sized).
#define GEMM_BINV_NMAX 16

// Output store: bf16 rounds (the serving path); f32 keeps the unrounded accumulator — that, and only
// that, is what hy_v3's `enable_lm_head_fp32` asks of the logits GEMM (the accumulation was always
// fp32). The bf16 instantiation inlines to exactly the old epilogue, so qwen output is unchanged.
__device__ __forceinline__ void cstore(__nv_bfloat16* p, float v) { *p = f2b(v); }
__device__ __forceinline__ void cstore(float* p, float v) { *p = v; }

// The body is templated on N so that `acc[]` is a compile-time-sized register array.
//
// With a RUNTIME N, `acc[GEMM_BINV_NMAX]` is dynamically indexed, so the compiler is forced to place
// it in LOCAL memory (a 64-byte stack frame). Every `acc[n] +=` then becomes a local load+store, and
// that traffic scales with N while the (dominant, bandwidth-bound) W read does not. The result was a
// kernel that hit full bandwidth at N=1 but was 23% slower at N=2 — precisely the width the MTP
// verify runs at, so it silently ate most of the speculative-decoding win. Compile-time N keeps acc
// in registers and makes N=2 cost what N=1 costs.
//
// The arithmetic is UNCHANGED: same strided k-loop, same fixed tree-reduce shape, same order. So
// column 0 stays bit-identical to the N=1 decode and the greedy-lossless guarantee is preserved.
template<int NC, typename CT>
__device__ __forceinline__ void gemm_binv_impl(CT* C, const __nv_bfloat16* W,
                                               const __nv_bfloat16* X, int M, int K) {
    int m = blockIdx.x;
    int t = threadIdx.x;
    int T = blockDim.x;
    const __nv_bfloat16* Wrow = W + (long long)m * K;
    float acc[NC];
    #pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = 0.0f;
    // Strided k-loop: thread t handles k = t, t+T, t+2T, ... (consecutive threads -> coalesced).
    for (int k = t; k < K; k += T) {
        float w = b2f(Wrow[k]);
        #pragma unroll
        for (int n = 0; n < NC; n++) acc[n] += w * b2f(X[(long long)n * K + k]);
    }
    // Tree-reduce each column across the T threads (fixed shape -> N-independent reduction order).
    extern __shared__ float sh[];  // [N][T]
    #pragma unroll
    for (int n = 0; n < NC; n++) sh[n * T + t] = acc[n];
    __syncthreads();
    for (int stride = T >> 1; stride > 0; stride >>= 1) {
        if (t < stride) {
            #pragma unroll
            for (int n = 0; n < NC; n++) sh[n * T + t] += sh[n * T + t + stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        #pragma unroll
        for (int n = 0; n < NC; n++) cstore(C + (long long)n * M + m, sh[n * T + 0]);
    }
}

// Generic fallback (runtime N, acc in local memory) for widths without a specialization —
// e.g. a future batched multi-lane verify. Same reduction order as the templated path.
template<typename CT>
__device__ __forceinline__ void gemm_binv_fallback(CT* C, const __nv_bfloat16* W,
                                                   const __nv_bfloat16* X, int M, int K, int N) {
    int m = blockIdx.x;
    int t = threadIdx.x;
    int T = blockDim.x;
    const __nv_bfloat16* Wrow = W + (long long)m * K;
    float acc[GEMM_BINV_NMAX];
    for (int n = 0; n < N; n++) acc[n] = 0.0f;
    for (int k = t; k < K; k += T) {
        float w = b2f(Wrow[k]);
        for (int n = 0; n < N; n++) acc[n] += w * b2f(X[(long long)n * K + k]);
    }
    extern __shared__ float sh[];
    for (int n = 0; n < N; n++) sh[n * T + t] = acc[n];
    __syncthreads();
    for (int stride = T >> 1; stride > 0; stride >>= 1) {
        if (t < stride) {
            for (int n = 0; n < N; n++) sh[n * T + t] += sh[n * T + t + stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        for (int n = 0; n < N; n++) cstore(C + (long long)n * M + m, sh[n * T + 0]);
    }
}

// ===================== E19: fused draft-head argmax (FR-Spec) =====================

// Draft-head GEMV with a FUSED argmax partial epilogue: the per-row dot is the SAME fixed-order
// instruction sequence as gemm_binv_impl<1> (one block per row, 256-thread strided k-loop, same
// tree shape), so every row's value is bit-identical to the gemm_binv_b materialization at N=1 —
// but instead of writing the [M] logits it writes ONE (value, row) partial pair per row, and a tiny
// final reduce picks the winner. The draft chain's per-token logits traffic (write vocab + re-read
// vocab for argmax_b) disappears; the partials are written once and read once. bf16 head only (the
// hy_v3 FR-Spec shape); NVFP4/FP8 draft heads keep the materialized path.
extern "C" __global__ void gemm_binv_argmax_b(float* part, const __nv_bfloat16* W,
                                              const __nv_bfloat16* X, int M, int K) {
    int m = blockIdx.x;
    int t = threadIdx.x;
    int T = blockDim.x;
    const __nv_bfloat16* Wrow = W + (long long)m * K;
    float acc = 0.0f;
    for (int k = t; k < K; k += T) acc += b2f(Wrow[k]) * b2f(X[k]);
    extern __shared__ float sh[];
    sh[t] = acc;
    __syncthreads();
    for (int stride = T >> 1; stride > 0; stride >>= 1) {
        if (t < stride) sh[t] += sh[t + stride];
        __syncthreads();
    }
    if (t == 0) { part[2 * m] = sh[0]; part[2 * m + 1] = (float)m; }
}

// Final reduce of the (value, row) partials: strictly-greater comparison in the same scan + tree
// shape as argmax_b, so the winner (including tie order) is identical to argmax_b over the same
// values — deterministic by construction, no atomics anywhere.
extern "C" __global__ void argmax_part_b(int* token_ids, const float* part, int M) {
    int t = threadIdx.x;
    int T = blockDim.x;
    float lmx = -1e30f; int lidx = 0;
    for (int j = t; j < M; j += T) { float val = part[2 * j]; if (val > lmx) { lmx = val; lidx = (int)part[2 * j + 1]; } }
    extern __shared__ float red[];
    red[2 * t] = lmx; red[2 * t + 1] = (float)lidx;
    __syncthreads();
    for (int s2 = T / 2; s2 > 0; s2 >>= 1) {
        if (t < s2 && red[2 * (t + s2)] > red[2 * t]) { red[2 * t] = red[2 * (t + s2)]; red[2 * t + 1] = red[2 * (t + s2) + 1]; }
        __syncthreads();
    }
    if (t == 0) token_ids[0] = (int)red[1];
}

template<typename CT>
__device__ __forceinline__ void gemm_binv_dispatch(CT* C, const __nv_bfloat16* W,
                                                   const __nv_bfloat16* X, int M, int K, int N) {
    // N is uniform across the block, so this switch never diverges.
    switch (N) {
        case 1: gemm_binv_impl<1>(C, W, X, M, K); return;
        case 2: gemm_binv_impl<2>(C, W, X, M, K); return;
        case 3: gemm_binv_impl<3>(C, W, X, M, K); return;
        case 4: gemm_binv_impl<4>(C, W, X, M, K); return;
        case 5: gemm_binv_impl<5>(C, W, X, M, K); return;
        case 6: gemm_binv_impl<6>(C, W, X, M, K); return;
        case 7: gemm_binv_impl<7>(C, W, X, M, K); return;
        case 8: gemm_binv_impl<8>(C, W, X, M, K); return;
        default: gemm_binv_fallback(C, W, X, M, K, N); return;
    }
}

extern "C" __global__ void gemm_binv_b(__nv_bfloat16* C, const __nv_bfloat16* W,
                                       const __nv_bfloat16* X, int M, int K, int N) {
    if (blockIdx.x >= M) return;
    gemm_binv_dispatch(C, W, X, M, K, N);
}

// f32-output twin of gemm_binv_b — hy_v3's enable_lm_head_fp32 logits path. IDENTICAL reduction
// structure (same strided-k, same tree, same templated N), so it is batch-invariant for exactly the
// same reason; only the epilogue store skips the bf16 round.
extern "C" __global__ void gemm_binv_f32_b(float* C, const __nv_bfloat16* W,
                                           const __nv_bfloat16* X, int M, int K, int N) {
    if (blockIdx.x >= M) return;
    gemm_binv_dispatch(C, W, X, M, K, N);
}

// ===================== STOCHASTIC MTP KERNELS =====================

// sample_prob_b: like sample_b but also writes the chosen token's normalized probability q(x)
// under the temperature→topk→softmax→topp nucleus, so the MTP accept loop can compute
// min(1, p_target(x) / q_draft(x)).
extern "C" __global__ void sample_prob_b(int* token_ids, float* qprobs, __nv_bfloat16* logits,
    const float* temps, const int* top_ks, const float* top_ps, const float* min_ps, const unsigned int* seeds,
    int v, int batch) {
    int lane = blockIdx.x;
    if (lane >= batch) return;
    int tid = threadIdx.x;
    int nthr = blockDim.x;
    __nv_bfloat16* row = logits + (long long)lane * v;
    float temp = temps[lane];
    int topk = top_ks[lane];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    float topp = top_ps[lane];
    float minp = min_ps ? min_ps[lane] : 0.0f;

    extern __shared__ float sh[];
    float* topv = sh;
    int*   topi = (int*)(sh + SAMPLE_K_MAX);
    float* red  = sh + SAMPLE_K_MAX + SAMPLE_K_MAX;

    if (temp < 1e-6f) {
        float lmx = -1e30f; int lidx = 0;
        for (int j = tid; j < v; j += nthr) { float val = b2f(row[j]); if (val > lmx) { lmx = val; lidx = j; } }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) { token_ids[lane] = (int)red[1]; qprobs[lane] = 1.0f; }
        return;
    }

    float inv_temp = 1.0f / temp;
    for (int s = 0; s < topk; s++) {
        float lmx = -1e30f; int lidx = -1;
        for (int j = tid; j < v; j += nthr) { float val = b2f(row[j]); if (val > lmx) { lmx = val; lidx = j; } }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) { topv[s] = red[0] * inv_temp; topi[s] = (int)red[1]; row[(int)red[1]] = f2b(-1e30f); }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = topv[0];
        float probs[SAMPLE_K_MAX];
        for (int j = 0; j < topk; j++) { probs[j] = __expf(topv[j] - mx); }
        int eff_k = topk;
        if (minp > 0.0f) {
            eff_k = 1;
            while (eff_k < topk && probs[eff_k] >= minp) eff_k++;
        }
        float sum = 0.0f;
        for (int j = 0; j < eff_k; j++) { sum += probs[j]; }
        float cum = 0.0f; int nc = eff_k - 1;
        for (int j = 0; j < eff_k; j++) { cum += probs[j]; if (cum >= topp * sum) { nc = j; break; } }
        unsigned int s = seeds[lane];
        s = s * 1664525u + 1013904223u;
        float r = (s >> 8) * (1.0f / 16777216.0f);
        r *= cum;
        float acc = 0.0f; int chosen = topi[nc]; int chosen_j = nc;
        for (int j = 0; j <= nc; j++) { acc += probs[j]; if (r < acc) { chosen = topi[j]; chosen_j = j; break; } }
        token_ids[lane] = chosen;
        qprobs[lane] = probs[chosen_j] / cum;
    }
}

// spec_verify_b: per-column (grid=verify-depth) target-distribution logic for stochastic MTP.
// One block per verify column j. Computes the nucleus-normalized target distribution p_j, then:
//   for j < depth-1: writes p_of_draft[j] = p_j(draft_tokens[j]) and resid_tok[j] = sample from p_j
//                    with the drafted token's mass zeroed (pragmatic residual).
//   for j == depth-1: writes bonus_tok = sample from full p_j.
// resid_tok is [depth]: columns 0..depth-2 hold the residual resample for each drafted position,
// and column depth-1 holds the all-accepted BONUS token. Folding the bonus in here (rather than a
// separate scalar buffer) saves an allocation and a device->host readback on every decode step.
// NOTE: `logits` is DESTRUCTIVE — the top-k selection masks each chosen entry to -inf in place, so
// the caller must not read the logits afterwards (verify_forward_sample releases them immediately).
// It previously took logits as const and, unable to mask, re-scanned the already-picked list for
// every vocab element on every pass: O(topk^2 * vocab) ~ 50M comparisons vs sample_b's O(topk*vocab).
// That cost ~10 ms/step -- as much as the GDN rollback, draft and re-prime combined -- purely
// because of the const. Masking in place makes it identical in cost (and in nucleus) to sample_b.
extern "C" __global__ void __launch_bounds__(256) spec_verify_b(
    float* p_of_draft, int* resid_tok,
    __nv_bfloat16* logits, const int* draft_tokens, const float* min_ps,
    const float* temps, const int* top_ks, const float* top_ps, const unsigned int* seeds,
    int v, int depth) {
    const int j = blockIdx.x;
    if (j >= depth) return;
    const __nv_bfloat16* col = logits + (long long)j * v;
    const float temp = temps[j];
    int topk = top_ks[j];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    const float topp = top_ps[j];
    const float minp = min_ps ? min_ps[j] : 0.0f;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[SAMPLE_K_MAX];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    __shared__ float probs_sh[SAMPLE_K_MAX];

    const int k_req = (temp < 1e-6f) ? 1 : topk;
    radix_topk_bf16_sh(col, v, 0, k_req, cands, hist, sub_hist, sh_wcnt, sh_meta);
    if (threadIdx.x == 0) {
        spec_verify_from_sorted_cands(p_of_draft, resid_tok, j, depth, cands, probs_sh, nullptr,
            draft_tokens, nullptr, temp, topk, topp, minp, seeds[j]);
    }
}

extern "C" __global__ void __launch_bounds__(256) spec_verify_realq_b(
    float* p_of_draft, int* resid_tok,
    __nv_bfloat16* logits, const int* draft_tokens, const float* min_ps,
    const unsigned long long* cand,
    const float* temps, const int* top_ks, const float* top_ps, const unsigned int* seeds,
    int v, int depth_packed) {
    const int is_tree2 = (depth_packed >> 30) & 1;
    const int ck_raw   = (depth_packed >> 16) & 0x3FFF;
    const int cand_k   = ck_raw ? ck_raw : 16;
    const int depth    = depth_packed & 0xFFFF;
    const int j = blockIdx.x;
    if (j >= depth) return;
    const __nv_bfloat16* col = logits + (long long)j * v;
    const float temp = temps[j];
    int topk = top_ks[j];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    const float topp = top_ps[j];
    const float minp = min_ps ? min_ps[j] : 0.0f;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[SAMPLE_K_MAX];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    __shared__ float probs_sh[SAMPLE_K_MAX];
    __shared__ float resid_sh[SAMPLE_K_MAX];

    const int k_req = (temp < 1e-6f) ? 1 : topk;
    radix_topk_bf16_sh(col, v, 0, k_req, cands, hist, sub_hist, sh_wcnt, sh_meta);
    if (threadIdx.x == 0) {
        spec_verify_from_sorted_cands(p_of_draft, resid_tok, j, depth, cands, probs_sh, resid_sh,
            draft_tokens, cand, temp, topk, topp, minp, seeds[j], cand_k, is_tree2);
    }
}

// ---- Phase Q3 / Q4: Sun et al. Exact Block Verification (arXiv 2403.10444 Alg. 2) ----
// Step 1: `spec_verify_dist_b` writes each verify column's normalized target nucleus distribution
//         `dist_packed[j * SAMPLE_K_MAX + s] = ((u64)f32_bits(val) << 32) | (u64)tok_id` and
//         `dist_n[j]` (100% CUDA-graph safe, 0 .local spills, single logits scan!).
//         For `temp < 1e-6f` (greedy): stores raw logits for top `k_req` (1 in exact mode, up to
//         `accept_top_k` in opt-in `--spec-profile fast` mode); `dist_packed[0]` is exact argmax.
//         For `temp >= 1e-6f` (sampled): stores exact normalized nucleus probabilities `P_j(x)`.
__device__ __forceinline__ void spec_verify_dist_from_sorted_cands(
    unsigned long long* __restrict__ dist_packed,
    int* __restrict__ dist_n,
    int j,
    const unsigned long long* cands,
    float* probs_sh,
    float temp, int topk, float topp, float minp, int gk)
{
    unsigned long long* out_row = dist_packed + (long long)j * SAMPLE_K_MAX;
    if (temp < 1e-6f) {
        int cnt = 0;
        for (int s = 0; s < gk; ++s) {
            const unsigned long long pk = cands[s];
            if (pk == 0ULL) break;
            const float raw = okey_to_f32((unsigned)(pk >> 32));
            if (raw <= -1e30f) break;
            const unsigned tid_s = 0xFFFFFFFFu - (unsigned)(pk & 0xFFFFFFFFu);
            out_row[cnt++] = ((unsigned long long)__float_as_uint(raw) << 32) | (unsigned long long)tid_s;
        }
        if (cnt == 0) {
            out_row[0] = ((unsigned long long)__float_as_uint(0.0f) << 32) | 0ULL;
            cnt = 1;
        }
        dist_n[j] = cnt;
        return;
    }
    const float inv_temp = 1.0f / temp;
    int valid_k = 0;
    float mx = -1e30f;
    for (int s = 0; s < topk; ++s) {
        const unsigned long long pk = cands[s];
        if (pk == 0ULL) break;
        const float raw = okey_to_f32((unsigned)(pk >> 32));
        if (raw <= -1e30f) break;
        const float sv = raw * inv_temp;
        if (valid_k == 0) mx = sv;
        probs_sh[valid_k++] = sv;
    }
    if (valid_k < 1) {
        out_row[0] = ((unsigned long long)__float_as_uint(1.0f) << 32) | 0ULL;
        dist_n[j] = 1;
        return;
    }
    for (int s = 0; s < valid_k; ++s) probs_sh[s] = __expf(probs_sh[s] - mx);
    int eff_k = valid_k;
    if (minp > 0.0f) {
        eff_k = 1;
        while (eff_k < valid_k && probs_sh[eff_k] >= minp) eff_k++;
    }
    float sum = 0.0f;
    for (int s = 0; s < eff_k; ++s) sum += probs_sh[s];
    float cum = 0.0f; int nc = eff_k - 1;
    for (int s = 0; s < eff_k; ++s) { cum += probs_sh[s]; if (cum >= topp * sum) { nc = s; break; } }
    const float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 0.0f;
    for (int s = 0; s <= nc; ++s) {
        const unsigned tid_s = 0xFFFFFFFFu - (unsigned)(cands[s] & 0xFFFFFFFFu);
        const float ps = probs_sh[s] * inv_cum;
        out_row[s] = ((unsigned long long)__float_as_uint(ps) << 32) | (unsigned long long)tid_s;
    }
    dist_n[j] = nc + 1;
}

extern "C" __global__ void __launch_bounds__(256) spec_verify_dist_b(
    unsigned long long* __restrict__ dist_packed,
    int* __restrict__ dist_n,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ min_ps,
    const float* __restrict__ temps,
    const int* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    int v, int depth_k_packed)
{
    const int depth = depth_k_packed & 0xFFFF;
    const int greedy_k_opt = (depth_k_packed >> 16) & 0xFF;
    const int j = blockIdx.x;
    if (j >= depth) return;
    const __nv_bfloat16* col = logits + (long long)j * v;
    const float temp = temps[j];
    int topk = top_ks[j];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    const float topp = top_ps[j];
    const float minp = min_ps ? min_ps[j] : 0.0f;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[SAMPLE_K_MAX];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];
    __shared__ float probs_sh[SAMPLE_K_MAX];

    const int gk = (greedy_k_opt > 1 && greedy_k_opt <= SAMPLE_K_MAX) ? greedy_k_opt : 1;
    const int k_req = (temp < 1e-6f) ? gk : topk;
    radix_topk_bf16_sh(col, v, 0, k_req, cands, hist, sub_hist, sh_wcnt, sh_meta);
    if (threadIdx.x == 0) {
        spec_verify_dist_from_sorted_cands(dist_packed, dist_n, j, cands, probs_sh, temp, topk, topp, minp, gk);
    }
}

__device__ __forceinline__ float spec_u01_hash(unsigned seed, unsigned salt) {
    unsigned x = seed ^ (salt * 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float spec_cand_q_of(
    const unsigned long long* cand, int col, int cand_k, int tok)
{
    if (!cand) return 0.0f;
    const unsigned long long* row = cand + (long long)col * cand_k;
    for (int k = 0; k < cand_k; ++k) {
        const unsigned long long pair = row[k];
        if ((int)(pair & 0xffffffffull) == tok) {
            return __uint_as_float((unsigned)(pair >> 32));
        }
    }
    return 0.0f;
}

// Step 2: `spec_block_verify_b` — 1 warp (32 threads) per lane!
//         Default (`relax_packed == 0`): 100% EXACT Sun et al. (2024) Algorithm 2 for sampled
//         lanes (`temp >= 1e-6f`) and 100% EXACT argmax match for greedy lanes (`temp < 1e-6f`).
//         Opt-in `--spec-profile fast` (`relax_packed != 0`): supports bounded-KL
//         relaxed accept (`accept_top_k / accept_margin` on greedy, `accept_soft / soft_gate`
//         on sampled).
//         Grid: (n_lanes, 1, 1), Block: (32, 1, 1), 0 SMEM, 0 .local spills!
extern "C" __global__ void __launch_bounds__(32) spec_block_verify_b(
    int* __restrict__ out_nacc,
    int* __restrict__ out_term,
    const unsigned long long* __restrict__ dist_packed,
    const int* __restrict__ dist_n,
    const unsigned long long* __restrict__ cand,
    const int* __restrict__ draft_tokens,
    const float* __restrict__ temps,
    const int* __restrict__ lane_meta,   // [n_lanes * 2]: (start, len)
    const unsigned int* __restrict__ lane_seeds,
    int cand_k_lanes_packed,             // (cand_k << 16) | n_lanes
    long long relax_packed)              // 0 = 100% exact lossless!
{
    const int l = blockIdx.x;
    const int n_lanes = cand_k_lanes_packed & 0xFFFF;
    const int cand_k  = (cand_k_lanes_packed >> 16) & 0xFFFF;
    if (l >= n_lanes) return;

    const int lane = threadIdx.x & 31;
    const int start = lane_meta[2 * l];
    const int n_cols = lane_meta[2 * l + 1];
    const int extent = n_cols - 1;
    const float temp = temps[start];
    const unsigned seed_base = lane_seeds[l];

    const int accept_top_k = (int)(relax_packed & 0xFFll);
    const float accept_margin = (relax_packed != 0ll)
        ? __half2float(__ushort_as_half((unsigned short)((relax_packed >> 8) & 0xFFFFll))) : 0.0f;
    const float accept_soft = (relax_packed != 0ll)
        ? __half2float(__ushort_as_half((unsigned short)((relax_packed >> 24) & 0xFFFFll))) : 0.0f;
    const int soft_gate_k = (int)((relax_packed >> 40) & 0xFFll);
    const float soft_gate_margin = (relax_packed != 0ll)
        ? __half2float(__ushort_as_half((unsigned short)((relax_packed >> 48) & 0xFFFFll))) : 0.0f;

    // ---- Greedy path (`temp < 1e-6f`) ----
    if (temp < 1e-6f) {
        if (lane == 0) {
            int nacc = 0;
            int term = 0;
            bool rejected = false;
            for (int i = 0; i < extent; ++i) {
                const int col = start + i;
                const int d = draft_tokens[col];
                const unsigned long long* drow = dist_packed + (long long)col * SAMPLE_K_MAX;
                const int dn = dist_n[col];
                const int top0_tok = (int)(drow[0] & 0xFFFFFFFFull);
                bool ok = (d == top0_tok);
                if (!ok && accept_top_k > 1 && dn > 1) {
                    const float top0_lg = __uint_as_float((unsigned)(drow[0] >> 32));
                    const int lim = (accept_top_k < dn) ? accept_top_k : dn;
                    for (int s = 1; s < lim; ++s) {
                        if ((int)(drow[s] & 0xFFFFFFFFull) == d) {
                            const float d_lg = __uint_as_float((unsigned)(drow[s] >> 32));
                            if (top0_lg - d_lg <= accept_margin) ok = true;
                            break;
                        }
                    }
                }
                if (ok) {
                    nacc++;
                } else {
                    term = top0_tok;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const unsigned long long* lrow = dist_packed + (long long)(start + extent) * SAMPLE_K_MAX;
                term = (int)(lrow[0] & 0xFFFFFFFFull);
            }
            out_nacc[l] = nacc;
            out_term[l] = term;
        }
        return;
    }

    // ---- Helper: load two entries (s0=lane, s1=lane+32) of column `col`'s nucleus ----
    auto load_col = [&](int col, int& t0, float& p0, int& t1, float& p1) -> int {
        const int n = dist_n[col];
        const unsigned long long* row = dist_packed + (long long)col * SAMPLE_K_MAX;
        if (lane < n) {
            const unsigned long long pk = row[lane];
            t0 = (int)(pk & 0xFFFFFFFFull);
            p0 = __uint_as_float((unsigned)(pk >> 32));
        } else {
            t0 = -1; p0 = 0.0f;
        }
        if (lane + 32 < n) {
            const unsigned long long pk = row[lane + 32];
            t1 = (int)(pk & 0xFFFFFFFFull);
            p1 = __uint_as_float((unsigned)(pk >> 32));
        } else {
            t1 = -1; p1 = 0.0f;
        }
        return n;
    };

    auto lookup_pd = [&](int col, int d) -> float {
        int t0, t1; float p0, p1;
        load_col(col, t0, p0, t1, p1);
        const unsigned h0 = __ballot_sync(0xFFFFFFFFu, t0 == d);
        if (h0) return __shfl_sync(0xFFFFFFFFu, p0, __ffs(h0) - 1);
        const unsigned h1 = __ballot_sync(0xFFFFFFFFu, t1 == d);
        if (h1) return __shfl_sync(0xFFFFFFFFu, p1, __ffs(h1) - 1);
        return 0.0f;
    };

    // ---- Sampled path (`temp >= 1e-6f`) ----
    int tau = 0;
    float p_tau = 1.0f;
    const bool use_soft = (accept_soft > 0.0f);

    if (!use_soft) {
        // 100% EXACT Sun et al. (arXiv 2403.10444, Algorithm 2) Optimal Block Verification!
        float p = 1.0f;
        for (int i = 1; i <= extent; ++i) {
            const int col = start + i - 1;
            const int d = draft_tokens[col];
            const float pd = lookup_pd(col, d);
            const float qd = cand ? spec_cand_q_of(cand, col, cand_k, d) : 1.0f;
            p = (qd > 0.0f) ? fminf(p * pd / qd, 1.0f) : 0.0f;

            float threshold = p;
            if (i < extent) {
                const int ncol = start + i;
                int nt0, nt1; float np0, np1;
                load_col(ncol, nt0, np0, nt1, np1);
                float ex = 0.0f;
                if (np0 > 0.0f) {
                    const float q0 = cand ? spec_cand_q_of(cand, ncol, cand_k, nt0)
                                          : ((nt0 == draft_tokens[ncol]) ? 1.0f : 0.0f);
                    ex += fmaxf(p * np0 - q0, 0.0f);
                }
                if (np1 > 0.0f) {
                    const float q1 = cand ? spec_cand_q_of(cand, ncol, cand_k, nt1)
                                          : ((nt1 == draft_tokens[ncol]) ? 1.0f : 0.0f);
                    ex += fmaxf(p * np1 - q1, 0.0f);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) ex += __shfl_xor_sync(0xFFFFFFFFu, ex, off);
                const float denom = ex + (1.0f - p);
                threshold = (denom > 0.0f) ? (ex / denom) : 1.0f;
            }
            const float eta = spec_u01_hash(seed_base, (unsigned)i);
            if (threshold > 0.0f && eta < threshold) {
                tau = i;
                p_tau = p;
            }
        }
    } else {
        // Opt-in `--spec-profile fast` bounded-KL gated soft sampled accept:
        // Drafts inside `(rank < soft_gate_k && ldiff <= accept_margin)` receive `exp(accept_soft)`
        // boost (`u * q(y) < exp(s) * p(y)` => KL to target <= s nats); drafts outside the gate
        // always take the exact Leviathan test (`s = 0`).
        const float soft_mult = __expf(accept_soft);
        for (int i = 0; i < extent; ++i) {
            const int col = start + i;
            const int d = draft_tokens[col];
            const float pd = lookup_pd(col, d);
            const float qd = cand ? spec_cand_q_of(cand, col, cand_k, d) : 1.0f;
            float ratio = (qd > 0.0f) ? fminf(pd / qd, 1.0f) : 0.0f;
            if (ratio < 1.0f && pd > 0.0f && qd > 0.0f) {
                bool gate_ok = true;
                if (soft_gate_k > 0) {
                    int t0, t1; float p0, p1;
                    load_col(col, t0, p0, t1, p1);
                    const float p_top0 = __shfl_sync(0xFFFFFFFFu, p0, 0);
                    const unsigned h0 = __ballot_sync(0xFFFFFFFFu, t0 == d);
                    const unsigned h1 = __ballot_sync(0xFFFFFFFFu, t1 == d);
                    const int rank = h0 ? (__ffs(h0) - 1) : (h1 ? (32 + __ffs(h1) - 1) : 999);
                    const float ldiff = (pd > 1e-12f && p_top0 > 1e-12f) ? (logf(p_top0 / pd) * temp) : 1e9f;
                    gate_ok = (rank < soft_gate_k) && (ldiff <= soft_gate_margin);
                }
                if (gate_ok) {
                    ratio = fminf((pd * soft_mult) / qd, 1.0f);
                }
            }
            const float eta = spec_u01_hash(seed_base, (unsigned)(i + 1));
            if (eta < ratio) {
                tau = i + 1;
            } else {
                break;
            }
        }
        p_tau = 1.0f;
    }

    // ---- Sample terminal token at column `start + tau` ----
    const int tcol = start + tau;
    int t0, t1; float p0, p1;
    const int nt = load_col(tcol, t0, p0, t1, p1);
    float w0 = p0, w1 = p1;
    if (tau < extent) {
        if (p0 > 0.0f) {
            const float q0 = cand ? spec_cand_q_of(cand, tcol, cand_k, t0)
                                  : ((t0 == draft_tokens[tcol]) ? 1.0f : 0.0f);
            w0 = fmaxf(p_tau * p0 - q0, 0.0f);
        }
        if (p1 > 0.0f) {
            const float q1 = cand ? spec_cand_q_of(cand, tcol, cand_k, t1)
                                  : ((t1 == draft_tokens[tcol]) ? 1.0f : 0.0f);
            w1 = fmaxf(p_tau * p1 - q1, 0.0f);
        }
    }
    // Warp prefix sum over [0..31] (`w0`) then [32..63] (`w1`).
    auto sample_from_w = [&](float a0, float a1, float u) -> int {
        float c0 = a0;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, c0, off);
            if (lane >= off) c0 += prev;
        }
        const float sum0 = __shfl_sync(0xFFFFFFFFu, c0, 31);
        float c1 = a1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, c1, off);
            if (lane >= off) c1 += prev;
        }
        const float sum1 = __shfl_sync(0xFFFFFFFFu, c1, 31);
        const float mass = sum0 + sum1;
        if (!(mass > 1e-30f)) return -1;
        const float goal = u * mass;
        const unsigned b0 = __ballot_sync(0xFFFFFFFFu, lane < nt && a0 > 0.0f && goal < c0);
        if (b0) return __shfl_sync(0xFFFFFFFFu, t0, __ffs(b0) - 1);
        const unsigned b1 = __ballot_sync(0xFFFFFFFFu, (lane + 32) < nt && a1 > 0.0f && goal < (sum0 + c1));
        if (b1) return __shfl_sync(0xFFFFFFFFu, t1, __ffs(b1) - 1);
        const unsigned pos1 = __ballot_sync(0xFFFFFFFFu, (lane + 32) < nt && a1 > 0.0f);
        if (pos1) return __shfl_sync(0xFFFFFFFFu, t1, 31 - __clz(pos1));
        const unsigned pos0 = __ballot_sync(0xFFFFFFFFu, lane < nt && a0 > 0.0f);
        if (pos0) return __shfl_sync(0xFFFFFFFFu, t0, 31 - __clz(pos0));
        return __shfl_sync(0xFFFFFFFFu, t0, 0);
    };

    const float u_term = spec_u01_hash(seed_base, 0xA5A55A5Au + (unsigned)tau);
    int chosen = sample_from_w(w0, w1, u_term);
    if (chosen < 0) chosen = sample_from_w(p0, p1, u_term);
    if (chosen < 0) chosen = __shfl_sync(0xFFFFFFFFu, t0, 0);
    if (lane == 0) {
        out_nacc[l] = tau;
        out_term[l] = chosen;
    }
}

// ---- Wave 2: Distributed Vocab-Parallel Pack + Merge Kernels (Zero Spills, 100% Bit-Exact) ----

// Greedy rank-local argmax pack: writes `out_packed[lane]` as descending packed u64.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) argmax_local_pack_b(
    unsigned long long* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ logits,
    unsigned long long voff_vloc, int batch) {
    const int lane = blockIdx.x;
    if (lane >= batch) return;
    const int v_off = (int)(voff_vloc >> 32);
    const int v_local = (int)(voff_vloc & 0xFFFFFFFFu);
    const __nv_bfloat16* row = logits + (long long)lane * v_local;
    const int tid = threadIdx.x, warp = tid >> 5, lane32 = tid & 31;
    unsigned long long best = 0ULL;
    for (int i = tid; i < v_local; i += 256) {
        const unsigned ok = bf16_to_okey(*reinterpret_cast<const unsigned short*>(row + i));
        const unsigned long long pk = pack_okey_id(ok, (unsigned)(v_off + i));
        if (pk > best) best = pk;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (o > best) best = o;
    }
    __shared__ unsigned long long wbest[8];
    if (lane32 == 0) wbest[warp] = best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gbest = wbest[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (wbest[w] > gbest) gbest = wbest[w];
        out_packed[lane] = gbest;
    }
}

// Greedy merge across `world` ranks (`gathered[r * stride_u64 + lane]`). Grid: (batch, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) argmax_merge_b(
    int* __restrict__ token_ids, const unsigned long long* __restrict__ gathered,
    int world, int stride_u64, int batch) {
    const int lane = blockIdx.x;
    if (lane >= batch || threadIdx.x != 0) return;
    unsigned long long best = 0ULL;
    for (int r = 0; r < world; ++r) {
        const unsigned long long pk = gathered[(long long)r * stride_u64 + lane];
        if (pk > best) best = pk;
    }
    token_ids[lane] = (best == 0ULL) ? 0 : (int)(0xFFFFFFFFu - (unsigned)(best & 0xFFFFFFFFu));
}

// Sampled rank-local top-K pack: writes `out_packed[lane * 64 + k]` (512 B/lane, 16-B aligned).
// `batch_gk = (greedy_k << 16) | batch` (`greedy_k <= 1` -> exact argmax top-1 for greedy rows).
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) topk64_local_pack_b(
    unsigned long long* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temps, const int* __restrict__ top_ks,
    unsigned long long voff_vloc, int batch_gk) {
    const int batch = batch_gk & 0xFFFF;
    const int gk_opt = (batch_gk >> 16) & 0xFF;
    const int lane = blockIdx.x;
    if (lane >= batch) return;
    const int v_off = (int)(voff_vloc >> 32);
    const int v_local = (int)(voff_vloc & 0xFFFFFFFFu);
    const __nv_bfloat16* row = logits + (long long)lane * v_local;
    const float temp = temps[lane];
    int topk = top_ks[lane];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    const int gk = (gk_opt > 1 && gk_opt <= SAMPLE_K_MAX) ? gk_opt : 1;
    const int k_req = (temp < 1e-6f) ? gk : topk;

    __shared__ unsigned hist[256];
    __shared__ unsigned sub_hist[256];
    __shared__ unsigned long long cands[SAMPLE_K_MAX];
    __shared__ unsigned sh_wcnt[8];
    __shared__ int sh_meta[5];

    radix_topk_bf16_sh(row, v_local, v_off, k_req, cands, hist, sub_hist, sh_wcnt, sh_meta);
    if (threadIdx.x < SAMPLE_K_MAX) {
        out_packed[(long long)lane * SAMPLE_K_MAX + threadIdx.x] = cands[threadIdx.x];
    }
}

// Merge `world <= 8` ranks' `[batch][64]` packed candidates -> bit-exact `sample_b`.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) sample_merge_b(
    int* __restrict__ token_ids, const unsigned long long* __restrict__ gathered,
    const float* temps, const int* top_ks, const float* top_ps, const float* min_ps, const unsigned int* seeds,
    int world, int batch) {
    const int lane = blockIdx.x;
    if (lane >= batch) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[512];
    __shared__ float probs_sh[SAMPLE_K_MAX];
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 6, k = i & 63;
        pool[i] = (r < world) ? gathered[((long long)r * batch + lane) * SAMPLE_K_MAX + k] : 0ULL;
    }
    __syncthreads();
    bitonic_sort_desc_u64<512>(pool);
    if (tid == 0) {
        int topk = top_ks[lane];
        if (topk < 1) topk = 1;
        if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
        token_ids[lane] = sample_from_sorted_cands(pool, probs_sh, temps[lane], topk,
            top_ps[lane], min_ps ? min_ps[lane] : 0.0f, seeds[lane]);
    }
}

// Merge `world <= 8` ranks' `[depth][64]` packed candidates -> bit-exact `spec_verify_b`.
// Grid: (depth, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) spec_verify_merge_b(
    float* p_of_draft, int* resid_tok,
    const unsigned long long* __restrict__ gathered, const int* draft_tokens, const float* min_ps,
    const float* temps, const int* top_ks, const float* top_ps, const unsigned int* seeds,
    int world, int depth) {
    const int j = blockIdx.x;
    if (j >= depth) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[512];
    __shared__ float probs_sh[SAMPLE_K_MAX];
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 6, k = i & 63;
        pool[i] = (r < world) ? gathered[((long long)r * depth + j) * SAMPLE_K_MAX + k] : 0ULL;
    }
    __syncthreads();
    bitonic_sort_desc_u64<512>(pool);
    if (tid == 0) {
        int topk = top_ks[j];
        if (topk < 1) topk = 1;
        if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
        spec_verify_from_sorted_cands(p_of_draft, resid_tok, j, depth, pool, probs_sh, nullptr,
            draft_tokens, nullptr, temps[j], topk, top_ps[j], min_ps ? min_ps[j] : 0.0f, seeds[j]);
    }
}

// Merge `world <= 8` ranks' `[depth][64]` packed candidates -> bit-exact `spec_verify_realq_b`.
// Grid: (depth, 1, 1), Block: (256, 1, 1). 12 args.
extern "C" __global__ void __launch_bounds__(256) spec_verify_realq_merge_b(
    float* p_of_draft, int* resid_tok,
    const unsigned long long* __restrict__ gathered, const int* draft_tokens, const float* min_ps,
    const unsigned long long* cand,
    const float* temps, const int* top_ks, const float* top_ps, const unsigned int* seeds,
    int world, int depth_packed) {
    const int is_tree2 = (depth_packed >> 30) & 1;
    const int ck_raw   = (depth_packed >> 16) & 0x3FFF;
    const int cand_k   = ck_raw ? ck_raw : 16;
    const int depth    = depth_packed & 0xFFFF;
    const int j = blockIdx.x;
    if (j >= depth) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[512];
    __shared__ float probs_sh[SAMPLE_K_MAX];
    __shared__ float resid_sh[SAMPLE_K_MAX];
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 6, k = i & 63;
        pool[i] = (r < world) ? gathered[((long long)r * depth + j) * SAMPLE_K_MAX + k] : 0ULL;
    }
    __syncthreads();
    bitonic_sort_desc_u64<512>(pool);
    if (tid == 0) {
        int topk = top_ks[j];
        if (topk < 1) topk = 1;
        if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
        spec_verify_from_sorted_cands(p_of_draft, resid_tok, j, depth, pool, probs_sh, resid_sh,
            draft_tokens, cand, temps[j], topk, top_ps[j], min_ps ? min_ps[j] : 0.0f, seeds[j], cand_k, is_tree2);
    }
}

// Merge `world <= 8` ranks' `[depth][64]` packed candidates -> bit-exact `spec_verify_dist_b`
// (enables Sun Exact Block Verification and opt-in `--spec-profile fast` relaxed accept on TP=2..8!).
// Grid: (depth, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) spec_verify_dist_merge_b(
    unsigned long long* __restrict__ dist_packed,
    int* __restrict__ dist_n,
    const unsigned long long* __restrict__ gathered,
    const float* __restrict__ min_ps,
    const float* __restrict__ temps,
    const int* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    int world, int depth_k_packed) {
    const int depth = depth_k_packed & 0xFFFF;
    const int greedy_k_opt = (depth_k_packed >> 16) & 0xFF;
    const int j = blockIdx.x;
    if (j >= depth) return;
    const int tid = threadIdx.x;
    __shared__ unsigned long long pool[512];
    __shared__ float probs_sh[SAMPLE_K_MAX];
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 6, k = i & 63;
        pool[i] = (r < world) ? gathered[((long long)r * depth + j) * SAMPLE_K_MAX + k] : 0ULL;
    }
    __syncthreads();
    bitonic_sort_desc_u64<512>(pool);
    if (tid == 0) {
        int topk = top_ks[j];
        if (topk < 1) topk = 1;
        if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
        const int gk = (greedy_k_opt > 1 && greedy_k_opt <= SAMPLE_K_MAX) ? greedy_k_opt : 1;
        spec_verify_dist_from_sorted_cands(dist_packed, dist_n, j, pool, probs_sh,
            temps[j], topk, top_ps[j], min_ps ? min_ps[j] : 0.0f, gk);
    }
}

// df2_topk20_dump_b: S5F3 — dump-only. For every verify column j (the target distribution at
// position pos+1+j), compute the top-k-20 selection + softmax + top-p nucleus EXACTLY as
// spec_verify_b / spec_verify_realq_b do, and write the (token, renorm-p) table to
// `table_out[j * 20 + s]` packed as `(p_bits << 32) | tok` (renorm p = probs[s]/cum inside the
// nucleus, 0 outside). The selection runs on a per-column COPY of the logits (the scratch), so
// the original logits stay pristine for the verify kernel that follows. The offline analysis
// cross-checks p_of_draft against this table (the S3 p-fidelity check) and uses the table to
// score arbitrary tokens (the oracle-replay drafts). Writes nothing when the column is greedy
// (temp < 1e-6 — the target is a point mass; the analysis handles that case from p_of_draft).
extern "C" __global__ void df2_topk20_dump_b(
    unsigned long long* table_out,
    __nv_bfloat16* col_scratch,
    const __nv_bfloat16* logits,
    const float* temps, const int* top_ks, const float* top_ps, const float* min_ps,
    int v, int depth) {
    int j = blockIdx.x;
    if (j >= depth) return;
    int tid = threadIdx.x;
    int nthr = blockDim.x;
    const __nv_bfloat16* col = logits + (long long)j * v;
    __nv_bfloat16* scr = col_scratch + (long long)j * v;
    float temp = temps[j];
    int topk = top_ks[j];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    if (topk > 20) topk = 20;      // the dump table is 20 wide (the protocol's k20)
    float topp = top_ps[j];
    float minp = min_ps ? min_ps[j] : 0.0f;

    // Copy the column (bit-identical values; the selection then masks the copy).
    for (int k = tid; k < v; k += nthr) { scr[k] = col[k]; }
    __syncthreads();

    extern __shared__ float sh[];
    float* topv = sh;
    int*   topi = (int*)(sh + SAMPLE_K_MAX);
    float* red  = sh + SAMPLE_K_MAX + SAMPLE_K_MAX;

    // Greedy column: nothing to dump (point mass — the analysis reads p_of_draft).
    if (temp < 1e-6f) { if (tid == 0) table_out[j * 20] = 0ull; return; }

    float inv_temp = 1.0f / temp;
    for (int s = 0; s < topk; s++) {
        float lmx = -1e30f; int lidx = -1;
        for (int k = tid; k < v; k += nthr) {
            float val = b2f(scr[k]); if (val > lmx) { lmx = val; lidx = k; }
        }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) {
            topv[s] = red[0] * inv_temp;
            topi[s] = (int)red[1];
            scr[(int)red[1]] = f2b(-1e30f);   // mask so the next pass skips it (same as spec_verify_b)
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = topv[0];
        float probs[SAMPLE_K_MAX];
        for (int s = 0; s < topk; s++) { probs[s] = __expf(topv[s] - mx); }
        int eff_k = topk;
        if (minp > 0.0f) {
            eff_k = 1;
            while (eff_k < topk && probs[eff_k] >= minp) eff_k++;
        }
        float sum = 0.0f;
        for (int s = 0; s < eff_k; s++) { sum += probs[s]; }
        float cum = 0.0f; int nc = eff_k - 1;
        for (int s = 0; s < eff_k; s++) { cum += probs[s]; if (cum >= topp * sum) { nc = s; break; } }
        for (int s = 0; s < topk; s++) {
            float p = (s <= nc) ? probs[s] / cum : 0.0f;
            unsigned long long word = ((unsigned long long)__float_as_uint(p) << 32)
                                    | (unsigned)topi[s];
            table_out[j * 20 + s] = word;
        }
        if (topk < 20) {
            for (int s = topk; s < 20; s++) { table_out[j * 20 + s] = 0ull; }
        }
    }
}

// f32 twin of spec_verify_b for hy_v3's `enable_lm_head_fp32` contract: IDENTICAL nucleus selection,
// p_of_draft, residual-resample and bonus logic (same top-k passes, same in-place masking, same LCG
// draws) but over the UNROUNDED fp32 logits — a bf16 round of the column perturbs near-tie selections
// and the p(x)/q(x) accept ratio, which at temp>0 is a measurable distribution bias. `logits` stays
// DESTRUCTIVE (masked in place); verify_forward_sample releases the buffer immediately, as before.
extern "C" __global__ void spec_verify_f32_b(
    float* p_of_draft, int* resid_tok,
    float* logits, const int* draft_tokens, const float* min_ps,
    const float* temps, const int* top_ks, const float* top_ps, const unsigned int* seeds,
    int v, int depth) {
    int j = blockIdx.x;
    if (j >= depth) return;
    int tid = threadIdx.x;
    int nthr = blockDim.x;
    float* col = logits + (long long)j * v;
    float temp = temps[j];
    int topk = top_ks[j];
    if (topk < 1) topk = 1;
    if (topk > SAMPLE_K_MAX) topk = SAMPLE_K_MAX;
    float topp = top_ps[j];
    float minp = min_ps ? min_ps[j] : 0.0f;

    extern __shared__ float sh[];
    float* topv = sh;
    int*   topi = (int*)(sh + SAMPLE_K_MAX);
    float* red  = sh + SAMPLE_K_MAX + SAMPLE_K_MAX;

    // Greedy path: target is a point mass at the argmax.
    if (temp < 1e-6f) {
        float lmx = -1e30f; int lidx = 0;
        for (int k = tid; k < v; k += nthr) { float val = col[k]; if (val > lmx) { lmx = val; lidx = k; } }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) {
            int argmax_tok = (int)red[1];
            if (j < depth - 1) {
                p_of_draft[j] = (argmax_tok == draft_tokens[j]) ? 1.0f : 0.0f;
            }
            resid_tok[j] = argmax_tok;   // j == depth-1 => the bonus slot
        }
        return;
    }

    // Stochastic path: top-k → softmax → top-p nucleus. Selection is identical to sample_f32_b's,
    // in-place mask included, so the two kernels agree on the nucleus by construction.
    float inv_temp = 1.0f / temp;
    for (int s = 0; s < topk; s++) {
        float lmx = -1e30f; int lidx = -1;
        for (int k = tid; k < v; k += nthr) {
            float val = col[k]; if (val > lmx) { lmx = val; lidx = k; }
        }
        red[2*tid] = lmx; red[2*tid+1] = (float)lidx;
        __syncthreads();
        for (int s2 = nthr/2; s2 > 0; s2 >>= 1) {
            if (tid < s2 && red[2*(tid+s2)] > red[2*tid]) { red[2*tid] = red[2*(tid+s2)]; red[2*tid+1] = red[2*(tid+s2)+1]; }
            __syncthreads();
        }
        if (tid == 0) {
            topv[s] = red[0] * inv_temp;
            topi[s] = (int)red[1];
            col[(int)red[1]] = -1e30f;   // mask so the next pass skips it
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = topv[0];
        float probs[SAMPLE_K_MAX];
        for (int s = 0; s < topk; s++) { probs[s] = __expf(topv[s] - mx); }
        int eff_k = topk;
        if (minp > 0.0f) {
            eff_k = 1;
            while (eff_k < topk && probs[eff_k] >= minp) eff_k++;
        }
        float sum = 0.0f;
        for (int s = 0; s < eff_k; s++) { sum += probs[s]; }
        float cum = 0.0f; int nc = eff_k - 1;
        for (int s = 0; s < eff_k; s++) { cum += probs[s]; if (cum >= topp * sum) { nc = s; break; } }

        if (j < depth - 1) {
            int draft_tok = draft_tokens[j];
            float p_draft = 0.0f;
            int draft_idx = -1;
            for (int s = 0; s <= nc; s++) {
                if (topi[s] == draft_tok) { draft_idx = s; p_draft = probs[s] / cum; break; }
            }
            p_of_draft[j] = p_draft;

            // Resample from residual (p \ {draft}) — pragmatic variant: zero out draft's mass.
            unsigned int sr = seeds[j];
            sr = sr * 1664525u + 1013904223u;
            float ru = (sr >> 8) * (1.0f / 16777216.0f);

            float resid_cum = (draft_idx >= 0) ? cum - probs[draft_idx] : cum;
            if (resid_cum <= 0.0f) {
                // All nucleus mass on the draft token → fall back to full distribution.
                resid_cum = cum; ru *= cum;
                float acc = 0.0f; int chosen = topi[nc];
                for (int s = 0; s <= nc; s++) { acc += probs[s]; if (ru < acc) { chosen = topi[s]; break; } }
                resid_tok[j] = chosen;
            } else {
                ru *= resid_cum;
                float acc = 0.0f; int chosen = topi[nc];
                for (int s = 0; s <= nc; s++) {
                    if (s == draft_idx) continue;
                    acc += probs[s];
                    if (ru < acc) { chosen = topi[s]; break; }
                }
                resid_tok[j] = chosen;
            }
        } else {
            // Bonus column: sample from full target p_{depth-1}.
            unsigned int sb = seeds[j];
            sb = sb * 1664525u + 1013904223u;
            float rb = (sb >> 8) * (1.0f / 16777216.0f);
            rb *= cum;
            float acc = 0.0f; int chosen = topi[nc];
            for (int s = 0; s <= nc; s++) { acc += probs[s]; if (rb < acc) { chosen = topi[s]; break; } }
            resid_tok[j] = chosen;   // j == depth-1 => the bonus slot
        }
    }
}

// Zero-bounce GPU-direct candidate pack into GpuModel::sv_cand (eliminates per-step CPU
// cand_tok/cand_q pack + 8 KB H2D upload on both Chain and Tree-2 real-q verify).
extern "C" __global__ void __launch_bounds__(256) pack_df2_cand_b(
    unsigned long long* __restrict__ sv_cand,
    const unsigned int* __restrict__ walk_tok,
    const float* __restrict__ walk_q,
    int dst_col_off, int src_elem_off, int n_cols, int cand_k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_cols * cand_k;
    if (idx < total) {
        const unsigned int tok = walk_tok[src_elem_off + idx];
        const unsigned int qbits = __float_as_uint(walk_q[src_elem_off + idx]);
        sv_cand[(long long)dst_col_off * cand_k + idx] =
            ((unsigned long long)qbits << 32) | (unsigned long long)tok;
    }
}

// ===================== QUALITY EVALUATION =====================
// Per-position negative log-likelihood of a target token: nll = -(logit[t] - max - log(sum exp)).
// One block per position; the full-vocab softmax stays on device so the [vocab, N] logits never
// have to cross to the host (at 248k vocab that would be ~0.5 GB per window).
extern "C" __global__ void nll_b(float* out, const __nv_bfloat16* logits, const int* targets,
                                 int v, int n) {
    int j = blockIdx.x;
    if (j >= n) return;
    int tid = threadIdx.x, nthr = blockDim.x;
    const __nv_bfloat16* col = logits + (long long)j * v;
    extern __shared__ float red[];

    float mx = -1e30f;
    for (int k = tid; k < v; k += nthr) mx = fmaxf(mx, b2f(col[k]));
    red[tid] = mx;
    __syncthreads();
    for (int s = nthr >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();

    float sm = 0.0f;
    for (int k = tid; k < v; k += nthr) sm += __expf(b2f(col[k]) - mx);
    red[tid] = sm;
    __syncthreads();
    for (int s = nthr >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        int t = targets[j];
        float lt = b2f(col[t]);
        out[j] = -(lt - mx - __logf(red[0]));
    }
}

// ===================== FUSED DEQUANT GEMV (the quantized decode critical path) =====================
//
// These are `gemm_binv_b` with the weight read swapped for packed 4-bit / 8-bit + inline dequant.
// Decode is a bandwidth-bound GEMV (N <= 16, zero arithmetic intensity), so CUDA cores dequantizing
// in registers hit the same roofline tensor cores would — the FP4 tensor cores are a prefill lever,
// not a decode one, and are deliberately not used here.
//
// EVERY constraint that made gemm_binv_b work carries over, and two bite harder:
//
//  1. BATCH-INVARIANT. One block per output row m; each thread owns a fixed strided slice of K;
//     fixed-shape tree reduce. N must never change the reduction order, or column 0 stops matching a
//     single-token decode and greedy-MTP losslessness silently dies. Dequant is a pure per-element
//     function, so it cannot break this — provided no N-dependent tiling is added.
//
//  2. COMPILE-TIME N, or ptxas spills `acc[]` to LOCAL memory and the entire bandwidth win is lost.
//     This is the bug that cost this project the most (see AGENTS.md §4.1): a runtime-indexed
//     per-thread array cannot be register-allocated, and the resulting load/store traffic scales with
//     N while the weight read does not. The nibble-unpack loop must also be fully unrolled.
//     GATE: `-Xptxas -v` must report `0 bytes stack frame` for both kernels.

// E2M1 decode, ARITHMETIC — deliberately not a __constant__ lookup table.
//
// A 16-entry __constant__ LUT is the obvious way to write this and it is a trap: constant memory is
// optimized for BROADCAST (all threads in a warp reading the same address). Here every thread decodes
// a different nibble, so the access diverges and the constant cache serializes it into one
// transaction per distinct address — up to 8-way, on the hottest line of the kernel. Measured: the
// LUT version delivered only 1.15x over bf16 where the bytes promised ~3x.
//
// A per-thread `const float lut[8]` indexed dynamically is worse still: it cannot be
// register-allocated and lands in LOCAL memory (see AGENTS.md §4.1).
//
// So: build the value from the bits. E2M1 is s|ee|m with magnitudes {0,.5,1,1.5,2,3,4,6}:
//   e == 0 -> 0.5*m                       (0, 0.5)
//   e >  0 -> (1 + 0.5*m) * 2^(e-1)       (1,1.5 | 2,3 | 4,6)
__device__ __forceinline__ float e2m1_f(uint8_t c) {
    unsigned e    = (c >> 1) & 0x3u;
    unsigned m    = c & 0x1u;
    unsigned sign = (unsigned)(c & 0x8) << 28;
    // e>0: f32 exponent = e + 126 (E2M1 bias 1 -> f32 bias 127), mantissa bit -> bit 22.
    //   e=1: 1.0/1.5   e=2: 2.0/3.0   e=3: 4.0/6.0
    // e=0: 0 or 0.5 (0x3F000000).
    unsigned bits = e ? (sign | ((e + 126u) << 23) | (m << 22))
                      : (sign | (m ? 0x3F000000u : 0u));
    return __uint_as_float(bits);
}

// E4M3 -> f32 by BIT SURGERY, not arithmetic.
//
// E4M3 is a float (never integer-cast it — that was the old prototype's core bug), but the naive
// decode reaches for exp2f/powf, and a transcendental on the hot path is brutal: it is what made the
// byte-granular mapping (which decodes the scale 8x more often) *slower* than a worse-utilised one.
// Both formats are IEEE-shaped, so the conversion is just a re-lay of the exponent and mantissa
// fields: E4M3 has bias 7 and 3 mantissa bits, f32 has bias 127 and 23.
__device__ __forceinline__ float e4m3_f(uint8_t b) {
    unsigned sign = (unsigned)(b & 0x80) << 24;
    int      e    = (b >> 3) & 0x0F;
    unsigned m    = (unsigned)(b & 0x07);
    if (e == 0) {                                   // subnormal: m * 2^-9
        float v = (float)m * 0.001953125f;          // 2^-9
        return (b & 0x80) ? -v : v;
    }
    unsigned bits = sign | ((unsigned)(e - 7 + 127) << 23) | (m << 20);
    return __uint_as_float(bits);
}

// UE8M0 -> f32: 2^(b-127), an exact power of two (dsv4_load::e8m0_to_f32's device twin).
// Plain `b<<23` covers b in [1,254]; b=0 means 2^-127, an f32 SUBNORMAL (0x00400000), not 0.0.
// 0xFF is NaN in the spec — the host loader asserts it never appears; here it decodes to +inf.
__device__ __forceinline__ float e8m0_f(uint8_t b) {
    return b ? __uint_as_float((unsigned)b << 23) : 0x1p-127f;
}

// e4m3 encoder (round-to-nearest-even, saturate to ±448, the exact inverse of e4m3_f for every
// representable value — pack/unpack of a previously-representable input is identity).
__device__ __forceinline__ uint8_t f32_to_e4m3(float f) {
    const unsigned b = __float_as_uint(f);
    const unsigned sgn = (b >> 24) & 0x80;
    const float a = fabsf(f);
    if (a != a) return (uint8_t)(sgn | 0x7F);        // NaN -> max NaN pattern
    if (a >= 448.0f) return (uint8_t)(sgn | 0x7E);   // saturate to max 448
    if (a == 0.0f) return (uint8_t)sgn;
    // normal or subnormal: find exponent/mantissa with round-to-nearest-even on 3 mantissa bits.
    int e;
    const float m = frexpf(a, &e);                   // a = m * 2^e, m in [0.5, 1)
    // e4m3 normal range: value = (1 + m3/8) * 2^(E-7), E in [1, 15]; subnormal: m3 * 2^-9.
    if (e - 1 < -6) {                                // subnormal territory: quantum = 2^-9
        int m3 = (int)lrintf(a * 512.0f);            // / 2^-9
        if (m3 > 7) m3 = 7;                          // 8 * 2^-9 = 2^-6 rounds up to the smallest normal
        return (uint8_t)(sgn | m3);
    }
    int E = e - 1 + 7;                               // value = (1+frac) * 2^(e-1), E = e-1+7
    float frac = m * 2.0f - 1.0f;                    // in [0, 1)
    int m3 = (int)lrintf(frac * 8.0f);
    if (m3 == 8) { m3 = 0; E += 1; }                 // mantissa overflow -> next exponent
    if (E > 15) return (uint8_t)(sgn | 0x7E);
    return (uint8_t)(sgn | (E << 3) | m3);
}

// ---- Phase P0: OOM-free Chunked FP64 Teacher-Forced Prompt Logprobs (TP=1 & TP>=2) ----
// `prompt_logprobs_fp64_b`: one 256-thread CTA per row `b in [0, batch)`.
// Computes exact FP64 `log_softmax(logits[b, :])[tgt]` + exact argmax `(best_id, max_v)`
// (lowest id wins ties, matching `argmax_b`). If `targets[b] < 0`, scores `best_id` (first gen token).
// Zero `.local` spills.
extern "C" __global__ void prompt_logprobs_fp64_b(
    float* __restrict__ out_lp,
    int* __restrict__ out_argmax,
    const __nv_bfloat16* __restrict__ logits,
    const int* __restrict__ targets,
    int V,
    int batch)
{
    const int b = (int)blockIdx.x;
    if (b >= batch) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = logits + (size_t)b * (size_t)V;

    // Pass 1: exact max + lowest-id argmax (f32 matches bf16 exact ordering)
    float lmax = -3.402823466e+38f;
    int lid = 0;
    for (int j = tid; j < V; j += 256) {
        const float v = __bfloat162float(row[j]);
        if (v > lmax || (v == lmax && j < lid)) {
            lmax = v;
            lid = j;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, lid,  off);
        if (ov > lmax || (ov == lmax && oi < lid)) {
            lmax = ov;
            lid = oi;
        }
    }
    __shared__ float  s_max[8];
    __shared__ int    s_id[8];
    __shared__ double s_sum[8];
    if (lane == 0) { s_max[warp] = lmax; s_id[warp] = lid; }
    __syncthreads();
    if (tid == 0) {
        float bm = s_max[0];
        int   bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > bm || (s_max[w] == bm && s_id[w] < bi)) {
                bm = s_max[w];
                bi = s_id[w];
            }
        }
        s_max[0] = bm;
        s_id[0]  = bi;
    }
    __syncthreads();

    const double gmax = (double)s_max[0];
    double lsum = 0.0;
    for (int j = tid; j < V; j += 256) {
        const double v = (double)__bfloat162float(row[j]);
        lsum += exp(v - gmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double gsum = s_sum[0];
        for (int w = 1; w < 8; ++w) gsum += s_sum[w];
        const int best_id = s_id[0];
        out_argmax[b] = best_id;
        const int tgt = targets[b];
        const double tgt_v = (tgt >= 0 && tgt < V)
            ? (double)__bfloat162float(row[tgt])
            : gmax;
        out_lp[b] = (float)(tgt_v - gmax - log(gsum));
    }
}

// `prompt_lse_local_fp64_b`: distributed vocab-parallel twin for TP >= 2 (works for ANY world/uneven split).
// Outputs 4 doubles per row: [local_max, local_sum_exp, local_tgt_or_nan, bitcast(pack_okey_id(best))].
// Only 32 B/row gathered over RDMA (4 KiB per 128-row sub-chunk!). Zero `.local` spills.
extern "C" __global__ void prompt_lse_local_fp64_b(
    double* __restrict__ out_lse4,
    const __nv_bfloat16* __restrict__ local_logits,
    const int* __restrict__ targets,
    int v_off,
    int v_local,
    int batch)
{
    const int b = (int)blockIdx.x;
    if (b >= batch) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = local_logits + (size_t)b * (size_t)v_local;

    unsigned long long lbest = 0ULL;
    float lmax = -3.402823466e+38f;
    for (int j = tid; j < v_local; j += 256) {
        const unsigned short bits = *reinterpret_cast<const unsigned short*>(row + j);
        const unsigned ok = bf16_to_okey(bits);
        const unsigned long long pk = pack_okey_id(ok, (unsigned)(v_off + j));
        if (pk > lbest) lbest = pk;
        const float v = __bfloat162float(row[j]);
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ob = __shfl_down_sync(0xFFFFFFFFu, lbest, off);
        if (ob > lbest) lbest = ob;
        const float om = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (om > lmax) lmax = om;
    }
    __shared__ unsigned long long s_best[8];
    __shared__ float  s_max[8];
    __shared__ double s_sum[8];
    if (lane == 0) { s_best[warp] = lbest; s_max[warp] = lmax; }
    __syncthreads();
    if (tid == 0) {
        unsigned long long gb = s_best[0];
        float gm = s_max[0];
        for (int w = 1; w < 8; ++w) {
            if (s_best[w] > gb) gb = s_best[w];
            if (s_max[w] > gm) gm = s_max[w];
        }
        s_best[0] = gb;
        s_max[0]  = gm;
    }
    __syncthreads();

    const double gmax = (double)s_max[0];
    double lsum = 0.0;
    for (int j = tid; j < v_local; j += 256) {
        lsum += exp((double)__bfloat162float(row[j]) - gmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double gsum = s_sum[0];
        for (int w = 1; w < 8; ++w) gsum += s_sum[w];
        const int tgt = targets[b];
        double tgt_v = __longlong_as_double(0x7FF8000000000000LL); // quiet NaN = not owned by this rank
        if (tgt >= v_off && tgt < v_off + v_local) {
            tgt_v = (double)__bfloat162float(row[tgt - v_off]);
        }
        double* dst = out_lse4 + (size_t)b * 4u;
        dst[0] = gmax;
        dst[1] = gsum;
        dst[2] = tgt_v;
        dst[3] = __longlong_as_double((long long)s_best[0]);
    }
}



