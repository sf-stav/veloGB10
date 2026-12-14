// gpu_batch/14_qsa_indexer.cuh: qwen4_exp QSA sparse-attention indexer: key write, block keys, pooling, scoring, compaction.
// Reference: modeling_qwen4_exp.py.
// Section 14 of 15 of gpu_batch.cu: included in order by gpu_batch.cu, one translation unit; text is moved verbatim.
// ===================== qwen4_exp QSA sparse-attention indexer (Qwen4ExpTextQSAIndexer) =====================
//
// Reference (modeling_qwen4_exp.py): per full-attention layer, index_qk_proj(hidden) → q (heads×hd,
// q_layernorm (1+w), RoPE on the first rdim dims at the query position) and one RAW key (hd, cached per
// token pre-norm). The query's visible ranks [0, pc) are cut into complete blocks of `ratio` consecutive
// ranks; a block's key = k_layernorm(mean of its raw keys) with RoPE at the block-start rank; the score
// is Σ_heads relu(q_h·k_j)/√hd; the top-min(budget/ratio, nblocks) blocks plus the tail ranks
// (pc mod ratio) are the ONLY keys the layer's attention sees. Below budget+ratio-1 visible tokens every
// block is selected (dense attention is exact there — the engine keeps its dense kernels for that case).
//
// Engine mapping. Raw keys live in a per-layer `[slot][stride][hd]` bf16 cache addressed EXACTLY like
// the KV cache (write column = pos[b], slot = slot_ids[b]); block keys are recomputed on the fly from
// raw keys (four 256-B reads per block), so there is no derived cache to invalidate on an MTP rollback,
// a prefix-cache clamp or a tree compaction — whatever holds for the KV cache holds here. Selection
// runs in the SAME rank space as gqa_attn_splitk (rank r < pos_start is prefix column r; rank r >=
// pos_start is on-block ancestor `path[...]`), so a verify column's selection is a pure function of
// (its q, the committed raw keys, its ancestors) — identical to the decode at that position, which
// is what the lossless-MTP contract needs. The top-k is a deterministic radix select (ties → lowest
// block index) and the selected ranks are emitted ascending, mapped to cache columns, so the attention
// kernels below are the dense kernels with one address indirection (an identity list is bit-identical
// to the dense kernel by construction).
//
// `QsaParams` (a 64-B device struct built once per indexer at load) carries what would not fit the
// 12-argument launch cap: the rope tables, the two norm weights, eps and the geometry.
// VIS-3: per-slot indexer mrope (image requests on the EXL3 engine). A pooled block key starting at KV
// position p of slot s is roped at row rmap[s * max_pos + p] inside the slot's prompt (p < rplen[s]),
// p + rdelta[s] past it; rows >= max_pos index the slot's image-row tables mcos/msin ([rows][rdim],
// QsaParams.cos_t's layout). QsaParams.mr == nullptr (the NVFP4 engine; any text-only build) = off.
struct QsaMrope {
    const int* rmap;
    const int* rplen;
    const int* rdelta;
    const float* mcos;
    const float* msin;
    int nslots;
    int max_pos;
};
struct QsaParams {
    const float* cos_t;     // [max_pos][rdim] (duplicated halves, see build_rope_tables)
    const float* sin_t;
    const float* kw;        // k_layernorm weight [hd] (gemma style: scale = 1 + w)
    const float* qw;        // q_layernorm weight [hd] (unused on device; the q norm runs rmsnorm_rope_b)
    float eps;
    int hd;                 // indexer head dim (128; 32 on the tiny model)
    int heads;              // indexer query heads (4)
    int rdim;               // rotary dims (64; 16 on the tiny model)
    int ratio;              // compress ratio (4)
    int topk;               // block budget = indexer_budget / ratio (512)
    int sel_max;            // indexer_budget + ratio - 1 (2051): row pitch of the selection lists
    int pad;
    const struct QsaMrope* mr; // VIS-3: per-slot mrope (nullptr = off)
};
#define QSA_HD_MAX 128
#define QSA_HEADS_MAX 8
#define QSA_PF_QT 8            // queries per block in qsa_score_prefill_b

__device__ __forceinline__ float qsa_bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }

// rank -> cache column, gqa_attn_splitk's rule (path == nullptr => identity).
__device__ __forceinline__ int qsa_col(int rank, int pos_start, const unsigned char* path, int b) {
    if (!path || rank < pos_start) return rank;
    return pos_start + (int)path[b * MAX_VERIFY + (rank - pos_start)];
}

// 1. raw key write. keys[(slot*stride + col)*hd + d] = qk[b*pitch + k_off + d].
//    pos == nullptr: col = pos_start + b and slot 0 (prefill chain into a slot base); else col = pos[b],
//    slot = slot_ids[b] (decode / verify, base pointer = slot 0).
extern "C" __global__ void qsa_key_write_b(__nv_bfloat16* keys, const __nv_bfloat16* qk, const int* pos,
                                           const int* slot_ids, int stride, int pos_start, int pitch, int k_off,
                                           int hd, int B) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * hd) return;
    int b = (int)(idx / hd), d = (int)(idx % hd);
    int col = pos ? pos[b] : pos_start + b;
    // WP02: a slot plane holds `stride` rows — a row past it would land in the NEXT slot's plane
    // (or past the allocation for the last slot). In-range writes are unchanged.
    if (col < 0 || col >= stride) return;
    int slot = (pos && slot_ids) ? slot_ids[b] : 0;
    keys[((long long)slot * stride + col) * hd + d] = qk[(long long)b * pitch + k_off + d];
}

// FP8 twin: raw keys plain e4m3, 128 B/token/layer at hd 128, no per-row scale.
extern "C" __global__ void qsa_key_write_fp8_b(unsigned char* keys, const __nv_bfloat16* qk, const int* pos,
                                           const int* slot_ids, int stride, int pos_start, int pitch, int k_off,
                                           int hd, int B) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * hd) return;
    int b = (int)(idx / hd), d = (int)(idx % hd);
    int col = pos ? pos[b] : pos_start + b;
    if (col < 0 || col >= stride) return;
    int slot = (pos && slot_ids) ? slot_ids[b] : 0;
    keys[((long long)slot * stride + col) * hd + d] = f32_to_e4m3(b2f(qk[(long long)b * pitch + k_off + d]));
}

// Block key (warp-cooperative): mean of the `ratio` raw keys at cache rows `rows[]` (f32 sum / ratio →
// bf16, HF's `.float().mean().to(bf16)`), k_layernorm (f32 from the bf16 mean, ×(1+w), → bf16), RoPE at
// rank `pos_rope` on dims [0, rdim) (f32, → bf16). Lane owns dims [lane*DPL, lane*DPL+DPL); `sm` is a
// per-warp hd-float scratch used for the rotate-half pairing.
template<bool FP8_KEYS>
__device__ __forceinline__ void qsa_block_key_t(float* v, const void* keys_v, const long long* rows,
                                              const QsaParams* p, int pos_rope, float* sm, int lane, int slot) {
    const int hd = p->hd, DPL = hd >> 5, rdim = p->rdim, half = rdim >> 1;
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = 0.0f;
    for (int r = 0; r < p->ratio; r++) {
        if (FP8_KEYS) {
            const unsigned char* row = (const unsigned char*)keys_v + rows[r] * hd + lane * DPL;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < DPL) v[i] += e4m3_f(row[i]);
        } else {
            const __nv_bfloat16* row = (const __nv_bfloat16*)keys_v + rows[r] * hd + lane * DPL;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < DPL) v[i] += b2f(row[i]);
        }
    }
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) { v[i] = qsa_bf16r(v[i] / (float)p->ratio); ss += v[i] * v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / (float)hd + p->eps);
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) {
        v[i] = qsa_bf16r(v[i] * inv * (1.0f + p->kw[lane * DPL + i]));
        sm[lane * DPL + i] = v[i];
    }
    __syncwarp();
    const float* ct = p->cos_t + (long long)pos_rope * rdim;
    const float* st = p->sin_t + (long long)pos_rope * rdim;
    // VIS-3: the slot's mrope row for this block start (text-only slot: rplen = rdelta = 0 -> unchanged)
    const QsaMrope* mr = p->mr;
    if (mr != nullptr && slot >= 0 && slot < mr->nslots) {
        const long long idx = pos_rope < mr->rplen[slot]
            ? (long long)mr->rmap[(long long)slot * mr->max_pos + pos_rope]
            : (long long)pos_rope + mr->rdelta[slot];
        if (idx < mr->max_pos) { ct = p->cos_t + idx * rdim; st = p->sin_t + idx * rdim; }
        else { ct = mr->mcos + (idx - mr->max_pos) * rdim; st = mr->msin + (idx - mr->max_pos) * rdim; }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) {
        const int d = lane * DPL + i;
        if (d < half)       v[i] = qsa_bf16r(sm[d] * ct[d] - sm[d + half] * st[d]);
        else if (d < rdim)  v[i] = qsa_bf16r(sm[d] * ct[d] + sm[d - half] * st[d]);
    }
    __syncwarp();
}

__device__ __forceinline__ void qsa_block_key(float* v, const __nv_bfloat16* keys, const long long* rows,
                                              const QsaParams* p, int pos_rope, float* sm, int lane, int slot) {
    qsa_block_key_t<false>(v, keys, rows, p, pos_rope, sm, lane, slot);
}

// 2. decode / verify scores: one warp per (column b = blockIdx.y, block j). scores[b*nblk_stride + j] =
//    Σ_h relu(q_h·K_j)/√hd for j < pc/ratio (pc = pos[b]+1, `pos` = LOGICAL positions). q rows are the
//    normed+roped queries at q + b*q_pitch (heads*hd contiguous). geom = stride | q_pitch<<20 | nblk_stride<<40.
extern "C" __global__ void qsa_score_b(float* scores, const __nv_bfloat16* q, const __nv_bfloat16* keys,
                                       const int* pos, const int* slot_ids, const unsigned char* path,
                                       const int* cps, const QsaParams* p, long long geom) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int stride = (int)(geom & 0xFFFFF);
    const int q_pitch = (int)((geom >> 20) & 0xFFFFF);
    const int nblk_stride = (int)((geom >> 40) & 0xFFFFF);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    const int pc = pos[b] + 1;
    const int ratio = p->ratio;
    const int nb = pc / ratio;
    if (j >= nb) return;
    const int pos_start = cps ? cps[b] : pos[0];
    const long long slot_base = (long long)slot_ids[b] * stride;
    const int qslot = slot_ids[b];
    long long rows[8];
    for (int r = 0; r < ratio; r++) rows[r] = slot_base + qsa_col(j * ratio + r, pos_start, path, b);
    float v[4];
    qsa_block_key(v, keys, rows, p, j * ratio, sm + warp * QSA_HD_MAX, lane, qslot);
    const int hd = p->hd, DPL = hd >> 5;
    float s = 0.0f;
    for (int h = 0; h < p->heads; h++) {
        const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)h * hd + lane * DPL;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < DPL) dot += v[i] * b2f(qrow[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        s += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        s = s / sqrtf((float)hd);
        if (s == 0.0f) s = 0.0f;              // never -0.0: the radix select keys on the float bits
        scores[(long long)b * nblk_stride + j] = s;
    }
}

// 3. prefill block keys: blocks[j] for j < nblk from the slot's committed raw keys (identity ranks).
extern "C" __global__ void qsa_block_keys_b(__nv_bfloat16* blocks, const __nv_bfloat16* keys, const QsaParams* p, int nblk,
                                            int slot /* VIS-3: mrope slot (-1 = none) */) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= nblk) return;
    long long rows[8];
    for (int r = 0; r < p->ratio; r++) rows[r] = (long long)j * p->ratio + r;
    float v[4];
    qsa_block_key(v, keys, rows, p, j * p->ratio, sm + warp * QSA_HD_MAX, lane, slot);
    const int DPL = p->hd >> 5;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) blocks[(long long)j * p->hd + lane * DPL + i] = f2b(v[i]);
}

// Pooled-key plane (2026-09-26, exl3 long context): plane[slot][j][hd] bf16 = qsa_block_key over block j's
// raw keys. qsa_block_key bf16-rounds every output element (qsa_bf16r), so the bf16 store is EXACT and a
// score read from the plane equals qsa_score_b's on-the-fly recompute bit for bit. The plane is maintained
// incrementally (only blocks the step touches); scoring then reads 1 key per block instead of re-pooling
// ratio raw keys (mean, norm, rope) per block, per row, per step — O(context) work that was 1.8 ms per
// verify at 32K and ~7 ms at 128K.
// (a) decode/verify: one warp per row b refreshes the block containing pos[b] (rows sharing a block write
//     identical values). geom = stride(max_pos) | nblk_stride<<40 (qsa_score_b's packing).
extern "C" __global__ void qsa_pool_update_b(__nv_bfloat16* plane, const __nv_bfloat16* keys, const int* pos,
                                              const int* slot_ids, const QsaParams* p, long long geom, int m) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + warp;
    if (b >= m) return;
    const int stride = (int)(geom & 0xFFFFF);
    const int nblk_stride = (int)((geom >> 40) & 0xFFFFF);
    const int ratio = p->ratio;
    const int j = pos[b] / ratio;
    if (j >= nblk_stride) return;
    const long long slot = slot_ids[b];
    long long rows[8];
    for (int r = 0; r < ratio; r++) rows[r] = slot * stride + (long long)j * ratio + r;
    float v[4];
    qsa_block_key(v, keys, rows, p, j * ratio, sm + warp * QSA_HD_MAX, lane, (int)slot);
    const int DPL = p->hd >> 5;
    __nv_bfloat16* dst = plane + ((long long)slot * nblk_stride + j) * p->hd + lane * DPL;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) dst[i] = f2b(v[i]);
}
// (b) prefill: blocks [j0, j1) of ONE slot (plane_slot/keys_slot are that slot's bases) — qsa_block_keys_b's
//     body over a block range.
extern "C" __global__ void qsa_pool_range_b(__nv_bfloat16* plane_slot, const __nv_bfloat16* keys_slot,
                                             const QsaParams* p, int j0, int j1,
                                             int slot /* VIS-3: mrope slot (-1 = none) */) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = j0 + blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= j1) return;
    long long rows[8];
    for (int r = 0; r < p->ratio; r++) rows[r] = (long long)j * p->ratio + r;
    float v[4];
    qsa_block_key(v, keys_slot, rows, p, j * p->ratio, sm + warp * QSA_HD_MAX, lane, slot);
    const int DPL = p->hd >> 5;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) plane_slot[(long long)j * p->hd + lane * DPL + i] = f2b(v[i]);
}

// FP8 raw-key twins (--kv-cache nvfp4): identical bodies, block key reads e4m3 rows.
extern "C" __global__ void qsa_score_fp8_b(float* scores, const __nv_bfloat16* q, const unsigned char* keys,
                                       const int* pos, const int* slot_ids, const unsigned char* path,
                                       const int* cps, const QsaParams* p, long long geom) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int stride = (int)(geom & 0xFFFFF);
    const int q_pitch = (int)((geom >> 20) & 0xFFFFF);
    const int nblk_stride = (int)((geom >> 40) & 0xFFFFF);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    const int pc = pos[b] + 1;
    const int ratio = p->ratio;
    const int nb = pc / ratio;
    if (j >= nb) return;
    const int pos_start = cps ? cps[b] : pos[0];
    const long long slot_base = (long long)slot_ids[b] * stride;
    const int qslot = slot_ids[b];
    long long rows[8];
    for (int r = 0; r < ratio; r++) rows[r] = slot_base + qsa_col(j * ratio + r, pos_start, path, b);
    float v[4];
    qsa_block_key_t<true>(v, keys, rows, p, j * ratio, sm + warp * QSA_HD_MAX, lane, qslot);
    const int hd = p->hd, DPL = hd >> 5;
    float s = 0.0f;
    for (int h = 0; h < p->heads; h++) {
        const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)h * hd + lane * DPL;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < DPL) dot += v[i] * b2f(qrow[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        s += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        s = s / sqrtf((float)hd);
        if (s == 0.0f) s = 0.0f;              // never -0.0: the radix select keys on the float bits
        scores[(long long)b * nblk_stride + j] = s;
    }
}

extern "C" __global__ void qsa_block_keys_fp8_b(__nv_bfloat16* blocks, const unsigned char* keys, const QsaParams* p, int nblk,
                                            int slot /* VIS-3: mrope slot (-1 = none) */) {
    __shared__ float sm[8 * QSA_HD_MAX];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= nblk) return;
    long long rows[8];
    for (int r = 0; r < p->ratio; r++) rows[r] = (long long)j * p->ratio + r;
    float v[4];
    qsa_block_key_t<true>(v, keys, rows, p, j * p->ratio, sm + warp * QSA_HD_MAX, lane, slot);
    const int DPL = p->hd >> 5;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < DPL) blocks[(long long)j * p->hd + lane * DPL + i] = f2b(v[i]);
}

// (c) decode/verify scores from the plane: qsa_score_b with the block key READ, not recomputed.
extern "C" __global__ void qsa_score_pooled_b(float* scores, const __nv_bfloat16* q, const __nv_bfloat16* plane,
                                               const int* pos, const int* slot_ids, const QsaParams* p, long long geom) {
    const int q_pitch = (int)((geom >> 20) & 0xFFFFF);
    const int nblk_stride = (int)((geom >> 40) & 0xFFFFF);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    const int pc = pos[b] + 1;
    const int nb = pc / p->ratio;
    if (j >= nb) return;
    const int hd = p->hd, DPL = hd >> 5;
    const __nv_bfloat16* kb = plane + ((long long)slot_ids[b] * nblk_stride + j) * hd + lane * DPL;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = (i < DPL) ? b2f(kb[i]) : 0.0f;
    float s = 0.0f;
    for (int h = 0; h < p->heads; h++) {
        const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)h * hd + lane * DPL;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < DPL) dot += v[i] * b2f(qrow[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        s += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        s = s / sqrtf((float)hd);
        if (s == 0.0f) s = 0.0f;
        scores[(long long)b * nblk_stride + j] = s;
    }
}
// (d) WP04 (PLAN/SURPASS_PLAN_2026-09-26.md LC2): bucket-free persistent twin of (c). (c) ran grid
//     (bucket/8, m) with the bucket = next_pow2 >= 1024 of the step's largest position, so every
//     power-of-two context bucket was a separate CUDA graph and half the CTAs of a bucket exited at
//     once; each of its m*nb warps re-read its row's q (4 heads x 256 B) and its block key. Here the
//     grid is FIXED (gridDim.x = 4 CTAs/SM (v2; was 2), gridDim.y = ceil(m / QSA_MR_ROWS)), the per-row block
//     bound nb_b = (pos[b]+1)/ratio is read ON DEVICE (a graph captured at any context replays at
//     every context), the rows' q are staged once per CTA in smem as f32 (b2f is exact), and each
//     warp loads a 256-B pooled key ONCE for all rows of the group that share its slot (with a
//     one-ahead prefetch of its next block's key). Per (row, block) the arithmetic is (c)'s, in (c)'s
//     order, pinned against contraction: lane owns dims [lane*DPL, +DPL), the DPL-step FMA partial
//     from +0, the xor tree 16..1, s += fmaxf(dot, 0) over heads ascending, s / sqrtf(hd), the -0
//     fix — so every written score is BIT-IDENTICAL to (c)'s (GB10_EXL3_SCORE_XCHECK=1 diffs them).
//     Rows write only j < nb_b, exactly the entries (c) writes. dyn smem = rows_in_group*heads*hd*4.
#define QSA_MR_ROWS 8
__device__ __forceinline__ void qsa_mr_ldkey(float* v, const __nv_bfloat16* plane, long long slot, int j,
                                             int nblk_stride, int hd, int DPL, int lane) {
    const __nv_bfloat16* kb = plane + (slot * nblk_stride + j) * hd + lane * DPL;
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = (i < DPL) ? b2f(kb[i]) : 0.0f;
}
// (d') WP04-v2 fast body for the served indexer geometry (hd = 128 -> DPL = 4, heads = 4). The
//      generic body below measured 43 us/call at m=6 @32K for a 2 MB plane read (issue/latency-
//      bound, not byte-bound) and was 37% SLOWER than (c) at m=1: per (row, block) it runs the 4
//      heads SEQUENTIALLY, each a 5-shuffle xor tree on one dependent chain (20 SHFL), plus 4
//      LDS.128 of q. Here a warp iteration takes a PAIR of blocks (j0, j0+1):
//       - key: one 8-B vector load per lane per block (4 bf16 -> f32 through the same b2f), the
//         warp's next pair prefetched;
//       - the 4 heads' FFMA partials are independent chains, and the 4 xor trees fold into ONE
//         6-shuffle butterfly (qsa_mr_red4): each stage still adds, per head, exactly the lane^off
//         partner's partial of THAT head, so each head's total is bit-identical to its own 16..1
//         tree — it just ends in the 8-lane group of that head (lanes of a xor tree all end on the
//         same value: IEEE add is commutative);
//       - 3 shuffles gather the 4 per-head maxima of j0 into lane 0 and of j0+1 into lane 1, which
//         run (c)'s head sum (from +0, heads ascending), IEEE s / sqrtf(hd), the -0 fix and the
//         store — one division stream for two blocks. q (4 x LDS.128 per row) is amortised over
//         the pair. SHFL per (row, block): 7.5 (was 20).
//      Every written score stays BIT-IDENTICAL to (c) (GB10_EXL3_SCORE_XCHECK=1 diffs them); set
//      GB10_EXL3_SCORE_MR=generic to run the generic body (geom bit 62) for A/B.
__device__ __forceinline__ void qsa_mr_ld4v(float (&v)[4], const __nv_bfloat16* plane, long long slot, int j,
                                            int nblk_stride, int lane) {
    // hd = 128: the lane's 4 bf16 start at element (slot*nblk_stride + j)*128 + lane*4 -> 8-B aligned
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(plane + (slot * nblk_stride + j) * 128 + lane * 4));
    v[0] = b2f(__ushort_as_bfloat16((unsigned short)(w.x & 0xFFFFu)));
    v[1] = b2f(__ushort_as_bfloat16((unsigned short)(w.x >> 16)));
    v[2] = b2f(__ushort_as_bfloat16((unsigned short)(w.y & 0xFFFFu)));
    v[3] = b2f(__ushort_as_bfloat16((unsigned short)(w.y >> 16)));
}
// (c)'s per-head lane partial: the FFMA chain from +0 over the lane's 4 dims, ascending.
__device__ __forceinline__ float qsa_mr_dot4(const float (&v)[4], const float4 q) {
    float d = __fmaf_rn(v[0], q.x, 0.0f);
    d = __fmaf_rn(v[1], q.y, d);
    d = __fmaf_rn(v[2], q.z, d);
    return __fmaf_rn(v[3], q.w, d);
}
// Four xor-tree totals in 6 shuffles. Stage 16: a lane keeps heads {2hi, 2hi+1} and adds the
// lane^16 partner's partials of THOSE heads (the partner keeps the other two and sends these);
// stage 8: it keeps head 2hi+b3 the same way; stages 4/2/1 are the plain tree inside the 8-lane
// group. Returns head ((lane >> 3) & 3)'s total.
__device__ __forceinline__ float qsa_mr_red4(float d0, float d1, float d2, float d3, bool hi, bool b3) {
    const float a = __fadd_rn(hi ? d2 : d0, __shfl_xor_sync(0xffffffffu, hi ? d0 : d2, 16));
    const float b = __fadd_rn(hi ? d3 : d1, __shfl_xor_sync(0xffffffffu, hi ? d1 : d3, 16));
    float x = __fadd_rn(b3 ? b : a, __shfl_xor_sync(0xffffffffu, b3 ? a : b, 8));
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 4));
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 2));
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return x;
}
__device__ __forceinline__ void qsa_mr_fast4(float* scores, const __nv_bfloat16* plane, const float* sq,
                                             const int* s_nb, const int* s_slot, int nr, int nbmax, int r0,
                                             int nblk_stride, float sqhd) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int pstride = gridDim.x * nwarps;
    const int npairs = (nbmax + 1) >> 1;
    const bool hi = (lane & 16) != 0, b3 = (lane & 8) != 0;
    const int odd = lane & 1;                            // lane 0 finishes block j0, lane 1 block j0+1
    const long long slot0 = s_slot[0];
    int pj = blockIdx.x * nwarps + warp;
    float n0[4], n1[4];                                  // the warp's next pair (row 0's slot)
    #pragma unroll
    for (int i = 0; i < 4; i++) { n0[i] = 0.0f; n1[i] = 0.0f; }
    if (pj < npairs) {
        qsa_mr_ld4v(n0, plane, slot0, 2 * pj, nblk_stride, lane);
        if (2 * pj + 1 < nbmax) qsa_mr_ld4v(n1, plane, slot0, 2 * pj + 1, nblk_stride, lane);
    }
    for (; pj < npairs; pj += pstride) {
        const int j0 = 2 * pj;
        float k0[4], k1[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) { k0[i] = n0[i]; k1[i] = n1[i]; }
        const int pn = pj + pstride;                     // prefetch the next pair of row 0's slot
        if (pn < npairs) {
            qsa_mr_ld4v(n0, plane, slot0, 2 * pn, nblk_stride, lane);
            if (2 * pn + 1 < nbmax) qsa_mr_ld4v(n1, plane, slot0, 2 * pn + 1, nblk_stride, lane);
            else {
                #pragma unroll
                for (int i = 0; i < 4; i++) n1[i] = 0.0f;
            }
        }
        long long cur = slot0;
        for (int r = 0; r < nr; r++) {
            const int nbr = s_nb[r];
            if (j0 >= nbr) continue;                     // warp-uniform: (c)'s `j >= nb` exit
            const long long sl = s_slot[r];
            if (sl != cur) {
                qsa_mr_ld4v(k0, plane, sl, j0, nblk_stride, lane);
                if (j0 + 1 < nbmax) qsa_mr_ld4v(k1, plane, sl, j0 + 1, nblk_stride, lane);
                cur = sl;
            }
            const float* qr = sq + r * 512 + lane * 4;  // [row][head][128] f32
            const float4 qa = *reinterpret_cast<const float4*>(qr);
            const float4 qb = *reinterpret_cast<const float4*>(qr + 128);
            const float4 qc = *reinterpret_cast<const float4*>(qr + 256);
            const float4 qd = *reinterpret_cast<const float4*>(qr + 384);
            const float t0 = qsa_mr_red4(qsa_mr_dot4(k0, qa), qsa_mr_dot4(k0, qb),
                                         qsa_mr_dot4(k0, qc), qsa_mr_dot4(k0, qd), hi, b3);
            const float t1 = qsa_mr_red4(qsa_mr_dot4(k1, qa), qsa_mr_dot4(k1, qb),
                                         qsa_mr_dot4(k1, qc), qsa_mr_dot4(k1, qd), hi, b3);
            const float snd = odd ? fmaxf(t1, 0.0f) : fmaxf(t0, 0.0f);
            const float g0 = __shfl_sync(0xffffffffu, snd, odd);        // head 0 (lanes 0-7)
            const float g1 = __shfl_sync(0xffffffffu, snd, 8 + odd);    // head 1 (lanes 8-15)
            const float g2 = __shfl_sync(0xffffffffu, snd, 16 + odd);   // head 2
            const float g3 = __shfl_sync(0xffffffffu, snd, 24 + odd);   // head 3
            const int j = j0 + odd;
            if (lane < 2 && j < nbr) {
                float s = __fadd_rn(0.0f, g0);
                s = __fadd_rn(s, g1);
                s = __fadd_rn(s, g2);
                s = __fadd_rn(s, g3);
                s = s / sqhd;
                if (s == 0.0f) s = 0.0f;                 // never -0.0 (the radix select keys on the bits)
                scores[(long long)(r0 + r) * nblk_stride + j] = s;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 4)
qsa_score_pooled_mr(float* scores, const __nv_bfloat16* q, const __nv_bfloat16* plane,
                    const int* pos, const int* slot_ids, const QsaParams* p, long long geom, int m) {
    extern __shared__ float qsa_mr_sq[];                 // [nr][heads][hd] f32
    __shared__ int s_nb[QSA_MR_ROWS], s_slot[QSA_MR_ROWS];
    const int q_pitch = (int)((geom >> 20) & 0xFFFFF);
    const int nblk_stride = (int)((geom >> 40) & 0xFFFFF);
    const int hd = p->hd, heads = p->heads, ratio = p->ratio, DPL = hd >> 5;
    const int r0 = blockIdx.y * QSA_MR_ROWS;
    const int nr = min(QSA_MR_ROWS, m - r0);
    if (nr <= 0) return;                                 // block-uniform
    const int qd = heads * hd;
    for (int i = threadIdx.x; i < nr * qd; i += blockDim.x) {
        const int r = i / qd, e = i - r * qd;
        qsa_mr_sq[i] = b2f(q[(long long)(r0 + r) * q_pitch + e]);
    }
    if (threadIdx.x < nr) {
        s_nb[threadIdx.x] = (pos[r0 + threadIdx.x] + 1) / ratio;
        s_slot[threadIdx.x] = slot_ids[r0 + threadIdx.x];
    }
    __syncthreads();
    int nbmax = 0;
    for (int r = 0; r < nr; r++) nbmax = max(nbmax, s_nb[r]);
    if (hd == 128 && heads == 4 && !((geom >> 62) & 1)) {
        qsa_mr_fast4(scores, plane, qsa_mr_sq, s_nb, s_slot, nr, nbmax, r0, nblk_stride, sqrtf((float)hd));
        return;
    }
    // generic body (any hd <= 128 / heads; GB10_EXL3_SCORE_MR=generic forces it)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wstride = gridDim.x * (blockDim.x >> 5);
    const long long slot0 = s_slot[0];
    int j =blockIdx.x * (blockDim.x >> 5) + warp;
    float vpre[4];
    if (j < nbmax) qsa_mr_ldkey(vpre, plane, slot0, j, nblk_stride, hd, DPL, lane);
    for (; j < nbmax; j += wstride) {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) v[i] = vpre[i];
        const int jn = j + wstride;                      // prefetch the next block of row 0's slot
        if (jn < nbmax) qsa_mr_ldkey(vpre, plane, slot0, jn, nblk_stride, hd, DPL, lane);
        long long cur = slot0;
        for (int r = 0; r < nr; r++) {
            if (j >= s_nb[r]) continue;                  // warp-uniform: (c)'s `j >= nb` exit
            const long long sl = s_slot[r];
            if (sl != cur) { qsa_mr_ldkey(v, plane, sl, j, nblk_stride, hd, DPL, lane); cur = sl; }
            const float* qr = qsa_mr_sq + r * qd + lane * DPL;
            float s = 0.0f;
            for (int h = 0; h < heads; h++) {
                float qv[4];
                if (DPL == 4) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qr + h * hd);
                    qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) qv[i] = (i < DPL) ? qr[h * hd + i] : 0.0f;
                }
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; i++) if (i < DPL) dot = __fmaf_rn(v[i], qv[i], dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
                s = __fadd_rn(s, fmaxf(dot, 0.0f));
            }
            if (lane == 0) {
                s = s / sqrtf((float)hd);
                if (s == 0.0f) s = 0.0f;                 // never -0.0 (the radix select keys on the bits)
                scores[(long long)(r0 + r) * nblk_stride + j] = s;
            }
        }
    }
}

// 4. prefill scores: QSA_PF_QT queries (positions pos_start+t, their normed+roped q in smem as f32)
//    against one block per thread; scores[t*nblk_stride + j] for j < (pos_start+t+1)/ratio.
//    grid (ceil(nblk/256), ceil(n/QT)), block 256, smem QT*heads*hd floats.
extern "C" __global__ void qsa_score_prefill_b(float* scores, const __nv_bfloat16* q, const __nv_bfloat16* blocks,
                                               const QsaParams* p, int pos_start, int n, int nblk_stride, int q_pitch) {
    extern __shared__ float sq[];
    const int hd = p->hd, heads = p->heads, ratio = p->ratio;
    const int qd = heads * hd;
    const int t0 = blockIdx.y * QSA_PF_QT;
    for (int i = threadIdx.x; i < QSA_PF_QT * qd; i += blockDim.x) {
        const int qq = i / qd, e = i % qd;
        const int t = t0 + qq;
        sq[i] = (t < n) ? b2f(q[(long long)t * q_pitch + e]) : 0.0f;
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nblk_stride) return;
    // Only blocks some query of this tile can see.
    const int tlast = min(t0 + QSA_PF_QT - 1, n - 1);
    if (j >= (pos_start + tlast + 1) / ratio) return;
    float acc[QSA_PF_QT][QSA_HEADS_MAX];
    #pragma unroll
    for (int qq = 0; qq < QSA_PF_QT; qq++)
        #pragma unroll
        for (int h = 0; h < QSA_HEADS_MAX; h++) acc[qq][h] = 0.0f;
    const __nv_bfloat16* krow = blocks + (long long)j * hd;
    for (int d = 0; d < hd; d += 4) {
        const float k0 = b2f(krow[d]), k1 = b2f(krow[d + 1]), k2 = b2f(krow[d + 2]), k3 = b2f(krow[d + 3]);
        #pragma unroll
        for (int qq = 0; qq < QSA_PF_QT; qq++) {
            #pragma unroll
            for (int h = 0; h < QSA_HEADS_MAX; h++) if (h < heads) {   // compile-time indices: acc stays in registers
                const float4 qv = *reinterpret_cast<const float4*>(sq + (qq * heads + h) * hd + d);
                acc[qq][h] += k0 * qv.x + k1 * qv.y + k2 * qv.z + k3 * qv.w;
            }
        }
    }
    #pragma unroll
    for (int qq = 0; qq < QSA_PF_QT; qq++) {
        const int t = t0 + qq;
        if (t >= n) break;
        if (j >= (pos_start + t + 1) / ratio) continue;
        float s = 0.0f;
        #pragma unroll
        for (int h = 0; h < QSA_HEADS_MAX; h++) if (h < heads) s += fmaxf(acc[qq][h], 0.0f);
        s = s / sqrtf((float)hd);
        if (s == 0.0f) s = 0.0f;
        scores[(long long)t * nblk_stride + j] = s;
    }
}

// Block-wide exclusive scan of two int flags (1024 threads = 32 warps). Returns the exclusive prefix
// of each and the block totals.
__device__ __forceinline__ void qsa_exscan2(int a, int c, int& pa, int& pc, int& ta, int& tc, int* wa, int* wc) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ia = a, ic = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int xa = __shfl_up_sync(0xffffffffu, ia, off), xc = __shfl_up_sync(0xffffffffu, ic, off);
        if (lane >= off) { ia += xa; ic += xc; }
    }
    if (lane == 31) { wa[warp] = ia; wc[warp] = ic; }
    __syncthreads();
    int ba = 0, bc = 0, sa = 0, sc = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; w++) { if (w < warp) { ba += wa[w]; bc += wc[w]; } sa += wa[w]; sc += wc[w]; }
    pa = ba + ia - a; pc = bc + ic - c; ta = sa; tc = sc;
    __syncthreads();
}

// 5. top-k + selection list. One 1024-thread block per column b. pc = pos ? pos[b]+1 : pos_start+b+1;
//    nb = pc/ratio blocks, k = min(topk, nb). Radix select (4 passes, MSB first) over the non-negative
//    score bits finds the k-th largest key T and how many key==T blocks to keep (`kp`); the stable
//    compaction keeps every block > T and the first kp blocks == T in block order, emitting their
//    ratio ranks (→ cache columns via qsa_col) ascending, then the tail ranks [nb*ratio, pc).
//    sel row pitch = p->sel_max; pos_sel[b] = nsel-1 (the splitk/reduce "pos" of the selection).
extern "C" __global__ void __launch_bounds__(1024)
qsa_topk_b(int* sel, int* pos_sel, const float* scores, const int* pos, const unsigned char* path,
           const int* cps, const QsaParams* p, int nblk_stride, int pos_start_chain) {
    __shared__ int hist[256];
    __shared__ int s_bin, s_kp;
    __shared__ int wa[32], wc[32];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int ratio = p->ratio, K = p->topk, sel_max = p->sel_max;
    const int pc = pos ? pos[b] + 1 : pos_start_chain + b + 1;
    const int nb = pc / ratio;
    const int tail = pc - nb * ratio;
    const int pos_start = pos ? (cps ? cps[b] : pos[0]) : 0;
    const float* sc = scores + (long long)b * nblk_stride;
    unsigned T = 0u; int kp = 0x7fffffff;
    if (nb > K) {
        unsigned prefix = 0u, mask = 0u;
        kp = K;
        for (int pass = 3; pass >= 0; pass--) {
            const int shift = pass * 8;
            for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            for (int j = tid; j < nb; j += blockDim.x) {
                const unsigned key = __float_as_uint(sc[j]);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, bin = 0, rem = kp;
                for (int i = 255; i >= 0; i--) {
                    const int c = hist[i];
                    if (cum + c >= kp) { bin = i; rem = kp - cum; break; }
                    cum += c;
                }
                s_bin = bin; s_kp = rem;
            }
            __syncthreads();
            prefix |= ((unsigned)s_bin) << shift;
            mask |= 0xFFu << shift;
            kp = s_kp;
            __syncthreads();
        }
        T = prefix;
    }
    int run_sel = 0, run_eq = 0;
    int* srow = sel + (long long)b * sel_max;
    for (int base = 0; base < nb; base += blockDim.x) {
        const int j = base + tid;
        const bool valid = j < nb;
        const unsigned key = valid ? __float_as_uint(sc[j]) : 0u;
        const bool gt = valid && key > T;
        const bool eq = valid && key == T;
        int p_sel0, p_eq, t_sel, t_eq;
        // first scan: equal-rank (needed to decide selection), second: selection rank
        qsa_exscan2(eq ? 1 : 0, 0, p_eq, p_sel0, t_eq, t_sel, wa, wc);
        const bool selected = gt || (eq && (run_eq + p_eq) < kp);
        int p_s, p_d, t_s, t_d;
        qsa_exscan2(selected ? 1 : 0, 0, p_s, p_d, t_s, t_d, wa, wc);
        if (selected) {
            const int r = run_sel + p_s;
            for (int i = 0; i < ratio; i++) srow[r * ratio + i] = qsa_col(j * ratio + i, pos_start, path, b);
        }
        run_sel += t_s; run_eq += t_eq;
    }
    const int nsel = run_sel * ratio;
    for (int i = tid; i < tail; i += blockDim.x) srow[nsel + i] = qsa_col(nb * ratio + i, pos_start, path, b);
    if (tid == 0) pos_sel[b] = nsel + tail - 1;
}

// 5b. Milestone 4 (Item #7): AttnEx Fused Streaming SMEM Top-K + ADIndex Query-Group Page-Bank Sharing.
// Eliminates BOTH the 64 MB `gbuf` (`heads*256*nblk*4`) and 16 MB `scores` (`256*nblk*4`) DRAM
// round-trips during long-context QSA prefill! Each 256-thread CTA owns a contiguous group of
// `group_sz` (`1..=16`) queries, scores pooled block keys in 512-block streaming tiles using
// peak-preserving `max_{qq}` across the group (preserves 1-token needles without dilution!),
// compacts running Top-K (`K <= 512`) strictly in SMEM via 4-pass MSB radix select, bitonic-sorts
// the winning block IDs ascending in SMEM, and emits exact causal selection lists per query.
// When `group_sz == 1`, output is 100% bit-identical to `qsa_score_prefill_b + qsa_topk_b` with 0 DRAM scratch!
// Static SMEM: ~30.0 KiB (< 48 KiB default cap, 0 dynamic opt-in, 0 .local spills).
// Uses BF16 Tensor Core `mma.sync.aligned.m16n8k16` for `hd == 128 && group_sz > 1` (each warp scores
// 16 queries x 8 blocks x 4 heads in 32 MMAs + 6 shuffles with 4x block-key reuse in registers!).
#define QSA_AD_G_MAX 16
#define QSA_AD_TILE  512
#define QSA_AD_STRIDE 136
extern "C" __global__ void __launch_bounds__(256)
qsa_adindex_fused_topk_b(
    int* __restrict__ sel,
    int* __restrict__ pos_sel,
    const __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ blocks,
    const QsaParams* __restrict__ p,
    int pos_start,
    int n,
    int nblk,
    int qk_dim,
    int group_sz)
{
    __shared__ __nv_bfloat16 sq[4 * QSA_AD_G_MAX * QSA_AD_STRIDE]; // 17.0 KiB (padded stride 136 for bank-free TC)
    __shared__ unsigned s_sc[QSA_AD_TILE * 2];                      // 4 KiB
    __shared__ int      s_id[QSA_AD_TILE * 2];                      // 4 KiB
    __shared__ unsigned s_sc_tmp[QSA_AD_TILE];                      // 2 KiB
    __shared__ int      s_id_tmp[QSA_AD_TILE];                      // 2 KiB
    __shared__ int      hist[256];                                  // 1 KiB
    __shared__ int      s_wa[8], s_wc[8];
    __shared__ int      s_bin, s_kp, s_kept;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x;
    const int gsz = (group_sz < 1) ? 1 : ((group_sz > QSA_AD_G_MAX) ? QSA_AD_G_MAX : group_sz);
    const int t0 = g * gsz;
    if (t0 >= n) return;
    const int t1 = (t0 + gsz < n) ? (t0 + gsz) : n;
    const int gn = t1 - t0;

    const int hd = p->hd;
    const int heads = p->heads;
    const int ratio = p->ratio;
    const int K = p->topk;
    const int sel_max = p->sel_max;
    const int DPL = hd >> 5;
    const int nb_grp = min(nblk, (pos_start + t1) / ratio);

    // Fast path: every block visible to the whole group fits inside budget K.
    if (nb_grp <= K) {
        for (int qq = 0; qq < gn; qq++) {
            const int t = t0 + qq;
            const int pc = pos_start + t + 1;
            int* srow = sel + (long long)t * sel_max;
            for (int r = tid; r < pc; r += 256) srow[r] = r;
            if (tid == 0) pos_sel[t] = pc - 1;
        }
        return;
    }

    const bool use_tc = (hd == 128 && heads <= 4 && gsz > 1);
    const int q_elems = heads * hd;

    // 1. Stage all `gn` queries' normed+roped Q heads into SMEM.
    if (use_tc) {
        // Head-major [heads][16][136] for bank-conflict-free m16n8k16 Tensor Core scoring.
        const int total_tc = heads * 16 * 128;
        for (int i = tid; i < total_tc; i += 256) {
            const int d = i & 127;
            const int hq = i >> 7;
            const int qq = hq & 15;
            const int h = hq >> 4;
            sq[(h * 16 + qq) * QSA_AD_STRIDE + d] =
                (qq < gn) ? qk[(long long)(t0 + qq) * qk_dim + h * 128 + d] : f2b(0.0f);
        }
    } else {
        const int total_q = gn * q_elems;
        for (int i = tid; i < total_q; i += 256) {
            const int qq = i / q_elems;
            const int r = i - qq * q_elems;
            sq[i] = qk[(long long)(t0 + qq) * qk_dim + r];
        }
    }
    __syncthreads();

    // 2. Streaming chunked SMEM Top-K over all visible blocks [0, nb_grp) in 512-block tiles.
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    const int g_row = lane >> 2;
    const int tq = lane & 3;
    const int nb_q0 = (g_row < gn) ? ((pos_start + t0 + g_row + 1) / ratio) : 0;
    const int nb_q1 = ((g_row + 8) < gn) ? ((pos_start + t0 + g_row + 8 + 1) / ratio) : 0;
    int count = 0;
    unsigned t_min = 0u;
    for (int base = 0; base < nb_grp; base += QSA_AD_TILE) {
        const int tile_n = min(QSA_AD_TILE, nb_grp - base);
        if (use_tc) {
            // Tensor Core m16n8k16 path: each warp processes 8 blocks per step (64 blocks/iter across 8 warps).
            for (int off_n = warp * 8; off_n < tile_n; off_n += 64) {
                const int j_load = base + off_n + g_row;
                const bool valid_k = (off_n + g_row < tile_n);
                unsigned bk0[8], bk1[8];
                if (valid_k) {
                    const __nv_bfloat16* kptr = blocks + (long long)j_load * 128 + 4 * tq;
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks++) {
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(kptr + ks * 16));
                        bk0[ks] = v.x;
                        bk1[ks] = v.y;
                    }
                } else {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks++) { bk0[ks] = 0u; bk1[ks] = 0u; }
                }

                float sum_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int h = 0; h < heads; h++) {
                    const __nv_bfloat16* sqh = sq + h * (16 * QSA_AD_STRIDE);
                    const __nv_bfloat16* qr0 = sqh + g_row * QSA_AD_STRIDE + 4 * tq;
                    const __nv_bfloat16* qr1 = sqh + (g_row + 8) * QSA_AD_STRIDE + 4 * tq;
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks++) {
                        const uint2 a02 = *reinterpret_cast<const uint2*>(qr0 + ks * 16);
                        const uint2 a13 = *reinterpret_cast<const uint2*>(qr1 + ks * 16);
                        const unsigned a[4] = { a02.x, a13.x, a02.y, a13.y };
                        const unsigned b[2] = { bk0[ks], bk1[ks] };
                        fa_mma_m16n8k16(dot, a, b);
                    }
                    sum_h[0] += fmaxf(dot[0], 0.0f);
                    sum_h[1] += fmaxf(dot[1], 0.0f);
                    sum_h[2] += fmaxf(dot[2], 0.0f);
                    sum_h[3] += fmaxf(dot[3], 0.0f);
                }

                const int c0 = 2 * tq;
                const int c1 = c0 + 1;
                const int j0 = base + off_n + c0;
                const int j1 = base + off_n + c1;
                float m0 = fmaxf((j0 < nb_q0) ? sum_h[0] : 0.0f, (j0 < nb_q1) ? sum_h[2] : 0.0f);
                float m1 = fmaxf((j1 < nb_q0) ? sum_h[1] : 0.0f, (j1 < nb_q1) ? sum_h[3] : 0.0f);
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                if (g_row == 0) {
                    if (off_n + c0 < tile_n) {
                        float sc = m0 * inv_sqrt_hd;
                        if (sc == 0.0f) sc = 0.0f;
                        s_sc[count + off_n + c0] = __float_as_uint(sc);
                        s_id[count + off_n + c0] = j0;
                    }
                    if (off_n + c1 < tile_n) {
                        float sc = m1 * inv_sqrt_hd;
                        if (sc == 0.0f) sc = 0.0f;
                        s_sc[count + off_n + c1] = __float_as_uint(sc);
                        s_id[count + off_n + c1] = j1;
                    }
                }
            }
        } else {
            for (int off = warp; off < tile_n; off += 8) {
                const int j = base + off;
                const __nv_bfloat16* krow = blocks + (long long)j * hd + lane * DPL;
                float kv0 = (0 < DPL) ? b2f(krow[0]) : 0.0f;
                float kv1 = (1 < DPL) ? b2f(krow[1]) : 0.0f;
                float kv2 = (2 < DPL) ? b2f(krow[2]) : 0.0f;
                float kv3 = (3 < DPL) ? b2f(krow[3]) : 0.0f;

                float best_s = 0.0f;
                for (int qq = 0; qq < gn; qq++) {
                    if (j >= (pos_start + t0 + qq + 1) / ratio) continue;
                    float sqq = 0.0f;
                    const __nv_bfloat16* qbase = sq + qq * q_elems + lane * DPL;
                    for (int h = 0; h < heads; h++) {
                        const __nv_bfloat16* qr = qbase + h * hd;
                        float dot = 0.0f;
                        if (0 < DPL) dot += kv0 * b2f(qr[0]);
                        if (1 < DPL) dot += kv1 * b2f(qr[1]);
                        if (2 < DPL) dot += kv2 * b2f(qr[2]);
                        if (3 < DPL) dot += kv3 * b2f(qr[3]);
                        #pragma unroll
                        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
                        sqq += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0 && sqq > best_s) best_s = sqq;
                }
                if (lane == 0) {
                    float sc = best_s * inv_sqrt_hd;
                    if (sc == 0.0f) sc = 0.0f;
                    s_sc[count + off] = __float_as_uint(sc);
                    s_id[count + off] = j;
                }
            }
        }
        __syncthreads();

        const int total = count + tile_n;
        if (total <= K) {
            count = total;
        } else {
            // Phase Q2 T_min fast-skip: because block IDs arrive in strictly ascending order,
            // under lowest-id tie-breaking a new block in [count..total) can ONLY displace an
            // existing top-K entry if its score is STRICTLY greater than the running K-th score
            // `t_min`. When no new block beats `t_min`, skip the 4-pass radix select bit-identically!
            bool any_gt = false;
            if (count == K && t_min > 0u) {
                for (int i = tid; i < tile_n; i += 256) {
                    if (s_sc[K + i] > t_min) any_gt = true;
                }
            } else {
                any_gt = true;
            }
            if (!__syncthreads_or(any_gt)) {
                continue;
            }
            // In-SMEM 4-pass MSB radix select over `s_sc[0..total)` — zero DRAM traffic!
            unsigned prefix = 0u, mask = 0u;
            int kp = K;
            for (int pass = 3; pass >= 0; pass--) {
                const int shift = pass * 8;
                hist[tid] = 0;
                __syncthreads();
                for (int i = tid; i < total; i += 256) {
                    const unsigned key = s_sc[i];
                    if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1);
                }
                __syncthreads();
                if (tid == 0) {
                    int cum = 0, bin = 0, rem = kp;
                    for (int b = 255; b >= 0; b--) {
                        const int c = hist[b];
                        if (cum + c >= kp) { bin = b; rem = kp - cum; break; }
                        cum += c;
                    }
                    s_bin = bin;
                    s_kp = rem;
                }
                __syncthreads();
                prefix |= ((unsigned)s_bin) << shift;
                mask |= 0xFFu << shift;
                kp = s_kp;
                __syncthreads();
            }
            const unsigned T = prefix;

            // Compact exact top-K into ping-pong SMEM buffers (preserving lowest-id tie-break).
            int run_sel = 0, run_eq = 0;
            for (int cbase = 0; cbase < total; cbase += 256) {
                const int idx = cbase + tid;
                const bool valid = idx < total;
                const unsigned key = valid ? s_sc[idx] : 0u;
                const bool gt = valid && key > T;
                const bool eq = valid && key == T;
                int p_eq, p_d0, t_eq, t_d0;
                qsa_exscan2(eq ? 1 : 0, 0, p_eq, p_d0, t_eq, t_d0, s_wa, s_wc);
                const bool selected = gt || (eq && (run_eq + p_eq) < kp);
                int p_s, p_d1, t_s, t_d1;
                qsa_exscan2(selected ? 1 : 0, 0, p_s, p_d1, t_s, t_d1, s_wa, s_wc);
                if (selected) {
                    const int dst = run_sel + p_s;
                    if (dst < K) {
                        s_sc_tmp[dst] = key;
                        s_id_tmp[dst] = s_id[idx];
                    }
                }
                run_sel += t_s;
                run_eq += t_eq;
            }
            __syncthreads(); // Wait for all warps' final-cbase s_sc_tmp/s_id_tmp writes before copy-back!
            for (int i = tid; i < K; i += 256) {
                s_sc[i] = s_sc_tmp[i];
                s_id[i] = s_id_tmp[i];
            }
            count = K;
            t_min = T;
            __syncthreads();
        }
    }

    // 3. Bitonic sort the `count` (<= 512) winning block IDs ascending in SMEM (~0.8 us).
    for (int i = tid; i < QSA_AD_TILE; i += 256) {
        if (i >= count) s_id[i] = 0x7FFFFFFF;
    }
    __syncthreads();
    for (int k = 2; k <= QSA_AD_TILE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < QSA_AD_TILE; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = s_id[i], b = s_id[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_id[i] = b;
                        s_id[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4. Emit exact causal selection lists for EVERY query in the group [t0, t1).
    for (int qq = 0; qq < gn; qq++) {
        const int t = t0 + qq;
        const int pc = pos_start + t + 1;
        const int nb_t = pc / ratio;
        const int tail_t = pc - nb_t * ratio;
        if (tid == 0) {
            int lo = 0, hi = count;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_id[mid] < nb_t) lo = mid + 1;
                else hi = mid;
            }
            s_kept = lo;
        }
        __syncthreads();
        const int kept = s_kept;
        int* srow = sel + (long long)t * sel_max;
        const int total_blk_toks = kept * ratio;
        for (int idx = tid; idx < total_blk_toks; idx += 256) {
            const int r = idx / ratio;
            const int rem = idx - r * ratio;
            srow[idx] = s_id[r] * ratio + rem;
        }
        for (int i = tid; i < tail_t; i += 256) {
            srow[total_blk_toks + i] = nb_t * ratio + i;
        }
        if (tid == 0) pos_sel[t] = total_blk_toks + tail_t - 1;
        __syncthreads();
    }
}

// 6. gqa_attn_sel_splitk — gqa_attn_splitk with the key set replaced by the column's selection list:
//    pc = pos_sel[b]+1 keys, rank r → cache column sel[b*sel_max + r]. Split structure, warp stride,
//    reduction order and merge are the dense kernel's, verbatim: an identity list is bit-identical to
//    gqa_attn_splitk, and gqa_attn_reduce (with pos = pos_sel) finishes it unchanged.
extern "C" __global__ void gqa_attn_sel_splitk(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int stride  = (int)(bs_packed & 0xFFFFF);
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);
    const long long q_pitch = (bs_packed >> 32) & 0xFFFFF;

    const int blk = blockIdx.x;
    const int qh = blk / (ns_grid * B);
    const int rem = blk % (ns_grid * B);
    const int split = rem / B;
    const int b = rem % B;
    const int kvh = qh / gqa_ratio;
    const int pc = pos_sel[b] + 1;
    const int slot = slot_ids[b];
    const int* srow = sel + (long long)b * sel_max;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW = blockDim.x >> 5;
    const int DPL = hd >> 5;

    const long long idx = ((long long)b * nh + qh) * ns_grid + split;
    if (start >= pc) {
        if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
        if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        return;
    }

    const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)qh * hd + lane * DPL;
    float qv[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) qv[i] = (i < DPL) ? b2f(qrow[i]) : 0.0f;

    float m = -1e30f, l = 0.0f;
    float acc[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = 0.0f;

    const long long kvbase = ((long long)slot * nkv + kvh) * stride;
    const __nv_bfloat16* kb = k_cache + kvbase * hd + lane * DPL;
    const __nv_bfloat16* vb = v_cache + kvbase * hd + lane * DPL;
    for (int r = start + warp; r < end; r += NW) {
        const int t = srow[r];
        const __nv_bfloat16* krow = kb + (long long)t * hd;
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) s += qv[i] * ((i < DPL) ? b2f(krow[i]) : 0.0f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        s *= scale;

        const float m_new = fmaxf(m, s);
        const float a_old = __expf(m - m_new), a_cur = __expf(s - m_new);
        const __nv_bfloat16* vrow = vb + (long long)t * hd;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = acc[i] * a_old + a_cur * ((i < DPL) ? b2f(vrow[i]) : 0.0f);
        m = m_new;
        l = l * a_old + a_cur;
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) if (i < DPL) sacc[warp * hd + lane * DPL + i] = acc[i];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();

    if (threadIdx.x < hd) {
        const int d = threadIdx.x;
        float mg = -1e30f;
        for (int w = 0; w < NW; w++) mg = fmaxf(mg, sm[w]);
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < NW; w++) {
            const float a = __expf(sm[w] - mg);
            num += sacc[w * hd + d] * a;
            den += sl[w] * a;
        }
        out_acc[idx * hd + d] = num;
        if (d == 0) { out_m[idx] = mg; out_l[idx] = den; }
    }
}

// 6b. gqa_attn_sel_splitk_k8v4 — gqa_attn_sel_splitk over the k8v4 packed cache: K rows of 20 B/16
//     (int8 codes + fp16 block scale), V rows of 12 B/16 (q4 nibbles + e4m3 block scale). The row
//     dequant is gqa_attn_splitk_k8v4's, the key set is the column's selection list; split structure,
//     warp stride, reduction order and merge are the bf16 kernel's verbatim, so gqa_attn_reduce (with
//     pos = pos_sel) finishes it unchanged and decode == verify col-0 holds as for the dense pair.
extern "C" __global__ void gqa_attn_sel_splitk_k8v4(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const unsigned char* k_cache, const unsigned char* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int stride  = (int)(bs_packed & 0xFFFFF);
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);
    const long long q_pitch = (bs_packed >> 32) & 0xFFFFF;

    const int blk = blockIdx.x;
    const int qh = blk / (ns_grid * B);
    const int rem = blk % (ns_grid * B);
    const int split = rem / B;
    const int b = rem % B;
    const int kvh = qh / gqa_ratio;
    const int pc = pos_sel[b] + 1;
    const int slot = slot_ids[b];
    const int* srow = sel + (long long)b * sel_max;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW = blockDim.x >> 5;
    const int DPL = hd >> 5;

    const long long idx = ((long long)b * nh + qh) * ns_grid + split;
    if (start >= pc) {
        if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
        if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        return;
    }

    const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)qh * hd + lane * DPL;
    float qv[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) qv[i] = (i < DPL) ? b2f(qrow[i]) : 0.0f;

    float m = -1e30f, l = 0.0f;
    float acc[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = 0.0f;

    const int k_rb = KV8_ROW_BYTES(hd);              // K rows: 20 B/16
    const int v_rb = KVQ_ROW_BYTES(hd);              // V rows: 12 B/16
    const int lane_blk = (lane * DPL) / KVQ_BLK;     // the 16-block holding this lane's slice
    const int lane_off = (lane * DPL) % KVQ_BLK;     // its first code within the block (4-aligned)
    const long long kvbase = ((long long)slot * nkv + kvh) * stride;
    const unsigned char* kb = k_cache + kvbase * k_rb + lane_blk * 20;
    const unsigned char* vb = v_cache + kvbase * v_rb + lane_blk * 12;
    for (int r = start + warp; r < end; r += NW) {
        const int t = srow[r];
        const unsigned char* krow = kb + (long long)t * k_rb;
        const float ksc = __half2float(__ushort_as_half(*(const unsigned short*)(krow + KVQ_BLK)));
        const uint32_t* kcodes = (const uint32_t*)(krow + lane_off);   // 4 aligned int8 codes
        float kdq[SK_DPL_MAX];
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) kdq[i] = 0.0f;
        #pragma unroll
        for (int u = 0; u < SK_DPL_MAX / 4; u++) {
            if (u >= DPL / 4) break;
            const uint32_t codes = kcodes[u];
            kdq[u * 4 + 0] = (float)((int8_t)(codes >> 0)) * ksc;
            kdq[u * 4 + 1] = (float)((int8_t)(codes >> 8)) * ksc;
            kdq[u * 4 + 2] = (float)((int8_t)(codes >> 16)) * ksc;
            kdq[u * 4 + 3] = (float)((int8_t)(codes >> 24)) * ksc;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) s += qv[i] * kdq[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        s *= scale;

        const float m_new = fmaxf(m, s);
        const float a_old = __expf(m - m_new), a_cur = __expf(s - m_new);
        const unsigned char* vrow = vb + (long long)t * v_rb;
        const float vsc = e4m3_f(vrow[8]);
        const unsigned short* vcodes = (const unsigned short*)(vrow + lane_off / 2);
        float vdq[SK_DPL_MAX];
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) vdq[i] = 0.0f;
        #pragma unroll
        for (int u = 0; u < SK_DPL_MAX / 4; u++) {
            if (u >= DPL / 4) break;
            const int pk = (int)vcodes[u];   // SIGNED: `(pk & 0xF) - 7` in unsigned wraps nibble<7 to ~4.3e9
            vdq[u * 4 + 0] = (float)((pk & 0xF) - 7) * vsc;
            vdq[u * 4 + 1] = (float)(((pk >> 4) & 0xF) - 7) * vsc;
            vdq[u * 4 + 2] = (float)(((pk >> 8) & 0xF) - 7) * vsc;
            vdq[u * 4 + 3] = (float)(((pk >> 12) & 0xF) - 7) * vsc;
        }
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = acc[i] * a_old + a_cur * vdq[i];
        m = m_new;
        l = l * a_old + a_cur;
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) if (i < DPL) sacc[warp * hd + lane * DPL + i] = acc[i];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();

    if (threadIdx.x < hd) {
        const int d = threadIdx.x;
        float mg = -1e30f;
        for (int w = 0; w < NW; w++) mg = fmaxf(mg, sm[w]);
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < NW; w++) {
            const float a = __expf(sm[w] - mg);
            num += sacc[w * hd + d] * a;
            den += sl[w] * a;
        }
        out_acc[idx * hd + d] = num;
        if (d == 0) { out_m[idx] = mg; out_l[idx] = den; }
    }
}

// 6c. gqa_attn_sel_splitk_nvfp4 — NVFP4 twin of gqa_attn_sel_splitk_k8v4 (144 B rows both sides).
extern "C" __global__ void gqa_attn_sel_splitk_nvfp4(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const unsigned char* k_cache, const unsigned char* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int stride  = (int)(bs_packed & 0xFFFFF);
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);
    const long long q_pitch = (bs_packed >> 32) & 0xFFFFF;

    const int blk = blockIdx.x;
    const int qh = blk / (ns_grid * B);
    const int rem = blk % (ns_grid * B);
    const int split = rem / B;
    const int b = rem % B;
    const int kvh = qh / gqa_ratio;
    const int pc = pos_sel[b] + 1;
    const int slot = slot_ids[b];
    const int* srow = sel + (long long)b * sel_max;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW = blockDim.x >> 5;
    const int DPL = hd >> 5;

    const long long idx = ((long long)b * nh + qh) * ns_grid + split;
    if (start >= pc) {
        if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
        if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        return;
    }

    const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)qh * hd + lane * DPL;
    float qv[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) qv[i] = (i < DPL) ? b2f(qrow[i]) : 0.0f;

    float m = -1e30f, l = 0.0f;
    float acc[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = 0.0f;

    const int k_rb = KVFP4_ROW_BYTES(hd);            // K/V rows: 144 B at hd 256
    const int v_rb = KVFP4_ROW_BYTES(hd);
    const int lane_blk = (lane * DPL) / KVQ_BLK;     // the 16-block holding this lane's slice
    const int lane_off = (lane * DPL) % KVQ_BLK;     // its first code within the block (4-aligned)
    const long long kvbase = ((long long)slot * nkv + kvh) * stride;
    const unsigned char* kb = k_cache + kvbase * k_rb;
    const unsigned char* vb = v_cache + kvbase * v_rb;
    for (int r = start + warp; r < end; r += NW) {
        const int t = srow[r];
        const unsigned char* krow = kb + (long long)t * k_rb + lane_blk * 8;
        const float ksc = e4m3_f(kb[(long long)t * k_rb + hd / 2 + lane_blk]);
        const unsigned short* kcodes = (const unsigned short*)(krow + lane_off / 2);
        float kdq[SK_DPL_MAX];
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) kdq[i] = 0.0f;
        #pragma unroll
        for (int u = 0; u < SK_DPL_MAX / 4; u++) {
            if (u >= DPL / 4) break;
            const int codes = (int)kcodes[u];
            kdq[u * 4 + 0] = e2m1_f(codes & 0xF) * ksc;
            kdq[u * 4 + 1] = e2m1_f((codes >> 4) & 0xF) * ksc;
            kdq[u * 4 + 2] = e2m1_f((codes >> 8) & 0xF) * ksc;
            kdq[u * 4 + 3] = e2m1_f((codes >> 12) & 0xF) * ksc;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) s += qv[i] * kdq[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        s *= scale;

        const float m_new = fmaxf(m, s);
        const float a_old = __expf(m - m_new), a_cur = __expf(s - m_new);
        const unsigned char* vrow = vb + (long long)t * v_rb + lane_blk * 8;
        const float vsc = e4m3_f(vb[(long long)t * v_rb + hd / 2 + lane_blk]);
        const unsigned short* vcodes = (const unsigned short*)(vrow + lane_off / 2);
        float vdq[SK_DPL_MAX];
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) vdq[i] = 0.0f;
        #pragma unroll
        for (int u = 0; u < SK_DPL_MAX / 4; u++) {
            if (u >= DPL / 4) break;
            const int pk = (int)vcodes[u];   // SIGNED: `(pk & 0xF) - 7` in unsigned wraps nibble<7 to ~4.3e9
            vdq[u * 4 + 0] = e2m1_f(pk & 0xF) * vsc;
            vdq[u * 4 + 1] = e2m1_f((pk >> 4) & 0xF) * vsc;
            vdq[u * 4 + 2] = e2m1_f((pk >> 8) & 0xF) * vsc;
            vdq[u * 4 + 3] = e2m1_f((pk >> 12) & 0xF) * vsc;
        }
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = acc[i] * a_old + a_cur * vdq[i];
        m = m_new;
        l = l * a_old + a_cur;
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) if (i < DPL) sacc[warp * hd + lane * DPL + i] = acc[i];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();

    if (threadIdx.x < hd) {
        const int d = threadIdx.x;
        float mg = -1e30f;
        for (int w = 0; w < NW; w++) mg = fmaxf(mg, sm[w]);
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < NW; w++) {
            const float a = __expf(sm[w] - mg);
            num += sacc[w * hd + d] * a;
            den += sl[w] * a;
        }
        out_acc[idx * hd + d] = num;
        if (d == 0) { out_m[idx] = mg; out_l[idx] = den; }
    }
}

// 6c. Phase Q3: GQA-PACKED twins (`gqa_attn_sel_splitk_gq` for BF16 KV and
//     `gqa_attn_sel_splitk_k8v4_gq` for k8v4 KV). One block per (kvh, split, b) reads the
//     selected K/V rows ONCE and applies all `gqa_ratio <= 8` query heads simultaneously
//     (8x less KV DRAM traffic on Qwen4-35B-A3B decode/verify, 100% BIT-IDENTICAL per head!).
template<int FMT, int DPL_T>   // FMT: 0 = bf16, 1 = k8v4, 2 = nvfp4
__device__ __forceinline__ void gqa_sel_splitk_gq_impl(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const void* k_cache_v, const void* v_cache_v,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max)
{
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const float scale = 1.0f / sqrtf((float)hd);
    const int gqa_ratio = nh / nkv;
    const int stride  = (int)(bs_packed & 0xFFFFF);
    const int ns_grid = (int)((bs_packed >> 20) & 0x3F);
    const int B       = (int)((bs_packed >> 26) & 0x3F);
    const long long q_pitch = (bs_packed >> 32) & 0xFFFFF;

    const int blk = blockIdx.x;
    const int kvh = blk / (ns_grid * B);
    const int rem = blk % (ns_grid * B);
    const int split = rem / B;
    const int b = rem % B;
    const int pc = pos_sel[b] + 1;
    const int slot = slot_ids[b];
    const int* srow = sel + (long long)b * sel_max;

    const int ns = sk_nsplits(pc);
    if (split >= ns) return;
    const int split_size = (pc + ns - 1) / ns;
    const int start = split * split_size;
    const int end = min(start + split_size, pc);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW = blockDim.x >> 5;

    if (start >= pc) {
        #pragma unroll
        for (int g = 0; g < SK_GQA_MAX; g++) {
            if (g >= gqa_ratio) break;
            const long long idx = ((long long)b * nh + (kvh * gqa_ratio + g)) * ns_grid + split;
            if (threadIdx.x == 0) { out_m[idx] = -1e30f; out_l[idx] = 0.0f; }
            if (threadIdx.x < hd) out_acc[idx * hd + threadIdx.x] = 0.0f;
        }
        return;
    }

    float qv[SK_GQA_MAX][DPL_T];
    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; g++) {
        const int gs = min(g, gqa_ratio - 1);
        const __nv_bfloat16* qrow = q + (long long)b * q_pitch + (long long)(kvh * gqa_ratio + gs) * hd + lane * DPL_T;
        #pragma unroll
        for (int i = 0; i < DPL_T; i++) qv[g][i] = (g < gqa_ratio) ? b2f(qrow[i]) : 0.0f;
    }

    float m[SK_GQA_MAX], l[SK_GQA_MAX];
    float acc[SK_GQA_MAX][DPL_T];
    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; g++) {
        m[g] = -1e30f; l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL_T; i++) acc[g][i] = 0.0f;
    }

    const long long kvbase = ((long long)slot * nkv + kvh) * stride;
    const int k_rb = FMT == 2 ? KVFP4_ROW_BYTES(hd) : KV8_ROW_BYTES(hd);
    const int v_rb = FMT == 2 ? KVFP4_ROW_BYTES(hd) : KVQ_ROW_BYTES(hd);
    const int lane_blk = (lane * DPL_T) / KVQ_BLK;
    const int lane_off = (lane * DPL_T) % KVQ_BLK;
    const unsigned char* kb_q = reinterpret_cast<const unsigned char*>(k_cache_v) + kvbase * k_rb + (FMT == 2 ? lane_blk * 8 : lane_blk * 20);
    const unsigned char* vb_q = reinterpret_cast<const unsigned char*>(v_cache_v) + kvbase * v_rb + (FMT == 2 ? lane_blk * 8 : lane_blk * 12);
    const unsigned char* kb_base = reinterpret_cast<const unsigned char*>(k_cache_v) + kvbase * k_rb;
    const unsigned char* vb_base = reinterpret_cast<const unsigned char*>(v_cache_v) + kvbase * v_rb;
    const __nv_bfloat16* kb_bf = reinterpret_cast<const __nv_bfloat16*>(k_cache_v) + kvbase * hd + lane * DPL_T;
    const __nv_bfloat16* vb_bf = reinterpret_cast<const __nv_bfloat16*>(v_cache_v) + kvbase * hd + lane * DPL_T;

    for (int r = start + warp; r < end; r += NW) {
        const int t = srow[r];
        float kdq[DPL_T], vdq[DPL_T];
        if constexpr (FMT == 2) {
            const unsigned char* krow = kb_q + (long long)t * k_rb;
            const float ksc = e4m3_f(kb_base[(long long)t * k_rb + hd / 2 + lane_blk]);
            const unsigned short* kcodes = (const unsigned short*)(krow + lane_off / 2);
            const unsigned char* vrow = vb_q + (long long)t * v_rb;
            const float vsc = e4m3_f(vb_base[(long long)t * v_rb + hd / 2 + lane_blk]);
            const unsigned short* vcodes = (const unsigned short*)(vrow + lane_off / 2);
            #pragma unroll
            for (int u = 0; u < DPL_T / 4; u++) {
                const int pk = (int)kcodes[u];
                const int pv = (int)vcodes[u];
                kdq[u * 4 + 0] = e2m1_f(pk & 0xF) * ksc;
                kdq[u * 4 + 1] = e2m1_f((pk >> 4) & 0xF) * ksc;
                kdq[u * 4 + 2] = e2m1_f((pk >> 8) & 0xF) * ksc;
                kdq[u * 4 + 3] = e2m1_f((pk >> 12) & 0xF) * ksc;
                vdq[u * 4 + 0] = e2m1_f(pv & 0xF) * vsc;
                vdq[u * 4 + 1] = e2m1_f((pv >> 4) & 0xF) * vsc;
                vdq[u * 4 + 2] = e2m1_f((pv >> 8) & 0xF) * vsc;
                vdq[u * 4 + 3] = e2m1_f((pv >> 12) & 0xF) * vsc;
            }
        } else if constexpr (FMT == 1) {
            const unsigned char* krow = kb_q + (long long)t * k_rb;
            const float ksc = __half2float(__ushort_as_half(*(const unsigned short*)(krow + KVQ_BLK)));
            const uint32_t* kcodes = (const uint32_t*)(krow + lane_off);
            #pragma unroll
            for (int u = 0; u < DPL_T / 4; u++) {
                const uint32_t codes = kcodes[u];
                kdq[u * 4 + 0] = (float)((int8_t)(codes >> 0)) * ksc;
                kdq[u * 4 + 1] = (float)((int8_t)(codes >> 8)) * ksc;
                kdq[u * 4 + 2] = (float)((int8_t)(codes >> 16)) * ksc;
                kdq[u * 4 + 3] = (float)((int8_t)(codes >> 24)) * ksc;
            }
            const unsigned char* vrow = vb_q + (long long)t * v_rb;
            const float vsc = e4m3_f(vrow[8]);
            const unsigned short* vcodes = (const unsigned short*)(vrow + lane_off / 2);
            #pragma unroll
            for (int u = 0; u < DPL_T / 4; u++) {
                const int pk = (int)vcodes[u];
                vdq[u * 4 + 0] = (float)((pk & 0xF) - 7) * vsc;
                vdq[u * 4 + 1] = (float)(((pk >> 4) & 0xF) - 7) * vsc;
                vdq[u * 4 + 2] = (float)(((pk >> 8) & 0xF) - 7) * vsc;
                vdq[u * 4 + 3] = (float)(((pk >> 12) & 0xF) - 7) * vsc;
            }
        } else {
            const __nv_bfloat16* krow = kb_bf + (long long)t * hd;
            const __nv_bfloat16* vrow = vb_bf + (long long)t * hd;
            #pragma unroll
            for (int i = 0; i < DPL_T; i++) {
                kdq[i] = b2f(krow[i]);
                vdq[i] = b2f(vrow[i]);
            }
        }
        #pragma unroll
        for (int g = 0; g < SK_GQA_MAX; g++) {
            if (g >= gqa_ratio) break;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL_T; i++) s += qv[g][i] * kdq[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            s *= scale;
            const float m_new = fmaxf(m[g], s);
            const float a_old = __expf(m[g] - m_new), a_cur = __expf(s - m_new);
            #pragma unroll
            for (int i = 0; i < DPL_T; i++) acc[g][i] = acc[g][i] * a_old + a_cur * vdq[i];
            m[g] = m_new;
            l[g] = l[g] * a_old + a_cur;
        }
    }

    extern __shared__ float sh[];
    float* sacc = sh;
    float* sm   = sh + NW * hd;
    float* sl   = sm + NW;
    #pragma unroll
    for (int g = 0; g < SK_GQA_MAX; g++) {
        if (g >= gqa_ratio) break;
        #pragma unroll
        for (int i = 0; i < DPL_T; i++) sacc[warp * hd + lane * DPL_T + i] = acc[g][i];
        if (lane == 0) { sm[warp] = m[g]; sl[warp] = l[g]; }
        __syncthreads();
        const long long idx = ((long long)b * nh + (kvh * gqa_ratio + g)) * ns_grid + split;
        if (threadIdx.x < hd) {
            const int d = threadIdx.x;
            float mg = -1e30f;
            for (int w = 0; w < NW; w++) mg = fmaxf(mg, sm[w]);
            float num = 0.0f, den = 0.0f;
            for (int w = 0; w < NW; w++) {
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

extern "C" __global__ void gqa_attn_sel_splitk_gq(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_sel_splitk_gq_impl<0, 4>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
    else if (hd == 256) gqa_sel_splitk_gq_impl<0, 8>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
}

extern "C" __global__ void gqa_attn_sel_splitk_k8v4_gq(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const unsigned char* k_cache, const unsigned char* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_sel_splitk_gq_impl<1, 4>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
    else if (hd == 256) gqa_sel_splitk_gq_impl<1, 8>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
}

extern "C" __global__ void gqa_attn_sel_splitk_nvfp4_gq(
    float* out_m, float* out_l, float* out_acc,
    const __nv_bfloat16* q, const unsigned char* k_cache, const unsigned char* v_cache,
    const int* pos_sel, long long bs_packed, int nh_packed, const int* slot_ids,
    const int* sel, int sel_max) {
    const int hd = (nh_packed >> 10) & 0x3FF;
    if (hd == 128)      gqa_sel_splitk_gq_impl<2, 4>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
    else if (hd == 256) gqa_sel_splitk_gq_impl<2, 8>(out_m, out_l, out_acc, q, k_cache, v_cache, pos_sel, bs_packed, nh_packed, slot_ids, sel, sel_max);
}

// 7. gqa_attn_sel_prefill — causal prefill attention over per-query selection lists (one warp per
//    query, its whole softmax in registers, gqa_attn_prefill's arithmetic). Prefill is outside the
//    batch-invariance contract, so no split structure is needed. k/v pointers are the SLOT base.
//    grid (ceil(N/8) * nh), block 256.
extern "C" __global__ void gqa_attn_sel_prefill(__nv_bfloat16* out, const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, int stride, int nh_packed, float scale,
    int N, const int* sel, const int* pos_sel, int sel_max) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const int QT = blockDim.x >> 5;
    const int blk = blockIdx.x;
    const int tile = blk / nh, qh = blk % nh;
    const int kvh = qh / (nh / nkv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int DPL = hd >> 5;
    const int t = tile * QT + warp;
    if (t >= N) return;
    const int pc = pos_sel[t] + 1;
    const int* srow = sel + (long long)t * sel_max;

    const __nv_bfloat16* qrow = q + (long long)t * (nh * hd) + (long long)qh * hd + lane * DPL;
    float qv[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) qv[i] = (i < DPL) ? b2f(qrow[i]) : 0.0f;
    float m = -1e30f, l = 0.0f;
    float acc[SK_DPL_MAX];
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = 0.0f;
    const long long kvbase = (long long)kvh * stride;
    const __nv_bfloat16* kb = k_cache + kvbase * hd + lane * DPL;
    const __nv_bfloat16* vb = v_cache + kvbase * hd + lane * DPL;
    for (int r = 0; r < pc; r++) {
        const int tt = srow[r];
        const __nv_bfloat16* krow = kb + (long long)tt * hd;
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) s += qv[i] * ((i < DPL) ? b2f(krow[i]) : 0.0f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        s *= scale;
        const float m_new = fmaxf(m, s);
        const float a_old = __expf(m - m_new), a_cur = __expf(s - m_new);
        const __nv_bfloat16* vrow = vb + (long long)tt * hd;
        #pragma unroll
        for (int i = 0; i < SK_DPL_MAX; i++) acc[i] = acc[i] * a_old + a_cur * ((i < DPL) ? b2f(vrow[i]) : 0.0f);
        m = m_new;
        l = l * a_old + a_cur;
    }
    __nv_bfloat16* orow = out + (long long)t * (nh * hd) + (long long)qh * hd + lane * DPL;
    #pragma unroll
    for (int i = 0; i < SK_DPL_MAX; i++) if (i < DPL) orow[i] = f2b(l > 0.0f ? acc[i] / l : 0.0f);
}

// 8. raw-key compaction twin of compact_kv_b (an accepted tree path moved to contiguous columns).
extern "C" __global__ void qsa_compact_b(__nv_bfloat16* keys, __nv_bfloat16* scratch, const int* src_pos,
                                         int len, int pos_start, int slot, int stride, int hd, int dir) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len * hd) return;
    int k = idx / hd, dv = idx % hd;
    long long cache_pos = (dir == 0) ? (pos_start + src_pos[k]) : (pos_start + k);
    long long coff = ((long long)slot * stride + cache_pos) * hd + dv;
    long long soff = (long long)k * hd + dv;
    if (dir == 0) scratch[soff] = keys[coff]; else keys[coff] = scratch[soff];
}

// 4b. prefill score combine after the cuBLAS head GEMMs: G[h][t*nblk + j] = (q_{t,h} · K_j)/√hd
//     (alpha folded in), scores[t*nblk + j] = Σ_h relu(G) for j < (pos_start+t+1)/ratio.
extern "C" __global__ void qsa_score_combine_b(float* scores, const float* G, const QsaParams* p,
                                               int pos_start, int nch, int nblk) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)nch * nblk) return;
    const int t = (int)(idx / nblk), j = (int)(idx % nblk);
    if (j >= (pos_start + t + 1) / p->ratio) return;
    const long long hs = (long long)nch * nblk;
    float s = 0.0f;
    for (int h = 0; h < p->heads; h++) s += fmaxf(G[h * hs + idx], 0.0f);
    if (s == 0.0f) s = 0.0f;
    scores[idx] = s;
}

// 7b. gqa_attn_sel_prefill2 — the selected-list prefill attention, restructured for gathered rows:
//     one warp per (query, kv head, group of SEL_GS query heads) so a K/V row is fetched once per
//     group instead of once per head, and SEL_KU keys in flight per iteration (the selected rows have
//     no locality — the one-key loop of gqa_attn_sel_prefill was latency-bound: 250 ms/layer on a
//     7.3K prompt). Per-query arithmetic and order are unchanged (keys ascending, same lane dot /
//     xor-tree / online softmax), so the output is bit-identical to gqa_attn_sel_prefill.
//     hd <= 256. grid (ceil(N/8) * nkv * ngroups), block 256.
#define SEL_GS 4
#define SEL_KU 4
extern "C" __global__ void __launch_bounds__(256) gqa_attn_sel_prefill2(__nv_bfloat16* out, const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, int stride, int nh_packed, float scale,
    int N, const int* sel, const int* pos_sel, int sel_max) {
    const int nh  = nh_packed >> 20;
    const int hd  = (nh_packed >> 10) & 0x3FF;
    const int nkv = nh_packed & 0x3FF;
    const int G = nh / nkv;
    const int ngroups = (G + SEL_GS - 1) / SEL_GS;
    const int QT = blockDim.x >> 5;
    const int blk = blockIdx.x;
    const int tile = blk / (nkv * ngroups);
    const int rem = blk % (nkv * ngroups);
    const int kvh = rem / ngroups, grp = rem % ngroups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int DPL = hd >> 5;                    // <= 8
    const int t = tile * QT + warp;
    if (t >= N) return;
    const int pc = pos_sel[t] + 1;
    const int* srow = sel + (long long)t * sel_max;
    const int h0 = grp * SEL_GS;
    const int nhg = min(SEL_GS, G - h0);

    float qv[SEL_GS][8];
    #pragma unroll
    for (int g = 0; g < SEL_GS; g++) {
        const int qh = kvh * G + h0 + g;
        const __nv_bfloat16* qrow = q + (long long)t * (nh * hd) + (long long)qh * hd + lane * DPL;
        #pragma unroll
        for (int i = 0; i < 8; i++) qv[g][i] = (g < nhg && i < DPL) ? b2f(qrow[i]) : 0.0f;
    }
    float m[SEL_GS], l[SEL_GS], acc[SEL_GS][8];
    #pragma unroll
    for (int g = 0; g < SEL_GS; g++) { m[g] = -1e30f; l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[g][i] = 0.0f; }

    const long long kvbase = (long long)kvh * stride;
    const __nv_bfloat16* kb = k_cache + kvbase * hd + lane * DPL;
    const __nv_bfloat16* vb = v_cache + kvbase * hd + lane * DPL;
    for (int r0 = 0; r0 < pc; r0 += SEL_KU) {
        float kr[SEL_KU][8], vr[SEL_KU][8];
        #pragma unroll
        for (int u = 0; u < SEL_KU; u++) {
            const int r = min(r0 + u, pc - 1);          // clamp: surplus lanes recompute the last key, masked below
            const int tt = srow[r];
            const __nv_bfloat16* krow = kb + (long long)tt * hd;
            const __nv_bfloat16* vrow = vb + (long long)tt * hd;
            #pragma unroll
            for (int i = 0; i < 8; i++) { kr[u][i] = (i < DPL) ? b2f(krow[i]) : 0.0f; vr[u][i] = (i < DPL) ? b2f(vrow[i]) : 0.0f; }
        }
        float s[SEL_KU][SEL_GS];
        #pragma unroll
        for (int u = 0; u < SEL_KU; u++)
            #pragma unroll
            for (int g = 0; g < SEL_GS; g++) {
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) d += qv[g][i] * kr[u][i];
                s[u][g] = d;
            }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            #pragma unroll
            for (int u = 0; u < SEL_KU; u++)
                #pragma unroll
                for (int g = 0; g < SEL_GS; g++) s[u][g] += __shfl_xor_sync(0xffffffffu, s[u][g], off);
        #pragma unroll
        for (int u = 0; u < SEL_KU; u++) {
            if (r0 + u >= pc) break;
            #pragma unroll
            for (int g = 0; g < SEL_GS; g++) {
                const float sc = s[u][g] * scale;
                const float m_new = fmaxf(m[g], sc);
                const float a_old = __expf(m[g] - m_new), a_cur = __expf(sc - m_new);
                #pragma unroll
                for (int i = 0; i < 8; i++) acc[g][i] = acc[g][i] * a_old + a_cur * vr[u][i];
                m[g] = m_new;
                l[g] = l[g] * a_old + a_cur;
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < SEL_GS; g++) {
        if (g >= nhg) break;
        const int qh = kvh * G + h0 + g;
        __nv_bfloat16* orow = out + (long long)t * (nh * hd) + (long long)qh * hd + lane * DPL;
        #pragma unroll
        for (int i = 0; i < 8; i++) if (i < DPL) orow[i] = f2b(l[g] > 0.0f ? acc[g][i] / l[g] : 0.0f);
    }
}

// 7c. gqa_attn_sel_prefill_tc — Wave 4B SM121a BF16 Tensor-Core QSA prefill gather (hd == 256,
//     gqa <= 16). One 128-thread (4-warp) CTA serves ALL `G = nh / nkv` query heads of one
//     (query t, kv head kvh) simultaneously: each selected K/V row is staged ONCE per CTA via
//     cp.async into swizzled BF16 smem (32 keys/tile, 35.4 KiB static smem, 0 .local spills),
//     QK^T and PV run on native BF16 mma.sync.aligned.m16n8k16 with FP32 accumulation, and
//     online softmax runs once per 32-key tile. Eliminates 2x-8x redundant KV loads and scalar
//     FMA/shuffle overhead of gqa_attn_sel_prefill2 across all TP worlds (TP=1..8).
//     grid (N * nkv), block 128.
#define QSA_TC_TE 32
#define QSA_TC_PLD 40   // 80 B stride keeps Ps ldmatrix conflict-free
extern "C" __global__ void __launch_bounds__(128) gqa_attn_sel_prefill_tc(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    constexpr int HD = 256, TE = QSA_TC_TE;
    __shared__ __align__(16) __nv_bfloat16 Ks[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Vs[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Ps[16 * QSA_TC_PLD];
    __shared__ float Ss[16][TE + 1];
    __shared__ float s_al[16];
    __shared__ float s_l[16];
    __shared__ int s_ok[TE];

    const int nh  = nh_packed >> 20;
    const int nkv = nh_packed & 0x3FF;
    const int G   = nh / nkv;
    const int blk = blockIdx.x;
    // Schedule longest causal queries first to minimize wave-tail stragglers.
    const int t   = (N - 1) - (blk / nkv);
    const int kvh = blk % nkv;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int pc = pos_sel[t] + 1;
    const int* selrow = sel + (long long)t * sel_max;

    // Load all G <= 16 query heads of (t, kvh) into BF16 MMA A-fragments (rows >= G are zero).
    const bool r0ok = g < G;
    const bool r1ok = (g + 8) < G;
    const __nv_bfloat16* q0 = q + ((long long)t * nh + (long long)kvh * G + (r0ok ? g : 0)) * HD;
    const __nv_bfloat16* q1 = q + ((long long)t * nh + (long long)kvh * G + (r1ok ? (g + 8) : 0)) * HD;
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

    const int sh = tid >> 3, sub = tid & 7;
    float m_h = -INFINITY, l_h = 0.0f;

    const __nv_bfloat16* kb = k_cache + (long long)kvh * stride * HD;
    const __nv_bfloat16* vb = v_cache + (long long)kvh * stride * HD;

    for (int cb = 0; cb < pc; cb += TE) {
        __syncthreads();
        #pragma unroll
        for (int c = tid; c < TE * (HD >> 3); c += 128) {
            const int key = c >> 5;
            const int chunk = c & 31;
            const int gidx = cb + key;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            const bool valid = (tt >= 0 && tt < stride);
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            __nv_bfloat16* kd = Ks + key * HD + (cs << 3);
            __nv_bfloat16* vd = Vs + key * HD + (cs << 3);
            const __nv_bfloat16* gkP = kb + (long long)(valid ? tt : 0) * HD + (chunk << 3);
            const __nv_bfloat16* gvP = vb + (long long)(valid ? tt : 0) * HD + (chunk << 3);
            fa_cp16(kd, gkP, valid);
            fa_cp16(vd, gvP, valid);
        }
        if (tid < TE) {
            const int gidx = cb + tid;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            s_ok[tid] = (tt >= 0 && tt < stride) ? 1 : 0;
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();

        // ===== QK^T: warp w scores keys 8w..8w+7 across full HD=256 =====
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

        // ===== Online softmax (once per 32-key tile, 16 heads x 8 sub-threads) =====
        {
            float v[4], tmax = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                v[i] = (sh < G) ? Ss[sh][4 * sub + i] : -INFINITY;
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
            *reinterpret_cast<uint2*>(Ps + sh * QSA_TC_PLD + 4 * sub) =
                make_uint2(fa_cvt2(p[0], p[1]), fa_cvt2(p[2], p[3]));
            if (sub == 0) s_al[sh] = al;
        }
        __syncthreads();

        // ===== O = O * alpha + P @ V (warp w owns 64 output dims: 64w..64w+63) =====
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

    if (sub == 0 && sh < G) s_l[sh] = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int head = g + 8 * hh;
        if (head >= G) continue;
        const float inv = s_l[head];
        __nv_bfloat16* orow = out + ((long long)t * nh + (long long)kvh * G + head) * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(orow + 8 * j) = fa_cvt2(o[j][2 * hh] * inv, o[j][2 * hh + 1] * inv);
        }
    }
}

// 7d. gqa_attn_sel_prefill_tc_k8v4 — Direct on-the-fly k8v4 SM121a BF16 Tensor-Core QSA prefill
//     gather (hd == 256, gqa <= 16). Reads K (20 B/16: 16x int8 + fp16 scale) and V (12 B/16:
//     16x u4 + e4m3 scale) directly for ONLY the selected rows in `sel`, dequantizing straight
//     into swizzled BF16 smem (Ks/Vs) with ZERO kv_mirror and ZERO O(L^2) full-cache BF16 dequant
//     all the way to 1M context. Bit-identical to dequant_kv_k8v4/q4 -> gqa_attn_sel_prefill_tc.
//     grid (N * nkv), block 128, 35.4 KiB static smem, 0 .local spills.
extern "C" __global__ void __launch_bounds__(128) gqa_attn_sel_prefill_tc_k8v4(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const unsigned char* __restrict__ k_cache, const unsigned char* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    constexpr int HD = 256, TE = QSA_TC_TE;
    constexpr int K_RB = KV8_ROW_BYTES(HD); // 320 B/row (16 blocks x 20 B)
    constexpr int V_RB = KVQ_ROW_BYTES(HD); // 192 B/row (16 blocks x 12 B)
    __shared__ __align__(16) __nv_bfloat16 Ks[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Vs[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Ps[16 * QSA_TC_PLD];
    __shared__ float Ss[16][TE + 1];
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

    const bool r0ok = g < G;
    const bool r1ok = (g + 8) < G;
    const __nv_bfloat16* q0 = q + ((long long)t * nh + (long long)kvh * G + (r0ok ? g : 0)) * HD;
    const __nv_bfloat16* q1 = q + ((long long)t * nh + (long long)kvh * G + (r1ok ? (g + 8) : 0)) * HD;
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

    const int sh = tid >> 3, sub = tid & 7;
    float m_h = -INFINITY, l_h = 0.0f;

    const unsigned char* kb = k_cache + (long long)kvh * stride * K_RB;
    const unsigned char* vb = v_cache + (long long)kvh * stride * V_RB;

    for (int cb = 0; cb < pc; cb += TE) {
        __syncthreads();
        // 32 keys x 16 blocks/key = 512 16-elem k8v4 blocks -> 4 blocks per thread.
        #pragma unroll
        for (int b = tid; b < TE * 16; b += 128) {
            const int key = b >> 4;
            const int qb  = b & 15;
            const int gidx = cb + key;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            const int chunk0 = qb << 1;
            const int chunk1 = chunk0 + 1;
            const int cs0 = (chunk0 & 24) | ((chunk0 & 7) ^ (key & 7));
            const int cs1 = (chunk1 & 24) | ((chunk1 & 7) ^ (key & 7));
            uint4* kd0 = reinterpret_cast<uint4*>(Ks + key * HD + (cs0 << 3));
            uint4* kd1 = reinterpret_cast<uint4*>(Ks + key * HD + (cs1 << 3));
            uint4* vd0 = reinterpret_cast<uint4*>(Vs + key * HD + (cs0 << 3));
            uint4* vd1 = reinterpret_cast<uint4*>(Vs + key * HD + (cs1 << 3));
            if (tt >= 0) {
                const unsigned char* kp = kb + (long long)tt * K_RB + qb * 20;
                const float ksc = __half2float(__ushort_as_half(*(const unsigned short*)(kp + 16)));
                const uint32_t k0 = *reinterpret_cast<const uint32_t*>(kp + 0);
                const uint32_t k1 = *reinterpret_cast<const uint32_t*>(kp + 4);
                const uint32_t k2 = *reinterpret_cast<const uint32_t*>(kp + 8);
                const uint32_t k3 = *reinterpret_cast<const uint32_t*>(kp + 12);
                *kd0 = make_uint4(
                    fa_cvt2((float)(int8_t)(k0) * ksc,        (float)(int8_t)(k0 >> 8) * ksc),
                    fa_cvt2((float)(int8_t)(k0 >> 16) * ksc,  (float)(int8_t)(k0 >> 24) * ksc),
                    fa_cvt2((float)(int8_t)(k1) * ksc,        (float)(int8_t)(k1 >> 8) * ksc),
                    fa_cvt2((float)(int8_t)(k1 >> 16) * ksc,  (float)(int8_t)(k1 >> 24) * ksc));
                *kd1 = make_uint4(
                    fa_cvt2((float)(int8_t)(k2) * ksc,        (float)(int8_t)(k2 >> 8) * ksc),
                    fa_cvt2((float)(int8_t)(k2 >> 16) * ksc,  (float)(int8_t)(k2 >> 24) * ksc),
                    fa_cvt2((float)(int8_t)(k3) * ksc,        (float)(int8_t)(k3 >> 8) * ksc),
                    fa_cvt2((float)(int8_t)(k3 >> 16) * ksc,  (float)(int8_t)(k3 >> 24) * ksc));

                const unsigned char* vp = vb + (long long)tt * V_RB + qb * 12;
                const float vsc = e4m3_f(vp[8]);
                const uint32_t v0 = *reinterpret_cast<const uint32_t*>(vp + 0);
                const uint32_t v1 = *reinterpret_cast<const uint32_t*>(vp + 4);
                *vd0 = make_uint4(
                    fa_cvt2((float)((int)(v0 & 0xFu) - 7) * vsc,         (float)((int)((v0 >> 4) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v0 >> 8) & 0xFu) - 7) * vsc,  (float)((int)((v0 >> 12) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v0 >> 16) & 0xFu) - 7) * vsc, (float)((int)((v0 >> 20) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v0 >> 24) & 0xFu) - 7) * vsc, (float)((int)((v0 >> 28) & 0xFu) - 7) * vsc));
                *vd1 = make_uint4(
                    fa_cvt2((float)((int)(v1 & 0xFu) - 7) * vsc,         (float)((int)((v1 >> 4) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v1 >> 8) & 0xFu) - 7) * vsc,  (float)((int)((v1 >> 12) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v1 >> 16) & 0xFu) - 7) * vsc, (float)((int)((v1 >> 20) & 0xFu) - 7) * vsc),
                    fa_cvt2((float)((int)((v1 >> 24) & 0xFu) - 7) * vsc, (float)((int)((v1 >> 28) & 0xFu) - 7) * vsc));
            } else {
                *kd0 = make_uint4(0u, 0u, 0u, 0u);
                *kd1 = make_uint4(0u, 0u, 0u, 0u);
                *vd0 = make_uint4(0u, 0u, 0u, 0u);
                *vd1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < TE) {
            const int gidx = cb + tid;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            s_ok[tid] = (tt >= 0 && tt < stride) ? 1 : 0;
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
                v[i] = (sh < G) ? Ss[sh][4 * sub + i] : -INFINITY;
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
            *reinterpret_cast<uint2*>(Ps + sh * QSA_TC_PLD + 4 * sub) =
                make_uint2(fa_cvt2(p[0], p[1]), fa_cvt2(p[2], p[3]));
            if (sub == 0) s_al[sh] = al;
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

    if (sub == 0 && sh < G) s_l[sh] = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int head = g + 8 * hh;
        if (head >= G) continue;
        const float inv = s_l[head];
        __nv_bfloat16* orow = out + ((long long)t * nh + (long long)kvh * G + head) * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(orow + 8 * j) = fa_cvt2(o[j][2 * hh] * inv, o[j][2 * hh + 1] * inv);
        }
    }
}

// 7e. gqa_attn_sel_prefill_tc_nvfp4 — NVFP4 twin of gqa_attn_sel_prefill_tc_k8v4.
extern "C" __global__ void __launch_bounds__(128) gqa_attn_sel_prefill_tc_nvfp4(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const unsigned char* __restrict__ k_cache, const unsigned char* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    constexpr int HD = 256, TE = QSA_TC_TE;
    constexpr int K_RB = KVFP4_ROW_BYTES(HD); // 144 B/row
    constexpr int V_RB = KVFP4_ROW_BYTES(HD); // 144 B/row
    __shared__ __align__(16) __nv_bfloat16 Ks[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Vs[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Ps[16 * QSA_TC_PLD];
    __shared__ float Ss[16][TE + 1];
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

    const bool r0ok = g < G;
    const bool r1ok = (g + 8) < G;
    const __nv_bfloat16* q0 = q + ((long long)t * nh + (long long)kvh * G + (r0ok ? g : 0)) * HD;
    const __nv_bfloat16* q1 = q + ((long long)t * nh + (long long)kvh * G + (r1ok ? (g + 8) : 0)) * HD;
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

    const int sh = tid >> 3, sub = tid & 7;
    float m_h = -INFINITY, l_h = 0.0f;

    const unsigned char* kb = k_cache + (long long)kvh * stride * K_RB;
    const unsigned char* vb = v_cache + (long long)kvh * stride * V_RB;

    for (int cb = 0; cb < pc; cb += TE) {
        __syncthreads();
        #pragma unroll
        for (int b = tid; b < TE * 16; b += 128) {
            const int key = b >> 4;
            const int qb  = b & 15;
            const int gidx = cb + key;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            const int chunk0 = qb << 1;
            const int chunk1 = chunk0 + 1;
            const int cs0 = (chunk0 & 24) | ((chunk0 & 7) ^ (key & 7));
            const int cs1 = (chunk1 & 24) | ((chunk1 & 7) ^ (key & 7));
            uint4* kd0 = reinterpret_cast<uint4*>(Ks + key * HD + (cs0 << 3));
            uint4* kd1 = reinterpret_cast<uint4*>(Ks + key * HD + (cs1 << 3));
            uint4* vd0 = reinterpret_cast<uint4*>(Vs + key * HD + (cs0 << 3));
            uint4* vd1 = reinterpret_cast<uint4*>(Vs + key * HD + (cs1 << 3));
            if (tt >= 0) {
                const unsigned char* kp = kb + (long long)tt * K_RB + qb * 8;
                const float ksc = e4m3_f(kb[(long long)tt * K_RB + HD / 2 + qb]);
                const uint32_t k0 = *reinterpret_cast<const uint32_t*>(kp + 0);
                const uint32_t k1 = *reinterpret_cast<const uint32_t*>(kp + 4);
                *kd0 = make_uint4(
                    fa_cvt2(e2m1_f(k0 & 0xFu) * ksc,         e2m1_f((k0 >> 4) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k0 >> 8) & 0xFu) * ksc,  e2m1_f((k0 >> 12) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k0 >> 16) & 0xFu) * ksc, e2m1_f((k0 >> 20) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k0 >> 24) & 0xFu) * ksc, e2m1_f((k0 >> 28) & 0xFu) * ksc));
                *kd1 = make_uint4(
                    fa_cvt2(e2m1_f(k1 & 0xFu) * ksc,         e2m1_f((k1 >> 4) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k1 >> 8) & 0xFu) * ksc,  e2m1_f((k1 >> 12) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k1 >> 16) & 0xFu) * ksc, e2m1_f((k1 >> 20) & 0xFu) * ksc),
                    fa_cvt2(e2m1_f((k1 >> 24) & 0xFu) * ksc, e2m1_f((k1 >> 28) & 0xFu) * ksc));

                const unsigned char* vp = vb + (long long)tt * V_RB + qb * 8;
                const float vsc = e4m3_f(vb[(long long)tt * V_RB + HD / 2 + qb]);
                const uint32_t v0 = *reinterpret_cast<const uint32_t*>(vp + 0);
                const uint32_t v1 = *reinterpret_cast<const uint32_t*>(vp + 4);
                *vd0 = make_uint4(
                    fa_cvt2(e2m1_f(v0 & 0xFu) * vsc,         e2m1_f((v0 >> 4) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v0 >> 8) & 0xFu) * vsc,  e2m1_f((v0 >> 12) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v0 >> 16) & 0xFu) * vsc, e2m1_f((v0 >> 20) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v0 >> 24) & 0xFu) * vsc, e2m1_f((v0 >> 28) & 0xFu) * vsc));
                *vd1 = make_uint4(
                    fa_cvt2(e2m1_f(v1 & 0xFu) * vsc,         e2m1_f((v1 >> 4) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v1 >> 8) & 0xFu) * vsc,  e2m1_f((v1 >> 12) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v1 >> 16) & 0xFu) * vsc, e2m1_f((v1 >> 20) & 0xFu) * vsc),
                    fa_cvt2(e2m1_f((v1 >> 24) & 0xFu) * vsc, e2m1_f((v1 >> 28) & 0xFu) * vsc));
            } else {
                *kd0 = make_uint4(0u, 0u, 0u, 0u);
                *kd1 = make_uint4(0u, 0u, 0u, 0u);
                *vd0 = make_uint4(0u, 0u, 0u, 0u);
                *vd1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < TE) {
            const int gidx = cb + tid;
            const int tt = (gidx < pc) ? selrow[gidx] : -1;
            s_ok[tid] = (tt >= 0 && tt < stride) ? 1 : 0;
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
                v[i] = (sh < G) ? Ss[sh][4 * sub + i] : -INFINITY;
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
            *reinterpret_cast<uint2*>(Ps + sh * QSA_TC_PLD + 4 * sub) =
                make_uint2(fa_cvt2(p[0], p[1]), fa_cvt2(p[2], p[3]));
            if (sub == 0) s_al[sh] = al;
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

    if (sub == 0 && sh < G) s_l[sh] = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int head = g + 8 * hh;
        if (head >= G) continue;
        const float inv = s_l[head];
        __nv_bfloat16* orow = out + ((long long)t * nh + (long long)kvh * G + head) * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(orow + 8 * j) = fa_cvt2(o[j][2 * hh] * inv, o[j][2 * hh + 1] * inv);
        }
    }
}

// 7e. Phase Q2: True ADIndex G=8 Shared-Bank Tiled QSA Tensor-Core Prefill
//     (`gqa_attn_sel_prefill_tc_g8` for BF16 KV and `gqa_attn_sel_prefill_tc_k8v4_g8` for k8v4).
//     Requires `hd == 256`, `G = nh / nkv <= 8` (Qwen4-35B-A3B: nh=16, nkv=2, G=8), and
//     ADIndex `group_sz == 16` selection lists (every 8-query CTA sits strictly inside one
//     16-query ADIndex group).
//     4 warp-groups (512 threads) share ONE cooperative `Ks/Vs` tile load across 8 consecutive
//     queries (2 queries x 8 heads = 16 MMA rows per warp-group -> 100% full m16n8k16 M-tile!),
//     cutting QSA prefill KV DRAM traffic by 8x with 100% exact per-query causal tail masking!
//     Grid: (ceil(N / 8) * nkv, 1, 1), Block: (512, 1, 1), 44.9 KiB static SMEM, 0 .local spills.
template <int FMT>   // 0 = bf16, 1 = k8v4, 2 = nvfp4
__device__ __forceinline__ void gqa_attn_sel_prefill_tc_g8_impl(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v, const void* __restrict__ v_cache_v,
    int stride, int nh_packed, float scale,
    int N, long long pos_ratio,
    const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max
) {
    const int pos_start = (int)(pos_ratio >> 16);
    const int ratio     = (int)(pos_ratio & 0xFFFF);
    constexpr int HD = 256, TE = QSA_TC_TE;
    constexpr int K_RB = FMT == 2 ? KVFP4_ROW_BYTES(HD) : KV8_ROW_BYTES(HD);
    constexpr int V_RB = FMT == 2 ? KVFP4_ROW_BYTES(HD) : KVQ_ROW_BYTES(HD);

    __shared__ __align__(16) __nv_bfloat16 Ks[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Vs[TE * HD];
    __shared__ __align__(16) __nv_bfloat16 Ps[4][16 * QSA_TC_PLD];
    __shared__ float Ss[4][16][TE + 1];
    __shared__ float s_al[4][16];
    __shared__ float s_l[4][16];
    __shared__ int s_meta[4]; // [n_shared, cut, n_local, tail_mask]

    const int nh  = nh_packed >> 20;
    const int nkv = nh_packed & 0x3FF;
    const int G   = nh / nkv;
    const int blk = blockIdx.x;
    const int n_grp = (N + 7) >> 3;
    const int g_idx = (n_grp - 1) - (blk / nkv);
    const int kvh   = blk % nkv;
    const int t0    = g_idx * 8;
    const int t_last = (t0 + 7 < N) ? (t0 + 7) : (N - 1);

    const int tid  = threadIdx.x;
    const int wg   = tid >> 7;         // 0..3 (each warp-group owns 2 queries: qa, qb)
    const int ltid = tid & 127;        // 0..127 inside warp-group
    const int warp = ltid >> 5;        // 0..3
    const int lane = ltid & 31;        // 0..31
    const int g    = lane >> 2;        // 0..7
    const int tq   = lane & 3;         // 0..3
    const int qa   = t0 + 2 * wg;
    const int qb   = qa + 1;

    const int* selrow = sel + (long long)t_last * sel_max;
    const int pc_last = pos_sel[t_last] + 1;

    if (tid == 0) {
        const int pos0 = pos_start + t0;
        const int cut  = ((pos0 + 1) / ratio) * ratio;
        int n_sh = pc_last;
        unsigned tmask = 0u;
        while (n_sh > 0) {
            const int tt = selrow[n_sh - 1];
            if (tt < cut) break;
            const int off = tt - cut;
            if (off >= 0 && off < 32) tmask |= (1u << off);
            --n_sh;
        }
        const int n_loc = (pos_start + t_last + 1) - cut;
        s_meta[0] = n_sh;
        s_meta[1] = cut;
        s_meta[2] = (n_loc > 0) ? ((n_loc <= TE) ? n_loc : TE) : 0;
        s_meta[3] = (int)tmask;
    }

    // Load qa (rows 0..G-1) and qb (rows 8..8+G-1) into BF16 MMA A-fragments.
    const bool r0ok = (qa < N) && (g < G);
    const bool r1ok = (qb < N) && (g < G);
    const __nv_bfloat16* q0 = q + ((long long)(r0ok ? qa : 0) * nh + (long long)kvh * G + (r0ok ? g : 0)) * HD;
    const __nv_bfloat16* q1 = q + ((long long)(r1ok ? qb : 0) * nh + (long long)kvh * G + (r1ok ? g : 0)) * HD;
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

    const int sh  = ltid >> 3;         // 0..15 (rows 0..7 = qa heads, rows 8..15 = qb heads)
    const int sub = ltid & 7;          // 0..7
    const bool sh_ok = (sh < 8) ? (qa < N && sh < G) : (qb < N && (sh - 8) < G);
    float m_h = -INFINITY, l_h = 0.0f;

    __syncthreads();
    const int n_shared = s_meta[0];
    const int cut      = s_meta[1];
    const int n_local  = s_meta[2];
    const unsigned tail_mask = (unsigned)s_meta[3];

    const int pos_a    = pos_start + qa;
    const int nb_a_cut = ((pos_a + 1) / ratio) * ratio;
    const int pos_b    = pos_start + qb;
    const int nb_b_cut = ((pos_b + 1) / ratio) * ratio;

    const int n_shared_tiles = (n_shared + TE - 1) / TE;
    const int total_tiles    = n_shared_tiles + ((n_local > 0) ? 1 : 0);

    const __nv_bfloat16* kb_bf = reinterpret_cast<const __nv_bfloat16*>(k_cache_v) + (long long)kvh * stride * HD;
    const __nv_bfloat16* vb_bf = reinterpret_cast<const __nv_bfloat16*>(v_cache_v) + (long long)kvh * stride * HD;
    const unsigned char* kb_q  = reinterpret_cast<const unsigned char*>(k_cache_v) + (long long)kvh * stride * K_RB;
    const unsigned char* vb_q  = reinterpret_cast<const unsigned char*>(v_cache_v) + (long long)kvh * stride * V_RB;

    for (int tile_i = 0; tile_i < total_tiles; ++tile_i) {
        const bool is_local = (tile_i == n_shared_tiles);
        const int cb = tile_i * TE;
        __syncthreads();

        if constexpr (FMT == 2) {
            const int key   = tid >> 4;
            const int blk16 = tid & 15;
            const int tt = is_local
                ? ((key < n_local) ? (cut + key) : -1)
                : ((cb + key < n_shared) ? selrow[cb + key] : -1);
            const int c0 = blk16 << 1;
            const int cs0 = (c0 & 24) | ((c0 & 7) ^ (key & 7));
            const int cs1 = ((c0 + 1) & 24) | (((c0 + 1) & 7) ^ (key & 7));
            uint4* kd0 = reinterpret_cast<uint4*>(Ks + key * HD + (cs0 << 3));
            uint4* kd1 = reinterpret_cast<uint4*>(Ks + key * HD + (cs1 << 3));
            uint4* vd0 = reinterpret_cast<uint4*>(Vs + key * HD + (cs0 << 3));
            uint4* vd1 = reinterpret_cast<uint4*>(Vs + key * HD + (cs1 << 3));
            if (tt >= 0) {
                const unsigned char* kp = kb_q + (long long)tt * K_RB + blk16 * 8;
                const float ksc = e4m3_f(kb_q[(long long)tt * K_RB + HD / 2 + blk16]);
                const unsigned* kw = reinterpret_cast<const unsigned*>(kp);
                auto cvt4 = [](unsigned hw, float sc) -> uint2 {
                    return make_uint2(
                        fa_cvt2(e2m1_f(hw & 0xFu) * sc, e2m1_f((hw >> 4) & 0xFu) * sc),
                        fa_cvt2(e2m1_f((hw >> 8) & 0xFu) * sc, e2m1_f((hw >> 12) & 0xFu) * sc));
                };
                const uint2 ka = cvt4(kw[0] & 0xFFFFu, ksc), kb2 = cvt4(kw[0] >> 16, ksc);
                const uint2 kc2 = cvt4(kw[1] & 0xFFFFu, ksc), kd2 = cvt4(kw[1] >> 16, ksc);
                *kd0 = make_uint4(ka.x, ka.y, kb2.x, kb2.y);
                *kd1 = make_uint4(kc2.x, kc2.y, kd2.x, kd2.y);
                const unsigned char* vp = vb_q + (long long)tt * V_RB + blk16 * 8;
                const float vsc = e4m3_f(vb_q[(long long)tt * V_RB + HD / 2 + blk16]);
                const unsigned* vw = reinterpret_cast<const unsigned*>(vp);
                const uint2 va = cvt4(vw[0] & 0xFFFFu, vsc), vb2 = cvt4(vw[0] >> 16, vsc);
                const uint2 vc2 = cvt4(vw[1] & 0xFFFFu, vsc), vd2 = cvt4(vw[1] >> 16, vsc);
                *vd0 = make_uint4(va.x, va.y, vb2.x, vb2.y);
                *vd1 = make_uint4(vc2.x, vc2.y, vd2.x, vd2.y);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *kd0 = z; *kd1 = z; *vd0 = z; *vd1 = z;
            }
        } else if constexpr (FMT == 1) {
            // 512 threads == 32 keys x 16 blocks -> 1 block per thread, zero loop!
            const int key   = tid >> 4;
            const int blk16 = tid & 15;
            const int tt = is_local
                ? ((key < n_local) ? (cut + key) : -1)
                : ((cb + key < n_shared) ? selrow[cb + key] : -1);
            const int c0 = blk16 << 1;
            const int cs0 = (c0 & 24) | ((c0 & 7) ^ (key & 7));
            const int cs1 = ((c0 + 1) & 24) | (((c0 + 1) & 7) ^ (key & 7));
            uint4* kd0 = reinterpret_cast<uint4*>(Ks + key * HD + (cs0 << 3));
            uint4* kd1 = reinterpret_cast<uint4*>(Ks + key * HD + (cs1 << 3));
            uint4* vd0 = reinterpret_cast<uint4*>(Vs + key * HD + (cs0 << 3));
            uint4* vd1 = reinterpret_cast<uint4*>(Vs + key * HD + (cs1 << 3));
            if (tt >= 0) {
                const unsigned char* kp = kb_q + (long long)tt * K_RB + blk16 * 20;
                const float ksc = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(kp + 16)));
                const unsigned* kw = reinterpret_cast<const unsigned*>(kp); // 20B stride is 4B-aligned!
                auto cvt4k = [ksc](unsigned w) -> uint2 {
                    return make_uint2(
                        fa_cvt2((float)((int8_t)(w & 0xFFu)) * ksc, (float)((int8_t)((w >> 8) & 0xFFu)) * ksc),
                        fa_cvt2((float)((int8_t)((w >> 16) & 0xFFu)) * ksc, (float)((int8_t)((w >> 24) & 0xFFu)) * ksc));
                };
                const uint2 ka = cvt4k(kw[0]), kb2 = cvt4k(kw[1]), kc2 = cvt4k(kw[2]), kd2 = cvt4k(kw[3]);
                *kd0 = make_uint4(ka.x, ka.y, kb2.x, kb2.y);
                *kd1 = make_uint4(kc2.x, kc2.y, kd2.x, kd2.y);

                const unsigned char* vp = vb_q + (long long)tt * V_RB + blk16 * 12;
                const float vsc = e4m3_f(vp[8]);
                const unsigned* vw = reinterpret_cast<const unsigned*>(vp); // 12B stride is 4B-aligned!
                auto cvt4v = [vsc](unsigned hw) -> uint2 {
                    return make_uint2(
                        fa_cvt2((float)((int)(hw & 0xFu) - 7) * vsc, (float)((int)((hw >> 4) & 0xFu) - 7) * vsc),
                        fa_cvt2((float)((int)((hw >> 8) & 0xFu) - 7) * vsc, (float)((int)((hw >> 12) & 0xFu) - 7) * vsc));
                };
                const uint2 va = cvt4v(vw[0] & 0xFFFFu), vb2 = cvt4v(vw[0] >> 16);
                const uint2 vc2 = cvt4v(vw[1] & 0xFFFFu), vd2 = cvt4v(vw[1] >> 16);
                *vd0 = make_uint4(va.x, va.y, vb2.x, vb2.y);
                *vd1 = make_uint4(vc2.x, vc2.y, vd2.x, vd2.y);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *kd0 = z; *kd1 = z; *vd0 = z; *vd1 = z;
            }
        } else {
            // BF16 KV: 32 keys x 32 chunks = 1024 16B chunks -> 2 chunks/thread via cp.async!
            #pragma unroll
            for (int c = tid; c < TE * (HD >> 3); c += 512) {
                const int key   = c >> 5;
                const int chunk = c & 31;
                const int tt = is_local
                    ? ((key < n_local) ? (cut + key) : -1)
                    : ((cb + key < n_shared) ? selrow[cb + key] : -1);
                const bool valid = (tt >= 0);
                const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
                fa_cp16(Ks + key * HD + (cs << 3), kb_bf + (long long)(valid ? tt : 0) * HD + (chunk << 3), valid);
                fa_cp16(Vs + key * HD + (cs << 3), vb_bf + (long long)(valid ? tt : 0) * HD + (chunk << 3), valid);
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        // ===== QK^T (each warp-group scores its own qa & qb against shared Ks) =====
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ks += 2) {
            const int key   = 8 * warp + (lane & 7);
            const int chunk = 2 * ks + (lane >> 3);
            const int cs    = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            unsigned r0, r1, r2, r3;
            fa_ldm_x4(r0, r1, r2, r3, (unsigned)__cvta_generic_to_shared(Ks + key * HD + (cs << 3)));
            const unsigned b0[2] = {r0, r1}, b1[2] = {r2, r3};
            fa_mma_m16n8k16(s, qf[ks], b0);
            fa_mma_m16n8k16(s, qf[ks + 1], b1);
        }
        {
            const int k0 = 8 * warp + 2 * tq;
            const int k1 = k0 + 1;
            bool va0, va1, vb0, vb1;
            if (!is_local) {
                va0 = vb0 = (cb + k0 < n_shared);
                va1 = vb1 = (cb + k1 < n_shared);
            } else {
                const int tt0 = cut + k0, tt1 = cut + k1;
                const bool in_l0 = (k0 < n_local), in_l1 = (k1 < n_local);
                const bool m0 = ((tail_mask >> k0) & 1u) != 0u;
                const bool m1 = ((tail_mask >> k1) & 1u) != 0u;
                va0 = in_l0 && ((tt0 < nb_a_cut) ? m0 : (tt0 <= pos_a));
                va1 = in_l1 && ((tt1 < nb_a_cut) ? m1 : (tt1 <= pos_a));
                vb0 = in_l0 && ((tt0 < nb_b_cut) ? m0 : (tt0 <= pos_b));
                vb1 = in_l1 && ((tt1 < nb_b_cut) ? m1 : (tt1 <= pos_b));
            }
            Ss[wg][g][k0]         = va0 ? s[0] * scale : -INFINITY;
            Ss[wg][g][k1]         = va1 ? s[1] * scale : -INFINITY;
            Ss[wg][g + 8][k0]     = vb0 ? s[2] * scale : -INFINITY;
            Ss[wg][g + 8][k1]     = vb1 ? s[3] * scale : -INFINITY;
        }
        __syncthreads();

        // ===== Online softmax (independent per warp-group) =====
        {
            float v[4], tmax = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                v[i] = sh_ok ? Ss[wg][sh][4 * sub + i] : -INFINITY;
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
            *reinterpret_cast<uint2*>(Ps[wg] + sh * QSA_TC_PLD + 4 * sub) =
                make_uint2(fa_cvt2(p[0], p[1]), fa_cvt2(p[2], p[3]));
            if (sub == 0) s_al[wg][sh] = al;
        }
        __syncthreads();

        // ===== O = O * alpha + P @ V (each warp-group reads shared Vs) =====
        {
            const float a0 = s_al[wg][g], a1 = s_al[wg][g + 8];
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
                fa_ldm_x4(pa[0], pa[1], pa[2], pa[3], (unsigned)__cvta_generic_to_shared(Ps[wg] + rr * QSA_TC_PLD + cc));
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

    if (sub == 0 && sh_ok) s_l[wg][sh] = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    __syncthreads();
    if (r0ok) {
        const float inv = s_l[wg][g];
        __nv_bfloat16* orow = out + ((long long)qa * nh + (long long)kvh * G + g) * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(orow + 8 * j) = fa_cvt2(o[j][0] * inv, o[j][1] * inv);
        }
    }
    if (r1ok) {
        const float inv = s_l[wg][g + 8];
        __nv_bfloat16* orow = out + ((long long)qb * nh + (long long)kvh * G + g) * HD + 64 * warp + 2 * tq;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            *reinterpret_cast<unsigned*>(orow + 8 * j) = fa_cvt2(o[j][2] * inv, o[j][3] * inv);
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) gqa_attn_sel_prefill_tc_g8(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, long long pos_ratio,
    const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    gqa_attn_sel_prefill_tc_g8_impl<0>(out, q, k_cache, v_cache, stride, nh_packed, scale, N, pos_ratio, sel, pos_sel, sel_max);
}

extern "C" __global__ void __launch_bounds__(512, 1) gqa_attn_sel_prefill_tc_k8v4_g8(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const unsigned char* __restrict__ k_cache, const unsigned char* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, long long pos_ratio,
    const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    gqa_attn_sel_prefill_tc_g8_impl<1>(out, q, k_cache, v_cache, stride, nh_packed, scale, N, pos_ratio, sel, pos_sel, sel_max);
}

extern "C" __global__ void __launch_bounds__(512, 1) gqa_attn_sel_prefill_tc_nvfp4_g8(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const unsigned char* __restrict__ k_cache, const unsigned char* __restrict__ v_cache,
    int stride, int nh_packed, float scale,
    int N, long long pos_ratio,
    const int* __restrict__ sel, const int* __restrict__ pos_sel, int sel_max) {
    gqa_attn_sel_prefill_tc_g8_impl<2>(out, q, k_cache, v_cache, stride, nh_packed, scale, N, pos_ratio, sel, pos_sel, sel_max);
}

