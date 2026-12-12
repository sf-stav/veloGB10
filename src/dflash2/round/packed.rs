//! Phase P3: Batched Multi-Lane `DWarp-v2` Draft & Zero-Copy Packed Inject (`p = 2..=8`).
//!
//! Eliminates two major concurrency bottlenecks in `df2_packed_step`:
//! 1. **Zero 22 MiB ring-swap copies (`0 B` vs `352–704 MiB`/step):** every lane's live KV + delta
//!    ring (`self.k_ring` when `ring_slot == Some(phys)`, else `self.slot_rings[phys]`) is addressed
//!    directly via tiny `[p]` device pointer tables (`k_ptrs`, `v_ptrs`, `d_ptrs`).
//! 2. **`1×` drafter + `1×` `lm_head` + `1×` top-64 + `1×` D2H sync (vs `p×` serial rounds):**
//!    packs all `p` lanes (`eff_b = p * b_lane <= 16`, `total_m = p * (b_lane - 1) <= 15`) into ONE
//!    5-layer drafter forward, ONE borrowed `lm_head` GEMM, ONE top-64 / vocab-TP all-gather, ONE
//!    parallel `grid=(p,1,1)` walk supporting mixed `T = 0` + `T > 0` lanes, and ONE `<1.2 KiB` D2H.
//!    Post-verify `inject_packed_batch` similarly folds all `p` lanes' accepted tokens (`<= 16`)
//!    into ONE `fc` + `5×(k/v)` forward scattering directly into each lane's own ring.

use super::*;
use crate::dflash2::capture::copy_row_into;

const MAX_PACKED_LANES: usize = 8;
const MAX_PACKED_SEED_STRIDE: usize = 12; // max ell (7) + 4 params + 1 pad

pub struct PackedDraftLaneIn<'a> {
    pub phys: usize,
    pub main_pos: usize,
    pub anchor: u32,
    pub greedy: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub sel_seeds: &'a [u32],
    pub carry_tail: &'a [u32],
}

pub struct PackedDraftLaneOut {
    pub tokens: Vec<u32>,
    pub q_rows: Vec<f32>,
    pub conf_probs: Vec<f32>,
    pub top4_tok: Vec<u32>,
    pub top4_q: Vec<f32>,
    /// Element offset inside `self.walk_out_tok` / `self.walk_out_q` where this lane's
    /// `[ell * sel_k]` sorted candidate `(tok, q)` table starts (for `pack_sv_cand_from_df2`).
    pub cand_elem_off: usize,
}

pub struct PackedInjectLane {
    pub phys: usize,
    pub main_pos: usize,
    pub tap_cols: Vec<usize>,
}

pub(super) struct PackedBatchScratch {
    k_ptrs: CudaSlice<u64>,       // [n_layers * 8]
    v_ptrs: CudaSlice<u64>,       // [n_layers * 8]
    d_ptrs: CudaSlice<u64>,       // [8]
    lane_nprev: CudaSlice<i32>,   // [8]
    anchors: CudaSlice<u32>,      // [8]
    col_lane: CudaSlice<i32>,     // [block()]
    col_wrow: CudaSlice<i32>,     // [block()]
    s16_lanes: CudaSlice<bf16>,   // [8 * 16]
    samp_h_lanes: CudaSlice<bf16>,// [8 * hidden()]
    lane_seeds: CudaSlice<u32>,   // [8 * MAX_PACKED_SEED_STRIDE]
    h_mask: CudaSlice<bf16>,      // [hidden() * block()]
    // Persistent host staging slices so async H2D on `self.stream` has stable source storage.
    h_k_ptrs: Vec<u64>,
    h_v_ptrs: Vec<u64>,
    h_d_ptrs: Vec<u64>,
    h_lane_nprev: Vec<i32>,
    h_anchors: Vec<u32>,
    h_col_lane: Vec<i32>,
    h_col_wrow: Vec<i32>,
    h_toks: Vec<i32>,
    h_pos: Vec<i32>,
    h_s16: Vec<bf16>,
    h_samp_h: Vec<bf16>,
    h_seeds: Vec<u32>,
    h_carry_toks: Vec<i32>,
    h_is_carry: Vec<i32>,
    h_pack_out: Vec<u32>,
    /// Phase P4: Cached CUDA graphs for `draft_round_packed_batch`, keyed by `(p, b_lane, any_carry)`.
    /// Collapses ~85 eager kernel launches per multi-lane draft round into ONE graph replay!
    packed_graphs: std::collections::HashMap<(usize, usize, bool), Option<crate::gpu::CudaGraph>>,
}

impl Df2Round {
    /// True iff batched multi-lane DWarp-v2 draft + zero-copy packed inject is supported & enabled.
    /// Escape hatch: `GB10_DF2_BATCH_DRAFT=0` reverts to legacy serial per-lane draft/inject.
    pub fn supports_batched_packed(&self) -> bool {
        self.dwarp.is_some()
            && selector_top_k() == 64
            && self.slot_ring_bank_enabled
            && self.narrow.is_none()
    }

    /// Return the per-lane draft block width `b_lane >= 2` for `p` concurrent lanes if batched
    /// multi-lane `DWarp-v2` fits within the active `block()` and `levels()`, else `None`.
    pub fn packed_b_lane_for(&self, p: usize) -> Option<usize> {
        if !self.supports_batched_packed() || p < 2 || p > MAX_PACKED_LANES {
            return None;
        }
        let b_lane = (block() / p).min(crate::gpu::MAX_VERIFY / p).min(8);
        if b_lane >= 2 && p * (b_lane - 1) <= levels() {
            Some(b_lane)
        } else {
            None
        }
    }

    fn ensure_packed_scratch(&mut self) -> Result<()> {
        if self.packed.is_some() {
            return Ok(());
        }
        let nl = n_layers();
        let h = hidden();
        let bmax = block();
        let sel_k = selector_top_k();
        let sc = PackedBatchScratch {
            k_ptrs: self.dev.alloc_zeros::<u64>(nl * MAX_PACKED_LANES).context("alloc packed k_ptrs")?,
            v_ptrs: self.dev.alloc_zeros::<u64>(nl * MAX_PACKED_LANES).context("alloc packed v_ptrs")?,
            d_ptrs: self.dev.alloc_zeros::<u64>(MAX_PACKED_LANES).context("alloc packed d_ptrs")?,
            lane_nprev: self.dev.alloc_zeros::<i32>(MAX_PACKED_LANES).context("alloc packed lane_nprev")?,
            anchors: self.dev.alloc_zeros::<u32>(MAX_PACKED_LANES).context("alloc packed anchors")?,
            col_lane: self.dev.alloc_zeros::<i32>(bmax).context("alloc packed col_lane")?,
            col_wrow: self.dev.alloc_zeros::<i32>(bmax).context("alloc packed col_wrow")?,
            s16_lanes: self.dev.alloc_zeros::<bf16>(MAX_PACKED_LANES * 16).context("alloc packed s16_lanes")?,
            samp_h_lanes: self.dev.alloc_zeros::<bf16>(MAX_PACKED_LANES * h).context("alloc packed samp_h_lanes")?,
            lane_seeds: self.dev.alloc_zeros::<u32>(MAX_PACKED_LANES * MAX_PACKED_SEED_STRIDE).context("alloc packed lane_seeds")?,
            h_mask: self.dev.alloc_zeros::<bf16>(h * bmax).context("alloc packed h_mask")?,
            h_k_ptrs: vec![0u64; nl * MAX_PACKED_LANES],
            h_v_ptrs: vec![0u64; nl * MAX_PACKED_LANES],
            h_d_ptrs: vec![0u64; MAX_PACKED_LANES],
            h_lane_nprev: vec![0i32; MAX_PACKED_LANES],
            h_anchors: vec![0u32; MAX_PACKED_LANES],
            h_col_lane: vec![0i32; bmax],
            h_col_wrow: vec![0i32; bmax],
            h_toks: vec![0i32; bmax],
            h_pos: vec![0i32; bmax],
            h_s16: vec![bf16::ZERO; MAX_PACKED_LANES * 16],
            h_samp_h: vec![bf16::ZERO; MAX_PACKED_LANES * h],
            h_seeds: vec![0u32; MAX_PACKED_LANES * MAX_PACKED_SEED_STRIDE],
            h_carry_toks: vec![0i32; bmax],
            h_is_carry: vec![0i32; bmax],
            h_pack_out: vec![0u32; 11 * levels() + 2 * sel_k],
            packed_graphs: std::collections::HashMap::new(),
        };
        // One-time sync so NULL-stream alloc_zeros complete before non-blocking self.stream touches them.
        self.dev.synchronize().context("sync packed scratch alloc")?;
        self.packed = Some(sc);
        Ok(())
    }

    /// Resolve direct device pointers to `phys`'s live ring (`k_ring[li]`, `v_ring[li]`, `delta_ring`)
    /// WITHOUT copying a single byte of the 22 MiB ring buffers!
    fn resolve_ring_ptrs_for_phys(&self, phys: usize, expected_pos: usize) -> Result<(Vec<u64>, Vec<u64>, u64)> {
        let nl = n_layers();
        if self.ring_slot == Some(phys) {
            anyhow::ensure!(
                self.nprev == expected_pos && self.ring_len == expected_pos,
                "packed ring mismatch (active slot {phys}): nprev={} ring_len={} expected={expected_pos}",
                self.nprev, self.ring_len
            );
            let ks: Vec<u64> = (0..nl).map(|li| d(&self.k_ring[li])).collect();
            let vs: Vec<u64> = (0..nl).map(|li| d(&self.v_ring[li])).collect();
            let dp = d(&self.dwarp.as_ref().expect("dwarp").delta_ring);
            return Ok((ks, vs, dp));
        }
        let saved = self.slot_rings.get(phys).and_then(|o| o.as_ref()).ok_or_else(|| {
            anyhow::anyhow!("packed ring missing for slot {phys} (expected pos {expected_pos})")
        })?;
        anyhow::ensure!(
            saved.ring_len == expected_pos,
            "packed ring mismatch (banked slot {phys}): ring_len={} expected={expected_pos}",
            saved.ring_len
        );
        let ks: Vec<u64> = (0..nl).map(|li| d(&saved.k_ring[li])).collect();
        let vs: Vec<u64> = (0..nl).map(|li| d(&saved.v_ring[li])).collect();
        let dp = d(saved.delta_ring.as_ref().expect("saved delta_ring"));
        Ok((ks, vs, dp))
    }

    /// Batched multi-lane `DWarp-v2` draft forward: runs `p` lanes (`p ∈ 2..=8`, `b_lane >= 2`,
    /// `p * b_lane <= block()`, `p * (b_lane - 1) <= levels()`) in ONE drafter forward, ONE `lm_head`,
    /// ONE top-64 / vocab-TP all-gather, ONE parallel walk (`T=0` and/or `T>0`), and ONE D2H sync!
    pub fn draft_round_packed_batch(
        &mut self,
        lanes: &[PackedDraftLaneIn<'_>],
        b_lane: usize,
    ) -> Result<Vec<PackedDraftLaneOut>> {
        let p = lanes.len();
        anyhow::ensure!(p >= 2 && p <= MAX_PACKED_LANES, "packed draft lanes {p} out of 2..=8");
        anyhow::ensure!(b_lane >= 2, "packed draft b_lane {b_lane} < 2");
        let eff_b = p * b_lane;
        let ell = b_lane - 1;
        let total_m = p * ell;
        anyhow::ensure!(eff_b <= block(), "packed draft eff_b {eff_b} > block {}", block());
        anyhow::ensure!(total_m <= levels(), "packed draft total_m {total_m} > levels {}", levels());
        let seed_stride = ell + 4;
        anyhow::ensure!(seed_stride <= MAX_PACKED_SEED_STRIDE, "seed_stride {seed_stride} > max");

        // Pass 1: flush any deferred Phase-B taps FIRST (may swap `ring_slot` while priming!).
        for l in lanes {
            self.flush_pending_slot(l.phys)?;
        }
        self.ensure_packed_scratch()?;

        let nl = n_layers();
        let h = hidden();
        let r_cap = ring();
        let mask_id = crate::dflash2::mask_token_id() as i32;
        let edit_on = crate::dflash2::dwarp_edit_enabled();

        // Pass 2: resolve every lane's live ring pointers directly (0 B ring-swap copies!).
        let mut ring_ptrs = Vec::with_capacity(p);
        for l in lanes {
            let rp = self.resolve_ring_ptrs_for_phys(l.phys, l.main_pos)?;
            ring_ptrs.push(rp);
        }

        // Pass 3: populate persistent host staging arrays.
        let mut any_carry = false;
        {
            let dw = self.dwarp.as_ref().expect("dwarp");
            let pk = self.packed.as_mut().unwrap();
            for l_id in 0..p {
                let l = &lanes[l_id];
                for li in 0..nl {
                    pk.h_k_ptrs[li * MAX_PACKED_LANES + l_id] = ring_ptrs[l_id].0[li];
                    pk.h_v_ptrs[li * MAX_PACKED_LANES + l_id] = ring_ptrs[l_id].1[li];
                }
                pk.h_d_ptrs[l_id] = ring_ptrs[l_id].2;
                pk.h_lane_nprev[l_id] = l.main_pos as i32;
                pk.h_anchors[l_id] = l.anchor;

                let eff_temp = if l.greedy { 0.0 } else { l.temperature };
                let eff_top_p = if l.greedy { 1.0 } else { l.top_p };
                dw.encode_sampler_into(
                    eff_temp, eff_top_p,
                    &mut pk.h_s16[l_id * 16..(l_id + 1) * 16],
                    &mut pk.h_samp_h[l_id * h..(l_id + 1) * h],
                );

                let sb = l_id * seed_stride;
                for j in 0..ell {
                    pk.h_seeds[sb + j] = l.sel_seeds.get(j).copied().unwrap_or(0);
                }
                pk.h_seeds[sb + ell]     = eff_temp.to_bits();
                pk.h_seeds[sb + ell + 1] = if l.greedy { 1 } else { l.top_k.min(64) as u32 };
                pk.h_seeds[sb + ell + 2] = eff_top_p.to_bits();
                pk.h_seeds[sb + ell + 3] = if l.greedy { 0.0f32.to_bits() } else { l.min_p.to_bits() };

                for sub in 0..b_lane {
                    let col = l_id * b_lane + sub;
                    pk.h_toks[col] = if sub == 0 { l.anchor as i32 } else { mask_id };
                    pk.h_pos[col] = (l.main_pos + sub) as i32;
                    pk.h_col_lane[col] = l_id as i32;
                    pk.h_col_wrow[col] = (r_cap + sub) as i32;
                    if edit_on && sub >= 1 && (sub - 1) < l.carry_tail.len() {
                        pk.h_carry_toks[col] = l.carry_tail[sub - 1] as i32;
                        pk.h_is_carry[col] = 1;
                        any_carry = true;
                    } else {
                        pk.h_carry_toks[col] = 0;
                        pk.h_is_carry[col] = 0;
                    }
                }
            }
        }

        // Async H2D uploads on `self.stream` (source Vecs live inside `self.packed` until after `dsync()`).
        {
            let pk = self.packed.as_ref().unwrap();
            let stream = self.stream.stream;
            unsafe {
                cudarc::driver::result::memcpy_htod_async(d(&pk.k_ptrs), &pk.h_k_ptrs[..nl * MAX_PACKED_LANES], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.v_ptrs), &pk.h_v_ptrs[..nl * MAX_PACKED_LANES], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.d_ptrs), &pk.h_d_ptrs[..p], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.lane_nprev), &pk.h_lane_nprev[..p], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.anchors), &pk.h_anchors[..p], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.col_lane), &pk.h_col_lane[..eff_b], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.col_wrow), &pk.h_col_wrow[..eff_b], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&self.toks_blk), &pk.h_toks[..eff_b], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&self.pos_blk), &pk.h_pos[..eff_b], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.s16_lanes), &pk.h_s16[..p * 16], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.samp_h_lanes), &pk.h_samp_h[..p * h], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.lane_seeds), &pk.h_seeds[..p * seed_stride], stream)?;
                if any_carry {
                    let dw = self.dwarp.as_ref().unwrap();
                    cudarc::driver::result::memcpy_htod_async(d(&dw.carry_toks), &pk.h_carry_toks[..eff_b], stream)?;
                    cudarc::driver::result::memcpy_htod_async(d(&dw.is_carry), &pk.h_is_carry[..eff_b], stream)?;
                }
            }
        }
        // Invalidate single-lane RoPE pos cache because `pos_blk` / `cos8` / `sin8` now hold packed lanes.
        self.pos_at = None;

        // Phase P4: Replay (or lazily capture once per `(p, b_lane, any_carry)`) the entire ~85-kernel
        // packed multi-lane draft forward as ONE CUDA graph on `self.stream`!
        let use_packed_graph = self.packed_graph_enabled();
        if use_packed_graph {
            let key = (p, b_lane, any_carry);
            let need_cap = !self.packed.as_ref().unwrap().packed_graphs.contains_key(&key);
            if need_cap {
                // One-time stream drain so `cuStreamBeginCapture` sees a clean idle stream
                // (never affects steady-state replay).
                self.dsync()?;
                let label = format!("dwarp packed p={p} b={b_lane} edit={any_carry}");
                let captured = self.capture_stream_graph(&label, |s| {
                    s.draft_round_packed_kernels(p, b_lane, any_carry);
                    Ok(())
                });
                if captured.is_some() {
                    crate::reprintln!(
                        "[df2] captured packed DWarp CUDA graph (p={p}, b_lane={b_lane}, edit={any_carry})"
                    );
                }
                self.packed.as_mut().unwrap().packed_graphs.insert(key, captured);
            }
            if let Some(Some(g)) = self.packed.as_ref().unwrap().packed_graphs.get(&key) {
                g.launch();
            } else {
                self.draft_round_packed_kernels(p, b_lane, any_carry);
            }
        } else {
            self.draft_round_packed_kernels(p, b_lane, any_carry);
        }

        let sel_k = selector_top_k();
        let pack_words = 11 * total_m + 2 * sel_k;
        {
            let pk = self.packed.as_mut().unwrap();
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    &mut pk.h_pack_out[..pack_words],
                    d(&self.sample_host_pack),
                    self.stream.stream,
                )?;
            }
        }
        self.dsync()?;

        // Unpack `h_pack_out` into per-lane outputs.
        let pk = self.packed.as_ref().unwrap();
        let pack = &pk.h_pack_out[..pack_words];
        let mut outs = Vec::with_capacity(p);
        let top4_tok_base = 3 * total_m + 2 * sel_k;
        let top4_q_base   = 7 * total_m + 2 * sel_k;
        for l_id in 0..p {
            let m0 = l_id * ell;
            let tokens: Vec<u32> = pack[m0..m0 + ell].to_vec();
            let q_rows: Vec<f32> = pack[total_m + m0..total_m + m0 + ell].iter().map(|&u| f32::from_bits(u)).collect();
            let conf_probs: Vec<f32> = pack[2 * total_m + m0..2 * total_m + m0 + ell].iter().map(|&u| f32::from_bits(u)).collect();
            let top4_tok: Vec<u32> = pack[top4_tok_base + m0 * 4..top4_tok_base + (m0 + ell) * 4].to_vec();
            let top4_q: Vec<f32> = pack[top4_q_base + m0 * 4..top4_q_base + (m0 + ell) * 4].iter().map(|&u| f32::from_bits(u)).collect();
            outs.push(PackedDraftLaneOut {
                tokens,
                q_rows,
                conf_probs,
                top4_tok,
                top4_q,
                cand_elem_off: total_m + m0 * sel_k,
            });
        }
        Ok(outs)
    }

    fn packed_graph_enabled(&self) -> bool {
        self.round_graph.is_some()
    }

    /// Pure kernel-only body of `draft_round_packed_batch` (shared verbatim by CUDA-graph capture
    /// and eager fallback). Every device pointer, grid, block, and SMEM size is a static function
    /// of `(p, b_lane, any_carry)` — all dynamic per-step state lives in fixed `PackedBatchScratch`
    /// buffers uploaded asynchronously before replay.
    fn draft_round_packed_kernels(&self, p: usize, b_lane: usize, any_carry: bool) {
        let eff_b = p * b_lane;
        let ell = b_lane - 1;
        let total_m = p * ell;
        let seed_stride = ell + 4;
        let nl = n_layers();
        let h = hidden();
        let r_cap = ring();

        // ---- 1. Embed + block-in adapter (handles mask override + carry edit + slot_pos + samp_h) ----
        self.embed_gather_into_n(d(&self.blk.h), d(&self.toks_blk), eff_b, eff_b);
        {
            let dw = self.dwarp.as_ref().unwrap();
            let pk = self.packed.as_ref().unwrap();
            let (ce_ptr, ep_ptr, ic_ptr) = if any_carry {
                self.embed_gather_into_n(d(&dw.carry_emb), d(&dw.carry_toks), eff_b, eff_b);
                self.gemm_dsp_n(&dw.edit_proj_out, &dw.edit_proj, d(&dw.carry_emb), h, h, eff_b);
                (d(&dw.carry_emb), d(&dw.edit_proj_out), d(&dw.is_carry))
            } else {
                (0u64, 0u64, 0u64)
            };
            let mask_ovr_ptr = self.mask_ovr_row.as_ref().map_or(0u64, d);
            klaunch!(self, "dwarp_block_in_packed_b", grid(h * eff_b), (256, 1, 1), 0,
                (d(&self.blk.h), ce_ptr, ep_ptr, d(&dw.edit_gate_tanh), d(&dw.slot_pos_embed),
                 d(&pk.samp_h_lanes), mask_ovr_ptr, ic_ptr,
                 h as i32, eff_b as i32, b_lane as i32));
        }

        // ---- 2. RoPE + 5-layer drafter backbone (ALL p lanes in ONE weight sweep!) ----
        self.gather_rope(&self.blk.cos8, &self.blk.sin8, d(&self.pos_blk), eff_b);
        let max_ntot_cap = self.max_c + b_lane;
        for li in 0..nl {
            self.layer_forward_packed(li, eff_b, b_lane, max_ntot_cap);
        }
        self.rmsnorm(&self.blk.h_final, &self.blk.h, &self.glob.norm, h, eff_b);

        // ---- 3. Pack MASK-only columns [total_m] -> ONE lm_head + ONE top-64 + ONE hp_proj ----
        let h_mask_ptr = d(&self.packed.as_ref().unwrap().h_mask);
        klaunch!(self, "dwarp_pack_mask_cols_b", grid(total_m * h), (256, 1, 1), 0,
            (h_mask_ptr, d(&self.blk.h_final), h as i32, p as i32, b_lane as i32));
        self.head_and_top16_from(h_mask_ptr, total_m);

        let rank = selector_rank();
        self.gemm_dsp_n(&self.hp_bf16, &self.hp_w, h_mask_ptr, rank, h, total_m);
        {
            let dw = self.dwarp.as_ref().unwrap();
            let pk = self.packed.as_ref().unwrap();
            self.gemm_dsp_n(&dw.pg_h, &dw.pg_w_h, h_mask_ptr, rank, h, total_m);
            let rank_dr = ((rank << 16) | delta_rank()) as i32;
            klaunch!(self, "dwarp_pair_gate_mod_packed_b", (rank as u32, p as u32, 1), (32, 1, 1), 0,
                (d(&self.hp_f32), d(&self.hp_bf16), d(&dw.pg_h), d(&dw.pg_w_d), d(&dw.pg_w_s),
                 d(&dw.pg_bias), d(&pk.d_ptrs), d(&pk.s16_lanes), d(&pk.lane_nprev),
                 r_cap as i32, rank_dr, ell as i32));

            // ---- 4. Parallel p-CTA Top-64 selector walk (handles greedy + sampled + mixed!) ----
            let rank_ell_stride = ((rank << 16) | (ell << 8) | seed_stride) as i32;
            klaunch!(self, "df2_sel_walk64_packed_b", (p as u32, 1, 1), (256, 1, 1), 0,
                (d(&self.walk_out_tok), d(&self.walk_out_q), d(&self.hp_f32),
                 d(&self.out_ids), d(&self.out_vals), d(&self.pred_cb), d(&self.succ_cb),
                 d(&pk.anchors), d(&pk.lane_seeds), rank_ell_stride, total_m as i32));

            // ---- 5. Parallel calibrated confidence head across all `total_m` mask slots ----
            klaunch!(self, "dwarp_conf_head_packed_b", (total_m as u32, 1, 1), (256, 1, 1), 0,
                (d(&dw.conf_probs), h_mask_ptr, d(&self.hp_f32), d(&self.pred_cb),
                 d(&pk.d_ptrs), d(&pk.s16_lanes), d(&dw.conf_fc1_w_dev), d(&dw.conf_meta_dev),
                 d(&self.walk_out_tok), d(&pk.anchors), d(&pk.lane_nprev), ell as i32));

            // ---- 6. Single coalesced <= 1.2 KiB D2H readback for ALL p lanes ----
            let sel_k = selector_top_k();
            klaunch!(self, "dwarp_pack_sample_host_b", (1u32, 1, 1), (256, 1, 1), 0,
                (d(&self.sample_host_pack), d(&self.walk_out_tok), d(&self.walk_out_q),
                 d(&dw.conf_probs), total_m as i32, sel_k as i32));
        }
    }

    fn conv2_packed(&self, out: &CudaSlice<bf16>, x: &CudaSlice<bf16>, dyn_all: &CudaSlice<bf16>,
                    base_ptr: u64, n: usize, side: usize, b_lane: usize) {
        let dyn_side = (side * conv_kernel() * conv_groups()) as i32;
        let dyn_stride = (2 * conv_kernel() * conv_groups()) as i32;
        klaunch!(self, "conv2_dynamic_packed_b", grid(n * hidden()), (256, 1, 1), 0,
            (d(out), d(x), d(dyn_all), base_ptr, hidden() as i32, n as i32,
             conv_groups() as i32, conv_group() as i32, dyn_side, dyn_stride, b_lane as i32));
    }

    fn layer_forward_packed(&self, li: usize, eff_block: usize, b_lane: usize, max_ntot: usize) {
        let l = &self.layers[li];
        let blk = &self.blk;
        let pk = self.packed.as_ref().unwrap();
        let base1_off = (conv_kernel() * hidden() * 2) as u64;
        let (nq, nkv, ni) = (self.nq_l, self.nkv_l, self.ni_l);
        let sharded = self.ar.is_some();
        let k_ptrs_li = d(&pk.k_ptrs) + (li * MAX_PACKED_LANES * 8) as u64;
        let v_ptrs_li = d(&pk.v_ptrs) + (li * MAX_PACKED_LANES * 8) as u64;

        // attention sublayer
        self.rmsnorm(&blk.normed, &blk.h, &l.input_ln, hidden(), eff_block);
        self.gemm_lin_n(&blk.dyn_attn, &l.attn_kp, d(&blk.normed), 2 * conv_kernel() * conv_groups(), hidden(), eff_block);
        self.conv2_packed(&blk.x_conv, &blk.normed, &blk.dyn_attn, d(&l.attn_base), eff_block, 0, b_lane);
        self.gemm_lin_n(&blk.q, &l.q_proj, d(&blk.x_conv), nq * head_dim(), hidden(), eff_block);
        self.rmsnorm_perhead(&blk.q, &l.q_norm, nq, eff_block);
        self.rope(&blk.q, &blk.cos8, &blk.sin8, nq, eff_block);
        self.gemm_lin_n(&blk.k, &l.k_proj, d(&blk.x_conv), nkv * head_dim(), hidden(), eff_block);
        self.rmsnorm_perhead(&blk.k, &l.k_norm, nkv, eff_block);
        self.rope(&blk.k, &blk.cos8, &blk.sin8, nkv, eff_block);
        self.gemm_lin_n(&blk.v, &l.v_proj, d(&blk.x_conv), nkv * head_dim(), hidden(), eff_block);

        klaunch!(self, "write_kv_packed_b", grid(eff_block * nkv * head_dim()), (256, 1, 1), 0,
            (k_ptrs_li, v_ptrs_li, d(&blk.k), d(&blk.v),
             d(&pk.col_lane), d(&pk.col_wrow), ring_stride() as i32,
             nkv as i32, head_dim() as i32, eff_block as i32));

        let window = crate::dflash2::sliding_window();
        let scale = 1.0f32 / (head_dim() as f32).sqrt();
        let smem = crate::dflash2::band_smem(window, max_ntot);
        let nh_packed = ((nq << 20) | (head_dim() << 10) | nkv) as i32;
        let ring_stride_pack = ((ring() as u64) << 16) | ring_stride() as u64;
        let causal_bit = if crate::dflash2::is_causal() { crate::dflash2::DF2_WB_CAUSAL } else { 0 };
        let window_b = (causal_bit | (window << crate::dflash2::DF2_WB_SHIFT) | b_lane) as i32;
        klaunch!(self, "gqa_attn_band_ring_packed_b", ((eff_block * nq) as u32, 1, 1), (head_dim() as u32, 1, 1), smem as u32,
            (d(&blk.attn), d(&blk.q), k_ptrs_li, v_ptrs_li,
             d(&self.pos_blk), d(&pk.lane_nprev), ring_stride_pack,
             nh_packed, window_b, b_lane as i32, fbits(scale)));

        self.gemm_lin_n(&blk.attn_out, &l.o_proj, d(&blk.attn), hidden(), nq * head_dim(), eff_block);
        if sharded {
            self.tp_ar_bf16(d(&blk.attn_out), hidden() * eff_block);
        }
        self.conv2_packed(&blk.fin, &blk.attn_out, &blk.dyn_attn, d(&l.attn_base) + base1_off, eff_block, 1, b_lane);
        klaunch!(self, "add_residual_b", grid(hidden() * eff_block), (256, 1, 1), 0,
            (d(&blk.h), d(&blk.h), d(&blk.fin), (hidden() * eff_block) as i32));

        // mlp sublayer
        self.rmsnorm(&blk.normed2, &blk.h, &l.post_ln, hidden(), eff_block);
        self.gemm_lin_n(&blk.dyn_mlp, &l.mlp_kp, d(&blk.normed2), 2 * conv_kernel() * conv_groups(), hidden(), eff_block);
        self.conv2_packed(&blk.x_conv2, &blk.normed2, &blk.dyn_mlp, d(&l.mlp_base), eff_block, 0, b_lane);
        self.gemm_lin_n(&blk.gate, &l.gate_proj, d(&blk.x_conv2), ni, hidden(), eff_block);
        self.gemm_lin_n(&blk.up, &l.up_proj, d(&blk.x_conv2), ni, hidden(), eff_block);
        klaunch!(self, "silu_mul_b", grid(ni * eff_block), (256, 1, 1), 0,
            (d(&blk.gate), d(&blk.gate), d(&blk.up), (ni * eff_block) as i32));
        self.gemm_lin_n(&blk.mlp_out, &l.down_proj, d(&blk.gate), hidden(), ni, eff_block);
        if sharded {
            self.tp_ar_bf16(d(&blk.mlp_out), hidden() * eff_block);
        }
        self.conv2_packed(&blk.fin2, &blk.mlp_out, &blk.dyn_mlp, d(&l.mlp_base) + base1_off, eff_block, 1, b_lane);
        klaunch!(self, "add_residual_b", grid(hidden() * eff_block), (256, 1, 1), 0,
            (d(&blk.h), d(&blk.h), d(&blk.fin2), (hidden() * eff_block) as i32));
    }

    /// Zero-copy batched post-verify inject across all `p` lanes (`tot_acc <= block() == 16`):
    /// gathers accepted tap columns from `wide_sink`, runs ONE `fc` + `delta` + `5×(k/v)` forward,
    /// and scatters K/V/delta directly into each lane's own live ring (0 B ring-swap copies!).
    pub fn inject_packed_batch(
        &mut self,
        wide_sink: &crate::dflash2::capture::Df2TapSink,
        lanes: &[PackedInjectLane],
    ) -> Result<()> {
        let p = lanes.len();
        if p == 0 {
            return Ok(());
        }
        let tot_acc: usize = lanes.iter().map(|l| l.tap_cols.len()).sum();
        if tot_acc == 0 {
            return Ok(());
        }
        anyhow::ensure!(tot_acc <= block(), "inject_packed_batch tot_acc {tot_acc} > block {}", block());
        self.ensure_packed_scratch()?;

        let nl = n_layers();
        let r_cap = ring();
        let tdim = tap_concat_dim();
        let stream = self.stream.stream;
        let src_base = *wide_sink.staging.device_ptr() as u64;
        let dst_base = d(&self.staging);

        // Resolve ring pointers and gather all accepted tap rows contiguously into `self.staging[0..tot_acc]`.
        let mut ring_ptrs = Vec::with_capacity(p);
        for l in lanes {
            anyhow::ensure!(l.main_pos + l.tap_cols.len() <= self.max_c,
                "inject_packed_batch pos {} + {} > max_c {}", l.main_pos, l.tap_cols.len(), self.max_c);
            ring_ptrs.push(self.resolve_ring_ptrs_for_phys(l.phys, l.main_pos)?);
        }

        {
            let pk = self.packed.as_mut().unwrap();
            let mut col = 0usize;
            for (l_id, l) in lanes.iter().enumerate() {
                for li in 0..nl {
                    pk.h_k_ptrs[li * MAX_PACKED_LANES + l_id] = ring_ptrs[l_id].0[li];
                    pk.h_v_ptrs[li * MAX_PACKED_LANES + l_id] = ring_ptrs[l_id].1[li];
                }
                pk.h_d_ptrs[l_id] = ring_ptrs[l_id].2;
                for (j, &tap_col) in l.tap_cols.iter().enumerate() {
                    let src = src_base + (tap_col * tdim * 2) as u64;
                    let dst = dst_base + (col * tdim * 2) as u64;
                    copy_row_into(&self.dev, stream, dst, src, tdim);
                    let pos = l.main_pos + j;
                    pk.h_pos[col] = pos as i32;
                    pk.h_col_lane[col] = l_id as i32;
                    pk.h_col_wrow[col] = (pos % r_cap) as i32;
                    col += 1;
                }
            }
            unsafe {
                cudarc::driver::result::memcpy_htod_async(d(&pk.k_ptrs), &pk.h_k_ptrs[..nl * MAX_PACKED_LANES], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.v_ptrs), &pk.h_v_ptrs[..nl * MAX_PACKED_LANES], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.d_ptrs), &pk.h_d_ptrs[..p], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&self.pos_c), &pk.h_pos[..tot_acc], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.col_lane), &pk.h_col_lane[..tot_acc], stream)?;
                cudarc::driver::result::memcpy_htod_async(d(&pk.col_wrow), &pk.h_col_wrow[..tot_acc], stream)?;
            }
        }

        // ONE `fc` + `hidden_norm` + `delta` + `5×(k/v)` forward across all `tot_acc` accepted tokens!
        let pk = self.packed.as_ref().unwrap();
        self.gemm_lin_n(&self.th_raw, &self.glob.fc, d(&self.staging), hidden(), tdim, tot_acc);
        self.rmsnorm(&self.th, &self.th_raw, &self.glob.hidden_norm, hidden(), tot_acc);

        if let Some(dw) = &self.dwarp {
            let dr = delta_rank();
            klaunch!(self, "dwarp_tap_delta_norm_b", (tot_acc as u32, 1, 1), (256, 1, 1), 0,
                (d(&dw.delta_raw), d(&self.staging), hidden() as i32, tdim as i32,
                 tap_layers().len() as i32, tot_acc as i32, fbits(rms_eps())));
            self.gemm_dsp_n(&dw.delta_tmp, &dw.delta_down, d(&dw.delta_raw), dr, hidden(), tot_acc);
            klaunch!(self, "dwarp_delta_scatter_packed_b", grid(tot_acc * dr), (256, 1, 1), 0,
                (d(&pk.d_ptrs), d(&dw.delta_tmp), d(&pk.col_lane), d(&pk.col_wrow),
                 dr as i32, tot_acc as i32));
        }

        let nkv = self.nkv_l;
        self.gather_rope(&self.cos_c, &self.sin_c, d(&self.pos_c), tot_acc);
        for li in 0..nl {
            let l = &self.layers[li];
            self.gemm_lin_n(&self.kc, &l.k_proj, d(&self.th), nkv * head_dim(), hidden(), tot_acc);
            self.rmsnorm_perhead(&self.kc, &l.k_norm, nkv, tot_acc);
            self.rope(&self.kc, &self.cos_c, &self.sin_c, nkv, tot_acc);
            self.gemm_lin_n(&self.vc, &l.v_proj, d(&self.th), nkv * head_dim(), hidden(), tot_acc);
            let k_ptrs_li = d(&pk.k_ptrs) + (li * MAX_PACKED_LANES * 8) as u64;
            let v_ptrs_li = d(&pk.v_ptrs) + (li * MAX_PACKED_LANES * 8) as u64;
            klaunch!(self, "write_kv_packed_b", grid(tot_acc * nkv * head_dim()), (256, 1, 1), 0,
                (k_ptrs_li, v_ptrs_li, d(&self.kc), d(&self.vc),
                 d(&pk.col_lane), d(&pk.col_wrow), ring_stride() as i32,
                 nkv as i32, head_dim() as i32, tot_acc as i32));
        }

        // Advance each lane's ring frontier in place!
        for l in lanes {
            let new_len = l.main_pos + l.tap_cols.len();
            if self.ring_slot == Some(l.phys) {
                self.nprev = new_len;
                self.ring_len = new_len;
                self.pos_at = None;
            } else if let Some(Some(saved)) = self.slot_rings.get_mut(l.phys) {
                saved.ring_len = new_len;
            }
        }
        Ok(())
    }
}
