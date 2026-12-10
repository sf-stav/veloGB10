//! `kimi31::serve::batched` — K21 Continuous Multi-Lane Batching (`--max-batch 1..=4`)
//! with boot-allocated shared DSA KV arena (`KvSlabPool`), Sarathi chunked prefill interleaving,
//! and `Cadence` packed multi-lane speculative verification (`M <= 16` inside ONE MMA tile).

use super::output::{KimiSchemaGuard, StopMatcher};
use super::sample::{self, sample_from_candidates, Rng};
use super::{
    EngineEvent, GenConfig, GenStats, PendingJob, StopEnd, ACTIVE_LANES, COPYSPAN_ACCEPTED,
    COPYSPAN_DRAFTED, COPYSPAN_ROUNDS, DSPARK_ACCEPTED, DSPARK_DRAFTED, DSPARK_ROUNDS,
    LAST_DECODE_TPS_X100, LAST_PREFILL_TPS_X100, LOOP_STOPS, PREFIX_HITS, PREFIX_PINNED_HITS,
    PREFIX_PINNED_SLOTS, SUFFIX_ACCEPTED, SUFFIX_DRAFTED, SUFFIX_ROUNDS, TOKENS_IN, TOKENS_OUT,
};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::json_schema::SchemaStep;
use crate::kimi31::dspark::CurveK;
use crate::kimi31::model::prefix::Snap;
use crate::kimi31::model::state::MAX_LANES;
use crate::kimi31::model::{GpuModel, PrefixCache, SeqState};
use crate::kimi31::tok::Kimi31Tokenizer;
use crate::kimi31::tp::Op;
use anyhow::Result;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

/// Contiguous block allocator over the single boot-allocated DSA KV arena (`total_slots` split into
/// `n_lanes` equal blocks). Small/medium requests (`<= block_cap`) claim 1 block; huge solo requests
/// (`> block_cap`, up to full `total_slots`) claim `k` contiguous blocks without any runtime `cudaMalloc`.
struct KvSlabPool {
    n_lanes: usize,
    block_cap: usize,
    owners: [Option<usize>; MAX_LANES],
}

impl KvSlabPool {
    fn new(n_lanes: usize, total_slots: usize) -> Self {
        let n_lanes = n_lanes.clamp(1, MAX_LANES);
        Self {
            n_lanes,
            block_cap: (total_slots / n_lanes).max(1),
            owners: [None; MAX_LANES],
        }
    }

    /// Try to allocate `need_slots` contiguous slots for `lane_id`, returning `(kv_base, cap)`.
    fn try_alloc(&mut self, lane_id: usize, need_slots: usize) -> Option<(usize, usize)> {
        let k = ((need_slots + self.block_cap - 1) / self.block_cap).clamp(1, self.n_lanes);
        // Prefer lane_id's own home block when k == 1 so lane 0 stays at kv_base == 0 (CUDA-graphed solo!)
        if k == 1 && lane_id < self.n_lanes && self.owners[lane_id].is_none() {
            self.owners[lane_id] = Some(lane_id);
            return Some((lane_id * self.block_cap, self.block_cap));
        }
        for start in 0..=(self.n_lanes - k) {
            if (start..start + k).all(|b| self.owners[b].is_none()) {
                for b in start..start + k {
                    self.owners[b] = Some(lane_id);
                }
                return Some((start * self.block_cap, k * self.block_cap));
            }
        }
        None
    }

    fn release(&mut self, lane_id: usize) {
        for o in &mut self.owners[..self.n_lanes] {
            if *o == Some(lane_id) {
                *o = None;
            }
        }
    }
}

/// W2c+W7c: Per-lane draft cap ceiling for `c = 1..=8` paired with `waterfill_draft_alloc(16, ...)`
/// so EVERY concurrency `c = 1..=8` stays strictly inside ONE `BM = 16` MMA tile (~215 active experts
/// instead of ~315 at M=24, single-read NVFP4 `ks8` & BF12, and 1 pinned CUDA graph shape per concurrency!).
#[inline]
fn c8_total_m_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        crate::opts::get(crate::opt!("kimi-c8-total-m-cap"))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16)
            .clamp(8, crate::kimi31::model::state::MAX_VERIFY)
    })
}

#[inline]
fn cadence_draft_cap(active_decode_lanes: usize) -> usize {
    match active_decode_lanes {
        0 | 1 => 7, // 1 * (1 + 7) =  8 (1 MMA tile)
        2 => 7,     // waterfill caps total_m <= 16 (e.g. 7+7=14, 1 MMA tile)
        3 => 5,     // waterfill caps total_m <= 16 (3 + 13 = 16, 1 MMA tile)
        4 => 4,     // waterfill caps total_m <= 16 (4 + 12 = 16, 1 MMA tile)
        5 => 3,     // waterfill caps total_m <= 16 (5 + 11 = 16, 1 MMA tile)
        _ => if c8_total_m_cap() > 16 { 3 } else { 2 },
    }
}

/// W7: Build exact branch-aware `SparsePenalties` for a `SpecTree`: node `i` sees counts from
/// `gen` (which already includes root `tree.tokens[0]`) plus all ancestor draft tokens along
/// `tree.path_tokens(i)[1..]` (exact match to linear `build_sparse_penalties` on every branch!).
fn build_tree_sparse_penalties(
    gen: &[u32],
    tree: &crate::kimi31::dspark::SpecTree,
    r: f32,
    f: f32,
    p: f32,
) -> Option<crate::sampler::SparsePenalties> {
    if !crate::sampler::penalties_active(r, f, p) || tree.is_empty() {
        return None;
    }
    let rows = tree.len();
    let mut base_counts: HashMap<u32, u32> = HashMap::new();
    for &tok in gen {
        *base_counts.entry(tok).or_insert(0) += 1;
    }
    let mut entries: Vec<(u16, u32, u32)> = Vec::new();
    let rep = vec![r; rows];
    let freq = vec![f; rows];
    let pres = vec![p; rows];
    for node in 0..rows {
        let mut counts = base_counts.clone();
        let path = tree.path_tokens(node);
        for &tok in path.iter().skip(1) {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (&tid, &cnt) in &counts {
            entries.push((node as u16, tid, cnt));
        }
    }
    Some(crate::sampler::SparsePenalties { rows, entries, rep, freq, pres })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftKind {
    None,
    Dspark,
    CopySpan,
    Suffix,
}

enum LanePhase {
    Prefill {
        pf_pos: usize,
        sys_saved: bool,
        frontier_saved: bool,
    },
    Decode {
        t_dec: Instant,
        next_tok: u32,
        generated: usize,
        limit: usize,
        gen_toks: Vec<u32>,
        ctx_tokens: Vec<u32>,
        counts: HashMap<u32, u32>,
        stop_matcher: StopMatcher,
        loop_det: Option<crate::loop_detect::LoopDetector>,
        copy_span: Option<CopySpan>,
        curve_k: CurveK,
        draft_cap: usize,
        pending_commit: Option<(usize, usize)>,
        pending_tree_commit: Option<(usize, Vec<usize>)>,
        prefill_s: f64,
        ttft_s: f64,
        copy_rounds: usize,
        copy_drafted: usize,
        copy_accepted: usize,
        spec_rounds: usize,
        spec_drafted: usize,
        spec_accepted: usize,
        dspark_rounds: usize,
        dspark_drafted: usize,
        dspark_accepted: usize,
    },
}

struct ActiveLane {
    lane_id: usize,
    prompt_ids: Vec<u32>,
    img_digest: u64,
    vision: Option<Arc<crate::kimi31::vision::VisionReq>>,
    encoded_imgs: Vec<Option<Arc<Vec<u16>>>>,
    sys_prefix_end: Option<usize>,
    frontier_end: Option<usize>,
    cfg: GenConfig,
    topk_k: usize,
    gpu_pen_active: bool,
    cpu_sample_after_gpu: super::sample::SampleParams,
    rng: Rng,
    schema_guard: Option<KimiSchemaGuard>,
    prefix_hit: usize,
    prefix_hit_pinned: bool,
    t_start: Instant,
    tx: mpsc::UnboundedSender<EngineEvent>,
    phase: LanePhase,
}

pub(super) struct BatchedEngine {
    pub model: GpuModel,
    pub states: Vec<SeqState>,
    pub tok: Kimi31Tokenizer,
    pub prefill_chunk: usize,
    pub prefix_on: bool,
    pub prefix_cache: PrefixCache,
    pub mtp_on: bool,
    pub suffix_drafter_on: bool,
    pub copy_rec: Option<crate::copy_record::CopyRecord>,
    pub dspark_depth_override: Option<usize>,
    pub dspark_survival_thresh: f32,
    pub total_kv_slots: usize,
    pub alive: Arc<AtomicBool>,
}

impl BatchedEngine {
    fn check_alive(&mut self) -> bool {
        let ok = self.model.tp.as_ref().map_or(true, |tp| tp.workers_alive());
        if !ok {
            self.alive.store(false, Relaxed);
        }
        ok
    }

    fn trim_prefix_for_uma_pressure(&mut self) -> Result<()> {
        if !self.prefix_on {
            return Ok(());
        }
        let deficit = crate::prefix_pool::uma_pressure_deficit_live();
        if deficit == 0 {
            return Ok(());
        }
        let dropped = self.prefix_cache.evict_for_pressure(deficit);
        if !dropped.is_empty() {
            if let Some(ref mut tp) = self.model.tp {
                tp.broadcast_op(&Op::EvictPrefix { slots: dropped })?;
            }
            crate::uma_mem::trim(&self.model.dev);
            PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
        }
        Ok(())
    }

    fn run_reset_lane(&mut self, lane: usize, kv_base: usize, cap: usize) -> Result<()> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::ResetLane {
                lane,
                kv_base,
                max_seq_len: cap,
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        self.states[lane].set_kv_slab(kv_base, cap);
        if let Err(e) = self.states[lane].reset(self.model.k) {
            self.alive.store(false, Relaxed);
            return Err(e);
        }
        Ok(())
    }

    fn run_chunk_lane(
        &mut self,
        lane: usize,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    ) -> Result<Vec<(u32, f32)>> {
        self.run_chunk_lane_vision(lane, tokens, topk_k, penalties, schema_bits, &[], None)
    }

    fn run_chunk_lane_vision(
        &mut self,
        lane: usize,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
        vis_positions: &[i32],
        vis_embs: Option<&[u16]>,
    ) -> Result<Vec<(u32, f32)>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::ForwardChunkLane {
                lane,
                tokens: tokens.to_vec(),
                topk_k,
                penalties: penalties.cloned(),
                schema_bits: schema_bits.clone(),
                vis_positions: vis_positions.to_vec(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
        let vis = (!vis_positions.is_empty()).then_some(crate::kimi31::model::VisionChunkSplice {
            positions: vis_positions,
            embs_bf16: vis_embs,
        });
        let res = self.model.forward_chunk_topk_with_vision(&mut self.states[lane], tokens, topk_k, penalties, sm, vis);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_save_prefix_lane(&mut self, lane: usize, slot: usize, toks: Vec<u32>, img_digest: u64, pinned: bool) -> Result<()> {
        if let Some(ref mut tp) = self.model.tp {
            tp.broadcast_op(&Op::SavePrefixLane { lane, slot })?;
        }
        if let Ok(snap) = Snap::capture(&self.model.dev, self.model.k, &self.states[lane], toks, img_digest) {
            if pinned {
                self.prefix_cache.store_slot_pinned(slot, snap, true);
            } else {
                self.prefix_cache.store_slot(slot, snap);
            }
            PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
        }
        Ok(())
    }

    fn run_restore_prefix_lane(&mut self, lane: usize, slot: usize) -> Result<bool> {
        if let Some(ref mut tp) = self.model.tp {
            tp.broadcast_op(&Op::RestorePrefixLane { lane, slot })?;
        }
        if let Some(snap) = self.prefix_cache.get(slot) {
            snap.restore(self.model.k, &mut self.states[lane])?;
            return Ok(true);
        }
        Ok(false)
    }

    fn run_commit_and_propose_packed(
        &mut self,
        ops: &[(usize, usize, usize, Option<(u32, Option<sample::DsparkSampleCfg>)>)],
        counts_by_lane: &HashMap<usize, &HashMap<u32, u32>>,
    ) -> Result<HashMap<usize, crate::kimi31::dspark::DsparkProposal>> {
        if ops.is_empty() {
            return Ok(HashMap::new());
        }
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::CommitAndProposePacked { ops: ops.to_vec() }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let out = match self.model.commit_and_propose_packed(&mut self.states, ops, counts_by_lane) {
            Ok(m) => m,
            Err(e) => {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        };
        Ok(out)
    }

    fn run_verify_packed(
        &mut self,
        lanes: &[(usize, Vec<u32>)],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::VerifyPacked {
                lanes: lanes.to_vec(),
                topk_k,
                penalties: penalties.cloned(),
                schema_bits: schema_bits.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
        let mut ptrs: Vec<*mut SeqState> = lanes
            .iter()
            .map(|(l, _)| &mut self.states[*l] as *mut SeqState)
            .collect();
        let mut mut_refs: Vec<&mut SeqState> = ptrs.iter_mut().map(|p| unsafe { &mut **p }).collect();
        let toks_refs: Vec<&[u32]> = lanes.iter().map(|(_, t)| t.as_slice()).collect();
        let res = self
            .model
            .forward_packed_verify_topk_with(&mut mut_refs, &toks_refs, topk_k, penalties, sm);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_tree_verify_lane(
        &mut self,
        lane: usize,
        tree: &crate::kimi31::dspark::SpecTree,
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::TreeVerifyLane {
                lane,
                tokens: tree.tokens.clone(),
                parents: tree.parents.clone(),
                depths: tree.depths.clone(),
                anc_masks: tree.anc_masks.clone(),
                topk_k,
                penalties: penalties.cloned(),
                schema_bits: schema_bits.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
        let res = self
            .model
            .forward_tree_topk_with(&mut self.states[lane], tree, topk_k, penalties, sm);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_commit_tree_and_propose_lane(
        &mut self,
        lane: usize,
        base_pos: usize,
        accepted_path: &[usize],
        prop: Option<(u32, Option<sample::DsparkSampleCfg>)>,
        counts: Option<&HashMap<u32, u32>>,
    ) -> Result<Option<crate::kimi31::dspark::DsparkProposal>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::CommitTreeAndProposeLane {
                lane,
                base_pos,
                accepted_path: accepted_path.to_vec(),
                prop: prop.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        if let Err(e) = self.model.commit_tree_path(&mut self.states[lane], base_pos, accepted_path) {
            self.alive.store(false, Relaxed);
            return Err(e);
        }
        if let Some((anchor, samp)) = prop {
            match self.model.dspark_propose(&mut self.states[lane], anchor, samp.as_ref(), counts) {
                Ok(p) => Ok(Some(p)),
                Err(e) => {
                    self.alive.store(false, Relaxed);
                    Err(e)
                }
            }
        } else {
            Ok(None)
        }
    }

    /// Admit `job` onto free `lane_id` with allocated KV slab `(kv_base, cap)`.
    fn admit_lane(&mut self, lane_id: usize, kv_base: usize, cap: usize, job: PendingJob) -> Result<ActiveLane> {
        let t_start = Instant::now();
        self.run_reset_lane(lane_id, kv_base, cap)?;

        let mut prefix_hit = 0usize;
        let mut prefix_hit_pinned = false;
        if self.prefix_on {
            let job_vis = job.vision.as_deref();
            let job_dig = job.img_digest;
            if let Some((slot, pos, pinned)) = self
                .prefix_cache
                .lookup_with_pin_prefix_digest(&job.prompt_ids, |len| job_vis.map_or(job_dig, |v| v.digest_up_to(len)))
            {
                if pos > 0 && pos < job.prompt_ids.len() && pos <= cap && self.run_restore_prefix_lane(lane_id, slot)? {
                    prefix_hit = pos;
                    prefix_hit_pinned = pinned;
                    PREFIX_HITS.fetch_add(1, Relaxed);
                    if pinned {
                        PREFIX_PINNED_HITS.fetch_add(1, Relaxed);
                    }
                    PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
                }
            }
        }

        let topk_k = job.cfg.sample.required_rank_topk();
        let gpu_pen_active = job.cfg.sample.has_penalties();
        let cpu_sample_after_gpu = if gpu_pen_active {
            job.cfg.sample.without_penalties()
        } else {
            job.cfg.sample.clone()
        };
        let rng = Rng::new(job.cfg.sample.seed);
        let schema_guard = job
            .cfg
            .schema
            .clone()
            .map(|m| KimiSchemaGuard::new(m, job.cfg.enable_thinking));

        Ok(ActiveLane {
            lane_id,
            prompt_ids: job.prompt_ids,
            img_digest: job.img_digest,
            vision: job.vision,
            encoded_imgs: Vec::new(),
            sys_prefix_end: job.sys_prefix_end,
            frontier_end: job.frontier_end,
            cfg: job.cfg,
            topk_k,
            gpu_pen_active,
            cpu_sample_after_gpu,
            rng,
            schema_guard,
            prefix_hit,
            prefix_hit_pinned,
            t_start,
            tx: job.tx,
            phase: LanePhase::Prefill {
                pf_pos: prefix_hit,
                sys_saved: false,
                frontier_saved: false,
            },
        })
    }

    /// Run one Sarathi prefill chunk on `al`. Transitions `al` to `LanePhase::Decode` on final chunk,
    /// or returns `Some(GenStats)` if generation ended immediately on token 0 (EOS / max_tokens == 0).
    fn step_prefill_chunk(&mut self, al: &mut ActiveLane, decode_active: usize) -> Result<Option<GenStats>> {
        let vocab_size = self.model.cfg.vocab_size;
        let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
        let max_pf = if decode_active > 0 {
            self.prefill_chunk.min(128)
        } else {
            self.prefill_chunk
        };
        let pf_chunk = crate::kelly_sched::prefill_chunk_size(
            chunk_mode,
            max_pf,
            (max_pf / 2).max(1),
            decode_active,
        )
        .clamp(1, max_pf);

        let (pf_pos, sys_saved, frontier_saved) = match al.phase {
            LanePhase::Prefill { pf_pos, sys_saved, frontier_saved } => (pf_pos, sys_saved, frontier_saved),
            LanePhase::Decode { .. } => return Ok(None),
        };

        // Determine next stop target (system-prompt pin boundary, frontier boundary, or prompt end)
        let mut target_end = al.prompt_ids.len();
        let mut hit_sys = false;
        let mut hit_frontier = false;
        if !sys_saved {
            if let Some(se) = al.sys_prefix_end.filter(|&e| {
                self.prefix_on && e >= 64 && e < al.prompt_ids.len() && pf_pos < e
            }) {
                target_end = se;
                hit_sys = true;
            }
        }
        if !hit_sys && !frontier_saved {
            if let Some(fe) = al.frontier_end.filter(|&e| {
                self.prefix_on && e >= pf_pos + 256 && e <= al.prompt_ids.len().saturating_sub(4)
            }) {
                target_end = fe;
                hit_frontier = true;
            }
        }

        let end_pos = (pf_pos + pf_chunk).min(target_end);
        let is_prompt_last = end_pos >= al.prompt_ids.len();
        let k = if is_prompt_last { al.topk_k } else { 1 };
        let sm_pack = if is_prompt_last {
            al.schema_guard
                .as_ref()
                .and_then(|g| g.allowed_bitset())
                .and_then(|bits| crate::json_schema::pack_row_bitsets(&[Some(bits)], vocab_size))
        } else {
            None
        };
        let chunk = al.prompt_ids[pf_pos..end_pos].to_vec();
        let (vis_pos, vis_embs) =
            super::prepare_chunk_vision(&self.model, al.vision.as_deref(), &mut al.encoded_imgs, pf_pos, end_pos)?;
        let vis_emb_opt = (!vis_pos.is_empty()).then_some(vis_embs.as_slice());
        let cands = self.run_chunk_lane_vision(al.lane_id, &chunk, k, None, sm_pack, &vis_pos, vis_emb_opt)?;

        let mut next_sys_saved = sys_saved;
        let mut next_frontier_saved = frontier_saved;
        if hit_sys && end_pos == target_end {
            next_sys_saved = true;
            let sys_slice = &al.prompt_ids[..target_end];
            let sys_dig = al.vision.as_deref().map_or(al.img_digest, |v| v.digest_up_to(target_end));
            if let Some(slot) = self.prefix_cache.pick_slot_with_pin(sys_slice, sys_dig, true) {
                self.run_save_prefix_lane(al.lane_id, slot, sys_slice.to_vec(), sys_dig, true)?;
            }
        } else if hit_frontier && end_pos == target_end {
            next_frontier_saved = true;
            let f_slice = &al.prompt_ids[..target_end];
            let f_dig = al.vision.as_deref().map_or(al.img_digest, |v| v.digest_up_to(target_end));
            if let Some(slot) = self.prefix_cache.pick_slot(f_slice, f_dig) {
                self.run_save_prefix_lane(al.lane_id, slot, f_slice.to_vec(), f_dig, false)?;
            }
        }

        if !is_prompt_last {
            al.phase = LanePhase::Prefill {
                pf_pos: end_pos,
                sys_saved: next_sys_saved,
                frontier_saved: next_frontier_saved,
            };
            return Ok(None);
        }

        // Release decoded image patches / temp references immediately once prefill finishes
        al.encoded_imgs.clear();
        al.vision = None;

        // Save completed prompt checkpoint into multi-turn PrefixCache
        if self.prefix_on && al.prompt_ids.len() >= 64 && al.prefix_hit < al.prompt_ids.len() {
            if let Some(slot) = self.prefix_cache.pick_slot(&al.prompt_ids, al.img_digest) {
                self.run_save_prefix_lane(al.lane_id, slot, al.prompt_ids.clone(), al.img_digest, false)?;
            }
        }

        let prefill_s = al.t_start.elapsed().as_secs_f64();
        let ttft_s = prefill_s;
        let prefilled_toks = al.prompt_ids.len().saturating_sub(al.prefix_hit);
        if prefill_s > 1e-6 && prefilled_toks > 0 {
            LAST_PREFILL_TPS_X100.store(((prefilled_toks as f64 / prefill_s) * 100.0) as u64, Relaxed);
        }

        let raw_first = sample_from_candidates(&cands, &al.cpu_sample_after_gpu, &HashMap::new(), &mut al.rng);
        let first_tok = crate::think_budget::filter_tok(&mut al.cfg.think_budget, raw_first);
        let limit = al
            .cfg
            .max_tokens
            .min(self.states[al.lane_id].max_seq_len.saturating_sub(al.prompt_ids.len()));

        let mut stop_matcher = StopMatcher::new(al.cfg.stop_seqs.clone());
        let mut loop_det = al
            .cfg
            .loop_detect
            .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
        let mut copy_span = if self.mtp_on && self.suffix_drafter_on {
            Some(CopySpan::new(
                &al.prompt_ids,
                CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N),
            ))
        } else {
            None
        };

        // Check immediate termination before emitting token 0 (limit == 0 or immediate EOS)
        if limit == 0 || self.tok.is_stop(first_tok) {
            let end = if limit == 0 { StopEnd::Length } else { StopEnd::Eos };
            TOKENS_IN.fetch_add(al.prompt_ids.len() as u64, Relaxed);
            return Ok(Some(GenStats {
                prompt_tokens: al.prompt_ids.len(),
                completion_tokens: 0,
                prefix_hit: al.prefix_hit,
                prefix_hit_pinned: al.prefix_hit_pinned,
                end,
                prefill_s,
                decode_s: 0.0,
                ttft_s,
                copy_rounds: 0,
                copy_drafted: 0,
                copy_accepted: 0,
                spec_rounds: 0,
                spec_drafted: 0,
                spec_accepted: 0,
                dspark_rounds: 0,
                dspark_drafted: 0,
                dspark_accepted: 0,
                gaad_rounds: 0,
                gaad_forced: 0,
                gaad_drafted: 0,
                gaad_accepted: 0,
            }));
        }

        // Emit token 0 immediately!
        let mut gen_toks = Vec::with_capacity(limit.min(4096));
        let mut ctx_tokens = al.prompt_ids.clone();
        let mut counts = HashMap::new();
        gen_toks.push(first_tok);
        ctx_tokens.push(first_tok);
        if al.gpu_pen_active {
            *counts.entry(first_tok).or_insert(0) += 1;
        }
        let piece = self.tok.decode(&[first_tok], false).unwrap_or_default();
        let sstep = al.schema_guard.as_mut().map(|g| g.step(first_tok, &piece));
        let out_p = stop_matcher.push(&piece);
        let mut immediate_end: Option<StopEnd> = None;
        if !out_p.is_empty() && al.tx.send(EngineEvent::Piece(out_p)).is_err() {
            immediate_end = Some(StopEnd::Eos);
        } else if stop_matcher.stopped {
            immediate_end = Some(StopEnd::StopSeq);
        } else if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
            immediate_end = Some(StopEnd::Eos);
        } else if let Some(ld) = loop_det.as_mut() {
            if ld.feed(first_tok) {
                LOOP_STOPS.fetch_add(1, Relaxed);
                immediate_end = Some(StopEnd::LoopDetected);
            }
        }
        if immediate_end.is_none() && 1 >= limit {
            immediate_end = Some(StopEnd::Length);
        }
        if let Some(ref mut cs) = copy_span {
            cs.commit_follow(&[first_tok]);
        }

        if let Some(end) = immediate_end {
            let tail = stop_matcher.finish();
            if !tail.is_empty() {
                let _ = al.tx.send(EngineEvent::Piece(tail));
            }
            TOKENS_IN.fetch_add(al.prompt_ids.len() as u64, Relaxed);
            TOKENS_OUT.fetch_add(1, Relaxed);
            return Ok(Some(GenStats {
                prompt_tokens: al.prompt_ids.len(),
                completion_tokens: 1,
                prefix_hit: al.prefix_hit,
                prefix_hit_pinned: al.prefix_hit_pinned,
                end,
                prefill_s,
                decode_s: 0.0,
                ttft_s,
                copy_rounds: 0,
                copy_drafted: 0,
                copy_accepted: 0,
                spec_rounds: 0,
                spec_drafted: 0,
                spec_accepted: 0,
                dspark_rounds: 0,
                dspark_drafted: 0,
                dspark_accepted: 0,
                gaad_rounds: 0,
                gaad_forced: 0,
                gaad_drafted: 0,
                gaad_accepted: 0,
            }));
        }

        al.phase = LanePhase::Decode {
            t_dec: Instant::now(),
            next_tok: first_tok,
            generated: 1,
            limit,
            gen_toks,
            ctx_tokens,
            counts,
            stop_matcher,
            loop_det,
            copy_span,
            curve_k: CurveK::new(),
            draft_cap: 4,
            pending_commit: None,
            pending_tree_commit: None,
            prefill_s,
            ttft_s,
            copy_rounds: 0,
            copy_drafted: 0,
            copy_accepted: 0,
            spec_rounds: 0,
            spec_drafted: 0,
            spec_accepted: 0,
            dspark_rounds: 0,
            dspark_drafted: 0,
            dspark_accepted: 0,
        };
        Ok(None)
    }

    /// Run ONE packed multi-lane decode/verify round across ALL lanes currently in `LanePhase::Decode`.
    /// Returns a list of `(slot_idx, GenStats)` for any lanes that finished on this round!
    fn step_decode_packed(&mut self, active: &mut [Option<ActiveLane>]) -> Result<Vec<(usize, GenStats)>> {
        let vocab_size = self.model.cfg.vocab_size;
        let dec_slots: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                matches!(a.as_ref().map(|x| &x.phase), Some(LanePhase::Decode { .. })).then_some(i)
            })
            .collect();
        if dec_slots.is_empty() {
            return Ok(Vec::new());
        }
        let n_dec = dec_slots.len();
        let cad_cap = cadence_draft_cap(n_dec);

        // 1. Build ONE fused `CommitAndProposePacked` op across all decoding lanes!
        //    First handle any pending W6 SpecTree commit (fused with DSpark propose when solo c=1!).
        let mut cap_ops: Vec<(usize, usize, usize, Option<(u32, Option<sample::DsparkSampleCfg>)>)> =
            Vec::with_capacity(n_dec);
        let mut want_dspark = vec![false; n_dec];
        let mut copy_props: Vec<Option<crate::copy_span::Proposal>> = vec![None; n_dec];
        let mut max_rems = vec![0usize; n_dec];
        let mut solo_tree_commit: Option<(usize, usize, Vec<usize>, Option<(u32, Option<sample::DsparkSampleCfg>)>)> = None;

        for (di, &si) in dec_slots.iter().enumerate() {
            let al = active[si].as_mut().unwrap();
            let lane_id = al.lane_id;
            let schema_armed = al.schema_guard.as_ref().is_some_and(|g| g.is_armed());
            let (pc, ptc, next_tok, max_rem, cprop) = match &mut al.phase {
                LanePhase::Decode {
                    next_tok,
                    generated,
                    limit,
                    pending_commit,
                    pending_tree_commit,
                    copy_span,
                    draft_cap,
                    ..
                } => {
                    let rem_gen = limit.saturating_sub(*generated);
                    let eff_seq = if let Some((bp, ref path)) = pending_tree_commit {
                        *bp + path.len()
                    } else {
                        self.states[lane_id].seq_len
                            - pending_commit.map_or(0, |(k, t)| t - k)
                    };
                    let rem_ctx = self.states[lane_id].max_seq_len.saturating_sub(eff_seq + 1);
                    let mr = rem_gen.min(rem_ctx).min(cad_cap);
                    let cp = if self.mtp_on && !schema_armed && mr > 0 {
                        copy_span
                            .as_mut()
                            .and_then(|cs| cs.propose((*draft_cap).min(mr)))
                    } else {
                        None
                    };
                    (pending_commit.take(), pending_tree_commit.take(), *next_tok, mr, cp)
                }
                _ => unreachable!(),
            };
            max_rems[di] = max_rem;
            let use_dspark = self.mtp_on && !schema_armed && max_rem > 0 && self.model.dspark.is_some();
            want_dspark[di] = use_dspark;
            copy_props[di] = cprop;
            let prop_arg = if use_dspark {
                let dspark_sample = if !al.cfg.sample.is_pure_greedy() {
                    Some(sample::DsparkSampleCfg {
                        temperature: al.cfg.sample.temperature,
                        top_p: al.cfg.sample.top_p,
                        top_k: al.cfg.sample.top_k,
                        min_p: al.cfg.sample.min_p,
                        repetition_penalty: al.cfg.sample.repetition_penalty,
                        frequency_penalty: al.cfg.sample.frequency_penalty,
                        presence_penalty: al.cfg.sample.presence_penalty,
                        seed: al.rng.next_u64(),
                    })
                } else {
                    None
                };
                Some((next_tok, dspark_sample))
            } else {
                None
            };
            if let Some((base_pos, path)) = ptc {
                if n_dec == 1 {
                    solo_tree_commit = Some((lane_id, base_pos, path, prop_arg));
                } else {
                    // Transitioning from solo tree -> concurrent batch: flush tree commit first!
                    let _ = self.run_commit_tree_and_propose_lane(lane_id, base_pos, &path, None, None)?;
                    if prop_arg.is_some() {
                        cap_ops.push((lane_id, 0, 0, prop_arg));
                    }
                }
            } else if pc.is_some() || prop_arg.is_some() {
                let (pk, pt) = pc.unwrap_or((0, 0));
                cap_ops.push((lane_id, pk, pt, prop_arg));
            }
        }

        let t_ds = Instant::now();
        let dspark_props = if let Some((lane_id, base_pos, path, prop_arg)) = solo_tree_commit {
            let cnt = match &active[dec_slots[0]].as_ref().unwrap().phase {
                LanePhase::Decode { counts, .. } => Some(counts),
                _ => None,
            };
            let mut m = HashMap::new();
            if let Some(p) = self.run_commit_tree_and_propose_lane(lane_id, base_pos, &path, prop_arg, cnt)? {
                m.insert(lane_id, p);
            }
            m
        } else if !cap_ops.is_empty() {
            let mut counts_map: HashMap<usize, &HashMap<u32, u32>> = HashMap::new();
            for &si in &dec_slots {
                let al = active[si].as_ref().unwrap();
                if let LanePhase::Decode { ref counts, .. } = al.phase {
                    counts_map.insert(al.lane_id, counts);
                }
            }
            self.run_commit_and_propose_packed(&cap_ops, &counts_map)?
        } else {
            HashMap::new()
        };
        let dspark_draft_ms = t_ds.elapsed().as_secs_f64() * 1e3 / (n_dec.max(1) as f64);

        // 1b. W7: Live Solo (`c = 1`) Lossless Branching SpecTree (`T == 0` Greedy / `T > 0` SetExact)!
        //     Fires ONLY when a real high-value branch exists (uncertain T>0 runner-ups from DSpark
        //     top-64 Markov distribution OR divergent CopySpan chain vs DSpark spine), keeping linear
        //     high-confidence steps on the 0-overhead linear CUDA-graphed fast path!
        if n_dec == 1 && self.mtp_on {
            let si = dec_slots[0];
            let (lane_id, schema_armed, is_greedy, topk_k_solo, gpu_pen_active) = {
                let al = active[si].as_ref().unwrap();
                (
                    al.lane_id,
                    al.schema_guard.as_ref().is_some_and(|g| g.is_armed()),
                    al.cfg.sample.is_pure_greedy(),
                    al.topk_k,
                    al.gpu_pen_active,
                )
            };
            let max_rem = max_rems[0];
            // W7c: Invoke branching `SpecTree` on greedy (`T == 0`, exact `TreeVerifyMode::Greedy`)
            // whenever CopySpan produces a divergent branch alongside DSpark (53+ tok/s on edits!).
            // Sampled (`T > 0`) stays on linear coupled Leviathan rejection sampling + CopySpan
            // arbitration (`CurveK::prefer_copy_span`), never downgrading to uncoupled `SetExact`!
            if is_greedy && !schema_armed && max_rem >= 2 && copy_props[0].is_some() {
                if let Some(dprop) = dspark_props.get(&lane_id) {
                    let (next_tok, chosen_k) = match &mut active[si].as_mut().unwrap().phase {
                        LanePhase::Decode { next_tok, curve_k, .. } => {
                            let mk = self
                                .dspark_depth_override
                                .unwrap_or(dprop.tokens.len())
                                .min(dprop.tokens.len())
                                .min(max_rem);
                            let k = if self.dspark_depth_override.is_some() {
                                mk
                            } else {
                                curve_k.choose_dspark_k(&dprop.probs, mk, self.dspark_survival_thresh)
                            };
                            (*next_tok, k)
                        }
                        _ => unreachable!(),
                    };
                    const TREE_BUDGET: usize = 10;
                    if chosen_k >= 1 && !dprop.tokens.is_empty() {
                        let mut tree = crate::kimi31::dspark::SpecTree::from_linear(
                            next_tok,
                            &dprop.tokens[..chosen_k],
                            &dprop.probs[..chosen_k],
                        );
                        // Splice divergent CopySpan chain alongside DSpark (strictly dominates either alone!)
                        if let Some(ref cprop) = copy_props[0] {
                            let clen = cprop.tokens.len().min(max_rem);
                            if clen > 0 {
                                let _ = tree.fuse_chain(&cprop.tokens[..clen], 0.70, TREE_BUDGET);
                            }
                        }
                        let has_branch = tree
                            .parents
                            .iter()
                            .enumerate()
                            .skip(1)
                            .any(|(i, &p)| p != (i as i32 - 1));
                        let base_pos = self.states[lane_id].seq_len;
                        if has_branch
                            && tree.len() <= TREE_BUDGET
                            && tree.validate()
                            && base_pos + tree.len() <= self.states[lane_id].max_seq_len
                        {
                            let tree_pen = if gpu_pen_active {
                                let al = active[si].as_ref().unwrap();
                                match &al.phase {
                                    LanePhase::Decode { gen_toks, .. } => build_tree_sparse_penalties(
                                        gen_toks,
                                        &tree,
                                        al.cfg.sample.repetition_penalty,
                                        al.cfg.sample.frequency_penalty,
                                        al.cfg.sample.presence_penalty,
                                    ),
                                    _ => None,
                                }
                            } else {
                                None
                            };

                            let t_round = Instant::now();
                            let tree_cands =
                                self.run_tree_verify_lane(lane_id, &tree, topk_k_solo, tree_pen.as_ref(), None)?;
                            let verify_ms = t_round.elapsed().as_secs_f64() * 1e3;

                            let al = active[si].as_mut().unwrap();
                            let empty_cnt = HashMap::new();
                            let target_dists: Vec<Vec<(u32, f32)>> = tree_cands
                                .iter()
                                .map(|row| {
                                    sample::candidate_distribution(row, &al.cpu_sample_after_gpu, &empty_cnt)
                                })
                                .collect();
                            let dist_refs: Vec<&[(u32, f32)]> =
                                target_dists.iter().map(|v| v.as_slice()).collect();
                            let vmode = if is_greedy {
                                crate::kimi31::dspark::tree::TreeVerifyMode::Greedy
                            } else {
                                crate::kimi31::dspark::tree::TreeVerifyMode::SetExact
                            };
                            let outcome = crate::kimi31::dspark::tree::verify_tree_lossless(
                                &tree,
                                &dist_refs,
                                vmode,
                                base_pos as u64,
                                || al.rng.next_f32() as f64,
                            );

                            let mut done_end: Option<StopEnd> = None;
                            let mut commit_path = outcome.accepted_path.clone();
                            let drafted_n = tree.len() - 1;
                            match &mut al.phase {
                                LanePhase::Decode {
                                    next_tok: nt,
                                    generated,
                                    limit,
                                    gen_toks,
                                    ctx_tokens,
                                    counts,
                                    stop_matcher,
                                    loop_det,
                                    copy_span,
                                    curve_k,
                                    pending_commit,
                                    pending_tree_commit,
                                    dspark_rounds,
                                    dspark_drafted,
                                    dspark_accepted,
                                    ..
                                } => {
                                    let mut accepted = 0usize;
                                    let mut emitted_batch: Vec<u32> = Vec::with_capacity(outcome.accepted_drafts);
                                    let mut override_bonus: Option<u32> = None;

                                    for j in 0..outcome.accepted_drafts {
                                        let d_raw = outcome.emitted_tokens[j];
                                        let d_tok = crate::think_budget::filter_tok(&mut al.cfg.think_budget, d_raw);
                                        if d_tok != d_raw || self.tok.is_stop(d_tok) {
                                            commit_path.truncate(j + 1);
                                            override_bonus = Some(d_tok);
                                            break;
                                        }
                                        accepted = j + 1;
                                        emitted_batch.push(d_tok);
                                        ctx_tokens.push(d_tok);
                                        gen_toks.push(d_tok);
                                        *generated += 1;
                                        if al.gpu_pen_active {
                                            *counts.entry(d_tok).or_insert(0) += 1;
                                        }
                                        let d_piece = self.tok.decode(&[d_tok], false).unwrap_or_default();
                                        let sstep = al.schema_guard.as_mut().map(|g| g.step(d_tok, &d_piece));
                                        let out_p = stop_matcher.push(&d_piece);
                                        if !out_p.is_empty() && al.tx.send(EngineEvent::Piece(out_p)).is_err() {
                                            commit_path.truncate(j + 2);
                                            done_end = Some(StopEnd::Eos);
                                            break;
                                        }
                                        if stop_matcher.stopped {
                                            commit_path.truncate(j + 2);
                                            done_end = Some(StopEnd::StopSeq);
                                            break;
                                        }
                                        if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                                            commit_path.truncate(j + 2);
                                            done_end = Some(StopEnd::Eos);
                                            break;
                                        }
                                        if let Some(ld) = loop_det.as_mut() {
                                            if ld.feed(d_tok) {
                                                LOOP_STOPS.fetch_add(1, Relaxed);
                                                commit_path.truncate(j + 2);
                                                done_end = Some(StopEnd::LoopDetected);
                                                break;
                                            }
                                        }
                                        if *generated >= *limit {
                                            commit_path.truncate(j + 2);
                                            done_end = Some(StopEnd::Length);
                                            break;
                                        }
                                        if al.schema_guard.as_ref().is_some_and(|g| g.is_armed()) {
                                            commit_path.truncate(j + 2);
                                            break;
                                        }
                                    }

                                    let kept = commit_path.len();
                                    if let Some(ref mut cs) = copy_span {
                                        cs.note_neural_round(kept);
                                        cs.commit(None, 0, &emitted_batch);
                                    }
                                    curve_k.observe_dspark(
                                        &dprop.probs[..chosen_k],
                                        chosen_k,
                                        accepted.min(chosen_k),
                                        dspark_draft_ms,
                                        verify_ms,
                                    );
                                    *dspark_rounds += 1;
                                    *dspark_drafted += drafted_n;
                                    *dspark_accepted += accepted;
                                    DSPARK_ROUNDS.fetch_add(1, Relaxed);
                                    DSPARK_DRAFTED.fetch_add(drafted_n as u64, Relaxed);
                                    DSPARK_ACCEPTED.fetch_add(accepted as u64, Relaxed);

                                    if done_end.is_none() {
                                        let bonus_raw = override_bonus.unwrap_or_else(|| {
                                            if accepted == outcome.accepted_drafts {
                                                outcome.emitted_tokens[outcome.accepted_drafts]
                                            } else {
                                                let leaf_node = *commit_path.last().unwrap();
                                                sample_from_candidates(
                                                    &tree_cands[leaf_node],
                                                    &al.cpu_sample_after_gpu,
                                                    &empty_cnt,
                                                    &mut al.rng,
                                                )
                                            }
                                        });
                                        let bonus_tok =
                                            crate::think_budget::filter_tok(&mut al.cfg.think_budget, bonus_raw);
                                        if self.tok.is_stop(bonus_tok) {
                                            done_end = Some(StopEnd::Eos);
                                        } else {
                                            *nt = bonus_tok;
                                            ctx_tokens.push(bonus_tok);
                                            gen_toks.push(bonus_tok);
                                            *generated += 1;
                                            if al.gpu_pen_active {
                                                *counts.entry(bonus_tok).or_insert(0) += 1;
                                            }
                                            let piece = self.tok.decode(&[bonus_tok], false).unwrap_or_default();
                                            let sstep = al.schema_guard.as_mut().map(|g| g.step(bonus_tok, &piece));
                                            let out_p = stop_matcher.push(&piece);
                                            if !out_p.is_empty() && al.tx.send(EngineEvent::Piece(out_p)).is_err() {
                                                done_end = Some(StopEnd::Eos);
                                            } else if stop_matcher.stopped {
                                                done_end = Some(StopEnd::StopSeq);
                                            } else if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                                                done_end = Some(StopEnd::Eos);
                                            } else if let Some(ld) = loop_det.as_mut() {
                                                if ld.feed(bonus_tok) {
                                                    LOOP_STOPS.fetch_add(1, Relaxed);
                                                    done_end = Some(StopEnd::LoopDetected);
                                                }
                                            }
                                            if done_end.is_none() && (*generated >= *limit || al.tx.is_closed()) {
                                                done_end = Some(if *generated >= *limit {
                                                    StopEnd::Length
                                                } else {
                                                    StopEnd::Eos
                                                });
                                            }
                                        }
                                    }

                                    *pending_commit = None;
                                    if done_end.is_some() {
                                        *pending_tree_commit = None;
                                    } else {
                                        *pending_tree_commit = Some((base_pos, commit_path.clone()));
                                    }
                                }
                                _ => unreachable!(),
                            }

                            if let Some(end) = done_end {
                                let _ = self.run_commit_tree_and_propose_lane(
                                    lane_id,
                                    base_pos,
                                    &commit_path,
                                    None,
                                    None,
                                )?;
                                let stats = self.finalize_decode_lane(al, end);
                                return Ok(vec![(si, stats)]);
                            }
                            return Ok(Vec::new());
                        }
                    }
                }
            }
        }

        // 2. W2c+W7c: Waterfill draft allocation pinned to `total_m <= 16` (1 MMA tile across TFQ5 MoE +
        //    NVFP4 `ks8` + BF12 + `BatchDSpark`, yielding ~1 pinned CUDA graph shape per concurrency!).
        let wf_alloc: Option<Vec<usize>> = if n_dec >= 2 && self.dspark_depth_override.is_none() {
            let empty_slice: &[f32] = &[];
            let prob_slices: Vec<&[f32]> = dec_slots
                .iter()
                .map(|&si| {
                    let lid = active[si].as_ref().unwrap().lane_id;
                    dspark_props.get(&lid).map_or(empty_slice, |p| p.probs.as_slice())
                })
                .collect();
            let m_cap = if n_dec >= 5 { c8_total_m_cap() } else { 16 };
            Some(crate::kimi31::dspark::waterfill_draft_alloc(
                m_cap,
                &prob_slices,
                &max_rems,
                self.dspark_survival_thresh.min(0.10),
            ))
        } else {
            None
        };

        struct LanePlan {
            slot_idx: usize,
            lane_id: usize,
            row_off: usize,
            m_l: usize,
            draft_kind: DraftKind,
            drafts: Vec<u32>,
            dspark_probs: Vec<f32>,
            draft_dists: Vec<Option<Vec<(u32, f32)>>>,
            copy_prop: Option<crate::copy_span::Proposal>,
            used_schema_mask: bool,
        }

        let mut plans: Vec<LanePlan> = Vec::with_capacity(n_dec);
        let mut packed_lanes: Vec<(usize, Vec<u32>)> = Vec::with_capacity(n_dec);
        let mut batch_topk_k = 1usize;
        let mut any_pen = false;
        let mut any_schema = false;
        let mut total_m = 0usize;

        for (di, &si) in dec_slots.iter().enumerate() {
            let al = active[si].as_mut().unwrap();
            let lane_id = al.lane_id;
            batch_topk_k = batch_topk_k.max(al.topk_k);
            if al.gpu_pen_active {
                any_pen = true;
            }
            let schema_armed = al.schema_guard.as_ref().is_some_and(|g| g.is_armed());
            if schema_armed {
                any_schema = true;
            }
            let (next_tok, ctx_tokens, draft_cap, curve_k) = match &mut al.phase {
                LanePhase::Decode {
                    next_tok,
                    ctx_tokens,
                    draft_cap,
                    curve_k,
                    ..
                } => (*next_tok, ctx_tokens, *draft_cap, curve_k),
                _ => unreachable!(),
            };

            let max_rem = max_rems[di];
            let mut draft_kind = DraftKind::None;
            let mut drafts: Vec<u32> = Vec::new();
            let mut dspark_probs: Vec<f32> = Vec::new();
            let mut draft_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::new();
            let mut chosen_copy: Option<crate::copy_span::Proposal> = None;

            if let Some(dprop) = dspark_props.get(&lane_id) {
                let max_k = self
                    .dspark_depth_override
                    .unwrap_or(dprop.tokens.len())
                    .min(dprop.tokens.len())
                    .min(max_rem);
                let k = if let Some(ref wf) = wf_alloc {
                    wf[di].min(max_k)
                } else if self.dspark_depth_override.is_some() {
                    max_k
                } else {
                    curve_k.choose_dspark_k(&dprop.probs, max_k, self.dspark_survival_thresh)
                };
                if let Some(ref cprop) = copy_props[di] {
                    if curve_k.prefer_copy_span(cprop) {
                        let c_lim = wf_alloc.as_ref().map_or(cprop.tokens.len(), |wf| wf[di].max(1)).min(max_rem);
                        if c_lim > 0 {
                            draft_kind = DraftKind::CopySpan;
                            drafts = cprop.tokens[..cprop.tokens.len().min(c_lim)].to_vec();
                            chosen_copy = copy_props[di].clone();
                        }
                    }
                }
                if drafts.is_empty() && k > 0 {
                    draft_kind = DraftKind::Dspark;
                    drafts = dprop.tokens[..k].to_vec();
                    dspark_probs = dprop.probs[..k].to_vec();
                    if !dprop.draft_dists.is_empty() {
                        draft_dists = dprop.draft_dists[..k].iter().cloned().map(Some).collect();
                    }
                }
            } else if let Some(ref cprop) = copy_props[di] {
                draft_kind = DraftKind::CopySpan;
                drafts = cprop.tokens.clone();
                chosen_copy = copy_props[di].clone();
            }

            if drafts.is_empty()
                && self.mtp_on
                && !schema_armed
                && max_rem > 0
                && self.suffix_drafter_on
                && ctx_tokens.len() >= crate::suffix_draft::DEFAULT_MIN_CTX_N
            {
                let qs = ctx_tokens.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
                let ext = crate::suffix_draft::extend_from_ctx(
                    ctx_tokens,
                    &ctx_tokens[qs..],
                    crate::suffix_draft::DEFAULT_MIN_CTX_N,
                    draft_cap.min(max_rem),
                );
                if !ext.is_empty() {
                    draft_kind = DraftKind::Suffix;
                    drafts = ext;
                }
            }

            let mut vtoks = Vec::with_capacity(1 + drafts.len());
            vtoks.push(next_tok);
            vtoks.extend_from_slice(&drafts);
            let m_l = vtoks.len();
            plans.push(LanePlan {
                slot_idx: si,
                lane_id,
                row_off: total_m,
                m_l,
                draft_kind,
                drafts,
                dspark_probs,
                draft_dists,
                copy_prop: chosen_copy,
                used_schema_mask: schema_armed,
            });
            packed_lanes.push((lane_id, vtoks));
            total_m += m_l;
        }

        // 3. Build combined full-vocab GPU sparse penalties & JSON-schema masks across all `total_m` rows!
        let pen_sp = if any_pen {
            let mut pen_items: Vec<(&[u32], &[u32], f32, f32, f32)> = Vec::with_capacity(n_dec);
            for (di, pl) in plans.iter().enumerate() {
                let al = active[pl.slot_idx].as_ref().unwrap();
                let gen_slice: &[u32] = match &al.phase {
                    LanePhase::Decode { gen_toks, .. } => gen_toks.as_slice(),
                    _ => unreachable!(),
                };
                if al.gpu_pen_active {
                    pen_items.push((
                        gen_slice,
                        packed_lanes[di].1.as_slice(),
                        al.cfg.sample.repetition_penalty,
                        al.cfg.sample.frequency_penalty,
                        al.cfg.sample.presence_penalty,
                    ));
                } else {
                    pen_items.push((&[], packed_lanes[di].1.as_slice(), 1.0, 0.0, 0.0));
                }
            }
            crate::sampler::build_sparse_penalties(&pen_items)
        } else {
            None
        };

        let sm_pack = if any_schema {
            let mut row_bitsets: Vec<Option<Arc<Vec<u32>>>> = Vec::with_capacity(total_m);
            for pl in &plans {
                let al = active[pl.slot_idx].as_ref().unwrap();
                if let Some(ref g) = al.schema_guard {
                    if g.is_armed() {
                        row_bitsets.push(g.allowed_bitset());
                        for _ in 1..pl.m_l {
                            row_bitsets.push(None);
                        }
                        continue;
                    }
                }
                for _ in 0..pl.m_l {
                    row_bitsets.push(None);
                }
            }
            crate::json_schema::pack_row_bitsets(&row_bitsets, vocab_size)
        } else {
            None
        };

        // 4. Execute ONE single 93-layer packed forward + ONE Velo-Fabric top-K AllReduce across ALL lanes!
        let t_round = Instant::now();
        let verify_cands = self.run_verify_packed(&packed_lanes, batch_topk_k, pen_sp.as_ref(), sm_pack)?;
        let verify_ms = t_round.elapsed().as_secs_f64() * 1e3;

        // 5. Independent per-lane lossless Leviathan rejection sampling, token streaming & completion!
        let mut finished: Vec<(usize, GenStats)> = Vec::new();
        let mut cleanup_commits: Vec<(usize, usize, usize, Option<(u32, Option<sample::DsparkSampleCfg>)>)> = Vec::new();

        for pl in plans {
            let al = active[pl.slot_idx].as_mut().unwrap();
            let row_slice = &verify_cands[pl.row_off..pl.row_off + pl.m_l];

            let mut done_end: Option<StopEnd> = None;
            let (kept, total) = match &mut al.phase {
                LanePhase::Decode {
                    next_tok,
                    generated,
                    limit,
                    gen_toks,
                    ctx_tokens,
                    counts,
                    stop_matcher,
                    loop_det,
                    copy_span,
                    curve_k,
                    draft_cap,
                    pending_commit,
                    copy_rounds,
                    copy_drafted,
                    copy_accepted,
                    spec_rounds,
                    spec_drafted,
                    spec_accepted,
                    dspark_rounds,
                    dspark_drafted,
                    dspark_accepted,
                    ..
                } => {
                    let mut accepted = 0usize;
                    let mut emitted_batch: Vec<u32> = Vec::with_capacity(pl.drafts.len());
                    let mut next_from_verify: Option<u32> = None;

                    for j in 0..pl.drafts.len() {
                        let target_dist =
                            sample::candidate_distribution(&row_slice[j], &al.cpu_sample_after_gpu, &HashMap::new());
                        let q_dist = pl.draft_dists.get(j).and_then(|o| o.as_deref());
                        match sample::verify_rejection_step(&target_dist, pl.drafts[j], q_dist, &mut al.rng) {
                            Err(replacement) => {
                                next_from_verify = Some(crate::think_budget::filter_tok(&mut al.cfg.think_budget, replacement));
                                break;
                            }
                            Ok(d_raw) => {
                                let d_tok = crate::think_budget::filter_tok(&mut al.cfg.think_budget, d_raw);
                                if d_tok != d_raw || self.tok.is_stop(d_tok) {
                                    next_from_verify = Some(d_tok);
                                    break;
                                }
                                accepted = j + 1;
                                emitted_batch.push(d_tok);
                                ctx_tokens.push(d_tok);
                                gen_toks.push(d_tok);
                                *generated += 1;
                                if al.gpu_pen_active {
                                    *counts.entry(d_tok).or_insert(0) += 1;
                                }
                                let d_piece = self.tok.decode(&[d_tok], false).unwrap_or_default();
                                let sstep = al.schema_guard.as_mut().map(|g| g.step(d_tok, &d_piece));
                                let out_p = stop_matcher.push(&d_piece);
                                if !out_p.is_empty() && al.tx.send(EngineEvent::Piece(out_p)).is_err() {
                                    done_end = Some(StopEnd::Eos);
                                    break;
                                }
                                if stop_matcher.stopped {
                                    done_end = Some(StopEnd::StopSeq);
                                    break;
                                }
                                if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                                    done_end = Some(StopEnd::Eos);
                                    break;
                                }
                                if let Some(ld) = loop_det.as_mut() {
                                    if ld.feed(d_tok) {
                                        LOOP_STOPS.fetch_add(1, Relaxed);
                                        done_end = Some(StopEnd::LoopDetected);
                                        break;
                                    }
                                }
                                if *generated >= *limit {
                                    done_end = Some(StopEnd::Length);
                                    break;
                                }
                                if !pl.used_schema_mask && al.schema_guard.as_ref().is_some_and(|g| g.is_armed()) {
                                    break;
                                }
                            }
                        }
                    }

                    let kept = accepted + 1;
                    // Update CopySpan / CurveK / spec counters
                    if let Some(ref mut cs) = copy_span {
                        match pl.draft_kind {
                            DraftKind::CopySpan => cs.commit(pl.copy_prop.as_ref(), accepted, &emitted_batch),
                            DraftKind::Dspark => {
                                cs.note_neural_round(kept);
                                cs.commit(None, 0, &emitted_batch);
                            }
                            DraftKind::Suffix => cs.commit(None, 0, &emitted_batch),
                            DraftKind::None => cs.commit_follow(&[*next_tok]),
                        }
                    }
                    match pl.draft_kind {
                        DraftKind::Dspark => {
                            curve_k.observe_dspark(
                                &pl.dspark_probs,
                                pl.drafts.len(),
                                accepted,
                                dspark_draft_ms,
                                verify_ms,
                            );
                            *dspark_rounds += 1;
                            *dspark_drafted += pl.drafts.len();
                            *dspark_accepted += accepted;
                            DSPARK_ROUNDS.fetch_add(1, Relaxed);
                            DSPARK_DRAFTED.fetch_add(pl.drafts.len() as u64, Relaxed);
                            DSPARK_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                        }
                        DraftKind::CopySpan => {
                            curve_k.observe_copy(pl.drafts.len(), accepted, verify_ms);
                            *copy_rounds += 1;
                            *copy_drafted += pl.drafts.len();
                            *copy_accepted += accepted;
                            COPYSPAN_ROUNDS.fetch_add(1, Relaxed);
                            COPYSPAN_DRAFTED.fetch_add(pl.drafts.len() as u64, Relaxed);
                            COPYSPAN_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                        }
                        DraftKind::Suffix => {
                            *spec_rounds += 1;
                            *spec_drafted += pl.drafts.len();
                            *spec_accepted += accepted;
                            SUFFIX_ROUNDS.fetch_add(1, Relaxed);
                            SUFFIX_DRAFTED.fetch_add(pl.drafts.len() as u64, Relaxed);
                            SUFFIX_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                        }
                        DraftKind::None => {}
                    }
                    if matches!(pl.draft_kind, DraftKind::CopySpan | DraftKind::Suffix) {
                        if accepted == pl.drafts.len() {
                            *draft_cap = (*draft_cap + 2).min(cad_cap);
                        } else if accepted * 2 < pl.drafts.len() {
                            *draft_cap = 3;
                        }
                    }

                    // Sample bonus/replacement token and emit it right now if not stopped!
                    if done_end.is_none() {
                        let candidate_tok = match next_from_verify {
                            Some(t) => t,
                            None => {
                                let bonus_row = &row_slice[accepted];
                                let raw = if !pl.used_schema_mask
                                    && al.schema_guard.as_ref().is_some_and(|g| g.is_armed())
                                {
                                    let g = al.schema_guard.as_ref().unwrap();
                                    let filt: Vec<(u32, f32)> = bonus_row
                                        .iter()
                                        .copied()
                                        .filter(|&(id, _)| g.is_token_allowed(id))
                                        .collect();
                                    if !filt.is_empty() {
                                        sample_from_candidates(&filt, &al.cpu_sample_after_gpu, &HashMap::new(), &mut al.rng)
                                    } else if let Some(ft) = g.forced_token() {
                                        ft
                                    } else {
                                        sample_from_candidates(bonus_row, &al.cpu_sample_after_gpu, &HashMap::new(), &mut al.rng)
                                    }
                                } else {
                                    sample_from_candidates(bonus_row, &al.cpu_sample_after_gpu, &HashMap::new(), &mut al.rng)
                                };
                                crate::think_budget::filter_tok(&mut al.cfg.think_budget, raw)
                            }
                        };

                        if self.tok.is_stop(candidate_tok) {
                            done_end = Some(StopEnd::Eos);
                        } else {
                            *next_tok = candidate_tok;
                            ctx_tokens.push(candidate_tok);
                            gen_toks.push(candidate_tok);
                            *generated += 1;
                            if al.gpu_pen_active {
                                *counts.entry(candidate_tok).or_insert(0) += 1;
                            }
                            let piece = self.tok.decode(&[candidate_tok], false).unwrap_or_default();
                            let sstep = al.schema_guard.as_mut().map(|g| g.step(candidate_tok, &piece));
                            let out_p = stop_matcher.push(&piece);
                            if !out_p.is_empty() && al.tx.send(EngineEvent::Piece(out_p)).is_err() {
                                done_end = Some(StopEnd::Eos);
                            } else if stop_matcher.stopped {
                                done_end = Some(StopEnd::StopSeq);
                            } else if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                                done_end = Some(StopEnd::Eos);
                            } else if let Some(ld) = loop_det.as_mut() {
                                if ld.feed(candidate_tok) {
                                    LOOP_STOPS.fetch_add(1, Relaxed);
                                    done_end = Some(StopEnd::LoopDetected);
                                }
                            }
                            if done_end.is_none() && (*generated >= *limit || al.tx.is_closed()) {
                                done_end = Some(if *generated >= *limit { StopEnd::Length } else { StopEnd::Eos });
                            }
                        }
                    }

                    if done_end.is_some() {
                        *pending_commit = None;
                    } else {
                        *pending_commit = Some((kept, pl.m_l));
                    }
                    (kept, pl.m_l)
                }
                _ => unreachable!(),
            };

            if let Some(end) = done_end {
                cleanup_commits.push((pl.lane_id, kept, total, None));
                let stats = self.finalize_decode_lane(al, end);
                finished.push((pl.slot_idx, stats));
            }
        }

        if !cleanup_commits.is_empty() {
            let empty_map = HashMap::new();
            let _ = self.run_commit_and_propose_packed(&cleanup_commits, &empty_map)?;
        }

        Ok(finished)
    }

    fn finalize_decode_lane(&mut self, al: &mut ActiveLane, end: StopEnd) -> GenStats {
        match &mut al.phase {
            LanePhase::Decode {
                t_dec,
                generated,
                ctx_tokens,
                stop_matcher,
                copy_span,
                prefill_s,
                ttft_s,
                copy_rounds,
                copy_drafted,
                copy_accepted,
                spec_rounds,
                spec_drafted,
                spec_accepted,
                dspark_rounds,
                dspark_drafted,
                dspark_accepted,
                ..
            } => {
                let tail_flushed = stop_matcher.finish();
                if !tail_flushed.is_empty() {
                    let _ = al.tx.send(EngineEvent::Piece(tail_flushed));
                }
                if let Some(ref mut rec) = self.copy_rec {
                    if let Some(ref mut cs) = copy_span {
                        cs.flush_record(rec);
                    } else if ctx_tokens.len() >= crate::copy_record::KEY_LEN {
                        rec.ids.add(ctx_tokens);
                    }
                }
                let decode_s = t_dec.elapsed().as_secs_f64();
                if decode_s > 1e-6 && *generated > 1 {
                    LAST_DECODE_TPS_X100.store((((*generated - 1) as f64 / decode_s) * 100.0) as u64, Relaxed);
                }
                TOKENS_IN.fetch_add(al.prompt_ids.len() as u64, Relaxed);
                TOKENS_OUT.fetch_add(*generated as u64, Relaxed);
                GenStats {
                    prompt_tokens: al.prompt_ids.len(),
                    completion_tokens: *generated,
                    prefix_hit: al.prefix_hit,
                    prefix_hit_pinned: al.prefix_hit_pinned,
                    end,
                    prefill_s: *prefill_s,
                    decode_s,
                    ttft_s: *ttft_s,
                    copy_rounds: *copy_rounds,
                    copy_drafted: *copy_drafted,
                    copy_accepted: *copy_accepted,
                    spec_rounds: *spec_rounds,
                    spec_drafted: *spec_drafted,
                    spec_accepted: *spec_accepted,
                    dspark_rounds: *dspark_rounds,
                    dspark_drafted: *dspark_drafted,
                    dspark_accepted: *dspark_accepted,
                    gaad_rounds: 0,
                    gaad_forced: 0,
                    gaad_drafted: 0,
                    gaad_accepted: 0,
                }
            }
            _ => unreachable!(),
        }
    }
}

pub(super) fn spawn_batched_worker(mut eng: BatchedEngine, mut rx: mpsc::UnboundedReceiver<PendingJob>) {
    std::thread::Builder::new()
        .name("kimi31-batched-engine".into())
        .spawn(move || {
            crate::cpu_affinity::pin_worker();
            crate::kv_vmm::note_tp_role();
            let n_lanes = eng.states.len();
            let mut slab_pool = KvSlabPool::new(n_lanes, eng.total_kv_slots);
            let mut active: Vec<Option<ActiveLane>> = (0..n_lanes).map(|_| None).collect();
            let mut queue: Vec<PendingJob> = Vec::new();
            let mut rr_prefill = 0usize;

            loop {
                let any_active = active.iter().any(Option::is_some);
                if !any_active && queue.is_empty() {
                    ACTIVE_LANES.store(0, Relaxed);
                    match rx.blocking_recv() {
                        Some(j) => queue.push(j),
                        None => break,
                    }
                }
                while let Ok(j) = rx.try_recv() {
                    queue.push(j);
                }

                // 1. Admit queued jobs into free lanes + free contiguous KV slabs (`kelly_sched` ordering)
                if !queue.is_empty() {
                    if let Err(e) = eng.trim_prefix_for_uma_pressure() {
                        crate::boot_report::warn(&format!("kimi31 prefix UMA trim: {e:#}"));
                    }
                    let sched_pol = crate::kelly_sched::sched_policy();
                    loop {
                        let Some(free_slot) = active.iter().position(Option::is_none) else {
                            break;
                        };
                        if queue.is_empty() {
                            break;
                        }
                        let pick = crate::kelly_sched::pick_admission_idx(queue.len(), sched_pol, Instant::now(), |i| {
                            (queue[i].prompt_ids.len() + queue[i].cfg.max_tokens.min(4096), queue[i].arrival)
                        })
                        .unwrap_or(0);
                        let block_cap = slab_pool.block_cap;
                        let p_len = queue[pick].prompt_ids.len();
                        let need = if p_len + 2048 <= block_cap {
                            block_cap
                        } else {
                            (p_len + queue[pick].cfg.max_tokens.min(8192)).min(eng.total_kv_slots)
                        };
                        let Some((kv_base, cap)) = slab_pool.try_alloc(free_slot, need) else {
                            // Slab temporarily occupied by active lanes; wait until a lane frees blocks!
                            break;
                        };
                        let job = queue.remove(pick);
                        match eng.admit_lane(free_slot, kv_base, cap, job) {
                            Ok(al) => active[free_slot] = Some(al),
                            Err(e) => {
                                slab_pool.release(free_slot);
                                crate::boot_report::warn(&format!("kimi31 admit_lane error: {e:#}"));
                                break;
                            }
                        }
                    }
                }

                let cur_active = active.iter().filter(|x| x.is_some()).count();
                ACTIVE_LANES.store(cur_active as u64, Relaxed);

                // 2. Sarathi chunked prefill: advance ONE prefilling lane by 1 chunk (interleaved with decode!)
                let decode_active = active
                    .iter()
                    .filter(|a| matches!(a.as_ref().map(|x| &x.phase), Some(LanePhase::Decode { .. })))
                    .count();
                let mut pf_pick: Option<usize> = None;
                for off in 0..n_lanes {
                    let idx = (rr_prefill + off) % n_lanes;
                    if matches!(active[idx].as_ref().map(|x| &x.phase), Some(LanePhase::Prefill { .. })) {
                        pf_pick = Some(idx);
                        rr_prefill = (idx + 1) % n_lanes;
                        break;
                    }
                }
                if let Some(idx) = pf_pick {
                    let mut al = active[idx].take().unwrap();
                    match eng.step_prefill_chunk(&mut al, decode_active) {
                        Ok(Some(stats)) => {
                            let _ = al.tx.send(EngineEvent::Done(stats));
                            slab_pool.release(idx);
                        }
                        Ok(None) => {
                            active[idx] = Some(al);
                        }
                        Err(e) => {
                            let _ = al.tx.send(EngineEvent::Err(format!("{e:#}")));
                            slab_pool.release(idx);
                        }
                    }
                }

                // 3. Packed multi-lane decode/verify across ALL decoding lanes in ONE forward pass!
                match eng.step_decode_packed(&mut active) {
                    Ok(done_list) => {
                        for (slot_idx, stats) in done_list {
                            if let Some(al) = active[slot_idx].take() {
                                let _ = al.tx.send(EngineEvent::Done(stats));
                            }
                            slab_pool.release(slot_idx);
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for idx in 0..n_lanes {
                            if let Some(al) = active[idx].take() {
                                let _ = al.tx.send(EngineEvent::Err(msg.clone()));
                                slab_pool.release(idx);
                            }
                        }
                    }
                }

                let _ = eng.check_alive();
            }
            super::SERVING.store(0, Relaxed);
        })
        .expect("spawn kimi31-batched-engine thread");
}
