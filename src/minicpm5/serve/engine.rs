//! `minicpm5::serve::engine` — Continuous-batching multi-lane serving engine (`max_lanes = 32`)
//! with first-class `temperature > 0` lossless Optimal Block Verification (Sun et al., arXiv 2403.10444),
//! Batched Multi-Lane `DWarp-v1`, Carry-Over Draft Editing, Pass-2 Dual-Branch Pivot-Tree,
//! lossless `Suffix-Drafter` + `CopyRecord`, GPU `PrefixPool` with DWarp rings,
//! Kelly-Stall admission + Sarathi interleaved chunked prefill, thermal guard, and SPMD lockstep TP!

use super::metrics as m;
use crate::copy_record::{CopyRecord, Identity as CopyIdentity};
use crate::minicpm5::chat::{MiniCpm5StreamParser, MiniCpm5Tokenizer, StreamDelta};
use crate::minicpm5::cpu::{
    build_target_probs, exact_leviathan_step, exact_pivot_tree_2branch_step,
    leviathan_verify_chain_lazy, mc5_u01, optimal_block_verify_chain_lazy, sample_from_sparse,
    SamplingParams,
};
use crate::minicpm5::model::dwarp::{DwarpLaneReq, MiniCpm5SpecController};
use crate::minicpm5::model::forward::{
    MiniCpm5BatchPenalties, MiniCpm5GpuEngine, MAX_DECODE_ROWS, PREFILL_CHUNK,
};
use crate::minicpm5::model::prefix::MiniCpm5PrefixCache;
use crate::minicpm5::tp::launch::{broadcast_tp_op, MiniCpm5TpOp};
use anyhow::{anyhow, Result};
use cudarc::driver::DevicePtr;
use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tmpsc;

#[derive(Clone, Debug)]
pub struct MiniCpm5GenRequest {
    pub req_id: String,
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub is_chat: bool,
    pub prompt_started_in_think: bool,
    pub think_budget: Option<usize>,
    pub cancelled: Arc<AtomicBool>,
}

#[derive(Clone, Debug)]
pub enum MiniCpm5StreamEvent {
    Delta(StreamDelta),
    RawText(String),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

struct ActiveLane {
    lane_id: usize,
    req: MiniCpm5GenRequest,
    tx: tmpsc::UnboundedSender<MiniCpm5StreamEvent>,
    parser: MiniCpm5StreamParser,
    pos: usize,
    anchor_tok: u32,
    gen_tokens: usize,
    think_tokens: usize,
    in_think: bool,
    step_idx: u64,
    all_toks: Vec<u32>,
    raw_generated: String,
}

struct PrefillingLane {
    lane_id: usize,
    req: MiniCpm5GenRequest,
    tx: tmpsc::UnboundedSender<MiniCpm5StreamEvent>,
    start_pos: usize,
    dwarp_tail_start: usize,
    save_boundary: Option<(usize, u64, u64)>,
    saved_pfx: bool,
    arrived_at: Instant,
}

enum PrefillProgress {
    More,
    Ready(ActiveLane),
    Finished(usize),
}

#[derive(Clone)]
pub struct MiniCpm5ServeWorker {
    tx: mpsc::SyncSender<(MiniCpm5GenRequest, tmpsc::UnboundedSender<MiniCpm5StreamEvent>)>,
    pub tokenizer: Arc<MiniCpm5Tokenizer>,
    pub model_name: String,
    pub max_seq_len: usize,
    pub max_lanes: usize,
}

impl MiniCpm5ServeWorker {
    pub fn spawn(
        engine: MiniCpm5GpuEngine,
        spec: MiniCpm5SpecController,
        streams: Vec<TcpStream>,
        tokenizer: Arc<MiniCpm5Tokenizer>,
        model_name: String,
        max_waiting: usize,
    ) -> Self {
        let max_seq_len = engine.opts.max_seq_len;
        let max_lanes = engine.opts.max_lanes;
        let (tx, rx) = mpsc::sync_channel(max_waiting.max(16));
        let tok_c = tokenizer.clone();
        m::WORKER_ALIVE.store(true, Ordering::Relaxed);
        std::thread::Builder::new()
            .name("minicpm5-worker".into())
            .spawn(move || {
                crate::cpu_affinity::pin_worker();
                let res = worker_loop(engine, spec, streams, tok_c, rx);
                m::WORKER_ALIVE.store(false, Ordering::Relaxed);
                if let Err(e) = res {
                    crate::rprintln!("[minicpm5-worker] FATAL: {e:#}");
                }
            })
            .expect("spawn minicpm5-worker");
        Self { tx, tokenizer, model_name, max_seq_len, max_lanes }
    }

    pub fn submit(&self, req: MiniCpm5GenRequest) -> Result<tmpsc::UnboundedReceiver<MiniCpm5StreamEvent>> {
        if !m::WORKER_ALIVE.load(Ordering::Relaxed) {
            return Err(anyhow!("MiniCPM5 worker is not alive"));
        }
        let (etx, erx) = tmpsc::unbounded_channel();
        self.tx
            .try_send((req, etx))
            .map_err(|_| anyhow!("MiniCPM5 request queue full (HTTP 429/503)"))?;
        m::REQS_QUEUED.fetch_add(1, Ordering::Relaxed);
        Ok(erx)
    }
}

/// Compute per-lane DWarp draft block width respecting `sum(B_lane + 1) <= MAX_DECODE_ROWS = 64`!
pub fn verify_safe_block_len(
    spec: &MiniCpm5SpecController,
    lane_id: usize,
    active_lanes: usize,
    opts: &crate::minicpm5::config::MiniCpm5Options,
) -> usize {
    let want = spec.choose_block_len(lane_id, active_lanes, opts);
    let verify_cap = (MAX_DECODE_ROWS / active_lanes.max(1)).saturating_sub(1).max(1);
    want.min(verify_cap)
}

fn worker_loop(
    mut engine: MiniCpm5GpuEngine,
    mut spec: MiniCpm5SpecController,
    mut streams: Vec<TcpStream>,
    tok: Arc<MiniCpm5Tokenizer>,
    rx: mpsc::Receiver<(MiniCpm5GenRequest, tmpsc::UnboundedSender<MiniCpm5StreamEvent>)>,
) -> Result<()> {
    let max_lanes = engine.opts.max_lanes;
    let mut waiting: Vec<(MiniCpm5GenRequest, tmpsc::UnboundedSender<MiniCpm5StreamEvent>, Instant)> = Vec::new();
    let mut prefilling: Vec<PrefillingLane> = Vec::new();
    let mut active: Vec<ActiveLane> = Vec::new();
    let mut free_lanes: VecDeque<usize> = (0..max_lanes).collect();
    let mut last_hb = Instant::now();
    let mut copy_rec = CopyRecord::memory(
        CopyIdentity::from_tokenizer_bytes(b"minicpm5", engine.model.cfg.vocab_size as u32),
        16 << 20,
        false,
    );

    loop {
        // 1. Drain incoming requests (blocking cleanly when completely idle!)
        if active.is_empty() && prefilling.is_empty() && waiting.is_empty() {
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok((req, tx)) => {
                    m::REQS_QUEUED.fetch_sub(1, Ordering::Relaxed);
                    waiting.push((req, tx, Instant::now()));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !streams.is_empty() && last_hb.elapsed() >= Duration::from_secs(2) {
                        let _ = broadcast_tp_op(&mut streams, &MiniCpm5TpOp::IdleNop);
                        last_hb = Instant::now();
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let _ = broadcast_tp_op(&mut streams, &MiniCpm5TpOp::Shutdown);
                    break;
                }
            }
        }
        while let Ok((req, tx)) = rx.try_recv() {
            m::REQS_QUEUED.fetch_sub(1, Ordering::Relaxed);
            waiting.push((req, tx, Instant::now()));
        }

        // 2. Kelly-Stall admission of waiting requests into free lanes (sets up KV + PrefixPool!)
        let sched_pol = crate::kelly_sched::sched_policy();
        while !waiting.is_empty() && !free_lanes.is_empty() {
            let now = Instant::now();
            let pick = crate::kelly_sched::pick_admission_idx(waiting.len(), sched_pol, now, |i| {
                (waiting[i].0.prompt_ids.len(), waiting[i].2)
            })
            .unwrap_or(0);
            let (req, tx, arrived_at) = waiting.remove(pick);
            if req.cancelled.load(Ordering::Relaxed) {
                continue;
            }
            if req.prompt_ids.is_empty() || req.prompt_ids.len() >= engine.opts.max_seq_len {
                let _ = tx.send(MiniCpm5StreamEvent::Error(format!(
                    "prompt length {} exceeds max_seq_len {}",
                    req.prompt_ids.len(),
                    engine.opts.max_seq_len
                )));
                continue;
            }
            let lane_id = free_lanes.pop_front().unwrap();
            m::REQS_TOTAL.fetch_add(1, Ordering::Relaxed);
            m::PROMPT_TOKS.fetch_add(req.prompt_ids.len() as u64, Ordering::Relaxed);
            match begin_prefill(&mut engine, &mut spec, &mut streams, lane_id, req, tx, arrived_at) {
                Ok(pf) => prefilling.push(pf),
                Err(e) => {
                    free_lanes.push_back(lane_id);
                    crate::rprintln!("[minicpm5-worker] begin_prefill error: {e:#}");
                }
            }
        }

        // 3. Advance ONE Sarathi/Kelly-Stall prefill chunk (full 2048 when solo, 256-512 when decoding!)
        if !prefilling.is_empty() {
            let now = Instant::now();
            let cands: Vec<(usize, usize, f64)> = prefilling
                .iter()
                .enumerate()
                .map(|(i, pf)| {
                    (
                        i,
                        pf.req.prompt_ids.len().saturating_sub(pf.start_pos),
                        now.saturating_duration_since(pf.arrived_at).as_secs_f64(),
                    )
                })
                .collect();
            let pf_idx = crate::kelly_sched::pick_prefill_lane(&cands, sched_pol).unwrap_or(0);
            if prefilling[pf_idx].req.cancelled.load(Ordering::Relaxed) {
                let pf = prefilling.remove(pf_idx);
                free_lanes.push_back(pf.lane_id);
            } else {
                let chunk_cap = crate::kelly_sched::prefill_chunk_size(
                    crate::kelly_sched::chunked_prefill_mode(),
                    PREFILL_CHUNK,
                    512,
                    active.len(),
                );
                crate::thermal::pace();
                match advance_prefill_chunk(
                    &mut engine,
                    &mut spec,
                    &mut streams,
                    &tok,
                    &mut copy_rec,
                    &mut prefilling[pf_idx],
                    chunk_cap,
                ) {
                    Ok(PrefillProgress::More) => {}
                    Ok(PrefillProgress::Ready(lane)) => {
                        prefilling.remove(pf_idx);
                        active.push(lane);
                    }
                    Ok(PrefillProgress::Finished(lid)) => {
                        prefilling.remove(pf_idx);
                        free_lanes.push_back(lid);
                    }
                    Err(e) => {
                        let pf = prefilling.remove(pf_idx);
                        free_lanes.push_back(pf.lane_id);
                        crate::rprintln!("[minicpm5-worker] prefill chunk error: {e:#}");
                    }
                }
            }
        }

        m::REQS_ACTIVE.store((active.len() + prefilling.len()) as u64, Ordering::Relaxed);
        if active.is_empty() {
            continue;
        }

        // 4. Execute ONE batched speculative (or pure decode) step across ALL `active` lanes (`c = 1..32`)!
        crate::thermal::pace();
        let finished_lanes =
            step_active_batch(&mut engine, &mut spec, &mut streams, &tok, &mut copy_rec, &mut active)?;
        for lid in finished_lanes {
            free_lanes.push_front(lid);
        }
        m::REQS_ACTIVE.store((active.len() + prefilling.len()) as u64, Ordering::Relaxed);
    }
    Ok(())
}

fn begin_prefill(
    engine: &mut MiniCpm5GpuEngine,
    spec: &mut MiniCpm5SpecController,
    streams: &mut [TcpStream],
    lane_id: usize,
    req: MiniCpm5GenRequest,
    tx: tmpsc::UnboundedSender<MiniCpm5StreamEvent>,
    arrived_at: Instant,
) -> Result<PrefillingLane> {
    broadcast_tp_op(streams, &MiniCpm5TpOp::LaneReset { lane_id, prompt_toks: req.prompt_ids.clone() })?;
    engine.kv.reset_lane(engine.kernels, lane_id)?;
    engine.hist_reset_lane(lane_id, &req.prompt_ids)?;
    spec.reset_lane(lane_id)?;
    if let Some(ref dw) = spec.dwarp {
        dw.hist_reset_lane(lane_id, &req.prompt_ids)?;
    }

    let n_prompt = req.prompt_ids.len();
    let capture_taps = spec.has_dwarp();
    let mut start_pos = 0usize;

    // ST-PF-001: Longest-prefix GPU DtoD cache lookup (restores BOTH target KV & 4K DWarp ring!)
    if engine.opts.prefix_cache && n_prompt >= 65 {
        if let Some((hit_key, hit_len)) = engine.prefix_cache.find_longest_prefix(&req.prompt_ids, capture_taps) {
            broadcast_tp_op(streams, &MiniCpm5TpOp::PrefixRestore { lane_id, key: hit_key })?;
            if let Some(restored) = engine.prefix_cache.restore_lane(
                engine.kernels,
                &mut engine.kv,
                spec.dwarp.as_mut(),
                lane_id,
                hit_key,
            )? {
                start_pos = restored.min(hit_len).min(n_prompt - 1);
                m::PREFIX_HITS.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            m::PREFIX_MISSES.fetch_add(1, Ordering::Relaxed);
        }
    }

    let save_boundary: Option<(usize, u64, u64)> = if engine.opts.prefix_cache && n_prompt >= 65 {
        let pfx_len = (n_prompt - 1) & !15;
        if pfx_len >= 64 && pfx_len > start_pos {
            let (k1, k2) = MiniCpm5PrefixCache::hash_pair(&req.prompt_ids[..pfx_len]);
            if !engine.prefix_cache.contains(k1) {
                Some((pfx_len, k1, k2))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let dwarp_tail_start = if let Some((pfx_len, _, _)) = save_boundary {
        pfx_len.saturating_sub(crate::minicpm5::model::dwarp::DWARP_RING_CAP)
    } else {
        n_prompt.saturating_sub(crate::minicpm5::model::dwarp::DWARP_RING_CAP)
    };

    Ok(PrefillingLane {
        lane_id,
        req,
        tx,
        start_pos,
        dwarp_tail_start,
        save_boundary,
        saved_pfx: false,
        arrived_at,
    })
}

fn advance_prefill_chunk(
    engine: &mut MiniCpm5GpuEngine,
    spec: &mut MiniCpm5SpecController,
    streams: &mut [TcpStream],
    tok: &MiniCpm5Tokenizer,
    copy_rec: &mut CopyRecord,
    pf: &mut PrefillingLane,
    chunk_cap: usize,
) -> Result<PrefillProgress> {
    let n_prompt = pf.req.prompt_ids.len();
    let capture_taps = spec.has_dwarp();
    let mut end = (pf.start_pos + chunk_cap.min(PREFILL_CHUNK).max(1)).min(n_prompt);
    if let Some((pfx_len, _, _)) = pf.save_boundary {
        if !pf.saved_pfx && pf.start_pos < pfx_len && end > pfx_len {
            end = pfx_len;
        }
    }
    let is_last = end == n_prompt;
    let chunk_taps = capture_taps && end > pf.dwarp_tail_start;
    let chunk_i32: Vec<i32> = pf.req.prompt_ids[pf.start_pos..end].iter().map(|&x| x as i32).collect();
    broadcast_tp_op(
        streams,
        &MiniCpm5TpOp::PrefillChunk {
            tokens: chunk_i32.clone(),
            start_pos: pf.start_pos,
            lane_id: pf.lane_id,
            capture_taps: chunk_taps,
            want_last_logits: is_last,
            commit_dwarp: chunk_taps,
        },
    )?;
    let lg = engine.prefill_chunk(&chunk_i32, pf.start_pos, pf.lane_id, chunk_taps, is_last)?;
    if chunk_taps {
        if let Some(ref mut dw) = spec.dwarp {
            let pos: Vec<i32> = (pf.start_pos..end).map(|p| p as i32).collect();
            let lns = vec![pf.lane_id as i32; end - pf.start_pos];
            dw.commit_taps(*engine.d_taps_bf16.device_ptr(), &pos, &lns)?;
        }
    }
    pf.start_pos = end;

    if let Some((pfx_len, k1, k2)) = pf.save_boundary {
        if !pf.saved_pfx && pf.start_pos == pfx_len {
            broadcast_tp_op(
                streams,
                &MiniCpm5TpOp::PrefixSave { lane_id: pf.lane_id, key: k1, alt_hash: k2, seq_len: pfx_len },
            )?;
            let _ = engine.prefix_cache.save_lane(
                &engine.dev,
                engine.kernels,
                &engine.kv,
                spec.dwarp.as_ref(),
                pf.lane_id,
                k1,
                k2,
                pfx_len,
            )?;
            pf.saved_pfx = true;
        }
    }

    if !is_last {
        return Ok(PrefillProgress::More);
    }

    let last_logits = lg.unwrap_or_default();
    let probs = build_target_probs(&last_logits, &pf.req.sampling);
    let first_tok = if pf.req.sampling.is_greedy() {
        probs.first().map(|x| x.0).unwrap_or(0)
    } else {
        sample_from_sparse(&probs, mc5_u01(pf.req.seed, 0) as f64)
    };

    if engine.opts.suffix_draft && pf.req.prompt_ids.len() >= 16 {
        copy_rec.ids.add(&pf.req.prompt_ids);
    }

    let lane_id = pf.lane_id;
    let mut lane = ActiveLane {
        lane_id,
        parser: MiniCpm5StreamParser::new(pf.req.prompt_started_in_think, format!("call_{}", pf.req.req_id)),
        in_think: pf.req.prompt_started_in_think,
        pos: n_prompt,
        anchor_tok: first_tok,
        gen_tokens: 0,
        think_tokens: 0,
        step_idx: 1,
        all_toks: pf.req.prompt_ids.clone(),
        raw_generated: String::new(),
        req: pf.req.clone(),
        tx: pf.tx.clone(),
    };

    if emit_tokens(&mut lane, tok, &[first_tok]) {
        return Ok(PrefillProgress::Finished(lane_id));
    }
    broadcast_tp_op(streams, &MiniCpm5TpOp::HistBump { lane_id, toks: vec![first_tok] })?;
    engine.hist_bump_lane(lane_id, &[first_tok])?;
    if let Some(ref dw) = spec.dwarp {
        dw.hist_bump_lane(lane_id, &[first_tok])?;
    }
    Ok(PrefillProgress::Ready(lane))
}

/// Optional solo-lane Pass-2 Dual-Branch Pivot-Tree plan (`--minicpm5-draft-tree on`, `T > 0` lossless!).
struct PivotTreePlan {
    p_star: usize,
    base_b: usize,
    d_b: u32,
    q_b: Vec<(u32, f64)>,
    b_tail_drafts: Vec<u32>,
    b_tail_dists: Vec<Vec<(u32, f64)>>,
}

fn step_active_batch(
    engine: &mut MiniCpm5GpuEngine,
    spec: &mut MiniCpm5SpecController,
    streams: &mut [TcpStream],
    tok: &MiniCpm5Tokenizer,
    copy_rec: &mut CopyRecord,
    active: &mut Vec<ActiveLane>,
) -> Result<Vec<usize>> {
    let c = active.len();
    let has_dwarp = spec.has_dwarp();

    // 1. Batched Multi-Lane DWarp-v1 Draft (`c = 1..32` in ONE pass!) + Suffix/CopyRecord extension!
    let mut lane_drafts: Vec<Vec<u32>> = Vec::with_capacity(c);
    let mut lane_confs: Vec<Vec<f32>> = Vec::with_capacity(c);
    let mut lane_dists: Vec<Vec<Vec<(u32, f64)>>> = Vec::with_capacity(c);

    if has_dwarp {
        let mut reqs = Vec::with_capacity(c);
        for lane in active.iter() {
            let max_rem = lane.req.max_tokens.saturating_sub(lane.gen_tokens + 1);
            let b = verify_safe_block_len(spec, lane.lane_id, c, &engine.opts).min(max_rem.max(1));
            let mut edit_toks = Vec::new();
            if engine.opts.draft_edit && !spec.carry_edit[lane.lane_id].is_empty() {
                edit_toks = vec![u32::MAX; b];
                let carry = &spec.carry_edit[lane.lane_id];
                for s in 1..b {
                    if let Some(&ct) = carry.get(s - 1) {
                        edit_toks[s] = ct;
                    }
                }
            }
            reqs.push(DwarpLaneReq {
                lane_id: lane.lane_id,
                anchor_tok: lane.anchor_tok,
                anchor_pos: lane.pos,
                block_len: b,
                temp: lane.req.sampling.temperature,
                top_p: lane.req.sampling.top_p,
                top_k: lane.req.sampling.top_k as i32,
                min_p: lane.req.sampling.min_p,
                rep_pen: lane.req.sampling.rep_penalty,
                freq_pen: lane.req.sampling.freq_penalty,
                pres_pen: lane.req.sampling.pres_penalty,
                rng_seed: lane.req.seed ^ lane.step_idx.wrapping_mul(0xD1B5_4A32_D192_ED03),
                edit_toks,
                commit_toks: Vec::new(),
                intra_mask: Vec::new(),
                custom_pos: Vec::new(),
                custom_depths: Vec::new(),
            });
        }
        let conf_off = spec.dwarp.as_ref().unwrap().conf_bias_offset;
        broadcast_tp_op(streams, &MiniCpm5TpOp::DwarpDraftBatch { reqs: reqs.clone(), conf_bias_offset: conf_off })?;
        let outs = spec.dwarp.as_mut().unwrap().draft_batch(
            engine.model.embed_ptr(),
            &engine.xport,
            &engine.opts,
            &reqs,
        )?;
        for (i, mut o) in outs.into_iter().enumerate() {
            // ST-SPEC-002/001/035: Free host-side Suffix + CopyRecord extension inside the SAME 16-row TC tile!
            // 100% lossless at BOTH T == 0 AND T > 0 (one-hot proposal q = 1_{d_ext}!)
            if c == 1 && engine.opts.suffix_draft && !engine.opts.draft_tree {
                let max_rem = active[i].req.max_tokens.saturating_sub(active[i].gen_tokens + 1);
                let tile_room = 15usize.min(max_rem).saturating_sub(o.drafts.len());
                if tile_room > 0 && !o.drafts.is_empty() {
                    let ext = crate::suffix_draft::extend_greedy_draft(
                        &active[i].all_toks,
                        &o.drafts,
                        tile_room,
                        Some(copy_rec),
                    );
                    let sampled = !active[i].req.sampling.is_greedy();
                    for &d_ext in &ext {
                        o.drafts.push(d_ext);
                        o.confs.push(0.90);
                        if sampled {
                            o.sparse_dists.push(vec![(d_ext, 1.0)]);
                        }
                    }
                }
            }
            lane_drafts.push(o.drafts);
            lane_confs.push(o.confs);
            lane_dists.push(o.sparse_dists);
        }
    } else if engine.opts.suffix_draft {
        // No neural drafter loaded -> zero-GPU-cost lossless Suffix + CopyRecord drafter (`T == 0` AND `T > 0`!)
        let verify_cap = (MAX_DECODE_ROWS / c.max(1)).saturating_sub(1).min(8);
        for lane in active.iter() {
            let max_rem = lane.req.max_tokens.saturating_sub(lane.gen_tokens + 1);
            let max_ext = verify_cap.min(max_rem);
            let prop = crate::suffix_draft::propose_from_ctx(&lane.all_toks, max_ext, Some(copy_rec));
            let sampled = !lane.req.sampling.is_greedy();
            let dists = if sampled {
                prop.iter().map(|&d| vec![(d, 1.0)]).collect()
            } else {
                Vec::new()
            };
            lane_confs.push(vec![0.85; prop.len()]);
            lane_drafts.push(prop);
            lane_dists.push(dists);
        }
    } else {
        for _ in 0..c {
            lane_drafts.push(Vec::new());
            lane_confs.push(Vec::new());
            lane_dists.push(Vec::new());
        }
    }

    // 1b. ST-SPEC-032: Optional Pass-2 Dual-Branch Pivot-Tree (`--minicpm5-draft-tree on`, solo `T > 0` lossless!)
    let mut pivot_tree: Option<PivotTreePlan> = None;
    if c == 1
        && has_dwarp
        && engine.opts.draft_tree
        && !active[0].req.sampling.is_greedy()
        && lane_drafts[0].len() >= 2
        && lane_drafts[0].len() <= 13
    {
        let len_a = lane_drafts[0].len();
        let lane = &active[0];
        let mut chosen_pivot: Option<(usize, u32, Vec<(u32, f64)>)> = None;
        for p in 0..len_a {
            if lane_confs[0].get(p).copied().unwrap_or(1.0) < engine.opts.draft_pivot_tau {
                let d_a = lane_drafts[0][p];
                let q_a = &lane_dists[0][p];
                // Without-replacement sibling distribution `q_b = norm(q_a \ {d_a})`
                let mut q_b: Vec<(u32, f64)> = q_a.iter().copied().filter(|&(t, _)| t != d_a).collect();
                let sb: f64 = q_b.iter().map(|x| x.1).sum();
                if sb >= 0.05 && !q_b.is_empty() {
                    for x in q_b.iter_mut() {
                        x.1 /= sb;
                    }
                    let u_db = mc5_u01(lane.req.seed ^ 0x72EE_0001 ^ lane.step_idx, p) as f64;
                    let d_b = sample_from_sparse(&q_b, u_db);
                    chosen_pivot = Some((p, d_b, q_b));
                    break;
                }
            }
        }
        if let Some((p_star, d_b, q_b)) = chosen_pivot {
            let max_rem = lane.req.max_tokens.saturating_sub(lane.gen_tokens + 1);
            let k_b = (15usize.saturating_sub(len_a))
                .min(max_rem.saturating_sub(p_star))
                .min(len_a - p_star)
                .min(4);
            if k_b >= 2 && p_star + k_b <= 16 {
                let b2 = p_star + k_b;
                let mut commit_toks = vec![u32::MAX; b2];
                for s in 0..p_star {
                    if s + 1 < b2 {
                        commit_toks[s + 1] = lane_drafts[0][s];
                    }
                }
                if p_star + 1 < b2 {
                    commit_toks[p_star + 1] = d_b;
                }
                let req2 = DwarpLaneReq {
                    lane_id: lane.lane_id,
                    anchor_tok: lane.anchor_tok,
                    anchor_pos: lane.pos,
                    block_len: b2,
                    temp: lane.req.sampling.temperature,
                    top_p: lane.req.sampling.top_p,
                    top_k: lane.req.sampling.top_k as i32,
                    min_p: lane.req.sampling.min_p,
                    rep_pen: lane.req.sampling.rep_penalty,
                    freq_pen: lane.req.sampling.freq_penalty,
                    pres_pen: lane.req.sampling.pres_penalty,
                    rng_seed: lane.req.seed ^ lane.step_idx.wrapping_mul(0x94D0_49BB_1331_11EB),
                    edit_toks: Vec::new(),
                    commit_toks,
                    intra_mask: Vec::new(),
                    custom_pos: Vec::new(),
                    custom_depths: Vec::new(),
                };
                let conf_off = spec.dwarp.as_ref().unwrap().conf_bias_offset;
                broadcast_tp_op(
                    streams,
                    &MiniCpm5TpOp::DwarpDraftBatch { reqs: vec![req2.clone()], conf_bias_offset: conf_off },
                )?;
                let out2 = &spec.dwarp.as_mut().unwrap().draft_batch(
                    engine.model.embed_ptr(),
                    &engine.xport,
                    &engine.opts,
                    &[req2],
                )?[0];
                let mut b_tail_drafts = Vec::with_capacity(k_b - 1);
                let mut b_tail_dists = Vec::with_capacity(k_b - 1);
                for j in 1..k_b {
                    let idx = p_star + j;
                    if idx < out2.drafts.len() && idx < out2.sparse_dists.len() {
                        b_tail_drafts.push(out2.drafts[idx]);
                        b_tail_dists.push(out2.sparse_dists[idx].clone());
                    }
                }
                pivot_tree = Some(PivotTreePlan {
                    p_star,
                    base_b: 1 + len_a,
                    d_b,
                    q_b,
                    b_tail_drafts,
                    b_tail_dists,
                });
            }
        }
    }

    // 2. Pack verify rows `[anchor, draft_0 .. draft_{B-1}]` (+ optional Branch-B tree slots, `total <= 64`)
    let mut v_toks = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_pos = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_lanes = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_inv_t = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut row_ranges = Vec::with_capacity(c);
    let mut pen = MiniCpm5BatchPenalties::none(engine.opts.max_lanes);
    let mut tree_mask_opt: Option<Vec<u16>> = None;
    let mut kv_pos_opt: Option<Vec<i32>> = None;

    for (i, lane) in active.iter().enumerate() {
        let r0 = v_toks.len();
        let inv_t = if lane.req.sampling.is_greedy() { 0.0 } else { 1.0 / lane.req.sampling.temperature };
        let sp = &lane.req.sampling;
        pen.lane_rep[lane.lane_id] = sp.rep_penalty;
        pen.lane_freq[lane.lane_id] = sp.freq_penalty;
        pen.lane_pres[lane.lane_id] = sp.pres_penalty;
        if sp.rep_penalty != 1.0 || sp.freq_penalty != 0.0 || sp.pres_penalty != 0.0 {
            pen.any_active = true;
        }
        v_toks.push(lane.anchor_tok as i32);
        v_pos.push(lane.pos as i32);
        v_lanes.push(lane.lane_id as i32);
        v_inv_t.push(inv_t);
        for (k, &d) in lane_drafts[i].iter().enumerate() {
            v_toks.push(d as i32);
            v_pos.push((lane.pos + 1 + k) as i32);
            v_lanes.push(lane.lane_id as i32);
            v_inv_t.push(inv_t);
        }
        if i == 0 {
            if let Some(ref pt) = pivot_tree {
                let len_a = lane_drafts[0].len();
                let k_b = 1 + pt.b_tail_drafts.len();
                let mut tm = Vec::with_capacity(1 + len_a + k_b);
                let mut kp = Vec::with_capacity(1 + len_a + k_b);
                for r in 0..=len_a {
                    tm.push(((1u32 << (r + 1)) - 1) as u16);
                    kp.push((lane.pos + r) as i32);
                }
                let shared_mask: u16 = ((1u32 << (pt.p_star + 1)) - 1) as u16;
                for j in 0..k_b {
                    let tok_j = if j == 0 { pt.d_b } else { pt.b_tail_drafts[j - 1] };
                    let r = pt.base_b + j;
                    v_toks.push(tok_j as i32);
                    v_pos.push((lane.pos + 1 + pt.p_star + j) as i32);
                    v_lanes.push(lane.lane_id as i32);
                    v_inv_t.push(inv_t);
                    tm.push(shared_mask | ((((1u32 << (j + 1)) - 1) as u16) << pt.base_b));
                    kp.push((lane.pos + r) as i32);
                }
                tree_mask_opt = Some(tm);
                kv_pos_opt = Some(kp);
            }
        }
        row_ranges.push((r0, v_toks.len()));
    }

    // 3. Target Verify Forward (1 CUDA-graphed call + 1-RTT VP-Top64 AllGather!)
    broadcast_tp_op(
        streams,
        &MiniCpm5TpOp::DecodeVerifyVpTopS {
            tokens: v_toks.clone(),
            positions: v_pos.clone(),
            lanes: v_lanes.clone(),
            capture_taps: has_dwarp,
            row_inv_temps: v_inv_t.clone(),
            penalties: pen.clone(),
            tree_mask: tree_mask_opt.clone(),
            kv_positions: kv_pos_opt.clone(),
        },
    )?;
    let vp_rows = engine.decode_verify_vp_top_s(
        &v_toks,
        &v_pos,
        &v_lanes,
        has_dwarp,
        &v_inv_t,
        &pen,
        tree_mask_opt.as_deref(),
        kv_pos_opt.as_deref(),
    )?;

    // 4. Exact Lossless Optimal Block / Leviathan / 2-Branch Pivot-Tree Verification (`T == 0` & `T > 0`!)
    let mut finished_indices = Vec::new();
    let mut finished_lane_ids = Vec::new();
    let mut pv_commits: Vec<(usize, Vec<i32>, Vec<i32>)> = Vec::with_capacity(active.len() + 1);
    let mut pv_hist_bumps: Vec<(usize, Vec<u32>)> = Vec::with_capacity(active.len());
    let mut pv_seal_kvs: Vec<(usize, usize)> = Vec::new();

    for (i, lane) in active.iter_mut().enumerate() {
        let (r0, _r1) = row_ranges[i];
        let sampling = lane.req.sampling.clone();
        let rng_seed = lane.req.seed ^ lane.step_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let mut get_row_probs = |row_idx: usize| -> Result<Vec<(u32, f64)>> {
            if let Some(p) = vp_rows[row_idx].try_build_exact_probs(&sampling) {
                Ok(p)
            } else {
                m::FALLBACK_FULL_LOGITS.fetch_add(1, Ordering::Relaxed);
                broadcast_tp_op(streams, &MiniCpm5TpOp::GatherFullLogits { row: row_idx })?;
                let full_lg = engine.gather_full_logits_row(row_idx)?;
                Ok(build_target_probs(&full_lg, &sampling))
            }
        };

        let (accepted, emitted, branch_b_taken) = if i == 0 && pivot_tree.is_some() {
            let pt = pivot_tree.as_ref().unwrap();
            let mut em = Vec::with_capacity(lane_drafts[0].len() + 2);
            let mut prefix_ok = true;
            for k in 0..pt.p_star {
                let p_row = get_row_probs(r0 + k)?;
                let ua = mc5_u01(rng_seed ^ 0xA11CE_0001, k) as f64;
                let ur = mc5_u01(rng_seed ^ 0xB0B00_0002, k) as f64;
                let (ok, tok_k) = exact_leviathan_step(&p_row, &lane_dists[0][k], lane_drafts[0][k], ua, ur);
                em.push(tok_k);
                if !ok {
                    prefix_ok = false;
                    break;
                }
            }
            if !prefix_ok {
                let acc = em.len() - 1;
                (acc, em, None)
            } else {
                // Exact 2-branch without-replacement pivot verify at `p_star`!
                let p_piv = get_row_probs(r0 + pt.p_star)?;
                let uaa = mc5_u01(rng_seed ^ 0xA11CE_0001, pt.p_star) as f64;
                let uab = mc5_u01(rng_seed ^ 0x72EE_0002, pt.p_star) as f64;
                let ur = mc5_u01(rng_seed ^ 0xB0B00_0002, pt.p_star) as f64;
                let (choice, tok_p) = exact_pivot_tree_2branch_step(
                    &p_piv,
                    &lane_dists[0][pt.p_star],
                    lane_drafts[0][pt.p_star],
                    &pt.q_b,
                    pt.d_b,
                    uaa,
                    uab,
                    ur,
                );
                em.push(tok_p);
                match choice {
                    0 => {
                        // Branch A won at pivot -> verify remaining Branch A tail `[p_star + 1 .. len_a]`!
                        let tail_d = &lane_drafts[0][pt.p_star + 1..];
                        let tail_q = &lane_dists[0][pt.p_star + 1..];
                        let (acc_t, em_t) = if engine.opts.block_verify {
                            optimal_block_verify_chain_lazy(tail_d, tail_q, false, rng_seed ^ 0xA000, |k| {
                                get_row_probs(r0 + pt.p_star + 1 + k)
                            })?
                        } else {
                            leviathan_verify_chain_lazy(tail_d, tail_q, false, rng_seed ^ 0xA000, |k| {
                                get_row_probs(r0 + pt.p_star + 1 + k)
                            })?
                        };
                        em.extend_from_slice(&em_t);
                        (pt.p_star + 1 + acc_t, em, None)
                    }
                    1 => {
                        // Branch B won at pivot -> verify Branch B tail on rows `[base_b .. base_b + k_b]`!
                        let (acc_b, em_b) = if engine.opts.block_verify {
                            optimal_block_verify_chain_lazy(
                                &pt.b_tail_drafts,
                                &pt.b_tail_dists,
                                false,
                                rng_seed ^ 0xB000,
                                |k| get_row_probs(r0 + pt.base_b + k),
                            )?
                        } else {
                            leviathan_verify_chain_lazy(
                                &pt.b_tail_drafts,
                                &pt.b_tail_dists,
                                false,
                                rng_seed ^ 0xB000,
                                |k| get_row_probs(r0 + pt.base_b + k),
                            )?
                        };
                        em.extend_from_slice(&em_b);
                        (pt.p_star + 1 + acc_b, em, Some((pt.p_star, pt.base_b, 1 + acc_b)))
                    }
                    _ => (pt.p_star, em, None),
                }
            }
        } else {
            let (acc, em) = if engine.opts.block_verify {
                optimal_block_verify_chain_lazy(
                    &lane_drafts[i],
                    &lane_dists[i],
                    sampling.is_greedy(),
                    rng_seed,
                    |k| get_row_probs(r0 + k),
                )?
            } else {
                leviathan_verify_chain_lazy(
                    &lane_drafts[i],
                    &lane_dists[i],
                    sampling.is_greedy(),
                    rng_seed,
                    |k| get_row_probs(r0 + k),
                )?
            };
            (acc, em, None)
        };

        if !lane_drafts[i].is_empty() {
            m::SPEC_ROUNDS.fetch_add(1, Ordering::Relaxed);
            m::SPEC_DRAFTED.fetch_add(lane_drafts[i].len() as u64, Ordering::Relaxed);
            m::SPEC_ACCEPTED.fetch_add(accepted as u64, Ordering::Relaxed);
            spec.record_outcome(lane.lane_id, &lane_drafts[i], &lane_confs[i], accepted);
        }

        // If Branch B won on Pivot-Tree, relocate its KV slots `[base_b..)` -> `[p_star+1..)` across all ranks!
        let n_commit = accepted + 1;
        if let Some((p_star, base_b, b_cnt)) = branch_b_taken {
            let dst_pos0 = lane.pos + 1 + p_star;
            let src_pos0 = lane.pos + base_b;
            broadcast_tp_op(
                streams,
                &MiniCpm5TpOp::RelocateBranchB { lane_id: lane.lane_id, dst_pos0, src_pos0, count: b_cnt },
            )?;
            engine.kv.relocate_slots(engine.kernels, lane.lane_id, dst_pos0, src_pos0, b_cnt)?;
            if has_dwarp {
                let p_pos: Vec<i32> = (0..=p_star).map(|k| (lane.pos + k) as i32).collect();
                let p_lns = vec![lane.lane_id as i32; p_star + 1];
                pv_commits.push((r0, p_pos, p_lns));
                let b_pos: Vec<i32> = (0..b_cnt).map(|k| (dst_pos0 + k) as i32).collect();
                let b_lns = vec![lane.lane_id as i32; b_cnt];
                pv_commits.push((r0 + base_b, b_pos, b_lns));
            }
        } else if has_dwarp {
            let c_pos: Vec<i32> = (0..n_commit).map(|k| (lane.pos + k) as i32).collect();
            let c_lns = vec![lane.lane_id as i32; n_commit];
            pv_commits.push((r0, c_pos, c_lns));
        }

        lane.pos += n_commit;
        lane.anchor_tok = *emitted.last().unwrap();
        lane.step_idx += 1;

        pv_hist_bumps.push((lane.lane_id, emitted.clone()));
        if engine.kv.needs_seal(lane.lane_id, lane.pos) {
            pv_seal_kvs.push((lane.lane_id, lane.pos));
        }

        let done = emit_tokens(lane, tok, &emitted)
            || lane.pos + 18 >= engine.opts.max_seq_len
            || lane.req.cancelled.load(Ordering::Relaxed);
        if done {
            if engine.opts.suffix_draft && lane.gen_tokens >= 8 {
                let start_rec = lane.req.prompt_ids.len().saturating_sub(64);
                copy_rec.ids.add(&lane.all_toks[start_rec..]);
            }
            finished_indices.push(i);
            finished_lane_ids.push(lane.lane_id);
        }
    }

    if !pv_commits.is_empty() || !pv_hist_bumps.is_empty() || !pv_seal_kvs.is_empty() {
        if !streams.is_empty() {
            broadcast_tp_op(
                streams,
                &MiniCpm5TpOp::PostVerifyBatch {
                    commits: pv_commits.clone(),
                    hist_bumps: pv_hist_bumps.clone(),
                    seal_kvs: pv_seal_kvs.clone(),
                },
            )?;
        }
        if let Some(ref mut dw) = spec.dwarp {
            dw.commit_taps_multi(*engine.d_taps_bf16.device_ptr(), &pv_commits)?;
        }
        for (lid, toks) in &pv_hist_bumps {
            engine.hist_bump_lane(*lid, toks)?;
            if let Some(ref dw) = spec.dwarp {
                dw.hist_bump_lane(*lid, toks)?;
            }
        }
        for &(lid, seq_len) in &pv_seal_kvs {
            let _ = engine.kv.seal_pending(engine.kernels, lid, seq_len)?;
        }
    }

    for &idx in finished_indices.iter().rev() {
        active.remove(idx);
    }
    Ok(finished_lane_ids)
}

/// Stream emitted tokens to client; returns `true` when request is finished (EOS, max_tokens, stop string, cancel).
fn emit_tokens(lane: &mut ActiveLane, tok: &MiniCpm5Tokenizer, toks: &[u32]) -> bool {
    for &tid in toks {
        if lane.req.cancelled.load(Ordering::Relaxed) {
            return true;
        }
        if tok.is_stop(tid) {
            let tail = lane.parser.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() || !tail.tool_calls.is_empty() {
                let _ = lane.tx.send(MiniCpm5StreamEvent::Delta(tail));
            }
            let _ = lane.tx.send(MiniCpm5StreamEvent::Done {
                finish_reason: "stop".into(),
                prompt_tokens: lane.req.prompt_ids.len(),
                completion_tokens: lane.gen_tokens,
            });
            return true;
        }
        lane.gen_tokens += 1;
        lane.all_toks.push(tid);
        m::GEN_TOKS.fetch_add(1, Ordering::Relaxed);

        let piece = tok.decode_single_token(tid);
        lane.raw_generated.push_str(&piece);

        // Enforce optional `--think-budget`
        if lane.in_think {
            lane.think_tokens += 1;
            if piece.contains("</think>") {
                lane.in_think = false;
            } else if let Some(b) = lane.req.think_budget {
                if lane.think_tokens >= b {
                    let close = "\n</think>\n\n";
                    let delta = lane.parser.push(close);
                    let _ = lane.tx.send(MiniCpm5StreamEvent::Delta(delta));
                    lane.in_think = false;
                }
            }
        }

        if lane.req.is_chat {
            let delta = lane.parser.push(&piece);
            if !delta.reasoning.is_empty() || !delta.content.is_empty() || !delta.tool_calls.is_empty() {
                let _ = lane.tx.send(MiniCpm5StreamEvent::Delta(delta));
            }
        } else if !piece.is_empty() {
            let _ = lane.tx.send(MiniCpm5StreamEvent::RawText(piece));
        }

        // Stop string match
        for st in &lane.req.stop_strings {
            if !st.is_empty() && lane.raw_generated.ends_with(st) {
                let tail = lane.parser.finish();
                if !tail.reasoning.is_empty() || !tail.content.is_empty() || !tail.tool_calls.is_empty() {
                    let _ = lane.tx.send(MiniCpm5StreamEvent::Delta(tail));
                }
                let _ = lane.tx.send(MiniCpm5StreamEvent::Done {
                    finish_reason: "stop".into(),
                    prompt_tokens: lane.req.prompt_ids.len(),
                    completion_tokens: lane.gen_tokens,
                });
                return true;
            }
        }

        if lane.gen_tokens >= lane.req.max_tokens {
            let tail = lane.parser.finish();
            if !tail.reasoning.is_empty() || !tail.content.is_empty() || !tail.tool_calls.is_empty() {
                let _ = lane.tx.send(MiniCpm5StreamEvent::Delta(tail));
            }
            let _ = lane.tx.send(MiniCpm5StreamEvent::Done {
                finish_reason: "length".into(),
                prompt_tokens: lane.req.prompt_ids.len(),
                completion_tokens: lane.gen_tokens,
            });
            return true;
        }
    }
    false
}
