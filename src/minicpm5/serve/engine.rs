//! `minicpm5::serve::engine` — Continuous-batching multi-lane serving engine (`max_lanes = 32`)
//! with first-class `temperature > 0` lossless Leviathan verification, Batched Multi-Lane `DWarp-v1`,
//! Carry-Over Draft Editing, prefix caching, think-budget enforcement, and SPMD lockstep TP!

use super::metrics as m;
use crate::minicpm5::chat::{MiniCpm5StreamParser, MiniCpm5Tokenizer, StreamDelta};
use crate::minicpm5::cpu::{
    build_target_probs, leviathan_verify_chain_lazy, mc5_u01, sample_from_sparse, SamplingParams,
};
use crate::minicpm5::model::dwarp::{DwarpLaneReq, MiniCpm5SpecController};
use crate::minicpm5::model::forward::{
    MiniCpm5BatchPenalties, MiniCpm5GpuEngine, MAX_DECODE_ROWS, PREFILL_CHUNK,
};
use crate::minicpm5::model::prefix::hash_tokens;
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
pub fn verify_safe_block_len(spec: &MiniCpm5SpecController, lane_id: usize, active_lanes: usize, opts: &crate::minicpm5::config::MiniCpm5Options) -> usize {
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
    let mut waiting: VecDeque<(MiniCpm5GenRequest, tmpsc::UnboundedSender<MiniCpm5StreamEvent>)> = VecDeque::new();
    let mut active: Vec<ActiveLane> = Vec::new();
    let mut free_lanes: VecDeque<usize> = (0..max_lanes).collect();
    let mut last_hb = Instant::now();

    loop {
        // 1. Drain incoming requests (blocking cleanly when completely idle!)
        if active.is_empty() && waiting.is_empty() {
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok(item) => {
                    m::REQS_QUEUED.fetch_sub(1, Ordering::Relaxed);
                    waiting.push_back(item);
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
        while let Ok(item) = rx.try_recv() {
            m::REQS_QUEUED.fetch_sub(1, Ordering::Relaxed);
            waiting.push_back(item);
        }

        // 2. Admit waiting requests into free lanes & run chunked prefill!
        while !waiting.is_empty() && !free_lanes.is_empty() {
            let (req, tx) = waiting.pop_front().unwrap();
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

            match admit_and_prefill(&mut engine, &mut spec, &mut streams, &tok, lane_id, req, tx) {
                Ok(Some(lane)) => active.push(lane),
                Ok(None) => free_lanes.push_back(lane_id),
                Err(e) => {
                    free_lanes.push_back(lane_id);
                    crate::rprintln!("[minicpm5-worker] prefill error: {e:#}");
                }
            }
        }
        m::REQS_ACTIVE.store(active.len() as u64, Ordering::Relaxed);

        if active.is_empty() {
            continue;
        }

        // 3. Execute ONE batched speculative (or pure decode) step across ALL `active` lanes (`c = 1..32`)!
        let finished_lanes = step_active_batch(&mut engine, &mut spec, &mut streams, &tok, &mut active)?;
        for lid in finished_lanes {
            free_lanes.push_front(lid);
        }
        m::REQS_ACTIVE.store(active.len() as u64, Ordering::Relaxed);
    }
    Ok(())
}

fn admit_and_prefill(
    engine: &mut MiniCpm5GpuEngine,
    spec: &mut MiniCpm5SpecController,
    streams: &mut [TcpStream],
    tok: &MiniCpm5Tokenizer,
    lane_id: usize,
    req: MiniCpm5GenRequest,
    tx: tmpsc::UnboundedSender<MiniCpm5StreamEvent>,
) -> Result<Option<ActiveLane>> {
    // Reset lane KV + GPU penalty histogram + DWarp ring in lockstep
    broadcast_tp_op(streams, &MiniCpm5TpOp::LaneReset { lane_id, prompt_toks: req.prompt_ids.clone() })?;
    engine.kv.reset_lane(engine.kernels, lane_id)?;
    engine.hist_reset_lane(lane_id, &req.prompt_ids)?;
    spec.reset_lane(lane_id)?;

    let n_prompt = req.prompt_ids.len();
    let capture_taps = spec.has_dwarp();
    let mut start_pos = 0usize;

    // Check UMA prefix cache on full prompt minus last token (only when DWarp isn't active, since DWarp needs 5-layer ctx taps!)
    if engine.opts.prefix_cache && !capture_taps && n_prompt >= 64 {
        let pfx_len = (n_prompt - 1) & !15;
        if pfx_len >= 64 {
            let key = hash_tokens(&req.prompt_ids[..pfx_len]);
            if engine.prefix_cache.contains(key) {
                broadcast_tp_op(streams, &MiniCpm5TpOp::PrefixRestore { lane_id, key })?;
                if let Some(restored) = engine.prefix_cache.restore_lane(engine.kernels, &mut engine.kv, lane_id, key)? {
                    start_pos = restored.min(n_prompt - 1);
                    m::PREFIX_HITS.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                m::PREFIX_MISSES.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let mut last_logits = Vec::new();
    while start_pos < n_prompt {
        let end = (start_pos + PREFILL_CHUNK).min(n_prompt);
        let is_last = end == n_prompt;
        let chunk_i32: Vec<i32> = req.prompt_ids[start_pos..end].iter().map(|&x| x as i32).collect();
        broadcast_tp_op(
            streams,
            &MiniCpm5TpOp::PrefillChunk {
                tokens: chunk_i32.clone(),
                start_pos,
                lane_id,
                capture_taps,
                want_last_logits: is_last,
                commit_dwarp: capture_taps,
            },
        )?;
        let lg = engine.prefill_chunk(&chunk_i32, start_pos, lane_id, capture_taps, is_last)?;
        if capture_taps {
            if let Some(ref mut dw) = spec.dwarp {
                let pos: Vec<i32> = (start_pos..end).map(|p| p as i32).collect();
                let lns = vec![lane_id as i32; end - start_pos];
                dw.commit_taps(*engine.d_taps_bf16.device_ptr(), &pos, &lns)?;
            }
        }
        if let Some(v) = lg {
            last_logits = v;
        }
        start_pos = end;
    }

    // Save prefix snapshot if eligible (`>= 64` tokens, excluding last token for clean reuse)
    if engine.opts.prefix_cache && n_prompt >= 64 {
        let pfx_len = (n_prompt - 1) & !15;
        if pfx_len >= 64 {
            let key = hash_tokens(&req.prompt_ids[..pfx_len]);
            if !engine.prefix_cache.contains(key) {
                broadcast_tp_op(streams, &MiniCpm5TpOp::PrefixSave { lane_id, key, seq_len: pfx_len })?;
                let _ = engine.prefix_cache.save_lane(engine.kernels, &engine.kv, lane_id, key, pfx_len)?;
            }
        }
    }

    // Sample first token (`T == 0` OR `T > 0` with full OpenAI params!)
    let probs = build_target_probs(&last_logits, &req.sampling);
    let first_tok = if req.sampling.is_greedy() {
        probs.first().map(|x| x.0).unwrap_or(0)
    } else {
        sample_from_sparse(&probs, mc5_u01(req.seed, 0) as f64)
    };

    let mut lane = ActiveLane {
        lane_id,
        parser: MiniCpm5StreamParser::new(req.prompt_started_in_think, format!("call_{}", req.req_id)),
        in_think: req.prompt_started_in_think,
        pos: n_prompt,
        anchor_tok: first_tok,
        gen_tokens: 0,
        think_tokens: 0,
        step_idx: 1,
        all_toks: req.prompt_ids.clone(),
        raw_generated: String::new(),
        req,
        tx,
    };

    if emit_tokens(&mut lane, tok, &[first_tok]) {
        return Ok(None);
    }
    broadcast_tp_op(streams, &MiniCpm5TpOp::HistBump { lane_id, toks: vec![first_tok] })?;
    engine.hist_bump_lane(lane_id, &[first_tok])?;
    Ok(Some(lane))
}

fn step_active_batch(
    engine: &mut MiniCpm5GpuEngine,
    spec: &mut MiniCpm5SpecController,
    streams: &mut [TcpStream],
    tok: &MiniCpm5Tokenizer,
    active: &mut Vec<ActiveLane>,
) -> Result<Vec<usize>> {
    let c = active.len();
    let has_dwarp = spec.has_dwarp();

    // 1. Batched Multi-Lane DWarp-v1 Draft (`c = 1..32` in ONE pass!)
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
            engine.model.embed_ptr(), &engine.xport, &engine.opts, &reqs,
        )?;
        for o in outs {
            lane_drafts.push(o.drafts);
            lane_confs.push(o.confs);
            lane_dists.push(o.sparse_dists);
        }
    } else {
        for _ in 0..c {
            lane_drafts.push(Vec::new());
            lane_confs.push(Vec::new());
            lane_dists.push(Vec::new());
        }
    }

    // 2. Pack all lanes' verify rows `[anchor, draft_0 .. draft_{B-1}]` (`total <= 64`)
    let mut v_toks = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_pos = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_lanes = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut v_inv_t = Vec::with_capacity(MAX_DECODE_ROWS);
    let mut row_ranges = Vec::with_capacity(c);
    let mut pen = MiniCpm5BatchPenalties::none(engine.opts.max_lanes);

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
        // Anchor row
        v_toks.push(lane.anchor_tok as i32);
        v_pos.push(lane.pos as i32);
        v_lanes.push(lane.lane_id as i32);
        v_inv_t.push(inv_t);
        // Draft rows
        for (k, &d) in lane_drafts[i].iter().enumerate() {
            v_toks.push(d as i32);
            v_pos.push((lane.pos + 1 + k) as i32);
            v_lanes.push(lane.lane_id as i32);
            v_inv_t.push(inv_t);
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
            tree_mask: None,
            kv_positions: None,
        },
    )?;
    let vp_rows = engine.decode_verify_vp_top_s(
        &v_toks, &v_pos, &v_lanes, has_dwarp, &v_inv_t, &pen, None, None,
    )?;

    // 4. Exact Lossless Leviathan Verification per lane (`T == 0` AND `T > 0`!)
    let mut finished_indices = Vec::new();
    let mut finished_lane_ids = Vec::new();
    let mut pv_commits: Vec<(usize, Vec<i32>, Vec<i32>)> = Vec::with_capacity(active.len());
    let mut pv_hist_bumps: Vec<(usize, Vec<u32>)> = Vec::with_capacity(active.len());
    let mut pv_seal_kvs: Vec<(usize, usize)> = Vec::new();

    for (i, lane) in active.iter_mut().enumerate() {
        let (r0, _r1) = row_ranges[i];
        let sampling = lane.req.sampling.clone();
        let (accepted, emitted) = leviathan_verify_chain_lazy(
            &lane_drafts[i],
            &lane_dists[i],
            sampling.is_greedy(),
            lane.req.seed ^ lane.step_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            |k| {
                let row_idx = r0 + k;
                if let Some(p) = vp_rows[row_idx].try_build_exact_probs(&sampling) {
                    Ok(p)
                } else {
                    // Rare exact lossless fallback: gather full vocab logits ONLY for active non-rejected rows!
                    m::FALLBACK_FULL_LOGITS.fetch_add(1, Ordering::Relaxed);
                    broadcast_tp_op(streams, &MiniCpm5TpOp::GatherFullLogits { row: row_idx })?;
                    let full_lg = engine.gather_full_logits_row(row_idx)?;
                    Ok(build_target_probs(&full_lg, &sampling))
                }
            },
        )?;

        if !lane_drafts[i].is_empty() {
            m::SPEC_ROUNDS.fetch_add(1, Ordering::Relaxed);
            m::SPEC_DRAFTED.fetch_add(lane_drafts[i].len() as u64, Ordering::Relaxed);
            m::SPEC_ACCEPTED.fetch_add(accepted as u64, Ordering::Relaxed);
            spec.record_outcome(lane.lane_id, &lane_drafts[i], &lane_confs[i], accepted);
        }

        // Queue accepted taps (`r0 .. r0 + accepted + 1`), hist bumps, and SealKV seals for ONE batched broadcast!
        let n_commit = accepted + 1;
        if has_dwarp {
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
