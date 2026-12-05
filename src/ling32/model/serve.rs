//! `GpuForward` — continuous-batching GPU worker bridging `ling32::serve::forward::Forward` to `GpuModel`:
//!   - TP=1..8 Velo-Fabric lockstep execution (broadcasting `Op` frames to peer nodes)
//!   - Multi-lane continuous batching (`1..=MAX_LANES`): non-blocking request admission, interleaved chunked
//!     prefill (`MAX_CHUNK = 1024`), and batched multi-lane decode (`forward_lanes_batched`) when `>= 2` lanes decode
//!   - Multi-entry LRU hybrid prefix cache (`PrefixCache`, BF16 or FP8 latent KV)
//!   - Single-lane speculative decode: Copy-Span Tier 2 (`COPYPF`, 64–256 tokens) -> Copy-Span Tier 1
//!     (`1..=31` tokens) -> Bundled Layer-42 MTP (`1..=4` tokens, greedy & exact sampled) -> CUDA-Graph M=1 decode
//!   - Per-request `SpecStats` + Prometheus `/metrics` counters for MTP, Copy-Span Tier 1, and Copy-Span Tier 2.

use super::prefix::PrefixCache;
use super::{GpuModel, Lane, Work, MAX_CHUNK, MAX_COPYPF, MAX_VERIFY};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::ling32::pack::Ling32Pack;
use crate::ling32::serve::forward::{End, Forward, Job, SpecStats};
use crate::ling32::serve::metrics as m;
use crate::ling32::tp::Op;
use crate::ling32::vision::tower::GpuLing32VisionTower;
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

static SEED_SEQ: AtomicU64 = AtomicU64::new(1);

enum WorkerMsg {
    Token(u32),
    Done(SpecStats),
    Err(anyhow::Error),
}

struct WorkItem {
    prompt: Vec<u32>,
    pos_3d: Vec<[i32; 3]>,
    mrope_delta: i32,
    vis_splices: Vec<(usize, Vec<u16>)>,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: u64,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<std::sync::Arc<crate::json_schema::SchemaMask>>,
    arrived: std::time::Instant,
    tx: mpsc::Sender<WorkerMsg>,
}

enum SlotPhase {
    Prefill { at: usize },
    Decode { tok: u32, copypf_armed: bool },
}

struct ActiveSlot {
    item: WorkItem,
    phase: SlotPhase,
    gen: usize,
    stats: SpecStats,
    copy_span: Option<CopySpan>,
    gen_toks: Vec<u32>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<crate::json_schema::SchemaTracker>,
}

fn flush_slot_copy_rec(slot: &mut ActiveSlot, copy_rec: Option<&mut crate::copy_record::CopyRecord>) {
    if let Some(rec) = copy_rec {
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.flush_record(rec);
        }
        rec.add_reply(&slot.item.prompt, &slot.gen_toks);
    }
}

fn build_ctx_tail(prompt: &[u32], gen_toks: &[u32], cur_tok: u32) -> Vec<u32> {
    let g_len = gen_toks.len();
    let p_keep = 32_768usize.saturating_sub(g_len).min(prompt.len());
    let p_start = prompt.len() - p_keep;
    let mut ctx_tail = Vec::with_capacity(p_keep + g_len + 1);
    ctx_tail.extend_from_slice(&prompt[p_start..]);
    ctx_tail.extend_from_slice(gen_toks);
    if ctx_tail.last().copied() != Some(cur_tok) {
        ctx_tail.push(cur_tok);
    }
    ctx_tail
}

pub struct GpuForward {
    tx: mpsc::Sender<WorkItem>,
    vision: Option<std::sync::Arc<std::sync::Mutex<GpuLing32VisionTower>>>,
    has_mtp: bool,
    alive: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

struct AliveGuard(std::sync::Arc<std::sync::atomic::AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl GpuForward {
    pub fn start(
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        mtp_depth: usize,
        copy_span_on: bool,
    ) -> Result<Self> {
        Self::start_with_kv(model_dir, lanes, max_seq_len, prefix_on, mtp_depth, copy_span_on, super::KvMode::Bf16)
    }

    pub fn start_with_kv(
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        mtp_depth: usize,
        copy_span_on: bool,
        kv_mode: super::KvMode,
    ) -> Result<Self> {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let mut model = GpuModel::load_rank(model_dir, &dev, None)?;
        model.kv_mode = kv_mode;
        Self::start_model(model, model_dir, lanes, max_seq_len, prefix_on, mtp_depth, copy_span_on)
    }

    pub fn start_model(
        model: GpuModel,
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        mtp_depth: usize,
        copy_span_on: bool,
    ) -> Result<Self> {
        Self::start_model_with_opts(model, model_dir, lanes, max_seq_len, prefix_on, mtp_depth, copy_span_on, true, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_model_with_opts(
        mut model: GpuModel,
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        mtp_depth: usize,
        copy_span_on: bool,
        suffix_drafter_on: bool,
        history_drafts_on: bool,
    ) -> Result<Self> {
        let pack = Ling32Pack::open(model_dir)?;
        let vision = if pack.has_vision() {
            match GpuLing32VisionTower::load(&model.dev, &pack) {
                Ok(t) => {
                    crate::boot_report::notice("ling32 vision: loaded 27-block qwen3_moe_vit + 2-layer linear_proj on GPU (multimodal ON)");
                    Some(std::sync::Arc::new(std::sync::Mutex::new(t)))
                }
                Err(e) => {
                    crate::boot_report::warn(&format!("ling32 vision load failed ({e:#}); continuing text-only"));
                    None
                }
            }
        } else {
            None
        };
        let has_mtp = model.w.mtp.is_some() && mtp_depth > 0;
        model.mtp_enabled = has_mtp;
        let copy_rec = if copy_span_on && history_drafts_on {
            let tok_bytes = std::fs::read(model_dir.join("tokenizer.json")).unwrap_or_default();
            let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, model.cfg.vocab_size as u32);
            Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
        } else {
            None
        };
        let n_lanes = lanes.max(1);
        crate::uma_mem::trim(&model.dev);
        let alive = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let alive_t = alive.clone();
        let (tx, rx) = mpsc::channel::<WorkItem>();
        std::thread::Builder::new()
            .name("ling32-gpu-worker".into())
            .spawn(move || {
                let _alive_guard = AliveGuard(alive_t);
                if let Err(e) = worker_loop(
                    &mut model, n_lanes, max_seq_len, prefix_on, mtp_depth,
                    copy_span_on, suffix_drafter_on, copy_rec, rx,
                ) {
                    crate::boot_report::error(&format!("ling32 worker died: {e:#}"));
                }
            })?;
        Ok(Self { tx, vision, has_mtp, alive })
    }
}

fn admit_to_lane(
    g: &mut GpuModel,
    lane_idx: usize,
    lane: &mut Lane,
    prefix_cache: &mut Option<PrefixCache>,
    copy_span_on: bool,
    copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    item: WorkItem,
) -> Result<ActiveSlot> {
    let cs_max_w = MAX_VERIFY - 1;
    let copy_span = if copy_span_on {
        Some(CopySpan::new(
            &item.prompt,
            CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N)
                .with_start_w(8)
                .with_yield_gate(cs_max_w),
        ))
    } else {
        None
    };
    if let Some(rec) = copy_rec {
        rec.add_prompt(&item.prompt);
    }

    let img_digest = super::prefix::hash_vis_splices(&item.vis_splices);
    let mut start_pos = 0usize;
    if let Some(pc) = prefix_cache.as_mut() {
        if let Some((slot, pos)) = pc.lookup(&item.prompt, img_digest) {
            if let Some(sn) = pc.get(slot) {
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::SnapRestore { lane: lane_idx, slot, pos })?;
                }
                g.snap_restore(lane, sn, pos)?;
                start_pos = pos;
                m::add(&m::PREFIX_HITS, 1);
            }
        }
    }
    if start_pos == 0 {
        lane.pos = 0;
        g.reset_lane(lane)?;
    }
    lane.mrope_delta = item.mrope_delta;

    let think_budget = item.think_budget.clone();
    let schema = item.schema.clone().map(crate::json_schema::SchemaTracker::new);
    Ok(ActiveSlot {
        item,
        phase: SlotPhase::Prefill { at: start_pos },
        gen: 0,
        stats: SpecStats::default(),
        copy_span,
        gen_toks: Vec::new(),
        think_budget,
        schema,
    })
}

#[allow(clippy::too_many_arguments)]
fn step_prefill(
    g: &mut GpuModel,
    ws: &mut Work,
    lane_idx: usize,
    lane: &mut Lane,
    slot: &mut ActiveSlot,
    prefix_cache: &mut Option<PrefixCache>,
    max_seq_len: usize,
    chunk_sz: usize,
    _mtp_depth: usize,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Prefill { at } = slot.phase else { return Ok(false) };
    let plen = slot.item.prompt.len();
    let exact_hit = at >= plen;
    if exact_hit {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::LogitsFromLastHidden { lane: lane_idx })?;
        }
        g.logits_from_last_hidden(ws, lane)?;
    } else {
        let end = (at + chunk_sz.clamp(1, MAX_CHUNK)).min(plen);
        let is_last = end == plen;
        let chunk_ids = slot.item.prompt[at..end].to_vec();
        let chunk_pos = slot.item.pos_3d[at..end].to_vec();
        let mut chunk_img = Vec::new();
        for (span_start, emb) in &slot.item.vis_splices {
            let n_vis = emb.len() / g.cfg.hidden_size;
            let span_end = span_start + n_vis;
            let ov_a = (*span_start).max(at);
            let ov_b = span_end.min(end);
            if ov_a < ov_b {
                let lo = (ov_a - span_start) * g.cfg.hidden_size;
                let hi = (ov_b - span_start) * g.cfg.hidden_size;
                chunk_img.push((ov_a - at, emb[lo..hi].to_vec()));
            }
        }
        let lazy_greedy = is_last && slot.item.temperature <= 1e-5 && slot.schema.is_none();
        // Pace multi-chunk prefill via half-chunk event + hybrid sleep-then-poll BEFORE broadcasting the next
        // chunk so `ling32-gpu-work` sleeps at ~1% CPU instead of overflowing the CUDA stream into driver spin,
        // while keeping the GPU 100% saturated back-to-back with zero inter-chunk bubble.
        g.wait_prefill_pace(ws)?;
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Forward {
                lane: lane_idx,
                p0: at,
                ids: chunk_ids.clone(),
                pos_3d: chunk_pos.clone(),
                img: chunk_img.clone(),
                need_logits: is_last,
                lazy_greedy,
            })?;
        }
        lane.pos = at;
        g.forward_tokens(ws, lane, &chunk_ids, &chunk_pos, &chunk_img, is_last, false, lazy_greedy)?;

        if !is_last {
            slot.phase = SlotPhase::Prefill { at: end };
            return Ok(false);
        }
    }

    // Last prefill chunk -> sample first token BEFORE saving prefix snapshot (zero TTFT tax!)
    if let Some(st) = slot.schema.as_ref() {
        if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&[st.allowed_bitset()], g.cfg.vocab_size) {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
            }
            g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
        }
    }
    if let Some(tp) = g.tp.as_mut() {
        tp.broadcast(&Op::Sample {
            temperature: slot.item.temperature,
            top_p: slot.item.top_p,
            min_p: slot.item.min_p,
            top_k: slot.item.top_k,
            seed: slot.item.seed,
            pos0: plen,
            prev_check: prev_tokens.clone(),
        })?;
    }
    let tok_raw = g.sample_last_row(ws, slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed, plen)?;
    // Record the raw sampled token for TP lockstep (`Op::Sample.prev_check`) BEFORE head-only
    // `think_budget::filter_tok` substitution; peer ranks receive the filtered token explicitly
    // in the next step's `Op::Decode` / `Op::VerifyAndCommit`.
    *prev_tokens = vec![tok_raw];
    let tok = crate::think_budget::filter_tok(&mut slot.think_budget, tok_raw);
    let schema_done = slot.schema.as_mut().map_or(false, |st| {
        !matches!(st.step(tok), crate::json_schema::SchemaStep::Continue)
    });
    slot.gen_toks.push(tok);
    if let Some(cs) = slot.copy_span.as_mut() {
        cs.commit(None, 0, &[tok]);
    }
    let client_gone = slot.item.tx.send(WorkerMsg::Token(tok)).is_err();

    // Save prompt prefix snapshot into cost-weighted VL-safe pool AFTER emitting first token (skip if exact hit)!
    if !exact_hit && plen < max_seq_len {
        let img_digest = super::prefix::hash_vis_splices(&slot.item.vis_splices);
        if let Some(pc) = prefix_cache.as_mut() {
            if let Some(cache_slot) = pc.pick_slot(&slot.item.prompt, img_digest) {
                let sn = pc.ensure_slot(cache_slot, &g.dev, lane)?;
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::SnapSave { lane: lane_idx, slot: cache_slot, pos: plen })?;
                }
                g.snap_save(lane, sn)?;
                sn.tokens = slot.item.prompt.clone();
                sn.img_digest = img_digest;
            }
        }
    }

    slot.gen += 1;
    if client_gone || schema_done || eos.contains(&tok) || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    slot.phase = SlotPhase::Decode {
        tok,
        copypf_armed: false,
    };
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn step_single_decode(
    g: &mut GpuModel,
    ws: &mut Work,
    lane_idx: usize,
    lane: &mut Lane,
    slot: &mut ActiveSlot,
    max_seq_len: usize,
    use_mtp: bool,
    mtp_depth: usize,
    suffix_drafter_on: bool,
    mut copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Decode { tok, copypf_armed } = &mut slot.phase else { return Ok(false) };
    let cur_tok = *tok;
    let p0 = lane.pos;
    if slot.gen >= slot.item.max_new || p0 + 1 >= max_seq_len {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    let rope_p = (p0 as i32) + lane.mrope_delta;
    let pos_3d = [rope_p, rope_p, rope_p];
    let rem_new = slot.item.max_new - slot.gen;
    let rem_ctx = max_seq_len.saturating_sub(p0 + 2);
    let spec_cap = if slot.schema.is_some() {
        0
    } else {
        crate::think_budget::clamp_drafts(rem_new.saturating_sub(1).min(rem_ctx), slot.think_budget.as_ref())
    };
    let cs_max_w = MAX_VERIFY - 1;

    let pen_active = crate::sampler::penalties_active(
        slot.item.repetition_penalty,
        slot.item.frequency_penalty,
        slot.item.presence_penalty,
    );
    // Priority 1: Copy-Span Tier 2 (`COPYPF`, 64..=256 verified rows) when armed on a sustained copy cursor
    let prop_max_w = if *copypf_armed && !pen_active && spec_cap >= 64 {
        (MAX_COPYPF - 1).min(spec_cap)
    } else {
        cs_max_w.min(spec_cap)
    };
    let cs_prop = if prop_max_w >= 1 {
        slot.copy_span.as_mut().and_then(|cs| cs.propose_with(prop_max_w, copy_rec.as_deref_mut()))
    } else {
        None
    };

    // Dispatch Copy-Span Tier 2 (`COPYPF`) if we have >= 63 drafted tokens (`v_ids.len() >= 64`)
    if let Some(prop) = &cs_prop {
        if !pen_active && prop.tokens.len() >= 63 && prop.tokens.len() < MAX_COPYPF {
            let mut v_ids = Vec::with_capacity(1 + prop.tokens.len());
            v_ids.push(cur_tok);
            v_ids.extend_from_slice(&prop.tokens);
            let m_len = v_ids.len();
            let v_pos: Vec<[i32; 3]> = (0..m_len)
                .map(|i| [rope_p + i as i32, rope_p + i as i32, rope_p + i as i32])
                .collect();
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::CopyPfVerify {
                    lane: lane_idx,
                    p0,
                    ids: v_ids.clone(),
                    pos_3d: v_pos.clone(),
                    temperature: slot.item.temperature,
                    top_p: slot.item.top_p,
                    min_p: slot.item.min_p,
                    top_k: slot.item.top_k,
                    seed: slot.item.seed,
                    pos0: p0 + 1,
                })?;
            }
            let verified = g.forward_copypf_verify(
                ws, lane, &v_ids, &v_pos,
                slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed, p0 + 1,
            )?;

            let mut accepted = 0usize;
            let mut bonus = cur_tok;
            let mut stop = false;
            let mut emitted = Vec::with_capacity(m_len);
            for (i, &t_out) in verified.iter().enumerate() {
                if i < prop.tokens.len() && t_out == prop.tokens[i] {
                    accepted += 1;
                    emitted.push(t_out);
                    if slot.item.tx.send(WorkerMsg::Token(t_out)).is_err() { stop = true; break; }
                    slot.gen += 1;
                    if eos.contains(&t_out) || slot.gen >= slot.item.max_new { stop = true; break; }
                } else {
                    bonus = t_out;
                    emitted.push(t_out);
                    if slot.item.tx.send(WorkerMsg::Token(t_out)).is_err() { stop = true; break; }
                    slot.gen += 1;
                    if eos.contains(&t_out) || slot.gen >= slot.item.max_new { stop = true; break; }
                    break;
                }
            }
            let drafted = prop.tokens.len();
            slot.stats.rounds += 1;
            slot.stats.drafted += drafted;
            slot.stats.accepted += accepted;
            m::add(&m::COPYPF_ROUNDS, 1);
            m::add(&m::COPYPF_DRAFTED, drafted as u64);
            m::add(&m::COPYPF_ACCEPTED, accepted as u64);
            *copypf_armed = accepted >= 63;
            for &t in &emitted { let _ = crate::think_budget::filter_tok(&mut slot.think_budget, t); }
            slot.gen_toks.extend_from_slice(&emitted);
            if let Some(cs) = slot.copy_span.as_mut() {
                cs.commit(cs_prop.as_ref(), accepted, &emitted);
            }

            let kept = accepted + 1;
            let full_chunks = kept / 64;
            let rem_start = full_chunks * 64;
            let last_pos_3d = v_pos[kept - 1];
            let (rem_ids, rem_pos) = if kept < m_len && rem_start < kept {
                (v_ids[rem_start..kept].to_vec(), v_pos[rem_start..kept].to_vec())
            } else {
                (Vec::new(), Vec::new())
            };
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::CopyPfCommit {
                    lane: lane_idx,
                    p0,
                    m: m_len,
                    accepted,
                    last_pos_3d,
                    rem_ids: rem_ids.clone(),
                    rem_pos_3d: rem_pos.clone(),
                })?;
            }
            g.commit_copypf_rollback(ws, lane, p0, m_len, accepted, last_pos_3d, &rem_ids, &rem_pos)?;
            *tok = bonus;
            if stop || lane.pos + 1 >= max_seq_len {
                let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
                return Ok(true);
            }
            return Ok(false);
        }
    }

    // Priority 2: Copy-Span Tier 1 (1..=31 tokens)
    // Priority 3: Bundled Layer-42 MTP NextN v2 (device-chained DDS 1..=8 tokens, 1-RPC `Op::MtpRound`)
    //   - Sampled rounds (`T > 0`, official Ling-3.2 default) & non-suffix greedy rounds execute
    //     Draft(DDS) -> Verify -> 1-RTT GPU Sample -> Calibrate -> Rollback/Commit in ONE `Op::MtpRound`!
    //   - Greedy rounds with `suffix_drafter_on` run `Op::MtpDraftDds` -> C5 Grace-CPU suffix extension
    //     -> fused `Op::VerifyAndCommit` (2 RPCs instead of 3, preserving C5 lossless suffix extension).
    if cs_prop.is_none()
        && !pen_active
        && use_mtp
        && mtp_depth > 0
        && spec_cap >= 1
        && !(suffix_drafter_on && slot.item.temperature <= 1e-5)
    {
        *copypf_armed = false;
        let max_steps = mtp_depth.min(spec_cap).min(super::MAX_MTP_STEPS);
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::MtpRound {
                lane: lane_idx,
                p0,
                anchor: cur_tok,
                max_steps,
                pos_3d,
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
                rem_new,
            })?;
        }
        let out = g.mtp_round_fused(
            ws, lane, p0, cur_tok, max_steps, pos_3d,
            slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed, rem_new,
        )?;
        let mut client_gone = false;
        for &t_out in &out.emitted {
            if slot.item.tx.send(WorkerMsg::Token(t_out)).is_err() {
                client_gone = true;
                break;
            }
            slot.gen += 1;
        }
        slot.stats.rounds += 1;
        slot.stats.drafted += out.drafted;
        slot.stats.accepted += out.accepted;
        m::add(&m::MTP_ROUNDS, 1);
        m::add(&m::MTP_DRAFTED, out.drafted as u64);
        m::add(&m::MTP_ACCEPTED, out.accepted as u64);
        for &t in &out.emitted { let _ = crate::think_budget::filter_tok(&mut slot.think_budget, t); }
        slot.gen_toks.extend_from_slice(&out.emitted);
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.commit(None, out.accepted, &out.emitted);
            cs.note_neural_round(out.emitted.len());
        }
        *tok = out.bonus;
        if client_gone || out.hit_stop || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
            let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
            return Ok(true);
        }
        return Ok(false);
    }

    let (drafts, is_neural, mtp_confs) = if let Some(prop) = &cs_prop {
        let cap = prop.tokens.len().min(cs_max_w).min(spec_cap);
        (prop.tokens[..cap].to_vec(), false, Vec::new())
    } else if use_mtp && mtp_depth > 0 && spec_cap >= 1 {
        *copypf_armed = false;
        let max_steps = mtp_depth.min(spec_cap).min(super::MAX_MTP_STEPS);
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::MtpDraftDds {
                lane: lane_idx,
                p0,
                anchor: cur_tok,
                max_steps,
                pos_3d,
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
            })?;
        }
        let (mut d, confs) = g.mtp_draft_dds(
            ws, lane, p0, cur_tok, max_steps, pos_3d,
            slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed,
        )?;
        // Wave 6 (C5): Free Grace-CPU suffix extension on MTP drafts inside ONE 16-row MMA tile (100% lossless via coupled Gumbel-Max!)
        if suffix_drafter_on && !d.is_empty() && d.len() < 15 {
            let max_ext = (15 - d.len())
                .min(spec_cap.saturating_sub(d.len()))
                .min(8);
            if max_ext > 0 {
                let ctx_tail = build_ctx_tail(&slot.item.prompt, &slot.gen_toks, cur_tok);
                let ext = crate::suffix_draft::extend_greedy_draft(&ctx_tail, &d, max_ext, copy_rec.as_deref());
                if !ext.is_empty() {
                    d.extend_from_slice(&ext);
                }
            }
        }
        (d, true, confs)
    } else if suffix_drafter_on && spec_cap >= 1 {
        // Wave 6 (C5): Standalone Grace-CPU suffix drafter (6-gram local + 8-gram CopyRecord) when MTP is off (lossless at both T == 0 and T > 0!)
        *copypf_armed = false;
        let max_ext = 8usize.min(spec_cap);
        let ctx_tail = build_ctx_tail(&slot.item.prompt, &slot.gen_toks, cur_tok);
        let q_start = ctx_tail.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
        let mut ext = crate::suffix_draft::extend_from_ctx(
            &ctx_tail,
            &ctx_tail[q_start..],
            crate::suffix_draft::DEFAULT_MIN_CTX_N,
            max_ext,
        );
        if ext.is_empty() {
            if let Some(rec) = copy_rec.as_deref() {
                let m = rec.ids.longest(&ctx_tail[q_start..]);
                if m.len >= crate::copy_record::KEY_LEN {
                    ext = rec.ids.copy(m.at, max_ext);
                }
            }
        }
        (ext, false, Vec::new())
    } else {
        *copypf_armed = false;
        (Vec::new(), false, Vec::new())
    };

    if !drafts.is_empty() {
        let mut v_ids = Vec::with_capacity(1 + drafts.len());
        v_ids.push(cur_tok);
        v_ids.extend_from_slice(&drafts);
        let v_pos: Vec<[i32; 3]> = (0..v_ids.len())
            .map(|i| [rope_p + i as i32, rope_p + i as i32, rope_p + i as i32])
            .collect();
        let pen = if pen_active {
            crate::sampler::build_sparse_penalties(&[(
                &slot.gen_toks,
                &v_ids,
                slot.item.repetition_penalty,
                slot.item.frequency_penalty,
                slot.item.presence_penalty,
            )])
        } else {
            None
        };
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::VerifyAndCommit {
                lane: lane_idx,
                p0,
                ids: v_ids.clone(),
                pos_3d: v_pos.clone(),
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
                pos0: p0 + 1,
                rem_new,
                mtp_confs: mtp_confs.clone(),
                pen: pen.clone(),
            })?;
        }
        let out = g.verify_and_commit(
            ws, lane, p0, &v_ids, &v_pos,
            slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed, p0 + 1, rem_new, &mtp_confs, pen.as_ref(),
        )?;

        let mut client_gone = false;
        for &t_out in &out.emitted {
            if slot.item.tx.send(WorkerMsg::Token(t_out)).is_err() {
                client_gone = true;
                break;
            }
            slot.gen += 1;
        }
        slot.stats.rounds += 1;
        slot.stats.drafted += out.drafted;
        slot.stats.accepted += out.accepted;
        if is_neural {
            m::add(&m::MTP_ROUNDS, 1);
            m::add(&m::MTP_DRAFTED, out.drafted as u64);
            m::add(&m::MTP_ACCEPTED, out.accepted as u64);
        } else {
            m::add(&m::COPYSPAN_ROUNDS, 1);
            m::add(&m::COPYSPAN_DRAFTED, out.drafted as u64);
            m::add(&m::COPYSPAN_ACCEPTED, out.accepted as u64);
            // Arm Copy-Span Tier 2 (`COPYPF`) once Tier 1 CopySpan fills a complete 31-token copy round!
            *copypf_armed = cs_prop.is_some() && out.accepted >= cs_max_w;
        }
        for &t in &out.emitted { let _ = crate::think_budget::filter_tok(&mut slot.think_budget, t); }
        slot.gen_toks.extend_from_slice(&out.emitted);
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.commit(cs_prop.as_ref(), out.accepted, &out.emitted);
            if is_neural {
                cs.note_neural_round(out.emitted.len());
            }
        }
        *tok = out.bonus;
        if client_gone || out.hit_stop || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
            let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
            return Ok(true);
        }
        Ok(false)
    } else {
        let pen = if pen_active {
            crate::sampler::build_sparse_penalties(&[(
                &slot.gen_toks,
                &[cur_tok],
                slot.item.repetition_penalty,
                slot.item.frequency_penalty,
                slot.item.presence_penalty,
            )])
        } else {
            None
        };
        let lazy_greedy = slot.item.temperature <= 1e-5 && pen.is_none() && slot.schema.is_none();
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Forward {
                lane: lane_idx,
                p0,
                ids: vec![cur_tok],
                pos_3d: vec![pos_3d],
                img: Vec::new(),
                need_logits: true,
                lazy_greedy,
            })?;
        }
        g.forward_tokens(ws, lane, &[cur_tok], &[pos_3d], &[], true, false, lazy_greedy)?;
        if let Some(sp) = pen {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ApplyPenalties(sp.clone()))?;
            }
            g.apply_penalties_sparse(ws, &sp)?;
        }
        if let Some(st) = slot.schema.as_ref() {
            if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&[st.allowed_bitset()], g.cfg.vocab_size) {
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
                }
                g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
            }
        }
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Sample {
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
                pos0: p0 + 1,
                prev_check: prev_tokens.clone(),
            })?;
        }
        let next_raw = g.sample_last_row(ws, slot.item.temperature, slot.item.top_p, slot.item.min_p, slot.item.top_k, slot.item.seed, p0 + 1)?;
        *prev_tokens = vec![next_raw];
        let next_tok = crate::think_budget::filter_tok(&mut slot.think_budget, next_raw);
        let schema_done = slot.schema.as_mut().map_or(false, |st| {
            !matches!(st.step(next_tok), crate::json_schema::SchemaStep::Continue)
        });
        slot.gen_toks.push(next_tok);
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.commit(None, 0, &[next_tok]);
        }
        let client_gone = slot.item.tx.send(WorkerMsg::Token(next_tok)).is_err();
        slot.gen += 1;
        *tok = next_tok;
        if client_gone || schema_done || eos.contains(&next_tok) || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
            let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
            return Ok(true);
        }
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    g: &mut GpuModel,
    n_lanes: usize,
    max_seq_len: usize,
    prefix_on: bool,
    mtp_depth: usize,
    copy_span_on: bool,
    suffix_drafter_on: bool,
    mut copy_rec: Option<crate::copy_record::CopyRecord>,
    rx: mpsc::Receiver<WorkItem>,
) -> Result<()> {
    // Pin GPU worker to Cluster 0 Cortex-X925 (core 5): fast launch latency, completely off hot Cluster 1
    // X925 (cores 15..19, zone0 thermal sensor) and off A725 RDMA proxies (cores 3, 4, 13, 14).
    let _ = crate::net::pin_thread(5);
    if g.tp.is_some() {
        crate::kv_vmm::note_tp_role();
    }
    let mut ws = g.new_work(max_seq_len)?;
    let mut lanes: Vec<Lane> = Vec::with_capacity(n_lanes);
    for _ in 0..n_lanes {
        lanes.push(g.new_lane(max_seq_len)?);
    }
    let mut slots: Vec<Option<ActiveSlot>> = (0..n_lanes).map(|_| None).collect();
    let mut pending: VecDeque<WorkItem> = VecDeque::new();
    let mut prefix_cache = if prefix_on { Some(PrefixCache::new(n_lanes.max(4))) } else { None };
    let eos = g.cfg.eos_token_ids.clone();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let use_mtp = g.w.mtp.is_some() && mtp_depth > 0;
    let mut closed = false;

    loop {
        // 1. Drain any newly arrived requests (non-blocking if any lane is active, blocking if completely idle)
        let any_active = slots.iter().any(Option::is_some) || !pending.is_empty();
        if !any_active {
            if closed {
                break;
            }
            match rx.recv() {
                Ok(item) => pending.push_back(item),
                Err(_) => break,
            }
        }
        while !closed {
            match rx.try_recv() {
                Ok(item) => pending.push_back(item),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => { closed = true; break; }
            }
        }
        crate::thermal::pace();
        if let Some(pc) = prefix_cache.as_mut().filter(|p| !p.is_empty()) {
            let deficit = crate::prefix_pool::uma_pressure_deficit_live();
            if deficit > 0 {
                let ev = pc.evict_for_pressure(deficit);
                if !ev.is_empty() {
                    if let Some(tp) = g.tp.as_mut() {
                        let _ = tp.broadcast(&Op::SnapEvict { slots: ev });
                    }
                    crate::uma_mem::trim(&g.dev);
                }
            }
        }

        // 2. Admit pending requests onto any free lanes (Wave 7 C42: Kelly-Stall priority vs FIFO)
        let sched_pol = crate::kelly_sched::sched_policy();
        let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
        let now = std::time::Instant::now();
        for lid in 0..n_lanes {
            if slots[lid].is_none() {
                if let Some(pick) = crate::kelly_sched::pick_admission_idx(
                    pending.len(),
                    sched_pol,
                    now,
                    |i| (pending[i].prompt.len(), pending[i].arrived),
                ) {
                    if let Some(item) = pending.remove(pick) {
                        match admit_to_lane(g, lid, &mut lanes[lid], &mut prefix_cache, copy_span_on, copy_rec.as_mut(), item) {
                            Ok(act) => slots[lid] = Some(act),
                            Err(e) => {
                                crate::boot_report::warn(&format!("ling32 lane {lid} admit failed: {e:#}"));
                            }
                        }
                    }
                }
            }
        }

        // 3. Advance one prefill chunk if any lane is prefilling (Wave 7 C42 Kelly-Stall lane pick + C32a Sarathi adaptive chunk)
        let n_dec_now = (0..n_lanes)
            .filter(|&i| matches!(&slots[i], Some(s) if matches!(s.phase, SlotPhase::Decode { .. })))
            .count();
        let pf_cands: Vec<(usize, usize, f64)> = (0..n_lanes)
            .filter_map(|i| match &slots[i] {
                Some(s) => match s.phase {
                    SlotPhase::Prefill { at } => Some((
                        i,
                        s.item.prompt.len().saturating_sub(at),
                        now.saturating_duration_since(s.item.arrived).as_secs_f64(),
                    )),
                    _ => None,
                },
                None => None,
            })
            .collect();
        let mut pf_elapsed_ms = 0.0f64;
        if let Some(lid) = crate::kelly_sched::pick_prefill_lane(&pf_cands, sched_pol) {
            // Solo prefill saturates full MAX_CHUNK (1024); when decode lanes are active, Auto tightens to
            // 512 (matching Inkling-2) and Sarathi tightens to 256 (128 at >=8 decoders).
            let chunk_sz = crate::kelly_sched::prefill_chunk_size(chunk_mode, MAX_CHUNK, MAX_CHUNK / 2, n_dec_now);
            let mut slot = slots[lid].take().unwrap();
            let t_pf = std::time::Instant::now();
            match step_prefill(g, &mut ws, lid, &mut lanes[lid], &mut slot, &mut prefix_cache, max_seq_len, chunk_sz, mtp_depth, &eos, &mut prev_tokens) {
                Ok(true) => flush_slot_copy_rec(&mut slot, copy_rec.as_mut()),
                Ok(false) => slots[lid] = Some(slot),
                Err(e) => { let _ = slot.item.tx.send(WorkerMsg::Err(e)); }
            }
            pf_elapsed_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        }

        // 4. Advance active decoding lanes.
        //    When a long-context prefill chunk (>= 150 ms) just ran concurrently, grant active decoders a
        //    time-bounded fairness burst (up to 6 rounds / <= pf_elapsed_ms) so concurrent long-prompt
        //    prefix-cache misses never starve live decode streams to 1-2 tok/s!
        let max_dec_rounds = if n_dec_now > 0 && pf_elapsed_ms >= 150.0 {
            (1 + (pf_elapsed_ms / 150.0) as usize).min(6)
        } else {
            1usize
        };
        let t_dec_burst = std::time::Instant::now();
        for dec_iter in 0..max_dec_rounds {
            if dec_iter > 0 {
                if t_dec_burst.elapsed().as_secs_f64() * 1000.0 >= pf_elapsed_ms {
                    break;
                }
                while !closed {
                    match rx.try_recv() {
                        Ok(item) => pending.push_back(item),
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => { closed = true; break; }
                    }
                }
            }
            let dec_lids: Vec<usize> = (0..n_lanes)
                .filter(|&i| matches!(&slots[i], Some(s) if matches!(s.phase, SlotPhase::Decode { .. })))
                .collect();
            if dec_lids.is_empty() {
                break;
            }

            let any_schema = dec_lids.iter().any(|&lid| slots[lid].as_ref().is_some_and(|s| s.schema.is_some()));
            if dec_lids.len() == 1 || any_schema {
                // Single decoding lane (or schema-constrained lane): step via full solo decode path
                for &lid in &dec_lids {
                    let mut slot = slots[lid].take().unwrap();
                    match step_single_decode(
                        g, &mut ws, lid, &mut lanes[lid], &mut slot, max_seq_len,
                        use_mtp, mtp_depth, suffix_drafter_on, copy_rec.as_mut(), &eos, &mut prev_tokens,
                    ) {
                        Ok(true) => flush_slot_copy_rec(&mut slot, copy_rec.as_mut()),
                        Ok(false) => slots[lid] = Some(slot),
                        Err(e) => { let _ = slot.item.tx.send(WorkerMsg::Err(e)); }
                    }
                }
            } else {
                // Multi-lane continuous batched decode: run ALL active decoding lanes in ONE batched 42-layer pass!
                let b = dec_lids.len();
                let mut p0s = Vec::with_capacity(b);
                let mut ids = Vec::with_capacity(b);
                let mut pos_3d = Vec::with_capacity(b);
                let mut temps = Vec::with_capacity(b);
                let mut top_ps = Vec::with_capacity(b);
                let mut min_ps = Vec::with_capacity(b);
                let mut top_ks = Vec::with_capacity(b);
                let mut seeds = Vec::with_capacity(b);
                let mut any_pen = false;
                for &lid in &dec_lids {
                    let s = slots[lid].as_ref().unwrap();
                    let SlotPhase::Decode { tok, .. } = s.phase else { unreachable!() };
                    let p0 = lanes[lid].pos;
                    let rp = (p0 as i32) + lanes[lid].mrope_delta;
                    p0s.push(p0);
                    ids.push(tok);
                    pos_3d.push([rp, rp, rp]);
                    temps.push(s.item.temperature);
                    top_ps.push(s.item.top_p);
                    min_ps.push(s.item.min_p);
                    top_ks.push(s.item.top_k);
                    seeds.push(s.item.seed);
                    if crate::sampler::penalties_active(s.item.repetition_penalty, s.item.frequency_penalty, s.item.presence_penalty) {
                        any_pen = true;
                    }
                }
                let batch_pen = if any_pen {
                    let single_toks: Vec<[u32; 1]> = ids.iter().map(|&t| [t]).collect();
                    let segs: Vec<(&[u32], &[u32], f32, f32, f32)> = dec_lids
                        .iter()
                        .enumerate()
                        .map(|(idx, &lid)| {
                            let s = slots[lid].as_ref().unwrap();
                            (s.gen_toks.as_slice(), &single_toks[idx][..], s.item.repetition_penalty, s.item.frequency_penalty, s.item.presence_penalty)
                        })
                        .collect();
                    crate::sampler::build_sparse_penalties(&segs)
                } else {
                    None
                };
                let shared_prefix = if g.hydragen_attn && dec_lids.len() >= 2 {
                    let first_s = slots[dec_lids[0]].as_ref().unwrap();
                    let first_delta = lanes[dec_lids[0]].mrope_delta;
                    if !first_s.item.vis_splices.is_empty() {
                        0
                    } else {
                        let mut common = first_s.item.prompt.len().min(lanes[dec_lids[0]].pos);
                        for &lid in &dec_lids[1..] {
                            let s = slots[lid].as_ref().unwrap();
                            if !s.item.vis_splices.is_empty() || lanes[lid].mrope_delta != first_delta {
                                common = 0;
                                break;
                            }
                            let cap = common.min(s.item.prompt.len()).min(lanes[lid].pos);
                            let mut k = 0usize;
                            while k < cap && first_s.item.prompt[k] == s.item.prompt[k] {
                                k += 1;
                            }
                            common = k;
                            if common < 256 {
                                break;
                            }
                        }
                        let aligned = common & !15;
                        if aligned >= 256 { aligned } else { 0 }
                    }
                } else {
                    0
                };
                let batch_res = (|| -> Result<Vec<u32>> {
                    if let Some(tp) = g.tp.as_mut() {
                        tp.broadcast(&Op::ForwardBatched {
                            lanes: dec_lids.clone(),
                            p0s: p0s.clone(),
                            ids: ids.clone(),
                            pos_3d: pos_3d.clone(),
                            temps: temps.clone(),
                            top_ps: top_ps.clone(),
                            min_ps: min_ps.clone(),
                            top_ks: top_ks.clone(),
                            seeds: seeds.clone(),
                            shared_prefix,
                            pen: batch_pen.clone(),
                        })?;
                    }
                    g.forward_lanes_batched_hydragen(
                        &mut ws, &mut lanes, &dec_lids, &ids, &pos_3d, &temps, &top_ps, &min_ps, &top_ks, &seeds, shared_prefix, batch_pen.as_ref(),
                    )
                })();
                match batch_res {
                    Ok(next_toks) => {
                        for (&lid, next_tok) in dec_lids.iter().zip(next_toks) {
                            let mut slot = slots[lid].take().unwrap();
                            let next_tok = crate::think_budget::filter_tok(&mut slot.think_budget, next_tok);
                            slot.gen_toks.push(next_tok);
                            if let Some(cs) = slot.copy_span.as_mut() {
                                cs.commit(None, 0, &[next_tok]);
                            }
                            let client_gone = slot.item.tx.send(WorkerMsg::Token(next_tok)).is_err();
                            slot.gen += 1;
                            if client_gone || eos.contains(&next_tok) || slot.gen >= slot.item.max_new || lanes[lid].pos + 1 >= max_seq_len {
                                flush_slot_copy_rec(&mut slot, copy_rec.as_mut());
                                let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
                            } else {
                                if let SlotPhase::Decode { tok, copypf_armed, .. } = &mut slot.phase {
                                    *tok = next_tok;
                                    *copypf_armed = false;
                                }
                                slots[lid] = Some(slot);
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for &lid in &dec_lids {
                            if let Some(slot) = slots[lid].take() {
                                let _ = slot.item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{msg}")));
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(tp) = g.tp.as_mut() {
        let _ = tp.broadcast(&Op::Shutdown);
    }
    Ok(())
}

impl Forward for GpuForward {
    fn name(&self) -> &'static str {
        if self.has_mtp { "ling32-gpu-mtp" } else { "ling32-gpu" }
    }
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
    fn vision(&self) -> bool {
        self.vision.is_some()
    }
    fn generate(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<End> {
        Ok(self.generate_stats(job, emit)?.0)
    }
    fn generate_stats(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)> {
        let mut vis_splices = Vec::new();
        let (pos_3d, mrope_delta) = if let (Some(vr), Some(tower_mu)) = (&job.vision, &self.vision) {
            let mut tower = tower_mu.lock().unwrap_or_else(|p| p.into_inner());
            for (img, &(span_start, _)) in vr.images.iter().zip(&vr.spans) {
                let emb = tower.encode(img)?;
                vis_splices.push((span_start, emb));
            }
            drop(tower);
            (vr.pos_3d.clone(), vr.mrope_delta)
        } else {
            let p: Vec<[i32; 3]> = (0..job.prompt.len()).map(|i| [i as i32, i as i32, i as i32]).collect();
            (p, 0)
        };

        let (tx, rx) = mpsc::channel();
        self.tx
            .send(WorkItem {
                prompt: job.prompt.to_vec(),
                pos_3d,
                mrope_delta,
                vis_splices,
                max_new: job.max_new,
                temperature: job.temperature,
                top_p: job.top_p,
                min_p: job.min_p,
                top_k: job.top_k,
                repetition_penalty: job.repetition_penalty,
                frequency_penalty: job.frequency_penalty,
                presence_penalty: job.presence_penalty,
                seed: job.seed.unwrap_or_else(|| {
                    let t = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(42u64, |d| d.as_nanos() as u64);
                    t ^ SEED_SEQ.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
                }),
                think_budget: job.think_budget.clone(),
                schema: job.schema.clone(),
                arrived: std::time::Instant::now(),
                tx,
            })
            .map_err(|_| anyhow::anyhow!("ling32 GPU worker channel closed"))?;

        let mut emitted = 0usize;
        let mut stats = SpecStats::default();
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::Token(id) => {
                    emitted += 1;
                    if !emit(id) {
                        return Ok((End::Stop, stats));
                    }
                }
                WorkerMsg::Done(st) => {
                    stats = st;
                    return Ok((if emitted >= job.max_new { End::Length } else { End::Stop }, stats));
                }
                WorkerMsg::Err(e) => return Err(e),
            }
        }
        Ok((End::Stop, stats))
    }
}
