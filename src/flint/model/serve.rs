//! `GpuForward` — continuous-batching GPU worker bridging `flint::serve::forward::Forward` to `GpuModel`:
//!   - `TP = 1, 2, 3, 4, 6, 8` Velo-Fabric lockstep execution (`Op` frames broadcast to peer nodes)
//!   - Multi-lane continuous batching (`1..=MAX_LANES`): Kelly-Stall / FIFO admission (`kelly_sched`),
//!     Sarathi chunked prefill (`MAX_CHUNK = 1024`), and CUDA-Graphed multi-lane batched decode
//!     (`forward_lanes_batched`, active at BOTH `T == 0` AND `T > 0`!)
//!   - Cost-weighted, UMA-pressure-aware multi-entry `PrefixCache` (ring-safe across 35 SWA + 14 Full layers)
//!   - Speculative decoding active at **BOTH `temperature == 0` AND `temperature > 0`** (exact lossless
//!     Leviathan rejection sampling + `mtp_reprobe::ReProbe` profitability guard!):
//!       1. Copy-Span Tier 2 (`copy_prefill` / `COPYPF`, up to `256` tokens)
//!       2. Copy-Span Tier 1 (`copy_span`, `1..=15` tokens)
//!       3. Suffix-Automaton + Cross-Request History Drafter (`suffix_draft` + `copy_record`, `1..=8` tokens)
//!   - Dynamic `<think>...</think>` control (`enable_thinking == false` masks `TOK_THINK_OPEN` on token 0;
//!     `think_budget::ThinkBudget` caps reasoning tokens cleanly; `FlintSchemaGuard` enforces `<think>`-aware
//!     JSON Schema FSM on BOTH single-token decode AND `M`-row speculative verify!).

use super::prefix::PrefixCache;
use super::{GpuModel, Lane, Work, MAX_CHUNK, MAX_COPYPF, MAX_VERIFY};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::flint::chat::{FlintSchemaGuard, TOK_THINK_OPEN};
use crate::flint::dflash2::{Df2Lane, Df2Work, FlintDFlash2};
use crate::flint::serve::forward::{End, Forward, Job, SpecStats};
use crate::flint::serve::metrics as m;
use crate::flint::tp::Op;
use anyhow::Result;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

static SEED_SEQ: AtomicU64 = AtomicU64::new(1);

enum WorkerMsg {
    Token(u32),
    Done(SpecStats),
    Err(anyhow::Error),
}

struct WorkItem {
    prompt: Vec<u32>,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: u64,
    enable_thinking: bool,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<crate::json_schema::SchemaMask>>,
    arrived: std::time::Instant,
    tx: mpsc::Sender<WorkerMsg>,
}

enum SlotPhase {
    Prefill { at: usize },
    Decode { tok: u32, copypf_rung: usize },
}

struct ActiveSlot {
    item: WorkItem,
    phase: SlotPhase,
    gen: usize,
    stats: SpecStats,
    copy_span: Option<CopySpan>,
    reprobe: crate::mtp_reprobe::ReProbe,
    spec_ema_ms: f64,
    spec_ema_tok: f64,
    spec_ema_n: usize,
    plain_ema_ms: f64,
    df2_acc_num: f64,
    df2_acc_den: f64,
    gen_toks: Vec<u32>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema_guard: Option<FlintSchemaGuard>,
}

/// MoE-bandwidth-aware DFlash2 verify-window selector (`cap in {3, 5, 7}`, `m = 1 + cap in {4, 6, 8}`):
///   - Uses the exact right-censored geometric MLE `\hat{\alpha} = \sum A / \sum (A + 1[A < w])`,
///     which satisfies `E[A] / E[A + 1[A < w]] == \alpha` identically for ALL `w >= 1` (zero window bias!).
///   - Maximizes `expected_yield(w) / rel_step_cost(w)` across discrete CUDA-Graph rungs `[3, 5, 7]`,
///     avoiding activating 15-18 extra 256-expert MoE tiles per layer when rolling acceptance is moderate
///     (plus hitting the 1-warp `flint_nv4_moe_*_w1` fast path at `m = 4`), while scaling seamlessly up to
///     full `w = 7` (`block = 8`) when acceptance rises — completely agnostic to `temperature`!
fn select_df2_cap(acc_num: f64, acc_den: f64, max_cap: usize, stock_bf12: bool) -> usize {
    let hi = max_cap.min(7);
    if hi <= 3 {
        return hi.max(1);
    }
    let alpha = if acc_den > 1e-6 {
        (acc_num / acc_den).clamp(0.05, 0.99)
    } else {
        0.72
    };
    let costs: [(usize, f64); 3] = if stock_bf12 {
        [(3, 1.85), (5, 2.25), (7, 2.65)]
    } else {
        [(3, 2.02), (5, 2.48), (7, 2.90)]
    };
    let mut best_w = 3usize.min(hi);
    let mut best_score = f64::NEG_INFINITY;
    for &(w_raw, cost) in &costs {
        let w = w_raw.min(hi);
        let yld = (1.0 - alpha.powi((w + 1) as i32)) / (1.0 - alpha);
        let score = yld / cost;
        if score > best_score {
            best_score = score;
            best_w = w;
        }
    }
    best_w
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

/// Build a 1-row bitset masking out `TOK_THINK_OPEN` (`150006`) when `enable_thinking == false` on token 0!
fn mask_no_think_word(vocab_size: usize) -> (Vec<u32>, Vec<i32>, usize) {
    let nw = crate::json_schema::vocab_words(vocab_size);
    let mut words = vec![0xFFFF_FFFFu32; nw];
    let wi = (TOK_THINK_OPEN as usize) >> 5;
    if wi < nw {
        words[wi] &= !(1u32 << (TOK_THINK_OPEN & 31));
    }
    (words, vec![1i32], nw)
}

pub struct GpuForward {
    tx: mpsc::Sender<WorkItem>,
    alive: Arc<std::sync::atomic::AtomicBool>,
}

struct AliveGuard(Arc<std::sync::atomic::AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl GpuForward {
    #[allow(clippy::too_many_arguments)]
    pub fn start_model_with_opts(
        mut model: GpuModel,
        df2: Option<FlintDFlash2>,
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        spec_on: bool,
        copy_span_on: bool,
        copy_prefill_on: bool,
        suffix_drafter_on: bool,
        history_drafts_on: bool,
    ) -> Result<Self> {
        crate::copy_prefill::set_max_rows(MAX_COPYPF);
        crate::copy_prefill::set_state(if copy_prefill_on && copy_span_on {
            crate::copy_prefill::State::On
        } else if copy_prefill_on {
            crate::copy_prefill::State::OffNoCopySpan
        } else {
            crate::copy_prefill::State::NotAsked
        });

        let copy_rec = if (copy_span_on || suffix_drafter_on) && history_drafts_on {
            let tok_bytes = std::fs::read(model_dir.join("tokenizer.json")).unwrap_or_default();
            let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, model.cfg.vocab_size as u32);
            Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
        } else {
            None
        };
        let n_lanes = lanes.max(1);
        crate::uma_mem::trim(&model.dev);
        let alive = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let alive_t = alive.clone();
        let (tx, rx) = mpsc::channel::<WorkItem>();
        std::thread::Builder::new()
            .name("flint-gpu-worker".into())
            .spawn(move || {
                let _alive_guard = AliveGuard(alive_t);
                if let Err(e) = worker_loop(
                    &mut model,
                    df2.as_ref(),
                    n_lanes,
                    max_seq_len,
                    prefix_on,
                    spec_on,
                    copy_span_on,
                    copy_prefill_on,
                    suffix_drafter_on,
                    copy_rec,
                    rx,
                ) {
                    crate::boot_report::error(&format!("flint worker died: {e:#}"));
                }
            })?;
        Ok(Self { tx, alive })
    }

    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
}

impl Forward for GpuForward {
    fn run(&self, job: Job, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)> {
        let seed = job.seed.unwrap_or_else(|| SEED_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let item = WorkItem {
            prompt: job.prompt,
            max_new: job.max_new.max(1),
            temperature: job.temperature,
            top_p: job.top_p,
            min_p: job.min_p,
            top_k: job.top_k,
            repetition_penalty: job.repetition_penalty,
            frequency_penalty: job.frequency_penalty,
            presence_penalty: job.presence_penalty,
            seed,
            enable_thinking: job.enable_thinking,
            think_budget: job.think_budget,
            schema: job.schema,
            arrived: std::time::Instant::now(),
            tx,
        };
        self.tx.send(item).map_err(|_| anyhow::anyhow!("flint GPU worker channel closed"))?;

        let eos = &job.eos;
        let mut count = 0usize;
        let mut stopped_by_cb = false;
        let mut hit_eos = false;
        let mut stats = SpecStats::default();
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::Token(t) => {
                    if eos.contains(&t) {
                        hit_eos = true;
                        break;
                    }
                    count += 1;
                    if !on_token(t) {
                        stopped_by_cb = true;
                        break;
                    }
                }
                WorkerMsg::Done(st) => {
                    stats = st;
                    break;
                }
                WorkerMsg::Err(e) => return Err(e),
            }
        }
        let end = if hit_eos || stopped_by_cb {
            End::Stop
        } else if count >= job.max_new {
            End::Length
        } else {
            End::Stop
        };
        Ok((end, stats))
    }

    fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_to_lane(
    g: &mut GpuModel,
    df2: Option<&FlintDFlash2>,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    prefix_cache: &mut Option<PrefixCache>,
    copy_span_on: bool,
    copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    reprobe_cfg: &crate::mtp_reprobe::ReProbeCfg,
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

    let mut df2_lane = df2_lane;
    let mut start_pos = 0usize;
    if let Some(pc) = prefix_cache.as_mut() {
        if let Some((slot, pos)) = pc.lookup(&item.prompt) {
            if let Some(sn) = pc.get(slot) {
                let df2_ready = df2.is_none() || sn.df2.is_some();
                if df2_ready {
                    if let Some(tp) = g.tp.as_mut() {
                        tp.broadcast(&Op::SnapRestore { lane: lane_idx, slot, pos })?;
                    }
                    g.snap_restore(lane, sn, pos)?;
                    if let (Some(d), Some(dl), Some(ds)) = (df2, df2_lane.as_deref_mut(), sn.df2.as_ref()) {
                        d.snap_restore(dl, ds, pos)?;
                    }
                    start_pos = pos;
                    m::add(&m::PREFIX_HITS, 1);
                }
            }
        }
    }
    if start_pos == 0 {
        lane.pos = 0;
        g.reset_lane(lane)?;
        if let Some(dl) = df2_lane {
            dl.pos = 0;
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2Reset { lane: lane_idx })?;
            }
        }
    }

    let think_budget = item.think_budget.clone();
    let schema_guard = item.schema.clone().map(|mask| {
        FlintSchemaGuard::new(mask, g.cfg.vocab_size, item.enable_thinking)
    });

    Ok(ActiveSlot {
        item,
        phase: SlotPhase::Prefill { at: start_pos },
        gen: 0,
        stats: SpecStats::default(),
        copy_span,
        reprobe: crate::mtp_reprobe::ReProbe::new(reprobe_cfg),
        spec_ema_ms: 0.0,
        spec_ema_tok: 0.0,
        spec_ema_n: 0,
        plain_ema_ms: 0.0,
        df2_acc_num: 0.0,
        df2_acc_den: 0.0,
        gen_toks: Vec::new(),
        think_budget,
        schema_guard,
    })
}

#[allow(clippy::too_many_arguments)]
fn step_prefill(
    g: &mut GpuModel,
    ws: &mut Work,
    df2: Option<&FlintDFlash2>,
    dfw: &mut Option<Df2Work>,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    slot: &mut ActiveSlot,
    prefix_cache: &mut Option<PrefixCache>,
    max_seq_len: usize,
    chunk_sz: usize,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Prefill { at } = slot.phase else { return Ok(false) };
    let mut df2_lane = df2_lane;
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
        let k = crate::flint::gpu::FlintKernels::global(&g.dev)?;
        crate::thermal::pace_pass(false, || k.sync())?;
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Forward {
                lane: lane_idx,
                p0: at,
                ids: chunk_ids.clone(),
                need_logits: is_last,
            })?;
        }
        lane.pos = at;
        g.forward_tokens(ws, lane, &chunk_ids, is_last, false)?;
        if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: chunk_ids.len(), p0: at })?;
            }
            d.commit_ctx(ws, dw, dl, chunk_ids.len(), at)?;
        }
        if !is_last {
            slot.phase = SlotPhase::Prefill { at: end };
            return Ok(false);
        }
    }

    // Apply token-0 schema mask (or `enable_thinking == false` `<think>` suppression)
    if let Some(sg) = slot.schema_guard.as_ref() {
        if let Some((words, flags, nw)) = sg.pack_single_row() {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
            }
            g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
        }
    } else if !slot.item.enable_thinking {
        let (words, flags, nw) = mask_no_think_word(g.cfg.vocab_size);
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
        }
        g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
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
    let tok_raw = g.sample_last_row(
        ws,
        slot.item.temperature,
        slot.item.top_p,
        slot.item.min_p,
        slot.item.top_k,
        slot.item.seed,
        plen,
    )?;
    *prev_tokens = vec![tok_raw];
    let tok = crate::think_budget::filter_tok(&mut slot.think_budget, tok_raw);
    let schema_done = slot.schema_guard.as_mut().map_or(false, |sg| sg.step(tok));
    slot.gen_toks.push(tok);
    if let Some(cs) = slot.copy_span.as_mut() {
        cs.commit(None, 0, &[tok]);
    }
    let client_gone = slot.item.tx.send(WorkerMsg::Token(tok)).is_err();

    // Save prompt prefix snapshot AFTER emitting first token (zero TTFT tax!)
    if !exact_hit && plen < max_seq_len {
        if let Some(pc) = prefix_cache.as_mut() {
            if let Some(cache_slot) = pc.pick_slot(&slot.item.prompt) {
                let sn = pc.ensure_slot(cache_slot, &g.dev, lane)?;
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::SnapSave { lane: lane_idx, slot: cache_slot, pos: plen })?;
                }
                g.snap_save(lane, sn)?;
                if let (Some(d), Some(dl)) = (df2, df2_lane.as_deref()) {
                    if sn.df2.is_none() {
                        sn.df2 = Some(d.new_snap()?);
                    }
                    d.snap_save(dl, sn.df2.as_mut().unwrap())?;
                }
                sn.tokens = slot.item.prompt.clone();
            }
        }
    }

    slot.gen += 1;
    if client_gone || schema_done || eos.contains(&tok) || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    slot.phase = SlotPhase::Decode { tok, copypf_rung: 0 };
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn step_single_decode(
    g: &mut GpuModel,
    ws: &mut Work,
    df2: Option<&FlintDFlash2>,
    dfw: &mut Option<Df2Work>,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    slot: &mut ActiveSlot,
    max_seq_len: usize,
    spec_on: bool,
    copy_prefill_on: bool,
    suffix_drafter_on: bool,
    reprobe_cfg: &crate::mtp_reprobe::ReProbeCfg,
    mut copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Decode { tok, copypf_rung } = &mut slot.phase else { return Ok(false) };
    let mut df2_lane = df2_lane;
    let cur_tok = *tok;
    let p0 = lane.pos;
    if slot.gen >= slot.item.max_new || p0 + 1 >= max_seq_len {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    let rem_new = slot.item.max_new - slot.gen;
    let rem_ctx = max_seq_len.saturating_sub(p0 + 2);
    let spec_allowed = spec_on
        && slot.reprobe.phase != crate::mtp_reprobe::Phase::Off
        && !slot.reprobe.confirm_pending;
    let spec_cap = if !spec_allowed {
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

    // 1. Copy-Span Tier 2 (`copy_prefill` / `COPYPF`, 16..=255 drafted tokens) — works at BOTH `T == 0` AND `T > 0`!
    if copy_prefill_on && slot.schema_guard.is_none() && spec_cap >= crate::copy_prefill::CPV_MIN_N {
        if let Some(cs) = slot.copy_span.as_mut() {
            let src_left = cs.cursor_left();
            if src_left >= crate::copy_prefill::CPV_MIN_N {
                let top_cap = crate::copy_prefill::schedule_top(MAX_COPYPF, MAX_COPYPF);
                let offer_n = crate::copy_prefill::offered_len(
                    *copypf_rung,
                    top_cap,
                    MAX_COPYPF,
                    src_left,
                    spec_cap,
                );
                if offer_n >= crate::copy_prefill::CPV_MIN_N {
                    if let Some(prop) = cs.propose_with(offer_n, copy_rec.as_deref_mut()) {
                        if prop.tokens.len() >= crate::copy_prefill::CPV_MIN_N {
                            let mut v_ids = Vec::with_capacity(1 + prop.tokens.len());
                            v_ids.push(cur_tok);
                            v_ids.extend_from_slice(&prop.tokens);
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
                                crate::copy_prefill::count_tp_lockstep();
                                tp.broadcast(&Op::CopyPfVerifyAndCommit {
                                    lane: lane_idx,
                                    p0,
                                    ids: v_ids.clone(),
                                    temperature: slot.item.temperature,
                                    top_p: slot.item.top_p,
                                    min_p: slot.item.min_p,
                                    top_k: slot.item.top_k,
                                    seed: slot.item.seed,
                                    pos0: p0 + 1,
                                    rem_new,
                                    pen: pen.clone(),
                                })?;
                            }
                            let out = g.copypf_verify_and_commit(
                                ws,
                                lane,
                                p0,
                                &v_ids,
                                slot.item.temperature,
                                slot.item.top_p,
                                slot.item.min_p,
                                slot.item.top_k,
                                slot.item.seed,
                                p0 + 1,
                                rem_new,
                                pen.as_ref(),
                            )?;
                            let kept_rows = lane.pos.saturating_sub(p0);
                            if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
                                if let Some(tp) = g.tp.as_mut() {
                                    tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: kept_rows, p0 })?;
                                }
                                d.commit_ctx(ws, dw, dl, kept_rows, p0)?;
                            }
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
                            m::add(&m::COPYPF_ROUNDS, 1);
                            m::add(&m::COPYPF_DRAFTED, out.drafted as u64);
                            m::add(&m::COPYPF_ACCEPTED, out.accepted as u64);
                            let full_hit = out.accepted == out.drafted;
                            *copypf_rung = crate::copy_prefill::next_rung(*copypf_rung, full_hit);
                            for &t in &out.emitted {
                                let _ = crate::think_budget::filter_tok(&mut slot.think_budget, t);
                            }
                            slot.gen_toks.extend_from_slice(&out.emitted);
                            if let Some(cs_mut) = slot.copy_span.as_mut() {
                                cs_mut.commit(Some(&prop), out.accepted, &out.emitted);
                            }
                            *tok = out.bonus;
                            if client_gone || out.hit_stop || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
                                let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
                                return Ok(true);
                            }
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }

    // 2. Speculative Drafting + VerifyAndCommit (`M = 2..=16`, CUDA-Graphed across BOTH `T == 0` AND `T > 0`!):
    //    - High-confidence `copy_span` (`>= 7` exact prompt tokens when DFlash2 attached, or `>= 1` otherwise)
    //    - **`incoai/Flint-DFlash2`** neural block-diffusion drafter (`7` drafted tokens + exact Real-Q `q(v)`!)
    //    - Fallback `suffix_draft` + `CopyRecord` when no neural drafter is loaded
    let t_round = std::time::Instant::now();
    let cs_prop = if spec_cap >= 1 {
        slot.copy_span.as_mut().and_then(|cs| cs.propose_with(cs_max_w.min(spec_cap), copy_rec.as_deref_mut()))
    } else {
        None
    };

    let mut used_df2 = false;
    let mut df2_captured = false;
    let mut df2_q_cands: Option<Vec<Vec<(u32, f32)>>> = None;

    let use_cs = match (&cs_prop, df2) {
        (Some(prop), Some(d)) => prop.tokens.len() >= (d.block - 1).min(spec_cap),
        (Some(_), None) => true,
        (None, _) => false,
    };

    let drafts: Vec<u32> = if use_cs {
        let prop = cs_prop.as_ref().unwrap();
        let cap = prop.tokens.len().min(cs_max_w).min(spec_cap);
        prop.tokens[..cap].to_vec()
    } else if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref()) {
        if spec_cap >= 1 {
            *copypf_rung = 0;
            let stock_bf12 = g.cfg.pack_format == crate::flint::config::PackFormat::StockBf16;
            let cap = select_df2_cap(
                slot.df2_acc_num,
                slot.df2_acc_den,
                spec_cap.min(d.block - 1),
                stock_bf12,
            );
            let eff_temp = if slot.item.top_k == 1 || slot.item.top_p <= 1e-5 {
                0.0
            } else {
                slot.item.temperature
            };
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2Draft {
                    lane: lane_idx,
                    anchor: cur_tok,
                    p0,
                    cap,
                    temperature: eff_temp,
                    top_p: slot.item.top_p,
                    seed: slot.item.seed,
                })?;
            }
            let dr = d.draft(g, ws, dw, dl, cur_tok, p0, cap, eff_temp, slot.item.top_p, slot.item.seed)?;
            used_df2 = true;
            df2_captured = dr.captured_graph;
            df2_q_cands = Some(dr.q_cands);
            dr.toks
        } else {
            Vec::new()
        }
    } else if suffix_drafter_on && spec_cap >= 1 {
        *copypf_rung = 0;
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
                let mt = rec.ids.longest(&ctx_tail[q_start..]);
                if mt.len >= crate::copy_record::KEY_LEN {
                    ext = rec.ids.copy(mt.at, max_ext);
                }
            }
        }
        ext
    } else {
        *copypf_rung = 0;
        Vec::new()
    };

    if !drafts.is_empty() {
        let mut v_ids = Vec::with_capacity(1 + drafts.len());
        v_ids.push(cur_tok);
        v_ids.extend_from_slice(&drafts);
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
        let schema_mask = slot
            .schema_guard
            .as_ref()
            .and_then(|sg| sg.pack_verify_rows(&drafts))
            .map(|(w, f, nw)| (w, nw, f));

        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::VerifyAndCommit {
                lane: lane_idx,
                p0,
                ids: v_ids.clone(),
                q_cands: df2_q_cands.clone(),
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
                pos0: p0 + 1,
                rem_new,
                pen: pen.clone(),
                schema_mask: schema_mask.clone(),
            })?;
        }
        let out = g.verify_and_commit(
            ws,
            lane,
            p0,
            &v_ids,
            df2_q_cands.as_deref(),
            slot.item.temperature,
            slot.item.top_p,
            slot.item.min_p,
            slot.item.top_k,
            slot.item.seed,
            p0 + 1,
            rem_new,
            pen.as_ref(),
            schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
        )?;
        let kept_rows = lane.pos.saturating_sub(p0);
        if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: kept_rows, p0 })?;
            }
            d.commit_ctx(ws, dw, dl, kept_rows, p0)?;
        }

        let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        let captured = df2_captured || out.captured_graph;
        let win = (1.0 / reprobe_cfg.ema_w.max(1e-6)).round() as usize;
        crate::mtp_reprobe::blend_cost_ema(
            &mut slot.spec_ema_ms,
            &mut slot.spec_ema_tok,
            &mut slot.spec_ema_n,
            round_ms,
            out.emitted.len().max(1) as f64,
            captured,
            win,
            reprobe_cfg.ema_w,
        );
        if slot.spec_ema_n > 0 {
            let cost = slot.spec_ema_ms / slot.spec_ema_tok.max(1e-6);
            match slot.reprobe.observe_round(cost, slot.plain_ema_ms, reprobe_cfg) {
                crate::mtp_reprobe::RoundVerdict::Off => {
                    slot.reprobe.went_off(0, false, reprobe_cfg);
                }
                crate::mtp_reprobe::RoundVerdict::ProbeFailed => {
                    slot.reprobe.went_off(0, true, reprobe_cfg);
                }
                crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => {
                    slot.reprobe.probe_ok(reprobe_cfg);
                }
                crate::mtp_reprobe::RoundVerdict::Continue
                | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
            }
        }

        let mut client_gone = false;
        let mut schema_done = false;
        let mut actual_emitted = 0usize;
        for &t_out in &out.emitted {
            let t_f = crate::think_budget::filter_tok(&mut slot.think_budget, t_out);
            if let Some(sg) = slot.schema_guard.as_mut() {
                if sg.step(t_f) {
                    schema_done = true;
                }
            }
            if slot.item.tx.send(WorkerMsg::Token(t_f)).is_err() {
                client_gone = true;
                break;
            }
            slot.gen += 1;
            actual_emitted += 1;
            if schema_done {
                break;
            }
        }
        slot.stats.rounds += 1;
        slot.stats.drafted += out.drafted;
        slot.stats.accepted += out.accepted;
        if used_df2 {
            let obs_num = out.accepted as f64;
            let obs_den = (out.accepted + usize::from(out.accepted < out.drafted)) as f64;
            if slot.df2_acc_den <= 1e-9 {
                slot.df2_acc_num = obs_num;
                slot.df2_acc_den = obs_den.max(1e-6);
            } else {
                slot.df2_acc_num = 0.75 * slot.df2_acc_num + 0.25 * obs_num;
                slot.df2_acc_den = 0.75 * slot.df2_acc_den + 0.25 * obs_den;
            }
            m::add(&m::DFLASH2_ROUNDS, 1);
            m::add(&m::DFLASH2_DRAFTED, out.drafted as u64);
            m::add(&m::DFLASH2_ACCEPTED, out.accepted as u64);
            m::add(&m::DFLASH2_EMITTED, actual_emitted.max(1) as u64);
            if !captured {
                crate::tel::note_step_ms(round_ms as f32);
            }
            crate::tel::publish_df2(
                m::DFLASH2_ROUNDS.load(Ordering::Relaxed),
                m::DFLASH2_DRAFTED.load(Ordering::Relaxed),
                m::DFLASH2_ACCEPTED.load(Ordering::Relaxed),
                m::DFLASH2_EMITTED.load(Ordering::Relaxed),
            );
        } else {
            m::add(&m::COPYSPAN_ROUNDS, 1);
            m::add(&m::COPYSPAN_DRAFTED, out.drafted as u64);
            m::add(&m::COPYSPAN_ACCEPTED, out.accepted as u64);
        }
        if use_cs && out.accepted >= cs_max_w {
            *copypf_rung = (*copypf_rung).max(1);
        } else if out.accepted < out.drafted {
            *copypf_rung = 0;
        }
        slot.gen_toks.extend_from_slice(&out.emitted);
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.commit(if use_cs { cs_prop.as_ref() } else { None }, out.accepted, &out.emitted);
        }
        *tok = out.bonus;
        if client_gone || schema_done || out.hit_stop || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
            let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
            return Ok(true);
        }
        return Ok(false);
    }

    // 3. CUDA-Graphed M=1 single-token decode (`T == 0` AND `T > 0`)
    let t_plain = std::time::Instant::now();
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
    if let Some(tp) = g.tp.as_mut() {
        tp.broadcast(&Op::Forward {
            lane: lane_idx,
            p0,
            ids: vec![cur_tok],
            need_logits: true,
        })?;
    }
    g.forward_tokens(ws, lane, &[cur_tok], true, false)?;
    if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: 1, p0 })?;
        }
        d.commit_ctx(ws, dw, dl, 1, p0)?;
    }
    if let Some(sp) = pen {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::ApplyPenalties(sp.clone()))?;
        }
        g.apply_penalties_sparse(ws, &sp)?;
    }
    if let Some(sg) = slot.schema_guard.as_ref() {
        if let Some((words, flags, nw)) = sg.pack_single_row() {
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
    let next_raw = g.sample_last_row(
        ws,
        slot.item.temperature,
        slot.item.top_p,
        slot.item.min_p,
        slot.item.top_k,
        slot.item.seed,
        p0 + 1,
    )?;
    *prev_tokens = vec![next_raw];
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1000.0;
    slot.plain_ema_ms = if slot.plain_ema_ms <= 0.0 {
        plain_ms
    } else {
        0.875 * slot.plain_ema_ms + 0.125 * plain_ms
    };
    if slot.reprobe.confirm_pending {
        slot.reprobe.confirm_sample(plain_ms);
        if slot.spec_ema_n > 0 {
            let cost = slot.spec_ema_ms / slot.spec_ema_tok.max(1e-6);
            if matches!(
                slot.reprobe.observe_round(cost, slot.plain_ema_ms, reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::Off
            ) {
                slot.reprobe.went_off(0, false, reprobe_cfg);
            }
        }
    } else if matches!(
        slot.reprobe.observe_plain(plain_ms, reprobe_cfg),
        crate::mtp_reprobe::PlainVerdict::ProbeDue
    ) {
        slot.spec_ema_ms = 0.0;
        slot.spec_ema_tok = 0.0;
        slot.spec_ema_n = 0;
        slot.reprobe.armed_for_probe();
    }

    let next_tok = crate::think_budget::filter_tok(&mut slot.think_budget, next_raw);
    let schema_done = slot.schema_guard.as_mut().map_or(false, |sg| sg.step(next_tok));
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

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    g: &mut GpuModel,
    df2: Option<&FlintDFlash2>,
    n_lanes: usize,
    max_seq_len: usize,
    prefix_on: bool,
    spec_on: bool,
    copy_span_on: bool,
    copy_prefill_on: bool,
    suffix_drafter_on: bool,
    mut copy_rec: Option<crate::copy_record::CopyRecord>,
    rx: mpsc::Receiver<WorkItem>,
) -> Result<()> {
    let _ = crate::net::pin_thread(5);
    if g.tp.is_some() {
        crate::kv_vmm::note_tp_role();
    }
    let mut ws = g.new_work(max_seq_len)?;
    let mut lanes = g.new_lanes(n_lanes, max_seq_len)?;
    let mut dfw = df2.map(|d| d.new_work(g)).transpose()?;
    let mut df2_lanes = df2.map(|d| d.new_lanes(n_lanes)).transpose()?;
    let mut slots: Vec<Option<ActiveSlot>> = (0..n_lanes).map(|_| None).collect();
    let mut pending: VecDeque<WorkItem> = VecDeque::new();
    let mut prefix_cache = if prefix_on { Some(PrefixCache::new(n_lanes.max(4))) } else { None };
    let reprobe_cfg = crate::mtp_reprobe::ReProbeCfg::default();
    let eos = g.cfg.eos_token_ids.clone();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let mut closed = false;

    loop {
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

        // Evict LRU prefix-cache entries under UMA pressure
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

        // Admit queued requests onto free lanes via `kelly_sched`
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
                        match admit_to_lane(
                            g,
                            df2,
                            lid,
                            &mut lanes[lid],
                            df2_lanes.as_mut().map(|v| &mut v[lid]),
                            &mut prefix_cache,
                            copy_span_on,
                            copy_rec.as_mut(),
                            &reprobe_cfg,
                            item,
                        ) {
                            Ok(act) => slots[lid] = Some(act),
                            Err(e) => {
                                crate::boot_report::warn(&format!("flint lane {lid} admit failed: {e:#}"));
                            }
                        }
                    }
                }
            }
        }

        // Step 1 prefilling lane per scheduler tick (Sarathi chunk sizing when decode lanes are active)
        let decode_active = slots
            .iter()
            .filter(|s| matches!(s.as_ref().map(|x| &x.phase), Some(SlotPhase::Decode { .. })))
            .count();
        let chunk_sz = crate::kelly_sched::prefill_chunk_size(
            chunk_mode,
            MAX_CHUNK,
            MAX_CHUNK,
            decode_active,
        );

        for lid in 0..n_lanes {
            let is_pf = matches!(slots[lid].as_ref().map(|s| &s.phase), Some(SlotPhase::Prefill { .. }));
            if is_pf {
                let mut slot = slots[lid].take().unwrap();
                match step_prefill(
                    g,
                    &mut ws,
                    df2,
                    &mut dfw,
                    lid,
                    &mut lanes[lid],
                    df2_lanes.as_mut().map(|v| &mut v[lid]),
                    &mut slot,
                    &mut prefix_cache,
                    max_seq_len,
                    chunk_sz,
                    &eos,
                    &mut prev_tokens,
                ) {
                    Ok(true) => {
                        flush_slot_copy_rec(&mut slot, copy_rec.as_mut());
                    }
                    Ok(false) => {
                        slots[lid] = Some(slot);
                    }
                    Err(e) => {
                        let _ = slot.item.tx.send(WorkerMsg::Err(e));
                    }
                }
                break;
            }
        }

        // Collect all decode lanes
        let dec_lids: Vec<usize> = (0..n_lanes)
            .filter(|&lid| matches!(slots[lid].as_ref().map(|s| &s.phase), Some(SlotPhase::Decode { .. })))
            .collect();

        if dec_lids.len() == 1 {
            let lid = dec_lids[0];
            let mut slot = slots[lid].take().unwrap();
            match step_single_decode(
                g,
                &mut ws,
                df2,
                &mut dfw,
                lid,
                &mut lanes[lid],
                df2_lanes.as_mut().map(|v| &mut v[lid]),
                &mut slot,
                max_seq_len,
                spec_on,
                copy_prefill_on,
                suffix_drafter_on,
                &reprobe_cfg,
                copy_rec.as_mut(),
                &eos,
                &mut prev_tokens,
            ) {
                Ok(true) => {
                    flush_slot_copy_rec(&mut slot, copy_rec.as_mut());
                }
                Ok(false) => {
                    slots[lid] = Some(slot);
                }
                Err(e) => {
                    let _ = slot.item.tx.send(WorkerMsg::Err(e));
                }
            }
        } else if dec_lids.len() >= 2 {
            // CUDA-Graphed multi-lane batched decode (`B = 2..=MAX_VERIFY`) across BOTH `T == 0` AND `T > 0`!
            let b = dec_lids.len().min(MAX_VERIFY);
            let batch_lids = &dec_lids[..b];
            let mut p0s = Vec::with_capacity(b);
            let mut ids = Vec::with_capacity(b);
            let mut temps = Vec::with_capacity(b);
            let mut top_ps = Vec::with_capacity(b);
            let mut min_ps = Vec::with_capacity(b);
            let mut top_ks = Vec::with_capacity(b);
            let mut seeds = Vec::with_capacity(b);
            let mut pen_specs: Vec<(&[u32], [u32; 1], f32, f32, f32)> = Vec::with_capacity(b);
            let mut row_bitsets = Vec::with_capacity(b);

            for &lid in batch_lids {
                let s = slots[lid].as_ref().unwrap();
                let SlotPhase::Decode { tok, .. } = s.phase else { unreachable!() };
                p0s.push(lanes[lid].pos);
                ids.push(tok);
                temps.push(s.item.temperature);
                top_ps.push(s.item.top_p);
                min_ps.push(s.item.min_p);
                top_ks.push(s.item.top_k);
                seeds.push(s.item.seed);
                pen_specs.push((
                    &s.gen_toks,
                    [tok],
                    s.item.repetition_penalty,
                    s.item.frequency_penalty,
                    s.item.presence_penalty,
                ));
                row_bitsets.push(s.schema_guard.as_ref().and_then(|sg| sg.current_bitset()));
            }
            let pen_refs: Vec<(&[u32], &[u32], f32, f32, f32)> = pen_specs
                .iter()
                .map(|(gt, tk, rp, fp, pp)| (*gt, tk.as_slice(), *rp, *fp, *pp))
                .collect();
            let pen = crate::sampler::build_sparse_penalties(&pen_refs);
            let schema_mask = crate::json_schema::pack_row_bitsets(&row_bitsets, g.cfg.vocab_size)
                .map(|(w, f, nw)| (w, nw, f));

            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ForwardBatched {
                    lanes: batch_lids.to_vec(),
                    p0s: p0s.clone(),
                    ids: ids.clone(),
                    temps: temps.clone(),
                    top_ps: top_ps.clone(),
                    min_ps: min_ps.clone(),
                    top_ks: top_ks.clone(),
                    seeds: seeds.clone(),
                    pen: pen.clone(),
                    schema_mask: schema_mask.clone(),
                })?;
            }
            let next_toks = g.forward_lanes_batched(
                &mut ws,
                &mut lanes,
                batch_lids,
                &ids,
                &temps,
                &top_ps,
                &min_ps,
                &top_ks,
                &seeds,
                pen.as_ref(),
                schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
            )?;
            if let (Some(d), Some(dw), Some(dls)) = (df2, dfw.as_mut(), df2_lanes.as_mut()) {
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::Df2CommitCtxBatched {
                        lanes: batch_lids.to_vec(),
                        p0s: p0s.clone(),
                    })?;
                }
                let tap_stride = (d.geom.tap_concat_dim() * 2) as u64;
                let base = crate::flint::gpu::dp(&ws.df2_taps);
                for (r, (&lid, &p0)) in batch_lids.iter().zip(&p0s).enumerate() {
                    d.commit_ctx_from_ptr(dw, &mut dls[lid], base + (r as u64) * tap_stride, 1, p0)?;
                }
            }

            for (r, &lid) in batch_lids.iter().enumerate() {
                let mut s = slots[lid].take().unwrap();
                let next_tok = crate::think_budget::filter_tok(&mut s.think_budget, next_toks[r]);
                let schema_done = s.schema_guard.as_mut().map_or(false, |sg| sg.step(next_tok));
                s.gen_toks.push(next_tok);
                if let Some(cs) = s.copy_span.as_mut() {
                    cs.commit(None, 0, &[next_tok]);
                }
                let client_gone = s.item.tx.send(WorkerMsg::Token(next_tok)).is_err();
                s.gen += 1;
                if let SlotPhase::Decode { tok, .. } = &mut s.phase {
                    *tok = next_tok;
                }
                if client_gone || schema_done || eos.contains(&next_tok) || s.gen >= s.item.max_new || lanes[lid].pos + 1 >= max_seq_len {
                    let _ = s.item.tx.send(WorkerMsg::Done(s.stats));
                    flush_slot_copy_rec(&mut s, copy_rec.as_mut());
                } else {
                    slots[lid] = Some(s);
                }
            }
        }
    }

    if let Some(tp) = g.tp.as_mut() {
        let _ = tp.broadcast(&Op::Shutdown);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::select_df2_cap;

    #[test]
    fn df2_cap_selector_scales_with_survival_mle_across_nvfp4_and_bf12() {
        // Right-censored geometric identity: E[A] / E[A + 1[A < w]] == alpha for any w >= 1!
        for &alpha in &[0.45f64, 0.72, 0.88] {
            for &w in &[3usize, 5, 7] {
                let ea = alpha * (1.0 - alpha.powi(w as i32)) / (1.0 - alpha);
                let eden = ea + (1.0 - alpha.powi(w as i32));
                assert!(((ea / eden) - alpha).abs() < 1e-12);
            }
        }
        // Moderate & medium acceptance -> selects w=3 (`m=4`) to minimize routed MoE expert fan-out!
        assert_eq!(select_df2_cap(0.55, 1.0, 7, false), 3);
        assert_eq!(select_df2_cap(0.55, 1.0, 7, true), 3);
        assert_eq!(select_df2_cap(0.73, 1.0, 7, false), 3);
        assert_eq!(select_df2_cap(0.73, 1.0, 7, true), 3);
        // Strong acceptance -> scales up to w=5 (`m=6`) and full w=7 (`block=8`)!
        assert_eq!(select_df2_cap(0.83, 1.0, 7, false), 5);
        assert_eq!(select_df2_cap(0.90, 1.0, 7, false), 7);
        assert_eq!(select_df2_cap(0.90, 1.0, 7, true), 7);
        // Respects max_cap bound (`rem_new`)
        assert_eq!(select_df2_cap(0.90, 1.0, 2, false), 2);
    }
}
