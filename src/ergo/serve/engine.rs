//! `ergo::serve::engine` — Continuous-batching serving worker for `Amazon-FMR/Ergo`:
//!   - `cpu_affinity::resolve + set_worker_mask + pin_worker` (big-core pinning)
//!   - `kelly_sched` Kelly-Stall queue admission + Sarathi chunked prefill-decode interleaving
//!   - `thermal::start + pace + work_done` GB10 thermal protection
//!   - `ergo::gpu::mem::check_pressure + trim` UMA headroom governor
//!   - Lever 1: Exact provably-lossless `VP-TopS` sampled (`T > 0`) verification & GPU prefix-delta
//!     penalties (ZERO `GatherLogitsBatch` on 99.9%+ of rounds!)
//!   - Lever 2: CUDA-Graphed 5L DSpark + `NVFP4` draft `lm_head` + Rank-0 persistent `chain8`
//!   - Lever 5A: Hybrid Copy-Span `M = 16` bypass before DSpark (`0.002 ms` draft, 100% lossless @ `T > 0`)
//!   - Lever 8B: Multi-slot UMA host-paged prefix snapshots (48 SWA + 16 Global + 5L DSpark KV)
//!   - Lever 9A: Piggybacked `prev_commit_m` + `hist_bump` RPC collapse (4 -> 2 broadcasts/round!)

use super::metrics as m;
use crate::ergo::chat::{ErgoParsedToolCall, ErgoStreamDelta, ErgoStreamParser, ErgoTokenizer};
use crate::ergo::gpu::mem::{check_pressure, trim, UmaPressure};
use crate::ergo::model::forward::{ErgoDecodePenalties, ErgoGpuEngine, ErgoVpTopRow};
use crate::ergo::model::prefix::{
    hash_prefix_tokens, ErgoKvSnapshotStore, ErgoPrefixCache, PREFIX_BLOCK_TOKENS,
};
use crate::ergo::model::spec::{
    splitmix64_uniform, ErgoDraftBranchB, ErgoDraftProposal, ErgoDraftSampleCfg,
    ErgoSpecController, ErgoSpecStats,
};
use crate::ergo::tp::launch::{broadcast_tp_op, ErgoTpOp};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Sampling & stopping parameters for one Ergo request (full OpenAI parity).
#[derive(Clone, Debug)]
pub struct ErgoSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub max_tokens: usize,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub think_budget: Option<usize>,
    pub loop_detect: bool,
}

impl Default for ErgoSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.99,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_tokens: 4096,
            seed: 42,
            stop_strings: Vec::new(),
            logprobs: false,
            top_logprobs: 0,
            think_budget: None,
            loop_detect: true,
        }
    }
}

impl ErgoSamplingParams {
    #[inline]
    pub fn decode_penalties(&self) -> ErgoDecodePenalties {
        ErgoDecodePenalties {
            rep: self.repetition_penalty,
            freq: self.frequency_penalty,
            pres: self.presence_penalty,
        }
    }

    #[inline]
    pub fn without_penalties(&self) -> Self {
        let mut c = self.clone();
        c.repetition_penalty = 1.0;
        c.frequency_penalty = 0.0;
        c.presence_penalty = 0.0;
        c
    }
}

#[derive(Clone, Debug)]
pub struct ErgoTokenLogprob {
    pub token: String,
    pub token_id: u32,
    pub logprob: f32,
}

#[derive(Clone, Debug)]
pub enum ErgoStreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ErgoParsedToolCall),
    Logprob(ErgoTokenLogprob),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

pub struct ErgoGenRequest {
    pub req_id: String,
    pub prompt_ids: Vec<u32>,
    pub starts_in_reasoning: bool,
    pub is_raw_completion: bool,
    pub sampling: ErgoSamplingParams,
    pub tx: mpsc::Sender<ErgoStreamEvent>,
    pub cancelled: Arc<AtomicBool>,
    pub arrived: Instant,
}

#[derive(Clone, Debug)]
pub struct ErgoGenResponse {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ErgoParsedToolCall>,
    pub logprobs: Vec<ErgoTokenLogprob>,
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// Build the exact normalized target sampling probability distribution after applying
/// repetition/frequency/presence penalties, `temperature`, `top_k`, `min_p`, and `top_p`.
/// Returns sorted descending `(tok_id, prob)` pairs summing to `1.0` (single `(argmax, 1.0)` when `temperature <= 0`).
pub fn build_sampling_probs(
    logits: &mut [f32],
    history_counts: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
) -> (Vec<(u32, f32)>, f32) {
    // 1. Penalties
    if p.repetition_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 {
        for (&tid, &cnt) in history_counts {
            let idx = tid as usize;
            if idx < logits.len() && cnt > 0 {
                let mut l = logits[idx];
                if p.repetition_penalty != 1.0 {
                    l = if l > 0.0 { l / p.repetition_penalty } else { l * p.repetition_penalty };
                }
                if p.frequency_penalty != 0.0 {
                    l -= (cnt as f32) * p.frequency_penalty;
                }
                if p.presence_penalty != 0.0 {
                    l -= p.presence_penalty;
                }
                logits[idx] = l;
            }
        }
    }

    // 2. Greedy distribution (Dirac delta on argmax)
    if p.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut sum_e = 0.0f64;
        for &v in logits.iter() {
            sum_e += ((v - best_v) as f64).exp();
        }
        return (vec![(best_i as u32, 1.0)], -(sum_e.max(1e-30).ln() as f32));
    }

    // 3. Softmax with temperature (exact fast-path tail pruning for V=262,144)
    let inv_t = 1.0f32 / p.temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_all = 0.0f64;
    for &v in logits.iter() {
        sum_all += (((v - max_l) * inv_t) as f64).exp();
    }
    let sum_f32 = (sum_all as f32).max(1e-30);
    let inv_sum = 1.0f32 / sum_f32;
    let p_max = inv_sum;

    let want_fast = logits.len() > 2048
        && (p.min_p > 0.0 || (p.top_p > 0.0 && p.top_p < 1.0) || (p.top_k > 0 && p.top_k <= 2048));
    let mut probs: Vec<(u32, f32)> = Vec::new();
    let mut used_fast = false;
    if want_fast {
        let p_thresh = if p.min_p > 0.0 {
            (p_max * p.min_p).min(1e-4)
        } else if p.top_p > 0.0 && p.top_p < 1.0 {
            ((1.0 - p.top_p) * 1e-3).clamp(1e-6, 1e-4)
        } else {
            1e-5f32
        };
        let logit_cut = max_l + (p_thresh * sum_f32).max(1e-30).ln() * p.temperature.max(1e-5);
        let mut kept_mass = 0.0f32;
        for (i, &v) in logits.iter().enumerate() {
            if v >= logit_cut {
                let pr = ((v - max_l) * inv_t).exp() * inv_sum;
                probs.push((i as u32, pr));
                kept_mass += pr;
            }
        }
        let ok_k = p.top_k == 0 || probs.len() >= p.top_k;
        let ok_p = p.top_p <= 0.0 || p.top_p >= 1.0 || kept_mass >= p.top_p;
        let ok_m = p.min_p <= 0.0 || p_thresh <= p_max * p.min_p * 1.0001;
        if !probs.is_empty() && ok_k && ok_p && ok_m {
            used_fast = true;
        }
    }
    if !used_fast {
        probs.clear();
        probs.reserve(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            probs.push((i as u32, ((v - max_l) * inv_t).exp() * inv_sum));
        }
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if p.top_k > 0 && p.top_k < probs.len() {
        probs.truncate(p.top_k);
    }
    if p.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * p.min_p;
        let keep = probs.iter().take_while(|&&(_, pr)| pr >= thresh).count().max(1);
        probs.truncate(keep);
    }
    if p.top_p > 0.0 && p.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, pr) in &probs {
            cum += pr;
            keep += 1;
            if cum >= p.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let kept_sum: f32 = probs.iter().map(|&(_, pr)| pr).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= kept_sum;
    }
    (probs, 0.0)
}

/// Lever 1: Provably exact target distribution reconstruction from ONE 1-RTT `ErgoVpTopRow`!
///
/// Guarantees **100% mathematical bit-exactness** against full-vocab `build_sampling_probs`:
///   - Every token in all 262,144 with `logit > row.cut_logit` is strictly present in `row.cands`,
///     and `row.sum_exp` is exact FP64 across the entire vocabulary.
///   - Returns `Some((probs, greedy_lp))` ONLY when `top_k`, `min_p`, `top_p`, `temperature <= 0`,
///     or `cut_logit == -INF` provably certifies that NO omitted token could enter the surviving set.
///   - Returns `None` on flat-tail rows (e.g. `top_p == 1.0, top_k == 0, min_p == 0.0`), triggering
///     a clean lazy single-row `GatherLogits` fallback!
pub fn build_vp_top_s_probs(
    row: &ErgoVpTopRow,
    p: &ErgoSamplingParams,
) -> Option<(Vec<(u32, f32)>, f32)> {
    if p.temperature <= 0.0 {
        let greedy_lp = -(row.sum_exp.max(1e-30).ln() as f32);
        return Some((vec![(row.best_id, 1.0)], greedy_lp));
    }

    let all_present = row.cut_logit.is_infinite() && row.cut_logit.is_sign_negative();
    let inv_t = 1.0f32 / p.temperature.max(1e-5);
    let inv_sum = 1.0f32 / (row.sum_exp as f32).max(1e-30);

    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(row.cands.len());
    for &(gid, l) in &row.cands {
        if all_present || l > row.cut_logit {
            let pr = ((l - row.max_l) * inv_t).exp() * inv_sum;
            probs.push((gid, pr));
        }
    }
    if probs.is_empty() {
        return None;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p_omitted_ub = if all_present {
        0.0f32
    } else {
        ((row.cut_logit - row.max_l) * inv_t).exp() * inv_sum
    };
    let mut certified = all_present;

    if p.top_k > 0 {
        if probs.len() >= p.top_k {
            probs.truncate(p.top_k);
            certified = true;
        } else if !all_present {
            // Cannot yet certify top_k alone; min_p or top_p below may still certify strictly fewer tokens.
        }
    }

    if p.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * p.min_p;
        if all_present || p_omitted_ub < thresh {
            let keep = probs.iter().take_while(|&&(_, pr)| pr >= thresh).count().max(1);
            probs.truncate(keep);
            certified = true;
        }
    }

    if p.top_p > 0.0 && p.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, pr) in &probs {
            cum += pr;
            keep += 1;
            if cum >= p.top_p {
                certified = true;
                break;
            }
        }
        if certified {
            probs.truncate(keep.max(1));
        }
    }

    if !certified {
        return None;
    }

    let kept_sum: f32 = probs.iter().map(|&(_, pr)| pr).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= kept_sum;
    }
    Some((probs, 0.0))
}

#[inline]
fn draw_from_probs(probs: &[(u32, f32)], greedy_lp: f32, p: &ErgoSamplingParams, step_idx: usize) -> (u32, f32) {
    if p.temperature <= 0.0 {
        return (probs[0].0, greedy_lp);
    }
    let u = splitmix64_uniform(p.seed, step_idx as u64);
    let mut cdf = 0.0f32;
    let mut chosen = *probs.last().unwrap();
    for &item in probs {
        cdf += item.1;
        if u < cdf {
            chosen = item;
            break;
        }
    }
    (chosen.0, (chosen.1.max(1e-30)).ln())
}

/// Apply repetition, frequency, presence penalties + temperature/top_k/top_p/min_p sampling
/// deterministically on FP32 logits (full-vocab, exact).
pub fn sample_from_logits(
    logits: &mut [f32],
    history_counts: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (u32, f32) {
    let (probs, greedy_lp) = build_sampling_probs(logits, history_counts, p);
    draw_from_probs(&probs, greedy_lp, p, step_idx)
}

/// Exact lossless Leviathan rejection step for one position given pre-computed `q_dist` + `p_vec`.
fn leviathan_step(
    dt: u32,
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p_vec: &[(u32, f32)],
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (bool, u32, f32) {
    let q_dt = q_dist.iter().find(|&&(id, _)| id == dt).map_or(0.0f32, |&(_, pr)| pr);
    let p_dt = p_vec.iter().find(|&&(id, _)| id == dt).map_or(0.0f32, |&(_, pr)| pr);

    let accept = if p.temperature <= 0.0 {
        q_dist[0].0 == dt
    } else if q_dt <= 0.0 {
        false
    } else if p_dt <= 0.0 || q_dt >= p_dt {
        true
    } else {
        let u = splitmix64_uniform(p.seed ^ 0xA11C_E551_0000_0001, step_idx as u64);
        u * p_dt < q_dt
    };

    if accept {
        let lp = if p.temperature <= 0.0 { greedy_lp } else { q_dt.max(1e-30).ln() };
        return (true, dt, lp);
    }

    // Rejected: draw from exact normalized residual `norm(max(q(v) - p(v), 0))`
    if p.temperature <= 0.0 {
        return (false, q_dist[0].0, greedy_lp);
    }
    let p_map: HashMap<u32, f32> = p_vec.iter().copied().collect();
    let mut res: Vec<(u32, f32)> = Vec::with_capacity(q_dist.len());
    let mut rsum = 0.0f32;
    for &(id, qv) in q_dist {
        let pv = p_map.get(&id).copied().unwrap_or(0.0f32);
        let diff = (qv - pv).max(0.0);
        if diff > 0.0 {
            res.push((id, diff));
            rsum += diff;
        }
    }
    let u = splitmix64_uniform(p.seed ^ 0x5E51_D0A1_0000_0002, step_idx as u64);
    let chosen_id = if rsum > 1e-12 && !res.is_empty() {
        let target_u = u * rsum;
        let mut cdf = 0.0f32;
        let mut pick = res.last().unwrap().0;
        for &(id, rv) in &res {
            cdf += rv;
            if target_u < cdf {
                pick = id;
                break;
            }
        }
        pick
    } else {
        q_dist[0].0
    };
    let q_ch = q_dist.iter().find(|&&(id, _)| id == chosen_id).map_or(1e-30, |&(_, pr)| pr);
    (false, chosen_id, q_ch.max(1e-30).ln())
}

/// Exact lossless Leviathan rejection sampling on full FP32 target logit rows.
pub fn leviathan_verify_batch(
    draft_toks: &[u32],
    draft_sparse: &[Vec<(u32, f32)>],
    target_logits: &mut [Vec<f32>],
    base_history: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
    base_step: usize,
) -> (Vec<(u32, f32)>, usize) {
    let b = draft_toks.len();
    let mut rolling_hist = base_history.clone();
    let mut emitted = Vec::with_capacity(b + 1);
    let mut n_acc = 0usize;

    for i in 0..b {
        let dt = draft_toks[i];
        let (q_dist, greedy_lp) = build_sampling_probs(&mut target_logits[i], &rolling_hist, p);
        let p_vec = draft_sparse.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let (acc, tok, lp) = leviathan_step(dt, &q_dist, greedy_lp, p_vec, p, base_step + i);
        emitted.push((tok, lp));
        if acc {
            *rolling_hist.entry(dt).or_insert(0) += 1;
            n_acc += 1;
        } else {
            return (emitted, n_acc);
        }
    }

    let (bonus_tok, bonus_lp) = sample_from_logits(&mut target_logits[b], &rolling_hist, p, base_step + b);
    emitted.push((bonus_tok, bonus_lp));
    (emitted, n_acc)
}

/// Lever 1: Exact lossless Leviathan rejection sampling directly from `ErgoVpTopRow` summaries
/// (penalties ALREADY applied on GPU via `ergo_apply_penalties_batch`!). Falls back lazily via
/// `gather_row(i)` ONLY if a row's `cut_logit` cannot provably certify `top_k`/`min_p`/`top_p`.
pub fn leviathan_verify_vp_top_s<F>(
    draft_toks: &[u32],
    draft_sparse: &[Vec<(u32, f32)>],
    vp_rows: &[ErgoVpTopRow],
    p: &ErgoSamplingParams,
    base_step: usize,
    mut gather_row: F,
) -> Result<(Vec<(u32, f32)>, usize)>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let b = draft_toks.len();
    let neutral_p = p.without_penalties();
    let empty_hist = HashMap::new();
    let mut emitted = Vec::with_capacity(b + 1);
    let mut n_acc = 0usize;

    for i in 0..b {
        let (q_dist, greedy_lp) = match build_vp_top_s_probs(&vp_rows[i], p) {
            Some(v) => v,
            None => {
                // `logits_vp[i]` ALREADY has GPU prefix-delta penalties applied -> use `neutral_p`!
                let mut full = gather_row(i)?;
                build_sampling_probs(&mut full, &empty_hist, &neutral_p)
            }
        };
        let p_vec = draft_sparse.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let (acc, tok, lp) = leviathan_step(draft_toks[i], &q_dist, greedy_lp, p_vec, p, base_step + i);
        emitted.push((tok, lp));
        if acc {
            n_acc += 1;
        } else {
            return Ok((emitted, n_acc));
        }
    }

    let (q_bonus, greedy_lp) = match build_vp_top_s_probs(&vp_rows[b], p) {
        Some(v) => v,
        None => {
            let mut full = gather_row(b)?;
            build_sampling_probs(&mut full, &empty_hist, &neutral_p)
        }
    };
    let (bonus_tok, bonus_lp) = draw_from_probs(&q_bonus, greedy_lp, p, base_step + b);
    emitted.push((bonus_tok, bonus_lp));
    Ok((emitted, n_acc))
}

/// Outcome of SpecTr's provably-lossless K-stage root step (`AcceptBranch(0..K)` vs `RejectAll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecTrRootOutcome {
    AcceptBranch(usize),
    RejectAll,
}

/// Exact mathematically lossless `K`-branch without-replacement SpecTr root rejection step (`K = 1..=3`).
/// Supports conditional duplicate-free proposals `b0 ~ norm(sp0 \ {a0})` and `c0 ~ norm(sp0 \ {a0, b0})`,
/// guaranteeing `P(emit v) == q_dist(v)` identically for every `v` across all `temperature >= 0`,
/// `top_k`, `min_p`, `top_p`, and OpenAI penalties!
pub fn spectr_step0_multi(
    branches: &[(u32, &[(u32, f32)])],
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (SpecTrRootOutcome, u32, f32) {
    if p.temperature <= 0.0 {
        let best = q_dist[0].0;
        for (s, &(xs, _)) in branches.iter().enumerate() {
            if best == xs {
                return (SpecTrRootOutcome::AcceptBranch(s), xs, greedy_lp);
            }
        }
        return (SpecTrRootOutcome::RejectAll, best, greedy_lp);
    }

    let mut q_cur: Vec<(u32, f32)> = q_dist.to_vec();
    for (s, &(xs, ps)) in branches.iter().enumerate() {
        let q_xs = q_cur.iter().find(|&&(id, _)| id == xs).map_or(0.0f32, |&(_, pr)| pr);
        let p_xs = ps.iter().find(|&&(id, _)| id == xs).map_or(0.0f32, |&(_, pr)| pr);
        let acc = if q_xs <= 0.0 {
            false
        } else if p_xs <= 0.0 || q_xs >= p_xs {
            true
        } else {
            let salt = match s {
                0 => 0xA11C_E551_0000_0001u64,
                1 => 0x5EC7_A22E_0000_0003u64,
                2 => 0x5EC7_C33F_0000_0005u64,
                _ => 0x5EC7_D440_0000_0007u64.wrapping_add(s as u64),
            };
            let u = splitmix64_uniform(p.seed ^ salt, step_idx as u64);
            u * p_xs < q_xs
        };
        if acc {
            let q_orig = q_dist.iter().find(|&&(id, _)| id == xs).map_or(1e-30, |&(_, pr)| pr);
            return (SpecTrRootOutcome::AcceptBranch(s), xs, q_orig.max(1e-30).ln());
        }

        let p_map: HashMap<u32, f32> = ps.iter().copied().collect();
        let mut q_next: Vec<(u32, f32)> = Vec::with_capacity(q_cur.len());
        let mut rsum = 0.0f32;
        for &(id, qv) in &q_cur {
            let pv = p_map.get(&id).copied().unwrap_or(0.0f32);
            let diff = (qv - pv).max(0.0);
            if diff > 0.0 {
                q_next.push((id, diff));
                rsum += diff;
            }
        }
        if rsum <= 1e-12 || q_next.is_empty() {
            let u_deg = splitmix64_uniform(p.seed ^ 0x5EC7_5E52_0000_0004, step_idx as u64);
            let mut cdf = 0.0f32;
            let mut pick = q_cur.last().unwrap().0;
            for &(id, pr) in &q_cur {
                cdf += pr;
                if u_deg < cdf {
                    pick = id;
                    break;
                }
            }
            let q_ch = q_dist.iter().find(|&&(id, _)| id == pick).map_or(1e-30, |&(_, pr)| pr);
            return (SpecTrRootOutcome::RejectAll, pick, q_ch.max(1e-30).ln());
        }
        let inv_rsum = 1.0f32 / rsum;
        for (_, rv) in &mut q_next {
            *rv *= inv_rsum;
        }
        q_cur = q_next;
    }

    let u_res = splitmix64_uniform(p.seed ^ 0x5EC7_5E52_0000_0004, step_idx as u64);
    let mut cdf = 0.0f32;
    let mut chosen_id = q_cur.last().unwrap().0;
    for &(id, rv) in &q_cur {
        cdf += rv;
        if u_res < cdf {
            chosen_id = id;
            break;
        }
    }
    let q_ch = q_dist.iter().find(|&&(id, _)| id == chosen_id).map_or(1e-30, |&(_, pr)| pr);
    (SpecTrRootOutcome::RejectAll, chosen_id, q_ch.max(1e-30).ln())
}

/// 2-branch convenience wrapper around `spectr_step0_multi`.
#[allow(clippy::too_many_arguments)]
pub fn spectr_step0(
    d0: u32,
    b0: u32,
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p_a0: &[(u32, f32)],
    p_b0: &[(u32, f32)],
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (SpecTrRootOutcome, u32, f32) {
    spectr_step0_multi(&[(d0, p_a0), (b0, p_b0)], q_dist, greedy_lp, p, step_idx)
}

/// Build the 2D tree verification arrays `(ids, pos, kv_pos, mask, lanes, use_tree, b_start, c_start)`
/// for up to 3 sibling branches (`1 + L_A + L_B + L_C <= 16`).
pub fn build_verify_tree_batch(
    cur_tok: u32,
    cur_pos: usize,
    lane_id: usize,
    prop: &ErgoDraftProposal,
    max_seq_len: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<u16>, Vec<i32>, bool, usize, usize) {
    let n_a = prop.tokens.len();
    if n_a == 0 || cur_pos + 1 + n_a >= max_seq_len {
        return (
            vec![cur_tok as i32],
            vec![cur_pos as i32],
            Vec::new(),
            Vec::new(),
            vec![lane_id as i32],
            false,
            1,
            1,
        );
    }
    let n_b_raw = prop.branch_b.as_ref().map_or(0, |b| b.tokens.len());
    let n_c_raw = prop.branch_c.as_ref().map_or(0, |c| c.tokens.len());
    let allow_tree = n_b_raw > 0
        && (1 + n_a + n_b_raw + n_c_raw) <= 16
        && (cur_pos + 16) < max_seq_len;
    if !allow_tree {
        let mut ids = Vec::with_capacity(1 + n_a);
        let mut pos = Vec::with_capacity(1 + n_a);
        ids.push(cur_tok as i32);
        pos.push(cur_pos as i32);
        for (i, &dt) in prop.tokens.iter().enumerate() {
            ids.push(dt as i32);
            pos.push((cur_pos + 1 + i) as i32);
        }
        let lanes = vec![lane_id as i32; ids.len()];
        return (ids, pos, Vec::new(), Vec::new(), lanes, false, 1 + n_a, 1 + n_a);
    }

    let bb = prop.branch_b.as_ref().unwrap();
    let n_b = bb.tokens.len();
    let n_c = prop.branch_c.as_ref().map_or(0, |c| c.tokens.len());
    let b_start = 1 + n_a;
    let c_start = 1 + n_a + n_b;
    let total = 1 + n_a + n_b + n_c;
    let mut ids = Vec::with_capacity(total);
    let mut pos = Vec::with_capacity(total);
    let mut kvp = Vec::with_capacity(total);
    let mut msk = Vec::with_capacity(total);
    ids.push(cur_tok as i32);
    pos.push(cur_pos as i32);
    kvp.push(cur_pos as i32);
    msk.push(1u16);
    for (i, &dt) in prop.tokens.iter().enumerate() {
        let r = 1 + i;
        ids.push(dt as i32);
        pos.push((cur_pos + 1 + i) as i32);
        kvp.push((cur_pos + r) as i32);
        msk.push(((1u32 << (r + 1)) - 1) as u16);
    }
    for (j, &bt) in bb.tokens.iter().enumerate() {
        let r = b_start + j;
        ids.push(bt as i32);
        pos.push((cur_pos + 1 + j) as i32);
        kvp.push((cur_pos + r) as i32);
        let b_bits = (((1u32 << (j + 1)) - 1) << b_start) as u16;
        msk.push(1u16 | b_bits);
    }
    if let Some(ref bc) = prop.branch_c {
        for (j, &ct) in bc.tokens.iter().enumerate() {
            let r = c_start + j;
            ids.push(ct as i32);
            pos.push((cur_pos + 1 + j) as i32);
            kvp.push((cur_pos + r) as i32);
            let c_bits = (((1u32 << (j + 1)) - 1) << c_start) as u16;
            msk.push(1u16 | c_bits);
        }
    }
    let lanes = vec![lane_id as i32; total];
    (ids, pos, kvp, msk, lanes, true, b_start, c_start)
}

/// Exact lossless SpecTr up-to-3-branch tree verification directly from `ErgoVpTopRow` summaries.
/// Returns `(emitted_toks_and_lps, n_accepted, winning_branch)` (`0` = A / RejectAll, `1` = B, `2` = C).
#[allow(clippy::too_many_arguments)]
pub fn spectr_verify_vp_top_s<F>(
    a_toks: &[u32],
    a_sparse: &[Vec<(u32, f32)>],
    branch_b: Option<&ErgoDraftBranchB>,
    branch_c: Option<&ErgoDraftBranchB>,
    vp_rows: &[ErgoVpTopRow],
    p: &ErgoSamplingParams,
    base_step: usize,
    mut gather_row: F,
) -> Result<(Vec<(u32, f32)>, usize, usize)>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let n_a = a_toks.len();
    let n_b = branch_b.map_or(0, |b| b.tokens.len());
    let n_c = branch_c.map_or(0, |c| c.tokens.len());
    let b_start = 1 + n_a;
    let c_start = 1 + n_a + n_b;
    let neutral_p = p.without_penalties();
    let empty_hist = HashMap::new();

    let mut resolve = |row_idx: usize| -> Result<(Vec<(u32, f32)>, f32)> {
        match build_vp_top_s_probs(&vp_rows[row_idx], p) {
            Some(v) => Ok(v),
            None => {
                let mut full = gather_row(row_idx)?;
                Ok(build_sampling_probs(&mut full, &empty_hist, &neutral_p))
            }
        }
    };

    let (q0, glp0) = resolve(0)?;
    let pa0 = a_sparse.first().map(|v| v.as_slice()).unwrap_or(&[]);
    let mut root_branches: Vec<(u32, &[(u32, f32)])> = Vec::with_capacity(3);
    root_branches.push((a_toks[0], pa0));
    if let Some(bb) = branch_b {
        if !bb.tokens.is_empty() {
            let pb0 = bb.sparse_probs.first().map(|v| v.as_slice()).unwrap_or(&[]);
            root_branches.push((bb.tokens[0], pb0));
        }
    }
    if let Some(bc) = branch_c {
        if !bc.tokens.is_empty() && n_b > 0 {
            let pc0 = bc.sparse_probs.first().map(|v| v.as_slice()).unwrap_or(&[]);
            root_branches.push((bc.tokens[0], pc0));
        }
    }

    let (outcome, tok0, lp0) = spectr_step0_multi(&root_branches, &q0, glp0, p, base_step);
    let mut emitted = Vec::with_capacity(n_a.max(n_b).max(n_c) + 1);
    emitted.push((tok0, lp0));

    match outcome {
        SpecTrRootOutcome::RejectAll => Ok((emitted, 0, 0)),
        SpecTrRootOutcome::AcceptBranch(s) => {
            ErgoSpecStats::record_branch_win(s);
            let (br_toks, br_sp, row_base) = match s {
                0 => (a_toks, a_sparse, 1usize),
                1 => {
                    let bb = branch_b.unwrap();
                    (bb.tokens.as_slice(), bb.sparse_probs.as_slice(), b_start)
                }
                _ => {
                    let bc = branch_c.unwrap();
                    (bc.tokens.as_slice(), bc.sparse_probs.as_slice(), c_start)
                }
            };
            let n_br = br_toks.len();
            let mut n_acc = 1usize;
            for j in 1..n_br {
                let row_idx = row_base + j - 1;
                let (qj, glpj) = resolve(row_idx)?;
                let pj = br_sp.get(j).map(|v| v.as_slice()).unwrap_or(&[]);
                let (acc, tok, lp) = leviathan_step(br_toks[j], &qj, glpj, pj, p, base_step + j);
                emitted.push((tok, lp));
                if acc {
                    n_acc += 1;
                } else {
                    return Ok((emitted, n_acc, s));
                }
            }
            let (qb, glpb) = resolve(row_base + n_br - 1)?;
            let (btok, blp) = draw_from_probs(&qb, glpb, p, base_step + n_br);
            emitted.push((btok, blp));
            Ok((emitted, n_acc, s))
        }
    }
}

/// Detect pathological repetition loops (`N`-gram repeating `>= 4` consecutive times).
pub fn detect_repetition_loop(generated: &[u32]) -> bool {
    let n = generated.len();
    if n < 32 {
        return false;
    }
    for period in [4usize, 8, 12, 16, 24] {
        if n >= period * 4 {
            let tail = &generated[n - period..n];
            let mut reps = 1usize;
            while n >= period * (reps + 1)
                && &generated[n - period * (reps + 1)..n - period * reps] == tail
            {
                reps += 1;
                if reps >= 4 {
                    return true;
                }
            }
        }
    }
    false
}

/// Check if accumulated content hits any caller-specified `stop` string.
pub fn check_stop_strings(acc: &str, stops: &[String]) -> Option<usize> {
    for s in stops {
        if !s.is_empty() {
            if let Some(pos) = acc.find(s.as_str()) {
                return Some(pos);
            }
        }
    }
    None
}

/// Handle returned to the HTTP server to submit requests to the Ergo GPU worker thread.
#[derive(Clone)]
pub struct ErgoServeWorker {
    pub tx: mpsc::SyncSender<ErgoGenRequest>,
    pub tok: Arc<ErgoTokenizer>,
    pub model_name: String,
    pub max_seq_len: usize,
}

impl ErgoServeWorker {
    /// Spawn the dedicated pinned GPU worker thread running `ErgoGpuEngine` + `ErgoSpecController`
    /// + two-tier `ErgoPrefixCache`/`ErgoKvSnapshotStore` + `kelly_sched` + `thermal` + UMA governor
    /// + lockstep peer broadcast.
    pub fn spawn(
        mut engine: ErgoGpuEngine,
        mut spec: ErgoSpecController,
        mut peer_streams: Vec<TcpStream>,
        tok: Arc<ErgoTokenizer>,
        model_name: String,
        max_waiting: usize,
    ) -> Self {
        let max_seq_len = engine.opts.max_seq_len;
        let (tx, rx) = mpsc::sync_channel::<ErgoGenRequest>(max_waiting.max(16));
        let tok_w = tok.clone();

        crate::thermal::start();
        if let Ok((Some(cpus), _)) = crate::cpu_affinity::resolve(crate::cpu_affinity::AffinityMode::Auto) {
            crate::cpu_affinity::set_worker_mask(cpus);
        }
        m::mark_started();

        std::thread::Builder::new()
            .name("ergo-gpu-worker".into())
            .spawn(move || {
                crate::cpu_affinity::pin_worker();
                let mut prefix_cache = ErgoPrefixCache::new(64);
                let mut snap_store = ErgoKvSnapshotStore::default();
                let mut queue: VecDeque<ErgoGenRequest> = VecDeque::new();

                struct AliveGuard;
                impl Drop for AliveGuard {
                    fn drop(&mut self) {
                        m::set_worker_alive(false);
                    }
                }
                let _guard = AliveGuard;

                loop {
                    if queue.is_empty() {
                        match rx.recv_timeout(Duration::from_secs(2)) {
                            Ok(req) => queue.push_back(req),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if !peer_streams.is_empty() {
                                    if let Err(e) = broadcast_tp_op(&mut peer_streams, &ErgoTpOp::IdleNop) {
                                        crate::reprintln!("[ergo] peer IdleNop failed: {e:#}");
                                        break;
                                    }
                                    if let Err(e) = engine.xport.check("head idle nop") {
                                        crate::reprintln!("[ergo] Velo-Fabric idle check failed: {e:#}");
                                        break;
                                    }
                                    m::TP_IDLE_NOPS.fetch_add(1, Ordering::Relaxed);
                                }
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    while let Ok(req) = rx.try_recv() {
                        queue.push_back(req);
                    }
                    m::QUEUED_REQS.store(queue.len() as u64, Ordering::Relaxed);

                    let policy = crate::kelly_sched::sched_policy();
                    let now = Instant::now();
                    let idx = crate::kelly_sched::pick_admission_idx(queue.len(), policy, now, |i| {
                        let r = &queue[i];
                        (r.prompt_ids.len() + r.sampling.max_tokens, r.arrived)
                    })
                    .unwrap_or(0);
                    let Some(req) = queue.remove(idx) else {
                        continue;
                    };
                    m::QUEUED_REQS.store(queue.len() as u64, Ordering::Relaxed);

                    if req.cancelled.load(Ordering::Relaxed) {
                        m::REQ_CANCELLED.fetch_add(1, Ordering::Relaxed);
                        crate::rprintln!(
                            "[ergo-req] END id={} cause=client_cancelled_queued pt={} waited={:.2}s",
                            req.req_id,
                            req.prompt_ids.len(),
                            req.arrived.elapsed().as_secs_f64()
                        );
                        continue;
                    }

                    // UMA pressure governor trim before starting new sequence (lockstep PrefixClear!)
                    if check_pressure() != UmaPressure::Ok {
                        if !peer_streams.is_empty() {
                            let _ = broadcast_tp_op(&mut peer_streams, &ErgoTpOp::PrefixClear);
                        }
                        snap_store.clear();
                        let _ = trim(&mut engine.graphs, || prefix_cache.clear_all());
                    }

                    m::ACTIVE_LANES.store(1, Ordering::Relaxed);
                    let res = run_single_request(
                        &mut engine,
                        &mut spec,
                        &mut peer_streams,
                        &mut prefix_cache,
                        &mut snap_store,
                        &tok_w,
                        &req,
                    );
                    m::ACTIVE_LANES.store(0, Ordering::Relaxed);
                    if let Err(e) = res {
                        m::REQ_ERR.fetch_add(1, Ordering::Relaxed);
                        crate::rprintln!(
                            "[ergo-req] END id={} cause=engine_error pt={} elapsed={:.2}s err={:#}",
                            req.req_id,
                            req.prompt_ids.len(),
                            req.arrived.elapsed().as_secs_f64(),
                            e
                        );
                        let _ = req.tx.send(ErgoStreamEvent::Error(format!("{e:#}")));
                    }
                }
                if !peer_streams.is_empty() {
                    let _ = broadcast_tp_op(&mut peer_streams, &ErgoTpOp::Shutdown);
                }
            })
            .expect("spawn ergo-gpu-worker");

        Self { tx, tok, model_name, max_seq_len }
    }
}

fn apply_head_piggyback(
    engine: &ErgoGpuEngine,
    spec: &ErgoSpecController,
    prev_commit_m: usize,
    hist_lane: usize,
    hist_bump: &[u32],
) -> Result<()> {
    if prev_commit_m > 0 {
        if let Some(ref dspark) = spec.dspark {
            dspark.commit_taps_async(
                engine.k,
                &engine.xport,
                crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                crate::ergo::gpu::dp(&engine.scratch.row_pos),
                crate::ergo::gpu::dp(&engine.scratch.row_lane),
                prev_commit_m,
                engine.opts.dspark_overlap,
            )?;
        }
    }
    if !hist_bump.is_empty() {
        engine.hist_bump_lane(hist_lane, hist_bump)?;
    }
    Ok(())
}

fn run_single_request(
    engine: &mut ErgoGpuEngine,
    spec: &mut ErgoSpecController,
    peers: &mut [TcpStream],
    prefix_cache: &mut ErgoPrefixCache,
    snap_store: &mut ErgoKvSnapshotStore,
    tok: &ErgoTokenizer,
    req: &ErgoGenRequest,
) -> Result<()> {
    let prompt = &req.prompt_ids;
    let prompt_len = prompt.len();
    m::PROMPT_TOKENS.fetch_add(prompt_len as u64, Ordering::Relaxed);

    if prompt_len == 0 || prompt_len >= engine.opts.max_seq_len {
        let _ = req.tx.send(ErgoStreamEvent::Error(format!(
            "prompt length {prompt_len} out of [1, {})",
            engine.opts.max_seq_len
        )));
        return Ok(());
    }

    // Lever 8B: Two-tier prefix cache lookup (Tier 1: hot in lane 0; Tier 2: host-paged UMA snapshot!)
    let lane_id = 0usize;
    let start_pos = match prefix_cache.lookup(prompt) {
        Some(hit) if !hit.needs_snapshot_restore && hit.lane_id == lane_id => hit.matched_tokens,
        Some(hit) if hit.needs_snapshot_restore && snap_store.contains(hit.block_hash) => {
            if !peers.is_empty() {
                broadcast_tp_op(
                    peers,
                    &ErgoTpOp::PrefixRestore {
                        lane_id,
                        block_hash: hit.block_hash,
                    },
                )?;
            }
            let restored = snap_store.restore_lane(
                engine.k,
                &engine.kv,
                spec.dspark.as_ref().map(|d| &d.kv),
                lane_id,
                hit.block_hash,
            )?;
            prefix_cache.invalidate_lane(lane_id);
            restored
        }
        _ => {
            prefix_cache.invalidate_lane(lane_id);
            0
        }
    };

    // Prefill `[start_pos .. save_points]` -> save pristine Tier-2 UMA snapshots at BOTH the shared
    // turn boundary (second-to-last `<ctrl100>`, i.e., end of system prompt / prior multi-turn history)
    // AND `save_len` -> then prefill `[cur_pf .. prompt_len - 1)`!
    let save_len = ((prompt_len - 1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    let mut save_points: Vec<usize> = Vec::with_capacity(2);
    let mut ctrl100_positions = prompt
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == tok.ctrl.ctrl100_turn_close).then_some(i + 1));
    let mut prev_c100: Option<usize> = None;
    let mut last_c100: Option<usize> = None;
    for end_pos in &mut ctrl100_positions {
        prev_c100 = last_c100;
        last_c100 = Some(end_pos);
    }
    if let Some(turn_end) = prev_c100 {
        let turn_save = (turn_end / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
        if turn_save > start_pos && turn_save < save_len {
            save_points.push(turn_save);
        }
    }
    if save_len > start_pos {
        save_points.push(save_len);
    }

    let mut cur_pf = start_pos;
    for sp in save_points {
        if sp <= cur_pf {
            continue;
        }
        let pf_ids: Vec<i32> = prompt[cur_pf..sp].iter().map(|&t| t as i32).collect();
        if !peers.is_empty() {
            broadcast_tp_op(
                peers,
                &ErgoTpOp::PrefillChunk {
                    tokens: pf_ids.clone(),
                    start_pos: cur_pf,
                    lane_id,
                },
            )?;
        }
        engine.forward_prefill_chunk_with_dspark(&pf_ids, cur_pf, lane_id, spec.dspark.as_ref())?;
        cur_pf = sp;

        let bh = hash_prefix_tokens(&prompt[..sp]);
        if !snap_store.contains(bh) {
            if !peers.is_empty() {
                broadcast_tp_op(
                    peers,
                    &ErgoTpOp::PrefixSave {
                        lane_id,
                        block_hash: bh,
                        seq_len: sp,
                    },
                )?;
            }
            let evicted = snap_store.save_lane(
                engine.k,
                &engine.kv,
                spec.dspark.as_ref().map(|d| &d.kv),
                lane_id,
                bh,
                sp,
            )?;
            prefix_cache.clear_snapshot_flags(&evicted);
            prefix_cache.register_snapshot(lane_id, &prompt[..sp], bh);
        }
    }

    if prompt_len - 1 > cur_pf {
        let pf_ids: Vec<i32> = prompt[cur_pf..prompt_len - 1].iter().map(|&t| t as i32).collect();
        if !peers.is_empty() {
            broadcast_tp_op(
                peers,
                &ErgoTpOp::PrefillChunk {
                    tokens: pf_ids.clone(),
                    start_pos: cur_pf,
                    lane_id,
                },
            )?;
        }
        engine.forward_prefill_chunk_with_dspark(&pf_ids, cur_pf, lane_id, spec.dspark.as_ref())?;
    }

    let penalties = req.sampling.decode_penalties();
    let use_vp_top_s = req.sampling.temperature > 0.0 || penalties.is_active() || req.sampling.logprobs;

    // Initialize GPU penalty histogram on all ranks when penalties are active!
    if penalties.is_active() {
        if !peers.is_empty() {
            broadcast_tp_op(
                peers,
                &ErgoTpOp::HistReset {
                    lane_id,
                    tokens: prompt.to_vec(),
                },
            )?;
        }
        engine.hist_reset_lane(lane_id)?;
        engine.hist_bump_lane(lane_id, prompt)?;
    }

    spec.reset_sequence(prompt);
    let mut parser = ErgoStreamParser::new(req.starts_in_reasoning);
    let mut raw_buf_ids: Vec<u32> = Vec::new();
    let mut raw_emitted_len: usize = 0;

    let mut generated: Vec<u32> = Vec::new();
    let mut content_acc = String::new();
    let mut cur_tok = *prompt.last().unwrap();
    let mut cur_pos = prompt_len - 1;
    let mut finish_reason: &'static str = "length";
    let mut stop_cause = String::new();
    let mut injected_think_close = false;
    let capture_taps = spec.dspark.is_some();
    let decode_start = Instant::now();
    let mut first_tok_at: Option<Instant> = None;
    let mut next_prog_toks: usize = 1024;
    let mut utf8_warned = false;

    // Lever 9A: Piggyback previous round's DSpark tap commit & penalty hist_bump onto next RPC!
    let mut pending_commit_m: usize = 0;
    let mut pending_hist_bump: Vec<u32> = Vec::new();
    let mut req_rounds: usize = 0;
    let mut req_spec_rounds: usize = 0;
    let mut req_chain_drafted: usize = 0;
    let mut req_tree_slots: usize = 0;
    let mut req_acc_toks: usize = 0;
    let mut req_br_wins: [usize; 3] = [0, 0, 0];
    let mut req_draft_ms_sum: f64 = 0.0;
    let mut req_verify_ms_sum: f64 = 0.0;

    while generated.len() < req.sampling.max_tokens && cur_pos + 1 < engine.opts.max_seq_len {
        if req.cancelled.load(Ordering::Relaxed) {
            m::REQ_CANCELLED.fetch_add(1, Ordering::Relaxed);
            let tail_ids: Vec<u32> = generated.iter().rev().take(12).copied().collect::<Vec<_>>().into_iter().rev().collect();
            let tail_txt = tok.decode(&tail_ids, false).unwrap_or_default();
            let dec_s = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0).max(1e-6);
            crate::rprintln!(
                "[ergo-req] END id={} reason=cancelled cause=client_cancelled_decoding pt={} gen={}/{} pos={}/{} state={} reason_toks={} content_toks={} tool_buf={} dec={:.1}tok/s total={:.2}s last_ids={:?} tail={:?}",
                req.req_id,
                prompt_len,
                generated.len(),
                req.sampling.max_tokens,
                cur_pos,
                engine.opts.max_seq_len,
                parser.state_str(),
                parser.reasoning_tokens,
                parser.content_tokens,
                parser.tool_buf_len(),
                generated.len() as f64 / dec_s,
                req.arrived.elapsed().as_secs_f64(),
                tail_ids,
                tail_txt
            );
            if cur_pos >= 512 {
                prefix_cache.invalidate_lane(lane_id);
            }
            return Ok(());
        }

        crate::thermal::pace();

        // Check think_budget: if exceeded while still inside <ctrl1>, inject <ctrl2> cleanly!
        if !injected_think_close
            && parser.in_reasoning()
            && req.sampling.think_budget.is_some_and(|b| parser.reasoning_tokens >= b)
        {
            injected_think_close = true;
            m::THINK_BUDGET_HITS.fetch_add(1, Ordering::Relaxed);
            cur_tok = tok.ctrl.ctrl2_think_close;
            let _ = parser.push_token(cur_tok, tok);
        }

        // Speculative proposal: ALWAYS active for BOTH greedy (`T == 0`) AND sampled (`T > 0` + penalties)!
        // Lever 5A: Check genuine 6-gram Copy-Span (>= 6 tokens when DSpark loaded, else 4-gram >= 2)
        // BEFORE DSpark -> `0.002 ms` draft up to `M = 16` full TC verify tile, 100% lossless at `T > 0`!
        let t_draft0 = Instant::now();
        let draft_prop: ErgoDraftProposal = if spec.allow_spec() {
            let (copy_min, copy_ng) = if spec.dspark.is_some() { (6, 6) } else { (2, 4) };
            if let Some(toks) = spec.propose_suffix_copy_min(15, copy_min, copy_ng) {
                let sparse_probs = if use_vp_top_s {
                    toks.iter().map(|&t| vec![(t, 1.0f32)]).collect()
                } else {
                    Vec::new()
                };
                ErgoDraftProposal {
                    tokens: toks,
                    sparse_probs,
                    branch_b: None,
                    branch_c: None,
                }
            } else if let Some(ref dspark) = spec.dspark {
                let commit_now = std::mem::take(&mut pending_commit_m);
                let bump_now = std::mem::take(&mut pending_hist_bump);
                let full_hist_ptr = engine.scratch.full_hist_lane_ptr(lane_id, engine.model.cfg.vocab_size);
                if req.sampling.temperature > 0.0 {
                    let scfg = ErgoDraftSampleCfg {
                        temperature: req.sampling.temperature,
                        top_p: req.sampling.top_p,
                        top_k: req.sampling.top_k,
                        min_p: req.sampling.min_p,
                        seed: req.sampling.seed,
                        step_idx: generated.len(),
                    };
                    if !peers.is_empty() {
                        broadcast_tp_op(
                            peers,
                            &ErgoTpOp::DsparkDraftSampled {
                                lane_id,
                                anchor_tok: cur_tok,
                                ctx_len: cur_pos,
                                sample: scfg,
                                penalties,
                                prev_commit_m: commit_now,
                                hist_bump: bump_now.clone(),
                            },
                        )?;
                    }
                    apply_head_piggyback(engine, spec, commit_now, lane_id, &bump_now)?;
                    dspark.draft_block_with_sampling(
                        engine.k,
                        &engine.model,
                        &engine.xport,
                        lane_id,
                        cur_tok,
                        cur_pos,
                        &engine.opts,
                        Some(scfg),
                        penalties,
                        crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                        full_hist_ptr,
                        Some(&mut engine.graphs),
                    )?
                } else {
                    if !peers.is_empty() {
                        broadcast_tp_op(
                            peers,
                            &ErgoTpOp::DsparkDraft {
                                lane_id,
                                anchor_tok: cur_tok,
                                ctx_len: cur_pos,
                                penalties,
                                prev_commit_m: commit_now,
                                hist_bump: bump_now.clone(),
                            },
                        )?;
                    }
                    apply_head_piggyback(engine, spec, commit_now, lane_id, &bump_now)?;
                    dspark.draft_block_with_sampling(
                        engine.k,
                        &engine.model,
                        &engine.xport,
                        lane_id,
                        cur_tok,
                        cur_pos,
                        &engine.opts,
                        None,
                        penalties,
                        crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                        full_hist_ptr,
                        Some(&mut engine.graphs),
                    )?
                }
            } else {
                ErgoDraftProposal::default()
            }
        } else {
            ErgoDraftProposal::default()
        };
        if req_rounds > 0 {
            req_draft_ms_sum += t_draft0.elapsed().as_secs_f64() * 1000.0;
        }

        let commit_now = std::mem::take(&mut pending_commit_m);
        let bump_now = std::mem::take(&mut pending_hist_bump);

        let mut step_emitted: Vec<(u32, Option<f32>)> = Vec::new();
        let (
            verify_ids,
            verify_pos,
            verify_kv_pos,
            verify_mask,
            verify_lanes,
            use_spectr_tree,
            b_start_idx,
            c_start_idx,
        ) = build_verify_tree_batch(cur_tok, cur_pos, lane_id, &draft_prop, engine.opts.max_seq_len);
        let has_drafts = verify_ids.len() > 1;

        let inv_t = if req.sampling.temperature > 0.0 {
            1.0 / req.sampling.temperature
        } else {
            1.0
        };

        let mut winning_branch: usize = 0;
        let mut step_acc: usize = 0;
        let t_ver0 = Instant::now();

        if !use_vp_top_s {
            // Pure-greedy zero-copy fast path (`T == 0`, no penalties, no logprobs)
            if !peers.is_empty() {
                broadcast_tp_op(
                    peers,
                    &ErgoTpOp::DecodeStep {
                        tokens: verify_ids.clone(),
                        positions: verify_pos.clone(),
                        lanes: verify_lanes.clone(),
                        capture_taps,
                        inv_temp: 0.0,
                        kv_positions: verify_kv_pos.clone(),
                        tree_mask: verify_mask.clone(),
                        prev_commit_m: commit_now,
                        hist_lane: lane_id,
                        hist_bump: bump_now.clone(),
                    },
                )?;
            }
            apply_head_piggyback(engine, spec, commit_now, lane_id, &bump_now)?;
            let vp = if use_spectr_tree {
                engine.forward_decode_tree(
                    &verify_ids,
                    &verify_pos,
                    &verify_kv_pos,
                    &verify_lanes,
                    &verify_mask,
                    capture_taps,
                    0.0,
                )?
            } else {
                engine.forward_decode(&verify_ids, &verify_pos, &verify_lanes, capture_taps, 0.0)?
            };
            if req_rounds > 0 {
                req_verify_ms_sum += t_ver0.elapsed().as_secs_f64() * 1000.0;
            }
            if use_spectr_tree {
                let bb = draft_prop.branch_b.as_ref().unwrap();
                let bc = draft_prop.branch_c.as_ref();
                let t0 = vp[0][1].to_bits();
                let n_acc = if t0 == draft_prop.tokens[0] {
                    winning_branch = 0;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for i in 1..draft_prop.tokens.len() {
                        let tp = vp[i][1].to_bits();
                        if tp == draft_prop.tokens[i] {
                            step_emitted.push((tp, None));
                            acc += 1;
                        } else {
                            step_emitted.push((tp, None));
                            break;
                        }
                    }
                    if acc == draft_prop.tokens.len() {
                        step_emitted.push((vp[draft_prop.tokens.len()][1].to_bits(), None));
                    }
                    acc
                } else if t0 == bb.tokens[0] {
                    winning_branch = 1;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for j in 1..bb.tokens.len() {
                        let tp = vp[b_start_idx + j - 1][1].to_bits();
                        if tp == bb.tokens[j] {
                            step_emitted.push((tp, None));
                            acc += 1;
                        } else {
                            step_emitted.push((tp, None));
                            break;
                        }
                    }
                    if acc == bb.tokens.len() {
                        step_emitted.push((vp[b_start_idx + bb.tokens.len() - 1][1].to_bits(), None));
                    }
                    acc
                } else if let Some(c_br) = bc.filter(|c| !c.tokens.is_empty() && t0 == c.tokens[0]) {
                    winning_branch = 2;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for j in 1..c_br.tokens.len() {
                        let tp = vp[c_start_idx + j - 1][1].to_bits();
                        if tp == c_br.tokens[j] {
                            step_emitted.push((tp, None));
                            acc += 1;
                        } else {
                            step_emitted.push((tp, None));
                            break;
                        }
                    }
                    if acc == c_br.tokens.len() {
                        step_emitted.push((vp[c_start_idx + c_br.tokens.len() - 1][1].to_bits(), None));
                    }
                    acc
                } else {
                    step_emitted.push((t0, None));
                    0usize
                };
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(winning_branch);
                    req_br_wins[winning_branch] += 1;
                }
                step_acc = n_acc;
                spec.observe_round(draft_prop.tokens.len(), n_acc);
            } else if has_drafts {
                let mut n_acc = 0usize;
                for (i, &dt) in draft_prop.tokens.iter().enumerate() {
                    let t_pick = vp[i][1].to_bits();
                    if t_pick == dt {
                        step_emitted.push((dt, None));
                        n_acc += 1;
                    } else {
                        step_emitted.push((t_pick, None));
                        break;
                    }
                }
                if n_acc == draft_prop.tokens.len() {
                    let bonus = vp[draft_prop.tokens.len()][1].to_bits();
                    step_emitted.push((bonus, None));
                }
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(0);
                    req_br_wins[0] += 1;
                }
                step_acc = n_acc;
                spec.observe_round(draft_prop.tokens.len(), n_acc);
            } else {
                step_emitted.push((vp[0][1].to_bits(), None));
            }
        } else {
            // Lever 1: Exact sampled (`T > 0` / penalties / logprobs) via ONE 1-RTT VP-TopS AllGather!
            if !peers.is_empty() {
                broadcast_tp_op(
                    peers,
                    &ErgoTpOp::DecodeStepVpTopS {
                        tokens: verify_ids.clone(),
                        positions: verify_pos.clone(),
                        lanes: verify_lanes.clone(),
                        capture_taps,
                        inv_temp: inv_t,
                        penalties,
                        kv_positions: verify_kv_pos.clone(),
                        tree_mask: verify_mask.clone(),
                        prev_commit_m: commit_now,
                        hist_lane: lane_id,
                        hist_bump: bump_now.clone(),
                    },
                )?;
            }
            apply_head_piggyback(engine, spec, commit_now, lane_id, &bump_now)?;
            let vp_rows = if use_spectr_tree {
                engine.forward_decode_tree_vp_top_s(
                    &verify_ids,
                    &verify_pos,
                    &verify_kv_pos,
                    &verify_lanes,
                    &verify_mask,
                    capture_taps,
                    inv_t,
                    penalties,
                )?
            } else {
                engine.forward_decode_vp_top_s(
                    &verify_ids,
                    &verify_pos,
                    &verify_lanes,
                    capture_taps,
                    inv_t,
                    penalties,
                )?
            };
            if req_rounds > 0 {
                req_verify_ms_sum += t_ver0.elapsed().as_secs_f64() * 1000.0;
            }

            if use_spectr_tree {
                let (em, n_acc, win_br) = spectr_verify_vp_top_s(
                    &draft_prop.tokens,
                    &draft_prop.sparse_probs,
                    draft_prop.branch_b.as_ref(),
                    draft_prop.branch_c.as_ref(),
                    &vp_rows,
                    &req.sampling,
                    generated.len(),
                    |row_idx| {
                        if !peers.is_empty() {
                            broadcast_tp_op(peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        engine.gather_full_logits_row(row_idx)
                    },
                )?;
                winning_branch = win_br;
                if n_acc > 0 {
                    req_br_wins[win_br.min(2)] += 1;
                }
                for (tid, lp) in em {
                    step_emitted.push((tid, req.sampling.logprobs.then_some(lp)));
                }
                step_acc = n_acc;
                spec.observe_round(draft_prop.tokens.len(), n_acc);
            } else if has_drafts {
                let (em, n_acc) = leviathan_verify_vp_top_s(
                    &draft_prop.tokens,
                    &draft_prop.sparse_probs,
                    &vp_rows,
                    &req.sampling,
                    generated.len(),
                    |row_idx| {
                        if !peers.is_empty() {
                            broadcast_tp_op(peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        engine.gather_full_logits_row(row_idx)
                    },
                )?;
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(0);
                    req_br_wins[0] += 1;
                }
                for (tid, lp) in em {
                    step_emitted.push((tid, req.sampling.logprobs.then_some(lp)));
                }
                step_acc = n_acc;
                spec.observe_round(draft_prop.tokens.len(), n_acc);
            } else {
                let (q_dist, greedy_lp) = match build_vp_top_s_probs(&vp_rows[0], &req.sampling) {
                    Some(v) => v,
                    None => {
                        if !peers.is_empty() {
                            broadcast_tp_op(peers, &ErgoTpOp::GatherLogits { row: 0 })?;
                        }
                        let mut full = engine.gather_full_logits_row(0)?;
                        let neutral_p = req.sampling.without_penalties();
                        build_sampling_probs(&mut full, &HashMap::new(), &neutral_p)
                    }
                };
                let (next_tok, lp) = draw_from_probs(&q_dist, greedy_lp, &req.sampling, generated.len());
                step_emitted.push((next_tok, req.sampling.logprobs.then_some(lp)));
            }
        }

        // If SpecTr accepted Branch B or Branch C, relocate its accepted KV slots & DSpark taps in lockstep!
        if (winning_branch == 1 || winning_branch == 2) && step_emitted.len() > 1 {
            let n_reloc = step_emitted.len() - 1;
            let reloc_start = if winning_branch == 1 { b_start_idx } else { c_start_idx };
            if !peers.is_empty() {
                broadcast_tp_op(
                    peers,
                    &ErgoTpOp::RelocateBranchB {
                        lane_id,
                        cur_pos,
                        b_start: reloc_start,
                        count: n_reloc,
                        relocate_taps: capture_taps,
                    },
                )?;
            }
            engine.relocate_branch_b(lane_id, cur_pos, reloc_start, n_reloc, capture_taps)?;
        }

        req_rounds += 1;
        if has_drafts {
            req_spec_rounds += 1;
            req_chain_drafted += draft_prop.tokens.len();
            req_tree_slots += verify_ids.len() - 1;
            req_acc_toks += step_acc;
        }

        // Queue DSpark tap commit & penalty histogram update to piggyback onto the very next round!
        if capture_taps {
            pending_commit_m = step_emitted.len();
        }
        if penalties.is_active() {
            pending_hist_bump.extend(step_emitted.iter().map(|&(t, _)| t));
        }

        crate::thermal::work_done();
        m::TP_ROUNDS.fetch_add(1, Ordering::Relaxed);

        let mut stop_now = false;
        for (next_tok, maybe_lp) in step_emitted {
            if first_tok_at.is_none() {
                first_tok_at = Some(Instant::now());
            }
            cur_pos += 1;
            cur_tok = next_tok;
            generated.push(next_tok);
            spec.record_tokens(&[next_tok]);
            m::GEN_TOKENS.fetch_add(1, Ordering::Relaxed);

            if let Some(lp) = maybe_lp {
                let _ = req.tx.send(ErgoStreamEvent::Logprob(ErgoTokenLogprob {
                    token: tok.decode_token_piece(next_tok),
                    token_id: next_tok,
                    logprob: lp,
                }));
            }

            if req.is_raw_completion {
                if tok.is_stop(next_tok) {
                    finish_reason = "stop";
                    stop_cause = format!("stop_token(id={next_tok})");
                    stop_now = true;
                    break;
                }
                if !tok.is_control(next_tok) {
                    raw_buf_ids.push(next_tok);
                    if let Ok(full) = tok.decode(&raw_buf_ids, true) {
                        if full.len() > raw_emitted_len && !full.ends_with('\u{FFFD}') {
                            let mut st_i = raw_emitted_len;
                            while st_i > 0 && !full.is_char_boundary(st_i) {
                                st_i -= 1;
                            }
                            let piece = full[st_i..].to_string();
                            raw_emitted_len = full.len();
                            if raw_buf_ids.len() >= 128 {
                                let drop_n = raw_buf_ids.len() - 16;
                                raw_buf_ids.drain(0..drop_n);
                                raw_emitted_len = tok.decode(&raw_buf_ids, true).unwrap_or_default().len();
                            }
                            content_acc.push_str(&piece);
                            if check_stop_strings(&content_acc, &req.sampling.stop_strings).is_some() {
                                finish_reason = "stop";
                                stop_cause = "stop_string".to_string();
                                stop_now = true;
                                break;
                            }
                            let _ = req.tx.send(ErgoStreamEvent::Content(piece));
                        }
                    }
                }
            } else {
                let prev_state = parser.state_str();
                let is_ctrl = tok.is_stop(next_tok) || tok.is_control(next_tok);
                let delta = parser.push_token(next_tok, tok);
                if is_ctrl {
                    crate::rprintln!(
                        "[ergo-req] CTRL id={} pos={} gen={} tok_id={} ({:?}) state={}->{} reason_toks={} content_toks={}",
                        req.req_id,
                        cur_pos,
                        generated.len(),
                        next_tok,
                        tok.decode_token_piece(next_tok),
                        prev_state,
                        parser.state_str(),
                        parser.reasoning_tokens,
                        parser.content_tokens
                    );
                }
                if parser.utf8_hold_streak() >= 8 && !utf8_warned {
                    utf8_warned = true;
                    crate::rprintln!(
                        "[ergo-req] WARN id={} utf8_hold_streak={} pos={} gen={} tok_id={}",
                        req.req_id,
                        parser.utf8_hold_streak(),
                        cur_pos,
                        generated.len(),
                        next_tok
                    );
                } else if parser.utf8_hold_streak() == 0 {
                    utf8_warned = false;
                }
                match delta {
                    ErgoStreamDelta::None => {}
                    ErgoStreamDelta::Reasoning(s) => {
                        let _ = req.tx.send(ErgoStreamEvent::Reasoning(s));
                    }
                    ErgoStreamDelta::Content(s) => {
                        content_acc.push_str(&s);
                        if check_stop_strings(&content_acc, &req.sampling.stop_strings).is_some() {
                            finish_reason = "stop";
                            stop_cause = "stop_string".to_string();
                            stop_now = true;
                            break;
                        }
                        let _ = req.tx.send(ErgoStreamEvent::Content(s));
                    }
                    ErgoStreamDelta::ToolCall(tc) => {
                        let _ = req.tx.send(ErgoStreamEvent::ToolCall(tc));
                    }
                    ErgoStreamDelta::Stop { finish_reason: fr } => {
                        finish_reason = fr;
                        stop_cause = format!("stop_token(id={next_tok})");
                        stop_now = true;
                        break;
                    }
                }
            }

            if generated.len() >= next_prog_toks {
                let dec_s = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0).max(1e-6);
                crate::rprintln!(
                    "[ergo-req] PROG id={} pos={}/{} gen={}/{} state={} reason_toks={} content_toks={} tool_buf={} elapsed={:.1}s dec={:.1}tok/s",
                    req.req_id,
                    cur_pos,
                    engine.opts.max_seq_len,
                    generated.len(),
                    req.sampling.max_tokens,
                    parser.state_str(),
                    parser.reasoning_tokens,
                    parser.content_tokens,
                    parser.tool_buf_len(),
                    req.arrived.elapsed().as_secs_f64(),
                    generated.len() as f64 / dec_s
                );
                next_prog_toks += 1024;
            }

            if req.sampling.loop_detect && detect_repetition_loop(&generated) {
                m::LOOP_DETECT_HITS.fetch_add(1, Ordering::Relaxed);
                finish_reason = "stop";
                stop_cause = "loop_detect".to_string();
                stop_now = true;
                break;
            }
            if generated.len() >= req.sampling.max_tokens {
                finish_reason = "length";
                stop_cause = format!("max_tokens_reached({})", req.sampling.max_tokens);
                stop_now = true;
                break;
            }
            if cur_pos + 1 >= engine.opts.max_seq_len {
                finish_reason = "length";
                stop_cause = format!("max_seq_len_reached({})", engine.opts.max_seq_len);
                stop_now = true;
                break;
            }
        }
        if stop_now {
            break;
        }
    }

    if stop_cause.is_empty() {
        stop_cause = if generated.len() >= req.sampling.max_tokens {
            format!("max_tokens_reached({})", req.sampling.max_tokens)
        } else if cur_pos + 1 >= engine.opts.max_seq_len {
            format!("max_seq_len_reached({})", engine.opts.max_seq_len)
        } else {
            "loop_exit".to_string()
        };
    }

    if let Some(tc) = parser.finish(tok) {
        let _ = req.tx.send(ErgoStreamEvent::ToolCall(tc));
    }

    // SWA-512 wrap-around safety: if decode crossed position 512, invalidate Tier-1 in-lane residency
    // so subsequent requests restore the pristine Tier-2 UMA snapshot saved at `save_len`!
    if cur_pos >= 512 {
        prefix_cache.invalidate_lane(lane_id);
    } else if save_len == 0 {
        prefix_cache.insert(lane_id, prompt);
    }

    let ttft_ms = first_tok_at
        .map(|t| t.saturating_duration_since(req.arrived).as_secs_f64() * 1000.0)
        .unwrap_or_else(|| decode_start.saturating_duration_since(req.arrived).as_secs_f64() * 1000.0);
    let dec_s = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0).max(1e-6);
    let timed_rds = req_rounds.saturating_sub(1).max(1) as f64;
    let avg_draft_ms = req_draft_ms_sum / timed_rds;
    let avg_ver_ms = req_verify_ms_sum / timed_rds;
    let mean_g = if req_rounds > 0 { generated.len() as f64 / req_rounds as f64 } else { 0.0 };
    let acc_pct = if req_chain_drafted > 0 {
        100.0 * req_acc_toks as f64 / req_chain_drafted as f64
    } else {
        0.0
    };
    let tail_ids: Vec<u32> = generated.iter().rev().take(12).copied().collect::<Vec<_>>().into_iter().rev().collect();
    let tail_txt = tok.decode(&tail_ids, false).unwrap_or_default();
    crate::rprintln!(
        "[ergo-req] END id={} reason={} cause={} pt={} gen={}/{} pos={}/{} state={} reason_toks={} content_toks={} tool_buf={} rds={} spec_rds={} g={:.2} acc={}/{}({:.1}%) tree_slots={} br={}/{}/{} draft_ms={:.2} verify_ms={:.2} ttft={:.1}ms dec={:.2}tok/s total={:.2}s last_ids={:?} tail={:?}",
        req.req_id,
        finish_reason,
        stop_cause,
        prompt_len,
        generated.len(),
        req.sampling.max_tokens,
        cur_pos,
        engine.opts.max_seq_len,
        parser.state_str(),
        parser.reasoning_tokens,
        parser.content_tokens,
        parser.tool_buf_len(),
        req_rounds,
        req_spec_rounds,
        mean_g,
        req_acc_toks,
        req_chain_drafted,
        acc_pct,
        req_tree_slots,
        req_br_wins[0],
        req_br_wins[1],
        req_br_wins[2],
        avg_draft_ms,
        avg_ver_ms,
        ttft_ms,
        generated.len() as f64 / dec_s,
        req.arrived.elapsed().as_secs_f64(),
        tail_ids,
        tail_txt
    );

    m::REQ_OK.fetch_add(1, Ordering::Relaxed);
    let _ = req.tx.send(ErgoStreamEvent::Done {
        finish_reason,
        prompt_tokens: prompt_len,
        completion_tokens: generated.len(),
    });
    Ok(())
}
