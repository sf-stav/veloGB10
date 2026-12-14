//! DFlash2 lanes: tree step, chain step, sampled and rejection-sampled variants.
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

/// Per-step DWarp-v1 adaptive verify action (SPMD-identical across all TP ranks).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DwarpAction {
    /// Linear chain verify of width `M` (`1` anchor + `M - 1` drafts).
    Chain(usize),
    /// CUDA-graphed 2-branch Pivot-Tree verify: `[anchor, A1..A_{a_len}, B1..B_{b_len}]`
    /// where `b_len = n - 1 - a_len` (e.g. Tree-6: `n=6, a_len=3`; Tree-8: `n=8, a_len=4`).
    Tree2 { n: usize, a_len: usize },
}

/// Disjoint RNG domains for lossless 2-stage without-replacement Pivot-Tree sampling (`T > 0`).
const RNG_DOM_DF2_TREE_B1: u64 = 0x4446_3254_5245_4231;
const RNG_DOM_DF2_TREE_SELB: u64 = 0x4446_3254_5245_5342;
const RNG_DOM_DF2_TREE_ACCB: u64 = 0x4446_3254_5245_4142;

/// Deterministic SPMD-safe DWarp adaptive verify selector (`--df2-adapt on`, `--df2-tree-adapt on`).
/// Maximizes expected `E[tau(action)] / cost_ms(profile, action, pos)` over:
///   - Chains: `M in {3, 4, 5, 6, 8, 12, 16}` (`B=16`) or `{3, 4, 5, 6, 8}` (`B=8`)
///   - Optional 2-Branch Pivot-Trees (`allow_tree2`): `Tree-6` (`a_len=3, b_len=2`) and `Tree-8` (`a_len=4, b_len=3`)
/// `profile = (fixed_ms, ms_per_exp, attn_8k_ms)` is derived deterministically from `(tp_world,
/// avg_moe_bpw, kv_cache_kind)` so all TP ranks make bit-identical action choices up to 256K ctx.
/// `cal_scale` is the SPMD-identical online calibration multiplier (`a0_real / p0_pred` EMA clamped
/// to `[0.85, 1.03]`), automatically aligning BF16-trained `conf_head` to quantized targets.
pub fn dwarp_pick_action_prof_ex(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
    pass2: bool,
) -> DwarpAction {
    dwarp_pick_action_prof_full(
        conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale, pass2, None, false,
    )
}

pub fn dwarp_pick_action_prof_full(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
    pass2: bool,
    moe_budget_cap: Option<usize>,
    relaxed_accept: bool,
) -> DwarpAction {
    let cands: &[usize] = if block >= 16 { &[3, 4, 5, 6, 8, 12, 16] } else { &[3, 4, 5, 6, 8] };
    let cal_hi = if relaxed_accept { 1.35f32 } else { 1.03f32 };
    let cal = cal_scale.clamp(0.85, cal_hi);
    let (fixed_ms, ms_per_exp, attn_8k_ms) = profile;
    // Physical 256-expert top-8 MoE active-expert model + true linear KV context scaling up to 256K:
    //   E_active(M) = 256 * (1 - (248/256)^M)
    // When `--moe-budget` is active, distinct active experts are capped at `moe_budget_cap`,
    // making wider verify blocks (`M=6..8`) dramatically cheaper per token!
    let cost_ms = |m: usize, tree_overhead: f32| -> f32 {
        let mut e_act = 256.0f32 * (1.0f32 - (248.0f32 / 256.0f32).powi(m as i32));
        if let Some(cap) = moe_budget_cap {
            e_act = e_act.min(cap as f32);
        }
        let col_overhead = if moe_budget_cap.is_some() { 0.35f32 * (m as f32) } else { 0.0f32 };
        let attn = attn_8k_ms * (pos as f32 / 8192.0f32).min(32.0f32) * (m as f32 / 8.0f32);
        fixed_ms + e_act * ms_per_exp + col_overhead + attn + tree_overhead
    };
    let mut best_act = DwarpAction::Chain(cands[0].min(block).max(2));
    let mut best_score = -1.0f32;
    for &m in cands {
        if m > block { continue; }
        let n_d = (m - 1).min(conf_probs.len());
        let mut surv = 1.0f32;
        let mut e_tau = 1.0f32;
        for &p in conf_probs.iter().take(n_d) {
            surv *= (p * cal).clamp(0.0, 1.0);
            e_tau += surv;
        }
        let score = e_tau / cost_ms(m, 0.0);
        if score > best_score {
            best_score = score;
            best_act = DwarpAction::Chain(m);
        }
    }
    if allow_tree2 && !conf_probs.is_empty() && rem_q >= 0.08 && max_alt_q >= 0.08 {
        let p0 = (conf_probs[0] * cal).clamp(0.0, 1.0);
        let r2 = (max_alt_q / rem_q.max(1e-6)).clamp(0.0, 1.0);
        let p_b1_cond = (0.75f32 * r2).clamp(0.0, 0.75);
        // Pass-2 runs a real tiny B=4 DWarp forward conditioned on B1+commit_embed (higher cont accuracy
        // at small extra draft latency ~0.5-1.1 ms); Pass-1 reuses Pass-1 hp_f32/out_ids (~0.15 ms).
        let b_cont_disc = if pass2 { 0.96f32 } else { 0.85f32 };
        let tree_oh = if pass2 { (fixed_ms * 0.055f32).clamp(0.45, 1.40) } else { 0.15f32 };
        for &(n, a_len) in &[(6usize, 3usize), (8usize, 4usize)] {
            let b_len = n - 1 - a_len;
            if a_len > conf_probs.len() || n > block { continue; }
            let mut surv_a = 1.0f32;
            let mut e_tau_a = 1.0f32;
            for &p in conf_probs.iter().take(a_len) {
                surv_a *= (p * cal).clamp(0.0, 1.0);
                e_tau_a += surv_a;
            }
            let mut surv_b = 1.0f32;
            let mut e_tau_b = 1.0f32;
            for &p in conf_probs.iter().skip(1).take(b_len.saturating_sub(1)) {
                surv_b *= (b_cont_disc * p * cal).clamp(0.0, 1.0);
                e_tau_b += surv_b;
            }
            let e_tau = e_tau_a + (1.0f32 - p0) * p_b1_cond * e_tau_b;
            let score = e_tau / cost_ms(n, tree_oh);
            if score > best_score {
                best_score = score;
                best_act = DwarpAction::Tree2 { n, a_len };
            }
        }
    }
    best_act
}

pub fn dwarp_pick_action_prof(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
) -> DwarpAction {
    dwarp_pick_action_prof_ex(conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale, false)
}

/// SPMD-identical Dual-Block `B=8` / `B=16` burst latch update.
/// Promotes `B=8 -> B=16` on strong acceptance (`nacc >= 5`) or high-confidence lookahead;
/// demotes `B=16 -> B=8` immediately once the burst ends (`nacc < 5` and not `M=12/16`).
#[inline]
fn dwarp_next_burst_b16(
    was_b16: bool,
    nacc: usize,
    conf_probs: Option<&[f32]>,
    cal_scale: f32,
    action: DwarpAction,
) -> bool {
    if crate::dflash2::block() < 16 || !crate::dflash2::dwarp_dual_block_enabled() {
        return false;
    }
    if !was_b16 {
        if nacc >= 5 {
            return true;
        }
        if let Some(cp) = conf_probs {
            let cal = cal_scale.clamp(0.85, 1.03);
            if cp.len() >= 7 && cp[0] * cal >= 0.85 && cp[5] * cal >= 0.55 {
                return true;
            }
        }
        false
    } else {
        nacc >= 5 || matches!(action, DwarpAction::Chain(m) if m >= 12)
    }
}

/// Default-profile (`Asym-TFQ5-3.00bpw` + `k8v4`) wrapper around `dwarp_pick_action_prof`.
pub fn dwarp_pick_action_cal(
    conf_probs: &[f32],
    block: usize,
    tp_world: usize,
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
) -> DwarpAction {
    let profile = match tp_world {
        1 => (19.3f32, 0.265f32, 5.2f32),
        2 => (14.0f32, 0.165f32, 3.4f32),
        3 | 4 => (12.6f32, 0.098f32, 2.6f32),
        _ => (10.9f32, 0.088f32, 2.1f32),
    };
    dwarp_pick_action_prof(conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale)
}

/// Uncalibrated (`cal_scale = 1.0`) wrapper around `dwarp_pick_action_cal`.
pub fn dwarp_pick_action(
    conf_probs: &[f32],
    block: usize,
    tp_world: usize,
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
) -> DwarpAction {
    dwarp_pick_action_cal(conf_probs, block, tp_world, pos, allow_tree2, rem_q, max_alt_q, 1.0)
}

/// Chain-only wrapper around `dwarp_pick_action_cal` (used when Pivot-Tree is disabled).
pub fn dwarp_pick_verify_width(conf_probs: &[f32], block: usize, tp_world: usize, pos: usize) -> usize {
    match dwarp_pick_action_cal(conf_probs, block, tp_world, pos, false, 0.0, 0.0, 1.0) {
        DwarpAction::Chain(m) => m,
        DwarpAction::Tree2 { n, .. } => n,
    }
}

/// Build the DWarp-v1 Carry-Over Draft Edit tail according to `--df2-edit off|auto|on`.
fn dwarp_carry_tail_for_step(
    drafts: &[u32],
    nacc: usize,
    bonus: u32,
    cand_tok: Option<&[u32]>,
    cand_q: Option<&[f32]>,
    sel_k: usize,
) -> Vec<u32> {
    if nacc + 1 >= drafts.len() {
        return Vec::new();
    }
    match crate::dflash2::dwarp_edit_mode() {
        crate::dflash2::DwarpEditMode::Off => Vec::new(),
        crate::dflash2::DwarpEditMode::On => drafts[nacc + 1..].to_vec(),
        crate::dflash2::DwarpEditMode::Auto => {
            if let Some(ct) = cand_tok {
                let row0 = nacc * sel_k;
                if row0 + sel_k <= ct.len() {
                    let row = &ct[row0..row0 + sel_k];
                    if let Some(pos) = row.iter().take(4).position(|&t| t == bonus) {
                        let q_ok = cand_q.map_or(true, |cq| cq.get(row0 + pos).copied().unwrap_or(0.0) >= 0.05);
                        if q_ok {
                            return drafts[nacc + 1..].to_vec();
                        }
                    }
                }
            } else if drafts.get(nacc).copied() == Some(bonus) {
                return drafts[nacc + 1..].to_vec();
            }
            Vec::new()
        }
    }
}

/// Process-wide lightweight adaptive-depth histogram + live slot-0 calibration telemetry.
static ADAPT_HIST: [std::sync::atomic::AtomicU64; 17] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static ADAPT_P0_MILLI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_A0_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_T6: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_T8: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B_RESCUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B8: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B16: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_PASS2: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_adapt_telemetry(
    action: DwarpAction,
    conf_probs: Option<&[f32]>,
    nacc: usize,
    b_rescued: bool,
    cal_scale: f32,
    eff_block: usize,
    used_pass2: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    match action {
        DwarpAction::Chain(m_ver) => {
            if m_ver < ADAPT_HIST.len() {
                ADAPT_HIST[m_ver].fetch_add(1, Relaxed);
            }
        }
        DwarpAction::Tree2 { n: 6, .. } => { ADAPT_T6.fetch_add(1, Relaxed); }
        DwarpAction::Tree2 { .. } => { ADAPT_T8.fetch_add(1, Relaxed); }
    }
    if b_rescued {
        ADAPT_B_RESCUES.fetch_add(1, Relaxed);
    }
    if eff_block >= 16 {
        ADAPT_B16.fetch_add(1, Relaxed);
    } else {
        ADAPT_B8.fetch_add(1, Relaxed);
    }
    if used_pass2 {
        ADAPT_PASS2.fetch_add(1, Relaxed);
    }
    if let Some(cp) = conf_probs {
        if let Some(&p0) = cp.first() {
            ADAPT_P0_MILLI.fetch_add((p0.clamp(0.0, 1.0) * 1000.0) as u64, Relaxed);
        }
    }
    // Track slot-0 Branch-A acceptance calibration (b_rescued implies A1 rejected).
    if nacc > 0 && !b_rescued {
        ADAPT_A0_HITS.fetch_add(1, Relaxed);
    }
    let st = ADAPT_STEPS.fetch_add(1, Relaxed) + 1;
    if st % 50 == 0 {
        let p0_avg = ADAPT_P0_MILLI.load(Relaxed) as f64 / (st as f64 * 1000.0);
        let a0_avg = ADAPT_A0_HITS.load(Relaxed) as f64 / st as f64;
        crate::reprintln!(
            "[df2-adapt] steps={} hist[M3={} M4={} M5={} M6={} M8={} M12={} M16={} T6={} T8={}] B8={} B16={} p2={} b_rescue={} p0_pred={:.3} a0_real={:.3} cal={:.3}",
            st,
            ADAPT_HIST[3].load(Relaxed), ADAPT_HIST[4].load(Relaxed),
            ADAPT_HIST[5].load(Relaxed), ADAPT_HIST[6].load(Relaxed),
            ADAPT_HIST[8].load(Relaxed), ADAPT_HIST[12].load(Relaxed),
            ADAPT_HIST[16].load(Relaxed),
            ADAPT_T6.load(Relaxed), ADAPT_T8.load(Relaxed),
            ADAPT_B8.load(Relaxed), ADAPT_B16.load(Relaxed), ADAPT_PASS2.load(Relaxed),
            ADAPT_B_RESCUES.load(Relaxed),
            p0_avg, a0_avg, cal_scale
        );
    }
}

/// Compute softmax root probabilities over level-0 selector scores (greedy lane) to extract
/// `(q_a1, rem_q, best_alt_tok, max_alt_q)` strictly before running Branch B.
fn greedy_root_alt_stats(a1: u32, ids: &[u32], scores: &[f32]) -> (f32, f32, Option<u32>, f32) {
    let n = ids.len().min(scores.len());
    if n < 2 { return (1.0, 0.0, None, 0.0); }
    let mut mx = f32::NEG_INFINITY;
    for &s in &scores[..n] { if s > mx { mx = s; } }
    if !mx.is_finite() { return (1.0, 0.0, None, 0.0); }
    let mut exps = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for &s in &scores[..n] {
        let e = (s - mx).exp();
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() { return (1.0, 0.0, None, 0.0); }
    let inv = 1.0f32 / sum;
    let mut q_a1 = 0.0f32;
    let mut rem_q = 0.0f32;
    let mut best_alt: Option<u32> = None;
    let mut max_alt_q = 0.0f32;
    for k in 0..n {
        let p = exps[k] * inv;
        let t = ids[k];
        if t == a1 {
            q_a1 += p;
        } else {
            rem_q += p;
            if p > max_alt_q {
                max_alt_q = p;
                best_alt = Some(t);
            }
        }
    }
    (q_a1, rem_q, best_alt, max_alt_q)
}

impl BatchScheduler {
    /// SPMD-identical live `conf_head` calibration scale (`a0_real / p0_pred` slow EMA, clamped to `[0.85, 1.03]`).
    #[inline]
    pub(super) fn dwarp_cal_scale(&self) -> f32 {
        (self.dwarp_cal_a0 / self.dwarp_cal_p0.max(1e-3)).clamp(0.85, 1.03)
    }

    /// SPMD-identical online calibration update + telemetry after a DWarp adaptive verify step.
    #[inline]
    fn dwarp_note_step(&mut self, action: DwarpAction, conf_probs: Option<&[f32]>, nacc: usize,
                       b_rescued: bool, eff_block: usize, used_pass2: bool) {
        if let Some(&p0) = conf_probs.and_then(|cp| cp.first()) {
            let a0_hit = if nacc > 0 && !b_rescued { 1.0f32 } else { 0.0f32 };
            self.dwarp_cal_p0 = self.dwarp_cal_p0 * 0.996 + p0.clamp(0.0, 1.0);
            self.dwarp_cal_a0 = self.dwarp_cal_a0 * 0.996 + a0_hit;
        }
        self.df2_ema_yield = self.df2_ema_yield * 0.95 + (nacc as f32 + 1.0) * 0.05;
        let cal = self.dwarp_cal_scale();
        record_adapt_telemetry(action, conf_probs, nacc, b_rescued, cal, eff_block, used_pass2);
    }
    /// One DFlash2 speculative-decoding step for lane `i` (greedy). The round is the DRAFT source
    /// (S4F: trunk taps → fc/hidden_norm → 5-layer block pass → borrowed LM head → top-16 →
    /// selector chain → 7 draft tokens); the verify is the trunk's M=8 chain verify with the
    /// k_verify≡8 constant (the S2F fold). Accept = longest argmax prefix; rejected drafts are
    /// FREE losslessness (the emitted stream is the target's argmax at every position).
    ///
    /// Ring bookkeeping (the S4F round contract): `nprev == lane.pos == main_pos` at entry — the
    /// ring holds the taps of positions 0..main_pos-1; the anchor (last_tok, at position
    /// main_pos-1... see the invariant note) is the block input, NOT a ctx row. The trunk verify
    /// captures the fed span's taps (cols [0,8) of the sink staging, stream-ordered with the
    /// verify); `inject_dev(nacc+1)` then advances the ring by the accepted span, so the invariant
    /// holds at the next step. The drafter's ring KV is drafter-private (never aliases trunk
    /// slots — the probe asserts the pointer ranges).
    ///
    /// Emits the accepted drafts + bonus, advancing the lane by nacc+1. Returns true if finished.
    /// PLAN/25 Phase 1 — the DF2 TREE lane (opt-in `--spec-source dflash2-tree`, greedy v0).
    /// The selector round already computes a top-16 candidate table for each of the 7 levels in
    /// its single block forward; the chain is one walk through it. This lane walks a SECOND
    /// chain (best per-level candidate that the walk did not pick) and verifies BOTH as a
    /// 15-node tree: per-node KV paths (`verify_forward_topo`), per-node target argmax,
    /// longest root-path accept (lossless — every emitted token is a target argmax token).
    /// Commit: GDN checkpoint of the accepted leaf (per-column ckpts written by the topo
    /// verify), the ring staging compacted to the accepted path (`compact_staging`), then the
    /// standing `inject_dev`. The chain lane (`df2_lane_step`) is untouched when this mode is off.
    pub(super) fn df2_tree_step(&mut self, i: usize) -> bool {
        const LEVELS: usize = 7;
        // DF2 block-16 x tree is REFUSED, loudly: the tree verifies `1 + LEVELS + nb` nodes with
        // nb <= LEVELS, i.e. up to 15 columns at block 8. At block 16 the same shape is
        // `1 + 15 + 15 = 31` columns, which exceeds `gpu::MAX_VERIFY = 16` — the verify would fall
        // to the prefill dequant path (silently wrong work) or overrun the checkpoint region.
        // Never truncate branch B silently to make it fit; the combination is unsupported until
        // the checkpoint/verify width is raised deliberately.
        assert_eq!(crate::dflash2::block(), 8,
            "df2 block-16 x dflash2-tree is unsupported: the tree needs up to 31 verify columns              (1 + 15 + 15) but MAX_VERIFY is 16. Refusing rather than truncating branch B. \
             Serve block 16 with --spec-source dflash2 (chain) or use the tree at --df2-block 8.");
        assert_eq!(LEVELS, crate::dflash2::levels(),
            "df2 tree LEVELS {} != live levels {}", LEVELS, crate::dflash2::levels());
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let ckpt = self.mtp_snapshot_slot;   // per-column GDN checkpoint base (MAX_VERIFY slots)
        // /health (the tree rider): the tree step is otherwise invisible to the step ring (the
        // chain lanes' note_step sites do not cover this path), so a tree-served turn showed
        // `mode: none` with zero samples while the NEXT turn's MTP window mislabelled the mode.
        crate::tel::note_step();
        // Lazy arm: schedulers not built through `with_df2` (the lossless probe) still get the
        // WIDE tap sink on the first tree step — it must be on the trunk BEFORE the verify's
        // capture D2Ds run. One Option test per step.
        if self.df2_sink_tree.is_none() {
            let ws = std::sync::Arc::new(
                crate::dflash2::capture::Df2TapSink::new_cols(self.gpu.dev(), crate::gpu::MAX_VERIFY));
            self.gpu.set_df2_capture_tree(ws.clone());
            self.df2_sink_tree = Some(ws);
        }
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();

        // ---- Draft: the S4F round exactly as the chain runs it (graph when captured). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let (drafts, full_out): (Vec<u32>, Option<crate::dflash2::round::Df2RoundOut>) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            if dump_on {
                // Coverage-trace mode keeps the eager FULL round (its op sequence is what the
                // TP node mirrors and the dump parity harness expects).
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                let toks = o.tokens.clone();
                (toks, Some(o))
            } else {
                // Serving path: the CAPTURED graph (the chain lane's round) + one 448 B dtoh for
                // the top-16 candidate table the B branch ranks from — the full round's ~640 KB
                // h_final readback stays out of the serving step.
                let mk_out = |cand: Vec<u32>| crate::dflash2::round::Df2RoundOut {
                    tokens: Vec::new(), candidates: cand, unary: Vec::new(), scores: Vec::new(),
                    h_final: Vec::new(), layer_hiddens: Vec::new(), logits: None, hp: None,
                    stage_ms: None,
                };
                if df2.round_graph.is_some() {
                    let toks = df2.draft_round_graph(committed_tok).expect("df2 draft_round_graph");
                    let cand = df2.candidate_table().expect("df2 candidate_table");
                    (toks, Some(mk_out(cand)))
                } else {
                    let toks = df2.draft_round_dev(committed_tok).expect("df2 draft_round");
                    let cand = df2.candidate_table().expect("df2 candidate_table");
                    (toks, Some(mk_out(cand)))
                }
            }
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Build the tree: chain A + branch B (best per-level alternate by selector q). ----
        // candidate table layout: [level][16] (token, q); the walk's own chain pick per level is
        // `drafts[j]`. Branch B takes, per level, the highest-q candidate that is neither the
        // chain pick at that level nor any B pick so far (dedupe keeps the tree duplicate-free).
        // The candidate table rides out with the FULL round (head-logit rank order per level —
        // the same table the Phase-0 c_k curves measured). Branch B takes, per level, the
        // highest-ranked candidate that is neither the walk's pick at that level nor any B pick
        // so far (dedupe keeps the tree duplicate-free).
        let cand_tok: Vec<u32> = full_out.as_ref()
            .map(|o| o.candidates.clone())
            .expect("df2-tree: the full round must carry the candidate table");
        let mut b_toks: Vec<u32> = Vec::with_capacity(LEVELS);
        for j in 0..LEVELS {
            let row_t = &cand_tok[j * 16..(j + 1) * 16];
            let mut best: Option<u32> = None;
            for c in 0..16 {
                let t = row_t[c];
                if t == drafts[j] || b_toks.contains(&t) { continue; }
                best = Some(t);
                break;
            }
            match best { Some(t) => b_toks.push(t), None => break }
        }
        let nb = b_toks.len();
        let n = 1 + drafts.len() + nb;             // root + A + B
        let mut tokens: Vec<u32> = Vec::with_capacity(n);
        tokens.push(committed_tok);
        tokens.extend_from_slice(&drafts);
        tokens.extend_from_slice(&b_toks);
        let mut parent: Vec<i32> = vec![-1i32; n];
        for c in 1..=drafts.len() { parent[c] = c as i32 - 1; }
        if nb > 0 { parent[1 + drafts.len()] = 0; } // B rooted at the committed token
        for k in 1..nb { parent[1 + drafts.len() + k] = (drafts.len() + k) as i32; }

        // ---- Verify the tree (per-node KV paths + per-node argmax). ----
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let verify_t0 = std::time::Instant::now();
        let topo = self.gpu.topo_from_parent(&parent, main_pos);
        let (preds, vout) = self.gpu.verify_forward_topo(
            &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos, Some(ckpt),
            penalty, Some(&topo));
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Accept walk: follow the target argmax down the tree (mtp_tree_step rule). ----
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for c in 1..n { children[parent[c] as usize].push(c); }
        let mut path = vec![0usize];
        let mut emitted: Vec<u32> = Vec::new();
        let mut cur = 0usize;
        loop {
            let want = preds[cur];
            emitted.push(want);
            match children[cur].iter().copied().find(|&c| tokens[c] == want) {
                Some(c) => { path.push(c); cur = c; }
                None => break,
            }
        }
        let nacc = path.len() - 1;
        let leaf = *path.last().unwrap();

        // ---- Telemetry: did the B branch actually earn its verify width? (greedy v0 has no
        // other visibility -- the serving A/B showed tree = chain tok/s; this one line says
        // whether that is "rescue rate ~ 0, chain never derails" or "tree never engaged".) ----
        self.df2_tree_stat_steps += 1;
        self.df2_tree_stat_nodes += n as u64;
        self.df2_tree_stat_drafts += drafts.len() as u64;   // FIX1 #76: engagement side
        self.df2_tree_stat_accepted += nacc as u64;
        if leaf >= 1 + drafts.len() { self.df2_tree_stat_rescues += 1; }
        if self.df2_tree_stat_steps % 50 == 0 {
            let resc = self.df2_tree_stat_rescues as f64
                / self.df2_tree_stat_steps.max(1) as f64 * 100.0;
            let width = self.df2_tree_stat_nodes as f64 / self.df2_tree_stat_steps.max(1) as f64;
            crate::reprintln!("[df2-tree] steps={} b_rescue={:.1}% avg_nodes={:.1} (chain equivalent {})",
                      self.df2_tree_stat_steps, resc, width, LEVELS + 1);
            // (/health: the tree window now publishes EVERY step at the emit point below —
            // FIX1 #76 — so mode == "dflash2-tree" is live mid-request, not at step 50.)
        }

        // ---- Commit: compact the accepted path's KV into sequential slots [main_pos..). The topo
        // ---- verify writes per-COLUMN slots (main_pos+c); a path that crossed into the B branch
        // ---- leaves accepted tokens at scattered slots, and the next verify reads this span
        // ---- DIRECTLY (dd<0 → slot r) — without the compaction its prefix context is corrupted.
        // ---- Identity short-circuit inside: a pure A-chain accept (the common case) is a no-op.
        {
            let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
        }
        // ---- Adopt the leaf's GDN checkpoint (the topo verify wrote per-column ckpts).
        if leaf != n - 1 { self.gpu.copy_gdn_slot(&self.state, ckpt + leaf, phys); }
        self.record_decode_ring_ckpts_path(phys, main_pos, &path, ckpt);

        // ---- Ring: gather the accepted path's taps (wide tree sink -> ring order), then the
        // ---- standing inject. nacc+1 <= BLOCK always (one branch's depth).
        {
            let wide = self.df2_sink_tree.as_ref()
                .expect("dflash2-tree: wide tap sink not armed");
            let df2 = self.df2.as_mut().unwrap();
            df2.sync_staging_from_wide(wide, &path).expect("df2 sync_staging_from_wide");
            df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
        }
        self.pool.release_bf16(vout, h * n);

        // ---- Emit accepted + bonus (the standing EOS/max_new discipline). ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for k in 0..nacc {
            if generated + new_toks.len() >= max_new { break; }
            new_toks.push(emitted[k]);
            if eos.contains(&emitted[k]) && !ignore_eos && generated + new_toks.len() >= min_new { hit_eos = true; break; }
        }
        if !hit_eos && generated + new_toks.len() < max_new {
            new_toks.push(emitted[nacc]);
            if eos.contains(&emitted[nacc]) && !ignore_eos && generated + new_toks.len() >= min_new { hit_eos = true; }
        }
        let emit_count = new_toks.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &new_toks {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            if !finished {
                lane.last_tok = emitted[nacc];
                lane.pos = main_pos + nacc + 1;
                lane.mtp_pos = main_pos + nacc;
            } else {
                lane.df2_stale = true;
            }
        }
        self.mtp.record_step(drafts.len() as u64, nacc as u64, emit_count as u64);
        // FIX1 #76: the tree's engagement numbers publish EVERY step here (emit_count is the one
        // value not known before the emit loop). Watermark, not %50: a short request must still
        // light up velogb10_spec_*.
        self.df2_tree_stat_emitted += emit_count as u64;
        if self.df2_tree_stat_steps != self.df2_tree_stat_published {
            self.df2_tree_stat_published = self.df2_tree_stat_steps;
            crate::tel::publish_df2_tree(self.df2_tree_stat_steps, self.df2_tree_stat_drafts,
                                         self.df2_tree_stat_accepted, self.df2_tree_stat_emitted,
                                         self.df2_tree_stat_nodes, self.df2_tree_stat_rescues);
        }
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        finished
    }

    pub(super) fn df2_lane_step(&mut self, i: usize) -> bool {
        crate::tel::note_step();   // A.2: per-step interval for the status route (lock-free)
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        // Snapshot lane state into locals (avoids holding &mut self.lanes across GPU calls).
        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        let was_b16: bool = self.lanes[i].as_ref().unwrap().df2_burst_b16;

        // ---- Draft: the S4F round (Dual-Block B=8/B=16 + Conditional edit_proj graphs). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let req_eff_block = if crate::dflash2::block() >= 16
            && crate::dflash2::dwarp_dual_block_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && self.df2.as_ref().is_some_and(|d| d.has_dual_b8())
            && !was_b16
        {
            8
        } else {
            crate::dflash2::block()
        };
        let (drafts, full_out, conf_probs, auto_cands, l0_scores, has_pass2): (
            Vec<u32>,
            Option<crate::dflash2::round::Df2RoundOut>,
            Option<Vec<f32>>,
            Option<Vec<u32>>,
            Option<(Vec<u32>, Vec<f32>)>,
            bool,
        ) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(0.0, 1.0, &carry_tail);
            let (toks, fo) = if dump_on {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                (o.tokens.clone(), Some(o))
            } else if df2.round_graph.is_some() {
                (df2.draft_round_graph_ex(committed_tok, req_eff_block).expect("df2 draft_round_graph"), None)
            } else {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                (df2.draft_round_dev(committed_tok).expect("df2 draft_round"), None)
            };
            let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                df2.dwarp_conf_probs_n(toks.len())
            } else {
                None
            };
            let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto && fo.is_none() {
                df2.candidate_table().ok()
            } else {
                None
            };
            let l0 = if crate::dflash2::dwarp_tree_adapt_enabled() && !dump_on && cp.is_some() {
                df2.level0_scores().ok()
            } else {
                None
            };
            let hp2 = crate::dflash2::dwarp_tree_pass2_enabled() && df2.has_pass2_b4();
            (toks, fo, cp, ac, l0, hp2)
        };
        let eff_block = drafts.len() + 1;
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Adaptive verify action (Chain M or CUDA-graphed 2-branch Pivot-Tree, SPMD-identical). ----
        let (q_a1, rem_q, best_alt_tok, max_alt_q) = match (&l0_scores, drafts.first()) {
            (Some((ids, sc)), Some(&a1)) => greedy_root_alt_stats(a1, ids, sc),
            _ => (1.0, 0.0, None, 0.0),
        };
        let allow_tree2 = crate::dflash2::dwarp_tree_adapt_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && best_alt_tok.is_some()
            && q_a1 <= 0.90
            && rem_q >= 0.08
            && max_alt_q >= 0.08
            && drafts.len() >= 4;
        let cal_scale = self.dwarp_cal_scale();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let action = match &conf_probs {
            Some(cp) => dwarp_pick_action_prof_full(
                cp, eff_block, cost_prof, eff_pos,
                allow_tree2 && !relax_on, rem_q, max_alt_q, cal_scale, has_pass2,
                moe_bgt, relax_on,
            ),
            None => DwarpAction::Chain(1 + drafts.len()),
        };

        let verify_t0 = std::time::Instant::now();
        let cov_on = self.cov_trace && !has_penalty;

        let (preds, verify_width, v_drafts, nacc, bonus, accepted_toks, b_rescued, cov_tgt) = match action {
            DwarpAction::Tree2 { n, a_len } => {
                let b_len = n - 1 - a_len;
                let b_cont = b_len - 1;
                let b1 = best_alt_tok.expect("tree2 b1");
                let b_tail = if has_pass2 {
                    self.df2.as_mut().unwrap()
                        .pass2_branch_b_greedy(committed_tok, b1, b_cont)
                        .expect("df2 pass2_branch_b_greedy")
                } else {
                    self.df2.as_mut().unwrap()
                        .walk_branch_b_greedy(b1, b_cont)
                        .expect("df2 walk_branch_b_greedy")
                };
                let mut tokens = Vec::with_capacity(n);
                tokens.push(committed_tok);
                tokens.extend_from_slice(&drafts[..a_len]);
                tokens.push(b1);
                tokens.extend_from_slice(&b_tail[..b_cont]);
                let penalty = self.make_penalty_tree2(
                    i, &drafts[..a_len], b1, &b_tail[..b_cont],
                    rep_pen, presence_pen, freq_pen, has_penalty);
                let (preds, vout) = self.gpu.verify_forward_tree2(
                    &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty, a_len);
                // Exact tree argmax accept walk (100% lossless greedy parity).
                let mut path: Vec<usize> = vec![0];
                let mut emitted_t: Vec<u32> = Vec::with_capacity(a_len.max(b_len) + 1);
                let mut b_resc = false;
                let want0 = preds[0];
                emitted_t.push(want0);
                if want0 == drafts[0] {
                    path.push(1);
                    for j in 1..a_len {
                        let w = preds[j];
                        emitted_t.push(w);
                        if w == drafts[j] { path.push(j + 1); } else { break; }
                    }
                    if path.len() - 1 == a_len { emitted_t.push(preds[a_len]); }
                } else if want0 == b1 {
                    b_resc = true;
                    path.push(1 + a_len);
                    for k in 0..b_cont {
                        let col = 1 + a_len + k;
                        let w = preds[col];
                        emitted_t.push(w);
                        if w == b_tail[k] { path.push(col + 1); } else { break; }
                    }
                    if path.len() - 1 == b_len { emitted_t.push(preds[n - 1]); }
                }
                let nacc = path.len() - 1;
                let leaf = *path.last().unwrap();
                let bonus = *emitted_t.last().unwrap();
                let accepted_toks = emitted_t[..nacc].to_vec();
                if conf_probs.is_some() {
                    self.dwarp_note_step(action, conf_probs.as_deref(), nacc, b_resc, eff_block, has_pass2);
                }
                // Compact KV on Branch B rescue (identity no-op on Branch A), restore GDN/PLE, sync taps.
                let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
                self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
                if leaf != n - 1 {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                }
                self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
                {
                    let sink = self.df2_sink.as_ref().expect("df2 sink");
                    let df2 = self.df2.as_mut().unwrap();
                    df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * n);
                (preds, n, n - 1, nacc, bonus, accepted_toks, b_resc, None)
            }
            DwarpAction::Chain(m_ver) => {
                let v_drafts = (m_ver - 1).min(drafts.len());
                let mut verify_input = Vec::with_capacity(1 + v_drafts);
                verify_input.push(committed_tok);
                verify_input.extend_from_slice(&drafts[..v_drafts]);
                let penalty = self.make_penalty_drafts(
                    i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
                // PLAN/25 Phase 0 (cov_on): keep the verify logits and derive preds + the per-column
                // target top-4/p1/top1−top2 margin host-side (the bench_accept readback; the eager core
                // is exactly what the E13 graph captures, so preds are identical to the non-dump path).
                let (preds, vout, cov_tgt, relax_res) = if cov_on {
                    let (logits, vout) = self.gpu.verify_forward_keep_logits(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot));
                    let n = verify_input.len();
                    let vocab = self.gpu.cfg().vocab_size;
                    let lg_f32: Vec<f32> = match logits {
                        crate::gpu::VerifyLogits::B16(lg) => {
                            let v: Vec<half::bf16> = self.gpu.dev().dtoh_sync_copy(&lg).unwrap();
                            self.pool.release_bf16(lg, vocab * n);
                            v.iter().map(|x| x.to_f32()).collect()
                        }
                        crate::gpu::VerifyLogits::F32(lg) => {
                            let v: Vec<f32> = self.gpu.dev().dtoh_sync_copy(&lg).unwrap();
                            self.pool.release(lg, vocab * n);
                            v
                        }
                    };
                    let mut preds = Vec::with_capacity(n);
                    let (mut tids, mut tlog) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
                    let (mut tp1, mut tmar) = (Vec::with_capacity(n), Vec::with_capacity(n));
                    for c in 0..n {
                        let (ids, vals, p1, margin) = crate::dflash2::stepdump::tgt_topk_host(
                            &lg_f32[c * vocab..(c + 1) * vocab], 4);
                        preds.push(ids[0]);
                        tids.extend_from_slice(&ids); tlog.extend_from_slice(&vals);
                        tp1.push(p1); tmar.push(margin);
                    }
                    (preds, vout, Some((tids, tlog, tp1, tmar)), None)
                } else if relax_on {
                    // Phase Q4 opt-in `--spec-profile fast` relaxed greedy accept (`accept_top_k / accept_margin`)
                    // inside the CUDA-graphed `spec_verify_dist_b` + `spec_block_verify_b` path!
                    let seeds = vec![0u32; verify_input.len()];
                    let (vsample, vout) = self.gpu.verify_forward_sample_rq_dev(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot), penalty, &drafts[..v_drafts], 16,
                        0.0f32, 1usize, 1.0f32, 0.0f32, &seeds, None,
                    );
                    let (na, bn) = vsample.block_result.expect("relax_on requires block_result");
                    (Vec::new(), vout, None, Some((na, bn)))
                } else {
                    let (preds, vout) = self.gpu.verify_forward(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot), penalty);
                    (preds, vout, None, None)
                };
                // ---- Accept longest prefix (exact argmax by default, or opt-in relaxed greedy). ----
                let (nacc, bonus) = if let Some((na, bn)) = relax_res {
                    (na, bn)
                } else {
                    let mut na = 0usize;
                    while na < v_drafts && preds[na] == drafts[na] { na += 1; }
                    (na, preds[na])
                };
                if conf_probs.is_some() {
                    self.dwarp_note_step(DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false, eff_block, false);
                }
                // ---- GDN rollback on partial reject (restore the state as of the last accepted column). --
                if nacc + 1 != verify_input.len() {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + nacc, phys);
                }
                self.record_decode_ring_ckpts(phys, main_pos, nacc, snapshot);

                // ---- PLAN/25 Phase 0: the LOGGING-ONLY MTP chain (coverage capture, dump-only). ----
                let mut cov_mtp_sets: Option<(Vec<u32>, Vec<f32>)> = None;
                if cov_on {
                    let kc = *self.mtp_kc[phys].device_ptr();
                    let vc = *self.mtp_vc[phys].device_ptr();
                    let cur_ptr = *self.mtp_cur_hidden.as_ref().unwrap().device_ptr();
                    self.gpu.copy_hidden_col(cur_ptr, &self.mtp_h_prev[phys], 0);
                    let mut cur_tok = committed_tok as i32;
                    let mut dpos = main_pos - 1;
                    let mut mids = Vec::with_capacity(7 * 8);
                    let mut mlog = Vec::with_capacity(7 * 8);
                    for _ in 0..7 {
                        let m = self.gpu.mtp_draft_step(
                            &mut self.pool, self.mtp_cur_hidden.as_ref().unwrap(), cur_tok, dpos,
                            kc, vc, kv_stride);
                        self.gpu.copy_hidden_col(cur_ptr, &m, 0);
                        self.pool.release_bf16(m, h);
                        cur_tok = self.gpu.argmax_hidden(&mut self.pool, self.mtp_cur_hidden.as_ref().unwrap()) as i32;
                        for (t, v) in self.gpu.topk_hidden_kv(&mut self.pool, self.mtp_cur_hidden.as_ref().unwrap(), 8) {
                            mids.push(t); mlog.push(v);
                        }
                        dpos += 1;
                    }
                    cov_mtp_sets = Some((mids, mlog));
                    let n_rp = nacc + 1;
                    let rp_hidden = self.pool.get_bf16(h * n_rp);
                    let rp_ptr = *rp_hidden.device_ptr();
                    let mut rp_toks: Vec<u32> = Vec::with_capacity(n_rp);
                    self.gpu.copy_hidden_col(rp_ptr, &self.mtp_h_prev[phys], 0);
                    rp_toks.push(committed_tok);
                    self.gpu.copy_hidden_cols(rp_ptr + (h * 2) as u64, &vout, 0, nacc);
                    for k in 1..=nacc { rp_toks.push(drafts[k - 1]); }
                    self.gpu.mtp_reprime(&mut self.pool, &rp_hidden, &rp_toks, main_pos - 1, kc, vc, kv_stride);
                    self.pool.release_bf16(rp_hidden, h * n_rp);
                    self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &vout, nacc);
                }
                {
                    let df2 = self.df2.as_mut().unwrap();
                    df2.sync_staging_from_sink().expect("df2 sync staging");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * verify_input.len());
                (preds, verify_input.len(), v_drafts, nacc, bonus, drafts[..nacc].to_vec(), false, (cov_tgt, cov_mtp_sets).into())
            }
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;
        let (cov_tgt, cov_mtp_sets) = match cov_tgt {
            Some((ct, cm)) => (ct, cm),
            None => (None, None),
        };

        // ---- Emit accepted drafts + bonus, honoring EOS and max_new (the mtp_lane_step rule:
        // ---- the budget check belongs on the drafts too). ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for &d in &accepted_toks {
            if generated + new_toks.len() >= max_new { break; }
            new_toks.push(d);
            if eos.contains(&d) && !ignore_eos && generated + new_toks.len() >= min_new { hit_eos = true; break; }
        }
        if !hit_eos && generated + new_toks.len() < max_new {
            new_toks.push(bonus);
            if eos.contains(&bonus) && !ignore_eos && generated + new_toks.len() >= min_new { hit_eos = true; }
        }
        let emit_count = new_toks.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&accepted_toks);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &new_toks {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            if !finished {
                lane.last_tok = bonus;
                lane.pos = main_pos + nacc + 1;
                let ct_ref = auto_cands.as_deref().or_else(|| full_out.as_ref().map(|o| o.candidates.as_slice()));
                lane.df2_carry_tail = if b_rescued {
                    Vec::new()
                } else {
                    dwarp_carry_tail_for_step(
                        &drafts, nacc, bonus, ct_ref, None, crate::dflash2::selector_top_k())
                };
                lane.df2_burst_b16 = dwarp_next_burst_b16(was_b16, nacc, conf_probs.as_deref(), cal_scale, action);
            } else {
                lane.last_tok = *new_toks.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
                lane.df2_carry_tail.clear();
                lane.df2_burst_b16 = false;
            }
        }

        // ---- S5F3 dump record (dump-only; the staging readback is stream-ordered after the
        // ---- verify's capture D2Ds — the verify synced before returning). ----
        if let Some(d) = self.step_dump.as_mut() {
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_width, &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            // S5F3 deep-copy-clone check: the ROUND's staging vs the SINK's staging (step 0)
            if self.df2_stat_steps == 0 {
                if let Some(df2) = self.df2.as_mut() {
                    if let Ok(rs) = df2.dump_staging() {
                        let sink_f: Vec<f32> = staging.iter().map(|x| x.to_f32()).collect();
                        let mut nd = 0.0f64; let mut dd = 0.0f64;
                        for i in 0..rs.len().min(sink_f.len()) {
                            let a = rs[i] as f64; let b = sink_f[i] as f64;
                            nd += (a - b) * (a - b); dd += b * b;
                        }
                        eprintln!("[df2-dump] STAGING CHECK step0: round-vs-sink relL2 {:.4e} (round[0..4]={:?} sink[0..4]={:?})",
                                 (nd / dd.max(1e-30)).sqrt(), &rs[..4], &sink_f[..4]);
                    }
                }
            }
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: true, realq: false,
                drafts: drafts.clone(), p_draft: Vec::new(),
                resid: preds[..7.min(preds.len())].to_vec(), bonus,
                nacc, emitted: emit_count, q_rows: vec![1.0; crate::dflash2::levels()],
                candidates: full_out.as_ref().map(|o| o.candidates.clone()).unwrap_or_default(),
                cand_q: Vec::new(),
                unary: full_out.as_ref().map(|o| o.unary.clone()).unwrap_or_default(),
                scores: full_out.as_ref().map(|o| o.scores.clone()).unwrap_or_default(),
                top20: Vec::new(), tap_ck: ck,
                hfinal_written: full_out.is_some() && self.df2_stat_steps
                    < crate::dflash2::stepdump::RAW_STEPS as u64,
                // PLAN/25 Phase 0: the target-side coverage readback + the logging-only MTP
                // chain's top-8 per position (the union instrument).
                tgt_ids: cov_tgt.as_ref().map(|(a, ..)| a.clone()).unwrap_or_default(),
                tgt_logit: cov_tgt.as_ref().map(|(_, b, ..)| b.clone()).unwrap_or_default(),
                tgt_p1: cov_tgt.as_ref().map(|(.., c, _)| c.clone()).unwrap_or_default(),
                tgt_margin: cov_tgt.as_ref().map(|(.., e)| e.clone()).unwrap_or_default(),
                mtp_ids: cov_mtp_sets.as_ref().map(|(a, _)| a.clone()).unwrap_or_default(),
                mtp_logit: cov_mtp_sets.as_ref().map(|(_, b)| b.clone()).unwrap_or_default(),
            };
            let hf = full_out.as_ref().map(|o| o.h_final.as_slice());
            d.record_df2(&rec, hf);
            // S5F3 ring rows (first RING_STEPS steps): ctx rows near C + the injected span.
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        // ---- Telemetry (df2-specific; the MTP policy's hazard curve stays MTP-only). ----
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            let step_ms = step_t0.elapsed().as_secs_f32() * 1e3;
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       drafts={:?} preds={:?} round={round_ms:.1}ms verify={verify_ms:.1}ms step={step_ms:.1}ms",
                      &drafts[..drafts.len().min(4)], &preds[..preds.len().min(4)]);
        }
        // DF2_CARRY: the ring now reflects THIS slot's committed prefix up to the lane's frontier
        // (`nprev` = the whole committed sequence: prompt + emitted). Record it so the next request
        // that reuses this slot's prefix can carry the ring. Twin of the DSpark
        // `slot_dspark_len` write in `dspark_lane_step`.
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;
        if self.df2_stat_steps % 50 == 0 {
            let acc = if self.df2_stat_drafts > 0 {
                self.df2_stat_accepted as f64 / self.df2_stat_drafts as f64 * 100.0
            } else { 0.0 };
            eprintln!("[df2] steps={} drafts={} accepted={:.1}% emitted={} tok/step={:.3}",
                      self.df2_stat_steps, self.df2_stat_drafts, acc,
                      self.df2_stat_emitted,
                      self.df2_stat_emitted as f64 / self.df2_stat_steps as f64);
        }
        // FIX1 #76 (B31's lesson, applied to the DF2 chain): publish EVERY step. The old
        // publish-inside-the-%50-guard left velogb10_spec_* at 0 for any request that finished
        // under 50 steps — exactly the owner-posture report (DFlash2 row-9 flags, b==1, ~30
        // steps). A handful of Relaxed stores against a ~70 ms step; the log cadence is unchanged.
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        finished
    }

    /// One DFlash2 speculative step for a SAMPLING lane (temperature > 0): the SAME 7 greedy
    /// drafts from the round, verified with `verify_forward_sample` under qprobs = 1.0 (S3T2 b1 —
    /// the engine's existing sampled-lane pattern; the selector-temperature lever is CLOSED, so no
    /// sampled-selector path is built), accepted by speculative rejection sampling (Leviathan et
    /// al. 2023: accept with prob min(1, p(x)/q(x)) = p(x) since q = 1; else emit the residual).
    /// Distribution-exact by construction; gated by the DFlash2 chi-square probe.
    pub(super) fn df2_lane_step_sample(&mut self, i: usize) -> bool {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let temperature = self.lanes[i].as_ref().unwrap().temperature;
        let top_k = self.lanes[i].as_ref().unwrap().top_k;
        let top_p = self.lanes[i].as_ref().unwrap().top_p;
        let min_p = self.lanes[i].as_ref().unwrap().min_p;
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        // All RNG for this step derives from one key (device column seeds + host accept draws,
        // domain-separated); the lane key advances exactly once per step.
        let step_key = self.lanes[i].as_ref().unwrap().seed;

        // ---- Draft: the S4F round (same as the greedy lane). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let (drafts, full_out, conf_probs, auto_cands): (Vec<u32>, Option<crate::dflash2::round::Df2RoundOut>, Option<Vec<f32>>, Option<Vec<u32>>) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(temperature, top_p, &carry_tail);
            let (toks, fo) = if dump_on {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                (o.tokens.clone(), Some(o))
            } else if df2.round_graph.is_some() {
                (df2.draft_round_graph(committed_tok).expect("df2 draft_round_graph"), None)
            } else {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                (df2.draft_round_dev(committed_tok).expect("df2 draft_round"), None)
            };
            let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                df2.dwarp_conf_probs()
            } else {
                None
            };
            let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto && fo.is_none() {
                df2.candidate_table().ok()
            } else {
                None
            };
            (toks, fo, cp, ac)
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Build verify input (adaptive via conf_head when enabled) + per-column device seeds. ----
        let cal_scale = self.dwarp_cal_scale();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let m_ver = match &conf_probs {
            Some(cp) => match dwarp_pick_action_prof_full(
                cp, crate::dflash2::block(), cost_prof, eff_pos,
                false, 0.0, 0.0, cal_scale, false, moe_bgt, relax_on,
            ) {
                DwarpAction::Chain(m) => m,
                DwarpAction::Tree2 { n, .. } => n,
            },
            None => 1 + drafts.len(),
        };
        let v_drafts = (m_ver - 1).min(drafts.len());
        let mut verify_input = Vec::with_capacity(1 + v_drafts);
        verify_input.push(committed_tok);
        verify_input.extend_from_slice(&drafts[..v_drafts]);
        // NUMERICS-BITWISE: row j draws exactly as the plain decode of token `generated + j` would
        // (key = the lane key advanced j times, the plain sampler's domain), and the kernel samples
        // every row from the FULL p_j (draft -1 = leaf): the coupled rule below then emits the
        // plain stream whatever the drafts or the round split.
        let bitwise = crate::exl3_forward::numerics_bitwise();
        let verify_seeds: Vec<u32> = if bitwise {
            let mut k = step_key;
            (0..verify_input.len()).map(|_| { let s = rng_u32(k, RNG_DOM_SAMPLE, 0); k = splitmix64(k); s }).collect()
        } else {
            (0..verify_input.len()).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect()
        };
        let kernel_drafts: Vec<u32> = if bitwise { vec![u32::MAX; v_drafts] } else { drafts[..v_drafts].to_vec() };
        let qprobs: Vec<f32> = vec![1.0; v_drafts];   // greedy draft = point mass (S3T2 b1)

        // ---- Verify with stochastic output (Sun Alg. 2 block verify / opt-in fast, or spec_verify_b). ----
        let penalty = self.make_penalty_drafts(i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
        let verify_t0 = std::time::Instant::now();
        let mut t20: Vec<u64> = Vec::new();
        let (vsample, vout) = self.gpu.verify_forward_sample(
            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
            Some(snapshot), penalty,
            &kernel_drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds,
            if self.cov_trace { Some(&mut t20) } else { None });
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Speculative rejection sampling accept loop (Sun Alg. 2 block verify / opt-in fast, or q = 1 token). ----
        let mut nacc = 0usize;
        let mut emitted: Vec<u32> = Vec::with_capacity(verify_input.len());
        if bitwise {
            // coupled rule: x_j ~ p_j (resid_tok of a leaf column); accept the draft iff it equals x_j
            let (e, na) = coupled_accept(&drafts[..v_drafts], &vsample.resid_tok, vsample.bonus_tok);
            emitted = e;
            nacc = na;
        } else if let Some((na, bn)) = vsample.block_result {
            emitted.extend_from_slice(&drafts[..na]);
            emitted.push(bn);
            nacc = na;
        } else {
            let mut rejected = false;
            for j in 0..v_drafts {
                let ru = rng_uniform(step_key, RNG_DOM_ACCEPT, j);
                if ru < vsample.p_of_draft[j] {
                    emitted.push(drafts[j]);
                    nacc += 1;
                } else {
                    emitted.push(vsample.resid_tok[j]);
                    rejected = true;
                    break;
                }
            }
            if !rejected { emitted.push(vsample.bonus_tok); }
        }
        if conf_probs.is_some() {
            self.dwarp_note_step(
                DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false,
                crate::dflash2::block(), false);
        }

        // ---- GDN rollback on partial reject. ----
        if nacc + 1 != verify_input.len() {
            self.gpu.copy_gdn_slot(&self.state, snapshot + nacc, phys);
        }
        self.record_decode_ring_ckpts(phys, main_pos, nacc, snapshot);
        // ---- Inject the accepted span's taps (same as the greedy lane). ----
        {
            let df2 = self.df2.as_mut().unwrap();
            // S5F3 fix: copy the sink's LIVE staging into the round before the inject (the
            // attach-time deep copy never saw the trunk's captures — the draft-parity root
            // cause). The verify synced the capture before returning.
            df2.sync_staging_from_sink().expect("df2 sync staging");
            df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
        }
        self.pool.release_bf16(vout, h * verify_input.len());


        // ---- Emit accepted tokens + replacement/bonus, honoring EOS and max_new. ----
        let mut hit_eos = false;
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        for &t in &emitted {
            to_emit.push(t);
            if eos.contains(&t) && !ignore_eos && generated + to_emit.len() >= min_new { hit_eos = true; break; }
            if generated + to_emit.len() >= max_new { break; }
        }
        let emit_count = to_emit.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&drafts[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &to_emit {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            // NUMERICS-BITWISE: the key advances once per EMITTED token, as plain decoding's does.
            lane.seed = if bitwise { (0..emit_count).fold(step_key, |k, _| splitmix64(k)) } else { splitmix64(step_key) };
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
            let ct_ref = auto_cands.as_deref().or_else(|| full_out.as_ref().map(|o| o.candidates.as_slice()));
            lane.df2_carry_tail = if !finished {
                dwarp_carry_tail_for_step(&drafts, nacc, lane.last_tok, ct_ref, None, crate::dflash2::selector_top_k())
            } else { Vec::new() };
        }

        // ---- S5F3 dump record (dump-only; the staging + t20 readbacks are stream-ordered
        // ---- after the verify — it synced before returning). ----
        if let Some(d) = self.step_dump.as_mut() {
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_input.len(), &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            if self.df2_stat_steps == 0 {
                if let Some(df2) = self.df2.as_mut() {
                    if let Ok(rs) = df2.dump_staging() {
                        let sink_f: Vec<f32> = staging.iter().map(|x| x.to_f32()).collect();
                        let mut nd = 0.0f64; let mut dd = 0.0f64;
                        for i in 0..rs.len().min(sink_f.len()) {
                            let a = rs[i] as f64; let b = sink_f[i] as f64;
                            nd += (a - b) * (a - b); dd += b * b;
                        }
                        eprintln!("[df2-dump] STAGING CHECK step0 (sample lane): round-vs-sink relL2 {:.4e} (round[0..4]={:?} sink[0..4]={:?})",
                                 (nd / dd.max(1e-30)).sqrt(), &rs[..4], &sink_f[..4]);
                    }
                }
            }
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: false, realq: false,
                drafts: drafts.clone(), p_draft: vsample.p_of_draft.clone(),
                resid: vsample.resid_tok.clone(), bonus: vsample.bonus_tok,
                nacc, emitted: emit_count, q_rows: vec![1.0; crate::dflash2::levels()],
                candidates: full_out.as_ref().map(|o| o.candidates.clone()).unwrap_or_default(),
                cand_q: Vec::new(),
                unary: full_out.as_ref().map(|o| o.unary.clone()).unwrap_or_default(),
                scores: full_out.as_ref().map(|o| o.scores.clone()).unwrap_or_default(),
                top20: std::mem::take(&mut t20), tap_ck: ck,
                hfinal_written: full_out.is_some() && self.df2_stat_steps
                    < crate::dflash2::stepdump::RAW_STEPS as u64,
                // PLAN/25 Phase 0 fields: the greedy-lane coverage readback and the logging-only
                // MTP chain don't run on the sampled lanes (the sample lane's distribution-side
                // table is `top20`; the temp-0.7 union uses the per-source marginals).
                tgt_ids: Vec::new(), tgt_logit: Vec::new(), tgt_p1: Vec::new(),
                tgt_margin: Vec::new(), mtp_ids: Vec::new(), mtp_logit: Vec::new(),
            };
            let hf = full_out.as_ref().map(|o| o.h_final.as_slice());
            d.record_df2(&rec, hf);
            // S5F3 ring rows (first RING_STEPS steps): ctx rows near C + the injected span.
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        // DF2_CARRY: bind the ring to this slot's frontier (twin of the greedy lane's write).
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;

        // FIX1 #76 (sampled lanes): the greedy lane's watermark publish, applied here too. The
        // owner-posture request class (sampled + thinking, b==1) rides THIS function — before
        // this, its rounds bumped the df2 stats but never reached /metrics, so a DF2 chain
        // serving every step still read as zero engagement (ISSUES #76's exact case).
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        // P2 Phase A finding: the sampled-greedy lane (temp>0 + Code) had NO [df2-step] line —
        // the step tables silently dropped every code-class step. Same format as the greedy lane.
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       round={round_ms:.1}ms verify={verify_ms:.1}ms step={:.1}ms",
                      step_t0.elapsed().as_secs_f32() * 1e3);
        }
        finished
    }

    /// S5F2 L2 — the REAL-Q DFlash2 lane (--spec-source dflash2-rq): the sampled selector path
    /// (`Df2Round::draft_round_dev_sample` — the SGLang `CandidateSelector.sample_path`
    /// multinomial at the request temperature) verified under the real-q rejection-sampling
    /// criterion `u·q < p` (q = the drawn candidate's selector probability) with the EXACT
    /// relu(p−q) residual (the SGLang `speculative_sampling_classic_kernel` semantics). With a
    /// valid proposal q and the exact residual the emitted distribution is exactly the target p
    /// — the L2 chi-square gate's contract. Distribution-exact by construction; gated by
    /// `--bench-df2-sample-realq`.
    pub(super) fn df2_lane_step_sample_rq(&mut self, i: usize) -> bool {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let temperature = self.lanes[i].as_ref().unwrap().temperature;
        let top_k = self.lanes[i].as_ref().unwrap().top_k;
        let top_p = self.lanes[i].as_ref().unwrap().top_p;
        let min_p = self.lanes[i].as_ref().unwrap().min_p;
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        let was_b16: bool = self.lanes[i].as_ref().unwrap().df2_burst_b16;
        let step_key = self.lanes[i].as_ref().unwrap().seed;

        // ---- Draft: SAMPLED selector path (Dual-Block B=8/B=16 + Conditional edit_proj CUDA graphs). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let need_full_cand = dump_on || self.step_dump.is_some();
        let sel_k = crate::dflash2::selector_top_k();
        let req_eff_block = if crate::dflash2::block() >= 16
            && crate::dflash2::dwarp_dual_block_enabled()
            && !need_full_cand
            && self.df2.as_ref().is_some_and(|d| d.has_dual_b8())
            && !was_b16
        {
            8
        } else {
            crate::dflash2::block()
        };
        let sel_seeds: Vec<u32> = (0..crate::dflash2::levels()).map(|j| rng_u32(step_key, RNG_DOM_DF2_SEL, j)).collect();
        let (drafts, q_rows, l0_tok, l0_q, carry_cand_tok, carry_cand_q, carry_cand_k, full_cand, conf_probs, walk_out_ptrs, has_pass2) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(temperature, top_p, &carry_tail);
            if df2.round_graph_sample.is_none() {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
            }
            let ptrs = df2.walk_out_ptrs();
            let hp2 = crate::dflash2::dwarp_tree_pass2_enabled() && df2.has_pass2_b4();
            if !need_full_cand {
                let lean = df2.draft_round_dev_sample_lean_ex(
                    committed_tok, &sel_seeds, temperature, top_k, top_p, min_p, req_eff_block)
                    .expect("df2 sampled draft round lean");
                let cp = if crate::dflash2::dwarp_adapt_enabled() { lean.conf_probs } else { None };
                (lean.tokens, lean.q_rows, lean.l0_tok, lean.l0_q, lean.top4_tok, lean.top4_q, 4usize, None, cp, ptrs, hp2)
            } else {
                let out = df2.draft_round_dev_sample_full(committed_tok, &sel_seeds, temperature, top_k, top_p, min_p)
                    .expect("df2 sampled draft round");
                let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                    df2.dwarp_conf_probs()
                } else {
                    None
                };
                let l0t = out.cand_tok[..sel_k.min(out.cand_tok.len())].to_vec();
                let l0q = out.cand_q[..sel_k.min(out.cand_q.len())].to_vec();
                (out.tokens, out.q_rows, l0t, l0q, out.cand_tok.clone(), out.cand_q.clone(), sel_k,
                 Some((out.cand_tok, out.cand_q)), cp, ptrs, hp2)
            }
        };
        let eff_l = drafts.len();
        let eff_block = eff_l + 1;
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Select verify action (Chain M or CUDA-graphed 2-branch Pivot-Tree, SPMD-identical). ----
        // CRITICAL LOSSLESSNESS INVARIANT: `allow_tree2` and `dwarp_pick_action_prof_ex` depend ONLY on
        // `(conf_probs, q_0, A1)` — evaluated STRICTLY BEFORE drawing `B1` from `q^(1)_{A1}` so
        // Stage-2 without-replacement rejection sampling emits the EXACT target residual `p^(1)`!
        let a1 = drafts[0];
        let q_a1 = q_rows[0];
        let mut rem_q = 0.0f32;
        let mut max_alt_q = 0.0f32;
        for k in 0..sel_k.min(l0_tok.len()).min(l0_q.len()) {
            if l0_tok[k] != a1 {
                let qk = l0_q[k];
                rem_q += qk;
                if qk > max_alt_q { max_alt_q = qk; }
            }
        }
        let allow_tree2 = crate::dflash2::dwarp_tree_adapt_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && q_a1 <= 0.90
            && rem_q >= 0.08
            && max_alt_q >= 0.08
            && drafts.len() >= 4;
        let cal_scale = self.dwarp_cal_scale();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let action = match &conf_probs {
            Some(cp) => dwarp_pick_action_prof_full(
                cp, eff_block, cost_prof, eff_pos,
                allow_tree2 && !relax_on, rem_q, max_alt_q, cal_scale, has_pass2,
                moe_bgt, relax_on,
            ),
            None => DwarpAction::Chain(1 + drafts.len()),
        };

        let verify_t0 = std::time::Instant::now();
        let mut t20: Vec<u64> = Vec::new();
        let eps = 1e-12f32;

        let (verify_width, v_drafts, nacc, emitted, b_rescued, dump_vsample) = match action {
            DwarpAction::Tree2 { n, a_len } => {
                let b_len = n - 1 - a_len;
                let b_cont = b_len - 1;
                // Draw B1 WITHOUT REPLACEMENT from q^(1)_{A1}(v) = q_0(v) / rem_q (v != A1).
                let u_b1 = rng_uniform(step_key, RNG_DOM_DF2_TREE_B1, 0) * rem_q;
                let mut acc = 0.0f32;
                let mut b1_tok = 0u32;
                let mut b1_q0 = 0.0f32;
                let mut last_valid = None;
                for k in 0..sel_k.min(l0_tok.len()).min(l0_q.len()) {
                    let t = l0_tok[k];
                    let q = l0_q[k];
                    if t == a1 || q <= 0.0 { continue; }
                    last_valid = Some((t, q));
                    acc += q;
                    if u_b1 < acc { b1_tok = t; b1_q0 = q; break; }
                }
                if b1_q0 <= 0.0 {
                    if let Some((t, q)) = last_valid { b1_tok = t; b1_q0 = q; }
                }
                let q1_b1 = (b1_q0 / rem_q.max(eps)).min(1.0);

                // Branch-B continuation: Real Pass-2 tiny B=4 graph (`--df2-tree-pass2 on`) or
                // Pass-1 reuse selector walk (`--df2-tree-pass2 off`), writing into dedicated walk_b_*.
                let b_seeds: Vec<u32> = (0..b_cont).map(|k| rng_u32(step_key, RNG_DOM_DF2_TREE_SELB, k)).collect();
                let (b_toks, b_q_rows, walk_b_ptrs, b_src_off) = {
                    let df2 = self.df2.as_mut().unwrap();
                    if has_pass2 {
                        let (bt, bq) = df2.pass2_branch_b_sample(
                            committed_tok, b1_tok, &b_seeds, temperature, top_k, top_p, min_p)
                            .expect("df2 pass2_branch_b_sample");
                        (bt, bq, df2.walk_b_ptrs(), 2usize)
                    } else {
                        let (bt, bq) = df2.walk_branch_b_sample_lean(
                            b1_tok, &b_seeds, temperature, top_k, top_p, min_p)
                            .expect("df2 walk_branch_b_sample_lean");
                        (bt, bq, df2.walk_b_ptrs(), b_cont)
                    }
                };

                let mut tokens = Vec::with_capacity(n);
                tokens.push(committed_tok);
                tokens.extend_from_slice(&drafts[..a_len]);
                tokens.push(b1_tok);
                tokens.extend_from_slice(&b_toks[..b_cont]);

                let mut col_drafts = vec![-1i32; n];
                for j in 0..a_len { col_drafts[j] = drafts[j] as i32; }
                // col_drafts[a_len] == -1 (Branch-A leaf bonus)
                for k in 0..b_cont { col_drafts[1 + a_len + k] = b_toks[k] as i32; }
                // col_drafts[n - 1] == -1 (Branch-B leaf bonus)

                // Zero-bounce GPU-direct sv_cand pack for both Branch A (0..a_len) and Branch B (1+a_len..n-1).
                self.gpu.pack_sv_cand_from_df2(0, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, a_len, sel_k);
                self.gpu.pack_sv_cand_from_df2(1 + a_len, walk_b_ptrs.0, walk_b_ptrs.1, b_src_off, b_cont, sel_k);

                let verify_seeds: Vec<u32> = (0..n).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
                let penalty = self.make_penalty_tree2(
                    i, &drafts[..a_len], b1_tok, &b_toks[..b_cont],
                    rep_pen, presence_pen, freq_pen, has_penalty);
                let (vtree, vout) = self.gpu.verify_forward_sample_rq_tree2_dev(
                    &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty,
                    a_len, &col_drafts, b1_tok, sel_k,
                    temperature, top_k, top_p, min_p, &verify_seeds);

                // ---- Exact 2-stage without-replacement root + branch Leviathan accept loop. ----
                let mut path: Vec<usize> = vec![0];
                let mut emitted: Vec<u32> = Vec::with_capacity(a_len.max(b_len) + 1);
                let mut b_resc = false;
                let r_a1 = if q_a1 < eps { 1.0 } else { (vtree.p_of_draft[0] / q_a1).min(1.0) };
                if rng_uniform(step_key, RNG_DOM_ACCEPT, 0) < r_a1 {
                    emitted.push(a1);
                    path.push(1);
                    let mut rejected = false;
                    for j in 1..a_len {
                        let q = q_rows[j];
                        let ratio = if q < eps { 1.0 } else { (vtree.p_of_draft[j] / q).min(1.0) };
                        if rng_uniform(step_key, RNG_DOM_ACCEPT, j) < ratio {
                            emitted.push(drafts[j]);
                            path.push(j + 1);
                        } else {
                            emitted.push(vtree.resid_tok[j]);
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected { emitted.push(vtree.resid_tok[a_len]); }
                } else {
                    let r_b1 = if q1_b1 < eps { 1.0 } else { (vtree.p_of_draft[n] / q1_b1).min(1.0) };
                    if rng_uniform(step_key, RNG_DOM_DF2_TREE_ACCB, 0) < r_b1 {
                        b_resc = true;
                        emitted.push(b1_tok);
                        path.push(1 + a_len);
                        let mut rejected = false;
                        for k in 0..b_cont {
                            let col = 1 + a_len + k;
                            let q = b_q_rows[k];
                            let ratio = if q < eps { 1.0 } else { (vtree.p_of_draft[col] / q).min(1.0) };
                            if rng_uniform(step_key, RNG_DOM_DF2_TREE_ACCB, 1 + k) < ratio {
                                emitted.push(b_toks[k]);
                                path.push(col + 1);
                            } else {
                                emitted.push(vtree.resid_tok[col]);
                                rejected = true;
                                break;
                            }
                        }
                        if !rejected { emitted.push(vtree.resid_tok[n - 1]); }
                    } else {
                        emitted.push(vtree.resid_tok[0]);
                    }
                }
                let nacc = path.len() - 1;
                let leaf = *path.last().unwrap();
                if conf_probs.is_some() {
                    self.dwarp_note_step(action, conf_probs.as_deref(), nacc, b_resc, eff_block, has_pass2);
                }
                // Compact KV on Branch-B rescue (no-op on Branch A), restore GDN/PLE, sync taps.
                let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
                self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
                if leaf != n - 1 {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                }
                self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
                {
                    let sink = self.df2_sink.as_ref().expect("df2 sink");
                    let df2 = self.df2.as_mut().unwrap();
                    df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * n);
                (n, n - 1, nacc, emitted, b_resc, None)
            }
            DwarpAction::Chain(m_ver) => {
                let v_drafts = (m_ver - 1).min(drafts.len());
                let mut verify_input = Vec::with_capacity(1 + v_drafts);
                verify_input.push(committed_tok);
                verify_input.extend_from_slice(&drafts[..v_drafts]);
                let penalty = self.make_penalty_drafts(
                    i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
                let verify_seeds: Vec<u32> =
                    (0..verify_input.len()).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
                let (vsample, vout) = if !need_full_cand {
                    self.gpu.pack_sv_cand_from_df2(0, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, v_drafts, sel_k);
                    self.gpu.verify_forward_sample_rq_dev(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot), penalty,
                        &drafts[..v_drafts], sel_k,
                        temperature, top_k, top_p, min_p, &verify_seeds,
                        if self.cov_trace { Some(&mut t20) } else { None })
                } else {
                    let (cand_tok, cand_q) = full_cand.as_ref().expect("full_cand");
                    self.gpu.verify_forward_sample_rq(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot), penalty,
                        &drafts[..v_drafts], &cand_tok[..v_drafts * sel_k], &cand_q[..v_drafts * sel_k],
                        temperature, top_k, top_p, min_p, &verify_seeds,
                        if self.cov_trace { Some(&mut t20) } else { None })
                };
                let (nacc, emitted) = if let Some((b_nacc, b_term)) = vsample.block_result {
                    let mut em = Vec::with_capacity(b_nacc + 1);
                    em.extend_from_slice(&drafts[..b_nacc]);
                    em.push(b_term);
                    (b_nacc, em)
                } else {
                    let mut nacc = 0usize;
                    let mut emitted: Vec<u32> = Vec::with_capacity(verify_input.len());
                    let mut rejected = false;
                    for j in 0..v_drafts {
                        let q = q_rows[j];
                        let ratio = if q < eps { 1.0 } else { (vsample.p_of_draft[j] / q).min(1.0) };
                        let ru = rng_uniform(step_key, RNG_DOM_ACCEPT, j);
                        if ru < ratio {
                            emitted.push(drafts[j]);
                            nacc += 1;
                        } else {
                            emitted.push(vsample.resid_tok[j]);
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected { emitted.push(vsample.bonus_tok); }
                    (nacc, emitted)
                };
                if conf_probs.is_some() {
                    self.dwarp_note_step(DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false, eff_block, false);
                }
                if nacc + 1 != verify_input.len() {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + nacc, phys);
                }
                self.record_decode_ring_ckpts(phys, main_pos, nacc, snapshot);
                {
                    let df2 = self.df2.as_mut().unwrap();
                    df2.sync_staging_from_sink().expect("df2 sync staging");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * verify_input.len());
                (verify_input.len(), v_drafts, nacc, emitted, false, Some(vsample))
            }
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Emit accepted tokens + replacement/bonus, honoring EOS and max_new. ----
        let mut hit_eos = false;
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        for &t in &emitted {
            to_emit.push(t);
            if eos.contains(&t) && !ignore_eos && generated + to_emit.len() >= min_new { hit_eos = true; break; }
            if generated + to_emit.len() >= max_new { break; }
        }
        let emit_count = to_emit.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &to_emit {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            lane.seed = splitmix64(step_key);
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
            lane.df2_carry_tail = if !finished && !b_rescued {
                dwarp_carry_tail_for_step(&drafts, nacc, lane.last_tok, Some(&carry_cand_tok), Some(&carry_cand_q), carry_cand_k)
            } else { Vec::new() };
            lane.df2_burst_b16 = if !finished {
                dwarp_next_burst_b16(was_b16, nacc, conf_probs.as_deref(), cal_scale, action)
            } else {
                false
            };
        }

        // ---- S5F3 dump record (dump-only; staging + t20 readbacks stream-ordered after the
        // ---- verify — it synced before returning). The SAMPLED selector's q_rows + candidate
        // ---- table are the exact SGLang `sample_path` analog. ----
        if let (Some(d), Some(vsample)) = (self.step_dump.as_mut(), dump_vsample) {
            let (cand_tok, cand_q) = full_cand.unwrap_or_default();
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_width, &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: false, realq: true,
                drafts: drafts.clone(), p_draft: vsample.p_of_draft.clone(),
                resid: vsample.resid_tok.clone(), bonus: vsample.bonus_tok,
                nacc, emitted: emit_count, q_rows,
                candidates: cand_tok, cand_q, unary: Vec::new(), scores: Vec::new(),
                top20: std::mem::take(&mut t20), tap_ck: ck, hfinal_written: false,
                // PLAN/25 Phase 0 fields (see the greedy-lane record): not captured on rq lanes.
                tgt_ids: Vec::new(), tgt_logit: Vec::new(), tgt_p1: Vec::new(),
                tgt_margin: Vec::new(), mtp_ids: Vec::new(), mtp_logit: Vec::new(),
            };
            d.record_df2(&rec, None);
            // S5F3 ring rows (first RING_STEPS steps).
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        // DF2_CARRY: bind the ring to this slot's frontier (twin of the greedy lane's write).
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;

        // FIX1 #76 (sampled lanes): the greedy lane's watermark publish, applied here too. The
        // owner-posture request class (sampled + thinking, b==1) rides THIS function — before
        // this, its rounds bumped the df2 stats but never reached /metrics, so a DF2 chain
        // serving every step still read as zero engagement (ISSUES #76's exact case).
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       round={round_ms:.1}ms verify={verify_ms:.1}ms step={:.1}ms",
                      step_t0.elapsed().as_secs_f32() * 1e3);
        }
        finished
    }

    /// Wave 3 (#3) + Cadence (`c = 2..=8`): Concurrent Multi-Lane Packed DWarp across TP=1..8 for
    /// BOTH `T > 0` (exact Leviathan real-q rejection sampling) and `T == 0` (exact greedy),
    /// including mixed-temperature batches!
    ///
    /// For `p = 2..=4`: `m_cap = min(8, MAX_VERIFY / p)` (`b=2->8, b=3->5, b=4->4`).
    /// For `p = 5..=8` (Cadence): delay-budgeted column allocation uses the full `MAX_VERIFY = 16`
    /// budget (`b=5->[4,3,3,3,3]`, `b=6->[3,3,3,3,2,2]`, `b=7->[3,3,2,2,2,2,2]`, `b=8->[2×8]`)
    /// with dynamic low-confidence (`p0*cal < 0.22`) fallback to `m_l = 1` (`v_drafts = 0`) so
    /// unused columns redistribute to higher-confidence lanes in the same verify batch.
    pub(super) fn df2_packed_step(&mut self, lane_idxs: &[usize]) -> Vec<(usize, bool)> {
        crate::tel::note_step();
        let step_t0 = std::time::Instant::now();
        let p = lane_idxs.len();
        assert!(p >= 2 && p <= 8, "df2_packed_step expects 2..=8 lanes, got {p}");
        let m_cap_base = (crate::gpu::MAX_VERIFY / p).min(8);
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;
        let sel_k = crate::dflash2::selector_top_k();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let cal_scale = self.dwarp_cal_scale();
        let (has_dual_b8, has_packed_b4, df2_stream, batched_b_lane) = {
            let d = self.df2.as_ref().unwrap();
            (d.has_dual_b8(), d.has_packed_b4(), d.stream_raw(), d.packed_b_lane_for(p))
        };
        let use_batched_packed = batched_b_lane.is_some();
        let req_eff_block = if (m_cap_base <= 4 || p >= 5) && has_packed_b4 {
            4
        } else if crate::dflash2::block() >= 16 && has_dual_b8 {
            8
        } else {
            crate::dflash2::block()
        };

        struct PL {
            i: usize,
            phys: usize,
            committed: u32,
            main_pos: usize,
            generated: usize,
            max_new: usize,
            ignore_eos: bool,
            min_new: usize,
            greedy: bool,
            temperature: f32,
            top_k: usize,
            top_p: f32,
            min_p: f32,
            rep_pen: f32,
            presence_pen: f32,
            freq_pen: f32,
            step_key: u64,
            start: usize,
            n: usize,
            v_drafts: usize,
            eff_block: usize,
            drafts: Vec<u32>,
            q_rows: Vec<f32>,
            conf_probs: Option<Vec<f32>>,
            carry_cand_tok: Option<Vec<u32>>,
            carry_cand_q: Option<Vec<f32>>,
            carry_cand_k: usize,
        }

        // ---- Stage A: batched multi-lane DWarp-v2 draft (1x drafter, 1x lm_head, 0 B ring swaps)
        //      or legacy serial per-lane fallback (stock sel_k=16 / GB10_DF2_BATCH_DRAFT=0) ----
        let mut ls: Vec<PL> = Vec::with_capacity(p);
        let mut global = 0usize;
        if let Some(b_lane) = batched_b_lane {
            let ell = b_lane - 1;
            struct PreLane {
                i: usize, phys: usize, committed: u32, main_pos: usize, generated: usize,
                max_new: usize, ignore_eos: bool, min_new: usize, greedy: bool,
                temperature: f32, top_k: usize, top_p: f32, min_p: f32,
                rep_pen: f32, presence_pen: f32, freq_pen: f32, step_key: u64,
                sel_seeds: Vec<u32>, carry_tail: Vec<u32>,
            }
            let pre: Vec<PreLane> = lane_idxs.iter().map(|&i| {
                let l = self.lanes[i].as_ref().unwrap();
                let sel_seeds: Vec<u32> = (0..ell)
                    .map(|j| rng_u32(l.seed, RNG_DOM_DF2_SEL, j)).collect();
                PreLane {
                    i, phys: l.phys, committed: l.last_tok, main_pos: l.pos,
                    generated: l.generated, max_new: l.max_new, ignore_eos: l.ignore_eos,
                    min_new: l.min_new, greedy: l.greedy, temperature: l.temperature,
                    top_k: l.top_k, top_p: l.top_p, min_p: l.min_p,
                    rep_pen: l.rep_penalty, presence_pen: l.presence_penalty,
                    freq_pen: l.frequency_penalty, step_key: l.seed,
                    sel_seeds, carry_tail: l.df2_carry_tail.clone(),
                }
            }).collect();
            let batch_in: Vec<crate::dflash2::round::PackedDraftLaneIn<'_>> = pre.iter().map(|pl| {
                crate::dflash2::round::PackedDraftLaneIn {
                    phys: pl.phys,
                    main_pos: pl.main_pos,
                    anchor: pl.committed,
                    greedy: pl.greedy,
                    temperature: pl.temperature,
                    top_k: pl.top_k,
                    top_p: pl.top_p,
                    min_p: pl.min_p,
                    sel_seeds: &pl.sel_seeds,
                    carry_tail: &pl.carry_tail,
                }
            }).collect();
            self.gpu.record_df2_pack_and_wait_on(df2_stream);
            let (batch_out, walk_out_ptrs) = {
                let df2 = self.df2.as_mut().unwrap();
                let out = df2.draft_round_packed_batch(&batch_in, b_lane)
                    .expect("df2_packed_step draft_round_packed_batch");
                (out, df2.walk_out_ptrs())
            };
            let adapt_on = crate::dflash2::dwarp_adapt_enabled();
            for (lane_ord, (pl, out)) in pre.into_iter().zip(batch_out.into_iter()).enumerate() {
                let rem_after = p - 1 - lane_ord;
                let m_cap = if p <= 4 {
                    b_lane
                } else {
                    let avail = crate::gpu::MAX_VERIFY.saturating_sub(global + rem_after * 2);
                    let fair = (crate::gpu::MAX_VERIFY - global).div_ceil(p - lane_ord);
                    avail.min(fair.max(2)).min(b_lane).max(1)
                };
                let conf_probs = if adapt_on { Some(out.conf_probs) } else { None };
                let m_l = if p >= 5
                    && conf_probs.as_ref().and_then(|cp| cp.first()).map_or(false, |&p0| p0 * cal_scale < 0.22)
                {
                    1usize
                } else {
                    let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
                        pl.main_pos.min(self.gpu.qsa_limit())
                    } else {
                        pl.main_pos
                    };
                    let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
                    let bgt_total = self.gpu.moe_budget_for_lanes(p);
                    let lane_bgt = if bgt_total > 0 { Some((bgt_total / p.max(1)).max(8)) } else { None };
                    match &conf_probs {
                        Some(cp) => match dwarp_pick_action_prof_full(
                            cp, m_cap, cost_prof, eff_pos, false, 0.0, 0.0, cal_scale, false,
                            lane_bgt, relax_on,
                        ) {
                            DwarpAction::Chain(m) => m.min(m_cap),
                            DwarpAction::Tree2 { n, .. } => n.min(m_cap),
                        },
                        None => m_cap,
                    }.min(1 + ell).max(if p >= 5 && m_cap == 1 { 1 } else { 2 })
                };
                let v_drafts = m_l - 1;
                if !pl.greedy && v_drafts > 0 {
                    self.gpu.pack_sv_cand_from_df2(
                        global, walk_out_ptrs.0, walk_out_ptrs.1, out.cand_elem_off, v_drafts, sel_k,
                    );
                }
                let (carry_cand_tok, carry_cand_q, carry_cand_k) = if !pl.greedy {
                    (Some(out.top4_tok), Some(out.top4_q), 4usize)
                } else if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto {
                    (Some(out.top4_tok), None, 4usize)
                } else {
                    (None, None, 4usize)
                };
                ls.push(PL {
                    i: pl.i, phys: pl.phys, committed: pl.committed, main_pos: pl.main_pos,
                    generated: pl.generated, max_new: pl.max_new, ignore_eos: pl.ignore_eos,
                    min_new: pl.min_new, greedy: pl.greedy, temperature: pl.temperature,
                    top_k: pl.top_k, top_p: pl.top_p, min_p: pl.min_p,
                    rep_pen: pl.rep_pen, presence_pen: pl.presence_pen, freq_pen: pl.freq_pen,
                    step_key: pl.step_key, start: global, n: m_l, v_drafts, eff_block: b_lane,
                    drafts: out.tokens, q_rows: if pl.greedy { Vec::new() } else { out.q_rows },
                    conf_probs, carry_cand_tok, carry_cand_q, carry_cand_k,
                });
                global += m_l;
            }
        } else {
        for (lane_ord, &i) in lane_idxs.iter().enumerate() {
            let rem_after = p - 1 - lane_ord;
            let m_cap = if p <= 4 {
                m_cap_base
            } else {
                // Cadence dynamic delay-budgeted cap: distribute the full MAX_VERIFY=16 budget
                // across all `p` lanes while reserving at least 2 cols for each remaining lane.
                let avail = crate::gpu::MAX_VERIFY.saturating_sub(global + rem_after * 2);
                let fair = (crate::gpu::MAX_VERIFY - global).div_ceil(p - lane_ord);
                avail.min(fair.max(2)).min(4).max(1)
            };
            let (phys, committed, main_pos, generated, max_new, ignore_eos, min_new, greedy,
                 temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen, step_key, carry_tail) = {
                let l = self.lanes[i].as_ref().unwrap();
                (l.phys, l.last_tok, l.pos, l.generated, l.max_new, l.ignore_eos, l.min_new, l.greedy,
                 l.temperature, l.top_k, l.top_p, l.min_p, l.rep_penalty, l.presence_penalty,
                 l.frequency_penalty, l.seed, l.df2_carry_tail.clone())
            };
            let (drafts, q_rows, conf_probs, carry_cand_tok, carry_cand_q, carry_cand_k, walk_out_ptrs) = {
                let df2 = self.df2.as_mut().unwrap();
                self.gpu.record_df2_pack_and_wait_on(df2.stream_raw());
                df2.flush_pending_slot(phys).expect("df2_packed_step flush_pending_slot");
                df2.activate_slot_ring_ex(phys, main_pos, false);
                assert_eq!(df2.nprev(), main_pos,
                    "df2_packed_step: ring nprev {} != lane {i} (phys {phys}) pos {main_pos}",
                    df2.nprev());
                df2.set_dwarp_cond(
                    if greedy { 0.0 } else { temperature },
                    if greedy { 1.0 } else { top_p },
                    &carry_tail,
                );
                let ptrs = df2.walk_out_ptrs();
                if greedy {
                    let toks = if df2.round_graph.is_some() {
                        df2.draft_round_graph_ex(committed, req_eff_block).expect("df2 packed greedy graph")
                    } else {
                        df2.refresh_block_pos().expect("df2 refresh_block_pos");
                        df2.draft_round_dev(committed).expect("df2 packed greedy dev")
                    };
                    let cp = if crate::dflash2::dwarp_adapt_enabled() {
                        df2.dwarp_conf_probs_n(toks.len())
                    } else {
                        None
                    };
                    let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto {
                        df2.candidate_table().ok()
                    } else {
                        None
                    };
                    (toks, Vec::new(), cp, ac, None, sel_k, ptrs)
                } else {
                    if df2.round_graph_sample.is_none() {
                        df2.refresh_block_pos().expect("df2 refresh_block_pos");
                    }
                    let sel_seeds: Vec<u32> = (0..crate::dflash2::levels())
                        .map(|j| rng_u32(step_key, RNG_DOM_DF2_SEL, j)).collect();
                    let lean = df2.draft_round_dev_sample_lean_ex(
                        committed, &sel_seeds, temperature, top_k, top_p, min_p, req_eff_block)
                        .expect("df2 packed sample lean");
                    let cp = if crate::dflash2::dwarp_adapt_enabled() { lean.conf_probs } else { None };
                    (lean.tokens, lean.q_rows, cp, Some(lean.top4_tok), Some(lean.top4_q), 4usize, ptrs)
                }
            };
            let eff_l = drafts.len();
            let eff_block = eff_l + 1;
            let m_l = if p >= 5
                && conf_probs.as_ref().and_then(|cp| cp.first()).map_or(false, |&p0| p0 * cal_scale < 0.22)
            {
                // Cadence low-confidence prune: skip drafting on very uncertain lanes at c=5..8
                // so their verify column flows to higher-confidence peers (100% lossless!).
                1usize
            } else {
                let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
                    main_pos.min(self.gpu.qsa_limit())
                } else {
                    main_pos
                };
                let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
                let bgt_total = self.gpu.moe_budget_for_lanes(p);
                let lane_bgt = if bgt_total > 0 { Some((bgt_total / p.max(1)).max(8)) } else { None };
                match &conf_probs {
                    Some(cp) => match dwarp_pick_action_prof_full(
                        cp, m_cap, cost_prof, eff_pos, false, 0.0, 0.0, cal_scale, false,
                        lane_bgt, relax_on,
                    ) {
                        DwarpAction::Chain(m) => m.min(m_cap),
                        DwarpAction::Tree2 { n, .. } => n.min(m_cap),
                    },
                    None => m_cap,
                }.min(1 + eff_l).max(if p >= 5 && m_cap == 1 { 1 } else { 2 })
            };
            let v_drafts = m_l - 1;
            if !greedy && v_drafts > 0 {
                self.gpu.pack_sv_cand_from_df2(global, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, v_drafts, sel_k);
                // Wave 4A: GPU-only cross-stream event dependency (zero host CPU stall!) ensures
                // `pack_df2_cand_b` on `gpu.stream` finishes reading `df2.walk_out_*` before the
                // next lane overwrites them on `df2.stream`.
                self.gpu.record_df2_pack_and_wait_on(df2_stream);
            }
            ls.push(PL {
                i, phys, committed, main_pos, generated, max_new, ignore_eos, min_new, greedy,
                temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen, step_key,
                start: global, n: m_l, v_drafts, eff_block, drafts, q_rows, conf_probs,
                carry_cand_tok, carry_cand_q, carry_cand_k,
            });
            global += m_l;
        }
        }
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;
        let ntot = global;
        assert!(ntot <= crate::gpu::MAX_VERIFY, "df2_packed_step ntot {ntot} > MAX_VERIFY");

        // ---- Stage B: ONE packed multi-lane forest verify (mixed T>0 + T=0, TP=1..8) ----
        let mv = crate::gpu::MAX_VERIFY;
        let ck = self.gpu.cfg().conv_kernel;
        let mut tokens: Vec<u32> = Vec::with_capacity(ntot);
        let mut parent = vec![-1i32; ntot];
        let mut slotv = vec![0i32; ntot];
        let mut rope = vec![0i32; ntot];
        let mut kv_pos = vec![0i32; ntot];
        let mut cps = vec![0i32; ntot];
        let mut path = vec![0u8; ntot * mv];
        let mut winsrc = vec![0i32; ntot * ck];
        let mut col_drafts = vec![-1i32; ntot];
        let mut temps = vec![0.0f32; ntot];
        let mut top_ks = vec![1usize; ntot];
        let mut top_ps = vec![1.0f32; ntot];
        let mut min_ps = vec![0.0f32; ntot];
        let mut seeds = vec![0u32; ntot];
        for l in &ls {
            tokens.push(l.committed);
            tokens.extend_from_slice(&l.drafts[..l.v_drafts]);
            for r in 0..l.n {
                let c = l.start + r;
                parent[c] = if r == 0 { -1 } else { (c - 1) as i32 };
                slotv[c] = l.phys as i32;
                rope[c] = (l.main_pos + r) as i32;
                kv_pos[c] = (l.main_pos + r) as i32;
                cps[c] = l.main_pos as i32;
                for dd in 0..=r { path[c * mv + dd] = dd as u8; }
                for j in 0..ck {
                    let wd = r as i32 - (ck as i32 - 1) + j as i32;
                    winsrc[c * ck + j] = if wd < 0 { wd } else { l.start as i32 + wd };
                }
                col_drafts[c] = if r < l.v_drafts { l.drafts[r] as i32 } else { -1 };
                temps[c] = if l.greedy { 0.0 } else { l.temperature };
                top_ks[c] = if l.greedy { 1 } else { l.top_k };
                top_ps[c] = if l.greedy { 1.0 } else { l.top_p };
                min_ps[c] = if l.greedy { 0.0 } else { l.min_p };
                seeds[c] = rng_u32(l.step_key, RNG_DOM_VERIFY, r);
            }
        }
        let topo = crate::gpu::TreeTopo {
            rope, kv_pos, parent, path, winsrc,
            slot: Some(slotv), col_pos_start: Some(cps),
        };
        let pos_start_max = ls.iter().map(|l| l.main_pos).max().unwrap();
        let ls_pen: Vec<(usize, usize, f32, f32, f32, usize)> =
            ls.iter().map(|l| (l.start, l.n, l.rep_pen, l.presence_pen, l.freq_pen, l.i)).collect();
        let penalty = self.make_forest_penalty(&ls_pen);

        let verify_t0 = std::time::Instant::now();
        let (blk_res, p_of_draft, resid_tok) = if self.gpu.spec_verify_block_enabled() {
            let l_starts: Vec<usize> = ls.iter().map(|l| l.start).collect();
            let l_lens: Vec<usize>   = ls.iter().map(|l| l.n).collect();
            let l_seeds: Vec<u32>    = ls.iter().map(|l| rng_u32(l.step_key, RNG_DOM_ACCEPT, 0)).collect();
            let br = self.gpu.verify_forward_forest_sample_rq_dev_block(
                &mut self.pool, &tokens, &mut self.state, kv_stride, pos_start_max, Some(snapshot),
                penalty, &topo, &col_drafts, sel_k, &temps, &top_ks, &top_ps, &min_ps, &seeds,
                &l_starts, &l_lens, &l_seeds,
            );
            (Some(br), Vec::new(), Vec::new())
        } else {
            let (p_v, r_v) = self.gpu.verify_forward_forest_sample_rq_dev(
                &mut self.pool, &tokens, &mut self.state, kv_stride, pos_start_max, Some(snapshot),
                penalty, &topo, &col_drafts, sel_k, &temps, &top_ks, &top_ps, &min_ps, &seeds,
            );
            (None, p_v, r_v)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        let wide_sink = if ntot <= crate::dflash2::block() {
            self.df2_sink.clone().expect("df2_packed_step df2_sink")
        } else {
            self.df2_sink_tree.clone().expect("df2_packed_step df2_sink_tree")
        };

        // ---- Stage C: per-lane exact accept + GDN/PLE rollback + reverse-order ring inject ----
        // Reverse order injects lane p-1 FIRST (already active in `df2` after Stage A!) and leaves
        // lane 0 active at the end — cutting ring swaps per b=2 step in half (4 -> 2)!
        let eos = self.eos.clone();
        let eps = 1e-12f32;
        let mut results: Vec<(usize, bool)> = Vec::with_capacity(p);
        let mut total_emitted_step = 0usize;
        let mut batched_inj: Vec<crate::dflash2::round::PackedInjectLane> = if use_batched_packed {
            Vec::with_capacity(p)
        } else {
            Vec::new()
        };
        for (l_idx, l) in ls.iter().enumerate().rev() {
            let (nacc, emitted) = if let Some(ref br) = blk_res {
                let (b_nacc, b_term) = br[l_idx];
                let mut em = Vec::with_capacity(b_nacc + 1);
                em.extend_from_slice(&l.drafts[..b_nacc]);
                em.push(b_term);
                (b_nacc, em)
            } else if l.greedy {
                let mut nacc = 0usize;
                while nacc < l.v_drafts && resid_tok[l.start + nacc] == l.drafts[nacc] { nacc += 1; }
                let mut em = Vec::with_capacity(nacc + 1);
                em.extend_from_slice(&l.drafts[..nacc]);
                em.push(resid_tok[l.start + nacc]);
                (nacc, em)
            } else {
                let mut nacc = 0usize;
                let mut em = Vec::with_capacity(l.n);
                let mut rejected = false;
                for j in 0..l.v_drafts {
                    let q = l.q_rows[j];
                    let ratio = if q < eps { 1.0 } else { (p_of_draft[l.start + j] / q).min(1.0) };
                    if rng_uniform(l.step_key, RNG_DOM_ACCEPT, j) < ratio {
                        em.push(l.drafts[j]);
                        nacc += 1;
                    } else {
                        em.push(resid_tok[l.start + j]);
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    em.push(resid_tok[l.start + l.v_drafts]);
                }
                (nacc, em)
            };

            if l.conf_probs.is_some() {
                self.dwarp_note_step(
                    DwarpAction::Chain(l.n), l.conf_probs.as_deref(), nacc, false, l.eff_block, false,
                );
            }
            // Commit/rollback BOTH GDN and PLE for EVERY lane (non-last lanes always need
            // `snapshot + l.start + nacc` copied to `l.phys` even on full accept!).
            if l.start + nacc != ntot - 1 {
                self.gpu.copy_gdn_slot(&self.state, snapshot + l.start + nacc, l.phys);
            }
            self.record_decode_ring_ckpts(l.phys, l.main_pos, nacc, snapshot + l.start);

            if use_batched_packed {
                batched_inj.push(crate::dflash2::round::PackedInjectLane {
                    phys: l.phys,
                    main_pos: l.main_pos,
                    tap_cols: (l.start..l.start + nacc + 1).collect(),
                });
            } else {
                let tap_path: Vec<usize> = (l.start..l.start + nacc + 1).collect();
                let df2 = self.df2.as_mut().unwrap();
                df2.activate_slot_ring_ex(l.phys, l.main_pos, false);
                df2.sync_staging_from_wide(&wide_sink, &tap_path)
                    .expect("df2_packed_step sync_staging_from_wide");
                df2.inject_dev(nacc + 1, None).expect("df2_packed_step inject_dev");
                df2.note_ring(l.phys);
            }

            let mut hit_eos = false;
            let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
            for &t in &emitted {
                if l.generated + to_emit.len() >= l.max_new { break; }
                to_emit.push(t);
                if eos.contains(&t) && !l.ignore_eos && l.generated + to_emit.len() >= l.min_new {
                    hit_eos = true;
                    break;
                }
            }
            let emit_count = to_emit.len();
            let finished = hit_eos || l.generated + emit_count >= l.max_new;
            total_emitted_step += emit_count;

            {
                let cache = &mut self.slot_cache[l.phys];
                cache.push(l.committed);
                cache.extend_from_slice(&emitted[..nacc]);
            }
            {
                let lane = self.lanes[l.i].as_mut().unwrap();
                for &t in &to_emit {
                    let _ = lane.tx.send(TokEvent::Tok(t));
                    lane.hist_push(t);
                    lane.hist_trim();
                }
                lane.generated += emit_count;
                if !l.greedy { lane.seed = splitmix64(l.step_key); }
                lane.last_tok = *to_emit.last().unwrap_or(&l.committed);
                lane.pos = if !finished { l.main_pos + nacc + 1 } else { l.main_pos + emit_count };
                lane.df2_carry_tail = if !finished {
                    dwarp_carry_tail_for_step(
                        &l.drafts, nacc, lane.last_tok,
                        l.carry_cand_tok.as_deref(), l.carry_cand_q.as_deref(), l.carry_cand_k,
                    )
                } else {
                    Vec::new()
                };
                lane.df2_burst_b16 = false;
            }
            crate::metrics::df2_round();
            self.df2_stat_steps += 1;
            self.df2_stat_drafts += l.v_drafts as u64;
            self.df2_stat_accepted += nacc as u64;
            self.df2_stat_emitted += emit_count as u64;
            self.rec_step(SpecStepRec {
                greedy: l.greedy, pos: l.main_pos as u32, drafts: l.v_drafts as u32,
                nacc: nacc as u32, emitted: emit_count as u32,
                round_ms: round_ms / p as f32, verify_ms: verify_ms / p as f32,
                step_ms: step_t0.elapsed().as_secs_f32() * 1e3 / p as f32,
            });
            results.push((l.i, finished));
        }

        if use_batched_packed && !batched_inj.is_empty() {
            let df2 = self.df2.as_mut().unwrap();
            df2.inject_packed_batch(&wide_sink, &batched_inj)
                .expect("df2_packed_step inject_packed_batch");
        }

        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(
                self.df2_stat_steps, self.df2_stat_drafts,
                self.df2_stat_accepted, self.df2_stat_emitted,
            );
        }
        static PACKED_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PACKED_COLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PACKED_EMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::sync::atomic::Ordering::Relaxed;
        let ps = PACKED_STEPS.fetch_add(1, Relaxed) + 1;
        let pc = PACKED_COLS.fetch_add(ntot as u64, Relaxed) + ntot as u64;
        let pe = PACKED_EMIT.fetch_add(total_emitted_step as u64, Relaxed) + total_emitted_step as u64;
        if ps % 50 == 0 {
            crate::reprintln!(
                "[df2-packed] steps={ps} lanes={p} avg_cols={:.1} avg_tok_per_verify={:.2}",
                pc as f64 / ps as f64, pe as f64 / ps as f64,
            );
        }
        // Cadence break-even monitor (p >= 5): SPMD-identical EWMA of emitted tokens per lane.
        // Plain batched decode emits 1.0 tok/lane; packed DWarp at p >= 5 adds `p` cheap B=4 draft
        // rounds (~5–6% of verify each -> break-even ~1.0 + 0.055 * p). If sustained yield falls
        // below break-even, cool down for 64 steps on plain batched decode then re-probe.
        if p >= 5 {
            let y_lane = total_emitted_step as f32 / p as f32;
            self.cadence_ema_yield = self.cadence_ema_yield * 0.90 + y_lane * 0.10;
            let break_even = if use_batched_packed { 1.15 } else { 1.0 + 0.055 * p as f32 };
            if self.cadence_ema_yield < break_even {
                self.cadence_cooldown = 64;
                self.cadence_ema_yield = break_even + 0.35; // optimistic reset for next re-probe
            }
        }
        results
    }
}

#[cfg(test)]
mod dwarp_adapt_tests {
    use super::*;

    #[test]
    fn dwarp_pick_action_regimes() {
        // 1. Flat low-confidence prose: shrinks to M=3 on TP=1 (does NOT pick Tree2).
        let low = [0.42f32; 15];
        assert_eq!(dwarp_pick_action(&low, 16, 1, 1024, true, 0.70, 0.12), DwarpAction::Chain(3));
        // 2. Clean 2-way fork on TP=8 (A1=0.50, B1=0.38, rem=0.50 -> r2=0.76): picks Tree2!
        let fork = [0.50f32, 0.65, 0.60, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20];
        let act_tp8 = dwarp_pick_action(&fork, 16, 8, 1024, true, 0.50, 0.38);
        assert!(matches!(act_tp8, DwarpAction::Tree2 { n: 6 | 8, .. }), "expected Tree2 on TP=8 fork, got {act_tp8:?}");
        // 3. Moderate streak: picks M=8 on TP=1.
        let med = [0.82f32; 15];
        assert_eq!(dwarp_pick_action(&med, 16, 1, 1024, true, 0.10, 0.08), DwarpAction::Chain(8));
        // 4. High-confidence code/math/copy streak: expands to M=12 or M=16.
        let high = [0.97f32; 15];
        let act_hi = dwarp_pick_action(&high, 16, 1, 1024, true, 0.05, 0.03);
        assert!(matches!(act_hi, DwarpAction::Chain(12 | 16)), "expected M=12/16 on high conf, got {act_hi:?}");
        // 5. Quantized-target online calibration (e.g. DWarp-v2 BF16 conf_head on Asym-TFQ5-3.00bpw):
        //    cal_scale = 0.90 lowers effective p0 from 0.72 -> 0.65, unlocking Tree-6 on crisp forks!
        let bf16_over = [0.72f32, 0.72, 0.65, 0.55, 0.45, 0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20];
        let act_cal = dwarp_pick_action_cal(&bf16_over, 16, 8, 1024, true, 0.40, 0.30, 0.90);
        assert!(matches!(act_cal, DwarpAction::Tree2 { n: 6 | 8, .. }), "expected calibrated Tree2, got {act_cal:?}");
    }

    #[test]
    fn tree2_root_leviathan_distribution_exact() {
        // Exact mirror of GPU `spec_verify_from_sorted_cands` (is_tree2=1, j=0) + host 2-stage
        // without-replacement accept loop across 4 challenging (p0, q0) pairs (including mismatched
        // supports and skewed forks). Verifies emitted root token matches exact target p0 (chi^2 pass).
        let cases: &[(&str, [f32; 6], [f32; 6])] = &[
            ("fork_aligned",   [0.45, 0.35, 0.10, 0.05, 0.03, 0.02], [0.40, 0.38, 0.12, 0.05, 0.03, 0.02]),
            ("fork_reversed",  [0.25, 0.55, 0.10, 0.05, 0.03, 0.02], [0.50, 0.25, 0.10, 0.08, 0.04, 0.03]),
            ("heavy_mismatch", [0.10, 0.15, 0.40, 0.20, 0.10, 0.05], [0.55, 0.25, 0.05, 0.05, 0.05, 0.05]),
            ("zero_q_tail",    [0.30, 0.25, 0.20, 0.15, 0.06, 0.04], [0.45, 0.35, 0.20, 0.00, 0.00, 0.00]),
        ];
        const TRIALS: usize = 300_000;
        let mut rng_state = 0xD2A7_2026_1234_5678u64;
        let mut next_u = || -> f32 {
            rng_state = splitmix64(rng_state);
            ((rng_state >> 40) as u32) as f32 * (1.0f32 / 16777216.0)
        };
        for &(name, p0, q0) in cases {
            let mut counts = [0u64; 6];
            let mut b_rescues = 0u64;
            for _ in 0..TRIALS {
                // Stage 1 draw A1 ~ q0
                let u0 = next_u();
                let mut acc = 0.0f32;
                let mut a1 = 5usize;
                for v in 0..6 { acc += q0[v]; if u0 < acc { a1 = v; break; } }
                let q_a1 = q0[a1];
                let rem_q: f32 = (0..6).filter(|&v| v != a1).map(|v| q0[v]).sum();

                // Stage 2 draw B1 ~ q^(1)_{A1} without replacement
                let u_b1 = next_u() * rem_q;
                let mut acc_b = 0.0f32;
                let mut b1 = (a1 + 1) % 6;
                for v in 0..6 {
                    if v == a1 || q0[v] <= 0.0 { continue; }
                    acc_b += q0[v];
                    if u_b1 < acc_b { b1 = v; break; }
                }
                let q1_b1 = q0[b1] / rem_q.max(1e-12);

                // Device-side Stage-1 residual p1 = norm(max(0, p0 - q0)) & Stage-2 residual r2 = norm(max(0, p1 - q1))
                let mut r1 = [0.0f32; 6];
                let mut z1 = 0.0f32;
                for v in 0..6 { r1[v] = (p0[v] - q0[v]).max(0.0); z1 += r1[v]; }
                let mut p1_b1 = 0.0f32;
                let mut r2 = [0.0f32; 6];
                let mut z2 = 0.0f32;
                if z1 > 1e-30 {
                    let inv_z1 = 1.0 / z1;
                    let inv_rem = 1.0 / rem_q.max(1e-12);
                    for v in 0..6 {
                        let p1v = r1[v] * inv_z1;
                        if v == b1 { p1_b1 = p1v; }
                        let q1v = if v != a1 { q0[v] * inv_rem } else { 0.0 };
                        r2[v] = (p1v - q1v).max(0.0);
                        z2 += r2[v];
                    }
                }
                // Host 2-stage accept loop
                let r_a1 = (p0[a1] / q_a1.max(1e-12)).min(1.0);
                let out = if next_u() < r_a1 {
                    a1
                } else {
                    let r_b1 = (p1_b1 / q1_b1.max(1e-12)).min(1.0);
                    if next_u() < r_b1 {
                        b_rescues += 1;
                        b1
                    } else {
                        let ur = next_u() * z2;
                        let mut ac = 0.0f32;
                        let mut ch = 5usize;
                        for v in 0..6 { ac += r2[v]; if ur < ac { ch = v; break; } }
                        ch
                    }
                };
                counts[out] += 1;
            }
            let mut chi2 = 0.0f64;
            let mut tvd = 0.0f64;
            for v in 0..6 {
                let exp = TRIALS as f64 * p0[v] as f64;
                let obs = counts[v] as f64;
                chi2 += (obs - exp) * (obs - exp) / exp;
                tvd += 0.5 * (obs / TRIALS as f64 - p0[v] as f64).abs();
            }
            // df=5: critical chi2 at p=0.001 is 20.52. Exact distribution gives chi2 ~ 5.
            assert!(
                chi2 < 20.5 && tvd < 0.004,
                "Tree2 2-stage Leviathan FAILED on {name}: chi2={chi2:.2} tvd={tvd:.5} b_rescues={b_rescues} counts={counts:?}"
            );
        }
    }

    #[test]
    fn dwarp_pick_action_prof_supports_m5_bpw_and_long_ctx() {
        // Confidence profile peaking around 4-5 tokens should select M=5 cleanly.
        let mid_conf = [0.95, 0.90, 0.82, 0.72, 0.15, 0.10, 0.05];
        let act = dwarp_pick_action_prof(&mid_conf, 8, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0);
        assert_eq!(act, DwarpAction::Chain(5), "expected M=5 for 4-draft plateau, got {act:?}");

        // Heavier MoE quant (4.00bpw) should pick <= M of lighter quant (2.33bpw) on borderline curves.
        let border = [0.90, 0.85, 0.75, 0.68, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05];
        let m_light = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088 * 0.777, 2.1), 4096, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let m_heavy = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088 * 1.333, 2.1), 4096, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        assert!(m_heavy <= m_light, "4.00bpw ({m_heavy}) should not exceed 2.33bpw ({m_light})");

        // Long context (128K vs 8K) must tighten M rather than saturating at 32K.
        let m_short = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088, 2.1), 8192, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let m_128k = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088, 2.1), 131072, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        assert!(m_128k <= m_short, "128K ctx ({m_128k}) should tighten verify width vs 8K ({m_short})");
    }

    #[test]
    fn dwarp_pass2_and_dual_block_latch() {
        // Real Pass-2 (b_cont_disc=0.96, ~0.6ms overhead on TP=8) still triggers Tree2 on clean forks.
        let fork = [0.50f32, 0.72, 0.65, 0.55, 0.45, 0.40, 0.35];
        let act_p2 = dwarp_pick_action_prof_ex(&fork, 8, (10.9, 0.088, 2.1), 1024, true, 0.50, 0.38, 1.0, true);
        assert!(matches!(act_p2, DwarpAction::Tree2 { n: 6 | 8, .. }),
            "expected Tree2 with Pass-2 on TP=8 fork, got {act_p2:?}");
        // Dual-block B=8 path never emits Chain(12) or Chain(16).
        let hi8 = [0.97f32; 7];
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 8, (10.9, 0.088, 2.1), 1024, true, 0.03, 0.02, 1.0, true),
            DwarpAction::Chain(8),
        );
        // Packed concurrent DWarp caps: b=3 -> m_cap=5, b=4 -> m_cap=4.
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 5, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0, false),
            DwarpAction::Chain(5),
        );
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 4, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0, false),
            DwarpAction::Chain(4),
        );
    }
}


/// NUMERICS-BITWISE coupled acceptance: `xs[j]` is the target's own draw for row j (a leaf column),
/// `bonus` the draw for the row after the last draft. Emits the accepted drafts then the first
/// disagreeing draw (or the bonus): the emitted tokens are xs[0..], independent of the drafts.
pub(crate) fn coupled_accept(drafts: &[u32], xs: &[u32], bonus: u32) -> (Vec<u32>, usize) {
    let mut out = Vec::with_capacity(drafts.len() + 1);
    for (j, &d) in drafts.iter().enumerate() {
        let x = xs[j];
        out.push(x);
        if x != d { return (out, j); }
    }
    out.push(bonus);
    (out, drafts.len())
}

#[cfg(test)]
mod coupled_accept_tests {
    use super::coupled_accept;
    #[test]
    fn emitted_stream_does_not_depend_on_drafts() {
        let xs = [5u32, 6, 7, 8];
        assert_eq!(coupled_accept(&[5, 6, 7], &xs[..3], 8), (vec![5, 6, 7, 8], 3)); // all accepted + bonus
        assert_eq!(coupled_accept(&[5, 9, 7], &xs[..3], 8), (vec![5, 6], 1));       // reject at row 1 -> x_1
        assert_eq!(coupled_accept(&[1, 2, 3], &xs[..3], 8), (vec![5], 0));          // reject at row 0 -> x_0
        assert_eq!(coupled_accept(&[], &[], 5), (vec![5], 0));                      // no drafts -> plain step
        for d in [[5u32, 6, 7], [5, 6, 0], [0, 0, 0]] {
            let (e, _) = coupled_accept(&d, &xs[..3], 8);
            assert_eq!(&e[..], &xs[..e.len()]); // every outcome is a prefix of the target's own draws
        }
    }
}
