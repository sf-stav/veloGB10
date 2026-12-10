//! S6 / S8 / PV1: speculative decoding with the bundled drafter inside the serve worker (`model::serve::worker`, which
//! keeps its queue, interleaved prefill and prefix cache). Every decode iteration is one round over the decoding lanes:
//!   1. each lane that drafts this round runs the drafter (8 block rows) and picks its count c_l from the drafter's
//!      confidences (exact look-ahead stop, `policy.rs`), capped so the verify rows fit `GpuModel::verify_lanes`
//!      (<= 48 rows, <= 16 a lane: 7 drafts a lane at 1..4 lanes), by the served context and the request's budget;
//!   2. ONE `verify_lanes` call (a CUDA graph per row count) over every lane's [next, d_1..d_c] (a lane that does not
//!      draft verifies just its next token = a plain decode step; every row is bit-identical to its 1-row decode);
//!   3. per lane the exact accept on the device, the drafter commit of the accepted rows (from the verify's taps),
//!      emission.
//! Whether an iteration speculates at all is decided per lane count from the realised throughput of past
//! speculative vs plain iterations (`Ctl`, with periodic probes); `--mtp on` always speculates.
//! Requests with top_p < 1 or top_k > 0 draft too (S8): their accept runs on the host against the truncated target rows
//! (`policy::trunc_probs`, the law `cpu_sample` draws from) with the same exact rule; counted (`spec_trunc_rounds`).
//! Prefix cache: the drafter's lane state is saved / restored with the target's at prompt ends (`MtpSnap`).

use super::super::model::serve::{
    apply_verify_penalties, cpu_sample_min_p, emit_tok, has_penalties, mix, needs_cpu,
    sample_from_topk128_min_p, trunc_support_from_topk128_min_p, Active,
};
use super::super::model::{GpuModel, Lane, TopK128Row, Work, MAX_OUT};
use super::super::serve::metrics as mt;
use super::gpu::{DraftReq, LMAX};
use super::policy::{HwCost, Policy};
use super::spec::Spec;
use super::super::gpu::dp;
use crate::copy_span::Proposal as CsProposal;
use std::sync::atomic::{AtomicBool, Ordering};

/// Wave 3A (C12): `--ragged-spec-budget on|off` (default `on`: optimal greedy confidence prefix allocation across lanes).
static RAGGED_BUDGET: AtomicBool = AtomicBool::new(true);
/// Wave 3A (C5): `--suffix-drafter on|off` (default `on`: free Grace-CPU suffix extension of greedy neural drafts up to 15 tokens).
static SUFFIX_DRAFTER: AtomicBool = AtomicBool::new(true);

pub fn ragged_budget_on() -> bool { RAGGED_BUDGET.load(Ordering::Relaxed) }
pub fn suffix_drafter_on() -> bool { SUFFIX_DRAFTER.load(Ordering::Relaxed) }

pub fn set_ragged_budget_from_args(args: &[String]) -> anyhow::Result<bool> {
    let raw = crate::opt_or_arg(args, "--ragged-spec-budget").map(|s| s.trim().to_ascii_lowercase());
    let on = match raw.as_deref() {
        None | Some("on" | "1" | "true") => true,
        Some("off" | "0" | "false") => false,
        Some(other) => anyhow::bail!("--ragged-spec-budget {other}: expected on (default) or off"),
    };
    RAGGED_BUDGET.store(on, Ordering::Relaxed);
    Ok(on)
}

pub fn set_suffix_drafter_from_args(args: &[String]) -> anyhow::Result<bool> {
    let raw = crate::opt_or_arg(args, "--suffix-drafter").map(|s| s.trim().to_ascii_lowercase());
    let on = match raw.as_deref() {
        None | Some("on" | "1" | "true") => true,
        Some("off" | "0" | "false") => false,
        Some(other) => anyhow::bail!("--suffix-drafter {other}: expected on (default) or off"),
    };
    SUFFIX_DRAFTER.store(on, Ordering::Relaxed);
    Ok(on)
}

#[derive(Clone, Debug)]
pub struct SpecOpts {
    /// `--mtp on`: draft every round (no back-off to plain decode when speculation loses)
    pub force: bool,
    /// most drafts per round for a lane alone (`--inkling2-mtp-max-drafts` 1..7, or `--inkling2-dwarp-max-drafts` 1..15)
    pub max_drafts: usize,
    /// Optional external DFlash2 drafter directory (`--draft-dir`); None uses bundled `mtp.safetensors`.
    pub draft_dir: Option<std::path::PathBuf>,
    /// Optional DWarp-v1 drafter (`--spec-source dwarp --draft-dir <dir>`); strictly opt-in!
    pub dwarp: Option<super::dwarp::DwarpOpts>,
}

pub enum SpecSnap {
    Bundled(super::gpu::MtpSnap),
    DFlash2(super::dflash2::Df2Snap),
    Dwarp(super::dwarp::DwarpSnap),
}

enum SpecBackend {
    Bundled(Spec),
    DFlash2 {
        dev: super::dflash2::Df2Dev,
        w: Vec<super::dflash2::Df2Work>,
        lanes: Vec<super::dflash2::Df2Lane>,
    },
    Dwarp {
        dev: super::dwarp::DwarpDev,
        batch: super::dwarp::DwarpBatchWork,
        w: Vec<super::dwarp::DwarpWork>,
        lanes: Vec<super::dwarp::DwarpLane>,
    },
}

/// Most verify rows per lane (`GpuModel::verify_lanes`: <= `g.max_verify_rows()` total, <= 16 per lane; every row
/// bit-identical to its 1-row decode).
pub(in crate::inkling2) const LANE_ROWS: usize = 16;

/// Whether an iteration speculates, per number of active lanes: the realised throughput (tokens emitted by all lanes
/// per ms of the iteration) of speculative vs plain iterations, each a ratio of decayed sums (tokens / ms, so a noisy
/// per-round count does not bias it), with a probe of the other mode every PROBE iterations. Decided from past
/// iterations only (exact for sampled requests, `policy.rs`).
struct Ctl { tok: [[f64; 2]; 17], ms: [[f64; 2]; 17], n: [[u32; 2]; 17], since: [u32; 17] }
const PROBE: u32 = 48;
const KEEP: f64 = 0.97;
impl Ctl {
    fn new() -> Ctl { Ctl { tok: [[0.0; 2]; 17], ms: [[0.0; 2]; 17], n: [[0; 2]; 17], since: [0; 17] } }
    fn rate(&self, l: usize, k: usize) -> f64 { self.tok[l][k] / self.ms[l][k].max(1e-9) }
    /// true = speculate this iteration
    fn decide(&mut self, lanes: usize) -> bool {
        let l = lanes.min(16);
        // warm-up: 8 speculative and 4 plain iterations at this lane count
        if self.n[l][1] < 8 { return true; }
        if self.n[l][0] < 4 { return false; }
        let best = self.rate(l, 1) >= self.rate(l, 0);
        self.since[l] += 1;
        if self.since[l] >= PROBE { self.since[l] = 0; return !best; }
        best
    }
    fn learn(&mut self, lanes: usize, spec: bool, tokens: usize, ms: f64) {
        let (l, k) = (lanes.min(16), spec as usize);
        self.tok[l][k] = self.tok[l][k] * KEEP + tokens as f64;
        self.ms[l][k] = self.ms[l][k] * KEEP + ms;
        self.n[l][k] += 1;
    }
}

/// The speculative side of the serve worker (`model::serve::worker`): the drafter, its per-lane state, the per-lane
/// count policies and the speculate-or-plain controller. The worker keeps its queue, lanes, interleaved prefill and
/// prefix cache; it calls `commit_prefill` after every prefill chunk, `admit` when a lane takes a request, the snapshot
/// functions at prompt ends / prefix hits, and `step` for each decode iteration.
pub struct SpecState { be: SpecBackend, o: SpecOpts, pol: Vec<Policy>, hw: HwCost, ctl: Ctl }

impl SpecState {
    pub fn new(g: &GpuModel, pack: &super::super::pack::Inkling2Pack, ws: &mut Work, lanes: usize, max_ctx: usize, o: SpecOpts)
               -> anyhow::Result<SpecState> {
        let be = if let Some(ref dw) = o.dwarp {
            let dev = super::dwarp::DwarpDev::load(g, pack, dw)?;
            let batch = dev.new_batch_work(&g.dev, lanes, g.rank.world)?;
            let w = (0..lanes).map(|_| dev.new_work(&g.dev)).collect::<anyhow::Result<Vec<_>>>()?;
            let ls = (0..lanes).map(|_| dev.new_lane(&g.dev, max_ctx)).collect::<anyhow::Result<Vec<_>>>()?;
            let mut t = g.dev.alloc_zeros::<u16>(super::super::model::CHUNK * dev.ntaps * dev.hidden)?;
            g.dev.memset_zeros(&mut t)?;
            ws.taps = Some(t);
            ws.tap_visits = dev.tap_visits();
            SpecBackend::Dwarp { dev, batch, w, lanes: ls }
        } else if let Some(ref ddir) = o.draft_dir {
            let dev = super::dflash2::Df2Dev::load(g, ddir)?;
            let w = (0..lanes).map(|_| dev.new_work(&g.dev)).collect::<anyhow::Result<Vec<_>>>()?;
            let ls = (0..lanes).map(|_| dev.new_lane(&g.dev)).collect::<anyhow::Result<Vec<_>>>()?;
            let mut t = g.dev.alloc_zeros::<u16>(super::super::model::CHUNK * dev.geom.tap_concat_dim())?;
            g.dev.memset_zeros(&mut t)?;
            ws.taps = Some(t);
            ws.tap_visits = dev.tap_visits();
            SpecBackend::DFlash2 { dev, w, lanes: ls }
        } else {
            SpecBackend::Bundled(Spec::new(g, pack, ws, lanes, max_ctx)?)
        };
        let md = o.max_drafts;
        let (step0, row0, draft0) = if o.dwarp.is_some() {
            if g.rank.world >= 2 { (11.0, 0.35, 2.2) } else { (22.0, 1.0, 3.9) }
        } else if g.rank.world >= 4 && g.cfg.hidden >= 4096 {
            (18.0, 3.2, 3.6)
        } else {
            (31.0, 2.5, 10.0)
        };
        let mut hw = HwCost::new(step0, row0, draft0);
        if o.dwarp.is_some() {
            hw.min_slope = if g.rank.world >= 2 { 0.15 } else { 0.25 };
        }
        Ok(SpecState { be, o, pol: (0..lanes).map(|_| Policy::new(step0, row0, draft0, md)).collect(), hw, ctl: Ctl::new() })
    }
    /// A lane takes a new request: its count policy restarts from the cluster's shared learned timings.
    pub fn admit(&mut self, li: usize) {
        let mut p = Policy::new(self.hw.verify_ms[1], self.hw.default_slope, self.hw.draft_ms.max(1.0), self.o.max_drafts);
        self.hw.apply_to(&mut p);
        self.pol[li] = p;
        if let SpecBackend::Dwarp { lanes, .. } = &mut self.be {
            lanes[li].reset_carry();
        }
    }
    /// The drafter context of the `m` prefill rows just run for lane `li` at `p0..` (taps of that forward).
    pub fn commit_prefill(&mut self, g: &GpuModel, ws: &Work, li: usize, m: usize, p0: usize) -> anyhow::Result<()> {
        if g.tp.is_some() {
            g.mirror_op(super::super::tp::Op::MtpCommit { lane: li, tap_off: 0, rows: m, p0 })?;
        }
        let taps = dp(ws.taps.as_ref().unwrap());
        match &mut self.be {
            SpecBackend::Bundled(sp) => sp.dev.commit_ctx(g.k, &mut sp.w[li], &sp.lanes[li], taps, m, p0),
            SpecBackend::DFlash2 { dev, w, lanes } => dev.commit_ctx(g.k, &mut w[li], &lanes[li], taps, m, p0),
            SpecBackend::Dwarp { dev, w, lanes, .. } => dev.commit_ctx(g.k, &mut w[li], &lanes[li], taps, m, p0),
        }
    }
    pub fn new_snap(&self, g: &GpuModel, li: usize) -> anyhow::Result<SpecSnap> {
        match &self.be {
            SpecBackend::Bundled(sp) => Ok(SpecSnap::Bundled(sp.dev.new_snap(&g.dev, &sp.lanes[li])?)),
            SpecBackend::DFlash2 { dev, lanes, .. } => Ok(SpecSnap::DFlash2(dev.new_snap(&g.dev, &lanes[li])?)),
            SpecBackend::Dwarp { dev, lanes, .. } => Ok(SpecSnap::Dwarp(dev.new_snap(&g.dev, &lanes[li])?)),
        }
    }
    pub fn snap_save(&self, _g: &GpuModel, li: usize, s: &mut SpecSnap) -> anyhow::Result<()> {
        match (&self.be, s) {
            (SpecBackend::Bundled(sp), SpecSnap::Bundled(ms)) => sp.dev.snap_copy(&sp.lanes[li], ms, true),
            (SpecBackend::DFlash2 { dev, lanes, .. }, SpecSnap::DFlash2(ds)) => dev.snap_copy(&lanes[li], ds, true),
            (SpecBackend::Dwarp { dev, lanes, .. }, SpecSnap::Dwarp(ds)) => dev.snap_copy(&lanes[li], ds, true),
            _ => anyhow::bail!("spec snap backend mismatch"),
        }
    }
    pub fn snap_restore(&self, _g: &GpuModel, li: usize, s: &SpecSnap) -> anyhow::Result<()> {
        match (&self.be, s) {
            (SpecBackend::Bundled(sp), SpecSnap::Bundled(ms)) => sp.dev.snap_copy(&sp.lanes[li], ms, false),
            (SpecBackend::DFlash2 { dev, lanes, .. }, SpecSnap::DFlash2(ds)) => dev.snap_copy(&lanes[li], ds, false),
            (SpecBackend::Dwarp { dev, lanes, .. }, SpecSnap::Dwarp(ds)) => dev.snap_copy(&lanes[li], ds, false),
            _ => anyhow::bail!("spec snap backend mismatch"),
        }
    }
    /// One decode iteration over the decoding lanes `rows`: a speculative round, or (controller) a plain step through
    /// the same verify entry. Emits the tokens and finishes requests.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(&mut self, g: &GpuModel, ws: &mut Work, lanes: &mut [Lane], act: &mut [Option<Active>], rows: &[usize], v: usize, eos: &[u32],
                       copy_rec: Option<&mut crate::copy_record::CopyRecord>, allow_spec: bool)
                -> anyhow::Result<()> {
        // KV pool: the worker maps LANE_ROWS rows ahead of every lane before a speculative round;
        // when it cannot, degrade cleanly to a single-row verify (no write past mapped rows).
        let spec = allow_spec && (self.o.force || self.ctl.decide(rows.len()));
        let t0 = std::time::Instant::now();
        let tokens = match &mut self.be {
            SpecBackend::Bundled(sp) => round(g, ws, lanes, sp, &mut self.pol, &mut self.hw, act, rows, &self.o, spec, v, eos,
                                              if allow_spec { copy_rec } else { None }, allow_spec)?,
            SpecBackend::DFlash2 { dev, w, lanes: df_lanes } => {
                round_df2(g, ws, lanes, dev, w, df_lanes, &mut self.pol, act, rows, &self.o, spec, v, eos)?
            }
            SpecBackend::Dwarp { dev, batch, w, lanes: dw_lanes } => {
                round_dwarp(g, ws, lanes, dev, batch, w, dw_lanes, &mut self.pol, &mut self.hw, act, rows, &self.o, spec, v, eos,
                            if allow_spec { copy_rec } else { None }, allow_spec)?
            }
        };
        self.ctl.learn(rows.len(), spec, tokens, t0.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn round_df2(
    g: &GpuModel, ws: &mut Work, lanes: &mut [Lane],
    dev: &super::dflash2::Df2Dev, df_w: &mut [super::dflash2::Df2Work], df_lanes: &[super::dflash2::Df2Lane],
    pol: &mut [Policy], act: &mut [Option<Active>], rows: &[usize],
    o: &SpecOpts, spec: bool, v: usize, eos: &[u32],
) -> anyhow::Result<usize> {
    let t0 = std::time::Instant::now();
    let max_rows = g.max_verify_rows();
    let cap = (max_rows / rows.len()).min(LANE_ROWS).saturating_sub(1).min(o.max_drafts).min(dev.block - 1);
    let mut plan: Vec<(usize, Vec<u32>, Vec<f32>)> = vec![(0, vec![], vec![]); rows.len()];
    for (k, &i) in rows.iter().enumerate() {
        let a = act[i].as_ref().unwrap();
        let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(
            lanes[i].max_ctx.saturating_sub(lanes[i].pos + 1).min(a.req.max_new.saturating_sub(a.gen + 1)),
            a.think_budget.as_ref(),
        ) };
        let lcap = cap.min(room);
        if !(spec && lcap > 0) { continue; }
        let seed = mix(a.req.seed ^ mix(a.step ^ 0x5bec));
        let d = dev.draft(g, &mut df_w[i], &df_lanes[i], a.next, lanes[i].pos, a.req.temperature, seed, lcap)?;
        let c = pol[i].choose(&d.conf, lcap.min(d.conf.len()));
        plan[k] = (c, d.toks, d.conf);
    }
    let t1 = std::time::Instant::now();
    let mut toks_l: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let mut t = vec![act[i].as_ref().unwrap().next];
        t.extend_from_slice(&plan[k].1[..c]);
        toks_l.push(t);
    }
    let segs: Vec<(usize, &[u32])> = rows.iter().zip(&toks_l).map(|(&i, t)| (i, &t[..])).collect();
    let nrows: usize = toks_l.iter().map(|t| t.len()).sum();
    let any_pen = rows.iter().any(|&i| has_penalties(&act[i].as_ref().unwrap().req));
    let all_greedy = rows.iter().all(|&i| act[i].as_ref().unwrap().req.temperature <= 0.0);
    let any_schema = rows.iter().any(|&i| act[i].as_ref().unwrap().schema.is_some());
    ws.greedy_head = !any_pen && !any_schema && all_greedy && nrows <= MAX_OUT;
    g.verify_lanes(ws, lanes, &segs, true)?;
    ws.greedy_head = false;
    if any_pen {
        apply_verify_penalties(g, ws, rows, act, &toks_l)?;
    }
    if any_schema {
        apply_verify_schema_masks(g, ws, rows, act, &plan, nrows, v)?;
    }
    mt::inc(&mt::FWD_DECODE_STEPS);
    mt::add(&mt::FWD_DECODE_ROWS, nrows as u64);
    let taps = dp(ws.taps.as_ref().unwrap());
    let tap_rb = dev.tap_row_bytes();
    let mut r0 = 0usize;
    let mut tokens = 0usize;
    let lfull = if all_greedy { None } else { Some(g.logits_host(ws, nrows)?) };
    let gpu_toks = if all_greedy {
        Some(g.sample(ws, &vec![0.0f32; nrows], &vec![0u64; nrows])?)
    } else { None };
    let draft_ms = (t1 - t0).as_secs_f64() * 1e3;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let a = act[i].as_ref().unwrap();
        let p0 = lanes[i].pos;
        let mut acc = 0usize;
        let mut nt = 0u32;
        if let Some(ref gt) = gpu_toks {
            for j in 0..c {
                if gt[r0 + j] == plan[k].1[j] { acc += 1; } else { nt = gt[r0 + j]; break; }
            }
            if acc == c { nt = gt[r0 + c]; }
            mt::add(&mt::FWD_GPU_SAMPLED, (acc + 1) as u64);
        } else {
            let lh = lfull.as_ref().unwrap();
            let seed = mix(a.req.seed ^ mix(a.step ^ 0x7c0b));
            for j in 0..c {
                let tok = cpu_sample_min_p(&lh[(r0 + j) * v..(r0 + j + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, mix(seed ^ (j as u64)));
                if tok == plan[k].1[j] { acc += 1; } else { nt = tok; break; }
            }
            if acc == c {
                nt = cpu_sample_min_p(&lh[(r0 + c) * v..(r0 + c + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, mix(seed ^ (c as u64)));
            }
            mt::add(&mt::FWD_CPU_SAMPLED, (acc + 1) as u64);
        }
        dev.commit_ctx(g.k, &mut df_w[i], &df_lanes[i], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
        lanes[i].pos += acc + 1;
        r0 += c + 1;
        let mut emitted = plan[k].1[..acc].to_vec();
        emitted.push(nt);
        tokens += emitted.len();
        if plan[k].1.is_empty() {
            pol[i].learn_plain(verify_ms);
            mt::inc(&mt::SPEC_PLAIN_ROWS);
        } else {
            pol[i].learn(&plan[k].2, c, acc, verify_ms, draft_ms / rows.len() as f64);
            mt::inc(&mt::SPEC_ROUNDS);
            mt::add(&mt::SPEC_DRAFTED, c as u64);
            mt::add(&mt::SPEC_ACCEPTED, acc as u64);
            if acc < mt::SPEC_ACCEPT_HIST.len() { mt::inc(&mt::SPEC_ACCEPT_HIST[acc]); }
        }
        let mut a = act[i].take().unwrap();
        let mut alive = true;
        for &t in &emitted {
            a.next = t;
            a.step += 1;
            a.gen_toks.push(t);
            if !emit_tok(&mut a, eos, lanes[i].max_ctx, lanes[i].pos) { alive = false; break; }
        }
        if alive { act[i] = Some(a); }
    }
    Ok(tokens)
}

/// Exact sparse truncated speculative accept on `<= 128` surviving target candidates per row.
/// Mathematically identical to `policy::accept_lazy` against full-vocab `trunc_probs` + `softmax_t`,
/// because outside the truncated target support `S_j`, `p_j(i) = 0` so `(p_j(i) - q_j(i))+ = 0` identically!
pub(crate) fn accept_sparse_trunc(
    c: usize,
    drafts: &[u32],
    supps: &[Vec<(u32, f64)>],
    dl_sparse: &[f32],
    k_stride: usize,
    lse_q: &[f32],
    t: f32,
    u: &[f64],
    v: f64,
) -> (usize, u32) {
    let it = 1.0f64 / (t as f64);
    let mut a = 0usize;
    while a < c {
        let d = drafts[a];
        if let Some(pos) = supps[a].iter().position(|&(id, _)| id == d) {
            let p_d = supps[a][pos].1;
            let q_d = ((dl_sparse[a * k_stride + pos] as f64) * it - (lse_q[a] as f64)).exp();
            if !(u[a] < p_d / q_d) {
                break;
            }
            a += 1;
        } else {
            // p_a(d) == 0 -> guaranteed reject!
            break;
        }
    }
    if a == c {
        let mut ord: Vec<(u32, f64)> = supps[c].clone();
        ord.sort_unstable_by_key(|&(id, _)| id);
        let mut acc = 0.0f64;
        for &(id, pr) in &ord {
            acc += pr;
            if v < acc { return (c, id); }
        }
        return (c, ord.last().map_or(0, |&(id, _)| id));
    }
    let mut w: Vec<(u32, f64)> = Vec::with_capacity(supps[a].len());
    let mut s = 0.0f64;
    let lq = lse_q[a] as f64;
    for (pos, &(id, pr)) in supps[a].iter().enumerate() {
        let q = ((dl_sparse[a * k_stride + pos] as f64) * it - lq).exp();
        let rw = (pr - q).max(0.0);
        if rw > 0.0 {
            w.push((id, rw));
            s += rw;
        }
    }
    if !(s > 0.0) {
        // Numerical tie guard: fall back to target support
        let mut ord: Vec<(u32, f64)> = supps[a].clone();
        ord.sort_unstable_by_key(|&(id, _)| id);
        let mut acc = 0.0f64;
        for &(id, pr) in &ord {
            acc += pr;
            if v < acc { return (a, id); }
        }
        return (a, ord.last().map_or(0, |&(id, _)| id));
    }
    w.sort_unstable_by_key(|&(id, _)| id);
    let thresh = v * s;
    let mut acc = 0.0f64;
    for &(id, rw) in &w {
        acc += rw;
        if thresh < acc { return (a, id); }
    }
    (a, w.last().unwrap().0)
}

#[allow(clippy::too_many_arguments)]
fn round(g: &GpuModel, ws: &mut Work, lanes: &mut [Lane], sp: &mut Spec, pol: &mut [Policy], hw: &mut HwCost, act: &mut [Option<Active>], rows: &[usize],
         o: &SpecOpts, spec: bool, v: usize, eos: &[u32], mut copy_rec: Option<&mut crate::copy_record::CopyRecord>, multi_row: bool) -> anyhow::Result<usize> {
    let t0 = std::time::Instant::now();
    let max_rows = g.max_verify_rows();
    let per_lane_cap = (max_rows / rows.len()).min(LANE_ROWS).saturating_sub(1);
    let mtp_cap = per_lane_cap.min(o.max_drafts);
    let ragged = rows.len() > 1 && ragged_budget_on();
    // 1. drafts: Priority 1 = Copy-Span + Cross-Request CopyRecord (zero-cost prompt/history n-gram proposals, up to 15 tokens!),
    //            Priority 2 = bundled MTP drafter (up to 7 tokens; ragged allocator distributes P <= 48 across lanes by confidence!).
    let mut plan: Vec<(usize, Vec<u32>, Vec<f32>)> = vec![(0, vec![], vec![]); rows.len()]; // (c, drafts, conf)
    let mut cs_props: Vec<Option<CsProposal>> = vec![None; rows.len()];
    let mut reqs: Vec<(usize, DraftReq)> = Vec::new(); // (index in rows, request)
    let mut cs_drafts_used = 0usize;
    for (k, &i) in rows.iter().enumerate() {
        let a = act[i].as_mut().unwrap();
        let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(
            lanes[i].max_ctx.saturating_sub(lanes[i].pos + 1).min(a.req.max_new.saturating_sub(a.gen + 1)),
            a.think_budget.as_ref(),
        ) };
        let cs_cap = if multi_row { per_lane_cap.min(room) } else { 0 };
        if cs_cap >= 1 {
            if let Some(prop) = a.copy_span.as_mut().and_then(|cs| cs.propose_with(cs_cap, copy_rec.as_deref_mut())) {
                if !prop.tokens.is_empty() {
                    let c = prop.tokens.len();
                    cs_drafts_used += c;
                    plan[k] = (c, prop.tokens.clone(), Vec::new());
                    cs_props[k] = Some(prop);
                    continue;
                }
            }
        }
        let cap = if ragged { o.max_drafts.min(room) } else { mtp_cap.min(room) };
        if !(spec && cap > 0) { continue; }
        let seed = mix(a.req.seed ^ mix(a.step ^ 0x5bec));
        reqs.push((k, DraftReq { lane: i, anchor: a.next, p: lanes[i].pos, t: a.req.temperature, seed, cap }));
    }
    let mut draft_results: Vec<(usize, DraftReq, super::gpu::Draft)> = Vec::with_capacity(reqs.len());
    for grp in reqs.chunks(LMAX) {
        let rq: Vec<DraftReq> = grp.iter().map(|x| x.1).collect();
        if g.tp.is_some() {
            g.mirror_op(super::super::tp::Op::DraftMulti {
                reqs: rq.iter().map(|r| (r.lane, r.anchor, r.p, r.t, r.seed, r.cap)).collect(),
            })?;
        }
        let ds = {
            let pr = &*pol;
            sp.dev.draft_multi(g, &mut sp.batch, &mut sp.w, &sp.lanes, &rq, &mut |l, j, cf| pr[rq[l].lane].more(cf, j, rq[l].cap))?
        };
        for (&(k, r), d) in grp.iter().zip(ds) {
            draft_results.push((k, r, d));
        }
    }
    if ragged && !draft_results.is_empty() {
        // Wave 3A (C12): Provably-optimal & exact-stopping-rule Greedy Marginal Frontier allocator across all active lanes!
        let draft_budget = max_rows.saturating_sub(rows.len() + cs_drafts_used);
        let pol_refs: Vec<&Policy> = draft_results.iter().map(|(_, r, _)| &pol[r.lane]).collect();
        let conf_refs: Vec<&[f32]> = draft_results.iter().map(|(_, _, d)| d.conf.as_slice()).collect();
        let caps: Vec<usize> = draft_results.iter().map(|(_, r, d)| r.cap.min(d.conf.len())).collect();
        let alloc = super::policy::allocate_ragged_budget(&pol_refs, &conf_refs, &caps, draft_budget, 0.15);
        for ((k, _r, d), c) in draft_results.into_iter().zip(alloc) {
            plan[k] = (c, d.toks, d.conf);
        }
    } else {
        for (k, r, d) in draft_results {
            hw.apply_to(&mut pol[r.lane]);
            let c = pol[r.lane].choose(&d.conf, r.cap.min(d.conf.len()));
            plan[k] = (c, d.toks, d.conf);
        }
    }
    // Wave 3A (C5): Free Grace-CPU suffix extension on greedy lanes when verify still fits inside ONE 16-row MMA tile!
    if multi_row && suffix_drafter_on() {
        let mut tot_rows: usize = plan.iter().map(|p| p.0 + 1).sum();
        let tile_cap = 16usize.min(max_rows);
        if tot_rows < tile_cap {
            for (k, &i) in rows.iter().enumerate() {
                let c0 = plan[k].0;
                // Wave 4B-v2: allow SuffixDrafter whenever neural draft is likely to reach c0 (`p_reach >= 0.25`)
                // even if HwCost chose c0 = 2..5 (prevents calibrated HwCost from starving suffix extension on code!).
                let p_reach: f64 = plan[k].2.iter().take(c0).map(|&cf| pol[i].est(cf)).product();
                let suffix_ok = c0 >= o.max_drafts.min(6) || (c0 >= 1 && p_reach >= 0.25);
                if cs_props[k].is_some() || !suffix_ok || tot_rows >= tile_cap { continue; }
                let a = act[i].as_ref().unwrap();
                if a.req.temperature > 0.0 || needs_cpu(&a.req) { continue; }
                let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(
            lanes[i].max_ctx.saturating_sub(lanes[i].pos + 1).min(a.req.max_new.saturating_sub(a.gen + 1)),
            a.think_budget.as_ref(),
        ) };
                let lane_left = (LANE_ROWS - 1).min(room).saturating_sub(c0);
                let max_ext = lane_left.min(tile_cap - tot_rows).min(8);
                if max_ext == 0 { continue; }
                // Bounded tail slice (<= 32K tokens) so 495K contexts stay O(1) < 5 us!
                let g_len = a.gen_toks.len();
                let p_keep = 32_768usize.saturating_sub(g_len).min(a.req.prompt.len());
                let p_start = a.req.prompt.len() - p_keep;
                let mut ctx_tail = Vec::with_capacity(p_keep + g_len + 1);
                ctx_tail.extend_from_slice(&a.req.prompt[p_start..]);
                ctx_tail.extend_from_slice(&a.gen_toks);
                if ctx_tail.last().copied() != Some(a.next) {
                    ctx_tail.push(a.next);
                }
                let ext = crate::suffix_draft::extend_greedy_draft(&ctx_tail, &plan[k].1[..c0], max_ext, copy_rec.as_deref());
                if !ext.is_empty() {
                    plan[k].1.truncate(c0);
                    plan[k].1.extend_from_slice(&ext);
                    plan[k].0 = c0 + ext.len();
                    tot_rows += ext.len();
                }
            }
        }
    }
    let t1 = std::time::Instant::now();
    // 2. one verify forward
    let mut toks_l: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let mut t = vec![act[i].as_ref().unwrap().next];
        t.extend_from_slice(&plan[k].1[..c]);
        toks_l.push(t);
    }
    let segs: Vec<(usize, &[u32])> = rows.iter().zip(&toks_l).map(|(&i, t)| (i, &t[..])).collect();
    let nrows: usize = toks_l.iter().map(|t| t.len()).sum();
    // Certified Lazy LM Head (100% mathematically bit-exact greedy argmax) for up to 48 greedy verify rows (disabled if penalties active)!
    let any_pen = rows.iter().any(|&i| has_penalties(&act[i].as_ref().unwrap().req));
    let any_schema = rows.iter().any(|&i| act[i].as_ref().unwrap().schema.is_some());
    ws.greedy_head = !any_pen && !any_schema && nrows <= MAX_OUT && rows.iter().all(|&i| act[i].as_ref().unwrap().req.temperature <= 0.0);
    g.verify_lanes(ws, lanes, &segs, true)?;
    ws.greedy_head = false;
    if any_pen {
        apply_verify_penalties(g, ws, rows, act, &toks_l)?;
    }
    if any_schema {
        apply_verify_schema_masks(g, ws, rows, act, &plan, nrows, v)?;
    }
    let ids_len = nrows;
    mt::inc(&mt::FWD_DECODE_STEPS);
    mt::add(&mt::FWD_DECODE_ROWS, ids_len as u64);
    // 3. accept, commit, emit
    let taps = dp(ws.taps.as_ref().unwrap());
    let tap_rb = sp.dev.tap_row_bytes();
    let vn = sp.dev.n;

    // Precompute row offsets for every lane in this verify batch
    let mut row_offs = Vec::with_capacity(rows.len());
    let mut acc_r0 = 0usize;
    for k in 0..rows.len() {
        row_offs.push(acc_r0);
        acc_r0 += plan[k].0 + 1;
    }

    // Fast GPU path #1: batch-sample all Copy-Span GPU lanes AND all greedy MTP lanes (rows.len() >= 1!)
    // in ONE single `g.sample` call (eliminates ink6_accept + extra dtoh on c1, supports C5 suffix extensions up to 15 drafts,
    // and collapses 16 sequential accept_tp syncs at c16 to 1!).
    let is_batched_greedy = |k: usize, i: usize| -> bool {
        rows.len() >= 1
            && cs_props[k].is_none()
            && !needs_cpu(&act[i].as_ref().unwrap().req)
            && act[i].as_ref().unwrap().req.temperature <= 0.0
    };
    let any_batch_gpu = rows.iter().enumerate().any(|(k, &i)| {
        (cs_props[k].is_some() && !needs_cpu(&act[i].as_ref().unwrap().req)) || is_batched_greedy(k, i)
    });
    let cs_gpu_toks: Option<Vec<u32>> = if any_batch_gpu {
        let mut temps = vec![0.0f32; ids_len];
        let mut seeds = vec![0u64; ids_len];
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            let c = plan[k].0;
            let r0 = row_offs[k];
            let is_cs_gpu = cs_props[k].is_some() && !needs_cpu(&a.req);
            for j in 0..=c {
                if is_cs_gpu {
                    temps[r0 + j] = a.req.temperature;
                    seeds[r0 + j] = mix(a.req.seed ^ mix(a.step + j as u64));
                }
            }
        }
        Some(g.sample(ws, &temps, &seeds)?)
    } else {
        None
    };

    // Fast GPU path #2: if ANY lane uses top_p < 1.0 or top_k > 0, extract exact GPU top-128 ONCE (< 30 us, ~8 KB RDMA!)
    let any_trunc = rows.iter().any(|&i| needs_cpu(&act[i].as_ref().unwrap().req));
    let tk_rows: Option<Vec<TopK128Row>> = if any_trunc {
        let mut inv_t = vec![1.0f32; ids_len];
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            let c = plan[k].0;
            let r0 = row_offs[k];
            let it = if a.req.temperature > 0.0 { 1.0 / a.req.temperature } else { 1.0 };
            for j in 0..=c { inv_t[r0 + j] = it; }
        }
        Some(g.vp_topk128(ws, ids_len, &inv_t)?)
    } else {
        None
    };

    // Build exact sparse supports for top_p / top_k lanes; ONLY trigger full 200K vocab gather if any row overflows top-128!
    let mut lane_supps: Vec<Option<Vec<Vec<(u32, f64)>>>> = vec![None; rows.len()];
    let mut need_full_fallback = false;
    if let Some(ref tkr) = tk_rows {
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            if !needs_cpu(&a.req) { continue; }
            let c = plan[k].0;
            let r0 = row_offs[k];
            let mut supps = Vec::with_capacity(c + 1);
            let mut ok = true;
            for j in 0..=c {
                if let Some(s) = trunc_support_from_topk128_min_p(&tkr[r0 + j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k) {
                    supps.push(s);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok { lane_supps[k] = Some(supps); } else { need_full_fallback = true; }
        }
    }

    let host_rows: Option<Vec<f32>> = if need_full_fallback {
        let lfull = g.logits_full(ws, ids_len)?;
        g.k.sync()?;
        let mut h = vec![0f32; ids_len * v];
        let r = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(h.as_mut_ptr() as *mut std::ffi::c_void, lfull, ids_len * v * 4) };
        anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "verify rows to host: {r:?}");
        Some(h)
    } else { None };

    let mut results: Vec<(usize, Vec<u32>)> = Vec::with_capacity(rows.len());
    let mut pending_commits: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(rows.len());
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let r0 = row_offs[k];
        let a = act[i].as_ref().unwrap();
        let p0 = lanes[i].pos;
        let (acc, toks) = if cs_props[k].is_some() || is_batched_greedy(k, i) {
            // Copy-Span exact target verification (lossless for greedy, temp-only, and top_p/top_k)
            // OR batched greedy MTP verification (all greedy lanes sampled in ONE g.sample call!).
            let mut acc = 0usize;
            let mut nt = 0u32;
            if let Some(ref gt) = cs_gpu_toks {
                if !needs_cpu(&a.req) {
                    for j in 0..c {
                        if gt[r0 + j] == plan[k].1[j] { acc += 1; } else { nt = gt[r0 + j]; break; }
                    }
                    if acc == c { nt = gt[r0 + c]; }
                    mt::add(&mt::FWD_GPU_SAMPLED, (acc + 1) as u64);
                }
            }
            if needs_cpu(&a.req) {
                let tkr = tk_rows.as_ref().unwrap();
                for j in 0..=c {
                    let seed = mix(a.req.seed ^ mix(a.step + j as u64));
                    let tok = if let Some(tok) = sample_from_topk128_min_p(&tkr[r0 + j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed) {
                        mt::inc(&mt::FWD_GPU_SAMPLED);
                        tok
                    } else {
                        mt::inc(&mt::FWD_CPU_SAMPLED);
                        let lh = host_rows.as_ref().unwrap();
                        cpu_sample_min_p(&lh[(r0 + j) * v..(r0 + j + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)
                    };
                    if j < c && tok == plan[k].1[j] { acc += 1; } else { nt = tok; break; }
                }
            }
            pending_commits.push((i, r0, acc + 1, p0));
            let mut tt = plan[k].1[..acc].to_vec();
            tt.push(nt);
            (acc, tt)
        } else if needs_cpu(&a.req) && c > 0 {
            let (t, tp, tk) = (a.req.temperature, a.req.top_p, a.req.top_k);
            let seed = mix(a.req.seed ^ mix(a.step ^ 0x7c0b));
            let uni = |z: u64| ((mix(z) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u: Vec<f64> = (0..c).map(|j| uni(seed ^ (j as u64 + 1))).collect();
            let (acc, nt) = if let Some(ref supps) = lane_supps[k] {
                // Fast exact sparse truncated accept: gather draft logits ONLY at the <=128 target candidates!
                let k_stride = supps[..c].iter().map(|s| s.len()).max().unwrap_or(1).max(1);
                let mut qids = vec![u32::MAX; c * k_stride];
                for j in 0..c {
                    for (pos, &(id, _)) in supps[j].iter().enumerate() {
                        qids[j * k_stride + pos] = id;
                    }
                }
                if g.tp.is_some() {
                    g.mirror_op(super::super::tp::Op::MtpGatherIds { lane: i, rows: c, k_stride, ids: qids.clone() })?;
                }
                let dl_sparse = g.gather_sparse_ids(ws, dp(&sp.w[i].step), c, k_stride, &qids)?;
                let mut lse_q = vec![0.0f32; c];
                g.dev.dtoh_sync_copy_into(&sp.w[i].lse_q.slice(0..c), &mut lse_q)?;
                mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                let (a_cnt, tok) = accept_sparse_trunc(c, &plan[k].1[..c], supps, &dl_sparse, k_stride, &lse_q, t, &u, uni(seed ^ 0xff));
                mt::add(&mt::FWD_GPU_SAMPLED, (a_cnt + 1) as u64);
                (a_cnt, tok)
            } else {
                // Rare exact fallback for ultra-flat distributions whose nucleus > 128 tokens
                let l = host_rows.as_ref().unwrap();
                let mut st = vec![0f32; c * v];
                if g.tp.is_some() {
                    g.mirror_op(super::super::tp::Op::MtpGatherStep { lane: i, c })?;
                    let sfull = g.gather_vocab_rows(dp(&sp.w[i].step), c)?;
                    g.k.sync()?;
                    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(st.as_mut_ptr() as *mut std::ffi::c_void, sfull, c * v * 4) };
                    anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "draft step rows to host: {r:?}");
                } else {
                    g.k.sync()?;
                    g.dev.dtoh_sync_copy_into(&sp.w[i].step.slice(0..c * v), &mut st)?;
                }
                let d: Vec<usize> = plan[k].1[..c].iter().map(|&x| x as usize).collect();
                let (a_cnt, tok) = super::policy::accept_lazy(c, &d, &mut |j| super::policy::trunc_probs_min_p(&l[(r0 + j) * v..(r0 + j + 1) * v], t, tp, a.req.min_p, tk),
                                                              &mut |j| super::policy::softmax_t(&st[j * v..(j + 1) * v], t), &u, uni(seed ^ 0xff));
                mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                mt::add(&mt::FWD_CPU_SAMPLED, (a_cnt + 1) as u64);
                (a_cnt, tok as u32)
            };
            let mut tt = plan[k].1[..acc].to_vec();
            tt.push(nt);
            pending_commits.push((i, r0, acc + 1, p0));
            (acc, tt)
        } else if needs_cpu(&a.req) {
            let seed = mix(a.req.seed ^ mix(a.step));
            let nt = if let Some(tok) = tk_rows.as_ref().and_then(|tkr| sample_from_topk128_min_p(&tkr[r0], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)) {
                mt::inc(&mt::FWD_GPU_SAMPLED);
                tok
            } else {
                mt::inc(&mt::FWD_CPU_SAMPLED);
                let l = host_rows.as_ref().unwrap();
                cpu_sample_min_p(&l[r0 * v..(r0 + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)
            };
            pending_commits.push((i, r0, 1, p0));
            (0, vec![nt])
        } else {
            let seed = mix(a.req.seed ^ mix(a.step ^ 0xacc));
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::MtpAccept { lane: i, r0, c, t: a.req.temperature, seed, p0 })?;
            }
            let (acc, nt) = sp.dev.accept_tp(g, &mut sp.w[i], dp(&ws.logits) + (r0 * vn * 4) as u64, c, a.req.temperature, seed)?;
            sp.dev.commit_ctx(g.k, &mut sp.w[i], &sp.lanes[i], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
            mt::add(&mt::FWD_GPU_SAMPLED, (acc + 1) as u64);
            let mut t = plan[k].1[..acc].to_vec();
            t.push(nt);
            (acc, t)
        };
        lanes[i].pos += acc + 1;
        results.push((acc, toks));
    }
    if pending_commits.len() > 1 {
        if g.tp.is_some() {
            g.mirror_op(super::super::tp::Op::MtpCommitBatch { items: pending_commits.clone() })?;
        }
        sp.dev.commit_ctx_batch(g.k, &mut sp.batch, &mut sp.w, &sp.lanes, taps, &pending_commits)?;
    } else if let Some(&(li, r0, nrows_c, p0)) = pending_commits.first() {
        if g.tp.is_some() {
            g.mirror_op(super::super::tp::Op::MtpCommit { lane: li, tap_off: r0, rows: nrows_c, p0 })?;
        }
        sp.dev.commit_ctx(g.k, &mut sp.w[li], &sp.lanes[li], taps + (r0 * tap_rb) as u64, nrows_c, p0)?;
    }
    let draft_ms = (t1 - t0).as_secs_f64() * 1e3;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    if rows.len() == 1 {
        hw.learn_verify(nrows, verify_ms);
        if cs_props[0].is_none() && !plan[0].1.is_empty() {
            hw.learn_draft(draft_ms);
        }
    }
    let tokens: usize = results.iter().map(|r| r.1.len()).sum();
    for (k, &i) in rows.iter().enumerate() {
        let (c, acc) = (plan[k].0, results[k].0);
        if cs_props[k].is_some() {
            mt::inc(&mt::SPEC_ROUNDS);
            mt::add(&mt::SPEC_DRAFTED, c as u64);
            mt::add(&mt::SPEC_ACCEPTED, acc as u64);
            if acc < mt::SPEC_ACCEPT_HIST.len() { mt::inc(&mt::SPEC_ACCEPT_HIST[acc]); }
        } else if plan[k].1.is_empty() {
            pol[i].learn_plain(verify_ms);
            mt::inc(&mt::SPEC_PLAIN_ROWS);
        } else {
            let c_mtp = c.min(plan[k].2.len());
            let acc_mtp = acc.min(c_mtp);
            pol[i].learn(&plan[k].2, c_mtp, acc_mtp, verify_ms, draft_ms / rows.len() as f64);
            mt::inc(&mt::SPEC_ROUNDS);
            mt::add(&mt::SPEC_DRAFTED, c as u64);
            mt::add(&mt::SPEC_ACCEPTED, acc as u64);
            if acc < mt::SPEC_ACCEPT_HIST.len() { mt::inc(&mt::SPEC_ACCEPT_HIST[acc]); }
        }
        let mut a = act[i].take().unwrap();
        if let Some(cs) = a.copy_span.as_mut() {
            cs.commit(cs_props[k].as_ref(), acc, &results[k].1);
        }
        let mut alive = true;
        for &t in &results[k].1 {
            a.next = t;
            a.step += 1;
            a.gen_toks.push(t);
            if !emit_tok(&mut a, eos, lanes[i].max_ctx, lanes[i].pos) { alive = false; break; }
        }
        if alive {
            act[i] = Some(a);
        } else if let Some(rec) = copy_rec.as_deref_mut() {
            if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
            rec.add_reply(&a.req.prompt, &a.gen_toks);
        }
    }
    Ok(tokens)
}

#[allow(clippy::too_many_arguments)]
fn round_dwarp(
    g: &GpuModel, ws: &mut Work, lanes: &mut [Lane],
    dev: &super::dwarp::DwarpDev, dw_batch: &mut super::dwarp::DwarpBatchWork,
    dw_w: &mut [super::dwarp::DwarpWork], dw_lanes: &mut [super::dwarp::DwarpLane],
    pol: &mut [Policy], hw: &mut HwCost, act: &mut [Option<Active>], rows: &[usize],
    o: &SpecOpts, spec: bool, v: usize, eos: &[u32], mut copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    multi_row: bool,
) -> anyhow::Result<usize> {
    let t0 = std::time::Instant::now();
    let max_rows = g.max_verify_rows();
    let per_lane_cap = (max_rows / rows.len()).min(LANE_ROWS).saturating_sub(1);
    let dw_cap = per_lane_cap.min(o.max_drafts).min(dev.block - 1);
    let ragged = rows.len() > 1 && ragged_budget_on();

    let mut plan: Vec<(usize, Vec<u32>, Vec<f32>)> = vec![(0, vec![], vec![]); rows.len()];
    let mut cs_props: Vec<Option<CsProposal>> = vec![None; rows.len()];
    let mut cs_drafts_used = 0usize;
    let mut drafted_k = vec![0usize; rows.len()];
    let mut lane_cap = vec![0usize; rows.len()];
    let mut dw_reqs: Vec<(usize, super::dwarp::DwarpDraftReq)> = Vec::new();
    let mut draft_results: Vec<(usize, usize, usize, super::dwarp::DwarpDraft)> = Vec::new(); // (k, lane, k_run, draft)

    for (k, &i) in rows.iter().enumerate() {
        let a = act[i].as_mut().unwrap();
        let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(
            lanes[i].max_ctx.saturating_sub(lanes[i].pos + 1).min(a.req.max_new.saturating_sub(a.gen + 1)),
            a.think_budget.as_ref(),
        ) };
        let cs_cap = if multi_row { per_lane_cap.min(room) } else { 0 };
        if cs_cap >= 1 {
            if let Some(prop) = a.copy_span.as_mut().and_then(|cs| cs.propose_with(cs_cap, copy_rec.as_deref_mut())) {
                if !prop.tokens.is_empty() {
                    let c = prop.tokens.len();
                    cs_drafts_used += c;
                    plan[k] = (c, prop.tokens.clone(), Vec::new());
                    cs_props[k] = Some(prop);
                    continue;
                }
            }
        }
        let cap = if ragged {
            o.max_drafts.min(dev.block - 1).min(room)
        } else {
            dw_cap.min(room)
        };
        if !(spec && cap > 0) { continue; }
        let k_run = dw_lanes[i].k_for_round(a.req.temperature, cap);
        drafted_k[k] = k_run;
        lane_cap[k] = cap;
        let seed = mix(a.req.seed ^ mix(a.step ^ 0x5bec));
        let carry = if dev.opts.edit { dw_lanes[i].carry_toks.clone() } else { Vec::new() };
        dw_reqs.push((k, super::dwarp::DwarpDraftReq {
            lane: i, anchor: a.next, p: lanes[i].pos,
            temp: a.req.temperature, top_p: a.req.top_p,
            seed, max_steps: k_run, carry,
        }));
    }

    if dw_reqs.len() >= 2 && dev.opts.shortlist > 0 {
        for grp in dw_reqs.chunks(super::dwarp::DWARP_LMAX) {
            let rq: Vec<super::dwarp::DwarpDraftReq> = grp.iter().map(|x| x.1.clone()).collect();
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::DwarpDraftMulti {
                    reqs: rq.iter().map(|r| (r.lane, r.anchor, r.p, r.temp, r.top_p, r.seed, r.max_steps, r.carry.clone())).collect(),
                })?;
            }
            let ds = dev.draft_multi(g, dw_batch, dw_w, dw_lanes, &rq)?;
            for ((k, r), d) in grp.iter().zip(ds) {
                draft_results.push((*k, r.lane, r.max_steps, d));
            }
        }
    } else {
        for (k, r) in dw_reqs {
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::DwarpDraft {
                    lane: r.lane, anchor: r.anchor, p: r.p,
                    temp: r.temp, top_p: r.top_p,
                    seed: r.seed, max_steps: r.max_steps, carry: r.carry.clone(),
                })?;
            }
            let d = dev.draft(
                g, &mut dw_w[r.lane], &dw_lanes[r.lane], r.anchor, r.p,
                r.temp, r.top_p, r.seed, r.max_steps, &r.carry,
            )?;
            draft_results.push((k, r.lane, r.max_steps, d));
        }
    }

    let scores_vec: Vec<Vec<f32>> = draft_results.iter().map(|(_, li, _, d)| {
        let temp = act[*li].as_ref().unwrap().req.temperature;
        super::dwarp::dwarp_policy_scores(temp, &d.conf, &d.pivot_p)
    }).collect();

    if ragged && !draft_results.is_empty() {
        let draft_budget = max_rows.saturating_sub(rows.len() + cs_drafts_used);
        let pol_refs: Vec<&Policy> = draft_results.iter().map(|(_, li, _, _)| &pol[*li]).collect();
        let conf_refs: Vec<&[f32]> = scores_vec.iter().map(|s| s.as_slice()).collect();
        let caps: Vec<usize> = draft_results.iter().zip(&scores_vec).map(|((_, _, cap, _), s)| (*cap).min(s.len())).collect();
        let alloc = super::policy::allocate_ragged_budget(&pol_refs, &conf_refs, &caps, draft_budget, 0.15);
        for (((k, _li, _cap, d), sc), c) in draft_results.into_iter().zip(scores_vec).zip(alloc) {
            plan[k] = (c, d.toks, sc);
        }
    } else {
        for ((k, li, cap, d), sc) in draft_results.into_iter().zip(scores_vec) {
            hw.apply_to(&mut pol[li]);
            let c = pol[li].choose(&sc, cap.min(sc.len()));
            plan[k] = (c, d.toks, sc);
        }
    }

    // C5: Free Grace-CPU suffix extension on greedy lanes when verify still fits inside ONE 16-row MMA tile
    if multi_row && suffix_drafter_on() {
        let mut tot_rows: usize = plan.iter().map(|p| p.0 + 1).sum();
        let tile_cap = 16usize.min(max_rows);
        if tot_rows < tile_cap {
            for (k, &i) in rows.iter().enumerate() {
                let c0 = plan[k].0;
                let p_reach: f64 = plan[k].2.iter().take(c0).map(|&cf| pol[i].est(cf)).product();
                let suffix_ok = c0 >= o.max_drafts.min(6) || (c0 >= 1 && p_reach >= 0.25);
                if cs_props[k].is_some() || !suffix_ok || tot_rows >= tile_cap { continue; }
                let a = act[i].as_ref().unwrap();
                if a.req.temperature > 0.0 || needs_cpu(&a.req) { continue; }
                let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(
            lanes[i].max_ctx.saturating_sub(lanes[i].pos + 1).min(a.req.max_new.saturating_sub(a.gen + 1)),
            a.think_budget.as_ref(),
        ) };
                let lane_left = (LANE_ROWS - 1).min(room).saturating_sub(c0);
                let max_ext = lane_left.min(tile_cap - tot_rows).min(8);
                if max_ext == 0 { continue; }
                let g_len = a.gen_toks.len();
                let p_keep = 32_768usize.saturating_sub(g_len).min(a.req.prompt.len());
                let p_start = a.req.prompt.len() - p_keep;
                let mut ctx_tail = Vec::with_capacity(p_keep + g_len + 1);
                ctx_tail.extend_from_slice(&a.req.prompt[p_start..]);
                ctx_tail.extend_from_slice(&a.gen_toks);
                if ctx_tail.last().copied() != Some(a.next) { ctx_tail.push(a.next); }
                let ext = crate::suffix_draft::extend_greedy_draft(&ctx_tail, &plan[k].1[..c0], max_ext, copy_rec.as_deref());
                if !ext.is_empty() {
                    plan[k].1.truncate(c0);
                    plan[k].1.extend_from_slice(&ext);
                    plan[k].0 = c0 + ext.len();
                    tot_rows += ext.len();
                }
            }
        }
    }

    let t1 = std::time::Instant::now();
    // 2. one verify forward
    let mut toks_l: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let mut t = vec![act[i].as_ref().unwrap().next];
        t.extend_from_slice(&plan[k].1[..c]);
        toks_l.push(t);
    }
    let segs: Vec<(usize, &[u32])> = rows.iter().zip(&toks_l).map(|(&i, t)| (i, &t[..])).collect();
    let nrows: usize = toks_l.iter().map(|t| t.len()).sum();
    let any_pen = rows.iter().any(|&i| has_penalties(&act[i].as_ref().unwrap().req));
    let any_schema = rows.iter().any(|&i| act[i].as_ref().unwrap().schema.is_some());
    ws.greedy_head = !any_pen && !any_schema && nrows <= MAX_OUT && rows.iter().all(|&i| act[i].as_ref().unwrap().req.temperature <= 0.0);
    g.verify_lanes(ws, lanes, &segs, true)?;
    ws.greedy_head = false;
    if any_pen {
        apply_verify_penalties(g, ws, rows, act, &toks_l)?;
    }
    if any_schema {
        apply_verify_schema_masks(g, ws, rows, act, &plan, nrows, v)?;
    }
    let ids_len = nrows;
    mt::inc(&mt::FWD_DECODE_STEPS);
    mt::add(&mt::FWD_DECODE_ROWS, ids_len as u64);

    // 3. accept, commit, carry-over update, emit
    let taps = dp(ws.taps.as_ref().unwrap());
    let tap_rb = dev.tap_row_bytes();
    let vn = dev.n;

    let mut row_offs = Vec::with_capacity(rows.len());
    let mut acc_r0 = 0usize;
    for k in 0..rows.len() {
        row_offs.push(acc_r0);
        acc_r0 += plan[k].0 + 1;
    }

    let is_batched_greedy = |k: usize, i: usize| -> bool {
        cs_props[k].is_none()
            && !needs_cpu(&act[i].as_ref().unwrap().req)
            && act[i].as_ref().unwrap().req.temperature <= 0.0
    };
    let any_batch_gpu = rows.iter().enumerate().any(|(k, &i)| {
        (cs_props[k].is_some() && !needs_cpu(&act[i].as_ref().unwrap().req)) || is_batched_greedy(k, i)
    });
    let cs_gpu_toks: Option<Vec<u32>> = if any_batch_gpu {
        let mut temps = vec![0.0f32; ids_len];
        let mut seeds = vec![0u64; ids_len];
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            let c = plan[k].0;
            let r0 = row_offs[k];
            let is_cs_gpu = cs_props[k].is_some() && !needs_cpu(&a.req);
            for j in 0..=c {
                if is_cs_gpu {
                    temps[r0 + j] = a.req.temperature;
                    seeds[r0 + j] = mix(a.req.seed ^ mix(a.step + j as u64));
                }
            }
        }
        Some(g.sample(ws, &temps, &seeds)?)
    } else {
        None
    };

    let any_trunc = rows.iter().any(|&i| needs_cpu(&act[i].as_ref().unwrap().req));
    let tk_rows: Option<Vec<TopK128Row>> = if any_trunc {
        let mut inv_t = vec![1.0f32; ids_len];
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            let c = plan[k].0;
            let r0 = row_offs[k];
            let it = if a.req.temperature > 0.0 { 1.0 / a.req.temperature } else { 1.0 };
            for j in 0..=c { inv_t[r0 + j] = it; }
        }
        Some(g.vp_topk128(ws, ids_len, &inv_t)?)
    } else {
        None
    };

    let mut lane_supps: Vec<Option<Vec<Vec<(u32, f64)>>>> = vec![None; rows.len()];
    let mut need_full_fallback = false;
    if let Some(ref tkr) = tk_rows {
        for (k, &i) in rows.iter().enumerate() {
            let a = act[i].as_ref().unwrap();
            if !needs_cpu(&a.req) { continue; }
            let c = plan[k].0;
            let r0 = row_offs[k];
            let mut supps = Vec::with_capacity(c + 1);
            let mut ok = true;
            for j in 0..=c {
                if let Some(s) = trunc_support_from_topk128_min_p(&tkr[r0 + j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k) {
                    supps.push(s);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok { lane_supps[k] = Some(supps); } else { need_full_fallback = true; }
        }
    }

    let host_rows: Option<Vec<f32>> = if need_full_fallback {
        let lfull = g.logits_full(ws, ids_len)?;
        g.k.sync()?;
        let mut h = vec![0f32; ids_len * v];
        let r = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(h.as_mut_ptr() as *mut std::ffi::c_void, lfull, ids_len * v * 4) };
        anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "dwarp verify rows to host: {r:?}");
        Some(h)
    } else { None };

    let mut results: Vec<(usize, Vec<u32>)> = Vec::with_capacity(rows.len());
    for (k, &i) in rows.iter().enumerate() {
        let c = plan[k].0;
        let r0 = row_offs[k];
        let a = act[i].as_ref().unwrap();
        let p0 = lanes[i].pos;
        let mut cached_sub: Option<(Vec<i32>, Vec<f32>, Vec<f32>)> = None;
        let (acc, toks) = if cs_props[k].is_some() || is_batched_greedy(k, i) {
            let mut acc = 0usize;
            let mut nt = 0u32;
            if let Some(ref gt) = cs_gpu_toks {
                if !needs_cpu(&a.req) {
                    for j in 0..c {
                        if gt[r0 + j] == plan[k].1[j] { acc += 1; } else { nt = gt[r0 + j]; break; }
                    }
                    if acc == c { nt = gt[r0 + c]; }
                    mt::add(&mt::FWD_GPU_SAMPLED, (acc + 1) as u64);
                }
            }
            if needs_cpu(&a.req) {
                let tkr = tk_rows.as_ref().unwrap();
                for j in 0..=c {
                    let seed = mix(a.req.seed ^ mix(a.step + j as u64));
                    let tok = if let Some(tok) = sample_from_topk128_min_p(&tkr[r0 + j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed) {
                        mt::inc(&mt::FWD_GPU_SAMPLED);
                        tok
                    } else {
                        mt::inc(&mt::FWD_CPU_SAMPLED);
                        let lh = host_rows.as_ref().unwrap();
                        cpu_sample_min_p(&lh[(r0 + j) * v..(r0 + j + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)
                    };
                    if j < c && tok == plan[k].1[j] { acc += 1; } else { nt = tok; break; }
                }
            }
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::MtpCommit { lane: i, tap_off: r0, rows: acc + 1, p0 })?;
            }
            dev.commit_ctx(g.k, &mut dw_w[i], &dw_lanes[i], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
            let mut tt = plan[k].1[..acc].to_vec();
            tt.push(nt);
            (acc, tt)
        } else if needs_cpu(&a.req) && c > 0 {
            let (t, tp, tk) = (a.req.temperature, a.req.top_p, a.req.top_k);
            let seed = mix(a.req.seed ^ mix(a.step ^ 0x7c0b));
            let uni = |z: u64| ((mix(z) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u: Vec<f64> = (0..c).map(|j| uni(seed ^ (j as u64 + 1))).collect();
            let (acc, nt) = if dev.opts.shortlist > 0 {
                let (sub_ids, sub_lgs, lse_q) = dev.download_shortlist(g, &dw_w[i], c)?;
                let sl = dev.opts.shortlist;
                let res = if let Some(ref supps) = lane_supps[k] {
                    mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                    let (a_cnt, tok) = super::dwarp::accept_sparse_trunc_sub(
                        c, &plan[k].1[..c], supps, &sub_ids, &sub_lgs, sl, &lse_q, t, &u, uni(seed ^ 0xff),
                    );
                    mt::add(&mt::FWD_GPU_SAMPLED, (a_cnt + 1) as u64);
                    (a_cnt, tok)
                } else {
                    // Ultra-flat nucleus > 128 fallback: full target trunc_probs vs shortlist q
                    let l = host_rows.as_ref().unwrap();
                    let d: Vec<usize> = plan[k].1[..c].iter().map(|&x| x as usize).collect();
                    let it = 1.0f64 / (t as f64);
                    let (a_cnt, tok) = super::policy::accept_lazy(
                        c, &d,
                        &mut |j| super::policy::trunc_probs_min_p(&l[(r0 + j) * v..(r0 + j + 1) * v], t, tp, a.req.min_p, tk),
                        &mut |j| {
                            let mut q = vec![0.0f64; v];
                            for s in 0..sl {
                                let id = sub_ids[j * sl + s] as usize;
                                if id < v {
                                    q[id] = ((sub_lgs[j * sl + s] as f64) * it - (lse_q[j] as f64)).exp();
                                }
                            }
                            q
                        },
                        &u, uni(seed ^ 0xff),
                    );
                    mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                    mt::add(&mt::FWD_CPU_SAMPLED, (a_cnt + 1) as u64);
                    (a_cnt, tok as u32)
                };
                cached_sub = Some((sub_ids, sub_lgs, lse_q));
                res
            } else if let Some(ref supps) = lane_supps[k] {
                let step_buf = dw_w[i].step.as_ref().expect("dwarp full-vocab step buffer");
                let k_stride = supps[..c].iter().map(|s| s.len()).max().unwrap_or(1).max(1);
                let mut qids = vec![u32::MAX; c * k_stride];
                for j in 0..c {
                    for (pos, &(id, _)) in supps[j].iter().enumerate() {
                        qids[j * k_stride + pos] = id;
                    }
                }
                if g.tp.is_some() {
                    g.mirror_op(super::super::tp::Op::MtpGatherIds { lane: i, rows: c, k_stride, ids: qids.clone() })?;
                }
                let dl_sparse = g.gather_sparse_ids(ws, dp(step_buf), c, k_stride, &qids)?;
                let mut lse_q = vec![0.0f32; c];
                g.dev.dtoh_sync_copy_into(&dw_w[i].lse_q.slice(0..c), &mut lse_q)?;
                mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                let (a_cnt, tok) = accept_sparse_trunc(c, &plan[k].1[..c], supps, &dl_sparse, k_stride, &lse_q, t, &u, uni(seed ^ 0xff));
                mt::add(&mt::FWD_GPU_SAMPLED, (a_cnt + 1) as u64);
                (a_cnt, tok)
            } else {
                let step_buf = dw_w[i].step.as_ref().expect("dwarp full-vocab step buffer");
                let l = host_rows.as_ref().unwrap();
                let mut st = vec![0f32; c * v];
                if g.tp.is_some() {
                    g.mirror_op(super::super::tp::Op::MtpGatherStep { lane: i, c })?;
                    let sfull = g.gather_vocab_rows(dp(step_buf), c)?;
                    g.k.sync()?;
                    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(st.as_mut_ptr() as *mut std::ffi::c_void, sfull, c * v * 4) };
                    anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "dwarp draft step rows to host: {r:?}");
                } else {
                    g.k.sync()?;
                    g.dev.dtoh_sync_copy_into(&step_buf.slice(0..c * v), &mut st)?;
                }
                let d: Vec<usize> = plan[k].1[..c].iter().map(|&x| x as usize).collect();
                let (a_cnt, tok) = super::policy::accept_lazy(
                    c, &d,
                    &mut |j| super::policy::trunc_probs_min_p(&l[(r0 + j) * v..(r0 + j + 1) * v], t, tp, a.req.min_p, tk),
                    &mut |j| super::policy::softmax_t(&st[j * v..(j + 1) * v], t),
                    &u, uni(seed ^ 0xff),
                );
                mt::inc(&mt::SPEC_TRUNC_ROUNDS);
                mt::add(&mt::FWD_CPU_SAMPLED, (a_cnt + 1) as u64);
                (a_cnt, tok as u32)
            };
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::MtpCommit { lane: i, tap_off: r0, rows: acc + 1, p0 })?;
            }
            dev.commit_ctx(g.k, &mut dw_w[i], &dw_lanes[i], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
            let mut tt = plan[k].1[..acc].to_vec();
            tt.push(nt);
            (acc, tt)
        } else if needs_cpu(&a.req) {
            let seed = mix(a.req.seed ^ mix(a.step));
            let nt = if let Some(tok) = tk_rows.as_ref().and_then(|tkr| sample_from_topk128_min_p(&tkr[r0], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)) {
                mt::inc(&mt::FWD_GPU_SAMPLED);
                tok
            } else {
                mt::inc(&mt::FWD_CPU_SAMPLED);
                let l = host_rows.as_ref().unwrap();
                cpu_sample_min_p(&l[r0 * v..(r0 + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seed)
            };
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::MtpCommit { lane: i, tap_off: r0, rows: 1, p0 })?;
            }
            dev.commit_ctx(g.k, &mut dw_w[i], &dw_lanes[i], taps + (r0 * tap_rb) as u64, 1, p0)?;
            (0, vec![nt])
        } else {
            let seed = mix(a.req.seed ^ mix(a.step ^ 0xacc));
            if g.tp.is_some() {
                g.mirror_op(super::super::tp::Op::DwarpAccept { lane: i, r0, c, t: a.req.temperature, seed, p0 })?;
            }
            let (acc, nt) = dev.accept_tp(g, &mut dw_w[i], dp(&ws.logits) + (r0 * vn * 4) as u64, c, a.req.temperature, seed)?;
            dev.commit_ctx(g.k, &mut dw_w[i], &dw_lanes[i], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
            mt::add(&mt::FWD_GPU_SAMPLED, (acc + 1) as u64);
            let mut t = plan[k].1[..acc].to_vec();
            t.push(nt);
            (acc, t)
        };
        // Plausibility-Gated Carry-Over Edit (Item #1): pass rejected tail drafts[acc + 1 .. c] into next
        // round's slots 1.. ONLY when the emitted correction token `nt` had q_acc(nt) >= 0.05 under DWarp's
        // step-`acc` post-Markov shortlist; otherwise clear to cold so stale tails never hurt slot 1.
        if dev.opts.edit && cs_props[k].is_none() && acc + 1 < c && acc < drafted_k[k] {
            let nt_emitted = *toks.last().unwrap();
            let sl = dev.opts.shortlist;
            let plausible = if sl == 0 {
                true
            } else if let Some((ref sids, ref slgs, ref lsq)) = cached_sub {
                let itc = if a.req.temperature > 0.0 { 1.0 / a.req.temperature } else { 1.0 };
                super::dwarp::carry_plausible_from_sub(
                    &sids[acc * sl..(acc + 1) * sl], &slgs[acc * sl..(acc + 1) * sl], lsq[acc], sl, itc, nt_emitted,
                )
            } else {
                dev.is_carry_plausible(g, &dw_w[i], acc, a.req.temperature, nt_emitted)?
            };
            if plausible {
                dw_lanes[i].carry_toks = plan[k].1[acc + 1..c].to_vec();
            } else {
                dw_lanes[i].carry_toks.clear();
            }
        } else {
            dw_lanes[i].carry_toks.clear();
        }
        if cs_props[k].is_none() && drafted_k[k] > 0 {
            let c_dw = c.min(plan[k].2.len());
            let acc_dw = acc.min(c_dw);
            dw_lanes[i].update_dyn_k(a.req.temperature, drafted_k[k], c_dw, acc_dw, lane_cap[k]);
        }
        lanes[i].pos += acc + 1;
        results.push((acc, toks));
    }

    let draft_ms = (t1 - t0).as_secs_f64() * 1e3;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    if rows.len() == 1 {
        hw.learn_verify(nrows, verify_ms);
        if cs_props[0].is_none() && !plan[0].1.is_empty() {
            hw.learn_draft(draft_ms);
        }
    }
    let tokens: usize = results.iter().map(|r| r.1.len()).sum();
    for (k, &i) in rows.iter().enumerate() {
        let (c, acc) = (plan[k].0, results[k].0);
        if cs_props[k].is_some() {
            mt::inc(&mt::SPEC_ROUNDS);
            mt::add(&mt::SPEC_DRAFTED, c as u64);
            mt::add(&mt::SPEC_ACCEPTED, acc as u64);
            if acc < mt::SPEC_ACCEPT_HIST.len() { mt::inc(&mt::SPEC_ACCEPT_HIST[acc]); }
        } else if plan[k].1.is_empty() {
            pol[i].learn_plain(verify_ms);
            mt::inc(&mt::SPEC_PLAIN_ROWS);
        } else {
            let c_dw = c.min(plan[k].2.len());
            let acc_dw = acc.min(c_dw);
            pol[i].learn(&plan[k].2, c_dw, acc_dw, verify_ms, draft_ms / rows.len() as f64);
            mt::inc(&mt::SPEC_ROUNDS);
            mt::add(&mt::SPEC_DRAFTED, c as u64);
            mt::add(&mt::SPEC_ACCEPTED, acc as u64);
            if acc < mt::SPEC_ACCEPT_HIST.len() { mt::inc(&mt::SPEC_ACCEPT_HIST[acc]); }
        }
        let mut a = act[i].take().unwrap();
        if let Some(cs) = a.copy_span.as_mut() {
            cs.commit(cs_props[k].as_ref(), acc, &results[k].1);
        }
        let mut alive = true;
        for &t in &results[k].1 {
            a.next = t;
            a.step += 1;
            a.gen_toks.push(t);
            if !emit_tok(&mut a, eos, lanes[i].max_ctx, lanes[i].pos) { alive = false; break; }
        }
        if alive {
            act[i] = Some(a);
        } else if let Some(rec) = copy_rec.as_deref_mut() {
            if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
            rec.add_reply(&a.req.prompt, &a.gen_toks);
        }
    }
    Ok(tokens)
}

/// Apply per-row JSON-schema allowed-token masks onto `ws.logits` for any constrained lane
/// participating in a speculative verify batch (schema lanes force `plan[k].0 == 0`, so row `r0`
/// is that lane's sole verify row).
fn apply_verify_schema_masks(
    g: &GpuModel,
    ws: &Work,
    rows: &[usize],
    act: &[Option<Active>],
    plan: &[(usize, Vec<u32>, Vec<f32>)],
    nrows: usize,
    v: usize,
) -> anyhow::Result<()> {
    let mut row_masks: Vec<Option<std::sync::Arc<Vec<u32>>>> = vec![None; nrows];
    let mut r0 = 0usize;
    let mut any = false;
    for (k, &i) in rows.iter().enumerate() {
        if let Some(s) = act[i].as_ref().and_then(|a| a.schema.as_ref()) {
            if s.is_armed() {
                if let Some(bs) = s.allowed_bitset() {
                    row_masks[r0] = Some(bs);
                    any = true;
                }
            }
        }
        r0 += plan[k].0 + 1;
    }
    if any {
        if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&row_masks, v) {
            g.apply_schema_mask(ws, nrows, &words, nw, &flags)?;
        }
    }
    Ok(())
}
