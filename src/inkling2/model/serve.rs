//! The GPU forward behind the Inkling-2 serve shell (`serve::forward::Forward`): one worker thread owns the model,
//! the work buffers and `lanes` sequences; HTTP handlers hand it jobs through a channel and stream back its tokens.
//!
//! Scheduling: a request waits in the queue for a free lane. Each loop iteration runs at most ONE prefill chunk
//! (2,048 rows, or 512 while other lanes decode, so a long prompt never stalls their streams for more than one
//! chunk) and then ONE decode step over every lane whose prompt is in (one CUDA graph replay, S4).
//! Prefix cache (`--prefix-cache on`, prefix.rs): at each prompt end the lane's sliding-window / conv-ring state is
//! saved; a later request whose prompt starts with that whole prompt is admitted to that lane and resumes there.
//!
//! Sampling: temperature-only requests (the stock pack's default: temperature 1.0, no top-p / top-k) and greedy are
//! drawn on the GPU (Gumbel-max, exact); a request that sets top_p < 1 or top_k > 0 is drawn on the CPU from the
//! downloaded logits row (exact nucleus / top-k), counted in `velogb10_inkling2_cpu_sampled_tokens_total`.

use super::super::serve::forward::{End, Forward, Job};
use super::super::vision::gpu::VisionGpu;
use super::super::vision::serve::{TowerCache, VisionReq};
use super::super::serve::metrics as mt;
use super::lazy::{admission_extent, requested_bytes, Fit, Layout, LazyKv};
use super::prefix::{Entry, Snap};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::inkling2::mtp::serve::SpecSnap;
use super::{GpuModel, Lane, Seg, TopK128Row, Work, CHUNK, MAX_OUT};
use anyhow::{anyhow, Result};
use cudarc::driver::sys;
use crate::kv_vmm::{self, KvVmm, Mode};
use std::time::{Duration, Instant};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

pub(crate) enum Ev { Tok(u32), Done(Result<End>) }

pub(crate) struct Req {
    pub(crate) prompt: Vec<u32>,
    pub(crate) max_new: usize,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) min_p: f32,
    pub(crate) top_k: usize,
    pub(crate) repetition_penalty: f32,
    pub(crate) frequency_penalty: f32,
    pub(crate) presence_penalty: f32,
    pub(crate) seed: u64,
    pub(crate) think_budget: Option<crate::think_budget::ThinkBudget>,
    pub(crate) schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub(crate) arrived: std::time::Instant,
    pub(crate) vision: Option<Arc<VisionReq>>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) cached_tokens: Option<Arc<std::sync::atomic::AtomicUsize>>,
    pub(crate) out: Sender<Ev>,
}

#[inline]
pub(crate) fn has_penalties(r: &Req) -> bool {
    crate::sampler::penalties_active(r.repetition_penalty, r.frequency_penalty, r.presence_penalty)
}

/// Apply sparse OpenAI repetition/frequency/presence penalties across verify segments `[rows]` in lockstep.
/// Zero cost when no lane has non-default penalties.
pub(crate) fn apply_verify_penalties(
    g: &GpuModel,
    ws: &Work,
    rows: &[usize],
    act: &[Option<Active>],
    toks_l: &[Vec<u32>],
) -> Result<()> {
    if rows.iter().any(|&i| has_penalties(&act[i].as_ref().unwrap().req)) {
        let segs: Vec<(&[u32], &[u32], f32, f32, f32)> = rows
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let a = act[i].as_ref().unwrap();
                (
                    a.gen_toks.as_slice(),
                    toks_l[k].as_slice(),
                    a.req.repetition_penalty,
                    a.req.frequency_penalty,
                    a.req.presence_penalty,
                )
            })
            .collect();
        if let Some(sp) = crate::sampler::build_sparse_penalties(&segs) {
            g.apply_penalties_sparse(ws, &sp)?;
        }
    }
    if rows.iter().any(|&i| act[i].as_ref().unwrap().schema.as_ref().is_some_and(|s| s.is_armed())) {
        let mut row_masks: Vec<Option<Arc<Vec<u32>>>> = Vec::new();
        for (k, &i) in rows.iter().enumerate() {
            let b = act[i].as_ref().unwrap().schema.as_ref().and_then(|s| s.allowed_bitset());
            for _ in 0..toks_l[k].len() {
                row_masks.push(b.clone());
            }
        }
        if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&row_masks, g.cfg.vocab) {
            g.apply_schema_mask(ws, row_masks.len(), &words, nw, &flags)?;
        }
    }
    Ok(())
}

pub struct GpuForward { tx: Mutex<Sender<Req>>, eos: Vec<u32>, vision: bool, name: &'static str, alive: Arc<AtomicBool> }

struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// One owner from the first KV pool reservation through worker shutdown. Field order keeps lane views
/// and graph state ahead of the pool, and the model's CUDA context alive through pool cleanup.
struct WorkerState {
    ws: Work,
    lanes: Vec<Lane>,
    spec: Option<crate::inkling2::mtp::serve::SpecState>,
    vis: Option<VisionGpu>,
    pool: Option<KvVmm>,
    g: GpuModel,
}

impl Drop for WorkerState {
    fn drop(&mut self) {
        if self.pool.is_none() { return; }
        match self.g.dev.bind_to_thread() {
            Ok(()) => {
                let status = unsafe { sys::cuCtxSynchronize() };
                if status != sys::CUresult::CUDA_SUCCESS {
                    crate::reprintln!("inkling2 KV pool teardown: CUDA synchronization failed: {status:?}");
                }
            }
            Err(e) => crate::reprintln!("inkling2 KV pool teardown: CUDA context bind failed: {e:?}"),
        }
    }
}

/// Tower-output cache budget on the device (features of recently seen images).
const TOWER_CACHE_BYTES: usize = 256 << 20;

/// `pf` = prompt tokens prefilled so far (< prompt length: still prefilling, chunk by chunk between decode steps).
pub(crate) struct Active {
    pub(crate) req: Req,
    pub(crate) gen: usize,
    pub(crate) next: u32,
    pub(crate) step: u64,
    pub(crate) pf: usize,
    pub(crate) copy_span: Option<CopySpan>,
    pub(crate) gen_toks: Vec<u32>,
    pub(crate) think_budget: Option<crate::think_budget::ThinkBudget>,
    pub(crate) schema: Option<crate::json_schema::SchemaTracker>,
}

pub(crate) fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Exact top-k / nucleus sampling of one logits row on the CPU.
pub(crate) fn cpu_sample(l: &[f32], t: f32, top_p: f32, top_k: usize, seed: u64) -> u32 {
    cpu_sample_min_p(l, t, top_p, 0.0, top_k, seed)
}

/// Exact top-k / min-p / nucleus sampling of one logits row on the CPU.
pub(crate) fn cpu_sample_min_p(l: &[f32], t: f32, top_p: f32, min_p: f32, top_k: usize, seed: u64) -> u32 {
    if t <= 0.0 {
        let mut b = 0;
        for i in 1..l.len() { if l[i] > l[b] { b = i; } }
        return b as u32;
    }
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut kmax = if top_k > 0 { top_k.min(idx.len()) } else { idx.len() };
    let mx = l[idx[0]] as f64;
    let p: Vec<f64> = idx[..kmax].iter().map(|&i| ((l[i] as f64 - mx) / t as f64).exp()).collect();
    if min_p > 0.0 && kmax > 1 {
        let floor = min_p as f64;
        let mut m = 1usize;
        for (j, &x) in p.iter().enumerate().skip(1) {
            if x >= floor { m = j + 1; } else { break; }
        }
        kmax = m;
    }
    let tot: f64 = p[..kmax].iter().sum();
    let mut keep = kmax;
    if top_p < 1.0 {
        let mut c = 0.0;
        for (j, &x) in p[..kmax].iter().enumerate() { c += x / tot; if c >= top_p as f64 { keep = j + 1; break; } }
    }
    let s: f64 = p[..keep].iter().sum();
    let u = ((mix(seed) >> 11) as f64 + 0.5) / (1u64 << 53) as f64 * s;
    let mut c = 0.0;
    for j in 0..keep { c += p[j]; if u < c { return idx[j] as u32; } }
    idx[keep - 1] as u32
}

/// Exact truncated target support `[(token_id, prob)]` from a GPU `TopK128Row` (100% bit-exact to `cpu_sample`
/// and `policy::trunc_probs`). Returns `None` ONLY if `top_k > 128` or an ultra-flat distribution's `top_p`
/// nucleus exceeds 128 tokens (caller then falls back cleanly to exact full-vocab host logits).
pub(crate) fn trunc_support_from_topk128(row: &TopK128Row, t: f32, top_p: f32, top_k: usize) -> Option<Vec<(u32, f64)>> {
    trunc_support_from_topk128_min_p(row, t, top_p, 0.0, top_k)
}

/// Exact truncated target support with `min_p` from a GPU `TopK128Row` (bit-exact to `cpu_sample_min_p` / `trunc_probs_min_p`).
pub(crate) fn trunc_support_from_topk128_min_p(row: &TopK128Row, t: f32, top_p: f32, min_p: f32, top_k: usize) -> Option<Vec<(u32, f64)>> {
    if t <= 0.0 {
        let &( _, id ) = row.cands.first()?;
        return Some(vec![(id, 1.0)]);
    }
    if top_k > 128 || row.cands.is_empty() || !row.global_max.is_finite() {
        return None;
    }
    let mut kmax = if top_k > 0 { top_k.min(row.cands.len()) } else { row.cands.len() };
    let it = 1.0 / (t as f64);
    let mut p = Vec::with_capacity(kmax);
    let mut ksum = 0.0f64;
    for &(v, _) in &row.cands[..kmax] {
        let w = ((v as f64 - row.global_max) * it).exp();
        ksum += w;
        p.push(w);
    }
    if min_p > 0.0 && kmax > 0 {
        let floor = min_p as f64;
        let mut m = 1usize;
        for (j, &x) in p.iter().enumerate().skip(1) {
            if x >= floor { m = j + 1; } else { break; }
        }
        // If even candidate #128 cleared min_p with top_k == 0, fall back to full vocab.
        if m == kmax && top_k == 0 && row.cands.len() == 128 {
            return None;
        }
        kmax = m;
        ksum = p[..kmax].iter().sum();
    }
    let tot = if top_k > 0 || min_p > 0.0 { ksum } else { row.total_sumexp };
    if !(tot > 0.0) { return None; }
    let mut keep = kmax;
    if top_p < 1.0 {
        let mut c = 0.0f64;
        let mut hit = false;
        for (j, &x) in p[..kmax].iter().enumerate() {
            c += x / tot;
            if c >= top_p as f64 {
                keep = j + 1;
                hit = true;
                break;
            }
        }
        // If top_k == 0 && min_p == 0 and even all 128 candidates didn't reach top_p (ultra-flat distribution), fall back!
        if !hit && top_k == 0 && min_p <= 0.0 && row.cands.len() == 128 {
            return None;
        }
    }
    let s: f64 = p[..keep].iter().sum();
    if !(s > 0.0) { return None; }
    Some((0..keep).map(|j| (row.cands[j].1, p[j] / s)).collect())
}

/// Exact top-k / nucleus draw from a GPU `TopK128Row` (100% bit-exact to `cpu_sample`).
/// Returns `None` if full-vocab fallback is required.
pub(crate) fn sample_from_topk128(row: &TopK128Row, t: f32, top_p: f32, top_k: usize, seed: u64) -> Option<u32> {
    sample_from_topk128_min_p(row, t, top_p, 0.0, top_k, seed)
}

/// Exact top-k / min-p / nucleus draw from a GPU `TopK128Row` (100% bit-exact to `cpu_sample_min_p`).
pub(crate) fn sample_from_topk128_min_p(row: &TopK128Row, t: f32, top_p: f32, min_p: f32, top_k: usize, seed: u64) -> Option<u32> {
    if t <= 0.0 {
        return row.cands.first().map(|&(_, id)| id);
    }
    let supp = trunc_support_from_topk128_min_p(row, t, top_p, min_p, top_k)?;
    let u = ((mix(seed) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let mut c = 0.0f64;
    for &(id, pr) in &supp {
        c += pr;
        if u < c { return Some(id); }
    }
    supp.last().map(|&(id, _)| id)
}

/// S5: the vision tower (weights + scratch for the per-image cap). A pack without a usable tower serves text and says so.
pub(crate) fn load_vision(dev: &Arc<cudarc::driver::CudaDevice>, dir: &Path, image_max_tokens: usize) -> Option<VisionGpu> {
    match super::super::vision::VisionHost::load(dir).and_then(|h| VisionGpu::new(dev, &h, true)).and_then(|mut v| {
        v.ensure_scratch(1 + 4 * image_max_tokens)?;
        // warm-up: one small image through the tower (cuBLAS handle / heuristics, module first launches) so the first
        // image request does not pay it
        let warm = super::super::vision::preproc::PreImage { grid: super::super::vision::Grid { rows: 2, cols: 2 }, pixels: vec![0.0; 4 * 4800],
            hash: 0, src: (80, 80), resized: None, had_alpha: false };
        let out = dev.alloc_zeros::<f32>(4 * v.cfg.text_hidden)?;
        v.forward(&warm, super::super::gpu::dp(&out), None)?;
        dev.synchronize()?;
        Ok(v)
    }) {
        Ok(v) => {
            let side = ((image_max_tokens as f64).sqrt() * 40.0) as usize;
            crate::boot_report::notice(&format!("vision: tower loaded ({:.0} MB weights, {:.0} MB scratch); images up to --image-max-tokens {image_max_tokens} LM tokens (~{side} x {side} px; larger ones are downscaled to fit), tower cache {} MB",
                v.weight_bytes as f64 / 1e6, v.scratch_bytes(image_max_tokens) as f64 / 1e6, TOWER_CACHE_BYTES >> 20));
            mt::set(&mt::VIS_ON, 1);
            mt::set(&mt::VIS_MAX_TOKENS, image_max_tokens as u64);
            Some(v)
        }
        Err(e) => {
            crate::boot_report::notice(&format!("vision: the tower did not load ({e:#}); this server answers image requests with an error and serves text"));
            None
        }
    }
}

impl GpuForward {
    /// Load the model on device 0 and start the worker with `lanes` sequences of `max_ctx` positions.
    /// `spec`: Some(options) = speculative decoding with the bundled drafter (S6 / S8, `mtp::serve`), None = plain.
    #[allow(clippy::too_many_arguments)]
    pub fn start(dir: &Path, lanes: usize, max_ctx: usize, decode_tc: bool, prefix_on: bool, attn_single_pass: bool,
                 spec: Option<crate::inkling2::mtp::serve::SpecOpts>, image_max_tokens: usize, copy_span_on: bool, history_drafts_on: bool) -> Result<GpuForward> {
        if kv_vmm::requested_mode() == Some(Mode::Lazy) {
            requested_bytes(Mode::Lazy, kv_vmm::pool_bytes_from_opts())?;
        }
        let dev = cudarc::driver::CudaDevice::new(0).map_err(|e| anyhow!("CudaDevice::new(0): {e:?}"))?;
        let g = GpuModel::load(dir, &dev)?;
        Self::start_model(g, None, dir, lanes, max_ctx, decode_tc, prefix_on, attn_single_pass, spec, image_max_tokens, copy_span_on, history_drafts_on)
    }

    /// S-INK2-TP2: start the worker on an already loaded model (TP: rank 0 with deferred Ready barrier so
    /// Vision + Work + Lanes + MTP overlap with workers' shard + MTP loads!).
    #[allow(clippy::too_many_arguments)]
    pub fn start_model(mut g: GpuModel, pending_tp: Option<crate::inkling2::tp::launch::PendingHeadTp>, dir: &Path, lanes: usize, max_ctx: usize, decode_tc: bool, prefix_on: bool, attn_single_pass: bool,
                       spec: Option<crate::inkling2::mtp::serve::SpecOpts>, image_max_tokens: usize, copy_span_on: bool, history_drafts_on: bool) -> Result<GpuForward> {
        let dev = g.dev.clone();
        let name = match g.rank.world {
            1 => "inkling2-gpu-tp1",
            2 => "inkling2-gpu-tp2",
            3 => "inkling2-gpu-tp3",
            4 => "inkling2-gpu-tp4",
            6 => "inkling2-gpu-tp6",
            _ => "inkling2-gpu-tp8",
        };
        mt::set(&mt::TP_WORLD, g.rank.world as u64);
        // vision (TP: the tower runs on the head only; its features enter the prompt rows of the Forward op)
        let vis = load_vision(&dev, dir, image_max_tokens);
        // the speculative rounds verify through verify_lanes (CUDA-core decode attention, device positions)
        if decode_tc && spec.is_some() {
            crate::boot_report::notice("--inkling2-decode-attn-tc: a plain-decode diagnostic; speculation is on, so decode and verify use the lanes attention (the option is ignored)");
        }
        g.decode_tc = decode_tc && spec.is_none();
        g.attn_single_pass = attn_single_pass;
        let ws = g.new_work()?;
        // Shared KV pool (TP1 FP16 KV only; TP>1 and FP8 KV keep stock per-lane allocation with one notice).
        let mode = if g.rank.is_solo() && !g.kv_fp8 { kv_vmm::requested_mode() } else { None };
        if kv_vmm::requested_mode().is_some() && mode.is_none() {
            if g.kv_fp8 {
                kv_vmm::note_fallback_once(2, "--kv-pool: Inkling-2 with FP8 KV keeps the per-lane KV allocation (the pool backs FP16 KV only); /metrics velogb10_kv_vmm_fallback");
            } else {
                kv_vmm::note_fallback_once(1, "--kv-pool: Inkling-2 on TP>1 keeps the per-lane KV allocation; /metrics velogb10_kv_vmm_fallback");
            }
        }
        let mut fit = None;
        let pool = if let Some(mode) = mode {
            let bytes = requested_bytes(mode, kv_vmm::pool_bytes_from_opts())?;
            if let Some(bytes) = bytes {
                let plan = Fit::new(&g, lanes, max_ctx, spec.is_some(), prefix_on, vis.as_ref().map(|_| image_max_tokens));
                plan.check(Some(bytes))?;
                fit = Some(plan);
            }
            dev.bind_to_thread()?;
            Some(KvVmm::new(mode, dev.ordinal(), bytes)?)
        } else { None };
        let mut state = WorkerState { ws, lanes: Vec::with_capacity(lanes), spec: None, vis, pool, g };
        for _ in 0..lanes {
            state.lanes.push(state.g.new_lane_with_pool(max_ctx, state.pool.as_mut())?);
        }
        state.g.bind_lanes(&mut state.ws, &state.lanes)?;
        let eos = state.g.cfg.eos.clone();
        let (tx, rx) = channel::<Req>();
        let eos2 = eos.clone();
        state.spec = match spec {
            Some(o) => {
                let g = &state.g;
                let pack = crate::inkling2::pack::Inkling2Pack::open(dir)?;
                if !g.rank.is_solo() {
                    // Drop 1: vocab-parallel speculation across all W ranks (reusing each rank's 1/W LM head slice,
                    // folding 1/W of Markov head per rank, and running vocab-parallel exact accept with zero full-vocab gather).
                    crate::boot_report::notice(&format!(
                        "inkling2 TP={}: vocab-parallel speculation across all {} ranks (drafter LM head + Markov fold + exact accept sharded 1/{})",
                        g.rank.world, g.rank.world, g.rank.world
                    ));
                }
                Some(crate::inkling2::mtp::serve::SpecState::new(g, &pack, &mut state.ws, lanes, max_ctx, o)?)
            }
            None => None,
        };
        let layout = if let Some(fit) = fit {
            let planes = state.lanes.iter().map(|lane| lane.pooled_planes().collect()).collect();
            let mut kv = LazyKv::new(Layout::new(max_ctx, planes), state.pool.as_mut().unwrap(), &dev);
            kv.boot()?;
            fit.check(None)?;
            Some(kv.layout)
        } else { None };
        let vision = state.vis.is_some();
        let copy_rec = if copy_span_on && history_drafts_on {
            let tok_bytes = std::fs::read(dir.join("tokenizer.json")).unwrap_or_default();
            let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, state.g.vocab() as u32);
            Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
        } else {
            None
        };
        // Wait for all TP workers' Ready AFTER head finished loading Vision + Work + Lanes + MTP in parallel!
        if let Some(pending) = pending_tp {
            pending.finish(&mut state.g)?;
        }
        let pool_stats = state.pool.as_mut().map(|pool| {
            pool.seal();
            (pool.mode(), pool.pool_bytes(), pool.mapped_bytes(), pool.reserved_bytes())
        });
        crate::uma_mem::trim(&dev);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_t = alive.clone();
        std::thread::Builder::new().name("inkling2-gpu".into()).spawn(move || {
            let _alive_guard = AliveGuard(alive_t);
            worker(state, rx, eos2, prefix_on, copy_span_on, copy_rec, layout);
        })?;
        if let Some((mode, physical, mapped, reserved)) = pool_stats {
            kv_vmm::POOL_BYTES.store(physical as u64, Ordering::Relaxed);
            kv_vmm::MAPPED_BYTES.store(mapped as u64, Ordering::Relaxed);
            kv_vmm::RESERVED_BYTES.store(reserved as u64, Ordering::Relaxed);
            kv_vmm::note_engaged(mode);
            let name = if mode == Mode::Lazy { "lazy" } else { "full" };
            crate::boot_report::notice(&format!(
                "inkling2 KV pool {name}: {physical} physical bytes, {mapped} mapped bytes, {reserved} reserved address bytes"
            ));
        }
        Ok(GpuForward { tx: Mutex::new(tx), eos, vision, name, alive })
    }
}

impl Forward for GpuForward {
    fn name(&self) -> &'static str { self.name }
    fn alive(&self) -> bool { self.alive.load(Ordering::Relaxed) }
    fn vision(&self) -> bool { self.vision }
    fn generate(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<End> {
        let (otx, orx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let seed = job.seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            mix(t ^ (std::process::id() as u64) << 32)
        });
        let req = Req { prompt: job.prompt.to_vec(), max_new: job.max_new, temperature: job.temperature, top_p: job.top_p, min_p: job.min_p, top_k: job.top_k,
                        repetition_penalty: job.repetition_penalty, frequency_penalty: job.frequency_penalty, presence_penalty: job.presence_penalty,
                        seed, think_budget: job.think_budget.clone(), schema: job.schema.clone(), arrived: std::time::Instant::now(), vision: job.vision.clone(), cancel: cancel.clone(),
                        cached_tokens: job.cached_tokens.clone(), out: otx };
        self.tx.lock().map_err(|_| anyhow!("worker lock"))?.send(req).map_err(|_| anyhow!("the inkling2 GPU worker is gone"))?;
        let _ = &self.eos;
        loop {
            match orx.recv() {
                Ok(Ev::Tok(t)) => { if !cancel.load(Ordering::Relaxed) && !emit(t) { cancel.store(true, Ordering::Relaxed); } }
                Ok(Ev::Done(r)) => return r,
                Err(_) => return Err(anyhow!("the inkling2 GPU worker dropped the request")),
            }
        }
    }
}

/// Rows per prefill chunk while other lanes are decoding (they wait one chunk, never a whole prompt).
const INTERLEAVE_CHUNK: usize = 512;

/// Once a request has a free lane but lacks physical pages, bound how long it may wait.
const POOL_WAIT: Duration = Duration::from_secs(30);

fn retire_prefix(entry: &mut Option<Entry>, spare: &mut Option<(Snap, Option<SpecSnap>)>) {
    if let Some(e) = entry.take() { *spare = Some((e.snap, e.mtp)); }
}

fn ensure_with_eviction(kv: &mut LazyKv<'_>, lane: usize, end: usize, busy: &[bool], cache: &mut [Option<Entry>],
                        spare: &mut [Option<(Snap, Option<SpecSnap>)>]) -> Result<bool> {
    if kv.ensure(lane, end)? { return Ok(true); }
    for i in kv.victims(busy, lane) {
        if cache[i].as_ref().is_some_and(|e| e.toks.len() > kv.floor()) {
            retire_prefix(&mut cache[i], &mut spare[i]);
        }
        if kv.trim(i, 0)? { kv_vmm::EVICTIONS.fetch_add(1, Ordering::Relaxed); }
        if kv.ensure(lane, end)? { return Ok(true); }
    }
    Ok(false)
}

/// A KV pool error leaves partially written lane state: stop the worker (its requests see the channel close).
macro_rules! pool_try {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => { crate::reprintln!("inkling2 KV pool worker stopped: {e:#}"); return; }
        }
    };
}

#[allow(clippy::too_many_arguments)]
fn worker(mut state: WorkerState, rx: Receiver<Req>, eos: Vec<u32>, prefix_on: bool, copy_span_on: bool,
          mut copy_rec: Option<crate::copy_record::CopyRecord>, layout: Option<Layout>) {
    let WorkerState { g, ws, lanes, spec, vis, pool } = &mut state;
    let (mut ws, mut lanes, mut spec, mut vis) = (ws, lanes, spec, vis);
    let mut lazy = layout.map(|layout| LazyKv::new(layout, pool.as_mut().unwrap(), &g.dev));
    let g: &GpuModel = g;
    let mut blocked: Option<(Req, Instant)> = None;
    // Pin GPU worker to Cluster 0 Cortex-X925 (core 5): fast launch latency, off hot Cluster 1 & RDMA proxy cores.
    crate::net::pin_thread(5);
    if g.tp.is_some() {
        crate::kv_vmm::note_tp_role();
    }
    if spec.is_some() { mt::set(&mt::SPEC_ON, 1); }
    let mut tcache = TowerCache::new(TOWER_CACHE_BYTES);
    let n = lanes.len();
    let mut act: Vec<Option<Active>> = (0..n).map(|_| None).collect();
    // prefix cache: the saved prompt end of each lane (valid while the lane has not started another prompt)
    // plus a cross-lane PFXPOOL3 cost-weighted pool (archives evicted lane entries so any lane can resume them!)
    let mut cache: Vec<Option<Entry>> = (0..n).map(|_| None).collect();
    let mut spare: Vec<Option<(Snap, Option<SpecSnap>)>> = (0..n).map(|_| None).collect();
    let mut pfx_pool: crate::prefix_pool::Pool<super::prefix::PoolEntry> =
        crate::prefix_pool::Pool::new(crate::prefix_pool::cap_bytes_from_opts(8));
    let mut next_pool_id: u64 = 1;
    let mut last_use: Vec<u64> = vec![0; n];
    let mut tick = 0u64;
    // S5: each lane's image features for its prompt (lane-owned copies: the tower cache may evict while a long prompt
    // prefills chunk by chunk between other lanes' steps)
    let mut limg: Vec<Vec<(usize, usize, cudarc::driver::CudaSlice<f32>)>> = (0..n).map(|_| Vec::new()).collect();
    let mut pending: std::collections::VecDeque<Req> = std::collections::VecDeque::new();
    let mut rx_closed = false;
    let v = g.vocab();
    loop {
        // Per-lane KV telemetry, same series as EXL3 / DSV41 (`velogb10_kv_lane_positions_*`).
        crate::metrics::kv_publish((0..n).map(|i| match act[i] {
            Some(_) => (lanes[i].pos, 0),
            None => (0, cache[i].as_ref().map_or(0, |e| e.toks.len())),
        }));
        if let Some(kv) = lazy.as_mut() {
            for i in 0..n {
                if act[i].is_none() {
                    let prefix = cache[i].as_ref().map_or(0, |e| e.toks.len());
                    pool_try!(kv.trim(i, prefix));
                }
            }
        }
        // admit (Wave 7 C42: drain all arrived requests into `pending`, then pick via Kelly-Stall or FIFO!)
        let busy = act.iter().any(|a| a.is_some()) || !pending.is_empty() || blocked.is_some();
        if !busy {
            if rx_closed { return; }
            match rx.recv() {
                Ok(r) => pending.push_back(r),
                Err(_) => return,
            }
        }
        while !rx_closed {
            match rx.try_recv() {
                Ok(r) => pending.push_back(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => { rx_closed = true; break; }
            }
        }
        crate::thermal::pace();
        if !pfx_pool.is_empty() {
            let deficit = crate::prefix_pool::uma_pressure_deficit_live();
            if deficit > 0 {
                let ev = pfx_pool.evict_for_pressure(deficit);
                if !ev.is_empty() {
                    let ids: Vec<u64> = ev.iter().map(|e| e.buf.id).collect();
                    drop(ev);
                    let _ = g.mirror_pool_drop(&ids);
                    crate::uma_mem::trim(&g.dev);
                }
            }
        }
        let sched_pol = crate::kelly_sched::sched_policy();
        let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
        let now = std::time::Instant::now();
        while act.iter().any(|a| a.is_none()) && (blocked.is_some() || !pending.is_empty()) {
            let (req, since) = if let Some((r, t)) = blocked.take() { (r, Some(t)) } else {
                let Some(pick) = crate::kelly_sched::pick_admission_idx(
                    pending.len(),
                    sched_pol,
                    now,
                    |i| (pending[i].prompt.len(), pending[i].arrived),
                ) else { break };
                (pending.remove(pick).unwrap(), None)
            };
            if req.cancel.load(Ordering::Relaxed) {
                let _ = req.out.send(Ev::Done(Ok(End::Stop)));
                continue;
            }
            if since.is_some_and(|t| t.elapsed() >= POOL_WAIT) {
                let _ = req.out.send(Ev::Done(Err(anyhow!("Inkling-2 KV pool admission timed out waiting for {} prompt rows", req.prompt.len()))));
                continue;
            }
            let lane_ctx = lanes[0].max_ctx;
            let end = match admission_extent(req.prompt.len(), lane_ctx) {
                Some(end) if !req.prompt.is_empty() => end,
                _ => {
                    let _ = req.out.send(Ev::Done(Err(anyhow!("prompt of {} tokens does not fit the served context {lane_ctx}", req.prompt.len()))));
                    continue;
                }
            };
            let free: Vec<usize> = (0..n).filter(|&i| act[i].is_none()).collect();
            // 1. Prefer a free lane whose saved prompt is a strict prefix of this one (longest; zero full-KV copy).
            let hit = free.iter().copied().filter_map(|i| {
                cache[i].as_ref().filter(|e| lazy.as_ref().is_none_or(|kv| kv.covers(i, e.toks.len()))
                                          && e.toks.len() < req.prompt.len() && req.prompt.starts_with(&e.toks)
                                          && img_sig(req.vision.as_deref(), e.toks.len()) == e.img).map(|e| (e.toks.len(), i))
            }).max();
            // 2. Otherwise check the cross-lane PFXPOOL3 pool (can restore onto ANY free lane!).
            let pool_hit = if hit.is_none() && prefix_on && !pfx_pool.is_empty() && req.prompt.len() > 1 {
                let end = req.prompt.len() - 1;
                pfx_pool.lookup_matching(&req.prompt, end, |pe| {
                    (spec.is_none() || pe.mtp.is_some())
                        && img_sig(req.vision.as_deref(), pe.full.p) == pe.img
                })
            } else {
                None
            };
            let li = match hit { Some((_, i)) => i, None => *free.iter().min_by_key(|&&i| (cache[i].is_some(), last_use[i])).unwrap() };
            if let Some(kv) = lazy.as_mut() {
                if !kv.fits_alone(li, end) {
                    let _ = req.out.send(Ev::Done(Err(anyhow!("Inkling-2 KV pool cannot fit {} prompt tokens plus one decode row with the idle lane floors", req.prompt.len()))));
                    continue;
                }
                let busy: Vec<_> = act.iter().map(Option::is_some).collect();
                if !pool_try!(ensure_with_eviction(kv, li, end, &busy, &mut cache, &mut spare)) {
                    if !busy.iter().any(|&b| b) {
                        crate::reprintln!("inkling2 KV pool worker stopped: could not reclaim room with every lane idle");
                        return;
                    }
                    let since = since.unwrap_or_else(|| { kv_vmm::WAITS.fetch_add(1, Ordering::Relaxed); Instant::now() });
                    blocked = Some((req, since));
                    break;
                }
            }
            tick += 1;
            last_use[li] = tick;
            let mut pf = 0usize;
            let mut ok = true;
            if let Some((p, _)) = hit {
                let e = cache[li].as_ref().unwrap();
                let r = g.snap_restore(&lanes[li], &e.snap, p).and_then(|_| match (spec.as_ref(), e.mtp.as_ref()) {
                    (Some(s), Some(ms)) => s.snap_restore(&g, li, ms),
                    (Some(_), None) => Err(anyhow!("prefix cache: entry without drafter state")),
                    _ => Ok(()),
                });
                match r {
                    Ok(()) => {
                        pf = p;
                        if let Some(ct) = req.cached_tokens.as_ref() { ct.store(p, Ordering::Relaxed); }
                        mt::add(&mt::PREFIX_HIT_TOKENS, p as u64);
                        mt::inc(&mt::PREFIX_HITS);
                    }
                    Err(err) => { ok = false; let _ = req.out.send(Ev::Done(Err(err))); }
                }
            } else if let Some((pidx, p)) = pool_hit {
                // Archive outgoing lane entry before overwriting `lanes[li]` with the pooled entry.
                if let Some(e) = cache[li].take() {
                    let covered = lazy.as_ref().is_none_or(|kv| kv.covers(li, e.toks.len()));
                    let archived = if covered && prefix_on && pfx_pool.on() && !e.toks.is_empty() && !pfx_pool.contains(&e.toks) {
                        if let Ok(full) = g.save_full_kv(&lanes[li], e.toks.len()) {
                            let bytes = e.snap.bytes().saturating_add(full.bytes());
                            if let Some(ev) = pfx_pool.make_room(bytes, e.toks.len()) {
                                let ev_ids: Vec<u64> = ev.iter().map(|x| x.buf.id).collect();
                                drop(ev);
                                let _ = g.mirror_pool_drop(&ev_ids);
                                let id = next_pool_id;
                                next_pool_id += 1;
                                let _ = g.mirror_pool_save(li, id, e.toks.len());
                                let rep = pfx_pool.insert(e.toks, bytes, super::prefix::PoolEntry { id, snap: e.snap, full, mtp: e.mtp, img: e.img });
                                if !rep.is_empty() {
                                    let rids: Vec<u64> = rep.iter().map(|x| x.buf.id).collect();
                                    drop(rep);
                                    let _ = g.mirror_pool_drop(&rids);
                                }
                                true
                            } else {
                                spare[li] = Some((e.snap, e.mtp));
                                false
                            }
                        } else {
                            spare[li] = Some((e.snap, e.mtp));
                            false
                        }
                    } else {
                        spare[li] = Some((e.snap, e.mtp));
                        false
                    };
                    let _ = archived;
                }
                // Re-resolve by prompt in case `make_room` shifted indices; touch & restore onto `lanes[li]`.
                let end = req.prompt.len() - 1;
                if let Some((idx2, p2)) = pfx_pool.lookup_matching(&req.prompt, end, |pe| {
                    (spec.is_none() || pe.mtp.is_some())
                        && img_sig(req.vision.as_deref(), pe.full.p) == pe.img
                }) {
                    pfx_pool.touch(idx2);
                    let pe = &pfx_pool.get(idx2).unwrap().buf;
                    let r = g.mirror_pool_restore(li, pe.id, p2)
                        .and_then(|_| g.snap_copy_local(&lanes[li], &pe.snap, false, p2))
                        .and_then(|_| g.restore_full_kv(&lanes[li], &pe.full))
                        .and_then(|_| match (spec.as_ref(), pe.mtp.as_ref()) {
                            (Some(s), Some(ms)) => s.snap_restore(&g, li, ms),
                            (Some(_), None) => Err(anyhow!("prefix pool: entry without drafter state")),
                            _ => Ok(()),
                        });
                    match r {
                        Ok(()) => {
                            pf = p2;
                            if let Some(ct) = req.cached_tokens.as_ref() { ct.store(p2, Ordering::Relaxed); }
                            mt::add(&mt::PREFIX_HIT_TOKENS, p2 as u64);
                            mt::inc(&mt::PREFIX_HITS);
                        }
                        Err(err) => { ok = false; let _ = req.out.send(Ev::Done(Err(err))); }
                    }
                } else {
                    let _ = (pidx, p);
                }
            }
            if !ok { continue; }
            // the images whose rows are still to prefill (towers run now, features copied to the lane)
            limg[li].clear();
            if let Some(vr) = req.vision.as_ref() {
                if let Err(e) = splice_images(&g, &mut vis, &mut tcache, vr, pf, &mut limg[li]) {
                    let _ = req.out.send(Ev::Done(Err(e)));
                    continue;
                }
            }
            // If this lane held another prompt and wasn't archived above, archive it into the cross-lane pool!
            if let Some(e) = cache[li].take() {
                let mut kept_in_pool = false;
                let covered = lazy.as_ref().is_none_or(|kv| kv.covers(li, e.toks.len()));
                if covered && hit.is_none() && prefix_on && pfx_pool.on() && !e.toks.is_empty() && !pfx_pool.contains(&e.toks) {
                    if let Ok(full) = g.save_full_kv(&lanes[li], e.toks.len()) {
                        let bytes = e.snap.bytes().saturating_add(full.bytes());
                        if let Some(ev) = pfx_pool.make_room(bytes, e.toks.len()) {
                            let ev_ids: Vec<u64> = ev.iter().map(|x| x.buf.id).collect();
                            drop(ev);
                            let _ = g.mirror_pool_drop(&ev_ids);
                            let id = next_pool_id;
                            next_pool_id += 1;
                            let _ = g.mirror_pool_save(li, id, e.toks.len());
                            let rep = pfx_pool.insert(e.toks, bytes, super::prefix::PoolEntry { id, snap: e.snap, full, mtp: e.mtp, img: e.img });
                            if !rep.is_empty() {
                                let rids: Vec<u64> = rep.iter().map(|x| x.buf.id).collect();
                                drop(rep);
                                let _ = g.mirror_pool_drop(&rids);
                            }
                            kept_in_pool = true;
                        } else {
                            spare[li] = Some((e.snap, e.mtp));
                        }
                    } else {
                        spare[li] = Some((e.snap, e.mtp));
                    }
                } else {
                    spare[li] = Some((e.snap, e.mtp));
                }
                let _ = kept_in_pool;
            }
            if let Some(kv) = lazy.as_mut() {
                // Trim any retired suffix pages AFTER cross-lane archive finished reading old KV rows.
                pool_try!(kv.trim(li, end));
            }
            lanes[li].pos = pf;
            if let Some(s) = spec.as_mut() { s.admit(li); }
            let cs = if copy_span_on {
                Some(CopySpan::new(&req.prompt, CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N)))
            } else {
                None
            };
            if let Some(rec) = copy_rec.as_mut() { rec.add_prompt(&req.prompt); }
            let tb = req.think_budget.clone();
            let schema = req.schema.clone().map(crate::json_schema::SchemaTracker::new);
            act[li] = Some(Active { req, gen: 0, next: 0, step: 1, pf, copy_span: cs, gen_toks: Vec::new(), think_budget: tb, schema });
        }
        // KV pool: every decoding lane needs its next row mapped before any forward (Sarathi piggyback included),
        // else it ends cleanly with finish=length.
        if let Some(kv) = lazy.as_mut() {
            let mut busy: Vec<bool> = act.iter().map(Option::is_some).collect();
            for i in 0..n {
                if !act[i].as_ref().is_some_and(|a| a.pf == a.req.prompt.len()) { continue; }
                let next = lanes[i].pos + 1;
                if !pool_try!(ensure_with_eviction(kv, i, next, &busy, &mut cache, &mut spare)) {
                    busy[i] = false;
                    kv_vmm::LENGTH_ENDS.fetch_add(1, Ordering::Relaxed);
                    let a = act[i].take().unwrap();
                    let _ = a.req.out.send(Ev::Done(Ok(End::Length)));
                }
            }
        }
        // one prefill chunk (Wave 7 C42 Kelly-Stall lane pick + C32a Sarathi adaptive chunk / decode piggybacking!)
        let dec_live: Vec<usize> = (0..n).filter(|&i| act[i].as_ref().is_some_and(|a| a.pf == a.req.prompt.len())).collect();
        let decoding = !dec_live.is_empty();
        let mut piggybacked_decode = false;
        let pf_cands: Vec<(usize, usize, f64)> = (0..n)
            .filter_map(|i| act[i].as_ref().filter(|a| a.pf < a.req.prompt.len()).map(|a| {
                (i, a.req.prompt.len() - a.pf, now.saturating_duration_since(a.req.arrived).as_secs_f64())
            }))
            .collect();
        if let Some(li) = crate::kelly_sched::pick_prefill_lane(&pf_cands, sched_pol) {
            let chunk = crate::kelly_sched::prefill_chunk_size(chunk_mode, CHUNK, INTERLEAVE_CHUNK, dec_live.len());
            let (i0, len) = {
                let a = act[li].as_ref().unwrap();
                (a.pf, a.req.prompt.len())
            };
            let m = (len - i0).min(chunk);
            let last = i0 + m == len;
            if let Some(kv) = lazy.as_mut() {
                if !pool_try!(kv.ensure(li, lanes[li].pos + m)) {
                    crate::reprintln!("inkling2 KV pool worker stopped: a prefill chunk exceeded its admitted KV extent");
                    return;
                }
            }
            // True Sarathi-Serve multi-segment decode piggybacking: fuse active decode rows directly into `g.forward`
            // when plain decode (`spec.is_none()`) and Ulysses SP is not active on this chunk (`world == 1` or `m < 64`)!
            let can_piggyback = chunk_mode == crate::kelly_sched::ChunkedPrefillMode::Sarathi
                && spec.is_none()
                && !dec_live.is_empty()
                && (g.rank.world == 1 || m < 64)
                && m + dec_live.len() <= CHUNK
                && dec_live.len() + usize::from(last) <= MAX_OUT;
            let img: Vec<(usize, usize, u64)> = limg[li].iter().map(|(s0, n, b)| (*s0, *n, super::super::gpu::dp(b))).collect();
            ws.set_img_chunk(&img, i0, m);

            if can_piggyback {
                let mut segs = Vec::with_capacity(1 + dec_live.len());
                segs.push(Seg { lane: li, p0: lanes[li].pos, m });
                let mut ids = Vec::with_capacity(m + dec_live.len());
                ids.extend_from_slice(&act[li].as_ref().unwrap().req.prompt[i0..i0 + m]);
                for &di in &dec_live {
                    segs.push(Seg { lane: di, p0: lanes[di].pos, m: 1 });
                    ids.push(act[di].as_ref().unwrap().next);
                }
                let mut outr = Vec::with_capacity(usize::from(last) + dec_live.len());
                if last { outr.push(m - 1); }
                for j in 0..dec_live.len() { outr.push(m + j); }
                let fwd_res = {
                    let refs: Vec<&Lane> = lanes.iter().collect();
                    g.forward(&mut ws, &refs, &segs, &ids, &outr)
                };
                mt::add(&mt::FWD_PREFILL_TOKENS, m as u64);
                mt::inc(&mt::FWD_INTERLEAVED_CHUNKS);
                match fwd_res {
                    Ok(()) => {
                        piggybacked_decode = true;
                        lanes[li].pos += m;
                        act[li].as_mut().unwrap().pf += m;
                        for &di in &dec_live { lanes[di].pos += 1; }
                        mt::inc(&mt::FWD_DECODE_STEPS);
                        mt::add(&mt::FWD_DECODE_ROWS, dec_live.len() as u64);
                        if last && prefix_on {
                            let a_ref = act[li].as_ref().unwrap();
                            if let Ok((mut sn, ms)) = match spare[li].take() { Some(s) => Ok(s), None => g.new_snap(&lanes[li]).map(|sn| (sn, None)) } {
                                if g.snap_save(&lanes[li], &mut sn).is_ok() {
                                    cache[li] = Some(Entry { toks: a_ref.req.prompt.clone(), snap: sn, mtp: ms, img: img_sig(a_ref.req.vision.as_deref(), len) });
                                }
                            }
                        }
                        let mut sample_lanes = Vec::with_capacity(usize::from(last) + dec_live.len());
                        if last { sample_lanes.push(li); }
                        sample_lanes.extend_from_slice(&dec_live);
                        // Sample prefill-last (step 0 -> seed = mix(req.seed)) + decode rows together!
                        let samp_res = (|| -> Result<Vec<u32>> {
                            let reqs: Vec<&Active> = sample_lanes.iter().map(|&i| act[i].as_ref().unwrap()).collect();
                            if reqs.iter().any(|a| has_penalties(&a.req)) {
                                let single_toks: Vec<[u32; 1]> = reqs.iter().map(|a| [a.next]).collect();
                                let segs: Vec<(&[u32], &[u32], f32, f32, f32)> = reqs.iter().enumerate().map(|(k, a)| {
                                    let gen: &[u32] = if last && k == 0 { &[] } else { a.gen_toks.as_slice() };
                                    (gen, &single_toks[k][..], a.req.repetition_penalty, a.req.frequency_penalty, a.req.presence_penalty)
                                }).collect();
                                if let Some(sp) = crate::sampler::build_sparse_penalties(&segs) {
                                    g.apply_penalties_sparse(&ws, &sp)?;
                                }
                            }
                            if reqs.iter().any(|a| a.schema.as_ref().is_some_and(|s| s.is_armed())) {
                                let row_masks: Vec<Option<Arc<Vec<u32>>>> = reqs.iter().map(|a| a.schema.as_ref().and_then(|s| s.allowed_bitset())).collect();
                                if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&row_masks, v) {
                                    g.apply_schema_mask(&ws, row_masks.len(), &words, nw, &flags)?;
                                }
                            }
                            let seeds: Vec<u64> = reqs.iter().enumerate().map(|(k, a)| {
                                if last && k == 0 { mix(a.req.seed) } else { mix(a.req.seed ^ mix(a.step)) }
                            }).collect();
                            if !reqs.iter().any(|a| needs_cpu(&a.req)) {
                                let t: Vec<f32> = reqs.iter().map(|a| a.req.temperature).collect();
                                mt::add(&mt::FWD_GPU_SAMPLED, sample_lanes.len() as u64);
                                return g.sample(&mut ws, &t, &seeds);
                            }
                            let inv_t: Vec<f32> = reqs.iter().map(|a| if a.req.temperature > 0.0 { 1.0 / a.req.temperature } else { 1.0 }).collect();
                            let tk_rows = g.vp_topk128(&mut ws, sample_lanes.len(), &inv_t)?;
                            let mut out = vec![0u32; sample_lanes.len()];
                            let mut need_gpu_temp = false;
                            let mut fallback_idx = Vec::new();
                            for (j, a) in reqs.iter().enumerate() {
                                if needs_cpu(&a.req) {
                                    if let Some(tok) = sample_from_topk128_min_p(&tk_rows[j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seeds[j]) {
                                        out[j] = tok;
                                        mt::inc(&mt::FWD_GPU_SAMPLED);
                                    } else {
                                        fallback_idx.push(j);
                                    }
                                } else {
                                    need_gpu_temp = true;
                                }
                            }
                            if need_gpu_temp {
                                let t: Vec<f32> = reqs.iter().map(|a| if needs_cpu(&a.req) { 0.0 } else { a.req.temperature }).collect();
                                let gtoks = g.sample(&mut ws, &t, &seeds)?;
                                for (j, a) in reqs.iter().enumerate() {
                                    if !needs_cpu(&a.req) { out[j] = gtoks[j]; mt::inc(&mt::FWD_GPU_SAMPLED); }
                                }
                            }
                            if !fallback_idx.is_empty() {
                                let l = g.logits_host(&mut ws, sample_lanes.len())?;
                                for j in fallback_idx {
                                    let a = reqs[j];
                                    mt::inc(&mt::FWD_CPU_SAMPLED);
                                    out[j] = cpu_sample_min_p(&l[j * v..(j + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seeds[j]);
                                }
                            }
                            Ok(out)
                        })();
                        match samp_res {
                            Ok(toks) => {
                                for (k, &lane_i) in sample_lanes.iter().enumerate() {
                                    let mut a = act[lane_i].take().unwrap();
                                    a.next = toks[k];
                                    if !(last && k == 0) { a.step += 1; }
                                    a.gen_toks.push(toks[k]);
                                    if let Some(cs) = a.copy_span.as_mut() { cs.commit(None, 0, &[toks[k]]); }
                                    if emit_tok(&mut a, &eos, lanes[lane_i].max_ctx, lanes[lane_i].pos) {
                                        act[lane_i] = Some(a);
                                    } else if let Some(rec) = copy_rec.as_mut() {
                                        if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
                                        rec.add_reply(&a.req.prompt, &a.gen_toks);
                                    }
                                }
                            }
                            Err(e) => {
                                tp_fatal(&g, &e);
                                let msg = format!("{e:#}");
                                for &lane_i in &sample_lanes {
                                    if let Some(a) = act[lane_i].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 sarathi sampler: {msg}")))); }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tp_fatal(&g, &e);
                        cache[li] = None;
                        let msg = format!("{e:#}");
                        if let Some(a) = act[li].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 sarathi forward: {msg}")))); }
                        for &di in &dec_live {
                            if let Some(a) = act[di].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 sarathi forward: {msg}")))); }
                        }
                    }
                }
            } else {
                let a = act[li].as_mut().unwrap();
                let outr = [m - 1];
                let r = {
                    let refs: Vec<&Lane> = lanes.iter().collect();
                    g.forward(&mut ws, &refs, &[Seg { lane: li, p0: lanes[li].pos, m }], &a.req.prompt[i0..i0 + m], if last { &outr[..] } else { &[][..] })
                };
                mt::add(&mt::FWD_PREFILL_TOKENS, m as u64);
                if decoding { mt::inc(&mt::FWD_INTERLEAVED_CHUNKS); }
                let r = r.and_then(|_| {
                    // the drafter context of the chunk's rows, from the target's taps (S6)
                    if let Some(s) = spec.as_mut() { s.commit_prefill(&g, &ws, li, m, lanes[li].pos)?; }
                    lanes[li].pos += m;
                    a.pf += m;
                    if !last { return Ok(None); }
                    if prefix_on {
                        let (mut sn, mut ms) = match spare[li].take() { Some(s) => s, None => (g.new_snap(&lanes[li])?, None) };
                        g.snap_save(&lanes[li], &mut sn)?;
                        if let Some(s) = spec.as_ref() {
                            let mut x = match ms.take() { Some(x) => x, None => s.new_snap(&g, li)? };
                            s.snap_save(&g, li, &mut x)?;
                            ms = Some(x);
                        }
                        cache[li] = Some(Entry { toks: a.req.prompt.clone(), snap: sn, mtp: ms, img: img_sig(a.req.vision.as_deref(), len) });
                    }
                    first_token(&g, &mut ws, &a.req, 0, v).map(Some)
                });
                match r {
                    Ok(None) => {}
                    Ok(Some(t)) => {
                        let mut a = act[li].take().unwrap();
                        a.next = t;
                        a.gen_toks.push(t);
                        if let Some(cs) = a.copy_span.as_mut() { cs.commit(None, 0, &[t]); }
                        if emit_tok(&mut a, &eos, lanes[li].max_ctx, lanes[li].pos) {
                            act[li] = Some(a);
                        } else if let Some(rec) = copy_rec.as_mut() {
                            if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
                            rec.add_reply(&a.req.prompt, &a.gen_toks);
                        }
                    }
                    Err(e) => {
                        tp_fatal(&g, &e);
                        cache[li] = None;
                        if let Some(a) = act[li].take() { let _ = a.req.out.send(Ev::Done(Err(e))); }
                    }
                }
            }
        }
        if piggybacked_decode { continue; }
        // one decode step over every lane whose prompt is in
        let rows: Vec<usize> = (0..n).filter(|&i| act[i].as_ref().is_some_and(|a| a.pf == a.req.prompt.len())).collect();
        if rows.is_empty() { continue; }
        if let Some(s) = spec.as_mut() {
            // KV pool: a speculative round writes up to LANE_ROWS rows per lane. Map ahead for every
            // active decode lane (including one whose prefill finished above); if any lane cannot grow,
            // degrade cleanly to a single-row verify (allow_spec = false).
            let mut allow_spec = true;
            if let Some(kv) = lazy.as_mut() {
                let busy: Vec<bool> = act.iter().map(Option::is_some).collect();
                for &i in &rows {
                    let ahead = (lanes[i].pos + crate::inkling2::mtp::serve::LANE_ROWS).min(lanes[i].max_ctx);
                    if !pool_try!(ensure_with_eviction(kv, i, ahead, &busy, &mut cache, &mut spare)) { allow_spec = false; }
                }
            }
            if let Err(e) = s.step(&g, &mut ws, &mut lanes, &mut act, &rows, v, &eos, copy_rec.as_mut(), allow_spec) {
                tp_fatal(&g, &e);
                let msg = format!("{e:#}");
                for &i in &rows { if let Some(a) = act[i].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 speculative round: {msg}")))); } }
            }
            continue;
        }
        // Wave 7 (C6): Inkling-2-Mini Pass-1 Weight-Free Looping Self-Drafting (0 extra VRAM, 100% bit-exact greedy verify!)
        if lazy.is_none() && g.wfd_active() && !g.decode_tc && rows.len() == 1 {
            let li = rows[0];
            let (is_greedy, cur_tok, room) = {
                let a = act[li].as_ref().unwrap();
                let rem_gen = a.req.max_new.saturating_sub(a.gen);
                let rem_ctx = lanes[li].max_ctx.saturating_sub(lanes[li].pos + 2);
                let room = if a.schema.is_some() { 0 } else { crate::think_budget::clamp_drafts(rem_gen.saturating_sub(1).min(rem_ctx), a.think_budget.as_ref()) };
                (a.req.temperature <= 0.0, a.next, room)
            };
            if is_greedy && room >= 2 {
                let p0 = lanes[li].pos;
                let wfd_res = (|| -> Result<(Vec<u32>, Vec<u32>)> {
                    const WFD_STEPS: usize = 2;
                    let mut drafts = Vec::with_capacity(WFD_STEPS);
                    let mut tok = cur_tok;
                    for s in 0..WFD_STEPS {
                        g.wfd_step_lane(&mut ws, &lanes, li, tok, p0 + s, true)?;
                        let d = g.sample(&mut ws, &[0.0], &[0])?[0];
                        drafts.push(d);
                        tok = d;
                    }
                    let mut vtoks = Vec::with_capacity(1 + WFD_STEPS);
                    vtoks.push(cur_tok);
                    vtoks.extend_from_slice(&drafts);
                    let has_pen = has_penalties(&act[li].as_ref().unwrap().req);
                    ws.greedy_head = !has_pen && act[li].as_ref().unwrap().schema.is_none();
                    let vr = g.verify_lanes(&mut ws, &lanes, &[(li, &vtoks[..])], true);
                    ws.greedy_head = false;
                    vr?;
                    if has_pen {
                        apply_verify_penalties(&g, &ws, &[li], &act, &[vtoks])?;
                    }
                    let verified = g.sample(&mut ws, &[0.0; 1 + WFD_STEPS], &[0; 1 + WFD_STEPS])?;
                    Ok((drafts, verified))
                })();
                match wfd_res {
                    Ok((drafts, verified)) => {
                        let mut a = act[li].take().unwrap();
                        let mut accepted = 0usize;
                        let mut keep = true;
                        let mut emitted = Vec::with_capacity(drafts.len() + 1);
                        for (j, &vt) in verified.iter().enumerate() {
                            if j < drafts.len() && vt == drafts[j] {
                                accepted += 1;
                                a.next = vt;
                                a.step += 1;
                                a.gen_toks.push(vt);
                                emitted.push(vt);
                                lanes[li].pos = p0 + accepted;
                                if !emit_tok(&mut a, &eos, lanes[li].max_ctx, lanes[li].pos) {
                                    keep = false;
                                    break;
                                }
                            } else {
                                a.next = vt;
                                a.step += 1;
                                a.gen_toks.push(vt);
                                emitted.push(vt);
                                lanes[li].pos = p0 + accepted + 1;
                                if !emit_tok(&mut a, &eos, lanes[li].max_ctx, lanes[li].pos) {
                                    keep = false;
                                }
                                break;
                            }
                        }
                        mt::inc(&mt::FWD_DECODE_STEPS);
                        mt::add(&mt::FWD_DECODE_ROWS, emitted.len() as u64);
                        mt::add(&mt::FWD_GPU_SAMPLED, emitted.len() as u64);
                        if let Some(cs) = a.copy_span.as_mut() { cs.commit(None, 0, &emitted); }
                        if keep {
                            act[li] = Some(a);
                        } else if let Some(rec) = copy_rec.as_mut() {
                            if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
                            rec.add_reply(&a.req.prompt, &a.gen_toks);
                        }
                        continue;
                    }
                    Err(e) => {
                        tp_fatal(&g, &e);
                        let msg = format!("{e:#}");
                        if let Some(a) = act[li].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 wfd: {msg}")))); }
                        continue;
                    }
                }
            }
        }
        let ids: Vec<u32> = rows.iter().map(|&i| act[i].as_ref().unwrap().next).collect();
        let res = if g.decode_tc {
            // the tensor-core decode attention runs per lane (host positions): eager
            let segs: Vec<Seg> = rows.iter().map(|&i| Seg { lane: i, p0: lanes[i].pos, m: 1 }).collect();
            let outr: Vec<usize> = (0..rows.len()).collect();
            let refs: Vec<&Lane> = lanes.iter().collect();
            g.forward(&mut ws, &refs, &segs, &ids, &outr)
        } else {
            // one launch per op for all lanes, device-side positions: the step is one CUDA graph replay
            let rl: Vec<(usize, u32)> = rows.iter().zip(&ids).map(|(&i, &t)| (i, t)).collect();
            let any_pen = rows.iter().any(|&i| has_penalties(&act[i].as_ref().unwrap().req));
            let any_schema = rows.iter().any(|&i| act[i].as_ref().unwrap().schema.is_some());
            ws.greedy_head = !any_pen && !any_schema && rows.len() <= MAX_OUT && rows.iter().all(|&i| act[i].as_ref().unwrap().req.temperature <= 0.0);
            let r = g.decode_lanes(&mut ws, &lanes, &rl, true);
            ws.greedy_head = false;
            r
        };
        if let Err(e) = res {
            tp_fatal(&g, &e);
            let msg = format!("{e:#}");
            for &i in &rows { if let Some(a) = act[i].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 forward: {msg}")))); } }
            continue;
        }
        mt::inc(&mt::FWD_DECODE_STEPS);
        mt::add(&mt::FWD_DECODE_ROWS, rows.len() as u64);
        for &i in &rows { lanes[i].pos += 1; }
        let toks = sample_rows(&g, &mut ws, &rows, &act, v);
        match toks {
            Ok(toks) => {
                for (j, &i) in rows.iter().enumerate() {
                    let mut a = act[i].take().unwrap();
                    a.next = toks[j];
                    a.step += 1;
                    a.gen_toks.push(toks[j]);
                    if let Some(cs) = a.copy_span.as_mut() { cs.commit(None, 0, &[toks[j]]); }
                    if emit_tok(&mut a, &eos, lanes[i].max_ctx, lanes[i].pos) {
                        act[i] = Some(a);
                    } else if let Some(rec) = copy_rec.as_mut() {
                        if let Some(cs) = a.copy_span.as_mut() { cs.flush_record(rec); }
                        rec.add_reply(&a.req.prompt, &a.gen_toks);
                    }
                }
            }
            Err(e) => {
                tp_fatal(&g, &e);
                let msg = format!("{e:#}");
                for &i in &rows { if let Some(a) = act[i].take() { let _ = a.req.out.send(Ev::Done(Err(anyhow!("inkling2 sampler: {msg}")))); } }
            }
        }
    }
}

/// Under TP an error in a model call leaves the ranks out of lockstep (or the link is gone): the head stops the
/// process with one clear line instead of serving partial sums or hanging on a dead peer (exit 70).
fn tp_fatal(g: &GpuModel, e: &anyhow::Error) {
    if g.tp.is_none() { return; }
    eprintln!("\n*** FATAL: the Inkling-2 TP={} head failed in a model call: {e:#}. Every node stops with it; exiting (70). ***\n", g.rank.world);
    mt::inc(&mt::REQ_ENGINE_ERR);
    std::thread::sleep(std::time::Duration::from_millis(300));
    std::process::exit(70);
}

pub(crate) fn needs_cpu(r: &Req) -> bool { r.temperature > 0.0 && (r.top_p < 1.0 || r.top_k > 0 || r.min_p > 0.0) }

pub(crate) fn first_token(g: &GpuModel, ws: &mut Work, req: &Req, row: usize, v: usize) -> Result<u32> {
    if let Some(sm) = req.schema.as_ref() {
        let tr = crate::json_schema::SchemaTracker::new(sm.clone());
        let mut row_masks = vec![None; row + 1];
        row_masks[row] = tr.allowed_bitset();
        if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&row_masks, v) {
            g.apply_schema_mask(ws, row + 1, &words, nw, &flags)?;
        }
    }
    if needs_cpu(req) {
        let seed = mix(req.seed);
        if req.top_k <= 128 {
            let inv_t = vec![1.0 / req.temperature; row + 1];
            let tk = g.vp_topk128(ws, row + 1, &inv_t)?;
            if let Some(tok) = sample_from_topk128_min_p(&tk[row], req.temperature, req.top_p, req.min_p, req.top_k, seed) {
                mt::inc(&mt::FWD_GPU_SAMPLED);
                return Ok(tok);
            }
        }
        mt::inc(&mt::FWD_CPU_SAMPLED);
        let l = g.logits_host(ws, row + 1)?;
        Ok(cpu_sample_min_p(&l[row * v..(row + 1) * v], req.temperature, req.top_p, req.min_p, req.top_k, seed))
    } else {
        mt::inc(&mt::FWD_GPU_SAMPLED);
        Ok(g.sample(ws, &[req.temperature], &[mix(req.seed)])?[0])
    }
}

fn sample_rows(g: &GpuModel, ws: &mut Work, rows: &[usize], act: &[Option<Active>], v: usize) -> Result<Vec<u32>> {
    let reqs: Vec<&Active> = rows.iter().map(|&i| act[i].as_ref().unwrap()).collect();
    if reqs.iter().any(|a| has_penalties(&a.req)) {
        let single_toks: Vec<[u32; 1]> = reqs.iter().map(|a| [a.next]).collect();
        let segs: Vec<(&[u32], &[u32], f32, f32, f32)> = reqs.iter().enumerate().map(|(k, a)| {
            (a.gen_toks.as_slice(), &single_toks[k][..], a.req.repetition_penalty, a.req.frequency_penalty, a.req.presence_penalty)
        }).collect();
        if let Some(sp) = crate::sampler::build_sparse_penalties(&segs) {
            g.apply_penalties_sparse(ws, &sp)?;
        }
    }
    if reqs.iter().any(|a| a.schema.as_ref().is_some_and(|s| s.is_armed())) {
        let row_masks: Vec<Option<Arc<Vec<u32>>>> = reqs.iter().map(|a| a.schema.as_ref().and_then(|s| s.allowed_bitset())).collect();
        if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(&row_masks, v) {
            g.apply_schema_mask(ws, row_masks.len(), &words, nw, &flags)?;
        }
    }
    let seeds: Vec<u64> = reqs.iter().map(|a| mix(a.req.seed ^ mix(a.step))).collect();
    let any_cpu = reqs.iter().any(|a| needs_cpu(&a.req));
    if !any_cpu {
        let t: Vec<f32> = reqs.iter().map(|a| a.req.temperature).collect();
        mt::add(&mt::FWD_GPU_SAMPLED, rows.len() as u64);
        return g.sample(ws, &t, &seeds);
    }
    // Fast exact GPU vocab-parallel top-128 path (zero 200K vocab gather / CPU sort unless a flat nucleus > 128).
    let inv_t: Vec<f32> = reqs.iter().map(|a| if a.req.temperature > 0.0 { 1.0 / a.req.temperature } else { 1.0 }).collect();
    let tk_rows = g.vp_topk128(ws, rows.len(), &inv_t)?;
    let mut out = vec![0u32; rows.len()];
    let mut need_gpu_temp = false;
    let mut fallback_idx = Vec::new();
    for (j, a) in reqs.iter().enumerate() {
        if needs_cpu(&a.req) {
            if let Some(tok) = sample_from_topk128_min_p(&tk_rows[j], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seeds[j]) {
                out[j] = tok;
                mt::inc(&mt::FWD_GPU_SAMPLED);
            } else {
                fallback_idx.push(j);
            }
        } else {
            need_gpu_temp = true;
        }
    }
    if need_gpu_temp {
        let t: Vec<f32> = reqs.iter().map(|a| if needs_cpu(&a.req) { 0.0 } else { a.req.temperature }).collect();
        let gtoks = g.sample(ws, &t, &seeds)?;
        for (j, a) in reqs.iter().enumerate() {
            if !needs_cpu(&a.req) {
                out[j] = gtoks[j];
                mt::inc(&mt::FWD_GPU_SAMPLED);
            }
        }
    }
    if !fallback_idx.is_empty() {
        let l = g.logits_host(ws, rows.len())?;
        for j in fallback_idx {
            let a = reqs[j];
            mt::inc(&mt::FWD_CPU_SAMPLED);
            out[j] = cpu_sample_min_p(&l[j * v..(j + 1) * v], a.req.temperature, a.req.top_p, a.req.min_p, a.req.top_k, seeds[j]);
        }
    }
    Ok(out)
}

/// Emit `a.next`; false when the request is finished (Done sent).
pub(crate) fn emit_tok(a: &mut Active, eos: &[u32], max_ctx: usize, pos: usize) -> bool {
    if a.req.cancel.load(Ordering::Relaxed) { let _ = a.req.out.send(Ev::Done(Ok(End::Stop))); return false; }
    let t = crate::think_budget::filter_tok(&mut a.think_budget, a.next);
    if t != a.next {
        a.next = t;
        if let Some(last) = a.gen_toks.last_mut() { *last = t; }
    }
    if a.req.out.send(Ev::Tok(t)).is_err() { return false; }
    a.gen += 1;
    if let Some(st) = a.schema.as_mut() {
        match st.step(t) {
            crate::json_schema::SchemaStep::Continue => {}
            crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid => {
                let _ = a.req.out.send(Ev::Done(Ok(End::Stop)));
                return false;
            }
        }
    }
    if eos.contains(&t) { let _ = a.req.out.send(Ev::Done(Ok(End::Stop))); return false; }
    if a.gen >= a.req.max_new || pos + 1 >= max_ctx { let _ = a.req.out.send(Ev::Done(Ok(End::Length))); return false; }
    true
}

/// The image signature of a prompt's first `upto` rows: (first row, rows, image hash) of every image span starting
/// there (a prefix-cache entry matches only the same images at the same rows, `VisionReq::key`'s content).
pub(crate) fn img_sig(vr: Option<&VisionReq>, upto: usize) -> Vec<(usize, usize, u64)> {
    match vr {
        Some(v) => v.images.iter().zip(&v.spans).filter(|(_, s)| s.0 < upto).map(|(im, s)| (s.0, s.1, im.hash)).collect(),
        None => Vec::new(),
    }
}

/// Run (or fetch from the tower cache) the tower of every image of `vr` whose rows lie at or after prompt row `from`,
/// and copy its features into lane-owned buffers `out` = (first prompt row, rows, [rows][D] f32).
fn splice_images(g: &GpuModel, vis: &mut Option<VisionGpu>, cache: &mut TowerCache, vr: &VisionReq, from: usize,
                 out: &mut Vec<(usize, usize, cudarc::driver::CudaSlice<f32>)>) -> Result<()> {
    let v = vis.as_mut().ok_or_else(|| anyhow!("this server has no vision tower (it did not load at boot): image requests cannot be served"))?;
    let pinned: Vec<u64> = vr.images.iter().map(|i| i.hash).collect();
    let d = v.cfg.text_hidden;
    for (im, &(s0, n)) in vr.images.iter().zip(&vr.spans) {
        if s0 + n <= from { continue; }
        let p = match cache.get(im.hash) {
            Some(p) => { mt::inc(&mt::VIS_CACHE_HITS); p }
            None => {
                let t0 = std::time::Instant::now();
                let buf = g.dev.alloc_zeros::<f32>(im.grid.tokens() * d)?;
                v.forward(im, super::super::gpu::dp(&buf), None)?;
                g.k.sync()?;
                mt::add(&mt::VIS_TOWER_US, t0.elapsed().as_micros() as u64);
                mt::inc(&mt::VIS_TOWERS);
                mt::add(&mt::VIS_TOWER_TOKENS, im.grid.tokens() as u64);
                cache.put(im.hash, buf, &pinned)
            }
        };
        let own = g.dev.alloc_zeros::<f32>(n * d)?;
        let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(super::super::gpu::dp(&own), p, n * d * 4, std::ptr::null_mut()) };
        anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "image features copy: {r:?}");
        out.push((s0, n, own));
        mt::add(&mt::VIS_SPLICED_ROWS, n as u64);
    }
    Ok(())
}

#[cfg(test)]
mod topk128_min_p_tests {
    use super::*;
    use crate::inkling2::mtp::policy::trunc_probs_min_p;

    fn make_topk128(logits: &[f32], t: f32) -> TopK128Row {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let mx = logits[idx[0]] as f64;
        let it = 1.0 / (t as f64);
        let total_sumexp: f64 = logits.iter().map(|&v| ((v as f64 - mx) * it).exp()).sum();
        let cands: Vec<(f32, u32)> = idx.into_iter().take(128).map(|i| (logits[i], i as u32)).collect();
        TopK128Row { cands, global_max: mx, total_sumexp }
    }

    #[test]
    fn topk128_min_p_matches_cpu_sample_and_trunc_probs() {
        // 256-token synthetic vocab with decaying logits so <128 clear min_p
        let mut logits = vec![-20.0f32; 256];
        for i in 0..256 {
            logits[i] = 5.0 - 0.12 * (i as f32);
        }
        // Permute a few top peaks so indices are non-monotonic
        logits.swap(0, 73);
        logits.swap(1, 199);
        logits.swap(2, 12);

        let configs = [
            (0.7f32, 1.0f32, 0.05f32, 0usize),
            (0.8, 0.9, 0.05, 0),
            (0.8, 0.9, 0.08, 40),
            (1.0, 0.95, 0.15, 0),
            (0.6, 1.0, 0.25, 16),
        ];
        for &(t, top_p, min_p, top_k) in &configs {
            let row = make_topk128(&logits, t);
            let supp = trunc_support_from_topk128_min_p(&row, t, top_p, min_p, top_k)
                .expect("peaked distribution must stay on fast TopK128 path");
            let full = trunc_probs_min_p(&logits, t, top_p, min_p, top_k);

            // Every non-zero probability in full must match supp to 1e-12
            let mut full_nz: Vec<(u32, f64)> = full.iter().enumerate()
                .filter(|&(_, &p)| p > 0.0)
                .map(|(i, &p)| (i as u32, p))
                .collect();
            let mut supp_sorted = supp.clone();
            supp_sorted.sort_by_key(|&(id, _)| id);
            full_nz.sort_by_key(|&(id, _)| id);
            assert_eq!(supp_sorted.len(), full_nz.len(), "support len mismatch for ({t},{top_p},{min_p},{top_k})");
            for (&(i1, p1), &(i2, p2)) in supp_sorted.iter().zip(&full_nz) {
                assert_eq!(i1, i2);
                assert!((p1 - p2).abs() < 1e-12, "prob mismatch for tok {i1}: {p1} vs {p2}");
            }

            // Sampled token must match cpu_sample_min_p identically across seeds
            for seed in 0..32u64 {
                let fast = sample_from_topk128_min_p(&row, t, top_p, min_p, top_k, seed).unwrap();
                let slow = cpu_sample_min_p(&logits, t, top_p, min_p, top_k, seed);
                assert_eq!(fast, slow, "draw mismatch at seed {seed} for ({t},{top_p},{min_p},{top_k})");
            }
        }

        // Flat distribution where all 128 candidates clear min_p with top_k==0 must cleanly return None (full-vocab fallback)
        let flat = vec![1.0f32; 256];
        let flat_row = make_topk128(&flat, 1.0);
        assert!(trunc_support_from_topk128_min_p(&flat_row, 1.0, 1.0, 0.05, 0).is_none());
    }
}
