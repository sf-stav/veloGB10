//! `flint::model` — GPU execution engine for `FlintForCausalLM` (`RecursiveSI/flint-v1.1-nvfp4` and
//! `RecursiveSI/flint-v1.1` lossless `bf12` / `bf16`), featuring:
//!   - Hybrid 14 Full-NoPE + 35 Sliding-Window-RoPE (`window = 513`, `SWA_RING_CAP = 2048`) GQA attention
//!     with learned `softmax_offset` attention sinks and `BF16` / `BF12` / `FP8` KV cache modes.
//!   - 2 Dense SwiGLU layers + 47 Sparse MoE layers (`E = 256`, `topk = 6` sigmoid + ungated `shared_expert`),
//!     100% GPU-resident grouped-tile dispatch (`flint_moe_build_tiles` -> zero D2H sync!).
//!   - Bounded LRU `GraphCache` (`M in 1..=16`) active identically across BOTH `temperature == 0` AND
//!     `temperature > 0` for single-lane decode, multi-lane continuous batching, and speculative verify!
//!   - Exact lossless Leviathan rejection sampling at `temperature >= 0` supporting full OpenAI `temperature`,
//!     `top_p`, `min_p`, `top_k` (`top_k <= 64` GPU fast-path + exact full-vocab path for `top_k == 0 || > 64`),
//!     incremental per-row `repetition_penalty`/`frequency_penalty`/`presence_penalty`, and `<think>`-aware
//!     JSON Schema FSM masking.

pub mod prefix;
pub mod serve;

use crate::flint::config::FlintConfig;
use crate::flint::gpu::weights::{MlpWeights, ModelWeights, StockWeightMode};
use crate::flint::gpu::{dp, FlintKernels, KArgs};
use crate::flint::tp::shard::{Rank, HEAD_DIM};
use crate::flint::tp::TpRank;
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const MAX_CHUNK: usize = 1024;
pub const MAX_VERIFY: usize = 16;
pub const MAX_COPYPF: usize = 256;
pub const SWA_RING_CAP: usize = 2048;
pub const MAX_SPLITS: usize = 16;
pub const GRAPH_CAP: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf16,
    Bf12,
    Fp8,
}

impl KvMode {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(|x| x.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") | Some("bf16") | Some("bfloat16") | Some("f16") | Some("fp16") => Ok(Self::Bf16),
            Some("bf12") | Some("lossless") => Ok(Self::Bf12),
            Some("fp8") | Some("fp8_e4m3") | Some("e4m3") => Ok(Self::Fp8),
            Some(other) => bail!("flint --kv-type: expected bf16|bf12|fp8, got {other:?}"),
        }
    }
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::Bf12 => 1,
            Self::Fp8 => 2,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
        }
    }
}

pub struct LayerKvSlab {
    pub k_bf16: Option<CudaSlice<u16>>,
    pub v_bf16: Option<CudaSlice<u16>>,
    pub k_u8: Option<CudaSlice<u8>>,
    pub v_u8: Option<CudaSlice<u8>>,
    pub k_meta: Option<CudaSlice<u8>>,
    pub v_meta: Option<CudaSlice<u8>>,
    pub k_f32: Option<CudaSlice<f32>>,
    pub v_f32: Option<CudaSlice<f32>>,
    pub kv_cap: usize,
    pub is_sliding: bool,
}

impl LayerKvSlab {
    #[inline]
    pub fn ptrs(&self) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        (
            self.k_bf16.as_ref().map_or(0, dp),
            self.v_bf16.as_ref().map_or(0, dp),
            self.k_u8.as_ref().map_or(0, dp),
            self.v_u8.as_ref().map_or(0, dp),
            self.k_meta.as_ref().map_or(0, dp),
            self.v_meta.as_ref().map_or(0, dp),
            self.k_f32.as_ref().map_or(0, dp),
            self.v_f32.as_ref().map_or(0, dp),
        )
    }
}

pub struct KvSlab {
    pub layers: Vec<LayerKvSlab>,
    pub n_lanes: usize,
    pub nkv: usize,
    pub kv_mode: KvMode,
}

impl KvSlab {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &FlintConfig,
        nkv: usize,
        n_lanes: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        n_layers: usize,
    ) -> Result<Arc<Self>> {
        let nl = n_lanes.max(1);
        let full_cap = max_seq_len.max(64);
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let is_sliding = cfg.is_sliding_layer(l);
            let kv_cap = if is_sliding { SWA_RING_CAP } else { full_cap };
            let heads = nl * kv_cap * nkv;
            let lk = match kv_mode {
                KvMode::Bf16 => LayerKvSlab {
                    k_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                    v_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                    k_u8: None, v_u8: None, k_meta: None, v_meta: None, k_f32: None, v_f32: None,
                    kv_cap, is_sliding,
                },
                KvMode::Bf12 => LayerKvSlab {
                    k_bf16: None, v_bf16: None,
                    k_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                    v_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                    k_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                    v_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                    k_f32: None, v_f32: None,
                    kv_cap, is_sliding,
                },
                KvMode::Fp8 => LayerKvSlab {
                    k_bf16: None, v_bf16: None,
                    k_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                    v_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                    k_meta: None, v_meta: None,
                    k_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                    v_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                    kv_cap, is_sliding,
                },
            };
            layers.push(lk);
        }
        Ok(Arc::new(Self { layers, n_lanes: nl, nkv, kv_mode }))
    }
}

pub struct Lane {
    pub lane_id: usize,
    pub pos: usize,
    pub slab: Arc<KvSlab>,
    pub last_hidden: CudaSlice<u16>,
}

pub struct Work {
    pub max_m: usize,
    pub d_ids: CudaSlice<u32>,
    pub d_row_pos: CudaSlice<i32>,
    pub d_row_lane: CudaSlice<i32>,
    pub h: CudaSlice<u16>,
    pub x_bf16: CudaSlice<u16>,
    pub x_f16: CudaSlice<u16>,
    pub qkv_bf16: CudaSlice<u16>,
    pub q_bf16: CudaSlice<u16>,
    pub attn_bf16: CudaSlice<u16>,
    pub attn_f16: CudaSlice<u16>,
    pub part_o: CudaSlice<f32>,
    pub part_lse: CudaSlice<f32>,
    pub delta_f32: CudaSlice<f32>,
    pub din_bf16: CudaSlice<u16>,
    pub din_f16: CudaSlice<u16>,
    pub router_logits: CudaSlice<f32>,
    pub topk_idx: CudaSlice<i32>,
    pub topk_w: CudaSlice<f32>,
    pub sorted_tok: CudaSlice<i32>,
    pub pair_pos: CudaSlice<i32>,
    pub tile_e: CudaSlice<i32>,
    pub tile_off: CudaSlice<i32>,
    pub tile_cnt: CudaSlice<i32>,
    pub total_tiles: CudaSlice<i32>,
    pub moe_din_bf16: CudaSlice<u16>,
    pub moe_din_f16: CudaSlice<u16>,
    pub moe_yf: CudaSlice<f32>,
    pub tfq5_gu_part: CudaSlice<f32>,
    pub tfq5_act_rot: CudaSlice<u16>,
    pub tfq5_act_sc: CudaSlice<f32>,
    pub logits: CudaSlice<f32>,
    // Sampling & penalty & schema scratch (zero per-step CUDA allocs!)
    pub d_drafts: CudaSlice<u32>,
    pub d_top_vals: CudaSlice<f32>,
    pub d_top_ids: CudaSlice<i32>,
    pub d_draft_logits: CudaSlice<f32>,
    pub d_pen_rows: CudaSlice<i32>,
    pub d_pen_toks: CudaSlice<u32>,
    pub d_pen_cnts: CudaSlice<i32>,
    pub d_pen_rep: CudaSlice<f32>,
    pub d_pen_freq: CudaSlice<f32>,
    pub d_pen_pres: CudaSlice<f32>,
    pub pen_cap: usize,
    pub d_schema_words: CudaSlice<u32>,
    pub d_schema_flags: CudaSlice<i32>,
    pub schema_cap_words: usize,
    pub df2_taps: CudaSlice<u16>,
}

struct GraphExec {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    last_used: u64,
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GraphKey {
    slab_ptr: u64,
    m: usize,
    n_splits_full: i32,
    n_splits_swa: i32,
    logits_rows: usize,
}

/// Bounded LRU CUDA Graph cache (`GRAPH_CAP = 128`), active across BOTH `T == 0` AND `T > 0`!
pub struct GraphCache {
    map: HashMap<GraphKey, GraphExec>,
    tick: u64,
    cap: usize,
}

impl GraphCache {
    pub fn new(cap: usize) -> Self {
        Self { map: HashMap::new(), tick: 0, cap: cap.max(8) }
    }
    pub fn clear(&mut self) {
        self.map.clear();
    }
    fn get(&mut self, key: &GraphKey) -> Option<sys::CUgraphExec> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(key).map(|g| {
            g.last_used = t;
            g.exec
        })
    }
    fn insert(&mut self, key: GraphKey, mut g: GraphExec) {
        if self.map.len() >= self.cap && !self.map.contains_key(&key) {
            if let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_used).map(|(k, _)| *k) {
                self.map.remove(&victim);
            }
        }
        self.tick += 1;
        g.last_used = self.tick;
        self.map.insert(key, g);
    }
}

pub struct VerifyOut {
    pub drafted: usize,
    pub accepted: usize,
    pub bonus: u32,
    pub emitted: Vec<u32>,
    pub hit_stop: bool,
    pub captured_graph: bool,
}

pub struct GpuModel {
    pub dev: Arc<CudaDevice>,
    pub cfg: FlintConfig,
    pub rank: Rank,
    pub w: ModelWeights,
    pub kv_mode: KvMode,
    pub tp: Option<TpRank>,
    pub tap_layers: Vec<usize>,
    pub graphs_enabled: bool,
    graphs: Mutex<GraphCache>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic uniform draw in `[0, 1)` keyed on `(seed, pos, channel)` — bit-identical across all TP ranks!
#[inline]
pub fn uniform01(seed: u64, pos: usize, channel: u64) -> f32 {
    let h = splitmix64(seed ^ ((pos as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ channel);
    ((h >> 40) as f32) * (1.0f32 / ((1u64 << 24) as f32))
}

#[inline]
fn attn_splits(eff_len: usize) -> i32 {
    if eff_len < 64 {
        1
    } else if eff_len < 256 {
        4
    } else if eff_len < 1024 {
        8
    } else {
        16
    }
}

/// Build the exact OpenAI `(temperature, top_k, min_p, top_p)` probability distribution over sorted
/// descending `(logit, global_id)` candidates `cands[..]` (already truncated to `top_k`).
fn build_nucleus_probs(
    cands: &[(f32, u32)],
    temperature: f32,
    min_p: f32,
    top_p: f32,
) -> Vec<(u32, f32)> {
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if temperature <= 1e-5 || cands.len() == 1 || !cands[0].0.is_finite() || cands[0].0 <= -1e30 {
        return vec![(cands[0].1, 1.0)];
    }
    let inv_t = 1.0f32 / temperature;
    let max_l = cands[0].0 * inv_t;
    let mut weights: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
    for &(l, id) in cands {
        if l <= -1e30 || !l.is_finite() {
            break;
        }
        let w = (l * inv_t - max_l).exp();
        if w > 0.0 {
            weights.push((id, w));
        }
    }
    if weights.is_empty() {
        return vec![(cands[0].1, 1.0)];
    }
    // `min_p` filter (`w_0 == 1.0`, so floor = `min_p`)
    if min_p > 0.0 {
        let keep = weights.iter().take_while(|&&(_, w)| w >= min_p).count().max(1);
        weights.truncate(keep);
    }
    let sum_w: f32 = weights.iter().map(|&(_, w)| w).sum();
    if sum_w <= 0.0 {
        return vec![(weights[0].0, 1.0)];
    }
    for (_, w) in &mut weights {
        *w /= sum_w;
    }
    // `top_p` nucleus filter
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cutoff = weights.len() - 1;
        for (i, &(_, p)) in weights.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i;
                break;
            }
        }
        weights.truncate(cutoff + 1);
        let nuc_sum: f32 = weights.iter().map(|&(_, p)| p).sum();
        if nuc_sum > 0.0 {
            for (_, p) in &mut weights {
                *p /= nuc_sum;
            }
        }
    }
    weights
}

#[inline]
fn draw_categorical(probs: &[(u32, f32)], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if u < acc {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

/// Exact lossless Leviathan rejection-sampling step against target distribution `probs` (`p_r(v)`):
///   - Proposal is deterministic `d_r` (`q_r(d_r) = 1`, `q_r(v) = 0` for `v != d_r`).
///   - Accept `d_r` iff `u_accept < p_r(d_r)`.
///   - Otherwise reject and draw bonus token from exact residual `p'_r(v) = p_r(v) * 1[v != d_r] / (1 - p_r(d_r))`!
fn leviathan_verify_one(probs: &[(u32, f32)], draft_tok: u32, u_accept: f32, u_resid: f32) -> (bool, u32) {
    let p_draft = probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, p)| p);
    if u_accept < p_draft {
        return (true, draft_tok);
    }
    let rem = 1.0f32 - p_draft;
    if rem <= 1e-12 {
        // Numerical guard when p_draft rounded to 1.0 (only possible if u_accept >= 1.0, which uniform01 never produces)
        return (true, draft_tok);
    }
    let target = u_resid * rem;
    let mut acc = 0.0f32;
    let mut fallback = None;
    for &(id, p) in probs {
        if id == draft_tok {
            continue;
        }
        fallback = Some(id);
        acc += p;
        if target < acc {
            return (false, id);
        }
    }
    (false, fallback.unwrap_or(draft_tok))
}

/// Exact lossless Real-Q Leviathan rejection-sampling step (`Leviathan et al., 2023`):
///   - When `q_cands` is `None`: deterministic drafter (`q(draft_tok) = 1`) -> `leviathan_verify_one`.
///   - When `q_cands` is `Some(qc)`: stochastic drafter (`incoai/Flint-DFlash2`) where `draft_tok` was drawn
///     from normalized proposal distribution `q(v)` (`\sum_{(c, q)} q = 1`, `q(v) = 0` outside `qc`).
///     1. Accept `draft_tok` iff `u_accept * q(draft_tok) < p(draft_tok)` (`min(1, p / q)`).
///     2. On rejection, since `p(v) = 0` outside `probs`, 100% of `max(0, p(v) - q(v)) > 0` lies inside `probs`!
///        Sample bonus token from exact normalized residual `r(v) \propto max(0, p(v) - q(v))`, preserving
///        `\mathbb{P}(output = v) == p(v)` identically while boosting expected acceptance to `1 - TVD(p, q)`!
fn leviathan_verify_rq(
    probs: &[(u32, f32)],
    draft_tok: u32,
    q_cands: Option<&[(u32, f32)]>,
    u_accept: f32,
    u_resid: f32,
) -> (bool, u32) {
    let Some(qc) = q_cands else {
        return leviathan_verify_one(probs, draft_tok, u_accept, u_resid);
    };
    let p_d = probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, p)| p);
    let q_d: f32 = qc.iter().filter(|&&(id, _)| id == draft_tok).map(|&(_, q)| q).sum();
    if q_d <= 0.0 {
        if p_d > 0.0 && u_accept < p_d {
            return (true, draft_tok);
        }
        return (false, draw_categorical(probs, u_resid));
    }
    if u_accept * q_d < p_d {
        return (true, draft_tok);
    }
    let mut z = 0.0f32;
    for &(id, p_v) in probs {
        let q_v: f32 = qc.iter().filter(|&&(cid, _)| cid == id).map(|&(_, q)| q).sum();
        let diff = p_v - q_v;
        if diff > 0.0 {
            z += diff;
        }
    }
    if z <= 1e-12 {
        if p_d > 0.0 {
            return (true, draft_tok);
        }
        return (false, draw_categorical(probs, u_resid));
    }
    let target = u_resid * z;
    let mut acc = 0.0f32;
    let mut fallback = None;
    for &(id, p_v) in probs {
        let q_v: f32 = qc.iter().filter(|&&(cid, _)| cid == id).map(|&(_, q)| q).sum();
        let diff = p_v - q_v;
        if diff > 0.0 {
            fallback = Some(id);
            acc += diff;
            if target < acc {
                return (false, id);
            }
        }
    }
    (false, fallback.unwrap_or_else(|| draw_categorical(probs, u_resid)))
}

impl GpuModel {
    pub fn load_rank(dir: &Path, dev: &Arc<CudaDevice>, rank: Option<Rank>) -> Result<Self> {
        Self::load_rank_opts(dir, dev, rank, StockWeightMode::Bf12, true)
    }

    pub fn load_rank_opts(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: Option<Rank>,
        stock_mode: StockWeightMode,
        use_stage_cache: bool,
    ) -> Result<Self> {
        Self::load_slice(dir, dev, rank, stock_mode, None, use_stage_cache)
    }

    pub fn load_slice(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: Option<Rank>,
        stock_mode: StockWeightMode,
        n_layers_limit: Option<usize>,
        use_stage_cache: bool,
    ) -> Result<Self> {
        let k = FlintKernels::global(dev)?;
        let cfg0 = FlintConfig::load(dir)?;
        let rk = rank.unwrap_or_else(|| Rank::solo(&cfg0));
        let (w, cfg) = ModelWeights::load(dir, dev, &rk, stock_mode, n_layers_limit, use_stage_cache)?;
        let l2_armed = crate::l2_pin::init_persisting_l2(dev);
        if l2_armed > 0 {
            let _ = crate::l2_pin::pin_stream_window(k.stream.get(), dp(&w.embed), l2_armed, 1.0);
        }
        Ok(Self {
            dev: dev.clone(),
            cfg,
            rank: rk,
            w,
            kv_mode: KvMode::Bf16,
            tp: None,
            tap_layers: Vec::new(),
            graphs_enabled: true,
            graphs: Mutex::new(GraphCache::new(GRAPH_CAP)),
        })
    }

    pub fn new_work(&self, _max_seq_len: usize) -> Result<Work> {
        let m = MAX_CHUNK;
        let d = self.cfg.hidden_size;
        let nq = self.rank.nh;
        let nkv = self.rank.nkv;
        let qkv_dim = (nq + 2 * nkv) * HEAD_DIM;
        let max_inter = self.rank.dense_inner().max(self.rank.shared_inner()).max(64);
        let k_top = self.cfg.num_experts_per_tok;
        let e_loc = self.rank.local_experts().max(1);
        let max_pairs = m * k_top;
        // Max 16-row tiles across local experts for `M` tokens: at most `ceil(M*K / 16) + E_local`!
        let max_tiles = (max_pairs / 16) + e_loc + 8;
        let vn = self.rank.vn.max(128);
        let nw = crate::json_schema::vocab_words(self.cfg.vocab_size);
        let pen_cap = 32_768usize;
        let schema_cap_words = (MAX_VERIFY + 1) * nw;

        let f16_act = self.w.uses_f16_act;
        let ws = Work {
            max_m: m,
            d_ids: self.dev.alloc_zeros::<u32>(m)?,
            d_row_pos: self.dev.alloc_zeros::<i32>(m)?,
            d_row_lane: self.dev.alloc_zeros::<i32>(m)?,
            h: self.dev.alloc_zeros::<u16>(m * d)?,
            x_bf16: self.dev.alloc_zeros::<u16>(m * d.max(nq * HEAD_DIM))?,
            x_f16: self.dev.alloc_zeros::<u16>(if f16_act { m * d.max(nq * HEAD_DIM) } else { 1 })?,
            qkv_bf16: self.dev.alloc_zeros::<u16>(m * qkv_dim)?,
            q_bf16: self.dev.alloc_zeros::<u16>(m * nq * HEAD_DIM)?,
            attn_bf16: self.dev.alloc_zeros::<u16>(m * nq * HEAD_DIM)?,
            attn_f16: self.dev.alloc_zeros::<u16>(if f16_act { m * nq * HEAD_DIM } else { 1 })?,
            part_o: self.dev.alloc_zeros::<f32>(MAX_SPLITS * MAX_COPYPF * nq * HEAD_DIM)?,
            part_lse: self.dev.alloc_zeros::<f32>(MAX_SPLITS * MAX_COPYPF * nq * 2)?,
            delta_f32: self.dev.alloc_zeros::<f32>(m * d)?,
            din_bf16: self.dev.alloc_zeros::<u16>(m * max_inter)?,
            din_f16: self.dev.alloc_zeros::<u16>(if f16_act { m * max_inter } else { 1 })?,
            router_logits: self.dev.alloc_zeros::<f32>(m * self.cfg.num_experts)?,
            topk_idx: self.dev.alloc_zeros::<i32>(max_pairs)?,
            topk_w: self.dev.alloc_zeros::<f32>(max_pairs)?,
            sorted_tok: self.dev.alloc_zeros::<i32>(max_pairs)?,
            pair_pos: self.dev.alloc_zeros::<i32>(max_pairs)?,
            tile_e: self.dev.alloc_zeros::<i32>(max_tiles)?,
            tile_off: self.dev.alloc_zeros::<i32>(max_tiles)?,
            tile_cnt: self.dev.alloc_zeros::<i32>(max_tiles)?,
            total_tiles: self.dev.alloc_zeros::<i32>(4)?,
            moe_din_bf16: self.dev.alloc_zeros::<u16>(max_pairs * self.cfg.moe_intermediate_size)?,
            moe_din_f16: self.dev.alloc_zeros::<u16>(if f16_act { max_pairs * self.cfg.moe_intermediate_size } else { 1 })?,
            moe_yf: self.dev.alloc_zeros::<f32>(max_pairs * d)?,
            tfq5_gu_part: self.dev.alloc_zeros::<f32>(if self.cfg.pack_format == crate::flint::config::PackFormat::AsymTfq5 {
                max_pairs * 2 * 4 * self.cfg.moe_intermediate_size
            } else {
                1
            })?,
            tfq5_act_rot: self.dev.alloc_zeros::<u16>(if self.cfg.pack_format == crate::flint::config::PackFormat::AsymTfq5 {
                max_pairs * self.cfg.moe_intermediate_size
            } else {
                1
            })?,
            tfq5_act_sc: self.dev.alloc_zeros::<f32>(if self.cfg.pack_format == crate::flint::config::PackFormat::AsymTfq5 {
                max_pairs * (self.cfg.moe_intermediate_size / 128)
            } else {
                1
            })?,
            logits: self.dev.alloc_zeros::<f32>(m * vn)?,
            d_drafts: self.dev.alloc_zeros::<u32>(MAX_COPYPF + 4)?,
            d_top_vals: self.dev.alloc_zeros::<f32>((MAX_COPYPF + 4) * 64)?,
            d_top_ids: self.dev.alloc_zeros::<i32>((MAX_COPYPF + 4) * 64)?,
            d_draft_logits: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_rows: self.dev.alloc_zeros::<i32>(pen_cap)?,
            d_pen_toks: self.dev.alloc_zeros::<u32>(pen_cap)?,
            d_pen_cnts: self.dev.alloc_zeros::<i32>(pen_cap)?,
            d_pen_rep: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_freq: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_pres: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            pen_cap,
            d_schema_words: self.dev.alloc_zeros::<u32>(schema_cap_words)?,
            d_schema_flags: self.dev.alloc_zeros::<i32>(MAX_VERIFY + 4)?,
            schema_cap_words,
            df2_taps: self.dev.alloc_zeros::<u16>(if self.tap_layers.is_empty() {
                1
            } else {
                m * self.tap_layers.len() * d
            })?,
        };
        self.dev.synchronize()?;
        Ok(ws)
    }

    pub fn new_lanes(&self, n_lanes: usize, max_seq_len: usize) -> Result<Vec<Lane>> {
        let nl = n_lanes.max(1);
        let slab = KvSlab::alloc(
            &self.dev,
            &self.cfg,
            self.rank.nkv,
            nl,
            max_seq_len,
            self.kv_mode,
            self.w.layers.len(),
        )?;
        let mut out = Vec::with_capacity(nl);
        for lid in 0..nl {
            out.push(Lane {
                lane_id: lid,
                pos: 0,
                slab: Arc::clone(&slab),
                last_hidden: self.dev.alloc_zeros::<u16>(self.cfg.hidden_size)?,
            });
        }
        self.dev.synchronize()?;
        Ok(out)
    }

    pub fn new_lane(&self, max_seq_len: usize) -> Result<Lane> {
        Ok(self.new_lanes(1, max_seq_len)?.pop().unwrap())
    }

    pub fn reset_lane(&self, lane: &mut Lane) -> Result<()> {
        lane.pos = 0;
        Ok(())
    }

    pub fn new_snap(&self, lane: &Lane) -> Result<prefix::Snap> {
        prefix::Snap::alloc(&self.dev, lane)
    }

    pub fn snap_save(&self, lane: &Lane, snap: &mut prefix::Snap) -> Result<()> {
        let k = FlintKernels::global(&self.dev)?;
        snap.save(k, lane)
    }

    pub fn snap_restore(&self, lane: &mut Lane, snap: &prefix::Snap, pos: usize) -> Result<()> {
        let k = FlintKernels::global(&self.dev)?;
        snap.restore(k, lane, pos)
    }

    #[inline]
    fn can_graph(&self) -> bool {
        self.graphs_enabled && self.tp.as_ref().map_or(true, |tp| tp.x.can_graph())
    }

    /// Launch the pure-GPU transformer stack across `self.w.layers[0..nl]` on `ws.d_ids[0..m]`,
    /// `ws.d_row_pos[0..m]`, `ws.d_row_lane[0..m]`.
    /// `logits_rows`: `0` = skip `lm_head`, `1` = compute `lm_head` on row `m - 1` into `ws.logits[0..vn]`,
    /// `m` = compute `lm_head` on all `m` rows into `ws.logits[0..m*vn]`.
    fn launch_forward_ops(
        &self,
        k: &FlintKernels,
        ws: &Work,
        slab: &KvSlab,
        m: usize,
        single_lane_id: Option<usize>,
        n_splits_full: i32,
        n_splits_swa: i32,
        logits_rows: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let nq = self.rank.nh;
        let nkv = self.rank.nkv;
        let f16_ptr = if self.w.uses_f16_act { dp(&ws.x_f16) } else { 0u64 };
        let attn_f16_ptr = if self.w.uses_f16_act { dp(&ws.attn_f16) } else { 0u64 };
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let kv_code = slab.kv_mode.code();

        // 1. Embedding gather -> `ws.h[0..m, d]`
        k.launch(
            "flint_embed_gather",
            ((d as u32).div_ceil(256), m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&self.w.embed)).v(dp(&ws.d_ids)).v(dp(&ws.h)).v(m as i32).v(d as i32),
        )?;

        let nl = self.w.layers.len();
        for l in 0..nl {
            let lw = &self.w.layers[l];
            let lk = &slab.layers[l];
            let sw = if lk.is_sliding { self.cfg.sliding_window as i32 } else { 0 };
            let skip_rope = i32::from(self.cfg.skip_rope(l));

            // 2a. Input RMSNorm (for layer 0; layers `l > 0` fuse prev residual + input_norm when possible!)
            if l == 0 {
                k.launch(
                    "flint_rmsnorm",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.h)).v(dp(&lw.input_norm))
                        .v(dp(&ws.x_bf16)).v(f16_ptr)
                        .v(m as i32).v(d as i32).v(eps),
                )?;
            }

            // 2b. Fused QKV GEMM -> `ws.qkv_bf16`
            k.linear_gemm(&lw.attn.qkv, dp(&ws.x_bf16), dp(&ws.x_f16), dp(&ws.qkv_bf16), 0, m, 0)?;

            // 2c. Fused QK-RMSNorm + optional NeoX RoPE + KV cache write
            let (kb16, vb16, ku8, vu8, km, vm, kf32, vf32) = lk.ptrs();
            let total_h = (nq + 2 * nkv) as u32;
            k.launch(
                "flint_qknorm_rope_kv_write",
                (total_h, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.qkv_bf16))
                    .v(dp(&lw.attn.q_norm))
                    .v(dp(&lw.attn.k_norm))
                    .v(dp(&self.w.inv_freq))
                    .v(dp(&ws.d_row_pos))
                    .v(dp(&ws.d_row_lane))
                    .v(dp(&ws.q_bf16))
                    .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                    .v(m as i32).v(nq as i32).v(nkv as i32).v(lk.kv_cap as i32).v(sw)
                    .v(skip_rope).v(kv_code).v(eps),
            )?;

            // 2d. Attention (exact batch-invariant split-KV across decode, verify & COPYPF `m <= MAX_COPYPF`,
            //     and tiled Tensor-Core FlashAttention on wide prompt prefill chunks `m > MAX_COPYPF`!)
            if m <= MAX_COPYPF {
                let ns = if lk.is_sliding { n_splits_swa } else { n_splits_full };
                k.launch(
                    "flint_attn_dec_splitkv",
                    (nq.div_ceil(8) as u32, m as u32, ns as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.q_bf16))
                        .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                        .v(dp(&lw.attn.sink))
                        .v(dp(&ws.d_row_pos))
                        .v(dp(&ws.d_row_lane))
                        .v(dp(&self.w.q_to_kvh))
                        .v(dp(&ws.part_o))
                        .v(dp(&ws.part_lse))
                        .v(dp(&ws.attn_bf16))
                        .v(attn_f16_ptr)
                        .v(m as i32).v(nq as i32).v(nkv as i32).v(lk.kv_cap as i32).v(sw)
                        .v(ns).v(kv_code).v(scale),
                )?;
                if ns > 1 {
                    k.launch(
                        "flint_attn_dec_combine",
                        (nq as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                            .v(dp(&ws.attn_bf16)).v(attn_f16_ptr)
                            .v(m as i32).v(nq as i32).v(ns),
                    )?;
                }
            } else if !lk.is_sliding && single_lane_id.is_some() && m > MAX_COPYPF {
                // Tiled Tensor-Core FlashAttention (`m16n8k16` Q@K^T + P@V) on 14 full-attention layers!
                let lid = single_lane_id.unwrap() as i32;
                k.launch(
                    "flint_attn_prefill_tc",
                    (nq as u32, m.div_ceil(64) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.q_bf16))
                        .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                        .v(dp(&lw.attn.sink))
                        .v(dp(&ws.d_row_pos))
                        .v(lid)
                        .v(dp(&self.w.q_to_kvh))
                        .v(dp(&ws.attn_bf16))
                        .v(attn_f16_ptr)
                        .v(m as i32).v(nq as i32).v(nkv as i32).v(lk.kv_cap as i32).v(sw)
                        .v(kv_code).v(scale),
                )?;
            } else {
                // Exact warp-per-head FP32 online softmax (fast on 35 SWA layers <= 513 keys!)
                k.launch(
                    "flint_attn_prefill_exact",
                    (nq as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.q_bf16))
                        .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                        .v(dp(&lw.attn.sink))
                        .v(dp(&ws.d_row_pos))
                        .v(dp(&ws.d_row_lane))
                        .v(dp(&self.w.q_to_kvh))
                        .v(dp(&ws.attn_bf16))
                        .v(attn_f16_ptr)
                        .v(m as i32).v(nq as i32).v(nkv as i32).v(lk.kv_cap as i32).v(sw)
                        .v(kv_code).v(scale),
                )?;
            }

            // 2e. Attention O-proj -> `ws.delta_f32` (`out_mode = 1`)
            k.linear_gemm(&lw.attn.o_proj, dp(&ws.attn_bf16), dp(&ws.attn_f16), 0, dp(&ws.delta_f32), m, 1)?;

            // 2f. TP AllReduce + Residual Add + Post-Attention RMSNorm (consumer-fused on RDMA TP=2..8!)
            let fused_attn = if let Some(tp) = &self.tp {
                tp.x.all_reduce_resnorm_f32(
                    &self.dev,
                    dp(&ws.h),
                    dp(&ws.delta_f32),
                    dp(&lw.post_attn_norm),
                    dp(&ws.x_bf16),
                    f16_ptr,
                    m,
                    d,
                    eps,
                )?
            } else {
                false
            };
            if !fused_attn {
                if let Some(tp) = &self.tp {
                    tp.x.all_reduce_f32(&self.dev, dp(&ws.delta_f32), m * d)?;
                }
                k.launch(
                    "flint_res_add_rmsnorm",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.h)).v(dp(&ws.delta_f32)).v(dp(&lw.post_attn_norm))
                        .v(dp(&ws.x_bf16)).v(f16_ptr)
                        .v(m as i32).v(d as i32).v(eps),
                )?;
            }

            // 2g. MLP / MoE -> `ws.delta_f32`
            match &lw.mlp {
                MlpWeights::Dense { gu, down } => {
                    k.swiglu_pair(gu, dp(&ws.x_bf16), dp(&ws.x_f16), dp(&ws.din_bf16), dp(&ws.din_f16), m)?;
                    k.linear_gemm(down, dp(&ws.din_bf16), dp(&ws.din_f16), 0, dp(&ws.delta_f32), m, 1)?;
                }
                MlpWeights::Moe { router_w, expert_bias, shared_gu, shared_down, routed } => {
                    let e_tot = self.cfg.num_experts;
                    let k_top = self.cfg.num_experts_per_tok;
                    // Shared expert -> writes `ws.delta_f32` (`out_mode = 1`)
                    if shared_gu.ni() > 0 {
                        k.swiglu_pair(shared_gu, dp(&ws.x_bf16), dp(&ws.x_f16), dp(&ws.din_bf16), dp(&ws.din_f16), m)?;
                        k.linear_gemm(shared_down, dp(&ws.din_bf16), dp(&ws.din_f16), 0, dp(&ws.delta_f32), m, 1)?;
                    } else {
                        k.memset_zero_async(dp(&ws.delta_f32), m * d * 4)?;
                    }

                    // Router logits (`[M, E]`) + sigmoid top-6 (`flint_router_topk256`)
                    if m > MAX_COPYPF {
                        k.launch(
                            "flint_router_logits_tc_pf",
                            (m.div_ceil(64) as u32, e_tot.div_ceil(64) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws.x_bf16)).v(dp(router_w)).v(dp(&ws.router_logits))
                                .v(m as i32).v(d as i32).v(e_tot as i32),
                        )?;
                    } else {
                        k.launch(
                            "flint_router_logits",
                            (e_tot.div_ceil(2) as u32, m.div_ceil(8) as u32, 1),
                            (64, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws.x_bf16)).v(dp(router_w)).v(dp(&ws.router_logits))
                                .v(m as i32).v(d as i32).v(e_tot as i32),
                        )?;
                    }
                    let bias_ptr = expert_bias.as_ref().map_or(0u64, dp);
                    k.launch(
                        "flint_router_topk256",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.router_logits)).v(bias_ptr)
                            .v(dp(&ws.topk_idx)).v(dp(&ws.topk_w))
                            .v(m as i32).v(e_tot as i32).v(k_top as i32),
                    )?;

                    // GPU-resident grouped-tile build (`flint_moe_build_tiles`)
                    let e_loc = self.rank.local_experts();
                    if e_loc > 0 {
                        k.launch(
                            "flint_moe_build_tiles",
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws.topk_idx))
                                .v(dp(&ws.sorted_tok))
                                .v(dp(&ws.pair_pos))
                                .v(dp(&ws.tile_e))
                                .v(dp(&ws.tile_off))
                                .v(dp(&ws.tile_cnt))
                                .v(dp(&ws.total_tiles))
                                .v(m as i32).v(k_top as i32).v(self.rank.e0 as i32).v(self.rank.e1 as i32),
                        )?;
                        let max_pairs = m * k_top;
                        let max_tiles = if max_pairs <= 16 {
                            max_pairs as u32
                        } else {
                            ((max_pairs / 16) + e_loc).min(max_pairs).min(ws.tile_e.len()) as u32
                        };
                        k.routed_moe(
                            routed,
                            dp(&ws.x_bf16),
                            dp(&ws.x_f16),
                            dp(&ws.moe_din_bf16),
                            dp(&ws.moe_din_f16),
                            dp(&ws.moe_yf),
                            dp(&ws.sorted_tok),
                            dp(&ws.tile_e),
                            dp(&ws.tile_off),
                            dp(&ws.tile_cnt),
                            dp(&ws.total_tiles),
                            dp(&ws.tfq5_gu_part),
                            dp(&ws.tfq5_act_rot),
                            dp(&ws.tfq5_act_sc),
                            max_tiles,
                            m,
                        )?;
                        let add_to_out = i32::from(shared_gu.ni() > 0);
                        k.launch(
                            "flint_moe_combine",
                            ((d as u32).div_ceil(256), m as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws.moe_yf)).v(dp(&ws.pair_pos)).v(dp(&ws.topk_w)).v(dp(&ws.delta_f32))
                                .v(m as i32).v(d as i32).v(k_top as i32).v(add_to_out),
                        )?;
                    }
                }
            }

            // 2h. End-of-layer AllReduce + Residual (+ next layer's `input_norm` or final `norm`!)
            let next_norm = if l + 1 < nl {
                Some(dp(&self.w.layers[l + 1].input_norm))
            } else if logits_rows == m {
                Some(dp(&self.w.norm))
            } else {
                None
            };
            if let Some(wn_ptr) = next_norm {
                let fused_mlp = if let Some(tp) = &self.tp {
                    tp.x.all_reduce_resnorm_f32(
                        &self.dev,
                        dp(&ws.h),
                        dp(&ws.delta_f32),
                        wn_ptr,
                        dp(&ws.x_bf16),
                        f16_ptr,
                        m,
                        d,
                        eps,
                    )?
                } else {
                    false
                };
                if !fused_mlp {
                    if let Some(tp) = &self.tp {
                        tp.x.all_reduce_f32(&self.dev, dp(&ws.delta_f32), m * d)?;
                    }
                    k.launch(
                        "flint_res_add_rmsnorm",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.h)).v(dp(&ws.delta_f32)).v(wn_ptr)
                            .v(dp(&ws.x_bf16)).v(f16_ptr)
                            .v(m as i32).v(d as i32).v(eps),
                    )?;
                }
            } else {
                if let Some(tp) = &self.tp {
                    tp.x.all_reduce_f32(&self.dev, dp(&ws.delta_f32), m * d)?;
                }
                k.launch(
                    "flint_residual_add_f32",
                    (((m * d) as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&ws.h)).v(dp(&ws.delta_f32)).v((m * d) as i32),
                )?;
            }

            // 2i. Optional DFlash2 hidden-state tap capture (`hidden_states[l + 1] == ws.h`, CUDA-Graph-safe!)
            if !self.tap_layers.is_empty() {
                if let Some(tap_idx) = self.tap_layers.iter().position(|&tl| tl == l) {
                    k.launch(
                        "flint_df2_store_tap",
                        ((d as u32).div_ceil(256), m as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.h))
                            .v(dp(&ws.df2_taps))
                            .v(m as i32)
                            .v(d as i32)
                            .v(tap_idx as i32)
                            .v(self.tap_layers.len() as i32),
                    )?;
                }
            }
        }

        // 3. Vocab-parallel `lm_head`
        if logits_rows == m && m > 0 {
            k.linear_gemm(&self.w.lm_head, dp(&ws.x_bf16), dp(&ws.x_f16), 0, dp(&ws.logits), m, 1)?;
        } else if logits_rows == 1 && m > 1 {
            let last_h = dp(&ws.h) + (((m - 1) * d * 2) as u64);
            k.launch(
                "flint_rmsnorm",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(last_h).v(dp(&self.w.norm))
                    .v(dp(&ws.x_bf16)).v(f16_ptr)
                    .v(1i32).v(d as i32).v(eps),
            )?;
            k.linear_gemm(&self.w.lm_head, dp(&ws.x_bf16), dp(&ws.x_f16), 0, dp(&ws.logits), 1, 1)?;
        }

        Ok(())
    }

    /// Execute `launch_forward_ops`, capturing & replaying a CUDA Graph whenever `m <= MAX_VERIFY` (`1..=16`)!
    /// Active identically for BOTH `temperature == 0` AND `temperature > 0`! Returns `Ok(true)` iff a new graph was captured.
    fn run_forward(
        &self,
        ws: &Work,
        slab: &KvSlab,
        ids: &[u32],
        row_pos: &[i32],
        row_lane: &[i32],
        single_lane_id: Option<usize>,
        logits_rows: usize,
    ) -> Result<bool> {
        let m = ids.len();
        ensure!(m > 0 && m <= ws.max_m && row_pos.len() == m && row_lane.len() == m, "flint run_forward invalid m={m}");
        let k = FlintKernels::global(&self.dev)?;
        k.htod_async(ids, dp(&ws.d_ids))?;
        k.htod_async(row_pos, dp(&ws.d_row_pos))?;
        k.htod_async(row_lane, dp(&ws.d_row_lane))?;

        let max_pos = row_pos.iter().copied().max().unwrap_or(0).max(0) as usize;
        let ns_full = attn_splits(max_pos + 1);
        let ns_swa = attn_splits((max_pos + 1).min(self.cfg.sliding_window.max(1)));

        if m <= MAX_VERIFY && self.can_graph() && self.w.layers.len() == self.cfg.num_hidden_layers {
            let slab_ptr = slab.layers.first().map_or(0, |lk| {
                let p = lk.ptrs();
                p.0.max(p.2)
            });
            let gkey = GraphKey { slab_ptr, m, n_splits_full: ns_full, n_splits_swa: ns_swa, logits_rows };
            if let Some(exec) = self.graphs.lock().unwrap().get(&gkey) {
                k.bind_ctx()?;
                let r = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "flint cuGraphLaunch(m={m}): {r:?}");
                return Ok(false);
            }

            // Capture graph on `k.stream` (`RELAXED` mode after syncing prior async H2D uploads)
            k.sync()?;
            k.bind_ctx()?;
            let st = k.stream.get();
            let r_beg = unsafe {
                sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            };
            if r_beg == sys::CUresult::CUDA_SUCCESS {
                let res = self.launch_forward_ops(k, ws, slab, m, single_lane_id, ns_full, ns_swa, logits_rows);
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    let r_inst = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                    if r_inst == sys::CUresult::CUDA_SUCCESS && !exec.is_null() {
                        let r_launch = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_launch == sys::CUresult::CUDA_SUCCESS, "flint cuGraphLaunch first(m={m}): {r_launch:?}");
                        self.graphs.lock().unwrap().insert(gkey, GraphExec { graph, exec, last_used: 0 });
                        return Ok(true);
                    }
                    unsafe { let _ = sys::cuGraphDestroy(graph); }
                } else if !graph.is_null() {
                    unsafe { let _ = sys::cuGraphDestroy(graph); }
                }
            }
        }

        self.launch_forward_ops(k, ws, slab, m, single_lane_id, ns_full, ns_swa, logits_rows)?;
        Ok(false)
    }

    /// Single-lane prefill / decode forward (`ids` starting at `lane.pos`, updating `lane.pos += ids.len()`
    /// and saving the final row's hidden state into `lane.last_hidden`).
    pub fn forward_tokens(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        need_logits: bool,
        all_row_logits: bool,
    ) -> Result<()> {
        let m = ids.len();
        ensure!(m > 0 && m <= ws.max_m, "flint forward_tokens m={m} out of 1..={}", ws.max_m);
        let p0 = lane.pos;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        let logits_rows = if !need_logits {
            0
        } else if all_row_logits {
            m
        } else {
            1
        };
        self.run_forward(ws, &lane.slab, ids, &row_pos, &row_lane, Some(lane.lane_id), logits_rows)?;
        let d = self.cfg.hidden_size;
        let k = FlintKernels::global(&self.dev)?;
        let last_off = ((m - 1) * d * 2) as u64;
        k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + last_off, d * 2)?;
        lane.pos = p0 + m;
        Ok(())
    }

    pub fn forward_tokens_peer(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        need_logits: bool,
    ) -> Result<()> {
        self.forward_tokens(ws, lane, ids, need_logits, false)
    }

    /// Zero-layer exact-prompt prefix-cache hit: compute `norm + lm_head` directly from `lane.last_hidden`!
    pub fn logits_from_last_hidden(&self, ws: &mut Work, lane: &Lane) -> Result<()> {
        let k = FlintKernels::global(&self.dev)?;
        let d = self.cfg.hidden_size;
        let f16_ptr = if self.w.uses_f16_act { dp(&ws.x_f16) } else { 0u64 };
        k.launch(
            "flint_rmsnorm",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&lane.last_hidden)).v(dp(&self.w.norm))
                .v(dp(&ws.x_bf16)).v(f16_ptr)
                .v(1i32).v(d as i32).v(self.cfg.rms_norm_eps),
        )?;
        k.linear_gemm(&self.w.lm_head, dp(&ws.x_bf16), dp(&ws.x_f16), 0, dp(&ws.logits), 1, 1)
    }

    pub fn logits_from_last_hidden_peer(&self, ws: &mut Work, lane: &Lane) -> Result<()> {
        self.logits_from_last_hidden(ws, lane)
    }

    /// Apply sparse in-place OpenAI repetition / frequency / presence penalties on `ws.logits[0..sp.rows, 0..vn]`.
    pub fn apply_penalties_sparse(&self, ws: &mut Work, sp: &crate::sampler::SparsePenalties) -> Result<()> {
        if sp.entries.is_empty() || self.rank.vn == 0 {
            return Ok(());
        }
        let k = FlintKernels::global(&self.dev)?;
        k.htod_async(&sp.rep, dp(&ws.d_pen_rep))?;
        k.htod_async(&sp.freq, dp(&ws.d_pen_freq))?;
        k.htod_async(&sp.pres, dp(&ws.d_pen_pres))?;

        for chunk in sp.entries.chunks(ws.pen_cap) {
            let nnz = chunk.len();
            let rows_i: Vec<i32> = chunk.iter().map(|&(r, _, _)| r as i32).collect();
            let toks_u: Vec<u32> = chunk.iter().map(|&(_, t, _)| t).collect();
            let cnts_i: Vec<i32> = chunk.iter().map(|&(_, _, c)| c as i32).collect();
            k.htod_async(&rows_i, dp(&ws.d_pen_rows))?;
            k.htod_async(&toks_u, dp(&ws.d_pen_toks))?;
            k.htod_async(&cnts_i, dp(&ws.d_pen_cnts))?;
            k.launch(
                "flint_apply_penalties_sparse",
                ((nnz as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(dp(&ws.d_pen_rows))
                    .v(dp(&ws.d_pen_toks))
                    .v(dp(&ws.d_pen_cnts))
                    .v(dp(&ws.d_pen_rep))
                    .v(dp(&ws.d_pen_freq))
                    .v(dp(&ws.d_pen_pres))
                    .v(nnz as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32),
            )?;
        }
        Ok(())
    }

    /// Apply `<think>`-aware JSON-schema bitset masks onto `ws.logits[0..rows, 0..vn]`.
    pub fn apply_schema_mask(&self, ws: &mut Work, rows: usize, words: &[u32], nw: usize, flags: &[i32]) -> Result<()> {
        if rows == 0 || words.is_empty() || self.rank.vn == 0 {
            return Ok(());
        }
        ensure!(words.len() <= ws.schema_cap_words && flags.len() >= rows, "flint schema mask overflow");
        let k = FlintKernels::global(&self.dev)?;
        k.htod_async(words, dp(&ws.d_schema_words))?;
        k.htod_async(&flags[..rows], dp(&ws.d_schema_flags))?;
        k.launch(
            "flint_apply_schema_mask",
            ((self.rank.vn as u32).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ws.logits))
                .v(dp(&ws.d_schema_words))
                .v(dp(&ws.d_schema_flags))
                .v(rows as i32)
                .v(self.rank.v0 as i32)
                .v(self.rank.vn as i32)
                .v(nw as i32),
        )
    }

    /// Build exact sorted `(logit, global_id)` candidates for each row `r in 0..m` from `ws.logits[0..m, 0..vn]`.
    ///   - Fast GPU `flint_extract_row_top64` path when `k_req <= 64` (transfers only `M * 64 * 8 B`!).
    ///   - Exact full-vocab path when `k_req == 0 || k_req > 64` (zero `top_k` clamping!).
    fn extract_row_candidates(
        &self,
        ws: &Work,
        m: usize,
        temps: &[f32],
        top_ks: &[usize],
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        let k = FlintKernels::global(&self.dev)?;
        let any_unbounded = (0..m).any(|r| temps[r] > 1e-5 && (top_ks[r] == 0 || top_ks[r] > 64));

        if !any_unbounded {
            let max_k = (0..m)
                .map(|r| if temps[r] <= 1e-5 || top_ks[r] <= 1 { 1 } else { top_ks[r] })
                .max()
                .unwrap_or(1)
                .clamp(1, 64);

            if self.rank.vn > 0 {
                k.launch(
                    "flint_extract_row_top64",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.logits))
                        .v(0u64)
                        .v(dp(&ws.d_top_vals))
                        .v(dp(&ws.d_top_ids))
                        .v(0u64)
                        .v(m as i32)
                        .v(self.rank.v0 as i32)
                        .v(self.rank.vn as i32)
                        .v(max_k as i32),
                )?;
            }
            k.sync()?;
            let mut h_vals = vec![-3.4028235e38f32; m * 64];
            let mut h_ids = vec![0i32; m * 64];
            if self.rank.vn > 0 {
                k.dtoh_into(dp(&ws.d_top_vals), &mut h_vals)?;
                k.dtoh_into(dp(&ws.d_top_ids), &mut h_ids)?;
            }

            if let Some(tp) = &self.tp {
                // Pack `(val, f32::from_bits(id as u32))` for `max_k` entries per row and all-gather across ranks!
                let mut my_pack = Vec::with_capacity(m * max_k * 2);
                for r in 0..m {
                    for j in 0..max_k {
                        my_pack.push(h_vals[r * 64 + j]);
                        my_pack.push(f32::from_bits(h_ids[r * 64 + j] as u32));
                    }
                }
                let gathered = tp.x.all_gather_f32_host(&self.dev, &my_pack)?;
                let stride = m * max_k * 2;
                let mut out = Vec::with_capacity(m);
                for r in 0..m {
                    let kr = if temps[r] <= 1e-5 || top_ks[r] <= 1 { 1 } else { top_ks[r] };
                    let mut cands = Vec::with_capacity(self.rank.world * max_k);
                    for rk in 0..self.rank.world {
                        let base = rk * stride + r * max_k * 2;
                        for j in 0..max_k {
                            let val = gathered[base + 2 * j];
                            let id = gathered[base + 2 * j + 1].to_bits();
                            if id < self.cfg.vocab_size as u32 {
                                cands.push((val, id));
                            }
                        }
                    }
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
                    cands.truncate(kr);
                    out.push(cands);
                }
                return Ok(out);
            }

            let mut out = Vec::with_capacity(m);
            for r in 0..m {
                let kr = if temps[r] <= 1e-5 || top_ks[r] <= 1 { 1 } else { top_ks[r] };
                let mut cands = Vec::with_capacity(kr);
                for j in 0..kr {
                    cands.push((h_vals[r * 64 + j], h_ids[r * 64 + j] as u32));
                }
                out.push(cands);
            }
            return Ok(out);
        }

        // Exact full-vocabulary path (`top_k == 0 || top_k > 64` at `temperature > 0`):
        k.sync()?;
        let vn = self.rank.vn;
        let mut local_logits = vec![0.0f32; m * vn];
        if vn > 0 {
            k.dtoh_into(dp(&ws.logits), &mut local_logits)?;
        }
        let full_logits: Vec<f32> = if let Some(tp) = &self.tp {
            let max_vn = self.cfg.vocab_size.div_ceil(self.rank.world).div_ceil(128) * 128;
            let mut padded = vec![-3.4028235e38f32; m * max_vn];
            for r in 0..m {
                padded[r * max_vn..r * max_vn + vn].copy_from_slice(&local_logits[r * vn..(r + 1) * vn]);
            }
            let gathered = tp.x.all_gather_f32_host(&self.dev, &padded)?;
            let v_tot = self.cfg.vocab_size;
            let mut full = vec![-3.4028235e38f32; m * v_tot];
            for rk in 0..self.rank.world {
                let (rv0, rvn) = crate::flint::tp::shard::vocab_range(v_tot, self.rank.world, rk);
                let g_base = rk * m * max_vn;
                for r in 0..m {
                    full[r * v_tot + rv0..r * v_tot + rv0 + rvn]
                        .copy_from_slice(&gathered[g_base + r * max_vn..g_base + r * max_vn + rvn]);
                }
            }
            full
        } else {
            local_logits
        };

        let v_tot = self.cfg.vocab_size;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let row = &full_logits[r * v_tot..(r + 1) * v_tot];
            let kr = if temps[r] <= 1e-5 || top_ks[r] == 1 {
                1
            } else if top_ks[r] == 0 {
                v_tot
            } else {
                top_ks[r].min(v_tot)
            };
            let mut idxs: Vec<u32> = (0..v_tot as u32).collect();
            if kr < v_tot {
                idxs.select_nth_unstable_by(kr, |&a, &b| {
                    row[b as usize]
                        .partial_cmp(&row[a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
            }
            let mut cands: Vec<(f32, u32)> = idxs[..kr].iter().map(|&i| (row[i as usize], i)).collect();
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
            out.push(cands);
        }
        Ok(out)
    }

    pub fn extract_top16_for_df2(&self, ws: &Work, m: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let temps = vec![1.0f32; m];
        let top_ks = vec![16usize; m];
        self.extract_row_candidates(ws, m, &temps, &top_ks)
    }

    pub fn sample_last_row(
        &self,
        ws: &Work,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<u32> {
        let cands = self.extract_row_candidates(ws, 1, &[temperature], &[top_k])?;
        let probs = build_nucleus_probs(&cands[0], temperature, min_p, top_p);
        if temperature <= 1e-5 || probs.len() <= 1 {
            return Ok(probs[0].0);
        }
        let u = uniform01(seed, pos0, 0);
        Ok(draw_categorical(&probs, u))
    }

    pub fn sample_last_row_peer(
        &self,
        ws: &Work,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<u32> {
        self.sample_last_row(ws, temperature, top_p, min_p, top_k, seed, pos0)
    }

    /// Multi-lane continuous-batching decode step across `lids` (`B <= MAX_VERIFY`), CUDA-Graphed across
    /// BOTH `temperature == 0` AND `temperature > 0`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lids: &[usize],
        ids: &[u32],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<Vec<u32>> {
        let b = lids.len();
        ensure!(b > 0 && b <= MAX_VERIFY && ids.len() == b, "flint forward_lanes_batched invalid B={b}");
        let row_pos: Vec<i32> = lids.iter().map(|&lid| lanes[lid].pos as i32).collect();
        let row_lane: Vec<i32> = lids.iter().map(|&lid| lanes[lid].lane_id as i32).collect();
        let slab = Arc::clone(&lanes[lids[0]].slab);

        self.run_forward(ws, &slab, ids, &row_pos, &row_lane, None, b)?;
        let d = self.cfg.hidden_size;
        let k = FlintKernels::global(&self.dev)?;
        for (r, &lid) in lids.iter().enumerate() {
            k.dtod_async(dp(&lanes[lid].last_hidden), dp(&ws.h) + ((r * d * 2) as u64), d * 2)?;
            lanes[lid].pos += 1;
        }
        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        if let Some((words, nw, flags)) = schema_mask {
            self.apply_schema_mask(ws, b, words, nw, flags)?;
        }

        let cands = self.extract_row_candidates(ws, b, temps, top_ks)?;
        let mut toks = Vec::with_capacity(b);
        for r in 0..b {
            let probs = build_nucleus_probs(&cands[r], temps[r], min_ps[r], top_ps[r]);
            let tok = if temps[r] <= 1e-5 || probs.len() <= 1 {
                probs[0].0
            } else {
                draw_categorical(&probs, uniform01(seeds[r], lanes[lids[r]].pos, 0))
            };
            toks.push(tok);
        }
        Ok(toks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched_peer(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lids: &[usize],
        ids: &[u32],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<Vec<u32>> {
        self.forward_lanes_batched(ws, lanes, lids, ids, temps, top_ps, min_ps, top_ks, seeds, pen, schema_mask)
    }

    /// Speculative `VerifyAndCommit` (`M = 2..=16`, CUDA-Graphed!) with **exact lossless Real-Q / Deterministic
    /// Leviathan rejection sampling at `temperature >= 0`**, incremental per-row OpenAI penalties, and `<think>`-aware JSON schema masks!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32], // [anchor, d_0, ..., d_{K-1}]
        q_cands: Option<&[Vec<(u32, f32)>]>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<VerifyOut> {
        let m = ids.len();
        ensure!(m >= 2 && m <= MAX_VERIFY, "flint verify_and_commit m={m} out of 2..={MAX_VERIFY}");
        let drafts = &ids[1..];
        let k_drafts = drafts.len();
        lane.pos = p0;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        let captured_graph = self.run_forward(ws, &lane.slab, ids, &row_pos, &row_lane, Some(lane.lane_id), m)?;

        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        if let Some((words, nw, flags)) = schema_mask {
            self.apply_schema_mask(ws, m, words, nw, flags)?;
        }

        let temps = vec![temperature; m];
        let top_ks = vec![top_k; m];
        let cands = self.extract_row_candidates(ws, m, &temps, &top_ks)?;

        let eos = &self.cfg.eos_token_ids;
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut bonus = ids[0];
        let mut hit_stop = false;

        for r in 0..m {
            let probs = build_nucleus_probs(&cands[r], temperature, min_p, top_p);
            if r < k_drafts {
                let d_tok = drafts[r];
                let row_q = q_cands.and_then(|qc| qc.get(r).map(Vec::as_slice));
                let (ok, chosen) = if temperature <= 1e-5 || probs.len() <= 1 {
                    let g = probs[0].0;
                    (g == d_tok, g)
                } else {
                    let u_acc = uniform01(seed, pos0 + r, 0);
                    let u_res = uniform01(seed, pos0 + r, 1);
                    leviathan_verify_rq(&probs, d_tok, row_q, u_acc, u_res)
                };
                if ok {
                    accepted += 1;
                    emitted.push(d_tok);
                    bonus = d_tok;
                    if eos.contains(&d_tok) || emitted.len() >= rem_new {
                        hit_stop = true;
                        break;
                    }
                } else {
                    bonus = chosen;
                    emitted.push(chosen);
                    if eos.contains(&chosen) || emitted.len() >= rem_new {
                        hit_stop = true;
                    }
                    break;
                }
            } else {
                // All `k_drafts` accepted -> draw bonus token from `p_K(v)`!
                let chosen = if temperature <= 1e-5 || probs.len() <= 1 {
                    probs[0].0
                } else {
                    draw_categorical(&probs, uniform01(seed, pos0 + r, 0))
                };
                bonus = chosen;
                emitted.push(chosen);
                if eos.contains(&chosen) || emitted.len() >= rem_new {
                    hit_stop = true;
                }
            }
        }

        // Zero-replay KV rollback: `p0 ..= p0 + accepted` were already written to exact KV slots!
        // Save row `accepted` of `ws.h` into `lane.last_hidden` and advance `lane.pos = p0 + accepted + 1`
        // (unless `hit_stop` terminated early inside `accepted`, in which case `p0 + emitted.len()`).
        let kept_rows = if hit_stop { emitted.len().min(m) } else { (accepted + 1).min(m) };
        let d = self.cfg.hidden_size;
        let k = FlintKernels::global(&self.dev)?;
        k.dtod_async(
            dp(&lane.last_hidden),
            dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64),
            d * 2,
        )?;
        lane.pos = p0 + kept_rows;

        Ok(VerifyOut {
            drafted: k_drafts,
            accepted,
            bonus,
            emitted,
            hit_stop,
            captured_graph,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit_peer(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        q_cands: Option<&[Vec<(u32, f32)>]>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<VerifyOut> {
        self.verify_and_commit(ws, lane, p0, ids, q_cands, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen, schema_mask)
    }

    /// Copy-Span Tier 2 (`COPYPF`, up to `MAX_COPYPF = 256` tokens) wide prefill-verify + zero-replay commit,
    /// supporting exact Leviathan `T >= 0` rejection sampling and incremental penalties!
    #[allow(clippy::too_many_arguments)]
    pub fn copypf_verify_and_commit(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
    ) -> Result<VerifyOut> {
        let m = ids.len();
        ensure!(m >= 2 && m <= MAX_COPYPF, "flint copypf m={m} out of 2..={MAX_COPYPF}");
        let drafts = &ids[1..];
        let k_drafts = drafts.len();
        lane.pos = p0;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        self.run_forward(ws, &lane.slab, ids, &row_pos, &row_lane, Some(lane.lane_id), m)?;

        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }

        let temps = vec![temperature; m];
        let top_ks = vec![top_k; m];
        let cands = self.extract_row_candidates(ws, m, &temps, &top_ks)?;

        let eos = &self.cfg.eos_token_ids;
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut bonus = ids[0];
        let mut hit_stop = false;

        for r in 0..m {
            let probs = build_nucleus_probs(&cands[r], temperature, min_p, top_p);
            if r < k_drafts {
                let d_tok = drafts[r];
                let (ok, chosen) = if temperature <= 1e-5 || probs.len() <= 1 {
                    let g = probs[0].0;
                    (g == d_tok, g)
                } else {
                    let u_acc = uniform01(seed, pos0 + r, 0);
                    let u_res = uniform01(seed, pos0 + r, 1);
                    leviathan_verify_one(&probs, d_tok, u_acc, u_res)
                };
                if ok {
                    accepted += 1;
                    emitted.push(d_tok);
                    bonus = d_tok;
                    if eos.contains(&d_tok) || emitted.len() >= rem_new {
                        hit_stop = true;
                        break;
                    }
                } else {
                    bonus = chosen;
                    emitted.push(chosen);
                    if eos.contains(&chosen) || emitted.len() >= rem_new {
                        hit_stop = true;
                    }
                    break;
                }
            } else {
                let chosen = if temperature <= 1e-5 || probs.len() <= 1 {
                    probs[0].0
                } else {
                    draw_categorical(&probs, uniform01(seed, pos0 + r, 0))
                };
                bonus = chosen;
                emitted.push(chosen);
                if eos.contains(&chosen) || emitted.len() >= rem_new {
                    hit_stop = true;
                }
            }
        }

        let kept_rows = if hit_stop { emitted.len().min(m) } else { (accepted + 1).min(m) };
        let d = self.cfg.hidden_size;
        let k = FlintKernels::global(&self.dev)?;
        k.dtod_async(
            dp(&lane.last_hidden),
            dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64),
            d * 2,
        )?;
        lane.pos = p0 + kept_rows;

        Ok(VerifyOut {
            drafted: k_drafts,
            accepted,
            bonus,
            emitted,
            hit_stop,
            captured_graph: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copypf_verify_and_commit_peer(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
    ) -> Result<VerifyOut> {
        self.copypf_verify_and_commit(ws, lane, p0, ids, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen)
    }

    /// Read full `[vn]` logits (or gathered `[vocab_size]` on TP>1) for probes (`--probe-flint-pack`, `--probe-flint-binv`).
    pub fn read_last_logits_host(&self, ws: &Work) -> Result<Vec<f32>> {
        let k = FlintKernels::global(&self.dev)?;
        k.sync()?;
        let mut loc = vec![0.0f32; self.rank.vn];
        if self.rank.vn > 0 {
            k.dtoh_into(dp(&ws.logits), &mut loc)?;
        }
        Ok(loc)
    }

    /// Read final hidden states `[m, hidden_size]` as `f32` for `--probe-flint-pack` / `--probe-flint-binv`.
    pub fn read_hidden_f32(&self, ws: &Work, m: usize) -> Result<Vec<Vec<f32>>> {
        let k = FlintKernels::global(&self.dev)?;
        k.sync()?;
        let d = self.cfg.hidden_size;
        let mut raw = vec![0u16; m * d];
        k.dtoh_into(dp(&ws.h), &mut raw)?;
        Ok((0..m)
            .map(|r| {
                raw[r * d..(r + 1) * d]
                    .iter()
                    .map(|&u| half::bf16::from_bits(u).to_f32())
                    .collect()
            })
            .collect())
    }

    /// Read captured DFlash2 trunk tap hiddens `[m, n_taps * hidden_size]` as `f32` (for `--probe-flint-dflash2`).
    pub fn read_taps_f32(&self, ws: &Work, m: usize) -> Result<Vec<f32>> {
        ensure!(!self.tap_layers.is_empty(), "read_taps_f32: tap_layers empty");
        let k = FlintKernels::global(&self.dev)?;
        k.sync()?;
        let n = m * self.tap_layers.len() * self.cfg.hidden_size;
        let mut raw = vec![0u16; n];
        k.dtoh_into(dp(&ws.df2_taps), &mut raw)?;
        Ok(raw.into_iter().map(|u| half::bf16::from_bits(u).to_f32()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leviathan_rejection_sampling_matches_target_distribution_exactly() {
        // Target p = {10: 0.20, 20: 0.50, 30: 0.30}, draft d_r = 10 (low-prob draft: accepted 20% of time!)
        let probs = vec![(20u32, 0.50f32), (30u32, 0.30f32), (10u32, 0.20f32)];
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let n = 100_000usize;
        for step in 0..n {
            let u_acc = uniform01(42, step, 0);
            let u_res = uniform01(42, step, 1);
            let (_ok, tok) = leviathan_verify_one(&probs, 10, u_acc, u_res);
            *counts.entry(tok).or_default() += 1;
        }
        let f10 = counts[&10] as f64 / (n as f64);
        let f20 = counts[&20] as f64 / (n as f64);
        let f30 = counts[&30] as f64 / (n as f64);
        assert!((f10 - 0.20).abs() < 0.008, "f10={f10}");
        assert!((f20 - 0.50).abs() < 0.008, "f20={f20}");
        assert!((f30 - 0.30).abs() < 0.008, "f30={f30}");
    }

    #[test]
    fn real_q_leviathan_rejection_sampling_matches_target_distribution_and_tvd_accept() {
        // Target p = {10: 0.45, 20: 0.30, 30: 0.15, 40: 0.10} (nucleus-filtered)
        // Drafter q = {10: 0.35, 20: 0.40, 30: 0.15, 99: 0.10} (note token 99 is outside target nucleus!)
        // Exact TVD overlap = min(0.45,0.35) + min(0.30,0.40) + min(0.15,0.15) + min(0.10,0.0) + min(0.0,0.10) = 0.80!
        let probs = vec![(10u32, 0.45f32), (20u32, 0.30f32), (30u32, 0.15f32), (40u32, 0.10f32)];
        let q_cands = vec![(20u32, 0.40f32), (10u32, 0.35f32), (30u32, 0.15f32), (99u32, 0.10f32)];
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut accepted = 0usize;
        let n = 200_000usize;
        for step in 0..n {
            let u_draft = uniform01(777, step, 2);
            let d_tok = draw_categorical(&q_cands, u_draft);
            let u_acc = uniform01(777, step, 0);
            let u_res = uniform01(777, step, 1);
            let (ok, tok) = leviathan_verify_rq(&probs, d_tok, Some(&q_cands), u_acc, u_res);
            if ok {
                accepted += 1;
            }
            *counts.entry(tok).or_default() += 1;
        }
        let acc_rate = accepted as f64 / (n as f64);
        assert!((acc_rate - 0.80).abs() < 0.008, "acc_rate={acc_rate} != 0.80");
        assert_eq!(counts.get(&99).copied().unwrap_or(0), 0, "out-of-nucleus token 99 must have 0 probability!");
        for &(id, p_exp) in &probs {
            let f = counts.get(&id).copied().unwrap_or(0) as f64 / (n as f64);
            assert!((f - p_exp as f64).abs() < 0.006, "token {id}: got {f} vs expected {p_exp}");
        }
    }
}
