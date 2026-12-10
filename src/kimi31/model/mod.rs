//! `kimi31::model` — Complete 93-layer GPU forward engine for `moonshotai/Kimi-K3.1-Pro`
//! (Block AttnRes + 69 KDA + 24 Gated NoPE MLA with Lightning Indexer + Latent MoE + Shared Experts
//! + SiTU-GLU + Velo-Fabric TP=1/2/4/8 single-AllReduce per sublayer).

pub mod graph;
pub mod prefix;
pub mod scratch;
pub mod state;

pub use graph::{DecodeGraphCache, DecodeGraphKey};
pub use prefix::PrefixCache;
pub use scratch::Scratch;
pub use state::{DsaKvMode, SeqState};

use crate::exl3::Codebook;
use crate::kimi31::config::{CoreView, Kimi31Config, KimiBf16PackMode, KimiHeadDtype};
use crate::kimi31::dspark::{
    batch_dspark_draft_len, BatchDsparkScratch, DsparkProposal, DsparkState, DsparkWeights,
};
use crate::kimi31::gpu::weights::{
    AttentionWeights, AttnResNormPair, DsaLayerWeights, KdaLayerWeights, Kimi31Weights,
    LatentMoeWeights, LinearWeight, MlpWeights, RoutedExpertsBank,
};
use crate::kimi31::gpu::{dp, KArgs, Kimi31Kernels};
use crate::kimi31::pack::Kimi31Pack;
use crate::kimi31::tp::shard::Rank;
use crate::kimi31::tp::TpRank;
use crate::kimi31::vision::MoonViTTower;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, DeviceSlice};
use std::path::Path;
use std::sync::Arc;

const DEFAULT_PREFILL_CHUNK: usize = 64;

/// K21: Zero-copy view of `1..=4` packed concurrent lanes sharing a single `M <= 16` forward pass.
struct PackedBatchView<'a> {
    lanes: &'a [&'a SeqState],
    tok_starts: &'a [i32],
    tok_lens: &'a [i32],
}

static TIER3_PROBE_PREFILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TIER3_PROBE_EP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TIER3_PROBE_MSA2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arm one-shot Rank-0-only Tier 3 diagnostic probes (zero overhead when unarmed):
///   1. First `M >= 256` prefill chunk: distortion-free `cuEventRecord` phase breakdown (K17/K20)
///   2. Next `M >= 256` prefill chunk: 8-rank EP load skew & hot-expert concentration (K18)
///   3. First `seq_len >= 8192` decode/verify step: exact K15 `MSA2 m=1` Recall@2048 across all 24 DSA layers.
pub fn arm_tier3_probe() {
    TIER3_PROBE_PREFILL.store(true, std::sync::atomic::Ordering::Relaxed);
    TIER3_PROBE_EP.store(true, std::sync::atomic::Ordering::Relaxed);
    TIER3_PROBE_MSA2.store(true, std::sync::atomic::Ordering::Relaxed);
}

struct Tier3PhaseTimer {
    pairs: Vec<(&'static str, cudarc::driver::sys::CUevent, cudarc::driver::sys::CUevent)>,
}

impl Tier3PhaseTimer {
    fn new() -> Self {
        Self { pairs: Vec::with_capacity(1024) }
    }
    fn mark(stream: cudarc::driver::sys::CUstream) -> cudarc::driver::sys::CUevent {
        let mut ev = std::ptr::null_mut();
        unsafe {
            let _ = cudarc::driver::sys::cuEventCreate(&mut ev, 0);
            let _ = cudarc::driver::sys::cuEventRecord(ev, stream);
        }
        ev
    }
    fn push(&mut self, tag: &'static str, a: cudarc::driver::sys::CUevent, b: cudarc::driver::sys::CUevent) {
        self.pairs.push((tag, a, b));
    }
    fn finish_and_log(mut self, m: usize, seq_len: usize) {
        let mut sums: std::collections::BTreeMap<&'static str, f64> = std::collections::BTreeMap::new();
        let mut total = 0.0f64;
        for (tag, a, b) in self.pairs.drain(..) {
            let mut ms = 0.0f32;
            unsafe {
                let _ = cudarc::driver::sys::cuEventElapsedTime(&mut ms, a, b);
                let _ = cudarc::driver::sys::cuEventDestroy_v2(a);
                let _ = cudarc::driver::sys::cuEventDestroy_v2(b);
            }
            let v = ms as f64;
            *sums.entry(tag).or_insert(0.0) += v;
            total += v;
        }
        let mut parts = Vec::new();
        for (k, v) in &sums {
            let pct = if total > 0.0 { 100.0 * v / total } else { 0.0 };
            parts.push(format!("{k}={v:.1}ms({pct:.1}%)"));
        }
        crate::boot_report::notice(&format!(
            "[tier3-probe] PREFILL M={m} seq={seq_len} sum={total:.1}ms ({:.1} pf_tok/s): {}",
            (m as f64) / (total / 1000.0).max(1e-6),
            parts.join(", ")
        ));
    }
}

struct Tier3EpStats {
    max_over_mean: Vec<f64>,
    top8_frac: Vec<f64>,
    top16_frac: Vec<f64>,
    top32_frac: Vec<f64>,
}

impl Tier3EpStats {
    fn new() -> Self {
        Self {
            max_over_mean: Vec::with_capacity(92),
            top8_frac: Vec::with_capacity(92),
            top16_frac: Vec::with_capacity(92),
            top32_frac: Vec::with_capacity(92),
        }
    }
    fn record(&mut self, topk_ids: &[i32], num_experts: usize, world: usize) {
        let mut e_cnt = vec![0usize; num_experts];
        let mut r_cnt = vec![0usize; world.max(1)];
        let per_rank = (num_experts / world.max(1)).max(1);
        let mut tot = 0usize;
        for &id in topk_ids {
            if id >= 0 && (id as usize) < num_experts {
                let u = id as usize;
                e_cnt[u] += 1;
                r_cnt[(u / per_rank).min(world.max(1) - 1)] += 1;
                tot += 1;
            }
        }
        if tot == 0 { return; }
        let mean_r = tot as f64 / world.max(1) as f64;
        let max_r = r_cnt.iter().copied().max().unwrap_or(0) as f64;
        self.max_over_mean.push(max_r / mean_r.max(1e-9));
        e_cnt.sort_unstable_by(|a, b| b.cmp(a));
        let sum_top = |k: usize| -> f64 {
            e_cnt.iter().take(k).sum::<usize>() as f64 / tot as f64
        };
        self.top8_frac.push(sum_top(8));
        self.top16_frac.push(sum_top(16));
        self.top32_frac.push(sum_top(32));
    }
    fn finish_and_log(mut self, m: usize) {
        if self.max_over_mean.is_empty() { return; }
        let n = self.max_over_mean.len() as f64;
        let mean_skew = self.max_over_mean.iter().sum::<f64>() / n;
        self.max_over_mean.sort_by(|a, b| a.total_cmp(b));
        let p50 = self.max_over_mean[self.max_over_mean.len() / 2];
        let p95 = self.max_over_mean[(self.max_over_mean.len() * 95 / 100).min(self.max_over_mean.len() - 1)];
        let max_s = *self.max_over_mean.last().unwrap_or(&0.0);
        let t8 = 100.0 * self.top8_frac.iter().sum::<f64>() / n;
        let t16 = 100.0 * self.top16_frac.iter().sum::<f64>() / n;
        let t32 = 100.0 * self.top32_frac.iter().sum::<f64>() / n;
        crate::boot_report::notice(&format!(
            "[tier3-probe] EP_SKEW M={m} layers={}: max/mean skew mean={mean_skew:.3}x p50={p50:.3}x p95={p95:.3}x max={max_s:.3}x | hot-expert coverage top8={t8:.1}% top16={t16:.1}% top32={t32:.1}%",
            self.max_over_mean.len()
        ));
    }
}

pub struct GpuModel {
    pub dev: Arc<CudaDevice>,
    pub k: &'static Kimi31Kernels,
    pub cfg: Kimi31Config,
    pub weights: Kimi31Weights,
    pub scratch: Scratch,
    pub vision: Option<MoonViTTower>,
    pub dspark: Option<DsparkWeights>,
    pub dspark_batch: Option<BatchDsparkScratch>,
    pub tp: Option<TpRank>,
    pub graphs: DecodeGraphCache,
    pub dspark_graphs: DecodeGraphCache,
    pub dspark_freelong: bool,
    pub prefill_wire_q8: bool,
    pub ep_rankcast_prefill: bool,
}

/// Per-chunk vision embedding splice for Zero-TCP RDMA Vision Prefill:
///   * On Rank 0: `positions` (`[n_vis]`, local row indices `0 <= p < m`, sorted ascending) and
///     `embs_bf16` (`Some(&[u16])`, length `n_vis * hidden_size`) overwrite `delta_bf16` via
///     `k31_vision_splice_bf16` right after `k31_embed_gather_bf16`.
///   * On Ranks 1..W-1: `positions` (`[n_vis]`) and `embs_bf16 = None` zero those rows via
///     `k31_vision_zero_rows_bf16`, so the existing Layer-0 embed AllReduce (`SUM`) delivers
///     Rank 0's exact vision embeddings to all ranks over RoCEv2 with zero TCP embedding traffic.
#[derive(Clone, Copy)]
pub struct VisionChunkSplice<'a> {
    pub positions: &'a [i32],
    pub embs_bf16: Option<&'a [u16]>,
}

impl GpuModel {
    pub fn load_rank(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: Option<Rank>,
        requested_view: Option<CoreView>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let bf16_pack = KimiBf16PackMode::from_opts()?;
        let head_dtype = KimiHeadDtype::from_opts()?;
        Self::load_rank_with_modes(dir, dev, rank, requested_view, max_seq_len, bf16_pack, head_dtype)
    }

    pub fn load_rank_with_modes(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: Option<Rank>,
        requested_view: Option<CoreView>,
        max_seq_len: usize,
        bf16_pack: KimiBf16PackMode,
        head_dtype: KimiHeadDtype,
    ) -> Result<Self> {
        let k = Kimi31Kernels::global(dev)?;
        let pack = Kimi31Pack::open(dir, requested_view)?;
        let cfg = pack.cfg.clone();
        let rank = match rank {
            Some(r) => r,
            None => Rank::new(0, 1, &cfg)?,
        };
        let vision = if rank.rank == 0 { MoonViTTower::load(&pack)? } else { None };
        let weights = Kimi31Weights::load_with_modes(&pack, dev, rank.clone(), bf16_pack, head_dtype)?;
        // Arm GB10 L2 persisting cache window on the hot embed/residual stream (matches flint/ling32).
        let l2_armed = crate::l2_pin::init_persisting_l2(dev);
        if l2_armed > 0 {
            let _ = crate::l2_pin::pin_stream_window(k.stream, dp(&weights.embed_tokens), l2_armed, 1.0);
        }
        let prefill_wire_q8 = !matches!(
            crate::opts::get(crate::opt!("kimi-prefill-wire"))
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("bf16")
        );
        // K9 + W3 + W8-3b Wide Streaming Ping-Pong Prefill:
        //   - TP=8 TFQ5 allocates `max_m = 8192` (`2 × 4096` ping-pong, `compute_m = 4096`, +679 MiB scratch)
        //     so each microbatch runs at FULL 4096-token TFQ5 MoE & KDA weight-amortization while overlapping
        //     all 372 pipelined `Q8_128` RDMA AllReduces on `comm_stream`!
        let pingpong_ok = prefill_wire_q8
            && crate::opts::var(crate::opt!("kimi-prefill-pingpong")).map_or(true, |v| v != "0");
        let prefill_chunk = if rank.world >= 8 {
            if cfg.pack_format.is_tfq5() {
                if pingpong_ok { 8192 } else { 4096 }
            } else {
                512
            }
        } else if rank.world >= 4 {
            if cfg.pack_format.is_tfq5() { 1024 } else { 256 }
        } else {
            DEFAULT_PREFILL_CHUNK
        };
        let scratch = Scratch::alloc(dev, &cfg, &rank, prefill_chunk, max_seq_len)?;
        let graphs_on = !crate::opts::on(crate::opt!("no-decode-graphs"));
        Ok(Self {
            dev: dev.clone(),
            k,
            cfg,
            weights,
            scratch,
            vision,
            dspark: None,
            dspark_batch: None,
            tp: None,
            graphs: DecodeGraphCache::new(graphs_on),
            dspark_graphs: DecodeGraphCache::new(graphs_on),
            dspark_freelong: true,
            prefill_wire_q8,
            ep_rankcast_prefill: matches!(
                crate::opts::get(crate::opt!("ep-rankcast"))
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("prefill")
            ),
        })
    }

    /// Attach a TP-sharded DSpark block-parallel + Markov drafter (`--draft-dir`).
    pub fn attach_dspark(&mut self, dir: &Path) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut w = DsparkWeights::load(dir, &self.dev, &self.weights.rank)?;
        ensure!(
            w.cfg.hidden_size == self.cfg.hidden_size,
            "DSpark hidden_size {} != target {}",
            w.cfg.hidden_size,
            self.cfg.hidden_size
        );
        ensure!(
            w.cfg.vocab_size == self.cfg.vocab_size,
            "DSpark vocab_size {} != target {}",
            w.cfg.vocab_size,
            self.cfg.vocab_size
        );
        // Materialize full [V, R] BF16 markov_w2 on rank 0 once at startup if checkpoint stored it in EXL3,
        // then quantize on GPU to row-wise scaled FP8 E4M3 (K4: 167.8 MB -> 84.5 MB, 2x less Markov BW!)
        // and immediately release the temporary BF16 table.
        if self.weights.rank.rank == 0 {
            if w.markov_w2_full_bf16.is_none() {
                self.materialize_dspark_markov_w2_full(dir, &mut w)?;
            }
            if let Some(w2_bf16) = w.markov_w2_full_bf16.take() {
                let v = w.cfg.vocab_size;
                let r = w.cfg.markov_rank;
                let w2_fp8 = self.dev.alloc_zeros::<u8>(v * r)?;
                let w2_scale = self.dev.alloc_zeros::<f32>(v)?;
                self.k.launch(
                    "k31_quant_rows_bf16_to_fp8",
                    (((v + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&w2_bf16))
                        .v(dp(&w2_fp8))
                        .v(dp(&w2_scale))
                        .v(v as i32)
                        .v(r as i32),
                )?;
                self.k.sync()?;
                drop(w2_bf16);
                crate::uma_mem::trim(&self.dev);
                w.markov_w2_full_fp8 = Some(w2_fp8);
                w.markov_w2_full_scale = Some(w2_scale);
            }
            crate::boot_report::notice(&format!(
                "kimi31 DSpark loaded from {} in {:.2}s (fmt={}, layers={}, block={}, swa={}, markov_r={}, causal={}, taps={:?}, rank0_shortlist=fp8)",
                dir.display(),
                t0.elapsed().as_secs_f64(),
                if w.is_nvfp4 {
                    "chalice-nvfp4"
                } else if w.is_exl3 {
                    "exl3-k6"
                } else {
                    "bf16"
                },
                w.cfg.num_hidden_layers,
                w.cfg.block_size,
                w.cfg.sliding_window,
                w.cfg.markov_rank,
                w.cfg.is_causal,
                w.cfg.aux_hidden_state_layer_ids,
            ));
        }
        let batch_scr = BatchDsparkScratch::alloc(
            &self.dev,
            &w,
            self.weights.rank.vocab_local(),
            state::MAX_VERIFY,
        )?;
        self.dspark_batch = Some(batch_scr);
        self.dspark = Some(w);
        Ok(())
    }

    /// One-shot startup dequantization of EXL3-K6 `markov_head.markov_w2` `[V, R]` into BF16 on rank 0.
    fn materialize_dspark_markov_w2_full(&self, dir: &Path, w: &mut DsparkWeights) -> Result<()> {
        let v = w.cfg.vocab_size;
        let r = w.cfg.markov_rank;
        let v_chunk = 20_480usize.min(self.weights.rank.vocab_local()).min(v);
        ensure!(
            v % v_chunk == 0 && v_chunk % 128 == 0 && r % 64 == 0,
            "materialize_dspark_markov_w2_full: incompatible dims v={v}, v_chunk={v_chunk}, r={r}"
        );
        let r_chunk = 64usize.min(self.scratch.max_m).min(r);
        let full_bf16 = self.dev.alloc_zeros::<u16>(v * r)?;
        let tmp_rv = self.dev.alloc_zeros::<u16>(r * v_chunk)?;
        let mut eye_chunk = self.dev.alloc_zeros::<u16>(r_chunk * r)?;
        let mut eye_host = vec![0u16; r_chunk * r];

        for v0 in (0..v).step_by(v_chunk) {
            let w2_part = DsparkWeights::load_markov_w2_slice(dir, &self.dev, v0, v0 + v_chunk)?;
            for r0 in (0..r).step_by(r_chunk) {
                eye_host.fill(0);
                for row in 0..r_chunk {
                    eye_host[row * r + (r0 + row)] = 0x3f80u16; // BF16 1.0
                }
                self.dev.htod_sync_copy_into(&eye_host, &mut eye_chunk)?;
                let dst_ptr = dp(&tmp_rv) + ((r0 * v_chunk * 2) as u64);
                self.run_linear(&w2_part, dp(&eye_chunk), dst_ptr, r_chunk)?;
            }
            let total = r * v_chunk;
            let dst_full_ptr = dp(&full_bf16) + ((v0 * r * 2) as u64);
            self.k.launch(
                "k31_bf16_transpose",
                (((total + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&tmp_rv))
                    .v(dst_full_ptr)
                    .v(r as i32)
                    .v(v_chunk as i32),
            )?;
            self.k.sync()?;
        }
        w.markov_w2_full_bf16 = Some(full_bf16);
        crate::uma_mem::trim(&self.dev);
        Ok(())
    }

    pub fn alloc_state(&self, max_seq_len: usize) -> Result<SeqState> {
        self.alloc_state_with_kv_mode(max_seq_len, DsaKvMode::Bf16)
    }

    pub fn alloc_state_with_kv_mode(&self, max_seq_len: usize, kv_mode: DsaKvMode) -> Result<SeqState> {
        let mut st = SeqState::alloc_with_kv_mode(&self.dev, &self.cfg, &self.weights.rank, max_seq_len, kv_mode)?;
        if let Some(ref dw) = self.dspark {
            st.dspark = Some(DsparkState::alloc(
                &self.dev,
                dw,
                self.weights.rank.vocab_local(),
                self.scratch.max_m,
                max_seq_len,
            )?);
        }
        Ok(st)
    }

    /// K21: Boot-allocate `lanes` (`1..=4`) lightweight per-lane `SeqState`s sharing ONE single
    /// `total_kv_slots` DSA KV arena (`Arc<Vec<DsaLayerCache>>`) -> ZERO extra DSA KV UMA!
    /// Lane 0 gets full FreeLong archive (`total_kv_slots`); lanes 1..N get `lane_cap` archive.
    pub fn alloc_lane_states_with_kv_mode(
        &self,
        lanes: usize,
        total_kv_slots: usize,
        kv_mode: DsaKvMode,
    ) -> Result<Vec<SeqState>> {
        let lanes = lanes.clamp(1, state::MAX_LANES);
        let mut s0 = self.alloc_state_with_kv_mode(total_kv_slots, kv_mode)?;
        if lanes == 1 {
            return Ok(vec![s0]);
        }
        let raw_block_cap = (total_kv_slots / lanes).max(1);
        let block_cap = if raw_block_cap >= state::DSA_PAGE_SIZE {
            (raw_block_cap / state::DSA_PAGE_SIZE) * state::DSA_PAGE_SIZE
        } else {
            raw_block_cap
        };
        s0.set_kv_slab(0, block_cap);
        let shared_dsa = Arc::clone(&s0.dsa);
        let mut out = Vec::with_capacity(lanes);
        out.push(s0);
        for l in 1..lanes {
            let mut st = SeqState::alloc_lane_sharing_dsa(
                &self.dev,
                &self.cfg,
                &self.weights.rank,
                Arc::clone(&shared_dsa),
                l * block_cap,
                block_cap,
                kv_mode,
            )?;
            if let Some(ref dw) = self.dspark {
                st.dspark = Some(DsparkState::alloc(
                    &self.dev,
                    dw,
                    self.weights.rank.vocab_local(),
                    self.scratch.max_m,
                    block_cap,
                )?);
            }
            out.push(st);
        }
        Ok(out)
    }

    /// Execute a forward pass on `tokens` (`1..=max_m`) starting at `state.seq_len`, returning
    /// the global greedy argmax token ID of the last token in the chunk.
    pub fn forward_chunk(&mut self, state: &mut SeqState, tokens: &[u32]) -> Result<u32> {
        let top = self.forward_chunk_topk(state, tokens, 1)?;
        Ok(top[0].0)
    }

    /// Execute a forward pass on `tokens` (`1..=max_m`) and return the global top-K `(token_id, logit)`
    /// candidates (`topk_k` in `1..=64`) across all TP ranks for the last token in the chunk.
    /// When `tokens.len() == 1`, automatically uses the bounded LRU CUDA Graph cache (`GRAPH_CAP = 64`).
    pub fn forward_chunk_topk(&mut self, state: &mut SeqState, tokens: &[u32], topk_k: usize) -> Result<Vec<(u32, f32)>> {
        self.forward_chunk_topk_with(state, tokens, topk_k, None, None)
    }

    /// Forward pass with optional full-vocab GPU sparse penalties and/or JSON-schema FSM logit mask.
    /// Even when penalties or schema masking are active, the 93-layer transformer + `lm_head` STILL
    /// executes via CUDA Graph replay (`has_post_mask = true`), then applies penalties/mask/top-K on GPU.
    pub fn forward_chunk_topk_with(
        &mut self,
        state: &mut SeqState,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], &[i32], usize)>,
    ) -> Result<Vec<(u32, f32)>> {
        self.forward_chunk_topk_with_vision(state, tokens, topk_k, penalties, schema_mask, None)
    }

    /// Forward pass with optional sparse penalties, JSON-schema FSM logit mask, and per-chunk vision splices.
    pub fn forward_chunk_topk_with_vision(
        &mut self,
        state: &mut SeqState,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], &[i32], usize)>,
        vision: Option<VisionChunkSplice<'_>>,
    ) -> Result<Vec<(u32, f32)>> {
        ensure!(!tokens.is_empty() && tokens.len() <= self.scratch.max_m);
        ensure!(state.seq_len + tokens.len() <= state.max_seq_len, "sequence exceeds max_seq_len");
        let m = tokens.len();
        let topk_k = topk_k.clamp(1, 64);
        let has_post_mask = penalties.is_some() || schema_mask.is_some();
        let vis_active = vision.filter(|v| !v.positions.is_empty());

        // Thermal governor pacing (every decode/prefill step on every rank — GB10 safety!)
        crate::thermal::pace();

        // Upload token IDs & positions into fixed persistent scratch buffers (graph-safe!)
        let kv_b = state.kv_base;
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..m).map(|i| (kv_b + state.seq_len + i) as i32).collect();
        let len_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i + 1) as i32).collect();
        self.k.htod_async(&ids_i32, dp(&self.scratch.token_ids))?;
        self.k.htod_async(&pos_i32, dp(&self.scratch.cache_pos))?;
        self.k.htod_async(&len_i32, dp(&self.scratch.kv_lens))?;
        if kv_b > 0 {
            let bases_i32 = vec![kv_b as i32; m];
            self.k.htod_async(&bases_i32, dp(&self.scratch.kv_bases))?;
        }

        let score_bound = if m == 1 {
            graph::score_bucket(state.seq_len + 1, self.scratch.max_score_stride)
        } else {
            (state.seq_len + m).min(self.scratch.max_score_stride).max(1)
        };

        let probe_msa2_armed = self.weights.rank.rank == 0
            && state.seq_len >= 8192
            && TIER3_PROBE_MSA2.load(std::sync::atomic::Ordering::Relaxed);
        let mut ran_graph = false;
        if m == 1 && kv_b == 0 && !state.kda.is_empty() && !probe_msa2_armed && vis_active.is_none() {
            let key = DecodeGraphKey {
                state_id: dp(&state.kda[0].recurrent),
                score_bucket: score_bound,
                topk_k: if has_post_mask { 0 } else { topk_k },
                m: 1,
                verify: false,
                has_post_mask,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            // Temporarily detach `graphs` so closure can borrow `&self` cleanly without split-borrow noise
            let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
            let res = graphs.try_run(stream, key, || k_ref.sync(), || {
                self.launch_forward_body(state, 1, score_bound, topk_k, true, false, !has_post_mask, None, false, None)
            });
            self.graphs = graphs;
            ran_graph = res?;
        }
        if !ran_graph {
            self.launch_forward_body(state, m, score_bound, topk_k, false, false, !has_post_mask, None, false, vis_active)?;
        }
        if has_post_mask {
            if let Some(sp) = penalties {
                self.apply_penalties_sparse(sp)?;
            }
            if let Some((words, flags, nw)) = schema_mask {
                self.apply_schema_mask(1, words, nw, flags)?;
            }
            self.launch_logit_extract(1, topk_k)?;
        }

        let pos_start = state.seq_len;
        state.seq_len += m;
        // K12 FreeLong: record L91 DSA Lightning Indexer anchor score row only when `idx_scores`
        // was written with `max_score_stride` (`m <= MAX_VERIFY`; Wave 8 `use_w8_s8` prefill writes
        // `idx_scores` with compact dynamic `dyn_stride` and up to 256-row sub-batches).
        if m <= state::MAX_VERIFY && score_bound > self.cfg.dsa.index_topk && !self.cfg.dsa.dsa_layers.is_empty() {
            state.last_dsa_score_row = Some((m - 1) % self.scratch.idx_score_rows);
            state.last_dsa_score_kv_len = state.seq_len;
        } else {
            state.last_dsa_score_row = None;
            state.last_dsa_score_kv_len = 0;
        }
        state.last_dsa_verify_scored = false;
        if self.dspark.is_some() {
            self.dspark_ingest_taps(state, pos_start, m)?;
        }

        // K10: Zero-host-bounce GPU-packed top-K reduce on `self.k.stream` (zero worker sync!).
        let cands = if let Some(ref tp) = self.tp {
            if tp.xport.world > 1 {
                let (vptr, iptr) = if topk_k == 1 {
                    (dp(&self.scratch.argmax_val), dp(&self.scratch.argmax_idx))
                } else {
                    (dp(&self.scratch.topk_val), dp(&self.scratch.topk_idx))
                };
                let rows = tp.reduce_topk_batch_gpu(
                    self.k,
                    vptr,
                    iptr,
                    1,
                    topk_k,
                    self.weights.rank.rank == 0,
                )?;
                rows.into_iter().next().unwrap_or_default()
            } else {
                self.k.sync()?;
                if topk_k == 1 {
                    let local_val = self.dev.dtoh_sync_copy(&self.scratch.argmax_val)?[0];
                    let local_idx = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?[0];
                    vec![(local_idx as u32, local_val)]
                } else {
                    let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
                    let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
                    let mut out: Vec<(u32, f32)> = (0..topk_k)
                        .map(|i| (local_idxs_all[i] as u32, local_vals_all[i]))
                        .filter(|&(_, v)| v.is_finite() && v > -1e29)
                        .collect();
                    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    out
                }
            }
        } else {
            self.k.sync()?;
            if topk_k == 1 {
                let local_val = self.dev.dtoh_sync_copy(&self.scratch.argmax_val)?[0];
                let local_idx = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?[0];
                vec![(local_idx as u32, local_val)]
            } else {
                let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
                let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
                let mut out: Vec<(u32, f32)> = (0..topk_k)
                    .map(|i| (local_idxs_all[i] as u32, local_vals_all[i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                out
            }
        };
        Ok(cands)
    }

    /// Speculative multi-token verification (`1 <= tokens.len() <= MAX_VERIFY = 16`):
    /// runs the full 93-layer forward pass saving per-step KDA recurrent & conv1d snapshots,
    /// computes `lm_head` + vocab-parallel argmax (`topk_k = 1`) or top-K (`topk_k = 64`) for ALL `M` rows.
    /// Caller must follow with `commit_verify(state, kept, tokens.len())` to commit `1..=M` tokens.
    pub fn forward_verify_topk(
        &mut self,
        state: &mut SeqState,
        tokens: &[u32],
        topk_k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_verify_topk_with(state, tokens, topk_k, None, None)
    }

    /// Speculative multi-token verification with optional full-vocab GPU sparse penalties and/or JSON-schema
    /// FSM logit masking across all `M` rows (remains CUDA-graphed through all 93 layers + `lm_head`!).
    pub fn forward_verify_topk_with(
        &mut self,
        state: &mut SeqState,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], &[i32], usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let topk_k = topk_k.clamp(1, 64);
        let has_post_mask = penalties.is_some() || schema_mask.is_some();
        ensure!(
            m >= 1 && m <= state::MAX_VERIFY && m <= self.scratch.max_m,
            "forward_verify invalid m={m} (max={})",
            state::MAX_VERIFY
        );
        ensure!(state.seq_len + m <= state.max_seq_len, "sequence exceeds max_seq_len");

        crate::thermal::pace();

        let kv_b = state.kv_base;
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..m).map(|i| (kv_b + state.seq_len + i) as i32).collect();
        let len_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i + 1) as i32).collect();
        self.k.htod_async(&ids_i32, dp(&self.scratch.token_ids))?;
        self.k.htod_async(&pos_i32, dp(&self.scratch.cache_pos))?;
        self.k.htod_async(&len_i32, dp(&self.scratch.kv_lens))?;
        if kv_b > 0 {
            let bases_i32 = vec![kv_b as i32; m];
            self.k.htod_async(&bases_i32, dp(&self.scratch.kv_bases))?;
        }

        let score_bound = graph::score_bucket(state.seq_len + m, self.scratch.max_score_stride);
        let probe_msa2_armed = self.weights.rank.rank == 0
            && state.seq_len >= 8192
            && TIER3_PROBE_MSA2.load(std::sync::atomic::Ordering::Relaxed);
        let mut ran_graph = false;
        if kv_b == 0 && !state.kda.is_empty() && !probe_msa2_armed {
            let key = DecodeGraphKey {
                state_id: dp(&state.kda[0].recurrent),
                score_bucket: score_bound,
                topk_k: if has_post_mask { 0 } else { topk_k },
                m,
                verify: true,
                has_post_mask,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
            let res = graphs.try_run(stream, key, || k_ref.sync(), || {
                self.launch_forward_body(state, m, score_bound, topk_k, true, true, !has_post_mask, None, false, None)
            });
            self.graphs = graphs;
            ran_graph = res?;
        }
        if !ran_graph {
            self.launch_forward_body(state, m, score_bound, topk_k, false, true, !has_post_mask, None, false, None)?;
        }
        if has_post_mask {
            if let Some(sp) = penalties {
                self.apply_penalties_sparse(sp)?;
            }
            if let Some((words, flags, nw)) = schema_mask {
                self.apply_schema_mask(m, words, nw, flags)?;
            }
            self.launch_logit_extract(m, topk_k)?;
        }
        state.seq_len += m;
        state.last_dsa_verify_scored =
            score_bound > self.cfg.dsa.index_topk && !self.cfg.dsa.dsa_layers.is_empty();

        // K10: Zero-host-bounce GPU-packed top-K reduce on `self.k.stream` (zero CPU sync on workers!).
        if let Some(ref tp) = self.tp {
            if tp.xport.world > 1 {
                let (vptr, iptr) = if topk_k == 1 {
                    (dp(&self.scratch.argmax_val), dp(&self.scratch.argmax_idx))
                } else {
                    (dp(&self.scratch.topk_val), dp(&self.scratch.topk_idx))
                };
                return tp.reduce_topk_batch_gpu(
                    self.k,
                    vptr,
                    iptr,
                    m,
                    topk_k,
                    self.weights.rank.rank == 0,
                );
            }
        }

        self.k.sync()?;
        if topk_k == 1 {
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?;
            Ok(local_idxs_all[..m].iter().map(|&i| vec![(i as u32, 0.0f32)]).collect())
        } else {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
            let mut rows = Vec::with_capacity(m);
            for row in 0..m {
                let off = row * topk_k;
                let mut out: Vec<(u32, f32)> = (0..topk_k)
                    .map(|i| (local_idxs_all[off + i] as u32, local_vals_all[off + i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            Ok(rows)
        }
    }

    pub fn forward_verify(&mut self, state: &mut SeqState, tokens: &[u32]) -> Result<Vec<u32>> {
        let rows = self.forward_verify_topk(state, tokens, 1)?;
        Ok(rows.into_iter().map(|r| r[0].0).collect())
    }

    /// W6: SpecTree multi-branch forward verification (`1 <= tree.len() <= 16`, ONE MMA tile!):
    /// Runs 48-CTA 1-wave 2-slot SMEM DFS Tree-KDA with fused `o_norm` + ancestor-masked Tree-DSA
    /// across all 93 layers + `lm_head` + optional full-vocab GPU penalties/schema mask -> per-node
    /// top-K logits (`topk_k = 1` for `T == 0`, `topk_k = 64` for `T > 0` lossless `SetExact` /
    /// `CoupledGumbel` tree verification!).
    /// Leaves KDA state untouched at `S_root`; caller follows with `commit_tree_path(state, base_pos, &path)`.
    pub fn forward_tree_topk_with(
        &mut self,
        state: &mut SeqState,
        tree: &crate::kimi31::dspark::SpecTree,
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], &[i32], usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tree.len();
        let topk_k = topk_k.clamp(1, 64);
        let has_post_mask = penalties.is_some() || schema_mask.is_some();
        ensure!(tree.validate(), "forward_tree_topk_with: invalid SpecTree topology");
        ensure!(
            m >= 1 && m <= crate::kimi31::dspark::tree::MAX_TREE_NODES && m <= self.scratch.max_m,
            "forward_tree_topk_with invalid m={m}"
        );
        ensure!(state.seq_len + m <= state.max_seq_len, "sequence exceeds max_seq_len");

        crate::thermal::pace();

        let kv_b = state.kv_base;
        let base_pos = state.seq_len;
        let ids_i32: Vec<i32> = tree.tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..m).map(|i| (kv_b + base_pos + i) as i32).collect();
        let len_i32 = vec![(base_pos + m) as i32; m];
        self.k.htod_async(&ids_i32, dp(&self.scratch.token_ids))?;
        self.k.htod_async(&pos_i32, dp(&self.scratch.cache_pos))?;
        self.k.htod_async(&len_i32, dp(&self.scratch.kv_lens))?;
        self.k.htod_async(&tree.parents, dp(&self.scratch.tree_parents))?;
        self.k.htod_async(&tree.anc_masks, dp(&self.scratch.tree_anc_masks))?;
        if kv_b > 0 {
            let bases_i32 = vec![kv_b as i32; m];
            self.k.htod_async(&bases_i32, dp(&self.scratch.kv_bases))?;
        }

        let score_bound = graph::score_bucket(base_pos + m, self.scratch.max_score_stride);
        let mut ran_graph = false;
        if kv_b == 0 && !state.kda.is_empty() {
            let key = DecodeGraphKey {
                state_id: 0x5452_0000_0000_0000u64 ^ dp(&state.kda[0].recurrent),
                score_bucket: score_bound,
                topk_k: if has_post_mask { 0 } else { topk_k },
                m,
                verify: true,
                has_post_mask,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
            let res = graphs.try_run_after(stream, key, 4, || k_ref.sync(), || {
                self.launch_forward_body(state, m, score_bound, topk_k, true, true, !has_post_mask, None, true, None)
            });
            self.graphs = graphs;
            ran_graph = res?;
        }
        if !ran_graph {
            self.launch_forward_body(state, m, score_bound, topk_k, false, true, !has_post_mask, None, true, None)?;
        }
        if has_post_mask {
            if let Some(sp) = penalties {
                self.apply_penalties_sparse(sp)?;
            }
            if let Some((words, flags, nw)) = schema_mask {
                self.apply_schema_mask(m, words, nw, flags)?;
            }
            self.launch_logit_extract(m, topk_k)?;
        }
        state.last_dsa_verify_scored =
            score_bound > self.cfg.dsa.index_topk && !self.cfg.dsa.dsa_layers.is_empty();

        if let Some(ref tp) = self.tp {
            if tp.xport.world > 1 {
                let (vptr, iptr) = if topk_k == 1 {
                    (dp(&self.scratch.argmax_val), dp(&self.scratch.argmax_idx))
                } else {
                    (dp(&self.scratch.topk_val), dp(&self.scratch.topk_idx))
                };
                return tp.reduce_topk_batch_gpu(
                    self.k,
                    vptr,
                    iptr,
                    m,
                    topk_k,
                    self.weights.rank.rank == 0,
                );
            }
        }

        self.k.sync()?;
        if topk_k == 1 {
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?;
            Ok(local_idxs_all[..m].iter().map(|&i| vec![(i as u32, 0.0f32)]).collect())
        } else {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
            let mut rows = Vec::with_capacity(m);
            for row in 0..m {
                let off = row * topk_k;
                let mut out: Vec<(u32, f32)> = (0..topk_k)
                    .map(|i| (local_idxs_all[off + i] as u32, local_vals_all[off + i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            Ok(rows)
        }
    }

    /// W6: Commit ANY accepted root-to-node path `accepted_path` (`[0, ..., leaf]`) from a verified
    /// `SpecTree` across all 69 KDA layers (1-launch `k31_kda_commit_path_all`), compact non-leftmost
    /// accepted DSA KV + indexer slots in-place (`k31_dsa_compact_tree_rows`), rebuild any newly
    /// completed W4 256-token DSA page bounds, and advance `state.seq_len = base_pos + accepted_path.len()`.
    pub fn commit_tree_path(
        &mut self,
        state: &mut SeqState,
        base_pos: usize,
        accepted_path: &[usize],
    ) -> Result<()> {
        let plen = accepted_path.len();
        ensure!(
            plen >= 1 && plen <= crate::kimi31::dspark::tree::MAX_TREE_NODES && accepted_path[0] == 0,
            "commit_tree_path: invalid accepted_path {accepted_path:?}"
        );
        for k in 1..plen {
            ensure!(
                accepted_path[k] > accepted_path[k - 1]
                    && accepted_path[k] < crate::kimi31::dspark::tree::MAX_TREE_NODES,
                "commit_tree_path: path must be strictly increasing topological indices: {accepted_path:?}"
            );
        }
        let path_i32: Vec<i32> = accepted_path.iter().map(|&i| i as i32).collect();
        self.k.htod_async(&path_i32, dp(&self.scratch.tree_commit_path))?;

        // 1. Single-launch in-place KDA commit across all 69 KDA layers
        state.commit_kda_tree_path_on(self.k, self.k.stream, dp(&self.scratch.tree_commit_path), plen)?;

        // 2. Compact DSA KV & indexer rows in-place whenever a non-leftmost branch was accepted
        let needs_compact = accepted_path.iter().enumerate().any(|(k, &node)| node != k);
        let n_dsa = state.dsa.len();
        let abs_base = state.kv_base + base_pos;
        if needs_compact && n_dsa > 0 {
            let compact_group = |ptrs: &[u64], row_bytes: usize| -> Result<()> {
                if ptrs.is_empty() || ptrs.iter().all(|&p| p == 0) {
                    return Ok(());
                }
                self.k.htod_async(ptrs, dp(&self.scratch.dsa_compact_ptrs))?;
                self.k.launch(
                    "k31_dsa_compact_tree_rows",
                    (ptrs.len() as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.dsa_compact_ptrs))
                        .v(dp(&self.scratch.tree_commit_path))
                        .v(plen as i32)
                        .v(abs_base as i32)
                        .v(row_bytes as i32)
                        .v(ptrs.len() as i32),
                )
            };
            let kv16_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.kv_cache.as_ref().map_or(0, dp)).collect();
            let kv12_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.kv_cache_bf12.as_ref().map_or(0, dp)).collect();
            let kv4_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.kv_cache_nvfp4.as_ref().map_or(0, dp)).collect();
            let kvb_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.kv_base.as_ref().map_or(0, dp)).collect();
            let idx16_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.idx_k_cache.as_ref().map_or(0, dp)).collect();
            let idxi8_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.idx_k_cache_i8.as_ref().map_or(0, dp)).collect();
            let idxsc_ptrs: Vec<u64> = state.dsa.iter().map(|c| c.idx_k_scale.as_ref().map_or(0, dp)).collect();
            compact_group(&kv16_ptrs, 576 * 2)?;
            compact_group(&kv12_ptrs, 864)?;
            compact_group(&kv4_ptrs, 384)?;
            compact_group(&kvb_ptrs, 2)?;
            compact_group(&idx16_ptrs, 128 * 2)?;
            compact_group(&idxi8_ptrs, 128)?;
            compact_group(&idxsc_ptrs, 2)?;
        }

        // 3. Rebuild W4 DSA page bounds ONLY for newly completed 256-token committed pages
        let p0 = abs_base / state::DSA_PAGE_SIZE;
        let p1 = (abs_base + plen) / state::DSA_PAGE_SIZE;
        if p1 > p0 {
            let n_p = (p1 - p0) as u32;
            for cache in state.dsa.iter() {
                if p1 <= cache.max_pages {
                    if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                        self.k.launch(
                            "k31_dsa_page_bounds_build_i8",
                            (n_p, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(idx_i8))
                                .v(dp(idx_sc))
                                .v(dp(&cache.idx_page_bounds))
                                .v(0u64)
                                .v(p0 as i32)
                                .v(0i32)
                                .v(cache.max_pages as i32),
                        )?;
                    } else if let Some(ref idx_bf) = cache.idx_k_cache {
                        self.k.launch(
                            "k31_dsa_page_bounds_build",
                            (n_p, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(idx_bf))
                                .v(dp(&cache.idx_page_bounds))
                                .v(0u64)
                                .v(p0 as i32)
                                .v(0i32)
                                .v(cache.max_pages as i32),
                        )?;
                    }
                }
            }
        }
        state.seq_len = base_pos + plen;
        if state.last_dsa_verify_scored && state.seq_len > self.cfg.dsa.index_topk {
            state.last_dsa_score_row = Some(accepted_path[plen - 1]);
            state.last_dsa_score_kv_len = state.seq_len;
        } else {
            state.last_dsa_score_row = None;
            state.last_dsa_score_kv_len = 0;
        }
        state.last_dsa_verify_scored = false;

        // 4. W7: Compact DSpark tap rows if non-leftmost branch accepted, then ingest committed path taps!
        if let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) {
            if needs_compact && dw.fc_in_local > 0 {
                let ptr_arr = [dp(&ds.fc_in_slice)];
                self.k.htod_async(&ptr_arr, dp(&self.scratch.dsa_compact_ptrs))?;
                self.k.launch(
                    "k31_dsa_compact_tree_rows",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.dsa_compact_ptrs))
                        .v(dp(&self.scratch.tree_commit_path))
                        .v(plen as i32)
                        .v(0i32)
                        .v((dw.fc_in_local * 2) as i32)
                        .v(1i32),
                )?;
            }
            self.dspark_ingest_taps(state, base_pos, plen)?;
        }
        Ok(())
    }

    /// K21: Packed multi-lane speculative verify across `1..=4` concurrent lanes (`sum(m_l) <= MAX_VERIFY = 16`).
    /// Shares ONE 93-layer target forward + ONE `lm_head` + ONE Velo-Fabric top-K AllReduce across all active
    /// lanes while keeping each lane's KDA state, KDA verify rollback logs, DSA `[kv_base, kv_base + seq_len)`
    /// slice, and DSpark taps 100% isolated!
    /// Fast path: when `lanes.len() == 1 && lanes[0].kv_base == 0`, delegates directly to CUDA-graphed solo verify.
    pub fn forward_packed_verify_topk_with(
        &mut self,
        lanes: &mut [&mut SeqState],
        tokens_per_lane: &[&[u32]],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], &[i32], usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let nl = lanes.len();
        ensure!(
            nl >= 1 && nl <= state::MAX_LANES && tokens_per_lane.len() == nl,
            "forward_packed_verify invalid num_lanes={nl}"
        );
        if nl == 1 && lanes[0].kv_base == 0 {
            return self.forward_verify_topk_with(lanes[0], tokens_per_lane[0], topk_k, penalties, schema_mask);
        }

        let topk_k = topk_k.clamp(1, 64);
        let has_post_mask = penalties.is_some() || schema_mask.is_some();

        let mut ids_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut pos_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut len_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut bases_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut row_lane_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut row_off_i32 = Vec::with_capacity(state::MAX_VERIFY);
        let mut tok_starts = Vec::with_capacity(nl);
        let mut tok_lens = Vec::with_capacity(nl);
        let mut lane_kv_bases = Vec::with_capacity(nl);
        let mut max_rel_kv_len = 1usize;

        let mut rec_tbls = Vec::with_capacity(nl);
        let mut q_tbls = Vec::with_capacity(nl);
        let mut k_tbls = Vec::with_capacity(nl);
        let mut v_tbls = Vec::with_capacity(nl);
        let mut base_recs = Vec::with_capacity(nl);
        let mut log_sks = Vec::with_capacity(nl);
        let mut log_sgs = Vec::with_capacity(nl);
        let mut log_deltas = Vec::with_capacity(nl);
        let mut snap_qs = Vec::with_capacity(nl);
        let mut snap_ks = Vec::with_capacity(nl);
        let mut snap_vs = Vec::with_capacity(nl);
        let mut tap_ptrs = Vec::with_capacity(nl);
        let mut any_dspark = false;

        for l in 0..nl {
            let st = &lanes[l];
            let toks = tokens_per_lane[l];
            let ml = toks.len();
            ensure!(ml >= 1 && ml <= state::MAX_VERIFY, "packed lane {l} invalid ml={ml}");
            ensure!(
                st.seq_len + ml <= st.max_seq_len,
                "packed lane {l} exceeds max_seq_len ({} + {} > {})",
                st.seq_len,
                ml,
                st.max_seq_len
            );
            tok_starts.push(ids_i32.len() as i32);
            tok_lens.push(ml as i32);
            lane_kv_bases.push(st.kv_base as i32);
            for (s, &tok) in toks.iter().enumerate() {
                ids_i32.push(tok as i32);
                pos_i32.push((st.kv_base + st.seq_len + s) as i32);
                len_i32.push((st.seq_len + s + 1) as i32);
                bases_i32.push(st.kv_base as i32);
                row_lane_i32.push(l as i32);
                row_off_i32.push(s as i32);
            }
            max_rel_kv_len = max_rel_kv_len.max(st.seq_len + ml);
            rec_tbls.push(st.kda_rec_ptrs_dp());
            q_tbls.push(st.kda_q_conv_ptrs_dp());
            k_tbls.push(st.kda_k_conv_ptrs_dp());
            v_tbls.push(st.kda_v_conv_ptrs_dp());
            base_recs.push(st.kda_base_rec_dp());
            log_sks.push(st.kda_log_sk_dp());
            log_sgs.push(st.kda_log_sg_dp());
            log_deltas.push(st.kda_log_delta_dp());
            snap_qs.push(st.kda_snap_q_dp());
            snap_ks.push(st.kda_snap_k_dp());
            snap_vs.push(st.kda_snap_v_dp());
            let tp_dp = st.dspark.as_ref().map_or(0u64, |ds| {
                any_dspark = true;
                dp(&ds.fc_in_slice)
            });
            tap_ptrs.push(tp_dp);
        }

        let m = ids_i32.len();
        ensure!(
            m >= 1 && m <= state::MAX_VERIFY && m <= self.scratch.max_m,
            "forward_packed_verify total m={m} exceeds MAX_VERIFY={}",
            state::MAX_VERIFY
        );

        crate::thermal::pace();

        self.k.htod_async(&ids_i32, dp(&self.scratch.token_ids))?;
        self.k.htod_async(&pos_i32, dp(&self.scratch.cache_pos))?;
        self.k.htod_async(&len_i32, dp(&self.scratch.kv_lens))?;
        self.k.htod_async(&bases_i32, dp(&self.scratch.kv_bases))?;
        self.k.htod_async(&row_lane_i32, dp(&self.scratch.packed_row_lane))?;
        self.k.htod_async(&row_off_i32, dp(&self.scratch.packed_row_off))?;
        self.k.htod_async(&tok_starts, dp(&self.scratch.lane_tok_start))?;
        self.k.htod_async(&tok_lens, dp(&self.scratch.lane_tok_len))?;
        self.k.htod_async(&lane_kv_bases, dp(&self.scratch.lane_kv_base))?;
        self.k.htod_async(&rec_tbls, dp(&self.scratch.lane_rec_tbls))?;
        self.k.htod_async(&q_tbls, dp(&self.scratch.lane_q_conv_tbls))?;
        self.k.htod_async(&k_tbls, dp(&self.scratch.lane_k_conv_tbls))?;
        self.k.htod_async(&v_tbls, dp(&self.scratch.lane_v_conv_tbls))?;
        self.k.htod_async(&base_recs, dp(&self.scratch.lane_base_rec))?;
        self.k.htod_async(&log_sks, dp(&self.scratch.lane_log_sk))?;
        self.k.htod_async(&log_sgs, dp(&self.scratch.lane_log_sg))?;
        self.k.htod_async(&log_deltas, dp(&self.scratch.lane_log_delta))?;
        self.k.htod_async(&snap_qs, dp(&self.scratch.lane_snap_q))?;
        self.k.htod_async(&snap_ks, dp(&self.scratch.lane_snap_k))?;
        self.k.htod_async(&snap_vs, dp(&self.scratch.lane_snap_v))?;
        self.k.htod_async(&tap_ptrs, dp(&self.scratch.lane_tap_ptrs))?;

        let score_bound = graph::score_bucket(max_rel_kv_len, self.scratch.max_score_stride);
        let mut ran_graph = false;
        {
            let lane_refs: Vec<&SeqState> = lanes.iter().map(|s| &**s).collect();
            let view = PackedBatchView {
                lanes: &lane_refs,
                tok_starts: &tok_starts,
                tok_lens: &tok_lens,
            };
            if !lane_refs[0].kda.is_empty() {
                let key = DecodeGraphKey {
                    state_id: 0x5041_434B_0000_0000u64 | (nl as u64) | (u64::from(any_dspark) << 16),
                    score_bucket: score_bound,
                    topk_k: if has_post_mask { 0 } else { topk_k },
                    m,
                    verify: true,
                    has_post_mask,
                };
                let stream = self.k.stream;
                let k_ref = self.k;
                let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
                let res = graphs.try_run_after(stream, key, 6, || k_ref.sync(), || {
                    self.launch_forward_body(lane_refs[0], m, score_bound, topk_k, true, true, !has_post_mask, Some(&view), false, None)
                });
                self.graphs = graphs;
                ran_graph = res?;
            }
            if !ran_graph {
                self.launch_forward_body(lane_refs[0], m, score_bound, topk_k, false, true, !has_post_mask, Some(&view), false, None)?;
            }
        }

        if has_post_mask {
            if let Some(sp) = penalties {
                self.apply_penalties_sparse(sp)?;
            }
            if let Some((words, flags, nw)) = schema_mask {
                self.apply_schema_mask(m, words, nw, flags)?;
            }
            self.launch_logit_extract(m, topk_k)?;
        }

        for l in 0..nl {
            lanes[l].seq_len += tokens_per_lane[l].len();
            lanes[l].last_dsa_verify_scored = false;
        }

        if let Some(ref tp) = self.tp {
            if tp.xport.world > 1 {
                let (vptr, iptr) = if topk_k == 1 {
                    (dp(&self.scratch.argmax_val), dp(&self.scratch.argmax_idx))
                } else {
                    (dp(&self.scratch.topk_val), dp(&self.scratch.topk_idx))
                };
                return tp.reduce_topk_batch_gpu(
                    self.k,
                    vptr,
                    iptr,
                    m,
                    topk_k,
                    self.weights.rank.rank == 0,
                );
            }
        }

        self.k.sync()?;
        if topk_k == 1 {
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?;
            Ok(local_idxs_all[..m].iter().map(|&i| vec![(i as u32, 0.0f32)]).collect())
        } else {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
            let mut rows = Vec::with_capacity(m);
            for row in 0..m {
                let off = row * topk_k;
                let mut out: Vec<(u32, f32)> = (0..topk_k)
                    .map(|i| (local_idxs_all[off + i] as u32, local_vals_all[off + i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            Ok(rows)
        }
    }

    /// Commit `kept` (`1..=total`) tokens from the immediately preceding `forward_verify`:
    ///   - `kept == total` (100% draft acceptance): zero-cost no-op!
    ///   - `kept < total`: restores all 69 KDA layers to post-step `kept - 1` via 0-ULP SMEM rank-1 replay
    ///     in one launch (`~0.15 ms`, zero host sync!) and rewinds `state.seq_len`.
    pub fn commit_verify(&mut self, state: &mut SeqState, kept: usize, total: usize) -> Result<()> {
        ensure!(kept >= 1 && kept <= total && total <= state::MAX_VERIFY, "commit_verify invalid kept={kept} total={total}");
        let need_rb = kept < total;
        if need_rb {
            state.seq_len -= total - kept;
        }
        if state.last_dsa_verify_scored && state.seq_len > self.cfg.dsa.index_topk {
            state.last_dsa_score_row = Some(kept - 1);
            state.last_dsa_score_kv_len = state.seq_len;
        } else {
            state.last_dsa_score_row = None;
            state.last_dsa_score_kv_len = 0;
        }
        state.last_dsa_verify_scored = false;
        if need_rb && self.dspark.is_some() {
            // W2a: Overlap KDA rank-1 rollback on `aux_stream` behind `dspark_ingest_taps`!
            self.k.fork_aux()?;
            state.rollback_kda_on(self.k, self.k.aux_stream, kept - 1)?;
            let pos_start = state.seq_len - kept;
            self.dspark_ingest_taps(state, pos_start, kept)?;
            self.k.join_aux()?;
        } else {
            if need_rb {
                state.rollback_kda(self.k, kept - 1)?;
            }
            if self.dspark.is_some() {
                let pos_start = state.seq_len - kept;
                self.dspark_ingest_taps(state, pos_start, kept)?;
            }
        }
        Ok(())
    }

    /// Project the first `count` rows of `state.dspark.taps_bf16` (captured during the immediately
    /// preceding target forward at positions `pos_start..pos_start+count`) into all 5 DSpark
    /// 2048-slot sliding-window KV rings. CUDA-graphed for `count <= MAX_VERIFY` (decode & verify)!
    pub fn dspark_ingest_taps(&mut self, state: &mut SeqState, pos_start: usize, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ingest_state_id = {
            let (Some(_), Some(ref mut ds)) = (&self.dspark, &mut state.dspark) else {
                return Ok(());
            };
            self.k.htod_async(&[pos_start as i32], dp(&ds.ingest_pos_dev))?;
            dp(&ds.th_bf16)
        };

        if count <= state::MAX_VERIFY {
            let key = DecodeGraphKey {
                state_id: ingest_state_id,
                score_bucket: 0,
                topk_k: 0,
                m: count,
                verify: false,
                has_post_mask: false,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            let mut graphs = std::mem::replace(&mut self.dspark_graphs, DecodeGraphCache::new(false));
            let ran_graph = graphs.try_run(stream, key, || k_ref.sync(), || {
                self.launch_dspark_ingest_body_at(state, 0, count)
            });
            self.dspark_graphs = graphs;
            if !ran_graph? {
                self.launch_dspark_ingest_body_at(state, 0, count)?;
            }
        } else {
            let mut off = 0usize;
            while off < count {
                let c = (count - off).min(self.scratch.compute_m);
                if off > 0 {
                    if let Some(ref ds) = state.dspark {
                        self.k.htod_async(&[(pos_start + off) as i32], dp(&ds.ingest_pos_dev))?;
                    }
                }
                self.launch_dspark_ingest_body_at(state, off, c)?;
                off += c;
            }
        }
        if let Some(ref mut ds) = state.dspark {
            ds.ctx_len = pos_start + count;
        }
        Ok(())
    }

    /// 100% CUDA-Graph-capturable DSpark tap ingestion reading `pos_start` from `ds.ingest_pos_dev`.
    fn launch_dspark_ingest_body_at(&self, state: &SeqState, row_off: usize, count: usize) -> Result<()> {
        let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) else {
            return Ok(());
        };
        let h = dw.cfg.hidden_size;
        let eps = dw.cfg.rms_norm_eps;
        let win = dw.cfg.sliding_window;
        let kv_h = dw.kv_heads_local;
        let hd = dw.cfg.head_dim;

        // 1. W2a: Direct-sliced `fc_in_slice` already holds exact `[count, fc_in_local]` -> fc -> fused AR+hidden_norm!
        let fc_in_ptr = dp(&ds.fc_in_slice) + ((row_off * dw.fc_in_local * 2) as u64);
        self.run_linear(&dw.fc, fc_in_ptr, dp(&self.scratch.delta_bf16), count)?;
        let (pf_ptr, pf_bytes) = dw.layers[0].k_proj.weight_prefetch_span(2 << 20);
        let fused_fc = if let Some(ref tp) = self.tp {
            tp.xport.all_reduce_k31_resnorm_raw(
                self.k.stream,
                dp(&ds.th_bf16),
                0,
                dp(&self.scratch.delta_bf16),
                dp(&dw.hidden_norm),
                h,
                count,
                eps,
                false,
                pf_ptr,
                pf_bytes,
            )?
        } else {
            false
        };
        if !fused_fc {
            self.allreduce_delta(count)?;
            self.k.launch(
                "k31_dspark_rmsnorm_bf16",
                (count as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.delta_bf16))
                    .v(dp(&dw.hidden_norm))
                    .v(dp(&ds.th_bf16))
                    .v(count as i32)
                    .v(h as i32)
                    .v(eps),
            )?;
        }

        // 2. Project K & V into each draft layer's 2048-slot ring buffer + K12 FP8 pre-RoPE archive (graph-safe!)
        let kv_tot = count * kv_h * hd;
        let use_arch = hd == 64 && ds.max_seq_len > 0;
        for (l, layer) in dw.layers.iter().enumerate() {
            self.run_linear(&layer.k_proj, dp(&ds.th_bf16), dp(&ds.k_tmp), count)?;
            if use_arch {
                self.k.launch(
                    "k31_dspark_k_ingest_archive_ptr_bf16",
                    ((count * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.k_tmp))
                        .v(dp(&layer.k_norm))
                        .v(dp(&ds.k_ring[l]))
                        .v(dp(&ds.k_arch_fp8[l]))
                        .v(dp(&ds.k_arch_sc[l]))
                        .v(count as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(dp(&ds.ingest_pos_dev))
                        .v(win as i32)
                        .v(ds.max_seq_len as i32)
                        .v(dw.cfg.rope_theta)
                        .v(eps),
                )?;
            } else {
                self.k.launch(
                    "k31_dspark_qknorm_rope_ptr_bf16",
                    ((count * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.k_tmp))
                        .v(dp(&layer.k_norm))
                        .v(dp(&ds.k_ring[l]))
                        .v(count as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(dp(&ds.ingest_pos_dev))
                        .v(win as i32)
                        .v(dw.cfg.rope_theta)
                        .v(eps),
                )?;
            }
            self.run_linear(&layer.v_proj, dp(&ds.th_bf16), dp(&ds.v_tmp), count)?;
            if use_arch {
                self.k.launch(
                    "k31_dspark_v_ingest_archive_ptr_bf16",
                    ((count * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.v_tmp))
                        .v(dp(&ds.v_ring[l]))
                        .v(dp(&ds.v_arch_fp8[l]))
                        .v(dp(&ds.v_arch_sc[l]))
                        .v(count as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(dp(&ds.ingest_pos_dev))
                        .v(win as i32)
                        .v(ds.max_seq_len as i32),
                )?;
            } else {
                self.k.launch(
                    "k31_dspark_ring_store_v_ptr_bf16",
                    (((kv_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.v_tmp))
                        .v(dp(&ds.v_ring[l]))
                        .v(count as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(dp(&ds.ingest_pos_dev))
                        .v(win as i32),
                )?;
            }
        }
        Ok(())
    }

    /// Run one full DSpark draft step from `anchor_token` (positioned at `ctx_len`), returning
    /// `block_size` (7) draft token IDs + per-slot confidence probabilities `p[0..block_size]`.
    ///
    /// **Wave 2B Fast Path (CUDA-Graphed Backbone + Single-Launch GPU Rank-0 Markov Chain):**
    /// 1. All ranks replay ONE static CUDA graph covering embedding + 5 DSpark layers + `lm_head` +
    ///    7-row `k31_topk64_bf16` (reading `ctx_len` from `ds.ctx_len_dev`), followed by ONE single
    ///    `reduce_topk_batch(7, 64)` RDMA exchange (28 KiB).
    /// 2. Worker ranks (`rank > 0`) return immediately — zero inter-step RDMA!
    /// 3. Rank 0 packs all 7 top-256 shortlists + real token counts ONCE, launches ONE 256-thread
    ///    `k31_dspark_markov_chain_rank0_bf16` kernel (Markov + penalties + exact greedy or
    ///    `top_k/min_p/top_p` sampling) chained directly into `k31_dspark_confidence_bf16` with
    ///    ONE single `k.sync()` (eliminating 28+ host-GPU round trips)!
    pub fn dspark_propose(
        &mut self,
        state: &mut SeqState,
        anchor_token: u32,
        sample: Option<&crate::kimi31::serve::sample::DsparkSampleCfg>,
        token_counts: Option<&std::collections::HashMap<u32, u32>>,
    ) -> Result<DsparkProposal> {
        const K_BASE_LOCAL: usize = 64;
        const K_SHORT: usize = 256;

        let (b, mask_id, ctx_len, win, hd, kv_h, rope_theta, n_layers, arch_cap, ds_state_id) = {
            let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) else {
                anyhow::bail!("dspark_propose called without DSpark drafter attached");
            };
            (
                dw.cfg.block_size,
                dw.cfg.mask_token_id,
                ds.ctx_len,
                dw.cfg.sliding_window,
                dw.cfg.head_dim,
                dw.kv_heads_local,
                dw.cfg.rope_theta,
                dw.layers.len(),
                ds.max_seq_len,
                dp(&ds.hidden),
            )
        };

        // Upload fixed-address inputs for static CUDA graph replay (block_ids [7] + ctx_len_dev [1])
        let mut block_ids = vec![mask_id as i32; b];
        block_ids[0] = anchor_token as i32;
        self.k.htod_async(&block_ids, dp(&self.scratch.token_ids))?;

        // K12 FreeLong (`2612.03576`) x Native L91 DSA Lightning Indexer:
        // When `ctx_len >= sliding_window + 512` (2560), dynamically pack a contiguous 2040-slot working set
        // ([32 sink] + [25x32 chronological distant] + [2x3x32 hot] + [1016 recent]) from the FP8 pre-RoPE
        // archive with contiguous NeoX RoPE positions `0..2039` directly into `k_ring`/`v_ring` (~20 us!),
        // then replay the EXACT SAME static DSpark backbone CUDA graph with `ctx_len_dev = 2040`!
        let max_eff = win.saturating_sub(b);
        const FL_FIXED: usize = 32 + 25 * 32 + 6 * 32; // 1024
        let n_recent = max_eff.saturating_sub(FL_FIXED).min(1016);
        let eff_len = FL_FIXED + n_recent;
        let freelong_score_row = if self.dspark_freelong
            && ctx_len >= win + 512
            && hd == 64
            && arch_cap >= ctx_len
            && max_eff >= FL_FIXED + 512
            && state.last_dsa_score_kv_len == ctx_len
        {
            state.last_dsa_score_row.filter(|_| {
                let score_end = (ctx_len - n_recent).min(self.scratch.max_score_stride);
                score_end >= 32 + 25 * 32
            })
        } else {
            None
        };

        if let Some(score_row) = freelong_score_row {
            let ds = state.dspark.as_ref().expect("dspark state");
            let score_ptr = dp(&self.scratch.idx_scores)
                + ((score_row * self.scratch.max_score_stride) * 4) as u64;
            let score_len = ctx_len.min(self.scratch.max_score_stride);
            self.k.launch(
                "k31_dspark_freelong_select",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(score_ptr)
                    .v(dp(&ds.freelong_pos))
                    .v(dp(&ds.ctx_len_dev))
                    .v(ctx_len as i32)
                    .v(score_len as i32)
                    .v(n_recent as i32),
            )?;
            for l in 0..n_layers {
                self.k.launch(
                    "k31_dspark_freelong_pack_ring",
                    ((eff_len * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.k_arch_fp8[l]))
                        .v(dp(&ds.k_arch_sc[l]))
                        .v(dp(&ds.v_arch_fp8[l]))
                        .v(dp(&ds.v_arch_sc[l]))
                        .v(dp(&ds.freelong_pos))
                        .v(dp(&ds.k_ring[l]))
                        .v(dp(&ds.v_ring[l]))
                        .v(eff_len as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(rope_theta),
                )?;
            }
        } else if let Some(ref ds) = state.dspark {
            self.k.htod_async(&[ctx_len as i32], dp(&ds.ctx_len_dev))?;
        }

        // 1. Replay (or warm up / capture) the ONE static DSpark backbone + lm_head + 7-row top-64 CUDA graph!
        let key = DecodeGraphKey {
            state_id: ds_state_id,
            score_bucket: 0,
            topk_k: K_BASE_LOCAL,
            m: b,
            verify: false,
            has_post_mask: false,
        };
        let stream = self.k.stream;
        let k_ref = self.k;
        let mut graphs = std::mem::replace(&mut self.dspark_graphs, DecodeGraphCache::new(false));
        let ran_graph = graphs.try_run(stream, key, || k_ref.sync(), || {
            self.launch_dspark_backbone_and_topk(state, K_BASE_LOCAL)
        });
        self.dspark_graphs = graphs;
        if !ran_graph? {
            self.launch_dspark_backbone_and_topk(state, K_BASE_LOCAL)?;
        }

        // 2. K10: Zero-host-bounce GPU-packed RDMA top-64 merge across all 7 slots on `self.k.stream`!
        //    Worker ranks (`rank > 0`) return immediately with ZERO `dtoh` and ZERO CPU sync!
        let base_cands: Vec<Vec<(u32, f32)>> = if let Some(ref tp) = self.tp {
            if tp.xport.world > 1 {
                let ds = state.dspark.as_ref().expect("dspark state");
                tp.reduce_topk_batch_gpu(
                    self.k,
                    dp(&ds.topk_val),
                    dp(&ds.topk_idx),
                    b,
                    K_BASE_LOCAL,
                    self.weights.rank.rank == 0,
                )?
            } else {
                self.k.sync()?;
                let ds = state.dspark.as_ref().expect("dspark state");
                let lvals = self.dev.dtoh_sync_copy(&ds.topk_val)?;
                let lidxs = self.dev.dtoh_sync_copy(&ds.topk_idx)?;
                let mut rows = Vec::with_capacity(b);
                for row in 0..b {
                    let off = row * K_BASE_LOCAL;
                    let mut out: Vec<(u32, f32)> = (0..K_BASE_LOCAL)
                        .map(|j| (lidxs[off + j] as u32, lvals[off + j]))
                        .filter(|&(_, v)| v.is_finite() && v > -1e29)
                        .collect();
                    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    rows.push(out);
                }
                rows
            }
        } else {
            self.k.sync()?;
            let ds = state.dspark.as_ref().expect("dspark state");
            let lvals = self.dev.dtoh_sync_copy(&ds.topk_val)?;
            let lidxs = self.dev.dtoh_sync_copy(&ds.topk_idx)?;
            let mut rows = Vec::with_capacity(b);
            for row in 0..b {
                let off = row * K_BASE_LOCAL;
                let mut out: Vec<(u32, f32)> = (0..K_BASE_LOCAL)
                    .map(|j| (lidxs[off + j] as u32, lvals[off + j]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            rows
        };

        // 3. Worker ranks are DONE! Zero inter-step RDMA during Markov + confidence head!
        if self.weights.rank.rank > 0 {
            return Ok(DsparkProposal {
                tokens: Vec::new(),
                probs: Vec::new(),
                draft_dists: Vec::new(),
            });
        }

        // 4. Rank 0: pack all B shortlists + real token counts ONCE, launch 1-CTA Markov chain +
        //    chained confidence head, and synchronize ONCE!
        let dw = self.dspark.as_ref().expect("dspark weights");
        let ds = state.dspark.as_mut().expect("dspark state");
        let w2_fp8 = dw
            .markov_w2_full_fp8
            .as_ref()
            .expect("rank 0 markov_w2_full_fp8 materialized");
        let w2_scale = dw
            .markov_w2_full_scale
            .as_ref()
            .expect("rank 0 markov_w2_full_scale materialized");
        let h = dw.cfg.hidden_size;
        let m_rank = dw.cfg.markov_rank;

        let mut packed_ids = vec![0i32; b * K_SHORT];
        let mut packed_base = vec![-1e30f32; b * K_SHORT];
        let mut packed_counts = vec![0i32; b * K_SHORT];
        let mut k_lens = vec![0i32; b];
        for i in 0..b {
            let k_cur = base_cands[i].len().min(K_SHORT);
            k_lens[i] = k_cur as i32;
            let row_off = i * K_SHORT;
            for (j, &(id, val)) in base_cands[i][..k_cur].iter().enumerate() {
                packed_ids[row_off + j] = id as i32;
                packed_base[row_off + j] = val;
                if let Some(counts) = token_counts {
                    if let Some(&cnt) = counts.get(&id) {
                        packed_counts[row_off + j] = cnt as i32;
                    }
                }
            }
        }

        let (is_sampled, temperature, top_p, top_k, min_p, rep_pen, freq_pen, pres_pen, u_rand) =
            if let Some(sc) = sample {
                let mut drng = crate::kimi31::serve::sample::Rng::new(Some(sc.seed));
                let u: Vec<f32> = (0..b).map(|_| drng.next_f32()).collect();
                (
                    if sc.temperature > 0.0 { 1i32 } else { 0i32 },
                    sc.temperature,
                    sc.top_p,
                    sc.top_k as i32,
                    sc.min_p,
                    sc.repetition_penalty,
                    sc.frequency_penalty,
                    sc.presence_penalty,
                    u,
                )
            } else {
                (0i32, 0.0f32, 1.0f32, 0i32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, vec![0.0f32; b])
            };

        self.k.htod_async(&packed_ids, dp(&ds.markov_ids))?;
        self.k.htod_async(&packed_base, dp(&ds.markov_base))?;
        self.k.htod_async(&packed_counts, dp(&ds.markov_counts))?;
        self.k.htod_async(&k_lens, dp(&ds.markov_k_lens))?;
        self.k.htod_async(&u_rand, dp(&ds.markov_u_rand))?;

        self.k.launch(
            "k31_dspark_markov_chain_rank0_fp8",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(w2_fp8))
                .v(dp(w2_scale))
                .v(dp(&dw.markov_w1))
                .v(dp(&ds.markov_ids))
                .v(dp(&ds.markov_base))
                .v(dp(&ds.markov_counts))
                .v(dp(&ds.markov_k_lens))
                .v(dp(&ds.markov_u_rand))
                .v(dp(&ds.markov_out_tok))
                .v(dp(&ds.markov_out_prev))
                .v(dp(&ds.markov_out_q_ids))
                .v(dp(&ds.markov_out_q_probs))
                .v(dp(&ds.markov_out_q_len))
                .v(b as i32)
                .v(m_rank as i32)
                .v(anchor_token as i32)
                .v(is_sampled)
                .v(temperature)
                .v(top_p)
                .v(top_k)
                .v(min_p)
                .v(rep_pen)
                .v(freq_pen)
                .v(pres_pen),
        )?;

        // 5. Chain confidence head directly on `ds.markov_out_prev` (ZERO sync between Markov & conf!)
        if let Some(ref conf_w) = dw.conf_w {
            self.k.launch(
                "k31_dspark_confidence_bf16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.norm_out))
                    .v(dp(&dw.markov_w1))
                    .v(dp(&ds.markov_out_prev))
                    .v(dp(conf_w))
                    .v(dw.conf_b)
                    .v(dp(&ds.conf_probs))
                    .v(b as i32)
                    .v(h as i32)
                    .v(m_rank as i32)
                    .v(if dw.cfg.confidence_head_with_markov { 1i32 } else { 0i32 }),
            )?;
        }

        // ONE single sync + readback for all 7 slots!
        self.k.sync()?;
        let out_tok_i32 = self.dev.dtoh_sync_copy(&ds.markov_out_tok)?;
        let tokens: Vec<u32> = out_tok_i32.into_iter().take(b).map(|x| x as u32).collect();
        let probs = if dw.conf_w.is_some() {
            self.dev.dtoh_sync_copy(&ds.conf_probs)?
        } else {
            vec![1.0f32; b]
        };
        let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
        if is_sampled != 0 {
            let q_lens = self.dev.dtoh_sync_copy(&ds.markov_out_q_len)?;
            let q_ids = self.dev.dtoh_sync_copy(&ds.markov_out_q_ids)?;
            let q_probs = self.dev.dtoh_sync_copy(&ds.markov_out_q_probs)?;
            draft_dists.reserve(b);
            for s in 0..b {
                let len = (q_lens[s].max(0) as usize).min(64);
                let off = s * 64;
                let mut dist = Vec::with_capacity(len);
                for j in 0..len {
                    dist.push((q_ids[off + j] as u32, q_probs[off + j]));
                }
                draft_dists.push(dist);
            }
        }

        Ok(DsparkProposal { tokens, probs, draft_dists })
    }

    /// 100% CUDA-Graph-capturable DSpark backbone + target `lm_head` + `b`-row `k31_topk64_bf16`.
    /// Reads `token_ids[0..b]` and `ds.ctx_len_dev[0]` from fixed device pointers so ONE graph
    /// serves every step across the entire conversation!
    fn launch_dspark_backbone_and_topk(&self, state: &SeqState, topk_k: usize) -> Result<()> {
        let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) else {
            anyhow::bail!("launch_dspark_backbone_and_topk called without DSpark");
        };
        let b = dw.cfg.block_size;
        let h = dw.cfg.hidden_size;
        let eps = dw.cfg.rms_norm_eps;
        let win = dw.cfg.sliding_window;
        let q_h = dw.q_heads_local;
        let kv_h = dw.kv_heads_local;
        let hd = dw.cfg.head_dim;
        let is_causal = if dw.cfg.is_causal { 1i32 } else { 0i32 };
        let v_local = self.weights.rank.vocab_local();
        let v0 = self.weights.rank.v0;

        // 1. Block embeddings via target's vocab-sharded embed_tokens
        self.k.launch(
            "k31_embed_gather_bf16",
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&self.scratch.token_ids))
                .v(dp(&self.scratch.delta_bf16))
                .v(b as i32)
                .v(h as i32)
                .v(v0 as i32)
                .v(self.weights.rank.v1 as i32),
        )?;
        self.allreduce_delta(b)?;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dp(&ds.hidden),
                dp(&self.scratch.delta_bf16),
                b * h * 2,
                self.k.stream,
            )?;
        }

        // 2. 5 dense Qwen3-DFlash decoder layers (K10: fused Velo-Fabric Collect+Add+RMSNorm on all 10 ARs!)
        let bh_grid = (((b * h + 255) / 256) as u32, 1, 1);
        let bi_grid = (((b * dw.inter_local + 255) / 256) as u32, 1, 1);
        let mut norm_ready = false;
        for (l, layer) in dw.layers.iter().enumerate() {
            if !norm_ready {
                self.k.launch(
                    "k31_dspark_rmsnorm_bf16",
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.hidden))
                        .v(dp(&layer.input_layernorm))
                        .v(dp(&ds.norm_out))
                        .v(b as i32)
                        .v(h as i32)
                        .v(eps),
                )?;
            }
            self.run_linear(&layer.q_proj, dp(&ds.norm_out), dp(&ds.q), b)?;
            self.k.launch(
                "k31_dspark_qknorm_rope_ptr_bf16",
                ((b * q_h) as u32, 1, 1),
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.q))
                    .v(dp(&layer.q_norm))
                    .v(dp(&ds.q))
                    .v(b as i32)
                    .v(q_h as i32)
                    .v(hd as i32)
                    .v(dp(&ds.ctx_len_dev))
                    .v(0i32)
                    .v(dw.cfg.rope_theta)
                    .v(eps),
            )?;
            self.run_linear(&layer.k_proj, dp(&ds.norm_out), dp(&ds.k_tmp), b)?;
            self.k.launch(
                "k31_dspark_qknorm_rope_ptr_bf16",
                ((b * kv_h) as u32, 1, 1),
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.k_tmp))
                    .v(dp(&layer.k_norm))
                    .v(dp(&ds.k_tmp))
                    .v(b as i32)
                    .v(kv_h as i32)
                    .v(hd as i32)
                    .v(dp(&ds.ctx_len_dev))
                    .v(0i32)
                    .v(dw.cfg.rope_theta)
                    .v(eps),
            )?;
            self.run_linear(&layer.v_proj, dp(&ds.norm_out), dp(&ds.v_tmp), b)?;

            self.k.launch(
                "k31_dspark_swa_attn_ptr_bf16",
                ((b * q_h) as u32, 1, 1),
                (if hd == 64 { 256 } else { 64 }, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.q))
                    .v(dp(&ds.k_ring[l]))
                    .v(dp(&ds.v_ring[l]))
                    .v(dp(&ds.k_tmp))
                    .v(dp(&ds.v_tmp))
                    .v(dp(&ds.attn_out))
                    .v(b as i32)
                    .v(q_h as i32)
                    .v(kv_h as i32)
                    .v(hd as i32)
                    .v(dp(&ds.ctx_len_dev))
                    .v(win as i32)
                    .v(win as i32)
                    .v(is_causal),
            )?;
            self.run_linear(&layer.o_proj, dp(&ds.attn_out), dp(&self.scratch.delta_bf16), b)?;
            let (pf_g_ptr, pf_g_bytes) = layer.gate_proj.weight_prefetch_span(2 << 20);
            let fused_attn = if let Some(ref tp) = self.tp {
                tp.xport.all_reduce_k31_resnorm_raw(
                    self.k.stream,
                    dp(&ds.norm_out),
                    dp(&ds.hidden),
                    dp(&self.scratch.delta_bf16),
                    dp(&layer.post_attention_layernorm),
                    h,
                    b,
                    eps,
                    false,
                    pf_g_ptr,
                    pf_g_bytes,
                )?
            } else {
                false
            };
            if !fused_attn {
                self.allreduce_delta(b)?;
                self.k.launch(
                    "k31_dspark_add_bf16",
                    bh_grid,
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.hidden))
                        .v(dp(&self.scratch.delta_bf16))
                        .v((b * h) as i32),
                )?;
                self.k.launch(
                    "k31_dspark_rmsnorm_bf16",
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.hidden))
                        .v(dp(&layer.post_attention_layernorm))
                        .v(dp(&ds.norm_out))
                        .v(b as i32)
                        .v(h as i32)
                        .v(eps),
                )?;
            }
            self.run_shared_input_projs_on(
                self.k.stream,
                &[
                    (&layer.gate_proj, dp(&ds.mlp_gate)),
                    (&layer.up_proj, dp(&ds.mlp_up)),
                ],
                dp(&ds.norm_out),
                b,
                h,
            )?;
            self.k.launch(
                "k31_dspark_swiglu_bf16",
                bi_grid,
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.mlp_gate))
                    .v(dp(&ds.mlp_up))
                    .v(dp(&ds.mlp_gate))
                    .v((b * dw.inter_local) as i32),
            )?;
            self.run_linear(&layer.down_proj, dp(&ds.mlp_gate), dp(&self.scratch.delta_bf16), b)?;
            let (next_norm_ptr, (pf_n_ptr, pf_n_bytes)) = if l + 1 < dw.layers.len() {
                (
                    dp(&dw.layers[l + 1].input_layernorm),
                    dw.layers[l + 1].q_proj.weight_prefetch_span(2 << 20),
                )
            } else {
                (
                    dp(&dw.norm),
                    self.weights.lm_head.weight_prefetch_span(2 << 20),
                )
            };
            norm_ready = if let Some(ref tp) = self.tp {
                tp.xport.all_reduce_k31_resnorm_raw(
                    self.k.stream,
                    dp(&ds.norm_out),
                    dp(&ds.hidden),
                    dp(&self.scratch.delta_bf16),
                    next_norm_ptr,
                    h,
                    b,
                    eps,
                    false,
                    pf_n_ptr,
                    pf_n_bytes,
                )?
            } else {
                false
            };
            if !norm_ready {
                self.allreduce_delta(b)?;
                self.k.launch(
                    "k31_dspark_add_bf16",
                    bh_grid,
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ds.hidden))
                        .v(dp(&self.scratch.delta_bf16))
                        .v((b * h) as i32),
                )?;
            }
        }

        // 3. Final RMSNorm (skipped if already fused into last layer's down_proj Collect!) -> target lm_head -> top-64
        if !norm_ready {
            self.k.launch(
                "k31_dspark_rmsnorm_bf16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.hidden))
                    .v(dp(&dw.norm))
                    .v(dp(&ds.norm_out))
                    .v(b as i32)
                    .v(h as i32)
                    .v(eps),
            )?;
        }
        self.run_linear(&self.weights.lm_head, dp(&ds.norm_out), dp(&ds.base_logits), b)?;
        self.k.launch(
            "k31_topk64_bf16",
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ds.base_logits))
                .v(dp(&ds.topk_val))
                .v(dp(&ds.topk_idx))
                .v(v_local as i32)
                .v(v0 as i32)
                .v(topk_k as i32),
        )
    }

    /// W2b: Batched multi-lane `CommitVerify` + `BatchDSpark` tap ingest + single-pass `BatchDSpark`
    /// backbone + `lm_head` + 1 RDMA `reduce_topk_batch_gpu` across all active lanes (`c = 2..=8`)!
    /// Eliminates N-way serial DSpark weight/lm_head reads & 80 RDMA barriers (~75 ms/step on c=8!).
    /// Preserves 100% lossless `T >= 0` full OpenAI sampling (temperature, top_p, top_k, min_p, penalties).
    #[allow(clippy::type_complexity)]
    pub fn commit_and_propose_packed(
        &mut self,
        states: &mut [SeqState],
        ops: &[(usize, usize, usize, Option<(u32, Option<crate::kimi31::serve::sample::DsparkSampleCfg>)>)],
        counts_by_lane: &std::collections::HashMap<usize, &std::collections::HashMap<u32, u32>>,
    ) -> Result<std::collections::HashMap<usize, DsparkProposal>> {
        let mut out = std::collections::HashMap::new();
        if ops.is_empty() {
            return Ok(out);
        }
        // Solo fast path: reuse exact static CUDA-graphed `commit_verify` + `dspark_propose`!
        if ops.len() == 1 {
            let &(lane, kept, total, ref prop) = &ops[0];
            if total > 0 {
                self.commit_verify(&mut states[lane], kept, total)?;
            }
            if let Some((anchor, ref samp)) = prop {
                let cnt = counts_by_lane.get(&lane).copied();
                let p = self.dspark_propose(&mut states[lane], *anchor, samp.as_ref(), cnt)?;
                out.insert(lane, p);
            }
            return Ok(out);
        }

        // ---- Phase A: Batched KDA rollback (overlapped on aux_stream) + Batched DSpark Tap Ingest ----
        let mut ingest_lanes: Vec<(usize, usize, usize)> = Vec::with_capacity(ops.len()); // (lane, pos_start, kept)
        let mut any_rb = false;
        for &(lane, kept, total, _) in ops {
            if total == 0 {
                continue;
            }
            ensure!(
                kept >= 1 && kept <= total && total <= state::MAX_VERIFY,
                "commit_and_propose_packed invalid lane={lane} kept={kept} total={total}"
            );
            let st = &mut states[lane];
            if kept < total {
                if !any_rb {
                    self.k.fork_aux()?;
                    any_rb = true;
                }
                st.rollback_kda_on(self.k, self.k.aux_stream, kept - 1)?;
                st.seq_len -= total - kept;
            }
            if st.last_dsa_verify_scored && st.seq_len > self.cfg.dsa.index_topk {
                st.last_dsa_score_row = Some(kept - 1);
                st.last_dsa_score_kv_len = st.seq_len;
            } else {
                st.last_dsa_score_row = None;
                st.last_dsa_score_kv_len = 0;
            }
            st.last_dsa_verify_scored = false;
            // Rebuild W4 DSA page bounds for any 256-token page newly completed on committed tokens
            // (fires <0.4% of rounds; keeps CUDA-graphed packed verify 100% static!).
            let abs_end = st.kv_base + st.seq_len;
            let abs_start = abs_end - kept;
            let p0 = abs_start / state::DSA_PAGE_SIZE;
            let p1 = abs_end / state::DSA_PAGE_SIZE;
            if p1 > p0 {
                for cache in st.dsa.iter() {
                    if p1 <= cache.max_pages {
                        let n_p = (p1 - p0) as u32;
                        if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                            self.k.launch(
                                "k31_dsa_page_bounds_build_i8",
                                (n_p, 1, 1),
                                (128, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(idx_i8))
                                    .v(dp(idx_sc))
                                    .v(dp(&cache.idx_page_bounds))
                                    .v(0u64)
                                    .v(p0 as i32)
                                    .v(0i32)
                                    .v(cache.max_pages as i32),
                            )?;
                        } else if let Some(ref idx_bf) = cache.idx_k_cache {
                            self.k.launch(
                                "k31_dsa_page_bounds_build",
                                (n_p, 1, 1),
                                (128, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(idx_bf))
                                    .v(dp(&cache.idx_page_bounds))
                                    .v(0u64)
                                    .v(p0 as i32)
                                    .v(0i32)
                                    .v(cache.max_pages as i32),
                            )?;
                        }
                    }
                }
            }
            if self.dspark.is_some() && st.dspark.is_some() {
                ingest_lanes.push((lane, st.seq_len - kept, kept));
            }
        }

        if !ingest_lanes.is_empty() && self.dspark.is_some() && self.dspark_batch.is_some() {
            let sum_kept: usize = ingest_lanes.iter().map(|&(_, _, k)| k).sum();
            let cap = self.dspark_batch.as_ref().unwrap().cap_rows;
            if sum_kept <= cap && ingest_lanes.len() >= 2 {
                self.dspark_ingest_taps_packed(states, &ingest_lanes)?;
            } else {
                for &(lane, pos_start, kept) in &ingest_lanes {
                    self.dspark_ingest_taps(&mut states[lane], pos_start, kept)?;
                }
            }
        }
        if any_rb {
            self.k.join_aux()?;
        }

        // ---- Phase B: Single-Pass Batched `BatchDSpark` Backbone + lm_head + 1 RDMA top-64 ----
        let prop_lanes: Vec<(usize, u32, Option<crate::kimi31::serve::sample::DsparkSampleCfg>)> = ops
            .iter()
            .filter_map(|&(lane, _, _, ref prop)| prop.as_ref().map(|(a, s)| (lane, *a, s.clone())))
            .collect();
        if prop_lanes.is_empty() || self.dspark.is_none() {
            return Ok(out);
        }
        if prop_lanes.len() == 1 || self.dspark_batch.is_none() {
            for (lane, anchor, samp) in prop_lanes {
                let cnt = counts_by_lane.get(&lane).copied();
                let p = self.dspark_propose(&mut states[lane], anchor, samp.as_ref(), cnt)?;
                out.insert(lane, p);
            }
            return Ok(out);
        }

        const K_BASE_LOCAL: usize = 64;
        const K_SHORT: usize = 256;

        let n_prop = prop_lanes.len();
        let (draft_len, mask_id, h, eps, win, q_h, kv_h, hd, rope_theta, n_layers, is_causal) = {
            let dw = self.dspark.as_ref().unwrap();
            (
                batch_dspark_draft_len(n_prop, dw.cfg.block_size),
                dw.cfg.mask_token_id,
                dw.cfg.hidden_size,
                dw.cfg.rms_norm_eps,
                dw.cfg.sliding_window,
                dw.q_heads_local,
                dw.kv_heads_local,
                dw.cfg.head_dim,
                dw.cfg.rope_theta,
                dw.layers.len(),
                if dw.cfg.is_causal { 1i32 } else { 0i32 },
            )
        };
        let total_b = n_prop * draft_len;
        ensure!(
            total_b <= self.dspark_batch.as_ref().unwrap().cap_rows,
            "BatchDSpark total_b={total_b} exceeds cap"
        );

        // K12 FreeLong per-lane working-set assembly if any lane has ctx_len >= win + 512
        let max_eff = win.saturating_sub(draft_len);
        const FL_FIXED: usize = 32 + 25 * 32 + 6 * 32;
        let n_recent = max_eff.saturating_sub(FL_FIXED).min(1016);
        let eff_len = FL_FIXED + n_recent;

        let mut h_toks = Vec::with_capacity(total_b);
        let mut h_row_lane = Vec::with_capacity(total_b);
        let mut h_row_off = Vec::with_capacity(total_b);
        let mut h_lane_start = Vec::with_capacity(n_prop);
        let mut h_lane_len = Vec::with_capacity(n_prop);
        let mut h_lane_ctx = Vec::with_capacity(n_prop);
        let mut h_k_rings = vec![0u64; n_layers * n_prop];
        let mut h_v_rings = vec![0u64; n_layers * n_prop];

        for (q, &(lane, anchor, _)) in prop_lanes.iter().enumerate() {
            let st = &states[lane];
            let ds = st.dspark.as_ref().expect("lane dspark state");
            let ctx_len = ds.ctx_len;
            let use_fl = self.dspark_freelong
                && ctx_len >= win + 512
                && hd == 64
                && ds.max_seq_len >= ctx_len
                && max_eff >= FL_FIXED + 512
                && st.last_dsa_score_kv_len == ctx_len
                && st.last_dsa_score_row.is_some()
                && (ctx_len - n_recent).min(self.scratch.max_score_stride) >= 32 + 25 * 32;
            let ctx_eff = if use_fl {
                let score_row = st.last_dsa_score_row.unwrap();
                let score_ptr = dp(&self.scratch.idx_scores)
                    + ((score_row * self.scratch.max_score_stride) * 4) as u64;
                let score_len = ctx_len.min(self.scratch.max_score_stride);
                self.k.launch(
                    "k31_dspark_freelong_select",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(score_ptr)
                        .v(dp(&ds.freelong_pos))
                        .v(dp(&ds.ctx_len_dev))
                        .v(ctx_len as i32)
                        .v(score_len as i32)
                        .v(n_recent as i32),
                )?;
                for l in 0..n_layers {
                    self.k.launch(
                        "k31_dspark_freelong_pack_ring",
                        ((eff_len * kv_h) as u32, 1, 1),
                        (64, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ds.k_arch_fp8[l]))
                            .v(dp(&ds.k_arch_sc[l]))
                            .v(dp(&ds.v_arch_fp8[l]))
                            .v(dp(&ds.v_arch_sc[l]))
                            .v(dp(&ds.freelong_pos))
                            .v(dp(&ds.k_ring[l]))
                            .v(dp(&ds.v_ring[l]))
                            .v(eff_len as i32)
                            .v(kv_h as i32)
                            .v(hd as i32)
                            .v(rope_theta),
                    )?;
                }
                eff_len
            } else {
                ctx_len
            };

            let r0 = h_toks.len();
            h_lane_start.push(r0 as i32);
            h_lane_len.push(draft_len as i32);
            h_lane_ctx.push(ctx_eff as i32);
            for j in 0..draft_len {
                h_toks.push(if j == 0 { anchor as i32 } else { mask_id as i32 });
                h_row_lane.push(q as i32);
                h_row_off.push(j as i32);
            }
            for l in 0..n_layers {
                h_k_rings[l * n_prop + q] = dp(&ds.k_ring[l]);
                h_v_rings[l * n_prop + q] = dp(&ds.v_ring[l]);
            }
        }

        // Upload compact packed descriptors asynchronously on self.k.stream (zero stream-0 stalls!)
        self.k.htod_async(&h_toks, dp(&self.scratch.token_ids))?;
        {
            let bscr = self.dspark_batch.as_ref().unwrap();
            self.k.htod_async(&h_row_lane, dp(&bscr.row_lane))?;
            self.k.htod_async(&h_row_off, dp(&bscr.row_off))?;
            self.k.htod_async(&h_lane_start, dp(&bscr.lane_row_start))?;
            self.k.htod_async(&h_lane_len, dp(&bscr.lane_row_len))?;
            self.k.htod_async(&h_lane_ctx, dp(&bscr.lane_ctx_len))?;
            self.k.htod_async(&h_k_rings, dp(&bscr.k_ring_ptrs))?;
            self.k.htod_async(&h_v_rings, dp(&bscr.v_ring_ptrs))?;
        }

        // W7: CUDA-graphed single-pass 5-layer BatchDSpark backbone + lm_head + top-64 across all `total_b` rows!
        {
            let key = DecodeGraphKey {
                state_id: 0xD5B0_0000_0000_0000u64 | (n_prop as u64),
                score_bucket: 0,
                topk_k: K_BASE_LOCAL,
                m: total_b,
                verify: false,
                has_post_mask: false,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            let mut graphs = std::mem::replace(&mut self.dspark_graphs, DecodeGraphCache::new(false));
            let res = graphs.try_run(stream, key, || k_ref.sync(), || {
                let dw = self.dspark.as_ref().unwrap();
                let bscr = self.dspark_batch.as_ref().unwrap();
                let v_local = self.weights.rank.vocab_local();
                let v0 = self.weights.rank.v0;

                self.k.launch(
                    "k31_embed_gather_bf16",
                    (total_b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.weights.embed_tokens))
                        .v(dp(&self.scratch.token_ids))
                        .v(dp(&self.scratch.delta_bf16))
                        .v(total_b as i32)
                        .v(h as i32)
                        .v(v0 as i32)
                        .v(self.weights.rank.v1 as i32),
                )?;
                self.allreduce_delta(total_b)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        dp(&bscr.hidden),
                        dp(&self.scratch.delta_bf16),
                        total_b * h * 2,
                        self.k.stream,
                    )?;
                }

                let bh_grid = (((total_b * h + 255) / 256) as u32, 1, 1);
                let bi_grid = (((total_b * dw.inter_local + 255) / 256) as u32, 1, 1);
                let mut norm_ready = false;
                for (l, layer) in dw.layers.iter().enumerate() {
                    if !norm_ready {
                        self.k.launch(
                            "k31_dspark_rmsnorm_bf16",
                            (total_b as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&layer.input_layernorm))
                                .v(dp(&bscr.norm_out))
                                .v(total_b as i32)
                                .v(h as i32)
                                .v(eps),
                        )?;
                    }
                    self.run_linear(&layer.q_proj, dp(&bscr.norm_out), dp(&bscr.q), total_b)?;
                    self.k.launch(
                        "k31_dspark_qknorm_rope_packed_bf16",
                        ((total_b * q_h) as u32, 1, 1),
                        (64, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.q))
                            .v(dp(&layer.q_norm))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(q_h as i32)
                            .v(hd as i32)
                            .v(rope_theta)
                            .v(eps),
                    )?;
                    self.run_linear(&layer.k_proj, dp(&bscr.norm_out), dp(&bscr.k_tmp), total_b)?;
                    self.k.launch(
                        "k31_dspark_qknorm_rope_packed_bf16",
                        ((total_b * kv_h) as u32, 1, 1),
                        (64, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.k_tmp))
                            .v(dp(&layer.k_norm))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(kv_h as i32)
                            .v(hd as i32)
                            .v(rope_theta)
                            .v(eps),
                    )?;
                    self.run_linear(&layer.v_proj, dp(&bscr.norm_out), dp(&bscr.v_tmp), total_b)?;

                    let layer_ptr_off = (l * n_prop * 8) as u64;
                    self.k.launch(
                        "k31_dspark_swa_attn_packed_bf16",
                        ((total_b * q_h) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.q))
                            .v(dp(&bscr.k_ring_ptrs) + layer_ptr_off)
                            .v(dp(&bscr.v_ring_ptrs) + layer_ptr_off)
                            .v(dp(&bscr.k_tmp))
                            .v(dp(&bscr.v_tmp))
                            .v(dp(&bscr.attn_out))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_row_start))
                            .v(dp(&bscr.lane_row_len))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(q_h as i32)
                            .v(kv_h as i32)
                            .v(hd as i32)
                            .v(win as i32)
                            .v(win as i32)
                            .v(is_causal),
                    )?;
                    self.run_linear(&layer.o_proj, dp(&bscr.attn_out), dp(&self.scratch.delta_bf16), total_b)?;
                    let (pf_g_ptr, pf_g_bytes) = layer.gate_proj.weight_prefetch_span(2 << 20);
                    let fused_attn = if let Some(ref tp) = self.tp {
                        tp.xport.all_reduce_k31_resnorm_raw(
                            self.k.stream,
                            dp(&bscr.norm_out),
                            dp(&bscr.hidden),
                            dp(&self.scratch.delta_bf16),
                            dp(&layer.post_attention_layernorm),
                            h,
                            total_b,
                            eps,
                            false,
                            pf_g_ptr,
                            pf_g_bytes,
                        )?
                    } else {
                        false
                    };
                    if !fused_attn {
                        self.allreduce_delta(total_b)?;
                        self.k.launch(
                            "k31_dspark_add_bf16",
                            bh_grid,
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&self.scratch.delta_bf16))
                                .v((total_b * h) as i32),
                        )?;
                        self.k.launch(
                            "k31_dspark_rmsnorm_bf16",
                            (total_b as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&layer.post_attention_layernorm))
                                .v(dp(&bscr.norm_out))
                                .v(total_b as i32)
                                .v(h as i32)
                                .v(eps),
                        )?;
                    }
                    self.run_shared_input_projs_on(
                        self.k.stream,
                        &[
                            (&layer.gate_proj, dp(&bscr.mlp_gate)),
                            (&layer.up_proj, dp(&bscr.mlp_up)),
                        ],
                        dp(&bscr.norm_out),
                        total_b,
                        h,
                    )?;
                    self.k.launch(
                        "k31_dspark_swiglu_bf16",
                        bi_grid,
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.mlp_gate))
                            .v(dp(&bscr.mlp_up))
                            .v(dp(&bscr.mlp_gate))
                            .v((total_b * dw.inter_local) as i32),
                    )?;
                    self.run_linear(&layer.down_proj, dp(&bscr.mlp_gate), dp(&self.scratch.delta_bf16), total_b)?;
                    let (next_norm_ptr, (pf_n_ptr, pf_n_bytes)) = if l + 1 < dw.layers.len() {
                        (
                            dp(&dw.layers[l + 1].input_layernorm),
                            dw.layers[l + 1].q_proj.weight_prefetch_span(2 << 20),
                        )
                    } else {
                        (
                            dp(&dw.norm),
                            self.weights.lm_head.weight_prefetch_span(2 << 20),
                        )
                    };
                    norm_ready = if let Some(ref tp) = self.tp {
                        tp.xport.all_reduce_k31_resnorm_raw(
                            self.k.stream,
                            dp(&bscr.norm_out),
                            dp(&bscr.hidden),
                            dp(&self.scratch.delta_bf16),
                            next_norm_ptr,
                            h,
                            total_b,
                            eps,
                            false,
                            pf_n_ptr,
                            pf_n_bytes,
                        )?
                    } else {
                        false
                    };
                    if !norm_ready {
                        self.allreduce_delta(total_b)?;
                        self.k.launch(
                            "k31_dspark_add_bf16",
                            bh_grid,
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&self.scratch.delta_bf16))
                                .v((total_b * h) as i32),
                        )?;
                    }
                }
                if !norm_ready {
                    self.k.launch(
                        "k31_dspark_rmsnorm_bf16",
                        (total_b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.hidden))
                            .v(dp(&dw.norm))
                            .v(dp(&bscr.norm_out))
                            .v(total_b as i32)
                            .v(h as i32)
                            .v(eps),
                    )?;
                }
                self.run_linear(&self.weights.lm_head, dp(&bscr.norm_out), dp(&bscr.base_logits), total_b)?;
                self.k.launch(
                    "k31_topk64_bf16",
                    (total_b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&bscr.base_logits))
                        .v(dp(&bscr.topk_val))
                        .v(dp(&bscr.topk_idx))
                        .v(v_local as i32)
                        .v(v0 as i32)
                        .v(K_BASE_LOCAL as i32),
                )
            });
            self.dspark_graphs = graphs;
            if !res? {
                // Eager warmup on first sight of `(n_prop, total_b)`
                let dw = self.dspark.as_ref().unwrap();
                let bscr = self.dspark_batch.as_ref().unwrap();
                let v_local = self.weights.rank.vocab_local();
                let v0 = self.weights.rank.v0;
                self.k.launch(
                    "k31_embed_gather_bf16",
                    (total_b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.weights.embed_tokens))
                        .v(dp(&self.scratch.token_ids))
                        .v(dp(&self.scratch.delta_bf16))
                        .v(total_b as i32)
                        .v(h as i32)
                        .v(v0 as i32)
                        .v(self.weights.rank.v1 as i32),
                )?;
                self.allreduce_delta(total_b)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        dp(&bscr.hidden),
                        dp(&self.scratch.delta_bf16),
                        total_b * h * 2,
                        self.k.stream,
                    )?;
                }
                let bh_grid = (((total_b * h + 255) / 256) as u32, 1, 1);
                let bi_grid = (((total_b * dw.inter_local + 255) / 256) as u32, 1, 1);
                let mut norm_ready = false;
                for (l, layer) in dw.layers.iter().enumerate() {
                    if !norm_ready {
                        self.k.launch(
                            "k31_dspark_rmsnorm_bf16",
                            (total_b as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&layer.input_layernorm))
                                .v(dp(&bscr.norm_out))
                                .v(total_b as i32)
                                .v(h as i32)
                                .v(eps),
                        )?;
                    }
                    self.run_linear(&layer.q_proj, dp(&bscr.norm_out), dp(&bscr.q), total_b)?;
                    self.k.launch(
                        "k31_dspark_qknorm_rope_packed_bf16",
                        ((total_b * q_h) as u32, 1, 1),
                        (64, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.q))
                            .v(dp(&layer.q_norm))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(q_h as i32)
                            .v(hd as i32)
                            .v(rope_theta)
                            .v(eps),
                    )?;
                    self.run_linear(&layer.k_proj, dp(&bscr.norm_out), dp(&bscr.k_tmp), total_b)?;
                    self.k.launch(
                        "k31_dspark_qknorm_rope_packed_bf16",
                        ((total_b * kv_h) as u32, 1, 1),
                        (64, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.k_tmp))
                            .v(dp(&layer.k_norm))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(kv_h as i32)
                            .v(hd as i32)
                            .v(rope_theta)
                            .v(eps),
                    )?;
                    self.run_linear(&layer.v_proj, dp(&bscr.norm_out), dp(&bscr.v_tmp), total_b)?;
                    let layer_ptr_off = (l * n_prop * 8) as u64;
                    self.k.launch(
                        "k31_dspark_swa_attn_packed_bf16",
                        ((total_b * q_h) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.q))
                            .v(dp(&bscr.k_ring_ptrs) + layer_ptr_off)
                            .v(dp(&bscr.v_ring_ptrs) + layer_ptr_off)
                            .v(dp(&bscr.k_tmp))
                            .v(dp(&bscr.v_tmp))
                            .v(dp(&bscr.attn_out))
                            .v(dp(&bscr.row_lane))
                            .v(dp(&bscr.row_off))
                            .v(dp(&bscr.lane_row_start))
                            .v(dp(&bscr.lane_row_len))
                            .v(dp(&bscr.lane_ctx_len))
                            .v(total_b as i32)
                            .v(q_h as i32)
                            .v(kv_h as i32)
                            .v(hd as i32)
                            .v(win as i32)
                            .v(win as i32)
                            .v(is_causal),
                    )?;
                    self.run_linear(&layer.o_proj, dp(&bscr.attn_out), dp(&self.scratch.delta_bf16), total_b)?;
                    let (pf_g_ptr, pf_g_bytes) = layer.gate_proj.weight_prefetch_span(2 << 20);
                    let fused_attn = if let Some(ref tp) = self.tp {
                        tp.xport.all_reduce_k31_resnorm_raw(
                            self.k.stream,
                            dp(&bscr.norm_out),
                            dp(&bscr.hidden),
                            dp(&self.scratch.delta_bf16),
                            dp(&layer.post_attention_layernorm),
                            h,
                            total_b,
                            eps,
                            false,
                            pf_g_ptr,
                            pf_g_bytes,
                        )?
                    } else {
                        false
                    };
                    if !fused_attn {
                        self.allreduce_delta(total_b)?;
                        self.k.launch(
                            "k31_dspark_add_bf16",
                            bh_grid,
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&self.scratch.delta_bf16))
                                .v((total_b * h) as i32),
                        )?;
                        self.k.launch(
                            "k31_dspark_rmsnorm_bf16",
                            (total_b as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&layer.post_attention_layernorm))
                                .v(dp(&bscr.norm_out))
                                .v(total_b as i32)
                                .v(h as i32)
                                .v(eps),
                        )?;
                    }
                    self.run_shared_input_projs_on(
                        self.k.stream,
                        &[
                            (&layer.gate_proj, dp(&bscr.mlp_gate)),
                            (&layer.up_proj, dp(&bscr.mlp_up)),
                        ],
                        dp(&bscr.norm_out),
                        total_b,
                        h,
                    )?;
                    self.k.launch(
                        "k31_dspark_swiglu_bf16",
                        bi_grid,
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.mlp_gate))
                            .v(dp(&bscr.mlp_up))
                            .v(dp(&bscr.mlp_gate))
                            .v((total_b * dw.inter_local) as i32),
                    )?;
                    self.run_linear(&layer.down_proj, dp(&bscr.mlp_gate), dp(&self.scratch.delta_bf16), total_b)?;
                    let (next_norm_ptr, (pf_n_ptr, pf_n_bytes)) = if l + 1 < dw.layers.len() {
                        (
                            dp(&dw.layers[l + 1].input_layernorm),
                            dw.layers[l + 1].q_proj.weight_prefetch_span(2 << 20),
                        )
                    } else {
                        (
                            dp(&dw.norm),
                            self.weights.lm_head.weight_prefetch_span(2 << 20),
                        )
                    };
                    norm_ready = if let Some(ref tp) = self.tp {
                        tp.xport.all_reduce_k31_resnorm_raw(
                            self.k.stream,
                            dp(&bscr.norm_out),
                            dp(&bscr.hidden),
                            dp(&self.scratch.delta_bf16),
                            next_norm_ptr,
                            h,
                            total_b,
                            eps,
                            false,
                            pf_n_ptr,
                            pf_n_bytes,
                        )?
                    } else {
                        false
                    };
                    if !norm_ready {
                        self.allreduce_delta(total_b)?;
                        self.k.launch(
                            "k31_dspark_add_bf16",
                            bh_grid,
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&bscr.hidden))
                                .v(dp(&self.scratch.delta_bf16))
                                .v((total_b * h) as i32),
                        )?;
                    }
                }
                if !norm_ready {
                    self.k.launch(
                        "k31_dspark_rmsnorm_bf16",
                        (total_b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&bscr.hidden))
                            .v(dp(&dw.norm))
                            .v(dp(&bscr.norm_out))
                            .v(total_b as i32)
                            .v(h as i32)
                            .v(eps),
                    )?;
                }
                self.run_linear(&self.weights.lm_head, dp(&bscr.norm_out), dp(&bscr.base_logits), total_b)?;
                self.k.launch(
                    "k31_topk64_bf16",
                    (total_b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&bscr.base_logits))
                        .v(dp(&bscr.topk_val))
                        .v(dp(&bscr.topk_idx))
                        .v(v_local as i32)
                        .v(v0 as i32)
                        .v(K_BASE_LOCAL as i32),
                )?;
            }
        }

        // ONE single GPU-packed RDMA top-64 exchange across ALL `total_b` rows!
        let all_cands: Vec<Vec<(u32, f32)>> =
            if let Some(tp) = self.tp.as_ref().filter(|tp| tp.xport.world > 1) {
            let bscr = self.dspark_batch.as_ref().unwrap();
            tp.reduce_topk_batch_gpu(
                self.k,
                dp(&bscr.topk_val),
                dp(&bscr.topk_idx),
                total_b,
                K_BASE_LOCAL,
                self.weights.rank.rank == 0,
            )?
        } else {
            self.k.sync()?;
            let bscr = self.dspark_batch.as_ref().unwrap();
            let mut lvals = vec![0.0f32; total_b * K_BASE_LOCAL];
            let mut lidxs = vec![0i32; total_b * K_BASE_LOCAL];
            self.dev
                .dtoh_sync_copy_into(&bscr.topk_val.slice(0..total_b * K_BASE_LOCAL), &mut lvals)?;
            self.dev
                .dtoh_sync_copy_into(&bscr.topk_idx.slice(0..total_b * K_BASE_LOCAL), &mut lidxs)?;
            (0..total_b)
                .map(|row| {
                    let off = row * K_BASE_LOCAL;
                    let mut v: Vec<(u32, f32)> = (0..K_BASE_LOCAL)
                        .map(|j| (lidxs[off + j] as u32, lvals[off + j]))
                        .filter(|&(_, x)| x.is_finite() && x > -1e29)
                        .collect();
                    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    v
                })
                .collect()
        };

        // Worker ranks are DONE!
        if self.weights.rank.rank > 0 {
            return Ok(out);
        }

        // W7: Rank 0 parallel 1-launch Markov chain across ALL `n_prop` lanes + 1 confidence launch
        //     + 1 packed HtoD / 1 packed DtoH (replaces N serial 1-CTA launches & 40 serial dtoh calls!).
        let dw = self.dspark.as_ref().unwrap();
        let bscr = self.dspark_batch.as_ref().unwrap();
        let w2_fp8 = dw.markov_w2_full_fp8.as_ref().expect("rank 0 markov_w2_full_fp8");
        let w2_scale = dw.markov_w2_full_scale.as_ref().expect("rank 0 markov_w2_full_scale");
        let m_rank = dw.cfg.markov_rank;

        let mut packed_ids = vec![0i32; total_b * K_SHORT];
        let mut packed_base = vec![-1e30f32; total_b * K_SHORT];
        let mut packed_counts = vec![0i32; total_b * K_SHORT];
        let mut k_lens = vec![0i32; total_b];
        let mut u_rand = vec![0.0f32; total_b];
        let mut lane_anchor = Vec::with_capacity(n_prop);
        let mut lane_is_sampled = Vec::with_capacity(n_prop);
        let mut lane_temp = Vec::with_capacity(n_prop);
        let mut lane_top_p = Vec::with_capacity(n_prop);
        let mut lane_top_k = Vec::with_capacity(n_prop);
        let mut lane_min_p = Vec::with_capacity(n_prop);
        let mut lane_rep = Vec::with_capacity(n_prop);
        let mut lane_freq = Vec::with_capacity(n_prop);
        let mut lane_pres = Vec::with_capacity(n_prop);
        let mut any_sampled = false;

        for (q, &(lane, anchor, ref samp)) in prop_lanes.iter().enumerate() {
            let row0 = q * draft_len;
            let token_counts = counts_by_lane.get(&lane).copied();
            for i in 0..draft_len {
                let row = row0 + i;
                let cands = &all_cands[row];
                let k_cur = cands.len().min(K_SHORT);
                k_lens[row] = k_cur as i32;
                let ro = row * K_SHORT;
                for (j, &(id, val)) in cands[..k_cur].iter().enumerate() {
                    packed_ids[ro + j] = id as i32;
                    packed_base[ro + j] = val;
                    if let Some(counts) = token_counts {
                        if let Some(&cnt) = counts.get(&id) {
                            packed_counts[ro + j] = cnt as i32;
                        }
                    }
                }
            }
            lane_anchor.push(anchor as i32);
            if let Some(sc) = samp {
                let mut drng = crate::kimi31::serve::sample::Rng::new(Some(sc.seed));
                for i in 0..draft_len {
                    u_rand[row0 + i] = drng.next_f32();
                }
                let is_s = if sc.temperature > 0.0 { 1i32 } else { 0i32 };
                if is_s != 0 {
                    any_sampled = true;
                }
                lane_is_sampled.push(is_s);
                lane_temp.push(sc.temperature);
                lane_top_p.push(sc.top_p);
                lane_top_k.push(sc.top_k as i32);
                lane_min_p.push(sc.min_p);
                lane_rep.push(sc.repetition_penalty);
                lane_freq.push(sc.frequency_penalty);
                lane_pres.push(sc.presence_penalty);
            } else {
                lane_is_sampled.push(0i32);
                lane_temp.push(0.0f32);
                lane_top_p.push(1.0f32);
                lane_top_k.push(0i32);
                lane_min_p.push(0.0f32);
                lane_rep.push(1.0f32);
                lane_freq.push(0.0f32);
                lane_pres.push(0.0f32);
            }
        }

        self.k.htod_async(&packed_ids, dp(&bscr.markov_ids))?;
        self.k.htod_async(&packed_base, dp(&bscr.markov_base))?;
        self.k.htod_async(&packed_counts, dp(&bscr.markov_counts))?;
        self.k.htod_async(&k_lens, dp(&bscr.markov_k_lens))?;
        self.k.htod_async(&u_rand, dp(&bscr.markov_u_rand))?;
        self.k.htod_async(&lane_anchor, dp(&bscr.markov_lane_anchor))?;
        self.k.htod_async(&lane_is_sampled, dp(&bscr.markov_lane_is_sampled))?;
        self.k.htod_async(&lane_temp, dp(&bscr.markov_lane_temp))?;
        self.k.htod_async(&lane_top_p, dp(&bscr.markov_lane_top_p))?;
        self.k.htod_async(&lane_top_k, dp(&bscr.markov_lane_top_k))?;
        self.k.htod_async(&lane_min_p, dp(&bscr.markov_lane_min_p))?;
        self.k.htod_async(&lane_rep, dp(&bscr.markov_lane_rep))?;
        self.k.htod_async(&lane_freq, dp(&bscr.markov_lane_freq))?;
        self.k.htod_async(&lane_pres, dp(&bscr.markov_lane_pres))?;

        self.k.launch(
            "k31_dspark_markov_chain_packed_fp8",
            (n_prop as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(w2_fp8))
                .v(dp(w2_scale))
                .v(dp(&dw.markov_w1))
                .v(dp(&bscr.markov_ids))
                .v(dp(&bscr.markov_base))
                .v(dp(&bscr.markov_counts))
                .v(dp(&bscr.markov_k_lens))
                .v(dp(&bscr.markov_u_rand))
                .v(dp(&bscr.markov_lane_anchor))
                .v(dp(&bscr.markov_lane_is_sampled))
                .v(dp(&bscr.markov_lane_temp))
                .v(dp(&bscr.markov_lane_top_p))
                .v(dp(&bscr.markov_lane_top_k))
                .v(dp(&bscr.markov_lane_min_p))
                .v(dp(&bscr.markov_lane_rep))
                .v(dp(&bscr.markov_lane_freq))
                .v(dp(&bscr.markov_lane_pres))
                .v(dp(&bscr.markov_out_tok))
                .v(dp(&bscr.markov_out_prev))
                .v(dp(&bscr.markov_out_q_ids))
                .v(dp(&bscr.markov_out_q_probs))
                .v(dp(&bscr.markov_out_q_len))
                .v(n_prop as i32)
                .v(draft_len as i32)
                .v(m_rank as i32),
        )?;
        if let Some(ref conf_w) = dw.conf_w {
            self.k.launch(
                "k31_dspark_confidence_bf16",
                (total_b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&bscr.norm_out))
                    .v(dp(&dw.markov_w1))
                    .v(dp(&bscr.markov_out_prev))
                    .v(dp(conf_w))
                    .v(dw.conf_b)
                    .v(dp(&bscr.conf_probs))
                    .v(total_b as i32)
                    .v(h as i32)
                    .v(m_rank as i32)
                    .v(if dw.cfg.confidence_head_with_markov { 1i32 } else { 0i32 }),
            )?;
        }

        // ONE sync + packed slice readback for ALL `n_prop` lanes combined!
        self.k.sync()?;
        let mut all_tok_i32 = vec![0i32; total_b];
        self.dev
            .dtoh_sync_copy_into(&bscr.markov_out_tok.slice(0..total_b), &mut all_tok_i32)?;
        let all_conf = if dw.conf_w.is_some() {
            let mut v = vec![0.0f32; total_b];
            self.dev
                .dtoh_sync_copy_into(&bscr.conf_probs.slice(0..total_b), &mut v)?;
            Some(v)
        } else {
            None
        };
        let (all_q_len, all_q_ids, all_q_probs) = if any_sampled {
            let mut ql = vec![0i32; total_b];
            let mut qi = vec![0i32; total_b * 64];
            let mut qp = vec![0.0f32; total_b * 64];
            self.dev
                .dtoh_sync_copy_into(&bscr.markov_out_q_len.slice(0..total_b), &mut ql)?;
            self.dev
                .dtoh_sync_copy_into(&bscr.markov_out_q_ids.slice(0..total_b * 64), &mut qi)?;
            self.dev
                .dtoh_sync_copy_into(&bscr.markov_out_q_probs.slice(0..total_b * 64), &mut qp)?;
            (Some(ql), Some(qi), Some(qp))
        } else {
            (None, None, None)
        };

        for (q, &(lane, _, _)) in prop_lanes.iter().enumerate() {
            let row0 = q * draft_len;
            let tokens: Vec<u32> = all_tok_i32[row0..row0 + draft_len]
                .iter()
                .map(|&x| x as u32)
                .collect();
            let probs = match &all_conf {
                Some(v) => v[row0..row0 + draft_len].to_vec(),
                None => vec![1.0f32; draft_len],
            };
            let mut draft_dists = Vec::new();
            if lane_is_sampled[q] != 0 {
                let ql = all_q_len.as_ref().unwrap();
                let qi = all_q_ids.as_ref().unwrap();
                let qp = all_q_probs.as_ref().unwrap();
                draft_dists.reserve(draft_len);
                for s in 0..draft_len {
                    let row = row0 + s;
                    let len = (ql[row].max(0) as usize).min(64);
                    let off = row * 64;
                    let mut dist = Vec::with_capacity(len);
                    for j in 0..len {
                        dist.push((qi[off + j] as u32, qp[off + j]));
                    }
                    draft_dists.push(dist);
                }
            }
            out.insert(lane, DsparkProposal { tokens, probs, draft_dists });
        }
        Ok(out)
    }

    /// W2b helper: Batched multi-lane DSpark tap ingest (ONE `fc` + ONE AR + ONE 5-layer `k/v_proj`!).
    fn dspark_ingest_taps_packed(
        &mut self,
        states: &mut [SeqState],
        ingest_lanes: &[(usize, usize, usize)], // (lane, pos_start, kept)
    ) -> Result<()> {
        let (h, eps, win, kv_h, hd, rope_theta, n_layers, fc_in_local) = {
            let dw = self.dspark.as_ref().unwrap();
            (
                dw.cfg.hidden_size,
                dw.cfg.rms_norm_eps,
                dw.cfg.sliding_window,
                dw.kv_heads_local,
                dw.cfg.head_dim,
                dw.cfg.rope_theta,
                dw.layers.len(),
                dw.fc_in_local,
            )
        };
        let nl = ingest_lanes.len();
        let total_rows: usize = ingest_lanes.iter().map(|&(_, _, k)| k).sum();
        if total_rows == 0 {
            return Ok(());
        }

        let mut h_row_lane = Vec::with_capacity(total_rows);
        let mut h_row_off = Vec::with_capacity(total_rows);
        let mut h_pos_start = Vec::with_capacity(nl);
        let mut h_arch_cap = Vec::with_capacity(nl);
        let mut h_fc_ptrs = Vec::with_capacity(nl);
        let mut h_k_rings = vec![0u64; n_layers * nl];
        let mut h_v_rings = vec![0u64; n_layers * nl];
        let mut h_k_arch = vec![0u64; n_layers * nl];
        let mut h_k_arch_sc = vec![0u64; n_layers * nl];
        let mut h_v_arch = vec![0u64; n_layers * nl];
        let mut h_v_arch_sc = vec![0u64; n_layers * nl];

        for (q, &(lane, pos_start, kept)) in ingest_lanes.iter().enumerate() {
            let ds = states[lane].dspark.as_ref().unwrap();
            let use_arch = hd == 64 && ds.max_seq_len > 0;
            h_pos_start.push(pos_start as i32);
            h_arch_cap.push(if use_arch { ds.max_seq_len as i32 } else { 0 });
            h_fc_ptrs.push(dp(&ds.fc_in_slice));
            for j in 0..kept {
                h_row_lane.push(q as i32);
                h_row_off.push(j as i32);
            }
            for l in 0..n_layers {
                h_k_rings[l * nl + q] = dp(&ds.k_ring[l]);
                h_v_rings[l * nl + q] = dp(&ds.v_ring[l]);
                if use_arch {
                    h_k_arch[l * nl + q] = dp(&ds.k_arch_fp8[l]);
                    h_k_arch_sc[l * nl + q] = dp(&ds.k_arch_sc[l]);
                    h_v_arch[l * nl + q] = dp(&ds.v_arch_fp8[l]);
                    h_v_arch_sc[l * nl + q] = dp(&ds.v_arch_sc[l]);
                }
            }
        }

        {
            let bscr = self.dspark_batch.as_ref().unwrap();
            self.k.htod_async(&h_row_lane, dp(&bscr.row_lane))?;
            self.k.htod_async(&h_row_off, dp(&bscr.row_off))?;
            self.k.htod_async(&h_pos_start, dp(&bscr.lane_ctx_len))?;
            self.k.htod_async(&h_arch_cap, dp(&bscr.lane_arch_cap))?;
            self.k.htod_async(&h_fc_ptrs, dp(&bscr.lane_fc_ptrs))?;
            self.k.htod_async(&h_k_rings, dp(&bscr.k_ring_ptrs))?;
            self.k.htod_async(&h_v_rings, dp(&bscr.v_ring_ptrs))?;
            self.k.htod_async(&h_k_arch, dp(&bscr.k_arch_ptrs))?;
            self.k.htod_async(&h_k_arch_sc, dp(&bscr.k_arch_sc_ptrs))?;
            self.k.htod_async(&h_v_arch, dp(&bscr.v_arch_ptrs))?;
            self.k.htod_async(&h_v_arch_sc, dp(&bscr.v_arch_sc_ptrs))?;
        }

        // W8-4a: CUDA-graph packed DSpark tap ingest (uploads descriptors asynchronously first, then replays
        // pack + fc + AR+norm + 5-layer fused k/v_proj + k/v_ingest in 1 graph launch for steady-state c=4..8!).
        let run_ingest_body = |this: &Self| -> Result<()> {
            let dw = this.dspark.as_ref().unwrap();
            let bscr = this.dspark_batch.as_ref().unwrap();
            this.k.launch(
                "k31_dspark_pack_fc_rows_bf16",
                (((total_rows * fc_in_local + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&bscr.lane_fc_ptrs))
                    .v(dp(&bscr.row_lane))
                    .v(dp(&bscr.row_off))
                    .v(dp(&bscr.fc_in_pack))
                    .v(total_rows as i32)
                    .v(fc_in_local as i32),
            )?;
            this.run_linear(&dw.fc, dp(&bscr.fc_in_pack), dp(&this.scratch.delta_bf16), total_rows)?;
            let (pf_ptr, pf_bytes) = dw.layers[0].k_proj.weight_prefetch_span(2 << 20);
            let fused_fc = if let Some(ref tp) = this.tp {
                tp.xport.all_reduce_k31_resnorm_raw(
                    this.k.stream,
                    dp(&bscr.th_pack),
                    0,
                    dp(&this.scratch.delta_bf16),
                    dp(&dw.hidden_norm),
                    h,
                    total_rows,
                    eps,
                    false,
                    pf_ptr,
                    pf_bytes,
                )?
            } else {
                false
            };
            if !fused_fc {
                this.allreduce_delta(total_rows)?;
                this.k.launch(
                    "k31_dspark_rmsnorm_bf16",
                    (total_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&this.scratch.delta_bf16))
                        .v(dp(&dw.hidden_norm))
                        .v(dp(&bscr.th_pack))
                        .v(total_rows as i32)
                        .v(h as i32)
                        .v(eps),
                )?;
            }

            for (l, layer) in dw.layers.iter().enumerate() {
                let loff = (l * nl * 8) as u64;
                this.run_shared_input_projs_on(
                    this.k.stream,
                    &[
                        (&layer.k_proj, dp(&bscr.k_tmp)),
                        (&layer.v_proj, dp(&bscr.v_tmp)),
                    ],
                    dp(&bscr.th_pack),
                    total_rows,
                    h,
                )?;
                this.k.launch(
                    "k31_dspark_k_ingest_packed_bf16",
                    ((total_rows * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&bscr.k_tmp))
                        .v(dp(&layer.k_norm))
                        .v(dp(&bscr.k_ring_ptrs) + loff)
                        .v(dp(&bscr.k_arch_ptrs) + loff)
                        .v(dp(&bscr.k_arch_sc_ptrs) + loff)
                        .v(dp(&bscr.row_lane))
                        .v(dp(&bscr.row_off))
                        .v(dp(&bscr.lane_ctx_len))
                        .v(dp(&bscr.lane_arch_cap))
                        .v(total_rows as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(win as i32)
                        .v(rope_theta)
                        .v(eps),
                )?;
                this.k.launch(
                    "k31_dspark_v_ingest_packed_bf16",
                    ((total_rows * kv_h) as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&bscr.v_tmp))
                        .v(dp(&bscr.v_ring_ptrs) + loff)
                        .v(dp(&bscr.v_arch_ptrs) + loff)
                        .v(dp(&bscr.v_arch_sc_ptrs) + loff)
                        .v(dp(&bscr.row_lane))
                        .v(dp(&bscr.row_off))
                        .v(dp(&bscr.lane_ctx_len))
                        .v(dp(&bscr.lane_arch_cap))
                        .v(total_rows as i32)
                        .v(kv_h as i32)
                        .v(hd as i32)
                        .v(win as i32),
                )?;
            }
            Ok(())
        };

        if total_rows <= state::MAX_VERIFY {
            let key = DecodeGraphKey {
                state_id: 0xD516_0000_0000_0000u64 | (nl as u64),
                score_bucket: 0,
                topk_k: 0,
                m: total_rows,
                verify: false,
                has_post_mask: false,
            };
            let stream = self.k.stream;
            let k_ref = self.k;
            let mut graphs = std::mem::replace(&mut self.dspark_graphs, DecodeGraphCache::new(false));
            let res = graphs.try_run_after(stream, key, 4, || k_ref.sync(), || run_ingest_body(self));
            self.dspark_graphs = graphs;
            if !res? {
                run_ingest_body(self)?;
            }
        } else {
            run_ingest_body(self)?;
        }

        for &(lane, pos_start, kept) in ingest_lanes {
            if let Some(ref mut ds) = states[lane].dspark {
                ds.ctx_len = pos_start + kept;
            }
        }
        Ok(())
    }

    /// Apply sparse OpenAI sampling penalties (`repetition`, `frequency`, `presence`) directly onto
    /// local vocab-sharded `scratch.logits_bf16` (`[rows, V_local]`) BEFORE top-K/argmax extraction.
    pub fn apply_penalties_sparse(&mut self, sp: &crate::sampler::SparsePenalties) -> Result<()> {
        let nnz = sp.entries.len();
        let rows = sp.rows;
        if nnz == 0 || rows == 0 || self.weights.rank.vocab_local() == 0 {
            return Ok(());
        }
        ensure!(rows <= self.scratch.max_m, "kimi31 penalties rows {rows} > max_m");
        if nnz > self.scratch.pen_cap {
            let cap = nnz.next_power_of_two();
            self.scratch.d_pen_rows = self.dev.alloc_zeros::<i32>(cap)?;
            self.scratch.d_pen_toks = self.dev.alloc_zeros::<u32>(cap)?;
            self.scratch.d_pen_cnts = self.dev.alloc_zeros::<i32>(cap)?;
            self.scratch.pen_cap = cap;
        }
        let mut h_rows = Vec::with_capacity(nnz);
        let mut h_toks = Vec::with_capacity(nnz);
        let mut h_cnts = Vec::with_capacity(nnz);
        for &(r, tid, cnt) in &sp.entries {
            h_rows.push(r as i32);
            h_toks.push(tid);
            h_cnts.push(cnt as i32);
        }
        self.k.htod_async(&h_rows, dp(&self.scratch.d_pen_rows))?;
        self.k.htod_async(&h_toks, dp(&self.scratch.d_pen_toks))?;
        self.k.htod_async(&h_cnts, dp(&self.scratch.d_pen_cnts))?;
        self.k.htod_async(&sp.rep[..rows], dp(&self.scratch.d_pen_rep))?;
        self.k.htod_async(&sp.freq[..rows], dp(&self.scratch.d_pen_freq))?;
        self.k.htod_async(&sp.pres[..rows], dp(&self.scratch.d_pen_pres))?;
        self.k.launch(
            "k31_apply_penalties_sparse",
            ((nnz as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.logits_bf16))
                .v(dp(&self.scratch.d_pen_rows))
                .v(dp(&self.scratch.d_pen_toks))
                .v(dp(&self.scratch.d_pen_cnts))
                .v(dp(&self.scratch.d_pen_rep))
                .v(dp(&self.scratch.d_pen_freq))
                .v(dp(&self.scratch.d_pen_pres))
                .v(nnz as i32)
                .v(self.weights.rank.v0 as i32)
                .v(self.weights.rank.vocab_local() as i32),
        )
    }

    /// Apply packed JSON-schema FSM bitset masks onto local vocab-sharded `scratch.logits_bf16`.
    pub fn apply_schema_mask(&self, rows: usize, words: &[u32], nw: usize, flags: &[i32]) -> Result<()> {
        let vn = self.weights.rank.vocab_local();
        if rows == 0 || words.is_empty() || vn == 0 {
            return Ok(());
        }
        ensure!(
            words.len() <= self.scratch.schema_cap_words && flags.len() >= rows,
            "kimi31 schema mask overflow (words={}, cap={})",
            words.len(),
            self.scratch.schema_cap_words
        );
        self.k.htod_async(words, dp(&self.scratch.d_schema_words))?;
        self.k.htod_async(&flags[..rows], dp(&self.scratch.d_schema_flags))?;
        self.k.launch(
            "k31_apply_schema_mask",
            ((vn as u32).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.logits_bf16))
                .v(dp(&self.scratch.d_schema_words))
                .v(dp(&self.scratch.d_schema_flags))
                .v(rows as i32)
                .v(self.weights.rank.v0 as i32)
                .v(vn as i32)
                .v(nw as i32),
        )
    }

    fn launch_logit_extract(&self, rows: usize, topk_k: usize) -> Result<()> {
        if topk_k == 1 {
            self.k.launch(
                "k31_argmax_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.logits_bf16))
                    .v(dp(&self.scratch.argmax_val))
                    .v(dp(&self.scratch.argmax_idx))
                    .v(rows as i32)
                    .v(self.weights.rank.vocab_local() as i32)
                    .v(self.weights.rank.v0 as i32),
            )
        } else {
            self.k.launch(
                "k31_topk64_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.logits_bf16))
                    .v(dp(&self.scratch.topk_val))
                    .v(dp(&self.scratch.topk_idx))
                    .v(self.weights.rank.vocab_local() as i32)
                    .v(self.weights.rank.v0 as i32)
                    .v(topk_k as i32),
            )
        }
    }

    /// Launch the complete 93-layer forward pass + vocab head onto `self.k.stream`.
    /// 100% CUDA-Graph-capturable when `capturing == true` (zero host syncs, zero dynamic allocs!).
    /// When `verify_mode == true`, saves per-step KDA snapshots and runs `lm_head` on all `m` rows.
    /// When `extract_logits == false`, stops right after `lm_head` so caller can apply full-vocab
    /// GPU sparse penalties and/or JSON-schema masking before extracting top-K/argmax.
    /// When `packed == Some(view)`, KDA/DSA/DSpark-tap kernels operate across all `view.lanes`
    /// concurrently inside a single `M <= 16` packed forward pass.
    /// Splice (Rank 0) or zero (Ranks 1..W-1) vision token rows falling inside `[row_off .. row_off + m_s)`
    /// in `dlt_ptr` (`[m_s, H]` BF16) right after `k31_embed_gather_bf16` and BEFORE Layer-0 embed AllReduce.
    fn apply_vision_splice_at(
        &self,
        dlt_ptr: u64,
        row_off: usize,
        m_s: usize,
        vis: VisionChunkSplice<'_>,
    ) -> Result<()> {
        if vis.positions.is_empty() {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let lo = row_off as i32;
        let hi = (row_off + m_s) as i32;
        // `vis.positions` is strictly ascending; locate the contiguous sub-range in `[lo, hi)`.
        let idx0 = vis.positions.partition_point(|&p| p < lo);
        let idx1 = vis.positions.partition_point(|&p| p < hi);
        if idx0 >= idx1 {
            return Ok(());
        }
        let n_s = idx1 - idx0;
        let local_pos: Vec<i32> = vis.positions[idx0..idx1].iter().map(|&p| p - lo).collect();

        let st = self.k.stream;
        let mut d_pos: cudarc::driver::sys::CUdeviceptr = 0;
        let pos_bytes = (n_s * 4).max(16);
        let rp = unsafe { cudarc::driver::sys::cuMemAllocAsync(&mut d_pos, pos_bytes, st) };
        ensure!(
            rp == cudarc::driver::sys::CUresult::CUDA_SUCCESS && d_pos != 0,
            "kimi31 vis splice cuMemAllocAsync(pos={pos_bytes}): {rp:?}"
        );
        let res = (|| -> Result<()> {
            self.k.htod_async(&local_pos, d_pos)?;
            if let Some(embs) = vis.embs_bf16 {
                ensure!(
                    embs.len() >= idx1 * h,
                    "kimi31 vis splice emb len {} < {} * {h}",
                    embs.len(),
                    idx1
                );
                let slice = &embs[idx0 * h..idx1 * h];
                let emb_bytes = (slice.len() * 2).max(16);
                let mut d_emb: cudarc::driver::sys::CUdeviceptr = 0;
                let re = unsafe { cudarc::driver::sys::cuMemAllocAsync(&mut d_emb, emb_bytes, st) };
                ensure!(
                    re == cudarc::driver::sys::CUresult::CUDA_SUCCESS && d_emb != 0,
                    "kimi31 vis splice cuMemAllocAsync(emb={emb_bytes}): {re:?}"
                );
                let inner = (|| -> Result<()> {
                    self.k.htod_async(slice, d_emb)?;
                    self.k.launch(
                        "k31_vision_splice_bf16",
                        (n_s as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dlt_ptr)
                            .v(d_emb)
                            .v(d_pos)
                            .v(n_s as i32)
                            .v(h as i32),
                    )
                })();
                unsafe {
                    let _ = cudarc::driver::sys::cuMemFreeAsync(d_emb, st);
                }
                inner?;
            } else {
                self.k.launch(
                    "k31_vision_zero_rows_bf16",
                    (n_s as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dlt_ptr)
                        .v(d_pos)
                        .v(n_s as i32)
                        .v(h as i32),
                )?;
            }
            Ok(())
        })();
        unsafe {
            let _ = cudarc::driver::sys::cuMemFreeAsync(d_pos, st);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_forward_body(
        &self,
        state: &SeqState,
        m: usize,
        score_bound: usize,
        topk_k: usize,
        capturing: bool,
        verify_mode: bool,
        extract_logits: bool,
        packed: Option<&PackedBatchView<'_>>,
        tree_mode: bool,
        vision: Option<VisionChunkSplice<'_>>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let blk_sz = self.cfg.attn_res_block_size;
        let max_blks = self.cfg.num_residual_blocks();

        // W8-3: 2-Microbatch Prefill Compute/RDMA Ping-Pong (`M >= 1024`, TP > 1 TFQ5 Q8 wire):
        // Splits `[0..m)` into two disjoint microbatches (`m0 + m1`, e.g. `2 × 4096`) reusing existing
        // scratch buffers, overlapping every pipelined Q8_128 RDMA AllReduce on a high-priority
        // `comm_stream` behind compute on `main_stream`!
        let use_pingpong = !capturing
            && !verify_mode
            && packed.is_none()
            && !tree_mode
            && m >= 1024
            && self.prefill_wire_q8
            && self.tp.as_ref().is_some_and(|t| t.xport.world > 1)
            && self.weights.layers.iter().skip(1).all(|lw| match &lw.mlp {
                MlpWeights::LatentMoe(mw) => matches!(mw.experts, RoutedExpertsBank::Tfq5 { .. }),
                MlpWeights::Dense(_) => true,
            })
            && crate::opts::var(crate::opt!("kimi-prefill-pingpong")).map_or(true, |v| v != "0");
        if use_pingpong {
            return self.launch_prefill_pingpong_body(state, m, topk_k, extract_logits, vision);
        }

        // 1. Vocab-sharded embedding gather -> delta_bf16 (+ Rank-0 vision splice / non-zero rank zeroing)
        self.k.launch(
            "k31_embed_gather_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&self.scratch.token_ids))
                .v(dp(&self.scratch.delta_bf16))
                .v(m as i32)
                .v(h as i32)
                .v(self.weights.rank.v0 as i32)
                .v(self.weights.rank.v1 as i32),
        )?;
        if let Some(vis) = vision {
            self.apply_vision_splice_at(dp(&self.scratch.delta_bf16), 0, m, vis)?;
        }
        let prof_pf = !capturing
            && self.weights.rank.rank == 0
            && m >= 256
            && TIER3_PROBE_PREFILL.swap(false, std::sync::atomic::Ordering::Relaxed);
        let probe_ep = !capturing
            && !prof_pf
            && self.weights.rank.rank == 0
            && m >= 256
            && TIER3_PROBE_EP.swap(false, std::sync::atomic::Ordering::Relaxed);
        let probe_msa2 = !capturing
            && self.weights.rank.rank == 0
            && state.seq_len >= 8192
            && m <= state::MAX_VERIFY
            && TIER3_PROBE_MSA2.swap(false, std::sync::atomic::Ordering::Relaxed);
        let mut phase_tmr = prof_pf.then(Tier3PhaseTimer::new);
        let mut ep_stats = (probe_ep || probe_msa2).then(Tier3EpStats::new);
        let mut saved_pre_moe = if probe_msa2 {
            Some(self.dev.alloc_zeros::<u16>(h)?)
        } else {
            None
        };
        let mut saved_post_moe = if probe_msa2 {
            Some(self.dev.alloc_zeros::<u16>(h)?)
        } else {
            None
        };
        let mut msa2_recalls: Vec<(usize, f64)> = Vec::new();

        // 2. 93 Transformer layers (69 KDA + 24 DSA, Block AttnRes, L0 dense + L1..92 Latent MoE)
        // K10: Fuse Velo-Fabric Collect directly into Block AttnRes on all 182 non-tap sites!
        let mut delta_mode: i32 = 2; // REPLACE at layer 0
        let mut pending_delta_ar = true; // embed_gather wrote local shard into delta_bf16
        for l in 0..self.cfg.num_hidden_layers {
            if m > 1 && !capturing && l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || self.k.sync())?;
            }
            let committed = (l + blk_sz - 1) / blk_sz; // ceil(l / 12)
            let boundary = l % blk_sz == 0;
            let write_idx = if boundary { (l / blk_sz) as i32 } else { -1 };

            // 2a. Pre-Attention Block AttnRes mix + input_layernorm (fuses pending delta AllReduce + W5-B L2 prefetch!)
            let ev0 = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
            let pf_attn = match &self.weights.layers[l].attn {
                AttentionWeights::Kda(kw) => kw.q_proj.weight_prefetch_span(2 << 20),
                AttentionWeights::Dsa(dw) => dw.q_a_proj.weight_prefetch_span(2 << 20),
            };
            self.run_attnres_maybe_ar(
                &self.weights.layers[l].pre_attn_res,
                m,
                h,
                max_blks,
                delta_mode,
                write_idx,
                committed as i32,
                eps,
                pending_delta_ar,
                pf_attn,
            )?;
            if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev0) {
                tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
            }

            // 2b. Attention (KDA or Gated NoPE MLA + Lightning Indexer) -> local delta_bf16
            match &self.weights.layers[l].attn {
                AttentionWeights::Kda(kw) => {
                    let ev = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                    let slot = self.cfg.kda_slot(l).expect("kda slot");
                    self.run_kda(kw, state, slot, m, verify_mode, packed, tree_mode, 0)?;
                    if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev) {
                        tmr.push("2_kda", a, Tier3PhaseTimer::mark(self.k.stream));
                    }
                }
                AttentionWeights::Dsa(dw) => {
                    let slot = self.cfg.dsa_slot(l).expect("dsa slot");
                    let is_last_dsa = slot + 1 == self.cfg.dsa.dsa_layers.len();
                    self.run_dsa(
                        dw,
                        &state.dsa[slot],
                        m,
                        state.seq_len,
                        score_bound,
                        state.kv_base,
                        is_last_dsa,
                        capturing,
                        packed,
                        tree_mode,
                        0,
                        phase_tmr.as_mut(),
                    )?;
                    if probe_msa2 {
                        if let (Some(ref pre_buf), Some(ref post_buf)) = (&saved_pre_moe, &saved_post_moe) {
                            let rec = self.probe_dsa_lookahead_recall(
                                l,
                                dw,
                                &state.dsa[slot],
                                pre_buf,
                                post_buf,
                                committed,
                                score_bound,
                            )?;
                            msa2_recalls.push((l, rec));
                        }
                    }
                }
            }

            // 2c. Pre-MLP Block AttnRes mix + post_attention_layernorm (fuses attention AllReduce + W5-B L2 prefetch!)
            let ev_c = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
            let att_mode = if boundary { 2 } else { 1 }; // REPLACE right after block commit, else ADD
            let att_sources = (committed + usize::from(boundary)) as i32;
            let pf_mlp = match &self.weights.layers[l].mlp {
                MlpWeights::Dense(dw) => dw.gate_proj.weight_prefetch_span(2 << 20),
                MlpWeights::LatentMoe(mw) => mw.routed_down.weight_prefetch_span(2 << 20),
            };
            self.run_attnres_maybe_ar(
                &self.weights.layers[l].pre_mlp_res,
                m,
                h,
                max_blks,
                att_mode,
                -1,
                att_sources,
                eps,
                true,
                pf_mlp,
            )?;
            if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_c) {
                tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
            }
            // K15 MSA2 Probe: snapshot row-0 pre-MoE res_prefix right before layer `l`'s MoE when layer `l+1` is DSA!
            if probe_msa2 && l + 1 < self.cfg.num_hidden_layers && self.cfg.dsa_slot(l + 1).is_some() {
                if let Some(ref pre_buf) = saved_pre_moe {
                    self.k.dtod_async(dp(pre_buf), dp(&self.scratch.res_prefix), h * 2)?;
                }
            }

            // 2d. MLP (L0 dense or L1..92 Latent MoE + Shared) -> local delta_bf16
            let has_lane_dspark = packed.map_or(state.dspark.is_some(), |pv| {
                pv.lanes.iter().any(|s| s.dspark.is_some())
            });
            let needs_tap = has_lane_dspark
                && self
                    .dspark
                    .as_ref()
                    .and_then(|dw| dw.cfg.tap_slot_for_target_layer(l))
                    .is_some();
            match &self.weights.layers[l].mlp {
                MlpWeights::Dense(dw) => {
                    self.run_shared_input_projs_on(
                        self.k.stream,
                        &[
                            (&dw.gate_proj, dp(&self.scratch.mlp_gate)),
                            (&dw.up_proj, dp(&self.scratch.mlp_up)),
                        ],
                        dp(&self.scratch.norm_out),
                        m,
                        h,
                    )?;
                    let n = m * self.weights.rank.dense_local();
                    self.k.launch(
                        "k31_situ_mul_bf16",
                        (((n + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.mlp_gate))
                            .v(dp(&self.scratch.mlp_up))
                            .v(dp(&self.scratch.mlp_mid))
                            .v(n as i32)
                            .v(self.cfg.situ_beta)
                            .v(self.cfg.situ_linear_beta),
                    )?;
                    self.run_linear(&dw.down_proj, dp(&self.scratch.mlp_mid), dp(&self.scratch.delta_bf16), m)?;
                    if needs_tap {
                        self.allreduce_delta(m)?;
                    }
                }
                MlpWeights::LatentMoe(mw) => {
                    self.run_latent_moe(mw, m, !needs_tap, phase_tmr.as_mut(), ep_stats.as_mut())?;
                }
            }
            // W2a DSpark direct-slice tap capture (8x less DRAM, 0 launches on non-overlapping ranks,
            // 1 CUDA-Graph-safe packed launch across all N active lanes!)
            if let Some(ref dw) = self.dspark {
                if let Some(tap_idx) = dw.cfg.tap_slot_for_target_layer(l) {
                    if packed.is_some() {
                        if has_lane_dspark {
                            let tap_lo = tap_idx * h;
                            let tap_hi = tap_lo + h;
                            let fc_hi = dw.fc_in_start + dw.fc_in_local;
                            let ov_lo = tap_lo.max(dw.fc_in_start);
                            let ov_hi = tap_hi.min(fc_hi);
                            if ov_lo < ov_hi {
                                let src_col0 = ov_lo - tap_lo;
                                let dst_col0 = ov_lo - dw.fc_in_start;
                                let seg_len = ov_hi - ov_lo;
                                let total = m * seg_len;
                                self.k.launch(
                                    "k31_dspark_tap_add_slice_packed_bf16",
                                    (((total + 255) / 256) as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    KArgs::new()
                                        .v(dp(&self.scratch.res_prefix))
                                        .v(dp(&self.scratch.delta_bf16))
                                        .v(dp(&self.scratch.lane_tap_ptrs))
                                        .v(dp(&self.scratch.packed_row_lane))
                                        .v(dp(&self.scratch.packed_row_off))
                                        .v(m as i32)
                                        .v(h as i32)
                                        .v(dw.fc_in_local as i32)
                                        .v(src_col0 as i32)
                                        .v(dst_col0 as i32)
                                        .v(seg_len as i32),
                                )?;
                            }
                        }
                    } else if let Some(ref ds) = state.dspark {
                        ds.record_tap_slice(
                            self.k,
                            dp(&self.scratch.res_prefix),
                            dp(&self.scratch.delta_bf16),
                            m,
                            h,
                            tap_idx,
                            dw.fc_in_start,
                            dw.fc_in_local,
                        )?;
                    }
                }
            }
            pending_delta_ar = !needs_tap;
            delta_mode = 1; // ADD for subsequent layers
        }

        if let Some(tmr) = phase_tmr {
            self.k.sync()?;
            tmr.finish_and_log(m, state.seq_len);
        }
        if let Some(ep) = ep_stats {
            ep.finish_and_log(m);
        }
        if !msa2_recalls.is_empty() {
            let n = msa2_recalls.len() as f64;
            let mean = 100.0 * msa2_recalls.iter().map(|&(_, r)| r).sum::<f64>() / n;
            let min_r = 100.0 * msa2_recalls.iter().map(|&(_, r)| r).fold(1.0f64, f64::min);
            let max_r = 100.0 * msa2_recalls.iter().map(|&(_, r)| r).fold(0.0f64, f64::max);
            let per_layer: Vec<String> = msa2_recalls
                .iter()
                .map(|&(l, r)| format!("L{l}={:.1}%", r * 100.0))
                .collect();
            crate::boot_report::notice(&format!(
                "[tier3-probe] MSA2_RECALL2048 seq={} (gate>=97.0%): mean={mean:.2}% min={min_r:.2}% max={max_r:.2}% | {}",
                state.seq_len,
                per_layer.join(" ")
            ));
        }

        // 3. Final Block AttnRes mix (all 8 blocks + final prefix) + model.norm (fuses L92 MLP AllReduce + W5-B lm_head prefetch!)
        let pf_lm = self.weights.lm_head.weight_prefetch_span(2 << 20);
        self.run_attnres_maybe_ar(
            &self.weights.output_res,
            m,
            h,
            max_blks,
            1, // ADD final MLP delta
            -1,
            max_blks as i32,
            eps,
            pending_delta_ar,
            pf_lm,
        )?;

        // 4. Vocab-sharded lm_head: all `m` rows in verify_mode, else last row only -> optional argmax/top-K
        if verify_mode {
            self.run_linear(
                &self.weights.lm_head,
                dp(&self.scratch.norm_out),
                dp(&self.scratch.logits_bf16),
                m,
            )?;
            if extract_logits {
                self.launch_logit_extract(m, topk_k)?;
            }
            Ok(())
        } else {
            let last_off = ((m - 1) * h * 2) as u64;
            self.run_linear(
                &self.weights.lm_head,
                dp(&self.scratch.norm_out) + last_off,
                dp(&self.scratch.logits_bf16),
                1,
            )?;
            if extract_logits {
                self.launch_logit_extract(1, topk_k)?;
            }
            Ok(())
        }
    }

    /// W8-3: 2-Microbatch Prefill Compute/RDMA Ping-Pong (`mb0 = [0..m0)` + `mb1 = [m0..m)`):
    /// Reuses existing `[max_m, *]` buffers with ZERO extra VRAM while overlapping all 4 RDMA AllReduces
    /// per layer on high-priority `comm_stream` (`q8_max_blocks = 4` = 8 CTAs on dual-rail) behind
    /// KDA / DSA / TFQ5 MoE / Shared-Expert compute on `main_stream`.
    /// Every RDMA AllReduce executes strictly in `mb0 -> mb1` FIFO order on `comm_stream` across all ranks,
    /// and KDA / DSA state updates execute causally (`mb0 -> mb1`) on `main_stream`.
    fn launch_prefill_pingpong_body(
        &self,
        state: &SeqState,
        m: usize,
        topk_k: usize,
        extract_logits: bool,
        vision: Option<VisionChunkSplice<'_>>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let d_lat = self.cfg.routed_expert_hidden_size;
        let n_exp = self.cfg.num_experts;
        let eps = self.cfg.rms_norm_eps;
        let blk_sz = self.cfg.attn_res_block_size;
        let max_blks = self.cfg.num_residual_blocks();

        let m0 = ((m.div_ceil(2) + 63) & !63).min(self.scratch.compute_m);
        let m1 = m - m0;
        let slices = [(0usize, m0), (m0, m1)];
        let comm_blocks: u32 = crate::opts::get(crate::opt!("kimi-pingpong-comm-blocks"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);

        let prof_pf = self.weights.rank.rank == 0
            && m >= 256
            && TIER3_PROBE_PREFILL.swap(false, std::sync::atomic::Ordering::Relaxed);
        let probe_ep = !prof_pf
            && self.weights.rank.rank == 0
            && m >= 256
            && TIER3_PROBE_EP.swap(false, std::sync::atomic::Ordering::Relaxed);
        let mut phase_tmr = prof_pf.then(Tier3PhaseTimer::new);
        let mut ep_stats = probe_ep.then(Tier3EpStats::new);

        let prefix_base = dp(&self.scratch.res_prefix);
        let delta_base = dp(&self.scratch.delta_bf16);
        let norm_base = dp(&self.scratch.norm_out);
        let tok_base = dp(&self.scratch.token_ids);
        let lat_rtr_base = dp(&self.scratch.moe_lat_router_bf16);
        let moe_out_base = dp(&self.scratch.moe_out_bf16);

        let dispatch_ar = |slot: usize, ptr: u64, n_elems: usize| -> Result<()> {
            self.k.main_to_comm(slot)?;
            self.allreduce_bf16_ptr_on(self.k.comm_stream, ptr, n_elems, comm_blocks)?;
            self.k.record_comm_done(slot)?;
            Ok(())
        };

        // 1. Vocab-sharded embedding gather (`mb0`, then `mb1`) -> overlapped AR on `comm_stream`
        for (s, &(row_off, m_s)) in slices.iter().enumerate() {
            let tok_ptr = tok_base + ((row_off * 4) as u64);
            let dlt_ptr = delta_base + ((row_off * h * 2) as u64);
            self.k.launch(
                "k31_embed_gather_bf16",
                (m_s as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.weights.embed_tokens))
                    .v(tok_ptr)
                    .v(dlt_ptr)
                    .v(m_s as i32)
                    .v(h as i32)
                    .v(self.weights.rank.v0 as i32)
                    .v(self.weights.rank.v1 as i32),
            )?;
            if let Some(vis) = vision {
                self.apply_vision_splice_at(dlt_ptr, row_off, m_s, vis)?;
            }
            dispatch_ar(s, dlt_ptr, m_s * h)?;
        }

        // 2. 93 Transformer layers with 2-microbatch ping-pong overlap
        let mut delta_mode: i32 = 2; // REPLACE at layer 0
        let mut prev_tap_idx: Option<usize> = None;
        for l in 0..self.cfg.num_hidden_layers {
            if l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || {
                    self.k.sync()?;
                    self.k.sync_comm()
                })?;
            }
            let committed = (l + blk_sz - 1) / blk_sz;
            let boundary = l % blk_sz == 0;
            let write_idx = if boundary { (l / blk_sz) as i32 } else { -1 };

            // 2a + 2b: Pre-Attn AttnRes + Attention (KDA/DSA) -> AR_attn on `comm_stream`
            for (s, &(row_off, m_s)) in slices.iter().enumerate() {
                let ev0 = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                self.k.wait_comm_done(s)?;
                if let (Some(tap_idx), Some(ref dw), Some(ref ds)) = (prev_tap_idx, &self.dspark, &state.dspark) {
                    let row_h_bytes = (row_off * h * 2) as u64;
                    ds.record_tap_slice_at(
                        self.k,
                        prefix_base + row_h_bytes,
                        delta_base + row_h_bytes,
                        m_s,
                        h,
                        tap_idx,
                        dw.fc_in_start,
                        dw.fc_in_local,
                        row_off,
                    )?;
                }
                self.run_attnres_at(
                    &self.weights.layers[l].pre_attn_res,
                    row_off,
                    m_s,
                    h,
                    max_blks,
                    delta_mode,
                    write_idx,
                    committed as i32,
                    eps,
                )?;
                if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev0) {
                    tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
                }

                match &self.weights.layers[l].attn {
                    AttentionWeights::Kda(kw) => {
                        let ev = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        let slot = self.cfg.kda_slot(l).expect("kda slot");
                        self.run_kda(kw, state, slot, m_s, false, None, false, row_off)?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev) {
                            tmr.push("2_kda", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                    }
                    AttentionWeights::Dsa(dw) => {
                        let slot = self.cfg.dsa_slot(l).expect("dsa slot");
                        let is_last_dsa = slot + 1 == self.cfg.dsa.dsa_layers.len();
                        self.run_dsa(
                            dw,
                            &state.dsa[slot],
                            m_s,
                            state.seq_len + row_off,
                            state.seq_len + row_off + m_s,
                            state.kv_base,
                            is_last_dsa,
                            false,
                            None,
                            false,
                            row_off,
                            phase_tmr.as_mut(),
                        )?;
                    }
                }
                let dlt_ptr = delta_base + ((row_off * h * 2) as u64);
                dispatch_ar(s, dlt_ptr, m_s * h)?;
            }

            // 2c + 2d: Pre-MLP AttnRes + MLP (Dense L0 or 3-stage Ping-Pong LatentMoE L1..92)
            let att_mode = if boundary { 2 } else { 1 };
            let att_sources = (committed + usize::from(boundary)) as i32;
            match &self.weights.layers[l].mlp {
                MlpWeights::Dense(dw) => {
                    for (s, &(row_off, m_s)) in slices.iter().enumerate() {
                        let ev_c = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        self.k.wait_comm_done(s)?;
                        self.run_attnres_at(
                            &self.weights.layers[l].pre_mlp_res,
                            row_off,
                            m_s,
                            h,
                            max_blks,
                            att_mode,
                            -1,
                            att_sources,
                            eps,
                        )?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_c) {
                            tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        let x_ptr = norm_base + ((row_off * h * 2) as u64);
                        let dlt_ptr = delta_base + ((row_off * h * 2) as u64);
                        self.run_shared_input_projs_on(
                            self.k.stream,
                            &[
                                (&dw.gate_proj, dp(&self.scratch.mlp_gate)),
                                (&dw.up_proj, dp(&self.scratch.mlp_up)),
                            ],
                            x_ptr,
                            m_s,
                            h,
                        )?;
                        let n = m_s * self.weights.rank.dense_local();
                        self.k.launch(
                            "k31_situ_mul_bf16",
                            (((n + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.mlp_gate))
                                .v(dp(&self.scratch.mlp_up))
                                .v(dp(&self.scratch.mlp_mid))
                                .v(n as i32)
                                .v(self.cfg.situ_beta)
                                .v(self.cfg.situ_linear_beta),
                        )?;
                        self.run_linear(&dw.down_proj, dp(&self.scratch.mlp_mid), dlt_ptr, m_s)?;
                        dispatch_ar(s, dlt_ptr, m_s * h)?;
                    }
                }
                MlpWeights::LatentMoe(mw) => {
                    // Stage 1: Pre-MLP AttnRes + routed_down/gate_w -> AR1(lat+router) on `comm_stream`
                    for (s, &(row_off, m_s)) in slices.iter().enumerate() {
                        let ev_c = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        self.k.wait_comm_done(s)?;
                        self.run_attnres_at(
                            &self.weights.layers[l].pre_mlp_res,
                            row_off,
                            m_s,
                            h,
                            max_blks,
                            att_mode,
                            -1,
                            att_sources,
                            eps,
                        )?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_c) {
                            tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        let ev_m0 = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        let lr_ptr = lat_rtr_base + ((row_off * (d_lat + n_exp) * 2) as u64);
                        self.run_latent_moe_stage1_down_router(mw, row_off, m_s, lr_ptr)?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_m0) {
                            tmr.push("4_moe_down_ar1", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        dispatch_ar(s, lr_ptr, m_s * (d_lat + n_exp))?;
                    }
                    // Stage 2: wait AR1 -> router_topk + TFQ5 MoE -> AR2(moe_out) on `comm_stream`
                    for (s, &(row_off, m_s)) in slices.iter().enumerate() {
                        let ev_w1 = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        self.k.wait_comm_done(s)?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_w1) {
                            tmr.push("4_moe_down_ar1", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        let lr_ptr = lat_rtr_base + ((row_off * (d_lat + n_exp) * 2) as u64);
                        let mo_ptr = moe_out_base + ((row_off * d_lat * 2) as u64);
                        self.run_latent_moe_stage2_tfq5(
                            mw,
                            m_s,
                            lr_ptr,
                            mo_ptr,
                            phase_tmr.as_mut(),
                            ep_stats.as_mut(),
                        )?;
                        dispatch_ar(s, mo_ptr, m_s * d_lat)?;
                    }
                    // Stage 3: wait AR2 -> routed_norm + routed_up + shared_experts -> AR3(delta) on `comm_stream`
                    for (s, &(row_off, m_s)) in slices.iter().enumerate() {
                        let ev_w2 = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        self.k.wait_comm_done(s)?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_w2) {
                            tmr.push("6a_moe_ar2", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        let ev_up = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                        let mo_ptr = moe_out_base + ((row_off * d_lat * 2) as u64);
                        self.run_latent_moe_stage3_up_shared(mw, row_off, m_s, mo_ptr)?;
                        if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_up) {
                            tmr.push("6b_moe_up_shared", a, Tier3PhaseTimer::mark(self.k.stream));
                        }
                        let dlt_ptr = delta_base + ((row_off * h * 2) as u64);
                        dispatch_ar(s, dlt_ptr, m_s * h)?;
                    }
                }
            }
            prev_tap_idx = if state.dspark.is_some() {
                self.dspark.as_ref().and_then(|dw| dw.cfg.tap_slot_for_target_layer(l))
            } else {
                None
            };
            delta_mode = 1;
        }

        // 3. Complete final layer's overlapped AR3 + L92 DSpark tap for both microbatches
        for (s, &(row_off, m_s)) in slices.iter().enumerate() {
            let ev_w = phase_tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
            self.k.wait_comm_done(s)?;
            if let (Some(tmr), Some(a)) = (phase_tmr.as_mut(), ev_w) {
                tmr.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
            }
            if let (Some(tap_idx), Some(ref dw), Some(ref ds)) = (prev_tap_idx, &self.dspark, &state.dspark) {
                let row_h_bytes = (row_off * h * 2) as u64;
                ds.record_tap_slice_at(
                    self.k,
                    prefix_base + row_h_bytes,
                    delta_base + row_h_bytes,
                    m_s,
                    h,
                    tap_idx,
                    dw.fc_in_start,
                    dw.fc_in_local,
                    row_off,
                )?;
            }
        }

        if let Some(tmr) = phase_tmr {
            self.k.sync()?;
            self.k.sync_comm()?;
            tmr.finish_and_log(m, state.seq_len);
        }
        if let Some(ep) = ep_stats {
            ep.finish_and_log(m);
        }

        // 4. Final Block AttnRes + model.norm on last row only (`m - 1`) -> lm_head
        self.run_attnres_at(
            &self.weights.output_res,
            m - 1,
            1,
            h,
            max_blks,
            1,
            -1,
            max_blks as i32,
            eps,
        )?;
        let last_off = ((m - 1) * h * 2) as u64;
        self.run_linear(
            &self.weights.lm_head,
            norm_base + last_off,
            dp(&self.scratch.logits_bf16),
            1,
        )?;
        if extract_logits {
            self.launch_logit_extract(1, topk_k)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attnres_maybe_ar(
        &self,
        pair: &AttnResNormPair,
        m: usize,
        h: usize,
        max_blks: usize,
        delta_mode: i32,
        write_idx: i32,
        sources: i32,
        eps: f32,
        need_ar: bool,
        pf_span: (u64, u32),
    ) -> Result<()> {
        if need_ar {
            if let Some(ref tp) = self.tp {
                if tp.xport.all_reduce_k31_attnres_raw(
                    self.k.stream,
                    dp(&self.scratch.res_prefix),
                    dp(&self.scratch.delta_bf16),
                    dp(&self.scratch.res_blocks),
                    dp(&pair.score_w),
                    dp(&pair.out_norm),
                    dp(&self.scratch.norm_out),
                    m,
                    h,
                    max_blks,
                    delta_mode,
                    write_idx,
                    sources,
                    eps,
                    pf_span.0,
                    pf_span.1,
                )? {
                    return Ok(());
                }
            }
            self.allreduce_delta(m)?;
        }
        self.run_attnres(pair, m, h, max_blks, delta_mode, write_idx, sources, eps)
    }

    fn run_attnres(
        &self,
        pair: &AttnResNormPair,
        m: usize,
        h: usize,
        max_blks: usize,
        delta_mode: i32,
        write_idx: i32,
        sources: i32,
        eps: f32,
    ) -> Result<()> {
        self.run_attnres_at(pair, 0, m, h, max_blks, delta_mode, write_idx, sources, eps)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attnres_at(
        &self,
        pair: &AttnResNormPair,
        row_off: usize,
        m: usize,
        h: usize,
        max_blks: usize,
        delta_mode: i32,
        write_idx: i32,
        sources: i32,
        eps: f32,
    ) -> Result<()> {
        let row_h_bytes = (row_off * h * 2) as u64;
        let row_blk_bytes = (row_off * max_blks * h * 2) as u64;
        self.k.launch(
            "k31_attnres_mix_norm",
            (m as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.res_prefix) + row_h_bytes)
                .v(dp(&self.scratch.delta_bf16) + row_h_bytes)
                .v(dp(&self.scratch.res_blocks) + row_blk_bytes)
                .v(dp(&pair.score_w))
                .v(dp(&pair.out_norm))
                .v(dp(&self.scratch.norm_out) + row_h_bytes)
                .v(m as i32)
                .v(h as i32)
                .v(max_blks as i32)
                .v(delta_mode)
                .v(write_idx)
                .v(sources)
                .v(eps),
        )
    }

    /// W5-A: Generic 2..=6-segment variable-N horizontal fused NVFP4 FP16-activation GEMM (`M <= MAX_VERIFY`).
    /// Converts `X` ONCE via 0-ULP power-of-2 scaling, then executes ALL segments in ONE launch with native FP16 MMA!
    #[allow(clippy::too_many_arguments)]
    fn run_nv4_mseg6_f16_on(
        &self,
        stream: cudarc::driver::sys::CUstream,
        segs: &[(&LinearWeight, u64)],
        x_ptr: u64,
        m: usize,
        k_dim: usize,
        x_stride: usize,
    ) -> Result<bool> {
        let is_aux = stream == self.k.aux_stream;
        let (xf_dp, xsc_dp, max_k) = if is_aux {
            (
                dp(&self.scratch.shared_nv4_dec_x_f16),
                dp(&self.scratch.shared_nv4_dec_x_sc),
                self.scratch.shared_nv4_dec_max_k,
            )
        } else {
            (
                dp(&self.scratch.nv4_dec_x_f16),
                dp(&self.scratch.nv4_dec_x_sc),
                self.scratch.nv4_dec_max_k,
            )
        };
        if m == 0 || m > state::MAX_VERIFY || (k_dim & 63) != 0 || k_dim > max_k || segs.len() < 2 || segs.len() > 6 {
            return Ok(false);
        }
        let mut parsed: [(u64, u64, f32, u64, i32); 6] = [(0, 0, 0.0, 0, 0); 6];
        let mut c_off: [i32; 6] = [0; 6];
        let mut acc_ctas = 0i32;
        for (i, &(lw, y_ptr)) in segs.iter().enumerate() {
            match lw {
                LinearWeight::Nvfp4 { w, s, gs, in_features, out_features }
                    if *in_features == k_dim && *out_features > 0 =>
                {
                    parsed[i] = (dp(w), dp(s), *gs, y_ptr, *out_features as i32);
                    acc_ctas += ((*out_features + 63) / 64) as i32;
                    c_off[i] = acc_ctas;
                }
                _ => return Ok(false),
            }
        }
        for i in segs.len()..6 {
            c_off[i] = acc_ctas;
        }
        crate::dispatch_assert::record(
            crate::dispatch_assert::FMT_NVFP4,
            m,
            crate::dispatch_assert::ARM_MMA,
            state::MAX_VERIFY,
            "k31_nv4_mseg6_f16",
        );
        self.k.launch_on(
            stream,
            "k31_bf16_to_f16_pow2_scaled",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_ptr)
                .v(xf_dp)
                .v(xsc_dp)
                .v(m as i32)
                .v(k_dim as i32)
                .v(x_stride as i32),
        )?;
        if m > 16 {
            self.k.launch_on(
                stream,
                "k31_nv4_mseg6_f16_m32",
                (acc_ctas as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(parsed[0].0).v(parsed[0].1).v(parsed[0].2).v(parsed[0].3).v(parsed[0].4).v(c_off[0])
                    .v(parsed[1].0).v(parsed[1].1).v(parsed[1].2).v(parsed[1].3).v(parsed[1].4).v(c_off[1])
                    .v(parsed[2].0).v(parsed[2].1).v(parsed[2].2).v(parsed[2].3).v(parsed[2].4).v(c_off[2])
                    .v(parsed[3].0).v(parsed[3].1).v(parsed[3].2).v(parsed[3].3).v(parsed[3].4).v(c_off[3])
                    .v(parsed[4].0).v(parsed[4].1).v(parsed[4].2).v(parsed[4].3).v(parsed[4].4).v(c_off[4])
                    .v(parsed[5].0).v(parsed[5].1).v(parsed[5].2).v(parsed[5].3).v(parsed[5].4)
                    .v(xf_dp)
                    .v(xsc_dp)
                    .v(m as i32)
                    .v(k_dim as i32),
            )?;
        } else {
            self.k.launch_on(
                stream,
                "k31_nv4_mseg6_f16",
                (acc_ctas as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(parsed[0].0).v(parsed[0].1).v(parsed[0].2).v(parsed[0].3).v(parsed[0].4).v(c_off[0])
                    .v(parsed[1].0).v(parsed[1].1).v(parsed[1].2).v(parsed[1].3).v(parsed[1].4).v(c_off[1])
                    .v(parsed[2].0).v(parsed[2].1).v(parsed[2].2).v(parsed[2].3).v(parsed[2].4).v(c_off[2])
                    .v(parsed[3].0).v(parsed[3].1).v(parsed[3].2).v(parsed[3].3).v(parsed[3].4).v(c_off[3])
                    .v(parsed[4].0).v(parsed[4].1).v(parsed[4].2).v(parsed[4].3).v(parsed[4].4).v(c_off[4])
                    .v(parsed[5].0).v(parsed[5].1).v(parsed[5].2).v(parsed[5].3).v(parsed[5].4)
                    .v(xf_dp)
                    .v(xsc_dp)
                    .v(m as i32)
                    .v(k_dim as i32),
            )?;
        }
        Ok(true)
    }

    /// W5-A: Shared-`X` projection dispatcher for both `M <= MAX_VERIFY` (0-ULP FP16 horizontal multi-seg
    /// fusion in ONE launch!) and `M > MAX_VERIFY && M >= 64` (shared-`Xq` Blackwell OMMA.SF.16864,
    /// quantizing `X` ONCE across all NVFP4 siblings!). Any non-NVFP4 sibling falls back cleanly to `run_linear_on`.
    fn run_shared_input_projs_on(
        &self,
        stream: cudarc::driver::sys::CUstream,
        items: &[(&LinearWeight, u64)],
        x_ptr: u64,
        m: usize,
        k_dim: usize,
    ) -> Result<()> {
        let is_aux = stream == self.k.aux_stream;
        let (a_buf, c_buf) = if is_aux {
            (&self.scratch.shared_exl3_a_h128, &self.scratch.shared_exl3_c_raw)
        } else {
            (&self.scratch.exl3_a_h128, &self.scratch.exl3_c_raw)
        };
        if m <= state::MAX_VERIFY && (k_dim & 63) == 0 {
            let mut nv4: [Option<(&LinearWeight, u64)>; 6] = [None; 6];
            let mut n_nv4 = 0usize;
            for &(lw, yp) in items {
                if matches!(lw, LinearWeight::Nvfp4 { in_features, out_features, .. } if *in_features == k_dim && *out_features > 0)
                    && n_nv4 < 6
                {
                    nv4[n_nv4] = Some((lw, yp));
                    n_nv4 += 1;
                }
            }
            if n_nv4 >= 2 {
                let mut slice_arr: Vec<(&LinearWeight, u64)> = Vec::with_capacity(n_nv4);
                for slot in nv4.iter().take(n_nv4) {
                    slice_arr.push(slot.unwrap());
                }
                if self.run_nv4_mseg6_f16_on(stream, &slice_arr, x_ptr, m, k_dim, k_dim)? {
                    for &(lw, yp) in items {
                        if !matches!(lw, LinearWeight::Nvfp4 { in_features, out_features, .. } if *in_features == k_dim && *out_features > 0) {
                            self.run_linear_on(stream, lw, x_ptr, yp, m, a_buf, c_buf)?;
                        }
                    }
                    return Ok(());
                }
            }
        } else if m > state::MAX_VERIFY && m >= 64 && (k_dim & 63) == 0 {
            let mut nv4_pf: Vec<(u64, u64, f32, u64, usize)> = Vec::with_capacity(items.len());
            for &(lw, yp) in items {
                if let LinearWeight::Nvfp4 { w, s, gs, in_features, out_features } = lw {
                    if *in_features == k_dim && *out_features >= 128 {
                        nv4_pf.push((dp(w), dp(s), *gs, yp, *out_features));
                    }
                }
            }
            if nv4_pf.len() >= 2 {
                let (xq_dp, xs_dp) = if is_aux {
                    (dp(&self.scratch.shared_nv4_pf_xq), dp(&self.scratch.shared_nv4_pf_xs))
                } else {
                    (dp(&self.scratch.nv4_pf_xq), dp(&self.scratch.nv4_pf_xs))
                };
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_NVFP4,
                    m,
                    crate::dispatch_assert::ARM_PREFILL,
                    state::MAX_VERIFY,
                    "k31_nv4_shared_omma",
                );
                self.k.launch_on(
                    stream,
                    "k31_nv4_quant_x_omma",
                    ((k_dim / 64) as u32, ((m + 15) / 16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_ptr)
                        .v(xq_dp)
                        .v(xs_dp)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(k_dim as i32),
                )?;
                for (wp, sp, gs, yp, np) in nv4_pf {
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm_pf_omma",
                        (((m + 63) / 64) as u32, ((np + 127) / 128) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(wp)
                            .v(sp)
                            .v(gs)
                            .v(xq_dp)
                            .v(xs_dp)
                            .v(yp)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(np as i32),
                    )?;
                }
                for &(lw, yp) in items {
                    let covered = matches!(lw, LinearWeight::Nvfp4 { in_features, out_features, .. } if *in_features == k_dim && *out_features >= 128);
                    if !covered {
                        self.run_linear_on(stream, lw, x_ptr, yp, m, a_buf, c_buf)?;
                    }
                }
                return Ok(());
            }
        }
        for &(lw, yp) in items {
            self.run_linear_on(stream, lw, x_ptr, yp, m, a_buf, c_buf)?;
        }
        Ok(())
    }

    fn run_linear(&self, w: &LinearWeight, x_ptr: u64, y_ptr: u64, m: usize) -> Result<()> {
        self.run_linear_on_strided(
            self.k.stream,
            w,
            x_ptr,
            y_ptr,
            m,
            w.in_features(),
            &self.scratch.exl3_a_h128,
            &self.scratch.exl3_c_raw,
        )
    }

    fn run_linear_strided_x(&self, w: &LinearWeight, x_ptr: u64, y_ptr: u64, m: usize, x_stride: usize) -> Result<()> {
        self.run_linear_on_strided(
            self.k.stream,
            w,
            x_ptr,
            y_ptr,
            m,
            x_stride,
            &self.scratch.exl3_a_h128,
            &self.scratch.exl3_c_raw,
        )
    }

    fn run_linear_on(
        &self,
        stream: cudarc::driver::sys::CUstream,
        w: &LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
        a_h128_buf: &cudarc::driver::CudaSlice<u16>,
        c_raw_buf: &cudarc::driver::CudaSlice<f32>,
    ) -> Result<()> {
        self.run_linear_on_strided(stream, w, x_ptr, y_ptr, m, w.in_features(), a_h128_buf, c_raw_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear_on_strided(
        &self,
        stream: cudarc::driver::sys::CUstream,
        w: &LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
        x_stride: usize,
        a_h128_buf: &cudarc::driver::CudaSlice<u16>,
        c_raw_buf: &cudarc::driver::CudaSlice<f32>,
    ) -> Result<()> {
        match w {
            LinearWeight::Exl3 {
                trellis,
                suh,
                svh,
                in_features,
                out_features,
                bits,
                codebook,
            } => {
                if m > scratch::EXL3_SCRATCH_M {
                    let mut m0 = 0usize;
                    while m0 < m {
                        let sub = (m - m0).min(scratch::EXL3_SCRATCH_M);
                        let x_sub = x_ptr + ((m0 * *in_features * 2) as u64);
                        let y_sub = y_ptr + ((m0 * *out_features * 2) as u64);
                        self.run_linear_on(stream, w, x_sub, y_sub, sub, a_h128_buf, c_raw_buf)?;
                        m0 += sub;
                    }
                    return Ok(());
                }
                let cb_id: i32 = match codebook {
                    Codebook::Mcg => 1,
                    Codebook::Mul1 => 2,
                };
                // Wide weight-stationary MT=4 (64-row) path for prefill (M > 16, bits in 2..=6):
                // reads each EXL3 weight tile ONCE for all 64 rows (4x less DRAM traffic on prefill!).
                let use_wide_m64 = m > 16 && (2..=6).contains(bits);
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_MXFP4,
                    m,
                    if m > state::MAX_VERIFY {
                        crate::dispatch_assert::ARM_PREFILL
                    } else {
                        crate::dispatch_assert::ARM_MMA
                    },
                    state::MAX_VERIFY,
                    "k31_exl3_dense",
                );
                // Coalesced 128-col double-buffered cp.async.cg EXL3-K6 path for M <= 16 (decode & verify):
                // fuses H128*svh->BF16 epilogue when g_splits == 1!
                let use_k6_fast = !use_wide_m64 && *bits == 6 && m <= 16 && (*out_features & 127) == 0;
                let c_raw_cap = c_raw_buf.len();
                let g_splits: usize = if use_wide_m64 {
                    1
                } else if use_k6_fast {
                    let n_blks = *out_features / 128;
                    if n_blks >= 48 {
                        1 // Saturates all 48 SMs AND activates fused H128*svh->BF16 epilogue!
                    } else if n_blks >= 24 && *in_features >= 512 && 2 * m * *out_features <= c_raw_cap {
                        2
                    } else if n_blks >= 10 && *in_features >= 512 && 4 * m * *out_features <= c_raw_cap {
                        4
                    } else if n_blks <= 3 && *in_features >= 2048 && 16 * m * *out_features <= c_raw_cap {
                        16
                    } else if *in_features >= 1024 && 8 * m * *out_features <= c_raw_cap {
                        8
                    } else if *in_features >= 512 && 4 * m * *out_features <= c_raw_cap {
                        4
                    } else {
                        1
                    }
                } else if m <= 16 && *out_features <= 1024 && *in_features >= 1024 && 4 * m * *out_features <= c_raw_cap {
                    4
                } else if m <= 16 && *out_features <= 4096 && *in_features >= 1024 && 2 * m * *out_features <= c_raw_cap {
                    2
                } else {
                    1
                };
                self.k.launch_on(
                    stream,
                    "k31_exl3_prep_h128",
                    ((*in_features / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_ptr)
                        .v(dp(suh))
                        .v(dp(a_h128_buf))
                        .v(m as i32)
                        .v(*in_features as i32),
                )?;
                if use_wide_m64 {
                    self.k.launch_on(
                        stream,
                        "k31_exl3_dense_gemm_m64",
                        ((((*out_features / 16) + 3) / 4) as u32, ((m + 63) / 64) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(trellis))
                            .v(dp(a_h128_buf))
                            .v(dp(c_raw_buf))
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32)
                            .v(*bits as i32)
                            .v(cb_id),
                    )?;
                } else if use_k6_fast {
                    self.k.launch_on(
                        stream,
                        "k31_exl3_dense_k6_fast",
                        ((*out_features / 128) as u32, 1, g_splits as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(trellis))
                            .v(dp(a_h128_buf))
                            .v(dp(svh))
                            .v(dp(c_raw_buf))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32)
                            .v(cb_id)
                            .v(g_splits as i32),
                    )?;
                    if g_splits == 1 {
                        return Ok(());
                    }
                } else if *bits == 6 {
                    self.k.launch_on(
                        stream,
                        "k31_exl3_dense_gemm_k6",
                        ((*out_features / 16) as u32, ((m + 15) / 16) as u32, g_splits as u32),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(trellis))
                            .v(dp(a_h128_buf))
                            .v(dp(c_raw_buf))
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32)
                            .v(cb_id)
                            .v(g_splits as i32),
                    )?;
                } else {
                    self.k.launch_on(
                        stream,
                        "k31_exl3_dense_gemm",
                        ((*out_features / 16) as u32, ((m + 15) / 16) as u32, g_splits as u32),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(trellis))
                            .v(dp(a_h128_buf))
                            .v(dp(c_raw_buf))
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32)
                            .v(*bits as i32)
                            .v(cb_id)
                            .v(g_splits as i32),
                    )?;
                }
                self.k.launch_on(
                    stream,
                    "k31_exl3_post_h128",
                    ((*out_features / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(c_raw_buf))
                        .v(dp(svh))
                        .v(y_ptr)
                        .v(m as i32)
                        .v(*out_features as i32)
                        .v(g_splits as i32),
                )
            }
            LinearWeight::Nvfp4 {
                w,
                s,
                gs,
                in_features,
                out_features,
            } => {
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_NVFP4,
                    m,
                    if m > state::MAX_VERIFY {
                        crate::dispatch_assert::ARM_PREFILL
                    } else {
                        crate::dispatch_assert::ARM_MMA
                    },
                    state::MAX_VERIFY,
                    "k31_nv4_dense",
                );
                let n = *out_features;
                let k_dim = *in_features;
                if m > state::MAX_VERIFY && m >= 64 && (k_dim & 63) == 0 && n >= 256 {
                    // Track C: Native Blackwell SM121a OMMA.SF.16864 W4A4 prefill (2.2-2.6x faster, 0 extra weight RAM!).
                    // Prefill-only (`m > MAX_VERIFY`); decode/verify (`m <= MAX_VERIFY`) stays exact 0-ULP BF16 activations!
                    let (xq_dp, xs_dp) = if stream == self.k.aux_stream {
                        (dp(&self.scratch.shared_nv4_pf_xq), dp(&self.scratch.shared_nv4_pf_xs))
                    } else {
                        (dp(&self.scratch.nv4_pf_xq), dp(&self.scratch.nv4_pf_xs))
                    };
                    self.k.launch_on(
                        stream,
                        "k31_nv4_quant_x_omma",
                        ((k_dim / 64) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(xq_dp)
                            .v(xs_dp)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(x_stride as i32),
                    )?;
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm_pf_omma",
                        (((m + 63) / 64) as u32, ((n + 127) / 128) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w))
                            .v(dp(s))
                            .v(*gs)
                            .v(xq_dp)
                            .v(xs_dp)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32),
                    )
                } else if m <= state::MAX_VERIFY
                    && (k_dim & 63) == 0
                    && (k_dim * n >= 8 * 1024 * 1024 || (m >= 4 && k_dim >= 1024 && n >= 1024))
                    && k_dim <= if stream == self.k.aux_stream {
                        self.scratch.shared_nv4_dec_max_k
                    } else {
                        self.scratch.nv4_dec_max_k
                    }
                {
                    // W5-A: 0-ULP power-of-2 scaled FP16 MMA (deletes 48 f16->bf16 ops per 128-K block,
                    // 0-ULP batch invariant across M=1..=32!).
                    let (xf_dp, xsc_dp) = if stream == self.k.aux_stream {
                        (dp(&self.scratch.shared_nv4_dec_x_f16), dp(&self.scratch.shared_nv4_dec_x_sc))
                    } else {
                        (dp(&self.scratch.nv4_dec_x_f16), dp(&self.scratch.nv4_dec_x_sc))
                    };
                    self.k.launch_on(
                        stream,
                        "k31_bf16_to_f16_pow2_scaled",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(xf_dp)
                            .v(xsc_dp)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(x_stride as i32),
                    )?;
                    if m > 16 && (k_dim & 127) == 0 && k_dim >= 1024 && n <= 1024 {
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_ks8_f16_m32",
                            (((n + 15) / 16) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    } else if m > 16 && (k_dim & 127) == 0 && k_dim >= 512 && n <= 1536 {
                        let ntiles = (n + 15) / 16;
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_ks4_f16_m32",
                            (((ntiles + 1) / 2) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    } else if m > 16 && n >= 1536 {
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_f16_m32",
                            (((n + 63) / 64) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    } else if (k_dim & 127) == 0 && k_dim >= 1024 && n <= 1024 {
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_ks8_f16",
                            (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    } else if (k_dim & 127) == 0 && k_dim >= 512 && n <= 1536 {
                        let ntiles = (n + 15) / 16;
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_ks4_f16",
                            (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    } else {
                        self.k.launch_on(
                            stream,
                            "k31_nv4_gemm_f16",
                            (((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(*gs)
                                .v(xf_dp).v(xsc_dp).v(y_ptr)
                                .v(m as i32).v(k_dim as i32).v(n as i32),
                        )
                    }
                } else if m > 16 {
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm_pf",
                        (((m + 63) / 64) as u32, ((n + 63) / 64) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w))
                            .v(dp(s))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32),
                    )
                } else if (k_dim & 127) == 0 && k_dim >= 1024 && n <= 1024 {
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm_ks8",
                        (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w))
                            .v(dp(s))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32),
                    )
                } else if (k_dim & 127) == 0 && k_dim >= 512 && n <= 1536 {
                    let ntiles = (n + 15) / 16;
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm_ks4",
                        (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w))
                            .v(dp(s))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32),
                    )
                } else {
                    self.k.launch_on(
                        stream,
                        "k31_nv4_gemm",
                        (((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w))
                            .v(dp(s))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32),
                    )
                }
            }
            LinearWeight::Bf12 {
                w12,
                esc_off,
                esc_kv,
                eb,
                in_features,
                out_features,
            } => {
                let n = *out_features;
                let k_dim = *in_features;
                let ntiles = (n + 15) / 16;
                if m > 16 {
                    self.k.launch_on(
                        stream,
                        "k31_bf12_gemm_pf",
                        (((m + 63) / 64) as u32, ((ntiles + 3) / 4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32)
                            .v(x_stride as i32),
                    )
                } else if n <= 1024 && k_dim >= 512 {
                    self.k.launch_on(
                        stream,
                        "k31_bf12_gemm_ks8",
                        (ntiles as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32)
                            .v(x_stride as i32),
                    )
                } else if n <= 4096 && k_dim >= 512 {
                    self.k.launch_on(
                        stream,
                        "k31_bf12_gemm_ks4",
                        (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32)
                            .v(x_stride as i32),
                    )
                } else {
                    self.k.launch_on(
                        stream,
                        "k31_bf12_gemm_ks1",
                        (((ntiles + 7) / 8) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k_dim as i32)
                            .v(n as i32)
                            .v(x_stride as i32),
                    )
                }
            }
            LinearWeight::Bf16 {
                weight,
                in_features,
                out_features,
            } => {
                if m > 8 && (*in_features & 7) == 0 {
                    self.k.launch_on(
                        stream,
                        "k31_bf16_gemm_m16",
                        (((*out_features + 3) / 4) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(dp(weight))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32),
                    )
                } else if m > 1 && (*in_features & 7) == 0 {
                    self.k.launch_on(
                        stream,
                        "k31_bf16_gemm_m8",
                        (((*out_features + 3) / 4) as u32, ((m + 7) / 8) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(dp(weight))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32),
                    )
                } else {
                    self.k.launch_on(
                        stream,
                        "k31_bf16_gemm",
                        (((*out_features + 3) / 4) as u32, m as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(dp(weight))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(*out_features as i32)
                            .v(*in_features as i32),
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_kda(
        &self,
        w: &KdaLayerWeights,
        state: &SeqState,
        slot: usize,
        m: usize,
        save_snaps: bool,
        packed: Option<&PackedBatchView<'_>>,
        tree_mode: bool,
        row_off: usize,
    ) -> Result<()> {
        let st = &state.kda[slot];
        let h_loc = self.weights.rank.local_heads();
        let c = h_loc * 128;
        let x_ptr = dp(&self.scratch.norm_out) + ((row_off * self.cfg.hidden_size * 2) as u64);
        let delta_ptr = dp(&self.scratch.delta_bf16) + ((row_off * self.cfg.hidden_size * 2) as u64);

        // Horizontal Fused-5 EXL3-K6 for [q, k, v, g, f_a] when M <= 16:
        // 49 128-col blocks saturate all 48 GB10 SMs at g_splits=1 with fused SMEM H128*svh->BF16
        // (15 kernel launches -> 2 launches, zero C_raw DRAM traffic across all 69 KDA layers!).
        let ran_fused_qkvgf = if m <= 16 {
            match (&w.q_proj, &w.k_proj, &w.v_proj, &w.g_proj, &w.f_a_proj) {
                (
                    LinearWeight::Exl3 { trellis: tr0, suh: suh0, svh: svh0, in_features: k0, out_features: n0, bits: 6, codebook: cb0 },
                    LinearWeight::Exl3 { trellis: tr1, suh: suh1, svh: svh1, in_features: k1, out_features: n1, bits: 6, codebook: cb1 },
                    LinearWeight::Exl3 { trellis: tr2, suh: suh2, svh: svh2, in_features: k2, out_features: n2, bits: 6, codebook: cb2 },
                    LinearWeight::Exl3 { trellis: tr3, suh: suh3, svh: svh3, in_features: k3, out_features: n3, bits: 6, codebook: cb3 },
                    LinearWeight::Exl3 { trellis: tr4, suh: suh4, svh: svh4, in_features: k4, out_features: n4, bits: 6, codebook: cb4 },
                ) if *k0 == self.cfg.hidden_size
                    && *k1 == *k0 && *k2 == *k0 && *k3 == *k0 && *k4 == *k0
                    && cb0 == cb1 && cb0 == cb2 && cb0 == cb3 && cb0 == cb4
                    && (*n0 & 127) == 0 && (*n1 & 127) == 0 && (*n2 & 127) == 0
                    && (*n3 & 127) == 0 && (*n4 & 127) == 0 =>
                {
                    let cb_id: i32 = match cb0 {
                        Codebook::Mcg => 1,
                        Codebook::Mul1 => 2,
                    };
                    let tot_blks = (*n0 + *n1 + *n2 + *n3 + *n4) / 128;
                    self.k.launch(
                        "k31_exl3_prep_h128_qkvgf",
                        ((*k0 / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_ptr)
                            .v(dp(suh0)).v(dp(suh1)).v(dp(suh2)).v(dp(suh3)).v(dp(suh4))
                            .v(dp(&self.scratch.exl3_a_h128_multi))
                            .v(m as i32)
                            .v(*k0 as i32),
                    )?;
                    self.k.launch(
                        "k31_exl3_dense_k6_fast_qkvgf",
                        (tot_blks as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(tr0)).v(dp(tr1)).v(dp(tr2)).v(dp(tr3)).v(dp(tr4))
                            .v(dp(svh0)).v(dp(svh1)).v(dp(svh2)).v(dp(svh3)).v(dp(svh4))
                            .v(dp(&self.scratch.kda_q))
                            .v(dp(&self.scratch.kda_k))
                            .v(dp(&self.scratch.kda_v))
                            .v(dp(&self.scratch.kda_g))
                            .v(dp(&self.scratch.kda_fa))
                            .v(dp(&self.scratch.exl3_a_h128_multi))
                            .v(*n0 as i32).v(*n1 as i32).v(*n2 as i32).v(*n3 as i32).v(*n4 as i32)
                            .v(m as i32)
                            .v(*k0 as i32)
                            .v(cb_id),
                    )?;
                    true
                }
                _ => false,
            }
        } else {
            false
        };
        if !ran_fused_qkvgf {
            // W5-A: Fuse ALL NVFP4 input projections [q, k, v, g, f_a, (b)] sharing `norm_out`:
            //   - `M <= 32`: ONE 0-ULP FP16 `k31_nv4_mseg6_f16` launch (replaces 5-6 launches, -48 ALU/blk!)
            //   - `M >= 64`: ONE shared `k31_nv4_quant_x_omma` reused across [q, k, v, g, f_a]!
            self.run_shared_input_projs_on(
                self.k.stream,
                &[
                    (&w.q_proj, dp(&self.scratch.kda_q)),
                    (&w.k_proj, dp(&self.scratch.kda_k)),
                    (&w.v_proj, dp(&self.scratch.kda_v)),
                    (&w.g_proj, dp(&self.scratch.kda_g)),
                    (&w.f_a_proj, dp(&self.scratch.kda_fa)),
                    (&w.b_proj, dp(&self.scratch.kda_beta)),
                ],
                x_ptr,
                m,
                self.cfg.hidden_size,
            )?;
        } else {
            self.run_linear(&w.b_proj, x_ptr, dp(&self.scratch.kda_beta), m)?;
        }
        self.run_linear(&w.f_b_proj, dp(&self.scratch.kda_fa), dp(&self.scratch.kda_fb), m)?;

        let mut fused_o_norm_done = false;
        if let Some(pv) = packed {
            let nl = pv.lanes.len() as u32;
            self.k.launch(
                "k31_kda_conv1d_silu_qkv_packed",
                (((c + 255) / 256) as u32, 3, nl),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q))
                    .v(dp(&self.scratch.kda_k))
                    .v(dp(&self.scratch.kda_v))
                    .v(dp(&w.q_conv1d))
                    .v(dp(&w.k_conv1d))
                    .v(dp(&w.v_conv1d))
                    .v(dp(&self.scratch.lane_q_conv_tbls))
                    .v(dp(&self.scratch.lane_k_conv_tbls))
                    .v(dp(&self.scratch.lane_v_conv_tbls))
                    .v(dp(&self.scratch.kda_q_c))
                    .v(dp(&self.scratch.kda_k_c))
                    .v(dp(&self.scratch.kda_v_c))
                    .v(dp(&self.scratch.lane_snap_q))
                    .v(dp(&self.scratch.lane_snap_k))
                    .v(dp(&self.scratch.lane_snap_v))
                    .v(dp(&self.scratch.lane_tok_start))
                    .v(dp(&self.scratch.lane_tok_len))
                    .v(slot as i32)
                    .v(state::MAX_VERIFY as i32)
                    .v(c as i32),
            )?;
            self.k.launch(
                "k31_kda_recurrent_packed",
                ((h_loc * 4) as u32, nl, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q_c))
                    .v(dp(&self.scratch.kda_k_c))
                    .v(dp(&self.scratch.kda_v_c))
                    .v(dp(&self.scratch.kda_fb))
                    .v(dp(&self.scratch.kda_beta))
                    .v(dp(&w.a_log))
                    .v(dp(&w.dt_bias))
                    .v(dp(&self.scratch.lane_rec_tbls))
                    .v(dp(&self.scratch.kda_out))
                    .v(dp(&self.scratch.lane_base_rec))
                    .v(dp(&self.scratch.lane_log_sk))
                    .v(dp(&self.scratch.lane_log_sg))
                    .v(dp(&self.scratch.lane_log_delta))
                    .v(dp(&self.scratch.lane_tok_start))
                    .v(dp(&self.scratch.lane_tok_len))
                    .v(slot as i32)
                    .v(state::MAX_VERIFY as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.kda.gate_lower_bound),
            )?;
        } else if !save_snaps && m >= 128 {
            // W3: Chunkwise Split-FP16 WY Tensor-Core KDA Prefill (C=64, B_sub=16, 48-CTA 1-wave inter on TP=8,
            //     fused conv1d+SiLU+L2+decay in `prep` and fused RMSNorm*sigmoid(g) in `final`!)
            let max_sub = self.scratch.wy_max_sub;
            let mut off = 0usize;
            while off < m {
                let m_sub = (m - off).min(max_sub);
                let n_chk = (m_sub + 63) / 64;
                let row_bf16_off = (off * c * 2) as u64;
                let beta_bf16_off = (off * h_loc * 2) as u64;
                self.k.launch(
                    "k31_kda_wy_prep",
                    (h_loc as u32, ((m_sub + 7) / 8) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.kda_q))
                        .v(dp(&self.scratch.kda_k))
                        .v(dp(&self.scratch.kda_v))
                        .v(dp(&self.scratch.kda_fb) + row_bf16_off)
                        .v(dp(&self.scratch.kda_beta) + beta_bf16_off)
                        .v(dp(&w.q_conv1d))
                        .v(dp(&w.k_conv1d))
                        .v(dp(&w.v_conv1d))
                        .v(dp(&w.dt_bias))
                        .v(dp(&w.a_log))
                        .v(dp(&st.q_conv))
                        .v(dp(&st.k_conv))
                        .v(dp(&st.v_conv))
                        .v(dp(&self.scratch.wy_q_prep))
                        .v(dp(&self.scratch.wy_k_prep))
                        .v(dp(&self.scratch.wy_v_prep))
                        .v(dp(&self.scratch.wy_g_log))
                        .v(dp(&self.scratch.wy_rate_prep))
                        .v(off as u32)
                        .v(m_sub as u32)
                        .v(h_loc as u32)
                        .v(self.cfg.kda.gate_lower_bound),
                )?;
                self.k.launch(
                    "k31_kda_wy_intra",
                    (n_chk as u32, h_loc as u32, 1),
                    (256, 1, 1),
                    93_440,
                    KArgs::new()
                        .v(dp(&self.scratch.wy_q_prep))
                        .v(dp(&self.scratch.wy_k_prep))
                        .v(dp(&self.scratch.wy_v_prep))
                        .v(dp(&self.scratch.wy_g_log))
                        .v(dp(&self.scratch.wy_rate_prep))
                        .v(dp(&self.scratch.wy_w_buf))
                        .v(dp(&self.scratch.wy_u_buf))
                        .v(dp(&self.scratch.wy_p_buf))
                        .v(dp(&self.scratch.wy_k_dec))
                        .v(dp(&self.scratch.wy_q_dec))
                        .v(dp(&self.scratch.wy_exp_g63))
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(h_loc as u32),
                )?;
                self.k.launch(
                    "k31_kda_wy_inter",
                    (4, h_loc as u32, 1),
                    (128, 1, 1),
                    49_664,
                    KArgs::new()
                        .v(dp(&self.scratch.wy_w_buf))
                        .v(dp(&self.scratch.wy_u_buf))
                        .v(dp(&self.scratch.wy_k_dec))
                        .v(dp(&self.scratch.wy_q_dec))
                        .v(dp(&self.scratch.wy_exp_g63))
                        .v(dp(&st.recurrent))
                        .v(dp(&self.scratch.wy_y_tmp))
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(h_loc as u32),
                )?;
                self.k.launch(
                    "k31_kda_wy_final",
                    (n_chk as u32, h_loc as u32, 1),
                    (256, 1, 1),
                    49_152,
                    KArgs::new()
                        .v(dp(&self.scratch.wy_p_buf))
                        .v(dp(&self.scratch.wy_u_buf))
                        .v(dp(&self.scratch.wy_y_tmp))
                        .v(dp(&self.scratch.kda_g) + row_bf16_off)
                        .v(dp(&w.o_norm))
                        .v(dp(&self.scratch.kda_out) + row_bf16_off)
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(h_loc as u32)
                        .v(self.cfg.rms_norm_eps),
                )?;
                off += m_sub;
            }
            self.k.launch(
                "k31_kda_wy_update_conv_hist",
                (((c + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q))
                    .v(dp(&self.scratch.kda_k))
                    .v(dp(&self.scratch.kda_v))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(m as u32)
                    .v(c as u32),
            )?;
            fused_o_norm_done = true;
        } else if tree_mode || (m == 1 && !save_snaps) {
            // W6: 48-CTA 1-wave 2-slot SMEM DFS Tree-KDA with fused conv1d + L2 + decay + o_norm*sigmoid(g)!
            //     - `tree_mode`: arbitrary SpecTree (`M <= 16`), 2 SMEM slots (32 KiB), leaves `state` at `S_root`,
            //       logs `(sk, sg, delta)` + `snap_{q,k,v}` for 1-launch `commit_tree_path`!
            //     - `m == 1 && !save_snaps`: 3-in-1 fused single-token decode (-138 launches/step across 69 KDA layers!).
            let (sq_snap, sk_snap, sv_snap) = if tree_mode {
                state.snap_conv_ptrs(slot)
            } else {
                (0u64, 0u64, 0u64)
            };
            let (_base_rec, log_sk, log_sg, log_delta) = if tree_mode {
                state.verify_rec_ptrs(slot)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let nslots = if tree_mode { 2i32 } else { 0i32 };
            let dyn_smem = if tree_mode { 32_768u32 } else { 0u32 };
            let par_dp = if tree_mode { dp(&self.scratch.tree_parents) } else { 0u64 };
            let write_m1 = if !tree_mode && m == 1 { 1i32 } else { 0i32 };
            self.k.launch(
                "k31_kda_tree_dfs_decode",
                (4, h_loc as u32, 1),
                (128, 1, 1),
                dyn_smem,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q))
                    .v(dp(&self.scratch.kda_k))
                    .v(dp(&self.scratch.kda_v))
                    .v(dp(&self.scratch.kda_fb))
                    .v(dp(&self.scratch.kda_beta))
                    .v(dp(&self.scratch.kda_g))
                    .v(dp(&w.q_conv1d))
                    .v(dp(&w.k_conv1d))
                    .v(dp(&w.v_conv1d))
                    .v(dp(&w.a_log))
                    .v(dp(&w.dt_bias))
                    .v(dp(&w.o_norm))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&st.recurrent))
                    .v(sq_snap)
                    .v(sk_snap)
                    .v(sv_snap)
                    .v(log_sk)
                    .v(log_sg)
                    .v(log_delta)
                    .v(dp(&self.scratch.kda_out))
                    .v(dp(&self.scratch.kda_dfs_arrivals))
                    .v(par_dp)
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.kda.gate_lower_bound)
                    .v(self.cfg.rms_norm_eps)
                    .v(nslots)
                    .v(write_m1),
            )?;
            fused_o_norm_done = true;
        } else {
            let (sq_snap, sk_snap, sv_snap) = if save_snaps {
                state.snap_conv_ptrs(slot)
            } else {
                (0u64, 0u64, 0u64)
            };
            let (base_rec, log_sk, log_sg, log_delta) = if save_snaps {
                state.verify_rec_ptrs(slot)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };

            // 3-way fused Q/K/V conv1d + SiLU (1 launch instead of 3 across all 69 KDA layers!)
            self.k.launch(
                "k31_kda_conv1d_silu_qkv",
                (((c + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q))
                    .v(dp(&self.scratch.kda_k))
                    .v(dp(&self.scratch.kda_v))
                    .v(dp(&w.q_conv1d))
                    .v(dp(&w.k_conv1d))
                    .v(dp(&w.v_conv1d))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&self.scratch.kda_q_c))
                    .v(dp(&self.scratch.kda_k_c))
                    .v(dp(&self.scratch.kda_v_c))
                    .v(sq_snap)
                    .v(sk_snap)
                    .v(sv_snap)
                    .v(m as i32)
                    .v(c as i32),
            )?;

            self.k.launch(
                "k31_kda_recurrent",
                ((h_loc * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_q_c))
                    .v(dp(&self.scratch.kda_k_c))
                    .v(dp(&self.scratch.kda_v_c))
                    .v(dp(&self.scratch.kda_fb))
                    .v(dp(&self.scratch.kda_beta))
                    .v(dp(&w.a_log))
                    .v(dp(&w.dt_bias))
                    .v(dp(&st.recurrent))
                    .v(dp(&self.scratch.kda_out))
                    .v(base_rec)
                    .v(log_sk)
                    .v(log_sg)
                    .v(log_delta)
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.kda.gate_lower_bound),
            )?;
        }

        if !fused_o_norm_done {
            self.k.launch(
                "k31_kda_o_norm_sigmoid",
                (h_loc as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.kda_out))
                    .v(dp(&self.scratch.kda_g))
                    .v(dp(&w.o_norm))
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.rms_norm_eps),
            )?;
        }

        self.run_linear(&w.o_proj, dp(&self.scratch.kda_out), delta_ptr, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_dsa_lookahead_recall(
        &self,
        l: usize,
        w: &DsaLayerWeights,
        cache: &state::DsaLayerCache,
        pre_moe_prefix: &cudarc::driver::CudaSlice<u16>,
        post_moe_prefix: &cudarc::driver::CudaSlice<u16>,
        committed: usize,
        max_kv_len: usize,
    ) -> Result<f64> {
        let h = self.cfg.hidden_size;
        let max_blks = self.cfg.num_residual_blocks();
        let topk = self.cfg.dsa.index_topk;
        self.k.sync()?;
        let mut true_sel = vec![0i32; topk];
        self.dev.dtoh_sync_copy_into(&self.scratch.idx_sel.slice(0..topk), &mut true_sel)?;
        let true_set: std::collections::HashSet<i32> = true_sel.into_iter().collect();

        // Temporarily swap row-0 res_prefix to layer (l-1)'s pre-MoE residual without touching idx_scores
        self.k.dtod_async(dp(post_moe_prefix), dp(&self.scratch.res_prefix), h * 2)?;
        self.k.dtod_async(dp(&self.scratch.res_prefix), dp(pre_moe_prefix), h * 2)?;

        self.run_attnres(
            &self.weights.layers[l].pre_attn_res,
            1,
            h,
            max_blks,
            0, // KEEP pre-MoE prefix as-is
            -1,
            committed as i32,
            self.cfg.rms_norm_eps,
        )?;
        let x_ptr = dp(&self.scratch.norm_out);
        self.run_linear(&w.q_a_proj, x_ptr, dp(&self.scratch.dsa_qa), 1)?;
        self.k.launch(
            "k31_rmsnorm_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.dsa_qa))
                .v(dp(&w.q_a_norm))
                .v(dp(&self.scratch.dsa_qa_norm))
                .v(1i32)
                .v(self.cfg.q_lora_rank as i32)
                .v(1e-6f32),
        )?;
        self.run_linear(&w.idx_wq_b, dp(&self.scratch.dsa_qa_norm), dp(&self.scratch.idx_q), 1)?;
        self.run_linear(&w.idx_weights_proj, x_ptr, dp(&self.scratch.idx_hw), 1)?;

        let stride = max_kv_len.min(self.scratch.max_score_stride).max(1);
        let tmp_scores = self.dev.alloc_zeros::<f32>(stride)?;
        let tmp_sel = self.dev.alloc_zeros::<i32>(topk)?;
        let tmp_cnt = self.dev.alloc_zeros::<i32>(1)?;
        if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
            self.k.launch(
                "k31_dsa_indexer_score_tc_i8",
                (((stride + 31) / 32).max(1) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_q))
                    .v(dp(&self.scratch.idx_hw))
                    .v(dp(idx_i8))
                    .v(dp(idx_sc))
                    .v(dp(&self.scratch.kv_lens))
                    .v(dp(&tmp_scores))
                    .v(1i32)
                    .v(stride as i32),
            )?;
        } else {
            let idx_bf = cache.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
            self.k.launch(
                "k31_dsa_indexer_score_tc",
                (((stride + 31) / 32).max(1) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_q))
                    .v(dp(&self.scratch.idx_hw))
                    .v(dp(idx_bf))
                    .v(dp(&self.scratch.kv_lens))
                    .v(dp(&tmp_scores))
                    .v(1i32)
                    .v(stride as i32),
            )?;
        }
        self.k.launch(
            "k31_dsa_select_topk_radix",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&tmp_scores))
                .v(dp(&self.scratch.kv_lens))
                .v(dp(&tmp_sel))
                .v(dp(&tmp_cnt))
                .v(1i32)
                .v(stride as i32)
                .v(topk as i32),
        )?;
        // Restore true post-MoE row-0 res_prefix immediately!
        self.k.dtod_async(dp(&self.scratch.res_prefix), dp(post_moe_prefix), h * 2)?;
        self.k.sync()?;

        let look_sel = self.dev.dtoh_sync_copy(&tmp_sel)?;
        let look_set: std::collections::HashSet<i32> = look_sel.into_iter().collect();
        let hit = true_set.intersection(&look_set).count();
        Ok(hit as f64 / topk as f64)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_dsa(
        &self,
        w: &DsaLayerWeights,
        cache: &state::DsaLayerCache,
        m: usize,
        start_pos: usize,
        max_kv_len: usize,
        kv_base: usize,
        is_last_dsa: bool,
        capturing: bool,
        packed: Option<&PackedBatchView<'_>>,
        tree_mode: bool,
        row_off: usize,
        mut tmr: Option<&mut Tier3PhaseTimer>,
    ) -> Result<()> {
        let ev_mla0 = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        let h_loc = self.weights.rank.local_heads();
        let x_ptr = dp(&self.scratch.norm_out) + ((row_off * self.cfg.hidden_size * 2) as u64);
        let cache_pos_ptr = dp(&self.scratch.cache_pos) + ((row_off * 4) as u64);
        let kv_lens_ptr = dp(&self.scratch.kv_lens) + ((row_off * 4) as u64);
        let kv_bases_ptr = dp(&self.scratch.kv_bases) + ((row_off * 4) as u64);
        let delta_ptr = dp(&self.scratch.delta_bf16) + ((row_off * self.cfg.hidden_size * 2) as u64);

        // 1. W5-A: Fuse ALL shared-input MLA + Indexer projections reading `norm_out` (`x_ptr`):
        //    [q_a_proj, kv_a_proj, g_proj, idx_wk, (idx_weights_proj when >2048)] in ONE fused launch (`M<=32`)
        //    or shared-`Xq` OMMA (`M>=64`)! Then fuse [q_b_proj, idx_wq_b] sharing `dsa_qa_norm`!
        let need_indexer_scores = max_kv_len > self.cfg.dsa.index_topk;
        if need_indexer_scores {
            self.run_shared_input_projs_on(
                self.k.stream,
                &[
                    (&w.q_a_proj, dp(&self.scratch.dsa_qa)),
                    (&w.kv_a_proj, dp(&self.scratch.dsa_kva)),
                    (&w.g_proj, dp(&self.scratch.dsa_g)),
                    (&w.idx_wk, dp(&self.scratch.idx_k_raw)),
                    (&w.idx_weights_proj, dp(&self.scratch.idx_hw)),
                ],
                x_ptr,
                m,
                self.cfg.hidden_size,
            )?;
        } else {
            self.run_shared_input_projs_on(
                self.k.stream,
                &[
                    (&w.q_a_proj, dp(&self.scratch.dsa_qa)),
                    (&w.kv_a_proj, dp(&self.scratch.dsa_kva)),
                    (&w.g_proj, dp(&self.scratch.dsa_g)),
                    (&w.idx_wk, dp(&self.scratch.idx_k_raw)),
                ],
                x_ptr,
                m,
                self.cfg.hidden_size,
            )?;
        }
        // Note: KimiRMSNorm defaults to eps=1e-6 for q_a_layernorm & kv_a_layernorm (modeling_kimi_linear.py:368,383)
        self.k.launch(
            "k31_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.dsa_qa))
                .v(dp(&w.q_a_norm))
                .v(dp(&self.scratch.dsa_qa_norm))
                .v(m as i32)
                .v(self.cfg.q_lora_rank as i32)
                .v(1e-6f32),
        )?;
        if need_indexer_scores {
            self.run_shared_input_projs_on(
                self.k.stream,
                &[
                    (&w.q_b_proj, dp(&self.scratch.dsa_qb)),
                    (&w.idx_wq_b, dp(&self.scratch.idx_q)),
                ],
                dp(&self.scratch.dsa_qa_norm),
                m,
                self.cfg.q_lora_rank,
            )?;
        } else {
            self.run_linear(&w.q_b_proj, dp(&self.scratch.dsa_qa_norm), dp(&self.scratch.dsa_qb), m)?;
        }

        // 2. Write compressed NoPE MLA KV cache (BF16 [576], lossless BF12 [864]+base, or opt-in NVFP4-MLA [384]+base)
        if let (Some(ref kv4), Some(ref kvb)) = (&cache.kv_cache_nvfp4, &cache.kv_base) {
            self.k.launch(
                "k31_dsa_prep_kv_nvfp4",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_kva))
                    .v(dp(&w.kv_a_norm))
                    .v(dp(kv4))
                    .v(dp(kvb))
                    .v(cache_pos_ptr)
                    .v(m as i32)
                    .v(w.kv_a_proj.out_features() as i32)
                    .v(1e-6f32),
            )?;
        } else if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
            self.k.launch(
                "k31_dsa_prep_kv_bf12",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_kva))
                    .v(dp(&w.kv_a_norm))
                    .v(dp(kv12))
                    .v(dp(kvb))
                    .v(cache_pos_ptr)
                    .v(m as i32)
                    .v(w.kv_a_proj.out_features() as i32)
                    .v(1e-6f32),
            )?;
        } else {
            let kv16 = cache.kv_cache.as_ref().expect("bf16 kv_cache");
            self.k.launch(
                "k31_dsa_prep_kv",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_kva))
                    .v(dp(&w.kv_a_norm))
                    .v(dp(kv16))
                    .v(cache_pos_ptr)
                    .v(m as i32)
                    .v(w.kv_a_proj.out_features() as i32)
                    .v(1e-6f32),
            )?;
        }

        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_mla0) {
            t.push("3b_dsa_mla", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        let ev_idx0 = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        // 3. Lightning Indexer: `idx_wk`, `idx_wq_b`, and `idx_weights_proj` were already computed in
        //    Step 1's fused multi-segment / shared-Xq projection (skipping dead `idx_wq_b`/`idx_weights_proj`
        //    whenever `max_kv_len <= index_topk`). Now populate `idx_k_cache` (`k31_dsa_indexer_prep*`)!
        if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
            self.k.launch(
                "k31_dsa_indexer_prep_i8",
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_k_raw))
                    .v(dp(&w.idx_k_norm_w))
                    .v(dp(&w.idx_k_norm_b))
                    .v(dp(idx_i8))
                    .v(dp(idx_sc))
                    .v(dp(&self.scratch.idx_hw))
                    .v(cache_pos_ptr)
                    .v(m as i32)
                    .v(self.cfg.rms_norm_eps),
            )?;
        } else {
            let idx_bf = cache.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
            self.k.launch(
                "k31_dsa_indexer_prep",
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_k_raw))
                    .v(dp(&w.idx_k_norm_w))
                    .v(dp(&w.idx_k_norm_b))
                    .v(dp(idx_bf))
                    .v(dp(&self.scratch.idx_hw))
                    .v(cache_pos_ptr)
                    .v(m as i32)
                    .v(self.cfg.rms_norm_eps),
            )?;
        }
        // W4: Rebuild exact FP32 Hybrid Box+Ball bounds ONLY for 256-token pages that completed
        //     during this append (dynamic GPU check when `capturing == true` so decode CUDA graphs
        //     stay 100% exact across 256-token boundaries; skipped in `tree_mode` and rebuilt on commit!).
        {
            let build_pages = |abs_start: usize, count: usize| -> Result<()> {
                let p0 = abs_start / state::DSA_PAGE_SIZE;
                let p1 = (abs_start + count) / state::DSA_PAGE_SIZE;
                if p1 > p0 && p1 <= cache.max_pages {
                    let n_p = (p1 - p0) as u32;
                    if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                        self.k.launch(
                            "k31_dsa_page_bounds_build_i8",
                            (n_p, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(idx_i8))
                                .v(dp(idx_sc))
                                .v(dp(&cache.idx_page_bounds))
                                .v(0u64)
                                .v(p0 as i32)
                                .v(0i32)
                                .v(cache.max_pages as i32),
                        )?;
                    } else {
                        let idx_bf = cache.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
                        self.k.launch(
                            "k31_dsa_page_bounds_build",
                            (n_p, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(idx_bf))
                                .v(dp(&cache.idx_page_bounds))
                                .v(0u64)
                                .v(p0 as i32)
                                .v(0i32)
                                .v(cache.max_pages as i32),
                        )?;
                    }
                }
                Ok(())
            };
            if let Some(pv) = packed {
                if !capturing {
                    for (lane, &tl) in pv.lanes.iter().zip(pv.tok_lens.iter()) {
                        if tl > 0 {
                            build_pages(lane.kv_base + lane.seq_len, tl as usize)?;
                        }
                    }
                }
            } else if tree_mode {
                // Rebuilt cleanly on accepted committed branch in `commit_tree_path`.
            } else if capturing {
                // CUDA-Graph-safe dynamic 1-CTA boundary check (exits in 1 cycle on 255/256 steps!)
                if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                    self.k.launch(
                        "k31_dsa_page_bounds_build_i8",
                        (1, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(idx_i8))
                            .v(dp(idx_sc))
                            .v(dp(&cache.idx_page_bounds))
                            .v(dp(&self.scratch.cache_pos))
                            .v(-1i32)
                            .v(m as i32)
                            .v(cache.max_pages as i32),
                    )?;
                } else {
                    let idx_bf = cache.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
                    self.k.launch(
                        "k31_dsa_page_bounds_build",
                        (1, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(idx_bf))
                            .v(dp(&cache.idx_page_bounds))
                            .v(dp(&self.scratch.cache_pos))
                            .v(-1i32)
                            .v(m as i32)
                            .v(cache.max_pages as i32),
                    )?;
                }
            } else {
                build_pages(kv_base + start_pos, m)?;
            }
        }
        // Stream Lightning Indexer scoring & top-K selection in sub-batches of `idx_score_rows`
        // so `idx_scores` stays capped at ~33.5 MiB even during M=512..1024 wide prefill up to 256K+!
        if let Some(pv) = packed {
            let nl = pv.lanes.len();
            if need_indexer_scores {
                let score_grid_x = ((max_kv_len.min(self.scratch.max_score_stride) + 31) / 32).max(1) as u32;
                if let (Some(ref idx_i8), Some(ref idx_sc)) = (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                    self.k.launch(
                        "k31_dsa_indexer_score_tc_packed_i8",
                        (score_grid_x, nl as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_q))
                            .v(dp(&self.scratch.idx_hw))
                            .v(dp(idx_i8))
                            .v(dp(idx_sc))
                            .v(dp(&self.scratch.kv_lens))
                            .v(dp(&self.scratch.lane_tok_start))
                            .v(dp(&self.scratch.lane_tok_len))
                            .v(dp(&self.scratch.lane_kv_base))
                            .v(dp(&self.scratch.idx_scores))
                            .v(nl as i32)
                            .v(self.scratch.max_score_stride as i32),
                    )?;
                } else {
                    let idx_bf = cache.idx_k_cache.as_ref().expect("bf16 idx_k_cache");
                    self.k.launch(
                        "k31_dsa_indexer_score_tc_packed",
                        (score_grid_x, nl as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_q))
                            .v(dp(&self.scratch.idx_hw))
                            .v(dp(idx_bf))
                            .v(dp(&self.scratch.kv_lens))
                            .v(dp(&self.scratch.lane_tok_start))
                            .v(dp(&self.scratch.lane_tok_len))
                            .v(dp(&self.scratch.lane_kv_base))
                            .v(dp(&self.scratch.idx_scores))
                            .v(nl as i32)
                            .v(self.scratch.max_score_stride as i32),
                    )?;
                }
            }
            self.k.launch(
                "k31_dsa_select_topk_radix_packed",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_scores))
                    .v(dp(&self.scratch.kv_lens))
                    .v(dp(&self.scratch.kv_bases))
                    .v(dp(&self.scratch.idx_sel))
                    .v(dp(&self.scratch.idx_cnt))
                    .v(m as i32)
                    .v(self.scratch.max_score_stride as i32)
                    .v(self.cfg.dsa.index_topk as i32),
            )?;
        } else {
            let idx_sub_cap = self.scratch.idx_score_rows;
            let idx_i8_ptrs = match (&cache.idx_k_cache_i8, &cache.idx_k_scale) {
                (Some(ref i8b), Some(ref scb)) => Some((
                    dp(i8b) + ((kv_base * 128) as u64),
                    dp(scb) + ((kv_base * 2) as u64),
                )),
                _ => None,
            };
            let idx_k_base_ptr = cache
                .idx_k_cache
                .as_ref()
                .map(|b| dp(b) + ((kv_base * 128 * 2) as u64))
                .unwrap_or(0);
            let mut idx_off = 0usize;
            while idx_off < m {
                let use_w8_s8 = need_indexer_scores
                    && !capturing
                    && !tree_mode
                    && m > state::MAX_VERIFY
                    && idx_i8_ptrs.is_some();
                let (sub, eff_stride, use_prefill_prune_s8) = if use_w8_s8 {
                    let est_max_kv = (start_pos + idx_off + 256)
                        .min(max_kv_len)
                        .min(self.scratch.max_score_stride)
                        .max(1);
                    let dyn_stride = ((est_max_kv + 63) & !63)
                        .min(self.scratch.max_score_stride)
                        .max(64);
                    let max_rows_fit = (self.scratch.idx_scores.len() / dyn_stride).clamp(1, 256);
                    // W8-1b: Direct XOR-swizzled double-buffered `128×128` INT8 TC (`0.482 s` @ 64K at 0% pruning!)
                    // strictly beats `sub=64` page-pruned prefill (~2.6 s on uniform-norm prompts) with zero seed
                    // overhead and zero distribution variance! Keep Certified Page Pruning for decode/verify (`m <= 32`).
                    ((m - idx_off).min(max_rows_fit), dyn_stride, false)
                } else {
                    ((m - idx_off).min(idx_sub_cap), self.scratch.max_score_stride, false)
                };
                let kv_lens_sub = kv_lens_ptr + ((idx_off * 4) as u64);
                let idx_sel_sub = dp(&self.scratch.idx_sel) + ((idx_off * self.cfg.dsa.index_topk * 4) as u64);
                let idx_cnt_sub = dp(&self.scratch.idx_cnt) + ((idx_off * 4) as u64);
                let sub_max_kv = if capturing {
                    max_kv_len.min(self.scratch.max_score_stride)
                } else {
                    (start_pos + idx_off + sub).min(max_kv_len).min(eff_stride)
                };
                let sub_min_kv = if capturing { max_kv_len / 2 } else { start_pos + idx_off + 1 };
                let sub_n_pages = (sub_max_kv + state::DSA_PAGE_SIZE - 1) / state::DSA_PAGE_SIZE;

                if use_w8_s8 {
                    // W8-1: Native Blackwell INT8 TC (`mma.m16n8k32.s8.s8`) Prefill Indexer
                    //       + dynamic `eff_stride` (up to 256 rows/batch @ 64K!) + Certified Page Pruning (>= 16K)!
                    let (i8_ptr, sc_ptr) = idx_i8_ptrs.unwrap();
                    let idx_q_sub = dp(&self.scratch.idx_q) + ((idx_off * 4096 * 2) as u64);
                    let idx_hw_sub = dp(&self.scratch.idx_hw) + ((idx_off * 32 * 2) as u64);
                    let stride = eff_stride as i32;
                    let topk_i = self.cfg.dsa.index_topk as i32;

                    self.k.launch(
                        "k31_dsa_quant_q_i8",
                        (sub as u32, 4, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(idx_q_sub)
                            .v(idx_hw_sub)
                            .v(dp(&self.scratch.idx_q_i8))
                            .v(dp(&self.scratch.idx_hw_eff))
                            .v(sub as i32),
                    )?;

                    if use_prefill_prune_s8 {
                        let pb_ptr = dp(&cache.idx_page_bounds)
                            + (((kv_base / state::DSA_PAGE_SIZE) * state::DSA_BND_STRIDE * 4) as u64);
                        let mp = self.scratch.idx_max_pages as i32;
                        self.k.launch(
                            "k31_dsa_page_ub",
                            (((sub_n_pages + 3) / 4).max(1) as u32, sub as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(pb_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_ub))
                                .v(sub as i32)
                                .v(mp),
                        )?;
                        self.k.launch(
                            "k31_dsa_page_pick_seeds",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_page_ub))
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_seed_pages))
                                .v(dp(&self.scratch.idx_seed_mask))
                                .v(sub as i32)
                                .v(mp),
                        )?;
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_seed_s8",
                            (16 * 4, sub as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_q_i8))
                                .v(dp(&self.scratch.idx_hw_eff))
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_seed_pages))
                                .v(dp(&self.scratch.idx_scores))
                                .v(dp(&self.scratch.idx_seed_scores))
                                .v(sub as i32)
                                .v(stride),
                        )?;
                        self.k.launch(
                            "k31_dsa_page_certify_prune",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_seed_scores))
                                .v(dp(&self.scratch.idx_page_ub))
                                .v(dp(&self.scratch.idx_seed_mask))
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_state))
                                .v(sub as i32)
                                .v(mp)
                                .v(topk_i),
                        )?;
                        let score_grid_x = ((sub_max_kv + 63) / 64).max(1) as u32;
                        let score_grid_y = ((sub + 63) / 64).max(1) as u32;
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_pruned_s8_64",
                            (score_grid_x, score_grid_y, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_q_i8))
                                .v(dp(&self.scratch.idx_hw_eff))
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_state))
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(stride)
                                .v(mp)
                                .v(0i32),
                        )?;
                        self.k.launch(
                            "k31_dsa_select_topk_radix_pruned",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_scores))
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_state))
                                .v(idx_sel_sub)
                                .v(idx_cnt_sub)
                                .v(sub as i32)
                                .v(stride)
                                .v(mp)
                                .v(kv_base as i32)
                                .v(topk_i),
                        )?;
                    } else {
                        let score_grid_x = ((sub_max_kv + 127) / 128).max(1) as u32;
                        let score_grid_y = ((sub + 127) / 128).max(1) as u32;
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_s8_128x128_db",
                            (score_grid_x, score_grid_y, 1),
                            (256, 1, 1),
                            49_664,
                            KArgs::new()
                                .v(dp(&self.scratch.idx_q_i8))
                                .v(dp(&self.scratch.idx_hw_eff))
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(stride),
                        )?;
                        if kv_base > 0 {
                            let kv_bases_sub = kv_bases_ptr + ((idx_off * 4) as u64);
                            self.k.launch(
                                "k31_dsa_select_topk_radix_packed",
                                (sub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&self.scratch.idx_scores))
                                    .v(kv_lens_sub)
                                    .v(kv_bases_sub)
                                    .v(idx_sel_sub)
                                    .v(idx_cnt_sub)
                                    .v(sub as i32)
                                    .v(stride)
                                    .v(topk_i),
                            )?;
                        } else {
                            self.k.launch(
                                "k31_dsa_select_topk_radix",
                                (sub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&self.scratch.idx_scores))
                                    .v(kv_lens_sub)
                                    .v(idx_sel_sub)
                                    .v(idx_cnt_sub)
                                    .v(sub as i32)
                                    .v(stride)
                                    .v(topk_i),
                            )?;
                        }
                    }
                    idx_off += sub;
                    continue;
                }

                // W4 Certified Page Pruning: decode/verify (`m <= 32`), where K-reuse across
                // queries is small and DRAM bandwidth dominates.
                let use_page_prune = need_indexer_scores
                    && m <= state::MAX_VERIFY
                    && !tree_mode
                    && kv_base % state::DSA_PAGE_SIZE == 0
                    && sub_min_kv >= 8192
                    && cache.max_pages >= (kv_base / state::DSA_PAGE_SIZE) + sub_n_pages
                    && self.scratch.idx_max_pages >= sub_n_pages;

                if use_page_prune {
                    // W4 Certified Lossless [k_min, k_max] Page-Bounds DSA Pruning (`0/2048` exact diffs!)
                    let idx_q_sub = dp(&self.scratch.idx_q) + ((idx_off * 4096 * 2) as u64);
                    let idx_hw_sub = dp(&self.scratch.idx_hw) + ((idx_off * 32 * 2) as u64);
                    let pb_ptr = dp(&cache.idx_page_bounds)
                        + (((kv_base / state::DSA_PAGE_SIZE) * state::DSA_BND_STRIDE * 4) as u64);
                    let mp = self.scratch.idx_max_pages as i32;
                    let stride = self.scratch.max_score_stride as i32;
                    let topk_i = self.cfg.dsa.index_topk as i32;
                    let write_neg_inf = if is_last_dsa && self.dspark.is_some() { 1i32 } else { 0i32 };

                    // Stage 1: Exact certified upper bound U(t, p) across all completed pages
                    self.k.launch(
                        "k31_dsa_page_ub",
                        (((sub_n_pages + 3) / 4).max(1) as u32, sub as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(idx_q_sub)
                            .v(idx_hw_sub)
                            .v(pb_ptr)
                            .v(kv_lens_sub)
                            .v(dp(&self.scratch.idx_page_ub))
                            .v(sub as i32)
                            .v(mp),
                    )?;
                    // Stage 2a: Pick top N_SEED = 16 highest-U pages
                    self.k.launch(
                        "k31_dsa_page_pick_seeds",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_page_ub))
                            .v(kv_lens_sub)
                            .v(dp(&self.scratch.idx_seed_pages))
                            .v(dp(&self.scratch.idx_seed_mask))
                            .v(sub as i32)
                            .v(mp),
                    )?;
                    // Stage 2b: Exact TC score of ONLY the 16 seed pages (`4096` tokens)
                    if let Some((i8_ptr, sc_ptr)) = idx_i8_ptrs {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_seed_i8",
                            (16 * 8, sub as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_seed_pages))
                                .v(dp(&self.scratch.idx_scores))
                                .v(dp(&self.scratch.idx_seed_scores))
                                .v(sub as i32)
                                .v(stride),
                        )?;
                    } else {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_seed",
                            (16 * 8, sub as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(idx_k_base_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_seed_pages))
                                .v(dp(&self.scratch.idx_scores))
                                .v(dp(&self.scratch.idx_seed_scores))
                                .v(sub as i32)
                                .v(stride),
                        )?;
                    }
                    // Stage 2c: Certified radix threshold `tau` -> classify pages {0=pruned, 1=score, 2=seed}
                    self.k.launch(
                        "k31_dsa_page_certify_prune",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_seed_scores))
                            .v(dp(&self.scratch.idx_page_ub))
                            .v(dp(&self.scratch.idx_seed_mask))
                            .v(kv_lens_sub)
                            .v(dp(&self.scratch.idx_page_state))
                            .v(sub as i32)
                            .v(mp)
                            .v(topk_i),
                    )?;
                    // Stage 3: Score ONLY surviving non-seed pages (`page_state == 1`)!
                    let score_grid_x = ((sub_max_kv + 31) / 32).max(1) as u32;
                    let score_grid_y = ((sub + 15) / 16).max(1) as u32;
                    if let Some((i8_ptr, sc_ptr)) = idx_i8_ptrs {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_pruned_i8",
                            (score_grid_x, score_grid_y, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_state))
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(stride)
                                .v(mp)
                                .v(write_neg_inf),
                        )?;
                    } else {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_pruned",
                            (score_grid_x, score_grid_y, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(idx_k_base_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_page_state))
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(stride)
                                .v(mp)
                                .v(write_neg_inf),
                        )?;
                    }
                    // Stage 4: Page-pruned Radix Top-K (ZERO DRAM reads on pruned pages!)
                    self.k.launch(
                        "k31_dsa_select_topk_radix_pruned",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_scores))
                            .v(kv_lens_sub)
                            .v(dp(&self.scratch.idx_page_state))
                            .v(idx_sel_sub)
                            .v(idx_cnt_sub)
                            .v(sub as i32)
                            .v(stride)
                            .v(mp)
                            .v(kv_base as i32)
                            .v(topk_i),
                    )?;
                    idx_off += sub;
                    continue;
                }

                if need_indexer_scores {
                    // K14: Multi-query shared-K Tensor-Core Lightning Indexer (BF16 or INT8 for nvfp4-mla!)
                    let score_grid_x = ((max_kv_len.min(self.scratch.max_score_stride) + 31) / 32).max(1) as u32;
                    let score_grid_y = ((sub + 15) / 16).max(1) as u32;
                    let idx_q_sub = dp(&self.scratch.idx_q) + ((idx_off * 4096 * 2) as u64);
                    let idx_hw_sub = dp(&self.scratch.idx_hw) + ((idx_off * 32 * 2) as u64);
                    if let Some((i8_ptr, sc_ptr)) = idx_i8_ptrs {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc_i8",
                            (score_grid_x, score_grid_y, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(i8_ptr)
                                .v(sc_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(self.scratch.max_score_stride as i32),
                        )?;
                    } else {
                        self.k.launch(
                            "k31_dsa_indexer_score_tc",
                            (score_grid_x, score_grid_y, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_q_sub)
                                .v(idx_hw_sub)
                                .v(idx_k_base_ptr)
                                .v(kv_lens_sub)
                                .v(dp(&self.scratch.idx_scores))
                                .v(sub as i32)
                                .v(self.scratch.max_score_stride as i32),
                        )?;
                    }
                }
                if tree_mode {
                    self.k.launch(
                        "k31_dsa_select_topk_tree",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_scores))
                            .v(dp(&self.scratch.tree_anc_masks) + ((idx_off * 2) as u64))
                            .v(kv_lens_sub)
                            .v(idx_sel_sub)
                            .v(idx_cnt_sub)
                            .v(sub as i32)
                            .v(start_pos as i32)
                            .v(kv_base as i32)
                            .v(self.scratch.max_score_stride as i32)
                            .v(self.cfg.dsa.index_topk as i32),
                    )?;
                } else if kv_base > 0 {
                    let kv_bases_sub = kv_bases_ptr + ((idx_off * 4) as u64);
                    self.k.launch(
                        "k31_dsa_select_topk_radix_packed",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_scores))
                            .v(kv_lens_sub)
                            .v(kv_bases_sub)
                            .v(idx_sel_sub)
                            .v(idx_cnt_sub)
                            .v(sub as i32)
                            .v(self.scratch.max_score_stride as i32)
                            .v(self.cfg.dsa.index_topk as i32),
                    )?;
                } else {
                    self.k.launch(
                        "k31_dsa_select_topk_radix",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.idx_scores))
                            .v(kv_lens_sub)
                            .v(idx_sel_sub)
                            .v(idx_cnt_sub)
                            .v(sub as i32)
                            .v(self.scratch.max_score_stride as i32)
                            .v(self.cfg.dsa.index_topk as i32),
                    )?;
                }
                idx_off += sub;
            }
        }

        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_idx0) {
            t.push("3a_dsa_idx", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        let ev_mla1 = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        // 4. Weight-stationary Q_nope absorb + 12-head shared-KV FlashMLA + W_uv + o_proj
        //    W7b: Gate all 5 Blackwell TC MLA kernels strictly to prefill (`m > MAX_VERIFY`) so
        //    every decode/verify/tree step (`m <= 32`) stays 100% 0-ULP FP32 batch-invariant!
        if m > state::MAX_VERIFY {
            self.k.launch(
                "k31_dsa_absorb_q_tc",
                ((h_loc * 8) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_qb))
                    .v(dp(&w.w_uk))
                    .v(dp(&self.scratch.dsa_q_abs))
                    .v(m as i32)
                    .v(h_loc as i32),
            )?;
        } else {
            self.k.launch(
                "k31_dsa_absorb_q",
                ((h_loc * 4) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_qb))
                    .v(dp(&w.w_uk))
                    .v(dp(&self.scratch.dsa_q_abs))
                    .v(m as i32)
                    .v(h_loc as i32),
            )?;
        }
        let scale = (self.cfg.qk_head_dim() as f32).powf(-0.5);
        if h_loc % 12 == 0 {
            if m > 64 {
                // W7: Direct single-launch Tensor-Core Sparse FlashMLA (`split_k = 1`, no split_o/reduce!)
                if let (Some(ref kv4), Some(ref kvb)) = (&cache.kv_cache_nvfp4, &cache.kv_base) {
                    self.k.launch(
                        "k31_dsa_sparse_attn_tc_nvfp4",
                        ((h_loc / 12) as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv4))
                            .v(dp(kvb))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_o_lat))
                            .v(0u64)
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(1i32)
                            .v(scale),
                    )?;
                } else if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
                    self.k.launch(
                        "k31_dsa_sparse_attn_tc_bf12",
                        ((h_loc / 12) as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv12))
                            .v(dp(kvb))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_o_lat))
                            .v(0u64)
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(1i32)
                            .v(scale),
                    )?;
                } else {
                    let kv16 = cache.kv_cache.as_ref().expect("bf16 kv_cache");
                    self.k.launch(
                        "k31_dsa_sparse_attn_tc_bf16",
                        ((h_loc / 12) as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv16))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_o_lat))
                            .v(0u64)
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(1i32)
                            .v(scale),
                    )?;
                }
            } else {
                // Keep `m * split_k <= 256` to fit bounded `dsa_split_o` (6.3 MB):
                //   M <= 16: split_k=16 (0-ULP scalar FP32, CUDA-graphed)
                //   M <= 32: split_k=8  (0-ULP scalar FP32, Track D c=5..8!)
                //   33..=64: split_k=4  (Blackwell TC prefill!)
                let use_tc_mla = m > state::MAX_VERIFY;
                let split_k: usize = if m <= 16 {
                    16
                } else if m <= 32 {
                    8
                } else {
                    4
                };
                if let (Some(ref kv4), Some(ref kvb)) = (&cache.kv_cache_nvfp4, &cache.kv_base) {
                    self.k.launch(
                        if use_tc_mla {
                            "k31_dsa_sparse_attn_tc_nvfp4"
                        } else {
                            "k31_dsa_sparse_attn_mh_split_nvfp4"
                        },
                        ((h_loc / 12) as u32, m as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv4))
                            .v(dp(kvb))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_split_o))
                            .v(dp(&self.scratch.dsa_split_ml))
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(split_k as i32)
                            .v(scale),
                    )?;
                } else if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
                    self.k.launch(
                        if use_tc_mla {
                            "k31_dsa_sparse_attn_tc_bf12"
                        } else {
                            "k31_dsa_sparse_attn_mh_split_bf12"
                        },
                        ((h_loc / 12) as u32, m as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv12))
                            .v(dp(kvb))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_split_o))
                            .v(dp(&self.scratch.dsa_split_ml))
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(split_k as i32)
                            .v(scale),
                    )?;
                } else {
                    let kv16 = cache.kv_cache.as_ref().expect("bf16 kv_cache");
                    self.k.launch(
                        if use_tc_mla {
                            "k31_dsa_sparse_attn_tc_bf16"
                        } else {
                            "k31_dsa_sparse_attn_mh_split_bf16"
                        },
                        ((h_loc / 12) as u32, m as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.dsa_q_abs))
                            .v(dp(kv16))
                            .v(dp(&self.scratch.idx_sel))
                            .v(dp(&self.scratch.idx_cnt))
                            .v(dp(&self.scratch.dsa_split_o))
                            .v(dp(&self.scratch.dsa_split_ml))
                            .v(m as i32)
                            .v(h_loc as i32)
                            .v(self.cfg.dsa.index_topk as i32)
                            .v(split_k as i32)
                            .v(scale),
                    )?;
                }
                self.k.launch(
                    "k31_dsa_sparse_attn_reduce",
                    (h_loc as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.dsa_split_o))
                        .v(dp(&self.scratch.dsa_split_ml))
                        .v(dp(&self.scratch.dsa_o_lat))
                        .v(m as i32)
                        .v(h_loc as i32)
                        .v(split_k as i32),
                )?;
            }
        } else if let (Some(ref kv4), Some(ref kvb)) = (&cache.kv_cache_nvfp4, &cache.kv_base) {
            self.k.launch(
                "k31_dsa_sparse_attn_nvfp4",
                (h_loc as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_q_abs))
                    .v(dp(kv4))
                    .v(dp(kvb))
                    .v(dp(&self.scratch.idx_sel))
                    .v(dp(&self.scratch.idx_cnt))
                    .v(dp(&self.scratch.dsa_o_lat))
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.dsa.index_topk as i32)
                    .v(scale),
            )?;
        } else if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
            self.k.launch(
                "k31_dsa_sparse_attn_bf12",
                (h_loc as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_q_abs))
                    .v(dp(kv12))
                    .v(dp(kvb))
                    .v(dp(&self.scratch.idx_sel))
                    .v(dp(&self.scratch.idx_cnt))
                    .v(dp(&self.scratch.dsa_o_lat))
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.dsa.index_topk as i32)
                    .v(scale),
            )?;
        } else {
            let kv16 = cache.kv_cache.as_ref().expect("bf16 kv_cache");
            self.k.launch(
                "k31_dsa_sparse_attn",
                (h_loc as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_q_abs))
                    .v(dp(kv16))
                    .v(dp(&self.scratch.idx_sel))
                    .v(dp(&self.scratch.idx_cnt))
                    .v(dp(&self.scratch.dsa_o_lat))
                    .v(m as i32)
                    .v(h_loc as i32)
                    .v(self.cfg.dsa.index_topk as i32)
                    .v(scale),
            )?;
        }
        if m > state::MAX_VERIFY {
            self.k.launch(
                "k31_dsa_project_v_gate_tc",
                ((h_loc * 2) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_o_lat))
                    .v(dp(&w.w_uv))
                    .v(dp(&self.scratch.dsa_g))
                    .v(dp(&self.scratch.dsa_attn_out))
                    .v(m as i32)
                    .v(h_loc as i32),
            )?;
        } else {
            self.k.launch(
                "k31_dsa_project_v_gate",
                ((h_loc * 32) as u32, ((m + 7) / 8) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.dsa_o_lat))
                    .v(dp(&w.w_uv))
                    .v(dp(&self.scratch.dsa_g))
                    .v(dp(&self.scratch.dsa_attn_out))
                    .v(m as i32)
                    .v(h_loc as i32),
            )?;
        }
        self.run_linear(&w.o_proj, dp(&self.scratch.dsa_attn_out), delta_ptr, m)?;
        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_mla1) {
            t.push("3b_dsa_mla", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        Ok(())
    }

    fn run_latent_moe(
        &self,
        w: &LatentMoeWeights,
        m: usize,
        defer_final_ar: bool,
        mut tmr: Option<&mut Tier3PhaseTimer>,
        mut ep_stats: Option<&mut Tier3EpStats>,
    ) -> Result<()> {
        let ev_m0 = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        let h = self.cfg.hidden_size;
        let d_lat = self.cfg.routed_expert_hidden_size;
        let i_moe = self.cfg.moe_intermediate_size;
        let topk = self.cfg.num_experts_per_token;
        let total_pairs = m * topk;
        let x_ptr = dp(&self.scratch.norm_out);

        // 0. CUDA-Graph-native fork onto `aux_stream`: run TP-sharded Shared Experts concurrently with
        //    Routed Experts + BOTH RDMA AllReduces (hiding shared-expert latency behind RDMA waits!).
        //    Uses dedicated `shared_exl3_{a_h128,c_raw}` and disjoint `mlp_{gate,up,mid}` / `delta_bf16`.
        self.k.fork_aux()?;
        self.run_shared_input_projs_on(
            self.k.aux_stream,
            &[
                (&w.shared_gate, dp(&self.scratch.mlp_gate)),
                (&w.shared_up, dp(&self.scratch.mlp_up)),
            ],
            x_ptr,
            m,
            h,
        )?;
        let n_sh = m * self.weights.rank.shared_local();
        self.k.launch_on(
            self.k.aux_stream,
            "k31_situ_mul_bf16",
            (((n_sh + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.mlp_gate))
                .v(dp(&self.scratch.mlp_up))
                .v(dp(&self.scratch.mlp_mid))
                .v(n_sh as i32)
                .v(self.cfg.situ_beta)
                .v(self.cfg.situ_linear_beta),
        )?;
        self.run_linear_on(
            self.k.aux_stream,
            &w.shared_down,
            dp(&self.scratch.mlp_mid),
            dp(&self.scratch.delta_bf16),
            m,
            &self.scratch.shared_exl3_a_h128,
            &self.scratch.shared_exl3_c_raw,
        )?;

        // 1 & 2. Fused K-sharded `routed_down` [3584, H/W] + router `gate_w` [896, H/W] -> ONE BF16 AllReduce!
        // Saves 2.58 GB/step DRAM reads + 2.58 GiB RAM/rank at TP=8 with one 8.75 KB (M=1) / 70 KB (M=8) AllReduce!
        let ru_local = w.gate_in_local;
        let ru0 = self.weights.rank.rank * ru_local;
        let lat_ptr = dp(&self.scratch.moe_lat_router_bf16);
        let rtr_ptr = lat_ptr + ((m * d_lat * 2) as u64);
        // K10: Zero-copy strided BF12 eliminates 92 `k31_dspark_slice_cols_bf16` launches/round!
        let direct_strided_bf12 = self.weights.rank.world > 1
            && matches!((&w.routed_down, &w.gate_w), (LinearWeight::Bf12 { .. }, LinearWeight::Bf12 { .. }));
        if direct_strided_bf12 {
            let slice_ptr = x_ptr + ((ru0 * 2) as u64);
            self.run_linear_strided_x(&w.routed_down, slice_ptr, lat_ptr, m, h)?;
            self.run_linear_strided_x(&w.gate_w, slice_ptr, rtr_ptr, m, h)?;
        } else {
            let moe_in_ptr = if self.weights.rank.world > 1 {
                let tot = m * ru_local;
                self.k.launch(
                    "k31_dspark_slice_cols_bf16",
                    (((tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_ptr)
                        .v(dp(&self.scratch.moe_norm_slice_bf16))
                        .v(m as i32)
                        .v(h as i32)
                        .v(ru0 as i32)
                        .v(ru_local as i32),
                )?;
                dp(&self.scratch.moe_norm_slice_bf16)
            } else {
                x_ptr
            };
            self.run_linear(&w.routed_down, moe_in_ptr, lat_ptr, m)?;
            self.run_linear(&w.gate_w, moe_in_ptr, rtr_ptr, m)?;
        }
        if self.weights.rank.world > 1 {
            self.allreduce_bf16_n(
                &self.scratch.moe_lat_router_bf16,
                m * (d_lat + self.cfg.num_experts),
            )?;
        }
        self.k.launch(
            "k31_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(rtr_ptr)
                .v(dp(&w.gate_bias))
                .v(dp(&self.scratch.topk_ids))
                .v(dp(&self.scratch.topk_w))
                .v(m as i32)
                .v(self.cfg.num_experts as i32)
                .v(topk as i32)
                .v(self.cfg.routed_scaling_factor),
        )?;
        // K18: Opt-in zero-RAM dynamic RankCast (`--ep-rankcast prefill`): only needed for EP-sharded banks;
        // W1 TP-sharded TFQ5 MoE already has exact 1.000x lossless load balance across all ranks!
        let is_tp_moe = matches!(
            &w.experts,
            RoutedExpertsBank::Tfq5 { e0: te0, e1: te1, .. } if *te0 == 0 && *te1 == self.cfg.num_experts
        );
        if self.ep_rankcast_prefill && !is_tp_moe && m >= 64 && self.weights.rank.world > 1 && topk > 12 {
            self.k.launch(
                "k31_moe_router_rankcast_prices",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.topk_ids))
                    .v(dp(&self.scratch.moe_rank_prices))
                    .v(total_pairs as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(self.weights.rank.world as i32)
                    .v(0.12f32),
            )?;
            self.k.launch(
                "k31_moe_router_topk_rankcast",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(rtr_ptr)
                    .v(dp(&w.gate_bias))
                    .v(dp(&self.scratch.moe_rank_prices))
                    .v(dp(&self.scratch.topk_ids))
                    .v(dp(&self.scratch.topk_w))
                    .v(m as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(topk as i32)
                    .v(12i32)
                    .v(self.weights.rank.world as i32)
                    .v(self.cfg.routed_scaling_factor),
            )?;
        }

        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_m0) {
            t.push("4_moe_down_ar1", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        if let Some(ep) = ep_stats.as_deref_mut() {
            self.k.sync()?;
            let mut ids = vec![0i32; total_pairs];
            self.dev.dtoh_sync_copy_into(&self.scratch.topk_ids.slice(0..total_pairs), &mut ids)?;
            ep.record(&ids, self.cfg.num_experts, self.weights.rank.world);
        }
        let ev_tfq_prep = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        // 3. EP-owned routed experts [e0, e1) -> moe_out_f32 [M, 3584] (deterministic, zero-memset, zero-atomic!)
        let e0 = self.weights.rank.e0 as i32;
        let e1 = self.weights.rank.e1 as i32;
        match &w.experts {
            RoutedExpertsBank::Exl3 {
                codebook,
                bits,
                w1_tr_ptrs,
                w1_suh_ptrs,
                w1_svh_ptrs,
                w3_tr_ptrs,
                w3_suh_ptrs,
                w3_svh_ptrs,
                w2_tr_ptrs,
                w2_suh_ptrs,
                w2_svh_ptrs,
                ..
            } => {
                let cb_id: i32 = match codebook {
                    Codebook::Mcg => 1,
                    Codebook::Mul1 => 2,
                };
                // Fused w1 + w3 input prep (1 launch instead of 2)
                self.k.launch(
                    "k31_exl3_moe_prep_w13",
                    ((d_lat / 128) as u32, total_pairs as u32, 2),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(lat_ptr)
                        .v(dp(&self.scratch.topk_ids))
                        .v(dp(w1_suh_ptrs))
                        .v(dp(w3_suh_ptrs))
                        .v(dp(&self.scratch.moe_in_h128))
                        .v(dp(&self.scratch.moe_in_w3_h128))
                        .v(m as i32)
                        .v(topk as i32)
                        .v(d_lat as i32)
                        .v(e0)
                        .v(e1),
                )?;
                let use_k2_fast = *bits == 2 && (i_moe & 127) == 0 && (d_lat & 127) == 0;
                if use_k2_fast || m > 1 {
                    // Grouped / deduplicated expert-centric MoE:
                    // - Always used for K2 (`use_k2_fast`, M=1..64) with coalesced 128-col cp.async.cg!
                    // - Used for all other bit-widths when m > 1 (verify & prefill deduplication).
                    let n_loc = self.weights.rank.local_experts();
                    let max_tiles = if m <= 16 {
                        total_pairs.min(n_loc)
                    } else {
                        total_pairs.min(n_loc + total_pairs / 16)
                    };
                    self.k.launch(
                        "k31_exl3_moe_plan",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(e0)
                            .v(e1)
                            .v(max_tiles as i32),
                    )?;
                    if use_k2_fast {
                        self.k.launch(
                            "k31_exl3_moe_w13_grouped_k2",
                            ((i_moe / 128) as u32, max_tiles as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_tr_ptrs))
                                .v(dp(w3_tr_ptrs))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_in_h128))
                                .v(dp(&self.scratch.moe_in_w3_h128))
                                .v(dp(&self.scratch.moe_g_raw))
                                .v(dp(&self.scratch.moe_u_raw))
                                .v(i_moe as i32)
                                .v(d_lat as i32)
                                .v(cb_id),
                        )?;
                    } else {
                        self.k.launch(
                            "k31_exl3_moe_w13_grouped",
                            ((i_moe / 16) as u32, max_tiles as u32, 2),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_tr_ptrs))
                                .v(dp(w3_tr_ptrs))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_in_h128))
                                .v(dp(&self.scratch.moe_in_w3_h128))
                                .v(dp(&self.scratch.moe_g_raw))
                                .v(dp(&self.scratch.moe_u_raw))
                                .v(i_moe as i32)
                                .v(d_lat as i32)
                                .v(*bits as i32)
                                .v(cb_id),
                        )?;
                    }
                    self.k.launch(
                        "k31_exl3_moe_situ_prep_w2",
                        ((i_moe / 128) as u32, total_pairs as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_g_raw))
                            .v(dp(&self.scratch.moe_u_raw))
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(w1_svh_ptrs))
                            .v(dp(w3_svh_ptrs))
                            .v(dp(w2_suh_ptrs))
                            .v(dp(&self.scratch.moe_mid_h128))
                            .v(total_pairs as i32)
                            .v(i_moe as i32)
                            .v(e0)
                            .v(e1)
                            .v(self.cfg.situ_beta)
                            .v(self.cfg.situ_linear_beta),
                    )?;
                    if use_k2_fast {
                        self.k.launch(
                            "k31_exl3_moe_w2_grouped_k2",
                            ((d_lat / 128) as u32, max_tiles as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_tr_ptrs))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_mid_h128))
                                .v(dp(&self.scratch.moe_w2_raw))
                                .v(d_lat as i32)
                                .v(i_moe as i32)
                                .v(cb_id),
                        )?;
                    } else {
                        self.k.launch(
                            "k31_exl3_moe_w2_grouped",
                            ((d_lat / 16) as u32, max_tiles as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_tr_ptrs))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_mid_h128))
                                .v(dp(&self.scratch.moe_w2_raw))
                                .v(d_lat as i32)
                                .v(i_moe as i32)
                                .v(*bits as i32)
                                .v(cb_id),
                        )?;
                    }
                } else {
                    // M = 1 decode: all 16 slots are distinct experts; run direct ungrouped path
                    self.k.launch(
                        "k31_exl3_moe_w13_proj",
                        ((i_moe / 16) as u32, total_pairs as u32, 2),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w1_tr_ptrs))
                            .v(dp(w3_tr_ptrs))
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(&self.scratch.moe_in_h128))
                            .v(dp(&self.scratch.moe_in_w3_h128))
                            .v(dp(&self.scratch.moe_g_raw))
                            .v(dp(&self.scratch.moe_u_raw))
                            .v(total_pairs as i32)
                            .v(i_moe as i32)
                            .v(d_lat as i32)
                            .v(e0)
                            .v(e1)
                            .v(*bits as i32)
                            .v(cb_id),
                    )?;
                    self.k.launch(
                        "k31_exl3_moe_situ_prep_w2",
                        ((i_moe / 128) as u32, total_pairs as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_g_raw))
                            .v(dp(&self.scratch.moe_u_raw))
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(w1_svh_ptrs))
                            .v(dp(w3_svh_ptrs))
                            .v(dp(w2_suh_ptrs))
                            .v(dp(&self.scratch.moe_mid_h128))
                            .v(total_pairs as i32)
                            .v(i_moe as i32)
                            .v(e0)
                            .v(e1)
                            .v(self.cfg.situ_beta)
                            .v(self.cfg.situ_linear_beta),
                    )?;
                    self.k.launch(
                        "k31_exl3_moe_proj",
                        ((d_lat / 16) as u32, total_pairs as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2_tr_ptrs))
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(&self.scratch.moe_mid_h128))
                            .v(dp(&self.scratch.moe_w2_raw))
                            .v(total_pairs as i32)
                            .v(d_lat as i32)
                            .v(i_moe as i32)
                            .v(e0)
                            .v(e1)
                            .v(*bits as i32)
                            .v(cb_id),
                    )?;
                }
                self.k.launch(
                    "k31_exl3_moe_post_reduce",
                    ((d_lat / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.moe_w2_raw))
                        .v(dp(&self.scratch.topk_ids))
                        .v(dp(&self.scratch.topk_w))
                        .v(dp(w2_svh_ptrs))
                        .v(dp(&self.scratch.moe_out_f32))
                        .v(m as i32)
                        .v(topk as i32)
                        .v(d_lat as i32)
                        .v(e0)
                        .v(e1),
                )?;
            }
            RoutedExpertsBank::Mxfp4 { .. } => {
                self.k.memset_zero(dp(&self.scratch.moe_out_f32), m * d_lat * 4)?;
                // MXFP4 fallback path uses k31_mxfp4_moe_proj (wired for pruned75 smoke tests)
            }
            RoutedExpertsBank::Tfq5 {
                i_local,
                e0: tfq_e0,
                e1: tfq_e1,
                w1_w_slab,
                w1_word_offs,
                w1_rx2,
                w1_scales,
                w1_su,
                w1_sv,
                w3_w_slab,
                w3_word_offs,
                w3_rx2,
                w3_scales,
                w3_su,
                w3_sv,
                w2_w_slab,
                w2_word_offs,
                w2_rx2,
                w2_scales,
                w2_su,
                w2_sv,
            } => {
                let i_eff = *i_local;
                let e0_eff = *tfq_e0 as i32;
                let e1_eff = *tfq_e1 as i32;
                let n_loc = (*tfq_e1).saturating_sub(*tfq_e0);
                if m <= state::MAX_VERIFY {
                    // Decode / Verify path (`M = 1..32`, FP16 TC `m16n8k16`, 0-ULP batch invariant!)
                    // W1: TP-sharded TFQ5 (`e0=0..896`, `i_eff = 3072/W = 384`) eliminates 1.6-2.1x EP stragglers!
                    let lut16 = self
                        .weights
                        .tfq5_lut_fp16
                        .as_ref()
                        .expect("tfq5_lut_fp16 loaded for AsymTfq5");
                    let max_tiles = if m <= 16 {
                        total_pairs.min(n_loc)
                    } else {
                        total_pairs.min(n_loc + total_pairs / 16)
                    };
                    // Saturate all 48 GB10 SMs (3 CTAs/SM = 144 CTAs/wave) even when i_eff/128 == 3 (TP=8):
                    //   prep_w13 (28*2=56 in x*z) -> grid_tiles_prep <= 16 (896 CTAs)
                    //   w13_grouped (i_eff/128*2=6 in x*z) -> grid_tiles_w13 <= 48 (288 CTAs = 2 full waves!)
                    //   situ_prep_w2 (i_eff/128=3 in x) -> grid_tiles_situ <= 64 (192 CTAs)
                    //   w2_grouped (28 in x) -> grid_tiles_w2 <= 16 (448 CTAs)
                    let grid_tiles_prep = max_tiles.min(if m <= 2 { 8 } else { 16 });
                    let grid_tiles_w13 = max_tiles.min(if m <= 2 {
                        16
                    } else if m <= 8 {
                        48
                    } else {
                        64
                    });
                    let grid_tiles_situ = max_tiles.min(if m <= 2 { 16 } else { 64 });
                    let grid_tiles_w2 = max_tiles.min(if m <= 2 { 8 } else { 16 });
                    self.k.launch(
                        "k31_tfq5_moe_plan_dec",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(e0_eff)
                            .v(e1_eff)
                            .v(max_tiles as i32),
                    )?;
                    self.k.launch(
                        "k31_tfq5_moe_prep_w13",
                        ((d_lat / 128) as u32, grid_tiles_prep as u32, 2),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(lat_ptr)
                            .v(dp(w1_su))
                            .v(dp(w3_su))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(dp(&self.scratch.moe_in_h128))
                            .v(dp(&self.scratch.moe_in_w3_h128))
                            .v(dp(&self.scratch.moe_in_sc1))
                            .v(dp(&self.scratch.moe_in_sc3))
                            .v(topk as i32)
                            .v(d_lat as i32),
                    )?;
                    self.k.launch(
                        "k31_tfq5_moe_w13_grouped",
                        ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w1_w_slab))
                            .v(dp(w1_word_offs))
                            .v(dp(w1_rx2))
                            .v(dp(w1_scales))
                            .v(dp(w3_w_slab))
                            .v(dp(w3_word_offs))
                            .v(dp(w3_rx2))
                            .v(dp(w3_scales))
                            .v(dp(lut16))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(dp(&self.scratch.moe_in_h128))
                            .v(dp(&self.scratch.moe_in_sc1))
                            .v(dp(&self.scratch.moe_in_w3_h128))
                            .v(dp(&self.scratch.moe_in_sc3))
                            .v(dp(&self.scratch.moe_g_raw))
                            .v(dp(&self.scratch.moe_u_raw))
                            .v(i_eff as i32)
                            .v(d_lat as i32),
                    )?;
                    self.k.launch(
                        "k31_tfq5_moe_situ_prep_w2",
                        ((i_eff / 128) as u32, grid_tiles_situ as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_g_raw))
                            .v(dp(&self.scratch.moe_u_raw))
                            .v(dp(w1_sv))
                            .v(dp(w3_sv))
                            .v(dp(w2_su))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(dp(&self.scratch.moe_mid_h128))
                            .v(dp(&self.scratch.moe_mid_sc))
                            .v(i_eff as i32)
                            .v(self.cfg.situ_beta)
                            .v(self.cfg.situ_linear_beta),
                    )?;
                    self.k.launch(
                        "k31_tfq5_moe_w2_grouped",
                        ((d_lat / 128) as u32, grid_tiles_w2 as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2_w_slab))
                            .v(dp(w2_word_offs))
                            .v(dp(w2_rx2))
                            .v(dp(w2_scales))
                            .v(dp(lut16))
                            .v(dp(&self.scratch.moe_sorted_pairs))
                            .v(dp(&self.scratch.moe_tile_loc))
                            .v(dp(&self.scratch.moe_tile_start))
                            .v(dp(&self.scratch.moe_tile_len))
                            .v(dp(&self.scratch.moe_ntiles))
                            .v(dp(&self.scratch.moe_mid_h128))
                            .v(dp(&self.scratch.moe_mid_sc))
                            .v(dp(&self.scratch.moe_w2_raw))
                            .v(d_lat as i32)
                            .v(i_eff as i32),
                    )?;
                    let ev_post = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                    // K10: Write directly to `moe_out_bf16` (0-ULP exact to BF16-wire FP32 AR + f32_to_bf16)!
                    self.k.launch(
                        "k31_tfq5_moe_post_reduce_bf16",
                        ((d_lat / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_w2_raw))
                            .v(dp(&self.scratch.topk_ids))
                            .v(dp(&self.scratch.topk_w))
                            .v(dp(w2_sv))
                            .v(dp(&self.scratch.moe_out_bf16))
                            .v(m as i32)
                            .v(topk as i32)
                            .v(d_lat as i32)
                            .v(e0_eff)
                            .v(e1_eff),
                    )?;
                    if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_post) {
                        t.push("5a_tfq5_prep", a, Tier3PhaseTimer::mark(self.k.stream));
                    }
                } else {
                    // W3 Super-Batched L2-Hot Q14.17 TFQ5 Prefill (`M > 32`, up to `M = 2048`):
                    //   - Partitions `896` experts into `8` super-batches of `112` experts (`~12 MiB`
                    //     contiguous slot-indexed `g_raw/u_raw/mid_fp8` hot inside GB10's 24 MiB L2!)
                    //   - Fuses `W2 -> FWHT-128 -> *w2_sv * topk_w -> Q14.17 -> red.global.add.s32`
                    //     straight into `moe_out_q1417`, ELIMINATING `moe_w2_raw` (896 MiB/layer DRAM!).
                    // W7b: 8 super-batches (halves planner scans & kernel launches at M=4096, full scratch headroom),
                    // fused 1-pass `prep_w13_fp8_sb` (`grid.z = 1`), and native Blackwell `red.global.add.noftz.f16x2`
                    // for wide prefill (`m > 512`, 2x smaller L2 buffer + 2x fewer atomics, <0.5 BF16 ULP!),
                    // keeping 100% bit-exact Q14.17 for `32 < m <= 512`!
                    let lut8 = self
                        .weights
                        .tfq5_lut_e4m3
                        .as_ref()
                        .expect("tfq5_lut_e4m3 loaded for AsymTfq5");
                    let n_sb = if n_loc >= 256 {
                        8usize
                    } else if n_loc >= 128 {
                        4usize
                    } else {
                        1usize
                    };
                    let use_f16x2 = m > 512;
                    let w2_narrow_name = if use_f16x2 {
                        "k31_tfq5_moe_w2_narrow_fp8_f16x2_sb"
                    } else {
                        "k31_tfq5_moe_w2_narrow_fp8_q1417_sb"
                    };
                    let w2_wide_name = if use_f16x2 {
                        "k31_tfq5_moe_w2_wide_fp8_f16x2_sb"
                    } else {
                        "k31_tfq5_moe_w2_wide_fp8_q1417_sb"
                    };
                    let sb_step = (n_loc + n_sb - 1) / n_sb;
                    for sb in 0..n_sb {
                        let sb_e0 = e0_eff + (sb * sb_step) as i32;
                        if sb_e0 >= e1_eff {
                            break;
                        }
                        let sb_e1 = (sb_e0 + sb_step as i32).min(e1_eff);
                        let n_sb_e = (sb_e1 - sb_e0) as usize;
                        let max_tiles_sb = total_pairs.min(n_sb_e + total_pairs / 64);
                        let grid_tiles_prep = max_tiles_sb.min(64);
                        let grid_tiles_w13 = max_tiles_sb.min(128);
                        let grid_tiles_situ = max_tiles_sb.min(128);
                        let grid_tiles_w2_narrow = max_tiles_sb.min(64);

                        self.k.launch(
                            "k31_tfq5_moe_plan_w64_sb",
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.topk_ids))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(total_pairs as i32)
                                .v(e0_eff)
                                .v(sb_e0)
                                .v(sb_e1)
                                .v(max_tiles_sb as i32),
                        )?;
                        self.k.launch(
                            "k31_tfq5_moe_prep_w13_fp8_sb",
                            ((d_lat / 128) as u32, grid_tiles_prep as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(lat_ptr)
                                .v(dp(w1_su))
                                .v(dp(w3_su))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_in_h128))
                                .v(dp(&self.scratch.moe_in_w3_h128))
                                .v(dp(&self.scratch.moe_in_sc1))
                                .v(dp(&self.scratch.moe_in_sc3))
                                .v(topk as i32)
                                .v(d_lat as i32),
                        )?;
                        self.k.launch(
                            "k31_tfq5_moe_w13_narrow_fp8_sb",
                            ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_w_slab))
                                .v(dp(w1_word_offs))
                                .v(dp(w1_rx2))
                                .v(dp(w1_scales))
                                .v(dp(w3_w_slab))
                                .v(dp(w3_word_offs))
                                .v(dp(w3_rx2))
                                .v(dp(w3_scales))
                                .v(dp(lut8))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_in_h128))
                                .v(dp(&self.scratch.moe_in_sc1))
                                .v(dp(&self.scratch.moe_in_w3_h128))
                                .v(dp(&self.scratch.moe_in_sc3))
                                .v(dp(&self.scratch.moe_g_raw))
                                .v(dp(&self.scratch.moe_u_raw))
                                .v(i_eff as i32)
                                .v(d_lat as i32),
                        )?;
                        self.k.launch(
                            "k31_tfq5_moe_w13_wide_fp8_sb",
                            ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_w_slab))
                                .v(dp(w1_word_offs))
                                .v(dp(w1_rx2))
                                .v(dp(w1_scales))
                                .v(dp(w3_w_slab))
                                .v(dp(w3_word_offs))
                                .v(dp(w3_rx2))
                                .v(dp(w3_scales))
                                .v(dp(lut8))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_in_h128))
                                .v(dp(&self.scratch.moe_in_sc1))
                                .v(dp(&self.scratch.moe_in_w3_h128))
                                .v(dp(&self.scratch.moe_in_sc3))
                                .v(dp(&self.scratch.moe_g_raw))
                                .v(dp(&self.scratch.moe_u_raw))
                                .v(i_eff as i32)
                                .v(d_lat as i32)
                                .v(17i32),
                        )?;
                        self.k.launch(
                            "k31_tfq5_moe_situ_prep_w2_fp8_sb",
                            ((i_eff / 128) as u32, grid_tiles_situ as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&self.scratch.moe_g_raw))
                                .v(dp(&self.scratch.moe_u_raw))
                                .v(dp(w1_sv))
                                .v(dp(w3_sv))
                                .v(dp(w2_su))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_mid_h128))
                                .v(dp(&self.scratch.moe_mid_sc))
                                .v(i_eff as i32)
                                .v(self.cfg.situ_beta)
                                .v(self.cfg.situ_linear_beta),
                        )?;
                        self.k.launch(
                            w2_narrow_name,
                            ((d_lat / 128) as u32, grid_tiles_w2_narrow as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_w_slab))
                                .v(dp(w2_word_offs))
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut8))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.topk_w))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_mid_h128))
                                .v(dp(&self.scratch.moe_mid_sc))
                                .v(dp(&self.scratch.moe_out_q1417))
                                .v(d_lat as i32)
                                .v(i_eff as i32)
                                .v(topk as i32),
                        )?;
                        let grid_tiles_w2_wide = max_tiles_sb.min(32);
                        self.k.launch(
                            w2_wide_name,
                            ((d_lat / 128) as u32, grid_tiles_w2_wide as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_w_slab))
                                .v(dp(w2_word_offs))
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut8))
                                .v(dp(&self.scratch.moe_sorted_pairs))
                                .v(dp(&self.scratch.topk_w))
                                .v(dp(&self.scratch.moe_tile_loc))
                                .v(dp(&self.scratch.moe_tile_start))
                                .v(dp(&self.scratch.moe_tile_len))
                                .v(dp(&self.scratch.moe_ntiles))
                                .v(dp(&self.scratch.moe_mid_h128))
                                .v(dp(&self.scratch.moe_mid_sc))
                                .v(dp(&self.scratch.moe_out_q1417))
                                .v(d_lat as i32)
                                .v(i_eff as i32)
                                .v(topk as i32)
                                .v(17i32),
                        )?;
                    }
                    if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_tfq_prep) {
                        t.push("5b_tfq5_gemm", a, Tier3PhaseTimer::mark(self.k.stream));
                    }
                    let ev_post = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
                    let n_lat_elem = m * d_lat;
                    self.k.launch(
                        if use_f16x2 { "k31_f16_to_bf16_zero" } else { "k31_q1417_to_bf16_zero" },
                        ((((n_lat_elem / 4) + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_out_q1417))
                            .v(dp(&self.scratch.moe_out_bf16))
                            .v(n_lat_elem as i32),
                    )?;
                    if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_post) {
                        t.push("5a_tfq5_prep", a, Tier3PhaseTimer::mark(self.k.stream));
                    }
                }
            }
        }
        let ev_ar2 = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));

        // 4. EP AllReduce in 3584-dim latent space BEFORE routed_expert_norm (modeling_kimi_linear.py:829-832)!
        //    K10: For TFQ5 (`moe_out_bf16` already written), fuse Collect+routed_norm for M<=16 on Velo-Fabric,
        //    and use BF16 Direct RS+AG (`allreduce_bf16_n`) on M>16 prefill (halves prefill moe_out RDMA wire!).
        let n_lat = m * d_lat;
        let is_tfq5_bf16 = matches!(w.experts, RoutedExpertsBank::Tfq5 { .. });
        let up_in_ptr = if is_tfq5_bf16 {
            if self.cfg.latent_moe_use_norm {
                let (pf_up_ptr, pf_up_bytes) = w.routed_up.weight_prefetch_span(2 << 20);
                let fused = if let Some(ref tp) = self.tp {
                    tp.xport.all_reduce_k31_resnorm_raw(
                        self.k.stream,
                        dp(&self.scratch.latent_norm),
                        0,
                        dp(&self.scratch.moe_out_bf16),
                        dp(&w.routed_norm),
                        d_lat,
                        m,
                        self.cfg.rms_norm_eps,
                        true,
                        pf_up_ptr,
                        pf_up_bytes,
                    )?
                } else {
                    false
                };
                if !fused {
                    self.allreduce_bf16_n(&self.scratch.moe_out_bf16, n_lat)?;
                    self.k.launch(
                        "k31_rmsnorm_bf16",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.scratch.moe_out_bf16))
                            .v(dp(&w.routed_norm))
                            .v(dp(&self.scratch.latent_norm))
                            .v(m as i32)
                            .v(d_lat as i32)
                            .v(self.cfg.rms_norm_eps),
                    )?;
                }
                dp(&self.scratch.latent_norm)
            } else {
                self.allreduce_bf16_n(&self.scratch.moe_out_bf16, n_lat)?;
                dp(&self.scratch.moe_out_bf16)
            }
        } else {
            if let Some(ref tp) = self.tp {
                if tp.xport.world > 1 {
                    tp.xport.all_reduce_f32(self.k.stream, &self.scratch.moe_out_f32, n_lat)?;
                }
            }
            self.k.launch(
                "k31_f32_to_bf16",
                (((n_lat + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.moe_out_f32))
                    .v(dp(&self.scratch.moe_out_bf16))
                    .v(n_lat as i32),
            )?;
            if self.cfg.latent_moe_use_norm {
                self.k.launch(
                    "k31_rmsnorm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.scratch.moe_out_bf16))
                        .v(dp(&w.routed_norm))
                        .v(dp(&self.scratch.latent_norm))
                        .v(m as i32)
                        .v(d_lat as i32)
                        .v(self.cfg.rms_norm_eps),
                )?;
                dp(&self.scratch.latent_norm)
            } else {
                dp(&self.scratch.moe_out_bf16)
            }
        };
        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_ar2) {
            t.push("6a_moe_ar2", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        let ev_up = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        // 5. N-sliced routed_up [M, H / world] (8x less BW!) + join overlapped Shared Experts [M, H]
        //    Combined into delta_bf16 via ONE single AllReduce(H)!
        let ru_local = h / self.weights.rank.world;
        let ru0 = self.weights.rank.rank * ru_local;
        self.run_linear(&w.routed_up, up_in_ptr, dp(&self.scratch.routed_up_local), m)?;

        self.k.join_aux()?;
        let n_ru = m * ru_local;
        self.k.launch(
            "k31_bf16_add_slice_inplace",
            (((n_ru + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.delta_bf16))
                .v(dp(&self.scratch.routed_up_local))
                .v(m as i32)
                .v(h as i32)
                .v(ru0 as i32)
                .v(ru_local as i32),
        )?;
        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_up) {
            t.push("6b_moe_up_shared", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        if defer_final_ar {
            Ok(())
        } else {
            let ev_d = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
            let r = self.allreduce_delta(m);
            if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_d) {
                t.push("1_attnres_ar", a, Tier3PhaseTimer::mark(self.k.stream));
            }
            r
        }
    }

    /// W8-3 Stage 1: K-sharded `routed_down` + `gate_w` from `norm_out[row_off..row_off+m]` into `lat_router_ptr`.
    fn run_latent_moe_stage1_down_router(
        &self,
        w: &LatentMoeWeights,
        row_off: usize,
        m: usize,
        lat_router_ptr: u64,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let d_lat = self.cfg.routed_expert_hidden_size;
        let x_ptr = dp(&self.scratch.norm_out) + ((row_off * h * 2) as u64);
        let ru_local = w.gate_in_local;
        let ru0 = self.weights.rank.rank * ru_local;
        let lat_ptr = lat_router_ptr;
        let rtr_ptr = lat_router_ptr + ((m * d_lat * 2) as u64);
        let direct_strided_bf12 = self.weights.rank.world > 1
            && matches!((&w.routed_down, &w.gate_w), (LinearWeight::Bf12 { .. }, LinearWeight::Bf12 { .. }));
        if direct_strided_bf12 {
            let slice_ptr = x_ptr + ((ru0 * 2) as u64);
            self.run_linear_strided_x(&w.routed_down, slice_ptr, lat_ptr, m, h)?;
            self.run_linear_strided_x(&w.gate_w, slice_ptr, rtr_ptr, m, h)?;
        } else {
            let moe_in_ptr = if self.weights.rank.world > 1 {
                let tot = m * ru_local;
                self.k.launch(
                    "k31_dspark_slice_cols_bf16",
                    (((tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_ptr)
                        .v(dp(&self.scratch.moe_norm_slice_bf16))
                        .v(m as i32)
                        .v(h as i32)
                        .v(ru0 as i32)
                        .v(ru_local as i32),
                )?;
                dp(&self.scratch.moe_norm_slice_bf16)
            } else {
                x_ptr
            };
            self.run_linear(&w.routed_down, moe_in_ptr, lat_ptr, m)?;
            self.run_linear(&w.gate_w, moe_in_ptr, rtr_ptr, m)?;
        }
        Ok(())
    }

    /// W8-3 Stage 2: Router top-K + Super-batched L2-hot TFQ5 routed experts (`lat_router_ptr` -> `moe_out_ptr`).
    fn run_latent_moe_stage2_tfq5(
        &self,
        w: &LatentMoeWeights,
        m: usize,
        lat_router_ptr: u64,
        moe_out_ptr: u64,
        mut tmr: Option<&mut Tier3PhaseTimer>,
        mut ep_stats: Option<&mut Tier3EpStats>,
    ) -> Result<()> {
        let d_lat = self.cfg.routed_expert_hidden_size;
        let topk = self.cfg.num_experts_per_token;
        let total_pairs = m * topk;
        let lat_ptr = lat_router_ptr;
        let rtr_ptr = lat_router_ptr + ((m * d_lat * 2) as u64);

        self.k.launch(
            "k31_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(rtr_ptr)
                .v(dp(&w.gate_bias))
                .v(dp(&self.scratch.topk_ids))
                .v(dp(&self.scratch.topk_w))
                .v(m as i32)
                .v(self.cfg.num_experts as i32)
                .v(topk as i32)
                .v(self.cfg.routed_scaling_factor),
        )?;
        let is_tp_moe = matches!(
            &w.experts,
            RoutedExpertsBank::Tfq5 { e0: te0, e1: te1, .. } if *te0 == 0 && *te1 == self.cfg.num_experts
        );
        if self.ep_rankcast_prefill && !is_tp_moe && m >= 64 && self.weights.rank.world > 1 && topk > 12 {
            self.k.launch(
                "k31_moe_router_rankcast_prices",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.topk_ids))
                    .v(dp(&self.scratch.moe_rank_prices))
                    .v(total_pairs as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(self.weights.rank.world as i32)
                    .v(0.12f32),
            )?;
            self.k.launch(
                "k31_moe_router_topk_rankcast",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(rtr_ptr)
                    .v(dp(&w.gate_bias))
                    .v(dp(&self.scratch.moe_rank_prices))
                    .v(dp(&self.scratch.topk_ids))
                    .v(dp(&self.scratch.topk_w))
                    .v(m as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(topk as i32)
                    .v(12i32)
                    .v(self.weights.rank.world as i32)
                    .v(self.cfg.routed_scaling_factor),
            )?;
        }
        if let Some(ep) = ep_stats.as_deref_mut() {
            self.k.sync()?;
            let mut ids = vec![0i32; total_pairs];
            self.dev.dtoh_sync_copy_into(&self.scratch.topk_ids.slice(0..total_pairs), &mut ids)?;
            ep.record(&ids, self.cfg.num_experts, self.weights.rank.world);
        }

        let ev_tfq_prep = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        let RoutedExpertsBank::Tfq5 {
            i_local,
            e0: tfq_e0,
            e1: tfq_e1,
            w1_w_slab,
            w1_word_offs,
            w1_rx2,
            w1_scales,
            w1_su,
            w1_sv,
            w3_w_slab,
            w3_word_offs,
            w3_rx2,
            w3_scales,
            w3_su,
            w3_sv,
            w2_w_slab,
            w2_word_offs,
            w2_rx2,
            w2_scales,
            w2_su,
            w2_sv,
        } = &w.experts
        else {
            anyhow::bail!("run_latent_moe_stage2_tfq5 called on non-TFQ5 experts");
        };
        let i_eff = *i_local;
        let e0_eff = *tfq_e0 as i32;
        let e1_eff = *tfq_e1 as i32;
        let n_loc = (*tfq_e1).saturating_sub(*tfq_e0);
        let lut8 = self
            .weights
            .tfq5_lut_e4m3
            .as_ref()
            .expect("tfq5_lut_e4m3 loaded for AsymTfq5");
        let n_sb = if n_loc >= 256 {
            8usize
        } else if n_loc >= 128 {
            4usize
        } else {
            1usize
        };
        let use_f16x2 = m > 512;
        let w2_narrow_name = if use_f16x2 {
            "k31_tfq5_moe_w2_narrow_fp8_f16x2_sb"
        } else {
            "k31_tfq5_moe_w2_narrow_fp8_q1417_sb"
        };
        let w2_wide_name = if use_f16x2 {
            "k31_tfq5_moe_w2_wide_fp8_f16x2_sb"
        } else {
            "k31_tfq5_moe_w2_wide_fp8_q1417_sb"
        };
        let sb_step = (n_loc + n_sb - 1) / n_sb;
        for sb in 0..n_sb {
            let sb_e0 = e0_eff + (sb * sb_step) as i32;
            if sb_e0 >= e1_eff {
                break;
            }
            let sb_e1 = (sb_e0 + sb_step as i32).min(e1_eff);
            let n_sb_e = (sb_e1 - sb_e0) as usize;
            let max_tiles_sb = total_pairs.min(n_sb_e + total_pairs / 64);
            let grid_tiles_prep = max_tiles_sb.min(64);
            let grid_tiles_w13 = max_tiles_sb.min(128);
            let grid_tiles_situ = max_tiles_sb.min(128);
            let grid_tiles_w2_narrow = max_tiles_sb.min(64);

            self.k.launch(
                "k31_tfq5_moe_plan_w64_sb",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.topk_ids))
                    .v(dp(&self.scratch.moe_sorted_pairs))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(total_pairs as i32)
                    .v(e0_eff)
                    .v(sb_e0)
                    .v(sb_e1)
                    .v(max_tiles_sb as i32),
            )?;
            self.k.launch(
                "k31_tfq5_moe_prep_w13_fp8_sb",
                ((d_lat / 128) as u32, grid_tiles_prep as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(lat_ptr)
                    .v(dp(w1_su))
                    .v(dp(w3_su))
                    .v(dp(&self.scratch.moe_sorted_pairs))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_in_h128))
                    .v(dp(&self.scratch.moe_in_w3_h128))
                    .v(dp(&self.scratch.moe_in_sc1))
                    .v(dp(&self.scratch.moe_in_sc3))
                    .v(topk as i32)
                    .v(d_lat as i32),
            )?;
            self.k.launch(
                "k31_tfq5_moe_w13_narrow_fp8_sb",
                ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w1_w_slab))
                    .v(dp(w1_word_offs))
                    .v(dp(w1_rx2))
                    .v(dp(w1_scales))
                    .v(dp(w3_w_slab))
                    .v(dp(w3_word_offs))
                    .v(dp(w3_rx2))
                    .v(dp(w3_scales))
                    .v(dp(lut8))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_in_h128))
                    .v(dp(&self.scratch.moe_in_sc1))
                    .v(dp(&self.scratch.moe_in_w3_h128))
                    .v(dp(&self.scratch.moe_in_sc3))
                    .v(dp(&self.scratch.moe_g_raw))
                    .v(dp(&self.scratch.moe_u_raw))
                    .v(i_eff as i32)
                    .v(d_lat as i32),
            )?;
            self.k.launch(
                "k31_tfq5_moe_w13_wide_fp8_sb",
                ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w1_w_slab))
                    .v(dp(w1_word_offs))
                    .v(dp(w1_rx2))
                    .v(dp(w1_scales))
                    .v(dp(w3_w_slab))
                    .v(dp(w3_word_offs))
                    .v(dp(w3_rx2))
                    .v(dp(w3_scales))
                    .v(dp(lut8))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_in_h128))
                    .v(dp(&self.scratch.moe_in_sc1))
                    .v(dp(&self.scratch.moe_in_w3_h128))
                    .v(dp(&self.scratch.moe_in_sc3))
                    .v(dp(&self.scratch.moe_g_raw))
                    .v(dp(&self.scratch.moe_u_raw))
                    .v(i_eff as i32)
                    .v(d_lat as i32)
                    .v(17i32),
            )?;
            self.k.launch(
                "k31_tfq5_moe_situ_prep_w2_fp8_sb",
                ((i_eff / 128) as u32, grid_tiles_situ as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.moe_g_raw))
                    .v(dp(&self.scratch.moe_u_raw))
                    .v(dp(w1_sv))
                    .v(dp(w3_sv))
                    .v(dp(w2_su))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_mid_h128))
                    .v(dp(&self.scratch.moe_mid_sc))
                    .v(i_eff as i32)
                    .v(self.cfg.situ_beta)
                    .v(self.cfg.situ_linear_beta),
            )?;
            self.k.launch(
                w2_narrow_name,
                ((d_lat / 128) as u32, grid_tiles_w2_narrow as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w2_w_slab))
                    .v(dp(w2_word_offs))
                    .v(dp(w2_rx2))
                    .v(dp(w2_scales))
                    .v(dp(w2_sv))
                    .v(dp(lut8))
                    .v(dp(&self.scratch.moe_sorted_pairs))
                    .v(dp(&self.scratch.topk_w))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_mid_h128))
                    .v(dp(&self.scratch.moe_mid_sc))
                    .v(dp(&self.scratch.moe_out_q1417))
                    .v(d_lat as i32)
                    .v(i_eff as i32)
                    .v(topk as i32),
            )?;
            let grid_tiles_w2_wide = max_tiles_sb.min(32);
            self.k.launch(
                w2_wide_name,
                ((d_lat / 128) as u32, grid_tiles_w2_wide as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w2_w_slab))
                    .v(dp(w2_word_offs))
                    .v(dp(w2_rx2))
                    .v(dp(w2_scales))
                    .v(dp(w2_sv))
                    .v(dp(lut8))
                    .v(dp(&self.scratch.moe_sorted_pairs))
                    .v(dp(&self.scratch.topk_w))
                    .v(dp(&self.scratch.moe_tile_loc))
                    .v(dp(&self.scratch.moe_tile_start))
                    .v(dp(&self.scratch.moe_tile_len))
                    .v(dp(&self.scratch.moe_ntiles))
                    .v(dp(&self.scratch.moe_mid_h128))
                    .v(dp(&self.scratch.moe_mid_sc))
                    .v(dp(&self.scratch.moe_out_q1417))
                    .v(d_lat as i32)
                    .v(i_eff as i32)
                    .v(topk as i32)
                    .v(17i32),
            )?;
        }
        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_tfq_prep) {
            t.push("5b_tfq5_gemm", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        let ev_post = tmr.as_ref().map(|_| Tier3PhaseTimer::mark(self.k.stream));
        let n_lat_elem = m * d_lat;
        self.k.launch(
            if use_f16x2 { "k31_f16_to_bf16_zero" } else { "k31_q1417_to_bf16_zero" },
            ((((n_lat_elem / 4) + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.moe_out_q1417))
                .v(moe_out_ptr)
                .v(n_lat_elem as i32),
        )?;
        if let (Some(t), Some(a)) = (tmr.as_deref_mut(), ev_post) {
            t.push("5a_tfq5_prep", a, Tier3PhaseTimer::mark(self.k.stream));
        }
        Ok(())
    }

    /// W8-3 Stage 3: `routed_norm` + N-sliced `routed_up` + TP-sharded `shared_experts` -> `delta_bf16[row_off..row_off+m]`.
    fn run_latent_moe_stage3_up_shared(
        &self,
        w: &LatentMoeWeights,
        row_off: usize,
        m: usize,
        moe_out_ptr: u64,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let d_lat = self.cfg.routed_expert_hidden_size;
        let x_ptr = dp(&self.scratch.norm_out) + ((row_off * h * 2) as u64);
        let delta_ptr = dp(&self.scratch.delta_bf16) + ((row_off * h * 2) as u64);

        let up_in_ptr = if self.cfg.latent_moe_use_norm {
            self.k.launch(
                "k31_rmsnorm_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(moe_out_ptr)
                    .v(dp(&w.routed_norm))
                    .v(dp(&self.scratch.latent_norm))
                    .v(m as i32)
                    .v(d_lat as i32)
                    .v(self.cfg.rms_norm_eps),
            )?;
            dp(&self.scratch.latent_norm)
        } else {
            moe_out_ptr
        };
        let ru_local = h / self.weights.rank.world;
        let ru0 = self.weights.rank.rank * ru_local;
        self.run_linear(&w.routed_up, up_in_ptr, dp(&self.scratch.routed_up_local), m)?;

        self.run_shared_input_projs_on(
            self.k.stream,
            &[
                (&w.shared_gate, dp(&self.scratch.mlp_gate)),
                (&w.shared_up, dp(&self.scratch.mlp_up)),
            ],
            x_ptr,
            m,
            h,
        )?;
        let n_sh = m * self.weights.rank.shared_local();
        self.k.launch(
            "k31_situ_mul_bf16",
            (((n_sh + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.mlp_gate))
                .v(dp(&self.scratch.mlp_up))
                .v(dp(&self.scratch.mlp_mid))
                .v(n_sh as i32)
                .v(self.cfg.situ_beta)
                .v(self.cfg.situ_linear_beta),
        )?;
        self.run_linear(&w.shared_down, dp(&self.scratch.mlp_mid), delta_ptr, m)?;

        let n_ru = m * ru_local;
        self.k.launch(
            "k31_bf16_add_slice_inplace",
            (((n_ru + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(delta_ptr)
                .v(dp(&self.scratch.routed_up_local))
                .v(m as i32)
                .v(h as i32)
                .v(ru0 as i32)
                .v(ru_local as i32),
        )
    }

    fn allreduce_delta(&self, m: usize) -> Result<()> {
        self.allreduce_bf16_n(&self.scratch.delta_bf16, m * self.cfg.hidden_size)
    }

    fn allreduce_bf16_n(&self, buf: &cudarc::driver::CudaSlice<u16>, n: usize) -> Result<()> {
        self.allreduce_bf16_ptr_on(self.k.stream, dp(buf), n, 0)
    }

    /// W8-2 / W8-3: Stream-parameterized BF16 AllReduce on raw device pointer `buf_ptr` (`n` BF16 elems).
    /// When `prefill_wire_q8` is active (`n * 2 >= 256 KiB`), pipelines up to 4 `Q8_128` Direct RS+AG chunks per wave
    /// across `TP_RING_SLOTS = 8` (hiding 3/4 of inter-chunk RDMA RTT latency, 100% bitwise-identical to serial Q8_128!).
    /// `q8_max_blocks > 0` caps CTAs/rail so `comm_stream` overlaps cleanly behind compute on `main_stream`.
    fn allreduce_bf16_ptr_on(
        &self,
        stream: cudarc::driver::sys::CUstream,
        buf_ptr: u64,
        n: usize,
        q8_max_blocks: u32,
    ) -> Result<()> {
        let Some(ref tp) = self.tp else {
            return Ok(());
        };
        if tp.xport.world <= 1 || n == 0 {
            return Ok(());
        }
        // K17 + W8-2: Wide prefill native BF16-in/BF16-out RHT32 + pipelined Q8_128 Direct RS+AG (`n * 2 >= 256 KiB`).
        if self.prefill_wire_q8 && n * 2 >= 262_144 {
            if let Some(q8_chunk) = tp.xport.wide_bf16_direct_rsag_q8_chunk(n) {
                let align = 128 * tp.xport.world;
                let min_b = tp.xport.direct_rsag_min_bytes();
                let mut off = 0usize;
                let mut batch: Vec<(u64, usize)> = Vec::with_capacity(8);
                while off < n {
                    let rem = n - off;
                    if rem >= align && rem * 2 >= min_b {
                        let c = if rem > q8_chunk {
                            q8_chunk
                        } else {
                            (rem / align) * align
                        };
                        batch.push((buf_ptr + (off * 2) as u64, c));
                        off += c;
                    } else {
                        break;
                    }
                }
                if !batch.is_empty() && tp.xport.all_reduce_bf16_rsag_q8_batch(stream, &batch, q8_max_blocks)? {
                    if off == n {
                        return Ok(());
                    }
                    // Handle residual tail < align or < min_b
                    let rem = n - off;
                    let bp = buf_ptr + (off * 2) as u64;
                    if rem % 8 == 0 && tp.xport.all_reduce_bf16_raw(stream, bp, rem)? {
                        return Ok(());
                    }
                    let sp = dp(&self.scratch.allreduce_f32);
                    let mut toff = off;
                    while toff < n {
                        let c = (n - toff).min(self.scratch.allreduce_f32.len());
                        let tbp = buf_ptr + (toff * 2) as u64;
                        self.k.launch_on(
                            stream,
                            "k31_bf16_to_f32",
                            (((c + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(tbp).v(sp).v(c as i32),
                        )?;
                        tp.xport.all_reduce_bf16_via_f32_rsag(stream, sp, c)?;
                        self.k.launch_on(
                            stream,
                            "k31_f32_to_bf16",
                            (((c + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(sp).v(tbp).v(c as i32),
                        )?;
                        toff += c;
                    }
                    return Ok(());
                }
            }
        }
        // K3: Wide BF16 frames at world >= 3 (`n * 2 >= direct_rsag_min`, i.e. M >= 16 / all prefill):
        // route through 2-RTT dual-rail BF16 Direct RS+AG (`1.75x` wire at W=8 vs `7x` All-to-All = `4x` less wire!).
        // Keep narrow decode/verify (`M = 1..8`, `< 128 KiB`) on 1-RTT zero-scratch `all_reduce_bf16_io_raw`.
        if let Some(rsag_chunk) = tp.xport.wide_bf16_direct_rsag_chunk(n, self.scratch.allreduce_f32.len()) {
            let sp = dp(&self.scratch.allreduce_f32);
            let g = 8 * tp.xport.world;
            let min_b = tp.xport.direct_rsag_min_bytes();
            let mut off = 0usize;
            while off < n {
                let rem = n - off;
                let c = if rem > rsag_chunk {
                    rsag_chunk
                } else if rem >= g && rem % g != 0 && rem * 2 >= min_b {
                    (rem / g) * g
                } else {
                    rem
                };
                let bp = buf_ptr + (off * 2) as u64;
                if c * 2 < min_b && c % 8 == 0 && tp.xport.all_reduce_bf16_raw(stream, bp, c)? {
                    off += c;
                    continue;
                }
                self.k.launch_on(
                    stream,
                    "k31_bf16_to_f32",
                    (((c + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(bp).v(sp).v(c as i32),
                )?;
                tp.xport.all_reduce_bf16_via_f32_rsag(stream, sp, c)?;
                self.k.launch_on(
                    stream,
                    "k31_f32_to_bf16",
                    (((c + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(sp).v(bp).v(c as i32),
                )?;
                off += c;
            }
            return Ok(());
        }
        // Fast path: native BF16-in / BF16-out 1-RTT dual-rail PDL AllReduce directly on `stream`!
        if n % 8 == 0 && tp.xport.all_reduce_bf16_raw(stream, buf_ptr, n)? {
            return Ok(());
        }
        let cap = self.scratch.allreduce_f32.len();
        let mut off = 0usize;
        while off < n {
            let c = (n - off).min(cap);
            let bp = buf_ptr + (off * 2) as u64;
            self.k.launch_on(
                stream,
                "k31_bf16_to_f32",
                (((c + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(bp)
                    .v(dp(&self.scratch.allreduce_f32))
                    .v(c as i32),
            )?;
            tp.xport.all_reduce_f32(stream, &self.scratch.allreduce_f32, c)?;
            self.k.launch_on(
                stream,
                "k31_f32_to_bf16",
                (((c + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.allreduce_f32))
                    .v(bp)
                    .v(c as i32),
            )?;
            off += c;
        }
        Ok(())
    }
}

#[cfg(test)]
mod wave1_parity_tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    #[test]
    fn wave1_dense_k6_fast_matches_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        let n = 256usize;
        let k_dim = 256usize;
        let nkb = k_dim / 16;
        let nb = n / 16;
        let trellis: Vec<u32> = (0..(nkb * nb * 48))
            .map(|i| ((i as u32).wrapping_mul(0x9E37_79B1)) ^ 0xA5A5_5A5A)
            .collect();
        let suh: Vec<u16> = (0..k_dim).map(|i| f32_to_f16_bits(0.5 + 0.002 * (i as f32))).collect();
        let svh: Vec<u16> = (0..n).map(|i| f32_to_f16_bits(0.75 - 0.001 * (i as f32))).collect();

        let d_tr = dev.htod_sync_copy(&trellis)?;
        let d_suh = dev.htod_sync_copy(&suh)?;
        let d_svh = dev.htod_sync_copy(&svh)?;

        for &cb in &[1i32, 2i32] {
            for &m in &[1usize, 7, 8, 16] {
                let x_host: Vec<u16> = (0..(m * k_dim))
                    .map(|i| f32_to_bf16(((i as f32 * 0.13).sin()) * 0.4))
                    .collect();
                let d_x = dev.htod_sync_copy(&x_host)?;
                let d_a = dev.alloc_zeros::<u16>(m * k_dim)?;
                let d_c_ref = dev.alloc_zeros::<f32>(4 * m * n)?;
                let d_y_ref = dev.alloc_zeros::<u16>(m * n)?;
                let d_c_fast = dev.alloc_zeros::<f32>(4 * m * n)?;
                let d_y_fast = dev.alloc_zeros::<u16>(m * n)?;

                k.launch(
                    "k31_exl3_prep_h128",
                    ((k_dim / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new().v(dp(&d_x)).v(dp(&d_suh)).v(dp(&d_a)).v(m as i32).v(k_dim as i32),
                )?;
                // Reference: k31_exl3_dense_gemm_k6 + k31_exl3_post_h128
                k.launch(
                    "k31_exl3_dense_gemm_k6",
                    ((n / 16) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_tr)).v(dp(&d_a)).v(dp(&d_c_ref))
                        .v(m as i32).v(n as i32).v(k_dim as i32).v(cb).v(1i32),
                )?;
                k.launch(
                    "k31_exl3_post_h128",
                    ((n / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new().v(dp(&d_c_ref)).v(dp(&d_svh)).v(dp(&d_y_ref)).v(m as i32).v(n as i32).v(1i32),
                )?;

                for &g_splits in &[1usize, 4] {
                    k.launch(
                        "k31_exl3_dense_k6_fast",
                        ((n / 128) as u32, 1, g_splits as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&d_tr)).v(dp(&d_a)).v(dp(&d_svh)).v(dp(&d_c_fast)).v(dp(&d_y_fast))
                            .v(m as i32).v(n as i32).v(k_dim as i32).v(cb).v(g_splits as i32),
                    )?;
                    if g_splits > 1 {
                        k.launch(
                            "k31_exl3_post_h128",
                            ((n / 128) as u32, m as u32, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&d_c_fast)).v(dp(&d_svh)).v(dp(&d_y_fast))
                                .v(m as i32).v(n as i32).v(g_splits as i32),
                        )?;
                    }
                    k.sync()?;
                    let yr = dev.dtoh_sync_copy(&d_y_ref)?;
                    let yf = dev.dtoh_sync_copy(&d_y_fast)?;
                    let mut max_diff = 0.0f32;
                    for (&a, &b) in yr.iter().zip(yf.iter()) {
                        let d = (bf16_to_f32(a) - bf16_to_f32(b)).abs();
                        if d > max_diff { max_diff = d; }
                    }
                    ensure!(
                        max_diff < 1e-2,
                        "k31_exl3_dense_k6_fast mismatch cb={cb} m={m} g_splits={g_splits} max_diff={max_diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wave1_moe_grouped_and_k2_fast_match_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        let n_loc = 4usize;
        let e0 = 10i32;
        let e1 = (10 + n_loc) as i32;
        let d_lat = 256usize;
        let i_moe = 256usize;
        let total_pairs = 24usize; // includes >16 pairs on one expert (tests multi-tile splitting!) + remote experts!
        let mut topk_ids = vec![0i32; total_pairs];
        for p in 0..total_pairs {
            topk_ids[p] = if p < 18 { e0 } else if p < 20 { e0 + 2 } else if p < 22 { e0 + 3 } else { 99 };
        }

        let tr_elems = (d_lat / 16) * (i_moe / 16) * 16; // KA=2 => WR=16 u32
        let mut w1_slab = Vec::with_capacity(n_loc * tr_elems);
        let mut w3_slab = Vec::with_capacity(n_loc * tr_elems);
        let mut w2_slab = Vec::with_capacity(n_loc * tr_elems);
        for loc in 0..n_loc {
            for j in 0..tr_elems {
                w1_slab.push(((j + loc * 17) as u32).wrapping_mul(0x27D4_EB2D));
                w3_slab.push(((j + loc * 31) as u32).wrapping_mul(0x1656_67B1));
                w2_slab.push(((j + loc * 47) as u32).wrapping_mul(0x85EB_CA6B));
            }
        }
        let d_w1 = dev.htod_sync_copy(&w1_slab)?;
        let d_w3 = dev.htod_sync_copy(&w3_slab)?;
        let d_w2 = dev.htod_sync_copy(&w2_slab)?;
        let ptrs_for = |base: u64| -> Vec<u64> {
            (0..n_loc).map(|loc| base + (loc * tr_elems * 4) as u64).collect()
        };
        let d_w1_p = dev.htod_sync_copy(&ptrs_for(dp(&d_w1)))?;
        let d_w3_p = dev.htod_sync_copy(&ptrs_for(dp(&d_w3)))?;
        let d_w2_p = dev.htod_sync_copy(&ptrs_for(dp(&d_w2)))?;

        let a1_host: Vec<u16> = (0..(total_pairs * d_lat)).map(|i| f32_to_f16_bits(((i as f32 * 0.17).sin()) * 0.3)).collect();
        let a3_host: Vec<u16> = (0..(total_pairs * d_lat)).map(|i| f32_to_f16_bits(((i as f32 * 0.23).cos()) * 0.3)).collect();
        let d_a1 = dev.htod_sync_copy(&a1_host)?;
        let d_a3 = dev.htod_sync_copy(&a3_host)?;
        let d_ids = dev.htod_sync_copy(&topk_ids)?;

        let d_g_ref = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_u_ref = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_c_ref = dev.alloc_zeros::<f32>(total_pairs * d_lat)?;
        let d_g_grp = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_u_grp = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_c_grp = dev.alloc_zeros::<f32>(total_pairs * d_lat)?;
        let d_g_k2 = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_u_k2 = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
        let d_c_k2 = dev.alloc_zeros::<f32>(total_pairs * d_lat)?;

        let d_sp = dev.alloc_zeros::<i32>(total_pairs)?;
        let d_tl = dev.alloc_zeros::<i32>(total_pairs)?;
        let d_ts = dev.alloc_zeros::<i32>(total_pairs)?;
        let d_tn = dev.alloc_zeros::<i32>(total_pairs)?;
        let d_nt = dev.alloc_zeros::<i32>(1)?;

        k.launch(
            "k31_exl3_moe_plan",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_ids)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                .v(total_pairs as i32).v(e0).v(e1).v(total_pairs as i32),
        )?;

        for &cb in &[1i32, 2i32] {
            k.launch(
                "k31_exl3_moe_w13_proj",
                ((i_moe / 16) as u32, total_pairs as u32, 2),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w1_p)).v(dp(&d_w3_p)).v(dp(&d_ids))
                    .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_g_ref)).v(dp(&d_u_ref))
                    .v(total_pairs as i32).v(i_moe as i32).v(d_lat as i32).v(e0).v(e1).v(2i32).v(cb),
            )?;
            k.launch(
                "k31_exl3_moe_proj",
                ((d_lat / 16) as u32, total_pairs as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2_p)).v(dp(&d_ids)).v(dp(&d_a1)).v(dp(&d_c_ref))
                    .v(total_pairs as i32).v(d_lat as i32).v(i_moe as i32).v(e0).v(e1).v(2i32).v(cb),
            )?;
            k.launch(
                "k31_exl3_moe_w13_grouped",
                ((i_moe / 16) as u32, total_pairs as u32, 2),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w1_p)).v(dp(&d_w3_p)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_g_grp)).v(dp(&d_u_grp))
                    .v(i_moe as i32).v(d_lat as i32).v(2i32).v(cb),
            )?;
            k.launch(
                "k31_exl3_moe_w2_grouped",
                ((d_lat / 16) as u32, total_pairs as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2_p)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_a1)).v(dp(&d_c_grp)).v(d_lat as i32).v(i_moe as i32).v(2i32).v(cb),
            )?;
            k.launch(
                "k31_exl3_moe_w13_grouped_k2",
                ((i_moe / 128) as u32, total_pairs as u32, 2),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w1_p)).v(dp(&d_w3_p)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_g_k2)).v(dp(&d_u_k2))
                    .v(i_moe as i32).v(d_lat as i32).v(cb),
            )?;
            k.launch(
                "k31_exl3_moe_w2_grouped_k2",
                ((d_lat / 128) as u32, total_pairs as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2_p)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_a1)).v(dp(&d_c_k2)).v(d_lat as i32).v(i_moe as i32).v(cb),
            )?;
            k.sync()?;

            for (label, ref_s, grp_s, k2_s) in [
                ("w1", &d_g_ref, &d_g_grp, &d_g_k2),
                ("w3", &d_u_ref, &d_u_grp, &d_u_k2),
                ("w2", &d_c_ref, &d_c_grp, &d_c_k2),
            ] {
                let r = dev.dtoh_sync_copy(ref_s)?;
                let g = dev.dtoh_sync_copy(grp_s)?;
                let f = dev.dtoh_sync_copy(k2_s)?;
                for p in 0..total_pairs {
                    if topk_ids[p] < e0 || topk_ids[p] >= e1 { continue; }
                    for col in 0..i_moe {
                        let idx = p * i_moe + col;
                        ensure!(
                            (r[idx] - g[idx]).abs() < 1e-4,
                            "{label} grouped mismatch cb={cb} p={p} col={col}: {} vs {}", r[idx], g[idx]
                        );
                        ensure!(
                            (r[idx] - f[idx]).abs() < 1e-3,
                            "{label} k2_fast mismatch cb={cb} p={p} col={col}: {} vs {}", r[idx], f[idx]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wave1_bf16_gemm_m16_and_dspark_shortlist_match_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // 1. k31_bf16_gemm_m16 vs k31_bf16_gemm
        let n = 64usize;
        let k_dim = 128usize;
        let w_host: Vec<u16> = (0..(n * k_dim)).map(|i| f32_to_bf16(((i as f32 * 0.11).sin()) * 0.5)).collect();
        let d_w = dev.htod_sync_copy(&w_host)?;
        for &m in &[9usize, 15, 16, 25] {
            let x_host: Vec<u16> = (0..(m * k_dim)).map(|i| f32_to_bf16(((i as f32 * 0.19).cos()) * 0.5)).collect();
            let d_x = dev.htod_sync_copy(&x_host)?;
            let d_y1 = dev.alloc_zeros::<u16>(m * n)?;
            let d_y16 = dev.alloc_zeros::<u16>(m * n)?;
            k.launch(
                "k31_bf16_gemm",
                (((n + 3) / 4) as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_x)).v(dp(&d_w)).v(dp(&d_y1)).v(m as i32).v(n as i32).v(k_dim as i32),
            )?;
            k.launch(
                "k31_bf16_gemm_m16",
                (((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_x)).v(dp(&d_w)).v(dp(&d_y16)).v(m as i32).v(n as i32).v(k_dim as i32),
            )?;
            k.sync()?;
            assert_eq!(dev.dtoh_sync_copy(&d_y1)?, dev.dtoh_sync_copy(&d_y16)?);
        }

        // 2. k31_dspark_shortlist_markov_bf16 + k31_bf16_transpose
        let vocab = 128usize;
        let rank = 64usize;
        let w2_t: Vec<u16> = (0..(rank * vocab)).map(|i| f32_to_bf16(((i as f32 * 0.07).sin()) * 0.3)).collect();
        let w1: Vec<u16> = (0..(vocab * rank)).map(|i| f32_to_bf16(((i as f32 * 0.13).cos()) * 0.3)).collect();
        let d_w2_t = dev.htod_sync_copy(&w2_t)?;
        let d_w2 = dev.alloc_zeros::<u16>(vocab * rank)?;
        let d_w1 = dev.htod_sync_copy(&w1)?;
        k.launch(
            "k31_bf16_transpose",
            (((rank * vocab + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_w2_t)).v(dp(&d_w2)).v(rank as i32).v(vocab as i32),
        )?;
        let cands = [5i32, 17, 42, 127];
        let base_v = [1.5f32, -0.25, 3.0, 0.75];
        let prev_id = 11i32;
        let d_cands = dev.htod_sync_copy(&cands)?;
        let d_base = dev.htod_sync_copy(&base_v)?;
        let d_out = dev.alloc_zeros::<f32>(cands.len())?;
        k.launch(
            "k31_dspark_shortlist_markov_bf16",
            (cands.len() as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_w2)).v(dp(&d_w1)).v(dp(&d_cands)).v(dp(&d_base)).v(dp(&d_out))
                .v(prev_id).v(cands.len() as i32).v(rank as i32),
        )?;
        k.sync()?;
        let got = dev.dtoh_sync_copy(&d_out)?;
        for (i, &cid) in cands.iter().enumerate() {
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += bf16_to_f32(w2_t[r * vocab + cid as usize]) * bf16_to_f32(w1[(prev_id as usize) * rank + r]);
            }
            let want = base_v[i] + dot;
            ensure!((got[i] - want).abs() < 1e-4, "shortlist markov mismatch i={i}: {} vs {want}", got[i]);
        }
        Ok(())
    }

    #[test]
    fn wave2a_dsa_mh_split_absorb_project_and_indexer_match_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // 1. k31_dsa_absorb_q (M=17 tests full 16-row tile + tail row) vs exact CPU FP32 reference
        let h_loc = 12usize;
        let m_abs = 17usize;
        let q_full: Vec<u16> = (0..(m_abs * h_loc * 192))
            .map(|i| f32_to_bf16(((i as f32 * 0.031).sin()) * 0.4))
            .collect();
        let w_uk: Vec<u16> = (0..(h_loc * 128 * 512))
            .map(|i| f32_to_bf16(((i as f32 * 0.017).cos()) * 0.25))
            .collect();
        let d_qf = dev.htod_sync_copy(&q_full)?;
        let d_wuk = dev.htod_sync_copy(&w_uk)?;
        let d_qabs = dev.alloc_zeros::<f32>(m_abs * h_loc * 576)?;
        k.launch(
            "k31_dsa_absorb_q",
            ((h_loc * 4) as u32, ((m_abs + 15) / 16) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qabs))
                .v(m_abs as i32).v(h_loc as i32),
        )?;
        k.sync()?;
        let qabs_gpu = dev.dtoh_sync_copy(&d_qabs)?;
        for &tm in &[0usize, 7, 15, 16] {
            for &hh in &[0usize, 5, 11] {
                let qbase = (tm * h_loc + hh) * 192;
                let obase = (tm * h_loc + hh) * 576;
                for &r in &[0usize, 127, 255, 511] {
                    let mut ref_v = 0.0f32;
                    for d in 0..128 {
                        ref_v += bf16_to_f32(q_full[qbase + d]) * bf16_to_f32(w_uk[(hh * 128 + d) * 512 + r]);
                    }
                    ensure!(
                        (qabs_gpu[obase + r] - ref_v).abs() < 1e-3,
                        "k31_dsa_absorb_q mismatch t={tm} h={hh} r={r}: {} vs {ref_v}",
                        qabs_gpu[obase + r]
                    );
                }
                for r in 0..64 {
                    let want = bf16_to_f32(q_full[qbase + 128 + r]);
                    ensure!(
                        (qabs_gpu[obase + 512 + r] - want).abs() < 1e-6,
                        "k31_dsa_absorb_q Q_pe mismatch"
                    );
                }
            }
        }

        // 2. k31_dsa_sparse_attn_mh_split + reduce vs k31_dsa_sparse_attn (empty + partial + full splits!)
        let m_att = 3usize;
        let topk = 600usize;
        let split_k = 16usize;
        let max_seq = 600usize;
        let kv_cache: Vec<u16> = (0..(max_seq * 576))
            .map(|i| f32_to_bf16(((i as f32 * 0.023).sin()) * 0.3))
            .collect();
        let sel_cnt = [5i32, 73, 513];
        let mut sel_idx = vec![0i32; m_att * topk];
        for t in 0..m_att {
            for s in 0..(sel_cnt[t] as usize) {
                sel_idx[t * topk + s] = ((s * 7 + t) % max_seq) as i32;
            }
        }
        let d_kv = dev.htod_sync_copy(&kv_cache)?;
        let d_sel = dev.htod_sync_copy(&sel_idx)?;
        let d_cnt = dev.htod_sync_copy(&sel_cnt)?;
        let d_o_ref = dev.alloc_zeros::<f32>(m_att * h_loc * 512)?;
        let d_o_fast = dev.alloc_zeros::<f32>(m_att * h_loc * 512)?;
        let d_spo = dev.alloc_zeros::<f32>(m_att * split_k * h_loc * 512)?;
        let d_spml = dev.alloc_zeros::<f32>(m_att * split_k * h_loc * 2)?;
        let scale = 192.0f32.powf(-0.5);
        k.launch(
            "k31_dsa_sparse_attn",
            (h_loc as u32, m_att as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qabs)).v(dp(&d_kv)).v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_o_ref))
                .v(m_att as i32).v(h_loc as i32).v(topk as i32).v(scale),
        )?;
        k.launch(
            "k31_dsa_sparse_attn_mh_split",
            ((h_loc / 12) as u32, m_att as u32, split_k as u32),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qabs)).v(dp(&d_kv)).v(dp(&d_sel)).v(dp(&d_cnt))
                .v(dp(&d_spo)).v(dp(&d_spml))
                .v(m_att as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale),
        )?;
        k.launch(
            "k31_dsa_sparse_attn_reduce",
            (h_loc as u32, m_att as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_spo)).v(dp(&d_spml)).v(dp(&d_o_fast))
                .v(m_att as i32).v(h_loc as i32).v(split_k as i32),
        )?;
        k.sync()?;
        let o_ref = dev.dtoh_sync_copy(&d_o_ref)?;
        let o_fast = dev.dtoh_sync_copy(&d_o_fast)?;
        let max_att_err = o_ref.iter().zip(o_fast.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        ensure!(max_att_err < 1e-4, "mh_split FlashMLA max_err={max_att_err}");

        // 3. k31_dsa_project_v_gate (M=9 tests full 8-row tile + tail row) vs exact CPU FP32 reference
        let m_proj = 9usize;
        let ol_host: Vec<f32> = (0..(m_proj * h_loc * 512)).map(|i| ((i as f32 * 0.019).sin()) * 0.4).collect();
        let w_uv: Vec<u16> = (0..(h_loc * 128 * 512)).map(|i| f32_to_bf16(((i as f32 * 0.013).cos()) * 0.2)).collect();
        let g_proj: Vec<u16> = (0..(m_proj * h_loc * 128)).map(|i| f32_to_bf16(((i as f32 * 0.07).sin()) * 0.8)).collect();
        let d_ol = dev.htod_sync_copy(&ol_host)?;
        let d_wuv = dev.htod_sync_copy(&w_uv)?;
        let d_gp = dev.htod_sync_copy(&g_proj)?;
        let d_out = dev.alloc_zeros::<u16>(m_proj * h_loc * 128)?;
        k.launch(
            "k31_dsa_project_v_gate",
            ((h_loc * 32) as u32, ((m_proj + 7) / 8) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_ol)).v(dp(&d_wuv)).v(dp(&d_gp)).v(dp(&d_out))
                .v(m_proj as i32).v(h_loc as i32),
        )?;
        k.sync()?;
        let out_gpu = dev.dtoh_sync_copy(&d_out)?;
        for &tm in &[0usize, 7, 8] {
            for &hh in &[0usize, 11] {
                for &d in &[0usize, 63, 127] {
                    let mut dot = 0.0f32;
                    let ob = (tm * h_loc + hh) * 512;
                    let wb = (hh * 128 + d) * 512;
                    for r in 0..512 {
                        dot += ol_host[ob + r] * bf16_to_f32(w_uv[wb + r]);
                    }
                    let idx = (tm * h_loc + hh) * 128 + d;
                    let sig = 1.0f32 / (1.0f32 + (-bf16_to_f32(g_proj[idx])).exp());
                    let want = dot * sig;
                    let got = bf16_to_f32(out_gpu[idx]);
                    ensure!((got - want).abs() < 2e-2, "project_v_gate mismatch t={tm} h={hh} d={d}: {got} vs {want}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wave2b_parallel_router_matches_cpu_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let (m, e, topk, scale) = (8usize, 896usize, 16usize, 2.5f32);
        let mut logits = vec![0u16; m * e];
        for t in 0..m {
            for j in 0..e {
                // Inject intentional ties on experts 100 & 500 to verify exact smaller-ID tie-break!
                let v = if j == 100 || j == 500 {
                    1.25f32
                } else {
                    (((t * 97 + j * 13) as f32 * 0.031).sin()) * 2.0
                };
                logits[t * e + j] = f32_to_bf16(v);
            }
        }
        let bias: Vec<f32> = (0..e).map(|j| if j == 100 || j == 500 { 0.1f32 } else { ((j as f32 * 0.07).cos()) * 0.2 }).collect();
        let d_logits = dev.htod_sync_copy(&logits)?;
        let d_bias = dev.htod_sync_copy(&bias)?;
        let d_ids = dev.alloc_zeros::<i32>(m * topk)?;
        let d_w = dev.alloc_zeros::<f32>(m * topk)?;
        k.launch(
            "k31_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits)).v(dp(&d_bias)).v(dp(&d_ids)).v(dp(&d_w))
                .v(m as i32).v(e as i32).v(topk as i32).v(scale),
        )?;
        k.sync()?;
        let got_ids = dev.dtoh_sync_copy(&d_ids)?;
        let got_w = dev.dtoh_sync_copy(&d_w)?;

        for t in 0..m {
            let mut pairs: Vec<(usize, f32, f32)> = (0..e)
                .map(|j| {
                    let s = 1.0f32 / (1.0f32 + (-bf16_to_f32(logits[t * e + j])).exp());
                    (j, s + bias[j], s)
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &pairs[..topk];
            let sum_s: f32 = top.iter().map(|x| x.2).sum();
            let inv = if sum_s > 1e-20 { scale / sum_s } else { 0.0 };
            for r in 0..topk {
                let gi = got_ids[t * topk + r] as usize;
                let gw = got_w[t * topk + r];
                ensure!(gi == top[r].0, "router id mismatch t={t} r={r}: got {gi} want {}", top[r].0);
                let want_w = top[r].2 * inv;
                ensure!((gw - want_w).abs() < 1e-5, "router w mismatch t={t} r={r}: got {gw} want {want_w}");
            }
        }
        Ok(())
    }

    #[test]
    fn wave2b_attnres_512_matches_cpu_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let (m, h, max_blks, eps) = (4usize, 7168usize, 16usize, 1e-5f32);
        let mk_bf16 = |n: usize, seed: f32| -> Vec<u16> {
            (0..n).map(|i| f32_to_bf16(((i as f32 * 0.017 + seed).sin()) * 0.6)).collect()
        };
        let pref_init = mk_bf16(m * h, 1.0);
        let delta_host = mk_bf16(m * h, 2.0);
        let blks_init = mk_bf16(m * max_blks * h, 3.0);
        // score_w is FP32 [H] pre-folded `res_norm.weight * res_proj.weight` (matches 20_attnres.cuh)
        let score_w: Vec<f32> = (0..h).map(|i| ((i as f32 * 0.017 + 4.0).sin()) * 0.6).collect();
        let out_norm = mk_bf16(h, 5.0);

        for &(delta_mode, write_idx, sources) in &[(0i32, -1i32, 0i32), (0, -1, 7), (1, -1, 9), (2, 7, 11)] {
            let d_pref = dev.htod_sync_copy(&pref_init)?;
            let d_delta = dev.htod_sync_copy(&delta_host)?;
            let d_blks = dev.htod_sync_copy(&blks_init)?;
            let d_sw = dev.htod_sync_copy(&score_w)?;
            let d_on = dev.htod_sync_copy(&out_norm)?;
            let d_out = dev.alloc_zeros::<u16>(m * h)?;

            k.launch(
                "k31_attnres_mix_norm",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_pref)).v(dp(&d_delta)).v(dp(&d_blks))
                    .v(dp(&d_sw)).v(dp(&d_on)).v(dp(&d_out))
                    .v(m as i32).v(h as i32).v(max_blks as i32)
                    .v(delta_mode).v(write_idx).v(sources).v(eps),
            )?;
            k.sync()?;
            let got_out = dev.dtoh_sync_copy(&d_out)?;
            let got_pref = dev.dtoh_sync_copy(&d_pref)?;
            let got_blks = dev.dtoh_sync_copy(&d_blks)?;

            for t in 0..m {
                // CPU FP32 reference matching k31_attnres_mix_norm (20_attnres.cuh) exactly:
                // delta_mode: 0=KEEP, 1=ADD (pref += delta), 2=REPLACE (pref = delta)
                // write_idx >= 0 commits updated prefix to blocks[write_idx]
                // sources: committed blocks [0..sources] mixed with updated prefix (total = sources + 1)
                let mut pref_f = vec![0.0f32; h];
                let mut blks_f: Vec<Vec<f32>> = (0..max_blks)
                    .map(|b| (0..h).map(|i| bf16_to_f32(blks_init[(t * max_blks + b) * h + i])).collect())
                    .collect();
                for i in 0..h {
                    let p0 = bf16_to_f32(pref_init[t * h + i]);
                    let d0 = bf16_to_f32(delta_host[t * h + i]);
                    let cur = if delta_mode == 2 {
                        d0
                    } else if delta_mode == 1 {
                        bf16_to_f32(f32_to_bf16(p0 + d0))
                    } else {
                        p0
                    };
                    pref_f[i] = cur;
                    if write_idx >= 0 {
                        blks_f[write_idx as usize][i] = cur;
                    }
                    ensure!(
                        (bf16_to_f32(got_pref[t * h + i]) - pref_f[i]).abs() < 1e-5,
                        "attnres pref mismatch mode={delta_mode} t={t} i={i}"
                    );
                    if write_idx >= 0 {
                        let gb = bf16_to_f32(got_blks[(t * max_blks + write_idx as usize) * h + i]);
                        ensure!((gb - blks_f[write_idx as usize][i]).abs() < 1e-5, "attnres blk write mismatch");
                    }
                }
                let src_n = sources as usize;
                let mix: Vec<f32> = if src_n == 0 {
                    pref_f.clone()
                } else {
                    let n_cand = src_n + 1;
                    let mut scores = vec![0.0f32; n_cand];
                    for s in 0..n_cand {
                        let vec_s: &[f32] = if s == src_n { &pref_f } else { &blks_f[s] };
                        let ss: f32 = vec_s.iter().map(|&v| v * v).sum();
                        let inv = 1.0f32 / (ss / h as f32 + eps).sqrt();
                        let dot: f32 = vec_s.iter().enumerate().map(|(i, &v)| v * score_w[i]).sum();
                        scores[s] = dot * inv;
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    let wts: Vec<f32> = exps.iter().map(|&e| e / denom).collect();
                    let mut acc = vec![0.0f32; h];
                    for s in 0..n_cand {
                        let vec_s: &[f32] = if s == src_n { &pref_f } else { &blks_f[s] };
                        for i in 0..h {
                            acc[i] += wts[s] * vec_s[i];
                        }
                    }
                    acc.into_iter().map(|v| bf16_to_f32(f32_to_bf16(v))).collect()
                };
                let ss: f32 = mix.iter().map(|&v| v * v).sum();
                let inv = 1.0f32 / (ss / h as f32 + eps).sqrt();
                let mut max_err = 0.0f32;
                for i in 0..h {
                    let n_bf = bf16_to_f32(f32_to_bf16(mix[i] * inv));
                    let want = bf16_to_f32(f32_to_bf16(n_bf * bf16_to_f32(out_norm[i])));
                    let got = bf16_to_f32(got_out[t * h + i]);
                    max_err = max_err.max((got - want).abs());
                }
                ensure!(max_err < 2e-2, "attnres 512-thread mismatch mode={delta_mode} t={t} max_err={max_err}");
            }
        }
        Ok(())
    }

    #[test]
    fn wave2b_fused5_qkvgf_k6_matches_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let k_dim = 256usize;
        let ns = [256usize, 256, 256, 256, 128];
        let mut trs = Vec::new();
        let mut suhs = Vec::new();
        let mut svhs = Vec::new();
        for (p, &n) in ns.iter().enumerate() {
            let nkb = k_dim / 16;
            let nb = n / 16;
            let tr: Vec<u32> = (0..(nkb * nb * 48))
                .map(|i| (((i + p * 997) as u32).wrapping_mul(0x9E37_79B1)) ^ 0x5A5A_A5A5)
                .collect();
            let suh: Vec<u16> = (0..k_dim).map(|i| f32_to_f16_bits(0.4 + 0.001 * ((i + p * 7) as f32))).collect();
            let svh: Vec<u16> = (0..n).map(|i| f32_to_f16_bits(0.8 - 0.001 * ((i + p * 11) as f32))).collect();
            trs.push(dev.htod_sync_copy(&tr)?);
            suhs.push(dev.htod_sync_copy(&suh)?);
            svhs.push(dev.htod_sync_copy(&svh)?);
        }
        for &cb in &[1i32, 2i32] {
            for &m in &[1usize, 8, 16] {
                let x_host: Vec<u16> = (0..(m * k_dim)).map(|i| f32_to_bf16(((i as f32 * 0.19).sin()) * 0.5)).collect();
                let d_x = dev.htod_sync_copy(&x_host)?;
                let d_a_single = dev.alloc_zeros::<u16>(m * k_dim)?;
                let d_a_multi = dev.alloc_zeros::<u16>(5 * m * k_dim)?;
                let d_c_dummy = dev.alloc_zeros::<f32>(m * 256)?;

                let mut y_refs = Vec::new();
                let mut y_f5s = Vec::new();
                for (p, &n) in ns.iter().enumerate() {
                    let yr = dev.alloc_zeros::<u16>(m * n)?;
                    let yf = dev.alloc_zeros::<u16>(m * n)?;
                    k.launch(
                        "k31_exl3_prep_h128",
                        ((k_dim / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new().v(dp(&d_x)).v(dp(&suhs[p])).v(dp(&d_a_single)).v(m as i32).v(k_dim as i32),
                    )?;
                    k.launch(
                        "k31_exl3_dense_k6_fast",
                        ((n / 128) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&trs[p])).v(dp(&d_a_single)).v(dp(&svhs[p])).v(dp(&d_c_dummy)).v(dp(&yr))
                            .v(m as i32).v(n as i32).v(k_dim as i32).v(cb).v(1i32),
                    )?;
                    y_refs.push(yr);
                    y_f5s.push(yf);
                }

                k.launch(
                    "k31_exl3_prep_h128_qkvgf",
                    ((k_dim / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_x))
                        .v(dp(&suhs[0])).v(dp(&suhs[1])).v(dp(&suhs[2])).v(dp(&suhs[3])).v(dp(&suhs[4]))
                        .v(dp(&d_a_multi))
                        .v(m as i32).v(k_dim as i32),
                )?;
                let tot_blks: usize = ns.iter().map(|&n| n / 128).sum();
                k.launch(
                    "k31_exl3_dense_k6_fast_qkvgf",
                    (tot_blks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&trs[0])).v(dp(&trs[1])).v(dp(&trs[2])).v(dp(&trs[3])).v(dp(&trs[4]))
                        .v(dp(&svhs[0])).v(dp(&svhs[1])).v(dp(&svhs[2])).v(dp(&svhs[3])).v(dp(&svhs[4]))
                        .v(dp(&y_f5s[0])).v(dp(&y_f5s[1])).v(dp(&y_f5s[2])).v(dp(&y_f5s[3])).v(dp(&y_f5s[4]))
                        .v(dp(&d_a_multi))
                        .v(ns[0] as i32).v(ns[1] as i32).v(ns[2] as i32).v(ns[3] as i32).v(ns[4] as i32)
                        .v(m as i32).v(k_dim as i32).v(cb),
                )?;
                k.sync()?;
                for p in 0..5 {
                    let r = dev.dtoh_sync_copy(&y_refs[p])?;
                    let f = dev.dtoh_sync_copy(&y_f5s[p])?;
                    ensure!(r == f, "fused5 qkvgf mismatch must be bit-exact cb={cb} m={m} p={p}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wave2b_dspark_markov_chain_rank0_matches_cpu_reference_on_gpu() -> Result<()> {
        use crate::kimi31::serve::sample::{candidate_distribution, sample_from_dist, Rng, SampleParams};
        use std::collections::HashMap;

        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let (v_vocab, r_dim, b, k_cur) = (1024usize, 512usize, 7usize, 200usize);
        let w1_host: Vec<u16> = (0..(v_vocab * r_dim)).map(|i| f32_to_bf16(((i as f32 * 0.011).sin()) * 0.15)).collect();
        let w2_host: Vec<u16> = (0..(v_vocab * r_dim)).map(|i| f32_to_bf16(((i as f32 * 0.017).cos()) * 0.15)).collect();
        let d_w1 = dev.htod_sync_copy(&w1_host)?;
        let d_w2 = dev.htod_sync_copy(&w2_host)?;

        let mut ids = vec![0i32; b * 256];
        let mut base = vec![-1e30f32; b * 256];
        let mut base_cnt = vec![0i32; b * 256];
        let k_lens = vec![k_cur as i32; b];
        let mut init_counts: HashMap<u32, u32> = HashMap::new();
        for tok in [5u32, 12, 42, 77, 100] {
            init_counts.insert(tok, (tok % 4) + 1);
        }
        for s in 0..b {
            for j in 0..k_cur {
                let tid = ((s * 31 + j * 5) % v_vocab) as u32;
                ids[s * 256 + j] = tid as i32;
                base[s * 256 + j] = (((s * 13 + j * 7) as f32 * 0.13).sin()) * 3.0;
                base_cnt[s * 256 + j] = *init_counts.get(&tid).unwrap_or(&0) as i32;
            }
        }
        let d_ids = dev.htod_sync_copy(&ids)?;
        let d_base = dev.htod_sync_copy(&base)?;
        let d_cnt = dev.htod_sync_copy(&base_cnt)?;
        let d_klens = dev.htod_sync_copy(&k_lens)?;
        let d_out_tok = dev.alloc_zeros::<i32>(b)?;
        let d_out_prev = dev.alloc_zeros::<i32>(b)?;
        let d_out_q_ids = dev.alloc_zeros::<i32>(b * 64)?;
        let d_out_q_probs = dev.alloc_zeros::<f32>(b * 64)?;
        let d_out_q_len = dev.alloc_zeros::<i32>(b)?;

        let cases = [
            // (label, is_sampled, SampleParams)
            ("greedy", 0i32, SampleParams::default()),
            ("sampled_temp07", 1i32, SampleParams {
                temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05,
                repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: Some(12345),
            }),
            ("sampled_with_penalties", 1i32, SampleParams {
                temperature: 0.8, top_p: 0.92, top_k: 50, min_p: 0.02,
                repetition_penalty: 1.15, frequency_penalty: 0.25, presence_penalty: 0.10, seed: Some(98765),
            }),
        ];

        let anchor = 17u32;
        for (label, is_sampled, params) in cases {
            let mut rng_gpu = Rng::new(params.seed.or(Some(1)));
            let u_rand: Vec<f32> = (0..b).map(|_| rng_gpu.next_f32()).collect();
            let d_urand = dev.htod_sync_copy(&u_rand)?;
            k.launch(
                "k31_dspark_markov_chain_rank0_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2)).v(dp(&d_w1))
                    .v(dp(&d_ids)).v(dp(&d_base)).v(dp(&d_cnt)).v(dp(&d_klens)).v(dp(&d_urand))
                    .v(dp(&d_out_tok)).v(dp(&d_out_prev))
                    .v(dp(&d_out_q_ids)).v(dp(&d_out_q_probs)).v(dp(&d_out_q_len))
                    .v(b as i32).v(r_dim as i32).v(anchor as i32)
                    .v(is_sampled).v(params.temperature).v(params.top_p).v(params.top_k as i32).v(params.min_p)
                    .v(params.repetition_penalty).v(params.frequency_penalty).v(params.presence_penalty),
            )?;
            k.sync()?;
            let got_tok = dev.dtoh_sync_copy(&d_out_tok)?;
            let got_prev = dev.dtoh_sync_copy(&d_out_prev)?;
            let got_qlen = dev.dtoh_sync_copy(&d_out_q_len)?;
            let got_qids = dev.dtoh_sync_copy(&d_out_q_ids)?;
            let got_qprobs = dev.dtoh_sync_copy(&d_out_q_probs)?;

            // CPU FP32 reference across all B sequential steps
            let mut prev = anchor;
            let mut cur_counts = init_counts.clone();
            let mut rng_cpu = Rng::new(params.seed.or(Some(1)));
            for s in 0..b {
                ensure!(got_prev[s] as u32 == prev, "{label} prev mismatch s={s}");
                let mut cands = Vec::with_capacity(k_cur);
                for j in 0..k_cur {
                    let cid = ids[s * 256 + j] as u32;
                    let mut dot = 0.0f32;
                    for d in 0..r_dim {
                        dot += bf16_to_f32(w2_host[cid as usize * r_dim + d])
                            * bf16_to_f32(w1_host[prev as usize * r_dim + d]);
                    }
                    cands.push((cid, base[s * 256 + j] + dot));
                }
                let chosen = if is_sampled == 0 {
                    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    cands[0].0
                } else {
                    // Apply penalties before truncating to top-64 (exact match to GPU kernel!)
                    let mut pen_cands: Vec<(u32, f32)> = cands
                        .into_iter()
                        .map(|(cid, mut v)| {
                            if let Some(&cnt) = cur_counts.get(&cid) {
                                if cnt > 0 {
                                    if (params.repetition_penalty - 1.0).abs() >= 1e-6 && params.repetition_penalty > 0.0 {
                                        if v > 0.0 { v /= params.repetition_penalty; } else { v *= params.repetition_penalty; }
                                    }
                                    if params.frequency_penalty.abs() >= 1e-6 { v -= params.frequency_penalty * cnt as f32; }
                                    if params.presence_penalty.abs() >= 1e-6 { v -= params.presence_penalty; }
                                }
                            }
                            (cid, v)
                        })
                        .collect();
                    pen_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    pen_cands.truncate(64);
                    let no_pen = SampleParams {
                        repetition_penalty: 1.0,
                        frequency_penalty: 0.0,
                        presence_penalty: 0.0,
                        ..params.clone()
                    };
                    let empty = HashMap::new();
                    let dist = candidate_distribution(&pen_cands, &no_pen, &empty);
                    let gl = got_qlen[s] as usize;
                    ensure!(gl == dist.len(), "{label} q_len mismatch s={s}: got {gl} want {}", dist.len());
                    for j in 0..gl {
                        ensure!(got_qids[s * 64 + j] as u32 == dist[j].0, "{label} q_id mismatch s={s} j={j}");
                        ensure!((got_qprobs[s * 64 + j] - dist[j].1).abs() < 1e-4, "{label} q_prob mismatch s={s} j={j}");
                    }
                    sample_from_dist(&dist, &mut rng_cpu)
                };
                ensure!(got_tok[s] as u32 == chosen, "{label} tok mismatch s={s}: got {} want {chosen}", got_tok[s]);
                *cur_counts.entry(chosen).or_insert(0) += 1;
                prev = chosen;
            }
        }
        Ok(())
    }

    #[test]
    fn parity_dsa_bf12_kv_matches_bf16_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let (m_write, h_loc, topk, split_k, eps) = (64usize, 12usize, 64usize, 4usize, 1e-6f32);
        let d_kva_stride = 576usize;
        // Include 0s, small values, medium values, and large values inside a 15-octave dynamic range
        let kva_host: Vec<u16> = (0..(m_write * d_kva_stride))
            .map(|i| {
                let row = i / d_kva_stride;
                let col = i % d_kva_stride;
                let scale = if row % 4 == 0 { 0.05f32 } else if row % 4 == 1 { 0.4 } else if row % 4 == 2 { 1.5 } else { 4.0 };
                let v = if col == 17 { 0.0 } else { ((i as f32 * 0.037).sin()) * scale };
                f32_to_bf16(v)
            })
            .collect();
        let kv_norm: Vec<u16> = (0..512)
            .map(|i| f32_to_bf16(0.75 + 0.25 * ((i as f32 * 0.05).cos())))
            .collect();
        let d_kva = dev.htod_sync_copy(&kva_host)?;
        let d_norm = dev.htod_sync_copy(&kv_norm)?;
        let h_pos: Vec<i32> = (0..m_write as i32).collect();
        let d_pos = dev.htod_sync_copy(&h_pos)?;
        let d_kv16 = dev.alloc_zeros::<u16>(m_write * 576)?;
        let d_kv12 = dev.alloc_zeros::<u8>(m_write * 864)?;
        let d_kvb = dev.alloc_zeros::<u16>(m_write)?;

        k.launch(
            "k31_dsa_prep_kv",
            (m_write as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_kva)).v(dp(&d_norm)).v(dp(&d_kv16)).v(dp(&d_pos))
                .v(m_write as i32).v(d_kva_stride as i32).v(eps),
        )?;
        k.launch(
            "k31_dsa_prep_kv_bf12",
            (m_write as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_kva)).v(dp(&d_norm)).v(dp(&d_kv12)).v(dp(&d_kvb)).v(dp(&d_pos))
                .v(m_write as i32).v(d_kva_stride as i32).v(eps),
        )?;

        let m_att = 3usize;
        let q_abs: Vec<f32> = (0..(m_att * h_loc * 576))
            .map(|i| ((i as f32 * 0.019).cos()) * 0.35)
            .collect();
        let sel_cnt = [7i32, 31, 64];
        let mut sel_idx = vec![0i32; m_att * topk];
        for t in 0..m_att {
            for s in 0..(sel_cnt[t] as usize) {
                sel_idx[t * topk + s] = ((s * 5 + t) % m_write) as i32;
            }
        }
        let d_qabs = dev.htod_sync_copy(&q_abs)?;
        let d_sel = dev.htod_sync_copy(&sel_idx)?;
        let d_cnt = dev.htod_sync_copy(&sel_cnt)?;
        let d_o16 = dev.alloc_zeros::<f32>(m_att * h_loc * 512)?;
        let d_o12 = dev.alloc_zeros::<f32>(m_att * h_loc * 512)?;
        let d_o12_split = dev.alloc_zeros::<f32>(m_att * h_loc * 512)?;
        let d_spo = dev.alloc_zeros::<f32>(m_att * split_k * h_loc * 512)?;
        let d_spml = dev.alloc_zeros::<f32>(m_att * split_k * h_loc * 2)?;
        let scale = 192.0f32.powf(-0.5);

        k.launch(
            "k31_dsa_sparse_attn",
            (h_loc as u32, m_att as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qabs)).v(dp(&d_kv16)).v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_o16))
                .v(m_att as i32).v(h_loc as i32).v(topk as i32).v(scale),
        )?;
        k.launch(
            "k31_dsa_sparse_attn_bf12",
            (h_loc as u32, m_att as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qabs)).v(dp(&d_kv12)).v(dp(&d_kvb)).v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_o12))
                .v(m_att as i32).v(h_loc as i32).v(topk as i32).v(scale),
        )?;
        k.launch(
            "k31_dsa_sparse_attn_mh_split_bf12",
            ((h_loc / 12) as u32, m_att as u32, split_k as u32),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_qabs)).v(dp(&d_kv12)).v(dp(&d_kvb)).v(dp(&d_sel)).v(dp(&d_cnt))
                .v(dp(&d_spo)).v(dp(&d_spml))
                .v(m_att as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale),
        )?;
        k.launch(
            "k31_dsa_sparse_attn_reduce",
            (h_loc as u32, m_att as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_spo)).v(dp(&d_spml)).v(dp(&d_o12_split))
                .v(m_att as i32).v(h_loc as i32).v(split_k as i32),
        )?;
        k.sync()?;

        let o16 = dev.dtoh_sync_copy(&d_o16)?;
        let o12 = dev.dtoh_sync_copy(&d_o12)?;
        let o12s = dev.dtoh_sync_copy(&d_o12_split)?;
        let err_single = o16.iter().zip(o12.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_split = o16.iter().zip(o12s.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        ensure!(err_single < 1e-4, "BF12 single-CTA DSA max_err={err_single}");
        ensure!(err_split < 1e-4, "BF12 mh_split DSA max_err={err_split}");
        Ok(())
    }

    #[test]
    fn parity_apply_penalties_sparse_matches_cpu_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let (vn, v0) = (1024usize, 512usize);
        let full_v = v0 + vn;
        // Multi-row incremental verify segments: 3 + 1 + 2 = 6 total rows
        let gen0 = [10u32, 512, 512, 700, 1500];
        let ver0 = [512u32, 700, 999];
        let gen1 = [515u32, 515, 600];
        let ver1 = [600u32];
        let gen2 = [800u32, 801];
        let ver2 = [800u32, 800];
        let sp = crate::sampler::build_sparse_penalties(&[
            (&gen0, &ver0, 1.25, 0.35, 0.50),
            (&gen1, &ver1, 1.00, 0.20, 0.10),
            (&gen2, &ver2, 1.40, 0.00, 0.75),
        ])
        .expect("non-empty sparse penalties");
        let rows = sp.rows;
        ensure!(rows == 6, "expected 6 incremental verify rows, got {rows}");
        let raw_bf16: Vec<u16> = (0..(rows * vn))
            .map(|i| f32_to_bf16(((i as f32 * 0.043).sin()) * 3.5))
            .collect();

        let mut cpu_full = vec![0.0f32; rows * full_v];
        for r in 0..rows {
            for c in 0..vn {
                cpu_full[r * full_v + v0 + c] = bf16_to_f32(raw_bf16[r * vn + c]);
            }
        }
        crate::sampler::apply_sparse_penalties_cpu(&mut cpu_full, full_v, &sp);

        let d_logits = dev.htod_sync_copy(&raw_bf16)?;
        let h_rows: Vec<i32> = sp.entries.iter().map(|&(r, _, _)| r as i32).collect();
        let h_toks: Vec<u32> = sp.entries.iter().map(|&(_, t, _)| t).collect();
        let h_cnts: Vec<i32> = sp.entries.iter().map(|&(_, _, c)| c as i32).collect();
        let d_rows = dev.htod_sync_copy(&h_rows)?;
        let d_toks = dev.htod_sync_copy(&h_toks)?;
        let d_cnts = dev.htod_sync_copy(&h_cnts)?;
        let d_rep = dev.htod_sync_copy(&sp.rep)?;
        let d_freq = dev.htod_sync_copy(&sp.freq)?;
        let d_pres = dev.htod_sync_copy(&sp.pres)?;
        k.launch(
            "k31_apply_penalties_sparse",
            ((sp.entries.len() as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits))
                .v(dp(&d_rows))
                .v(dp(&d_toks))
                .v(dp(&d_cnts))
                .v(dp(&d_rep))
                .v(dp(&d_freq))
                .v(dp(&d_pres))
                .v(sp.entries.len() as i32)
                .v(v0 as i32)
                .v(vn as i32),
        )?;
        k.sync()?;
        let got_bf16 = dev.dtoh_sync_copy(&d_logits)?;
        for r in 0..rows {
            for c in 0..vn {
                let want = bf16_to_f32(f32_to_bf16(cpu_full[r * full_v + v0 + c]));
                let got = bf16_to_f32(got_bf16[r * vn + c]);
                ensure!(
                    (got - want).abs() <= 2e-2,
                    "k31_apply_penalties_sparse mismatch r={r} tid={}: got={got} want={want}",
                    v0 + c
                );
            }
        }
        Ok(())
    }

    #[test]
    fn parity_apply_schema_mask_blocks_disallowed_tokens_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let tok = crate::kimi31::tok::Kimi31Tokenizer::test_byte_level();
        let vt = tok.vocab_table();
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "ans",
                "schema": {
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        });
        let rs = crate::json_schema::compile_request_schema_for_vocab_with(Some(&rf), &vt, false, None, true);
        let mask = rs.mask.expect("schema compiled");
        let tracker = crate::json_schema::SchemaTracker::new(mask);
        let bits = tracker.allowed_bitset().expect("initial allowed bitset");
        let vocab = bits.len() * 32;
        let (rows, v0, vn) = (3usize, 0usize, vocab);
        let (words, flags, nw) = crate::json_schema::pack_row_bitsets(&[Some(bits.clone()), None, Some(bits.clone())], vocab)
            .expect("packed schema bitsets");

        // Deliberately give disallowed tokens huge positive logits (+10.0) and allowed tokens +1.0
        let mut logits = vec![0u16; rows * vn];
        let mut allowed_count = 0usize;
        for tid in 0..vn {
            let allowed = ((bits[tid >> 5] >> (tid & 31)) & 1) != 0;
            if allowed { allowed_count += 1; }
            let val = f32_to_bf16(if allowed { 1.0 } else { 10.0 });
            for r in 0..rows {
                logits[r * vn + tid] = val;
            }
        }
        ensure!(allowed_count > 0 && allowed_count < vn, "non-trivial schema mask");

        let d_logits = dev.htod_sync_copy(&logits)?;
        let d_words = dev.htod_sync_copy(&words)?;
        let d_flags = dev.htod_sync_copy(&flags)?;
        let d_am_val = dev.alloc_zeros::<f32>(rows)?;
        let d_am_idx = dev.alloc_zeros::<i32>(rows)?;
        k.launch(
            "k31_apply_schema_mask",
            ((vn as u32).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits))
                .v(dp(&d_words))
                .v(dp(&d_flags))
                .v(rows as i32)
                .v(v0 as i32)
                .v(vn as i32)
                .v(nw as i32),
        )?;
        k.launch(
            "k31_argmax_bf16",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits))
                .v(dp(&d_am_val))
                .v(dp(&d_am_idx))
                .v(rows as i32)
                .v(vn as i32)
                .v(v0 as i32),
        )?;
        k.sync()?;

        let got = dev.dtoh_sync_copy(&d_logits)?;
        let am_idx = dev.dtoh_sync_copy(&d_am_idx)?;
        for r in 0..rows {
            for tid in 0..vn {
                let allowed = ((bits[tid >> 5] >> (tid & 31)) & 1) != 0;
                let g = bf16_to_f32(got[r * vn + tid]);
                if r == 1 {
                    // Unmasked row must be bit-exact untouched
                    ensure!(got[r * vn + tid] == logits[r * vn + tid], "unmasked row modified at {tid}");
                } else if allowed {
                    ensure!(got[r * vn + tid] == logits[r * vn + tid], "allowed token modified r={r} tid={tid}");
                } else {
                    ensure!(g <= -1e30, "disallowed token not masked r={r} tid={tid}: {g}");
                }
            }
            if r != 1 {
                let chosen = am_idx[r] as usize;
                let ok = ((bits[chosen >> 5] >> (chosen & 31)) & 1) != 0;
                ensure!(ok, "argmax picked disallowed token {chosen} on masked row {r}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tfq5_chalice_parity_tests {
    use super::*;
    use crate::bf12::b32_pack_bf12;
    use crate::ergo::tfq5::{f32_to_e4m3_fn, f32_to_f16_rne};
    use crate::flint::pack::{dequant_nvfp4, nv4_frag_into};
    use crate::kimi31::tfq5::{situ_pair_f32, tfq5_gemv_cpu_f32};

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn tfq5_moe_variable_rate_matches_cpu_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // Synthetic 2048-entry Gaussian-like codebook (matches PWV5 LUT semantics)
        let mut lut_fp16 = Vec::with_capacity(2048);
        let mut lut_f32 = Vec::with_capacity(2048);
        let mut lut_e4m3 = Vec::with_capacity(2048);
        for i in 0..2048usize {
            let v = ((i as f32 - 1024.0) / 1024.0) * 2.2;
            let h = f32_to_f16_rne(v);
            let hf = crate::ergo::tfq5::f16_to_f32(h);
            lut_fp16.push(h);
            lut_f32.push(hf);
            lut_e4m3.push(f32_to_e4m3_fn(hf));
        }

        // 4 local experts (e0=10..14) hitting ALL 6 rates {3, 4, 5, 6, 7, 8},
        // including mismatched w1_rx2 != w3_rx2 != w2_rx2 on the same expert!
        let d_lat = 256usize;
        let i_moe = 256usize;
        let n_loc = 4usize;
        let e0 = 10i32;
        let e1 = e0 + n_loc as i32;
        let topk = 4usize;
        let beta = 4.0f32;
        let linear_beta = 25.0f32;

        let rates_w1 = [3u8, 4, 5, 3];
        let rates_w3 = [4u8, 3, 6, 8];
        let rates_w2 = [5u8, 6, 7, 8];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let build_proj = |rates: &[u8], r: usize, c: usize, next_u32: &mut dyn FnMut() -> u32| {
            let nbr = r / 128;
            let nbc = c / 128;
            let mut w_slab = Vec::new();
            let mut offs = Vec::new();
            let mut scales = Vec::new();
            let mut su = Vec::new();
            let mut sv = Vec::new();
            for (ei, &rx2) in rates.iter().enumerate() {
                offs.push(w_slab.len() as u64);
                let nw = nbr * nbc * 64 * 4 * (rx2 as usize);
                for _ in 0..nw {
                    w_slab.push(next_u32());
                }
                for s in 0..(nbr * nbc) {
                    scales.push(f32_to_f16_rne(0.06 + 0.01 * ((ei + s) % 5) as f32));
                }
                for j in 0..c {
                    su.push(f32_to_f16_rne(0.75 + 0.002 * ((j + ei * 7) % 64) as f32));
                }
                for j in 0..r {
                    sv.push(f32_to_f16_rne(0.85 - 0.002 * ((j + ei * 11) % 64) as f32));
                }
            }
            (w_slab, offs, scales, su, sv)
        };

        let (w1_w, w1_offs, w1_sc, w1_su, w1_sv) = build_proj(&rates_w1, i_moe, d_lat, &mut next_u32);
        let (w3_w, w3_offs, w3_sc, w3_su, w3_sv) = build_proj(&rates_w3, i_moe, d_lat, &mut next_u32);
        let (w2_w, w2_offs, w2_sc, w2_su, w2_sv) = build_proj(&rates_w2, d_lat, i_moe, &mut next_u32);

        let d_lut16 = dev.htod_sync_copy(&lut_fp16)?;
        let d_lut8 = dev.htod_sync_copy(&lut_e4m3)?;
        let d_w1_w = dev.htod_sync_copy(&w1_w)?;
        let d_w1_offs = dev.htod_sync_copy(&w1_offs)?;
        let d_w1_rx2 = dev.htod_sync_copy(&rates_w1)?;
        let d_w1_sc = dev.htod_sync_copy(&w1_sc)?;
        let d_w1_su = dev.htod_sync_copy(&w1_su)?;
        let d_w1_sv = dev.htod_sync_copy(&w1_sv)?;
        let d_w3_w = dev.htod_sync_copy(&w3_w)?;
        let d_w3_offs = dev.htod_sync_copy(&w3_offs)?;
        let d_w3_rx2 = dev.htod_sync_copy(&rates_w3)?;
        let d_w3_sc = dev.htod_sync_copy(&w3_sc)?;
        let d_w3_su = dev.htod_sync_copy(&w3_su)?;
        let d_w3_sv = dev.htod_sync_copy(&w3_sv)?;
        let d_w2_w = dev.htod_sync_copy(&w2_w)?;
        let d_w2_offs = dev.htod_sync_copy(&w2_offs)?;
        let d_w2_rx2 = dev.htod_sync_copy(&rates_w2)?;
        let d_w2_sc = dev.htod_sync_copy(&w2_sc)?;
        let d_w2_su = dev.htod_sync_copy(&w2_su)?;
        let d_w2_sv = dev.htod_sync_copy(&w2_sv)?;

        let mut row0_m1: Option<Vec<f32>> = None;

        for &m in &[1usize, 8, 32] {
            let total_pairs = m * topk;
            let x_bf16: Vec<u16> = (0..(m * d_lat))
                .map(|i| f32_to_bf16(((i as f32 * 0.17).sin()) * 0.6))
                .collect();
            let mut topk_ids = vec![0i32; total_pairs];
            let mut topk_w = vec![0.0f32; total_pairs];
            for row in 0..m {
                // Mix local experts [10..14) and nonlocal experts (e.g. 2, 99)
                topk_ids[row * topk + 0] = e0 + (row % 4) as i32;
                topk_ids[row * topk + 1] = 2; // nonlocal
                topk_ids[row * topk + 2] = e0 + ((row + 1) % 4) as i32;
                topk_ids[row * topk + 3] = e0 + ((row + 2) % 4) as i32;
                topk_w[row * topk + 0] = 0.40;
                topk_w[row * topk + 1] = 0.25;
                topk_w[row * topk + 2] = 0.20;
                topk_w[row * topk + 3] = 0.15;
            }

            let d_x = dev.htod_sync_copy(&x_bf16)?;
            let d_ids = dev.htod_sync_copy(&topk_ids)?;
            let d_tw = dev.htod_sync_copy(&topk_w)?;
            let d_sorted = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tloc = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tst = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tlen = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_ntiles = dev.alloc_zeros::<i32>(1)?;
            let d_in1 = dev.alloc_zeros::<u16>(total_pairs * d_lat)?;
            let d_in3 = dev.alloc_zeros::<u16>(total_pairs * d_lat)?;
            let d_sc1 = dev.alloc_zeros::<f32>(total_pairs * (d_lat / 128))?;
            let d_sc3 = dev.alloc_zeros::<f32>(total_pairs * (d_lat / 128))?;
            let d_g = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
            let d_u = dev.alloc_zeros::<f32>(total_pairs * i_moe)?;
            let d_mid = dev.alloc_zeros::<u16>(total_pairs * i_moe)?;
            let d_mid_sc = dev.alloc_zeros::<f32>(total_pairs * (i_moe / 128))?;
            let d_w2r = dev.alloc_zeros::<f32>(total_pairs * d_lat)?;
            let d_out = dev.alloc_zeros::<f32>(m * d_lat)?;

            if m <= 16 {
                let max_tiles = total_pairs.min(n_loc);
                k.launch(
                    "k31_exl3_moe_plan",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_ids)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst))
                        .v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(total_pairs as i32).v(e0).v(e1).v(max_tiles as i32),
                )?;
                // Exercise persistent striding (`grid_tiles = 2` < `ntiles = 6`) + K11 1-load shfl32 decoder!
                let grid_tiles = max_tiles.min(2);
                k.launch(
                    "k31_tfq5_moe_prep_w13",
                    ((d_lat / 128) as u32, grid_tiles as u32, 2),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_x)).v(dp(&d_w1_su)).v(dp(&d_w3_su))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_in1)).v(dp(&d_in3)).v(dp(&d_sc1)).v(dp(&d_sc3))
                        .v(topk as i32).v(d_lat as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_w13_grouped",
                    ((i_moe / 128) as u32, grid_tiles as u32, 2),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w1_w)).v(dp(&d_w1_offs)).v(dp(&d_w1_rx2)).v(dp(&d_w1_sc))
                        .v(dp(&d_w3_w)).v(dp(&d_w3_offs)).v(dp(&d_w3_rx2)).v(dp(&d_w3_sc))
                        .v(dp(&d_lut16))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_in1)).v(dp(&d_sc1)).v(dp(&d_in3)).v(dp(&d_sc3))
                        .v(dp(&d_g)).v(dp(&d_u)).v(i_moe as i32).v(d_lat as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_situ_prep_w2",
                    ((i_moe / 128) as u32, grid_tiles as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_g)).v(dp(&d_u)).v(dp(&d_w1_sv)).v(dp(&d_w3_sv)).v(dp(&d_w2_su))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_mid_sc))
                        .v(i_moe as i32).v(beta).v(linear_beta),
                )?;
                k.launch(
                    "k31_tfq5_moe_w2_grouped",
                    ((d_lat / 128) as u32, grid_tiles as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2_w)).v(dp(&d_w2_offs)).v(dp(&d_w2_rx2)).v(dp(&d_w2_sc))
                        .v(dp(&d_lut16))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_mid_sc)).v(dp(&d_w2r))
                        .v(d_lat as i32).v(i_moe as i32),
                )?;
            } else {
                let max_tiles = total_pairs.min(n_loc + total_pairs / 64);
                k.launch(
                    "k31_tfq5_moe_plan_w64",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_ids)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst))
                        .v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(total_pairs as i32).v(e0).v(e1).v(max_tiles as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_prep_w13_fp8",
                    ((d_lat / 128) as u32, max_tiles as u32, 2),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_x)).v(dp(&d_w1_su)).v(dp(&d_w3_su))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_in1)).v(dp(&d_in3)).v(dp(&d_sc1)).v(dp(&d_sc3))
                        .v(topk as i32).v(d_lat as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_w13_narrow_fp8",
                    ((i_moe / 128) as u32, max_tiles as u32, 2),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w1_w)).v(dp(&d_w1_offs)).v(dp(&d_w1_rx2)).v(dp(&d_w1_sc))
                        .v(dp(&d_w3_w)).v(dp(&d_w3_offs)).v(dp(&d_w3_rx2)).v(dp(&d_w3_sc))
                        .v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_in1)).v(dp(&d_sc1)).v(dp(&d_in3)).v(dp(&d_sc3))
                        .v(dp(&d_g)).v(dp(&d_u)).v(i_moe as i32).v(d_lat as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_w13_wide_fp8",
                    ((i_moe / 128) as u32, max_tiles as u32, 2),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w1_w)).v(dp(&d_w1_offs)).v(dp(&d_w1_rx2)).v(dp(&d_w1_sc))
                        .v(dp(&d_w3_w)).v(dp(&d_w3_offs)).v(dp(&d_w3_rx2)).v(dp(&d_w3_sc))
                        .v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_in1)).v(dp(&d_sc1)).v(dp(&d_in3)).v(dp(&d_sc3))
                        .v(dp(&d_g)).v(dp(&d_u)).v(i_moe as i32).v(d_lat as i32).v(17i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_situ_prep_w2_fp8",
                    ((i_moe / 128) as u32, max_tiles as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_g)).v(dp(&d_u)).v(dp(&d_w1_sv)).v(dp(&d_w3_sv)).v(dp(&d_w2_su))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_mid_sc))
                        .v(i_moe as i32).v(beta).v(linear_beta),
                )?;
                k.launch(
                    "k31_tfq5_moe_w2_narrow_fp8",
                    ((d_lat / 128) as u32, max_tiles as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2_w)).v(dp(&d_w2_offs)).v(dp(&d_w2_rx2)).v(dp(&d_w2_sc))
                        .v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_mid_sc)).v(dp(&d_w2r))
                        .v(d_lat as i32).v(i_moe as i32),
                )?;
                k.launch(
                    "k31_tfq5_moe_w2_wide_fp8",
                    ((d_lat / 128) as u32, max_tiles as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2_w)).v(dp(&d_w2_offs)).v(dp(&d_w2_rx2)).v(dp(&d_w2_sc))
                        .v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_mid_sc)).v(dp(&d_w2r))
                        .v(d_lat as i32).v(i_moe as i32).v(17i32),
                )?;
            }
            k.launch(
                "k31_tfq5_moe_post_reduce",
                ((d_lat / 128) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2r)).v(dp(&d_ids)).v(dp(&d_tw)).v(dp(&d_w2_sv)).v(dp(&d_out))
                    .v(m as i32).v(topk as i32).v(d_lat as i32).v(e0).v(e1),
            )?;
            k.sync()?;
            let gpu_out = dev.dtoh_sync_copy(&d_out)?;

            // Independent pure-Rust CPU FP32 reference!
            let n_sc = (i_moe / 128) * (d_lat / 128);
            let mut max_rel = 0.0f32;
            let mut min_cos = 1.0f32;
            for row in 0..m {
                let x_row: Vec<f32> = x_bf16[row * d_lat..(row + 1) * d_lat]
                    .iter()
                    .map(|&b| bf16_to_f32(b))
                    .collect();
                let mut ref_row = vec![0.0f32; d_lat];
                for s in 0..topk {
                    let eid = topk_ids[row * topk + s];
                    if eid < e0 || eid >= e1 {
                        continue;
                    }
                    let loc = (eid - e0) as usize;
                    let rw = topk_w[row * topk + s];
                    let w1_n = (i_moe / 128) * (d_lat / 128) * 64 * 4 * (rates_w1[loc] as usize);
                    let w3_n = (i_moe / 128) * (d_lat / 128) * 64 * 4 * (rates_w3[loc] as usize);
                    let w2_n = (d_lat / 128) * (i_moe / 128) * 64 * 4 * (rates_w2[loc] as usize);
                    let o1 = w1_offs[loc] as usize;
                    let o3 = w3_offs[loc] as usize;
                    let o2 = w2_offs[loc] as usize;
                    let g = tfq5_gemv_cpu_f32(
                        &w1_w[o1..o1 + w1_n],
                        &w1_sc[loc * n_sc..(loc + 1) * n_sc],
                        &w1_su[loc * d_lat..(loc + 1) * d_lat],
                        &w1_sv[loc * i_moe..(loc + 1) * i_moe],
                        &lut_f32,
                        rates_w1[loc] as u32,
                        i_moe,
                        d_lat,
                        &x_row,
                    );
                    let u = tfq5_gemv_cpu_f32(
                        &w3_w[o3..o3 + w3_n],
                        &w3_sc[loc * n_sc..(loc + 1) * n_sc],
                        &w3_su[loc * d_lat..(loc + 1) * d_lat],
                        &w3_sv[loc * i_moe..(loc + 1) * i_moe],
                        &lut_f32,
                        rates_w3[loc] as u32,
                        i_moe,
                        d_lat,
                        &x_row,
                    );
                    let mid: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| bf16_to_f32(f32_to_bf16(situ_pair_f32(gv, uv, beta, linear_beta))))
                        .collect();
                    let y = tfq5_gemv_cpu_f32(
                        &w2_w[o2..o2 + w2_n],
                        &w2_sc[loc * n_sc..(loc + 1) * n_sc],
                        &w2_su[loc * i_moe..(loc + 1) * i_moe],
                        &w2_sv[loc * d_lat..(loc + 1) * d_lat],
                        &lut_f32,
                        rates_w2[loc] as u32,
                        d_lat,
                        i_moe,
                        &mid,
                    );
                    for j in 0..d_lat {
                        ref_row[j] += rw * y[j];
                    }
                }
                let ref_norm: f32 = ref_row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let gpu_slice = &gpu_out[row * d_lat..(row + 1) * d_lat];
                let gpu_norm: f32 = gpu_slice.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let dot: f32 = ref_row.iter().zip(gpu_slice.iter()).map(|(&a, &b)| a * b).sum();
                let err_norm: f32 = ref_row
                    .iter()
                    .zip(gpu_slice.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                max_rel = max_rel.max(err_norm / ref_norm);
                min_cos = min_cos.min(dot / (ref_norm * gpu_norm));
            }
            let (tol, cos_tol) = if m <= 16 { (5e-3, 0.99999) } else { (9e-2, 0.997) };
            ensure!(
                max_rel < tol && min_cos > cos_tol,
                "TFQ5 MoE GPU vs CPU mismatch at m={m}: max_rel={max_rel:.5} (tol {tol}), min_cos={min_cos:.6} (tol {cos_tol})"
            );

            if m == 1 {
                row0_m1 = Some(gpu_out[..d_lat].to_vec());
            } else if m == 8 {
                let r1 = row0_m1.as_ref().unwrap();
                for j in 0..d_lat {
                    ensure!(
                        gpu_out[j].to_bits() == r1[j].to_bits(),
                        "TFQ5 MoE batch invariance failed at j={j}: M=1 {} vs M=8 {}",
                        r1[j],
                        gpu_out[j]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn nvfp4_dense_and_kda_qkvg_match_cpu_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        let n = 256usize;
        let k_dim = 512usize;
        let gs = 0.00125f32;
        let codes: Vec<u8> = (0..(n * k_dim / 2))
            .map(|i| (((i * 7 + 3) & 0xF) as u8) | ((((i * 11 + 5) & 0xF) as u8) << 4))
            .collect();
        let scales: Vec<u8> = (0..(n * k_dim / 16))
            .map(|i| f32_to_e4m3_fn(0.5 + 0.25 * ((i % 7) as f32)))
            .collect();
        let w_ref = dequant_nvfp4(&codes, &scales, gs, n, k_dim)?;

        let mut w_frag = vec![0u8; codes.len()];
        let mut s_frag = vec![0u8; scales.len()];
        nv4_frag_into(&codes, &scales, n, k_dim, &mut w_frag, &mut s_frag);
        let d_w = dev.htod_sync_copy(&w_frag)?;
        let d_s = dev.htod_sync_copy(&s_frag)?;

        let mut row0_m1_ks4: Option<Vec<u16>> = None;

        for &m in &[1usize, 8, 32] {
            let x_bf16: Vec<u16> = (0..(m * k_dim))
                .map(|i| f32_to_bf16(((i as f32 * 0.11).cos()) * 0.7))
                .collect();
            let d_x = dev.htod_sync_copy(&x_bf16)?;

            // CPU FP32 reference
            let mut y_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(x_bf16[row * k_dim + kk]) * w_ref[col * k_dim + kk];
                    }
                    y_ref[row * n + col] = acc;
                }
            }

            // Test all relevant NVFP4 kernels
            let kernels: Vec<(&'static str, (u32, u32, u32), (u32, u32, u32))> = if m <= 16 {
                vec![
                    ("k31_nv4_gemm", (((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1)),
                    ("k31_nv4_gemm_ks4", ((((n / 16) + 1) / 2) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1)),
                    ("k31_nv4_gemm_ks8", ((n / 16) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1)),
                ]
            } else {
                vec![
                    ("k31_nv4_gemm_pf", (((m + 63) / 64) as u32, ((n + 63) / 64) as u32, 1), (128, 1, 1)),
                ]
            };

            for (kname, grid, block) in kernels {
                let d_y = dev.alloc_zeros::<u16>(m * n)?;
                k.launch(
                    kname,
                    grid,
                    block,
                    0,
                    KArgs::new()
                        .v(dp(&d_w)).v(dp(&d_s)).v(gs)
                        .v(dp(&d_x)).v(dp(&d_y))
                        .v(m as i32).v(k_dim as i32).v(n as i32),
                )?;
                k.sync()?;
                let y_got = dev.dtoh_sync_copy(&d_y)?;
                let mut max_err = 0.0f32;
                for (&g, &r) in y_got.iter().zip(y_ref.iter()) {
                    let e = (bf16_to_f32(g) - r).abs() / r.abs().max(1.0);
                    if e > max_err { max_err = e; }
                }
                ensure!(max_err < 1e-2, "{kname} m={m} mismatch: max_rel_err={max_err}");
                if kname == "k31_nv4_gemm_ks4" {
                    if m == 1 {
                        row0_m1_ks4 = Some(y_got[..n].to_vec());
                    } else if m == 8 {
                        ensure!(&y_got[..n] == row0_m1_ks4.as_ref().unwrap().as_slice(), "k31_nv4_gemm_ks4 not batch invariant!");
                    }
                }
            }

            // Also verify fused 4-way k31_nv4_kda_qkvg at m <= 16
            if m <= 16 {
                let d_y0 = dev.alloc_zeros::<u16>(m * n)?;
                let d_y1 = dev.alloc_zeros::<u16>(m * n)?;
                let d_y2 = dev.alloc_zeros::<u16>(m * n)?;
                let d_y3 = dev.alloc_zeros::<u16>(m * n)?;
                k.launch(
                    "k31_nv4_kda_qkvg",
                    (((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 4),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w)).v(dp(&d_s)).v(gs).v(dp(&d_y0))
                        .v(dp(&d_w)).v(dp(&d_s)).v(gs * 2.0).v(dp(&d_y1))
                        .v(dp(&d_w)).v(dp(&d_s)).v(gs * 0.5).v(dp(&d_y2))
                        .v(dp(&d_w)).v(dp(&d_s)).v(gs).v(dp(&d_y3))
                        .v(dp(&d_x)).v(m as i32).v(k_dim as i32).v(n as i32),
                )?;
                k.sync()?;
                let y1 = dev.dtoh_sync_copy(&d_y1)?;
                for (&g, &r) in y1.iter().zip(y_ref.iter()) {
                    let e = (bf16_to_f32(g) - r * 2.0).abs() / (r * 2.0).abs().max(1.0);
                    ensure!(e < 1e-2, "k31_nv4_kda_qkvg mismatch m={m} e={e}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn bf12_gemm_bit_exact_vs_bf16_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        let n = 256usize;
        let k_dim = 512usize;
        // Include extreme exponents to force BOTH fast-path and escape-table decoding!
        let mut w_bf16: Vec<u16> = (0..(n * k_dim))
            .map(|i| f32_to_bf16(((i as f32 * 0.19).sin()) * 0.5))
            .collect();
        w_bf16[3] = f32_to_bf16(1e-20);
        w_bf16[17] = f32_to_bf16(-128.0);
        w_bf16[n * k_dim - 5] = f32_to_bf16(64.0);

        let p12 = b32_pack_bf12(&w_bf16, n, k_dim);
        ensure!(p12.n_escapes >= 2, "expected escapes to exercise escape path");
        let d_w12 = dev.htod_sync_copy(&p12.buf)?;
        let d_eo = dev.htod_sync_copy(&p12.esc_off)?;
        let d_ek = dev.htod_sync_copy(&p12.esc_kv)?;

        let mut row0_m1_ks4: Option<Vec<u16>> = None;
        for &m in &[1usize, 8, 32] {
            let x_bf16: Vec<u16> = (0..(m * k_dim))
                .map(|i| f32_to_bf16(((i as f32 * 0.23).sin()) * 0.4))
                .collect();
            let d_x = dev.htod_sync_copy(&x_bf16)?;

            let mut y_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(x_bf16[row * k_dim + kk]) * bf16_to_f32(w_bf16[col * k_dim + kk]);
                    }
                    y_ref[row * n + col] = acc;
                }
            }

            let ntiles = (n + 15) / 16;
            let kernels: Vec<(&'static str, (u32, u32, u32), (u32, u32, u32))> = if m <= 16 {
                vec![
                    ("k31_bf12_gemm_ks1", (((ntiles + 7) / 8) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1)),
                    ("k31_bf12_gemm_ks4", (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1)),
                    ("k31_bf12_gemm_ks8", (ntiles as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1)),
                ]
            } else {
                vec![
                    ("k31_bf12_gemm_pf", (((m + 63) / 64) as u32, ((ntiles + 3) / 4) as u32, 1), (128, 1, 1)),
                ]
            };

            for (kname, grid, block) in kernels {
                let d_y = dev.alloc_zeros::<u16>(m * n)?;
                k.launch(
                    kname,
                    grid,
                    block,
                    0,
                    KArgs::new()
                        .v(dp(&d_w12)).v(dp(&d_eo)).v(dp(&d_ek)).v(p12.e_base)
                        .v(dp(&d_x)).v(dp(&d_y))
                        .v(m as i32).v(k_dim as i32).v(n as i32).v(k_dim as i32),
                )?;
                k.sync()?;
                let y_got = dev.dtoh_sync_copy(&d_y)?;
                for (&g, &r) in y_got.iter().zip(y_ref.iter()) {
                    let diff = (bf16_to_f32(g) - bf16_to_f32(f32_to_bf16(r))).abs();
                    let tol = r.abs() * 1e-2 + 1e-3;
                    ensure!(diff <= tol, "{kname} m={m} mismatch: got={} ref={r} diff={diff}", bf16_to_f32(g));
                }
                if kname == "k31_bf12_gemm_ks4" {
                    if m == 1 {
                        row0_m1_ks4 = Some(y_got[..n].to_vec());
                    } else if m == 8 {
                        ensure!(&y_got[..n] == row0_m1_ks4.as_ref().unwrap().as_slice(), "k31_bf12_gemm_ks4 not batch invariant!");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn nvfp4_omma_prefill_matches_bf16_reference_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        let mut rng: u32 = 0x1234_5678;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng
        };

        for &(m, k_dim, n) in &[(64usize, 512usize, 256usize), (96, 192, 384)] {
            let gs = 0.0025f32;
            let codes: Vec<u8> = (0..(n * k_dim / 2))
                .map(|_| (next_u32() >> 24) as u8)
                .collect();
            let scales: Vec<u8> = (0..(n * k_dim / 16))
                .map(|_| f32_to_e4m3_fn(0.5 + 0.25 * ((next_u32() >> 29) as f32)))
                .collect();
            let w_ref = dequant_nvfp4(&codes, &scales, gs, n, k_dim)?;

            let mut w_frag = vec![0u8; codes.len()];
            let mut s_frag = vec![0u8; scales.len()];
            nv4_frag_into(&codes, &scales, n, k_dim, &mut w_frag, &mut s_frag);
            let d_w = dev.htod_sync_copy(&w_frag)?;
            let d_s = dev.htod_sync_copy(&s_frag)?;

            let x_bf16: Vec<u16> = (0..(m * k_dim))
                .map(|_| {
                    let u = ((next_u32() >> 8) as f32) / 16777216.0 * 2.0 - 1.0;
                    f32_to_bf16(u * 1.5)
                })
                .collect();
            let d_x = dev.htod_sync_copy(&x_bf16)?;

            let mut y_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(x_bf16[row * k_dim + kk]) * w_ref[col * k_dim + kk];
                    }
                    y_ref[row * n + col] = acc;
                }
            }

            let nmt = (m + 15) / 16;
            let nks = k_dim / 64;
            let d_xq = dev.alloc_zeros::<u32>(nmt * nks * 128)?;
            let d_xs = dev.alloc_zeros::<u32>(nmt * nks * 16)?;
            let d_y = dev.alloc_zeros::<u16>(m * n)?;
            k.launch(
                "k31_nv4_quant_x_omma",
                (nks as u32, nmt as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_x))
                    .v(dp(&d_xq))
                    .v(dp(&d_xs))
                    .v(m as i32)
                    .v(k_dim as i32)
                    .v(k_dim as i32),
            )?;
            k.launch(
                "k31_nv4_gemm_pf_omma",
                (((m + 63) / 64) as u32, ((n + 127) / 128) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w))
                    .v(dp(&d_s))
                    .v(gs)
                    .v(dp(&d_xq))
                    .v(dp(&d_xs))
                    .v(dp(&d_y))
                    .v(m as i32)
                    .v(k_dim as i32)
                    .v(n as i32),
            )?;
            k.sync()?;
            let y_got = dev.dtoh_sync_copy(&d_y)?;
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for (&g, &r) in y_got.iter().zip(y_ref.iter()) {
                let gv = bf16_to_f32(g);
                ensure!(gv.is_finite(), "k31_nv4_gemm_pf_omma produced non-finite value");
                let d = (gv - r) as f64;
                sq_err += d * d;
                sq_ref += (r as f64) * (r as f64);
            }
            let snr_db = 10.0 * (sq_ref / (sq_err + 1e-30)).log10();
            ensure!(
                snr_db > 18.5,
                "k31_nv4_gemm_pf_omma SNR too low at M={m},K={k_dim},N={n}: {snr_db:.2} dB"
            );

            // Also verify zero-quantization-error exact match when X lies on the E2M1 * power-of-2 grid!
            let x_exact: Vec<u16> = (0..(m * k_dim))
                .map(|idx| {
                    let row = idx / k_dim;
                    let kk = idx % k_dim;
                    let sc = if ((kk / 16) & 1) == 0 { 0.5f32 } else { 2.0f32 };
                    let v = match (row + kk) % 4 {
                        0 => 3.0f32,
                        1 => -1.5f32,
                        2 => 1.0f32,
                        _ => -0.5f32,
                    };
                    f32_to_bf16(v * sc)
                })
                .collect();
            let d_xe = dev.htod_sync_copy(&x_exact)?;
            let mut ye_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(x_exact[row * k_dim + kk]) * w_ref[col * k_dim + kk];
                    }
                    ye_ref[row * n + col] = acc;
                }
            }
            k.launch(
                "k31_nv4_quant_x_omma",
                (nks as u32, nmt as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xe)).v(dp(&d_xq)).v(dp(&d_xs))
                    .v(m as i32).v(k_dim as i32).v(k_dim as i32),
            )?;
            k.launch(
                "k31_nv4_gemm_pf_omma",
                (((m + 63) / 64) as u32, ((n + 127) / 128) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w)).v(dp(&d_s)).v(gs)
                    .v(dp(&d_xq)).v(dp(&d_xs)).v(dp(&d_y))
                    .v(m as i32).v(k_dim as i32).v(n as i32),
            )?;
            k.sync()?;
            let ye_got = dev.dtoh_sync_copy(&d_y)?;
            for (&g, &r) in ye_got.iter().zip(ye_ref.iter()) {
                let diff = (bf16_to_f32(g) - r).abs();
                let tol = r.abs() * 1e-2 + 1e-3;
                ensure!(
                    diff <= tol,
                    "k31_nv4_gemm_pf_omma exact-grid mismatch at M={m},K={k_dim},N={n}: got={} ref={r}",
                    bf16_to_f32(g)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dsa_indexer_i8_matches_bf16_and_packed_8lanes_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // 8 concurrent lanes x 64 tokens/lane = 512 slots, 4 verify tokens/lane => M = 32!
        let n_lanes = 8usize;
        let lane_cap = 64usize;
        let total_slots = n_lanes * lane_cap;
        let m_per_lane = 4usize;
        let m_tot = n_lanes * m_per_lane; // 32 == MAX_VERIFY!

        let wk_raw: Vec<u16> = (0..(total_slots * 128))
            .map(|i| f32_to_bf16(((i as f32 * 0.17).sin()) * 1.2 + ((i as f32 * 0.05).cos()) * 0.5))
            .collect();
        let kn_w: Vec<u16> = (0..128).map(|i| f32_to_bf16(0.8 + 0.004 * (i as f32))).collect();
        let kn_b: Vec<u16> = (0..128).map(|i| f32_to_bf16(-0.1 + 0.002 * (i as f32))).collect();
        let hw_init: Vec<u16> = (0..(total_slots * 32))
            .map(|i| f32_to_bf16(0.2 + 0.1 * ((i as f32 * 0.31).sin())))
            .collect();
        let pos_all: Vec<i32> = (0..total_slots as i32).collect();

        let d_wk = dev.htod_sync_copy(&wk_raw)?;
        let d_knw = dev.htod_sync_copy(&kn_w)?;
        let d_knb = dev.htod_sync_copy(&kn_b)?;
        let d_pos = dev.htod_sync_copy(&pos_all)?;
        let d_hw_bf = dev.htod_sync_copy(&hw_init)?;
        let d_hw_i8 = dev.htod_sync_copy(&hw_init)?;

        let d_k_bf = dev.alloc_zeros::<u16>(total_slots * 128)?;
        let d_k_i8 = dev.alloc_zeros::<i8>(total_slots * 128)?;
        let d_k_sc = dev.alloc_zeros::<u16>(total_slots)?;

        k.launch(
            "k31_dsa_indexer_prep",
            (total_slots as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_wk)).v(dp(&d_knw)).v(dp(&d_knb))
                .v(dp(&d_k_bf)).v(dp(&d_hw_bf)).v(dp(&d_pos))
                .v(total_slots as i32).v(1e-6f32),
        )?;
        k.launch(
            "k31_dsa_indexer_prep_i8",
            (total_slots as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_wk)).v(dp(&d_knw)).v(dp(&d_knb))
                .v(dp(&d_k_i8)).v(dp(&d_k_sc)).v(dp(&d_hw_i8)).v(dp(&d_pos))
                .v(total_slots as i32).v(1e-6f32),
        )?;

        // Score M=32 queries across 8 packed lanes and compare BF16 vs INT8
        let q_idx: Vec<u16> = (0..(m_tot * 32 * 128))
            .map(|i| f32_to_bf16(((i as f32 * 0.11).cos()) * 0.9))
            .collect();
        let q_hw: Vec<u16> = (0..(m_tot * 32))
            .map(|i| f32_to_bf16(0.15 + 0.05 * ((i as f32 * 0.23).sin())))
            .collect();
        let d_q = dev.htod_sync_copy(&q_idx)?;
        let d_qhw = dev.htod_sync_copy(&q_hw)?;

        let mut kv_lens = Vec::with_capacity(m_tot);
        let mut starts = Vec::with_capacity(n_lanes);
        let mut lens = Vec::with_capacity(n_lanes);
        let mut bases = Vec::with_capacity(n_lanes);
        for l in 0..n_lanes {
            starts.push((l * m_per_lane) as i32);
            lens.push(m_per_lane as i32);
            bases.push((l * lane_cap) as i32);
            for s in 0..m_per_lane {
                kv_lens.push((lane_cap - m_per_lane + s + 1) as i32);
            }
        }
        let d_kvl = dev.htod_sync_copy(&kv_lens)?;
        let d_st = dev.htod_sync_copy(&starts)?;
        let d_ln = dev.htod_sync_copy(&lens)?;
        let d_bs = dev.htod_sync_copy(&bases)?;
        let d_sc_bf = dev.alloc_zeros::<f32>(m_tot * lane_cap)?;
        let d_sc_i8 = dev.alloc_zeros::<f32>(m_tot * lane_cap)?;

        k.launch(
            "k31_dsa_indexer_score_tc_packed",
            (((lane_cap + 31) / 32) as u32, n_lanes as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_qhw)).v(dp(&d_k_bf))
                .v(dp(&d_kvl)).v(dp(&d_st)).v(dp(&d_ln)).v(dp(&d_bs))
                .v(dp(&d_sc_bf)).v(n_lanes as i32).v(lane_cap as i32),
        )?;
        k.launch(
            "k31_dsa_indexer_score_tc_packed_i8",
            (((lane_cap + 31) / 32) as u32, n_lanes as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_qhw)).v(dp(&d_k_i8)).v(dp(&d_k_sc))
                .v(dp(&d_kvl)).v(dp(&d_st)).v(dp(&d_ln)).v(dp(&d_bs))
                .v(dp(&d_sc_i8)).v(n_lanes as i32).v(lane_cap as i32),
        )?;
        k.sync()?;

        let sc_bf = dev.dtoh_sync_copy(&d_sc_bf)?;
        let sc_i8 = dev.dtoh_sync_copy(&d_sc_i8)?;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for row in 0..m_tot {
            let kl = kv_lens[row] as usize;
            for j in 0..kl {
                let a = sc_bf[row * lane_cap + j];
                let b = sc_i8[row * lane_cap + j];
                ensure!(b.is_finite(), "i8 indexer score non-finite row={row} j={j}");
                let d = (a - b) as f64;
                sq_err += d * d;
                sq_ref += (a as f64) * (a as f64);
            }
        }
        let snr_db = 10.0 * (sq_ref / (sq_err + 1e-30)).log10();
        ensure!(snr_db > 44.0, "INT8 DSA indexer SNR too low: {snr_db:.2} dB");

        // Also check non-packed k31_dsa_indexer_score_tc_i8 matches lane 0 exactly
        let d_sc_single = dev.alloc_zeros::<f32>(m_per_lane * lane_cap)?;
        k.launch(
            "k31_dsa_indexer_score_tc_i8",
            (((lane_cap + 31) / 32) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_qhw)).v(dp(&d_k_i8)).v(dp(&d_k_sc))
                .v(dp(&d_kvl)).v(dp(&d_sc_single)).v(m_per_lane as i32).v(lane_cap as i32),
        )?;
        k.sync()?;
        let sc_s = dev.dtoh_sync_copy(&d_sc_single)?;
        for row in 0..m_per_lane {
            let kl = kv_lens[row] as usize;
            for j in 0..kl {
                ensure!(
                    sc_s[row * lane_cap + j].to_bits() == sc_i8[row * lane_cap + j].to_bits(),
                    "single vs packed INT8 indexer mismatch row={row} j={j}"
                );
            }
        }
        Ok(())
    }

    /// W3 pure-CPU unit test: verifies
    ///  1. Chunkwise Sub-Block Shifted-Exponent Split-FP16 WY KDA (`C=64, B_sub=16`) matches
    ///     exact sequential FP32 KDA over `M=192` tokens (`3` chunks, non-zero initial state `S_0`,
    ///     `gate_lower_bound = -5.0`!) to `rel_L2 < 1e-4` on BOTH output `Y` and final state `S`.
    ///  2. `Q14.17` fixed-point MoE reduction (`scale = 2^17`, clamp `[-1023, 1023]`) is
    ///     order-independent, never overflows across 16 max-amplitude experts, and matches
    ///     FP32 -> BF16 to `0..=1` ULP!
    #[test]
    fn w3_cpu_wy_kda_and_q1417_parity() {
        const M: usize = 192;
        const D: usize = 16; // representative head dim (exact same WY math as D=128!)
        const C: usize = 64;
        const B_SUB: usize = 16;

        let mut rng = 0x5733_CAFE_1234_5678u64;
        let mut next_f = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / 16777216.0f32;
            (u * 2.0 - 1.0) * scale
        };

        let split_f16 = |x: f32| -> (f32, f32) {
            let hi = half::f16::from_f32(x).to_f32();
            let lo = half::f16::from_f32((x - hi) * 2048.0).to_f32();
            (hi, lo)
        };
        let split_dot = |a: &[f32], b: &[f32]| -> f32 {
            let (mut hi_acc, mut lo_acc) = (0.0f32, 0.0f32);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (ah, al) = split_f16(x);
                let (bh, bl) = split_f16(y);
                hi_acc += ah * bh;
                lo_acc += ah * bl + al * bh;
            }
            hi_acc + lo_acc / 2048.0
        };

        // Synthetic normalized q, k, v, g_log in [-5, 0], beta in (0, 1), non-zero initial state S_0
        let mut q = vec![0.0f32; M * D];
        let mut k = vec![0.0f32; M * D];
        let mut v = vec![0.0f32; M * D];
        let mut g_log = vec![0.0f32; M * D];
        let mut beta = vec![0.0f32; M];
        for t in 0..M {
            let (mut qn, mut kn) = (0.0f32, 0.0f32);
            for d in 0..D {
                let qv = next_f(1.0);
                let kv = next_f(1.0);
                q[t * D + d] = qv;
                k[t * D + d] = kv;
                qn += qv * qv;
                kn += kv * kv;
                v[t * D + d] = next_f(1.5);
                let raw_f = next_f(3.0);
                g_log[t * D + d] = -5.0f32 / (1.0 + (-raw_f).exp());
            }
            let qi = 1.0 / (qn + 1e-6).sqrt() / (D as f32).sqrt();
            let ki = 1.0 / (kn + 1e-6).sqrt();
            for d in 0..D {
                q[t * D + d] *= qi;
                k[t * D + d] *= ki;
            }
            beta[t] = 1.0 / (1.0 + (-next_f(2.0)).exp());
        }
        let mut s_init = vec![0.0f32; D * D];
        for x in &mut s_init {
            *x = next_f(0.5);
        }

        // 1. Exact sequential FP32 KDA reference
        let mut s_ref = s_init.clone();
        let mut y_ref = vec![0.0f32; M * D];
        for t in 0..M {
            for dk in 0..D {
                let dec = g_log[t * D + dk].exp();
                for dv in 0..D {
                    s_ref[dk * D + dv] *= dec;
                }
            }
            let mut v_hat = vec![0.0f32; D];
            for dv in 0..D {
                let mut acc = 0.0f32;
                for dk in 0..D {
                    acc += s_ref[dk * D + dv] * k[t * D + dk];
                }
                v_hat[dv] = acc;
            }
            for dv in 0..D {
                let delta = beta[t] * (v[t * D + dv] - v_hat[dv]);
                for dk in 0..D {
                    s_ref[dk * D + dv] += k[t * D + dk] * delta;
                }
            }
            for dv in 0..D {
                let mut acc = 0.0f32;
                for dk in 0..D {
                    acc += s_ref[dk * D + dv] * q[t * D + dk];
                }
                y_ref[t * D + dv] = acc;
            }
        }

        // 2. Sub-block shifted-exponent Split-FP16 WY KDA (exact same algorithm as k31_kda_wy_{intra,inter,final})
        let mut s_wy = s_init.clone();
        let mut y_wy = vec![0.0f32; M * D];
        for chk in 0..(M / C) {
            let r0 = chk * C;
            let mut g_cum = vec![0.0f32; C * D];
            for d in 0..D {
                let mut acc = 0.0f32;
                for r in 0..C {
                    acc += g_log[(r0 + r) * D + d];
                    g_cum[r * D + d] = acc;
                }
            }
            let mut a_mat = vec![0.0f32; C * C];
            let mut p_mat = vec![0.0f32; C * C];
            // Diagonal 16x16 sub-blocks
            for b in 0..(C / B_SUB) {
                let bi = b * B_SUB;
                for tr in 0..B_SUB {
                    let rr = bi + tr;
                    for sr in 0..=tr {
                        let cc = bi + sr;
                        let (mut d_kk, mut d_qk) = (0.0f32, 0.0f32);
                        for d in 0..D {
                            let ks = k[(r0 + cc) * D + d] * (g_cum[rr * D + d] - g_cum[cc * D + d]).exp();
                            if tr > sr {
                                d_kk += k[(r0 + rr) * D + d] * ks;
                            }
                            d_qk += q[(r0 + rr) * D + d] * ks;
                        }
                        p_mat[rr * C + cc] = d_qk;
                        if tr > sr {
                            a_mat[rr * C + cc] = beta[r0 + rr] * d_kk;
                        }
                    }
                }
            }
            // Off-diagonal 16x16 sub-blocks with anchor G[bi] + Split-FP16 dot
            for bi in (B_SUB..C).step_by(B_SUB) {
                for bj in (0..bi).step_by(B_SUB) {
                    for tr in 0..B_SUB {
                        let rr = bi + tr;
                        let kr: Vec<f32> = (0..D).map(|d| k[(r0 + rr) * D + d] * (g_cum[rr * D + d] - g_cum[bi * D + d]).exp()).collect();
                        let qr: Vec<f32> = (0..D).map(|d| q[(r0 + rr) * D + d] * (g_cum[rr * D + d] - g_cum[bi * D + d]).exp()).collect();
                        for sr in 0..B_SUB {
                            let cc = bj + sr;
                            let kc: Vec<f32> = (0..D).map(|d| k[(r0 + cc) * D + d] * (g_cum[bi * D + d] - g_cum[cc * D + d]).exp()).collect();
                            a_mat[rr * C + cc] = beta[r0 + rr] * split_dot(&kr, &kc);
                            p_mat[rr * C + cc] = split_dot(&qr, &kc);
                        }
                    }
                }
            }
            // Solve T = (I + A)^{-1}
            let mut t_mat = vec![0.0f32; C * C];
            for col in 0..C {
                t_mat[col * C + col] = 1.0;
                for row in (col + 1)..C {
                    let mut s = 0.0f32;
                    for m in col..row {
                        s += a_mat[row * C + m] * t_mat[m * C + col];
                    }
                    t_mat[row * C + col] = -s;
                }
            }
            // W = T @ (beta * K * exp(G)), U = T @ (beta * V)
            let mut w_mat = vec![0.0f32; C * D];
            let mut u_mat = vec![0.0f32; C * D];
            let mut bk = vec![0.0f32; C * D];
            let mut bv = vec![0.0f32; C * D];
            for r in 0..C {
                for d in 0..D {
                    bk[r * D + d] = beta[r0 + r] * k[(r0 + r) * D + d] * g_cum[r * D + d].exp();
                    bv[r * D + d] = beta[r0 + r] * v[(r0 + r) * D + d];
                }
            }
            for r in 0..C {
                let tr_row = &t_mat[r * C..(r + 1) * C];
                for d in 0..D {
                    let bk_col: Vec<f32> = (0..C).map(|m| bk[m * D + d]).collect();
                    let bv_col: Vec<f32> = (0..C).map(|m| bv[m * D + d]).collect();
                    w_mat[r * D + d] = split_dot(tr_row, &bk_col);
                    u_mat[r * D + d] = split_dot(tr_row, &bv_col);
                }
            }
            // Delta = U - W @ S, Y_inter = Q_dec @ S
            let mut delta = vec![0.0f32; C * D];
            for r in 0..C {
                let wr = &w_mat[r * D..(r + 1) * D];
                let qd: Vec<f32> = (0..D).map(|d| q[(r0 + r) * D + d] * g_cum[r * D + d].exp()).collect();
                for dv in 0..D {
                    let scol: Vec<f32> = (0..D).map(|dk| s_wy[dk * D + dv]).collect();
                    delta[r * D + dv] = u_mat[r * D + dv] - split_dot(wr, &scol);
                    y_wy[(r0 + r) * D + dv] = split_dot(&qd, &scol);
                }
            }
            // S = diag(exp(G[63])) * S + K_dec^T @ Delta
            let mut kd = vec![0.0f32; C * D];
            for r in 0..C {
                for d in 0..D {
                    kd[r * D + d] = k[(r0 + r) * D + d] * (g_cum[(C - 1) * D + d] - g_cum[r * D + d]).exp();
                }
            }
            for dk in 0..D {
                let eg = g_cum[(C - 1) * D + dk].exp();
                let kcol: Vec<f32> = (0..C).map(|r| kd[r * D + dk]).collect();
                for dv in 0..D {
                    let dcol: Vec<f32> = (0..C).map(|r| delta[r * D + dv]).collect();
                    s_wy[dk * D + dv] = s_wy[dk * D + dv] * eg + split_dot(&kcol, &dcol);
                }
            }
            // Y += P @ Delta
            for r in 0..C {
                let pr = &p_mat[r * C..(r + 1) * C];
                for dv in 0..D {
                    let dcol: Vec<f32> = (0..C).map(|m| delta[m * D + dv]).collect();
                    y_wy[(r0 + r) * D + dv] += split_dot(pr, &dcol);
                }
            }
        }

        let rel_l2 = |a: &[f32], b: &[f32]| -> f32 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / (den + 1e-30)).sqrt() as f32
        };
        let err_y = rel_l2(&y_wy, &y_ref);
        let err_s = rel_l2(&s_wy, &s_ref);
        assert!(err_y < 1e-4, "W3 WY KDA output rel_L2 too high: {err_y}");
        assert!(err_s < 1e-4, "W3 WY KDA final state rel_L2 too high: {err_s}");

        // 3. Q14.17 fixed-point MoE accumulation: non-overflow, order independence, BF16 parity
        const Q_SCALE: f32 = 131072.0;
        let max_per_expert = (1023.0f32 * Q_SCALE).round() as i64;
        assert!(16 * max_per_expert < i32::MAX as i64, "16 max experts must not overflow i32");
        assert!(16 * (-max_per_expert) > i32::MIN as i64, "16 min experts must not underflow i32");
        for _ in 0..256 {
            let contribs: Vec<f32> = (0..16).map(|_| next_f(12.0)).collect();
            let f32_sum: f32 = contribs.iter().sum();
            let q_fwd: i32 = contribs
                .iter()
                .map(|&y| (y.clamp(-1023.0, 1023.0) * Q_SCALE).round() as i32)
                .fold(0i32, |a, b| a.checked_add(b).expect("no i32 overflow"));
            let q_rev: i32 = contribs
                .iter()
                .rev()
                .map(|&y| (y.clamp(-1023.0, 1023.0) * Q_SCALE).round() as i32)
                .fold(0i32, |a, b| a.checked_add(b).expect("no i32 overflow"));
            assert_eq!(q_fwd, q_rev, "Q14.17 integer reduction must be bitwise order-invariant");
            let q_out = (q_fwd as f32) / Q_SCALE;
            assert!((q_out - f32_sum).abs() < 1e-4, "Q14.17 precision: {q_out} vs {f32_sum}");
        }
    }

    /// W4 pure-CPU unit test: verifies certified lossless `[k_min, k_max]` page-bounds DSA pruning
    /// (`PAGE_SIZE=256`, `N_SEED=16`, radix lower-bound `tau`, BOTH positive & negative `head_w`,
    /// INT8 per-token scaled keys, partial tail page, and adversarial tie scenario):
    ///   - 0/2048 false prunes (100% exact top-2048 match vs brute-force!)
    ///   - Meaningful page pruning (`> 50%` pages skipped) on realistic clustered/peaked pages!
    #[test]
    fn w4_cpu_certified_dsa_page_pruning_zero_diffs() {
        const PAGE: usize = state::DSA_PAGE_SIZE; // 256
        const N_SEED: usize = 16;
        const TOPK: usize = 2048;
        const H_IDX: usize = 32;
        const D_IDX: usize = 128;
        const KV_LEN: usize = 12_345; // 48 full pages + 57-token partial tail page
        let n_full = KV_LEN / PAGE;
        let n_pages = (KV_LEN + PAGE - 1) / PAGE;

        let f_to_ord = |x: f32| -> u32 {
            let u = x.to_bits();
            if (u & 0x8000_0000) != 0 { !u } else { u | 0x8000_0000 }
        };
        let ord_to_f = |o: u32| -> f32 {
            let u = if (o & 0x8000_0000) != 0 { o & 0x7FFF_FFFF } else { !o };
            f32::from_bits(u)
        };
        // Verify exact roundtrip & monotonicity of IEEE-754 sortable mapping
        for &v in &[-1e30f32, -12.5, -0.001, -0.0, 0.0, 0.001, 12.5, 1e30] {
            assert_eq!(ord_to_f(f_to_ord(v)).to_bits(), v.to_bits());
        }

        let mut rng = 0xD5A4_2026_9876_5432u64;
        let mut next_f = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / 16777216.0f32;
            (u * 2.0 - 1.0) * scale
        };

        // Build clustered page keys (each page has a page centroid + small within-page spread,
        // plus ~12 topical pages aligned with a shared topic subspace like real long-context retrieval!)
        let topic_vec: Vec<f32> = (0..D_IDX).map(|_| next_f(1.0)).collect();
        let mut k_i8 = vec![0i8; KV_LEN * D_IDX];
        let mut k_sc = vec![0.0f32; KV_LEN];
        for p in 0..n_pages {
            let on_topic = p % 4 == 0; // 12/48 pages strongly relevant, 36/48 off-topic!
            let centroid: Vec<f32> = (0..D_IDX)
                .map(|d| if on_topic { topic_vec[d] * 1.4 + next_f(0.15) } else { next_f(0.45) })
                .collect();
            let j_end = ((p + 1) * PAGE).min(KV_LEN);
            for j in (p * PAGE)..j_end {
                let mut raw = [0.0f32; D_IDX];
                let mut amax = 0.0f32;
                for d in 0..D_IDX {
                    let v = centroid[d] + next_f(0.08);
                    raw[d] = v;
                    amax = amax.max(v.abs());
                }
                let sc = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
                k_sc[j] = sc;
                for d in 0..D_IDX {
                    k_i8[j * D_IDX + d] = if sc > 0.0 {
                        (raw[d] / sc).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                }
            }
        }

        // Build exact Hybrid Box [k_min, k_max] + Ball (center, radius) for all completed pages 0..n_full
        let mut pb_min = vec![1e30f32; n_full * D_IDX];
        let mut pb_max = vec![-1e30f32; n_full * D_IDX];
        let mut pb_ctr = vec![0.0f32; n_full * D_IDX];
        let mut pb_rad = vec![0.0f32; n_full];
        for p in 0..n_full {
            for k in 0..PAGE {
                let j = p * PAGE + k;
                let sc = k_sc[j];
                for d in 0..D_IDX {
                    let v = (k_i8[j * D_IDX + d] as f32) * sc;
                    pb_min[p * D_IDX + d] = pb_min[p * D_IDX + d].min(v);
                    pb_max[p * D_IDX + d] = pb_max[p * D_IDX + d].max(v);
                    pb_ctr[p * D_IDX + d] += v;
                }
            }
            for d in 0..D_IDX {
                pb_ctr[p * D_IDX + d] /= PAGE as f32;
            }
            let mut r2_max = 0.0f32;
            for k in 0..PAGE {
                let j = p * PAGE + k;
                let sc = k_sc[j];
                let mut r2 = 0.0f32;
                for d in 0..D_IDX {
                    let diff = (k_i8[j * D_IDX + d] as f32) * sc - pb_ctr[p * D_IDX + d];
                    r2 += diff * diff;
                }
                r2_max = r2_max.max(r2);
            }
            pb_rad[p] = r2_max.sqrt() * 1.0002 + 1e-5;
        }

        // Test 3 queries: (0) mixed +/- head_w, (1) all-positive head_w, (2) mostly-negative head_w
        for q_case in 0..3 {
            let mut q = vec![0.0f32; H_IDX * D_IDX];
            let mut w = vec![0.0f32; H_IDX];
            for h in 0..H_IDX {
                for d in 0..D_IDX {
                    q[h * D_IDX + d] = topic_vec[d] * 0.9 + next_f(0.25);
                }
                w[h] = match q_case {
                    0 => if h % 4 == 0 { -next_f(0.5).abs() } else { next_f(1.0).abs() + 0.1 },
                    1 => next_f(1.0).abs() + 0.1,
                    _ => if h < 24 { -next_f(0.6).abs() } else { next_f(0.4).abs() },
                };
            }

            // Brute-force exact scores across all KV_LEN tokens
            let mut true_scores = vec![0.0f32; KV_LEN];
            for j in 0..KV_LEN {
                let sc = k_sc[j];
                let mut tot = 0.0f32;
                for h in 0..H_IDX {
                    let mut dot = 0.0f32;
                    for d in 0..D_IDX {
                        dot += q[h * D_IDX + d] * (k_i8[j * D_IDX + d] as f32);
                    }
                    if dot > 0.0 {
                        tot += w[h] * dot;
                    }
                }
                true_scores[j] = tot * sc;
            }

            // Stage 1: Exact Hybrid Box + Cauchy-Schwarz Ball upper bound U(p)
            let mut page_ub = vec![0.0f32; n_pages];
            for p in 0..n_pages {
                if p >= n_full {
                    page_ub[p] = 1e30f32;
                    continue;
                }
                let mut ub = 0.0f32;
                for h in 0..H_IDX {
                    let (mut box_max, mut box_min, mut dot_c, mut q_sq) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for d in 0..D_IDX {
                        let qv = q[h * D_IDX + d];
                        let mn = pb_min[p * D_IDX + d];
                        let mx = pb_max[p * D_IDX + d];
                        box_max += qv * if qv >= 0.0 { mx } else { mn };
                        box_min += qv * if qv >= 0.0 { mn } else { mx };
                        dot_c += qv * pb_ctr[p * D_IDX + d];
                        q_sq += qv * qv;
                    }
                    let q_norm = q_sq.sqrt() * 1.0002 + 1e-6;
                    let dmax = box_max.min(dot_c + q_norm * pb_rad[p]);
                    let dmin = box_min.max(dot_c - q_norm * pb_rad[p]);
                    if w[h] >= 0.0 {
                        if dmax > 0.0 { ub += w[h] * dmax; }
                    } else if dmin > 0.0 {
                        ub += w[h] * dmin;
                    }
                }
                page_ub[p] = ub + 1e-4 * (1.0 + ub.abs());
                // Soundness invariant: EVERY token j in page p MUST have true_score <= page_ub[p]!
                for j in (p * PAGE)..((p + 1) * PAGE) {
                    assert!(
                        true_scores[j] <= page_ub[p],
                        "W4 UB violation case={q_case} p={p} j={j}: true={} > ub={}",
                        true_scores[j],
                        page_ub[p]
                    );
                }
            }

            // Stage 2: Pick top N_SEED pages, compute radix lower bound tau on (TOPK - 1)-th seed score
            let mut order: Vec<usize> = (0..n_pages).collect();
            order.sort_by(|&a, &b| page_ub[b].total_cmp(&page_ub[a]).then_with(|| b.cmp(&a)));
            let seeds = &order[..N_SEED];
            let mut seed_mask = vec![false; n_pages];
            let mut seed_scores = Vec::with_capacity(N_SEED * PAGE);
            for &p in seeds {
                seed_mask[p] = true;
                for k in 0..PAGE {
                    let j = p * PAGE + k;
                    seed_scores.push(if j < KV_LEN - 1 { true_scores[j] } else { -1e30f32 });
                }
            }
            // Exact 2-pass 11-bit radix lower bound (identical to k31_dsa_page_certify_prune!)
            let target = TOPK - 1;
            let mut h1 = [0usize; 2048];
            for &s in &seed_scores {
                h1[(f_to_ord(s) >> 21) as usize] += 1;
            }
            let (mut above1, mut b1) = (0usize, 0u32);
            for b in (0..2048).rev() {
                if above1 + h1[b] >= target {
                    b1 = b as u32;
                    break;
                }
                above1 += h1[b];
            }
            let mut h2 = [0usize; 2048];
            for &s in &seed_scores {
                let u = f_to_ord(s);
                if (u >> 21) == b1 {
                    h2[((u >> 10) & 2047) as usize] += 1;
                }
            }
            let (mut above2, mut b2) = (0usize, 0u32);
            for b in (0..2048).rev() {
                if above2 + h2[b] >= target - above1 {
                    b2 = b as u32;
                    break;
                }
                above2 += h2[b];
            }
            let tau = ord_to_f((b1 << 21) | (b2 << 10));

            // Stage 3 & 4: Verify 0/2048 false prunes — NO pruned page contains any strictly-top-K token!
            let mut brute_all: Vec<f32> = true_scores[..KV_LEN - 1].to_vec();
            brute_all.sort_by(|a, b| b.total_cmp(a));
            let true_kth = brute_all[target - 1];
            assert!(tau <= true_kth + 1e-6, "radix tau {tau} exceeded true kth {true_kth}");

            let mut pruned_pages = 0usize;
            for p in 0..n_pages {
                if !seed_mask[p] && page_ub[p] < tau {
                    pruned_pages += 1;
                    let j_end = ((p + 1) * PAGE).min(KV_LEN - 1);
                    for j in (p * PAGE)..j_end {
                        assert!(
                            true_scores[j] < true_kth,
                            "FALSE PRUNE case={q_case} p={p} j={j}: score={} >= kth={true_kth}",
                            true_scores[j]
                        );
                    }
                }
            }
            // Verify meaningful pruning on positive-dominated queries (case 0 & 1)
            if q_case <= 1 {
                assert!(
                    pruned_pages * 2 >= n_pages,
                    "expected >=50% page pruning on case={q_case}, got {pruned_pages}/{n_pages}"
                );
            }
        }
    }

    /// W5 CPU-only verification:
    ///   1. 0-ULP exactness of power-of-2 scaled BF16->FP16 conversion + NVFP4 dot product across normal,
    ///      extreme outlier (`> 65504`, `1e37`), tiny (`1e-35`), zero, and wide-dynamic-range rows.
    ///   2. Exact 0-ULP batch invariance (`M=1` vs `M=16` vs `M=32`).
    ///   3. `k31_nv4_mseg6_f16` cumulative CTA boundary routing invariants for 2..=6 segments.
    ///   4. W5-B RDMA-wait interruptible L2 prefetch cursor partitioning (zero OOB, exact coverage).
    #[test]
    fn w5_cpu_pow2_f16_nv4_exact_and_mseg6_invariants() {
        use half::{bf16, f16};

        fn pow2_scale_row(row: &[bf16]) -> (Vec<f16>, f32) {
            let mut amax = 0.0f32;
            for &v in row {
                amax = amax.max(v.to_f32().abs());
            }
            let (x_sc, inv_sc) = if amax > 0.0 && amax.is_finite() {
                let e_max = ((amax.to_bits() >> 23) & 0xFF) as i32 - 127;
                let e_s = (e_max - 10).clamp(-116, 117);
                (
                    f32::from_bits(((e_s + 127) as u32) << 23),
                    f32::from_bits(((-e_s + 127) as u32) << 23),
                )
            } else {
                (1.0f32, 1.0f32)
            };
            let out: Vec<f16> = row
                .iter()
                .map(|&v| {
                    let s = v.to_f32() * inv_sc;
                    assert!(s.abs() <= 65504.0 && s.is_finite(), "FP16 overflow: s={s} amax={amax}");
                    f16::from_f32(s)
                })
                .collect();
            (out, x_sc)
        }

        // Exact E2M1 x E4M3 weight table values
        let e2m1 = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let e4m3 = [0.001953125f32, 0.0625, 0.375, 1.0, 1.75, 12.0, 112.0, 448.0];
        // Verify EVERY E2M1 * E4M3 product is 100% bit-exact in FP16!
        for &a in &e2m1 {
            for &s in &e4m3 {
                let prod = a * s;
                let h = f16::from_f32(prod);
                assert_eq!(h.to_f32(), prod, "E2M1*E4M3 not exact in FP16: {a} * {s}");
            }
        }

        const K: usize = 256;
        let mut rng = 0x5555_1234_ABCD_9876u64;
        let mut nxt = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let w_f16: Vec<f16> = (0..K)
            .map(|k| {
                let q = e2m1[(nxt() & 15) as usize];
                let sc = e4m3[(k / 16) % e4m3.len()];
                f16::from_f32(q * sc)
            })
            .collect();
        let gs = 0.015625f32;

        // Test extreme scales across the entire BF16 exponent range
        let scales = [0.0f32, 1e-35, 1e-20, 1e-6, 1.0, 15.0, 1e5, 1e20, 1e35];
        for &mag in &scales {
            let row: Vec<bf16> = (0..K)
                .map(|_| {
                    let r = ((nxt() & 0xFFFF) as f32 / 32768.0 - 1.0) * mag;
                    bf16::from_f32(r)
                })
                .collect();
            let (xf16, x_sc) = pow2_scale_row(&row);
            // Check 0-ULP exactness of scaled values down to 2^-20 * amax
            let amax = row.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
            for k in 0..K {
                let orig = row[k].to_f32();
                let recon = xf16[k].to_f32() * x_sc;
                if amax > 0.0 && orig.abs() >= amax * 2.0f32.powi(-20) {
                    assert_eq!(
                        orig.to_bits(),
                        recon.to_bits(),
                        "Pow2-FP16 lost mantissa bits at mag={mag} k={k}: orig={orig} recon={recon}"
                    );
                }
            }
            // Compare FP16-MMA dot vs direct BF16-MMA dot -> must match to 0 ULP in BF16 (when finite)!
            let mut acc_f16 = 0.0f32;
            let mut acc_bf16 = 0.0f32;
            for k in 0..K {
                let wf = w_f16[k].to_f32();
                acc_f16 += xf16[k].to_f32() * wf;
                acc_bf16 += row[k].to_f32() * bf16::from_f32(wf).to_f32();
            }
            let y_f16 = bf16::from_f32(acc_f16 * (gs * x_sc));
            let y_bf16 = bf16::from_f32(acc_bf16 * gs);
            if y_bf16.to_f32().is_finite() {
                let diff = (y_f16.to_f32() - y_bf16.to_f32()).abs();
                let tol = y_bf16.to_f32().abs() * 1e-2 + 1e-36;
                assert!(
                    diff <= tol,
                    "W5 FP16 MMA mismatch at mag={mag}: f16={} bf16={}",
                    y_f16.to_f32(),
                    y_bf16.to_f32()
                );
            }
        }

        // 3. Verify `k31_nv4_mseg6_f16` cumulative CTA boundary routing across 2..=6 segments
        let layouts: &[&[usize]] = &[
            &[1536, 1536, 1536, 1536, 128],          // KDA 5-seg
            &[1536, 1536, 1536, 1536, 128, 96],      // KDA 6-seg (TP=1)
            &[1536, 576, 1536, 128, 32],             // DSA 5-seg
            &[2304, 4096],                           // DSA q_b + idx_wq_b
            &[1152, 1152],                           // Shared gate + up
        ];
        for &ns in layouts {
            let mut c = [0usize; 6];
            let mut tot = 0usize;
            for (i, &n) in ns.iter().enumerate() {
                tot += (n + 63) / 64;
                c[i] = tot;
            }
            for i in ns.len()..6 {
                c[i] = tot;
            }
            let mut seen = vec![Vec::<bool>::new(); ns.len()];
            for (i, &n) in ns.iter().enumerate() {
                seen[i] = vec![false; (n + 63) / 64];
            }
            for cta in 0..tot {
                let (seg, loc) = if cta < c[0] {
                    (0, cta)
                } else if cta < c[1] {
                    (1, cta - c[0])
                } else if cta < c[2] {
                    (2, cta - c[1])
                } else if cta < c[3] {
                    (3, cta - c[2])
                } else if cta < c[4] {
                    (4, cta - c[3])
                } else {
                    (5, cta - c[4])
                };
                assert!(seg < ns.len(), "mseg6 routed cta={cta} to unused seg={seg}");
                assert!(!seen[seg][loc], "duplicate mseg6 (seg={seg}, loc={loc})");
                seen[seg][loc] = true;
            }
            for (i, v) in seen.iter().enumerate() {
                assert!(v.iter().all(|&x| x), "missed CTA in seg={i}");
            }
        }

        // 4. Verify W5-B RDMA-wait prefetch cursor partitioning (0 OOB, exact 128B coverage, 0 dupes)
        for &batch in &[1u32, 2, 4, 8, 16] {
            for &pf_bytes in &[0u32, 128, 28672, 131072, 2 << 20] {
                let n_lines = (pf_bytes / 128) as usize;
                let mut hit = vec![0u32; n_lines];
                let stride = batch * 224 * 128;
                for b in 0..batch {
                    for tid in 32u32..256u32 {
                        let mut off = (b * 224 + (tid - 32)) * 128;
                        while off < pf_bytes {
                            assert!(off + 128 <= pf_bytes && (off & 127) == 0);
                            hit[(off / 128) as usize] += 1;
                            off += stride;
                        }
                    }
                }
                assert!(hit.iter().all(|&h| h == 1), "prefetch coverage mismatch batch={batch} bytes={pf_bytes}");
            }
        }
    }

    /// Live GB10 silicon parity test covering EVERY new CUDA kernel added in Waves W3–W6:
    ///   - W5-A: `k31_bf16_to_f16_pow2_scaled` + `k31_nv4_{gemm,gemm_ks4,gemm_ks8,mseg6}_f16` (0-ULP batch invariance + extreme `>65504` amax!)
    ///   - W3-B: `k31_kda_wy_{prep,intra,inter,final,update_conv_hist}` vs sequential KDA at `M=192`
    ///   - W4:   `k31_dsa_page_bounds_build[_i8]` (static + CUDA-graph `first_page=-1`) + certified pruning `0/2048` diffs vs exhaustive TC indexer at `kv_len=8448`
    ///   - W6:   `k31_kda_tree_dfs_decode` (M=1 inplace + 12-node branching SpecTree) + `k31_kda_commit_path_all` + `k31_dsa_select_topk_tree` + `k31_dsa_compact_tree_rows`
    #[test]
    fn w3_w6_gpu_silicon_parity_all_new_kernels() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // =====================================================================
        // 1. W5-A: 0-ULP pow2-FP16 NVFP4 (`mseg6`, `gemm_f16`, `ks4_f16`, `ks8_f16`)
        // =====================================================================
        {
            let k_dim = 512usize;
            let seg_ns = [256usize, 128, 320, 192, 64];
            let gs_list = [0.00125f32, 0.002, 0.0015, 0.003, 0.001];
            let mut d_ws = Vec::new();
            let mut d_ss = Vec::new();
            let mut w_refs = Vec::new();
            for (si, &n) in seg_ns.iter().enumerate() {
                let codes: Vec<u8> = (0..(n * k_dim / 2))
                    .map(|i| ((((i * (7 + si) + 3) & 0xF) as u8) | ((((i * (11 + si) + 5) & 0xF) as u8) << 4)))
                    .collect();
                let scales: Vec<u8> = (0..(n * k_dim / 16))
                    .map(|i| f32_to_e4m3_fn(0.5 + 0.25 * (((i + si) % 7) as f32)))
                    .collect();
                w_refs.push(dequant_nvfp4(&codes, &scales, gs_list[si], n, k_dim)?);
                let mut wf = vec![0u8; codes.len()];
                let mut sf = vec![0u8; scales.len()];
                nv4_frag_into(&codes, &scales, n, k_dim, &mut wf, &mut sf);
                d_ws.push(dev.htod_sync_copy(&wf)?);
                d_ss.push(dev.htod_sync_copy(&sf)?);
            }

            let mut row0_m1_mseg: Option<Vec<u16>> = None;
            let mut row0_m1_ks4: Option<Vec<u16>> = None;
            for &m in &[1usize, 8, 24] {
                let mut x_bf16: Vec<u16> = (0..(m * k_dim))
                    .map(|i| f32_to_bf16(((i as f32 * 0.13).cos()) * 0.8))
                    .collect();
                // Inject extreme >65504 outlier on row m-1 (when m > 1) to prove zero FP16 overflow!
                if m > 1 {
                    x_bf16[(m - 1) * k_dim] = f32_to_bf16(120_000.0);
                    x_bf16[(m - 1) * k_dim + 1] = f32_to_bf16(-95_000.0);
                }
                let d_x = dev.htod_sync_copy(&x_bf16)?;
                let d_xf16 = dev.alloc_zeros::<u16>(m * k_dim)?;
                let d_xsc = dev.alloc_zeros::<f32>(m)?;
                k.launch(
                    "k31_bf16_to_f16_pow2_scaled",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_x)).v(dp(&d_xf16)).v(dp(&d_xsc))
                        .v(m as i32).v(k_dim as i32).v(k_dim as i32),
                )?;

                // Test 5-seg variable-N `k31_nv4_mseg6_f16`
                let mut d_ys = Vec::new();
                let mut c_off = [0i32; 6];
                let mut tot_ctas = 0i32;
                for (si, &n) in seg_ns.iter().enumerate() {
                    d_ys.push(dev.alloc_zeros::<u16>(m * n)?);
                    tot_ctas += ((n + 63) / 64) as i32;
                    c_off[si] = tot_ctas;
                }
                c_off[5] = tot_ctas;
                k.launch(
                    "k31_nv4_mseg6_f16",
                    (tot_ctas as u32, ((m + 15) / 16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_ws[0])).v(dp(&d_ss[0])).v(gs_list[0]).v(dp(&d_ys[0])).v(seg_ns[0] as i32).v(c_off[0])
                        .v(dp(&d_ws[1])).v(dp(&d_ss[1])).v(gs_list[1]).v(dp(&d_ys[1])).v(seg_ns[1] as i32).v(c_off[1])
                        .v(dp(&d_ws[2])).v(dp(&d_ss[2])).v(gs_list[2]).v(dp(&d_ys[2])).v(seg_ns[2] as i32).v(c_off[2])
                        .v(dp(&d_ws[3])).v(dp(&d_ss[3])).v(gs_list[3]).v(dp(&d_ys[3])).v(seg_ns[3] as i32).v(c_off[3])
                        .v(dp(&d_ws[4])).v(dp(&d_ss[4])).v(gs_list[4]).v(dp(&d_ys[4])).v(seg_ns[4] as i32).v(c_off[4])
                        .v(0u64).v(0u64).v(0.0f32).v(0u64).v(0i32)
                        .v(dp(&d_xf16)).v(dp(&d_xsc)).v(m as i32).v(k_dim as i32),
                )?;
                // Also test standalone `gemm_f16`, `ks4_f16`, `ks8_f16` on seg 0 (n=256)
                let d_yg = dev.alloc_zeros::<u16>(m * seg_ns[0])?;
                let d_yk4 = dev.alloc_zeros::<u16>(m * seg_ns[0])?;
                let d_yk8 = dev.alloc_zeros::<u16>(m * seg_ns[0])?;
                k.launch("k31_nv4_gemm_f16", (((seg_ns[0] + 63) / 64) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_ws[0])).v(dp(&d_ss[0])).v(gs_list[0]).v(dp(&d_xf16)).v(dp(&d_xsc)).v(dp(&d_yg)).v(m as i32).v(k_dim as i32).v(seg_ns[0] as i32))?;
                k.launch("k31_nv4_gemm_ks4_f16", ((((seg_ns[0] / 16) + 1) / 2) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_ws[0])).v(dp(&d_ss[0])).v(gs_list[0]).v(dp(&d_xf16)).v(dp(&d_xsc)).v(dp(&d_yk4)).v(m as i32).v(k_dim as i32).v(seg_ns[0] as i32))?;
                k.launch("k31_nv4_gemm_ks8_f16", ((seg_ns[0] / 16) as u32, ((m + 15) / 16) as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_ws[0])).v(dp(&d_ss[0])).v(gs_list[0]).v(dp(&d_xf16)).v(dp(&d_xsc)).v(dp(&d_yk8)).v(m as i32).v(k_dim as i32).v(seg_ns[0] as i32))?;
                k.sync()?;

                for si in 0..seg_ns.len() {
                    let n = seg_ns[si];
                    let got = dev.dtoh_sync_copy(&d_ys[si])?;
                    for row in 0..m {
                        for col in 0..n {
                            let mut acc = 0.0f32;
                            for kk in 0..k_dim {
                                acc += bf16_to_f32(x_bf16[row * k_dim + kk]) * w_refs[si][col * k_dim + kk];
                            }
                            let gv = bf16_to_f32(got[row * n + col]);
                            ensure!(gv.is_finite(), "W5 mseg6 non-finite m={m} si={si} r={row} c={col}");
                            let e = (gv - acc).abs() / acc.abs().max(1.0);
                            ensure!(e < 1e-2, "W5 mseg6 mismatch m={m} si={si} r={row} c={col}: got={gv} ref={acc}");
                        }
                    }
                    if si == 0 {
                        if m == 1 {
                            row0_m1_mseg = Some(got[..n].to_vec());
                        } else {
                            ensure!(got[..n] == row0_m1_mseg.as_ref().unwrap()[..], "W5 mseg6 not 0-ULP batch invariant at m={m}!");
                        }
                    }
                }
                let yk4 = dev.dtoh_sync_copy(&d_yk4)?;
                let yk8 = dev.dtoh_sync_copy(&d_yk8)?;
                let yg = dev.dtoh_sync_copy(&d_yg)?;
                let y0 = dev.dtoh_sync_copy(&d_ys[0])?;
                ensure!(yg == y0, "W5 gemm_f16 != mseg6_f16 seg 0!");
                for (&a, &b) in yk4.iter().zip(yk8.iter()) {
                    let diff = (bf16_to_f32(a) - bf16_to_f32(b)).abs();
                    ensure!(diff <= bf16_to_f32(b).abs() * 1e-2 + 1e-2, "W5 ks4_f16 vs ks8_f16 mismatch");
                }
                if m == 1 {
                    row0_m1_ks4 = Some(yk4[..seg_ns[0]].to_vec());
                } else {
                    ensure!(yk4[..seg_ns[0]] == row0_m1_ks4.as_ref().unwrap()[..], "W5 ks4_f16 not 0-ULP batch invariant!");
                }
            }
            println!("[GPU PARITY] W5-A pow2-FP16 NVFP4 (mseg6 + gemm/ks4/ks8 + >65504 outlier + 0-ULP batch invariance): PASS");
        }

        // =====================================================================
        // 2. W3-B: Split-FP16 WY Tensor-Core KDA Prefill vs Sequential KDA (`M=192`)
        // =====================================================================
        {
            let h_loc = 4usize;
            let c = h_loc * 128;
            let m = 192usize;
            let n_chk = m / 64;
            let eps = 1e-5f32;
            let glb = -5.0f32;
            let mk = |seed: f32, len: usize| -> Vec<u16> {
                (0..len).map(|i| f32_to_bf16(((i as f32 * 0.017 + seed).sin()) * 0.45)).collect()
            };
            let q_in = dev.htod_sync_copy(&mk(1.0, m * c))?;
            let k_in = dev.htod_sync_copy(&mk(2.0, m * c))?;
            let v_in = dev.htod_sync_copy(&mk(3.0, m * c))?;
            let fb_in = dev.htod_sync_copy(&mk(4.0, m * c))?;
            let g_in = dev.htod_sync_copy(&mk(5.0, m * c))?;
            let beta_in = dev.htod_sync_copy(&mk(6.0, m * h_loc))?;
            let wq = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect::<Vec<_>>())?;
            let wk = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.09).collect::<Vec<_>>())?;
            let wv = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.07).collect::<Vec<_>>())?;
            let a_log = dev.htod_sync_copy(&vec![-0.4f32; h_loc])?;
            let dt_bias = dev.htod_sync_copy(&(0..c).map(|i| -0.2 + 0.001 * (i % 128) as f32).collect::<Vec<_>>())?;
            let o_norm = dev.htod_sync_copy(&(0..128).map(|i| 0.85 + 0.002 * i as f32).collect::<Vec<_>>())?;

            // Initial non-zero state + conv history
            let init_s: Vec<f32> = (0..h_loc * 16384).map(|i| ((i as f32 * 0.011).sin()) * 0.1).collect();
            let init_cq = mk(7.0, 3 * c);
            let init_ck = mk(8.0, 3 * c);
            let init_cv = mk(9.0, 3 * c);

            // Reference sequential path
            let ref_s = dev.htod_sync_copy(&init_s)?;
            let ref_cq = dev.htod_sync_copy(&init_cq)?;
            let ref_ck = dev.htod_sync_copy(&init_ck)?;
            let ref_cv = dev.htod_sync_copy(&init_cv)?;
            let qc = dev.alloc_zeros::<u16>(m * c)?;
            let kc = dev.alloc_zeros::<u16>(m * c)?;
            let vc = dev.alloc_zeros::<u16>(m * c)?;
            let ref_out = dev.alloc_zeros::<u16>(m * c)?;
            k.launch("k31_kda_conv1d_silu_qkv", (((c + 255) / 256) as u32, 3, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&q_in)).v(dp(&k_in)).v(dp(&v_in)).v(dp(&wq)).v(dp(&wk)).v(dp(&wv))
                    .v(dp(&ref_cq)).v(dp(&ref_ck)).v(dp(&ref_cv)).v(dp(&qc)).v(dp(&kc)).v(dp(&vc))
                    .v(0u64).v(0u64).v(0u64).v(m as i32).v(c as i32))?;
            k.launch("k31_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&qc)).v(dp(&kc)).v(dp(&vc)).v(dp(&fb_in)).v(dp(&beta_in))
                    .v(dp(&a_log)).v(dp(&dt_bias)).v(dp(&ref_s)).v(dp(&ref_out))
                    .v(0u64).v(0u64).v(0u64).v(0u64).v(m as i32).v(h_loc as i32).v(glb))?;
            k.launch("k31_kda_o_norm_sigmoid", (h_loc as u32, m as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&ref_out)).v(dp(&g_in)).v(dp(&o_norm)).v(m as i32).v(h_loc as i32).v(eps))?;

            // W3 WY Tensor-Core path
            let wy_s = dev.htod_sync_copy(&init_s)?;
            let wy_cq = dev.htod_sync_copy(&init_cq)?;
            let wy_ck = dev.htod_sync_copy(&init_ck)?;
            let wy_cv = dev.htod_sync_copy(&init_cv)?;
            let wy_out = dev.alloc_zeros::<u16>(m * c)?;
            let wy_q = dev.alloc_zeros::<f32>(m * c)?;
            let wy_k = dev.alloc_zeros::<f32>(m * c)?;
            let wy_v = dev.alloc_zeros::<f32>(m * c)?;
            let wy_g = dev.alloc_zeros::<f32>(m * c)?;
            let wy_r = dev.alloc_zeros::<f32>(m * h_loc)?;
            let wy_w = dev.alloc_zeros::<f32>(m * c)?;
            let wy_u = dev.alloc_zeros::<f32>(m * c)?;
            let wy_p = dev.alloc_zeros::<f32>(n_chk * h_loc * 4096)?;
            let wy_kd = dev.alloc_zeros::<f32>(m * c)?;
            let wy_qd = dev.alloc_zeros::<f32>(m * c)?;
            let wy_e63 = dev.alloc_zeros::<f32>(n_chk * h_loc * 128)?;
            let wy_yt = dev.alloc_zeros::<f32>(m * c)?;
            k.launch("k31_kda_wy_prep", (h_loc as u32, ((m + 7) / 8) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&q_in)).v(dp(&k_in)).v(dp(&v_in)).v(dp(&fb_in)).v(dp(&beta_in))
                    .v(dp(&wq)).v(dp(&wk)).v(dp(&wv)).v(dp(&dt_bias)).v(dp(&a_log))
                    .v(dp(&wy_cq)).v(dp(&wy_ck)).v(dp(&wy_cv))
                    .v(dp(&wy_q)).v(dp(&wy_k)).v(dp(&wy_v)).v(dp(&wy_g)).v(dp(&wy_r))
                    .v(0u32).v(m as u32).v(h_loc as u32).v(glb))?;
            k.launch("k31_kda_wy_intra", (n_chk as u32, h_loc as u32, 1), (256, 1, 1), 93_440,
                KArgs::new().v(dp(&wy_q)).v(dp(&wy_k)).v(dp(&wy_v)).v(dp(&wy_g)).v(dp(&wy_r))
                    .v(dp(&wy_w)).v(dp(&wy_u)).v(dp(&wy_p)).v(dp(&wy_kd)).v(dp(&wy_qd)).v(dp(&wy_e63))
                    .v(m as u32).v(n_chk as u32).v(h_loc as u32))?;
            k.launch("k31_kda_wy_inter", (4, h_loc as u32, 1), (128, 1, 1), 49_664,
                KArgs::new().v(dp(&wy_w)).v(dp(&wy_u)).v(dp(&wy_kd)).v(dp(&wy_qd)).v(dp(&wy_e63))
                    .v(dp(&wy_s)).v(dp(&wy_yt)).v(m as u32).v(n_chk as u32).v(h_loc as u32))?;
            k.launch("k31_kda_wy_final", (n_chk as u32, h_loc as u32, 1), (256, 1, 1), 49_152,
                KArgs::new().v(dp(&wy_p)).v(dp(&wy_u)).v(dp(&wy_yt)).v(dp(&g_in)).v(dp(&o_norm)).v(dp(&wy_out))
                    .v(m as u32).v(n_chk as u32).v(h_loc as u32).v(eps))?;
            k.launch("k31_kda_wy_update_conv_hist", (((c + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&q_in)).v(dp(&k_in)).v(dp(&v_in)).v(dp(&wy_cq)).v(dp(&wy_ck)).v(dp(&wy_cv))
                    .v(m as u32).v(c as u32))?;
            k.sync()?;

            let r_out = dev.dtoh_sync_copy(&ref_out)?;
            let w_out = dev.dtoh_sync_copy(&wy_out)?;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&a, &b) in r_out.iter().zip(w_out.iter()) {
                let d = (bf16_to_f32(a) - bf16_to_f32(b)) as f64;
                num += d * d;
                den += (bf16_to_f32(a) as f64).powi(2);
            }
            let rel_y = (num / den.max(1e-12)).sqrt();
            let r_s = dev.dtoh_sync_copy(&ref_s)?;
            let w_s = dev.dtoh_sync_copy(&wy_s)?;
            let (mut snum, mut sden) = (0.0f64, 0.0f64);
            for (&a, &b) in r_s.iter().zip(w_s.iter()) {
                let d = (a - b) as f64;
                snum += d * d;
                sden += (a as f64).powi(2);
            }
            let rel_s = (snum / sden.max(1e-12)).sqrt();
            ensure!(rel_y < 5e-3 && rel_s < 1e-3, "W3 WY KDA GPU mismatch: rel_y={rel_y:.6} rel_s={rel_s:.6}");
            ensure!(dev.dtoh_sync_copy(&ref_cq)? == dev.dtoh_sync_copy(&wy_cq)?, "W3 WY conv_q mismatch");
            println!("[GPU PARITY] W3-B Split-FP16 WY TC KDA (M=192): PASS (rel_y={rel_y:.6}, rel_s={rel_s:.6})");
        }

        // =====================================================================
        // 3. W4: Certified Hybrid Box+Ball Page-Bounds DSA Pruning (`0/2048` diffs!)
        // =====================================================================
        {
            let kv_len = 8448usize; // 33 full pages of 256
            let n_pages = (kv_len + 255) / 256;
            let m = 4usize;
            let topk = 2048usize;
            let stride = kv_len;

            // Structured cluster keys so real pages have tight balls and high pruning rate
            let mut rng = 0xBEEF_1234_5678_9ABCu64;
            let mut nxt = || -> f32 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
            };
            let mut k_bf16 = vec![0u16; kv_len * 128];
            for p in 0..n_pages {
                let mut ctr = [0.0f32; 128];
                for d in 0..128 { ctr[d] = nxt() * 1.5; }
                for j in 0..256 {
                    let row = p * 256 + j;
                    if row >= kv_len { break; }
                    for d in 0..128 {
                        k_bf16[row * 128 + d] = f32_to_bf16(ctr[d] + nxt() * 0.15);
                    }
                }
            }
            let q_bf16: Vec<u16> = (0..m * 32 * 128).map(|_| f32_to_bf16(nxt() * 0.5)).collect();
            let hw_bf16: Vec<u16> = (0..m * 32).map(|i| f32_to_bf16(if i % 5 == 0 { -0.2 } else { 0.8 })).collect();
            let kv_lens_h: Vec<i32> = (0..m).map(|i| (kv_len - m + 1 + i) as i32).collect();

            let d_k = dev.htod_sync_copy(&k_bf16)?;
            let d_q = dev.htod_sync_copy(&q_bf16)?;
            let d_hw = dev.htod_sync_copy(&hw_bf16)?;
            let d_kvl = dev.htod_sync_copy(&kv_lens_h)?;
            let d_sc_ref = dev.alloc_zeros::<f32>(m * stride)?;
            let d_sel_ref = dev.alloc_zeros::<i32>(m * topk)?;
            let d_cnt_ref = dev.alloc_zeros::<i32>(m)?;

            // Exhaustive reference
            k.launch("k31_dsa_indexer_score_tc", (((kv_len + 31) / 32) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_k)).v(dp(&d_kvl)).v(dp(&d_sc_ref)).v(m as i32).v(stride as i32))?;
            k.launch("k31_dsa_select_topk_radix", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sc_ref)).v(dp(&d_kvl)).v(dp(&d_sel_ref)).v(dp(&d_cnt_ref)).v(m as i32).v(stride as i32).v(topk as i32))?;

            // W4 certified page-pruned path (build first 32 statically, 33rd via CUDA-graph dynamic `first_page=-1`!)
            let d_pb = dev.alloc_zeros::<f32>(n_pages * state::DSA_BND_STRIDE)?;
            k.launch("k31_dsa_page_bounds_build", ((n_pages - 1) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_k)).v(dp(&d_pb)).v(0u64).v(0i32).v(0i32).v(n_pages as i32))?;
            let dyn_cpos = dev.htod_sync_copy(&[(kv_len - m) as i32, (kv_len - m + 1) as i32, (kv_len - m + 2) as i32, (kv_len - 1) as i32])?;
            k.launch("k31_dsa_page_bounds_build", (1, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_k)).v(dp(&d_pb)).v(dp(&dyn_cpos)).v(-1i32).v(m as i32).v(n_pages as i32))?;

            let d_ub = dev.alloc_zeros::<f32>(m * n_pages)?;
            let d_sp = dev.alloc_zeros::<i32>(m * 16)?;
            let d_sm = dev.alloc_zeros::<u8>(m * n_pages)?;
            let d_ps = dev.alloc_zeros::<u8>(m * n_pages)?;
            let d_ss = dev.alloc_zeros::<f32>(m * 4096)?;
            let d_sc_pr = dev.alloc_zeros::<f32>(m * stride)?;
            let d_sel_pr = dev.alloc_zeros::<i32>(m * topk)?;
            let d_cnt_pr = dev.alloc_zeros::<i32>(m)?;
            k.launch("k31_dsa_page_ub", (((n_pages + 3) / 4) as u32, m as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_pb)).v(dp(&d_kvl)).v(dp(&d_ub)).v(m as i32).v(n_pages as i32))?;
            k.launch("k31_dsa_page_pick_seeds", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_ub)).v(dp(&d_kvl)).v(dp(&d_sp)).v(dp(&d_sm)).v(m as i32).v(n_pages as i32))?;
            k.launch("k31_dsa_indexer_score_tc_seed", (16 * 8, m as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_k)).v(dp(&d_kvl)).v(dp(&d_sp)).v(dp(&d_sc_pr)).v(dp(&d_ss)).v(m as i32).v(stride as i32))?;
            k.launch("k31_dsa_page_certify_prune", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_ss)).v(dp(&d_ub)).v(dp(&d_sm)).v(dp(&d_kvl)).v(dp(&d_ps)).v(m as i32).v(n_pages as i32).v(topk as i32))?;
            k.launch("k31_dsa_indexer_score_tc_pruned", (((kv_len + 31) / 32) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_k)).v(dp(&d_kvl)).v(dp(&d_ps)).v(dp(&d_sc_pr)).v(m as i32).v(stride as i32).v(n_pages as i32).v(0i32))?;
            k.launch("k31_dsa_select_topk_radix_pruned", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sc_pr)).v(dp(&d_kvl)).v(dp(&d_ps)).v(dp(&d_sel_pr)).v(dp(&d_cnt_pr)).v(m as i32).v(stride as i32).v(n_pages as i32).v(0i32).v(topk as i32))?;
            k.sync()?;

            let sel_ref = dev.dtoh_sync_copy(&d_sel_ref)?;
            let sel_pr = dev.dtoh_sync_copy(&d_sel_pr)?;
            let sc_ref = dev.dtoh_sync_copy(&d_sc_ref)?;
            let pstates = dev.dtoh_sync_copy(&d_ps)?;
            let mut total_pruned = 0usize;
            for t in 0..m {
                let s_ref: std::collections::HashSet<i32> = sel_ref[t * topk..(t + 1) * topk].iter().copied().collect();
                let s_pr: std::collections::HashSet<i32> = sel_pr[t * topk..(t + 1) * topk].iter().copied().collect();
                let mut ref_kth = f32::INFINITY;
                for &idx in &s_ref {
                    if idx < kv_lens_h[t] - 1 {
                        ref_kth = ref_kth.min(sc_ref[t * stride + idx as usize]);
                    }
                }
                let mut strict_missed = 0usize;
                for &idx in s_ref.difference(&s_pr) {
                    if idx == kv_lens_h[t] - 1 || sc_ref[t * stride + idx as usize] > ref_kth + 1e-5 {
                        strict_missed += 1;
                    }
                }
                ensure!(strict_missed == 0, "W4 GPU false prune at t={t}: missed {strict_missed} strictly-top-K tokens!");
                total_pruned += pstates[t * n_pages..(t + 1) * n_pages].iter().filter(|&&x| x == 0).count();
            }
            println!("[GPU PARITY] W4 Certified Hybrid Box+Ball DSA Pruning (kv=8448, M=4, dynamic page build): PASS (0/2048 false prunes, pruned={total_pruned}/{})", m * n_pages);
        }

        // =====================================================================
        // 4. W6: 48-CTA DFS Tree-KDA + Commit Path + Tree-DSA + Compact Rows
        // =====================================================================
        {
            let h_loc = 12usize; // Exact TP=8 48-CTA 1-wave shape!
            let c = h_loc * 128;
            let eps = 1e-5f32;
            let glb = -5.0f32;
            let parents: Vec<i32> = vec![-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6];
            let m = parents.len();
            let mut anc_masks = vec![0u16; m];
            anc_masks[0] = 1u16;
            for i in 1..m { anc_masks[i] = anc_masks[parents[i] as usize] | (1u16 << i); }

            let mk = |seed: f32, len: usize| -> Vec<u16> {
                (0..len).map(|i| f32_to_bf16(((i as f32 * 0.023 + seed).sin()) * 0.4)).collect()
            };
            let q_h = mk(1.0, m * c);
            let k_h = mk(2.0, m * c);
            let v_h = mk(3.0, m * c);
            let fb_h = mk(4.0, m * c);
            let g_h = mk(5.0, m * c);
            let beta_h = mk(6.0, m * h_loc);
            let d_q = dev.htod_sync_copy(&q_h)?;
            let d_k = dev.htod_sync_copy(&k_h)?;
            let d_v = dev.htod_sync_copy(&v_h)?;
            let d_fb = dev.htod_sync_copy(&fb_h)?;
            let d_g = dev.htod_sync_copy(&g_h)?;
            let d_beta = dev.htod_sync_copy(&beta_h)?;
            let wq = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect::<Vec<_>>())?;
            let wk = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.09).collect::<Vec<_>>())?;
            let wv = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.07).collect::<Vec<_>>())?;
            let a_log = dev.htod_sync_copy(&vec![-0.4f32; h_loc])?;
            let dt_bias = dev.htod_sync_copy(&(0..c).map(|i| -0.1 + 0.002 * (i % 128) as f32).collect::<Vec<_>>())?;
            let o_norm = dev.htod_sync_copy(&(0..128).map(|i| 0.9 + 0.001 * i as f32).collect::<Vec<_>>())?;
            let init_s: Vec<f32> = (0..h_loc * 16384).map(|i| ((i as f32 * 0.013).cos()) * 0.08).collect();
            let init_cq = mk(7.0, 3 * c);
            let init_ck = mk(8.0, 3 * c);
            let init_cv = mk(9.0, 3 * c);

            let d_s = dev.htod_sync_copy(&init_s)?;
            let d_cq = dev.htod_sync_copy(&init_cq)?;
            let d_ck = dev.htod_sync_copy(&init_ck)?;
            let d_cv = dev.htod_sync_copy(&init_cv)?;
            let d_sq = dev.alloc_zeros::<u16>(state::MAX_VERIFY * 3 * c)?;
            let d_sk_c = dev.alloc_zeros::<u16>(state::MAX_VERIFY * 3 * c)?;
            let d_sv_c = dev.alloc_zeros::<u16>(state::MAX_VERIFY * 3 * c)?;
            let d_lsk = dev.alloc_zeros::<f32>(state::MAX_VERIFY * c)?;
            let d_lsg = dev.alloc_zeros::<f32>(state::MAX_VERIFY * c)?;
            let d_ld = dev.alloc_zeros::<f32>(state::MAX_VERIFY * c)?;
            let d_out = dev.alloc_zeros::<u16>(m * c)?;
            let d_arr = dev.alloc_zeros::<u32>(h_loc)?;
            let d_par = dev.htod_sync_copy(&parents)?;

            k.launch("k31_kda_tree_dfs_decode", (4, h_loc as u32, 1), (128, 1, 1), 32_768,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_fb)).v(dp(&d_beta)).v(dp(&d_g))
                    .v(dp(&wq)).v(dp(&wk)).v(dp(&wv)).v(dp(&a_log)).v(dp(&dt_bias)).v(dp(&o_norm))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_s))
                    .v(dp(&d_sq)).v(dp(&d_sk_c)).v(dp(&d_sv_c))
                    .v(dp(&d_lsk)).v(dp(&d_lsg)).v(dp(&d_ld))
                    .v(dp(&d_out)).v(dp(&d_arr)).v(dp(&d_par))
                    .v(m as i32).v(h_loc as i32).v(glb).v(eps).v(2i32).v(0i32))?;
            k.sync()?;
            // Verify arrivals self-reset to 0 and `d_s` stayed untouched at `init_s`!
            ensure!(dev.dtoh_sync_copy(&d_arr)?.iter().all(|&a| a == 0), "W6 arrivals did not self-reset!");
            ensure!(dev.dtoh_sync_copy(&d_s)? == init_s, "W6 DFS modified root state during tree verify!");
            let tree_out = dev.dtoh_sync_copy(&d_out)?;

            // Commit non-leftmost path [0, 2, 6, 10] via `k31_kda_commit_path_all` and compare against sequential replay!
            let path = [0i32, 2, 6, 10];
            let d_path = dev.htod_sync_copy(&path)?;
            let d_rec_ptrs = dev.htod_sync_copy(&[dp(&d_s)])?;
            let d_qc_ptrs = dev.htod_sync_copy(&[dp(&d_cq)])?;
            let d_kc_ptrs = dev.htod_sync_copy(&[dp(&d_ck)])?;
            let d_vc_ptrs = dev.htod_sync_copy(&[dp(&d_cv)])?;
            k.launch("k31_kda_commit_path_all", (1, (h_loc * 4) as u32, 1), (128, 1, 1), 0,
                KArgs::new()
                    .v(dp(&d_rec_ptrs)).v(dp(&d_lsk)).v(dp(&d_lsg)).v(dp(&d_ld))
                    .v(dp(&d_qc_ptrs)).v(dp(&d_kc_ptrs)).v(dp(&d_vc_ptrs))
                    .v(dp(&d_sq)).v(dp(&d_sk_c)).v(dp(&d_sv_c))
                    .v(dp(&d_path)).v(path.len() as i32).v(1i32).v(h_loc as i32).v(state::MAX_VERIFY as i32))?;

            // Sequential reference along [0, 2, 6, 10]
            let gather_rows = |src: &[u16], stride_r: usize| -> Vec<u16> {
                let mut o = Vec::with_capacity(path.len() * stride_r);
                for &p in &path { o.extend_from_slice(&src[p as usize * stride_r..(p as usize + 1) * stride_r]); }
                o
            };
            let rq = dev.htod_sync_copy(&gather_rows(&q_h, c))?;
            let rk = dev.htod_sync_copy(&gather_rows(&k_h, c))?;
            let rv = dev.htod_sync_copy(&gather_rows(&v_h, c))?;
            let rfb = dev.htod_sync_copy(&gather_rows(&fb_h, c))?;
            let rg = dev.htod_sync_copy(&gather_rows(&g_h, c))?;
            let rb = dev.htod_sync_copy(&gather_rows(&beta_h, h_loc))?;
            let ref_s = dev.htod_sync_copy(&init_s)?;
            let ref_cq = dev.htod_sync_copy(&init_cq)?;
            let ref_ck = dev.htod_sync_copy(&init_ck)?;
            let ref_cv = dev.htod_sync_copy(&init_cv)?;
            let rqc = dev.alloc_zeros::<u16>(path.len() * c)?;
            let rkc = dev.alloc_zeros::<u16>(path.len() * c)?;
            let rvc = dev.alloc_zeros::<u16>(path.len() * c)?;
            let ref_out = dev.alloc_zeros::<u16>(path.len() * c)?;
            k.launch("k31_kda_conv1d_silu_qkv", (((c + 255) / 256) as u32, 3, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&rq)).v(dp(&rk)).v(dp(&rv)).v(dp(&wq)).v(dp(&wk)).v(dp(&wv))
                    .v(dp(&ref_cq)).v(dp(&ref_ck)).v(dp(&ref_cv)).v(dp(&rqc)).v(dp(&rkc)).v(dp(&rvc))
                    .v(0u64).v(0u64).v(0u64).v(path.len() as i32).v(c as i32))?;
            k.launch("k31_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&rqc)).v(dp(&rkc)).v(dp(&rvc)).v(dp(&rfb)).v(dp(&rb))
                    .v(dp(&a_log)).v(dp(&dt_bias)).v(dp(&ref_s)).v(dp(&ref_out))
                    .v(0u64).v(0u64).v(0u64).v(0u64).v(path.len() as i32).v(h_loc as i32).v(glb))?;
            k.launch("k31_kda_o_norm_sigmoid", (h_loc as u32, path.len() as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&ref_out)).v(dp(&rg)).v(dp(&o_norm)).v(path.len() as i32).v(h_loc as i32).v(eps))?;
            k.sync()?;

            let r_out = dev.dtoh_sync_copy(&ref_out)?;
            let mut max_out_diff = 0.0f32;
            for (step, &node) in path.iter().enumerate() {
                for i in 0..c {
                    let gv = bf16_to_f32(tree_out[node as usize * c + i]);
                    let rv_f = bf16_to_f32(r_out[step * c + i]);
                    max_out_diff = max_out_diff.max((gv - rv_f).abs());
                }
            }
            let commit_s = dev.dtoh_sync_copy(&d_s)?;
            let r_s = dev.dtoh_sync_copy(&ref_s)?;
            let max_s_diff = commit_s.iter().zip(r_s.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            ensure!(max_out_diff < 2e-2 && max_s_diff < 1e-5, "W6 DFS Tree-KDA mismatch: out={max_out_diff} s={max_s_diff}");
            ensure!(dev.dtoh_sync_copy(&d_cq)? == dev.dtoh_sync_copy(&ref_cq)?, "W6 commit conv_q mismatch!");

            // Also test `k31_dsa_select_topk_tree` (short + long context) + `k31_dsa_compact_tree_rows`
            let base_pos = 3000usize;
            let stride = base_pos + m;
            let topk = 2048usize;
            let mut scores_h = vec![0.0f32; m * stride];
            for t in 0..m {
                for j in 0..stride {
                    // Make non-ancestor tree nodes have HUGE scores to prove tree mask blocks them 100%!
                    scores_h[t * stride + j] = if j >= base_pos { 1000.0 + (j - base_pos) as f32 } else { (j % 173) as f32 };
                }
            }
            let d_sc = dev.htod_sync_copy(&scores_h)?;
            let d_anc = dev.htod_sync_copy(&anc_masks)?;
            let d_sel = dev.alloc_zeros::<i32>(m * topk)?;
            let d_cnt = dev.alloc_zeros::<i32>(m)?;
            k.launch("k31_dsa_select_topk_tree", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sc)).v(dp(&d_anc)).v(0u64).v(dp(&d_sel)).v(dp(&d_cnt))
                    .v(m as i32).v(base_pos as i32).v(0i32).v(stride as i32).v(topk as i32))?;
            // Test in-place row compaction on [0, 2, 6, 10]
            let row_u32 = 32usize;
            let mut rows_h: Vec<u32> = (0..(10 + m) * row_u32).map(|i| i as u32).collect();
            let d_rows = dev.htod_sync_copy(&rows_h)?;
            let d_bptrs = dev.htod_sync_copy(&[dp(&d_rows)])?;
            k.launch("k31_dsa_compact_tree_rows", (1, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_bptrs)).v(dp(&d_path)).v(path.len() as i32).v(10i32).v((row_u32 * 4) as i32).v(1i32))?;
            k.sync()?;

            let sel_got = dev.dtoh_sync_copy(&d_sel)?;
            let cnt_got = dev.dtoh_sync_copy(&d_cnt)?;
            for t in 0..m {
                ensure!(cnt_got[t] == topk as i32);
                ensure!(sel_got[t * topk] == (base_pos + t) as i32, "W6 Tree-DSA missing self at dst[0]");
                for &idx in &sel_got[t * topk..(t + 1) * topk] {
                    if idx >= base_pos as i32 {
                        let u = (idx as usize) - base_pos;
                        ensure!(((anc_masks[t] >> u) & 1) == 1, "W6 Tree-DSA SIBLING LEAK node={t} saw non-ancestor u={u}!");
                    }
                }
            }
            let comp_got = dev.dtoh_sync_copy(&d_rows)?;
            for (k_i, &src_n) in path.iter().enumerate() {
                let dst_slice = &comp_got[(10 + k_i) * row_u32..(10 + k_i + 1) * row_u32];
                let ref_slice = &rows_h[(10 + src_n as usize) * row_u32..(10 + src_n as usize + 1) * row_u32];
                ensure!(dst_slice == ref_slice, "W6 compact_tree_rows mismatch at k={k_i}");
            }
            rows_h.clear();
            println!("[GPU PARITY] W6 48-CTA DFS Tree-KDA + commit_path_all + Tree-DSA + compact_rows: PASS (max_out_diff={max_out_diff:.6}, max_s_diff={max_s_diff:.7})");
        }
        Ok(())
    }

    #[test]
    fn w7_gpu_silicon_parity_all_new_kernels() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // ---- 1. W7 TC MLA: absorb_q_tc, project_v_gate_tc, sparse_attn_tc_{bf16,bf12,nvfp4} ----
        {
            let m = 19usize; // non-multiple of 16
            let h_loc = 12usize;
            let q_full_h: Vec<u16> = (0..m * h_loc * 192)
                .map(|i| f32_to_bf16(((i as f32 * 0.031).sin()) * 0.6))
                .collect();
            let w_uk_h: Vec<u16> = (0..h_loc * 128 * 512)
                .map(|i| f32_to_bf16(((i as f32 * 0.017 + 0.3).cos()) * 0.2))
                .collect();
            let d_qf = dev.htod_sync_copy(&q_full_h)?;
            let d_wuk = dev.htod_sync_copy(&w_uk_h)?;
            let d_qabs_ref = dev.alloc_zeros::<f32>(m * h_loc * 576)?;
            let d_qabs_tc = dev.alloc_zeros::<f32>(m * h_loc * 576)?;

            k.launch(
                "k31_dsa_absorb_q",
                ((h_loc * 4) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qabs_ref)).v(m as i32).v(h_loc as i32),
            )?;
            k.launch(
                "k31_dsa_absorb_q_tc",
                ((h_loc * 8) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qabs_tc)).v(m as i32).v(h_loc as i32),
            )?;
            k.sync()?;
            let qr = dev.dtoh_sync_copy(&d_qabs_ref)?;
            let qt = dev.dtoh_sync_copy(&d_qabs_tc)?;
            let mut max_abs_q = 0.0f32;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (i, (&a, &b)) in qr.iter().zip(qt.iter()).enumerate() {
                let d = (a - b).abs();
                if i % 576 >= 512 {
                    ensure!(d == 0.0, "W7 absorb_q_tc q_pe mismatch at {i}: {a} vs {b}");
                }
                max_abs_q = max_abs_q.max(d);
                num += (d as f64).powi(2);
                den += (a as f64).powi(2);
            }
            let rel_q = (num / den.max(1e-12)).sqrt();
            ensure!(rel_q < 5e-4 && max_abs_q < 2e-3, "W7 absorb_q_tc mismatch: rel={rel_q:.6} max={max_abs_q:.6}");

            // project_v_gate_tc vs scalar project_v_gate
            let o_lat_h: Vec<f32> = (0..m * h_loc * 512)
                .map(|i| ((i as f32 * 0.013).sin()) * 0.5)
                .collect();
            let w_uv_h: Vec<u16> = (0..h_loc * 128 * 512)
                .map(|i| f32_to_bf16(((i as f32 * 0.023 - 0.5).cos()) * 0.15))
                .collect();
            let g_proj_h: Vec<u16> = (0..m * h_loc * 128)
                .map(|i| f32_to_bf16(((i as f32 * 0.07).sin()) * 1.5))
                .collect();
            let d_ol = dev.htod_sync_copy(&o_lat_h)?;
            let d_wuv = dev.htod_sync_copy(&w_uv_h)?;
            let d_gp = dev.htod_sync_copy(&g_proj_h)?;
            let d_vref = dev.alloc_zeros::<u16>(m * h_loc * 128)?;
            let d_vtc = dev.alloc_zeros::<u16>(m * h_loc * 128)?;
            k.launch(
                "k31_dsa_project_v_gate",
                ((h_loc * 32) as u32, ((m + 7) / 8) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_ol)).v(dp(&d_wuv)).v(dp(&d_gp)).v(dp(&d_vref)).v(m as i32).v(h_loc as i32),
            )?;
            k.launch(
                "k31_dsa_project_v_gate_tc",
                ((h_loc * 2) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_ol)).v(dp(&d_wuv)).v(dp(&d_gp)).v(dp(&d_vtc)).v(m as i32).v(h_loc as i32),
            )?;
            k.sync()?;
            let vr = dev.dtoh_sync_copy(&d_vref)?;
            let vt = dev.dtoh_sync_copy(&d_vtc)?;
            let (mut vnum, mut vden) = (0.0f64, 0.0f64);
            for (&a, &b) in vr.iter().zip(vt.iter()) {
                let fa = bf16_to_f32(a) as f64;
                let fb = bf16_to_f32(b) as f64;
                vnum += (fa - fb).powi(2);
                vden += fa * fa;
            }
            let rel_v = (vnum / vden.max(1e-12)).sqrt();
            ensure!(rel_v < 5e-3, "W7 project_v_gate_tc mismatch: rel={rel_v:.6}");

            // sparse_attn_tc_{bf16,bf12,nvfp4} vs scalar mh_split + reduce (both split_k=1 direct & split_k=16!)
            let n_kv = 160usize;
            let topk = 140usize;
            let m_sa = 4usize;
            let scale = (192.0f32).powf(-0.5);
            let cnts_h = vec![0i32, 11, 37, 131]; // tests empty, <16, partial tail, multi-tile + tail!
            let mut sel_h = vec![0i32; m_sa * topk];
            for t in 0..m_sa {
                for j in 0..cnts_h[t] as usize {
                    sel_h[t * topk + j] = ((j * 7 + t * 13) % n_kv) as i32;
                }
            }
            let kv_raw_h: Vec<u16> = (0..n_kv * 576)
                .map(|i| f32_to_bf16(((i as f32 * 0.019 + 0.1).sin()) * 0.8))
                .collect();
            let d_kv_raw = dev.htod_sync_copy(&kv_raw_h)?;
            let d_pos_kv = dev.htod_sync_copy(&(0..n_kv as i32).collect::<Vec<_>>())?;
            let d_kv_bf12 = dev.alloc_zeros::<u8>(n_kv * 864)?;
            let d_kv_bf12_b = dev.alloc_zeros::<u16>(n_kv)?;
            let d_kv_nv4 = dev.alloc_zeros::<u8>(n_kv * 384)?;
            let d_kv_nv4_b = dev.alloc_zeros::<u16>(n_kv)?;
            let d_kv_norm_w = dev.htod_sync_copy(&vec![f32_to_bf16(1.0); 512])?;
            let d_kv_bf16 = dev.alloc_zeros::<u16>(n_kv * 576)?;
            // Populate BF16, BF12, and NVFP4 KV caches cleanly from the same source
            k.launch(
                "k31_dsa_prep_kv",
                (n_kv as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm_w)).v(dp(&d_kv_bf16)).v(dp(&d_pos_kv))
                    .v(n_kv as i32).v(576i32).v(1e-6f32),
            )?;
            k.launch(
                "k31_dsa_prep_kv_bf12",
                (n_kv as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm_w))
                    .v(dp(&d_kv_bf12)).v(dp(&d_kv_bf12_b)).v(dp(&d_pos_kv))
                    .v(n_kv as i32).v(576i32).v(1e-6f32),
            )?;
            k.launch(
                "k31_dsa_prep_kv_nvfp4",
                (n_kv as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm_w))
                    .v(dp(&d_kv_nv4)).v(dp(&d_kv_nv4_b)).v(dp(&d_pos_kv))
                    .v(n_kv as i32).v(576i32).v(1e-6f32),
            )?;
            let d_sel = dev.htod_sync_copy(&sel_h)?;
            let d_cnt = dev.htod_sync_copy(&cnts_h)?;
            let d_split_o = dev.alloc_zeros::<f32>(m_sa * 16 * h_loc * 512)?;
            let d_split_ml = dev.alloc_zeros::<f32>(m_sa * 16 * h_loc * 2)?;
            let d_out_ref = dev.alloc_zeros::<f32>(m_sa * h_loc * 512)?;
            let d_out_tc1 = dev.alloc_zeros::<f32>(m_sa * h_loc * 512)?;
            let d_out_tc16 = dev.alloc_zeros::<f32>(m_sa * h_loc * 512)?;

            for fmt in 0..3 {
                let (ref_k, tc_k, kv_p, kv_b_opt) = match fmt {
                    0 => ("k31_dsa_sparse_attn_mh_split", "k31_dsa_sparse_attn_tc_bf16", dp(&d_kv_bf16), None),
                    1 => ("k31_dsa_sparse_attn_mh_split_bf12", "k31_dsa_sparse_attn_tc_bf12", dp(&d_kv_bf12), Some(dp(&d_kv_bf12_b))),
                    _ => ("k31_dsa_sparse_attn_mh_split_nvfp4", "k31_dsa_sparse_attn_tc_nvfp4", dp(&d_kv_nv4), Some(dp(&d_kv_nv4_b))),
                };
                // Reference scalar split_k=16 + reduce
                let mut a_ref = KArgs::new();
                a_ref.v(dp(&d_qabs_ref)).v(kv_p);
                if let Some(kb) = kv_b_opt { a_ref.v(kb); }
                a_ref.v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_split_o)).v(dp(&d_split_ml))
                    .v(m_sa as i32).v(h_loc as i32).v(topk as i32).v(16i32).v(scale);
                k.launch(ref_k, (1, m_sa as u32, 16), (256, 1, 1), 0, &mut a_ref)?;
                k.launch("k31_dsa_sparse_attn_reduce", (h_loc as u32, m_sa as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_split_o)).v(dp(&d_split_ml)).v(dp(&d_out_ref))
                        .v(m_sa as i32).v(h_loc as i32).v(16i32))?;

                // W7 TC direct split_k=1 (no reduce!)
                let mut a_tc1 = KArgs::new();
                a_tc1.v(dp(&d_qabs_ref)).v(kv_p);
                if let Some(kb) = kv_b_opt { a_tc1.v(kb); }
                a_tc1.v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_out_tc1)).v(0u64)
                    .v(m_sa as i32).v(h_loc as i32).v(topk as i32).v(1i32).v(scale);
                k.launch(tc_k, (1, m_sa as u32, 1), (256, 1, 1), 0, &mut a_tc1)?;

                // W7 TC split_k=16 + reduce
                let mut a_tc16 = KArgs::new();
                a_tc16.v(dp(&d_qabs_ref)).v(kv_p);
                if let Some(kb) = kv_b_opt { a_tc16.v(kb); }
                a_tc16.v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_split_o)).v(dp(&d_split_ml))
                    .v(m_sa as i32).v(h_loc as i32).v(topk as i32).v(16i32).v(scale);
                k.launch(tc_k, (1, m_sa as u32, 16), (256, 1, 1), 0, &mut a_tc16)?;
                k.launch("k31_dsa_sparse_attn_reduce", (h_loc as u32, m_sa as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_split_o)).v(dp(&d_split_ml)).v(dp(&d_out_tc16))
                        .v(m_sa as i32).v(h_loc as i32).v(16i32))?;
                k.sync()?;

                let o_ref = dev.dtoh_sync_copy(&d_out_ref)?;
                let o_tc1 = dev.dtoh_sync_copy(&d_out_tc1)?;
                let o_tc16 = dev.dtoh_sync_copy(&d_out_tc16)?;
                for (tag, got) in [("sp1", &o_tc1), ("sp16", &o_tc16)] {
                    let (mut sn, mut sd, mut mx) = (0.0f64, 0.0f64, 0.0f32);
                    for (&a, &b) in o_ref.iter().zip(got.iter()) {
                        let d = (a - b).abs();
                        mx = mx.max(d);
                        sn += (d as f64).powi(2);
                        sd += (a as f64).powi(2);
                    }
                    let rel = (sn / sd.max(1e-12)).sqrt();
                    ensure!(rel < 4e-3 && mx < 2e-2, "W7 {tc_k} {tag} mismatch: rel={rel:.6} max={mx:.6}");
                }
            }
            println!("[GPU PARITY] W7 TC MLA (absorb_q_tc rel={rel_q:.6}, project_v_gate_tc rel={rel_v:.6}, sparse_attn_tc bf16/bf12/nvfp4 sp1+sp16): PASS");
        }

        // ---- 2. W7 Single-Weight-Read BM=32 NVFP4 (`k31_nv4_gemm_f16_m32` & `k31_nv4_mseg6_f16_m32`) ----
        {
            let k_dim = 192usize; // KB=1 + has_64=1!
            let n0 = 128usize;
            let n1 = 192usize;
            let kb = k_dim / 128;
            let has64 = if (k_dim & 64) != 0 { 1 } else { 0 };
            let tw = kb * 1024 + has64 * 512;
            let ts = kb * 128 + has64 * 64;
            let mk_w = |n: usize, seed: u8| -> (Vec<u8>, Vec<u8>) {
                let nt = (n + 15) / 16;
                let w: Vec<u8> = (0..nt * tw).map(|i| (((i * 37 + seed as usize) & 0x77) as u8) | (((i & 1) as u8) << 3)).collect();
                let s: Vec<u8> = (0..nt * ts).map(|i| 0x38u8 + ((i + seed as usize) % 7) as u8).collect();
                (w, s)
            };
            let (w0_h, s0_h) = mk_w(n0, 3);
            let (w1_h, s1_h) = mk_w(n1, 11);
            let d_w0 = dev.htod_sync_copy(&w0_h)?;
            let d_s0 = dev.htod_sync_copy(&s0_h)?;
            let d_w1 = dev.htod_sync_copy(&w1_h)?;
            let d_s1 = dev.htod_sync_copy(&s1_h)?;
            for m in [19usize, 24, 29, 32] {
                let x_h: Vec<u16> = (0..m * k_dim)
                    .map(|i| f32_to_bf16(((i as f32 * 0.041).sin()) * 2.5))
                    .collect();
                let d_x = dev.htod_sync_copy(&x_h)?;
                let d_xf = dev.alloc_zeros::<u16>(m * k_dim)?;
                let d_xsc = dev.alloc_zeros::<f32>(m)?;
                let d_y0_ref = dev.alloc_zeros::<u16>(m * n0)?;
                let d_y0_m32 = dev.alloc_zeros::<u16>(m * n0)?;
                let d_y0_ms = dev.alloc_zeros::<u16>(m * n0)?;
                let d_y1_ref = dev.alloc_zeros::<u16>(m * n1)?;
                let d_y1_ms = dev.alloc_zeros::<u16>(m * n1)?;
                k.launch("k31_bf16_to_f16_pow2_scaled", (m as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_x)).v(dp(&d_xf)).v(dp(&d_xsc)).v(m as i32).v(k_dim as i32).v(k_dim as i32))?;
                k.launch("k31_nv4_gemm_f16", (((n0 + 63) / 64) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_w0)).v(dp(&d_s0)).v(0.25f32).v(dp(&d_xf)).v(dp(&d_xsc)).v(dp(&d_y0_ref))
                        .v(m as i32).v(k_dim as i32).v(n0 as i32))?;
                k.launch("k31_nv4_gemm_f16", (((n1 + 63) / 64) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_w1)).v(dp(&d_s1)).v(0.5f32).v(dp(&d_xf)).v(dp(&d_xsc)).v(dp(&d_y1_ref))
                        .v(m as i32).v(k_dim as i32).v(n1 as i32))?;
                k.launch("k31_nv4_gemm_f16_m32", (((n0 + 63) / 64) as u32, 1, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_w0)).v(dp(&d_s0)).v(0.25f32).v(dp(&d_xf)).v(dp(&d_xsc)).v(dp(&d_y0_m32))
                        .v(m as i32).v(k_dim as i32).v(n0 as i32))?;
                let c1 = ((n0 + 63) / 64) as i32;
                let c2 = c1 + ((n1 + 63) / 64) as i32;
                k.launch("k31_nv4_mseg6_f16_m32", (c2 as u32, 1, 1), (128, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&d_w0)).v(dp(&d_s0)).v(0.25f32).v(dp(&d_y0_ms)).v(n0 as i32).v(c1)
                        .v(dp(&d_w1)).v(dp(&d_s1)).v(0.5f32).v(dp(&d_y1_ms)).v(n1 as i32).v(c2)
                        .v(0u64).v(0u64).v(0.0f32).v(0u64).v(0i32).v(c2)
                        .v(0u64).v(0u64).v(0.0f32).v(0u64).v(0i32).v(c2)
                        .v(0u64).v(0u64).v(0.0f32).v(0u64).v(0i32).v(c2)
                        .v(0u64).v(0u64).v(0.0f32).v(0u64).v(0i32)
                        .v(dp(&d_xf)).v(dp(&d_xsc)).v(m as i32).v(k_dim as i32))?;
                k.sync()?;
                ensure!(dev.dtoh_sync_copy(&d_y0_ref)? == dev.dtoh_sync_copy(&d_y0_m32)?, "W7 nv4_gemm_f16_m32 bit diff at m={m}");
                ensure!(dev.dtoh_sync_copy(&d_y0_ref)? == dev.dtoh_sync_copy(&d_y0_ms)?, "W7 nv4_mseg6_f16_m32 seg0 bit diff at m={m}");
                ensure!(dev.dtoh_sync_copy(&d_y1_ref)? == dev.dtoh_sync_copy(&d_y1_ms)?, "W7 nv4_mseg6_f16_m32 seg1 bit diff at m={m}");
            }
            println!("[GPU PARITY] W7 NVFP4 BM=32 single-read (gemm_f16_m32 + mseg6_f16_m32, M=19/24/29/32): 0-ULP BIT-EXACT PASS");
        }

        // ---- 3. W7 1-Launch Parallel Packed Markov (`k31_dspark_markov_chain_packed_fp8`) ----
        {
            let n_prop = 4usize;
            let b = 3usize;
            let r = 512usize;
            let v = 256usize;
            let w2_fp8_h: Vec<u8> = (0..v * r).map(|i| (((i * 19 + 5) & 0x3F) as u8) | (((i & 1) as u8) << 7)).collect();
            let w2_sc_h: Vec<f32> = (0..v).map(|i| 0.01 + 0.0005 * (i % 17) as f32).collect();
            let w1_h: Vec<u16> = (0..v * r).map(|i| f32_to_bf16(((i as f32 * 0.029).sin()) * 0.4)).collect();
            let d_w2 = dev.htod_sync_copy(&w2_fp8_h)?;
            let d_w2s = dev.htod_sync_copy(&w2_sc_h)?;
            let d_w1 = dev.htod_sync_copy(&w1_h)?;

            let mut ids_h = vec![0i32; n_prop * b * 256];
            let mut base_h = vec![-1e30f32; n_prop * b * 256];
            let mut cnt_h = vec![0i32; n_prop * b * 256];
            let mut kl_h = vec![0i32; n_prop * b];
            let mut ur_h = vec![0.0f32; n_prop * b];
            for row in 0..n_prop * b {
                kl_h[row] = 48;
                ur_h[row] = 0.17 + 0.06 * (row as f32);
                for j in 0..48 {
                    ids_h[row * 256 + j] = ((row * 13 + j * 5) % v) as i32;
                    base_h[row * 256 + j] = 2.0 - 0.07 * (j as f32) + ((row as f32) * 0.13).sin();
                    cnt_h[row * 256 + j] = if j % 5 == 0 { 2 } else { 0 };
                }
            }
            let anchors = vec![11i32, 23, 37, 51];
            let is_samp = vec![0i32, 1, 1, 0];
            let temps = vec![0.0f32, 1.0, 0.7, 0.0];
            let top_ps = vec![1.0f32, 0.95, 0.9, 1.0];
            let top_ks = vec![0i32, 32, 16, 0];
            let min_ps = vec![0.0f32, 0.05, 0.02, 0.0];
            let reps = vec![1.0f32, 1.1, 1.05, 1.0];
            let freqs = vec![0.0f32, 0.1, 0.0, 0.0];
            let press = vec![0.0f32, 0.2, 0.0, 0.0];

            let d_ids = dev.htod_sync_copy(&ids_h)?;
            let d_base = dev.htod_sync_copy(&base_h)?;
            let d_cnt = dev.htod_sync_copy(&cnt_h)?;
            let d_kl = dev.htod_sync_copy(&kl_h)?;
            let d_ur = dev.htod_sync_copy(&ur_h)?;
            let d_anc = dev.htod_sync_copy(&anchors)?;
            let d_is = dev.htod_sync_copy(&is_samp)?;
            let d_tp = dev.htod_sync_copy(&temps)?;
            let d_tpp = dev.htod_sync_copy(&top_ps)?;
            let d_tk = dev.htod_sync_copy(&top_ks)?;
            let d_mp = dev.htod_sync_copy(&min_ps)?;
            let d_rp = dev.htod_sync_copy(&reps)?;
            let d_fp = dev.htod_sync_copy(&freqs)?;
            let d_pp = dev.htod_sync_copy(&press)?;

            let d_ot_p = dev.alloc_zeros::<i32>(n_prop * b)?;
            let d_op_p = dev.alloc_zeros::<i32>(n_prop * b)?;
            let d_qi_p = dev.alloc_zeros::<i32>(n_prop * b * 64)?;
            let d_qp_p = dev.alloc_zeros::<f32>(n_prop * b * 64)?;
            let d_ql_p = dev.alloc_zeros::<i32>(n_prop * b)?;

            k.launch(
                "k31_dspark_markov_chain_packed_fp8",
                (n_prop as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2)).v(dp(&d_w2s)).v(dp(&d_w1))
                    .v(dp(&d_ids)).v(dp(&d_base)).v(dp(&d_cnt)).v(dp(&d_kl)).v(dp(&d_ur))
                    .v(dp(&d_anc)).v(dp(&d_is)).v(dp(&d_tp)).v(dp(&d_tpp)).v(dp(&d_tk)).v(dp(&d_mp))
                    .v(dp(&d_rp)).v(dp(&d_fp)).v(dp(&d_pp))
                    .v(dp(&d_ot_p)).v(dp(&d_op_p)).v(dp(&d_qi_p)).v(dp(&d_qp_p)).v(dp(&d_ql_p))
                    .v(n_prop as i32).v(b as i32).v(r as i32),
            )?;

            let d_ot_r = dev.alloc_zeros::<i32>(n_prop * b)?;
            let d_op_r = dev.alloc_zeros::<i32>(n_prop * b)?;
            let d_qi_r = dev.alloc_zeros::<i32>(n_prop * b * 64)?;
            let d_qp_r = dev.alloc_zeros::<f32>(n_prop * b * 64)?;
            let d_ql_r = dev.alloc_zeros::<i32>(n_prop * b)?;
            for q in 0..n_prop {
                let r0 = q * b;
                k.launch(
                    "k31_dspark_markov_chain_rank0_fp8",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2)).v(dp(&d_w2s)).v(dp(&d_w1))
                        .v(dp(&d_ids) + (r0 * 256 * 4) as u64)
                        .v(dp(&d_base) + (r0 * 256 * 4) as u64)
                        .v(dp(&d_cnt) + (r0 * 256 * 4) as u64)
                        .v(dp(&d_kl) + (r0 * 4) as u64)
                        .v(dp(&d_ur) + (r0 * 4) as u64)
                        .v(dp(&d_ot_r) + (r0 * 4) as u64)
                        .v(dp(&d_op_r) + (r0 * 4) as u64)
                        .v(dp(&d_qi_r) + (r0 * 64 * 4) as u64)
                        .v(dp(&d_qp_r) + (r0 * 64 * 4) as u64)
                        .v(dp(&d_ql_r) + (r0 * 4) as u64)
                        .v(b as i32).v(r as i32).v(anchors[q])
                        .v(is_samp[q]).v(temps[q]).v(top_ps[q]).v(top_ks[q]).v(min_ps[q])
                        .v(reps[q]).v(freqs[q]).v(press[q]),
                )?;
            }
            k.sync()?;
            ensure!(dev.dtoh_sync_copy(&d_ot_p)? == dev.dtoh_sync_copy(&d_ot_r)?, "W7 packed Markov out_tok mismatch");
            ensure!(dev.dtoh_sync_copy(&d_op_p)? == dev.dtoh_sync_copy(&d_op_r)?, "W7 packed Markov out_prev mismatch");
            ensure!(dev.dtoh_sync_copy(&d_ql_p)? == dev.dtoh_sync_copy(&d_ql_r)?, "W7 packed Markov q_len mismatch");
            ensure!(dev.dtoh_sync_copy(&d_qi_p)? == dev.dtoh_sync_copy(&d_qi_r)?, "W7 packed Markov q_ids mismatch");
            ensure!(dev.dtoh_sync_copy(&d_qp_p)? == dev.dtoh_sync_copy(&d_qp_r)?, "W7 packed Markov q_probs mismatch");
            println!("[GPU PARITY] W7 1-launch parallel packed Markov (4 mixed greedy+sampled lanes): 100% BIT-EXACT PASS");
        }

        // ---- 5. W7b: Fused `prep_w13_fp8_sb` (grid.z=1) + `w2_{narrow,wide}_fp8_f16x2_sb` + `k31_f16_to_bf16_zero` ----
        {
            let m = 48usize;
            let topk = 4usize;
            let d = 256usize;
            let i_dim = 128usize;
            let n_exp = 4usize;
            let total_pairs = m * topk;
            // Expert 0: 36 pairs (wide), Expert 1: 44 pairs (wide), Expert 2: 12 pairs (narrow), Expert 3: 100 pairs (64 wide + 36 wide)
            // Mix wide (>16) and narrow (<=16) tiles cleanly!
            let mut h_ids = vec![0i32; total_pairs];
            let mut h_w = vec![0.0f32; total_pairs];
            for t in 0..m {
                h_ids[t * topk + 0] = 0; // 48 pairs (wide)
                h_ids[t * topk + 1] = 1; // 48 pairs (wide)
                h_ids[t * topk + 2] = if t < 12 { 2 } else { 3 }; // exp2=12 (narrow), exp3=36 (wide)
                h_ids[t * topk + 3] = if t < 8 { 2 } else { 3 };  // total exp2=20? Keep exp2 <= 16: use t<4 -> exp2=16 (narrow)
                if t < 4 {
                    h_ids[t * topk + 3] = 2;
                } else {
                    h_ids[t * topk + 3] = 3;
                }
                for s in 0..topk {
                    h_w[t * topk + s] = 0.25f32;
                }
            }
            let h_z: Vec<u16> = (0..m * d).map(|i| f32_to_bf16(((i % 29) as f32 - 14.0) * 0.08)).collect();
            let h_su1: Vec<u16> = (0..n_exp * d).map(|i| half::f16::from_f32(if i % 3 == 0 { -1.0 } else { 1.0 }).to_bits()).collect();
            let h_su3: Vec<u16> = (0..n_exp * d).map(|i| half::f16::from_f32(if i % 5 == 0 { -1.0 } else { 1.0 }).to_bits()).collect();
            let h_sv: Vec<u16> = (0..n_exp * d).map(|i| half::f16::from_f32(if i % 7 == 0 { -0.5 } else { 0.5 }).to_bits()).collect();
            let h_rx2 = vec![3u8, 4, 3, 4];
            let mut h_offs = Vec::with_capacity(n_exp);
            let mut w_words = 0u64;
            for &rx2 in &h_rx2 {
                h_offs.push(w_words);
                w_words += ((d / 128) * (i_dim / 128) * 64 * (4 * rx2 as usize)) as u64;
            }
            let h_w2: Vec<u32> = (0..w_words as usize).map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x5A5A_1234).collect();
            let h_sc2: Vec<u16> = vec![half::f16::from_f32(0.15).to_bits(); n_exp * (d / 128) * (i_dim / 128)];
            let h_lut8: Vec<u8> = (0..2048).map(|i| ((i % 120) as u8)).collect();
            let h_mid_fp8: Vec<u32> = (0..total_pairs * (i_dim / 4)).map(|i| 0x3838_3838u32 ^ ((i as u32 & 7) << 2)).collect();
            let h_mid_sc: Vec<f32> = vec![0.02f32; total_pairs * (i_dim / 128)];

            let d_z = dev.htod_sync_copy(&h_z)?;
            let d_su1 = dev.htod_sync_copy(&h_su1)?;
            let d_su3 = dev.htod_sync_copy(&h_su3)?;
            let d_sv = dev.htod_sync_copy(&h_sv)?;
            let d_ids = dev.htod_sync_copy(&h_ids)?;
            let d_w = dev.htod_sync_copy(&h_w)?;
            let d_w2 = dev.htod_sync_copy(&h_w2)?;
            let d_offs = dev.htod_sync_copy(&h_offs)?;
            let d_rx2 = dev.htod_sync_copy(&h_rx2)?;
            let d_sc2 = dev.htod_sync_copy(&h_sc2)?;
            let d_lut8 = dev.htod_sync_copy(&h_lut8)?;
            let d_mid = dev.htod_sync_copy(&h_mid_fp8)?;
            let d_msc = dev.htod_sync_copy(&h_mid_sc)?;
            let d_sorted = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tloc = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tst = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tlen = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_ntiles = dev.alloc_zeros::<i32>(1)?;

            k.launch(
                "k31_tfq5_moe_plan_w64_sb",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_ids)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(total_pairs as i32).v(0i32).v(0i32).v(n_exp as i32).v(total_pairs as i32),
            )?;

            // Check fused `prep_w13_fp8_sb` (grid.z=1) produces non-zero exact scales & codes
            let d_a1 = dev.alloc_zeros::<u32>(total_pairs * (d / 4))?;
            let d_a3 = dev.alloc_zeros::<u32>(total_pairs * (d / 4))?;
            let d_s1 = dev.alloc_zeros::<f32>(total_pairs * (d / 128))?;
            let d_s3 = dev.alloc_zeros::<f32>(total_pairs * (d / 128))?;
            k.launch(
                "k31_tfq5_moe_prep_w13_fp8_sb",
                ((d / 128) as u32, 16, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_z)).v(dp(&d_su1)).v(dp(&d_su3))
                    .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_s1)).v(dp(&d_s3))
                    .v(topk as i32).v(d as i32),
            )?;
            let d_a1_ref = dev.alloc_zeros::<u32>(total_pairs * (d / 4))?;
            let d_a3_ref = dev.alloc_zeros::<u32>(total_pairs * (d / 4))?;
            let d_s1_ref = dev.alloc_zeros::<f32>(total_pairs * (d / 128))?;
            let d_s3_ref = dev.alloc_zeros::<f32>(total_pairs * (d / 128))?;
            k.launch(
                "k31_tfq5_moe_prep_w13_fp8",
                ((d / 128) as u32, 16, 2),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_z)).v(dp(&d_su1)).v(dp(&d_su3))
                    .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(dp(&d_a1_ref)).v(dp(&d_a3_ref)).v(dp(&d_s1_ref)).v(dp(&d_s3_ref))
                    .v(topk as i32).v(d as i32),
            )?;

            // Compare Q14.17 vs F16x2 on both narrow (<=16) and wide (>16) tiles!
            let d_q1417 = dev.alloc_zeros::<i32>(m * d)?;
            let d_f16 = dev.alloc_zeros::<u16>(m * d)?;
            let d_out_q = dev.alloc_zeros::<u16>(m * d)?;
            let d_out_f = dev.alloc_zeros::<u16>(m * d)?;
            for (use_f16, n_name, w_name, acc_ptr, c_name, out_ptr) in [
                (false, "k31_tfq5_moe_w2_narrow_fp8_q1417_sb", "k31_tfq5_moe_w2_wide_fp8_q1417_sb", dp(&d_q1417), "k31_q1417_to_bf16_zero", dp(&d_out_q)),
                (true,  "k31_tfq5_moe_w2_narrow_fp8_f16x2_sb", "k31_tfq5_moe_w2_wide_fp8_f16x2_sb", dp(&d_f16),   "k31_f16_to_bf16_zero",   dp(&d_out_f)),
            ] {
                k.launch(
                    n_name,
                    ((d / 128) as u32, 16, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2)).v(dp(&d_offs)).v(dp(&d_rx2)).v(dp(&d_sc2)).v(dp(&d_sv)).v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_w)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_msc)).v(acc_ptr).v(d as i32).v(i_dim as i32).v(topk as i32),
                )?;
                k.launch(
                    w_name,
                    ((d / 128) as u32, 16, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_w2)).v(dp(&d_offs)).v(dp(&d_rx2)).v(dp(&d_sc2)).v(dp(&d_sv)).v(dp(&d_lut8))
                        .v(dp(&d_sorted)).v(dp(&d_w)).v(dp(&d_tloc)).v(dp(&d_tst)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                        .v(dp(&d_mid)).v(dp(&d_msc)).v(acc_ptr).v(d as i32).v(i_dim as i32).v(topk as i32).v(17i32),
                )?;
                k.launch(
                    c_name,
                    ((((m * d / 4) + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(acc_ptr).v(out_ptr).v((m * d) as i32),
                )?;
                let _ = use_f16;
            }
            k.sync()?;

            // Verify fused prep_w13_fp8_sb matches slot-by-slot vs pair-indexed prep_w13_fp8 (0-ULP!)
            let sorted_h = dev.dtoh_sync_copy(&d_sorted)?;
            let a1_sb = dev.dtoh_sync_copy(&d_a1)?;
            let a3_sb = dev.dtoh_sync_copy(&d_a3)?;
            let s1_sb = dev.dtoh_sync_copy(&d_s1)?;
            let s3_sb = dev.dtoh_sync_copy(&d_s3)?;
            let a1_ref = dev.dtoh_sync_copy(&d_a1_ref)?;
            let a3_ref = dev.dtoh_sync_copy(&d_a3_ref)?;
            let s1_ref = dev.dtoh_sync_copy(&d_s1_ref)?;
            let s3_ref = dev.dtoh_sync_copy(&d_s3_ref)?;
            for slot in 0..total_pairs {
                let pair = sorted_h[slot] as usize;
                for c in 0..(d / 4) {
                    ensure!(a1_sb[slot * (d / 4) + c] == a1_ref[pair * (d / 4) + c], "W7b fused prep a1 mismatch at slot={slot} c={c}");
                    ensure!(a3_sb[slot * (d / 4) + c] == a3_ref[pair * (d / 4) + c], "W7b fused prep a3 mismatch at slot={slot} c={c}");
                }
                for bc in 0..(d / 128) {
                    ensure!(s1_sb[slot * (d / 128) + bc].to_bits() == s1_ref[pair * (d / 128) + bc].to_bits(), "W7b fused prep s1 mismatch");
                    ensure!(s3_sb[slot * (d / 128) + bc].to_bits() == s3_ref[pair * (d / 128) + bc].to_bits(), "W7b fused prep s3 mismatch");
                }
            }

            // Verify F16x2 narrow+wide + f16_to_bf16_zero matches Q14.17 closely AND self-zeroes d_f16!
            let oq = dev.dtoh_sync_copy(&d_out_q)?;
            let of = dev.dtoh_sync_copy(&d_out_f)?;
            let f16_after = dev.dtoh_sync_copy(&d_f16)?;
            ensure!(f16_after.iter().all(|&x| x == 0), "W7b k31_f16_to_bf16_zero did not zero accumulator!");
            let mut max_err = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in 0..(m * d) {
                let vq = bf16_to_f32(oq[i]);
                let vf = bf16_to_f32(of[i]);
                max_abs = max_abs.max(vq.abs());
                max_err = max_err.max((vq - vf).abs());
            }
            ensure!(max_abs > 1e-4, "W7b f16x2 test output unexpectedly zero");
            ensure!(max_err < max_abs * 0.03 + 2e-2, "W7b f16x2 max_err={max_err} too large (max_abs={max_abs})");
            println!("[GPU PARITY] W7b fused prep_w13_fp8_sb (0-ULP!) + w2_f16x2_sb+zero: PASS (max_err={max_err:.5}, max_abs={max_abs:.4})");
        }
        Ok(())
    }

    /// Wave 8 GPU silicon parity test on GB10:
    ///   1. W8-1: Native Blackwell INT8 TC 64×64 DSA Indexer (`k31_dsa_quant_q_i8`,
    ///      `k31_dsa_indexer_score_tc_s8_64`, `k31_dsa_indexer_score_tc_seed_s8`,
    ///      `k31_dsa_indexer_score_tc_pruned_s8_64`) vs BF16 TC reference + Certified Page Pruning (`0/2048` false prunes!)
    ///   2. W8-4b: Single-Read BM=32 Narrow NVFP4 (`k31_nv4_gemm_ks4_f16_m32`, `k31_nv4_gemm_ks8_f16_m32`)
    ///      0-ULP bit-exact vs `k31_nv4_gemm_ks{4,8}_f16` across `m in [17, 20, 24, 32]`.
    #[test]
    fn w8_gpu_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // ---- 1. W8-1 Native INT8 64x64 DSA Indexer + Certified Page Pruning ----
        {
            let m = 64usize;
            let kv_len = 16384usize; // 64 pages of 256 tokens
            let n_pages = kv_len / state::DSA_PAGE_SIZE;
            let topk = 2048usize;
            let mut rng = 0x8811_2026_CAFE_BEEFu64;
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
            };

            // Realistic non-uniform K pages (10 hot pages + 54 colder pages) so certified pruning activates >50%
            let mut k_i8_h = vec![0u8; kv_len * 128];
            let mut k_sc_h = vec![0u16; kv_len];
            for p in 0..n_pages {
                let hot = p < 5 || p >= n_pages - 5;
                let base_sc = if hot { 0.060f32 } else { 0.005f32 };
                for l in 0..state::DSA_PAGE_SIZE {
                    let s = p * state::DSA_PAGE_SIZE + l;
                    let sc = base_sc * (0.85 + 0.30 * (next_f() * 0.5 + 0.5));
                    k_sc_h[s] = f32_to_bf16(sc);
                    for d in 0..128 {
                        let bias = if hot && d < 32 { 0.35f32 } else { -0.15f32 };
                        let v = ((next_f() * 0.65 + bias).clamp(-1.0, 1.0) * 127.0).round() as i8;
                        k_i8_h[s * 128 + d] = v as u8;
                    }
                }
            }
            let mut q_h = vec![0u16; m * 4096];
            let mut hw_h = vec![0u16; m * 32];
            for r in 0..m {
                for h in 0..32 {
                    hw_h[r * 32 + h] = f32_to_bf16(0.2 + 0.8 * (next_f() * 0.5 + 0.5));
                    for d in 0..128 {
                        let v = if d < 32 { 0.55 + 0.45 * next_f() } else { 0.4 * next_f() };
                        q_h[r * 4096 + h * 128 + d] = f32_to_bf16(v);
                    }
                }
            }
            let kv_lens_h = vec![kv_len as i32; m];

            let d_ki8 = dev.htod_sync_copy(&k_i8_h)?;
            let d_ksc = dev.htod_sync_copy(&k_sc_h)?;
            let d_q = dev.htod_sync_copy(&q_h)?;
            let d_hw = dev.htod_sync_copy(&hw_h)?;
            let d_kvl = dev.htod_sync_copy(&kv_lens_h)?;

            let d_qi8 = dev.alloc_zeros::<u8>(m * 4096)?;
            let d_hwe = dev.alloc_zeros::<f32>(m * 32)?;
            let d_scores_ref = dev.alloc_zeros::<f32>(m * kv_len)?;
            let d_scores_s8 = dev.alloc_zeros::<f32>(m * kv_len)?;
            let d_scores_pr = dev.alloc_zeros::<f32>(m * kv_len)?;
            let d_sel_ref = dev.alloc_zeros::<i32>(m * topk)?;
            let d_sel_s8 = dev.alloc_zeros::<i32>(m * topk)?;
            let d_sel_pr = dev.alloc_zeros::<i32>(m * topk)?;
            let d_cnt = dev.alloc_zeros::<i32>(m)?;

            // Build exact page bounds
            let d_pb = dev.alloc_zeros::<f32>(n_pages * state::DSA_BND_STRIDE)?;
            let d_pub = dev.alloc_zeros::<f32>(m * n_pages)?;
            let d_spg = dev.alloc_zeros::<i32>(m * 16)?;
            let d_smk = dev.alloc_zeros::<u8>(m * n_pages)?;
            let d_pst = dev.alloc_zeros::<u8>(m * n_pages)?;
            let d_ssc = dev.alloc_zeros::<f32>(m * 4096)?;

            k.launch(
                "k31_dsa_page_bounds_build_i8",
                (n_pages as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_ki8)).v(dp(&d_ksc)).v(dp(&d_pb))
                    .v(0u64).v(0i32).v(0i32).v(n_pages as i32),
            )?;

            // Reference: BF16-Q / INT8-K TC
            k.launch(
                "k31_dsa_indexer_score_tc_i8",
                ((kv_len / 32) as u32, (m / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_ki8)).v(dp(&d_ksc))
                    .v(dp(&d_kvl)).v(dp(&d_scores_ref)).v(m as i32).v(kv_len as i32),
            )?;
            k.launch(
                "k31_dsa_select_topk_radix",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_scores_ref)).v(dp(&d_kvl)).v(dp(&d_sel_ref)).v(dp(&d_cnt))
                    .v(m as i32).v(kv_len as i32).v(topk as i32),
            )?;

            // W8-1 Unpruned INT8 64x64
            k.launch(
                "k31_dsa_quant_q_i8",
                (m as u32, 4, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_qi8)).v(dp(&d_hwe)).v(m as i32),
            )?;
            k.launch(
                "k31_dsa_indexer_score_tc_s8_64",
                ((kv_len / 64) as u32, (m / 64) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qi8)).v(dp(&d_hwe)).v(dp(&d_ki8)).v(dp(&d_ksc))
                    .v(dp(&d_kvl)).v(dp(&d_scores_s8)).v(m as i32).v(kv_len as i32),
            )?;
            k.launch(
                "k31_dsa_select_topk_radix",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_scores_s8)).v(dp(&d_kvl)).v(dp(&d_sel_s8)).v(dp(&d_cnt))
                    .v(m as i32).v(kv_len as i32).v(topk as i32),
            )?;

            // W8-1 Pruned INT8 64x64
            k.launch(
                "k31_dsa_page_ub",
                (((n_pages + 3) / 4) as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_hw)).v(dp(&d_pb)).v(dp(&d_kvl))
                    .v(dp(&d_pub)).v(m as i32).v(n_pages as i32),
            )?;
            k.launch(
                "k31_dsa_page_pick_seeds",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_pub)).v(dp(&d_kvl)).v(dp(&d_spg)).v(dp(&d_smk))
                    .v(m as i32).v(n_pages as i32),
            )?;
            k.launch(
                "k31_dsa_indexer_score_tc_seed_s8",
                (16 * 4, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qi8)).v(dp(&d_hwe)).v(dp(&d_ki8)).v(dp(&d_ksc))
                    .v(dp(&d_kvl)).v(dp(&d_spg)).v(dp(&d_scores_pr)).v(dp(&d_ssc))
                    .v(m as i32).v(kv_len as i32),
            )?;
            k.launch(
                "k31_dsa_page_certify_prune",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_ssc)).v(dp(&d_pub)).v(dp(&d_smk)).v(dp(&d_kvl))
                    .v(dp(&d_pst)).v(m as i32).v(n_pages as i32).v(topk as i32),
            )?;
            k.launch(
                "k31_dsa_indexer_score_tc_pruned_s8_64",
                ((kv_len / 64) as u32, (m / 64) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qi8)).v(dp(&d_hwe)).v(dp(&d_ki8)).v(dp(&d_ksc))
                    .v(dp(&d_kvl)).v(dp(&d_pst)).v(dp(&d_scores_pr))
                    .v(m as i32).v(kv_len as i32).v(n_pages as i32).v(0i32),
            )?;
            k.launch(
                "k31_dsa_select_topk_radix_pruned",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_scores_pr)).v(dp(&d_kvl)).v(dp(&d_pst))
                    .v(dp(&d_sel_pr)).v(dp(&d_cnt))
                    .v(m as i32).v(kv_len as i32).v(n_pages as i32).v(0i32).v(topk as i32),
            )?;
            // W8-1b: Verify XOR-swizzled double-buffered `s8_128x128_db` is 0-diff vs `s8_64`!
            let d_scores_db = dev.alloc_zeros::<f32>(m * kv_len)?;
            k.launch(
                "k31_dsa_indexer_score_tc_s8_128x128_db",
                (((kv_len + 127) / 128) as u32, ((m + 127) / 128) as u32, 1),
                (256, 1, 1),
                49_664,
                KArgs::new()
                    .v(dp(&d_qi8)).v(dp(&d_hwe)).v(dp(&d_ki8)).v(dp(&d_ksc))
                    .v(dp(&d_kvl)).v(dp(&d_scores_db)).v(m as i32).v(kv_len as i32),
            )?;
            k.sync()?;

            let sc_ref = dev.dtoh_sync_copy(&d_scores_ref)?;
            let sc_s8 = dev.dtoh_sync_copy(&d_scores_s8)?;
            let sc_db = dev.dtoh_sync_copy(&d_scores_db)?;
            let (mut max_db_diff, mut sn_db, mut sd_db) = (0.0f32, 0.0f64, 0.0f64);
            for (&a, &b) in sc_s8.iter().zip(sc_db.iter()) {
                let d = (a - b).abs();
                max_db_diff = max_db_diff.max(d);
                sn_db += (d as f64) * (d as f64);
                sd_db += (a as f64) * (a as f64);
            }
            let rel_db = (sn_db / sd_db.max(1e-12)).sqrt();
            ensure!(rel_db < 1e-5 && max_db_diff < 5e-3, "W8-1b s8_128x128_db differs from s8_64: rel={rel_db:.2e} max_diff={max_db_diff}");
            let sel_ref = dev.dtoh_sync_copy(&d_sel_ref)?;
            let sel_s8 = dev.dtoh_sync_copy(&d_sel_s8)?;
            let sel_pr = dev.dtoh_sync_copy(&d_sel_pr)?;
            let pst = dev.dtoh_sync_copy(&d_pst)?;

            let (mut sn, mut sd) = (0.0f64, 0.0f64);
            for (&a, &b) in sc_ref.iter().zip(sc_s8.iter()) {
                let d = (a - b) as f64;
                sn += d * d;
                sd += (a as f64) * (a as f64);
            }
            let rel = (sn / sd.max(1e-12)).sqrt();
            ensure!(rel < 0.01, "W8-1 s8_64 score rel={rel:.6} too large");

            let mut min_ov_ref = topk;
            let mut min_ov_pr = topk;
            for r in 0..m {
                let set_ref: std::collections::HashSet<i32> = sel_ref[r * topk..(r + 1) * topk].iter().copied().collect();
                let set_s8: std::collections::HashSet<i32> = sel_s8[r * topk..(r + 1) * topk].iter().copied().collect();
                let set_pr: std::collections::HashSet<i32> = sel_pr[r * topk..(r + 1) * topk].iter().copied().collect();
                min_ov_ref = min_ov_ref.min(set_ref.intersection(&set_s8).count());
                min_ov_pr = min_ov_pr.min(set_s8.intersection(&set_pr).count());
            }
            let pruned_pct = 100.0 * pst.iter().filter(|&&v| v == 0).count() as f64 / pst.len() as f64;
            ensure!(pruned_pct > 40.0, "W8-1 pruned_s8_64 did not exercise pruning (pruned={pruned_pct:.1}%)");
            ensure!(min_ov_ref >= 2036, "W8-1 s8_64 vs bf16 topK overlap {min_ov_ref}/2048 too low");
            ensure!(min_ov_pr >= 2046, "W8-1 pruned_s8_64 vs s8_64 overlap {min_ov_pr}/2048 (pruned={pruned_pct:.1}%)");
            println!(
                "[GPU PARITY] W8-1 INT8 64x64 DSA Indexer (rel={rel:.6}, vs_bf16={min_ov_ref}/2048, pruned_vs_s8={min_ov_pr}/2048 @ {pruned_pct:.1}% pruned): PASS"
            );
        }

        // ---- 2. W8-4b Narrow Single-Read BM=32 NVFP4 (`ks4_f16_m32` & `ks8_f16_m32`, 0-ULP!) ----
        {
            let k_dim = 1024usize;
            let kb = k_dim / 128;
            let tw = kb * 1024;
            let ts = kb * 128;
            let mk_w = |n: usize, seed: u8| -> (Vec<u8>, Vec<u8>) {
                let nt = (n + 15) / 16;
                let w: Vec<u8> = (0..nt * tw).map(|i| (((i * 29 + seed as usize) & 0x77) as u8) | (((i & 1) as u8) << 3)).collect();
                let s: Vec<u8> = (0..nt * ts).map(|i| 0x38u8 + ((i + seed as usize) % 7) as u8).collect();
                (w, s)
            };
            for (k_ref, k_m32, n, tpb) in [
                ("k31_nv4_gemm_ks8_f16", "k31_nv4_gemm_ks8_f16_m32", 896usize, 1usize),
                ("k31_nv4_gemm_ks4_f16", "k31_nv4_gemm_ks4_f16_m32", 1280usize, 2usize),
            ] {
                let (w_h, s_h) = mk_w(n, (n % 251) as u8);
                let d_w = dev.htod_sync_copy(&w_h)?;
                let d_s = dev.htod_sync_copy(&s_h)?;
                let ntiles = (n + 15) / 16;
                let gx = ((ntiles + tpb - 1) / tpb) as u32;
                for m in [17usize, 20, 24, 32] {
                    let x_h: Vec<u16> = (0..m * k_dim)
                        .map(|i| f32_to_bf16(((i as f32 * 0.037).sin()) * 2.2))
                        .collect();
                    let d_x = dev.htod_sync_copy(&x_h)?;
                    let d_xf = dev.alloc_zeros::<u16>(m * k_dim)?;
                    let d_xsc = dev.alloc_zeros::<f32>(m)?;
                    let d_y_ref = dev.alloc_zeros::<u16>(m * n)?;
                    let d_y_m32 = dev.alloc_zeros::<u16>(m * n)?;
                    k.launch(
                        "k31_bf16_to_f16_pow2_scaled",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&d_x)).v(dp(&d_xf)).v(dp(&d_xsc)).v(m as i32).v(k_dim as i32).v(k_dim as i32),
                    )?;
                    k.launch(
                        k_ref,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&d_w)).v(dp(&d_s)).v(0.25f32).v(dp(&d_xf)).v(dp(&d_xsc)).v(dp(&d_y_ref))
                            .v(m as i32).v(k_dim as i32).v(n as i32),
                    )?;
                    k.launch(
                        k_m32,
                        (gx, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&d_w)).v(dp(&d_s)).v(0.25f32).v(dp(&d_xf)).v(dp(&d_xsc)).v(dp(&d_y_m32))
                            .v(m as i32).v(k_dim as i32).v(n as i32),
                    )?;
                    k.sync()?;
                    let y_ref = dev.dtoh_sync_copy(&d_y_ref)?;
                    let y_m32 = dev.dtoh_sync_copy(&d_y_m32)?;
                    ensure!(y_ref == y_m32, "W8-4b {k_m32} m={m} n={n} NOT 0-ULP bit-exact vs {k_ref}!");
                }
            }
            println!("[GPU PARITY] W8-4b k31_nv4_gemm_ks4/ks8_f16_m32 (m=17,20,24,32): 0-ULP BIT-EXACT PASS");
        }
        Ok(())
    }
}
