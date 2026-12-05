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
use crate::kimi31::config::{CoreView, Kimi31Config};
use crate::kimi31::dspark::{DsparkProposal, DsparkState, DsparkWeights};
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

pub struct GpuModel {
    pub dev: Arc<CudaDevice>,
    pub k: &'static Kimi31Kernels,
    pub cfg: Kimi31Config,
    pub weights: Kimi31Weights,
    pub scratch: Scratch,
    pub vision: Option<MoonViTTower>,
    pub dspark: Option<DsparkWeights>,
    pub tp: Option<TpRank>,
    pub graphs: DecodeGraphCache,
}

impl GpuModel {
    pub fn load_rank(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: Option<Rank>,
        requested_view: Option<CoreView>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let k = Kimi31Kernels::global(dev)?;
        let pack = Kimi31Pack::open(dir, requested_view)?;
        let cfg = pack.cfg.clone();
        let rank = match rank {
            Some(r) => r,
            None => Rank::new(0, 1, &cfg)?,
        };
        let vision = if rank.rank == 0 { MoonViTTower::load(&pack)? } else { None };
        let weights = Kimi31Weights::load(&pack, dev, rank.clone())?;
        // Arm GB10 L2 persisting cache window on the hot embed/residual stream (matches flint/ling32).
        let l2_armed = crate::l2_pin::init_persisting_l2(dev);
        if l2_armed > 0 {
            let _ = crate::l2_pin::pin_stream_window(k.stream, dp(&weights.embed_tokens), l2_armed, 1.0);
        }
        let scratch = Scratch::alloc(dev, &cfg, &rank, DEFAULT_PREFILL_CHUNK, max_seq_len)?;
        let graphs_on = !crate::opts::on(crate::opt!("no-decode-graphs"));
        Ok(Self {
            dev: dev.clone(),
            k,
            cfg,
            weights,
            scratch,
            vision,
            dspark: None,
            tp: None,
            graphs: DecodeGraphCache::new(graphs_on),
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
        // enabling zero-RDMA Rank-0 Top-256 Shortlist Markov (~40 us for all 7 steps!).
        if self.weights.rank.rank == 0 && w.markov_w2_full_bf16.is_none() {
            self.materialize_dspark_markov_w2_full(dir, &mut w)?;
        }
        if self.weights.rank.rank == 0 {
            crate::boot_report::notice(&format!(
                "kimi31 DSpark loaded from {} in {:.2}s (fmt={}, layers={}, block={}, swa={}, markov_r={}, causal={}, taps={:?}, rank0_shortlist={})",
                dir.display(),
                t0.elapsed().as_secs_f64(),
                if w.is_exl3 { "exl3-k6" } else { "bf16" },
                w.cfg.num_hidden_layers,
                w.cfg.block_size,
                w.cfg.sliding_window,
                w.cfg.markov_rank,
                w.cfg.is_causal,
                w.cfg.aux_hidden_state_layer_ids,
                w.markov_w2_full_bf16.is_some(),
            ));
        }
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
            st.dspark = Some(DsparkState::alloc(&self.dev, dw, self.weights.rank.vocab_local())?);
        }
        Ok(st)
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
        ensure!(!tokens.is_empty() && tokens.len() <= self.scratch.max_m);
        ensure!(state.seq_len + tokens.len() <= state.max_seq_len, "sequence exceeds max_seq_len");
        let m = tokens.len();
        let topk_k = topk_k.clamp(1, 64);
        let has_post_mask = penalties.is_some() || schema_mask.is_some();

        // Thermal governor pacing (every decode/prefill step on every rank — GB10 safety!)
        crate::thermal::pace();

        // Upload token IDs & positions into fixed persistent scratch buffers (graph-safe!)
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i) as i32).collect();
        let len_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i + 1) as i32).collect();
        self.dev.htod_sync_copy_into(&ids_i32, &mut self.scratch.token_ids.slice_mut(0..m))?;
        self.dev.htod_sync_copy_into(&pos_i32, &mut self.scratch.cache_pos.slice_mut(0..m))?;
        self.dev.htod_sync_copy_into(&len_i32, &mut self.scratch.kv_lens.slice_mut(0..m))?;

        let score_bound = if m == 1 {
            graph::score_bucket(state.seq_len + 1, self.scratch.max_score_stride)
        } else {
            (state.seq_len + m).min(self.scratch.max_score_stride).max(1)
        };

        let mut ran_graph = false;
        if m == 1 && !state.kda.is_empty() {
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
                self.launch_forward_body(state, 1, score_bound, topk_k, true, false, !has_post_mask)
            });
            self.graphs = graphs;
            ran_graph = res?;
        }
        if !ran_graph {
            self.launch_forward_body(state, m, score_bound, topk_k, false, false, !has_post_mask)?;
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

        self.k.sync()?;
        let pos_start = state.seq_len;
        state.seq_len += m;
        if self.dspark.is_some() {
            self.dspark_ingest_taps(state, pos_start, m)?;
        }

        // Read back local top-K candidates and reduce across TP ranks
        let cands = if topk_k == 1 {
            let local_val = self.dev.dtoh_sync_copy(&self.scratch.argmax_val)?[0];
            let local_idx = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?[0];
            if let Some(ref tp) = self.tp {
                tp.reduce_topk(&[local_val], &[local_idx])?
            } else {
                vec![(local_idx as u32, local_val)]
            }
        } else {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
            let local_vals = &local_vals_all[..topk_k];
            let local_idxs = &local_idxs_all[..topk_k];
            if let Some(ref tp) = self.tp {
                tp.reduce_topk(local_vals, local_idxs)?
            } else {
                let mut out: Vec<(u32, f32)> = (0..topk_k)
                    .map(|i| (local_idxs[i] as u32, local_vals[i]))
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

        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i) as i32).collect();
        let len_i32: Vec<i32> = (0..m).map(|i| (state.seq_len + i + 1) as i32).collect();
        self.dev.htod_sync_copy_into(&ids_i32, &mut self.scratch.token_ids.slice_mut(0..m))?;
        self.dev.htod_sync_copy_into(&pos_i32, &mut self.scratch.cache_pos.slice_mut(0..m))?;
        self.dev.htod_sync_copy_into(&len_i32, &mut self.scratch.kv_lens.slice_mut(0..m))?;

        let score_bound = graph::score_bucket(state.seq_len + m, self.scratch.max_score_stride);
        let mut ran_graph = false;
        if !state.kda.is_empty() {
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
                self.launch_forward_body(state, m, score_bound, topk_k, true, true, !has_post_mask)
            });
            self.graphs = graphs;
            ran_graph = res?;
        }
        if !ran_graph {
            self.launch_forward_body(state, m, score_bound, topk_k, false, true, !has_post_mask)?;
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
        self.k.sync()?;
        state.seq_len += m;

        if topk_k == 1 {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.argmax_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.argmax_idx)?;
            let local_vals = &local_vals_all[..m];
            let local_idxs = &local_idxs_all[..m];
            let winners = if let Some(ref tp) = self.tp {
                tp.reduce_argmax_batch(local_vals, local_idxs)?
            } else {
                local_idxs.iter().map(|&i| i as u32).collect()
            };
            Ok(winners.into_iter().map(|id| vec![(id, 0.0f32)]).collect())
        } else {
            let local_vals_all = self.dev.dtoh_sync_copy(&self.scratch.topk_val)?;
            let local_idxs_all = self.dev.dtoh_sync_copy(&self.scratch.topk_idx)?;
            let need = m * topk_k;
            let local_vals = &local_vals_all[..need];
            let local_idxs = &local_idxs_all[..need];
            if let Some(ref tp) = self.tp {
                tp.reduce_topk_batch(local_vals, local_idxs, m, topk_k)
            } else {
                let mut rows = Vec::with_capacity(m);
                for row in 0..m {
                    let off = row * topk_k;
                    let mut out: Vec<(u32, f32)> = (0..topk_k)
                        .map(|i| (local_idxs[off + i] as u32, local_vals[off + i]))
                        .filter(|&(_, v)| v.is_finite() && v > -1e29)
                        .collect();
                    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    rows.push(out);
                }
                Ok(rows)
            }
        }
    }

    pub fn forward_verify(&mut self, state: &mut SeqState, tokens: &[u32]) -> Result<Vec<u32>> {
        let rows = self.forward_verify_topk(state, tokens, 1)?;
        Ok(rows.into_iter().map(|r| r[0].0).collect())
    }

    /// Commit `kept` (`1..=total`) tokens from the immediately preceding `forward_verify`:
    ///   - `kept == total` (100% draft acceptance): zero-cost no-op!
    ///   - `kept < total`: restores all 69 KDA layers to post-step `kept - 1` via 0-ULP SMEM rank-1 replay
    ///     in one launch (`~0.15 ms`, zero host sync!) and rewinds `state.seq_len`.
    pub fn commit_verify(&mut self, state: &mut SeqState, kept: usize, total: usize) -> Result<()> {
        ensure!(kept >= 1 && kept <= total && total <= state::MAX_VERIFY, "commit_verify invalid kept={kept} total={total}");
        if kept < total {
            state.rollback_kda(self.k, kept - 1)?;
            state.seq_len -= total - kept;
        }
        if self.dspark.is_some() {
            let pos_start = state.seq_len - kept;
            self.dspark_ingest_taps(state, pos_start, kept)?;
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
            self.dev
                .htod_sync_copy_into(&[pos_start as i32], &mut ds.ingest_pos_dev)?;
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
            let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
            let ran_graph = graphs.try_run(stream, key, || k_ref.sync(), || {
                self.launch_dspark_ingest_body(state, count)
            });
            self.graphs = graphs;
            if !ran_graph? {
                self.launch_dspark_ingest_body(state, count)?;
            }
        } else {
            self.launch_dspark_ingest_body(state, count)?;
        }
        if let Some(ref mut ds) = state.dspark {
            ds.ctx_len = pos_start + count;
        }
        Ok(())
    }

    /// 100% CUDA-Graph-capturable DSpark tap ingestion reading `pos_start` from `ds.ingest_pos_dev`.
    fn launch_dspark_ingest_body(&self, state: &SeqState, count: usize) -> Result<()> {
        let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) else {
            return Ok(());
        };
        let h = dw.cfg.hidden_size;
        let eps = dw.cfg.rms_norm_eps;
        let win = dw.cfg.sliding_window;
        let kv_h = dw.kv_heads_local;
        let hd = dw.cfg.head_dim;

        // 1. Column-sharded fc: [count, 5*H] -> slice [count, fc_in_local] -> fc -> AllReduce -> hidden_norm -> th_bf16
        let fc_in_ptr = if self.weights.rank.world > 1 {
            let tot = count * dw.fc_in_local;
            self.k.launch(
                "k31_dspark_slice_cols_bf16",
                (((tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ds.taps_bf16))
                    .v(dp(&ds.fc_in_slice))
                    .v(count as i32)
                    .v((dw.cfg.n_taps() * h) as i32)
                    .v(dw.fc_in_start as i32)
                    .v(dw.fc_in_local as i32),
            )?;
            dp(&ds.fc_in_slice)
        } else {
            dp(&ds.taps_bf16)
        };
        self.run_linear(&dw.fc, fc_in_ptr, dp(&self.scratch.delta_bf16), count)?;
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

        // 2. Project K & V into each draft layer's 2048-slot ring buffer (ptr-based, graph-safe!)
        let kv_tot = count * kv_h * hd;
        for (l, layer) in dw.layers.iter().enumerate() {
            self.run_linear(&layer.k_proj, dp(&ds.th_bf16), dp(&ds.k_tmp), count)?;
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
            self.run_linear(&layer.v_proj, dp(&ds.th_bf16), dp(&ds.v_tmp), count)?;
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

        let (b, mask_id, ctx_len, ds_state_id) = {
            let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) else {
                anyhow::bail!("dspark_propose called without DSpark drafter attached");
            };
            (dw.cfg.block_size, dw.cfg.mask_token_id, ds.ctx_len, dp(&ds.hidden))
        };

        // Upload fixed-address inputs for static CUDA graph replay (block_ids [7] + ctx_len_dev [1])
        let mut block_ids = vec![mask_id as i32; b];
        block_ids[0] = anchor_token as i32;
        self.dev.htod_sync_copy_into(&block_ids, &mut self.scratch.token_ids.slice_mut(0..b))?;
        if let Some(ref mut ds) = state.dspark {
            self.dev.htod_sync_copy_into(&[ctx_len as i32], &mut ds.ctx_len_dev)?;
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
        let mut graphs = std::mem::replace(&mut self.graphs, DecodeGraphCache::new(false));
        let ran_graph = graphs.try_run(stream, key, || k_ref.sync(), || {
            self.launch_dspark_backbone_and_topk(state, K_BASE_LOCAL)
        });
        self.graphs = graphs;
        if !ran_graph? {
            self.launch_dspark_backbone_and_topk(state, K_BASE_LOCAL)?;
        }
        self.k.sync()?;

        // 2. ONE batched RDMA top-64 merge across all 7 slots (28 KiB total -> up to 512 global cands/slot!)
        let (lvals, lidxs) = {
            let ds = state.dspark.as_ref().expect("dspark state");
            (
                self.dev.dtoh_sync_copy(&ds.topk_val)?,
                self.dev.dtoh_sync_copy(&ds.topk_idx)?,
            )
        };
        let base_cands: Vec<Vec<(u32, f32)>> = if let Some(ref tp) = self.tp {
            tp.reduce_topk_batch(&lvals, &lidxs, b, K_BASE_LOCAL)?
        } else {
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
        let w2_full = dw
            .markov_w2_full_bf16
            .as_ref()
            .expect("rank 0 markov_w2_full_bf16 materialized");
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

        self.dev.htod_sync_copy_into(&packed_ids, &mut ds.markov_ids)?;
        self.dev.htod_sync_copy_into(&packed_base, &mut ds.markov_base)?;
        self.dev.htod_sync_copy_into(&packed_counts, &mut ds.markov_counts)?;
        self.dev.htod_sync_copy_into(&k_lens, &mut ds.markov_k_lens)?;
        self.dev.htod_sync_copy_into(&u_rand, &mut ds.markov_u_rand)?;

        self.k.launch(
            "k31_dspark_markov_chain_rank0_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(w2_full))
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

        // 2. 5 dense Qwen3-DFlash decoder layers (graph-safe *_ptr kernels reading ds.ctx_len_dev!)
        let bh_grid = (((b * h + 255) / 256) as u32, 1, 1);
        let bi_grid = (((b * dw.inter_local + 255) / 256) as u32, 1, 1);
        for (l, layer) in dw.layers.iter().enumerate() {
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
                (64, 1, 1),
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
            self.run_linear(&layer.gate_proj, dp(&ds.norm_out), dp(&ds.mlp_gate), b)?;
            self.run_linear(&layer.up_proj, dp(&ds.norm_out), dp(&ds.mlp_up), b)?;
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

        // 3. Final RMSNorm -> target's vocab-sharded lm_head -> 7-row top-64 extraction!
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
    fn launch_forward_body(
        &self,
        state: &SeqState,
        m: usize,
        score_bound: usize,
        topk_k: usize,
        capturing: bool,
        verify_mode: bool,
        extract_logits: bool,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let blk_sz = self.cfg.attn_res_block_size;
        let max_blks = self.cfg.num_residual_blocks();

        // 1. Vocab-sharded embedding gather -> delta_bf16 + AllReduce if TP > 1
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
        self.allreduce_delta(m)?;

        // 2. 93 Transformer layers (69 KDA + 24 DSA, Block AttnRes, L0 dense + L1..92 Latent MoE)
        let mut delta_mode: i32 = 2; // REPLACE at layer 0
        for l in 0..self.cfg.num_hidden_layers {
            if m > 1 && !capturing && l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || self.k.sync())?;
            }
            let committed = (l + blk_sz - 1) / blk_sz; // ceil(l / 12)
            let boundary = l % blk_sz == 0;
            let write_idx = if boundary { (l / blk_sz) as i32 } else { -1 };

            // 2a. Pre-Attention Block AttnRes mix + input_layernorm
            self.run_attnres(
                &self.weights.layers[l].pre_attn_res,
                m,
                h,
                max_blks,
                delta_mode,
                write_idx,
                committed as i32,
                eps,
            )?;

            // 2b. Attention (KDA or Gated NoPE MLA + Lightning Indexer) -> delta_bf16 + AllReduce
            match &self.weights.layers[l].attn {
                AttentionWeights::Kda(kw) => {
                    let slot = self.cfg.kda_slot(l).expect("kda slot");
                    self.run_kda(kw, state, slot, m, verify_mode)?;
                }
                AttentionWeights::Dsa(dw) => {
                    let slot = self.cfg.dsa_slot(l).expect("dsa slot");
                    self.run_dsa(dw, &state.dsa[slot], m, score_bound)?;
                }
            }
            self.allreduce_delta(m)?;

            // 2c. Pre-MLP Block AttnRes mix + post_attention_layernorm
            let att_mode = if boundary { 2 } else { 1 }; // REPLACE right after block commit, else ADD
            let att_sources = (committed + usize::from(boundary)) as i32;
            self.run_attnres(
                &self.weights.layers[l].pre_mlp_res,
                m,
                h,
                max_blks,
                att_mode,
                -1,
                att_sources,
                eps,
            )?;

            // 2d. MLP (L0 dense or L1..92 Latent MoE + Shared) -> delta_bf16
            match &self.weights.layers[l].mlp {
                MlpWeights::Dense(dw) => {
                    self.run_linear(&dw.gate_proj, dp(&self.scratch.norm_out), dp(&self.scratch.mlp_gate), m)?;
                    self.run_linear(&dw.up_proj, dp(&self.scratch.norm_out), dp(&self.scratch.mlp_up), m)?;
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
                    self.allreduce_delta(m)?;
                }
                MlpWeights::LatentMoe(mw) => {
                    self.run_latent_moe(mw, m)?;
                }
            }
            // DSpark tap capture (CUDA-graph safe!): record res_prefix + delta_bf16 after layers {75, 79, 83, 87, 91}
            if let (Some(ref dw), Some(ref ds)) = (&self.dspark, &state.dspark) {
                if let Some(tap_idx) = dw.cfg.tap_slot_for_target_layer(l) {
                    ds.record_tap(self.k, dp(&self.scratch.res_prefix), dp(&self.scratch.delta_bf16), m, h, tap_idx)?;
                }
            }
            delta_mode = 1; // ADD for subsequent layers
        }

        // 3. Final Block AttnRes mix (all 8 blocks + final prefix) + model.norm
        self.run_attnres(
            &self.weights.output_res,
            m,
            h,
            max_blks,
            1, // ADD final MLP delta
            -1,
            max_blks as i32,
            eps,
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
        self.k.launch(
            "k31_attnres_mix_norm",
            (m as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.res_prefix))
                .v(dp(&self.scratch.delta_bf16))
                .v(dp(&self.scratch.res_blocks))
                .v(dp(&pair.score_w))
                .v(dp(&pair.out_norm))
                .v(dp(&self.scratch.norm_out))
                .v(m as i32)
                .v(h as i32)
                .v(max_blks as i32)
                .v(delta_mode)
                .v(write_idx)
                .v(sources)
                .v(eps),
        )
    }

    fn run_linear(&self, w: &LinearWeight, x_ptr: u64, y_ptr: u64, m: usize) -> Result<()> {
        self.run_linear_on(
            self.k.stream,
            w,
            x_ptr,
            y_ptr,
            m,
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

    fn run_kda(&self, w: &KdaLayerWeights, state: &SeqState, slot: usize, m: usize, save_snaps: bool) -> Result<()> {
        let st = &state.kda[slot];
        let h_loc = self.weights.rank.local_heads();
        let c = h_loc * 128;
        let x_ptr = dp(&self.scratch.norm_out);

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
            self.run_linear(&w.q_proj, x_ptr, dp(&self.scratch.kda_q), m)?;
            self.run_linear(&w.k_proj, x_ptr, dp(&self.scratch.kda_k), m)?;
            self.run_linear(&w.v_proj, x_ptr, dp(&self.scratch.kda_v), m)?;
            self.run_linear(&w.g_proj, x_ptr, dp(&self.scratch.kda_g), m)?;
            self.run_linear(&w.f_a_proj, x_ptr, dp(&self.scratch.kda_fa), m)?;
        }
        self.run_linear(&w.f_b_proj, dp(&self.scratch.kda_fa), dp(&self.scratch.kda_fb), m)?;
        self.run_linear(&w.b_proj, x_ptr, dp(&self.scratch.kda_beta), m)?;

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

        self.run_linear(&w.o_proj, dp(&self.scratch.kda_out), dp(&self.scratch.delta_bf16), m)
    }

    fn run_dsa(&self, w: &DsaLayerWeights, cache: &state::DsaLayerCache, m: usize, max_kv_len: usize) -> Result<()> {
        let h_loc = self.weights.rank.local_heads();
        let x_ptr = dp(&self.scratch.norm_out);

        // 1. Q LoRA (`q_a_proj -> q_a_layernorm -> q_b_proj`), KV latent (`kv_a_proj`), output gate (`g_proj`)
        // Note: KimiRMSNorm defaults to eps=1e-6 for q_a_layernorm & kv_a_layernorm (modeling_kimi_linear.py:368,383)
        self.run_linear(&w.q_a_proj, x_ptr, dp(&self.scratch.dsa_qa), m)?;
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
        self.run_linear(&w.q_b_proj, dp(&self.scratch.dsa_qa_norm), dp(&self.scratch.dsa_qb), m)?;
        self.run_linear(&w.kv_a_proj, x_ptr, dp(&self.scratch.dsa_kva), m)?;
        self.run_linear(&w.g_proj, x_ptr, dp(&self.scratch.dsa_g), m)?;

        // 2. Write compressed NoPE MLA KV cache (BF16 [576] or lossless BF12 [864] + kv_base)
        if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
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
                    .v(dp(&self.scratch.cache_pos))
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
                    .v(dp(&self.scratch.cache_pos))
                    .v(m as i32)
                    .v(w.kv_a_proj.out_features() as i32)
                    .v(1e-6f32),
            )?;
        }

        // 3. Lightning Indexer: ALWAYS populate idx_k_cache (`idx_wk` + `k31_dsa_indexer_prep`) so long contexts
        //    (> 2048) stay exact, but skip dead `idx_wq_b` (302 MB/step!), `idx_weights_proj`, and `indexer_score`
        //    whenever `max_kv_len <= index_topk` (2048) because `select_topk` takes the exact all-keys fast path!
        let need_indexer_scores = max_kv_len > self.cfg.dsa.index_topk;
        self.run_linear(&w.idx_wk, x_ptr, dp(&self.scratch.idx_k_raw), m)?;
        if need_indexer_scores {
            self.run_linear(&w.idx_wq_b, dp(&self.scratch.dsa_qa_norm), dp(&self.scratch.idx_q), m)?;
            self.run_linear(&w.idx_weights_proj, x_ptr, dp(&self.scratch.idx_hw), m)?;
        }
        self.k.launch(
            "k31_dsa_indexer_prep",
            (m as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.idx_k_raw))
                .v(dp(&w.idx_k_norm_w))
                .v(dp(&w.idx_k_norm_b))
                .v(dp(&cache.idx_k_cache))
                .v(dp(&self.scratch.idx_hw))
                .v(dp(&self.scratch.cache_pos))
                .v(m as i32)
                .v(self.cfg.rms_norm_eps),
        )?;
        if need_indexer_scores {
            let score_grid_x = ((max_kv_len.min(self.scratch.max_score_stride) + 3) / 4).max(1) as u32;
            self.k.launch(
                "k31_dsa_indexer_score",
                (score_grid_x, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.scratch.idx_q))
                    .v(dp(&self.scratch.idx_hw))
                    .v(dp(&cache.idx_k_cache))
                    .v(dp(&self.scratch.kv_lens))
                    .v(dp(&self.scratch.idx_scores))
                    .v(m as i32)
                    .v(self.scratch.max_score_stride as i32),
            )?;
        }
        self.k.launch(
            "k31_dsa_select_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.idx_scores))
                .v(dp(&self.scratch.kv_lens))
                .v(dp(&self.scratch.idx_sel))
                .v(dp(&self.scratch.idx_cnt))
                .v(m as i32)
                .v(self.scratch.max_score_stride as i32)
                .v(self.cfg.dsa.index_topk as i32),
        )?;

        // 4. Weight-stationary Q_nope absorb + 12-head shared-KV split-KV FlashMLA + coalesced W_uv + o_proj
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
        let scale = (self.cfg.qk_head_dim() as f32).powf(-0.5);
        if h_loc % 12 == 0 {
            let split_k: usize = if m <= 16 { 16 } else { 4 };
            if let (Some(ref kv12), Some(ref kvb)) = (&cache.kv_cache_bf12, &cache.kv_base) {
                self.k.launch(
                    "k31_dsa_sparse_attn_mh_split_bf12",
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
                    "k31_dsa_sparse_attn_mh_split",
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
        self.run_linear(&w.o_proj, dp(&self.scratch.dsa_attn_out), dp(&self.scratch.delta_bf16), m)
    }

    fn run_latent_moe(&self, w: &LatentMoeWeights, m: usize) -> Result<()> {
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
        self.run_linear_on(
            self.k.aux_stream,
            &w.shared_gate,
            x_ptr,
            dp(&self.scratch.mlp_gate),
            m,
            &self.scratch.shared_exl3_a_h128,
            &self.scratch.shared_exl3_c_raw,
        )?;
        self.run_linear_on(
            self.k.aux_stream,
            &w.shared_up,
            x_ptr,
            dp(&self.scratch.mlp_up),
            m,
            &self.scratch.shared_exl3_a_h128,
            &self.scratch.shared_exl3_c_raw,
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

        // Latent down-projection (`7168/W -> 3584`, NO norm before experts per modeling_kimi_linear.py:822!)
        self.run_linear(&w.routed_down, moe_in_ptr, lat_ptr, m)?;

        // Router logits `[M, 896]` partial sum on local K-slice `[ru0, ru0 + ru_local)`
        if m > 8 && (ru_local & 7) == 0 {
            self.k.launch(
                "k31_bf16_gemm_m16",
                (((self.cfg.num_experts + 3) / 4) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(moe_in_ptr)
                    .v(dp(&w.gate_w))
                    .v(rtr_ptr)
                    .v(m as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(ru_local as i32),
            )?;
        } else if m > 1 && (ru_local & 7) == 0 {
            self.k.launch(
                "k31_bf16_gemm_m8",
                (((self.cfg.num_experts + 3) / 4) as u32, ((m + 7) / 8) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(moe_in_ptr)
                    .v(dp(&w.gate_w))
                    .v(rtr_ptr)
                    .v(m as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(ru_local as i32),
            )?;
        } else {
            self.k.launch(
                "k31_bf16_gemm",
                (((self.cfg.num_experts + 3) / 4) as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(moe_in_ptr)
                    .v(dp(&w.gate_w))
                    .v(rtr_ptr)
                    .v(m as i32)
                    .v(self.cfg.num_experts as i32)
                    .v(ru_local as i32),
            )?;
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
        }

        // 4. EP AllReduce in 3584-dim latent space BEFORE routed_expert_norm (modeling_kimi_linear.py:829-832)!
        let n_lat = m * d_lat;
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
        let up_in_ptr = if self.cfg.latent_moe_use_norm {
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
        };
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
        self.allreduce_delta(m)
    }

    fn allreduce_delta(&self, m: usize) -> Result<()> {
        self.allreduce_bf16_n(&self.scratch.delta_bf16, m * self.cfg.hidden_size)
    }

    fn allreduce_bf16_n(&self, buf: &cudarc::driver::CudaSlice<u16>, n: usize) -> Result<()> {
        let Some(ref tp) = self.tp else {
            return Ok(());
        };
        if tp.xport.world <= 1 || n == 0 {
            return Ok(());
        }
        // Fast path: native BF16-in / BF16-out 1-RTT dual-rail PDL AllReduce directly on compute_stream!
        if tp.xport.all_reduce_bf16(self.k.stream, buf, n)? {
            return Ok(());
        }
        let buf_ptr = dp(buf);
        self.k.launch(
            "k31_bf16_to_f32",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(buf_ptr)
                .v(dp(&self.scratch.allreduce_f32))
                .v(n as i32),
        )?;
        tp.xport.all_reduce_f32(self.k.stream, &self.scratch.allreduce_f32, n)?;
        self.k.launch(
            "k31_f32_to_bf16",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.allreduce_f32))
                .v(buf_ptr)
                .v(n as i32),
        )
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
