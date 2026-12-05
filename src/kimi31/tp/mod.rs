//! `kimi31::tp` — Velo-Fabric TP=1/2/4/8 support for `moonshotai/Kimi-K3.1-Pro`.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use self::xport::Xport;
use anyhow::{bail, ensure, Result};
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

/// Control-plane op broadcast by rank 0 (head, e.g. `.18`) to peer workers (`.11`–`.17`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Op {
    Reset,
    ForwardChunk {
        tokens: Vec<u32>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    },
    /// Speculative multi-token verify (`M = 1..=16`): runs full forward saving per-step KDA
    /// snapshots and returns greedy argmax (`topk_k=1`) or top-K candidates (`topk_k=64`) for all `M` rows.
    Verify {
        tokens: Vec<u32>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    },
    /// Commit `kept` (`1..=total`) verified tokens; if `kept < total`, rolls back KDA state to
    /// snapshot `kept - 1` and rewinds `state.seq_len` in ~0.25 ms (zero replay!).
    CommitVerify {
        kept: usize,
        total: usize,
    },
    /// Run one DSpark block-parallel + sequential Markov draft step from `anchor`.
    /// When `sample` is `Some`, uses probabilistic top-64 drafting synchronized via `sample.seed`.
    DsparkPropose {
        anchor: u32,
        #[serde(default)]
        sample: Option<crate::kimi31::serve::sample::DsparkSampleCfg>,
    },
    /// Lockstep multi-turn prefix cache snapshot save into `slot`.
    SavePrefix {
        slot: usize,
    },
    /// Lockstep multi-turn prefix cache snapshot restore from `slot`.
    RestorePrefix {
        slot: usize,
    },
    /// Lockstep UMA-pressure eviction of prefix cache `slots` + GPU/host pool trim.
    EvictPrefix {
        slots: Vec<usize>,
    },
    Shutdown,
}

fn default_topk_k() -> usize {
    1
}

/// Active TP rank handle attached to `GpuModel`.
pub struct TpRank {
    pub xport: Xport,
    streams: Option<Vec<TcpStream>>,
    argmax_buf: std::sync::Mutex<cudarc::driver::CudaSlice<f32>>,
}

impl TpRank {
    pub fn new(dev: &Arc<CudaDevice>, xport: Xport, streams: Option<Vec<TcpStream>>) -> Result<Self> {
        let cap = xport.world * crate::kimi31::model::state::MAX_VERIFY * 64 * 2;
        let argmax_buf = std::sync::Mutex::new(dev.alloc_zeros::<f32>(cap)?);
        Ok(Self { xport, streams, argmax_buf })
    }

    /// Non-blocking liveness probe across all worker TCP control streams (used by `/health`).
    pub fn workers_alive(&self) -> bool {
        let Some(ref streams) = self.streams else {
            return true;
        };
        for s in streams {
            let _ = s.set_nonblocking(true);
            let mut b = [0u8; 1];
            let alive = match s.peek(&mut b) {
                Ok(0) => false, // EOF: worker disconnected
                Ok(_) => true,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => true,
                Err(_) => false,
            };
            let _ = s.set_nonblocking(false);
            if !alive {
                return false;
            }
        }
        true
    }

    /// Broadcast one lockstep op from head (rank 0) to all worker ranks.
    pub fn broadcast_op(&mut self, op: &Op) -> Result<()> {
        let Some(ref mut streams) = self.streams else {
            return Ok(());
        };
        let payload = serde_json::to_vec(op)?;
        let len = (payload.len() as u32).to_le_bytes();
        for s in streams.iter_mut() {
            s.write_all(&len)?;
            s.write_all(&payload)?;
        }
        Ok(())
    }

    /// Receive one lockstep op on a worker rank.
    pub fn recv_op(stream: &mut TcpStream) -> Result<Op> {
        let mut lb = [0u8; 4];
        stream.read_exact(&mut lb)?;
        let len = u32::from_le_bytes(lb) as usize;
        ensure!(len < 64 * 1024 * 1024, "kimi31 tp op frame too large: {len}");
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf)?;
        Ok(serde_json::from_slice(&buf)?)
    }

    /// Global vocab-parallel argmax across all TP ranks via Velo-Fabric AllReduce on a tiny `2 * world` F32 slot.
    pub fn reduce_argmax(&self, local_val: f32, local_idx: u32) -> Result<u32> {
        let cands = self.reduce_topk(&[local_val], &[local_idx as i32])?;
        Ok(cands[0].0)
    }

    /// Global vocab-parallel top-K gather across all TP ranks (`k` in `1..=64`):
    /// packs each rank's `(val, bits(id))` into a `world * k * 2` F32 buffer, reduces via Velo-Fabric
    /// RDMA (4 KiB max at TP=8, K=64!), and returns all `world * k` `(token_id, logit)` pairs sorted descending.
    pub fn reduce_topk(&self, local_vals: &[f32], local_idxs: &[i32]) -> Result<Vec<(u32, f32)>> {
        let k = local_vals.len().min(local_idxs.len()).min(64);
        ensure!(k >= 1, "reduce_topk requires k >= 1");
        let w = self.xport.world;
        if w <= 1 {
            let mut out: Vec<(u32, f32)> = (0..k).map(|i| (local_idxs[i] as u32, local_vals[i])).collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return Ok(out);
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let total_f32 = w * k * 2;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * k * 2;
        for i in 0..k {
            host[base + i * 2] = local_vals[i];
            host[base + i * 2 + 1] = f32::from_bits(local_idxs[i] as u32);
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let reduced = &reduced_all[..total_f32];
        let mut out = Vec::with_capacity(w * k);
        for r in 0..w {
            let rb = r * k * 2;
            for i in 0..k {
                let v = reduced[rb + i * 2];
                let id = reduced[rb + i * 2 + 1].to_bits();
                if v.is_finite() && v > -1e29 {
                    out.push((id, v));
                }
            }
        }
        if out.is_empty() {
            bail!("kimi31 reduce_topk: all ranks returned non-finite logits");
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Global vocab-parallel greedy argmax across `M` rows (`1..=64`) in ONE RDMA AllReduce!
    /// Used by speculative verification (`suffix_draft` / future drafters) to verify up to 16 rows
    /// in a single 1 KiB RDMA exchange.
    pub fn reduce_argmax_batch(&self, local_vals: &[f32], local_idxs: &[i32]) -> Result<Vec<u32>> {
        let m = local_vals.len();
        ensure!(m >= 1 && m <= 64 && local_idxs.len() == m, "reduce_argmax_batch invalid m={m}");
        let w = self.xport.world;
        if w <= 1 {
            return Ok(local_idxs.iter().map(|&i| i as u32).collect());
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let total_f32 = w * m * 2;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * m * 2;
        for row in 0..m {
            host[base + row * 2] = local_vals[row];
            host[base + row * 2 + 1] = f32::from_bits(local_idxs[row] as u32);
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let mut winners = Vec::with_capacity(m);
        for row in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for r in 0..w {
                let off = (r * m + row) * 2;
                let v = reduced_all[off];
                let id = reduced_all[off + 1].to_bits();
                if v > best_v || (v == best_v && id < best_id) {
                    best_v = v;
                    best_id = id;
                }
            }
            winners.push(best_id);
        }
        Ok(winners)
    }

    /// Global vocab-parallel top-K gather across `M` verify rows (`1..=MAX_VERIFY`, `k <= 64`) in ONE RDMA AllReduce!
    /// At TP=8, M=16, K=64 this is a single 64 KiB exchange (~20 us) returning `M` descending candidate lists.
    pub fn reduce_topk_batch(
        &self,
        local_vals: &[f32],
        local_idxs: &[i32],
        m: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let k = k.clamp(1, 64);
        ensure!(
            m >= 1 && m <= crate::kimi31::model::state::MAX_VERIFY
                && local_vals.len() >= m * k
                && local_idxs.len() >= m * k,
            "reduce_topk_batch invalid m={m} k={k}"
        );
        let w = self.xport.world;
        if w <= 1 {
            let mut rows = Vec::with_capacity(m);
            for row in 0..m {
                let off = row * k;
                let mut out: Vec<(u32, f32)> = (0..k)
                    .map(|i| (local_idxs[off + i] as u32, local_vals[off + i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            return Ok(rows);
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let stride = m * k * 2;
        let total_f32 = w * stride;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * stride;
        for row in 0..m {
            let src = row * k;
            let dst = base + row * k * 2;
            for i in 0..k {
                host[dst + i * 2] = local_vals[src + i];
                host[dst + i * 2 + 1] = f32::from_bits(local_idxs[src + i] as u32);
            }
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let mut rows = Vec::with_capacity(m);
        for row in 0..m {
            let mut out = Vec::with_capacity(w * k);
            for r in 0..w {
                let rb = r * stride + row * k * 2;
                for i in 0..k {
                    let v = reduced_all[rb + i * 2];
                    let id = reduced_all[rb + i * 2 + 1].to_bits();
                    if v.is_finite() && v > -1e29 {
                        out.push((id, v));
                    }
                }
            }
            if out.is_empty() {
                bail!("kimi31 reduce_topk_batch: row {row} all ranks non-finite");
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows.push(out);
        }
        Ok(rows)
    }
}
