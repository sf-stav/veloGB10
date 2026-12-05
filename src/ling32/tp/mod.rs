//! `ling32::tp` — Velo-Fabric TP=1/2/3/4/6/8 tensor parallelism, per-rank shard shipping,
//! multi-rail RDMA collective transport, and head/node orchestration for `inclusionAI/Ling-3.2-air`.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use anyhow::Result;
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;
use std::sync::Arc;
use xport::Xport;

/// Compact base64 serde for `Vec<(usize, Vec<u16>)>` BF16 image embeddings (~2.3x smaller and ~20x faster than JSON u16 arrays).
mod img_b64 {
    use base64::Engine;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[(usize, Vec<u16>)], s: S) -> Result<S::Ok, S::Error> {
        let encoded: Vec<(usize, String)> = v
            .iter()
            .map(|(row, emb)| {
                let bytes: &[u8] = bytemuck::cast_slice(emb);
                (*row, base64::engine::general_purpose::STANDARD.encode(bytes))
            })
            .collect();
        encoded.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(usize, Vec<u16>)>, D::Error> {
        let encoded: Vec<(usize, String)> = Vec::deserialize(d)?;
        encoded
            .into_iter()
            .map(|(row, b64)| {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64.as_bytes())
                    .map_err(serde::de::Error::custom)?;
                if bytes.len() % 2 != 0 {
                    return Err(serde::de::Error::custom("odd byte length for BF16 image splice"));
                }
                let emb: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                Ok((row, emb))
            })
            .collect()
    }
}

/// Head -> Node lockstep RPC operations over the retained cluster TCP control stream.
#[derive(Serialize, Deserialize, Debug)]
pub enum Op {
    /// Prefill / decode forward pass for `ids` with 3D M-RoPE positions `pos_3d` and optional head-computed BF16 vision splices.
    Forward {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        pos_3d: Vec<[i32; 3]>,
        /// `(row_in_chunk, bf16_u16_values)` computed by rank-0 vision tower.
        #[serde(with = "img_b64")]
        img: Vec<(usize, Vec<u16>)>,
        need_logits: bool,
        #[serde(default)]
        lazy_greedy: bool,
    },
    /// Multi-lane continuous-batching decode step across `B` active lanes in one forward pass.
    ForwardBatched {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
        ids: Vec<u32>,
        pos_3d: Vec<[i32; 3]>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        #[serde(default)]
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        seeds: Vec<u64>,
        /// Wave 6 (C3): 16-aligned common prefix length across all active lanes (`>= 256` activates Hydragen).
        #[serde(default)]
        shared_prefix: usize,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
    },
    /// Speculative verify pass (`M <= MAX_VERIFY`) with KDA state + conv rollback checkpoints saved at each step.
    Verify {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        pos_3d: Vec<[i32; 3]>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    },
    /// Commit KDA & MLA state after accepting `accepted` speculative tokens (`0..=draft_len`).
    SpecCommit {
        lane: usize,
        p0: usize,
        accepted: usize,
        kept_ids: Vec<u32>,
        kept_pos_3d: Vec<[i32; 3]>,
    },
    /// Copy-Span Tier 2 (`COPYPF`, 64–256 tokens) chunked verify pass with 64-token KDA checkpoints.
    CopyPfVerify {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        pos_3d: Vec<[i32; 3]>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    },
    /// Copy-Span Tier 2 commit & exact checkpoint rollback (+ optional 0..63 remainder replay).
    CopyPfCommit {
        lane: usize,
        p0: usize,
        m: usize,
        accepted: usize,
        last_pos_3d: [i32; 3],
        rem_ids: Vec<u32>,
        rem_pos_3d: Vec<[i32; 3]>,
    },
    /// Run bundled Layer-42 MTP draft step (`1..=max_drafts` recursive tokens, greedy or position-keyed sampled).
    MtpDraft {
        lane: usize,
        p0: usize,
        anchor: u32,
        steps: usize,
        pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
    },
    /// NextN v2: Fused 1-RPC speculative MTP round (Device-chained DDS Draft -> Verify -> 1-RTT GPU Sample -> Calibrate -> Rollback/Commit).
    MtpRound {
        lane: usize,
        p0: usize,
        anchor: u32,
        max_steps: usize,
        pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        rem_new: usize,
    },
    /// NextN v2: Device-chained DDS drafting only (used when greedy C5 Grace-CPU suffix extension appends extra tokens before verify).
    MtpDraftDds {
        lane: usize,
        p0: usize,
        anchor: u32,
        max_steps: usize,
        pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
    },
    /// NextN v2: Fused Verify + 1-RTT GPU Sample + optional `Ling32DdsCal` update + Rollback/Commit in 1 RPC.
    VerifyAndCommit {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        pos_3d: Vec<[i32; 3]>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        mtp_confs: Vec<f32>,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
    },
    /// Sparse in-place OpenAI penalties on `ws.logits` before `Op::Sample`.
    ApplyPenalties(crate::sampler::SparsePenalties),
    /// JSON-schema constrained decoding bitsets on `ws.logits` before `Op::Sample`.
    ApplySchemaMask {
        rows: usize,
        words: Vec<u32>,
        nw: usize,
        flags: Vec<i32>,
    },
    /// Vocab-parallel sampling across all ranks with lockstep check against previous token.
    Sample {
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        prev_check: Vec<u32>,
    },
    /// Save hybrid prefix-cache snapshot into cost-weighted `slot` for `lane`.
    SnapSave { lane: usize, slot: usize, pos: usize },
    /// Restore hybrid prefix-cache snapshot from `slot` into `lane` at `pos`.
    SnapRestore { lane: usize, slot: usize, pos: usize },
    /// Evict prefix-cache `slots` under UMA memory pressure and trim allocator.
    SnapEvict { slots: Vec<usize> },
    /// Compute final RMSNorm + vocab-parallel LM head from `lane.last_hidden` (exact-prompt prefix hit, 0 layers!).
    LogitsFromLastHidden { lane: usize },
    Shutdown,
}

/// Active TP state attached to a `GpuModel`.
pub struct TpRank {
    pub x: Xport,
    /// Head holds TCP streams to peer nodes (rank 1..world-1); nodes hold `None`.
    pub nodes: Option<Vec<TcpStream>>,
}

impl TpRank {
    pub fn new(_dev: &Arc<CudaDevice>, x: Xport, nodes: Option<Vec<TcpStream>>) -> Result<Self> {
        Ok(Self { x, nodes })
    }

    /// Broadcast an `Op` from head (rank 0) to every peer node.
    pub fn broadcast(&mut self, op: &Op) -> Result<()> {
        if let Some(streams) = self.nodes.as_mut() {
            for s in streams.iter_mut() {
                crate::cluster::send_json(s, op)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_forward_img_b64_roundtrips_exact() {
        let orig = Op::Forward {
            lane: 0,
            p0: 12,
            ids: vec![1, 2, 3],
            pos_3d: vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]],
            img: vec![(1, vec![0x3F80, 0xBF80, 0x0000, 0xFFFF, 0x1234])],
            need_logits: true,
            lazy_greedy: false,
        };
        let bytes = serde_json::to_vec(&orig).unwrap();
        let back: Op = serde_json::from_slice(&bytes).unwrap();
        let Op::Forward { img, .. } = back else { panic!("expected Forward") };
        assert_eq!(img, vec![(1, vec![0x3F80, 0xBF80, 0x0000, 0xFFFF, 0x1234])]);
    }
}
