//! `minicpm5::tp` — Complete `TP ∈ {1, 2, 3, 4, 6, 8}` multi-box sharding,
//! Velo-Fabric RDMA transport (dual-rail `BF16` wire default + fused `AR+ResNorm` +
//! 1-RTT `all_gather_bytes_raw` + CPU loopback simulation), `ShardFormat::MiniCpm5`
//! cluster shipper, and head/node SPMD lockstep session.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;
