//! `ergo::model` — GPU runtime engine for `Amazon-FMR/Ergo` (48×SWA-512 + 16×Global KV pool,
//! two-tier UMA-aware prefix cache, CUDA-graphed decode/verify, Inner-TP & EP MXFP4 MoE,
//! Ulysses SP prefill, and `Ergo-dspark` + suffix-draft/copy-span speculator).

pub mod forward;
pub mod kv;
pub mod prefix;
pub mod spec;

pub use forward::ErgoGpuEngine;
pub use kv::{ErgoDsparkKvPool, ErgoKvPool};
pub use prefix::ErgoPrefixCache;
pub use spec::{ErgoSpecController, ErgoSpecStats};
