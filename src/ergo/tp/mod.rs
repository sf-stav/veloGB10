//! `ergo::tp` — Multi-node Velo-Fabric Tensor / Inner-TP / Expert / Ulysses-SP Parallelism
//! across `TP ∈ {1, 2, 3, 4, 6, 8}` for `Amazon-FMR/Ergo` and `Amazon-FMR/Ergo-dspark`.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

pub use shard::{ErgoDsparkRank, ErgoRank, SUPPORTED_WORLDS};
pub use xport::ErgoXport;
