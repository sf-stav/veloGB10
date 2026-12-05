//! `minicpm5::model` — GPU KV cache (`SealKV K4V2`/`K2V2` + `BF16` + Subgroup `CP-KV`),
//! UMA prefix cache, CUDA-graphed `MiniCPM5` target forward (`M=1..64` & `2048`-tok prefill),
//! and CUDA-graphed `DWarp-v1` drafter (`c=1..32` parallel lanes, Carry-Over Edit, Pivot-Tree).

pub mod dwarp;
pub mod forward;
pub mod kv;
pub mod prefix;
