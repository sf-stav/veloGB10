//! `ling32::vision` — Full native multimodal vision for `inclusionAI/Ling-3.2-air`
//! (`qwen3_moe_vit` 27-block ViT + `disable_merger_proj=true` + 2-layer `linear_proj` 4608->2560->2560 GELU
//! + BailingMM2 image preprocessing + 3D M-RoPE `mrope_section=[8, 12, 12]` position generation).

pub mod preproc;
pub mod serve;
pub mod tower;
