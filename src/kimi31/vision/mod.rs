//! `kimi31::vision` — MoonViT (`moonvit_v2` / `patchmergerv2`) vision pipeline for `Kimi-K3.1-Pro`:
//!   * `preproc`: NaViT dynamic resolution resizing (`patch_size = 14`, `2x2` spatial merge, up to `65,536` patches / `16,384` image tokens)
//!   * `tower`: 27-block MoonViT encoder (`vt_hidden = 1024`, 12 heads, `inter = 4096`, RMSNorm + GELU-tanh) + `mm_projector` (`4096 -> 7168` + `post_norm`).

pub mod preproc;
pub mod tower;

pub use preproc::{navit_resize_grid, preprocess_image, PreprocessedImage};
pub use tower::MoonViTTower;
