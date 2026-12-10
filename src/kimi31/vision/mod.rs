//! `kimi31::vision` — MoonViT (`moonvit_v2` / `patchmergerv2`) vision pipeline for `Kimi-K3.1-Pro`:
//!   * `preproc`: Exact NaViT dynamic resolution resizing (`patch_size = 14`, `2x2` spatial merge,
//!     after-resize 8x8 chessboard alpha compositing, right/bottom zero-padding, up to `65,536` patches).
//!   * `serve`: OpenAI `image_url` decoding, `<|media_pad|>` expansion, and prefix-aware VL digests.
//!   * `tower`: 27-block MoonViT encoder (`vt_hidden = 1024`, 12 heads, `qkv_hidden = 1536`, `inter = 4096`,
//!     RMSNorm + interleaved 2D RoPE + GELU-tanh) + `mm_projector` (`4096 -> 7168` exact GELU + `post_norm`),
//!     with both CPU reference oracle and lazy GPU-accelerated BF16 Tensor-Core + FlashAttention-2 execution.

pub mod preproc;
pub mod serve;
pub mod tower;

pub use preproc::{navit_resize_grid, navit_resize_image, preprocess_dynamic_image, preprocess_image, NavitResizePlan, PreprocessedImage};
pub use serve::{decode_and_preprocess_images, decode_image_url, expand_media_pads, VisionReq};
pub use tower::MoonViTTower;
