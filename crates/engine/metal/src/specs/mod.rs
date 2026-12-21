//! How kernels are described and built: the kernel bodies wrapped into Metal functions (`mlx_kernel`), and the kernels
//! of the document models. Qwen4's are in `qwen4::specs`.
pub mod layout;
pub mod mlx_kernel;
pub mod ocr;
pub mod vision_muse;

pub use crate::qwen4::specs::decode::*;
// (the document models build their prefill kernels with the same descriptions)
pub use crate::qwen4::specs::prefill;
