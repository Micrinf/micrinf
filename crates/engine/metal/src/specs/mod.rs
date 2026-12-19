//! How kernels are described and built: the kernel bodies wrapped into Metal functions, the signatures of the decode,
//! MTP and prefill kernels, and the template arguments of the decode kernels.
pub mod decode;
pub mod layout;
pub mod mlx_kernel;
pub mod mtp;
pub mod ocr;
pub mod prefill;

pub use decode::*;
