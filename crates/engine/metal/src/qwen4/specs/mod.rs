//! The signatures of Qwen4's decode, MTP and prefill kernels, and the template arguments of the decode kernels.
pub mod decode;
pub mod mtp;
pub mod prefill;

pub use decode::*;
