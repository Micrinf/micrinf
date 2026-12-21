//! Micrinf engine: Qwen4-35B-A3B inference on raw Metal (objc2-metal) for Apple M5 and later. Kernels are MLX-style
//! kernel bodies in `kernels/*.metal`, turned into string constants at build time (build.rs) and wrapped into full
//! Metal kernels by [`specs::mlx_kernel`]; MLX itself is not used at run time. Layout: `device`, `specs`, `weights`,
//! `ocr`, and the models: `qwen4`.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
pub mod backend;
pub mod device;
pub mod draft;
pub mod muse;
pub mod ocr;
pub mod qwen4;
pub mod specs;
pub mod weights;

// What the server, the CLI and the app import from the engine under the same paths in both engines (the server
// compiles against this crate or against `micrinf-engine-cuda`, reached as `micrinf_engine`): `backend` above, and
pub use device::mlock;
pub use micrinf_engine_common::stats;
pub use qwen4::mtp;
pub use qwen4::vision;
pub use weights::npy;
/// `gpu::recommended_working_set`, for the server's memory check.
pub mod gpu {
    pub use crate::device::gpu::recommended_working_set;
}
/// `kv::{KvCache, kv_bytes_per_token, ik_ring_bytes}`.
pub mod kv {
    pub use crate::qwen4::context::{ik_ring_bytes, kv_bytes_per_token, KvCache};
}
/// The engine, its options and the SSD tier's file size.
pub mod engine {
    pub use crate::qwen4::context::longseq;
    pub use crate::qwen4::run::{
        repeat, DraftOpts, Engine, EngineOpts, LmHeadChoice, LongCfg, TokenBytes, DEFAULT_MTP,
    };
}

/// Kernel bodies (see build.rs): one constant per `// ===== kName` section of `kernels/*.metal` (`kernels::kName`),
/// the bodies of `mx.fast.metal_kernel` calls so that they can be checked against MLX during development, and the
/// whole-file `kEngineHeader` (kernels/engine.metal).
#[allow(non_upper_case_globals, dead_code)]
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}
