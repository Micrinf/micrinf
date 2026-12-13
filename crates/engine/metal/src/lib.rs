//! Micrinf engine: Qwen4-35B-A3B inference on raw Metal (objc2-metal) for Apple M5 and later.
//!
//! Kernels are MLX-style kernel bodies (the body of an `mx.fast.metal_kernel`, so they can be checked against MLX
//! during development) kept in `kernels/*.metal`, turned into string constants at build time
//! (build.rs) and wrapped into full Metal kernels by [`mlx_kernel`]. MLX itself is not used at run time.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
pub mod backend;
pub mod c8;
pub mod codec;
pub mod dflash;
pub mod engine;
pub mod gpu;
pub mod kv;
pub mod loader;
pub mod longctx;
pub mod mlock;
pub mod mlx_kernel;
pub mod mtp;
pub mod npy;
pub mod prefill;
pub mod safetensors;
pub mod specs;
pub mod stats;
pub mod store;

/// Kernel bodies (see build.rs): `kernels::<file>::kName` for `kernels/{trellis,deltanet,lmhead,nax}.metal` (`nax`:
/// the MLX steel NAX header), and `kernels::own` for the engine's other `kernels/*.metal` files.
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
    /// The engine's own kernel bodies (one constant per `// ===== kName` section) and their shared header (`HEADER`,
    /// kernels/engine_header.metal).
    #[allow(non_upper_case_globals, dead_code)]
    pub mod own {
        include!(concat!(env!("OUT_DIR"), "/own_kernels.rs"));
    }
}
