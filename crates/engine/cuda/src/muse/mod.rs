//! Muse Glimmer 1.5 30B on CUDA: the second model of the engine (a dense 52-layer text model with sliding-window and NoPE
//! global attention, gated attention, trellis-coded weights; the DFlash2 draft for speculative decoding). Ported from the
//! muse-cuda-3080 runner (RTX 3080, 10 GB: the 52 layers and the head resident, the embedding in mapped host memory).
//! It shares the driver layer (`crate::device`) and the backend's commands (`crate::backend`) with Qwen4; its kernels are
//! their own translation unit (kernels/muse/).
//!
//! Layout: `codes` (the weight formats on the host), `weights` (loading into one device allocation), `params` (the kernels'
//! parameter structs), `gpu` (device, streams, launches), `linear` (which product kernel runs a matrix), `model` (the KV
//! cache and the forward pass), `draft` (DFlash2), `tree` (tree drafts, prompt lookup), `sample` (the CPU sampler),
//! `state` (snapshot and slots), `engine` (generation), `worker` (the backend's commands).
pub mod codes;
pub mod draft;
pub mod engine;
pub mod gpu;
pub mod linear;
pub mod model;
pub mod params;
pub mod sample;
pub mod state;
pub mod tree;
pub mod weights;
pub(crate) mod worker;

/// Whether the model folder `dir` holds Muse Glimmer (`config.json` with `model_type` `muse_glimmer`).
pub fn is_muse(dir: &std::path::Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|v| v["model_type"].as_str() == Some("muse_glimmer"))
}
