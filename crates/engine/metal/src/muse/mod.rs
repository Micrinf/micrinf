//! Muse Glimmer 1.5 30B on raw Metal: the second model family of the Mac engine. Dense 52-layer text model with
//! sliding-window and NoPE global attention, gated attention and trellis-coded weights (the 2.5-bit edition). It shares the GPU wrapper (`device`) and the tree
//! builder (`draft`) with the other models, and runs on the shared engine thread (`crate::backend`) with its own worker (`worker`).
//!
//! Layout: `config` (config.json), `weights` (safetensors shards, per-matrix formats), `kernels` (pipelines),
//! `linear` (one linear layer, dispatched by its format), `kv` (the caches), `model` (the forward pass).
pub mod ane;
pub mod attention;
pub mod bcq;
pub mod codes;
pub mod config;
pub mod draft;
pub mod engine;
pub mod kernels;
pub mod kv;
pub mod linear;
pub mod marks;
pub mod merged;
pub mod model;
pub mod sample;
pub mod seqs;
pub mod task;
pub mod tcq;
pub mod vision;
pub mod weights;
pub mod worker;

pub use config::MuseConfig;
pub use model::{Inject, Model};
pub use worker::arithmetic;
