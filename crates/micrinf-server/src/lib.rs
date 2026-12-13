//! Micrinf server: the HTTP APIs (Anthropic Messages, OpenAI chat / text completions, engine endpoints) on top of
//! the Metal engine, with the prompt-state cache, chat template, tokenizer, tool-call / reasoning parsers, structured
//! output and the daemon state file. The `micrinf` CLI (crates/micrinf) builds on this library.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
// The native engine: Metal on macOS, CUDA elsewhere. Both crates expose the module paths the server uses
// (`backend::TokenMask`, `engine::{EngineOpts, TokenBytes, DEFAULT_MTP}`, `kv`, `gpu::recommended_working_set`,
// `mlock`, `stats`, `npy`).
#[cfg(not(target_os = "macos"))]
extern crate micrinf_engine_cuda as micrinf_engine;

mod answer_guard;
pub mod backend;
pub mod brand;
pub mod cache;
pub mod client;
pub mod completions;
pub mod daemon;
pub mod engine;
pub mod engine_api;
pub mod fake;
pub mod mapping;
pub mod memory;
pub mod model;
pub mod openai;
pub mod parser;
pub mod pyjson;
pub mod reasoning;
pub mod sampling;
pub mod serve;
pub mod server;
pub mod stats;
pub mod structured;
pub mod template;
mod think_hint;
pub mod timing;
pub mod tokenizer;
