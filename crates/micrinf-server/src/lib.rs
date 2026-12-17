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

pub mod api;
pub mod cache;
pub mod run;
pub mod scheduler;
pub mod text;
// the modules of `api` keep their old paths
pub use api::{client, completions, engine_api, mapping, openai, server};
// the scheduler and its backends keep their old paths
pub use scheduler as engine;
pub use scheduler::{backend, fake, timing};
// the modules of `run` keep their old paths
pub use run::{brand, daemon, memory, model, serve, stats};
// the modules of `text` keep their old paths
use text::{answer_guard, think_hint};
pub use text::{parser, pyjson, reasoning, sampling, structured, template, tokenizer};
