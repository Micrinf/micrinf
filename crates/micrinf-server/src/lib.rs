//! Micrinf server: the HTTP APIs (Anthropic Messages, OpenAI chat / text completions, engine endpoints) on top of
//! the Metal engine, with the prompt-state cache, chat template, tokenizer, tool-call / reasoning parsers, structured
//! output and the daemon state file. The `micrinf` CLI (crates/micrinf) builds on this library.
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
pub mod tokenizer;
