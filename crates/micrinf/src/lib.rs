//! The `micrinf` command line: chat with the local model in the terminal (TUI or one-shot `-p`), run or
//! control the resident server (`serve`, `start`, `stop`, `status`) and download the model. The server itself is the
//! `micrinf-server` library.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
// The native engine: Metal on macOS, CUDA elsewhere (see micrinf-server's lib.rs).
#[cfg(not(target_os = "macos"))]
extern crate micrinf_engine_cuda as micrinf_engine;

pub mod chat;
pub mod cli;
pub mod download;
pub mod menubar;
pub mod tui;
pub mod update;
