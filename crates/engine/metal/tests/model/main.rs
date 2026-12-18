//! Engine checks on the real model (one test program; each check loads the model with its own options). They run only
//! when `MICRINF_TEST_MODEL=<model folder>` is set and skip otherwise; one check at a time (`common::model` holds the
//! GPU while a check runs), whatever `--test-threads` says:
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test model -- --nocapture
//! A filter runs one module, e.g. `--test model merged::`. Reference files from outside the model folder are named in
//! `common`.
#[path = "../common/mod.rs"]
mod common;
mod draft;
mod end_to_end;
mod images;
mod long_context;
mod merged;
mod sequences;
mod store_files;
mod unchanged_output;
mod verify;

use common::model;

use micrinf_engine_metal::backend::Sampling;

/// `n` token ids that depend on `salt`.
fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// Greedy decoding.
fn greedy() -> Sampling {
    Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}
