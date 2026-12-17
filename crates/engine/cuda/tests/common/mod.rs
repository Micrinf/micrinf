// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Shared setup of the test programs (`kernels`, `model`, `model_draft_rows`), as in the Metal engine's tests/common.
//!
//! Everything the tests read from the environment to find things is read here:
//!
//! * `MICRINF_TEST_MODEL=<model folder>`: the tests that need a model (program `model`, `model_draft_rows`).
//! * `MICRINF_TEST_DATA=<folder>`: reference files that are not in the repository, with fixed names:
//!   - `trellis_vectors/`: the output of the trellis reference script (`records.txt`, ...)
//!   - `fmt2_vectors/`: the format's reference vectors exported raw (`list_c5.txt`, `<p>_W.bin`, ...)
//!   - `mul1_vectors/`: the mul1 reference vectors (fmt2-mul1-testvectors.npz) exported raw
//!   - `dense_tr_vectors/`: the reference decoder's vectors of the trellis-coded dense tensors (`<tag>_<k>.raw`)
//!
//! Options of single tests, not locations: `MICRINF_TEST_CONTEXTS` (the context sizes of `long_context`),
//! `MICRINF_TEST_RESUME_TOKENS` (the prompt lengths of the resume test of `swap`), `MICRINF_TEST_GEMM_DRIFT=1` (the
//! GEMM drift report of `merged`). Files that tests write (swap files) go to the temporary folder (`TMPDIR`).
//!
//! A test that cannot run prints one line `skipped: <what is missing>` and returns.
//!
//! One model at a time: a model test holds the lock of [`model`] while it runs, whatever `--test-threads` says, and the
//! `MICRINF_*` variables it set are put back when it ends (the engine reads most of them per engine).
#![allow(dead_code)]
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use micrinf_engine_cuda::cuda::Cuda;

static MODEL: Mutex<()> = Mutex::new(());

/// The model lock of a running test; puts the `MICRINF_*` variables back as they were when it was taken.
pub struct Held {
    _lock: MutexGuard<'static, ()>,
    env: Vec<(OsString, OsString)>,
}

fn micrinf_env() -> Vec<(OsString, OsString)> {
    std::env::vars_os().filter(|(k, _)| k.to_str().is_some_and(|k| k.starts_with("MICRINF_"))).collect()
}

impl Held {
    fn new() -> Held {
        let lock = MODEL.lock().unwrap_or_else(|e| e.into_inner());
        Held { _lock: lock, env: micrinf_env() }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        for (k, _) in micrinf_env() {
            if !self.env.iter().any(|(k0, _)| *k0 == k) {
                std::env::remove_var(k);
            }
        }
        for (k, v) in &self.env {
            std::env::set_var(k, v);
        }
    }
}

/// Takes the model lock (one test at a time) without needing the model folder.
pub fn lock() -> Held {
    Held::new()
}

/// The model folder of `MICRINF_TEST_MODEL`, if it is set.
pub fn model_dir() -> Option<OsString> {
    std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty())
}

/// The model folder for a test that loads it, with the lock held while the test runs (keep the first value alive), or
/// None to skip the test.
pub fn model() -> Option<(Held, OsString)> {
    let Some(dir) = model_dir() else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return None;
    };
    Some((Held::new(), dir))
}

/// A reference file or folder of `MICRINF_TEST_DATA` (see the fixed names above), or None to skip the test.
pub fn data(name: &str) -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("MICRINF_TEST_DATA").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_DATA/{name} (MICRINF_TEST_DATA not set)");
        return None;
    };
    let p = PathBuf::from(dir).join(name);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipped: {} not found", p.display());
        None
    }
}

/// A CUDA device, or None to skip the test.
pub fn cuda() -> Option<Cuda> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("skipped: no CUDA device");
        return None;
    }
    Some(Cuda::new().unwrap())
}
