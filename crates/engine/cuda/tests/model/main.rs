// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Engine checks on the real model (one test program; each check loads the model with its own options). They run only
//! when `MICRINF_TEST_MODEL=<model folder>` is set and skip otherwise; one check at a time (`common::model` holds the
//! lock while a check runs), whatever `--test-threads` says:
//!   MICRINF_TEST_MODEL=<model folder> cargo test --release -p micrinf-engine-cuda --test model -- --nocapture
//! A filter runs one module, e.g. `--test model merged::`. `offload::` needs a GPU that runs the Offload strategy (run
//! it with `MICRINF_OFFLOAD_CPU_EXPERTS=0`; the others skip it with `--skip offload::`). The check of the merged
//! passes with drafts for 4 streams is the program `model_draft_rows` (it needs its own process). Reference files from
//! outside the model folder are named in `common`. Muse Glimmer's checks (`muse::`) take `MICRINF_TEST_MUSE_MODEL`.
#![cfg(target_os = "linux")]
#[path = "../common/mod.rs"]
mod common;
mod ik_ring;
mod long_context;
mod merged;
mod muse;
mod offload;
mod paged;
mod sequences;
mod swap;
