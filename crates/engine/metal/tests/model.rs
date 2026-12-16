//! Engine checks on the real model (one test binary; each check loads the model with its own options, one check at a
//! time whatever `--test-threads` says). They run only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU
//! lock), and skip otherwise:
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test model -- --nocapture --test-threads=1
//! A filter runs one module, e.g. `--test model merged::`.
#[path = "model/block_verify.rs"]
mod block_verify;
#[path = "common/mod.rs"]
mod common;
#[path = "model/ik_ring.rs"]
mod ik_ring;
#[path = "model/longseq.rs"]
mod longseq;
#[path = "model/merged.rs"]
mod merged;
#[path = "model/paged.rs"]
mod paged;
#[path = "model/read_ahead.rs"]
mod read_ahead;
#[path = "model/resize.rs"]
mod resize;
#[path = "model/sequences.rs"]
mod sequences;
#[path = "model/sums.rs"]
mod sums;
#[path = "model/swap.rs"]
mod swap;
#[path = "model/tree_verify.rs"]
mod tree_verify;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, Once};

/// The model directory, held while a check runs (its engine is ~20 GB: one at a time).
pub struct Model {
    pub dir: PathBuf,
    _one: MutexGuard<'static, ()>,
}

/// The model of `MICRINF_TEST_MODEL`, or None (the check skips).
pub fn model() -> Option<Model> {
    static ONE: Mutex<()> = Mutex::new(());
    static SETUP: Once = Once::new();
    let Some(dir) = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return None;
    };
    let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    SETUP.call_once(|| {
        // the mlock registry is process-wide: engines one after the other would leave stale regions
        micrinf_engine_metal::mlock::configure(micrinf_engine_metal::mlock::Mode::Off);
        // merged passes with drafts for up to 4 streams (8 rows; the default budget stops at 2 streams). Read once
        // per process; the checks that merge 2 streams draft with either budget.
        std::env::set_var("MICRINF_MERGED_ROWS", "8");
    });
    Some(Model { dir: PathBuf::from(dir), _one: one })
}
