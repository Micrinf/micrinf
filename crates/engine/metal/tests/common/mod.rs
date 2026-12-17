//! Shared setup of the test programs (`formats`, `kernels`, `model`; `kernel_sources` stands alone).
//!
//! Everything the tests read from the environment is read here:
//!
//! * `MICRINF_GPU_TESTS`: the GPU tests need an Apple M5 or later (Metal 4 tensor ops on the neural accelerators) and
//!   skip on other GPUs. `1` runs them on any GPU, `0` skips them everywhere (CI).
//! * `MICRINF_TEST_MODEL=<model folder>`: the tests that need a model (program `model`, the real records of
//!   `kernels::experts`). Everything the folder holds comes from it: `dflash2/` (draft), `mtp/`, `d4p-rows4/` (experts),
//!   `dense-remote.safetensors`.
//! * `MICRINF_TEST_DATA=<folder>`: reference files that are not in the repository, with fixed names:
//!   - `fmt2_testvectors.npz`: the reference encoder's vectors (whole codebooks and records)
//!   - `fmt2_rates_10_11/`: its vectors of the rate codes 10 and 11 (`list.txt`, `rec_<id>.bin`, ...)
//!   - `dflash2_oracle/`: the PyTorch oracle's inputs and outputs of the draft (`meta.npy`, `feat.npy`, ...)
//!   - `real_store_sample/`: rows of records decoded by the reference decoder (`list.txt`, `<layer>_<expert>.gu.f32`)
//!   - `prompt.txt`: comma-separated token ids of a chat prompt for the end-to-end tests
//!   - `int8_model/`, `int8_mtp_model/`: the INT8 reference models of `model::end_to_end` (`c8_synth --requant`)
//!
//! A test that cannot run prints one line `skipped: <what is missing>` and returns.
//!
//! The GPU is shared by the tests of one program: kernel tests run side by side, a model test (its engine holds ~20 GB)
//! and the timing test run alone. Never two models at once.
#![allow(dead_code)]
pub mod attn;
pub mod scores;

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::{Once, RwLock, RwLockReadGuard, RwLockWriteGuard};

use micrinf_engine_metal::device::gpu::Gpu;
use micrinf_engine_metal::weights::npy::f32_to_f16;

static GPU_LOCK: RwLock<()> = RwLock::new(());

fn read_lock() -> RwLockReadGuard<'static, ()> {
    GPU_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

fn write_lock() -> RwLockWriteGuard<'static, ()> {
    GPU_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

/// The GPU of a test, held while the test runs.
pub struct Held {
    gpu: Gpu,
    _lock: Box<dyn std::any::Any>,
}

impl Deref for Held {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.gpu
    }
}

/// An open GPU, or None with the reason (the kernels need an Apple M5 or later; see `MICRINF_GPU_TESTS`).
fn open() -> Option<Gpu> {
    let force = std::env::var("MICRINF_GPU_TESTS").ok();
    if force.as_deref() == Some("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return None;
    }
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) if force.is_none() => {
            eprintln!("skipped: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    let name = gpu.name();
    // "Apple M5", "Apple M5 Pro", ...
    let generation =
        name.strip_prefix("Apple M").and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u32>().ok());
    if force.as_deref() == Some("1") || generation.is_some_and(|g| g >= 5) {
        Some(gpu)
    } else {
        eprintln!("skipped: {name} is not an Apple M5 or later (MICRINF_GPU_TESTS=1 runs the test anyway)");
        None
    }
}

/// The GPU for a kernel test, or None to skip the test. Other kernel tests may run at the same time.
pub fn gpu() -> Option<Held> {
    let lock = read_lock();
    open().map(|gpu| Held { gpu, _lock: Box::new(lock) })
}

/// The GPU for a test that measures time: no other test runs on it meanwhile.
pub fn gpu_alone() -> Option<Held> {
    let lock = write_lock();
    open().map(|gpu| Held { gpu, _lock: Box::new(lock) })
}

/// The model folder of `MICRINF_TEST_MODEL`, if it is set.
pub fn model_dir() -> Option<PathBuf> {
    std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// The model of `MICRINF_TEST_MODEL` for a test that loads it, held while the test runs (one at a time), or None to
/// skip the test: no model set, or no usable GPU.
pub struct Model {
    pub dir: PathBuf,
    _lock: RwLockWriteGuard<'static, ()>,
}

impl Model {
    /// `name` inside the model folder; None (and the skip line) when it is not there.
    pub fn file(&self, name: &str) -> Option<PathBuf> {
        let p = self.dir.join(name);
        if p.exists() {
            Some(p)
        } else {
            eprintln!("skipped: {} not found", p.display());
            None
        }
    }

    /// A new handle on the GPU (the lock is held by `self`).
    pub fn gpu(&self) -> Gpu {
        Gpu::new().unwrap()
    }
}

pub fn model() -> Option<Model> {
    static SETUP: Once = Once::new();
    let Some(dir) = model_dir() else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return None;
    };
    let lock = write_lock();
    open()?;
    SETUP.call_once(|| {
        // the mlock registry is process-wide: engines one after the other would leave stale regions
        micrinf_engine_metal::device::mlock::configure(micrinf_engine_metal::device::mlock::Mode::Off);
        // merged passes with drafts for up to 4 streams (8 rows; the default budget stops at 2 streams). Read once
        // per process; the tests that merge 2 streams draft with either budget.
        std::env::set_var("MICRINF_MERGED_ROWS", "8");
    });
    Some(Model { dir, _lock: lock })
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

/// Like `data` for a file that is optional: None without a line.
pub fn data_quiet(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("MICRINF_TEST_DATA").filter(|v| !v.is_empty())?).join(name);
    p.exists().then_some(p)
}

/// splitmix64: the random numbers of the kernel tests (the same stream everywhere, the hashes pinned in some tests
/// depend on it).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in [-1, 1)
    pub fn sym(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
    /// `n` fp16 values uniform in [-amp, amp)
    pub fn h(&mut self, n: usize, amp: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_f16((self.f() * 2.0 - 1.0) * amp)).collect()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// xorshift64: the random numbers of the KV cache tests.
pub struct XorShift(pub u64);

impl XorShift {
    pub fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// uniform in [0, 1)
    pub fn unit(&mut self) -> f32 {
        (self.u() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in [-a, a)
    pub fn sym(&mut self, a: f32) -> f32 {
        (2.0 * self.unit() - 1.0) * a
    }
    /// `n` fp16 values uniform in [-a, a)
    pub fn f16s(&mut self, n: usize, a: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_f16(self.sym(a))).collect()
    }
}
