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
//!   - `rates_10_11_vectors/`: the rate codes 10 / 11 (mul1): `list_m19.txt`, `cb_mul1.f16`, `seg_c<10|11>.u32 / .u16`,
//!     `seg_mul1_c<10|11>.f16`, `rec_<id>.bin / .m19.gu.f32 / .m19.dn.f32` (the rows 0 1 2 3 511 512 1023 and 0 1 2 3 2047)
//!   - `dense_tr_vectors/`: the reference decoder's vectors of the trellis-coded dense tensors (`<tag>_<k>.raw`)
//!
//! Options of single tests, not locations: `MICRINF_TEST_CONTEXTS` (the context sizes of `long_context`),
//! `MICRINF_TEST_RESUME_TOKENS` (the prompt lengths of the resume test of `swap`). Files that tests write (swap
//! files) go to the temporary folder (`TMPDIR`).
//!
//! A test that cannot run prints one line `skipped: <what is missing>` and returns. A test of something only the
//! Resident strategy does (merged passes, MTP drafts) prints `not applicable: needs the Resident strategy (Offload on
//! this GPU)` and returns when the engine chose Offload (`resident_only`): `tools/test/check-cuda.sh` counts these
//! apart from the skipped ones. Tests that compare two runs bit for bit put every expert on the GPU
//! (`exact_experts`): the split between GPU and CPU experts follows the cache state and changes the numerics.
//!
//! One model at a time: a model test holds the lock of [`model`] while it runs, whatever `--test-threads` says, and the
//! `MICRINF_*` variables it set are put back when it ends (the engine reads most of them per engine).
#![allow(dead_code)]
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut, Sampling};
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

/// For a test of what only the Resident strategy does: true to run it; false (after printing why) when the engine
/// chose Offload. `offload`: the engine's strategy (`Engine::offload`, `CudaBackend::offload`).
pub fn resident_only(offload: bool) -> bool {
    if offload {
        eprintln!("not applicable: needs the Resident strategy (Offload on this GPU)");
    }
    !offload
}

/// Every expert on the GPU for the rest of the test (the variable is put back when the model lock is released). On the
/// Resident strategy it changes nothing.
pub fn exact_experts() {
    std::env::set_var("MICRINF_OFFLOAD_CPU_EXPERTS", "0");
}

/// Whether the disk of `dir` has `need` bytes free: false (after printing why) when it has not (swap and persisted
/// files: the engine itself keeps `swap::MIN_FREE` free besides its swap files).
pub fn disk_free(dir: &std::path::Path, need: u64) -> bool {
    let _ = std::fs::create_dir_all(dir);
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `c` is a valid NUL-terminated path and `s` a zeroed statvfs the call fills in.
    let free = unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut s) != 0 {
            return true;
        }
        s.f_bavail as u64 * s.f_frsize as u64
    };
    let want = need;
    if free < want {
        eprintln!(
            "skipped: needs {:.1} GB free for the files of the test in {} ({:.1} GB free; set TMPDIR)",
            want as f64 / 1e9,
            dir.display(),
            free as f64 / 1e9
        );
    }
    free >= want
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

/// A small deterministic generator (splitmix64) for test data.
pub struct Rng(pub u64);

impl Rng {
    pub fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.u() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn f(&mut self) -> f32 {
        self.f64() as f32
    }
    /// Approximately normal, mean 0.
    pub fn n(&mut self) -> f32 {
        (0..4).map(|_| self.f()).sum::<f32>() - 2.0
    }
    pub fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.n() * s).collect()
    }
}

/// A prompt of `n` token ids that differs with `salt`.
pub fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// The length of the common beginning of two token lists.
pub fn agree(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Greedy sampling.
pub fn greedy() -> Sampling {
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

/// A generation of up to `n` tokens on the selected sequence, to its end: the tokens and the decode seconds.
pub fn gen(b: &mut CudaBackend, from: From, ids: &[u32], n: u32, s: &Sampling) -> (Vec<u32>, f64) {
    let mut out = Vec::new();
    let e = b
        .generate(from, ids, n, s, &mut |ev| {
            if let GenEvent::Token(t) = ev {
                out.push(t)
            }
        })
        .unwrap();
    assert_eq!(e.n_gen, out.len());
    (out, e.decode_s)
}

/// Prompts started on sequences 0.., run round robin one unit at a time (`rows`: prefill chunk rows, 0 = whole prompt).
pub fn interleaved(b: &mut CudaBackend, jobs: &[(From, Vec<u32>, Sampling)], n: u32, rows: usize) -> Vec<Vec<u32>> {
    for (q, (from, ids, s)) in jobs.iter().enumerate() {
        b.select(q).unwrap();
        b.start(*from, ids, n, s, Vec::new()).unwrap();
    }
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); jobs.len()];
    let mut done = vec![false; jobs.len()];
    let quota = Quota { units: 1, prefill_rows: rows, ..Default::default() };
    while done.iter().any(|d| !d) {
        for q in 0..jobs.len() {
            if done[q] {
                continue;
            }
            let o = &mut outs[q];
            let r = b
                .run(q, quota.clone(), &mut |ev| {
                    if let GenEvent::Token(t) = ev {
                        o.push(t)
                    }
                })
                .unwrap();
            match r {
                RunOut::Yield => {}
                RunOut::Done(_) => done[q] = true,
                RunOut::Blocked { need } => panic!("sequence {q} blocked ({need} rows)"),
            }
        }
    }
    outs
}

/// A CUDA device, or None to skip the test.
pub fn cuda() -> Option<Cuda> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("skipped: no CUDA device");
        return None;
    }
    Some(Cuda::new().unwrap())
}
