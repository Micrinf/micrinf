// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Long contexts (no tokenizer needed): a passage of 64 random tokens early in a context of pseudo-random filler, and
//! its first 32 tokens again at the end; the model must continue the passage (copying through the QSA selection over
//! the whole context). Per context size: load, prefill time, decode speed and how many of the next 16 tokens match.
//! The recall is required up to [`RECALL_MAX`] tokens: beyond, the indexer does not single out a passage of random
//! tokens among random filler (v0.2.0 alike; a natural-text needle is found at 230K through the server),
//! so longer contexts only report it.
//! Loads the model, so it runs only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock);
//! `MICRINF_TEST_CONTEXTS` lists the context sizes (default 32768; on Thor 294912 takes ~3.5 min of prefill, 524288
//! ~6 min and 1048576 ~16 min):
//!   MICRINF_TEST_MODEL=<model dir> MICRINF_TEST_CONTEXTS=294912 \
//!     cargo test --release -p micrinf-engine-cuda --test long_context -- --nocapture
#![cfg(target_os = "linux")]
use std::time::Instant;

use micrinf_engine_cuda::engine::{Engine, EngineOpts};

/// Largest context whose recall is asserted.
const RECALL_MAX: usize = 32768;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// a token id of ordinary text range (avoids the special tokens at the end of the vocabulary)
    fn tok(&mut self) -> u32 {
        1000 + self.next() % 60000
    }
}

/// The prompt of `n` tokens: filler, the 64-token passage at `depth` (fraction of n), filler, the passage's first 32
/// tokens; returns it and the 16 tokens that continue the passage.
fn needle_prompt(n: usize, depth: f64, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut r = Lcg(seed);
    let passage: Vec<u32> = (0..64).map(|_| r.tok()).collect();
    let at = ((n as f64 * depth) as usize).min(n - 64 - 32);
    let mut ids: Vec<u32> = (0..n - 32).map(|_| r.tok()).collect();
    ids[at..at + 64].copy_from_slice(&passage);
    ids.extend_from_slice(&passage[..32]);
    (ids, passage[32..48].to_vec())
}

#[test]
fn passage_recalled_at_long_contexts() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return;
    };
    let sizes: Vec<usize> = std::env::var("MICRINF_TEST_CONTEXTS")
        .unwrap_or_else(|_| "32768".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let mut bad = Vec::new();
    for cap in sizes {
        let mut o = EngineOpts::new(std::path::PathBuf::from(&model));
        o.capacity = cap;
        o.mtp = 0;
        let t0 = Instant::now();
        let mut e = Engine::new(&o).unwrap();
        let load = t0.elapsed().as_secs_f64();
        let (ids, want) = needle_prompt(cap - 64, 0.1, cap as u64);
        let t1 = Instant::now();
        let (st, n) = e.prefill_cancellable(&ids, &mut |_, _| {}, &|| false).unwrap();
        let pf = t1.elapsed().as_secs_f64();
        assert_eq!(n, ids.len());
        let mut tok = st.unwrap().token;
        let mut got = vec![tok];
        let t2 = Instant::now();
        for _ in 1..want.len() {
            tok = e.step(tok).unwrap().token;
            got.push(tok);
        }
        let dec = t2.elapsed().as_secs_f64() / (want.len() - 1) as f64;
        let hits = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        eprintln!(
            "context {cap}: load {load:.1} s; prefill {} tokens {pf:.1} s ({:.0} tok/s); decode {:.2} ms/token ({:.1} \
             tok/s); passage recalled {hits}/{} (got {got:?}, want {want:?})",
            ids.len(),
            ids.len() as f64 / pf,
            dec * 1e3,
            1.0 / dec,
            want.len()
        );
        assert!(e.logits().iter().all(|x| x.is_finite()), "context {cap}: non-finite logits");
        if cap <= RECALL_MAX && hits < want.len() * 3 / 4 {
            bad.push((cap, hits));
        }
    }
    assert!(bad.is_empty(), "passage not recalled (context, tokens of 16): {bad:?}");
}
