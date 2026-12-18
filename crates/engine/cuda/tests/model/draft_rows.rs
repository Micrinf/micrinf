// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The backend's merged work unit with MTP drafts for up to 4 streams (`MICRINF_MERGED_DRAFT_ROWS=8`). The engine
//! reads that variable once per process, and the other model tests (`model`) run merged passes with the default row
//! budget, so this check is a program of its own. Loads the model, so it runs only when `MICRINF_TEST_MODEL=<model
//! dir>` is set:
//!   MICRINF_TEST_MODEL=<model dir> cargo test --release -p micrinf-engine-cuda --test model_draft_rows -- --nocapture
#![cfg(target_os = "linux")]
#[path = "../common/mod.rs"]
mod common;

use crate::common::prompt;
use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut, Sampling};
use micrinf_engine_cuda::engine::EngineOpts;

const CAP: usize = 8192;

fn sampling(t: f32) -> Sampling {
    Sampling {
        temperature: t,
        top_p: 0.8,
        top_k: 20,
        presence_penalty: 1.5,
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}

/// The backend's merged work unit with drafts (`run_merged`, `MICRINF_MERGED_DRAFT_ROWS=8`: 2 rows per stream up to 4
/// streams): generations started together and decoded in merged passes give each stream the tokens of the same
/// generation run alone (single-sequence MTP cycles), greedy and sampled.
#[test]
fn backend_merged_drafts_match_alone() {
    let Some((_held, model)) = common::model() else { return };
    std::env::set_var("MICRINF_MERGED_GEMM_MIN", "0");
    std::env::set_var("MICRINF_MERGED_DRAFT_ROWS", "8");
    let mut o = EngineOpts::new(model);
    o.capacity = CAP;
    o.mtp = 1;
    o.seqs = 4;
    let mut b = CudaBackend::spawn(o).unwrap();
    // merged passes with drafts
    if !common::resident_only(b.offload()) {
        std::env::remove_var("MICRINF_MERGED_DRAFT_ROWS");
        return;
    }
    let prompts = [prompt(700, 21), prompt(2600, 22), prompt(300, 23), prompt(1200, 24)];
    let n = 40u32;
    for t in [0.0f32, 0.7] {
        let s = |j: usize| Sampling { seed: Some(70 + j as u64), ..sampling(t) };
        let mut want = Vec::new();
        for (j, p) in prompts.iter().enumerate() {
            b.select(0).unwrap();
            b.reset().unwrap();
            let mut out = Vec::new();
            b.generate(From::Live, p, n, &s(j), &mut |ev| {
                if let GenEvent::Token(x) = ev {
                    out.push(x)
                }
            })
            .unwrap();
            want.push(out);
        }
        let k = prompts.len();
        let mut got: Vec<Vec<u32>> = vec![Vec::new(); k];
        let mut done = vec![false; k];
        for (q, p) in prompts.iter().enumerate() {
            b.select(q).unwrap();
            b.reset().unwrap();
            b.start(From::Live, p, n, &s(q), Vec::new()).unwrap();
            while got[q].is_empty() {
                let g = &mut got[q];
                let r = b
                    .run(q, Quota { units: 1, ..Default::default() }, &mut |ev| {
                        if let GenEvent::Token(x) = ev {
                            g.push(x)
                        }
                    })
                    .unwrap();
                done[q] = matches!(r, RunOut::Done(_));
            }
        }
        let mut passes = 0;
        while done.iter().filter(|&&d| !d).count() >= 2 {
            let group: Vec<usize> = (0..k).filter(|&q| !done[q]).collect();
            let mut evs = Vec::new();
            let r = b.run_merged(&group, &mut |q, ev| evs.push((q, ev))).unwrap();
            for (q, ev) in evs {
                if let GenEvent::Token(x) = ev {
                    got[q].push(x)
                }
            }
            for (&q, o) in group.iter().zip(r) {
                assert!(!matches!(o, RunOut::Blocked { .. }), "sequence {q} blocked");
                done[q] |= matches!(o, RunOut::Done(_));
            }
            passes += 1;
        }
        for q in 0..k {
            while !done[q] {
                let g = &mut got[q];
                let r = b
                    .run(q, Quota::default(), &mut |ev| {
                        if let GenEvent::Token(x) = ev {
                            g.push(x)
                        }
                    })
                    .unwrap();
                done[q] = matches!(r, RunOut::Done(_));
            }
        }
        for q in 0..k {
            assert_eq!(got[q], want[q], "t {t}: stream {q}: merged passes with drafts differ from its own decode");
        }
        eprintln!("t {t}: {passes} merged passes with drafts; every stream equals its own decode ({n} tokens)");
    }
    std::env::remove_var("MICRINF_MERGED_DRAFT_ROWS");
}
