// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Several sequences on one CUDA engine (engine_seq.rs, `CudaBackend::start` / `run` / `run_merged`), the scenarios
//! of micrinf-engine's tests/sequences.rs and tests/merged.rs:
//! - greedy replies of sequences whose work units are interleaved (one prefill chunk or decode cycle at a time) equal
//!   the replies of the same prompts run one after the other on sequence 0, and each conversation continues
//!   correctly (a second turn from live, a turn from snap) after the others ran;
//! - seeded sampled replies too (MTP cycles with the same RNG draws);
//! - merged decode passes of up to 4 rows give every sequence the tokens of its own decode steps (the R-row GEMV
//!   kernels; passes of MICRINF_BATCH_GEMM_MIN = 5 rows or more run GEMMs), also when a sequence decodes alone again
//!   afterwards (its MTP drafts restart);
//! - a cancel inside a prefill ends the generation, the sequence serves the next one;
//! - merged passes of 8 sequences (GEMMs) run to the end.
//!
//! Loads the model, so it runs only with `MICRINF_TEST_MODEL=<model dir>` (one model at a time):
//!   MICRINF_TEST_MODEL=<dir> cargo test --release -p micrinf-engine-cuda --test model sequences:: -- --nocapture
use crate::common::{self, agree, gen, greedy, interleaved, prompt};
use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut, Sampling};
use micrinf_engine_cuda::engine::EngineOpts;

fn sampled(seed: u64) -> Sampling {
    Sampling { temperature: 0.8, top_p: 0.95, top_k: 40, seed: Some(seed), ..greedy() }
}

/// Runs a started generation on `seq` to its end in units of `quota`.
fn finish(b: &mut CudaBackend, seq: usize, quota: &Quota, out: &mut Vec<u32>) -> RunOut {
    loop {
        let r = b
            .run(seq, quota.clone(), &mut |ev| {
                if let GenEvent::Token(t) = ev {
                    out.push(t)
                }
            })
            .unwrap();
        if !matches!(r, RunOut::Yield) {
            return r;
        }
    }
}

/// Starts the prompts on sequences 0.., prefills each alone to its first token, then decodes them in merged passes
/// of `group` sequences (the last `alone` tokens of each: alone again, one unit at a time). Returns the tokens.
fn merged(b: &mut CudaBackend, prompts: &[Vec<u32>], n: u32, group: usize, alone: usize) -> Vec<Vec<u32>> {
    let k = prompts.len();
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); k];
    for (q, ids) in prompts.iter().enumerate() {
        b.select(q).unwrap();
        b.reset().unwrap();
        b.start(From::Live, ids, n, &greedy(), Vec::new()).unwrap();
        let o = &mut outs[q];
        // to the first token (the prefill)
        while o.is_empty() {
            let r = b
                .run(q, Quota { units: 1, ..Default::default() }, &mut |ev| {
                    if let GenEvent::Token(t) = ev {
                        o.push(t)
                    }
                })
                .unwrap();
            assert_eq!(r, RunOut::Yield);
        }
    }
    let mut live: Vec<usize> = (0..k).collect();
    while !live.is_empty() {
        let grp: Vec<usize> =
            live.iter().copied().filter(|&q| outs[q].len() + alone < n as usize).take(group).collect();
        if grp.len() < 2 {
            break;
        }
        let mut evs = Vec::new();
        let r = b.run_merged(&grp, &mut |q, ev| evs.push((q, ev))).unwrap();
        for (q, ev) in evs {
            if let GenEvent::Token(t) = ev {
                outs[q].push(t);
            }
        }
        for (q, o) in grp.iter().zip(r) {
            match o {
                RunOut::Yield => {}
                RunOut::Done(_) => live.retain(|x| x != q),
                RunOut::Blocked { need } => panic!("sequence {q} blocked ({need} rows)"),
            }
        }
    }
    for q in live {
        let r = finish(b, q, &Quota { units: 1, ..Default::default() }, &mut outs[q]);
        assert!(matches!(r, RunOut::Done(_)));
    }
    outs
}

#[test]
fn sequences_on_the_cuda_engine() {
    let Some((_held, model)) = common::model() else { return };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    // Offload: replies are exact only with every expert on the GPU, and its pool is one capacity shared by all
    // sequences (a region of 16384 rows per sequence on Resident)
    common::exact_experts();
    o.capacity = 16384;
    o.seqs = 8;
    let mut b = CudaBackend::spawn(o.clone()).unwrap();
    let merged_passes = !b.offload();
    if !merged_passes {
        drop(b);
        o.capacity = 8 * 16384;
        b = CudaBackend::spawn(o).unwrap();
        eprintln!("Offload: the interleaved scenarios and the cancel run; merged passes are Resident only");
    }
    assert_eq!(b.seqs(), 8);
    // 2600 / 3100 tokens: sparse attention (> 2051); 700, 300: dense
    let prompts = [prompt(2600, 1), prompt(700, 2), prompt(3100, 3), prompt(300, 4)];
    let n = 32u32;

    // ---- reference: one after the other on sequence 0 (turn 1, a turn from live, a turn from snap)
    let mut ref1 = Vec::new();
    let mut ref2 = Vec::new();
    let mut ref3 = Vec::new();
    let mut ref_s = Vec::new();
    b.select(0).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        b.reset().unwrap();
        let (g1, _) = gen(&mut b, From::Live, p, n, &greedy());
        let mut t2 = vec![*g1.last().unwrap()];
        t2.extend(prompt(50, 10 + i as u32));
        let (g2, _) = gen(&mut b, From::Live, &t2, n, &greedy());
        let (g3, _) = gen(&mut b, From::Snap, &prompt(40, 20 + i as u32), n, &greedy());
        b.reset().unwrap();
        let (gs, _) = gen(&mut b, From::Live, p, n, &sampled(7 + i as u64));
        ref1.push(g1);
        ref2.push((t2, g2));
        ref3.push(g3);
        ref_s.push(gs);
    }

    // ---- interleaved: one unit per sequence in turn (one prefill chunk: the prompts fit the default chunk)
    let jobs: Vec<(From, Vec<u32>, Sampling)> = prompts.iter().map(|p| (From::Live, p.clone(), greedy())).collect();
    for q in 0..prompts.len() {
        b.select(q).unwrap();
        b.reset().unwrap();
    }
    let out1 = interleaved(&mut b, &jobs, n, 0);
    for q in 0..prompts.len() {
        assert_eq!(out1[q], ref1[q], "interleaved turn 1, sequence {q}");
    }
    let jobs: Vec<(From, Vec<u32>, Sampling)> = ref2.iter().map(|(t2, _)| (From::Live, t2.clone(), greedy())).collect();
    let out2 = interleaved(&mut b, &jobs, n, 0);
    for q in 0..prompts.len() {
        assert_eq!(out2[q], ref2[q].1, "interleaved turn 2 (from live), sequence {q}");
    }
    let jobs: Vec<(From, Vec<u32>, Sampling)> =
        (0..prompts.len()).map(|i| (From::Snap, prompt(40, 20 + i as u32), greedy())).collect();
    let out3 = interleaved(&mut b, &jobs, n, 0);
    for q in 0..prompts.len() {
        assert_eq!(out3[q], ref3[q], "interleaved turn from snap, sequence {q}");
    }
    eprintln!("interleaved: turn 1, turn from live, turn from snap equal the sequential replies (4 sequences)");

    // seeded sampling, interleaved on sequences 4..7 (the others keep their conversations)
    for q in 0..prompts.len() {
        b.select(4 + q).unwrap();
        b.reset().unwrap();
    }
    let mut outs = vec![Vec::new(); 4];
    for q in 0..4 {
        b.select(4 + q).unwrap();
        b.start(From::Live, &prompts[q], n, &sampled(7 + q as u64), Vec::new()).unwrap();
    }
    let mut left: Vec<usize> = (0..4).collect();
    while !left.is_empty() {
        left.retain(|&q| {
            let o = &mut outs[q];
            let r = b
                .run(4 + q, Quota { units: 1, ..Default::default() }, &mut |ev| {
                    if let GenEvent::Token(t) = ev {
                        o.push(t)
                    }
                })
                .unwrap();
            matches!(r, RunOut::Yield)
        });
    }
    for q in 0..4 {
        assert_eq!(outs[q], ref_s[q], "sampled interleaved, sequence {}", 4 + q);
    }
    eprintln!("interleaved: seeded sampled replies equal the sequential ones");

    // smaller prefill chunks (512 rows) interleaved: other chunk boundaries, so other prefill numerics: the replies are
    // only reported (the run proves the chunked units finish without a block)
    for q in 0..prompts.len() {
        b.select(q).unwrap();
        b.reset().unwrap();
    }
    let jobs: Vec<(From, Vec<u32>, Sampling)> = prompts.iter().map(|p| (From::Live, p.clone(), greedy())).collect();
    let out5 = interleaved(&mut b, &jobs, n, 512);
    let ag: Vec<usize> = (0..prompts.len()).map(|q| agree(&out5[q], &ref1[q])).collect();
    eprintln!(
        "interleaved with 512-row prefill chunks: leading tokens equal to the whole-prompt replies {ag:?} of {n}"
    );

    // ---- merged passes (Resident only: Offload runs one sequence's unit at a time): up to 4 rows run the exact GEMV
    // kernels: 3 rows then alone, 4 rows
    if merged_passes {
        let m3 = merged(&mut b, &prompts[..3], n, 3, 8);
        for q in 0..3 {
            assert_eq!(m3[q], ref1[q], "merged (3 rows, then alone), sequence {q}");
        }
        let m4 = merged(&mut b, &prompts, n, 4, 0);
        for q in 0..4 {
            assert_eq!(m4[q], ref1[q], "merged (4 rows), sequence {q}");
        }
        eprintln!("merged: 3-row passes then single units, and 4-row passes, equal the sequential replies");
    }

    // ---- cancel inside a prefill: Done(Cancelled); the sequence serves the next generation
    b.select(2).unwrap();
    b.reset().unwrap();
    b.start(From::Live, &prompt(3000, 9), n, &greedy(), Vec::new()).unwrap();
    let r = b.run(2, Quota { units: 1, prefill_rows: 512, ..Default::default() }, &mut |_| {}).unwrap();
    assert_eq!(r, RunOut::Yield);
    let r = b.run(2, Quota { cancel: true, ..Default::default() }, &mut |_| {}).unwrap();
    match r {
        RunOut::Done(e) => assert_eq!(e.reason, micrinf_engine_cuda::backend::EndReason::Cancelled),
        o => panic!("cancel: {o:?}"),
    }
    b.reset().unwrap();
    let (g, _) = gen(&mut b, From::Live, &prompts[1], n, &greedy());
    assert_eq!(g, ref1[1], "after a cancel");
    eprintln!("cancel inside a prefill: ended, the sequence continues correctly");

    // ---- status of the pool
    let p = b.pool().unwrap();
    eprintln!("pool: capacity {} rows, per sequence {:?}, free {}", p.capacity, p.seqs, p.free_rows);
    assert_eq!(p.capacity, 8 * 16384);
    if !merged_passes {
        return;
    }

    // ---- 8 rows: the GEMM passes (MICRINF_BATCH_GEMM_MIN = 5) round differently, so their tokens are not compared;
    // every sequence must finish with tokens
    let ps: Vec<Vec<u32>> = (0..8).map(|i| prompt(200, 40 + i)).collect();
    let m8 = merged(&mut b, &ps, 64, 8, 0);
    assert!(m8.iter().all(|o| !o.is_empty()), "merged passes of 8 sequences: a sequence gave no token");
}
