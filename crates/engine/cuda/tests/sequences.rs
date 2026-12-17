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
//! - speed: one sequence alone (MTP) and merged passes of 4 and 8 sequences (printed).
//!
//! Loads the model, so it runs only with `MICRINF_TEST_MODEL=<model dir>` (under the GPU lock):
//!   MICRINF_TEST_MODEL=<dir> cargo test --release -p micrinf-engine-cuda --test sequences -- --nocapture
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut, Sampling};
use micrinf_engine_cuda::engine::EngineOpts;

fn greedy() -> Sampling {
    Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}

fn sampled(seed: u64) -> Sampling {
    Sampling { temperature: 0.8, top_p: 0.95, top_k: 40, seed: Some(seed), ..greedy() }
}

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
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

fn gen(b: &mut CudaBackend, from: From, ids: &[u32], n: u32, s: &Sampling) -> (Vec<u32>, f64) {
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

/// Prompts started on sequences 0.., run round robin one unit at a time.
fn interleaved(b: &mut CudaBackend, jobs: &[(From, Vec<u32>, Sampling)], n: u32, rows: usize) -> Vec<Vec<u32>> {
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

/// Starts the prompts on sequences 0.., prefills each alone to its first token, then decodes them in merged passes
/// of `group` sequences (the last `alone` tokens of each: alone again, one unit at a time). Returns the tokens and the
/// merged passes' tokens per second.
fn merged(b: &mut CudaBackend, prompts: &[Vec<u32>], n: u32, group: usize, alone: usize) -> (Vec<Vec<u32>>, f64) {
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
    let (mut toks, t0) = (0usize, std::time::Instant::now());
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
                toks += 1;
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
    let tok_s = toks as f64 / t0.elapsed().as_secs_f64();
    for q in live {
        let r = finish(b, q, &Quota { units: 1, ..Default::default() }, &mut outs[q]);
        assert!(matches!(r, RunOut::Done(_)));
    }
    (outs, tok_s)
}

fn agree(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[test]
fn sequences_on_the_cuda_engine() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.seqs = 8;
    let mut b = CudaBackend::spawn(o).unwrap();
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

    // smaller prefill chunks (512 rows) interleaved: other chunk boundaries, other prefill numerics (reported)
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

    // ---- merged passes: up to 4 rows run the exact GEMV kernels (D5): 3 rows then alone, 4 rows; 8 rows (GEMM
    // from MICRINF_BATCH_GEMM_MIN = 5) are reported
    let (m3, _) = merged(&mut b, &prompts[..3], n, 3, 8);
    for q in 0..3 {
        assert_eq!(m3[q], ref1[q], "merged (3 rows, then alone), sequence {q}");
    }
    let (m4, _) = merged(&mut b, &prompts, n, 4, 0);
    for q in 0..4 {
        assert_eq!(m4[q], ref1[q], "merged (4 rows), sequence {q}");
    }
    eprintln!("merged: 3-row passes then single units, and 4-row passes, equal the sequential replies");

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

    // ---- speed: one sequence alone (MTP), merged passes of 4 and 8 sequences
    b.select(0).unwrap();
    b.reset().unwrap();
    let long = 256u32;
    let (g, dt) = gen(&mut b, From::Live, &prompt(200, 30), long, &greedy());
    eprintln!("speed: one sequence alone {:.1} tok/s ({} tokens)", (g.len() - 1) as f64 / dt, g.len());
    let ps: Vec<Vec<u32>> = (0..8).map(|i| prompt(200, 40 + i)).collect();
    let (_, t4) = merged(&mut b, &ps[..4], 128, 4, 0);
    eprintln!("speed: merged passes of 4 sequences {t4:.1} tok/s in all");
    let (_, t8) = merged(&mut b, &ps, 128, 8, 0);
    eprintln!("speed: merged passes of 8 sequences {t8:.1} tok/s in all");
    let (_, t2) = merged(&mut b, &ps[..2], 128, 2, 0);
    eprintln!("speed: merged passes of 2 sequences {t2:.1} tok/s in all");
}
