// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Two sequences under the Offload strategy (engine_seq.rs with the elastic KV): each sequence's KV is a VMM
//! reservation backed as it fills (from the expert slots), the pool is one capacity shared by both.
//! - greedy replies of two sequences whose work units are interleaved (prefill units, decode steps) equal the replies
//!   of the same prompts run one after the other on sequence 0, and a conversation continues correctly from live after
//!   the other sequence ran; one prompt is longer than the KV step (4096) so its backing grows while the other's exists.
//!   Prefill units without a row limit take the largest chunk under Offload (`Engine::prefill_unit_rows`), so their
//!   chunk boundaries and numerics are those of a prompt run alone; units with a limit (raised to the Offload floor)
//!   cut the prompt elsewhere and are reported only;
//! - the pool is shared: a reservation past one capacity in all is refused, a release frees the sequence's rows;
//! - a shared prompt (`shared_prefix_under_offload`): sequence 1 takes sequence 0's ~20K-token prefix from a light
//!   checkpoint (KvSource::Seq) and replies to its own question; both replies equal running each prompt alone. With
//!   the paged pool (default) the prefix pages are shared: the first token comes after the question's prefill only,
//!   and the elastic backing holds the prefix once, in a pool of one capacity that could not hold two copies;
//!   MICRINF_KV_PAGED=0 (a region per sequence, the capacity doubled) copies the rows. Time to first token and the
//!   backed KV bytes are reported for both, and the paged backing shrinks back after the releases.
//!
//! Exactness: under Offload a pass computes part of its expert misses on the CPU, and which ones depends on the slots'
//! contents (the history of every sequence), so replies are compared exactly only with MICRINF_OFFLOAD_CPU_EXPERTS=0
//! (every expert on the GPU: slot or PCIe read, same kernels); otherwise the leading equal tokens are reported.
//! Loads the model, so it runs only with `MICRINF_TEST_MODEL=<model dir>` on an Offload GPU (e.g. an RTX 3080):
//!   MICRINF_OFFLOAD_CPU_EXPERTS=0 MICRINF_TEST_MODEL=<dir> cargo test --release -p micrinf-engine-cuda \
//!     --test offload_sequences -- --nocapture
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, KvSource, Quota, RunOut, Sampling};
use micrinf_engine_cuda::engine::EngineOpts;

/// One engine at a time: each test loads the model (an Offload engine pins most of the host's RAM), and the test
/// harness runs tests on parallel threads.
static ENGINE: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

fn gen(b: &mut CudaBackend, from: From, ids: &[u32], n: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let e = b
        .generate(from, ids, n, &greedy(), &mut |ev| {
            if let GenEvent::Token(t) = ev {
                out.push(t)
            }
        })
        .unwrap();
    assert_eq!(e.n_gen, out.len());
    out
}

/// Prompts started on sequences 0.., run round robin one unit at a time (`rows`: prefill chunk rows, 0 = whole).
fn interleaved(b: &mut CudaBackend, jobs: &[(From, Vec<u32>)], n: u32, rows: usize) -> Vec<Vec<u32>> {
    for (q, (from, ids)) in jobs.iter().enumerate() {
        b.select(q).unwrap();
        b.start(*from, ids, n, &greedy(), Vec::new()).unwrap();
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
            if !matches!(r, RunOut::Yield) {
                done[q] = true;
            }
        }
    }
    outs
}

fn agree(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[test]
fn two_sequences_under_offload() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let _one = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let exact = std::env::var("MICRINF_OFFLOAD_CPU_EXPERTS").as_deref() == Ok("0");
    let cap = 16384;
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = cap;
    o.seqs = 2;
    o.mtp = 0;
    let mut b = CudaBackend::spawn(o).unwrap();
    assert_eq!(b.seqs(), 2, "two sequences under Offload");
    assert!(!b.merged(), "no merged passes under Offload");
    // 6000 tokens: two prefill chunks, KV backing past one step (4096); 700: one chunk
    let prompts = [prompt(6000, 1), prompt(700, 2)];
    let n = 32u32;
    // `strict`: the same prefill chunk boundaries as the reference (a limited unit cuts the prompt elsewhere: other
    // prefill numerics, reported)
    let check = |what: &str, got: &[u32], want: &[u32], strict: bool| {
        if exact && strict {
            assert_eq!(got, want, "{what}");
        } else {
            eprintln!("{what}: leading tokens equal {} of {}", agree(got, want), want.len());
        }
    };

    // ---- reference: one after the other on sequence 0 (turn 1, then a turn from live)
    let mut ref1 = Vec::new();
    let mut ref2 = Vec::new();
    b.select(0).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        b.reset().unwrap();
        let g1 = gen(&mut b, From::Live, p, n);
        let mut t2 = vec![*g1.last().unwrap()];
        t2.extend(prompt(50, 10 + i as u32));
        let g2 = gen(&mut b, From::Live, &t2, n);
        ref1.push(g1);
        ref2.push((t2, g2));
    }
    b.reset().unwrap();

    // ---- interleaved on sequences 0 and 1, whole-prompt units, then 1024-row prefill chunks
    // (whole units last: the final check continues sequence 0 from that run, chunked as its reference)
    for rows in [1024usize, 0] {
        for q in 0..2 {
            b.select(q).unwrap();
            b.reset().unwrap();
        }
        let jobs: Vec<(From, Vec<u32>)> = prompts.iter().map(|p| (From::Live, p.clone())).collect();
        let out1 = interleaved(&mut b, &jobs, n, rows);
        for q in 0..2 {
            check(&format!("interleaved (prefill rows {rows}) turn 1, sequence {q}"), &out1[q], &ref1[q], rows == 0);
        }
        let jobs: Vec<(From, Vec<u32>)> = ref2.iter().map(|(t2, _)| (From::Live, t2.clone())).collect();
        let out2 = interleaved(&mut b, &jobs, n, rows);
        for q in 0..2 {
            check(
                &format!("interleaved (prefill rows {rows}) turn 2 from live, sequence {q}"),
                &out2[q],
                &ref2[q].1,
                rows == 0,
            );
        }
    }
    eprintln!("interleaved: turn 1 and a turn from live {} the sequential replies", if exact { "equal" } else { "vs" });

    // ---- the shared pool: one capacity in all
    let p = b.pool().unwrap();
    eprintln!("pool: capacity {} rows, per sequence {:?}, free {}", p.capacity, p.seqs, p.free_rows);
    assert_eq!(p.capacity, cap, "Offload: one capacity shared by the sequences");
    b.select(1).unwrap();
    let have = p.seqs[0].0;
    assert!(!b.reserve(cap - have + 1).unwrap(), "a reservation past the shared pool is refused");
    assert!(b.reserve(cap - have).unwrap(), "the rest of the pool can be reserved");
    b.release().unwrap();
    let p = b.pool().unwrap();
    assert_eq!(p.seqs[1], (0, 0), "a released sequence holds no rows");

    // ---- sequence 0's conversation is intact after sequence 1 was released: its next turn equals a fresh run's
    b.select(0).unwrap();
    let t3 = prompt(40, 30);
    let g3 = gen(&mut b, From::Live, &t3, n);
    b.reset().unwrap();
    let g1 = gen(&mut b, From::Live, &prompts[0], n);
    let mut t2 = vec![*g1.last().unwrap()];
    t2.extend(prompt(50, 10));
    let _ = gen(&mut b, From::Live, &t2, n);
    let r3 = gen(&mut b, From::Live, &t3, n);
    check("sequence 0 after sequence 1's release, turn 3", &g3, &r3, true);
    eprintln!("offload sequences: done");
}

/// One sequence, no interleaving: a conversation (turn 1, a turn from live) gives the same replies before and after
/// another conversation ran on the engine (the slots' contents changed in between).
#[test]
fn offload_replies_do_not_depend_on_history() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let _one = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let exact = std::env::var("MICRINF_OFFLOAD_CPU_EXPERTS").as_deref() == Ok("0");
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.seqs = 1;
    o.mtp = 0;
    let mut b = CudaBackend::spawn(o).unwrap();
    let n = 32u32;
    let conv = |b: &mut CudaBackend, p: &[u32], salt: u32| {
        b.reset().unwrap();
        let g1 = gen(b, From::Live, p, n);
        let mut t2 = vec![*g1.last().unwrap()];
        t2.extend(prompt(50, salt));
        let g2 = gen(b, From::Live, &t2, n);
        (g1, g2)
    };
    let a = prompt(6000, 1);
    let (a1, a2) = conv(&mut b, &a, 10);
    let _ = conv(&mut b, &prompt(700, 2), 11);
    let (b1, b2) = conv(&mut b, &a, 10);
    eprintln!("history: turn 1 equal {} of {n}, turn 2 equal {} of {n}", agree(&a1, &b1), agree(&a2, &b2));
    if exact {
        assert_eq!(a1, b1, "turn 1 after another conversation");
        assert_eq!(a2, b2, "turn 2 after another conversation");
    }
}

/// A greedy generation started on the selected sequence `seq` (with checkpoints `cps`) run to its end: the tokens, the
/// seconds to the first token and in all.
fn timed(
    b: &mut CudaBackend,
    seq: usize,
    from: From,
    ids: &[u32],
    n: u32,
    cps: Vec<(usize, String)>,
) -> (Vec<u32>, f64, f64) {
    let t0 = std::time::Instant::now();
    b.start(from, ids, n, &greedy(), cps).unwrap();
    let mut out = Vec::new();
    let mut first = None;
    loop {
        let r = b
            .run(seq, Quota::default(), &mut |ev| {
                if let GenEvent::Token(t) = ev {
                    first.get_or_insert_with(|| t0.elapsed().as_secs_f64());
                    out.push(t)
                }
            })
            .unwrap();
        if !matches!(r, RunOut::Yield) {
            break;
        }
    }
    (out, first.unwrap_or(0.0), t0.elapsed().as_secs_f64())
}

#[test]
fn shared_prefix_under_offload() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let _one = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let exact = std::env::var("MICRINF_OFFLOAD_CPU_EXPERTS").as_deref() == Ok("0");
    let pre: usize = std::env::var("MICRINF_P2_PREFIX").ok().and_then(|v| v.parse().ok()).unwrap_or(20000);
    // the prefix ends inside a page (16) and an indexer group (4)
    let p = prompt(pre + 9, 4);
    let qa = prompt(700, 5);
    let qb = prompt(900, 6);
    let n = 32u32;
    let cat = |q: &[u32]| [p.as_slice(), q].concat();
    for paged in [true, false] {
        std::env::set_var("MICRINF_KV_PAGED", if paged { "1" } else { "0" });
        let mode = if paged { "paged pool (shared pages)" } else { "regions (copied rows)" };
        let mut o = EngineOpts::new(std::path::PathBuf::from(&model));
        // (regions copy the prefix: the one shared capacity must hold it twice)
        o.capacity = if paged { (pre + 4096).div_ceil(4096) * 4096 } else { (2 * pre + 8192).div_ceil(4096) * 4096 };
        o.seqs = 2;
        o.mtp = 0;
        let mut b = CudaBackend::spawn(o).unwrap();
        assert_eq!(b.seqs(), 2);
        let start = b.pool().unwrap().backed_bytes;
        // alone, on sequence 0: P + A and P + B (each prefill cut at the end of P, as the shared run's)
        b.select(0).unwrap();
        b.reset().unwrap();
        let (want_a, _, _) = timed(&mut b, 0, From::Live, &cat(&qa), n, vec![(p.len(), "alone-a".into())]);
        b.reset().unwrap();
        let (want_b, ttft_alone, _) = timed(&mut b, 0, From::Live, &cat(&qb), n, vec![(p.len(), "alone-b".into())]);
        b.reset().unwrap();
        // shared: sequence 0 reads P + A (a checkpoint at the end of P), sequence 1 takes P from it and asks B
        let (got_a, _, _) = timed(&mut b, 0, From::Live, &cat(&qa), n, vec![(p.len(), "p".into())]);
        let one = b.pool().unwrap();
        b.select(1).unwrap();
        b.reset().unwrap();
        let t0 = std::time::Instant::now();
        b.load_checkpoint("p", KvSource::Seq(0)).unwrap();
        let load = t0.elapsed().as_secs_f64();
        let (got_b, ttft, _) = timed(&mut b, 1, From::Live, &qb, n, Vec::new());
        let two = b.pool().unwrap();
        eprintln!(
            "{mode}: prefix {} tokens; sequence 1's first token after {:.2} s (prefix taken in {:.1} ms; alone, P + B: {:.2} s); \
             KV backed {:.3} GB with sequence 0 alone, {:.3} GB with both ({} rows shared); start {:.3} GB",
            p.len(),
            load + ttft,
            load * 1e3,
            ttft_alone,
            one.backed_bytes as f64 / 1e9,
            two.backed_bytes as f64 / 1e9,
            two.shared_rows,
            start as f64 / 1e9
        );
        if exact {
            assert_eq!(got_a, want_a, "sequence 0 (the source), {mode}");
            assert_eq!(got_b, want_b, "sequence 1 (the borrower), {mode}");
        } else {
            eprintln!(
                "{mode}: leading tokens equal to the alone runs: {} and {} of {n}",
                agree(&got_a, &want_a),
                agree(&got_b, &want_b)
            );
        }
        if paged {
            assert!(two.shared_rows >= p.len() / 16 * 16, "prefix pages not shared: {two:?}");
            assert!(load + ttft < 0.5 * ttft_alone, "shared prefix: first token after {:.2} s", load + ttft);
            // the prefix is backed once: both sequences hold little more than sequence 0 alone
            assert!(
                two.backed_bytes < one.backed_bytes + (one.backed_bytes - start) / 2,
                "prefix backed twice: {two:?} vs {one:?}"
            );
        }
        // releasing both gives the backing back
        for q in [1, 0] {
            b.select(q).unwrap();
            b.release().unwrap();
        }
        let end = b.pool().unwrap();
        eprintln!("{mode}: after both releases KV backed {:.3} GB, pool {:?}", end.backed_bytes as f64 / 1e9, end.seqs);
        if paged {
            // (regions: each allocated sequence keeps one KV step backed)
            assert!(end.backed_bytes <= start, "backing kept after the releases: {} > {start}", end.backed_bytes);
        }
        drop(b);
    }
    std::env::remove_var("MICRINF_KV_PAGED");
}
