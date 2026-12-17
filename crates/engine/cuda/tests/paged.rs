// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Light checkpoints and the paged KV pool on the model (engine_ckpt.rs, engine_pages.rs), greedy (MTP cycles k = 1
//! and plain decode steps):
//! - a light checkpoint restored over the sequence's own rows (after the context went elsewhere), and over the rows
//!   of a full snapshot, continues exactly as the run without a checkpoint (positions inside an indexer group);
//! - every pass through a pool of one sequence (identity table) gives the contiguous engine's tokens and logits;
//! - two sequences sharing a long prefix (default 20K tokens; MICRINF_P2_PREFIX) through shared pages (copy-on-write of
//!   the partial last page) and through copied pages (P2a) give the tokens of separate runs, each continuing after
//!   the other wrote; the KV bytes in use are reported.
//!
//! Loads the model: runs only with `MICRINF_TEST_MODEL=<model dir>` (under the GPU lock):
//!   MICRINF_TEST_MODEL=<dir> cargo test --release -p micrinf-engine-cuda --test paged -- --nocapture --test-threads=1
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::engine::{Engine, EngineOpts, KvSrc, Step};

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// Greedy continuation after the step `st` of the last prompt token: `n` tokens through MTP cycles (k = 1) when
/// `mtp`, else decode steps. Returns the tokens and the state to continue from (last token, next draft).
fn gen(e: &mut Engine, st: Step, n: usize, mtp: bool) -> (Vec<u32>, (u32, u32)) {
    let mut tok = st.token;
    let mut out = vec![tok];
    if mtp {
        let d = e.mtp_resolve(tok).unwrap().expect("pending MTP row").token;
        let more = gen_more(e, (tok, d), n - 1, true);
        out.extend(&more.0);
        return (out, more.1);
    }
    while out.len() < n {
        tok = e.step(tok).unwrap().token;
        out.push(tok);
    }
    (out, (tok, 0))
}

/// `n` more tokens from (last token, next draft).
fn gen_more(e: &mut Engine, from: (u32, u32), n: usize, mtp: bool) -> (Vec<u32>, (u32, u32)) {
    let (mut tok, mut d) = from;
    let mut out = Vec::new();
    let mut stats = micrinf_engine_cuda::spec::SpecStats::default();
    while out.len() < n {
        if mtp {
            let (em, nd, _) = micrinf_engine_cuda::spec::cycle(
                e,
                tok,
                d,
                1,
                n - out.len(),
                &[],
                &mut micrinf_engine_cuda::spec::greedy,
                &mut stats,
            )
            .unwrap();
            out.extend(&em);
            tok = *em.last().unwrap();
            d = nd;
        } else {
            tok = e.step(tok).unwrap().token;
            out.push(tok);
        }
    }
    (out, (tok, d))
}

fn prefill(e: &mut Engine, ids: &[u32]) -> Step {
    e.prefill_chunked(ids, &mut |_, _| {}, &|| false).unwrap().0.unwrap()
}

/// Prefill of `ids`, then [`gen`].
fn turn(e: &mut Engine, ids: &[u32], n: usize, mtp: bool) -> (Vec<u32>, (u32, u32)) {
    let st = prefill(e, ids);
    gen(e, st, n, mtp)
}

fn fresh(e: &mut Engine) {
    e.reset();
    e.penalty_reset(0.0, 0.0);
}

#[test]
fn checkpoints_and_paged_pool() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let pre: usize = std::env::var("MICRINF_P2_PREFIX").ok().and_then(|v| v.parse().ok()).unwrap_or(20000);
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = (2 * pre + 8192).div_ceil(2048) * 2048;
    o.mtp = 1;
    let mut e = Engine::new(&o).unwrap();
    let n = 32;

    // ---- light checkpoints (contiguous KV)
    // the checkpoint inside an indexer group (3001 = 4 x 750 + 1) and past 2051 tokens (QSA)
    let p = prompt(3001, 1);
    let a = prompt(301, 2);
    let b = prompt(257, 3);
    for mtp in [true, false] {
        fresh(&mut e);
        prefill(&mut e, &p);
        let want = turn(&mut e, &a, n, mtp).0;
        // checkpoint after P; the context goes on with B (rows past P overwritten, recurrent state changed)
        fresh(&mut e);
        prefill(&mut e, &p);
        let cp = e.snapshot_state().unwrap();
        let full = e.snapshot().unwrap();
        assert!(cp.is_light() && cp.pos == p.len());
        eprintln!(
            "light checkpoint at {}: {:.1} MB (full snapshot {:.1} MB)",
            cp.pos,
            cp.bytes() as f64 / 1e6,
            full.bytes() as f64 / 1e6
        );
        turn(&mut e, &b, 8, mtp);
        e.restore_state(&cp, KvSrc::Live).unwrap();
        let got = turn(&mut e, &a, n, mtp).0;
        assert_eq!(got, want, "restore_state over the live rows (MTP {mtp})");
        // over a full snapshot's rows after a reset (rows zeroed)
        fresh(&mut e);
        e.restore_state(&cp, KvSrc::Snap(&full)).unwrap();
        let got = turn(&mut e, &a, n, mtp).0;
        assert_eq!(got, want, "restore_state over a full snapshot's rows (MTP {mtp})");
        eprintln!("checkpoint restore = no checkpoint (MTP {mtp}): {:?}", &want[..8]);
    }

    // ---- one sequence through the pool (identity table) = contiguous, logits bit-equal
    fresh(&mut e);
    prefill(&mut e, &p);
    let st = prefill(&mut e, &a);
    let l0 = e.logits();
    let want = gen(&mut e, st, n, true).0;
    e.kv_pages_init(1).unwrap();
    fresh(&mut e);
    prefill(&mut e, &p);
    let st = prefill(&mut e, &a);
    assert!(e.logits() == l0, "paged (identity) logits differ from contiguous");
    let got = gen(&mut e, st, n, true).0;
    assert_eq!(got, want, "paged (identity) tokens");
    eprintln!("pool of one sequence = contiguous (tokens and logits)");

    // ---- two sequences sharing a long prefix
    let p = prompt(pre + 9, 4); // ends inside a page (16) and a group (4)
    let a = prompt(700, 5);
    let b = prompt(900, 6);
    e.kv_pages_init(0).unwrap();
    // separate runs (contiguous KV): P + A, P + B, each continued by m tokens
    let m = 16;
    let mut want = Vec::new();
    for s in [&a, &b] {
        fresh(&mut e);
        prefill(&mut e, &p);
        let (mut t, from) = turn(&mut e, s, n, true);
        t.extend(gen_more(&mut e, from, m, true).0);
        want.push(t);
    }
    for share in [true, false] {
        e.kv_pages_init(2).unwrap();
        let pool0 = e.kv_pool();
        // sequence 0: the prefix, a checkpoint at its end
        e.kv_select(0).unwrap();
        fresh(&mut e);
        prefill(&mut e, &p);
        let cp = e.snapshot_state().unwrap();
        // sequence 1: the prefix from sequence 0's pages, its own suffix and reply (writes the shared partial page)
        e.kv_select(1).unwrap();
        fresh(&mut e);
        let t0 = std::time::Instant::now();
        // (copy_prefix shares the pages; MICRINF_KV_SHARE=0 copies them)
        std::env::set_var("MICRINF_KV_SHARE", if share { "1" } else { "0" });
        e.restore_state(&cp, KvSrc::Seq(0)).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let pool1 = e.kv_pool();
        let (mut got1, from1) = turn(&mut e, &b, n, true);
        let end1 = e.snapshot_state().unwrap();
        // sequence 0 goes on from its checkpoint (its pages untouched by sequence 1)
        e.kv_select(0).unwrap();
        e.restore_state(&cp, KvSrc::Live).unwrap();
        let (mut got0, from0) = turn(&mut e, &a, n, true);
        got0.extend(gen_more(&mut e, from0, m, true).0);
        // and sequence 1 continues
        e.kv_select(1).unwrap();
        e.restore_state(&end1, KvSrc::Live).unwrap();
        got1.extend(gen_more(&mut e, from1, m, true).0);
        let pool = e.kv_pool();
        let mode = if share { "shared pages (P2b)" } else { "copied pages (P2a)" };
        assert_eq!(got0, want[0], "sequence 0 (the source), {mode}");
        assert_eq!(got1, want[1], "sequence 1 (the borrower), {mode}");
        let used = pool.used_rows();
        let sep: usize = [&a, &b].iter().map(|s| (p.len() + s.len() + n + m + 1).div_ceil(16) * 16).sum();
        eprintln!(
            "{mode}: prefix {} tokens taken in {:.1} ms; pool after both replies: {} rows in use ({:.2} GB), {} shared, \
             {} pages copied on write (start {}); separate sequences would hold {} rows ({:.2} GB)",
            p.len(),
            dt * 1e3,
            used,
            (used * pool.row_bytes) as f64 / 1e9,
            pool.shared_rows,
            pool.cow_pages,
            pool0.cow_pages,
            sep,
            (sep * pool.row_bytes) as f64 / 1e9
        );
        if share {
            assert!(pool1.shared_rows >= p.len() / 16 * 16, "prefix pages not shared: {pool1:?}");
            assert!(pool.cow_pages >= 1 && pool.cow_pages <= 4, "copy-on-write pages: {}", pool.cow_pages);
            // (page rounding of each sequence, the copied partial page, verify rows past the position)
            assert!(
                used + p.len() / 16 * 16 <= sep + 256,
                "shared pages not saved: {used} rows in use, {sep} separate"
            );
        } else {
            assert_eq!(pool.shared_rows, 0);
        }
        // releasing both returns every page
        for q in [0, 1] {
            e.kv_select(q).unwrap();
            e.kv_release();
        }
        let pl = e.kv_pool();
        assert_eq!(pl.free_rows, pl.capacity, "pages leaked: {pl:?}");
    }
    e.kv_pages_init(0).unwrap();

    std::env::remove_var("MICRINF_KV_SHARE");

    // ---- over engine sequences (engine_seq.rs): KvSrc::Seq copies the source's region (MICRINF_KV_PAGED=0, P2a)
    // or shares its pages (the paged pool, P2b)
    for paged in [false, true] {
        std::env::set_var("MICRINF_KV_PAGED", if paged { "1" } else { "0" });
        assert_eq!(e.seq_init(2, 0).unwrap(), 2);
        let mode = if paged { "paged pool (shared pages)" } else { "regions (copied rows)" };
        e.select(0).unwrap();
        fresh(&mut e);
        prefill(&mut e, &p);
        let cp = e.snapshot_state().unwrap();
        e.select(1).unwrap();
        fresh(&mut e);
        let t0 = std::time::Instant::now();
        e.restore_state(&cp, KvSrc::Seq(0)).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let (mut got1, from1) = turn(&mut e, &b, n, true);
        e.select(0).unwrap();
        e.restore_state(&cp, KvSrc::Live).unwrap();
        let (mut got0, from0) = turn(&mut e, &a, n, true);
        got0.extend(gen_more(&mut e, from0, m, true).0);
        e.select(1).unwrap();
        got1.extend(gen_more(&mut e, from1, m, true).0);
        assert_eq!(got0, want[0], "sequence 0 (the source), {mode}");
        assert_eq!(got1, want[1], "sequence 1 (the borrower), {mode}");
        let pl = e.pool();
        eprintln!(
            "engine sequences, {mode}: prefix {} tokens taken in {:.1} ms; both = separate runs; pool {:?}",
            p.len(),
            dt * 1e3,
            pl
        );
        if paged {
            assert!(pl.shared_rows >= p.len() / 16 * 16, "prefix pages not shared: {pl:?}");
        }
        for q in [1, 0] {
            e.select(q).unwrap();
            e.release();
        }
    }
    std::env::remove_var("MICRINF_KV_PAGED");
}
