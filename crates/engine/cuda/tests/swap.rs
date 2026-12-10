// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! A conversation on disk (engine_swap.rs): swapped out and back in, persisted and loaded (also by a restarted
//! engine), it continues with exactly the greedy tokens, logits and MTP draft of an uninterrupted run; corrupt and
//! foreign files are refused and leave the sequence empty. Loads the model, so it runs only when
//! `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock); files go to `MICRINF_TEST_KV_DIR` (default the temp
//! dir; use an NVMe directory to measure):
//!   MICRINF_TEST_MODEL=<model dir> MICRINF_TEST_KV_DIR=<dir> \
//!     cargo test --release -p micrinf-engine-cuda --test swap -- --nocapture --test-threads 1
//! `persist_restart_resume_without_prefill` takes the prompt lengths from `MICRINF_TEST_RESUME_TOKENS` (default
//! 20000; e.g. `20000,100000`).
#![cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
use std::time::Instant;

use micrinf_engine_cuda::engine::{swap, Engine, EngineOpts};

fn model() -> Option<PathBuf> {
    let m = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty());
    if m.is_none() {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
    }
    m.map(PathBuf::from)
}

/// A fresh directory for the test's files.
fn kv_dir(tag: &str) -> PathBuf {
    let base = std::env::var_os("MICRINF_TEST_KV_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("micrinf-swap-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

fn opts(model: &Path, capacity: usize, dir: &Path) -> EngineOpts {
    let mut o = EngineOpts::new(model);
    o.capacity = capacity;
    // the swap files go next to the test's files
    o.cache_dir = Some(dir.to_path_buf());
    o
}

fn prefill(e: &mut Engine, ids: &[u32]) -> u32 {
    let (st, n) = e.prefill_cancellable(ids, &mut |_, _| {}, &|| false).unwrap();
    assert_eq!(n, ids.len());
    st.unwrap().token
}

/// What a continuation gives: the MTP draft for the first token (None without the head), the greedy tokens and the
/// logits of every step (bits).
#[derive(Debug, PartialEq)]
struct Cont {
    draft: Option<u32>,
    tokens: Vec<u32>,
    logits: Vec<Vec<u32>>,
}

/// `n` greedy steps after `first` (the token the engine has not consumed yet); with `draft` the MTP head's draft for
/// `first` first (it reads the pending prompt row, so it checks the MTP state).
fn cont(e: &mut Engine, first: u32, n: usize, draft: bool) -> Cont {
    let draft = if draft { e.mtp_resolve(first).unwrap().map(|s| s.token) } else { None };
    let (mut tokens, mut logits) = (vec![first], Vec::new());
    for _ in 0..n {
        tokens.push(e.step(*tokens.last().unwrap()).unwrap().token);
        logits.push(e.logits().iter().map(|x| x.to_bits()).collect());
    }
    tokens.remove(0);
    Cont { draft, tokens, logits }
}

fn same(a: &Cont, b: &Cont, what: &str) {
    eprintln!("{what}: reference {:?} / {:?}\n{what}: got       {:?} / {:?}", a.draft, a.tokens, b.draft, b.tokens);
    assert_eq!(a.draft, b.draft, "{what}: MTP draft");
    assert_eq!(a.tokens, b.tokens, "{what}: greedy tokens");
    assert!(a.logits == b.logits, "{what}: logits differ");
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Copies the persisted pair `src` to `name` with `edit` applied to (state, kv) bytes; `reseal`: the state's
/// checksum recomputed (to reach the checks behind it).
fn variant(src: &Path, name: &str, reseal: bool, edit: impl FnOnce(&mut Vec<u8>, &mut Vec<u8>)) -> PathBuf {
    let dst = src.with_file_name(name);
    let mut st = std::fs::read(src.with_extension("state")).unwrap();
    let mut kv = std::fs::read(src.with_extension("kv")).unwrap();
    edit(&mut st, &mut kv);
    std::fs::write(dst.with_extension("state"), st).unwrap();
    std::fs::write(dst.with_extension("kv"), kv).unwrap();
    if reseal {
        swap::reseal_state(&dst).unwrap();
    }
    dst
}

#[test]
fn swap_and_persist_continue_exactly() {
    let Some(model) = model() else { return };
    let dir = kv_dir("exact");
    let mut e = Engine::new(&opts(&model, 16384, &dir)).unwrap();
    let mtp = e.mtp.is_some();
    // 3002 tokens: an incomplete indexer group (2 raw keys) at the swap / persist points
    let a = prompt(3002, 1);
    let b = prompt(5000, 2);
    // reference: uninterrupted
    e.reset();
    let first = prefill(&mut e, &a);
    let want = cont(&mut e, first, 24, mtp);

    // ---- swap out after 8 tokens, the rows overwritten meanwhile, swap in: the same 24 tokens
    e.reset();
    assert_eq!(prefill(&mut e, &a), first);
    let head = cont(&mut e, first, 8, mtp);
    let t = Instant::now();
    assert!(e.swap_out().unwrap(), "swap out refused");
    eprintln!("swap out of {} tokens: {:.1} ms ({:.1} MB)", e.pos, ms(t), e.swapped_bytes() as f64 / 1e6);
    assert!(e.swapped());
    assert!(!e.swap_out().unwrap(), "a second swap out of the same sequence");
    let swapdir = dir.join(format!("micrinf-kvswap-{}", std::process::id()));
    assert!(swapdir.join("seq0.kv").exists());
    e.kv_scramble().unwrap();
    let t = Instant::now();
    assert!(e.swap_in().unwrap());
    eprintln!("swap in: {:.1} ms", ms(t));
    assert!(!e.swapped() && !swapdir.exists(), "swap file left behind");
    let tail = cont(&mut e, *head.tokens.last().unwrap(), 16, false);
    let got = Cont {
        draft: head.draft,
        tokens: [head.tokens, tail.tokens].concat(),
        logits: [head.logits, tail.logits].concat(),
    };
    same(&want, &got, "swap out / in");
    // a reset drops a swapped-out conversation and its file
    assert!(e.swap_out().unwrap());
    e.reset();
    assert!(!e.swapped() && !swapdir.exists());

    // ---- persisted right after the prefill (MTP row pending), another prompt run meanwhile, loaded
    e.reset();
    assert_eq!(prefill(&mut e, &a), first);
    let path = dir.join("conv");
    let t = Instant::now();
    let bytes = e.persist(&path, &a).unwrap().unwrap();
    eprintln!("persist of {} tokens: {:.1} ms ({:.1} MB)", a.len(), ms(t), bytes as f64 / 1e6);
    e.reset();
    prefill(&mut e, &b);
    let t = Instant::now();
    let p = e.load_persisted(&path).unwrap().expect("not loaded");
    eprintln!("load: {:.1} ms", ms(t));
    assert_eq!((p.pos, &p.tokens), (a.len(), &a));
    same(&want, &cont(&mut e, first, 24, mtp), "persist / load");

    // ---- persisted while swapped out (the swap file cloned), loaded
    e.reset();
    assert_eq!(prefill(&mut e, &a), first);
    assert!(e.swap_out().unwrap());
    let path2 = dir.join("conv-swapped");
    assert!(e.persist(&path2, &[]).unwrap().is_some());
    e.reset();
    let p = e.load_persisted(&path2).unwrap().expect("not loaded");
    assert_eq!((p.pos, p.tokens.len()), (a.len(), 0));
    same(&want, &cont(&mut e, first, 24, mtp), "persist from swap / load");

    // ---- corrupt and foreign files: refused, the sequence left empty
    let refused = |e: &mut Engine, p: &Path, what: &str, error: bool| {
        prefill(e, &b[..100]);
        let r = e.load_persisted(p);
        eprintln!("{what}: {:?}", r.as_ref().map(|x| x.as_ref().map(|p| p.pos)));
        match r {
            Err(_) => assert!(error, "{what}: an error, Ok(None) expected"),
            Ok(None) => assert!(!error, "{what}: Ok(None), an error expected"),
            Ok(Some(_)) => panic!("{what}: loaded"),
        }
        assert_eq!(e.pos, 0, "{what}: the sequence is not empty");
        assert!(!e.swapped());
    };
    let flip = |v: &mut Vec<u8>, at: usize| v[at] ^= 0x10;
    let cases: Vec<(PathBuf, &str, bool)> = vec![
        (variant(&path, "kv-flip", false, |_, kv| flip(kv, kv.len() / 2)), "KV byte flipped", true),
        (variant(&path, "kv-short", false, |_, kv| kv.truncate(kv.len() - 4096)), "KV truncated", true),
        (variant(&path, "st-flip", false, |st, _| flip(st, st.len() / 2)), "state byte flipped", true),
        (variant(&path, "st-short", false, |st, _| st.truncate(st.len() / 3)), "state truncated", true),
        (variant(&path, "metal", false, |st, _| st[..8].copy_from_slice(b"MKVSTAT1")), "Metal state file", false),
        (variant(&path, "junk", false, |st, _| *st = b"not a state file".to_vec()), "foreign file", false),
        (variant(&path, "engine", false, |st, _| st[16..24].copy_from_slice(b"metal\0\0\0")), "other engine", false),
        (variant(&path, "version", true, |st, _| st[8] = 9), "other format version", false),
        (variant(&path, "model", true, |st, _| flip(st, 24)), "other model", false),
        (
            variant(&path, "kvfmt", true, |st, _| st[32..40].copy_from_slice(&0u64.to_le_bytes())),
            "other KV format",
            false,
        ),
        (variant(&path, "layout", true, |st, _| st[64] ^= 1), "other row layout", false),
    ];
    for (p, what, error) in &cases {
        refused(&mut e, p, what, *error);
    }
    let _ = std::fs::remove_file(cases[0].0.with_extension("kv"));
    refused(&mut e, &cases[0].0, "KV file missing", true);
    refused(&mut e, &dir.join("missing"), "no files", true);
    // the engine is not poisoned: the original still loads and continues exactly
    assert_eq!(e.load_persisted(&path).unwrap().map(|p| p.pos), Some(a.len()));
    same(&want, &cont(&mut e, first, 24, mtp), "load after refusals");
    drop(e);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn persist_restart_resume_without_prefill() {
    let Some(model) = model() else { return };
    let sizes: Vec<usize> = std::env::var("MICRINF_TEST_RESUME_TOKENS")
        .unwrap_or_else(|_| "20000".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let cap = (sizes.iter().max().unwrap() + 8192).div_ceil(2048) * 2048;
    let dir = kv_dir("resume");
    // first run: prefill, persist (at shutdown), the reference continuation
    let mut runs = Vec::new();
    {
        let mut e = Engine::new(&opts(&model, cap, &dir)).unwrap();
        let mtp = e.mtp.is_some();
        for (k, &n) in sizes.iter().enumerate() {
            let ids = prompt(n, 3 + k as u32);
            e.reset();
            let t = Instant::now();
            let first = prefill(&mut e, &ids);
            let prefill_ms = ms(t);
            let path = dir.join(format!("seq{k}"));
            let t = Instant::now();
            let bytes = e.persist(&path, &ids).unwrap().unwrap();
            let persist_ms = ms(t);
            let want = cont(&mut e, first, 16, mtp);
            runs.push((n, ids, path, first, want, prefill_ms, persist_ms, bytes, mtp));
        }
    }
    // restarted engine: load, continue
    let mut e = Engine::new(&opts(&model, cap, &dir)).unwrap();
    let mut table = Vec::new();
    for (n, ids, path, first, want, prefill_ms, persist_ms, bytes, mtp) in &runs {
        e.reset();
        let t = Instant::now();
        let p = e.load_persisted(path).unwrap().expect("not loaded");
        let load_ms = ms(t);
        assert_eq!((p.pos, &p.tokens), (*n, ids));
        same(want, &cont(&mut e, *first, 16, *mtp), &format!("restart at {n} tokens"));
        table.push(format!(
            "{n:>7} tokens: prefill {prefill_ms:>8.0} ms | persist {persist_ms:>6.0} ms | load {load_ms:>6.0} ms \
             ({:.2} GB, {:.1} GB/s) | first token {:.0}x sooner",
            *bytes as f64 / 1e9,
            *bytes as f64 / 1e6 / load_ms,
            prefill_ms / load_ms
        ));
    }
    drop(e);
    std::fs::remove_dir_all(&dir).unwrap();
    eprintln!("{}", table.join("\n"));
}

/// The Mac `swap` scenario on sequences (backend level, engine_seq.rs + engine_swap.rs): an idle conversation is
/// swapped out when the KV pool is short for the others, its rows return to the pool (`pool` reports 0 for it), and
/// its next turn brings them back and continues exactly as an uninterrupted conversation; a seeded sampled turn as
/// well. Then a persisted sequence is loaded into another sequence and continues exactly.
#[test]
fn idle_sequence_swapped_out_for_others() {
    use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Sampling};
    let Some(model) = model() else { return };
    let dir = kv_dir("seqs");
    let cap = 16384;
    let mut o = opts(&model, cap, &dir);
    o.seqs = 3;
    // room for one long conversation and a little: the second long one needs the first's rows
    o.kv_pool = cap + 4096;
    let mut b = CudaBackend::spawn(o).unwrap();
    assert_eq!(b.seqs(), 3);
    let greedy = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    };
    let sampled = Sampling { temperature: 0.8, top_p: 0.95, top_k: 40, seed: Some(11), ..greedy.clone() };
    let gen = |b: &mut CudaBackend, from: From, ids: &[u32], n: u32, s: &Sampling| -> Vec<u32> {
        let mut out = Vec::new();
        b.generate(from, ids, n, s, &mut |ev| {
            if let GenEvent::Token(t) = ev {
                out.push(t)
            }
        })
        .unwrap();
        out
    };
    let a = prompt(9002, 1);
    let n = 24;
    // reference on sequence 0: turn 1, turn 2 (greedy), turn 3 (sampled), uninterrupted
    b.select(0).unwrap();
    let g1 = gen(&mut b, From::Live, &a, n, &greedy);
    let mut t2 = vec![*g1.last().unwrap()];
    t2.extend(prompt(60, 5));
    let g2 = gen(&mut b, From::Live, &t2, n, &greedy);
    let mut t3 = vec![*g2.last().unwrap()];
    t3.extend(prompt(40, 6));
    let g3 = gen(&mut b, From::Live, &t3, n, &sampled);

    // the same conversation on sequence 1; sequence 2 needs the room: the idle sequence 1 is swapped out
    b.select(0).unwrap();
    b.release().unwrap();
    b.select(1).unwrap();
    assert_eq!(gen(&mut b, From::Live, &a, n, &greedy), g1);
    b.select(2).unwrap();
    assert!(!b.reserve(12000).unwrap(), "the pool should be short");
    b.select(1).unwrap();
    let t = Instant::now();
    assert!(b.swap_out().unwrap(), "swap out refused");
    eprintln!("sequences: idle sequence 1 ({} tokens) swapped out in {:.1} ms", a.len() + n as usize - 1, ms(t));
    let p = b.pool().unwrap();
    assert_eq!(p.seqs[1].0, 0, "a swapped-out sequence holds no rows: {:?}", p.seqs);
    b.select(2).unwrap();
    assert!(b.reserve(12000).unwrap(), "room after the swap");
    let other = gen(&mut b, From::Live, &prompt(8000, 3), n, &greedy);
    assert_eq!(other.len(), n as usize);
    // turn 2 of the swapped conversation: no room until sequence 2 releases its rows
    b.select(1).unwrap();
    assert!(!b.reserve(a.len() + 100).unwrap(), "still swapped: no room");
    b.select(2).unwrap();
    b.release().unwrap();
    b.select(1).unwrap();
    let t = Instant::now();
    assert!(b.reserve(a.len() + 100).unwrap());
    eprintln!("sequences: swapped in in {:.1} ms", ms(t));
    assert_eq!(gen(&mut b, From::Live, &t2, n, &greedy), g2, "turn 2 after swap in");
    // swapped out again, turn 3 (sampled) brings it back through the generation itself
    assert!(b.swap_out().unwrap());
    assert_eq!(gen(&mut b, From::Live, &t3, n, &sampled), g3, "turn 3 (sampled) after swap out");

    // persist sequence 1, load it into sequence 0: the next turn continues exactly
    let path = dir.join("seq1");
    b.select(1).unwrap();
    b.release().unwrap();
    assert_eq!(gen(&mut b, From::Live, &a, n, &greedy), g1);
    let t = Instant::now();
    let bytes = b.persist(&path, &[]).unwrap().unwrap();
    eprintln!("sequences: persisted {:.1} MB in {:.1} ms", bytes as f64 / 1e6, ms(t));
    b.release().unwrap();
    b.select(0).unwrap();
    let t = Instant::now();
    let pz = b.load_persisted(&path).unwrap().unwrap();
    eprintln!("sequences: loaded {} tokens into sequence 0 in {:.1} ms", pz.pos, ms(t));
    assert_eq!(pz.pos, a.len() + n as usize - 1);
    assert_eq!(gen(&mut b, From::Live, &t2, n, &greedy), g2, "turn 2 after persist / load into another sequence");

    // a full slot of a long conversation through the pinned staging buffers (formerly a pageable copy)
    let t = Instant::now();
    b.save("s").unwrap();
    eprintln!("sequences: slot save of {} tokens in {:.1} ms", a.len() + 2 * n as usize, ms(t));
    let t = Instant::now();
    b.load("s").unwrap();
    eprintln!("sequences: slot load in {:.1} ms", ms(t));
    assert_eq!(gen(&mut b, From::Live, &t3, n, &sampled), g3, "turn 3 after slot save / load");
    let _ = std::fs::remove_dir_all(&dir);
}
