//! Several sequences on one engine: interleaving, swapping to the SSD, shared prefix pages.
//!
//! Several sequences on one engine (engine/seq.rs, `MetalBackend::start` / `run`): greedy replies of sequences whose
//! work units are interleaved (small prefill chunks, one decode cycle at a time, KV regions that grow, move and get
//! compacted in a small pool) equal the replies of the same prompts run one after the other on sequence 0, and a
//! sequence's conversation continues correctly after the others ran.
//!
//! Swap of an idle sequence's KV to the SSD (engine/swap.rs): a conversation swapped out while another sequence uses
//! the pool, then swapped back in (into a different region), continues with exactly the greedy tokens of an
//! uninterrupted run; a copy of its prefix while it is swapped out comes from the file; a conversation persisted
//! (prefix cache across restarts) and loaded into another sequence continues exactly too.
//!
//! Paged KV (engine/seq.rs): a prefix shared between sequences through refcounted pages, with copy-on-write of the
//! partial last page, gives every sequence exactly the tokens it gets alone. The source sequence writes into the
//! shared page after the share (its copy is taken then), the borrower writes its own suffix; greedy (MTP cycles, then
//! merged passes) and sampled (MTP cycles); the source's conversation continues correctly afterwards.
use crate::{greedy, prompt};
use micrinf_engine_metal::backend::{From, GenEvent, KvSource, MetalBackend, Quota, RunOut, Sampling};
use micrinf_engine_metal::engine::{Engine, EngineOpts};

/// Runs a started generation on `seq` to its end in units of `quota`.
fn finish(b: &mut MetalBackend, seq: usize, quota: &Quota, out: &mut Vec<u32>) -> RunOut {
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

#[test]
fn interleaved_sequences_match_sequential() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 10240;
    o.mtp = 1;
    o.seqs = 3;
    let mut b = MetalBackend::spawn(o).unwrap();
    // 2600 tokens: sparse attention (> 2051) and two chunks; 700: dense; 3100: sparse
    let prompts = [prompt(2600, 1), prompt(700, 2), prompt(3100, 3)];
    let n = 24u32;
    // the same prefill chunks as the interleaved run below (the chunk size changes prefill numerics: the DeltaNet
    // kernels differ below 256 rows and the QSA selection is not bit-exact, so 2048-row chunks may give other greedy
    // tokens on these random prompts)
    let all = Quota { prefill_rows: 256, ..Quota::default() };
    // sequential reference on sequence 0
    let mut want = Vec::new();
    for p in &prompts {
        b.select(0).unwrap();
        b.release().unwrap();
        b.start(From::Live, p, n, &greedy(), None, vec![]).unwrap();
        let mut out = Vec::new();
        assert!(matches!(finish(&mut b, 0, &all, &mut out), RunOut::Done(_)));
        want.push(out);
    }
    // (information: the same with 2048-row chunks)
    for (s, p) in prompts.iter().enumerate() {
        b.select(0).unwrap();
        b.release().unwrap();
        b.start(From::Live, p, n, &greedy(), None, vec![]).unwrap();
        let mut out = Vec::new();
        finish(&mut b, 0, &Quota::default(), &mut out);
        let same = out.iter().zip(&want[s]).take_while(|(a, b)| a == b).count();
        eprintln!("prompt {s}: 2048-row chunks agree with 256-row chunks for {same} of {n} tokens");
    }
    // a follow-up turn of conversation 0
    let follow = prompt(300, 9);
    let want_follow = {
        b.select(0).unwrap();
        b.release().unwrap();
        b.start(From::Live, &prompts[0], n, &greedy(), None, vec![]).unwrap();
        let mut out = Vec::new();
        finish(&mut b, 0, &all, &mut out);
        // live = prompt + reply[..-1]; continue with the reply's last token + the follow-up
        let mut next = vec![*out.last().unwrap()];
        next.extend(&follow);
        b.start(From::Live, &next, n, &greedy(), None, vec![]).unwrap();
        let mut out2 = Vec::new();
        finish(&mut b, 0, &all, &mut out2);
        out2
    };

    // interleaved: every sequence started, then one unit each in turn, 256-row prefill chunks
    for s in 0..3 {
        b.select(s).unwrap();
        b.release().unwrap();
    }
    for (s, p) in prompts.iter().enumerate() {
        b.select(s).unwrap();
        assert!(b.reserve(p.len() + 64).unwrap(), "sequence {s}: no room");
        b.start(From::Live, p, n, &greedy(), None, vec![]).unwrap();
    }
    let unit = Quota { units: 1, prefill_rows: 256, ..Quota::default() };
    let mut got = vec![Vec::new(); 3];
    let mut done = [false; 3];
    while !done.iter().all(|&d| d) {
        for s in 0..3 {
            if done[s] {
                continue;
            }
            let mut out = std::mem::take(&mut got[s]);
            let r = b
                .run(s, unit.clone(), &mut |ev| {
                    if let GenEvent::Token(t) = ev {
                        out.push(t)
                    }
                })
                .unwrap();
            got[s] = out;
            match r {
                RunOut::Yield => {}
                RunOut::Done(_) => done[s] = true,
                RunOut::Blocked { need } => panic!("sequence {s} blocked ({need} rows): pool {:?}", b.pool().unwrap()),
            }
        }
    }
    eprintln!("pool after the interleaved run: {:?}", b.pool().unwrap());
    let bad: Vec<usize> = (0..3).filter(|&s| got[s] != want[s]).collect();
    assert!(bad.is_empty(), "sequences {bad:?} differ: got {got:?} want {want:?}");
    // a larger pool keeps every sequence (regions keep their bases; MTP rows too)
    let r = b.resize(16384).unwrap();
    assert_eq!(r.capacity, 16384);
    // conversation 0 continues after the others ran (its region may have moved)
    b.select(0).unwrap();
    let mut next = vec![*got[0].last().unwrap()];
    next.extend(&follow);
    b.start(From::Live, &next, n, &greedy(), None, vec![]).unwrap();
    let mut out2 = Vec::new();
    finish(&mut b, 0, &unit, &mut out2);
    assert_eq!(out2, want_follow, "follow-up of sequence 0");
    // sequence 2 from its snap (the state after its prompt; a light snap with several sequences): fed its first
    // reply token, it continues as before
    b.select(2).unwrap();
    b.start(From::Snap, &want[2][..1], n - 1, &greedy(), None, vec![]).unwrap();
    let mut out3 = Vec::new();
    finish(&mut b, 2, &unit, &mut out3);
    assert_eq!(out3[..], want[2][1..], "sequence 2 from its snap");

    // a prompt prefix copied from another sequence (KvSource::Seq): sequence 0 prefills prompt 0 with a checkpoint at
    // 1500 tokens; sequence 1 restores it over sequence 0's rows and prefills the rest: the same reply
    use micrinf_engine_metal::backend::KvSource;
    b.select(0).unwrap();
    b.release().unwrap();
    b.start(From::Live, &prompts[0], n, &greedy(), None, vec![(1500, "cp".into())]).unwrap();
    let mut o0 = Vec::new();
    finish(&mut b, 0, &unit, &mut o0);
    // (the checkpoint ends a chunk at 1500: other chunk boundaries than `want[0]`, so possibly other tokens)
    b.select(1).unwrap();
    b.release().unwrap();
    assert!(b.reserve(prompts[0].len() + 64).unwrap());
    b.load_checkpoint("cp", KvSource::Seq(0)).unwrap();
    b.start(From::Live, &prompts[0][1500..], n, &greedy(), None, vec![]).unwrap();
    let mut o1 = Vec::new();
    finish(&mut b, 1, &unit, &mut o1);
    assert_eq!(o1, o0, "sequence 1 from sequence 0's prefix");
}

/// Greedy tokens after `first` and the logits of every step (compared bit for bit).
fn decode(e: &mut Engine, first: u32, n: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let (mut out, mut lg) = (vec![first], Vec::new());
    for _ in 0..n {
        out.push(e.step(*out.last().unwrap()).unwrap().token);
        lg.push(e.logits().iter().map(|x| x.to_bits()).collect());
    }
    out.remove(0);
    (out, lg)
}

#[test]
fn swapped_out_sequence_continues_exactly() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 2;
    let mut e = Engine::new(&o).unwrap();
    let a = prompt(3000, 1);
    let b = prompt(9000, 2);
    // reference: sequence 0 alone, 24 tokens
    e.select(0).unwrap();
    assert!(e.reserve(a.len() + 64).unwrap());
    let first = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    let want = decode(&mut e, first, 24);
    e.release();
    // the same with a swap after 8 tokens while sequence 1 takes the pool
    assert!(e.reserve(a.len() + 64).unwrap());
    let first2 = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    assert_eq!(first2, first);
    let mut got = decode(&mut e, first2, 8);
    let base_before = e.region().base;
    let t = std::time::Instant::now();
    assert!(e.swap_out().unwrap(), "swap out refused");
    eprintln!(
        "swap out of {} tokens: {:.1} ms ({:.1} MB)",
        a.len() + 8,
        t.elapsed().as_secs_f64() * 1e3,
        e.swapped_bytes() as f64 / 1e6
    );
    assert!(e.swapped(0) && e.region().len == 0);
    e.select(1).unwrap();
    assert!(e.reserve(b.len() + 64).unwrap());
    let _ = e.prefill(&b, &mut |_, _| {}).unwrap();
    // copy a's prefix (from its swap file) into sequence 1's region, as the scheduler does for a shared prefix
    e.copy_prefix(0, 2000).unwrap();
    e.release();
    // sequence 1 takes the front of the pool, so sequence 0 comes back elsewhere
    assert!(e.reserve(4096).unwrap());
    e.select(0).unwrap();
    let t = std::time::Instant::now();
    assert!(e.reserve(a.len() + 64).unwrap(), "swap in refused");
    eprintln!("swap in: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert!(!e.swapped(0));
    eprintln!("region before {base_before}, after {}", e.region().base);
    let last = *got.0.last().unwrap();
    let more = decode(&mut e, last, 16);
    got.0.extend(more.0);
    got.1.extend(more.1);
    eprintln!("reference {:?}\nswapped   {:?}", want.0, got.0);
    assert_eq!(got.0, want.0, "greedy tokens after a swap out / in");
    assert!(got.1 == want.1, "logits after a swap out / in differ");

    // persistent prefix cache: the conversation saved after 8 tokens, loaded into the OTHER sequence, continues
    // exactly as well (its raw indexer key ring is another slot's)
    e.release();
    assert!(e.reserve(a.len() + 64).unwrap());
    let first3 = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    let head = decode(&mut e, first3, 8);
    let dir = std::env::temp_dir().join(format!("micrinf-swap-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("conv");
    let t = std::time::Instant::now();
    let bytes = e.persist(&path).unwrap().unwrap();
    eprintln!("persist: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    e.release();
    e.select(1).unwrap();
    e.release();
    // a corrupt state file (truncated) is refused with an error, not a panic, and leaves the sequence usable
    let bad = dir.join("bad");
    std::fs::copy(path.with_extension("kv"), bad.with_extension("kv")).unwrap();
    let st = std::fs::read(path.with_extension("state")).unwrap();
    std::fs::write(bad.with_extension("state"), &st[..st.len() - 1000]).unwrap();
    assert!(e.load_persisted(&bad).is_err(), "a truncated state file was loaded");
    let t = std::time::Instant::now();
    let pos = e.load_persisted(&path).unwrap().expect("not loaded");
    eprintln!("load: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(pos, a.len() + 8);
    let tail = decode(&mut e, *head.0.last().unwrap(), 16);
    let _ = std::fs::remove_dir_all(&dir);
    let (mut t, mut l) = head;
    t.extend(tail.0);
    l.extend(tail.1);
    eprintln!("persisted {bytes} bytes; restored {t:?}");
    assert_eq!(t, want.0, "greedy tokens after persist / load");
    assert!(l == want.1, "logits after persist / load differ");
}

fn sampling(temp: f32) -> Sampling {
    Sampling {
        temperature: temp,
        top_p: if temp > 0.0 { 0.9 } else { 1.0 },
        top_k: if temp > 0.0 { 40 } else { 0 },
        presence_penalty: 0.0,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: Some(1234),
    }
}

/// Runs `seq` in units of `quota` until it ends; tokens to `out`. Stops early (returns false) when `until_cp` and a
/// checkpoint event was seen.
fn run(b: &mut MetalBackend, seq: usize, quota: &Quota, out: &mut Vec<u32>, until_cp: bool) -> bool {
    loop {
        let mut cp = false;
        let r = b
            .run(seq, quota.clone(), &mut |ev| match ev {
                GenEvent::Token(t) => out.push(t),
                GenEvent::Checkpoint(..) => cp = true,
                _ => {}
            })
            .unwrap();
        match r {
            RunOut::Yield if until_cp && cp => return false,
            RunOut::Yield => {}
            RunOut::Done(_) => return true,
            RunOut::Blocked { need } => panic!("sequence {seq} blocked ({need} rows): {:?}", b.pool().unwrap()),
        }
    }
}

#[test]
fn shared_prefix_pages_copy_on_write() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 8192;
    o.mtp = 1;
    o.seqs = 3;
    let mut b = MetalBackend::spawn(o).unwrap();
    // the shared prefix ends inside a page (1500 = 93 x 16 + 12; also inside a 64- or 256-token page)
    let cut = 1500usize;
    let a = prompt(cut, 1);
    let p0: Vec<u32> = a.iter().copied().chain(prompt(200, 2)).collect();
    let p1: Vec<u32> = a.iter().copied().chain(prompt(300, 3)).collect();
    let follow = prompt(120, 4);
    let n = 24u32;
    let unit = Quota { units: 1, prefill_rows: 256, ..Quota::default() };
    let cps = || vec![(cut, "cp".to_string())];
    for temp in [0.0f32, 0.8] {
        let s = sampling(temp);
        // references: each prompt alone on sequence 0 (same chunk boundaries: the checkpoint ends a chunk)
        let mut want = Vec::new();
        for p in [&p0, &p1] {
            b.select(0).unwrap();
            b.release().unwrap();
            b.start(From::Live, p, n, &s, None, cps()).unwrap();
            let mut out = Vec::new();
            run(&mut b, 0, &unit, &mut out, false);
            want.push(out);
        }
        // and the follow-up turns of both conversations
        let follow_of = |b: &mut MetalBackend, p: &[u32]| {
            b.select(0).unwrap();
            b.release().unwrap();
            b.start(From::Live, p, n, &s, None, cps()).unwrap();
            let mut out = Vec::new();
            run(b, 0, &unit, &mut out, false);
            let mut next = vec![*out.last().unwrap()];
            next.extend(&follow);
            b.start(From::Live, &next, n, &s, None, vec![]).unwrap();
            let mut out2 = Vec::new();
            run(b, 0, &unit, &mut out2, false);
            out2
        };
        let want_follow = follow_of(&mut b, &p0);
        let want_follow1 = follow_of(&mut b, &p1);
        let base = b.pool().unwrap();
        // shared run: sequence 0 prefills up to the checkpoint, sequence 1 maps its pages, then both go on
        for q in 0..3 {
            b.select(q).unwrap();
            b.release().unwrap();
        }
        b.select(0).unwrap();
        assert!(b.reserve(p0.len() + 64).unwrap());
        b.start(From::Live, &p0, n, &s, None, cps()).unwrap();
        let mut got0 = Vec::new();
        assert!(!run(&mut b, 0, &unit, &mut got0, true), "no checkpoint event");
        b.select(1).unwrap();
        b.load_checkpoint("cp", KvSource::Seq(0)).unwrap();
        let shared = b.pool().unwrap();
        eprintln!("after the share: {shared:?}");
        assert!(shared.shared_rows >= cut / shared.page * shared.page, "prefix pages not shared");
        b.start(From::Live, &p1[cut..], n, &s, None, vec![]).unwrap();
        let mut got1 = Vec::new();
        // one unit each in turn (sequence 0 writes into the shared partial page first)
        let (mut d0, mut d1) = (false, false);
        while !(d0 && d1) {
            if !d0 {
                d0 = run_one(&mut b, 0, &unit, &mut got0);
            }
            if !d1 {
                d1 = run_one(&mut b, 1, &unit, &mut got1);
            }
            if temp == 0.0 && !d0 && !d1 && !got0.is_empty() && !got1.is_empty() {
                // both decode: merged passes (one row each), as the scheduler runs them
                let rs = b
                    .run_merged(&[0, 1], &mut |q, ev| {
                        if let GenEvent::Token(t) = ev {
                            if q == 0 {
                                got0.push(t)
                            } else {
                                got1.push(t)
                            }
                        }
                    })
                    .unwrap();
                d0 |= matches!(rs[0], RunOut::Done(_));
                d1 |= matches!(rs[1], RunOut::Done(_));
            }
        }
        let after = b.pool().unwrap();
        eprintln!("after both replies (T {temp}): {after:?}");
        assert!(after.cow_pages > base.cow_pages, "no page was copied on write");
        assert!(after.cow_pages - base.cow_pages <= 8, "more than the partial pages copied");
        assert_eq!(got0, want[0], "sequence 0 (the source) with a shared prefix, T {temp}");
        assert_eq!(got1, want[1], "sequence 1 (the borrower) on shared pages, T {temp}");
        // the borrower is swapped out (its shared prefix pages stay mapped), the source continues, the borrower comes
        // back and continues
        b.select(1).unwrap();
        let swapped = b.swap_out().unwrap();
        eprintln!("borrower swapped out: {swapped}; pool {:?}", b.pool().unwrap());
        // the source's conversation continues as alone
        b.select(0).unwrap();
        let mut next = vec![*got0.last().unwrap()];
        next.extend(&follow);
        b.start(From::Live, &next, n, &s, None, vec![]).unwrap();
        let mut out2 = Vec::new();
        run(&mut b, 0, &unit, &mut out2, false);
        assert_eq!(out2, want_follow, "follow-up of sequence 0, T {temp}");
        b.select(1).unwrap();
        assert!(b.reserve(p1.len() + n as usize + follow.len() + 64).unwrap());
        let mut next = vec![*got1.last().unwrap()];
        next.extend(&follow);
        b.start(From::Live, &next, n, &s, None, vec![]).unwrap();
        let mut out3 = Vec::new();
        run(&mut b, 1, &unit, &mut out3, false);
        assert_eq!(out3, want_follow1, "follow-up of sequence 1 (after its swap), T {temp}");
        b.select(0).unwrap();
        // releasing the source keeps the borrower's pages; then the borrower releases and the pool is free again
        b.release().unwrap();
        let p = b.pool().unwrap();
        assert_eq!(p.shared_rows, 0);
        b.select(1).unwrap();
        b.release().unwrap();
        let p = b.pool().unwrap();
        assert_eq!(p.free_rows, p.capacity, "pages leaked: {p:?}");
    }
}

/// One unit of `seq`; true when its generation ended.
fn run_one(b: &mut MetalBackend, seq: usize, quota: &Quota, out: &mut Vec<u32>) -> bool {
    let r = b
        .run(seq, quota.clone(), &mut |ev| {
            if let GenEvent::Token(t) = ev {
                out.push(t)
            }
        })
        .unwrap();
    match r {
        RunOut::Yield => false,
        RunOut::Done(_) => true,
        RunOut::Blocked { need } => panic!("sequence {seq} blocked ({need} rows)"),
    }
}
