//! Paged KV (engine/seq.rs): a prefix shared between sequences through refcounted pages, with copy-on-write of the
//! partial last page, gives every sequence exactly the tokens it gets alone. The source sequence writes into the
//! shared page after the share (its copy is taken then), the borrower writes its own suffix; greedy (MTP cycles, then
//! merged passes) and sampled (MTP cycles); the source's conversation continues correctly afterwards. Loads the model:
//! runs only with `MICRINF_TEST_MODEL=<model dir>` (under the GPU lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test paged -- --nocapture --test-threads=1
use micrinf_engine_metal::backend::{From, GenEvent, KvSource, MetalBackend, Quota, RunOut, Sampling};
use micrinf_engine_metal::engine::EngineOpts;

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

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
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
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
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
