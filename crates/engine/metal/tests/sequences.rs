//! Several sequences on one engine (engine/seq.rs, `MetalBackend::start` / `run`): greedy replies of sequences whose
//! work units are interleaved (small prefill chunks, one decode cycle at a time, KV regions that grow, move and get
//! compacted in a small pool) equal the replies of the same prompts run one after the other on sequence 0, and a
//! sequence's conversation continues correctly after the others ran. Loads the model, so it runs only when
//! `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test sequences -- --nocapture
use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut, Sampling};
use micrinf_engine_metal::engine::EngineOpts;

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
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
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
