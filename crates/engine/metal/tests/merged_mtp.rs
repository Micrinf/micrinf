//! Merged decode passes with MTP drafts (backend `run_merged`, v0.3): every stream of a merged pass verifies its
//! next token + its k = 1 draft (2 rows per stream, up to 8 rows), and its tokens equal the tokens of the same
//! generation run alone (MTP k = 1 cycles), greedy and sampled (the same rows, policy and RNG draws). Also checks the
//! engine level: passes of 2 rows for each of 4 sequences (8 rows, drafts accepted and rejected, the scratch slots of
//! every group) equal each sequence's decode steps. Loads the model, so it runs only when
//! `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test merged_mtp -- --nocapture --test-threads=1
use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut, Sampling};
use micrinf_engine_metal::engine::{Engine, EngineOpts};

fn sampling(t: f32, seed: u64) -> Sampling {
    Sampling {
        temperature: t,
        top_p: if t > 0.0 { 0.8 } else { 1.0 },
        top_k: if t > 0.0 { 20 } else { 0 },
        presence_penalty: if t > 0.0 { 1.5 } else { 0.0 },
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: Some(seed),
    }
}

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// The tests each load the model (~20 GB): one at a time, whatever `--test-threads` says.
static MODEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model() -> Option<std::path::PathBuf> {
    std::env::var_os("MICRINF_TEST_MODEL").map(std::path::PathBuf::from)
}

/// Generations of `prompts` (sampling temperature `t`) alone, one after the other, each on its own sequence: the
/// reference; then all started together and decoded in merged passes (drafts: 2 rows per stream).
fn backend_case(b: &mut MetalBackend, prompts: &[Vec<u32>], n: u32, t: f32) {
    let k = prompts.len();
    let mut want = Vec::new();
    // (drafts, accepted) per stream: equal drafts in both runs (the MTP head's rows and drafts are the same)
    let mut want_acc = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        b.select(s).unwrap();
        b.release().unwrap();
        b.start(From::Live, p, n, &sampling(t, 7 + s as u64), None, vec![]).unwrap();
        let mut out = Vec::new();
        let r = b
            .run(s, Quota::default(), &mut |ev| {
                if let GenEvent::Token(x) = ev {
                    out.push(x)
                }
            })
            .unwrap();
        let RunOut::Done(end) = r else { panic!("not done") };
        want_acc.push((end.mtp_drafted, end.mtp_accepted));
        want.push(out);
    }
    // together: prefill each (until its first token), then merged passes over the decoding ones
    let mut got: Vec<Vec<u32>> = vec![Vec::new(); k];
    let mut done = vec![false; k];
    let mut got_acc = vec![(0, 0); k];
    for (s, p) in prompts.iter().enumerate() {
        b.select(s).unwrap();
        b.release().unwrap();
        b.start(From::Live, p, n, &sampling(t, 7 + s as u64), None, vec![]).unwrap();
        while got[s].is_empty() {
            let r = b
                .run(s, Quota { units: 1, ..Quota::default() }, &mut |ev| {
                    if let GenEvent::Token(x) = ev {
                        got[s].push(x)
                    }
                })
                .unwrap();
            if matches!(r, RunOut::Done(_)) {
                done[s] = true;
            }
        }
    }
    let mut passes = 0;
    while done.iter().filter(|&&d| !d).count() >= 2 {
        let group: Vec<usize> = (0..k).filter(|&s| !done[s]).collect();
        let outs = b
            .run_merged(&group, &mut |q, ev| {
                if let GenEvent::Token(x) = ev {
                    got[q].push(x)
                }
            })
            .unwrap();
        passes += 1;
        for (&s, o) in group.iter().zip(outs) {
            match o {
                RunOut::Done(end) => {
                    done[s] = true;
                    got_acc[s] = (end.mtp_drafted, end.mtp_accepted);
                }
                RunOut::Yield => {}
                RunOut::Blocked { need } => panic!("sequence {s} blocked ({need})"),
            }
        }
    }
    for s in 0..k {
        if !done[s] {
            let r = b
                .run(s, Quota::default(), &mut |ev| {
                    if let GenEvent::Token(x) = ev {
                        got[s].push(x)
                    }
                })
                .unwrap();
            let RunOut::Done(end) = r else { panic!("not done") };
            got_acc[s] = (end.mtp_drafted, end.mtp_accepted);
        }
    }
    let tokens: usize = got.iter().map(|g| g.len()).sum();
    eprintln!("t {t}: {passes} merged passes, {tokens} tokens");
    for s in 0..k {
        assert_eq!(got[s], want[s], "t {t}: stream {s}: merged passes with drafts differ from its own MTP decode");
        assert_eq!(got_acc[s], want_acc[s], "t {t}: stream {s}: (drafts, accepted) differ");
        eprintln!("t {t}: stream {s}: {} tokens equal, (drafts, accepted) {:?}", got[s].len(), got_acc[s]);
    }
}

#[test]
fn merged_drafts_match_own_mtp_decode() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    // drafts for every stream of a pass up to 4 streams (8 rows; the default budget stops at 3)
    std::env::set_var("MICRINF_MERGED_ROWS", "8");
    let mut o = EngineOpts::new(model);
    o.capacity = 16384;
    o.mtp = 1;
    o.seqs = 4;
    let mut b = MetalBackend::spawn(o).unwrap();
    // 2600 tokens: sparse attention; the others dense
    let prompts = [prompt(700, 11), prompt(2600, 12), prompt(300, 13), prompt(1200, 14)];
    backend_case(&mut b, &prompts, 40, 0.0);
    backend_case(&mut b, &prompts, 40, 0.7);
    // three streams (6 rows)
    backend_case(&mut b, &prompts[..3], 24, 0.7);
}

#[test]
fn eight_row_passes_match_decode_steps() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(model);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 4;
    let mut e = Engine::new(&o).unwrap();
    e.enable_verify().unwrap();
    let prompts = [prompt(700, 1), prompt(2600, 2), prompt(300, 3), prompt(900, 4)];
    let n = 24;
    let mut snaps = Vec::new();
    let mut first = Vec::new();
    for (q, p) in prompts.iter().enumerate() {
        e.select(q).unwrap();
        assert!(e.reserve(p.len() + n + 16).unwrap());
        first.push(e.prefill(p, &mut |_, _| {}).unwrap().step.token);
        snaps.push(e.snapshot());
    }
    let mut want = Vec::new();
    for q in 0..4 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        let mut t = vec![first[q]];
        for _ in 0..n + 4 {
            let s = e.step(*t.last().unwrap()).unwrap();
            t.push(s.token);
        }
        want.push(t);
    }
    for q in 0..4 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
    }
    // row layouts per pass (cycled): 2,2,2,2 (8 rows); 2,1,2,1; 1,2,2,2; 3,1,2,1. Drafts = the reference continuation,
    // except every third pass a wrong draft for some sequences (rejected: commit of a prefix, scratch slot copies)
    let layouts: [[usize; 4]; 4] = [[2, 2, 2, 2], [2, 1, 2, 1], [1, 2, 2, 2], [3, 1, 2, 1]];
    let slots = [0usize, 1, 2, 3];
    let mut got: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pass = 0;
    let mut rejected = 0;
    while got.iter().all(|g| g.len() < n) {
        let lay = layouts[pass % layouts.len()];
        let ids: Vec<Vec<u32>> = (0..4)
            .map(|q| {
                let l = got[q].len();
                let mut v = vec![got[q][l - 1]];
                for j in 1..lay[q] {
                    let wrong = pass % 3 == 2 && (q + j) % 2 == 1;
                    v.push(if wrong { 1000 + q as u32 } else { want[q][l + j - 1] });
                }
                v
            })
            .collect();
        let idr: Vec<&[u32]> = ids.iter().map(|v| &v[..]).collect();
        let res = e.multi_verify(&slots, &idr).unwrap();
        let mut keeps = Vec::new();
        for q in 0..4 {
            let mut keep = 1;
            while keep < ids[q].len() && res[q][keep - 1] == ids[q][keep] {
                keep += 1;
            }
            if keep < ids[q].len() {
                rejected += 1;
            }
            got[q].extend_from_slice(&res[q][..keep]);
            keeps.push(keep);
        }
        e.multi_commit(&slots, &keeps).unwrap();
        pass += 1;
    }
    assert!(rejected > 0);
    for q in 0..4 {
        let l = got[q].len();
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: 8-row merged tokens differ from its decode steps");
        eprintln!("sequence {q}: {l} tokens equal ({pass} passes, {rejected} rejections in all)");
    }
}
