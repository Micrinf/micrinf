//! Merged decode passes (engine/multi.rs): rows of several sequences (engine/seq.rs: the selected one and parked
//! ones, each with its own KV region, DeltaNet / PLE / penalty state) in one forward give every sequence exactly the
//! tokens of its own decode steps, dense (< 2051 tokens) and sparse attention:
//! - engine level: passes of one row per sequence and of up to 2 rows for each of 4 sequences (8 rows, drafts accepted
//!   and rejected, the scratch slots of every group); sampled decoding with penalties and bans (row logits bit-equal);
//! - backend `run_merged` with MTP drafts: every stream of a merged pass verifies its next token + its k = 1 draft
//!   (2 rows per stream, up to 8 rows), and its tokens equal the tokens of the same generation run alone (MTP k = 1
//!   cycles), greedy and sampled (the same rows, policy and RNG draws).
use crate::prompt;
use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut, Sampling};
use micrinf_engine_metal::qwen4::run::{DraftOpts, Engine, EngineOpts, TREE_MAX_ROWS};

fn sampling(t: f32, seed: u64) -> Sampling {
    Sampling {
        temperature: t,
        top_p: if t > 0.0 { 0.8 } else { 1.0 },
        top_k: if t > 0.0 { 20 } else { 0 },
        presence_penalty: if t > 0.0 { 1.5 } else { 0.0 },
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Default::default(),
        repeat: Default::default(),
        seed: Some(seed),
    }
}

/// splitmix64
struct Rng(u64);
impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// temperature 0.7 / top-k 20 / top-p 0.8 sampling over vocabulary-A logits (as the server's non-thinking default);
/// returns the logit index
fn sample(logits: &[f32], rng: &mut Rng) -> usize {
    let mut c: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &l)| (l / 0.7, i)).collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0));
    c.truncate(20);
    let m = c[0].0;
    let mut p: Vec<f64> = c.iter().map(|x| ((x.0 - m) as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= z);
    let (mut acc, mut n) = (0.0, 0);
    for &x in &p {
        if n > 0 && acc >= 0.8 {
            break;
        }
        acc += x;
        n += 1;
    }
    let z: f64 = p[..n].iter().sum();
    let mut u = rng.f64() * z;
    for j in 0..n {
        if u < p[j] {
            return c[j].1;
        }
        u -= p[j];
    }
    c[n - 1].1
}

/// Generations of `prompts` (sampling temperature `t`) alone, one after the other, each on its own sequence: the
/// reference; then all started together and decoded in merged passes (drafts: 2 rows per stream). `same_drafts`: both
/// runs try the same drafts (not the trees of a DFlash2 draft, whose rows the streams of a pass share).
fn backend_case(b: &mut MetalBackend, prompts: &[Vec<u32>], n: u32, t: f32, same_drafts: bool) {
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
        assert_eq!(got[s], want[s], "t {t}: stream {s}: merged passes with drafts differ from its own decode");
        assert!(!same_drafts || got_acc[s] == want_acc[s], "t {t}: stream {s}: (drafts, accepted) differ");
        eprintln!("t {t}: stream {s}: {} tokens equal, (drafts, accepted) {:?}", got[s].len(), got_acc[s]);
    }
}

#[test]
fn merged_drafts_match_own_mtp_decode() {
    let Some(model) = crate::model() else { return };
    // drafts for every stream of a pass up to 4 streams: MICRINF_MERGED_ROWS=8 (set by crate::model)
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 1;
    o.seqs = 4;
    let mut b = MetalBackend::spawn(o).unwrap();
    // 2300 tokens: sparse attention; the others dense
    let prompts = [prompt(500, 11), prompt(2300, 12), prompt(300, 13), prompt(700, 14)];
    backend_case(&mut b, &prompts, 32, 0.0, true);
    backend_case(&mut b, &prompts, 32, 0.7, true);
    // three streams (6 rows), dense attention (the sparse stream is in the cases above)
    let three = [prompts[0].clone(), prompts[2].clone(), prompts[3].clone()];
    backend_case(&mut b, &three, 24, 0.7, true);
}

/// The same with the trees of a DFlash2 draft (the model folder's `dflash2`): greedy streams of a merged pass give the
/// tokens they give alone, also when one ends before the others.
#[test]
fn merged_trees_match_own_decode() {
    let Some(model) = crate::model() else { return };
    let dir = model.dir.join("dflash2");
    if !dir.is_dir() {
        eprintln!("skipped: no dflash2 in the model folder");
        return;
    }
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 4;
    o.dflash = Some(DraftOpts { dir, drafts: 0, tree: TREE_MAX_ROWS });
    let mut b = MetalBackend::spawn(o).unwrap();
    let prompts = [prompt(500, 11), prompt(2300, 12), prompt(300, 13), prompt(700, 14)];
    backend_case(&mut b, &prompts, 40, 0.0, false);
    backend_case(&mut b, &prompts[1..3], 60, 0.0, false);
}

#[test]
fn merged_passes_match_decode_steps() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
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
    // row layouts per pass (cycled): 1,1,1,1 (one row per sequence); 2,2,2,2 (8 rows); 2,1,2,1; 1,2,2,2; 3,1,2,1.
    // Drafts = the reference continuation, except every third pass a wrong draft for some sequences (rejected: commit
    // of a prefix, scratch slot copies)
    let layouts: [[usize; 4]; 5] = [[1, 1, 1, 1], [2, 2, 2, 2], [2, 1, 2, 1], [1, 2, 2, 2], [3, 1, 2, 1]];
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
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: merged tokens differ from its decode steps");
        eprintln!("sequence {q}: {l} tokens equal ({pass} passes, {rejected} rejections in all)");
    }
    // the sequences continue as single sequences afterwards (state committed into the parked / selected fields)
    for q in 0..4 {
        e.select(q).unwrap();
        assert_eq!(e.pos, prompts[q].len() + got[q].len() - 1, "sequence {q}: position");
    }
}

/// Sampled decoding with presence penalty 1.5 and banned tokens: the logits of every merged row (row 0 of each
/// sequence, and the draft row of a sequence with 2 rows) equal the logits of that sequence's own decode step bit for
/// bit, so the same RNG stream samples the same tokens.
#[test]
fn merged_passes_match_sampled_decode() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 3;
    let mut e = Engine::new(&o).unwrap();
    e.enable_verify().unwrap();
    let prompts = [prompt(700, 4), prompt(2600, 5), prompt(300, 6)];
    let n = 16;
    let ban = [1001u32, 1002, 1003];
    let pen = |e: &mut Engine| {
        e.penalty_reset(1.5, 0.0);
        e.ban_set(&ban, None);
    };
    let mut snaps = Vec::new();
    let mut first = Vec::new();
    for (q, p) in prompts.iter().enumerate() {
        e.select(q).unwrap();
        assert!(e.reserve(p.len() + n + 8).unwrap());
        first.push(e.prefill(p, &mut |_, _| {}).unwrap().step.token);
        snaps.push(e.snapshot());
    }
    // reference: each sequence alone, sampled decode steps (logits kept)
    let mut want: Vec<Vec<u32>> = Vec::new();
    let mut want_l: Vec<Vec<Vec<f32>>> = Vec::new();
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        pen(&mut e);
        e.penalty_add(first[q]);
        let mut rng = Rng(100 + q as u64);
        let (mut t, mut ls) = (vec![first[q]], Vec::new());
        for _ in 0..n {
            e.step(*t.last().unwrap()).unwrap();
            let l = e.logits();
            let tok = e.vocab_map[sample(&l, &mut rng)] as u32;
            e.penalty_add(tok);
            t.push(tok);
            ls.push(l);
        }
        want.push(t);
        want_l.push(ls);
    }
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        pen(&mut e);
        e.penalty_add(first[q]);
    }
    // merged: one row each; from pass 4 sequence 0 has 2 rows (its draft = its reference token, accepted when the
    // sampled row-0 token equals it, as speculative sampling with a deterministic draft would)
    let slots = [0usize, 1, 2];
    let mut rngs: Vec<Rng> = (0..3).map(|q| Rng(100 + q as u64)).collect();
    let mut got: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pass = 0;
    let mut rows_checked = 0;
    while got.iter().all(|g| g.len() < n) {
        let ids: Vec<Vec<u32>> = (0..3)
            .map(|q| {
                let l = got[q].len();
                let mut v = vec![got[q][l - 1]];
                if pass >= 4 && q == 0 {
                    v.push(want[0][l]);
                }
                v
            })
            .collect();
        let idr: Vec<&[u32]> = ids.iter().map(|v| &v[..]).collect();
        e.multi_verify(&slots, &idr).unwrap();
        let mut keeps = Vec::new();
        for q in 0..3 {
            let mut keep = 0;
            for row in 0..ids[q].len() {
                let l = e.multi_row_logits(q, row).unwrap();
                let step = got[q].len() - 1;
                assert!(l == want_l[q][step], "sequence {q} step {step}: merged row {row} logits differ");
                rows_checked += 1;
                let tok = e.vocab_map[sample(&l, &mut rngs[q])] as u32;
                got[q].push(tok);
                e.penalty_add_slot(q, tok);
                keep += 1;
                // the next row (draft) holds only if this row's token is the draft
                if ids[q].get(row + 1) != Some(&tok) {
                    break;
                }
            }
            keeps.push(keep);
        }
        e.multi_commit(&slots, &keeps).unwrap();
        pass += 1;
    }
    for q in 0..3 {
        let l = got[q].len();
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: sampled tokens differ");
        eprintln!("sequence {q}: {l} sampled tokens equal");
    }
    eprintln!("{rows_checked} merged rows: logits bit-identical to the decode steps");
}
