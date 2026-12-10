// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Merged decode passes with MTP drafts over the engine's sequences (engine_multi.rs): every stream of a merged pass verifies its next token + its
//! k = 1 draft (2 rows per stream), and its tokens equal the tokens of the same generation run alone with MTP
//! (single-stream k = 1 cycles), greedy and sampled (the same rows, policy and RNG draws: the same logits). Also the
//! engine level: passes of up to 2 rows for each of 4 sequences (drafts accepted and rejected, every scratch slot)
//! equal each sequence's single-stream decode steps. Loads the model, so it runs only when
//! `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=<model dir> cargo test --release -p micrinf-engine-cuda --test merged_mtp -- --nocapture \
//!     --test-threads=1
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::backend::dist;
use micrinf_engine_cuda::backend::Sampling;
use micrinf_engine_cuda::engine::batch::multi::MStream;
use micrinf_engine_cuda::engine::seq::DEFAULT_SEQS;
use micrinf_engine_cuda::engine::{Engine, EngineOpts, Step};
use micrinf_engine_cuda::spec::{self, SpecStats};

const CAP: usize = 8192;

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// The tests each load the model: one at a time, whatever `--test-threads` says.
static MODEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn engine(mtp: usize) -> Option<Engine> {
    std::env::var_os("MICRINF_TEST_MODEL")?;
    // the exact arithmetic in every pass (the default runs passes of 5+ rows as GEMMs: merged_gemm_drift_report)
    std::env::set_var("MICRINF_MERGED_GEMM_MIN", "0");
    engine_keep_env(mtp)
}

fn engine_keep_env(mtp: usize) -> Option<Engine> {
    let model = std::env::var_os("MICRINF_TEST_MODEL")?;
    let mut o = EngineOpts::new(model);
    o.capacity = CAP;
    o.mtp = mtp;
    let mut e = Engine::new(&o).unwrap();
    assert_eq!(e.seq_init(DEFAULT_SEQS, 0).unwrap(), DEFAULT_SEQS);
    Some(e)
}

struct Rng(u64);
impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn sampling(t: f32) -> Sampling {
    Sampling {
        temperature: t,
        top_p: 0.8,
        top_k: 20,
        presence_penalty: 1.5,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}

/// The sampling decision of one row (`row` None: the single-stream step's distribution): as backend.rs's MTP policy.
fn pick_row(e: &Engine, row: Option<usize>, s: &Sampling, draft: Option<u32>, rng: &mut Rng) -> Option<u32> {
    let c = match row {
        Some(r) => e.candidates_row(r).unwrap(),
        None => e.candidates().unwrap(),
    };
    let logits: Vec<f32> = c.iter().map(|x| x.0).collect();
    let (cc, p) = dist(&logits, s);
    let cand: Vec<(f32, usize)> = cc.iter().map(|&(l, j)| (l, c[j].1)).collect();
    let di = draft.and_then(|t| e.vocab_index(t));
    let (u1, u2) = (rng.f64(), rng.f64());
    match spec::spec_pick(&cand, &p, di, u1, u2) {
        None if draft.is_some() && di.is_some() => None,
        None => Some(e.vocab_map[cand[0].1] as u32),
        Some(i) => Some(e.vocab_map[i] as u32),
    }
}

/// Sequence `q` empty, with room for `rows`.
fn fresh(e: &mut Engine, q: usize, rows: usize) {
    e.select(q).unwrap();
    e.release();
    assert!(e.reserve_region(rows).unwrap());
}

/// Generation of `n` tokens after `ids` alone on sequence 0 (MTP k = 1 cycles as backend.rs `gen`): tokens and
/// (drafted, accepted).
fn alone(e: &mut Engine, ids: &[u32], n: usize, t: f32, seed: u64) -> (Vec<u32>, (usize, usize)) {
    let s = sampling(t);
    let eos = [e.cfg.eos as u32, 248046];
    let mut rng = Rng(seed);
    fresh(e, 0, ids.len() + n + 16);
    e.penalty_reset(if t > 0.0 { s.presence_penalty } else { 0.0 }, 0.0);
    let (st, _) = e.prefill_cancellable(ids, &mut |_, _| {}, &|| false).unwrap();
    let st = st.unwrap();
    let mut tok = if t > 0.0 { pick_row(e, None, &s, None, &mut rng).unwrap() } else { st.token };
    e.penalty_add(tok);
    let mut out = vec![tok];
    let mut draft = e.mtp_resolve(tok).unwrap().map(|x| x.token);
    let mut stats = SpecStats::default();
    while out.len() < n && !eos.contains(&tok) {
        let d = draft.expect("draft");
        let mut policy = |e: &Engine, row: usize, st: Step, d: Option<u32>| {
            if t <= 0.0 {
                return spec::greedy(e, row, st, d);
            }
            Ok(pick_row(e, Some(row), &s, d, &mut rng))
        };
        let (em, nd, _) = spec::cycle(e, tok, d, 1, n - out.len(), &eos, &mut policy, &mut stats).unwrap();
        out.extend_from_slice(&em);
        tok = *em.last().unwrap();
        draft = Some(nd);
    }
    (out, (stats.drafted, stats.accepted))
}

/// The same generations together: prompts prefilled one by one into sequences 0.., then merged cycles over all.
fn together(e: &mut Engine, prompts: &[Vec<u32>], n: usize, t: f32, seed: u64) -> Vec<(Vec<u32>, (usize, usize))> {
    let s = sampling(t);
    let eos = [e.cfg.eos as u32, 248046];
    let k = prompts.len();
    let mut rngs: Vec<Rng> = (0..k).map(|j| Rng(seed + j as u64)).collect();
    let mut streams = Vec::new();
    let mut outs: Vec<(Vec<u32>, (usize, usize))> = Vec::new();
    for (j, p) in prompts.iter().enumerate() {
        let q = j;
        fresh(e, q, p.len() + n + 16);
        e.penalty_reset(if t > 0.0 { s.presence_penalty } else { 0.0 }, 0.0);
        let (st, _) = e.prefill_cancellable(p, &mut |_, _| {}, &|| false).unwrap();
        let st = st.unwrap();
        let tok = if t > 0.0 { pick_row(e, None, &s, None, &mut rngs[j]).unwrap() } else { st.token };
        e.penalty_add(tok);
        let draft = e.mtp_resolve(tok).unwrap().map(|x| x.token);
        streams.push(MStream { seq: q, cur: tok, draft, mtp: true, max_emit: n - 1 });
        outs.push((vec![tok], (0, 0)));
    }
    let mut live: Vec<usize> = (0..k).collect();
    while !live.is_empty() {
        let group: Vec<MStream> = live.iter().map(|&j| streams[j]).collect();
        let res = {
            let mut policy = |e: &Engine, g: usize, row: usize, st: Step, d: Option<u32>| {
                if t <= 0.0 {
                    return spec::greedy(e, row, st, d);
                }
                Ok(pick_row(e, Some(row), &s, d, &mut rngs[live[g]]))
            };
            e.merged_cycle(&group, &eos, &mut policy).unwrap()
        };
        for (g, o) in res.into_iter().enumerate() {
            let j = live[g];
            let m = &mut streams[j];
            outs[j].0.extend_from_slice(&o.emitted);
            outs[j].1 .0 += o.drafted;
            outs[j].1 .1 += o.accepted;
            m.cur = *o.emitted.last().unwrap();
            m.draft = o.draft;
            m.max_emit = n.saturating_sub(outs[j].0.len());
        }
        live.retain(|&j| outs[j].0.len() < n && !eos.contains(&streams[j].cur));
    }
    outs
}

#[test]
fn merged_drafts_match_own_mtp_decode() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = engine(1) else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    // 2600 tokens: sparse attention; the others dense
    let prompts = [prompt(700, 11), prompt(2600, 12), prompt(300, 13), prompt(1200, 14)];
    let n = 48;
    for t in [0.0f32, 0.7] {
        let want: Vec<_> = prompts.iter().enumerate().map(|(j, p)| alone(&mut e, p, n, t, 7 + j as u64)).collect();
        // 2 streams (the default row budget: 2 x 2 rows), then 4 streams (8 rows)
        for k in [2usize, 4] {
            let got = together(&mut e, &prompts[..k], n, t, 7);
            for j in 0..k {
                assert_eq!(got[j].0, want[j].0, "t {t}, {k} streams: stream {j} differs from its own MTP decode");
                assert_eq!(got[j].1, want[j].1, "t {t}, {k} streams: stream {j} (drafts, accepted) differ");
                eprintln!("t {t}, {k} streams: stream {j}: {} tokens equal, (drafts, accepted) {:?}", n, got[j].1);
            }
        }
    }
}

#[test]
fn multi_row_passes_match_decode_steps() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = engine(1) else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let prompts = [prompt(700, 1), prompt(2600, 2), prompt(300, 3), prompt(900, 4)];
    let n = 24;
    // reference: decode steps alone
    let mut want = Vec::new();
    for p in &prompts {
        fresh(&mut e, 0, p.len() + n + 16);
        let (st, _) = e.prefill_cancellable(p, &mut |_, _| {}, &|| false).unwrap();
        let mut t = vec![st.unwrap().token];
        for _ in 0..n + 4 {
            let s = e.step(*t.last().unwrap()).unwrap();
            t.push(s.token);
        }
        want.push(t);
    }
    let mut slots = Vec::new();
    let mut got: Vec<Vec<u32>> = Vec::new();
    for (q, p) in prompts.iter().enumerate() {
        fresh(&mut e, q, p.len() + n + 16);
        let (st, _) = e.prefill_cancellable(p, &mut |_, _| {}, &|| false).unwrap();
        slots.push(q);
        got.push(vec![st.unwrap().token]);
    }
    // row layouts per pass (cycled); drafts = the reference continuation, except every third pass a wrong draft for
    // some sequences (rejected: commit of a prefix, scratch buffers not taken)
    // (rows per sequence: at most kmax + 1 = 2 with o.mtp = 1)
    let layouts: [[usize; 4]; 4] = [[2, 2, 2, 2], [2, 1, 2, 1], [1, 2, 2, 2], [2, 1, 1, 2]];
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
            while keep < ids[q].len() && res[q][keep - 1].token == ids[q][keep] {
                keep += 1;
            }
            if keep < ids[q].len() {
                rejected += 1;
            }
            got[q].extend(res[q][..keep].iter().map(|s| s.token));
            keeps.push(keep);
        }
        e.multi_commit(&slots, &keeps).unwrap();
        pass += 1;
    }
    assert!(rejected > 0);
    for q in 0..4 {
        let l = got[q].len();
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: merged multi-row tokens differ from its decode steps");
        eprintln!("sequence {q}: {l} tokens equal ({pass} passes, {rejected} rejections in all)");
    }
}

/// D5 measurement (not a check): with the default GEMM threshold (merged passes of 5 rows or more as cuBLAS GEMMs;
/// 2 streams x 2 rows stay exact) the first token where each stream's greedy output leaves its own MTP decode. Runs only with
/// `MICRINF_TEST_GEMM_DRIFT=1`.
#[test]
fn merged_gemm_drift_report() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var("MICRINF_TEST_GEMM_DRIFT").map(|v| v != "1").unwrap_or(true) {
        eprintln!("MICRINF_TEST_GEMM_DRIFT not set: skipped");
        return;
    }
    let Some(mut e) = engine(1) else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let prompts = [prompt(700, 11), prompt(2600, 12), prompt(300, 13), prompt(1200, 14)];
    let n = 128;
    let want: Vec<_> = prompts.iter().map(|p| alone(&mut e, p, n, 0.0, 7)).collect();
    // (read when the merged-pass scratch is made: a fresh engine)
    drop(e);
    std::env::remove_var("MICRINF_MERGED_GEMM_MIN");
    let mut e = engine_keep_env(1).unwrap();
    for k in [2usize, 4] {
        let got = together(&mut e, &prompts[..k], n, 0.0, 7);
        for j in 0..k {
            let first = got[j].0.iter().zip(&want[j].0).position(|(a, b)| a != b);
            eprintln!(
                "default (GEMM from 5 rows), {k} streams: stream {j}: first difference at token {first:?} of {n}"
            );
        }
    }
    std::env::set_var("MICRINF_MERGED_GEMM_MIN", "0");
}

/// The backend's merged work unit with drafts (`run_merged`, `MICRINF_MERGED_DRAFT_ROWS=8`: 2 rows per stream up to 4
/// streams): generations started together and decoded in merged passes give each stream the tokens of the same
/// generation run alone (single-sequence MTP cycles), greedy and sampled.
#[test]
fn backend_merged_drafts_match_alone() {
    use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut};
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    std::env::set_var("MICRINF_MERGED_GEMM_MIN", "0");
    std::env::set_var("MICRINF_MERGED_DRAFT_ROWS", "8");
    let mut o = EngineOpts::new(model);
    o.capacity = CAP;
    o.mtp = 1;
    o.seqs = 4;
    let mut b = CudaBackend::spawn(o).unwrap();
    let prompts = [prompt(700, 21), prompt(2600, 22), prompt(300, 23), prompt(1200, 24)];
    let n = 40u32;
    for t in [0.0f32, 0.7] {
        let s = |j: usize| Sampling { seed: Some(70 + j as u64), ..sampling(t) };
        let mut want = Vec::new();
        for (j, p) in prompts.iter().enumerate() {
            b.select(0).unwrap();
            b.reset().unwrap();
            let mut out = Vec::new();
            b.generate(From::Live, p, n, &s(j), &mut |ev| {
                if let GenEvent::Token(x) = ev {
                    out.push(x)
                }
            })
            .unwrap();
            want.push(out);
        }
        let k = prompts.len();
        let mut got: Vec<Vec<u32>> = vec![Vec::new(); k];
        let mut done = vec![false; k];
        for (q, p) in prompts.iter().enumerate() {
            b.select(q).unwrap();
            b.reset().unwrap();
            b.start(From::Live, p, n, &s(q), Vec::new()).unwrap();
            while got[q].is_empty() {
                let g = &mut got[q];
                let r = b
                    .run(q, Quota { units: 1, ..Default::default() }, &mut |ev| {
                        if let GenEvent::Token(x) = ev {
                            g.push(x)
                        }
                    })
                    .unwrap();
                done[q] = matches!(r, RunOut::Done(_));
            }
        }
        let mut passes = 0;
        while done.iter().filter(|&&d| !d).count() >= 2 {
            let group: Vec<usize> = (0..k).filter(|&q| !done[q]).collect();
            let mut evs = Vec::new();
            let r = b.run_merged(&group, &mut |q, ev| evs.push((q, ev))).unwrap();
            for (q, ev) in evs {
                if let GenEvent::Token(x) = ev {
                    got[q].push(x)
                }
            }
            for (&q, o) in group.iter().zip(r) {
                assert!(!matches!(o, RunOut::Blocked { .. }), "sequence {q} blocked");
                done[q] |= matches!(o, RunOut::Done(_));
            }
            passes += 1;
        }
        for q in 0..k {
            while !done[q] {
                let g = &mut got[q];
                let r = b
                    .run(q, Quota::default(), &mut |ev| {
                        if let GenEvent::Token(x) = ev {
                            g.push(x)
                        }
                    })
                    .unwrap();
                done[q] = matches!(r, RunOut::Done(_));
            }
        }
        for q in 0..k {
            assert_eq!(got[q], want[q], "t {t}: stream {q}: merged passes with drafts differ from its own decode");
        }
        eprintln!("t {t}: {passes} merged passes with drafts; every stream equals its own decode ({n} tokens)");
    }
    std::env::remove_var("MICRINF_MERGED_DRAFT_ROWS");
}
