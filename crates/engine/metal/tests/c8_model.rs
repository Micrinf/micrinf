//! End to end with trellis dense tensors: a model whose dense file carries trellis tensors (e.g. a synthetic one from
//! `examples/c8_synth.rs` over an INT8 model, same experts) against an INT8 model: best the trellis file's reference
//! (`c8_synth --requant`: every trellis tensor decoded on the CPU and stored as INT8 again, so both compute the same
//! weights up to INT8 rounding), or the INT8 model it was made from. Runs only with
//! `MICRINF_TEST_MODEL=<INT8 model dir>` and `MICRINF_TEST_C8_MODEL=<trellis model dir>` (under the GPU lock; the
//! engines load one after the other):
//! * the INT8 model generates N greedy tokens after a prompt (decode steps); the trellis model, teacher-forced on the
//!   same tokens, predicts the same next token at most positions (agreement printed and >= MIN_AGREE) and its
//!   logits stay close (relative RMS of the logit difference printed);
//! * the trellis model's own paths agree: chunked prefill of the prompt + steps teacher-forced on the decode tokens
//!   vs decode steps only (same token wherever the decode top-2 margin exceeds PF_MARGIN, logits relative RMS below
//!   PF_REL), and a 2-row verify pass (spec_verify) gives the decode steps' tokens.
//!
//!
//! `MICRINF_TEST_PROMPT=<file of comma-separated ids>` replaces the synthetic prompt; `MICRINF_TEST_MIN_AGREE` the
//! agreement bound; `MICRINF_TEST_REF_FA` / `MICRINF_TEST_FA` the trellis accumulation variant of the reference / the
//! tested engine (engine::set_c8_fa).
//!
//! Run:  MICRINF_TEST_MODEL=... MICRINF_TEST_C8_MODEL=... cargo test --release -p micrinf-engine-metal \
//! --test c8_model -- --nocapture --test-threads=1
mod common;

use micrinf_engine_metal::engine::{Engine, EngineOpts};

const N: usize = 48;
const MIN_AGREE: f64 = 0.8;
/// prefill vs decode: positions (teacher-forced on the decode tokens), the decode top-2 logit margin above which
/// both must pick the same token (rounding moves a margin by a few tenths), the bound of the logits' relative RMS
const PF_N: usize = 16;
const PF_MARGIN: f32 = 1.0;
const PF_REL: f64 = 0.25;

fn opts(dir: &str, prefill: bool) -> EngineOpts {
    let mut o = EngineOpts::new(dir);
    o.capacity = 4096;
    o.prefill_rows = if prefill { 2048 } else { 0 };
    o.mtp = 0;
    o.cache_dir = None;
    o
}

/// 40 synthetic token ids, or the comma-separated ids of the file `MICRINF_TEST_PROMPT` (e.g. a chat prompt)
fn prompt() -> Vec<u32> {
    match std::env::var("MICRINF_TEST_PROMPT") {
        Ok(f) => std::fs::read_to_string(f).unwrap().trim().split(',').map(|v| v.trim().parse().unwrap()).collect(),
        Err(_) => (0..40u32).map(|i| 1000 + (i * 7919) % 20000).collect(),
    }
}

/// greedy tokens after `p` (decode steps only) and the logits at every generated position
fn generate(e: &mut Engine, p: &[u32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    e.reserve(p.len() + n + 4).unwrap();
    let mut t = 0;
    for &x in p {
        t = e.step(x).unwrap().token;
    }
    let (mut out, mut lg) = (vec![t], vec![e.logits()]);
    for _ in 1..n {
        t = e.step(t).unwrap().token;
        out.push(t);
        lg.push(e.logits());
    }
    e.release();
    (out, lg)
}

/// indices of the largest and the second largest logit
fn top2(l: &[f32]) -> (usize, usize) {
    let (mut a, mut b) = (0, 1);
    if l[b] > l[a] {
        (a, b) = (b, a);
    }
    for (i, &v) in l.iter().enumerate().skip(2) {
        if v > l[a] {
            (a, b) = (i, a);
        } else if v > l[b] {
            b = i;
        }
    }
    (a, b)
}

#[test]
fn trellis_model_end_to_end() {
    let (Some(r), Some(c)) = (std::env::var("MICRINF_TEST_MODEL").ok(), std::env::var("MICRINF_TEST_C8_MODEL").ok())
    else {
        eprintln!("skipped: MICRINF_TEST_MODEL / MICRINF_TEST_C8_MODEL not set");
        return;
    };
    if common::gpu().is_none() {
        return;
    }
    micrinf_engine_metal::mlock::configure(micrinf_engine_metal::mlock::Mode::Off);
    let p = prompt();
    // accumulation variants of the two engines (e.g. the same trellis model with FA 1 as the reference, FA 0 tested)
    let fa = |v: &str| {
        if let Some(x) = std::env::var(v).ok().and_then(|s| s.parse().ok()) {
            micrinf_engine_metal::engine::set_c8_fa(x);
        }
    };
    fa("MICRINF_TEST_REF_FA");
    let (want, want_lg) = {
        let mut e = Engine::new(&opts(&r, false)).unwrap();
        generate(&mut e, &p, N)
    };
    fa("MICRINF_TEST_FA");
    let mut e = Engine::new(&opts(&c, true)).unwrap();
    // teacher-forced on the INT8 model's tokens
    e.reserve(p.len() + N + 4).unwrap();
    let mut got = Vec::new();
    let (mut d2, mut n2) = (0f64, 0f64);
    let mut t = 0;
    for &x in &p {
        t = e.step(x).unwrap().token;
    }
    for j in 0..N {
        got.push(t);
        let lg = e.logits();
        for (a, b) in lg.iter().zip(&want_lg[j]) {
            d2 += ((a - b) as f64).powi(2);
            n2 += (*b as f64).powi(2);
        }
        t = e.step(want[j]).unwrap().token;
    }
    e.release();
    let agree = got.iter().zip(&want).filter(|(a, b)| a == b).count() as f64 / N as f64;
    eprintln!(
        "trellis vs INT8: next-token agreement {agree:.3} over {N}, logits relative RMS diff {:.4}",
        (d2 / n2).sqrt()
    );
    eprintln!("INT8:    {want:?}");
    eprintln!("trellis: {got:?}");
    // (another model than the trellis file's own reference, e.g. other experts: MICRINF_TEST_MIN_AGREE=0)
    let min: f64 = std::env::var("MICRINF_TEST_MIN_AGREE").ok().and_then(|v| v.parse().ok()).unwrap_or(MIN_AGREE);
    assert!(agree >= min, "agreement {agree}");

    // the trellis model's own paths: decode steps vs prefill + teacher-forced steps vs a 2-row verify. Prefill runs
    // other kernels than decode (GEMMs, an fp16 copy or native tiles of the trellis weights), so its logits differ
    // by rounding and a near tie may flip: the tokens are compared where the decode logits' top-2 margin is clear,
    // the logits by relative RMS (a wrong kernel gives ~1).
    let (steps, steps_lg) = generate(&mut e, &p, PF_N);
    e.reserve(p.len() + PF_N + 4).unwrap();
    let mut pf = vec![e.prefill(&p, &mut |_, _| {}).unwrap().step.token];
    let mut pf_lg = vec![e.logits()];
    for &x in &steps[..PF_N - 1] {
        pf.push(e.step(x).unwrap().token);
        pf_lg.push(e.logits());
    }
    e.release();
    let (mut d2, mut n2, mut clear, mut worst) = (0f64, 0f64, 0, 0f64);
    let mut bad = Vec::new();
    for j in 0..PF_N {
        let (a, b) = (&pf_lg[j], &steps_lg[j]);
        let (mut dj, mut nj) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            dj += ((x - y) as f64).powi(2);
            nj += (*y as f64).powi(2);
        }
        d2 += dj;
        n2 += nj;
        worst = worst.max((dj / nj).sqrt());
        let (t1, t2) = top2(b);
        let m = b[t1] - b[t2];
        if m > PF_MARGIN {
            clear += 1;
            if pf[j] != steps[j] {
                bad.push((j, m));
            }
        }
        eprintln!(
            "pos {j}: decode {} prefill {} | decode top-2 margin {m:.3}, prefill {:.3} | logits rel RMS {:.4}",
            steps[j],
            pf[j],
            a[t1] - a[t2],
            (dj / nj).sqrt()
        );
    }
    let rel = (d2 / n2).sqrt();
    eprintln!(
        "prefill vs decode: logits rel RMS {rel:.4} (worst position {worst:.4}); tokens at {clear}/{PF_N} positions with \
         a top-2 margin > {PF_MARGIN}: {} differ {bad:?}",
        bad.len()
    );
    assert!(bad.is_empty(), "prefill picks another token where the decode top-2 margin is clear: {bad:?}");
    assert!(clear >= PF_N / 4, "too few positions with a clear top-2 margin ({clear}) to compare tokens");
    assert!(rel < PF_REL && worst < 2.0 * PF_REL, "prefill logits rel RMS {rel:.4} (worst {worst:.4}) vs decode");
    e.reserve(p.len() + 4).unwrap();
    for &x in &p[..p.len() - 1] {
        e.step(x).unwrap();
    }
    let v = e.spec_verify(&[p[p.len() - 1], steps[0]]).unwrap();
    e.release();
    eprintln!("verify of [last prompt token, first token]: {v:?} (decode: {:?})", &steps[..2]);
    assert_eq!(v[..2], steps[..2], "verify rows != decode steps");
}

/// greedy reply of every prompt (one sequence after the other, or with `merged` all of them in merged passes after
/// their first token), with (drafts, accepted) and the wall time of the runs
fn backend_greedy(
    dir: &str,
    mtp: usize,
    prompts: &[Vec<u32>],
    n: u32,
    merged: bool,
) -> (Vec<Vec<u32>>, Vec<(usize, usize)>, f64) {
    backend_greedy_with(dir, mtp, None, prompts, n, merged)
}

fn backend_greedy_with(
    dir: &str,
    mtp: usize,
    dflash: Option<micrinf_engine_metal::engine::DraftOpts>,
    prompts: &[Vec<u32>],
    n: u32,
    merged: bool,
) -> (Vec<Vec<u32>>, Vec<(usize, usize)>, f64) {
    use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut, Sampling};
    let mut o = EngineOpts::new(dir);
    o.capacity = 4096;
    o.mtp = mtp;
    o.dflash = dflash;
    o.seqs = if merged { prompts.len() } else { 1 };
    o.cache_dir = None;
    let mut b = MetalBackend::spawn(o).unwrap();
    let greedy = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: Some(1),
    };
    let k = prompts.len();
    let (mut out, mut acc) = (vec![Vec::new(); k], vec![(0, 0); k]);
    let t0 = std::time::Instant::now();
    if !merged {
        for (s, p) in prompts.iter().enumerate() {
            b.release().unwrap();
            b.start(From::Live, p, n, &greedy, None, vec![]).unwrap();
            let r = b
                .run(0, Quota::default(), &mut |ev| {
                    if let GenEvent::Token(x) = ev {
                        out[s].push(x)
                    }
                })
                .unwrap();
            let RunOut::Done(end) = r else { panic!("not done") };
            acc[s] = (end.mtp_drafted, end.mtp_accepted);
        }
        return (out, acc, t0.elapsed().as_secs_f64());
    }
    let mut done = vec![false; k];
    for (s, p) in prompts.iter().enumerate() {
        b.select(s).unwrap();
        b.release().unwrap();
        b.start(From::Live, p, n, &greedy, None, vec![]).unwrap();
        while out[s].is_empty() {
            let r = b
                .run(s, Quota { units: 1, ..Quota::default() }, &mut |ev| {
                    if let GenEvent::Token(x) = ev {
                        out[s].push(x)
                    }
                })
                .unwrap();
            done[s] |= matches!(r, RunOut::Done(_));
        }
    }
    while done.iter().filter(|&&d| !d).count() >= 2 {
        let group: Vec<usize> = (0..k).filter(|&s| !done[s]).collect();
        let outs = b
            .run_merged(&group, &mut |q, ev| {
                if let GenEvent::Token(x) = ev {
                    out[q].push(x)
                }
            })
            .unwrap();
        for (&s, o) in group.iter().zip(outs) {
            if let RunOut::Done(end) = o {
                done[s] = true;
                acc[s] = (end.mtp_drafted, end.mtp_accepted);
            }
        }
    }
    for s in (0..k).filter(|&s| !done[s]) {
        b.select(s).unwrap();
        let r = b
            .run(s, Quota::default(), &mut |ev| {
                if let GenEvent::Token(x) = ev {
                    out[s].push(x)
                }
            })
            .unwrap();
        let RunOut::Done(end) = r else { panic!("not done") };
        acc[s] = (end.mtp_drafted, end.mtp_accepted);
    }
    (out, acc, t0.elapsed().as_secs_f64())
}

/// The MTP head with trellis projections and / or a trellis base lm_head (`MICRINF_TEST_C8_MODEL`): greedy replies
/// with MTP 1 and 2 (single sequence; MTP 1 also in merged passes of two sequences) equal the replies without MTP
/// (the drafts only change what verify checks). Prints the acceptance; with `MICRINF_TEST_MTP_REF=<model dir>` (the
/// same base files, an INT8 MTP head, e.g. `c8_synth --requant` of the trellis one) the same for that model.
#[test]
fn trellis_mtp_greedy_exact() {
    let Some(c) = std::env::var("MICRINF_TEST_C8_MODEL").ok() else {
        eprintln!("skipped: MICRINF_TEST_C8_MODEL not set");
        return;
    };
    if common::gpu().is_none() {
        return;
    }
    micrinf_engine_metal::mlock::configure(micrinf_engine_metal::mlock::Mode::Off);
    // a short prompt (decode steps) and a 600-token one (prefill chunk: the MTP cache prefill)
    let prompts = vec![prompt(), (0..600u32).map(|i| 1000 + (i * 104729 + 17) % 20000).collect::<Vec<u32>>()];
    let n = 64;
    let (want, _, t) = backend_greedy(&c, 0, &prompts, n, false);
    eprintln!("MTP off: {:.1} s", t);
    let mut runs = vec![(c.clone(), 1, false), (c.clone(), 2, false), (c.clone(), 1, true)];
    if let Ok(r) = std::env::var("MICRINF_TEST_MTP_REF") {
        runs.extend([(r.clone(), 1, false), (r, 2, false)]);
    }
    for (dir, k, merged) in runs {
        let (got, acc, t) = backend_greedy(&dir, k, &prompts, n, merged);
        eprintln!("{dir}: MTP {k}{}: (drafts, accepted) {acc:?}, {t:.1} s", if merged { " merged" } else { "" });
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{dir}: prompt {s}: MTP {k} (merged {merged}) reply differs from the reply without MTP");
        }
    }
}

/// DFlash2 on a model with trellis dense tensors and a trellis lm_head (`MICRINF_TEST_C8_MODEL`; the draft from
/// `MICRINF_TEST_DRAFT=<dir>`): greedy replies with a chain of drafts and with trees of up to 16 rows equal the replies
/// without speculation (the draft reads the target's trellis embedding rows and lm_head). Prompts: a short synthetic
/// one, a 600-token one (prefill chunk + feature capture) and, with `MICRINF_TEST_PROMPT=<file of comma-separated
/// ids>`, a real chat prompt (drafts accepted: trees of several rows). Prints (drafts, accepted).
#[test]
fn trellis_dflash2_greedy_exact() {
    let (Some(c), Some(d)) = (std::env::var("MICRINF_TEST_C8_MODEL").ok(), std::env::var_os("MICRINF_TEST_DRAFT"))
    else {
        eprintln!("skipped: MICRINF_TEST_C8_MODEL / MICRINF_TEST_DRAFT not set");
        return;
    };
    if common::gpu().is_none() {
        return;
    }
    micrinf_engine_metal::mlock::configure(micrinf_engine_metal::mlock::Mode::Off);
    let mut prompts = vec![prompt(), (0..600u32).map(|i| 1000 + (i * 104729 + 17) % 20000).collect::<Vec<u32>>()];
    if let Ok(f) = std::env::var("MICRINF_TEST_PROMPT") {
        let ids = std::fs::read_to_string(f).unwrap();
        prompts.push(ids.trim().split(',').map(|x| x.trim().parse().unwrap()).collect());
    }
    let n = 96;
    let (want, _, t) = backend_greedy(&c, 0, &prompts, n, false);
    eprintln!("plain: {:.1} s", t);
    for tree in [0, 16] {
        let o = micrinf_engine_metal::engine::DraftOpts { dir: d.clone().into(), drafts: 0, tree };
        let (got, acc, t) = backend_greedy_with(&c, 0, Some(o), &prompts, n, false);
        eprintln!("DFlash2 tree {tree}: (drafts, accepted) {acc:?}, {t:.1} s");
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "prompt {s}: DFlash2 (tree {tree}) reply differs from the reply without speculation");
        }
    }
}
