//! End to end with a model whose dense file carries trellis tensors (the published models do):
//! * `trellis_model_end_to_end`:
//!   - with `int8_model/` in `MICRINF_TEST_DATA` (a model with the same experts and INT8 dense tensors, `c8_synth
//!     --requant` of the tested one: every trellis tensor decoded on the CPU and stored as INT8 again, so both compute
//!     the same weights up to INT8 rounding) the INT8 model generates N greedy tokens after a prompt (decode steps);
//!     the trellis model, teacher-forced on the same tokens, predicts the same next token at most positions
//!     (agreement printed and >= MIN_AGREE) and its logits stay close (relative RMS of the logit difference printed);
//!   - always: the trellis model's own paths agree: chunked prefill of the prompt + steps teacher-forced on the decode
//!     tokens vs decode steps only (same token wherever the decode top-2 margin exceeds PF_MARGIN, logits relative
//!     RMS below PF_REL), and a 2-row verify pass (spec_verify) gives the decode steps' tokens;
//! * `trellis_speculation_greedy_exact`: greedy replies with MTP or DFlash2 equal the replies without speculation.
//!
//! `prompt.txt` (comma-separated token ids) in `MICRINF_TEST_DATA` replaces the synthetic prompt.

use crate::common;
use micrinf_engine_metal::qwen4::run::{Engine, EngineOpts};

const N: usize = 48;
const MIN_AGREE: f64 = 0.8;
/// prefill vs decode: positions (teacher-forced on the decode tokens), the decode top-2 logit margin above which
/// both must pick the same token (rounding moves a margin by a few tenths), the bound of the logits' relative RMS
const PF_N: usize = 16;
const PF_MARGIN: f32 = 1.0;
const PF_REL: f64 = 0.25;
/// The default prompt of [`trellis_model_end_to_end`], a chat turn in English ("Explain why the sky is blue ..."): on
/// random token ids rounding moves the logits several times as far (0.28 against 0.05 relative RMS).
#[rustfmt::skip]
const CHAT: [u32; 47] = [
    248045, 846, 198, 814, 20139, 3069, 279, 12515, 369, 6105, 2261, 279, 1834, 321, 2438, 506, 41564, 13,
    82210, 12870, 60845, 69377, 11, 279, 1752, 2984, 314, 279, 3000, 11, 321, 1092, 1000, 2222, 383, 264,
    11247, 440, 264, 56797, 16078, 13, 248046, 198, 248045, 74455, 198,
];

fn opts(dir: &str, prefill: bool) -> EngineOpts {
    let mut o = EngineOpts::new(dir);
    o.capacity = 4096;
    o.prefill_rows = if prefill { 2048 } else { 0 };
    o.mtp = 0;
    o.cache_dir = None;
    o
}

/// 40 synthetic token ids, or the comma-separated ids of `prompt.txt` in `MICRINF_TEST_DATA` (e.g. a chat prompt)
fn prompt() -> Vec<u32> {
    match common::data_quiet("prompt.txt") {
        Some(f) => std::fs::read_to_string(f).unwrap().trim().split(',').map(|v| v.trim().parse().unwrap()).collect(),
        None => (0..40u32).map(|i| 1000 + (i * 7919) % 20000).collect(),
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
    let Some(model) = crate::model() else { return };
    let c = model.dir.to_str().unwrap();
    let p = common::data_quiet("prompt.txt").map_or_else(|| CHAT.to_vec(), |_| prompt());
    // the INT8 model generates the tokens the trellis model is teacher-forced on
    let want = common::data_quiet("int8_model").map(|r| {
        let mut e = Engine::new(&opts(r.to_str().unwrap(), false)).unwrap();
        generate(&mut e, &p, N)
    });
    if want.is_none() {
        eprintln!("skipped: the comparison with the INT8 model (MICRINF_TEST_DATA/int8_model not found)");
    }
    let mut e = Engine::new(&opts(c, true)).unwrap();
    if let Some((want, want_lg)) = want {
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
        assert!(agree >= MIN_AGREE, "agreement {agree}");
    }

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

/// greedy reply of every prompt (one sequence after the other), with (drafts, accepted) and the wall time of the runs
fn backend_greedy(dir: &str, mtp: usize, prompts: &[Vec<u32>], n: u32) -> (Vec<Vec<u32>>, Vec<(usize, usize)>, f64) {
    backend_greedy_with(dir, mtp, None, prompts, n)
}

fn backend_greedy_with(
    dir: &str,
    mtp: usize,
    dflash: Option<micrinf_engine_metal::qwen4::run::DraftOpts>,
    prompts: &[Vec<u32>],
    n: u32,
) -> (Vec<Vec<u32>>, Vec<(usize, usize)>, f64) {
    let mut o = EngineOpts::new(dir);
    o.mtp = mtp;
    o.dflash = dflash;
    backend_run(o, &crate::greedy(), prompts, n).unwrap()
}

/// replies to every prompt with the options `o` (one sequence after the other; capacity and cache folder set here),
/// (drafts, accepted) and the wall time of the runs
fn backend_run(
    mut o: EngineOpts,
    sampling: &micrinf_engine_metal::backend::Sampling,
    prompts: &[Vec<u32>],
    n: u32,
) -> Result<(Vec<Vec<u32>>, Vec<(usize, usize)>, f64), String> {
    use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut};
    o.capacity = 4096;
    o.cache_dir = None;
    let mut b = MetalBackend::spawn(o).map_err(|e| e.to_string())?;
    let (mut out, mut acc) = (vec![Vec::new(); prompts.len()], vec![(0, 0); prompts.len()]);
    let t0 = std::time::Instant::now();
    for (s, p) in prompts.iter().enumerate() {
        b.release().unwrap();
        b.start(From::Live, p, n, sampling, None, vec![]).unwrap();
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
    Ok((out, acc, t0.elapsed().as_secs_f64()))
}

/// Greedy replies with speculation equal the replies without it, on a model with trellis dense tensors and a trellis
/// lm_head (the drafts only change what verify checks): one reference run, then
/// - the MTP head with k = 1 and 2 (one sequence at a time; merged passes of several sequences with MTP are compared with
///   their own MTP runs in `merged`); with `int8_mtp_model/` in `MICRINF_TEST_DATA` (the same base files, an INT8 MTP
///   head, e.g. `c8_synth --requant` of the trellis one) the same for that model;
/// - DFlash2 (the draft from `dflash2/` of the model folder, which reads the target's trellis embedding rows and
///   lm_head) with a chain of drafts and with trees of up to 16 rows.
///
/// Prompts: a short synthetic one, a 600-token one (prefill chunk: the MTP cache prefill, the feature capture) and, with
/// `prompt.txt` in `MICRINF_TEST_DATA`, a real chat prompt (drafts accepted: trees of several rows). Prints (drafts,
/// accepted).
#[test]
fn trellis_speculation_greedy_exact() {
    let Some(model) = crate::model() else { return };
    let c = model.dir.to_str().unwrap().to_string();
    let mut prompts = vec![prompt(), (0..600u32).map(|i| 1000 + (i * 104729 + 17) % 20000).collect::<Vec<u32>>()];
    if let Some(f) = common::data_quiet("prompt.txt") {
        let ids = std::fs::read_to_string(f).unwrap();
        prompts.push(ids.trim().split(',').map(|x| x.trim().parse().unwrap()).collect());
    }
    let n = 64;
    let (want, _, t) = backend_greedy(&c, 0, &prompts, n);
    eprintln!("plain: {:.1} s", t);
    let mut mtp = vec![(c.clone(), 1), (c.clone(), 2)];
    if let Some(r) = common::data_quiet("int8_mtp_model") {
        let r = r.to_str().unwrap().to_string();
        mtp.extend([(r.clone(), 1), (r, 2)]);
    }
    for (dir, k) in mtp {
        let (got, acc, t) = backend_greedy(&dir, k, &prompts, n);
        eprintln!("{dir}: MTP {k}: (drafts, accepted) {acc:?}, {t:.1} s");
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{dir}: prompt {s}: MTP {k} reply differs from the reply without MTP");
        }
    }
    let Some(d) = model.file("dflash2") else { return };
    for tree in [0, 16] {
        let o = micrinf_engine_metal::qwen4::run::DraftOpts { dir: d.clone(), drafts: 0, tree };
        let (got, acc, t) = backend_greedy_with(&c, 0, Some(o), &prompts, n);
        eprintln!("DFlash2 tree {tree}: (drafts, accepted) {acc:?}, {t:.1} s");
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "prompt {s}: DFlash2 (tree {tree}) reply differs from the reply without speculation");
        }
    }
}

/// Token texts that put the vocabulary into the groups of the foreign-script penalty (no tokenizer here: token t is
/// Hangul, Han, Cyrillic, Arabic or Latin by `t % 8`, the rest no letter), so the penalty acts on the real model.
fn foreign_texts() -> micrinf_engine_metal::qwen4::run::TokenBytes {
    let texts = ["가", "前", "д", "ع", " go", ".", "나", "の"];
    micrinf_engine_metal::qwen4::run::TokenBytes(std::sync::Arc::new(
        (0..262_144usize).map(|t| texts[t % 8].as_bytes().to_vec()).collect(),
    ))
}

/// With the foreign-script penalty on (the global mode's head; a Korean request: Hangul allowed, so the weak share on
/// it), greedy replies with MTP (k = 1, 2) or DFlash2 (chain and trees) equal the replies without speculation: the
/// row masks of the verify rows and of the tree paths follow their drafts. The penalty is on: the replies differ from
/// those without it. Skips without the full-vocabulary head in the model.
#[test]
fn foreign_penalty_speculation_greedy_exact() {
    use micrinf_engine_common::script::Foreign;
    use micrinf_engine_metal::qwen4::run::{DraftOpts, LmHeadChoice};
    let Some(model) = crate::model() else { return };
    let c = model.dir.to_str().unwrap().to_string();
    let opts = |mtp: usize, dflash: Option<DraftOpts>| {
        let mut o = EngineOpts::new(&c);
        o.lm_head = LmHeadChoice::Full;
        o.token_bytes = Some(foreign_texts());
        o.mtp = mtp;
        o.dflash = dflash;
        o
    };
    let prompts = vec![prompt(), (0..600u32).map(|i| 1000 + (i * 104729 + 17) % 20000).collect::<Vec<u32>>()];
    let n = 64;
    let korean = Foreign { penalty: 4.0, weak: 1.0, allow: Foreign::groups_of("한국어로 설명해 줘") };
    let on = micrinf_engine_metal::backend::Sampling { foreign: korean, ..crate::greedy() };
    let want = match backend_run(opts(0, None), &on, &prompts, n) {
        Ok((want, _, t)) => {
            eprintln!("plain with F: {t:.1} s");
            want
        }
        Err(e) if e.contains("no full-vocabulary lm_head") => {
            eprintln!("skipped: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let (off, _, _) = backend_run(opts(0, None), &crate::greedy(), &prompts, n).unwrap();
    assert!(want != off, "F = 4 changed no reply: the penalty is not on");
    for k in [1, 2] {
        let (got, acc, t) = backend_run(opts(k, None), &on, &prompts, n).unwrap();
        eprintln!("MTP {k} with F: (drafts, accepted) {acc:?}, {t:.1} s");
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "prompt {s}: MTP {k} reply with F differs from the reply without MTP");
        }
    }
    let Some(d) = model.file("dflash2") else { return };
    for tree in [0, 16] {
        let (got, acc, t) =
            backend_run(opts(0, Some(DraftOpts { dir: d.clone(), drafts: 0, tree })), &on, &prompts, n).unwrap();
        eprintln!("DFlash2 tree {tree} with F: (drafts, accepted) {acc:?}, {t:.1} s");
        for (s, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g, w,
                "prompt {s}: DFlash2 (tree {tree}) reply with F differs from the reply without speculation"
            );
        }
    }
}
