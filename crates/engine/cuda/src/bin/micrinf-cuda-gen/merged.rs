// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! `--merged-sweep B1,B2,..` (with `--batch-files`): decode throughput of B streams at once, greedy, for each B and
//! mode (`--merged-modes`, default all):
//!   step   merged passes of one row per stream over the engine's sequences (`multi_step`, no MTP)
//!   mtp    merged k = 1 MTP cycles (`merged_cycle`: every stream verifies its token + its draft in one pass)
//!   alone  B = 1 only: the single-stream path, MTP k = 1 cycles (`spec::cycle`) and plain steps
//! Every stream decodes `--n` tokens after its prompt (EOS ignored, so B stays constant); the first passes of each B
//! (graph capture) are not timed. Prompts are prefilled one by one (not timed) into sequences 0.. (context/seq.rs,
//! each of the engine's capacity).
use micrinf_engine_cuda::engine::batch::multi::MStream;
use micrinf_engine_cuda::engine::{Engine, Step};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const WARM: usize = 3;

pub fn sweep(e: &mut Engine, prompts: &[Vec<u32>], n: usize, sizes: &str, modes: &str, _scap: usize) -> Res<()> {
    let sizes: Vec<usize> = sizes.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    let bmax = sizes.iter().copied().max().unwrap_or(1).min(micrinf_engine_cuda::engine::BM).min(prompts.len());
    let modes: Vec<&str> = modes.split(',').collect();
    let mut rows = Vec::new();
    if modes.contains(&"alone") {
        for mtp in [true, false] {
            if mtp && e.mtp.is_none() {
                continue;
            }
            let (tok, s) = alone(e, &prompts[0], n, mtp)?;
            let name = if mtp { "alone+mtp" } else { "alone" };
            eprintln!("{name}: {tok} tokens in {s:.2} s = {:.1} tok/s", tok as f64 / s);
            rows.push((name.to_string(), 1usize, tok as f64 / s, 0.0, 0.0));
        }
    }
    let got = e.seq_init(bmax, 0)?;
    if got < bmax {
        return Err(format!("{got} sequences fit, {bmax} asked").into());
    }
    for &b in &sizes {
        let b = b.min(bmax);
        for &m in &modes {
            let r = match m {
                "step" => batched(e, &prompts[..b], n, false)?,
                // (2 rows per stream: at most BM / 2 streams)
                "mtp" if e.mtp.is_some() && 2 * b <= micrinf_engine_cuda::engine::BM => {
                    batched(e, &prompts[..b], n, true)?
                }
                _ => continue,
            };
            eprintln!(
                "{m} B={b}: {:.1} tok/s total ({:.1} per stream), {:.2} tokens/pass, {:.2} ms/pass",
                r.0,
                r.0 / b as f64,
                r.1,
                r.2
            );
            rows.push((m.to_string(), b, r.0, r.1, r.2));
        }
    }
    eprintln!("mode         B   tok/s total   tok/s/stream   tokens/pass   ms/pass");
    for (m, b, t, tp, ms) in &rows {
        eprintln!("{m:<10} {b:>3} {t:>13.1} {:>14.1} {tp:>13.2} {ms:>9.2}", t / *b as f64);
    }
    Ok(())
}

/// Single-stream greedy decode of `n` tokens (timed after the first WARM tokens): (tokens, seconds).
fn alone(e: &mut Engine, ids: &[u32], n: usize, mtp: bool) -> Res<(usize, f64)> {
    e.select(0)?;
    e.release();
    e.reserve_region(ids.len() + n + 16)?;
    e.penalty_reset(0.0, 0.0);
    let (st, _) = e.prefill_cancellable(ids, &mut |_, _| {}, &|| false)?;
    let mut tok = st.ok_or("empty prompt")?.token;
    e.penalty_add(tok);
    let mut draft = if mtp { e.mtp_resolve(tok)?.map(|s| s.token) } else { None };
    let mut stats = micrinf_engine_cuda::spec::SpecStats::default();
    let mut got = 1;
    let mut t0 = None;
    let mut timed = 0;
    while got < n {
        if got >= WARM && t0.is_none() {
            t0 = Some(std::time::Instant::now());
            timed = got;
        }
        if let Some(d) = draft {
            let mut pol = micrinf_engine_cuda::spec::greedy;
            let (em, nd, _) = micrinf_engine_cuda::spec::cycle(e, tok, d, 1, n - got, &[], &mut pol, &mut stats)?;
            got += em.len();
            tok = *em.last().unwrap();
            draft = Some(nd);
        } else {
            tok = e.step(tok)?.token;
            e.penalty_add(tok);
            got += 1;
        }
    }
    let s = t0.map(|t| t.elapsed().as_secs_f64()).unwrap_or(1e-9);
    Ok((got - timed, s))
}

/// B streams decoded together (multi_step passes or merged MTP cycles): (tok/s, tokens per pass, ms per pass).
fn batched(e: &mut Engine, prompts: &[Vec<u32>], n: usize, mtp: bool) -> Res<(f64, f64, f64)> {
    let b = prompts.len();
    let mut st: Vec<MStream> = Vec::with_capacity(b);
    for (q, p) in prompts.iter().enumerate() {
        e.select(q)?;
        e.release();
        e.reserve_region(p.len() + n + 16)?;
        e.penalty_reset(0.0, 0.0);
        let (s, _) = e.prefill_cancellable(p, &mut |_, _| {}, &|| false)?;
        let tok = s.ok_or("empty prompt")?.token;
        e.penalty_add(tok);
        let draft = if mtp { e.mtp_resolve(tok)?.map(|x| x.token) } else { None };
        st.push(MStream { seq: q, cur: tok, draft, mtp, max_emit: n });
    }
    let mut got = vec![1usize; b];
    let (mut passes, mut toks, mut secs, mut gpu, mut wpass) = (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64);
    let mut g_last = (0.0f64, 0.0f64);
    let mut pass = 0;
    while got.iter().all(|&g| g < n) {
        let t0 = std::time::Instant::now();
        let emitted: Vec<usize> = if mtp {
            let mut pol = |e: &Engine, _: usize, row: usize, s: Step, d: Option<u32>| {
                micrinf_engine_cuda::spec::greedy(e, row, s, d)
            };
            let out = e.merged_cycle(&st, &[], &mut pol)?;
            for (m, o) in st.iter_mut().zip(&out) {
                m.cur = *o.emitted.last().unwrap();
                m.draft = o.draft;
            }
            out.iter().map(|o| o.emitted.len()).collect()
        } else {
            let seqs: Vec<usize> = st.iter().map(|m| m.seq).collect();
            let toks: Vec<u32> = st.iter().map(|m| m.cur).collect();
            let out = e.multi_step(&seqs, &toks)?;
            g_last = (out[0].gpu_s, out[0].wall_s);
            for (m, o) in st.iter_mut().zip(&out) {
                m.cur = o.token;
                e.select(m.seq)?;
                e.penalty_add(o.token);
            }
            vec![1; b]
        };
        let dt = t0.elapsed().as_secs_f64();
        for (g, k) in got.iter_mut().zip(&emitted) {
            *g += k;
        }
        pass += 1;
        if pass > WARM {
            passes += 1;
            toks += emitted.iter().sum::<usize>();
            secs += dt;
            gpu += g_last.0;
            wpass += g_last.1;
        }
    }
    for m in &st {
        e.select(m.seq)?;
        e.release();
    }
    let p = passes.max(1) as f64;
    if !mtp {
        eprintln!("  (pass: gpu {:.2} ms, call {:.2} ms)", gpu * 1e3 / p, wpass * 1e3 / p);
    }
    Ok((toks as f64 / secs.max(1e-9), toks as f64 / p, secs * 1e3 / p))
}
