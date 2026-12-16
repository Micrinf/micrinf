// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Development driver of the CUDA engine (no tokenizer): greedy generation from token ids, teacher-forced logits,
//! per-layer residual dumps and timing.
//!
//!   micrinf-cuda-gen --model <dir> --ids 1,2,3 [--n 64]            greedy continuation, prints ids and ms/token
//!   micrinf-cuda-gen --model <dir> --ids-file ids.txt --force out.f32   teacher-forced: logits (V f32) per position
//!   micrinf-cuda-gen --model <dir> --ids 1,2,3 --dump out.f32       residual bus after every layer of each step
//!   micrinf-cuda-gen --model <dir> --ids 1,2,3 --profile [--n 32]   per-kernel GPU time of eager decode steps
//!   micrinf-cuda-gen --model <dir> --ids-file ids --gather idx.i32 --out lp.f32   teacher-forced log-probs at given indices
//!   micrinf-cuda-gen --model <dir> --ids-file ids --compare-prefill   chunked prefill vs decode steps
//!   micrinf-cuda-gen --model <dir> --write-lm4 <dir>/lm_head-q4.bin   write the 4-bit lm_head copy
//! Options: --kv f16|int8, --prefill (prompt through the chunked prefill), --capacity N, --no-graph, --from N (write logits from position N on), --hidden out.f32
//! --script-penalty B (the script-switch penalty, micrinf-engine engine/script.rs; token texts from --tokenizer, default
//!   <model>/tokenizer/tokenizer.json): with --gather the whole document is the response (fresh text state before its
//!   first token; position i's log-probs are those of the penalized distribution after ids[0..=i]); in greedy
//!   generation (with or without --mtp) the generated tokens are the response. Absent: no penalty, output unchanged.
//! --repeat M,B,L,S | default (the repetition guard, micrinf-engine engine/repeat.rs: DRY multiplier, base, allowed
//!   length, loop stop; `default` = the server's chat default 0.8,1.75,2,8): applied like --script-penalty (the
//!   document / the generated tokens are the response); greedy generation ends at a loop ("loop stop" on stderr).
//! --merged-sweep B1,B2,.. [--merged-modes alone,step,mtp] (with --batch-files): decode throughput of B streams at once
//!   (merged.rs).
//! --resize CAP[@K] (live context resizing, Engine::resize): in greedy generation (with or without --mtp), change the
//!   KV capacity to CAP after K generated tokens (default 16); the output must equal the run without it.
//! --lm-head a|full: vocabulary A's lm_head (default) or the full-vocabulary one of models that carry it
//!   (lm_head_full: identity vocabulary map, the gathered indices are token ids); MICRINF_LM_HEAD sets the default.
//! --digest (greedy generation without MTP): a hash of the logits bits after the prompt and after every step on
//!   stderr ("logits digest"), to compare two builds bit for bit at long contexts.
use std::io::Write;

use micrinf_engine_cuda::engine::{Engine, EngineOpts};

pub fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    // an unknown flag is an error: a silently ignored one (say an option of another build) changes what is measured
    const KNOWN: &[&str] = &[
        "--batch",
        "--batch-files",
        "--batch-profile",
        "--batch-ref",
        "--batch-sweep",
        "--capacity",
        "--compare-prefill",
        "--digest",
        "--dump",
        "--force",
        "--from",
        "--gather",
        "--gather-list",
        "--hidden",
        "--ids",
        "--ids-file",
        "--ids-files",
        "--kv",
        "--lm-head",
        "--merged-modes",
        "--merged-sweep",
        "--model",
        "--mtp",
        "--n",
        "--no-graph",
        "--out",
        "--prefill",
        "--presence",
        "--profile",
        "--profile-mtp",
        "--profile-prefill",
        "--repeat",
        "--resize",
        "--script-penalty",
        "--slot-cap",
        "--tokenizer",
        "--write-lm4",
    ];
    if let Some(a) = args.iter().find(|a| a.starts_with("--") && !KNOWN.contains(&a.as_str())) {
        return Err(format!("unknown option {a} (known: {})", KNOWN.join(" ")).into());
    }
    let model = get("--model").or_else(|| std::env::var("MICRINF_MODEL").ok()).ok_or("--model <dir> required")?;
    if let Some(p) = get("--write-lm4") {
        let mut o = EngineOpts::new(&model);
        o.capacity = 2048;
        o.prefill_rows = 0;
        let e = Engine::new(&o)?;
        e.write_lm4_file(std::path::Path::new(&p))?;
        eprintln!("wrote {p}");
        return Ok(());
    }
    let read_ids = |f: &str| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        Ok(std::fs::read_to_string(f)?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|x| !x.is_empty())
            .map(|x| x.parse())
            .collect::<Result<_, _>>()?)
    };
    let multi: Option<Vec<String>> = get("--ids-files").map(|v| v.split(',').map(|x| x.to_string()).collect());
    let mut ids: Vec<u32> = match (get("--ids"), get("--ids-file"), &multi) {
        (_, _, Some(m)) => read_ids(&m[0])?,
        _ if get("--gather-list").is_some() || get("--batch-files").is_some() => vec![],
        (Some(s), _, _) => {
            s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse()).collect::<Result<_, _>>()?
        }
        (None, Some(f), _) => read_ids(&f)?,
        _ => return Err("--ids, --ids-file or --ids-files required".into()),
    };
    let n: usize = get("--n").map(|v| v.parse()).transpose()?.unwrap_or(32);
    let mut o = EngineOpts::new(&model);
    let cap_auto = get("--capacity").as_deref() == Some("auto");
    if !cap_auto {
        o.capacity = get("--capacity").map(|v| v.parse()).transpose()?.unwrap_or(8192);
    }
    match get("--lm-head").as_deref() {
        None => {}
        Some("a") => o.lm_head_full = false,
        Some("full") => o.lm_head_full = true,
        Some(x) => return Err(format!("--lm-head {x}: a or full").into()),
    }
    if let Some(k) = get("--kv") {
        o.kv_cache = k.parse().map_err(|e: String| e)?;
    }
    if has("--no-graph") {
        o.icb = false;
    }
    let mut mtp_k: usize = get("--mtp").map(|v| v.parse()).transpose()?.unwrap_or(0);
    o.mtp = mtp_k;
    // --capacity auto: the server's default for this GPU and model (policy::default_context)
    if cap_auto {
        let (c, why) = micrinf_engine_cuda::policy::default_context(std::path::Path::new(&model), o.kv_cache, mtp_k);
        eprintln!("default context {c}: {why}");
        o.capacity = c;
        o.capacity_auto = true;
    }
    let script: Option<f32> = get("--script-penalty").map(|v| v.parse()).transpose()?;
    let mut resize: Option<(usize, usize)> = match get("--resize") {
        None => None,
        Some(v) => {
            let (c, k) = v.split_once('@').unwrap_or((v.as_str(), "16"));
            Some((c.parse()?, k.parse()?))
        }
    };
    let mut resize_at = |e: &mut Engine, generated: usize| -> Result<(), Box<dyn std::error::Error>> {
        if let Some((c, k)) = resize.filter(|r| generated >= r.1) {
            let t0 = std::time::Instant::now();
            let got = e.resize(c)?;
            eprintln!(
                "resized to {got} after {generated} generated tokens (asked {c} at {k}) in {:.3} s",
                t0.elapsed().as_secs_f64()
            );
            resize = None;
        }
        Ok(())
    };
    let repeat: Option<micrinf_engine_cuda::backend::Repeat> = match get("--repeat").as_deref() {
        None => None,
        Some("default") => {
            Some(micrinf_engine_cuda::backend::Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 })
        }
        Some(v) => {
            let f: Vec<&str> = v.split(',').collect();
            if f.len() != 4 {
                return Err("--repeat M,B,L,S (DRY multiplier, base, allowed length, loop stop) or default".into());
            }
            Some(micrinf_engine_cuda::backend::Repeat {
                multiplier: f[0].parse()?,
                base: f[1].parse()?,
                allowed_len: f[2].parse()?,
                loop_stop: f[3].parse()?,
            })
        }
    };
    if script.is_some() || repeat.is_some() {
        let t = get("--tokenizer")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(&model).join("tokenizer/tokenizer.json"));
        o.token_bytes = Some(micrinf_engine_cuda::engine::TokenBytes::from_tokenizer_json(&t)?);
    }
    let mut e = Engine::new(&o)?;
    if mtp_k > 0 && e.mtp.is_none() {
        // the load plan turned MTP off (Offload with a small slot pool; MICRINF_OFFLOAD_MTP=1 forces it)
        eprintln!("MTP off (load plan): drafts not used");
        mtp_k = 0;
    }
    let presence: f32 = get("--presence").map(|v| v.parse()).transpose()?.unwrap_or(0.0);
    let pen_on = script.is_some() || repeat.is_some() || presence != 0.0;
    if let Some(files) = get("--batch-files") {
        let files: Vec<String> = files.split(',').map(|x| x.to_string()).collect();
        let prompts: Vec<Vec<u32>> = files.iter().map(|f| read_ids(f)).collect::<Result<_, _>>()?;
        let slots: usize = get("--batch")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(prompts.len().min(micrinf_engine_cuda::engine::BM));
        let need = prompts.iter().map(|p| p.len()).max().unwrap_or(0) + n + 8;
        let scap: usize = get("--slot-cap").map(|v| v.parse()).transpose()?.unwrap_or(need.div_ceil(1024) * 1024);
        if let Some(sw) = get("--merged-sweep") {
            let modes = get("--merged-modes").unwrap_or_else(|| "alone,step,mtp".into());
            return crate::merged::sweep(&mut e, &prompts, n, &sw, &modes, scap);
        }
        e.batch_init(slots, scap)?;
        if let Some(sw) = get("--batch-sweep") {
            // throughput: the first B prompts as one batch, for each B (one engine)
            for b in sw.split(',').map(|x| x.parse::<usize>()).collect::<Result<Vec<_>, _>>()? {
                let b = b.min(prompts.len()).min(slots);
                eprintln!("== batch {b}");
                batch_run(&mut e, &files[..b], &prompts[..b], n, b, presence, script, repeat, false)?;
            }
            return Ok(());
        }
        let reference: Option<Vec<Vec<u32>>> = match get("--batch-ref") {
            Some(f) => Some(
                std::fs::read_to_string(f)?
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| l.split(',').map(|x| x.trim().parse().unwrap_or(u32::MAX)).collect())
                    .collect(),
            ),
            None => None,
        };
        REF.with(|r| *r.borrow_mut() = reference);
        return batch_run(&mut e, &files, &prompts, n, slots, presence, script, repeat, has("--batch-profile"));
    }
    if let Some(files) = multi {
        // several prompts in one process (each from an empty context): one output line per prompt; totals at the end
        let eos = [e.cfg.eos as u32, 248046];
        let (mut pf_s, mut dec_s, mut dec_n) = (0.0f64, 0.0f64, 0usize);
        let mut spec_stats = micrinf_engine_cuda::spec::SpecStats::default();
        let mut pf_n = 0usize;
        for f in &files {
            e.reset();
            if pen_on {
                e.penalty_reset(presence, script.unwrap_or(0.0));
                if let Some(r) = repeat {
                    e.repeat_reset(r);
                }
            }
            let ids = read_ids(f)?;
            let t0 = std::time::Instant::now();
            let st = if has("--prefill") {
                e.prefill_cancellable(&ids, &mut |_, _| {}, &|| false)?.0
            } else {
                e.prefill_steps(&ids, &mut |_, _| {}, &|| false)?.0
            };
            let p = t0.elapsed().as_secs_f64();
            // MICRINF_DUMP_LOGITS=<prefix>: the prompt's next-token logits (vocabulary A, f32) to <prefix>.<prompt index>
            if let Ok(d) = std::env::var("MICRINF_DUMP_LOGITS") {
                let l = e.logits();
                std::fs::write(format!("{d}.{}", pf_n), micrinf_engine_cuda::util::as_bytes(&l))?;
            }
            pf_n += 1;
            let mut tok = st.unwrap().token;
            let mut out = vec![tok];
            let t1 = std::time::Instant::now();
            if mtp_k > 0 {
                // speculative decoding (greedy), as the single-prompt path
                let mut d = e.mtp_resolve(tok)?.ok_or("no pending MTP row after the prompt")?.token;
                while out.len() < n && !eos.contains(&tok) {
                    let (em, nd, _) = micrinf_engine_cuda::spec::cycle(
                        &mut e,
                        tok,
                        d,
                        mtp_k,
                        n - out.len(),
                        &eos,
                        &mut micrinf_engine_cuda::spec::greedy,
                        &mut spec_stats,
                    )?;
                    out.extend_from_slice(&em);
                    tok = *em.last().unwrap();
                    d = nd;
                }
            } else {
                if pen_on {
                    e.penalty_add(tok);
                }
                while out.len() < n && !eos.contains(&tok) {
                    tok = e.step(tok)?.token;
                    out.push(tok);
                    if pen_on {
                        e.penalty_add(tok);
                    }
                    if repeat.is_some() && e.looped().is_some() {
                        break;
                    }
                }
            }
            let d = t1.elapsed().as_secs_f64();
            println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            eprintln!(
                "{f}: prompt {} tokens in {:.3} s; {} generated: {:.2} ms/token",
                ids.len(),
                p,
                out.len(),
                d * 1e3 / (out.len() - 1).max(1) as f64
            );
            pf_s += p;
            dec_s += d;
            dec_n += out.len() - 1;
        }
        eprintln!(
            "{} prompts: prefill {:.2} s total; decode {:.2} ms/token over {} tokens",
            files.len(),
            pf_s,
            dec_s * 1e3 / dec_n.max(1) as f64,
            dec_n
        );
        if mtp_k > 0 {
            eprintln!("MTP k={mtp_k}: {:.2} tokens/cycle", spec_stats.tokens_per_cycle());
        }
        if let Some(s) = e.offload_stats() {
            eprintln!("{s}");
        }
        eprintln!("{}", e.ngram_stats());
        return Ok(());
    }
    // --gather-list L: lines "ids gather out", each from an empty context in this process
    let jobs: Vec<(Vec<u32>, String, String)> = match (get("--gather"), get("--gather-list")) {
        (Some(g), _) => vec![(ids.clone(), g, get("--out").ok_or("--out required with --gather")?)],
        (None, Some(l)) => std::fs::read_to_string(l)?
            .lines()
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                let v: Vec<&str> = x.split_whitespace().collect();
                Ok((read_ids(v[0])?, v[1].to_string(), v[2].to_string()))
            })
            .collect::<Result<_, Box<dyn std::error::Error>>>()?,
        _ => vec![],
    };
    for (ids, g, out) in &jobs {
        // teacher-forced: per position, log-softmax over vocabulary A at the 64 indices given per position in the
        // int32 file `g` (-1: absent -> -inf), plus the argmax index and the 50th largest log-prob (66 values); written as f32 to --out
        e.reset();
        if let Some(b) = script {
            // the document is the response: fresh text state, each forced token recorded before its step
            e.penalty_reset(0.0, b);
        }
        if let Some(r) = repeat {
            e.repeat_reset(r);
        }
        let raw = std::fs::read(g)?;
        let gi: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let n_pos = gi.len() / 64;
        let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
        let t0 = std::time::Instant::now();
        for (i, &t) in ids.iter().enumerate() {
            if script.is_some() || repeat.is_some() {
                e.penalty_add(t);
            }
            e.step(t)?;
            if i >= n_pos {
                continue;
            }
            let l = e.logits();
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = l.iter().map(|&x| ((x as f64) - m).exp()).sum();
            let lse = m + z.ln();
            let mut row: Vec<f32> = gi[i * 64..(i + 1) * 64]
                .iter()
                .map(|&j| if j < 0 { f32::NEG_INFINITY } else { (l[j as usize] as f64 - lse) as f32 })
                .collect();
            let am =
                l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0;
            row.push(am as f32);
            // the 50th largest log-prob (for KL figures comparable with engines that report a top-50 only)
            let mut tmp = l.clone();
            let (_, v50, _) = tmp.select_nth_unstable_by(49, |a, b| b.total_cmp(a));
            row.push((*v50 as f64 - lse) as f32);
            f.write_all(micrinf_engine_cuda::util::as_bytes(&row))?;
        }
        eprintln!("{} positions in {:.1} s", ids.len(), t0.elapsed().as_secs_f64());
    }
    if !jobs.is_empty() {
        if let Some(s) = e.offload_stats() {
            eprintln!("{s}");
        }
        eprintln!("{}", e.ngram_stats());
        return Ok(());
    }
    if let Some(p) = get("--force") {
        // teacher-forced logits of every position >= from
        let from: usize = get("--from").map(|v| v.parse()).transpose()?.unwrap_or(0);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&p)?);
        let mut hf = get("--hidden").map(|h| std::io::BufWriter::new(std::fs::File::create(h).unwrap()));
        let t0 = std::time::Instant::now();
        let mut agree = 0usize;
        for (i, &t) in ids.iter().enumerate() {
            let st = e.step(t)?;
            if i + 1 < ids.len() && st.token == ids[i + 1] {
                agree += 1;
            }
            if i >= from {
                let l = e.logits();
                f.write_all(micrinf_engine_cuda::util::as_bytes(&l))?;
                if let Some(h) = hf.as_mut() {
                    h.write_all(micrinf_engine_cuda::util::as_bytes(&e.hidden()))?;
                }
            }
        }
        eprintln!(
            "{} positions in {:.1} s; greedy agrees with the next token at {agree}/{}; vocab {}",
            ids.len(),
            t0.elapsed().as_secs_f64(),
            ids.len() - 1,
            e.vocab_a
        );
        return Ok(());
    }
    if let Some(p) = get("--dump") {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&p)?);
        for &t in &ids {
            let (st, d) = e.step_dump(t)?;
            for l in d {
                f.write_all(micrinf_engine_cuda::util::as_bytes(&l))?;
            }
            println!("next {}", st.token);
        }
        return Ok(());
    }
    if has("--profile") {
        let mut st = None;
        for &t in &ids {
            st = Some(e.step(t)?);
        }
        let mut tok = st.unwrap().token;
        for _ in 0..n {
            tok = e.profile_step(tok)?.token;
        }
        eprint!("{}", e.profile_report());
        return Ok(());
    }
    if has("--profile-prefill") {
        e.profile_prefill(&ids)?;
        e.reset();
        e.profile_prefill(&ids)?;
        eprint!("{}", e.profile_report());
        return Ok(());
    }
    if has("--compare-prefill") {
        // the prompt through chunked prefill vs decode steps: next-token logits and the greedy continuation
        let n_cmp = n.min(32);
        let t0 = std::time::Instant::now();
        let (st, _) = e.prefill_cancellable(&ids, &mut |_, _| {}, &|| false)?;
        let tp = t0.elapsed().as_secs_f64();
        let l1 = e.logits();
        let mut tok = st.unwrap().token;
        let mut g1 = vec![tok];
        for _ in 1..n_cmp {
            tok = e.step(tok)?.token;
            g1.push(tok);
        }
        e.reset();
        let t0 = std::time::Instant::now();
        let (st, _) = e.prefill_steps(&ids, &mut |_, _| {}, &|| false)?;
        let ts = t0.elapsed().as_secs_f64();
        let l2 = e.logits();
        let mut tok = st.unwrap().token;
        let mut g2 = vec![tok];
        for _ in 1..n_cmp {
            tok = e.step(tok)?.token;
            g2.push(tok);
        }
        let lse = |l: &[f32]| {
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (a, b) = (lse(&l1), lse(&l2));
        let kl: f64 = l2
            .iter()
            .zip(&l1)
            .map(|(&q, &p)| {
                let (lq, lp) = (q as f64 - b, p as f64 - a);
                lq.exp() * (lq - lp)
            })
            .sum();
        let same = g1.iter().zip(&g2).take_while(|(x, y)| x == y).count();
        println!(
            "prompt {} tokens: prefill {:.3} s ({:.0} tok/s), decode steps {:.3} s; KL(steps || prefill) next token {:.5}; greedy continuation identical for {same}/{n_cmp} tokens",
            ids.len(), tp, ids.len() as f64 / tp, ts, kl
        );
        return Ok(());
    }
    // greedy generation
    let t0 = std::time::Instant::now();
    if let Some(b) = script {
        // the generated tokens are the response (the prompt is not)
        e.penalty_reset(0.0, b);
    }
    if let Some(r) = repeat {
        e.repeat_reset(r);
    }
    let mut st = None;
    if has("--prefill") {
        st = e.prefill_cancellable(&ids, &mut |_, _| {}, &|| false)?.0;
    } else {
        for &t in &ids {
            st = Some(e.step_mtp(t)?);
        }
    }
    let prefill = t0.elapsed().as_secs_f64();
    if mtp_k > 0 {
        // speculative decoding (greedy): k drafts per cycle
        let eos = [e.cfg.eos as u32, 248046];
        let mut tok = st.unwrap().token;
        let mut out = vec![tok];
        e.penalty_add(tok);
        let mut d = e.mtp_resolve(tok)?.ok_or("no pending MTP row after the prompt")?.token;
        let mut stats = micrinf_engine_cuda::spec::SpecStats::default();
        if has("--profile-mtp") {
            e.profile_start();
        }
        let t1 = std::time::Instant::now();
        while out.len() < n && !eos.contains(&tok) {
            resize_at(&mut e, out.len())?;
            let (em, nd, looped) = micrinf_engine_cuda::spec::cycle(
                &mut e,
                tok,
                d,
                mtp_k,
                n - out.len(),
                &eos,
                &mut micrinf_engine_cuda::spec::greedy,
                &mut stats,
            )?;
            out.extend_from_slice(&em);
            tok = *em.last().unwrap();
            d = nd;
            if looped && !eos.contains(&tok) {
                break;
            }
        }
        let dec = t1.elapsed().as_secs_f64();
        let k = (out.len() - 1).max(1) as f64;
        println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
        eprintln!(
            "prompt {} tokens in {:.2} s; {} generated with MTP k={mtp_k}: {:.2} ms/token wall; {:.2} tokens/cycle (accepted {}/{} drafts, hist {:?}); per cycle: drafts {:.2} ms, verify {:.2} ms, update {:.2} ms",
            ids.len(),
            prefill,
            out.len(),
            dec * 1e3 / k,
            stats.tokens_per_cycle(),
            stats.accepted,
            stats.drafted,
            stats.hist,
            stats.draft_s * 1e3 / stats.cycles.max(1) as f64,
            stats.verify_s * 1e3 / stats.cycles.max(1) as f64,
            stats.update_s * 1e3 / stats.cycles.max(1) as f64
        );
        if has("--profile-mtp") {
            e.profile_tick(stats.cycles);
            eprintln!("per cycle:\n{}", e.profile_report());
        }
        return Ok(());
    }
    let mut tok = st.unwrap().token;
    let mut out = vec![tok];
    let (mut gpu, mut wall) = (0.0, 0.0);
    // FNV-1a over the logits bits of every distribution (prompt, then each step)
    let mut digest: Option<u64> = has("--digest").then_some(0xcbf2_9ce4_8422_2325);
    let mut fold = |e: &Engine| {
        if let Some(h) = digest.as_mut() {
            for x in e.logits() {
                for b in x.to_bits().to_le_bytes() {
                    *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    };
    fold(&e);
    let t1 = std::time::Instant::now();
    for _ in 1..n {
        if tok == e.cfg.eos as u32 || tok == 248046 {
            break;
        }
        e.penalty_add(tok);
        if let Some(d) = e.looped() {
            eprintln!("loop stop: the response ends in a {d}");
            break;
        }
        resize_at(&mut e, out.len())?;
        let s = e.step(tok)?;
        gpu += s.gpu_s;
        wall += s.wall_s;
        tok = s.token;
        out.push(tok);
        fold(&e);
    }
    let dec = t1.elapsed().as_secs_f64();
    let k = (out.len() - 1).max(1) as f64;
    println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    eprintln!(
        "prompt {} tokens in {:.2} s ({}); {} generated: {:.2} ms/token wall ({:.2} ms GPU, {:.2} ms step wall)",
        ids.len(),
        prefill,
        if has("--prefill") { "chunked prefill" } else { "decode steps" },
        out.len(),
        dec * 1e3 / k,
        gpu * 1e3 / k,
        wall * 1e3 / k
    );
    if let Some(h) = digest {
        eprintln!("logits digest {h:016x} ({} distributions)", out.len());
    }
    if let Some(s) = e.offload_stats() {
        eprintln!("{s}");
    }
    ids.clear();
    Ok(())
}

/// Batched greedy decoding of several prompts (continuous batching over `slots` sequence slots): one output line per
/// prompt (in file order), per-step timing by batch size on stderr.
#[allow(clippy::too_many_arguments)]
fn batch_run(
    e: &mut Engine,
    files: &[String],
    prompts: &[Vec<u32>],
    n: usize,
    slots: usize,
    presence: f32,
    script: Option<f32>,
    repeat: Option<micrinf_engine_cuda::backend::Repeat>,
    profile: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let eos = [e.cfg.eos as u32, 248046];
    let pen_on = script.is_some() || repeat.is_some() || presence != 0.0;
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    // active: (prompt index, sequence, last token)
    let mut active: Vec<(usize, usize, u32)> = Vec::new();
    let mut next = 0usize;
    let mut pf_s = 0.0f64;
    // batch size -> (steps, seconds, gpu seconds)
    let mut by_b: std::collections::BTreeMap<usize, (usize, f64, f64)> = Default::default();
    let t_all = std::time::Instant::now();
    let mut dec_tokens = 0usize;
    let mut dec_s = 0.0f64;
    let mut steps_done = 0usize;
    let many = std::env::var("MICRINF_GEN_PREFILL_MANY").map(|v| v == "1").unwrap_or(false);
    loop {
        // MICRINF_GEN_PREFILL_MANY=1: the waiting prompts that fit prefilled in one seq_prefill_many call
        if many {
            let mut group: Vec<(usize, usize)> = Vec::new();
            let mut rows = 0;
            while active.len() + group.len() < slots
                && next < prompts.len()
                && rows + prompts[next].len() <= e.batch_prefill_rows()
            {
                let s = e.seq_new()?;
                if pen_on {
                    e.seq_penalty_reset(s, presence, script.unwrap_or(0.0))?;
                    if let Some(r) = repeat {
                        e.seq_repeat_reset(s, r)?;
                    }
                }
                rows += prompts[next].len();
                group.push((next, s));
                next += 1;
            }
            if !group.is_empty() {
                let items: Vec<(usize, &[u32])> = group.iter().map(|&(i, s)| (s, prompts[i].as_slice())).collect();
                let t0 = std::time::Instant::now();
                let st = e.seq_prefill_many(&items)?;
                pf_s += t0.elapsed().as_secs_f64();
                eprintln!("prefill_many: {} prompts, {rows} rows in {:.3} s", group.len(), t0.elapsed().as_secs_f64());
                for (&(i, s), st) in group.iter().zip(&st) {
                    let tok = st.token;
                    outs[i].push(tok);
                    if pen_on {
                        e.seq_penalty_add(s, tok)?;
                    }
                    if outs[i].len() >= n || eos.contains(&tok) {
                        e.seq_remove(s);
                    } else {
                        active.push((i, s, tok));
                    }
                }
            }
        }
        // admit prompts while slots are free
        while active.len() < slots && next < prompts.len() {
            let i = next;
            next += 1;
            let s = e.seq_new()?;
            if pen_on {
                e.seq_penalty_reset(s, presence, script.unwrap_or(0.0))?;
                if let Some(r) = repeat {
                    e.seq_repeat_reset(s, r)?;
                }
            }
            let t0 = std::time::Instant::now();
            let (st, _) = e.seq_prefill(s, &prompts[i], &mut |_, _| {}, &|| false)?;
            pf_s += t0.elapsed().as_secs_f64();
            let tok = st.ok_or("empty prompt")?.token;
            outs[i].push(tok);
            if pen_on {
                e.seq_penalty_add(s, tok)?;
            }
            if outs[i].len() >= n || eos.contains(&tok) {
                e.seq_remove(s);
            } else {
                active.push((i, s, tok));
            }
        }
        if active.is_empty() {
            break;
        }
        if profile && steps_done == 4 {
            e.profile_start();
        }
        let rows: Vec<(usize, u32)> = active.iter().map(|a| (a.1, a.2)).collect();
        let t0 = std::time::Instant::now();
        let st = e.seq_step(&rows)?;
        let dt = t0.elapsed().as_secs_f64();
        steps_done += 1;
        e.profile_tick(1);
        let b = rows.len();
        // (the first pass of a batch size captures its graph: not timed)
        if let Some(x) = by_b.get_mut(&b) {
            x.0 += 1;
            x.1 += dt;
            x.2 += st[0].gpu_s;
            dec_tokens += b;
            dec_s += dt;
        } else {
            by_b.insert(b, (0, 0.0, 0.0));
        }
        let mut keep = Vec::new();
        for (r, (a, s)) in active.iter().zip(&st).enumerate() {
            let (i, sid, _) = *a;
            // --batch-ref: at a sequence's first token differing from the reference, the logit gap between the two
            // (this pass's candidates: exact INT8 lm_head logits, penalties applied)
            let j = outs[i].len();
            let diverged = REF.with(|rf| {
                rf.borrow().as_ref().map(|rf| (0..j).any(|k| rf[i].get(k) != Some(&outs[i][k]))).unwrap_or(true)
            });
            if let Some(want) = REF
                .with(|rf| rf.borrow().as_ref().and_then(|rf| rf[i].get(j).copied()))
                .filter(|&w| !diverged && w != s.token)
            {
                let c = e.candidates_row(r)?;
                let lg = |t: u32| e.vocab_index(t).and_then(|vi| c.iter().find(|x| x.1 == vi)).map(|x| x.0);
                eprintln!(
                    "divergence: prompt {i} token {j}: batched {} (logit {:?}), reference {want} (logit {:?})",
                    s.token,
                    lg(s.token),
                    lg(want)
                );
            }
            // MICRINF_BATCH_DUMP=<file> (with --batch-ref): teacher-forced on the reference tokens, the 16 largest
            // candidate logits of every row and step appended to the file ("prompt step index:logit ...")
            let forced = match std::env::var("MICRINF_BATCH_DUMP") {
                Ok(f) => {
                    let mut c = e.candidates_row(r)?;
                    c.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let line: Vec<String> = c.iter().take(16).map(|x| format!("{}:{}", x.1, x.0)).collect();
                    let mut fh = std::fs::OpenOptions::new().create(true).append(true).open(f)?;
                    writeln!(fh, "{i} {j} {}", line.join(" "))?;
                    REF.with(|rf| rf.borrow().as_ref().and_then(|rf| rf[i].get(j).copied()))
                }
                Err(_) => None,
            };
            let tok = forced.unwrap_or(s.token);
            outs[i].push(tok);
            if pen_on {
                e.seq_penalty_add(sid, tok)?;
            }
            let looped = repeat.is_some() && e.seq_looped(sid)?.is_some();
            if outs[i].len() >= n
                || eos.contains(&tok)
                || looped
                || forced.is_none() && std::env::var("MICRINF_BATCH_DUMP").is_ok()
            {
                e.seq_remove(sid);
            } else {
                keep.push((i, sid, tok));
            }
        }
        active = keep;
        if profile && steps_done == 12 {
            eprintln!("{}", e.profile_report());
            return Ok(());
        }
    }
    for o in &outs {
        println!("{}", o.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    }
    for (f, o) in files.iter().zip(&outs) {
        eprintln!("{f}: {} tokens", o.len());
    }
    eprintln!("batch size  steps   ms/step  gpu ms/step  tok/s (aggregate)  tok/s per sequence");
    for (b, (k, s, g)) in &by_b {
        let ms = s * 1e3 / *k as f64;
        eprintln!(
            "{b:>10} {k:>6} {ms:>9.2} {:>12.2} {:>18.1} {:>19.1}",
            g * 1e3 / *k as f64,
            *b as f64 * 1e3 / ms,
            1e3 / ms
        );
    }
    eprintln!(
        "{} prompts on {slots} slots: prefill {pf_s:.2} s; decode {dec_tokens} tokens in {dec_s:.2} s = {:.1} tok/s; wall {:.2} s",
        prompts.len(),
        dec_tokens as f64 / dec_s.max(1e-9),
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

thread_local! {
    /// --batch-ref: the reference outputs (one line per prompt)
    static REF: std::cell::RefCell<Option<Vec<Vec<u32>>>> = const { std::cell::RefCell::new(None) };
}
