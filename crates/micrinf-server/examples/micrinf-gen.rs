//! Greedy generation with the Micrinf engine, for output checks and speed measurements (no chat template, no server).
//!
//!   cargo run --release -p micrinf-server --example micrinf-gen -- [--model <dir>]
//!       (--ids 1,2,3 | --ids-file <file> | --prompt <text>) [--max-tokens 64] [--capacity 131072] [--chunk 2048]
//!       [--mtp 0,1,..] [--kv-cache int8|f16] [--lm-head a|full] [--text]
//!
//! The model directory defaults to $MICRINF_MODEL. Prints the generated ids (comma separated) on stdout (`--text`:
//! the decoded text instead) and timings on stderr. The prompt is prefilled in chunks of `--chunk` rows (default
//! 2048; `--chunk 1`: one decode step per token). Plain decode steps unless `--mtp` lists draft counts: one run per
//! entry (0 = plain decode, k = MTP speculative decoding with k drafts per cycle), in order, each compared with the
//! first k = 0 run (greedy output must be identical). `--kv-cache`: KV cache format (default int8). With
//! MICRINF_STATS=1 the usage statistics (micrinf_engine::stats) are collected and their summary printed at the end.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
#[cfg(target_os = "macos")]
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use micrinf_engine::engine::{Engine, EngineOpts};
#[cfg(target_os = "macos")]
use micrinf_server::text::tokenizer::Tok;

#[cfg(target_os = "macos")]
type Res<T> = Result<T, Box<dyn std::error::Error>>;

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn usage() -> String {
    let src = include_str!("micrinf-gen.rs");
    src.lines()
        .take_while(|l| l.starts_with("//!"))
        .map(|l| l.trim_start_matches("//!").trim_start_matches(' '))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(target_os = "macos")]
fn run() -> Res<()> {
    let mut model: Option<PathBuf> =
        std::env::var_os(micrinf_server::run::model::MODEL_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let (mut ids_s, mut prompt, mut max_tokens) = (String::new(), None::<String>, 64usize);
    let (mut capacity, mut chunk, mut text) = (131072usize, 2048usize, false);
    let mut mtp: Vec<usize> = Vec::new();
    let mut kv_cache = micrinf_engine::kv::KvCache::default();
    let mut lm_head = micrinf_engine::engine::LmHeadChoice::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("{a}: value missing"));
        match a.as_str() {
            "--model" => model = Some(next()?.into()),
            "--ids" => ids_s = next()?,
            "--ids-file" => ids_s = std::fs::read_to_string(next()?)?,
            "--prompt" => prompt = Some(next()?),
            "--max-tokens" => max_tokens = next()?.parse()?,
            "--capacity" => capacity = next()?.parse()?,
            "--chunk" => chunk = next()?.parse()?,
            "--mtp" => mtp = next()?.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>()?,
            "--text" => text = true,
            "--kv-cache" => kv_cache = next()?.parse()?,
            "--lm-head" => lm_head = next()?.parse()?,
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            _ => return Err(format!("unknown argument {a} (see --help)").into()),
        }
    }
    let model = model.ok_or("no model directory: pass --model <dir> or set MICRINF_MODEL")?;
    let tok = match prompt.is_some() || text {
        true => Some(Tok::load(&model.join("tokenizer/tokenizer.json")).map_err(|e| e.to_string())?),
        false => None,
    };
    let ids: Vec<u32> = match (&prompt, &tok) {
        (Some(p), Some(t)) => t.encode(p).map_err(|e| e.to_string())?,
        _ => ids_s
            .trim()
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?,
    };
    if ids.is_empty() {
        return Err("no prompt: pass --ids, --ids-file or --prompt".into());
    }
    let mut o = EngineOpts::new(&model);
    o.capacity = capacity;
    o.prefill_rows = if chunk <= 1 { 0 } else { chunk };
    o.kv_cache = kv_cache;
    o.lm_head = lm_head;
    eprintln!("KV cache {kv_cache}");
    if micrinf_server::run::stats::enabled_by_env() {
        micrinf_engine::stats::enable();
    }
    let r = gen(&o, tok.as_ref(), text, &ids, max_tokens, &mtp);
    if micrinf_engine::stats::on() {
        let d = micrinf_engine::stats::take();
        let mut a = micrinf_server::run::stats::Aggregate::default();
        a.add(&d);
        a.since_unix = micrinf_server::run::daemon::now_unix();
        a.updated_unix = a.since_unix;
        a.summary =
            micrinf_server::run::stats::summarize(&a, &micrinf_server::run::stats::merge_rows(Vec::new(), d.rows));
        let rep = micrinf_server::run::stats::Report::new(true, std::path::Path::new("(this run, not saved)"), &a);
        eprintln!("{}", micrinf_server::run::stats::human(&rep));
    }
    r
}

#[cfg(target_os = "macos")]
fn gen(o: &EngineOpts, tok: Option<&Tok>, text: bool, ids: &[u32], max_tokens: usize, mtp: &[usize]) -> Res<()> {
    let mut e = Engine::new(o)?;
    let print = |out: &[u32]| match &tok {
        Some(t) if text => println!("{}", t.decode(out)),
        _ => println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")),
    };
    if !mtp.is_empty() {
        return run_mtp(&mut e, o, ids, max_tokens, mtp, &print);
    }
    let eos = [e.cfg.eos as u32, 248046];
    let t0 = Instant::now();
    let st = e.prefill(ids, &mut |_, _| {})?;
    let pf = t0.elapsed().as_secs_f64();
    let mut out = vec![st.step.token];
    let t1 = Instant::now();
    while out.len() < max_tokens && !eos.contains(out.last().unwrap()) {
        out.push(e.step(*out.last().unwrap())?.token);
    }
    let dc = t1.elapsed().as_secs_f64();
    print(&out);
    let nd = out.len() - 1;
    eprintln!(
        "prefill {} tok {:.2} s ({:.1} tok/s, {} chunks), decode {nd} tok {:.2} s ({:.2} tok/s)",
        ids.len(),
        pf,
        ids.len() as f64 / pf,
        st.chunks,
        dc,
        nd as f64 / dc.max(1e-9),
    );
    Ok(())
}

/// Greedy generation with and without MTP speculative decoding, one run per entry of `ks` (0 = plain decode steps):
/// output identity vs the first k = 0 run, decode tok/s, tokens per cycle.
#[cfg(target_os = "macos")]
fn run_mtp(
    e: &mut Engine,
    o: &EngineOpts,
    ids: &[u32],
    max_tokens: usize,
    ks: &[usize],
    print: &dyn Fn(&[u32]),
) -> Res<()> {
    use micrinf_engine::mtp::{self, HeadOpts, MtpCache, MtpDrafter, MtpHead};
    let gpu = e.gpu.share();
    let shared = e.shared_head();
    let emb = e.embedding_table()?;
    e.enable_verify()?;
    let hopts = HeadOpts {
        cap: e.capacity,
        max_rows: e.spec_chunk(),
        vocab_a: e.vocab_a,
        kv: e.kv,
        lm_s1_bits: e.lm_s1_bits(),
    };
    let mut head = MtpHead::new(&gpu, &o.weights_dir().join("mtp/mtp-int8.safetensors"), hopts, e.cfg.rope_theta)?;
    let mut cache = MtpCache::new(&gpu, e.capacity, e.kv)?;
    // the head's attention reads the MTP K / V through the selected sequence's page table (as the backend sets it)
    cache.pt = Some(e.page_table(0).clone());
    let eos = [e.cfg.eos as u32, 248046];
    let mut reference: Option<Vec<u32>> = None;
    for &k in ks {
        e.reset();
        cache.reset();
        let t0 = Instant::now();
        let mut first: Option<Instant> = None;
        let (out, extra) = if k == 0 {
            let st = e.prefill(ids, &mut |_, _| {})?;
            first = Some(Instant::now());
            let mut out = vec![st.step.token];
            while out.len() < max_tokens && !eos.contains(out.last().unwrap()) {
                out.push(e.step(*out.last().unwrap())?.token);
            }
            (out, String::new())
        } else {
            let mut dr = MtpDrafter::with_cache(&gpu, &mut head, &mut cache, shared.lm_head(), &emb);
            let (out, st) = mtp::generate(e, &mut dr, ids, max_tokens, k, |_| {
                if first.is_none() {
                    first = Some(Instant::now());
                }
            })?;
            (
                out,
                format!(
                    " cycles {} tokens/cycle {:.3} accepted {:?}",
                    st.cycles,
                    st.tokens_per_cycle(),
                    st.accept_hist
                ),
            )
        };
        let total = t0.elapsed().as_secs_f64();
        let dec = first.map(|f| f.elapsed().as_secs_f64()).unwrap_or(0.0);
        let nd = out.len() - 1;
        let same = match &reference {
            None => {
                if k == 0 {
                    reference = Some(out.clone());
                }
                "reference".to_string()
            }
            Some(r) => match r.iter().zip(&out).position(|(a, b)| a != b) {
                None if r.len() == out.len() => "identical".to_string(),
                None => format!("prefix-equal (len {} vs {})", out.len(), r.len()),
                Some(j) => format!("DIFFERS at generated token {j} ({} vs {})", out[j], r[j]),
            },
        };
        print(&out);
        eprintln!(
            "mtp k={k}: prefill+first {:.2} s, decode {nd} tok {:.2} s = {:.2} tok/s; output {same};{extra}",
            total - dec,
            dec,
            nd as f64 / dec.max(1e-9)
        );
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("micrinf-gen drives the Metal engine; on Linux / CUDA use micrinf-cuda-gen (crates/engine/cuda)");
    std::process::exit(2);
}
