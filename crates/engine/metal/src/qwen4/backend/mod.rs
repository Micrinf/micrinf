//! Qwen4 on the shared engine thread ([`crate::backend`]): its worker (`worker.rs`), generations as work units
//! (`task.rs`), sequences (`seqs.rs`), merged passes (`merged.rs`), the MTP head and the DFlash2 draft.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

use crate::backend::idle::{guard, KeepWarm};
use crate::backend::*;
use crate::device::gpu::{Error, Gpu, Result};
use crate::qwen4::dflash2::DraftModel;
use crate::qwen4::mtp::{self, HeadOpts, MtpCache, MtpDrafter, MtpHead, Policy, SpecStats};
use crate::qwen4::run::{DraftOpts, EmbTable, Engine, EngineOpts, LoopProbe, SharedHead, Snapshot};

mod merged;
mod pick;
mod seqs;
mod task;
mod worker;

use merged::*;
use pick::*;
use seqs::*;
use task::*;
pub use worker::{open, QwenWorker};

/// The engine and its drafter, with the machine's setting for the sums (crate::device::choose::sums): the forced or the saved
/// one, else the default; a first start with trees measures, and opens the engine again if the other one is faster.
fn open_engine(opts: &EngineOpts) -> Result<(Engine, Option<Mtp>, Option<Dfl>)> {
    use crate::device::choose::sums::{self, Sums};
    let load = || {
        let mut e = Engine::open(opts, opts.mtp > 0)?;
        let m = if opts.mtp > 0 { Some(Mtp::new(&mut e, opts)?) } else { None };
        let d = match &opts.dflash {
            Some(o) if opts.mtp == 0 => Some(Dfl::new(&mut e, o)?),
            Some(_) => return Err(Error("DFlash2 and MTP speculation are exclusive (mtp must be 0)".into())),
            None => None,
        };
        Ok((e, m, d))
    };
    let dir = opts.cache_dir.as_deref().filter(|_| Sums::forced().is_none());
    let key = sums::key(&opts.model_dir);
    let known = Sums::forced().or_else(|| sums::load(dir?, &key));
    sums::set_sums(known.unwrap_or(Sums::Mixed));
    let mut r = load()?;
    let (None, Some(dir), Some(_)) = (known, dir, opts.dflash.as_ref().filter(|o| o.tree > 0)) else { return Ok(r) };
    let t = std::time::Instant::now();
    let ms = match r.0.measure_sums() {
        Ok(Some(ms)) => ms,
        Ok(None) => return Ok(r),
        Err(e) => {
            eprintln!("verify passes not measured ({e}): the default setting");
            return Ok(r);
        }
    };
    let pick = ms.choice();
    eprintln!(
        "verify passes of 4 / 8 rows: {:.1} / {:.1} ms on the plain cores, {:.1} / {:.1} ms with the matrix units: {} \
         (measured once, {:.1} s)",
        ms.cores[0],
        ms.cores[1],
        ms.mixed[0],
        ms.mixed[1],
        if pick == Sums::Mixed { "matrix units" } else { "plain cores" },
        t.elapsed().as_secs_f64()
    );
    // (a start without DFlash2 takes the saved choice: one that it cannot know would give it other sums than DFlash2's)
    let saved = sums::save(dir, &key, pick);
    if !saved {
        eprintln!("the choice could not be saved in {}: matrix units", dir.display());
    }
    if pick != Sums::Mixed && saved {
        drop(r);
        sums::set_sums(pick);
        r = load()?;
    }
    Ok(r)
}

/// The MTP head, its KV cache (one row per live position) and the shared base parts.
struct Mtp {
    gpu: Gpu,
    head: MtpHead,
    cache: MtpCache,
    shared: SharedHead,
    emb: EmbTable,
    k: usize,
    /// token id -> vocabulary-A index (-1: not in vocabulary A)
    rev: Vec<i32>,
}

impl Mtp {
    fn new(e: &mut Engine, o: &EngineOpts) -> Result<Mtp> {
        let t0 = Instant::now();
        if o.mtp > crate::qwen4::run::VERIFY_MAX_ROWS - 1 {
            return Err(Error(format!(
                "mtp {}: at most {} drafts per cycle",
                o.mtp,
                crate::qwen4::run::VERIFY_MAX_ROWS - 1
            )));
        }
        e.enable_verify()?;
        let gpu = e.gpu.share();
        let hopts = HeadOpts {
            cap: e.capacity,
            max_rows: e.spec_chunk(),
            vocab_a: e.vocab_a,
            kv: e.kv,
            lm_s1_bits: e.lm_s1_bits(),
        };
        let head = match e.take_mtp_weights() {
            Some(w) => MtpHead::with_weights(&gpu, w, None, hopts, e.cfg.rope_theta)?,
            None => MtpHead::new(&gpu, &o.weights_dir().join("mtp/mtp-int8.safetensors"), hopts, e.cfg.rope_theta)?,
        };
        let cache = MtpCache::new(&gpu, e.capacity, e.kv)?;
        e.attach_mtp_kv(&cache.kc, &cache.vc);
        let mut rev = vec![-1i32; e.cfg.vocab];
        for (i, &t) in e.vocab_map.iter().enumerate() {
            if t >= 0 && (t as usize) < rev.len() {
                rev[t as usize] = i as i32;
            }
        }
        let m = Mtp { shared: e.shared_head(), emb: e.embedding_table()?, gpu, head, cache, k: o.mtp, rev };
        m.gpu.sync_residency();
        eprintln!("MTP k={} ready in {:.1} s", o.mtp, t0.elapsed().as_secs_f64());
        Ok(m)
    }
}

/// Positions of a generation's first tree proposal (then the deepest row of the last tree + 1).
const TREE_DEPTH0: usize = 4;

/// The DFlash2 draft (src/draft/dflash2) with the shared base parts: its model holds one context ring per sequence.
struct Dfl {
    gpu: Gpu,
    model: DraftModel,
    shared: SharedHead,
    emb: EmbTable,
    /// vocabulary-A index -> token id, and back (-1: not in vocabulary A)
    vmap: Vec<i32>,
    rev: Vec<i32>,
    /// drafts verified per cycle (0: chosen per cycle by crate::qwen4::dflash2::DraftLen) and the most a block has
    k: usize,
    max: usize,
    /// greedy generations: a tree of up to `tree` rows per cycle (0: chains; crate::draft::tree)
    tree: usize,
    /// sampled generations: a tree of up to `tree_s` rows per cycle (0: adaptive chains) with `kids_s` candidate
    /// children per node
    tree_s: usize,
    kids_s: usize,
    /// measured costs of the tree passes, by the number of generations in them (1, 2, ..)
    tree_cost: Vec<crate::draft::tree::TreeCost>,
}

impl Dfl {
    fn new(e: &mut Engine, o: &DraftOpts) -> Result<Dfl> {
        let t0 = Instant::now();
        let cfg = crate::qwen4::dflash2::DraftConfig::load(&o.dir)?;
        if cfg.vocab != e.cfg.vocab {
            return Err(Error(format!("DFlash2 draft vocabulary {} != the model's {}", cfg.vocab, e.cfg.vocab)));
        }
        e.set_verify_rows(cfg.block)?;
        e.set_capture(&cfg.capture_layers())?;
        e.enable_verify()?;
        let max_rows = crate::qwen4::run::TREE_MAX_ROWS;
        if o.tree > max_rows {
            eprintln!("DFlash2: trees of {} rows capped at {max_rows}", o.tree);
        }
        let tree = o.tree.min(max_rows);
        // sampled requests verify trees too (MICRINF_TREE_SAMPLED: 0 = adaptive chains instead, 1 = default: as many
        // rows as greedy trees, n >= 2: up to n rows; MICRINF_TREE_KIDS_S: candidate children per node)
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let tree_s = match env("MICRINF_TREE_SAMPLED").unwrap_or(1) {
            0 => 0,
            1 => tree,
            n => n.min(max_rows),
        };
        let tree_s = if tree >= 2 && tree_s >= 2 { tree_s } else { 0 };
        let kids_s = env("MICRINF_TREE_KIDS_S").filter(|&k| k >= 1).unwrap_or(crate::draft::tree::KIDS);
        if tree >= 2 {
            e.enable_tree()?;
        }
        let gpu = e.gpu.share();
        let mut model = DraftModel::load(&gpu, &o.dir, e.seqs(), 256, Some(e.vocab_a))?;
        // the draft's candidates read the target's trellis lm_head (no copy of it exists)
        model.set_trellis_lm(&gpu, e.lm_s1_bits())?;
        let max = cfg.block - 1;
        let k = o.drafts.min(max);
        let mut rev = vec![-1i32; e.cfg.vocab];
        for (i, &t) in e.vocab_map.iter().enumerate() {
            if t >= 0 && (t as usize) < rev.len() {
                rev[t as usize] = i as i32;
            }
        }
        let d = Dfl {
            shared: e.shared_head(),
            emb: e.embedding_table()?,
            vmap: e.vocab_map.clone(),
            rev,
            k,
            max,
            tree: if tree >= 2 { tree } else { 0 },
            tree_s,
            kids_s,
            tree_cost: vec![crate::qwen4::dflash2::tree::tree_cost().with_env_overrides(); e.seqs().max(1)],
            gpu,
            model,
        };
        d.gpu.sync_residency();
        eprintln!(
            "DFlash2 draft ({} drafts per cycle, {:.2} GB) ready in {:.1} s",
            if d.tree > 0 {
                if d.tree_s > 0 {
                    format!(
                        "greedy / sampled: trees of up to {} / {} rows ({} candidates per sampled node); chains: \
                         adaptive 0..={}",
                        d.tree, d.tree_s, d.kids_s, d.max
                    )
                } else {
                    format!("greedy: trees of up to {} rows; sampled: adaptive 0..={}", d.tree, d.max)
                }
            } else if d.k == 0 {
                format!("adaptive 0..={}", d.max)
            } else {
                d.k.to_string()
            },
            d.model.gpu_bytes() as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        Ok(d)
    }
}

/// MTP cache rows [0, offset) (K and V of both heads)
#[derive(Clone)]
struct MtpSnap {
    offset: usize,
    kv: Vec<crate::device::mlock::LockedBytes>,
}

#[derive(Clone)]
struct Snap {
    e: Snapshot,
    mtp: Option<MtpSnap>,
}

const MTP_NKV: usize = 2;

enum Phase {
    Prefill,
    /// the last emitted token (not consumed yet) and, with MTP, the next first draft
    Decode {
        cur: u32,
        dlast: Option<u32>,
    },
}

/// One generation on a sequence, run as work units ([`run_task`]).
struct Task {
    ids: Vec<u32>,
    /// prompt tokens consumed
    done: usize,
    /// the rows of the prompt's images: (sequence index of the first pad, rows)
    vis: Vec<(usize, crate::qwen4::vision::ImageRows)>,
    /// the images whose rows the vision tower has yet to make, one per work unit: (sequence index of the first pad,
    /// image), in prompt order
    todo: Vec<(usize, std::sync::Arc<micrinf_engine_common::vision::ImageSource>)>,
    max_new: u32,
    s: Sampling,
    mask: Option<Box<dyn TokenMask>>,
    /// light checkpoints inside the prompt (position, name), sorted
    stops: Vec<(usize, String)>,
    rng: Rng,
    /// speculative decoding (MTP)
    mtp: bool,
    /// speculative decoding (DFlash2 draft)
    dflash: bool,
    phase: Phase,
    end: End,
    t0: Instant,
    t1: Option<Instant>,
    st: SpecStats,
    /// the MTP drafter's chain row after this task's last cycle
    last_row: Option<usize>,
    /// DFlash2 cycles: wall seconds of the cycles, and of the draft's stages in them (crate::qwen4::dflash2::draft::Prof)
    dfl_prof: (f64, crate::qwen4::dflash2::draft::Prof),
    /// DFlash2: the draft count of the next proposal (adaptive mode)
    dfl_len: crate::qwen4::dflash2::DraftLen,
    /// DFlash2 trees: the acceptance model and the positions of the next proposal
    tree_acc: crate::draft::tree::AcceptModel,
    /// DFlash2 trees: the context for prompt-lookup chains (None until the first tree cycle, or off)
    lookup: Option<crate::qwen4::dflash2::propose::Lookup>,
    tree_depth: usize,
    tree_stats: crate::draft::tree::TreeStats,
    /// profile: run calls, units, seconds in `select`, seconds in units
    prof: (usize, usize, f64, f64),
}

/// Per-sequence worker state besides the engine's.
struct Seqs {
    snaps: Vec<Option<Snap>>,
    tasks: Vec<Option<Task>>,
    /// MTP cache rows of the sequences that are not selected
    mtp_off: Vec<usize>,
    /// sequence of the last MTP head pass (a chained draft continues the head's output bus only right after it)
    last_mtp: Option<usize>,
    /// the DFlash2 draft (EngineOpts::dflash)
    dflash: Option<Dfl>,
}

impl Seqs {
    /// Forgets sequence `slot`'s DFlash2 draft context (after its state was replaced: reset, release, a loaded
    /// slot / checkpoint / snapshot): the draft's ring is keyed by position only, so a new state reaching the ring's
    /// next position would continue another conversation's context rows.
    fn draft_clear(&mut self, slot: usize) {
        if let Some(d) = self.dflash.as_mut() {
            d.model.clear(slot);
        }
    }

    fn new(n: usize) -> Seqs {
        Seqs {
            snaps: (0..n).map(|_| None).collect(),
            tasks: (0..n).map(|_| None).collect(),
            mtp_off: vec![0; n],
            last_mtp: None,
            dflash: None,
        }
    }
}

enum Unit {
    More,
    Blocked(usize),
    Done,
}

#[cfg(test)]
mod tests;
