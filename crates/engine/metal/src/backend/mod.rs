//! micrinf-server's `Backend` contract on the in-process Metal engine.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub use crate::context::seq::{PoolInfo, Region};
use crate::device::gpu::{Error, Gpu, Result};
use crate::draft::dflash2::DraftModel;
use crate::draft::mtp::{self, HeadOpts, MtpCache, MtpDrafter, MtpHead, Policy, SpecStats};
pub use crate::run::repeat::Repeat;
pub use crate::run::script::Foreign;
use crate::run::{DraftOpts, EmbTable, Engine, EngineOpts, LoopProbe, SharedHead, Snapshot};
use micrinf_engine_common::vision::ImageSource;

mod merged;
mod pick;
mod seqs;
mod task;
mod worker;

use merged::*;
use pick::*;
use seqs::*;
use task::*;
use worker::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    Live,
    Snap,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off
    pub top_k: u32,
    /// subtracted from the logit of every token generated so far in this response (0 = off; OpenAI semantics)
    pub presence_penalty: f32,
    /// subtracted from the logit of the Latin-initial tokens after Korean text (engine/script.rs; 0 = off)
    pub script_penalty: f32,
    /// subtracted from the logit of tokens that switch into another script (engine/script.rs; default: off)
    pub foreign: Foreign,
    /// tokens the response may not contain (ops/head.rs; default: none)
    pub ban: Ban,
    /// repetition guard: DRY penalty and loop stop (engine/repeat.rs; default: off)
    pub repeat: Repeat,
    pub seed: Option<u64>,
}

/// Token ids a response may not contain: probability 0 in greedy and sampled decoding (with MTP too). EOS is never
/// banned.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ban {
    /// banned at every step
    pub ids: Vec<u32>,
    /// allowed until it is generated, banned after (the end of the reasoning, `</think>`)
    pub once: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Eos,
    Length,
    /// stopped through [`MetalBackend::cancel_handle`]
    Cancelled,
    /// the response ended in a loop ([`Repeat::loop_stop`])
    Loop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct End {
    pub reason: EndReason,
    pub n_prompt: usize,
    pub n_gen: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// tokens in live after the call
    pub context: usize,
    /// speculative decoding (MTP) of this call: verify cycles, drafts, accepted drafts (0 without MTP)
    pub mtp_cycles: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    /// light checkpoints saved during the prefill (see [`MetalBackend::generate_with`]): name, host bytes
    pub checkpoints: Vec<(String, u64)>,
}

/// Where [`MetalBackend::load_checkpoint`] takes the KV rows [0, pos) of a light checkpoint from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSource {
    /// they are still in the KV buffers (the caller checked that the rows hold the checkpoint's tokens)
    Live,
    /// from saved slot `name` (its first pos tokens are the checkpoint's)
    Slot(String),
    /// from the snapshot of the last prompt
    Snap,
    /// copied from sequence `n`'s KV rows (its first pos tokens are the checkpoint's)
    Seq(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Token(u32),
    Progress(usize, usize),
    /// a light checkpoint was saved during the prefill (name, host bytes); it is listed in `End::checkpoints` too
    Checkpoint(String, u64),
}

/// Constrained decoding (structured outputs): the token ids allowed at each step. Runs on the engine thread, once
/// per generated token (the masked lm_head: ops/head.rs). A generation with a mask runs plain decode steps
/// (no MTP: the verify rows would need one mask per draft).
pub trait TokenMask: Send {
    /// The token ids allowed next, as a bitmap (bit t % 32 of word t / 32), or None: any token.
    fn allowed(&mut self) -> Option<&[u32]>;
    /// `token` was generated.
    fn push(&mut self, token: u32);
}

enum Cmd {
    Gen {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        images: Vec<(Arc<ImageSource>, usize)>,
        events: Sender<Ev>,
    },
    LoadCheckpoint(String, KvSource, Sender<Result<()>>),
    Save(String, Sender<Result<()>>),
    Load(String, Sender<Result<()>>),
    Drop(String, Sender<Result<()>>),
    Reset(Sender<Result<()>>),
    Resize(usize, Sender<Result<Resized>>),
    Select(usize, Sender<Result<()>>),
    Start {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        images: Vec<(Arc<ImageSource>, usize)>,
        reply: Sender<Result<()>>,
    },
    PrefillSoon {
        before: Vec<u32>,
        ids: Vec<u32>,
        rows: usize,
    },
    Run {
        seq: usize,
        quota: Quota,
        events: Sender<Ev>,
    },
    Reserve(usize, Sender<Result<bool>>),
    Release(Sender<Result<()>>),
    SwapOut(Sender<Result<bool>>),
    Persist(std::path::PathBuf, Sender<Result<Option<u64>>>),
    LoadPersisted(std::path::PathBuf, Sender<Result<Option<usize>>>),
    Pool(Sender<PoolInfo>),
    RunMerged {
        seqs: Vec<usize>,
        events: Sender<Ev>,
    },
}

/// Result of [`MetalBackend::resize`].
#[derive(Debug, Clone, PartialEq)]
pub struct Resized {
    /// the new KV capacity (rounded up to a multiple of 2048)
    pub capacity: usize,
    /// live tokens kept
    pub kept: usize,
    /// slots and checkpoints dropped because they hold more tokens than the new capacity
    pub dropped: Vec<String>,
    /// seconds the resize took
    pub seconds: f64,
}

enum Ev {
    E(GenEvent),
    Done(Result<End>),
    Run(Result<RunOut>),
    /// an event of sequence n (merged pass)
    Seq(usize, GenEvent),
    Merged(Result<Vec<RunOut>>),
}

/// The engine lives on a dedicated thread (Metal objects never leave it); [`MetalBackend`] only sends commands, so it
/// is `Send` as the server's `Backend` trait requires. The types mirror `micrinf_server::backend` one to one, so the
/// server-side adapter is mechanical:
///
/// ```ignore
/// struct Metal(micrinf_engine_metal::backend::MetalBackend);
/// impl Backend for Metal {
///     fn generate(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling, on: &mut dyn FnMut(GenEvent)) -> Result<End> {
///         let from = match from { From::Live => mb::From::Live, From::Snap => mb::From::Snap };
///         let s = mb::Sampling { temperature: s.temperature, top_p: s.top_p, top_k: s.top_k,
///                                presence_penalty: s.presence_penalty, script_penalty: s.script_penalty,
///                                foreign: s.foreign,
///                                ban: s.ban.clone(), repeat: s.repeat, seed: s.seed };
///         let e = self.0.generate(from, ids, max_new, &s, None, &mut |ev| on(match ev {
///             mb::GenEvent::Token(t) => GenEvent::Token(t),
///             mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
///         }))?;
///         Ok(End { reason: match e.reason { mb::EndReason::Eos => EndReason::Eos, mb::EndReason::Loop => EndReason::Loop,
///                                           _ => EndReason::Length },
///                  n_prompt: e.n_prompt, n_gen: e.n_gen, prefill_s: e.prefill_s, decode_s: e.decode_s, context: e.context })
///     }
///     fn save(&mut self, n: &str) -> Result<()> { Ok(self.0.save(n)?) }
///     fn load(&mut self, n: &str) -> Result<()> { Ok(self.0.load(n)?) }
///     fn drop_slot(&mut self, n: &str) -> Result<()> { Ok(self.0.drop_slot(n)?) }
///     fn reset(&mut self) -> Result<()> { Ok(self.0.reset()?) }
/// }
/// ```
pub struct MetalBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    seqs: usize,
    /// rows per prefill chunk of the engine
    chunk: usize,
    /// the images of the next generation's prompt ([`MetalBackend::set_images`])
    images: Vec<(Arc<ImageSource>, usize)>,
}

/// The engine and its drafter, with the machine's setting for the sums (crate::device::choose::sums): the forced or the saved
/// one, else the default; a first start with trees measures, and opens the engine again if the other one is faster.
fn open(opts: &EngineOpts) -> Result<(Engine, Option<Mtp>, Option<Dfl>)> {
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

impl MetalBackend {
    /// The setting of the engine's sums: a conversation computed with another one is not continued.
    pub fn arithmetic(&self) -> &'static str {
        crate::device::choose::sums::sums().name()
    }

    /// Loads the engine on its own thread; returns once it is ready (or failed to load).
    /// With `opts.mtp > 0` the MTP head (mtp/mtp-int8.safetensors) is loaded too and every generation runs
    /// speculative decoding with `opts.mtp` drafts per cycle.
    pub fn spawn(opts: EngineOpts) -> Result<MetalBackend> {
        let (nseq, chunk) = (opts.seqs.max(1), opts.prefill_rows);
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<()>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("micrinf-engine".into())
            .spawn(move || {
                let r = open(&opts);
                match r {
                    Ok((e, m, d)) => {
                        // the model is loaded: lock what the wiring limit allows now (crate::device::mlock; the GPU buffers
                        // usually only once Metal has unwired them, retried by the worker while idle)
                        crate::device::mlock::lock_pending();
                        eprintln!("{}", crate::device::mlock::describe());
                        let _ = ready_tx.send(Ok(()));
                        worker(e, m, d, rx, cflag);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok(MetalBackend { tx: Some(tx), thread: Some(thread), cancel, seqs: nseq, chunk, images: Vec::new() })
    }

    /// The images of the next generation's prompt (`generate_with` / `start`), in order, each with the ordinal of the
    /// pad its run starts with (0, or more when the prompt continues a cached prefix cut inside the image): the
    /// prompt's `ids` hold one run of the image pad token for each, of `grid.pads()` tokens less that ordinal. The
    /// engine runs its vision tower on them and puts the rows at the pads' positions; the tower is loaded for that
    /// and freed after it.
    pub fn set_images(&mut self, images: Vec<(Arc<ImageSource>, usize)>) {
        self.images = images;
    }

    /// Cancel flag of the running (or next) generation: setting it makes [`MetalBackend::generate`] stop before its
    /// next decode step / verify cycle / prefill chunk and return `EndReason::Cancelled` (the flag is cleared then).
    /// Everything processed so far stays consumed (live = prompt prefix + generated tokens but the last, as after a
    /// normal end). A flag left set while no generation runs is cleared when the next one starts.
    pub fn cancel_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.cancel.clone()
    }

    fn send(&self, c: Cmd) -> Result<()> {
        self.tx.as_ref().unwrap().send(c).map_err(|_| Error("engine thread exited".into()))
    }

    fn simple(&self, f: impl FnOnce(Sender<Result<()>>) -> Cmd) -> Result<()> {
        let (tx, rx) = channel();
        self.send(f(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }

    /// Appends `ids` to live (after restoring snap if `from == Snap`), prefills, generates up to `max_new` tokens
    /// (only tokens `mask` allows, when given).
    pub fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        self.generate_with(from, ids, max_new, sampling, mask, Vec::new(), on_event)
    }

    /// As [`MetalBackend::generate`], also saving a light checkpoint (recurrent state only, see
    /// [`crate::run::Engine::snapshot_state`]) named `name` once the prefill has consumed `ids[..at]`, for each
    /// `(at, name)` of `checkpoints` with 0 < at < ids.len() (the prefill ends a chunk there). `End::checkpoints`
    /// lists the ones saved (a cancelled prefill saves only those it reached).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        if ids.is_empty() {
            return Err(Error("gen needs at least one id".into()));
        }
        let (tx, rx) = channel();
        let images = std::mem::take(&mut self.images);
        self.send(Cmd::Gen {
            from,
            ids: ids.to_vec(),
            max_new,
            sampling: sampling.clone(),
            mask,
            checkpoints,
            images,
            events: tx,
        })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::E(e) => on_event(e),
                Ev::Done(r) => return r,
                _ => return Err(Error("unexpected run result".into())),
            }
        }
    }
    pub fn save(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Save(n, tx))
    }
    pub fn load(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Load(n, tx))
    }
    /// Frees slot or checkpoint `name`.
    pub fn drop_slot(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Drop(n, tx))
    }
    /// Replaces live with light checkpoint `name` (its recurrent state) over the KV rows of `kv`.
    pub fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::LoadCheckpoint(n, kv, tx))
    }
    pub fn reset(&mut self) -> Result<()> {
        self.simple(Cmd::Reset)
    }
    /// Sequences of the engine (`EngineOpts::seqs`).
    pub fn seqs(&self) -> usize {
        self.seqs
    }
    /// Makes `seq` the selected sequence: save / load / drop / load_checkpoint / reset / start / reserve / release act
    /// on it.
    pub fn select(&mut self, seq: usize) -> Result<()> {
        self.simple(|tx| Cmd::Select(seq, tx))
    }
    /// Starts a generation on the selected sequence (as [`MetalBackend::generate_with`]); [`MetalBackend::run`] does
    /// the work.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
    ) -> Result<()> {
        let (ids, sampling) = (ids.to_vec(), sampling.clone());
        let images = std::mem::take(&mut self.images);
        self.simple(|reply| Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, images, reply })
    }
    /// Hint, before the calls that prepare a sequence for a generation (saving the old conversation, restoring a
    /// prefix, [`MetalBackend::start`]): it will prefill `ids`, after the tokens `before`, in chunks of `rows` rows
    /// (0: the engine's). The first chunk's rows are read from the SSD from now. Never changes an output.
    pub fn prefill_soon(&mut self, before: &[u32], ids: &[u32], rows: usize) {
        // (the n-gram context is the last few tokens; a chunk has at most the engine's rows)
        let before = before[before.len().saturating_sub(16)..].to_vec();
        let ids = ids[..ids.len().min(self.chunk)].to_vec();
        let _ = self.send(Cmd::PrefillSoon { before, ids, rows });
    }
    /// Runs work units of sequence `seq`'s generation (started with [`MetalBackend::start`]) within `quota`,
    /// reporting tokens and progress through `on_event`.
    pub fn run(&mut self, seq: usize, quota: Quota, on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        let (tx, rx) = channel();
        self.send(Cmd::Run { seq, quota, events: tx })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::E(e) => on_event(e),
                Ev::Run(r) => return r,
                _ => return Err(Error("unexpected generation end".into())),
            }
        }
    }
    /// One merged decode pass (track C2, run/merged.rs) over the generations of `seqs` (2..=4 sequences, each in
    /// its decode phase, not constrained): one row each, every sequence emits one token (greedy or sampled from its
    /// row's logits, as its own decode step would). Per sequence: `Yield` (continues), `Blocked` (no KV room: it was
    /// left out of the pass) or `Done`.
    pub fn run_merged(&mut self, seqs: &[usize], on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        let (tx, rx) = channel();
        self.send(Cmd::RunMerged { seqs: seqs.to_vec(), events: tx })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::Seq(q, e) => on_event(q, e),
                Ev::Merged(r) => return r,
                _ => return Err(Error("unexpected merged-pass event".into())),
            }
        }
    }

    /// Makes the selected sequence's KV region hold `tokens` rows; false: the pool has no room.
    pub fn reserve(&mut self, tokens: usize) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::Reserve(tokens, tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Frees the selected sequence's KV region (its state is reset; its snapshot is dropped).
    pub fn release(&mut self) -> Result<()> {
        self.simple(Cmd::Release)
    }
    /// Moves the selected (idle) sequence's KV rows to the SSD and frees its region, keeping its conversation; its
    /// next `reserve` brings them back (context/swap.rs). Ok(false): not done (the caller releases it instead).
    pub fn swap_out(&mut self) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::SwapOut(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Saves the selected sequence's conversation to `<path>.kv` / `.state` / `.mtp` (persistent prefix cache,
    /// context/swap.rs). Returns the bytes written (None: empty sequence).
    pub fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        let (tx, rx) = channel();
        self.send(Cmd::Persist(path.to_path_buf(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Loads a conversation saved by [`MetalBackend::persist`] into the selected sequence; its position, or None (no
    /// room, or saved by another engine configuration).
    pub fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        let (tx, rx) = channel();
        self.send(Cmd::LoadPersisted(path.to_path_buf(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// KV pool occupancy.
    pub fn pool(&self) -> Result<PoolInfo> {
        let (tx, rx) = channel();
        self.send(Cmd::Pool(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))
    }

    /// Changes the KV capacity (of the engine and the MTP cache) to `capacity` tokens without reloading, keeping live
    /// ([`Engine::resize`]); slots, checkpoints and snap holding more tokens than the new capacity are dropped.
    /// Refused below the live length; on an error the old capacity stays.
    pub fn resize(&mut self, capacity: usize) -> Result<Resized> {
        let (tx, rx) = channel();
        self.send(Cmd::Resize(capacity, tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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
        if o.mtp > crate::run::VERIFY_MAX_ROWS - 1 {
            return Err(Error(format!("mtp {}: at most {} drafts per cycle", o.mtp, crate::run::VERIFY_MAX_ROWS - 1)));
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
    /// drafts verified per cycle (0: chosen per cycle by crate::draft::dflash2::DraftLen) and the most a block has
    k: usize,
    max: usize,
    /// greedy generations: a tree of up to `tree` rows per cycle (0: chains; crate::draft::dflash2::tree)
    tree: usize,
    /// sampled generations: a tree of up to `tree_s` rows per cycle (0: adaptive chains) with `kids_s` candidate
    /// children per node
    tree_s: usize,
    kids_s: usize,
    /// measured costs of the tree passes, by the number of generations in them (1, 2, ..)
    tree_cost: Vec<crate::draft::dflash2::tree::TreeCost>,
}

impl Dfl {
    fn new(e: &mut Engine, o: &DraftOpts) -> Result<Dfl> {
        let t0 = Instant::now();
        let cfg = crate::draft::dflash2::DraftConfig::load(&o.dir)?;
        if cfg.vocab != e.cfg.vocab {
            return Err(Error(format!("DFlash2 draft vocabulary {} != the model's {}", cfg.vocab, e.cfg.vocab)));
        }
        e.set_verify_rows(cfg.block)?;
        e.set_capture(&cfg.capture_layers())?;
        e.enable_verify()?;
        let max_rows = crate::run::TREE_MAX_ROWS;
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
        let kids_s = env("MICRINF_TREE_KIDS_S").filter(|&k| k >= 1).unwrap_or(crate::draft::dflash2::tree::KIDS);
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
            tree_cost: vec![crate::draft::dflash2::tree::TreeCost::from_env(); e.seqs().max(1)],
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

/// Work one [`MetalBackend::run`] call may do on a sequence.
#[derive(Clone, Debug, Default)]
pub struct Quota {
    /// work units (prefill chunk, decode step, MTP cycle) before returning; 0: until the generation ends
    pub units: usize,
    /// rows per prefill chunk in this call (0: the engine's chunk, `EngineOpts::prefill_rows`)
    pub prefill_rows: usize,
    /// return at the next unit boundary once set (checked after every unit; not cleared)
    pub yield_flag: Option<Arc<AtomicBool>>,
    /// end the generation now (`EndReason::Cancelled`; the state stays consistent as after a cancel flag)
    pub cancel: bool,
}

/// What a [`MetalBackend::run`] call ended with.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOut {
    /// quota used up (or yield flag set): the generation continues with the next call
    Yield,
    /// the KV pool has no room for the next unit: the sequence needs `need` rows (free another sequence's region
    /// with [`MetalBackend::release`], or wait for one to end)
    Blocked { need: usize },
    /// the generation ended
    Done(End),
}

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
    vis: Vec<(usize, crate::vision::ImageRows)>,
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
    /// DFlash2 cycles: wall seconds of the cycles, and of the draft's stages in them (crate::draft::dflash2::draft::Prof)
    dfl_prof: (f64, crate::draft::dflash2::draft::Prof),
    /// DFlash2: the draft count of the next proposal (adaptive mode)
    dfl_len: crate::draft::dflash2::DraftLen,
    /// DFlash2 trees: the acceptance model and the positions of the next proposal
    tree_acc: crate::draft::dflash2::tree::AcceptModel,
    /// DFlash2 trees: the context for prompt-lookup chains (None until the first tree cycle, or off)
    lookup: Option<crate::draft::dflash2::propose::Lookup>,
    tree_depth: usize,
    tree_stats: crate::draft::dflash2::tree::TreeStats,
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
