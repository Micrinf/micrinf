//! micrinf-server's `Backend` contract on the in-process Metal engine.
//!
//! The engine lives on a dedicated thread (Metal objects never leave it); [`MetalBackend`] only sends commands, so it
//! is `Send` as the server's `Backend` trait requires. The types mirror `micrinf_server::backend` one to one, so the
//! server-side adapter is mechanical:
//!
//! ```ignore
//! struct Metal(micrinf_engine_metal::backend::MetalBackend);
//! impl Backend for Metal {
//!     fn generate(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling, on: &mut dyn FnMut(GenEvent)) -> Result<End> {
//!         let from = match from { From::Live => mb::From::Live, From::Snap => mb::From::Snap };
//!         let s = mb::Sampling { temperature: s.temperature, top_p: s.top_p, top_k: s.top_k,
//!                                presence_penalty: s.presence_penalty, script_penalty: s.script_penalty,
//!                                ban: s.ban.clone(), repeat: s.repeat, seed: s.seed };
//!         let e = self.0.generate(from, ids, max_new, &s, None, &mut |ev| on(match ev {
//!             mb::GenEvent::Token(t) => GenEvent::Token(t),
//!             mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
//!         }))?;
//!         Ok(End { reason: match e.reason { mb::EndReason::Eos => EndReason::Eos, mb::EndReason::Loop => EndReason::Loop,
//!                                           _ => EndReason::Length },
//!                  n_prompt: e.n_prompt, n_gen: e.n_gen, prefill_s: e.prefill_s, decode_s: e.decode_s, context: e.context })
//!     }
//!     fn save(&mut self, n: &str) -> Result<()> { Ok(self.0.save(n)?) }
//!     fn load(&mut self, n: &str) -> Result<()> { Ok(self.0.load(n)?) }
//!     fn drop_slot(&mut self, n: &str) -> Result<()> { Ok(self.0.drop_slot(n)?) }
//!     fn reset(&mut self) -> Result<()> { Ok(self.0.reset()?) }
//! }
//! ```
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub use crate::engine::repeat::Repeat;
pub use crate::engine::seq::{PoolInfo, Region};
use crate::engine::{EmbTable, Engine, EngineOpts, SharedHead, Snapshot};
use crate::gpu::{Error, Gpu, Result};
use crate::mtp::{self, HeadOpts, MtpCache, MtpDrafter, MtpHead, Policy, SpecStats};

mod long;
mod merged;
mod pick;
mod snap;
mod task;
mod units;
mod worker;

use long::*;
use merged::*;
use pick::*;
use snap::*;
use task::*;
use units::*;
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
    /// tokens the response may not contain (engine/penalty.rs; default: none)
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
/// per generated token (the masked lm_head: engine/penalty.rs). A generation with a mask runs plain decode steps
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
        reply: Sender<Result<()>>,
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

pub struct MetalBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    seqs: usize,
}

impl MetalBackend {
    /// Loads the engine on its own thread; returns once it is ready (or failed to load).
    /// With `opts.mtp > 0` the MTP head (mtp/mtp-int8.safetensors) is loaded too and every generation runs
    /// speculative decoding with `opts.mtp` drafts per cycle.
    pub fn spawn(opts: EngineOpts) -> Result<MetalBackend> {
        let nseq = opts.seqs.max(1);
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<()>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("micrinf-engine".into())
            .spawn(move || {
                let r = Engine::open(&opts, opts.mtp > 0).and_then(|mut e| {
                    let m = if opts.mtp > 0 { Some(Mtp::new(&mut e, &opts)?) } else { None };
                    Ok((e, m))
                });
                match r {
                    Ok((e, m)) => {
                        // the model is loaded: lock what the wiring limit allows now (crate::mlock; the GPU buffers
                        // usually only once Metal has unwired them, retried by the worker while idle)
                        crate::mlock::lock_pending();
                        eprintln!("{}", crate::mlock::describe());
                        let _ = ready_tx.send(Ok(()));
                        worker(e, m, rx, cflag);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok(MetalBackend { tx: Some(tx), thread: Some(thread), cancel, seqs: nseq })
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
    /// [`crate::engine::Engine::snapshot_state`]) named `name` once the prefill has consumed `ids[..at]`, for each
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
        self.send(Cmd::Gen {
            from,
            ids: ids.to_vec(),
            max_new,
            sampling: sampling.clone(),
            mask,
            checkpoints,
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
        self.simple(|reply| Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, reply })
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
    /// One merged decode pass (track C2, engine/multi.rs) over the generations of `seqs` (2..=4 sequences, each in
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
    /// next `reserve` brings them back (engine/swap.rs). Ok(false): not done (the caller releases it instead).
    pub fn swap_out(&mut self) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::SwapOut(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Saves the selected sequence's conversation to `<path>.kv` / `.state` / `.mtp` (persistent prefix cache,
    /// engine/swap.rs). Returns the bytes written (None: empty sequence).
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
        if o.mtp > crate::engine::VERIFY_MAX_ROWS - 1 {
            return Err(Error(format!(
                "mtp {}: at most {} drafts per cycle",
                o.mtp,
                crate::engine::VERIFY_MAX_ROWS - 1
            )));
        }
        e.enable_verify()?;
        let gpu = e.gpu.share();
        let hopts = HeadOpts { cap: e.capacity, max_rows: e.spec_chunk(), vocab_a: e.vocab_a, kv: e.kv };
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

/// MTP cache rows [0, offset) (K and V of both heads)
#[derive(Clone)]
struct MtpSnap {
    offset: usize,
    kv: Vec<crate::mlock::LockedBytes>,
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
    max_new: u32,
    s: Sampling,
    mask: Option<Box<dyn TokenMask>>,
    /// light checkpoints inside the prompt (position, name), sorted
    stops: Vec<(usize, String)>,
    rng: Rng,
    /// speculative decoding (MTP)
    mtp: bool,
    phase: Phase,
    end: End,
    t0: Instant,
    t1: Option<Instant>,
    st: SpecStats,
    /// the MTP drafter's chain row after this task's last cycle
    last_row: Option<usize>,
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
}

impl Seqs {
    fn new(n: usize) -> Seqs {
        Seqs {
            snaps: (0..n).map(|_| None).collect(),
            tasks: (0..n).map(|_| None).collect(),
            mtp_off: vec![0; n],
            last_mtp: None,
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
