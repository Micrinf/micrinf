// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! micrinf-server's `Backend` contract on the in-process CUDA engine: the engine lives on its own thread (the CUDA
//! context is bound there), [`CudaBackend`] sends commands. The types mirror micrinf-engine's `backend` module one to
//! one (same names), so the server adapter is the same for both engines. Sampling (temperature / top-k / top-p,
//! presence and script-switch penalty, banned tokens, the repetition guard, splitmix64) is the Metal backend's, copied;
//! live context resizing as `MetalBackend::resize`.
pub use crate::run::script::Foreign;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub use crate::run::repeat::Repeat;
use crate::run::{Engine, EngineOpts, Snapshot, Step, TOPK};
use crate::util::{Error, Result};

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
    /// subtracted from the logit of every token generated so far in this response (0 = off)
    pub presence_penalty: f32,
    /// subtracted from the logit of the Latin-initial tokens after Korean text (micrinf-engine engine/script.rs; 0 =
    /// off; needs `EngineOpts::token_bytes`)
    pub script_penalty: f32,
    /// subtracted from the logit of tokens that switch into another script (micrinf-engine engine/script.rs; default:
    /// off; needs `EngineOpts::token_bytes`)
    pub foreign: Foreign,
    /// tokens the response may not contain (ops/head.rs; default: none)
    pub ban: Ban,
    /// repetition guard: DRY penalty and loop stop (micrinf-engine engine/repeat.rs; default: off; needs
    /// `EngineOpts::token_bytes`)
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
    Cancelled,
    /// the response ended in a loop ([`Repeat::loop_stop`])
    Loop,
}

/// Result of [`CudaBackend::resize`].
#[derive(Debug, Clone, PartialEq)]
pub struct Resized {
    /// the new KV capacity (rounded up to a multiple of 2048)
    pub capacity: usize,
    /// live tokens kept
    pub kept: usize,
    /// slots dropped because they hold more tokens than the new capacity
    pub dropped: Vec<String>,
    /// seconds the resize took
    pub seconds: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct End {
    pub reason: EndReason,
    pub n_prompt: usize,
    pub n_gen: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub context: usize,
    /// light checkpoints saved during the prefill (`generate_with` / `start` checkpoints): name, host bytes
    pub checkpoints: Vec<(String, u64)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Token(u32),
    Progress(usize, usize),
    /// a light checkpoint was saved during the prefill (name, host bytes)
    Checkpoint(String, u64),
}

/// Constrained decoding (structured outputs), micrinf-engine's interface: the token ids allowed at each step. The
/// CUDA engine does not apply masks yet (the server's `CudaEngine` refuses them).
pub trait TokenMask: Send {
    /// The token ids allowed next, as a bitmap (bit t % 32 of word t / 32), or None: any token.
    fn allowed(&mut self) -> Option<&[u32]>;
    /// `token` was generated.
    fn push(&mut self, token: u32);
}

pub(crate) enum Cmd {
    Gen {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        checkpoints: Vec<(usize, String)>,
        events: Sender<Ev>,
    },
    Save(String, Sender<Result<()>>),
    Load(String, Sender<Result<()>>),
    Drop(String, Sender<Result<()>>),
    Reset(Sender<Result<()>>),
    Resize(usize, Sender<Result<Resized>>),
    LoadCheckpoint(String, KvSource, Sender<Result<()>>),
    Select(usize, Sender<Result<()>>),
    Start {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        checkpoints: Vec<(usize, String)>,
        reply: Sender<Result<()>>,
    },
    Run {
        seq: usize,
        quota: Quota,
        events: Sender<Ev>,
    },
    RunMerged {
        seqs: Vec<usize>,
        events: Sender<Ev>,
    },
    Reserve(usize, Sender<Result<bool>>),
    Release(Sender<Result<()>>),
    Pool(Sender<PoolInfo>),
    SwapOut(Sender<Result<bool>>),
    Persist(std::path::PathBuf, Vec<u32>, Sender<Result<Option<u64>>>),
    LoadPersisted(std::path::PathBuf, Sender<Result<Option<crate::context::swap::Persisted>>>),
}

pub(crate) enum Ev {
    E(GenEvent),
    Done(Result<End>),
    Run(Result<RunOut>),
    /// an event of sequence n (merged pass)
    Seq(usize, GenEvent),
    Merged(Result<Vec<RunOut>>),
}

/// Where [`CudaBackend::load_checkpoint`] takes the KV rows [0, pos) of a light checkpoint from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSource {
    /// they are still in the selected sequence's KV region
    Live,
    /// from saved slot `name` (its first pos tokens are the checkpoint's)
    Slot(String),
    /// from the snapshot of the last prompt
    Snap,
    /// from sequence `n`'s KV region (P2)
    Seq(usize),
}

/// Work one [`CudaBackend::run`] call may do on a sequence (micrinf-engine's `Quota`).
#[derive(Clone, Debug, Default)]
pub struct Quota {
    /// work units (prefill chunk, decode step, MTP cycle) before returning; 0: until the generation ends
    pub units: usize,
    /// rows per prefill chunk in this call (0: the engine's chunk)
    pub prefill_rows: usize,
    /// return at the next unit boundary once set (checked after every unit; not cleared)
    pub yield_flag: Option<Arc<AtomicBool>>,
    /// end the generation now (`EndReason::Cancelled`; the state stays consistent as after a cancel flag)
    pub cancel: bool,
}

/// What a [`CudaBackend::run`] call ended with.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOut {
    /// quota used up (or yield flag set): the generation continues with the next call
    Yield,
    /// the KV pool has no room for the next unit: the sequence needs `need` rows
    Blocked { need: usize },
    /// the generation ended
    Done(End),
}

pub use crate::context::seq::PoolInfo;

pub struct CudaBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    seqs: usize,
    /// merged decode passes are possible (several sequences, the Resident strategy)
    merged: bool,
    /// the Offload strategy (experts streamed from host memory)
    offload: bool,
}

impl CudaBackend {
    /// Loads the engine on its own thread; returns once it is ready (or failed to load). With `opts.seqs` > 1 the
    /// engine holds that many sequences (fewer when the memory does not hold them: [`CudaBackend::seqs`]). A Muse Glimmer
    /// folder runs on [`crate::muse`] (one sequence; `opts.dflash` loads its DFlash2 draft).
    pub fn spawn(opts: EngineOpts) -> Result<CudaBackend> {
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<(usize, bool, bool)>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        // the model of the folder: Muse Glimmer (its own engine, crate::muse) or Qwen4
        let muse = crate::muse::is_muse(&opts.model_dir);
        let thread = std::thread::Builder::new()
            .name("micrinf-cuda".into())
            .spawn(move || {
                if muse {
                    return crate::muse::worker::run(opts, rx, cflag, ready_tx);
                }
                match Engine::new(&opts).and_then(|mut e| e.seq_init(opts.seqs, opts.kv_pool).map(|_| e)) {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok((e.seqs(), merged_ok(&e), e.offload())));
                        worker(e, rx, cflag);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        let (seqs, merged, offload) = ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok(CudaBackend { tx: Some(tx), thread: Some(thread), cancel, seqs, merged, offload })
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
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

    fn ask<T>(&self, f: impl FnOnce(Sender<T>) -> Cmd) -> Result<T> {
        let (tx, rx) = channel();
        self.send(f(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))
    }

    /// Appends `ids` to live (after restoring snap if `from == Snap`), prefills, generates up to `max_new` tokens
    /// (on the selected sequence: start + run to the end).
    pub fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        self.generate_with(from, ids, max_new, sampling, Vec::new(), on_event)
    }

    /// As [`CudaBackend::generate`], also saving a light checkpoint (recurrent state only) named `name` once the
    /// prefill has consumed `ids[..at]`, for each `(at, name)` with 0 < at < ids.len().
    pub fn generate_with(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        checkpoints: Vec<(usize, String)>,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        if ids.is_empty() {
            return Err(Error("gen needs at least one id".into()));
        }
        let (tx, rx) = channel();
        self.send(Cmd::Gen { from, ids: ids.to_vec(), max_new, sampling: sampling.clone(), checkpoints, events: tx })?;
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
    /// Replaces the selected sequence's state with light checkpoint `name` over the KV rows of `kv`.
    pub fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::LoadCheckpoint(n, kv, tx))
    }
    pub fn reset(&mut self) -> Result<()> {
        self.simple(Cmd::Reset)
    }
    /// Changes the KV capacity (of the engine and the MTP cache) to `capacity` tokens without reloading, keeping live
    /// ([`Engine::resize`]); slots and snap holding more tokens than the new capacity are dropped. Refused below the
    /// live length (and, with several sequences, while another sequence holds a conversation); on an error the old
    /// capacity stays.
    pub fn resize(&mut self, capacity: usize) -> Result<Resized> {
        self.ask(|tx| Cmd::Resize(capacity, tx))?
    }
    /// Sequences of the engine.
    pub fn seqs(&self) -> usize {
        self.seqs
    }
    /// Merged decode passes ([`CudaBackend::run_merged`]) are possible.
    pub fn merged(&self) -> bool {
        self.merged
    }
    /// The engine runs the Offload strategy (Resident otherwise).
    pub fn offload(&self) -> bool {
        self.offload
    }
    /// Makes `seq` the selected sequence: save / load / drop / load_checkpoint / reset / start / reserve / release act
    /// on it.
    pub fn select(&mut self, seq: usize) -> Result<()> {
        self.simple(|tx| Cmd::Select(seq, tx))
    }
    /// Starts a generation on the selected sequence (as [`CudaBackend::generate_with`]); [`CudaBackend::run`] does
    /// the work.
    pub fn start(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        checkpoints: Vec<(usize, String)>,
    ) -> Result<()> {
        let (ids, sampling) = (ids.to_vec(), sampling.clone());
        self.simple(|reply| Cmd::Start { from, ids, max_new, sampling, checkpoints, reply })
    }
    /// Runs work units of sequence `seq`'s generation (started with [`CudaBackend::start`]) within `quota`.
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
    /// One merged decode pass over the generations of `seqs` (each decoding): one row each, every sequence emits one
    /// token (greedy or sampled from its row, as its own decode step would). Per sequence: `Yield`, `Blocked` (no KV
    /// room: left out of the pass) or `Done`.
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
        self.ask(|tx| Cmd::Reserve(tokens, tx))?
    }
    /// Frees the selected sequence's KV region (its state is reset; its snapshot is dropped).
    pub fn release(&mut self) -> Result<()> {
        self.simple(Cmd::Release)
    }
    /// KV pool occupancy.
    pub fn pool(&self) -> Result<PoolInfo> {
        self.ask(Cmd::Pool)
    }
    /// Moves the conversation's KV to a swap file, keeping its state ([`Engine::swap_out`]); the next generation
    /// brings it back. Ok(false): not done.
    pub fn swap_out(&mut self) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::SwapOut(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Saves the conversation (KV rows + state, and `tokens`, its token history, if not empty) to `path.kv` /
    /// `path.state` ([`Engine::persist`]): the bytes written, None when empty.
    pub fn persist(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<Option<u64>> {
        let (tx, rx) = channel();
        self.send(Cmd::Persist(path.to_path_buf(), tokens.to_vec(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Loads a conversation saved by [`CudaBackend::persist`] as the live state ([`Engine::load_persisted`]); None:
    /// another engine, model, KV format or layout.
    pub fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<crate::context::swap::Persisted>> {
        let (tx, rx) = channel();
        self.send(Cmd::LoadPersisted(path.to_path_buf(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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
    /// light checkpoints inside the prompt (position, name), sorted
    stops: Vec<(usize, String)>,
    rng: Rng,
    /// speculative decoding (MTP)
    mtp: bool,
    /// the MTP head missed the positions of merged passes: the next single-sequence unit starts its drafts again
    resync: bool,
    phase: Phase,
    end: End,
    t0: Instant,
    t1: Option<Instant>,
    st: crate::draft::mtp::SpecStats,
    /// saved checkpoints (name, host bytes)
    saved: Vec<(String, u64)>,
}

/// Per-sequence worker state besides the engine's.
struct Seqs {
    snaps: Vec<Option<Snapshot>>,
    tasks: Vec<Option<Task>>,
    /// sequence of the last MTP head pass (a chained draft continues the head's output rows only right after it)
    last_mtp: Option<usize>,
}

fn worker(mut e: Engine, rx: Receiver<Cmd>, cancel: Arc<AtomicBool>) {
    let mut slots: HashMap<String, Snapshot> = HashMap::new();
    // light checkpoints (recurrent state only)
    let mut cps: HashMap<String, Snapshot> = HashMap::new();
    let n = e.seqs();
    let mut sq = Seqs { snaps: (0..n).map(|_| None).collect(), tasks: (0..n).map(|_| None).collect(), last_mtp: None };
    let mut rng = Rng::new(0x5eed);
    // a panic (a bug, or a failed allocation reported as one) fails this command, not the engine thread
    fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
        })
    }
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, checkpoints, events } => {
                cancel.store(false, Ordering::SeqCst);
                let slot = e.selected();
                let r = guard(|| {
                    start_task(&mut e, &mut sq, &mut rng, from, ids, max_new, sampling, checkpoints)?;
                    let cancelled = || cancel.swap(false, Ordering::SeqCst);
                    match run_task(&mut e, &mut sq, &mut cps, slot, &Quota::default(), &events, &cancelled)? {
                        RunOut::Done(end) => Ok(end),
                        RunOut::Blocked { need } => {
                            sq.tasks[slot] = None;
                            Err(Error(format!("context full: the KV pool has no room for {need} tokens")))
                        }
                        RunOut::Yield => Err(Error("generation yielded without a quota".into())),
                    }
                });
                if r.is_err() {
                    sq.tasks[slot] = None;
                }
                let _ = events.send(Ev::Done(r));
            }
            Cmd::Start { from, ids, max_new, sampling, checkpoints, reply } => {
                let r = guard(|| start_task(&mut e, &mut sq, &mut rng, from, ids, max_new, sampling, checkpoints));
                let _ = reply.send(r);
            }
            Cmd::Run { seq, quota, events } => {
                let r = guard(|| run_task(&mut e, &mut sq, &mut cps, seq, &quota, &events, &|| false));
                if r.is_err() && seq < sq.tasks.len() {
                    sq.tasks[seq] = None;
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { seqs, events } => {
                let r = guard(|| merged_unit(&mut e, &mut sq, &seqs, &events));
                if r.is_err() {
                    for &q in &seqs {
                        if q < sq.tasks.len() {
                            sq.tasks[q] = None;
                        }
                    }
                }
                let _ = events.send(Ev::Merged(r));
            }
            Cmd::Select(seq, tx) => {
                let _ = tx.send(guard(|| e.select(seq)));
            }
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(guard(|| e.reserve(tokens)));
            }
            Cmd::Release(tx) => {
                let slot = e.selected();
                e.release();
                sq.snaps[slot] = None;
                sq.tasks[slot] = None;
                let _ = tx.send(Ok(()));
            }
            Cmd::Pool(tx) => {
                let _ = tx.send(e.pool());
            }
            Cmd::Save(n, tx) => {
                let r = guard(|| {
                    if e.swapped() && !e.reserve(e.pos + 1)? {
                        return Err(Error("KV pool full: the swapped-out conversation does not fit".into()));
                    }
                    e.snapshot()
                })
                .map(|s| {
                    slots.insert(n, s);
                });
                let _ = tx.send(r);
            }
            Cmd::Load(n, tx) => {
                let r = match slots.get(&n) {
                    Some(s) => guard(|| {
                        if !e.reserve(s.pos + 1)? {
                            return Err(Error("KV pool full: the slot does not fit".into()));
                        }
                        e.restore(s)
                    }),
                    None => Err(Error("no such slot".into())),
                };
                let _ = tx.send(r);
            }
            Cmd::Drop(n, tx) => {
                slots.remove(&n);
                cps.remove(&n);
                let _ = tx.send(Ok(()));
            }
            Cmd::LoadCheckpoint(n, kv, tx) => {
                let slot = e.selected();
                let r = match cps.get(&n) {
                    None => Err(Error(format!("no such checkpoint {n}"))),
                    Some(cp) => guard(|| {
                        // (another sequence's prefix in the paged pool: its pages are shared, none are needed up front;
                        // the next reservation maps the rows past it)
                        let shared = matches!(kv, KvSource::Seq(_)) && e.kv_seqs() > 1;
                        if !shared && !e.reserve(cp.pos + 1)? {
                            return Err(Error("KV pool full: the checkpoint does not fit".into()));
                        }
                        let src = match &kv {
                            KvSource::Live => crate::context::seq::KvSrc::Live,
                            KvSource::Slot(s) => crate::context::seq::KvSrc::Snap(
                                slots.get(s).ok_or_else(|| Error(format!("no such slot {s}")))?,
                            ),
                            KvSource::Snap => match sq.snaps[slot].as_ref() {
                                // a light snap's rows are the region's
                                Some(sn) if sn.is_light() => crate::context::seq::KvSrc::Live,
                                Some(sn) => crate::context::seq::KvSrc::Snap(sn),
                                None => return Err(Error("no snapshot".into())),
                            },
                            KvSource::Seq(j) => crate::context::seq::KvSrc::Seq(*j),
                        };
                        e.restore_state(cp, src)
                    }),
                };
                let _ = tx.send(r);
            }
            Cmd::Reset(tx) => {
                let slot = e.selected();
                e.reset();
                sq.snaps[slot] = None;
                let _ = tx.send(Ok(()));
            }
            Cmd::SwapOut(tx) => {
                let r = guard(|| {
                    let t = Instant::now();
                    let ok = e.swap_out()?;
                    if ok {
                        eprintln!(
                            "sequence {}: KV swapped out ({:.0} MB on the disk in total) in {:.0} ms",
                            e.selected(),
                            e.swapped_bytes() as f64 / 1e6,
                            t.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Ok(ok)
                });
                let _ = tx.send(r);
            }
            Cmd::Persist(path, tokens, tx) => {
                let _ = tx.send(guard(|| e.persist(&path, &tokens)));
            }
            Cmd::LoadPersisted(path, tx) => {
                let slot = e.selected();
                sq.snaps[slot] = None;
                sq.tasks[slot] = None;
                let r = guard(|| {
                    let Some(p) = e.load_persisted(&path)? else { return Ok(None) };
                    // its rows in the pool budget (at start every sequence is empty)
                    if !e.reserve_region(p.pos + 1)? {
                        e.release();
                        return Ok(None);
                    }
                    Ok(Some(p))
                });
                let _ = tx.send(r);
            }
            Cmd::Resize(cap, tx) => {
                let t0 = Instant::now();
                // (the live rows move to the new buffers: a swapped-out conversation comes back first)
                let r = guard(|| {
                    if e.swapped() && !e.reserve(e.pos + 1)? {
                        return Err(Error("resize: no room to bring the swapped-out conversation back".into()));
                    }
                    e.resize(cap)
                })
                .map(|capacity| {
                    let mut dropped: Vec<String> =
                        slots.iter().filter(|s| s.1.pos > capacity).map(|s| s.0.clone()).collect();
                    dropped.extend(cps.iter().filter(|c| c.1.pos > capacity).map(|c| c.0.clone()));
                    for n in &dropped {
                        slots.remove(n);
                        cps.remove(n);
                    }
                    for s in sq.snaps.iter_mut() {
                        if s.as_ref().is_some_and(|s| s.pos > capacity) {
                            *s = None;
                        }
                    }
                    dropped.sort();
                    Resized { capacity, kept: e.pos, dropped, seconds: t0.elapsed().as_secs_f64() }
                });
                if let Ok(r) = &r {
                    eprintln!(
                        "context resized to {} tokens in {:.2} s, {} live tokens kept{}",
                        r.capacity,
                        r.seconds,
                        r.kept,
                        if r.dropped.is_empty() { String::new() } else { format!(", dropped {:?}", r.dropped) }
                    );
                }
                let _ = tx.send(r);
            }
        }
    }
}

/// The snap of the selected sequence after its prompt: with several sequences only the recurrent state (the prompt's
/// KV rows stay in the sequence's region until its next generation writes past them; the server's per-sequence
/// caches never ask for snap's rows elsewhere), else a full copy as before.
fn take_snap(e: &mut Engine) -> Result<Snapshot> {
    if e.seqs() > 1 {
        e.snapshot_state()
    } else {
        e.snapshot()
    }
}

/// Rows a decode unit may append before its commit (verify rows) plus a margin.
const UNIT_MARGIN: usize = crate::run::RM + 4;

/// Starts a generation on the selected sequence (after restoring its snap if `from == Snap`).
#[allow(clippy::too_many_arguments)]
fn start_task(
    e: &mut Engine,
    sq: &mut Seqs,
    rng: &mut Rng,
    from: From,
    ids: Vec<u32>,
    max_new: u32,
    s: Sampling,
    checkpoints: Vec<(usize, String)>,
) -> Result<()> {
    if max_new == 0 {
        return Err(Error("max_new must be > 0".into()));
    }
    if ids.is_empty() {
        return Err(Error("gen needs at least one id".into()));
    }
    let slot = e.selected();
    sq.tasks[slot] = None;
    // a swapped-out conversation continues (live, or a light snap over its rows): its rows come back first
    let replaced = from == From::Snap && sq.snaps[slot].as_ref().is_none_or(|s| !s.is_light());
    if e.swapped() && !replaced && !e.reserve(e.pos + 1)? {
        return Err(Error("KV pool full: the swapped-out conversation does not fit".into()));
    }
    if from == From::Snap {
        match sq.snaps[slot].as_ref() {
            Some(sn) => {
                if !e.reserve(sn.pos + 1)? {
                    return Err(Error("KV pool full: the snapshot does not fit".into()));
                }
                e.restore(sn)?;
            }
            None => e.reset(),
        }
    }
    if e.pos + ids.len() + max_new as usize > e.capacity {
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, e.capacity)));
    }
    let trng = match s.seed {
        Some(seed) => Rng::new(seed),
        None => Rng::new(rng.next()),
    };
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized). Verify row
    // m of a speculative cycle sees the drafts d1..dm in both (run/verify.rs), so MTP sampling stays exact.
    e.penalty_reset(s.presence_penalty, s.script_penalty);
    e.foreign_set(s.foreign);
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, false));
    let mut stops: Vec<(usize, String)> = checkpoints.into_iter().filter(|c| c.0 > 0 && c.0 < ids.len()).collect();
    stops.sort();
    stops.dedup_by_key(|c| c.0);
    let n = ids.len();
    sq.tasks[slot] = Some(Task {
        ids,
        done: 0,
        max_new,
        s,
        stops,
        rng: trng,
        mtp: e.mtp.is_some() && e.kmax > 0,
        resync: false,
        phase: Phase::Prefill,
        end: End {
            reason: EndReason::Length,
            n_prompt: n,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            checkpoints: Vec::new(),
        },
        t0: Instant::now(),
        t1: None,
        st: crate::draft::mtp::SpecStats::default(),
        saved: Vec::new(),
    });
    Ok(())
}

enum Unit {
    More,
    Blocked(usize),
    Done,
}

/// Runs work units of sequence `slot`'s generation until it ends, `quota` is used up or `cancel()` (polled before
/// every unit) is true.
fn run_task(
    e: &mut Engine,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    slot: usize,
    quota: &Quota,
    ev: &Sender<Ev>,
    cancel: &dyn Fn() -> bool,
) -> Result<RunOut> {
    e.select(slot)?;
    let mut task = sq
        .tasks
        .get_mut(slot)
        .and_then(|t| t.take())
        .ok_or_else(|| Error(format!("no generation on sequence {slot}")))?;
    let mut units = 0;
    // the cancel flag of `generate` is consumed when read: remembered here
    let cancelled = std::cell::Cell::new(false);
    let stop = || {
        if !cancelled.get() && cancel() {
            cancelled.set(true);
        }
        quota.cancel || cancelled.get()
    };
    let interrupt = || stop() || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));
    // alone (no unit limit, default chunks): the prefill runs over the whole prompt (up to the next checkpoint) in one
    // call, as the single-stream path did
    let whole = quota.units == 0 && quota.prefill_rows == 0;
    let r = (|| -> Result<RunOut> {
        loop {
            if stop() {
                task.end.reason = EndReason::Cancelled;
                return Ok(RunOut::Done(finish_task(e, &mut task)));
            }
            let u = match task.phase {
                Phase::Prefill => {
                    let w: Option<&dyn Fn() -> bool> = if whole { Some(&interrupt) } else { None };
                    prefill_unit(e, sq, cps, &mut task, quota.prefill_rows, w, ev)?
                }
                Phase::Decode { .. } => decode_unit(e, sq, &mut task, ev)?,
            };
            match u {
                Unit::Done => return Ok(RunOut::Done(finish_task(e, &mut task))),
                Unit::Blocked(need) => return Ok(RunOut::Blocked { need }),
                Unit::More => {}
            }
            units += 1;
            if (quota.units > 0 && units >= quota.units)
                || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return Ok(RunOut::Yield);
            }
        }
    })();
    if let Ok(RunOut::Yield) | Ok(RunOut::Blocked { .. }) = &r {
        sq.tasks[slot] = Some(task);
    }
    r
}

fn finish_task(e: &mut Engine, t: &mut Task) -> End {
    let eos = [e.cfg.eos as u32, 248046];
    let mut end = t.end.clone();
    match t.phase {
        Phase::Prefill => end.prefill_s = t.t0.elapsed().as_secs_f64(),
        Phase::Decode { cur, .. } => {
            if end.reason == EndReason::Length && eos.contains(&cur) {
                end.reason = EndReason::Eos;
            }
            end.decode_s = t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64());
        }
    }
    end.context = e.pos;
    end.checkpoints = t.saved.clone();
    end
}

/// The token of a sampled row (`row` None: the last single-sequence pass) or the greedy one.
fn pick(e: &Engine, s: &Sampling, rng: &mut Rng, greedy: u32, row: Option<usize>) -> Result<u32> {
    if s.temperature <= 0.0 {
        return Ok(greedy);
    }
    let i = if (1..=TOPK as u32).contains(&s.top_k) {
        let c = match row {
            Some(r) => e.candidates_row(r)?,
            None => e.candidates()?,
        };
        sample_cands(&c, s, rng)
    } else {
        let l = match row {
            Some(r) => e.logits_row(r)?,
            None => e.logits(),
        };
        sample(&l, s, rng)
    };
    Ok(e.vocab_map[i] as u32)
}

/// Saves the light checkpoint whose position is `at`, if any.
fn save_cp(
    e: &mut Engine,
    t: &mut Task,
    cps: &mut HashMap<String, Snapshot>,
    at: usize,
    ev: &Sender<Ev>,
) -> Result<()> {
    if let Some((_, name)) = t.stops.iter().find(|c| c.0 == at) {
        let cp = e.snapshot_state()?;
        let b = cp.bytes();
        cps.insert(name.clone(), cp);
        t.saved.push((name.clone(), b));
        let _ = ev.send(Ev::E(GenEvent::Checkpoint(name.clone(), b)));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prefill_unit(
    e: &mut Engine,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    t: &mut Task,
    rows: usize,
    whole: Option<&dyn Fn() -> bool>,
    ev: &Sender<Ev>,
) -> Result<Unit> {
    let n = t.ids.len();
    let s0 = t.done;
    // (Offload: at least the largest chunk without a limit, a floor with one: Engine::prefill_unit_rows)
    let rows = e.prefill_unit_rows(rows);
    let mut s1 = if whole.is_some() { n } else { (s0 + rows).min(n) };
    if let Some(&(p, _)) = t.stops.iter().find(|c| c.0 > s0 && c.0 < s1) {
        s1 = p;
    }
    if !e.reserve(e.pos + (s1 - s0) + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + (s1 - s0) + UNIT_MARGIN));
    }
    let slot = e.selected();
    let last = s1 == n;
    let (st, k) = match whole {
        Some(stop) => {
            let mut progress = |d: usize, _: usize| {
                if s0 + d < n {
                    let _ = ev.send(Ev::E(GenEvent::Progress(s0 + d, n)));
                }
            };
            e.prefill_cancellable(&t.ids[s0..s1], &mut progress, stop)?
        }
        None => e.prefill_cancellable(&t.ids[s0..s1], &mut |_, _| {}, &|| false)?,
    };
    if t.mtp {
        sq.last_mtp = Some(slot);
    }
    if k < s1 - s0 {
        // interrupted between chunks: the state holds the consumed prefix
        t.done = s0 + k;
        return Ok(Unit::More);
    }
    t.done = s1;
    if !last {
        save_cp(e, t, cps, s1, ev)?;
        if whole.is_none() {
            let _ = ev.send(Ev::E(GenEvent::Progress(s1, n)));
        }
        return Ok(Unit::More);
    }
    let st = st.ok_or_else(|| Error("prefill returned no step".into()))?;
    t.end.prefill_s = t.t0.elapsed().as_secs_f64();
    let tok = pick(e, &t.s, &mut t.rng, st.token, None)?;
    e.penalty_add(tok);
    t.end.n_gen = 1;
    // the first token goes out before the snapshot copy (it does not change the engine state)
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    // the old snapshot is freed first: never two host copies of the prefix at once
    sq.snaps[slot] = None;
    sq.snaps[slot] = Some(take_snap(e)?);
    t.t1 = Some(Instant::now());
    let eos = [e.cfg.eos as u32, 248046];
    // speculative decoding with the MTP head: the first draft
    let dlast = if t.mtp && !eos.contains(&tok) { e.mtp_resolve(tok)?.map(|s| s.token) } else { None };
    t.phase = Phase::Decode { cur: tok, dlast };
    if eos.contains(&tok) || t.max_new <= 1 {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

fn decode_unit(e: &mut Engine, sq: &mut Seqs, t: &mut Task, ev: &Sender<Ev>) -> Result<Unit> {
    let Phase::Decode { cur: tok, dlast } = t.phase else { unreachable!() };
    if !e.reserve(e.pos + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + UNIT_MARGIN));
    }
    let slot = e.selected();
    let eos = [e.cfg.eos as u32, 248046];
    let s = t.s.clone();
    let kmax = if t.mtp { e.kmax } else { 0 };
    if let Some(d) = dlast.filter(|_| t.mtp && e.pos + kmax < e.capacity) {
        // a chained draft continues the head's output rows of this sequence's last pass: only right after it
        let k = if sq.last_mtp == Some(slot) { kmax } else { 1 };
        let rng = &mut t.rng;
        let mut policy = |e: &Engine, row: usize, st: Step, draft: Option<u32>| row_pick(e, &s, rng, row, st, draft);
        let n_left = t.max_new as usize - t.end.n_gen;
        let (em, nd, looped) = crate::draft::mtp::cycle(e, tok, d, k, n_left, &eos, &mut policy, &mut t.st)?;
        sq.last_mtp = Some(slot);
        for &x in &em {
            t.end.n_gen += 1;
            let _ = ev.send(Ev::E(GenEvent::Token(x)));
        }
        let tok = *em.last().unwrap();
        t.phase = Phase::Decode { cur: tok, dlast: Some(nd) };
        // a loop found inside the cycle's tokens ends the generation after all of them (the engine state holds them:
        // live = ids + generated[..-1] stays true)
        if looped && !eos.contains(&tok) {
            t.end.reason = EndReason::Loop;
            return Ok(Unit::Done);
        }
        if t.end.n_gen >= t.max_new as usize || eos.contains(&tok) {
            return Ok(Unit::Done);
        }
        return Ok(Unit::More);
    }
    // after merged passes (no MTP rows for their positions): a step that keeps the MTP rows in step, then the draft of
    // the next cycle
    let resync = t.mtp && t.resync && e.pos + kmax + 2 <= e.capacity;
    let st = if resync { e.step_mtp(tok)? } else { e.step(tok)? };
    let tok = pick(e, &t.s, &mut t.rng, st.token, None)?;
    e.penalty_add(tok);
    t.end.n_gen += 1;
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    let mut dlast = None;
    if resync {
        t.resync = false;
        sq.last_mtp = Some(slot);
        if !eos.contains(&tok) {
            dlast = e.mtp_resolve(tok)?.map(|s| s.token);
        }
    }
    t.phase = Phase::Decode { cur: tok, dlast };
    if !eos.contains(&tok) && loop_found(e) {
        t.end.reason = EndReason::Loop;
        return Ok(Unit::Done);
    }
    if eos.contains(&tok) || t.end.n_gen >= t.max_new as usize {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

/// The speculative policy of one verify row (`row` of the last pass): greedy, or speculative sampling with the
/// generation's sampling and RNG. None accepts `draft`; Some(t) emits t.
fn row_pick(e: &Engine, s: &Sampling, rng: &mut Rng, row: usize, st: Step, draft: Option<u32>) -> Result<Option<u32>> {
    if s.temperature <= 0.0 {
        return crate::draft::mtp::greedy(e, row, st, draft);
    }
    let (cand, p) = if (1..=TOPK as u32).contains(&s.top_k) {
        let c = e.candidates_row(row)?;
        let logits: Vec<f32> = c.iter().map(|x| x.0).collect();
        let (cc, p) = dist(&logits, s);
        (cc.iter().map(|&(l, j)| (l, c[j].1)).collect::<Vec<_>>(), p)
    } else {
        dist(&e.logits_row(row)?, s)
    };
    // a draft outside vocabulary A has probability 0: always rejected
    let di = draft.and_then(|t| e.vocab_index(t));
    let (u1, u2) = (rng.f64(), rng.f64());
    Ok(match crate::draft::mtp::spec_pick(&cand, &p, di, u1, u2) {
        None if draft.is_some() && di.is_some() => None,
        None => Some(e.vocab_map[cand[0].1] as u32),
        Some(i) => Some(e.vocab_map[i] as u32),
    })
}

/// Row budget of a merged pass for MTP drafts (`MICRINF_MERGED_DRAFT_ROWS`): every MTP stream of a pass verifies its
/// draft when each stream can have 2 rows within it. Default 2 = no drafts in merged passes (a pass has 2 or more
/// streams; on Thor a draft row costs about what a stream row does and yields less: drafts made 2 streams 92 tok/s
/// against 97 without); MTP stays on for a sequence decoding alone. 4 = drafts with 2 streams (the Mac's default).
fn merged_draft_rows() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("MICRINF_MERGED_DRAFT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).min(crate::run::BM)
    })
}

/// Whether merged passes are possible on this engine (several sequences, the Resident strategy).
pub fn merged_ok(e: &Engine) -> bool {
    e.seqs() > 1 && !e.offload()
}

/// One merged decode pass over the generations of `seqs` (see [`CudaBackend::run_merged`]): one row per sequence, no
/// MTP drafts; each sequence's token is picked from its row as its own decode step would (greedy, or sampled with its
/// penalties and its RNG).
fn merged_unit(e: &mut Engine, sq: &mut Seqs, seqs: &[usize], ev: &Sender<Ev>) -> Result<Vec<RunOut>> {
    let t_in = Instant::now();
    let n = seqs.len();
    let mut out: Vec<Option<RunOut>> = vec![None; n];
    let mut slots = Vec::new();
    let mut gi = Vec::new();
    let mut toks = Vec::new();
    for (g, &q) in seqs.iter().enumerate() {
        let t =
            sq.tasks.get(q).and_then(|t| t.as_ref()).ok_or_else(|| Error(format!("no generation on sequence {q}")))?;
        let Phase::Decode { cur, .. } = t.phase else {
            return Err(Error(format!("sequence {q} is not decoding")));
        };
        e.select(q)?;
        let need = e.pos + UNIT_MARGIN;
        if !e.reserve(need)? {
            out[g] = Some(RunOut::Blocked { need });
            continue;
        }
        slots.push(q);
        gi.push(g);
        toks.push(cur);
    }
    if slots.is_empty() {
        return Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect());
    }
    let drafts = e.mtp.is_some()
        && 2 * slots.len() <= merged_draft_rows()
        && slots.iter().any(|&q| sq.tasks[q].as_ref().is_some_and(|t| t.mtp));
    if drafts {
        return merged_unit_drafts(e, sq, &slots, &gi, out, ev);
    }
    let t_sel = t_in.elapsed().as_secs_f64();
    let steps = e.multi_step(&slots, &toks)?;
    let t_pass = t_in.elapsed().as_secs_f64();
    let eos = [e.cfg.eos as u32, 248046];
    // every row's token first (the rows' logits stay until the next pass)
    let mut picked = Vec::with_capacity(slots.len());
    for (r, &q) in slots.iter().enumerate() {
        let t = sq.tasks[q].as_mut().unwrap();
        picked.push(pick(e, &t.s, &mut t.rng, steps[r].token, Some(r))?);
    }
    sq.last_mtp = None;
    for (j, &q) in slots.iter().enumerate() {
        e.select(q)?;
        let tok = picked[j];
        e.penalty_add(tok);
        let _ = ev.send(Ev::Seq(q, GenEvent::Token(tok)));
        let looped = !eos.contains(&tok) && loop_found(e);
        let t = sq.tasks[q].as_mut().unwrap();
        t.end.n_gen += 1;
        t.phase = Phase::Decode { cur: tok, dlast: None };
        t.resync = t.mtp;
        if looped {
            t.end.reason = EndReason::Loop;
        }
        let done = looped || eos.contains(&tok) || t.end.n_gen >= t.max_new as usize;
        out[gi[j]] = Some(if done {
            let mut t = sq.tasks[q].take().unwrap();
            RunOut::Done(finish_task(e, &mut t))
        } else {
            RunOut::Yield
        });
    }
    unit_prof(slots.len(), [t_sel, t_pass - t_sel, steps[0].gpu_s, t_in.elapsed().as_secs_f64() - t_pass]);
    Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect())
}

/// Profile of merged work units per row count (`MICRINF_MERGED_PROF=1`): every 64 units a log line with the mean times
/// (ms) of select + reserve, the pass (its GPU part), token picks + penalties + events, and the gap since the previous
/// unit (the caller's time between units).
fn unit_prof(rows: usize, t: [f64; 4]) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("MICRINF_MERGED_PROF").is_ok_and(|v| v != "0")) {
        return;
    }
    type Acc = (Option<Instant>, HashMap<usize, (usize, [f64; 5])>);
    static P: Mutex<Option<Acc>> = Mutex::new(None);
    let mut g = P.lock().unwrap();
    let (last, m) = g.get_or_insert_with(|| (None, HashMap::new()));
    let now = Instant::now();
    let unit: f64 = t[0] + t[1] + t[3];
    let gap = last.map_or(0.0, |l| (now - l).as_secs_f64() - unit).max(0.0);
    *last = Some(now);
    let x = m.entry(rows).or_insert((0, [0.0; 5]));
    x.0 += 1;
    for (a, b) in x.1.iter_mut().zip([t[0], t[1], t[2], t[3], gap]) {
        *a += b;
    }
    if x.0 == 64 {
        let ms: Vec<String> = x.1.iter().map(|v| format!("{:.2}", 1e3 * v / 64.0)).collect();
        eprintln!(
            "merged units: {rows} rows x64: ms select {} pass {} (gpu {}) post {} gap {}",
            ms[0], ms[1], ms[2], ms[3], ms[4]
        );
        *x = (0, [0.0; 5]);
    }
}

/// [`merged_unit`] with MTP drafts (the row budget holds 2 rows per stream): one k = 1 cycle of every stream in one
/// merged pass ([`Engine::merged_cycle`]: each MTP stream verifies its token + its draft as its own cycle would,
/// with its policy and RNG draws: the same tokens), and each MTP stream's head yields its next draft.
fn merged_unit_drafts(
    e: &mut Engine,
    sq: &mut Seqs,
    slots: &[usize],
    gi: &[usize],
    mut out: Vec<Option<RunOut>>,
    ev: &Sender<Ev>,
) -> Result<Vec<RunOut>> {
    use crate::run::merged::MStream;
    let eos = [e.cfg.eos as u32, 248046];
    let streams: Vec<MStream> = slots
        .iter()
        .map(|&q| {
            let t = sq.tasks[q].as_ref().unwrap();
            let Phase::Decode { cur, dlast } = t.phase else { unreachable!() };
            MStream { seq: q, cur, draft: dlast, mtp: t.mtp, max_emit: t.max_new as usize - t.end.n_gen }
        })
        .collect();
    let tasks = &mut sq.tasks;
    let mut policy = |e: &Engine, j: usize, row: usize, st: Step, d: Option<u32>| {
        let t = tasks[slots[j]].as_mut().unwrap();
        row_pick(e, &t.s, &mut t.rng, row, st, d)
    };
    let res = e.merged_cycle(&streams, &eos, &mut policy)?;
    sq.last_mtp = None;
    for (j, (&q, o)) in slots.iter().zip(res).enumerate() {
        for &x in &o.emitted {
            let _ = ev.send(Ev::Seq(q, GenEvent::Token(x)));
        }
        let t = sq.tasks[q].as_mut().unwrap();
        t.end.n_gen += o.emitted.len();
        if o.drafted > 0 {
            t.st.cycles += 1;
            t.st.drafted += o.drafted;
            t.st.accepted += o.accepted;
            if t.st.hist.len() <= o.drafted {
                t.st.hist.resize(o.drafted + 1, 0);
            }
            t.st.hist[o.accepted] += 1;
        }
        let tok = *o.emitted.last().unwrap();
        t.phase = Phase::Decode { cur: tok, dlast: o.draft };
        // (the head got this pass's positions)
        if t.mtp {
            t.resync = false;
        }
        let looped = o.looped && !eos.contains(&tok);
        if looped {
            t.end.reason = EndReason::Loop;
        }
        let done = looped || eos.contains(&tok) || t.end.n_gen >= t.max_new as usize;
        out[gi[j]] = Some(if done {
            e.select(q)?;
            let mut t = sq.tasks[q].take().unwrap();
            RunOut::Done(finish_task(e, &mut t))
        } else {
            RunOut::Yield
        });
    }
    Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect())
}

/// The repetition guard of a generation: none in a constrained one (JSON repeats its keys, and an array such as
/// `[true, true, ...]` is a pattern repeated on purpose: a loop stop would cut it into invalid JSON). The CUDA engine
/// has no constrained decoding yet (the server refuses it), so `masked` is always false here.
fn repeat_of(r: Repeat, masked: bool) -> Repeat {
    if masked {
        Repeat { multiplier: 0.0, loop_stop: 0, ..r }
    } else {
        r
    }
}

/// The loop stop (micrinf-engine engine/repeat.rs) after an emitted token: logs the pattern's length.
pub(crate) fn loop_found(e: &Engine) -> bool {
    let Some(d) = e.looped() else { return false };
    eprintln!("loop stop: the response ends in a {d}");
    true
}

/// The sampling distribution over vocabulary-A logits (temperature, top-k, top-p): candidates (scaled logit, index)
/// and their probabilities (sum 1).
pub fn dist(logits: &[f32], s: &Sampling) -> (Vec<(f32, usize)>, Vec<f64>) {
    let t = s.temperature.max(1e-6);
    let mut cand: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &l)| (l / t, i)).collect();
    let k = if s.top_k > 0 { (s.top_k as usize).min(cand.len()) } else { cand.len() };
    if k < cand.len() || s.top_p < 1.0 {
        let kk = if s.top_p < 1.0 { cand.len().min(k.max(1)) } else { k };
        cand.select_nth_unstable_by(kk - 1, |a, b| b.0.total_cmp(&a.0));
        cand.truncate(kk);
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    let m = cand.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f64> = cand.iter().map(|c| ((c.0 - m) as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= z);
    if s.top_p < 1.0 {
        let mut acc = 0.0;
        let mut n = 0;
        for &x in &p {
            if n > 0 && acc >= s.top_p as f64 {
                break;
            }
            acc += x;
            n += 1;
        }
        p.truncate(n);
        cand.truncate(n);
        let z: f64 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= z);
    }
    (cand, p)
}

/// sampling over (logit, index) candidates that contain the top-k (k <= 64): same distribution as `sample`
fn sample_cands(cand: &[(f32, usize)], s: &Sampling, rng: &mut Rng) -> usize {
    let logits: Vec<f32> = cand.iter().map(|c| c.0).collect();
    let (c, p) = dist(&logits, s);
    let mut u = rng.f64();
    for (j, &x) in p.iter().enumerate() {
        if u < x {
            return cand[c[j].1].1;
        }
        u -= x;
    }
    // rounding: the last candidate of probability > 0 (banned ones have 0)
    cand[c[p.iter().rposition(|&x| x > 0.0).unwrap_or(0)].1].1
}

fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> usize {
    let (cand, p) = dist(logits, s);
    let mut u = rng.f64();
    for (j, &x) in p.iter().enumerate() {
        if u < x {
            return cand[j].1;
        }
        u -= x;
    }
    // rounding: the last candidate of probability > 0 (banned ones have 0)
    cand[p.iter().rposition(|&x| x > 0.0).unwrap_or(0)].1
}

/// splitmix64
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
