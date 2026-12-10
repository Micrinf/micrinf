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

fn snapshot(e: &Engine, m: &Option<Mtp>) -> Snap {
    Snap { e: e.snapshot(), mtp: m.as_ref().map(|m| snap_cache(&m.cache)) }
}

/// The snap of the selected sequence after its prompt: with several sequences only the recurrent state and the MTP
/// row count (the prompt's KV rows stay in the sequence's region until its next generation writes past them; the
/// server's per-sequence caches never ask for snap's rows elsewhere), else a full copy as in v0.1. Four full copies
/// of long prompts would hold GBs of host memory.
fn take_snap(e: &Engine, m: &Option<Mtp>) -> Snap {
    if e.seqs() > 1 || e.long().is_some() {
        Snap { e: e.snapshot_state(), mtp: m.as_ref().map(|m| MtpSnap { offset: m.cache.offset, kv: Vec::new() }) }
    } else {
        snapshot(e, m)
    }
}

fn restore(e: &mut Engine, m: &mut Option<Mtp>, s: &Snap) {
    if s.e.is_light() {
        // a light snap: the rows are still in the region
        if let Err(err) = e.restore_state(&s.e, None) {
            panic!("restoring the snap: {err}");
        }
        if let Some(m) = m.as_mut() {
            let o = s.mtp.as_ref().map_or(0, |ms| ms.offset);
            m.cache.offset = m.cache.offset.min(o).min(s.e.pos);
        }
        return;
    }
    e.restore(&s.e);
    if let Some(m) = m.as_mut() {
        let c = &mut m.cache;
        match &s.mtp {
            Some(ms) => {
                let mut it = ms.kv.iter();
                let row = c.kv.row_bytes();
                let pt = c.pages();
                for b in [&c.kc, &c.vc] {
                    for h in 0..MTP_NKV {
                        let v = it.next().unwrap();
                        crate::engine::seq::scatter_rows(b, h, c.cap, row, &pt, crate::kv::page_tokens(), 0, v);
                    }
                }
                c.offset = ms.offset;
            }
            // a snapshot taken without MTP: no draft rows (drafts are poor until the cache refills; output unaffected)
            None => c.offset = 0,
        }
    }
}

/// Light checkpoint `cp` over the KV rows of `src` (None: the rows are in the KV buffers already). The MTP cache keeps
/// (or gets from `src`) its rows below the checkpoint's position.
fn restore_checkpoint(e: &mut Engine, m: &mut Option<Mtp>, cp: &Snapshot, src: Option<&Snap>) -> Result<()> {
    e.restore_state(cp, src.map(|s| &s.e))?;
    let pos = cp.pos;
    if let Some(m) = m.as_mut() {
        let c = &mut m.cache;
        match src {
            None => c.offset = c.offset.min(pos),
            Some(Snap { mtp: Some(ms), .. }) => {
                let n = ms.offset.min(pos);
                let row = c.kv.row_bytes();
                let mut it = ms.kv.iter();
                let pt = c.pages();
                for b in [&c.kc, &c.vc] {
                    for h in 0..MTP_NKV {
                        let v = it.next().unwrap();
                        let p = crate::kv::page_tokens();
                        crate::engine::seq::scatter_rows(b, h, c.cap, row, &pt, p, 0, &v[..n * row]);
                    }
                }
                c.offset = n;
            }
            Some(Snap { mtp: None, .. }) => c.offset = 0,
        }
    }
    Ok(())
}

fn worker(mut e: Engine, mut m: Option<Mtp>, rx: Receiver<Cmd>, cancel: Arc<AtomicBool>) {
    let mut slots: HashMap<String, Snap> = HashMap::new();
    // light checkpoints (recurrent state only; the MTP head has none)
    let mut cps: HashMap<String, Snapshot> = HashMap::new();
    let mut sq = Seqs::new(e.seqs());
    let mut rng = Rng::new(0x5eed);
    let mut warm = KeepWarm::new();
    let mut pin = PinRetry::new();
    // a panic (a bug, or a failed allocation reported as one) fails this command, not the engine thread
    fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
        })
    }
    loop {
        let wait = match (warm.wait(), pin.wait(warm.until)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let cmd = match wait {
            Some(left) => match rx.recv_timeout(left) {
                Ok(c) => c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if warm.wait() == Some(std::time::Duration::ZERO) {
                        warm.beat(&e.gpu);
                    }
                    if pin.wait(warm.until) == Some(std::time::Duration::ZERO) {
                        pin.retry();
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, mask, checkpoints, events } => {
                warm.active();
                cancel.store(false, Ordering::SeqCst);
                let slot = e.selected();
                let r = guard(|| {
                    start_task(&mut e, &mut m, &mut sq, &mut rng, from, ids, max_new, sampling, mask, checkpoints)?;
                    let cancelled = || cancel.swap(false, Ordering::SeqCst);
                    match run_task(&mut e, &mut m, &mut sq, &mut cps, slot, &Quota::default(), &events, &cancelled)? {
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
                e.mask_set(None);
                let _ = events.send(Ev::Done(r));
                warm.active();
            }
            Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, reply } => {
                warm.active();
                let r = guard(|| {
                    start_task(&mut e, &mut m, &mut sq, &mut rng, from, ids, max_new, sampling, mask, checkpoints)
                });
                let _ = reply.send(r);
            }
            Cmd::Run { seq, quota, events } => {
                warm.active();
                let r = guard(|| run_task(&mut e, &mut m, &mut sq, &mut cps, seq, &quota, &events, &|| false));
                if r.is_err() && seq < sq.tasks.len() {
                    sq.tasks[seq] = None;
                    e.mask_set(None);
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { seqs, events } => {
                warm.active();
                let r = guard(|| merged_unit(&mut e, &mut m, &mut sq, &seqs, &events));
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
                let _ = tx.send(guard(|| select(&mut e, &mut m, &mut sq, seq)));
            }
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(guard(|| reserve(&mut e, &mut m, tokens)));
            }
            Cmd::Release(tx) => {
                let slot = e.selected();
                e.release();
                sync_mtp(&e, &mut m);
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
                sq.snaps[slot] = None;
                sq.tasks[slot] = None;
                let _ = tx.send(Ok(()));
            }
            Cmd::SwapOut(tx) => {
                let r = guard(|| {
                    let t = std::time::Instant::now();
                    let ok = e.swap_out()?;
                    sync_mtp(&e, &mut m);
                    if ok {
                        eprintln!(
                            "sequence {}: KV swapped out ({:.0} MB on the SSD in total) in {:.0} ms",
                            e.selected(),
                            e.swapped_bytes() as f64 / 1e6,
                            t.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Ok(ok)
                });
                let _ = tx.send(r);
            }
            Cmd::Persist(path, tx) => {
                if e.long().is_some() {
                    let _ = tx.send(Ok(None)); // a long sequence is not persisted (its file goes with the process)
                    continue;
                }
                let r = guard(|| {
                    let n = e.persist(&path)?;
                    if n.is_some() {
                        let off = m.as_ref().map_or(0, |m| m.cache.offset);
                        std::fs::write(path.with_extension("mtp"), off.to_le_bytes())
                            .map_err(|er| Error(format!("persist: {er}")))?;
                    }
                    Ok(n)
                });
                let _ = tx.send(r);
            }
            Cmd::LoadPersisted(path, tx) => {
                let slot = e.selected();
                let r = guard(|| {
                    let p = e.load_persisted(&path)?;
                    sync_mtp(&e, &mut m);
                    sq.snaps[slot] = None;
                    sq.tasks[slot] = None;
                    if let (Some(pos), Some(m)) = (p, m.as_mut()) {
                        let off = std::fs::read(path.with_extension("mtp"))
                            .ok()
                            .and_then(|b| b.get(..8).map(|x| usize::from_le_bytes(x.try_into().unwrap())))
                            .unwrap_or(0);
                        m.cache.offset = off.min(pos);
                    }
                    Ok(p)
                });
                let _ = tx.send(r);
            }
            Cmd::Pool(tx) => {
                let _ = tx.send(e.pool());
            }
            Cmd::Save(n, tx) => {
                if e.long().is_some() {
                    // a long sequence's rows are on the SSD and not copied into a slot: the slot stays empty, so a
                    // later Load of it fails and the server re-prefills that conversation
                    slots.remove(&n);
                    let _ = tx.send(Ok(()));
                    continue;
                }
                slots.insert(n, snapshot(&e, &m));
                let _ = tx.send(Ok(()));
            }
            Cmd::Load(n, tx) => {
                if e.long().is_some() {
                    long_off(&mut e, &mut m, &mut sq);
                }
                let r = match slots.get(&n) {
                    Some(s) => match reserve(&mut e, &mut m, s.e.pos + 1) {
                        Ok(true) => {
                            restore(&mut e, &mut m, s);
                            Ok(())
                        }
                        Ok(false) => Err(Error("KV pool full: the slot does not fit".into())),
                        Err(err) => Err(err),
                    },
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
                if e.long().is_some() && kv != KvSource::Live {
                    long_off(&mut e, &mut m, &mut sq);
                }
                let r = match cps.get(&n) {
                    None => Err(Error(format!("no such checkpoint {n}"))),
                    Some(cp) => {
                        let src = match &kv {
                            KvSource::Live => Ok(None),
                            KvSource::Slot(s) => {
                                slots.get(s).map(Some).ok_or_else(|| Error(format!("no such slot {s}")))
                            }
                            KvSource::Snap => match sq.snaps[slot].as_ref() {
                                // a light snap's rows are the region's
                                Some(sn) if sn.e.is_light() => Ok(None),
                                Some(sn) => Ok(Some(sn)),
                                None => Err(Error("no snapshot".into())),
                            },
                            KvSource::Seq(_) => Ok(None),
                        };
                        // a prefix of another sequence: its pages are shared first (refcounted, no copy), so the
                        // reserve below only maps what is new
                        let shared = match kv {
                            KvSource::Seq(from) => {
                                let t = Instant::now();
                                let r = e.copy_prefix(from, cp.pos);
                                if r.is_ok() {
                                    if let Some(m) = m.as_mut() {
                                        // the source's MTP rows below the checkpoint came along
                                        let src_off = if from == slot { m.cache.offset } else { sq.mtp_off[from] };
                                        m.cache.offset = src_off.min(cp.pos);
                                    }
                                    eprintln!(
                                        "checkpoint {n}: {} KV rows shared with sequence {from} in {:.2} ms",
                                        cp.pos,
                                        1e3 * t.elapsed().as_secs_f64()
                                    );
                                }
                                r
                            }
                            _ => Ok(()),
                        };
                        let is_seq = matches!(kv, KvSource::Seq(_));
                        src.and_then(|src| shared.map(|_| src)).and_then(|src| {
                            if is_seq {
                                // the shared pages hold the rows: restore first, so that the reserve's
                                // copy-on-write sees the new position (only the partial last page is copied)
                                restore_checkpoint(&mut e, &mut m, cp, src)?;
                                return match reserve(&mut e, &mut m, cp.pos + 1)? {
                                    true => Ok(()),
                                    false => Err(Error("KV pool full: the checkpoint does not fit".into())),
                                };
                            }
                            match reserve(&mut e, &mut m, cp.pos + 1)? {
                                true => restore_checkpoint(&mut e, &mut m, cp, src),
                                false => Err(Error("KV pool full: the checkpoint does not fit".into())),
                            }
                        })
                    }
                };
                let _ = tx.send(r);
            }
            Cmd::Reset(tx) => {
                let slot = e.selected();
                if e.long().is_some() {
                    long_off(&mut e, &mut m, &mut sq);
                }
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
                sq.snaps[slot] = None;
                let _ = tx.send(Ok(()));
            }
            Cmd::Resize(cap, tx) => {
                let r = resize(&mut e, &mut m, cap).map(|(capacity, seconds)| {
                    let mut dropped: Vec<String> =
                        slots.iter().filter(|s| s.1.e.pos > capacity).map(|s| s.0.clone()).collect();
                    dropped.extend(cps.iter().filter(|c| c.1.pos > capacity).map(|c| c.0.clone()));
                    for n in &dropped {
                        slots.remove(n);
                        cps.remove(n);
                    }
                    for s in sq.snaps.iter_mut() {
                        if s.as_ref().is_some_and(|s| s.e.pos > capacity) {
                            *s = None;
                        }
                    }
                    dropped.sort();
                    Resized { capacity, kept: e.pos, dropped, seconds }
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
        pin.gpu_used();
    }
}

/// [`Engine::resize`] and the MTP head + cache; on an error both stay at the old capacity. Returns the new capacity
/// and the seconds taken.
fn resize(e: &mut Engine, m: &mut Option<Mtp>, cap: usize) -> Result<(usize, f64)> {
    let t0 = Instant::now();
    let old = e.capacity;
    let cap = e.resize(cap)?;
    if let Some(mt) = m.as_mut() {
        // the MTP cache rows past live are drafts of rejected positions (the next generation trims them too)
        mt.cache.offset = mt.cache.offset.min(e.pos);
        // several sequences: the rows of every used page (the engine packed them below the new capacity)
        let keep = if e.seqs() > 1 { e.pool_end() } else { mt.cache.offset };
        let r = mt.head.set_capacity(&mt.gpu, cap).and_then(|_| mt.cache.resize_keep(&mt.gpu, cap, keep));
        if let Err(err) = r {
            let back = mt.head.set_capacity(&mt.gpu, old).and_then(|_| mt.cache.resize(&mt.gpu, old));
            if let Err(e2) = back.and_then(|_| e.resize(old).map(|_| ())) {
                panic!("context resize to {cap} failed ({err}) and could not be undone ({e2})");
            }
            return Err(err);
        }
        mt.gpu.sync_residency();
        e.attach_mtp_kv(&mt.cache.kc, &mt.cache.vc);
    }
    sync_mtp(e, m);
    Ok((cap, t0.elapsed().as_secs_f64()))
}

/// Locks the memory still pending in crate::mlock once the GPU has been idle long enough for Metal to have unwired the
/// residency set (while it holds it wired, the kernel's wiring limit refuses every lock): `idle` after the last GPU
/// work (after the keep-warm window; 45 s; Metal unwires after ~10-30 s), then
/// every [`PinRetry::EVERY`] while something is pending.
struct PinRetry {
    /// last GPU work (load, generation)
    last: Instant,
    next: Option<Instant>,
    idle: std::time::Duration,
}

impl PinRetry {
    const EVERY: std::time::Duration = std::time::Duration::from_secs(120);

    fn new() -> PinRetry {
        let mut p = PinRetry { last: Instant::now(), next: None, idle: std::time::Duration::from_secs(45) };
        p.gpu_used();
        p
    }

    fn gpu_used(&mut self) {
        self.last = Instant::now();
        self.next = (crate::mlock::mode() != crate::mlock::Mode::Off && crate::mlock::pending() > 0)
            .then(|| self.last + self.idle);
    }

    /// Time until the next attempt (None: nothing pending); `warm_until`: keep-warm keeps the GPU busy until then.
    fn wait(&self, warm_until: Option<Instant>) -> Option<std::time::Duration> {
        let mut t = self.next?;
        if let Some(u) = warm_until {
            t = t.max(u + self.idle);
        }
        Some(t.saturating_duration_since(Instant::now()))
    }

    fn retry(&mut self) {
        let new = crate::mlock::lock_pending();
        if new > 0 {
            eprintln!("{}", crate::mlock::describe());
        }
        self.next = (crate::mlock::pending() > 0).then(|| Instant::now() + Self::EVERY);
    }
}

/// Keep-warm while a conversation is active: after a few seconds without command buffers, macOS takes the GPU
/// mappings of the residency set down, and the next command buffer waits until all ~23 GB are mapped again (measured
/// with a 4 GB set: ~30 ms of start delay after >= 3 s idle, none after 2 s; for the engine ~0.1-0.3 s per request).
/// A one-thread dispatch every [`KeepWarm::INTERVAL`] keeps them up for 300 s after each
/// generation. Cost: one tiny GPU wake-up per second during that window.
struct KeepWarm {
    window: std::time::Duration,
    until: Option<Instant>,
    next: Instant,
    k: Option<(crate::gpu::Pipeline, crate::gpu::Buffer)>,
    failed: bool,
}

impl KeepWarm {
    const INTERVAL: std::time::Duration = std::time::Duration::from_millis(1000);

    fn new() -> KeepWarm {
        KeepWarm {
            window: std::time::Duration::from_secs(300),
            until: None,
            next: Instant::now(),
            k: None,
            failed: false,
        }
    }

    /// A generation ran: keep warm for the window from now.
    fn active(&mut self) {
        if !self.window.is_zero() && !self.failed {
            let now = Instant::now();
            self.until = Some(now + self.window);
            self.next = now + Self::INTERVAL;
        }
    }

    /// Time until the next beat, or None when not keeping warm.
    fn wait(&mut self) -> Option<std::time::Duration> {
        let now = Instant::now();
        match self.until {
            Some(u) if u > now => Some(self.next.saturating_duration_since(now)),
            _ => {
                self.until = None;
                None
            }
        }
    }

    fn beat(&mut self, gpu: &Gpu) {
        self.next = Instant::now() + Self::INTERVAL;
        let r = (|| -> Result<()> {
            if self.k.is_none() {
                let lib = gpu.compile("kernel void keep_warm(device uint *a [[buffer(0)]]) { a[0] += 1u; }")?;
                self.k = Some((gpu.pipeline(&lib, "keep_warm")?, gpu.buffer(16)?));
            }
            let (p, b) = self.k.as_ref().unwrap();
            gpu.run(|enc| enc.dispatch(p, &[crate::gpu::Arg::from(b)], [1, 1, 1], [1, 1, 1]))?;
            Ok(())
        })();
        if let Err(err) = r {
            eprintln!("warning: keep-warm off: {err}");
            self.failed = true;
            self.until = None;
        }
    }
}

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

/// The MTP cache follows the selected sequence's KV pages (its page table).
fn sync_mtp(e: &Engine, m: &mut Option<Mtp>) {
    if let Some(m) = m.as_mut() {
        let slot = e.selected();
        m.cache.base = 0;
        m.cache.limit = e.region().len;
        m.cache.pt = Some(e.page_table(slot).clone());
    }
}

fn select(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs, slot: usize) -> Result<()> {
    let cur = e.selected();
    if cur != slot {
        e.select(slot)?;
        if let Some(m) = m.as_mut() {
            sq.mtp_off[cur] = m.cache.offset;
            m.cache.offset = sq.mtp_off[slot];
        }
    }
    sync_mtp(e, m);
    Ok(())
}

/// Ends the long sequence (file deleted, the sequence empty).
fn long_off(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs) {
    let slot = e.selected();
    e.long_end();
    if let Some(m) = m.as_mut() {
        m.cache.reset();
    }
    sq.snaps[slot] = None;
}

/// Before a generation that needs `need` tokens of context: a long sequence when it does not fit the KV pool (and
/// the long context is enabled), a normal one otherwise. A live conversation that grows past the pool is moved to the
/// SSD; one that fits again (a new conversation) ends the long sequence.
fn long_switch(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs, need: usize) -> Result<()> {
    let Some(cfg) = e.long_cfg.clone() else { return Ok(()) };
    let long = e.long().is_some();
    if need <= e.capacity && !long {
        return Ok(());
    }
    if long && need <= e.capacity && e.pos == 0 {
        long_off(e, m, sq);
        return Ok(());
    }
    if long {
        return Ok(());
    }
    if need > cfg.max_tokens {
        return Err(Error(format!("context full: {need} > {} (long context limit)", cfg.max_tokens)));
    }
    let t = Instant::now();
    let from = e.pos;
    e.long_begin_from_live(crate::engine::longseq::LongOpts::new(cfg.dir.clone(), cfg.max_tokens))?;
    if let Some(m) = m.as_mut() {
        m.cache.reset();
    }
    eprintln!(
        "long context: {} tokens ({} live moved to the SSD) beyond the {}-token KV pool, file in {} ({:.2} s)",
        need,
        from,
        e.capacity,
        cfg.dir.display(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn reserve(e: &mut Engine, m: &mut Option<Mtp>, tokens: usize) -> Result<bool> {
    if let Some(l) = e.long() {
        return Ok(tokens <= l.o.lcap);
    }
    let mut ok = e.reserve(tokens)?;
    if ok {
        if let Some(m) = m.as_ref() {
            // the MTP layer rewrites its rows from its row count on: those pages must not be shared either
            ok = e.privatize(m.cache.offset.min(e.pos), tokens)?;
        }
    }
    sync_mtp(e, m);
    Ok(ok)
}

/// Starts a generation on the selected sequence (after restoring its snap if `from == Snap`).
#[allow(clippy::too_many_arguments)]
fn start_task(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    rng: &mut Rng,
    from: From,
    ids: Vec<u32>,
    max_new: u32,
    s: Sampling,
    mask: Option<Box<dyn TokenMask>>,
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
    if from == From::Snap {
        match sq.snaps[slot].take() {
            Some(sn) => {
                let r = if reserve(e, m, sn.e.pos + 1)? {
                    restore(e, m, &sn);
                    Ok(())
                } else {
                    Err(Error("KV pool full: the snapshot does not fit".into()))
                };
                sq.snaps[slot] = Some(sn);
                r?;
            }
            None => {
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
            }
        };
    }
    let need = e.pos + ids.len() + max_new as usize;
    if need > e.capacity || e.long().is_some() {
        long_switch(e, m, sq, need)?;
    }
    let cap = e.long().map_or(e.capacity, |l| l.o.lcap);
    if need > cap {
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, cap)));
    }
    let trng = match s.seed {
        Some(seed) => Rng::new(seed),
        None => Rng::new(rng.next()),
    };
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized); no
    // script-switch penalty in constrained generations (JSON values in English after Korean ones are fine)
    e.penalty_reset(s.presence_penalty, if mask.is_some() { 0.0 } else { s.script_penalty });
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, mask.is_some()));
    let mut stops: Vec<(usize, String)> = checkpoints.into_iter().filter(|c| c.0 > 0 && c.0 < ids.len()).collect();
    stops.sort();
    stops.dedup_by_key(|c| c.0);
    // (no MTP on a long sequence: its verify pass reads the whole KV)
    let mtp = m.is_some() && mask.is_none() && e.long().is_none();
    if let Some(mt) = m.as_mut().filter(|_| mtp) {
        if mt.cache.offset != e.pos {
            // MTP rows out of step with live (e.g. a snapshot without MTP rows): restart the draft cache
            mt.cache.offset = mt.cache.offset.min(e.pos);
        }
    }
    let mut mask = mask;
    if let Some(k) = mask.as_mut() {
        e.mask_set(k.allowed());
    }
    let n = ids.len();
    sq.tasks[slot] = Some(Task {
        ids,
        done: 0,
        max_new,
        s,
        mask,
        stops,
        rng: trng,
        mtp,
        phase: Phase::Prefill,
        end: End {
            reason: EndReason::Length,
            n_prompt: n,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            mtp_cycles: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
            checkpoints: Vec::new(),
        },
        t0: Instant::now(),
        t1: None,
        st: SpecStats::default(),
        last_row: None,
        prof: (0, 0, 0.0, 0.0),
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
#[allow(clippy::too_many_arguments)]
fn run_task(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    slot: usize,
    quota: &Quota,
    ev: &Sender<Ev>,
    cancel: &dyn Fn() -> bool,
) -> Result<RunOut> {
    let ts = Instant::now();
    select(e, m, sq, slot)?;
    let mut task = sq.tasks[slot].take().ok_or_else(|| Error(format!("no generation on sequence {slot}")))?;
    task.prof.0 += 1;
    task.prof.2 += ts.elapsed().as_secs_f64();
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
    // alone (no unit limit, default chunks): a plain prefill runs over the whole prompt (up to the next checkpoint)
    // in one call, so it overlaps the next chunk's inputs with the GPU as v0.1 did
    let whole = quota.units == 0 && quota.prefill_rows == 0;
    let r = (|| -> Result<RunOut> {
        loop {
            if stop() {
                task.end.reason = EndReason::Cancelled;
                return Ok(RunOut::Done(finish(e, &mut task)));
            }
            let tu = Instant::now();
            let u = match task.phase {
                Phase::Prefill => {
                    let w: Option<&dyn Fn() -> bool> = if whole { Some(&interrupt) } else { None };
                    prefill_unit(e, m, sq, cps, &mut task, quota.prefill_rows, w, ev)?
                }
                Phase::Decode { .. } => decode_unit(e, m, sq, &mut task, ev)?,
            };
            task.prof.1 += 1;
            task.prof.3 += tu.elapsed().as_secs_f64();
            match u {
                Unit::Done => return Ok(RunOut::Done(finish(e, &mut task))),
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
    match &r {
        Ok(RunOut::Yield) | Ok(RunOut::Blocked { .. }) => sq.tasks[slot] = Some(task),
        _ => e.mask_set(None),
    }
    r
}

fn finish(e: &mut Engine, t: &mut Task) -> End {
    let eos = [e.cfg.eos as u32, 248046];
    let mut end = std::mem::replace(
        &mut t.end,
        End {
            reason: EndReason::Length,
            n_prompt: 0,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            mtp_cycles: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
            checkpoints: Vec::new(),
        },
    );
    match t.phase {
        Phase::Prefill => {
            end.prefill_s = t.t0.elapsed().as_secs_f64();
        }
        Phase::Decode { cur, .. } => {
            if end.reason == EndReason::Length && eos.contains(&cur) {
                end.reason = EndReason::Eos;
            }
            end.decode_s = t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64());
        }
    }
    if t.mtp {
        end.mtp_cycles = t.st.cycles;
        end.mtp_drafted = t.st.drafted;
        end.mtp_accepted = t.st.accepted;
    }
    end.context = e.pos;
    if t.mtp && end.mtp_cycles > 0 {
        eprintln!(
            "sequence {}: {} MTP cycles, {} of {} drafts accepted ({:.2} tokens per cycle); {} run calls, {} units \
             in {:.2} s ({:.1} ms each), select {:.1} ms",
            e.selected(),
            end.mtp_cycles,
            end.mtp_accepted,
            end.mtp_drafted,
            1.0 + end.mtp_accepted as f64 / end.mtp_cycles as f64,
            t.prof.0,
            t.prof.1,
            t.prof.3,
            1e3 * t.prof.3 / t.prof.1.max(1) as f64,
            1e3 * t.prof.2
        );
    }
    end
}

/// Saves the light checkpoint whose position is `at`, if any.
fn save_cp(e: &Engine, t: &mut Task, cps: &mut HashMap<String, Snapshot>, at: usize, ev: &Sender<Ev>) {
    if let Some((_, name)) = t.stops.iter().find(|c| c.0 == at) {
        let tm = Instant::now();
        let cp = e.snapshot_state();
        let b = cp.bytes();
        cps.insert(name.clone(), cp);
        eprintln!(
            "checkpoint {name} at position {}: {:.1} MB recurrent state copied in {:.1} ms",
            e.pos,
            b as f64 / 1e6,
            1e3 * tm.elapsed().as_secs_f64()
        );
        t.end.checkpoints.push((name.clone(), b));
        let _ = ev.send(Ev::E(GenEvent::Checkpoint(name.clone(), b)));
    }
}

/// Rows a decode unit may append before its commit (verify rows) plus a margin.
const UNIT_MARGIN: usize = crate::engine::VERIFY_MAX_ROWS + 4;

fn prefill_unit(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    t: &mut Task,
    rows: usize,
    whole: Option<&dyn Fn() -> bool>,
    ev: &Sender<Ev>,
) -> Result<Unit> {
    let n = t.ids.len();
    let s0 = t.done;
    let rows = if rows > 0 { rows.min(e.spec_chunk()) } else { e.spec_chunk() };
    let whole = whole.filter(|_| !t.mtp);
    let mut s1 = if whole.is_some() { n } else { (s0 + rows).min(n) };
    if let Some(&(p, _)) = t.stops.iter().find(|c| c.0 > s0 && c.0 < s1) {
        s1 = p;
    }
    if !reserve(e, m, e.pos + (s1 - s0) + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + (s1 - s0) + UNIT_MARGIN));
    }
    let slot = e.selected();
    let last = s1 == n;
    if !last {
        // the next unit's chunk (if it is the same): its embedding and n-gram rows are read while this one runs
        e.prefill_hint(&t.ids[s1..(s1 + rows).min(n)]);
    }
    let _phase = crate::stats::on().then(crate::stats::prefill_scope);
    let (first, dlast) = if t.mtp {
        let mt = m.as_mut().unwrap();
        let Mtp { gpu, head, cache, shared, emb, rev, .. } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        let greedy = t.s.temperature <= 0.0;
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy };
        sq.last_mtp = Some(slot);
        if !last {
            mtp::SpecBase::prefill(e, &t.ids[s0..s1], false)?;
            mtp::Drafter::update(&mut dr, e, &t.ids[s0 + 1..s1 + 1], false)?;
            (None, None)
        } else {
            let g = mtp::SpecBase::prefill(e, &t.ids[s0..s1], true)?
                .ok_or_else(|| Error("prefill returned no token".into()))?;
            let g0 = pol.first(e, g);
            let mut next = t.ids[s0 + 1..n].to_vec();
            next.push(g0);
            let d = mtp::Drafter::update(&mut dr, e, &next, true)?
                .ok_or_else(|| Error("MTP update returned no draft".into()))?;
            t.last_row = dr.last_row();
            (Some(g0), Some(d))
        }
    } else {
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
        if k < s1 - s0 {
            // interrupted between chunks: the state holds the consumed prefix
            t.done = s0 + k;
            return Ok(Unit::More);
        }
        if last {
            let tok = if t.s.temperature <= 0.0 {
                st.step.token
            } else {
                let i = sample(&e.logits(), &t.s, &mut t.rng);
                e.vocab_map[i] as u32
            };
            (Some(tok), None)
        } else {
            (None, None)
        }
    };
    t.done = s1;
    let Some(tok) = first else {
        save_cp(e, t, cps, s1, ev);
        if whole.is_none() || t.mtp {
            let _ = ev.send(Ev::E(GenEvent::Progress(s1, n)));
        }
        return Ok(Unit::More);
    };
    t.end.prefill_s = t.t0.elapsed().as_secs_f64();
    e.penalty_add(tok);
    t.end.n_gen = 1;
    // the first token goes out before the snapshot copy (it does not change the engine state)
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    // the old snapshot is freed first: never two host copies of the prefix at once
    sq.snaps[slot] = None;
    sq.snaps[slot] = Some(take_snap(e, m));
    t.t1 = Some(Instant::now());
    t.phase = Phase::Decode { cur: tok, dlast };
    if mtp::SpecBase::is_eos(e, tok) || t.max_new <= 1 {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

/// The MTP cache set up for sequence `q` (its rows and row count), `f` run, the row count stored back.
fn with_mtp_of<R>(e: &Engine, m: &mut Mtp, sq: &mut Seqs, q: usize, f: impl FnOnce(&mut Mtp) -> R) -> R {
    let cur = e.selected();
    let saved = (m.cache.offset, m.cache.limit, m.cache.pt.take());
    if q != cur {
        m.cache.offset = sq.mtp_off[q];
    }
    m.cache.limit = e.pool().seqs[q].0.len;
    m.cache.pt = Some(e.page_table(q).clone());
    let out = f(m);
    if q != cur {
        sq.mtp_off[q] = m.cache.offset;
        m.cache.offset = saved.0;
    }
    m.cache.limit = saved.1;
    m.cache.pt = saved.2;
    out
}

/// A sequence's bus rows of the last merged pass, as the MTP drafter's base (only `bus` is used by `update`).
struct MergedBus<'a>(Option<mtp::BusView<'a>>);

impl mtp::SpecBase for MergedBus<'_> {
    fn is_eos(&self, _: u32) -> bool {
        false
    }
    fn chunk(&self) -> usize {
        1
    }
    fn prefill(&mut self, _: &[u32], _: bool) -> Result<Option<u32>> {
        Err(Error("merged bus: no prefill".into()))
    }
    fn verify(&mut self, _: &[u32]) -> Result<Vec<u32>> {
        Err(Error("merged bus: no verify".into()))
    }
    fn commit(&mut self, _: &[u32], _: usize) -> Result<()> {
        Err(Error("merged bus: no commit".into()))
    }
    fn bus(&self) -> Option<mtp::BusView<'_>> {
        self.0
    }
}

/// Row budget of a merged decode pass (`MICRINF_MERGED_ROWS`, 1..=MMAX): the streams' rows first; when every stream
/// of the pass can also have its MTP draft row (2 rows each within the budget), each MTP stream verifies its draft.
fn merged_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("MICRINF_MERGED_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MERGED_ROWS)
            .clamp(1, crate::engine::MERGED_MAX_ROWS)
    })
}

/// Profile of merged passes per (streams, rows) (`MICRINF_MERGED_PROF=1`): every 64 passes a log line with the mean times (ms): select +
/// reserve, pass host prep, pass GPU, pass wall, token choice, commit, MTP head updates; and tokens per pass.
fn merged_prof(streams: usize, rows: usize, emitted: usize, t: [f64; 9]) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("MICRINF_MERGED_PROF").is_ok_and(|v| v != "0")) {
        return;
    }
    static P: Mutex<Option<HashMap<(usize, usize), (usize, usize, [f64; 9])>>> = Mutex::new(None);
    let mut g = P.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    let x = m.entry((streams, rows)).or_insert((0, 0, [0.0; 9]));
    x.0 += 1;
    x.1 += emitted;
    for (a, b) in x.2.iter_mut().zip(t) {
        *a += b;
    }
    if x.0 == 64 {
        let n = x.0 as f64;
        let ms: Vec<String> = x.2.iter().map(|v| format!("{:.2}", 1e3 * v / n)).collect();
        eprintln!(
            "merged passes: {streams} streams {rows} rows x{}: {:.2} tokens/pass; ms select {} prep {} gpu {} pass {} \
             pick {} commit {} mtp {} (head gpu {}) inputs {}",
            x.0,
            x.1 as f64 / n,
            ms[0],
            ms[1],
            ms[2],
            ms[3],
            ms[4],
            ms[5],
            ms[6],
            ms[7],
            ms[8]
        );
        *x = (0, 0, [0.0; 9]);
    }
}

/// Default row budget of merged passes: 4 = drafts with 2 streams (2 x 2 rows: +12-17 % over 1 + 1 rows, same-server
/// A/B), none with 3 (neutral to -2 %) or 4 (8-row passes cost ~2x the 4-row pass) (v0.3 T-throughput.md).
const DEFAULT_MERGED_ROWS: usize = 4;

/// One merged decode pass over the generations of `seqs` (see [`MetalBackend::run_merged`]). Without drafts (the
/// row budget holds only the streams), the MTP cache of each sequence gets the K/V row of its position (no draft: a
/// sequence that decodes alone again first runs one cycle without drafts, which yields its next draft). With drafts
/// (budget >= 2 rows per stream), every MTP stream verifies its next token + its draft as in its own k = 1 cycle
/// (same rows, same policy and RNG: the same tokens) and the head's update yields its next draft.
fn merged_unit(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    seqs: &[usize],
    ev: &Sender<Ev>,
) -> Result<Vec<RunOut>> {
    let t_unit = Instant::now();
    let n = seqs.len();
    let mut out: Vec<Option<RunOut>> = vec![None; n];
    let mut slots = Vec::new();
    let mut gi = Vec::new();
    for (g, &q) in seqs.iter().enumerate() {
        let t =
            sq.tasks.get(q).and_then(|t| t.as_ref()).ok_or_else(|| Error(format!("no generation on sequence {q}")))?;
        let Phase::Decode { .. } = t.phase else {
            return Err(Error(format!("sequence {q} is not decoding")));
        };
        if t.mask.is_some() {
            return Err(Error(format!("sequence {q}: a constrained generation cannot join a merged pass")));
        }
        select(e, m, sq, q)?;
        let need = e.pos + UNIT_MARGIN;
        if !reserve(e, m, need)? {
            out[g] = Some(RunOut::Blocked { need });
            continue;
        }
        slots.push(q);
        gi.push(g);
    }
    if slots.is_empty() {
        return Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect());
    }
    let t_sel = t_unit.elapsed().as_secs_f64();
    // drafts when every stream of the pass fits 2 rows
    let drafts = m.is_some() && 2 * slots.len() <= merged_budget();
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
    for &q in &slots {
        let t = sq.tasks[q].as_ref().unwrap();
        let Phase::Decode { cur, dlast } = t.phase else { unreachable!() };
        // (as the k = 1 cycle: the draft row even when one token is left, so the RNG draws are the cycle's)
        let mut v = vec![cur];
        if drafts && t.mtp {
            v.extend(dlast);
        }
        ids.push(v);
    }
    let tm = Instant::now();
    let refs: Vec<&[u32]> = ids.iter().map(|x| &x[..]).collect();
    let greedy = e.multi_verify(&slots, &refs)?;
    let t_pass = tm.elapsed().as_secs_f64();
    let eos = [e.cfg.eos as u32, 248046];
    // the sampling distributions of the sampled streams' rows, computed in parallel (pure functions of the row's
    // logits: the same as the sequential path)
    type Dist = (Vec<(f32, usize)>, Vec<f64>);
    let dists: Vec<Vec<Option<Dist>>> = {
        let er: &Engine = e;
        let jobs: Vec<(usize, usize, &[u16], &Sampling)> = slots
            .iter()
            .enumerate()
            .flat_map(|(j, &q)| {
                let t = sq.tasks[q].as_ref().unwrap();
                let sampled = t.s.temperature > 0.0;
                let (r0, n) = er.multi_rows(q).unwrap();
                (0..if sampled { n } else { 0 }).map(move |i| (j, i, er.multi_logits_f16(r0 + i), &t.s))
            })
            .collect();
        let mut out: Vec<Vec<Option<Dist>>> = ids.iter().map(|x| vec![None; x.len()]).collect();
        let res: Vec<(usize, usize, Dist)> = std::thread::scope(|sc| {
            let hs: Vec<_> = jobs
                .iter()
                .map(|&(j, i, l, s)| {
                    sc.spawn(move || {
                        let f: Vec<f32> = l.iter().map(|&h| crate::npy::f16_to_f32(h)).collect();
                        (j, i, dist(&f, s))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("sampling thread")).collect()
        });
        for (j, i, d) in res {
            out[j][i] = Some(d);
        }
        out
    };
    // emitted tokens per sequence: the k = 1 cycle's policy over its rows (greedy, or sampled from each row's logits
    // with its penalties and its RNG, as its own verify rows)
    let mut ems: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
    for (j, &q) in slots.iter().enumerate() {
        let t = sq.tasks[q].as_mut().unwrap();
        let left = t.max_new as usize - t.end.n_gen;
        let x = &ids[j];
        let g = &greedy[j];
        let rev: &[i32] = m.as_ref().map_or(&[], |m| &m.rev);
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy: t.s.temperature <= 0.0 };
        let mut em = Vec::with_capacity(x.len());
        let mut accepted = 0;
        for (i, &gt) in g.iter().enumerate() {
            let draft = x.get(i + 1).copied();
            let pick = match &dists[j][i] {
                Some((cand, p)) => pol.row_dist(cand, p, draft, |k| e.vocab_map[k] as u32),
                None => {
                    if draft == Some(gt) {
                        None
                    } else {
                        Some(gt)
                    }
                }
            };
            let (tok, stop) = match pick {
                None => {
                    accepted += 1;
                    (draft.unwrap(), false)
                }
                Some(y) => (y, true),
            };
            em.push(tok);
            if stop || eos.contains(&tok) || em.len() >= left {
                break;
            }
        }
        if x.len() > 1 {
            t.st.cycles += 1;
            t.st.drafted += x.len() - 1;
            t.st.accepted += accepted;
            if t.st.accept_hist.len() < x.len() {
                t.st.accept_hist.resize(x.len(), 0);
            }
            t.st.accept_hist[accepted] += 1;
        }
        ems.push(em);
    }
    let t_pick = tm.elapsed().as_secs_f64();
    let keeps: Vec<usize> = ems.iter().map(|x| x.len()).collect();
    e.multi_commit(&slots, &keeps)?;
    let t_commit = tm.elapsed().as_secs_f64();
    // MTP rows of the consumed positions (K/V; with drafts the head also yields each stream's next draft): one head
    // pass for all streams (rows of every stream, as its own step), else one step per stream
    let mut next: Vec<Option<u32>> = vec![None; slots.len()];
    let mut head_gpu = 0.0;
    let mtp_rows: usize =
        slots.iter().zip(&ems).filter(|(q, _)| sq.tasks[**q].as_ref().unwrap().mtp).map(|(_, x)| x.len()).sum();
    let batched = mtp_rows > 0 && mtp_rows <= mtp::head::MAXR;
    if let (Some(mt), true) = (m.as_mut(), batched) {
        let cur = e.selected();
        let pool = e.pool();
        let mut gq = Vec::new();
        let mut groups = Vec::new();
        for (j, &q) in slots.iter().enumerate() {
            let t = sq.tasks[q].as_ref().unwrap();
            if !t.mtp {
                continue;
            }
            let em = &ems[j];
            let last = *em.last().unwrap();
            let left = t.max_new as usize - t.end.n_gen - em.len();
            let (r0, _) = e.multi_rows(q).unwrap();
            let bus = e.multi_bus(r0, em.len()).unwrap();
            let reg = pool.seqs[q].0;
            let offset = if q == cur { mt.cache.offset } else { sq.mtp_off[q] };
            groups.push(mtp::HeadGroup {
                bus: (bus.buf, bus.offset),
                pt: e.page_table(q),
                offset,
                limit: reg.len,
                ids: em,
                draft: drafts && !eos.contains(&last) && left > 0,
            });
            gq.push(j);
        }
        let Mtp { gpu, head, cache, shared, emb, .. } = mt;
        let memb = e.multi_embeddings(emb);
        let (d, hg) = head.step_multi(gpu, &shared.lm_head(), &memb, cache, &groups)?;
        head_gpu = hg;
        for (i, &j) in gq.iter().enumerate() {
            let q = slots[j];
            next[j] = d[i];
            let off = groups[i].offset + ems[j].len();
            if q == cur {
                mt.cache.offset = off;
            } else {
                sq.mtp_off[q] = off;
            }
        }
        sq.last_mtp = None;
    } else if let Some(mt) = m.as_mut() {
        for (j, &q) in slots.iter().enumerate() {
            let t = sq.tasks[q].as_ref().unwrap();
            if !t.mtp {
                continue;
            }
            let em = &ems[j];
            let last = *em.last().unwrap();
            let left = t.max_new as usize - t.end.n_gen - em.len();
            let want = drafts && !eos.contains(&last) && left > 0;
            let (r0, _) = e.multi_rows(q).unwrap();
            let bus = MergedBus(e.multi_bus(r0, em.len()));
            next[j] = with_mtp_of(e, mt, sq, q, |mt| -> Result<Option<u32>> {
                let Mtp { gpu, head, cache, shared, emb, .. } = mt;
                let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
                mtp::Drafter::update(&mut dr, &bus, em, want)
            })?;
        }
        sq.last_mtp = None;
    }
    let dt = tm.elapsed().as_secs_f64();
    let rows: usize = ids.iter().map(|x| x.len()).sum();
    let emitted: usize = ems.iter().map(|x| x.len()).sum();
    merged_prof(
        slots.len(),
        rows,
        emitted,
        [
            t_sel,
            e.multi_host_s(),
            e.multi_gpu_s(),
            t_pass,
            t_pick - t_pass,
            t_commit - t_pick,
            dt - t_commit,
            head_gpu,
            e.multi_host_in_s(),
        ],
    );
    for (j, &q) in slots.iter().enumerate() {
        let mut looped = false;
        for &tok in &ems[j] {
            e.penalty_add_slot(q, tok);
            looped = looped || (!eos.contains(&tok) && e.looped_slot(q).is_some());
            let _ = ev.send(Ev::Seq(q, GenEvent::Token(tok)));
        }
        let t = sq.tasks[q].as_mut().unwrap();
        let tok = *ems[j].last().unwrap();
        t.end.n_gen += ems[j].len();
        t.phase = Phase::Decode { cur: tok, dlast: next[j] };
        t.prof.1 += 1;
        t.prof.3 += dt;
        let done = looped || eos.contains(&tok) || t.end.n_gen >= t.max_new as usize;
        if looped && !eos.contains(&tok) {
            t.end.reason = EndReason::Loop;
        }
        let g = gi[j];
        out[g] = Some(if done {
            let mut t = sq.tasks[q].take().unwrap();
            select(e, m, sq, q)?;
            let end = finish(e, &mut t);
            RunOut::Done(end)
        } else {
            RunOut::Yield
        });
    }
    Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect())
}

fn decode_unit(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs, t: &mut Task, ev: &Sender<Ev>) -> Result<Unit> {
    let Phase::Decode { cur, dlast } = t.phase else { unreachable!() };
    if !reserve(e, m, e.pos + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + UNIT_MARGIN));
    }
    let slot = e.selected();
    let eos = [e.cfg.eos as u32, 248046];
    if t.mtp {
        let mt = m.as_mut().unwrap();
        let Mtp { gpu, head, cache, shared, emb, k, rev } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        // a chained draft continues the head's output bus of this sequence's last pass: only right after it
        let chain = sq.last_mtp == Some(slot);
        dr.set_last_row(if chain { t.last_row } else { None });
        let k = if chain { *k } else { 1 };
        let greedy = t.s.temperature <= 0.0;
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy };
        let left = t.max_new as usize - t.end.n_gen;
        let c = match dlast {
            Some(d1) => mtp::cycle::cycle(e, &mut dr, cur, d1, k, left, &mut pol, &mut t.st)?,
            None => {
                // after merged passes (no draft): one cycle without drafts; its MTP update yields the next draft
                let g = mtp::SpecBase::verify(e, &[cur])?;
                let tok = pol.row(e, 0, g[0], None).unwrap_or(g[0]);
                mtp::SpecBase::commit(e, &[cur], 1)?;
                let end = mtp::SpecBase::is_eos(e, tok) || left <= 1;
                let d = mtp::Drafter::update(&mut dr, e, &[tok], !end)?;
                mtp::CycleOut { emitted: vec![tok], next_draft: d }
            }
        };
        t.last_row = dr.last_row();
        sq.last_mtp = Some(slot);
        // a loop found inside the cycle's tokens ends the generation after all of them (the engine state holds
        // them: live = ids + generated[..-1] stays true)
        let mut looped = false;
        for &tok in &c.emitted {
            e.penalty_add(tok);
            let _ = ev.send(Ev::E(GenEvent::Token(tok)));
            looped = looped || loop_found(e);
        }
        t.end.n_gen += c.emitted.len();
        let cur = *c.emitted.last().unwrap();
        t.phase = Phase::Decode { cur, dlast: c.next_draft };
        if looped && !eos.contains(&cur) {
            t.end.reason = EndReason::Loop;
            return Ok(Unit::Done);
        }
        if c.next_draft.is_none() || t.end.n_gen >= t.max_new as usize || eos.contains(&cur) {
            return Ok(Unit::Done);
        }
        return Ok(Unit::More);
    }
    if let Some(k) = t.mask.as_mut() {
        k.push(cur);
        e.mask_set(k.allowed());
    }
    let st = e.step(cur)?;
    let tok = if t.s.temperature <= 0.0 {
        st.token
    } else {
        let i = sample(&e.logits(), &t.s, &mut t.rng);
        e.vocab_map[i] as u32
    };
    e.penalty_add(tok);
    t.end.n_gen += 1;
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    t.phase = Phase::Decode { cur: tok, dlast: None };
    if !eos.contains(&tok) && loop_found(e) {
        t.end.reason = EndReason::Loop;
        return Ok(Unit::Done);
    }
    if eos.contains(&tok) || t.end.n_gen >= t.max_new as usize {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

/// The repetition guard of a generation: none in a constrained one (JSON repeats its keys, and an array such as
/// `[true, true, ...]` is a pattern repeated on purpose: a loop stop would cut it into invalid JSON).
fn repeat_of(r: Repeat, masked: bool) -> Repeat {
    if masked {
        Repeat { multiplier: 0.0, loop_stop: 0, ..r }
    } else {
        r
    }
}

/// The loop stop (engine/repeat.rs) after an emitted token: logs the pattern's length.
fn loop_found(e: &Engine) -> bool {
    let Some(d) = e.looped() else { return false };
    eprintln!("loop stop: the response ends in a {d}");
    true
}

fn snap_cache(c: &MtpCache) -> MtpSnap {
    let mut kv = Vec::new();
    let row = c.kv.row_bytes();
    let pt = c.pages();
    for b in [&c.kc, &c.vc] {
        for h in 0..MTP_NKV {
            let v = crate::engine::seq::gather_rows(b, h, c.cap, row, &pt, crate::kv::page_tokens(), 0, c.offset);
            kv.push(crate::mlock::LockedBytes::new(v, crate::mlock::Kind::Snapshot));
        }
    }
    MtpSnap { offset: c.offset, kv }
}

/// Token choice of a speculative cycle: greedy (accept a draft iff it is the base's greedy token: output identical
/// to plain greedy decoding) or speculative sampling with deterministic drafts (accept draft d with probability p(d)
/// under the target distribution p of the row; on rejection sample from p with d removed, renormalised; the bonus
/// row samples from p): every emitted token is distributed exactly as plain sampling from p. With a presence penalty
/// the verify row m's logits (and greedy token) already include it, for the tokens emitted before the cycle plus the
/// drafts of rows 1..=m (engine/penalty.rs): p is the penalized distribution plain decoding would use.
struct Pick<'a> {
    s: &'a Sampling,
    rng: &'a mut Rng,
    rev: &'a [i32],
    greedy: bool,
}

/// One row of speculative sampling over the distribution (cand, p) (from [`dist`]): with a draft index `d`, accept
/// it with probability p(d) (`None`), otherwise return a sample from p with d removed (renormalised); without a
/// draft, a sample from p. Emitted tokens are distributed exactly as p.
fn spec_pick(cand: &[(f32, usize)], p: &[f64], draft: Option<usize>, rng: &mut Rng) -> Option<usize> {
    let pd = draft.and_then(|x| cand.iter().position(|c| c.1 == x)).map(|j| p[j]).unwrap_or(0.0);
    if draft.is_some() && rng.f64() < pd {
        return None;
    }
    let mut u = rng.f64() * (1.0 - pd);
    let mut last = None;
    for (j, &x) in p.iter().enumerate() {
        // probability 0 (banned / masked: -inf logits) is never picked, not even by the rounding fallback
        if Some(cand[j].1) == draft || x == 0.0 {
            continue;
        }
        last = Some(cand[j].1);
        if u < x {
            return last;
        }
        u -= x;
    }
    last.or(Some(cand[0].1))
}

/// What [`Pick`] reads from the base: the vocabulary-A logits (presence penalty included) of the first token after
/// a prefill and of each verify row, and the token id of a vocabulary-A index.
trait RowLogits {
    fn first_logits(&self) -> Vec<f32>;
    fn row_logits(&self, row: usize) -> Vec<f32>;
    fn token(&self, index: usize) -> u32;
}

impl RowLogits for Engine {
    fn first_logits(&self) -> Vec<f32> {
        let row = self.spec_bus().map(|b| b.rows.saturating_sub(1)).unwrap_or(0);
        self.spec_logits(row)
    }
    fn row_logits(&self, row: usize) -> Vec<f32> {
        self.spec_logits(row)
    }
    fn token(&self, index: usize) -> u32 {
        self.vocab_map[index] as u32
    }
}

impl<B: RowLogits> Policy<B> for Pick<'_> {
    fn first(&mut self, base: &B, greedy: u32) -> u32 {
        if self.greedy {
            return greedy;
        }
        let (cand, p) = dist(&base.first_logits(), self.s);
        base.token(spec_pick(&cand, &p, None, self.rng).unwrap())
    }
    fn row(&mut self, base: &B, row: usize, greedy: u32, draft: Option<u32>) -> Option<u32> {
        if self.greedy {
            return if draft == Some(greedy) { None } else { Some(greedy) };
        }
        let (cand, p) = dist(&base.row_logits(row), self.s);
        self.row_dist(&cand, &p, draft, |i| base.token(i))
    }
}

impl Pick<'_> {
    /// [`Policy::row`] (sampling) over the row's distribution from [`dist`], computed beforehand.
    fn row_dist(
        &mut self,
        cand: &[(f32, usize)],
        p: &[f64],
        draft: Option<u32>,
        token: impl Fn(usize) -> u32,
    ) -> Option<u32> {
        // a draft outside vocabulary A has probability 0: always rejected (then sampled from p)
        let di = draft.map(|d| self.rev.get(d as usize).copied().unwrap_or(-1));
        match di {
            Some(x) if x < 0 => Some(token(spec_pick(cand, p, None, self.rng).unwrap())),
            _ => spec_pick(cand, p, di.map(|x| x as usize), self.rng).map(token),
        }
    }
}

/// The sampling distribution over vocabulary-A logits (temperature, top-k, top-p): candidates (scaled logit, index)
/// in descending order when truncated, and their probabilities (sum 1).
fn dist(logits: &[f32], s: &Sampling) -> (Vec<(f32, usize)>, Vec<f64>) {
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
        // keep the smallest prefix whose mass reaches top_p (always the first)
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

/// temperature / top-k / top-p sampling over vocabulary-A logits; returns the logit index.
fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> usize {
    let (cand, p) = dist(logits, s);
    let mut u = rng.f64();
    for (j, &x) in p.iter().enumerate() {
        if u < x {
            return cand[j].1;
        }
        u -= x;
    }
    // rounding: the last candidate of probability > 0 (banned / masked ones have 0)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// speculative sampling with a deterministic draft reproduces the target distribution
    #[test]
    fn spec_pick_matches_target() {
        let logits = [2.0f32, 1.0, 0.5, -1.0, 0.0];
        let s = Sampling {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 4,
            presence_penalty: 0.0,
            script_penalty: 0.0,
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        };
        let (cand, p) = dist(&logits, &s);
        let mut rng = Rng::new(1);
        for draft in [0usize, 2, 3] {
            let n = 400_000;
            let mut hist = vec![0usize; logits.len()];
            for _ in 0..n {
                let t = spec_pick(&cand, &p, Some(draft), &mut rng).unwrap_or(draft);
                hist[t] += 1;
            }
            for (j, c) in cand.iter().enumerate() {
                let emp = hist[c.1] as f64 / n as f64;
                assert!((emp - p[j]).abs() < 4e-3, "draft {draft} token {}: {emp} vs {}", c.1, p[j]);
            }
            let outside: usize = (0..logits.len()).filter(|i| !cand.iter().any(|c| c.1 == *i)).map(|i| hist[i]).sum();
            assert_eq!(outside, 0);
        }
    }

    // ------------------------------------------------------------------ presence penalty: MTP vs plain decoding
    //
    // A toy base model over V tokens (vocabulary A = token ids) whose logits depend on the last token, with the
    // presence penalty applied exactly as the engine applies it (engine/penalty.rs): `gen` is the bitmap (tokens
    // recorded through `add`, i.e. Engine::penalty_add after every emitted token), and verify row m also penalizes
    // the drafts ids[1..=m] (Engine's SpecBase::verify). Drafts come from a deterministic toy drafter. The emitted
    // sequences of `mtp::cycle` + `Pick` must follow the distribution of plain penalized sampling.
    //
    // The script-switch penalty too: token t has the text TEXT[t]; the toy keeps the text state of the emitted tokens
    // (engine/script.rs, fed like Engine::penalty_add) and row m of a verify pass takes its flag from
    // `Script::row_flags` over the drafts (as Engine::penalty_drafts), plain decoding from the state itself.

    use crate::engine::repeat::History;
    use crate::engine::script::Script;
    use crate::mtp::cycle::{BusView, Drafter, SpecBase};
    use crate::mtp::SpecStats;

    const V: usize = 5;
    /// token texts: Hangul, a Latin word, punctuation, an opening bracket, a Latin letter
    const TEXT: [&str; V] = ["가", " go", "·", "(", "b"];

    /// the script-switch penalty `b` on the Latin-initial tokens when `flag` is set
    fn latin(mut l: Vec<f32>, flag: bool, b: f32) -> Vec<f32> {
        for (t, x) in l.iter_mut().enumerate() {
            if flag && crate::engine::script::latin_initial(TEXT[t].as_bytes()) {
                *x -= b;
            }
        }
        l
    }

    /// banned tokens: -inf (the once token when `hit`: generated before the row)
    fn banned(mut l: Vec<f32>, ban: &Ban, hit: bool) -> Vec<f32> {
        for (t, x) in l.iter_mut().enumerate() {
            if ban.ids.contains(&(t as u32)) || (hit && ban.once == Some(t as u32)) {
                *x = f32::NEG_INFINITY;
            }
        }
        l
    }

    /// the DRY penalty of a row: its (token, amount) list (engine/repeat.rs, as Engine::penalty_drafts writes it)
    fn dry(mut l: Vec<f32>, list: &[(u32, f32)]) -> Vec<f32> {
        for &(t, a) in list {
            l[t as usize] -= a;
        }
        l
    }

    fn history_of(seq: &[u32]) -> History {
        let mut h = History::default();
        seq.iter().for_each(|&t| h.push(t, TEXT[t as usize].as_bytes()));
        h
    }

    fn script_of(seq: &[u32]) -> Script {
        let mut s = Script::default();
        seq.iter().for_each(|&t| s.push(TEXT[t as usize].as_bytes()));
        s
    }

    thread_local! {
        /// logit bonus of repeating the last token (the DRY test raises it: loops become likely)
        static SELF_BONUS: std::cell::Cell<f32> = const { std::cell::Cell::new(1.5) };
    }

    fn toy_logits(last: u32) -> [f32; V] {
        let mut l = [0f32; V];
        let bonus = SELF_BONUS.with(|b| b.get());
        for (t, x) in l.iter_mut().enumerate() {
            // a peaked, last-token dependent distribution: repeats are likely without a penalty
            *x = ((t as u32 * 7 + last * 3) % 5) as f32 * 0.9 + if t as u32 == last { bonus } else { 0.0 };
        }
        l
    }

    fn penalized(last: u32, gen: &[bool; V], extra: &[u32], p: f32) -> Vec<f32> {
        let mut l = toy_logits(last).to_vec();
        for (t, x) in l.iter_mut().enumerate() {
            if gen[t] || extra.contains(&(t as u32)) {
                *x -= p;
            }
        }
        l
    }

    fn argmax(l: &[f32]) -> u32 {
        let mut b = 0;
        for (i, &x) in l.iter().enumerate() {
            if x > l[b] {
                b = i;
            }
        }
        b as u32
    }

    struct Toy {
        p: f32,
        gen: [bool; V],
        /// logits of the first token (after prefill) or of the verify rows
        rows: Vec<Vec<f32>>,
        /// script-switch penalty and the text state of the emitted tokens
        b: f32,
        script: Script,
        /// banned tokens; the once token was emitted
        ban: Ban,
        once_done: bool,
        /// repetition guard and the response history
        rep: Repeat,
        hist: History,
    }

    impl Toy {
        fn add(&mut self, t: u32) {
            self.hist.push(t, TEXT[t as usize].as_bytes());
            self.gen[t as usize] = true;
            self.script.push(TEXT[t as usize].as_bytes());
            self.once_done |= self.ban.once == Some(t);
        }

        /// the once token is banned in a row conditioned on `drafts` (Engine::penalty_drafts)
        fn once_hit(&self, drafts: &[u32]) -> bool {
            self.once_done || self.ban.once.is_some_and(|o| drafts.contains(&o))
        }

        /// the DRY list of a row conditioned on `drafts`
        fn dry_list(&self, drafts: &[u32]) -> Vec<(u32, f32)> {
            let d: Vec<(u32, &[u8])> = drafts.iter().map(|&t| (t, TEXT[t as usize].as_bytes())).collect();
            self.hist.penalties(&self.rep, &d)
        }
    }

    impl SpecBase for Toy {
        fn is_eos(&self, _: u32) -> bool {
            false
        }
        fn chunk(&self) -> usize {
            64
        }
        fn prefill(&mut self, ids: &[u32], last: bool) -> crate::gpu::Result<Option<u32>> {
            // prompt: nothing generated yet
            let l = penalized(*ids.last().unwrap(), &self.gen, &[], self.p);
            let l = dry(latin(l, self.script.penalize(), self.b), &self.dry_list(&[]));
            self.rows = vec![banned(l, &self.ban, self.once_done)];
            Ok(last.then(|| argmax(&self.rows[0])))
        }
        fn verify(&mut self, ids: &[u32]) -> crate::gpu::Result<Vec<u32>> {
            let flags: [bool; 8] = self.script.row_flags(ids[1..].iter().map(|&d| TEXT[d as usize].as_bytes()));
            self.rows = (0..ids.len())
                .map(|m| {
                    let l = latin(penalized(ids[m], &self.gen, &ids[1..=m], self.p), flags[m], self.b);
                    banned(dry(l, &self.dry_list(&ids[1..=m])), &self.ban, self.once_hit(&ids[1..=m]))
                })
                .collect();
            Ok(self.rows.iter().map(|r| argmax(r)).collect())
        }
        fn commit(&mut self, _: &[u32], _: usize) -> crate::gpu::Result<()> {
            Ok(())
        }
        fn bus(&self) -> Option<BusView<'_>> {
            None
        }
    }

    impl RowLogits for Toy {
        fn first_logits(&self) -> Vec<f32> {
            self.rows[0].clone()
        }
        fn row_logits(&self, row: usize) -> Vec<f32> {
            self.rows[row].clone()
        }
        fn token(&self, index: usize) -> u32 {
            index as u32
        }
    }

    /// deterministic drafts that are often, but not always, the likely token
    struct ToyDrafter {
        last: Option<u32>,
    }

    fn toy_draft(t: u32) -> u32 {
        (t * 2 + 1) % V as u32
    }

    impl Drafter<Toy> for ToyDrafter {
        fn update(&mut self, _: &Toy, next: &[u32], draft: bool) -> crate::gpu::Result<Option<u32>> {
            self.last = next.last().copied();
            Ok(if draft { Some(toy_draft(self.last.unwrap())) } else { None })
        }
        fn chain(&mut self, token: u32) -> crate::gpu::Result<u32> {
            Ok(toy_draft(token))
        }
        fn offset(&self) -> usize {
            0
        }
        fn rewind(&mut self, _: usize) {}
    }

    /// `n` tokens after `prompt`: plain decoding (k = 0) or MTP cycles with k drafts, as `gen` drives them.
    fn toy_generate(s: &Sampling, k: usize, prompt: &[u32], n: usize, rng: &mut Rng) -> Vec<u32> {
        let rev: Vec<i32> = (0..V as i32).collect();
        let mut base = Toy {
            p: s.presence_penalty,
            gen: [false; V],
            rows: vec![],
            b: s.script_penalty,
            script: Script::default(),
            ban: s.ban.clone(),
            once_done: false,
            rep: s.repeat,
            hist: History::default(),
        };
        let greedy = s.temperature <= 0.0;
        if k == 0 {
            let mut out = Vec::new();
            let l = latin(penalized(*prompt.last().unwrap(), &base.gen, &[], base.p), false, base.b);
            let mut l = banned(l, &base.ban, false);
            loop {
                let t = if greedy { argmax(&l) } else { sample(&l, s, rng) as u32 };
                base.add(t);
                out.push(t);
                if out.len() == n {
                    return out;
                }
                l = latin(penalized(t, &base.gen, &[], base.p), base.script.penalize(), base.b);
                l = banned(dry(l, &base.dry_list(&[])), &base.ban, base.once_done);
            }
        }
        let mut dr = ToyDrafter { last: None };
        let mut pol = Pick { s, rng, rev: &rev, greedy };
        let (g0, mut d) = crate::mtp::cycle::prefill(&mut base, &mut dr, prompt, &mut pol, &mut |_, _| {}, &|| false)
            .unwrap()
            .unwrap();
        base.add(g0);
        let mut out = vec![g0];
        let mut st = SpecStats::default();
        while out.len() < n {
            let c = crate::mtp::cycle::cycle(
                &mut base,
                &mut dr,
                *out.last().unwrap(),
                d,
                k,
                n - out.len(),
                &mut pol,
                &mut st,
            )
            .unwrap();
            for &t in &c.emitted {
                base.add(t);
                out.push(t);
            }
            match c.next_draft {
                Some(x) => d = x,
                None => break,
            }
        }
        out
    }

    /// exact probability of every sequence of `n` tokens under plain penalized sampling
    fn exact_seq_probs(s: &Sampling, prompt: u32, n: usize) -> HashMap<Vec<u32>, f64> {
        let mut cur: Vec<(Vec<u32>, f64)> = vec![(vec![], 1.0)];
        for _ in 0..n {
            let mut next = Vec::new();
            for (seq, pr) in cur {
                let mut gen = [false; V];
                seq.iter().for_each(|&t| gen[t as usize] = true);
                let last = seq.last().copied().unwrap_or(prompt);
                let l = penalized(last, &gen, &[], s.presence_penalty);
                let l = latin(l, script_of(&seq).penalize(), s.script_penalty);
                let l = dry(l, &history_of(&seq).penalties(&s.repeat, &[]));
                let (cand, p) = dist(&banned(l, &s.ban, s.ban.once.is_some_and(|o| seq.contains(&o))), s);
                for (c, q) in cand.iter().zip(&p) {
                    let mut sq = seq.clone();
                    sq.push(c.1 as u32);
                    next.push((sq, pr * q));
                }
            }
            cur = next;
        }
        cur.into_iter().collect()
    }

    #[test]
    fn mtp_sampling_with_presence_penalty_matches_plain() {
        let n = 4;
        let trials = 200_000;
        for s in [
            Sampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 1.5,
                script_penalty: 0.0,
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            },
            Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 2.0,
                script_penalty: 0.0,
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            },
        ] {
            let exact = exact_seq_probs(&s, 0, n);
            for k in [0usize, 1, 2] {
                let mut rng = Rng::new(42 + k as u64);
                let mut hist: HashMap<Vec<u32>, usize> = HashMap::new();
                for _ in 0..trials {
                    *hist.entry(toy_generate(&s, k, &[3, 0], n, &mut rng)).or_default() += 1;
                }
                for (seq, c) in &hist {
                    assert!(exact.contains_key(seq), "k={k}: impossible sequence {seq:?}");
                    let _ = c;
                }
                let mut worst = 0f64;
                for (seq, &p) in &exact {
                    let emp = hist.get(seq).copied().unwrap_or(0) as f64 / trials as f64;
                    let sd = (p * (1.0 - p) / trials as f64).sqrt();
                    let z = (emp - p).abs() / sd.max(1e-9);
                    worst = worst.max(z);
                    assert!((emp - p).abs() <= 5.0 * sd + 2e-4, "{s:?} k={k} {seq:?}: {emp} vs {p}");
                }
                eprintln!("presence {} k={k}: {} sequences, worst |z| {worst:.2}", s.presence_penalty, exact.len());
            }
        }
    }

    #[test]
    fn mtp_sampling_with_script_penalty_matches_plain() {
        let n = 4;
        let trials = 200_000;
        for s in [
            Sampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 0.0,
                script_penalty: 2.0,
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            },
            Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 1.5,
                script_penalty: 1.0,
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            },
        ] {
            let exact = exact_seq_probs(&s, 0, n);
            for k in [0usize, 1, 2] {
                let mut rng = Rng::new(7 + k as u64);
                let mut hist: HashMap<Vec<u32>, usize> = HashMap::new();
                for _ in 0..trials {
                    *hist.entry(toy_generate(&s, k, &[3, 0], n, &mut rng)).or_default() += 1;
                }
                assert!(hist.keys().all(|q| exact.contains_key(q)), "k={k}: impossible sequence");
                for (seq, &p) in &exact {
                    let emp = hist.get(seq).copied().unwrap_or(0) as f64 / trials as f64;
                    let sd = (p * (1.0 - p) / trials as f64).sqrt();
                    assert!((emp - p).abs() <= 5.0 * sd + 2e-4, "{s:?} k={k} {seq:?}: {emp} vs {p}");
                }
            }
            // and the penalty matters: Latin tokens where the flag is set are rarer than without it (the drafts
            // after "가" are " go": the flag changes inside verify passes)
            let s0 = Sampling { script_penalty: 0.0, ..s.clone() };
            let switch = |e: &HashMap<Vec<u32>, f64>| -> f64 {
                let hit = |q: &[u32]| {
                    (1..q.len()).any(|i| {
                        script_of(&q[..i]).penalize()
                            && crate::engine::script::latin_initial(TEXT[q[i] as usize].as_bytes())
                    })
                };
                e.iter().filter(|(q, _)| hit(q)).map(|x| x.1).sum()
            };
            let (a, b) = (switch(&exact), switch(&exact_seq_probs(&s0, 0, n)));
            eprintln!("script {}: P(a switch to Latin) {a:.4} vs {b:.4} without the penalty", s.script_penalty);
            assert!(b > 0.01 && a < 0.75 * b);
        }
    }

    #[test]
    fn mtp_greedy_with_script_penalty_matches_plain() {
        for b in [0.0f32, 0.5, 2.0, 3.0] {
            for p in [0.0f32, 1.5] {
                let s = Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    presence_penalty: p,
                    script_penalty: b,
                    ban: Ban::default(),
                    repeat: Repeat::default(),
                    seed: None,
                };
                for prompt in [[1u32, 2], [3, 0], [2, 4]] {
                    let want = toy_generate(&s, 0, &prompt, 12, &mut Rng::new(1));
                    for k in [1, 2, 3] {
                        assert_eq!(toy_generate(&s, k, &prompt, 12, &mut Rng::new(1)), want, "b {b} p {p} k={k}");
                    }
                }
            }
        }
    }

    #[test]
    fn mtp_greedy_with_presence_penalty_matches_plain() {
        for p in [0.0f32, 0.5, 1.5, 2.0] {
            let s = Sampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: p,
                script_penalty: 0.0,
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            };
            let want = toy_generate(&s, 0, &[1, 2], 12, &mut Rng::new(1));
            for k in [1, 2, 3] {
                assert_eq!(toy_generate(&s, k, &[1, 2], 12, &mut Rng::new(1)), want, "penalty {p} k={k}");
            }
        }
    }

    /// Banned tokens (token 3 always, token 1 once: banned after it was emitted, also after a draft of it in a verify
    /// pass): MTP sequence distributions equal plain decoding's, no sampled sequence contains a banned token (also in
    /// the rounding fallbacks of `sample` / `spec_pick`), and greedy output is identical with and without MTP.
    #[test]
    fn mtp_with_banned_tokens_matches_plain() {
        let ban = Ban { ids: vec![3], once: Some(1) };
        let ok = |q: &[u32]| !q.contains(&3) && q.iter().filter(|&&t| t == 1).count() <= 1;
        let n = 4;
        let trials = 200_000;
        for s in [
            Sampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 0.0,
                script_penalty: 0.0,
                ban: ban.clone(),
                repeat: Repeat::default(),
                seed: None,
            },
            Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 1.5,
                script_penalty: 1.0,
                ban: ban.clone(),
                repeat: Repeat::default(),
                seed: None,
            },
        ] {
            let exact = exact_seq_probs(&s, 0, n);
            assert!(exact.iter().all(|(q, &p)| p == 0.0 || ok(q)), "a banned token with probability > 0");
            for k in [0usize, 1, 2] {
                let mut rng = Rng::new(17 + k as u64);
                let mut hist: HashMap<Vec<u32>, usize> = HashMap::new();
                for _ in 0..trials {
                    *hist.entry(toy_generate(&s, k, &[3, 0], n, &mut rng)).or_default() += 1;
                }
                assert!(hist.keys().all(|q| ok(q)), "k={k}: a banned token");
                for (seq, &p) in &exact {
                    let emp = hist.get(seq).copied().unwrap_or(0) as f64 / trials as f64;
                    let sd = (p * (1.0 - p) / trials as f64).sqrt();
                    assert!((emp - p).abs() <= 5.0 * sd + 2e-4, "{s:?} k={k} {seq:?}: {emp} vs {p}");
                }
            }
            // without the ban the toy does produce these tokens (drafts of them too: 0 -> 1 -> 3)
            let free = exact_seq_probs(&Sampling { ban: Ban::default(), ..s.clone() }, 0, n);
            let bad: f64 = free.iter().filter(|(q, _)| !ok(q)).map(|x| x.1).sum();
            assert!(bad > 0.1, "{bad}");
        }
        for p in [0.0f32, 1.5] {
            let s = Sampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: p,
                script_penalty: 0.0,
                ban: ban.clone(),
                repeat: Repeat::default(),
                seed: None,
            };
            for prompt in [[1u32, 2], [3, 0], [2, 4], [0, 1]] {
                let want = toy_generate(&s, 0, &prompt, 12, &mut Rng::new(1));
                assert!(ok(&want), "{want:?}");
                for k in [1, 2, 3] {
                    assert_eq!(toy_generate(&s, k, &prompt, 12, &mut Rng::new(1)), want, "p {p} k={k}");
                }
            }
        }
    }

    /// The DRY penalty (engine/repeat.rs): verify row m's list is computed from the response plus the drafts d1..dm,
    /// so MTP sequence distributions (k = 1, 2) equal plain decoding's (k = 0) and greedy output is identical for
    /// k = 1..3; the toy's peaked, last-token dependent logits repeat short patterns, which the penalty makes rarer.
    #[test]
    fn mtp_with_dry_penalty_matches_plain() {
        // the DRY penalty only acts on loops ("X X X"): make them likely
        SELF_BONUS.with(|b| b.set(3.0));
        let trials = 200_000;
        let strong = Repeat { multiplier: 1.5, base: 2.0, allowed_len: 1, loop_stop: 0 };
        let dflt = Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };
        let two = Repeat { multiplier: 3.0, base: 2.0, allowed_len: 2, loop_stop: 0 };
        let mk = |t: f32, p: f32, b: f32, repeat: Repeat| Sampling {
            temperature: t,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: p,
            script_penalty: b,
            ban: Ban::default(),
            repeat,
            seed: None,
        };
        // (sampling, tokens, the penalty visibly changes the distribution)
        for (s, n, matters) in [
            (
                Sampling {
                    temperature: 0.7,
                    top_p: 0.8,
                    top_k: 20,
                    presence_penalty: 0.0,
                    script_penalty: 0.0,
                    ban: Ban::default(),
                    repeat: strong,
                    seed: None,
                },
                5,
                true,
            ),
            (
                Sampling {
                    temperature: 1.0,
                    top_p: 1.0,
                    top_k: 0,
                    presence_penalty: 0.5,
                    script_penalty: 1.0,
                    ban: Ban { ids: vec![], once: Some(2) },
                    repeat: dflt,
                    seed: None,
                },
                5,
                false,
            ),
            (mk(1.0, 0.0, 0.0, two), 6, true),
        ] {
            let exact = exact_seq_probs(&s, 0, n);
            for k in [0usize, 1, 2] {
                let mut rng = Rng::new(27 + k as u64);
                let mut hist: HashMap<Vec<u32>, usize> = HashMap::new();
                for _ in 0..trials {
                    *hist.entry(toy_generate(&s, k, &[3, 0], n, &mut rng)).or_default() += 1;
                }
                assert!(hist.keys().all(|q| exact.contains_key(q)), "k={k}: impossible sequence");
                for (seq, &p) in &exact {
                    let emp = hist.get(seq).copied().unwrap_or(0) as f64 / trials as f64;
                    let sd = (p * (1.0 - p) / trials as f64).sqrt();
                    assert!((emp - p).abs() <= 5.0 * sd + 2e-4, "{s:?} k={k} {seq:?}: {emp} vs {p}");
                }
            }
            // the penalty matters: sequences with a penalized continuation are rarer than without it
            let off = exact_seq_probs(&Sampling { repeat: Repeat::default(), ..s.clone() }, 0, n);
            let hit = |e: &HashMap<Vec<u32>, f64>| -> f64 {
                let pen = |q: &[u32]| {
                    (1..q.len()).any(|i| history_of(&q[..i]).penalties(&s.repeat, &[]).iter().any(|x| x.0 == q[i]))
                };
                e.iter().filter(|(q, _)| pen(q)).map(|x| x.1).sum()
            };
            let (a, b) = (hit(&exact), hit(&off));
            eprintln!("dry {:?}: P(a penalized continuation) {a:.4} vs {b:.4} without", s.repeat);
            assert!(!matters || (b > 0.01 && a < 0.8 * b));
        }
        for r in [strong, Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 0 }] {
            for p in [0.0f32, 1.5] {
                let s = Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    presence_penalty: p,
                    script_penalty: 0.0,
                    ban: Ban::default(),
                    repeat: r,
                    seed: None,
                };
                for prompt in [[1u32, 2], [3, 0], [2, 4], [0, 1]] {
                    let want = toy_generate(&s, 0, &prompt, 16, &mut Rng::new(1));
                    for k in [1, 2, 3] {
                        assert_eq!(toy_generate(&s, k, &prompt, 16, &mut Rng::new(1)), want, "{r:?} p {p} k={k}");
                    }
                }
            }
        }
    }

    /// structured outputs: neither the DRY penalty nor the loop stop (`[true, true, ...]` is valid JSON)
    #[test]
    fn constrained_generations_have_no_repetition_guard() {
        let r = Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };
        assert_eq!(repeat_of(r, false), r);
        assert!(!repeat_of(r, true).on());
    }

    /// presence penalty 0: the sampled tokens are the unpenalized ones (seeded)
    #[test]
    fn presence_penalty_zero_is_identity() {
        let s0 = Sampling {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 3,
            presence_penalty: 0.0,
            script_penalty: 0.0,
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        };
        let gen = [true; V];
        for last in 0..V as u32 {
            assert_eq!(penalized(last, &gen, &[1, 2], 0.0), toy_logits(last).to_vec());
        }
        let a = toy_generate(&s0, 0, &[4], 50, &mut Rng::new(9));
        let mut rng = Rng::new(9);
        let mut last = 4;
        let b: Vec<u32> = (0..50)
            .map(|_| {
                last = sample(&toy_logits(last), &s0, &mut rng) as u32;
                last
            })
            .collect();
        assert_eq!(a, b);
    }
}
