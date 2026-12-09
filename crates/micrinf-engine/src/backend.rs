//! micrinf-server's `Backend` contract on the in-process Metal engine.
//!
//! The engine lives on a dedicated thread (Metal objects never leave it); [`MetalBackend`] only sends commands, so it
//! is `Send` as the server's `Backend` trait requires. The types mirror `micrinf_server::backend` one to one, so the
//! server-side adapter is mechanical:
//!
//! ```ignore
//! struct Metal(micrinf_engine::backend::MetalBackend);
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
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Token(u32),
    Progress(usize, usize),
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
}

pub struct MetalBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
}

impl MetalBackend {
    /// Loads the engine on its own thread; returns once it is ready (or failed to load).
    /// With `opts.mtp > 0` the MTP head (mtp/mtp-int8.safetensors) is loaded too and every generation runs
    /// speculative decoding with `opts.mtp` drafts per cycle.
    pub fn spawn(opts: EngineOpts) -> Result<MetalBackend> {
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
        Ok(MetalBackend { tx: Some(tx), thread: Some(thread), cancel })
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

fn restore(e: &mut Engine, m: &mut Option<Mtp>, s: &Snap) {
    e.restore(&s.e);
    if let Some(m) = m.as_mut() {
        let c = &mut m.cache;
        match &s.mtp {
            Some(ms) => {
                let mut it = ms.kv.iter();
                let row = c.kv.row_bytes();
                for b in [&c.kc, &c.vc] {
                    // SAFETY: GPU idle between commands
                    let d = unsafe { b.as_mut_slice::<u8>() };
                    for h in 0..MTP_NKV {
                        let o = h * c.cap * row;
                        let v = it.next().unwrap();
                        d[o..o + v.len()].copy_from_slice(v);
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
                for b in [&c.kc, &c.vc] {
                    // SAFETY: GPU idle between commands
                    let d = unsafe { b.as_mut_slice::<u8>() };
                    for h in 0..MTP_NKV {
                        let o = h * c.cap * row;
                        let v = it.next().unwrap();
                        d[o..o + n * row].copy_from_slice(&v[..n * row]);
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
    let mut snap: Option<Snap> = None;
    let mut rng = Rng::new(0x5eed);
    let mut warm = KeepWarm::new();
    let mut pin = PinRetry::new();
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
            Cmd::Gen { from, ids, max_new, sampling, mut mask, checkpoints, events } => {
                warm.active();
                cancel.store(false, Ordering::SeqCst);
                // a panic (a bug, or a failed allocation reported as one) fails this generation, not the engine thread
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gen(
                        &mut e,
                        &mut m,
                        &mut snap,
                        &mut cps,
                        &checkpoints,
                        &mut rng,
                        from,
                        &ids,
                        max_new,
                        &sampling,
                        &mut mask,
                        &events,
                        &cancel,
                    )
                }))
                .unwrap_or_else(|p| {
                    let msg =
                        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                    Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
                });
                e.mask_set(None);
                let _ = events.send(Ev::Done(r));
                warm.active();
            }
            Cmd::Save(n, tx) => {
                slots.insert(n, snapshot(&e, &m));
                let _ = tx.send(Ok(()));
            }
            Cmd::Load(n, tx) => {
                let r = match slots.get(&n) {
                    Some(s) => {
                        restore(&mut e, &mut m, s);
                        Ok(())
                    }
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
                let r = match cps.get(&n) {
                    None => Err(Error(format!("no such checkpoint {n}"))),
                    Some(cp) => {
                        let src = match &kv {
                            KvSource::Live => Ok(None),
                            KvSource::Slot(s) => {
                                slots.get(s).map(Some).ok_or_else(|| Error(format!("no such slot {s}")))
                            }
                            KvSource::Snap => snap.as_ref().map(Some).ok_or_else(|| Error("no snapshot".into())),
                        };
                        src.and_then(|src| restore_checkpoint(&mut e, &mut m, cp, src))
                    }
                };
                let _ = tx.send(r);
            }
            Cmd::Reset(tx) => {
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
                snap = None;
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
                    if snap.as_ref().is_some_and(|s| s.e.pos > capacity) {
                        snap = None;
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
        let r = mt.head.set_capacity(&mt.gpu, cap).and_then(|_| mt.cache.resize(&mt.gpu, cap));
        if let Err(err) = r {
            let back = mt.head.set_capacity(&mt.gpu, old).and_then(|_| mt.cache.resize(&mt.gpu, old));
            if let Err(e2) = back.and_then(|_| e.resize(old).map(|_| ())) {
                panic!("context resize to {cap} failed ({err}) and could not be undone ({e2})");
            }
            return Err(err);
        }
        mt.gpu.sync_residency();
    }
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

#[allow(clippy::too_many_arguments)]
fn gen(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    snap: &mut Option<Snap>,
    cps: &mut HashMap<String, Snapshot>,
    checkpoints: &[(usize, String)],
    rng: &mut Rng,
    from: From,
    ids: &[u32],
    max_new: u32,
    s: &Sampling,
    mask: &mut Option<Box<dyn TokenMask>>,
    ev: &Sender<Ev>,
    cancel: &AtomicBool,
) -> Result<End> {
    if max_new == 0 {
        return Err(Error("max_new must be > 0".into()));
    }
    if from == From::Snap {
        match snap.as_ref() {
            Some(sn) => restore(e, m, sn),
            None => {
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
            }
        };
    }
    if e.pos + ids.len() + max_new as usize > e.capacity {
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, e.capacity)));
    }
    if let Some(seed) = s.seed {
        *rng = Rng::new(seed);
    }
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized); no
    // script-switch penalty in constrained generations (JSON values in English after Korean ones are fine)
    e.penalty_reset(s.presence_penalty, if mask.is_some() { 0.0 } else { s.script_penalty });
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, mask.is_some()));
    let cancelled = || cancel.swap(false, Ordering::SeqCst);
    let mut progress = |done: usize, total: usize| {
        if done < total {
            let _ = ev.send(Ev::E(GenEvent::Progress(done, total)));
        }
    };
    let t0 = Instant::now();
    let mut end = End {
        reason: EndReason::Length,
        n_prompt: ids.len(),
        n_gen: 0,
        prefill_s: 0.0,
        decode_s: 0.0,
        context: 0,
        mtp_cycles: 0,
        mtp_drafted: 0,
        mtp_accepted: 0,
        checkpoints: Vec::new(),
    };
    // light checkpoints inside the prompt, in order
    let mut stops: Vec<(usize, &str)> =
        checkpoints.iter().filter(|c| c.0 > 0 && c.0 < ids.len()).map(|c| (c.0, c.1.as_str())).collect();
    stops.sort();
    stops.dedup_by_key(|c| c.0);
    let mut saved: Vec<(String, u64)> = Vec::new();
    let mut save_cp = |e: &Engine, at: usize| {
        if let Some(&(_, name)) = stops.iter().find(|c| c.0 == at) {
            let t = Instant::now();
            let cp = e.snapshot_state();
            let b = cp.bytes();
            cps.insert(name.to_string(), cp);
            eprintln!(
                "checkpoint {name} at position {}: {:.1} MB recurrent state copied in {:.1} ms",
                e.pos,
                b as f64 / 1e6,
                1e3 * t.elapsed().as_secs_f64()
            );
            saved.push((name.to_string(), b));
        }
    };
    let stop_at: Vec<usize> = stops.iter().map(|c| c.0).collect();
    let eos = [e.cfg.eos as u32, 248046];
    if let Some(mt) = m.as_mut().filter(|_| mask.is_none()) {
        // ---------------------------------------------------------------- speculative decoding (MTP)
        if mt.cache.offset != e.pos {
            // MTP rows out of step with live (e.g. a snapshot without MTP rows): restart the draft cache
            mt.cache.offset = mt.cache.offset.min(e.pos);
        }
        let Mtp { gpu, head, cache, shared, emb, k, rev } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        let mut pol = Pick { s, rng, rev, greedy: s.temperature <= 0.0 };
        let first = mtp::cycle::prefill_stops(
            e,
            &mut dr,
            ids,
            &mut pol,
            &mut progress,
            &cancelled,
            &stop_at,
            &mut |b: &mut Engine, at| {
                save_cp(b, at);
                Ok(())
            },
        )?;
        end.checkpoints = std::mem::take(&mut saved);
        end.prefill_s = t0.elapsed().as_secs_f64();
        let Some((g0, mut dlast)) = first else {
            end.reason = EndReason::Cancelled;
            end.context = e.pos;
            return Ok(end);
        };
        // the first token goes out before the snapshot copy (it does not change the engine state)
        e.penalty_add(g0);
        let _ = ev.send(Ev::E(GenEvent::Token(g0)));
        // the old snapshot is freed first: never two host copies of the prefix at once
        *snap = None;
        *snap = Some(Snap { e: e.snapshot(), mtp: Some(snap_cache(dr.cache)) });
        let t1 = Instant::now();
        let mut st = SpecStats::default();
        end.n_gen = 1;
        let mut cur = g0;
        while end.n_gen < max_new as usize && !eos.contains(&cur) {
            if cancelled() {
                end.reason = EndReason::Cancelled;
                break;
            }
            let c = mtp::cycle::cycle(e, &mut dr, cur, dlast, *k, max_new as usize - end.n_gen, &mut pol, &mut st)?;
            // a loop found inside the cycle's tokens ends the generation after all of them (the engine state holds
            // them: live = ids + generated[..-1] stays true)
            let mut looped = false;
            for &t in &c.emitted {
                e.penalty_add(t);
                let _ = ev.send(Ev::E(GenEvent::Token(t)));
                looped = looped || loop_found(e);
            }
            end.n_gen += c.emitted.len();
            cur = *c.emitted.last().unwrap();
            if looped && !eos.contains(&cur) {
                end.reason = EndReason::Loop;
                break;
            }
            match c.next_draft {
                Some(d) => dlast = d,
                None => break,
            }
        }
        if end.reason == EndReason::Length && eos.contains(&cur) {
            end.reason = EndReason::Eos;
        }
        end.decode_s = t1.elapsed().as_secs_f64();
        end.mtp_cycles = st.cycles;
        end.mtp_drafted = st.drafted;
        end.mtp_accepted = st.accepted;
        end.context = e.pos;
        return Ok(end);
    }
    // -------------------------------------------------------------------- plain decode steps
    // (a masked generation with MTP loaded too: its MTP cache then misses these rows, which only makes later drafts
    // of this conversation less likely to be accepted)
    let mut next_mask = |e: &mut Engine, tok: Option<u32>| {
        if let Some(k) = mask.as_mut() {
            if let Some(t) = tok {
                k.push(t);
            }
            e.mask_set(k.allowed());
        }
    };
    next_mask(e, None);
    // chunked prefill (decode steps for <= 4 tokens), in pieces ending at the checkpoints; progress after every chunk
    // but the last
    let mut piece0 = 0;
    let mut last_st = None;
    for at in stop_at.iter().copied().chain([ids.len()]) {
        let (st, done) =
            e.prefill_cancellable(&ids[piece0..at], &mut |d, _| progress(piece0 + d, ids.len()), &cancelled)?;
        if piece0 + done < at {
            end.checkpoints = std::mem::take(&mut saved);
            end.prefill_s = t0.elapsed().as_secs_f64();
            end.reason = EndReason::Cancelled;
            end.context = e.pos;
            return Ok(end);
        }
        if at < ids.len() {
            save_cp(e, at);
        }
        piece0 = at;
        last_st = Some(st);
    }
    end.checkpoints = std::mem::take(&mut saved);
    let st = last_st.unwrap();
    end.prefill_s = t0.elapsed().as_secs_f64();
    let pick = |e: &Engine, st: crate::engine::Step, rng: &mut Rng| -> u32 {
        if s.temperature <= 0.0 {
            st.token
        } else {
            let i = sample(&e.logits(), s, rng);
            e.vocab_map[i] as u32
        }
    };
    let mut tok = pick(e, st.step, rng);
    e.penalty_add(tok);
    end.n_gen = 1;
    // the first token goes out before the snapshot copy (sampling and the penalty bitmap are not part of the state)
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    // the old snapshot is freed first: never two host copies of the prefix at once
    *snap = None;
    *snap = Some(snapshot(e, m));
    let t1 = Instant::now();
    while end.n_gen < max_new as usize && !eos.contains(&tok) {
        if cancelled() {
            end.reason = EndReason::Cancelled;
            break;
        }
        next_mask(e, Some(tok));
        let st = e.step(tok)?;
        tok = pick(e, st, rng);
        e.penalty_add(tok);
        end.n_gen += 1;
        let _ = ev.send(Ev::E(GenEvent::Token(tok)));
        if !eos.contains(&tok) && loop_found(e) {
            end.reason = EndReason::Loop;
            break;
        }
    }
    if end.reason == EndReason::Length && eos.contains(&tok) {
        end.reason = EndReason::Eos;
    }
    end.decode_s = t1.elapsed().as_secs_f64();
    end.context = e.pos;
    Ok(end)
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
    for b in [&c.kc, &c.vc] {
        // SAFETY: GPU idle between commands
        let s = unsafe { b.as_slice::<u8>() };
        for h in 0..MTP_NKV {
            let o = h * c.cap * row;
            kv.push(crate::mlock::LockedBytes::new(s[o..o + c.offset * row].to_vec(), crate::mlock::Kind::Snapshot));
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
        // a draft outside vocabulary A has probability 0: always rejected (then sampled from p)
        let di = draft.map(|d| self.rev.get(d as usize).copied().unwrap_or(-1));
        match di {
            Some(x) if x < 0 => Some(base.token(spec_pick(&cand, &p, None, self.rng).unwrap())),
            _ => spec_pick(&cand, &p, di.map(|x| x as usize), self.rng).map(|i| base.token(i)),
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
