// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! micrinf-server's `Backend` contract on the in-process CUDA engine: the engine lives on its own thread (the CUDA
//! context is bound there), [`CudaBackend`] sends commands. The types mirror micrinf-engine's `backend` module one to
//! one (same names), so the server adapter is the same for both engines. Sampling (temperature / top-k / top-p,
//! presence and script-switch penalty, banned tokens, the repetition guard, splitmix64) is the Metal backend's, copied;
//! live context resizing as `MetalBackend::resize`.
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub use crate::engine::repeat::Repeat;
use crate::engine::{Engine, EngineOpts, Snapshot, Step};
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
    /// tokens the response may not contain (engine_guard.rs; default: none)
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
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Token(u32),
    Progress(usize, usize),
}

/// Constrained decoding (structured outputs), micrinf-engine's interface: the token ids allowed at each step. The
/// CUDA engine does not apply masks yet (the server's `CudaEngine` refuses them).
pub trait TokenMask: Send {
    /// The token ids allowed next, as a bitmap (bit t % 32 of word t / 32), or None: any token.
    fn allowed(&mut self) -> Option<&[u32]>;
    /// `token` was generated.
    fn push(&mut self, token: u32);
}

enum Cmd {
    Gen { from: From, ids: Vec<u32>, max_new: u32, sampling: Sampling, events: Sender<Ev> },
    Save(String, Sender<Result<()>>),
    Load(String, Sender<Result<()>>),
    Drop(String, Sender<Result<()>>),
    Reset(Sender<Result<()>>),
    Resize(usize, Sender<Result<Resized>>),
    Submit(BatchReq),
}

enum Ev {
    E(GenEvent),
    Done(Result<End>),
}

pub struct CudaBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
}

impl CudaBackend {
    /// Loads the engine on its own thread; returns once it is ready (or failed to load).
    pub fn spawn(opts: EngineOpts) -> Result<CudaBackend> {
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<()>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("micrinf-cuda".into())
            .spawn(move || match Engine::new(&opts) {
                Ok(e) => {
                    let _ = ready_tx.send(Ok(()));
                    worker(e, rx, cflag);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok(CudaBackend { tx: Some(tx), thread: Some(thread), cancel })
    }

    /// Loads the engine and, with `max_batch` > 1 (0 = by the load plan: [`AUTO_BATCH`] with the Resident strategy, 1
    /// with Offload), serves continuous batching ([`CudaBackend::submit`]) instead of single-stream generations. The
    /// sequence slots hold `slot_cap` positions each (0 = the engine's capacity); when the memory is short the default slots
    /// get fewer positions (by eighths, down to [`BATCH_MIN_CONTEXT`]), then the slot count drops one by one (an
    /// explicit `slot_cap` stays). Returns the batch counters, or None when the engine
    /// runs single-stream (max batch 1, or the slots did not fit).
    pub fn spawn_batched(
        opts: EngineOpts,
        max_batch: usize,
        slot_cap: usize,
    ) -> Result<(CudaBackend, Option<Arc<BatchStats>>)> {
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<Option<Arc<BatchStats>>>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("micrinf-cuda".into())
            .spawn(move || match Engine::new(&opts) {
                Ok(mut e) => match batch_setup(&mut e, max_batch, slot_cap) {
                    Some(stats) => {
                        let _ = ready_tx.send(Ok(Some(stats.clone())));
                        batch_worker(e, rx, stats);
                    }
                    None => {
                        let _ = ready_tx.send(Ok(None));
                        worker(e, rx, cflag);
                    }
                },
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        let stats = ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok((CudaBackend { tx: Some(tx), thread: Some(thread), cancel }, stats))
    }

    /// Queues a request for the batched scheduler ([`CudaBackend::spawn_batched`]); its events and end come through
    /// the request's callbacks on the engine thread.
    pub fn submit(&self, r: BatchReq) -> Result<()> {
        self.send(Cmd::Submit(r))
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

    pub fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        if ids.is_empty() {
            return Err(Error("gen needs at least one id".into()));
        }
        let (tx, rx) = channel();
        self.send(Cmd::Gen { from, ids: ids.to_vec(), max_new, sampling: sampling.clone(), events: tx })?;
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
    pub fn drop_slot(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Drop(n, tx))
    }
    pub fn reset(&mut self) -> Result<()> {
        self.simple(Cmd::Reset)
    }
    /// Changes the KV capacity (of the engine and the MTP cache) to `capacity` tokens without reloading, keeping live
    /// ([`Engine::resize`]); slots and snap holding more tokens than the new capacity are dropped. Refused below the
    /// live length; on an error the old capacity stays.
    pub fn resize(&mut self, capacity: usize) -> Result<Resized> {
        let (tx, rx) = channel();
        self.send(Cmd::Resize(capacity, tx))?;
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

fn worker(mut e: Engine, rx: Receiver<Cmd>, cancel: Arc<AtomicBool>) {
    let mut slots: HashMap<String, Snapshot> = HashMap::new();
    let mut snap: Option<Snapshot> = None;
    let mut rng = Rng::new(0x5eed);
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, events } => {
                cancel.store(false, Ordering::SeqCst);
                let r = gen(&mut e, &mut snap, &mut rng, from, &ids, max_new, &sampling, &events, &cancel);
                let _ = events.send(Ev::Done(r));
            }
            Cmd::Submit(r) => (r.on_end)(Err(Error("the engine runs single-stream (no batching)".into()))),
            Cmd::Save(n, tx) => {
                let r = e.snapshot().map(|s| {
                    slots.insert(n, s);
                });
                let _ = tx.send(r);
            }
            Cmd::Load(n, tx) => {
                let r = match slots.get(&n) {
                    Some(s) => e.restore(s),
                    None => Err(Error("no such slot".into())),
                };
                let _ = tx.send(r);
            }
            Cmd::Drop(n, tx) => {
                slots.remove(&n);
                let _ = tx.send(Ok(()));
            }
            Cmd::Reset(tx) => {
                e.reset();
                snap = None;
                let _ = tx.send(Ok(()));
            }
            Cmd::Resize(cap, tx) => {
                let t0 = Instant::now();
                let r = e.resize(cap).map(|capacity| {
                    let mut dropped: Vec<String> =
                        slots.iter().filter(|s| s.1.pos > capacity).map(|s| s.0.clone()).collect();
                    for n in &dropped {
                        slots.remove(n);
                    }
                    if snap.as_ref().is_some_and(|s| s.pos > capacity) {
                        snap = None;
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

#[allow(clippy::too_many_arguments)]
fn gen(
    e: &mut Engine,
    snap: &mut Option<Snapshot>,
    rng: &mut Rng,
    from: From,
    ids: &[u32],
    max_new: u32,
    s: &Sampling,
    ev: &Sender<Ev>,
    cancel: &AtomicBool,
) -> Result<End> {
    if max_new == 0 {
        return Err(Error("max_new must be > 0".into()));
    }
    if from == From::Snap {
        match snap.as_ref() {
            Some(sn) => e.restore(sn)?,
            None => e.reset(),
        }
    }
    if e.pos + ids.len() + max_new as usize > e.capacity {
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, e.capacity)));
    }
    if let Some(seed) = s.seed {
        *rng = Rng::new(seed);
    }
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized). Verify row
    // m of a speculative cycle sees the drafts d1..dm in both (engine_verify.rs), so MTP sampling stays exact.
    e.penalty_reset(s.presence_penalty, s.script_penalty);
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, false));
    let cancelled = || cancel.swap(false, Ordering::SeqCst);
    let mut progress = |done: usize, total: usize| {
        if done < total {
            let _ = ev.send(Ev::E(GenEvent::Progress(done, total)));
        }
    };
    let t0 = Instant::now();
    let mut end =
        End { reason: EndReason::Length, n_prompt: ids.len(), n_gen: 0, prefill_s: 0.0, decode_s: 0.0, context: 0 };
    let eos = [e.cfg.eos as u32, 248046];
    let (st, done) = e.prefill_cancellable(ids, &mut progress, &cancelled)?;
    end.prefill_s = t0.elapsed().as_secs_f64();
    let Some(st) = st.filter(|_| done == ids.len()) else {
        end.reason = EndReason::Cancelled;
        end.context = e.pos;
        return Ok(end);
    };
    *snap = Some(e.snapshot()?);
    let t1 = Instant::now();
    let pick = |e: &Engine, st: Step, rng: &mut Rng| -> Result<u32> {
        if s.temperature <= 0.0 {
            return Ok(st.token);
        }
        let i = if (1..=64).contains(&s.top_k) {
            // the top-k is among the lm_head candidates: sample over those (no full-vocabulary copy)
            sample_cands(&e.candidates()?, s, rng)
        } else {
            sample(&e.logits(), s, rng)
        };
        Ok(e.vocab_map[i] as u32)
    };
    let mut tok = pick(e, st, rng)?;
    e.penalty_add(tok);
    end.n_gen = 1;
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    // speculative decoding with the MTP head: k drafts per verify pass (the plain sampling distribution is kept)
    let k = if e.mtp.is_some() { e.kmax } else { 0 };
    let mut draft = if k > 0 && !eos.contains(&tok) { e.mtp_resolve(tok)?.map(|s| s.token) } else { None };
    let mut stats = crate::spec::SpecStats::default();
    while end.n_gen < max_new as usize && !eos.contains(&tok) {
        if cancelled() {
            end.reason = EndReason::Cancelled;
            break;
        }
        if let Some(d) = draft.filter(|_| e.pos + k + 1 <= e.capacity) {
            let mut policy = |e: &Engine, row: usize, st: Step, draft: Option<u32>| -> Result<Option<u32>> {
                if s.temperature <= 0.0 {
                    return crate::spec::greedy(e, row, st, draft);
                }
                let (cand, p) = if (1..=64).contains(&s.top_k) {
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
                Ok(match crate::spec::spec_pick(&cand, &p, di, u1, u2) {
                    None if draft.is_some() && di.is_some() => None,
                    None => Some(e.vocab_map[cand[0].1] as u32),
                    Some(i) => Some(e.vocab_map[i] as u32),
                })
            };
            let n_left = max_new as usize - end.n_gen;
            let (em, nd, looped) = crate::spec::cycle(e, tok, d, k, n_left, &eos, &mut policy, &mut stats)?;
            for &t in &em {
                end.n_gen += 1;
                let _ = ev.send(Ev::E(GenEvent::Token(t)));
            }
            tok = *em.last().unwrap();
            // a loop found inside the cycle's tokens ends the generation after all of them (the engine state holds
            // them: live = ids + generated[..-1] stays true)
            if looped && !eos.contains(&tok) {
                end.reason = EndReason::Loop;
                break;
            }
            draft = Some(nd);
            continue;
        }
        draft = None;
        let st = e.step(tok)?;
        tok = pick(e, st, rng)?;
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

// ---------------------------------------------------------------------------------------------------------------
// Continuous batching: the scheduler on the engine thread (engine_batch.rs is the engine side).

/// Max batch by the load plan (Resident strategy; the Offload strategy is single-stream): the rows of one pass.
pub const AUTO_BATCH: usize = crate::engine::BM;

/// Smallest sequence slot the default slot size shrinks to when the memory is short (then the slot count shrinks).
pub const BATCH_MIN_CONTEXT: usize = 36864;

/// One request of the batched scheduler. `on_event` / `on_end` run on the engine thread (keep them cheap: a channel
/// send); `on_end` is called exactly once.
pub struct BatchReq {
    /// the whole prompt (no prefix cache in batched mode)
    pub ids: Vec<u32>,
    pub max_new: u32,
    pub sampling: Sampling,
    /// set to stop the request (queued, prefilling or decoding): it ends with [`EndReason::Cancelled`]
    pub cancel: Arc<AtomicBool>,
    pub on_event: Box<dyn FnMut(GenEvent) + Send>,
    pub on_end: Box<dyn FnOnce(Result<End>) + Send>,
}

/// Counters of the batched scheduler (read from any thread).
#[derive(Debug, Default)]
pub struct BatchStats {
    /// sequence slots (the max batch) and positions per slot
    pub slots: AtomicUsize,
    pub slot_cap: AtomicUsize,
    /// requests holding a slot (prefilling or decoding) / decoding / waiting for a slot
    pub active: AtomicUsize,
    pub decoding: AtomicUsize,
    pub waiting: AtomicUsize,
    /// tokens generated, batched passes, rows of those passes (all time)
    pub tokens: AtomicU64,
    pub passes: AtomicU64,
    pub rows: AtomicU64,
    /// generated tokens per second over the last few seconds (f64 bits)
    pub tok_s: AtomicU64,
    /// time spent (ns, all time): in batched passes (GPU), sampling / penalties / emitting their rows (host), in
    /// prompt prefill
    pub pass_ns: AtomicU64,
    pub host_ns: AtomicU64,
    pub prefill_ns: AtomicU64,
}

impl BatchStats {
    pub fn tok_s(&self) -> f64 {
        f64::from_bits(self.tok_s.load(Ordering::Relaxed))
    }
}

fn batch_setup(e: &mut Engine, max_batch: usize, slot_cap: usize) -> Option<Arc<BatchStats>> {
    let want = if max_batch == 0 { AUTO_BATCH } else { max_batch }.min(crate::engine::BM);
    if want <= 1 {
        return None;
    }
    // an explicit slot size stays (fewer slots when the memory is short); the default (the KV capacity) shrinks by
    // eighths down to BATCH_MIN_CONTEXT first (a thinking request: max_tokens 32768 + a prompt of 1-2K)
    let mut cap = if slot_cap == 0 { e.capacity } else { slot_cap.min(e.capacity) };
    let floor = if slot_cap == 0 { e.capacity.min(BATCH_MIN_CONTEXT) } else { cap };
    let mut slots = want;
    loop {
        match e.batch_init(slots, cap) {
            Ok(()) => break,
            Err(err) if err.0.contains("Offload") => {
                eprintln!("batching off (max batch 1): {}", err.0);
                return None;
            }
            Err(err) => {
                eprintln!("batch: {slots} slots of {cap} positions do not fit: {}", err.0);
                if cap > floor {
                    cap = (cap * 7 / 8 / 4096 * 4096).max(floor);
                } else if slots > 2 {
                    slots -= 1;
                } else {
                    eprintln!("batching off (max batch 1)");
                    return None;
                }
            }
        }
    }
    let (slots, cap) = e.batch_slots();
    eprintln!("continuous batching: up to {slots} sequences of {cap} tokens (MTP off in batched decoding)");
    let st = BatchStats::default();
    st.slots.store(slots, Ordering::Relaxed);
    st.slot_cap.store(cap, Ordering::Relaxed);
    Some(Arc::new(st))
}

/// A request holding a sequence slot.
struct Live {
    s: crate::engine::batch::SeqId,
    r: BatchReq,
    rng: Rng,
    /// prompt ids consumed
    done: usize,
    /// the last token (input of the next pass)
    tok: u32,
    end: End,
    t0: Instant,
    t1: Instant,
}

fn batch_pick(e: &Engine, s: &Sampling, rng: &mut Rng, greedy: u32, row: Option<usize>) -> Result<u32> {
    if s.temperature <= 0.0 {
        return Ok(greedy);
    }
    let i = if (1..=64).contains(&s.top_k) {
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

fn finish(e: &mut Engine, mut l: Live, reason: EndReason) {
    l.end.reason = reason;
    l.end.context = e.seq_pos(l.s).unwrap_or(0);
    if l.end.n_gen > 0 {
        l.end.decode_s = l.t1.elapsed().as_secs_f64();
    } else {
        l.end.prefill_s = l.t0.elapsed().as_secs_f64();
    }
    e.seq_remove(l.s);
    (l.r.on_end)(Ok(l.end));
}

fn fail(e: &mut Engine, l: Live, err: Error) {
    e.seq_remove(l.s);
    (l.r.on_end)(Err(err));
}

/// The first token of a sequence whose prompt is done (the distribution of `seq_prefill`), or the next of a row:
/// sampled, its penalties updated, sent. Returns the reason the sequence ends, if it does.
fn emit(e: &mut Engine, l: &mut Live, greedy: u32, row: Option<usize>, eos: &[u32; 2]) -> Result<Option<EndReason>> {
    let tok = batch_pick(e, &l.r.sampling, &mut l.rng, greedy, row)?;
    e.seq_penalty_add(l.s, tok)?;
    l.tok = tok;
    l.end.n_gen += 1;
    (l.r.on_event)(GenEvent::Token(tok));
    if eos.contains(&tok) {
        return Ok(Some(EndReason::Eos));
    }
    // the loop stop is checked after the decode steps (as the single-stream path: not after the first token)
    if row.is_some() {
        if let Some(d) = e.seq_looped(l.s)? {
            eprintln!("loop stop: the response ends in a {d}");
            return Ok(Some(EndReason::Loop));
        }
    }
    if l.end.n_gen >= l.r.max_new as usize {
        return Ok(Some(EndReason::Length));
    }
    Ok(None)
}

fn batch_worker(mut e: Engine, rx: Receiver<Cmd>, stats: Arc<BatchStats>) {
    let (slots, cap) = e.batch_slots();
    // prompt tokens prefilled per scheduler round while other sequences decode (a multiple of the prefill chunk keeps
    // the prefill's arithmetic that of one piece); with nothing decoding a prompt runs through at once
    let chunk = std::env::var("MICRINF_BATCH_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&c| c > 0)
        .unwrap_or(4096);
    let eos = [e.cfg.eos as u32, 248046];
    let mut waiting: VecDeque<BatchReq> = VecDeque::new();
    let mut pre: VecDeque<Live> = VecDeque::new();
    let mut act: Vec<Live> = Vec::new();
    let mut seed_ctr: u64 = 0x5eed;
    let mut win: VecDeque<(Instant, usize)> = VecDeque::new();
    let mut open = true;
    let not_batched = || Error("not available with continuous batching (--max-batch 1 runs single-stream)".into());
    loop {
        // intake: block only when there is nothing to do
        let idle = act.is_empty() && pre.is_empty() && waiting.is_empty();
        if idle && !open {
            break;
        }
        let mut cmds = Vec::new();
        if idle {
            match rx.recv() {
                Ok(c) => cmds.push(c),
                Err(_) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(c) => cmds.push(c),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        for c in cmds {
            match c {
                Cmd::Submit(r) => waiting.push_back(r),
                Cmd::Gen { events, .. } => {
                    let _ = events.send(Ev::Done(Err(not_batched())));
                }
                Cmd::Save(_, tx) | Cmd::Load(_, tx) | Cmd::Drop(_, tx) => {
                    let _ = tx.send(Err(not_batched()));
                }
                Cmd::Reset(tx) => {
                    let _ = tx.send(Ok(()));
                }
                Cmd::Resize(_, tx) => {
                    let _ = tx.send(Err(not_batched()));
                }
            }
        }
        // requests cancelled while waiting
        let mut i = 0;
        while i < waiting.len() {
            if waiting[i].cancel.load(Ordering::Relaxed) {
                let r = waiting.remove(i).unwrap();
                let n = r.ids.len();
                (r.on_end)(Ok(End {
                    reason: EndReason::Cancelled,
                    n_prompt: n,
                    n_gen: 0,
                    prefill_s: 0.0,
                    decode_s: 0.0,
                    context: 0,
                }));
            } else {
                i += 1;
            }
        }
        // admission into free slots
        while act.len() + pre.len() < slots {
            let Some(mut r) = waiting.pop_front() else { break };
            let n = r.ids.len();
            if n == 0 || r.max_new == 0 || n >= cap {
                let why = if n >= cap {
                    format!("context full: the prompt ({n} tokens) does not fit a sequence slot ({cap} tokens)")
                } else {
                    "gen needs at least one id and max_new > 0".into()
                };
                (r.on_end)(Err(Error(why)));
                continue;
            }
            // prompt + max_new must fit the slot: fewer new tokens otherwise
            r.max_new = r.max_new.min(u32::try_from(cap - n).unwrap_or(u32::MAX));
            let s = match e.seq_new() {
                Ok(s) => s,
                Err(err) => {
                    (r.on_end)(Err(err));
                    continue;
                }
            };
            let sm = r.sampling.clone();
            let setup = e
                .seq_penalty_reset(s, sm.presence_penalty, sm.script_penalty)
                .and_then(|_| e.seq_ban_set(s, &sm.ban.ids, sm.ban.once))
                .and_then(|_| e.seq_repeat_reset(s, repeat_of(sm.repeat, false)));
            let seed = sm.seed.unwrap_or_else(|| {
                seed_ctr = seed_ctr.wrapping_add(1);
                seed_ctr
            });
            let now = Instant::now();
            let l = Live {
                s,
                r,
                rng: Rng::new(seed),
                done: 0,
                tok: 0,
                end: End {
                    reason: EndReason::Length,
                    n_prompt: n,
                    n_gen: 0,
                    prefill_s: 0.0,
                    decode_s: 0.0,
                    context: 0,
                },
                t0: now,
                t1: now,
            };
            if let Err(err) = setup {
                fail(&mut e, l, err);
                continue;
            }
            pre.push_back(l);
        }
        // prefill: the oldest admitted prompt first, `chunk` tokens per round while others decode
        let mut budget = if act.is_empty() { usize::MAX } else { chunk };
        while budget > 0 {
            let Some(mut l) = pre.pop_front() else { break };
            if l.r.cancel.load(Ordering::Relaxed) {
                finish(&mut e, l, EndReason::Cancelled);
                continue;
            }
            let total = l.r.ids.len();
            let n = (total - l.done).min(budget);
            let base = l.done;
            let tp = Instant::now();
            let res = {
                let ids = &l.r.ids[base..base + n];
                let on_event = &mut l.r.on_event;
                let cancel = &l.r.cancel;
                let mut progress = |d: usize, _t: usize| {
                    if base + d < total {
                        on_event(GenEvent::Progress(base + d, total));
                    }
                };
                let cancelled = || cancel.load(Ordering::Relaxed);
                e.seq_prefill(l.s, ids, &mut progress, &cancelled)
            };
            stats.prefill_ns.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let (st, used) = match res {
                Ok(x) => x,
                Err(err) => {
                    fail(&mut e, l, err);
                    continue;
                }
            };
            l.done += used;
            budget = budget.saturating_sub(n);
            if used < n {
                finish(&mut e, l, EndReason::Cancelled);
                continue;
            }
            if l.done < total {
                pre.push_front(l);
                continue;
            }
            let Some(st) = st else {
                fail(&mut e, l, Error("prefill returned no step".into()));
                continue;
            };
            l.end.prefill_s = l.t0.elapsed().as_secs_f64();
            l.t1 = Instant::now();
            match emit(&mut e, &mut l, st.token, None, &eos) {
                Ok(None) => act.push(l),
                Ok(Some(why)) => finish(&mut e, l, why),
                Err(err) => fail(&mut e, l, err),
            }
            stats.tokens.fetch_add(1, Ordering::Relaxed);
        }
        // one batched decode pass over the decoding sequences
        let mut k = 0;
        while k < act.len() {
            if act[k].r.cancel.load(Ordering::Relaxed) {
                let l = act.swap_remove(k);
                finish(&mut e, l, EndReason::Cancelled);
            } else {
                k += 1;
            }
        }
        if !act.is_empty() {
            let rows: Vec<(crate::engine::batch::SeqId, u32)> = act.iter().map(|l| (l.s, l.tok)).collect();
            let tp = Instant::now();
            let res = e.seq_step(&rows);
            let th = Instant::now();
            stats.pass_ns.fetch_add(th.duration_since(tp).as_nanos() as u64, Ordering::Relaxed);
            match res {
                Ok(steps) => {
                    let mut ended: Vec<(usize, EndReason)> = Vec::new();
                    let mut errs: Vec<(usize, Error)> = Vec::new();
                    for (r, l) in act.iter_mut().enumerate() {
                        match emit(&mut e, l, steps[r].token, Some(r), &eos) {
                            Ok(None) => {}
                            Ok(Some(why)) => ended.push((r, why)),
                            Err(err) => errs.push((r, err)),
                        }
                    }
                    stats.host_ns.fetch_add(th.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    stats.passes.fetch_add(1, Ordering::Relaxed);
                    stats.rows.fetch_add(rows.len() as u64, Ordering::Relaxed);
                    stats.tokens.fetch_add(rows.len() as u64, Ordering::Relaxed);
                    let now = Instant::now();
                    win.push_back((now, rows.len()));
                    while win.front().is_some_and(|w| now.duration_since(w.0).as_secs_f64() > 5.0) {
                        win.pop_front();
                    }
                    if let (Some(a), true) = (win.front(), win.len() > 1) {
                        let span = now.duration_since(a.0).as_secs_f64();
                        let n: usize = win.iter().skip(1).map(|w| w.1).sum();
                        stats.tok_s.store((n as f64 / span.max(1e-9)).to_bits(), Ordering::Relaxed);
                    }
                    // retire from the back so the row indices stay valid
                    let mut done: Vec<(usize, Option<EndReason>, Option<Error>)> =
                        ended.into_iter().map(|(r, w)| (r, Some(w), None)).collect();
                    done.extend(errs.into_iter().map(|(r, x)| (r, None, Some(x))));
                    done.sort_by(|a, b| b.0.cmp(&a.0));
                    for (r, why, err) in done {
                        let l = act.remove(r);
                        match (why, err) {
                            (_, Some(err)) => fail(&mut e, l, err),
                            (Some(w), None) => finish(&mut e, l, w),
                            (None, None) => unreachable!(),
                        }
                    }
                }
                Err(err) => {
                    eprintln!("batched pass failed: {}", err.0);
                    for l in act.drain(..) {
                        fail(&mut e, l, Error(err.0.clone()));
                    }
                }
            }
        } else {
            stats.tok_s.store(0f64.to_bits(), Ordering::Relaxed);
            win.clear();
        }
        stats.active.store(act.len() + pre.len(), Ordering::Relaxed);
        stats.decoding.store(act.len(), Ordering::Relaxed);
        stats.waiting.store(waiting.len(), Ordering::Relaxed);
    }
}
