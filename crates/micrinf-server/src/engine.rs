//! One worker thread owns the backend and the prefix cache; jobs are served strictly one at a time (FIFO).
//! Events go back to the submitter over an unbounded channel. Every job has a cancel handle: a job cancelled
//! while queued is skipped; a running job is stopped through the backend's cancel flag (when the backend has
//! one; otherwise the worker keeps consuming the output until `end`, as protocol v2 requires).
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tokio::sync::mpsc;

use crate::backend::{Backend, End, EndReason, From, GenEvent, Resized, Sampling, TokenMask};
use crate::cache::{Base, Op, Plan, StateCache};

pub struct Job {
    pub req_id: u64,
    /// for the log line (e.g. x-claude-code-request-class)
    pub label: String,
    pub ids: Vec<u32>,
    pub max_new: u32,
    pub sampling: Sampling,
    /// constrained decoding (structured outputs)
    pub mask: Option<Box<dyn TokenMask>>,
    pub events: mpsc::UnboundedSender<WorkerEvent>,
    pub enqueued: Instant,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    /// The job left the queue; `reused` prompt ids come from a cached state.
    Started {
        reused: usize,
        base: String,
    },
    Progress(usize, usize),
    Token(u32),
    End(End),
    Error(String),
}

/// Stops one job (queued or running). Cheap to clone; calling it after the job ended does nothing.
#[derive(Clone)]
pub struct CancelHandle(Arc<dyn Fn() + Send + Sync>);

impl CancelHandle {
    pub fn new(f: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }
    pub fn noop() -> Self {
        Self::new(|| {})
    }
    pub fn cancel(&self) {
        (self.0)()
    }
}

impl std::fmt::Debug for CancelHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CancelHandle")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadState {
    Loading,
    Ready,
    Failed(String),
}

/// Snapshot for status endpoints / UIs.
#[derive(Debug, Clone)]
pub struct EngineStatus {
    pub state: LoadState,
    /// seconds the backend took to start
    pub load_s: Option<f64>,
    /// the backend has a cancel flag (running jobs stop early)
    pub can_cancel: bool,
    /// a job is running
    pub busy: bool,
    /// jobs waiting
    pub queued: usize,
    /// finished jobs
    pub jobs_done: u64,
    /// tokens in the live state (as tracked by the prefix cache)
    pub live_tokens: Option<usize>,
    /// the last finished generation
    pub last: Option<LastJob>,
}

/// Figures of a finished generation (status endpoints / UIs).
#[derive(Debug, Clone, serde::Serialize)]
pub struct LastJob {
    pub prompt_tokens: usize,
    /// prompt tokens restored from a cached state
    pub reused_tokens: usize,
    /// prompt tokens prefilled
    pub prefill_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    /// eos | length | cancelled
    pub end: &'static str,
    /// the Mac's thermal state when it ended (`crate::model::thermal_state`)
    pub thermal_state: &'static str,
}

struct Shared {
    state: Mutex<(LoadState, Option<f64>)>,
    /// seq of the running job
    current: Mutex<Option<u64>>,
    backend_cancel: OnceLock<Option<Arc<AtomicBool>>>,
    seq: AtomicU64,
    queued: AtomicUsize,
    done: AtomicU64,
    live_tokens: Mutex<Option<usize>>,
    last: Mutex<Option<LastJob>>,
}

struct Queued {
    job: Job,
    seq: u64,
    cancelled: Arc<AtomicBool>,
}

/// Why `Engine::resize` did not change the context size.
#[derive(Debug, Clone, PartialEq)]
pub enum ResizeError {
    /// refused: the request does not fit the state (e.g. below the live tokens)
    Invalid(String),
    /// the backend failed (or cannot resize); the old size stays
    Failed(String),
}

/// What the worker serves, in order.
enum Msg {
    Job(Queued),
    Resize(usize, tokio::sync::oneshot::Sender<Result<Resized, ResizeError>>),
}

#[derive(Clone)]
pub struct Engine {
    tx: mpsc::UnboundedSender<Msg>,
    shared: Arc<Shared>,
}

impl Engine {
    /// Start the worker. `make_backend` runs on the worker thread (loading the model can take a while; requests
    /// queue meanwhile). If it fails, the failure is logged and visible in `status()`; queued jobs see their
    /// event channel close.
    pub fn start<F>(make_backend: F, cache: StateCache) -> Self
    where
        F: FnOnce() -> anyhow::Result<Box<dyn Backend>> + Send + 'static,
    {
        let (engine, _worker) = Self::start_with_status(make_backend, cache, |r| {
            if let Err(e) = r {
                tracing::error!("backend failed to start: {e}");
            }
        });
        engine
    }

    /// Like `start`, and reports the backend start-up result through `on_status` (called on the worker thread once
    /// `make_backend` returns). On failure the worker ends; queued jobs see their event channel close. The worker
    /// also ends once every `Engine` clone is dropped and the queue is empty (the backend is dropped then, which
    /// frees the model); join the returned handle to wait for it.
    pub fn start_with_status<F, S>(
        make_backend: F,
        cache: StateCache,
        on_status: S,
    ) -> (Self, std::thread::JoinHandle<()>)
    where
        F: FnOnce() -> anyhow::Result<Box<dyn Backend>> + Send + 'static,
        S: FnOnce(Result<(), String>) + Send + 'static,
    {
        let (tx, rx) = mpsc::unbounded_channel();
        let shared = Arc::new(Shared {
            state: Mutex::new((LoadState::Loading, None)),
            current: Mutex::new(None),
            backend_cancel: OnceLock::new(),
            seq: AtomicU64::new(0),
            queued: AtomicUsize::new(0),
            done: AtomicU64::new(0),
            live_tokens: Mutex::new(Some(0)),
            last: Mutex::new(None),
        });
        let sh = shared.clone();
        let handle = std::thread::Builder::new()
            .name("micrinf-worker".into())
            .spawn(move || {
                let t0 = Instant::now();
                let backend = match make_backend() {
                    Ok(b) => b,
                    Err(e) => {
                        let msg = format!("{e:#}");
                        *sh.state.lock().unwrap() = (LoadState::Failed(msg.clone()), Some(t0.elapsed().as_secs_f64()));
                        let _ = sh.backend_cancel.set(None);
                        on_status(Err(msg));
                        return;
                    }
                };
                let _ = sh.backend_cancel.set(backend.cancel_handle());
                *sh.state.lock().unwrap() = (LoadState::Ready, Some(t0.elapsed().as_secs_f64()));
                on_status(Ok(()));
                worker(backend, cache, rx, sh)
            })
            .expect("spawning worker thread");
        (Self { tx, shared }, handle)
    }

    /// Queue a job; the handle cancels it (skipped if still queued, stopped early if running and the backend
    /// supports it).
    pub fn submit(&self, job: Job) -> Result<CancelHandle, String> {
        let seq = self.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let cancelled = Arc::new(AtomicBool::new(false));
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        if self.tx.send(Msg::Job(Queued { job, seq, cancelled: cancelled.clone() })).is_err() {
            self.shared.queued.fetch_sub(1, Ordering::Relaxed);
            return Err("model worker is not running".to_string());
        }
        let shared = self.shared.clone();
        Ok(CancelHandle::new(move || {
            cancelled.store(true, Ordering::Relaxed);
            // the worker sets `current` before it checks the job flag (both under this lock), so either it sees
            // the flag and skips the job, or we see the job running and stop the backend
            let cur = shared.current.lock().unwrap();
            if *cur == Some(seq) {
                if let Some(Some(b)) = shared.backend_cancel.get() {
                    b.store(true, Ordering::Relaxed);
                }
            }
        }))
    }

    /// Changes the backend's KV capacity to `tokens` (live context resizing, `Backend::resize`), after the jobs
    /// queued before it; the prefix cache keeps live and what still fits. A live state the cache does not know is
    /// reset first.
    pub async fn resize(&self, tokens: usize) -> Result<Resized, ResizeError> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.tx.send(Msg::Resize(tokens, tx)).map_err(|_| ResizeError::Failed("model worker is not running".into()))?;
        rx.await.map_err(|_| ResizeError::Failed("model worker stopped".into()))?
    }

    pub fn status(&self) -> EngineStatus {
        let (state, load_s) = self.shared.state.lock().unwrap().clone();
        EngineStatus {
            state,
            load_s,
            can_cancel: matches!(self.shared.backend_cancel.get(), Some(Some(_))),
            busy: self.shared.current.lock().unwrap().is_some(),
            queued: self.shared.queued.load(Ordering::Relaxed),
            jobs_done: self.shared.done.load(Ordering::Relaxed),
            live_tokens: *self.shared.live_tokens.lock().unwrap(),
            last: self.shared.last.lock().unwrap().clone(),
        }
    }
}

fn worker(
    mut backend: Box<dyn Backend>,
    mut cache: StateCache,
    mut rx: mpsc::UnboundedReceiver<Msg>,
    shared: Arc<Shared>,
) {
    while let Some(m) = rx.blocking_recv() {
        let q = match m {
            Msg::Job(q) => q,
            Msg::Resize(tokens, reply) => {
                // busy meanwhile (seq 0 is no job's: cancels do not reach the backend)
                *shared.current.lock().unwrap() = Some(0);
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    resize(backend.as_mut(), &mut cache, tokens)
                }))
                .unwrap_or_else(|_| {
                    recover(backend.as_mut(), &mut cache);
                    Err(ResizeError::Failed("model worker panicked".into()))
                });
                let _ = reply.send(r);
                *shared.live_tokens.lock().unwrap() = cache.live().map(|l| l.len());
                *shared.current.lock().unwrap() = None;
                continue;
            }
        };
        shared.queued.fetch_sub(1, Ordering::Relaxed);
        let bc = shared.backend_cancel.get().cloned().flatten();
        if let Some(b) = &bc {
            b.store(false, Ordering::Relaxed);
        }
        let skip = {
            let mut cur = shared.current.lock().unwrap();
            *cur = Some(q.seq);
            q.cancelled.load(Ordering::Relaxed)
        };
        if skip {
            tracing::info!("req#{} [{}] cancelled while queued", q.job.req_id, q.job.label);
            let _ = q.job.events.send(WorkerEvent::End(End {
                reason: EndReason::Cancelled,
                n_prompt: 0,
                n_gen: 0,
                prefill_s: 0.0,
                decode_s: 0.0,
                context: cache.live().map(|l| l.len()).unwrap_or(0),
            }));
        } else {
            // a panic (a bug in the backend or the cache) fails this job; the worker keeps serving
            let (events, req_id) = (q.job.events.clone(), q.job.req_id);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_job(backend.as_mut(), &mut cache, q.job, &q.cancelled, bc.as_deref())
            }));
            match r {
                Ok(Some(last)) => *shared.last.lock().unwrap() = Some(last),
                Ok(None) => {}
                Err(p) => {
                    let msg =
                        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                    let msg = format!("model worker panicked: {}", msg.unwrap_or_default());
                    tracing::error!("req#{req_id} {msg}");
                    recover(backend.as_mut(), &mut cache);
                    let _ = events.send(WorkerEvent::Error(msg));
                }
            }
        }
        *shared.live_tokens.lock().unwrap() = cache.live().map(|l| l.len());
        *shared.current.lock().unwrap() = None;
        if let Some(b) = &bc {
            b.store(false, Ordering::Relaxed);
        }
        shared.done.fetch_add(1, Ordering::Relaxed);
    }
}

fn resize(backend: &mut dyn Backend, cache: &mut StateCache, tokens: usize) -> Result<Resized, ResizeError> {
    if cache.live().is_none() {
        backend.reset().map_err(|e| ResizeError::Failed(format!("{e:#}")))?;
        cache.did_reset();
    }
    let live = cache.live().map(|l| l.len()).unwrap_or(0);
    if tokens < live {
        return Err(ResizeError::Invalid(format!(
            "max_context {tokens} is below the {live} tokens of the current conversation"
        )));
    }
    let from = cache.capacity();
    let r = backend.resize(tokens).map_err(|e| {
        tracing::error!("context resize to {tokens} failed: {e:#}");
        ResizeError::Failed(format!("{e:#}"))
    })?;
    let drops = cache.resized(r.capacity, r.kept);
    for n in &drops {
        let _ = backend.drop_slot(n);
    }
    tracing::info!(
        "context resized {from} -> {} tokens in {:.2} s: live kept ({} tokens), {} slots, {} checkpoints{}",
        r.capacity,
        r.seconds,
        r.kept,
        cache.slot_names().len(),
        cache.checkpoint_names().len(),
        if drops.is_empty() { String::new() } else { format!(", dropped {drops:?}") }
    );
    Ok(r)
}

fn recover(backend: &mut dyn Backend, cache: &mut StateCache) {
    match backend.recover() {
        Ok(true) => cache.lost_all(),
        Ok(false) => cache.did_reset(),
        Err(e) => {
            tracing::error!("backend recovery failed: {e:#}");
            cache.invalidate();
        }
    }
}

/// Runs one job; returns its figures when it ended without an error.
fn run_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    mut job: Job,
    cancelled: &AtomicBool,
    bc: Option<&AtomicBool>,
) -> Option<LastJob> {
    let send = |ev: WorkerEvent| {
        let _ = job.events.send(ev);
    };
    let queue_s = job.enqueued.elapsed().as_secs_f64();
    // the prompt length as the client counted it
    let n_prompt = job.ids.len();
    let mut plan = cache.plan(&job.ids);
    let text = plan.text_ids.is_some();
    if let Some(ids) = plan.text_ids.take() {
        // a non-canonical prefix may be longer (the plan keeps it below the KV capacity): fewer new tokens only when
        // prompt + max_new would not fit
        let room = cache.capacity().saturating_sub(ids.len()).max(1);
        job.max_new = job.max_new.min(u32::try_from(room).unwrap_or(u32::MAX));
        job.ids = ids;
    }
    for op in &plan.ops {
        let r = match op {
            Op::Save(n) => backend.save(n),
            Op::Drop(n) => backend.drop_slot(n),
            Op::Load(n) => backend.load(n),
            Op::LoadCheckpoint(n, kv) => backend.load_checkpoint(n, kv.clone()),
            Op::Reset => backend.reset().map(|_| cache.did_reset()),
        };
        if let Err(e) = r {
            // Slot bookkeeping may be out of sync: drop every slot we know of, reset (or restart) the backend and
            // serve this request with a full prefill.
            tracing::error!("req#{} backend op {op:?} failed: {e:#}; falling back to a full prefill", job.req_id);
            for name in cache.slot_names().into_iter().chain(cache.checkpoint_names()) {
                let _ = backend.drop_slot(&name);
            }
            recover(backend, cache);
            cache.lost_all();
            plan = Plan::simple(vec![], Base::Reset, From::Live, 0);
            break;
        }
    }
    let source =
        if text && plan.base != Base::Reset { format!("{}, text match", plan.base) } else { plan.base.to_string() };
    if plan.miss.is_some() || text {
        let why = plan
            .miss
            .as_ref()
            .map(|m| format!("; longest common prefix {} tokens with {}: {}", m.lcp, m.with, m.detail));
        tracing::info!(
            "req#{} [{}] prefix: reused {} ({}) of {}{}",
            job.req_id,
            job.label,
            plan.reused,
            source,
            job.ids.len(),
            why.unwrap_or_default()
        );
    }
    if !plan.checkpoints.is_empty() {
        if let Err(e) = backend.set_checkpoints(plan.checkpoints.clone()) {
            tracing::info!("checkpoints off: {e:#}");
            cache.disable_checkpoints();
            plan.checkpoints.clear();
        }
    }
    let remainder = &job.ids[plan.reused..];
    // cached = the client's prompt tokens minus those prefilled (with a text match the prompt's tokens differ)
    send(WorkerEvent::Started { reused: n_prompt.saturating_sub(remainder.len()), base: source.clone() });
    let mut generated: Vec<u32> = Vec::new();
    let t0 = Instant::now();
    // a cancel that raced with the start of `generate` (a backend may clear its flag there) is re-applied here
    let reassert = || {
        if let Some(b) = bc {
            if cancelled.load(Ordering::Relaxed) && !b.load(Ordering::Relaxed) {
                b.store(true, Ordering::Relaxed);
            }
        }
    };
    let masked = job.mask.take().map_or(Ok(()), |m| backend.set_mask(m));
    let result = masked.and_then(|()| {
        backend.generate(plan.from, remainder, job.max_new, &job.sampling, &mut |ev| {
            reassert();
            match ev {
                GenEvent::Token(t) => {
                    generated.push(t);
                    send(WorkerEvent::Token(t));
                }
                GenEvent::Progress(d, n) => send(WorkerEvent::Progress(d, n)),
            }
        })
    });
    match result {
        Ok(end) => {
            if end.reason == EndReason::Cancelled && generated.is_empty() {
                // stopped inside the prefill: live / snap are not what the cache would assume
                cache.invalidate();
            } else {
                cache.after_gen(&job.ids, &generated, Some(end.context));
            }
            let saved = backend.take_checkpoints();
            let drops = cache.checkpoints_saved(&job.ids, &saved);
            for n in &drops {
                if let Err(e) = backend.drop_slot(n) {
                    tracing::warn!("dropping checkpoint {n}: {e:#}");
                }
            }
            if !saved.is_empty() || !drops.is_empty() {
                tracing::info!(
                    "req#{} checkpoints: saved {:?}, dropped {:?}; {} held ({:.0} MB)",
                    job.req_id,
                    saved.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(),
                    drops,
                    cache.checkpoint_names().len(),
                    cache.checkpoint_bytes() as f64 / 1e6
                );
            }
            let total = t0.elapsed().as_secs_f64();
            let last = LastJob {
                prompt_tokens: job.ids.len(),
                reused_tokens: plan.reused,
                prefill_tokens: remainder.len(),
                gen_tokens: generated.len(),
                prefill_s: end.prefill_s,
                decode_s: end.decode_s,
                prefill_tok_s: remainder.len() as f64 / end.prefill_s.max(1e-9),
                decode_tok_s: generated.len() as f64 / end.decode_s.max(1e-9),
                end: end.reason.as_str(),
                thermal_state: crate::model::thermal_state(),
            };
            tracing::info!(
                "req#{} [{}] prompt={} reused={} ({}) sent={} gen={} end={} prefill={:.2}s ({:.0} tok/s) decode={:.2}s ({:.1} tok/s) queue={:.2}s total={:.2}s ctx={} thermal={}",
                job.req_id,
                job.label,
                last.prompt_tokens,
                last.reused_tokens,
                source,
                last.prefill_tokens,
                last.gen_tokens,
                last.end,
                last.prefill_s,
                last.prefill_tok_s,
                last.decode_s,
                last.decode_tok_s,
                queue_s,
                total,
                end.context,
                last.thermal_state,
            );
            send(WorkerEvent::End(end));
            Some(last)
        }
        Err(e) => {
            tracing::error!("req#{} [{}] generation failed: {e:#}", job.req_id, job.label);
            recover(backend, cache);
            let lost = backend.take_checkpoints().into_iter().map(|c| c.0);
            for n in lost.chain(cache.checkpoints_saved(&job.ids, &[])) {
                let _ = backend.drop_slot(&n);
            }
            send(WorkerEvent::Error(format!("model backend error: {e:#}")));
            None
        }
    }
}
