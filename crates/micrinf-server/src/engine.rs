//! One worker thread owns the backend and the prefix cache. Events go back to the submitter over an unbounded
//! channel. Every job has a cancel handle: a job cancelled while queued is skipped; a running job is stopped.
//!
//! With a stepwise backend (`Backend::stepwise`: the Metal and CUDA engines and the fake) the worker is a scheduler
//! ([`scheduler`]): up to `max_concurrency` jobs are active at once, one per backend sequence (each with its own
//! prefix cache), and their work units (a prefill chunk, a decode step or an MTP cycle) are interleaved, with
//! preemption only between work units (and, with `SchedConfig::interleave_rows`, smaller prefill chunks while other jobs
//! decode). GPU time (see [`Sched::pick`]):
//! - a job that has not run yet runs first (best priority first): a short prompt's first token, or a long one's first
//!   chunk, does not wait for the others' turns;
//! - prefilling jobs (no token yet) and decoding jobs are two classes sharing the GPU time half and half
//!   ([`PREFILL_SHARE`]) while both exist, so a long prompt keeps about half its speed beside answers being written
//!   (and they keep about half theirs), one prompt chunk at a time;
//! - within the prefilling class the priority weights apply (interactive 8 : main 2 : side 1, stride scheduling);
//!   once a job decodes (after its first token) it shares the decoding class's time equally with the others, which
//!   run together in merged decode passes when the backend has them.
//!
//! A job alone runs to its end in one backend call (no per-unit overhead; a new job or a cancel interrupts it at the
//! next unit boundary). Admission: a job waits for a free sequence and for KV room (idle sequences' KV is swapped out
//! or released, least recently used first). Beyond-RAM sequences (the Metal engine's SSD tier, `PoolStatus::long`):
//! a job that will not fit the KV pool waits until the other jobs end and then runs alone, and nothing else starts
//! while it runs; an idle long conversation is released when another conversation needs the sequences. Other
//! backends: jobs one at a time (FIFO), as before.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tokio::sync::mpsc;

use crate::backend::{Backend, End, EndReason, From, GenEvent, Quota, Resized, RunOut, Sampling, TokenMask};
use crate::cache::{Base, Op, Plan, StateCache};
use crate::timing::{Meter, Timing};

/// Scheduling class of a job (crate::engine scheduler): lower runs first / gets more GPU time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority {
    /// the app's chat, an interactive client
    Interactive,
    /// an agent's main conversation (Claude Code with tools)
    #[default]
    Main,
    /// short auxiliary requests (titles, summaries, quota checks)
    Side,
}

impl Priority {
    /// `x-micrinf-priority` values: interactive | main | side (also 0 | 1 | 2, chat, agent, background).
    pub fn parse(s: &str) -> Option<Priority> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interactive" | "chat" | "high" | "0" => Some(Priority::Interactive),
            "main" | "agent" | "normal" | "1" => Some(Priority::Main),
            "side" | "background" | "low" | "aux" | "2" => Some(Priority::Side),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Priority::Interactive => "interactive",
            Priority::Main => "main",
            Priority::Side => "side",
        }
    }
    /// share of the GPU time among prefilling jobs (until the first token; decoding jobs share equally)
    fn weight(self) -> f64 {
        match self {
            Priority::Interactive => 8.0,
            Priority::Main => 2.0,
            Priority::Side => 1.0,
        }
    }
}

/// Header that sets a request's priority.
pub const PRIORITY_HEADER: &str = "x-micrinf-priority";

/// Scheduler settings.
#[derive(Debug, Clone)]
pub struct SchedConfig {
    /// jobs active at once (capped by the backend's sequences)
    pub max_concurrency: usize,
    /// prefill chunk rows while other jobs are active (0: the backend's chunk, so that a prompt is computed as it is
    /// alone)
    pub interleave_rows: usize,
    /// prefill chunk rows otherwise (0: the backend's chunk; measurements: MICRINF_ALONE_ROWS)
    pub alone_rows: usize,
    /// work units a job runs per turn while others are active (MICRINF_SLICE_UNITS; default 1)
    pub slice_units: usize,
    /// persistent prefix cache (conversations saved at shutdown, loaded at start; None: off)
    pub persist: Option<PersistConfig>,
}

impl Default for SchedConfig {
    fn default() -> Self {
        SchedConfig { max_concurrency: 1, interleave_rows: 512, alone_rows: 0, slice_units: 1, persist: None }
    }
}

/// Persistent prefix cache across restarts: at shutdown the idle sequences' conversations (most recently used first,
/// at least `min_tokens` each) are saved to `dir` (Backend::persist) while the total stays within `max_bytes` and the
/// disk keeps `min_free` bytes free; at start they are loaded back into the sequences (and the files deleted), so the
/// next turn of a long conversation needs no prefill. Each saved conversation names the model it was computed with
/// (`model`, [`model_key`]): one saved by another model (e.g. the model re-downloaded in place by a new version) is not
/// restored.
#[derive(Debug, Clone)]
pub struct PersistConfig {
    pub dir: std::path::PathBuf,
    pub max_bytes: u64,
    pub min_tokens: usize,
    pub min_free: u64,
    /// the model's identity ([`model_key`]; empty: not checked), with the backend's setting once it runs
    pub model: String,
}

/// The identity of the model in `dir` for the persistent prefix cache: the size and modification time of its weight
/// files (through symbolic links), so a model replaced in place does not reuse the old model's conversations.
pub fn model_key(dir: &std::path::Path) -> String {
    ["dense-remote.safetensors", "d4p-rows4/experts.bin", "d4p-rows4/index.npy"]
        .iter()
        .map(|f| match std::fs::metadata(dir.join(f)) {
            Ok(m) => {
                let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
                format!("{}:{}", m.len(), t.map_or(0, |t| t.as_nanos()))
            }
            Err(_) => "-".into(),
        })
        .collect::<Vec<_>>()
        .join("/")
}

impl PersistConfig {
    /// `<state dir>/kvcache`, MICRINF_PERSIST_KV_GB (default 4; 0 = off), MICRINF_PERSIST_MIN_TOKENS (default 4096).
    pub fn from_env(state_dir: &std::path::Path) -> Option<PersistConfig> {
        let gb: f64 = std::env::var("MICRINF_PERSIST_KV_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(4.0);
        (gb > 0.0).then(|| PersistConfig {
            dir: state_dir.join("kvcache"),
            max_bytes: (gb * 1e9) as u64,
            min_tokens: std::env::var("MICRINF_PERSIST_MIN_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096),
            min_free: 3_000_000_000,
            model: String::new(),
        })
    }

    /// Conversations of the model in `dir` only ([`model_key`]).
    pub fn for_model(self, dir: &std::path::Path) -> PersistConfig {
        PersistConfig { model: model_key(dir), ..self }
    }
}

/// Free bytes on the file system of `dir` (None: unknown).
fn free_bytes(dir: &std::path::Path) -> Option<u64> {
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs on a valid C string into a zeroed struct
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

pub struct Job {
    pub req_id: u64,
    /// scheduling class
    pub priority: Priority,
    /// for the log line (e.g. x-claude-code-request-class)
    pub label: String,
    pub ids: Vec<u32>,
    pub max_new: u32,
    pub sampling: Sampling,
    /// constrained decoding (structured outputs)
    pub mask: Option<Box<dyn TokenMask>>,
    /// thinking budget (None: unlimited)
    pub think: Option<ThinkBudget>,
    /// `</think>` when the response starts in the reasoning: it ends the thinking time (`crate::timing`)
    pub reasoning_end: Option<u32>,
    pub events: mpsc::UnboundedSender<WorkerEvent>,
    pub enqueued: Instant,
}

/// Qwen's early-stop text: what the model is made to write when its reasoning reaches the budget.
pub const EARLY_STOP: &str =
    "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// The thinking budget of a job whose response starts in the reasoning: once `budget` tokens are generated without
/// `</think>`, the scheduler ends the generation at the next work-unit boundary (as a cancel does: live = prompt +
/// generated[..-1], rejected MTP drafts dropped) and continues it from live with the last token and [`EARLY_STOP`],
/// prefilled as a prompt: the model then answers, with `</think>` banned (it was the response's one). The forced
/// tokens are reported as generated tokens (streamed as reasoning); the client sees one generation and its normal
/// end. Only `start` / `run` / `Quota::cancel` are used, so it works with every stepwise backend (Metal, CUDA, the
/// fake), with MTP (the continuation drafts afresh) and in merged passes. Not with a token mask (structured outputs:
/// the mask belongs to the first generation) nor with the plain worker of a non-stepwise backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinkBudget {
    pub(crate) hint: Option<crate::think_hint::Source>,
    /// reasoning tokens
    pub budget: u32,
    /// `</think>`
    pub close: u32,
    /// [`EARLY_STOP`] tokenized (it ends in `</think>`)
    pub forced: Vec<u32>,
    /// for the log line
    pub effort: String,
}

impl ThinkBudget {
    /// None: `budget` 0 (unlimited) or a tokenizer without `</think>`.
    pub fn new(tok: &crate::tokenizer::Tok, budget: u32, effort: &str) -> Option<ThinkBudget> {
        if budget == 0 {
            return None;
        }
        let close = tok.token_id("</think>")?;
        let forced = tok.encode(EARLY_STOP).ok().filter(|f| f.contains(&close))?;
        Some(ThinkBudget { hint: None, budget, close, forced, effort: effort.to_string() })
    }
}

/// A job's thinking budget while it runs.
struct ThinkRun {
    b: ThinkBudget,
    hint: Option<Box<crate::think_hint::Hint>>,
    /// tokens of the response checked for `</think>`
    seen: usize,
    /// the reasoning ended (`</think>` generated or forced)
    closed: bool,
    budget_hit: bool,
}

impl ThinkRun {
    /// Interrupt at a work-unit boundary for one hint or the hard budget.
    fn due(&mut self, generated: &[u32]) -> bool {
        if self.closed {
            return false;
        }
        let new = &generated[self.seen.min(generated.len())..];
        self.seen = generated.len();
        self.closed = new.contains(&self.b.close);
        !self.closed
            && (generated.len() >= self.b.budget as usize
                || self
                    .hint
                    .as_mut()
                    .is_some_and(|h| generated.len() + h.ids.len() + 128 < self.b.budget as usize && h.due(new)))
    }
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
    /// per backend sequence (scheduler)
    pub sequences: Vec<SeqStatus>,
    /// KV pool: capacity and tokens reserved (scheduler with a backend that reports it)
    pub kv_pool: Option<(usize, usize)>,
    /// requests run one at a time for now because of a conversation beyond memory (SSD tier)
    pub one_at_a_time: Option<OneAtATime>,
}

/// Why the scheduler runs one request at a time for now (status endpoints / UIs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OneAtATime {
    /// a conversation beyond memory (SSD tier) is running: other requests wait until it ends
    Running,
    /// a request beyond memory waits for the running ones to end, then runs alone (later requests wait behind it)
    Waiting,
}

impl OneAtATime {
    /// One line for people.
    pub fn note(self) -> &'static str {
        match self {
            OneAtATime::Running => {
                "one at a time: a conversation beyond memory (SSD) is running; other requests wait until it ends"
            }
            OneAtATime::Waiting => {
                "one at a time: a conversation beyond memory (SSD) waits for the running requests to end, then runs \
                 alone"
            }
        }
    }
}

/// One backend sequence (status endpoints).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SeqStatus {
    pub seq: usize,
    /// idle | prefill | decode | blocked
    pub state: &'static str,
    pub req_id: Option<u64>,
    pub label: Option<String>,
    pub priority: Option<Priority>,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefilled_tokens: usize,
    pub gen_tokens: usize,
    /// tokens of the conversation the sequence holds (prefix cache)
    pub live_tokens: usize,
    /// KV rows reserved
    pub kv_tokens: usize,
    pub queue_s: f64,
    pub elapsed_s: f64,
    /// the request's prefill clock (its meter): tokens, seconds, running average and fastest chunk; the seconds stop at
    /// the first token (the figures a live line shows, the same ones the finished reply reports)
    pub prefill: crate::timing::Timing,
}

impl SeqStatus {
    /// The figures of the job that runs on the sequence, as they are now.
    fn show(&mut self, p: &Prepared, priority: Priority, prefilled: usize) {
        self.state = if p.generated.is_empty() { "prefill" } else { "decode" };
        self.req_id = Some(p.job.req_id);
        self.label = Some(p.job.label.clone());
        self.priority = Some(priority);
        self.prompt_tokens = p.job.ids.len();
        self.reused_tokens = p.plan.reused;
        self.prefilled_tokens = prefilled;
        self.gen_tokens = p.generated.len();
        self.queue_s = p.queue_s;
        self.elapsed_s = p.t0.elapsed().as_secs_f64();
        self.prefill = p.meter.timing(Instant::now());
    }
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
    /// the thinking budget that ended the reasoning ([`ThinkBudget`]; absent: it ended on its own)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think_budget: Option<u32>,
    /// the speed figures as the clients show them (`crate::timing`)
    pub timing: Timing,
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
    /// set by submit / cancel / resize: the scheduler returns from a long backend run at the next unit boundary
    wake: Arc<AtomicBool>,
    seqs: Mutex<Vec<SeqStatus>>,
    pool: Mutex<Option<(usize, usize)>>,
    /// running jobs (scheduler)
    running: AtomicUsize,
    one_at_a_time: Mutex<Option<OneAtATime>>,
}

type Answer = Option<Box<crate::answer_guard::AnswerGuard>>;
struct Queued {
    answer: Answer,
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
    /// save the conversations for the next start (persistent prefix cache), when no job runs
    Persist(tokio::sync::oneshot::Sender<String>),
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
        Self::start_sched(make_backend, cache, SchedConfig::default(), on_status)
    }

    /// As `start_with_status`, with the scheduler settings (concurrency).
    pub fn start_sched<F, S>(
        make_backend: F,
        cache: StateCache,
        sched: SchedConfig,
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
            wake: Arc::new(AtomicBool::new(false)),
            seqs: Mutex::new(Vec::new()),
            pool: Mutex::new(None),
            running: AtomicUsize::new(0),
            one_at_a_time: Mutex::new(None),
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
                if backend.stepwise() {
                    scheduler(backend, cache, rx, sh, sched)
                } else {
                    worker(backend, cache, rx, sh)
                }
            })
            .expect("spawning worker thread");
        (Self { tx, shared }, handle)
    }

    /// Queue a job; the handle cancels it (skipped if still queued, stopped early if running and the backend
    /// supports it).
    pub fn submit(&self, job: Job) -> Result<CancelHandle, String> {
        self.submit_chat(job, None)
    }
    pub(crate) fn submit_chat(&self, job: Job, answer: Answer) -> Result<CancelHandle, String> {
        let seq = self.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let cancelled = Arc::new(AtomicBool::new(false));
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        if self.tx.send(Msg::Job(Queued { job, answer, seq, cancelled: cancelled.clone() })).is_err() {
            self.shared.queued.fetch_sub(1, Ordering::Relaxed);
            return Err("model worker is not running".to_string());
        }
        self.shared.wake.store(true, Ordering::Relaxed);
        let shared = self.shared.clone();
        Ok(CancelHandle::new(move || {
            cancelled.store(true, Ordering::Relaxed);
            shared.wake.store(true, Ordering::Relaxed);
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
        self.shared.wake.store(true, Ordering::Relaxed);
        rx.await.map_err(|_| ResizeError::Failed("model worker stopped".into()))?
    }

    /// Saves the idle sequences' conversations for the next start (`SchedConfig::persist`), after the running jobs;
    /// a summary for the log.
    pub async fn persist(&self) -> String {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self.tx.send(Msg::Persist(tx)).is_err() {
            return "model worker is not running".into();
        }
        self.shared.wake.store(true, Ordering::Relaxed);
        rx.await.unwrap_or_else(|_| "model worker stopped".into())
    }

    pub fn status(&self) -> EngineStatus {
        let (state, load_s) = self.shared.state.lock().unwrap().clone();
        EngineStatus {
            state,
            load_s,
            can_cancel: matches!(self.shared.backend_cancel.get(), Some(Some(_))),
            busy: self.shared.current.lock().unwrap().is_some() || self.shared.running.load(Ordering::Relaxed) > 0,
            queued: self.shared.queued.load(Ordering::Relaxed),
            jobs_done: self.shared.done.load(Ordering::Relaxed),
            live_tokens: *self.shared.live_tokens.lock().unwrap(),
            last: self.shared.last.lock().unwrap().clone(),
            sequences: self.shared.seqs.lock().unwrap().clone(),
            kv_pool: *self.shared.pool.lock().unwrap(),
            one_at_a_time: *self.shared.one_at_a_time.lock().unwrap(),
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
            Msg::Persist(reply) => {
                let _ = reply.send("not supported by this backend".into());
                continue;
            }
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
                timing: None,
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

/// A job after its prefix-cache plan: what the backend generates and what the end needs.
struct Prepared {
    job: Job,
    plan: Plan,
    source: String,
    queue_s: f64,
    t0: Instant,
    generated: Vec<u32>,
    answer: Answer,
    first: Option<(End, Vec<(String, u64)>)>,
    hidden: bool,
    /// thinking budget (scheduler only)
    think: Option<ThinkRun>,
    /// `generated[..resumed]` came before the backend's current generation (the reasoning the budget ended and the
    /// early-stop text); 0: one generation
    resumed: usize,
    /// the speed figures (`crate::timing`)
    meter: Meter,
}

impl Prepared {
    fn emit(&mut self, t: u32) {
        if let Some(g) = &mut self.answer {
            g.token(t, &self.job.events);
        } else {
            let _ = self.job.events.send(WorkerEvent::Token(t));
        }
    }
    fn sampled(&mut self, t: u32) -> bool {
        self.meter.token(t, Instant::now());
        self.generated.push(t);
        self.emit(t);
        self.think.as_mut().is_some_and(|k| k.due(&self.generated)) || self.answer.as_ref().is_some_and(|g| g.due())
    }
    fn flush_answer(&mut self) {
        if let Some(mut g) = self.answer.take() {
            g.flush(&self.job.events);
        }
    }

    fn remainder(&self) -> &[u32] {
        &self.job.ids[self.plan.reused..]
    }

    /// The backend's current generation has produced no token yet (it is prefilling).
    fn prefilling(&self) -> bool {
        self.generated.len() == self.resumed
    }
}

/// Plans the job's prefix reuse, issues the backend ops and sends `Started`. `rows`: rows per prefill chunk of that many
/// prompt tokens (0: the backend's).
fn prepare_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    mut job: Job,
    rows: impl Fn(usize) -> usize,
) -> Prepared {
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
    let (before, rest) = job.ids.split_at(plan.reused);
    let first = plan.checkpoints.iter().map(|c| c.0).min().unwrap_or(rest.len()).min(rest.len());
    backend.prefill_soon(before, &rest[..first], rows(rest.len()));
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
    let remainder = job.ids.len() - plan.reused;
    // cached = the client's prompt tokens minus those prefilled (with a text match the prompt's tokens differ)
    let cached = n_prompt.saturating_sub(remainder);
    let _ = job.events.send(WorkerEvent::Started { reused: cached, base: source.clone() });
    let think = job.think.take().map(|mut b| ThinkRun {
        hint: b.hint.take().and_then(|src| crate::think_hint::Hint::new(src.0)).map(Box::new),
        b,
        seen: 0,
        closed: false,
        budget_hit: false,
    });
    let mut meter = Meter::new(job.enqueued, remainder, job.reasoning_end);
    meter.set_cached_tokens(cached);
    Prepared {
        job,
        plan,
        source,
        queue_s,
        t0: Instant::now(),
        generated: Vec::new(),
        answer: None,
        first: None,
        hidden: false,
        think,
        resumed: 0,
        meter,
    }
}

/// Continue the live KV state with the last sampled token and the inserted text.
/// A hint keeps the reasoning open. Only the hard budget consumes the closing tag.
fn continue_job(backend: &mut dyn Backend, p: &mut Prepared, first: End, seq: usize) -> (Vec<u32>, u32, Sampling) {
    let reasoning = p.generated.len();
    let answer = p.answer.as_ref().is_some_and(|g| g.due());
    let (insert, close, hidden) = if answer {
        let g = p.answer.take().unwrap();
        (g.instruction, false, true)
    } else {
        let k = p.think.as_mut().expect("thinking budget");
        k.budget_hit = reasoning >= k.b.budget as usize;
        k.closed = k.budget_hit;
        let hint = k.hint.take();
        if k.budget_hit {
            (k.b.forced.clone(), true, false)
        } else {
            p.answer = None; // one corrective intervention per response
            (hint.expect("hint due").ids, false, true)
        }
    };
    if let Some((prior, cps)) = &mut p.first {
        prior.decode_s += first.prefill_s + first.decode_s;
        cps.extend(backend.take_checkpoints());
    } else {
        p.first = Some((first, backend.take_checkpoints()));
    }
    p.hidden |= hidden;
    let mut ids = vec![*p.generated.last().expect("generated tokens")];
    ids.extend_from_slice(&insert);
    for &t in &insert {
        p.generated.push(t);
        if !hidden {
            p.emit(t);
        }
    }
    p.meter.forced(&insert, Instant::now());
    p.resumed = p.generated.len();
    let max_new = (p.job.max_new as usize).saturating_sub(p.generated.len()).max(1) as u32;
    let mut s = p.job.sampling.clone();
    if !answer && !close {
        tracing::info!(
            "req#{} seq={seq}: thinking hint after {reasoning} tokens, live continuation with {} input tokens",
            p.job.req_id,
            ids.len()
        );
        return (ids, max_new, s);
    }
    if let Some(once) = s.ban.once.take() {
        s.ban.ids.push(once);
        s.ban.ids.sort_unstable();
    }
    if answer {
        tracing::info!("req#{} seq={seq}: answer loop recovery from live KV", p.job.req_id);
        return (ids, max_new, s);
    }
    let k = p.think.as_ref().unwrap();
    tracing::info!(
        "req#{} [{}] seq={seq}: thinking budget reached ({reasoning} reasoning tokens, budget {}, effort {}): \
         reasoning ended with the early-stop text",
        p.job.req_id,
        p.job.label,
        k.b.budget,
        k.b.effort
    );
    (ids, max_new, s)
}

/// The end of a job's generation: prefix-cache bookkeeping, checkpoints, the log line, `End` / `Error`. Returns its
/// figures when it ended without an error.
fn finish_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    p: Prepared,
    result: anyhow::Result<End>,
    extra: &str,
) -> Option<LastJob> {
    let mut p = p;
    p.flush_answer();
    let Prepared { job, plan, source, queue_s, t0, generated, think, resumed, meter, first, hidden, .. } = p;
    let send = |ev: WorkerEvent| {
        let _ = job.events.send(ev);
    };
    let remainder = &job.ids[plan.reused..];
    let budget = think.filter(|k| k.budget_hit).map(|k| k.b.budget);
    let (first, mut saved) = match first {
        Some((e, cps)) => (Some(e), cps),
        None => (None, Vec::new()),
    };
    match result {
        Ok(end) => {
            if hidden || (end.reason == EndReason::Cancelled && generated.len() == resumed) {
                // Never reuse or persist a private continuation as the visible history.
                // stopped inside the prefill: live / snap are not what the cache would assume
                cache.invalidate();
            } else {
                cache.after_gen_resumed(&job.ids, &generated, Some(end.context), resumed);
            }
            // one generation for the client and the figures
            let end = match first {
                Some(f) => End {
                    n_prompt: f.n_prompt,
                    n_gen: generated.len(),
                    prefill_s: f.prefill_s,
                    decode_s: f.decode_s + end.prefill_s + end.decode_s,
                    ..end
                },
                None => end,
            };
            let timing = meter.timing(Instant::now());
            let end = End { timing: Some(timing.clone()), ..end };
            saved.extend(backend.take_checkpoints());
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
                think_budget: budget,
                timing,
            };
            let think = budget.map(|b| format!(" think_budget={b}")).unwrap_or_default();
            tracing::info!(
                "req#{} [{}] prompt={} reused={} ({}) sent={} gen={} end={} prefill={:.2}s ({:.0} tok/s) decode={:.2}s ({:.1} tok/s) queue={:.2}s total={:.2}s ctx={} thermal={}{}{}",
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
                think,
                extra,
            );
            send(WorkerEvent::End(end));
            Some(last)
        }
        Err(e) => {
            tracing::error!("req#{} [{}] generation failed: {e:#}", job.req_id, job.label);
            recover(backend, cache);
            // (the checkpoints of a first generation the thinking budget ended are the prompt's: kept)
            let lost = backend.take_checkpoints().into_iter().map(|c| c.0);
            for n in lost.chain(cache.checkpoints_saved(&job.ids, &saved)) {
                let _ = backend.drop_slot(&n);
            }
            send(WorkerEvent::Error(format!("model backend error: {e:#}")));
            None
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
    let mask = job.mask.take();
    let mut p = prepare_job(backend, cache, job, |_| 0);
    // a cancel that raced with the start of `generate` (a backend may clear its flag there) is re-applied here
    let reassert = || {
        if let Some(b) = bc {
            if cancelled.load(Ordering::Relaxed) && !b.load(Ordering::Relaxed) {
                b.store(true, Ordering::Relaxed);
            }
        }
    };
    let masked = mask.map_or(Ok(()), |m| backend.set_mask(m));
    let mut generated = Vec::new();
    let meter = &mut p.meter;
    meter.resume(Instant::now());
    let result = masked.and_then(|()| {
        let ev = p.job.events.clone();
        backend.generate(p.plan.from, &p.job.ids[p.plan.reused..], p.job.max_new, &p.job.sampling, &mut |e| {
            reassert();
            match e {
                GenEvent::Token(t) => {
                    meter.token(t, Instant::now());
                    generated.push(t);
                    let _ = ev.send(WorkerEvent::Token(t));
                }
                GenEvent::Progress(d, n) => {
                    meter.progress(d, Instant::now());
                    let _ = ev.send(WorkerEvent::Progress(d, n));
                }
                GenEvent::Checkpoint(..) => {}
            }
        })
    });
    p.generated = generated;
    finish_job(backend, cache, p, result, "")
}

// ------------------------------------------------------------------------------------------------- scheduler

/// An active job of the scheduler (one per backend sequence).
struct Active {
    p: Prepared,
    seq: u64,
    cancelled: Arc<AtomicBool>,
    priority: Priority,
    /// GPU time received within its class (prefilling: weighted by priority; decoding: plain), stride scheduling: the
    /// smallest of the class runs next
    vtime: f64,
    /// no work unit has run yet (it runs before everything else)
    fresh: bool,
    /// the KV pool has no room for its next unit
    blocked: bool,
    /// prompt tokens prefilled so far (progress)
    prefilled: usize,
    /// GPU seconds of this job's work units, and of the other jobs' while it was active (interleaving cost)
    busy_s: f64,
    waited_s: f64,
    /// constrained decoding (structured outputs): not in merged passes
    masked: bool,
    /// tokens it got from merged passes
    merged: usize,
}

/// Prompt tokens still to prefill above which a job's prefill is split into `SchedConfig::interleave_rows` chunks
/// while other jobs decode.
const LONG_PREFILL: usize = 2048;

/// Rows of KV a new job asks for beyond its prompt before it starts (the rest grows on demand).
const ADMIT_MARGIN: usize = 256;

/// Share of the GPU time the prefilling jobs get while other jobs decode (and the decoding ones the rest). Measured
/// on v0.2.0 with the old per-priority weights everywhere: Zed's 16K-token prompt (main) beside the app's long answer
/// (interactive) got 20 % of the GPU, 94 tok/s instead of ~600.
pub const PREFILL_SHARE: f64 = 0.5;

/// Scheduling classes ([`Sched::pick`]).
const PRE: usize = 0;
const DEC: usize = 1;

/// The class of an active job: prefilling until its first token, then decoding.
fn class_of(a: &Active) -> usize {
    if a.p.generated.is_empty() {
        PRE
    } else {
        DEC
    }
}

/// Weight of a job's GPU time within its class.
fn class_weight(a: &Active, class: usize) -> f64 {
    if class == PRE {
        a.priority.weight()
    } else {
        1.0
    }
}

/// The share of the GPU time of a class while both have runnable jobs.
fn class_share(class: usize) -> f64 {
    if class == PRE {
        PREFILL_SHARE
    } else {
        1.0 - PREFILL_SHARE
    }
}

struct Sched {
    backend: Box<dyn Backend>,
    caches: Vec<StateCache>,
    acts: Vec<Option<Active>>,
    /// last use of each sequence (LRU eviction / placement)
    used: Vec<u64>,
    tick: u64,
    queue: Vec<Queued>,
    shared: Arc<Shared>,
    cfg: SchedConfig,
    /// last status update
    published: Instant,
    /// GPU time of the prefilling / decoding class, each divided by its share, counted while both have runnable jobs
    /// (`contended`, set by [`Sched::pick`] for the unit it picks)
    clock: [f64; 2],
    contended: bool,
    /// the sequence that is beyond RAM (`PoolStatus::long`; refreshed at every admission and status update)
    long: Option<usize>,
    /// largest beyond-RAM context of the backend (`PoolStatus::long_max`; 0: none) and the KV pool's capacity
    long_max: usize,
    capacity: usize,
}

impl Sched {
    fn n(&self) -> usize {
        self.acts.len()
    }

    fn select(&mut self, slot: usize) -> anyhow::Result<()> {
        self.backend.select(slot)
    }

    /// Ends a queued job that was cancelled.
    fn skip(&mut self, q: Queued) {
        tracing::info!("req#{} [{}] cancelled while queued", q.job.req_id, q.job.label);
        let _ = q.job.events.send(WorkerEvent::End(End {
            reason: EndReason::Cancelled,
            n_prompt: 0,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            timing: None,
        }));
        self.shared.done.fetch_add(1, Ordering::Relaxed);
    }

    /// Saves the conversations for the next start (`SchedConfig::persist`): idle sequences, most recently used first.
    fn persist_all(&mut self) -> String {
        let Some(pc) = self.cfg.persist.clone() else { return "off".into() };
        if let Some(l) = self.backend.pool().and_then(|p| p.long) {
            // not saved (its file goes with the process), and the other sequences cannot be selected beside it
            self.drop_long(l);
        }
        let _ = std::fs::remove_dir_all(&pc.dir);
        if let Err(e) = std::fs::create_dir_all(&pc.dir) {
            return format!("{}: {e}", pc.dir.display());
        }
        let mut order: Vec<usize> =
            (0..self.n()).filter(|&i| self.acts[i].is_none() && self.caches[i].live_len() >= pc.min_tokens).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.used[i]));
        let (mut total, mut index, mut notes) = (0u64, Vec::new(), Vec::new());
        for i in order {
            let ids = self.caches[i].live().unwrap_or_default().to_vec();
            // what it will take (about 13 KB per token with INT8 KV and MTP), against the cap and the free space
            let est = ids.len() as u64 * 13_000;
            if total + est > pc.max_bytes {
                notes.push(format!(
                    "sequence {i} ({} tokens) over the {} GB cap",
                    ids.len(),
                    pc.max_bytes as f64 / 1e9
                ));
                continue;
            }
            if free_bytes(&pc.dir).is_none_or(|f| f < est + pc.min_free) {
                notes.push(format!("sequence {i}: not enough free disk space"));
                break;
            }
            let path = pc.dir.join(format!("seq{i}"));
            match self.select(i).and_then(|_| self.backend.persist(&path)) {
                Ok(Some(bytes)) => {
                    total += bytes;
                    index.push(serde_json::json!({"file": format!("seq{i}"), "model": pc.model, "tokens": ids}));
                    notes.push(format!("sequence {i}: {} tokens, {:.2} GB", ids.len(), bytes as f64 / 1e9));
                }
                Ok(None) => {}
                Err(e) => notes.push(format!("sequence {i}: {e:#}")),
            }
        }
        if index.is_empty() {
            let _ = std::fs::remove_dir_all(&pc.dir);
            return format!("nothing saved {notes:?}");
        }
        let n = index.len();
        if let Err(e) = std::fs::write(pc.dir.join("index.json"), serde_json::Value::Array(index).to_string()) {
            return format!("index: {e}");
        }
        format!("{n} conversations saved to {} ({:.2} GB): {}", pc.dir.display(), total as f64 / 1e9, notes.join("; "))
    }

    /// Loads the conversations saved by `persist_all` (at start; the files are deleted afterwards).
    fn load_persisted(&mut self) {
        let Some(pc) = self.cfg.persist.clone() else { return };
        let Ok(text) = std::fs::read_to_string(pc.dir.join("index.json")) else { return };
        let entries: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap_or_default();
        let mut loaded = 0;
        for (i, en) in entries.iter().take(self.n()).enumerate() {
            let (Some(file), Some(tokens)) = (en["file"].as_str(), en["tokens"].as_array()) else { continue };
            // computed by another model (or saved before the model was named): its KV does not fit this one; or with
            // another setting of the backend (Backend::arithmetic)
            if !pc.model.is_empty() && en["model"].as_str() != Some(pc.model.as_str()) {
                tracing::info!("sequence {i}: saved conversation is from another model or setting: not restored");
                continue;
            }
            let ids: Vec<u32> = tokens.iter().filter_map(|t| t.as_u64().map(|t| t as u32)).collect();
            let t = Instant::now();
            match self.select(i).and_then(|_| self.backend.load_persisted(&pc.dir.join(file))) {
                Ok(Some(pos)) if pos == ids.len() => {
                    self.caches[i].adopt(&ids);
                    self.tick += 1;
                    self.used[i] = self.tick;
                    loaded += 1;
                    tracing::info!(
                        "sequence {i}: conversation of {pos} tokens restored from disk in {:.2} s",
                        t.elapsed().as_secs_f64()
                    );
                }
                Ok(other) => {
                    tracing::warn!("sequence {i}: saved conversation not restored ({other:?} of {} tokens)", ids.len());
                    let _ = self.select(i).and_then(|_| self.backend.release());
                    self.caches[i].did_reset();
                }
                Err(e) => {
                    tracing::warn!("sequence {i}: saved conversation not restored: {e:#}");
                    let _ = self.select(i).and_then(|_| self.backend.release());
                    self.caches[i].did_reset();
                }
            }
        }
        let _ = std::fs::remove_dir_all(&pc.dir);
        if loaded > 0 {
            tracing::info!("persistent prefix cache: {loaded} conversations restored");
        }
    }

    /// Frees the KV of an idle sequence other than `keep` (least recently used first). The sequence's live state is
    /// lost (its checkpoints and slots stay). Returns whether one was freed.
    fn evict_idle(&mut self, keep: usize) -> bool {
        let pool = self.backend.pool();
        let holds = |i: usize| match &pool {
            Some(p) => p.seqs.get(i).is_some_and(|s| s.0 > 0),
            // unknown occupancy: only sequences holding a conversation (a no-op release must not count)
            None => self.caches[i].live_len() > 0,
        };
        let mut cands: Vec<usize> =
            (0..self.n()).filter(|&i| i != keep && self.acts[i].is_none() && holds(i)).collect();
        cands.sort_by_key(|&i| self.used[i]);
        let Some(&j) = cands.first() else { return false };
        // SSD-tiered KV (track E) keeps the conversation; otherwise its KV is dropped
        match self.select(j).and_then(|_| self.backend.swap_out()) {
            Ok(true) => {
                tracing::info!("sequence {j}: KV swapped out (pool short)");
                return true;
            }
            Ok(false) => {}
            Err(e) => tracing::warn!("sequence {j}: swap out failed: {e:#}"),
        }
        let r = self.select(j).and_then(|_| self.backend.release());
        match r {
            Ok(()) => {
                self.caches[j].did_reset();
                tracing::info!("sequence {j}: KV released (pool short)");
            }
            Err(e) => {
                tracing::error!("sequence {j}: release failed: {e:#}");
                self.caches[j].invalidate();
            }
        }
        true
    }

    /// The free sequence for `ids`: most prompt tokens reused (its own cache, or a prefix another sequence holds:
    /// copied, see `borrow_prefix`), then one whose conversation is not displaced (empty, or continued by `ids`),
    /// then the least recently used.
    fn place(&self, ids: &[u32]) -> Option<usize> {
        let shared: Vec<usize> = (0..self.n()).map(|j| self.shared_from(j, ids).map_or(0, |c| c.1.len())).collect();
        (0..self.n()).filter(|&i| self.acts[i].is_none()).max_by_key(|&i| {
            let own = self.caches[i].reusable(ids);
            let other = (0..self.n()).filter(|&j| j != i).map(|j| shared[j]).max().unwrap_or(0);
            let live = self.caches[i].live_len();
            let keeps = live == 0 || own == live;
            (own.max(other), keeps, std::cmp::Reverse(self.used[i]), std::cmp::Reverse(i))
        })
    }

    /// A checkpoint of sequence `j` whose KV rows it holds now and keeps until the copy: below its running job's
    /// reused prefix when it is busy (the job's prefill overwrites the rows past it).
    fn shared_from(&self, j: usize, ids: &[u32]) -> Option<(String, Vec<u32>)> {
        if self.long == Some(j) {
            // a beyond-RAM sequence's pool pages are its page cache, not its rows
            return None;
        }
        match &self.acts[j] {
            // rows [0, reused + prefilled) of the running job's prompt are written and stay
            Some(a) => {
                let job = &a.p.job.ids;
                let written = if a.p.generated.is_empty() { a.p.plan.reused + a.prefilled } else { job.len() };
                self.caches[j].checkpoint_where(ids, |cp| cp.len() <= written && job.starts_with(cp))
            }
            None => self.caches[j].shared_checkpoint(ids),
        }
    }

    /// `ids` shares a long prefix with a running job that is still prefilling it: better to wait for that job's
    /// checkpoint (the next admission copies the prefix) than to prefill the same tokens twice at once (agents'
    /// subagents: one ~20K system prompt + tools).
    fn waits_for_prefix(&self, ids: &[u32]) -> bool {
        self.acts.iter().flatten().any(|a| {
            let job = &a.p.job.ids;
            let shared = ids.iter().zip(job.iter()).take_while(|(x, y)| x == y).count();
            let written = a.p.plan.reused + a.prefilled;
            a.p.generated.is_empty() && shared >= LONG_PREFILL && written + LONG_PREFILL / 2 < shared
        })
    }

    /// `ids` continues the conversation of a running job (its prompt is a proper prefix of `ids`).
    fn continues_running(&self, ids: &[u32]) -> bool {
        self.acts.iter().flatten().any(|a| {
            let p = &a.p.job.ids;
            p.len() >= 64 && ids.len() > p.len() && ids[..p.len()] == p[..]
        })
    }

    /// The queued job to admit next: best priority first, FIFO within one; a job that continues a running job's
    /// conversation (its prompt starts with that job's whole prompt: the next turn, e.g. after a stop) waits for that
    /// sequence, and one that shares a long prefix still being prefilled waits for its checkpoint.
    fn next_queued(&self) -> Option<usize> {
        let mut order: Vec<usize> = (0..self.queue.len()).collect();
        order.sort_by_key(|&i| (self.queue[i].job.priority, self.queue[i].seq));
        order.into_iter().find(|&i| {
            let ids = &self.queue[i].job.ids;
            !self.continues_running(ids) && !self.waits_for_prefix(ids)
        })
    }

    /// The job will not fit the KV pool (prompt + max_new tokens: the backend's measure) and the backend serves it
    /// beyond RAM (`PoolStatus::long_max`): it runs alone.
    fn is_long(&self, job: &Job) -> bool {
        self.long_max > 0 && self.capacity > 0 && job.ids.len() + job.max_new as usize > self.capacity
    }

    /// The next job to admit is beyond RAM and waits for the running jobs to end.
    fn long_waits(&self) -> bool {
        self.long_max > 0
            && self.acts.iter().any(|a| a.is_some())
            && self.next_queued().is_some_and(|i| self.is_long(&self.queue[i].job))
    }

    /// Ends the idle conversation beyond RAM on sequence `l` (its SSD file is deleted; its next turn reads it again):
    /// another conversation needs the KV pool, or the sequences.
    fn drop_long(&mut self, l: usize) {
        match self.select(l).and_then(|_| self.backend.release()) {
            Ok(()) => {
                tracing::info!(
                    "sequence {l}: conversation beyond RAM released (another conversation needs the memory)"
                );
                self.caches[l].did_reset();
            }
            Err(e) => {
                tracing::error!("sequence {l}: release of the conversation beyond RAM failed: {e:#}");
                self.caches[l].invalidate();
            }
        }
        self.long = None;
    }

    /// Starts queued jobs on free sequences while the KV pool has room (best priority first, FIFO within one).
    fn admit(&mut self) {
        loop {
            let cancelled: Vec<usize> =
                (0..self.queue.len()).filter(|&i| self.queue[i].cancelled.load(Ordering::Relaxed)).collect();
            for i in cancelled.into_iter().rev() {
                let q = self.queue.remove(i);
                self.shared.queued.fetch_sub(1, Ordering::Relaxed);
                self.skip(q);
            }
            if self.queue.is_empty() {
                return;
            }
            if let Some(p) = self.backend.pool().filter(|_| self.long_max > 0) {
                (self.long, self.capacity) = (p.long, p.capacity);
            }
            if self.long.is_some_and(|l| self.acts[l].is_some()) {
                // a job beyond RAM runs alone: nothing else starts until it ends
                return;
            }
            let Some(qi) = self.next_queued() else { return };
            let long_job = self.is_long(&self.queue[qi].job);
            if long_job && self.acts.iter().any(|a| a.is_some()) {
                // it runs alone: it waits for the running jobs to end (and the jobs queued after it wait behind it)
                return;
            }
            let Some(slot) = self.place(&self.queue[qi].job.ids) else { return };
            if let Some(l) = self.long.filter(|&l| l != slot) {
                // an idle conversation beyond RAM holds the whole pool, and no other sequence can run beside it
                self.drop_long(l);
            }
            if long_job {
                // the pool becomes its page cache: every other sequence gives its KV up (swapped out or released)
                for _ in 0..self.n() {
                    if !self.evict_idle(slot) {
                        break;
                    }
                }
            }
            if let Err(e) = self.select(slot) {
                tracing::error!("sequence {slot}: select failed: {e:#}");
                return;
            }
            // a prefix another sequence holds is mapped first (paged KV: its pages are shared, not copied), so the
            // reservation below only needs the rows that are new
            let (ids, req_id) = (self.queue[qi].job.ids.clone(), self.queue[qi].job.req_id);
            self.borrow_prefix(slot, &ids, req_id);
            if self.select(slot).is_err() {
                return;
            }
            let mut need = self.queue[qi].job.ids.len().max(self.caches[slot].live_len()) + ADMIT_MARGIN;
            if let Some(p) = self.backend.pool().filter(|p| p.capacity > 0) {
                need = need.min(p.capacity);
            }
            let fits = loop {
                match self.backend.reserve(need) {
                    Ok(true) => break true,
                    Ok(false) => {
                        if !self.evict_idle(slot) {
                            break false;
                        }
                        if self.select(slot).is_err() {
                            break false;
                        }
                    }
                    Err(e) => {
                        tracing::error!("sequence {slot}: reserve failed: {e:#}");
                        break false;
                    }
                }
            };
            if !fits {
                if self.acts.iter().all(|a| a.is_none()) {
                    // nothing will free memory: the prompt does not fit the pool at all; let the backend refuse it
                    tracing::warn!("req#{}: {need} KV rows do not fit the pool", self.queue[qi].job.req_id);
                } else {
                    return;
                }
            }
            let q = self.queue.remove(qi);
            self.shared.queued.fetch_sub(1, Ordering::Relaxed);
            self.start(slot, q);
        }
    }

    /// A prefix of `ids` that another sequence holds (a checkpoint of its conversation over its KV rows, e.g. the
    /// system prompt and tools shared by an agent's subagents) and that reuses more than the sequence's own cache:
    /// the checkpoint is restored on `slot` over the other sequence's KV pages (shared, refcounted; the partial last
    /// page is copied when written).
    fn borrow_prefix(&mut self, slot: usize, ids: &[u32], req_id: u64) {
        const MIN_GAIN: usize = 64;
        let local = self.caches[slot].reusable(ids);
        let best = (0..self.n())
            .filter(|&j| j != slot)
            .filter_map(|j| self.shared_from(j, ids).map(|(name, cp)| (j, name, cp)))
            .max_by_key(|c| c.2.len());
        let Some((j, name, cp)) = best.filter(|c| c.2.len() >= local + MIN_GAIN) else { return };
        let r = self.select(slot).and_then(|_| self.backend.load_checkpoint(&name, crate::backend::KvSource::Seq(j)));
        match r {
            Ok(()) => {
                tracing::info!(
                    "req#{req_id} sequence {slot}: {} prompt tokens from sequence {j} (checkpoint {name}, KV pages shared)",
                    cp.len()
                );
                self.caches[slot].adopt(&cp);
            }
            Err(e) => {
                tracing::warn!("req#{req_id} sequence {slot}: prefix copy from sequence {j} failed: {e:#}");
                self.caches[slot].invalidate();
            }
        }
    }

    fn start(&mut self, slot: usize, q: Queued) {
        self.borrow_prefix(slot, &q.job.ids, q.job.req_id);
        let Queued { mut job, seq, cancelled, answer } = q;
        let (events, req_id) = (job.events.clone(), job.req_id);
        let priority = job.priority;
        let mask = job.mask.take();
        let masked = mask.is_some();
        if masked {
            // the mask belongs to the first generation: no continuation after a thinking budget
            job.think = None;
        }
        let decoding = self.decoding_beside(slot);
        let (alone, interleave) = (self.cfg.alone_rows, self.cfg.interleave_rows);
        let backend = self.backend.as_mut();
        let cache = &mut self.caches[slot];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let rows = |left| if decoding && left > LONG_PREFILL { interleave } else { alone };
            let mut p = prepare_job(backend, cache, job, rows);
            if !masked {
                p.answer = answer;
            }
            let r = mask
                .map_or(Ok(()), |m| backend.set_mask(m))
                .and_then(|()| backend.start(p.plan.from, p.remainder(), p.job.max_new, &p.job.sampling));
            (p, r)
        }));
        self.tick += 1;
        self.used[slot] = self.tick;
        match r {
            Ok((p, Ok(()))) => {
                // it runs first anyway (`fresh`); afterwards it competes with the other prefilling jobs from their
                // smallest time (no credit for the time it did not exist)
                let vtime = self.class_min(PRE).unwrap_or(0.0);
                self.shared.running.fetch_add(1, Ordering::Relaxed);
                self.acts[slot] = Some(Active {
                    p,
                    seq,
                    cancelled,
                    priority,
                    vtime,
                    fresh: true,
                    blocked: false,
                    prefilled: 0,
                    busy_s: 0.0,
                    waited_s: 0.0,
                    masked,
                    merged: 0,
                });
            }
            Ok((p, Err(e))) => {
                finish_job(self.backend.as_mut(), &mut self.caches[slot], p, Err(e), "");
                self.shared.done.fetch_add(1, Ordering::Relaxed);
            }
            Err(p) => {
                let msg =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                let msg = format!("model worker panicked: {}", msg.unwrap_or_default());
                tracing::error!("req#{req_id} {msg}");
                recover(self.backend.as_mut(), &mut self.caches[slot]);
                let _ = events.send(WorkerEvent::Error(msg));
                self.shared.done.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Smallest time of the active jobs of `class` (None: none).
    fn class_min(&self, class: usize) -> Option<f64> {
        self.acts.iter().flatten().filter(|a| class_of(a) == class).map(|a| a.vtime).min_by(f64::total_cmp)
    }

    /// The next job to run (not blocked, unless cancelled: it ends now):
    /// 1. a job that has not run yet (best priority, then the oldest): a short prompt's first token, a long one's first
    ///    chunk, come at once;
    /// 2. the class (prefilling / decoding) whose clock (its GPU time divided by its share, [`PREFILL_SHARE`]) is
    ///    behind, when both have runnable jobs (the clocks only count such units: no class banks time or keeps a debt
    ///    from a time it ran alone), and never two prompt chunks in a row;
    /// 3. within the class the smallest time (prefilling: weighted by priority, but a prompt with at most one chunk
    ///    ([`LONG_PREFILL`]) left first; decoding: equal shares).
    fn pick(&mut self) -> Option<usize> {
        let runnable = |a: &Active| !a.blocked || a.cancelled.load(Ordering::Relaxed);
        let cands: Vec<usize> = (0..self.n()).filter(|&i| self.acts[i].as_ref().is_some_and(runnable)).collect();
        let act = |i: usize| self.acts[i].as_ref().unwrap();
        // the shares only count while both classes have runnable jobs: otherwise no class banks time or keeps a debt
        // (e.g. a job that ran alone through its prompt and part of its answer in one call)
        let has = |c: usize| cands.iter().any(|&i| class_of(act(i)) == c);
        let (pre, dec) = (has(PRE), has(DEC));
        self.contended = pre && dec;
        if !self.contended {
            let m = self.clock[PRE].max(self.clock[DEC]);
            self.clock = [m, m];
        }
        // a new job goes first: a short prompt's first token, a long one's first chunk
        if let Some(&i) = cands.iter().filter(|&&i| act(i).fresh).min_by_key(|&&i| (act(i).priority, act(i).seq)) {
            return Some(i);
        }
        let class = if pre && (!dec || self.clock[PRE] <= self.clock[DEC]) { PRE } else { DEC };
        if self.contended && class == PRE {
            // what the answers took beyond their share is not made up for with a second chunk in a row: a chunk may take
            // more than a second, and they stand still meanwhile
            self.clock[PRE] = self.clock[DEC];
        }
        let act = |i: usize| self.acts[i].as_ref().unwrap();
        // (of several prompts, one whose first token is at most one chunk away goes first)
        let far =
            |a: &Active| class == PRE && a.p.job.ids.len().saturating_sub(a.p.plan.reused + a.prefilled) > LONG_PREFILL;
        cands.into_iter().filter(|&i| class_of(act(i)) == class).min_by(|&a, &b| {
            let (x, y) = (act(a), act(b));
            (far(x).cmp(&far(y)))
                .then(x.vtime.total_cmp(&y.vtime))
                .then(x.priority.cmp(&y.priority))
                .then(x.seq.cmp(&y.seq))
        })
    }

    /// Books `dt` seconds of GPU time of `a`, which was in `class` when its unit started: its time within the class,
    /// the class clock. A job that got its first token moves to the decoding class at the smallest time there.
    fn charge(&mut self, a: &mut Active, class: usize, dt: f64) {
        a.fresh = false;
        a.vtime += dt / class_weight(a, class);
        if self.contended {
            self.clock[class] += dt / class_share(class);
        }
        if class == PRE && class_of(a) == DEC {
            // (`a` is not in `self.acts` while it runs)
            a.vtime = self.class_min(DEC).unwrap_or(0.0);
        }
    }

    /// The next work for the picked job on `slot`: if it decodes and other jobs decode too, one merged pass over up
    /// to `Backend::merged_rows` decoding jobs (one row each, smallest weighted time first; track C2), else its own
    /// unit(s).
    fn step(&mut self, slot: usize) {
        let merging = |a: &Active| !a.blocked && !a.masked && !a.p.prefilling() && !a.cancelled.load(Ordering::Relaxed);
        if self.backend.merged() && self.acts[slot].as_ref().is_some_and(merging) {
            let mut group: Vec<usize> = (0..self.n()).filter(|&i| self.acts[i].as_ref().is_some_and(merging)).collect();
            if group.len() >= 2 {
                group.sort_by(|&x, &y| {
                    let (a, b) = (self.acts[x].as_ref().unwrap(), self.acts[y].as_ref().unwrap());
                    a.vtime.total_cmp(&b.vtime).then(a.priority.cmp(&b.priority))
                });
                group.truncate(self.backend.merged_rows().max(2));
                if !group.contains(&slot) {
                    let last = group.len() - 1;
                    group[last] = slot;
                }
                group.sort_unstable();
                return self.run_merged(group);
            }
        }
        self.run(slot)
    }

    /// One merged decode pass over the jobs on `group`.
    fn run_merged(&mut self, group: Vec<usize>) {
        let mut acts: Vec<Active> = group.iter().map(|&q| self.acts[q].take().unwrap()).collect();
        let t = Instant::now();
        let backend = self.backend.as_mut();
        let r = {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                backend.run_merged(&group, &mut |q, e| {
                    if let (Some(i), GenEvent::Token(t)) = (group.iter().position(|&slot| slot == q), e) {
                        acts[i].p.sampled(t);
                    }
                })
            }))
            .unwrap_or_else(|p| {
                let msg =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                Err(anyhow::anyhow!("model worker panicked: {}", msg.unwrap_or_default()))
            })
        };
        let dt = t.elapsed().as_secs_f64();
        for o in self.acts.iter_mut().flatten() {
            o.waited_s += dt;
        }
        self.tick += 1;
        let outs: Vec<anyhow::Result<RunOut>> = match r {
            Ok(v) if v.len() == group.len() => v.into_iter().map(Ok).collect(),
            Ok(v) => group.iter().map(|_| Err(anyhow::anyhow!("merged pass returned {} results", v.len()))).collect(),
            Err(e) => group.iter().map(|_| Err(anyhow::anyhow!("{e:#}"))).collect(),
        };
        // one pass of the decoding class; every job in it got the pass's time
        if self.contended {
            self.clock[DEC] += dt / class_share(DEC);
        }
        for ((q, mut a), o) in group.into_iter().zip(acts.drain(..)).zip(outs) {
            a.busy_s += dt;
            a.vtime += dt;
            a.fresh = false;
            a.merged += 1;
            self.used[q] = self.tick;
            match o {
                Ok(RunOut::Yield) => self.after_yield(q, a),
                Ok(RunOut::Blocked { need }) => {
                    if !self.evict_idle(q) {
                        tracing::info!("req#{} sequence {q}: waiting for KV room ({need} rows)", a.p.job.req_id);
                        a.blocked = true;
                    }
                    self.acts[q] = Some(a);
                }
                Ok(RunOut::Done(end)) => self.finish(q, a, Ok(end)),
                Err(e) => self.finish(q, a, Err(e)),
            }
        }
        self.resolve_deadlock();
    }

    /// A job on another sequence decodes (and can run).
    fn decoding_beside(&self, slot: usize) -> bool {
        (0..self.n())
            .any(|i| i != slot && self.acts[i].as_ref().is_some_and(|a| !a.blocked && !a.p.generated.is_empty()))
    }

    /// Runs work units of the job on `slot`.
    fn run(&mut self, slot: usize) {
        let others = (0..self.n()).any(|i| i != slot && self.acts[i].as_ref().is_some_and(|a| !a.blocked));
        if !others {
            // this call may last until the job's end: what waits for it is told first
            self.publish_now();
        }
        // smaller prefill chunks only for a long prompt while another job decodes (its tokens would stall behind a
        // long chunk); a short prompt (one chunk) goes at once: its first token matters more than a short stall
        let decoding = self.decoding_beside(slot);
        let a = self.acts[slot].as_ref().unwrap();
        let left = a.p.job.ids.len().saturating_sub(a.p.plan.reused + a.prefilled);
        let decoding = decoding && left > LONG_PREFILL;
        let mut a = self.acts[slot].take().unwrap();
        let class = class_of(&a);
        let cancel = a.cancelled.load(Ordering::Relaxed);
        let quota = Quota {
            // alone: until the end (a new job or a cancel sets the wake flag: back at the next unit boundary)
            units: if others { self.cfg.slice_units.max(1) } else { 0 },
            prefill_rows: if decoding { self.cfg.interleave_rows } else { self.cfg.alone_rows },
            yield_flag: Some(self.shared.wake.clone()),
            cancel,
        };
        let t = Instant::now();
        let ev = a.p.job.events.clone();
        // (a continuation after the thinking budget prefills a few tokens: no progress for the client)
        let resumed = a.p.resumed > 0;
        let (p, pre) = (&mut a.p, &mut a.prefilled);
        p.meter.resume(t);
        let wake = self.shared.wake.clone();
        // a job alone runs to its end in one call: the status follows it from here (`publish` runs between calls)
        let (shared, priority) = (self.shared.clone(), a.priority);
        let show = |p: &Prepared, prefilled: usize| {
            if let Some(s) = shared.seqs.lock().unwrap().get_mut(slot) {
                s.show(p, priority, prefilled);
            }
        };
        let backend = self.backend.as_mut();
        let mut cps: Vec<(String, u64)> = Vec::new();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.run(slot, quota, &mut |e| match e {
                GenEvent::Token(t) => {
                    if p.sampled(t) {
                        wake.store(true, Ordering::Relaxed);
                    }
                    show(p, *pre);
                }
                GenEvent::Progress(d, n) if !resumed => {
                    p.meter.progress(d, Instant::now());
                    *pre = d;
                    show(p, d);
                    let _ = ev.send(WorkerEvent::Progress(d, n));
                }
                GenEvent::Progress(..) => {}
                GenEvent::Checkpoint(n, b) => cps.push((n, b)),
            })
        }))
        .unwrap_or_else(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(anyhow::anyhow!("model worker panicked: {}", msg.unwrap_or_default()))
        });
        for (n, b) in cps {
            self.caches[slot].checkpoint_saved_now(&a.p.job.ids, &n, b);
        }
        let dt = t.elapsed().as_secs_f64();
        a.busy_s += dt;
        self.charge(&mut a, class, dt);
        for o in self.acts.iter_mut().flatten() {
            o.waited_s += dt;
        }
        self.tick += 1;
        self.used[slot] = self.tick;
        match r {
            Ok(RunOut::Yield) => self.after_yield(slot, a),
            Ok(RunOut::Blocked { need }) => {
                if self.evict_idle(slot) {
                    // retried at the next turn
                } else {
                    tracing::info!("req#{} sequence {slot}: waiting for KV room ({need} rows)", a.p.job.req_id);
                    a.blocked = true;
                }
                self.acts[slot] = Some(a);
                self.resolve_deadlock();
            }
            Ok(RunOut::Done(end)) => self.finish(slot, a, Ok(end)),
            Err(e) => self.finish(slot, a, Err(e)),
        }
    }

    /// Requeue a yielded job, optionally continuing with a hint or the budget stop.
    fn after_yield(&mut self, slot: usize, mut a: Active) {
        let room = |a: &Active, k: &ThinkRun| {
            let extra = if a.p.generated.len() < k.b.budget as usize {
                k.hint.as_ref().map_or(0, |h| h.ids.len() + 128)
            } else {
                0
            };
            a.p.generated.len() + k.b.forced.len() + extra < a.p.job.max_new as usize
        };
        let answer = a.p.answer.as_ref().is_some_and(|g| g.due());
        if answer
            && a.p.generated.len() + a.p.answer.as_ref().unwrap().instruction.len() + 64 >= a.p.job.max_new as usize
        {
            a.p.flush_answer();
        }
        let due = !a.cancelled.load(Ordering::Relaxed)
            && (a.p.answer.as_ref().is_some_and(|g| g.due())
                || (a.p.think.as_ref().is_some_and(|k| room(&a, k))
                    && a.p.think.as_mut().is_some_and(|k| k.due(&a.p.generated))));
        if !due {
            self.acts[slot] = Some(a);
            return;
        }
        let p = &mut a.p;
        let backend = self.backend.as_mut();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.run(slot, Quota { cancel: true, ..Quota::default() }, &mut |e| {
                if let GenEvent::Token(t) = e {
                    p.sampled(t);
                }
            })
        }))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("model worker panicked")));
        match r {
            Ok(RunOut::Done(end)) if end.reason == EndReason::Cancelled && !a.p.generated.is_empty() => {
                if a.cancelled.load(Ordering::Relaxed) || (answer && !a.p.answer.as_ref().is_some_and(|g| g.due())) {
                    return self.finish(slot, a, Ok(end));
                }
                let (ids, max_new, s) = continue_job(self.backend.as_mut(), &mut a.p, end, slot);
                match self.select(slot).and_then(|_| self.backend.start(From::Live, &ids, max_new, &s)) {
                    Ok(()) => self.acts[slot] = Some(a),
                    Err(e) => self.finish(slot, a, Err(e)),
                }
            }
            Ok(RunOut::Done(end)) => self.finish(slot, a, Ok(end)),
            Ok(o) => self.finish(slot, a, Err(anyhow::anyhow!("unexpected run result {o:?}"))),
            Err(e) => self.finish(slot, a, Err(e)),
        }
    }

    fn finish(&mut self, slot: usize, a: Active, r: anyhow::Result<End>) {
        let extra = if a.waited_s > 0.0 {
            format!(
                " seq={slot} prio={} interleaved={:.2}s engine={:.2}s merged={}",
                a.priority.as_str(),
                a.waited_s,
                a.busy_s,
                a.merged
            )
        } else {
            format!(" seq={slot} prio={}", a.priority.as_str())
        };
        let last = finish_job(self.backend.as_mut(), &mut self.caches[slot], a.p, r, &extra);
        if let Some(l) = last {
            *self.shared.last.lock().unwrap() = Some(l);
        }
        self.shared.running.fetch_sub(1, Ordering::Relaxed);
        self.shared.done.fetch_add(1, Ordering::Relaxed);
        // memory may have been freed
        for o in self.acts.iter_mut().flatten() {
            o.blocked = false;
        }
    }

    /// Every active job waits for KV room and nothing else can free it: the lowest-priority, newest one ends (as if
    /// its max_tokens were reached) and its KV is released.
    fn resolve_deadlock(&mut self) {
        if self.acts.iter().flatten().any(|a| !a.blocked) || self.acts.iter().all(|a| a.is_none()) {
            return;
        }
        let victim = (0..self.n())
            .filter(|&i| self.acts[i].is_some())
            .max_by_key(|&i| {
                let a = self.acts[i].as_ref().unwrap();
                (a.priority, a.seq)
            })
            .unwrap();
        let mut a = self.acts[victim].take().unwrap();
        tracing::warn!(
            "req#{}: KV pool full with every job waiting: ending it at {} tokens",
            a.p.job.req_id,
            a.p.generated.len()
        );
        let q = Quota { cancel: true, ..Quota::default() };
        let r = self.backend.run(victim, q, &mut |_| {});
        let r = match r {
            Ok(RunOut::Done(mut end)) => {
                if end.reason == EndReason::Cancelled && !a.p.prefilling() {
                    end.reason = EndReason::Length;
                }
                Ok(end)
            }
            Ok(o) => Err(anyhow::anyhow!("unexpected run result {o:?}")),
            Err(e) => Err(e),
        };
        a.blocked = false;
        self.finish(victim, a, r);
        if self.select(victim).and_then(|_| self.backend.release()).is_ok() {
            self.caches[victim].did_reset();
        }
    }

    /// Status for the endpoints, at most every 100 ms while jobs run (it asks the backend for the KV pool).
    fn publish(&mut self) {
        let busy = self.acts.iter().any(|a| a.is_some());
        if busy && self.published.elapsed() < std::time::Duration::from_millis(100) {
            return;
        }
        self.publish_now();
    }

    fn publish_now(&mut self) {
        self.published = Instant::now();
        let pool = self.backend.pool();
        let seqs = (0..self.n())
            .map(|i| {
                let mut s =
                    SeqStatus { seq: i, state: "idle", live_tokens: self.caches[i].live_len(), ..Default::default() };
                if let Some(p) = &pool {
                    s.kv_tokens = p.seqs.get(i).map_or(0, |x| x.0);
                }
                if let Some(a) = &self.acts[i] {
                    s.show(&a.p, a.priority, a.prefilled);
                    if a.blocked {
                        s.state = "blocked";
                    }
                }
                s
            })
            .collect();
        *self.shared.seqs.lock().unwrap() = seqs;
        self.long = pool.as_ref().and_then(|p| p.long);
        let one = if self.long.is_some_and(|l| self.acts[l].is_some()) {
            Some(OneAtATime::Running)
        } else if self.long_waits() {
            Some(OneAtATime::Waiting)
        } else {
            None
        };
        *self.shared.one_at_a_time.lock().unwrap() = one;
        *self.shared.pool.lock().unwrap() = pool.map(|p| (p.capacity, p.reserved()));
        *self.shared.live_tokens.lock().unwrap() = Some(self.recent_live());
    }

    /// Tokens of the most recently used sequence's conversation (status `live_tokens`).
    fn recent_live(&self) -> usize {
        (0..self.n())
            .filter(|&i| self.caches[i].live_len() > 0)
            .max_by_key(|&i| self.used[i])
            .map_or(0, |i| self.caches[i].live_len())
    }

    /// Live context resizing with several sequences: every idle sequence's KV is released first (their
    /// conversations re-prefill), then the pool is resized.
    fn resize(&mut self, tokens: usize) -> Result<Resized, ResizeError> {
        if self.n() == 1 {
            self.select(0).map_err(|e| ResizeError::Failed(format!("{e:#}")))?;
            return resize(self.backend.as_mut(), &mut self.caches[0], tokens);
        }
        let most = self.caches.iter().map(|c| c.live_len()).max().unwrap_or(0);
        if tokens < most {
            return Err(ResizeError::Invalid(format!(
                "max_context {tokens} is below the {most} tokens of a current conversation"
            )));
        }
        // every sequence keeps its conversation when the regions fit the new size; otherwise they are released
        let mut released = false;
        let r = match self.backend.resize(tokens) {
            Ok(r) => r,
            Err(e) => {
                tracing::info!("context resize keeping every sequence failed ({e:#}); releasing them");
                for i in 0..self.n() {
                    if self.select(i).and_then(|_| self.backend.release()).is_ok() {
                        self.caches[i].did_reset();
                    } else {
                        self.caches[i].invalidate();
                    }
                }
                released = true;
                self.backend.resize(tokens).map_err(|e| ResizeError::Failed(format!("{e:#}")))?
            }
        };
        for c in self.caches.iter_mut() {
            let kept = c.live_len();
            for n in c.resized(r.capacity, kept) {
                let _ = self.backend.drop_slot(&n);
            }
        }
        let r = Resized { kept: self.recent_live(), ..r };
        tracing::info!(
            "context resized to {} tokens in {:.2} s ({})",
            r.capacity,
            r.seconds,
            if released { "all sequences released" } else { "every sequence kept" }
        );
        Ok(r)
    }
}

/// The worker of a stepwise backend: up to `cfg.max_concurrency` jobs at once (see the module doc).
fn scheduler(
    backend: Box<dyn Backend>,
    cache: StateCache,
    mut rx: mpsc::UnboundedReceiver<Msg>,
    shared: Arc<Shared>,
    mut cfg: SchedConfig,
) {
    if let Some(p) = cfg.persist.as_mut().filter(|p| !p.model.is_empty() && !backend.arithmetic().is_empty()) {
        p.model = format!("{}/{}", p.model, backend.arithmetic());
    }
    let n = cfg.max_concurrency.clamp(1, backend.sequences().max(1));
    tracing::info!("scheduler: up to {n} concurrent requests (backend sequences: {})", backend.sequences());
    let pool = backend.pool();
    let (capacity, long_max) = pool.as_ref().map_or((0, 0), |p| (p.capacity, p.long_max));
    if long_max > 0 && n > 1 {
        tracing::info!(
            "beyond-RAM contexts on: a request that does not fit the {capacity}-token KV pool runs alone (up to \
             {long_max} tokens); the others run side by side as usual"
        );
    }
    let mut s = Sched {
        backend,
        caches: (0..n).map(|i| cache.for_sequence(i, n)).collect(),
        acts: (0..n).map(|_| None).collect(),
        used: vec![0; n],
        tick: 0,
        queue: Vec::new(),
        shared,
        cfg,
        published: Instant::now(),
        clock: [0.0; 2],
        contended: false,
        long: pool.and_then(|p| p.long),
        long_max,
        capacity,
    };
    if n == 1 {
        // one sequence: the cache as configured (names unchanged)
        s.caches[0] = cache;
    }
    s.load_persisted();
    let mut resizes: Vec<(usize, tokio::sync::oneshot::Sender<Result<Resized, ResizeError>>)> = Vec::new();
    let mut persists: Vec<tokio::sync::oneshot::Sender<String>> = Vec::new();
    let mut open = true;
    loop {
        let idle = s.acts.iter().all(|a| a.is_none());
        let pending = !resizes.is_empty() || !persists.is_empty();
        let mut take = |m: Msg, s: &mut Sched| match m {
            Msg::Job(q) => s.queue.push(q),
            Msg::Resize(t, r) => resizes.push((t, r)),
            Msg::Persist(r) => persists.push(r),
        };
        // cleared before the queue is read: a job or cancel that comes later sets it again (a backend run returns)
        s.shared.wake.store(false, Ordering::Relaxed);
        // (a persist or resize that came while jobs ran is handled below, without waiting for another message: the
        // shutdown's persist used to wait here for its 30 s timeout)
        if idle && s.queue.is_empty() && open && !pending {
            s.publish();
            match rx.blocking_recv() {
                Some(m) => take(m, &mut s),
                None => open = false,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(m) => take(m, &mut s),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        if s.acts.iter().all(|a| a.is_none()) {
            for reply in persists.drain(..) {
                let r = s.persist_all();
                tracing::info!("persistent prefix cache: {r}");
                let _ = reply.send(r);
            }
            for (t, reply) in resizes.drain(..) {
                *s.shared.current.lock().unwrap() = Some(0);
                let r = s.resize(t);
                let _ = reply.send(r);
                *s.shared.current.lock().unwrap() = None;
            }
        }
        // (a shutdown waits to save the conversations: a new job would hold it up)
        if resizes.is_empty() && persists.is_empty() {
            s.admit();
        }
        s.publish();
        match s.pick() {
            Some(slot) => s.step(slot),
            None => {
                if s.acts.iter().all(|a| a.is_none()) && s.queue.is_empty() && resizes.is_empty() && !open {
                    break;
                }
                if s.acts.iter().any(|a| a.is_some()) {
                    // every active job is blocked and nothing was freed
                    s.resolve_deadlock();
                } else if !s.queue.is_empty() && resizes.is_empty() {
                    // queued jobs that cannot start (no room even with every sequence free): start the first anyway,
                    // the backend refuses it
                    let q = s.queue.remove(0);
                    s.shared.queued.fetch_sub(1, Ordering::Relaxed);
                    let _ = s.select(0);
                    s.start(0, q);
                }
            }
        }
    }
    s.publish();
}
