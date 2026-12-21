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
mod admission;
pub mod backend;
pub mod fake;
mod one_job;
pub mod timing;
mod turns;

use one_job::{run_job, Prepared};
use turns::scheduler;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tokio::sync::mpsc;

use crate::cache::{Base, Op, Plan, StateCache};
use crate::scheduler::backend::{Backend, End, EndReason, From, GenEvent, Quota, Resized, RunOut, Sampling, TokenMask};
use crate::scheduler::timing::{Meter, Timing};

/// Scheduling class of a job (crate::scheduler scheduler): lower runs first / gets more GPU time.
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
    /// the images of the prompt, in order; their pads in `ids` are image keys (`crate::vision::prompt`). Empty for a
    /// prompt without images.
    pub images: Vec<std::sync::Arc<crate::vision::PromptImage>>,
    pub max_new: u32,
    pub sampling: Sampling,
    /// constrained decoding (structured outputs)
    pub mask: Option<Box<dyn TokenMask>>,
    /// thinking budget (None: unlimited)
    pub think: Option<ThinkBudget>,
    /// `</think>` when the response starts in the reasoning: it ends the thinking time (`crate::scheduler::timing`)
    pub reasoning_end: Option<u32>,
    /// a position in `ids` (the start of a message) the client marked: a checkpoint there (`api::cache_mark`)
    pub mark: Option<usize>,
    pub events: mpsc::UnboundedSender<WorkerEvent>,
    pub enqueued: Instant,
}

/// The thinking budget of a job whose response starts in the reasoning: once `budget` tokens are generated without
/// `</think>`, the scheduler ends the generation at the next work-unit boundary (as a cancel does: live = prompt +
/// generated[..-1], rejected MTP drafts dropped) and continues it from live with the last token and the dialect's early-stop text,
/// prefilled as a prompt: the model then answers, with `</think>` banned (it was the response's one). The forced
/// tokens are reported as generated tokens (streamed as reasoning); the client sees one generation and its normal
/// end. Only `start` / `run` / `Quota::cancel` are used, so it works with every stepwise backend (Metal, CUDA, the
/// fake), with MTP (the continuation drafts afresh) and in merged passes. Not with a token mask (structured outputs:
/// the mask belongs to the first generation) nor with the plain worker of a non-stepwise backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinkBudget {
    pub(crate) hint: Option<crate::text::think_hint::Source>,
    /// reasoning tokens
    pub budget: u32,
    /// the token that ends the reasoning (`</think>`)
    pub close: u32,
    /// the text that ends it ([`crate::text::qwen4::EARLY_STOP`]) tokenized; it holds `close`
    pub forced: Vec<u32>,
    /// Decode the first recipient when the prompt leaves the message header open.
    pub(crate) recipient: Option<crate::text::dialect::Recipient>,
    /// for the log line
    pub effort: String,
}

/// A job's thinking budget while it runs.
struct ThinkRun {
    b: ThinkBudget,
    hint: Option<Box<crate::text::think_hint::Hint>>,
    recipient: Option<crate::text::dialect::RecipientDecoder>,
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
        if let Some(src) = &self.b.recipient {
            if self.closed {
                return false;
            }
            let dec = self.recipient.get_or_insert_with(|| src.decoder());
            let Some(reasoning) = dec.push(new) else {
                return false;
            };
            self.closed = !reasoning;
            self.b.recipient = None;
            self.recipient = None;
            return !self.closed && generated.len() >= self.b.budget as usize;
        }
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
    fn downgrade(&self) -> std::sync::Weak<dyn Fn() + Send + Sync> {
        Arc::downgrade(&self.0)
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
    pub prefill: crate::scheduler::timing::Timing,
    /// when the job's backend work began (the clock of `in_pass`)
    #[serde(skip)]
    pub began: Option<Instant>,
}

impl SeqStatus {
    /// The figures while a prompt is read, with the `pass` tokens through of the pass that runs (a backend that counts
    /// inside a pass, `Backend::pass_progress`): the tokens read and the speed move between the `Progress` events.
    fn in_pass(&mut self, pass: usize) {
        let left = self.prompt_tokens.saturating_sub(self.reused_tokens);
        let read = (self.prefilled_tokens + pass).min(left);
        let Some(began) = self.began.filter(|_| read > 0) else { return };
        let secs = began.elapsed().as_secs_f64();
        self.prefilled_tokens = read;
        self.elapsed_s = self.elapsed_s.max(secs);
        let t = &mut self.prefill;
        t.prefill_tokens = read;
        t.prefill_s = secs;
        t.prefill_tok_s = read as f64 / secs.max(1e-3);
        t.prefill_tok_s_max = t.prefill_tok_s_max.max(t.prefill_tok_s);
    }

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
        self.began = Some(p.t0);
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
    /// the Mac's thermal state when it ended (`crate::run::model::thermal_state`)
    pub thermal_state: &'static str,
    /// the thinking budget that ended the reasoning ([`ThinkBudget`]; absent: it ended on its own)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think_budget: Option<u32>,
    /// the speed figures as the clients show them (`crate::scheduler::timing`)
    pub timing: Timing,
}

struct Shared {
    state: Mutex<(LoadState, Option<f64>)>,
    /// seq of the running job
    current: Mutex<Option<u64>>,
    backend_cancel: OnceLock<Option<Arc<AtomicBool>>>,
    /// the cancel functions of the jobs submitted that are not over (`Engine::cancel_all`)
    open: Mutex<Vec<std::sync::Weak<dyn Fn() + Send + Sync>>>,
    /// the backend's count of the tokens through inside a pass (`Backend::pass_progress`)
    pass: OnceLock<Option<Arc<AtomicUsize>>>,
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

type Answer = Option<Box<crate::text::answer_guard::AnswerGuard>>;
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
            open: Mutex::new(Vec::new()),
            pass: OnceLock::new(),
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
                // (only a backend without work units: the scheduler's own status counts its chunks)
                let _ = sh.pass.set(backend.pass_progress().filter(|_| !backend.stepwise()));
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
        let handle = CancelHandle::new(move || {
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
        });
        {
            // (the table of open jobs holds no handle: a job that is over has no one left holding its handle)
            let mut open = self.shared.open.lock().unwrap();
            open.retain(|w| w.strong_count() > 0);
            open.push(handle.downgrade());
        }
        Ok(handle)
    }

    /// Stops every job that is open, queued or running (the server is shutting down): each ends as a cancelled job
    /// does, so the worker is free for what is saved at the end.
    pub fn cancel_all(&self) {
        let open: Vec<_> = self.shared.open.lock().unwrap().iter().filter_map(|w| w.upgrade()).collect();
        for cancel in open {
            cancel();
        }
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
            sequences: {
                let mut seqs = self.shared.seqs.lock().unwrap().clone();
                if let Some(Some(pass)) = self.shared.pass.get() {
                    let n = pass.load(Ordering::Relaxed);
                    seqs.iter_mut().filter(|s| s.state == "prefill").for_each(|s| s.in_pass(n));
                }
                seqs
            },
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
    *shared.seqs.lock().unwrap() = vec![idle_status(&cache)];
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
                run_job(backend.as_mut(), &mut cache, q.job, &q.cancelled, bc.as_deref(), &shared)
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
        *shared.seqs.lock().unwrap() = vec![idle_status(&cache)];
        *shared.current.lock().unwrap() = None;
        if let Some(b) = &bc {
            b.store(false, Ordering::Relaxed);
        }
        shared.done.fetch_add(1, Ordering::Relaxed);
    }
}

/// The status of the one sequence of a backend without work units while no job runs on it.
fn idle_status(cache: &StateCache) -> SeqStatus {
    SeqStatus { state: "idle", live_tokens: cache.live_len(), kv_tokens: cache.capacity(), ..Default::default() }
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

#[cfg(test)]
mod pass_tests {
    use super::*;

    #[test]
    fn budget_only_interrupts_a_reasoning_recipient() {
        let path = std::env::temp_dir().join(format!("micrinf-budget-{}.json", std::process::id()));
        let tokenizer = serde_json::json!({
            "version":"1.0","decoder":{"type":"Fuse"},
            "model":{"type":"WordLevel","unk_token":"?", "vocab":{
                " to=":0,"self":1,"<|message|>":2,"user":3,"commentary":4,"lookup":5," to=self":6
            }}
        });
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        let tok = Arc::new(crate::text::tokenizer::Tok::load(&path).unwrap());
        std::fs::remove_file(path).unwrap();
        for (ids, due) in [
            (vec![0, 1, 2], true),
            (vec![6, 2], true),
            (vec![0, 1], false),
            (vec![0, 3, 2], false),
            (vec![0, 4, 2], false),
            (vec![0, 5, 2], false),
            (vec![6, 2, 7], false),
        ] {
            let b = ThinkBudget {
                hint: None,
                budget: 2,
                close: 7,
                forced: vec![7],
                recipient: Some(crate::text::dialect::Recipient { tok: crate::text::think_hint::Source(tok.clone()) }),
                effort: "low".into(),
            };
            let mut run = ThinkRun { b, hint: None, recipient: None, seen: 0, closed: false, budget_hit: false };
            if ids.len() > 2 && ids[0] == 0 {
                assert!(!run.due(&ids[..2]));
            }
            assert_eq!(run.due(&ids), due, "{ids:?}");
        }
        // Incremental decoding splits `<|message|>` across calls and resolves once complete even past budget.
        let tok2_path = std::env::temp_dir().join(format!("micrinf-budget-inc-{}.json", std::process::id()));
        let tok2_json = serde_json::json!({
            "version":"1.0","decoder":{"type":"Fuse"},
            "model":{"type":"WordLevel","unk_token":"?", "vocab":{
                " to=":0,"self":1,"<|":2,"message":3,"|>":4,"a":5,"user":6
            }}
        });
        std::fs::write(&tok2_path, tok2_json.to_string()).unwrap();
        let tok2 = Arc::new(crate::text::tokenizer::Tok::load(&tok2_path).unwrap());
        std::fs::remove_file(tok2_path).unwrap();
        let make_run = |budget| ThinkRun {
            b: ThinkBudget {
                hint: None,
                budget,
                close: 99,
                forced: vec![99],
                recipient: Some(crate::text::dialect::Recipient { tok: crate::text::think_hint::Source(tok2.clone()) }),
                effort: "low".into(),
            },
            hint: None,
            recipient: None,
            seen: 0,
            closed: false,
            budget_hit: false,
        };
        let mut r = make_run(2);
        let seq_self = [0, 1, 2, 3, 4];
        for len in 1..5 {
            assert!(!r.due(&seq_self[..len]), "len {len} before header closes");
        }
        assert!(r.due(&seq_self));
        assert!(r.b.recipient.is_none() && r.recipient.is_none());

        let mut r = make_run(10);
        assert!(!r.due(&seq_self));
        assert!(r.b.recipient.is_none() && r.recipient.is_none());
        let extended = [0, 1, 2, 3, 4, 5, 5, 5, 5, 5];
        assert!(!r.due(&extended[..9]));
        assert!(r.due(&extended));

        let mut r = make_run(2);
        let seq_user = [0, 6, 2, 3, 4, 5];
        for len in 1..=seq_user.len() {
            assert!(!r.due(&seq_user[..len]));
        }
        assert!(r.closed);
    }

    /// The status moves inside a pass: the tokens through are added to those of the finished passes, and never pass the
    /// prompt; a sequence that is not reading its prompt has no clock.
    #[test]
    fn the_status_moves_inside_a_pass() {
        let mut s = SeqStatus {
            state: "prefill",
            prompt_tokens: 5000,
            reused_tokens: 1000,
            prefilled_tokens: 2048,
            began: Instant::now().checked_sub(std::time::Duration::from_secs(10)),
            ..Default::default()
        };
        s.in_pass(1000);
        assert_eq!(s.prefilled_tokens, 3048);
        assert_eq!(s.prefill.prefill_tokens, 3048);
        assert!(
            (s.prefill.prefill_s - 10.0).abs() < 1.0 && (s.prefill.prefill_tok_s - 305.0).abs() < 40.0,
            "{:?}",
            s.prefill
        );
        s.in_pass(100_000);
        assert_eq!(s.prefilled_tokens, 4000, "at most the tokens the prompt still needs");
        let mut idle = SeqStatus { state: "prefill", prompt_tokens: 10, ..Default::default() };
        idle.in_pass(5);
        assert_eq!(idle.prefilled_tokens, 0, "no clock, no figures");
    }
}
