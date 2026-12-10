//! Chat session logic of the terminal UI and `-p` (no HTTP, no terminal code).
//!
//! The conversation is kept as messages. Every turn renders the canonical full prompt with the chat template
//! (no tools), tokenizes it and hands it to the engine worker, whose `StateCache` restores the longest cached
//! prefix (live / snap / slot) and sends only the remainder to the runner. The worker streams token ids back;
//! they are decoded incrementally (UTF-8 safe) and split by `OutputParser` into thinking / text / tool calls.
//!
//! The engine is either in-process (`Engine`: Metal or the fake)
//! or a running server (`RemoteEngine`, attached through its engine endpoints); both deliver the same worker
//! events, so everything below is the same in both modes.
//!
//! `interrupt()` (Ctrl+C) freezes what is shown and cancels the job: the turn ends as soon as the backend stops
//! (`EndReason::Cancelled`). A backend without cancel (protocol v2) keeps generating to `end`, which the session
//! drains (`is_finishing()`), refusing new prompts until then.
//!
//! Compaction (`/compact`, and automatically when a prompt would exceed `compact_at` of the context): the model
//! is asked to summarize the conversation (continuing from the cached prefix, so only the request is prefilled);
//! the earlier messages then leave the model's history (they stay on screen) and the summary becomes the first
//! message of the new context.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::sync::mpsc;

use micrinf_server::backend::{Backend, End, EndReason, Sampling};
use micrinf_server::cache::StateCache;
use micrinf_server::client::RemoteEngine;
use micrinf_server::engine::{CancelHandle, Engine, Job, WorkerEvent};
use micrinf_server::parser::{OutputParser, ParseEvent};
use micrinf_server::template::ChatTemplate;
use micrinf_server::tokenizer::{is_eos, IncrementalDecoder, Tok};

pub use micrinf_server::server::EFFORTS;

/// The summary request of `/compact` (starts with `micrinf_server::fake::SUMMARY_MARKER`).
pub const COMPACT_PROMPT: &str = "Summarize the conversation so far, so that it can continue in a new session that \
has only your summary as context. Include the user's goals and requests, the key facts, decisions, code, file \
names and results, open questions, and what was being worked on most recently. Be complete but concise. Reply \
with the summary only.";

/// Prepended to the summary in the new context.
pub const SUMMARY_INTRO: &str = "This conversation continues an earlier one, which was summarized to save context. \
Summary of the earlier conversation:\n\n";

#[derive(Debug, Clone, PartialEq)]
pub struct SessionConfig {
    pub model_id: String,
    /// xhigh | high | low | off
    pub effort: String,
    pub system: Option<String>,
    /// sampling values set explicitly (`--temp`, `/temp`, ...); the others follow the effort's mode defaults
    /// (`micrinf_server::sampling`: thinking 0.6 / 0.95 / 20 / 0, effort off 0.7 / 0.8 / 20 / presence 0)
    pub sampling: micrinf_server::sampling::Overrides,
    /// script-switch penalty (`--script-penalty`)
    pub script_penalty: f32,
    /// repetition guard (`--dry-multiplier` etc.)
    pub repeat: micrinf_server::backend::Repeat,
    /// max new tokens per turn
    pub max_new: u32,
    /// runner KV capacity (prompt + output)
    pub max_context: usize,
    /// compact automatically when a prompt reaches this fraction of `max_context` (0 = never)
    pub compact_at: f32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen4-35b-a3b".into(),
            effort: "off".into(),
            system: None,
            sampling: Default::default(),
            script_penalty: micrinf_server::sampling::SCRIPT_PENALTY,
            repeat: micrinf_server::sampling::REPEAT,
            max_new: 32768,
            max_context: micrinf_server::brand::DEFAULT_MAX_CONTEXT,
            compact_at: 0.9,
        }
    }
}

impl SessionConfig {
    /// Sampling of the next turn (explicit values over the mode defaults of the current effort).
    pub fn params(&self) -> micrinf_server::sampling::Params {
        self.sampling.resolve(&self.effort)
    }

    /// `temperature 0.6 top_p 0.95 top_k 20 presence 0` (+ ` (greedy)`)
    pub fn sampling_text(&self) -> String {
        let p = self.params();
        format!(
            "temperature {} top_p {} top_k {} presence {}{}",
            p.temperature,
            p.top_p,
            p.top_k,
            p.presence_penalty,
            if p.temperature == 0.0 { " (greedy)" } else { "" }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunnerState {
    Loading,
    Ready,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// waiting for the worker (queue / model still loading)
    Queued,
    /// prompt prefill running
    Prefill,
    /// generating reasoning
    Thinking,
    /// generating the answer
    Answering,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    /// UI-only message (command output, errors); never sent to the model
    Notice,
    Error,
    /// the summary that starts the context after a compaction (sent to the model as a user message)
    Summary,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Text(String),
    ToolCall {
        name: String,
        input: Value,
    },
    /// generation ended inside a `<tool_call>` (raw markup)
    IncompleteToolCall(String),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnStats {
    /// tokens of the rendered prompt
    pub prompt_tokens: usize,
    /// prompt tokens restored from a cached runner state
    pub reused: usize,
    /// prompt tokens actually prefilled (prompt - reused)
    pub sent: usize,
    /// cache base: live | snap | slot:<name> | reset
    pub base: String,
    /// all generated tokens (EOS included) = thinking + answer
    pub gen_tokens: usize,
    /// generated while inside `<think>` (the `</think>` token included)
    pub thinking_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// decode time of the thinking phase (first token -> `</think>`, measured here)
    pub thinking_s: f64,
    /// decode time of the answer phase (`</think>` -> last token, measured here)
    pub answer_s: f64,
    /// tokens in the runner's live state after the turn
    pub context: usize,
    /// eos | length | error
    pub end: String,
    pub wall_s: f64,
}

impl TurnStats {
    pub fn decode_tps(&self) -> f64 {
        self.gen_tokens as f64 / self.decode_s.max(1e-9)
    }
    /// generated after the reasoning (EOS included)
    pub fn answer_tokens(&self) -> usize {
        self.gen_tokens - self.thinking_tokens
    }
    pub fn thinking_tps(&self) -> Option<f64> {
        phase_tps(self.thinking_tokens, self.thinking_s, true)
    }
    pub fn answer_tps(&self) -> Option<f64> {
        phase_tps(self.answer_tokens(), self.answer_s, self.thinking_tokens == 0)
    }
}

/// Tokens/s of one decode phase. The first generated token comes out of the prefill pass, so the phase that
/// contains it (`has_first`) has one token fewer in its decode time. None while there is nothing to measure.
pub fn phase_tps(tokens: usize, secs: f64, has_first: bool) -> Option<f64> {
    let n = if has_first { tokens.saturating_sub(1) } else { tokens };
    (n > 0 && secs >= 0.05).then(|| n as f64 / secs)
}

/// `9.3s`, `2m05s`
pub fn fmt_secs(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.1}s")
    } else {
        let s = s.round() as u64;
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// The persistent line under a finished reply:
/// `✓ 15.5s · thinking 318 tok (9.3s) + answer 96 tok (2.8s) · prefill 0.4s · 34.6 tok/s`.
/// The overall tok/s is the runner's (generated / decode time), as in the status bar and `[stats]`.
pub fn done_line(s: &TurnStats) -> String {
    let mut parts = vec![];
    if s.thinking_tokens > 0 {
        parts.push(format!("thinking {} tok ({})", s.thinking_tokens, fmt_secs(s.thinking_s)));
    }
    if s.answer_tokens() > 0 || s.thinking_tokens == 0 {
        parts.push(format!("answer {} tok ({})", s.answer_tokens(), fmt_secs(s.answer_s)));
    }
    format!(
        "✓ {} · {} · prefill {} · {} tok/s",
        fmt_secs(s.wall_s),
        parts.join(" + "),
        fmt_secs(s.prefill_s),
        fmt_tps(s.gen_tokens, s.decode_s, 1)
    )
}

/// `⏹ interrupted at 4.2s · 120 tok`
pub fn interrupted_line(at: Option<(f64, usize)>) -> String {
    match at {
        Some((secs, n)) => format!("⏹ interrupted at {} · {n} tok", fmt_secs(secs)),
        None => "⏹ interrupted".into(),
    }
}

/// `▸ thinking (318 tok · 9.3s)` stats part: `318 tok · 9.3s`
pub fn thinking_summary(tokens: usize, secs: f64) -> String {
    format!("{tokens} tok · {}", fmt_secs(secs))
}

/// `n / secs` as tokens/s for display ("–" when the time is too small to mean anything).
pub fn fmt_tps(n: usize, secs: f64, decimals: usize) -> String {
    if secs < 1e-3 || n == 0 {
        "–".into()
    } else {
        format!("{:.*}", decimals, n as f64 / secs)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    /// user / notice text; for the assistant see `blocks`
    pub text: String,
    pub reasoning: String,
    pub thinking_tokens: usize,
    /// thinking decode time (as far as shown)
    pub thinking_s: f64,
    pub blocks: Vec<Block>,
    /// Ctrl+C during the turn: shown output was frozen there (and the history keeps only that part)
    pub interrupted: bool,
    /// (seconds since the prompt was sent, tokens generated) when Ctrl+C was pressed
    pub interrupted_at: Option<(f64, usize)>,
    /// ended because of max tokens
    pub truncated: bool,
    /// part of the model's conversation (false for notices, for turns that failed with an error, and for
    /// everything before a compaction)
    pub in_history: bool,
    pub stats: Option<TurnStats>,
    /// the summary request of a compaction, or its reply
    pub compact: bool,
    /// Summary: prompt tokens of the conversation before / after the compaction
    pub compacted: Option<(usize, usize)>,
}

impl ChatMessage {
    fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            reasoning: String::new(),
            thinking_tokens: 0,
            thinking_s: 0.0,
            blocks: vec![],
            interrupted: false,
            interrupted_at: None,
            truncated: false,
            in_history: matches!(role, Role::User | Role::Assistant | Role::Summary),
            stats: None,
            compact: false,
            compacted: None,
        }
    }

    /// The answer text (text blocks joined by a blank line).
    pub fn content(&self) -> String {
        self.blocks
            .iter()
            .filter_map(|b| match b {
                Block::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    pub fn tool_calls(&self) -> Vec<(&str, &Value)> {
        self.blocks
            .iter()
            .filter_map(|b| match b {
                Block::ToolCall { name, input } => Some((name.as_str(), input)),
                _ => None,
            })
            .collect()
    }

    fn push_text(&mut self, t: &str) {
        if let Some(Block::Text(last)) = self.blocks.last_mut() {
            last.push_str(t);
        } else {
            self.blocks.push(Block::Text(t.to_string()));
        }
    }
}

/// What happened since the last poll (for line-based frontends; the TUI re-renders from the session state).
#[derive(Debug, Clone, PartialEq)]
pub enum SessionEvent {
    RunnerReady,
    RunnerFailed(String),
    /// the job left the queue: prefill of `sent` tokens starts
    Started {
        reused: usize,
        sent: usize,
        base: String,
    },
    Progress(usize, usize),
    Thinking(String),
    /// first answer output after reasoning (thinking block closed)
    AnswerStarted,
    Text(String),
    ToolCall {
        name: String,
        input: Value,
    },
    IncompleteToolCall(String),
    /// the turn is over (also after an interrupt); `interrupted` tells which
    Finished {
        stats: TurnStats,
        interrupted: bool,
        truncated: bool,
    },
    Error(String),
    /// a compaction turn started (`auto`: the prompt reached `compact_at`); `tokens` = prompt before it
    CompactStarted {
        auto: bool,
        tokens: usize,
    },
    /// the conversation was replaced by its summary (prompt tokens before / after); `resumed`: the message that
    /// triggered an automatic compaction was sent right after (a new turn runs)
    Compacted {
        before: usize,
        after: usize,
        resumed: bool,
    },
    /// the compaction did not happen (interrupted, failed, empty summary); the conversation is unchanged.
    /// `pending`: the message that triggered an automatic compaction, not sent
    CompactAborted {
        reason: String,
        pending: Option<String>,
    },
}

/// Live numbers of the running turn, for the status bar and the live line under the reply.
#[derive(Debug, Clone)]
pub struct LiveTurn {
    pub phase: Phase,
    /// the turn is a compaction (summary request)
    pub compacting: bool,
    pub interrupted: bool,
    pub prompt_tokens: usize,
    pub reused: Option<usize>,
    pub sent: Option<usize>,
    pub base: Option<String>,
    pub progress: Option<(usize, usize)>,
    pub gen_tokens: usize,
    pub thinking_tokens: usize,
    /// seconds since the prompt was submitted
    pub elapsed: f64,
    /// seconds since the prefill started (until the first token: prefill time so far)
    pub prefill_elapsed: Option<f64>,
    /// thinking decode time so far (frozen once the answer starts)
    pub thinking_s: f64,
    /// answer decode time so far
    pub answer_s: f64,
    /// tokens/s of the current decode phase (thinking or answer), the number the live line shows
    pub decode_tps: Option<f64>,
    /// (seconds, tokens) at Ctrl+C
    pub interrupted_at: Option<(f64, usize)>,
}

impl LiveTurn {
    pub fn answer_tokens(&self) -> usize {
        self.gen_tokens - self.thinking_tokens
    }
}

/// The live line under the reply being generated:
/// `⏳ reading prompt · 1.2s · 840/2048 tok`, `💭 thinking · 9.3s · 318 tok · 34.1 tok/s`,
/// `✍ answering · 2.8s · 96 tok · 35.2 tok/s`, `⏹ interrupted at 4.2s · 120 tok`.
pub fn live_line(l: &LiveTurn) -> String {
    let tps = |t: Option<f64>| t.map(|t| format!(" · {t:.1} tok/s")).unwrap_or_default();
    if l.interrupted {
        return interrupted_line(l.interrupted_at);
    }
    match l.phase {
        Phase::Queued => format!("⏳ waiting for the model · {}", fmt_secs(l.elapsed)),
        Phase::Prefill => {
            let t = fmt_secs(l.prefill_elapsed.unwrap_or(0.0));
            match l.progress {
                Some((d, n)) => format!("⏳ reading prompt · {t} · {d}/{} tok", n.max(l.sent.unwrap_or(0))),
                None => format!("⏳ reading prompt · {t}"),
            }
        }
        Phase::Thinking => {
            format!("💭 thinking · {} · {} tok{}", fmt_secs(l.thinking_s), l.thinking_tokens, tps(l.decode_tps))
        }
        Phase::Answering => {
            format!("✍ answering · {} · {} tok{}", fmt_secs(l.answer_s), l.answer_tokens(), tps(l.decode_tps))
        }
    }
}

struct Turn {
    /// index of the assistant message in `messages`
    msg: usize,
    /// index of the user message
    user_msg: usize,
    events: mpsc::UnboundedReceiver<WorkerEvent>,
    ids_len: usize,
    decoder: IncrementalDecoder,
    parser: OutputParser,
    submitted: Instant,
    started: Option<Instant>,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    /// arrival of the token that closed the reasoning (`</think>`)
    think_end: Option<Instant>,
    reused: Option<usize>,
    base: Option<String>,
    progress: Option<(usize, usize)>,
    gen_tokens: usize,
    thinking_tokens: usize,
    interrupted: bool,
    interrupted_at: Option<(f64, usize)>,
    answer_announced: bool,
    cancel: CancelHandle,
    compact: Option<CompactJob>,
}

/// A running compaction.
struct CompactJob {
    /// prompt tokens of the conversation being summarized (incl. the request)
    before: usize,
    /// the message that triggered an automatic compaction
    pending: Option<String>,
}

/// Where the model runs.
enum Client {
    Local(Engine),
    Remote(RemoteEngine),
}

impl Client {
    fn submit(&self, job: Job) -> Result<CancelHandle, String> {
        match self {
            Client::Local(e) => e.submit(job),
            Client::Remote(r) => r.submit(job),
        }
    }
}

/// The server a session is attached to.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachInfo {
    pub url: String,
    pub pid: u32,
    /// this client started the server (it was not running)
    pub started: bool,
    /// the server's model load time (s), once known
    pub load_s: Option<f64>,
}

impl Turn {
    /// (thinking, answer) decode seconds up to `now`. Thinking runs from the first token to `</think>`; the
    /// answer from there (or from the first token when there was no reasoning).
    fn phase_times(&self, now: Instant) -> (f64, f64) {
        let Some(first) = self.first_token else { return (0.0, 0.0) };
        let secs = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64();
        if self.thinking_tokens == 0 {
            return (0.0, secs(first, now));
        }
        match self.think_end {
            Some(e) => (secs(first, e), secs(e, now)),
            None => (secs(first, now), 0.0),
        }
    }
}

pub struct Session {
    pub cfg: SessionConfig,
    pub messages: Vec<ChatMessage>,
    tok: Arc<Tok>,
    tpl: Arc<ChatTemplate>,
    client: Option<Client>,
    worker: Option<std::thread::JoinHandle<()>>,
    status_rx: std::sync::mpsc::Receiver<Result<(), String>>,
    runner_state: RunnerState,
    runner_error: Option<String>,
    /// running jobs stop early on interrupt (known once the backend is up)
    can_cancel: bool,
    /// attached to a running server
    pub attached: Option<AttachInfo>,
    /// events produced outside `poll` (e.g. by `submit`), delivered by the next `poll` / `wait`
    pending_events: Vec<SessionEvent>,
    pub load_started: Instant,
    pub load_time: Option<f64>,
    turn: Option<Turn>,
    req_counter: AtomicU64,
    /// stats of the last finished turn
    pub last: Option<TurnStats>,
    /// all finished turns of this process (kept across /reset)
    pub history_stats: Vec<TurnStats>,
    /// tokens in the runner's live state as of the last turn (context meter)
    pub context_used: usize,
}

impl Session {
    /// The native Rust Metal engine in-process (`opts`: model directory, KV capacity, MTP drafts, cache directory).
    pub fn spawn_metal(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        opts: micrinf_engine::engine::EngineOpts,
        cfg: SessionConfig,
        slots: usize,
        slot_min_tokens: usize,
    ) -> Self {
        Self::with_backend(
            tok,
            tpl,
            move || Ok(Box::new(micrinf_server::backend::NativeEngine::spawn(opts)?) as Box<dyn Backend>),
            cfg,
            StateCache::new(slots, slot_min_tokens),
        )
    }

    /// The in-process fake model (canned replies; tests and UI trials).
    pub fn spawn_fake(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        fake: micrinf_server::fake::FakeConfig,
        cfg: SessionConfig,
        slots: usize,
    ) -> Self {
        let t2 = tok.clone();
        Self::with_backend(
            tok,
            tpl,
            move || Ok(Box::new(micrinf_server::fake::FakeBackend::new(t2, fake)) as Box<dyn Backend>),
            cfg,
            StateCache::new(slots, 1024),
        )
    }

    /// Any in-process backend (built on the engine worker thread).
    pub fn with_backend<F>(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        make_backend: F,
        cfg: SessionConfig,
        cache: StateCache,
    ) -> Self
    where
        F: FnOnce() -> anyhow::Result<Box<dyn Backend>> + Send + 'static,
    {
        let (status_tx, status_rx) = std::sync::mpsc::channel();
        let (engine, worker) = Engine::start_with_status(make_backend, cache, move |r| {
            let _ = status_tx.send(r);
        });
        let mut s = Self::new(tok, tpl, Client::Local(engine), status_rx, cfg);
        s.worker = Some(worker);
        s
    }

    /// Use a running server (its engine endpoints). `log` is the server's log file when it is being started
    /// (its new lines are forwarded to the log while the model loads).
    pub fn attach(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        remote: RemoteEngine,
        info: AttachInfo,
        cfg: SessionConfig,
        log: Option<std::path::PathBuf>,
    ) -> Self {
        let (status_tx, status_rx) = std::sync::mpsc::channel();
        remote.watch_ready(status_tx, log);
        let mut s = Self::new(tok, tpl, Client::Remote(remote), status_rx, cfg);
        s.attached = Some(info);
        s
    }

    fn new(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        client: Client,
        status_rx: std::sync::mpsc::Receiver<Result<(), String>>,
        cfg: SessionConfig,
    ) -> Self {
        Self {
            cfg,
            messages: vec![],
            tok,
            tpl,
            client: Some(client),
            worker: None,
            status_rx,
            runner_state: RunnerState::Loading,
            runner_error: None,
            can_cancel: false,
            attached: None,
            pending_events: vec![],
            load_started: Instant::now(),
            load_time: None,
            turn: None,
            req_counter: AtomicU64::new(0),
            last: None,
            history_stats: vec![],
            context_used: 0,
        }
    }

    /// Ctrl+C stops the running job (true), or only the display (the backend generates to the end).
    pub fn can_cancel(&self) -> bool {
        self.can_cancel
    }

    /// Events are waiting for the next `poll` (e.g. `CompactStarted` after `submit`).
    pub fn has_pending_events(&self) -> bool {
        !self.pending_events.is_empty()
    }

    /// A compaction turn is running.
    pub fn is_compacting(&self) -> bool {
        self.turn.as_ref().map(|t| t.compact.is_some()).unwrap_or(false)
    }

    pub fn tokenizer(&self) -> &Tok {
        &self.tok
    }

    pub fn runner_state(&self) -> RunnerState {
        self.runner_state
    }

    pub fn runner_error(&self) -> Option<&str> {
        self.runner_error.as_deref()
    }

    /// A turn is running (including the draining after an interrupt).
    pub fn is_busy(&self) -> bool {
        self.turn.is_some()
    }

    /// Interrupted, still waiting for the runner's `end`.
    pub fn is_finishing(&self) -> bool {
        self.turn.as_ref().map(|t| t.interrupted).unwrap_or(false)
    }

    /// Index of the assistant message being generated.
    pub fn current_message(&self) -> Option<usize> {
        self.turn.as_ref().map(|t| t.msg)
    }

    pub fn live(&self) -> Option<LiveTurn> {
        let t = self.turn.as_ref()?;
        let now = Instant::now();
        let phase = if t.started.is_none() {
            Phase::Queued
        } else if t.first_token.is_none() {
            Phase::Prefill
        } else if t.parser.in_thinking() {
            Phase::Thinking
        } else {
            Phase::Answering
        };
        let prefill_elapsed = t.started.map(|s| t.first_token.unwrap_or(now).duration_since(s).as_secs_f64());
        let (thinking_s, answer_s) = t.phase_times(now);
        let decode_tps = match phase {
            Phase::Thinking => phase_tps(t.thinking_tokens, thinking_s, true),
            Phase::Answering => phase_tps(t.gen_tokens - t.thinking_tokens, answer_s, t.thinking_tokens == 0),
            _ => None,
        };
        Some(LiveTurn {
            phase,
            compacting: t.compact.is_some(),
            interrupted: t.interrupted,
            prompt_tokens: t.ids_len,
            reused: t.reused,
            sent: t.reused.map(|r| t.ids_len - r),
            base: t.base.clone(),
            progress: t.progress,
            gen_tokens: t.gen_tokens,
            thinking_tokens: t.thinking_tokens,
            elapsed: now.duration_since(t.submitted).as_secs_f64(),
            prefill_elapsed,
            thinking_s,
            answer_s,
            decode_tps,
            interrupted_at: t.interrupted_at,
        })
    }

    pub fn sampling(&self) -> Sampling {
        let p = self.cfg.params();
        Sampling {
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k,
            presence_penalty: p.presence_penalty,
            script_penalty: self.cfg.script_penalty,
            ban: Default::default(),
            repeat: self.cfg.repeat,
            seed: if p.temperature > 0.0 { Some(rand::random::<u32>() as u64) } else { None },
        }
    }

    /// Template messages: optional system message, then the user / assistant messages in history.
    pub fn template_messages(&self) -> Vec<Value> {
        let mut out = Vec::new();
        if let Some(s) = self.cfg.system.as_deref().filter(|s| !s.is_empty()) {
            out.push(json!({"role": "system", "content": s}));
        }
        let mut call_no = 0;
        for m in self.messages.iter().filter(|m| m.in_history) {
            match m.role {
                Role::User => out.push(json!({"role": "user", "content": m.text})),
                Role::Assistant => {
                    let mut a = serde_json::Map::new();
                    a.insert("role".into(), "assistant".into());
                    a.insert("content".into(), m.content().into());
                    if !m.reasoning.is_empty() {
                        a.insert("reasoning_content".into(), m.reasoning.clone().into());
                    }
                    let calls: Vec<Value> = m
                        .tool_calls()
                        .into_iter()
                        .map(|(name, input)| {
                            call_no += 1;
                            json!({"id": format!("call_{call_no}"), "type": "function",
                                   "function": {"name": name, "arguments": input}})
                        })
                        .collect();
                    if !calls.is_empty() {
                        a.insert("tool_calls".into(), Value::Array(calls));
                    }
                    out.push(Value::Object(a));
                }
                Role::Summary => out.push(json!({"role": "user", "content": format!("{SUMMARY_INTRO}{}", m.text)})),
                Role::Notice | Role::Error => {}
            }
        }
        out
    }

    /// The canonical full prompt for the next assistant turn (no tools). Returns (prompt, ends inside <think>).
    pub fn render_prompt(&self) -> anyhow::Result<(String, bool)> {
        let msgs = Value::Array(self.template_messages());
        let prompt = self.tpl.render(&msgs, None, Some(&self.cfg.effort), true)?;
        Ok((prompt, self.cfg.effort != "off"))
    }

    pub fn notice(&mut self, text: impl Into<String>) {
        self.messages.push(ChatMessage::new(Role::Notice, text));
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.messages.push(ChatMessage::new(Role::Error, text));
    }

    fn check_can_start(&self) -> Result<(), String> {
        if self.turn.is_some() {
            return Err(if self.is_finishing() {
                "finishing the interrupted turn (the backend cannot stop early); wait for it to end".into()
            } else {
                "a reply is being generated; press Ctrl+C to interrupt it first".into()
            });
        }
        if self.runner_state == RunnerState::Failed {
            return Err(format!("the model failed to load: {}", self.runner_error.as_deref().unwrap_or("?")));
        }
        Ok(())
    }

    /// Render the history (ending with the just-pushed user message) and tokenize it.
    fn encode_history(&self) -> Result<(Vec<u32>, bool), String> {
        self.render_prompt()
            .and_then(|(p, in_thinking)| Ok((self.tok.encode(&p)?, in_thinking)))
            .map_err(|e| format!("{e:#}"))
    }

    /// Something to summarize: a reply in the model's history after the last summary.
    fn has_compactable_history(&self) -> bool {
        let start =
            self.messages.iter().rposition(|m| m.role == Role::Summary && m.in_history).map(|i| i + 1).unwrap_or(0);
        self.messages[start..].iter().any(|m| m.in_history && m.role == Role::Assistant)
    }

    /// Start a turn with a user message. Refused while a turn runs or if the model failed to load. When the prompt
    /// would reach `compact_at` of the context, the conversation is compacted first and the message is sent
    /// right after (`SessionEvent::CompactStarted { auto: true }`, then `Compacted { resumed: true }`).
    pub fn submit(&mut self, text: &str) -> Result<(), String> {
        self.check_can_start()?;
        if text.trim().is_empty() {
            return Err("empty message".into());
        }
        let user_msg = self.messages.len();
        self.messages.push(ChatMessage::new(Role::User, text));
        let (ids, in_thinking) = match self.encode_history() {
            Ok(x) => x,
            Err(e) => {
                self.messages.truncate(user_msg);
                return Err(e);
            }
        };
        let threshold = (self.cfg.compact_at as f64 * self.cfg.max_context as f64) as usize;
        if self.cfg.compact_at > 0.0 && ids.len() >= threshold && self.has_compactable_history() {
            self.messages.truncate(user_msg);
            return self.start_compact(None, true, Some(text.to_string()));
        }
        if ids.len() + 1 >= self.cfg.max_context {
            self.messages.truncate(user_msg);
            return Err(format!(
                "the conversation is too long: {} tokens >= {} maximum context; use /compact or /reset",
                ids.len(),
                self.cfg.max_context
            ));
        }
        self.start_turn(user_msg, ids, in_thinking, None)
    }

    /// `/compact [instructions]`: summarize the conversation and continue from the summary.
    pub fn compact(&mut self, instructions: Option<&str>) -> Result<(), String> {
        self.check_can_start()?;
        if !self.has_compactable_history() {
            return Err("nothing to compact yet".into());
        }
        self.start_compact(instructions, false, None)
    }

    fn start_compact(&mut self, instructions: Option<&str>, auto: bool, pending: Option<String>) -> Result<(), String> {
        let mut prompt = COMPACT_PROMPT.to_string();
        if let Some(i) = instructions.map(str::trim).filter(|i| !i.is_empty()) {
            prompt.push_str("\n\nAdditional instructions: ");
            prompt.push_str(i);
        }
        let user_msg = self.messages.len();
        let mut m = ChatMessage::new(Role::User, prompt);
        m.compact = true;
        self.messages.push(m);
        let (ids, in_thinking) = match self.encode_history() {
            Ok(x) => x,
            Err(e) => {
                self.messages.truncate(user_msg);
                return Err(e);
            }
        };
        if ids.len() + 1 >= self.cfg.max_context {
            self.messages.truncate(user_msg);
            return Err(format!(
                "the conversation is too long to summarize: {} tokens >= {} maximum context; use /reset",
                ids.len(),
                self.cfg.max_context
            ));
        }
        let tokens = ids.len();
        self.start_turn(user_msg, ids, in_thinking, Some(CompactJob { before: tokens, pending }))?;
        if let Some(m) = self.messages.last_mut() {
            m.compact = true;
        }
        self.pending_events.push(SessionEvent::CompactStarted { auto, tokens });
        Ok(())
    }

    fn start_turn(
        &mut self,
        user_msg: usize,
        ids: Vec<u32>,
        in_thinking: bool,
        compact: Option<CompactJob>,
    ) -> Result<(), String> {
        let max_new = (self.cfg.max_new as usize).min(self.cfg.max_context - ids.len()) as u32;
        let (tx, rx) = mpsc::unbounded_channel();
        let job = Job {
            req_id: self.req_counter.fetch_add(1, Ordering::Relaxed) + 1,
            priority: micrinf_server::engine::Priority::Interactive,
            label: if compact.is_some() { "compact".into() } else { "chat".into() },
            ids: ids.clone(),
            max_new,
            // no tools in the chat
            sampling: Sampling { ban: self.tok.chat_ban(false, in_thinking), ..self.sampling() },
            mask: None,
            events: tx,
            enqueued: Instant::now(),
        };
        let submitted = self.client.as_ref().ok_or_else(|| "engine stopped".to_string()).and_then(|c| c.submit(job));
        let cancel = match submitted {
            Ok(c) => c,
            Err(e) => {
                self.messages.truncate(user_msg);
                return Err(e);
            }
        };
        let msg = self.messages.len();
        self.messages.push(ChatMessage::new(Role::Assistant, ""));
        self.context_used = ids.len();
        self.turn = Some(Turn {
            msg,
            user_msg,
            events: rx,
            ids_len: ids.len(),
            decoder: IncrementalDecoder::new(),
            parser: OutputParser::new(in_thinking, vec![], HashMap::new()),
            submitted: Instant::now(),
            started: None,
            first_token: None,
            last_token: None,
            think_end: None,
            reused: None,
            base: None,
            progress: None,
            gen_tokens: 0,
            thinking_tokens: 0,
            interrupted: false,
            interrupted_at: None,
            answer_announced: false,
            cancel,
            compact,
        });
        Ok(())
    }

    /// Ctrl+C: freeze the visible reply, mark the turn interrupted and cancel the job. The turn ends when the
    /// backend stops (right away with cancel support; otherwise at its `end`, which `poll` still drains).
    /// Returns false if nothing was running.
    pub fn interrupt(&mut self) -> bool {
        match self.turn.as_mut() {
            Some(t) if !t.interrupted => {
                t.cancel.cancel();
                t.interrupted = true;
                t.interrupted_at = Some((t.submitted.elapsed().as_secs_f64(), t.gen_tokens));
                let m = &mut self.messages[t.msg];
                m.interrupted = true;
                m.interrupted_at = t.interrupted_at;
                true
            }
            _ => false,
        }
    }

    /// New conversation (settings are kept). Not while a turn runs.
    pub fn reset(&mut self) -> Result<(), String> {
        if self.turn.is_some() {
            return Err("cannot reset while a reply is being generated (Ctrl+C first, then wait for it to end)".into());
        }
        self.messages.clear();
        self.context_used = 0;
        self.last = None;
        Ok(())
    }

    /// Process everything that has arrived (non-blocking).
    pub fn poll(&mut self) -> Vec<SessionEvent> {
        let mut out = std::mem::take(&mut self.pending_events);
        self.poll_status(&mut out);
        loop {
            let Some(t) = self.turn.as_mut() else { break };
            match t.events.try_recv() {
                Ok(ev) => self.on_worker_event(ev, &mut out),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.poll_status(&mut out);
                    let why = self.runner_error.clone().unwrap_or_else(|| "model worker stopped".into());
                    self.fail_turn(why, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Block until at least one event is available (runner status or turn event), then process all that arrived.
    /// Returns an empty list right away when there is nothing to wait for.
    pub fn wait(&mut self) -> Vec<SessionEvent> {
        if !self.pending_events.is_empty() {
            return self.poll();
        }
        if self.runner_state == RunnerState::Loading && self.turn.is_none() {
            let r = self.status_rx.recv().unwrap_or_else(|_| Err("model worker stopped".into()));
            let mut out = Vec::new();
            self.apply_status(r, &mut out);
            return out;
        }
        let Some(t) = self.turn.as_mut() else { return self.poll() };
        let mut out = Vec::new();
        match t.events.blocking_recv() {
            Some(ev) => self.on_worker_event(ev, &mut out),
            None => {
                // the worker dropped the job: start-up failure (status arrives first) or a crash
                if self.runner_state == RunnerState::Loading {
                    if let Ok(r) = self.status_rx.recv() {
                        self.apply_status(r, &mut out);
                    }
                }
                let why = self.runner_error.clone().unwrap_or_else(|| "model worker stopped".into());
                self.fail_turn(why, &mut out);
            }
        }
        out.extend(self.poll());
        out
    }

    /// Wait until the runner is loaded (or failed).
    pub fn wait_ready(&mut self) -> Result<(), String> {
        if self.runner_state == RunnerState::Loading {
            let r = self.status_rx.recv().unwrap_or_else(|_| Err("model worker stopped".into()));
            self.apply_status(r, &mut vec![]);
        }
        match self.runner_state {
            RunnerState::Failed => Err(self.runner_error.clone().unwrap_or_default()),
            _ => Ok(()),
        }
    }

    /// Like `wait`, but returns (possibly empty) after `timeout` (live counters that tick without tokens).
    pub fn wait_timeout(&mut self, timeout: Duration) -> Vec<SessionEvent> {
        let deadline = Instant::now() + timeout;
        loop {
            let out = self.poll();
            let now = Instant::now();
            if !out.is_empty() || self.turn.is_none() || now >= deadline {
                return out;
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(5)));
        }
    }

    /// Run the current turn to its end (plain mode / tests), returning every event.
    pub fn wait_turn(&mut self) -> Vec<SessionEvent> {
        let mut out = Vec::new();
        while self.turn.is_some() {
            out.extend(self.wait());
        }
        out
    }

    fn poll_status(&mut self, out: &mut Vec<SessionEvent>) {
        if self.runner_state != RunnerState::Loading {
            return;
        }
        if let Ok(r) = self.status_rx.try_recv() {
            self.apply_status(r, out);
        }
    }

    fn apply_status(&mut self, r: Result<(), String>, out: &mut Vec<SessionEvent>) {
        self.load_time = Some(self.load_started.elapsed().as_secs_f64());
        match r {
            Ok(()) => {
                match self.client.as_ref() {
                    Some(Client::Local(e)) => self.can_cancel = e.status().can_cancel,
                    Some(Client::Remote(r)) => {
                        if let Ok(st) = r.status() {
                            self.can_cancel = st.get("can_cancel").and_then(|c| c.as_bool()).unwrap_or(false);
                            if let Some(a) = self.attached.as_mut() {
                                a.load_s = st.get("load_s").and_then(|l| l.as_f64());
                            }
                        }
                    }
                    None => {}
                }
                self.runner_state = RunnerState::Ready;
                out.push(SessionEvent::RunnerReady);
            }
            Err(e) => {
                self.runner_state = RunnerState::Failed;
                self.runner_error = Some(e.clone());
                out.push(SessionEvent::RunnerFailed(e));
            }
        }
    }

    fn fail_turn(&mut self, why: String, out: &mut Vec<SessionEvent>) {
        let Some(mut t) = self.turn.take() else { return };
        if let Some(c) = t.compact.take() {
            self.abort_compact(&t, c, why.clone(), out);
            self.messages.push(ChatMessage::new(Role::Error, why.clone()));
            out.push(SessionEvent::Error(why));
            return;
        }
        let msg = &mut self.messages[t.msg];
        let empty = msg.reasoning.is_empty() && msg.blocks.is_empty();
        if empty {
            // nothing generated: drop the empty reply and keep the user message out of the model's history
            self.messages.remove(t.msg);
            self.messages[t.user_msg].in_history = false;
        } else {
            msg.interrupted = true;
        }
        self.messages.push(ChatMessage::new(Role::Error, why.clone()));
        out.push(SessionEvent::Error(why));
    }

    fn apply_parse(&mut self, evs: Vec<ParseEvent>, out: &mut Vec<SessionEvent>) {
        let t = self.turn.as_mut().unwrap();
        if t.interrupted {
            return;
        }
        let msg = &mut self.messages[t.msg];
        for ev in evs {
            if !matches!(ev, ParseEvent::Thinking(_)) && !t.answer_announced {
                t.answer_announced = true;
                out.push(SessionEvent::AnswerStarted);
            }
            match ev {
                ParseEvent::Thinking(s) => {
                    msg.reasoning.push_str(&s);
                    out.push(SessionEvent::Thinking(s));
                }
                ParseEvent::Text(s) => {
                    // a new text segment after a tool call starts a new block
                    msg.push_text(&s);
                    out.push(SessionEvent::Text(s));
                }
                ParseEvent::ToolCall { name, input } => {
                    msg.blocks.push(Block::ToolCall { name: name.clone(), input: input.clone() });
                    out.push(SessionEvent::ToolCall { name, input });
                }
                ParseEvent::IncompleteToolCall(raw) => {
                    msg.blocks.push(Block::IncompleteToolCall(raw.clone()));
                    out.push(SessionEvent::IncompleteToolCall(raw));
                }
                ParseEvent::StopSequence(_) => {}
            }
        }
    }

    fn on_worker_event(&mut self, ev: WorkerEvent, out: &mut Vec<SessionEvent>) {
        // a job can only leave the queue once the backend is up
        if self.runner_state == RunnerState::Loading && !matches!(ev, WorkerEvent::Error(_)) {
            if let Ok(r) = self.status_rx.try_recv() {
                self.apply_status(r, out);
            }
        }
        match ev {
            WorkerEvent::Started { reused, base } => {
                let t = self.turn.as_mut().unwrap();
                t.started = Some(Instant::now());
                t.reused = Some(reused);
                t.base = Some(base.clone());
                out.push(SessionEvent::Started { reused, sent: t.ids_len - reused, base });
            }
            WorkerEvent::Progress(d, n) => {
                self.turn.as_mut().unwrap().progress = Some((d, n));
                out.push(SessionEvent::Progress(d, n));
            }
            WorkerEvent::Token(id) => {
                let now = Instant::now();
                let t = self.turn.as_mut().unwrap();
                let first = *t.first_token.get_or_insert(now);
                t.last_token = Some(now);
                t.gen_tokens += 1;
                let thinking = t.parser.in_thinking();
                if thinking {
                    t.thinking_tokens += 1;
                    if !t.interrupted {
                        let m = &mut self.messages[t.msg];
                        m.thinking_tokens = t.thinking_tokens;
                        m.thinking_s = now.duration_since(first).as_secs_f64();
                    }
                }
                if is_eos(id) {
                    return;
                }
                // still parsed after an interrupt (nothing is shown then): keeps the thinking / answer split
                // of the turn's stats right
                let text = t.decoder.push(&self.tok, id);
                if text.is_empty() {
                    return;
                }
                let evs = t.parser.push(&text);
                if thinking && !t.parser.in_thinking() {
                    t.think_end = Some(now);
                }
                self.apply_parse(evs, out);
            }
            WorkerEvent::End(end) => self.finish(end, out),
            WorkerEvent::Error(e) => self.fail_turn(e, out),
        }
    }

    fn finish(&mut self, end: End, out: &mut Vec<SessionEvent>) {
        {
            let t = self.turn.as_mut().unwrap();
            if !t.interrupted {
                let rest = t.decoder.flush(&self.tok);
                let mut evs = if rest.is_empty() { vec![] } else { t.parser.push(&rest) };
                evs.extend(t.parser.finish());
                self.apply_parse(evs, out);
            }
        }
        let t = self.turn.take().unwrap();
        let reused = t.reused.unwrap_or(0);
        let (thinking_s, answer_s) = t.phase_times(t.last_token.unwrap_or_else(Instant::now));
        let stats = TurnStats {
            prompt_tokens: t.ids_len,
            reused,
            sent: t.ids_len - reused,
            base: t.base.clone().unwrap_or_default(),
            gen_tokens: t.gen_tokens,
            thinking_tokens: t.thinking_tokens,
            prefill_s: end.prefill_s,
            decode_s: end.decode_s,
            thinking_s,
            answer_s,
            context: end.context,
            end: end.reason.as_str().into(),
            wall_s: t.submitted.elapsed().as_secs_f64(),
        };
        let truncated = end.reason == EndReason::Length;
        let msg = &mut self.messages[t.msg];
        msg.stats = Some(stats.clone());
        msg.truncated = truncated;
        // An interrupted reply stays in the history as far as it was shown (possibly empty): the runner's snap
        // state holds exactly this prompt, so the next turn reuses it instead of prefilling everything again.
        // (A job cancelled before it started leaves the context as it was.)
        if t.started.is_some() || end.reason != EndReason::Cancelled {
            self.context_used = end.context;
        }
        self.last = Some(stats.clone());
        self.history_stats.push(stats.clone());
        let interrupted = t.interrupted;
        out.push(SessionEvent::Finished { stats, interrupted, truncated });
        let mut t = t;
        if let Some(c) = t.compact.take() {
            if interrupted || truncated {
                let why = if interrupted { "interrupted" } else { "the summary hit the max tokens limit" };
                self.abort_compact(&t, c, format!("compaction {why}; the conversation is unchanged"), out);
            } else {
                self.complete_compact(&t, c, out);
            }
        }
    }

    /// The summary request and its reply leave the history; the conversation stays as it was.
    fn abort_compact(&mut self, t: &Turn, c: CompactJob, reason: String, out: &mut Vec<SessionEvent>) {
        self.messages[t.user_msg].in_history = false;
        if let Some(m) = self.messages.get_mut(t.msg) {
            if m.role == Role::Assistant {
                m.in_history = false;
            }
        }
        self.messages.push(ChatMessage::new(Role::Notice, reason.clone()));
        out.push(SessionEvent::CompactAborted { reason, pending: c.pending });
    }

    fn complete_compact(&mut self, t: &Turn, c: CompactJob, out: &mut Vec<SessionEvent>) {
        let summary = self.messages[t.msg].content().trim().to_string();
        if summary.is_empty() {
            return self.abort_compact(
                t,
                c,
                "compaction failed: the summary is empty; the conversation is unchanged".into(),
                out,
            );
        }
        for m in self.messages.iter_mut() {
            m.in_history = false;
        }
        self.messages.push(ChatMessage::new(Role::Summary, summary));
        let after = self.render_prompt().ok().and_then(|(p, _)| self.tok.encode(&p).ok()).map(|i| i.len()).unwrap_or(0);
        if let Some(m) = self.messages.last_mut() {
            m.compacted = Some((c.before, after));
        }
        self.context_used = after;
        let resumed = match c.pending {
            Some(p) => match self.submit(&p) {
                Ok(()) => true,
                Err(e) => {
                    out.push(SessionEvent::Compacted { before: c.before, after, resumed: false });
                    self.messages.push(ChatMessage::new(Role::Error, e.clone()));
                    out.push(SessionEvent::Error(e));
                    return;
                }
            },
            None => false,
        };
        out.push(SessionEvent::Compacted { before: c.before, after, resumed });
    }

    pub fn set_effort(&mut self, effort: &str) -> Result<(), String> {
        if !EFFORTS.contains(&effort) {
            return Err(format!("effort must be one of {}", EFFORTS.join(", ")));
        }
        self.cfg.effort = effort.to_string();
        Ok(())
    }

    /// Markdown export of the conversation (thinking in <details> blocks).
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("# Chat with {}\n\n", self.cfg.model_id));
        s.push_str(&format!("- effort: {}\n- sampling: {}\n", self.cfg.effort, self.cfg.sampling_text()));
        if let Some(sys) = self.cfg.system.as_deref().filter(|s| !s.is_empty()) {
            s.push_str(&format!("\n## System\n\n{sys}\n"));
        }
        for m in &self.messages {
            match m.role {
                Role::User if m.compact => s.push_str("\n## User\n\n/compact\n"),
                Role::User => s.push_str(&format!("\n## User\n\n{}\n", m.text)),
                Role::Assistant => {
                    s.push_str("\n## Assistant\n\n");
                    if !m.reasoning.trim().is_empty() {
                        s.push_str(&format!(
                            "<details><summary>Thinking ({} tokens, {})</summary>\n\n{}\n\n</details>\n\n",
                            m.thinking_tokens,
                            fmt_secs(m.thinking_s),
                            m.reasoning.trim()
                        ));
                    }
                    for b in &m.blocks {
                        match b {
                            Block::Text(t) => s.push_str(&format!("{t}\n\n")),
                            Block::ToolCall { name, input } => s.push_str(&format!(
                                "```tool_call\n{name} {}\n```\n\n",
                                serde_json::to_string_pretty(input).unwrap_or_default()
                            )),
                            Block::IncompleteToolCall(raw) => {
                                s.push_str(&format!("```tool_call (incomplete)\n{}\n```\n\n", raw.trim()))
                            }
                        }
                    }
                    if m.interrupted {
                        s.push_str("*[interrupted]*\n\n");
                    }
                    if m.truncated {
                        s.push_str("*[max tokens reached]*\n\n");
                    }
                    if let Some(st) = &m.stats {
                        s.push_str(&format!("<sub>{}</sub>\n", stats_line(st)));
                    }
                }
                Role::Summary => s.push_str(&format!("\n## Summary (conversation compacted)\n\n{}\n", m.text)),
                Role::Notice | Role::Error => {}
            }
        }
        s
    }

    /// Linux: the hardware and load plan of the CUDA engine (`hardware` / `plan` as in `/engine/v1/status`), the
    /// in-process engine's or the attached server's.
    #[cfg(not(target_os = "macos"))]
    fn engine_info(&self) -> Option<serde_json::Value> {
        match self.client.as_ref()? {
            Client::Local(_) => Some(micrinf_engine::hw::info()),
            Client::Remote(r) => {
                let st = r.status().ok()?;
                st.get("hardware").filter(|h| h.is_object())?;
                Some(serde_json::json!({"hardware": st["hardware"], "plan": st["plan"]}))
            }
        }
    }

    /// Multi-line summary for /stats.
    pub fn stats_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "model {} · effort {} · {} · max new {}\n",
            self.cfg.model_id,
            self.cfg.effort,
            self.cfg.sampling_text(),
            self.cfg.max_new
        ));
        s.push_str(&format!(
            "runner {:?}{} · context {} / {} tokens\n",
            self.runner_state,
            self.load_time.map(|t| format!(" (loaded in {t:.1}s)")).unwrap_or_default(),
            self.context_used,
            self.cfg.max_context
        ));
        #[cfg(not(target_os = "macos"))]
        if let Some(info) = self.engine_info() {
            let t = micrinf_engine::hw::info_text(&info);
            if !t.is_empty() {
                s.push_str("engine:\n");
                for l in t.lines() {
                    s.push_str(&format!("  {l}\n"));
                }
            }
        }
        let turns = self.messages.iter().filter(|m| m.role == Role::Assistant).count();
        s.push_str(&format!("conversation: {turns} turns\n"));
        if let Some(l) = &self.last {
            s.push_str(&format!("last turn: {}\n", stats_line(l)));
        }
        let h = &self.history_stats;
        const SHOWN: usize = 20;
        if !h.is_empty() {
            s.push_str("turns:\n");
            if h.len() > SHOWN {
                s.push_str(&format!("  ({} earlier turns not shown)\n", h.len() - SHOWN));
            }
            for (i, x) in h.iter().enumerate().skip(h.len().saturating_sub(SHOWN)) {
                s.push_str(&format!("  #{:<3} {}\n", i + 1, turn_breakdown(x)));
            }
        }
        if !h.is_empty() {
            let prompt: usize = h.iter().map(|x| x.prompt_tokens).sum();
            let reused: usize = h.iter().map(|x| x.reused).sum();
            let sent: usize = h.iter().map(|x| x.sent).sum();
            let gen: usize = h.iter().map(|x| x.gen_tokens).sum();
            let think: usize = h.iter().map(|x| x.thinking_tokens).sum();
            let think_s: f64 = h.iter().map(|x| x.thinking_s).sum();
            let ans_s: f64 = h.iter().map(|x| x.answer_s).sum();
            let pf: f64 = h.iter().map(|x| x.prefill_s).sum();
            let dc: f64 = h.iter().map(|x| x.decode_s).sum();
            s.push_str(&format!(
                "all {} turns: prompt {prompt} tokens, reused {reused} ({:.0}%), prefilled {sent} in {pf:.2}s ({} tok/s), \
                 generated {gen} in {dc:.2}s ({} tok/s)",
                h.len(),
                100.0 * reused as f64 / prompt.max(1) as f64,
                fmt_tps(sent, pf, 0),
                fmt_tps(gen, dc, 1),
            ));
            s.push_str(&format!(
                "\n  of which thinking {think} tok in {} and answer {} tok in {}",
                fmt_secs(think_s),
                gen - think,
                fmt_secs(ans_s)
            ));
        }
        s.trim_end().to_string()
    }

    /// Stop: cancel a running turn, close the job queue and wait up to `timeout` for an in-process worker to end
    /// (which drops the backend and frees the model). An attached server keeps running.
    pub fn shutdown(&mut self, timeout: std::time::Duration) {
        if let Some(t) = self.turn.take() {
            t.cancel.cancel();
        }
        self.client = None; // closes the job queue: the worker ends after the current job
        if let Some(w) = self.worker.take() {
            let deadline = Instant::now() + timeout;
            while !w.is_finished() && Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if w.is_finished() {
                let _ = w.join();
            }
        }
    }
}

/// One /stats row: `thinking 318 tok 9.3s (34.1 tok/s) · answer 96 tok 2.8s (35.2 tok/s) · prefill 169 tok 0.41s ·
/// 15.5s total · reused 20311 (live)`
pub fn turn_breakdown(s: &TurnStats) -> String {
    let tps = |t: Option<f64>| t.map(|t| format!("{t:.1}")).unwrap_or_else(|| "–".into());
    format!(
        "thinking {} tok {} ({} tok/s) · answer {} tok {} ({} tok/s) · prefill {} tok {:.2}s · {} total · reused {} ({}){}",
        s.thinking_tokens,
        fmt_secs(s.thinking_s),
        tps(s.thinking_tps()),
        s.answer_tokens(),
        fmt_secs(s.answer_s),
        tps(s.answer_tps()),
        s.sent,
        s.prefill_s,
        fmt_secs(s.wall_s),
        s.reused,
        s.base,
        if s.end == "length" { " · max tokens" } else { "" }
    )
}

/// `412 tok · prefill 169 tok 0.41s (412 tok/s) · decode 29.0 tok/s · reused 20311 (live) · ctx 20891`
pub fn stats_line(s: &TurnStats) -> String {
    format!(
        "{} tok{} · prefill {} tok {:.2}s ({} tok/s) · decode {:.2}s ({} tok/s) · reused {} ({}) · ctx {}",
        s.gen_tokens,
        if s.thinking_tokens > 0 { format!(" ({} thinking)", s.thinking_tokens) } else { String::new() },
        s.sent,
        s.prefill_s,
        fmt_tps(s.sent, s.prefill_s, 0),
        s.decode_s,
        fmt_tps(s.gen_tokens, s.decode_s, 1),
        s.reused,
        s.base,
        s.context
    )
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.worker.is_some() || self.turn.is_some() {
            self.shutdown(std::time::Duration::from_secs(3));
        }
    }
}

/// The test model directory (tokenizer + template fixtures), shared with the integration tests.
#[cfg(test)]
#[path = "../../../micrinf-server/tests/common/mod.rs"]
mod test_model;

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::chat::command::{self, Outcome};
    use micrinf_server::backend::{From, GenEvent};

    use super::test_model as common;

    /// thinking on (the default effort is off)
    fn thinking() -> SessionConfig {
        SessionConfig { effort: "high".into(), ..Default::default() }
    }

    fn assets() -> (Arc<Tok>, Arc<ChatTemplate>) {
        (
            Arc::new(Tok::load(&common::tokenizer_json()).unwrap()),
            Arc::new(ChatTemplate::load(&common::chat_template()).unwrap()),
        )
    }

    #[derive(Debug, Clone, PartialEq)]
    struct GenCall {
        from: From,
        n_ids: usize,
        live_before: usize,
        temperature: f32,
        seed: Option<u64>,
    }

    /// In-process protocol-v2 model: replays scripted replies (text after the prompt's `<think>`), tracks
    /// live / snap like the runner.
    struct Mock {
        tok: Arc<Tok>,
        replies: Arc<Mutex<VecDeque<String>>>,
        calls: Arc<Mutex<Vec<GenCall>>>,
        delay: Duration,
        live: Vec<u32>,
        snap: Vec<u32>,
    }

    impl Backend for Mock {
        fn generate(
            &mut self,
            from: From,
            ids: &[u32],
            max_new: u32,
            s: &Sampling,
            on_event: &mut dyn FnMut(GenEvent),
        ) -> anyhow::Result<End> {
            if from == From::Snap {
                self.live = self.snap.clone();
            }
            self.calls.lock().unwrap().push(GenCall {
                from,
                n_ids: ids.len(),
                live_before: self.live.len(),
                temperature: s.temperature,
                seed: s.seed,
            });
            self.live.extend_from_slice(ids);
            self.snap = self.live.clone();
            let reply = self.replies.lock().unwrap().pop_front().unwrap_or_else(|| "ok</think>ok".into());
            let mut gen = self.tok.encode(&reply)?;
            gen.push(248046);
            gen.truncate(max_new as usize);
            for &t in &gen {
                std::thread::sleep(self.delay);
                on_event(GenEvent::Token(t));
            }
            let reason = if gen.last() == Some(&248046) { EndReason::Eos } else { EndReason::Length };
            if gen.len() > 1 {
                self.live.extend_from_slice(&gen[..gen.len() - 1]);
            }
            Ok(End {
                reason,
                n_prompt: ids.len(),
                n_gen: gen.len(),
                prefill_s: 0.01,
                decode_s: 0.02,
                context: self.live.len(),
            })
        }
        fn save(&mut self, _: &str) -> anyhow::Result<()> {
            Ok(())
        }
        fn load(&mut self, _: &str) -> anyhow::Result<()> {
            Ok(())
        }
        fn drop_slot(&mut self, _: &str) -> anyhow::Result<()> {
            Ok(())
        }
        fn reset(&mut self) -> anyhow::Result<()> {
            self.live.clear();
            self.snap.clear();
            Ok(())
        }
    }

    struct Harness {
        s: Session,
        replies: Arc<Mutex<VecDeque<String>>>,
        calls: Arc<Mutex<Vec<GenCall>>>,
    }

    fn harness(delay_ms: u64, cfg: SessionConfig) -> Harness {
        let (tok, tpl) = assets();
        let replies = Arc::new(Mutex::new(VecDeque::new()));
        let calls = Arc::new(Mutex::new(vec![]));
        let mock = Mock {
            tok: tok.clone(),
            replies: replies.clone(),
            calls: calls.clone(),
            delay: Duration::from_millis(delay_ms),
            live: vec![],
            snap: vec![],
        };
        let s = Session::with_backend(
            tok,
            tpl,
            move || Ok(Box::new(mock) as Box<dyn Backend>),
            cfg,
            StateCache::new(0, 1024),
        );
        Harness { s, replies, calls }
    }

    impl Harness {
        fn turn(&mut self, user: &str, reply: &str) -> TurnStats {
            self.replies.lock().unwrap().push_back(reply.into());
            self.s.submit(user).unwrap();
            let evs = self.s.wait_turn();
            match evs.last() {
                Some(SessionEvent::Finished { stats, .. }) => stats.clone(),
                other => panic!("turn did not finish: {other:?}"),
            }
        }
        fn last_call(&self) -> GenCall {
            self.calls.lock().unwrap().last().unwrap().clone()
        }
    }

    #[test]
    fn turns_reuse_the_live_prefix() {
        let mut h = harness(0, SessionConfig { system: Some("Be brief.".into()), ..thinking() });
        h.s.wait_ready().unwrap();
        let s1 = h.turn("Hi", "Greeting.</think>Hello!");
        assert_eq!((s1.reused, s1.base.as_str(), s1.sent), (0, "reset", s1.prompt_tokens));
        let m = &h.s.messages[1];
        assert_eq!((m.role, m.reasoning.as_str(), m.content().as_str()), (Role::Assistant, "Greeting.", "Hello!"));
        assert_eq!(m.thinking_tokens, h.s.tokenizer().encode("Greeting.</think>").unwrap().len());
        assert!(!m.interrupted && !m.truncated && m.in_history);

        // canonical re-render: everything the runner holds (prompt + reply but EOS) is reused
        let s2 = h.turn("And now?", "Hmm.</think>Now this.");
        assert_eq!((s2.base.as_str(), s2.reused), ("live", s1.context));
        assert_eq!(s2.sent, s2.prompt_tokens - s1.context);
        let c = h.last_call();
        assert_eq!((c.from, c.n_ids, c.live_before), (From::Live, s2.sent, s1.context));

        let (prompt, in_thinking) = h.s.render_prompt().unwrap();
        assert!(in_thinking);
        assert!(prompt.starts_with(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"
        ));
        assert!(prompt.contains("<|im_start|>assistant\n<think>Greeting.</think>Hello!<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
        assert_eq!(h.s.context_used, s2.context);
        assert_eq!(h.s.history_stats.len(), 2);
    }

    #[test]
    fn non_canonical_reply_falls_back_to_snap_and_effort_change_resets() {
        let mut h = harness(0, thinking());
        // whitespace around </think> is trimmed by the template: the reply cannot be reused, the prompt can
        let s1 = h.turn("Q1", "\nthink\n</think>\n\nanswer\n");
        assert_eq!(h.s.messages[1].reasoning, "\nthink\n");
        assert_eq!(h.s.messages[1].content(), "answer");
        let s2 = h.turn("Q2", "x</think>y");
        assert_eq!((s2.base.as_str(), s2.reused), ("snap", s1.prompt_tokens));
        assert_eq!(h.last_call().from, From::Snap);
        // the effort is in the first system line: nothing matches
        h.s.set_effort("off").unwrap();
        let s3 = h.turn("Q3", "plain answer");
        assert_eq!((s3.base.as_str(), s3.reused), ("reset", 0));
        assert!(h.s.render_prompt().unwrap().0.ends_with("<think></think>"));
        let m = h.s.messages.last().unwrap();
        assert_eq!((m.reasoning.as_str(), m.content().as_str(), m.thinking_tokens), ("", "plain answer", 0));
    }

    #[test]
    fn busy_and_interrupt() {
        let mut h = harness(3, thinking());
        h.replies.lock().unwrap().push_back(format!("{}</think>{}", "think ".repeat(30), "word ".repeat(60)));
        h.s.submit("long one").unwrap();
        assert!(h.s.is_busy());
        assert!(h.s.submit("second").unwrap_err().contains("Ctrl+C"));
        assert!(h.s.reset().is_err());
        // wait for some answer text, then interrupt
        loop {
            let evs = h.s.wait();
            if evs.iter().any(|e| matches!(e, SessionEvent::Text(_))) {
                break;
            }
        }
        assert!(h.s.interrupt());
        assert!(!h.s.interrupt());
        assert!(h.s.is_finishing());
        assert!(h.s.submit("third").unwrap_err().contains("finishing"));
        let shown = h.s.messages[1].content();
        let evs = h.s.wait_turn();
        // no more output after the interrupt, but the turn ends normally
        assert!(!evs.iter().any(|e| matches!(e, SessionEvent::Text(_) | SessionEvent::Thinking(_))));
        let Some(SessionEvent::Finished { stats, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
        assert_eq!(stats.end, "eos");
        let m = &h.s.messages[1];
        assert_eq!(m.content(), shown);
        assert!(m.interrupted && m.in_history && !m.content().contains(&"word ".repeat(60)));
        // the partial reply is what the model sees next: the prompt (snap) is reused
        let s2 = h.turn("next", "a</think>b");
        assert_eq!((s2.base.as_str(), s2.reused), ("snap", stats.prompt_tokens));
        assert!(h.s.render_prompt().unwrap().0.contains(&format!("{}<|im_end|>", shown.trim())));
    }

    #[test]
    fn interrupt_before_output_keeps_an_empty_reply() {
        let mut h = harness(0, thinking());
        h.turn("Q1", "t</think>A1");
        h.replies.lock().unwrap().push_back("t2</think>A2".into());
        h.s.submit("never mind").unwrap();
        assert!(h.s.interrupt());
        let evs = h.s.wait_turn();
        let Some(SessionEvent::Finished { stats: s2, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
        let m = &h.s.messages[3];
        assert!(m.interrupted && m.in_history && m.reasoning.is_empty() && m.blocks.is_empty());
        assert_eq!(m.thinking_tokens, 0);
        let prompt = h.s.render_prompt().unwrap().0;
        assert!(prompt.contains("never mind<|im_end|>\n<|im_start|>assistant\n<think></think><|im_end|>\n"));
        // the runner's snap (= the interrupted turn's prompt) is a prefix of the next prompt
        let s3 = h.turn("Q3", "t3</think>A3");
        if s2.end == "cancelled" {
            // cancelled while still queued: the backend never saw it, the previous turn's state is reused
            assert_eq!((s3.base.as_str(), s3.reused), ("live", h.s.history_stats[0].context));
        } else {
            // the backend (no cancel) ran it to the end: the runner's snap is the interrupted turn's prompt
            assert_eq!((s3.base.as_str(), s3.reused), ("snap", s2.prompt_tokens));
        }
    }

    #[test]
    fn tool_calls_length_and_commands() {
        let mut h = harness(0, SessionConfig { max_new: 1000, ..thinking() });
        // canonical form (the template puts the call right after the trimmed text)
        let call = "t</think>Checking.<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";
        h.turn("list files", call);
        let m = &h.s.messages[1];
        assert_eq!(m.content(), "Checking.");
        assert_eq!(m.tool_calls(), vec![("Bash", &json!({"command": "ls -la"}))]);
        let tm = h.s.template_messages();
        assert_eq!(tm[1]["tool_calls"][0]["function"], json!({"name": "Bash", "arguments": {"command": "ls -la"}}));
        // canonical tool-call render: the whole reply is reused
        let s2 = h.turn("ok", "t</think>fine");
        assert_eq!(s2.base, "live");

        // /temp 0 -> greedy, no seed
        assert_eq!(
            command::execute(&mut h.s, command::parse("/temp 0").unwrap().unwrap(), None),
            Outcome::Notice("temperature 0 (greedy)".into())
        );
        h.s.cfg.max_new = 3;
        let s3 = h.turn("go", "one two three four five six");
        let c = h.last_call();
        assert_eq!((c.temperature, c.seed), (0.0, None));
        assert_eq!((s3.end.as_str(), s3.gen_tokens), ("length", 3));
        assert!(h.s.messages.last().unwrap().truncated);

        let md = h.s.to_markdown();
        assert!(md.contains("## User\n\nlist files"));
        assert!(md.contains("```tool_call\nBash {\n  \"command\": \"ls -la\"\n}\n```"));
        assert!(md.contains("<details><summary>Thinking"));
        assert!(md.contains("*[max tokens reached]*"));
        assert!(h.s.stats_text().contains("all 3 turns"));

        assert_eq!(command::execute(&mut h.s, command::Command::Reset, None), Outcome::Reset);
        assert!(h.s.messages.is_empty());
        let s4 = h.turn("fresh", "t</think>new");
        assert_eq!((s4.base.as_str(), s4.reused), ("reset", 0));
    }

    #[test]
    fn too_long_prompt_is_refused() {
        let mut h = harness(0, SessionConfig { max_context: 40, ..thinking() });
        let e = h.s.submit(&"word ".repeat(100)).unwrap_err();
        assert!(e.contains("too long"), "{e}");
        assert!(h.s.messages.is_empty() && !h.s.is_busy());
        assert!(h.s.submit("   ").is_err());
    }
}
