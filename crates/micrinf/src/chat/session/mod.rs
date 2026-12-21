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

use micrinf_server::api::client::RemoteEngine;
use micrinf_server::cache::StateCache;
use micrinf_server::scheduler::backend::{Backend, End, EndReason, Sampling};
use micrinf_server::scheduler::timing::{Meter, Timing};
use micrinf_server::scheduler::{CancelHandle, Engine, Job, WorkerEvent};
use micrinf_server::text::dialect::ReplyParser;
use micrinf_server::text::parser::ParseEvent;
use micrinf_server::text::template::ChatTemplate;
use micrinf_server::text::tokenizer::{IncrementalDecoder, Tok};

pub use micrinf_server::api::server::EFFORTS;

mod events;
mod message;
mod report;
mod stats;
mod turn;

pub use message::{Block, ChatMessage, Role};
pub use stats::{
    done_line, fmt_secs, fmt_tps, interrupted_line, live_line, phase_tps, stats_line, thinking_summary, totals_line,
    turn_breakdown, LiveTurn, TurnStats,
};
use turn::*;

/// The summary request of `/compact` (starts with `micrinf_server::scheduler::fake::SUMMARY_MARKER`).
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
    /// max | xhigh | high | low | off
    pub effort: String,
    pub system: Option<String>,
    /// sampling values set explicitly (`--temp`, `/temp`, ...); the others follow the effort's mode defaults
    /// (`micrinf_server::text::sampling`: thinking 0.6 / 0.95 / 20 / 0, effort off 0.7 / 0.8 / 20 / presence 0)
    pub sampling: micrinf_server::text::sampling::Overrides,
    /// script-switch penalty (`--script-penalty`)
    pub script_penalty: f32,
    /// foreign-script penalty F (`--foreign-penalty`; used in the global mode only)
    pub foreign_penalty: f32,
    /// repetition guard (`--dry-multiplier` etc.)
    pub repeat: micrinf_server::scheduler::backend::Repeat,
    /// thinking budget per effort (`--think-budget`)
    pub think_budgets: micrinf_server::text::sampling::ThinkBudgets,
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
            script_penalty: micrinf_server::text::sampling::SCRIPT_PENALTY,
            foreign_penalty: micrinf_server::text::sampling::FOREIGN_PENALTY,
            repeat: micrinf_server::text::sampling::REPEAT,
            think_budgets: micrinf_server::text::sampling::THINK_BUDGETS,
            max_new: 32768,
            max_context: micrinf_server::run::brand::DEFAULT_MAX_CONTEXT,
            compact_at: 0.9,
        }
    }
}

impl SessionConfig {
    /// Sampling of the next turn (explicit values over the mode defaults of the current effort).
    pub fn params(&self) -> micrinf_server::text::sampling::Params {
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

/// The language mode of the model (`/mode`): the active one and the modes the model offers (`korean`; `global` too
/// for a model with two output heads).
#[derive(Debug, Clone, PartialEq)]
pub struct ModeInfo {
    pub active: micrinf_models::LangMode,
    pub modes: &'static [micrinf_models::LangMode],
}

impl ModeInfo {
    /// The model offers more than one mode.
    pub fn choice(&self) -> bool {
        self.modes.len() > 1
    }
}

/// Builds the backend again in another language mode (`/mode`): a new session whose engine (in-process, or a
/// restarted server) loads only that mode's head. The conversation stays in the session that switches.
pub type Reload = Box<dyn FnMut(micrinf_models::LangMode) -> anyhow::Result<Session>>;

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
    /// where `/effort`, `/thinking` and `/mode` are remembered (`crate::chat::prefs`; None: not saved)
    pub prefs: Option<std::path::PathBuf>,
    /// the language mode (None: not known, e.g. the CUDA engine)
    pub mode: Option<ModeInfo>,
    /// how `/mode` switches (None: it cannot here, e.g. a server started elsewhere)
    pub reload: Option<Reload>,
    /// the speculative decoding of the server (`dflash2`, `mtp` or `off`, from its status; None: not known)
    pub speculate: Option<String>,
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
        let eos = tpl.dialect().eos();
        Self::with_backend(
            tok,
            tpl,
            move || {
                let mut engine = micrinf_server::scheduler::backend::NativeEngine::spawn(opts)?;
                engine.set_end_tokens(eos);
                Ok(Box::new(engine) as Box<dyn Backend>)
            },
            cfg,
            StateCache::new(slots, slot_min_tokens),
        )
    }

    /// The in-process fake model (canned replies; tests and UI trials).
    pub fn spawn_fake(
        tok: Arc<Tok>,
        tpl: Arc<ChatTemplate>,
        fake: micrinf_server::scheduler::fake::FakeConfig,
        cfg: SessionConfig,
        slots: usize,
    ) -> Self {
        let t2 = tok.clone();
        Self::with_backend(
            tok,
            tpl,
            move || Ok(Box::new(micrinf_server::scheduler::fake::FakeBackend::new(t2, fake)) as Box<dyn Backend>),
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
            prefs: None,
            mode: None,
            reload: None,
            speculate: None,
        }
    }

    /// `/mode`: load the model again with only the head of mode `m` (an in-process engine is stopped first: two
    /// copies would not fit; an attached server is restarted by the reload). The conversation, settings and
    /// statistics stay; the next turn prefills the conversation again. The choice is remembered on success.
    pub fn switch_mode(&mut self, m: micrinf_models::LangMode) -> Result<(), String> {
        if self.is_busy() {
            return Err("a reply is running; switch the mode when it is done".into());
        }
        let Some(mut reload) = self.reload.take() else {
            return Err("the mode cannot be switched here".into());
        };
        if self.attached.is_none() {
            self.shutdown(Duration::from_secs(60));
        }
        let r = reload(m);
        self.reload = Some(reload);
        match r {
            Ok(new) => {
                self.take_backend(new);
                if let Some(p) = &self.prefs {
                    crate::chat::prefs::update(p, |x| x.mode = Some(m));
                }
                Ok(())
            }
            Err(e) => {
                let e = format!("{e:#}");
                // the old engine is gone: stopped above, or its server stopped by the reload before it failed
                let gone = match &self.client {
                    Some(Client::Remote(r)) => r.status().is_err(),
                    _ => true,
                };
                if gone {
                    self.client = None;
                    self.runner_state = RunnerState::Failed;
                    self.runner_error = Some(e.clone());
                }
                Err(e)
            }
        }
    }

    /// Use `new`'s backend (engine or server, load state, mode) and keep this session's conversation.
    fn take_backend(&mut self, mut new: Session) {
        self.client = new.client.take();
        self.worker = new.worker.take();
        std::mem::swap(&mut self.status_rx, &mut new.status_rx);
        self.runner_state = new.runner_state;
        self.runner_error = new.runner_error.take();
        self.can_cancel = new.can_cancel;
        self.attached = new.attached.take();
        self.load_started = new.load_started;
        self.load_time = new.load_time;
        self.mode = new.mode.take();
        self.cfg.max_context = new.cfg.max_context;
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
            timing: t.meter.timing(now),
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
            // the scripts of the conversation so far (system and user messages) are the request's own
            foreign: if self.mode.as_ref().is_some_and(|m| m.active == micrinf_models::LangMode::Global) {
                micrinf_server::text::sampling::foreign_of(self.cfg.foreign_penalty, &self.template_messages(), false)
            } else {
                Default::default()
            },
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
        Ok((prompt, self.tpl.dialect().thinks(&self.cfg.effort)))
    }

    pub fn notice(&mut self, text: impl Into<String>) {
        self.messages.push(ChatMessage::new(Role::Notice, text));
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.messages.push(ChatMessage::new(Role::Error, text));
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

impl Drop for Session {
    fn drop(&mut self) {
        if self.worker.is_some() || self.turn.is_some() {
            self.shutdown(std::time::Duration::from_secs(3));
        }
    }
}

/// The test model directory (tokenizer + template fixtures), shared with the integration tests.
#[cfg(test)]
#[path = "../../../../micrinf-server/tests/common/mod.rs"]
mod test_model;

#[cfg(test)]
mod tests;
