//! Starting turns: the running turn's state, the engine client, prompts, submit / compact, interrupt and reset.

use super::*;

pub(super) struct Turn {
    /// index of the assistant message in `messages`
    pub(super) msg: usize,
    /// index of the user message
    pub(super) user_msg: usize,
    pub(super) events: mpsc::UnboundedReceiver<WorkerEvent>,
    pub(super) ids_len: usize,
    pub(super) decoder: IncrementalDecoder,
    pub(super) parser: Box<dyn ReplyParser>,
    pub(super) submitted: Instant,
    pub(super) started: Option<Instant>,
    pub(super) first_token: Option<Instant>,
    pub(super) last_token: Option<Instant>,
    /// arrival of the token that closed the reasoning (`</think>`)
    pub(super) think_end: Option<Instant>,
    pub(super) reused: Option<usize>,
    pub(super) base: Option<String>,
    pub(super) progress: Option<(usize, usize)>,
    pub(super) gen_tokens: usize,
    pub(super) thinking_tokens: usize,
    pub(super) interrupted: bool,
    pub(super) interrupted_at: Option<(f64, usize)>,
    pub(super) answer_announced: bool,
    pub(super) cancel: CancelHandle,
    pub(super) compact: Option<CompactJob>,
    /// the speed figures measured here (arrival times), for the live line and a server that sends none
    pub(super) meter: Meter,
}

/// A running compaction.
pub(super) struct CompactJob {
    /// prompt tokens of the conversation being summarized (incl. the request)
    pub(super) before: usize,
    /// the message that triggered an automatic compaction
    pub(super) pending: Option<String>,
}

/// Where the model runs.
pub(super) enum Client {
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

impl Turn {
    /// (thinking, answer) decode seconds up to `now`. Thinking runs from the first token to `</think>`; the
    /// answer from there (or from the first token when there was no reasoning).
    pub(super) fn phase_times(&self, now: Instant) -> (f64, f64) {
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

impl Session {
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
        let effort = self.tpl.dialect().effort(&self.cfg.effort);
        let think = micrinf_server::text::sampling::think_budget(self.cfg.think_budgets.of(effort), None, max_new)
            .filter(|_| in_thinking)
            .and_then(|b| self.tpl.dialect().think_budget(&self.tok, b, effort));
        let reasoning_end = self.tpl.dialect().reasoning_end(&self.tok, in_thinking);
        let job = Job {
            req_id: self.req_counter.fetch_add(1, Ordering::Relaxed) + 1,
            priority: micrinf_server::scheduler::Priority::Interactive,
            label: if compact.is_some() { "compact".into() } else { "chat".into() },
            ids: ids.clone(),
            images: Vec::new(),
            max_new,
            // no tools in the chat
            sampling: Sampling { ban: self.tpl.dialect().chat_ban(&self.tok, false, in_thinking), ..self.sampling() },
            mask: None,
            think,
            reasoning_end,
            mark: None,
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
            parser: self.tpl.dialect().parser(in_thinking, false, vec![], HashMap::new()),
            submitted: Instant::now(),
            meter: Meter::new(Instant::now(), 0, reasoning_end).client_clock(),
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
}
