//! Worker events: polling and waiting, parsing the output, finishing turns and compactions.

use super::*;

impl Session {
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
                let now = Instant::now();
                t.started = Some(now);
                t.meter.set_prefill_total(t.ids_len.saturating_sub(reused));
                t.meter.set_cached_tokens(reused);
                t.meter.resume(now);
                t.reused = Some(reused);
                t.base = Some(base.clone());
                out.push(SessionEvent::Started { reused, sent: t.ids_len - reused, base });
            }
            WorkerEvent::Progress(d, n) => {
                let t = self.turn.as_mut().unwrap();
                t.meter.progress(d, Instant::now());
                t.progress = Some((d, n));
                out.push(SessionEvent::Progress(d, n));
            }
            WorkerEvent::Token(id) => {
                let now = Instant::now();
                let t = self.turn.as_mut().unwrap();
                t.meter.token(id, now);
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
                if self.tpl.dialect().is_eos(id) {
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
        // the server's figures, else those measured here
        let server = end.timing.is_some();
        let mut timing = end.timing.clone().unwrap_or_else(|| t.meter.timing(Instant::now()));
        // (a reply without reasoning has no thinking time, the server's figure counts from the first token)
        timing = timing.reasoned(t.parser.reasoned() || t.thinking_tokens > 0);
        if timing.cached_tokens == 0 && reused > 0 {
            timing.cached_tokens = reused;
        }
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
            timing,
            server_timing: server,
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
}
