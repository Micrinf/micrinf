//! TUI application state: conversation pane, input box, status bar. Terminal-independent (draws into any
//! ratatui `Frame`, takes crossterm `Event`s), so it can be tested with `TestBackend`.
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph};
use ratatui::Frame;

use super::input::InputBox;
use super::markdown::{self, Seg};
use super::LogBuffer;
use crate::chat::command::{self, Outcome, KEYS};
use crate::chat::prefs::ThinkingMode;
use crate::chat::queue::{self, InputQueue};
use crate::chat::session::{
    done_line, interrupted_line, thinking_summary, Block as MsgBlock, ChatMessage, LiveTurn, Phase, Role, RunnerState,
    Session, SessionEvent,
};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_INPUT_ROWS: usize = 10;
/// The live numbers (line under the reply, status bar) refresh this often, or on a phase change: ~5×/s keeps
/// them readable instead of flickering with every frame.
const LIVE_REFRESH: Duration = Duration::from_millis(200);
/// After Ctrl+C stops a reply, the queue waits this long before it continues; a second Ctrl+C within it clears
/// the queue.
pub const DOUBLE_PRESS: Duration = Duration::from_secs(1);
/// Queued entries listed above the input box (more are summarized as `… +N more`).
const MAX_QUEUE_ROWS: usize = 5;

pub struct App {
    pub session: Session,
    pub input: InputBox,
    /// expand all thinking blocks (Ctrl+T)
    pub show_thinking: bool,
    /// how thinking blocks are shown (`/thinking`)
    pub thinking: ThinkingMode,
    /// first visible line of the conversation; None = follow the bottom
    scroll_top: Option<usize>,
    /// conversation viewport height at the last draw
    view_height: usize,
    total_lines: usize,
    cache: Vec<Option<(usize, ThinkingMode, Vec<Line<'static>>)>>,
    flash: Option<(String, Instant, bool)>,
    quit_armed: Option<Instant>,
    pub quit: bool,
    /// full terminal clear requested (Ctrl+L)
    pub clear_screen: bool,
    sent_history: Vec<String>,
    history_pos: Option<usize>,
    started: Instant,
    logs: Option<LogBuffer>,
    pub dirty: bool,
    /// snapshot of the running turn's numbers, shared by the live line and the status bar
    live: Option<(Instant, LiveTurn)>,
    /// messages and commands entered while a reply runs; sent in order, one per finished turn
    pub queue: InputQueue,
    /// when Ctrl+C last stopped a reply (the queue waits `DOUBLE_PRESS` after it)
    last_interrupt: Option<Instant>,
    /// `/mode`: the switch runs at the next tick, once the notice about it is on screen
    pending_mode: Option<micrinf_models::LangMode>,
}

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn fmt_k(n: usize) -> String {
    if n >= 10_000 {
        format!("{:.0}K", n as f64 / 1000.0)
    } else if n >= 1000 {
        format!("{:.1}K", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

impl App {
    pub fn new(session: Session, thinking: ThinkingMode, logs: Option<LogBuffer>) -> Self {
        Self {
            session,
            input: InputBox::new(),
            show_thinking: false,
            thinking,
            scroll_top: None,
            view_height: 20,
            total_lines: 0,
            cache: vec![],
            flash: None,
            quit_armed: None,
            quit: false,
            clear_screen: false,
            sent_history: vec![],
            history_pos: None,
            started: Instant::now(),
            logs,
            dirty: true,
            live: None,
            queue: InputQueue::new(),
            last_interrupt: None,
            pending_mode: None,
        }
    }

    /// Refresh the live snapshot when it is older than `LIVE_REFRESH` or the phase changed.
    fn refresh_live(&mut self) {
        let Some(cur) = self.session.live() else {
            self.live = None;
            return;
        };
        let stale = match &self.live {
            Some((t, l)) => {
                t.elapsed() >= LIVE_REFRESH
                    || l.phase != cur.phase
                    || l.interrupted != cur.interrupted
                    || l.progress.is_some() != cur.progress.is_some()
            }
            None => true,
        };
        if stale {
            self.live = Some((Instant::now(), cur));
        }
    }

    /// The running turn's numbers as last refreshed (None when idle).
    pub fn live(&self) -> Option<&LiveTurn> {
        self.live.as_ref().filter(|_| self.session.is_busy()).map(|(_, l)| l)
    }

    fn spinner(&self) -> &'static str {
        SPINNER[(self.started.elapsed().as_millis() / 100) as usize % SPINNER.len()]
    }

    /// A note in the status line for a few seconds (e.g. that a newer release exists).
    pub fn note(&mut self, msg: impl Into<String>) {
        self.flash(msg, false);
    }

    fn flash(&mut self, msg: impl Into<String>, error: bool) {
        self.flash = Some((msg.into(), Instant::now(), error));
    }

    fn invalidate(&mut self) {
        self.cache.clear();
    }

    /// Pull session events and send the next queued entry when the session is free; returns true if anything
    /// changed.
    pub fn tick(&mut self) -> bool {
        // a `/mode` switch, after the frame that shows its notice (it blocks while the model or server restarts)
        if let Some(m) = self.pending_mode.filter(|_| !self.dirty) {
            self.pending_mode = None;
            self.run_switch(m);
            return true;
        }
        let evs = self.session.poll();
        let mut changed = !evs.is_empty();
        for ev in &evs {
            match ev {
                SessionEvent::Finished { .. }
                | SessionEvent::RunnerReady
                | SessionEvent::RunnerFailed(_)
                | SessionEvent::Compacted { .. } => self.invalidate(),
                SessionEvent::Error(e) => {
                    self.invalidate();
                    if !self.queue.is_empty() {
                        self.queue.paused = true;
                        self.flash(format!("{e} · queue paused: Enter resumes"), true);
                    }
                }
                SessionEvent::CompactAborted { reason, pending } => {
                    self.invalidate();
                    self.flash(reason.clone(), true);
                    if let Some(p) = pending {
                        // the message that triggered the compaction was not sent: give it back
                        self.give_back(p.clone());
                        if self.queue.paused {
                            self.flash(format!("{reason} · queue paused: Enter resumes"), true);
                        }
                    }
                }
                _ => {}
            }
            if let SessionEvent::RunnerFailed(e) = ev {
                self.session.error(format!("the model failed to load: {e}"));
            }
        }
        changed |= self.drain();
        // the "continues in …" countdown of a held queue
        changed |= !self.queue.is_empty() && self.hold_left().is_some();
        if let Some((_, t, _)) = &self.flash {
            if t.elapsed() > Duration::from_secs(4) {
                self.flash = None;
                changed = true;
            }
        }
        // spinners and live tok/s
        if self.session.is_busy() || self.session.runner_state() == RunnerState::Loading {
            changed = true;
        }
        self.dirty |= changed;
        changed
    }

    pub fn handle_event(&mut self, ev: Event) {
        self.dirty = true;
        match ev {
            // only presses (and auto-repeat): with the kitty keyboard protocol terminals also report releases
            Event::Key(k) if k.kind != KeyEventKind::Release => self.handle_key(k),
            Event::Paste(s) => self.input.insert_str(&s),
            Event::Mouse(m) => match m.kind {
                MouseEventKind::ScrollUp => self.scroll_up(3),
                MouseEventKind::ScrollDown => self.scroll_down(3),
                _ => {}
            },
            _ => {}
        }
    }

    fn scroll_up(&mut self, n: usize) {
        let max_top = self.total_lines.saturating_sub(self.view_height);
        let top = self.scroll_top.unwrap_or(max_top);
        self.scroll_top = Some(top.saturating_sub(n));
    }

    fn scroll_down(&mut self, n: usize) {
        if let Some(top) = self.scroll_top {
            let max_top = self.total_lines.saturating_sub(self.view_height);
            self.scroll_top = if top + n >= max_top { None } else { Some(top + n) };
        }
    }

    pub fn handle_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        if !(ctrl && k.code == KeyCode::Char('c')) {
            self.quit_armed = None;
        }
        match k.code {
            KeyCode::Char('c') if ctrl => self.on_ctrl_c(),
            KeyCode::Char('u') if ctrl && self.input.is_empty() && !self.queue.is_empty() => {
                if let Some(t) = self.queue.pop_back() {
                    self.flash(format!("removed from the queue: {}", queue::preview(&t, 40)), false);
                }
            }
            KeyCode::Char('d') if ctrl && self.input.is_empty() => self.quit = true,
            KeyCode::Char('d') if ctrl => self.input.delete(),
            KeyCode::Char('t') if ctrl => {
                self.show_thinking = !self.show_thinking;
                self.invalidate();
            }
            KeyCode::Char('l') if ctrl => self.clear_screen = true,
            KeyCode::Char('p') if ctrl => self.history_prev(),
            KeyCode::Char('n') if ctrl => self.history_next(),
            KeyCode::Char('j') if ctrl => self.input.newline(),
            KeyCode::Enter if shift || alt || ctrl => self.input.newline(),
            KeyCode::Enter => {
                if self.input.prev_char() == Some('\\') {
                    self.input.backspace();
                    self.input.newline();
                } else {
                    self.submit();
                }
            }
            KeyCode::PageUp => self.scroll_up(self.view_height.saturating_sub(2).max(1)),
            KeyCode::PageDown => self.scroll_down(self.view_height.saturating_sub(2).max(1)),
            KeyCode::Up if shift => self.scroll_up(3),
            KeyCode::Down if shift => self.scroll_down(3),
            KeyCode::Up => {
                if !self.input.move_up() {
                    self.scroll_up(1);
                }
            }
            KeyCode::Down => {
                if !self.input.move_down() {
                    self.scroll_down(1);
                }
            }
            KeyCode::Home if ctrl => self.scroll_top = Some(0),
            KeyCode::End if ctrl => self.scroll_top = None,
            KeyCode::Esc => self.scroll_top = None,
            _ => {
                self.input.handle_key(&k);
            }
        }
    }

    /// Time left before a queue held by Ctrl+C continues (None when not held).
    fn hold_left(&self) -> Option<Duration> {
        self.last_interrupt.and_then(|t| DOUBLE_PRESS.checked_sub(t.elapsed())).filter(|d| !d.is_zero())
    }

    fn clear_queue(&mut self) {
        let n = self.queue.clear();
        self.last_interrupt = None;
        self.flash(format!("queue cleared ({n} {})", if n == 1 { "entry" } else { "entries" }), false);
    }

    /// Ctrl+C, in order: a second press right after an interrupt (or while the interrupted reply is still
    /// finishing) clears the queue; stop the running reply (the queue continues after `DOUBLE_PRESS`); clear the
    /// input; clear the queue; press twice to quit.
    fn on_ctrl_c(&mut self) {
        if !self.queue.is_empty() && (self.hold_left().is_some() || self.session.is_finishing()) {
            self.clear_queue();
            return;
        }
        if self.session.is_busy() && !self.session.is_finishing() {
            self.session.interrupt();
            self.last_interrupt = Some(Instant::now());
            self.invalidate();
            let msg = if self.session.can_cancel() {
                "interrupted".to_string()
            } else {
                "interrupted; the backend finishes the reply in the background (it cannot stop early)".to_string()
            };
            match self.queue.len() {
                0 => self.flash(msg, false),
                n => self.flash(format!("{msg} · {n} queued continue · Ctrl+C again clears the queue"), false),
            }
            return;
        }
        if !self.input.is_empty() {
            self.input.clear();
            self.history_pos = None;
            return;
        }
        if !self.queue.is_empty() {
            self.clear_queue();
            return;
        }
        match self.quit_armed {
            Some(t) if t.elapsed() < Duration::from_secs(2) => self.quit = true,
            _ => {
                self.quit_armed = Some(Instant::now());
                let extra = if self.session.is_busy() { " (stops the reply)" } else { "" };
                self.flash(format!("press Ctrl+C again to quit{extra}"), false);
            }
        }
    }

    fn history_prev(&mut self) {
        if self.sent_history.is_empty() {
            return;
        }
        let i = match self.history_pos {
            None => self.sent_history.len() - 1,
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_pos = Some(i);
        self.input.set_text(&self.sent_history[i].clone());
    }

    fn history_next(&mut self) {
        match self.history_pos {
            Some(i) if i + 1 < self.sent_history.len() => {
                self.history_pos = Some(i + 1);
                self.input.set_text(&self.sent_history[i + 1].clone());
            }
            Some(_) => {
                self.history_pos = None;
                self.input.clear();
            }
            None => {}
        }
    }

    fn remember(&mut self, text: String) {
        if self.sent_history.last() != Some(&text) {
            self.sent_history.push(text);
        }
        self.history_pos = None;
    }

    /// Enter: run a command or send the message; while a reply runs (or earlier entries wait), add it to the
    /// queue instead. `/quit`, `/help` and mistyped commands are handled at once. On an empty input, Enter resumes
    /// a paused queue.
    pub fn submit(&mut self) {
        let text = self.input.text();
        if text.trim().is_empty() {
            if self.queue.paused {
                self.queue.paused = false;
                self.flash("queue resumed", false);
            }
            return;
        }
        let parsed = command::parse(&text);
        let at_once = match &parsed {
            Some(Ok(c)) => c.runs_at_once(),
            Some(Err(_)) => true,
            None => false,
        };
        if !at_once
            && (self.session.is_busy() || self.pending_mode.is_some() || (!self.queue.is_empty() && !self.queue.paused))
        {
            self.queue.push(text.clone());
            self.remember(text);
            self.input.clear();
            return;
        }
        // idle (or a paused queue): this entry goes first; the queue resumes after it
        let result = self.run_input(&text);
        match (&result, parsed.is_some()) {
            (Ok(()), _) | (Err(_), true) => {
                if result.is_ok() && !at_once {
                    self.queue.paused = false;
                }
                self.remember(text);
                self.input.clear();
                self.scroll_top = None;
            }
            (Err(e), false) => self.flash(e.clone(), true),
        }
    }

    /// Run a command or send a message now. A command's result is shown here; Err for a failed command (already
    /// shown) or a message the session refused (not shown).
    fn run_input(&mut self, text: &str) -> Result<(), String> {
        let Some(cmd) = command::parse(text) else {
            return self.session.submit(command::message_text(text));
        };
        let outcome = match cmd {
            Ok(c) => command::execute(&mut self.session, c, Some(KEYS)),
            Err(e) => Outcome::Error(e),
        };
        match outcome {
            Outcome::Notice(n) => self.session.notice(n),
            Outcome::Error(e) => {
                self.flash(e.clone(), true);
                self.session.error(e.clone());
                return Err(e);
            }
            Outcome::Reset => {
                self.invalidate();
                self.session.notice("new conversation");
            }
            Outcome::TurnStarted => {}
            Outcome::Thinking(None) => self.session.notice(command::thinking_text(self.thinking)),
            Outcome::Thinking(Some(m)) => {
                self.thinking = m;
                self.show_thinking = false;
                self.invalidate();
                self.session.notice(format!("thinking: {}", m.as_str()));
            }
            Outcome::SwitchMode(m) => {
                let how = if self.session.attached.is_some() { "restarting the server" } else { "reloading the model" };
                self.session.notice(format!(
                    "switching to the {m} mode: {how} with only that head (the conversation is kept)…"
                ));
                self.pending_mode = Some(m);
                self.dirty = true;
            }
            Outcome::Quit => self.quit = true,
        }
        Ok(())
    }

    fn run_switch(&mut self, m: micrinf_models::LangMode) {
        match self.session.switch_mode(m) {
            Ok(()) => {
                self.invalidate();
                self.session.notice(format!("mode: {m} ({}) · loading the model", m.about().0));
            }
            Err(e) => {
                let e = format!("/mode {m}: {e}");
                self.flash(e.clone(), true);
                self.session.error(e);
            }
        }
        self.dirty = true;
    }

    /// Run queued entries while the session is free: a message starts a turn (and ends the loop); commands that
    /// do not start a turn run one after another. An error pauses the queue (Enter resumes it).
    fn drain(&mut self) -> bool {
        let mut ran = false;
        while !self.quit
            && !self.queue.paused
            && self.pending_mode.is_none()
            && !self.session.is_busy()
            && !self.session.has_pending_events()
            && self.hold_left().is_none()
        {
            let Some(text) = self.queue.pop_front() else { break };
            ran = true;
            self.scroll_top = None;
            let is_cmd = command::parse(&text).is_some();
            if let Err(e) = self.run_input(&text) {
                if !is_cmd {
                    // refused (e.g. too long for the context): the message goes back to the input box
                    self.session.error(format!("queued message not sent: {e}"));
                    self.give_back(text);
                }
                if !self.queue.is_empty() {
                    self.queue.paused = true;
                    self.flash(format!("{e} · queue paused: Enter resumes"), true);
                } else if !is_cmd {
                    self.flash(e, true);
                }
            }
        }
        ran
    }

    /// A message that was not sent goes back to the input box (to the front of the queue if the user is typing);
    /// a queue left behind it pauses, so nothing jumps ahead of it.
    fn give_back(&mut self, text: String) {
        if self.input.is_empty() {
            self.input.set_text(&text);
        } else {
            self.queue.push_front(text);
        }
        if !self.queue.is_empty() {
            self.queue.paused = true;
        }
    }

    // ---- rendering ----------------------------------------------------------------------------------------

    fn message_lines(&self, idx: usize, width: usize) -> Vec<Line<'static>> {
        let m = &self.session.messages[idx];
        let streaming = self.session.current_message() == Some(idx);
        let live = if streaming { self.live() } else { None };
        let mode = if self.show_thinking { ThinkingMode::Show } else { self.thinking };
        render_message(m, width, mode, live, self.spinner(), self.session.can_cancel())
    }

    /// All conversation lines for `width` (finished messages are cached).
    fn conversation_lines(&mut self, width: usize) -> Vec<Line<'static>> {
        let n = self.session.messages.len();
        if self.cache.len() > n {
            self.cache.clear();
        }
        self.cache.resize(n, None);
        let current = self.session.current_message();
        let mut out: Vec<Line<'static>> = Vec::new();
        for i in 0..n {
            if i > 0 {
                out.push(Line::from(""));
            }
            if Some(i) == current {
                out.extend(self.message_lines(i, width));
                continue;
            }
            let mode = if self.show_thinking { ThinkingMode::Show } else { self.thinking };
            let fresh = match &self.cache[i] {
                Some((w, t, _)) => *w != width || *t != mode,
                None => true,
            };
            if fresh {
                let lines = self.message_lines(i, width);
                self.cache[i] = Some((width, mode, lines));
            }
            out.extend(self.cache[i].as_ref().unwrap().2.iter().cloned());
        }
        out
    }

    fn welcome_lines(&self, width: usize) -> Vec<Line<'static>> {
        let s = &self.session;
        let mut out = vec![
            Line::from(vec![
                Span::styled(
                    micrinf_server::brand::CLI,
                    Style::default().add_modifier(Modifier::BOLD).fg(Color::Magenta),
                ),
                Span::styled(format!("  ·  {}  ·  local", s.cfg.model_id), dim()),
            ]),
            Line::from(""),
        ];
        match s.runner_state() {
            RunnerState::Loading => {
                out.push(Line::from(vec![
                    Span::styled(format!("{} ", self.spinner()), Style::default().fg(Color::Yellow)),
                    Span::raw(match &s.attached {
                        Some(a) => format!(
                            "{} the server {} (pid {}): loading the model… {:.1}s",
                            if a.started { "started" } else { "attached to" },
                            a.url,
                            a.pid,
                            s.load_started.elapsed().as_secs_f64()
                        ),
                        None => format!("loading the model… {:.1}s", s.load_started.elapsed().as_secs_f64()),
                    }),
                ]));
                out.push(Line::from(Span::styled("you can type your first message meanwhile; it is queued", dim())));
                if let Some(logs) = &self.logs {
                    out.push(Line::from(""));
                    for l in logs.tail(6) {
                        out.extend(markdown::wrap(&[(markdown::sanitize(&l), dim())], width, &[], &[]));
                    }
                }
            }
            RunnerState::Ready => {
                let ready = match &s.attached {
                    Some(a) => format!(
                        "ready · {} server {} (pid {}{})",
                        if a.started { "started the" } else { "attached to the" },
                        a.url,
                        a.pid,
                        a.load_s.map(|l| format!(", model loaded in {l:.1}s")).unwrap_or_default()
                    ),
                    None => format!("ready (loaded in {:.1}s)", s.load_time.unwrap_or(0.0)),
                };
                out.push(Line::from(vec![Span::styled("● ", Style::default().fg(Color::Green)), Span::raw(ready)]));
                out.push(Line::from(Span::styled(
                    "Type a message and press Enter. Shift+Enter / Alt+Enter / Ctrl+J for a newline, /help for commands.",
                    dim(),
                )));
            }
            RunnerState::Failed => {}
        }
        out
    }

    pub fn draw(&mut self, f: &mut Frame) {
        self.refresh_live();
        let area = f.area();
        let inner_w = area.width.saturating_sub(2).max(4) as usize;
        let (rows, (cur_row, cur_col)) = self.input.layout(inner_w);
        self.input.width = inner_w;
        let input_h = rows.len().clamp(1, MAX_INPUT_ROWS) as u16 + 2;
        let status = self.status_lines(area.width as usize);
        let queued = self.queue_lines(area.width.saturating_sub(1) as usize);
        let [conv_area, queue_area, input_area, status_area] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(queued.len() as u16),
            Constraint::Length(input_h),
            Constraint::Length(status.len() as u16),
        ])
        .areas(area);

        // conversation
        let conv_w = conv_area.width.saturating_sub(1).max(4) as usize;
        let mut lines = self.welcome_lines(conv_w);
        if !self.session.messages.is_empty() {
            lines.push(Line::from(""));
            lines.extend(self.conversation_lines(conv_w));
        }
        self.total_lines = lines.len();
        self.view_height = conv_area.height as usize;
        let max_top = self.total_lines.saturating_sub(self.view_height);
        let top = match self.scroll_top {
            Some(t) if t < max_top => t,
            Some(_) => {
                self.scroll_top = None;
                max_top
            }
            None => max_top,
        };
        let visible: Vec<Line> = lines.into_iter().skip(top).take(self.view_height).collect();
        let conv_rect = Rect { x: conv_area.x + 1, width: conv_area.width.saturating_sub(1), ..conv_area };
        f.render_widget(Paragraph::new(visible), conv_rect);
        if self.scroll_top.is_some() && conv_area.height > 0 {
            let more = self.total_lines - top - self.view_height.min(self.total_lines - top);
            let tag = format!(" ↓ {more} more lines (Esc) ");
            let w = tag.chars().count() as u16;
            if conv_area.width > w {
                let r = Rect { x: conv_area.right() - w, y: conv_area.bottom() - 1, width: w, height: 1 };
                f.render_widget(
                    Paragraph::new(Span::styled(tag, Style::default().fg(Color::Black).bg(Color::Yellow))),
                    r,
                );
            }
        }

        // queue
        if !queued.is_empty() {
            let r = Rect { x: queue_area.x + 1, width: queue_area.width.saturating_sub(1), ..queue_area };
            f.render_widget(Paragraph::new(queued), r);
        }

        // input
        let busy = self.session.is_busy();
        let (title, border) = if self.session.is_finishing() && self.session.can_cancel() {
            (" stopping… ".to_string(), Color::Red)
        } else if self.session.is_finishing() {
            (" finishing… (waiting for the backend to end the interrupted reply) ".to_string(), Color::Red)
        } else if self.session.is_compacting() {
            (" compacting… Ctrl+C to cancel · Enter queues ".to_string(), Color::Cyan)
        } else if busy {
            (" generating… Ctrl+C to interrupt · Enter queues ".to_string(), Color::Cyan)
        } else {
            (" ❯ ".to_string(), Color::Gray)
        };
        let mut block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(border))
            .title(Span::styled(title, Style::default().fg(border)));
        if let Some((msg, _, err)) = &self.flash {
            let st = if *err { Style::default().fg(Color::Red) } else { Style::default().fg(Color::Yellow) };
            block = block.title_bottom(Span::styled(format!(" {msg} "), st));
        } else if busy || !self.queue.is_empty() {
            let unqueue = if self.queue.is_empty() { "" } else { " · Ctrl+U unqueue last" };
            block = block
                .title_bottom(Span::styled(format!(" Enter queue{unqueue} · Shift/Alt+Enter newline · /help "), dim()));
        } else {
            block = block
                .title_bottom(Span::styled(" Enter send · Shift/Alt+Enter newline · Ctrl+T thinking · /help ", dim()));
        }
        let vis_rows = (input_h - 2) as usize;
        let first_row = (cur_row + 1).saturating_sub(vis_rows);
        let input_lines: Vec<Line> = if self.input.is_empty() {
            let hint = if busy {
                "Type a message to queue it… (sent after the reply)"
            } else {
                "Type a message… (/help for commands)"
            };
            vec![Line::from(Span::styled(hint, dim()))]
        } else {
            rows.iter().skip(first_row).take(vis_rows).map(|r| Line::from(r.clone())).collect()
        };
        f.render_widget(Paragraph::new(input_lines).block(block), input_area);
        let cx = input_area.x + 1 + cur_col as u16;
        let cy = input_area.y + 1 + (cur_row - first_row) as u16;
        if cx < input_area.right() && cy < input_area.bottom() {
            f.set_cursor_position((cx, cy));
        }

        // status bar
        f.render_widget(
            Paragraph::new(status).style(Style::default().bg(Color::DarkGray).fg(Color::White)),
            status_area,
        );
    }

    /// The queue area above the input box (empty when nothing is queued): a header, then one line per entry.
    pub fn queue_lines(&self, width: usize) -> Vec<Line<'static>> {
        let n = self.queue.len();
        if n == 0 {
            return vec![];
        }
        let (state, st) = if self.queue.paused {
            ("paused after an error · Enter resumes".to_string(), Style::default().fg(Color::Yellow))
        } else if let Some(left) = self.hold_left() {
            (format!("continues in {:.1}s · Ctrl+C clears", left.as_secs_f64()), Style::default().fg(Color::Yellow))
        } else if self.session.is_busy() {
            ("sent after the current reply".to_string(), dim())
        } else {
            ("sending…".to_string(), dim())
        };
        let mut out = vec![Line::from(vec![
            Span::styled(format!("⧗ queued ({n})"), Style::default().fg(Color::Gray).add_modifier(Modifier::BOLD)),
            Span::styled(" · ", dim()),
            Span::styled(state, st),
            Span::styled(" · Ctrl+U removes the last", dim()),
        ])];
        let shown = if n > MAX_QUEUE_ROWS { MAX_QUEUE_ROWS - 1 } else { n };
        for (i, t) in self.queue.iter().take(shown).enumerate() {
            let num = format!("  {}. ", i + 1);
            let w = width.saturating_sub(markdown::str_width(&num)).max(4);
            out.push(Line::from(vec![Span::styled(num, dim()), Span::styled(queue::preview(t, w), dim())]));
        }
        if n > shown {
            out.push(Line::from(Span::styled(format!("  … +{} more", n - shown), dim())));
        }
        out
    }

    /// Status bar items: (text, style). Order: state, model, effort, sampling, context | prefill, decode, reuse.
    fn status_items(&self) -> (Vec<(String, Style)>, Vec<(String, Style)>) {
        let s = &self.session;
        let plain = Style::default();
        let live = self.live();
        let (state, color) = match (s.runner_state(), &live) {
            (RunnerState::Failed, _) => ("● failed".to_string(), Color::LightRed),
            (_, Some(l)) if l.interrupted => (format!("{} finishing…", self.spinner()), Color::LightRed),
            (_, Some(l)) if l.compacting && l.phase != Phase::Queued => {
                (format!("{} compacting", self.spinner()), Color::LightCyan)
            }
            (RunnerState::Loading, _) => {
                (format!("{} loading {:.0}s", self.spinner(), s.load_started.elapsed().as_secs_f64()), Color::Yellow)
            }
            (_, Some(l)) => (
                match l.phase {
                    Phase::Queued => format!("{} queued", self.spinner()),
                    Phase::Prefill => format!("{} prefill", self.spinner()),
                    Phase::Thinking => format!("{} thinking", self.spinner()),
                    Phase::Answering => format!("{} generating", self.spinner()),
                },
                Color::LightCyan,
            ),
            (RunnerState::Ready, None) => ("● ready".to_string(), Color::LightGreen),
        };
        let used = match live {
            Some(l) => l.prompt_tokens + l.gen_tokens,
            None => s.context_used,
        };
        let mut first = vec![
            (state, Style::default().fg(color).add_modifier(Modifier::BOLD)),
            (s.cfg.model_id.clone(), plain),
            (format!("effort {}", s.cfg.effort), plain),
            (sampling_label(&s.cfg.params()), plain),
            (format!("ctx {}/{}", fmt_k(used), fmt_k(s.cfg.max_context)), plain),
        ];
        // the language mode of a model that offers both
        if let Some(m) = s.mode.as_ref().filter(|m| m.choice()) {
            first.insert(2, (m.active.to_string(), plain));
        }
        // the speculative decoding the server runs (DFlash2 / MTP / off)
        if let Some(sp) = s.speculate.as_deref().map(speculate_label) {
            first.insert(2, (sp, plain));
        }
        use micrinf_server::timing::{gen_field, prefill_field, LIVE_MIN_S};
        let (prefill, decode, reuse) = match (live, &s.last) {
            (Some(l), _) => {
                let t = &l.timing;
                let pf = if t.prefill_tok_s > 0.0 { prefill_field(t) } else { "Prefill …".to_string() };
                let dc = if t.decode_s >= LIVE_MIN_S { gen_field(t) } else { "Gen …".to_string() };
                let ru = match (l.reused, l.sent, &l.base) {
                    (Some(r), Some(se), Some(b)) => format!("reused {} ({b}) sent {}", fmt_k(r), fmt_k(se)),
                    _ => "reused –".to_string(),
                };
                (pf, dc, ru)
            }
            (None, Some(st)) => (
                prefill_field(&st.timing),
                gen_field(&st.timing),
                format!("reused {} ({}) sent {}", fmt_k(st.reused), st.base, fmt_k(st.sent)),
            ),
            (None, None) => ("Prefill –".to_string(), "Gen –".to_string(), "reused –".to_string()),
        };
        (first, vec![(prefill, plain), (decode, plain), (reuse, plain)])
    }

    /// The status bar: one line when it fits `width`, else two.
    pub fn status_lines(&self, width: usize) -> Vec<Line<'static>> {
        let (a, b) = self.status_items();
        let sep_style = Style::default().fg(Color::Gray);
        let to_line = |items: &[(String, Style)]| -> Line<'static> {
            let mut spans = vec![Span::raw(" ")];
            for (i, (t, st)) in items.iter().enumerate() {
                if i > 0 {
                    spans.push(Span::styled(" │ ", sep_style));
                }
                spans.push(Span::styled(t.clone(), *st));
            }
            Line::from(spans)
        };
        let all: Vec<(String, Style)> = a.iter().chain(b.iter()).cloned().collect();
        let one = to_line(&all);
        if one.width() <= width {
            vec![one]
        } else {
            vec![to_line(&a), to_line(&b)]
        }
    }
}

/// The status bar's name of a server's speculative decoding (`speculate` of its status).
pub fn speculate_label(s: &str) -> String {
    match s {
        "dflash2" => "DFlash2".into(),
        "mtp" => "MTP".into(),
        "off" => "speculative off".into(),
        other => other.to_string(),
    }
}

/// Lines for one message. `live` is set for the message being generated.
pub fn render_message(
    m: &ChatMessage,
    width: usize,
    thinking: ThinkingMode,
    live: Option<&LiveTurn>,
    spinner: &str,
    can_cancel: bool,
) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    match m.role {
        Role::User if m.compact => {
            out.push(Line::from(vec![
                Span::styled("❯ ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                Span::styled("/compact", Style::default().add_modifier(Modifier::BOLD)),
                Span::styled(" · summarizing the conversation", dim()),
            ]));
        }
        Role::Summary => {
            let st = Style::default().fg(Color::Cyan);
            let label = match m.compacted {
                Some((b, a)) => format!(" conversation compacted: {b} → {a} tokens · the summary is the new context "),
                None => " conversation compacted · the summary is the new context ".to_string(),
            };
            let w = unicode_width::UnicodeWidthStr::width(label.as_str());
            let side = width.saturating_sub(w + 2) / 2;
            out.push(Line::from(vec![
                Span::styled(format!(" {}", "─".repeat(side)), st),
                Span::styled(label, st.add_modifier(Modifier::BOLD)),
                Span::styled("─".repeat(side), st),
            ]));
        }
        Role::User => {
            let st = Style::default().add_modifier(Modifier::BOLD);
            let first: Vec<Seg> = vec![("❯ ".into(), Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))];
            let cont: Vec<Seg> = vec![("  ".into(), st)];
            let mut lines = markdown::render_plain(&m.text, width, &first, &cont, st);
            if !m.in_history {
                for l in &mut lines {
                    *l = l.clone().patch_style(Style::default().add_modifier(Modifier::DIM));
                }
            }
            out.extend(lines);
        }
        Role::Notice => {
            let st = Style::default().fg(Color::Gray);
            out.extend(markdown::render_plain(&m.text, width, &[("  ".into(), st)], &[("  ".into(), st)], st));
        }
        Role::Error => {
            let st = Style::default().fg(Color::LightRed);
            out.extend(markdown::render_plain(&m.text, width, &[("✗ ".into(), st)], &[("  ".into(), st)], st));
        }
        Role::Assistant => {
            out.push(Line::from(vec![
                Span::styled("● ", Style::default().fg(Color::Magenta)),
                Span::styled(
                    micrinf_server::brand::ASSISTANT,
                    Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD),
                ),
                Span::styled(if m.compact { " · summary" } else { "" }, dim()),
            ]));
            let thinking_now = live.map(|l| l.phase == Phase::Thinking && !l.interrupted).unwrap_or(false);
            if !m.reasoning.trim().is_empty() || thinking_now {
                let collapsed = match thinking {
                    ThinkingMode::Show => false,
                    ThinkingMode::Auto => !thinking_now,
                    ThinkingMode::Hide => true,
                };
                let hs = Style::default().fg(Color::DarkGray).add_modifier(Modifier::ITALIC);
                let header = if thinking_now {
                    vec![Span::styled(format!("{spinner} thinking…"), hs)]
                } else {
                    vec![
                        Span::styled(
                            format!(
                                "{} thinking ({})",
                                if collapsed { "▸" } else { "▾" },
                                thinking_summary(m.thinking_tokens, m.thinking_s)
                            ),
                            hs,
                        ),
                        Span::styled(" — Ctrl+T", dim()),
                    ]
                };
                let mut spans = vec![Span::raw("  ")];
                spans.extend(header);
                out.push(Line::from(spans));
                if !collapsed {
                    let p: Vec<Seg> = vec![("  │ ".into(), dim())];
                    out.extend(markdown::render_plain(m.reasoning.trim(), width, &p, &p, hs));
                }
            }
            for b in &m.blocks {
                match b {
                    MsgBlock::Text(t) => out.extend(markdown::render(t, width, 2, Style::default())),
                    MsgBlock::ToolCall { name, input } => out.extend(tool_call_lines(name, input, width)),
                    MsgBlock::IncompleteToolCall(raw) => {
                        let st = Style::default().fg(Color::Yellow);
                        out.push(Line::from(Span::styled("  ┌── incomplete tool call", st)));
                        let p: Vec<Seg> = vec![("  │ ".into(), st)];
                        out.extend(markdown::render_plain(raw.trim(), width, &p, &p, dim()));
                        out.push(Line::from(Span::styled("  └──", st)));
                    }
                }
            }
            let red = Style::default().fg(Color::LightRed);
            match live {
                Some(l) if l.interrupted => out.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(interrupted_line(l.interrupted_at), red),
                    Span::styled(if can_cancel { " — stopping…" } else { " — finishing in the background…" }, dim()),
                ])),
                // while it is generating nothing under the reply (the status bar has the live figures); the stats
                // line of the whole reply comes when it ends
                Some(_) => {}
                None => {
                    if m.interrupted {
                        out.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled(interrupted_line(m.interrupted_at), red),
                        ]));
                    }
                    if m.truncated {
                        out.push(Line::from(Span::styled(
                            "  … max tokens reached",
                            Style::default().fg(Color::Yellow),
                        )));
                    }
                    if let (Some(st), false) = (&m.stats, m.interrupted) {
                        out.extend(markdown::wrap(
                            &[(done_line(st), dim())],
                            width,
                            &[("  ".into(), dim())],
                            &[("    ".into(), dim())],
                        ));
                    }
                }
            }
        }
    }
    out
}

fn tool_call_lines(name: &str, input: &serde_json::Value, width: usize) -> Vec<Line<'static>> {
    let st = Style::default().fg(Color::Yellow);
    let mut out = vec![Line::from(vec![
        Span::styled("  ┌── tool call ", st),
        Span::styled(markdown::sanitize(name), st.add_modifier(Modifier::BOLD)),
        Span::styled("  (no tools in this chat; not executed)", dim()),
    ])];
    let p: Vec<Seg> = vec![("  │ ".into(), st)];
    let entries: Vec<(String, String)> = match input {
        serde_json::Value::Object(o) => o
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    match v {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    },
                )
            })
            .collect(),
        other => vec![("input".into(), other.to_string())],
    };
    for (k, v) in entries {
        let text = format!("{k}: {v}");
        out.extend(markdown::render_plain(&text, width, &p, &p, Style::default()));
    }
    out.push(Line::from(Span::styled("  └──", st)));
    out
}

/// Status bar sampling: `greedy` or `T 1`, plus the presence penalty when set (`T 0.7 pp 1.5`).
fn sampling_label(p: &micrinf_server::sampling::Params) -> String {
    let t = if p.temperature == 0.0 { "greedy".to_string() } else { format!("T {}", p.temperature) };
    if p.presence_penalty != 0.0 {
        format!("{t} pp {}", p.presence_penalty)
    } else {
        t
    }
}
