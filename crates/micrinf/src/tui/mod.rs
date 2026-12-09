//! Terminal chat UI (ratatui + crossterm) on top of `crate::chat::session`.
pub mod app;
pub mod input;
pub mod markdown;

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, supports_keyboard_enhancement, Clear, ClearType, EnterAlternateScreen,
    LeaveAlternateScreen,
};
use ratatui::Terminal;

pub use app::App;

/// Log sink for `tracing` while the TUI owns the terminal: keeps the last lines in memory (shown on the loading
/// screen) and optionally appends everything to a file.
#[derive(Clone, Default)]
pub struct LogBuffer {
    lines: Arc<Mutex<VecDeque<String>>>,
    file: Option<Arc<Mutex<std::fs::File>>>,
}

impl LogBuffer {
    pub fn new(file: Option<std::fs::File>) -> Self {
        Self { lines: Default::default(), file: file.map(|f| Arc::new(Mutex::new(f))) }
    }

    pub fn tail(&self, n: usize) -> Vec<String> {
        let l = self.lines.lock().unwrap();
        l.iter().skip(l.len().saturating_sub(n)).cloned().collect()
    }

    fn push(&self, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        let mut l = self.lines.lock().unwrap();
        for line in text.lines().filter(|x| !x.trim().is_empty()) {
            l.push_back(line.to_string());
            while l.len() > 200 {
                l.pop_front();
            }
        }
        if let Some(f) = &self.file {
            let _ = f.lock().unwrap().write_all(bytes);
        }
    }
}

pub struct LogWriter {
    sink: LogBuffer,
    buf: Vec<u8>,
}

impl Write for LogWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for LogWriter {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            self.sink.push(&self.buf);
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogBuffer {
    type Writer = LogWriter;
    fn make_writer(&'a self) -> LogWriter {
        LogWriter { sink: self.clone(), buf: Vec::new() }
    }
}

pub struct TuiOptions {
    /// capture the mouse for wheel scrolling (disables the terminal's own text selection)
    pub mouse: bool,
}

struct TermGuard {
    kitty: bool,
    mouse: bool,
}

fn restore_terminal(kitty: bool, mouse: bool) {
    let mut out = std::io::stdout();
    if kitty {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
    if mouse {
        let _ = execute!(out, DisableMouseCapture);
    }
    let _ = execute!(out, DisableBracketedPaste, LeaveAlternateScreen, ratatui::crossterm::cursor::Show);
    let _ = disable_raw_mode();
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        restore_terminal(self.kitty, self.mouse);
    }
}

/// Clear the screen and start with an empty back buffer, so the next draw repaints everything. (Unlike
/// `Terminal::clear`, this does not query the cursor position, which some terminals / ptys never answer.)
fn fresh_terminal() -> anyhow::Result<Terminal<CrosstermBackend<std::io::Stdout>>> {
    let mut out = std::io::stdout();
    execute!(out, Clear(ClearType::All))?;
    Ok(Terminal::new(CrosstermBackend::new(out))?)
}

/// Run the UI until the user quits. The terminal is restored on return and on panic.
pub fn run(app: &mut App, opts: &TuiOptions) -> anyhow::Result<()> {
    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)?;
    // Shift+Enter is only distinguishable from Enter with the kitty keyboard protocol (kitty, WezTerm, Ghostty,
    // iTerm2 with CSI u, ...). Only the "disambiguate" level is requested: plain text, including IME-composed
    // Hangul, still arrives as ordinary text.
    let kitty = matches!(supports_keyboard_enhancement(), Ok(true));
    if kitty {
        execute!(stdout, PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
    }
    if opts.mouse {
        execute!(stdout, EnableMouseCapture)?;
    }
    let _guard = TermGuard { kitty, mouse: opts.mouse };
    let prev_hook = std::panic::take_hook();
    let (k2, m2) = (kitty, opts.mouse);
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal(k2, m2);
        prev_hook(info);
    }));

    let mut terminal = fresh_terminal()?;
    let mut last_draw = Instant::now() - Duration::from_secs(1);
    loop {
        app.tick();
        let frame_gap = Duration::from_millis(if app.session.is_busy() { 33 } else { 100 });
        if app.clear_screen {
            terminal = fresh_terminal()?;
            app.clear_screen = false;
            app.dirty = true;
        }
        // at most ~40 frames/s (streaming marks the app dirty on every token)
        if app.dirty && last_draw.elapsed() >= Duration::from_millis(25) {
            terminal.draw(|f| app.draw(f))?;
            app.dirty = false;
            last_draw = Instant::now();
        }
        if app.quit {
            break;
        }
        let timeout = if app.dirty { Duration::from_millis(10) } else { frame_gap };
        if event::poll(timeout)? {
            loop {
                let ev = event::read()?;
                app.handle_event(ev);
                if app.quit || !event::poll(Duration::ZERO)? {
                    break;
                }
            }
        }
    }
    drop(terminal);
    let _ = std::panic::take_hook();
    Ok(())
}
