//! Slash commands of the TUI.
use std::path::PathBuf;

use micrinf_models::LangMode;

use super::prefs::{self, ThinkingMode};
use super::session::{Session, EFFORTS};

#[derive(Debug, Clone, PartialEq)]
pub enum SystemArg {
    Show,
    Clear,
    Set(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Reset,
    /// None = show the current effort
    Effort(Option<String>),
    /// thinking display; None = show the current one
    Thinking(Option<ThinkingMode>),
    /// language mode (korean / global); None = show the current one
    Mode(Option<LangMode>),
    System(SystemArg),
    /// None = show the current sampling
    /// None: show; Some(None): back to the effort's default; Some(Some(t)): set
    Temp(Option<Option<f32>>),
    /// presence penalty, same arguments as Temp
    Penalty(Option<Option<f32>>),
    Save(PathBuf),
    /// summarize the conversation and continue from the summary (optional extra instructions)
    Compact(Option<String>),
    Stats,
    Help,
    Quit,
}

pub const HELP: &str = "\
Commands:
  /reset                    new conversation (settings are kept)
  /effort off|low|medium|high|xhigh|max  reasoning effort for the next turns (no argument: show the choices and their
                            thinking budgets; max: no budget). Remembered for the next chat
  /thinking auto|show|hide  thinking blocks: expanded while thinking, always, or only their header (no argument:
                            show). Remembered for the next chat; Ctrl+T expands every block meanwhile
  /mode korean|global       language mode of a model with two output heads: korean (vocabulary tuned for Korean,
                            English and code, slightly faster) or global (all languages, ~3-5 % slower). Switching
                            reloads the model with only that head (the conversation is kept); no argument: show.
                            Remembered for the next chat
  /system <text>            set the system prompt (/system: show, /system -: clear)
  /temp <f>|auto            sampling temperature, 0 = greedy; auto = the effort's default (no argument: show)
  /penalty <f>|auto         presence penalty 0..2; auto = the effort's default (0)
  /save <file.md>           export the conversation as Markdown
  /compact [instructions]   summarize the conversation and continue from the summary (frees context;
                            also automatic when a prompt reaches --compact-at of the context)
  /stats                    token / speed statistics
  /help                     this help
  /quit                     exit (also /exit)
Start a message with // to send a text that begins with /.
While a reply is being generated, new messages and commands are queued and run in order after it, each message
as a new turn that sees the earlier answers. /quit exits at once and drops the queue.
Changing the effort or the system prompt changes the start of the prompt, so the next turn is prefilled in full.";

pub const KEYS: &str = "\
Keys:
  Enter                     send; while a reply is generated: add to the queue (sent after it, in order)
  Shift+Enter, Alt+Enter, Ctrl+J, or \\ before Enter   newline
  Ctrl+C                    stop the reply (the queue continues after 1 s; Ctrl+C again within 1 s clears
                            the queue); when idle: clear the input, then the queue; press twice to quit
  Ctrl+U on an empty input  remove the last queued entry
  Enter on an empty input   resume the queue after an error paused it
  Ctrl+D                    quit (empty input)
  Ctrl+T                    expand / collapse thinking blocks
  PgUp / PgDn, Shift+↑/↓    scroll the conversation (↑/↓ at the first / last input line too)
  Esc / Ctrl+End            jump to the bottom (follow the stream)
  Ctrl+P / Ctrl+N           previous / next sent message
  Ctrl+A / Ctrl+E, Home/End line start / end;  Ctrl+U / Ctrl+K delete to line start / end;  Ctrl+W delete word
  Ctrl+L                    redraw";

impl Command {
    /// Runs at once even while a reply is being generated (everything else is queued behind it).
    pub fn runs_at_once(&self) -> bool {
        matches!(self, Command::Quit | Command::Help)
    }
}

/// Parse a line of input. `None` if it is not a command (a message; `//x` is the message `/x`).
pub fn parse(input: &str) -> Option<Result<Command, String>> {
    let s = input.trim();
    if !s.starts_with('/') || s.starts_with("//") {
        return None;
    }
    let (name, arg) = match s[1..].split_once(char::is_whitespace) {
        Some((n, a)) => (n, a.trim()),
        None => (&s[1..], ""),
    };
    let r = match name.to_ascii_lowercase().as_str() {
        "reset" | "new" | "clear" => Ok(Command::Reset),
        "effort" => {
            if arg.is_empty() {
                Ok(Command::Effort(None))
            } else {
                let e = arg.to_ascii_lowercase();
                let e = match e.as_str() {
                    "none" | "0" => "off".to_string(),
                    _ => e,
                };
                if EFFORTS.contains(&e.as_str()) {
                    Ok(Command::Effort(Some(e)))
                } else {
                    Err(format!("/effort: expected one of {}, got {arg:?}", EFFORTS.join(", ")))
                }
            }
        }
        "mode" | "lang" | "language" => match arg {
            "" => Ok(Command::Mode(None)),
            _ => match arg.to_ascii_lowercase().as_str() {
                "korean" | "ko" => Ok(Command::Mode(Some(LangMode::Korean))),
                "global" | "all" => Ok(Command::Mode(Some(LangMode::Global))),
                _ => Err(format!("/mode: expected korean or global, got {arg:?}")),
            },
        },
        "thinking" | "think" => match arg {
            "" => Ok(Command::Thinking(None)),
            _ => ThinkingMode::parse(arg)
                .map(|m| Command::Thinking(Some(m)))
                .ok_or_else(|| format!("/thinking: expected auto, show or hide, got {arg:?}")),
        },
        "system" => Ok(Command::System(match arg {
            "" => SystemArg::Show,
            "-" => SystemArg::Clear,
            text => SystemArg::Set(text.to_string()),
        })),
        "temp" | "temperature" => match arg {
            "" => Ok(Command::Temp(None)),
            "auto" | "default" => Ok(Command::Temp(Some(None))),
            _ => match arg.parse::<f32>() {
                Ok(t) if t.is_finite() && t >= 0.0 => Ok(Command::Temp(Some(Some(t)))),
                _ => Err(format!("/temp: expected a number >= 0 (0 = greedy) or auto, got {arg:?}")),
            },
        },
        "penalty" | "presence" | "presence_penalty" => match arg {
            "" => Ok(Command::Penalty(None)),
            "auto" | "default" => Ok(Command::Penalty(Some(None))),
            _ => match arg
                .parse::<f32>()
                .map_err(|e| e.to_string())
                .and_then(micrinf_server::text::sampling::check_presence_penalty)
            {
                Ok(p) => Ok(Command::Penalty(Some(Some(p)))),
                Err(_) => Err(format!("/penalty: expected a number in 0..2 or auto, got {arg:?}")),
            },
        },
        "save" | "export" => {
            if arg.is_empty() {
                Err("/save: expected a file name, e.g. /save chat.md".into())
            } else {
                Ok(Command::Save(PathBuf::from(expand_home(arg))))
            }
        }
        "compact" => Ok(Command::Compact((!arg.is_empty()).then(|| arg.to_string()))),
        "stats" => Ok(Command::Stats),
        "help" | "?" | "keys" => Ok(Command::Help),
        "quit" | "exit" | "q" => Ok(Command::Quit),
        other => Err(format!("unknown command /{other} (see /help; start with // to send a message beginning with /)")),
    };
    Some(r)
}

fn expand_home(p: &str) -> String {
    match (p.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => p.to_string(),
    }
}

/// The message text for a non-command input (`//x` -> `/x`).
pub fn message_text(input: &str) -> &str {
    let t = input.trim_start();
    if t.starts_with("//") {
        &t[1..]
    } else {
        input
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// show this text as a notice
    Notice(String),
    Error(String),
    /// conversation was reset (UI clears its caches / scroll)
    Reset,
    /// a model turn started (e.g. /compact): the frontend streams it like a reply
    TurnStarted,
    /// `/thinking`: show (None) or set the thinking display (the frontend owns it)
    Thinking(Option<ThinkingMode>),
    /// `/mode`: switch to this language mode (checked: the model offers it, it is not the active one). The frontend
    /// says so, then calls [`Session::switch_mode`] (it blocks while a server restarts)
    SwitchMode(LangMode),
    Quit,
}

/// Apply a command to the session. `extra_help` is appended to /help (the TUI adds key bindings).
pub fn execute(session: &mut Session, cmd: Command, extra_help: Option<&str>) -> Outcome {
    match cmd {
        Command::Reset => match session.reset() {
            Ok(()) => Outcome::Reset,
            Err(e) => Outcome::Error(e),
        },
        Command::Effort(None) => Outcome::Notice(effort_choices(session)),
        Command::Effort(Some(e)) => match session.set_effort(&e) {
            Ok(()) => {
                if let Some(p) = &session.prefs {
                    prefs::update(p, |x| x.effort = Some(e.clone()));
                }
                Outcome::Notice(format!(
                    "effort set to {} (applies from the next turn) · {}",
                    session.cfg.think_budgets.label(&e),
                    session.cfg.sampling_text()
                ))
            }
            Err(e) => Outcome::Error(e),
        },
        Command::Thinking(m) => {
            if let (Some(m), Some(p)) = (m, &session.prefs) {
                prefs::update(p, |x| x.thinking = Some(m));
            }
            Outcome::Thinking(m)
        }
        Command::Mode(None) => Outcome::Notice(mode_text(session)),
        Command::Mode(Some(m)) => {
            let Some(cur) = &session.mode else {
                return Outcome::Error("/mode: this engine has one vocabulary (korean only)".into());
            };
            if !cur.modes.contains(&m) {
                return Outcome::Error(format!(
                    "/mode {m}: not available for this model. It has only the korean vocabulary (one output head); \
                     the global mode needs a model with both heads"
                ));
            }
            if cur.active == m {
                if let Some(p) = &session.prefs {
                    prefs::update(p, |x| x.mode = Some(m));
                }
                return Outcome::Notice(format!("mode: already {m}"));
            }
            if session.reload.is_none() {
                return Outcome::Error(format!(
                    "/mode {m}: this chat cannot restart the server it is attached to (started elsewhere): restart \
                     it with --mode {m}"
                ));
            }
            Outcome::SwitchMode(m)
        }
        Command::System(SystemArg::Show) => Outcome::Notice(match session.cfg.system.as_deref() {
            Some(s) if !s.is_empty() => format!("system prompt:\n{s}"),
            _ => "no system prompt (set one with /system <text>)".into(),
        }),
        Command::System(SystemArg::Clear) => {
            session.cfg.system = None;
            Outcome::Notice("system prompt cleared".into())
        }
        Command::System(SystemArg::Set(t)) => {
            session.cfg.system = Some(t);
            Outcome::Notice("system prompt set (applies from the next turn)".into())
        }
        Command::Temp(None) | Command::Penalty(None) => Outcome::Notice(session.cfg.sampling_text()),
        Command::Temp(Some(t)) => {
            session.cfg.sampling.temperature = t;
            Outcome::Notice(match t {
                Some(0.0) => "temperature 0 (greedy)".into(),
                Some(t) => format!("temperature {t}"),
                None => format!("temperature follows the effort · {}", session.cfg.sampling_text()),
            })
        }
        Command::Penalty(Some(p)) => {
            session.cfg.sampling.presence_penalty = p;
            Outcome::Notice(match p {
                Some(p) => format!("presence penalty {p}"),
                None => format!("presence penalty follows the effort · {}", session.cfg.sampling_text()),
            })
        }
        Command::Save(path) => match std::fs::write(&path, session.to_markdown()) {
            Ok(()) => Outcome::Notice(format!("saved the conversation to {}", path.display())),
            Err(e) => Outcome::Error(format!("/save {}: {e}", path.display())),
        },
        Command::Compact(instr) => match session.compact(instr.as_deref()) {
            Ok(()) => Outcome::TurnStarted,
            Err(e) => Outcome::Error(format!("/compact: {e}")),
        },
        Command::Stats => Outcome::Notice(session.stats_text()),
        Command::Help => Outcome::Notice(match extra_help {
            Some(k) => format!("{HELP}\n\n{k}"),
            None => HELP.to_string(),
        }),
        Command::Quit => Outcome::Quit,
    }
}

/// `/effort`: `effort: high (16K) · choices: off, low (2K), medium (8K), high (16K), xhigh (32K), max (∞)` (the running
/// model's choices; thinking budgets in
/// tokens, K = 1024; max: no budget).
pub fn effort_choices(session: &Session) -> String {
    let b = &session.cfg.think_budgets;
    let dialect = session.dialect();
    let choices: Vec<String> = dialect.efforts().iter().map(|e| b.label(e)).collect();
    format!("effort: {} · choices: {}", b.label(dialect.effort(&session.cfg.effort)), choices.join(", "))
}

/// `/mode` without an argument: `mode: korean (vocabulary tuned for Korean, English and code, slightly faster) ·
/// choices: korean, global (all languages, ~3-5 % slower)`.
pub fn mode_text(session: &Session) -> String {
    let Some(m) = &session.mode else { return "mode: korean (this engine has one vocabulary)".into() };
    let mut s = format!("mode: {} ({})", m.active, m.active.about().0);
    if m.choice() {
        let other: Vec<String> =
            m.modes.iter().filter(|x| **x != m.active).map(|x| format!("{x} ({})", x.about().0)).collect();
        s += &format!(" · also: {} (/mode <name> reloads the model with that head)", other.join(", "));
    } else {
        s += " · global (all languages) is not available for this model: it has one output head";
    }
    s
}

/// `/thinking` without an argument.
pub fn thinking_text(m: ThinkingMode) -> String {
    let all: Vec<&str> = ThinkingMode::ALL.iter().map(|m| m.as_str()).collect();
    format!("thinking: {} · choices: {} (Ctrl+T expands every block meanwhile)", m.as_str(), all.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_commands() {
        assert_eq!(parse("hello"), None);
        assert_eq!(parse("//etc/hosts is odd"), None);
        assert_eq!(message_text("//etc/hosts is odd"), "/etc/hosts is odd");
        assert_eq!(message_text("plain"), "plain");
        assert_eq!(parse("/reset"), Some(Ok(Command::Reset)));
        assert_eq!(parse("  /RESET  "), Some(Ok(Command::Reset)));
        assert_eq!(parse("/effort"), Some(Ok(Command::Effort(None))));
        assert_eq!(parse("/effort XHIGH"), Some(Ok(Command::Effort(Some("xhigh".into())))));
        assert_eq!(parse("/effort medium"), Some(Ok(Command::Effort(Some("medium".into())))));
        assert_eq!(parse("/effort max"), Some(Ok(Command::Effort(Some("max".into())))));
        assert_eq!(parse("/thinking"), Some(Ok(Command::Thinking(None))));
        assert_eq!(parse("/thinking Show"), Some(Ok(Command::Thinking(Some(ThinkingMode::Show)))));
        assert!(matches!(parse("/thinking maybe"), Some(Err(_))));
        assert_eq!(parse("/mode"), Some(Ok(Command::Mode(None))));
        assert_eq!(parse("/mode Global"), Some(Ok(Command::Mode(Some(LangMode::Global)))));
        assert_eq!(parse("/mode korean"), Some(Ok(Command::Mode(Some(LangMode::Korean)))));
        assert!(matches!(parse("/mode english"), Some(Err(e)) if e.contains("korean or global")));
        assert_eq!(parse("/effort off"), Some(Ok(Command::Effort(Some("off".into())))));
        assert!(matches!(parse("/effort medium-ish"), Some(Err(_))));
        assert_eq!(parse("/system"), Some(Ok(Command::System(SystemArg::Show))));
        assert_eq!(parse("/system -"), Some(Ok(Command::System(SystemArg::Clear))));
        assert_eq!(
            parse("/system You are terse.\nAnswer in Korean."),
            Some(Ok(Command::System(SystemArg::Set("You are terse.\nAnswer in Korean.".into()))))
        );
        assert_eq!(parse("/temp 0"), Some(Ok(Command::Temp(Some(Some(0.0))))));
        assert_eq!(parse("/temp 0.7"), Some(Ok(Command::Temp(Some(Some(0.7))))));
        assert_eq!(parse("/temp"), Some(Ok(Command::Temp(None))));
        assert_eq!(parse("/temp auto"), Some(Ok(Command::Temp(Some(None)))));
        assert_eq!(parse("/penalty 1.5"), Some(Ok(Command::Penalty(Some(Some(1.5))))));
        assert_eq!(parse("/penalty auto"), Some(Ok(Command::Penalty(Some(None)))));
        assert!(matches!(parse("/penalty 3"), Some(Err(_))));
        assert!(matches!(parse("/penalty -1"), Some(Err(_))));
        assert!(matches!(parse("/temp -1"), Some(Err(_))));
        assert!(matches!(parse("/temp hot"), Some(Err(_))));
        assert_eq!(parse("/save out.md"), Some(Ok(Command::Save("out.md".into()))));
        assert!(matches!(parse("/save"), Some(Err(_))));
        assert_eq!(parse("/stats"), Some(Ok(Command::Stats)));
        assert_eq!(parse("/compact"), Some(Ok(Command::Compact(None))));
        assert_eq!(parse("/compact keep the code"), Some(Ok(Command::Compact(Some("keep the code".into())))));
        assert_eq!(parse("/help"), Some(Ok(Command::Help)));
        assert_eq!(parse("/quit"), Some(Ok(Command::Quit)));
        assert_eq!(parse("/exit"), Some(Ok(Command::Quit)));
        assert!(matches!(parse("/frobnicate"), Some(Err(e)) if e.contains("unknown command")));
    }
}
