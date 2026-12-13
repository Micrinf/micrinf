//! Choices the chat remembers between runs (`<state dir>/chat-prefs.json`): the last effort (`/effort`), the
//! thinking display (`/thinking`) and the language mode (`/mode`). An explicit `--effort` / `--show-thinking` /
//! `--mode` wins for that run without being saved.
use std::path::{Path, PathBuf};

use micrinf_models::LangMode;
use serde_json::{json, Value};

/// How thinking blocks are shown (the TUI; Ctrl+T expands every block meanwhile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingMode {
    /// expanded while the model reasons, collapsed once the answer starts
    Auto,
    /// always expanded
    Show,
    /// only the one-line header
    #[default]
    Hide,
}

impl ThinkingMode {
    pub const ALL: [ThinkingMode; 3] = [ThinkingMode::Auto, ThinkingMode::Show, ThinkingMode::Hide];

    pub fn parse(s: &str) -> Option<ThinkingMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(ThinkingMode::Auto),
            "show" | "on" => Some(ThinkingMode::Show),
            "hide" | "off" => Some(ThinkingMode::Hide),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ThinkingMode::Auto => "auto",
            ThinkingMode::Show => "show",
            ThinkingMode::Hide => "hide",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Prefs {
    pub effort: Option<String>,
    pub thinking: Option<ThinkingMode>,
    /// korean / global (models with two output heads)
    pub mode: Option<LangMode>,
}

pub fn path(state_dir: &Path) -> PathBuf {
    state_dir.join("chat-prefs.json")
}

/// The saved choices (none when the file is missing or unreadable; unknown values are dropped).
pub fn load(path: &Path) -> Prefs {
    let v: Value = std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    Prefs {
        effort: v
            .get("effort")
            .and_then(|e| e.as_str())
            .filter(|e| super::session::EFFORTS.contains(e))
            .map(str::to_string),
        thinking: v.get("thinking").and_then(|t| t.as_str()).and_then(ThinkingMode::parse),
        // only the names (not the lm head names a / full)
        mode: v
            .get("mode")
            .and_then(|m| m.as_str())
            .filter(|m| LangMode::ALL.iter().any(|x| x.as_str() == *m))
            .and_then(LangMode::parse),
    }
}

/// Saves `p` (the values set; best effort: a chat does not fail because of it).
pub fn save(path: &Path, p: &Prefs) {
    let mut v = json!({});
    if let Some(e) = &p.effort {
        v["effort"] = json!(e);
    }
    if let Some(t) = p.thinking {
        v["thinking"] = json!(t.as_str());
    }
    if let Some(m) = p.mode {
        v["mode"] = json!(m.as_str());
    }
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, format!("{v:#}\n")).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Updates one saved choice.
pub fn update(path: &Path, f: impl FnOnce(&mut Prefs)) {
    let mut p = load(path);
    f(&mut p);
    save(path, &p);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("micrinf-prefs-test-{}", std::process::id()));
        let p = path(&dir);
        assert_eq!(load(&p), Prefs::default());
        update(&p, |x| x.effort = Some("max".into()));
        update(&p, |x| x.thinking = Some(ThinkingMode::Show));
        assert_eq!(load(&p), Prefs { effort: Some("max".into()), thinking: Some(ThinkingMode::Show), mode: None });
        update(&p, |x| x.mode = Some(LangMode::Global));
        assert_eq!(load(&p).mode, Some(LangMode::Global));
        assert_eq!(load(&p).effort.as_deref(), Some("max"), "the other choices stay");
        assert!(std::fs::read_to_string(&p).unwrap().contains(r#""mode": "global""#));
        update(&p, |x| x.mode = Some(LangMode::Korean));
        assert_eq!(load(&p).mode, Some(LangMode::Korean));
        std::fs::write(&p, r#"{"effort": "huge", "thinking": "x", "mode": "full"}"#).unwrap();
        assert_eq!(load(&p), Prefs::default());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(ThinkingMode::default(), ThinkingMode::Hide);
        assert_eq!(ThinkingMode::parse("SHOW"), Some(ThinkingMode::Show));
    }
}
