//! App settings (`~/.micrinf/app.json`, or `$MICRINF_APP_SETTINGS`): validation, the `serve` options they turn into,
//! and the memory estimate shown next to the context size.

mod memory;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[cfg(test)]
use memory::estimate_with;
pub use memory::*;

/// The server's defaults (micrinf-server `brand.rs` / `cli/serve.rs`).
pub const DEFAULT_CONTEXT: usize = 65536;
pub const MAX_CONTEXT_LIMIT: usize = 1 << 20;
/// Not 8080 (Zed takes a server on :8080 for llama.cpp).
pub const DEFAULT_PORT: u16 = 8484;
/// Bumped when a saved default changes meaning: 2 = the port default moved from 8080 to 8484.
pub const SETTINGS_VERSION: u32 = 2;
/// Requests the server the app starts serves at once (`serve --max-concurrency`, 1..=4): the app's chat, Claude Code
/// and Zed are answered side by side (each more slowly while several run).
pub const DEFAULT_CONCURRENCY: u16 = 4;
pub const MAX_CONCURRENCY: u16 = 4;
/// effort choices (sent as reasoning_effort none / low / medium / high / xhigh / max; max: no thinking budget)
pub const EFFORTS: &[&str] = &["off", "low", "medium", "high", "xhigh", "max"];
/// how the chat shows the model's thinking: expanded while it thinks (auto), always (show), or only its header (hide)
pub const THINKING_VIEWS: &[&str] = &["auto", "show", "hide"];
/// language modes (`serve --mode`; micrinf_models::LangMode): korean (vocabulary A, the default) or global (all
/// tokens; models with both output heads)
pub const LANG_MODES: &[&str] = &["korean", "global"];
/// Speculative decoding choices (`serve --speculate`): auto (the DFlash2 draft inside the model when it has one, else
/// MTP), mtp, off
pub const SPECULATE: &[&str] = &["auto", "mtp", "off"];
/// The app's display language (Settings, top right): "" = this Mac's preferred language, "ko" or "en"
pub const UI_LANGS: &[&str] = &["", "ko", "en"];
/// the app's appearance: "" follows the system, else always light or always dark
pub const THEMES: &[&str] = &["", "light", "dark"];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Sampling {
    /// "auto" (defaults by effort), "greedy" (temperature zero), or "manual"
    pub mode: String,
    pub force_greedy: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub presence_penalty: f64,
}

impl Sampling {
    fn forced(&self) -> bool {
        self.mode == "greedy" && self.force_greedy
    }
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            mode: "auto".into(),
            force_greedy: false,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Settings › Models folder: where the models are (downloads go there, the model table lists it); None = the
    /// default `<home>/models` (micrinf-models `models_dir`, which the CLI reads too). A model folder in it may be a
    /// symbolic link to the files elsewhere.
    pub models_dir: Option<String>,
    /// the model the server starts with (the model table's choice, a folder in `models_dir`; the CLI's remembered
    /// default model too)
    pub model_dir: Option<String>,
    pub max_context: usize,
    /// the context size of the other families, by their key (`Profile::key`; each has its own: a token of one takes far
    /// less memory than of another). A key this version does not know stays as it is.
    pub contexts: std::collections::BTreeMap<String, usize>,
    /// the effort of the first chat (afterwards a chat starts with `last_effort`)
    pub effort: String,
    /// the effort chosen last in the chat (empty: none yet); a new chat and the next start use it
    pub last_effort: String,
    /// thinking display ([`THINKING_VIEWS`]; the default hides the thinking text)
    pub thinking_view: String,
    /// the app's display language ([`UI_LANGS`]; empty: this Mac's preferred language)
    pub ui_lang: String,
    /// the app's appearance ([`THEMES`]; empty: the system's)
    pub theme: String,
    pub sampling: Sampling,
    pub max_tokens: u32,
    /// "int8" or "f16"
    pub kv_cache: String,
    /// [`LANG_MODES`]: the mode a server starts with when its model offers it (else korean). A file without it (no
    /// choice yet) gets this Mac's: korean for a Korean language or region, else global; the last choice is kept.
    pub lang_mode: String,
    /// [`SPECULATE`]: the speculative decoding a server starts with
    pub speculate: String,
    pub idle_unlock_minutes: u32,
    pub port: u16,
    /// empty = no key
    pub api_key: String,
    /// requests answered at once (1..=MAX_CONCURRENCY; files without it get the default)
    pub max_concurrency: u16,
    /// share of the routed experts to keep locked in memory, in percent (`serve --lock-experts`); None: by the Mac
    pub lock_experts: Option<u8>,
    /// on quit, for a server the app started: "ask", "keep" or "stop"
    pub on_quit: String,
    /// `micrinf start` in a terminal opens this app as a menu bar item only (read by the CLI too)
    pub menubar_with_cli: bool,
    /// Settings › Models › OCR models: documents can be converted (on), or the app leaves the OCR model alone (off: the
    /// files stay on disk, a running conversion finishes, nothing new starts). Set on its own (`ocr_enable`).
    pub ocr_enabled: bool,
    /// the quick panel's global shortcut ([`crate::quick::hotkey`]); empty: off
    pub quick_shortcut: String,
    /// the capture panel's global shortcut (capture an area, then ask about it); empty: off
    pub capture_shortcut: String,
    /// the quick panel's buttons
    pub quick_actions: Vec<crate::quick::Action>,
    /// the capture panel's buttons
    pub capture_actions: Vec<crate::quick::Action>,
    /// summarize the conversation before a message that would take it over [`crate::chat::COMPACT_AT`] of the context
    pub auto_compact: bool,
    /// contexts beyond memory with the KV on the SSD (`serve --kv-tier ssd`; experimental, off by default)
    pub kv_tier: bool,
    /// look for a newer release once a day (one request to api.github.com; the CLI reads it too)
    pub check_updates: bool,
    /// the release the user asked not to be reminded of
    pub update_dismissed: String,
    /// the version of the app that last looked at its Accessibility permission (see `selection::after_update`)
    pub accessibility_version: String,
    /// the version of the app that last looked at its Screen Recording permission (see `quick::permission`)
    pub screen_recording_version: String,
    /// a capture was taken once: only then is a stale Screen Recording entry forgotten after an update
    pub capture_used: bool,
    /// the folder of the last saved capture
    pub capture_dir: String,
    /// see SETTINGS_VERSION (files without it are older)
    pub settings_version: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            models_dir: None,
            model_dir: None,
            max_context: DEFAULT_CONTEXT,
            contexts: Default::default(),
            // thinking off is the recommended default (fastest); chats can switch per chat
            effort: "off".into(),
            last_effort: String::new(),
            thinking_view: "hide".into(),
            ui_lang: String::new(),
            theme: String::new(),
            sampling: Sampling::default(),
            max_tokens: 32768,
            kv_cache: "int8".into(),
            lang_mode: "korean".into(),
            speculate: "auto".into(),
            idle_unlock_minutes: 10,
            port: DEFAULT_PORT,
            api_key: String::new(),
            max_concurrency: DEFAULT_CONCURRENCY,
            lock_experts: None,
            on_quit: "ask".into(),
            menubar_with_cli: true,
            ocr_enabled: true,
            quick_shortcut: crate::quick::hotkey::DEFAULT.into(),
            capture_shortcut: crate::quick::hotkey::DEFAULT_CAPTURE.into(),
            quick_actions: crate::quick::default_actions(crate::quick::Kind::Selection),
            capture_actions: crate::quick::default_actions(crate::quick::Kind::Capture),
            auto_compact: true,
            kv_tier: false,
            check_updates: true,
            update_dismissed: String::new(),
            accessibility_version: String::new(),
            screen_recording_version: String::new(),
            capture_used: false,
            capture_dir: String::new(),
            settings_version: SETTINGS_VERSION,
        }
    }
}

/// `~/.micrinf/app.json` (`$MICRINF_HOME/app.json`, or `$MICRINF_APP_SETTINGS`); the CLI reads it too (the default
/// model, `menubar_with_cli`).
pub fn path() -> PathBuf {
    micrinf_models::settings_path()
}

/// Unreadable or partly invalid files fall back to the defaults field by field; a missing file gives the defaults
/// (with this Mac's language mode).
pub fn load() -> Settings {
    let mut s = load_raw();
    if !EFFORTS.contains(&s.effort.as_str()) {
        s.effort = "off".into();
    }
    s
}

impl Settings {
    /// The context size for the model in `model` (None: the settings' model).
    pub fn context(&self, model: Option<&Path>) -> usize {
        self.context_of(family(model.or(self.model_dir.as_deref().map(Path::new))))
    }

    /// The context size of a family: Qwen4's is `max_context`, another's its entry, else its default.
    pub(crate) fn context_of(&self, family: micrinf_models::Family) -> usize {
        let p = family.profile();
        if family == micrinf_models::Family::Qwen4 {
            self.max_context
        } else {
            self.contexts.get(p.key).copied().unwrap_or(p.default_context)
        }
    }

    fn context_arg(&self, f: micrinf_models::Family) -> usize {
        let p = f.profile();
        if f == micrinf_models::Family::Qwen4 {
            if self.max_context == p.default_context {
                0
            } else {
                self.max_context
            }
        } else {
            self.contexts.get(p.key).copied().unwrap_or(0)
        }
    }

    /// The setting that holds the context size of a family (`max_context`, or its entry in `contexts`).
    pub fn context_field(family: micrinf_models::Family) -> String {
        match family {
            micrinf_models::Family::Qwen4 => "max_context".into(),
            f => format!("contexts.{}", f.profile().key),
        }
    }

    /// Keeps `n` as the context size for the model in `model`.
    pub fn set_context(&mut self, model: Option<&Path>, n: usize) {
        let f = family(model.or(self.model_dir.as_deref().map(Path::new)));
        if f == micrinf_models::Family::Qwen4 {
            self.max_context = n;
        } else {
            self.contexts.insert(f.profile().key.into(), n);
        }
    }

    /// The effort a new chat starts with: the last one chosen, else the default.
    pub fn chat_effort(&self) -> &str {
        if self.last_effort.is_empty() {
            &self.effort
        } else {
            &self.last_effort
        }
    }
}

/// The family of the model in `model` (none: Qwen4, the default).
fn family(model: Option<&Path>) -> micrinf_models::Family {
    model.map_or(micrinf_models::Family::Qwen4, micrinf_models::family_of)
}

fn saved_json() -> Option<Value> {
    std::fs::read_to_string(path()).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok())
}

fn load_raw() -> Settings {
    from_json(&saved_json().unwrap_or_else(|| json!({})))
}

/// The port the settings file holds as a choice: `None` when there is no file or the file has no port. The Settings
/// page then shows the attached server's port.
pub fn explicit_port() -> Option<u16> {
    explicit_port_in(&saved_json()?)
}

fn explicit_port_in(v: &Value) -> Option<u16> {
    v.get("port")?.as_u64().and_then(|p| u16::try_from(p).ok())
}

/// The settings in a saved file, brought up to date (this Mac's language mode when the file has none).
fn from_json(v: &Value) -> Settings {
    from_json_with(v, micrinf_models::system_lang_mode().as_str())
}

/// [`from_json`] with `system_mode` as the language mode of a file without one. An older file names the model folder
/// only (`model_dir`): its parent becomes the models folder.
fn from_json_with(v: &Value, system_mode: &str) -> Settings {
    let mut s = parse_lenient(v);
    s.settings_version = SETTINGS_VERSION;
    // a server would refuse to start with a value out of range
    s.max_concurrency = s.max_concurrency.clamp(1, MAX_CONCURRENCY);
    for (key, n) in s.contexts.iter_mut() {
        if let Some(f) = micrinf_models::Family::from_key(key) {
            *n = (*n).clamp(4096, f.profile().max_context);
        }
    }
    s.lock_experts = s.lock_experts.map(|p| p.min(100));
    if !EFFORTS.contains(&s.last_effort.as_str()) {
        s.last_effort.clear();
    }
    if !THINKING_VIEWS.contains(&s.thinking_view.as_str()) {
        s.thinking_view = "hide".into();
    }
    if !UI_LANGS.contains(&s.ui_lang.as_str()) {
        s.ui_lang.clear();
    }
    if !THEMES.contains(&s.theme.as_str()) {
        s.theme.clear();
    }
    crate::quick::adopt_built_in(crate::quick::Kind::Selection, &mut s.quick_actions);
    crate::quick::adopt_built_in(crate::quick::Kind::Capture, &mut s.capture_actions);
    let chosen = v.get("lang_mode").and_then(|m| m.as_str()).filter(|m| LANG_MODES.contains(m));
    s.lang_mode = chosen.unwrap_or(system_mode).to_string();
    if !SPECULATE.contains(&s.speculate.as_str()) {
        s.speculate = "auto".into();
    }
    s.models_dir = s.models_dir.filter(|d| !d.trim().is_empty());
    s.model_dir = s.model_dir.filter(|d| !d.trim().is_empty());
    if v.get("models_dir").is_none() {
        if let Some(parent) = s.model_dir.as_deref().and_then(|d| Path::new(d).parent()) {
            s.models_dir = Some(parent.display().to_string());
        }
    }
    s
}

/// The models folder of these settings (the default when unset).
pub fn models_dir(s: &Settings) -> PathBuf {
    let v = json!({ "models_dir": s.models_dir });
    micrinf_models::models_dir_in(&v).unwrap_or_else(micrinf_models::default_models_dir)
}

/// The model to start from the models folder `models` when the one in `current` is not there: the folder of the same
/// name in it, else an installed model in it (the default first, as micrinf-models `choose_in`), else none (the
/// first-run choice offers a download into it). `current` itself when it is in `models`.
pub fn model_in(models: &Path, current: Option<&Path>) -> Option<PathBuf> {
    if let Some(c) = current.filter(|c| {
        c.parent() == Some(models)
            && c.is_dir()
            && !micrinf_models::retired(c)
            && (micrinf_models::known(c).is_none() || micrinf_models::is_complete(c))
    }) {
        return Some(c.to_path_buf());
    }
    let same = current.and_then(|c| c.file_name()).map(|n| models.join(n)).filter(|d| micrinf_models::is_complete(d));
    same.or_else(|| micrinf_models::choose_in(models, None).map(|(d, _)| d))
        .or_else(|| other_models(models).into_iter().next())
}

/// Complete model folders in `models` that are not named after a published model (e.g. a folder downloaded by hand
/// or a link to one), by name.
pub fn other_models(models: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(models) else { return vec![] };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| micrinf_models::known(p).is_none() && micrinf_models::is_complete(p))
        .collect();
    v.sort();
    v
}

fn parse_lenient(v: &Value) -> Settings {
    serde_json::from_value(v.clone()).unwrap_or_else(|_| {
        // keep the fields that parse
        let mut s = serde_json::to_value(Settings::default()).unwrap();
        if let (Some(o), Some(d)) = (v.as_object(), s.as_object_mut()) {
            for (k, val) in o {
                let mut probe = d.clone();
                probe.insert(k.clone(), val.clone());
                if serde_json::from_value::<Settings>(Value::Object(probe)).is_ok() {
                    d.insert(k.clone(), val.clone());
                }
            }
        }
        serde_json::from_value(s).unwrap_or_default()
    })
}

pub fn save(s: &Settings) -> std::io::Result<()> {
    let p = path();
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(s).unwrap_or_default())?;
    std::fs::rename(tmp, p)
}

pub fn update(f: impl FnOnce(&mut Settings)) {
    let mut s = load();
    f(&mut s);
    let _ = save(&s);
}

/// Field errors (`(field, message)`), empty when the settings are valid.
pub fn validate(s: &Settings) -> Vec<(String, String)> {
    let mut e: Vec<(String, String)> = vec![];
    let mut err = |f: &str, m: String| e.push((f.to_string(), m));
    if s.models_dir.as_deref().is_some_and(|d| !d.trim().is_empty()) && !models_dir(s).is_dir() {
        err("models_dir", format!("{} is not a folder", models_dir(s).display()));
    }
    if let Some(d) = s.model_dir.as_deref().filter(|d| !d.is_empty()) {
        if !Path::new(d).is_dir() {
            err("model_dir", format!("{d} is not a folder"));
        }
    }
    // the memory check is made when the size is chosen (live change or the next start), not here
    if !(4096..=MAX_CONTEXT_LIMIT).contains(&s.max_context) {
        err("max_context", format!("must be between 4096 and {MAX_CONTEXT_LIMIT} tokens"));
    }
    if !EFFORTS.contains(&s.effort.as_str()) {
        err("effort", "must be off, low, medium, high, xhigh or max".into());
    }
    if !THINKING_VIEWS.contains(&s.thinking_view.as_str()) {
        err("thinking_view", "must be auto, show or hide".into());
    }
    if !UI_LANGS.contains(&s.ui_lang.as_str()) {
        err("ui_lang", "must be ko or en".into());
    }
    if !THEMES.contains(&s.theme.as_str()) {
        err("theme", "must be light or dark".into());
    }
    let sm = &s.sampling;
    if !["auto", "greedy", "manual"].contains(&sm.mode.as_str()) {
        err("sampling.mode", "must be auto, greedy or manual".into());
    }
    if sm.mode == "manual" {
        if !(0.0..=2.0).contains(&sm.temperature) {
            err("sampling.temperature", "must be between 0 and 2".into());
        }
        if !(sm.top_p > 0.0 && sm.top_p <= 1.0) {
            err("sampling.top_p", "must be greater than 0 and at most 1".into());
        }
        if !(1..=1000).contains(&sm.top_k) {
            err("sampling.top_k", "must be between 1 and 1000".into());
        }
        if !(0.0..=2.0).contains(&sm.presence_penalty) {
            err("sampling.presence_penalty", "must be between 0 and 2".into());
        }
    }
    if s.max_tokens == 0 || s.max_tokens as usize >= s.max_context {
        err("max_tokens", "must be at least 1 and less than the context size".into());
    }
    if !["int8", "f16"].contains(&s.kv_cache.as_str()) {
        err("kv_cache", "must be int8 or f16".into());
    }
    if !LANG_MODES.contains(&s.lang_mode.as_str()) {
        err("lang_mode", "must be korean or global".into());
    }
    if !SPECULATE.contains(&s.speculate.as_str()) {
        err("speculate", "must be auto, mtp or off".into());
    }
    if s.port < 1024 {
        err("port", "must be between 1024 and 65535".into());
    }
    if !s.api_key.is_empty() && !s.api_key.chars().all(|c| c.is_ascii_graphic()) {
        err("api_key", "only printable ASCII without spaces".into());
    }
    if !(1..=MAX_CONCURRENCY).contains(&s.max_concurrency) {
        err("max_concurrency", format!("must be between 1 and {MAX_CONCURRENCY}"));
    }
    if !["ask", "keep", "stop"].contains(&s.on_quit.as_str()) {
        err("on_quit", "must be ask, keep or stop".into());
    }
    if !crate::quick::hotkey::valid(&s.quick_shortcut) {
        err("quick_shortcut", "must be a key with ⌘, ⌃ or ⌥, or a function key".into());
    }
    if !crate::quick::hotkey::valid(&s.capture_shortcut) {
        err("capture_shortcut", "must be a key with ⌘, ⌃ or ⌥, or a function key".into());
    } else if let Some(m) = crate::quick::hotkey::check_pair(&s.quick_shortcut, &s.capture_shortcut) {
        err("capture_shortcut", m.into());
    }
    if let Some(m) = crate::quick::check(crate::quick::Kind::Selection, &s.quick_actions) {
        err("quick_actions", m);
    }
    if let Some(m) = crate::quick::check(crate::quick::Kind::Capture, &s.capture_actions) {
        err("capture_actions", m);
    }
    e
}

/// Settings that only take effect when the server (re)starts (the context size also changes live, see
/// `daemon::set_context`).
pub const RESTART_FIELDS: &[&str] = &[
    "models_dir",
    "model_dir",
    "max_context",
    "kv_cache",
    "lang_mode",
    "speculate",
    "idle_unlock_minutes",
    "sampling.force_greedy",
    "port",
    "api_key",
    "max_concurrency",
    "kv_tier",
];

/// The speculative decoding a server for the model in `model` runs with (`dflash2`, `mtp` or `off`, as its status
/// reports it): auto is dflash2 when the model has a draft (`<model>/dflash2/`), else mtp.
pub fn effective_speculate(s: &Settings, model: Option<&Path>) -> &'static str {
    let mtp = family(model).profile().mtp;
    match s.speculate.as_str() {
        "off" => "off",
        "mtp" if mtp => "mtp",
        _ if model.and_then(micrinf_models::draft_in).is_some() => "dflash2",
        _ if mtp => "mtp",
        _ => "off",
    }
}

/// The mode a server for the model in `model` starts with: the setting when the model offers it, else korean (a model
/// with one output head). Without a model folder: the setting.
pub fn effective_mode(s: &Settings, model: Option<&Path>) -> &'static str {
    let want = micrinf_models::LangMode::parse(&s.lang_mode).unwrap_or_default();
    match model {
        Some(m) => micrinf_models::effective_mode(want, m).as_str(),
        None => want.as_str(),
    }
}

/// What a running server was started with, as far as the app knows.
#[derive(Clone, Debug, Default)]
pub struct Applied {
    pub model_dir: Option<String>,
    pub max_context: Option<usize>,
    pub kv_cache: Option<String>,
    /// korean / global (an older server: unknown)
    pub lang_mode: Option<String>,
    /// dflash2 / mtp / off (an older server: unknown)
    pub speculate: Option<String>,
    pub idle_unlock_minutes: Option<u32>,
    pub force_greedy: Option<bool>,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub max_concurrency: Option<u16>,
    pub kv_tier: Option<bool>,
}

impl Applied {
    /// The settings a server started now gets.
    pub fn from_settings(s: &Settings, model: &Path) -> Applied {
        Applied {
            model_dir: Some(model.display().to_string()),
            max_context: Some(s.context(Some(model))),
            kv_cache: Some(s.kv_cache.clone()),
            lang_mode: Some(effective_mode(s, Some(model)).to_string()),
            speculate: Some(effective_speculate(s, Some(model)).to_string()),
            idle_unlock_minutes: Some(s.idle_unlock_minutes),
            force_greedy: Some(s.sampling.forced()),
            port: Some(s.port),
            api_key: Some(s.api_key.clone()),
            max_concurrency: Some(s.max_concurrency),
            kv_tier: Some(s.kv_tier),
        }
    }

    /// Restart fields whose setting differs from the running server (unknown values never differ).
    pub fn differs(&self, s: &Settings) -> Vec<&'static str> {
        let mut d = vec![];
        let model = s.model_dir.clone().filter(|m| !m.is_empty());
        if let (Some(a), Some(b)) = (&self.model_dir, &model) {
            let canon = |p: &str| std::fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p));
            if canon(a) != canon(b) {
                d.push("model_dir");
            }
        }
        // (the server shrinks the default to what fits: no difference then)
        let dir = model.as_deref().or(self.model_dir.as_deref()).map(Path::new);
        let want = s.context(dir);
        let shrunk = |c: usize| {
            s.context_arg(family(dir)) == 0
                && c < want
                && !Files::for_settings(s, dir).fits(want, &s.kv_cache, working_set())
        };
        if self.max_context.is_some_and(|c| c != want && !shrunk(c)) {
            d.push("max_context");
        }
        if self.kv_cache.as_ref().is_some_and(|k| *k != s.kv_cache) {
            d.push("kv_cache");
        }
        // the mode the settings give the settings' model (else the running one)
        if self.lang_mode.as_ref().is_some_and(|m| m != effective_mode(s, dir)) {
            d.push("lang_mode");
        }
        if self.idle_unlock_minutes.is_some_and(|m| m != s.idle_unlock_minutes) {
            d.push("idle_unlock_minutes");
        }
        if self.speculate.as_ref().is_some_and(|m| m != effective_speculate(s, dir)) {
            d.push("speculate");
        }
        if self.force_greedy.is_some_and(|v| v != s.sampling.forced()) {
            d.push("sampling.force_greedy");
        }
        if self.port.is_some_and(|p| p != s.port) {
            d.push("port");
        }
        if self.api_key.as_ref().is_some_and(|k| *k != s.api_key) {
            d.push("api_key");
        }
        if self.max_concurrency.is_some_and(|c| c != s.max_concurrency) {
            d.push("max_concurrency");
        }
        if self.kv_tier.is_some_and(|t| t != s.kv_tier) {
            d.push("kv_tier");
        }
        d
    }
}

/// `serve` options for the settings and the model in `model`. MTP is always on from the app (the server's `--mtp 0`
/// is left to experts); never `--skip-checks`. `--mode global` when the model offers it (korean is the default).
pub fn serve_args(s: &Settings, model: &Path) -> Vec<String> {
    let mut a = vec![];
    let mut push = |o: &str, v: String| {
        a.push(o.to_string());
        a.push(v);
    };
    // (0: the default, which the server shrinks to what fits; a size somebody chose is taken as it is)
    let f = family(Some(model));
    let context = s.context_arg(f);
    push("--max-context", context.to_string());
    push("--kv-cache", s.kv_cache.clone());
    if effective_mode(s, Some(model)) == "global" {
        push("--mode", "global".into());
    }
    if s.idle_unlock_minutes != 10 {
        push("--idle-unlock-minutes", s.idle_unlock_minutes.to_string());
    }
    if s.speculate != "auto" && (s.speculate != "mtp" || f.profile().mtp) {
        push("--speculate", s.speculate.clone());
    }
    if s.sampling.forced() {
        push("--temperature", "0".into());
    }
    push("--port", s.port.to_string());
    if !s.api_key.is_empty() {
        push("--api-key", s.api_key.clone());
    }
    push("--max-concurrency", s.max_concurrency.to_string());
    if let Some(share) = s.lock_experts {
        push("--lock-experts", share.to_string());
    }
    if s.kv_tier {
        push("--kv-tier", "ssd".into());
    }
    if s.sampling.forced() {
        a.push("--force-sampling".into());
    }
    a
}

/// The request fields the settings add to every chat request.
pub fn request_fields(s: &Settings) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("max_tokens".into(), json!(s.max_tokens));
    if s.sampling.mode == "greedy" {
        m.insert("temperature".into(), json!(0.0));
    } else if s.sampling.mode == "manual" {
        let sm = &s.sampling;
        m.insert("temperature".into(), json!(sm.temperature));
        m.insert("top_p".into(), json!(sm.top_p));
        m.insert("top_k".into(), json!(sm.top_k));
        m.insert("presence_penalty".into(), json!(sm.presence_penalty));
    }
    m
}
