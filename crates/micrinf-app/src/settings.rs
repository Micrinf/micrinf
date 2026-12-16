//! App settings (`~/.micrinf/app.json`, or `$MICRINF_APP_SETTINGS`): validation, the `serve` options they turn into,
//! and the memory estimate shown next to the context size.
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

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
/// effort choices (sent as reasoning_effort none / low / high / xhigh / max; max: no thinking budget)
pub const EFFORTS: &[&str] = &["off", "low", "high", "xhigh", "max"];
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
    /// the effort of the first chat (afterwards a chat starts with `last_effort`)
    pub effort: String,
    /// the effort chosen last in the chat (empty: none yet); a new chat and the next start use it
    pub last_effort: String,
    /// thinking display ([`THINKING_VIEWS`]; the default hides the thinking text)
    pub thinking_view: String,
    /// the app's display language ([`UI_LANGS`]; empty: this Mac's preferred language)
    pub ui_lang: String,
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
    /// on quit, for a server the app started: "ask", "keep" or "stop"
    pub on_quit: String,
    /// `micrinf start` in a terminal opens this app as a menu bar item only (read by the CLI too)
    pub menubar_with_cli: bool,
    /// the quick panel's global shortcut ([`crate::hotkey`]); empty: off
    pub quick_shortcut: String,
    /// the quick panel's buttons
    pub quick_actions: Vec<crate::quick::Action>,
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
    /// see SETTINGS_VERSION (files without it are older)
    pub settings_version: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            models_dir: None,
            model_dir: None,
            max_context: DEFAULT_CONTEXT,
            // thinking off is the recommended default (fastest); chats can switch per chat
            effort: "off".into(),
            last_effort: String::new(),
            thinking_view: "hide".into(),
            ui_lang: String::new(),
            sampling: Sampling::default(),
            max_tokens: 32768,
            kv_cache: "int8".into(),
            lang_mode: "korean".into(),
            speculate: "auto".into(),
            idle_unlock_minutes: 10,
            port: DEFAULT_PORT,
            api_key: String::new(),
            max_concurrency: DEFAULT_CONCURRENCY,
            on_quit: "ask".into(),
            menubar_with_cli: true,
            quick_shortcut: crate::hotkey::DEFAULT.into(),
            quick_actions: crate::quick::default_actions(),
            auto_compact: true,
            kv_tier: false,
            check_updates: true,
            update_dismissed: String::new(),
            accessibility_version: String::new(),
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
    /// The effort a new chat starts with: the last one chosen, else the default.
    pub fn chat_effort(&self) -> &str {
        if self.last_effort.is_empty() {
            &self.effort
        } else {
            &self.last_effort
        }
    }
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
    if !EFFORTS.contains(&s.last_effort.as_str()) {
        s.last_effort.clear();
    }
    if !THINKING_VIEWS.contains(&s.thinking_view.as_str()) {
        s.thinking_view = "hide".into();
    }
    if !UI_LANGS.contains(&s.ui_lang.as_str()) {
        s.ui_lang.clear();
    }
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
        err("effort", "must be off, low, high, xhigh or max".into());
    }
    if !THINKING_VIEWS.contains(&s.thinking_view.as_str()) {
        err("thinking_view", "must be auto, show or hide".into());
    }
    if !UI_LANGS.contains(&s.ui_lang.as_str()) {
        err("ui_lang", "must be ko or en".into());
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
    if !crate::hotkey::valid(&s.quick_shortcut) {
        err("quick_shortcut", "must be a key with ⌘, ⌃ or ⌥, or a function key".into());
    }
    if let Some(m) = crate::quick::check(&s.quick_actions) {
        err("quick_actions", m);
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
    match s.speculate.as_str() {
        "off" => "off",
        "mtp" => "mtp",
        _ if model.and_then(micrinf_models::draft_in).is_some() => "dflash2",
        _ => "mtp",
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
            max_context: Some(s.max_context),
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
        if self.max_context.is_some_and(|c| c != s.max_context) {
            d.push("max_context");
        }
        if self.kv_cache.as_ref().is_some_and(|k| *k != s.kv_cache) {
            d.push("kv_cache");
        }
        // the mode the settings give the settings' model (else the running one)
        let dir = model.as_deref().or(self.model_dir.as_deref()).map(Path::new);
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
    push("--max-context", s.max_context.to_string());
    push("--kv-cache", s.kv_cache.clone());
    if effective_mode(s, Some(model)) == "global" {
        push("--mode", "global".into());
    }
    if s.idle_unlock_minutes != 10 {
        push("--idle-unlock-minutes", s.idle_unlock_minutes.to_string());
    }
    if s.speculate != "auto" {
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

/// Context sizes offered in Settings (64K, 128K, 256K, 512K, 1M), besides the largest for this Mac and a custom size.
pub const CONTEXT_CHOICES: &[usize] = &[65536, 131072, 262144, 524288, 1 << 20];
/// "Max for this Mac" in Settings is the largest size that fits, rounded down to a multiple of this.
const MAC_MAX_STEP: u64 = 16384;
/// GPU working set the server keeps free for other apps (micrinf-server `memory::GPU_MARGIN`).
const GPU_MARGIN: u64 = 1_500_000_000;
/// Physical memory the server keeps free for macOS and other apps (micrinf-server `memory::RAM_MARGIN`; it warns).
const RAM_MARGIN: u64 = 6_000_000_000;
/// A size that fits with less GPU memory than this to spare is "tight".
const TIGHT_GPU: u64 = 1_000_000_000;
/// Memory sizes Macs are sold with (GB), for "needs N GB or more".
const MAC_MEMORY_GB: &[u64] = &[16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512];

/// A context size typed by the user: a number of tokens with an optional K (1024) or M (1048576) suffix, e.g.
/// "300K", "1M", "1.5M", "200000" (not range-checked).
pub fn parse_context(text: &str) -> Option<usize> {
    let t = text.trim().replace([',', '_', ' '], "");
    let (num, unit) = match t.chars().last()?.to_ascii_uppercase() {
        'K' => (&t[..t.len() - 1], 1024.0),
        'M' => (&t[..t.len() - 1], 1048576.0),
        _ => (t.as_str(), 1.0),
    };
    let n: f64 = num.parse().ok().filter(|n: &f64| n.is_finite() && *n >= 0.0)?;
    Some((n * unit).round() as usize)
}

/// Weight sizes from the model folder (the published sizes of the model the folder is named after, else of the
/// default model, when a file is missing), as micrinf-server `memory::Files` reads them.
#[derive(Clone, Copy, Debug)]
pub struct Files {
    experts: u64,
    dense: u64,
    lm4: u64,
    mtp: u64,
    draft: u64,
    ngram: u64,
}

impl Files {
    /// [`Files::read_mode`] in the korean mode.
    #[cfg(test)]
    pub fn read(model: Option<&Path>) -> Files {
        Files::read_mode(model, micrinf_models::LangMode::Korean)
    }

    /// [`Files::read_mode`] in the settings' language mode.
    pub fn for_settings(s: &Settings, model: Option<&Path>) -> Files {
        let mut f = Files::read_mode(model, micrinf_models::LangMode::parse(&s.lang_mode).unwrap_or_default());
        match effective_speculate(s, model) {
            "dflash2" => {
                f.mtp = 0;
                f.draft = model.and_then(micrinf_models::draft_in).map_or(0, |d| micrinf_models::draft_bytes(&d));
            }
            "off" => f.mtp = 0,
            _ => {}
        }
        f
    }

    /// As the engine loads them in language mode `mode`: only that mode's lm head, no 4-bit copy of a trellis one.
    pub fn read_mode(model: Option<&Path>, mode: micrinf_models::LangMode) -> Files {
        let size =
            |p: &str, dflt: u64| model.and_then(|m| std::fs::metadata(m.join(p)).ok()).map(|m| m.len()).unwrap_or(dflt);
        let published = model.and_then(crate::daemon::known_model).unwrap_or(&crate::daemon::MODELS[0]);
        let heads = model.and_then(|m| micrinf_models::dense_heads(m, mode));
        Files {
            experts: size("d4p-rows4/experts.bin", published.experts),
            // defaults: the 3.8-bit Mac model's files (as micrinf-server memory::Files::PUBLISHED)
            dense: size("dense-remote.safetensors", 3_630_542_568).saturating_sub(heads.map_or(0, |h| h.unloaded))
                + if heads.is_some_and(|h| h.trellis) { micrinf_models::TRELLIS_PREFILL_BYTES } else { 0 },
            draft: 0,
            lm4: if heads.is_some_and(|h| h.trellis) || model.is_none() { 0 } else { size("lm_head-q4.bin", 0) },
            // (with the MTP expert store mtp/experts/, as micrinf-server memory::Files)
            mtp: size("mtp/mtp-int8.safetensors", 52_861_984) + size("mtp/experts/experts.bin", 406_845_952),
            ngram: model.and_then(micrinf_models::c8_ngram_resident).unwrap_or_else(|| {
                // the trellis n-gram store when the model has one (CUDA engine), else the FP8 tiers
                let t = match model {
                    Some(m) if m.join("ngram-trellis/format.json").exists() => "ngram-trellis",
                    _ => "ngram-tiers",
                };
                size(&format!("{t}/resident.bin"), 400_000_000) + size(&format!("{t}/resident-ids.npy"), 12_500_128)
            }),
        }
    }

    fn kv_bytes(&self, kv_cache: &str) -> u64 {
        let row = if kv_cache == "f16" { 512 } else { 272 };
        640 + 4 * row * (10 + u64::from(self.mtp > 0))
    }

    /// GPU bytes of the engine (micrinf-server `memory::estimate(..).gpu()`; KV bytes per token from
    /// micrinf-engine `kv.rs`).
    pub fn gpu(&self, context: usize, kv_cache: &str) -> u64 {
        // raw indexer keys: fixed rings (4 sequences x 10 layers x 8192 rows x 256 B), not per token
        let kv = self.kv_bytes(kv_cache);
        let per_token = kv + 2048 + 1 + if self.mtp > 0 { 8 } else { 0 };
        let cap = context.div_ceil(2048) * 2048;
        self.experts + self.dense + self.lm4 + self.mtp + self.draft + 83_886_080 + per_token * cap as u64
    }

    pub fn total(&self, context: usize, kv_cache: &str) -> u64 {
        self.gpu(context, kv_cache) + self.ngram + 500_000_000
    }

    /// The server's memory check: the GPU part must fit in the working set minus the margin (`None`: unknown, so
    /// not checked, as the server does without a Metal device).
    pub fn fits(&self, context: usize, kv_cache: &str, working_set: Option<u64>) -> bool {
        working_set.is_none_or(|ws| self.gpu(context, kv_cache) <= ws.saturating_sub(GPU_MARGIN))
    }

    /// The RAM pool with the SSD tier at `context` (micrinf-server `memory::long_pool`): the largest pool (a multiple
    /// of 8192, at least 32K) that fits next to the tier's buffers (group keys of the whole context, the prefill window
    /// and score matrix); None when it does not fit or is not needed.
    pub fn tier_pool(&self, context: usize, kv_cache: &str, working_set: Option<u64>) -> Option<usize> {
        let ws = working_set?;
        if self.fits(context, kv_cache, Some(ws)) {
            return None;
        }
        let row: u64 = if kv_cache == "f16" { 512 } else { 272 };
        let pf_rows: u64 = if context > 524_288 { 1024 } else { 2048 };
        // decode: pool + the context's group keys; prefill: the pool's K / V and score matrix are freed, the window,
        // the context-sized score matrix and the group keys take their place
        let budget = ws.saturating_sub(GPU_MARGIN);
        let fixed = self.gpu(0, kv_cache);
        let per = self.gpu(2048, kv_cache).saturating_sub(fixed) / 2048;
        let kv = self.kv_bytes(kv_cache);
        let kept = per - kv - 2048;
        let decode = budget.checked_sub(fixed + 651 * context as u64)? / per;
        let prefill = budget.checked_sub(fixed + (640 + 4 * row + pf_rows + 11) * context as u64)? / kept.max(1);
        let n = (decode.min(prefill) as usize / 8192 * 8192).min(context);
        (n >= 32768).then_some(n)
    }

    /// Largest context (a multiple of 2048) that passes the check.
    pub fn max_context(&self, kv_cache: &str, working_set: Option<u64>) -> Option<usize> {
        let ws = working_set?;
        let (mut lo, mut hi) = (0usize, MAX_CONTEXT_LIMIT / 2048);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.fits(mid * 2048, kv_cache, Some(ws)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Some(lo * 2048)
    }
}

/// What this Mac offers: `MTLDevice.recommendedMaxWorkingSetSize` (what the server's check uses) and the physical
/// memory (`hw.memsize`); `None` when unknown.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mac {
    pub working_set: Option<u64>,
    pub physical: Option<u64>,
}

impl Mac {
    pub fn this() -> Mac {
        Mac { working_set: working_set(), physical: physical_memory() }
    }

    fn physical_gb(&self) -> Option<u64> {
        self.physical.map(|p| (p as f64 / (1u64 << 30) as f64).round() as u64)
    }
}

/// Smallest KV pool when several requests run at once (micrinf-server `memory::SHARED_POOL`).
pub const SHARED_POOL: usize = 131072;

/// The KV pool the server allocates for a per-request context (micrinf-server `memory::pool_tokens`): with several
/// requests at once at least [`SHARED_POOL`] tokens when that fits, else the context.
pub fn pool_tokens(context: usize, concurrency: u16, files: &Files, kv_cache: &str, working_set: Option<u64>) -> usize {
    let c = context.div_ceil(2048) * 2048;
    if concurrency <= 1 || c >= SHARED_POOL || !files.fits(SHARED_POOL, kv_cache, working_set) {
        c
    } else {
        SHARED_POOL
    }
}

/// One context size in Settings: its memory (with the KV pool for `concurrency` requests at once), the extra memory
/// compared with the default, and whether it fits on this Mac (`tight`: it passes the check with little to spare;
/// `needs_gb`: the smallest Mac memory it would fit in).
#[cfg(test)]
pub fn context_option(context: usize, concurrency: u16, kv_cache: &str, files: &Files, mac: Mac) -> Value {
    context_option_tier(context, concurrency, kv_cache, files, mac, false)
}

/// [`context_option`]; `tier`: the SSD tier is on (a size beyond memory then fits with a RAM pool, `ssd` says how).
pub fn context_option_tier(
    context: usize,
    concurrency: u16,
    kv_cache: &str,
    files: &Files,
    mac: Mac,
    tier: bool,
) -> Value {
    let tpool = if tier { files.tier_pool(context, kv_cache, mac.working_set) } else { None };
    if let Some(p) = tpool {
        let row: u64 = if kv_cache == "f16" { 512 } else { 272 };
        let total = files.total(p, kv_cache);
        return json!({
            "context": context,
            "total_bytes": total,
            "extra_bytes": total as i64 - files.total(pool_tokens(DEFAULT_CONTEXT, concurrency, files, kv_cache, mac.working_set), kv_cache) as i64,
            "fits": true,
            "tight": false,
            "needs_gb": null,
            "ssd": {
                "pool": p,
                "resident_percent": (100 * p / context.max(1)),
                "disk_bytes": 10 * 4 * row * context.div_ceil(16) as u64 * 16,
            },
        });
    }
    let pool = |c: usize| pool_tokens(c, concurrency, files, kv_cache, mac.working_set);
    let gpu = files.gpu(pool(context), kv_cache);
    let total = files.total(pool(context), kv_cache);
    let fits = files.fits(context, kv_cache, mac.working_set);
    let tight = fits
        && (mac.working_set.is_some_and(|ws| gpu + TIGHT_GPU > ws.saturating_sub(GPU_MARGIN))
            || mac.physical.is_some_and(|p| total > p.saturating_sub(RAM_MARGIN)));
    // the working set grows with the memory (about 3/4 of it); scale this Mac's ratio
    let needs_gb = (!fits).then(|| {
        let ratio = match (mac.working_set, mac.physical) {
            (Some(ws), Some(p)) if p > 0 => ws as f64 / p as f64,
            _ => 0.75,
        };
        let mine = mac.physical_gb().unwrap_or(0);
        MAC_MEMORY_GB.iter().copied().find(|g| *g > mine && ((g << 30) as f64 * ratio) as u64 >= gpu + GPU_MARGIN)
    });
    json!({
        "context": context,
        "total_bytes": total,
        "extra_bytes": total as i64 - files.total(pool(DEFAULT_CONTEXT), kv_cache) as i64,
        "fits": fits,
        "tight": tight,
        "needs_gb": needs_gb.flatten(),
    })
}

/// The context choices for Settings (and a custom size as typed, if any): each [`context_option`], the largest size
/// that fits (and as "Max for this Mac", [`mac_max`]), and this Mac's memory.
#[cfg(test)]
pub fn context_plan(kv_cache: &str, concurrency: u16, files: &Files, mac: Mac, custom: Option<&str>) -> Value {
    context_plan_tier(kv_cache, concurrency, files, mac, custom, false)
}

/// [`context_plan`] with the SSD tier setting.
pub fn context_plan_tier(
    kv_cache: &str,
    concurrency: u16,
    files: &Files,
    mac: Mac,
    custom: Option<&str>,
    tier: bool,
) -> Value {
    let option = |c: usize| context_option_tier(c, concurrency, kv_cache, files, mac, tier);
    let (custom, custom_error) = match custom.map(str::trim).filter(|t| !t.is_empty()) {
        None => (Value::Null, Value::Null),
        Some(t) => match parse_context(t) {
            Some(n) if (4096..=MAX_CONTEXT_LIMIT).contains(&n) => (option(n), Value::Null),
            Some(_) => (Value::Null, json!("4K – 1M")),
            None => (Value::Null, json!("e.g. 300K, 1M, 200000")),
        },
    };
    let max_fits = files.max_context(kv_cache, mac.working_set);
    json!({
        "options": CONTEXT_CHOICES.iter().map(|c| option(*c)).collect::<Vec<_>>(),
        "custom": custom,
        "custom_error": custom_error,
        "max_fits": max_fits,
        "mac_max": mac_max(max_fits.map(|m| m as u64)),
        "physical_gb": mac.physical_gb(),
    })
}

/// The "Max for this Mac" choice: the largest size that fits, rounded down to a multiple of 16K (`None`: unknown).
fn mac_max(max_fits: Option<u64>) -> Option<u64> {
    max_fits.map(|m| m / MAC_MAX_STEP * MAC_MAX_STEP).filter(|m| *m > 0)
}

/// The running server's figures (`GET /engine/v1/context/plan`) in place of the app's for the sizes it lists: its own
/// estimate, and whether a live change to the size fits (the peak while resizing, which the server checks), also for
/// "Max for this Mac" (`max_context_fits`). The app's `needs_gb` stays for a size that fits neither way; `tight` also
/// keeps the app's RAM check. Without a server the app's estimate stands, which is the server's start-up check
/// (`max_context_fits_restart`).
pub fn merge_server_plan(plan: &mut Value, server: &Value) {
    let Some(cands) = server["candidates"].as_array() else { return };
    let find = |n: u64| cands.iter().find(|c| c["max_context"].as_u64() == Some(n.div_ceil(2048) * 2048));
    let base = find(DEFAULT_CONTEXT as u64).and_then(|c| c["total_bytes"].as_i64());
    let available = server["available_bytes"].as_u64();
    let apply = |o: &mut Value| {
        let Some(c) = o["context"].as_u64().and_then(find) else { return };
        if let (Some(t), Some(b)) = (c["total_bytes"].as_i64(), base) {
            o["total_bytes"] = json!(t);
            o["extra_bytes"] = json!(t - b);
        }
        let fits = c["fits"].as_bool().unwrap_or(true);
        let peak = c["peak_bytes"].as_u64().unwrap_or(0);
        let tight = o["tight"].as_bool().unwrap_or(false) || available.is_some_and(|a| peak + TIGHT_GPU > a);
        o["tight"] = json!(fits && tight);
        if fits {
            o["needs_gb"] = Value::Null;
        }
        o["fits"] = json!(fits);
    };
    if let Some(opts) = plan["options"].as_array_mut() {
        opts.iter_mut().for_each(apply);
    }
    if plan["custom"].is_object() {
        apply(&mut plan["custom"]);
    }
    if let Some(m) = server["max_context_fits"].as_u64() {
        plan["max_fits"] = json!(m);
        plan["mac_max"] = json!(mac_max(Some(m)));
    }
    plan["source"] = json!("server");
}

/// Why the server would refuse this context at start-up (its memory check; it never gets `--skip-checks`), with
/// the largest size that fits.
#[cfg(test)]
pub fn context_refusal(context: usize, kv_cache: &str, files: &Files, ws: Option<u64>) -> Option<(String, usize)> {
    context_refusal_tier(context, kv_cache, files, ws, false)
}

/// [`context_refusal`]; with the SSD tier a size beyond memory is refused only when no RAM pool fits beside it.
pub fn context_refusal_tier(
    context: usize,
    kv_cache: &str,
    files: &Files,
    ws: Option<u64>,
    tier: bool,
) -> Option<(String, usize)> {
    if files.fits(context, kv_cache, ws) || (tier && files.tier_pool(context, kv_cache, ws).is_some()) {
        return None;
    }
    let max = files.max_context(kv_cache, ws).unwrap_or(0);
    Some((format!("too large for this Mac's memory: at most {max} tokens with {kv_cache} KV"), max))
}

/// `MTLDevice.recommendedMaxWorkingSetSize` of this Mac (what the server's check uses), once.
pub fn working_set() -> Option<u64> {
    static WS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    use objc2_metal::MTLDevice;
    *WS.get_or_init(|| objc2_metal::MTLCreateSystemDefaultDevice().map(|d| d.recommendedMaxWorkingSetSize()))
}

/// Memory estimate of the Metal engine for these settings (mirrors micrinf-server `src/memory.rs`), and the largest
/// context that fits.
pub fn estimate(s: &Settings, model: Option<&Path>) -> Value {
    estimate_with(s, &Files::for_settings(s, model), Mac::this())
}

fn estimate_with(s: &Settings, files: &Files, mac: Mac) -> Value {
    // with the SSD tier a context beyond memory runs with a RAM pool (and the rest on the disk)
    let tier = if s.kv_tier { files.tier_pool(s.max_context, &s.kv_cache, mac.working_set) } else { None };
    let pool =
        tier.unwrap_or_else(|| pool_tokens(s.max_context, s.max_concurrency, files, &s.kv_cache, mac.working_set));
    json!({
        "gpu_bytes": files.gpu(pool, &s.kv_cache),
        "total_bytes": files.total(pool, &s.kv_cache),
        "physical_bytes": mac.physical,
        "working_set": mac.working_set,
        "ssd_pool": tier,
        "fits": tier.is_some() || files.fits(s.max_context, &s.kv_cache, mac.working_set),
        "max_fits": files.max_context(&s.kv_cache, mac.working_set),
    })
}

fn physical_memory() -> Option<u64> {
    static MEM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEM.get_or_init(|| {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_args() {
        let s = Settings::default();
        assert!(validate(&s).is_empty(), "{:?}", validate(&s));
        assert_eq!(
            serve_args(&s, Path::new("/nonexistent/m")),
            ["--max-context", "65536", "--kv-cache", "int8", "--port", "8484", "--max-concurrency", "4"]
        );
        assert_eq!(from_json(&json!({})).idle_unlock_minutes, 10);
        let off = Settings { idle_unlock_minutes: 0, ..Settings::default() };
        assert!(serve_args(&off, Path::new("/nonexistent")).windows(2).any(|w| w == ["--idle-unlock-minutes", "0"]));
        assert!(s.menubar_with_cli && s.auto_compact);
        assert_eq!(s.quick_shortcut, crate::hotkey::DEFAULT);
        assert_eq!(s.quick_actions, crate::quick::default_actions());
        let s2 = Settings { api_key: "k".into(), max_concurrency: 1, ..s.clone() };
        assert_eq!(
            serve_args(&s2, Path::new("/nonexistent/m")),
            [
                "--max-context",
                "65536",
                "--kv-cache",
                "int8",
                "--port",
                "8484",
                "--api-key",
                "k",
                "--max-concurrency",
                "1"
            ]
        );
    }

    /// MTP is always on from the app: an older settings file with `"mtp": false` is read as on (the field is gone),
    /// a server is never started with `--mtp 0`, and saving drops the field.
    #[test]
    fn mtp_is_always_on() {
        let s = from_json(&json!({"mtp": false, "max_context": 262144, "auto_compact": false}));
        assert_eq!(s.max_context, 262144, "the other fields are kept");
        assert!(!s.auto_compact);
        assert!(
            !serve_args(&s, Path::new("/nonexistent/m")).iter().any(|a| a.contains("mtp")),
            "{:?}",
            serve_args(&s, Path::new("/nonexistent/m"))
        );
        assert!(serde_json::to_value(&s).unwrap().get("mtp").is_none());
        // the estimate includes the MTP head
        let f = Files::read(None);
        assert_eq!(f.gpu(131072, "int8") - f.gpu(0, "int8"), (12_608 + 2048 + 1 + 8) * 131072);
        assert!(f.gpu(0, "int8") > f.experts + f.dense + f.lm4 + f.mtp - 1);
        // a server that runs without MTP (started with --mtp 0 elsewhere) is not a restart difference
        assert!(!RESTART_FIELDS.contains(&"mtp"));
    }

    #[test]
    fn port_setting() {
        let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
        // a file without a port gets the default
        assert_eq!(read(r#"{"model_dir": "/x", "effort": "off"}"#).port, DEFAULT_PORT);
        assert_eq!(read(r#"{"port": 8080}"#).port, 8080);
        assert!(!read(r#"{"menubar_with_cli": false}"#).menubar_with_cli);
        assert_eq!(read(r#"{"quick_shortcut": ""}"#).quick_shortcut, "");
        assert_eq!(read(r#"{"port": 9000}"#).settings_version, SETTINGS_VERSION);
        // which ports were chosen (else the Settings page shows the attached server's)
        let explicit = |text: &str| explicit_port_in(&serde_json::from_str(text).unwrap());
        assert_eq!(explicit(r#"{"effort": "off"}"#), None);
        assert_eq!(explicit(r#"{"port": 8080}"#), Some(8080));
        assert_eq!(explicit(r#"{"port": 9000}"#), Some(9000));
    }

    /// The chat starts with the effort chosen last (the default only before any choice); max is an effort; the thinking
    /// text is hidden unless chosen otherwise.
    #[test]
    fn effort_and_thinking_view() {
        let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
        let s = read(r#"{"effort": "high"}"#);
        assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("high", "hide"));
        let s = read(r#"{"effort": "off", "last_effort": "max", "thinking_view": "show"}"#);
        assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("max", "show"));
        let s = read(r#"{"last_effort": "huge", "thinking_view": "sometimes"}"#);
        assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("off", "hide"));
        assert!(validate(&Settings { effort: "max".into(), ..Settings::default() }).is_empty());
        let bad = validate(&Settings { thinking_view: "x".into(), ..Settings::default() });
        assert_eq!(bad[0].0, "thinking_view");
    }

    /// The display language: this Mac's (empty) unless ko or en was chosen; anything else reads as empty.
    #[test]
    fn ui_lang() {
        let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
        assert_eq!(read("{}").ui_lang, "");
        assert_eq!(read(r#"{"ui_lang": "en"}"#).ui_lang, "en");
        assert_eq!(read(r#"{"ui_lang": "ko"}"#).ui_lang, "ko");
        assert_eq!(read(r#"{"ui_lang": "fr"}"#).ui_lang, "");
        assert_eq!(validate(&Settings { ui_lang: "fr".into(), ..Settings::default() })[0].0, "ui_lang");
    }

    /// The language mode: korean unless chosen; global only for a model with both output heads (a server for a model
    /// with one starts in korean, and that is no restart difference).
    #[test]
    fn language_mode() {
        let read = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "korean");
        let read_elsewhere = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "global");
        assert_eq!(Settings::default().lang_mode, "korean");
        // no choice yet (a new or older file): this Mac's language decides (Korean: korean, else global)
        assert_eq!(read(r#"{"port": 9000}"#).lang_mode, "korean", "older files on a Korean Mac");
        assert_eq!(read_elsewhere(r#"{"port": 9000}"#).lang_mode, "global", "older files elsewhere");
        assert_eq!(read_elsewhere("{}").lang_mode, "global");
        // the last choice is kept
        assert_eq!(read(r#"{"lang_mode": "global"}"#).lang_mode, "global");
        assert_eq!(read_elsewhere(r#"{"lang_mode": "korean"}"#).lang_mode, "korean");
        assert_eq!(read(r#"{"lang_mode": "full", "port": 9000}"#).lang_mode, "korean");
        assert_eq!(read_elsewhere(r#"{"lang_mode": "full"}"#).lang_mode, "global");
        let saved = serde_json::to_value(read_elsewhere("{}")).unwrap();
        assert_eq!(read(&saved.to_string()).lang_mode, "global", "remembered once saved");
        assert_eq!(validate(&Settings { lang_mode: "x".into(), ..Settings::default() })[0].0, "lang_mode");
        assert!(RESTART_FIELDS.contains(&"lang_mode"));
        // a model folder with both heads (the header of dense-remote.safetensors names lm_head_full)
        let both = std::env::temp_dir().join(format!("micrinf-app-mode-{}", std::process::id()));
        std::fs::create_dir_all(&both).unwrap();
        let h = br#"{"lm_head.c8_words":{},"lm_head_full.c8_words":{},"lm_head_full.s1_words":{}}"#;
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(h);
        std::fs::write(both.join("dense-remote.safetensors"), f).unwrap();
        let one = Path::new("/nonexistent/m");
        let g = Settings { lang_mode: "global".into(), ..Settings::default() };
        assert!(serve_args(&g, &both).windows(2).any(|w| w == ["--mode", "global"]), "{:?}", serve_args(&g, &both));
        assert!(!serve_args(&g, one).contains(&"--mode".to_string()), "one head: korean (the server's default)");
        assert!(!serve_args(&Settings::default(), &both).contains(&"--mode".to_string()));
        assert_eq!((effective_mode(&g, Some(&both)), effective_mode(&g, Some(one))), ("global", "korean"));
        // a switch is a restart difference for a model with both heads only
        let ours = |s: &Settings, m: &Path| Applied::from_settings(s, m);
        let k = Settings { model_dir: Some(both.display().to_string()), ..Settings::default() };
        let g2 = Settings { lang_mode: "global".into(), ..k.clone() };
        assert!(ours(&k, &both).differs(&k).is_empty());
        assert_eq!(ours(&k, &both).differs(&g2), ["lang_mode"]);
        assert_eq!(ours(&g2, &both).lang_mode.as_deref(), Some("global"));
        assert_eq!(ours(&g2, &both).differs(&k), ["lang_mode"]);
        assert!(ours(&Settings::default(), one)
            .differs(&Settings { lang_mode: "global".into(), ..Settings::default() })
            .is_empty());
        // an older server that does not report its mode: no difference
        assert!(Applied { lang_mode: None, ..ours(&k, &both) }.differs(&g2).is_empty());
        let _ = std::fs::remove_dir_all(&both);
    }

    /// The models folder: an older file names only the model folder (its parent becomes the models folder); a file
    /// with the setting keeps it (null: the default); the update check is on unless turned off.
    #[test]
    fn models_folder_setting() {
        let read = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "korean");
        let old = read(r#"{"model_dir": "/Users/x/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"}"#);
        assert_eq!(old.models_dir.as_deref(), Some("/Users/x/.micrinf/models"));
        assert_eq!(old.model_dir.as_deref(), Some("/Users/x/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"));
        assert_eq!(models_dir(&old), PathBuf::from("/Users/x/.micrinf/models"));
        let s = read(r#"{"models_dir": "/Volumes/ssd/m", "model_dir": "/elsewhere/model"}"#);
        assert_eq!(s.models_dir.as_deref(), Some("/Volumes/ssd/m"));
        let s = read(r#"{"models_dir": null, "model_dir": "/elsewhere/model"}"#);
        assert_eq!((s.models_dir, models_dir(&read("{}"))), (None, micrinf_models::default_models_dir()));
        assert_eq!(read(r#"{"model_dir": ""}"#).models_dir, None);
        // saved and read again: the same
        let back = read(&serde_json::to_string(&old).unwrap());
        assert_eq!(back, old);
        // a models folder that is not there is refused
        let bad = Settings { models_dir: Some("/nonexistent/models".into()), ..Settings::default() };
        assert_eq!(validate(&bad)[0].0, "models_dir");
        assert!(RESTART_FIELDS.contains(&"models_dir"));
        // the update check: on for a new file and a file without the setting
        assert!(Settings::default().check_updates && read("{}").check_updates);
        assert!(read(r#"{"port": 9000}"#).check_updates);
        assert!(!read(r#"{"check_updates": false}"#).check_updates);
    }

    /// Requests at once: older files get the default, a bad value is kept out by the lenient reader or refused on save,
    /// and a change needs a restart.
    #[test]
    fn max_concurrency_setting() {
        let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
        assert_eq!(read(r#"{"port": 9000, "settings_version": 2}"#).max_concurrency, DEFAULT_CONCURRENCY);
        assert_eq!(read(r#"{"max_concurrency": 2}"#).max_concurrency, 2);
        assert_eq!(read(r#"{"max_concurrency": 9}"#).max_concurrency, MAX_CONCURRENCY);
        assert_eq!(read(r#"{"max_concurrency": 0}"#).max_concurrency, 1);
        let s = read(r#"{"max_concurrency": "many", "port": 9000}"#);
        assert_eq!((s.max_concurrency, s.port), (DEFAULT_CONCURRENCY, 9000), "the other fields are kept");
        for (n, ok) in [(0, false), (1, true), (4, true), (5, false)] {
            let s = Settings { max_concurrency: n, ..Settings::default() };
            assert_eq!(validate(&s).is_empty(), ok, "{n}: {:?}", validate(&s));
        }
        assert!(RESTART_FIELDS.contains(&"max_concurrency"));
        let a = Applied { max_concurrency: Some(1), ..Applied::default() };
        assert_eq!(a.differs(&Settings::default()), ["max_concurrency"]);
        // unknown (an older server without `sequences`): no difference
        assert!(Applied::default().differs(&Settings::default()).is_empty());
    }

    #[test]
    fn greedy_is_local_unless_explicitly_forced() {
        let mut s = from_json(&json!({"sampling":{"mode":"manual","temperature":0.75}}));
        let dir = Path::new("/nonexistent/m");
        let before = Applied::from_settings(&s, dir);
        assert_eq!(request_fields(&s)["temperature"], 0.75);
        assert!(!s.sampling.force_greedy);
        s.sampling.mode = "greedy".into();
        assert!(validate(&s).is_empty());
        assert_eq!(request_fields(&s)["temperature"], 0.0);
        assert!(!request_fields(&s).contains_key("top_k"));
        assert!(!serve_args(&s, dir).iter().any(|v| v == "--temperature" || v == "--force-sampling"));
        assert!(before.differs(&s).is_empty());
        s.sampling.force_greedy = true;
        let s = from_json(&serde_json::to_value(s).unwrap());
        assert_eq!(before.differs(&s), ["sampling.force_greedy"]);
        let args = serve_args(&s, dir);
        assert!(args.windows(2).any(|w| w == ["--temperature", "0"]));
        assert!(args.contains(&"--force-sampling".to_string()));
        let forced = Applied::from_settings(&s, dir);
        let mut auto = s;
        auto.sampling.mode = "auto".into();
        assert!(!request_fields(&auto).contains_key("temperature"));
        assert_eq!(forced.differs(&auto), ["sampling.force_greedy"]);
        assert!(!serve_args(&auto, dir).contains(&"--force-sampling".to_string()));
        assert_eq!(auto.sampling.temperature, 0.75);
    }

    #[test]
    fn rejects_bad_values() {
        let mut s = Settings::default();
        s.max_context = 100;
        s.sampling.mode = "manual".into();
        s.sampling.top_p = 0.0;
        s.port = 80;
        s.api_key = "a b".into();
        let fields: Vec<String> = validate(&s).into_iter().map(|(f, _)| f).collect();
        for f in ["max_context", "sampling.top_p", "port", "api_key", "max_tokens"] {
            assert!(fields.iter().any(|x| x == f), "{f} not in {fields:?}");
        }
    }

    #[test]
    fn restart_differences() {
        let s = Settings::default();
        let mut a = Applied::from_settings(&s, Path::new("/nonexistent/m"));
        a.model_dir = None;
        assert!(a.differs(&s).is_empty());
        a.max_context = Some(131072);
        a.port = Some(9000);
        assert_eq!(a.differs(&s), ["max_context", "port"]);
    }

    /// a 32 GB M5 (recommendedMaxWorkingSetSize, micrinf-server memory.rs tests; hw.memsize)
    const M5_32: Mac = Mac { working_set: Some(26_800_603_136), physical: Some(32 << 30) };

    #[test]
    fn ssd_tier_options() {
        let f = Files::read(None);
        let tier = |c: usize| context_option_tier(c, 1, "int8", &f, M5_32, true);
        // sizes that fit are unchanged; 512K and 1M fit with a RAM pool and say so
        assert!(tier(131072)["ssd"].is_null());
        for c in [524288usize, 1 << 20] {
            let o = tier(c);
            assert_eq!(o["fits"], true, "{c}");
            let pool = o["ssd"]["pool"].as_u64().unwrap() as usize;
            assert!((32768..c).contains(&pool), "{c}: {pool}");
            assert_eq!(o["ssd"]["disk_bytes"], 10 * 4 * 272 * c as u64);
            assert!(!context_option(c, 1, "int8", &f, M5_32)["fits"].as_bool().unwrap());
        }
        assert!(context_refusal_tier(1 << 20, "int8", &f, M5_32.working_set, true).is_none());
        assert!(context_refusal_tier(1 << 20, "int8", &f, M5_32.working_set, false).is_some());
        let s = Settings { kv_tier: true, ..Settings::default() };
        assert!(serve_args(&s, Path::new("/nonexistent/m")).ends_with(&["--kv-tier".to_string(), "ssd".to_string()]));
        assert!(!serve_args(&Settings::default(), Path::new("/nonexistent/m")).contains(&"--kv-tier".to_string()));
    }

    /// the 0.2.x 3.8-bit model's files (the context limits of these tests were measured with them)
    fn v02() -> Files {
        Files {
            experts: 16_545_430_016,
            dense: 3_277_197_792,
            lm4: 161_141_248,
            mtp: 887_341_795,
            draft: 0,
            ngram: 412_500_128,
        }
    }

    #[test]
    fn memory_follows_speculation() {
        let dir = std::env::temp_dir().join(format!("micrinf-app-draft-{}", std::process::id()));
        let d = dir.join("dflash2");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("blob"), [0u8; 256]).unwrap();
        std::os::unix::fs::symlink(dir.join("blob"), d.join("model.safetensors")).unwrap();
        let estimate =
            |mode: &str| Files::for_settings(&Settings { speculate: mode.into(), ..Settings::default() }, Some(&dir));
        let (auto, off, mtp) = (estimate("auto"), estimate("off"), estimate("mtp"));
        assert_eq!(auto.gpu(8192, "int8") - off.gpu(8192, "int8"), 128);
        assert_eq!(mtp.gpu(8192, "int8") - off.gpu(8192, "int8"), mtp.mtp + (1088 + 8) * 8192);
        assert_eq!(off.kv_bytes("f16"), 21120);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn published_model_limits() {
        // the server's limit on a 32 GB M5 with INT8 KV and MTP (memory.rs: 294912; 8192 steps there)
        let f = v02(); // the 0.2.x 3.8-bit model (the limits were measured with it)
        let with = f.max_context("int8", M5_32.working_set).unwrap();
        assert!((294_912..294_912 + 8192).contains(&with), "{with}");
        assert!(context_refusal(131072, "int8", &f, M5_32.working_set).is_none());
        let (msg, max) = context_refusal(327680, "int8", &f, M5_32.working_set).unwrap();
        assert_eq!(max, with);
        assert!(msg.contains("too large"), "{msg}");
        // unknown working set (no Metal device): not checked, as the server skips the check
        assert!(context_refusal(1 << 20, "int8", &f, None).is_none());
    }

    /// The 2.5-bit model: its expert store (the other files are the same), also before it is downloaded.
    #[test]
    fn small_bit_model_estimate() {
        let base = Files::read(Some(Path::new("/nonexistent/Qwen4-35B-A3B-Trellis-3.8bit-Mac")));
        let small = Files::read(Some(Path::new("/nonexistent/Qwen4-35B-A3B-Trellis-2.5bit-Mac")));
        assert_eq!(base.experts, Files::read(None).experts);
        assert_eq!(small.experts, 10_304_993_792);
        assert_eq!((small.dense, small.ngram), (base.dense, base.ngram));
        let s = Settings::default();
        let gb = |f: &Files| f.total(s.max_context, &s.kv_cache) as f64 / 1e9;
        assert!((gb(&base) - gb(&small) - 6.245).abs() < 0.01, "{} {}", gb(&base), gb(&small));
        assert!(small.fits(s.max_context, &s.kv_cache, M5_32.working_set));
        assert!(small.fits(131072, &s.kv_cache, M5_32.working_set));
    }

    #[test]
    fn custom_context_parsing() {
        assert_eq!(parse_context("300K"), Some(307_200));
        assert_eq!(parse_context("300k"), Some(307_200));
        assert_eq!(parse_context("1M"), Some(1 << 20));
        assert_eq!(parse_context(" 1.5 M "), Some(1_572_864));
        assert_eq!(parse_context("200000"), Some(200_000));
        assert_eq!(parse_context("200,000"), Some(200_000));
        assert_eq!(parse_context("256K"), Some(262_144));
        for bad in ["", "K", "abc", "-5K", "1G", "12KM"] {
            assert_eq!(parse_context(bad), None, "{bad}");
        }
    }

    /// The Settings choices on a 32 GB M5 with the published model: the extra memory compared with the default (64K)
    /// and the caution for the sizes that do not fit (512K needs 36 GB, 1M 48 GB), and the largest for this Mac (288K);
    /// a custom size typed as text gets the same.
    #[test]
    fn context_plan_per_option() {
        let f = v02();
        let p = context_plan("int8", 1, &f, M5_32, Some("300K"));
        let o = p["options"].as_array().unwrap();
        let ctx: Vec<u64> = o.iter().map(|x| x["context"].as_u64().unwrap()).collect();
        assert_eq!(ctx, [65536, 131072, 262144, 524288, 1 << 20]);
        let per_token = (12_608 + 2048 + 1 + 8) as i64;
        let extra = |x: &Value| x["extra_bytes"].as_i64().unwrap();
        assert_eq!(extra(&o[0]), 0);
        assert_eq!(extra(&o[1]), per_token * 65536); // about 1.1 GB
        assert_eq!(extra(&o[4]), per_token * ((1 << 20) - 65536)); // about 17.0 GB
        let fit = |x: &Value| (x["fits"].as_bool().unwrap(), x["tight"].as_bool().unwrap(), x["needs_gb"].as_u64());
        assert_eq!(fit(&o[0]), (true, false, None));
        assert_eq!(fit(&o[1]), (true, false, None));
        // 256K fits since the raw indexer keys are per-sequence rings (it needed a 36 GB Mac before)
        assert_eq!(fit(&o[2]), (true, true, None));
        assert_eq!(fit(&o[3]), (false, false, Some(36)));
        assert_eq!(fit(&o[4]), (false, false, Some(48)));
        assert_eq!(p["physical_gb"], 32);
        let max = p["max_fits"].as_u64().unwrap();
        assert!((294_912..294_912 + 8192).contains(&max), "{max}");
        // "Max for this Mac": rounded down to 16K (240K before the indexer key rings)
        assert_eq!(p["mac_max"], 294_912);
        assert!(context_plan("int8", 1, &f, Mac::default(), None)["mac_max"].is_null());
        // custom: parsed and estimated like the others
        assert_eq!(p["custom"]["context"], 307_200);
        assert_eq!(fit(&p["custom"]), (false, false, Some(36)));
        assert_eq!(context_plan("int8", 1, &f, M5_32, Some("1M"))["custom"]["context"], 1 << 20);
        let c = context_plan("int8", 1, &f, M5_32, Some("180K"))["custom"].clone();
        assert_eq!((c["context"].as_u64(), fit(&c)), (Some(184_320), (true, false, None)), "{c}");
        // less than 1 GB of the GPU working set to spare: tight
        let c = context_plan("int8", 1, &f, M5_32, Some("250000"))["custom"].clone();
        assert_eq!((c["context"].as_u64(), fit(&c)), (Some(250_000), (true, true, None)), "{c}");
        // just below the largest size that fits: tight
        let c = context_plan("int8", 1, &f, M5_32, Some(&max.to_string()))["custom"].clone();
        assert_eq!(fit(&c), (true, true, None));
        // smaller than the default: less memory
        assert!(extra(&context_plan("int8", 1, &f, M5_32, Some("32K"))["custom"]) < 0);
        // out of range or not a size
        let p = context_plan("int8", 1, &f, M5_32, Some("2M"));
        assert!(p["custom"].is_null() && p["custom_error"].is_string());
        assert!(context_plan("int8", 1, &f, M5_32, Some("lots"))["custom_error"].is_string());
        assert!(context_plan("int8", 1, &f, M5_32, None)["custom"].is_null());
        // a 64 GB Mac holds them all
        let m64 = Mac { working_set: Some(51_539_607_552), physical: Some(64 << 30) };
        let p = context_plan("int8", 1, &f, m64, None);
        assert!(p["options"].as_array().unwrap().iter().all(|x| x["fits"] == true), "{p}");
    }

    /// With a server running, its plan replaces the app's figures: here a live change to 256K fits (tight) and 512K
    /// does not, though the app's start-up estimate says otherwise for 256K; "Max for this Mac" follows the server's.
    #[test]
    fn server_plan_replaces_the_estimate() {
        let f = v02();
        let mut p = context_plan("int8", 1, &f, M5_32, Some("300K"));
        let cand = |n: u64, total: u64, peak: u64, fits: bool| json!({"max_context": n, "total_bytes": total, "gpu_bytes": total - 900_000_000, "peak_bytes": peak, "fits": fits});
        let server = json!({
            "max_context": 131072, "kv_cache": "int8", "mtp": true, "available_bytes": 25_300_000_000u64,
            "max_context_fits": 270336,
            "candidates": [cand(65536, 22_900_000_000, 22_000_000_000, true),
                           cand(131072, 24_000_000_000, 23_100_000_000, true), cand(262144, 25_800_000_000, 24_900_000_000, true),
                           cand(524288, 30_000_000_000, 29_500_000_000, false), cand(1 << 20, 39_000_000_000, 38_500_000_000, false),
                           cand(307200, 26_400_000_000, 25_500_000_000, false)],
        });
        merge_server_plan(&mut p, &server);
        let o = p["options"].as_array().unwrap();
        let fit = |x: &Value| (x["fits"].as_bool().unwrap(), x["tight"].as_bool().unwrap(), x["needs_gb"].as_u64());
        assert_eq!(o[2]["extra_bytes"], 2_900_000_000i64);
        assert_eq!(fit(&o[0]), (true, false, None));
        assert_eq!(fit(&o[1]), (true, false, None));
        assert_eq!(fit(&o[2]), (true, true, None));
        assert_eq!(fit(&o[3]), (false, false, Some(36)));
        assert_eq!(fit(&p["custom"]), (false, false, Some(36)));
        assert_eq!((p["max_fits"].as_u64(), p["source"].as_str()), (Some(270336), Some("server")));
        assert_eq!(p["mac_max"], 262_144);
        // an answer without candidates (another server) changes nothing
        let mut q = context_plan("int8", 1, &f, M5_32, None);
        let before = q.clone();
        merge_server_plan(&mut q, &json!({"error": "x"}));
        assert_eq!(q, before);
    }

    /// With several requests at once the server's KV pool is at least 128K (micrinf-server `memory::pool_tokens`):
    /// the 64K default is estimated at 128K's memory, one at a time at 64K's; 256K is unchanged.
    #[test]
    fn shared_pool_estimate() {
        let f = Files::read(None);
        let s = Settings::default();
        assert_eq!((s.max_context, s.max_concurrency), (65536, 4));
        let gb = |s: &Settings| estimate_with(s, &f, M5_32)["total_bytes"].as_u64().unwrap();
        assert_eq!(gb(&s), f.total(131072, "int8"));
        assert_eq!(gb(&Settings { max_concurrency: 1, ..s.clone() }), f.total(65536, "int8"));
        assert!(gb(&s) < 24_000_000_000, "{}", gb(&s));
        let big = Settings { max_context: 262144, ..s.clone() };
        assert_eq!(gb(&big), f.total(262144, "int8"));
        // the Settings choices: 64K and 128K cost the same with 4 at once; extra memory counts from the default's pool
        let p = context_plan("int8", 4, &f, M5_32, None);
        assert_eq!(p["options"][0]["total_bytes"], p["options"][1]["total_bytes"]);
        assert_eq!(p["options"][1]["extra_bytes"], 0);
        assert_eq!(pool_tokens(65536, 4, &f, "int8", Some(16_000_000_000)), 65536, "128K does not fit");
    }

    #[test]
    fn estimate_matches_server_calibration() {
        // micrinf-server memory.rs: the larger build (experts 18.3 GB, n-gram tiers 2.5 GB) at 131072 tokens, f16
        // KV, MTP on -> about 29.2 GB measured with capacity-sized raw indexer keys; the per-sequence rings take
        // 0.25 GB off (335 MB of keys, 84 MB of rings)
        let larger = Files {
            experts: 18_274_793_984,
            dense: 3_277_197_792,
            lm4: 161_141_248,
            mtp: 887_341_795,
            draft: 0,
            ngram: 2_475_000_128,
        };
        let e = estimate_with(
            &Settings { kv_cache: "f16".into(), max_context: 131072, ..Settings::default() },
            &larger,
            Mac::default(),
        );
        let gb = e["total_bytes"].as_u64().unwrap() as f64 / 1e9;
        assert!((gb - 28.95).abs() < 0.2, "{gb}");
    }
}
