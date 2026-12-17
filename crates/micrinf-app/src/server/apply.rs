//! Connect other apps, applied: check and write Micrinf's block in Zed's settings file, and a separate Claude Code
//! settings file.
//!
//! - Zed: `~/.config/zed/settings.json`, key `language_models.openai_compatible.micrinf` (and, when asked,
//!   `agent.default_model.provider` / `.model`).
//! - Claude Code: never `~/.claude/settings.json` (that would send every Claude Code session to the local model);
//!   `~/.micrinf/claude-code.json` (`{"env": {...}, "sandbox": {...}, "permissions": {...}}`, see
//!   `connect::claude_guard`) for `claude --settings ~/.micrinf/claude-code.json`.
//!
//! Edits go through `jsonc::set`, which replaces or inserts only that key's text (comments and formatting elsewhere
//! stay byte for byte). Before writing: a timestamped backup next to the file (`<name>.micrinf-backup-<time>`), the
//! result is parsed again and checked, then written to a temporary file and renamed (a symlinked file is written
//! through to its target). No API key is written into Zed's file.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::connect::jsonc;
use crate::connect::{self, Target};

pub const ZED: &str = "zed";
pub const CLAUDE: &str = "claude";

/// Where the files are (the user's by default; tests use a temporary folder).
#[derive(Clone, Debug)]
pub struct Paths {
    pub zed: PathBuf,
    pub claude: PathBuf,
    /// shown as `~` in the Claude Code command
    pub home: PathBuf,
}

impl Paths {
    pub fn user() -> Paths {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"));
        Paths {
            zed: home.join(".config/zed/settings.json"),
            claude: crate::server::daemon::micrinf_home().join("claude-code.json"),
            home,
        }
    }

    fn path(&self, id: &str) -> Option<PathBuf> {
        match id {
            ZED => Some(self.zed.clone()),
            CLAUDE => Some(self.claude.clone()),
            _ => None,
        }
    }

    fn tilde(&self, p: &Path) -> String {
        match p.strip_prefix(&self.home) {
            Ok(rest) => format!("~/{}", rest.display()),
            Err(_) => p.display().to_string(),
        }
    }
}

/// What an apply did, for Undo: the file, its backup (`None`: the file did not exist), and what was written.
#[derive(Clone, Debug)]
pub struct Applied {
    pub path: PathBuf,
    pub backup: Option<PathBuf>,
    pub written: String,
}

const ZED_PATH: [&str; 3] = ["language_models", "openai_compatible", "micrinf"];

/// `{id, state: applied | outdated | not_set | error, path, detail, default, command}`.
pub fn status(p: &Paths, id: &str, t: &Target) -> Value {
    let Some(path) = p.path(id) else { return json!({"id": id, "state": "error", "detail": "unknown app"}) };
    let shown = p.tilde(&path);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return json!({"id": id, "state": "not_set", "path": shown, "detail": "no file yet", "default": false, "command": command(p, id)})
        }
        Err(e) => return json!({"id": id, "state": "error", "path": shown, "detail": format!("cannot read: {e}")}),
    };
    let doc = match jsonc::read(&text) {
        Ok(d) => d,
        Err(e) => return json!({"id": id, "state": "error", "path": shown, "detail": format!("cannot parse: {e}")}),
    };
    let s = |v: Option<&Value>| v.and_then(|x| x.as_str()).map(String::from);
    let (state, detail, default) = match id {
        ZED => {
            let block = jsonc::get(&doc, &ZED_PATH);
            let url = s(block.and_then(|b| b.get("api_url")));
            let has_model = block
                .and_then(|b| b.get("available_models"))
                .and_then(|m| m.as_array())
                .is_some_and(|ms| ms.iter().any(|m| m.get("name").and_then(|n| n.as_str()) == Some(t.model.as_str())));
            let default = s(jsonc::get(&doc, &["agent", "default_model", "provider"])).as_deref() == Some("micrinf");
            match (block, url) {
                (None, _) => ("not_set", String::new(), default),
                (Some(_), Some(u)) if u.trim_end_matches('/') == t.v1() && has_model => ("applied", u, default),
                (Some(_), Some(u)) if u.trim_end_matches('/') == t.v1() => {
                    ("outdated", format!("{u}, model {} missing", t.model), default)
                }
                (Some(_), u) => ("outdated", u.unwrap_or_else(|| "no api_url".into()), default),
            }
        }
        _ => {
            let url = s(jsonc::get(&doc, &["env", "ANTHROPIC_BASE_URL"]));
            let same = url.as_deref().map(|u| u.trim_end_matches('/')) == Some(t.url.trim_end_matches('/'));
            let model = s(jsonc::get(&doc, &["env", "ANTHROPIC_MODEL"]));
            // the effort must be pinned (any level), or every effort switch re-prefills the conversation
            let pinned = s(jsonc::get(&doc, &["env", "ANTHROPIC_CUSTOM_HEADERS"]))
                .map(|h| h.contains("x-micrinf-effort"))
                .unwrap_or(false);
            // the sandbox / permission settings as Micrinf writes them (auto mode off, sandboxed commands allowed)
            let guard = connect::claude_guard();
            let guarded = jsonc::get(&doc, &["sandbox"]) == Some(&guard["sandbox"])
                && jsonc::get(&doc, &["permissions"]) == Some(&guard["permissions"]);
            match url {
                Some(u) if same && model.as_deref() == Some(t.model.as_str()) && pinned && guarded => {
                    ("applied", u, false)
                }
                Some(u) if same && model.as_deref() == Some(t.model.as_str()) && pinned => {
                    ("outdated", format!("{u}, sandbox not set"), false)
                }
                Some(u) if same && model.as_deref() == Some(t.model.as_str()) => {
                    ("outdated", format!("{u}, effort not pinned"), false)
                }
                u => ("outdated", u.unwrap_or_else(|| "no ANTHROPIC_BASE_URL".into()), false),
            }
        }
    };
    json!({"id": id, "state": state, "path": shown, "detail": detail, "default": default, "command": command(p, id)})
}

fn command(p: &Paths, id: &str) -> Option<String> {
    (id == CLAUDE).then(|| format!("claude --settings {}", p.tilde(&p.claude)))
}

/// The new text of the file for `id` (`text` is the current one, empty when there is none).
pub fn edited(id: &str, text: &str, t: &Target, make_default: bool) -> Result<String, String> {
    let checks: Vec<(Vec<&str>, Value)>;
    let mut out;
    match id {
        ZED => {
            let block = connect::zed_provider(t);
            out = jsonc::set(text, &ZED_PATH, &block)?;
            checks = if make_default {
                out = jsonc::set(&out, &["agent", "default_model", "provider"], &json!("micrinf"))?;
                out = jsonc::set(&out, &["agent", "default_model", "model"], &json!(t.model))?;
                vec![(ZED_PATH.to_vec(), block), (vec!["agent", "default_model", "provider"], json!("micrinf"))]
            } else {
                vec![(ZED_PATH.to_vec(), block)]
            };
        }
        CLAUDE => {
            let env: serde_json::Map<String, Value> =
                connect::claude_env(t).into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
            let guard = connect::claude_guard();
            let doc = json!({"env": env, "sandbox": guard["sandbox"], "permissions": guard["permissions"]});
            out = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
            checks = vec![
                (vec!["env"], doc["env"].clone()),
                (vec!["sandbox"], doc["sandbox"].clone()),
                (vec!["permissions"], doc["permissions"].clone()),
            ];
        }
        _ => return Err(format!("unknown app {id}")),
    }
    // the result must parse and hold what we set
    let doc = jsonc::read(&out).map_err(|e| format!("the edited file would not parse ({e}); nothing was written"))?;
    for (path, v) in checks {
        if jsonc::get(&doc, &path) != Some(&v) {
            return Err(format!("the edited file does not hold {} as expected; nothing was written", path.join(".")));
        }
    }
    Ok(out)
}

fn timestamp() -> String {
    std::process::Command::new("/bin/date")
        .arg("+%Y%m%d-%H%M%S")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
                .to_string()
        })
}

/// Write `text` to `path` through a temporary file and a rename, keeping the file's permissions (0600 for a new
/// file when `private`).
fn write_atomic(path: &Path, text: &str, private: bool) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.join(format!(".{name}.micrinf-tmp-{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    let mode = std::fs::metadata(path).map(|m| m.permissions().mode()).unwrap_or(if private { 0o600 } else { 0o644 });
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode & 0o7777))?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Back up the file, write Micrinf's block into it, and return what Undo needs.
pub fn apply(p: &Paths, id: &str, t: &Target, make_default: bool) -> Result<Applied, String> {
    let path = p.path(id).ok_or_else(|| format!("unknown app {id}"))?;
    // a symlinked settings file (dotfiles): edit its target
    let path = std::fs::canonicalize(&path).unwrap_or(path);
    let old = match std::fs::read_to_string(&path) {
        Ok(t) => Some(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    let new = edited(id, old.as_deref().unwrap_or(""), t, make_default)?;
    let backup = match &old {
        Some(text) => {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let stamp = timestamp();
            let mut b = path.with_file_name(format!("{name}.micrinf-backup-{stamp}"));
            let mut n = 2;
            while b.exists() {
                b = path.with_file_name(format!("{name}.micrinf-backup-{stamp}-{n}"));
                n += 1;
            }
            std::fs::write(&b, text).map_err(|e| format!("cannot write the backup {}: {e}", b.display()))?;
            Some(b)
        }
        None => None,
    };
    write_atomic(&path, &new, id == CLAUDE).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(Applied { path, backup, written: new })
}

/// Put the file back as it was before `a` (only if nobody changed it since).
pub fn undo(a: &Applied) -> Result<(), String> {
    let now = std::fs::read_to_string(&a.path).unwrap_or_default();
    if now != a.written {
        let keep = a.backup.as_ref().map(|b| format!("; the backup is {}", b.display())).unwrap_or_default();
        return Err(format!("{} changed since it was applied, so it was left alone{keep}", a.path.display()));
    }
    match &a.backup {
        Some(b) => {
            let text =
                std::fs::read_to_string(b).map_err(|e| format!("cannot read the backup {}: {e}", b.display()))?;
            write_atomic(&a.path, &text, false).map_err(|e| format!("cannot write {}: {e}", a.path.display()))?;
            let _ = std::fs::remove_file(b);
        }
        None => std::fs::remove_file(&a.path).map_err(|e| format!("cannot remove {}: {e}", a.path.display()))?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZED_FIXTURE: &str = include_str!("../../tests/fixtures/zed-settings.json");

    fn target(port: u16) -> Target {
        Target {
            url: format!("http://127.0.0.1:{port}"),
            api_key: None,
            model: "qwen4-35b-a3b".into(),
            context: 131072,
            max_output: 32768,
            images: false,
        }
    }

    struct Tmp(PathBuf);
    impl Tmp {
        fn new(name: &str) -> Tmp {
            let d = std::env::temp_dir().join(format!("micrinf-apply-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Tmp(d)
        }
        fn paths(&self) -> Paths {
            Paths {
                zed: self.0.join("zed/settings.json"),
                claude: self.0.join("micrinf/claude-code.json"),
                home: self.0.clone(),
            }
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Only the micrinf block differs between `old` and `new`: the bytes before and after it are identical.
    fn same_outside(old: &str, new: &str) {
        let span = |t: &str| {
            let root = jsonc::parse(t).unwrap();
            let n = jsonc::find(&root, &ZED_PATH).unwrap();
            (n.start, n.end)
        };
        let ((a, b), (c, d)) = (span(old), span(new));
        assert_eq!(&old[..a], &new[..c]);
        assert_eq!(&old[b..], &new[d..]);
    }

    #[test]
    fn zed_real_file_shape() {
        // the fixture is a real settings.json (placeholders for hosts and paths), already pointing at 8484
        let t = target(8484);
        let tmp = Tmp::new("zed");
        let p = tmp.paths();
        std::fs::create_dir_all(p.zed.parent().unwrap()).unwrap();
        std::fs::write(&p.zed, ZED_FIXTURE).unwrap();
        let st = status(&p, ZED, &t);
        assert_eq!((st["state"].as_str(), st["default"].as_bool()), (Some("applied"), Some(true)), "{st}");

        // the same file from before the port change: outdated, and Apply replaces only the micrinf block
        let old = ZED_FIXTURE.replace("127.0.0.1:8484", "127.0.0.1:8080");
        std::fs::write(&p.zed, &old).unwrap();
        let st = status(&p, ZED, &t);
        assert_eq!(
            (st["state"].as_str(), st["detail"].as_str()),
            (Some("outdated"), Some("http://127.0.0.1:8080/v1")),
            "{st}"
        );
        let a = apply(&p, ZED, &t, false).unwrap();
        let new = std::fs::read_to_string(&p.zed).unwrap();
        assert_eq!(new, a.written);
        same_outside(&old, &new);
        // the header comments, ssh_connections and the theme's trailing commas are still there
        assert!(
            new.starts_with("// Zed settings\n//\n")
                && new.contains("\"host\": \"host-2.example\"")
                && new.ends_with("\"dark\": \"One Dark\",\n  },\n}\n")
        );
        assert_eq!(status(&p, ZED, &t)["state"], "applied");
        // the backup holds the old file; Undo restores it byte for byte
        assert_eq!(std::fs::read_to_string(a.backup.as_ref().unwrap()).unwrap(), old);
        assert!(a
            .backup
            .as_ref()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("settings.json.micrinf-backup-"));
        undo(&a).unwrap();
        assert_eq!(std::fs::read_to_string(&p.zed).unwrap(), old);
        assert!(!a.backup.as_ref().unwrap().exists());
    }

    #[test]
    fn zed_insert_and_default() {
        let t = target(8484);
        let tmp = Tmp::new("zed-new");
        let p = tmp.paths();
        // no file: created
        assert_eq!(status(&p, ZED, &t)["state"], "not_set");
        let a = apply(&p, ZED, &t, false).unwrap();
        assert!(a.backup.is_none());
        assert_eq!(status(&p, ZED, &t)["state"], "applied");
        assert_eq!(status(&p, ZED, &t)["default"], false);
        undo(&a).unwrap();
        assert!(!p.zed.exists());

        // comments, trailing commas, no language_models yet, a default model of another provider with an extra field
        let text = "// mine\n{\n  \"theme\": \"One Dark\", // keep\n  \"agent\": {\n    \"default_model\": {\"provider\": \"zed.dev\", \"model\": \"x\", \"enable_thinking\": false},\n  },\n}\n";
        std::fs::create_dir_all(p.zed.parent().unwrap()).unwrap();
        std::fs::write(&p.zed, text).unwrap();
        apply(&p, ZED, &t, true).unwrap();
        let new = std::fs::read_to_string(&p.zed).unwrap();
        assert!(new.starts_with("// mine\n{\n  \"theme\": \"One Dark\", // keep\n"), "{new}");
        let doc = jsonc::read(&new).unwrap();
        assert_eq!(
            doc["agent"]["default_model"],
            json!({"provider": "micrinf", "model": "qwen4-35b-a3b", "enable_thinking": false})
        );
        assert_eq!(doc["language_models"]["openai_compatible"]["micrinf"]["api_url"], "http://127.0.0.1:8484/v1");
        let st = status(&p, ZED, &t);
        assert_eq!((st["state"].as_str(), st["default"].as_bool()), (Some("applied"), Some(true)));

        // a file changed after the apply is not undone
        let a = apply(&p, ZED, &target(9000), false).unwrap();
        std::fs::write(&p.zed, format!("{}\n", a.written)).unwrap();
        assert!(undo(&a).unwrap_err().contains("changed since"));
        // unparseable files are reported and left alone
        std::fs::write(&p.zed, "{ \"a\": ").unwrap();
        assert_eq!(status(&p, ZED, &t)["state"], "error");
        assert!(apply(&p, ZED, &t, false).is_err());
        assert_eq!(std::fs::read_to_string(&p.zed).unwrap(), "{ \"a\": ");
    }

    #[test]
    fn no_api_key_in_other_apps_files() {
        let mut t = target(8484);
        t.api_key = Some("sk-secret".into());
        let out = edited(ZED, "", &t, true).unwrap();
        assert!(!out.contains("sk-secret"), "{out}");
        // Claude Code's own file needs the token (written 0600)
        assert!(edited(CLAUDE, "", &t, false).unwrap().contains("\"ANTHROPIC_AUTH_TOKEN\": \"sk-secret\""));
    }

    #[test]
    fn claude_code_file() {
        let tmp = Tmp::new("cc");
        let p = tmp.paths();
        let st = status(&p, CLAUDE, &target(8484));
        assert_eq!(
            (st["state"].as_str(), st["command"].as_str()),
            (Some("not_set"), Some("claude --settings ~/micrinf/claude-code.json"))
        );
        apply(&p, CLAUDE, &target(8080), false).unwrap();
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&p.claude).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(status(&p, CLAUDE, &target(8484))["state"], "outdated");
        let a = apply(&p, CLAUDE, &target(8484), false).unwrap();
        assert_eq!(status(&p, CLAUDE, &target(8484))["state"], "applied");
        let doc: Value = serde_json::from_str(&a.written).unwrap();
        assert_eq!(doc["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8484");
        assert_eq!(doc["env"]["ANTHROPIC_AUTH_TOKEN"], "local");
        assert_eq!(doc["env"]["ANTHROPIC_CUSTOM_HEADERS"], "x-micrinf-effort: low");
        assert_eq!(doc["sandbox"]["enabled"], true);
        assert_eq!(doc["sandbox"]["autoAllowBashIfSandboxed"], true);
        assert_eq!(doc["permissions"]["disableAutoMode"], "disable");
        // a file from before the sandbox settings: outdated until applied again
        let mut nosb = doc.clone();
        nosb.as_object_mut().unwrap().remove("sandbox");
        std::fs::write(&p.claude, serde_json::to_string(&nosb).unwrap()).unwrap();
        assert_eq!(status(&p, CLAUDE, &target(8484))["state"], "outdated");
        std::fs::write(&p.claude, &a.written).unwrap();
        // a file from before the effort pin: outdated until applied again
        let mut old = doc.clone();
        old["env"].as_object_mut().unwrap().remove("ANTHROPIC_CUSTOM_HEADERS");
        std::fs::write(&p.claude, old.to_string()).unwrap();
        assert_eq!(status(&p, CLAUDE, &target(8484))["detail"], "http://127.0.0.1:8484, effort not pinned");
        std::fs::write(&p.claude, &a.written).unwrap();
        undo(&a).unwrap();
        assert_eq!(status(&p, CLAUDE, &target(8484))["state"], "outdated");
    }
}
