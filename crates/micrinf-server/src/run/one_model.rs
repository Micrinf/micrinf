//! Before a model is loaded: the lock that allows one at a time on this Mac (micrinf-models `one_model`), and a warning
//! when other programs already lock too much memory.
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Result};
use micrinf_models::one_model::{self, Holder};

use crate::run::brand;
use crate::run::memory::Limits;

/// How long a server that is just ending may keep the lock.
const WAIT: Duration = Duration::from_secs(5);
const GB: f64 = 1e9;

/// Takes the lock for a model of about `need` bytes. An error when another process has a model in memory and both do
/// not fit (`skip`, `--skip-checks`: a warning). `url` and `state_dir`: how a server can be reached and stopped.
pub fn take(need: u64, lim: &Limits, url: Option<String>, state_dir: Option<&Path>, skip: bool) -> Result<()> {
    let Some(path) = one_model::path() else { return Ok(()) };
    let me = Holder { pid: std::process::id(), bytes: need, url, state_dir: state_dir.map(Path::to_path_buf) };
    let wired = || micrinf_engine::mlock::system_wired().unwrap_or(0);
    let fits = |others: &[Holder]| one_model::fits(others, need, wired(), lim.working_set);
    let first = |others: &[Holder]| one_model::first_to_stop(others).cloned().unwrap_or_default();
    match one_model::take(&path, &me, &|others| skip || fits(others), WAIT) {
        Ok(Ok(others)) if others.is_empty() => {
            if let Some(m) = low_memory(need, wired(), lim.physical) {
                say(&format!("warning: {m}"));
            }
        }
        Ok(Ok(others)) if fits(&others) => {
            say(&format!("note: {} has a model in memory too; both fit", who(&first(&others))));
        }
        Ok(Err(others)) if !skip => bail!("{} (--skip-checks starts anyway)", refusal(&first(&others))),
        Ok(Ok(others) | Err(others)) => say(&format!("warning: {}", refusal(&first(&others)))),
        // a home folder that cannot be written is no reason to refuse the model
        Err(e) => tracing::warn!("the lock for one model at a time ({}): {e}", path.display()),
    }
    Ok(())
}

fn say(m: &str) {
    eprintln!("{m}");
    tracing::info!("{m}");
}

fn who(h: &Holder) -> String {
    match (&h.url, h.pid) {
        (_, 0) => "another Micrinf process".into(),
        (Some(url), pid) => format!("the {} server at {url} (pid {pid})", brand::SERVER_ID),
        (None, pid) => format!("a `{} chat` (pid {pid})", brand::CLI),
    }
}

fn refusal(h: &Holder) -> String {
    let stop = match (&h.state_dir, &h.url) {
        (Some(d), _) => format!("stop it with `{} stop --state-dir '{}'`", brand::CLI, d.display()),
        (None, Some(_)) => "stop that server".into(),
        (None, None) => "end it".into(),
    };
    format!("{} already has a model in memory, and another one does not fit beside it: {stop} first", who(h))
}

/// Other programs lock so much memory that the model cannot fit whatever macOS moves out.
fn low_memory(need: u64, wired: u64, physical: u64) -> Option<String> {
    one_model::too_little(need, wired, physical).then(|| {
        format!(
            "other programs keep {:.1} GB of {:.1} GB locked and the model needs about {:.1} GB: the Mac may stop \
             responding; close them first",
            wired as f64 / GB,
            physical as f64 / GB,
            need as f64 / GB
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_who_has_the_model_and_how_to_stop_it() {
        let server = Holder {
            pid: 7,
            bytes: 1,
            url: Some("http://127.0.0.1:8642".into()),
            state_dir: Some("/a folder/state".into()),
        };
        let m = refusal(&server);
        assert!(m.contains("http://127.0.0.1:8642 (pid 7)") && m.contains("stop --state-dir '/a folder/state'"), "{m}");
        let m = refusal(&Holder { state_dir: None, ..server.clone() });
        assert!(m.contains("stop that server") && !m.contains("--state-dir"), "{m}");
        let m = refusal(&Holder { url: None, state_dir: None, ..server });
        assert!(m.contains("chat` (pid 7)"), "{m}");
        assert!(refusal(&Holder::default()).starts_with("another Micrinf process"));
    }

    #[test]
    fn warns_only_when_the_model_cannot_fit() {
        let gb = 1_000_000_000;
        assert_eq!(low_memory(24 * gb, 4 * gb, 34 * gb), None);
        let m = low_memory(24 * gb, 16 * gb, 34 * gb).unwrap();
        assert!(m.contains("16.0 GB of 34.0 GB") && m.contains("24.0 GB"), "{m}");
        assert_eq!(low_memory(24 * gb, 16 * gb, 0), None);
    }
}
