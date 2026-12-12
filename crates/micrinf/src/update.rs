//! The check for a newer release (see `micrinf_models::update`): the request, run in the background at most once a
//! day, and the one-line notice of the interactive chat and `micrinf start`. `micrinf update-check` (hidden) runs the
//! check when it is due and prints the result as JSON, for the Mac app.
use std::io::IsTerminal;
use std::time::Duration;

use micrinf_models::update::{self, Cache};

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `releases/latest`: (version, page), or `None` on any failure (offline, rate limit, an unexpected answer).
fn fetch() -> Option<(String, String)> {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().ok()?;
    rt.block_on(async {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(3)).build().ok()?;
        let r = client
            .get(update::LATEST_URL)
            .header("User-Agent", format!("micrinf/{VERSION}"))
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
            .ok()?;
        if !r.status().is_success() {
            return None;
        }
        update::parse_release(&r.text().await.ok()?)
    })
}

/// Check now if checks are on and one is due; a failure is recorded too (the next try is a day later).
pub fn check_if_due() {
    if !update::enabled() {
        return;
    }
    let old = update::read_cache();
    let now = update::now();
    if !update::is_due(old.as_ref(), now) {
        return;
    }
    // claim the check first: two clients starting together make one request
    let mut c = old.unwrap_or_default();
    c.checked_at = now;
    let _ = update::write_cache(&c);
    if let Some((latest, url)) = fetch() {
        let _ = update::write_cache(&Cache { checked_at: now, latest: Some(latest), url: Some(url) });
    }
}

/// [`check_if_due`] on a thread of its own: never delays the command (a short one may exit before it ends).
pub fn spawn_check() {
    if update::enabled() {
        std::thread::spawn(check_if_due);
    }
}

/// The notice, when checks are on and an earlier check found a newer release.
pub fn notice_line() -> Option<String> {
    if !update::enabled() {
        return None;
    }
    update::cached_newer(VERSION).map(|(latest, url)| update::notice(&latest, &url))
}

/// [`notice_line`] on stderr (dim), when stderr is a terminal.
pub fn print_notice() {
    if !std::io::stderr().is_terminal() {
        return;
    }
    if let Some(line) = notice_line() {
        eprintln!("\x1b[2m{line}\x1b[0m");
    }
}

/// `micrinf update-check`: check if due, then the result as JSON (`enabled`, `current`, `latest`, `url`, `newer`: a
/// newer release and checks on, `brew`, `upgrade`).
pub fn run_json() {
    check_if_due();
    let c = update::read_cache().unwrap_or_default();
    let enabled = update::enabled();
    let newer = enabled && c.latest.as_deref().is_some_and(|l| update::is_newer(l, VERSION));
    println!(
        "{}",
        serde_json::json!({"enabled": enabled, "current": VERSION, "latest": c.latest,
                           "url": c.url.unwrap_or_else(|| update::RELEASES_PAGE.into()), "newer": newer,
                           "brew": update::via_brew(), "upgrade": update::BREW_UPGRADE})
    );
}
