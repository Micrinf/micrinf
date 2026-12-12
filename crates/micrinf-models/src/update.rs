//! The check for a newer Micrinf release: at most once a day, in the background, one unauthenticated request to
//! `https://api.github.com/repos/Micrinf/micrinf/releases/latest` (it sends the `User-Agent: micrinf/<version>`
//! header, nothing else about the machine). The answer is cached in `<home>/update-check.json` (`checked_at`, `latest`,
//! `url`); a failure (offline, rate limit) is recorded as a check, so the next try is the next day. Nothing is
//! downloaded or installed: the app and the CLI only say that a newer version exists and how to get it.
//! Off with the app setting `check_updates: false` or `MICRINF_NO_UPDATE_CHECK=1`.
use std::path::PathBuf;

/// Set (to anything but `0`) to never check.
pub const OFF_ENV: &str = "MICRINF_NO_UPDATE_CHECK";
/// The latest release (drafts and prereleases excluded by GitHub).
pub const LATEST_URL: &str = "https://api.github.com/repos/Micrinf/micrinf/releases/latest";
/// The releases page, when a release names no page of its own.
pub const RELEASES_PAGE: &str = "https://github.com/Micrinf/micrinf/releases";
/// The upgrade command of a Homebrew install.
pub const BREW_UPGRADE: &str = "brew upgrade --cask micrinf";
/// Seconds between two checks.
pub const INTERVAL: u64 = 24 * 3600;

/// What the last check found.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Cache {
    /// unix seconds of the last check (also of a failed one)
    pub checked_at: u64,
    /// the latest release's version (`0.2.6`), if a check ever got one
    pub latest: Option<String>,
    /// its release page
    pub url: Option<String>,
}

pub fn cache_path() -> PathBuf {
    crate::home().join("update-check.json")
}

pub fn read_cache() -> Option<Cache> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(cache_path()).ok()?).ok()?;
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
    Some(Cache { checked_at: v.get("checked_at")?.as_u64()?, latest: s("latest"), url: s("url") })
}

pub fn write_cache(c: &Cache) -> std::io::Result<()> {
    let p = cache_path();
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let v = serde_json::json!({"checked_at": c.checked_at, "latest": c.latest, "url": c.url});
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, v.to_string())?;
    std::fs::rename(tmp, p)
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Checks are on: not turned off by the environment or the app setting `check_updates`.
pub fn enabled() -> bool {
    enabled_with(std::env::var(OFF_ENV).ok().as_deref(), crate::settings().as_ref())
}

pub fn enabled_with(env: Option<&str>, settings: Option<&serde_json::Value>) -> bool {
    let env_off = env.is_some_and(|v| !v.trim().is_empty() && v.trim() != "0");
    let setting = settings.and_then(|s| s.get("check_updates")?.as_bool()).unwrap_or(true);
    !env_off && setting
}

/// A check is due: never checked, a day since the last one, or a clock that went back.
pub fn is_due(cache: Option<&Cache>, now: u64) -> bool {
    match cache {
        None => true,
        Some(c) => now < c.checked_at || now - c.checked_at >= INTERVAL,
    }
}

/// `v0.2.5` / `0.2.5` -> (0, 2, 5); a suffix (`-rc1`) is ignored.
pub fn parse_version(v: &str) -> Option<(u64, u64, u64)> {
    let v = v.trim().trim_start_matches('v');
    let core = v.split(['-', '+']).next()?;
    let mut it = core.split('.').map(|p| p.parse::<u64>().ok());
    let r = (it.next()??, it.next().unwrap_or(Some(0))?, it.next().unwrap_or(Some(0))?);
    it.next().is_none().then_some(r)
}

/// `latest` is a newer version than `current`.
pub fn is_newer(latest: &str, current: &str) -> bool {
    matches!((parse_version(latest), parse_version(current)), (Some(l), Some(c)) if l > c)
}

/// The version and page of a `releases/latest` answer.
pub fn parse_release(body: &str) -> Option<(String, String)> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let tag = v.get("tag_name")?.as_str()?;
    parse_version(tag)?;
    let url = v.get("html_url").and_then(|u| u.as_str()).unwrap_or(RELEASES_PAGE);
    Some((tag.trim_start_matches('v').to_string(), url.to_string()))
}

/// A newer release than `current` found by an earlier check: (version, page).
pub fn cached_newer(current: &str) -> Option<(String, String)> {
    let c = read_cache()?;
    let latest = c.latest.filter(|l| is_newer(l, current))?;
    Some((latest, c.url.unwrap_or_else(|| RELEASES_PAGE.into())))
}

/// Installed with Homebrew (`brew install --cask micrinf`): upgrade with [`BREW_UPGRADE`].
pub fn via_brew() -> bool {
    ["/opt/homebrew/Caskroom/micrinf", "/usr/local/Caskroom/micrinf"].iter().any(|p| std::path::Path::new(p).is_dir())
}

/// Linux: the upgrade command (the install script replaces the binaries in place; a Docker server pulls its image).
pub const LINUX_UPGRADE: &str = "curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh";

/// The one line that says a newer version exists and how to get it.
pub fn notice(latest: &str, url: &str) -> String {
    if cfg!(not(target_os = "macos")) {
        format!("micrinf v{latest} is available: {LINUX_UPGRADE} (release notes: {url})")
    } else if via_brew() {
        format!("micrinf v{latest} is available: {BREW_UPGRADE} (release notes: {url})")
    } else {
        format!("micrinf v{latest} is available: {url}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_says_how_to_upgrade() {
        let n = notice("0.2.7", RELEASES_PAGE);
        assert!(n.starts_with("micrinf v0.2.7 is available: ") && n.contains(RELEASES_PAGE), "{n}");
        #[cfg(not(target_os = "macos"))]
        assert!(n.contains(LINUX_UPGRADE), "{n}");
    }

    #[test]
    fn versions() {
        assert_eq!(parse_version("v0.2.5"), Some((0, 2, 5)));
        assert_eq!(parse_version("0.10.0-rc1"), Some((0, 10, 0)));
        assert_eq!(parse_version("1.2"), Some((1, 2, 0)));
        assert_eq!(parse_version("latest"), None);
        assert_eq!(parse_version("1.2.3.4"), None);
        assert!(is_newer("v0.2.6", "0.2.5") && is_newer("v0.10.0", "0.9.9") && is_newer("1.0.0", "0.99.99"));
        assert!(!is_newer("v0.2.5", "0.2.5") && !is_newer("v0.2.4", "0.2.5") && !is_newer("garbage", "0.2.5"));
        let body = r#"{"tag_name": "v0.2.6", "html_url": "https://github.com/Micrinf/micrinf/releases/tag/v0.2.6"}"#;
        assert_eq!(
            parse_release(body),
            Some(("0.2.6".into(), "https://github.com/Micrinf/micrinf/releases/tag/v0.2.6".into()))
        );
        assert_eq!(parse_release(r#"{"tag_name": "v0.2.6"}"#).unwrap().1, RELEASES_PAGE);
        assert_eq!(parse_release(r#"{"message": "API rate limit exceeded"}"#), None);
    }

    /// Once a day: never checked or a day old is due, a fresh check (failed ones too) is not.
    #[test]
    fn staleness() {
        let t = 1_800_000_000;
        assert!(is_due(None, t));
        let c = Cache { checked_at: t, latest: None, url: None };
        assert!(!is_due(Some(&c), t) && !is_due(Some(&c), t + INTERVAL - 1));
        assert!(is_due(Some(&c), t + INTERVAL) && is_due(Some(&c), t - 10));
    }

    #[test]
    fn opt_out() {
        let on = serde_json::json!({"check_updates": true});
        let off = serde_json::json!({"check_updates": false});
        assert!(enabled_with(None, None) && enabled_with(Some("0"), Some(&on)) && enabled_with(Some(""), None));
        assert!(
            !enabled_with(Some("1"), None) && !enabled_with(None, Some(&off)) && !enabled_with(Some("yes"), Some(&on))
        );
    }
}
