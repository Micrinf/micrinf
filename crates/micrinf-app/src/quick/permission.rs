//! What the permissions that need the app's signature (Accessibility, Screen Recording) have in common.
//!
//! The app is signed ad hoc, so an update changes its signature: macOS then refuses the permission given to the version
//! before while System Settings still shows it as on. The entry is forgotten (`tccutil reset`), so that the version is
//! listed anew and allowing it again works without removing it there first. That reset goes by the bundle identifier:
//! only the app itself does it, never a binary started outside the bundle (a development build), which would take the
//! permission away from the installed app.
use objc2_foundation::NSBundle;

/// Info.plist `CFBundleIdentifier` (tools/bundle-macos-app.sh)
pub const BUNDLE_ID: &str = "io.github.micrinf.app";

/// Whether this process runs from Micrinf.app.
pub fn is_bundled_app() -> bool {
    NSBundle::mainBundle().bundleIdentifier().is_some_and(|id| id.to_string() == BUNDLE_ID)
}

/// Forgets the entry of one `service` (`Accessibility`, `ScreenCapture`); nothing unless this is the app itself.
pub fn forget(service: &str) {
    if is_bundled_app() {
        let _ = std::process::Command::new("/usr/bin/tccutil").args(["reset", service, BUNDLE_ID]).output();
    }
}

/// System Settings at the Accessibility list.
pub const ACCESSIBILITY_URL: &str = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";

/// Opens System Settings at a page (`x-apple.systempreferences:` URL).
pub fn open_settings(url: &str) {
    let _ = std::process::Command::new("/usr/bin/open").arg(url).spawn();
}

/// Opens the app again once this process has ended (Screen Recording applies only to an app started after it was
/// allowed); called when the app is ending for sure. Nothing outside the bundle: a development build is started by hand.
pub fn relaunch_after_exit() -> bool {
    if !is_bundled_app() {
        return false;
    }
    let bundle = NSBundle::mainBundle().bundlePath().to_string();
    let wait = format!("while kill -0 {} 2>/dev/null; do sleep 0.2; done; /usr/bin/open \"$0\"", std::process::id());
    std::process::Command::new("/bin/sh").args(["-c", &wait, &bundle]).spawn().is_ok()
}

/// Whether a stale entry is forgotten: at the first start of another version, when the permission does not count now,
/// from the bundled app, and when the permission was used before (nobody is bothered by one never needed).
pub fn should_forget(new_version: bool, valid: bool, bundled: bool, used_before: bool) -> bool {
    new_version && !valid && bundled && used_before
}

/// The first start of another version than `seen`: forgets the stale entry of `service` if that is due, and tells
/// whether this is a new version (the caller then records it).
pub fn after_update(service: &str, seen: &str, valid: impl FnOnce() -> bool, used_before: bool) -> bool {
    let new = seen != env!("CARGO_PKG_VERSION");
    if new && should_forget(new, valid(), is_bundled_app(), used_before) {
        forget(service);
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stale_entry_is_forgotten_only_when_all_four_hold() {
        for bits in 0..16u8 {
            let [new, valid, bundled, used] = [0, 1, 2, 3].map(|i| bits >> i & 1 == 1);
            assert_eq!(should_forget(new, valid, bundled, used), new && !valid && bundled && used, "{bits:04b}");
        }
        assert!(should_forget(true, false, true, true));
        assert!(!should_forget(false, false, true, true), "not a new version");
        assert!(!should_forget(true, true, true, true), "the permission is valid");
        assert!(!should_forget(true, false, false, true), "a development build");
        assert!(!should_forget(true, false, true, false), "never used");
    }

    #[test]
    fn a_new_version_is_told_and_a_test_binary_forgets_nothing() {
        // a test binary is outside the bundle, like a development build: it must leave the installed app's entry alone
        assert!(!is_bundled_app());
        let mut asked = false;
        assert!(after_update(
            "ScreenCapture",
            "0.0.0",
            || {
                asked = true;
                false
            },
            true
        ));
        assert!(asked);
        assert!(!after_update("ScreenCapture", env!("CARGO_PKG_VERSION"), || unreachable!("not a new version"), true));
    }
}
