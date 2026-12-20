//! The lock the reading helper puts on itself before it opens anything: macOS `sandbox_init` with a profile that denies
//! everything and allows reading inside the folders of the documents that are ON. After it the process can open no other
//! file, write nothing, make no network connection and start no program, whatever its code or the files it reads do.
use std::path::Path;

/// A path as an SBPL string literal (`"…"`): `\` and `"` escaped; what cannot be written safely (not UTF-8, a control
/// character) is refused.
pub fn quote(p: &Path) -> Result<String, String> {
    let s = p.to_str().ok_or("a folder name is not UTF-8 text")?;
    if !s.starts_with('/') || s.chars().any(|c| c.is_control()) {
        return Err(format!("a folder name cannot be written into the lock: {s:?}"));
    }
    let mut out = String::from("\"");
    for c in s.chars() {
        if c == '"' || c == '\\' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    Ok(out)
}

/// The profile: reading inside each of `folders` (real paths of `docs/<id>`), and looking at the `docs` folder itself.
pub fn profile(docs: &Path, folders: &[std::path::PathBuf]) -> Result<String, String> {
    let mut p = String::from("(version 1)(deny default)");
    p.push_str(&format!("(allow file-read-metadata (literal {}))", quote(docs)?));
    for f in folders {
        p.push_str(&format!("(allow file-read* (subpath {}))", quote(f)?));
    }
    Ok(p)
}

#[cfg(target_os = "macos")]
pub fn apply(profile: &str) -> Result<(), String> {
    use std::ffi::{c_char, c_int, CStr, CString};
    extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
        fn sandbox_free_error(errorbuf: *mut c_char);
    }
    let cs = CString::new(profile).map_err(|_| "the lock's profile has a NUL")?;
    let mut err: *mut c_char = std::ptr::null_mut();
    // SAFETY: `cs` is a valid NUL-terminated string; with flags 0 the profile is a raw SBPL text; `err` receives a
    // message allocated by the library on failure, which is read as a C string and freed with `sandbox_free_error`.
    let r = unsafe { sandbox_init(cs.as_ptr(), 0, &mut err) };
    if r == 0 {
        return Ok(());
    }
    let msg = if err.is_null() {
        "unknown error".to_string()
    } else {
        // SAFETY: on failure `err` points to a NUL-terminated message owned by the library (freed right after).
        let m = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
        // SAFETY: `err` came from `sandbox_init` and is not used again.
        unsafe { sandbox_free_error(err) };
        m
    };
    Err(format!("the lock could not be set: {msg}"))
}

#[cfg(not(target_os = "macos"))]
pub fn apply(_profile: &str) -> Result<(), String> {
    Err("reading documents for a chat is not supported on this system".into())
}
