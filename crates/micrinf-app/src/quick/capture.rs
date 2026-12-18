//! "Capture and ask": the person drags an area of the screen with the system's own tool, and asks about the picture.
//! This file holds what is not window code: the tool and the picture's temporary file, the Screen Recording permission,
//! the file name of a saved picture, and the requests to the model. The picture is held in memory;
//! it is written to disk only by Save and, when the conversation is opened as a chat, with that chat.
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};

use super::BuiltIn;

/// The area picker of macOS: drag an area (Esc cancels, Space picks a window); `-x` keeps its sound out.
pub const TOOL: &str = "/usr/sbin/screencapture";
/// The pictures this app takes are never larger than this (a Retina display's whole screen is a few MB).
const MAX_PICTURE_BYTES: u64 = 128 << 20;
/// The page in System Settings where Screen Recording is allowed.
pub const SETTINGS_URL: &str = "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture";

// ---------------------------------------------------------------- the picture's file

/// The app's private folder for the temporary picture (mode 0700, inside the user's own temporary folder).
pub fn private_dir() -> std::io::Result<PathBuf> {
    let dir = std::env::temp_dir().join("micrinf-capture");
    std::fs::create_dir_all(&dir)?;
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    Ok(dir)
}

/// A file in the private folder that is deleted when this is dropped: after a picture, an error, a cancel or a panic.
pub struct TempFile(PathBuf);

impl TempFile {
    /// A new, empty file (mode 0600) in `dir`; left-overs of a crashed earlier capture are removed first.
    pub fn create(dir: &Path) -> std::io::Result<TempFile> {
        for left in std::fs::read_dir(dir)?.flatten() {
            if left.file_name().to_string_lossy().starts_with("cap-") {
                let _ = std::fs::remove_file(left.path());
            }
        }
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let path = dir.join(format!("cap-{}-{nanos}.png", std::process::id()));
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path)?;
        Ok(TempFile(path))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What the person did.
#[derive(Debug, PartialEq)]
pub enum Taken {
    /// a PNG file's bytes
    Picture(Vec<u8>),
    /// Esc, or no area chosen
    Cancelled,
}

/// Runs `tool -i -x <file>` and reads the picture. The file is deleted afterwards in every case.
pub fn take_picture(tool: &Path, dir: &Path) -> Result<Taken, String> {
    let file = TempFile::create(dir).map_err(|e| format!("cannot make the temporary file: {e}"))?;
    let status = std::process::Command::new(tool)
        .args(["-i", "-x"])
        .arg(file.path())
        .status()
        .map_err(|e| format!("cannot run {}: {e}", tool.display()))?;
    let len = std::fs::metadata(file.path()).map_err(|e| e.to_string())?.len();
    // (Esc leaves the empty file we made: a cancel, whatever the exit status says)
    if len == 0 {
        return if status.success() || status.code().is_some() {
            Ok(Taken::Cancelled)
        } else {
            Err(format!("{status}"))
        };
    }
    if !status.success() {
        return Err(format!("{} failed: {status}", tool.display()));
    }
    if len > MAX_PICTURE_BYTES {
        return Err("the picture is too large".into());
    }
    let bytes = std::fs::read(file.path()).map_err(|e| format!("cannot read the picture: {e}"))?;
    if png_size(&bytes).is_none() {
        return Err("the tool did not make a PNG picture".into());
    }
    Ok(Taken::Picture(bytes))
}

/// `(width, height)` in pixels of a PNG, read from its header; `None` when the bytes are no PNG.
pub fn png_size(b: &[u8]) -> Option<(u32, u32)> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if b.len() < 24 || b[..8] != SIGNATURE || &b[12..16] != b"IHDR" {
        return None;
    }
    let n = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (w, h) = (n(16), n(20));
    (w > 0 && h > 0).then_some((w, h))
}

/// One capture at a time: pressing the shortcut while an area is being chosen starts no second one.
#[derive(Default)]
pub struct OneAtATime(Arc<AtomicBool>);

/// Held while a capture runs; dropping it allows the next.
pub struct Running(Arc<AtomicBool>);

impl OneAtATime {
    pub fn start(&self) -> Option<Running> {
        (!self.0.swap(true, Ordering::SeqCst)).then(|| Running(self.0.clone()))
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

// ---------------------------------------------------------------- Screen Recording

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

/// Whether this app may record the screen. Without it macOS gives a picture of the wallpaper only. Asks nothing.
pub fn has_permission() -> bool {
    // SAFETY: takes no arguments and only reads the permission state.
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// macOS's own request. It shows its dialog only the first time (and again after the entry was forgotten); called at
/// the first capture, never at the start of the app. Returns whether the permission is there now.
pub fn request_permission() -> bool {
    // SAFETY: takes no arguments; the dialog is shown by the system.
    unsafe { CGRequestScreenCaptureAccess() }
}

/// The first start of another version: a stale Screen Recording entry is forgotten (see [`super::permission`]), but only
/// for someone who took a capture before.
pub fn after_update(seen: &str, used_before: bool) -> bool {
    super::permission::after_update("ScreenCapture", seen, has_permission, used_before)
}

/// Opens System Settings at Screen Recording.
pub fn open_settings() {
    super::permission::open_settings(SETTINGS_URL);
}

// ---------------------------------------------------------------- saving

/// The name a picture is offered under: `Micrinf Capture 2026-12-18 00.55.png` (`Micrinf 캡처 …` in Korean). No colon:
/// Finder shows it as a slash.
pub fn file_name(lang: &str, (y, mo, d, h, mi): (i32, u32, u32, u32, u32)) -> String {
    let word = if lang == "en" { "Capture" } else { "캡처" };
    format!("Micrinf {word} {y:04}-{mo:02}-{d:02} {h:02}.{mi:02}.png")
}

/// Local date and time `(year, month, day, hour, minute)` from the output of `date "+%Y %m %d %H %M"`.
pub fn parse_date(s: &str) -> Option<(i32, u32, u32, u32, u32)> {
    let mut p = s.split_whitespace();
    let y = p.next()?.parse().ok()?;
    let mut n = || p.next()?.parse::<u32>().ok();
    let (mo, d, h, mi) = (n()?, n()?, n()?, n()?);
    ((1..=12).contains(&mo) && (1..=31).contains(&d) && h < 24 && mi < 60).then_some((y, mo, d, h, mi))
}

/// The local time now.
pub fn local_time() -> (i32, u32, u32, u32, u32) {
    let out = std::process::Command::new("/bin/date").arg("+%Y %m %d %H %M").output().ok();
    out.and_then(|o| parse_date(&String::from_utf8_lossy(&o.stdout))).unwrap_or((1970, 1, 1, 0, 0))
}

/// Where the Save dialog starts: the folder of the last save if it is still there, else Pictures, else Desktop, else
/// the home folder.
pub fn start_dir(remembered: &str, home: &Path) -> PathBuf {
    let r = Path::new(remembered);
    if !remembered.is_empty() && r.is_absolute() && r.is_dir() {
        return r.to_path_buf();
    }
    ["Pictures", "Desktop"].iter().map(|d| home.join(d)).find(|d| d.is_dir()).unwrap_or_else(|| home.to_path_buf())
}

/// The picture written where the person chose. The save dialog adds `.png` itself and asks about an existing file, so
/// the path it gives is written as it is. Should a name come without `.png` all the same, `.png` is added and a file
/// of that name is never overwritten, since the dialog did not ask about it.
pub fn write_png(path: &Path, png: &[u8]) -> std::io::Result<PathBuf> {
    let mut f;
    let path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        f = std::fs::File::create(path)?;
        path.to_path_buf()
    } else {
        let mut s = path.as_os_str().to_os_string();
        s.push(".png");
        let path = PathBuf::from(s);
        f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        path
    };
    f.write_all(png)?;
    f.sync_all()?;
    Ok(path)
}

// ---------------------------------------------------------------- the requests

/// The built-in buttons (Settings can edit, remove and add to them; see [`super::Kind`]).
pub(super) const BUILT_IN: &[BuiltIn] = &[
    BuiltIn {
        id: "translate",
        ko: ("번역", "그림 안의 글을 번역하세요. 한국어 글은 영어로, 그 밖의 언어는 한국어로 옮기고, 번역문만 출력하세요."),
        en: (
            "Translate",
            "Translate the text in the picture: Korean into English, any other language into Korean. Output only the translation.",
        ),
    },
    BuiltIn {
        id: "explain",
        ko: ("설명", "그림에 무엇이 보이는지 한국어로 쉽고 간결하게 설명하세요. 짧은 문장 2~4개나 목록으로, 글이 있으면 그 뜻을 중심으로 쓰세요."),
        en: (
            "Explain",
            "Explain what the picture shows, clearly and concisely in English, in 2-4 short sentences or bullet points. If there is text, focus on what it means.",
        ),
    },
    BuiltIn {
        id: "extract",
        ko: (
            "글자 추출",
            "그림 안의 글자를 쓰여 있는 그대로 적으세요. 줄바꿈과 순서를 지키고, 설명이나 머리말을 덧붙이지 말고 글자만 출력하세요. 글자가 없으면 '글자 없음'이라고만 쓰세요.",
        ),
        en: (
            "Extract text",
            "Write out the text in the picture exactly as it is written. Keep the line breaks and the order, add no explanation or heading, and output only the text. If there is no text, write only: No text.",
        ),
    },
];

/// The examples Settings offers to add (not buttons of a new installation); added unchanged, they follow the language.
pub(super) const EXAMPLES: &[BuiltIn] = &[
    BuiltIn {
        id: "summary",
        ko: ("요약", "그림의 내용을 세 줄로 요약하세요. 요약만 출력하세요."),
        en: ("Summary", "Sum up what the picture shows in three lines. Output only the summary."),
    },
    BuiltIn {
        id: "code",
        ko: ("코드", "그림 안의 코드를 코드 블록의 글로 옮기세요. 코드만 출력하세요."),
        en: ("Code", "Write out the code in the picture as text in a code block. Output only the code."),
    },
    BuiltIn {
        id: "table",
        ko: ("표로", "그림 안의 자료를 마크다운 표로 옮기세요. 표만 출력하세요."),
        en: ("Table", "Write the data in the picture as a Markdown table. Output only the table."),
    },
    BuiltIn {
        id: "japanese",
        ko: ("일본어로", "그림 안의 글을 자연스러운 일본어로 번역하세요. 번역문만 출력하세요."),
        en: ("To Japanese", "Translate the text in the picture into natural Japanese. Output only the translation."),
    },
];

/// The request of a turn from the page. The page sends the request's text, never a button's number: a button can be
/// edited or removed in Settings while the panel is open, and a follow-up must go on from what was asked.
pub fn request_of(turn: &Value) -> Option<String> {
    turn["request"].as_str().map(str::trim).filter(|r| !r.is_empty() && r.chars().count() <= 2000).map(String::from)
}

/// The messages of a `request` about the picture `image` (`{mime, data}`), after earlier `turns` (request, answer).
/// As in the chat: the picture comes first in the first user message, then the text, so that every further question
/// about it starts with the same messages and the server reads only what is new.
pub fn messages(turns: &[(String, String)], request: &str, image: &Value, lang: &str) -> Value {
    let system = if lang == "en" {
        "The user shows a picture of part of their screen and asks about it. Do what is asked and output only that."
    } else {
        "사용자가 화면의 일부를 담은 그림을 보여 주고 그것에 대해 요청합니다. 요청한 일만 하고 결과만 출력하세요."
    };
    let url = format!("data:{};base64,{}", image["mime"].as_str().unwrap_or(""), image["data"].as_str().unwrap_or(""));
    let mut all = vec![json!({"role": "system", "content": system})];
    let asked = turns.iter().map(|t| t.0.as_str()).chain([request]);
    for (i, ask) in asked.enumerate() {
        if i == 0 {
            all.push(json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": ask},
            ]}));
        } else {
            all.push(json!({"role": "user", "content": ask}));
        }
        if let Some((_, answer)) = turns.get(i) {
            all.push(json!({"role": "assistant", "content": answer}));
        }
    }
    Value::Array(all)
}

/// The messages of the chat that "open as chat" makes, as the page keeps them: the first user message holds the
/// picture in `images` beside its text.
pub fn chat_messages(turns: &[(String, String)], image: &Value) -> Vec<Value> {
    let mut out = vec![];
    for (i, (ask, answer)) in turns.iter().enumerate() {
        if i == 0 {
            out.push(json!({"role": "user", "content": ask, "images": [image]}));
        } else {
            out.push(json!({"role": "user", "content": ask}));
        }
        out.push(json!({"role": "assistant", "content": answer}));
    }
    out
}

/// The picture as a data URL for the page's preview.
pub fn data_url(png: &[u8]) -> String {
    format!("data:image/png;base64,{}", crate::base64(png))
}

#[cfg(test)]
mod tests;
