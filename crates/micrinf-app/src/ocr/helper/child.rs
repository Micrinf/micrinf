//! The reading helper: the app's own binary started with `--read-documents`. It reads one request from stdin, locks itself
//! (see [`super::lock`]), proves the lock, reads the documents that were asked for through [`super::super::sandbox`] and
//! writes frames ([`super::frames`]) to stdout. It has no way to ask for more: the request is all it ever gets.
use std::io::{Read, Write};
use std::path::PathBuf;

use serde::Deserialize;

use super::frames::{encode, Frame, Tag, MAGIC};
use super::lock;
use crate::ocr::sandbox::{picture_name, Pictures, Sandbox, Text};
use crate::ocr::valid_id;

const MAX_REQUEST: u64 = 1 << 20;
pub const MAX_IDS: usize = 200;
pub const MAX_PICTURES: usize = 600;

#[derive(Deserialize)]
pub struct Request {
    /// The OCR home.
    pub home: String,
    /// The documents whose text (and list of pictures) is wanted.
    #[serde(default)]
    pub load: Vec<String>,
    /// Pictures wanted: `[id, name]`.
    #[serde(default)]
    pub pictures: Vec<(String, String)>,
}

/// Closes every file the process inherited beyond stdin, stdout and stderr.
fn close_inherited() {
    extern "C" {
        fn close(fd: i32) -> i32;
    }
    for fd in 3..1024 {
        // SAFETY: closing a descriptor number this process may not have is harmless (EBADF); nothing else uses them yet.
        unsafe { close(fd) };
    }
}

fn fail(msg: &str) -> i32 {
    eprintln!("{msg}");
    2
}

pub fn main() -> i32 {
    close_inherited();
    let mut raw = Vec::new();
    if std::io::stdin().take(MAX_REQUEST + 1).read_to_end(&mut raw).is_err() || raw.len() as u64 > MAX_REQUEST {
        return fail("no request");
    }
    let Ok(req) = serde_json::from_slice::<Request>(&raw) else { return fail("the request is not understood") };
    if req.load.len() > MAX_IDS || req.pictures.len() > MAX_PICTURES {
        return fail("the request is too large");
    }
    if !req.load.iter().chain(req.pictures.iter().map(|p| &p.0)).all(|i| valid_id(i))
        || !req.pictures.iter().all(|p| picture_name(&p.1).is_some())
    {
        return fail("the request names something that is not a document or a picture");
    }
    // everything that needs to look outside the documents happens before the lock
    let Ok(sb) = Sandbox::new(&PathBuf::from(&req.home)) else { return fail("the documents' folder cannot be opened") };
    let docs = sb.root().join("docs");
    let mut wanted: Vec<&String> = req.load.iter().chain(req.pictures.iter().map(|p| &p.0)).collect();
    wanted.sort();
    wanted.dedup();
    let folders: Vec<PathBuf> = wanted.iter().map(|i| docs.join(i)).filter(|f| Sandbox::is_real_dir(f)).collect();
    let exe = std::env::current_exe().and_then(|e| e.canonicalize());
    let profile = match lock::profile(&docs, &folders) {
        Ok(p) => p,
        Err(e) => return fail(&e),
    };
    if let Err(e) = lock::apply(&profile) {
        return fail(&e);
    }
    // the lock is proved: what is surely there but outside must not open
    let outside =
        [exe.ok(), Some(PathBuf::from("/etc/hosts")), Some(sb.root().join("index.json")), Some(PathBuf::from("/"))];
    for p in outside.iter().flatten() {
        if std::fs::File::open(p).is_ok() {
            return fail("the lock does not hold");
        }
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut ok = out.write_all(MAGIC);
    let mut put = |tag, id: &str, name: &str, payload: Vec<u8>| {
        out.write_all(&encode(&Frame { tag, id: id.into(), name: name.into(), payload }))
    };
    for id in &req.load {
        for (tag, which, what) in [(Tag::Json, Text::Json, "json"), (Tag::Markdown, Text::Markdown, "markdown")] {
            ok = ok.and_then(|_| match sb.read_text(id, which) {
                Ok(t) => put(tag, id, "", t.into_bytes()),
                Err(e) => put(Tag::Failed, id, what, e.into_bytes()),
            });
        }
        for name in sb.list_pictures(id) {
            ok = ok.and_then(|_| put(Tag::Picture, id, &name, vec![]));
        }
    }
    for (id, name) in &req.pictures {
        ok = ok.and_then(|_| match sb.read_picture(id, Pictures::Imgs, name) {
            Ok((_, bytes)) => put(Tag::PictureBytes, id, name, bytes),
            Err(e) => put(Tag::Failed, id, name, e.into_bytes()),
        });
    }
    let end = ok.and_then(|_| put(Tag::End, "", "", vec![]));
    match end.and_then(|_| out.flush()) {
        Ok(()) => 0,
        Err(_) => 3,
    }
}
