//! The one place that opens a file of a document. What the app reads of a document is `document.md`, `document.json`
//! and a picture `imgs/<name>` (the review also `pages/<name>`) in `docs/<id>/` of the OCR home, and nothing else: never
//! the original file the entry's `path` names, `index.json`, chats, settings or the rest of the home. A document is named
//! by its id only (12 hex digits). A model's tool call never gets here: the app loads the documents that are ON itself
//! before the request ([`super::chatdocs`]), and the tools work on that copy in memory.
//!
//! How a file is opened (what protects against a link or a swap):
//! - every folder on the way (`docs`, `<id>`, `imgs`) must be a real folder, not a symbolic link (`lstat`), and the file
//!   is opened with `O_NOFOLLOW`;
//! - the OPENED file is then examined (`fstat`): a regular file, not larger than the limit, with a link count of 1 (a hard
//!   link cannot be told from its path, so a file with another name elsewhere is refused; the files the CLI writes are never
//!   linked, so no normal document is affected);
//! - on macOS the path the kernel resolved for the opened file (`F_GETPATH`) must be exactly the expected one, which also
//!   catches a folder that was swapped for a link between the check and the open.
//!
//! The OCR home itself is the user's own setting and may be a link; it is resolved once, when the sandbox is made.
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use super::valid_id;

/// `O_NOFOLLOW` (macOS and Linux differ).
#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x0100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: i32 = 0o400000;
/// `O_NONBLOCK`: opening a FIFO or a device must not wait for ever (it is refused as not a regular file afterwards).
#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x0004;
#[cfg(not(target_os = "macos"))]
const O_NONBLOCK: i32 = 0o4000;

pub const MAX_TEXT: u64 = 64 << 20;
pub const MAX_IMAGE: u64 = 24 << 20;
/// Pictures listed for one document (more are not offered to the chat).
const MAX_PICTURES: usize = 400;

/// The files of a document that can be read as text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Text {
    Markdown,
    Json,
}

/// The folders pictures are read from: `imgs/` for the chat and the review, `pages/` for the review only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pictures {
    Imgs,
    Pages,
}

#[derive(Clone, Debug)]
pub struct Sandbox {
    root: PathBuf,
}

/// A picture's file name: plain characters, not hidden, a picture's extension; its media type.
pub fn picture_name(name: &str) -> Option<&'static str> {
    let ok = !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b));
    if !ok {
        return None;
    }
    match name.rsplit_once('.')?.1.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => Some("image/jpeg"),
        "png" => Some("image/png"),
        _ => None,
    }
}

impl Sandbox {
    /// The sandbox of the OCR home `home` (which must exist).
    pub fn new(home: &Path) -> Result<Sandbox, String> {
        let root = home.canonicalize().map_err(|e| format!("cannot open {}: {e}", home.display()))?;
        Ok(Sandbox { root })
    }

    /// The OCR home as it was resolved when the sandbox was made.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn is_real_dir(p: &Path) -> bool {
        p.symlink_metadata().is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink())
    }

    /// The folder `docs/<id>[/<dir>]`, every step a real folder.
    fn folder(&self, id: &str, dir: &str) -> Result<PathBuf, String> {
        if !valid_id(id) {
            return Err("not a document id".into());
        }
        let docs = self.root.join("docs");
        let doc = docs.join(id);
        let mut steps = vec![docs, doc.clone()];
        let mut folder = doc;
        if !dir.is_empty() {
            folder.push(dir);
            steps.push(folder.clone());
        }
        if !steps.iter().all(|s| Self::is_real_dir(s)) {
            return Err("the document is not there".into());
        }
        Ok(folder)
    }

    /// Opens `docs/<id>/<dir>/<name>` (`dir` empty: in the document's folder) and checks it as described above.
    fn open(&self, id: &str, dir: &str, name: &str, limit: u64) -> Result<File, String> {
        let path = self.folder(id, dir)?.join(name);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(&path)
            .map_err(|e| format!("cannot read {name}: {e}"))?;
        let meta = file.metadata().map_err(|e| format!("cannot read {name}: {e}"))?;
        if !meta.is_file() {
            return Err(format!("{name} is not a regular file"));
        }
        if meta.nlink() > 1 {
            return Err(format!("{name} has another name elsewhere (a hard link) and is not read"));
        }
        if meta.len() > limit {
            return Err(format!("{name} is too large to read"));
        }
        // (on macOS a path that cannot be resolved is a refusal: the check never silently passes)
        #[cfg(target_os = "macos")]
        if real_path(&file).as_deref() != Some(path.as_path()) {
            return Err(format!("{name} is not where it should be, or its place cannot be checked"));
        }
        Ok(file)
    }

    fn read_all(file: File, limit: u64) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        file.take(limit + 1).read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() as u64 > limit {
            return Err("the file is too large to read".into());
        }
        Ok(buf)
    }

    /// `document.md` or `document.json` of the document `id`.
    pub fn read_text(&self, id: &str, which: Text) -> Result<String, String> {
        let name = if which == Text::Markdown { "document.md" } else { "document.json" };
        let bytes = Self::read_all(self.open(id, "", name, MAX_TEXT)?, MAX_TEXT)?;
        String::from_utf8(bytes).map_err(|_| format!("{name} is not UTF-8 text"))
    }

    /// A picture of the document `id`: `(mime, bytes)`.
    pub fn read_picture(&self, id: &str, from: Pictures, name: &str) -> Result<(&'static str, Vec<u8>), String> {
        let mime = picture_name(name).ok_or_else(|| format!("not a picture of the document: {name:?}"))?;
        let dir = if from == Pictures::Imgs { "imgs" } else { "pages" };
        Ok((mime, Self::read_all(self.open(id, dir, name, MAX_IMAGE)?, MAX_IMAGE)?))
    }

    /// The usable pictures of the document `id`: regular files directly in `imgs/` with a plain name, a picture's
    /// extension, one link and a size within the limit, sorted by name. What is not usable is not listed.
    pub fn list_pictures(&self, id: &str) -> Vec<String> {
        let Ok(folder) = self.folder(id, "imgs") else { return vec![] };
        let Ok(rd) = std::fs::read_dir(&folder) else { return vec![] };
        let mut names: Vec<String> = rd
            .filter_map(Result::ok)
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| picture_name(n).is_some())
            .filter(|n| self.open(id, "imgs", n, MAX_IMAGE).is_ok())
            .collect();
        names.sort();
        names.truncate(MAX_PICTURES);
        names
    }
}

/// The path the kernel resolved for an open file (macOS `F_GETPATH`); elsewhere it is not known.
#[cfg(target_os = "macos")]
fn real_path(file: &File) -> Option<PathBuf> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_GETPATH: i32 = 50;
    let mut buf = [0u8; 1024];
    // SAFETY: F_GETPATH writes a NUL-terminated path of at most MAXPATHLEN (1024) bytes into the buffer.
    let r = unsafe { fcntl(file.as_raw_fd(), F_GETPATH, buf.as_mut_ptr()) };
    if r == -1 {
        return None;
    }
    let n = buf.iter().position(|&b| b == 0)?;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(&buf[..n])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    const ID: &str = "aaaaaaaaaaaa";

    fn home(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-sandbox-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let doc = d.join("docs").join(ID);
        std::fs::create_dir_all(doc.join("imgs")).unwrap();
        std::fs::create_dir_all(doc.join("pages")).unwrap();
        std::fs::write(doc.join("document.md"), "# hi").unwrap();
        std::fs::write(doc.join("document.json"), "{}").unwrap();
        std::fs::write(doc.join("imgs/p1.jpg"), b"jpeg").unwrap();
        std::fs::write(doc.join("pages/p0001.jpg"), b"page").unwrap();
        std::fs::write(d.join("index.json"), "secret index").unwrap();
        std::fs::write(d.join("secret.txt"), "outside").unwrap();
        d
    }

    #[test]
    fn the_three_files_of_a_document_are_read() {
        let s = Sandbox::new(&home("ok")).unwrap();
        assert_eq!(s.read_text(ID, Text::Markdown).unwrap(), "# hi");
        assert_eq!(s.read_text(ID, Text::Json).unwrap(), "{}");
        assert_eq!(s.read_picture(ID, Pictures::Imgs, "p1.jpg").unwrap(), ("image/jpeg", b"jpeg".to_vec()));
        assert_eq!(s.read_picture(ID, Pictures::Pages, "p0001.jpg").unwrap().1, b"page");
        assert_eq!(s.list_pictures(ID), ["p1.jpg"]);
    }

    #[test]
    fn ids_and_names_that_are_paths_are_refused() {
        let s = Sandbox::new(&home("trav")).unwrap();
        for id in [
            "..",
            "../..",
            "../docs/aaaaaaaaaaaa",
            "/etc",
            "aaaaaaaaaaa",
            "AAAAAAAAAAAA",
            "aaaaaaaaaaaa/",
            "http://x",
            "aaaaaaaaaaaa/../..",
            "",
        ] {
            assert!(s.read_text(id, Text::Markdown).is_err(), "{id}");
            assert!(s.read_picture(id, Pictures::Imgs, "p1.jpg").is_err(), "{id}");
            assert!(s.list_pictures(id).is_empty(), "{id}");
        }
        for name in [
            "../document.md",
            "../../secret.txt",
            "/etc/passwd",
            "imgs/p1.jpg",
            "..",
            ".hidden.jpg",
            "p1.jpg/",
            "p1.txt",
            "p1",
            "a b.jpg",
            "file:p1.jpg",
            "p1.jpg\0",
            "http://x/p.png",
            "..\\p.png",
        ] {
            assert!(s.read_picture(ID, Pictures::Imgs, name).is_err(), "{name}");
        }
    }

    #[test]
    fn a_symlinked_folder_or_file_is_not_followed() {
        let h = home("links");
        let s = Sandbox::new(&h).unwrap();
        let doc = h.join("docs").join(ID);
        symlink(h.join("secret.txt"), doc.join("imgs/evil.jpg")).unwrap();
        assert!(s.read_picture(ID, Pictures::Imgs, "evil.jpg").is_err());
        assert_eq!(s.list_pictures(ID), ["p1.jpg"], "a linked file is not listed");
        std::fs::remove_file(doc.join("document.md")).unwrap();
        symlink(h.join("index.json"), doc.join("document.md")).unwrap();
        assert!(s.read_text(ID, Text::Markdown).is_err());
        // imgs/ is a link to a folder outside
        let out = h.join("outside");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("x.jpg"), b"outside picture").unwrap();
        std::fs::remove_dir_all(doc.join("imgs")).unwrap();
        symlink(&out, doc.join("imgs")).unwrap();
        assert!(s.read_picture(ID, Pictures::Imgs, "x.jpg").is_err());
        assert!(s.list_pictures(ID).is_empty());
        // the document's folder is a link to a folder outside
        std::fs::write(out.join("document.md"), "outside text").unwrap();
        symlink(&out, h.join("docs/bbbbbbbbbbbb")).unwrap();
        assert!(s.read_text("bbbbbbbbbbbb", Text::Markdown).is_err());
        // docs/ itself a link
        let h2 = home("links2");
        let moved = h2.join("realdocs");
        std::fs::rename(h2.join("docs"), &moved).unwrap();
        symlink(&moved, h2.join("docs")).unwrap();
        assert!(Sandbox::new(&h2).unwrap().read_text(ID, Text::Markdown).is_err());
    }

    #[test]
    fn a_home_that_is_a_link_is_the_users_own_choice_and_works() {
        let h = home("homelink");
        let l = std::env::temp_dir().join(format!("micrinf-sandbox-{}-homelink-l", std::process::id()));
        let _ = std::fs::remove_file(&l);
        symlink(&h, &l).unwrap();
        assert_eq!(Sandbox::new(&l).unwrap().read_text(ID, Text::Markdown).unwrap(), "# hi");
    }

    #[test]
    fn hard_links_directories_and_big_files_are_refused() {
        let h = home("hard");
        let s = Sandbox::new(&h).unwrap();
        let doc = h.join("docs").join(ID);
        std::fs::hard_link(h.join("secret.txt"), doc.join("imgs/h.jpg")).unwrap();
        let e = s.read_picture(ID, Pictures::Imgs, "h.jpg").unwrap_err();
        assert!(e.contains("hard link"), "{e}");
        std::fs::create_dir(doc.join("imgs/dir.jpg")).unwrap();
        assert!(s.read_picture(ID, Pictures::Imgs, "dir.jpg").is_err());
        // a file over the limit (a sparse file: no disk is used)
        std::fs::File::create(doc.join("imgs/big.png")).unwrap().set_len(MAX_IMAGE + 1).unwrap();
        assert!(s.read_picture(ID, Pictures::Imgs, "big.png").unwrap_err().contains("too large"));
        assert_eq!(s.list_pictures(ID), ["p1.jpg"], "only the usable pictures are listed");
        std::fs::File::create(doc.join("document.md")).unwrap().set_len(MAX_TEXT + 1).unwrap();
        assert!(s.read_text(ID, Text::Markdown).unwrap_err().contains("too large"));
        std::fs::write(doc.join("document.json"), [0xff, 0xfe]).unwrap();
        assert!(s.read_text(ID, Text::Json).is_err());
    }

    /// Runs `f` on another thread; fails the test instead of hanging when it does not return in 10 s.
    fn within_10s<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("the read hung")
    }

    #[test]
    fn a_fifo_instead_of_a_file_is_refused_and_never_blocks() {
        let h = home("fifo");
        let doc = h.join("docs").join(ID);
        std::fs::remove_file(doc.join("document.md")).unwrap();
        for p in [doc.join("document.md"), doc.join("imgs/x.jpg")] {
            assert!(std::process::Command::new("mkfifo").arg(&p).status().unwrap().success());
        }
        let s = Sandbox::new(&h).unwrap();
        let (a, b, l) = within_10s(move || {
            (s.read_text(ID, Text::Markdown), s.read_picture(ID, Pictures::Imgs, "x.jpg"), s.list_pictures(ID))
        });
        assert!(a.unwrap_err().contains("not a regular file"));
        assert!(b.is_err());
        assert_eq!(l, ["p1.jpg"]);
    }

    #[test]
    fn a_missing_document_and_other_files_are_not_readable() {
        let h = home("missing");
        let s = Sandbox::new(&h).unwrap();
        assert!(s.read_text("cccccccccccc", Text::Markdown).is_err());
        // (the API names only document.md, document.json and pictures: meta.json, the original path and index.json have no way in)
        assert_eq!(picture_name("meta.json"), None);
        assert!(Sandbox::new(&h.join("nothing")).is_err());
    }
}
