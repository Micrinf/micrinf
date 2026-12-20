//! The reading helper (`micrinf-app --read-documents`) as a process: what it returns, and what the lock keeps it from.
//! The lock tests are macOS only (`sandbox_init`); elsewhere the helper must say it is not supported.
#![allow(clippy::unwrap_used)]
#[path = "../src/ocr/helper/frames.rs"]
mod frames;
#[path = "../src/ocr/helper/lock.rs"]
mod lock;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use frames::{decode, Frame, Tag};

const A: &str = "aaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbb";

fn make_home(name: &str) -> PathBuf {
    let home = std::env::temp_dir().join(format!("micrinf-helper-{}-{name}", std::process::id())).join("ocr");
    let _ = std::fs::remove_dir_all(home.parent().unwrap());
    for id in [A, B] {
        let d = home.join("docs").join(id);
        std::fs::create_dir_all(d.join("imgs")).unwrap();
        std::fs::write(d.join("document.md"), format!("# doc {id}")).unwrap();
        std::fs::write(d.join("document.json"), "{\"pages\":[]}").unwrap();
        std::fs::write(d.join("imgs/p1.png"), format!("png {id}")).unwrap();
    }
    std::fs::write(home.join("index.json"), "secret index").unwrap();
    std::fs::write(home.join("secret.txt"), "outside").unwrap();
    home
}

/// Runs the real binary as the helper; `(exit ok, stdout, stderr)`.
fn helper(request: serde_json::Value) -> (bool, Vec<u8>, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_micrinf-app"))
        .arg("--read-documents")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(request.to_string().as_bytes()).unwrap();
    let o = c.wait_with_output().unwrap();
    (o.status.success(), o.stdout, String::from_utf8_lossy(&o.stderr).into_owned())
}

fn frames_of(home: &Path, load: &[&str], pictures: &[(&str, &str)]) -> Vec<Frame> {
    let (ok, out, err) = helper(serde_json::json!({"home": home, "load": load, "pictures": pictures}));
    assert!(ok, "helper failed: {err}");
    decode(&out).unwrap()
}

#[cfg(target_os = "macos")]
#[test]
fn the_helper_returns_what_is_asked_and_nothing_else() {
    let home = make_home("ok");
    let f = frames_of(&home, &[A], &[(B, "p1.png")]);
    let text = |tag: Tag, id: &str| {
        f.iter().find(|x| x.tag == tag && x.id == id).map(|x| String::from_utf8(x.payload.clone()).unwrap())
    };
    assert_eq!(text(Tag::Markdown, A).as_deref(), Some("# doc aaaaaaaaaaaa"));
    assert_eq!(text(Tag::Json, A).as_deref(), Some("{\"pages\":[]}"));
    assert!(f.iter().any(|x| x.tag == Tag::Picture && x.id == A && x.name == "p1.png"));
    assert_eq!(text(Tag::PictureBytes, B).as_deref(), Some("png bbbbbbbbbbbb"));
    assert!(text(Tag::Markdown, B).is_none(), "B was asked for a picture only, not for its text");
    let all = String::from_utf8_lossy(&f.iter().flat_map(|x| x.payload.clone()).collect::<Vec<u8>>()).into_owned();
    assert!(!all.contains("secret index") && !all.contains("outside"));
}

#[cfg(target_os = "macos")]
#[test]
fn a_home_with_a_space_a_quote_a_backslash_and_korean_letters_works() {
    let base = std::env::temp_dir().join(format!("micrinf-helper-{}-odd", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let home = base.join("내 \"문서\" a\\b (1)").join("ocr");
    let d = home.join("docs").join(A);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("document.md"), "안녕").unwrap();
    std::fs::write(d.join("document.json"), "{}").unwrap();
    let f = frames_of(&home, &[A], &[]);
    let md = f.iter().find(|x| x.tag == Tag::Markdown).unwrap();
    assert_eq!(String::from_utf8(md.payload.clone()).unwrap(), "안녕");
}

#[cfg(target_os = "macos")]
#[test]
fn a_lock_that_cannot_be_written_gives_an_error_and_no_text() {
    // a line break cannot be written into the lock's profile: refused, nothing is read
    let base = std::env::temp_dir().join(format!("micrinf-helper-{}-nl", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let home = base.join("a\nb").join("ocr");
    let d = home.join("docs").join(A);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("document.md"), "text that must not come out").unwrap();
    std::fs::write(d.join("document.json"), "{}").unwrap();
    let (ok, out, err) = helper(serde_json::json!({"home": home, "load": [A], "pictures": []}));
    assert!(!ok && out.is_empty(), "no output, a failure");
    assert!(err.contains("cannot be written into the lock"), "{err}");
}

#[test]
fn requests_that_name_something_else_than_documents_are_refused() {
    let home = make_home("bad");
    for req in [
        serde_json::json!({"home": home, "load": ["../.."], "pictures": []}),
        serde_json::json!({"home": home, "load": [], "pictures": [[A, "../document.md"]]}),
        serde_json::json!({"home": home, "load": [], "pictures": [[A, "x.txt"]]}),
        serde_json::json!({"home": home, "load": ["aaaaaaaaaaaa/"], "pictures": []}),
    ] {
        let (ok, out, _) = helper(req.clone());
        assert!(!ok && out.is_empty(), "{req}");
    }
    let (ok, out, _) = helper(serde_json::json!("not a request"));
    assert!(!ok && out.is_empty());
}

#[test]
fn the_frame_decoder_refuses_what_is_wrong() {
    let good = [frames::MAGIC.to_vec(), frames::encode_end()].concat();
    assert_eq!(decode(&good).unwrap(), vec![]);
    assert!(decode(b"").is_err());
    assert!(decode(b"XXXX").is_err());
    assert!(decode(&good[..good.len() - 1]).is_err(), "cut off");
    assert!(decode(&[good.clone(), vec![0]].concat()).is_err(), "bytes after the end");
    assert!(decode(frames::MAGIC).is_err(), "no end");
    let mut bad_tag = frames::MAGIC.to_vec();
    bad_tag.push(99);
    bad_tag.extend_from_slice(&[0; 40]);
    assert!(decode(&bad_tag).is_err());
    // a payload length larger than the limit, and than what is there
    let mut big = frames::MAGIC.to_vec();
    big.push(Tag::Markdown as u8);
    big.extend_from_slice(b"aaaaaaaaaaaa");
    big.extend_from_slice(&0u16.to_le_bytes());
    big.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode(&big).is_err());
    // an id that is not hex (a path)
    let mut enc = frames::MAGIC.to_vec();
    enc.push(Tag::Markdown as u8);
    enc.extend_from_slice(b"../../x/../..");
    enc.truncate(4 + 1 + 12);
    enc.extend_from_slice(&0u16.to_le_bytes());
    enc.extend_from_slice(&0u64.to_le_bytes());
    enc.extend_from_slice(&frames::encode_end());
    assert!(decode(&enc).is_err());
}

#[test]
fn the_profile_quotes_what_it_must_and_refuses_the_rest() {
    let q = |s: &str| lock::quote(Path::new(s));
    assert_eq!(q("/a/b").unwrap(), "\"/a/b\"");
    assert_eq!(q("/a \"b\"\\c").unwrap(), "\"/a \\\"b\\\"\\\\c\"");
    assert_eq!(q("/내 문서").unwrap(), "\"/내 문서\"");
    assert!(q("/a\nb").is_err() && q("/a\0b").is_err() && q("relative").is_err());
    use std::os::unix::ffi::OsStrExt;
    assert!(lock::quote(Path::new(std::ffi::OsStr::from_bytes(b"/a\xffb"))).is_err(), "not UTF-8");
}

// ---- the lock itself: the test binary runs itself, locks, and tries things (macOS)

#[cfg(target_os = "macos")]
#[test]
fn what_a_locked_process_can_do() {
    let Ok(dir) = std::env::var("MDH_PROBE_DIR") else {
        // the parent: make the folders and run this test again, locked
        let home = make_home("lock").canonicalize().unwrap();
        std::os::unix::fs::symlink(home.join("secret.txt"), home.join("docs").join(A).join("link.md")).unwrap();
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "what_a_locked_process_can_do", "--nocapture", "--test-threads=1"])
            .env("MDH_PROBE_DIR", &home)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let got =
            |k: &str| text.lines().find_map(|l| l.split_once(&format!("PROBE {k}: ")).map(|x| x.1.trim().to_string()));
        assert_eq!(got("lock").as_deref(), Some("set"), "{text}{}", String::from_utf8_lossy(&out.stderr));
        for (name, want) in [
            ("a file of the document that is ON", "allowed"),
            ("a picture of the document that is ON", "allowed"),
            ("a document that is OFF", "refused"),
            ("a file outside", "refused"),
            ("a link in the document to a file outside", "refused"),
            ("a path with ../ to a file outside", "refused"),
            ("this program's own file", "refused"),
            ("writing in the document's folder", "refused"),
            ("writing a new file there", "refused"),
            ("a network connection", "refused"),
            ("starting a program", "refused"),
        ] {
            assert_eq!(got(name).as_deref(), Some(want), "{name}\n{text}");
        }
        return;
    };
    let home = PathBuf::from(dir);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let exe = std::env::current_exe().unwrap();
    let docs = home.join("docs");
    let profile = lock::profile(&docs, &[docs.join(A)]).unwrap();
    lock::apply(&profile).unwrap();
    println!("PROBE lock: set");
    let res = |name: &str, ok: bool| println!("PROBE {name}: {}", if ok { "allowed" } else { "refused" });
    res("a file of the document that is ON", std::fs::read_to_string(docs.join(A).join("document.md")).is_ok());
    res("a picture of the document that is ON", std::fs::read(docs.join(A).join("imgs/p1.png")).is_ok());
    res("a document that is OFF", std::fs::read_to_string(docs.join(B).join("document.md")).is_ok());
    res("a file outside", std::fs::read_to_string(home.join("secret.txt")).is_ok());
    res("a link in the document to a file outside", std::fs::read_to_string(docs.join(A).join("link.md")).is_ok());
    res("a path with ../ to a file outside", std::fs::read_to_string(docs.join(A).join("../../secret.txt")).is_ok());
    res("this program's own file", std::fs::File::open(&exe).is_ok());
    res(
        "writing in the document's folder",
        std::fs::OpenOptions::new().append(true).open(docs.join(A).join("document.md")).is_ok(),
    );
    res("writing a new file there", std::fs::write(docs.join(A).join("new.md"), "x").is_ok());
    res("a network connection", std::net::TcpStream::connect(("127.0.0.1", port)).is_ok());
    res("starting a program", Command::new("/bin/echo").output().is_ok());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn elsewhere_the_helper_says_it_is_not_supported() {
    let home = make_home("linux");
    let (ok, out, err) = helper(serde_json::json!({"home": home, "load": [A], "pictures": []}));
    assert!(!ok && out.is_empty() && err.contains("not supported"), "{err}");
}

/// A measurement (`-- --ignored --nocapture`): the time of one run with 1, 10 and 50 documents of about 200 KB each.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "a measurement"]
fn time_of_a_run() {
    for n in [1usize, 10, 50] {
        let home = std::env::temp_dir().join(format!("micrinf-helper-time-{n}")).join("ocr");
        let _ = std::fs::remove_dir_all(home.parent().unwrap());
        let mut ids = vec![];
        for i in 0..n {
            let id = format!("{i:012x}");
            let d = home.join("docs").join(&id);
            std::fs::create_dir_all(d.join("imgs")).unwrap();
            std::fs::write(d.join("document.md"), "x".repeat(200_000)).unwrap();
            std::fs::write(
                d.join("document.json"),
                format!("{{\"pages\":[{}]}}", "{\"regions\":[]},".repeat(10) + "{\"regions\":[]}"),
            )
            .unwrap();
            ids.push(id);
        }
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let mut t = vec![];
        for _ in 0..5 {
            let s = std::time::Instant::now();
            let f = frames_of(&home, &ids, &[]);
            t.push(s.elapsed().as_secs_f64() * 1000.0);
            assert!(f.iter().filter(|x| x.tag == Tag::Markdown).count() == n);
        }
        println!("{n} documents: {:?} ms", t.iter().map(|x| x.round()).collect::<Vec<_>>());
    }
}
