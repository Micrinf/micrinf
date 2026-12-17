use std::os::unix::fs::PermissionsExt;

use super::*;

/// A PNG header of `w` x `h` pixels (enough for `png_size`, the rest is not read).
fn png(w: u32, h: u32) -> Vec<u8> {
    let mut b = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
    b.extend(w.to_be_bytes());
    b.extend(h.to_be_bytes());
    b.extend([8, 6, 0, 0, 0]);
    b
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("micrinf-capture-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A fake `screencapture`: a script that gets `-i -x <file>` and runs `body` with `$3` the file.
fn tool(dir: &Path, body: &str) -> PathBuf {
    let p = dir.join("tool.sh");
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

fn left_over(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()
}

#[test]
fn the_temporary_file_is_private_and_goes_away() {
    let dir = scratch("private");
    let f = TempFile::create(&dir).unwrap();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(f.path()), 0o600);
    assert!(f.path().starts_with(&dir));
    drop(f);
    assert!(left_over(&dir).is_empty());
    // the app's folder is for the person alone
    let p = private_dir().unwrap();
    assert_eq!(mode(&p), 0o700);
    // left-overs of a crashed capture are removed when the next starts
    std::fs::write(dir.join("cap-1-2.png"), b"old").unwrap();
    let _keep = TempFile::create(&dir).unwrap();
    assert_eq!(left_over(&dir).len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_picture_is_read_and_the_file_deleted() {
    let dir = scratch("ok");
    let png_bytes = png(640, 480);
    std::fs::write(dir.join("png.bin"), &png_bytes).unwrap();
    let t = tool(&dir, &format!("cp '{}' \"$3\"", dir.join("png.bin").display()));
    let work = scratch("ok-work");
    assert_eq!(take_picture(&t, &work), Ok(Taken::Picture(png_bytes)));
    assert!(left_over(&work).is_empty(), "{:?}", left_over(&work));
    // the tool was given the arguments of the area picker and a file in the folder
    let t = tool(
        &dir,
        "[ \"$1 $2\" = '-i -x' ] && case \"$3\" in */cap-*.png) cp \"$(dirname \"$0\")/png.bin\" \"$3\";; esac",
    );
    assert!(matches!(take_picture(&t, &work), Ok(Taken::Picture(_))));
    assert!(left_over(&work).is_empty());
}

#[test]
fn a_cancel_opens_nothing_and_leaves_no_file() {
    let dir = scratch("cancel");
    let work = scratch("cancel-work");
    // Esc: the tool writes nothing and exits 0 (or 1)
    for body in ["exit 0", "exit 1"] {
        assert_eq!(take_picture(&tool(&dir, body), &work), Ok(Taken::Cancelled), "{body}");
        assert!(left_over(&work).is_empty());
    }
}

#[test]
fn errors_leave_no_file_either() {
    let dir = scratch("error");
    let work = scratch("error-work");
    // a failing tool that left something behind
    let t = tool(&dir, "echo junk > \"$3\"; exit 2");
    assert!(take_picture(&t, &work).is_err());
    assert!(left_over(&work).is_empty());
    // a file that is no PNG
    let t = tool(&dir, "echo junk > \"$3\"");
    assert!(take_picture(&t, &work).unwrap_err().contains("PNG"));
    assert!(left_over(&work).is_empty());
    // no such tool
    assert!(take_picture(&dir.join("missing"), &work).is_err());
    assert!(left_over(&work).is_empty());
    // no such folder
    assert!(take_picture(&tool(&dir, "exit 0"), &work.join("nope")).is_err());
}

#[test]
fn png_headers() {
    assert_eq!(png_size(&png(3024, 1964)), Some((3024, 1964)));
    assert_eq!(png_size(&png(0, 5)), None);
    assert_eq!(png_size(b"GIF89a................................"), None);
    assert_eq!(png_size(&png(1, 1)[..20]), None);
}

#[test]
fn one_capture_at_a_time() {
    let gate = OneAtATime::default();
    let first = gate.start().expect("the first starts");
    assert!(gate.start().is_none(), "a second press while the area is chosen starts nothing");
    drop(first);
    assert!(gate.start().is_some(), "after it ended the next can start");
}

#[test]
fn the_file_name() {
    assert_eq!(file_name("ko", (2026, 12, 18, 0, 55)), "Micrinf 캡처 2026-12-18 00.55.png");
    assert_eq!(file_name("en", (2026, 1, 5, 14, 3)), "Micrinf Capture 2026-01-05 14.03.png");
    assert_eq!(parse_date("2026 12 18 00 55\n"), Some((2026, 12, 18, 0, 55)));
    assert_eq!(parse_date("2026 13 18 00 55"), None);
    assert_eq!(parse_date("2026 12"), None);
    assert!(parse_date("").is_none());
}

#[test]
fn the_save_dialog_starts_where_it_left_off() {
    let home = scratch("home");
    // nothing remembered, no Pictures or Desktop: the home folder
    assert_eq!(start_dir("", &home), home);
    std::fs::create_dir(home.join("Desktop")).unwrap();
    assert_eq!(start_dir("", &home), home.join("Desktop"));
    std::fs::create_dir(home.join("Pictures")).unwrap();
    assert_eq!(start_dir("", &home), home.join("Pictures"));
    let last = home.join("Shots");
    std::fs::create_dir(&last).unwrap();
    assert_eq!(start_dir(last.to_str().unwrap(), &home), last);
    // a folder that is gone, or a relative one, is not used
    assert_eq!(start_dir(home.join("gone").to_str().unwrap(), &home), home.join("Pictures"));
    assert_eq!(start_dir("Shots", &home), home.join("Pictures"));
}

#[test]
fn saving_writes_the_original_picture() {
    let dir = scratch("save");
    let bytes = png(10, 10);
    let at = write_png(&dir.join("shot"), &bytes).unwrap();
    assert_eq!(at, dir.join("shot.png"));
    assert_eq!(std::fs::read(&at).unwrap(), bytes);
    let at = write_png(&dir.join("A.PNG"), &bytes).unwrap();
    assert_eq!(at, dir.join("A.PNG"));
    assert!(write_png(&dir.join("no/such/dir/x.png"), &bytes).is_err());
    // a name without .png never replaces a file that has the name with it; the dialog's own choice may be replaced
    std::fs::write(dir.join("keep.png"), b"mine").unwrap();
    let e = write_png(&dir.join("keep"), &bytes).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(dir.join("keep.png")).unwrap(), b"mine");
    assert!(write_png(&dir.join("keep.png"), &bytes).is_ok());
}

#[test]
fn a_request_is_its_text() {
    assert_eq!(request_of(&json!({"request": "  이게 뭐야  "})).as_deref(), Some("이게 뭐야"));
    // a button's number means nothing: the text of a button that was edited or removed meanwhile stays what it was
    assert_eq!(request_of(&json!({"index": 0})), None);
    assert_eq!(request_of(&json!({"request": " "})), None);
    assert_eq!(request_of(&json!({"request": "가".repeat(2001)})), None);
}

#[test]
fn the_built_in_buttons_of_the_capture_panel() {
    use crate::quick::{buttons, default_actions, Kind};
    let names = |lang| buttons(Kind::Capture, &default_actions(Kind::Capture), lang);
    assert_eq!(names("en").iter().map(|b| b.0.as_str()).collect::<Vec<_>>(), ["Translate", "Explain", "Extract text"]);
    assert_eq!(names("ko").iter().map(|b| b.0.as_str()).collect::<Vec<_>>(), ["번역", "설명", "글자 추출"]);
    // extract: the text as written, line breaks kept, nothing added
    let extract = &names("en")[2].1;
    assert!(
        extract.contains("exactly as it is written")
            && extract.contains("line breaks")
            && extract.contains("no explanation")
    );
    let extract = &names("ko")[2].1;
    assert!(extract.contains("그대로") && extract.contains("줄바꿈") && extract.contains("덧붙이지 말고"));
}

#[test]
fn the_picture_comes_first_and_follow_ups_start_alike() {
    let image = json!({"mime": "image/png", "data": "AAAA", "w": 4, "h": 3});
    let one = messages(&[], "번역", &image, "ko");
    assert_eq!(one[0]["role"], "system");
    let parts = &one[1]["content"];
    assert_eq!((parts[0]["type"].as_str(), parts[1]["type"].as_str()), (Some("image_url"), Some("text")));
    assert_eq!(parts[0]["image_url"]["url"], "data:image/png;base64,AAAA");
    assert_eq!(parts[1]["text"], "번역");
    // a second question: the same messages up to the answer, then only text
    let turns = vec![("번역".to_string(), "Hello".to_string())];
    let two = messages(&turns, "더 짧게", &image, "ko");
    assert_eq!(two.as_array().unwrap().len(), 4);
    assert_eq!((&two[0], &two[1]), (&one[0], &one[1]));
    assert_eq!((&two[2]["role"], &two[2]["content"]), (&json!("assistant"), &json!("Hello")));
    assert_eq!((&two[3]["role"], &two[3]["content"]), (&json!("user"), &json!("더 짧게")));
    // the system message is in the language of the page
    assert_ne!(messages(&[], "x", &image, "en")[0], one[0]);
}

#[test]
fn the_chat_that_is_opened_holds_the_picture_once() {
    let image = json!({"mime": "image/png", "data": "AAAA", "w": 4, "h": 3});
    let turns = vec![("a".to_string(), "A".to_string()), ("b".to_string(), "B".to_string())];
    let chat = chat_messages(&turns, &image);
    assert_eq!(chat.len(), 4);
    assert_eq!(chat[0]["images"][0], image);
    assert!(chat[2].get("images").is_none());
    assert_eq!((chat[1]["role"].as_str(), chat[3]["content"].as_str()), (Some("assistant"), Some("B")));
    assert!(chat_messages(&[], &image).is_empty());
    assert_eq!(data_url(&[0xff, 0xfe]), "data:image/png;base64,//4=");
}
