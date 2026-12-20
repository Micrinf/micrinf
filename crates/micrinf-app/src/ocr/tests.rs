//! Tests of the document folder with a synthetic one made here (no real document, no model). `MICRINF_HOME` is a
//! temporary folder for the whole run, so nothing here can reach the user's own `~/.micrinf`.
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::*;

const ID: &str = "3f9a1c07b2e4";
const OTHER: &str = "0123456789ab";

/// The temporary `MICRINF_HOME` of this run (set once: tests run in threads that share the environment).
fn test_home() -> &'static Path {
    static HOME: OnceLock<PathBuf> = OnceLock::new();
    HOME.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("micrinf-ocr-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::env::set_var(micrinf_models::HOME_ENV, &d);
        d
    })
}

/// An empty OCR folder of its own for one test.
fn ocr_dir(name: &str) -> PathBuf {
    let d = test_home().join("ocr-of").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("docs")).unwrap();
    d
}

fn entry(id: &str, name: &str, created: &str, status: &str, replaced_by: Option<&str>) -> serde_json::Value {
    serde_json::json!({
        "id": id, "name": name, "path": format!("/somewhere/{name}"), "sha256": "0".repeat(64), "pages": 1,
        "bytes": 1234, "created": created, "updated": created, "status": status,
        "error": if status == "failed" { serde_json::json!("model not found") } else { serde_json::Value::Null },
        "replaced_by": replaced_by, "options": {"lm_int8": false, "chart": false, "seal": false}
    })
}

fn write_index(dir: &Path, docs: &[serde_json::Value]) {
    let v = serde_json::json!({"version": 1, "docs": docs});
    std::fs::write(dir.join("index.json"), serde_json::to_string_pretty(&v).unwrap()).unwrap();
}

/// A document folder: one page of 1000 x 1400 with a title, a text and a header left out of the Markdown.
fn make_doc(dir: &Path, id: &str) {
    let d = dir.join("docs").join(id);
    std::fs::create_dir_all(d.join("pages")).unwrap();
    std::fs::create_dir_all(d.join("imgs")).unwrap();
    // (not a real picture: the page image only has to be some bytes behind a .jpg name)
    std::fs::write(d.join("pages/p0001.jpg"), [0xff, 0xd8, 0xff, 0xd9]).unwrap();
    std::fs::write(d.join("imgs/p0001_img_in_picture_box_1_2_3_4.jpg"), [0xff, 0xd8, 0xff, 0xd9]).unwrap();
    std::fs::write(d.join("document.md"), "# Title\n\nSome text.").unwrap();
    std::fs::write(d.join("document.json"), DOCUMENT).unwrap();
}

const DOCUMENT: &str = r##"{"version": 1, "pages": [{"page": 1, "width": 1000, "height": 1400, "image": "pages/p0001.jpg",
  "regions": [
    {"id": 0, "label": "title", "score": 0.99, "bbox": [10, 20, 500, 80], "quad": [[10,20],[500,20],[500,80],[10,80]],
     "order": 1, "group_id": 0, "text": "Title", "markdown": "# Title"},
    {"id": 1, "label": "text", "score": 0.97, "bbox": [10, 100, 500, 300], "order": 2, "group_id": 1,
     "text": "Some text.", "markdown": "Some text.", "future_field": true},
    {"id": 2, "label": "header", "score": 0.5, "bbox": [0, 0, 100, 10], "order": null, "group_id": null,
     "text": "", "markdown": null},
    {"id": 3, "label": "picture", "score": 0.9, "bbox": [10, 400, 200, 600], "order": 3,
     "text": "", "markdown": null, "image": "imgs/p0001_img_in_picture_box_1_2_3_4.jpg"}
  ]}]}"##;

#[test]
fn home_is_under_micrinf_home() {
    let h = test_home();
    assert_eq!(home(), h.join("ocr"));
}

#[test]
fn ids_are_twelve_lowercase_hex() {
    assert!(valid_id(ID) && valid_id("000000000000"));
    for bad in [
        "",
        "3f9a1c07b2e",
        "3f9a1c07b2e44",
        "3F9A1C07B2E4",
        "3f9a1c07b2eg",
        "../../etc/pa",
        "3f9a1c07b2e/",
        " 3f9a1c07b2e",
    ] {
        assert!(!valid_id(bad), "{bad:?}");
    }
}

#[test]
fn index_reads_every_status_and_replaced_by() {
    let d = ocr_dir("index");
    write_index(
        &d,
        &[
            entry(ID, "a.png", "2026-12-18T12:00:00Z", "done", Some(OTHER)),
            entry(OTHER, "a.png", "2026-12-18T13:00:00Z", "running", None),
            entry("aaaaaaaaaaaa", "b.png", "2026-12-17T08:00:00Z", "failed", None),
            entry("bbbbbbbbbbbb", "c.png", "2026-12-16T08:00:00Z", "somethingnew", None),
            entry("not-an-id", "d.png", "2026-12-19T08:00:00Z", "done", None),
        ],
    );
    let l = list(&d).unwrap();
    // newest first; the entry with an invalid id is not shown
    let ids: Vec<&str> = l.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, [OTHER, ID, "aaaaaaaaaaaa", "bbbbbbbbbbbb"]);
    assert_eq!(l[0].status, Status::Running);
    assert_eq!(l[1].status, Status::Done);
    assert_eq!(l[1].replaced_by.as_deref(), Some(OTHER));
    assert_eq!(l[2].status, Status::Failed);
    assert_eq!(l[2].error.as_deref(), Some("model not found"));
    // a status the app does not know is a failure, nothing to open
    assert_eq!(l[3].status, Status::Failed);
    assert_eq!((l[1].name.as_str(), l[1].pages, l[1].bytes), ("a.png", 1, 1234));
}

#[test]
fn index_missing_damaged_or_of_another_version() {
    let d = ocr_dir("index-bad");
    assert_eq!(list(&d).unwrap(), vec![]);
    std::fs::write(d.join("index.json"), "{ not json").unwrap();
    assert!(list(&d).unwrap_err().contains("damaged"));
    std::fs::write(d.join("index.json"), r#"{"version": 2, "docs": []}"#).unwrap();
    assert!(list(&d).unwrap_err().contains("version 2"));
    std::fs::write(d.join("index.json"), r#"{"docs": []}"#).unwrap();
    assert!(list(&d).is_err());
}

#[test]
fn document_json_is_read_with_its_regions() {
    let d = ocr_dir("document");
    make_doc(&d, ID);
    let (doc, md) = load(&d, ID).unwrap();
    assert_eq!(md, "# Title\n\nSome text.");
    let p = &doc.pages[0];
    assert_eq!((p.page, p.width, p.height, p.image.as_str()), (1, 1000.0, 1400.0, "pages/p0001.jpg"));
    assert_eq!(p.regions.len(), 4);
    let (title, text, header, pic) = (&p.regions[0], &p.regions[1], &p.regions[2], &p.regions[3]);
    assert_eq!((title.label.as_str(), title.order, title.bbox), ("title", Some(1), [10.0, 20.0, 500.0, 80.0]));
    assert_eq!(text.markdown.as_deref(), Some("Some text."));
    assert_eq!((header.order, header.markdown.clone(), header.group_id), (None, None, None));
    assert_eq!(pic.image.as_deref(), Some("imgs/p0001_img_in_picture_box_1_2_3_4.jpg"));
    assert!(load(&d, OTHER).is_err());
    assert!(load(&d, "../..").is_err());
}

#[test]
fn document_json_of_another_version_or_without_a_page_size_is_refused() {
    assert!(parse_document(r#"{"version": 2, "pages": []}"#).unwrap_err().contains("version 2"));
    assert!(parse_document(r#"{"version": 1, "pages": [{"page": 1, "regions": []}]}"#).unwrap_err().contains("size"));
    assert!(parse_document("[]").is_err());
    assert_eq!(parse_document(r#"{"version": 1, "pages": []}"#).unwrap().pages.len(), 0);
}

#[test]
fn images_come_only_from_pages_and_imgs_of_the_document() {
    let d = ocr_dir("images");
    make_doc(&d, ID);
    let url = image_url(&d, ID, "pages/p0001.jpg").unwrap();
    assert!(url.starts_with("data:image/jpeg;base64,/9j/2Q"), "{url}");
    assert!(image_url(&d, ID, "imgs/p0001_img_in_picture_box_1_2_3_4.jpg").is_ok());
    for bad in [
        "../pages/p0001.jpg",
        "pages/../document.json",
        "pages/../../../../etc/passwd",
        "/etc/passwd",
        "pages//p0001.jpg",
        "pages/p0001.jpg/",
        "pages/.hidden.jpg",
        "pages/sub/p0001.jpg",
        "document.json",
        "pages/p0001.txt",
        "pages",
        "meta/p0001.jpg",
        "",
    ] {
        assert!(image_url(&d, ID, bad).is_err(), "{bad:?}");
    }
    for bad_id in ["../x", "..", "3f9a1c07b2e", "3f9a1c07b2e4/..", ""] {
        assert!(image_url(&d, bad_id, "pages/p0001.jpg").is_err(), "{bad_id:?}");
    }
    // a file that is not there
    assert!(image_url(&d, OTHER, "pages/p0001.jpg").is_err());
}

#[test]
fn a_symbolic_link_out_of_the_document_is_not_followed() {
    let d = ocr_dir("symlink");
    make_doc(&d, ID);
    let secret = test_home().join("secret.jpg");
    std::fs::write(&secret, [0xff, 0xd8, 0xff, 0xd9]).unwrap();
    let doc = d.join("docs").join(ID);
    std::os::unix::fs::symlink(&secret, doc.join("pages/p0002.jpg")).unwrap();
    assert!(image_url(&d, ID, "pages/p0002.jpg").is_err());
    // no link is followed, not even one to a file inside the document (the sandbox opens with O_NOFOLLOW)
    std::os::unix::fs::symlink(doc.join("pages/p0001.jpg"), doc.join("pages/p0003.jpg")).unwrap();
    assert!(image_url(&d, ID, "pages/p0003.jpg").is_err());
    assert!(image_url(&d, ID, "pages/p0001.jpg").is_ok());
}

#[test]
fn delete_removes_the_entry_and_the_folder_under_the_lock() {
    let d = ocr_dir("delete");
    make_doc(&d, ID);
    make_doc(&d, OTHER);
    let mut first = entry(ID, "a.png", "2026-12-18T12:00:00Z", "done", Some(OTHER));
    first["unknown_field"] = serde_json::json!({"kept": true});
    write_index(&d, &[first, entry(OTHER, "a.png", "2026-12-18T13:00:00Z", "done", None)]);
    // the successor goes: the first entry forgets it and keeps the fields the app does not know
    delete(&d, OTHER).unwrap();
    assert!(!d.join("docs").join(OTHER).exists());
    assert!(d.join("docs").join(ID).exists());
    let l = list(&d).unwrap();
    assert_eq!(l.len(), 1);
    assert_eq!((l[0].id.as_str(), l[0].replaced_by.clone()), (ID, None));
    let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("index.json")).unwrap()).unwrap();
    assert_eq!(raw["version"], 1);
    assert_eq!(raw["docs"][0]["unknown_field"]["kept"], true);
    // no temporary file is left behind
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
    assert!(left.iter().all(|n| !n.to_string_lossy().ends_with(".tmp")), "{left:?}");
    delete(&d, ID).unwrap();
    assert_eq!(list(&d).unwrap(), vec![]);
    assert!(delete(&d, ID).is_err());
}

#[test]
fn delete_waits_for_the_lock_of_the_cli() {
    let d = ocr_dir("delete-lock");
    make_doc(&d, ID);
    write_index(&d, &[entry(ID, "a.png", "2026-12-18T12:00:00Z", "done", None)]);
    let held = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(d.join("index.lock")).unwrap();
    held.lock().unwrap();
    let (d2, t0) = (d.clone(), std::time::Instant::now());
    let h = std::thread::spawn(move || delete(&d2, ID));
    std::thread::sleep(Duration::from_millis(300));
    // still there while the CLI holds the lock
    assert!(d.join("docs").join(ID).exists() && list(&d).unwrap().len() == 1);
    drop(held);
    h.join().unwrap().unwrap();
    assert!(t0.elapsed() >= Duration::from_millis(250));
    assert!(!d.join("docs").join(ID).exists());
    assert_eq!(list(&d).unwrap(), vec![]);
}

#[test]
fn delete_refuses_a_running_document_and_bad_ids() {
    let d = ocr_dir("delete-refuse");
    make_doc(&d, ID);
    write_index(&d, &[entry(ID, "a.png", "2026-12-18T12:00:00Z", "running", None)]);
    assert!(delete(&d, ID).unwrap_err().contains("still being converted"));
    assert!(d.join("docs").join(ID).exists() && list(&d).unwrap().len() == 1);
    for bad in ["..", "../docs", "", "3f9a1c07b2e4/pages"] {
        assert!(delete(&d, bad).is_err(), "{bad:?}");
    }
    assert!(d.join("docs").join(ID).exists());
    // a folder outside docs/ is never touched by an id that looks like a path
    let keep = d.join("keep");
    std::fs::create_dir_all(&keep).unwrap();
    assert!(delete(&d, "../keep").is_err() && keep.exists());
}

#[test]
fn delete_of_a_failed_entry_without_a_folder() {
    let d = ocr_dir("delete-failed");
    write_index(&d, &[entry(ID, "a.png", "2026-12-18T12:00:00Z", "failed", None)]);
    delete(&d, ID).unwrap();
    assert_eq!(list(&d).unwrap(), vec![]);
}

#[test]
fn the_command_line_is_micrinf_ocr_and_the_file() {
    let c = run::command(Path::new("/x/micrinf"), &[PathBuf::from("/y/page one.png")], None);
    assert_eq!(c.get_program(), "/x/micrinf");
    let args: Vec<_> = c.get_args().collect();
    assert_eq!(args, ["ocr", "--", "/y/page one.png"]);
    assert!(run::is_image(Path::new("/a/B.PNG")) && run::is_image(Path::new("c.jpeg")));
    assert!(!run::is_image(Path::new("a.pdf")) && !run::is_image(Path::new("noext")));
}

#[test]
fn a_failure_shows_the_end_of_stderr() {
    use std::os::unix::process::ExitStatusExt;
    let st = std::process::ExitStatus::from_raw(1 << 8);
    assert_eq!(run::failure("loading\nError: model folder not found: /x\n", &st), "model folder not found: /x");
    assert!(run::failure("", &st).contains("stopped"));
}

#[test]
fn a_pdf_is_accepted_beside_the_pictures() {
    for ok in ["/a/paper.pdf", "/a/PAPER.PDF", "/a/B.PNG", "c.jpeg"] {
        assert!(run::is_readable(Path::new(ok)), "{ok}");
    }
    for no in ["/a/photo.heic", "/a/x.webp", "/a/notes.txt", "noext", "/a/pdf", "/a/x.pdf.zip"] {
        assert!(!run::is_readable(Path::new(no)), "{no}");
    }
    assert!(run::is_pdf(Path::new("a.Pdf")) && !run::is_pdf(Path::new("a.png")));
    // the same command line: the CLI tells the kind by the file's content
    let c = run::command(Path::new("/x/micrinf"), &[PathBuf::from("/y/paper.pdf")], None);
    assert_eq!(c.get_args().collect::<Vec<_>>(), ["ocr", "--", "/y/paper.pdf"]);
}

#[test]
fn the_progress_of_a_running_read_is_in_its_entry() {
    let d = ocr_dir("progress");
    let mut running = entry(ID, "paper.pdf", "2026-12-18T12:00:00Z", "running", None);
    running["progress"] = serde_json::json!({"done": 3, "total": 10});
    let mut done = entry(OTHER, "a.png", "2026-12-18T11:00:00Z", "done", None);
    done["progress"] = serde_json::Value::Null;
    // an entry written before the field existed has none
    write_index(&d, &[running, done, entry("0123456789cd", "old.png", "2026-12-18T10:00:00Z", "done", None)]);
    let docs = list(&d).unwrap();
    assert_eq!(docs[0].progress, Some(Progress { done: 3, total: 10 }));
    assert_eq!(docs[1].progress, None);
    assert_eq!(docs[2].progress, None);
    // the page gets it as {done, total}
    assert_eq!(serde_json::to_value(&docs[0]).unwrap()["progress"], serde_json::json!({"done": 3, "total": 10}));
}

#[test]
fn a_document_of_several_pages_loads_with_every_page_image() {
    let d = ocr_dir("pages3");
    let dir = d.join("docs").join(ID);
    make_doc(&d, ID);
    // three pages as `micrinf ocr` writes a PDF: the same page object three times, numbered, with its own image
    let mut v: serde_json::Value = serde_json::from_str(DOCUMENT).unwrap();
    let page = v["pages"][0].clone();
    v["pages"] = serde_json::json!([]);
    for n in 1..=3 {
        let mut p = page.clone();
        p["page"] = n.into();
        p["image"] = format!("pages/p{n:04}.jpg").into();
        v["pages"].as_array_mut().unwrap().push(p);
        std::fs::write(dir.join(format!("pages/p{n:04}.jpg")), [0xff, 0xd8, 0xff, 0xd9]).unwrap();
    }
    std::fs::write(dir.join("document.json"), v.to_string()).unwrap();
    std::fs::write(dir.join("document.md"), "a\n\n---\n\nb\n\n---\n\nc").unwrap();
    let (doc, md) = load(&d, ID).unwrap();
    assert_eq!(doc.pages.iter().map(|p| p.page).collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(md.matches("---").count(), 2);
    for p in &doc.pages {
        assert!(image_url(&d, ID, &p.image).unwrap().starts_with("data:image/jpeg;base64,"));
    }
}

#[test]
fn a_run_that_nothing_locks_any_more_is_stopped() {
    let d = ocr_dir("stopped");
    let run = |id: &str, name: &str| {
        let mut e = entry(id, "a.pdf", "2026-12-18T12:00:00Z", "running", None);
        e["run"] = serde_json::json!(name);
        e
    };
    let held = std::fs::File::create(d.join(".run-1-0.lock")).unwrap();
    held.try_lock().unwrap();
    std::fs::File::create(d.join(".run-2-0.lock")).unwrap();
    write_index(
        &d,
        &[
            run("000000000001", ".run-1-0.lock"),
            run("000000000002", ".run-2-0.lock"),
            run("000000000003", ".run-3-0.lock"),
            entry("000000000004", "old.pdf", "2026-12-18T12:00:00Z", "running", None),
        ],
    );
    // locked: goes on; not locked or gone: stopped; an entry without a run says nothing
    assert_eq!(stopped(&d, &list(&d).unwrap()), [".run-2-0.lock", ".run-3-0.lock"]);
    // (unlocked, not only closed: a test that starts a process at this moment holds a copy of the handle until it runs)
    held.unlock().unwrap();
    assert_eq!(stopped(&d, &list(&d).unwrap()).len(), 3);
}

#[test]
fn a_damaged_run_name_counts_as_a_run_that_is_over() {
    let d = ocr_dir("damaged-run");
    // a file with such a name exists and is locked, but it is not a name the CLI makes: the run is over
    let held = std::fs::File::create(d.join(".run-abc.lock")).unwrap();
    held.try_lock().unwrap();
    let mut e = entry("000000000001", "a.pdf", "2026-12-18T12:00:00Z", "running", None);
    for bad in [".run-abc.lock", ".run-.lock", ".run-1/../x.lock", "other.lock"] {
        e["run"] = serde_json::json!(bad);
        write_index(&d, &[e.clone()]);
        assert_eq!(stopped(&d, &list(&d).unwrap()), [bad], "{bad}");
    }
}
