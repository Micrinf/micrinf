use super::*;
use crate::document::{assemble, DocumentConfig};
use crate::image::{decode_image, Rgb};
use crate::layout::Region;
use crate::page::{Job, Picture};
use crate::task::Task;

/// A fresh folder under the system's temporary folder (never the user's home).
fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("micrinf-ocr-store-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn region(label: &'static str, class: usize, order: Option<u32>) -> Region {
    Region {
        class,
        label,
        score: 0.9,
        bbox: [2, 3, 12, 13],
        quad: [[2.0, 3.0], [12.0, 3.0], [12.0, 13.0], [2.0, 13.0]],
        order,
    }
}

fn gradient(w: usize, h: usize) -> Rgb {
    let mut img = Rgb::new(w, h, 0);
    for y in 0..h {
        for x in 0..w {
            img.set(x, y, [(x * 255 / w) as u8, (y * 255 / h) as u8, 128]);
        }
    }
    img
}

/// A page of a title, a picture and a text; `title` is what the recognizer said for the title.
fn page(title: &str, w: usize, h: usize) -> (Rgb, PagePlan, Document) {
    let mut plan = PagePlan {
        width: w,
        height: h,
        regions: vec![region("doc_title", 6, Some(1)), region("image", 14, None), region("text", 22, Some(2))],
        groups: vec![None; 3],
        jobs: vec![
            Job { region: 0, task: Task::Ocr, image: Rgb::new(1, 1, 0), target: (28, 28) },
            Job { region: 2, task: Task::Ocr, image: Rgb::new(1, 1, 0), target: (28, 28) },
        ],
        pictures: vec![Picture {
            region: 1,
            path: "imgs/img_in_image_box_2_3_12_13.jpg".into(),
            image: gradient(10, 10),
        }],
        correction: None,
    };
    plan.prefix_pictures(1);
    let texts = vec![Some(title.to_string()), Some("body text".to_string())];
    let doc = assemble(&plan, &texts, &DocumentConfig::default());
    (gradient(w, h), plan, doc)
}

fn source(path: &Path, bytes: &[u8]) -> Source {
    Source::new(path, bytes, 1)
}

fn save<'a>(pages: &'a [(Rgb, PagePlan, Document)]) -> DocSave<'a> {
    DocSave {
        pages: pages.iter().map(|(p, plan, document)| PageSave { page: p, plan, document }).collect(),
        models: json!({ "recognizer": { "name": "test" } }),
        micrinf_version: "0.0.0".into(),
        timings: json!({ "read": 1 }),
    }
}

#[test]
fn a_saved_document_has_the_files_of_the_format() {
    let root = temp("files");
    let store = Store::open(&root).unwrap();
    let src = source(Path::new("/some/where/report.png"), b"source bytes");
    let id = store.begin(&src, Options::default()).unwrap();
    assert_eq!(id.len(), 12);
    assert_eq!(id, src.sha256[..12]);
    // while it is read, the index says so
    assert_eq!(store.docs().unwrap()[0]["status"], "running");
    let pages = vec![page("Title", 3000, 1000)];
    let dir = store.finish(&src, Options { lm_int8: true, ..Options::default() }, &save(&pages)).unwrap();
    assert_eq!(dir, root.join("docs").join(&id));

    let md = fs::read_to_string(dir.join("document.md")).unwrap();
    assert_eq!(md, "# Title\n\n![Figure](imgs/p0001_img_in_image_box_2_3_12_13.jpg)\n\nbody text\n");
    // every picture link of the Markdown resolves relative to document.md, to a JPEG of the crop's size
    let link = md.split("](").nth(1).unwrap().split(')').next().unwrap();
    let crop = decode_image(&fs::read(dir.join(link)).unwrap()).unwrap();
    assert_eq!((crop.width, crop.height), (10, 10));
    // the page image: at most 2000 px on the longest side, decodable; the JSON keeps the original size
    let img = decode_image(&fs::read(dir.join("pages/p0001.jpg")).unwrap()).unwrap();
    assert_eq!((img.width, img.height), (2000, 666));
    let doc: Value = serde_json::from_str(&fs::read_to_string(dir.join("document.json")).unwrap()).unwrap();
    assert_eq!(doc["version"], 1);
    let p = &doc["pages"][0];
    assert_eq!((p["page"].clone(), p["width"].clone(), p["height"].clone()), (json!(1), json!(3000), json!(1000)));
    assert_eq!(p["image"], "pages/p0001.jpg");
    let r = &p["regions"];
    assert_eq!(r.as_array().unwrap().len(), 3);
    assert_eq!(r[0]["label"], "doc_title");
    assert_eq!(r[0]["order"], 1);
    assert_eq!(r[0]["text"], "Title");
    assert_eq!(r[0]["markdown"], "# Title");
    assert_eq!(r[1]["image"], "imgs/p0001_img_in_image_box_2_3_12_13.jpg");
    assert_eq!(r[1]["order"], Value::Null);
    assert_eq!(r[2]["markdown"], "body text");
    // meta.json: the index entry plus models, version and timings
    let meta: Value = serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["id"], id);
    assert_eq!(meta["name"], "report.png");
    assert_eq!(meta["status"], "done");
    assert_eq!(meta["options"]["lm_int8"], true);
    assert_eq!(meta["models"]["recognizer"]["name"], "test");
    assert_eq!(meta["micrinf_version"], "0.0.0");
    assert_eq!(meta["timings"]["read"], 1);
    // the index: done, with the page count and the source's size and hash
    let e = &store.docs().unwrap()[0];
    assert_eq!((e["status"].clone(), e["pages"].clone(), e["bytes"].clone()), (json!("done"), json!(1), json!(12)));
    assert_eq!(e["sha256"].as_str().unwrap().len(), 64);
    assert!(e["created"].as_str().unwrap().ends_with('Z'));
    assert!(fs::read_to_string(root.join("index.json")).unwrap().contains("\"version\": 1"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_same_file_again_takes_the_same_folder_and_replaces_it() {
    let root = temp("again");
    let store = Store::open(&root).unwrap();
    let src = source(Path::new("/a/doc.png"), b"same bytes");
    store.begin(&src, Options::default()).unwrap();
    let dir = store.finish(&src, Options::default(), &save(&[page("First", 40, 40)])).unwrap();
    let first = fs::read_to_string(dir.join("document.md")).unwrap();
    let created = store.docs().unwrap()[0]["created"].clone();
    // again (another run, another pid is the same here): same id, same folder, new content, no leftovers
    assert_eq!(store.begin(&src, Options::default()).unwrap(), src.id());
    let dir2 = store.finish(&src, Options::default(), &save(&[page("Second", 40, 40)])).unwrap();
    assert_eq!(dir, dir2);
    let second = fs::read_to_string(dir.join("document.md")).unwrap();
    assert_ne!(first, second);
    assert!(second.starts_with("# Second"));
    let names: Vec<String> = fs::read_dir(root.join("docs"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec![src.id()], "no temporary or old folders are left");
    let docs = store.docs().unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0]["created"], created);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn new_content_at_a_known_path_marks_the_old_entry_replaced() {
    let root = temp("replaced");
    let store = Store::open(&root).unwrap();
    let old = source(Path::new("/a/doc.png"), b"version one");
    let new = source(Path::new("/a/doc.png"), b"version two");
    let other = source(Path::new("/b/other.png"), b"unrelated");
    for s in [&old, &other] {
        store.begin(s, Options::default()).unwrap();
        store.finish(s, Options::default(), &save(&[page("T", 20, 20)])).unwrap();
    }
    store.begin(&new, Options::default()).unwrap();
    let docs = store.docs().unwrap();
    let by_id = |id: String| docs.iter().find(|d| d["id"] == id).unwrap().clone();
    assert_eq!(by_id(old.id())["replaced_by"], new.id());
    assert_eq!(by_id(other.id())["replaced_by"], Value::Null);
    assert_eq!(by_id(new.id())["replaced_by"], Value::Null);
    // nothing was deleted
    assert!(root.join("docs").join(old.id()).join("document.md").is_file());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_document_says_why() {
    let root = temp("failed");
    let store = Store::open(&root).unwrap();
    let src = source(Path::new("/a/bad.png"), b"not an image");
    let id = store.begin(&src, Options::default()).unwrap();
    store.fail(&id, "image: only PNG and JPEG are supported").unwrap();
    let e = &store.docs().unwrap()[0];
    assert_eq!(e["status"], "failed");
    assert_eq!(e["error"], "image: only PNG and JPEG are supported");
    assert!(!root.join("docs").join(&id).exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_pictures_of_two_pages_do_not_share_names() {
    let root = temp("pages");
    let store = Store::open(&root).unwrap();
    let src = Source::new(Path::new("/a/two.png"), b"two pages", 2);
    store.begin(&src, Options::default()).unwrap();
    // two pages with a picture at the same box: the same upstream name
    let (a, mut plan_b, _) = page("One", 30, 30);
    let (b, _, _) = page("Two", 30, 30);
    plan_b.pictures[0].path = "imgs/img_in_image_box_2_3_12_13.jpg".into();
    plan_b.prefix_pictures(2);
    let doc_b = assemble(&plan_b, &[Some("Two".into()), Some("body text".into())], &DocumentConfig::default());
    let (_, plan_a, doc_a) = page("One", 30, 30);
    let pages = vec![(a, plan_a, doc_a), (b, plan_b, doc_b)];
    let dir = store.finish(&src, Options::default(), &save(&pages)).unwrap();
    assert!(dir.join("imgs/p0001_img_in_image_box_2_3_12_13.jpg").is_file());
    assert!(dir.join("imgs/p0002_img_in_image_box_2_3_12_13.jpg").is_file());
    assert!(dir.join("pages/p0001.jpg").is_file() && dir.join("pages/p0002.jpg").is_file());
    let md = fs::read_to_string(dir.join("document.md")).unwrap();
    assert!(md.contains("\n\n---\n\n# Two"), "{md}");
    let doc: Value = serde_json::from_str(&fs::read_to_string(dir.join("document.json")).unwrap()).unwrap();
    assert_eq!(doc["pages"][1]["page"], 2);
    assert_eq!(store.docs().unwrap()[0]["pages"], 2);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_held_lock_makes_the_update_wait_until_it_is_released() {
    let root = temp("lock");
    let store = Store::open(&root).unwrap();
    let held = File::create(root.join("index.lock")).unwrap();
    held.lock().unwrap();
    let t = std::thread::spawn({
        let root = root.clone();
        move || {
            let store = Store::open(&root).unwrap();
            let src = Source::new(Path::new("/a/x.png"), b"x", 1);
            store.begin(&src, Options::default()).unwrap()
        }
    });
    std::thread::sleep(Duration::from_millis(300));
    assert!(!t.is_finished(), "begin must wait for the lock");
    drop(held);
    t.join().unwrap();
    assert_eq!(store.docs().unwrap().len(), 1);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_date_is_iso_utc() {
    let s = iso_now();
    assert_eq!(s.len(), 20);
    assert!(s.starts_with("20") && s.ends_with('Z') && s.as_bytes()[10] == b'T');
}

#[test]
fn a_running_document_reports_its_progress_and_pages_can_be_added_one_by_one() {
    let root = temp("progress");
    let store = Store::open(&root).unwrap();
    let src = Source::new(Path::new("/a/long.pdf"), b"pdf bytes", 3);
    store.begin(&src, Options::default()).unwrap();
    let e = &store.docs().unwrap()[0];
    assert_eq!(e["status"], "running");
    assert_eq!(e["progress"], json!({ "done": 0, "total": 3 }));
    let mut writer = store.writer(&src).unwrap();
    for n in 1..=3usize {
        let (img, mut plan, _) = page("T", 30, 30);
        plan.prefix_pictures(n);
        let doc = assemble(&plan, &[Some(format!("Page {n}")), Some("body text".into())], &DocumentConfig::default());
        writer.add_page(&img, &plan, &doc).unwrap();
        store.progress(&src.id(), n).unwrap();
        assert_eq!(store.docs().unwrap()[0]["progress"], json!({ "done": n, "total": 3 }));
    }
    let dir = store.finish_writer(&src, Options::default(), writer, &json!({}), "0.0.0", &json!({})).unwrap();
    for n in 1..=3 {
        assert!(dir.join(format!("pages/p{n:04}.jpg")).is_file());
    }
    let md = fs::read_to_string(dir.join("document.md")).unwrap();
    assert_eq!(md.matches("\n\n---\n\n").count(), 2);
    let e = &store.docs().unwrap()[0];
    assert_eq!(
        (e["status"].clone(), e["pages"].clone(), e["progress"].clone()),
        (json!("done"), json!(3), Value::Null)
    );
    // a writer that is dropped leaves no half-written folder
    let src2 = Source::new(Path::new("/a/other.pdf"), b"other", 1);
    drop(store.writer(&src2).unwrap());
    let leftovers: Vec<_> = fs::read_dir(root.join("docs")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(leftovers.len(), 1, "{leftovers:?}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_markdown_file_is_kept_as_a_document_without_pages() {
    use super::markdown::{is_markdown, Kept};
    let root = temp("md");
    let store = Store::open(&root).unwrap();
    let bytes = "# Notes\n\nTwo lines.\n".as_bytes();
    let Kept::Saved(id) = store.keep_markdown(Path::new("/x/notes.md"), bytes).unwrap() else { panic!("saved") };
    assert_eq!(id, Source::new(Path::new("a"), bytes, 0).id());
    assert_eq!(fs::read(store.doc_dir(&id).join("document.md")).unwrap(), bytes);
    let doc: Value = serde_json::from_slice(&fs::read(store.doc_dir(&id).join("document.json")).unwrap()).unwrap();
    assert_eq!((doc["version"].clone(), doc["pages"].clone()), (json!(1), json!([])));
    let docs = store.docs().unwrap();
    assert_eq!(docs.len(), 1);
    let d = &docs[0];
    assert_eq!(
        (d["status"].clone(), d["kind"].clone(), d["pages"].clone()),
        (json!("done"), json!("markdown"), json!(0))
    );
    assert_eq!(d["name"], "notes.md");
    // the same content again, under another name: nothing is stored twice
    assert_eq!(store.keep_markdown(Path::new("/y/copy.markdown"), bytes).unwrap(), Kept::Same(id.clone()));
    assert_eq!(store.docs().unwrap().len(), 1);
    assert_eq!(store.docs().unwrap()[0]["name"], "notes.md");
    assert!(is_markdown(Path::new("A.MD")) && is_markdown(Path::new("a.markdown")) && !is_markdown(Path::new("a.txt")));
    // no temporary folder is left
    let names: Vec<_> = fs::read_dir(root.join("docs")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names, vec![std::ffi::OsString::from(&id)]);
}

#[test]
fn a_markdown_file_that_is_not_utf8_or_too_large_is_refused_and_nothing_is_written() {
    use super::markdown::MAX_BYTES;
    let root = temp("md-bad");
    let store = Store::open(&root).unwrap();
    let e = store.keep_markdown(Path::new("bad.md"), &[0x23, 0x20, 0xff, 0xfe]).unwrap_err().to_string();
    assert!(e.contains("not UTF-8"), "{e}");
    let big = vec![b'a'; MAX_BYTES + 1];
    let e = store.keep_markdown(Path::new("big.md"), &big).unwrap_err().to_string();
    assert!(e.contains("too large"), "{e}");
    assert!(store.docs().unwrap().is_empty());
    assert_eq!(fs::read_dir(root.join("docs")).unwrap().count(), 0);
}

#[test]
fn keeping_a_markdown_file_waits_for_the_index_lock_and_leaves_other_entries_alone() {
    let root = temp("md-lock");
    let store = Store::open(&root).unwrap();
    // an entry of a converted document (older format: no kind) stays as it was
    let src = Source::new(Path::new("/x/page.png"), b"png", 1);
    store.begin(&src, Options::default()).unwrap();
    let before = store.docs().unwrap();
    let held = store.lock().unwrap();
    let r2 = root.clone();
    let t = std::thread::spawn(move || Store::open(&r2).unwrap().keep_markdown(Path::new("a.md"), b"# a\n").unwrap());
    std::thread::sleep(Duration::from_millis(300));
    assert!(!t.is_finished(), "it waits while the lock is held");
    drop(held);
    assert!(matches!(t.join().unwrap(), super::markdown::Kept::Saved(_)));
    let docs = store.docs().unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0], before[0]);
}

/// The index after the CLI of `store` was killed: its lock file is there, but nothing holds it.
fn killed(root: &Path, store: Store) {
    let run = store.run.get().unwrap().name.clone();
    drop(store);
    fs::write(root.join(run), b"").unwrap();
}

#[test]
fn a_document_of_a_killed_run_fails_and_one_of_a_live_run_is_left_alone() {
    let root = temp("killed");
    let (dead, live) = (Store::open(&root).unwrap(), Store::open(&root).unwrap());
    let (a, b) = (source(Path::new("/a/a.png"), b"a"), source(Path::new("/a/b.png"), b"b"));
    dead.begin(&a, Options::default()).unwrap();
    live.begin(&b, Options::default()).unwrap();
    assert_eq!(live.recover().unwrap(), 0, "both go on");
    killed(&root, dead);
    assert_eq!(Store::open(&root).unwrap().recover().unwrap(), 1);
    let docs = live.docs().unwrap();
    assert_eq!((&docs[0]["status"], &docs[0]["error"]), (&json!("failed"), &json!(running::STOPPED)));
    assert_eq!(docs[1]["status"], "running");
    // the lock file of the dead run is gone, the live one goes when its store does
    let locks = || {
        fs::read_dir(&root)
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with(".run-"))
            .count()
    };
    assert_eq!(locks(), 1);
    drop(live);
    assert_eq!(locks(), 0);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_document_converted_again_comes_back_when_the_new_conversion_fails_or_is_killed() {
    let root = temp("previous");
    let src = source(Path::new("/a/doc.png"), b"same bytes");
    let store = Store::open(&root).unwrap();
    store.begin(&src, Options::default()).unwrap();
    store.finish(&src, Options::default(), &save(&[page("First", 40, 40)])).unwrap();
    let before = store.docs().unwrap()[0].clone();
    let is_back = |error: &str| {
        let mut now = Store::open(&root).unwrap().docs().unwrap()[0].clone();
        assert_eq!(now["error"], error);
        now["error"] = Value::Null;
        assert_eq!(now, before);
    };
    store.begin(&src, Options::default()).unwrap();
    store.fail(&src.id(), "no memory").unwrap();
    is_back("no memory");
    store.begin(&src, Options::default()).unwrap();
    killed(&root, store);
    // (the next conversion ends it too, here of another document)
    let next = Store::open(&root).unwrap();
    next.begin(&source(Path::new("/a/other.png"), b"other"), Options::default()).unwrap();
    is_back(running::STOPPED);
    // done again: no trace of the earlier entry
    next.begin(&src, Options::default()).unwrap();
    next.finish(&src, Options::default(), &save(&[page("Second", 40, 40)])).unwrap();
    let now = &next.docs().unwrap()[0];
    assert!(now["status"] == "done" && now["error"].is_null() && now["previous"].is_null() && now["run"].is_null());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_new_content_gives_the_path_back_to_the_document_before() {
    let root = temp("give-back");
    let store = Store::open(&root).unwrap();
    let (a, b) = (source(Path::new("/a/doc.png"), b"one"), source(Path::new("/a/doc.png"), b"two"));
    let by = |s: &Source| store.docs().unwrap().iter().find(|d| d["id"] == s.id()).unwrap()["replaced_by"].clone();
    store.begin(&a, Options::default()).unwrap();
    store.finish(&a, Options::default(), &save(&[page("One", 20, 20)])).unwrap();
    store.begin(&b, Options::default()).unwrap();
    store.fail(&b.id(), "no memory").unwrap();
    assert_eq!((by(&a), by(&b)), (Value::Null, Value::Null));
    store.begin(&b, Options::default()).unwrap();
    store.finish(&b, Options::default(), &save(&[page("Two", 20, 20)])).unwrap();
    assert_eq!((by(&a), by(&b)), (json!(b.id()), Value::Null));
    // the first content again, without success: the second one is still the current document
    store.begin(&a, Options::default()).unwrap();
    store.fail(&a.id(), "no memory").unwrap();
    assert_eq!((by(&a), by(&b)), (json!(b.id()), Value::Null));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn an_index_that_cannot_be_read_is_never_written_over() {
    let root = temp("unreadable");
    let store = Store::open(&root).unwrap();
    let src = source(Path::new("/a/doc.png"), b"x");
    let index = root.join("index.json");
    // another version's index stays as it is
    let newer = r#"{"version": 2, "docs": [{"id": "0123456789ab"}]}"#;
    fs::write(&index, newer).unwrap();
    assert!(store.begin(&src, Options::default()).unwrap_err().to_string().contains("version 2"));
    assert!(store.keep_markdown(Path::new("/a/a.md"), b"# a").is_err());
    assert_eq!(fs::read_to_string(&index).unwrap(), newer);
    // an error of the disk (here: a folder in its place) is an error, not an empty list
    fs::remove_file(&index).unwrap();
    fs::create_dir(&index).unwrap();
    assert!(store.begin(&src, Options::default()).is_err() && index.is_dir());
    // a damaged file is kept beside the new one
    fs::remove_dir(&index).unwrap();
    fs::write(&index, b"\xff\xfe not json").unwrap();
    store.begin(&src, Options::default()).unwrap();
    assert_eq!(fs::read(root.join("index.json.bad")).unwrap(), b"\xff\xfe not json");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_changed_markdown_file_replaces_its_earlier_document_and_back() {
    let root = temp("md-replaced");
    let store = Store::open(&root).unwrap();
    let p = Path::new("/x/notes.md");
    for text in ["# one", "# two"] {
        store.keep_markdown(p, text.as_bytes()).unwrap();
    }
    let by = |i: usize| store.docs().unwrap()[i]["replaced_by"].clone();
    let id = |i: usize| store.docs().unwrap()[i]["id"].clone();
    assert_eq!((by(0), by(1)), (id(1), Value::Null));
    assert!(matches!(store.keep_markdown(p, b"# one").unwrap(), super::markdown::Kept::Same(_)));
    assert_eq!((by(0), by(1)), (Value::Null, id(0)));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn what_a_killed_run_left_is_cleared_and_a_folder_that_stepped_aside_comes_back() {
    let root = temp("left");
    let src = source(Path::new("/a/doc.png"), b"same bytes");
    let store = Store::open(&root).unwrap();
    store.begin(&src, Options::default()).unwrap();
    let dir = store.finish(&src, Options::default(), &save(&[page("First", 40, 40)])).unwrap();
    let text = fs::read_to_string(dir.join("document.md")).unwrap();
    // killed between the two renames: the folder stepped aside, the new one is not in its place
    store.begin(&src, Options::default()).unwrap();
    let writer = store.writer(&src).unwrap();
    let tmp = writer.dir.clone();
    std::mem::forget(writer);
    let token = store.run.get().unwrap().token().to_string();
    fs::rename(&dir, root.join("docs").join(format!(".old-{}-{token}", src.id()))).unwrap();
    // a living run's folder and names that are not ours stay
    let live = Store::open(&root).unwrap();
    let other = live.writer(&source(Path::new("/a/b.png"), b"b")).unwrap();
    fs::create_dir(root.join("docs/.tmp-notes")).unwrap();
    assert_eq!(live.recover().unwrap(), 0);
    assert!(tmp.is_dir() && !dir.exists());
    killed(&root, store);
    assert_eq!(live.recover().unwrap(), 1);
    assert_eq!(fs::read_to_string(dir.join("document.md")).unwrap(), text);
    assert_eq!(live.docs().unwrap()[0]["status"], "done");
    assert!(!tmp.exists() && other.dir.is_dir() && root.join("docs/.tmp-notes").is_dir());
    assert_eq!(fs::read_dir(root.join("docs")).unwrap().count(), 3);
    drop(other);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_run_ends_and_updates_only_its_own_entries() {
    let root = temp("own");
    let src = source(Path::new("/a/doc.png"), b"same bytes");
    let (first, second) = (Store::open(&root).unwrap(), Store::open(&root).unwrap());
    first.begin(&src, Options::default()).unwrap();
    second.begin(&src, Options::default()).unwrap();
    let before = second.docs().unwrap();
    first.progress(&src.id(), 1).unwrap();
    first.fail(&src.id(), "no memory").unwrap();
    assert_eq!(second.docs().unwrap(), before);
    second.fail(&src.id(), "no memory").unwrap();
    assert_eq!(second.docs().unwrap()[0]["status"], "failed");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_run_whose_lock_cannot_be_checked_counts_as_going_on() {
    use std::os::unix::fs::PermissionsExt;
    let root = temp("unknown");
    let lock = root.join(".run-1-2-0.lock");
    assert!(running::is_over(&root, ".run-1-2-0.lock"), "no file");
    fs::write(&lock, b"").unwrap();
    assert!(running::is_over(&root, ".run-1-2-0.lock"), "nothing holds it");
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o000)).unwrap();
    // (root may open it all the same)
    if File::open(&lock).is_err() {
        assert!(!running::is_over(&root, ".run-1-2-0.lock"), "not known");
    }
    fs::remove_dir_all(root).unwrap();
}
