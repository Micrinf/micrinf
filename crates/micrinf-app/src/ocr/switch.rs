//! The documents' chat switch: a lasting property of a document, the same for all chats. ON: a chat may search and read
//! it; OFF: a chat does not know of it. Kept in the app's own file `chat-docs.json` in the OCR home (not in
//! `index.json`, which the CLI rewrites entry by entry): `{"version": 1, "off": [id, …]}`, written atomically under
//! `index.lock`. A document that is not listed is ON, so a document added later starts ON; the first time the file is made,
//! the documents that exist then are written as OFF (they are from before the switch). Only a finished entry that no other
//! entry replaced has a switch.
use std::collections::BTreeSet;
use std::path::Path;

use super::{lock, valid_id, Entry, Status};

const FILE: &str = "chat-docs.json";

/// A finished document that is not replaced: the only kind with a switch.
pub fn eligible(e: &Entry) -> bool {
    e.status == Status::Done && e.replaced_by.is_none()
}

fn read(home: &Path) -> Option<BTreeSet<String>> {
    let text = std::fs::read_to_string(home.join(FILE)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some(v["off"].as_array()?.iter().filter_map(|i| i.as_str()).filter(|i| valid_id(i)).map(String::from).collect())
}

fn write(home: &Path, off: &BTreeSet<String>) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let p = home.join(FILE);
    let tmp = home.join(format!(".{FILE}.{}.tmp", std::process::id()));
    let text =
        serde_json::to_string_pretty(&serde_json::json!({"version": 1, "off": off})).map_err(|e| e.to_string())?;
    let go = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &p)
    };
    go().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {e}", p.display())
    })
}

/// The ids that are OFF. The first call without a file makes it, with every document that exists then as OFF.
pub fn off_ids(home: &Path, entries: &[Entry]) -> Result<BTreeSet<String>, String> {
    if let Some(off) = read(home) {
        return Ok(off);
    }
    let _l = lock(home)?;
    if let Some(off) = read(home) {
        return Ok(off);
    }
    let off: BTreeSet<String> = entries.iter().filter(|e| eligible(e)).map(|e| e.id.clone()).collect();
    write(home, &off)?;
    Ok(off)
}

/// The ids that are ON: eligible entries that are not OFF.
pub fn on_ids(home: &Path, entries: &[Entry]) -> Result<Vec<String>, String> {
    let off = off_ids(home, entries)?;
    Ok(entries.iter().filter(|e| eligible(e) && !off.contains(&e.id)).map(|e| e.id.clone()).collect())
}

/// Turn the documents `ids` on or off (only eligible ones change; the rest of the file stays as it is).
pub fn set(home: &Path, entries: &[Entry], ids: &[String], on: bool) -> Result<(), String> {
    let mut off = off_ids(home, entries)?;
    let _l = lock(home)?;
    // (read again under the lock: another change may have come in between)
    off = read(home).unwrap_or(off);
    for e in entries.iter().filter(|e| eligible(e) && ids.contains(&e.id)) {
        if on {
            off.remove(&e.id);
        } else {
            off.insert(e.id.clone());
        }
    }
    write(home, &off)
}

/// A deleted document leaves the file (the id may come back with the same content, which then starts ON).
pub fn forget(home: &Path, id: &str) {
    if let (Some(mut off), Ok(_l)) = (read(home), lock(home)) {
        if off.remove(id) {
            let _ = write(home, &off);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, status: Status, replaced: Option<&str>) -> Entry {
        Entry { id: id.into(), status, replaced_by: replaced.map(String::from), ..Entry::default() }
    }

    fn home(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-switch-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn documents_from_before_start_off_and_new_ones_start_on() {
        let h = home("first");
        let old = vec![entry("aaaaaaaaaaaa", Status::Done, None), entry("bbbbbbbbbbbb", Status::Failed, None)];
        assert!(on_ids(&h, &old).unwrap().is_empty());
        assert_eq!(off_ids(&h, &old).unwrap().into_iter().collect::<Vec<_>>(), ["aaaaaaaaaaaa"]);
        // a document added later is on
        let mut now = old.clone();
        now.push(entry("cccccccccccc", Status::Done, None));
        assert_eq!(on_ids(&h, &now).unwrap(), ["cccccccccccc"]);
        // running, failed and replaced entries are never on
        now.push(entry("dddddddddddd", Status::Running, None));
        now.push(entry("eeeeeeeeeeee", Status::Done, Some("cccccccccccc")));
        assert_eq!(on_ids(&h, &now).unwrap(), ["cccccccccccc"]);
    }

    #[test]
    fn the_switch_is_kept_and_all_on_all_off_work() {
        let h = home("set");
        let docs = vec![entry("aaaaaaaaaaaa", Status::Done, None), entry("cccccccccccc", Status::Done, None)];
        assert!(on_ids(&h, &[]).unwrap().is_empty()); // (no documents yet: the file is made, new ones start on)
        assert_eq!(on_ids(&h, &docs).unwrap().len(), 2);
        set(&h, &docs, &["aaaaaaaaaaaa".into()], false).unwrap();
        assert_eq!(on_ids(&h, &docs).unwrap(), ["cccccccccccc"]);
        set(&h, &docs, &["aaaaaaaaaaaa".into(), "cccccccccccc".into()], false).unwrap();
        assert!(on_ids(&h, &docs).unwrap().is_empty());
        set(&h, &docs, &["aaaaaaaaaaaa".into(), "cccccccccccc".into()], true).unwrap();
        assert_eq!(on_ids(&h, &docs).unwrap().len(), 2);
        // the same file read by "the CLI rewrote the entry" (a new Entry value, same id): the state stays
        let rewritten = vec![entry("aaaaaaaaaaaa", Status::Done, None)];
        set(&h, &docs, &["aaaaaaaaaaaa".into()], false).unwrap();
        assert!(on_ids(&h, &rewritten).unwrap().is_empty());
        // deleted: it leaves the file, and the same content comes back on
        forget(&h, "aaaaaaaaaaaa");
        assert_eq!(on_ids(&h, &rewritten).unwrap(), ["aaaaaaaaaaaa"]);
        // a status that cannot be switched is not changed
        let bad = vec![entry("ffffffffffff", Status::Failed, None)];
        set(&h, &bad, &["ffffffffffff".into()], false).unwrap();
        assert!(!off_ids(&h, &bad).unwrap().contains("ffffffffffff"));
    }

    #[test]
    fn a_damaged_file_is_treated_as_missing_and_never_panics() {
        let h = home("bad");
        std::fs::write(h.join(FILE), "{not json").unwrap();
        let docs = vec![entry("aaaaaaaaaaaa", Status::Done, None)];
        assert!(on_ids(&h, &docs).unwrap().is_empty());
        assert!(read(&h).is_some());
    }
}
