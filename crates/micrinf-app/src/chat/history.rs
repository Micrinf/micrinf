//! Saved chats: one JSON file per chat in `~/.micrinf/chats/<id>.json` (`$MICRINF_HOME/chats`), written by the
//! page after every finished, stopped or failed turn (and after a compaction). The file holds the messages as the
//! page keeps them (`{role, content, reasoning_content}` plus display-only fields such as the stats line, which
//! [`crate::chat::api_messages`] strips before a request; a user message that has images also has `images`, a list of
//! `{mime, data (base64), w, h}`, which the request turns into content parts), the chat's effort, its title (the
//! first user message, trimmed), the created / updated times and, for a chat continued from a compaction, the
//! original's id.
//!
//! Writes are atomic (a temporary file in the same folder, then a rename); a file that does not parse is skipped
//! by the list and reported by `load`, never overwritten or deleted unless asked.
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Chat {
    pub id: String,
    pub title: String,
    /// unix time, milliseconds
    pub created: u64,
    pub updated: u64,
    pub effort: String,
    /// prompt + reply tokens of the last turn (the context in use), 0 = unknown
    pub ctx: u64,
    /// the chat this one continues (after a compaction)
    pub parent: Option<String>,
    pub messages: Vec<Value>,
}

/// One line of the History list.
#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Entry {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub messages: usize,
    pub parent: Option<String>,
}

pub fn dir() -> PathBuf {
    crate::server::daemon::micrinf_home().join("chats")
}

/// Ids are made by the page (`20261208-153012-a1b2`); anything that could leave the folder is refused.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn path(dir: &Path, id: &str) -> Result<PathBuf, String> {
    if !valid_id(id) {
        return Err(format!("invalid chat id {id:?}"));
    }
    Ok(dir.join(format!("{id}.json")))
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The first user message on one line, at most 80 characters (`[image]` when it is only images).
pub fn title_of(messages: &[Value]) -> String {
    let Some(m) = messages.iter().find(|m| m["role"] == "user" && m.get("summary").is_none()) else {
        return String::new();
    };
    let first = m["content"].as_str().unwrap_or("");
    if first.trim().is_empty() && !super::usable_images(m).is_empty() {
        return "[image]".into();
    }
    let line = first.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() > 80 {
        format!("{}…", line.chars().take(79).collect::<String>())
    } else {
        line
    }
}

/// The chat the page sends (lenient: a missing or odd field takes its default).
pub fn from_page(v: &Value) -> Result<Chat, String> {
    let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
    let num = |k: &str| v[k].as_f64().filter(|n| n.is_finite() && *n >= 0.0).map(|n| n as u64).unwrap_or(0);
    let messages = v["messages"].as_array().ok_or("no messages")?.clone();
    Ok(Chat {
        id: text("id"),
        title: text("title"),
        created: num("created"),
        updated: 0,
        effort: text("effort"),
        ctx: num("ctx"),
        parent: v["parent"].as_str().filter(|p| valid_id(p)).map(String::from),
        messages,
    })
}

/// Write the chat (fills in a missing title and the times). Atomic: a crash leaves the old file or the new one.
pub fn save(dir: &Path, chat: &mut Chat) -> Result<(), String> {
    let p = path(dir, &chat.id)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    // (chats and the pictures in them are for this user only)
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    if chat.title.trim().is_empty() {
        chat.title = title_of(&chat.messages);
    }
    let now = now_ms();
    if chat.created == 0 {
        chat.created = now;
    }
    chat.updated = now.max(chat.created);
    let text = serde_json::to_string(chat).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!(".{}.{}.tmp", chat.id, std::process::id()));
    let write = || -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &p)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {e}", p.display())
    })
}

pub fn load(dir: &Path, id: &str) -> Result<Chat, String> {
    let p = path(dir, id)?;
    let text = std::fs::read_to_string(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let mut c: Chat = serde_json::from_str(&text).map_err(|e| format!("{} is damaged: {e}", p.display()))?;
    c.id = id.to_string();
    // keep only messages the page can show and the server can take
    c.messages.retain(|m| m["role"].is_string() && m["content"].is_string());
    for m in c.messages.iter_mut().filter(|m| m.get("images").is_some()) {
        let images = super::usable_images(m);
        if images.is_empty() {
            m.as_object_mut().map(|o| o.remove("images"));
        } else {
            m["images"] = Value::Array(images);
        }
    }
    Ok(c)
}

/// All chats, newest first. Unreadable or damaged files and temporary files are skipped.
pub fn list(dir: &Path) -> Vec<Entry> {
    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Head {
        title: String,
        created: u64,
        updated: u64,
        parent: Option<String>,
        messages: Vec<serde::de::IgnoredAny>,
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out: Vec<Entry> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            let id = name.strip_suffix(".json")?.to_string();
            if !valid_id(&id) {
                return None;
            }
            let h: Head = serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok()?;
            Some(Entry {
                id,
                title: h.title,
                created: h.created,
                updated: h.updated.max(h.created),
                messages: h.messages.len(),
                parent: h.parent,
            })
        })
        .collect();
    out.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| b.id.cmp(&a.id)));
    out
}

pub fn delete(dir: &Path, id: &str) -> Result<(), String> {
    let p = path(dir, id)?;
    std::fs::remove_file(&p).map_err(|e| format!("cannot delete {}: {e}", p.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-history-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn chat(id: &str, first: &str) -> Chat {
        Chat {
            id: id.into(),
            effort: "high".into(),
            messages: vec![
                json!({"role": "user", "content": first}),
                json!({"role": "assistant", "content": "답변", "reasoning_content": "생각", "stats": "✓ 1.0s"}),
            ],
            ..Chat::default()
        }
    }

    #[test]
    fn only_the_user_can_read_the_chats() {
        let d = tmp("private");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut a = chat("20261208-100000-aaaa", "질문");
        // (a file of an earlier version, readable by others, is replaced by a private one)
        let p = path(&d, &a.id).unwrap();
        std::fs::write(&p, "{}").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        save(&d, &mut a).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&d), mode(&p)), (0o700, 0o600));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn save_load_list_delete() {
        let d = tmp("roundtrip");
        let mut a = chat("20261208-100000-aaaa", "  첫 질문\n두 번째 줄  ");
        save(&d, &mut a).unwrap();
        assert_eq!(a.title, "첫 질문 두 번째 줄");
        assert!(a.created > 0 && a.updated >= a.created);
        std::thread::sleep(std::time::Duration::from_millis(5));
        let mut b = chat("20261208-110000-bbbb", "second");
        b.parent = Some(a.id.clone());
        save(&d, &mut b).unwrap();

        let back = load(&d, &a.id).unwrap();
        assert_eq!(back, a);
        assert_eq!(back.messages[1]["reasoning_content"], "생각");

        let l = list(&d);
        assert_eq!(l.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), [b.id.as_str(), a.id.as_str()]);
        assert_eq!(l[0].parent.as_deref(), Some(a.id.as_str()));
        assert_eq!(l[0].messages, 2);

        // saving again keeps created, moves the chat to the top
        std::thread::sleep(std::time::Duration::from_millis(5));
        let created = a.created;
        a.messages.push(json!({"role": "user", "content": "more"}));
        save(&d, &mut a).unwrap();
        assert_eq!(a.created, created);
        assert_eq!(list(&d)[0].id, a.id);
        assert_eq!(list(&d)[0].messages, 3);

        delete(&d, &a.id).unwrap();
        assert_eq!(list(&d).len(), 1);
        assert!(load(&d, &a.id).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn atomic_write_leaves_no_temporary_file() {
        let d = tmp("atomic");
        let mut a = chat("c1", "hello");
        save(&d, &mut a).unwrap();
        a.messages.push(json!({"role": "user", "content": "x".repeat(100_000)}));
        save(&d, &mut a).unwrap();
        let names: Vec<String> =
            std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
        assert_eq!(names, ["c1.json"]);
        // a temporary file left by a crash is not listed
        std::fs::write(d.join(".c2.123.tmp"), "{").unwrap();
        assert_eq!(list(&d).len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn damaged_files_are_skipped() {
        let d = tmp("corrupt");
        let mut a = chat("good", "hello");
        save(&d, &mut a).unwrap();
        std::fs::write(d.join("broken.json"), "{\"title\": \"half").unwrap();
        std::fs::write(d.join("notes.txt"), "x").unwrap();
        std::fs::write(d.join("wrong-type.json"), "[1, 2]").unwrap();
        // messages that are not chat messages are dropped on load
        std::fs::write(
            d.join("odd.json"),
            r#"{"title": "odd", "messages": [{"role": "user", "content": "q"}, 7, {"role": "assistant"}]}"#,
        )
        .unwrap();
        let ids: Vec<String> = list(&d).into_iter().map(|e| e.id).collect();
        assert!(ids.contains(&"good".to_string()) && ids.contains(&"odd".to_string()), "{ids:?}");
        assert_eq!(ids.len(), 2);
        assert!(load(&d, "broken").unwrap_err().contains("damaged"));
        assert_eq!(load(&d, "odd").unwrap().messages.len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn ids_cannot_leave_the_folder() {
        let d = tmp("ids");
        for bad in ["", "../x", "a/b", "a.json", "..", "x y"] {
            assert!(!valid_id(bad), "{bad}");
            assert!(save(&d, &mut chat(bad, "q")).is_err());
            assert!(load(&d, bad).is_err() && delete(&d, bad).is_err());
        }
        assert!(list(&tmp("missing")).is_empty());
    }

    #[test]
    fn page_payload_is_read_leniently() {
        let c = from_page(&json!({"id": "a1", "title": null, "created": 1.7e12, "ctx": null, "parent": "../x",
                                  "effort": "low", "messages": [{"role": "user", "content": "q"}]}))
        .unwrap();
        assert_eq!(
            (c.id.as_str(), c.title.as_str(), c.created, c.ctx, c.parent),
            ("a1", "", 1_700_000_000_000, 0, None)
        );
        assert!(from_page(&json!({"id": "a1"})).is_err());
    }

    fn image(mime: &str) -> Value {
        json!({"mime": mime, "data": "iVBORw0KGgo=", "w": 24, "h": 16})
    }

    #[test]
    fn images_are_stored_with_their_message_and_come_back() {
        let d = tmp("images");
        let mut a = chat("with-images", "");
        a.messages[0] = json!({"role": "user", "content": "", "images": [image("image/png"), image("image/jpeg")]});
        a.messages.push(json!({"role": "user", "content": "and this?", "images": [image("image/png")]}));
        save(&d, &mut a).unwrap();
        // the title of a message of images alone
        assert_eq!(a.title, "[image]");
        let back = load(&d, &a.id).unwrap();
        assert_eq!(back, a);
        assert_eq!(back.messages[0]["images"][1]["mime"], "image/jpeg");
        assert_eq!(back.messages[2]["images"][0]["data"], "iVBORw0KGgo=");
        assert_eq!(list(&d)[0].messages, 3);
        // the first message with text gives the title when it has one
        a.title.clear();
        a.messages[0]["content"] = json!("what is this?");
        save(&d, &mut a).unwrap();
        assert_eq!(a.title, "what is this?");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_chat_without_images_is_stored_as_before() {
        let d = tmp("no-images");
        let mut a = chat("plain", "hello");
        save(&d, &mut a).unwrap();
        let text = std::fs::read_to_string(d.join("plain.json")).unwrap();
        assert!(!text.contains("images"), "{text}");
        // a file written before images existed loads as it is
        std::fs::write(
            d.join("old.json"),
            r#"{"id": "old", "title": "t", "created": 1, "updated": 2, "effort": "low", "ctx": 5, "parent": null,
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "stats": "s"}]}"#,
        )
        .unwrap();
        let old = load(&d, "old").unwrap();
        assert_eq!(
            old.messages,
            [json!({"role": "user", "content": "q"}), json!({"role": "assistant", "content": "a", "stats": "s"})]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn images_that_cannot_be_sent_are_dropped_on_load() {
        let d = tmp("odd-images");
        std::fs::create_dir_all(&d).unwrap();
        let file = json!({"title": "t", "messages": [
            {"role": "user", "content": "a", "images": [{"mime": "image/gif", "data": "R0lG"}, 7]},
            {"role": "user", "content": "b", "images": "no"},
            {"role": "user", "content": "c", "images": [{"mime": "image/png", "data": "AA"}, {"mime": "text/html", "data": "AA"}]}]});
        std::fs::write(d.join("x.json"), file.to_string()).unwrap();
        let c = load(&d, "x").unwrap();
        assert!(c.messages[0].get("images").is_none() && c.messages[1].get("images").is_none());
        assert_eq!(c.messages[2]["images"], json!([{"mime": "image/png", "data": "AA"}]));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn titles() {
        assert_eq!(title_of(&[json!({"role": "user", "content": "a\n\n b"})]), "a b");
        let long = "가".repeat(100);
        let t = title_of(&[json!({"role": "user", "content": long})]);
        assert_eq!(t.chars().count(), 80);
        assert!(t.ends_with('…'));
        // the summary that starts a continued chat is not its title
        let m = [json!({"role": "user", "content": "S", "summary": true}), json!({"role": "user", "content": "q"})];
        assert_eq!(title_of(&m), "q");
    }
}
