//! One chat model in memory at a time. Two of them lock more memory than a 32 GB Mac has, and the Mac stops responding.
//!
//! Whoever loads a model (`micrinf serve`, `micrinf chat` without a server) first takes a lock file ([`path`]), the same
//! ones for the user whatever the state directory, `$MICRINF_HOME` or port. The system releases it when the process ends,
//! also after a crash, so there are no stale locks. The file's text says who holds it ([`Holder`]). On a Mac with room for
//! more than one model each has a lock file of its own ([`SLOTS`]), so the next one counts all that are there.
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// The process that has a model in memory. Fields it did not write are 0 / None.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Holder {
    pub pid: u32,
    /// about the memory its model takes (0: not known)
    pub bytes: u64,
    /// a server's address (None: a chat with the model in its own process)
    pub url: Option<String>,
    /// the state directory `micrinf stop --state-dir` stops it by
    pub state_dir: Option<PathBuf>,
}

impl Holder {
    fn read(f: &mut File) -> Option<Holder> {
        let mut s = String::new();
        f.rewind().ok()?;
        f.read_to_string(&mut s).ok()?;
        let v: Value = serde_json::from_str(&s).ok()?;
        Some(Holder {
            pid: u32::try_from(v["pid"].as_u64()?).ok()?,
            bytes: v["bytes"].as_u64().unwrap_or(0),
            url: v["url"].as_str().map(String::from),
            state_dir: v["state_dir"].as_str().map(PathBuf::from),
        })
    }

    fn write(&self, f: &mut File) -> io::Result<()> {
        let v = json!({"pid": self.pid, "bytes": self.bytes, "url": self.url,
                       "state_dir": self.state_dir.as_ref().map(|d| d.to_string_lossy())});
        f.set_len(0)?;
        f.rewind()?;
        f.write_all(v.to_string().as_bytes())
    }
}

/// Whether a model of `need` bytes fits beside those of `others`: all within `limit` (0: not known), counting what the
/// system has `wired` when that is more than they say. Never beside a model of unknown size.
pub fn fits(others: &[Holder], need: u64, wired: u64, limit: u64) -> bool {
    let there = others.iter().fold(0u64, |n, h| n.saturating_add(h.bytes));
    need > 0 && others.iter().all(|h| h.bytes > 0) && there.max(wired).saturating_add(need) <= limit
}

/// Whether a model of `need` bytes cannot fit beside what the system has `wired` (which macOS cannot move out).
pub fn too_little(need: u64, wired: u64, physical: u64) -> bool {
    physical > 0 && wired.saturating_add(need) > physical
}

/// The first lock file: `~/.micrinf/model.lock`, not under `$MICRINF_HOME` (a server with another home counts too).
pub fn path() -> Option<PathBuf> {
    std::env::home_dir().filter(|h| !h.as_os_str().is_empty()).map(|h| h.join(".micrinf/model.lock"))
}

/// The most models beside each other: `model.lock`, `model-2.lock`, …
const SLOTS: usize = 4;

fn slots(path: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    (1..=SLOTS).map(|i| if i == 1 { path.into() } else { path.with_file_name(format!("model-{i}.lock")) })
}

/// Who holds the lock file `path` (None: nobody). Looks only: a shared lock, given back at once.
fn look(path: &Path) -> Option<Holder> {
    let mut f = File::open(path).ok()?;
    match f.try_lock_shared() {
        Err(TryLockError::WouldBlock) => Some(Holder::read(&mut f).unwrap_or_default()),
        _ => None,
    }
}

/// The first free lock file with the others that have one, where `may` allows it beside them; else those others. (The
/// lock comes before the question, so of two that start together at least one sees the other.)
fn try_take(
    path: &Path,
    me: &Holder,
    may: &dyn Fn(&[Holder]) -> bool,
) -> io::Result<Result<(File, Vec<Holder>), Vec<Holder>>> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let (mut mine, mut others) = (None, Vec::new());
    for slot in slots(path) {
        if mine.is_some() {
            others.extend(look(&slot));
            continue;
        }
        let mut f = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(slot)?;
        match f.try_lock() {
            Ok(()) => {
                me.write(&mut f)?;
                mine = Some(f);
            }
            Err(TryLockError::WouldBlock) => others.push(Holder::read(&mut f).unwrap_or_default()),
            Err(TryLockError::Error(e)) => return Err(e),
        }
    }
    Ok(match mine {
        Some(f) if others.is_empty() || may(&others) => Ok((f, others)),
        _ => Err(others),
    })
}

/// The lock of this process, kept until it ends.
static HELD: Mutex<Option<File>> = Mutex::new(None);

/// Takes a lock for this process where nobody else has one or `may` allows it beside them, waiting up to `wait` for a
/// server that is just ending. Gives the others, also as the error. A process that has a lock already keeps it (a chat
/// that loads its model again in another mode).
pub fn take(
    path: &Path,
    me: &Holder,
    may: &dyn Fn(&[Holder]) -> bool,
    wait: Duration,
) -> io::Result<Result<Vec<Holder>, Vec<Holder>>> {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_some() {
        return Ok(Ok(vec![]));
    }
    let t0 = Instant::now();
    loop {
        match try_take(path, me, may)? {
            Ok((f, others)) => {
                *held = Some(f);
                return Ok(Ok(others));
            }
            Err(others) if t0.elapsed() >= wait => return Ok(Err(others)),
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

/// Who has a model in memory now.
pub fn holders(path: &Path) -> Vec<Holder> {
    slots(path).filter_map(|p| look(&p)).collect()
}

/// The one to name and to stop first: a server that can be stopped where there is one.
pub fn first_to_stop(others: &[Holder]) -> Option<&Holder> {
    others.iter().find(|h| h.state_dir.is_some()).or(others.first())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALONE: &dyn Fn(&[Holder]) -> bool = &|_| false;

    fn file(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-one-model-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d.join("home/model.lock")
    }

    fn server(pid: u32, gb: u64) -> Holder {
        Holder {
            pid,
            bytes: gb << 30,
            url: Some("http://127.0.0.1:1".into()),
            state_dir: Some(format!("/state {pid}").into()),
        }
    }

    #[test]
    fn the_second_one_learns_who_has_it() {
        let p = file("second");
        assert_eq!(holders(&p), []);
        let first = try_take(&p, &server(11, 16), ALONE).unwrap().unwrap();
        assert_eq!(holders(&p), [server(11, 16)]);
        assert_eq!(try_take(&p, &server(22, 22), ALONE).unwrap().unwrap_err(), [server(11, 16)]);
        // asking did not change what the file says, and the refused one holds nothing
        assert_eq!(holders(&p), [server(11, 16)]);
        // the end of the first one frees it; the text it left does not count
        drop(first);
        assert_eq!(holders(&p), []);
        // a shorter text leaves nothing of the longer one behind
        let chat = Holder { pid: 3, ..Default::default() };
        let _third = try_take(&p, &chat, ALONE).unwrap().unwrap();
        assert_eq!(holders(&p), [chat]);
    }

    /// Two models that fit beside each other both count for the third, also after the first one ended.
    #[test]
    fn every_model_beside_another_has_a_lock_of_its_own() {
        let p = file("beside");
        let may = |o: &[Holder]| fits(o, 16 << 30, 0, 40 << 30);
        let (first, others) = try_take(&p, &server(1, 16), &may).unwrap().unwrap();
        assert_eq!(others, []);
        let (_second, others) = try_take(&p, &server(2, 16), &may).unwrap().unwrap();
        assert_eq!(others, [server(1, 16)]);
        assert_eq!(try_take(&p, &server(3, 16), &may).unwrap().unwrap_err(), [server(1, 16), server(2, 16)]);
        drop(first);
        assert_eq!(holders(&p), [server(2, 16)]);
        assert_eq!(try_take(&p, &server(3, 16), ALONE).unwrap().unwrap_err(), [server(2, 16)]);
        let (_third, others) = try_take(&p, &server(3, 16), &may).unwrap().unwrap();
        assert_eq!(others, [server(2, 16)]);
    }

    #[test]
    fn a_lock_without_a_readable_text_still_counts() {
        let p = file("text");
        let (mut f, _) = try_take(&p, &server(1, 1), ALONE).unwrap().unwrap();
        f.set_len(0).unwrap();
        f.rewind().unwrap();
        f.write_all(b"{half").unwrap();
        let h = holders(&p);
        assert_eq!(h, [Holder::default()]);
        assert!(!fits(&h, 1, 0, u64::MAX));
    }

    /// The only test that uses the lock of the process (there is one for all tests).
    #[test]
    fn waits_for_one_that_ends_and_keeps_its_own() {
        let p = file("wait");
        let first = try_take(&p, &server(1, 16), ALONE).unwrap().unwrap();
        assert_eq!(take(&p, &server(2, 16), ALONE, Duration::ZERO).unwrap(), Err(vec![server(1, 16)]));
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            drop(first);
        });
        assert_eq!(take(&p, &server(2, 16), ALONE, Duration::from_secs(20)).unwrap(), Ok(vec![]));
        t.join().unwrap();
        assert_eq!(take(&p, &server(2, 22), ALONE, Duration::ZERO).unwrap(), Ok(vec![]));
        assert_eq!(holders(&p), [server(2, 16)]);
    }

    #[test]
    fn two_models_only_where_both_fit() {
        let gb = 1u64 << 30;
        let h = [server(1, 16)];
        assert!(!fits(&h, 16 * gb, 4 * gb, 25 * gb), "a 32 GB Mac");
        assert!(fits(&h, 16 * gb, 20 * gb, 48 * gb), "a 64 GB Mac");
        assert!(!fits(&h, 16 * gb, 40 * gb, 48 * gb), "other programs take the room");
        assert!(!fits(&[server(1, 16), server(2, 17)], 16 * gb, 0, 48 * gb), "a third one");
        assert!(!fits(&h, 16 * gb, 0, 0), "limit not known");
        assert!(!fits(&h, 0, 0, 48 * gb), "size not known");
    }

    #[test]
    fn a_server_that_can_be_stopped_is_named_first() {
        let chat = Holder { pid: 3, bytes: 1, ..Default::default() };
        assert_eq!(first_to_stop(&[chat.clone(), server(4, 1)]), Some(&server(4, 1)));
        assert_eq!(first_to_stop(std::slice::from_ref(&chat)), Some(&chat));
        assert_eq!(first_to_stop(&[]), None);
    }
}
