//! The queue of files waiting to be read. The reader takes ALL waiting files into one `micrinf ocr a b c …` call when
//! it is free; files added while a call runs wait for the next call; a file that waits or runs is not queued twice.
use std::path::{Path, PathBuf};

use super::Entry;
use super::Status;

#[derive(Default, Debug)]
pub struct Queue {
    waiting: Vec<PathBuf>,
    running: Vec<PathBuf>,
}

/// What [`Queue::add`] did with the files offered.
#[derive(Debug, PartialEq, Eq)]
pub struct Added {
    pub queued: usize,
    /// already waiting or running
    pub duplicates: usize,
}

impl Queue {
    /// Queue `files` (paths as the CLI will record them: absolute).
    pub fn add(&mut self, files: impl IntoIterator<Item = PathBuf>) -> Added {
        let mut added = Added { queued: 0, duplicates: 0 };
        for f in files {
            if self.waiting.contains(&f) || self.running.contains(&f) {
                added.duplicates += 1;
            } else {
                self.waiting.push(f);
                added.queued += 1;
            }
        }
        added
    }

    /// All waiting files for one call, when none runs and some wait; they now run.
    pub fn next_batch(&mut self) -> Option<Vec<PathBuf>> {
        if !self.running.is_empty() || self.waiting.is_empty() {
            return None;
        }
        self.running = std::mem::take(&mut self.waiting);
        Some(self.running.clone())
    }

    /// The call is over: the files that ran.
    pub fn finish(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.running)
    }

    pub fn waiting(&self) -> &[PathBuf] {
        &self.waiting
    }

    pub fn running(&self) -> &[PathBuf] {
        &self.running
    }
}

/// The file's name for the page.
pub fn name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())
}

/// The files of a finished call that left no entry the page can show, neither done nor failed (the CLI stopped before it
/// wrote one, e.g. a file it could not read): the page shows them with the call's error. An entry the call replaced by a
/// newer read of the same path (`replaced_by`) is not the file's own, and a done one with an error is the earlier document that
/// came back when the new conversion failed.
pub fn without_entry<'a>(batch: &'a [PathBuf], entries: &[Entry]) -> Vec<&'a PathBuf> {
    batch
        .iter()
        .filter(|f| {
            !entries.iter().any(|e| {
                e.replaced_by.is_none()
                    && Path::new(&e.path) == f.as_path()
                    && (e.status == Status::Failed || e.status == Status::Done && e.error.is_none())
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    fn entry(path: &str, status: Status) -> Entry {
        Entry { path: path.into(), status, ..Entry::default() }
    }

    #[test]
    fn all_waiting_files_go_into_one_call_in_order() {
        let mut q = Queue::default();
        assert_eq!(q.add([p("/a"), p("/b"), p("/c")]), Added { queued: 3, duplicates: 0 });
        assert_eq!(q.next_batch(), Some(vec![p("/a"), p("/b"), p("/c")]));
        assert!(q.waiting().is_empty());
        assert_eq!(q.running(), [p("/a"), p("/b"), p("/c")]);
    }

    #[test]
    fn nothing_starts_while_a_call_runs_and_what_is_added_waits_for_the_next() {
        let mut q = Queue::default();
        assert_eq!(q.next_batch(), None);
        q.add([p("/a")]);
        q.next_batch().unwrap();
        q.add([p("/b"), p("/c")]);
        assert_eq!(q.next_batch(), None);
        assert_eq!(q.waiting(), [p("/b"), p("/c")]);
        assert_eq!(q.finish(), [p("/a")]);
        assert_eq!(q.next_batch(), Some(vec![p("/b"), p("/c")]));
    }

    #[test]
    fn a_file_that_waits_or_runs_is_not_queued_twice() {
        let mut q = Queue::default();
        assert_eq!(q.add([p("/a"), p("/a"), p("/b")]), Added { queued: 2, duplicates: 1 });
        q.next_batch().unwrap();
        assert_eq!(q.add([p("/b"), p("/c")]), Added { queued: 1, duplicates: 1 });
        assert_eq!(q.waiting(), [p("/c")]);
        // after the call it may be read again
        q.finish();
        assert_eq!(q.add([p("/b")]), Added { queued: 1, duplicates: 0 });
    }

    #[test]
    fn a_file_without_a_done_or_failed_entry_is_shown_with_the_calls_error() {
        let batch = [p("/a.png"), p("/b.pdf"), p("/c.png"), p("/d.png")];
        let entries = [
            entry("/a.png", Status::Done),
            entry("/b.pdf", Status::Failed),
            entry("/c.png", Status::Running),
            Entry { replaced_by: Some("0123456789ab".into()), ..entry("/d.png", Status::Done) },
        ];
        let back = [Entry { error: Some("out of memory".into()), ..entry("/a.png", Status::Done) }];
        assert_eq!(without_entry(&batch[..1], &back), [&p("/a.png")], "the earlier document came back");
        assert_eq!(without_entry(&batch, &entries), [&p("/c.png"), &p("/d.png")]);
        assert_eq!(without_entry(&batch, &[]).len(), 4);
    }

    #[test]
    fn the_name_is_the_files_own() {
        assert_eq!(name(Path::new("/x/y/paper.pdf")), "paper.pdf");
    }
}
