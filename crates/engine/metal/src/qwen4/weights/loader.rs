//! Parallel weight reads: every large read of a model load (expert store, dense arena, MTP head, n-gram resident
//! tiers) is added to one [`Plan`] as (file range -> destination memory) pieces, and a pool of threads reads them with
//! `F_NOCACHE` in the background while the caller builds pipelines and buffers.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::device::gpu::{Error, Result};
use crate::qwen4::weights::ngram::open_nocache;

/// Alignment of window offsets / lengths and of in-place destinations.
const ALIGN: u64 = 16384;
/// Bytes per read request.
const WINDOW: u64 = 4 << 20;
/// A hole between two pieces larger than this ends a window (the hole is not read).
const GAP: u64 = 1 << 20;
/// Aligned pieces at least this large are read in place (smaller ones share a window with their neighbours).
const DIRECT_MIN: usize = 256 << 10;
/// Reader threads (= requests in flight).
pub const THREADS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct Piece {
    file: usize,
    off: u64,
    dst: usize,
    len: usize,
}

impl Piece {
    fn direct(&self) -> bool {
        self.off.is_multiple_of(ALIGN) && (self.dst as u64).is_multiple_of(ALIGN) && self.len >= DIRECT_MIN
    }
}

/// One read request: `len` bytes at `off`, copied out to `pieces` (or read straight into the single direct piece).
struct Job {
    file: usize,
    off: u64,
    len: usize,
    direct: bool,
    pieces: Vec<Piece>,
}

/// Measured on the M5 MacBook Air SSD (512 GB, cold page cache): `F_NOCACHE` `pread` reaches ~6.85 GB/s with 4-8
/// requests of 1-4 MB in flight (1 request: ~5.5 GB/s; 16-32 in flight or 16-64 MB requests: 5.6-6.3 GB/s). Reads go
/// around the page cache only when the file offset and the destination are block aligned; unaligned ones are served
/// through it (and leave the pages cached). So pieces are read in 4 MB windows aligned to 16 KB into a per-thread
/// staging buffer and copied out, except large pieces that are aligned on both sides, which are read in place.
///
/// Reads to do (see the module doc).
#[derive(Default)]
pub struct Plan {
    files: Vec<(File, u64, String)>,
    pieces: Vec<Piece>,
}

/// Bytes and time of a finished [`Plan`].
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// bytes delivered to the destinations
    pub bytes: u64,
    /// bytes read from the files (windows include small holes)
    pub read: u64,
    pub seconds: f64,
}

impl Stats {
    pub fn gbps(&self) -> f64 {
        self.read as f64 / 1e9 / self.seconds.max(1e-9)
    }
}

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }

    /// Opens `path` (read-only, `F_NOCACHE`) for pieces of this plan; returns its file index.
    pub fn open(&mut self, path: &Path) -> Result<usize> {
        let f = open_nocache(path)?;
        let size = f.metadata()?.len();
        self.files.push((f, size, path.display().to_string()));
        Ok(self.files.len() - 1)
    }

    /// Adds an open file (`F_NOCACHE` is set on it) for pieces of this plan; returns its file index.
    pub fn add_file(&mut self, f: File, name: &str) -> Result<usize> {
        crate::qwen4::weights::ngram::set_nocache(&f);
        let size = f.metadata()?.len();
        self.files.push((f, size, name.to_string()));
        Ok(self.files.len() - 1)
    }

    /// Adds the read of `len` bytes at `off` of file `file` into `dst`.
    ///
    /// # Safety
    /// `dst .. dst + len` must stay valid and must not be accessed by anyone else (CPU or GPU) until the plan has run
    /// (`run` / [`Loading::wait`] returned or the [`Loading`] was dropped), and must not overlap the destination of
    /// another piece (pieces are written by several threads). A plan whose destinations were freed (e.g. after an
    /// error while it was being built) must be dropped without running it.
    pub unsafe fn add(&mut self, file: usize, off: u64, dst: *mut u8, len: usize) -> Result<()> {
        let (_, size, name) = &self.files[file];
        if off.checked_add(len as u64).is_none_or(|e| e > *size) {
            return Err(Error(format!("{name}: read of {len} bytes at {off} past the end ({size} bytes)")));
        }
        if len > 0 {
            self.pieces.push(Piece { file, off, dst: dst as usize, len });
        }
        Ok(())
    }

    /// Bytes to deliver.
    pub fn bytes(&self) -> u64 {
        self.pieces.iter().map(|p| p.len as u64).sum()
    }

    fn jobs(&mut self) -> Vec<Job> {
        self.pieces.sort_by_key(|p| (p.file, p.off));
        let mut jobs = Vec::new();
        let mut i = 0;
        let mut rest: Option<Piece> = None; // remainder of a piece split at a window end
        loop {
            let Some(p) = rest.take().or_else(|| {
                i += 1;
                self.pieces.get(i - 1).copied()
            }) else {
                break;
            };
            if p.direct() {
                let mut done = 0;
                while done < p.len {
                    let n = (p.len - done).min(WINDOW as usize);
                    let q = Piece { off: p.off + done as u64, dst: p.dst + done, len: n, ..p };
                    jobs.push(Job { file: p.file, off: q.off, len: n, direct: true, pieces: vec![q] });
                    done += n;
                }
                continue;
            }
            let start = p.off / ALIGN * ALIGN;
            let limit = start + WINDOW;
            let mut job = Job { file: p.file, off: start, len: 0, direct: false, pieces: Vec::new() };
            let mut end = start;
            let mut p = p;
            loop {
                let pe = p.off + p.len as u64;
                if pe <= limit {
                    job.pieces.push(p);
                    end = end.max(pe);
                } else {
                    let n = (limit - p.off) as usize;
                    job.pieces.push(Piece { len: n, ..p });
                    end = limit;
                    rest = Some(Piece { off: limit, dst: p.dst + n, len: p.len - n, ..p });
                    break;
                }
                match self.pieces.get(i) {
                    Some(t) if t.file == p.file && t.off < limit && t.off <= end + GAP && !t.direct() => {
                        p = *t;
                        i += 1;
                    }
                    _ => break,
                }
            }
            let size = self.files[job.file].1;
            job.len = ((end - start).div_ceil(ALIGN) * ALIGN).min(size - start) as usize;
            jobs.push(job);
        }
        jobs
    }

    /// Starts the reads on [`THREADS`] background threads.
    pub fn start(mut self) -> Loading {
        let jobs = self.jobs();
        let bytes = self.bytes();
        let files = std::mem::take(&mut self.files);
        let h = std::thread::Builder::new()
            .name("micrinf-load".into())
            .spawn(move || run_jobs(&files, &jobs, bytes))
            .expect("loader thread");
        Loading { handle: Some(h) }
    }

    /// Runs the reads and waits for them.
    pub fn run(self) -> Result<Stats> {
        self.start().wait()
    }
}

fn run_jobs(files: &[(File, u64, String)], jobs: &[Job], bytes: u64) -> Result<Stats> {
    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let errs: Vec<Option<Error>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS.min(jobs.len()).max(1))
            .map(|_| {
                s.spawn(|| -> Option<Error> {
                    let layout = std::alloc::Layout::from_size_align(WINDOW as usize, ALIGN as usize).unwrap();
                    let mut stage: Option<*mut u8> = None;
                    let r = (|| -> Result<()> {
                        loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            let Some(job) = jobs.get(j) else { return Ok(()) };
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let (f, _, name) = &files[job.file];
                            let err = |e: std::io::Error| Error(format!("{name}: read at {}: {e}", job.off));
                            if job.direct {
                                let p = &job.pieces[0];
                                // SAFETY: Plan::add's contract (the destination is ours until the plan has run)
                                let dst = unsafe { std::slice::from_raw_parts_mut(p.dst as *mut u8, p.len) };
                                f.read_exact_at(dst, p.off).map_err(err)?;
                                continue;
                            }
                            let buf = *stage.get_or_insert_with(|| {
                                // SAFETY: non-zero size
                                let b = unsafe { std::alloc::alloc(layout) };
                                if b.is_null() {
                                    std::alloc::handle_alloc_error(layout);
                                }
                                b
                            });
                            // SAFETY: the staging buffer holds WINDOW >= job.len bytes and is this thread's own
                            let win = unsafe { std::slice::from_raw_parts_mut(buf, job.len) };
                            f.read_exact_at(win, job.off).map_err(err)?;
                            for p in &job.pieces {
                                let o = (p.off - job.off) as usize;
                                // SAFETY: as above; pieces lie inside the window
                                unsafe { std::ptr::copy_nonoverlapping(buf.add(o), p.dst as *mut u8, p.len) };
                            }
                        }
                    })();
                    if let Some(b) = stage {
                        // SAFETY: allocated above with `layout`
                        unsafe { std::alloc::dealloc(b, layout) };
                    }
                    r.err().inspect(|_| failed.store(true, Ordering::Relaxed))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Some(Error("loader thread panicked".into())))).collect()
    });
    if let Some(e) = errs.into_iter().flatten().next() {
        return Err(e);
    }
    let read = jobs.iter().map(|j| j.len as u64).sum();
    Ok(Stats { bytes, read, seconds: t0.elapsed().as_secs_f64() })
}

/// Reads of a started [`Plan`]; dropping it waits for them.
pub struct Loading {
    handle: Option<JoinHandle<Result<Stats>>>,
}

impl Loading {
    pub fn wait(mut self) -> Result<Stats> {
        self.join()
    }

    fn join(&mut self) -> Result<Stats> {
        match self.handle.take() {
            Some(h) => h.join().unwrap_or_else(|_| Err(Error("loader thread panicked".into()))),
            None => Err(Error("loading already joined".into())),
        }
    }
}

impl Drop for Loading {
    fn drop(&mut self) {
        if self.handle.is_some() {
            let _ = self.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_piece() {
        let dir = std::env::temp_dir().join(format!("micrinf-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        let n = 3 * WINDOW as usize + 12345;
        let data: Vec<u8> = (0..n).map(|i| (i * 7 + i / 4096) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        // unaligned pieces, an aligned direct piece, a piece crossing window ends, a hole larger than GAP
        let spans = [
            (3usize, 100usize),
            (200, 5000),
            (16384, 1 << 20),
            (WINDOW as usize - 10, WINDOW as usize + 20),
            (n - 1000, 1000),
        ];
        let mut out: Vec<Vec<u8>> = spans.iter().map(|&(_, l)| vec![0u8; l]).collect();
        // an aligned destination for the direct piece
        let layout = std::alloc::Layout::from_size_align(1 << 20, ALIGN as usize).unwrap();
        // SAFETY: non-zero size
        let direct = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!direct.is_null());
        let mut plan = Plan::new();
        let f = plan.open(&path).unwrap();
        for (k, &(o, l)) in spans.iter().enumerate() {
            let dst = if k == 2 { direct } else { out[k].as_mut_ptr() };
            // SAFETY: disjoint destinations of l bytes (`out[k]`, or the 1 MB `direct` block for the 1 MB piece) that
            // nothing else touches until `run` returns
            unsafe { plan.add(f, o as u64, dst, l).unwrap() };
        }
        let st = plan.run().unwrap();
        assert_eq!(st.bytes, spans.iter().map(|s| s.1 as u64).sum::<u64>());
        for (k, &(o, l)) in spans.iter().enumerate() {
            // SAFETY: `direct` holds 1 MB (= l for piece 2), initialized (zeroed, then read into)
            let got = if k == 2 { unsafe { std::slice::from_raw_parts(direct, l) } } else { &out[k][..] };
            assert_eq!(got, &data[o..o + l], "piece {k}");
        }
        // SAFETY: allocated above with `layout`, no view of it left
        unsafe { std::alloc::dealloc(direct, layout) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
