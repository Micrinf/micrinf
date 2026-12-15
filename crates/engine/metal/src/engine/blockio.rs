//! Small random reads of table rows (embedding rows, n-gram rows) from the SSD.
//!
//! A row is read as the whole 4 KB blocks around it into a 16 KB aligned buffer: an `F_NOCACHE` read that is aligned on
//! both sides goes straight from the SSD to the buffer, an unaligned one is served through page cache pages that are
//! allocated and thrown away (M5 MacBook Air, 64 threads, real prompts: 255 K against 190 K reads/s for the 132-byte
//! n-gram rows).
use std::fs::File;
use std::os::unix::fs::FileExt;

use crate::gpu::{Error, Result};

/// The unit of the reads (the SSD's block size; also the blocks of the C8 n-gram table).
const BLOCK: usize = 4096;
const PAGE: usize = 16384;

#[derive(Clone)]
#[repr(C, align(16384))]
struct Page([u8; PAGE]);

/// A page-aligned read buffer, reused from row to row (it grows to the largest row).
#[derive(Default)]
pub struct BlockBuf(Vec<Page>);

impl BlockBuf {
    /// The `len` bytes of `file` at `off`.
    pub fn read(&mut self, file: &File, off: u64, len: usize) -> std::io::Result<&[u8]> {
        let head = (off % BLOCK as u64) as usize;
        let (start, need) = (off - head as u64, head + len);
        let want = need.next_multiple_of(BLOCK);
        if self.0.len() * PAGE < want {
            self.0.resize(want.div_ceil(PAGE), Page([0; PAGE]));
        }
        // SAFETY: at least `want` initialized bytes (`Page` is PAGE bytes without padding), borrowed mutably with self
        let buf = unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u8>(), want) };
        let mut got = 0;
        // (the last block of a file may be short: only the row itself must be there)
        while got < need {
            match file.read_at(&mut buf[got..], start + got as u64) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(&buf[head..need])
    }
}

/// Runs `f` on every job, on up to `threads` threads with a read buffer each (one job: on the calling thread). The
/// first error ends that thread's jobs and is returned.
pub fn each<J: Send>(jobs: Vec<J>, threads: usize, f: impl Fn(J, &mut BlockBuf) -> Result<()> + Sync) -> Result<()> {
    let n = threads.min(jobs.len());
    if n <= 1 {
        let mut b = BlockBuf::default();
        return jobs.into_iter().try_for_each(|j| f(j, &mut b));
    }
    let mut parts: Vec<Vec<J>> = (0..n).map(|_| Vec::with_capacity(jobs.len().div_ceil(n))).collect();
    jobs.into_iter().enumerate().for_each(|(i, j)| parts[i % n].push(j));
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = parts
            .into_iter()
            .map(|p| {
                s.spawn(move || {
                    let mut b = BlockBuf::default();
                    p.into_iter().try_for_each(|j| f(j, &mut b))
                })
            })
            .collect();
        let rs: Vec<Result<()>> =
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("row read thread".into())))).collect();
        rs.into_iter().collect()
    })
}

/// Splits `rows` (the table row of each output row) into the first output row of every different one and the repeats
/// as (output row, output row that has the same values).
pub fn distinct<K: Copy + Eq + std::hash::Hash>(rows: impl Iterator<Item = (usize, K)>) -> Distinct<K> {
    let mut at = std::collections::HashMap::<K, usize>::new();
    let mut d = Distinct { first: Vec::new(), again: Vec::new() };
    for (o, k) in rows {
        match at.entry(k) {
            std::collections::hash_map::Entry::Occupied(e) => d.again.push((o, *e.get())),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(o);
                d.first.push((o, k));
            }
        }
    }
    d
}

/// Result of [`distinct`].
pub struct Distinct<K> {
    pub first: Vec<(usize, K)>,
    pub again: Vec<(usize, usize)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_rows_at_any_offset() {
        let p = std::env::temp_dir().join(format!("micrinf-blockio-{}", std::process::id()));
        let data: Vec<u8> = (0..3 * PAGE + 777).map(|i| (i * 31 + i / 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        for nocache in [false, true] {
            let f = File::open(&p).unwrap();
            if nocache {
                super::super::ngram::set_nocache(&f);
            }
            let mut b = BlockBuf::default();
            for (off, len) in
                [(0, 1), (4095, 2), (100, 132), (4096, 4096), (5000, PAGE + 1), (data.len() - 5, 5), (data.len(), 0)]
            {
                assert_eq!(b.read(&f, off as u64, len).unwrap(), &data[off..off + len], "{off} {len}");
            }
            // past the end: an error, not stale bytes of the buffer
            assert!(b.read(&f, data.len() as u64 - 5, 6).is_err());
            assert!(b.read(&f, 1 << 20, 1).is_err());
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn each_runs_every_job_once_and_reports_errors() {
        for n in [0usize, 1, 5, 200] {
            let mut out = vec![0u32; n];
            each(out.iter_mut().enumerate().collect(), 8, |(i, o), _| {
                *o += i as u32 + 1;
                Ok(())
            })
            .unwrap();
            assert!(out.iter().enumerate().all(|(i, &o)| o == i as u32 + 1));
        }
        let r = each((0..100).collect(), 8, |i, _| if i == 63 { Err(Error("63".into())) } else { Ok(()) });
        assert_eq!(r.unwrap_err().0, "63");
        let r = each((0..100).collect(), 8, |i, _| if i == 63 { panic!("job") } else { Ok(()) });
        assert!(r.is_err());
    }

    #[test]
    fn distinct_rows() {
        let d = distinct([7, 3, 7, 7, 9, 3].into_iter().enumerate());
        assert_eq!(d.first, [(0, 7), (1, 3), (4, 9)]);
        assert_eq!(d.again, [(2, 0), (3, 0), (5, 1)]);
    }
}
