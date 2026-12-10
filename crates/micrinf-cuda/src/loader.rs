// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Parallel weight loading: a plan of (file range -> host memory | device memory) pieces read by a pool of threads
//! with `pread` (device pieces go through a per-thread page-locked staging buffer and cuMemcpyHtoD).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::cuda::{Cuda, HostBuf};
use crate::util::{Error, Result};

#[derive(Clone, Copy)]
enum Dst {
    Host(*mut u8),
    Dev(u64),
}

struct Piece {
    file: usize,
    off: u64,
    len: usize,
    dst: Dst,
}

#[derive(Default)]
pub struct Plan {
    files: Vec<(PathBuf, File)>,
    pieces: Vec<Piece>,
}
// SAFETY: host destinations are owned by the caller and outlive `run`; no two pieces overlap
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

const STAGE: usize = 32 << 20;

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }

    /// Opens `path` (once) and returns its index.
    pub fn open(&mut self, path: &Path) -> Result<usize> {
        if let Some(i) = self.files.iter().position(|(p, _)| p == path) {
            return Ok(i);
        }
        let f = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        self.files.push((path.to_path_buf(), f));
        Ok(self.files.len() - 1)
    }

    /// Reads `len` bytes at `off` of file `f` into host memory `dst` when the plan runs.
    ///
    /// # Safety
    /// `dst` must be valid for `len` bytes until [`Plan::run`] returns and not be accessed meanwhile.
    pub unsafe fn add(&mut self, f: usize, off: u64, dst: *mut u8, len: usize) -> Result<()> {
        self.pieces.push(Piece { file: f, off, len, dst: Dst::Host(dst) });
        Ok(())
    }

    /// Reads `len` bytes at `off` of file `f` into device memory at `dst` when the plan runs.
    pub fn add_dev(&mut self, f: usize, off: u64, dst: u64, len: usize) {
        let mut o = 0;
        while o < len {
            let n = STAGE.min(len - o);
            self.pieces.push(Piece { file: f, off: off + o as u64, len: n, dst: Dst::Dev(dst + o as u64) });
            o += n;
        }
    }

    pub fn bytes(&self) -> u64 {
        self.pieces.iter().map(|p| p.len as u64).sum()
    }

    /// Runs every piece with `threads` threads; returns (bytes, seconds).
    pub fn run(self, cuda: &Cuda, threads: usize) -> Result<(u64, f64)> {
        let t0 = Instant::now();
        let bytes = self.bytes();
        let next = AtomicUsize::new(0);
        let me = &self;
        let r: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads.max(1))
                .map(|_| {
                    let next = &next;
                    s.spawn(move || -> Result<()> {
                        cuda.bind()?;
                        let mut stage: Option<HostBuf> = None;
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(p) = me.pieces.get(i) else { return Ok(()) };
                            let (path, f) = &me.files[p.file];
                            match p.dst {
                                Dst::Host(d) => {
                                    // SAFETY: the caller guarantees the destination (Plan::add)
                                    let b = unsafe { std::slice::from_raw_parts_mut(d, p.len) };
                                    f.read_exact_at(b, p.off).map_err(|e| Error(format!("{}: {e}", path.display())))?;
                                }
                                Dst::Dev(d) => {
                                    if stage.is_none() {
                                        stage = Some(HostBuf::new(STAGE)?);
                                    }
                                    let st = stage.as_ref().unwrap();
                                    let b = st.slice::<u8>(0, p.len);
                                    f.read_exact_at(b, p.off).map_err(|e| Error(format!("{}: {e}", path.display())))?;
                                    crate::cuda::copy_h2d(d, b)?;
                                }
                            }
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("loader thread panicked".into())))).collect()
        });
        for x in r {
            x?;
        }
        Ok((bytes, t0.elapsed().as_secs_f64()))
    }
}
