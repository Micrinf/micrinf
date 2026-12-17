// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! A sequence's conversation on disk: swap of an idle sequence's KV to the SSD, and persistent conversations (the
//! prefix cache across restarts). The CUDA counterpart of micrinf-engine's engine/swap.rs, with the same file pair
//! and the same KV row order.
//!
//! # Files
//!
//! `<path>.kv` holds the KV rows `[0, rows)` of the sequence, chunk after chunk, in the Metal engine's `save_rows`
//! order: per attention layer K head 0, K head 1, V head 0, V head 1 (`rows` x row bytes each), the pooled group keys
//! (`ceil(rows / 4)` x 256 bytes); then, with the MTP head, its K h0, K h1, V h0, V h1. Logical row order: the file
//! does not depend on the capacity, a page table or the raw indexer key ring. The raw indexer keys are not in it: only
//! the incomplete group's rows are ever read again, and they are in the state file.
//!
//! `<path>.state` (persist only; little-endian u64 fields as in the Metal `MKVSTAT1` file):
//! - magic `MKVCUDA1` (Metal's is `MKVSTAT1`: neither engine loads the other's files), format version, engine tag
//!   (`cuda`), model identity ([`model_identity`]: cpp-meta, expert store, dense and MTP headers), KV format (the
//!   INT8 group size, 0 = fp16), KV page rows (0: the rows are written in logical order whatever the pool's pages)
//! - then Metal's body: position, rows, row bytes, capacity, the chunk units (bytes per unit, rows per unit), the
//!   n-gram context, the light state buffers (per DeltaNet layer its current DeltaNet state and conv state, the PLE
//!   conv state, per attention layer the raw indexer keys of the incomplete group, then the MTP pending bus)
//! - then the MTP head's row count and pending flag, the token history (may be empty), the `.kv` size and checksum,
//!   and a checksum of everything before it.
//!
//! Every check fails cleanly: another magic, version, engine, model, KV format or row layout loads nothing
//! (`Ok(None)`); a truncated or corrupt file is an error. Either way the sequence is left empty.
//!
//! # I/O
//!
//! The rows go between the device and the file through two pinned staging buffers: device-to-host copies on the
//! engine stream overlap the writes of the other buffer (reads likewise), files opened with O_DIRECT (no second copy
//! in the page cache; `MICRINF_KV_DIRECT=0`, or a file system without it, falls back to buffered I/O with
//! `POSIX_FADV_DONTNEED`). The checksum is computed per 1 MiB block on a few threads while the other buffer moves.
//!
//! # Swap
//!
//! [`Engine::swap_out`] writes the rows of the selected sequence to `<swap dir>/micrinf-kvswap-<pid>/seq<i>.kv` and
//! releases its KV (Offload: the elastic backing; the paged pool of P2b: its pages); the recurrent state, position and
//! n-gram context stay on the device / host (they are not in the pool). [`Engine::swap_in`] (the next reserve or
//! generation of the sequence) reads them back; the file goes when it is read back, when the conversation ends
//! (reset / restore) or when the engine drops. The swap dir is `MICRINF_KV_SWAP_DIR`, else `EngineOpts::cache_dir`
//! (the server: `<state dir>/cache`, i.e. on the state volume in Docker, not a tmpfs), else the temp dir.
//!
//! # Layout behind [`RowChunk`]
//!
//! Every transfer goes through [`Engine::row_chunks`]: one [`RowChunk`] per file chunk with the device address of its
//! rows and, with a paged pool (P2b), the sequence's page table. Only `row_chunks` and [`Engine::ik_row`] (the raw
//! indexer key ring of P4) know where rows live.
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use crate::run::*;

/// Magic of a CUDA state file (the Metal engine writes `MKVSTAT1`).
pub const STATE_MAGIC: &[u8; 8] = b"MKVCUDA1";
/// Magic of a Metal state file (refused: another engine's state layout and numerics).
const METAL_MAGIC: &[u8; 8] = b"MKVSTAT1";
/// Version of the CUDA state file layout.
pub const FORMAT_VERSION: u64 = 1;
const ENGINE_TAG: u64 = u64::from_le_bytes(*b"cuda\0\0\0\0");
/// Free disk space kept after writing a swap file.
pub const MIN_FREE: u64 = 3_000_000_000;
/// Bytes of one staging buffer (a multiple of [`HASH_BLOCK`] and of [`ALIGN`]).
const STAGE: usize = 32 << 20;
/// Checksum block.
const HASH_BLOCK: usize = 1 << 20;
/// O_DIRECT transfer alignment (file offsets, lengths, buffer addresses).
const ALIGN: usize = 4096;

/// Largest total of swapped KV (bytes): `MICRINF_KV_SWAP_MAX_GB`, default 8 GB.
pub fn max_bytes() -> u64 {
    std::env::var("MICRINF_KV_SWAP_MAX_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(8e9, |g| g * 1e9) as u64
}

fn enabled() -> bool {
    std::env::var("MICRINF_KV_SWAP").map_or(true, |v| v != "0")
}

fn direct_io() -> bool {
    std::env::var("MICRINF_KV_DIRECT").map_or(true, |v| v != "0")
}

// ------------------------------------------------------------------------------------------------- row layout
/// One chunk of the file: `bytes` per unit of `rows` rows (1; 4 for the pooled group keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub bytes: usize,
    pub rows: usize,
}

impl Unit {
    /// Bytes of `rows` rows.
    pub fn len(&self, rows: usize) -> usize {
        rows.div_ceil(self.rows) * self.bytes
    }
}

/// Where one chunk's rows live on the device.
pub(crate) struct RowChunk<'a> {
    pub unit: Unit,
    /// device address of (physical) unit 0
    pub base: u64,
    /// paged KV (P2b): the sequence's page table and units per page; None: logical unit i at `base + i * bytes`
    pub pages: Option<(&'a [u32], usize)>,
}

impl RowChunk<'_> {
    /// Device runs (address, bytes) of the logical units `[from, from + n)`, in order.
    fn runs(&self, from: usize, n: usize) -> Vec<(u64, usize)> {
        let b = self.unit.bytes;
        match self.pages {
            _ if n == 0 => Vec::new(),
            None => vec![(self.base + (from * b) as u64, n * b)],
            Some((pt, upp)) => phys_runs(pt, upp, from, n)
                .into_iter()
                .map(|(_, p, len)| (self.base + (p * b) as u64, len * b))
                .collect(),
        }
    }
}

/// Physical runs of the logical units `[from, from + n)` through page table `pt` of `upp` units per page:
/// (offset from `from`, physical unit, units), physically adjacent pages merged (micrinf-engine's `phys_runs`).
pub(crate) fn phys_runs(pt: &[u32], upp: usize, from: usize, n: usize) -> Vec<(usize, usize, usize)> {
    let mut v: Vec<(usize, usize, usize)> = Vec::new();
    let (mut l, end) = (from, from + n);
    while l < end {
        let within = l % upp;
        let take = (upp - within).min(end - l);
        let phys = pt[l / upp] as usize * upp + within;
        match v.last_mut() {
            Some(last) if last.1 + last.2 == phys => last.2 += take,
            _ => v.push((l - from, phys, take)),
        }
        l += take;
    }
    v
}

// ------------------------------------------------------------------------------------------------- checksum
const P1: u64 = 0x9E37_79B9_7F4A_7C15;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// 64-bit hash of one block (4 independent lanes; corruption detection, not cryptographic).
fn hash_block(d: &[u8]) -> u64 {
    let mut l = [P1, P2, P1 ^ P2, P1.wrapping_add(P2)];
    let mut it = d.chunks_exact(32);
    for c in &mut it {
        for (i, x) in l.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
            *x = (*x ^ w).wrapping_mul(P1).rotate_left(29);
        }
    }
    let mut h = l[0] ^ l[1].rotate_left(17) ^ l[2].rotate_left(31) ^ l[3].rotate_left(47);
    for &b in it.remainder() {
        h = (h ^ b as u64).wrapping_mul(P2);
    }
    fmix(h ^ d.len() as u64)
}

/// Checksum of a byte stream fed in pieces whose lengths are multiples of [`HASH_BLOCK`] (but the last).
struct StreamHash {
    h: u64,
    n: u64,
}

impl StreamHash {
    fn new() -> StreamHash {
        StreamHash { h: 0x6d6b_7663_7564_6131, n: 0 }
    }
    fn feed(&mut self, d: &[u8]) {
        let nb = d.len().div_ceil(HASH_BLOCK);
        let mut out = vec![0u64; nb];
        let per = nb.div_ceil(4).max(1);
        std::thread::scope(|s| {
            for (t, o) in out.chunks_mut(per).enumerate() {
                s.spawn(move || {
                    for (k, x) in o.iter_mut().enumerate() {
                        let b = t * per + k;
                        *x = hash_block(&d[b * HASH_BLOCK..((b + 1) * HASH_BLOCK).min(d.len())]);
                    }
                });
            }
        });
        for b in out {
            self.h = fmix(self.h.rotate_left(23) ^ b);
        }
        self.n += d.len() as u64;
    }
    fn finish(&self) -> u64 {
        fmix(self.h ^ self.n)
    }
}

/// Checksum of a byte string.
fn hash_bytes(d: &[u8]) -> u64 {
    let mut h = StreamHash::new();
    h.feed(d);
    h.finish()
}

/// Identity of the model the engine runs: a hash of `cpp-meta.txt`, the expert store's `store.json` and
/// `index.npy`, the dense file's header and a few samples of its data, and the MTP file's header when the head is
/// loaded. A persisted conversation loads only into the same identity.
pub fn model_identity(weights: &Path, store: &Path, mtp: Option<&Path>) -> u64 {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    for f in [weights.join("cpp-meta.txt"), store.join("store.json"), store.join("index.npy")] {
        parts.push(std::fs::read(&f).unwrap_or_default());
    }
    let header = |p: &Path, samples: bool| -> Vec<u8> {
        let Ok(f) = File::open(p) else { return Vec::new() };
        let mut n = [0u8; 8];
        if f.read_exact_at(&mut n, 0).is_err() {
            return Vec::new();
        }
        let hl = (u64::from_le_bytes(n) as usize).min(64 << 20);
        let mut v = vec![0u8; 8 + hl];
        let _ = f.read_exact_at(&mut v, 0);
        if samples {
            let len = f.metadata().map(|m| m.len()).unwrap_or(0);
            for k in 1..8u64 {
                let mut s = vec![0u8; 4096];
                if f.read_exact_at(&mut s, len / 8 * k).is_ok() {
                    v.extend_from_slice(&s);
                }
            }
        }
        v
    };
    parts.push(header(&weights.join("dense-remote.safetensors"), true));
    if let Some(m) = mtp {
        parts.push(header(m, false));
    }
    let mut h = StreamHash::new();
    for p in &parts {
        h.feed(&(p.len() as u64).to_le_bytes());
        h.feed(p);
    }
    h.finish()
}

// ------------------------------------------------------------------------------------------------- files
/// KV rows in a file (a swap file or a persisted `.kv`): its layout, size and checksum.
#[derive(Clone, Debug)]
pub(crate) struct KvFile {
    pub path: PathBuf,
    /// rows saved
    pub rows: usize,
    /// per chunk, in file order
    pub units: Vec<Unit>,
    pub bytes: u64,
    pub hash: u64,
}

/// A swapped-out sequence: its file (deleted on drop) and the raw indexer keys of its incomplete group (in RAM:
/// the Offload strategy's elastic KV releases their backing with the rows).
pub(crate) struct Swapped {
    pub f: KvFile,
    pub ik_tail: Vec<Vec<u8>>,
    /// paged KV pool: leading rows whose pages stay mapped (shared with other sequences; not read back)
    pub kept: usize,
}

impl Drop for Swapped {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.f.path);
        // the per-process directory goes with its last file
        if let Some(d) = self.f.path.parent() {
            let _ = std::fs::remove_dir(d);
        }
    }
}

/// The engine's swap state (`cur` is the selected sequence's: the others' are parked with them, context/seq.rs).
pub(crate) struct SwapState {
    /// swap files' directory (`<base>/micrinf-kvswap-<pid>`, created by the first swap)
    dir: PathBuf,
    /// [`model_identity`] of the loaded model
    pub model_id: u64,
    /// the selected sequence's swap file
    pub cur: Option<Swapped>,
    /// two pinned staging buffers (allocated by the first transfer)
    stage: Option<[HostBuf; 2]>,
}

impl SwapState {
    pub fn new(cache_dir: Option<&Path>, model_id: u64) -> SwapState {
        let base = std::env::var_os("MICRINF_KV_SWAP_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| cache_dir.map(Path::to_path_buf))
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("micrinf-kvswap-{}", std::process::id()));
        SwapState { dir, model_id, cur: None, stage: None }
    }
}

fn free_bytes(dir: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs on a valid C string into a zeroed struct
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// Opens `path` for writing (created, truncated) or reading, with O_DIRECT when the file system takes it. Returns
/// the file and whether it is O_DIRECT.
fn open_kv(path: &Path, write: bool) -> std::io::Result<(File, bool)> {
    let mut o = std::fs::OpenOptions::new();
    if write {
        o.write(true).create(true).truncate(true);
    } else {
        o.read(true);
    }
    if direct_io() {
        match o.clone().custom_flags(libc::O_DIRECT).open(path) {
            Ok(f) => return Ok((f, true)),
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
            Err(e) => return Err(e),
        }
    }
    Ok((o.open(path)?, false))
}

/// Drops the file's pages from the page cache (buffered I/O; the F_NOCACHE equivalent).
fn drop_cache(f: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: fdatasync / fadvise on an open descriptor
    unsafe {
        libc::fdatasync(f.as_raw_fd());
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// Reflink copy (btrfs, xfs: instant, no space until one copy changes), else a copy (`copy_file_range`).
fn clone_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let _ = std::fs::remove_file(dst);
    {
        let s = File::open(src)?;
        let d = File::create(dst)?;
        // FICLONE = _IOW(0x94, 9, int)
        const FICLONE: libc::c_ulong = 0x4004_9409;
        // SAFETY: ioctl on two open descriptors
        if unsafe { libc::ioctl(d.as_raw_fd(), FICLONE as _, s.as_raw_fd()) } == 0 {
            return Ok(());
        }
    }
    std::fs::copy(src, dst).map(|_| ())
}

/// A buffer of `n` bytes of `b` (pinned host memory) as a slice.
///
/// SAFETY: the caller does not let the device or another thread write the range meanwhile.
unsafe fn stage_slice(b: &HostBuf, n: usize) -> &[u8] {
    std::slice::from_raw_parts(b.ptr, n)
}

/// Writes the device ranges `pieces` (address, bytes), in order, to the start of `file` through the staging buffers:
/// the copy into one buffer overlaps the write of the other. Returns the bytes written and their checksum.
fn write_stream(
    stream: &crate::device::cuda::Stream,
    stage: &[HostBuf; 2],
    file: &File,
    direct: bool,
    pieces: &[(u64, usize)],
) -> Result<(u64, u64)> {
    let io = |e: std::io::Error| Error(format!("KV write: {e}"));
    let mut hash = StreamHash::new();
    let mut total = 0u64;
    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<(usize, usize, u64)>(2);
        let (ftx, frx) = mpsc::channel::<std::io::Result<usize>>();
        s.spawn(move || {
            for (i, n, off) in rx {
                let len = if direct { n.div_ceil(ALIGN) * ALIGN } else { n };
                // SAFETY: buffer i is not touched by the engine thread until it comes back through `ftx`
                let r = file.write_all_at(unsafe { stage_slice(&stage[i], len) }, off).map(|_| i);
                let failed = r.is_err();
                let _ = ftx.send(r);
                if failed {
                    return;
                }
            }
        });
        let (mut cur, mut fill, mut spare) = (0usize, 0usize, Some(1usize));
        let mut flush = |cur: &mut usize, fill: &mut usize, spare: &mut Option<usize>| -> Result<()> {
            stream.sync()?;
            // SAFETY: the copies into the buffer have completed; the writer gets it only below
            hash.feed(unsafe { stage_slice(&stage[*cur], *fill) });
            tx.send((*cur, *fill, total)).map_err(|_| Error("KV write: writer stopped".into()))?;
            total += *fill as u64;
            *fill = 0;
            *cur = match spare.take() {
                Some(i) => i,
                None => frx.recv().map_err(|_| Error("KV write: writer stopped".into()))?.map_err(io)?,
            };
            Ok(())
        };
        for &(mut addr, mut n) in pieces {
            while n > 0 {
                let take = n.min(STAGE - fill);
                // SAFETY: in range of the staging buffer, which nobody else uses now
                stream.d2h(unsafe { stage[cur].ptr.add(fill) }, addr, take)?;
                (fill, addr, n) = (fill + take, addr + take as u64, n - take);
                if fill == STAGE {
                    flush(&mut cur, &mut fill, &mut spare)?;
                }
            }
        }
        if fill > 0 {
            flush(&mut cur, &mut fill, &mut spare)?;
        }
        drop(flush);
        drop(tx);
        // the writer's outstanding results (it ends when `tx` is gone)
        for r in frx {
            r.map_err(io)?;
        }
        Ok(())
    })?;
    if direct {
        // the last block was written whole
        file.set_len(total).map_err(io)?;
    } else {
        drop_cache(file);
    }
    Ok((total, hash.finish()))
}

/// Reads `total` bytes from the start of `file` through the staging buffers and scatters them by `segs` (in file
/// order: (device address, or None to skip, bytes)); the read of one buffer overlaps the copies out of the other.
/// Returns the checksum of the bytes read.
fn read_stream(
    stream: &crate::device::cuda::Stream,
    stage: &[HostBuf; 2],
    file: &File,
    direct: bool,
    total: u64,
    segs: &[(Option<u64>, usize)],
) -> Result<u64> {
    let io = |e: std::io::Error| Error(format!("KV read: {e}"));
    let mut hash = StreamHash::new();
    let nbuf = (total as usize).div_ceil(STAGE);
    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::channel::<(usize, usize)>();
        let (dtx, drx) = mpsc::channel::<std::io::Result<(usize, usize)>>();
        s.spawn(move || {
            for (i, k) in rx {
                let off = (k * STAGE) as u64;
                let n = (total - off).min(STAGE as u64) as usize;
                let want = if direct { n.div_ceil(ALIGN) * ALIGN } else { n };
                // SAFETY: buffer i is the reader's until it is sent back
                let b = unsafe { std::slice::from_raw_parts_mut(stage[i].ptr, want) };
                let mut got = 0;
                let r = loop {
                    if got >= n {
                        break Ok((i, n));
                    }
                    match file.read_at(&mut b[got..], off + got as u64) {
                        Ok(0) => break Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)),
                        Ok(m) => got += m,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => break Err(e),
                    }
                };
                let failed = r.is_err();
                let _ = dtx.send(r);
                if failed {
                    return;
                }
            }
        });
        let stop = || Error("KV read: reader stopped".into());
        for k in 0..nbuf.min(2) {
            tx.send((k, k)).map_err(|_| stop())?;
        }
        let (mut si, mut so) = (0usize, 0usize); // segment, offset in it
        for k in 0..nbuf {
            let (i, n) = drx.recv().map_err(|_| stop())?.map_err(io)?;
            // SAFETY: the reader filled it and waits for it to come back
            let b = unsafe { stage_slice(&stage[i], n) };
            hash.feed(b);
            let mut o = 0;
            while o < n && si < segs.len() {
                let (dst, len) = segs[si];
                let take = (len - so).min(n - o);
                if let Some(d) = dst {
                    stream.h2d(d + so as u64, b[o..].as_ptr(), take)?;
                }
                (o, so) = (o + take, so + take);
                if so == len {
                    (si, so) = (si + 1, 0);
                }
            }
            stream.sync()?;
            if k + 2 < nbuf {
                tx.send((i, k + 2)).map_err(|_| stop())?;
            }
        }
        drop(tx);
        Ok(())
    })?;
    if !direct {
        drop_cache(file);
    }
    Ok(hash.finish())
}

// ------------------------------------------------------------------------------------------------- state file
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

struct Rd<'a> {
    b: &'a [u8],
    o: usize,
}

impl Rd<'_> {
    fn u64(&mut self) -> Result<u64> {
        let v = self.b.get(self.o..self.o + 8).ok_or_else(|| Error("persisted state: truncated".into()))?;
        self.o += 8;
        Ok(u64::from_le_bytes(v.try_into().unwrap()))
    }
    fn usize(&mut self) -> Result<usize> {
        let v = self.u64()?;
        // no count or size in a valid file comes near this
        if v > (1 << 40) {
            return Err(Error("persisted state: corrupt (size field)".into()));
        }
        Ok(v as usize)
    }
    fn bytes(&mut self, n: usize) -> Result<&[u8]> {
        let v = self.b.get(self.o..self.o + n).ok_or_else(|| Error("persisted state: truncated".into()))?;
        self.o += n;
        Ok(v)
    }
}

/// Test hook: recomputes the checksum of the state file `<path>.state` after an edit (to test the checks behind it:
/// model, version, layout).
#[doc(hidden)]
pub fn reseal_state(path: &Path) -> std::io::Result<()> {
    let sp = path.with_extension("state");
    let mut b = std::fs::read(&sp)?;
    let n = b.len().checked_sub(8).ok_or(std::io::ErrorKind::InvalidData)?;
    let h = hash_bytes(&b[..n]);
    b[n..].copy_from_slice(&h.to_le_bytes());
    std::fs::write(&sp, b)
}

/// A loaded conversation ([`Engine::load_persisted`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Persisted {
    /// position (tokens in the context)
    pub pos: usize,
    /// the token history saved with it (empty if none was given to [`Engine::persist`])
    pub tokens: Vec<u32>,
}

/// The parsed state file.
struct StateFile {
    pos: usize,
    rows: usize,
    units: Vec<Unit>,
    ctx: Vec<i64>,
    bufs: Vec<Vec<u8>>,
    mtp: (usize, bool),
    tokens: Vec<u32>,
    kv_bytes: u64,
    kv_hash: u64,
}

impl Engine {
    // --------------------------------------------------------------------------------------------- layout
    /// Device byte offset of raw indexer key row `t` in an attention layer's `ik` ring (kv::IK_RING, the kernels'
    /// `ik_row`).
    pub(crate) fn ik_row(&self, t: usize) -> usize {
        (t & (crate::context::pages::IK_RING - 1)) * ID * 2
    }

    /// Raw indexer keys of the incomplete group (rows `[pos / RATIO * RATIO, pos)`), per attention layer.
    pub(crate) fn ik_tail(&self) -> Result<Vec<Vec<u8>>> {
        let g0 = self.pos / RATIO * RATIO;
        let mut out = Vec::new();
        for s in &self.state {
            if let Some(ik) = &s.ik {
                let mut t = Vec::with_capacity((self.pos - g0) * ID * 2);
                for p in g0..self.pos {
                    t.extend(ik.bytes(self.ik_row(p), ID * 2)?);
                }
                out.push(t);
            }
        }
        Ok(out)
    }

    /// Writes [`Engine::ik_tail`] rows of position `pos` back.
    pub(crate) fn put_ik_tail(&self, pos: usize, tail: &[Vec<u8>]) -> Result<()> {
        let g0 = pos / RATIO * RATIO;
        for (ik, t) in self.state.iter().filter_map(|s| s.ik.as_ref()).zip(tail) {
            for (k, p) in (g0..pos).enumerate() {
                ik.write(self.ik_row(p), &t[k * ID * 2..(k + 1) * ID * 2])?;
            }
        }
        Ok(())
    }

    /// The selected sequence's KV rows, one [`RowChunk`] per file chunk in file order (module doc).
    /// `pt`: the selected sequence's page table (paged KV pool: [`Engine::kv_tab_owned`]), None: contiguous rows.
    pub(crate) fn row_chunks<'a>(&self, pt: Option<&'a [u32]>) -> Vec<RowChunk<'a>> {
        let row = self.kv.row_bytes();
        let cap = self.kv_cap;
        let pages = |upp: usize| pt.map(|t| (t, upp));
        let u1 = Unit { bytes: row, rows: 1 };
        let mut v = Vec::new();
        for s in &self.state {
            if let (Some(kc), Some(vc), Some(_), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                for b in [kc, vc] {
                    for h in 0..2 {
                        v.push(RowChunk { unit: u1, base: b.at(h * cap * row), pages: pages(KV_PAGE) });
                    }
                }
                v.push(RowChunk {
                    unit: Unit { bytes: ID * 2, rows: RATIO },
                    base: kg.ptr,
                    pages: pages(KV_PAGE / RATIO),
                });
            }
        }
        if let Some((kc, vc, _)) = self.mtp_bufs() {
            for b in [kc, vc] {
                for h in 0..2 {
                    v.push(RowChunk { unit: u1, base: b + (h * cap * row) as u64, pages: pages(KV_PAGE) });
                }
            }
        }
        v
    }

    /// The units of [`Engine::row_chunks`].
    pub(crate) fn row_units(&self) -> Vec<Unit> {
        self.row_chunks(None).iter().map(|c| c.unit).collect()
    }

    /// Light state buffers of the selected sequence, in the state file's order (module doc).
    pub(crate) fn light_bufs(&mut self) -> Result<Vec<Vec<u8>>> {
        // the recurrent state through the pinned staging buffers (~62 MB; a pageable copy runs at ~0.4 GB/s on Thor)
        let mut r: Vec<(u64, usize)> = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                r.push((st[self.scur].ptr, st[self.scur].len));
                r.push((c[self.ccur].ptr, c[self.ccur].len));
            }
        }
        r.push((self.act.ple[self.ccur].ptr, self.act.ple[self.ccur].len));
        let mut bufs = self.d2h_ranges(&r)?;
        // (swapped out: the tail went with the swap, its device rows may be released)
        match &self.swap.cur {
            Some(sw) => bufs.extend(sw.ik_tail.iter().cloned()),
            None => bufs.extend(self.ik_tail()?),
        }
        if let Some((_, _, pend)) = self.mtp_bufs() {
            bufs.push(DevBuf::read_at(pend, HC * 2)?);
        }
        Ok(bufs)
    }

    /// The sizes [`Engine::light_bufs`] gives at position `pos`.
    fn light_sizes(&self, pos: usize) -> Vec<usize> {
        let mut v = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                v.extend([st[0].len, c[0].len]);
            }
        }
        v.push(self.act.ple[0].len);
        v.extend(self.state.iter().filter(|s| s.ik.is_some()).map(|_| (pos - pos / RATIO * RATIO) * ID * 2));
        if self.mtp.is_some() {
            v.push(HC * 2);
        }
        v
    }

    /// Writes light state buffers (slot 0 of the DeltaNet / conv / PLE state) and sets the position, the n-gram
    /// context and the MTP head's rows (its K / V rows are in place already).
    pub(crate) fn put_light(&mut self, pos: usize, ctx: Vec<i64>, bufs: &[Vec<u8>], mtp: (usize, bool)) -> Result<()> {
        self.spec = None;
        self.scur = 0;
        self.ccur = 0;
        let mut it = bufs.iter();
        let mut next = || it.next().ok_or_else(|| Error("light state: too few buffers".into()));
        let mut r: Vec<(u64, &[u8])> = Vec::new();
        for s in &self.state {
            if let (Some(b), Some(c)) = (&s.st, &s.conv) {
                r.push((b[0].ptr, next()?));
                r.push((c[0].ptr, next()?));
            }
        }
        r.push((self.act.ple[0].ptr, next()?));
        self.h2d_ranges(&r)?;
        let na = self.state.iter().filter(|s| s.ik.is_some()).count();
        let tail = (0..na).map(|_| next().cloned()).collect::<Result<Vec<_>>>()?;
        self.put_ik_tail(pos, &tail)?;
        if let Some((_, _, pend)) = self.mtp_bufs() {
            crate::device::cuda::copy_h2d(pend, next()?)?;
            let m = self.mtp.as_mut().unwrap();
            m.offset = mtp.0;
            m.pending = mtp.1;
        }
        self.pos = pos;
        self.ngram.ctx = ctx;
        Ok(())
    }

    // --------------------------------------------------------------------------------------------- transfers
    fn stage(&mut self) -> Result<&[HostBuf; 2]> {
        if self.swap.stage.is_none() {
            let s = [HostBuf::new(STAGE)?, HostBuf::new(STAGE)?];
            if s.iter().any(|b| !(b.ptr as usize).is_multiple_of(ALIGN)) {
                return Err(Error("KV staging buffers are not page aligned".into()));
            }
            self.swap.stage = Some(s);
        }
        Ok(self.swap.stage.as_ref().unwrap())
    }

    /// Device ranges `(address, bytes)` to host vectors through the pinned staging buffers (full snapshots: a
    /// device-to-pageable copy runs at ~0.4 GB/s on Thor); the copy of the next piece overlaps the host copy of
    /// this one.
    pub(crate) fn d2h_ranges(&mut self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        self.stage()?;
        let st = self.swap.stage.as_ref().unwrap();
        let s = &self.cuda.stream;
        // pieces: (range, device address, bytes)
        let mut pieces = Vec::new();
        for (i, &(a, n)) in ranges.iter().enumerate() {
            let mut o = 0;
            while o < n {
                let take = (n - o).min(STAGE);
                pieces.push((i, a + o as u64, take));
                o += take;
            }
        }
        let mut out: Vec<Vec<u8>> = ranges.iter().map(|r| Vec::with_capacity(r.1)).collect();
        s.sync()?;
        if let Some(&(_, a, n)) = pieces.first() {
            s.d2h(st[0].ptr, a, n)?;
        }
        for (k, &(i, _, n)) in pieces.iter().enumerate() {
            s.sync()?;
            if let Some(&(_, a2, n2)) = pieces.get(k + 1) {
                s.d2h(st[(k + 1) % 2].ptr, a2, n2)?;
            }
            // SAFETY: piece k is complete (synced) and the next copy writes the other buffer
            out[i].extend_from_slice(unsafe { stage_slice(&st[k % 2], n) });
        }
        s.sync()?;
        Ok(out)
    }

    /// Host bytes to device ranges through the pinned staging buffers (as [`Engine::d2h_ranges`]).
    pub(crate) fn h2d_ranges(&mut self, ranges: &[(u64, &[u8])]) -> Result<()> {
        self.stage()?;
        let st = self.swap.stage.as_ref().unwrap();
        let s = &self.cuda.stream;
        s.sync()?;
        let mut k = 0usize;
        for &(a, d) in ranges {
            let mut o = 0;
            while o < d.len() {
                let take = (d.len() - o).min(STAGE);
                let b = &st[k % 2];
                // the copy that last read this buffer (two pieces ago) is done: at most one copy is in flight
                // SAFETY: in range of the staging buffer; no copy reads it now
                unsafe { std::ptr::copy_nonoverlapping(d[o..].as_ptr(), b.ptr, take) };
                s.h2d(a + o as u64, b.ptr, take)?;
                o += take;
                k += 1;
                if k.is_multiple_of(2) {
                    s.sync()?;
                }
            }
        }
        s.sync()
    }

    /// Writes the selected sequence's rows `[0, rows)` to `path` (file order). The device must be idle.
    fn write_rows(&mut self, path: &Path, rows: usize) -> Result<KvFile> {
        let pt = self.kv_tab_owned();
        let chunks = self.row_chunks(pt.as_deref());
        let units: Vec<Unit> = chunks.iter().map(|c| c.unit).collect();
        let pieces: Vec<(u64, usize)> = chunks.iter().flat_map(|c| c.runs(0, rows.div_ceil(c.unit.rows))).collect();
        self.stage()?;
        let (f, direct) = open_kv(path, true).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let r = write_stream(&self.cuda.stream, self.swap.stage.as_ref().unwrap(), &f, direct, &pieces);
        match r {
            Ok((bytes, hash)) => Ok(KvFile { path: path.to_path_buf(), rows, units, bytes, hash }),
            Err(e) => {
                let _ = std::fs::remove_file(path);
                Err(e)
            }
        }
    }

    /// Reads rows `[skip, rows)` of KV file `kf` into the selected sequence's rows (its region must hold `rows`;
    /// `skip`: leading rows kept in place, a multiple of 4), checking the file's size and checksum. On an error the
    /// rows are partly written.
    pub(crate) fn read_rows(&mut self, kf: &KvFile, rows: usize, skip: usize) -> Result<()> {
        if kf.units != self.row_units() {
            return Err(Error(format!("{}: another KV row layout", kf.path.display())));
        }
        let rows = rows.min(kf.rows);
        let skip = skip.min(rows);
        let pt = self.kv_tab_owned();
        let chunks = self.row_chunks(pt.as_deref());
        let mut segs: Vec<(Option<u64>, usize)> = Vec::new();
        for c in &chunks {
            let u = c.unit;
            let (saved, want, k) = (kf.rows.div_ceil(u.rows), rows.div_ceil(u.rows), skip / u.rows);
            segs.push((None, k * u.bytes));
            segs.extend(c.runs(k, want.saturating_sub(k)).into_iter().map(|(a, n)| (Some(a), n)));
            segs.push((None, (saved - want.max(k)) * u.bytes));
        }
        segs.retain(|s| s.1 > 0);
        let (f, direct) = open_kv(&kf.path, false).map_err(|e| Error(format!("{}: {e}", kf.path.display())))?;
        let len = f.metadata().map(|m| m.len()).map_err(|e| Error(format!("{}: {e}", kf.path.display())))?;
        if len != kf.bytes {
            return Err(Error(format!(
                "{}: {len} bytes, {} expected (truncated or corrupt)",
                kf.path.display(),
                kf.bytes
            )));
        }
        self.stage()?;
        self.cuda.stream.sync()?;
        let h = read_stream(&self.cuda.stream, self.swap.stage.as_ref().unwrap(), &f, direct, kf.bytes, &segs)?;
        if h != kf.hash {
            return Err(Error(format!("{}: checksum mismatch (corrupt)", kf.path.display())));
        }
        Ok(())
    }

    // --------------------------------------------------------------------------------------------- swap
    /// Whether the selected sequence's KV is swapped out.
    pub fn swapped(&self) -> bool {
        self.swap.cur.is_some()
    }

    /// Bytes of KV swapped out (all sequences).
    pub fn swapped_bytes(&self) -> u64 {
        let parked: u64 = self.seqs.parked.iter().flatten().filter_map(|p| p.swap.as_ref()).map(|s| s.f.bytes).sum();
        self.swap.cur.as_ref().map_or(0, |s| s.f.bytes) + parked
    }

    /// Rows the selected sequence's swap file holds (0: not swapped out).
    pub fn swapped_rows(&self) -> usize {
        self.swap.cur.as_ref().map_or(0, |s| s.f.rows)
    }

    /// Moves the selected sequence's KV rows to a file and releases its KV memory, keeping its conversation (module
    /// doc). Ok(false): not done (nothing changed): off (`MICRINF_KV_SWAP=0`), an empty sequence, one swapped out
    /// already or in a verify pass, over `MICRINF_KV_SWAP_MAX_GB`, or the disk would keep less than [`MIN_FREE`].
    pub fn swap_out(&mut self) -> Result<bool> {
        if !enabled() || self.pos == 0 || self.swapped() || self.spec.is_some() {
            return Ok(false);
        }
        let rows = self.pos;
        let bytes: u64 = self.row_units().iter().map(|u| u.len(rows) as u64).sum();
        if self.swapped_bytes() + bytes > max_bytes() {
            return Ok(false);
        }
        let dir = self.swap.dir.clone();
        std::fs::create_dir_all(&dir).map_err(|e| Error(format!("swap dir {}: {e}", dir.display())))?;
        if free_bytes(&dir).is_none_or(|f| f < bytes + MIN_FREE) {
            let _ = std::fs::remove_dir(&dir);
            return Ok(false);
        }
        self.cuda.stream.sync()?;
        let ik_tail = self.ik_tail()?;
        let slot = self.selected();
        let kf = self.write_rows(&dir.join(format!("seq{slot}.kv")), rows)?;
        // release the rows: the elastic backing (Offload) shrinks to its first step; the region's rows return to the
        // pool budget (context/seq.rs); the paged pool's pages are unmapped, except leading pages shared with other
        // sequences (kept: not read back)
        let kept = self.kv_swap_release();
        self.swap.cur = Some(Swapped { f: kf, ik_tail, kept });
        self.kv_reclaim()?;
        self.seqs.rows[slot] = self.kv_mapped_rows(slot);
        Ok(true)
    }

    /// Brings a swapped-out sequence's rows back (the next reserve / generation of the sequence). Ok(false): it was
    /// not swapped out. On an error the conversation is dropped (the sequence is reset).
    pub fn swap_in(&mut self) -> Result<bool> {
        let Some(sw) = self.swap.cur.take() else { return Ok(false) };
        let r = (|| -> Result<()> {
            if sw.f.rows > self.capacity {
                return Err(Error(format!("swap in: {} rows, capacity {}", sw.f.rows, self.capacity)));
            }
            if self.kv_seqs() > 1 {
                // the pages again (fresh ones past the kept shared prefix), then the rows past it
                if !self.kv_reserve(sw.f.rows.max(1))? {
                    return Err(Error(format!("swap in: no room for {} rows in the KV pool", sw.f.rows)));
                }
                // the rows are written below: their elastic backing (Offload) first
                self.kv_back()?;
                let q = self.selected();
                self.seqs.rows[q] = self.kv_mapped_rows(q);
            } else {
                self.kv_need(sw.f.rows.max(1))?;
            }
            self.read_rows(&sw.f, sw.f.rows, sw.kept)?;
            self.put_ik_tail(self.pos, &sw.ik_tail)
        })();
        if let Err(e) = r {
            self.reset();
            return Err(Error(format!("swap in: {e} (conversation dropped)")));
        }
        Ok(true) // `sw` dropped: file deleted
    }

    /// The selected sequence's swap file is dropped (its conversation ends: reset / restore / release).
    pub(crate) fn drop_swap(&mut self) {
        self.swap.cur = None;
    }

    /// Test hook: overwrites the selected sequence's KV rows `[0, pos)` (and the raw indexer keys) with garbage, as
    /// another sequence using the memory while this one is swapped out would.
    #[doc(hidden)]
    pub fn kv_scramble(&mut self) -> Result<()> {
        let rows = self.pos;
        self.kv_rows(0, rows.max(1))?;
        let pt = self.kv_tab_owned();
        for c in self.row_chunks(pt.as_deref()) {
            for (a, n) in c.runs(0, rows.div_ceil(c.unit.rows)) {
                self.cuda.stream.memset(a, 0xa5, n)?;
            }
        }
        for s in &self.state {
            if let Some(ik) = &s.ik {
                self.cuda.stream.memset(ik.at(0), 0x5a, rows.min(crate::context::pages::IK_RING) * ID * 2)?;
            }
        }
        self.cuda.stream.sync()
    }

    // --------------------------------------------------------------------------------------------- persist
    /// Saves the selected sequence's conversation to `<path>.kv` / `<path>.state` (module doc) with its token
    /// history `tokens` (may be empty; else one per position). Returns the bytes written; Ok(None) for an empty
    /// sequence or one in a verify pass. A swapped-out sequence's file is cloned (reflink where the file system has
    /// it, else copied).
    pub fn persist(&mut self, path: &Path, tokens: &[u32]) -> Result<Option<u64>> {
        if self.pos == 0 || self.spec.is_some() {
            return Ok(None);
        }
        if !tokens.is_empty() && tokens.len() != self.pos {
            return Err(Error(format!("persist: {} tokens for {} positions", tokens.len(), self.pos)));
        }
        self.cuda.stream.sync()?;
        let kvp = path.with_extension("kv");
        let kf = match self.swap.cur.as_ref() {
            Some(sw) => {
                clone_file(&sw.f.path, &kvp).map_err(|e| Error(format!("persist: {e}")))?;
                KvFile { path: kvp.clone(), ..sw.f.clone() }
            }
            None => self.write_rows(&kvp, self.pos)?,
        };
        if let Ok(f) = File::open(&kvp) {
            let _ = f.sync_all();
        }
        let bufs = self.light_bufs()?;
        let mtp = self.mtp.as_ref().map_or((0, false), |m| (m.offset.min(self.pos), m.pending));
        let mut b = Vec::new();
        b.extend_from_slice(STATE_MAGIC);
        for v in [FORMAT_VERSION, ENGINE_TAG, self.swap.model_id, self.kv.kq() as u64, 0] {
            put_u64(&mut b, v);
        }
        // Metal's body
        for v in [self.pos, kf.rows, self.kv.row_bytes(), self.capacity, kf.units.len()] {
            put_u64(&mut b, v as u64);
        }
        for u in &kf.units {
            put_u64(&mut b, u.bytes as u64);
            put_u64(&mut b, u.rows as u64);
        }
        put_u64(&mut b, self.ngram.ctx.len() as u64);
        for &c in &self.ngram.ctx {
            put_u64(&mut b, c as u64);
        }
        put_u64(&mut b, bufs.len() as u64);
        for buf in &bufs {
            put_u64(&mut b, buf.len() as u64);
            b.extend_from_slice(buf);
        }
        // CUDA tail
        put_u64(&mut b, mtp.0 as u64);
        put_u64(&mut b, mtp.1 as u64);
        put_u64(&mut b, tokens.len() as u64);
        for &t in tokens {
            b.extend_from_slice(&t.to_le_bytes());
        }
        put_u64(&mut b, kf.bytes);
        put_u64(&mut b, kf.hash);
        let h = hash_bytes(&b);
        put_u64(&mut b, h);
        let tmp = path.with_extension("state.tmp");
        let w = (|| -> std::io::Result<()> {
            let mut f = File::create(&tmp)?;
            std::io::Write::write_all(&mut f, &b)?;
            f.sync_all()?;
            std::fs::rename(&tmp, path.with_extension("state"))
        })();
        if let Err(e) = w {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error(format!("persist: {e}")));
        }
        Ok(Some(kf.bytes + b.len() as u64))
    }

    /// Parses and checks `<path>.state`: Ok(None) when it is not a CUDA state file of this model, KV format and row
    /// layout (the reason logged), an error when it is truncated or corrupt.
    fn read_state(&self, path: &Path) -> Result<Option<StateFile>> {
        let sp = path.with_extension("state");
        let b = std::fs::read(&sp).map_err(|e| Error(format!("{}: {e}", sp.display())))?;
        let refuse = |why: &str| {
            eprintln!("persisted conversation {}: not loaded ({why})", sp.display());
            Ok(None)
        };
        match b.get(..8) {
            Some(m) if m == STATE_MAGIC => {}
            Some(m) if m == METAL_MAGIC => return refuse("written by the Metal engine"),
            _ => return refuse("not a Micrinf CUDA state file"),
        }
        if b.len() < 16 {
            return Err(Error(format!("{}: truncated", sp.display())));
        }
        let mut r = Rd { b: &b[..b.len() - 8], o: 8 };
        let (version, engine, model, kq, _page) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?);
        if version != FORMAT_VERSION {
            return refuse(&format!("format version {version}, this engine reads {FORMAT_VERSION}"));
        }
        if engine != ENGINE_TAG {
            return refuse("another engine");
        }
        // the checksum of the rest before reading counts and sizes from it
        let h = u64::from_le_bytes(b[b.len() - 8..].try_into().unwrap());
        if hash_bytes(&b[..b.len() - 8]) != h {
            return Err(Error(format!("{}: checksum mismatch (corrupt)", sp.display())));
        }
        if model != self.swap.model_id {
            return refuse("saved with another model");
        }
        if kq != self.kv.kq() as u64 {
            return refuse("another KV cache format");
        }
        let (pos, rows, row_bytes, _cap, nu) = (r.usize()?, r.usize()?, r.usize()?, r.usize()?, r.usize()?);
        let mut units = Vec::with_capacity(nu.min(1024));
        for _ in 0..nu {
            units.push(Unit { bytes: r.usize()?, rows: r.usize()? });
        }
        if row_bytes != self.kv.row_bytes() || units != self.row_units() {
            return refuse("another KV row layout");
        }
        if pos == 0 || rows < pos || rows > self.capacity {
            return refuse(&format!("{pos} tokens in {rows} rows, capacity {}", self.capacity));
        }
        let nc = r.usize()?;
        let ctx = (0..nc).map(|_| r.u64().map(|v| v as i64)).collect::<Result<Vec<_>>>()?;
        let nb = r.usize()?;
        let mut bufs = Vec::with_capacity(nb.min(1024));
        for _ in 0..nb {
            let n = r.usize()?;
            bufs.push(r.bytes(n)?.to_vec());
        }
        if bufs.iter().map(|b| b.len()).collect::<Vec<_>>() != self.light_sizes(pos) {
            return refuse("another recurrent state layout");
        }
        let mtp = (r.usize()?, r.u64()? != 0);
        if mtp.0 > rows {
            return Err(Error(format!("{}: corrupt (MTP rows)", sp.display())));
        }
        let nt = r.usize()?;
        let tokens: Vec<u32> =
            r.bytes(nt * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if !tokens.is_empty() && tokens.len() != pos {
            return Err(Error(format!("{}: corrupt (token history)", sp.display())));
        }
        let (kv_bytes, kv_hash) = (r.u64()?, r.u64()?);
        if kv_bytes != units.iter().map(|u| u.len(rows) as u64).sum::<u64>() {
            return Err(Error(format!("{}: corrupt (KV size)", sp.display())));
        }
        Ok(Some(StateFile { pos, rows, units, ctx, bufs, mtp, tokens, kv_bytes, kv_hash }))
    }

    /// Loads a conversation saved by [`Engine::persist`] into the selected sequence (reset first). Ok(None): the
    /// files are not this engine's (Metal), model, KV format or row layout, or do not fit the capacity; an error:
    /// unreadable, truncated or corrupt. Either way the sequence is left empty.
    pub fn load_persisted(&mut self, path: &Path) -> Result<Option<Persisted>> {
        self.reset();
        let Some(sf) = self.read_state(path)? else { return Ok(None) };
        let kf = KvFile {
            path: path.with_extension("kv"),
            rows: sf.rows,
            units: sf.units,
            bytes: sf.kv_bytes,
            hash: sf.kv_hash,
        };
        let r = (|| -> Result<()> {
            // (paged KV pool: the pages mapped and private)
            self.kv_rows(0, sf.rows.max(1))?;
            self.read_rows(&kf, sf.rows, 0)?;
            self.put_light(sf.pos, sf.ctx, &sf.bufs, sf.mtp)
        })();
        if let Err(e) = r {
            self.reset();
            return Err(e);
        }
        Ok(Some(Persisted { pos: sf.pos, tokens: sf.tokens }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_through_a_page_table() {
        // pages of 4 units: logical pages 0..4 at physical 2, 3, 0, 7
        let pt = [2u32, 3, 0, 7];
        assert_eq!(phys_runs(&pt, 4, 0, 16), vec![(0, 8, 8), (8, 0, 4), (12, 28, 4)]);
        assert_eq!(phys_runs(&pt, 4, 3, 7), vec![(0, 11, 5), (5, 0, 2)]);
        assert_eq!(phys_runs(&pt, 4, 5, 0), vec![]);
        let c = RowChunk { unit: Unit { bytes: 10, rows: 1 }, base: 1000, pages: Some((&pt, 4)) };
        assert_eq!(c.runs(3, 7), vec![(1110, 50), (1000, 20)]);
        let c = RowChunk { unit: Unit { bytes: 10, rows: 1 }, base: 1000, pages: None };
        assert_eq!(c.runs(3, 7), vec![(1030, 70)]);
        assert_eq!(Unit { bytes: 256, rows: 4 }.len(9), 3 * 256);
    }

    #[test]
    fn stream_hash_does_not_depend_on_the_pieces() {
        let d: Vec<u8> = (0..5 * HASH_BLOCK + 1234).map(|i| (i * 31 % 251) as u8).collect();
        let mut a = StreamHash::new();
        a.feed(&d);
        let mut b = StreamHash::new();
        b.feed(&d[..2 * HASH_BLOCK]);
        b.feed(&d[2 * HASH_BLOCK..]);
        assert_eq!(a.finish(), b.finish());
        let mut e = d.clone();
        e[3 * HASH_BLOCK + 7] ^= 1;
        assert_ne!(hash_bytes(&e), a.finish());
        assert_ne!(hash_bytes(&d[..d.len() - 1]), a.finish());
    }

    #[test]
    fn state_reader_bounds() {
        let b = [1u8, 0, 0, 0, 0, 0, 0, 0, 2];
        let mut r = Rd { b: &b, o: 0 };
        assert_eq!(r.u64().unwrap(), 1);
        assert!(r.u64().is_err());
        let big = (1u64 << 41).to_le_bytes();
        assert!(Rd { b: &big, o: 0 }.usize().is_err());
    }
}
