//! FP8 n-gram embedding table (PLE input), a port of the reference's `NGram::embed` (copied from micrinf-engine).
//!
//! Rows in RAM: the resident tiers 0+1 (ngram-tiers/: sorted row ids + rows, ~2 GB, found through micrinf-engine's
//! O(1) [`ResIndex`]), or the whole table (~20 GB, [`NGram::load_full`]) when the memory allows it (the engine decides
//! after the expert store is in; MICRINF_NGRAM_FULL=1|0 forces it). The rows in RAM are mlock'ed when RLIMIT_MEMLOCK
//! allows (crate::mlock). Other rows (tiers 2+3) are read per token from the flat FP8 shards without filling the page
//! cache (MICRINF_NGRAM_COLD: `direct` = O_DIRECT reads of the aligned block, `dontneed` = pread then
//! posix_fadvise(DONTNEED), `cache` = plain pread as before; missing rows of one token read in parallel).
use std::{fs::File, os::fd::AsRawFd, os::unix::fs::FileExt, path::Path};

use crate::config::Config;
use crate::loader::Plan;
use crate::npy;
use crate::util::{Error, Result};

/// Opens `path` read-only for random row reads (readahead off: POSIX_FADV_RANDOM).
pub fn open_nocache(path: &Path) -> Result<File> {
    let f = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    // SAFETY: advisory call on an open descriptor
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    Ok(f)
}

/// Drops `len` bytes at `off` of `f` from the page cache (clean pages; advisory).
pub fn drop_cache(f: &File, off: u64, len: u64) {
    // SAFETY: advisory call on an open descriptor
    unsafe { libc::posix_fadvise(f.as_raw_fd(), off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
}

/// How rows outside RAM are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cold {
    /// pread through the page cache
    Cache,
    /// pread, then POSIX_FADV_DONTNEED of the page
    DontNeed,
    /// O_DIRECT read of the aligned block holding the row
    Direct,
}

const DIRECT_ALIGN: usize = 4096;

/// Resident row of a table row id in O(1): one 64-byte block per 448 table rows (the rank of the block's first row
/// in word 0, 448 membership bits in words 1..8); rank = block rank + popcounts of the preceding bits (micrinf-engine's
/// index, as is).
pub struct ResIndex {
    blocks: Vec<IdxBlock>,
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct IdxBlock([u64; 8]);

impl ResIndex {
    const BITS: usize = 448;

    /// Index of the strictly increasing row ids `ids` (all < `total`): resident row i = ids[i].
    fn build(ids: &[i32], total: usize) -> Result<ResIndex> {
        let mut blocks = vec![IdxBlock::default(); total.div_ceil(Self::BITS)];
        let mut prev = -1i64;
        for &r in ids {
            if (r as i64) <= prev || r as usize >= total {
                return Err(Error("resident-ids.npy: row ids not strictly increasing / out of range".into()));
            }
            prev = r as i64;
            let (b, bit) = (r as usize / Self::BITS, r as usize % Self::BITS);
            blocks[b].0[1 + bit / 64] |= 1u64 << (bit % 64);
        }
        let mut rank = 0u64;
        for b in blocks.iter_mut() {
            b.0[0] = rank;
            rank += b.0[1..].iter().map(|w| w.count_ones() as u64).sum::<u64>();
        }
        Ok(ResIndex { blocks })
    }

    #[inline]
    fn get(&self, r: usize) -> Option<usize> {
        let b = self.blocks.get(r / Self::BITS)?;
        let bit = r % Self::BITS;
        let (wi, m) = (1 + bit / 64, 1u64 << (bit % 64));
        if b.0[wi] & m == 0 {
            return None;
        }
        let mut rank = b.0[0] + (b.0[wi] & (m - 1)).count_ones() as u64;
        for w in &b.0[1..wi] {
            rank += w.count_ones() as u64;
        }
        Some(rank as usize)
    }
}

pub struct NGram {
    files: Vec<File>,
    /// O_DIRECT descriptors of `files` (Cold::Direct)
    direct: Vec<Option<File>>,
    cold: Cold,
    /// (file index, data offset, rows) per shard, in row order
    shards: Vec<(usize, u64)>,
    starts: Vec<i64>,
    offsets: Vec<i64>,
    /// resident row of a table row (None: `res` is the whole table, row r at r * dim)
    index: Option<ResIndex>,
    n_res: usize,
    res: Res,
    /// whether `res` is mlock'ed
    locked: bool,
    lut: [f32; 256],
    dim: usize,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    eos: i64,
    n: usize,
    hpn: usize,
    /// the last n - 1 tokens (the reference `LayerCache::ple_ctx`); empty = start of the sequence
    pub ctx: Vec<i64>,
    pub resident_hits: u64,
    pub ssd_reads: u64,
    /// nanoseconds spent in cold row reads (wall, per batch)
    pub ssd_ns: u64,
}

impl NGram {
    /// Opens the shards; the read of the resident tiers (ngram-tiers/resident.bin) is added to `plan`: the table must
    /// not be used before the plan ran.
    pub fn new(c: &Config, dir: &Path, tiers: &Path, plan: &mut Plan) -> Result<NGram> {
        let mut files: Vec<File> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut shards = Vec::new();
        let mut starts = Vec::new();
        let mut start = 0i64;
        let mut dim = 128;
        for sh in &c.shards {
            let fi = match names.iter().position(|n| *n == sh.file) {
                Some(i) => i,
                None => {
                    files.push(open_nocache(&dir.join(&sh.file))?);
                    names.push(sh.file.clone());
                    files.len() - 1
                }
            };
            shards.push((fi, sh.offset));
            starts.push(start);
            start += sh.rows;
            dim = sh.dim;
        }
        starts.push(start);
        let mut offsets = Vec::new();
        let mut acc = 0;
        for s in &c.ngram_sizes {
            offsets.push(acc);
            acc += s;
        }
        let mut lut = [0f32; 256];
        for (b, l) in lut.iter_mut().enumerate() {
            let s = if b & 0x80 != 0 { -1f32 } else { 1f32 };
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 7) as f32;
            let v = if e == 15 && m == 7.0 {
                f32::NAN
            } else if e == 0 {
                s * (m / 8.0) * 2f32.powi(-6)
            } else {
                s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
            };
            *l = v * c.ngram_scale;
        }
        let cold = match std::env::var("MICRINF_NGRAM_COLD").as_deref() {
            Ok("cache") => Cold::Cache,
            Ok("dontneed") => Cold::DontNeed,
            Ok("direct") => Cold::Direct,
            _ => DEFAULT_COLD,
        };
        let mut direct = Vec::new();
        for n in &names {
            direct.push(match cold {
                Cold::Direct => std::fs::OpenOptions::new().read(true).custom_flags_direct().open(dir.join(n)).ok(),
                _ => None,
            });
        }
        let ids_path = tiers.join("resident-ids.npy");
        let (res_ids, res) = if ids_path.exists() {
            let (_, ids) = npy::read::<i32>(&ids_path, "'<i4'")?;
            let f = plan.open(&tiers.join("resident.bin"))?;
            let len = std::fs::metadata(tiers.join("resident.bin"))?.len() as usize;
            if len != ids.len() * dim {
                return Err(Error("resident.bin size mismatch".into()));
            }
            if std::env::var("MICRINF_NGRAM_MMAP").map(|v| v == "1").unwrap_or(false) {
                // mapped instead of copied (a table on tmpfs costs no second copy in RAM)
                let file = std::fs::File::open(tiers.join("resident.bin"))?;
                // SAFETY: read-only shared mapping of a file that is not modified while the engine runs
                let p = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_SHARED,
                        std::os::unix::io::AsRawFd::as_raw_fd(&file),
                        0,
                    )
                };
                if p == libc::MAP_FAILED {
                    return Err(Error("mmap of resident.bin failed".into()));
                }
                (ids, Res::Map(p as *const u8, len))
            } else {
                let mut res = vec![0u8; len];
                // SAFETY: the heap block of `res` does not move with the NGram, and nothing reads it before the plan ran
                unsafe { plan.add(f, 0, res.as_mut_ptr(), len)? };
                (ids, Res::Vec(res))
            }
        } else {
            (vec![], Res::Vec(vec![]))
        };
        let total = (*starts.last().unwrap()).max(acc) as usize;
        let index = ResIndex::build(&res_ids, total.max(res_ids.last().map_or(0, |&r| r as usize + 1)))?;
        Ok(NGram {
            files,
            direct,
            cold,
            shards,
            starts,
            offsets,
            index: Some(index),
            n_res: res_ids.len(),
            res,
            locked: false,
            lut,
            dim,
            mult: c.ngram_mult.clone(),
            sizes: c.ngram_sizes.clone(),
            eos: c.eos,
            n: c.ngram,
            hpn: c.heads_per_ngram,
            ctx: vec![],
            resident_hits: 0,
            ssd_reads: 0,
            ssd_ns: 0,
        })
    }

    /// Bytes of the whole table (every row of every shard).
    pub fn full_bytes(&self) -> u64 {
        *self.starts.last().unwrap() as u64 * self.dim as u64
    }

    /// Bytes of rows in RAM now.
    pub fn ram_bytes(&self) -> u64 {
        self.res.bytes().len() as u64
    }

    /// Whether the whole table is in RAM.
    pub fn is_full(&self) -> bool {
        self.index.is_none()
    }

    pub fn cold_mode(&self) -> Cold {
        self.cold
    }

    /// Reads every row of the table into RAM (`threads` parallel reads; the file pages are dropped from the page cache
    /// behind the reads) and frees the resident tiers; afterwards no row is read from the SSD.
    pub fn load_full(&mut self, threads: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let n = self.full_bytes() as usize;
        let mut buf: Vec<u8> = Vec::with_capacity(n);
        // pieces of 64 MB, (dst offset, file, file offset, len)
        const PIECE: usize = 64 << 20;
        let mut pieces = Vec::new();
        for (sh, &(fi, off)) in self.shards.iter().enumerate() {
            let (r0, r1) = (self.starts[sh] as usize, self.starts[sh + 1] as usize);
            let len = (r1 - r0) * self.dim;
            let mut o = 0;
            while o < len {
                let m = PIECE.min(len - o);
                pieces.push((r0 * self.dim + o, fi, off + o as u64, m));
                o += m;
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let base = buf.as_mut_ptr() as usize;
        let files = &self.files;
        let pieces_r = &pieces;
        let r: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads.max(1))
                .map(|_| {
                    let next = &next;
                    s.spawn(move || -> Result<()> {
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&(dst, fi, off, len)) = pieces_r.get(i) else { return Ok(()) };
                            // SAFETY: disjoint ranges of the buffer's capacity (set_len after all reads)
                            let b = unsafe { std::slice::from_raw_parts_mut((base + dst) as *mut u8, len) };
                            files[fi].read_exact_at(b, off).map_err(|e| Error(format!("n-gram table read: {e}")))?;
                            drop_cache(&files[fi], off, len as u64);
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram read thread".into())))).collect()
        });
        for x in r {
            x?;
        }
        // SAFETY: every byte written above
        unsafe { buf.set_len(n) };
        self.unlock();
        self.res = Res::Vec(buf);
        self.index = None;
        self.n_res = n / self.dim;
        eprintln!(
            "n-gram: the whole table ({:.2} GB) read into RAM in {:.1} s (no SSD reads per token)",
            n as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// mlock of the rows in RAM (resident tiers or the whole table); Err(reason) when not locked.
    pub fn lock(&mut self) -> std::result::Result<(), String> {
        if self.locked {
            return Ok(());
        }
        let b = self.res.bytes();
        if b.is_empty() {
            return Ok(());
        }
        crate::mlock::lock_host(b.as_ptr(), b.len())?;
        self.locked = true;
        Ok(())
    }

    fn unlock(&mut self) {
        if self.locked {
            let b = self.res.bytes();
            crate::mlock::unlock_host(b.as_ptr(), b.len());
            self.locked = false;
        }
    }

    /// Short description of where the rows are.
    pub fn describe(&self) -> String {
        if self.is_full() {
            format!(
                "whole table in RAM ({:.2} GB{})",
                self.ram_bytes() as f64 / 1e9,
                if self.locked { ", mlocked" } else { "" }
            )
        } else {
            format!(
                "tiers 0+1 in RAM ({} rows, {:.2} GB{}), other rows from the SSD ({})",
                self.n_res,
                self.ram_bytes() as f64 / 1e9,
                if self.locked { ", mlocked" } else { "" },
                match self.cold {
                    Cold::Cache => "pread, page cache",
                    Cold::DontNeed => "pread + fadvise DONTNEED",
                    Cold::Direct if self.direct.iter().all(|d| d.is_some()) => "O_DIRECT",
                    Cold::Direct => "O_DIRECT unavailable: pread + fadvise DONTNEED",
                }
            )
        }
    }

    /// Number of output values per token: (n - 1) * heads_per_ngram heads of `dim`.
    pub fn width(&self) -> usize {
        (self.n - 1) * self.hpn * self.dim
    }

    /// Resident rows of the token `id` that follows `ctx` written into `out` (one token's (n - 1) hpn heads of `dim`),
    /// the missing ones appended to `miss` as (offset in `out` + `base`, row); updates `ctx`.
    fn plan(&mut self, id: i64, out: &mut [f32], base: usize, miss: &mut Vec<(usize, i64)>) {
        let (n, hpn, eos) = (self.n, self.hpn, self.eos);
        if self.ctx.is_empty() {
            self.ctx = vec![eos; n - 1];
        }
        let mut hist = self.ctx.clone();
        hist.push(id);
        let t = hist.len();
        // segment start = (last eos strictly before position) + 1
        let mut seg = vec![0i64; t];
        let mut last = -1i64;
        for p in 0..t {
            seg[p] = last + 1;
            if hist[p] == eos {
                last = p as i64;
            }
        }
        let shifted = |p: usize, s: usize| -> i64 {
            if s == 0 {
                return hist[p];
            }
            if p >= s && (p as i64 - seg[p]) >= s as i64 {
                hist[p - s]
            } else {
                eos
            }
        };
        let p = t - 1;
        let dim = self.dim;
        for ng in 2..=n {
            let mut mixed = (shifted(p, 0) as u64).wrapping_mul(self.mult[0] as u64);
            for q in 1..ng {
                mixed ^= (shifted(p, q) as u64).wrapping_mul(self.mult[q] as u64);
            }
            let mi = mixed as i64;
            for h in 0..hpn {
                let head = (ng - 2) * hpn + h;
                let sz = self.sizes[head];
                let r = ((mi % sz) + sz) % sz + self.offsets[head];
                let dst = head * dim;
                let hit = match &self.index {
                    Some(ix) => ix.get(r as usize),
                    None => Some(r as usize),
                };
                match hit {
                    Some(i) => {
                        let row = &self.res.bytes()[i * dim..(i + 1) * dim];
                        for d in 0..dim {
                            out[dst + d] = self.lut[row[d] as usize];
                        }
                        self.resident_hits += 1;
                    }
                    None => miss.push((base + dst, r)),
                }
            }
        }
        self.ctx = hist[t - (n - 1)..].to_vec();
    }

    fn locate(&self, r: i64) -> (usize, u64) {
        let sh = self.starts.partition_point(|&s| s <= r) - 1;
        let (fi, off) = self.shards[sh];
        (fi, off + ((r - self.starts[sh]) as u64) * self.dim as u64)
    }

    /// Embedding (float32, head-major) of the token `id` that follows `ctx`; updates `ctx`.
    pub fn embed(&mut self, id: i64) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.width()];
        let mut miss: Vec<(usize, i64)> = Vec::new();
        self.plan(id, &mut out, 0, &mut miss);
        self.ssd_reads += miss.len() as u64;
        if !miss.is_empty() {
            let t0 = std::time::Instant::now();
            let reads: Vec<(usize, usize, u64)> = miss
                .iter()
                .map(|&(dst, r)| {
                    let (fi, off) = self.locate(r);
                    (dst, fi, off)
                })
                .collect();
            let me = &*self;
            let rows: Vec<Result<Vec<u8>>> = if reads.len() == 1 {
                reads.iter().map(|&(_, fi, off)| me.read_row(fi, off)).collect()
            } else {
                std::thread::scope(|s| {
                    let hs: Vec<_> = reads.iter().map(|&(_, fi, off)| s.spawn(move || me.read_row(fi, off))).collect();
                    hs.into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram read thread".into()))))
                        .collect()
                })
            };
            let dim = self.dim;
            for ((dst, _, _), row) in reads.iter().zip(rows) {
                let row = row?;
                for d in 0..dim {
                    out[dst + d] = self.lut[row[d] as usize];
                }
            }
            self.ssd_ns += t0.elapsed().as_nanos() as u64;
        }
        Ok(out)
    }

    /// Embeddings of consecutive tokens (as `embed` for each in order, [ids.len(), width] float32); the rows missing
    /// from the resident tiers are read by a pool of threads.
    pub fn embed_batch(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let w = self.width();
        let mut out = vec![0f32; ids.len() * w];
        let mut miss: Vec<(usize, i64)> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            self.plan(id as i64, &mut out[i * w..(i + 1) * w], i * w, &mut miss);
        }
        self.ssd_reads += miss.len() as u64;
        if miss.is_empty() {
            return Ok(out);
        }
        let t0 = std::time::Instant::now();
        let reads: Vec<(usize, usize, u64)> = miss
            .iter()
            .map(|&(dst, r)| {
                let (fi, off) = self.locate(r);
                (dst, fi, off)
            })
            .collect();
        let nt = 64.min(reads.len()); // SSD reads are latency-bound: queue depth 64 (prefill batches of thousands of rows)
        let me = &*self;
        let rows: Vec<Result<Vec<(usize, Vec<u8>)>>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..nt)
                .map(|t| {
                    let reads = &reads;
                    s.spawn(move || -> Result<Vec<(usize, Vec<u8>)>> {
                        let mut v = Vec::new();
                        for &(dst, fi, off) in reads.iter().skip(t).step_by(nt) {
                            v.push((dst, me.read_row(fi, off)?));
                        }
                        Ok(v)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram read thread".into())))).collect()
        });
        let dim = self.dim;
        for r in rows {
            for (dst, row) in r? {
                for d in 0..dim {
                    out[dst + d] = self.lut[row[d] as usize];
                }
            }
        }
        self.ssd_ns += t0.elapsed().as_nanos() as u64;
        Ok(out)
    }

    fn read_row(&self, fi: usize, off: u64) -> Result<Vec<u8>> {
        let dim = self.dim;
        if let (Cold::Direct, Some(f)) = (self.cold, &self.direct[fi]) {
            // the aligned block(s) holding the row, into an aligned buffer
            let a = off & !(DIRECT_ALIGN as u64 - 1);
            let span = ((off + dim as u64 - a) as usize).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            let mut raw = vec![0u8; span + DIRECT_ALIGN];
            let p = raw.as_ptr() as usize;
            let s = (p.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN) - p;
            let blk = &mut raw[s..s + span];
            match f.read_at(blk, a) {
                Ok(n) if n as u64 >= off + dim as u64 - a => {
                    let o = (off - a) as usize;
                    return Ok(blk[o..o + dim].to_vec());
                }
                _ => {} // short read / EINVAL: plain pread below
            }
        }
        let mut b = vec![0u8; dim];
        self.files[fi].read_exact_at(&mut b, off).map_err(|e| Error(format!("n-gram pread: {e}")))?;
        if self.cold != Cold::Cache {
            let a = off & !4095;
            drop_cache(&self.files[fi], a, off + dim as u64 - a);
        }
        Ok(b)
    }
}

impl Drop for NGram {
    fn drop(&mut self) {
        self.unlock();
    }
}

/// Default cold-row read mode (see the module docs; measured on an RTX 3080 machine, docs/cuda.md).
pub const DEFAULT_COLD: Cold = Cold::Direct;

trait DirectOpen {
    fn custom_flags_direct(&mut self) -> &mut Self;
}
impl DirectOpen for std::fs::OpenOptions {
    fn custom_flags_direct(&mut self) -> &mut Self {
        std::os::unix::fs::OpenOptionsExt::custom_flags(self, libc::O_DIRECT)
    }
}

/// The rows in RAM: read into RAM, or memory-mapped (MICRINF_NGRAM_MMAP=1).
enum Res {
    Vec(Vec<u8>),
    Map(*const u8, usize),
}
// SAFETY: read-only after construction
unsafe impl Send for Res {}
unsafe impl Sync for Res {}
impl Res {
    fn bytes(&self) -> &[u8] {
        match self {
            Res::Vec(v) => v,
            // SAFETY: mapping of len bytes alive until drop
            Res::Map(p, n) => unsafe { std::slice::from_raw_parts(*p, *n) },
        }
    }
}
impl Drop for Res {
    fn drop(&mut self) {
        if let Res::Map(p, n) = self {
            // SAFETY: mapping made in NGram::new
            unsafe { libc::munmap(*p as *mut libc::c_void, *n) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ResIndex;

    #[test]
    fn res_index_matches_binary_search() {
        let total = 100_000usize;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut ids: Vec<i32> = Vec::new();
        for r in 0..total {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // dense and sparse stretches, block boundaries included
            let keep = if (r / 3000) % 2 == 0 { s % 3 == 0 } else { s % 97 == 0 };
            if keep || r == 447 || r == 448 || r == total - 1 {
                ids.push(r as i32);
            }
        }
        let ix = ResIndex::build(&ids, total).unwrap();
        for r in 0..total + 1000 {
            assert_eq!(ix.get(r), ids.binary_search(&(r as i32)).ok(), "row {r}");
        }
        assert!(ResIndex::build(&[3, 3], 10).is_err());
        assert!(ResIndex::build(&[3, 10], 10).is_err());
    }
}
