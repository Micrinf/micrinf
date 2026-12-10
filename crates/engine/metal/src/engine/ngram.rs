//! FP8 n-gram embedding table (PLE input), a port of the reference's `NGram::embed`: the resident tiers in RAM
//! (ngram-tiers/: sorted row ids + rows), the other rows read row by row from the flat FP8 shards with `pread` under
//! `F_NOCACHE` (missing rows of one token read in parallel).
use std::{fs::File, os::fd::AsRawFd, os::unix::fs::FileExt, path::Path};

use super::config::Config;
use crate::gpu::{Error, Result};
use crate::loader::Plan;
use crate::npy;

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}
const F_NOCACHE: i32 = 48;

/// Disables the unified buffer cache for reads through `f`.
pub fn set_nocache(f: &File) {
    // SAFETY: plain fcntl on an open fd
    unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1) };
}

/// Opens `path` read-only with the unified buffer cache disabled for it (as the reference's SSD reads).
pub fn open_nocache(path: &Path) -> Result<File> {
    let f = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    set_nocache(&f);
    Ok(f)
}

pub struct NGram {
    files: Vec<File>,
    /// (file index, data offset, rows) per shard, in row order
    shards: Vec<(usize, u64)>,
    starts: Vec<i64>,
    offsets: Vec<i64>,
    /// resident row of a table row id (replaces a binary search in the sorted resident ids)
    index: ResIndex,
    res: Vec<u8>,
    lut: [f32; 256],
    /// `lut` as fp16 bits (f32_to_f16 of each entry: the rows the prefill uploads)
    lut16: [u16; 256],
    dim: usize,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    eos: i64,
    n: usize,
    hpn: usize,
    /// the last n - 1 tokens (the reference `LayerCache::ple_ctx`); empty = start of the sequence
    pub ctx: Vec<i64>,
    /// rows read from the SSD, kept (off unless [`NGram::set_row_cache`]; merged decode passes turn it on)
    rcache: Option<RowCache>,
}

/// A bounded cache of n-gram rows read from the SSD ((file, offset) -> row), cleared when full.
pub(crate) struct RowCache {
    map: std::sync::RwLock<std::collections::HashMap<(usize, u64), Box<[u8]>>>,
    cap: usize,
}

/// Result of [`NGram::lookup`]: the rows and the context after the batch.
pub struct Lookup<T> {
    pub out: Vec<T>,
    pub ctx: Vec<i64>,
}

/// Resident row of a table row id in O(1): one 64-byte block per 448 table rows (the rank of the block's first row
/// in word 0, 448 membership bits in words 1..8); rank = block rank + popcounts of the preceding bits.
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

    fn bytes(&self) -> usize {
        self.blocks.len() * 64
    }
}

impl Drop for NGram {
    fn drop(&mut self) {
        // SAFETY: both blocks are still allocated
        unsafe {
            crate::mlock::forget(self.index.blocks.as_ptr() as *const u8);
            crate::mlock::forget(self.res.as_ptr());
        }
    }
}

impl NGram {
    /// Opens the shards; the read of the resident tiers (ngram-tiers/resident.bin) is added to `plan`: the table must
    /// not be used before the plan ran.
    pub fn new(c: &Config, dir: &Path, tiers: &Path, plan: &mut Plan) -> Result<NGram> {
        if c.ngram < 2 || c.ngram > 8 {
            return Err(Error(format!("n-gram size {} (2..8 supported)", c.ngram)));
        }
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
        let lut16 = lut.map(npy::f32_to_f16);
        let ids_path = tiers.join("resident-ids.npy");
        let (res_ids, res) = if ids_path.exists() {
            let (_, ids) = npy::read::<i32>(&ids_path, "'<i4'")?;
            let f = plan.open(&tiers.join("resident.bin"))?;
            let len = std::fs::metadata(tiers.join("resident.bin"))?.len() as usize;
            if len != ids.len() * dim {
                return Err(Error("resident.bin size mismatch".into()));
            }
            let mut res = vec![0u8; len];
            // SAFETY: the heap block of `res` does not move with the NGram, and nothing reads it before the plan ran
            unsafe { plan.add(f, 0, res.as_mut_ptr(), len)? };
            (ids, res)
        } else {
            (vec![], vec![])
        };
        let t = std::time::Instant::now();
        let total = (*starts.last().unwrap()).max(acc).max(res_ids.last().map_or(0, |&r| r as i64 + 1)) as usize;
        let index = ResIndex::build(&res_ids, total)?;
        if !res_ids.is_empty() {
            eprintln!(
                "n-gram resident index: {} rows of {total}, {:.1} MB, built in {:.0} ms",
                res_ids.len(),
                index.bytes() as f64 / 1e6,
                1e3 * t.elapsed().as_secs_f64()
            );
        }
        if crate::stats::on() {
            crate::stats::set_resident_rows(res_ids.len() as u64);
        }
        drop(res_ids);
        // every prefill chunk and decode step reads 16 random rows per token of the resident tiers (an index lookup,
        // a row of res): keep them out of the compressor / swap (crate::mlock)
        // SAFETY: the two heap blocks, owned by the NGram (forgotten by its Drop)
        unsafe {
            use crate::mlock::{register, Kind, Prio};
            register(index.blocks.as_ptr() as *const u8, index.bytes(), Kind::Cpu, Prio::Ngram);
            register(res.as_ptr(), res.len(), Kind::Cpu, Prio::Ngram);
        }
        Ok(NGram {
            files,
            shards,
            starts,
            offsets,
            index,
            res,
            lut,
            lut16,
            dim,
            mult: c.ngram_mult.clone(),
            sizes: c.ngram_sizes.clone(),
            eos: c.eos,
            n: c.ngram,
            hpn: c.heads_per_ngram,
            ctx: vec![],
            rcache: None,
        })
    }

    /// Bytes of one FP8 row (one pread)
    pub fn row_bytes(&self) -> usize {
        self.dim
    }

    /// Number of output values per token: (n - 1) * heads_per_ngram heads of `dim`.
    pub fn width(&self) -> usize {
        (self.n - 1) * self.hpn * self.dim
    }

    /// Row ids of the token `id` that follows the n - 1 tokens `ctx`: `f(head, row)` for each of its (n - 1) hpn heads.
    #[inline(always)]
    fn rows_of(&self, ctx: &[i64], id: i64, mut f: impl FnMut(usize, i64)) {
        let (n, hpn, eos) = (self.n, self.hpn, self.eos);
        debug_assert_eq!(ctx.len(), n - 1);
        let mut hist = [0i64; 8];
        let t = n;
        hist[..n - 1].copy_from_slice(ctx);
        hist[n - 1] = id;
        // segment start = (last eos strictly before position) + 1
        let mut seg = [0i64; 8];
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
        for ng in 2..=n {
            let mut mixed = (shifted(p, 0) as u64).wrapping_mul(self.mult[0] as u64);
            for q in 1..ng {
                mixed ^= (shifted(p, q) as u64).wrapping_mul(self.mult[q] as u64);
            }
            let mi = mixed as i64;
            for h in 0..hpn {
                let head = (ng - 2) * hpn + h;
                let sz = self.sizes[head];
                f(head, ((mi % sz) + sz) % sz + self.offsets[head]);
            }
        }
    }

    /// Rows of the token `id` that follows the n - 1 tokens `ctx` (one token's (n - 1) hpn heads of `dim` values through
    /// `lut`): the resident ones written into `out`, the missing ones appended to `miss` as (offset in `out` + `base`,
    /// row).
    fn plan_rows<T: Copy>(
        &self,
        ctx: &[i64],
        id: i64,
        lut: &[T; 256],
        out: &mut [T],
        base: usize,
        miss: &mut Vec<(usize, i64)>,
    ) {
        let dim = self.dim;
        self.rows_of(ctx, id, |head, r| {
            let dst = head * dim;
            match self.index.get(r as usize) {
                Some(i) => {
                    let row = &self.res[i * dim..(i + 1) * dim];
                    for (o, &b) in out[dst..dst + dim].iter_mut().zip(row) {
                        *o = lut[b as usize];
                    }
                }
                None => miss.push((base + dst, r)),
            }
        });
    }

    /// Usage statistics of a lookup (crate::stats): token i follows `full[i .. i + n - 1]`.
    fn record(&self, full: &[i64], tokens: usize) {
        let k = self.n - 1;
        let mut v = Vec::with_capacity(tokens * k * self.hpn);
        for i in 0..tokens {
            self.rows_of(&full[i..i + k], full[i + k], |h, r| {
                v.push((h as u8, r as u32, self.index.get(r as usize).is_some()))
            });
        }
        crate::stats::ngram(tokens, &v);
    }

    /// [`Self::lookup`] as fp16 bits (each value `f32_to_f16` of the float32 one).
    pub fn lookup_f16(&self, ctx: &[i64], ids: &[u32]) -> Result<Lookup<u16>> {
        self.lookup(ctx, ids, &self.lut16)
    }

    /// The current context (n - 1 tokens; the start of a sequence = n - 1 eos)
    pub fn ctx0(&self) -> Vec<i64> {
        if self.ctx.is_empty() {
            vec![self.eos; self.n - 1]
        } else {
            self.ctx.clone()
        }
    }

    fn locate(&self, r: i64) -> (usize, u64) {
        let sh = self.starts.partition_point(|&s| s <= r) - 1;
        let (fi, off) = self.shards[sh];
        (fi, off + ((r - self.starts[sh]) as u64) * self.dim as u64)
    }

    /// Embedding (float32, head-major) of the token `id` that follows `ctx`; updates `ctx`.
    pub fn embed(&mut self, id: i64) -> Result<Vec<f32>> {
        self.embed_batch(&[id as u32])
    }

    /// Embeddings of consecutive tokens (as `embed` for each in order, [ids.len(), width] float32); updates `ctx`.
    pub fn embed_batch(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let ctx = self.ctx0();
        let lut = self.lut;
        let r = self.lookup(&ctx, ids, &lut)?;
        Ok(self.commit(r))
    }

    /// As [`Self::embed_batch`], fp16 bits (each value `f32_to_f16` of the float32 one).
    pub fn embed_batch_f16(&mut self, ids: &[u32]) -> Result<Vec<u16>> {
        let ctx = self.ctx0();
        let r = self.lookup_f16(&ctx, ids)?;
        Ok(self.commit(r))
    }

    /// Applies the context of a [`Lookup`] (the lookups must be committed in order).
    pub fn commit<T>(&mut self, r: Lookup<T>) -> Vec<T> {
        self.ctx = r.ctx;
        r.out
    }

    /// Rows of `ids` following the context `ctx` (n - 1 tokens; [`Self::ctx0`]) without touching the table's state:
    /// [ids.len(), width] values through `lut`. Planning (resident rows) on up to 8 threads for batches of >= 512
    /// tokens (every token's context is known up front); the missing rows are then read from the SSD on up to 64
    /// threads (uncached 128-byte preads are latency-bound: ~75 us each, ~150-200 K reads/s at a queue depth of 32-64).
    pub fn lookup<T: Copy + Default + Send + Sync>(
        &self,
        ctx: &[i64],
        ids: &[u32],
        lut: &[T; 256],
    ) -> Result<Lookup<T>> {
        let w = self.width();
        let k = self.n - 1;
        let mut out = vec![T::default(); ids.len() * w];
        // token i follows full[i .. i + n - 1]
        let full: Vec<i64> = ctx.iter().copied().chain(ids.iter().map(|&t| t as i64)).collect();
        let new_ctx = full[full.len() - k..].to_vec();
        let np = (ids.len() / 256).clamp(1, 8);
        let per = ids.len().div_ceil(np);
        let plan = |i0: usize, o: &mut [T]| -> Vec<(usize, i64)> {
            let mut miss = Vec::new();
            for (j, oj) in o.chunks_mut(w).enumerate() {
                let i = i0 + j;
                self.plan_rows(&full[i..i + k], full[i + k], lut, oj, i * w, &mut miss);
            }
            miss
        };
        let miss = if np == 1 {
            plan(0, &mut out)
        } else {
            let parts: Vec<Vec<(usize, i64)>> = std::thread::scope(|s| {
                let hs: Vec<_> =
                    out.chunks_mut(per * w).enumerate().map(|(c, o)| s.spawn(move || plan(c * per, o))).collect();
                hs.into_iter().map(|h| h.join().expect("n-gram planning thread")).collect()
            });
            parts.concat()
        };
        let reads: Vec<(usize, usize, u64)> = miss
            .iter()
            .map(|&(dst, r)| {
                let (fi, off) = self.locate(r);
                (dst, fi, off)
            })
            .collect();
        let nt = 64.min(reads.len());
        let rows: Vec<Result<Vec<(usize, Vec<u8>)>>> = if nt <= 1 {
            vec![reads.iter().map(|&(dst, fi, off)| Ok((dst, self.read_row(fi, off)?))).collect()]
        } else {
            std::thread::scope(|s| {
                let hs: Vec<_> = (0..nt)
                    .map(|t| {
                        let reads = &reads;
                        s.spawn(move || -> Result<Vec<(usize, Vec<u8>)>> {
                            reads
                                .iter()
                                .skip(t)
                                .step_by(nt)
                                .map(|&(dst, fi, off)| Ok((dst, self.read_row(fi, off)?)))
                                .collect()
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram read thread".into())))).collect()
            })
        };
        for r in rows {
            for (dst, row) in r? {
                for (o, &x) in out[dst..dst + self.dim].iter_mut().zip(&row) {
                    *o = lut[x as usize];
                }
            }
        }
        if crate::stats::on() {
            self.record(&full, ids.len());
        }
        Ok(Lookup { out, ctx: new_ctx })
    }

    fn read_row(&self, fi: usize, off: u64) -> Result<Vec<u8>> {
        if let Some(c) = &self.rcache {
            if let Some(r) = c.map.read().unwrap().get(&(fi, off)) {
                return Ok(r.to_vec());
            }
        }
        let mut b = vec![0u8; self.dim];
        self.files[fi].read_exact_at(&mut b, off).map_err(|e| Error(format!("n-gram pread: {e}")))?;
        if let Some(c) = &self.rcache {
            let mut m = c.map.write().unwrap();
            if m.len() >= c.cap {
                m.clear();
            }
            m.insert((fi, off), b.clone().into_boxed_slice());
        }
        Ok(b)
    }

    /// Keeps up to `rows` rows read from the SSD in RAM (0: off). The values are the same; repeated n-grams (several
    /// sequences on a shared prefix, repeated phrases) skip the uncached preads (~75 us each, ms under SSD load).
    pub fn set_row_cache(&mut self, rows: usize) {
        self.rcache = (rows > 0).then(|| RowCache { map: Default::default(), cap: rows });
    }

    /// Whether the row cache is on.
    pub fn row_cache_on(&self) -> bool {
        self.rcache.is_some()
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
            let keep = if (r / 3000) % 2 == 0 { s.is_multiple_of(3) } else { s.is_multiple_of(97) };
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
