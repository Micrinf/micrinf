//! N-gram embedding table (PLE input), a port of the reference's `NGram::embed` (copied from micrinf-engine).
//!
//! Two row formats ([`Store::locate`]): FP8 E4M3 with one table-wide scale (ngram-fp8/ + ngram-tiers/, 128 bytes per
//! row), or the trellis store (ngram-trellis/, written by tools/ngram-trellis/convert.py; 100 bytes per row at 6 bits),
//! used when ngram-trellis/format.json exists (MICRINF_NGRAM_FORMAT=fp8 forces the FP8 table). Rows stay in their
//! stored format in RAM and on disk and are decoded on the CPU when a token looks them up ([`RowFmt::decode`]).
//!
//! Rows in RAM: the resident tiers 0+1 (resident.bin: sorted row ids + rows, ~2 GB in FP8, found through
//! micrinf-engine's O(1) [`ResIndex`]), or the whole table (~20 GB in FP8, [`NGram::load_full`]) when the memory allows
//! it (the engine decides after the expert store is in; MICRINF_NGRAM_FULL=1|0 forces it). The rows in RAM are
//! mlock'ed when RLIMIT_MEMLOCK allows (crate::mlock). Other rows (tiers 2+3) are read per token from the flat shards
//! without filling the page cache (MICRINF_NGRAM_COLD: `direct` = O_DIRECT reads of the aligned block(s) holding the
//! row, `dontneed` = pread then posix_fadvise(DONTNEED), `cache` = plain pread as before; missing rows of one token
//! read in parallel).
use std::{
    fs::File,
    os::fd::AsRawFd,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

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

/// Trellis store format id (ngram-trellis/format.json `format`).
pub const TRELLIS_FORMAT: &str = "micrinf-ngram-trellis-v1";

/// How one stored row becomes `dim` values.
pub enum RowFmt {
    /// FP8 E4M3 bytes, the LUT holding value x table scale
    Fp8(Box<[f32; 256]>),
    /// trellis record (tools/ngram-trellis/convert.py): FP16 scale, u16 initial state, 127 k-bit symbols MSB first;
    /// state_t = (symbol_t << (16 - k)) | (state_{t-1} >> k), value_t = cb[state_t] * scale
    Trellis { k: u32, cb: Vec<f32> },
    /// C8 record (fmt2 spec 8.2 Part C, 132 B): 32 u32 LE words (one 1024-bit tail-biting segment), FP16 scale, 2
    /// zero bytes; e = signs ⊙ H128(CB_C8[states] · scale), H unnormalized, no table scale
    C8 { cb: Vec<f32>, signs: Vec<i8> },
}

impl RowFmt {
    fn fp8(scale: f32) -> RowFmt {
        let mut lut = Box::new([0f32; 256]);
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
            *l = v * scale;
        }
        RowFmt::Fp8(lut)
    }

    /// Bytes of one stored row of `dim` values.
    pub fn row_bytes(&self, dim: usize) -> usize {
        match self {
            RowFmt::Fp8(_) => dim,
            RowFmt::Trellis { k, .. } => 4 + ((dim - 1) * *k as usize).div_ceil(8),
            RowFmt::C8 { .. } => C8_RECORD,
        }
    }

    /// Values of the stored row `row` into `out` (`dim` values).
    #[inline]
    pub fn decode(&self, row: &[u8], out: &mut [f32]) {
        match self {
            RowFmt::Fp8(lut) => {
                for (o, &b) in out.iter_mut().zip(row) {
                    *o = lut[b as usize];
                }
            }
            RowFmt::Trellis { k, cb } => {
                let k = *k;
                let scale = f16_to_f32(u16::from_le_bytes([row[0], row[1]]));
                let mut st = u16::from_le_bytes([row[2], row[3]]) as u32;
                out[0] = cb[st as usize] * scale;
                let (mut acc, mut nb, mut p) = (0u32, 0u32, 4usize);
                let mask = (1u32 << k) - 1;
                for o in out[1..].iter_mut() {
                    if nb < k {
                        acc = (acc << 8) | row[p] as u32;
                        p += 1;
                        nb += 8;
                    }
                    nb -= k;
                    st = (((acc >> nb) & mask) << (16 - k)) | (st >> k);
                    acc &= (1u32 << nb) - 1;
                    *o = cb[st as usize] * scale;
                }
            }
            RowFmt::C8 { cb, signs } => {
                let mut words = [0u32; 32];
                for (w, c) in words.iter_mut().zip(row[..128].chunks_exact(4)) {
                    *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                let scale = f16_to_f32(u16::from_le_bytes([row[128], row[129]]));
                let c = crate::c8::Coded { n: 1024, rows4: false, consts: crate::c8::C8, mul1: false };
                crate::c8::decode_row(&words, scale, signs, 0, c, cb, &mut out[..signs.len()]);
            }
        }
    }
}

/// C8 n-gram records (Part C): bytes per record, records per 4096-byte block, block bytes, data offset of a shard.
pub const C8_RECORD: usize = 132;
pub const C8_PER_BLOCK: usize = 31;
pub const C8_BLOCK: usize = 4096;
/// File offset of local row r of a C8 shard: after the 4096-byte header, block r / 31, record r % 31.
pub fn c8_offset(r: u64) -> u64 {
    C8_BLOCK as u64 + r / C8_PER_BLOCK as u64 * C8_BLOCK as u64 + r % C8_PER_BLOCK as u64 * C8_RECORD as u64
}
/// C8 n-gram store format id (ngram-c8b/format.json `format`).
pub const C8_FORMAT: &str = "fmt2-ngram-c8-block-v1";

/// The "mul1" trellis codebook (ExLlamaV3's): for state s, x = s * 0x83DCD12D mod 2^32, value =
/// FP16((1024 + the sum of x's 4 bytes) * FP16(0x1EEE) + FP16(0xC931)), as f32.
pub fn codebook_mul1() -> Vec<f32> {
    let (c1, c2) = (f16_to_f32(0x1EEE) as f64, f16_to_f32(0xC931) as f64);
    (0..1u32 << 16)
        .map(|s| {
            let x = s.wrapping_mul(0x83DC_D12D);
            let bsum = x.to_le_bytes().iter().map(|&b| b as u32).sum::<u32>();
            // exact in f32 (a multiple of 2^-18 below 2^4), so one rounding to FP16
            f16_to_f32(f32_to_f16(((1024 + bsum) as f64 * c1 + c2) as f32))
        })
        .collect()
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1f32 } else { 1f32 };
    let (e, m) = (((h >> 10) & 0x1F) as i32, (h & 0x3FF) as f32);
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 if m == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// f32 -> FP16 bits, round to nearest even.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 255 {
        return sign | 0x7C00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        (m | 0x80_0000, (14 - e16) as u32)
    } else {
        (((e16 as u32) << 23) | m, 13)
    };
    let (half, rem) = (1u32 << (shift - 1), mant & ((1u32 << shift) - 1));
    let mut r = mant >> shift;
    if rem > half || (rem == half && r & 1 == 1) {
        r += 1; // a carry into the exponent is the correct rounding
    }
    sign | r as u16
}

/// Where the table is and how its rows are stored.
pub struct Store {
    /// directory of the shard files
    pub dir: PathBuf,
    /// (file name, data offset, rows), in row order
    pub shards: Vec<(String, u64, i64)>,
    /// directory of resident.bin + resident-ids.npy (tiers 0+1)
    pub tiers: PathBuf,
    pub fmt: RowFmt,
    pub dim: usize,
    /// C8 stores: records in 4096-byte blocks of C8_PER_BLOCK (row r of a shard at data offset + (r / 31) 4096 +
    /// (r % 31) 132); others: row r at data offset + r * row bytes
    pub blocked: bool,
}

impl Store {
    /// The trellis store when `wd`/ngram-trellis/format.json exists (unless MICRINF_NGRAM_FORMAT=fp8), else the FP8
    /// table of cpp-meta.txt (ngram-fp8/, ngram-tiers/).
    pub fn locate(c: &Config, wd: &Path) -> Result<Store> {
        let cd = wd.join("ngram-c8b");
        if cd.join("format.json").exists() {
            return Store::c8b(c, wd, &cd);
        }
        let td = wd.join("ngram-trellis");
        let force_fp8 = std::env::var("MICRINF_NGRAM_FORMAT").is_ok_and(|v| v == "fp8");
        if !force_fp8 && td.join("format.json").exists() {
            return Store::trellis(c, &td);
        }
        let dim = c.shards.last().map_or(128, |sh| sh.dim);
        Ok(Store {
            dir: wd.join("ngram-fp8"),
            shards: c.shards.iter().map(|sh| (sh.file.clone(), sh.offset, sh.rows)).collect(),
            tiers: wd.join("ngram-tiers"),
            fmt: RowFmt::fp8(c.ngram_scale),
            dim,
            blocked: false,
        })
    }

    /// The C8 table (fmt2 spec 8.2 Part C): ngram-c8b/ shards of 4096-byte blocks, ngram-c8b-tiers/ resident rows.
    fn c8b(c: &Config, wd: &Path, cd: &Path) -> Result<Store> {
        let p = cd.join("format.json");
        let bad = |m: &str| Error(format!("{}: {m}", p.display()));
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| bad(&e.to_string()))?)
            .map_err(|e| bad(&e.to_string()))?;
        if j["format"].as_str() != Some(C8_FORMAT) {
            return Err(bad(&format!("not a {C8_FORMAT} store")));
        }
        let u = |k: &str| j[k].as_u64();
        if u("record_bytes") != Some(C8_RECORD as u64)
            || u("records_per_block") != Some(C8_PER_BLOCK as u64)
            || u("block_bytes") != Some(C8_BLOCK as u64)
            || u("data_offset") != Some(C8_BLOCK as u64)
            || u("rate_bits") != Some(1024)
        {
            return Err(bad("record / block layout"));
        }
        // "codebook": "mul1" (no constants) or the C8 constants (default)
        let mul1 = match j["codebook"].as_str() {
            Some("mul1") => true,
            None | Some("3inst") => false,
            Some(o) => return Err(bad(&format!("codebook {o}"))),
        };
        if !mul1 {
            let consts: Vec<u64> =
                j["consts"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            if consts != crate::c8::C8.iter().map(|&x| x as u64).collect::<Vec<_>>() {
                return Err(bad("consts are not C8"));
            }
        }
        let signs: Vec<i8> = j["signs"]
            .as_array()
            .ok_or_else(|| bad("signs"))?
            .iter()
            .filter_map(|x| x.as_i64())
            .map(|x| x as i8)
            .collect();
        if signs.len() != 128 || signs.iter().any(|&x| x != 1 && x != -1) {
            return Err(bad("signs must be 128 values of +-1"));
        }
        let files = j["shards"].as_array().ok_or_else(|| bad("shards"))?;
        let mut shards: Vec<(String, u64, i64)> = Vec::new();
        for f in files {
            let name = f["file"].as_str().ok_or_else(|| bad("shards.file"))?.to_string();
            let rows = f["rows"].as_i64().ok_or_else(|| bad("shards.rows"))?;
            let first: i64 = shards.iter().map(|s| s.2).sum();
            if f["first_id"].as_i64() != Some(first) {
                return Err(bad(&format!("{name}: first_id is not {first}")));
            }
            let len = std::fs::metadata(cd.join(&name)).map_err(|e| bad(&format!("{name}: {e}")))?.len();
            let want = (C8_BLOCK + (rows as usize).div_ceil(C8_PER_BLOCK) * C8_BLOCK) as u64;
            if len != want {
                return Err(bad(&format!("{name}: {len} bytes, expected {want} for {rows} rows")));
            }
            shards.push((name, C8_BLOCK as u64, rows));
        }
        let rows: i64 = shards.iter().map(|s| s.2).sum();
        let need: i64 = c.ngram_sizes.iter().sum();
        if rows < need {
            return Err(bad(&format!("{rows} rows, the model's n-gram heads need {need}")));
        }
        let cb = if mul1 { codebook_mul1() } else { crate::c8::codebook(crate::c8::C8) };
        let fmt = RowFmt::C8 { cb, signs };
        Ok(Store { dir: cd.to_path_buf(), shards, tiers: wd.join("ngram-c8b-tiers"), fmt, dim: 128, blocked: true })
    }

    fn trellis(c: &Config, td: &Path) -> Result<Store> {
        let p = td.join("format.json");
        let bad = |m: &str| Error(format!("{}: {m}", p.display()));
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| bad(&e.to_string()))?)
            .map_err(|e| bad(&e.to_string()))?;
        if j["format"].as_str() != Some(TRELLIS_FORMAT) || j["codebook"].as_str() != Some("mul1") {
            return Err(bad(&format!("not a {TRELLIS_FORMAT} store with the mul1 codebook")));
        }
        let k = j["k"].as_u64().filter(|k| (1..=8).contains(k)).ok_or_else(|| bad("k"))? as u32;
        let dim = j["dim"].as_u64().ok_or_else(|| bad("dim"))? as usize;
        let fmt = RowFmt::Trellis { k, cb: codebook_mul1() };
        if j["record_bytes"].as_u64() != Some(fmt.row_bytes(dim) as u64) {
            return Err(bad("record_bytes"));
        }
        let mut shards = Vec::new();
        for f in j["files"].as_array().ok_or_else(|| bad("files"))? {
            let name = f["name"].as_str().ok_or_else(|| bad("files.name"))?.to_string();
            let rows = f["rows"].as_i64().ok_or_else(|| bad("files.rows"))?;
            let len = std::fs::metadata(td.join(&name)).map_err(|e| bad(&format!("{name}: {e}")))?.len();
            if len != rows as u64 * fmt.row_bytes(dim) as u64 {
                return Err(bad(&format!("{name}: {len} bytes, expected {} rows", rows)));
            }
            shards.push((name, 0, rows));
        }
        let rows: i64 = shards.iter().map(|s| s.2).sum();
        let need: i64 = c.ngram_sizes.iter().sum();
        if j["rows"].as_i64() != Some(rows) || rows < need {
            return Err(bad(&format!("{rows} rows, the model's n-gram heads need {need}")));
        }
        Ok(Store { dir: td.to_path_buf(), shards, tiers: td.to_path_buf(), fmt, dim, blocked: false })
    }

    pub fn resident_path(&self) -> PathBuf {
        self.tiers.join("resident.bin")
    }

    /// Bytes of the whole table.
    pub fn full_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.2 as u64).sum::<u64>() * self.fmt.row_bytes(self.dim) as u64
    }

    /// Short name of the row format.
    pub fn describe(&self) -> String {
        match &self.fmt {
            RowFmt::Fp8(_) => "FP8".into(),
            RowFmt::Trellis { k, .. } => format!("trellis {k}-bit"),
            RowFmt::C8 { .. } => "C8 trellis".into(),
        }
    }
}

pub struct NGram {
    /// the shard files the cold rows are read from
    rd: std::sync::Arc<Readers>,
    /// reader threads for the cold rows (started at the first batch with more than one)
    pool: Option<ReadPool>,
    /// cold rows of the next prefill chunk read in the background ([`NGram::prefetch`]): their own reader threads
    /// and the reads in flight, consumed by the next [`NGram::embed_batch_f16`]
    prefetch_pool: Option<std::sync::Arc<ReadPool>>,
    prefetched: Option<Prefetched>,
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
    fmt: RowFmt,
    fmt_name: String,
    dim: usize,
    /// bytes of a stored row
    rb: usize,
    /// C8 block layout of the shards (Store::blocked)
    blocked: bool,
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
    /// Opens the shards of `store`; the read of the resident tiers (resident.bin) is added to `plan`: the table must
    /// not be used before the plan ran.
    pub fn new(c: &Config, store: Store, plan: &mut Plan) -> Result<NGram> {
        let (dir, tiers) = (store.dir.as_path(), store.tiers.as_path());
        let dim = store.dim;
        let rb = store.fmt.row_bytes(dim);
        let mut files: Vec<File> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut shards = Vec::new();
        let mut starts = Vec::new();
        let mut start = 0i64;
        for (file, offset, rows) in &store.shards {
            let fi = match names.iter().position(|n| n == file) {
                Some(i) => i,
                None => {
                    files.push(open_nocache(&dir.join(file))?);
                    names.push(file.clone());
                    files.len() - 1
                }
            };
            shards.push((fi, *offset));
            starts.push(start);
            start += rows;
        }
        starts.push(start);
        let mut offsets = Vec::new();
        let mut acc = 0;
        for s in &c.ngram_sizes {
            offsets.push(acc);
            acc += s;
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
            if len != ids.len() * rb {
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
            rd: std::sync::Arc::new(Readers { files, direct, cold, rb }),
            pool: None,
            prefetch_pool: None,
            prefetched: None,
            shards,
            starts,
            offsets,
            index: Some(index),
            n_res: res_ids.len(),
            res,
            locked: false,
            fmt_name: store.describe(),
            blocked: store.blocked,
            fmt: store.fmt,
            dim,
            rb,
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
        *self.starts.last().unwrap() as u64 * self.rb as u64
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
        self.rd.cold
    }

    /// Reads every row of the table into RAM (`threads` parallel reads; the file pages are dropped from the page cache
    /// behind the reads) and frees the resident tiers; afterwards no row is read from the SSD.
    pub fn load_full(&mut self, threads: usize) -> Result<()> {
        if self.blocked {
            return self.load_full_blocked(threads);
        }
        let t0 = std::time::Instant::now();
        let n = self.full_bytes() as usize;
        let mut buf: Vec<u8> = Vec::with_capacity(n);
        // pieces of 64 MB, (dst offset, file, file offset, len)
        const PIECE: usize = 64 << 20;
        let mut pieces = Vec::new();
        for (sh, &(fi, off)) in self.shards.iter().enumerate() {
            let (r0, r1) = (self.starts[sh] as usize, self.starts[sh + 1] as usize);
            let len = (r1 - r0) * self.rb;
            let mut o = 0;
            while o < len {
                let m = PIECE.min(len - o);
                pieces.push((r0 * self.rb + o, fi, off + o as u64, m));
                o += m;
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let base = buf.as_mut_ptr() as usize;
        let files = &self.rd.files;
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
        self.n_res = n / self.rb;
        eprintln!(
            "n-gram: the whole table ({}, {:.2} GB) read into RAM in {:.1} s (no SSD reads per token)",
            self.fmt_name,
            n as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// load_full of a C8 block store: whole blocks read, their records packed (row r at r * 132).
    fn load_full_blocked(&mut self, threads: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let n = self.full_bytes() as usize;
        let mut buf: Vec<u8> = Vec::with_capacity(n);
        // pieces of 16384 blocks (64 MB): (first row, rows, file, file offset)
        const BLOCKS: usize = 16384;
        let mut pieces = Vec::new();
        for (sh, &(fi, off)) in self.shards.iter().enumerate() {
            let (r0, r1) = (self.starts[sh] as usize, self.starts[sh + 1] as usize);
            let mut r = r0;
            while r < r1 {
                let m = (BLOCKS * C8_PER_BLOCK).min(r1 - r);
                pieces.push((r, m, fi, off + ((r - r0) / C8_PER_BLOCK * C8_BLOCK) as u64));
                r += m;
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let base = buf.as_mut_ptr() as usize;
        let files = &self.rd.files;
        let pieces_r = &pieces;
        let r: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads.max(1))
                .map(|_| {
                    let next = &next;
                    s.spawn(move || -> Result<()> {
                        let mut tmp = vec![0u8; BLOCKS * C8_BLOCK];
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&(r, m, fi, off)) = pieces_r.get(i) else { return Ok(()) };
                            let len = m.div_ceil(C8_PER_BLOCK) * C8_BLOCK;
                            files[fi]
                                .read_exact_at(&mut tmp[..len], off)
                                .map_err(|e| Error(format!("n-gram table read: {e}")))?;
                            drop_cache(&files[fi], off, len as u64);
                            for k in 0..m {
                                let src = k / C8_PER_BLOCK * C8_BLOCK + k % C8_PER_BLOCK * C8_RECORD;
                                // SAFETY: disjoint rows of the buffer's capacity (set_len after all reads)
                                let d = unsafe {
                                    std::slice::from_raw_parts_mut((base + (r + k) * C8_RECORD) as *mut u8, C8_RECORD)
                                };
                                d.copy_from_slice(&tmp[src..src + C8_RECORD]);
                            }
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram read thread".into())))).collect()
        });
        for x in r {
            x?;
        }
        // SAFETY: every row written above
        unsafe { buf.set_len(n) };
        self.unlock();
        self.res = Res::Vec(buf);
        self.index = None;
        self.n_res = n / self.rb;
        eprintln!(
            "n-gram: the whole table ({}, {:.2} GB) read into RAM in {:.1} s (no SSD reads per token)",
            self.fmt_name,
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
                "whole table in RAM ({}, {:.2} GB{})",
                self.fmt_name,
                self.ram_bytes() as f64 / 1e9,
                if self.locked { ", mlocked" } else { "" }
            )
        } else {
            format!(
                "tiers 0+1 in RAM ({}, {} rows, {:.2} GB{}), other rows from the SSD ({})",
                self.fmt_name,
                self.n_res,
                self.ram_bytes() as f64 / 1e9,
                if self.locked { ", mlocked" } else { "" },
                match self.rd.cold {
                    Cold::Cache => "pread, page cache",
                    Cold::DontNeed => "pread + fadvise DONTNEED",
                    Cold::Direct if self.rd.direct.iter().all(|d| d.is_some()) => "O_DIRECT",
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
        let mut hits = Vec::with_capacity((self.n - 1) * self.hpn);
        self.rows(id, base, &mut hits, miss);
        let (dim, rb) = (self.dim, self.rb);
        for (dst, i) in hits {
            let d = dst - base;
            self.fmt.decode(&self.res.bytes()[i * rb..(i + 1) * rb], &mut out[d..d + dim]);
        }
    }

    /// The rows of the token `id` that follows `ctx`, per head at offset `base` + head * dim of the token's output:
    /// the resident ones appended to `hits` as (offset, resident row), the missing ones to `miss` as (offset, table
    /// row); updates `ctx` and the hit counter.
    fn rows(&mut self, id: i64, base: usize, hits: &mut Vec<(usize, usize)>, miss: &mut Vec<(usize, i64)>) {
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
                let dst = base + head * dim;
                let hit = match &self.index {
                    Some(ix) => ix.get(r as usize),
                    None => Some(r as usize),
                };
                match hit {
                    Some(i) => {
                        hits.push((dst, i));
                        self.resident_hits += 1;
                    }
                    None => miss.push((dst, r)),
                }
            }
        }
        self.ctx = hist[t - (n - 1)..].to_vec();
    }

    fn locate(&self, r: i64) -> (usize, u64) {
        let sh = self.starts.partition_point(|&s| s <= r) - 1;
        let (fi, off) = self.shards[sh];
        let rr = (r - self.starts[sh]) as u64;
        if self.blocked {
            return (fi, c8_offset(rr));
        }
        (fi, off + rr * self.rb as u64)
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
            let rows = self.read_many(&reads.iter().map(|&(_, fi, off)| (fi, off)).collect::<Vec<_>>());
            let dim = self.dim;
            for ((dst, _, _), row) in reads.iter().zip(rows) {
                self.fmt.decode(&row?, &mut out[*dst..dst + dim]);
            }
            self.ssd_ns += t0.elapsed().as_nanos() as u64;
        }
        Ok(out)
    }

    /// Embeddings of consecutive tokens (as `embed` for each in order) as FP16 (util::f32_to_f16 of each value) into
    /// `out` ([ids.len(), width]). The rows missing from RAM are read by a pool of threads first; then up to 8 threads
    /// decode and convert the rows (a 4096-token prefill chunk has 65536 rows: ~25 ms on one Thor core for the 6-bit
    /// trellis rows and the conversion).
    pub fn embed_batch_f16(&mut self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        let w = self.width();
        let (dim, rb) = (self.dim, self.rb);
        let mut hits: Vec<(usize, usize)> = Vec::with_capacity(ids.len() * w / dim);
        let mut miss: Vec<(usize, i64)> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            self.rows(id as i64, i * w, &mut hits, &mut miss);
        }
        self.ssd_reads += miss.len() as u64;
        let mut cold: Vec<(usize, Vec<u8>)> = Vec::new();
        // rows read in the background for this chunk (the same rows of the same files: same bytes)
        let mut early: std::collections::HashMap<(usize, u64), Vec<u8>> = std::collections::HashMap::new();
        if let Some(p) = self.prefetched.take() {
            if let Ok(rows) = p.handle.join() {
                for (k, r) in p.keys.into_iter().zip(rows) {
                    if let Ok(b) = r {
                        early.insert(k, b);
                    }
                }
            }
        }
        if !miss.is_empty() {
            let t0 = std::time::Instant::now();
            let mut reads: Vec<(usize, usize, u64)> = Vec::new();
            for &(dst, r) in &miss {
                let (fi, off) = self.locate(r);
                match early.get(&(fi, off)) {
                    Some(b) => cold.push((dst, b.clone())),
                    None => reads.push((dst, fi, off)),
                }
            }
            if !reads.is_empty() {
                let rows = self.read_many(&reads.iter().map(|&(_, fi, off)| (fi, off)).collect::<Vec<_>>());
                for (&(dst, _, _), row) in reads.iter().zip(rows) {
                    cold.push((dst, row?));
                }
            }
            cold.sort_unstable_by_key(|c| c.0);
            self.ssd_ns += t0.elapsed().as_nanos() as u64;
        }
        // threads over contiguous token ranges; `hits` is in output order, `cold` sorted
        let out = &mut out[..ids.len() * w];
        let threads =
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(ids.len().div_ceil(64)).max(1);
        let per = ids.len().div_ceil(threads) * w;
        let (fmt, res) = (&self.fmt, self.res.bytes());
        let job = |lo: usize, part: &mut [u16]| {
            let mut v = vec![0f32; dim];
            let put = |dst: usize, row: &[u8], v: &mut [f32], part: &mut [u16]| {
                fmt.decode(row, v);
                for (d, &x) in part[dst - lo..dst - lo + dim].iter_mut().zip(v.iter()) {
                    *d = crate::util::f32_to_f16(x);
                }
            };
            let hi = lo + part.len();
            let a = hits.partition_point(|h| h.0 < lo);
            for &(dst, i) in hits[a..].iter().take_while(|h| h.0 < hi) {
                put(dst, &res[i * rb..(i + 1) * rb], &mut v, part);
            }
            let a = cold.partition_point(|c| c.0 < lo);
            for (dst, row) in cold[a..].iter().take_while(|c| c.0 < hi) {
                put(*dst, row, &mut v, part);
            }
        };
        if threads == 1 {
            job(0, out);
        } else {
            std::thread::scope(|s| {
                for (t, part) in out.chunks_mut(per).enumerate() {
                    let job = &job;
                    s.spawn(move || job(t * per, part));
                }
            });
        }
        Ok(())
    }

    /// Starts reading, in the background, the cold rows of `ids` following the tokens given so far (the next
    /// prefill chunk, while this one computes); [`NGram::embed_batch_f16`] of those ids then takes them from memory.
    /// The context and counters are left as they were. A no-op when every row is in RAM.
    pub fn prefetch(&mut self, ids: &[u32]) {
        let (ctx, hits) = (self.ctx.clone(), self.resident_hits);
        let w = self.width();
        let mut h: Vec<(usize, usize)> = Vec::new();
        let mut miss: Vec<(usize, i64)> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            self.rows(id as i64, i * w, &mut h, &mut miss);
        }
        (self.ctx, self.resident_hits) = (ctx, hits);
        self.prefetched = None;
        if miss.is_empty() {
            return;
        }
        let mut keys: Vec<(usize, u64)> = miss.iter().map(|&(_, r)| self.locate(r)).collect();
        keys.sort_unstable();
        keys.dedup();
        let rd = self.rd.clone();
        let pool =
            self.prefetch_pool.get_or_insert_with(|| std::sync::Arc::new(ReadPool::start(rd, READ_THREADS))).clone();
        let k = keys.clone();
        let handle = std::thread::spawn(move || pool.read(&k));
        self.prefetched = Some(Prefetched { keys, handle });
    }

    /// The rows at (file, offset) `reads`, in order: one inline, more by the reader threads.
    fn read_many(&mut self, reads: &[(usize, u64)]) -> Vec<Result<Vec<u8>>> {
        if reads.len() == 1 {
            return vec![self.rd.read_row(reads[0].0, reads[0].1)];
        }
        let rd = self.rd.clone();
        self.pool.get_or_insert_with(|| ReadPool::start(rd, READ_THREADS)).read(reads)
    }
}

/// Reader threads for the n-gram rows outside RAM. A decode step reads a few rows at once (~6 per token on the RTX
/// 3080 machine with the tiers in RAM); a thread spawned per row cost more than the ~120 us SATA read itself (stack
/// mapping, creation, join: ~1 ms per token in all), so the threads stay. SSD reads are latency-bound: up to
/// READ_THREADS in flight (prefill chunks read thousands of rows).
const READ_THREADS: usize = 32;

/// The shard files (shared with the reader threads).
struct Readers {
    files: Vec<File>,
    /// O_DIRECT descriptors of `files` (Cold::Direct)
    direct: Vec<Option<File>>,
    cold: Cold,
    /// bytes of a stored row
    rb: usize,
}

impl Readers {
    fn read_row(&self, fi: usize, off: u64) -> Result<Vec<u8>> {
        let dim = self.rb;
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

/// Cold rows read in the background: the keys (file, offset) and the reads in flight, in key order.
struct Prefetched {
    keys: Vec<(usize, u64)>,
    handle: std::thread::JoinHandle<Vec<Result<Vec<u8>>>>,
}

struct PoolState {
    /// (result index, file, offset)
    jobs: std::collections::VecDeque<(usize, usize, u64)>,
    out: Vec<Option<Result<Vec<u8>>>>,
    pending: usize,
    stop: bool,
}

struct ReadPool {
    /// state, "jobs queued" (workers wait), "batch done" (the caller waits)
    st: std::sync::Arc<(std::sync::Mutex<PoolState>, std::sync::Condvar, std::sync::Condvar)>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ReadPool {
    fn start(rd: std::sync::Arc<Readers>, n: usize) -> ReadPool {
        let st = std::sync::Arc::new((
            std::sync::Mutex::new(PoolState { jobs: Default::default(), out: vec![], pending: 0, stop: false }),
            std::sync::Condvar::new(),
            std::sync::Condvar::new(),
        ));
        let threads = (0..n)
            .map(|_| {
                let (st, rd) = (st.clone(), rd.clone());
                std::thread::spawn(move || {
                    let (m, work, done) = &*st;
                    let mut g = m.lock().unwrap();
                    loop {
                        if g.stop {
                            return;
                        }
                        let Some((i, fi, off)) = g.jobs.pop_front() else {
                            g = work.wait(g).unwrap();
                            continue;
                        };
                        drop(g);
                        let r = rd.read_row(fi, off);
                        g = m.lock().unwrap();
                        g.out[i] = Some(r);
                        g.pending -= 1;
                        if g.pending == 0 {
                            done.notify_one();
                        }
                    }
                })
            })
            .collect();
        ReadPool { st, threads }
    }

    /// Reads `reads` (file, offset) on the threads; results in order.
    fn read(&self, reads: &[(usize, u64)]) -> Vec<Result<Vec<u8>>> {
        let (m, work, done) = &*self.st;
        let mut g = m.lock().unwrap();
        g.out = (0..reads.len()).map(|_| None).collect();
        g.pending = reads.len();
        g.jobs.extend(reads.iter().enumerate().map(|(i, &(fi, off))| (i, fi, off)));
        // (a thread per job: notify_all woke all 32 threads for ~8 rows, on a machine whose cores the CPU experts spin on)
        for _ in 0..reads.len().min(self.threads.len()) {
            work.notify_one();
        }
        while g.pending > 0 {
            g = done.wait(g).unwrap();
        }
        std::mem::take(&mut g.out)
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err(Error("n-gram read lost".into()))))
            .collect()
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.st.0.lock().unwrap().stop = true;
        self.st.1.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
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
    use super::{codebook_mul1, f16_to_f32, f32_to_f16, ResIndex, RowFmt};

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn f16_round_trip() {
        for h in (0u16..=0xFFFF).filter(|h| (h >> 10) & 0x1F != 0x1F) {
            assert_eq!(f32_to_f16(f16_to_f32(h)), h, "{h:#x}");
        }
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00); // tie to even
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
    }

    /// Values of tools/ngram-trellis/convert.py (codebook_raw, Coder + pack + decode on N(0, 0.25^2) rows).
    #[test]
    fn trellis_matches_the_converter() {
        let cb = codebook_mul1();
        let bits = |i: usize| f32_to_f16(cb[i]);
        assert_eq!([bits(0), bits(1), bits(12345), bits(65535)], [0xc2e8, 0x3921, 0xbda3, 0xb936]);
        assert_eq!(cb.iter().map(|&v| v as f64).sum::<f64>(), -126.55587005615234);
        assert_eq!(cb.iter().map(|&v| v.abs() as f64).sum::<f64>(), 52981.75151824951);
        let cases = [
            (6, "ec345cf358a944551c0664698a7da7dd201c277ebc0b4ba64d444c6cb7744c0bfabf607db37375e199e6e51158f6a866bd47771d325c8a9abeb7dd60d3d6beb04b7b6cd81ee8b5d55327f1c7aade3671f026243f7a27eba30ede93f5bda46f87ed1aaa80",
             [0x3f02f7d0u32, 0xbf22bac0, 0x3ddc8fc0, 0x3e437da0, 0x3d30b9e0], -0.4622120037674904),
            (5, "5e34cb552dfca0fa5bdf163b12a4d5f999d78c81b45d680ebff14e813aa69dadfa7b1527fb6ac805dc761dfb64ecb983112a49c54858e1681f8b86a748c99e0216e49fa5ecc4e7eb67edc9bd82e263eb4bc99a20",
             [0x3ee0c610, 0x3e425700, 0x3eb55ff0, 0x3e833868, 0x3d0da920], 1.9156132265925407),
        ];
        for (k, rec, want, sum) in cases {
            let fmt = RowFmt::Trellis { k, cb: cb.clone() };
            let rec = hex(rec);
            assert_eq!(rec.len(), fmt.row_bytes(128));
            let mut out = [0f32; 128];
            fmt.decode(&rec, &mut out);
            assert_eq!([0, 1, 2, 63, 127].map(|i| out[i].to_bits()), want, "k = {k}");
            assert_eq!(out.iter().map(|&v| v as f64).sum::<f64>(), sum, "k = {k}");
        }
    }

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
