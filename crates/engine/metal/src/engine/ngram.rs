//! N-gram embedding table (PLE input), a port of the reference's `NGram::embed`: the resident tiers in RAM (sorted row
//! ids + rows), the other rows read row by row from the flat shards with `pread` under `F_NOCACHE` (in parallel,
//! src/engine/blockio.rs).
//!
//! Three row formats ([`Store::locate`]): FP8 E4M3 with one table-wide scale (ngram-fp8/ + ngram-tiers/, 128 bytes per
//! row); the trellis store (ngram-trellis/: shards, format.json, resident.bin + resident-ids.npy; 100 bytes per row
//! at 6 bits), used when ngram-trellis/format.json exists; the tail-biting table (fmt2 spec 8.2 Part C: ngram-c8b/ shards
//! in 4 KB blocks, of 132-byte records at 8 bits per value or 68-byte records at 4 bits, as its format.json says;
//! resident tier ngram-c8b-tiers/), used when ngram-c8b/format.json exists (first). MICRINF_NGRAM_FORMAT=fp8 forces the FP8
//! table. Rows stay in their stored format in RAM and on disk and are decoded on the CPU when a token looks them up
//! ([`RowFmt::decode`]).
use std::{
    fs::File,
    os::fd::AsRawFd,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    sync::Arc,
};

use super::blockio::{self, BlockBuf};
use super::config::Config;
use crate::gpu::{Error, Result};
use crate::loader::Plan;
use crate::mtp::rollback::ngram_ctx_after;
use crate::npy;
use crate::safetensors::{parse_json, Json};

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

/// Trellis store format id (ngram-trellis/format.json `format`).
pub const TRELLIS_FORMAT: &str = "micrinf-ngram-trellis-v1";

/// FP8 E4M3 byte -> value x table scale, as float32 and as fp16 bits (`f32_to_f16` of each entry).
pub struct Fp8Lut {
    f32: [f32; 256],
    f16: [u16; 256],
}

/// How one stored row becomes `dim` values.
pub enum RowFmt {
    /// FP8 E4M3 bytes through a LUT holding value x table scale
    Fp8(Box<Fp8Lut>),
    /// trellis record (written by the n-gram trellis converter): FP16 scale (LE), u16 initial state (LE), dim - 1
    /// symbols of k bits, MSB first, zero-padded to a byte; state_t = (symbol_t << (16 - k)) | (state_{t-1} >> k),
    /// value_t = cb[state_t] * scale (float32)
    Trellis { k: u32, cb: Box<[f32; 1 << 16]> },
    /// tail-biting record (one 128-value segment of k = 8 or 4 bits per value): 4 k words (16 k bytes, LE), the fp16 row
    /// scale (LE), 2 zero bytes; state t = the 16-bit window at bit k t of the cyclic word stream, value_t =
    /// CB[state_t] * scale (f32), row = signs * H (values) (unnormalized 128-point Hadamard; no table-wide scale)
    C8(Box<C8Rows>),
}

/// The constants of [`RowFmt::C8`]: bits per value (8 or 4), their codebook (3INST, the C8 or the C5 constants) as
/// float32 and the table's signs.
pub struct C8Rows {
    k: usize,
    cb: Box<[f32; 1 << 16]>,
    signs: [f32; 128],
}

/// Bytes of an 8-bit record (words, fp16 scale, 2 zero bytes)
pub const C8_RECORD: usize = 132;
/// Format id of the C8 table (ngram-c8b/format.json `format`)
pub const C8_FORMAT: &str = "fmt2-ngram-c8-block-v1";
/// Row reads in flight of a lookup
const READS: usize = 64;
/// Default resident rows of the C8 tier (~0.4 GB: the best-ranked rows of resident-rank.npy)
pub const C8_RESIDENT_ROWS: usize = 3_030_303;

/// Value type of a lookup: float32, or fp16 bits (u16: each value `f32_to_f16` of the float32 one).
pub trait Val: Copy + Default + Send + Sync {
    fn of(v: f32) -> Self;
    fn fp8_lut(l: &Fp8Lut) -> &[Self; 256];
}

impl Val for f32 {
    #[inline(always)]
    fn of(v: f32) -> f32 {
        v
    }
    #[inline(always)]
    fn fp8_lut(l: &Fp8Lut) -> &[f32; 256] {
        &l.f32
    }
}

impl Val for u16 {
    #[inline(always)]
    fn of(v: f32) -> u16 {
        npy::f32_to_f16(v)
    }
    #[inline(always)]
    fn fp8_lut(l: &Fp8Lut) -> &[u16; 256] {
        &l.f16
    }
}

impl RowFmt {
    /// FP8 E4M3 rows of the table-wide scale `scale`.
    pub fn fp8(scale: f32) -> RowFmt {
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
            *l = v * scale;
        }
        RowFmt::Fp8(Box::new(Fp8Lut { f32: lut, f16: lut.map(npy::f32_to_f16) }))
    }

    /// Trellis rows of `k` bits per value (1..=8), mul1 codebook.
    pub fn trellis(k: u32) -> RowFmt {
        assert!((1..=8).contains(&k), "trellis k = {k}");
        RowFmt::Trellis { k, cb: codebook_mul1() }
    }

    /// C8 rows (fmt2 spec 8.2 Part C) with the table's sign vector (128 values of +-1).
    pub fn c8(signs: &[i8; 128]) -> RowFmt {
        RowFmt::tail(8, signs)
    }

    /// Tail-biting rows of `k` bits per value: 8 (the C8 constants) or 4 (C5).
    pub fn tail(k: usize, signs: &[i8; 128]) -> RowFmt {
        let codec = tail_codec(k);
        let cb: Vec<f32> = (0..1u32 << 16).map(|s| npy::f16_to_f32(codec.value(s))).collect();
        RowFmt::C8(Box::new(C8Rows {
            k,
            cb: cb.into_boxed_slice().try_into().expect("65536 codebook values"),
            signs: signs.map(|v| v as f32),
        }))
    }

    /// Bytes of one stored row of `dim` values.
    pub fn row_bytes(&self, dim: usize) -> usize {
        match self {
            RowFmt::Fp8(_) => dim,
            RowFmt::C8(c) => 16 * c.k + 4,
            RowFmt::Trellis { k, .. } => 4 + ((dim - 1) * *k as usize).div_ceil(8),
        }
    }

    /// Short name of the row format.
    pub fn describe(&self) -> String {
        match self {
            RowFmt::Fp8(_) => "FP8".into(),
            RowFmt::Trellis { k, .. } => format!("trellis {k}-bit"),
            RowFmt::C8(c) if c.k == 8 => "C8 trellis".into(),
            RowFmt::C8(c) => format!("{}-bit tail-biting trellis", c.k),
        }
    }

    /// Values of the stored row `row` (at least [`Self::row_bytes`] bytes) into `out` (`dim` values).
    #[inline]
    pub fn decode<T: Val>(&self, row: &[u8], out: &mut [T]) {
        match self {
            RowFmt::Fp8(l) => {
                let lut = T::fp8_lut(l);
                for (o, &b) in out.iter_mut().zip(row) {
                    *o = lut[b as usize];
                }
            }
            RowFmt::Trellis { k, cb } => {
                let k = *k;
                let scale = npy::f16_to_f32(u16::from_le_bytes([row[0], row[1]]));
                let mut st = u16::from_le_bytes([row[2], row[3]]) as u32;
                out[0] = T::of(cb[st as usize] * scale);
                // bit reader: `nb` unread bits in the low end of `acc` (< k + 8 <= 16)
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
                    *o = T::of(cb[(st & 0xFFFF) as usize] * scale);
                }
            }
            RowFmt::C8(c) => {
                let n = 16 * c.k;
                c.decode(&row[..n], u16::from_le_bytes([row[n], row[n + 1]]), out)
            }
        }
    }
}

impl C8Rows {
    /// The 128 values of a row from its words (16 k bytes) and fp16 scale bits.
    #[inline]
    pub fn decode<T: Val>(&self, w: &[u8], scale: u16, out: &mut [T]) {
        let scale = npy::f16_to_f32(scale);
        let mut v = [0f32; 128];
        if self.k == 8 {
            for (t, x) in v.iter_mut().enumerate() {
                let st = w[t] as usize | (w[(t + 1) & 127] as usize) << 8;
                *x = self.cb[st] * scale;
            }
        } else {
            // two states per byte: at its bits 0 and 4
            for (b, x) in v.chunks_exact_mut(2).enumerate() {
                let z = w[b] as usize | (w[(b + 1) & 63] as usize) << 8 | (w[(b + 2) & 63] as usize) << 16;
                x[0] = self.cb[z & 0xFFFF] * scale;
                x[1] = self.cb[(z >> 4) & 0xFFFF] * scale;
            }
        }
        crate::c8::fwht(&mut v);
        for ((o, x), s) in out.iter_mut().zip(v).zip(self.signs) {
            *o = T::of(x * s);
        }
    }
}

/// The codec of a tail-biting table of `k` bits per value.
fn tail_codec(k: usize) -> crate::codec::Codec {
    match k {
        8 => crate::c8::Tag::C8.codec(),
        4 => crate::c8::Tag::S1.codec(),
        _ => panic!("n-gram rows of {k} bits"),
    }
}

/// The "mul1" trellis codebook (ExLlamaV3's): for state s, x = s * 0x83DCD12D mod 2^32, value =
/// FP16((1024 + the sum of x's 4 bytes) * FP16(0x1EEE) + FP16(0xC931)), as float32.
pub fn codebook_mul1() -> Box<[f32; 1 << 16]> {
    let (c1, c2) = (npy::f16_to_f32(0x1EEE) as f64, npy::f16_to_f32(0xC931) as f64);
    let v: Vec<f32> = (0..1u32 << 16)
        .map(|s| {
            let x = s.wrapping_mul(0x83DC_D12D);
            let bsum = x.to_le_bytes().iter().map(|&b| b as u32).sum::<u32>();
            // exact in f32 (a multiple of 2^-18 below 2^4), so one rounding to FP16
            npy::f16_to_f32(npy::f32_to_f16(((1024 + bsum) as f64 * c1 + c2) as f32))
        })
        .collect();
    v.into_boxed_slice().try_into().expect("65536 codebook values")
}

/// Where the table is and how its rows are stored.
pub struct Store {
    /// directory of the shard files
    pub dir: PathBuf,
    /// (file name, data offset, rows) per shard, in row order
    pub shards: Vec<(String, u64, i64)>,
    /// directory of resident.bin + resident-ids.npy (tiers 0+1)
    pub tiers: PathBuf,
    pub fmt: RowFmt,
    pub dim: usize,
    /// rows per block of `block` bytes in a shard file (row r at data offset + (r / rpb) block + (r % rpb) row
    /// bytes): the tail-biting tables 31 or 60 rows per 4096 bytes, the other formats 1 row per row bytes
    pub rpb: usize,
    pub block: usize,
}

impl Store {
    /// The trellis store when `wd`/ngram-trellis/format.json exists (unless MICRINF_NGRAM_FORMAT=fp8), else the FP8
    /// table of cpp-meta.txt (ngram-fp8/, ngram-tiers/).
    pub fn locate(c: &Config, wd: &Path) -> Result<Store> {
        let td = wd.join("ngram-trellis");
        let force_fp8 = std::env::var("MICRINF_NGRAM_FORMAT").is_ok_and(|v| v == "fp8");
        if !force_fp8 && wd.join("ngram-c8b/format.json").exists() {
            return Store::c8(c, wd);
        }
        if !force_fp8 && td.join("format.json").exists() {
            return Store::trellis(c, &td);
        }
        Ok(Store::fp8(c, &wd.join("ngram-fp8"), &wd.join("ngram-tiers")))
    }

    /// The FP8 table of cpp-meta.txt: shards in `dir`, resident tiers in `tiers`.
    pub fn fp8(c: &Config, dir: &Path, tiers: &Path) -> Store {
        Store {
            dir: dir.to_path_buf(),
            shards: c.shards.iter().map(|sh| (sh.file.clone(), sh.offset, sh.rows)).collect(),
            tiers: tiers.to_path_buf(),
            fmt: RowFmt::fp8(c.ngram_scale),
            dim: c.shards.last().map_or(128, |sh| sh.dim),
            rpb: 1,
            block: c.shards.last().map_or(128, |sh| sh.dim),
        }
    }

    /// The C8 table of `wd`/ngram-c8b (format.json checked against the shard files and the model's n-gram heads),
    /// resident tier in `wd`/ngram-c8b-tiers.
    pub fn c8(c: &Config, wd: &Path) -> Result<Store> {
        let dir = wd.join("ngram-c8b");
        let p = dir.join("format.json");
        let bad = |m: &str| Error(format!("{}: {m}", p.display()));
        let text = std::fs::read(&p).map_err(|e| bad(&e.to_string()))?;
        let j = parse_json(&text, "format.json")?;
        let num = |v: Option<&Json>, what: &str| match v {
            Some(Json::Num(n)) => Ok(*n),
            _ => Err(bad(&format!("{what}: missing or not a non-negative integer"))),
        };
        match j.get("format") {
            Some(Json::Str(f)) if f == C8_FORMAT => {}
            Some(Json::Str(f)) => return Err(bad(&format!("format {f:?}, expected {C8_FORMAT:?}"))),
            _ => return Err(bad("no format")),
        }
        let geo = ["record_bytes", "records_per_block", "block_bytes", "data_offset", "rate_bits"]
            .map(|k| num(j.get(k), k))
            .into_iter()
            .collect::<Result<Vec<u64>>>()?;
        let (bits, consts) = match geo[..] {
            [132, 31, 4096, 4096, 1024] => (8, crate::codec::Inst3Consts::C8),
            [68, 60, 4096, 4096, 512] => (4, crate::codec::Inst3Consts::C5),
            _ => {
                return Err(bad(&format!(
                    "record_bytes / records_per_block / block_bytes / data_offset / rate_bits {geo:?}, this engine \
                     reads [132, 31, 4096, 4096, 1024] and [68, 60, 4096, 4096, 512]"
                )))
            }
        };
        let rpb = geo[1];
        let k = crate::store::inst3_consts(j.get("consts").ok_or_else(|| bad("no consts"))?).map_err(|m| bad(&m))?;
        if k != consts {
            return Err(bad(&format!("consts {k:?}, expected {consts:?} at {bits} bits per value")));
        }
        // (the JSON reader keeps non-negative integers only: the signs list is read from the text)
        let signs = signs_of(&text).ok_or_else(|| bad("signs: expected a list of 128 values of +-1"))?;
        let Some(Json::Arr(files)) = j.get("shards") else { return Err(bad("shards: missing or not a list")) };
        let mut shards = Vec::new();
        let mut next = 0u64;
        for f in files {
            let Some(Json::Str(name)) = f.get("file") else { return Err(bad("shards: an entry without a file")) };
            if name.is_empty() || name.contains('/') || name.starts_with('.') {
                return Err(bad(&format!("shards: bad file name {name:?}")));
            }
            let (first, rows) = (num(f.get("first_id"), "first_id")?, num(f.get("rows"), "rows")?);
            if first != next {
                return Err(bad(&format!("{name}: first_id {first}, expected {next} (shards in id order)")));
            }
            let want = 4096 + rows.div_ceil(rpb) * 4096;
            let len = std::fs::metadata(dir.join(name)).map_err(|e| bad(&format!("{name}: {e}")))?.len();
            if len != want {
                return Err(bad(&format!("{name}: {len} bytes, expected {want} for {rows} rows")));
            }
            shards.push((name.clone(), 4096u64, rows as i64));
            next += rows;
        }
        let heads = (c.ngram.max(1) - 1) * c.heads_per_ngram;
        if heads * 128 != c.ple_dim {
            return Err(bad(&format!(
                "rows of 128 values: the model's {heads} n-gram heads of the PLE input ({}) need {}",
                c.ple_dim,
                c.ple_dim / heads.max(1)
            )));
        }
        let need: i64 = c.ngram_sizes.iter().sum();
        if (next as i64) < need {
            return Err(bad(&format!("{next} rows, the model's n-gram heads need {need}")));
        }
        Ok(Store {
            dir,
            shards,
            tiers: wd.join("ngram-c8b-tiers"),
            fmt: RowFmt::tail(bits, &signs),
            dim: 128,
            rpb: rpb as usize,
            block: 4096,
        })
    }

    /// The trellis store in `td` (format.json checked against the shard files and the model's n-gram heads).
    pub fn trellis(c: &Config, td: &Path) -> Result<Store> {
        let p = td.join("format.json");
        let bad = |m: &str| Error(format!("{}: {m}", p.display()));
        let text = std::fs::read(&p).map_err(|e| bad(&e.to_string()))?;
        let j = parse_json(&text, "format.json")?;
        let num = |v: Option<&Json>, what: &str| match v {
            Some(Json::Num(n)) => Ok(*n),
            _ => Err(bad(&format!("{what}: missing or not a non-negative integer"))),
        };
        let st = |k: &str| match j.get(k) {
            Some(Json::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        if st("format") != Some(TRELLIS_FORMAT) {
            return Err(bad(&format!("format {:?}, expected {TRELLIS_FORMAT:?}", st("format").unwrap_or("?"))));
        }
        if st("codebook") != Some("mul1") {
            return Err(bad(&format!("codebook {:?}, only \"mul1\" is supported", st("codebook").unwrap_or("?"))));
        }
        let k = num(j.get("k"), "k")?;
        if !(1..=8).contains(&k) {
            return Err(bad(&format!("k = {k} (1..8 supported)")));
        }
        let dim = num(j.get("dim"), "dim")? as usize;
        let heads = (c.ngram.max(1) - 1) * c.heads_per_ngram;
        if dim < 2 || heads.checked_mul(dim) != Some(c.ple_dim) {
            return Err(bad(&format!(
                "dim {dim}: the model's {heads} n-gram heads of the PLE input ({}) need {}",
                c.ple_dim,
                c.ple_dim / heads.max(1)
            )));
        }
        let fmt = RowFmt::trellis(k as u32);
        let rb = fmt.row_bytes(dim);
        let stored = num(j.get("record_bytes"), "record_bytes")?;
        if stored != rb as u64 {
            return Err(bad(&format!("record_bytes {stored}, expected {rb} (4 + ceil({} x {k} / 8))", dim - 1)));
        }
        let Some(Json::Arr(files)) = j.get("files") else { return Err(bad("files: missing or not a list")) };
        if files.is_empty() {
            return Err(bad("files: empty"));
        }
        let mut shards = Vec::new();
        for f in files {
            let Some(Json::Str(name)) = f.get("name") else { return Err(bad("files: an entry without a name")) };
            if name.is_empty() || name.contains('/') || name.starts_with('.') {
                return Err(bad(&format!("files: bad name {name:?}")));
            }
            let rows = num(f.get("rows"), &format!("files {name} rows"))?;
            let len = std::fs::metadata(td.join(name)).map_err(|e| bad(&format!("{name}: {e}")))?.len();
            if Some(len) != rows.checked_mul(rb as u64) {
                return Err(bad(&format!("{name}: {len} bytes, expected {rows} rows of {rb} bytes")));
            }
            shards.push((name.clone(), 0u64, rows as i64));
        }
        let rows: i64 = shards.iter().map(|s| s.2).sum();
        if num(j.get("rows"), "rows")? != rows as u64 {
            return Err(bad(&format!("rows {} != {rows}, the sum of the files' rows", num(j.get("rows"), "rows")?)));
        }
        let need: i64 = c.ngram_sizes.iter().sum();
        if rows < need {
            return Err(bad(&format!("{rows} rows, the model's n-gram heads need {need}")));
        }
        Ok(Store { dir: td.to_path_buf(), shards, tiers: td.to_path_buf(), fmt, dim, rpb: 1, block: rb })
    }
}

/// The `"signs": [..]` list of a C8 format.json text as 128 values of +-1.
fn signs_of(text: &[u8]) -> Option<[i8; 128]> {
    let t = std::str::from_utf8(text).ok()?;
    let a = t.find("\"signs\"")?;
    let b = a + t[a..].find('[')?;
    let e = b + t[b..].find(']')?;
    let v: Vec<i8> = t[b + 1..e]
        .split(',')
        .map(|x| x.trim().parse::<i8>().ok().filter(|&v| v == 1 || v == -1))
        .collect::<Option<_>>()?;
    v.try_into().ok()
}

/// The resident ids and the stored rows to keep of a tail-biting table's tier in `tiers` (resident-ids.npy, resident.bin
/// of `rb`-byte records, resident-rank.npy) within a budget of `budget` rows: all rows (read by `plan`) when they fit, else the
/// best-ranked `budget` (idx = sort(rank[:budget])), gathered now from resident.bin in sequential chunks.
fn c8_resident(tiers: &Path, rb: usize, budget: usize, plan: &mut Plan) -> Result<(Vec<i32>, Vec<u8>)> {
    let (ip, bp, rp) = (tiers.join("resident-ids.npy"), tiers.join("resident.bin"), tiers.join("resident-rank.npy"));
    if !ip.exists() {
        eprintln!("warning: {} missing: every n-gram row is read from the SSD", ip.display());
        return Ok((vec![], vec![]));
    }
    let (_, ids) = npy::read::<i32>(&ip, "'<i4'")?;
    let n = ids.len();
    let len = std::fs::metadata(&bp).map_err(|e| Error(format!("{}: {e}", bp.display())))?.len() as usize;
    if len != n * rb {
        return Err(Error(format!("{}: {len} bytes, expected {n} records of {rb}", bp.display())));
    }
    if budget >= n {
        let f = plan.open(&bp)?;
        let mut res = vec![0u8; len];
        // SAFETY: the heap block of `res` does not move with the NGram, and nothing reads it before the plan ran
        unsafe { plan.add(f, 0, res.as_mut_ptr(), len)? };
        return Ok((ids, res));
    }
    let (_, rank) = npy::read::<i32>(&rp, "'<i4'")?;
    if rank.len() != n {
        return Err(Error(format!("{}: {} entries, expected {n}", rp.display(), rank.len())));
    }
    let mut idx: Vec<usize> = rank[..budget].iter().map(|&r| r as usize).collect();
    idx.sort_unstable();
    if idx.windows(2).any(|w| w[0] == w[1]) || idx.last().is_some_and(|&i| i >= n) {
        return Err(Error(format!("{}: not a permutation of the resident rows", rp.display())));
    }
    let t = std::time::Instant::now();
    let f = open_nocache(&bp)?;
    let mut res = vec![0u8; budget * rb];
    const CHUNK: usize = 1 << 19; // records per read (66 MB)
    let mut buf = vec![0u8; CHUNK * rb];
    let (mut k, mut c0) = (0usize, 0usize);
    while k < budget {
        c0 = c0.max(idx[k] / CHUNK * CHUNK);
        let m = CHUNK.min(n - c0);
        f.read_exact_at(&mut buf[..m * rb], (c0 * rb) as u64)?;
        while k < budget && idx[k] < c0 + m {
            let o = (idx[k] - c0) * rb;
            res[k * rb..(k + 1) * rb].copy_from_slice(&buf[o..o + rb]);
            k += 1;
        }
        c0 += m;
    }
    eprintln!("n-gram tier: {budget} of {n} rows in {:.2} s", t.elapsed().as_secs_f64());
    Ok((idx.iter().map(|&i| ids[i]).collect(), res))
}

/// The n-gram table and the context of the selected sequence.
pub struct NGram {
    table: Arc<NGramTable>,
    /// the last n - 1 tokens (the reference `LayerCache::ple_ctx`); empty = start of the sequence
    pub ctx: Vec<i64>,
}

impl std::ops::Deref for NGram {
    type Target = NGramTable;
    fn deref(&self) -> &NGramTable {
        &self.table
    }
}

/// The table: shared with the threads that read rows ahead (engine/reads.rs).
pub struct NGramTable {
    files: Vec<File>,
    /// (file index, data offset, rows) per shard, in row order
    shards: Vec<(usize, u64)>,
    starts: Vec<i64>,
    offsets: Vec<i64>,
    /// resident row of a table row id (replaces a binary search in the sorted resident ids)
    index: ResIndex,
    /// resident rows, in the stored format
    res: Vec<u8>,
    fmt: RowFmt,
    dim: usize,
    /// bytes of a stored row
    rb: usize,
    /// rows per block, block bytes in the shard files ([`Store::rpb`])
    rpb: usize,
    block: usize,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    eos: i64,
    n: usize,
    hpn: usize,
    /// rows read from the SSD, kept (off unless [`NGram::set_row_cache`])
    rcache: Option<RowCache>,
}

/// A bounded cache of n-gram rows read from the SSD ((file, offset) -> row), cleared when full.
pub(crate) struct RowCache {
    map: std::sync::RwLock<std::collections::HashMap<(usize, u64), Box<[u8]>>>,
    cap: usize,
}

/// Result of [`NGramTable::lookup`]: the rows and the context after the batch.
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

impl Drop for NGramTable {
    fn drop(&mut self) {
        // SAFETY: both blocks are still allocated
        unsafe {
            crate::mlock::forget(self.index.blocks.as_ptr() as *const u8);
            crate::mlock::forget(self.res.as_ptr());
        }
    }
}

impl NGram {
    /// Opens the shards of `store` ([`Store::locate`]); the read of the resident tiers (resident.bin) is added to
    /// `plan`: the table must not be used before the plan ran.
    pub fn new(c: &Config, store: Store, plan: &mut Plan) -> Result<NGram> {
        if c.ngram < 2 || c.ngram > 8 {
            return Err(Error(format!("n-gram size {} (2..8 supported)", c.ngram)));
        }
        let (dir, tiers, dim) = (store.dir.as_path(), store.tiers.as_path(), store.dim);
        let rb = store.fmt.row_bytes(dim);
        let c8 = matches!(store.fmt, RowFmt::C8(_));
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
        let ids_path = tiers.join("resident-ids.npy");
        let (res_ids, res) = if c8 {
            let budget = std::env::var("MICRINF_NGRAM_RESIDENT_ROWS").ok().and_then(|v| v.parse().ok());
            c8_resident(tiers, rb, budget.unwrap_or(C8_RESIDENT_ROWS), plan)?
        } else if ids_path.exists() {
            let (_, ids) = npy::read::<i32>(&ids_path, "'<i4'")?;
            let f = plan.open(&tiers.join("resident.bin"))?;
            let len = std::fs::metadata(tiers.join("resident.bin"))?.len() as usize;
            if len != ids.len() * rb {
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
        if let RowFmt::Trellis { .. } | RowFmt::C8(_) = store.fmt {
            eprintln!(
                "n-gram table: {} ({}, {rb} bytes per row, {:.2} GB in RAM)",
                store.fmt.describe(),
                dir.display(),
                res.len() as f64 / 1e9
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
        let table = NGramTable {
            files,
            shards,
            starts,
            offsets,
            index,
            res,
            fmt: store.fmt,
            dim,
            rb,
            rpb: store.rpb,
            block: store.block,
            mult: c.ngram_mult.clone(),
            sizes: c.ngram_sizes.clone(),
            eos: c.eos,
            n: c.ngram,
            hpn: c.heads_per_ngram,
            rcache: None,
        };
        Ok(NGram { table: Arc::new(table), ctx: vec![] })
    }

    /// A handle of the table for another thread.
    pub fn table(&self) -> Arc<NGramTable> {
        self.table.clone()
    }

    /// The current context (n - 1 tokens; the start of a sequence = n - 1 eos)
    pub fn ctx0(&self) -> Vec<i64> {
        if self.ctx.is_empty() {
            vec![self.eos; self.n - 1]
        } else {
            self.ctx.clone()
        }
    }

    /// Embedding (float32, head-major) of the token `id` that follows `ctx`; updates `ctx`.
    pub fn embed(&mut self, id: i64) -> Result<Vec<f32>> {
        self.embed_batch(&[id as u32])
    }

    /// Embeddings of consecutive tokens (as `embed` for each in order, [ids.len(), width] float32); updates `ctx`.
    pub fn embed_batch(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let ctx = self.ctx0();
        let r = self.lookup::<f32>(&ctx, ids)?;
        Ok(self.commit(r))
    }

    /// Applies the context of a [`Lookup`] (the lookups must be committed in order).
    pub fn commit<T>(&mut self, r: Lookup<T>) -> Vec<T> {
        self.ctx = r.ctx;
        r.out
    }

    /// Keeps up to `rows` rows read from the SSD in RAM (0: off). The values are the same; repeated n-grams (several
    /// sequences on a shared prefix, repeated phrases) skip the uncached preads (~75 us each, ms under SSD load).
    /// Before the table is shared ([`Self::table`]).
    pub fn set_row_cache(&mut self, rows: usize) {
        let t = Arc::get_mut(&mut self.table).expect("the row cache is set before the table is shared");
        t.rcache = (rows > 0).then(|| RowCache { map: Default::default(), cap: rows });
    }
}

impl NGramTable {
    /// Bytes of one stored row (one pread)
    pub fn row_bytes(&self) -> usize {
        self.rb
    }

    /// Short name of the row format.
    pub fn format(&self) -> String {
        self.fmt.describe()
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

    /// Rows of the token `id` that follows the n - 1 tokens `ctx` (one token's (n - 1) hpn heads of `dim` values): the
    /// resident ones decoded into `out`, the missing ones appended to `miss` as (offset in `out` + `base`, row).
    fn plan_rows<T: Val>(&self, ctx: &[i64], id: i64, out: &mut [T], base: usize, miss: &mut Vec<(usize, i64)>) {
        let (dim, rb) = (self.dim, self.rb);
        self.rows_of(ctx, id, |head, r| {
            let dst = head * dim;
            match self.index.get(r as usize) {
                Some(i) => self.fmt.decode(&self.res[i * rb..(i + 1) * rb], &mut out[dst..dst + dim]),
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
        self.lookup(ctx, ids)
    }

    fn locate(&self, r: i64) -> (usize, u64) {
        let sh = self.starts.partition_point(|&s| s <= r) - 1;
        let (fi, off) = self.shards[sh];
        let r = (r - self.starts[sh]) as usize;
        (fi, off + ((r / self.rpb) * self.block + (r % self.rpb) * self.rb) as u64)
    }

    /// Rows of `ids` following the context `ctx` (n - 1 tokens; [`NGram::ctx0`]): [ids.len(), width] values, the
    /// resident ones from RAM ([`Self::plan`]), the others from the SSD ([`Self::fill_misses`]).
    pub fn lookup<T: Val>(&self, ctx: &[i64], ids: &[u32]) -> Result<Lookup<T>> {
        let mut out = vec![T::default(); ids.len() * self.width()];
        let miss = self.plan(ctx, ids, &mut out);
        self.fill_misses(&miss, &mut out, &AtomicBool::new(false))?;
        self.count(ctx, ids);
        Ok(Lookup { out, ctx: ngram_ctx_after(ctx, ids, ids.len(), self.n - 1) })
    }

    /// The first half of a lookup of `ids` after `ctx`: writes the resident rows to `out` ([ids.len(), width] values)
    /// and returns the missing ones for [`Self::fill_misses`]. On up to 8 threads for batches of >= 512 tokens (every
    /// token's context is known up front).
    pub fn plan<T: Val>(&self, ctx: &[i64], ids: &[u32], out: &mut [T]) -> Vec<(usize, i64)> {
        let w = self.width();
        let k = self.n - 1;
        assert_eq!(out.len(), ids.len() * w, "n-gram rows: output size");
        // token i follows full[i .. i + n - 1]
        let full: Vec<i64> = ctx.iter().copied().chain(ids.iter().map(|&t| t as i64)).collect();
        let np = (ids.len() / 256).clamp(1, 8);
        let per = ids.len().div_ceil(np);
        let plan = |i0: usize, o: &mut [T]| -> Vec<(usize, i64)> {
            let mut miss = Vec::new();
            for (j, oj) in o.chunks_mut(w).enumerate() {
                let i = i0 + j;
                self.plan_rows(&full[i..i + k], full[i + k], oj, i * w, &mut miss);
            }
            miss
        };
        if np == 1 {
            return plan(0, out);
        }
        let parts: Vec<Vec<(usize, i64)>> = std::thread::scope(|s| {
            let hs: Vec<_> =
                out.chunks_mut(per * w).enumerate().map(|(c, o)| s.spawn(move || plan(c * per, o))).collect();
            hs.into_iter().map(|h| h.join().expect("n-gram planning thread")).collect()
        });
        parts.concat()
    }

    /// Counts the lookups of `ids` after `ctx` in the usage statistics (crate::stats), when they are on.
    pub fn count(&self, ctx: &[i64], ids: &[u32]) {
        if crate::stats::on() {
            let full: Vec<i64> = ctx.iter().copied().chain(ids.iter().map(|&t| t as i64)).collect();
            self.record(&full, ids.len());
        }
    }

    /// Rows of tokens with their own contexts (a tree verify pass, engine/tree.rs): `rows[j] = (ctx, id)`, the token
    /// `id` following the n - 1 tokens `ctx`; the same values as [`NGram::lookup`] of `id` after `ctx`
    /// ([rows.len(), width]). The table's state is not touched.
    pub fn lookup_rows<T: Val>(&self, rows: &[(Vec<i64>, u32)]) -> Result<Vec<T>> {
        let w = self.width();
        let k = self.n - 1;
        let mut out = vec![T::default(); rows.len() * w];
        let mut miss = Vec::new();
        for (j, (c, id)) in rows.iter().enumerate() {
            if c.len() != k {
                return Err(Error(format!("n-gram context of {} tokens ({k})", c.len())));
            }
            self.plan_rows(c, *id as i64, &mut out[j * w..(j + 1) * w], j * w, &mut miss);
        }
        self.fill_misses(&miss, &mut out, &AtomicBool::new(false))?;
        Ok(out)
    }

    /// Reads the table rows `miss` (output offset, a multiple of `dim`; row id) that the planning did not find resident
    /// into `out`: every different row once (38 % of a 2,048-token chunk's are repeats, the median of 32 prompts), on
    /// up to [`READS`] threads (latency-bound: ~75 us a read), each decoding what it read; the repeats are copied.
    /// Setting `stop` ends the reads with an error.
    pub fn fill_misses<T: Val>(&self, miss: &[(usize, i64)], out: &mut [T], stop: &AtomicBool) -> Result<()> {
        let d = blockio::distinct(miss.iter().copied());
        let mut slots: Vec<Option<&mut [T]>> = out.chunks_mut(self.dim).map(Some).collect();
        let reads =
            d.first.iter().map(|&(dst, r)| (r, slots[dst / self.dim].take().expect("one read per row"))).collect();
        blockio::each(reads, READS, |(r, o), b| match stop.load(Ordering::Relaxed) {
            false => self.read_row(r, b, o),
            true => Err(Error("n-gram reads stopped".into())),
        })?;
        for (dst, src) in d.again {
            out.copy_within(src..src + self.dim, dst);
        }
        Ok(())
    }

    /// The values of the table row `r`, read from its shard (or the row cache).
    fn read_row<T: Val>(&self, r: i64, b: &mut BlockBuf, out: &mut [T]) -> Result<()> {
        let (fi, off) = self.locate(r);
        if let Some(c) = &self.rcache {
            if let Some(r) = c.map.read().unwrap().get(&(fi, off)) {
                self.fmt.decode(r, out);
                return Ok(());
            }
        }
        let row = b.read(&self.files[fi], off, self.rb).map_err(|e| Error(format!("n-gram pread: {e}")))?;
        self.fmt.decode(row, out);
        if let Some(c) = &self.rcache {
            let mut m = c.map.write().unwrap();
            if m.len() >= c.cap {
                m.clear();
            }
            m.insert((fi, off), row.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(h: &mut u64, b: &[u8]) {
        for &x in b {
            *h = (*h ^ x as u64).wrapping_mul(0x100_0000_01b3);
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-ngram-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_npy_i4(path: &Path, ids: &[i32]) {
        let mut h = format!("{{'descr': '<i4', 'fortran_order': False, 'shape': ({},), }}", ids.len());
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        for &i in ids {
            b.extend_from_slice(&i.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    /// cpp-meta.txt of a small model: n = 3, 2 heads per n-gram of 128 values (PLE input 512), 168 table rows.
    const META: &str =
        "config num_hidden_layers 1\nconfig layer_types 1\nconfig ngram_size 3\nconfig heads_per_ngram 2\n\
config ple_embed_dim 512\nconfig eos_token_id 7\nngram_mult 23703573157769 20109073645365 8052911324071\n\
ngram_heads 37 41 43 47\n";

    /// Straightforward trellis encoder of the spec: FP16 scale, u16 initial state, the symbols bit by bit, MSB first.
    fn encode(k: u32, scale: u16, state0: u16, sym: &[u32]) -> Vec<u8> {
        let mut out = vec![0u8; 4 + (sym.len() * k as usize).div_ceil(8)];
        out[0..2].copy_from_slice(&scale.to_le_bytes());
        out[2..4].copy_from_slice(&state0.to_le_bytes());
        let mut bit = 0usize;
        for &s in sym {
            for j in (0..k).rev() {
                if (s >> j) & 1 == 1 {
                    out[4 + bit / 8] |= 0x80 >> (bit % 8);
                }
                bit += 1;
            }
        }
        out
    }

    /// Straightforward decoder of the spec (one bit at a time; states as a list).
    fn decode_ref(k: u32, cb: &[f32], rec: &[u8], dim: usize) -> Vec<f32> {
        let scale = npy::f16_to_f32(u16::from_le_bytes([rec[0], rec[1]]));
        let bit = |i: usize| ((rec[4 + i / 8] >> (7 - i % 8)) & 1) as u32;
        let mut states = vec![u16::from_le_bytes([rec[2], rec[3]]) as u32];
        for t in 1..dim {
            let s = (0..k as usize).fold(0u32, |a, j| (a << 1) | bit((t - 1) * k as usize + j));
            let prev = states[t - 1];
            states.push((s << (16 - k)) | (prev >> k));
        }
        states.iter().map(|&s| cb[s as usize] * scale).collect()
    }

    fn random_record(rng: &mut Rng, k: u32, dim: usize) -> Vec<u8> {
        let mag = 1e-3 + (rng.next() % 1000) as f32 * 1e-4;
        let scale = npy::f32_to_f16(if rng.next() & 1 == 0 { mag } else { -mag });
        let sym: Vec<u32> = (1..dim).map(|_| (rng.next() as u32) & ((1 << k) - 1)).collect();
        encode(k, scale, rng.next() as u16, &sym)
    }

    #[test]
    fn mul1_codebook_known_values() {
        let cb = codebook_mul1();
        // values of the converter's codebook (numpy, FP16 bits)
        let want = [
            (0, 0xc2e8),
            (1, 0x3921),
            (2, 0xb72d),
            (255, 0x3ab3),
            (256, 0xb3db),
            (12345, 0xbda3),
            (40000, 0x3485),
            (65535, 0xb936),
        ];
        for (s, b) in want {
            assert_eq!(npy::f32_to_f16(cb[s]), b, "state {s}");
        }
        assert_eq!(cb.iter().map(|&v| v as f64).sum::<f64>(), -126.55587005615234);
        assert_eq!(cb.iter().map(|&v| v.abs() as f64).sum::<f64>(), 52981.75151824951);
        // by hand: s = 1, x = 0x83DCD12D, bytes 0x2D + 0xD1 + 0xDC + 0x83 = 605; (1024 + 605) * 1774 * 2^-18
        // - 1329 * 2^-7 = 0.641... -> FP16 0x3921 = (1 + 289 / 1024) / 2
        assert_eq!(cb[1], (1.0 + 289.0 / 1024.0) / 2.0);
        assert!((cb[1] as f64 - (1629.0 * 1774.0 / 262144.0 - 1329.0 / 128.0)).abs() < 2f64.powi(-11));
        // every value is an FP16 value, in the codebook's range
        assert!(cb.iter().all(|&v| npy::f16_to_f32(npy::f32_to_f16(v)) == v && (-3.453125..=3.3476563).contains(&v)));
    }

    #[test]
    fn row_bytes() {
        assert_eq!(RowFmt::fp8(1.0).row_bytes(128), 128);
        for (k, b) in [(1, 20), (2, 36), (3, 52), (4, 68), (5, 84), (6, 100), (7, 116), (8, 131)] {
            assert_eq!(RowFmt::trellis(k).row_bytes(128), b, "k = {k}");
            assert_eq!(b, 4 + (127 * k as usize).div_ceil(8));
        }
        assert_eq!(RowFmt::trellis(6).row_bytes(2), 5);
    }

    #[test]
    fn trellis_decode_matches_the_spec() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for k in 1..=8u32 {
            let fmt = RowFmt::trellis(k);
            let RowFmt::Trellis { cb, .. } = &fmt else { unreachable!() };
            for dim in [128usize, 2, 9, 64] {
                for n in 0..100 {
                    let mut rec = random_record(&mut rng, k, dim);
                    if n == 0 {
                        // all-ones symbols and initial state
                        rec[2..].iter_mut().for_each(|b| *b = 0xFF);
                        let pad = (rec.len() - 4) * 8 - (dim - 1) * k as usize;
                        *rec.last_mut().unwrap() &= 0xFFu8 << pad;
                    }
                    assert_eq!(rec.len(), fmt.row_bytes(dim));
                    let want = decode_ref(k, &cb[..], &rec, dim);
                    let mut got = vec![0f32; dim];
                    fmt.decode(&rec, &mut got);
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "k {k} dim {dim}"
                    );
                    let mut got16 = vec![0u16; dim];
                    fmt.decode(&rec, &mut got16);
                    assert_eq!(got16, want.iter().map(|&v| npy::f32_to_f16(v)).collect::<Vec<_>>());
                }
            }
        }
    }

    /// Records of the converter (its Coder + pack on N(0, 0.25^2) rows) and its decode of them: values at a few
    /// positions and the FNV-1a hash of all 128 float32 values (little endian).
    #[test]
    fn trellis_matches_the_converter() {
        let cases = [
            (6, "ec345cf358a944551c0664698a7da7dd201c277ebc0b4ba64d444c6cb7744c0bfabf607db37375e199e6e51158f6a866bd47771d325c8a9abeb7dd60d3d6beb04b7b6cd81ee8b5d55327f1c7aade3671f026243f7a27eba30ede93f5bda46f87ed1aaa80",
             [0x3f02f7d0u32, 0xbf22bac0, 0x3ddc8fc0, 0x3e437da0, 0x3d30b9e0], 0x4065_5951_d9b1_4a4eu64),
            (5, "5e34cb552dfca0fa5bdf163b12a4d5f999d78c81b45d680ebff14e813aa69dadfa7b1527fb6ac805dc761dfb64ecb983112a49c54858e1681f8b86a748c99e0216e49fa5ecc4e7eb67edc9bd82e263eb4bc99a20",
             [0x3ee0c610, 0x3e425700, 0x3eb55ff0, 0x3e833868, 0x3d0da920], 0x63f7_747b_82a2_9544),
        ];
        for (k, rec, want, hash) in cases {
            let fmt = RowFmt::trellis(k);
            let rec = hex(rec);
            assert_eq!(rec.len(), fmt.row_bytes(128));
            let mut out = [0f32; 128];
            fmt.decode(&rec, &mut out);
            assert_eq!([0, 1, 2, 63, 127].map(|i| out[i].to_bits()), want, "k = {k}");
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            out.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
            assert_eq!(h, hash, "k = {k}");
        }
    }

    /// A trellis store in `d`/ngram-trellis: files of `rows` rows each (k = 6, dim 128), resident rows `res`; returns
    /// the records of the whole table.
    fn write_trellis(d: &Path, rows: &[usize], res: &[i32], seed: u64) -> Vec<Vec<u8>> {
        let td = d.join("ngram-trellis");
        std::fs::create_dir_all(&td).unwrap();
        let mut rng = Rng(seed);
        let n: usize = rows.iter().sum();
        let recs: Vec<Vec<u8>> = (0..n).map(|_| random_record(&mut rng, 6, 128)).collect();
        let mut r0 = 0;
        let mut files = vec![];
        for (i, &r) in rows.iter().enumerate() {
            let name = format!("ngram-t6-{i:02}.bin");
            std::fs::write(td.join(&name), recs[r0..r0 + r].concat()).unwrap();
            files.push(format!("{{\"name\": \"{name}\", \"rows\": {r}}}"));
            r0 += r;
        }
        let fj = format!(
            "{{\n \"format\": \"micrinf-ngram-trellis-v1\",\n \"codebook\": \"mul1\",\n \"k\": 6,\n \"dim\": 128,\n \
             \"record_bytes\": 100,\n \"rows\": {n},\n \"files\": [{}],\n \"coding\": {{\"alpha0\": 1.15, \
             \"retry_alphas\": [1.0, 1.3], \"retried_rows\": 3}},\n \"error\": {{\"mean_row_rel\": 2.6e-4, \
             \"x\": -1.5E-3}}\n}}",
            files.join(", ")
        );
        std::fs::write(td.join("format.json"), fj).unwrap();
        std::fs::write(d.join("cpp-meta.txt"), META).unwrap();
        if !res.is_empty() {
            write_npy_i4(&td.join("resident-ids.npy"), res);
            std::fs::write(
                td.join("resident.bin"),
                res.iter().map(|&r| recs[r as usize].clone()).collect::<Vec<_>>().concat(),
            )
            .unwrap();
        }
        recs
    }

    fn edit(path: &Path, from: &str, to: &str) {
        let s = std::fs::read_to_string(path).unwrap();
        assert!(s.contains(from), "{from}");
        std::fs::write(path, s.replacen(from, to, 1)).unwrap();
    }

    #[test]
    fn trellis_format_json_checks() {
        let d = tmp("tfmt");
        write_trellis(&d, &[100, 80], &[], 1);
        let cfg = Config::load(&d.join("cpp-meta.txt")).unwrap();
        let fj = d.join("ngram-trellis/format.json");
        let good = std::fs::read_to_string(&fj).unwrap();
        let st = Store::locate(&cfg, &d).unwrap();
        assert_eq!((st.dim, st.fmt.row_bytes(128), st.fmt.describe()), (128, 100, "trellis 6-bit".to_string()));
        assert_eq!(st.shards, vec![("ngram-t6-00.bin".into(), 0, 100), ("ngram-t6-01.bin".into(), 0, 80)]);
        assert_eq!(st.tiers, d.join("ngram-trellis"));
        let cases: &[(&str, &str, &str)] = &[
            ("micrinf-ngram-trellis-v1", "micrinf-ngram-trellis-v2", "format"),
            ("\"mul1\"", "\"mul2\"", "codebook"),
            ("\"k\": 6", "\"k\": 9", "k = 9"),
            ("\"k\": 6", "\"k\": 5", "record_bytes"),
            ("\"k\": 6", "\"kk\": 6", "k: missing"),
            ("\"record_bytes\": 100", "\"record_bytes\": 99", "record_bytes 99"),
            ("\"dim\": 128", "\"dim\": 64", "dim 64"),
            ("\"rows\": 180", "\"rows\": 181", "the sum of the files' rows"),
            ("\"rows\": 100}", "\"rows\": 101}", "ngram-t6-00.bin: 10000 bytes"),
            ("ngram-t6-01.bin", "ngram-t6-09.bin", "ngram-t6-09.bin"),
            ("ngram-t6-01.bin", "../x.bin", "bad name"),
            ("\"files\": [", "\"files\": 3, \"x\": [", "files"),
            ("\"format\"", "\"formatt\"", "format"),
        ];
        for &(from, to, msg) in cases {
            std::fs::write(&fj, &good).unwrap();
            edit(&fj, from, to);
            let e = Store::locate(&cfg, &d).err().unwrap_or_else(|| panic!("{to}: accepted")).0;
            assert!(e.contains(msg), "{to}: {e}");
        }
        std::fs::write(&fj, "{\"format\": ").unwrap();
        assert!(Store::locate(&cfg, &d).is_err());
        // too few rows for the model's n-gram heads (168)
        let _ = std::fs::remove_dir_all(&d);
        write_trellis(&d, &[100, 60], &[], 1);
        let e = Store::locate(&cfg, &d).err().unwrap().0;
        assert!(e.contains("160 rows, the model's n-gram heads need 168"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Opens the table of the model directory `d` as the engine does (Store::locate, NGram::new, the plan run).
    fn open(d: &Path) -> NGram {
        let cfg = Config::load(&d.join("cpp-meta.txt")).unwrap();
        let mut plan = Plan::new();
        let ng = NGram::new(&cfg, Store::locate(&cfg, d).unwrap(), &mut plan).unwrap();
        plan.run().unwrap();
        ng
    }

    fn tokens(rng: &mut Rng, n: usize) -> Vec<u32> {
        (0..n).map(|i| if i % 97 == 5 { 7 } else { (rng.next() % 1000) as u32 }).collect()
    }

    /// Lookups of `toks` (fp16 from ctx0, then float32 through embed_batch), checked against `want(row) -> values`;
    /// returns (resident rows, other rows) looked up.
    fn check_lookups(ng: &mut NGram, toks: &[u32], want: impl Fn(i64) -> Vec<f32>) -> (usize, usize) {
        let ctx0 = ng.ctx0();
        let w = ng.width();
        let l16 = ng.lookup_f16(&ctx0, toks).unwrap();
        let (mut hit, mut miss) = (0, 0);
        let full: Vec<i64> = ctx0.iter().copied().chain(toks.iter().map(|&t| t as i64)).collect();
        let mut exp = vec![0f32; toks.len() * w];
        for i in 0..toks.len() {
            ng.rows_of(&full[i..i + 2], full[i + 2], |head, r| {
                exp[i * w + head * 128..i * w + head * 128 + 128].copy_from_slice(&want(r));
                if ng.index.get(r as usize).is_some() {
                    hit += 1
                } else {
                    miss += 1
                }
            });
        }
        assert_eq!(l16.out, exp.iter().map(|&v| npy::f32_to_f16(v)).collect::<Vec<_>>());
        assert_eq!(l16.ctx, full[full.len() - 2..]);
        let e32 = ng.embed_batch(toks).unwrap();
        assert_eq!(
            e32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(ng.ctx, l16.ctx);
        (hit, miss)
    }

    /// A table of `k` bits per value (fmt2 spec 8.2 Part C: ngram-c8b/ block shards of `rows` random records, format.json; with `res`
    /// the resident tier: resident.bin, resident-ids.npy, resident-rank.npy = the reverse order) in `d`; returns the
    /// records (132 or 68 bytes each) and the signs.
    fn write_c8(d: &Path, k: usize, rows: &[usize], res: &[i32], seed: u64) -> (Vec<Vec<u8>>, [i8; 128]) {
        let (rb, rpb, consts) = match k {
            8 => (132, 31, "293839371, 3955853116, 2684329983, 545596238"),
            _ => (68, 60, "936265119, 888060807, 2415894527, 820322888"),
        };
        let (cd, td) = (d.join("ngram-c8b"), d.join("ngram-c8b-tiers"));
        std::fs::create_dir_all(&cd).unwrap();
        std::fs::create_dir_all(&td).unwrap();
        let mut rng = Rng(seed);
        let n: usize = rows.iter().sum();
        let recs: Vec<Vec<u8>> = (0..n)
            .map(|_| {
                let mut r: Vec<u8> = (0..16 * k).map(|_| rng.next() as u8).collect();
                r.extend(npy::f32_to_f16(1e-3 + (rng.next() % 1000) as f32 * 1e-5).to_le_bytes());
                r.extend([0, 0]);
                r
            })
            .collect();
        let signs: [i8; 128] = std::array::from_fn(|_| if rng.next().is_multiple_of(2) { 1 } else { -1 });
        let (mut r0, mut sh) = (0, vec![]);
        for (i, &r) in rows.iter().enumerate() {
            let name = format!("ngram-c8b-{i:03}.bin");
            let mut f = vec![b' '; 4096];
            for (i, rec) in recs[r0..r0 + r].iter().enumerate() {
                if i % rpb == 0 {
                    f.resize(4096 + (i / rpb + 1) * 4096, 0);
                }
                let o = 4096 + (i / rpb) * 4096 + (i % rpb) * rb;
                f[o..o + rb].copy_from_slice(rec);
            }
            std::fs::write(cd.join(&name), f).unwrap();
            sh.push(format!("{{\"file\": \"{name}\", \"first_id\": {r0}, \"rows\": {r}}}"));
            r0 += r;
        }
        let sg: Vec<String> = signs.iter().map(|v| v.to_string()).collect();
        let fj = format!(
            "{{\"rows_total\": {n}, \"cols\": 128, \"rate_bits\": {}, \"tail_biting\": true, \"consts\": \
             [{consts}], \"signs\": [{}], \"record_bytes\": {rb}, \
             \"format\": \"fmt2-ngram-c8-block-v1\", \"records_per_block\": {rpb}, \"block_bytes\": 4096, \
             \"data_offset\": 4096, \"shards\": [{}]}}",
            128 * k,
            sg.join(", "),
            sh.join(", ")
        );
        std::fs::write(cd.join("format.json"), fj).unwrap();
        std::fs::write(d.join("cpp-meta.txt"), META).unwrap();
        if !res.is_empty() {
            write_npy_i4(&td.join("resident-ids.npy"), res);
            let rank: Vec<i32> = (0..res.len() as i32).rev().collect();
            write_npy_i4(&td.join("resident-rank.npy"), &rank);
            std::fs::write(
                td.join("resident.bin"),
                res.iter().map(|&r| recs[r as usize].clone()).collect::<Vec<_>>().concat(),
            )
            .unwrap();
        }
        (recs, signs)
    }

    /// The spec's lookup of a C8 record: states (codec), values * scale, unnormalized Hadamard (f64 matrix), signs.
    fn c8_row_ref(rec: &[u8], signs: &[i8; 128]) -> Vec<f64> {
        let n = rec.len() - 4;
        let codec = tail_codec(n / 16);
        let words: Vec<u32> = rec[..n].chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let v: Vec<f64> = codec.states(&words).iter().map(|&s| npy::f16_to_f32(codec.value(s)) as f64).collect();
        let sc = npy::f16_to_f32(u16::from_le_bytes([rec[n], rec[n + 1]])) as f64;
        (0..128usize)
            .map(|i| {
                let h: f64 = (0..128usize).map(|j| if (i & j).count_ones() % 2 == 0 { v[j] } else { -v[j] }).sum();
                signs[i] as f64 * h * sc
            })
            .collect()
    }

    #[test]
    fn c8_decode_matches_the_spec() {
        for (k, rb) in [(8, 132), (4, 68)] {
            decode_matches_the_spec(k, rb);
        }
    }

    fn decode_matches_the_spec(k: usize, rb: usize) {
        let d = tmp(&format!("c8dec{k}"));
        let (recs, signs) = write_c8(&d, k, &[70], &[], 3);
        let fmt = RowFmt::tail(k, &signs);
        assert_eq!(fmt.row_bytes(128), rb);
        let codec = tail_codec(k);
        for (r, rec) in recs.iter().enumerate() {
            let mut out = vec![0f32; 128];
            fmt.decode(rec, &mut out);
            let want = c8_row_ref(rec, &signs);
            let n2: f64 = want.iter().map(|v| v * v).sum();
            let e2: f64 = out.iter().zip(&want).map(|(&a, b)| (a as f64 - b).powi(2)).sum();
            assert!(e2 <= 1e-12 * n2, "row {r}: rel err {}", (e2 / n2).sqrt());
            // fp16 lookups: bit-identical with the embedding row path of the dense C8 tensors
            let ws: Vec<u32> = rec[..rb - 4].chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let vals: Vec<u16> = codec.states(&ws).iter().map(|&s| codec.value(s)).collect();
            let mut e = vec![0u16; 128];
            crate::c8::embed_row(
                &vals,
                npy::f16_to_f32(u16::from_le_bytes([rec[rb - 4], rec[rb - 3]])),
                &signs,
                &mut e,
            );
            let mut h = vec![0u16; 128];
            fmt.decode(rec, &mut h);
            assert_eq!(h, e, "row {r}");
        }
    }

    #[test]
    fn c8_store_lookups() {
        store_lookups(8, 132, "C8 trellis");
        store_lookups(4, 68, "4-bit tail-biting trellis");
    }

    fn store_lookups(bits: usize, rb: usize, name: &str) {
        let d = tmp(&format!("c8store{bits}"));
        let res: Vec<i32> = (0..300).filter(|r| r % 3 == 1 || r % 7 == 0).collect();
        let (recs, signs) = write_c8(&d, bits, &[130, 170], &res, 9);
        let fmt = RowFmt::tail(bits, &signs);
        let want = |r: i64| {
            let mut o = vec![0f32; 128];
            fmt.decode(&recs[r as usize], &mut o);
            o
        };
        let ng = open(&d);
        assert_eq!((ng.row_bytes(), ng.width(), ng.format()), (rb, 512, name.to_string()));
        assert_eq!(ng.res.len(), res.len() * rb);
        let mut rng = Rng(5);
        let toks = tokens(&mut rng, 700);
        let (hit, miss) = check_lookups(&mut open(&d), &toks, want);
        assert!(hit > 100 && miss > 100, "hit {hit} miss {miss}");
        // a smaller budget: the best-ranked rows (rank = reverse order: the last `k` resident ids)
        let k = 40;
        let mut plan = Plan::new();
        let (ids, rows) = c8_resident(&d.join("ngram-c8b-tiers"), rb, k, &mut plan).unwrap();
        assert_eq!(ids, res[res.len() - k..]);
        assert_eq!(rows, ids.iter().map(|&r| recs[r as usize].clone()).collect::<Vec<_>>().concat());
        // without the tier: every row from the shards, same values
        std::fs::remove_file(d.join("ngram-c8b-tiers/resident-ids.npy")).unwrap();
        let (hit, _) = check_lookups(&mut open(&d), &toks, want);
        assert_eq!(hit, 0);
        // a shard of the wrong size is refused
        let p = d.join("ngram-c8b/ngram-c8b-001.bin");
        let mut b = std::fs::read(&p).unwrap();
        b.truncate(b.len() - 4096);
        std::fs::write(&p, b).unwrap();
        let cfg = Config::load(&d.join("cpp-meta.txt")).unwrap();
        assert!(Store::locate(&cfg, &d).is_err());
    }

    #[test]
    fn trellis_store_lookups() {
        let d = tmp("tstore");
        let res: Vec<i32> = (0..300).filter(|r| r % 3 == 1 || r % 7 == 0).collect();
        let recs = write_trellis(&d, &[130, 170], &res, 7);
        let mut ng = open(&d);
        assert_eq!((ng.row_bytes(), ng.width(), ng.format()), (100, 512, "trellis 6-bit".to_string()));
        assert_eq!(ng.res.len(), res.len() * 100);
        let RowFmt::Trellis { cb, .. } = &ng.fmt else { panic!("not the trellis store") };
        let cb = cb.clone();
        let want = |r: i64| decode_ref(6, &cb[..], &recs[r as usize], 128);
        let mut rng = Rng(42);
        // 600 tokens: planning on 2 threads; 1 token: the decode step
        for n in [600, 1, 5] {
            let (hit, miss) = check_lookups(&mut ng, &tokens(&mut rng, n), want);
            assert!(n < 600 || (hit > 1000 && miss > 1000), "{hit} resident, {miss} read");
        }
        // rows read from the shards kept in the row cache: the same values (twice: filled, then hit)
        ng.set_row_cache(1000);
        let toks = tokens(&mut rng, 300);
        for _ in 0..2 {
            ng.ctx.clear();
            check_lookups(&mut ng, &toks, want);
        }
        assert!(!ng.rcache.as_ref().unwrap().map.read().unwrap().is_empty());
        // without resident rows: every row from the shards
        let _ = std::fs::remove_dir_all(&d);
        let recs = write_trellis(&d, &[130, 170], &[], 8);
        let mut ng = open(&d);
        let (hit, _) =
            check_lookups(&mut ng, &tokens(&mut rng, 300), |r| decode_ref(6, &cb[..], &recs[r as usize], 128));
        assert_eq!(hit, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Inputs read ahead on their own thread (engine/reads.rs): the rows of the direct lookups, whenever they are asked
    /// for; a dropped reading stops; a failed one reports its error to the caller.
    #[test]
    fn read_ahead_inputs() {
        use super::super::{reads::*, verify::EmbTable, H};
        let d = tmp("ahead");
        write_c8(&d, 8, &[70, 98], &[3, 50, 120], 12);
        let mut emb = format!(
            r#"{{"model.embed_tokens.weight":{{"dtype":"F16","shape":[1000,{H}],"data_offsets":[0,{}]}}}}"#,
            2000 * H
        )
        .into_bytes();
        emb.splice(0..0, (emb.len() as u64).to_le_bytes());
        emb.extend((0..1000 * H).flat_map(|i| ((i / H * 7 + i % H) as u16).to_le_bytes()));
        std::fs::write(d.join("e.safetensors"), emb).unwrap();
        let st = crate::safetensors::SafeTensors::open(&d.join("e.safetensors")).unwrap();
        let ng = open(&d);
        let src = Source { emb: Arc::new(EmbTable::of(&st).unwrap()), ngram: Some(ng.table()) };
        let mut rng = Rng(77);
        let toks = tokens(&mut rng, 700);
        let ctx = [11i64, 12];
        let want = ng.lookup_f16(&ctx, &toks).unwrap().out;
        let r = Reading::start(src.clone(), &toks, &ctx).unwrap();
        assert!(r.serves(&toks, &ctx) && r.serves(&toks[..512], &ctx));
        assert!(
            !r.serves(&toks, &[11, 13]) && !r.serves(&toks[1..], &ctx) && !r.serves(&[&toks[..], &[1]].concat(), &ctx)
        );
        let e = r.embeddings().unwrap();
        assert_eq!(e.len(), 700 * H);
        for (row, &t) in e.chunks(H).zip(&toks) {
            assert!(row.iter().enumerate().all(|(j, &v)| v == (t as usize * 7 + j) as u16));
        }
        assert_eq!(r.ngram().unwrap().unwrap(), want);
        // the n-gram rows first, or nothing at all
        let r = Reading::start(src.clone(), &toks, &ctx).unwrap();
        assert_eq!(r.ngram().unwrap().unwrap(), want);
        for _ in 0..20 {
            drop(Reading::start(src.clone(), &toks, &ctx).unwrap());
        }
        // no n-gram layers
        let r = Reading::start(Source { ngram: None, ..src.clone() }, &toks[..9], &ctx).unwrap();
        assert_eq!(r.embeddings().unwrap(), e[..9 * H]);
        assert!(r.ngram().unwrap().is_none());
        // a token outside the table; the other rows still arrive
        let r = Reading::start(src, &[5, 1000], &ctx).unwrap();
        assert!(r.embeddings().is_err());
        assert!(r.ngram().is_ok());
        // shards that lost their rows
        for f in std::fs::read_dir(d.join("ngram-c8b")).unwrap() {
            let p = f.unwrap().path();
            if p.extension().is_some_and(|e| e == "bin") {
                std::fs::OpenOptions::new().write(true).open(p).unwrap().set_len(4096).unwrap();
            }
        }
        let src = Source { emb: Arc::new(EmbTable::of(&st).unwrap()), ngram: Some(ng.table()) };
        let r = Reading::start(src, &toks, &ctx).unwrap();
        assert!(r.embeddings().is_ok());
        assert!(r.ngram().is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The FP8 table: values and context identical to the engine before the trellis store (hash of its output on the
    /// same table), and to the E4M3 definition.
    #[test]
    fn fp8_lookups_unchanged() {
        let d = tmp("fp8");
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let rows: Vec<Vec<u8>> = (0..200).map(|_| (0..128).map(|_| rng.next() as u8).collect()).collect();
        std::fs::create_dir_all(d.join("ngram-fp8")).unwrap();
        std::fs::create_dir_all(d.join("ngram-tiers")).unwrap();
        let mut a = vec![0xEEu8; 16];
        for r in rows[0..60].iter().chain(&rows[140..200]) {
            a.extend_from_slice(r);
        }
        std::fs::write(d.join("ngram-fp8/a.safetensors"), a).unwrap();
        std::fs::write(d.join("ngram-fp8/b.safetensors"), rows[60..140].concat()).unwrap();
        let meta = format!(
            "{META}ngram_scale 0.005126953125\nngram_shard 2 a.safetensors {} 60 128\n\
             ngram_shard 0 a.safetensors 16 60 128\nngram_shard 1 b.safetensors 0 80 128\n",
            16 + 60 * 128
        );
        std::fs::write(d.join("cpp-meta.txt"), meta).unwrap();
        let ids: Vec<i32> = (0..200).filter(|r| r % 3 == 0).collect();
        write_npy_i4(&d.join("ngram-tiers/resident-ids.npy"), &ids);
        std::fs::write(
            d.join("ngram-tiers/resident.bin"),
            ids.iter().flat_map(|&r| rows[r as usize].clone()).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut ng = open(&d);
        assert_eq!((ng.row_bytes(), ng.format()), (128, "FP8".to_string()));
        let toks = tokens(&mut rng, 600);
        let ctx = ng.ctx0();
        let l16 = ng.lookup_f16(&ctx, &toks).unwrap();
        let e32 = ng.embed_batch(&toks).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        l16.out.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
        e32.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
        ng.ctx.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
        assert_eq!(h, 0x1a41_8488_03c1_ef71, "FP8 lookups differ from the engine before the trellis store");
        // E4M3 by definition
        let e4m3 = |b: u8| -> f32 {
            let (s, e, m) = (if b & 0x80 != 0 { -1.0 } else { 1.0 }, (b >> 3) & 15, (b & 7) as f64);
            let v = match (e, m as u8) {
                (15, 7) => f64::NAN,
                (0, _) => s * m / 8.0 / 64.0,
                _ => s * (1.0 + m / 8.0) * 2f64.powi(e as i32 - 7),
            };
            v as f32 * (21.0 / 4096.0) // ngram_scale 0.005126953125
        };
        ng.ctx.clear();
        check_lookups(&mut ng, &toks[..100], |r| rows[r as usize].iter().map(|&b| e4m3(b)).collect());
        let _ = std::fs::remove_dir_all(&d);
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
