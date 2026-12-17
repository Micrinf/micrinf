// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Expert store (`d4p-rows4/` or any store of the same format: store.json + index.npy + experts.bin). Record formats:
//! 0 FP16, the fmt2 records 64..127: tail-biting trellis segments with a rate per part, 64 + 8 c_gu + c_dn, rate code
//! c = 1.5 / 2 / 2.5 / 3 / 3.5 / 4 / 5 / 6 bits per weight (mul1 codebook), and the extended fmt2 records 256..511.
//! Each layer's records are copied into one device buffer with a per-expert table (record address, format) that the
//! routed-expert kernels index with the router's choice (Resident strategy).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::device::cuda::{Cuda, DevBuf, HostBuf};
use crate::util::{Error, Result};
use micrinf_engine_common::format::trellis::Inst3Consts;
use micrinf_engine_common::model::{EXPERTS, H, INTER};

pub use micrinf_engine_common::format::trellis::IndexEntry;

pub fn read_index(path: &Path) -> Result<Vec<IndexEntry>> {
    let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    micrinf_engine_common::format::trellis::parse_index(&bytes)
}

/// Offload slot classes (per-class arrays, `kFORMATS` in trellis.cuh): record format 0 is class 0, the fmt2 records
/// are grouped by record size into classes 7.. (a slot holds any record of its size).
pub const NFMT: usize = 32;
/// first slot class of the fmt2 records (class 0 is format 0, FP16)
pub const FMT2_CLASS0: usize = 7;
/// Record format ids: 0, 64..127 (fmt2) and 256..511 (extended fmt2, spec 8.2).
pub const NCODES: usize = 512;
/// Extended fmt2 records (spec 8.2): 256 + 16 c_gu + c_dn, rate codes 0..11, every part 3INST up to the store's highest
/// 3INST code (mul1 above).
pub const EXT_FIRST: i32 = 256;
/// Records at or above this id (the extended ones, 256..511) read their parts of rate code <= the store's highest
/// 3INST code with the 3INST codebook (mul1 above); the kernels' part formats of 3INST parts start at this value.
pub const INST_FIRST: i32 = 192;
/// Highest 3INST rate code without a store table (store.json inst3).
pub const INST_MAX_CODE: usize = 4;
/// fmt2 bits per 128-weight segment of rate code c (codes 8 / 9: 7 / 8 bits; codes 10 / 11: 1.0 / 1.25 bits, the lowest
/// rates with the highest numbers; extended records only).
pub const TB_BITS: [usize; 12] = [192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 128, 160];

/// fmt2 rate codes (gate_up, down) of a record format (64..127, 256..511 with codes <= 11), None otherwise.
pub fn tb_codes(format: i32) -> Option<(usize, usize)> {
    if (64..128).contains(&format) {
        return Some((((format >> 3) & 7) as usize, (format & 7) as usize));
    }
    let (g, d) = (((format >> 4) & 15) as usize, (format & 15) as usize);
    ((256..512).contains(&format) && g < TB_BITS.len() && d < TB_BITS.len()).then_some((g, d))
}

/// QTIP's 3INST constants (MULT, ADD, MASK, XOR).
pub const INST3_QTIP: [u32; 4] = Inst3Consts::QTIP.as_array();

/// A store's 3INST table (store.json "inst3": {"max_rate_code": n, "consts": {"<rate code>": [MULT, ADD, MASK, XOR]}}):
/// the parts of rate code <= max_code of records 256..511 read 3INST with their code's constants; codes absent from
/// "consts" use QTIP's. Without the table: QTIP's constants at codes 0..INST_MAX_CODE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst3 {
    /// the highest rate code read with 3INST; -1 (mul1 store): every part is mul1
    pub max_code: i32,
    pub consts: [[u32; 4]; 12],
}

impl Inst3 {
    pub const QTIP: Inst3 = Inst3 { max_code: INST_MAX_CODE as i32, consts: [INST3_QTIP; 12] };

    /// The table of `store.json` (`Inst3::QTIP` without an "inst3" entry).
    pub fn of_json(j: &serde_json::Value) -> Result<Inst3> {
        let Some(t) = j.get("inst3") else { return Ok(Inst3::QTIP) };
        let num = |v: &serde_json::Value| -> Option<u64> {
            v.as_u64().or_else(|| {
                let s = v.as_str()?;
                match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                    Some(h) => u64::from_str_radix(h, 16).ok(),
                    None => s.parse().ok(),
                }
            })
        };
        let bad = |m: &str| Error(format!("store.json inst3: {m}"));
        let max_code = match t.get("max_rate_code") {
            Some(v) => {
                v.as_i64().filter(|&m| (-1..=11).contains(&m)).ok_or_else(|| bad("max_rate_code must be -1..11"))?
                    as i32
            }
            None => INST_MAX_CODE as i32,
        };
        let mut consts = [INST3_QTIP; 12];
        if let Some(c) = t.get("consts") {
            let c = c.as_object().ok_or_else(|| bad("consts must map rate codes to [MULT, ADD, MASK, XOR]"))?;
            for (k, v) in c {
                let code: usize =
                    k.parse().ok().filter(|&c: &usize| c < 12).ok_or_else(|| bad("rate code must be 0..11"))?;
                let a = v.as_array().filter(|a| a.len() == 4).ok_or_else(|| bad("constants must be 4 numbers"))?;
                for (i, x) in a.iter().enumerate() {
                    consts[code][i] =
                        num(x).filter(|&x| x <= u32::MAX as u64).ok_or_else(|| bad("constants must be uint32"))? as u32;
                }
            }
        }
        Ok(Inst3 { max_code, consts })
    }

    /// The table of the store in `dir`.
    pub fn of_store(dir: &Path) -> Result<Inst3> {
        let js = std::fs::read_to_string(dir.join("store.json"))
            .map_err(|e| Error(format!("{}/store.json: {e}", dir.display())))?;
        let j: serde_json::Value =
            serde_json::from_str(&js).map_err(|e| Error(format!("{}/store.json: {e}", dir.display())))?;
        Inst3::of_json(&j)
    }
}

/// One 3INST table for two stores (the kernels hold one): every part of a record 256..511 of either store must decode
/// as under its own table (3INST with its code's constants, or mul1 above its highest 3INST code). None when no
/// table satisfies both.
pub fn merge_inst3(a: &Inst3, fa: &[i32], b: &Inst3, fb: &[i32]) -> Option<Inst3> {
    let mut need: [Option<[u32; 4]>; 12] = [None; 12];
    let (mut lo, mut hi) = (-1i32, 11i32); // merged max_code in [lo, hi]
    let mut any = false;
    for (t, fs) in [(a, fa), (b, fb)] {
        for &f in fs {
            let Some((g, d)) = tb_codes(f) else { continue };
            if f < INST_FIRST {
                continue;
            }
            for c in [g, d] {
                if c as i32 <= t.max_code {
                    any = true;
                    lo = lo.max(c as i32);
                    match need[c] {
                        Some(k) if k != t.consts[c] => return None,
                        _ => need[c] = Some(t.consts[c]),
                    }
                } else {
                    hi = hi.min(c as i32 - 1);
                }
            }
        }
    }
    if lo > hi {
        return None;
    }
    // the stores' own highest code where the records allow it
    let max_code = a.max_code.max(b.max_code).min(hi).max(if any { lo } else { -1 });
    let mut m = Inst3 { max_code, consts: a.consts };
    for (c, k) in need.iter().enumerate() {
        if let Some(k) = k {
            m.consts[c] = *k;
        }
    }
    Some(m)
}

static INST3: std::sync::RwLock<Inst3> = std::sync::RwLock::new(Inst3::QTIP);

/// The process's 3INST table (one expert store per engine): the host decisions (part_inst) and the CPU experts follow
/// it; the engine uploads the same table to the kernels (c_inst3).
pub fn inst3() -> Inst3 {
    *INST3.read().unwrap()
}
pub fn set_inst3(t: Inst3) {
    *INST3.write().unwrap() = t;
    crate::offload::cpu_experts::set_inst3(&t);
}

/// 3INST codebook value (raw) of a 16-bit state with constants k = (MULT, ADD, MASK, XOR), as the kernels compute it:
/// m = ((s * MULT + ADD) & MASK) ^ XOR, the FP16 sum (one rounding) of m's two FP16 halves.
pub fn cb_3inst_with(s: u32, k: [u32; 4]) -> f32 {
    use crate::util::{f16_to_f32, f32_to_f16};
    let m = (s.wrapping_mul(k[0]).wrapping_add(k[1]) & k[2]) ^ k[3];
    // two FP16 values: their f32 sum is exact, then one rounding to FP16
    f16_to_f32(f32_to_f16(f16_to_f32(m as u16) + f16_to_f32((m >> 16) as u16)))
}
/// 3INST value with QTIP's constants.
pub fn cb_3inst(s: u32) -> f32 {
    cb_3inst_with(s, INST3_QTIP)
}

/// Whether one part of an fmt2 record uses the 3INST codebook (records 256..511 at rate codes <= the table's highest).
pub fn part_inst(format: i32, down: bool) -> bool {
    match tb_codes(format) {
        Some((g, d)) => format >= INST_FIRST && ((if down { d } else { g }) as i32) <= inst3().max_code,
        None => false,
    }
}

/// Whether a record format is trellis-coded (fmt2).
pub fn is_trellis(format: i32) -> bool {
    tb_codes(format).is_some()
}

/// The `bits` argument of the CPU trellis GEMV for one part of a trellis record: the fmt2 part's bits per segment
/// (192..1024); None for the other formats.
pub fn part_bits(format: i32, down: bool) -> Option<usize> {
    tb_codes(format).map(|(g, d)| TB_BITS[if down { d } else { g }])
}

/// Bits per weight of one part of a trellis record (for the CPU cost model).
pub fn part_bpw(format: i32, down: bool) -> Option<f64> {
    tb_codes(format).map(|(g, d)| TB_BITS[if down { d } else { g }] as f64 / 128.0)
}

/// Byte offsets of one record (gate_up [2 INTER][H], down [H][INTER]): gate_up values, gate_up scales, down values,
/// down scales, end — the same layouts as `rec_layout` in experts.cuh. Trellis scales are f32 row scales followed by
/// the projection's int8 input signs.
pub fn record_layout(format: i32) -> Option<[usize; 5]> {
    if let Some((g, d)) = tb_codes(format) {
        // fmt2: n / 32 words per segment, no first state, no padding
        let gus = 2 * INTER * (H / 128) * TB_BITS[g] / 8;
        let dnv = gus + 2 * INTER * 4 + H;
        let dns = dnv + H * (INTER / 128) * TB_BITS[d] / 8;
        return Some([0, gus, dnv, dns, dns + H * 4 + INTER]);
    }
    (format == 0).then_some([0, 4194304, 4194304, 6291456, 6291456])
}

/// Bytes of one record and the byte offset of the gate_up input signs (trellis formats).
pub fn record_bytes(format: i32) -> Option<usize> {
    record_layout(format).map(|l| l[4])
}
pub fn trellis_sign_offset(format: i32) -> Option<u64> {
    if !is_trellis(format) {
        return None;
    }
    record_layout(format).map(|l| (l[1] + 2 * INTER * 4) as u64)
}

/// Log line of the record count per format (fmt2 records as "fmt2 <gate_up bpw>/<down bpw>", "fmt2 ext ..." for 256+).
pub fn format_counts(c: &[usize; NCODES]) -> String {
    let mut s = format!("expert records: fp16 {}", c[0]);
    for f in (64..128).chain(EXT_FIRST as usize..NCODES) {
        if c[f] > 0 {
            let Some((g, d)) = tb_codes(f as i32) else { continue };
            let cb = if f >= EXT_FIRST as usize { " ext" } else { "" };
            s += &format!(" fmt2{cb} {}/{} {}", TB_BITS[g] as f64 / 128.0, TB_BITS[d] as f64 / 128.0, c[f]);
        }
    }
    s
}

/// Slot classes of the records (Offload pools): format 0 is class 0; fmt2 records (formats 64..127 and 256+, some
/// 20 sizes) share classes 7.., neighbouring sizes in one class of the largest of them: a layer's pools are backed
/// in 2 MiB chunks, so each class costs ~1 MiB of rounding per layer, while a merged record wastes the size
/// difference in its slot. Dynamic programming over the sorted sizes minimizes
/// SLOT_SHARE * sum(count * (class bytes - record bytes)) + classes * CLASS_COST (records of the store counted per
/// size; SLOT_SHARE ~ the records that get a slot on a 10 GB GPU). Returns (class of each format, record bytes per
/// class, a format of the class with those bytes).
pub fn classes(formats: impl Iterator<Item = i32>) -> Result<([i32; NCODES], [usize; NFMT], [i32; NFMT])> {
    const SLOT_SHARE: f64 = 0.45;
    const CLASS_COST: f64 = 40.0 * (1 << 20) as f64;
    let mut count = [0usize; NCODES];
    for f in formats {
        if f >= 0 && (f as usize) < NCODES {
            count[f as usize] += 1;
        }
    }
    let mut cls = [-1i32; NCODES];
    let mut bytes = [0usize; NFMT];
    let mut fmt = [-1i32; NFMT];
    cls[0] = 0;
    bytes[0] = record_bytes(0).unwrap();
    fmt[0] = 0;
    let newer: Vec<usize> = (7..NCODES).filter(|&f| count[f] > 0 && record_bytes(f as i32).is_some()).collect();
    // distinct sizes with their record counts, ascending
    let mut sizes: Vec<(usize, usize)> = Vec::new();
    for &f in &newer {
        let b = record_bytes(f as i32).unwrap();
        match sizes.iter_mut().find(|s| s.0 == b) {
            Some(s) => s.1 += count[f],
            None => sizes.push((b, count[f])),
        }
    }
    sizes.sort_unstable();
    // group boundaries: group g holds sizes[start[g]..start[g + 1]]
    let n = sizes.len();
    let mut start: Vec<usize> = (0..=n).collect();
    if n > 1 {
        let mut best = vec![f64::INFINITY; n + 1];
        let mut from = vec![0usize; n + 1];
        best[0] = 0.0;
        for j in 1..=n {
            let top = sizes[j - 1].0 as f64;
            let mut pad = 0.0;
            for i in (1..=j).rev() {
                pad += sizes[i - 1].1 as f64 * (top - sizes[i - 1].0 as f64);
                let c = best[i - 1] + SLOT_SHARE * pad + CLASS_COST;
                if c < best[j] {
                    best[j] = c;
                    from[j] = i - 1;
                }
            }
        }
        start = vec![n];
        let mut j = n;
        while j > 0 {
            j = from[j];
            start.push(j);
        }
        start.reverse();
    }
    let groups = start.len() - 1;
    if 7 + groups > NFMT {
        return Err(Error(format!("expert store: {groups} fmt2 record classes (at most {})", NFMT - 7)));
    }
    for &f in &newer {
        let b = record_bytes(f as i32).unwrap();
        let i = sizes.iter().position(|s| s.0 == b).unwrap();
        let g = start.partition_point(|&s| s <= i) - 1;
        let c = 7 + g;
        cls[f] = c as i32;
        bytes[c] = sizes[start[g + 1] - 1].0;
        if b == bytes[c] && fmt[c] < 0 {
            fmt[c] = f as i32;
        }
    }
    Ok((cls, bytes, fmt))
}

/// The routed experts of one layer on the device.
pub struct LayerExperts {
    pub buf: DevBuf,
    /// u64 [EXPERTS] record addresses, then i32 [EXPERTS] formats
    pub table: DevBuf,
    /// int8 [H]: gate_up input signs of the layer's trellis records (all equal; zeros without trellis records)
    pub sign: DevBuf,
    pub counts: [usize; NCODES],
}

impl LayerExperts {
    pub fn rec_ptr(&self) -> u64 {
        self.table.ptr
    }
    pub fn fmt_ptr(&self) -> u64 {
        self.table.ptr + (EXPERTS * 8) as u64
    }
}

/// Store metadata check: `store.json` must be there.
pub fn check_store(dir: &Path) -> Result<()> {
    std::fs::read_to_string(dir.join("store.json")).map_err(|e| Error(format!("{}/store.json: {e}", dir.display())))?;
    Ok(())
}

/// Allocates the layer's device buffer, adds the record reads to `plan`, reads and checks the trellis signs now.
pub fn plan_layer(
    index: &[IndexEntry],
    file: &File,
    plan: &mut Plan,
    fidx: usize,
    layer: i32,
    experts: usize,
) -> Result<LayerExperts> {
    let mut recs: Vec<&IndexEntry> = index.iter().filter(|e| e.layer == layer).collect();
    recs.sort_by_key(|e| e.expert);
    if recs.len() != experts || recs.iter().enumerate().any(|(i, e)| e.expert != i as i32) {
        return Err(Error(format!("layer {layer}: expected records for experts 0..{experts}, found {}", recs.len())));
    }
    let mut total = 0usize;
    let mut offs = Vec::with_capacity(recs.len());
    let mut counts = [0usize; NCODES];
    for e in &recs {
        let n = record_bytes(e.format)
            .ok_or_else(|| Error(format!("L{} E{}: unknown record format {}", e.layer, e.expert, e.format)))?;
        if e.size as usize != n {
            return Err(Error(format!(
                "L{} E{}: record size {} != {n} (format {})",
                e.layer, e.expert, e.size, e.format
            )));
        }
        counts[e.format as usize] += 1;
        offs.push(total);
        total += n.div_ceil(256) * 256;
    }
    let buf = DevBuf::new(total)?;
    let mut ptrs = vec![0u64; experts];
    let mut fmts = vec![0i32; experts];
    let mut sign: Option<Vec<u8>> = None;
    for (i, e) in recs.iter().enumerate() {
        plan.add_dev(fidx, e.offset, buf.at(offs[i]), e.size as usize);
        ptrs[i] = buf.at(offs[i]);
        fmts[i] = e.format;
        if let Some(so) = trellis_sign_offset(e.format) {
            let mut s = vec![0u8; H];
            file.read_exact_at(&mut s, e.offset + so)?;
            match &sign {
                None => sign = Some(s),
                Some(f) if *f != s => {
                    return Err(Error(format!(
                        "L{layer} E{}: gate_up input signs differ from the layer's first trellis record",
                        e.expert
                    )))
                }
                _ => {}
            }
        }
    }
    let mut tb = Vec::with_capacity(experts * 12);
    for p in &ptrs {
        tb.extend_from_slice(&p.to_le_bytes());
    }
    for f in &fmts {
        tb.extend_from_slice(&f.to_le_bytes());
    }
    let table = DevBuf::from_slice(&tb)?;
    let sign = DevBuf::from_slice(&sign.unwrap_or_else(|| vec![0u8; H]))?;
    Ok(LayerExperts { buf, table, sign, counts })
}

// ---- Parallel weight loading: a plan of (file range -> host memory | device memory) pieces read by a pool of threads
// with `pread` (device pieces go through a per-thread page-locked staging buffer and cuMemcpyHtoD).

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
                                    crate::device::cuda::copy_h2d(d, b)?;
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

/// The kernels' 3INST table (trellis.cuh c_inst3, c_inst3_max).
pub fn upload_inst3(cuda: &Cuda, t: &Inst3) -> Result<()> {
    let flat: Vec<u8> = t.consts.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let (p, n) = cuda.global("c_inst3")?;
    if n != flat.len() {
        return Err(Error(format!("c_inst3: {n} bytes on the device, {} expected", flat.len())));
    }
    crate::device::cuda::copy_h2d(p, &flat)?;
    let (p, _) = cuda.global("c_inst3_max")?;
    crate::device::cuda::copy_h2d(p, &t.max_code.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_inst3_tables() {
        let c5 = [936_265_119u32, 888_060_807, 0x8FFF_9FFF, 0x30E5_2248];
        let mtp = Inst3 { max_code: 7, consts: [c5; 12] };
        // a mul1 main store (64..127) and a C5 head store: the head's table serves both
        let m = merge_inst3(&Inst3::QTIP, &[73, 82], &mtp, &[341, 273]).unwrap();
        assert_eq!((m.max_code, m.consts[5], m.consts[1]), (7, c5, c5));
        // record 341 (codes 5 / 5): mul1 under a max-4 table, 3INST under the head's: no single table
        assert!(merge_inst3(&Inst3::QTIP, &[341], &mtp, &[341]).is_none());
        // same table both sides: unchanged
        assert_eq!(merge_inst3(&mtp, &[341], &mtp, &[273]), Some(mtp));
    }

    #[test]
    fn inst3_table_of_store_json() {
        let j = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        assert_eq!(Inst3::of_json(&j(r#"{"format": 2}"#)).unwrap(), Inst3::QTIP);
        let c5 = [936_265_119u32, 888_060_807, 0x8FFF_9FFF, 0x30E5_2248];
        let t = Inst3::of_json(&j(
            r#"{"inst3": {"max_rate_code": 7, "consts": {"0": [936265119, 888060807, 2415894527, 820322888],
            "7": ["0x37CE459F", "888060807", "0x8FFF9FFF", "0x30E52248"]}}}"#,
        ))
        .unwrap();
        assert_eq!((t.max_code, t.consts[0], t.consts[7], t.consts[3]), (7, c5, c5, INST3_QTIP));
        assert!(Inst3::of_json(&j(r#"{"inst3": {"max_rate_code": 12}}"#)).is_err());
        assert!(Inst3::of_json(&j(r#"{"inst3": {"consts": {"0": [1, 2, 3]}}}"#)).is_err());
        assert!(Inst3::of_json(&j(r#"{"inst3": {"consts": {"12": [1, 2, 3, 4]}}}"#)).is_err());
    }

    #[test]
    fn rate_codes_10_and_11() {
        // N = 128 / 160 (1.0 / 1.25 bit): ids 256 + 16 c_gu + c_dn up to 443, record sizes of the reference encoder
        assert_eq!(tb_codes(426), Some((10, 10)));
        assert_eq!(tb_codes(443), Some((11, 11)));
        assert_eq!(tb_codes(427), Some((10, 11)));
        assert_eq!(tb_codes(444), None);
        assert_eq!(record_bytes(426), Some(408_064));
        assert_eq!(record_bytes(443), Some(506_368));
        assert_eq!(TB_BITS[10..], [128, 160]);
        let t = Inst3::of_json(
            &serde_json::json!({"inst3": {"max_rate_code": 11, "consts": {"10": [1, 2, 3, 4], "11": [5, 6, 7, 8]}}}),
        )
        .unwrap();
        assert_eq!((t.max_code, t.consts[10], t.consts[11]), (11, [1, 2, 3, 4], [5, 6, 7, 8]));
    }

    /// The next-layer prefetch copies a record in 16-byte words (kernels/offload.cuh off_pf_copy): every format's record
    /// is a multiple of 16 bytes.
    #[test]
    fn records_are_16_byte_multiples() {
        let mut n = 0;
        for f in 0..NCODES as i32 {
            if let Some(b) = record_bytes(f) {
                assert_eq!(b % 16, 0, "format {f}: {b} bytes");
                n += 1;
            }
        }
        assert!(n > 100);
    }

    /// The rate codes this engine reads are all of the common table.
    #[test]
    fn rate_bits_are_the_common_prefix() {
        assert_eq!(TB_BITS, micrinf_engine_common::format::trellis::RATE_BITS);
    }

    #[test]
    fn record_layouts() {
        assert_eq!(record_layout(0), Some([0, 4194304, 4194304, 6291456, 6291456]));
        // the removed formats (INT8, trellis 4 / 6 / 3 / 2 bits, INT4) and the 3INST ids 192..255 are unknown
        for f in [1, 2, 3, 4, 5, 6, 7, 128, 150, 192, 201, 255] {
            assert_eq!(record_bytes(f), None, "format {f}");
        }
        assert_eq!(trellis_sign_offset(0), None);
        // fmt2 (the format's example records)
        assert_eq!(record_bytes(73), Some(801_280));
        assert_eq!(record_bytes(91), Some(1_194_496));
        assert_eq!(record_bytes(109), Some(1_587_712));
        assert_eq!(record_bytes(127), Some(2_374_144));
        assert_eq!(record_bytes(64), Some(604_672));
        assert_eq!(trellis_sign_offset(73), Some(524_288 + 4096));
        assert_eq!(part_bits(67, false), Some(192));
        assert_eq!(part_bits(67, true), Some(384));
        // extended ids: the layout of the 64..127 record with the same codes, 3INST on parts of rate code <= 4 only
        assert_eq!(record_bytes(256 + 16 + 1), record_bytes(73));
        assert_eq!(record_bytes(256 + 16 * 7 + 6), record_bytes(126));
        assert_eq!(record_bytes(256 + 16 * 12), None);
        let (e45, e56) = (256 + 16 * 4 + 5, 256 + 16 * 5 + 6);
        assert!(part_inst(e45, false) && !part_inst(e45, true) && !part_inst(e56, false) && !part_inst(101, false));
        assert_eq!((cb_3inst(0), cb_3inst(0xFFFF)), (crate::util::f16_to_f32(0x3A25), crate::util::f16_to_f32(0xB110)));
        // a few records: one class of the largest size (75 and 81 have the same size); format 0 keeps its class
        let (cls, bytes, fmt) = classes([0, 73, 91, 75, 81, 73].into_iter()).unwrap();
        assert_eq!(record_bytes(75), record_bytes(81));
        assert_eq!((cls[0], cls[73], cls[75], cls[81], cls[91]), (0, 7, 7, 7, 7));
        assert_eq!((bytes[7], fmt[7]), (1_194_496, 91));
        // thousands of records 65 KB apart: classes of a few neighbouring sizes, each sized by its largest record
        // (with a format of that size)
        let many: Vec<i32> = (64..128).flat_map(|f| std::iter::repeat_n(f, 500)).collect();
        let (cls, bytes, fmt) = classes(many.iter().copied()).unwrap();
        let k: std::collections::BTreeSet<i32> = (64..128).map(|f| cls[f]).collect();
        let sizes: std::collections::BTreeSet<usize> = (64..128).map(|f| record_bytes(f).unwrap()).collect();
        assert!(k.len() > 1 && k.len() < sizes.len() && k.len() <= NFMT - 7, "{} classes", k.len());
        for f in 64..128 {
            let c = cls[f] as usize;
            assert!(bytes[c] >= record_bytes(f as i32).unwrap() && record_bytes(fmt[c]).unwrap() == bytes[c]);
        }
    }
}
