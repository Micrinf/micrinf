// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Trellis-coded non-expert tensors (fmt2 spec 8.2 v2, draft): a tensor `<base>` coded with tag `<tag>` is stored as
//! `<base>.<tag>_words` (U32: rows4 [rows / 4, n / 32, 4, cols / 128], the expert layout; rows1 [rows, cols / 128,
//! n / 32]), `<base>.<tag>_scales` (F32 [rows]) and `<base>.<tag>_signs` (I8 [cols]); the safetensors `__metadata__`
//! entry `fmt2_c8` (JSON) gives per `<base>.<tag>` the segment bits, the layout and the 3INST constants. The weights
//! are W[r] = signs ⊙ H(CB[states of row r] · scale_r), H the unnormalized Sylvester Hadamard matrix of order cols,
//! CB the 3INST codebook of the constants (fmt2_ref.decode_tensor). Evaluation builds decode them at load to FP16
//! (f32 decode and transform, one rounding) and run the FP16 kernels.
use std::collections::HashMap;

use crate::safetensors::SafeTensors;
use crate::util::{Error, Result};
use micrinf_engine_common::format::trellis::Inst3Consts;

/// The 3INST constants of the C8 tensors (MULT, ADD, MASK, XOR).
pub const C8: [u32; 4] = Inst3Consts::C8.as_array();
/// The constants of the lm_head stage-1 rows (C5, 384 or 512 bits per segment).
pub const C5: [u32; 4] = Inst3Consts::C5.as_array();

/// The embedding rows on the SSD (v3 "storage": "ssd"): row t's rows1 words at data offset + t row bytes of `file`,
/// its scale and the column signs in RAM; one pread and one decode per token (`row`).
pub struct SsdRows {
    file: std::fs::File,
    off: u64,
    rb: usize,
    scales: Vec<f32>,
    signs: Vec<i8>,
    cb: Vec<f32>,
    c: Coded,
}

impl SsdRows {
    /// The SSD rows of `<base>.<tag>` (its scales and signs from `st`, the file under `dir`).
    pub fn open(st: &SafeTensors, t: &Table, base: &str, dir: &std::path::Path) -> Result<Option<SsdRows>> {
        let Some((tag, c)) = t.dense(base) else { return Ok(None) };
        let Some((file, off, rb)) = t.ssd.get(&format!("{base}.{tag}")).cloned() else { return Ok(None) };
        let sn = format!("{base}.{tag}_scales");
        let scales: Vec<f32> = if st.info(&sn)?.dtype == "F16" {
            read::<u16>(st, &sn, "F16")?.0.into_iter().map(crate::util::f16_to_f32).collect()
        } else {
            read::<f32>(st, &sn, "F32")?.0
        };
        let (signs, _) = read::<i8>(st, &format!("{base}.{tag}_signs"), "I8")?;
        let cols = signs.len();
        if !cols.is_power_of_two() || rb != cols / 128 * c.n / 8 {
            return Err(Error(format!("{base}.{tag}: {rb} bytes per row for {cols} columns at {} bits", c.n)));
        }
        let p = dir.join(&file);
        let f = std::fs::File::open(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let need = off + (scales.len() * rb) as u64;
        if f.metadata()?.len() < need {
            return Err(Error(format!("{}: shorter than {} rows", p.display(), scales.len())));
        }
        Ok(Some(SsdRows { file: f, off, rb, scales, signs, cb: codebook_of(c), c }))
    }

    pub fn rows(&self) -> usize {
        self.scales.len()
    }

    /// The rows of `path` at data offset `off`, `rb` bytes each (tests and tools).
    pub fn from_parts(
        path: &std::path::Path,
        off: u64,
        rb: usize,
        scales: Vec<f32>,
        signs: Vec<i8>,
        c: Coded,
    ) -> Result<SsdRows> {
        let file = std::fs::File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Ok(SsdRows { file, off, rb, scales, signs, cb: codebook_of(c), c })
    }

    /// Row t as FP16 bits (out: cols values).
    pub fn row(&self, t: usize, out: &mut [u16]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        if t >= self.scales.len() {
            return Err(Error(format!("row {t} of {}", self.scales.len())));
        }
        let mut b = vec![0u8; self.rb];
        self.file.read_exact_at(&mut b, self.off + (t * self.rb) as u64)?;
        let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut v = vec![0f32; self.signs.len()];
        decode_row(&words, self.scales[t], &self.signs, 0, self.c, &self.cb, &mut v);
        for (o, &x) in out.iter_mut().zip(&v) {
            *o = crate::util::f32_to_f16(x);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coded {
    /// bits per 128-weight segment
    pub n: usize,
    /// rows4 (the expert layout) or rows1 (row-contiguous)
    pub rows4: bool,
    pub consts: [u32; 4],
    /// the mul1 codebook (fmt2_c8 version 4): `consts` unused
    pub mul1: bool,
}

/// The coded tensors of one safetensors file (`fmt2_c8`), keyed by "<base>.<tag>".
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub coded: HashMap<String, Coded>,
    /// entries with "storage": "ssd" (v3: the embedding rows read per token): key -> (file relative to the model
    /// dir, data offset, row bytes)
    pub ssd: HashMap<String, (String, u64, usize)>,
}

impl Table {
    /// The file's table (empty without `fmt2_c8`). An entry is keyed "<base>.<tag>" (the coded parts are
    /// "<base>.<tag>_words / _scales / _signs"); the first v2 drafts keyed by "<base>" alone (tag c8). Tag c8 must be
    /// 1024 or 896 bits with C8 and tag s1 (lm_head stage 1) 512 or 384 bits with C5; other tags any fmt2 segment size
    /// with the constants of their entry.
    pub fn of(st: &SafeTensors) -> Result<Table> {
        let Some(text) = st.metadata.get("fmt2_c8") else { return Ok(Table::default()) };
        let bad = |m: String| Error(format!("fmt2_c8: {m}"));
        let j: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
        let u = |v: &serde_json::Value| v.as_u64();
        if !matches!(j.get("version").and_then(u), Some(2) | Some(3) | Some(4)) {
            return Err(bad("version must be 2, 3 or 4".into()));
        }
        let top_mul1 = match j.get("codebook").and_then(|x| x.as_str()) {
            None | Some("3inst") => false,
            Some("mul1") => true,
            Some(o) => return Err(bad(format!("codebook {o}"))),
        };
        if j.get("segment").and_then(u) != Some(128) || j.get("tail_biting").and_then(|v| v.as_bool()) != Some(true) {
            return Err(bad("128-weight tail-biting segments required".into()));
        }
        let consts_of = |v: Option<&serde_json::Value>| -> Result<Option<[u32; 4]>> {
            let Some(a) = v else { return Ok(None) };
            let a = a.as_array().filter(|a| a.len() == 4).ok_or_else(|| bad("consts must be 4 numbers".into()))?;
            let mut c = [0u32; 4];
            for (o, x) in c.iter_mut().zip(a) {
                *o = u(x).filter(|&x| x <= u32::MAX as u64).ok_or_else(|| bad("consts must be uint32".into()))? as u32;
            }
            Ok(Some(c))
        };
        let top = consts_of(j.get("consts"))?.unwrap_or(C8);
        if !top_mul1 && top != C8 {
            return Err(bad(format!("top-level consts {top:?} are not C8")));
        }
        let mut coded = HashMap::new();
        let tensors = j.get("tensors").and_then(|t| t.as_object()).ok_or_else(|| bad("no tensors".into()))?;
        let mut ssd = HashMap::new();
        for (key, v) in tensors {
            // "<base>.<tag>" (tags c8, c5, s1); the first v2 drafts keyed by "<base>" alone (tag c8)
            let tagged = [".c8", ".c5", ".s1"].iter().any(|t| key.ends_with(t));
            let key = if tagged { key.clone() } else { format!("{key}.c8") };
            let tag = key.rsplit('.').next().unwrap_or("");
            let n = v.get("rate_bits").and_then(u).ok_or_else(|| bad(format!("{key}: rate_bits")))? as usize;
            let rows4 = match v.get("layout").and_then(|l| l.as_str()) {
                Some("rows4") => true,
                Some("rows1") => false,
                l => return Err(bad(format!("{key}: layout {l:?}"))),
            };
            let own = consts_of(v.get("consts"))?;
            // v3: the entry's constants (v2: C8 when absent); v4: the entry's codebook (mul1 has no constants)
            let mul1 = match v.get("codebook").and_then(|x| x.as_str()) {
                None => top_mul1,
                Some("mul1") => true,
                Some("3inst") => false,
                Some(o) => return Err(bad(format!("{key}: codebook {o}"))),
            };
            let consts = if mul1 { [0; 4] } else { own.unwrap_or(top) };
            let kind = match tag {
                "c8" => n == 1024 || n == 896,
                "c5" => matches!(n, 384 | 512 | 640 | 768 | 896 | 1024),
                "s1" => matches!(n, 384 | 512),
                _ => false,
            };
            let ok = kind && if mul1 { own.is_none() } else { consts == if tag == "c8" { C8 } else { C5 } };
            if !ok {
                return Err(bad(format!("{key}: {n} bits with {consts:?} (mul1 {mul1}) is not a valid combination")));
            }
            if v.get("storage").and_then(|x| x.as_str()) == Some("ssd") {
                let file = v.get("file").and_then(|x| x.as_str()).ok_or_else(|| bad(format!("{key}: ssd file")))?;
                let off = v.get("data_offset").and_then(u).ok_or_else(|| bad(format!("{key}: data_offset")))?;
                let rb = v.get("row_bytes").and_then(u).ok_or_else(|| bad(format!("{key}: row_bytes")))? as usize;
                if rows4 {
                    return Err(bad(format!("{key}: ssd rows must be rows1")));
                }
                ssd.insert(key.clone(), (file.to_string(), off, rb));
            }
            coded.insert(key, Coded { n, rows4, consts, mul1 });
        }
        Ok(Table { coded, ssd })
    }

    pub fn get(&self, base: &str, tag: &str) -> Option<Coded> {
        self.coded.get(&format!("{base}.{tag}")).copied()
    }

    /// The coded weight of `<base>` (any tag but s1, the lm_head stage 1): (tag, coding).
    pub fn dense(&self, base: &str) -> Option<(String, Coded)> {
        let pre = format!("{base}.");
        self.coded.iter().find_map(|(k, c)| {
            let tag = k.strip_prefix(&pre)?;
            (!tag.contains('.') && tag != "s1").then(|| (tag.to_string(), *c))
        })
    }

    /// Whether `<base>` is coded (its `.weight` / `.scales` / `.biases` absent): [`Table::dense`].
    pub fn is_c8(&self, base: &str) -> bool {
        self.dense(base).is_some()
    }

    /// The bases with a coded weight.
    pub fn dense_bases(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .coded
            .keys()
            .filter(|k| !k.ends_with(".s1"))
            .filter_map(|k| k.rsplit_once('.').map(|(b, _)| b.to_string()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Whether `name` is a part of a coded tensor ("<base>.<tag>_words / _scales / _signs").
    pub fn is_part(&self, name: &str) -> bool {
        ["_words", "_scales", "_signs"].iter().any(|s| name.strip_suffix(s).is_some_and(|k| self.coded.contains_key(k)))
    }
}

/// A coded tensor's FP16 decode by its dense tag ([`Table::dense`]).
pub fn decode_dense(st: &SafeTensors, t: &Table, base: &str) -> Result<(usize, usize, Vec<u16>)> {
    let (tag, c) = t.dense(base).ok_or_else(|| Error(format!("{base}: not coded")))?;
    decode_f16(st, base, &tag, c)
}

/// Whether the GPU kernels run a coded tensor straight from its codes (dense_tr.cuh): the mul1 codebook, segments of
/// 384 .. 1024 bits, 256 .. 8192 columns (a power of two) and a multiple of 4 rows.
pub fn direct_ok(c: &Coded, rows: usize, cols: usize) -> bool {
    c.mul1
        && matches!(c.n, 384 | 512 | 640 | 768 | 896 | 1024)
        && cols.is_power_of_two()
        && (256..=8192).contains(&cols)
        && rows.is_multiple_of(4)
}

/// The F32 row scales of `<base>.<tag>` (an F16 entry is widened) and its I8 column signs.
pub fn scales_signs(st: &SafeTensors, base: &str, tag: &str) -> Result<(Vec<f32>, Vec<i8>)> {
    let sn = format!("{base}.{tag}_scales");
    let scales: Vec<f32> = if st.info(&sn)?.dtype == "F16" {
        read::<u16>(st, &sn, "F16")?.0.into_iter().map(crate::util::f16_to_f32).collect()
    } else {
        read::<f32>(st, &sn, "F32")?.0
    };
    let (signs, _) = read::<i8>(st, &format!("{base}.{tag}_signs"), "I8")?;
    Ok((scales, signs))
}

/// Rows and columns of the coded `<base>` (its scales and signs).
pub fn dense_shape(st: &SafeTensors, t: &Table, base: &str) -> Result<(usize, usize)> {
    let (tag, _) = t.dense(base).ok_or_else(|| Error(format!("{base}: not coded")))?;
    Ok((st.info(&format!("{base}.{tag}_scales"))?.shape[0], st.info(&format!("{base}.{tag}_signs"))?.shape[0]))
}

pub(crate) fn read<T: Copy + Default>(st: &SafeTensors, name: &str, dtype: &str) -> Result<(Vec<T>, Vec<usize>)> {
    use std::os::unix::fs::FileExt;
    let t = st.info(name)?;
    if t.dtype != dtype {
        return Err(Error(format!("{name}: dtype {} (expected {dtype})", t.dtype)));
    }
    let len = (t.end - t.begin) as usize;
    let mut v = vec![T::default(); len / std::mem::size_of::<T>()];
    // SAFETY: plain-old-data elements, the byte length of the vector
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * std::mem::size_of::<T>()) };
    st.file.read_exact_at(bytes, t.begin)?;
    Ok((v, t.shape.clone()))
}

/// The 3INST codebook of the constants, every state (f32 of the FP16 value).
pub fn codebook(consts: [u32; 4]) -> Vec<f32> {
    (0..65536u32).map(|s| crate::weights::store::cb_3inst_with(s, consts)).collect()
}

/// The codebook of a coded tensor: mul1 or its 3INST constants.
pub fn codebook_of(c: Coded) -> Vec<f32> {
    if c.mul1 {
        crate::weights::ngram::codebook_mul1()
    } else {
        codebook(c.consts)
    }
}

/// In-place unnormalized Sylvester Walsh-Hadamard transform (natural order).
pub fn fwht(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Word index of word w of segment g of row r (rows4: [rows / 4][words][4][segs]; rows1: [rows][segs][words]).
fn word_index(rows4: bool, r: usize, w: usize, g: usize, words: usize, segs: usize) -> usize {
    if rows4 {
        (((r >> 2) * words + w) * 4 + (r & 3)) * segs + g
    } else {
        (r * segs + g) * words + w
    }
}

/// Row r of a coded tensor, f32 in the original domain: signs ⊙ H(CB[states] · scale_r).
pub fn decode_row(words: &[u32], scale: f32, signs: &[i8], r: usize, c: Coded, cb: &[f32], out: &mut [f32]) {
    let cols = signs.len();
    let (segs, nw) = (cols / 128, c.n / 32);
    let mut seg = vec![0u32; nw];
    for g in 0..segs {
        for (w, s) in seg.iter_mut().enumerate() {
            *s = words[word_index(c.rows4, r, w, g, nw, segs)];
        }
        let bit = |i: usize| (seg[(i % c.n) >> 5] >> ((i % c.n) & 31)) & 1;
        for t in 0..128 {
            let p = ((t + 1) * c.n) / 128 - c.n / 128;
            let st: u32 = (0..16).map(|j| bit(p + j) << j).sum();
            out[g * 128 + t] = cb[st as usize] * scale;
        }
    }
    fwht(&mut out[..cols]);
    for (o, &s) in out.iter_mut().zip(signs) {
        *o *= s as f32;
    }
}

/// A coded tensor `<base>.<tag>` decoded to FP16 bits [rows][cols] (threads over rows).
pub fn decode_f16(st: &SafeTensors, base: &str, tag: &str, c: Coded) -> Result<(usize, usize, Vec<u16>)> {
    let (words, _) = read::<u32>(st, &format!("{base}.{tag}_words"), "U32")?;
    let sn = format!("{base}.{tag}_scales");
    let scales: Vec<f32> = if st.info(&sn)?.dtype == "F16" {
        read::<u16>(st, &sn, "F16")?.0.into_iter().map(crate::util::f16_to_f32).collect()
    } else {
        read::<f32>(st, &sn, "F32")?.0
    };
    let (signs, _) = read::<i8>(st, &format!("{base}.{tag}_signs"), "I8")?;
    let (rows, cols) = (scales.len(), signs.len());
    if !cols.is_power_of_two()
        || cols < 128
        || (c.rows4 && rows % 4 != 0)
        || words.len() != rows * cols / 128 * c.n / 32
    {
        return Err(Error(format!("{base}.{tag}: {rows} x {cols} with {} words is not a coded tensor", words.len())));
    }
    let cb = codebook_of(c);
    let mut out = vec![0u16; rows * cols];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (i, chunk) in out.chunks_mut(per * cols).enumerate() {
            let (words, scales, signs, cb) = (&words, &scales, &signs, &cb);
            sc.spawn(move || {
                let mut row = vec![0f32; cols];
                for (k, o) in chunk.chunks_mut(cols).enumerate() {
                    let r = i * per + k;
                    decode_row(words, scales[r], signs, r, c, cb, &mut row);
                    for (d, &v) in o.iter_mut().zip(&row) {
                        *d = crate::util::f32_to_f16(v);
                    }
                }
            });
        }
    });
    Ok((rows, cols, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_sylvester() {
        // H4 = [[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]] times e2 = column 2
        let mut v = vec![0.0, 0.0, 1.0, 0.0];
        fwht(&mut v);
        assert_eq!(v, vec![1.0, 1.0, -1.0, -1.0]);
    }
}
