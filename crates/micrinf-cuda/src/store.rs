// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Expert store (`d4p-rows4/` or any store of the same format: store.json + index.npy + experts.bin). Every record
//! format is supported: 0 FP16, 1 INT8 g128 (symmetric), 2 trellis 4-bit, 3 trellis 6-bit, 5 trellis 3-bit, 6 trellis
//! 2-bit (rows4 word order), 4 INT4 asymmetric g64 ("plain-asym"). Each layer's records are copied into one device buffer with a per-expert table
//! (record address, format) that the routed-expert kernels index with the router's choice (Resident strategy).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::cuda::DevBuf;
use crate::loader::Plan;
use crate::npy;
use crate::util::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub layer: i32,
    pub expert: i32,
    pub format: i32,
    pub offset: u64,
    pub size: u64,
}

pub fn read_index(path: &Path) -> Result<Vec<IndexEntry>> {
    let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let (hdr, data) = npy::split(&bytes)?;
    let want =
        "[('layer', '<i4'), ('expert', '<i4'), ('format', '<i4'), ('pad', '<i4'), ('offset', '<i8'), ('size', '<i8')]";
    if hdr.descr != want {
        return Err(Error(format!("index.npy: unexpected dtype {}", hdr.descr)));
    }
    let n: usize = hdr.shape.iter().product();
    if data.len() != n * 32 {
        return Err(Error("index.npy: size mismatch".into()));
    }
    let i32_at = |b: &[u8], o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    Ok(data
        .chunks_exact(32)
        .map(|r| IndexEntry {
            layer: i32_at(r, 0),
            expert: i32_at(r, 4),
            format: i32_at(r, 8),
            offset: u64_at(r, 16),
            size: u64_at(r, 24),
        })
        .collect())
}

/// Number of record formats (0..NFMT; per-format arrays, `kFORMATS` in trellis.cuh).
pub const NFMT: usize = 7;

/// Bits per trellis step of a trellis record format (2: 4, 3: 6, 5: 3, 6: 2), None for the other formats.
pub fn trellis_bits(format: i32) -> Option<usize> {
    match format {
        2 => Some(4),
        3 => Some(6),
        5 => Some(3),
        6 => Some(2),
        _ => None,
    }
}

/// Bytes of the values of one trellis projection: rows x segments x words per segment (a 16-bit first state and 127
/// k-bit symbols), u32.
fn trellis_values(k: usize, rows: usize, cols: usize) -> usize {
    rows * (cols / 128) * ((127 * k + 16 + 31) / 32) * 4
}

/// Byte offsets of one record (gate_up [1024][2048], down [2048][512]): gate_up values, gate_up scales, down values,
/// down scales, end — the same layouts as `rec_layout` in kernels.cu. Trellis scales are f32 row scales followed by
/// the projection's int8 input signs.
pub fn record_layout(format: i32) -> Option<[usize; 5]> {
    match format {
        0 => Some([0, 4194304, 4194304, 6291456, 6291456]),
        1 => Some([0, 2097152, 2129920, 3178496, 3194880]),
        4 => Some([0, 1048576, 1179648, 1703936, 1769472]),
        _ => {
            let k = trellis_bits(format)?;
            let gus = trellis_values(k, 1024, 2048);
            let dnv = gus + 1024 * 4 + 2048;
            let dns = dnv + trellis_values(k, 2048, 512);
            Some([0, gus, dnv, dns, dns + 2048 * 4 + 512])
        }
    }
}

/// Bytes of one record and the byte offset of the gate_up input signs (trellis formats).
pub fn record_bytes(format: i32) -> Option<usize> {
    record_layout(format).map(|l| l[4])
}
pub fn trellis_sign_offset(format: i32) -> Option<u64> {
    trellis_bits(format)?;
    record_layout(format).map(|l| (l[1] + 4096) as u64)
}

/// Log line of the record count per format (formats absent from the store left out after the first five).
pub fn format_counts(c: &[usize; NFMT]) -> String {
    let mut s =
        format!("expert records: fp16 {} int8 {} trellis4 {} trellis6 {} int4 {}", c[0], c[1], c[2], c[3], c[4]);
    for (f, name) in [(5, "trellis3"), (6, "trellis2")] {
        if c[f] > 0 {
            s += &format!(" {name} {}", c[f]);
        }
    }
    s
}

/// The routed experts of one layer on the device.
pub struct LayerExperts {
    pub buf: DevBuf,
    /// u64 [256] record addresses, then i32 [256] formats
    pub table: DevBuf,
    /// int8 [2048]: gate_up input signs of the layer's trellis records (all equal; zeros without trellis records)
    pub sign: DevBuf,
    pub counts: [usize; NFMT],
}

impl LayerExperts {
    pub fn rec_ptr(&self) -> u64 {
        self.table.ptr
    }
    pub fn fmt_ptr(&self) -> u64 {
        self.table.ptr + 256 * 8
    }
}

/// Store metadata check: `store.json` must describe the expert store format with rows4 trellis words.
pub fn check_store(dir: &Path) -> Result<()> {
    let js = std::fs::read_to_string(dir.join("store.json"))
        .map_err(|e| Error(format!("{}/store.json: {e}", dir.display())))?;
    if ["\"2\"", "\"3\"", "\"5\"", "\"6\""].iter().any(|f| js.contains(f)) {
        let rows4 = js.contains("\"trellis_layout\": \"rows4\"") || js.contains("\"trellis_layout\":\"rows4\"");
        let has_trellis = js.contains("\"trellis\"");
        if has_trellis && !rows4 {
            return Err(Error("expert store: trellis records are not in rows4 word order".into()));
        }
    }
    if js.contains("\"int4_layout\"") && !js.contains("plain-asym") {
        return Err(Error("expert store: INT4 records must use the plain-asym layout".into()));
    }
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
    let mut counts = [0usize; NFMT];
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
            let mut s = vec![0u8; 2048];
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
    let sign = DevBuf::from_slice(&sign.unwrap_or_else(|| vec![0u8; 2048]))?;
    Ok(LayerExperts { buf, table, sign, counts })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_layouts() {
        // the kernels' rec_layout constants
        assert_eq!(record_layout(2), Some([0, 1114112, 1120256, 1677312, 1686016]));
        assert_eq!(record_layout(3), Some([0, 1638400, 1644544, 2463744, 2472448]));
        assert_eq!(record_layout(5), Some([0, 851968, 858112, 1284096, 1292800]));
        assert_eq!(record_layout(6), Some([0, 589824, 595968, 890880, 899584]));
        assert_eq!(record_bytes(1), Some(2097152 + 32768 + 1048576 + 16384));
        assert_eq!(record_bytes(4), Some(1048576 + 131072 + 524288 + 65536));
        assert_eq!(trellis_sign_offset(3), Some(1638400 + 4096));
        assert_eq!(trellis_sign_offset(6), Some(589824 + 4096));
        assert_eq!(trellis_sign_offset(1), None);
        assert_eq!(record_bytes(7), None);
    }
}
