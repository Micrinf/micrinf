//! Expert store (`d4p-rows4/` of the model directory): `index.npy` (structured array) + `experts.bin` (4096-aligned records).
//!
//! Trellis records (format 2 = 4-bit, NW = 17 words per segment; format 3 = 6-bit, NW = 25; format 5 = 3-bit, NW = 13;
//! format 6 = 2-bit, NW = 9: a 16-bit first state and 127 k-bit symbols), all little endian:
//!   gu_vals  u32 [1024/4][NW][4][16]   (rows4 word order)
//!   gu_scale f32 [1024]
//!   gu_sign  i8  [2048]
//!   dn_vals  u32 [2048/4][NW][4][4]
//!   dn_scale f32 [2048]
//!   dn_sign  i8  [512]
use std::{fs::File, os::unix::fs::FileExt, path::Path};

use crate::loader::Plan;

use crate::gpu::{Buffer, Error, Gpu, Result};
use crate::npy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub layer: i32,
    pub expert: i32,
    pub format: i32,
    pub offset: u64,
    pub size: u64,
}

pub fn read_index(path: &Path) -> Result<Vec<IndexEntry>> {
    let bytes = std::fs::read(path)?;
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
        .as_chunks::<32>()
        .0
        .iter()
        .map(|r| IndexEntry {
            layer: i32_at(r, 0),
            expert: i32_at(r, 4),
            format: i32_at(r, 8),
            offset: u64_at(r, 16),
            size: u64_at(r, 24),
        })
        .collect())
}

/// One trellis matrix of a record: `rows` x `segs * 128` weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisMat {
    pub rows: usize,
    pub segs: usize,
    pub nw: usize,
    pub kb: usize,
    /// byte offsets inside the record
    pub vals: usize,
    pub scale: usize,
    pub sign: usize,
}

impl TrellisMat {
    pub fn cols(&self) -> usize {
        self.segs * 128
    }
}

/// Trellis record formats (4-, 6-, 3- and 2-bit), in bank order.
pub const TRELLIS_FORMATS: [i32; 4] = [2, 3, 5, 6];

/// Byte layout of a trellis record of the given format: (gate_up, down, total bytes).
pub fn trellis_layout(format: i32) -> Option<(TrellisMat, TrellisMat, usize)> {
    let kb: usize = match format {
        2 => 4,
        3 => 6,
        5 => 3,
        6 => 2,
        _ => return None,
    };
    let nw = (127 * kb + 16).div_ceil(32);
    let mut o = 0;
    let mut mat = |rows: usize, segs: usize, nsign: usize| {
        let vals = o;
        o += rows * nw * segs * 4;
        let scale = o;
        o += rows * 4;
        let sign = o;
        o += nsign;
        TrellisMat { rows, segs, nw, kb, vals, scale, sign }
    };
    let gu = mat(1024, 16, 2048);
    let dn = mat(2048, 4, 512);
    Some((gu, dn, o))
}

/// Reads one record straight into a shared GPU buffer (no full-file load).
pub fn read_record(gpu: &Gpu, experts_bin: &File, e: &IndexEntry) -> Result<Buffer> {
    let buf = gpu.buffer(e.size as usize)?;
    // SAFETY: fresh buffer, not in use by the GPU
    experts_bin.read_exact_at(unsafe { buf.as_mut_slice::<u8>() }, e.offset)?;
    Ok(buf)
}

/// All trellis experts of one layer in per-format banks, laid out as the reference `ExpertStore::load_banks` (the layout
/// the fused expert kernels index with `slot * stride`): slots in expert order, signs of the first record as fp16.
pub struct LayerBank {
    pub layer: i32,
    /// format 2 (4-bit): gv [nt][1024/4][17][4][16] u32, gs [nt][1024] f32, dv [nt][2048/4][17][4][4] u32, ds [nt][2048]
    pub gv: Buffer,
    pub gs: Buffer,
    pub dv: Buffer,
    pub ds: Buffer,
    /// format 3 (6-bit), same with 25 words per segment
    pub gv3: Buffer,
    pub gs3: Buffer,
    pub dv3: Buffer,
    pub ds3: Buffer,
    /// format 5 (3-bit, 13 words per segment) and format 6 (2-bit, 9 words)
    pub gv5: Buffer,
    pub gs5: Buffer,
    pub dv5: Buffer,
    pub ds5: Buffer,
    pub gv6: Buffer,
    pub gs6: Buffer,
    pub dv6: Buffer,
    pub ds6: Buffer,
    /// fp16 bits of the per-layer sign vectors (2048 gate_up input, 512 down input)
    pub sin: Buffer,
    pub sdn: Buffer,
    /// int32 [256]: slot of each expert in the format-2 / 3 / 5 / 6 bank, or -1
    pub tslot: Buffer,
    pub t3slot: Buffer,
    pub t5slot: Buffer,
    pub t6slot: Buffer,
    /// experts of no trellis format (FP16 / INT4 / INT8 records: computed elsewhere)
    pub special: Vec<i32>,
}

/// Reads the records of `layer` into the bank buffers (~0.47 GB for a D4+ layer); see [`plan_layer_bank`].
pub fn load_layer_bank(gpu: &Gpu, index: &[IndexEntry], experts_bin: &File, layer: i32) -> Result<LayerBank> {
    let mut plan = Plan::new();
    let f = plan.add_file(experts_bin.try_clone()?, "experts.bin")?;
    let (bank, signs) = plan_layer_bank(gpu, index, &mut plan, f, layer)?;
    plan.run()?;
    signs.finish(&bank)?;
    Ok(bank)
}

/// Sign vectors of every trellis record of a layer, read by the plan; checked and stored by [`BankSigns::finish`].
pub struct BankSigns {
    layer: i32,
    /// (expert, gate_up input signs (2048) + down input signs (512)) per record, in bank order (formats 2, 3, 5, 6)
    experts: Vec<i32>,
    raw: Vec<u8>,
}

const SIGNS: usize = 2048 + 512;

/// Allocates the bank buffers of `layer` and adds the reads of its records to `plan`: each record goes straight into
/// its slot of the per-format banks (no staging copy of the layer). The fused expert kernels take one sign vector per
/// layer: [`BankSigns::finish`] checks that all records agree (the first record of the layer, in bank order, is the
/// reference) and writes the bank's `sin` / `sdn` after the plan ran.
pub fn plan_layer_bank(
    gpu: &Gpu,
    index: &[IndexEntry],
    plan: &mut Plan,
    file: usize,
    layer: i32,
) -> Result<(LayerBank, BankSigns)> {
    let mut recs: Vec<&IndexEntry> = index.iter().filter(|e| e.layer == layer).collect();
    recs.sort_by_key(|e| e.expert);
    let by_fmt = |f: i32| recs.iter().filter(|e| e.format == f).copied().collect::<Vec<_>>();
    let [t2, t3, t5, t6] = TRELLIS_FORMATS.map(by_fmt);
    let ntr = t2.len() + t3.len() + t5.len() + t6.len();
    if ntr == 0 {
        return Err(Error(format!("layer {layer}: no trellis experts")));
    }
    let special = recs.iter().filter(|e| !TRELLIS_FORMATS.contains(&e.format)).map(|e| e.expert).collect();
    let mut signs = BankSigns { layer, experts: Vec::new(), raw: vec![0u8; ntr * SIGNS] };
    let mut load = |list: &[&IndexEntry], format: i32| -> Result<[Buffer; 4]> {
        let (gu, dn, total) = trellis_layout(format).unwrap();
        let n = list.len();
        let gvb = gu.scale - gu.vals;
        let dvb = dn.scale - dn.vals;
        // a format without records gets empty buffers (never read: its slot table is all -1)
        let eb = |b: usize| gpu.buffer_prio(b, crate::mlock::Prio::Experts);
        let bufs = [eb(n * gvb)?, eb(n * gu.rows * 4)?, eb(n * dvb)?, eb(n * dn.rows * 4)?];
        for (i, e) in list.iter().enumerate() {
            if e.size as usize != total {
                return Err(Error(format!("L{} E{}: record size {} != {total}", e.layer, e.expert, e.size)));
            }
            let si = signs.experts.len();
            signs.experts.push(e.expert);
            let o = e.offset;
            let sg = signs.raw.as_mut_ptr();
            // SAFETY: fresh buffers (not used by the GPU until the plan ran) and the sign vector (allocated in full
            // above, never reallocated), disjoint ranges of `len` bytes inside them (n records of gvb / rows * 4 /
            // dvb bytes, ntr * SIGNS sign bytes); on an error return these destinations are freed with the plan not
            // started, and every caller then drops the plan (`?`)
            unsafe {
                plan.add(file, o + gu.vals as u64, bufs[0].raw_ptr().add(i * gvb), gvb)?;
                plan.add(file, o + gu.scale as u64, bufs[1].raw_ptr().add(i * gu.rows * 4), gu.rows * 4)?;
                plan.add(file, o + dn.vals as u64, bufs[2].raw_ptr().add(i * dvb), dvb)?;
                plan.add(file, o + dn.scale as u64, bufs[3].raw_ptr().add(i * dn.rows * 4), dn.rows * 4)?;
                plan.add(file, o + gu.sign as u64, sg.add(si * SIGNS), 2048)?;
                plan.add(file, o + dn.sign as u64, sg.add(si * SIGNS + 2048), 512)?;
            }
        }
        Ok(bufs)
    };
    let [gv, gs, dv, ds] = load(&t2, 2)?;
    let [gv3, gs3, dv3, ds3] = load(&t3, 3)?;
    let [gv5, gs5, dv5, ds5] = load(&t5, 5)?;
    let [gv6, gs6, dv6, ds6] = load(&t6, 6)?;
    let slots = |list: &[&IndexEntry]| {
        let mut s = vec![-1i32; 256];
        for (i, e) in list.iter().enumerate() {
            s[e.expert as usize] = i as i32;
        }
        s
    };
    let bank = LayerBank {
        layer,
        gv,
        gs,
        dv,
        ds,
        gv3,
        gs3,
        dv3,
        ds3,
        gv5,
        gs5,
        dv5,
        ds5,
        gv6,
        gs6,
        dv6,
        ds6,
        sin: gpu.buffer(2048 * 2)?,
        sdn: gpu.buffer(512 * 2)?,
        tslot: gpu.buffer_from(&slots(&t2))?,
        t3slot: gpu.buffer_from(&slots(&t3))?,
        t5slot: gpu.buffer_from(&slots(&t5))?,
        t6slot: gpu.buffer_from(&slots(&t6))?,
        special,
    };
    Ok((bank, signs))
}

impl BankSigns {
    /// Checks the signs (after the plan ran) and writes them as fp16 into `bank.sin` / `bank.sdn`.
    pub fn finish(self, bank: &LayerBank) -> Result<()> {
        let first = &self.raw[..SIGNS];
        for (k, s) in self.raw.as_chunks::<SIGNS>().0.iter().enumerate().skip(1) {
            if s != first {
                return Err(Error(format!(
                    "L{} E{}: signs differ from the layer's first record",
                    self.layer, self.experts[k]
                )));
            }
        }
        let f16 = |v: &[u8]| v.iter().map(|&s| crate::npy::f32_to_f16(s as i8 as f32)).collect::<Vec<u16>>();
        // SAFETY: the GPU does not use the bank yet
        unsafe {
            bank.sin.as_mut_slice::<u16>().copy_from_slice(&f16(&first[..2048]));
            bank.sdn.as_mut_slice::<u16>().copy_from_slice(&f16(&first[2048..]));
        }
        Ok(())
    }
}
