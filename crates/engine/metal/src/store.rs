//! Expert store (`d4p-rows4/` of the model directory): `index.npy` (structured array) + `experts.bin` (4096-aligned records).
//!
//! # Record formats
//! [`FORMATS`] is the one table of the store's record formats: everything format-specific derives from its rows.
//! * the record layout and size ([`Format::layout`], [`Format::bytes`]);
//! * the bank of a layer ([`LayerBank`]): the trellis experts of every format in one gate_up and one down bank, with a
//!   per-expert map (format, slot, value offset) instead of a bank and slot table per format;
//! * the kernels' format dispatch: [`metal_header`] turns the trellis rows into `TRELLIS_SWITCH`, which runs a kernel's
//!   decode with the bits per step `K` and the words per segment `NW` of the expert's format as compile-time constants
//!   (one template instance of `seg_dot` / the NAX K loop per row).
//!
//! A new trellis bit width is one row of [`FORMATS`]; nothing else names the formats. The store file is unchanged.
//!
//! Trellis records (a 16-bit first state and 127 k-bit symbols per 128-value segment, NW = ceil((127 k + 16) / 32)
//! words), all little endian:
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

/// What a record of a format holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// fp16 gate_up [1024][2048] then down [2048][512]: computed by the fp16 GEMV / GEMM (at most one per layer)
    F16,
    /// INT8 (g128) and INT4 (g64) records of the CUDA engine: not supported here
    Int8,
    Int4,
    /// bitshift-trellis codes with `bits` per step: the routed-expert trellis kernels
    Trellis {
        bits: usize,
    },
}

/// One row of [`FORMATS`]: the store's format id and what its records hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub id: i32,
    pub kind: Kind,
}

/// The store's record formats. The order of the trellis rows is their format index (the per-expert map's `f`, the case
/// of `TRELLIS_SWITCH`).
pub const FORMATS: [Format; 7] = [
    Format { id: 0, kind: Kind::F16 },
    Format { id: 1, kind: Kind::Int8 },
    Format { id: 2, kind: Kind::Trellis { bits: 4 } },
    Format { id: 3, kind: Kind::Trellis { bits: 6 } },
    Format { id: 4, kind: Kind::Int4 },
    Format { id: 5, kind: Kind::Trellis { bits: 3 } },
    Format { id: 6, kind: Kind::Trellis { bits: 2 } },
];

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
    /// value bytes (`vals .. scale`)
    pub fn val_bytes(&self) -> usize {
        self.rows * self.nw * self.segs * 4
    }
}

impl Format {
    /// The row of format `id`.
    pub fn of(id: i32) -> Option<Format> {
        FORMATS.into_iter().find(|f| f.id == id)
    }

    /// The trellis rows, in format-index order.
    pub fn trellis() -> impl Iterator<Item = Format> {
        FORMATS.into_iter().filter(|f| f.bits().is_some())
    }

    /// Trellis bits per step (None: not a trellis format).
    pub fn bits(self) -> Option<usize> {
        match self.kind {
            Kind::Trellis { bits } => Some(bits),
            _ => None,
        }
    }

    /// Words per 128-value trellis segment (None: not a trellis format).
    pub fn nw(self) -> Option<usize> {
        self.bits().map(|k| (127 * k + 16).div_ceil(32))
    }

    /// Position among the trellis rows: the per-expert map's `f` (None: not a trellis format).
    pub fn index(self) -> Option<usize> {
        self.bits()?;
        Format::trellis().position(|f| f == self)
    }

    /// Byte layout of a trellis record: (gate_up, down).
    pub fn layout(self) -> Option<(TrellisMat, TrellisMat)> {
        let (kb, nw) = (self.bits()?, self.nw()?);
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
        Some((mat(1024, 16, 2048), mat(2048, 4, 512)))
    }

    /// Bytes of one record.
    pub fn bytes(self) -> usize {
        // N weights: fp16; int8 + an fp16 scale per 128 inputs; 4-bit + an fp16 (scale, bias) per 64 inputs
        const N: usize = 1024 * 2048 + 2048 * 512;
        match self.kind {
            Kind::F16 => N * 2,
            Kind::Int8 => N + N / 128 * 2,
            Kind::Int4 => N / 2 + N / 64 * 4,
            Kind::Trellis { .. } => {
                let (_, dn) = self.layout().unwrap();
                dn.sign + 512
            }
        }
    }
}

/// Reads one record straight into a shared GPU buffer (no full-file load).
pub fn read_record(gpu: &Gpu, experts_bin: &File, e: &IndexEntry) -> Result<Buffer> {
    let buf = gpu.buffer(e.size as usize)?;
    // SAFETY: fresh buffer, not in use by the GPU
    experts_bin.read_exact_at(unsafe { buf.as_mut_slice::<u8>() }, e.offset)?;
    Ok(buf)
}

/// i32 per expert of [`LayerBank::emap`]
pub const EMAP_STRIDE: usize = 4;

/// Metal text of the format table and the bank layout, ahead of every kernel that reads a [`LayerBank`] (decode library
/// header, prefill library header): `TRELLIS_SWITCH` with one case per trellis row of [`FORMATS`], the per-expert map
/// entry and the bank addressing.
pub fn metal_header() -> &'static str {
    static TEXT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let mut cases = String::new();
        let n = Format::trellis().count();
        for (i, f) in Format::trellis().enumerate() {
            let label = if i + 1 < n { format!("case {i}") } else { "default".to_string() };
            let (k, nw) = (f.bits().unwrap(), f.nw().unwrap());
            cases += &format!(
                "  {label}: {{ constexpr uint K = {k}, NW = {nw}; __VA_ARGS__ }} break; /* format {} */ \\\n",
                f.id
            );
        }
        format!(
            r"// ---- trellis formats and bank layout (generated from store::FORMATS, src/store.rs)
// TRELLIS_SWITCH(f, code...): `code` with the bits per step K and the words per 128-value segment NW of trellis format
// index f as compile-time constants (the last format is the default case: callers only pass f >= 0).
#define TRELLIS_SWITCH(f, ...) switch (f) {{ \
{cases}  }}
// per-expert map entry (store::LayerBank::emap, int [256][{EMAP_STRIDE}])
struct TrellisExpert {{
  int f;      // trellis format index (TRELLIS_SWITCH), -1: no trellis record (computed elsewhere)
  uint slot;  // bank slot: row scales at slot * rows
  uint vo;    // values at word vo * rows * segments (the sum of NW over the bank's earlier slots)
}};
template <typename P> inline TrellisExpert trellis_expert(P emap, int e) {{
  return TrellisExpert{{emap[{EMAP_STRIDE} * e], uint(emap[{EMAP_STRIDE} * e + 1]), uint(emap[{EMAP_STRIDE} * e + 2])}};
}}
// the values of expert te in a bank of `rows`-row matrices of S segments per row
template <typename P> inline P trellis_values(P V, TrellisExpert te, uint rows, uint S) {{
  return V + size_t(te.vo) * rows * S;
}}
// word 0 of segment 0 of row `row` (rows4: word w of segment s at [row / 4][w][row % 4][s], word stride 4 S)
template <uint NW, uint S, typename P> inline P trellis_row(P V, TrellisExpert te, uint rows, uint row) {{
  return trellis_values(V, te, rows, S) + (size_t(row >> 2) * NW * 4 + (row & 3)) * S;
}}
"
        )
    });
    &TEXT
}

/// The routed experts of one layer for the fused expert kernels: every trellis record of the layer (any mix of
/// formats) in one gate_up and one down bank, slots in expert order, located through the per-expert map `emap`; the
/// signs of the first record as fp16.
pub struct LayerBank {
    pub layer: i32,
    /// gate_up values: slot i's [1024/4][NW][4][16] u32 at word 1024 * 16 * vo_i (`emap`)
    pub gv: Buffer,
    /// gate_up row scales [slots][1024] f32
    pub gs: Buffer,
    /// down values: slot i's [2048/4][NW][4][4] u32 at word 2048 * 4 * vo_i
    pub dv: Buffer,
    /// down row scales [slots][2048] f32
    pub ds: Buffer,
    /// fp16 bits of the per-layer sign vectors (2048 gate_up input, 512 down input)
    pub sin: Buffer,
    pub sdn: Buffer,
    /// int32 [256][EMAP_STRIDE] per expert: {format index f (-1: no trellis record), slot, vo, 0} (see
    /// [`metal_header`]'s `TrellisExpert`)
    pub emap: Buffer,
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
    /// (expert, gate_up input signs (2048) + down input signs (512)) per record, in slot order
    experts: Vec<i32>,
    raw: Vec<u8>,
}

const SIGNS: usize = 2048 + 512;

/// Allocates the bank buffers of `layer` and adds the reads of its records to `plan`: each record goes straight into
/// its slot of the banks (no staging copy of the layer). The fused expert kernels take one sign vector per layer:
/// [`BankSigns::finish`] checks that all records agree (the first slot is the reference) and writes the bank's `sin` /
/// `sdn` after the plan ran.
pub fn plan_layer_bank(
    gpu: &Gpu,
    index: &[IndexEntry],
    plan: &mut Plan,
    file: usize,
    layer: i32,
) -> Result<(LayerBank, BankSigns)> {
    let mut recs: Vec<&IndexEntry> = index.iter().filter(|e| e.layer == layer).collect();
    recs.sort_by_key(|e| e.expert);
    let mut special = Vec::new();
    // (record, format, slot, vo) of the trellis records
    let mut slots = Vec::new();
    let mut vo = 0;
    for e in recs {
        let format = Format::of(e.format)
            .ok_or_else(|| Error(format!("L{} E{}: unknown record format {}", e.layer, e.expert, e.format)))?;
        if e.size as usize != format.bytes() {
            return Err(Error(format!("L{} E{}: record size {} != {}", e.layer, e.expert, e.size, format.bytes())));
        }
        if !(0..256).contains(&e.expert) {
            return Err(Error(format!("L{} E{}: expert id out of range", e.layer, e.expert)));
        }
        match format.nw() {
            Some(nw) => {
                slots.push((e, format, slots.len(), vo));
                vo += nw;
            }
            None => special.push(e.expert),
        }
    }
    if slots.is_empty() {
        return Err(Error(format!("layer {layer}: no trellis experts")));
    }
    // a slot's values are NW units of one word per (row, segment); the matrix shapes are the same in every format
    let (g, d) = slots[0].1.layout().unwrap();
    let unit = |m: TrellisMat| m.rows * m.segs * 4;
    let eb = |b: usize| gpu.buffer_prio(b, crate::mlock::Prio::Experts);
    let n = slots.len();
    let [gv, gs, dv, ds] = [eb(vo * unit(g))?, eb(n * g.rows * 4)?, eb(vo * unit(d))?, eb(n * d.rows * 4)?];
    let mut signs = BankSigns { layer, experts: Vec::with_capacity(n), raw: vec![0u8; n * SIGNS] };
    let mut emap = vec![-1i32; 256 * EMAP_STRIDE];
    for &(e, format, slot, vo) in &slots {
        let (gu, dn) = format.layout().unwrap();
        debug_assert!(gu.val_bytes() == gu.nw * unit(g) && dn.val_bytes() == dn.nw * unit(d) && gu.rows == g.rows);
        let m = &mut emap[e.expert as usize * EMAP_STRIDE..][..EMAP_STRIDE];
        m.copy_from_slice(&[format.index().unwrap() as i32, slot as i32, vo as i32, 0]);
        signs.experts.push(e.expert);
        let o = e.offset;
        let sg = signs.raw.as_mut_ptr();
        // SAFETY: fresh buffers (not used by the GPU until the plan ran) and the sign vector (allocated in full above,
        // never reallocated), disjoint ranges inside them: a slot's values span its NW units from vo (the NW of the
        // slots before it) up to the next slot's vo (the last one up to the total vo, the buffer size), its scales and
        // signs are slot i of n; on an error return these destinations are freed with the plan not started, and every
        // caller then drops the plan (`?`)
        unsafe {
            plan.add(file, o + gu.vals as u64, gv.raw_ptr().add(vo * unit(g)), gu.val_bytes())?;
            plan.add(file, o + gu.scale as u64, gs.raw_ptr().add(slot * g.rows * 4), g.rows * 4)?;
            plan.add(file, o + dn.vals as u64, dv.raw_ptr().add(vo * unit(d)), dn.val_bytes())?;
            plan.add(file, o + dn.scale as u64, ds.raw_ptr().add(slot * d.rows * 4), d.rows * 4)?;
            plan.add(file, o + gu.sign as u64, sg.add(slot * SIGNS), 2048)?;
            plan.add(file, o + dn.sign as u64, sg.add(slot * SIGNS + 2048), 512)?;
        }
    }
    let bank = LayerBank {
        layer,
        gv,
        gs,
        dv,
        ds,
        sin: gpu.buffer(2048 * 2)?,
        sdn: gpu.buffer(512 * 2)?,
        emap: gpu.buffer_from(&emap)?,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_table() {
        // record sizes of the published stores (index.npy) and of the CUDA engine's INT8 / INT4 layouts
        let bytes = [(0, 6291456), (1, 3194880), (2, 1686016), (3, 2472448), (4, 1769472), (5, 1292800), (6, 899584)];
        for (id, b) in bytes {
            assert_eq!(Format::of(id).unwrap().bytes(), b, "format {id}");
        }
        assert_eq!(Format::of(7), None);
        let tr: Vec<(i32, usize, usize)> =
            Format::trellis().map(|f| (f.id, f.bits().unwrap(), f.nw().unwrap())).collect();
        assert_eq!(tr, [(2, 4, 17), (3, 6, 25), (5, 3, 13), (6, 2, 9)]);
        assert_eq!(Format::trellis().map(|f| f.index().unwrap()).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(Format::of(0).unwrap().index(), None);
        for f in Format::trellis() {
            let (gu, dn) = f.layout().unwrap();
            assert_eq!((gu.vals, gu.scale - gu.vals, dn.vals - gu.sign), (0, gu.val_bytes(), 2048));
            assert_eq!(dn.scale - dn.vals, dn.val_bytes());
        }
        let h = metal_header();
        for (i, f) in Format::trellis().enumerate() {
            let label = if i < 3 { format!("case {i}") } else { "default".into() };
            let case = format!("{label}: {{ constexpr uint K = {}, NW = {};", f.bits().unwrap(), f.nw().unwrap());
            assert!(h.contains(&case), "{case}");
        }
    }
}
