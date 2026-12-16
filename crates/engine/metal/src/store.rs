//! Expert store (`d4p-rows4/` of the model directory): `index.npy` (structured array) + `experts.bin` (4096-aligned records).
//!
//! # Record formats
//! [`FORMATS`] is the one table of the store's record formats (id ranges: 0..6 one row each, fmt2 64..127, its 3INST
//! variant 192..255 and the extended ids 256..443 one row per codebook family): everything format-specific derives
//! from its rows.
//! * a trellis format's two parts (gate_up, down) each have a part codec (crate::codec: stream bits and words per
//!   segment, codebook): free-first-state k-bit mul1 streams for formats 2, 3, 5, 6; for fmt2 tail-biting streams of
//!   the rate codes in the id (first id + 8 c_gu + c_dn; extended: 256 + 16 c_gu + c_dn), one per part, the codebook
//!   from the row's family, the store's 3INST table and the part's rate (codec::Inst3Table::codebook: 3INST ids use
//!   3INST up to `inst3.max_rate_code`, 3.5 bits by default, with the store's constants per rate, mul1 above);
//! * the record layout and size ([`Format::layout`], [`Format::bytes`], [`Format::part_bytes`]);
//! * the distinct part codecs ([`trellis_codecs`]): a codec's index there is what the banks' per-expert maps hold;
//! * the bank of a layer ([`LayerBank`]): the trellis experts of every format in one gate_up and one down bank, each
//!   with a per-expert map (part codec, slot, value offset);
//! * the kernels' decode dispatch: [`metal_header`] turns a set of part codecs (an engine: its store's,
//!   [`codecs_of`]) into `TRELLIS_SWITCH`, which runs a kernel's decode with the codec of the expert's part as
//!   compile-time constants (one template instance of `seg_dot` / the NAX K loop per codec); every kernel decodes one
//!   part, so gate_up and down kernels dispatch on their own part's codec.
//!
//! A new rate or codebook is a codec plus a row of [`FORMATS`]; nothing else names the formats.
//!
//! Trellis records (two parts back to back, no padding), all little endian:
//!   gu_vals  u32 [1024/4][NW_gu][4][16]   (rows4 word order; NW_gu: words per segment of the gate_up codec)
//!   gu_scale f32 [1024]
//!   gu_sign  i8  [2048]
//!   dn_vals  u32 [2048/4][NW_dn][4][4]
//!   dn_scale f32 [2048]
//!   dn_sign  i8  [512]
//! `store.json` is checked against the index ([`check_store_json`]).
use std::{fs::File, path::Path};

use crate::codec::{Codebook, Codec, Family, Inst3Consts, Inst3Table, FMT2_CODES, RATE_BITS, RATE_LISTS};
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
    /// trellis codes: the routed-expert trellis kernels, gate_up and down each with its own codec
    Trellis {
        gu: Codec,
        dn: Codec,
    },
}

/// One row of [`FORMATS`]: what the records of a range of format ids hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// one kind for every id of the range
    Fixed(Kind),
    /// fmt2: both parts tail-biting with the rate codes c_gu / c_dn of the id; the codebook family (each part's
    /// codebook: the store's [`Inst3Table::codebook`]). Ids 64..255: first id + 8 c_gu + c_dn (codes 0..7); extended
    /// ids (family [`Family::Ext`]): 256 + 16 c_gu + c_dn (codes 0..11; ids with a code above 11 are not formats).
    Fmt2(Family),
}

impl Rows {
    /// (c_gu, c_dn) of fmt2 id `id` of the row starting at `first` (None: not an id of the row's scheme).
    fn rate_codes(self, first: i32, id: i32) -> Option<(usize, usize)> {
        let c = (id - first) as usize;
        match self {
            Rows::Fixed(_) => None,
            Rows::Fmt2(Family::Ext) => {
                (c % 16 < RATE_BITS.len() && c / 16 < RATE_BITS.len()).then_some((c / 16, c % 16))
            }
            Rows::Fmt2(_) => Some((c / FMT2_CODES, c % FMT2_CODES)),
        }
    }
}

/// The store's record formats: (first id, last id, rows). Everything format-specific derives from this table: the
/// record layout and size ([`Format::layout`], [`Format::bytes`]), the part codecs and with them the kernels' decode
/// dispatch ([`trellis_codecs`], [`metal_header`]), the bank of a layer ([`LayerBank`]).
pub const FORMATS: [(i32, i32, Rows); 10] = [
    (0, 0, Rows::Fixed(Kind::F16)),
    (1, 1, Rows::Fixed(Kind::Int8)),
    (2, 2, Rows::Fixed(Kind::Trellis { gu: Codec::free(4), dn: Codec::free(4) })),
    (3, 3, Rows::Fixed(Kind::Trellis { gu: Codec::free(6), dn: Codec::free(6) })),
    (4, 4, Rows::Fixed(Kind::Int4)),
    (5, 5, Rows::Fixed(Kind::Trellis { gu: Codec::free(3), dn: Codec::free(3) })),
    (6, 6, Rows::Fixed(Kind::Trellis { gu: Codec::free(2), dn: Codec::free(2) })),
    (64, 127, Rows::Fmt2(Family::Mul1)),
    (192, 255, Rows::Fmt2(Family::Inst3)),
    (256, 256 + 16 * 11 + 11, Rows::Fmt2(Family::Ext)),
];

/// The row of [`FORMATS`] holding id `id`: (first id, last id, rows).
fn row_of(id: i32) -> Option<(i32, i32, Rows)> {
    FORMATS.into_iter().find(|(a, b, _)| (*a..=*b).contains(&id))
}

/// A record format: the store's format id and what its records hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub id: i32,
    pub kind: Kind,
}

/// One trellis matrix of a record: `rows` x `segs * 128` weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisMat {
    pub rows: usize,
    pub segs: usize,
    pub codec: Codec,
    /// byte offsets inside the record
    pub vals: usize,
    pub scale: usize,
    pub sign: usize,
}

impl TrellisMat {
    pub fn cols(&self) -> usize {
        self.segs * 128
    }
    /// words per segment
    pub fn nw(&self) -> usize {
        self.codec.nw
    }
    /// value bytes (`vals .. scale`)
    pub fn val_bytes(&self) -> usize {
        self.rows * self.nw() * self.segs * 4
    }

    /// CPU reference decode of this matrix of record `rec`: the codebook values (fp16 bits, [rows][cols], column =
    /// segment * 128 + t) and the row scales; the weight is value * scale.
    pub fn decode(&self, rec: &[u8]) -> (Vec<u16>, Vec<f32>) {
        let (nw, segs, cols) = (self.nw(), self.segs, self.cols());
        let u32_at = |o: usize| u32::from_le_bytes(rec[o..o + 4].try_into().unwrap());
        let mut w = vec![0u16; self.rows * cols];
        for r in 0..self.rows {
            for s in 0..segs {
                // rows4: word w of segment s of row r at [r / 4][w][r % 4][s]
                let word = |wi: usize| u32_at(self.vals + 4 * (((r / 4 * nw + wi) * 4 + r % 4) * segs + s));
                for t in 0..128 {
                    w[r * cols + s * 128 + t] = self.codec.value(self.codec.state(word, t));
                }
            }
        }
        let scale = (0..self.rows).map(|r| f32::from_le_bytes(rec[self.scale + 4 * r..][..4].try_into().unwrap()));
        (w, scale.collect())
    }
}

impl Format {
    /// The format of id `id` in a store without a 3INST table (None: not a format of [`FORMATS`]).
    pub fn of(id: i32) -> Option<Format> {
        Format::of_table(id, &Inst3Table::DEFAULT)
    }

    /// The format of id `id` in a store with the 3INST table `t` (store.json `inst3`; None: not a format of
    /// [`FORMATS`]).
    pub fn of_table(id: i32, t: &Inst3Table) -> Option<Format> {
        let (first, _, rows) = row_of(id)?;
        let kind = match rows {
            Rows::Fixed(k) => k,
            Rows::Fmt2(f) => {
                let (cg, cd) = rows.rate_codes(first, id)?;
                Kind::Trellis { gu: Codec::tail(cg, t.codebook(f, cg)), dn: Codec::tail(cd, t.codebook(f, cd)) }
            }
        };
        Some(Format { id, kind })
    }

    /// Every format of [`FORMATS`] in a store without a 3INST table, in id order.
    pub fn all() -> impl Iterator<Item = Format> {
        FORMATS.into_iter().flat_map(|(a, b, _)| a..=b).filter_map(Format::of)
    }

    /// The part codecs (gate_up, down) of a trellis format (None: not a trellis format).
    pub fn codecs(self) -> Option<(Codec, Codec)> {
        match self.kind {
            Kind::Trellis { gu, dn } => Some((gu, dn)),
            _ => None,
        }
    }

    /// Byte layout of a trellis record: (gate_up, down). Each part: values u32 [rows/4][NW][4][segs] (rows4), f32 row
    /// scales [rows], i8 signs of the part's input; parts back to back, no padding.
    pub fn layout(self) -> Option<(TrellisMat, TrellisMat)> {
        let (cg, cd) = self.codecs()?;
        let mut o = 0;
        let mut mat = |rows: usize, segs: usize, nsign: usize, codec: Codec| {
            let vals = o;
            o += rows * codec.nw * segs * 4;
            let scale = o;
            o += rows * 4;
            let sign = o;
            o += nsign;
            TrellisMat { rows, segs, codec, vals, scale, sign }
        };
        Some((mat(1024, 16, 2048, cg), mat(2048, 4, 512, cd)))
    }

    /// Byte sizes of the four parts of a trellis record (gate_up values, gate_up scales + signs, down values, down
    /// scales + signs): store.json `parts["<id>"]`.
    pub fn part_bytes(self) -> Option<[usize; 4]> {
        let (g, d) = self.layout()?;
        Some([g.val_bytes(), g.rows * 4 + 2048, d.val_bytes(), d.rows * 4 + 512])
    }

    /// Bytes of one record.
    pub fn bytes(self) -> usize {
        // N weights: fp16; int8 + an fp16 scale per 128 inputs; 4-bit + an fp16 (scale, bias) per 64 inputs
        const N: usize = 1024 * 2048 + 2048 * 512;
        match self.kind {
            Kind::F16 => N * 2,
            Kind::Int8 => N + N / 128 * 2,
            Kind::Int4 => N / 2 + N / 64 * 4,
            Kind::Trellis { .. } => self.part_bytes().unwrap().iter().sum(),
        }
    }
}

/// Every part codec kind of the trellis formats ([`Codec::kind`]; 3INST ones with QTIP's constants): the
/// free-first-state codecs of formats 2, 3, 5, 6, then the tail-biting rate codes 0..11 in mul1, then in 3INST. A codec's position (by
/// kind) is its index in the per-expert maps and its case of `TRELLIS_SWITCH`; within one store a kind has one set of
/// 3INST constants (they follow from the rate code), so a store's kernels ([`metal_header`]) carry them.
pub fn trellis_codecs() -> &'static [Codec] {
    static CODECS: std::sync::LazyLock<Vec<Codec>> = std::sync::LazyLock::new(|| {
        let mut v: Vec<Codec> = [4, 6, 3, 2].map(Codec::free).to_vec();
        for cb in [Codebook::Mul1, Codebook::QTIP] {
            v.extend((0..RATE_BITS.len()).map(|c| Codec::tail(c, cb)));
        }
        v
    });
    &CODECS
}

/// Index of `c`'s kind in [`trellis_codecs`].
pub fn codec_index(c: Codec) -> usize {
    trellis_codecs().iter().position(|x| x.kind() == c.kind()).expect("codec of a format of the table")
}

/// Store-level features (store.json `requires`, a list of names) this engine implements. A store lists the features a
/// reader must implement to decode it correctly; an engine refuses a store that requires anything else, instead of
/// misreading it.
pub const STORE_FEATURES: [&str; 2] = ["inst3_consts", "ext_ids"];

/// Checks a store's `store.json` against its index and returns its 3INST table:
/// * the rows4 word order;
/// * `requires` (optional): every listed feature known ([`STORE_FEATURES`]);
/// * `inst3` (optional): `max_rate_code` (0..11) and `consts` {"<rate code>": [MULT, ADD, MASK, XOR]} (u32 each, rate
///   codes 0..11; nothing else); the constants must give finite fp16 halves for every state;
/// * every record format known ([`FORMATS`]);
/// * with fmt2 records `trellis.fmt2` = {"rate_bits": [`RATE_BITS`] (codes 0..7, 0..9 or all twelve; all twelve when a
///   record uses a code of 10 or 11), "tail_biting": true, "segment": 128}, and for every fmt2 format id in use `parts["<id>"]` = the four parts ([dtype, shape, bytes]) of
///   [`Format::part_bytes`]. (The parts of the older formats 0..6 are not checked: their listing predates this check.)
pub fn check_store_json(text: &[u8], index: &[IndexEntry]) -> Result<Inst3Table> {
    use crate::safetensors::{parse_json, Json};
    let j = parse_json(text, "store.json")?;
    let bad = |m: String| Err(Error(format!("store.json: {m}")));
    if !matches!(j.get("trellis_layout"), Some(Json::Str(s)) if s == "rows4") {
        return bad("the expert store is not in rows4 order (trellis_layout)".into());
    }
    match j.get("requires") {
        None => {}
        Some(Json::Arr(fs)) => {
            for f in fs {
                match f {
                    Json::Str(n) if STORE_FEATURES.contains(&n.as_str()) => {}
                    Json::Str(n) => {
                        return bad(format!(
                            "the store requires \"{n}\", which this engine does not support (update Micrinf)"
                        ))
                    }
                    _ => return bad("requires: expected a list of names".into()),
                }
            }
        }
        Some(_) => return bad("requires: expected a list of names".into()),
    }
    let table = match j.get("inst3") {
        None => Inst3Table::DEFAULT,
        Some(i) => inst3_table(i).or_else(|m| bad(format!("inst3: {m}")))?,
    };
    let mut ids: Vec<i32> = index.iter().map(|e| e.format).collect();
    ids.sort();
    ids.dedup();
    if let Some(id) = ids.iter().find(|&&id| Format::of_table(id, &table).is_none()) {
        return bad(format!("record format {id} is not supported by this engine (known: {})", known_formats()));
    }
    let nums = |v: Option<&Json>| -> Option<Vec<u64>> {
        match v? {
            Json::Arr(a) => a.iter().map(|x| if let Json::Num(n) = x { Some(*n) } else { None }).collect(),
            _ => None,
        }
    };
    let fmt2: Vec<i32> = ids.iter().copied().filter(|&id| matches!(row_of(id), Some((_, _, Rows::Fmt2(_))))).collect();
    if !fmt2.is_empty() {
        let f = j.get("trellis").and_then(|t| t.get("fmt2"));
        let rates: Vec<u64> = RATE_BITS.iter().map(|&n| n as u64).collect();
        // the codes 10 and 11 (1 and 1.25 bits) exist only in the extended ids
        let wide = fmt2.iter().any(|&id| {
            row_of(id).is_some_and(|(first, _, rows)| {
                rows.rate_codes(first, id).is_some_and(|(cg, cd)| cg.max(cd) >= RATE_LISTS[1])
            })
        });
        let ok = f.is_some_and(|f| {
            nums(f.get("rate_bits"))
                .is_some_and(|r| RATE_LISTS.iter().any(|&n| r[..] == rates[..n] && (!wide || n == RATE_BITS.len())))
                && matches!(f.get("tail_biting"), Some(Json::Bool(true)))
                && matches!(f.get("segment"), Some(Json::Num(128)))
        });
        if !ok {
            return bad(format!(
                "fmt2 records need trellis.fmt2 = {{\"rate_bits\": {:?}, \"tail_biting\": true, \"segment\": 128}}",
                &rates[..FMT2_CODES]
            ));
        }
    }
    for id in fmt2 {
        let want = Format::of_table(id, &table).unwrap().part_bytes().unwrap();
        let dtypes = ["uint32", "uint8", "uint32", "uint8"];
        let got: Option<Vec<(String, u64)>> = match j.get("parts").and_then(|p| p.get(&id.to_string())) {
            Some(Json::Arr(ps)) => ps
                .iter()
                .map(|p| match p {
                    Json::Arr(e) => match (e.first(), e.get(2)) {
                        (Some(Json::Str(d)), Some(Json::Num(b))) => Some((d.clone(), *b)),
                        _ => None,
                    },
                    _ => None,
                })
                .collect(),
            _ => None,
        };
        let expect: Vec<(String, u64)> = dtypes.iter().zip(want).map(|(d, b)| (d.to_string(), b as u64)).collect();
        if got.as_ref() != Some(&expect) {
            return bad(format!("parts[\"{id}\"] = {got:?}, expected the parts {expect:?}"));
        }
    }
    Ok(table)
}

/// A u32 of a constant list: a JSON integer, or a string of one (decimal or 0x hex).
fn json_u32(v: &crate::safetensors::Json) -> Option<u32> {
    use crate::safetensors::Json;
    match v {
        Json::Num(n) => u32::try_from(*n).ok(),
        Json::Str(s) => match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(h) => u32::from_str_radix(h, 16).ok(),
            None => s.parse().ok(),
        },
        _ => None,
    }
}

/// Four constants [MULT, ADD, MASK, XOR] (JSON list), checked: every state gives finite fp16 halves.
pub(crate) fn inst3_consts(v: &crate::safetensors::Json) -> std::result::Result<Inst3Consts, String> {
    use crate::safetensors::Json;
    let Json::Arr(a) = v else { return Err("constants: expected [MULT, ADD, MASK, XOR]".into()) };
    let k: Option<Vec<u32>> = a.iter().map(json_u32).collect();
    let Some(&[mult, add, mask, xor]) = k.as_deref() else {
        return Err("constants: expected four u32 [MULT, ADD, MASK, XOR]".into());
    };
    let k = Inst3Consts { mult, add, mask, xor };
    let inf = |h: u32| h & 0x7C00 == 0x7C00;
    if (0..1u32 << 16).map(|s| k.m(s)).any(|m| inf(m) || inf(m >> 16)) {
        return Err(format!("constants {:?} give non-finite fp16 values", [mult, add, mask, xor]));
    }
    Ok(k)
}

/// store.json `inst3` -> the table.
fn inst3_table(i: &crate::safetensors::Json) -> std::result::Result<Inst3Table, String> {
    use crate::safetensors::Json;
    let mut t = Inst3Table::DEFAULT;
    match i.get("max_rate_code") {
        None => {}
        Some(Json::Num(n)) if (*n as usize) < RATE_BITS.len() => t.max_rate_code = Some(*n as usize),
        Some(_) => return Err(format!("max_rate_code: expected 0..{}", RATE_BITS.len() - 1)),
    }
    match i.get("consts") {
        None => {}
        Some(Json::Obj(cs)) => {
            for (c, v) in cs {
                let code: usize =
                    c.parse().ok().filter(|&c| c < RATE_BITS.len()).ok_or(format!("consts: rate code {c:?}"))?;
                t.consts[code] = Some(inst3_consts(v).map_err(|m| format!("consts[\"{c}\"]: {m}"))?);
            }
        }
        Some(_) => return Err("consts: expected an object {rate code: [MULT, ADD, MASK, XOR]}".into()),
    }
    Ok(t)
}

/// The format ids of [`FORMATS`], for messages ("0-6, 64-127, 192-255").
pub fn known_formats() -> String {
    let mut r: Vec<(i32, i32)> = Vec::new();
    for &(a, b, rows) in &FORMATS {
        match r.last_mut() {
            Some(l) if l.1 + 1 == a && matches!(rows, Rows::Fixed(_)) => l.1 = b,
            _ => r.push((a, b)),
        }
    }
    r.iter().map(|&(a, b)| if a == b { a.to_string() } else { format!("{a}-{b}") }).collect::<Vec<_>>().join(", ")
}

/// i32 per expert of [`LayerBank::emap`]
pub const EMAP_STRIDE: usize = 4;

/// The part codecs used by the trellis records of `index` (all layers) in a store with the 3INST table `t`, in
/// [`trellis_codecs`] order (with the store's constants): the codec set to compile the expert kernels for
/// ([`metal_header`]).
pub fn codecs_of(index: &[IndexEntry], t: &Inst3Table) -> Vec<Codec> {
    let mut used: Vec<Option<Codec>> = vec![None; trellis_codecs().len()];
    for (g, d) in index.iter().filter_map(|e| Format::of_table(e.format, t)?.codecs()) {
        for c in [g, d] {
            let u = &mut used[codec_index(c)];
            assert!(u.is_none_or(|x| x == c), "one set of constants per codec kind");
            *u = Some(c);
        }
    }
    used.into_iter().flatten().collect()
}

/// Metal text of the format table and the bank layout, ahead of every kernel that reads a [`LayerBank`] (decode library
/// header, prefill library header), for the part codecs `codecs` (a subset of [`trellis_codecs`] in its order; the
/// kernels decode exactly these): `TRELLIS_SWITCH` with one case per codec (labelled with its index in
/// [`trellis_codecs`], as the banks' per-expert maps hold it), the per-expert map entry and the bank addressing, then the
/// codec type and its decode helpers (kernels/trellis.metal `kCodec`). Every case instantiates each kernel's decode
/// (compile time grows with the codecs: ~0.7 s for the 4 codecs of the published stores, several seconds for all 17),
/// so an engine compiles for its store's codecs ([`codecs_of`]); tests and tools compile for all.
/// Routed experts in the A1 canonical order (kernels/trellis.metal seg_exp; with the NAX twins kXCanA / kXCanB), or in the
/// half2 order of the pre-A1 engine on the ALU only (the trellis dense tensors keep the canonical order and kC8Can
/// either way; every expert kernel takes the same order at every row count, so passes stay bit-identical with decode
/// steps): MICRINF_A1_EXPERTS (1: canonical; default 0, half2: 3.8-bit tree passes R 2-8 1-2 ms faster, 12-16 rows
/// the same: the expert NAX tiles gave nothing in the tree passes)
pub fn a1_experts() -> bool {
    match A1_EXPERTS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("MICRINF_A1_EXPERTS").is_ok_and(|v| v == "1");
            A1_EXPERTS.store(on as u8, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}
static A1_EXPERTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
/// Sets [`a1_experts`] for libraries built from now on (tests: the canonical expert kernels and their NAX twins)
pub fn set_a1_experts(on: bool) {
    A1_EXPERTS.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

pub fn metal_header(codecs: &[Codec]) -> &'static str {
    type Memo = Vec<(Vec<Codec>, bool, &'static str)>;
    static MEMO: std::sync::Mutex<Memo> = std::sync::Mutex::new(Vec::new());
    let mut memo = MEMO.lock().unwrap();
    let a1e = a1_experts();
    if let Some((_, _, t)) = memo.iter().find(|(c, a, _)| c == codecs && *a == a1e) {
        return t;
    }
    let text: &'static str = Box::leak(header_text(codecs).into_boxed_str());
    memo.push((codecs.to_vec(), a1e, text));
    text
}

fn header_text(codecs: &[Codec]) -> String {
    assert!(!codecs.is_empty(), "no trellis codecs");
    let a1e = a1_experts() as u32;
    let mut cases = String::new();
    for (i, &c) in codecs.iter().enumerate() {
        let label = if i + 1 < codecs.len() { format!("case {}", codec_index(c)) } else { "default".to_string() };
        let bits = c.nb as f64 / 128.0;
        let what =
            if c.nw * 32 != c.nb { format!("{bits}-bit free first state") } else { format!("{bits}-bit tail-biting") };
        let cb = match c.cb {
            Codebook::Mul1 => "mul1".to_string(),
            Codebook::Inst3(k) => format!("3INST {:#x} {:#x} {:#x} {:#x}", k.mult, k.add, k.mask, k.xor),
        };
        cases += &format!(
            "  {label}: {{ using TC = {}; constexpr uint NW = TC::NW; __VA_ARGS__ }} break; /* {} {what}, {cb} */ \\\n",
            c.metal_type(),
            codec_index(c)
        );
    }
    format!(
        r"#define A1_EXPERTS {a1e}
// ---- trellis formats and bank layout (generated from store::FORMATS, src/store.rs; codecs: src/codec.rs)
// TRELLIS_SWITCH(f, code...): `code` with the part codec of index f as the type TC (TrellisCodec, kCodec) and its words
// per 128-value segment NW as compile-time constants (the last codec is the default case: callers only pass f >= 0 of
// the codecs compiled here).
#define TRELLIS_SWITCH(f, ...) switch (f) {{ \
{cases}  }}
// per-expert map entry of a projection's bank (store::LayerBank::emap / dmap, int [256][{EMAP_STRIDE}])
struct TrellisExpert {{
  int f;      // part codec index (TRELLIS_SWITCH), -1: no trellis record (computed elsewhere)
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
{}",
        crate::kernels::trellis::kCodec
    )
}

/// The routed experts of one layer for the fused expert kernels: every trellis record of the layer (any mix of
/// formats) in one gate_up and one down bank, slots in expert order, each bank located through its per-expert map
/// (`emap` for gate_up, `dmap` for down: the two parts of a record may have different codecs); the signs of the first
/// record as fp16.
pub struct LayerBank {
    pub layer: i32,
    /// gate_up values: slot i's [1024/4][NW][4][16] u32 at word 1024 * 16 * vo_i (`emap`)
    pub gv: Buffer,
    /// gate_up row scales [slots][1024] f32
    pub gs: Buffer,
    /// down values: slot i's [2048/4][NW][4][4] u32 at word 2048 * 4 * vo_i (`dmap`)
    pub dv: Buffer,
    /// down row scales [slots][2048] f32
    pub ds: Buffer,
    /// fp16 bits of the per-layer sign vectors (2048 gate_up input, 512 down input)
    pub sin: Buffer,
    pub sdn: Buffer,
    /// int32 [256][EMAP_STRIDE] per expert, gate_up bank: {part codec index f (-1: no trellis record), slot, vo, 0}
    /// (see [`metal_header`]'s `TrellisExpert`); also the trellis test of the prefill tile builder
    pub emap: Buffer,
    /// the same for the down bank
    pub dmap: Buffer,
    /// part codecs that occur in the gate_up and the down bank: bit f for [`codec_index`] f
    pub codecs: [u32; 2],
    /// experts of no trellis format (FP16 / INT4 / INT8 records: computed elsewhere)
    pub special: Vec<i32>,
}

/// Reads the records of `layer` into the bank buffers (~0.47 GB for a D4+ layer); see [`plan_layer_bank`].
pub fn load_layer_bank(
    gpu: &Gpu,
    index: &[IndexEntry],
    table: &Inst3Table,
    experts_bin: &File,
    layer: i32,
) -> Result<LayerBank> {
    let mut plan = Plan::new();
    let f = plan.add_file(experts_bin.try_clone()?, "experts.bin")?;
    let (bank, signs) = plan_layer_bank(gpu, index, table, &mut plan, f, layer)?;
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
    table: &Inst3Table,
    plan: &mut Plan,
    file: usize,
    layer: i32,
) -> Result<(LayerBank, BankSigns)> {
    let mut recs: Vec<&IndexEntry> = index.iter().filter(|e| e.layer == layer).collect();
    recs.sort_by_key(|e| e.expert);
    let mut special = Vec::new();
    // (record, format, slot, gate_up vo, down vo) of the trellis records
    let mut slots = Vec::new();
    let (mut vg, mut vd) = (0, 0);
    for e in recs {
        let format = Format::of_table(e.format, table).ok_or_else(|| {
            Error(format!(
                "L{} E{}: record format {} is not supported by this engine (known: {})",
                e.layer,
                e.expert,
                e.format,
                known_formats()
            ))
        })?;
        if e.size as usize != format.bytes() {
            return Err(Error(format!("L{} E{}: record size {} != {}", e.layer, e.expert, e.size, format.bytes())));
        }
        if !(0..256).contains(&e.expert) {
            return Err(Error(format!("L{} E{}: expert id out of range", e.layer, e.expert)));
        }
        match format.codecs() {
            Some((cg, cd)) => {
                slots.push((e, format, slots.len(), vg, vd));
                vg += cg.nw;
                vd += cd.nw;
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
    let [gv, gs, dv, ds] = [eb(vg * unit(g))?, eb(n * g.rows * 4)?, eb(vd * unit(d))?, eb(n * d.rows * 4)?];
    let mut signs = BankSigns { layer, experts: Vec::with_capacity(n), raw: vec![0u8; n * SIGNS] };
    let mut emap = vec![-1i32; 256 * EMAP_STRIDE];
    let mut dmap = vec![-1i32; 256 * EMAP_STRIDE];
    for &(e, format, slot, vg, vd) in &slots {
        let (gu, dn) = format.layout().unwrap();
        debug_assert!(gu.val_bytes() == gu.nw() * unit(g) && dn.val_bytes() == dn.nw() * unit(d) && gu.rows == g.rows);
        let at = e.expert as usize * EMAP_STRIDE..(e.expert as usize + 1) * EMAP_STRIDE;
        emap[at.clone()].copy_from_slice(&[codec_index(gu.codec) as i32, slot as i32, vg as i32, 0]);
        dmap[at].copy_from_slice(&[codec_index(dn.codec) as i32, slot as i32, vd as i32, 0]);
        signs.experts.push(e.expert);
        let o = e.offset;
        let sg = signs.raw.as_mut_ptr();
        // SAFETY: fresh buffers (not used by the GPU until the plan ran) and the sign vector (allocated in full above,
        // never reallocated), disjoint ranges inside them: a slot's values in a part's bank span its NW units from its
        // vo (the NW of the slots before it in that part) up to the next slot's vo (the last one up to the part's total,
        // the buffer size), its scales and signs are slot i of n; on an error return these destinations are freed with
        // the plan not started, and every caller then drops the plan (`?`)
        unsafe {
            plan.add(file, o + gu.vals as u64, gv.raw_ptr().add(vg * unit(g)), gu.val_bytes())?;
            plan.add(file, o + gu.scale as u64, gs.raw_ptr().add(slot * g.rows * 4), g.rows * 4)?;
            plan.add(file, o + dn.vals as u64, dv.raw_ptr().add(vd * unit(d)), dn.val_bytes())?;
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
        dmap: gpu.buffer_from(&dmap)?,
        codecs: [&emap, &dmap]
            .map(|m| m.iter().step_by(EMAP_STRIDE).filter(|&&f| f >= 0).fold(0, |bits, f| bits | 1u32 << f)),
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
        // record sizes of the published stores (index.npy), the CUDA engine's INT8 / INT4 layouts and the fmt2 examples
        // of the format spec (3INST ids: the layout of the mul1 id 128 lower; extended ids: 8/8 bits = 409)
        let bytes = [(0, 6291456), (1, 3194880), (2, 1686016), (3, 2472448), (4, 1769472), (5, 1292800), (6, 899584)];
        let fmt2 = [(73, 801280), (91, 1194496), (109, 1587712), (127, 2374144), (64, 604672)];
        let ext = fmt2.map(|(i, b)| (256 + 16 * ((i - 64) / 8) + (i - 64) % 8, b));
        for (id, b) in bytes.into_iter().chain(fmt2).chain(fmt2.map(|(i, b)| (i + 128, b))).chain(ext) {
            assert_eq!(Format::of(id).unwrap().bytes(), b, "format {id}");
        }
        assert_eq!(Format::of(409).unwrap().bytes(), 3_160_576);
        for id in [-1, 7, 8, 63, 128, 174, 191, 268, 271, 256 + 16 * 12, 444, 511, 512] {
            assert_eq!(Format::of(id), None, "format {id}");
        }
        // the 1-bit and 1.25-bit parts (rate codes 10 and 11): the two smallest records of the extended ids
        assert_eq!([426, 443].map(|id| Format::of(id).unwrap().bytes()), [408_064, 506_368]);
        assert_eq!(known_formats(), "0-6, 64-127, 192-255, 256-443");
        assert_eq!(Format::all().count(), 7 + 64 + 64 + 144);
        // part codecs: rate codes from the id; 3INST ids: 3INST up to 3.5 bits (rate code 4), mul1 from 4 bits on,
        // unless the store's table says otherwise; extended ids: 3INST up to 8 bits
        let parts = |id: i32| Format::of(id).unwrap().codecs().unwrap();
        let (tail, mul1, qtip) = (Codec::tail, Codebook::Mul1, Codebook::QTIP);
        assert_eq!(parts(64 + 8 * 2 + 4), (tail(2, mul1), tail(4, mul1)));
        assert_eq!(parts(126), (tail(7, mul1), tail(6, mul1)));
        assert_eq!(parts(6), (Codec::free(2), Codec::free(2)));
        assert_eq!(parts(192 + 8 * 2 + 4).1.cb, qtip);
        assert_eq!(parts(192 + 8 * 4 + 5), (tail(4, qtip), tail(5, mul1)));
        assert_eq!(parts(192 + 8 * 5 + 5), parts(64 + 8 * 5 + 5));
        assert_eq!(parts(256 + 16 * 8 + 5), (tail(8, qtip), tail(5, qtip)));
        let mut t = Inst3Table { max_rate_code: Some(7), ..Inst3Table::DEFAULT };
        t.consts[..8].fill(Some(Inst3Consts::C5));
        t.consts[8..].fill(Some(Inst3Consts::C8));
        let c5 = Codebook::Inst3(Inst3Consts::C5);
        let tparts = |id: i32| Format::of_table(id, &t).unwrap().codecs().unwrap();
        assert_eq!(tparts(192 + 8 * 7 + 6), (tail(7, c5), tail(6, c5)));
        assert_eq!(tparts(256 + 16 * 9 + 1), (tail(9, mul1), tail(1, c5)));
        assert_eq!(tparts(64 + 8 * 2 + 4), parts(64 + 8 * 2 + 4));
        // codec kinds: formats 2, 3, 5, 6 keep 0..3, the mul1 tail-biting rates 4..15, 3INST 16..27 (the bank maps' bit
        // masks are u32: at most 32 kinds)
        let cs = trellis_codecs();
        assert_eq!(cs.len(), 28);
        assert!(cs.len() <= 32);
        assert_eq!(codec_index(tail(7, mul1)), 11);
        assert_eq!(codec_index(tail(7, c5)), 23);
        assert_eq!(codec_index(tail(11, c5)), 27);
        assert_eq!([2, 3, 5, 6].map(|id| codec_index(parts(id).0)), [0, 1, 2, 3]);
        for f in Format::all() {
            let Some((gu, dn)) = f.layout() else { continue };
            assert_eq!((gu.vals, gu.scale - gu.vals, dn.vals - gu.sign), (0, gu.val_bytes(), 2048));
            assert_eq!(dn.scale - dn.vals, dn.val_bytes());
            assert_eq!(f.bytes(), dn.sign + 512);
        }
        let h = metal_header(cs);
        assert!(std::ptr::eq(h, metal_header(cs)), "memoized");
        for (i, c) in cs.iter().enumerate() {
            let label = if i + 1 < cs.len() { format!("case {i}") } else { "default".into() };
            let case = format!("{label}: {{ using TC = {};", c.metal_type());
            assert!(h.contains(&case), "{case}");
        }
        assert!(h.contains("TrellisCodec<256, 8, 1, 0x5517c72u, 0x3d45aa4u, 0x8fff8fffu, 0x3b603b60u>"), "{h}");
        // a store's codec set: cases labelled with the global codec index, the last one the default
        let idx = |e: i32, format: i32| IndexEntry { layer: 0, expert: e, format, offset: 0, size: 0 };
        let set =
            codecs_of(&[idx(0, 126), idx(1, 2), idx(2, 0), idx(3, 109), idx(4, 192 + 8 * 6 + 1)], &Inst3Table::DEFAULT);
        assert_eq!(set, [Codec::free(4), tail(5, mul1), tail(6, mul1), tail(7, mul1), tail(1, qtip)]);
        let h = metal_header(&set);
        let ids: Vec<usize> = set.iter().map(|&c| codec_index(c)).collect();
        assert!(
            h.contains(&format!("case {}: {{ using TC = TrellisCodec<640, 20, 0, 0x0u, 0x0u, 0x0u, 0x0u>;", ids[2])),
            "{h}"
        );
        assert!(h.contains("default: { using TC = TrellisCodec<256, 8, 1, 0x5517c72u,"));
        assert_eq!(h.matches("using TC =").count(), 5);
        // with the store's table: its constants in the codec set, mixed with extended ids
        let set = codecs_of(&[idx(0, 192 + 8 * 7 + 6), idx(1, 256 + 16 * 9 + 6), idx(2, 192 + 8 * 6 + 6)], &t);
        assert_eq!(set, [tail(9, mul1), tail(6, c5), tail(7, c5)]);
        assert!(metal_header(&set).contains(
            "default: { using TC = TrellisCodec<768, 24, 1, 0x37ce459fu, 0x34eebb87u, 0x8fff9fffu, 0x30e52248u>;"
        ));
    }

    /// The kernels' assumptions about every codec (TrellisCodec of kernels/trellis.metal, mirrored here): seg_dot's
    /// groups start on word boundaries and their windows stay inside WPG + 1 words; kGroupedNax2's blocks of 16 states
    /// fit NWB words after the block's pre-shift and every quad of states fits its 64-bit word pair.
    #[test]
    fn codec_kernel_windows() {
        for &c in trellis_codecs() {
            assert!(c.nb.is_multiple_of(32) && c.nw * 32 >= c.nb, "{c:?}");
            let gb = c.group_blocks();
            let wpg = gb * c.nb / 512;
            assert_eq!(gb * c.nb, wpg * 512);
            assert_eq!(c.offset(8 * gb), wpg * 32, "{c:?}: group start");
            assert!(c.offset(8 * gb - 1) + 16 <= (wpg + 1) * 32);
            // the walk reads words 0 ..= 16 / gb * wpg = nb / 32 (< 2 nw: one wrap at most)
            assert!(c.nb / 32 < 2 * c.nw);
            let bb = c.nb / 8;
            let bsh = match bb {
                _ if bb % 32 == 0 => 0,
                _ if bb % 16 == 0 => 16,
                _ if bb % 8 == 0 => 24,
                _ => 28,
            };
            let nwb = (bsh + bb - c.nb / 128 + 16).div_ceil(32);
            assert!((0..8).all(|kq| (kq * bb) % 32 <= bsh), "{c:?}: block shift");
            assert!(
                bb.is_multiple_of(4) && bsh + 4 > (0..8).map(|kq| (kq * bb) % 32).max().unwrap(),
                "{c:?}: bsh is tight"
            );
            // the quarters of kCanLib (kXCanA / kXCanB): quarter j starts at bit j nb / 4, its 32 windows fit NQ words
            // after the pre-shift (raw words 0 ..= NQ read cyclically)
            let nq = (c.nb / 4 - c.nb / 128 + 16).div_ceil(32);
            for j in 0..4 {
                let sh = (j * c.nb / 4) % 32;
                assert_eq!(c.offset(32 * j), j * c.nb / 4, "{c:?}: quarter start");
                assert!(c.offset(31) + 16 <= nq * 32, "{c:?}: quarter words");
                assert!((0..32).all(|u| c.offset(u) % 32 <= 16 || c.offset(u) / 32 + 1 < nq), "{c:?}: quarter window");
                assert!(sh % 8 == 0 && (j * c.nb / 4) / 32 + nq < 2 * c.nw, "{c:?}: quarter shift {sh}");
            }
            for t in 0..16 {
                // a block of 16 states starting at state 16 kq: offsets relative to its start are the first block's
                assert!((0..8).all(|kq| c.offset(16 * kq + t) == kq * bb + c.offset(t)));
                assert!(bsh + c.offset(t) + 16 <= nwb * 32);
            }
            for f in 0..4 {
                // a quad of states from one 64-bit word pair, or (7-bit steps) each state from its own word pair
                let bq = c.offset(4 * f);
                if bq % 32 + c.offset(4 * f + 3) - bq + 16 <= 64 {
                    assert!(bq / 32 + 1 < nwb.max(2), "{c:?}: quad {f} word pair");
                } else {
                    assert_eq!(c.nb, 896, "{c:?}: quad {f} window");
                    assert!((0..4).all(|e| (c.offset(4 * f + e) % 32 <= 16) || c.offset(4 * f + e) / 32 + 1 < nwb));
                }
            }
            // the last block's words (block 7 of a segment) wrap at most once
            assert!((7 * bb) / 32 + nwb - 1 < 2 * c.nw);
        }
    }

    #[test]
    fn store_json() {
        let idx = |format: i32| IndexEntry { layer: 0, expert: 0, format, offset: 0, size: 0 };
        let parts = |id: i32| {
            let b = Format::of(id).unwrap().part_bytes().unwrap();
            format!(
                r#""{id}": [["uint32", [256, 1, 4, 16], {}], ["uint8", [1], {}], ["uint32", [1], {}], ["uint8", [1], {}]]"#,
                b[0], b[1], b[2], b[3]
            )
        };
        let fmt2 = r#""trellis": {"codebook": "mul1", "fmt2": {"rate_bits": [192, 256, 320, 384, 448, 512, 640, 768], "tail_biting": true, "segment": 128}}"#;
        let js = |body: &str| format!(r#"{{"trellis_layout": "rows4", "alignment": 4096, {body}}}"#);
        let ok =
            |t: &str, ids: &[i32]| check_store_json(t.as_bytes(), &ids.iter().map(|&f| idx(f)).collect::<Vec<_>>());
        // published stores: only the layout is checked
        assert_eq!(ok(&js(r#""parts": {"2": "anything"}"#), &[0, 2, 3, 5, 6]).unwrap(), Inst3Table::DEFAULT);
        assert!(ok(r#"{"trellis_layout": "rows"}"#, &[2]).unwrap_err().0.contains("rows4"));
        let all = format!(r#"{fmt2}, "parts": {{{}, {}, {}, {}}}"#, parts(109), parts(126), parts(210), parts(409));
        assert!(ok(&js(&all), &[2, 6, 109, 126, 210, 409]).is_ok());
        // the ten- and twelve-rate lists are accepted too; the codes 10 and 11 need the twelve
        let all10 = all.replace("640, 768]", "640, 768, 896, 1024]");
        assert!(ok(&js(&all10), &[2, 6, 109, 409]).is_ok());
        let fmt2_12 = fmt2.replace("640, 768]", "640, 768, 896, 1024, 128, 160]");
        let all12 = format!(
            r#"{fmt2_12}, "parts": {{{}, {}, {}, {}, {}, {}}}"#,
            parts(109),
            parts(126),
            parts(210),
            parts(409),
            parts(443),
            parts(266)
        );
        assert!(ok(&js(&all12), &[2, 6, 109, 409, 443, 266]).is_ok());
        let e = ok(&js(&all12.replace(", 128, 160]", "]")), &[443]).unwrap_err().0;
        assert!(e.contains("trellis.fmt2"), "{e}");
        assert!(ok(&js(&all12.replace(", 128, 160]", "]")), &[409]).is_ok());
        assert!(ok(&js(&all.replace("640, 768]", "640, 768, 896]")), &[109]).unwrap_err().0.contains("trellis.fmt2"));
        // unknown formats, missing fmt2 parameters, a wrong part size, missing parts
        for id in [7, 8, 128, 174, 268, 444] {
            let e = ok(&js(&all), &[2, id]).unwrap_err().0;
            assert!(
                e.contains(&format!("format {id} is not supported"))
                    && e.contains("known: 0-6, 64-127, 192-255, 256-443"),
                "{e}"
            );
        }
        let no_fmt2 = format!(r#""parts": {{{}}}"#, parts(109));
        assert!(ok(&js(&no_fmt2), &[109]).unwrap_err().0.contains("trellis.fmt2"));
        let wrong = all.replace(&parts(109), &parts(109).replace("uint8", "int8"));
        assert!(ok(&js(&wrong), &[109]).unwrap_err().0.contains("parts[\"109\"]"));
        assert!(ok(&js(&all), &[110]).unwrap_err().0.contains("parts[\"110\"]"));
        assert!(ok(&js(fmt2), &[126]).unwrap_err().0.contains("parts[\"126\"]"));
        // the 3INST table: max rate code, constants per rate code (integers or hex strings), QTIP's where absent
        let c5 = "[936265119, 888060807, 2415894527, 820322888]";
        let c8 = r#"["0x1183A20B", "3955853116", "0x9FFF9FFF", 545596238]"#;
        let inst3 = format!(
            r#"{all}, "inst3": {{"rule": "x", "max_rate_code": 7, "consts": {{"0": {c5}, "5": {c5}, "9": {c8}}}}}"#
        );
        let t = ok(&js(&inst3), &[210]).unwrap();
        assert_eq!(t.max_rate_code, Some(7));
        assert_eq!((t.consts[0], t.consts[5], t.consts[1]), (Some(Inst3Consts::C5), Some(Inst3Consts::C5), None));
        assert_eq!(t.consts[9], Some(Inst3Consts::C8));
        for (bad, what) in [
            (r#""max_rate_code": 12"#, "max_rate_code"),
            (r#""consts": {"12": [1, 2, 3, 4]}"#, "rate code"),
            (r#""consts": {"1": [1, 2, 3]}"#, "four u32"),
            (r#""consts": {"1": [1, 2, 3, 4294967296]}"#, "four u32"),
            (r#""consts": {"1": [1, 0, 4294967295, 0]}"#, "non-finite"),
            (r#""consts": [1, 2, 3, 4]"#, "object"),
        ] {
            let e = ok(&js(&format!(r#"{all}, "inst3": {{{bad}}}"#)), &[210]).unwrap_err().0;
            assert!(e.contains("inst3") && e.contains(what), "{e}");
        }
        // store features: known ones pass, others refuse the store
        assert!(ok(&js(&format!(r#"{all}, "requires": ["inst3_consts", "ext_ids"]"#)), &[210]).is_ok());
        let e = ok(&js(&format!(r#"{all}, "requires": ["inst3_consts", "c9"]"#)), &[210]).unwrap_err().0;
        assert!(e.contains("requires \"c9\""), "{e}");
        assert!(ok(&js(&format!(r#"{all}, "requires": "inst3_consts""#)), &[210]).is_err());
    }
}
