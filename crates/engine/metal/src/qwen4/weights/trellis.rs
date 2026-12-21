//! Trellis dense tensors. Version 2 uses C8 projections and a C5 first-stage head. Version 3 selects the
//! codec per tensor (C5 at 3, 4, 5 or 6 bits and C8 at 7 or 8 bits; the stage-1 head `s1` at 3 or 4 bits). The
//! embedding words may be stored in
//! a separate row-addressable file. Scales and signs remain in the dense file.
use std::collections::BTreeMap;

use crate::device::gpu::{Error, Result};
use crate::qwen4::weights::codec::{Codebook, Codec, Inst3Consts, RATE_BITS};
use crate::weights::npy::{f16_to_f32, f32_to_f16};
use micrinf_engine_common::format::safetensors::{parse_json, Json, SafeTensors};

/// Original table version. The mixed-rate extension is version 3.
pub const VERSION: u64 = 2;

/// Word order of a tensor's streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// [rows / 4][NW][4][segs]: the GEMV / GEMM layout
    Rows4,
    /// [rows][segs][NW]: one row contiguous (row lookups: embedding, lm_head rescoring rows)
    Rows1,
}

/// What a trellis tensor of the file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tag {
    /// C8 projection or lookup (896 or 1024 bits per segment)
    C8,
    /// Mixed-rate v3 projections and rescoring rows.
    C5,
    /// the lm_head stage-1 copy (C5 constants, 512 bits per segment, or 384 in the version 3 table; rows4)
    S1,
}

impl Tag {
    pub fn name(self) -> &'static str {
        match self {
            Tag::C8 => "c8",
            Tag::C5 => "c5",
            Tag::S1 => "s1",
        }
    }
    /// Default codec for the tag. Mixed-rate tensors use their validated per-entry codec.
    pub const fn codec(self) -> Codec {
        match self {
            Tag::C8 => Codec::tail(9, Codebook::Inst3(Inst3Consts::C8)),
            Tag::C5 => Codec::tail(6, Codebook::Inst3(Inst3Consts::C5)),
            Tag::S1 => Codec::tail(5, Codebook::Inst3(Inst3Consts::C5)),
        }
    }
}

/// The C8 codebook: the value (fp16 bits) of every state.
pub fn c8_values() -> &'static [u16] {
    static T: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let c = Tag::C8.codec();
        (0..1u32 << 16).map(|s| c.value(s)).collect()
    })
}

/// One trellis tensor of a safetensors file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TTensor {
    pub base: String,
    pub tag: Tag,
    pub rows: usize,
    pub cols: usize,
    pub layout: Layout,
    pub codec: Codec,
}

impl TTensor {
    /// Segments per row.
    pub fn segs(&self) -> usize {
        self.cols / 128
    }
    /// Key of the words / scales / signs tensor.
    pub fn key(&self, what: &str) -> String {
        format!("{}.{}_{what}", self.base, self.tag.name())
    }
    /// Index of word `w` of segment `g` of row `r` in the words tensor.
    pub fn word_index(&self, r: usize, g: usize, w: usize) -> usize {
        let (nw, segs) = (self.codec.nw, self.segs());
        match self.layout {
            Layout::Rows4 => ((r / 4 * nw + w) * 4 + r % 4) * segs + g,
            Layout::Rows1 => (r * segs + g) * nw + w,
        }
    }
    /// Bytes of the words tensor.
    pub fn word_bytes(&self) -> usize {
        self.rows * self.segs() * self.codec.nw * 4
    }

    /// CPU reference: the codebook values (fp16 bits, [cols], column = segment * 128 + t) of row `r` of the words
    /// `words` (the whole words tensor, or for rows1 just the row's words with `r` = 0).
    pub fn row_values(&self, words: &[u32], r: usize) -> Vec<u16> {
        let mut out = vec![0u16; self.cols];
        if self.codec == Tag::C8.codec() {
            // 8-bit steps: state t = the 16-bit window at byte t of the cyclic stream; values from a table
            let lut = c8_values();
            let mut b = [0u8; 128];
            for g in 0..self.segs() {
                for (w, c) in b.chunks_exact_mut(4).enumerate() {
                    c.copy_from_slice(&words[self.word_index(r, g, w)].to_le_bytes());
                }
                for (t, o) in out[g * 128..(g + 1) * 128].iter_mut().enumerate() {
                    *o = lut[b[t] as usize | (b[(t + 1) & 127] as usize) << 8];
                }
            }
            return out;
        }
        for g in 0..self.segs() {
            let st =
                self.codec.states(&(0..self.codec.nw).map(|w| words[self.word_index(r, g, w)]).collect::<Vec<_>>());
            for t in 0..128 {
                out[g * 128 + t] = self.codec.value(st[t]);
            }
        }
        out
    }
}

/// Keys of a tensor `<base>` with tag `<tag>` (`c5` or `c8`: the tensor itself; `s1`: the lm_head stage-1 copy):
/// * `<base>.<tag>_words` U32, rows4 [rows / 4, NW, 4, cols / 128] (the expert part layout: word w of segment g of
///   row r at `((r / 4 * NW + w) * 4 + r % 4) * segs + g`) or rows1 [rows, cols / 128, NW] (row-contiguous);
/// * `<base>.<tag>_scales` F32 [rows];
/// * `<base>.<tag>_signs` I8 [cols] (+-1).
///
/// The file's safetensors metadata `fmt2_c8` (a JSON string) lists every trellis tensor of the file
/// (`{"version": 2, "consts": [C8], "segment": 128, "tail_biting": true, "tensors": {"<base>.<tag>": {"rate_bits",
/// "layout", optional "consts"}}}`); [`C8Table::parse`] checks it against the tensors and refuses anything this
/// engine does not implement (another version, rate or constant set). A tensor with `<base>.c8_words` is a C8 tensor:
/// its INT8 keys are never read.
///
/// Decode: W = (CB[state] * scale[:, None]) @ (H diag(signs)), H the unnormalized Sylvester Hadamard of size cols. The
/// engine computes y = W x as y_r = scale_r * sum_c CB[state_rc] x'_c with x' = H (signs * x) (once per input and
/// tensor); an embedding row t is e = signs * H (CB[states of row t] * scale_t).
///
/// The trellis tensors of a safetensors file (its `fmt2_c8` table, checked against the tensors), keyed
/// `<base>.<tag>`.
#[derive(Clone, Debug, Default)]
pub struct C8Table {
    pub ssd_embed: bool,
    pub tensors: BTreeMap<String, TTensor>,
    /// `signs_shared_with` hints: follower key -> owner key (checked: same columns, byte-identical signs; one x'
    /// serves both)
    pub shared: BTreeMap<String, String>,
}

impl C8Table {
    /// The table of `st` (None: the file has no trellis tensors). Errors: a table this engine does not implement, a
    /// listed tensor missing or of the wrong shape, a trellis tensor the table does not list.
    pub fn parse(st: &SafeTensors) -> Result<Option<C8Table>> {
        let words: Vec<&String> = st
            .tensors
            .keys()
            .filter(|k| k.ends_with(".c8_words") || k.ends_with(".c5_words") || k.ends_with(".s1_words"))
            .collect();
        let Some(text) = st.metadata.get("fmt2_c8") else {
            if let Some(k) = words.first() {
                return Err(Error(format!("{k}: trellis tensors without the fmt2_c8 table (metadata)")));
            }
            return Ok(None);
        };
        let bad = |m: String| Err(Error(format!("fmt2_c8: {m}")));
        let j = parse_json(text.as_bytes(), "fmt2_c8")?;
        let mixed = matches!(j.get("version"), Some(Json::Num(3)));
        match j.get("version") {
            Some(Json::Num(VERSION | 3)) => {}
            Some(Json::Num(v)) => return bad(format!("version {v} is not supported by this engine (update Micrinf)")),
            _ => return bad("no version".into()),
        }
        if !matches!(j.get("segment"), Some(Json::Num(128))) || !matches!(j.get("tail_biting"), Some(Json::Bool(true)))
        {
            return bad("expected \"segment\": 128, \"tail_biting\": true".into());
        }
        let consts = |v: Option<&Json>| -> Result<Option<Inst3Consts>> {
            v.map(|v| crate::qwen4::weights::store::inst3_consts(v).map_err(|m| Error(format!("fmt2_c8: {m}"))))
                .transpose()
        };
        let top = consts(j.get("consts"))?;
        let Some(Json::Obj(ts)) = j.get("tensors") else { return bad("no tensors".into()) };
        let mut table = C8Table::default();
        for (key, e) in ts {
            let (base, tag) = match key.rsplit_once('.') {
                Some((b, "c8")) => (b, Tag::C8),
                Some((b, "c5")) if mixed => (b, Tag::C5),
                Some((b, "s1")) => (b, Tag::S1),
                _ => return bad(format!("tensor {key:?}: unsupported trellis tag")),
            };
            let k = consts(e.get("consts"))?.or(if mixed { None } else { top });
            let rate = match e.get("rate_bits") {
                Some(Json::Num(n)) => *n as usize,
                _ => 0,
            };
            // the version 3 pairs of (tag, bits per segment): c5 at 384 .. 768, c8 at 896 (and 1024), s1 at 384 and 512
            let codec = match (tag, rate) {
                (Tag::C5, 384 | 512 | 640 | 768) | (Tag::C8, 896) | (Tag::S1, 384) if mixed => {
                    Codec::tail(RATE_BITS.iter().position(|&n| n == rate).unwrap(), tag.codec().cb)
                }
                _ => tag.codec(),
            };
            if rate != codec.nb || k.map(Codebook::Inst3) != Some(codec.cb) {
                return bad(format!(
                    "{key}: {rate} bits per segment with constants {k:?}: this engine reads {} tensors of {} bits with \
                     {:?} only",
                    tag.name(),
                    codec.nb,
                    codec.cb
                ));
            }
            let layout = match e.get("layout") {
                Some(Json::Str(s)) if s == "rows4" => Layout::Rows4,
                Some(Json::Str(s)) if s == "rows1" && tag != Tag::S1 => Layout::Rows1,
                _ => return bad(format!("{key}: layout must be rows4 (or rows1 for a c5 or c8 tensor)")),
            };
            let mut t = TTensor { base: base.to_string(), tag, rows: 0, cols: 0, layout, codec };
            let info = |what: &str| st.info(&t.key(what)).map_err(|e| Error(format!("fmt2_c8: {key}: {}", e.0)));
            let (si, gi) = (info("scales")?, info("signs")?);
            let external = match e.get("storage") {
                None => false,
                Some(Json::Str(v))
                    if v == "ssd"
                        && mixed
                        && key == "model.embed_tokens.c8"
                        && rate == 1024
                        && layout == Layout::Rows1
                        && matches!(e.get("file"),Some(Json::Str(p)) if p=="embed-c8b/embed-c8b.bin")
                        && matches!(e.get("data_offset"), Some(Json::Num(4096)))
                        && matches!(e.get("row_bytes"), Some(Json::Num(n)) if Some(&(*n as usize))==gi.shape.first())
                        && !st.tensors.contains_key(&t.key("words")) =>
                {
                    true
                }
                _ => return bad(format!("{key}: invalid storage descriptor")),
            };
            let wi = if external { None } else { Some(info("words")?) };
            let (rows, cols) = (si.shape.first().copied().unwrap_or(0), gi.shape.first().copied().unwrap_or(0));
            (t.rows, t.cols) = (rows, cols);
            let nw = codec.nw;
            let wshape = match layout {
                Layout::Rows4 => vec![rows / 4, nw, 4, cols / 128],
                Layout::Rows1 => vec![rows, cols / 128, nw],
            };
            let ok = rows > 0
                && cols.is_power_of_two()
                && cols >= 128
                && (layout == Layout::Rows1 || rows.is_multiple_of(4))
                && match wi {
                    Some(wi) => wi.dtype == "U32" && wi.shape == wshape && wi.end - wi.begin == t.word_bytes() as u64,
                    None => external,
                }
                && (si.dtype.as_str(), &si.shape[..]) == ("F32", &[rows][..])
                && si.end - si.begin == rows as u64 * 4
                && (gi.dtype.as_str(), &gi.shape[..]) == ("I8", &[cols][..])
                && gi.end - gi.begin == cols as u64;
            if !ok {
                return bad(format!(
                    "{key}: expected words U32 {wshape:?}, scales F32 [rows], signs I8 [cols] (cols a power of two \
                     >= 128, rows4: rows % 4 == 0); got words {} {:?}, scales {} {:?}, signs {} {:?}",
                    wi.map_or("ssd", |w| w.dtype.as_str()),
                    wi.map(|w| &w.shape),
                    si.dtype,
                    si.shape,
                    gi.dtype,
                    gi.shape
                ));
            }
            table.ssd_embed |= external;
            if tag != Tag::S1 && table.projection(base).is_some() {
                return bad(format!("{base}: duplicate projection"));
            }
            if let Some(o) = e.get("signs_shared_with") {
                let Json::Str(o) = o else { return bad(format!("{key}: signs_shared_with must be a string")) };
                table.shared.insert(key.clone(), o.clone());
            }
            table.tensors.insert(key.clone(), t);
        }
        for (f, o) in &table.shared {
            let (Some(tf), Some(to)) = (table.tensors.get(f), table.tensors.get(o)) else {
                return bad(format!("{f}: signs_shared_with {o:?} is not a tensor of the table"));
            };
            let read = |t: &TTensor| -> Result<Vec<u8>> {
                let i = st.info(&t.key("signs"))?;
                let mut v = vec![0u8; (i.end - i.begin) as usize];
                std::os::unix::fs::FileExt::read_exact_at(&st.file, &mut v, i.begin)?;
                Ok(v)
            };
            if tf.cols != to.cols || read(tf)? != read(to)? {
                return bad(format!("{f}: signs differ from those of {o} (signs_shared_with)"));
            }
        }
        if let Some(k) = words.iter().find(|k| {
            let key = k.strip_suffix("_words").unwrap();
            !table.tensors.contains_key(key)
        }) {
            return bad(format!("{k} is not listed in the table"));
        }
        Ok(Some(table))
    }

    /// The tensor `<base>` with tag `tag`.
    pub fn get(&self, base: &str, tag: Tag) -> Option<&TTensor> {
        self.tensors.get(&format!("{base}.{}", tag.name()))
    }
    pub fn projection(&self, base: &str) -> Option<&TTensor> {
        self.get(base, Tag::C8).or_else(|| self.get(base, Tag::C5))
    }
    /// Whether tensors `a` and `b` (bases) of kind `tag` share their signs (a `signs_shared_with` hint either way):
    /// one x' serves both.
    pub fn signs_shared(&self, a: &str, b: &str, tag: Tag) -> bool {
        let (ka, kb) = (format!("{a}.{}", tag.name()), format!("{b}.{}", tag.name()));
        self.shared.get(&kb) == Some(&ka) || self.shared.get(&ka) == Some(&kb)
    }
}

/// Metal header of the trellis dense kernels (kernels/dense.metal, after the trellis and engine headers): the codec types
/// C8C ([`Tag::C8`]) and S1C ([`Tag::S1`]), then trellis_fwht_header.
pub fn header() -> &'static str {
    static H: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| format!("{}{}", header_prefill(), crate::kernels::trellis_segment_dot_lib));
    &H
}

/// The part of [`header`] the prefill library takes (codec types, rotation, input functors; after its trellis and
/// engine headers).
pub fn header_prefill() -> &'static str {
    static H: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            r#"using C8C = {};
using S1C = {};
using Dense3 = {};
using Dense5 = {};
using Dense6 = {};
using Dense7 = {};
// Older callers select C8 with 0 and S1 with 1. New callers pass bits per weight.
template<uint B> using DenseCodec =
    metal::conditional_t<B == 3, Dense3,
    metal::conditional_t<B == 5, Dense5,
    metal::conditional_t<B == 6, Dense6,
    metal::conditional_t<B == 7, Dense7,
    metal::conditional_t<B == 1 || B == 4, S1C, C8C>>>>>;
{}"#,
            Tag::C8.codec().metal_type(),
            Tag::S1.codec().metal_type(),
            Codec::tail(3, Tag::C5.codec().cb).metal_type(),
            Tag::C5.codec().metal_type(),
            Codec::tail(7, Tag::C5.codec().cb).metal_type(),
            Codec::tail(8, Tag::C8.codec().cb).metal_type(),
            crate::kernels::trellis_fwht_header
        )
    });
    &H
}

/// The unnormalized fast Walsh-Hadamard transform in place (Sylvester order: H[i][j] = (-1)^popcount(i & j)), f32,
/// butterflies of span 1, 2, 4, ... (a + b, a - b): the kernels' order, so the results are bit-identical.
pub fn fwht(v: &mut [f32]) {
    let n = v.len();
    assert!(n.is_power_of_two());
    let mut len = 1;
    while len < n {
        for i in (0..n).step_by(2 * len) {
            for j in i..i + len {
                let (a, b) = (v[j], v[j + len]);
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
        len *= 2;
    }
}

/// x' = H (signs * x) in f32 (the GEMV input of a trellis tensor): x fp16 bits, signs +-1.
pub fn rotate(x: &[u16], signs: &[i8]) -> Vec<f32> {
    let mut v: Vec<f32> = x.iter().zip(signs).map(|(&x, &s)| f16_to_f32(x) * s as f32).collect();
    fwht(&mut v);
    v
}

/// An embedding row from its codebook values (fp16 bits) and scale: e = signs * H (value * scale) in f32, rounded to
/// fp16.
pub fn embed_row(values: &[u16], scale: f32, signs: &[i8], out: &mut [u16]) {
    let mut v: Vec<f32> = values.iter().map(|&x| f16_to_f32(x) * scale).collect();
    fwht(&mut v);
    for ((o, v), &s) in out.iter_mut().zip(v).zip(signs) {
        *o = f32_to_f16(v * s as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c8_row_values_table_path() {
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        };
        for layout in [Layout::Rows4, Layout::Rows1] {
            let t = TTensor { base: "t".into(), tag: Tag::C8, rows: 8, cols: 256, layout, codec: Tag::C8.codec() };
            let words: Vec<u32> = (0..t.word_bytes() / 4).map(|_| rnd()).collect();
            for r in 0..8 {
                let mut want = vec![];
                for g in 0..2 {
                    let st = t.codec.states(&(0..32).map(|w| words[t.word_index(r, g, w)]).collect::<Vec<_>>());
                    want.extend(st.iter().map(|&s| t.codec.value(s)));
                }
                assert_eq!(t.row_values(&words, r), want, "{layout:?} row {r}");
            }
        }
    }

    #[test]
    fn fwht_matches_the_matrix() {
        let n = 16;
        let x: Vec<f32> = (0..n).map(|i| (i * i % 7) as f32 - 3.0).collect();
        let mut y = x.clone();
        fwht(&mut y);
        for (i, &yi) in y.iter().enumerate() {
            let want: f32 = (0..n).map(|j| if (i & j).count_ones() % 2 == 0 { x[j] } else { -x[j] }).sum();
            assert_eq!(yi, want);
        }
    }
}
