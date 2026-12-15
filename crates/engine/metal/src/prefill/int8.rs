//! Routed experts with INT8 x INT8 products: the matrix units of the M5 multiply INT8 about twice as fast as fp16, and
//! exactly. Experts whose weights have few bits anyway run the tile of kGroupedNax2 with other types: the trellis
//! values rounded to INT8 as they are decoded, the rotated input rows as INT8 with one scale per row, INT32 sums. The
//! rest stays fp16.
use super::*;
use crate::{
    codec::Codec,
    mlx_kernel::Dtype::{F16, F32, I32, I8, U32},
    npy::f16_to_f32,
    store::codec_index,
};

/// The most bits a weight of an INT8 tile may have: the rounding to INT8 (about 1 % of a tile's result) is small
/// against what the trellis code of so few bits has lost already.
const BITS: usize = 5;
/// Where the INT8 rows lie in the projections' scratch: behind the shared expert's down projection, the only one that
/// runs beside the experts.
const AT: usize = 8 << 20;

/// kGroupedNax2 in INT8: `ts` the scales of the INT8 rows `x` (kPfRowsInt8); PEAK the bits of the codebook's largest value.
pub static PF_GROUPED_INT8: std::sync::LazyLock<PfSpec> = std::sync::LazyLock::new(|| {
    let mut b = PF_GROUPED_NAX2.body.to_string();
    for (from, to) in [
        // the largest value of the codebook -> 126
        ("  const uint tile = threadgroup_position_in_grid.y, n0", "  const float peak = as_type<float>(uint(PEAK));\n  const half QS = half(126.0f / peak);\n  threadgroup char* xc = (threadgroup char*)xs;\n  const uint tile = threadgroup_position_in_grid.y, n0"),
        ("NAXTile<float, FW, FT> Ct;", "NAXTile<int, FW, FT> Ct;"),
        ("half4 xr[XPT];", "char4 xr[XPT];"),
        ("const device half* xrp[XPT];", "const device int8_t* xrp[XPT];"),
        ("*((const device half4*)(xrp[j] + col)) : half4(0.0h)", "*((const device char4*)(xrp[j] + col)) : char4(0)"),
        ("*((threadgroup half4*)(xs + (buf * BM + r) * LD + q * 4))", "*((threadgroup char4*)(xc + (buf * BM + r) * LD + q * 4))"),
        ("const threadgroup half* xb = xs + (step & 1) * BM * LD;", "const threadgroup char* xb = xc + (step & 1) * BM * LD;"),
        ("NAXTile<half, FW, 1> At;", "NAXTile<int8_t, FW, 1> At;"),
        // (1536 + v has v in its low bits)
        ("for (uint j = 0; j < 4; ++j) At.frag_at(fw, 0)[i * 4 + j] = o[j];", "for (uint j = 0; j < 4; ++j) At.frag_at(fw, 0)[i * 4 + j] = int8_t(as_type<short4>(fma(o, half4(QS), half4(1536.0h)))[j]);"),
        ("NAXTile<half, 2, 1> Bt;", "NAXTile<int8_t, 2, 1> Bt;"),
        ("half4 v = *((const threadgroup half4*)(xb", "char4 v = *((const threadgroup char4*)(xb"),
        ("float scl = SB[n0 + rl];", "float scl = SB[n0 + rl] * (peak / 126.0f);"),
        ("for (uint j = 0; j < 4; ++j) ot[(tb + nn * 16 + fn + j) * LDO + rl] = half(fr[i * 4 + j] * scl);", "for (uint j = 0; j < 4; ++j) {\n          const int r = row0 + metal::min(int(tb + nn * 16 + fn + j), nr - 1);\n          ot[(tb + nn * 16 + fn + j) * LDO + rl] = half(float(fr[i * 4 + j]) * (scl * ts[XIND ? xi[r] : r]));\n        }"),
    ] {
        assert_eq!(b.matches(from).count(), 1, "kGroupedNax2: {from}");
        b = b.replace(from, to);
    }
    PfSpec {
        name: "pf_grouped_int8",
        inputs: &[("x", I8), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32), ("ts", F32)],
        tparams: &["C", "R", "BM", "BN", "XK", "NSW", "NSTK", "XIND", "MINR", "FMT", "PEAK"],
        body: Box::leak(b.into_boxed_str()),
        ..*PF_GROUPED_NAX2
    }
});
pub static PF_ROWS_INT8: PfSpec = PfSpec {
    name: "pf_rows_int8",
    inputs: &[("x", F16)],
    outputs: &[("q", I8), ("ts", F32)],
    tparams: &["K"],
    body: crate::kernels::own::kPfRowsInt8,
    constant: &[],
    launch: "grid (K / 8, rows, 1) tg (K / 8, 1, 1)",
};

/// Whether a part codec's large tiles run in INT8.
pub fn fits(c: Codec) -> bool {
    c.nb <= 128 * BITS
}
/// Template arguments of kGroupedNax2's INT8 form for the Gate/Up (`gate`) or Down tiles of a codec.
pub fn targs(gate: bool, c: Codec) -> Vec<i64> {
    let (k, r) = if gate { (H, 2 * I) } else { (I, H) };
    let mut t = Prefill::nax2_targs(k, r, TILE_ROWS, codec_index(c) as i64);
    t.push(peak(c).to_bits() as i64);
    t
}
/// The largest absolute value of a codec's codebook.
pub fn peak(c: Codec) -> f32 {
    (0..=u16::MAX as u32).map(|s| f16_to_f32(c.value(s)).abs()).fold(0., f32::max)
}

/// The INT8 tiles of a store: per codec its index and the template arguments for Gate/Up and Down.
pub(super) struct Int8(Vec<(i64, [Vec<i64>; 2])>);

impl Int8 {
    pub(super) fn new(codecs: &[Codec]) -> Int8 {
        let of = |&c: &Codec| (codec_index(c) as i64, [targs(true, c), targs(false, c)]);
        Int8(codecs.iter().filter(|&&c| fits(c)).map(of).collect())
    }
    pub(super) fn instances(&self) -> Vec<PfInstance> {
        let mut v: Vec<_> = self.0.iter().flat_map(|f| f.1.each_ref().map(|t| PF_GROUPED_INT8.instance(t))).collect();
        v.extend([H, I].map(|k| PF_ROWS_INT8.instance(&[k as i64])));
        v
    }
}
impl Prefill {
    /// The codecs whose tiles run in INT8 for a chunk of `s` rows, and the INT8 rows with their scales in the scratch.
    fn int8(&self, gate: bool, s: usize) -> Option<(Arg<'_>, Arg<'_>)> {
        let rows = if gate { s } else { s * TOPK };
        let len = (rows * if gate { H } else { I }).next_multiple_of(256);
        let buf = self
            .c8
            .as_ref()
            .filter(|b| self.is_large(s) && !self.int8.0.is_empty() && AT + len + rows * 4 <= b.len())?;
        Some((Arg { buf, offset: AT }, Arg { buf, offset: AT + len }))
    }
    /// The input rows of the experts' tiles as INT8 (`x`: c.xs for Gate/Up, c.hh for Down), between barriers.
    pub(super) fn int8_rows(&self, enc: &dyn Enc, gate: bool, x: Arg, s: usize) -> Result<()> {
        let Some((q, ts)) = self.int8(gate, s) else { return Ok(()) };
        let (k, rows) = if gate { (H, s) } else { (I, s * TOPK) };
        enc.dispatch(self.pipe(&PF_ROWS_INT8, &[k as i64]), &[x, q, ts], [k / 8, rows, 1], [k / 8, 1, 1])?;
        enc.barrier();
        Ok(())
    }
    /// The tiles of codec `f`, if they run in INT8.
    pub(super) fn grouped_int8(
        &self,
        enc: &dyn Enc,
        gate: bool,
        f: i64,
        s: usize,
        args: &[Arg; 7],
        grid: [usize; 3],
    ) -> Result<bool> {
        let Some((_, targs)) = self.int8.0.iter().find(|c| c.0 == f) else { return Ok(false) };
        let Some((q, ts)) = self.int8(gate, s) else { return Ok(false) };
        let p = self.pipe(&PF_GROUPED_INT8, &targs[!gate as usize]);
        enc.dispatch(p, &[q, args[1], args[2], args[3], args[4], args[5], ts, args[6]], grid, [256, 1, 1])?;
        Ok(true)
    }
}
