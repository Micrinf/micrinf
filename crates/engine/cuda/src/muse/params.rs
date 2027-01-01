//! The parameter structs of the Muse kernels, one per kernel family: #[repr(C)] mirrors of the structs in
//! kernels/muse/common.cuh (pointers first, then 32-bit scalars; the kernels take one struct by value). Keep both in sync:
//! the test at the end checks the sizes against the C declarations' field lists.
#![allow(clippy::upper_case_acronyms)]

/// A product (`muse_dense_*`): out[row][n] = scale[n] / 32 * sum_piece step[piece][row] * sum(code * x').
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseP {
    pub w: u64,
    pub scale: u64,
    pub out: u64,
    pub xq: u64,
    pub steps: u64,
    pub n: i32,
    pub k: i32,
    pub ld: i32,
    pub rows: i32,
}

/// A rotation (`muse_rotate_*`): mode 0 x' of x, 1 x' of silu(g) * x, 2 [hout = x + norm(a)] then x' of norm(h).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RotP {
    pub x: u64,
    pub g: u64,
    pub a: u64,
    pub wpost: u64,
    pub hout: u64,
    pub w: u64,
    pub signs: u64,
    pub xq: u64,
    pub steps: u64,
    pub xr: u64,
    pub amax: u64,
    pub cnt: u64,
    pub k: i32,
    pub ld: i32,
    pub mode: i32,
    pub peps: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EmbedP {
    pub ids: u64,
    pub words: u64,
    pub scale: u64,
    pub signs: u64,
    pub out: u64,
    pub k: i32,
    pub raw: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NormP {
    pub x: u64,
    pub w: u64,
    pub out: u64,
    pub k: i32,
    pub eps: f32,
}

/// Attention of one layer (`muse_attention_*`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnP {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub kc: u64,
    pub vc: u64,
    pub ks: u64,
    pub vs: u64,
    pub gate: u64,
    pub out: u64,
    pub part: u64,
    pub dpos: u64,
    pub tree: u64,
    pub heads: i32,
    pub kv_heads: i32,
    pub slots: i32,
    pub window: i32,
    pub int8: i32,
    pub block: i32,
    pub splits: i32,
    pub rows: i32,
    pub t0: i32,
    pub scale: f32,
    pub eps: f32,
    pub qscale: f32,
    pub theta: f32,
}

/// One layer's KV (the table `muse_tree_commit` reads).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvLayerP {
    pub k: u64,
    pub v: u64,
    pub ks: u64,
    pub vs: u64,
    pub slots: i32,
    pub int8: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RowsP {
    pub layers: u64,
    pub moves: u64,
    pub dpos: u64,
    pub x: u64,
    pub src: u64,
    pub width: i32,
    pub rows: i32,
    pub stride: i32,
    pub col0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadP {
    pub logits: u64,
    pub out: u64,
    pub hist: u64,
    pub step: u64,
    pub n: i32,
    pub vocab: i32,
    pub mult: f32,
    pub cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CountP {
    pub p: u64,
    pub v: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ConvP {
    pub x: u64,
    pub coef: u64,
    pub base: u64,
    pub out: u64,
    pub rows: i32,
    pub width: i32,
    pub group: i32,
    pub groups: i32,
    pub side: i32,
    pub accumulate: i32,
    pub coef_stride: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DraftQkP {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub qw: u64,
    pub kw: u64,
    pub kc: u64,
    pub vc: u64,
    pub heads: i32,
    pub kv_heads: i32,
    pub slots: i32,
    pub pos0: i32,
    pub eps: f32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TopP {
    pub x: u64,
    pub w: u64,
    pub xb: u64,
    pub outb: u64,
    pub sv: u64,
    pub si: u64,
    pub ov: u64,
    pub oi: u64,
    pub n: i32,
    pub k: i32,
    pub rows: i32,
    pub vocab: i32,
}

// SAFETY: the structs are #[repr(C)] with u64 / i32 / f32 fields only, laid out without padding (pointers first, then an
// even or trailing run of 4-byte scalars; the sizes are checked below): every bit pattern is a valid value
unsafe impl crate::util::Pod for DenseP {}
// SAFETY: as above
unsafe impl crate::util::Pod for KvLayerP {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The field lists of kernels/muse/common.cuh: (struct, pointers, 4-byte scalars); the Rust struct must have the same
    /// size (the C struct is padded to 8 bytes the same way).
    #[test]
    fn the_structs_match_the_kernels() {
        let src = crate::device::kernels::MUSE_SOURCES.iter().find(|s| s.0 == "muse/common.cuh").unwrap().1;
        let c_size = |name: &str| -> usize {
            let body =
                src.split(&format!("struct {name} {{")).nth(1).unwrap_or_else(|| panic!("{name} not in common.cuh"));
            let body = body.split("};").next().unwrap();
            let (mut ptrs, mut scalars) = (0, 0);
            for line in body.lines().map(|l| l.split("//").next().unwrap().trim()).filter(|l| !l.is_empty()) {
                let fields = line.matches(',').count() + 1;
                if line.contains('*') {
                    ptrs += fields;
                } else {
                    scalars += fields;
                }
            }
            (ptrs * 8 + scalars * 4).div_ceil(8) * 8
        };
        let cases = [
            ("MuseDenseP", std::mem::size_of::<DenseP>()),
            ("MuseRotP", std::mem::size_of::<RotP>()),
            ("MuseEmbedP", std::mem::size_of::<EmbedP>()),
            ("MuseNormP", std::mem::size_of::<NormP>()),
            ("MuseAttnP", std::mem::size_of::<AttnP>()),
            ("MuseKvLayer", std::mem::size_of::<KvLayerP>()),
            ("MuseRowsP", std::mem::size_of::<RowsP>()),
            ("MuseHeadP", std::mem::size_of::<HeadP>()),
            ("MuseCountP", std::mem::size_of::<CountP>()),
            ("MuseConvP", std::mem::size_of::<ConvP>()),
            ("MuseDraftQkP", std::mem::size_of::<DraftQkP>()),
            ("MuseTopP", std::mem::size_of::<TopP>()),
        ];
        for (name, rust) in cases {
            assert_eq!(c_size(name), rust, "{name}");
        }
    }
}
