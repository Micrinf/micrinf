//! The language model's products with rotated int8 weights and int8 activations (`--lm-int8x8`, see `q8`): the input rows
//! of a product are rotated and quantized per row (`ocr_lm_rotate_quant`), then multiplied by the weights on the matrix
//! units with exact int32 sums (`ocr_lm_matmul_q8_prefill_nax`) and scaled by the row's and the channel's scale. A decode
//! step of up to 4 rows reads the weights once on the ALUs instead (`ocr_lm_matmul_rows_q8`, on the rotated rows as half).
use super::lm::{DIMS, KS};
use crate::device::gpu::{Arg, Buffer, Gpu, Pipeline, Result};
use crate::specs::{
    ocr::{OCR_LM_COPY_ROWS, OCR_LM_MATMUL_Q8_PREFILL_NAX, OCR_LM_MATMUL_ROWS_Q8, OCR_LM_ROTATE_QUANT},
    prefill::{Enc, PfInstance},
};

/// Row counts the few-rows product is built for.
const SIZES: [usize; 3] = [1, 2, 4];
/// Rows per tile of the matrix-unit product: a step of 5 to 32 rows uses the small one.
const TMS: [usize; 2] = [32, 64];
/// The index of each product kind's K (1024, 2048, 3072) among the rotation kernels.
const ROT_OF: [usize; 5] = [0, 1, 0, 2, 0];
const ROT_K: [usize; 3] = [KS[0], KS[1], KS[3]];

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// Pipelines and the quantized input rows of a model with int8 x int8 products.
pub(super) struct Q8 {
    rot: Vec<Pipeline>,
    rows: Vec<Pipeline>,
    nax: Vec<Pipeline>,
    xq: Buffer,
    xr: Buffer,
    sx: Buffer,
}

impl Q8 {
    /// The kernel instances `Q8::new` takes the pipelines of, in order.
    pub fn instances() -> Vec<PfInstance> {
        let mut v: Vec<PfInstance> = ROT_K.iter().map(|&k| OCR_LM_ROTATE_QUANT.instance(&[k as i64])).collect();
        for (&k, &n) in KS.iter().zip(&DIMS) {
            v.extend(SIZES.map(|r| OCR_LM_MATMUL_ROWS_Q8.instance(&[k as i64, n as i64, r as i64])));
        }
        for (&k, &n) in KS.iter().zip(&DIMS) {
            v.extend(TMS.map(|tm| OCR_LM_MATMUL_Q8_PREFILL_NAX.instance(&[k as i64, n as i64, tm as i64])));
        }
        v
    }

    /// From the pipelines of `instances` (in that order); `np` rows (a multiple of 64) of activations at most.
    pub fn new(gpu: &Gpu, pipes: &mut impl Iterator<Item = Pipeline>, np: usize) -> Result<Q8> {
        let mut take = |n: usize| pipes.by_ref().take(n).collect::<Vec<_>>();
        let (rot, rows, nax) = (take(ROT_K.len()), take(KS.len() * SIZES.len()), take(KS.len() * TMS.len()));
        let zeroed = |b: Buffer| {
            // SAFETY: a fresh buffer: no other view, never submitted to the GPU
            unsafe { b.as_mut_slice::<u8>() }.fill(0);
            b
        };
        let k = KS[3];
        Ok(Q8 {
            rot,
            rows,
            nax,
            xq: zeroed(gpu.buffer(np * k)?),
            xr: zeroed(gpu.buffer(np * k * 2)?),
            sx: zeroed(gpu.buffer(np * 4)?),
        })
    }

    /// y = x W^T for the product `kind` (0 qkv, 1 o, 2 gate+up, 3 down, 4 head): `x` holds `rows` rows (a multiple of 64)
    /// of halves of which the first `m` are the input, `w` and `sw` the rotated int8 weights and their scales.
    pub fn product(
        &self,
        enc: &dyn Enc,
        kind: usize,
        x: &Buffer,
        w: (&Buffer, &Buffer),
        y: &Buffer,
        m: usize,
        rows: usize,
    ) -> Result<()> {
        let (k, n, rot) = (KS[kind], DIMS[kind], &self.rot[ROT_OF[kind]]);
        let t = [128, 1, 1];
        if m <= SIZES[SIZES.len() - 1] {
            let size = SIZES.iter().position(|&r| r >= m).unwrap();
            enc.dispatch(rot, &[a(x), a(&self.xq), a(&self.xr), a(&self.sx)], [128, m, 1], t)?;
            return enc.dispatch(
                &self.rows[kind * SIZES.len() + size],
                &[a(&self.xr), a(w.0), a(w.1), a(y)],
                [n / 16 * 128, 1, 1],
                t,
            );
        }
        let tm = if m <= TMS[0] { 0 } else { 1 };
        debug_assert!(rows.is_multiple_of(64) && rows * k <= self.xq.len());
        enc.dispatch(rot, &[a(x), a(&self.xq), a(&self.xr), a(&self.sx)], [128, rows, 1], t)?;
        enc.dispatch(
            &self.nax[kind * TMS.len() + tm],
            &[a(&self.xq), a(w.0), a(&self.sx), a(w.1), a(y)],
            [n / 128 * 128, rows.div_ceil(TMS[tm]), 1],
            t,
        )
    }
}

/// Copies of products' inputs (for the tests): the copy kernels by kind, and a buffer of `rows` rows per slot.
pub(super) fn copy_instances() -> Vec<PfInstance> {
    ROT_K.iter().map(|&k| OCR_LM_COPY_ROWS.instance(&[k as i64])).collect()
}

pub(super) fn copy_rows(
    enc: &dyn Enc,
    pipe: &Pipeline,
    kind: usize,
    src: &Buffer,
    dst: &Buffer,
    prm: &Buffer,
    rows: usize,
) -> Result<()> {
    enc.dispatch(pipe, &[a(src), a(prm), a(dst)], [KS[kind], rows, 1], [128, 1, 1])
}

/// The copy pipeline of product `kind` among those of [`copy_instances`].
pub(super) fn copy_index(kind: usize) -> usize {
    ROT_OF[kind]
}
