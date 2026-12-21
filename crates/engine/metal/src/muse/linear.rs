//! One linear layer on the GPU: `apply` picks the kernel from the matrix's weight format and the number of tokens.
use crate::device::gpu::{Arg, Buffer, Encoder, Gpu};
use micrinf_engine_common::{Error, Result};

use crate::muse::kernels::Pipes;
use crate::muse::weights::{Format, Linear};

/// Small constant buffers of one forward pass (dimensions, attention parameters): written before the pass is
/// submitted, 256 bytes apart.
pub struct Params {
    buf: Buffer,
    at: std::cell::Cell<usize>,
    /// the rotated inputs of the trellis products: INT8 codes `[rows][k]` and their steps `[piece][rows]` (`Params::enable_rotation`)
    rot: Option<(Buffer, Buffer)>,
    /// the sums of the pieces of a matrix before they are joined, `[piece][16][n]`
    sums: Option<Buffer>,
}

/// Bytes of one parameter slot.
const SLOT: usize = 256;

/// Columns of a rotated input that share a step (the width of the Neural Engine's pieces, and what fits threadgroup memory).
pub const PIECE: usize = crate::muse::ane::HIDDEN;

impl Params {
    pub fn new(gpu: &Gpu) -> Result<Params> {
        Ok(Params { buf: gpu.buffer(1 << 20)?, at: std::cell::Cell::new(0), rot: None, sums: None })
    }

    /// Room for the rotated inputs of `rows` rows of `k` values (the trellis format).
    pub fn enable_rotation(&mut self, gpu: &Gpu, rows: usize, k: usize) -> Result<()> {
        let rows = rows.next_multiple_of(16); // the products read whole groups of 16 rows
        self.rot = Some((gpu.buffer(rows * k)?, gpu.buffer(rows * k.div_ceil(PIECE) * 4)?));
        self.sums = Some(gpu.buffer(k.div_ceil(PIECE) * 16 * PIECE * 4)?);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.at.set(0);
    }

    /// Stores `bytes`; the result is the slot to bind with [`Params::at`].
    pub fn put(&self, bytes: &[u8]) -> Result<usize> {
        let at = self.at.get();
        if bytes.len() > SLOT {
            return Err(Error(format!("{} bytes of parameters do not fit a slot of {SLOT}", bytes.len())));
        }
        if at + SLOT > self.buf.len() {
            return Err(Error("parameter arena full".into()));
        }
        self.at.set(at + SLOT);
        // SAFETY: inside the buffer (checked above); no command that reads this slot is in flight (the arena is
        // reset only after the previous pass completed)
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buf.raw_ptr().add(at), bytes.len()) };
        Ok(at)
    }

    /// The buffers of the rotated inputs: codes and steps.
    pub fn rotation(&self) -> Result<&(Buffer, Buffer)> {
        self.rot.as_ref().ok_or_else(|| Error("no rotation buffer (Params::enable_rotation)".into()))
    }

    pub fn at(&self, slot: usize) -> Arg<'_> {
        Arg { buf: &self.buf, offset: slot }
    }

    pub fn u32s(&self, v: &[u32]) -> Result<usize> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&b)
    }

    pub fn f32s(&self, v: &[f32]) -> Result<usize> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&b)
    }
}

impl Linear {
    /// `out[m, n] = x[m, k] W^T`; `out` is bf16, or f32 (`f32_out`, the logits).
    pub fn apply(
        &self,
        enc: &Encoder,
        pipes: &Pipes,
        params: &Params,
        x: Arg,
        out: Arg,
        m: usize,
        f32_out: bool,
    ) -> Result<()> {
        match &self.fmt {
            Format::Trellis { .. } => {
                // alone: rotate the input, then the product, one after the other (the layers rotate once for the matrices that
                // share an input and call `rotate` / `apply_rotated` themselves)
                self.rotate(enc, pipes, params, x, m)?;
                enc.barrier();
                self.apply_rotated(enc, pipes, params, out, m, f32_out)?;
                // the next product's rotation overwrites the buffer this one reads
                enc.barrier();
                Ok(())
            }
            Format::Bf16 { w } => {
                let dims = params.u32s(&[m as u32, self.n as u32, self.k as u32, 0])?;
                let pipe = if f32_out { &pipes.bf16_rows_f32 } else { &pipes.bf16_rows_bf16 };
                let args = [x, w.arg(), out, params.at(dims)];
                enc.dispatch(pipe, &args, [self.n / 8 * 64, m.div_ceil(4), 1], [64, 1, 1]).map_err(|e| Error(e.0))
            }
        }
    }
}

impl Linear {
    /// Writes the rotated input `x' = blockwise H512 (signs * x)` of the `m` rows of `x` (bf16 `[m][k]`) as INT8 codes to the
    /// rotation buffers of `params`; matrices of one layer that read the same `x` (q, k, v and the attention gate; the ffn gate and up)
    /// share their signs, so one call serves them all.
    pub fn rotate(&self, enc: &Encoder, pipes: &Pipes, params: &Params, x: Arg, m: usize) -> Result<()> {
        let (Some(t), Format::Trellis { signs, .. }) = (&pipes.trellis, &self.fmt) else {
            return Err(Error("rotate needs trellis weights and pipelines".into()));
        };
        let dims = params.u32s(&[m as u32, self.n as u32, self.k as u32, 0])?;
        let (codes, steps) = params.rotation()?;
        let args = [x, signs.arg(), codes.into(), steps.into(), params.at(dims)];
        enc.dispatch(&t.rotate, &args, [self.k.div_ceil(PIECE) * 256, m, 1], [256, 1, 1])
    }

    /// `out[m, n] = x' W^T` for the input of the last [`Linear::rotate`]. A row's result does not depend on `m`.
    pub fn apply_rotated(
        &self,
        enc: &Encoder,
        pipes: &Pipes,
        params: &Params,
        out: Arg,
        m: usize,
        f32_out: bool,
    ) -> Result<()> {
        let (Some(t), Format::Trellis { words, scale, nbits, rows1: false, .. }) = (&pipes.trellis, &self.fmt) else {
            return Err(Error("apply_rotated needs trellis weights in the products' order and pipelines".into()));
        };
        let dims = params.at(params.u32s(&[m as u32, self.n as u32, self.k as u32, 0])?);
        let (codes, steps) = params.rotation()?;
        let pieces = self.k.div_ceil(PIECE);
        match &params.sums {
            // a matrix of few rows and several pieces: the pieces side by side
            Some(sums) if m <= 16 && pieces > 1 && self.n <= PIECE => {
                let args = [codes.into(), words.arg(), sums.into(), dims];
                enc.dispatch(t.piece(*nbits)?, &args, [self.n, pieces, 1], [64, 1, 1])?;
                enc.barrier();
                let join = if f32_out { &t.join_f32 } else { &t.join_bf16 };
                enc.dispatch(join, &[sums.into(), steps.into(), scale.arg(), out, dims], [self.n, m, 1], [64, 4, 1])
            }
            _ => {
                let args = [codes.into(), steps.into(), words.arg(), scale.arg(), out, dims];
                enc.dispatch(t.product(*nbits, f32_out)?, &args, [self.n, m.div_ceil(16), 1], [64, 1, 1])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot holds 256 bytes: more is an error, not a write over the next slot.
    #[test]
    fn a_parameter_slot_refuses_more_than_it_holds() {
        let Ok(gpu) = Gpu::new() else { return };
        let p = Params::new(&gpu).unwrap();
        assert_eq!(p.put(&[1u8; SLOT]).unwrap(), 0);
        assert_eq!(p.put(&[2u8; 4]).unwrap(), SLOT);
        let e = p.put(&[3u8; SLOT + 1]).unwrap_err();
        assert!(e.0.contains("do not fit"), "{e:?}");
        assert_eq!(p.put(&[4u8; 1]).unwrap(), 2 * SLOT, "the failed put took no slot");
    }
}
