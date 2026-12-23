//! One linear layer on the GPU: `apply` picks the kernel from the matrix's weight format and the number of tokens.
use crate::device::gpu::{Arg, Buffer, Encoder, Gpu};
use micrinf_engine_common::{Error, Result};

use crate::muse::kernels::{Pipes, Product};
use crate::muse::weights::{Format, Linear};

/// Small constant buffers of one forward pass (dimensions, attention parameters): written before the pass is
/// submitted, 256 bytes apart.
pub struct Params {
    buf: Buffer,
    at: std::cell::Cell<usize>,
    /// the rotated inputs of the trellis products: INT8 codes `[rows][k]` and their steps `[piece][rows]` (`Params::enable_rotation`)
    rot: Option<(Buffer, Buffer)>,
    /// the sums of the pieces of a matrix before they are joined, `[piece][16 or 32][n]`
    sums: Option<Buffer>,
}

/// Bytes of one parameter slot.
const SLOT: usize = 256;

/// Columns of a rotated input that share a step (the width of the Neural Engine's pieces, and what fits threadgroup memory).
pub const PIECE: usize = crate::muse::ane::HIDDEN;

fn tile_rows(m: usize) -> usize {
    if m <= 16 {
        16
    } else {
        32
    }
}

impl Params {
    pub fn new(gpu: &Gpu) -> Result<Params> {
        // 8192 slots: a pass of 2048 rows split in halves far into the context takes about 3,300 (its slices' dims among them)
        Ok(Params { buf: gpu.buffer(1 << 21)?, at: std::cell::Cell::new(0), rot: None, sums: None })
    }

    /// Room for the rotated inputs of `rows` rows of `k` values (the trellis format).
    pub fn enable_rotation(&mut self, gpu: &Gpu, rows: usize, k: usize) -> Result<()> {
        let tile = tile_rows(rows);
        let rows = rows.next_multiple_of(tile); // NAX reads a complete tile, even for the last few rows
        self.rot = Some((gpu.buffer(rows * k)?, gpu.buffer(rows * k.div_ceil(PIECE) * 4)?));
        self.sums = Some(gpu.buffer(k.div_ceil(PIECE) * tile * PIECE * 4)?);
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
        let tile = tile_rows(m);
        match &params.sums {
            // a matrix of few rows and several pieces: the pieces side by side
            Some(sums) if self.uses_pieces(params, m) => {
                let args = [codes.into(), words.arg(), sums.into(), dims];
                enc.dispatch(t.piece(*nbits, tile)?, &args, [self.n, pieces, 1], [64, 1, 1])?;
                enc.barrier();
                let join = if f32_out { &t.join_f32 } else { &t.join_bf16 };
                enc.dispatch(join, &[sums.into(), steps.into(), scale.arg(), out, dims], [self.n, m, 1], [64, 4, 1])
            }
            _ => {
                let args = [codes.into(), steps.into(), words.arg(), scale.arg(), out, dims];
                let product = match (tile, pieces) {
                    (16, _) => Product::Rows16,
                    (_, 1) => Product::Rows32,
                    _ => Product::Rows32Many,
                };
                enc.dispatch(t.product(*nbits, f32_out, product)?, &args, [self.n, m.div_ceil(tile), 1], [64, 1, 1])
            }
        }
    }

    /// Whether [`Linear::apply_rotated`] over `m` rows sums the pieces side by side in the one buffer of `params` (two such
    /// products must not run at the same time).
    fn uses_pieces(&self, params: &Params, m: usize) -> bool {
        params.sums.is_some() && m <= tile_rows(m) && self.k.div_ceil(PIECE) > 1 && self.n <= PIECE
    }

    /// Whether `self` rotates its input as `other` does (both trellis codes of the same width with the same signs): a
    /// rotation made for one serves the other ([`apply_each`]).
    pub fn same_rotation(&self, other: &Linear) -> bool {
        let (Format::Trellis { signs: a, .. }, Format::Trellis { signs: b, .. }) = (&self.fmt, &other.fmt) else {
            return false;
        };
        fn bytes(s: &crate::muse::weights::Slice) -> &[u8] {
            // SAFETY: the signs are weights written once at load; no pass writes them while the view lives
            unsafe { &s.buf.as_slice::<u8>()[s.off..s.off + s.len] }
        }
        self.k == other.k && a.len == b.len && bytes(a) == bytes(b)
    }
}

/// Products that read the same `x` (`m` rows): each `(w, out, joined)` writes `x W^T` to `out` (bf16), bit for bit what
/// [`Linear::apply`] gives. A trellis matrix that is `joined` (it rotates as the one before it does, see
/// [`Linear::same_rotation`]) takes that rotation instead of making its own, and runs beside that product (except when
/// both sum pieces in the shared buffer). Ends with a barrier, as `apply` does.
pub fn apply_each(
    enc: &Encoder,
    pipes: &Pipes,
    params: &Params,
    x: Arg,
    m: usize,
    mats: &[(&Linear, Arg, bool)],
) -> Result<()> {
    for (i, &(w, out, joined)) in mats.iter().enumerate() {
        let Format::Trellis { .. } = &w.fmt else {
            w.apply(enc, pipes, params, x, out, m, false)?;
            continue;
        };
        let before = i.checked_sub(1).map(|j| mats[j].0);
        match before {
            Some(b) if joined && matches!(b.fmt, Format::Trellis { .. }) => {
                debug_assert!(b.same_rotation(w), "a joined product rotates as the one before it");
                if b.uses_pieces(params, m) && w.uses_pieces(params, m) {
                    enc.barrier();
                }
            }
            _ => {
                if before.is_some() {
                    // (the products before read the rotation this one overwrites)
                    enc.barrier();
                }
                w.rotate(enc, pipes, params, x, m)?;
                enc.barrier();
            }
        }
        w.apply_rotated(enc, pipes, params, out, m, false)?;
    }
    // the next product's rotation overwrites the buffer these read
    enc.barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot holds 256 bytes: more is an error, not a write over the next slot.
    #[test]
    fn a_parameter_slot_refuses_more_than_it_holds() {
        // not while mlock's tests count locked GPU bytes (their lock_pending would lock these buffers too)
        let _g = crate::device::mlock::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = Gpu::new() else { return };
        let p = Params::new(&gpu).unwrap();
        assert_eq!(p.put(&[1u8; SLOT]).unwrap(), 0);
        assert_eq!(p.put(&[2u8; 4]).unwrap(), SLOT);
        let e = p.put(&[3u8; SLOT + 1]).unwrap_err();
        assert!(e.0.contains("do not fit"), "{e:?}");
        assert_eq!(p.put(&[4u8; 1]).unwrap(), 2 * SLOT, "the failed put took no slot");
    }

    /// Compare the production dispatch (including split pieces and the join) with repeated 16-row tiles.
    #[test]
    fn trellis_32_rows_match_16_bit_for_bit() -> Result<()> {
        use crate::muse::weights::Slice;
        // not while mlock's tests count locked GPU bytes (their lock_pending would lock these buffers too)
        let _g = crate::device::mlock::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipped: no Metal GPU");
            return Ok(());
        };
        if !crate::device::choose::matrix_units(&gpu) {
            eprintln!("skipped: no matrix units");
            return Ok(());
        }
        let bits = [256, 320, 384];
        let mut pipes = Pipes::new(&gpu)?;
        pipes.enable_trellis(&gpu, &bits)?;
        let t = pipes.trellis.as_ref().unwrap();
        let slice = |buf: Buffer| Slice { len: buf.len(), buf, off: 0 };
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let n = 128;
        for k in [PIECE, 3 * PIECE] {
            let signs = slice(gpu.buffer_from(&vec![1i8; k])?);
            let scale = slice(gpu.buffer_from(&(0..n).map(|i| (i + 1) as f32 / 731.0).collect::<Vec<_>>())?);
            let input: Vec<_> = (0..144 * k).map(|_| ((next() as i32 as f32).to_bits() >> 16) as u16).collect();
            let x = gpu.buffer_from(&input)?;
            for nbits in bits {
                let packed: Vec<_> = (0..n * (k / 128) * (nbits / 32)).map(|_| next()).collect();
                let words = slice(gpu.buffer_from(&packed)?);
                let fmt = Format::Trellis {
                    words: words.clone(),
                    scale: scale.clone(),
                    signs: signs.clone(),
                    nbits,
                    rows1: false,
                };
                let linear = Linear { fmt, n, k };
                for m in [16usize, 17, 24, 32, 48, 64, 128, 144] {
                    let mut params = Params::new(&gpu)?;
                    params.enable_rotation(&gpu, m, k)?;
                    let (codes, steps) = params.rotation()?;
                    let dims = params.at(params.u32s(&[m as u32, n as u32, k as u32, 0])?);
                    for f32_out in [false, true] {
                        let bytes = m * n * if f32_out { 4 } else { 2 };
                        let expected = gpu.buffer(bytes)?;
                        let actual = gpu.buffer(bytes)?;
                        gpu.run(|enc| {
                            linear.rotate(enc, &pipes, &params, (&x).into(), m)?;
                            enc.barrier();
                            let args = [codes.into(), steps.into(), words.arg(), scale.arg(), (&expected).into(), dims];
                            enc.dispatch(
                                t.product(nbits, f32_out, Product::Rows16)?,
                                &args,
                                [n, m.div_ceil(16), 1],
                                [64, 1, 1],
                            )?;
                            linear.apply_rotated(enc, &pipes, &params, (&actual).into(), m, f32_out)
                        })?;
                        let want = expected.to_vec::<u8>();
                        let got = actual.to_vec::<u8>();
                        assert!(want.iter().any(|&b| b != 0));
                        if let Some(i) = want.iter().zip(&got).position(|(a, b)| a != b) {
                            panic!("m={m} k={k} bits={nbits} f32={f32_out} byte {i}: {} != {}", got[i], want[i]);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
