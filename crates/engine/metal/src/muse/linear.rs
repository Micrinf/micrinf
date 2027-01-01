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
    /// the sums of the pieces of a matrix before they are joined, `[piece][16 or 32][n]` (`[piece * parts + part][16][n]` when
    /// a piece is split), for every product of a group (the products that read one rotated input) one after the other
    sums: Option<Buffer>,
    /// the bytes of `sums` the products since the last rotation took
    sums_at: std::cell::Cell<usize>,
}

/// Bytes of one parameter slot.
const SLOT: usize = 256;

/// Bytes of the piece sums of the products of a group (q, k, v and the attention gate with their pieces split take about 2.2 MB).
const SUMS_ROOM: usize = 8 << 20;

/// Simdgroups (32 weight rows each, per range of segments) a product of up to 16 rows should keep busy: below that, its pieces
/// are split into ranges of at least `MIN_RANGE` segments.
const BUSY_SIMDGROUPS: usize = 1024;
const MIN_RANGE: usize = 13;

/// Columns of a rotated input that share a step (the width of the Neural Engine's pieces, and what fits threadgroup memory).
pub const PIECE: usize = crate::muse::ane::HIDDEN;

fn tile_rows(m: usize) -> usize {
    if m <= 16 {
        16
    } else {
        32
    }
}

/// Tokens of a tile of the products of `m` rows: from 64 rows on, a decoded segment serves 64 tokens (measured on the M5:
/// 10 to 27 % faster than 32 from 64 to 512 rows); `MICRINF_MUSE_NO_REUSE64=1`: 32, to compare.
fn reuse_rows(m: usize) -> usize {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var_os("MICRINF_MUSE_NO_REUSE64").is_some());
    if m >= 64 && !off {
        64
    } else {
        tile_rows(m)
    }
}

impl Params {
    pub fn new(gpu: &Gpu) -> Result<Params> {
        // 8192 slots: a pass of 2048 rows split in halves far into the context takes about 3,300 (its slices' dims among them)
        Ok(Params {
            buf: gpu.buffer(1 << 21)?,
            at: std::cell::Cell::new(0),
            rot: None,
            sums: None,
            sums_at: Default::default(),
        })
    }

    /// Room for the rotated inputs of `rows` rows of `k` values (the trellis format).
    pub fn enable_rotation(&mut self, gpu: &Gpu, rows: usize, k: usize) -> Result<()> {
        let tile = tile_rows(rows);
        // NAX reads a complete tile, even for the last few rows (of 64 from 33 rows on: a call of fewer rows than the
        // buffer's may take tiles of 64)
        let rows = rows.next_multiple_of(if rows > 32 { 64 } else { tile_rows(rows) });
        self.rot = Some((gpu.buffer(rows * k)?, gpu.buffer(rows * k.div_ceil(PIECE) * 4)?));
        // (room for one product of many pieces, or for split pieces of the products of a group: SUMS_ROOM bytes at least)
        self.sums = Some(gpu.buffer((k.div_ceil(PIECE) * tile * PIECE * 4).max(SUMS_ROOM))?);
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

    /// A new group of products (see [`Linear::apply_rotated_group`]): for a rotation written by another kernel than
    /// [`Linear::rotate`].
    pub fn begin_group(&self) {
        self.sums_at.set(0);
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
            Format::Trellis { .. } | Format::Bcq { .. } | Format::Tcq { .. } => {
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
    pub(super) fn quantized(&self) -> Result<(Arg<'_>, Arg<'_>, Arg<'_>, usize)> {
        match &self.fmt {
            Format::Trellis { words, scale, signs, nbits, rows1: false } => {
                Ok((words.arg(), scale.arg(), signs.arg(), *nbits))
            }
            Format::Bcq { words, scale, signs, kind } => Ok((words.arg(), scale.arg(), signs.arg(), *kind as usize)),
            Format::Tcq { words, scale, signs, kind } => Ok((words.arg(), scale.arg(), signs.arg(), *kind as usize)),
            _ => Err(Error("expected quantized product weights".into())),
        }
    }

    /// Writes the rotated input `x' = blockwise H512 (signs * x)` of the `m` rows of `x` (bf16 `[m][k]`) as INT8 codes to the
    /// rotation buffers of `params`; matrices of one layer that read the same `x` (q, k, v and the attention gate; the ffn gate and up)
    /// share their signs, so one call serves them all.
    pub fn rotate(&self, enc: &Encoder, pipes: &Pipes, params: &Params, x: Arg, m: usize) -> Result<()> {
        let t = pipes.trellis.as_ref().ok_or_else(|| Error("missing rotation pipeline".into()))?;
        let (_, _, signs, _) = self.quantized()?;
        let dims = params.u32s(&[m as u32, self.n as u32, self.k as u32, 0])?;
        let (codes, steps) = params.rotation()?;
        let args = [x, signs, codes.into(), steps.into(), params.at(dims)];
        // a new group: the products that read this rotation take the piece sums from the start
        params.sums_at.set(0);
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
        Linear::apply_rotated_group(enc, pipes, params, &[(self, out)], m, f32_out)
    }

    /// The products of `group` (matrices that read the input of the last [`Linear::rotate`], each with its output), encoded so
    /// that they run side by side: every product (or the pieces of a product that is joined), then one barrier, then the joins.
    /// The results are those of [`Linear::apply_rotated`] of each, bit for bit.
    pub fn apply_rotated_group(
        enc: &Encoder,
        pipes: &Pipes,
        params: &Params,
        group: &[(&Linear, Arg)],
        m: usize,
        f32_out: bool,
    ) -> Result<()> {
        let t = pipes.trellis.as_ref().ok_or_else(|| Error("missing product pipelines".into()))?;
        let (codes, steps) = params.rotation()?;
        let mut joins = vec![];
        // (the products of the group run side by side: their simdgroups together decide whether one is split)
        let busy: usize = group.iter().map(|(w, _)| w.n / 32 * w.k.div_ceil(PIECE)).sum();
        for (w, out) in group {
            let (words, scale, _, key) = w.quantized()?;
            let dims = |pad: usize| -> Result<Arg> {
                Ok(params.at(params.u32s(&[m as u32, w.n as u32, w.k as u32, pad as u32])?))
            };
            let args = [codes.into(), steps.into(), words, scale, *out, dims(0)?];
            let Some(join) = &t.join else {
                enc.dispatch(t.product(key, f32_out, Product::Rows16)?, &args, [w.n, m, 1], [64, 1, 1])?;
                continue;
            };
            let pieces = w.k.div_ceil(PIECE);
            let tile = tile_rows(m);
            if let Some((sums, at, parts)) = w.split(params, m, pieces, busy) {
                let sums = Arg { buf: sums, offset: at };
                let d = dims(parts)?;
                enc.dispatch(
                    t.piece(key, tile)?,
                    &[codes.into(), words, sums, d],
                    [w.n, pieces * parts, 1],
                    [64, 1, 1],
                )?;
                let join = &join[usize::from(f32_out)];
                joins.push((join, [sums, steps.into(), scale, *out, d], w.n));
                continue;
            }
            let tokens = reuse_rows(m);
            let product = match (tokens, pieces) {
                (16, _) => Product::Rows16,
                (32, 1) => Product::Rows32,
                (32, _) => Product::Rows32Many,
                (_, 1) => Product::Rows64,
                _ => Product::Rows64Many,
            };
            enc.dispatch(t.product(key, f32_out, product)?, &args, [w.n, m.div_ceil(tokens), 1], [64, 1, 1])?;
        }
        if !joins.is_empty() {
            enc.barrier();
            for (join, args, n) in joins {
                enc.dispatch(join, &args, [n, m, 1], [64, 4, 1])?;
            }
        }
        Ok(())
    }

    /// Whether this product's pieces go side by side (then joined), and how: the piece sums' buffer, their offset in it and
    /// the ranges each piece is split into. A matrix of few rows and several pieces is joined (one range a piece, as before);
    /// up to 16 rows, a product whose group (`busy`: the simdgroups of the products that run beside it, its own included)
    /// keeps fewer than `BUSY_SIMDGROUPS` simdgroups busy has its pieces split (gate and up together do not: measured on the
    /// M5, their split cost 1.6 ms a verify pass). `None`: one product kernel (no room left, more than a tile of rows, or
    /// enough simdgroups).
    fn split<'p>(
        &self,
        params: &'p Params,
        m: usize,
        pieces: usize,
        busy: usize,
    ) -> Option<(&'p Buffer, usize, usize)> {
        let sums = params.sums.as_ref()?;
        let tile = tile_rows(m);
        let simdgroups = (self.n / 32 * pieces).max(busy);
        let segs = self.k.min(PIECE) / 128;
        let parts = if tile == 16 && std::env::var_os("MICRINF_MUSE_NO_SPLIT").is_none() {
            BUSY_SIMDGROUPS.div_ceil(simdgroups).clamp(1, (segs / MIN_RANGE).max(1))
        } else {
            1
        };
        if parts == 1 && !(m <= tile && pieces > 1 && self.n <= PIECE) {
            return None;
        }
        let bytes = pieces * parts * tile * self.n * 4;
        let at = params.sums_at.get();
        if at + bytes > sums.len() {
            return None;
        }
        params.sums_at.set(at + bytes);
        Some((sums, at, parts))
    }

    /// Whether `self` rotates its input as `other` does (both coded matrices of the same width with the same signs): a
    /// rotation made for one serves the other ([`apply_each`]).
    pub fn same_rotation(&self, other: &Linear) -> bool {
        let signs = |w: &Linear| match &w.fmt {
            Format::Trellis { signs, rows1: false, .. } | Format::Bcq { signs, .. } | Format::Tcq { signs, .. } => {
                Some(signs.clone())
            }
            _ => None,
        };
        let (Some(a), Some(b)) = (signs(self), signs(other)) else {
            return false;
        };
        fn bytes(s: &crate::muse::weights::Slice) -> &[u8] {
            // SAFETY: the signs are weights written once at load; no pass writes them while the view lives
            unsafe { &s.buf.as_slice::<u8>()[s.off..s.off + s.len] }
        }
        self.k == other.k && a.len == b.len && bytes(&a) == bytes(&b)
    }
}

/// Products that read the same `x` (`m` rows): each `(w, out, joined)` writes `x W^T` to `out` (bf16), bit for bit what
/// [`Linear::apply`] gives. A coded matrix that is `joined` (it rotates as the one before it does, see
/// [`Linear::same_rotation`]) takes that rotation instead of making its own: a run of such products is one group of
/// [`Linear::apply_rotated_group`] after one rotation. Ends with a barrier, as `apply` does.
pub fn apply_each(
    enc: &Encoder,
    pipes: &Pipes,
    params: &Params,
    x: Arg,
    m: usize,
    mats: &[(&Linear, Arg, bool)],
) -> Result<()> {
    let coded = |w: &Linear| w.quantized().is_ok();
    let mut i = 0;
    while i < mats.len() {
        let (w, out, _) = mats[i];
        if !coded(w) {
            w.apply(enc, pipes, params, x, out, m, false)?;
            i += 1;
            continue;
        }
        // the products after `w` that take its rotation
        let mut j = i + 1;
        while j < mats.len() && mats[j].2 && coded(mats[j].0) {
            debug_assert!(mats[j - 1].0.same_rotation(mats[j].0), "a joined product rotates as the one before it");
            j += 1;
        }
        if i > 0 {
            // (the products before read the rotation this one overwrites)
            enc.barrier();
        }
        w.rotate(enc, pipes, params, x, m)?;
        enc.barrier();
        let group: Vec<(&Linear, Arg)> = mats[i..j].iter().map(|&(w, out, _)| (w, out)).collect();
        Linear::apply_rotated_group(enc, pipes, params, &group, m, false)?;
        i = j;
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
