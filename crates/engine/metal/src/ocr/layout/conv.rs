//! Convolutions and linear layers of the layout model: batch norm folded into the weights (float, then fp16), the pipelines,
//! and the encoding of one layer (patches, product, bias + activation). A feature map is rows = pixels, `ld` values a
//! row, its `c` channels from column `off` (so a layer can write into the middle of a wider buffer).
use std::{cell::RefCell, collections::HashMap};

use crate::device::gpu::{Arg, Buffer, Gpu, Pipeline, Result};
use crate::ocr::hf::Hf;
use crate::specs::{
    layout::*,
    prefill::{build, Enc, DENSE_MATMUL_PREFILL_NAX},
};

/// Rows of a product are rounded up to this.
pub(super) const TILE: usize = 64;
/// Activation codes of the kernels.
pub(super) const NONE: i64 = 0;
pub(super) const RELU: i64 = 1;
pub(super) const SILU: i64 = 2;
pub(super) const GELU: i64 = 3;

/// A whole buffer as a kernel argument.
pub(super) fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// A feature map: `h` x `w` rows of `ld` values, channels `off..off + c`, starting `row0` rows into the buffer.
#[derive(Clone)]
pub(super) struct Fm {
    pub buf: Buffer,
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub ld: usize,
    pub off: usize,
    pub row0: usize,
}

impl Fm {
    pub fn new(buf: &Buffer, h: usize, w: usize, c: usize, ld: usize) -> Fm {
        Fm { buf: buf.clone(), h, w, c, ld, off: 0, row0: 0 }
    }
    /// The same rows, `c` channels from column `off` of this map.
    pub fn at(&self, off: usize, c: usize) -> Fm {
        Fm { off: self.off + off, c, ..self.clone() }
    }
    pub fn rows(&self) -> usize {
        self.h * self.w
    }
    pub fn arg(&self) -> Arg<'_> {
        Arg { buf: &self.buf, offset: self.row0 * self.ld * 2 }
    }
}

/// The kernels' pipelines.
pub(super) struct Pipes {
    gemm: HashMap<(usize, usize), Pipeline>,
    interleave: Pipeline,
    /// 8 values a thread, 1 value a thread
    im2col: [Pipeline; 2],
    /// [act][residual]
    bias_act: Vec<Pipeline>,
    /// relu, none
    depthwise: [Pipeline; 2],
    pool: Pipeline,
    /// copy, upsample 2x
    copy: [Pipeline; 2],
    add_rows: Pipeline,
    /// (residual, no mask), (no residual, mask)
    layernorm: [Pipeline; 2],
    pub attention: Pipeline,
    pub deform: Pipeline,
    pub query_heads: Pipeline,
    pub topk: Pipeline,
    pub gather: Pipeline,
    /// first (from the logits), then each refinement
    pub reference: [Pipeline; 2],
    /// successor (diagonal masked), relative (antisymmetric)
    pub pairs: [Pipeline; 2],
    pub adjacency: Pipeline,
    pub product: Pipeline,
    pub fuse: Pipeline,
}

impl Pipes {
    /// Compiles the kernels and the products of the (K, N) shapes `gemms`.
    pub fn build(gpu: &Gpu, gemms: &[(usize, usize)]) -> Result<Pipes> {
        let mut insts: Vec<_> =
            gemms.iter().map(|&(k, n)| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64])).collect();
        insts.push(LAYOUT_IMAGE_INTERLEAVE.instance(&[]));
        insts.push(LAYOUT_CONV_IM2COL.instance(&[8]));
        insts.push(LAYOUT_CONV_IM2COL.instance(&[1]));
        for act in [NONE, RELU, SILU, GELU] {
            for res in [0, 1] {
                insts.push(LAYOUT_CONV_BIAS_ACT.instance(&[act, res]));
            }
        }
        insts.push(LAYOUT_CONV_DEPTHWISE.instance(&[RELU]));
        insts.push(LAYOUT_CONV_DEPTHWISE.instance(&[NONE]));
        insts.push(LAYOUT_POOL_MAX.instance(&[]));
        insts.push(LAYOUT_COPY_UPSAMPLE.instance(&[1]));
        insts.push(LAYOUT_COPY_UPSAMPLE.instance(&[2]));
        insts.push(LAYOUT_ADD_ROWS.instance(&[]));
        insts.push(LAYOUT_LAYERNORM.instance(&[1, 0]));
        insts.push(LAYOUT_LAYERNORM.instance(&[0, 1]));
        insts.push(LAYOUT_ATTENTION.instance(&[]));
        insts.push(LAYOUT_DEFORM_SAMPLE.instance(&[]));
        insts.push(LAYOUT_QUERY_HEADS.instance(&[]));
        insts.push(LAYOUT_TOPK.instance(&[]));
        insts.push(LAYOUT_QUERY_GATHER.instance(&[]));
        insts.push(LAYOUT_REFERENCE_STEP.instance(&[1]));
        insts.push(LAYOUT_REFERENCE_STEP.instance(&[0]));
        insts.push(LAYOUT_ORDER_PAIR_SCORES.instance(&[0]));
        insts.push(LAYOUT_ORDER_PAIR_SCORES.instance(&[1]));
        insts.push(LAYOUT_ORDER_ADJACENCY.instance(&[]));
        insts.push(LAYOUT_ORDER_PRODUCT.instance(&[]));
        insts.push(LAYOUT_ORDER_FUSE.instance(&[]));
        let mut it = build(gpu, &insts)?.into_iter();
        let gemm = gemms.iter().map(|&s| (s, it.next().expect("one pipeline per instance"))).collect();
        let mut n = || it.next().expect("one pipeline per instance");
        Ok(Pipes {
            gemm,
            interleave: n(),
            im2col: [n(), n()],
            bias_act: (0..8).map(|_| n()).collect(),
            depthwise: [n(), n()],
            pool: n(),
            copy: [n(), n()],
            add_rows: n(),
            layernorm: [n(), n()],
            attention: n(),
            deform: n(),
            query_heads: n(),
            topk: n(),
            gather: n(),
            reference: [n(), n()],
            pairs: [n(), n()],
            adjacency: n(),
            product: n(),
            fuse: n(),
        })
    }
}

/// What a pass needs while it encodes: the encoder, the pipelines, the scratch of the products and the cache of small
/// parameter buffers (the sizes are the same on every run).
pub(super) struct Run<'a> {
    pub gpu: &'a Gpu,
    pub enc: &'a dyn Enc,
    pub p: &'a Pipes,
    /// patches (`rows` x `Kpad`) and a product's output (`rows` x `Npad`)
    pub col: &'a Buffer,
    pub y: &'a Buffer,
    pub prms: &'a RefCell<HashMap<Vec<i32>, Buffer>>,
}

impl Run<'_> {
    /// The int32 parameter block `v` (kept: the sizes repeat from run to run).
    pub fn prm(&self, v: &[i32]) -> Result<Buffer> {
        if let Some(b) = self.prms.borrow().get(v) {
            return Ok(b.clone());
        }
        let b = self.gpu.buffer_from(v)?;
        self.prms.borrow_mut().insert(v.to_vec(), b.clone());
        Ok(b)
    }

    pub fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        self.enc.dispatch(p, args, grid, tg)
    }

    /// y[rows][n] = x[rows][k] W^T (the product kernel; `k`, `n` as the weight's padded sizes).
    pub fn gemm(&self, x: Arg, w: &Buffer, y: Arg, k: usize, n: usize, rows: usize) -> Result<()> {
        let p = self.p.gemm.get(&(k, n)).unwrap_or_else(|| panic!("no product pipeline for K {k} N {n}"));
        self.dispatch(p, &[x, a(w), y], [n, rows.div_ceil(TILE), 1], [128, 1, 1])
    }

    /// dst = act(y + bias) (+ res) for `rows` x `n`; `y` has row stride `ldy`.
    pub fn bias_act(
        &self,
        y: Arg,
        ldy: usize,
        bias: &Buffer,
        act: i64,
        res: Option<&Fm>,
        dst: &Fm,
        n: usize,
    ) -> Result<()> {
        let rows = dst.rows();
        let (ldr, offr) = res.map_or((0, 0), |r| (r.ld, r.off));
        let prm =
            self.prm(&[rows as i32, n as i32, ldy as i32, dst.ld as i32, dst.off as i32, ldr as i32, offr as i32])?;
        let p = &self.p.bias_act[act as usize * 2 + res.is_some() as usize];
        let r = res.map_or(y, |r| r.arg());
        self.dispatch(p, &[y, a(bias), r, a(&prm), dst.arg()], [n, rows, 1], [64, 1, 1])
    }

    pub fn copy(&self, src: &Fm, dst: &Fm, up: usize) -> Result<()> {
        let prm = self.prm(&[
            dst.h as i32,
            dst.w as i32,
            src.c as i32,
            src.ld as i32,
            src.off as i32,
            dst.ld as i32,
            dst.off as i32,
        ])?;
        self.dispatch(&self.p.copy[up - 1], &[src.arg(), a(&prm), dst.arg()], [src.c, dst.rows(), 1], [64, 1, 1])
    }

    pub fn pool(&self, src: &Fm, dst: &Fm) -> Result<()> {
        let prm =
            self.prm(&[src.h as i32, src.w as i32, src.c as i32, src.ld as i32, dst.ld as i32, dst.off as i32])?;
        self.dispatch(&self.p.pool, &[src.arg(), a(&prm), dst.arg()], [src.c, src.rows(), 1], [32, 1, 1])
    }

    pub fn interleave(&self, img: &Buffer, out: &Buffer, pixels: usize) -> Result<()> {
        let prm = self.prm(&[pixels as i32])?;
        self.dispatch(&self.p.interleave, &[a(img), a(&prm), a(out)], [pixels, 1, 1], [256, 1, 1])
    }

    /// out = x + y for the first `n` of `rows` rows (the others zero); all rows of 256 values.
    pub fn add_rows(&self, x: &Buffer, y: &Buffer, out: &Buffer, n: usize, rows: usize) -> Result<()> {
        let prm = self.prm(&[n as i32, 256, 256, 256, 256, rows as i32])?;
        self.dispatch(&self.p.add_rows, &[a(x), a(y), a(&prm), a(out)], [256, rows, 1], [64, 1, 1])
    }

    /// out = LayerNorm(y + bias + res) * g + b (`res` given) or LayerNorm(mask * y + bias) * g + b, rows < `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        y: Arg,
        bias: &Buffer,
        res: Option<Arg>,
        mask: Option<&Buffer>,
        gb: &Norm,
        out: Arg,
        n: usize,
        rows: usize,
    ) -> Result<()> {
        let prm = self.prm(&[n as i32, 256, 256, 256])?;
        let p = &self.p.layernorm[mask.is_some() as usize];
        let (r, m) = (res.unwrap_or(y), mask.unwrap_or(&gb.g));
        self.dispatch(p, &[y, a(bias), r, a(&gb.g), a(&gb.b), a(m), a(&prm), out], [32, rows, 1], [32, 1, 1])
    }
}

/// LayerNorm weights.
pub(super) struct Norm {
    pub g: Buffer,
    pub b: Buffer,
}

impl Norm {
    pub fn load(hf: &Hf, name: &str) -> Result<Norm> {
        Ok(Norm {
            g: hf.vector(&format!("{name}.weight"), 256, 256)?,
            b: hf.vector(&format!("{name}.bias"), 256, 256)?,
        })
    }
}

/// A convolution (or linear layer) before its weights are in fp16: `w` is [cout][k * k * cin] in the order (ky, kx, c).
pub(super) struct Folded {
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
    pub cout: usize,
    pub cin: usize,
    pub k: usize,
}

impl Folded {
    /// The convolution `conv` ([cout][cin][k][k], no bias) followed by the batch norm `bn` (eps 1e-5), folded in float.
    pub fn conv_bn(hf: &Hf, conv: &str, bn: &str, cout: usize, cin: usize, k: usize) -> Result<Folded> {
        let w = hf.f32s(conv, &[cout, cin, k, k])?;
        let (g, b) = (hf.f32s(&format!("{bn}.weight"), &[cout])?, hf.f32s(&format!("{bn}.bias"), &[cout])?);
        let (m, v) =
            (hf.f32s(&format!("{bn}.running_mean"), &[cout])?, hf.f32s(&format!("{bn}.running_var"), &[cout])?);
        let mut out = vec![0f32; cout * k * k * cin];
        let mut bias = vec![0f32; cout];
        for o in 0..cout {
            let s = g[o] / (v[o] + 1e-5).sqrt();
            bias[o] = b[o] - m[o] * s;
            for c in 0..cin {
                for t in 0..k * k {
                    out[(o * k * k + t) * cin + c] = w[(o * cin + c) * k * k + t] * s;
                }
            }
        }
        Ok(Folded { w: out, bias, cout, cin, k })
    }

    /// A depthwise convolution (`conv`: [c][1][k][k]) and its batch norm: weights [c][k * k].
    pub fn depthwise_bn(hf: &Hf, conv: &str, bn: &str, c: usize, k: usize) -> Result<Folded> {
        let w = hf.f32s(conv, &[c, 1, k, k])?;
        let (g, b) = (hf.f32s(&format!("{bn}.weight"), &[c])?, hf.f32s(&format!("{bn}.bias"), &[c])?);
        let (m, v) = (hf.f32s(&format!("{bn}.running_mean"), &[c])?, hf.f32s(&format!("{bn}.running_var"), &[c])?);
        let mut out = w;
        let mut bias = vec![0f32; c];
        for o in 0..c {
            let s = g[o] / (v[o] + 1e-5).sqrt();
            bias[o] = b[o] - m[o] * s;
            out[o * k * k..][..k * k].iter_mut().for_each(|x| *x *= s);
        }
        Ok(Folded { w: out, bias, cout: c, cin: 1, k })
    }

    /// A convolution `name.weight` ([cout][cin][k][k]) with `name.bias` and no batch norm.
    pub fn conv_bias(hf: &Hf, name: &str, cout: usize, cin: usize, k: usize) -> Result<Folded> {
        let w = hf.f32s(&format!("{name}.weight"), &[cout, cin, k, k])?;
        let mut out = vec![0f32; cout * k * k * cin];
        for o in 0..cout {
            for c in 0..cin {
                for t in 0..k * k {
                    out[(o * k * k + t) * cin + c] = w[(o * cin + c) * k * k + t];
                }
            }
        }
        Ok(Folded { w: out, bias: hf.f32s(&format!("{name}.bias"), &[cout])?, cout, cin, k })
    }

    /// A linear layer `name.weight` [n][k] with `name.bias`; `bias` false: a convolution without one (zeros).
    pub fn linear(hf: &Hf, name: &str, n: usize, k: usize) -> Result<Folded> {
        Ok(Folded {
            w: hf.f32s(&format!("{name}.weight"), &[n, k])?,
            bias: hf.f32s(&format!("{name}.bias"), &[n])?,
            cout: n,
            cin: k,
            k: 1,
        })
    }

    /// A 3x3 convolution with the 1 x 1 convolution `one` added at its centre (RepVGG: the two branches summed are one
    /// convolution).
    pub fn plus_centre(mut self, one: &Folded) -> Folded {
        assert!(self.k == 3 && one.k == 1 && self.cin == one.cin && self.cout == one.cout);
        for o in 0..self.cout {
            for c in 0..self.cin {
                self.w[(o * 9 + 4) * self.cin + c] += one.w[o * self.cin + c];
            }
            self.bias[o] += one.bias[o];
        }
        self
    }

    /// The outputs of `parts` one after the other (their inputs are the same).
    pub fn stack(parts: &[Folded]) -> Folded {
        let (cin, k) = (parts[0].cin, parts[0].k);
        let mut f = Folded { w: vec![], bias: vec![], cout: 0, cin, k };
        for p in parts {
            assert!(p.cin == cin && p.k == k);
            f.w.extend(&p.w);
            f.bias.extend(&p.bias);
            f.cout += p.cout;
        }
        f
    }
}

/// A convolution or linear layer on the product: weights [Npad][Kpad] (fp16), bias [N].
pub(super) struct Conv {
    pub w: Buffer,
    pub bias: Buffer,
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
    pub kpad: usize,
    pub npad: usize,
    pub act: i64,
}

/// The (K, N) shapes of the products the layers need.
#[derive(Default)]
pub(super) struct Plan {
    pub gemms: std::collections::BTreeSet<(usize, usize)>,
}

impl Conv {
    /// `kpad`: the product's K, at least `k * k * cin` rounded up to 64; a layer fed straight from a wider buffer gives
    /// the buffer's row width (the weights' extra columns are zero).
    pub fn new(
        hf: &Hf,
        plan: &mut Plan,
        f: &Folded,
        act: i64,
        stride: usize,
        pad: usize,
        dil: usize,
        kpad: usize,
    ) -> Result<Conv> {
        let kk = f.k * f.k * f.cin;
        assert!(kpad >= kk && kpad.is_multiple_of(64), "K {kpad} for {kk} values");
        let npad = f.cout.next_multiple_of(128);
        plan.gemms.insert((kpad, npad));
        Ok(Conv {
            w: hf.half_matrix(&f.w, f.cout, kk, npad, kpad)?,
            bias: hf.half_matrix(&f.bias, 1, f.cout, 1, f.cout)?,
            cin: f.cin,
            cout: f.cout,
            k: f.k,
            stride,
            pad,
            dil,
            kpad,
            npad,
            act,
        })
    }

    /// A 1 x 1 layer or a convolution with the smallest K.
    pub fn simple(hf: &Hf, plan: &mut Plan, f: &Folded, act: i64, stride: usize, pad: usize) -> Result<Conv> {
        Conv::new(hf, plan, f, act, stride, pad, 1, (f.k * f.k * f.cin).next_multiple_of(64))
    }

    /// dst = act(conv(src)) (+ res); `dst` gives the output size (rows `dst.h * dst.w`, taps beyond the image are zero).
    pub fn run(&self, r: &Run, src: &Fm, dst: &Fm, res: Option<&Fm>) -> Result<()> {
        let rows = dst.rows();
        let direct = self.k == 1 && self.stride == 1 && src.off == 0 && src.ld == self.kpad && src.row0 == 0;
        if direct {
            return self.run_rows(r, src.arg(), dst, res);
        }
        assert_eq!(src.c, self.cin);
        let prm = r.prm(&[
            src.h as i32,
            src.w as i32,
            src.c as i32,
            src.ld as i32,
            src.off as i32,
            self.k as i32,
            self.stride as i32,
            self.pad as i32,
            self.dil as i32,
            dst.w as i32,
            self.kpad as i32,
            rows as i32,
        ])?;
        let wide = [src.c, src.ld, src.off, self.kpad].iter().all(|v| v % 8 == 0);
        let v = if wide { 8 } else { 1 };
        r.dispatch(&r.p.im2col[!wide as usize], &[src.arg(), a(&prm), a(r.col)], [self.kpad / v, rows, 1], [64, 1, 1])?;
        self.run_rows(r, a(r.col), dst, res)
    }

    /// The product of rows `x` (K = `kpad` values each) and the bias and activation, into `dst`.
    pub fn run_rows(&self, r: &Run, x: Arg, dst: &Fm, res: Option<&Fm>) -> Result<()> {
        r.gemm(x, &self.w, a(r.y), self.kpad, self.npad, dst.rows())?;
        r.bias_act(a(r.y), self.npad, &self.bias, self.act, res, dst, self.cout)
    }
}

/// A depthwise convolution.
pub(super) struct Depthwise {
    pub w: Buffer,
    pub bias: Buffer,
    pub c: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub relu: bool,
}

impl Depthwise {
    pub fn new(hf: &Hf, f: &Folded, stride: usize, relu: bool) -> Result<Depthwise> {
        let kk = f.k * f.k;
        Ok(Depthwise {
            w: hf.half_matrix(&f.w, f.cout, kk, f.cout, kk)?,
            bias: hf.half_matrix(&f.bias, 1, f.cout, 1, f.cout)?,
            c: f.cout,
            k: f.k,
            stride,
            pad: (f.k - 1) / 2,
            relu,
        })
    }

    pub fn run(&self, r: &Run, src: &Fm, dst: &Fm) -> Result<()> {
        assert_eq!(src.c, self.c);
        let prm = r.prm(&[
            src.h as i32,
            src.w as i32,
            self.c as i32,
            src.ld as i32,
            src.off as i32,
            dst.h as i32,
            dst.w as i32,
            dst.ld as i32,
            dst.off as i32,
            self.k as i32,
            self.stride as i32,
            self.pad as i32,
        ])?;
        let p = &r.p.depthwise[!self.relu as usize];
        r.dispatch(p, &[src.arg(), a(&self.w), a(&self.bias), a(&prm), dst.arg()], [self.c, dst.rows(), 1], [64, 1, 1])
    }
}
