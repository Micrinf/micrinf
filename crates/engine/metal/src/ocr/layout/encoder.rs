//! The hybrid encoder (RT-DETR): the input projections of the three backbone maps, one transformer layer (AIFI) on the
//! coarsest map, the top-down FPN and the bottom-up PAN of CSP-RepVGG blocks, and the projections to the decoder.
use crate::device::gpu::{Buffer, Gpu, Result};
use crate::ocr::hf::Hf;

use super::backbone::BackboneMaps;
use super::conv::{a, Conv, Fm, Folded, Norm, Plan, Run, GELU, NONE, SILU, TILE};

/// Sides of the three maps (strides 8, 16, 32 of the 800 pixels) and the width of the encoder.
pub const SIDES: [usize; 3] = [100, 50, 25];
pub const D: usize = 256;
/// Positions of the three maps one after the other, and the rows of the decoder's memory (rounded up to 64).
pub const POSITIONS: usize = 100 * 100 + 50 * 50 + 25 * 25;

/// A CSP layer: two 1 x 1 convolutions of the input (stacked into one product), three RepVGG blocks (a 3 x 3 and a
/// 1 x 1 convolution, summed: one 3 x 3) on the first, the sum with the second.
struct Csp {
    conv12: Conv,
    reps: [Conv; 3],
}

struct Aifi {
    qk: Conv,
    v: Conv,
    out: Conv,
    ln1: Norm,
    fc1: Conv,
    fc2: Conv,
    ln2: Norm,
    /// the sine position embedding of the 25 x 25 map, rows of 256
    pos: Buffer,
}

pub(super) struct Encoder {
    proj: [Conv; 3],
    aifi: Aifi,
    lateral: [Conv; 2],
    fpn: [Csp; 2],
    down: [Conv; 2],
    pan: [Csp; 2],
    dproj: [Conv; 3],
}

/// The encoder's buffers.
pub(super) struct EncoderMaps {
    /// the projected maps of the first two levels sit in the FPN's concatenations; the third is the AIFI's input
    x: Fm,
    xp: Fm,
    qk: Fm,
    v: Fm,
    attn: Fm,
    x1: Fm,
    f: Fm,
    feat2: Fm,
    lat0: Fm,
    lat1: Fm,
    fcat0: Fm,
    fcat1: Fm,
    pcat0: Fm,
    pcat1: Fm,
    /// a CSP layer's middle map (512 channels) per layer
    t: [Fm; 4],
    fpn0: Fm,
    fpn1: Fm,
    pan1: Fm,
    pan2: Fm,
    /// the decoder's memory: the three maps after their projections, rows of 256
    pub memory: Fm,
}

fn map(gpu: &Gpu, side: usize, c: usize) -> Result<Fm> {
    Ok(Fm::new(&gpu.buffer((side * side).next_multiple_of(TILE) * c * 2)?, side, side, c, c))
}

impl EncoderMaps {
    pub fn new(gpu: &Gpu) -> Result<EncoderMaps> {
        let [s0, s1, s2] = SIDES;
        Ok(EncoderMaps {
            x: map(gpu, s2, D)?,
            xp: map(gpu, s2, D)?,
            qk: map(gpu, s2, 2 * D)?,
            v: map(gpu, s2, D)?,
            attn: map(gpu, s2, D)?,
            x1: map(gpu, s2, D)?,
            f: map(gpu, s2, 1024)?,
            feat2: map(gpu, s2, D)?,
            lat0: map(gpu, s2, D)?,
            lat1: map(gpu, s1, D)?,
            fcat0: map(gpu, s1, 2 * D)?,
            fcat1: map(gpu, s0, 2 * D)?,
            pcat0: map(gpu, s1, 2 * D)?,
            pcat1: map(gpu, s2, 2 * D)?,
            t: [map(gpu, s1, 2 * D)?, map(gpu, s0, 2 * D)?, map(gpu, s1, 2 * D)?, map(gpu, s2, 2 * D)?],
            fpn0: map(gpu, s1, D)?,
            fpn1: map(gpu, s0, D)?,
            pan1: map(gpu, s1, D)?,
            pan2: map(gpu, s2, D)?,
            memory: Fm::new(&gpu.buffer(POSITIONS.next_multiple_of(TILE) * D * 2)?, 1, POSITIONS, D, D),
        })
    }

    /// The encoder's three output maps (before the decoder's projections): 100 x 100, 50 x 50 and 25 x 25.
    pub fn outputs(&self) -> [&Fm; 3] {
        [&self.fpn1, &self.pan1, &self.pan2]
    }
    pub fn after_input_proj(&self) -> [Fm; 3] {
        [self.fcat1.at(D, D), self.fcat0.at(D, D), self.x.clone()]
    }
    pub fn aifi_out(&self) -> &Fm {
        &self.feat2
    }
}

fn linear(hf: &Hf, plan: &mut Plan, name: &str, n: usize, k: usize, act: i64) -> Result<Conv> {
    Conv::simple(hf, plan, &Folded::linear(hf, name, n, k)?, act, 1, 0)
}

fn conv_norm(hf: &Hf, plan: &mut Plan, name: &str, cout: usize, cin: usize, k: usize, stride: usize) -> Result<Conv> {
    let f = Folded::conv_bn(hf, &format!("{name}.conv.weight"), &format!("{name}.norm"), cout, cin, k)?;
    Conv::simple(hf, plan, &f, SILU, stride, (k - 1) / 2)
}

/// RepVGG block `j` of the CSP layer `name`: its 3 x 3 and 1 x 1 convolutions (each with its batch norm) summed.
fn rep(hf: &Hf, plan: &mut Plan, name: &str, j: usize) -> Result<Conv> {
    let p = format!("{name}.bottlenecks.{j}");
    let c3 = Folded::conv_bn(hf, &format!("{p}.conv1.conv.weight"), &format!("{p}.conv1.norm"), D, D, 3)?;
    let c1 = Folded::conv_bn(hf, &format!("{p}.conv2.conv.weight"), &format!("{p}.conv2.norm"), D, D, 1)?;
    Conv::simple(hf, plan, &c3.plus_centre(&c1), SILU, 1, 1)
}

fn proj(hf: &Hf, plan: &mut Plan, name: &str, i: usize, cin: usize) -> Result<Conv> {
    let f = Folded::conv_bn(hf, &format!("{name}.{i}.0.weight"), &format!("{name}.{i}.1"), D, cin, 1)?;
    Conv::simple(hf, plan, &f, NONE, 1, 0)
}

impl Csp {
    fn load(hf: &Hf, plan: &mut Plan, name: &str) -> Result<Csp> {
        let one =
            |n: &str| Folded::conv_bn(hf, &format!("{name}.{n}.conv.weight"), &format!("{name}.{n}.norm"), D, 2 * D, 1);
        let f = Folded::stack(&[one("conv1")?, one("conv2")?]);
        let reps = [rep(hf, plan, name, 0)?, rep(hf, plan, name, 1)?, rep(hf, plan, name, 2)?];
        Ok(Csp { conv12: Conv::simple(hf, plan, &f, SILU, 1, 0)?, reps })
    }

    /// out = rep3(rep2(rep1(conv1 x))) + conv2 x for `x` of 512 channels; `t` holds both branches.
    fn run(&self, r: &Run, x: &Fm, t: &Fm, out: &Fm) -> Result<()> {
        self.conv12.run(r, x, t, None)?;
        let (first, second) = (t.at(0, D), t.at(D, D));
        self.reps[0].run(r, &first, &first, None)?;
        self.reps[1].run(r, &first, &first, None)?;
        self.reps[2].run(r, &first, out, Some(&second))
    }
}

/// The 2-D sine embedding of a `side` x `side` map, [h w][256]: sin and cos of the row, then of the column, 64 each.
fn sine_position(side: usize) -> Vec<f32> {
    let mut v = vec![0f32; side * side * D];
    for p in 0..side * side {
        let (h, w) = ((p / side) as f64, (p % side) as f64);
        for i in 0..D / 4 {
            let om = 1.0 / 10000f64.powf(i as f64 / (D / 4) as f64);
            let row = &mut v[p * D..][..D];
            row[i] = (h * om).sin() as f32;
            row[D / 4 + i] = (h * om).cos() as f32;
            row[D / 2 + i] = (w * om).sin() as f32;
            row[3 * D / 4 + i] = (w * om).cos() as f32;
        }
    }
    v
}

impl Encoder {
    pub fn load(hf: &Hf, plan: &mut Plan) -> Result<Encoder> {
        let e = "model.encoder";
        let l = format!("{e}.encoder.0.layers.0");
        let qkv = |n: &str| Folded::linear(hf, &format!("{l}.self_attn.{n}"), D, D);
        let aifi = Aifi {
            qk: Conv::simple(hf, plan, &Folded::stack(&[qkv("q_proj")?, qkv("k_proj")?]), NONE, 1, 0)?,
            v: Conv::simple(hf, plan, &qkv("v_proj")?, NONE, 1, 0)?,
            out: Conv::simple(hf, plan, &qkv("out_proj")?, NONE, 1, 0)?,
            ln1: Norm::load(hf, &format!("{l}.self_attn_layer_norm"))?,
            fc1: linear(hf, plan, &format!("{l}.fc1"), 1024, D, GELU)?,
            fc2: linear(hf, plan, &format!("{l}.fc2"), D, 1024, NONE)?,
            ln2: Norm::load(hf, &format!("{l}.final_layer_norm"))?,
            pos: hf.half_matrix(&sine_position(SIDES[2]), 625, D, 640, D)?,
        };
        Ok(Encoder {
            proj: [
                proj(hf, plan, "model.encoder_input_proj", 0, 512)?,
                proj(hf, plan, "model.encoder_input_proj", 1, 1024)?,
                proj(hf, plan, "model.encoder_input_proj", 2, 2048)?,
            ],
            aifi,
            lateral: [
                conv_norm(hf, plan, &format!("{e}.lateral_convs.0"), D, D, 1, 1)?,
                conv_norm(hf, plan, &format!("{e}.lateral_convs.1"), D, D, 1, 1)?,
            ],
            fpn: [
                Csp::load(hf, plan, &format!("{e}.fpn_blocks.0"))?,
                Csp::load(hf, plan, &format!("{e}.fpn_blocks.1"))?,
            ],
            down: [
                conv_norm(hf, plan, &format!("{e}.downsample_convs.0"), D, D, 3, 2)?,
                conv_norm(hf, plan, &format!("{e}.downsample_convs.1"), D, D, 3, 2)?,
            ],
            pan: [
                Csp::load(hf, plan, &format!("{e}.pan_blocks.0"))?,
                Csp::load(hf, plan, &format!("{e}.pan_blocks.1"))?,
            ],
            dproj: [
                proj(hf, plan, "model.decoder_input_proj", 0, D)?,
                proj(hf, plan, "model.decoder_input_proj", 1, D)?,
                proj(hf, plan, "model.decoder_input_proj", 2, D)?,
            ],
        })
    }

    /// The backbone's maps -> the encoder's three maps and the decoder's memory (`m.memory`).
    pub fn run(&self, r: &Run, bb: &BackboneMaps, m: &EncoderMaps) -> Result<()> {
        let [f0, f1, f2] = bb.features();
        let [p0, p1, p2] = m.after_input_proj();
        self.proj[0].run(r, f0, &p0, None)?;
        self.proj[1].run(r, f1, &p1, None)?;
        self.proj[2].run(r, f2, &p2, None)?;
        // AIFI on the coarsest map (post-norm transformer layer, position embedding on q and k)
        let al = &self.aifi;
        let n = 625;
        r.add_rows(&m.x.buf, &al.pos, &m.xp.buf, n, 640)?;
        al.qk.run(r, &m.xp, &m.qk, None)?;
        al.v.run(r, &m.x, &m.v, None)?;
        let prm = r.prm(&[n as i32, 512, 512, 256, 256])?;
        let (q, k) = (a(&m.qk.buf), crate::device::gpu::Arg { buf: &m.qk.buf, offset: D * 2 });
        r.dispatch(&r.p.attention, &[q, k, a(&m.v.buf), a(&prm), a(&m.attn.buf)], [128, n, 8], [128, 1, 1])?;
        r.gemm(a(&m.attn.buf), &al.out.w, a(r.y), al.out.kpad, al.out.npad, 640)?;
        r.layernorm(a(r.y), &al.out.bias, Some(a(&m.x.buf)), None, &al.ln1, a(&m.x1.buf), n, 640)?;
        al.fc1.run(r, &m.x1, &m.f, None)?;
        r.gemm(a(&m.f.buf), &al.fc2.w, a(r.y), al.fc2.kpad, al.fc2.npad, 640)?;
        r.layernorm(a(r.y), &al.fc2.bias, Some(a(&m.x1.buf)), None, &al.ln2, a(&m.feat2.buf), n, 640)?;
        // top-down FPN
        self.lateral[0].run(r, &m.feat2, &m.lat0, None)?;
        r.copy(&m.lat0, &m.fcat0.at(0, D), 2)?;
        self.fpn[0].run(r, &m.fcat0, &m.t[0], &m.fpn0)?;
        self.lateral[1].run(r, &m.fpn0, &m.lat1, None)?;
        r.copy(&m.lat1, &m.fcat1.at(0, D), 2)?;
        self.fpn[1].run(r, &m.fcat1, &m.t[1], &m.fpn1)?;
        // bottom-up PAN
        self.down[0].run(r, &m.fpn1, &m.pcat0.at(0, D), None)?;
        r.copy(&m.lat1, &m.pcat0.at(D, D), 1)?;
        self.pan[0].run(r, &m.pcat0, &m.t[2], &m.pan1)?;
        self.down[1].run(r, &m.pan1, &m.pcat1.at(0, D), None)?;
        r.copy(&m.lat0, &m.pcat1.at(D, D), 1)?;
        self.pan[1].run(r, &m.pcat1, &m.t[3], &m.pan2)?;
        // the decoder's memory: the three maps projected, one after the other
        let mut row0 = 0;
        for (i, o) in m.outputs().into_iter().enumerate() {
            let mut dst = m.memory.clone();
            dst.row0 = row0;
            dst.h = o.h;
            dst.w = o.w;
            self.dproj[i].run(r, o, &dst, None)?;
            row0 += o.rows();
        }
        Ok(())
    }
}
