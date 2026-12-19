//! Query selection and the decoder: the encoder memory's class scores and quads, the 300 best positions, six decoder
//! layers (self attention, multi-scale deformable attention, feed forward; quads refined by their own head after each
//! layer), the class head and the two reading-order heads.
use crate::device::gpu::{Arg, Buffer, Gpu, Result};
use crate::ocr::hf::Hf;

use super::conv::{a, Conv, Fm, Folded, Norm, Plan, Run, NONE, RELU, TILE};
use super::encoder::{D, POSITIONS, SIDES};

pub const QUERIES: usize = 300;
pub const CLASSES: usize = 25;
pub const COORDS: usize = 10;
const LAYERS: usize = 6;
const QP: usize = 320;

struct Layer {
    qk: Conv,
    v: Conv,
    out: Conv,
    ln1: Norm,
    /// sampling offsets (192) and attention logits (96)
    ow: Conv,
    value: Conv,
    cross_out: Conv,
    ln2: Norm,
    fc1: Conv,
    fc2: Conv,
    ln3: Norm,
    bbox: [Conv; 3],
}

pub(super) struct Decoder {
    // query selection
    enc_output: Conv,
    enc_ln: Norm,
    score: Conv,
    bbox: [Conv; 3],
    anchor: Buffer,
    mask: Buffer,
    // decoder
    pos_head: [Conv; 2],
    layers: Vec<Layer>,
    class: Conv,
    succ_proj: Conv,
    succ_pair: Conv,
    rel_proj: Conv,
    rel_pair: Conv,
    /// the closure weight and the damping of the order fusion
    closure: Buffer,
    damping: Buffer,
}

/// The decoder's buffers (rows of the queries rounded up to 320).
pub(super) struct DecoderMaps {
    mem: Fm,
    cls_y: Buffer,
    box_y: Buffer,
    t1: Fm,
    t2: Fm,
    pub cls: Buffer,
    pub coord: Buffer,
    score: Buffer,
    idx: Buffer,
    pub init: Buffer,
    target: Fm,
    quad: Buffer,
    pos_in: Fm,
    rect: Buffer,
    pub hist: Buffer,
    pm: Fm,
    pos: Fm,
    xp: Fm,
    qk: Fm,
    v: Fm,
    attn: Fm,
    h1: Fm,
    h2: Fm,
    ow: Fm,
    val: Fm,
    ca: Fm,
    f: Fm,
    d1: Fm,
    d2: Fm,
    delta: Buffer,
    /// every layer's output
    pub hs: Vec<Fm>,
    pub logits: Fm,
    sp: Fm,
    qks: Fm,
    rp: Fm,
    qkr: Fm,
    pub succ: Buffer,
    rel0: Buffer,
    adj: Buffer,
    p1: Buffer,
    p2: Buffer,
    pub rel: Buffer,
}

fn rows(gpu: &Gpu, n: usize, c: usize) -> Result<Fm> {
    Ok(Fm::new(&gpu.buffer(n.next_multiple_of(TILE) * c * 2)?, 1, n, c, c))
}

impl DecoderMaps {
    pub fn indices(&self) -> Vec<i32> {
        self.idx.to_vec()
    }

    pub fn new(gpu: &Gpu) -> Result<DecoderMaps> {
        let q = |c: usize| rows(gpu, QUERIES, c);
        let n2 = QUERIES * QUERIES * 4;
        Ok(DecoderMaps {
            mem: rows(gpu, POSITIONS, D)?,
            cls_y: gpu.buffer(POSITIONS.next_multiple_of(TILE) * 128 * 2)?,
            box_y: gpu.buffer(POSITIONS.next_multiple_of(TILE) * 128 * 2)?,
            t1: rows(gpu, POSITIONS, D)?,
            t2: rows(gpu, POSITIONS, D)?,
            cls: gpu.buffer(POSITIONS * CLASSES * 4)?,
            coord: gpu.buffer(POSITIONS * COORDS * 4)?,
            score: gpu.buffer(POSITIONS * 4)?,
            idx: gpu.buffer(QUERIES * 4)?,
            init: gpu.buffer(QUERIES * COORDS * 4)?,
            target: q(D)?,
            quad: gpu.buffer(QUERIES * COORDS * 4)?,
            pos_in: q(128)?,
            rect: gpu.buffer(QUERIES * 4 * 4)?,
            hist: gpu.buffer(LAYERS * QUERIES * COORDS * 4)?,
            pm: q(512)?,
            pos: q(D)?,
            xp: q(D)?,
            qk: q(512)?,
            v: q(D)?,
            attn: q(D)?,
            h1: q(D)?,
            h2: q(D)?,
            ow: q(288)?,
            val: rows(gpu, POSITIONS, D)?,
            ca: q(D)?,
            f: q(1024)?,
            d1: q(D)?,
            d2: q(D)?,
            delta: gpu.buffer(QP * 128 * 2)?,
            hs: (0..LAYERS).map(|_| q(D)).collect::<Result<_>>()?,
            logits: q(CLASSES)?,
            sp: q(D)?,
            qks: q(128)?,
            rp: q(D)?,
            qkr: q(128)?,
            succ: gpu.buffer(n2)?,
            rel0: gpu.buffer(n2)?,
            adj: gpu.buffer(n2)?,
            p1: gpu.buffer(n2)?,
            p2: gpu.buffer(n2)?,
            rel: gpu.buffer(n2)?,
        })
    }
}

fn lin(hf: &Hf, plan: &mut Plan, name: &str, n: usize, k: usize, act: i64) -> Result<Conv> {
    Conv::simple(hf, plan, &Folded::linear(hf, name, n, k)?, act, 1, 0)
}

/// The query and key projections (64 values each) of an order head, as one product.
fn pair(hf: &Hf, plan: &mut Plan, name: &str) -> Result<Conv> {
    let f = |n: &str| Folded::linear(hf, &format!("{name}.{n}"), 64, D);
    Conv::simple(hf, plan, &Folded::stack(&[f("q_proj")?, f("k_proj")?]), NONE, 1, 0)
}

fn mlp(hf: &Hf, plan: &mut Plan, name: &str, out: usize) -> Result<[Conv; 3]> {
    Ok([
        lin(hf, plan, &format!("{name}.layers.0"), D, D, RELU)?,
        lin(hf, plan, &format!("{name}.layers.1"), D, D, RELU)?,
        lin(hf, plan, &format!("{name}.layers.2"), out, D, NONE)?,
    ])
}

/// The 10-value anchors (in logit space) and the validity mask of the 13,125 memory positions: a square of side
/// 0.05 * 2^level around every cell's centre, valid when all values are inside (0.01, 0.99); invalid ones get the
/// largest float. Computed in float as the original does.
fn anchors() -> (Vec<f32>, Vec<f32>) {
    let (mut anchor, mut mask) = (Vec::with_capacity(POSITIONS * COORDS), Vec::with_capacity(POSITIONS));
    let (eps, hi) = (0.01f32, (1.0f64 - 0.01) as f32);
    for (level, &side) in SIDES.iter().enumerate() {
        let half = 0.05f64 * 2f64.powi(level as i32) / 2.0;
        let corners = [0.5 - half, 0.5 - half, 0.5 + half, 0.5 - half, 0.5 + half, 0.5 + half, 0.5 - half, 0.5 + half];
        for y in 0..side {
            for x in 0..side {
                let mut v = [0f32; COORDS];
                v[0] = (x as f32 + 0.5) / side as f32;
                v[1] = (y as f32 + 0.5) / side as f32;
                for (d, c) in v[2..].iter_mut().zip(corners) {
                    *d = c as f32;
                }
                let ok = v.iter().all(|&t| t > eps && t < hi);
                mask.push(ok as u8 as f32);
                anchor.extend(v.iter().map(|&t| if ok { (t / (1.0 - t)).ln() } else { f32::MAX }));
            }
        }
    }
    (anchor, mask)
}

impl Decoder {
    pub fn load(hf: &Hf, gpu: &Gpu, plan: &mut Plan) -> Result<Decoder> {
        let m = "model";
        let d = "model.decoder";
        let (anchor, mask) = anchors();
        let pos0 = Folded::linear(hf, &format!("{d}.query_pos_head.layers.0"), 2 * D, COORDS)?;
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("{d}.layers.{l}");
            let sa = |n: &str| Folded::linear(hf, &format!("{p}.self_attn.{n}"), D, D);
            let ca = |n: &str, out: usize| Folded::linear(hf, &format!("{p}.encoder_attn.{n}"), out, D);
            layers.push(Layer {
                qk: Conv::simple(hf, plan, &Folded::stack(&[sa("q_proj")?, sa("k_proj")?]), NONE, 1, 0)?,
                v: Conv::simple(hf, plan, &sa("v_proj")?, NONE, 1, 0)?,
                out: Conv::simple(hf, plan, &sa("out_proj")?, NONE, 1, 0)?,
                ln1: Norm::load(hf, &format!("{p}.self_attn_layer_norm"))?,
                ow: Conv::simple(
                    hf,
                    plan,
                    &Folded::stack(&[ca("sampling_offsets", 192)?, ca("attention_weights", 96)?]),
                    NONE,
                    1,
                    0,
                )?,
                value: Conv::simple(hf, plan, &ca("value_proj", D)?, NONE, 1, 0)?,
                cross_out: Conv::simple(hf, plan, &ca("output_proj", D)?, NONE, 1, 0)?,
                ln2: Norm::load(hf, &format!("{p}.encoder_attn_layer_norm"))?,
                fc1: lin(hf, plan, &format!("{p}.fc1"), 1024, D, RELU)?,
                fc2: lin(hf, plan, &format!("{p}.fc2"), D, 1024, NONE)?,
                ln3: Norm::load(hf, &format!("{p}.final_layer_norm"))?,
                bbox: mlp(hf, plan, &format!("{d}.bbox_embed.{l}"), COORDS)?,
            });
        }
        Ok(Decoder {
            enc_output: lin(hf, plan, &format!("{m}.enc_output.0"), D, D, NONE)?,
            enc_ln: Norm::load(hf, &format!("{m}.enc_output.1"))?,
            score: lin(hf, plan, &format!("{m}.enc_score_head"), CLASSES, D, NONE)?,
            bbox: mlp(hf, plan, &format!("{m}.enc_bbox_head"), COORDS)?,
            anchor: gpu.buffer_from(&anchor)?,
            mask: gpu.buffer_from(&mask)?,
            pos_head: [
                Conv::new(hf, plan, &pos0, RELU, 1, 0, 1, 128)?,
                lin(hf, plan, &format!("{d}.query_pos_head.layers.1"), D, 2 * D, NONE)?,
            ],
            layers,
            class: lin(hf, plan, &format!("{d}.class_embed.5"), CLASSES, D, NONE)?,
            succ_proj: lin(hf, plan, &format!("{m}.decoder_roor_order_head.5"), D, D, NONE)?,
            succ_pair: pair(hf, plan, &format!("{m}.decoder_roor_global_pointer"))?,
            rel_proj: lin(hf, plan, &format!("{m}.decoder_order_head.5"), D, D, NONE)?,
            rel_pair: pair(hf, plan, &format!("{m}.decoder_global_pointer"))?,
            closure: gpu.buffer_from(&hf.f32s(&format!("{m}.s2r_fusion.a"), &[1])?)?,
            damping: gpu.buffer_from(&[0.5f32])?,
        })
    }

    /// Query selection on the encoder's memory `memory` (13,125 rows), then the decoder.
    pub fn run(&self, r: &Run, memory: &Fm, m: &DecoderMaps) -> Result<()> {
        let n = POSITIONS;
        // output_memory = LayerNorm(enc_output(valid * memory)); class scores and quads; the best 300
        let e = &self.enc_output;
        r.gemm(memory.arg(), &e.w, a(r.y), e.kpad, e.npad, n)?;
        r.layernorm(a(r.y), &e.bias, None, Some(&self.mask), &self.enc_ln, a(&m.mem.buf), n, n.next_multiple_of(TILE))?;
        r.gemm(a(&m.mem.buf), &self.score.w, a(&m.cls_y), D, 128, n)?;
        self.bbox[0].run(r, &m.mem, &m.t1, None)?;
        self.bbox[1].run(r, &m.t1, &m.t2, None)?;
        r.gemm(a(&m.t2.buf), &self.bbox[2].w, a(&m.box_y), D, 128, n)?;
        let prm = r.prm(&[n as i32, 128, 128])?;
        r.dispatch(
            &r.p.query_heads,
            &[
                a(&m.cls_y),
                a(&self.score.bias),
                a(&m.box_y),
                a(&self.bbox[2].bias),
                a(&self.anchor),
                a(&prm),
                a(&m.cls),
                a(&m.coord),
                a(&m.score),
            ],
            [n, 1, 1],
            [64, 1, 1],
        )?;
        let prm = r.prm(&[n as i32, QUERIES as i32])?;
        r.dispatch(&r.p.topk, &[a(&m.score), a(&prm), a(&m.idx)], [1024, 1, 1], [1024, 1, 1])?;
        let prm = r.prm(&[QUERIES as i32])?;
        r.dispatch(
            &r.p.gather,
            &[a(&m.mem.buf), a(&m.idx), a(&m.coord), a(&prm), a(&m.target.buf), a(&m.init)],
            [D, QP, 1],
            [64, 1, 1],
        )?;
        self.reference(r, m, None, 0)?;
        for (l, layer) in self.layers.iter().enumerate() {
            let h = if l == 0 { &m.target } else { &m.hs[l - 1] };
            self.pos_head[0].run(r, &m.pos_in, &m.pm, None)?;
            self.pos_head[1].run(r, &m.pm, &m.pos, None)?;
            self.layer(r, layer, h, memory, m, l)?;
            let hn = &m.hs[l];
            layer.bbox[0].run(r, hn, &m.d1, None)?;
            layer.bbox[1].run(r, &m.d1, &m.d2, None)?;
            r.gemm(a(&m.d2.buf), &layer.bbox[2].w, a(&m.delta), D, 128, QUERIES)?;
            self.reference(r, m, Some(&layer.bbox[2].bias), l)?;
        }
        self.heads(r, m)
    }

    /// The first reference quads (`bias` None) or the refinement of layer `l`.
    fn reference(&self, r: &Run, m: &DecoderMaps, bias: Option<&Buffer>, l: usize) -> Result<()> {
        let prm = r.prm(&[QUERIES as i32, 128, l as i32])?;
        let b = bias.unwrap_or(&m.delta);
        r.dispatch(
            &r.p.reference[bias.is_none() as usize ^ 1],
            &[a(&m.delta), a(b), a(&m.init), a(&prm), a(&m.quad), a(&m.pos_in.buf), a(&m.rect), a(&m.hist)],
            [QUERIES, 1, 1],
            [64, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, r: &Run, l: &Layer, h: &Fm, memory: &Fm, m: &DecoderMaps, i: usize) -> Result<()> {
        let n = QUERIES;
        // self attention, position embedding on q and k
        r.add_rows(&h.buf, &m.pos.buf, &m.xp.buf, n, QP)?;
        l.qk.run(r, &m.xp, &m.qk, None)?;
        l.v.run(r, h, &m.v, None)?;
        let prm = r.prm(&[n as i32, 512, 512, 256, 256])?;
        let k = Arg { buf: &m.qk.buf, offset: D * 2 };
        r.dispatch(&r.p.attention, &[a(&m.qk.buf), k, a(&m.v.buf), a(&prm), a(&m.attn.buf)], [128, n, 8], [128, 1, 1])?;
        r.gemm(a(&m.attn.buf), &l.out.w, a(r.y), l.out.kpad, l.out.npad, n)?;
        r.layernorm(a(r.y), &l.out.bias, Some(a(&h.buf)), None, &l.ln1, a(&m.h1.buf), n, QP)?;
        // deformable attention on the memory
        r.add_rows(&m.h1.buf, &m.pos.buf, &m.xp.buf, n, QP)?;
        l.ow.run(r, &m.xp, &m.ow, None)?;
        l.value.run(r, memory, &m.val, None)?;
        let [s0, s1, s2] = SIDES;
        let prm = r.prm(&[
            288,
            s0 as i32,
            s0 as i32,
            0,
            s1 as i32,
            s1 as i32,
            (s0 * s0) as i32,
            s2 as i32,
            s2 as i32,
            (s0 * s0 + s1 * s1) as i32,
        ])?;
        r.dispatch(
            &r.p.deform,
            &[a(&m.val.buf), a(&m.ow.buf), a(&m.rect), a(&prm), a(&m.ca.buf)],
            [256, n, 1],
            [32, 1, 1],
        )?;
        r.gemm(a(&m.ca.buf), &l.cross_out.w, a(r.y), l.cross_out.kpad, l.cross_out.npad, n)?;
        r.layernorm(a(r.y), &l.cross_out.bias, Some(a(&m.h1.buf)), None, &l.ln2, a(&m.h2.buf), n, QP)?;
        // feed forward
        l.fc1.run(r, &m.h2, &m.f, None)?;
        r.gemm(a(&m.f.buf), &l.fc2.w, a(r.y), l.fc2.kpad, l.fc2.npad, n)?;
        r.layernorm(a(r.y), &l.fc2.bias, Some(a(&m.h2.buf)), None, &l.ln3, a(&m.hs[i].buf), n, QP)
    }

    /// Class logits and the two reading-order heads on the last layer's output.
    fn heads(&self, r: &Run, m: &DecoderMaps) -> Result<()> {
        let last = &m.hs[LAYERS - 1];
        self.class.run(r, last, &m.logits, None)?;
        let n = QUERIES as i32;
        self.succ_proj.run(r, last, &m.sp, None)?;
        self.succ_pair.run(r, &m.sp, &m.qks, None)?;
        self.rel_proj.run(r, last, &m.rp, None)?;
        self.rel_pair.run(r, &m.rp, &m.qkr, None)?;
        let prm = r.prm(&[n, 128])?;
        let t = [16, 16, 1];
        let grid = [QUERIES, QUERIES, 1];
        r.dispatch(&r.p.pairs[0], &[a(&m.qks.buf), a(&prm), a(&m.succ)], grid, t)?;
        r.dispatch(&r.p.pairs[1], &[a(&m.qkr.buf), a(&prm), a(&m.rel0)], grid, t)?;
        let prm = r.prm(&[n])?;
        r.dispatch(&r.p.adjacency, &[a(&m.succ), a(&prm), a(&m.adj)], [128, QUERIES, 1], [128, 1, 1])?;
        r.dispatch(&r.p.product, &[a(&m.adj), a(&m.adj), a(&self.damping), a(&prm), a(&m.p1)], grid, t)?;
        r.dispatch(&r.p.product, &[a(&m.adj), a(&m.p1), a(&self.damping), a(&prm), a(&m.p2)], grid, t)?;
        r.dispatch(
            &r.p.fuse,
            &[a(&m.adj), a(&m.p1), a(&m.p2), a(&m.rel0), a(&self.closure), a(&prm), a(&m.rel)],
            grid,
            t,
        )
    }
}
