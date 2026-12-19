//! The backbone (HGNetV2): a stem of five small convolutions and four stages of "basic layer" blocks (six convolutions
//! whose outputs are concatenated with the input, squeezed and expanded by two 1 x 1 convolutions). Stages 2 and 3 use
//! light layers (1 x 1, then depthwise 5 x 5). The three last stages' outputs go to the encoder.
use crate::device::gpu::{Buffer, Gpu, Result};
use crate::ocr::hf::Hf;

use super::conv::{Conv, Depthwise, Fm, Folded, Plan, Run, NONE, RELU, TILE};

/// Pixels of the input side.
pub const SIDE: usize = 800;

/// (input channels, middle, output, blocks, kernel, light, downsample) of the stages.
const STAGES: [(usize, usize, usize, usize, usize, bool, bool); 4] = [
    (48, 48, 128, 1, 3, false, false),
    (128, 96, 512, 1, 3, false, true),
    (512, 192, 1024, 3, 5, true, true),
    (1024, 384, 2048, 1, 5, true, true),
];
const LAYERS: usize = 6;

enum Layer {
    Dense(Conv),
    Light(Conv, Depthwise),
}

struct Block {
    layers: Vec<Layer>,
    squeeze: Conv,
    excite: Conv,
    /// channels of the block's input and of each layer's output
    inc: usize,
    mid: usize,
}

struct Stage {
    down: Option<Depthwise>,
    blocks: Vec<Block>,
}

pub(super) struct Backbone {
    stem: [Conv; 5],
    stages: Vec<Stage>,
}

/// The buffers of one stage: a concatenation buffer per block, the middle map of light layers, the squeezed map and
/// the output.
struct StageMaps {
    cats: Vec<Fm>,
    tmp: Fm,
    sq: Fm,
    out: Fm,
}

/// Every buffer of a backbone pass.
pub(super) struct BackboneMaps {
    /// the page as float, planar (written by the host)
    pub image: Buffer,
    page: Fm,
    e: Fm,
    a: Fm,
    cat64: Fm,
    s3: Fm,
    stages: Vec<StageMaps>,
}

fn half_map(gpu: &Gpu, h: usize, w: usize, c: usize, ld: usize) -> Result<Fm> {
    Ok(Fm::new(&gpu.buffer((h * w).next_multiple_of(TILE) * ld * 2)?, h, w, c, ld))
}

impl BackboneMaps {
    pub fn new(gpu: &Gpu) -> Result<BackboneMaps> {
        let image = gpu.buffer(3 * SIDE * SIDE * 4)?;
        let page = half_map(gpu, SIDE, SIDE, 3, 4)?;
        let (e, a, cat64, s3) = (
            half_map(gpu, SIDE / 2, SIDE / 2, 32, 32)?,
            half_map(gpu, SIDE / 2, SIDE / 2, 16, 16)?,
            half_map(gpu, SIDE / 2, SIDE / 2, 64, 64)?,
            half_map(gpu, SIDE / 4, SIDE / 4, 32, 32)?,
        );
        let mut stages = Vec::new();
        let mut side = SIDE / 4;
        for &(inc, mid, out, blocks, _, _, down) in &STAGES {
            if down {
                side /= 2;
            }
            let ld = (inc + LAYERS * mid).next_multiple_of(64);
            let ld_next = (out + LAYERS * mid).next_multiple_of(64);
            let cats = (0..blocks)
                .map(|b| half_map(gpu, side, side, if b == 0 { inc } else { out }, if b == 0 { ld } else { ld_next }))
                .collect::<Result<Vec<_>>>()?;
            stages.push(StageMaps {
                cats,
                tmp: half_map(gpu, side, side, mid, mid)?,
                sq: half_map(gpu, side, side, out / 2, out / 2)?,
                out: half_map(gpu, side, side, out, out)?,
            });
        }
        Ok(BackboneMaps { image, page, e, a, cat64, s3, stages })
    }

    /// The outputs of stages 1, 2 and 3 (strides 8, 16 and 32): 512, 1,024 and 2,048 channels.
    pub fn features(&self) -> [&Fm; 3] {
        [&self.stages[1].out, &self.stages[2].out, &self.stages[3].out]
    }

    /// The stem's output (48 channels, 200 x 200) and stage 0's (128 channels).
    pub fn early(&self) -> (&Fm, &Fm) {
        (&self.stages[0].cats[0], &self.stages[0].out)
    }
}

impl Backbone {
    pub fn load(hf: &Hf, plan: &mut Plan) -> Result<Backbone> {
        let p = "model.backbone.model";
        let cn = |name: &str, cout, cin, k| {
            Folded::conv_bn(hf, &format!("{name}.convolution.weight"), &format!("{name}.normalization"), cout, cin, k)
        };
        let stem_cfg = [
            ("stem1", 32, 3, 3, 2, 1),
            ("stem2a", 16, 32, 2, 1, 0),
            ("stem2b", 32, 16, 2, 1, 0),
            ("stem3", 32, 64, 3, 2, 1),
            ("stem4", 48, 32, 1, 1, 0),
        ];
        let mut stem = Vec::new();
        for (n, cout, cin, k, stride, pad) in stem_cfg {
            let f = cn(&format!("{p}.embedder.{n}"), cout, cin, k)?;
            stem.push(Conv::simple(hf, plan, &f, RELU, stride, pad)?);
        }
        let mut stages = Vec::new();
        for (s, &(inc, mid, out, nblocks, k, light, down)) in STAGES.iter().enumerate() {
            let sp = format!("{p}.encoder.stages.{s}");
            let down = if down {
                let f = Folded::depthwise_bn(
                    hf,
                    &format!("{sp}.downsample.convolution.weight"),
                    &format!("{sp}.downsample.normalization"),
                    inc,
                    3,
                )?;
                Some(Depthwise::new(hf, &f, 2, false)?)
            } else {
                None
            };
            let mut blocks = Vec::new();
            for b in 0..nblocks {
                let bp = format!("{sp}.blocks.{b}");
                let bin = if b == 0 { inc } else { out };
                let ld = (bin + LAYERS * mid).next_multiple_of(64);
                let mut layers = Vec::new();
                for i in 0..LAYERS {
                    let cin = if i == 0 { bin } else { mid };
                    let lp = format!("{bp}.layers.{i}");
                    layers.push(if light {
                        let f1 = cn(&format!("{lp}.conv1"), mid, cin, 1)?;
                        let f2 = Folded::depthwise_bn(
                            hf,
                            &format!("{lp}.conv2.convolution.weight"),
                            &format!("{lp}.conv2.normalization"),
                            mid,
                            k,
                        )?;
                        Layer::Light(Conv::simple(hf, plan, &f1, NONE, 1, 0)?, Depthwise::new(hf, &f2, 1, true)?)
                    } else {
                        Layer::Dense(Conv::simple(hf, plan, &cn(&lp, mid, cin, k)?, RELU, 1, (k - 1) / 2)?)
                    });
                }
                let sq = cn(&format!("{bp}.aggregation.0"), out / 2, bin + LAYERS * mid, 1)?;
                let ex = cn(&format!("{bp}.aggregation.1"), out, out / 2, 1)?;
                blocks.push(Block {
                    layers,
                    squeeze: Conv::new(hf, plan, &sq, RELU, 1, 0, 1, ld)?,
                    excite: Conv::simple(hf, plan, &ex, RELU, 1, 0)?,
                    inc: bin,
                    mid,
                });
            }
            stages.push(Stage { down, blocks });
        }
        Ok(Backbone { stem: stem.try_into().ok().expect("five stem convolutions"), stages })
    }

    /// Runs the backbone on the page in `m.image` (3 x 800 x 800 float).
    pub fn run(&self, r: &Run, m: &BackboneMaps) -> Result<()> {
        r.interleave(&m.image, &m.page.buf, SIDE * SIDE)?;
        // stem: 800 -> 400 (stem1), the 2 x 2 convolutions see the map padded by one zero row and column
        self.stem[0].run(r, &m.page, &m.e, None)?;
        self.stem[1].run(r, &m.e, &m.a, None)?;
        r.pool(&m.e, &m.cat64.at(0, 32))?;
        self.stem[2].run(r, &m.a, &m.cat64.at(32, 32), None)?;
        self.stem[3].run(r, &m.cat64, &m.s3, None)?;
        let first = &m.stages[0].cats[0];
        self.stem[4].run(r, &m.s3, &first.at(0, 48), None)?;
        let mut input = first.clone();
        for (stage, sm) in self.stages.iter().zip(&m.stages) {
            if let Some(down) = &stage.down {
                let x = &input;
                down.run(r, x, &sm.cats[0].at(0, x.c))?;
            }
            for (b, blk) in stage.blocks.iter().enumerate() {
                let cat = &sm.cats[b];
                let out = if b + 1 < stage.blocks.len() { sm.cats[b + 1].at(0, sm.out.c) } else { sm.out.clone() };
                blk.run(r, cat, sm, &out, b > 0)?;
            }
            input = sm.out.clone();
        }
        Ok(())
    }
}

impl Block {
    fn run(&self, r: &Run, cat: &Fm, sm: &StageMaps, out: &Fm, residual: bool) -> Result<()> {
        for (i, layer) in self.layers.iter().enumerate() {
            let x = if i == 0 { cat.at(0, self.inc) } else { cat.at(self.inc + (i - 1) * self.mid, self.mid) };
            let y = cat.at(self.inc + i * self.mid, self.mid);
            match layer {
                Layer::Dense(c) => c.run(r, &x, &y, None)?,
                Layer::Light(c, dw) => {
                    c.run(r, &x, &sm.tmp, None)?;
                    dw.run(r, &sm.tmp, &y)?;
                }
            }
        }
        self.squeeze.run(r, &cat.at(0, self.inc + LAYERS * self.mid), &sm.sq, None)?;
        let res = residual.then(|| cat.at(0, out.c));
        self.excite.run(r, &sm.sq, out, res.as_ref())
    }
}
