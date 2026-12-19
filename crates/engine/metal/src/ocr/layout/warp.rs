//! The page deformation head: dilated convolutions on the encoder's 50 x 50 map and two coordinate channels, spatial
//! attention pooling, and the decoding of the five warp parameters (roll, confidence, shear, kx, ky).
use crate::device::gpu::{Gpu, Result};
use crate::ocr::hf::Hf;

use super::conv::{Conv, Fm, Folded, Plan, Run, NONE, RELU, TILE};

const SIDE: usize = 50;
/// Outputs: attention, 4 quadrant logits, 2 residuals, two distributions of 41 bins.
const OUT: usize = 1 + 4 + 2 + 2 * BINS;
const BINS: usize = 41;

pub(super) struct Warp {
    convs: [Conv; 4],
    bins: Vec<f32>,
}

pub(super) struct WarpMaps {
    input: Fm,
    a: Fm,
    b: Fm,
    pub out: Fm,
}

fn map(gpu: &Gpu, c: usize) -> Result<Fm> {
    Ok(Fm::new(&gpu.buffer((SIDE * SIDE).next_multiple_of(TILE) * c * 2)?, SIDE, SIDE, c, c))
}

impl WarpMaps {
    pub fn new(gpu: &Gpu) -> Result<WarpMaps> {
        let input = map(gpu, 258)?;
        // the two coordinate channels (x, then y, from -1 to 1) never change
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        let h = unsafe { input.buf.as_mut_slice::<u16>() };
        let line = |i: usize| -> f32 { -1.0 + 2.0 * i as f32 / (SIDE - 1) as f32 };
        for p in 0..SIDE * SIDE {
            h[p * 258 + 256] = crate::vision::f16_bits(line(p % SIDE));
            h[p * 258 + 257] = crate::vision::f16_bits(line(p / SIDE));
        }
        Ok(WarpMaps { input, a: map(gpu, 128)?, b: map(gpu, 128)?, out: map(gpu, OUT)? })
    }
}

impl Warp {
    pub fn load(hf: &Hf, plan: &mut Plan) -> Result<Warp> {
        let mut layer = |i: usize, cout, cin, k, act, pad, dil| -> Result<Conv> {
            let f = Folded::conv_bias(hf, &format!("model.deform_head.body.{i}"), cout, cin, k)?;
            Conv::new(hf, plan, &f, act, 1, pad, dil, (k * k * cin).next_multiple_of(64))
        };
        Ok(Warp {
            convs: [
                layer(0, 128, 258, 3, RELU, 1, 1)?,
                layer(2, 128, 128, 3, RELU, 2, 2)?,
                layer(4, 128, 128, 3, RELU, 4, 4)?,
                layer(6, OUT, 128, 1, NONE, 0, 1)?,
            ],
            bins: hf.f32s("model.deform_head.bin_centers", &[BINS])?,
        })
    }

    /// The head on the encoder's second output map `pan1` (50 x 50, 256 channels).
    pub fn run(&self, r: &Run, pan1: &Fm, m: &WarpMaps) -> Result<()> {
        r.copy(pan1, &m.input.at(0, 256), 1)?;
        self.convs[0].run(r, &m.input, &m.a, None)?;
        self.convs[1].run(r, &m.a, &m.b, None)?;
        self.convs[2].run(r, &m.b, &m.a, None)?;
        self.convs[3].run(r, &m.a, &m.out, None)
    }

    /// The head's output rows [2500][89] -> [roll in degrees, confidence, shear in degrees, kx, ky].
    pub fn decode(&self, rows: &[f32]) -> [f32; 5] {
        let n = SIDE * SIDE;
        let mx = (0..n).map(|i| rows[i * OUT]).fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<f32> = (0..n).map(|i| (rows[i * OUT] - mx).exp()).collect();
        let total: f32 = w.iter().sum();
        let pooled: Vec<f32> =
            (1..OUT).map(|c| (0..n).map(|i| w[i] * rows[i * OUT + c]).sum::<f32>() / total).collect();
        let softmax = |v: &[f32]| -> Vec<f32> {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|x| x / s).collect()
        };
        let prob = softmax(&pooled[..4]);
        let (quadrant, conf) =
            prob.iter().enumerate().fold((0, f32::MIN), |b, (i, &p)| if p > b.1 { (i, p) } else { b });
        let roll = (90.0 * quadrant as f32 + 45.0 * pooled[4] + 180.0).rem_euclid(360.0) - 180.0;
        let mean = |v: &[f32]| softmax(v).iter().zip(&self.bins).map(|(p, c)| p * c).sum::<f32>();
        [roll, conf, 45.0 * pooled[5], mean(&pooled[6..6 + BINS]), mean(&pooled[6 + BINS..])]
    }
}
