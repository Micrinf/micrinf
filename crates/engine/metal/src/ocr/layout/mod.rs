//! The page layout model PP-DocLayoutV4 on Metal (Apache-2.0, RT-DETR family): an HGNetV2 backbone, a hybrid encoder
//! (one transformer layer on the coarsest map, FPN and PAN of CSP-RepVGG blocks), the selection of 300 queries from
//! the encoder memory, a 6-layer decoder with multi-scale deformable attention, a class head, reading-order heads and
//! the page deformation head. Weights are the original float32 safetensors, batch norm folded into the convolutions in
//! float, then fp16. The host side (the page resized to 800 x 800) is `micrinf_engine_common::ocr::layout`; the
//! thresholds, the overlap filter and the decoding of the reading order are the caller's.
//!
//! One page is one command buffer. The buffers are allocated once at load (the input size is fixed).
mod backbone;
mod conv;
mod decoder;
mod encoder;
mod warp;

use std::{cell::RefCell, collections::HashMap, path::Path};

use micrinf_engine_common::ocr::layout::{prepare_page, SIDE};

use crate::device::gpu::{Buffer, Error, Gpu, Result};
use crate::ocr::hf::Hf;
use backbone::{Backbone, BackboneMaps};
use conv::{Fm, Pipes, Plan, Run};
use decoder::{Decoder, DecoderMaps};
use encoder::{Encoder, EncoderMaps};
use warp::{Warp, WarpMaps};

pub use decoder::{CLASSES, COORDS, QUERIES};

/// The model's raw outputs for one page.
#[derive(Clone, Debug)]
pub struct Raw {
    /// class logits of the queries, [300][25]
    pub logits: Vec<f32>,
    /// quads (centre and four corner offsets, in 0..1 with the offsets shifted by 0.5), [300][10]
    pub quads: Vec<f32>,
    /// reading order: positive `[i][j]` = i before j, [300][300]
    pub relative: Vec<f32>,
    /// positive `[i][j]` = j directly follows i, [300][300]
    pub successor: Vec<f32>,
    /// page deformation: roll (degrees), confidence, shear (degrees), kx, ky
    pub warp: [f32; 5],
    /// GPU time of the pass in seconds
    pub seconds: f64,
    /// GPU time of the backbone, the encoder, the decoder (with the query selection) and the warp head
    pub parts: [f64; 4],
}

pub struct Layout {
    gpu: Gpu,
    pipes: Pipes,
    backbone: Backbone,
    encoder: Encoder,
    decoder: Decoder,
    warp: Warp,
    bb: BackboneMaps,
    enc: EncoderMaps,
    dec: DecoderMaps,
    wm: WarpMaps,
    col: Buffer,
    y: Buffer,
    prms: RefCell<HashMap<Vec<i32>, Buffer>>,
}

/// Halves of the patch buffer and of a product's output: the largest layers (a 3 x 3 convolution of the 100 x 100 map
/// of 256 channels; the 400 x 400 stem map to 128 padded columns).
const COL_HALVES: usize = 24_000_000;
const Y_HALVES: usize = 21_000_000;

impl Layout {
    /// Loads the model from the folder `dir` (`model.safetensors` of PP-DocLayoutV4) and builds the pipelines.
    pub fn load(gpu: &Gpu, dir: &Path) -> Result<Layout> {
        let hf = Hf::open(gpu, &dir.join("model.safetensors"))?;
        let mut plan = Plan::default();
        let backbone = Backbone::load(&hf, &mut plan)?;
        let encoder = Encoder::load(&hf, &mut plan)?;
        let decoder = Decoder::load(&hf, gpu, &mut plan)?;
        let warp = Warp::load(&hf, &mut plan)?;
        let shapes: Vec<_> = plan.gemms.iter().copied().collect();
        Ok(Layout {
            gpu: gpu.share(),
            pipes: Pipes::build(gpu, &shapes)?,
            backbone,
            encoder,
            decoder,
            warp,
            bb: BackboneMaps::new(gpu)?,
            enc: EncoderMaps::new(gpu)?,
            dec: DecoderMaps::new(gpu)?,
            wm: WarpMaps::new(gpu)?,
            col: gpu.buffer(COL_HALVES * 2)?,
            y: gpu.buffer(Y_HALVES * 2)?,
            prms: RefCell::new(HashMap::new()),
        })
    }

    /// Runs the model on an RGB page (`rgb`: height x width x 3 bytes).
    pub fn run(&self, rgb: &[u8], height: usize, width: usize) -> Result<Raw> {
        let pixels = prepare_page(rgb, height, width).map_err(|e| Error(e.0))?;
        self.run_pixels(&pixels)
    }

    /// Runs the model on a prepared page: 3 x 800 x 800 floats, planar, 0..1 (`prepare_page`).
    pub fn run_pixels(&self, pixels: &[f32]) -> Result<Raw> {
        if pixels.len() != 3 * SIDE * SIDE {
            return Err(Error(format!("{} values are not a 3 x {SIDE} x {SIDE} page", pixels.len())));
        }
        // SAFETY: the buffer is not in use by the GPU (every pass is waited for before `run_pixels` returns)
        unsafe { self.bb.image.as_mut_slice::<f32>() }.copy_from_slice(pixels);
        // four command buffers (one per part) so that the parts can be timed; each waits for the one before
        let mut parts = [0f64; 4];
        let part = |f: &dyn Fn(&Run) -> Result<()>| -> Result<f64> {
            let t = self.gpu.run(|enc| {
                let r = Run { gpu: &self.gpu, enc, p: &self.pipes, col: &self.col, y: &self.y, prms: &self.prms };
                f(&r)
            })?;
            Ok(t.seconds)
        };
        parts[0] = part(&|r| self.backbone.run(r, &self.bb))?;
        parts[1] = part(&|r| self.encoder.run(r, &self.bb, &self.enc))?;
        parts[2] = part(&|r| self.decoder.run(r, &self.enc.memory, &self.dec))?;
        parts[3] = part(&|r| self.warp.run(r, self.enc.outputs()[1], &self.wm))?;
        let d = &self.dec;
        let last = (conv_q() - 1) * QUERIES * COORDS;
        Ok(Raw {
            logits: read_rows(&d.logits),
            quads: d.hist.to_vec::<f32>()[last..last + QUERIES * COORDS].to_vec(),
            relative: d.rel.to_vec(),
            successor: d.succ.to_vec(),
            warp: self.warp.decode(&read_rows(&self.wm.out)),
            seconds: parts.iter().sum(),
            parts,
        })
    }

    /// An intermediate map of the last pass as floats [pixels][channels] with the shape (rows, channels), for tests and
    /// debugging: `stem` (48 channels, 200 x 200), `stage0` .. `stage3`, `proj2` (the AIFI's input), `aifi`, `enc0` ..
    /// `enc2` (the encoder's outputs), `layer0` .. `layer5` (the decoder's hidden states, 300 rows).
    pub fn tap(&self, name: &str) -> Option<(usize, usize, Vec<f32>)> {
        let fm: Fm = match name {
            "stem" => self.bb.early().0.at(0, 48),
            "stage0" => self.bb.early().1.clone(),
            "stage1" => self.bb.features()[0].clone(),
            "stage2" => self.bb.features()[1].clone(),
            "stage3" => self.bb.features()[2].clone(),
            "proj0" => self.enc.after_input_proj()[0].clone(),
            "proj1" => self.enc.after_input_proj()[1].clone(),
            "proj2" => self.enc.after_input_proj()[2].clone(),
            "aifi" => self.enc.aifi_out().clone(),
            "enc0" => self.enc.outputs()[0].clone(),
            "enc1" => self.enc.outputs()[1].clone(),
            "enc2" => self.enc.outputs()[2].clone(),
            n if n.starts_with("layer") => self.dec.hs.get(n[5..].parse::<usize>().ok()?)?.clone(),
            _ => return None,
        };
        Some((fm.rows(), fm.c, read_rows(&fm)))
    }

    /// The positions the 300 queries were selected from (best score first).
    pub fn tap_indices(&self) -> Vec<i32> {
        self.dec.indices()
    }

    /// Float tensors of the query selection, for tests: `class` [13125][25], `coord` [13125][10], `init` [300][10] (the
    /// selected quads in logit space).
    pub fn tap_query(&self, name: &str) -> Option<Vec<f32>> {
        Some(match name {
            "class" => self.dec.cls.to_vec(),
            "coord" => self.dec.coord.to_vec(),
            "init" => self.dec.init.to_vec(),
            _ => return None,
        })
    }
}

fn conv_q() -> usize {
    6
}

/// The values of a feature map: `rows` x `c` as floats.
fn read_rows(fm: &Fm) -> Vec<f32> {
    let all = fm.buf.to_vec::<u16>();
    let mut out = Vec::with_capacity(fm.rows() * fm.c);
    for r in 0..fm.rows() {
        let row = &all[(fm.row0 + r) * fm.ld + fm.off..][..fm.c];
        out.extend(row.iter().map(|&h| crate::weights::npy::f16_to_f32(h)));
    }
    out
}
