//! The recognizer's image tower and projector: PaddleOCR-VL's SigLIP-style encoder on the kernels of the Qwen4 tower
//! (`crate::vision`), with its own weights (the original safetensors, BF16 -> FP16 at load) and `Spec`.
use std::path::Path;

use micrinf_engine_common::{
    model::{VIS_DEPTH, VIS_H},
    ocr::image::{position_taps, PATCH_LEN, POS_SIDE},
    vision::{vision_rope, Grid, Patches},
};

use super::hf::Hf;
use super::tower_q8::q8_matrix;
use crate::device::gpu::{Gpu, Result};
use crate::vision::{ImageRows, Input, Spec, Tower};

/// Width of a row the tower gives the language model.
pub const OUT_H: usize = 1024;
/// The patch product's K: 588 values padded to a multiple of 128.
const PATCH_K: usize = 640;
/// The MLP's 4,304 padded to a multiple of 128.
const INTER: usize = 4352;
const INTER_REAL: usize = 4304;
const MERGE_IN: usize = 4 * VIS_H;

const SPEC: Spec = Spec { patch_len: PATCH_LEN, patch_k: PATCH_K, out_h: OUT_H, attn80: true, merger_eps_e: 5 };

/// The tower with the original model's weights.
pub struct VisionTower {
    tower: Tower,
}

impl VisionTower {
    /// Loads the tower from the model folder `dir` (`model.safetensors` of PaddleOCR-VL).
    pub fn open(gpu: &Gpu, dir: &Path) -> Result<VisionTower> {
        VisionTower::open_with(gpu, dir, false)
    }

    /// As [`VisionTower::open`]; `int8`: the blocks' and merger's products run as INT8 x INT8 on the matrix units (inputs
    /// rotated, one scale per row; weights rotated, one scale per output channel; see `tower_q8`). The weight cache keeps
    /// them in `tower-int8-2` (the earlier layout, `tower-int8`, also held the FP16 copies and is not read).
    pub fn open_with(gpu: &Gpu, dir: &Path, int8: bool) -> Result<VisionTower> {
        let hf = Hf::open_cached(gpu, &dir.join("model.safetensors"), if int8 { "tower-int8-2" } else { "tower" })?;
        let weights = load(&hf, int8)?;
        hf.loaded();
        Ok(VisionTower { tower: Tower::with_weights(gpu, weights, SPEC)? })
    }

    /// Runs the tower and projector on an image's patches (`ocr::image::prepare_image`): one 1,024-wide row per merge
    /// group.
    pub fn run(&self, patches: &Patches) -> Result<ImageRows> {
        self.run_grid(patches.grid, &patches.data)
    }

    /// As [`VisionTower::run`] without waiting for the GPU: [`VisionTower::finish`] waits.
    pub fn submit(&self, patches: &Patches) -> Result<crate::vision::TowerPending> {
        let grid = patches.grid;
        self.tower.submit(&Input { grid, data: &patches.data, taps: position_taps(grid), rope: vision_rope(grid) })
    }

    /// Waits for a [`VisionTower::submit`]: the rows and the GPU time in seconds.
    pub fn finish(&self, p: crate::vision::TowerPending) -> Result<(ImageRows, f64)> {
        self.tower.finish(p)
    }

    /// For profiling: the input of every product of the run on `patches` with its weight (`Tower::probe`).
    #[doc(hidden)]
    pub fn probe(&self, patches: &Patches) -> Result<Vec<crate::vision::Capture>> {
        let grid = patches.grid;
        self.tower.probe(&Input { grid, data: &patches.data, taps: position_taps(grid), rope: vision_rope(grid) })
    }

    /// For profiling, see `Tower::set_skip`.
    #[doc(hidden)]
    pub fn set_skip(&self, mask: u32) {
        self.tower.set_skip(mask);
    }

    /// For profiling, see `Tower::set_keep_heads`.
    #[doc(hidden)]
    pub fn set_keep_heads(&self, on: bool) {
        self.tower.set_keep_heads(on);
    }

    /// For profiling, see `Tower::take_heads`.
    #[doc(hidden)]
    pub fn take_heads(&self) -> Vec<[crate::device::gpu::Buffer; 3]> {
        self.tower.take_heads()
    }

    /// The same for patch values `data` of `grid` (merge-group order, `PATCH_LEN` values each).
    pub fn run_grid(&self, grid: Grid, data: &[f32]) -> Result<ImageRows> {
        self.tower.run_with(&Input { grid, data, taps: position_taps(grid), rope: vision_rope(grid) })
    }
}

fn load(hf: &Hf, int8: bool) -> Result<crate::vision::weights::Weights> {
    use crate::vision::weights::{Block, Weights};
    let v = |s: &str| format!("visual.vision_model.{s}");
    // the FP16 copy of a product that runs as INT8 x INT8 is neither read nor kept (a small placeholder stands in)
    let mat = |name: &str, rows: usize, cols: usize, pr: usize, pc: usize| {
        if int8 {
            hf.gpu.buffer(16)
        } else {
            hf.matrix(name, rows, cols, pr, pc)
        }
    };
    let mut blocks = Vec::with_capacity(VIS_DEPTH);
    for i in 0..VIS_DEPTH {
        let p = |s: &str| v(&format!("encoder.layers.{i}.{s}"));
        // q, k and v as one product: three matrices and biases one after the other
        let qkv_w = if int8 {
            hf.gpu.buffer(16)?
        } else {
            hf.cached(&p("self_attn.qkv_proj.weight"), || {
                let mut all = Vec::with_capacity(3 * VIS_H * VIS_H);
                for n in ["q_proj", "k_proj", "v_proj"] {
                    all.extend(hf.f32s(&p(&format!("self_attn.{n}.weight")), &[VIS_H, VIS_H])?);
                }
                hf.half_matrix(&all, 3 * VIS_H, VIS_H, 3 * VIS_H, VIS_H)
            })?
        };
        let qkv_b = hf.cached(&p("self_attn.qkv_proj.bias"), || {
            let mut all = Vec::with_capacity(3 * VIS_H);
            for n in ["q_proj", "k_proj", "v_proj"] {
                all.extend(hf.f32s(&p(&format!("self_attn.{n}.bias")), &[VIS_H])?);
            }
            hf.half_matrix(&all, 1, 3 * VIS_H, 1, 3 * VIS_H)
        })?;
        blocks.push(Block {
            ln1: [hf.vector(&p("layer_norm1.weight"), VIS_H, VIS_H)?, hf.vector(&p("layer_norm1.bias"), VIS_H, VIS_H)?],
            qkv: [qkv_w, qkv_b],
            proj: [
                mat(&p("self_attn.out_proj.weight"), VIS_H, VIS_H, VIS_H, VIS_H)?,
                hf.vector(&p("self_attn.out_proj.bias"), VIS_H, VIS_H)?,
            ],
            ln2: [hf.vector(&p("layer_norm2.weight"), VIS_H, VIS_H)?, hf.vector(&p("layer_norm2.bias"), VIS_H, VIS_H)?],
            fc1: [
                mat(&p("mlp.fc1.weight"), INTER_REAL, VIS_H, INTER, VIS_H)?,
                hf.vector(&p("mlp.fc1.bias"), INTER_REAL, INTER)?,
            ],
            fc2: [
                mat(&p("mlp.fc2.weight"), VIS_H, INTER_REAL, VIS_H, INTER)?,
                hf.vector(&p("mlp.fc2.bias"), VIS_H, VIS_H)?,
            ],
        });
    }
    let e = |s: &str| v(&format!("embeddings.{s}"));
    let int8 = if int8 { Some(load_q8(hf)?) } else { None };
    Ok(Weights {
        int8,
        // the convolution's [1152][3][14][14] is the product's [1152][588], padded to 640 columns
        patch: [
            hf.cached(&format!("{} {VIS_H}x{PATCH_LEN} {VIS_H}x{PATCH_K}", e("patch_embedding.weight")), || {
                let v = hf.f32s(&e("patch_embedding.weight"), &[VIS_H, 3, 14, 14])?;
                hf.half_matrix(&v, VIS_H, PATCH_LEN, VIS_H, PATCH_K)
            })?,
            hf.vector(&e("patch_embedding.bias"), VIS_H, VIS_H)?,
        ],
        pos: hf.matrix(&e("position_embedding.weight"), POS_SIDE * POS_SIDE, VIS_H, POS_SIDE * POS_SIDE, VIS_H)?,
        blocks,
        post_ln: Some([
            hf.vector(&v("post_layernorm.weight"), VIS_H, VIS_H)?,
            hf.vector(&v("post_layernorm.bias"), VIS_H, VIS_H)?,
        ]),
        merger_ln: [
            hf.vector("mlp_AR.pre_norm.weight", VIS_H, VIS_H)?,
            hf.vector("mlp_AR.pre_norm.bias", VIS_H, VIS_H)?,
        ],
        merger_fc1: [
            mat("mlp_AR.linear_1.weight", MERGE_IN, MERGE_IN, MERGE_IN, MERGE_IN)?,
            hf.vector("mlp_AR.linear_1.bias", MERGE_IN, MERGE_IN)?,
        ],
        merger_fc2: [
            mat("mlp_AR.linear_2.weight", OUT_H, MERGE_IN, OUT_H, MERGE_IN)?,
            hf.vector("mlp_AR.linear_2.bias", OUT_H, OUT_H)?,
        ],
    })
}

/// The blocks' and the merger's products as rotated INT8 matrices (`tower_q8`).
fn load_q8(hf: &Hf) -> Result<crate::vision::weights::Int8> {
    use crate::vision::weights::{BlockQ8, Int8};
    let v = |s: &str| format!("visual.vision_model.{s}");
    let mut blocks = Vec::with_capacity(VIS_DEPTH);
    for i in 0..VIS_DEPTH {
        let p = |s: &str| v(&format!("encoder.layers.{i}.{s}"));
        let qkv = q8_matrix(hf, &p("qkv"), [3 * VIS_H, VIS_H, 3 * VIS_H, VIS_H], || {
            let mut all = Vec::with_capacity(3 * VIS_H * VIS_H);
            for n in ["q_proj", "k_proj", "v_proj"] {
                all.extend(hf.f32s(&p(&format!("self_attn.{n}.weight")), &[VIS_H, VIS_H])?);
            }
            Ok(all)
        })?;
        let proj = q8_matrix(hf, &p("proj"), [VIS_H, VIS_H, VIS_H, VIS_H], || {
            hf.f32s(&p("self_attn.out_proj.weight"), &[VIS_H, VIS_H])
        })?;
        let fc1 = q8_matrix(hf, &p("fc1"), [INTER_REAL, VIS_H, INTER, VIS_H], || {
            hf.f32s(&p("mlp.fc1.weight"), &[INTER_REAL, VIS_H])
        })?;
        let fc2 = q8_matrix(hf, &p("fc2"), [VIS_H, INTER_REAL, VIS_H, INTER], || {
            hf.f32s(&p("mlp.fc2.weight"), &[VIS_H, INTER_REAL])
        })?;
        blocks.push(BlockQ8 { qkv, proj, fc1, fc2 });
    }
    let merger_fc1 = q8_matrix(hf, "mlp_AR.linear_1", [MERGE_IN, MERGE_IN, MERGE_IN, MERGE_IN], || {
        hf.f32s("mlp_AR.linear_1.weight", &[MERGE_IN, MERGE_IN])
    })?;
    let merger_fc2 = q8_matrix(hf, "mlp_AR.linear_2", [OUT_H, MERGE_IN, OUT_H, MERGE_IN], || {
        hf.f32s("mlp_AR.linear_2.weight", &[OUT_H, MERGE_IN])
    })?;
    Ok(Int8 { blocks, merger_fc1, merger_fc2 })
}
