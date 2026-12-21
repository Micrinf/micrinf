//! The tower's weights: `vision/vision.safetensors` (fp16, written by tools/vision_extract.py), one GPU buffer per
//! tensor.
use std::{os::unix::fs::FileExt, path::Path};

use micrinf_engine_common::{
    format::safetensors::SafeTensors,
    model::{VIS_DEPTH, VIS_GRID, VIS_H},
    vision::{CONFIG_FILE, WEIGHTS_FILE},
};

use super::{INTER_PADDED, MERGE_IN, OUT_H, PATCH_LEN, QKV_OUT};
use crate::device::gpu::{Buffer, Error, Gpu, Result};

/// The layout version `config.json` must name.
const LAYOUT: &str = "micrinf-vision-v1";

/// A product's weight [rows][cols] and bias [rows], or a LayerNorm's scale and shift.
pub(crate) type Pair = [Buffer; 2];

pub(crate) struct Block {
    pub ln1: Pair,
    pub qkv: Pair,
    pub proj: Pair,
    pub ln2: Pair,
    pub fc1: Pair,
    pub fc2: Pair,
}

/// An INT8 x INT8 product's weight: q [rows][cols] (int8, rotated as vision_rotate_quant rotates the input) and one f32 scale
/// per row.
pub(crate) type Q8 = [Buffer; 2];

pub(crate) struct BlockQ8 {
    pub qkv: Q8,
    pub proj: Q8,
    pub fc1: Q8,
    pub fc2: Q8,
}

/// The products as INT8 x INT8 (the OCR tower's option); the patch product stays fp16.
pub(crate) struct Int8 {
    pub blocks: Vec<BlockQ8>,
    pub merger_fc1: Q8,
    pub merger_fc2: Q8,
}

pub(crate) struct Weights {
    pub int8: Option<Int8>,
    pub patch: Pair,
    pub pos: Buffer,
    pub blocks: Vec<Block>,
    /// a LayerNorm over the blocks' output before the merger (the OCR tower has one; Qwen4's has none)
    pub post_ln: Option<Pair>,
    pub merger_ln: Pair,
    pub merger_fc1: Pair,
    pub merger_fc2: Pair,
}

struct Reader<'a> {
    gpu: &'a Gpu,
    st: SafeTensors,
}

impl Reader<'_> {
    /// The tensor `name` (fp16, exactly `shape`) in a GPU buffer.
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let t = self.st.info(name)?;
        if t.dtype != "F16" || t.shape != shape {
            return Err(Error(format!("{name}: expected F16 {shape:?}, found {} {:?}", t.dtype, t.shape)));
        }
        let buf = self.gpu.buffer((t.end - t.begin) as usize)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        self.st.file.read_exact_at(unsafe { buf.as_mut_slice::<u8>() }, t.begin)?;
        Ok(buf)
    }

    fn pair(&self, base: &str, rows: usize, cols: usize) -> Result<Pair> {
        Ok([self.tensor(&format!("{base}.w"), &[rows, cols])?, self.tensor(&format!("{base}.b"), &[rows])?])
    }

    fn norm(&self, base: &str) -> Result<Pair> {
        Ok([self.tensor(&format!("{base}.w"), &[VIS_H])?, self.tensor(&format!("{base}.b"), &[VIS_H])?])
    }
}

/// Reads the tensors of the folder `dir` (`vision_in`) into GPU buffers, checking every shape.
pub(crate) fn load(gpu: &Gpu, dir: &Path) -> Result<Weights> {
    let config = std::fs::read_to_string(dir.join(CONFIG_FILE)).map_err(|e| Error(format!("{CONFIG_FILE}: {e}")))?;
    if !config.contains(LAYOUT) {
        return Err(Error(format!(
            "{}: not a `{LAYOUT}` vision folder; build it again with tools/vision_extract.py",
            dir.display()
        )));
    }
    let r = Reader { gpu, st: SafeTensors::open(&dir.join(WEIGHTS_FILE))? };
    let mut blocks = Vec::with_capacity(VIS_DEPTH);
    for i in 0..VIS_DEPTH {
        let p = |s: &str| format!("b{i}.{s}");
        blocks.push(Block {
            ln1: r.norm(&p("ln1"))?,
            qkv: r.pair(&p("qkv"), QKV_OUT, VIS_H)?,
            proj: r.pair(&p("proj"), VIS_H, VIS_H)?,
            ln2: r.norm(&p("ln2"))?,
            fc1: r.pair(&p("fc1"), INTER_PADDED, VIS_H)?,
            fc2: r.pair(&p("fc2"), VIS_H, INTER_PADDED)?,
        });
    }
    Ok(Weights {
        patch: r.pair("patch", VIS_H, PATCH_LEN)?,
        pos: r.tensor("pos", &[VIS_GRID * VIS_GRID, VIS_H])?,
        blocks,
        int8: None,
        post_ln: None,
        merger_ln: r.norm("merger.ln")?,
        merger_fc1: r.pair("merger.fc1", MERGE_IN, MERGE_IN)?,
        merger_fc2: r.pair("merger.fc2", OUT_H, MERGE_IN)?,
    })
}
