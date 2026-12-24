//! The tower's weights, one GPU buffer per tensor: the trellis codes of the 4-bit edition (`vision-codes.safetensors`, written by
//! `muse_convert vision`, 1 GB), or fp16 (`vision/vision.safetensors`, written by tools/muse/vision_extract.py, 3.8 GB; the
//! reference the codes are checked against).
use std::{os::unix::fs::FileExt, path::Path};

use micrinf_engine_common::format::safetensors::SafeTensors;

use super::{Precision, ADAPTER, DEPTH, MERGE_IN, MLP, OUT_H, PATCH_K, POS_ROWS, QKV_OUT, WIDTH};
use crate::device::gpu::{Buffer, Error, Gpu, Result};

/// The layout version `config.json` must name.
const LAYOUT: &str = "micrinf-muse-vision-v1";
/// What `config.json` must say about the last block's scaled products (see `LAST_SCALE`).
const SCALE_NOTE: &str = "\"last_block_products_divided_by\": 16";
const CONFIG_FILE: &str = "config.json";
const WEIGHTS_FILE: &str = "vision.safetensors";

/// A product's weight [rows][cols] and bias [rows], or a LayerNorm's scale and shift.
pub(crate) type Pair = [Buffer; 2];

/// A trellis-coded matrix [rows][cols] (`muse::codes`; the layout of `convert`): decoded to fp16 for each product.
pub(crate) struct Code {
    /// u32 `[rows][cols / 128][nbits / 32]`
    pub words: Buffer,
    /// f32 `[rows]`
    pub scale: Buffer,
    /// i8 `[cols]`
    pub signs: Buffer,
    /// the decode's key: bits of a 3INST segment of 128 weights, 512 (4 bits per weight) or 1024; or 48 for an N3F2 4.0
    /// segment (16 words: 8 trellis words and a 2-bit free plane, the TCQ key 32 + words of muse_trellis.metal)
    pub key: usize,
    /// columns of a rotation block
    pub blk: usize,
}

/// A product's weight [rows][cols]: fp16, or trellis codes.
pub(crate) enum Mat {
    F16(Buffer),
    Code(Code),
}

/// A product's weight and bias [rows].
pub(crate) struct Lin {
    pub w: Mat,
    pub b: Buffer,
}

pub(crate) struct Block {
    pub ln1: Pair,
    pub qkv: Lin,
    pub proj: Lin,
    pub ln2: Pair,
    pub fc1: Lin,
    pub fc2: Lin,
}

pub(crate) struct Weights {
    /// patch product [1536][640] (no bias)
    pub patch: Mat,
    pub pos: Buffer,
    pub ln_pre: Pair,
    pub blocks: Vec<Block>,
    pub ln_post: Pair,
    pub adapter1: Mat,
    pub adapter2: Mat,
    pub out: Mat,
}

struct Reader {
    gpu: Gpu,
    /// the small tensors (and, in fp16, the matrices)
    st: SafeTensors,
    codes: bool,
}

impl Reader {
    /// The tensor `name` (fp16, exactly `shape`) in a GPU buffer.
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        self.read(name, "F16", shape)
    }

    fn read(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<Buffer> {
        let t = self.st.info(name)?;
        if t.dtype != dtype || t.shape != shape {
            return Err(Error(format!("{name}: expected {dtype} {shape:?}, found {} {:?}", t.dtype, t.shape)));
        }
        let buf = self.gpu.buffer((t.end - t.begin) as usize)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        self.st.file.read_exact_at(unsafe { buf.as_mut_slice::<u8>() }, t.begin)?;
        Ok(buf)
    }

    /// The matrix `base` [rows][cols] in the form of the tower.
    fn mat(&self, base: &str, rows: usize, cols: usize) -> Result<Mat> {
        if !self.codes {
            return Ok(Mat::F16(self.tensor(&format!("{base}.w"), &[rows, cols])?));
        }
        let w = self.st.info(&format!("{base}.words"))?;
        let nw = *w.shape.get(2).ok_or_else(|| Error(format!("{base}: shape {:?}", w.shape)))?;
        // (a matrix of another format than 3INST says so: N3F2 4.0 has as many words as 3INST at 4 bits)
        let key = match self.st.metadata.get(&format!("{base}.format")).map(String::as_str) {
            None => nw * 32,
            Some("n3f2_4") if nw == 16 => 48,
            Some(f) => return Err(Error(format!("{base}: format {f} with {nw} words per segment"))),
        };
        let blk: usize = self
            .st
            .metadata
            .get(&format!("{base}.blk"))
            .and_then(|b| b.parse().ok())
            .ok_or_else(|| Error(format!("{base}: no block size in the metadata")))?;
        if !matches!(key, 48 | 512 | 1024) || !matches!(blk, 256 | 512) || !cols.is_multiple_of(blk) {
            return Err(Error(format!("{base}: {nw} words per segment, blocks of {blk}, {cols} columns")));
        }
        Ok(Mat::Code(Code {
            words: self.read(&format!("{base}.words"), "U32", &[rows, cols / 128, nw])?,
            scale: self.read(&format!("{base}.scale"), "F32", &[rows])?,
            signs: self.read(&format!("{base}.signs"), "I8", &[cols])?,
            key,
            blk,
        }))
    }

    fn lin(&self, base: &str, rows: usize, cols: usize) -> Result<Lin> {
        Ok(Lin { w: self.mat(base, rows, cols)?, b: self.tensor(&format!("{base}.b"), &[rows])? })
    }

    fn norm(&self, base: &str) -> Result<Pair> {
        Ok([self.tensor(&format!("{base}.w"), &[WIDTH])?, self.tensor(&format!("{base}.b"), &[WIDTH])?])
    }
}

/// Reads the tensors of the folder `dir` into GPU buffers, checking every shape.
pub(crate) fn load(gpu: &Gpu, dir: &Path, precision: Precision) -> Result<Weights> {
    let codes = precision == Precision::Codes;
    let st = if codes {
        let st = SafeTensors::open(&dir.join(super::convert::FILE)).map_err(|e| {
            Error(format!("{}: {e} (`muse_convert vision` makes it from the released codes)", super::convert::FILE))
        })?;
        let (fmt, scaled) = (st.metadata.get("format"), st.metadata.get("last_block_products_divided_by"));
        let known = [super::convert::FORMAT, super::convert::FORMAT_TCQ];
        if !fmt.is_some_and(|f| known.contains(&f.as_str())) || scaled.map(String::as_str) != Some("16") {
            return Err(Error(format!(
                "{}: not a `{}` file as the engine expects",
                super::convert::FILE,
                super::convert::FORMAT
            )));
        }
        st
    } else {
        let dir = dir.join("vision");
        let config =
            std::fs::read_to_string(dir.join(CONFIG_FILE)).map_err(|e| Error(format!("{CONFIG_FILE}: {e}")))?;
        if !config.contains(LAYOUT) {
            return Err(Error(format!(
                "{}: not a `{LAYOUT}` vision folder; build it again with tools/muse/vision_extract.py",
                dir.display()
            )));
        }
        if !config.contains(SCALE_NOTE) {
            return Err(Error(format!(
                "{}: the last block's products are not scaled as the engine expects",
                dir.display()
            )));
        }
        SafeTensors::open(&dir.join(WEIGHTS_FILE))?
    };
    let r = Reader { gpu: gpu.share(), st, codes };
    let mut blocks = Vec::with_capacity(DEPTH);
    for i in 0..DEPTH {
        let p = |s: &str| format!("b{i}.{s}");
        blocks.push(Block {
            ln1: r.norm(&p("ln1"))?,
            qkv: r.lin(&p("qkv"), QKV_OUT, WIDTH)?,
            proj: r.lin(&p("proj"), WIDTH, WIDTH)?,
            ln2: r.norm(&p("ln2"))?,
            fc1: r.lin(&p("fc1"), MLP, WIDTH)?,
            fc2: r.lin(&p("fc2"), WIDTH, MLP)?,
        });
    }
    Ok(Weights {
        patch: Mat::F16(r.tensor("patch.w", &[WIDTH, PATCH_K])?),
        pos: r.tensor("pos", &[POS_ROWS, WIDTH])?,
        ln_pre: r.norm("ln_pre")?,
        blocks,
        ln_post: r.norm("ln_post")?,
        adapter1: r.mat("adapter1", ADAPTER, MERGE_IN)?,
        adapter2: r.mat("adapter2", ADAPTER, ADAPTER)?,
        out: r.mat("out", OUT_H, ADAPTER)?,
    })
}
