//! The weight products of a prompt pass on the Neural Engine: Core ML graphs without weights (`graphs/`, written by
//! `tools/muse/ane_products.py`) that multiply INT8 rows by INT8 weights. The machinery (surfaces, runner thread, events) is
//! `crate::device::ane`; here are the graphs of this model. What the GPU does around them is `model/ane_pass.rs`.
pub use crate::device::ane::{Graph, Runner, Surface};
use micrinf_engine_common::Result;

/// The sizes of the model the graphs are made for (`tools/muse/ane_products.py`): the hidden width (which is also the
/// width of a piece of a product), the ffn's inner width, the width of the attention's queries (and of its output gate), and
/// of one key or value row; the matrices of q, gate, k and v together have `QKVG_WIDTH` outputs.
pub const HIDDEN: usize = 6656;
pub const INNER: usize = 3 * HIDDEN;
pub const ATTENTION_WIDTH: usize = 4096;
pub const KV_WIDTH: usize = 256;
pub const QKVG_WIDTH: usize = 2 * ATTENTION_WIDTH + 2 * KV_WIDTH;

/// The compiled graphs, by shape: one piece of the ffn, q / gate / k / v together, the attention's output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    P,
    Qkvg,
    O,
}

impl Shape {
    pub const ALL: [Shape; 3] = [Shape::P, Shape::Qkvg, Shape::O];
    /// (inputs, outputs)
    pub fn dims(self) -> (usize, usize) {
        match self {
            Shape::P => (HIDDEN, HIDDEN),
            Shape::Qkvg => (HIDDEN, QKVG_WIDTH),
            Shape::O => (ATTENTION_WIDTH, HIDDEN),
        }
    }
}

/// Rows of the graphs: a pass of fewer tokens is padded to the next one.
pub const ROWS: [usize; 4] = [256, 512, 1024, 2048];

/// The 256-row graphs multiply X by W[K,N] and return Y[rows,N]. Longer graphs multiply W[N,K] by X transposed.
pub fn xw(rows: usize) -> bool {
    rows == 256
}

macro_rules! graph {
    ($n:literal) => {
        [
            ("model.mil", include_bytes!(concat!("../../graphs/muse/", $n, ".mlmodelc/model.mil")) as &[u8]),
            ("coremldata.bin", include_bytes!(concat!("../../graphs/muse/", $n, ".mlmodelc/coremldata.bin"))),
            ("metadata.json", include_bytes!(concat!("../../graphs/muse/", $n, ".mlmodelc/metadata.json"))),
        ]
    };
}

fn files(s: Shape, rows: usize) -> [(&'static str, &'static [u8]); 3] {
    match (s, rows) {
        (Shape::P, 256) => graph!("p_256"),
        (Shape::P, 512) => graph!("p_512"),
        (Shape::P, 1024) => graph!("p_1024"),
        (Shape::P, _) => graph!("p_2048"),
        (Shape::Qkvg, 256) => graph!("qkvg_256"),
        (Shape::Qkvg, 512) => graph!("qkvg_512"),
        (Shape::Qkvg, 1024) => graph!("qkvg_1024"),
        (Shape::Qkvg, _) => graph!("qkvg_2048"),
        (Shape::O, 256) => graph!("o_256"),
        (Shape::O, 512) => graph!("o_512"),
        (Shape::O, 1024) => graph!("o_1024"),
        (Shape::O, _) => graph!("o_2048"),
    }
}

/// Loads the graph of a shape and a number of rows.
pub fn load(s: Shape, rows: usize) -> Result<Graph> {
    Graph::load(&format!("{s:?}_{rows}"), &files(s, rows))
}
