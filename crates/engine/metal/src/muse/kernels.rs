//! The Metal pipelines of the model (the sources in `kernels/` are compiled when the engine starts).
use crate::device::gpu::{Gpu, Pipeline};
use crate::muse::weights::{BcqKind, TcqKind};
use micrinf_engine_common::Result;

pub const LINEAR_SRC: &str = include_str!("../../kernels/muse_linear.metal");
pub const ATTENTION_NAX_SRC: &str = include_str!("../../kernels/muse_attention_nax.metal");
/// The MLX steel NAX header of the Metal engine (shared as it is; the NAX kernels of this crate are compiled after it)
pub const NAX_HEADER: &str = include_str!("../../kernels/nax.metal");
pub const TRELLIS_SRC: &str = include_str!("../../kernels/muse_trellis.metal");
/// what the GPU does around the Neural Engine's products (compiled after `TRELLIS_SRC`, see `model/ane_pass.rs`)
pub const ANE_SRC: &str = include_str!("../../kernels/muse_ane.metal");
pub const ATTENTION_ROWS_SRC: &str = include_str!("../../kernels/muse_attention_rows.metal");
pub const OPS_SRC: &str = include_str!("../../kernels/muse_ops.metal");

/// Causal attention over bf16 and INT8 cache rows as they lie in memory (muse_attention_rows.metal), for a prompt's rows and for up to 16.
pub struct AttentionRowPipes {
    pub many_bf16: Pipeline,
    pub many_i8: Pipeline,
    pub few_bf16: Pipeline,
    pub few_i8: Pipeline,
    pub join: Pipeline,
    /// the branches of a tree: their last keys laid out by position, and the runs over them
    pub tail_copy_bf16: Pipeline,
    pub tail_copy_i8: Pipeline,
    pub tail_bf16: Pipeline,
    pub tail_i8: Pipeline,
}

/// Causal prefill attention on the matrix units: bf16 and INT8 rows of the cache.
pub struct AttentionNaxPipes {
    pub bf16: Pipeline,
    pub i8: Pipeline,
    /// up to 16 rows, the runs of one row's keys joined by `attention_merge`
    pub few_bf16: Pipeline,
    pub few_i8: Pipeline,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Product {
    Rows16,
    Rows32,
    Rows32Many,
    /// 64 tokens a tile: each decoded segment serves two tiles of 32 tokens
    Rows64,
    Rows64Many,
}

/// The products of the trellis format (2.5-bit edition): one pipeline per segment size (bits) present in the model.
pub struct TrellisPipes {
    pub rotate: Pipeline,
    pub embed: Pipeline,
    /// `(bits, f32 output, tile)`: 64 weight rows per threadgroup
    product: std::collections::HashMap<(usize, bool, Product), Pipeline>,
    /// `(bits, tokens per tile)`: one piece of 6656 columns, for matrices of several
    piece: std::collections::HashMap<(usize, usize), Pipeline>,
    pub join: Option<[Pipeline; 2]>,
    /// the RMS norm of a row joined with its rotation (`muse_ane_norm_rotate`), and with the residual add before it
    /// (`muse_ane_norm_add_rotate`): the bits of the kernels apart, for inputs of one piece
    pub norm_rotate: [Pipeline; 2],
}

impl TrellisPipes {
    pub fn new(gpu: &Gpu, bits: &[usize]) -> Result<TrellisPipes> {
        let nax = crate::device::choose::matrix_units(gpu);
        let products = if nax {
            include_str!("../../kernels/muse_trellis_nax.metal")
        } else {
            include_str!("../../kernels/muse_bcq.metal")
        };
        let lib = gpu.compile(&format!("{TRELLIS_SRC}\n{products}"))?;
        let (mut product, mut piece) = (std::collections::HashMap::new(), std::collections::HashMap::new());
        let keys = bits
            .iter()
            .copied()
            .chain(BcqKind::ALL.map(|kind| kind as usize))
            .chain(TcqKind::ALL.map(|kind| kind as usize));
        for nb in keys {
            let (family, label) = segment_name(nb);
            for (f32_out, t) in [(false, "bf16"), (true, "f32")] {
                if !nax {
                    let pipe = gpu.pipeline(&lib, &format!("muse_bcq_rows_{label}_{t}"))?;
                    product.insert((nb, f32_out, Product::Rows16), pipe);
                    continue;
                }
                for (tile, name) in [
                    (Product::Rows16, "product"),
                    (Product::Rows32, "product32"),
                    (Product::Rows32Many, "product32_many"),
                    (Product::Rows64, "product64"),
                    (Product::Rows64Many, "product64_many"),
                ] {
                    product.insert(
                        (nb, f32_out, tile),
                        gpu.pipeline(&lib, &format!("muse_{family}_{name}_{label}_{t}_nax"))?,
                    );
                }
            }
            if !nax {
                continue;
            }
            for (rows, name) in [(16, "piece"), (32, "piece32")] {
                piece.insert((nb, rows), gpu.pipeline(&lib, &format!("muse_{family}_{name}_{label}_nax"))?);
            }
        }
        let joined = gpu.compile(&format!("#define ROWS 2048\n#define ANE_XW 0\n{TRELLIS_SRC}\n{ANE_SRC}"))?;
        Ok(TrellisPipes {
            norm_rotate: [
                gpu.pipeline(&joined, "muse_ane_norm_rotate")?,
                gpu.pipeline(&joined, "muse_ane_norm_add_rotate")?,
            ],
            rotate: gpu.pipeline(&lib, "muse_trellis_rotate")?,
            embed: gpu.pipeline(&lib, "muse_trellis_embed")?,
            product,
            piece,
            join: if nax {
                Some([
                    gpu.pipeline(&lib, "muse_trellis_join_bf16_nax")?,
                    gpu.pipeline(&lib, "muse_trellis_join_f32_nax")?,
                ])
            } else {
                None
            },
        })
    }

    pub fn product(&self, bits: usize, f32_out: bool, tile: Product) -> Result<&Pipeline> {
        self.product.get(&(bits, f32_out, tile)).ok_or_else(|| missing(bits))
    }

    pub fn piece(&self, bits: usize, rows: usize) -> Result<&Pipeline> {
        self.piece.get(&(bits, rows)).ok_or_else(|| missing(bits))
    }
}

/// The family and the name of the pipelines of segment key `key` in kernel names: trellis keys are bits, BCQ keys the
/// words of a segment, TCQ keys 32 + words (named by format).
pub fn segment_name(key: usize) -> (&'static str, String) {
    match TcqKind::from_key(key) {
        Some(kind) => ("tcq", kind.label()),
        None if key < 32 => ("bcq", key.to_string()),
        None => ("trellis", key.to_string()),
    }
}

fn missing(bits: usize) -> micrinf_engine_common::Error {
    micrinf_engine_common::Error(format!("no trellis pipeline for {bits} bits"))
}

pub struct Pipes {
    /// the trellis format's products (`Pipes::enable_trellis`), when the model has such matrices
    pub trellis: Option<TrellisPipes>,
    /// the attention of 32 or more rows on the matrix units, when the GPU has them
    pub attention_nax: Option<AttentionNaxPipes>,
    /// the same over bf16 and INT8 rows, about three times as fast
    pub attention_rows: Option<AttentionRowPipes>,
    pub bf16_rows_bf16: Pipeline,
    pub bf16_rows_f32: Pipeline,
    pub rms_norm: Pipeline,
    pub norm_add: Pipeline,
    pub silu_mul: Pipeline,
    pub qk_prepare: Pipeline,
    pub attention: Pipeline,
    pub attention_partial: Pipeline,
    pub attention_merge: Pipeline,
    pub softcap: Pipeline,
    pub copy_cols: Pipeline,
    /// an image's rows over the embeddings of its pads
    pub inject_rows: Pipeline,
    pub grouped_conv: Pipeline,
    pub draft_qk: Pipeline,
    /// the 16 best logits of every chunk of a drafted row (the draft's candidates, see `muse::draft::candidates`)
    pub draft_top: Pipeline,
}

impl Pipes {
    /// Builds the pipelines of the trellis format for the segment sizes `bits` (see `Weights::trellis_bits`).
    pub fn enable_trellis(&mut self, gpu: &Gpu, bits: &[usize]) -> Result<()> {
        self.trellis = Some(TrellisPipes::new(gpu, bits)?);
        Ok(())
    }

    pub fn new(gpu: &Gpu) -> Result<Pipes> {
        let lin = gpu.compile(LINEAR_SRC)?;
        let ops = gpu.compile(OPS_SRC)?;
        // the attention of many rows and of a few on the matrix units, when the GPU has them
        let attention_nax = if crate::device::choose::matrix_units(gpu) {
            let lib = gpu.compile(&format!("{NAX_HEADER}\n{ATTENTION_NAX_SRC}"))?;
            Some(AttentionNaxPipes {
                bf16: gpu.pipeline(&lib, "muse_attention_prefill_bf16_nax")?,
                i8: gpu.pipeline(&lib, "muse_attention_prefill_i8_nax")?,
                few_bf16: gpu.pipeline(&lib, "muse_attention_few_bf16_nax")?,
                few_i8: gpu.pipeline(&lib, "muse_attention_few_i8_nax")?,
            })
        } else {
            None
        };
        let attention_rows = if attention_nax.is_some() {
            let lib = gpu.compile(ATTENTION_ROWS_SRC)?;
            Some(AttentionRowPipes {
                many_bf16: gpu.pipeline(&lib, "muse_attention_rows_many_bf16_nax")?,
                many_i8: gpu.pipeline(&lib, "muse_attention_rows_many_i8_nax")?,
                few_bf16: gpu.pipeline(&lib, "muse_attention_rows_few_bf16_nax")?,
                few_i8: gpu.pipeline(&lib, "muse_attention_rows_few_i8_nax")?,
                join: gpu.pipeline(&lib, "muse_attention_rows_join_nax")?,
                tail_copy_bf16: gpu.pipeline(&lib, "muse_attention_rows_tail_copy_bf16_nax")?,
                tail_copy_i8: gpu.pipeline(&lib, "muse_attention_rows_tail_copy_i8_nax")?,
                tail_bf16: gpu.pipeline(&lib, "muse_attention_rows_tail_bf16_nax")?,
                tail_i8: gpu.pipeline(&lib, "muse_attention_rows_tail_i8_nax")?,
            })
        } else {
            None
        };
        Ok(Pipes {
            trellis: None,
            attention_nax,
            attention_rows,
            bf16_rows_bf16: gpu.pipeline(&lin, "muse_linear_bf16_rows_bf16_4")?,
            bf16_rows_f32: gpu.pipeline(&lin, "muse_linear_bf16_rows_f32_4")?,
            rms_norm: gpu.pipeline(&ops, "muse_rms_norm")?,
            norm_add: gpu.pipeline(&ops, "muse_norm_add")?,
            silu_mul: gpu.pipeline(&ops, "muse_silu_mul")?,
            qk_prepare: gpu.pipeline(&ops, "muse_qk_prepare")?,
            attention: gpu.pipeline(&ops, "muse_attention")?,
            attention_partial: gpu.pipeline(&ops, "muse_attention_partial")?,
            attention_merge: gpu.pipeline(&ops, "muse_attention_merge")?,
            softcap: gpu.pipeline(&ops, "muse_softcap")?,
            copy_cols: gpu.pipeline(&ops, "muse_copy_cols")?,
            inject_rows: gpu.pipeline(&ops, "muse_inject_rows")?,
            grouped_conv: gpu.pipeline(&ops, "muse_grouped_conv")?,
            draft_qk: gpu.pipeline(&ops, "muse_draft_qk")?,
            draft_top: gpu.pipeline(&ops, "muse_draft_top_candidates")?,
        })
    }
}
