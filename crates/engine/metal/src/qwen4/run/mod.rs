//! The engine: its options, state and the decode step (one token = one command buffer). The passes (open, verify,
//! merged, tree, prefill, state) are in the other files of this folder, the operations in ops/.
pub mod chunk;
pub(crate) mod merged;
mod open;
pub(crate) mod prefill;
mod rows_cache;
mod state;
pub(crate) mod tree;
pub(crate) mod verify;
mod vision;

pub use micrinf_engine_common::model as config;
pub use micrinf_engine_common::repeat;
pub(crate) use micrinf_engine_common::script;

// What the files of the passes and operations name through this module.
pub(crate) use crate::qwen4::context::{longseq, seq, swap, tiered};
pub(crate) use crate::qwen4::ops::head;
pub(crate) use crate::qwen4::weights::dense as weights;
pub(crate) use crate::qwen4::weights::ngram;

pub(crate) use micrinf_engine_common::vision::ImageSpans;

/// Ints of the decode parameter block (`Act::prm`, a row of the verify passes' table): the first 8 are the token's
/// positions and counts, [`PRM_DELTA`] is the rope delta of the text after images (0 without images). Slot 40 is
/// free in every layout of the kernels (the tree rows use 0..40).
pub(crate) const PRM_INTS: usize = 64;
pub(crate) const PRM_DELTA: usize = 40;

pub use crate::device::choose::set_c8_fa;
pub(crate) use crate::device::choose::{
    a1_mb, a1f16_alu, a1f16_fits, c8_can_fits, c8_chunk, c8_chunks, c8_fa, c8_fa_of, c8_fa_rows, c8_nax_min, xcfg,
    XCfg, A1_MBS, GROUPED_MIN, XTILE_MIN,
};
pub(crate) use crate::qwen4::ops::attention::AttnRow;
pub(crate) use crate::qwen4::ops::deltanet::t_vdelta;
pub(crate) use crate::qwen4::ops::dense::t_vgemv;
pub(crate) use crate::qwen4::ops::dense::{
    c8_mvn_args, c8_mvn_inj_args, t_c8can, t_c8mix, t_c8rot, t_c8rows_m, C8_ROWS,
};
pub(crate) use crate::qwen4::ops::experts::t_xgroup;
pub use prefill::{PrefillStats, READ_AHEAD};
pub use tree::TreeShape;
pub use verify::{
    EmbTable, SharedHead, MMAX as MERGED_MAX_ROWS, SMAX as VERIFY_MAX_ROWS, TMAX as TREE_MAX_ROWS,
    VMAX as VERIFY_BLOCK_ROWS,
};

pub(crate) use std::collections::HashMap;
pub(crate) use std::path::PathBuf;
pub(crate) use std::time::Instant;

pub(crate) use crate::device::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Recorder, Result};
pub use crate::qwen4::context::{kv_bytes_per_token, KvCache};
pub(crate) use crate::qwen4::mtp::MtpWeights;
pub(crate) use crate::qwen4::specs::{self as specs, b, i, spec, Instance};
pub(crate) use crate::qwen4::weights::loader::Plan;
pub(crate) use crate::qwen4::weights::store::{plan_layer_bank, read_index, Format, IndexEntry, Kind, LayerBank};
pub(crate) use crate::specs::mlx_kernel::TArg;
pub(crate) use crate::weights::npy::f32_to_f16;
pub(crate) use config::Config;
pub(crate) use micrinf_engine_common::format::safetensors::SafeTensors;
pub(crate) use micrinf_engine_common::model::{
    BLOCK, CONV, DK, DV, EXPERTS, H, HC, HD, HL, ID, IH, INTER, KG, NH, NK, NKV, NS, NV, PER_TOKEN, RATIO, RD, TOPK,
};
pub(crate) use ngram::NGram;
pub(crate) use weights::Arena;

pub(crate) use crate::qwen4::weights::dense::check_vocab_a;
pub(crate) use crate::qwen4::weights::dense::*;

pub(crate) use crate::qwen4::specs::decode::*;
pub use head::LoopProbe;
pub use state::Snapshot;

/// Paths and sizes.
#[derive(Clone, Debug)]
pub struct EngineOpts {
    /// model directory laid out like the Hugging Face upload (cpp-meta.txt, dense-remote.safetensors, d4p-rows4/,
    /// ngram-c8b/ + ngram-c8b-tiers/, mtp/, tokenizer/)
    pub model_dir: PathBuf,
    /// directory for derived files (the measured setting of the sums, see backend); None: none kept
    pub cache_dir: Option<PathBuf>,
    /// KV capacity in tokens (preallocated)
    pub capacity: usize,
    /// rows per prefill chunk (0: prompts run as decode steps); default 2048
    pub prefill_rows: usize,
    /// speculative decoding in `backend::MetalBackend`: drafts per cycle of the MTP head (0 = off, 1..=3)
    pub mtp: usize,
    /// speculative decoding with a DFlash2 draft instead (draft/dflash2; None: off, the default). Needs `mtp` = 0.
    pub dflash: Option<DraftOpts>,
    /// KV cache format of the attention layers and the MTP layer (default INT8; f16: bit-identical to the reference)
    pub kv_cache: KvCache,
    /// text bytes of every token id (from the tokenizer), for the script-switch penalty (engine/script.rs; None: off)
    pub token_bytes: Option<TokenBytes>,
    /// sequences sharing the engine and its KV pool of `capacity` tokens (context/seq.rs; default 1)
    pub seqs: usize,
    /// contexts beyond the KV pool through the SSD tier (context/longseq.rs; None: off). With several sequences, a
    /// sequence turns long only while no other one holds KV pages (it then maps the whole pool), and no other sequence
    /// can be selected until it ends ([`Engine::select`]).
    pub long: Option<LongCfg>,
    /// which lm_head of the model to use (models with trellis heads may carry two; default `a`)
    pub lm_head: LmHeadChoice,
}

/// The lm_head an engine uses ([`EngineOpts::lm_head`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LmHeadChoice {
    /// `lm_head` (+ `.s1`): the rows of vocabulary A in `vocab_map` order
    #[default]
    A,
    /// `lm_head_full` (trellis C5 or C8 with S1): every token id, in id order (no `vocab_map`)
    Full,
}

impl std::str::FromStr for LmHeadChoice {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "a" => Ok(LmHeadChoice::A),
            "full" => Ok(LmHeadChoice::Full),
            _ => Err(format!("lm head {s:?}: expected a or full")),
        }
    }
}

impl std::fmt::Display for LmHeadChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LmHeadChoice::A => "a",
            LmHeadChoice::Full => "full",
        })
    }
}

/// A DFlash2 draft for [`EngineOpts::dflash`].
#[derive(Clone, Debug)]
pub struct DraftOpts {
    /// the draft's directory (config.json, model.safetensors)
    pub dir: PathBuf,
    /// drafts verified per cycle (0: chosen per cycle from the measured acceptance, up to block_size - 1)
    pub drafts: usize,
    /// generations verify a tree of up to `tree` rows per cycle (run/tree.rs, crate::draft::tree; sampled ones
    /// with speculative sampling over the tree; 0: a chain of `drafts`)
    pub tree: usize,
}

/// Opt-in beyond-RAM contexts ([`EngineOpts::long`]): requests that do not fit the KV pool (`capacity`) run as a long
/// sequence of up to `max_tokens` with its K / V in a file in `dir`.
#[derive(Clone, Debug)]
pub struct LongCfg {
    pub dir: PathBuf,
    pub max_tokens: usize,
}

/// Text bytes of every token id (byte-level BPE: a token can hold part of a character).
#[derive(Clone)]
pub struct TokenBytes(pub std::sync::Arc<Vec<Vec<u8>>>);

impl std::fmt::Debug for TokenBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenBytes({} tokens)", self.0.len())
    }
}

impl EngineOpts {
    /// Defaults for the model in `model_dir`; derived files are cached in [`default_cache_dir`].
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        EngineOpts {
            model_dir: model_dir.into(),
            cache_dir: default_cache_dir(),
            capacity: 131072,
            prefill_rows: 2048,
            mtp: DEFAULT_MTP,
            dflash: None,
            kv_cache: KvCache::default(),
            token_bytes: None,
            seqs: 1,
            long: None,
            lm_head: LmHeadChoice::A,
        }
    }

    /// Directory holding the model files.
    pub fn weights_dir(&self) -> PathBuf {
        self.model_dir.clone()
    }
}

/// `$MICRINF_HOME/cache`, else `~/.micrinf/cache` (None without $HOME).
pub fn default_cache_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|h| !h.is_empty()).map(PathBuf::from);
    env("MICRINF_HOME").or_else(|| env("HOME").map(|h| h.join(".micrinf"))).map(|h| h.join("cache"))
}

/// Default drafts per cycle of `EngineOpts::mtp`.
pub const DEFAULT_MTP: usize = 1;

/// One decode step's result.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// greedy next token (vocab id) and its logit index (vocabulary A)
    pub token: u32,
    pub index: u32,
    /// GPU execution time of the step's command buffer
    pub gpu_s: f64,
    /// wall time of the step (host prep + encode + GPU + completion)
    pub wall_s: f64,
}

/// Qwen4-35B-A3B decode engine: one token = one command buffer with a concurrent compute encoder and buffer barriers
/// between dependent stages. The kernels follow the op sequence of the reference decode path
/// (`Model::hidden`, `lm_head_two_stage`: the model as MLX ops, used to validate the engine). Some add up in another
/// order than MLX, so the results differ in the last digits: the wide trellis projections, the attention and the
/// indexer scores. Decode steps and verify passes use the same order.
///
/// Prompts: [`Engine::prefill`] (run/prefill.rs, chunked S-row kernels of run/chunk.rs) for > 4 tokens, decode
/// steps otherwise.
pub struct Engine {
    /// weight reads still running during `Engine::open` (first field: dropped, i.e. waited for, before the buffers)
    loading: Option<crate::qwen4::weights::loader::Loading>,
    pub gpu: Gpu,
    pub cfg: Config,
    st: weights::DenseFile,
    arena: Arena,
    pub(crate) lm8: QLin,
    /// the trellis lm_head stage 1 (`lm_head.s1`)
    pub(crate) lm_s1: QLin,
    /// lm_head.s1 and lm_head.c8 rotate with the same signs: one x' for both stages
    pub(crate) lm_share: bool,
    pub(crate) mixer: HyperW,
    pub(crate) layers: Vec<LayerW>,
    /// the part codecs of the expert store's trellis records: the expert kernels decode these (store::codecs_of)
    codecs: Vec<crate::qwen4::weights::codec::Codec>,
    pub(crate) state: Vec<LayerState>,
    pub(crate) act: Act,
    pub(crate) pipes: Vec<Pipeline>,
    pub(crate) pidx: HashMap<PKey, usize>,
    pub ngram: NGram,
    /// vocabulary A index -> token id
    pub vocab_map: Vec<i32>,
    pub capacity: usize,
    /// KV cache format (EngineOpts::kv_cache)
    pub kv: KvCache,
    /// tokens consumed (KV offset)
    pub pos: usize,
    /// conv-state ping-pong parity
    pub(crate) par: usize,
    pub vocab_a: usize,
    /// the recorded commands per step variant as indirect command buffers (executed every token)
    pub(crate) icbs: HashMap<Variant, crate::device::gpu::Icb>,
    /// chunked prefill (None: prompts as decode steps)
    pub(crate) pf: Option<prefill::Pf>,
    /// speculative verify pass (built on first use)
    pub(crate) vf: Option<verify::Verify>,
    /// where the bus rows of the last prefill / verify call live
    bus_src: verify::BusSrc,
    /// position of the first of those rows
    bus_pos: usize,
    /// rows a verify pass may have ([`Engine::set_verify_rows`]; default `SMAX`)
    verify_rows: usize,
    /// smallest verify pass on the merged multi-row kernels ([`Engine::set_block_min`])
    block_min: usize,
    /// DFlash2 target-feature capture ([`Engine::set_capture`]; None: off)
    capture: Option<Capture>,
    /// commit copy still running on the GPU (see `Engine::settle`)
    ///
    /// CPU access to the shared buffers (the invariant behind the engine's `as_slice` / `as_mut_slice` calls, "GPU
    /// idle"): every compute command buffer is waited for before the engine call that submitted it returns (the
    /// prefill's two overlapping ones and the tiered step's included, on error paths too), so between calls the GPU
    /// runs at most these commit command buffers, which write the DeltaNet / conv / PLE state buffers and (a tree
    /// commit, run/tree.rs) the KV / indexer key / group key rows, the verify pass's feature and bus rows and the
    /// tree buffers: code that reads or writes those, or reallocates buffers, calls `settle` first.
    pending_copy: std::cell::RefCell<Vec<crate::device::gpu::Pending>>,
    /// MTP head weights read with the engine (`Engine::open` with_mtp), until taken
    mtp_w: Option<MtpWeights>,
    /// presence penalty of the current response (ops/head.rs)
    pub(crate) pen: head::Penalty,
    /// bytes between the router top-k slots of consecutive layers in act.idx (and the verify pass's idx): 0 = one
    /// slot shared by all layers; with usage statistics (crate::stats) one per layer, read after each pass
    pub(crate) idx_stride: usize,
    /// the selected sequence's images (where their pads are): the 3-D rotary positions follow from them (vision)
    pub(crate) rope: ImageSpans,
    /// the vision folder of the model (None: the model takes no images)
    pub(crate) vision_dir: Option<std::path::PathBuf>,
    /// the image rows of the prompt being prefilled: (sequence index of the first pad, rows), set by the caller of
    /// `prefill` ([`Engine::set_image_rows`])
    pub(crate) vis: Vec<(usize, crate::qwen4::vision::ImageRows)>,
    /// the vision tower while sequences have images to make (`backend/task.rs`)
    pub(crate) tower: Option<crate::qwen4::vision::Tower>,
    /// the tower's rows of the images seen, by digest (`run/rows_cache.rs`)
    pub(crate) rows_cache: rows_cache::RowsCache<crate::qwen4::vision::ImageRows>,
    /// selected sequence (context/seq.rs); the others' state is parked
    pub(crate) slot: usize,
    pub(crate) parked: Vec<Option<seq::Parked>>,
    /// the paged KV pool: page tables and refcounts (context/seq.rs)
    pub(crate) kvp: seq::KvPages,
    /// the MTP layer's K / V pool buffers (paged with the sequences' tables)
    pub(crate) mtp_kv: Option<[Buffer; 2]>,
    /// per sequence: its KV swapped out to a file (context/swap.rs)
    pub(crate) swapped: Vec<Option<swap::Swapped>>,
    /// tiered KV of the selected sequence (context/tiered.rs; None: off, the normal decode path)
    pub(crate) tier: Option<tiered::TierGpu>,
    /// beyond-RAM sequence (context/longseq.rs): SSD file, page table, residency
    pub(crate) long: Option<longseq::LongSeq>,
    /// EngineOpts::long
    pub long_cfg: Option<LongCfg>,
    /// its prefill window (one layer's whole K / V) while a long prefill runs
    pub(crate) long_pf: Option<longseq::Window>,
}

/// DFlash2 target-feature capture: the attention-input mix (hyper-connection `mixed` rows) of `layers` is copied into
/// a [rows][5][H] fp16 buffer by verify passes (`Verify::feat`) and prefill chunks (`prefill`).
pub(crate) struct Capture {
    pub(crate) layers: Vec<usize>,
    pub(crate) prefill: Option<Buffer>,
}

impl Engine {
    pub fn new(o: &EngineOpts) -> Result<Engine> {
        Engine::open(o, false)
    }

    pub(crate) fn pipe(&self, src: &'static str, targs: &[(&'static str, TArg)]) -> &Pipeline {
        let k = pkey(src, targs);
        &self.pipes[*self.pidx.get(&k).unwrap_or_else(|| panic!("pipeline {src} {targs:?} not registered"))]
    }

    pub(crate) fn wa(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena.buf, offset: off }
    }

    /// Lets verify passes take up to `rows` rows (`VERIFY_MAX_ROWS` ..= `VERIFY_BLOCK_ROWS`: block verification of
    /// a DFlash2 draft); allocates max(4, rows - 1) DeltaNet scratch slots (~60 MB each). Before the first verify pass.
    /// Verify passes of at least `rows` rows run on the merged multi-row kernels (default: more than
    /// `VERIFY_MAX_ROWS`).
    pub fn set_block_min(&mut self, rows: usize) {
        self.block_min = rows;
    }

    pub fn set_verify_rows(&mut self, rows: usize) -> Result<()> {
        if !(1..=VERIFY_BLOCK_ROWS).contains(&rows) {
            return Err(Error(format!("verify rows {rows} (1..={VERIFY_BLOCK_ROWS})")));
        }
        if self.vf.is_some() {
            return Err(Error("set_verify_rows after the verify pass was built".into()));
        }
        self.verify_rows = rows.max(VERIFY_MAX_ROWS);
        Ok(())
    }

    /// Captures the attention input (the attention hyper-connection's mixed rows) of `layers` (5, in feature order)
    /// in verify passes and prefill chunks, for a DFlash2 draft ([`Engine::spec_features`]). Before the first verify
    /// pass; does not change any output.
    pub fn set_capture(&mut self, layers: &[usize]) -> Result<()> {
        if layers.len() != crate::qwen4::dflash2::NF || layers.iter().any(|&l| l >= self.layers.len()) {
            return Err(Error(format!("capture layers {layers:?}")));
        }
        if self.vf.is_some() {
            return Err(Error("set_capture after the verify pass was built".into()));
        }
        let prefill = match self.pf.as_ref() {
            Some(pf) => Some(self.gpu.buffer(pf.c.rows * crate::qwen4::dflash2::FEAT * 2)?),
            None => None,
        };
        self.capture = Some(Capture { layers: layers.to_vec(), prefill });
        Ok(())
    }

    /// The MTP head weights read with the engine (`Engine::open` with MTP), once.
    pub(crate) fn take_mtp_weights(&mut self) -> Option<MtpWeights> {
        self.mtp_w.take()
    }
}

impl Engine {
    // ---------------------------------------------------------------- encoding helpers
    pub(crate) fn d(
        &self,
        enc: &Recorder,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.pipe(src, targs), args, grid, tg)
    }

    pub(crate) fn fc(&self, i: usize) -> Arg<'_> {
        Arg { buf: &self.act.fc, offset: 4 * i }
    }

    /// `KQ` template argument of the KV cache kernels
    pub(crate) fn kq(&self) -> (&'static str, TArg) {
        ("KQ", i(self.kv.kq() as i64))
    }

    fn encode(&self, enc: &Recorder, v: Variant) -> Result<()> {
        let a = &self.act;
        self.d(
            enc,
            "hyper_embed",
            &[("H", i(H as i64)), ("NS", i(NS as i64))],
            &[Arg::from(&a.emb_row), Arg::from(&a.hx)],
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let mut ai = 0;
        for (li, l) in self.layers.iter().enumerate() {
            let s = &self.state[li];
            if let Some(p) = &l.ple {
                // (the first reader of the n-gram rows, which the step may still be reading)
                enc.cut();
                self.enc_ple(enc, p, v)?;
            }
            self.enc_hyper(enc, &l.attn_hc)?;
            match &l.mixer {
                Mixer::Lin(w) => self.enc_lin(enc, s, w, v)?,
                Mixer::Attn(w) => {
                    self.enc_attn(enc, s, w, v, ai)?;
                    ai += 1;
                }
            }
            self.enc_hyper(enc, &l.mlp_hc)?;
            self.enc_moe(enc, li, &l.moe)?;
        }
        self.enc_head(enc)
    }

    /// Consumes `token` at position `pos` (appends it to the context) and returns the greedy next token. After an error
    /// the context is empty.
    pub fn step(&mut self, token: u32) -> Result<Step> {
        if self.long.is_some() {
            return self.long_step(token);
        }
        let t0 = Instant::now();
        let v = self.prep_step(token)?;
        let (has_ple, ngram, dst) = (self.has_ple(), &mut self.ngram, &self.act.emb);
        let r = self.gpu.run_icb(&self.icbs[&v], || if has_ple { ngram_row(ngram, token, dst) } else { Ok(()) });
        let tm = self.or_lost(r)?;
        self.pos += 1;
        self.par ^= 1;
        if self.idx_stride > 0 {
            crate::stats::experts(&self.act.idx.to_vec::<i32>(), self.layers.len(), self.idx_stride / 4, 1);
        }
        let out = self.act.out.to_vec::<i32>();
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: tm.seconds, wall_s: t0.elapsed().as_secs_f64() })
    }

    /// Whether a layer reads the n-gram rows.
    pub(crate) fn has_ple(&self) -> bool {
        self.layers.iter().any(|l| l.ple.is_some())
    }

    /// Host side of a decode step without the n-gram row (embedding row and parameters written, the variant's command
    /// list recorded once); returns the variant to run (for [`Engine::step`]).
    fn prep_step(&mut self, token: u32) -> Result<Variant> {
        self.prep_step_v(token, false)
    }

    /// [`Engine::prep_step`]; `tier`: the tiered variant (context/tiered.rs; sparse steps only).
    pub(crate) fn prep_step_v(&mut self, token: u32, tier: bool) -> Result<Variant> {
        self.bus_src = verify::BusSrc::None;
        let pos = self.pos;
        let limit = match (&self.tier, tier) {
            (Some(t), true) => t.lcap,
            _ => self.mapped(self.slot),
        };
        if pos >= limit {
            return Err(Error(format!("context full ({limit} tokens)")));
        }
        if token as usize >= self.cfg.vocab {
            return Err(Error(format!("token {token} out of range")));
        }
        // SAFETY: GPU idle between steps (see `pending_copy`; the commit copy does not touch emb_row); the only view
        unsafe {
            weights::read_embedding(&self.st, token as usize, H, self.act.emb_row.as_mut_slice::<u16>())?;
        }
        let t_ = pos + 1;
        let ng = t_ / RATIO;
        let n_attn = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
        let g = if t_.is_multiple_of(RATIO) { (t_ / RATIO) as i32 - 1 } else { -1 };
        let prm: [i32; 8] = [pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0];
        // SAFETY: as above (prm)
        let dst = unsafe { self.act.prm.as_mut_slice::<i32>() };
        dst[..8].copy_from_slice(&prm);
        dst[PRM_DELTA] = self.rope.delta(pos);
        let v = Variant {
            slot: self.slot,
            par: self.par,
            sparse: ng > KG,
            group_done: t_.is_multiple_of(RATIO),
            tier: tier && ng > KG,
        };
        if !self.icbs.contains_key(&v) {
            let rec = Recorder::default();
            self.encode(&rec, v)?;
            self.icbs.insert(v, self.gpu.make_icb(&rec.finish())?);
        }
        Ok(v)
    }
}

/// The n-gram row of `token` (which joins the context) into `dst` as fp16.
pub(crate) fn ngram_row(ngram: &mut NGram, token: u32, dst: &Buffer) -> Result<()> {
    let e = ngram.embed(token as i64)?;
    // SAFETY: no GPU work that reads the buffer is submitted (Gpu::run_icb hands over its readers afterwards); the only
    // view
    let dst = unsafe { dst.as_mut_slice::<u16>() };
    for (d, v) in dst.iter_mut().zip(e) {
        *d = f32_to_f16(v);
    }
    Ok(())
}
