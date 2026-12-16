//! Prefill (S > 1 tokens per step) for the Qwen4 engine: chunked processing of a prompt (2048 rows per chunk by
//! default), every layer as a handful of large GPU dispatches, one command buffer per chunk, no host synchronisation
//! inside a chunk (the routed-expert tiles are built on the GPU).
//!
//! Reference: the model as a sequence of MLX ops for S > 1 (`ple`, `hyper`, `deltanet`, `attention` + `indexer`,
//! `moe` with routed experts per bank, `Linear` = `mx::quantized_matmul` / `mx::matmul`). Every kernel reproduces the
//! MLX op it replaces for the shapes of a 2048-row chunk bit for bit unless noted (kernels/prefill_*.metal;
//! checked against MLX during development):
//!
//! | kernel | replaces (reference / MLX op) |
//! |---|---|
//! | `kPfQ8Gemm` | INT8 g128 `Linear` (`affine_qmm_t_nax`; MLX takes other routes for M <= 32: not exact there) |
//! | `kPfF16Gemm` | fp16 `Linear` with N > 64 and M > 64 (`steel_gemm_fused_nax`; MLX's NAX split-K for router / indexer qk at 64 < M < 1024 is not ported) |
//! | `kPfThinGemm` | fp16 `Linear` with N <= 64 or M <= 64 (`gemm_thin_nax`: in_proj_ba, block_inject) |
//! | `kPfGemv` | shared_expert_gate (`mx::matmul` with N = 1 = MLX gemv over the rows) |
//! | `kPfRms` | `Model::rms` (rms_single_row) |
//! | `kPfHyperAct`, `kPfHyperMix`, `kPfInject` | hyper-connection element-wise ops, `h0 + y * inj` |
//! | `kPfInjectRms`, `kPfMoeCombineRms` | `h0 + y * inj` (mixer) / the MoE combine, each fused with the `Model::rms` of the hyper-connection that follows (same arithmetic as `kPfInject` / `kPfMoeCombine` + `kPfRms`) |
//! | `kPfPleGate`, `kPfPleConv` | `Model::ple` (gate, dilated short conv with the 9-row state) |
//! | `kPfGdnPrep`, `kPfGdnChunk` / `kPfGdnPre` + `kPfGdnScan`, `kPfGdnOut` | DeltaNet (conv + silu, l2norm, `gated_delta_update` = MLX `gated_delta_fused_nax`, RMSNormGated); large chunks split the delta rule into steps of 32 rows: what needs no state (all steps in parallel), then the walk of the state (other order of the sums) |
//! | `kPfAttnPrep`, `kPfAttn` | q/k norm, RoPE, KV append, causal SDPA (`attention_nax_dsplit`) + gate |
//! | `kPfIdxQ`, `kPfIdxGroupKeys` | indexer queries / pooled group keys |
//! | `kLcPfScoreNax`, `kLcPfSelectList`, `kLcPfGatherAttn` | QSA (T > 2051): scores, per-row top-512, sparse attention (src/longctx; NOT bit-exact: MLX runs a dense masked SDPA and an f32 NAX GEMM for the scores) |
//! | `kPfRouter` | softmax + argpartition (stable sort; parallel argmax, ties to the lower index) + renormalisation |
//! | `kPfMoeTiles` | the host-side pair sort of `routed_prefill_banks` (GPU, worst-case tile list) |
//! | `kPfMoeHad`, `kGroupedNax2`, `kPfMoeAct`, `kPfMoeCombine` | routed experts: H(x * sin) per token (gathered per tile inside kGroupedNax2), gate_up, swiglu + H(. * sdn), down, weighted sum + FP16 expert + shared expert + inject (kGroupedNax2 applies the row scale after the MMA, so it is not bit-identical to a dequantize-then-matmul reference) |
//!
//! Chunks of 256 rows or more replace some of these:
//!
//! | kernel | instead of |
//! |---|---|
//! | `kPfMm` | `kPfF16Gemm` (same bits): one matmul2d tile per simdgroup, operands read straight from device memory |
//! | `kPfMmDown`, `kPfMmMix` | a hyper-connection's two products with `kPfHyperAct` / `kPfHyperMix` (same bits) |
//! | `kPfKvCopy` + `kPfAttnTile` | `kPfAttn` (same sums in another order: not bit-exact) |
//! | `kPfKeyCopy`, `kPfScores`, `kPfLimits`, `kPfBlockGroups` | `kLcPfScoreNax`, `kLcPfSelectList`: the same scores and groups, per token only the last group it takes, per 4 tokens the union |
//! | `kPfQueryRows`, `kPfAttnGroups` | `kLcPfGatherAttn`: 4 tokens at a time over the union of their groups, each token seeing its own (other order of the sums) |
//! | `kPfRowsInt8` + `kGroupedNax2` in INT8 | `kGroupedNax2` for part codecs of at most 5 bits (int8.rs; rounds to INT8) |
//!
//! # One chunk (S rows at positions off .. off + S), per layer
//!
//! ```text
//! [PLE, layer 1]           key / value fp16 GEMMs, rms x 3, gate, conv (+ state) -> hx += ple
//! attn hyper-connection    [rms(hx), fused into the previous combine unless a PLE comes between] -> q8 down (8192 ->
//!                          256) | thin inject (8192 -> 4) -> silu(./4) -> q8 up -> mix
//! DeltaNet (30 layers)     q8 qkvz | thin ba -> prep -> chunked delta rule: pre (all 32-row steps) -> scan (state in
//!                          place) -> out norm -> q8 out_proj
//! attention (10 layers)    q8 q | f16 kv | f16 indexer qk -> prep (+ indexer q) -> new group keys ->
//!                          T <= 2051: causal NAX attention; else NAX scores -> per-row top-512 lists -> gather attention
//!                          -> q8 o_proj
//! inject + rms             hx += y * inj, hn = rms(hx) (the mlp hyper's norm)
//! mlp hyper-connection     as above (rms already done)
//! MoE                      f16 router | q8 shared gate_up | gemv shared gate [| f16 FP16-expert gate_up] -> router top-8
//!                          | H(x * sin) | swiglu -> GPU tiles -> kGroupedNax2 gate_up (rows via tok) | q8 shared down
//!                          [| f16 FP16-expert down] -> swiglu + Hadamard -> kGroupedNax2 down -> combine + inject
//!                          (+ rms of the next hyper-connection)
//! ```
//! After the last layer the final mixer hyper-connection runs on all S rows (MLX numerics of the reference prefill) and the
//! engine's two-stage lm_head on the last row, in the same command buffer.
//!
//! # Routed experts: GPU tiles
//!
//! A host-side implementation would sync once per layer, sort the (token, expert) pairs by expert on the CPU and
//! upload tiles of <= 64 rows per expert. Here one threadgroup (`kPfMoeTiles`) counts the pairs per
//! expert, assigns rows expert by expert and writes the tiles into a worst-case list (ceil(8 S / 64) + 256 tiles);
//! kGroupedNax2 runs on that fixed grid and threadgroups of empty tiles return at once. Rows are independent in the
//! GEMM, so the order of the rows inside an expert (atomics) does not change any output.
pub mod int8;
pub mod kernels;

use std::collections::HashMap;

use crate::gpu::{Arg, Buffer, Gpu, Pipeline, Result};
use crate::kv::KvCache;
use kernels::*;

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// Qwen4-35B-A3B dimensions used by the prefill kernels.
pub mod dims {
    pub const H: usize = 2048;
    pub const NS: usize = 4;
    pub const HC: usize = NS * H;
    pub const NK: usize = 16;
    pub const NV: usize = 32;
    pub const DK: usize = 128;
    pub const DV: usize = 128;
    pub const CD: usize = 2 * NK * DK + NV * DV;
    pub const QZ: usize = CD + NV * DV;
    pub const NH: usize = 16;
    pub const NKV: usize = 2;
    pub const HD: usize = 256;
    pub const RD: usize = 64;
    pub const ID: usize = 128;
    pub const IH: usize = 4;
    pub const KG: usize = 512;
    pub const THETA: f32 = 1e7;
    pub const EPS: f32 = 1e-6;
    /// experts, routed per token, expert intermediate size, shared expert intermediate size
    pub const E: usize = 256;
    pub const TOPK: usize = 8;
    pub const I: usize = 512;
    pub const SI: usize = 512;
    /// hyper-connection low rank
    pub const HL: usize = 256;
    /// template value of kLcPfSelect's MAXG (no longer a limit: the selection handles any group count)
    pub const MAXG: usize = 32768;
}
use dims::*;

/// An INT8 g128 linear in the engine's weight arena: (w, scales, biases), K inputs, N outputs; or (`c8`: the rows of
/// the first tensor) a trellis tensor (src/c8.rs): (words rows4, f32 row scales, i8 signs; a fused pair's second
/// tensor from row c8 on, its signs K further on; `one_x`: the pair shares its signs, one x' serves both).
#[derive(Clone, Copy)]
pub struct QW<'a> {
    pub w: [Arg<'a>; 3],
    pub k: usize,
    pub n: usize,
    pub c8: Option<usize>,
    pub bits: usize,
    pub one_x: bool,
}
/// An fp16 linear [N, K].
#[derive(Clone, Copy)]
pub struct FW<'a> {
    pub w: Arg<'a>,
    pub k: usize,
    pub n: usize,
}

/// DeltaNet layer weights + state (the decode engine's `LinW` / `LayerState`).
pub struct LinLayer<'a> {
    pub qkvz: QW<'a>,
    pub ba: FW<'a>,
    pub conv_w: Arg<'a>,
    pub alog: Arg<'a>,
    pub dtb: Arg<'a>,
    pub nw: Arg<'a>,
    pub out: QW<'a>,
    /// f32 [NV][DV][DK], updated in place
    pub state: &'a Buffer,
    /// conv state [3][CD] fp16: read `conv_in`, write `conv_out` (the engine's ping-pong pair)
    pub conv_in: &'a Buffer,
    pub conv_out: &'a Buffer,
}

/// Full-attention layer weights + caches (the engine's `AttnW` / `LayerState`, caches [NKV][CAP][HD], ik [CAP][ID],
/// kg [CAP/4][ID]).
pub struct AttnLayer<'a> {
    pub q: QW<'a>,
    pub kv: FW<'a>,
    pub iqk: FW<'a>,
    pub qn: Arg<'a>,
    pub kn: Arg<'a>,
    pub iqn: Arg<'a>,
    pub ikn: Arg<'a>,
    pub o: QW<'a>,
    /// K, V, indexer keys, group keys at the sequence's first row (engine/seq.rs)
    pub kc: Arg<'a>,
    pub vc: Arg<'a>,
    pub ik: Arg<'a>,
    pub kg: Arg<'a>,
    /// the sequence's KV page table (engine/seq.rs)
    pub pt: Arg<'a>,
}

pub enum MixerLayer<'a> {
    Lin(LinLayer<'a>),
    Attn(AttnLayer<'a>),
}

/// A hyper-connection (reference `Model::hyper`): hc_norm weight [NS H], down (NS H -> 256), up (256 -> NS H), optional
/// block inject (NS H -> NS, fp16).
pub struct HyperArgs<'a> {
    pub norm: Arg<'a>,
    pub down: QW<'a>,
    pub up: QW<'a>,
    pub inject: Option<FW<'a>>,
}

/// PLE of one layer (reference `Model::ple`): key / value projections of the n-gram embedding, the three norms, the conv
/// weight [NS H][4], the conv state ping-pong pair [9][NS H].
pub struct PleArgs<'a> {
    pub key: FW<'a>,
    pub val: FW<'a>,
    pub norm_key: Arg<'a>,
    pub norm_query: Arg<'a>,
    pub norm_conv: Arg<'a>,
    pub conv_w: Arg<'a>,
    pub st_in: &'a Buffer,
    pub st_out: &'a Buffer,
}

/// A layer's routed-expert bank (`store::LayerBank` fields).
pub struct BankArgs<'a> {
    pub gv: &'a Buffer,
    pub gs: &'a Buffer,
    pub dv: &'a Buffer,
    pub ds: &'a Buffer,
    pub sin: &'a Buffer,
    pub sdn: &'a Buffer,
    /// per-expert maps of the gate_up and the down bank
    pub emap: &'a Buffer,
    pub dmap: &'a Buffer,
    /// part codecs of the gate_up and the down bank (`store::LayerBank::codecs`)
    pub codecs: [u32; 2],
}

/// MoE of one layer (reference `Model::moe`).
pub struct MoeArgs<'a> {
    pub router: FW<'a>,
    pub sgu: QW<'a>,
    pub sdown: QW<'a>,
    /// shared_expert_gate weight [H]
    pub sgate: Arg<'a>,
    pub bank: BankArgs<'a>,
    /// FP16 routed expert (format 0): gate_up [2 I, H], down [H, I]
    pub special: Option<(FW<'a>, FW<'a>)>,
    /// int [1]: the FP16 expert's id (or -1)
    pub spe: Arg<'a>,
}

/// What the decode engine provides to [`Prefill`]: per-layer weights and state.
pub trait PrefillHost {
    fn layers(&self) -> usize;
    fn mixer(&self, layer: usize) -> MixerLayer<'_>;
    fn ple(&self, layer: usize) -> Option<PleArgs<'_>>;
    fn attn_hyper(&self, layer: usize) -> HyperArgs<'_>;
    fn mlp_hyper(&self, layer: usize) -> HyperArgs<'_>;
    fn moe(&self, layer: usize) -> MoeArgs<'_>;
    /// the final mixer hyper-connection (no inject)
    fn final_mixer(&self) -> HyperArgs<'_>;
}

/// Activations of one chunk (rows <= `rows`).
pub struct ChunkBuffers {
    pub rows: usize,
    /// bus [rows, NS H] fp16 (written by the host before the chunk: 4 copies of the token embeddings)
    pub hx: Buffer,
    /// mixer / MoE input [rows, H]
    pub m: Buffer,
    /// mixer output [rows, H]
    pub y: Buffer,
    pub qkvz: Buffer,
    pub ba: Buffer,
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub g: Buffer,
    pub beta: Buffer,
    pub yd: Buffer,
    /// what kPfGdnPre leaves for kPfGdnScan: [ceil(rows / 32)][NV][GDN_STEP] f32
    pub gpre: Buffer,
    pub hout: Buffer,
    pub qg: Buffer,
    pub kv: Buffer,
    pub qk: Buffer,
    pub qa: Buffer,
    pub og: Buffer,
    pub iq: Buffer,
    /// dummy mask argument of the causal attention kernel
    pub mask: Buffer,
    /// gather QSA: scores [rows, cap / 4] f32 (row stride cap / 4), per-row group lists [rows, KG] i32, dummy words
    pub lsc: Buffer,
    pub rsel: Buffer,
    pub words: Buffer,
    /// int params: [S] / [S, off] / attention / indexer blocks (written by the host before encoding)
    pub prm: Buffer,
    pub fprm: Buffer,
    /// long-context int32 [16] block (longctx::Params)
    pub lp: Buffer,
    // hyper-connection
    pub hn: Buffer,
    pub dn: Buffer,
    pub wa: Buffer,
    pub up: Buffer,
    pub bi: Buffer,
    pub inj: Buffer,
    // PLE
    pub emb: Buffer,
    pub knr: Buffer,
    pub kn: Buffer,
    pub qn: Buffer,
    pub val: Buffer,
    pub gv: Buffer,
    pub gvn: Buffer,
    // MoE
    pub rl: Buffer,
    /// router top-k [rows, TOPK] i32; with [`ChunkBuffers::with_layer_idx`] one such slot per layer
    pub idx: Buffer,
    /// bytes between the idx slots of consecutive layers (0: one slot shared by all layers)
    pub idx_stride: usize,
    pub w: Buffer,
    pub sg: Buffer,
    pub sgu: Buffer,
    pub sa: Buffer,
    pub sh: Buffer,
    pub tiles: Buffer,
    pub tok: Buffer,
    pub pw: Buffer,
    pub src: Buffer,
    pub cnt: Buffer,
    pub xs: Buffer,
    pub gu: Buffer,
    pub hh: Buffer,
    pub ye: Buffer,
    pub spgu: Buffer,
    pub spa: Buffer,
    pub spy: Buffer,
}

/// Routed-expert tile rows of kGroupedNax2.
pub const TILE_ROWS: usize = 64;
/// Worst-case number of routed-expert tiles for `rows` rows.
/// Routed experts with fewer rows than this in a chunk run as column tiles on the ALU (kPfColA / kPfColB: one weight
/// decode per 8 rows) instead of kGroupedNax2's 16-row fragments; MICRINF_PF_COLMIN (default 5, 0: off; 2-bit prefill
/// of 38 / 119 / 410 tokens 98 / 172 / 404 -> 81 / 154 / 385 ms, 2048 the same; 3: 83 / 156, 8: 86 / 163)
pub fn col_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MICRINF_PF_COLMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(5))
}

/// kPfColA / kPfColB arithmetic: fp16 pair products per 8 values (1) or the A1 canonical order (0);
/// MICRINF_PF_COLFAST (default 1)
pub fn col_fast() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MICRINF_PF_COLFAST").map(|v| v != "0").unwrap_or(true))
}

pub fn max_tiles(rows: usize) -> usize {
    (rows * TOPK).div_ceil(TILE_ROWS) + E
}

impl ChunkBuffers {
    pub fn new(gpu: &Gpu, rows: usize, cap: usize) -> Result<Self> {
        let h = |n: usize| gpu.buffer(rows * n * 2);
        let i32s = |n: usize| gpu.buffer(n * 4);
        let np = rows * TOPK;
        Ok(ChunkBuffers {
            rows,
            hx: h(HC)?,
            m: h(H)?,
            y: h(H)?,
            qkvz: h(QZ)?,
            ba: h(2 * NV)?,
            q: h(NK * DK)?,
            k: h(NK * DK)?,
            v: h(NV * DV)?,
            g: gpu.buffer(rows * NV * 4)?,
            beta: gpu.buffer(rows * NV * 4)?,
            yd: h(NV * DV)?,
            gpre: gpu.buffer(rows.div_ceil(32) * NV * GDN_STEP * 4)?,
            hout: h(NV * DV)?,
            qg: h(NH * 2 * HD)?,
            kv: h(2 * NKV * HD)?,
            qk: h((IH + 1) * ID)?,
            qa: h(NH * HD)?,
            og: h(NH * HD)?,
            iq: h(IH * ID)?,
            mask: gpu.buffer(4)?,
            lsc: gpu.buffer_prio(rows * (cap / 4) * 4, crate::mlock::Prio::State)?,
            rsel: i32s(rows * KG)?,
            words: i32s(16)?,
            prm: gpu.buffer(64 * 4)?,
            fprm: gpu.buffer(16 * 4)?,
            lp: gpu.buffer(16 * 4)?,
            hn: h(HC)?,
            dn: h(HL)?,
            wa: h(HL)?,
            up: h(HC)?,
            bi: h(NS)?,
            inj: h(NS)?,
            emb: h(H)?,
            knr: h(HC)?,
            kn: h(HC)?,
            qn: h(HC)?,
            val: h(H)?,
            gv: h(HC)?,
            gvn: h(HC)?,
            rl: h(E)?,
            idx: i32s(np)?,
            idx_stride: 0,
            w: gpu.buffer(np * 2)?,
            sg: h(1)?,
            sgu: h(2 * SI)?,
            sa: h(SI)?,
            sh: h(H)?,
            tiles: i32s(max_tiles(rows) * 4)?,
            tok: i32s(np)?,
            pw: i32s(np)?,
            src: i32s(np)?,
            cnt: i32s(4)?,
            xs: h(H)?,
            gu: gpu.buffer(np * 2 * I * 2)?,
            hh: gpu.buffer(np * I * 2)?,
            ye: gpu.buffer(np * H * 2)?,
            spgu: h(2 * I)?,
            spa: h(I)?,
            spy: h(H)?,
        })
    }

    /// One router top-k slot per layer in `idx` (crate::stats reads them after the chunk).
    pub fn with_layer_idx(mut self, gpu: &Gpu, layers: usize) -> Result<Self> {
        self.idx_stride = self.rows * TOPK * 4;
        self.idx = gpu.buffer(layers * self.idx_stride)?;
        Ok(self)
    }

    /// Writes rows `r0 ..` of the bus: 4 copies of each fp16 embedding row (`emb` [n, H] as u16 bits).
    ///
    /// # Safety
    /// The GPU must not be using `hx`.
    pub unsafe fn write_bus(&self, emb: &[u16]) {
        // SAFETY: the GPU does not use `hx` (this function's contract); the only view, bounds-checked writes
        let hx = unsafe { self.hx.as_mut_slice::<u16>() };
        // (32 MB for 2048 rows, and the GPU waits for it: on 4 threads)
        const ROWS: usize = 512;
        let copy = |hx: &mut [u16], emb: &[u16]| {
            for (o, row) in hx.chunks_mut(NS * H).zip(emb.chunks(H)) {
                o.chunks_mut(H).for_each(|o| o.copy_from_slice(row));
            }
        };
        std::thread::scope(|s| {
            let mut parts = hx.chunks_mut(ROWS * NS * H).zip(emb.chunks(ROWS * H));
            let first = parts.next();
            parts.for_each(|(o, e)| {
                s.spawn(move || copy(o, e));
            });
            first.into_iter().for_each(|(o, e)| copy(o, e));
        });
    }
}

/// Param block slots (i32 offsets into `ChunkBuffers::prm`): each dispatch binds its own slice.
mod slot {
    pub const S: usize = 0; //            [S]                         (GEMMs, GDN, glue)
    pub const S_OFF: usize = 4; //        [S, off]                    (attn / indexer-q prep)
    pub const ATT: usize = 8; //          [S, T, off, mask stride]
    pub const GK: usize = 12; //          [g0, g1]                    (new group keys)
    pub const ROW: usize = 28; //         [S - 1]                     (last row)
                               // float block: [0] reps, [1] 1/sqrt(dk), [2] eps, [3] log2(theta), [4] theta, [5] sqrt(ID), [6] 1/sqrt(HD), [7] sqrt(H)
}

/// Compiled prefill pipelines for the model's shapes.
pub struct Prefill {
    pub cap: usize,
    /// KV cache format (`KQ` template argument of the attention kernels)
    pub kv: KvCache,
    /// rows per chunk (the chunk buffers' size)
    pub rows: usize,
    pipes: HashMap<String, Pipeline>,
    gemm: GemmCfg,
    /// part codecs of the store, each with its own kGroupedNax2 instance
    fmts: Vec<i64>,
    /// those whose large tiles run in INT8
    int8: int8::Int8,
    /// fp16 scratch of the trellis projections ([`Prefill::enable_c8`])
    c8: Option<Buffer>,
    /// which trellis projections run natively (kPfC8Rot + kC8Nax) instead of kC8Deq + an fp16 GEMM
    c8_route: C8Route,
    /// chunks from [`LARGE`] rows on use the kernels made for them (false, for the tests: those of smaller chunks)
    pub large: bool,
}

/// Rows of a large chunk: its dense products run on kPfMm and its attention on kPfAttnTile / kPfAttnGroups, which touch
/// whole tiles of up to 64 rows, and its experts of few bits in INT8 (int8.rs)
const LARGE: usize = 256;
/// f32 values of kPfGdnPre per step of 32 rows and value head: two 32 x 32 matrices in fp16, 2 x 32 values
const GDN_STEP: usize = 1024 + 64;
/// Rows from which every trellis projection is dequantized first (measured at 2,048 only)
const DEQ_ROWS: usize = 2048;
/// Positions up to which every token attends to every earlier one (the sparse selection starts beyond KG groups of 4)
const DENSE: usize = 4 * KG;
/// Groups 4 tokens can attend to together: KG selected and one unfinished each, rounded up to the tile's 8
const UNION: usize = (4 * (KG + 1)).next_multiple_of(8);
const fn mm_fits(k: usize, n: usize) -> bool {
    k.is_multiple_of(64) && n.is_multiple_of(128)
}

/// Prefill route of the trellis projections (MICRINF_C8_PREFILL): `deq` every projection as kC8Deq + an fp16 GEMM,
/// `nax` every one that fits kC8Nax natively, `auto` (default) natively when it fits, rotating the chunk's rows costs
/// less than dequantizing the weights (rows x rotations < N) and the chunk has fewer than DEQ_ROWS rows (from there on
/// kPfMm's product of the dequantized weights is faster).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C8Route {
    Deq,
    Nax,
    Auto,
}
impl C8Route {
    pub fn from_env() -> C8Route {
        match std::env::var("MICRINF_C8_PREFILL").as_deref() {
            Ok("deq") => C8Route::Deq,
            Ok("nax") => C8Route::Nax,
            _ => C8Route::Auto,
        }
    }
}

/// (H, H): the MTP head's fc_embedding / fc_hidden (prefill rows of the draft cache, engine/verify.rs)
const Q8_SHAPES: [(usize, usize); 8] =
    [(H, QZ), (NV * DV, H), (H, NH * 2 * HD), (HC, HL), (HL, HC), (H, 2 * SI), (SI, H), (H, H)];
/// Whether a trellis projection (K, N, first tensor's rows N0) fits kC8Nax: K a multiple of 512 (whole 64-column
/// blocks of 16 segments x 4 states down to 4 segments x 16 states), every tensor's rows a multiple of the 64-row tile.
fn c8_nax_fits(k: usize, n: usize, n0: usize) -> bool {
    k.is_multiple_of(512) && n0.is_multiple_of(C8_NAX[1]) && (n - n0).is_multiple_of(C8_NAX[1])
}
/// kC8Nax tile: BM tokens, BN rows, NSG simdgroups (MLX's staged qmm tile; larger token tiles and 8 simdgroups were
/// slower on the M5)
const C8_NAX: [usize; 3] = [64, 64, 4];
/// kC8Nax template arguments: K, the tensor's rows, the output row stride, the x' row stride, the tile
fn c8_nax_targs(k: usize, rows: usize, ys: usize, xs: usize) -> Vec<i64> {
    let [bm, bn, nsg] = C8_NAX;
    [k, rows, ys, xs, bm, bn, nsg].map(|v| v as i64).to_vec()
}
/// fp16 projections (K, N) with N > 64 (regular NAX GEMM for M > 64, thin kernel for M <= 64)
const F16_SHAPES: [(usize, usize); 6] = [(H, 2 * NKV * HD), (H, (IH + 1) * ID), (H, E), (H, HC), (H, H), (I, H)];
/// fp16 projections with N <= 64 (always the thin kernel): in_proj_ba, block_inject
const THIN_SHAPES: [(usize, usize); 2] = [(H, 2 * NV), (HC, NS)];
/// KV page template argument `LP` (crate::kv::page_log)
#[allow(non_snake_case)]
fn LPG() -> i64 {
    crate::kv::page_log() as i64
}
const ATT_TILE: [i64; 4] = [64, 32, 4, 2]; // BQ, BK, WM, WN: MLX's NAX configuration for head dim 256
/// MLX gemv_axbpy tile choice (non-transposed kernel) for y[N] = W[N, K] x: [BM, BN, SM, SN, TM, TN]
pub fn gemv_cfg(n: usize, k: usize) -> [usize; 6] {
    let (tn, mut sm, mut sn, mut bn) = (4, 1, 32, 1);
    let mut bm = if n >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n {
        bm = 1;
        bn = 8;
    }
    let tm = if n < 4 { 1 } else { 4 };
    [bm, bn, sm, sn, tm, tn]
}
/// MLX gemm_thin_nax split for M rows: (SN, KS)
fn thin_split(m: usize) -> (usize, usize) {
    if m < 2048 {
        (1, 4)
    } else {
        (2, 2)
    }
}

fn host_name(spec: &'static PfSpec, targs: &[i64]) -> String {
    spec.host_name(targs)
}

impl Prefill {
    /// Compiles every prefill kernel for KV capacity `cap` and format `kv`, chunks of up to `rows` rows, the routed
    /// experts' part codecs `codecs` (store::codecs_of; one library).
    pub fn new(gpu: &Gpu, cap: usize, rows: usize, kv: KvCache, codecs: &[crate::codec::Codec]) -> Result<Self> {
        let kq = kv.kq() as i64;
        let gemm = GemmCfg::pick(H, H);
        let mut insts: Vec<PfInstance> = Q8_SHAPES.iter().map(|&(k, n)| gemm.instance(k, n)).collect();
        insts.extend(F16_SHAPES.iter().map(|&(k, n)| gemm.instance_f16(k, n)));
        insts.extend(
            F16_SHAPES.iter().filter(|&&(k, n)| mm_fits(k, n)).map(|&(k, n)| PF_MM.instance(&[k as i64, n as i64])),
        );
        for &(k, n) in F16_SHAPES.iter().chain(THIN_SHAPES.iter()) {
            for (sn, ks) in [(1, 4), (2, 2)] {
                insts.push(PF_THIN_GEMM.instance(&[k as i64, n as i64, sn, ks]));
            }
        }
        let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
        insts.push(PF_GDN_PREP.instance(&[nk, nv, dk, dv]));
        insts.push(PF_GDN_CHUNK.instance(&[dk, dv, nk, nv, 16]));
        insts.push(PF_GDN_PRE.instance(&[dk, nk, nv]));
        insts.push(PF_GDN_SCAN.instance(&[dk, dv, nk, nv]));
        insts.push(PF_GDN_OUT.instance(&[nk, nv, dk, dv]));
        insts.extend(Self::cap_instances(cap, kv));
        insts.push(PF_IDX_Q.instance(&[ID as i64, RD as i64, IH as i64]));
        insts.push(PF_IDX_GROUP_KEYS.instance(&[RD as i64, LPG()]));
        insts.push(PF_LC_SCORE_NAX.instance(&[LPG()]));
        insts.push(PF_LC_SELECT_LIST.instance(&[KG as i64, 16, MAXG as i64, 1]));
        insts.push(PF_LC_GATHER_ATTN.instance(&Self::gather_targs(kq)));
        insts.push(PF_KEY_COPY.instance(&[LPG()]));
        insts.push(PF_SCORES.instance(&[]));
        insts.push(PF_LIMITS.instance(&[KG as i64]));
        insts.push(PF_BLOCK_GROUPS.instance(&[UNION as i64]));
        insts.push(PF_QUERY_ROWS.instance(&[NH as i64, NKV as i64, HD as i64]));
        // glue
        let (h, ns) = (H as i64, NS as i64);
        insts.push(PF_HYPER_ACT.instance(&[HL as i64, ns]));
        insts.push(PF_HYPER_MIX.instance(&[h, ns, 1]));
        insts.push(PF_HYPER_MIX.instance(&[h, ns, 0]));
        insts.push(PF_INJECT.instance(&[h, ns]));
        insts.push(PF_PLE_GATE.instance(&[h, ns]));
        insts.push(PF_PLE_CONV.instance(&[HC as i64]));
        insts.push(PF_ROUTER.instance(&[E as i64, TOPK as i64]));
        insts.push(PF_MOE_TILES.instance(&[TOPK as i64, max_tiles(rows) as i64, TILE_ROWS as i64]));
        let fmts: Vec<i64> = codecs.iter().map(|&c| crate::store::codec_index(c) as i64).collect();
        let int8 = int8::Int8::new(codecs);
        insts.extend(int8.instances());
        for &f in &fmts {
            insts.push(PF_GROUPED_NAX2.instance(&Self::nax2_targs(H, 2 * I, TILE_ROWS, f)));
            insts.push(PF_GROUPED_NAX2.instance(&Self::nax2_targs(I, H, TILE_ROWS, f)));
        }
        if col_min() > 1 {
            insts.push(PF_COL_A.instance(&[col_min() as i64, col_fast() as i64]));
            insts.push(PF_COL_B.instance(&[col_min() as i64, col_fast() as i64]));
        }
        insts.push(PF_MOE_HAD.instance(&[]));
        insts.push(PF_MOE_ACT.instance(&[I as i64]));
        insts.push(PF_SWIGLU.instance(&[I as i64]));
        insts.push(PF_SWIGLU.instance(&[SI as i64]));
        insts.push(PF_MOE_COMBINE.instance(&[h, ns, TOPK as i64, 0]));
        insts.push(PF_MOE_COMBINE.instance(&[h, ns, TOPK as i64, 1]));
        insts.push(PF_ROW_COPY.instance(&[h]));
        insts.push(PF_INJECT_RMS.instance(&[h, ns]));
        insts.push(PF_MOE_COMBINE_RMS.instance(&[h, ns, TOPK as i64, 0]));
        insts.push(PF_MOE_COMBINE_RMS.instance(&[h, ns, TOPK as i64, 1]));
        insts.push(PF_RMS.instance(&[h, h, h, ns]));
        for n in Self::gemv_classes(rows) {
            insts.push(PF_GEMV.instance(&Self::gemv_targs(n, H)));
        }
        let mut seen = std::collections::HashSet::new();
        insts.retain(|i| seen.insert(i.host_name.clone()));
        let names: Vec<String> = insts.iter().map(|i| i.host_name.clone()).collect();
        let pipes = build_for(gpu, &insts, codecs)?;
        Ok(Prefill {
            cap,
            kv,
            rows,
            pipes: names.into_iter().zip(pipes).collect(),
            gemm,
            fmts,
            int8,
            c8: None,
            c8_route: C8Route::Deq,
            large: true,
        })
    }

    /// The kernels compiled for a KV capacity (`CAP` template argument): attention prep and causal attention.
    fn cap_instances(cap: usize, kv: KvCache) -> [PfInstance; 5] {
        let (c, kq) = (cap as i64, kv.kq() as i64);
        let [bq, bk, wm, wn] = ATT_TILE;
        [
            PF_ATTN_PREP.instance(&[NH as i64, NKV as i64, HD as i64, RD as i64, c, ID as i64, IH as i64, kq, LPG()]),
            PF_ATTN.instance(&[NH as i64, NKV as i64, HD as i64, c, bq, bk, wm, wn, 1, 0, kq, LPG()]),
            PF_KV_COPY.instance(&[NKV as i64, HD as i64, c, DENSE as i64, kq, LPG()]),
            PF_ATTN_TILE.instance(&[NH as i64, NKV as i64, HD as i64, DENSE as i64]),
            PF_ATTN_GROUPS.instance(&[NH as i64, NKV as i64, HD as i64, c, UNION as i64, kq, LPG()]),
        ]
    }

    /// Switches to KV capacity `cap` (live context resizing, engine/resize.rs): compiles the capacity's kernels (kept
    /// with the earlier capacities' ones). The chunk buffers' score matrix is resized by the caller.
    pub fn set_capacity(&mut self, gpu: &Gpu, cap: usize) -> Result<()> {
        let insts: Vec<PfInstance> =
            Self::cap_instances(cap, self.kv).into_iter().filter(|i| !self.pipes.contains_key(&i.host_name)).collect();
        if !insts.is_empty() {
            let pipes = build(gpu, &insts)?;
            self.pipes.extend(insts.into_iter().map(|i| i.host_name).zip(pipes));
        }
        self.cap = cap;
        Ok(())
    }

    /// N template values of the shared-gate gemv: one per MLX tile class reachable with <= `rows` rows (N <= 128:
    /// split K (BN 8); larger N: BN 1)
    fn gemv_classes(rows: usize) -> Vec<usize> {
        vec![128, rows.max(129)]
    }
    fn gemv_targs(n: usize, k: usize) -> Vec<i64> {
        let c = gemv_cfg(n, k);
        vec![k as i64, n as i64, c[0] as i64, c[1] as i64, c[2] as i64, c[3] as i64, c[4] as i64, c[5] as i64, 0, 0]
    }

    /// kLcPfGatherAttn template arguments: KG, NSG, KQ, KVS = 1 (K and V of a tile staged one after the other in one
    /// buffer), QR = 1 (query fragments in registers, the staging reuses the query's threadgroup memory): 21.1 KB ->
    /// 8.4 KB of threadgroup memory, more threadgroups per core; measured -10..-15 % (KVS) and a further ~-7 % (QR)
    /// kernel time, same bits.
    pub fn gather_targs(kq: i64) -> [i64; 6] {
        [KG as i64, crate::longctx::GATHER_NSG as i64, kq, 1, 1, LPG()]
    }

    /// kGroupedNax2 template arguments (BM = tile rows, BN 128, XK 64, NSW 8, NSTK 1); XIND: X rows through c.tok
    fn nax2_targs(c: usize, r: usize, bm: usize, fmt: i64) -> Vec<i64> {
        vec![c as i64, r as i64, bm as i64, 128, 64, 8, 1, (c == H) as i64, col_min() as i64, fmt]
    }

    /// Routed-expert grouped GEMM y [rows, r] = x [rows, c] W_e^T over the tile list (kGroupedNax2), with the gate_up
    /// (`gate`) or down projection of the layer's bank.
    #[allow(clippy::too_many_arguments)]
    fn grouped(
        &self,
        enc: &dyn Enc,
        c: usize,
        r: usize,
        x: Arg,
        b: &BankArgs,
        gate: bool,
        tiles: Arg,
        xi: Arg,
        s: usize,
        y: Arg,
    ) -> Result<()> {
        let (m, v, sc) = if gate { (b.emap, b.gv, b.gs) } else { (b.dmap, b.dv, b.ds) };
        let args = [x, a(m), a(v), a(sc), tiles, xi, y];
        let (ts, nt) = self.tile_cfg(s);
        // the codecs' tiles side by side: an instance's threadgroups return at once on another codec's tile
        let codecs = b.codecs[!gate as usize];
        for &f in self.fmts.iter().filter(|&&f| codecs >> f & 1 == 1) {
            let grid = [(r / 128) * 256, nt, 1];
            if self.grouped_int8(enc, gate, f, s, &args, grid)? {
                continue;
            }
            enc.dispatch(self.pipe(&PF_GROUPED_NAX2, &Self::nax2_targs(c, r, ts, f)), &args, grid, [256, 1, 1])?;
        }
        if col_min() > 1 {
            // the experts with fewer than col_min() rows: column tiles on the ALU beside the NAX tiles
            if gate {
                enc.dispatch(
                    self.pipe(&PF_COL_A, &[col_min() as i64, col_fast() as i64]),
                    &args,
                    [64 * 256, nt, 1],
                    [256, 1, 1],
                )?;
            } else {
                enc.dispatch(
                    self.pipe(&PF_COL_B, &[col_min() as i64, col_fast() as i64]),
                    &args,
                    [32 * 256, nt, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(())
    }

    /// (tile rows, worst-case tile count of a chunk of `s` rows = grid) of the routed experts (kPfMoeTiles clears the
    /// tile list up to the buffer's worst case, `max_tiles(rows)`)
    fn tile_cfg(&self, s: usize) -> (usize, usize) {
        (TILE_ROWS, max_tiles(s))
    }

    fn pipe(&self, spec: &'static PfSpec, targs: &[i64]) -> &Pipeline {
        let n = host_name(spec, targs);
        self.pipes.get(&n).unwrap_or_else(|| panic!("prefill pipeline {n} not built"))
    }

    /// Compiles the trellis projections' kernels (dequantization of each shape, fp16 GEMMs) and allocates their fp16
    /// scratch (the largest projection). Idempotent.
    pub fn enable_c8(&mut self, gpu: &Gpu, dense: &[[usize; 4]]) -> Result<()> {
        if self.c8.is_some() {
            return Ok(());
        }
        let mut insts = Vec::new();
        for &(k, n) in &Q8_SHAPES {
            // the fused pairs (qkv + z, shared gate + up) split at their first tensor's rows
            for n0 in [n, if n == QZ { CD } else { n }, if n == 2 * SI { SI } else { n }] {
                for bits in 4..=8 {
                    insts.push(PF_C8_DEQ.instance(&[k as i64, n as i64, n0 as i64, bits]));
                }
            }
            insts.push(self.gemm.instance_f16(k, n));
            if mm_fits(k, n) {
                insts.push(PF_MM.instance(&[k as i64, n as i64]));
            }
            for n0 in [n, if n == QZ { CD } else { n }, if n == 2 * SI { SI } else { n }] {
                if c8_nax_fits(k, n, n0) {
                    // a pair rotates once (shared signs, x' row stride K) or per tensor (stride 2 K)
                    for nt in 1..=1 + (n0 < n) as usize {
                        insts.push(PF_C8_ROT.instance(&[k as i64, nt as i64]));
                        for part in [n0, n - n0].into_iter().filter(|&p| p > 0) {
                            insts.push(PF_C8_NAX.instance(&c8_nax_targs(k, part, n, nt * k)));
                        }
                    }
                }
            }
            for (sn, ks) in [(1, 4), (2, 2)] {
                insts.push(PF_THIN_GEMM.instance(&[k as i64, n as i64, sn, ks]));
            }
        }
        // the model's own projections (K, N, the first tensor's rows, CK: other rates, pairs of two rates)
        insts.extend(dense.iter().map(|d| PF_C8_DEQ.instance(&d.map(|x| x as i64))));
        insts.push(PF_MM_DOWN.instance(&[HC as i64, HL as i64]));
        insts.extend([0, 1].map(|inj| PF_MM_MIX.instance(&[HL as i64, inj])));
        let mut seen = std::collections::HashSet::new();
        insts.retain(|i| !self.pipes.contains_key(&i.host_name) && seen.insert(i.host_name.clone()));
        let pipes = build(gpu, &insts)?;
        self.pipes.extend(insts.into_iter().map(|i| i.host_name).zip(pipes));
        // the fp16 copy of the largest projection (x' of a chunk runs natively only when it fits too)
        let max = Q8_SHAPES.iter().map(|&(k, n)| k * n * 2).max().unwrap();
        self.c8 = Some(gpu.buffer(max)?);
        self.c8_route = C8Route::from_env();
        Ok(())
    }

    /// Whether a chunk of `s` rows uses the large chunks' kernels.
    fn is_large(&self, s: usize) -> bool {
        self.large && s >= LARGE && s.next_multiple_of(64) <= self.rows
    }

    /// y = x W^T of a trellis projection (route [`C8Route`]): natively x' of the rows (kPfC8Rot into the scratch)
    /// and kC8Nax per tensor, or its fp16 copy (kC8Deq into the scratch) and the fp16 GEMM of [`Self::linear_f16`]'s
    /// choice; between barriers (the scratch is free once the barrier before it passed). `prm_m`: the row count (one
    /// i32) for the GEMM.
    fn linear_c8(&self, enc: &dyn Enc, s: usize, prm_m: Arg, x: Arg, w: QW, y: Arg) -> Result<()> {
        let scratch = self.c8.as_ref().expect("Prefill::enable_c8");
        let n0 = w.c8.unwrap();
        enc.barrier();
        // rotations of the chunk's rows: 1 for one tensor or a pair with shared signs, else 2
        let nt = if n0 < w.n && !w.one_x { 2 } else { 1 };
        let native = w.bits == 8
            && c8_nax_fits(w.k, w.n, n0)
            && s * nt * w.k * 2 <= scratch.len()
            && match self.c8_route {
                C8Route::Deq => false,
                C8Route::Nax => true,
                C8Route::Auto => s * nt < w.n && !(self.is_large(s) && s >= DEQ_ROWS),
            };
        if native {
            // x' of the rows (once, or per tensor of a pair) into the scratch, then one NAX GEMM per tensor
            let xr = Arg::from(scratch);
            let p = self.pipe(&PF_C8_ROT, &[w.k as i64, nt as i64]);
            enc.dispatch(p, &[x, w.w[2], prm_m, xr], [nt * 256, s, 1], [256, 1, 1])?;
            enc.barrier();
            let mut r0 = 0;
            for (t, part) in [n0, w.n - n0].into_iter().filter(|&p| p > 0).enumerate() {
                let p = self.pipe(&PF_C8_NAX, &c8_nax_targs(w.k, part, w.n, nt * w.k));
                // rows4 words of rows r0.. (r0 % 4 == 0): r0 K bytes on; scales r0 4 bytes on
                let wa = Arg { buf: w.w[0].buf, offset: w.w[0].offset + r0 * w.k };
                let sa = Arg { buf: w.w[1].buf, offset: w.w[1].offset + r0 * 4 };
                let xa = Arg { buf: scratch, offset: (t % nt) * w.k * 2 };
                let ya = Arg { buf: y.buf, offset: y.offset + r0 * 2 };
                let [bm, bn, nsg] = C8_NAX;
                let tg = 32 * nsg;
                enc.dispatch(p, &[xa, wa, sa, prm_m, ya], [(part / bn) * tg, s.div_ceil(bm), 1], [tg, 1, 1])?;
                r0 += part;
            }
            return Ok(());
        }
        let p = self.pipe(&PF_C8_DEQ, &[w.k as i64, w.n as i64, n0 as i64, w.bits as i64]);
        enc.dispatch(p, &[w.w[0], w.w[1], w.w[2], Arg::from(scratch)], [w.n * 256, 1, 1], [256, 1, 1])?;
        enc.barrier();
        let ws = Arg::from(scratch);
        if w.n <= 64 || s <= 64 {
            let (sn, ks) = thin_split(s);
            let p = self.pipe(&PF_THIN_GEMM, &[w.k as i64, w.n as i64, sn as i64, ks as i64]);
            let tiles = s.div_ceil(32) * w.n.div_ceil(32 * sn);
            let t = 32 * sn * ks;
            return enc.dispatch(p, &[x, ws, prm_m, y], [tiles * t, 1, 1], [t, 1, 1]);
        }
        if self.is_large(s) && mm_fits(w.k, w.n) {
            return enc.dispatch(
                self.pipe(&PF_MM, &[w.k as i64, w.n as i64]),
                &[x, ws, y],
                [w.n, s.div_ceil(64), 1],
                [128, 1, 1],
            );
        }
        let p = self.pipe(&PF_F16_GEMM, &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64]);
        f16_gemm(enc, p, self.gemm, s, w.n, x, ws, prm_m, y)
    }

    /// y[m, n] = x[m, k] W^T (INT8 g128 or trellis) with the row count read from `prm` (one i32), for the shapes of
    /// Q8_SHAPES.
    pub fn linear_q8_rows(&self, enc: &dyn Enc, m: usize, prm_m: Arg, x: Arg, w: QW, y: Arg) -> Result<()> {
        if w.c8.is_some() {
            return self.linear_c8(enc, m, prm_m, x, w, y);
        }
        let p = self.pipe(&PF_Q8_GEMM, &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64]);
        q8_gemm(enc, p, self.gemm, m, w.n, x, w.w, prm_m, y)
    }

    /// y[s, n] = x[s, k] W^T (INT8 g128).
    pub fn linear_q8(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, x: Arg, w: QW, y: Arg) -> Result<()> {
        if w.c8.is_some() {
            return self.linear_c8(enc, s, prm(c, slot::S), x, w, y);
        }
        assert!(Q8_SHAPES.contains(&(w.k, w.n)), "no q8 GEMM for {}x{}", w.k, w.n);
        let p = self.pipe(&PF_Q8_GEMM, &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64]);
        q8_gemm(enc, p, self.gemm, s, w.n, x, w.w, prm(c, slot::S), y)
    }

    /// y[s, n] = x[s, k] W^T (fp16 W), with MLX's kernel choice: thin for N <= 64 or M <= 64, else the regular GEMM.
    pub fn linear_f16(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, x: Arg, w: FW, y: Arg) -> Result<()> {
        if w.n <= 64 || s <= 64 {
            return self.linear_f16_thin(enc, s, prm(c, slot::S), x, w, y);
        }
        assert!(F16_SHAPES.contains(&(w.k, w.n)), "no fp16 GEMM for {}x{}", w.k, w.n);
        if self.is_large(s) && mm_fits(w.k, w.n) {
            return enc.dispatch(
                self.pipe(&PF_MM, &[w.k as i64, w.n as i64]),
                &[x, w.w, y],
                [w.n, s.div_ceil(64), 1],
                [128, 1, 1],
            );
        }
        let p = self.pipe(&PF_F16_GEMM, &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64]);
        f16_gemm(enc, p, self.gemm, s, w.n, x, w.w, prm(c, slot::S), y)
    }

    /// y[m, n] = x[m, k] W^T (fp16 W) through the thin NAX kernel, the row count read from `prm_m` (one i32).
    pub fn linear_f16_thin(&self, enc: &dyn Enc, m: usize, prm_m: Arg, x: Arg, w: FW, y: Arg) -> Result<()> {
        let (sn, ks) = thin_split(m);
        let p = self.pipe(&PF_THIN_GEMM, &[w.k as i64, w.n as i64, sn as i64, ks as i64]);
        let tiles = m.div_ceil(32) * w.n.div_ceil(32 * sn);
        let t = 32 * sn * ks;
        enc.dispatch(p, &[x, w.w, prm_m, y], [tiles * t, 1, 1], [t, 1, 1])
    }

    /// a[m, i] = silu(gu[m, i]) * gu[m, I + i] for rows 0..m (I = `i`: the shared expert's or an FP16 expert's).
    pub fn swiglu_rows(&self, enc: &dyn Enc, m: usize, i: usize, gu: Arg, a: Arg) -> Result<()> {
        enc.dispatch(self.pipe(&PF_SWIGLU, &[i as i64]), &[gu, a], [i, m, 1], [256, 1, 1])
    }

    /// The hyper-connection's up-projection input of rows 0..m: a = silu(dn / NS) (kPfHyperAct).
    pub fn hyper_act_rows(&self, enc: &dyn Enc, m: usize, dn: Arg, a: Arg) -> Result<()> {
        enc.dispatch(self.pipe(&PF_HYPER_ACT, &[HL as i64, NS as i64]), &[dn, a], [HL, m, 1], [HL, 1, 1])
    }

    /// The hyper-connection's mix of rows 0..m (kPfHyperMix): mixed from up and hn; `bi_inj`: (bi, inj) with an
    /// inject weight.
    pub fn hyper_mix_rows(
        &self,
        enc: &dyn Enc,
        m: usize,
        up: Arg,
        hn: Arg,
        mixed: Arg,
        bi_inj: Option<(Arg, Arg)>,
    ) -> Result<()> {
        let p = self.pipe(&PF_HYPER_MIX, &[H as i64, NS as i64, bi_inj.is_some() as i64]);
        let (bi, inj) = bi_inj.unwrap_or((up, up));
        enc.dispatch(p, &[up, hn, bi, mixed, inj], [H, m, 1], [256, 1, 1])
    }

    /// hx += y * inj for rows 0..m (kPfInject).
    pub fn inject_rows(&self, enc: &dyn Enc, m: usize, y: Arg, inj: Arg, hx: Arg) -> Result<()> {
        enc.dispatch(self.pipe(&PF_INJECT, &[H as i64, NS as i64]), &[y, inj, hx], [H, m, 1], [256, 1, 1])
    }

    /// y[r] = mat[r, :H] . vec for rows r < s (MLX gemv with the activations as the matrix: `mx::matmul(x, W^T)`, W
    /// [1, H]).
    pub fn gemv_rows(&self, enc: &dyn Enc, s: usize, mat: Arg, vec: Arg, y: Arg) -> Result<()> {
        let n = if s <= 128 { 128 } else { self.rows.max(129) };
        let c = gemv_cfg(n, H);
        assert_eq!(c[1..], gemv_cfg(s.max(4), H)[1..], "gemv tile class");
        let block_m = c[0] * c[2] * c[4];
        let ntg = s.div_ceil(block_m);
        let p = self.pipe(&PF_GEMV, &Self::gemv_targs(n, H));
        enc.dispatch(p, &[mat, vec, vec, vec, y], [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
    }

    /// Model::rms over `rows` rows of H values (weights indexed by row % NS: a [rows / NS, NS H] tensor with group H).
    fn rms(&self, enc: &dyn Enc, rows: usize, x: Arg, w: Arg, y: Arg) -> Result<()> {
        let p = self.pipe(&PF_RMS, &[H as i64, H as i64, H as i64, NS as i64]);
        enc.dispatch(p, &[x, w, y], [512 * rows, 1, 1], [512, 1, 1])
    }

    /// Hyper-connection of rows 0..s (reference `Model::hyper`): c.hx -> `out` [s, H] (mixed); with an inject
    /// weight also c.inj [s, NS]. Ends with a barrier.
    pub fn hyper(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, h: &HyperArgs, out: Arg) -> Result<()> {
        self.hyper_from(enc, c, s, h, out, false)
    }

    /// [`Self::hyper`]; `normed`: c.hn already holds rms(c.hx) with this hyper's norm (fused into the kernel that last
    /// wrote c.hx: kPfInjectRms / kPfMoeCombineRms).
    fn hyper_from(
        &self,
        enc: &dyn Enc,
        c: &ChunkBuffers,
        s: usize,
        h: &HyperArgs,
        out: Arg,
        normed: bool,
    ) -> Result<()> {
        if !normed {
            self.rms(enc, s * NS, a(&c.hx), h.norm, a(&c.hn))?;
            enc.barrier();
        }
        if let (Some(scratch), Some(dn), Some(un), true) = (&self.c8, h.down.c8, h.up.c8, self.is_large(s)) {
            // both projections with the steps after them in one pass each
            let deq = |w: QW, n0: usize| {
                let p = self.pipe(&PF_C8_DEQ, &[w.k as i64, w.n as i64, n0 as i64, w.bits as i64]);
                enc.dispatch(p, &[w.w[0], w.w[1], w.w[2], a(scratch)], [w.n * 256, 1, 1], [256, 1, 1])
            };
            enc.barrier();
            deq(h.down, dn)?;
            if let Some(inj) = h.inject {
                self.linear_f16(enc, c, s, a(&c.hn), inj, a(&c.bi))?;
            }
            enc.barrier();
            let p = self.pipe(&PF_MM_DOWN, &[HC as i64, HL as i64]);
            enc.dispatch(p, &[a(&c.hn), a(scratch), a(&c.wa)], [HL, s.div_ceil(64), 1], [128, 1, 1])?;
            enc.barrier();
            deq(h.up, un)?;
            enc.barrier();
            let p = self.pipe(&PF_MM_MIX, &[HL as i64, h.inject.is_some() as i64]);
            let args = [a(&c.wa), a(scratch), a(&c.hn), a(&c.bi), out, a(&c.inj)];
            enc.dispatch(p, &args, [H, s.div_ceil(32), 1], [128, 1, 1])?;
            enc.barrier();
            return Ok(());
        }
        self.linear_q8(enc, c, s, a(&c.hn), h.down, a(&c.dn))?;
        if let Some(inj) = h.inject {
            self.linear_f16(enc, c, s, a(&c.hn), inj, a(&c.bi))?;
        }
        enc.barrier();
        self.hyper_act_rows(enc, s, a(&c.dn), a(&c.wa))?;
        enc.barrier();
        self.linear_q8(enc, c, s, a(&c.wa), h.up, a(&c.up))?;
        enc.barrier();
        let bi_inj = h.inject.map(|_| (a(&c.bi), a(&c.inj)));
        self.hyper_mix_rows(enc, s, a(&c.up), a(&c.hn), out, bi_inj)?;
        enc.barrier();
        Ok(())
    }

    /// hx += y * inj (rows 0..s). Ends with a barrier.
    /// hx += y * inj and c.hn = rms(hx) with `norm` (the next hyper-connection's weight) in one pass. Ends with a barrier.
    fn inject_rms(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, norm: Arg) -> Result<()> {
        let p = self.pipe(&PF_INJECT_RMS, &[H as i64, NS as i64]);
        enc.dispatch(p, &[a(&c.y), a(&c.inj), norm, a(&c.hx), a(&c.hn)], [512 * s * NS, 1, 1], [512, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    pub fn inject(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize) -> Result<()> {
        self.inject_rows(enc, s, a(&c.y), a(&c.inj), a(&c.hx))?;
        enc.barrier();
        Ok(())
    }

    /// PLE (reference `Model::ple`): hx += gv + silu(conv(rms(gv))) from the n-gram embeddings in c.emb. Ends with a barrier.
    pub fn ple(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, p: &PleArgs) -> Result<()> {
        self.linear_f16(enc, c, s, a(&c.emb), p.key, a(&c.knr))?;
        self.linear_f16(enc, c, s, a(&c.emb), p.val, a(&c.val))?;
        self.rms(enc, s * NS, a(&c.hx), p.norm_query, a(&c.qn))?;
        enc.barrier();
        self.rms(enc, s * NS, a(&c.knr), p.norm_key, a(&c.kn))?;
        enc.barrier();
        let fp7 = Arg { buf: &c.fprm, offset: 7 * 4 };
        let pg = self.pipe(&PF_PLE_GATE, &[H as i64, NS as i64]);
        enc.dispatch(pg, &[a(&c.kn), a(&c.qn), a(&c.val), fp7, a(&c.gv)], [NS * 512, s, 1], [512, 1, 1])?;
        enc.barrier();
        self.rms(enc, s * NS, a(&c.gv), p.norm_conv, a(&c.gvn))?;
        enc.barrier();
        let pc = self.pipe(&PF_PLE_CONV, &[HC as i64]);
        let args = [a(p.st_in), a(&c.gvn), a(&c.gv), p.conv_w, prm(c, slot::S), a(&c.hx), a(p.st_out)];
        enc.dispatch(pc, &args, [HC, s, 1], [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    /// MoE of rows 0..s (reference `Model::moe` + `routed_prefill_banks`): c.m -> hx += inject(z) with the mlp hyper's
    /// c.inj. Ends with a barrier.
    pub fn moe(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, m: &MoeArgs) -> Result<()> {
        self.moe_fused(enc, c, s, 0, m, None)
    }

    /// [`Self::moe`]; with `next_norm` the combine also writes c.hn = rms(hx) with that weight (the next
    /// hyper-connection's norm, kPfMoeCombineRms).
    fn moe_fused(
        &self,
        enc: &dyn Enc,
        c: &ChunkBuffers,
        s: usize,
        layer: usize,
        m: &MoeArgs,
        next_norm: Option<Arg>,
    ) -> Result<()> {
        let ix = Arg { buf: &c.idx, offset: layer * c.idx_stride };
        let b = &m.bank;
        self.linear_f16(enc, c, s, a(&c.m), m.router, a(&c.rl))?;
        self.linear_q8(enc, c, s, a(&c.m), m.sgu, a(&c.sgu))?;
        self.gemv_rows(enc, s, a(&c.m), m.sgate, a(&c.sg))?;
        // H(x * sin) of every token row (read per tile through c.tok by the gate_up GEMM)
        enc.dispatch(
            self.pipe(&PF_MOE_HAD, &[]),
            &[a(&c.m), a(b.sin), prm(c, slot::S), a(&c.xs)],
            [128, s.div_ceil(4), 1],
            [128, 1, 1],
        )?;
        if let Some((gu, _)) = m.special {
            self.linear_f16(enc, c, s, a(&c.m), gu, a(&c.spgu))?;
        }
        enc.barrier();
        enc.dispatch(
            self.pipe(&PF_ROUTER, &[E as i64, TOPK as i64]),
            &[a(&c.rl), ix, a(&c.w)],
            [64, s, 1],
            [64, 1, 1],
        )?;
        self.swiglu_rows(enc, s, SI, a(&c.sgu), a(&c.sa))?;
        if m.special.is_some() {
            self.swiglu_rows(enc, s, I, a(&c.spgu), a(&c.spa))?;
        }
        enc.barrier();
        let (ts, _) = self.tile_cfg(s);
        let pt = self.pipe(&PF_MOE_TILES, &[TOPK as i64, max_tiles(self.rows) as i64, ts as i64]);
        let args = [ix, a(b.emap), prm(c, slot::S), a(&c.tiles), a(&c.tok), a(&c.pw), a(&c.src), a(&c.cnt)];
        enc.dispatch(pt, &args, [1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        self.int8_rows(enc, true, a(&c.xs), s)?;
        let nr = s * TOPK;
        self.grouped(enc, H, 2 * I, a(&c.xs), b, true, a(&c.tiles), a(&c.tok), s, a(&c.gu))?;
        // shared expert (and FP16 expert) down projection alongside the gate_up GEMM (fills its tail; measured
        // -2.7 ms per 2048-row chunk vs alongside kPfMoeTiles, -9 ms vs alongside kPfMoeAct)
        self.linear_q8(enc, c, s, a(&c.sa), m.sdown, a(&c.sh))?;
        if let Some((_, dn)) = m.special {
            self.linear_f16(enc, c, s, a(&c.spa), dn, a(&c.spy))?;
        }
        enc.barrier();
        enc.dispatch(
            self.pipe(&PF_MOE_ACT, &[I as i64]),
            &[a(&c.gu), a(b.sdn), a(&c.cnt), a(&c.hh)],
            [128, nr.div_ceil(4), 1],
            [128, 1, 1],
        )?;
        enc.barrier();
        self.int8_rows(enc, false, a(&c.hh), s)?;
        self.grouped(enc, I, H, a(&c.hh), b, false, a(&c.tiles), a(&c.tok), s, a(&c.ye))?;
        enc.barrier();
        let sp = m.special.is_some() as i64;
        if let Some(nw) = next_norm {
            let pc = self.pipe(&PF_MOE_COMBINE_RMS, &[H as i64, NS as i64, TOPK as i64, sp]);
            let args = [
                a(&c.ye),
                a(&c.src),
                a(&c.w),
                a(&c.spy),
                ix,
                m.spe,
                a(&c.sg),
                a(&c.sh),
                a(&c.inj),
                nw,
                a(&c.hx),
                a(&c.hn),
            ];
            enc.dispatch(pc, &args, [512, s, 1], [512, 1, 1])?;
        } else {
            let pc = self.pipe(&PF_MOE_COMBINE, &[H as i64, NS as i64, TOPK as i64, sp]);
            let args = [a(&c.ye), a(&c.src), a(&c.w), a(&c.spy), ix, m.spe, a(&c.sg), a(&c.sh), a(&c.inj), a(&c.hx)];
            enc.dispatch(pc, &args, [H, s, 1], [256, 1, 1])?;
        }
        enc.barrier();
        Ok(())
    }

    /// The delta rule of rows 0..s: c.q, c.k, c.v, c.g, c.beta -> c.yd, `state` updated. Large chunks go in steps of 32
    /// rows (whole steps are read), small ones in one kernel.
    pub fn delta_rule(&self, enc: &dyn Enc, s: usize, state: &Buffer, c: &ChunkBuffers) -> Result<()> {
        let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
        if !self.is_large(s) {
            enc.dispatch(
                self.pipe(&PF_GDN_CHUNK, &[dk, dv, nk, nv, 16]),
                &[a(&c.q), a(&c.k), a(&c.v), a(&c.g), a(&c.beta), a(state), prm(c, slot::S), a(&c.yd), a(state)],
                [32, DV / 16, NV],
                [32, 4, 1],
            )?;
        } else {
            enc.dispatch(
                self.pipe(&PF_GDN_PRE, &[dk, nk, nv]),
                &[a(&c.q), a(&c.k), a(&c.g), a(&c.beta), prm(c, slot::S), a(&c.gpre)],
                [32, s.div_ceil(32), NV],
                [32, 1, 1],
            )?;
            enc.barrier();
            enc.dispatch(
                self.pipe(&PF_GDN_SCAN, &[dk, dv, nk, nv]),
                &[a(&c.q), a(&c.k), a(&c.v), a(&c.gpre), a(state), prm(c, slot::S), a(&c.yd), a(state)],
                [128 * DV / 32, NV, 1],
                [128, 1, 1],
            )?;
        }
        Ok(())
    }

    /// DeltaNet mixer of rows 0..s: c.m -> c.y (state and conv state updated).
    pub fn deltanet(&self, enc: &dyn Enc, l: &LinLayer, s: usize, c: &ChunkBuffers) -> Result<()> {
        let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
        self.linear_q8(enc, c, s, a(&c.m), l.qkvz, a(&c.qkvz))?;
        self.linear_f16(enc, c, s, a(&c.m), l.ba, a(&c.ba))?;
        enc.barrier();
        let fp = |i: usize| Arg { buf: &c.fprm, offset: i * 4 };
        enc.dispatch(
            self.pipe(&PF_GDN_PREP, &[nk, nv, dk, dv]),
            &[
                a(&c.qkvz),
                a(&c.ba),
                a(l.conv_in),
                l.conv_w,
                l.alog,
                l.dtb,
                prm(c, slot::S),
                fp(0),
                a(&c.q),
                a(&c.k),
                a(&c.v),
                a(&c.g),
                a(&c.beta),
                a(l.conv_out),
            ],
            [s * 1024, 1, 1],
            [1024, 1, 1],
        )?;
        enc.barrier();
        self.delta_rule(enc, s, l.state, c)?;
        enc.barrier();
        enc.dispatch(
            self.pipe(&PF_GDN_OUT, &[nk, nv, dk, dv]),
            &[a(&c.yd), a(&c.qkvz), l.nw, prm(c, slot::S), fp(2), a(&c.hout)],
            [32, NV, s],
            [32, 1, 1],
        )?;
        enc.barrier();
        self.linear_q8(enc, c, s, a(&c.hout), l.out, a(&c.y))
    }

    /// Attention of rows 0..s (positions t - s .. t) to the groups that their indexer queries c.iq score best among the
    /// group keys `kg`, and to their own unfinished group: c.qa, the cache (`kc`, `vc`, `pt`), the gate in c.qg -> c.og.
    pub fn sparse_attention(
        &self,
        enc: &dyn Enc,
        [kc, vc, pt]: [Arg; 3],
        kg: Arg,
        s: usize,
        t: usize,
        c: &ChunkBuffers,
    ) -> Result<()> {
        let (nh, nkv, hd, cap, kq) = (NH as i64, NKV as i64, HD as i64, self.cap as i64, self.kv.kq() as i64);
        let (ng, lp) = (t / 4, a(&c.lp));
        let blocks = s.div_ceil(4);
        let (counts, rows) = (blocks * UNION * 4, (blocks * (UNION + 1) * 4).next_multiple_of(256));
        // (whole blocks of 4 rows are read)
        let query = blocks * 4 * NH * HD * 2;
        let room = |b: &&Buffer| self.is_large(s) && rows + query <= b.len() && ng * ID * 2 <= query;
        if let Some(buf) = self.c8.as_ref().filter(room) {
            // the projections' scratch is free until the output projection: the blocks' groups, their number, and the
            // group keys in order, then in their place the query rows by KV head
            let (un, cnt, qr) = (a(buf), Arg { buf, offset: counts }, Arg { buf, offset: rows });
            let (prm, lim) = (prm(c, slot::ATT), a(&c.rsel));
            enc.dispatch(self.pipe(&PF_KEY_COPY, &[LPG()]), &[kg, pt, qr], [ID / 4, ng, 1], [ID / 4, 1, 1])?;
            enc.barrier();
            let grid = [ng.div_ceil(128) * 128, s.div_ceil(16), 1];
            enc.dispatch(self.pipe(&PF_SCORES, &[]), &[a(&c.iq), qr, lp, a(&c.lsc)], grid, [128, 1, 1])?;
            enc.barrier();
            let p = self.pipe(&PF_LIMITS, &[KG as i64]);
            enc.dispatch(p, &[a(&c.lsc), lp, lim], [s * 1024, 1, 1], [1024, 1, 1])?;
            enc.dispatch(
                self.pipe(&PF_QUERY_ROWS, &[nh, nkv, hd]),
                &[a(&c.qa), prm, qr],
                [HD / 4, NH, s],
                [HD / 4, NH, 1],
            )?;
            enc.barrier();
            let p = self.pipe(&PF_BLOCK_GROUPS, &[UNION as i64]);
            enc.dispatch(p, &[a(&c.lsc), lim, lp, un, cnt], [blocks * 1024, 1, 1], [1024, 1, 1])?;
            enc.barrier();
            let p = self.pipe(&PF_ATTN_GROUPS, &[nh, nkv, hd, cap, UNION as i64, kq, LPG()]);
            let args = [qr, kc, vc, a(&c.qg), un, cnt, prm, Arg { buf: &c.fprm, offset: 6 * 4 }, pt, a(&c.og)];
            return enc.dispatch(p, &args, [blocks * 256, NKV, 1], [256, 1, 1]);
        }
        enc.dispatch(
            self.pipe(&PF_LC_SCORE_NAX, &[LPG()]),
            &[a(&c.iq), kg, lp, pt, a(&c.lsc)],
            [ng.div_ceil(128) * 256, s.div_ceil(16), 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let psl = self.pipe(&PF_LC_SELECT_LIST, &[KG as i64, 16, MAXG as i64, 1]);
        enc.dispatch(psl, &[a(&c.lsc), lp, a(&c.words), a(&c.rsel)], [s * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        let nsg = crate::longctx::GATHER_NSG;
        let p = self.pipe(&PF_LC_GATHER_ATTN, &Self::gather_targs(kq));
        let args = [a(&c.qa), kc, vc, a(&c.qg), a(&c.rsel), lp, pt, a(&c.og)];
        enc.dispatch(p, &args, [s * nsg * 32, NKV, 1], [nsg * 32, 1, 1])
    }

    /// Causal attention of rows 0..s (positions t - s .. t) to every earlier position: c.qa, the cache (`kc`, `vc`,
    /// `pt`), the gate in c.qg -> c.og.
    pub fn dense_attention(
        &self,
        enc: &dyn Enc,
        [kc, vc, pt]: [Arg; 3],
        s: usize,
        t: usize,
        c: &ChunkBuffers,
    ) -> Result<()> {
        let (nh, nkv, hd, cap, kq) = (NH as i64, NKV as i64, HD as i64, self.cap as i64, self.kv.kq() as i64);
        let scale = Arg { buf: &c.fprm, offset: 6 * 4 };
        if let Some(kv) = self.c8.as_ref().filter(|b| self.is_large(s) && t <= DENSE && b.len() >= 4 * NKV * DENSE * HD)
        {
            // (the projections' scratch is free until the output projection)
            let p = self.pipe(&PF_KV_COPY, &[nkv, hd, cap, DENSE as i64, kq, LPG()]);
            let grid = [HD / 8, t.next_multiple_of(128), 2 * NKV];
            enc.dispatch(p, &[kc, vc, prm(c, slot::ATT), pt, a(kv)], grid, [HD / 8, 1, 1])?;
            enc.barrier();
            let p = self.pipe(&PF_ATTN_TILE, &[nh, nkv, hd, DENSE as i64]);
            let args = [a(&c.qa), a(kv), a(&c.qg), prm(c, slot::ATT), scale, a(&c.og)];
            return enc.dispatch(p, &args, [s.div_ceil(64) * 256, NH, 1], [256, 1, 1]);
        }
        let [bq, bk, wm, wn] = ATT_TILE;
        let p = self.pipe(&PF_ATTN, &[nh, nkv, hd, cap, bq, bk, wm, wn, 1, 0, kq, LPG()]);
        let args = [a(&c.qa), kc, vc, a(&c.qg), a(&c.mask), prm(c, slot::ATT), scale, pt, a(&c.og)];
        let tg = (wm * wn) as usize * 32;
        enc.dispatch(p, &args, [s.div_ceil(bq as usize) * tg, NH, 1], [tg, 1, 1])
    }

    /// Full-attention mixer of rows 0..s at positions off..off+s: c.m -> c.y (caches appended). `new_groups` = (g0, g1):
    /// indexer group keys completed since the last call (computed every chunk, so the decode steps that follow find
    /// all of them). QSA when (off + s) / 4 > 512: per-row gather attention.
    pub fn attention(
        &self,
        enc: &dyn Enc,
        l: &AttnLayer,
        s: usize,
        off: usize,
        new_groups: (usize, usize),
        c: &ChunkBuffers,
    ) -> Result<()> {
        let fp = |i: usize| Arg { buf: &c.fprm, offset: i * 4 };
        let t = off + s;
        let qsa = t / 4 > KG;
        let (nh, nkv, hd, rd, id, ih) = (NH as i64, NKV as i64, HD as i64, RD as i64, ID as i64, IH as i64);
        let cap = self.cap as i64;
        let kq = self.kv.kq() as i64;
        self.linear_q8(enc, c, s, a(&c.m), l.q, a(&c.qg))?;
        self.linear_f16(enc, c, s, a(&c.m), l.kv, a(&c.kv))?;
        self.linear_f16(enc, c, s, a(&c.m), l.iqk, a(&c.qk))?;
        enc.barrier();
        enc.dispatch(
            self.pipe(&PF_ATTN_PREP, &[nh, nkv, hd, rd, cap, id, ih, kq, LPG()]),
            &[a(&c.qg), a(&c.kv), a(&c.qk), l.qn, l.kn, prm(c, slot::S_OFF), fp(3), l.pt, a(&c.qa), l.kc, l.vc, l.ik],
            [HD / 4 * (NH + NKV), s, 1],
            [HD / 4, 1, 1],
        )?;
        if qsa {
            enc.dispatch(
                self.pipe(&PF_IDX_Q, &[id, rd, ih]),
                &[a(&c.qk), l.iqn, prm(c, slot::S_OFF), fp(3), a(&c.iq)],
                [32, IH, s],
                [32, 1, 1],
            )?;
        }
        enc.barrier(); // raw indexer keys appended
        let (g0, g1) = new_groups;
        if g1 > g0 {
            let pg = self.pipe(&PF_IDX_GROUP_KEYS, &[rd, LPG()]);
            enc.dispatch(
                pg,
                &[l.ik, l.ikn, prm(c, slot::GK), fp(4), l.pt, l.kg],
                [(g1 - g0).div_ceil(8) * 256, 1, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
        }
        if !qsa {
            self.dense_attention(enc, [l.kc, l.vc, l.pt], s, t, c)?;
        } else {
            self.sparse_attention(enc, [l.kc, l.vc, l.pt], l.kg, s, t, c)?;
        }
        enc.barrier();
        self.linear_q8(enc, c, s, a(&c.og), l.o, a(&c.y))
    }

    /// Writes the parameter blocks of a chunk (call while the GPU does not use `c`).
    pub fn set_params(&self, c: &ChunkBuffers, s: usize, off: usize, new_groups: (usize, usize)) {
        let t = off + s;
        let scs = self.cap / 4;
        // SAFETY: the caller guarantees the GPU is not using the chunk buffers
        let p = unsafe { c.prm.as_mut_slice::<i32>() };
        p[slot::S] = s as i32;
        p[slot::S_OFF..slot::S_OFF + 2].copy_from_slice(&[s as i32, off as i32]);
        p[slot::ATT..slot::ATT + 4].copy_from_slice(&[s as i32, t as i32, off as i32, self.cap as i32]);
        p[slot::GK..slot::GK + 2].copy_from_slice(&[new_groups.0 as i32, new_groups.1 as i32]);
        p[slot::ROW] = s as i32 - 1;
        let inv = 1.0 / (DK as f32).sqrt();
        // SAFETY: as above
        let f = unsafe { c.fprm.as_mut_slice::<f32>() };
        f[..8].copy_from_slice(&[
            1e-6 * inv * inv,
            inv,
            EPS,
            THETA.log2(),
            THETA,
            (ID as f32).sqrt(),
            1.0 / (HD as f32).sqrt(),
            (H as f32).sqrt(),
        ]);
        let mut lp = crate::longctx::Params::prefill(s, off, self.cap);
        lp.sstride = scs as i32;
        lp.wstride = 0;
        // SAFETY: as above
        unsafe { lp.write(&c.lp, 0) };
    }

    /// Encodes layer `i` of a chunk: rows 0..s of c.hx (the embeddings, written by the host) at positions off..off + s.
    /// Parameters must have been written by [`Self::set_params`]; [`Self::encode_final`] adds the final mixer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layer(
        &self,
        enc: &dyn Enc,
        host: &dyn PrefillHost,
        i: usize,
        s: usize,
        off: usize,
        new_groups: (usize, usize),
        c: &ChunkBuffers,
    ) -> Result<()> {
        for part in 0..4 {
            self.encode_layer_part(enc, host, i, part, s, off, new_groups, c)?;
        }
        Ok(())
    }

    /// Part of layer `i`: 0 PLE + attn hyper (-> c.m), 1 mixer + inject (c.y, hx), 2 mlp hyper (-> c.m), 3 MoE (hx).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layer_part(
        &self,
        enc: &dyn Enc,
        host: &dyn PrefillHost,
        i: usize,
        part: usize,
        s: usize,
        off: usize,
        new_groups: (usize, usize),
        c: &ChunkBuffers,
    ) -> Result<()> {
        // the rms of each hyper-connection is fused into the kernel that last wrote hx before it: the mixer inject
        // (mlp hyper) and the MoE combine (the next layer's attn hyper, or the final mixer) unless a PLE comes between
        match part {
            0 => {
                if let Some(p) = host.ple(i) {
                    self.ple(enc, c, s, &p)?;
                }
                self.hyper_from(enc, c, s, &host.attn_hyper(i), a(&c.m), Self::attn_normed(host, i))
            }
            1 => {
                match host.mixer(i) {
                    MixerLayer::Lin(l) => self.deltanet(enc, &l, s, c)?,
                    MixerLayer::Attn(l) => self.attention(enc, &l, s, off, new_groups, c)?,
                }
                enc.barrier();
                self.inject_rms(enc, c, s, host.mlp_hyper(i).norm)
            }
            2 => self.hyper_from(enc, c, s, &host.mlp_hyper(i), a(&c.m), true),
            _ => {
                let next = if i + 1 < host.layers() {
                    Self::attn_normed(host, i + 1).then(|| host.attn_hyper(i + 1).norm)
                } else {
                    Some(host.final_mixer().norm)
                };
                self.moe_fused(enc, c, s, i, &host.moe(i), next)
            }
        }
    }

    /// Whether layer i's attn hyper finds c.hn already computed (by the previous layer's MoE combine).
    fn attn_normed(host: &dyn PrefillHost, i: usize) -> bool {
        i > 0 && host.ple(i).is_none()
    }

    /// The final mixer of a chunk into c.m (after [`Self::encode_layer`] of the last layer, whose MoE combine computed
    /// the norm).
    pub fn encode_final(&self, enc: &dyn Enc, host: &dyn PrefillHost, s: usize, c: &ChunkBuffers) -> Result<()> {
        self.hyper_from(enc, c, s, &host.final_mixer(), a(&c.m), host.layers() > 0)
    }

    /// Copies row c.prm[ROW] (the chunk's last row) of c.m into `dst` [H].
    pub fn copy_last_row(&self, enc: &dyn Enc, c: &ChunkBuffers, dst: Arg) -> Result<()> {
        enc.dispatch(self.pipe(&PF_ROW_COPY, &[H as i64]), &[a(&c.m), prm(c, slot::ROW), dst], [H, 1, 1], [256, 1, 1])
    }
}

/// Binding of the i32 parameter slot `i` of the chunk's param block.
fn prm(c: &ChunkBuffers, i: usize) -> Arg<'_> {
    Arg { buf: &c.prm, offset: i * 4 }
}
