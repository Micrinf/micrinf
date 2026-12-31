//! Prefill chunks: the weights and state the host hands over, the chunk buffers, and [`Prefill`] with the pipelines and
//! the encoding of one chunk through the layers (the operations themselves are in ops/).

use std::collections::HashMap;

use crate::device::choose::prefill::*;
use crate::device::gpu::{Arg, Buffer, Gpu, Pipeline, Result};
use crate::qwen4::context::KvCache;
use crate::qwen4::specs::prefill::*;

pub(crate) fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// Qwen4-35B-A3B dimensions used by the prefill kernels: the model's list (common/model.rs) and what is derived from it.
pub mod dims {
    pub use crate::qwen4::specs::decode::{CD, QZ};
    pub use micrinf_engine_common::model::{DK, DV, H, HC, HD, HL, ID, IH, KG, NH, NK, NKV, NS, NV, RATIO, RD};
    use micrinf_engine_common::model::{EXPERTS, INTER, PER_TOKEN};
    /// Routed experts, experts routed per token (the router's top-k; not the lm_head's candidates, `run::TOPK`), expert
    /// intermediate size, shared expert intermediate size.
    pub const E: usize = EXPERTS;
    pub const TOPK: usize = PER_TOKEN;
    pub const I: usize = INTER;
    pub const SI: usize = INTER;
    pub const THETA: f32 = 1e7;
    pub const EPS: f32 = 1e-6;
    /// template value of attention_select_per_query_prefill's MAXG (no longer a limit: the selection handles any group
    /// count)
    pub const MAXG: usize = 32768;
}
use dims::*;

/// A trellis linear in the engine's weight arena (weights/trellis.rs), K inputs, N outputs: (words rows4, f32 row scales, i8
/// signs; `c8`: the rows of the first tensor, a fused pair's second tensor from row c8 on, its signs K further on;
/// `one_x`: the pair shares its signs, one x' serves both).
#[derive(Clone, Copy)]
pub struct QW<'a> {
    pub w: [Arg<'a>; 3],
    pub k: usize,
    pub n: usize,
    pub c8: usize,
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
    /// K, V, indexer keys, group keys at the sequence's first row (context/seq.rs)
    pub kc: Arg<'a>,
    pub vc: Arg<'a>,
    pub ik: Arg<'a>,
    pub kg: Arg<'a>,
    /// the sequence's KV page table (context/seq.rs)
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
    /// what deltanet_scan_prep_prefill_nax leaves for deltanet_scan_prefill_nax: [ceil(rows / 32)][NV][GDN_STEP] f32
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
    /// rotary positions (time, height, width) of the chunk's rows, then of the first tokens of the groups it
    /// completes: [rows][3] int32, then [rows / 4 + 2][3] from byte `rg_offset` (written by the host, vision)
    pub rp: Buffer,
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

/// Routed-expert tile rows of experts_grouped_prefill_nax.
pub const TILE_ROWS: usize = 64;
/// Worst-case number of routed-expert tiles for `rows` rows.
pub fn max_tiles(rows: usize) -> usize {
    (rows * TOPK).div_ceil(TILE_ROWS) + E
}

impl ChunkBuffers {
    /// Byte offset of the groups' rope positions in [`ChunkBuffers::rp`].
    pub fn rg_offset(&self) -> usize {
        self.rows * 3 * 4
    }

    /// Writes the rope positions of a chunk of `s` rows at sequence index `off` and of the groups `new_groups` it
    /// completes (the first token of group g is at 4 g): the 3-D positions of `images` (vision), else the index.
    /// Call while the GPU does not use the chunk's buffers.
    pub fn set_rope(
        &self,
        images: &micrinf_engine_common::vision::ImageSpans,
        s: usize,
        off: usize,
        new_groups: (usize, usize),
    ) {
        // SAFETY: the caller guarantees the GPU is not using the chunk buffers
        let rp = unsafe { self.rp.as_mut_slice::<i32>() };
        let (rows, groups) = rp.split_at_mut(self.rows * 3);
        images.fill(off, 1, s, rows);
        images.fill(new_groups.0 * RATIO, RATIO, new_groups.1.saturating_sub(new_groups.0), groups);
    }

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
            lsc: gpu.buffer_prio(rows * (cap / RATIO) * 4, crate::device::mlock::Prio::State)?,
            rsel: i32s(rows * KG)?,
            words: i32s(16)?,
            prm: gpu.buffer(64 * 4)?,
            fprm: gpu.buffer(16 * 4)?,
            rp: gpu.buffer((rows * 3 + (rows / RATIO + 2) * 3) * 4)?,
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
pub(crate) mod slot {
    pub const S: usize = 0; //            [S]                         (GEMMs, GDN, glue)
    pub const S_OFF: usize = 4; //        [S, off]                    (attn / indexer-q prep)
    pub const ATT: usize = 8; //          [S, T, off, mask stride]
    pub const GK: usize = 12; //          [g0, g1]                    (new group keys)
    pub const ROW: usize = 28; //         [S - 1]                     (last row)
                               // float block: [0] reps, [1] 1/sqrt(dk), [2] eps, [3] log2(theta), [4] theta, [5] sqrt(ID), [6] 1/sqrt(HD), [7] sqrt(H)
}

/// Prefill (S > 1 tokens per step) for the Qwen4 engine: chunked processing of a prompt (2048 rows per chunk by
/// default), every layer as a handful of large GPU dispatches, one command buffer per chunk, no host synchronisation
/// inside a chunk (the routed-expert tiles are built on the GPU).
///
/// Reference: the model as a sequence of MLX ops for S > 1 (`ple`, `hyper`, `deltanet`, `attention` + `indexer`,
/// `moe` with routed experts per bank, `Linear` = `mx::quantized_matmul` / `mx::matmul`). Every kernel reproduces the
/// MLX op it replaces for the shapes of a 2048-row chunk bit for bit unless noted (kernels/*_prefill.metal;
/// checked against MLX during development):
///
/// | kernel | replaces (reference / MLX op) |
/// |---|---|
/// | `dense_matmul_staged_prefill_nax` | fp16 `Linear` with N > 64 and M > 64 (`steel_gemm_fused_nax`; MLX's NAX split-K for router / indexer qk at 64 < M < 1024 is not ported) |
/// | `dense_matmul_thin_prefill_nax` | fp16 `Linear` with N <= 64 or M <= 64 (`gemm_thin_nax`: in_proj_ba, block_inject) |
/// | `kPfGemv` | shared_expert_gate (`mx::matmul` with N = 1 = MLX gemv over the rows) |
/// | `kPfRms` | `Model::rms` (rms_single_row) |
/// | `hyper_act_prefill`, `hyper_mix_prefill` | hyper-connection element-wise ops, `h0 + y * inj` |
/// | `hyper_inject_rms_prefill`, `experts_combine_rms_prefill` | `h0 + y * inj` (mixer) / the MoE combine, each fused with the `Model::rms` of the hyper-connection that follows (same arithmetic as `h0 + y * inj` / `experts_combine_prefill` + `kPfRms`) |
/// | `hyper_ple_gate_prefill`, `hyper_ple_conv_prefill` | `Model::ple` (gate, dilated short conv with the 9-row state) |
/// | `deltanet_prep_prefill`, `deltanet_chunk_prefill_nax` / `deltanet_scan_prep_prefill_nax` + `deltanet_scan_prefill_nax`, `deltanet_out_prefill` | DeltaNet (conv + silu, l2norm, `gated_delta_update` = MLX `gated_delta_fused_nax`, RMSNormGated); large chunks split the delta rule into steps of 32 rows: what needs no state (all steps in parallel), then the walk of the state (other order of the sums) |
/// | `attention_prep_prefill`, `attention_split_dim_prefill_nax` | q/k norm, RoPE, KV append, causal SDPA (`attention_nax_dsplit`) + gate |
/// | `attention_indexer_query_prefill`, `attention_indexer_group_keys_prefill` | indexer queries / pooled group keys |
/// | `attention_indexer_scores_per_query_prefill_nax`, `kLcPfSelectList`, `attention_per_query_gather_prefill` | QSA (T > 2051): scores, per-row top-512, sparse attention (src/specs/prefill.rs; NOT bit-exact: MLX runs a dense masked SDPA and an f32 NAX GEMM for the scores) |
/// | `experts_router_prefill` | softmax + argpartition (stable sort; parallel argmax, ties to the lower index) + renormalisation |
/// | `experts_tiles_prefill` | the host-side pair sort of `routed_prefill_banks` (GPU, worst-case tile list) |
/// | `experts_hadamard_prefill`, `experts_grouped_prefill_nax`, `experts_swiglu_hadamard_prefill`, `experts_combine_prefill` | routed experts: H(x * sin) per token (gathered per tile inside experts_grouped_prefill_nax), gate_up, swiglu + H(. * sdn), down, weighted sum + FP16 expert + shared expert + inject (experts_grouped_prefill_nax applies the row scale after the MMA, so it is not bit-identical to a dequantize-then-matmul reference) |
///
/// Chunks of 256 rows or more replace some of these:
///
/// | kernel | instead of |
/// |---|---|
/// | `dense_matmul_prefill_nax` | `dense_matmul_staged_prefill_nax` (same bits): one matmul2d tile per simdgroup, operands read straight from device memory |
/// | `dense_matmul_down_prefill_nax`, `dense_matmul_mix_prefill_nax` | a hyper-connection's two products with `hyper_act_prefill` / `hyper_mix_prefill` (same bits) |
/// | `attention_kv_copy_prefill` + `attention_tile_prefill_nax` | `attention_split_dim_prefill_nax` (same sums in another order: not bit-exact) |
/// | `attention_key_copy_prefill`, `attention_indexer_scores_prefill_nax`, `attention_select_limits_prefill`, `attention_block_groups_prefill` | `attention_indexer_scores_per_query_prefill_nax`, `kLcPfSelectList`: the same scores and groups, per token only the last group it takes, per 4 tokens the union |
/// | `attention_query_rows_prefill`, `attention_blocked_sparse_prefill_nax` | `attention_per_query_gather_prefill`: 4 tokens at a time over the union of their groups, each token seeing its own (other order of the sums) |
/// | `experts_rows_int8_prefill` + `experts_grouped_prefill_nax` in INT8 | `experts_grouped_prefill_nax` for part codecs of at most 5 bits (ops/experts.rs; rounds to INT8) |
///
/// # One chunk (S rows at positions off .. off + S), per layer
///
/// ```text
/// [PLE, layer 1]           key / value fp16 GEMMs, rms x 3, gate, conv (+ state) -> hx += ple
/// attn hyper-connection    [rms(hx), fused into the previous combine unless a PLE comes between] -> q8 down (8192 ->
///                          256) | thin inject (8192 -> 4) -> silu(./4) -> q8 up -> mix
/// DeltaNet (30 layers)     q8 qkvz | thin ba -> prep -> chunked delta rule: pre (all 32-row steps) -> scan (state in
///                          place) -> out norm -> q8 out_proj
/// attention (10 layers)    q8 q | f16 kv | f16 indexer qk -> prep (+ indexer q) -> new group keys ->
///                          T <= 2051: causal NAX attention; else NAX scores -> per-row top-512 lists -> gather attention
///                          -> q8 o_proj
/// inject + rms             hx += y * inj, hn = rms(hx) (the mlp hyper's norm)
/// mlp hyper-connection     as above (rms already done)
/// MoE                      f16 router | q8 shared gate_up | gemv shared gate [| f16 FP16-expert gate_up] -> router top-8
///                          | H(x * sin) | swiglu -> GPU tiles -> experts_grouped_prefill_nax gate_up (rows via tok) | q8 shared down
///                          [| f16 FP16-expert down] -> swiglu + Hadamard -> experts_grouped_prefill_nax down -> combine + inject
///                          (+ rms of the next hyper-connection)
/// ```
/// After the last layer the final mixer hyper-connection runs on all S rows (MLX numerics of the reference prefill) and the
/// engine's two-stage lm_head on the last row, in the same command buffer.
///
/// # Routed experts: GPU tiles
///
/// A host-side implementation would sync once per layer, sort the (token, expert) pairs by expert on the CPU and
/// upload tiles of <= 64 rows per expert. Here one threadgroup (`experts_tiles_prefill`) counts the pairs per
/// expert, assigns rows expert by expert and writes the tiles into a worst-case list (ceil(8 S / 64) + 256 tiles);
/// experts_grouped_prefill_nax runs on that fixed grid and threadgroups of empty tiles return at once. Rows are
/// independent in the GEMM, so the order of the rows inside an expert (atomics) does not change any output.
///
/// Compiled prefill pipelines for the model's shapes.
pub struct Prefill {
    pub cap: usize,
    /// KV cache format (`KQ` template argument of the attention kernels)
    pub kv: KvCache,
    /// rows per chunk (the chunk buffers' size)
    pub rows: usize,
    pipes: HashMap<String, Pipeline>,
    pub(crate) gemm: GemmCfg,
    /// part codecs of the store, each with its own experts_grouped_prefill_nax instance
    pub(crate) fmts: Vec<i64>,
    /// those whose large tiles run in INT8
    pub(crate) int8: crate::qwen4::ops::experts::prefill::int8::Int8,
    /// fp16 scratch of the trellis projections ([`Prefill::enable_c8`])
    pub(crate) c8: Option<Buffer>,
    /// which trellis projections run natively (dense_trellis_rotate_prefill + dense_trellis_matmul_prefill_nax) instead
    /// of dense_trellis_decode_prefill + an fp16 GEMM
    pub(crate) c8_route: C8Route,
    /// chunks from [`LARGE`] rows on use the kernels made for them (false, for the tests: those of smaller chunks)
    pub large: bool,
}

/// Rows of a large chunk: its dense products run on dense_matmul_prefill_nax and its attention on
/// attention_tile_prefill_nax / attention_blocked_sparse_prefill_nax, which touch whole tiles of up to 64 rows, and its
/// experts of few bits in INT8 (ops/experts.rs)
pub(crate) const LARGE: usize = 256;
/// (H, H): the MTP head's fc_embedding / fc_hidden (prefill rows of the draft cache, run/verify.rs)
pub(crate) const Q8_SHAPES: [(usize, usize); 8] =
    [(H, QZ), (NV * DV, H), (H, NH * 2 * HD), (HC, HL), (HL, HC), (H, 2 * SI), (SI, H), (H, H)];
/// dense_trellis_matmul_prefill_nax template arguments: K, the tensor's rows, the output row stride, the x' row stride,
/// the tile, the tensor's codec (CK of one tensor: [`ck_parts`])
pub(crate) fn c8_nax_targs(k: usize, rows: usize, ys: usize, xs: usize, ck: usize) -> Vec<i64> {
    let [bm, bn, nsg] = C8_NAX;
    [k, rows, ys, xs, bm, bn, nsg, ck].map(|v| v as i64).to_vec()
}
/// The CK of each tensor of a projection's CK (a fused pair of two rates: the first's bits, the second's shifted left
/// by 4) and the first tensor's bits per weight (where the second tensor's words start: N0 K bits / 8 bytes on).
pub(crate) fn ck_parts(ck: usize) -> ([usize; 2], usize) {
    let (a, b) = (ck & 15, ck >> 4);
    // DenseCodec<CK>: 3 Dense3, 1 and 4 S1C (4 bits), 5 .. 7 their own bits, else C8C (8 bits)
    let bits = match a {
        1 | 4 => 4,
        3 | 5 | 6 | 7 => a,
        _ => 8,
    };
    ([a, if b == 0 { a } else { b }], bits)
}
/// fp16 projections (K, N) with N > 64 (regular NAX GEMM for M > 64, thin kernel for M <= 64)
pub(crate) const F16_SHAPES: [(usize, usize); 6] =
    [(H, 2 * NKV * HD), (H, (IH + 1) * ID), (H, E), (H, HC), (H, H), (I, H)];
/// fp16 projections with N <= 64 (always the thin kernel): in_proj_ba, block_inject
pub(crate) const THIN_SHAPES: [(usize, usize); 2] = [(H, 2 * NV), (HC, NS)];
/// KV page template argument `LP` (crate::qwen4::context::page_log)
#[allow(non_snake_case)]
pub(crate) fn LPG() -> i64 {
    crate::qwen4::context::page_log() as i64
}
pub(crate) const ATT_TILE: [i64; 4] = [64, 32, 4, 2]; // BQ, BK, WM, WN: MLX's NAX configuration for head dim 256
pub use crate::qwen4::specs::decode::gemv_cfg;
/// f32 values of deltanet_scan_prep_prefill_nax per step of 32 rows and value head: two 32 x 32 matrices in fp16, 2 x
/// 32 values
pub(crate) const GDN_STEP: usize = 1024 + 64;
/// Positions up to which every token attends to every earlier one (the sparse selection starts beyond KG groups of 4)
pub(crate) const DENSE: usize = RATIO * KG;
/// Groups 4 tokens can attend to together: KG selected and one unfinished each, rounded up to the tile's 8
pub(crate) const UNION: usize = (RATIO * (KG + 1)).next_multiple_of(8);
pub(crate) fn host_name(spec: &'static PfSpec, targs: &[i64]) -> String {
    spec.host_name(targs)
}

impl Prefill {
    /// Compiles every prefill kernel for KV capacity `cap` and format `kv`, chunks of up to `rows` rows, the routed
    /// experts' part codecs `codecs` (store::codecs_of; one library).
    pub fn new(
        gpu: &Gpu,
        cap: usize,
        rows: usize,
        kv: KvCache,
        codecs: &[crate::qwen4::weights::codec::Codec],
    ) -> Result<Self> {
        let kq = kv.kq() as i64;
        let gemm = GemmCfg::pick(H, H);
        let mut insts: Vec<PfInstance> = Vec::new();
        insts.extend(F16_SHAPES.iter().map(|&(k, n)| gemm.instance_f16(k, n)));
        insts.extend(
            F16_SHAPES
                .iter()
                .filter(|&&(k, n)| mm_fits(k, n))
                .map(|&(k, n)| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64])),
        );
        for &(k, n) in F16_SHAPES.iter().chain(THIN_SHAPES.iter()) {
            for (sn, ks) in [(1, 4), (2, 2)] {
                insts.push(DENSE_MATMUL_THIN_PREFILL_NAX.instance(&[k as i64, n as i64, sn, ks]));
            }
        }
        let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
        insts.push(DELTANET_PREP_PREFILL.instance(&[nk, nv, dk, dv]));
        insts.push(DELTANET_CHUNK_PREFILL_NAX.instance(&[dk, dv, nk, nv, 16]));
        insts.push(DELTANET_SCAN_PREP_PREFILL_NAX.instance(&[dk, nk, nv]));
        insts.push(DELTANET_SCAN_PREFILL_NAX.instance(&[dk, dv, nk, nv]));
        insts.push(DELTANET_OUT_PREFILL.instance(&[nk, nv, dk, dv]));
        insts.extend(Self::cap_instances(cap, kv));
        insts.push(ATTENTION_INDEXER_QUERY_PREFILL.instance(&[ID as i64, RD as i64, IH as i64]));
        insts.push(ATTENTION_INDEXER_GROUP_KEYS_PREFILL.instance(&[RD as i64, LPG()]));
        insts.push(ATTENTION_INDEXER_SCORES_PER_QUERY_PREFILL_NAX.instance(&[LPG()]));
        insts.push(ATTENTION_SELECT_PER_QUERY_PREFILL.instance(&[KG as i64, 16, MAXG as i64, 1]));
        insts.push(ATTENTION_PER_QUERY_GATHER_PREFILL.instance(&Self::gather_targs(kq)));
        insts.push(ATTENTION_KEY_COPY_PREFILL.instance(&[LPG()]));
        insts.push(ATTENTION_INDEXER_SCORES_PREFILL_NAX.instance(&[]));
        insts.push(ATTENTION_SELECT_LIMITS_PREFILL.instance(&[KG as i64]));
        insts.push(ATTENTION_BLOCK_GROUPS_PREFILL.instance(&[UNION as i64]));
        insts.push(ATTENTION_QUERY_ROWS_PREFILL.instance(&[NH as i64, NKV as i64, HD as i64]));
        // glue
        let (h, ns) = (H as i64, NS as i64);
        insts.push(HYPER_ACT_PREFILL.instance(&[HL as i64, ns]));
        insts.push(HYPER_MIX_PREFILL.instance(&[h, ns, 1]));
        insts.push(HYPER_MIX_PREFILL.instance(&[h, ns, 0]));
        insts.push(HYPER_PLE_GATE_PREFILL.instance(&[h, ns]));
        insts.push(HYPER_PLE_CONV_PREFILL.instance(&[HC as i64]));
        insts.push(EXPERTS_ROUTER_PREFILL.instance(&[E as i64, TOPK as i64]));
        insts.push(EXPERTS_TILES_PREFILL.instance(&[TOPK as i64, max_tiles(rows) as i64, TILE_ROWS as i64]));
        let fmts: Vec<i64> = codecs.iter().map(|&c| crate::qwen4::weights::store::codec_index(c) as i64).collect();
        let int8 = crate::qwen4::ops::experts::prefill::int8::Int8::new(codecs);
        insts.extend(int8.instances());
        for &f in &fmts {
            insts.push(EXPERTS_GROUPED_PREFILL_NAX.instance(&Self::nax2_targs(H, 2 * I, TILE_ROWS, f)));
            insts.push(EXPERTS_GROUPED_PREFILL_NAX.instance(&Self::nax2_targs(I, H, TILE_ROWS, f)));
        }
        if col_min() > 1 {
            insts.push(EXPERTS_UP_TILES_PREFILL.instance(&[col_min() as i64, col_fast() as i64]));
            insts.push(EXPERTS_DOWN_TILES_PREFILL.instance(&[col_min() as i64, col_fast() as i64]));
        }
        insts.push(EXPERTS_HADAMARD_PREFILL.instance(&[]));
        insts.push(EXPERTS_SWIGLU_HADAMARD_PREFILL.instance(&[I as i64]));
        insts.push(EXPERTS_SWIGLU_PREFILL.instance(&[I as i64]));
        insts.push(EXPERTS_SWIGLU_PREFILL.instance(&[SI as i64]));
        insts.push(EXPERTS_COMBINE_PREFILL.instance(&[h, ns, TOPK as i64, 0]));
        insts.push(EXPERTS_COMBINE_PREFILL.instance(&[h, ns, TOPK as i64, 1]));
        insts.push(HYPER_ROW_COPY_PREFILL.instance(&[h]));
        insts.push(HYPER_INJECT_RMS_PREFILL.instance(&[h, ns]));
        insts.push(EXPERTS_COMBINE_RMS_PREFILL.instance(&[h, ns, TOPK as i64, 0]));
        insts.push(EXPERTS_COMBINE_RMS_PREFILL.instance(&[h, ns, TOPK as i64, 1]));
        insts.push(HYPER_RMS_PREFILL.instance(&[h, h, h, ns]));
        for n in Self::gemv_classes(rows) {
            insts.push(DENSE_FP16_MATVEC_PREFILL.instance(&Self::gemv_targs(n, H)));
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
            ATTENTION_PREP_PREFILL.instance(&[
                NH as i64,
                NKV as i64,
                HD as i64,
                RD as i64,
                c,
                ID as i64,
                IH as i64,
                kq,
                LPG(),
            ]),
            ATTENTION_SPLIT_DIM_PREFILL_NAX.instance(&[
                NH as i64,
                NKV as i64,
                HD as i64,
                c,
                bq,
                bk,
                wm,
                wn,
                1,
                0,
                kq,
                LPG(),
            ]),
            ATTENTION_KV_COPY_PREFILL.instance(&[NKV as i64, HD as i64, c, DENSE as i64, kq, LPG()]),
            ATTENTION_TILE_PREFILL_NAX.instance(&[NH as i64, NKV as i64, HD as i64, DENSE as i64]),
            ATTENTION_BLOCKED_SPARSE_PREFILL_NAX.instance(&[
                NH as i64,
                NKV as i64,
                HD as i64,
                c,
                UNION as i64,
                kq,
                LPG(),
            ]),
        ]
    }

    /// Switches to KV capacity `cap` (live context resizing, context/seq.rs): compiles the capacity's kernels (kept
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
    pub(crate) fn gemv_targs(n: usize, k: usize) -> Vec<i64> {
        let c = gemv_cfg(n, k);
        vec![k as i64, n as i64, c[0] as i64, c[1] as i64, c[2] as i64, c[3] as i64, c[4] as i64, c[5] as i64, 0, 0]
    }

    /// attention_per_query_gather_prefill template arguments: KG, NSG, KQ, KVS = 1 (K and V of a tile staged one after
    /// the other in one buffer), QR = 1 (query fragments in registers, the staging reuses the query's threadgroup
    /// memory): 21.1 KB -> 8.4 KB of threadgroup memory, more threadgroups per core; measured -10..-15 % (KVS) and a
    /// further ~-7 % (QR) kernel time, same bits.
    pub fn gather_targs(kq: i64) -> [i64; 6] {
        [KG as i64, crate::qwen4::specs::prefill::longctx::GATHER_NSG as i64, kq, 1, 1, LPG()]
    }

    /// experts_grouped_prefill_nax template arguments (BM = tile rows, BN 128, XK 64, NSW 8, NSTK 1); XIND: X rows
    /// through c.tok
    pub(crate) fn nax2_targs(c: usize, r: usize, bm: usize, fmt: i64) -> Vec<i64> {
        vec![c as i64, r as i64, bm as i64, 128, 64, 8, 1, (c == H) as i64, col_min() as i64, fmt]
    }

    pub(crate) fn pipe(&self, spec: &'static PfSpec, targs: &[i64]) -> &Pipeline {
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
                    insts.push(DENSE_TRELLIS_DECODE_PREFILL.instance(&[k as i64, n as i64, n0 as i64, bits]));
                }
            }
            insts.push(self.gemm.instance_f16(k, n));
            if mm_fits(k, n) {
                insts.push(DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]));
            }
            for n0 in [n, if n == QZ { CD } else { n }, if n == 2 * SI { SI } else { n }] {
                if c8_nax_fits(k, n, n0) {
                    // a pair rotates once (shared signs, x' row stride K) or per tensor (stride 2 K)
                    for nt in 1..=1 + (n0 < n) as usize {
                        insts.push(DENSE_TRELLIS_ROTATE_PREFILL.instance(&[k as i64, nt as i64]));
                        for part in [n0, n - n0].into_iter().filter(|&p| p > 0) {
                            insts.push(DENSE_TRELLIS_MATMUL_PREFILL_NAX.instance(&c8_nax_targs(k, part, n, nt * k, 8)));
                        }
                    }
                }
            }
            for (sn, ks) in [(1, 4), (2, 2)] {
                insts.push(DENSE_MATMUL_THIN_PREFILL_NAX.instance(&[k as i64, n as i64, sn, ks]));
            }
        }
        // the model's own projections (K, N, the first tensor's rows, CK: other rates, pairs of two rates)
        insts.extend(dense.iter().map(|d| DENSE_TRELLIS_DECODE_PREFILL.instance(&d.map(|x| x as i64))));
        // and their native GEMMs on x' in their own codecs (every tensor of a projection that fits the tile)
        for &[k, n, n0, ck] in dense {
            if !c8_nax_fits(k, n, n0) {
                continue;
            }
            let (cks, _) = ck_parts(ck);
            for nt in 1..=1 + (n0 < n) as usize {
                insts.push(DENSE_TRELLIS_ROTATE_PREFILL.instance(&[k as i64, nt as i64]));
                for (part, pck) in [(n0, cks[0]), (n - n0, cks[1])].into_iter().filter(|p| p.0 > 0) {
                    insts.push(DENSE_TRELLIS_MATMUL_PREFILL_NAX.instance(&c8_nax_targs(k, part, n, nt * k, pck)));
                }
            }
        }
        insts.push(DENSE_MATMUL_DOWN_PREFILL_NAX.instance(&[HC as i64, HL as i64]));
        insts.extend([0, 1].map(|inj| DENSE_MATMUL_MIX_PREFILL_NAX.instance(&[HL as i64, inj])));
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
    pub(crate) fn is_large(&self, s: usize) -> bool {
        self.large && s >= LARGE && s.next_multiple_of(64) <= self.rows
    }

    /// Writes the parameter blocks of a chunk (call while the GPU does not use `c`).
    pub fn set_params(&self, c: &ChunkBuffers, s: usize, off: usize, new_groups: (usize, usize)) {
        let t = off + s;
        let scs = self.cap / RATIO;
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
        let mut lp = crate::qwen4::specs::prefill::longctx::Params::prefill(s, off, self.cap);
        lp.sstride = scs as i32;
        lp.wstride = 0;
        // SAFETY: as above
        unsafe { lp.write(&c.lp, 0) };
        // rope positions: the index (a sequence with images overrides them: `ChunkBuffers::set_rope`)
        c.set_rope(&Default::default(), s, off, new_groups);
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
        enc.dispatch(
            self.pipe(&HYPER_ROW_COPY_PREFILL, &[H as i64]),
            &[a(&c.m), prm(c, slot::ROW), dst],
            [H, 1, 1],
            [256, 1, 1],
        )
    }
}

/// Binding of the i32 parameter slot `i` of the chunk's param block.
pub(crate) fn prm(c: &ChunkBuffers, i: usize) -> Arg<'_> {
    Arg { buf: &c.prm, offset: i * 4 }
}
