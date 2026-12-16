// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Parameter structs of the CUDA kernels, field for field the structs of kernels/kernels.cu
//! (device pointers as u64). Each kernel takes one of them by value.
#![allow(clippy::too_many_arguments)]

pub type P = u64;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct QmvP {
    pub w: P,
    pub s: P,
    pub b: P,
    pub x: P,
    pub xf: P,
    pub nw: P,
    pub hx: P,
    pub inj: P,
    pub bw: P,
    pub bi: P,
    pub inv_in: P,
    pub y: P,
    pub y2: P,
    pub inv_out: P,
    pub k: i32,
    pub n: i32,
    pub zoff: i32,
    pub eps: f32,
    /// routed experts (0: none): block y = pair, weights offset by eidx[pair] * ew bytes / es scale entries
    pub eidx: P,
    pub ew: i64,
    pub es: i32,
    /// row strides (elements) of R-row variants: input, output; routed pair -> input row divisor; DOUT z rows; ADDE e rows
    pub xrs: i32,
    pub yrs: i32,
    pub xdiv: i32,
    pub zrs: i32,
    pub ers: i32,
    /// trellis-coded weights (qmvt): bits per segment, the projection's mode, lanes per 4-row group
    pub tn: i32,
    pub tmode: i32,
    pub tlg: i32,
    pub tpad: i32,
    /// tr_prerot / qmvm: the rotated input rows (permuted layout), halves per row
    pub xr: P,
    pub tr_xrs: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct HnP {
    pub hx: P,
    pub nw: P,
    pub bw: P,
    pub hn: P,
    pub bip: P,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ExpActP {
    pub rec: P,
    pub fmt: P,
    pub idx: P,
    pub gu: P,
    pub act: P,
    pub src: P,
    pub cpu: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GemvP {
    pub w: P,
    pub x: P,
    pub y: P,
    pub k: i32,
    pub n: i32,
    /// rows >= sig get sigmoid (n: none)
    pub sig: i32,
    /// R-row variants: input / output row strides (elements)
    pub xrs: i32,
    pub yrs: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RmsP {
    pub x: P,
    pub w: P,
    pub y: P,
    pub axis: i32,
    pub wmod: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct EmbedP {
    pub row: P,
    pub hx: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PleGateP {
    pub kn: P,
    pub qn: P,
    pub val: P,
    pub gv: P,
    pub sq: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PleConvP {
    pub st: P,
    pub gvn: P,
    pub gv: P,
    pub cw: P,
    pub hx: P,
    pub nst: P,
    /// non-zero: device [st, nst] pointers of the pass row (state slots)
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct DeltaP {
    pub qkvz: P,
    pub ba: P,
    pub cst: P,
    pub cw: P,
    pub alog: P,
    pub dtb: P,
    pub st: P,
    pub o: P,
    pub ncst: P,
    pub eps: f32,
    /// non-zero: device [state in, state out, conv in, conv out] pointers of the pass row (state slots)
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AttnPrepP {
    pub qg: P,
    pub kv: P,
    pub qk: P,
    pub qn: P,
    pub kn: P,
    pub prm: P,
    pub q: P,
    pub kc: P,
    pub vc: P,
    pub ik: P,
    pub rb: f32,
    pub eps: f32,
    pub cap: i32,
    /// non-zero (batched decode): device [kc, vc, ik, kg] pointers of the row
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxQP {
    pub qk: P,
    pub w: P,
    pub prm: P,
    pub iq: P,
    pub rb: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxGroupP {
    pub ik: P,
    pub w: P,
    pub prm: P,
    pub kg: P,
    pub theta: f32,
    pub eps: f32,
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxScoreP {
    pub iq: P,
    pub kg: P,
    pub prm: P,
    pub sc: P,
    pub isq: f32,
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxTopkP {
    pub sc: P,
    pub prm: P,
    pub toks: P,
}

pub const SDPA_SPLITS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SdpaP {
    pub q: P,
    pub kc: P,
    pub vc: P,
    pub toks: P,
    pub prm: P,
    pub part: P,
    pub scale: f32,
    pub cap: i32,
    pub tab: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SdpaCombP {
    pub part: P,
    pub qg: P,
    pub og: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RouterP {
    pub logits: P,
    pub idx: P,
    pub w: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct HadP {
    pub x: P,
    pub sign: P,
    pub xr: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ExpAP {
    pub rec: P,
    pub fmt: P,
    pub idx: P,
    pub x: P,
    pub xr: P,
    pub gu: P,
    /// Offload: per-pair record to read, slot to fill (read-through), CPU flags (0: resident table)
    pub src: P,
    pub dst: P,
    pub cpu: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ExpBP {
    pub rec: P,
    pub fmt: P,
    pub idx: P,
    pub act: P,
    pub y: P,
    pub src: P,
    pub dst: P,
    pub cpu: P,
}

/// tb_codebook (tests): the codebook value of every 16-bit state
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TbCodebookP {
    pub out: P,
    pub inst: i32,
    /// inst: the rate code whose constants are used
    pub code: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct CombineP {
    pub y: P,
    pub w: P,
    pub sh: P,
    pub sg: P,
    pub inj: P,
    pub hx: P,
    /// Offload: CPU pairs, their host-mapped output rows, the CPU job counters
    pub cpu: P,
    pub cpu_out: P,
    pub done: P,
    pub expected: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Qmv4P {
    pub w: P,
    pub s: P,
    pub b: P,
    pub x: P,
    pub y: P,
    pub n: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PenTopkP {
    pub approx: P,
    pub pen: P,
    pub scr: P,
    pub gd: P,
    pub cand: P,
    pub v: i32,
    /// batched rows: word strides of the rows' pen / scr / gd (0: shared words)
    pub prs: i32,
    pub srs: i32,
    pub grs: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Q8RowsP {
    pub x: P,
    pub w: P,
    pub s: P,
    pub b: P,
    pub idx: P,
    pub logits: P,
    pub m: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PenArgmaxP {
    pub vmap: P,
    pub pen: P,
    pub scr: P,
    pub gd: P,
    pub logits: P,
    pub out: P,
    pub v: i32,
    pub vp: i32,
    pub prs: i32,
    pub srs: i32,
    pub grs: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Lm4P {
    pub w8: P,
    pub s8: P,
    pub b8: P,
    pub q4: P,
    pub s4: P,
    pub b4: P,
    pub groups: i32,
}

// ------------------------------------------------------------------------------------------------- prefill
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Deq8P {
    pub w: P,
    pub s: P,
    pub b: P,
    pub out: P,
    pub n: i64,
    pub k: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfEmbedP {
    pub rows: P,
    pub hx: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfEltP {
    pub x: P,
    pub out: P,
    pub n: i64,
    pub i: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfMixP {
    pub up: P,
    pub hn: P,
    pub bip: P,
    pub mixed: P,
    pub inj: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfInjectP {
    pub y: P,
    pub inj: P,
    pub hx: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfPleGateP {
    pub kn: P,
    pub qn: P,
    pub val: P,
    pub gv: P,
    pub sq: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfPleConvP {
    pub ext: P,
    pub gv: P,
    pub cw: P,
    pub hx: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfDeltaConvP {
    pub qkvz: P,
    pub cst: P,
    pub cw: P,
    pub cv: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfConvStateP {
    pub qkvz: P,
    pub cst: P,
    pub nst: P,
    pub s: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfDeltaQkP {
    pub cv: P,
    pub ba: P,
    pub alog: P,
    pub dtb: P,
    pub q: P,
    pub k: P,
    pub bg: P,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfDeltaScanP {
    pub q: P,
    pub k: P,
    pub cv: P,
    pub bg: P,
    pub st: P,
    pub o: P,
    pub s: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfGatedNormP {
    pub o: P,
    pub qkvz: P,
    pub nw: P,
    pub xg: P,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfAttnPrepP {
    pub a: AttnPrepP,
    pub p0: i32,
    /// page table of the KV rows (0: contiguous)
    pub pt: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfGroupP {
    pub a: IdxGroupP,
    pub g0: i32,
    /// page table (0: contiguous)
    pub pt: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfIdxQP {
    pub a: IdxQP,
    pub p0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfSelectP {
    pub sc4: P,
    pub toks: P,
    pub sc: P,
    pub ldg: i32,
    pub p0: i32,
    pub isq: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfAttnP {
    pub q: P,
    pub kc: P,
    pub vc: P,
    pub toks: P,
    pub qg: P,
    pub og: P,
    pub scale: f32,
    pub cap: i32,
    pub p0: i32,
    pub s: i32,
    /// page table of the KV rows (0: contiguous)
    pub pt: P,
    /// tokens a row may see at most (the group bitmaps of the tensor-core kernels; 0: `cap`)
    pub ctx: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfRouterP {
    pub logits: P,
    pub idx: P,
    pub w: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfPlanP {
    pub idx: P,
    pub counts: P,
    pub cursor: P,
    pub offsets: P,
    pub tiles: P,
    pub sorted: P,
    pub pairs: i32,
    pub tile: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfActP {
    pub rec: P,
    pub fmt: P,
    pub idx: P,
    pub gu: P,
    pub act: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfGroupedP {
    pub rec: P,
    pub fmt: P,
    pub x: P,
    pub xr: P,
    pub offsets: P,
    pub tiles: P,
    pub sorted: P,
    pub w: P,
    pub gu: P,
    pub y: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfCombineP {
    pub y: P,
    pub rl: P,
    pub sh: P,
    pub inj: P,
    pub hx: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GatherP {
    pub cand: P,
    pub logits: P,
    pub vals: P,
    pub m: i32,
}

/// RMSNormGated of the DeltaNet heads for qmv8_pre (gated_norm).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GnP {
    pub xf: P,
    pub z: P,
    pub nw: P,
    pub x: P,
    pub xsum: P,
    pub k: i32,
    pub xrs: i32,
    pub zrs: i32,
    pub zoff: i32,
    pub eps: f32,
}

/// delta_rows_rN: delta_step over the rows of a multi-row pass (table rows `tstride` u64 entries apart).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct DeltaRowsP {
    pub d: DeltaP,
    pub tstride: i32,
}

/// Offload strategy: one layer's device residency (offload.cuh OffLayer).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct OffLayer {
    pub base: P,
    pub host: P,
    pub hrec: P,
    pub fmt: P,
    pub slot: P,
    pub freq: P,
    pub owner: [P; crate::store::NFMT],
    pub stamp: [P; crate::store::NFMT],
    pub pool: [P; crate::store::NFMT],
    pub slot_bytes: [i64; crate::store::NFMT],
    pub slots: [i32; crate::store::NFMT],
    pub cpu_rate: [f32; crate::store::NFMT],
    pub clock: P,
    /// device i32 [NFMT]: slots in use per class (elastic pools)
    pub active: P,
    /// [256] slot class of each expert (store::classes)
    pub cls: P,
}

/// A CPU-computed routed pair (host-mapped job item).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct OffItem {
    pub record: u64,
    pub format: i32,
    pub token: i32,
    pub pair: i32,
    pub weight: f32,
}

pub const OFF_MAX_PAIRS: usize = 32;

/// The CPU job of one pass (host-mapped; `sequence` written last by the GPU).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OffJob {
    pub sequence: i32,
    pub count: i32,
    pub pad: [i32; 2],
    pub items: [OffItem; OFF_MAX_PAIRS],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct OffPlanP {
    pub l: OffLayer,
    pub idx: P,
    pub pairs: i32,
    pub topk: i32,
    pub hidden: P,
    pub hrows: i32,
    pub src: P,
    pub dst: P,
    pub cpu: P,
    pub job: P,
    pub hout: P,
    pub seq: P,
    pub expected: P,
    pub stats: P,
    pub cpu_budget: i32,
    pub cpu_gbps: f32,
    pub pcie_gbps: f32,
    pub lfu: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct OffEvictP {
    pub l: OffLayer,
    pub f: i32,
    pub from: i32,
    pub to: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PfScatterP {
    /// rows [n][2048] fp16
    pub src: P,
    /// destination row of each source row, i32 [n]
    pub idx: P,
    pub y: P,
}

/// Batched decode (engine_batch.rs): the attention kernels over the rows of different sequences.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AttnPrepBP {
    pub a: AttnPrepP,
    /// table row stride (pointers)
    pub ts: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxGroupBP {
    pub a: IdxGroupP,
    pub ts: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxScoreBP {
    pub a: IdxScoreP,
    pub ts: i32,
    /// floats per row of the scores
    pub scs: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IdxTopkBP {
    pub a: IdxTopkP,
    pub scs: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SdpaBP {
    pub a: SdpaP,
    pub ts: i32,
}
/// ints of a batched row's selected tokens (kernels.cu B_TOKS)
pub const B_TOKS: usize = 512 * 4 + 4;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SigColP {
    pub y: P,
    pub ys: i32,
    pub col: i32,
    pub rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Lm4DeqP {
    pub q4: P,
    pub s4: P,
    pub b4: P,
    pub out: P,
    pub groups: i32,
}

// ---- paged KV pool (kernels/pages.cuh)
/// One buffer of the KV pool for [`KvPageCopyP`]: `heads` blocks of `hstride` bytes, `pbytes` bytes per page.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct KvRegion {
    pub base: P,
    pub hstride: u64,
    pub heads: i32,
    pub pbytes: i32,
    pub pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct KvPageCopyP {
    /// [`KvRegion`] array
    pub regs: P,
    /// (from, to) physical page pairs, int32 x 2
    pub pairs: P,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct KgGatherP {
    pub kg: P,
    pub pt: P,
    pub out: P,
    pub ng: i32,
}

/// tr_dec_f16 (dense_tr.cuh): a trellis-coded tensor decoded to FP16 [n][k], one block per row
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TrDecP {
    pub w: P,
    pub sc: P,
    pub sg: P,
    pub out: P,
    pub k: i32,
    pub n: i32,
    pub tn: i32,
    pub rows1: i32,
}

/// tr_rot_rows: rows of the final hidden state rotated to f32 (lm_head)
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TrRotP {
    pub x: P,
    pub sg: P,
    pub out: P,
    pub xrs: i32,
}

/// lm1t_r<R>: lm_head stage 1 from the s1 trellis codes
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Lm1tP {
    pub w: P,
    pub sc: P,
    pub xr: P,
    pub y: P,
    pub n: i32,
    pub ldy: i32,
}

/// lm2t_scatter: lm_head stage 2 rescoring rows from the rows1 trellis codes
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Lm2tP {
    pub xr: P,
    pub w: P,
    pub sc: P,
    pub idx: P,
    pub logits: P,
    pub m: i32,
    pub tn: i32,
}

/// Next-layer expert prefetch (offload.cuh off_pf_plan / off_pf_copy)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OffPfList {
    pub count: i32,
    pub pad: [i32; 3],
    pub src: [u64; 16],
    pub dst: [u64; 16],
    pub bytes: [i64; 16],
    pub logit: [f32; 256],
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct OffPfPlanP {
    pub l: OffLayer,
    pub rec_bytes: P,
    pub gate: P,
    pub x: P,
    pub list: P,
    pub top: i32,
    pub max_copies: i32,
    pub lfu: i32,
}

/// ng_wait: the deferred n-gram row of a decode step (offload.cuh)
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct NgWaitP {
    pub ctl: P,
    pub src: P,
    pub dst: P,
    pub n16: i32,
}
