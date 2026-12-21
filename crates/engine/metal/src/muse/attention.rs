//! Attention of `rows` query rows against the cache. Up to [`FEW_ROWS`] rows (decode, verify, the draft's block) the keys
//! of a row are cut into [`RUNS`] runs, one threadgroup each (`attention_partial`), joined by `attention_merge`: the 32
//! heads of one row alone do not fill the GPU. More rows: one threadgroup per (row, head) (`attention`).
use crate::device::gpu::{Arg, Buffer, Encoder, Gpu};
use micrinf_engine_common::Result;

use crate::muse::kernels::Pipes;
pub use crate::muse::kv::KvMode as KvFlags;
use crate::muse::linear::Params;

/// Calls of this many rows or more use the matrix units (a threadgroup takes 64 rows; below 32 rows the exact kernel is as fast).
pub const NAX_ROWS: usize = 32;
/// Calls of up to this many rows use the runs.
pub const FEW_ROWS: usize = 16;
/// Runs of a row. The same for every call, so a row's result does not depend on how many rows its call has.
pub const RUNS: usize = 16;
/// Floats one (row, head, run) leaves for the merge: running max, sum of exponentials, the head's 128 values.
const PART_FLOATS: usize = 130;

/// Keys from the last boundary before a call's rows on, laid out for a branch (`TAIL` of the kernels).
const TAIL_KEYS: usize = 512;

/// Where the parts of [`partial_buffer`] begin: the runs' partial results, then the branches' keys, values and steps.
fn scratch(heads: usize) -> [usize; 4] {
    let kv = FEW_ROWS * heads / 16 * TAIL_KEYS;
    let runs = (FEW_ROWS * heads * (MAX_RUNS + 1) * PART_FLOATS * 4).next_multiple_of(256);
    [runs, runs + kv * 256, runs + 2 * kv * 256, runs + 2 * kv * 256 + kv * 4]
}

/// Scratch of the calls of up to [`FEW_ROWS`] rows.
pub fn partial_buffer(gpu: &Gpu, heads: usize) -> Result<Buffer> {
    gpu.buffer(scratch(heads)[3])
}

/// A causal call over bf16 or INT8 rows: where its rows lie (see [`causal`]).
#[derive(Clone, Copy)]
pub struct Span {
    /// position of the first query row
    pub pos0: usize,
    /// 0: every earlier key
    pub window: usize,
    /// cache slots per head
    pub slots: usize,
    /// the parameter slot of a tree's rows (position, rows seen); any slot for a plain call
    pub tree: usize,
    /// the rows of a tree off its first path: the slot of their numbers, how many
    pub branches: (usize, usize),
}

/// Runs the keys of a call of few rows are cut into at most (one more when the first begins in the middle).
const MAX_RUNS: usize = 16;

/// [`attention`] of the model's own layers: rows that see only earlier ones. `INT8` and `bf16` cache rows have kernels that read them
/// as they are; the rest goes to [`attention`].
#[allow(clippy::too_many_arguments)]
pub fn causal(
    enc: &Encoder,
    pipes: &Pipes,
    params: &Params,
    (q, k, v, gate, out, part): (Arg, Arg, Arg, Arg, Arg, &Buffer),
    scales: [Arg; 4],
    kv: KvFlags,
    dims: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    span: Span,
) -> Result<()> {
    let Some(p) = pipes.attention_rows.as_ref().filter(|_| heads == 16 * kv_heads) else {
        return attention(enc, pipes, params, (q, k, v, gate, out, part), scales, kv, dims, rows, heads, kv_heads);
    };
    let int8 = kv == KvFlags::Int8;
    if rows > FEW_ROWS {
        let pipe = if int8 { &p.many_i8 } else { &p.many_bf16 };
        let args = [q, k, v, gate, out, params.at(dims), scales[0], scales[2]];
        return enc.dispatch(pipe, &args, [rows.div_ceil(32) * 128, heads, 1], [128, 1, 1]);
    }
    // the size of a run follows from the cache's size only
    let keys = (span.slots / MAX_RUNS).max(2048).next_power_of_two();
    let lo = if span.window > 0 { (span.pos0 + 1).saturating_sub(span.window) } else { 0 };
    let (first, last) = (lo / keys, (span.pos0 + rows - 1) / keys);
    let count = last - first + 1;
    debug_assert!(count * rows * heads * 129 * 4 <= part.len());
    let runs = params.at(params.u32s(&[first as u32, count as u32, keys as u32])?);
    let pipe = if int8 { &p.few_i8 } else { &p.few_bf16 };
    let args = [q, k, v, part.into(), params.at(dims), runs, scales[0], scales[2], params.at(span.tree)];
    enc.dispatch(pipe, &args, [rows.div_ceil(2) * 128, kv_heads, count], [128, 1, 1])?;
    let (list, n) = span.branches;
    if n > 0 {
        let at = scratch(heads);
        let [tk, tv, ts] = [0, 1, 2].map(|i| Arg { buf: part, offset: at[i] });
        let (copy, tail) = if int8 { (&p.tail_copy_i8, &p.tail_i8) } else { (&p.tail_copy_bf16, &p.tail_bf16) };
        let (tree, list) = (params.at(span.tree), params.at(list));
        let args = [k, v, scales[0], scales[2], tk, tv, ts, params.at(dims), tree, list];
        enc.dispatch(copy, &args, [TAIL_KEYS, n * kv_heads, 1], [64, 1, 1])?;
        enc.barrier();
        let args = [q, k, v, part.into(), params.at(dims), runs, scales[0], scales[2], tree, list, tk, tv, ts];
        enc.dispatch(tail, &args, [n * 128, kv_heads, last - span.pos0 / keys + 1], [128, 1, 1])?;
    }
    enc.barrier();
    enc.dispatch(&p.join, &[part.into(), gate, out, params.at(dims), runs], [128, rows * heads, 1], [128, 1, 1])
}

/// `scales`: the fp16 scales of the K and V rows when the layer's rows are INT8 (flag 8 of the dims; `[0]` and `[2]`), else any
/// four buffer views. `kv`: how the layer stores its rows. `dims`: the slot of the call's `AttnDims` in `params`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    enc: &Encoder,
    pipes: &Pipes,
    params: &Params,
    (q, k, v, gate, out, part): (Arg, Arg, Arg, Arg, Arg, &Buffer),
    scales: [Arg; 4],
    kv: KvFlags,
    dims: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
) -> Result<()> {
    if rows > FEW_ROWS {
        if let (true, Some(nax)) = (rows >= NAX_ROWS, &pipes.attention_nax) {
            let args = [q, k, v, gate, out, params.at(dims), scales[0], scales[1], scales[2], scales[3]];
            let pipe = match kv {
                KvFlags::Bf16 => &nax.bf16,
                KvFlags::Int8 => &nax.i8,
            };
            return enc.dispatch(pipe, &args, [rows.div_ceil(64) * 128, heads, 1], [128, 1, 1]);
        }
        let args = [q, k, v, gate, out, params.at(dims), scales[0], scales[1], scales[2], scales[3]];
        return enc.dispatch(&pipes.attention, &args, [rows * 128, heads, 1], [128, 1, 1]);
    }
    let runs = params.u32s(&[RUNS as u32])?;
    if let (Some(nax), true) = (pipes.attention_nax.as_ref(), heads == 16 * kv_heads) {
        // the 16 heads of a KV head are the 16 rows of the matrix unit's tile
        let pipe = match kv {
            KvFlags::Bf16 => &nax.few_bf16,
            KvFlags::Int8 => &nax.few_i8,
        };
        enc.dispatch(
            pipe,
            &[q, k, v, part.into(), params.at(dims), params.at(runs), scales[0], scales[1], scales[2], scales[3]],
            [rows * 128, kv_heads, RUNS / 4],
            [128, 1, 1],
        )?;
    } else {
        enc.dispatch(
            &pipes.attention_partial,
            &[q, k, v, part.into(), params.at(dims), params.at(runs), scales[0], scales[1], scales[2], scales[3]],
            [rows * 128, heads, RUNS],
            [128, 1, 1],
        )?;
    }
    enc.barrier();
    enc.dispatch(
        &pipes.attention_merge,
        &[part.into(), gate, out, params.at(dims), params.at(runs)],
        [rows * 128, heads, 1],
        [128, 1, 1],
    )
}
