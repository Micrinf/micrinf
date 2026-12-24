//! The candidates of the drafted rows: each row's best `top_k` logits (best first, ties: the smaller token id first).
//!
//! The GPU cuts every row of the head's logits into [`CHUNKS`] chunks and keeps the [`TOP`] best of each
//! (`muse_draft_top_candidates`, in the block pass's command buffer); the host reads those few pairs, not the logits, and
//! takes the best of a row's chunks ([`best`]). The order (value descending, then id ascending) is total, so the best of
//! the chunks' best are the row's own: the same candidates as a scan of the whole row.
use crate::device::gpu::{Buffer, Encoder};
use micrinf_engine_common::Result;

use crate::muse::kernels::Pipes;
use crate::muse::linear::Params;

/// Chunks of a row (threadgroups per row) and the candidates each keeps (the kernel's `TOP`).
pub const CHUNKS: usize = 32;
pub const TOP: usize = 16;
/// Threads of a chunk (the kernel's `TOP_THREADS`).
const THREADS: usize = 128;
/// The id of a padding pair (a chunk of fewer than [`TOP`] numbers).
const NONE: u32 = u32::MAX;

/// Bytes of the chunks' candidates of `rows` rows: per row [`CHUNKS`] x [`TOP`] pairs (value bits, id).
pub fn bytes(rows: usize) -> usize {
    rows * CHUNKS * TOP * 8
}

/// The chunks' candidates of the `rows` rows of `logits` (f32 `[rows][vocab]`) into `out`; `dims` is the slot of
/// `[vocab, vocab / CHUNKS rounded up, CHUNKS, 0]`.
pub fn encode(
    enc: &Encoder,
    pipes: &Pipes,
    params: &Params,
    logits: &Buffer,
    out: &Buffer,
    dims: usize,
    rows: usize,
) -> Result<()> {
    enc.dispatch(
        &pipes.draft_top,
        &[logits.into(), out.into(), params.at(dims)],
        [CHUNKS * THREADS, rows, 1],
        [THREADS, 1, 1],
    )
}

/// The pairs of row `i` in the words of the candidates' buffer.
pub fn row(words: &[u32], i: usize) -> &[u32] {
    &words[i * CHUNKS * TOP * 2..(i + 1) * CHUNKS * TOP * 2]
}

/// Whether (value `a`, id `ia`) comes before (`b`, `ib`): the larger value, of equal ones the smaller id.
fn before(a: f32, ia: u32, b: f32, ib: u32) -> bool {
    a > b || (a == b && ia < ib)
}

/// The `k` best of a row's chunk pairs (value bits, id), best first.
pub fn best(pairs: &[u32], k: usize) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> =
        pairs.chunks_exact(2).filter(|p| p[1] != NONE).map(|p| (f32::from_bits(p[0]), p[1])).collect();
    all.sort_unstable_by(|a, b| match (before(a.0, a.1, b.0, b.1), before(b.0, b.1, a.0, a.1)) {
        (true, _) => std::cmp::Ordering::Less,
        (_, true) => std::cmp::Ordering::Greater,
        _ => std::cmp::Ordering::Equal,
    });
    all.truncate(k);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The candidates as the host found them before the GPU did: one scan of the whole row, an insertion into the `k`
    /// best so far (ties: the earlier id stays ahead).
    fn scan(row: &[f32], k: usize) -> Vec<(f32, u32)> {
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let mut floor = f32::NEG_INFINITY;
        for (id, &v) in row.iter().enumerate() {
            if v > floor || best.len() < k {
                let at = best.partition_point(|&(b, _)| b >= v);
                best.insert(at, (v, id as u32));
                if best.len() > k {
                    best.pop();
                }
                if best.len() == k {
                    floor = best[k - 1].0;
                }
            }
        }
        best
    }

    /// What the kernel writes for one row, computed on the host the way it computes it: per chunk, per thread the best
    /// of its columns, then the threads' lists merged pairwise.
    fn chunk_pairs(row: &[f32]) -> Vec<u32> {
        let chunk = row.len().div_ceil(CHUNKS);
        let mut out = Vec::new();
        for c in 0..CHUNKS {
            let (lo, hi) = (c * chunk, ((c + 1) * chunk).min(row.len()));
            let mut lists: Vec<Vec<(f32, u32)>> = (0..THREADS)
                .map(|t| {
                    let mut l = vec![(f32::NEG_INFINITY, NONE); TOP];
                    for col in (lo + t..hi).step_by(THREADS) {
                        let x = row[col];
                        if before(x, col as u32, l[TOP - 1].0, l[TOP - 1].1) {
                            l[TOP - 1] = (x, col as u32);
                            for j in (1..TOP).rev() {
                                if before(l[j].0, l[j].1, l[j - 1].0, l[j - 1].1) {
                                    l.swap(j, j - 1);
                                }
                            }
                        }
                    }
                    l
                })
                .collect();
            while lists.len() > 1 {
                let half = lists.len() / 2;
                for t in 0..half {
                    let (a, b) = (&lists[t], &lists[t + half]);
                    let (mut i, mut j, mut m) = (0, 0, Vec::with_capacity(TOP));
                    while m.len() < TOP {
                        if before(a[i].0, a[i].1, b[j].0, b[j].1) {
                            m.push(a[i]);
                            i += 1;
                        } else {
                            m.push(b[j]);
                            j += 1;
                        }
                    }
                    lists[t] = m;
                }
                lists.truncate(half);
            }
            out.extend(lists[0].iter().flat_map(|&(v, id)| [v.to_bits(), id]));
        }
        out
    }

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    /// Rows with many equal values (few distinct ones), signed zeros, infinities and a short last chunk: the best of
    /// the chunks' best are the candidates of the whole row's scan, in the same order.
    #[test]
    fn the_chunks_best_are_the_rows_best() {
        let mut seed = 5;
        for (vocab, distinct) in [(202048usize, 7u32), (202048, 1 << 20), (5000, 3), (4099, 40), (40, 5)] {
            for _ in 0..3 {
                let mut row: Vec<f32> = (0..vocab).map(|_| (lcg(&mut seed) % distinct) as f32 * 0.25 - 1.0).collect();
                row[vocab / 3] = -0.0;
                row[vocab / 2] = 0.0;
                row[vocab - 1] = f32::NEG_INFINITY;
                if vocab > 100 {
                    row[17] = f32::INFINITY;
                }
                for k in [1, 4, 16] {
                    let want = scan(&row, k);
                    let got = best(&chunk_pairs(&row), k);
                    let bits = |v: &[(f32, u32)]| v.iter().map(|&(x, i)| (x.to_bits(), i)).collect::<Vec<_>>();
                    // (-0 and 0 are equal: the scan and the chunks order them by id alike, the bits are the row's)
                    assert_eq!(bits(&got), bits(&want), "vocab {vocab}, {distinct} values, k {k}");
                }
            }
        }
    }

    #[test]
    fn padding_pairs_are_never_candidates() {
        let pairs = [1.5f32.to_bits(), 3, f32::NEG_INFINITY.to_bits(), NONE, 2.0f32.to_bits(), 9];
        assert_eq!(best(&pairs, 16), vec![(2.0, 9), (1.5, 3)]);
    }

    /// The kernel against its host model on rows of the model's width (needs a Metal GPU).
    #[test]
    fn the_kernel_writes_the_chunks_best() -> Result<()> {
        use crate::device::gpu::Gpu;
        // not while mlock's tests count locked GPU bytes (their lock_pending would lock these buffers too)
        let _g = crate::device::mlock::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipped: no Metal GPU");
            return Ok(());
        };
        let pipes = Pipes::new(&gpu)?;
        let (vocab, rows) = (202048usize, 15usize);
        let mut seed = 11;
        let logits: Vec<f32> = (0..rows * vocab)
            .map(|i| if i % 997 == 0 { 3.0 } else { (lcg(&mut seed) % 4096) as f32 / 512.0 - 4.0 })
            .collect();
        let lb = gpu.buffer_from(&logits)?;
        let out = gpu.buffer(bytes(rows))?;
        let params = Params::new(&gpu)?;
        let dims = params.u32s(&[vocab as u32, vocab.div_ceil(CHUNKS) as u32, CHUNKS as u32, 0])?;
        gpu.run(|enc| encode(enc, &pipes, &params, &lb, &out, dims, rows))?;
        let words = out.to_vec::<u32>();
        for r in 0..rows {
            let x = &logits[r * vocab..(r + 1) * vocab];
            assert_eq!(row(&words, r), &chunk_pairs(x)[..], "row {r}: the chunks' pairs");
            assert_eq!(best(row(&words, r), 16), scan(x, 16), "row {r}: the candidates");
        }
        Ok(())
    }
}
