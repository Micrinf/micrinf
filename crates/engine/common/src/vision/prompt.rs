// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The 3-D (time, height, width) positions of a prompt's tokens and what the language model's rotary does with them.
//!
//! A text token has the same position on all three axes: its index plus an offset. An image's pads (one run of
//! `<|image_pad|>`, the delimiters are text) take (start, start + row, start + column) over the merged grid, and the
//! text after the image goes on from the largest position the image used, plus one. The offset of the text after
//! an image, `rope_delta` = (largest position + 1) - (number of tokens), carries into decoding: the token at index `i`
//! has position `i + rope_delta` on all three axes. A prompt without images has positions `i` and a delta of 0, which
//! is what the engines compute today.
//!
//! The images of one sequence as the engines keep them: where each image's run of pads starts and its grid. From these
//! the 3-D position of any token follows (the same numbers as [`prompt_positions`] gives for a whole
//! prompt), so a sequence can be cut back, saved, restored or continued without a table of positions: a text token at
//! index `i` has position `i + delta` on all three axes, `delta` being the sum over the images before it of
//! `max(merged rows, merged columns) - pads`.
use super::image::Grid;
use crate::model::IMAGE_PAD;
use crate::{Error, Result};

/// A part of a prompt: tokens of text, or the pads of one image (its grid in merge groups, row-major).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Text(usize),
    Image { h: usize, w: usize },
}

/// The positions of every token and the delta of the tokens after the prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptPositions {
    pub pos: Vec<[i32; 3]>,
    pub rope_delta: i32,
}

/// Positions of a prompt given as segments in order.
pub fn segment_positions(segments: &[Segment]) -> PromptPositions {
    let mut pos = Vec::new();
    let mut cur = 0i32;
    for s in segments {
        match *s {
            Segment::Text(n) => {
                pos.extend((0..n as i32).map(|k| [cur + k; 3]));
                cur += n as i32;
            }
            Segment::Image { h, w } => {
                for r in 0..h as i32 {
                    for c in 0..w as i32 {
                        pos.push([cur, cur + r, cur + c]);
                    }
                }
                cur += h.max(w) as i32;
            }
        }
    }
    let largest = pos.iter().flatten().copied().max().map(|m| m + 1).unwrap_or(0);
    PromptPositions { rope_delta: largest - pos.len() as i32, pos }
}

/// Positions of a prompt's token ids. Every run of [`IMAGE_PAD`] is one image, taken in order from `grids`; the run's
/// length must be the image's number of pads. A prompt without pads and without grids gets `i` and 0.
pub fn prompt_positions(ids: &[u32], grids: &[Grid]) -> Result<PromptPositions> {
    let mut segments = Vec::new();
    let mut next = grids.iter();
    let mut i = 0;
    while i < ids.len() {
        let is_pad = ids[i] == IMAGE_PAD;
        let mut j = i;
        while j < ids.len() && (ids[j] == IMAGE_PAD) == is_pad {
            j += 1;
        }
        if is_pad {
            let g = next.next().ok_or_else(|| Error("prompt: more image pads than images".into()))?;
            if g.pads() != j - i {
                return Err(Error(format!("prompt: an image of {} pads is given {} pad tokens", g.pads(), j - i)));
            }
            let (h, w) = g.merged();
            segments.push(Segment::Image { h, w });
        } else {
            segments.push(Segment::Text(j - i));
        }
        i = j;
    }
    if next.next().is_some() {
        return Err(Error("prompt: more images than image pads".into()));
    }
    Ok(segment_positions(&segments))
}

/// The position (all three axes) of the token at sequence index `index` after the prompt.
pub fn decode_position(index: usize, rope_delta: i32) -> i32 {
    index as i32 + rope_delta
}

/// Rotary pairs of the language model's full-attention layers (64 rotated values of 256).
pub const MROPE_PAIRS: usize = 32;

/// The angle of each of the 32 rotary pairs for a token at (t, h, w): pair `k` takes the position of axis `k % 3`
/// (0 time, 1 height, 2 width) times its frequency `theta^(-2k / 64)`. With the sections [11, 11, 10] of the model
/// this is `mrope_interleaved`: the pairs 0, 3, 6, ... are time, 1, 4, ... height and 2, 5, ... width.
pub fn mrope_angles(pos: [i32; 3], theta: f32) -> [f32; MROPE_PAIRS] {
    let mut out = [0f32; MROPE_PAIRS];
    for (k, a) in out.iter_mut().enumerate() {
        let inv = 1.0 / theta.powf((2 * k) as f32 / (2 * MROPE_PAIRS) as f32);
        *a = pos[k % 3] as f32 * inv;
    }
    out
}

/// One image's run of pads: it starts at sequence index `start` and has `grid.pads()` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    pub grid: Grid,
}

impl ImageSpan {
    pub fn end(&self) -> usize {
        self.start + self.grid.pads()
    }
}

/// The images of a sequence in order of position.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageSpans(Vec<ImageSpan>);

impl ImageSpans {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn spans(&self) -> &[ImageSpan] {
        &self.0
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Adds an image whose pads start at `start` (after every earlier one).
    pub fn push(&mut self, start: usize, grid: Grid) {
        assert!(self.0.last().is_none_or(|l| l.end() <= start), "image spans overlap");
        self.0.push(ImageSpan { start, grid });
    }

    /// The sequence cut back to its first `len` tokens: the images that start at or after `len` go. An image cut in
    /// the middle stays (its pads go on from where they were cut).
    pub fn truncate(&mut self, len: usize) {
        self.0.retain(|s| s.start < len);
    }

    /// Position (time, height, width) of the token at sequence index `i`.
    pub fn triple(&self, i: usize) -> [i32; 3] {
        let mut delta = 0i32;
        for s in &self.0 {
            if i < s.start {
                break;
            }
            let (hm, wm) = s.grid.merged();
            if i < s.end() {
                let (j, cur) = (i - s.start, (s.start as i32) + delta);
                return [cur, cur + (j / wm) as i32, cur + (j % wm) as i32];
            }
            delta += hm.max(wm) as i32 - s.grid.pads() as i32;
        }
        [i as i32 + delta; 3]
    }

    /// The position of a text token at index `i` (after every image that started before it): `i + delta(i)`.
    pub fn delta(&self, i: usize) -> i32 {
        self.triple(i)[0] - i as i32
    }

    /// `out[3 r ..]` = the triple of index `first + r * step` for `n` rows.
    pub fn fill(&self, first: usize, step: usize, n: usize, out: &mut [i32]) {
        for r in 0..n {
            out[3 * r..3 * r + 3].copy_from_slice(&self.triple(first + r * step));
        }
    }

    /// Bytes for a saved sequence: count, then (start, rows, columns) as little-endian u64.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = (self.0.len() as u64).to_le_bytes().to_vec();
        for s in &self.0 {
            for v in [s.start, s.grid.h, s.grid.w] {
                b.extend((v as u64).to_le_bytes());
            }
        }
        b
    }

    /// Reads [`Self::to_bytes`]; None when the bytes are not a list of spans in order.
    pub fn from_bytes(b: &[u8]) -> Option<ImageSpans> {
        let word = |i: usize| b.get(8 * i..8 * i + 8).map(|w| u64::from_le_bytes(w.try_into().unwrap()) as usize);
        let n = word(0)?;
        if n.checked_mul(24).and_then(|x| x.checked_add(8)) != Some(b.len()) {
            return None;
        }
        let mut out = ImageSpans::default();
        for k in 0..n {
            let (start, h, w) = (word(1 + 3 * k)?, word(2 + 3 * k)?, word(3 + 3 * k)?);
            if h == 0
                || w == 0
                || !h.is_multiple_of(2)
                || !w.is_multiple_of(2)
                || out.0.last().is_some_and(|l| l.end() > start)
            {
                return None;
            }
            out.0.push(ImageSpan { start, grid: Grid { h, w } });
        }
        Some(out)
    }
}

impl ImageSpans {
    /// Registers the images of a prompt `ids` that continues the sequence at index `pos`: every run of [`IMAGE_PAD`]
    /// is one image, in order; `images[i]` is its grid and the ordinal of the pad its run starts with (0, except for a
    /// first run that continues an image the sequence already holds: a prefix cut inside the image). Returns the
    /// sequence index of each image's first pad. Spans at or after `pos` are dropped first (left over from a start
    /// that did not finish); nothing else changes on an error.
    pub fn add_prompt(&mut self, pos: usize, ids: &[u32], images: &[(Grid, usize)]) -> Result<Vec<usize>> {
        self.truncate(pos);
        let mut starts = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            if ids[i] != IMAGE_PAD {
                i += 1;
                continue;
            }
            let j = ids[i..].iter().position(|&t| t != IMAGE_PAD).map_or(ids.len(), |n| i + n);
            let (g, first) = images.get(starts.len()).ok_or_else(|| Error("more image pads than images".into()))?;
            if g.pads() != j - i + first {
                return Err(Error(format!("an image of {} pads is given {} pad tokens", g.pads(), j - i + first)));
            }
            starts.push(pos + i - first);
            i = j;
        }
        if starts.len() != images.len() {
            return Err(Error(format!("{} images for {} runs of pads", images.len(), starts.len())));
        }
        for (s, (g, first)) in starts.iter().zip(images) {
            // (an image the sequence holds already, cut inside, is not added again)
            if *first == 0 || self.0.last().is_none_or(|l| l.start != *s) {
                self.push(*s, *g);
            }
        }
        Ok(starts)
    }
}

/// Runs of 1 to 4 tokens at the end of a prefill run as decode steps, which cannot take image rows. The chunks (start,
/// length) of a segment of `len` tokens in chunks of at most `rows`, and where the decode-step tail starts; `last_pad`
/// is the index of the last token that is an image pad. A tail that would hold a pad is avoided by making the chunk
/// before it shorter so that the last chunk has 5 rows (a segment of 4 tokens or fewer with a pad keeps its tail:
/// [`keep_stops`] sees to it that none exists).
pub fn plan_chunks(len: usize, rows: usize, last_pad: Option<usize>) -> (Vec<(usize, usize)>, usize) {
    let mut chunks = Vec::new();
    let mut done = 0;
    while rows > 0 && len - done > 4 {
        let n = (len - done).min(rows);
        chunks.push((done, n));
        done += n;
    }
    if done < len && last_pad.is_some_and(|p| p >= done) {
        if let Some((c0, n)) = chunks.pop() {
            let m = n + (len - done);
            if m <= rows {
                chunks.push((c0, m));
            } else {
                chunks.push((c0, m - 5));
                chunks.push((c0 + m - 5, 5));
            }
            done = len;
        }
    }
    (chunks, done)
}

/// The checkpoint stops (prompt indices, ascending) to keep for a prompt of `n` tokens whose image pads are the index
/// ranges `pads`: a segment of 4 tokens or fewer with a pad would run as decode steps, so one of its stops goes.
pub fn keep_stops(stops: &[usize], n: usize, pads: &[(usize, usize)]) -> Vec<usize> {
    let mut kept = stops.to_vec();
    let has_pad = |a: usize, b: usize| pads.iter().any(|&(s, e)| s < b && e > a);
    loop {
        let bounds: Vec<usize> = std::iter::once(0).chain(kept.iter().copied()).chain([n]).collect();
        let bad = bounds.windows(2).position(|w| w[1] - w[0] <= 4 && has_pad(w[0], w[1]));
        match bad {
            // the stop that starts the segment goes (else the one that ends it)
            Some(i) if i > 0 => {
                kept.remove(i - 1);
            }
            Some(_) if !kept.is_empty() => {
                kept.remove(0);
            }
            _ => return kept,
        }
    }
}

/// Whether an image's rows, `rows` of them from index `start`, are due at one of `pos .. pos + s` (never when `s` is 0,
/// also with `pos` inside the image: a chunk may end there).
pub fn rows_in(start: usize, rows: usize, pos: usize, s: usize) -> bool {
    s > 0 && start < pos + s && start + rows > pos
}

/// Where the chunk of at most `rows` tokens from `at` ends in a prompt of `n` tokens: at the next of `stops`
/// (ascending), and 5 tokens before that stop or the end when it would leave 1 to 4 tokens with an image pad (`pads`:
/// index ranges), which would run as decode steps. With images `rows` counts as at least 9, or no such cut exists.
pub fn chunk_end(at: usize, rows: usize, n: usize, stops: &[usize], pads: &[(usize, usize)]) -> usize {
    let rows = if pads.is_empty() { rows } else { rows.max(9) };
    let goal = stops.iter().copied().find(|&p| p > at && p < n).unwrap_or(n);
    let cap = (at + rows).min(goal);
    let rest = goal - cap;
    if rest <= 4 && goal > at + 5 && pads.iter().any(|&(s, e)| rows_in(s, e - s, cap, rest)) {
        return goal - 5;
    }
    cap
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cancelled or failed start leaves images at or after the sequence's end: the next prompt must not see them
    /// (it would get an image's delta for text, or an overlap panic for another image at the same place).
    #[test]
    fn a_stale_image_list_is_cut_when_the_next_prompt_is_added() {
        let g = Grid { h: 4, w: 4 };
        let mut ids = vec![1u32; 3];
        ids.extend(vec![IMAGE_PAD; 4]);
        ids.extend([2, 3]);
        let mut spans = ImageSpans::default();
        assert_eq!(spans.add_prompt(0, &ids, &[(g, 0)]).unwrap(), vec![3]);
        // cancelled during the prefill: the sequence holds 5 tokens; a prompt from there has another image
        let more = [vec![IMAGE_PAD; 4], vec![7, 7]].concat();
        let mut fresh = ImageSpans::default();
        assert_eq!(fresh.add_prompt(0, &ids[..3], &[]).unwrap(), Vec::<usize>::new());
        let a = spans.add_prompt(3, &more, &[(g, 0)]).unwrap();
        let b = fresh.add_prompt(3, &more, &[(g, 0)]).unwrap();
        assert_eq!((a, spans.clone()), (b, fresh.clone()));
        // text from there: no image, no delta
        let mut spans = ImageSpans::default();
        spans.add_prompt(0, &ids, &[(g, 0)]).unwrap();
        spans.add_prompt(3, &[5, 6], &[]).unwrap();
        assert!(spans.is_empty());
        assert_eq!(spans.delta(5), 0);
        // an image cut in the middle stays and its rest continues
        let mut spans = ImageSpans::default();
        spans.add_prompt(0, &ids, &[(g, 0)]).unwrap();
        let rest = [vec![IMAGE_PAD; 2], vec![2, 3]].concat();
        assert_eq!(spans.add_prompt(5, &rest, &[(g, 2)]).unwrap(), vec![3]);
        assert_eq!(spans.spans().len(), 1);
    }

    #[test]
    fn chunks_never_leave_a_pad_in_the_tail() {
        for rows in [16usize, 64] {
            for len in 1..=3 * rows + 6 {
                for pad in [None, Some(len - 1), Some(len.saturating_sub(3)), Some(0)] {
                    let (chunks, done) = plan_chunks(len, rows, pad);
                    // the chunks are contiguous, of at most `rows`, and end where the tail begins
                    let mut at = 0;
                    for &(c0, n) in &chunks {
                        assert_eq!(c0, at);
                        assert!(n >= 1 && n <= rows, "len {len} rows {rows}: {chunks:?}");
                        at += n;
                    }
                    assert_eq!(at, done);
                    assert!(len - done <= 4);
                    if let (Some(p), true) = (pad, len > 4) {
                        assert!(
                            p < done || done == len || chunks.is_empty(),
                            "len {len} rows {rows} pad {p}: {chunks:?}"
                        );
                    }
                    if len > 4 {
                        // every chunk but possibly none is more than 4 rows unless it is the standard last one
                        assert!(chunks.iter().all(|c| c.1 > 4), "len {len} rows {rows}: {chunks:?}");
                    }
                }
            }
        }
        // the plain split is unchanged without a pad in the tail
        assert_eq!(plan_chunks(70, 32, None), (vec![(0, 32), (32, 32), (64, 6)], 70));
        assert_eq!(plan_chunks(66, 32, None), (vec![(0, 32), (32, 32)], 64));
        // 2 chunks + 2 tokens, a pad in the last two: the last chunk is shorter, the one after takes 5 rows
        assert_eq!(plan_chunks(66, 32, Some(65)), (vec![(0, 32), (32, 29), (61, 5)], 66));
        assert_eq!(plan_chunks(34, 32, Some(33)), (vec![(0, 29), (29, 5)], 34));
        // a chunk and its tail that fit one chunk are one chunk
        assert_eq!(plan_chunks(34, 64, Some(33)), (vec![(0, 34)], 34));
        assert_eq!(plan_chunks(3, 32, Some(1)), (vec![], 0));
    }

    /// Every way to cut a prompt with two images: chunk by chunk and in one go, with a stop anywhere (also inside an
    /// image). No pad is left to a decode step, every stop is met.
    #[test]
    fn no_cut_leaves_a_pad_to_a_decode_step() {
        let pads = [(23usize, 61usize), (63, 90)];
        let in_pads = |a: usize, s: usize| pads.iter().any(|&(p, e)| rows_in(p, e - p, a, s));
        for n in 90..=100 {
            for stop in 1..n {
                let stops = keep_stops(&[stop], n, &pads);
                for rows in [1usize, 8, 9, 16, 17, 32, 200] {
                    let (mut at, mut met) = (0, 0);
                    while at < n {
                        let end = chunk_end(at, rows, n, &stops, &pads);
                        assert!(end > at && end - at <= rows.max(9), "n {n} stop {stop} rows {rows}: {at} to {end}");
                        let last_pad = (at..end).rev().find(|&i| in_pads(i, 1)).map(|i| i - at);
                        let (_, done) = plan_chunks(end - at, rows.max(9), last_pad);
                        assert!(!in_pads(at + done, end - at - done), "n {n} stop {stop} rows {rows}: {at} to {end}");
                        met += usize::from(stops.contains(&end));
                        at = end;
                    }
                    assert_eq!(met, stops.len(), "n {n} stop {stop} rows {rows}");
                }
            }
        }
        // a chunk that ends inside an image leaves nothing
        assert!(!rows_in(10, 10, 15, 0));
        assert!(rows_in(10, 10, 19, 1) && !rows_in(10, 10, 20, 1) && !rows_in(10, 10, 9, 1));
    }

    #[test]
    fn stops_that_would_isolate_a_pad_are_dropped() {
        let pads = [(10usize, 20usize)];
        assert_eq!(keep_stops(&[8, 30], 40, &pads), vec![8, 30]);
        // a segment [8, 12) of 4 tokens holds pads: the stop that starts it goes
        assert_eq!(keep_stops(&[8, 12, 30], 40, &pads), vec![12, 30]);
        // the last segment [18, 22) too
        assert_eq!(keep_stops(&[18], 22, &pads), Vec::<usize>::new());
        // no pad in a short segment: kept
        assert_eq!(keep_stops(&[2, 5], 40, &pads), vec![2, 5]);
    }
    use crate::model::IMAGE_PAD;

    #[test]
    fn positions_equal_the_prompt_positions() {
        let (g1, g2) = (Grid { h: 4, w: 6 }, Grid { h: 8, w: 2 });
        let mut ids = vec![1u32; 5];
        let s1 = ids.len();
        ids.extend(vec![IMAGE_PAD; g1.pads()]);
        ids.extend([2, 3, 4]);
        let s2 = ids.len();
        ids.extend(vec![IMAGE_PAD; g2.pads()]);
        ids.extend([9; 7]);
        let want = prompt_positions(&ids, &[g1, g2]).unwrap();
        let mut spans = ImageSpans::default();
        spans.push(s1, g1);
        spans.push(s2, g2);
        for (i, w) in want.pos.iter().enumerate() {
            assert_eq!(spans.triple(i), *w, "index {i}");
        }
        assert_eq!(spans.delta(ids.len()), want.rope_delta);
        let mut cut = spans.clone();
        cut.truncate(s2);
        assert_eq!(cut.spans().len(), 1);
        assert_eq!(ImageSpans::from_bytes(&spans.to_bytes()), Some(spans));
        assert_eq!(ImageSpans::from_bytes(&[1, 0, 0]), None);
    }

    #[test]
    fn two_images_between_text_follow_the_written_rule() {
        // text 3, image 1 (2 x 3 pads), text 2, image 2 (4 x 2 pads), text 3; the numbers were written down by hand
        // from the rule (text: all axes the running position; pads: (s, s + row, s + column); text after an image
        // goes on from s + the larger of rows and columns)
        let want: [[i32; 3]; 22] = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [3, 3, 4],
            [3, 3, 5],
            [3, 4, 3],
            [3, 4, 4],
            [3, 4, 5],
            [6, 6, 6],
            [7, 7, 7],
            [8, 8, 8],
            [8, 8, 9],
            [8, 9, 8],
            [8, 9, 9],
            [8, 10, 8],
            [8, 10, 9],
            [8, 11, 8],
            [8, 11, 9],
            [12, 12, 12],
            [13, 13, 13],
            [14, 14, 14],
        ];
        let (g1, g2) = (Grid { h: 4, w: 6 }, Grid { h: 8, w: 4 });
        let mut ids = vec![1u32; 3];
        ids.extend(vec![IMAGE_PAD; 6]);
        ids.extend([2, 2]);
        ids.extend(vec![IMAGE_PAD; 8]);
        ids.extend([3, 3, 3]);
        let got = prompt_positions(&ids, &[g1, g2]).unwrap();
        assert_eq!(got.pos, want);
        assert_eq!(got.rope_delta, -7);
        let mut spans = ImageSpans::default();
        spans.push(3, g1);
        spans.push(11, g2);
        for (i, w) in want.iter().enumerate() {
            assert_eq!(spans.triple(i), *w, "index {i}");
        }
        assert_eq!(spans.delta(ids.len()), -7);
    }

    #[test]
    fn no_images_means_the_index() {
        let s = ImageSpans::default();
        assert_eq!(s.triple(7), [7, 7, 7]);
        assert_eq!(s.delta(100), 0);
    }
}
