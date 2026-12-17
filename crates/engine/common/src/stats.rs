// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Opt-in usage statistics (`micrinf serve --stats` or MICRINF_STATS=1; docs/server.md): n-gram lookups served from
//! RAM (resident rows) vs the SSD per phase and head, the demand of every touched n-gram row, and the MoE routing
//! selections per (layer, expert) and of the MTP head's router. No token ids and no text, but the touched n-gram rows
//! (hashes of token n-grams) can reveal which phrases occurred.
//!
//! The engine adds to one process-wide delta; the server drains it ([`take`]) and merges it into its files. Off (the
//! default), the hot paths test one relaxed atomic, and the router index buffers keep their single slot (see
//! [`on`]: per-layer slots are allocated only with stats on, so the recorded command lists are otherwise unchanged).
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

/// Routed experts per MoE layer.
pub const EXPERTS: usize = 256;
/// Experts selected per token.
pub const TOPK: usize = 8;

static ON: AtomicBool = AtomicBool::new(false);
static PHASE: AtomicU8 = AtomicU8::new(Phase::Decode as u8);
static DELTA: Mutex<Option<Delta>> = Mutex::new(None);

/// Turns collection on (before the engine is created: the buffer layout depends on it).
pub fn enable() {
    ON.store(true, Relaxed);
}

/// Whether collection is on.
#[inline]
pub fn on() -> bool {
    ON.load(Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill = 0,
    Decode = 1,
}

/// The phase the counts go to (decode unless inside [`prefill_scope`]).
pub fn phase() -> Phase {
    if PHASE.load(Relaxed) == 0 {
        Phase::Prefill
    } else {
        Phase::Decode
    }
}

/// Counts go to the prefill phase until the guard is dropped.
pub struct PhaseGuard(u8);

pub fn prefill_scope() -> PhaseGuard {
    PhaseGuard(PHASE.swap(Phase::Prefill as u8, Relaxed))
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        PHASE.store(self.0, Relaxed);
    }
}

/// Counts of one phase.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseCounts {
    /// tokens looked up in the n-gram table (MTP drafts in verify passes included)
    pub ngram_tokens: u64,
    /// row lookups per n-gram head served from RAM / read from the SSD (one pread each)
    pub ram: Vec<u64>,
    pub ssd: Vec<u64>,
    /// routing selections, layer * EXPERTS + expert (tokens kept in the context: rejected MTP drafts excluded)
    pub experts: Vec<u64>,
    /// routing selections of the MTP head's router (every draft row)
    pub mtp: Vec<u64>,
}

/// Counts since the last [`take`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Delta {
    /// [prefill, decode]
    pub phase: [PhaseCounts; 2],
    /// lookups per touched n-gram row id
    pub rows: HashMap<u32, u32>,
    /// rows of the n-gram table held in RAM (set when the engine loads)
    pub resident_rows: Option<u64>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        *self == Delta::default()
    }
}

fn add(v: &mut Vec<u64>, i: usize, n: u64) {
    if v.len() <= i {
        v.resize(i + 1, 0);
    }
    v[i] += n;
}

fn with<R>(f: impl FnOnce(&mut Delta) -> R) -> R {
    let mut g = DELTA.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Delta::default))
}

/// Drains the counts.
pub fn take() -> Delta {
    DELTA.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

pub fn set_resident_rows(n: u64) {
    with(|d| d.resident_rows = Some(n));
}

/// n-gram lookups of `tokens` tokens in the current phase: (head, row id, served from RAM) per row lookup.
pub fn ngram(tokens: usize, lookups: &[(u8, u32, bool)]) {
    let p = phase() as usize;
    with(|d| {
        let c = &mut d.phase[p];
        c.ngram_tokens += tokens as u64;
        for &(h, r, res) in lookups {
            add(if res { &mut c.ram } else { &mut c.ssd }, h as usize, 1);
            let n = d.rows.entry(r).or_insert(0);
            *n = n.saturating_add(1);
        }
    });
}

/// Router top-k indices of `rows` tokens in `layers` layers in the current phase: layer l's row r at
/// `idx[l * stride + r * TOPK ..][..TOPK]`.
pub fn experts(idx: &[i32], layers: usize, stride: usize, rows: usize) {
    let p = phase() as usize;
    with(|d| {
        let c = &mut d.phase[p];
        for l in 0..layers {
            for &e in &idx[l * stride..l * stride + rows * TOPK] {
                if (0..EXPERTS as i32).contains(&e) {
                    add(&mut c.experts, l * EXPERTS + e as usize, 1);
                }
            }
        }
    });
}

/// Router top-k indices of the MTP head (rows * TOPK).
pub fn mtp_experts(idx: &[i32]) {
    let p = phase() as usize;
    with(|d| {
        for &e in idx {
            if (0..EXPERTS as i32).contains(&e) {
                add(&mut d.phase[p].mtp, e as usize, 1);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test touches the process-wide delta (tests run in parallel threads).
    #[test]
    fn counts_and_phases() {
        let _ = take();
        assert!(take().is_empty());
        set_resident_rows(10);
        ngram(2, &[(0, 5, true), (1, 70, false), (0, 5, true), (15, 70, false)]);
        {
            let _g = prefill_scope();
            assert_eq!(phase(), Phase::Prefill);
            // 2 layers, stride 3 rows, 2 rows used
            let mut idx = vec![-1i32; 2 * 3 * TOPK];
            idx[..16].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 255]);
            idx[24..40].fill(3);
            experts(&idx, 2, 3 * TOPK, 2);
            ngram(1, &[(2, 7, false)]);
        }
        assert_eq!(phase(), Phase::Decode);
        mtp_experts(&[1, 1, 2]);
        let d = take();
        assert_eq!(d.resident_rows, Some(10));
        let (pf, dc) = (&d.phase[0], &d.phase[1]);
        assert_eq!((dc.ngram_tokens, pf.ngram_tokens), (2, 1));
        assert_eq!(dc.ram, vec![2]);
        assert_eq!(dc.ssd[1] + dc.ssd[15], 2);
        assert_eq!(pf.ssd, vec![0, 0, 1]);
        assert_eq!(d.rows, HashMap::from([(5, 2), (70, 2), (7, 1)]));
        assert_eq!(pf.experts[0], 2);
        assert_eq!(pf.experts[255], 1);
        assert_eq!(pf.experts[EXPERTS + 3], 16);
        assert_eq!(pf.experts.iter().sum::<u64>(), 32);
        assert!(dc.experts.is_empty());
        assert_eq!(dc.mtp, vec![0, 2, 1]);
        assert!(take().is_empty());
    }
}
