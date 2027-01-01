//! Saved states of the Muse engine in host memory: the snapshot after a prompt's prefill (`From::Snap` continues from it)
//! and the named slots of the prefix cache. A state is the tokens, the sliding layers' rings and the draft's context ring
//! (positional rings: generation after the state overwrites them), and for a slot also the global layers' rows of its
//! positions (a snapshot's stay in the cache: nothing before its end is written while it is in use).
use micrinf_engine_common::model::muse as m;

use crate::cuda::{copy_d2h, copy_h2d};
use crate::muse::engine::Engine;
use crate::util::{Error, Result};

pub struct Saved {
    pub tokens: Vec<u32>,
    rings: Vec<u8>,
    globals: Option<Vec<u8>>,
}

/// The device ranges of the rings: (address, bytes), the target's sliding layers then the draft's.
fn ring_ranges(e: &Engine) -> Vec<(u64, usize)> {
    let mut v = Vec::new();
    for kv in e.md.kv.iter().filter(|k| !k.int8) {
        let n = m::NKV * kv.slots * m::HD * 2;
        v.push((kv.k, n));
        v.push((kv.v, n));
    }
    if let Some(d) = &e.draft {
        v.extend(d.rings());
    }
    v
}

/// The device ranges of the global rows of positions 0 .. len: per global layer and KV head, K and V rows, then their
/// scales.
fn global_ranges(e: &Engine, len: usize) -> Vec<(u64, usize)> {
    let mut v = Vec::new();
    for kv in e.md.kv.iter().filter(|k| k.int8) {
        for h in 0..m::NKV {
            let row0 = (h * kv.slots) as u64;
            v.push((kv.k + row0 * m::HD as u64, len * m::HD));
            v.push((kv.v + row0 * m::HD as u64, len * m::HD));
            v.push((kv.ks + row0 * 2, len * 2));
            v.push((kv.vs + row0 * 2, len * 2));
        }
    }
    v
}

fn gather(ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
    let mut out = vec![0u8; ranges.iter().map(|r| r.1).sum()];
    let mut at = 0;
    for &(p, n) in ranges {
        copy_d2h(&mut out[at..at + n], p)?;
        at += n;
    }
    Ok(out)
}

fn scatter(ranges: &[(u64, usize)], data: &[u8]) -> Result<()> {
    if ranges.iter().map(|r| r.1).sum::<usize>() != data.len() {
        return Err(Error("a saved state of another layout".into()));
    }
    let mut at = 0;
    for &(p, n) in ranges {
        copy_h2d(p, &data[at..at + n])?;
        at += n;
    }
    Ok(())
}

impl Saved {
    /// The engine's state now (`globals`: also the global rows of its positions).
    pub fn take(e: &Engine, globals: bool) -> Result<Saved> {
        e.md.gpu.sync()?;
        let rings = gather(&ring_ranges(e))?;
        let globals = if globals { Some(gather(&global_ranges(e, e.len()))?) } else { None };
        Ok(Saved { tokens: e.tokens.clone(), rings, globals })
    }

    /// Puts the state back into the engine.
    pub fn put(&self, e: &mut Engine) -> Result<()> {
        if self.tokens.len() > e.capacity() {
            return Err(Error(format!(
                "a saved state of {} tokens does not fit the context of {}",
                self.tokens.len(),
                e.capacity()
            )));
        }
        e.md.gpu.sync()?;
        scatter(&ring_ranges(e), &self.rings)?;
        if let Some(g) = &self.globals {
            scatter(&global_ranges(e, self.tokens.len()), g)?;
        }
        e.tokens = self.tokens.clone();
        Ok(())
    }

    /// Host bytes it holds.
    pub fn bytes(&self) -> u64 {
        (self.rings.len() + self.globals.as_ref().map_or(0, Vec::len) + 4 * self.tokens.len()) as u64
    }
}
