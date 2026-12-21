//! The points of a conversation that can be returned to, and the one rule that keeps them true.
//!
//! A mark holds the sliding layers' rings and the length; the global layers' rows below the length stay in the live
//! cache. So a mark is only as good as those rows: the moment a pass writes global rows below a mark's length (a new
//! conversation, a regeneration from an earlier point), the mark is wrong. [`Marks::forget_after`] is that rule, and
//! the engine calls it before every pass that starts at a position ([`crate::muse::engine::Engine::generate`]); a mark
//! that was dropped is not there to be asked for, so a restore of it is refused ("no such checkpoint"), never silently
//! wrong. Whatever replaces the whole cache (loading a slot) clears every mark ([`Marks::clear`]).
use std::collections::HashMap;

/// Marks by name, and the snapshot of the last prompt; `T` is what a mark keeps besides its length.
pub struct Marks<T> {
    snap: Option<(usize, T)>,
    named: HashMap<String, (usize, T)>,
}

impl<T> Default for Marks<T> {
    fn default() -> Self {
        Marks { snap: None, named: HashMap::new() }
    }
}

impl<T> Marks<T> {
    pub fn snap(&self) -> Option<&(usize, T)> {
        self.snap.as_ref()
    }

    pub fn take_snap(&mut self) -> Option<(usize, T)> {
        self.snap.take()
    }

    pub fn set_snap(&mut self, len: usize, t: T) {
        self.snap = Some((len, t));
    }

    pub fn get(&self, name: &str) -> Option<&(usize, T)> {
        self.named.get(name)
    }

    pub fn insert(&mut self, name: &str, len: usize, t: T) -> Option<(usize, T)> {
        self.named.insert(name.to_string(), (len, t))
    }

    pub fn remove(&mut self, name: &str) -> Option<(usize, T)> {
        self.named.remove(name)
    }

    /// The next pass writes the global rows from `pos`: every mark above it is gone.
    pub fn forget_after(&mut self, pos: usize) {
        if self.snap.as_ref().is_some_and(|m| m.0 > pos) {
            self.snap = None;
        }
        self.named.retain(|_, m| m.0 <= pos);
    }

    /// The whole cache was replaced: no mark of the old one is true.
    pub fn clear(&mut self) {
        self.snap = None;
        self.named.clear();
    }

    /// The most rows any mark that fits `capacity` holds (0 without marks): the rows of the global layers a resize must carry over.
    pub fn longest_within(&self, capacity: usize) -> usize {
        let snap = self.snap.iter().map(|m| m.0);
        snap.chain(self.named.values().map(|m| m.0)).filter(|&l| l <= capacity).max().unwrap_or(0)
    }

    /// Drops the marks that hold more rows than `capacity`; their names (the snapshot is not named).
    pub fn shrink(&mut self, capacity: usize) -> Vec<String> {
        if self.snap.as_ref().is_some_and(|m| m.0 > capacity) {
            self.snap = None;
        }
        let gone: Vec<String> = self.named.iter().filter(|(_, m)| m.0 > capacity).map(|(n, _)| n.clone()).collect();
        gone.iter().for_each(|n| {
            self.named.remove(n);
        });
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another conversation (or an earlier branch of this one) writing rows below a mark takes the mark away; marks at or
    /// below the write stay; a whole replacement takes all.
    #[test]
    fn a_mark_whose_rows_were_overwritten_is_gone() {
        let mut m: Marks<()> = Marks::default();
        m.set_snap(900, ());
        for (n, len) in [("a", 100), ("b", 500), ("c", 900)] {
            m.insert(n, len, ());
        }
        // a pass from row 500 (regenerating after checkpoint b): c and the snapshot hold rows it rewrites
        m.forget_after(500);
        assert!(m.get("a").is_some() && m.get("b").is_some(), "at or below the write stay");
        assert!(m.get("c").is_none() && m.snap().is_none(), "above it are refused");
        // a new conversation from row 0
        m.forget_after(0);
        assert!(m.get("a").is_none() && m.get("b").is_none());
        // a loaded slot replaces the cache
        m.insert("d", 10, ());
        m.clear();
        assert!(m.get("d").is_none());
        // a smaller cache
        m.insert("e", 4096, ());
        m.insert("f", 100, ());
        assert_eq!(m.longest_within(8192), 4096, "the rows a resize carries over");
        assert_eq!(m.longest_within(2048), 100);
        assert_eq!(m.shrink(2048), ["e"]);
        assert!(m.get("f").is_some());
    }
}
