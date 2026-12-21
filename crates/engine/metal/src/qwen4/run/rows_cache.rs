//! What the vision tower made of an image, kept by the image's digest (its file and the resize limits) so that a known
//! image is neither decoded nor run through the tower again. In memory only, with a limit in bytes; the least recently
//! used rows go first. The cache lives with the engine, which holds one model's tower: the rows depend on its weights,
//! so a cache is never shared between models.
use std::collections::HashMap;

/// The default limit: about 40 images of the largest size (1,536 rows x 2,048 x fp16).
pub const ROWS_CACHE_BYTES: usize = 256 << 20;

/// The limit in bytes: [`ROWS_CACHE_BYTES`], or `MICRINF_IMAGE_ROWS_MB` megabytes (0: nothing is kept).
pub fn limit() -> usize {
    std::env::var("MICRINF_IMAGE_ROWS_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(ROWS_CACHE_BYTES, |m| m << 20)
}

/// Digest -> value with a byte weight each; `get` marks the entry as recently used.
pub struct RowsCache<V> {
    map: HashMap<[u8; 32], (V, usize, u64)>,
    limit: usize,
    bytes: usize,
    clock: u64,
}

impl<V: Clone> RowsCache<V> {
    pub fn new(limit: usize) -> Self {
        RowsCache { map: HashMap::new(), limit, bytes: 0, clock: 0 }
    }

    /// The value for `key`, now the most recently used.
    pub fn get(&mut self, key: &[u8; 32]) -> Option<V> {
        self.clock += 1;
        let clock = self.clock;
        self.map.get_mut(key).map(|e| {
            e.2 = clock;
            e.0.clone()
        })
    }

    /// Keeps `value` (`bytes` big) under `key`; older entries go until the limit holds. A value above the limit is
    /// not kept.
    pub fn put(&mut self, key: [u8; 32], value: V, bytes: usize) {
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= old.1;
        }
        if bytes > self.limit {
            return;
        }
        while self.bytes + bytes > self.limit {
            let Some(oldest) = self.map.iter().min_by_key(|(_, e)| e.2).map(|(k, _)| *k) else { break };
            self.bytes -= self.map.remove(&oldest).map_or(0, |e| e.1);
        }
        self.clock += 1;
        self.map.insert(key, (value, bytes, self.clock));
        self.bytes += bytes;
    }

    /// Bytes held now.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Entries held now.
    pub fn images(&self) -> usize {
        self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(i: u8) -> [u8; 32] {
        [i; 32]
    }

    #[test]
    fn a_known_key_gives_its_value_and_an_unknown_one_none() {
        let mut c = RowsCache::new(100);
        c.put(k(1), "a", 10);
        assert_eq!(c.get(&k(1)), Some("a"));
        assert_eq!(c.get(&k(2)), None);
        // two images of the same size are two keys
        c.put(k(2), "b", 10);
        assert_eq!((c.get(&k(1)), c.get(&k(2)), c.bytes(), c.images()), (Some("a"), Some("b"), 20, 2));
    }

    #[test]
    fn the_limit_holds_and_the_least_recently_used_goes_first() {
        let mut c = RowsCache::new(30);
        for i in 1..=3 {
            c.put(k(i), i, 10);
        }
        assert_eq!(c.bytes(), 30);
        // 1 is used, so 2 is the oldest
        assert_eq!(c.get(&k(1)), Some(1));
        c.put(k(4), 4, 10);
        assert_eq!((c.get(&k(2)), c.get(&k(1)), c.get(&k(3)), c.get(&k(4))), (None, Some(1), Some(3), Some(4)));
        assert!(c.bytes() <= 30);
        // a bigger one pushes out two
        c.put(k(5), 5, 25);
        assert_eq!(c.images(), 1);
        assert_eq!(c.bytes(), 25);
        // above the limit: not kept, nothing else lost
        c.put(k(6), 6, 31);
        assert_eq!((c.get(&k(6)), c.get(&k(5))), (None, Some(5)));
    }

    #[test]
    fn the_same_key_again_replaces_and_counts_once() {
        let mut c = RowsCache::new(30);
        c.put(k(1), 1, 10);
        c.put(k(1), 2, 12);
        assert_eq!((c.get(&k(1)), c.bytes(), c.images()), (Some(2), 12, 1));
    }

    #[test]
    fn the_digest_is_the_key_so_other_limits_miss() {
        // (the server's digest has the limits in it: digest_of in the server's vision/prompt.rs)
        let mut c = RowsCache::new(100);
        c.put(k(1), 1, 10);
        assert_eq!(c.get(&k(9)), None);
    }
}
