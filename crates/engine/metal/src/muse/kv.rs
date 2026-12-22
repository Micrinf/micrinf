//! The KV caches: a ring of `window + chunk` slots for each sliding-window layer, a linear cache of `capacity`
//! positions for each global layer. bf16, `[kv_head][slot][head_dim]`; the global layers of the 2.5-bit edition hold INT8
//! rows: 128 signed bytes per (kv head, slot) and one fp16 scale (`fp16(max(amax / 127, 2^-24))`, codes
//! `rtne(x / scale)` clamped to +-127, the way the edition's quality was measured).
use crate::device::gpu::{Buffer, Gpu};
use micrinf_engine_common::Result;

use crate::muse::config::MuseConfig;

/// Most tokens of one prefill call (the size of the scratch buffers and the ring's slack).
pub const CHUNK: usize = 2048;

/// How the rows of the global layers are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf16,
    /// one scale per (kv head, slot) row
    Int8,
}

impl From<crate::kv::KvCache> for KvMode {
    fn from(cache: crate::kv::KvCache) -> Self {
        match cache {
            crate::kv::KvCache::Int8 => Self::Int8,
            crate::kv::KvCache::F16 => Self::Bf16,
        }
    }
}

#[test]
fn global_cache_format() {
    use crate::kv::KvCache;
    assert_eq!(KvMode::from(KvCache::default()), KvMode::Int8);
    assert_eq!(KvMode::from(KvCache::F16), KvMode::Bf16);
}

impl KvMode {
    /// Bits of the attention kernels' `flags`: 8 = INT8 rows.
    pub fn flags(self) -> u32 {
        match self {
            KvMode::Bf16 => 0,
            KvMode::Int8 => 8,
        }
    }
}

#[derive(Clone)]
pub struct LayerKv {
    /// bf16 rows, or the INT8 codes
    pub k: Buffer,
    pub v: Buffer,
    pub slots: usize,
    /// the fp16 scales of the K and V rows of the INT8 layers: `[0]` and `[2]` (`[kv_head][slot]`); `[1]` and `[3]` are
    /// placeholders the kernels never read
    pub scales: Option<[Buffer; 4]>,
}

pub struct Kv {
    pub layers: Vec<LayerKv>,
    pub capacity: usize,
    /// positions already in the caches
    pub len: usize,
}

impl Kv {
    pub fn new(gpu: &Gpu, c: &MuseConfig, capacity: usize, mode: KvMode) -> Result<Kv> {
        Self::allocate(gpu, c, capacity, mode, None)
    }

    /// A cache that holds no rows and no memory (a sequence of several that has none yet, or gave its rows back).
    pub fn empty() -> Kv {
        Kv { layers: Vec::new(), capacity: 0, len: 0 }
    }

    /// Whether the cache has buffers (see [`Kv::empty`]).
    pub fn allocated(&self) -> bool {
        !self.layers.is_empty()
    }

    fn allocate(gpu: &Gpu, c: &MuseConfig, capacity: usize, mode: KvMode, reuse: Option<&Kv>) -> Result<Kv> {
        let capacity = capacity.next_multiple_of(CHUNK);
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            if let Some(old) = reuse.filter(|_| c.sliding[i]) {
                layers.push(old.layers[i].clone());
                continue;
            }
            let slots = if c.sliding[i] { c.window + CHUNK } else { capacity };
            if mode == KvMode::Int8 && !c.sliding[i] {
                // scales[0], [2]: the fp16 scale of each K / V row; [1], [3] are never read
                let rows = c.kv_heads * slots;
                let one = || gpu.buffer(rows * 2);
                layers.push(LayerKv {
                    k: gpu.buffer(rows * c.head_dim)?,
                    v: gpu.buffer(rows * c.head_dim)?,
                    slots,
                    scales: Some([one()?, gpu.buffer(16)?, one()?, gpu.buffer(16)?]),
                });
                continue;
            }
            let bytes = c.kv_heads * slots * c.head_dim * 2;
            layers.push(LayerKv { k: gpu.buffer(bytes)?, v: gpu.buffer(bytes)?, slots, scales: None });
        }
        Ok(Kv { layers, capacity, len: 0 })
    }

    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.k.len() + l.scales.as_ref().map_or(0, |s| (s[0].len() + s[1].len()) / 2 * 2)) * 2)
            .sum()
    }
}

impl Kv {
    /// Makes this cache a copy of `src` (same shape).
    pub fn copy_from(&mut self, gpu: &Gpu, src: &Kv) -> Result<()> {
        use crate::device::gpu::Arg;
        let mut copies = Vec::new();
        for (d, s) in self.layers.iter().zip(&src.layers) {
            copies.push((Arg::from(&s.k), Arg::from(&d.k), s.k.len()));
            copies.push((Arg::from(&s.v), Arg::from(&d.v), s.v.len()));
            if let (Some(ss), Some(ds)) = (&s.scales, &d.scales) {
                for (a, b) in ss.iter().zip(ds) {
                    copies.push((Arg::from(a), Arg::from(b), a.len()));
                }
            }
        }
        gpu.copy(&copies)?;
        self.len = src.len;
        Ok(())
    }

    /// Moves the rows `pos0 + path[d]` to `pos0 + d` (`path` ascending, `path[d] >= d`: no row is overwritten before it is read).
    /// The GPU must be idle.
    pub fn keep_path(&mut self, pos0: usize, path: &[usize], kv_heads: usize) {
        let moves: Vec<_> =
            path.iter().enumerate().filter(|(d, r)| d != *r).map(|(d, &r)| (pos0 + r, pos0 + d)).collect();
        if moves.is_empty() {
            return;
        }
        for l in &self.layers {
            let rows = kv_heads * l.slots;
            let mut bufs = vec![&l.k, &l.v];
            // (the offsets of INT8 rows are placeholders)
            bufs.extend(l.scales.iter().flatten().filter(|b| b.len() >= rows));
            for b in bufs {
                let w = b.len() / rows;
                // SAFETY: the GPU is idle (the caller's contract); no other view of the buffer
                let bytes = unsafe { b.as_mut_slice::<u8>() };
                for &(from, to) in &moves {
                    for h in 0..kv_heads {
                        let at = |p: usize| (h * l.slots + p % l.slots) * w;
                        bytes.copy_within(at(from)..at(from) + w, at(to));
                    }
                }
            }
        }
    }
}

/// The sliding-window layers' rings at one moment: with the length, what a checkpoint of the conversation needs besides
/// the global layers' rows (those stay in the cache: a row below the checkpoint is never rewritten while the
/// checkpoint is kept, [`crate::muse::engine::Engine`]). A ring holds the last `window + CHUNK` positions, so a
/// checkpoint can be restored whenever the cache still holds the global rows below its length.
pub struct Rings {
    /// (layer, copy of its K, copy of its V): the slots in use of each kv head, packed
    layers: Vec<(usize, Buffer, Buffer)>,
    /// the length they were saved at
    len: usize,
    /// bytes of the slots in use (the buffers may be larger: they are reused)
    held: usize,
}

impl Rings {
    /// Host bytes of the copies.
    pub fn bytes(&self) -> usize {
        self.held
    }
}

impl Kv {
    /// Copies the sliding layers' rings, only the slots in use (`min(len, slots)` of each kv head, packed `[kv_head][slot]`: a
    /// short conversation costs a few MB, not the rings' 160); `into` (an older copy of this cache's rings) gives its buffers
    /// back when they are large enough.
    pub fn save_rings(&self, gpu: &Gpu, c: &MuseConfig, into: Option<Rings>) -> Result<Rings> {
        use crate::device::gpu::Arg;
        let mut old = into.map(|r| r.layers).unwrap_or_default().into_iter();
        let mut layers = Vec::new();
        let mut copies = Vec::new();
        let mut held = 0;
        for (i, l) in self.layers.iter().enumerate().filter(|(i, _)| c.sliding[*i]) {
            let used = self.len.min(l.slots);
            let w = l.k.len() / (c.kv_heads * l.slots);
            let need = (c.kv_heads * used * w).max(16);
            let (k, v) = match old.next() {
                Some((_, k, v)) if k.len() >= need && v.len() >= need => (k, v),
                _ => (gpu.buffer(need)?, gpu.buffer(need)?),
            };
            held += 2 * c.kv_heads * used * w;
            layers.push((i, k, v));
        }
        for (i, k, v) in &layers {
            let l = &self.layers[*i];
            let w = l.k.len() / (c.kv_heads * l.slots);
            let n = self.len.min(l.slots) * w;
            if n == 0 {
                continue;
            }
            for h in 0..c.kv_heads {
                let at = Arg { buf: &l.k, offset: h * l.slots * w };
                copies.push((at, Arg { buf: k, offset: h * n }, n));
                let at = Arg { buf: &l.v, offset: h * l.slots * w };
                copies.push((at, Arg { buf: v, offset: h * n }, n));
            }
        }
        gpu.copy(&copies)?;
        Ok(Rings { layers, len: self.len, held })
    }

    /// Puts the rings saved by [`Kv::save_rings`] back.
    pub fn restore_rings(&mut self, gpu: &Gpu, c: &MuseConfig, r: &Rings) -> Result<()> {
        use crate::device::gpu::Arg;
        let mut copies = Vec::new();
        for (i, k, v) in &r.layers {
            let l = &self.layers[*i];
            let w = l.k.len() / (c.kv_heads * l.slots);
            let n = r.len.min(l.slots) * w;
            if n == 0 {
                continue;
            }
            for h in 0..c.kv_heads {
                copies.push((Arg { buf: k, offset: h * n }, Arg { buf: &l.k, offset: h * l.slots * w }, n));
                copies.push((Arg { buf: v, offset: h * n }, Arg { buf: &l.v, offset: h * l.slots * w }, n));
            }
        }
        gpu.copy(&copies)?;
        Ok(())
    }
}

/// A whole conversation state kept apart from the live cache (a named slot): the rings, and only the rows in use of
/// the global layers, packed `[kv_head][row]` with no unused capacity. Its size follows the length, not the cache's
/// capacity (6.8 KB a token for the 13 global layers of the 2.5-bit edition, plus the rings).
pub struct Saved {
    pub len: usize,
    rings: Rings,
    /// per global layer: its K, V and the two scale buffers that are read (INT8 rows), packed
    rows: Vec<(usize, Vec<Buffer>)>,
}

impl Saved {
    /// Host bytes held.
    pub fn bytes(&self) -> usize {
        self.rings.bytes() + self.rows.iter().flat_map(|(_, b)| b).map(Buffer::len).sum::<usize>()
    }
}

impl Kv {
    /// The buffers of a global layer whose rows are per `[kv_head][slot]`: K, V and the scales that are read.
    fn row_buffers(l: &LayerKv) -> Vec<&Buffer> {
        let mut b = vec![&l.k, &l.v];
        if let Some(s) = &l.scales {
            b.extend([&s[0], &s[2]]);
        }
        b
    }

    /// Copies the first `rows` rows of every global layer of `src` (another conversation's cache, which holds them) into
    /// this cache, which must have room for them; the rings and the length are not touched.
    pub fn copy_rows_from(&mut self, gpu: &Gpu, c: &MuseConfig, src: &Kv, rows: usize) -> Result<()> {
        use crate::device::gpu::Arg;
        if rows > self.capacity || rows > src.capacity {
            return Err(micrinf_engine_common::Error(format!(
                "{rows} rows do not fit the caches ({} and {})",
                src.capacity, self.capacity
            )));
        }
        let mut copies = Vec::new();
        let global = src.layers.iter().zip(&self.layers).enumerate().filter(|(i, _)| !c.sliding[*i]);
        for (s, d) in global.map(|(_, p)| p) {
            for (a, b) in Self::row_buffers(s).into_iter().zip(Self::row_buffers(d)) {
                let w = a.len() / (c.kv_heads * s.slots);
                for h in 0..c.kv_heads {
                    let from = Arg { buf: a, offset: h * s.slots * w };
                    copies.push((from, Arg { buf: b, offset: h * d.slots * w }, rows * w));
                }
            }
        }
        if rows > 0 {
            gpu.copy(&copies)?;
        }
        Ok(())
    }

    /// Writes zeros over every buffer of a cache that holds nothing yet, so that its pages are in memory before a pass
    /// first writes them (the cache of a sequence's first use, made while serving). The GPU must be idle.
    pub fn touch(&self) {
        for l in &self.layers {
            for b in [&l.k, &l.v].into_iter().chain(l.scales.iter().flatten()) {
                // SAFETY: the GPU is idle (the caller's contract) and the cache holds nothing to keep; no other view
                unsafe { b.as_mut_slice::<u8>().fill(0) };
            }
        }
    }

    /// Writes zeros over the rows from `from` on of every global layer (the rows a growing cache did not copy), so that
    /// their pages are in memory before a pass writes them. The GPU must be idle.
    pub fn touch_rows_from(&self, c: &MuseConfig, from: usize) {
        for (_, l) in self.layers.iter().enumerate().filter(|(i, _)| !c.sliding[*i]) {
            for b in Self::row_buffers(l) {
                let w = b.len() / (c.kv_heads * l.slots);
                // SAFETY: the GPU is idle (the caller's contract); the rows from `from` on hold nothing; no other view
                let bytes = unsafe { b.as_mut_slice::<u8>() };
                for h in 0..c.kv_heads {
                    bytes[(h * l.slots + from.min(l.slots)) * w..(h + 1) * l.slots * w].fill(0);
                }
            }
        }
    }

    /// Copies the state: the rings and the `self.len` rows of every global layer. The GPU must be idle.
    pub fn save_all(&self, gpu: &Gpu, c: &MuseConfig) -> Result<Saved> {
        let rings = self.save_rings(gpu, c, None)?;
        let mut rows = Vec::new();
        for (i, l) in self.layers.iter().enumerate().filter(|(i, _)| !c.sliding[*i]) {
            let mut out = Vec::new();
            for b in Self::row_buffers(l) {
                let w = b.len() / (c.kv_heads * l.slots);
                let packed = gpu.buffer((c.kv_heads * self.len * w).max(16))?;
                // SAFETY: the GPU is idle (the caller's contract); two different allocations
                let (src, dst) = unsafe { (b.as_slice::<u8>(), packed.as_mut_slice::<u8>()) };
                for h in 0..c.kv_heads {
                    let n = self.len * w;
                    dst[h * n..][..n].copy_from_slice(&src[h * l.slots * w..][..n]);
                }
                out.push(packed);
            }
            rows.push((i, out));
        }
        Ok(Saved { len: self.len, rings, rows })
    }

    /// Makes this cache the saved state (it must have room for its rows). The GPU must be idle.
    pub fn restore_all(&mut self, gpu: &Gpu, c: &MuseConfig, s: &Saved) -> Result<()> {
        if s.len > self.capacity {
            return Err(micrinf_engine_common::Error(format!(
                "{} rows do not fit the cache of {}",
                s.len, self.capacity
            )));
        }
        self.restore_rings(gpu, c, &s.rings)?;
        for (i, packed) in &s.rows {
            let l = &self.layers[*i];
            for (b, p) in Self::row_buffers(l).into_iter().zip(packed) {
                let w = b.len() / (c.kv_heads * l.slots);
                // SAFETY: as in save_all
                let (dst, src) = unsafe { (b.as_mut_slice::<u8>(), p.as_slice::<u8>()) };
                for h in 0..c.kv_heads {
                    let n = s.len * w;
                    dst[h * l.slots * w..][..n].copy_from_slice(&src[h * n..][..n]);
                }
            }
        }
        self.len = s.len;
        Ok(())
    }

    /// Resize with the GPU idle, keeping at least the live rows and any global rows needed by checkpoints.
    /// Replace the cache in place so the shared sliding rings never escape through a second writable cache.
    pub(super) fn resize(
        &mut self,
        gpu: &Gpu,
        c: &MuseConfig,
        mode: KvMode,
        capacity: usize,
        rows: usize,
    ) -> Result<()> {
        let rows = rows.max(self.len);
        let mut out = Kv::allocate(gpu, c, capacity, mode, Some(self))?;
        for (i, (s, d)) in self.layers.iter().zip(&out.layers).enumerate() {
            if c.sliding[i] {
                continue;
            }
            let pairs = [(&s.k, &d.k), (&s.v, &d.v)];
            let scales = s.scales.iter().flatten().zip(d.scales.iter().flatten());
            for (a, b) in pairs.into_iter().chain(scales) {
                let (rows_a, rows_b) = (c.kv_heads * s.slots, c.kv_heads * d.slots);
                if a.len() < rows_a || b.len() < rows_b {
                    continue; // (the placeholder buffers of the INT8 scales)
                }
                let w = a.len() / rows_a;
                if b.len() / rows_b != w {
                    continue;
                }
                // SAFETY: the GPU is idle and global layers have distinct new allocations.
                let (src, dst) = unsafe { (a.as_slice::<u8>(), b.as_mut_slice::<u8>()) };
                for h in 0..c.kv_heads {
                    let n = rows.min(s.slots).min(d.slots) * w;
                    dst[h * d.slots * w..][..n].copy_from_slice(&src[h * s.slots * w..][..n]);
                }
            }
        }
        out.len = self.len;
        *self = out;
        Ok(())
    }
}
