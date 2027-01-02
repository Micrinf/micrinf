//! The safetensors shards of a model folder as GPU buffers (read into buffers of their own), and the matrices of the model with
//! their weight format. The format is a property of each matrix (see [`Format`]).
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::device::gpu::{Arg, Buffer, Gpu};
use micrinf_engine_common::format::safetensors::SafeTensors;
use micrinf_engine_common::{Error, Result};

mod pack;
pub use pack::{draft_pack_dir, pack_dir};

const PAGE: usize = 16384;

/// A read-only mapping of a shard.
struct Map {
    ptr: NonNull<u8>,
    len: usize,
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: Map owns this exact mmap range and all borrowed slices have expired.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

impl Map {
    fn open(path: &Path) -> Result<Map> {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let size = f.metadata()?.len() as usize;
        let len = size.next_multiple_of(PAGE);
        // SAFETY: a private read-only mapping of an open file; the result is checked and owned by Map
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(Error(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error())));
        }
        Ok(Map { ptr: NonNull::new(p.cast()).ok_or_else(|| Error("mmap returned null".into()))?, len })
    }
}

/// A byte range of a shard buffer.
#[derive(Clone)]
pub struct Slice {
    pub buf: Buffer,
    pub off: usize,
    pub len: usize,
}

impl Slice {
    /// The same bytes, starting `by` further on.
    pub fn at(&self, by: usize) -> Slice {
        Slice { buf: self.buf.clone(), off: self.off + by, len: self.len - by }
    }

    pub fn arg(&self) -> Arg<'_> {
        Arg { buf: &self.buf, offset: self.off }
    }
}

/// The BCQ formats (Muse v3-C, kernels/muse_trellis.metal), named as in the overlay tensor `<name>.weight_bcq_<format>`. The
/// value is the word count of a segment of 128 weights and the key of the format's pipelines (trellis keys are bit counts,
/// 192 and more).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BcqKind {
    /// `r16_1_u`, 1.75 bits per weight: 8 uniform levels
    R16F1U = 7,
    /// `bw16_1_x1`, 2.25 bits per weight: 8 radix levels
    Bw16F1X1 = 9,
    /// `r16_2_x1`, 2.75 bits per weight: 16 radix levels
    R16F2X1 = 11,
    /// `h8_3_x1`, 3.5 bits per weight: 16 radix levels
    H8F3X1 = 14,
}

impl BcqKind {
    pub const ALL: [Self; 4] = [Self::R16F1U, Self::Bw16F1X1, Self::R16F2X1, Self::H8F3X1];

    pub fn name(self) -> &'static str {
        match self {
            Self::R16F1U => "r16_1_u",
            Self::Bw16F1X1 => "bw16_1_x1",
            Self::R16F2X1 => "r16_2_x1",
            Self::H8F3X1 => "h8_3_x1",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

/// The TCQ formats (Muse v5, kernels/muse_trellis.metal: T4 and TF), named as in a pack's files `<matrix>.<format>.safetensors`.
/// The value is 32 + the word count of a segment of 128 weights and the key of the format's pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcqKind {
    /// `t4_1.5` .. `t4_2.75`: a trellis of 4-weight states only, 1.5 .. 2.75 bits per weight (6 .. 11 words)
    T4At150 = 38,
    T4At175 = 39,
    T4At200 = 40,
    T4At225 = 41,
    T4At250 = 42,
    T4At275 = 43,
    /// `n3f_3`, 3.0 bits per weight: a 2.0-bit trellis and one free bit per weight
    N3f = 44,
    /// `n3f2_3.5`, 3.5 bits per weight: a 1.5-bit trellis and two free bits per weight
    N3f2At350 = 46,
    /// `n3f2_4`, 4.0 bits per weight: a 2.0-bit trellis and two free bits per weight
    N3f2At400 = 48,
}

impl TcqKind {
    pub const ALL: [Self; 9] = [
        Self::T4At150,
        Self::T4At175,
        Self::T4At200,
        Self::T4At225,
        Self::T4At250,
        Self::T4At275,
        Self::N3f,
        Self::N3f2At350,
        Self::N3f2At400,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::T4At150 => "t4_1.5",
            Self::T4At175 => "t4_1.75",
            Self::T4At200 => "t4_2",
            Self::T4At225 => "t4_2.25",
            Self::T4At250 => "t4_2.5",
            Self::T4At275 => "t4_2.75",
            Self::N3f => "n3f_3",
            Self::N3f2At350 => "n3f2_3.5",
            Self::N3f2At400 => "n3f2_4",
        }
    }

    /// The name in kernel names (`.` is `_`).
    pub fn label(self) -> String {
        self.name().replace('.', "_")
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    pub fn from_key(key: usize) -> Option<Self> {
        Self::ALL.into_iter().find(|&kind| kind as usize == key)
    }

    /// The words of a segment.
    pub fn words(self) -> usize {
        self as usize - 32
    }

    /// (trellis words, free bits per weight, the distance d of a free level)
    pub fn layout(self) -> (usize, usize, i32) {
        match self {
            Self::N3f => (8, 1, 4),
            Self::N3f2At350 => (6, 2, 4),
            Self::N3f2At400 => (8, 2, 2),
            _ => (self.words(), 0, 0),
        }
    }
}

/// How the weights of one matrix are stored. Every matrix has its own: the layer code never looks at it, it calls
/// [`crate::muse::linear::Linear::apply`], which dispatches here.
#[derive(Clone)]
pub enum Format {
    /// GPU-native LANE words [n/32, k/128, 32, kind as usize], with the same rotation as trellis.
    Bcq { words: Slice, scale: Slice, signs: Slice, kind: BcqKind },
    /// TCQ codes in the LANE order of BCQ, `[n/32, k/128, 32, kind.words()]`: the code of a weight times scale / 32 is its
    /// rotated-domain value, with the same rotation as trellis
    Tcq { words: Slice, scale: Slice, signs: Slice, kind: TcqKind },
    /// plain bf16 `[n, k]` (small tensors: the draft's convolution kernels and selector projection)
    Bf16 { w: Slice },
    /// trellis codes (src/codes.rs): `words` u32 `[n / 32][k / 128][nbits / 32][32]` (`[n][k / 128][nbits / 32]` when `rows1`),
    /// `scale` f32 `[n]` (with 1 / sqrt(512) and the codebook's rms folded in), `signs` i8 `[k]` of the input rotation
    Trellis { words: Slice, scale: Slice, signs: Slice, nbits: usize, rows1: bool },
}

/// One linear layer: `y[m, n] = x[m, k] W^T`.
#[derive(Clone)]
pub struct Linear {
    pub fmt: Format,
    pub n: usize,
    pub k: usize,
}

impl Linear {
    pub fn bytes(&self) -> usize {
        match &self.fmt {
            Format::Bf16 { w } => w.len,
            Format::Trellis { words, scale, signs, .. }
            | Format::Bcq { words, scale, signs, .. }
            | Format::Tcq { words, scale, signs, .. } => words.len + scale.len + signs.len,
        }
    }
}

pub struct Weights {
    /// the tensors are copied into buffers of their own at load, the shards only mapped for the CPU
    packed_bytes: std::cell::Cell<usize>,
    copies: std::cell::RefCell<HashMap<(usize, String), Slice>>,
    tensors: HashMap<String, (usize, u64, u64, String, Vec<usize>)>,
    files: Vec<SafeTensors>,
    maps: Vec<Map>,
    /// the shards for `pread` (the copies at load read the file in large blocks: through the mapping every 16 KB page is a fault)
    fds: Vec<std::fs::File>,
    /// the matrices a pack folder replaces, and the index of their file (see `pack.rs`)
    packs: HashMap<String, usize>,
}

impl Weights {
    /// Maps the `.safetensors` shards present in `dir` (a text-only download has no vision shard), with the folder's own
    /// pack ([`pack_dir`]) or the overlay `MICRINF_BCQ_OVERLAY_DIR` names instead.
    pub fn open(dir: &Path) -> Result<Weights> {
        let overlay = overlay_of(dir, std::env::var_os("MICRINF_BCQ_OVERLAY_DIR").map(PathBuf::from));
        Self::open_with_overlay(dir, overlay.as_deref())
    }

    /// The shards of `dir` with the overlay folder `overlay` (BCQ shards `bcq_L*.safetensors`, or a pack folder).
    pub fn open_with_overlay(dir: &Path, overlay: Option<&Path>) -> Result<Weights> {
        let is_overlay = |p: &Path| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.starts_with("bcq_L") && s.ends_with(".safetensors"))
        };
        let mut names: Vec<_> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors") && p.is_file() && !is_overlay(p))
            .collect();
        names.sort();
        if names.is_empty() {
            return Err(Error(format!("{}: no .safetensors files", dir.display())));
        }
        let base = names.len();
        for entry in std::fs::read_dir(overlay.unwrap_or(dir))? {
            let path = entry?.path();
            if is_overlay(&path) && path.is_file() {
                names.push(path);
            }
        }
        names[base..].sort();
        let shards = names.len();
        // a pack folder: one file per matrix it replaces, named by the matrix
        let pack_files = match overlay {
            Some(o) => pack::files(o)?,
            None => Vec::new(),
        };
        names.extend(pack_files.iter().map(|(path, _, _)| path.clone()));
        if let Some(o) = overlay.filter(|_| names.len() == base) {
            return Err(Error(format!(
                "{}: the overlay has no bcq_L*.safetensors shards and no pack folders (L<ll>/, D<l>/, top/)",
                o.display()
            )));
        }
        let (mut files, mut maps, mut tensors, mut fds) = (vec![], vec![], HashMap::new(), vec![]);
        let mut packs = HashMap::new();
        for (i, p) in names.iter().enumerate() {
            let st = SafeTensors::open(p)?;
            let m = Map::open(p)?;
            if i >= shards {
                let matrix = &pack_files[i - shards].1;
                if packs.insert(matrix.clone(), i).is_some() {
                    return Err(Error(format!("{matrix}: two files of the pack folder replace it")));
                }
                for (n, t) in &st.tensors {
                    tensors.insert(format!("{matrix}.pack_{n}"), (i, t.begin, t.end, t.dtype.clone(), t.shape.clone()));
                }
            }
            for (n, t) in &st.tensors {
                // Overlay metadata belongs to its matrix only and must never shadow base signs or scales.
                if i >= base && !n.contains(".weight_bcq_") {
                    continue;
                }
                if let Some((_, tag)) = n.split_once(".weight_bcq_") {
                    if BcqKind::from_name(tag).is_none() {
                        return Err(Error(format!("{}: {n} has an unknown BCQ format", p.display())));
                    }
                    if tensors.contains_key(n) {
                        return Err(Error(format!("duplicate BCQ tensor {n}")));
                    }
                }
                tensors.insert(n.clone(), (i, t.begin, t.end, t.dtype.clone(), t.shape.clone()));
            }
            files.push(st);
            maps.push(m);
            fds.push(std::fs::File::open(p).map_err(|e| Error(format!("{}: {e}", p.display())))?);
        }
        Ok(Weights { packed_bytes: Default::default(), copies: Default::default(), tensors, files, maps, fds, packs })
    }

    /// The matrices a pack folder replaces (see `pack.rs`), sorted.
    pub fn pack_matrices(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.packs.keys().map(|s| s.as_str()).collect();
        v.sort_unstable();
        v
    }

    /// The metadata of the pack file of matrix `name`.
    pub fn pack_metadata(&self, name: &str) -> Option<&std::collections::BTreeMap<String, String>> {
        self.packs.get(name).map(|&i| &self.files[i].metadata)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Tensor `name` on the GPU: a buffer of its own with a copy of the bytes.
    pub fn slice(&self, gpu: &Gpu, name: &str) -> Result<Slice> {
        let i = self.tensors.get(name).ok_or_else(|| Error(format!("tensor {name} not found")))?.0;
        self.copy_from(gpu, i, name)
    }

    fn copy_from(&self, gpu: &Gpu, i: usize, name: &str) -> Result<Slice> {
        let t = &self.files[i].tensors[name];
        let key = (i, name.to_owned());
        if let Some(s) = self.copies.borrow().get(&key) {
            return Ok(s.clone());
        }
        let len = (t.end - t.begin) as usize;
        let buf = gpu.buffer(len)?;
        let dst = Dst(buf.raw_ptr());
        // blocks of 8 MB read straight into the buffer by all threads
        const BLOCK: usize = 8 << 20;
        let (fd, b0) = (&self.fds[i], t.begin);
        par_for(len.div_ceil(BLOCK), |j| {
            let (from, n) = (j * BLOCK, BLOCK.min(len - j * BLOCK));
            // SAFETY: inside the fresh buffer (`len` bytes), no other view; blocks are disjoint
            let d = unsafe { std::slice::from_raw_parts_mut(dst.at(from), n) };
            fd.read_exact_at(d, b0 + from as u64)
        })?;
        let s = Slice { buf, off: 0, len };
        self.copies.borrow_mut().insert(key, s.clone());
        Ok(s)
    }

    /// The words of a trellis matrix (`[n / 4][nw][4][segs]` in the file) in the order of the product kernels,
    /// `[n / 32][segs][nw][32]`: a simdgroup with a row per lane reads one line per word.
    fn packed32(&self, gpu: &Gpu, name: &str, n: usize, nw: usize, segs: usize) -> Result<Slice> {
        let (i, b, e, _, _) = self.tensors.get(name).ok_or_else(|| Error(format!("tensor {name} not found")))?;
        let len = (*e - *b) as usize;
        if len != n * nw * segs * 4 || !n.is_multiple_of(64) {
            return Err(Error(format!("{name}: {len} bytes for {n} rows of {segs} segments of {nw} words")));
        }
        let buf = gpu.buffer(len)?;
        let dst = Dst(buf.raw_ptr());
        let (fd, b0, slab) = (&self.fds[*i], *b, 32 * nw * segs * 4);
        // a slab is 32 rows: 8 groups of the file, one block of the buffer, the same bytes of both
        par_for_with(
            n / 32,
            || (vec![0u8; slab], vec![0u8; slab]),
            |(from, to), t| {
                fd.read_exact_at(from, b0 + (t * slab) as u64)?;
                for (word, w) in from.chunks_exact(4).enumerate() {
                    let (g, r4, i, r) = (word % segs, word / segs % 4, word / segs / 4 % nw, word / segs / 4 / nw);
                    to[((g * nw + i) * 32 + r * 4 + r4) * 4..][..4].copy_from_slice(w);
                }
                // SAFETY: slab `t` of the buffer (n / 32 slabs) is this call's alone
                unsafe { std::ptr::copy_nonoverlapping(to.as_ptr(), dst.at(t * slab), slab) };
                Ok(())
            },
        )?;
        self.packed_bytes.set(self.packed_bytes.get() + len);
        Ok(Slice { buf, off: 0, len })
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.tensors.get(name).map(|t| &t.4[..]).ok_or_else(|| Error(format!("tensor {name} not found")))
    }

    /// A small tensor (bf16, f16 or f32) as f32 values, read from the mapping.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (i, b, e, dt, _) = self.tensors.get(name).ok_or_else(|| Error(format!("tensor {name} not found")))?;
        let bytes = self.slice_bytes(*i, *b, *e);
        Ok(match dt.as_str() {
            "BF16" => {
                bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
            }
            "F16" => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            other => return Err(Error(format!("{name}: dtype {other} is not a float tensor"))),
        })
    }

    /// The bytes of tensor `name` in the mapping.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let (i, b, e, _, _) = self.tensors.get(name).ok_or_else(|| Error(format!("tensor {name} not found")))?;
        Ok(self.slice_bytes(*i, *b, *e))
    }

    fn slice_bytes(&self, file: usize, b: u64, e: u64) -> &[u8] {
        let m = &self.maps[file];
        debug_assert!(e as usize <= m.len);
        // SAFETY: inside the mapping (the header's ranges were read from the same file), read-only and borrowed from self
        unsafe { std::slice::from_raw_parts(m.ptr.as_ptr().add(b as usize), (e - b) as usize) }
    }

    pub fn total_bytes(&self) -> usize {
        // Count loaded buffers once, including packed trellis matrices and only the selected overlays.
        self.copies.borrow().values().map(|s| s.len).sum::<usize>() + self.packed_bytes.get()
    }

    /// A pack folder's matrix, then a BCQ overlay tensor, override the base trellis or plain bf16 matrix.
    pub fn linear(&self, gpu: &Gpu, name: &str, n: usize, k: usize) -> Result<Linear> {
        if let Some(&i) = self.packs.get(name) {
            return self.pack_linear(gpu, name, i, n, k);
        }
        let mut bcq = BcqKind::ALL.into_iter().filter_map(|kind| {
            let words = format!("{name}.weight_bcq_{}", kind.name());
            self.tensors.get(&words).map(|t| (kind, words, t.0))
        });
        if let Some((kind, words, i)) = bcq.next() {
            if bcq.next().is_some() || !n.is_multiple_of(32) || !k.is_multiple_of(512) {
                return Err(Error(format!("{name}: ambiguous BCQ format or invalid dimensions {n}x{k}")));
            }
            let copy = |key: &str, dtype: &str, shape: &[usize], bytes: usize| {
                let t = self.files[i].tensors.get(key).ok_or_else(|| Error(format!("{key} missing from BCQ shard")))?;
                if t.dtype != dtype || t.shape != shape || t.end.checked_sub(t.begin) != Some(bytes as u64) {
                    return Err(Error(format!("{key}: expected {dtype} {shape:?} in BCQ shard")));
                }
                self.copy_from(gpu, i, key)
            };
            let nw = kind as usize;
            let fmt = Format::Bcq {
                words: copy(&words, "U32", &[n / 32, k / 128, 32, nw], n * (k / 128) * nw * 4)?,
                scale: copy(&format!("{name}.weight_tscale"), "F32", &[n], n * 4)?,
                signs: copy(&format!("{name}.weight_tsigns"), "I8", &[k], k)?,
                kind,
            };
            return Ok(Linear { fmt, n, k });
        }
        if self.has(&format!("{name}.weight_trellis")) {
            return self.trellis(gpu, name, n, k);
        }
        let plain = format!("{name}.weight");
        if self.has(&plain) && self.tensors[&plain].3 == "BF16" {
            let sh = self.shape(&plain)?;
            if sh != [n, k] {
                return Err(Error(format!("{plain}: shape {sh:?}, expected [{n}, {k}]")));
            }
            return Ok(Linear { fmt: Format::Bf16 { w: self.slice(gpu, &plain)? }, n, k });
        }
        Err(Error(format!("{name}: no known weight format (expected {name}.weight_trellis or a bf16 {plain})")))
    }

    /// The segment sizes (bits) of the trellis matrices of the folder, sorted; empty when the folder has none.
    pub fn trellis_bits(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self
            .tensors
            .iter()
            .filter(|(n, _)| n.ends_with(".weight_trellis"))
            .map(|(_, t)| if t.4.len() == 4 { t.4[1] * 32 } else { t.4[2] * 32 })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn trellis(&self, gpu: &Gpu, name: &str, n: usize, k: usize) -> Result<Linear> {
        let words = format!("{name}.weight_trellis");
        let sh = self.shape(&words)?.to_vec();
        let (rows1, segs, nw) = match sh[..] {
            [r4, nw, 4, segs] if r4 * 4 == n => (false, segs, nw),
            [rows, segs, nw] if rows == n => (true, segs, nw),
            _ => return Err(Error(format!("{words}: shape {sh:?}, expected {n} rows"))),
        };
        if segs * 128 != k || !k.is_multiple_of(512) {
            return Err(Error(format!("{words}: {segs} segments, expected {k} columns in blocks of 512")));
        }
        for (suffix, len) in [("weight_tscale", n), ("weight_tsigns", k)] {
            let t = format!("{name}.{suffix}");
            if self.shape(&t)? != [len] {
                return Err(Error(format!("{t}: shape {:?}, expected [{len}]", self.shape(&t)?)));
            }
        }
        Ok(Linear {
            fmt: Format::Trellis {
                words: if rows1 { self.slice(gpu, &words)? } else { self.packed32(gpu, &words, n, nw, segs)? },
                scale: self.slice(gpu, &format!("{name}.weight_tscale"))?,
                signs: self.slice(gpu, &format!("{name}.weight_tsigns"))?,
                nbits: nw * 32,
                rows1,
            },
            n,
            k,
        })
    }
}

/// The overlay of the model folder `dir`: the folder `env` names (`MICRINF_BCQ_OVERLAY_DIR`), else the folder's own pack.
fn overlay_of(dir: &Path, env: Option<PathBuf>) -> Option<PathBuf> {
    env.or_else(|| pack_dir(dir))
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => {
            let mut e2 = 113u32;
            let mut m2 = m;
            while m2 & 1024 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s << 31 | e2 << 23 | (m2 & 1023) << 13
        }
        (31, _) => s << 31 | 0xFF << 23 | m << 13,
        _ => s << 31 | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

/// A pointer into a buffer that threads fill in disjoint pieces.
struct Dst(*mut u8);

impl Dst {
    fn at(&self, off: usize) -> *mut u8 {
        // SAFETY: the callers stay inside the buffer
        unsafe { self.0.add(off) }
    }
}
// SAFETY: every user writes its own, disjoint range of the buffer
unsafe impl Send for Dst {}
// SAFETY: as above: the pointer is only used for disjoint writes
unsafe impl Sync for Dst {}

/// Runs `f(0..n)` on all cores (each index once), the first error is returned.
fn par_for(n: usize, f: impl Fn(usize) -> std::io::Result<()> + Sync) -> Result<()> {
    par_for_with(n, || (), |_, i| f(i))
}

/// [`par_for`] with a state per thread (made by `init`).
fn par_for_with<S>(
    n: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) -> std::io::Result<()> + Sync,
) -> Result<()> {
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get()).clamp(2, 12).min(n.max(1));
    let (next, failed) = (AtomicUsize::new(0), std::sync::Mutex::new(None));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut st = init();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if let Err(e) = f(&mut st, i) {
                        *failed.lock().unwrap() = Some(e);
                        next.store(n, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(Error(format!("reading the weights: {e}"))),
        None => Ok(()),
    }
}
