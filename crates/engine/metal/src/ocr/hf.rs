//! Reads the safetensors of the OCR models: the original BF16 files, whose tensors become FP16 or INT8 GPU buffers at
//! load (padded with zeros where the matrix kernels need multiples of 128), or a converted file (`converted`).
use std::{
    cell::RefCell,
    collections::HashMap,
    io::Write,
    os::unix::{fs::FileExt, io::AsRawFd},
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::Mutex,
};

use micrinf_engine_common::format::safetensors::SafeTensors;

use super::converted::Converted;
use crate::device::gpu::{Buffer, Error, Gpu, Result};
use crate::vision::f16_bits;

/// The folder where converted FP16 weights are kept between runs (see [`set_weight_cache`]).
static WEIGHT_CACHE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Keeps the FP16 buffers of the recognizer's tower and language model in files in `dir` (`None`: off, the default).
/// The first load converts the original BF16 weights as before and writes the buffers (16 KB aligned) to
/// `<dir>/<part>.bin` with an index `<dir>/<part>.json`; later loads map the file and hand it to the GPU without copying
/// or converting, which takes a few tens of milliseconds instead of seconds. The index records the size and
/// modification time of the original `model.safetensors`; a changed original makes the cache be written anew. A cache
/// that cannot be read or written is ignored.
pub fn set_weight_cache(dir: Option<PathBuf>) {
    *WEIGHT_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = dir;
}

pub(super) const PAGE_BYTES: usize = 16384;
const CACHE_VERSION: u32 = 2;

enum Mode {
    /// the mapped cache file (address)
    Read(usize),
    /// the file being written and its length so far
    Write(std::fs::File, u64),
}

struct Cache {
    base: PathBuf,
    fingerprint: String,
    entries: HashMap<String, (u64, u64)>,
    mode: Mode,
    failed: bool,
    /// every buffer of the part was made ([`Hf::loaded`]); a file written by a load that stopped halfway is not kept
    complete: bool,
}

impl Cache {
    fn open(dir: &Path, tag: &str, source: &Path) -> Option<Cache> {
        let meta = std::fs::metadata(source).ok()?;
        let mtime = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        let fingerprint = format!("v{CACHE_VERSION}:{}:{mtime}:{tag}", meta.len());
        let base = dir.join(tag);
        if let Some((entries, size)) = Cache::read_index(&base, &fingerprint) {
            if let Some(file) = std::fs::File::open(base.with_extension("bin"))
                .ok()
                .filter(|f| f.metadata().is_ok_and(|m| m.len() as usize == size))
            {
                // SAFETY: a private read-only mapping of a file we just measured; it is never unmapped (the buffers
                // made from it live as long as the process) and never written
                let ptr = unsafe {
                    libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0)
                };
                if ptr != libc::MAP_FAILED {
                    return Some(Cache {
                        base,
                        fingerprint,
                        entries,
                        mode: Mode::Read(ptr as usize),
                        failed: false,
                        complete: false,
                    });
                }
            }
        }
        std::fs::create_dir_all(dir).ok()?;
        let file = std::fs::File::create(base.with_extension("bin")).ok()?;
        Some(Cache {
            base,
            fingerprint,
            entries: HashMap::new(),
            mode: Mode::Write(file, 0),
            failed: false,
            complete: false,
        })
    }

    /// The entries and the file size of the index of `base` if it was written for `fingerprint`.
    fn read_index(base: &Path, fingerprint: &str) -> Option<(HashMap<String, (u64, u64)>, usize)> {
        let text = std::fs::read_to_string(base.with_extension("json")).ok()?;
        let mut lines = text.lines();
        if lines.next()? != fingerprint {
            return None;
        }
        let size: usize = lines.next()?.parse().ok()?;
        let mut entries = HashMap::new();
        for l in lines {
            let mut f = l.rsplitn(3, ' ');
            let len: u64 = f.next()?.parse().ok()?;
            let off: u64 = f.next()?.parse().ok()?;
            let key = f.next()?.to_string();
            if (off + len) as usize > size {
                return None;
            }
            entries.insert(key, (off, len));
        }
        Some((entries, size))
    }

    fn finish(&mut self) {
        let Mode::Write(file, end) = &mut self.mode else { return };
        if self.failed || !self.complete || file.flush().is_err() {
            let _ = std::fs::remove_file(self.base.with_extension("bin"));
            return;
        }
        let mut text = format!("{}\n{end}\n", self.fingerprint);
        let mut all: Vec<_> = self.entries.iter().collect();
        all.sort();
        for (k, (off, len)) in all {
            text.push_str(&format!("{k} {off} {len}\n"));
        }
        let tmp = self.base.with_extension("json.tmp");
        if std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, self.base.with_extension("json"))).is_err() {
            let _ = std::fs::remove_file(self.base.with_extension("bin"));
        }
    }
}

/// The entries of the weight cache `base` (key: offset and length), whatever it was made from.
pub(super) fn read_cache(base: &Path) -> Option<HashMap<String, (u64, u64)>> {
    let text = std::fs::read_to_string(base.with_extension("json")).ok()?;
    Cache::read_index(base, text.lines().next()?).map(|(entries, _)| entries)
}

pub(crate) struct Hf<'a> {
    pub gpu: &'a Gpu,
    pub st: SafeTensors,
    converted: Option<Converted>,
    cache: Option<RefCell<Cache>>,
}

impl Drop for Hf<'_> {
    fn drop(&mut self) {
        if let Some(c) = &self.cache {
            c.borrow_mut().finish();
        }
    }
}

impl<'a> Hf<'a> {
    pub fn open(gpu: &'a Gpu, path: &Path) -> Result<Hf<'a>> {
        Ok(Hf { gpu, st: SafeTensors::open(path)?, converted: None, cache: None })
    }

    /// As [`Hf::open`], with the weight cache (if one is set) for the part `tag` of the model; a converted file is read as
    /// it is.
    pub fn open_cached(gpu: &'a Gpu, path: &Path, tag: &str) -> Result<Hf<'a>> {
        let st = SafeTensors::open(path)?;
        let converted = Converted::open(&st, tag)?;
        if converted.is_some() {
            return Ok(Hf { gpu, st, converted, cache: None });
        }
        let dir = WEIGHT_CACHE.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let cache = dir.and_then(|d| Cache::open(&d, tag, path)).map(RefCell::new);
        Ok(Hf { gpu, st, converted, cache })
    }

    /// All buffers of the part are made: a cache written by this load is kept. Without this call it is removed.
    pub fn loaded(&self) {
        if let Some(c) = &self.cache {
            c.borrow_mut().complete = true;
        }
    }

    /// The buffer `key` of the weight cache, or what `make` builds (and the cache then keeps). A key names one buffer
    /// of one model file; the same key and size must always mean the same contents.
    pub fn cached(&self, key: &str, make: impl FnOnce() -> Result<Buffer>) -> Result<Buffer> {
        if let Some(c) = &self.converted {
            return c.buffer(self.gpu, &self.st, key);
        }
        let Some(cell) = &self.cache else { return make() };
        {
            let c = cell.borrow();
            if let (Mode::Read(base), Some(&(off, len))) = (&c.mode, c.entries.get(key)) {
                // SAFETY: inside the mapping (checked when the index was read), 16 KB aligned by construction of the
                // file, the mapping is never unmapped or written
                let b = unsafe {
                    self.gpu.buffer_no_copy(NonNull::new((*base + off as usize) as *mut u8).unwrap(), len as usize)
                };
                if let Ok(b) = b {
                    return Ok(b);
                }
            }
        }
        let b = make()?;
        let mut c = cell.borrow_mut();
        let c = &mut *c;
        if let Mode::Write(file, end) = &mut c.mode {
            // SAFETY: the buffer was just made by `make` and has not been submitted to the GPU
            let bytes = unsafe { b.as_slice::<u8>() };
            let padded = bytes.len().next_multiple_of(PAGE_BYTES);
            let zeros = vec![0u8; padded - bytes.len()];
            if file.write_all(bytes).and_then(|()| file.write_all(&zeros)).is_ok() {
                c.entries.insert(key.to_string(), (*end, padded as u64));
                *end += padded as u64;
            } else {
                c.failed = true;
            }
        }
        Ok(b)
    }

    /// The tensor `name` (BF16, F16 or F32, exactly `shape`) as f32.
    pub fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.st.info(name)?;
        if t.shape != shape {
            return Err(Error(format!("{name}: expected shape {shape:?}, found {:?}", t.shape)));
        }
        let width = match t.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            d => return Err(Error(format!("{name}: dtype {d}"))),
        };
        let mut raw = vec![0u8; (t.end - t.begin) as usize];
        self.st.file.read_exact_at(&mut raw, t.begin)?;
        Ok(match (t.dtype.as_str(), width) {
            ("BF16", _) => {
                raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
            }
            ("F16", _) => {
                raw.chunks_exact(2).map(|b| crate::weights::npy::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()
            }
            _ => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        })
    }

    /// `rows` x `cols` values as FP16 in a buffer of `pad_rows` x `pad_cols` (the rest zero).
    pub fn half_matrix(&self, v: &[f32], rows: usize, cols: usize, pad_rows: usize, pad_cols: usize) -> Result<Buffer> {
        assert_eq!(v.len(), rows * cols);
        assert!(pad_rows >= rows && pad_cols >= cols);
        let buf = self.gpu.buffer(pad_rows * pad_cols * 2)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        let out = unsafe { buf.as_mut_slice::<u16>() };
        out.fill(0);
        let parts =
            if rows * cols > (1 << 20) { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { 1 };
        let per = rows.div_ceil(parts);
        std::thread::scope(|sc| {
            for (i, block) in out[..rows * pad_cols].chunks_mut(per * pad_cols).enumerate() {
                sc.spawn(move || {
                    for (j, row) in block.chunks_mut(pad_cols).enumerate() {
                        let r = i * per + j;
                        for (d, s) in row[..cols].iter_mut().zip(&v[r * cols..][..cols]) {
                            *d = f16_bits(*s);
                        }
                    }
                });
            }
        });
        Ok(buf)
    }

    /// A matrix `name` of `rows` x `cols` padded to `pad_rows` x `pad_cols`.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize, pad_rows: usize, pad_cols: usize) -> Result<Buffer> {
        self.cached(&format!("{name} {rows}x{cols} {pad_rows}x{pad_cols}"), || {
            let v = self.f32s(name, &[rows, cols])?;
            self.half_matrix(&v, rows, cols, pad_rows, pad_cols)
        })
    }

    /// A vector of `n` values padded to `pad`.
    pub fn vector(&self, name: &str, n: usize, pad: usize) -> Result<Buffer> {
        self.cached(&format!("{name} {n} {pad}"), || {
            let v = self.f32s(name, &[n])?;
            self.half_matrix(&v, 1, n, 1, pad)
        })
    }

    /// The matrix `key` of `rows` x `cols` values (`src` reads them, `cols` a multiple of 128) as 8-bit affine groups of
    /// 128 along each row (MLX's scheme, round to nearest, no calibration): `q` U8 [rows][cols] with `s` and `b` F16
    /// [rows][cols / 128] such that value = q * s + b. With the weight cache the three buffers are kept and `src` is not
    /// read again.
    pub fn int8_matrix(
        &self,
        key: &str,
        rows: usize,
        cols: usize,
        src: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<[Buffer; 3]> {
        assert_eq!(cols % 128, 0);
        let made: RefCell<Option<[Vec<u8>; 3]>> = RefCell::new(None);
        let src = RefCell::new(Some(src));
        let part = |i: usize, name: &str, bytes: usize| -> Result<Buffer> {
            self.cached(&format!("{key} {name} {rows}x{cols}"), || {
                if made.borrow().is_none() {
                    let v = (src.borrow_mut().take().expect("read once"))()?;
                    *made.borrow_mut() = Some(quantize_int8(&v, rows, cols));
                }
                let buf = self.gpu.buffer(bytes)?;
                // SAFETY: a fresh buffer: no other view, never submitted to the GPU
                unsafe { buf.as_mut_slice::<u8>() }.copy_from_slice(&made.borrow().as_ref().unwrap()[i]);
                Ok(buf)
            })
        };
        Ok([part(0, "q", rows * cols)?, part(1, "s", rows * cols / 64)?, part(2, "b", rows * cols / 64)?])
    }
}

impl Hf<'_> {
    /// The matrix `key` of `rows` x `cols` values (`src` reads them) as rotated int8 weights with one scale per row
    /// (`super::q8::quantize_rotated`): int8 [rows][cols] and f32 [rows]. With the weight cache they are kept.
    pub fn q8_matrix(
        &self,
        key: &str,
        rows: usize,
        cols: usize,
        src: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<[Buffer; 2]> {
        let made: RefCell<Option<[Vec<u8>; 2]>> = RefCell::new(None);
        let src = RefCell::new(Some(src));
        let part = |i: usize, name: &str, bytes: usize| -> Result<Buffer> {
            self.cached(&format!("{key} {name} {rows}x{cols}"), || {
                if made.borrow().is_none() {
                    let v = (src.borrow_mut().take().expect("read once"))()?;
                    *made.borrow_mut() = Some(super::q8::quantize_rotated(&v, rows, cols));
                }
                let buf = self.gpu.buffer(bytes)?;
                // SAFETY: a fresh buffer: no other view, never submitted to the GPU
                unsafe { buf.as_mut_slice::<u8>() }.copy_from_slice(&made.borrow().as_ref().unwrap()[i]);
                Ok(buf)
            })
        };
        Ok([part(0, "q8x8", rows * cols)?, part(1, "q8x8 scale", rows * 4)?])
    }
}

/// The 8-bit affine groups of 128 of `v` (`rows` x `cols`): bytes of q, of the F16 scales and of the F16 biases. The group
/// minimum is the bias and (maximum - minimum) / 255 the scale, both rounded to F16 first; q is the nearest step of
/// that rounded pair (0 to 255).
pub fn quantize_int8(v: &[f32], rows: usize, cols: usize) -> [Vec<u8>; 3] {
    let groups = cols / 128;
    let mut q = vec![0u8; rows * cols];
    let mut sc = vec![0u8; rows * groups * 2];
    let mut bi = vec![0u8; rows * groups * 2];
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
    let per = rows.div_ceil(parts);
    std::thread::scope(|t| {
        let jobs = q.chunks_mut(per * cols).zip(sc.chunks_mut(per * groups * 2)).zip(bi.chunks_mut(per * groups * 2));
        for (i, ((q, sc), bi)) in jobs.enumerate() {
            t.spawn(move || {
                for r in 0..q.len() / cols {
                    for g in 0..groups {
                        let vals = &v[(i * per + r) * cols + g * 128..][..128];
                        let (lo, hi) = vals.iter().fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
                        let b = crate::weights::npy::f16_to_f32(f16_bits(lo));
                        let s = crate::weights::npy::f16_to_f32(f16_bits((hi - lo) / 255.0));
                        let o = r * groups + g;
                        sc[o * 2..][..2].copy_from_slice(&f16_bits((hi - lo) / 255.0).to_le_bytes());
                        bi[o * 2..][..2].copy_from_slice(&f16_bits(lo).to_le_bytes());
                        for (d, &x) in q[r * cols + g * 128..][..128].iter_mut().zip(vals) {
                            *d = if s > 0.0 { ((x - b) / s).round().clamp(0.0, 255.0) as u8 } else { 0 };
                        }
                    }
                }
            });
        }
    });
    [q, sc, bi]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cache_of_an_unfinished_load_is_not_kept() {
        let dir = std::env::temp_dir().join(format!("micrinf-weight-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("model.safetensors");
        std::fs::write(&source, b"x").unwrap();
        let write = |complete: bool| {
            let mut c = Cache::open(&dir, "part", &source).unwrap();
            let Mode::Write(file, end) = &mut c.mode else { panic!("a new cache is written") };
            file.write_all(&[1u8; PAGE_BYTES]).unwrap();
            *end = PAGE_BYTES as u64;
            c.entries.insert("a".into(), (0, PAGE_BYTES as u64));
            c.complete = complete;
            c.finish();
        };
        write(false);
        assert!(!dir.join("part.bin").exists() && !dir.join("part.json").exists());
        write(true);
        let c = Cache::open(&dir, "part", &source).unwrap();
        assert!(matches!(c.mode, Mode::Read(_)) && c.entries.len() == 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
