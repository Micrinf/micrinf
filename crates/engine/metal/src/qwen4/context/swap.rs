//! Swap of an idle sequence's KV to the SSD (v0.2 track E): when the KV pool is short, the scheduler moves an idle
//! sequence's rows to a file instead of dropping its conversation; the next `reserve` of that sequence (its next
//! request) brings them back into a new region. The sequence's other state (DeltaNet / conv / PLE state, position,
//! n-gram context, penalties, the raw indexer key ring) stays in RAM: it is small and does not live in the pool.
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::PathBuf;

use crate::qwen4::run::*;

extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

/// APFS clone of `src` to `dst` (falls back to a copy on other file systems).
pub(crate) fn clone_file(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let _ = std::fs::remove_file(dst);
    let (s, d) =
        (std::ffi::CString::new(src.as_os_str().as_bytes())?, std::ffi::CString::new(dst.as_os_str().as_bytes())?);
    // SAFETY: valid C strings
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), 0) } == 0 {
        return Ok(());
    }
    std::fs::copy(src, dst).map(|_| ())
}

/// Free disk space kept after writing a swap file.
pub const MIN_FREE: u64 = 3_000_000_000;

/// Largest total of swapped KV (bytes): `MICRINF_KV_SWAP_MAX_GB`, default 8 GB.
pub fn max_bytes() -> u64 {
    std::env::var("MICRINF_KV_SWAP_MAX_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(8e9, |g| g * 1e9) as u64
}

fn enabled() -> bool {
    std::env::var("MICRINF_KV_SWAP").map_or(true, |v| v != "0")
}

/// File: the rows [0, pos + verify rows) of the K / V caches (both heads), the pooled group keys and the MTP layer's
/// K / V, in [`Engine::save_rows`] order, written with F_NOCACHE (no second copy in the unified buffer cache) to
/// `$TMPDIR/micrinf-kvswap-<pid>/seq<slot>.kv`; deleted when swapped back in, released, or when the engine drops.
/// Refused (Ok(false): the caller releases the sequence instead) with one sequence, an empty one, when the disk would
/// keep less than [`MIN_FREE`] free, or above [`max_bytes`] of swapped KV. `MICRINF_KV_SWAP=0` turns it off.
///
/// A swapped-out sequence: its file and the layout of the saved rows.
pub(crate) struct Swapped {
    path: PathBuf,
    /// rows saved
    rows: usize,
    /// leading pages kept mapped (shared with other sequences: they stay resident anyway)
    kept: usize,
    /// per chunk (in `save_rows` order): (bytes per row unit, rows per unit: 1, or 4 for group keys)
    units: Vec<(usize, usize)>,
    bytes: u64,
}

impl Drop for Swapped {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        // the per-process directory goes with its last file
        if let Some(d) = self.path.parent() {
            let _ = std::fs::remove_dir(d);
        }
    }
}

fn free_bytes(dir: &std::path::Path) -> Option<u64> {
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs on a valid C string into a zeroed struct
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// Reads the first `rows` of the `saved` rows of a file in `save_rows` order (chunk layout `units`).
fn read_rows(path: &std::path::Path, saved: usize, units: &[(usize, usize)], rows: usize) -> Result<Vec<Vec<u8>>> {
    let mut f = std::fs::File::open(path).map_err(|e| Error(format!("KV rows {}: {e}", path.display())))?;
    // SAFETY: fcntl on an open descriptor
    unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
    let mut out = Vec::with_capacity(units.len());
    for &(rb, d) in units {
        let mut v = vec![0u8; saved.div_ceil(d) * rb];
        f.read_exact(&mut v).map_err(|e| Error(format!("KV rows {}: {e}", path.display())))?;
        v.truncate(rows.min(saved).div_ceil(d) * rb);
        out.push(v);
    }
    Ok(out)
}

impl Engine {
    fn swap_dir() -> PathBuf {
        std::env::temp_dir().join(format!("micrinf-kvswap-{}", std::process::id()))
    }

    /// Row units of the chunks [`Engine::save_rows`] produces.
    fn row_units(&self) -> Vec<(usize, usize)> {
        let row = self.kv.row_bytes();
        let mut u = Vec::new();
        for s in &self.state {
            if s.kc.is_some() && s.vc.is_some() && s.kg.is_some() {
                u.extend([(row, 1); 2 * NKV]);
                u.push((ID_BYTES, RATIO));
            }
        }
        if self.mtp_kv.is_some() {
            u.extend([(row, 1); 2 * NKV]);
        }
        u
    }

    /// Whether sequence `slot`'s KV is swapped out.
    pub fn swapped(&self, slot: usize) -> bool {
        self.swapped.get(slot).is_some_and(|s| s.is_some())
    }

    /// Bytes of KV swapped out (all sequences).
    pub fn swapped_bytes(&self) -> u64 {
        self.swapped.iter().flatten().map(|s| s.bytes).sum()
    }

    /// Moves the selected sequence's KV rows to a file and frees its region, keeping its conversation (see the module
    /// docs). Ok(false): not done (nothing changed).
    pub fn swap_out(&mut self) -> Result<bool> {
        let slot = self.slot;
        let mapped = self.mapped(slot);
        // (a beyond-RAM sequence's pool pages are not its rows: it is released instead)
        if !enabled() || self.seqs() == 1 || self.pos == 0 || mapped == 0 || self.swapped(slot) || self.long.is_some() {
            return Ok(false);
        }
        let rows = (self.pos + VERIFY_MAX_ROWS).min(mapped);
        let units = self.row_units();
        let bytes: u64 = units.iter().map(|&(rb, d)| (rows.div_ceil(d) * rb) as u64).sum();
        if self.swapped_bytes() + bytes > max_bytes() {
            return Ok(false);
        }
        let dir = Self::swap_dir();
        std::fs::create_dir_all(&dir).map_err(|e| Error(format!("swap dir: {e}")))?;
        if free_bytes(&dir).is_none_or(|f| f < bytes + MIN_FREE) {
            return Ok(false);
        }
        self.settle()?;
        let saved = self.save_rows(slot, rows);
        let path = dir.join(format!("seq{slot}.kv"));
        let w = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create(&path)?;
            // SAFETY: fcntl on an open descriptor
            unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
            for c in &saved {
                f.write_all(c)?;
            }
            Ok(())
        })();
        if let Err(e) = w {
            let _ = std::fs::remove_file(&path);
            return Err(Error(format!("swap out: {e}")));
        }
        // its pages go back to the pool, except the leading ones it shares with other sequences (they stay resident
        // for their other owners anyway; keeping them keeps the prefix shared after the swap-in)
        let kept = self.kvp.tabs[slot].iter().take_while(|&&p| self.kvp.refc[p as usize] > 1).count();
        self.swapped[slot] = Some(Swapped { path, rows, kept, units, bytes });
        self.kvp.unmap_from(slot, kept);
        Ok(true)
    }

    /// Reads the first `rows` rows of a swap file (each chunk truncated), in `save_rows` order.
    fn read_swap(sw: &Swapped, rows: usize) -> Result<Vec<Vec<u8>>> {
        read_rows(&sw.path, sw.rows, &sw.units, rows)
    }

    /// As the pool's region reserve, bringing a swapped-out sequence's rows back first (into a region of at least its
    /// rows). Ok(false): no room (it stays swapped out).
    pub fn reserve(&mut self, tokens: usize) -> Result<bool> {
        let slot = self.slot;
        let Some(sw) = self.swapped[slot].take() else { return self.reserve_region(tokens) };
        match self.reserve_region(tokens.max(sw.rows)) {
            Ok(true) => {}
            other => {
                self.swapped[slot] = Some(sw);
                return other;
            }
        }
        let saved = match Self::read_swap(&sw, sw.rows) {
            Ok(s) => s,
            Err(e) => {
                self.swapped[slot] = Some(sw);
                return Err(e);
            }
        };
        self.settle()?;
        // (the kept shared pages hold their rows already)
        self.put_rows_from(slot, saved, (sw.kept << self.kvp.lp).min(sw.rows));
        Ok(true) // `sw` dropped: file deleted
    }

    /// The selected sequence's swap file is dropped (its conversation ends: reset / release).
    pub(crate) fn drop_swap(&mut self) {
        let slot = self.slot;
        if let Some(s) = self.swapped.get_mut(slot) {
            *s = None;
        }
    }

    /// For [`Engine::copy_prefix`] from a swapped-out sequence: its first `rows` rows from the file.
    pub(crate) fn swapped_prefix(&self, src: usize, rows: usize) -> Option<Result<Vec<Vec<u8>>>> {
        let sw = self.swapped.get(src)?.as_ref()?;
        if rows > sw.rows {
            return Some(Err(Error(format!("copy_prefix: sequence {src} swapped out with {} rows", sw.rows))));
        }
        Some(Self::read_swap(sw, rows))
    }
}

/// Persistent conversations (prefix cache across restarts): `<path>.kv` holds the KV rows as a swap file does (an
/// APFS clone of the swap file when the sequence is swapped out: instant, no extra space until one copy changes),
/// `<path>.state` the light checkpoint (DeltaNet / conv / PLE state, the incomplete group's raw indexer keys, the
/// n-gram context), the position and the row layout.
const STATE_MAGIC: &[u8; 8] = b"MKVSTAT1";

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn get_u64(b: &[u8], o: &mut usize) -> Result<u64> {
    let v = b.get(*o..*o + 8).ok_or_else(|| Error("persisted state: truncated".into()))?;
    *o += 8;
    Ok(u64::from_le_bytes(v.try_into().unwrap()))
}

impl Engine {
    /// Saves the selected sequence's conversation (KV rows + recurrent state) to `<path>.kv` / `<path>.state`.
    /// Returns the bytes written; Ok(None) for an empty sequence.
    pub fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        if self.pos == 0 {
            return Ok(None);
        }
        self.settle()?;
        let kvp = path.with_extension("kv");
        let (rows, units, bytes) = if let Some(sw) = self.swapped[self.slot].as_ref() {
            clone_file(&sw.path, &kvp).map_err(|e| Error(format!("persist: {e}")))?;
            (sw.rows, sw.units.clone(), sw.bytes)
        } else {
            let rows = (self.pos + VERIFY_MAX_ROWS).min(self.mapped(self.slot));
            let units = self.row_units();
            let saved = self.save_rows(self.slot, rows);
            let mut f = std::fs::File::create(&kvp).map_err(|e| Error(format!("persist: {e}")))?;
            // SAFETY: fcntl on an open descriptor
            unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
            let mut bytes = 0u64;
            for c in &saved {
                f.write_all(c).map_err(|e| Error(format!("persist: {e}")))?;
                bytes += c.len() as u64;
            }
            (rows, units, bytes)
        };
        let cp = self.snapshot_state();
        let mut b = Vec::new();
        b.extend_from_slice(STATE_MAGIC);
        for v in [self.pos as u64, rows as u64, self.kv.row_bytes() as u64, self.capacity as u64, units.len() as u64] {
            put_u64(&mut b, v);
        }
        for (rb, d) in &units {
            put_u64(&mut b, *rb as u64);
            put_u64(&mut b, *d as u64);
        }
        put_u64(&mut b, cp.ctx.len() as u64);
        for c in &cp.ctx {
            put_u64(&mut b, *c as u64);
        }
        put_u64(&mut b, cp.bufs.len() as u64);
        for buf in &cp.bufs {
            put_u64(&mut b, buf.len() as u64);
            b.extend_from_slice(buf);
        }
        // the images of the conversation (vision), after everything an older file has: absent without images
        if !cp.rope.is_empty() {
            b.extend_from_slice(&cp.rope.to_bytes());
        }
        let tmp = path.with_extension("state.tmp");
        std::fs::write(&tmp, &b)
            .and_then(|_| std::fs::rename(&tmp, path.with_extension("state")))
            .map_err(|e| Error(format!("persist: {e}")))?;
        Ok(Some(bytes + b.len() as u64))
    }

    /// Loads a conversation saved by [`Engine::persist`] into the selected sequence (reset first): reserves its rows,
    /// reads them, restores the recurrent state. Returns its position; Ok(None): no room in the KV pool, or the files
    /// do not match this engine (KV format, layout).
    pub fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        let b = std::fs::read(path.with_extension("state")).map_err(|e| Error(format!("load: {e}")))?;
        if b.get(..8) != Some(&STATE_MAGIC[..]) {
            return Ok(None);
        }
        let mut o = 8;
        let pos = get_u64(&b, &mut o)? as usize;
        let rows = get_u64(&b, &mut o)? as usize;
        let row_bytes = get_u64(&b, &mut o)? as usize;
        let _cap = get_u64(&b, &mut o)?;
        // (counts and sizes come from the file: capped by its length, never trusted for an allocation)
        let nu = get_u64(&b, &mut o)? as usize;
        let mut units = Vec::with_capacity(nu.min(b.len() / 16));
        for _ in 0..nu {
            units.push((get_u64(&b, &mut o)? as usize, get_u64(&b, &mut o)? as usize));
        }
        if row_bytes != self.kv.row_bytes() || units != self.row_units() || pos == 0 || pos > self.capacity {
            return Ok(None);
        }
        let nc = get_u64(&b, &mut o)? as usize;
        let mut ctx = Vec::with_capacity(nc.min(b.len() / 8));
        for _ in 0..nc {
            ctx.push(get_u64(&b, &mut o)? as i64);
        }
        let nb = get_u64(&b, &mut o)? as usize;
        let mut bufs = Vec::with_capacity(nb.min(b.len() / 8));
        for _ in 0..nb {
            let n = get_u64(&b, &mut o)? as usize;
            let v = o
                .checked_add(n)
                .and_then(|e| b.get(o..e))
                .ok_or_else(|| Error("persisted state: truncated".into()))?
                .to_vec();
            o += n;
            bufs.push(crate::device::mlock::LockedBytes::new(v, crate::device::mlock::Kind::Snapshot));
        }
        let rope = match b.get(o..) {
            Some([]) | None => ImageSpans::default(),
            Some(rest) => ImageSpans::from_bytes(rest).ok_or_else(|| Error("persisted state: image list".into()))?,
        };
        let cp = Snapshot { pos, ctx, bufs, kv: false, rope };
        // a corrupt or foreign file fails here, before the sequence changes (restore_state would refuse it later)
        self.check_state(&cp)?;
        if rows < pos || rows > self.capacity {
            return Err(Error(format!("persisted state: {rows} KV rows for position {pos}")));
        }
        self.reset();
        if !self.reserve(rows.max(pos + 1))? {
            return Ok(None);
        }
        let saved = read_rows(&path.with_extension("kv"), rows, &units, rows)?;
        self.settle()?;
        if !self.make_private(self.slot, 0, rows)? {
            return Ok(None);
        }
        self.put_rows(self.slot, saved);
        self.restore_state(&cp, None)?;
        Ok(Some(pos))
    }
}
