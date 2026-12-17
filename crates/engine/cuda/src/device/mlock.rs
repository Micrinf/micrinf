// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! micrinf-engine's `mlock` interface on the CUDA engine. Device memory is not pageable, and the Offload expert store
//! and staging buffers are pinned with `cuMemHostAlloc` (page-locked already). What the engine locks with mlock(2) is
//! the n-gram table it keeps in RAM (resident tiers or the full table, weights/ngram.rs), when RLIMIT_MEMLOCK allows and the
//! mode is not off (`micrinf serve --no-mlock`, `MICRINF_MLOCK`). [`mode`] stays off so the server's memory estimate
//! (Metal semantics: GPU buffers locked) shows no mlock share; [`stats`] reports the locked n-gram bytes.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off = 0,
    /// CPU-side data only
    Cpu = 1,
    /// CPU-side data and every GPU buffer
    All = 2,
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Mode, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "all" | "true" => Ok(Mode::All),
            "cpu" => Ok(Mode::Cpu),
            "0" | "off" | "none" | "false" => Ok(Mode::Off),
            o => Err(format!("mlock mode must be all, cpu or off, got {o:?}")),
        }
    }
}

static REQUESTED: AtomicU8 = AtomicU8::new(Mode::All as u8);

static LOCKED: AtomicU64 = AtomicU64::new(0);

/// Records the requested mode (off: the n-gram table is not locked).
pub fn configure(mode: Mode) {
    REQUESTED.store(mode as u8, Ordering::Relaxed);
}

/// The requested mode (MICRINF_MLOCK=off|cpu|all overrides `configure`).
pub fn requested() -> Mode {
    if let Ok(v) = std::env::var("MICRINF_MLOCK") {
        if let Ok(m) = v.parse() {
            return m;
        }
    }
    match REQUESTED.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Cpu,
        _ => Mode::All,
    }
}

/// mlock(2) of host memory the engine keeps (n-gram rows) unless the mode is off; Err(reason) when not locked.
pub fn lock_host(p: *const u8, len: usize) -> std::result::Result<(), String> {
    if requested() == Mode::Off {
        return Err("mlock off".into());
    }
    // SAFETY: plain query
    let lim = unsafe {
        let mut r: libc::rlimit = std::mem::zeroed();
        libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r);
        r.rlim_cur
    };
    let have = LOCKED.load(Ordering::Relaxed);
    if lim != libc::RLIM_INFINITY && have + len as u64 > lim as u64 {
        return Err(format!(
            "RLIMIT_MEMLOCK is {:.0} MB (raise it: ulimit -l unlimited, docker --ulimit memlock=-1)",
            lim as f64 / 1e6
        ));
    }
    // SAFETY: the caller's mapping of len bytes
    if unsafe { libc::mlock(p as *const libc::c_void, len) } != 0 {
        return Err(format!("mlock: {}", std::io::Error::last_os_error()));
    }
    LOCKED.fetch_add(len as u64, Ordering::Relaxed);
    Ok(())
}

/// Undoes [`lock_host`] (before the memory is freed).
pub fn unlock_host(p: *const u8, len: usize) {
    // SAFETY: the caller's mapping of len bytes, locked by lock_host
    if unsafe { libc::munlock(p as *const libc::c_void, len) } == 0 {
        LOCKED.fetch_sub(len as u64, Ordering::Relaxed);
    }
}

/// The mode the server's memory estimate assumes: off (see the module docs).
pub fn mode() -> Mode {
    Mode::Off
}

/// Bytes locked per kind (cpu: the n-gram rows).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub gpu: u64,
    pub cpu: u64,
    pub snapshots: u64,
}

impl Stats {
    pub fn total(&self) -> u64 {
        self.gpu + self.cpu + self.snapshots
    }
}

pub fn stats() -> Stats {
    Stats { cpu: LOCKED.load(Ordering::Relaxed), ..Stats::default() }
}

pub fn describe() -> String {
    format!(
        "mlock: n-gram rows {:.2} GB locked (device memory and the pinned expert store are not pageable)",
        LOCKED.load(Ordering::Relaxed) as f64 / 1e9
    )
}
