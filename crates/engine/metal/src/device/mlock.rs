//! Memory pinning with `mlock`: keeps the engine's memory wired so that macOS cannot compress or swap it while the
//! engine is idle.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, Once};

extern "C" {
    fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
    fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32;
    fn getrlimit(resource: i32, rlp: *mut RLimit) -> i32;
    fn setrlimit(resource: i32, rlp: *const RLimit) -> i32;
    fn sysctlbyname(
        name: *const std::ffi::c_char,
        oldp: *mut std::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut std::ffi::c_void,
        newlen: usize,
    ) -> i32;
    fn getpagesize() -> i32;
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
}

#[repr(C)]
struct RLimit {
    cur: u64,
    max: u64,
}
const RLIMIT_MEMLOCK: i32 = 6;

/// Kept free below the system's user wiring limit (for other processes' wiring, Metal's residency wiring of another
/// GPU process, and the kernel's growth).
pub const HEADROOM: u64 = 3 << 30;

/// The Metal residency set (gpu.rs) does not do this: it makes the allocations resident for the GPU while command
/// buffers run, but between requests the kernel may compress / swap shared-storage GPU memory like any other page
/// (measured on a 32 GB M5 under memory pressure: 18.8 of the daemon's 23.2 GB of GPU buffers compressed or swapped
/// two minutes after a request, and the next prefill of 14 tokens took 82 s to page it back in). `mlock` on the CPU
/// mapping of a shared `MTLBuffer` does wire its pages (the system's wired page count grows by the buffer size).
///
/// Measured (32 GB M5, macOS 26.6): Metal wires every buffer of the residency set while command buffers run
/// (system wired memory 27.8 GB right after the model loaded) and unwires them after ~10-30 s without GPU work
/// (2.7 GB wired 33 s later): from then on they can be compressed / swapped. `mlock` on pages Metal holds wired adds
/// nothing to the wired count, but the kernel checks every user wiring against `vm.global_user_wire_limit` (~79 % of
/// the memory) over ALL wired pages, Metal's included: while the GPU is busy (or just was) every lock is refused.
///
/// So locking happens when the GPU is idle: regions are registered when allocated; [`lock_pending`] locks what is
/// not locked yet, in [`Prio`] order, as far as the limit allows; the engine thread calls it after loading and again
/// whenever the GPU has been idle long enough for Metal to have unwired (backend.rs, until nothing is pending).
/// CPU-side regions (n-gram tables) are also tried at once when registered (during the load, before the GPU runs).
/// Once locked, a region stays locked through GPU activity (Metal's wiring of the same pages costs nothing more).
/// Before the first command buffer of a load, [`lock_before_gpu`] locks step by step: nothing is wired by Metal yet, and
/// other apps get the time to leave memory.
/// Buffers are locked whole: when a command buffer runs, Metal makes every allocation of the residency set resident
/// in full, so a KV cache locked only up to its used rows still has its (compressed) unused rows paged in after an
/// idle period (measured: 1.8 GB of unlocked GPU memory compressed, all of it decompressed by the next 24-token
/// prefill, 296 ms before the GPU started).
///
/// Priority (mode [`Mode::All`]):
/// 1. [`Prio::Ngram`]: the n-gram resident tiers (CPU memory: 16 random rows per token, every prefill and decode step);
/// 2. [`Prio::Hot`]: GPU buffers used by every step (dense weights, lm_head, MTP head, activations, chunk buffers);
/// 3. [`Prio::Experts`]: the routed-expert banks (16.5 GB);
/// 4. [`Prio::State`]: capacity-sized buffers (KV / indexer caches, MTP cache, long-context scores; mostly unused rows);
/// 5. [`Prio::Snapshot`]: the prefix-cache snapshots (host copies of the filled KV prefix), while they live, within
///    [`snapshot_cap`].
///
/// [`expert_share`] percent of each expert bank are locked, from its start; the rest stays pageable. The default is all
/// of them, and none with [`Mode::NonExperts`], the default on Macs with less than 32 GiB of memory.
/// [`Mode::Cpu`] locks only the CPU-side data (n-gram tiers, snapshots).
///
/// On a 32 GB Mac about 24 GB fit below the limit, less than the engine's ~27 GB at the default context: the rest
/// (in priority order: part of the expert banks, the KV caches, snapshots) stays pageable. Each lock leaves
/// [`HEADROOM`] (3 GiB) below the limit, and the total is capped at the physical memory minus 6 GiB.
///
/// The system's wired total is checked before every lock: when the wired pages plus the lock would pass the limit minus
/// the headroom (another model loaded, e.g. a second server), the lock is shortened to what fits or skipped, with a
/// warning (two servers that each locked ~22 GB wired all memory and the kernel watchdog panicked). The wired count
/// lags behind fresh locks (measured: 7.2 GB just after locking 22 GB, 27.0 GB 25 s later), so within one
/// [`lock_pending`] the bytes this process just locked are added to the count sampled before it started.
/// The soft `RLIMIT_MEMLOCK` is raised to the hard limit. A lock that does not fit is shortened to what fits (whole
/// pages) or left for the next attempt; never fatal.
///
/// Configuration: `MICRINF_MLOCK` = `all` | `non-experts` | `cpu` | `off` (also `0`), or [`configure`] before the engine
/// loads (`micrinf serve --no-mlock`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off = 0,
    /// CPU-side data only (n-gram tiers, snapshots)
    Cpu = 1,
    /// CPU-side data and every GPU buffer
    All = 2,
    /// As `All`, but the routed experts stay pageable unless [`set_expert_share`] says otherwise. Shared experts are
    /// fixed weights.
    NonExperts = 3,
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Mode, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "all" | "true" => Ok(Mode::All),
            "non-experts" => Ok(Mode::NonExperts),
            "cpu" => Ok(Mode::Cpu),
            "0" | "off" | "none" | "false" => Ok(Mode::Off),
            o => Err(format!("mlock mode must be all, non-experts, cpu or off, got {o:?}")),
        }
    }
}

/// What a lock is for (accounting, and what [`Mode::Cpu`] locks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gpu,
    Cpu,
    Snapshot,
}

/// Lock order of the registered regions (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Prio {
    Ngram = 0,
    Hot = 1,
    Experts = 2,
    State = 3,
    Snapshot = 4,
}

const UNSET: u8 = 255;
static MODE: AtomicU8 = AtomicU8::new(UNSET);
static EXPERT_SHARE: AtomicU8 = AtomicU8::new(UNSET);
static INIT: Once = Once::new();
static CAP: AtomicU64 = AtomicU64::new(0);
static GLOBAL_LIMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static SNAP_CAP: AtomicU64 = AtomicU64::new(0);
static LOCKED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static SKIPPED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static WARNED: [AtomicBool; 3] = [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];

struct Region {
    addr: usize,
    kind: Kind,
    prio: Prio,
    seq: usize,
    /// bytes to lock from addr
    want: usize,
    /// bytes locked from the page-aligned start (a page multiple; a prefix of the target)
    locked: usize,
}

impl Region {
    /// page-aligned start and the bytes from it that cover [addr, addr + want)
    fn target(&self) -> (usize, usize) {
        if self.want == 0 {
            return (span(self.addr, 1).0, 0);
        }
        let (a, n) = span(self.addr, self.want);
        match self.prio {
            Prio::Experts => (a, part(n, expert_share())),
            _ => (a, n),
        }
    }
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());
/// system wired bytes when the last [`lock_pending`] started (what decided how much could be locked; the count right
/// after locking GPU memory is not reliable: measured 7.2 GB just after locking 22 GB, 27.0 GB 25 s later)
static WIRED_BEFORE: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Smallest region worth locking (smaller allocations share pages with other heap data).
const MIN_BYTES: usize = 256 << 10;

/// Sets the mode (call before the engine allocates; later calls only affect later allocations).
pub fn configure(mode: Mode) {
    MODE.store(mode as u8, Ordering::SeqCst);
    init();
}

fn default_mode(physical: Option<u64>) -> Mode {
    match physical {
        Some(n) if n < 32 << 30 => Mode::NonExperts,
        _ => Mode::All,
    }
}

pub fn mode() -> Mode {
    let m = MODE.load(Ordering::Relaxed);
    let m = if m == UNSET {
        let automatic = || default_mode(sysctl_u64("hw.memsize"));
        let m = match std::env::var("MICRINF_MLOCK").ok().as_deref().map(str::trim) {
            None | Some("") => automatic(),
            Some(value) => value.parse::<Mode>().unwrap_or_else(|e| {
                eprintln!("warning: MICRINF_MLOCK: {e}; using hardware default");
                automatic()
            }),
        };
        // a concurrent configure() wins
        let _ = MODE.compare_exchange(UNSET, m as u8, Ordering::SeqCst, Ordering::SeqCst);
        MODE.load(Ordering::SeqCst)
    } else {
        m
    };
    match m {
        0 => Mode::Off,
        1 => Mode::Cpu,
        3 => Mode::NonExperts,
        _ => Mode::All,
    }
}

/// `share` percent of `n` bytes in whole pages (nothing when that is too little to be worth locking).
fn part(n: usize, share: u8) -> usize {
    let bytes = if share >= 100 { n } else { n / 100 * share as usize / page() * page() };
    if bytes < MIN_BYTES {
        0
    } else {
        bytes
    }
}

/// The share of the routed experts to keep locked, in percent.
pub fn expert_share() -> u8 {
    match EXPERT_SHARE.load(Ordering::Relaxed) {
        UNSET if mode() == Mode::NonExperts => 0,
        UNSET => 100,
        share => share,
    }
}

/// Sets [`expert_share`] (None: by the mode), also while the engine runs: what is locked beyond it is unlocked now; more
/// is locked by a thread of its own in a few attempts, because the limit refuses locks until Metal has unwired the
/// buffers (what is left then is locked after the next request).
pub fn set_expert_share(share: Option<u8>) {
    EXPERT_SHARE.store(share.map_or(UNSET, |s| s.min(100)), Ordering::Relaxed);
    let mut regs = REGIONS.lock().unwrap();
    for r in regs.iter_mut() {
        let (a, n) = r.target();
        if r.locked > n {
            // SAFETY: whole pages this region locked; registered regions stay mapped until forgotten, and we hold the
            // registry
            unsafe { munlock((a + n) as *const _, r.locked - n) };
            LOCKED[r.kind as usize].fetch_sub((r.locked - n) as u64, Ordering::Relaxed);
            r.locked = n;
        }
    }
    let more = regs.iter().any(|r| r.prio == Prio::Experts && r.locked < r.target().1);
    drop(regs);
    if more {
        let set = EXPERT_SHARE.load(Ordering::Relaxed);
        std::thread::spawn(move || {
            for wait in [0, 5, 10, 20, 30] {
                std::thread::sleep(std::time::Duration::from_secs(wait));
                if EXPERT_SHARE.load(Ordering::Relaxed) != set || pending() == 0 {
                    return;
                }
                lock_unless_paused();
            }
        });
    }
}

pub(crate) fn sysctl_u64(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v = 0u64;
    let mut n = std::mem::size_of::<u64>();
    // SAFETY: `c` is NUL-terminated; oldp / oldlenp describe the 8 bytes of `v` (a 4-byte value fills the low half on
    // this little-endian target, the upper bytes stay 0); no new value
    let r = unsafe { sysctlbyname(c.as_ptr(), &mut v as *mut u64 as *mut _, &mut n, std::ptr::null_mut(), 0) };
    (r == 0).then_some(v)
}

/// A string value of sysctl (None: no such name).
pub(crate) fn sysctl_string(name: &str) -> Option<String> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v = [0u8; 256];
    let mut n = v.len();
    // SAFETY: `c` is NUL-terminated; oldp / oldlenp describe the bytes of `v`; no new value
    let r = unsafe { sysctlbyname(c.as_ptr(), v.as_mut_ptr() as *mut _, &mut n, std::ptr::null_mut(), 0) };
    (r == 0).then(|| String::from_utf8_lossy(&v[..n]).trim_end_matches('\0').to_string())
}

fn init() {
    INIT.call_once(|| {
        // SAFETY: getrlimit / setrlimit on this process with pointers to live RLimit values (the C struct rlimit:
        // two 64-bit fields); both results are checked
        unsafe {
            let mut rl = RLimit { cur: 0, max: 0 };
            if getrlimit(RLIMIT_MEMLOCK, &mut rl) == 0 && rl.cur < rl.max {
                let want = RLimit { cur: rl.max, max: rl.max };
                if setrlimit(RLIMIT_MEMLOCK, &want) != 0 {
                    eprintln!("warning: mlock: could not raise RLIMIT_MEMLOCK from {} to {}", rl.cur, rl.max);
                }
            }
        }
        let gib = 1u64 << 30;
        let mut global = u64::MAX;
        for k in ["vm.user_wire_limit", "vm.global_user_wire_limit"] {
            if let Some(v) = sysctl_u64(k) {
                global = global.min(v);
            }
        }
        GLOBAL_LIMIT.store(global, Ordering::SeqCst);
        let mut cap = u64::MAX;
        if let Some(m) = sysctl_u64("hw.memsize") {
            cap = m.saturating_sub(6 * gib);
        }
        CAP.store(cap, Ordering::SeqCst);
        SNAP_CAP.store(2 * gib, Ordering::SeqCst);
    });
}

/// Total bytes the locks of this process may hold (physical memory - 6 GiB).
pub fn cap() -> u64 {
    init();
    CAP.load(Ordering::Relaxed)
}

/// Bytes the snapshot locks may hold (2 GiB).
pub fn snapshot_cap() -> u64 {
    init();
    SNAP_CAP.load(Ordering::Relaxed)
}

/// The host port, fetched once: every `mach_host_self()` call adds a user reference to the send right, which is
/// never released (this is called for every region at every lock attempt).
fn host_port() -> u32 {
    static HOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    // SAFETY: no arguments; returns a send right to the host port of this task
    *HOST.get_or_init(|| unsafe { mach_host_self() })
}

/// Wired bytes of the whole system now (host_statistics64 wire_count).
fn wired_now() -> Option<u64> {
    let mut buf = [0u64; 19];
    let mut count = 38u32;
    // SAFETY: flavor HOST_VM_INFO64 (4) writes at most `count` = HOST_VM_INFO64_COUNT (38) natural_t, the 152 bytes
    // of `buf` (vm_statistics64, 8-byte aligned like `buf`); the call only writes through the two pointers
    let r = unsafe { host_statistics64(host_port(), 4, buf.as_mut_ptr() as *mut i32, &mut count) };
    // wire_count: the 4th natural_t
    (r == 0).then(|| (buf[1] >> 32) * page() as u64)
}

fn enabled(policy: Mode, kind: Kind) -> bool {
    match policy {
        Mode::Off => false,
        Mode::Cpu => kind != Kind::Gpu,
        Mode::All | Mode::NonExperts => true,
    }
}

pub(crate) fn page() -> usize {
    // SAFETY: no arguments, no side effects
    (unsafe { getpagesize() }).max(4096) as usize
}

/// Page range covering [ptr, ptr + len) (mlock works on whole pages).
fn span(ptr: usize, len: usize) -> (usize, usize) {
    let p = page();
    let a = ptr & !(p - 1);
    let e = (ptr + len).div_ceil(p) * p;
    (a, e - a)
}

fn total_locked() -> u64 {
    LOCKED.iter().map(|x| x.load(Ordering::Relaxed)).sum()
}

/// Warning (once per kind) for a lock cut by the system's wired total.
fn warn_wired(kind: Kind, wired: u64, want: u64, fit: u64, limit: u64) {
    let gb = |b: u64| b as f64 / 1e9;
    warn_once(
        kind,
        format!(
            "system wired {:.1} GB + this lock {:.1} GB would pass the wiring limit {:.1} GB minus {:.0} GB headroom \
             (another model loaded?): locking {:.1} GB",
            gb(wired),
            gb(want),
            gb(limit),
            gb(HEADROOM),
            gb(fit)
        ),
    );
}

fn warn_once(kind: Kind, msg: String) {
    if !WARNED[kind as usize].swap(true, Ordering::Relaxed) {
        eprintln!("note: mlock ({kind:?}): {msg}; the rest stays pageable (not reported again)");
    }
}

/// Locks as much of [addr, addr + len) as the budget allows (whole pages from the start). Returns the locked bytes.
///
/// # Safety
/// The range must be mapped memory of this process.
unsafe fn lock_span(addr: usize, len: usize, kind: Kind) -> usize {
    let (a, n) = span(addr, len);
    // SAFETY: [a, a + n) is the page span of the caller's mapped range
    unsafe { lock_at(a, n, kind, MIN_BYTES, 0) }
}

/// Bytes a lock of `want` bytes may take with `wired` bytes wired system-wide and the user wiring limit `limit`:
/// everything up to `limit - HEADROOM`, nothing past it.
fn wire_room(limit: u64, wired: u64, want: u64) -> u64 {
    want.min(limit.saturating_sub(HEADROOM).saturating_sub(wired))
}

/// Locks as much of the page-aligned [a, a + n) as the budget allows, from its start, at least `min` bytes.
/// `wired_floor`: a lower bound of the system's wired bytes (the count sampled before a [`lock_pending`] plus what it
/// locked since; the live count lags behind fresh locks).
///
/// # Safety
/// The range must be mapped memory of this process.
unsafe fn lock_at(a: usize, n: usize, kind: Kind, min: usize, wired_floor: u64) -> usize {
    let p = page() as u64;
    let mut room = cap().saturating_sub(total_locked());
    let limit = GLOBAL_LIMIT.load(Ordering::Relaxed);
    if let Some(w) = wired_now() {
        let w = w.max(wired_floor);
        let fit = wire_room(limit, w, n as u64);
        if fit < (n as u64).min(room) && fit < n as u64 {
            warn_wired(kind, w, n as u64, fit, limit);
        }
        room = room.min(fit);
    }
    if kind == Kind::Snapshot {
        room = room.min(snapshot_cap().saturating_sub(LOCKED[Kind::Snapshot as usize].load(Ordering::Relaxed)));
    }
    let mut want = (n as u64).min(room) / p * p;
    // the kernel may still refuse (other wiring meanwhile): shorten
    while want >= min.max(page()) as u64 {
        // SAFETY: a prefix (whole pages) of the caller's mapped range; mlock only changes the pages' wiring, and its
        // result is checked
        if unsafe { mlock(a as *const _, want as usize) } == 0 {
            LOCKED[kind as usize].fetch_add(want, Ordering::Relaxed);
            return want as usize;
        }
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() != Some(35) && e.raw_os_error() != Some(12) {
            warn_once(kind, format!("mlock of {:.0} MB failed: {e}", want as f64 / 1e6));
            SKIPPED[kind as usize].fetch_add(n as u64, Ordering::Relaxed);
            break;
        }
        want = want / 2 / p * p;
    }
    0
}

/// Registers [ptr, ptr + len) for locking by [`lock_pending`] (CPU-side regions are also tried at once). Release with
/// [`forget`] before the memory is freed.
///
/// # Safety
/// The range must stay mapped until [`forget`] (or forever).
pub unsafe fn register(ptr: *const u8, len: usize, kind: Kind, prio: Prio) {
    if len < MIN_BYTES || !enabled(mode(), kind) {
        return;
    }
    let addr = ptr as usize;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) as usize;
    let mut regs = REGIONS.lock().unwrap();
    // SAFETY: the caller's range is mapped (this function's contract)
    let locked = if kind == Kind::Cpu { unsafe { lock_span(addr, len, kind) } } else { 0 };
    regs.push(Region { addr, kind, prio, seq, want: len, locked });
}

/// Unlocks and unregisters the region registered at `ptr` (no-op if none).
///
/// # Safety
/// The range must still be mapped.
pub unsafe fn forget(ptr: *const u8) {
    let mut regs = REGIONS.lock().unwrap();
    if let Some(i) = regs.iter().position(|r| r.addr == ptr as usize) {
        let r = regs.swap_remove(i);
        if r.locked > 0 {
            let (a, _) = r.target();
            // SAFETY: the pages this region locked, still mapped (the caller's contract); a failure (the range was
            // unmapped) would leave nothing locked anyway
            unsafe { munlock(a as *const _, r.locked) };
            LOCKED[r.kind as usize].fetch_sub(r.locked as u64, Ordering::Relaxed);
        }
    }
}

// The single Metal worker owns idle transitions. Keep registrations alive so
// the same pages can be pinned again without rebuilding any engine state.
static IDLE_MINUTES: AtomicU64 = AtomicU64::new(10);
static PAUSED: AtomicBool = AtomicBool::new(false);

pub fn set_idle_minutes(minutes: u32) {
    IDLE_MINUTES.store(minutes.into(), Ordering::Relaxed);
}
pub fn idle_minutes() -> u64 {
    IDLE_MINUTES.load(Ordering::Relaxed)
}
pub fn paused() -> bool {
    PAUSED.load(Ordering::Acquire)
}

/// Releases the locks (the registrations stay): the engine thread calls it after the idle time, [`resume`] on the next request.
pub fn pause() {
    let mut regs = REGIONS.lock().unwrap();
    for r in regs.iter_mut().filter(|r| r.locked > 0) {
        let (a, _) = r.target();
        // SAFETY: the registry lock prevents forget and deallocation while
        // we release the exact prefix previously pinned by lock_pending.
        if unsafe { munlock(a as *const _, r.locked) } == 0 {
            LOCKED[r.kind as usize].fetch_sub(r.locked as u64, Ordering::Relaxed);
            r.locked = 0;
        } else {
            eprintln!("idle munlock failed: {}", std::io::Error::last_os_error());
        }
    }
    PAUSED.store(true, Ordering::Release);
}

pub(crate) fn clear_pause() {
    PAUSED.store(false, Ordering::Release);
}
/// Locks again what [`pause`] released (as far as the limits allow now).
pub fn resume() {
    clear_pause();
    lock_pending();
}

/// Whether a region is registered at `addr` (tests).
#[cfg(test)]
pub(crate) fn registered(addr: usize) -> bool {
    REGIONS.lock().unwrap().iter().any(|r| r.addr == addr)
}

/// Locks the registered regions that are not locked yet, in priority order, as far as the limits allow (call while
/// the GPU is idle: see the module docs). Returns the bytes newly locked.
pub fn lock_pending() -> u64 {
    lock_regions(&mut REGIONS.lock().unwrap())
}

/// [`lock_pending`], but nothing while the engine thread has the locks released ([`pause`] sets that with the registry
/// held).
fn lock_unless_paused() {
    let mut regs = REGIONS.lock().unwrap();
    if !paused() {
        lock_regions(&mut regs);
    }
}

fn lock_regions(regs: &mut [Region]) -> u64 {
    let w0 = wired_now().unwrap_or(0);
    WIRED_BEFORE.store(w0, Ordering::Relaxed);
    let mut order: Vec<usize> = (0..regs.len()).filter(|&i| regs[i].locked < regs[i].target().1).collect();
    order.sort_by_key(|&i| (regs[i].prio, regs[i].seq));
    let mut new = 0;
    for i in order {
        let r = &regs[i];
        let (a, t) = r.target();
        // a region never locked needs MIN_BYTES to be worth it; the growth of a locked one any whole pages
        let min = if r.locked == 0 { MIN_BYTES } else { page() };
        // SAFETY: registered regions are mapped until forgotten (register's contract; GPU buffers forget theirs before
        // they are released, gpu::Pin), and we hold the registry lock, so none is forgotten meanwhile
        let l = unsafe { lock_at(a + r.locked, t - r.locked, r.kind, min, w0 + new) };
        regs[i].locked += l;
        new += l as u64;
    }
    new
}

/// Bytes locked so far and to lock while [`lock_before_gpu`] runs (total 0: it does not).
static MAKING_ROOM: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// `(locked, to lock)` while a model that was just read is being locked piece by piece.
pub fn making_room() -> Option<(u64, u64)> {
    let [done, total] = [0, 1].map(|i| MAKING_ROOM[i].load(Ordering::Relaxed));
    (total > 0).then_some((done.min(total), total))
}

/// Locks the registered regions in small steps before the first command buffer, for at most `limit`. That command
/// buffer makes every buffer resident at once: with other apps in memory it failed ("Insufficient Memory", measured
/// with 19.6 GB available of the 22.8 needed) because macOS had no time to compress or swap them. Each step here
/// waits until its pages are in memory, so the others leave one after another. Returns the bytes newly locked.
pub fn lock_before_gpu(limit: std::time::Duration) -> u64 {
    if mode() == Mode::Off {
        return 0;
    }
    init();
    let t0 = std::time::Instant::now();
    let w0 = wired_now().unwrap_or(0);
    WIRED_BEFORE.store(w0, Ordering::Relaxed);
    let mut regs = REGIONS.lock().unwrap();
    let mut order: Vec<usize> = (0..regs.len()).filter(|&i| regs[i].locked < regs[i].target().1).collect();
    order.sort_by_key(|&i| (regs[i].prio, regs[i].seq));
    let want: u64 = order.iter().map(|&i| (regs[i].target().1 - regs[i].locked) as u64).sum();
    let room = wire_room(GLOBAL_LIMIT.load(Ordering::Relaxed), w0, cap().saturating_sub(total_locked()));
    MAKING_ROOM[0].store(0, Ordering::Relaxed);
    MAKING_ROOM[1].store(want.min(room), Ordering::Relaxed);
    let mut new = 0;
    'regions: for i in order {
        loop {
            let r = &regs[i];
            let (a, t) = r.target();
            let step = next_step(t - r.locked);
            if step == 0 {
                break;
            }
            if t0.elapsed() >= limit || new + step as u64 > room {
                break 'regions;
            }
            // SAFETY: as in `lock_pending`: registered regions stay mapped until forgotten, and we hold the registry
            let l = unsafe { lock_at(a + r.locked, step, r.kind, page(), w0 + new) };
            regs[i].locked += l;
            new += l as u64;
            MAKING_ROOM[0].store(new, Ordering::Relaxed);
            if l < step {
                break; // refused: the engine's worker tries again once the GPU is idle
            }
        }
    }
    MAKING_ROOM[1].store(0, Ordering::Relaxed);
    new
}

/// The next step of a region with `left` bytes to lock: 256 MB, without a tiny rest.
fn next_step(left: usize) -> usize {
    const STEP: usize = 256 << 20;
    if left < STEP + MIN_BYTES {
        left
    } else {
        STEP
    }
}

/// Wired bytes of the whole system now (None: unknown). `micrinf stop` waits for a stopped server's wired memory to
/// be released before a new one starts (its locks would be refused otherwise: the wiring limit counts every wired
/// page).
pub fn system_wired() -> Option<u64> {
    wired_now()
}

/// Bytes registered but not locked.
pub fn pending() -> u64 {
    REGIONS.lock().unwrap().iter().map(|r| (r.target().1 - r.locked.min(r.target().1)) as u64).sum()
}

/// Bytes the system's user-wiring limit leaves now (minus [`HEADROOM`]); low while Metal holds the GPU buffers wired.
pub fn room() -> u64 {
    init();
    wire_room(GLOBAL_LIMIT.load(Ordering::Relaxed), wired_now().unwrap_or(u64::MAX), u64::MAX)
}

/// Locks [ptr, ptr + len) now (as much as fits). Returns the locked byte count (0: not locked); pass it to [`unlock`]
/// before the memory is freed.
///
/// # Safety
/// The range must be mapped memory of this process.
pub unsafe fn lock(ptr: *const u8, len: usize, kind: Kind) -> usize {
    if len < MIN_BYTES || !enabled(mode(), kind) {
        return 0;
    }
    // SAFETY: the caller's range is mapped (this function's contract)
    unsafe { lock_span(ptr as usize, len, kind) }
}

/// Undoes a [`lock`] that returned `locked` (> 0) for the same range.
///
/// # Safety
/// The range must still be mapped.
pub unsafe fn unlock(ptr: *const u8, len: usize, locked: usize, kind: Kind) {
    if locked == 0 {
        return;
    }
    let (a, _) = span(ptr as usize, len);
    // SAFETY: the pages `lock` locked for this range, still mapped (the caller's contract)
    unsafe { munlock(a as *const _, locked) };
    LOCKED[kind as usize].fetch_sub(locked as u64, Ordering::Relaxed);
}

/// Bytes currently locked, by kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub mode_on: bool,
    pub gpu: u64,
    pub cpu: u64,
    pub snapshots: u64,
    /// requested but not locked (budget or failure), cumulative
    pub skipped: u64,
    pub cap: u64,
}

impl Stats {
    pub fn total(&self) -> u64 {
        self.gpu + self.cpu + self.snapshots
    }
}

pub fn stats() -> Stats {
    let l = |k: Kind| LOCKED[k as usize].load(Ordering::Relaxed);
    Stats {
        mode_on: mode() != Mode::Off,
        gpu: l(Kind::Gpu),
        cpu: l(Kind::Cpu),
        snapshots: l(Kind::Snapshot),
        skipped: SKIPPED.iter().map(|x| x.load(Ordering::Relaxed)).sum(),
        cap: cap(),
    }
}

/// One line for logs.
pub fn describe() -> String {
    let s = stats();
    if !s.mode_on {
        return "memory pinning (mlock) off".into();
    }
    let mb = |b: u64| b as f64 / 1e6;
    let pending = pending();
    format!(
        "memory pinning (mlock, {:?}): {:.0} MB locked (GPU buffers {:.0} MB, n-gram tiers {:.0} MB, snapshots {:.0} MB), \
         {:.0} MB registered but not locked, system wiring limit {:.0} MB, system wired {:.0} MB before this attempt",
        mode(),
        mb(s.total()),
        mb(s.gpu),
        mb(s.cpu),
        mb(s.snapshots),
        mb(pending),
        mb(GLOBAL_LIMIT.load(Ordering::Relaxed)),
        mb(WIRED_BEFORE.load(Ordering::Relaxed))
    )
}

/// A byte vector registered for locking while it lives (prefix-cache snapshots: [`Prio::Snapshot`], locked by
/// [`lock_pending`] within the snapshot cap), unlocked on drop.
pub struct LockedBytes {
    v: Vec<u8>,
    kind: Kind,
}

impl LockedBytes {
    pub fn new(v: Vec<u8>, kind: Kind) -> LockedBytes {
        // SAFETY: the vector's heap block (v.len() bytes), which stays allocated while `v` lives: LockedBytes never
        // reallocates it (no push through Deref), and Drop forgets it before the vector is freed
        unsafe { register(v.as_ptr(), v.len(), kind, Prio::Snapshot) };
        LockedBytes { v, kind }
    }
}

impl std::ops::Deref for LockedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.v
    }
}

impl std::ops::DerefMut for LockedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.v
    }
}

impl Clone for LockedBytes {
    fn clone(&self) -> Self {
        LockedBytes::new(self.v.clone(), self.kind)
    }
}

impl Drop for LockedBytes {
    fn drop(&mut self) {
        // SAFETY: the block is still allocated (the vector is freed after this)
        unsafe { forget(self.v.as_ptr()) };
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// the tests that count locked bytes or allocate what a lock may catch run one at a time
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn mode_parse() {
        assert_eq!("".parse::<Mode>(), Ok(Mode::All));
        assert_eq!("cpu".parse::<Mode>(), Ok(Mode::Cpu));
        assert_eq!("0".parse::<Mode>(), Ok(Mode::Off));
        assert!("bogus".parse::<Mode>().is_err());
    }

    #[test]
    fn physical_memory_policy() {
        for gib in [16u64, 24] {
            let policy = default_mode(Some(gib << 30));
            assert_eq!(policy, Mode::NonExperts);
            assert!([Kind::Cpu, Kind::Gpu, Kind::Snapshot].iter().all(|&k| enabled(policy, k)));
        }
        for physical in [None, Some(32 << 30), Some(48 << 30)] {
            assert_eq!(default_mode(physical), Mode::All);
        }
        assert_eq!("non-experts".parse::<Mode>(), Ok(Mode::NonExperts));
        assert!(enabled(Mode::All, Kind::Gpu));
        assert!(!enabled(Mode::Cpu, Kind::Gpu));
        assert!(!enabled(Mode::Off, Kind::Cpu));
    }

    #[test]
    fn part_of_a_bank() {
        let (p, n) = (page(), 1000 * page());
        assert_eq!((part(n, 100), part(n + p, 50), part(n, 0)), (n, n / 2, 0));
        assert_eq!(part(n, 33), 330 * p);
        assert_eq!(part(MIN_BYTES, 50), 0); // too little to be worth it
    }

    /// The share of the experts changes while the engine runs: less is unlocked at once, the other buffers stay.
    #[test]
    fn expert_share_changes_live() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !enabled(mode(), Kind::Gpu) || room() < 64 << 20 {
            eprintln!("skipped: {}", describe());
            return;
        }
        let Ok(gpu) = crate::device::gpu::Gpu::new() else { return };
        let before = stats().gpu;
        let mb = |n: u64| before + (n << 20);
        set_expert_share(Some(100));
        let (experts, other) = (gpu.buffer_prio(16 << 20, Prio::Experts).unwrap(), gpu.buffer(4 << 20).unwrap());
        lock_pending();
        assert_eq!(stats().gpu, mb(20), "{}", describe());
        set_expert_share(Some(50));
        assert!((mb(11)..=mb(12)).contains(&stats().gpu) && pending() == 0, "{}", describe());
        set_expert_share(Some(0));
        assert_eq!(stats().gpu, mb(4));
        set_expert_share(Some(100));
        for _ in 0..100 {
            if stats().gpu == mb(20) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(stats().gpu, mb(20), "{}", describe());
        set_expert_share(None);
        gpu.unpin(&experts);
        gpu.unpin(&other);
        assert_eq!(stats().gpu, before);
    }

    #[test]
    fn wired_total_limits_locks() {
        let gb = 1u64 << 30;
        // a 32 GB Mac: limit ~25.3 GB
        let limit = 25 * gb;
        // alone: 3 GB wired, a 19 GB lock fits (3 + 19 <= 25 - 3)
        assert_eq!(wire_room(limit, 3 * gb, 19 * gb), 19 * gb);
        // a second model holds 20 GB wired: only 2 GB of a 19 GB lock fit, nothing once past the limit - headroom
        assert_eq!(wire_room(limit, 20 * gb, 19 * gb), 2 * gb);
        assert_eq!(wire_room(limit, 23 * gb, 19 * gb), 0);
        assert_eq!(wire_room(limit, 30 * gb, gb), 0);
    }

    #[test]
    fn steps_cover_a_region() {
        for size in [0, page(), 256 << 20, (256 << 20) + page(), (1 << 30) + 5 * page()] {
            let (mut left, mut n) = (size, 0);
            while next_step(left) > 0 {
                left -= next_step(left);
                n += 1;
            }
            assert!(left == 0 && n <= size / (256 << 20) + 1, "{size}: {n} steps");
        }
    }

    #[test]
    fn locks_before_the_gpu_runs() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == Mode::Off {
            return;
        }
        init();
        if room() < 64 << 20 {
            eprintln!("skipped: the system's wiring limit is reached ({})", describe());
            return;
        }
        let before = stats().snapshots;
        let b = LockedBytes::new(vec![3u8; 8 << 20], Kind::Snapshot);
        lock_before_gpu(std::time::Duration::from_secs(5));
        assert!(stats().snapshots >= before + (8 << 20), "{}", describe());
        assert_eq!((b[77], making_room()), (3, None));
        drop(b);
        assert_eq!(stats().snapshots, before);
    }

    #[test]
    fn span_covers_pages() {
        let p = page();
        let (a, n) = span(3 * p + 10, p);
        assert_eq!(a, 3 * p);
        assert_eq!(n, 2 * p);
    }

    #[test]
    fn wired_count_plausible() {
        let w = wired_now().unwrap();
        assert!(w > 100 << 20 && w < sysctl_u64("hw.memsize").unwrap(), "{w}");
    }

    /// GPU buffers are registered at allocation, locked by lock_registered (or at once after it) and released by
    /// unpin (needs a Metal device; 4 MB, well inside any limit)
    #[test]
    fn gpu_buffer_locked_and_unpinned() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !enabled(mode(), Kind::Gpu) {
            return;
        }
        init();
        if room() < 64 << 20 {
            eprintln!("skipped: the system's wiring limit is reached ({})", describe());
            return;
        }
        let Ok(gpu) = crate::device::gpu::Gpu::new() else { return };
        let before = stats().gpu;
        let experts = gpu.buffer_prio(4 << 20, Prio::Experts).unwrap();
        assert!(registered(experts.raw_ptr() as usize));
        gpu.unpin(&experts);
        let b = gpu.buffer(4 << 20).unwrap();
        lock_pending();
        assert!(stats().gpu >= before + (4 << 20), "{}", describe());
        gpu.unpin(&b);
        assert_eq!(stats().gpu, before);
    }

    /// a locked vector is counted while it lives and released on drop (8 MB)
    #[test]
    fn locked_bytes_roundtrip() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == Mode::Off {
            return;
        }
        init();
        if room() < 64 << 20 {
            eprintln!("skipped: the system's wiring limit is reached ({})", describe());
            return;
        }
        let before = stats().snapshots;
        let b = LockedBytes::new(vec![7u8; 8 << 20], Kind::Snapshot);
        let c = b.clone();
        assert_eq!(c[123], 7);
        lock_pending();
        assert!(stats().snapshots >= before + (16 << 20), "{}", describe());
        pause();
        assert!(paused());
        assert_eq!(stats().snapshots, 0);
        assert_eq!(b[123], 7);
        resume();
        assert!(!paused());
        assert!(stats().snapshots >= before + (16 << 20));
        drop(b);
        drop(c);
        assert_eq!(stats().snapshots, before);
    }
}
