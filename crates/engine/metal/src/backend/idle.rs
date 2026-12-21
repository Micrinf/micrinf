//! The two timers every engine thread runs between commands: the memory-lock retry and the GPU keep-warm.

use std::time::Instant;

use crate::device::gpu::{Error, Gpu, Result};

/// A panic (a bug, or a failed allocation reported as one) fails this command, not the engine thread.
pub(crate) fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
    })
}

/// Locks the memory still pending in crate::device::mlock once the GPU has been idle long enough for Metal to have unwired the
/// residency set (while it holds it wired, the kernel's wiring limit refuses every lock): `idle` after the last GPU
/// work (after the keep-warm window; 45 s; Metal unwires after ~10-30 s), then
/// every [`PinRetry::EVERY`] while something is pending. Also [`PinRetry::EARLY`] after the load, between commands
/// whatever the keep-warm: right after a restart the lock at load can find no room (seen: 0 of 22.9 GB of GPU buffers
/// locked, the system's wiring just at the limit), and a chat that keeps the GPU warm would put the idle retry off for
/// the whole session.
pub(crate) struct PinRetry {
    /// last GPU work (load, generation)
    pub(crate) last: Instant,
    pub(crate) next: Option<Instant>,
    pub(crate) idle: std::time::Duration,
    /// the load, and the early attempts made so far
    pub(crate) start: Instant,
    pub(crate) early: usize,
}

impl PinRetry {
    pub(crate) const EVERY: std::time::Duration = std::time::Duration::from_secs(120);
    /// seconds after the load of the early attempts
    pub(crate) const EARLY: [u64; 4] = [5, 15, 30, 60];

    pub(crate) fn new() -> PinRetry {
        let now = Instant::now();
        let mut p = PinRetry { last: now, next: None, idle: std::time::Duration::from_secs(45), start: now, early: 0 };
        p.gpu_used();
        p
    }

    /// The next early attempt, while something is pending.
    pub(crate) fn early_at(&self) -> Option<Instant> {
        self.next?;
        Self::EARLY.get(self.early).map(|&s| self.start + std::time::Duration::from_secs(s))
    }

    pub(crate) fn gpu_used(&mut self) {
        self.last = Instant::now();
        self.next = (crate::device::mlock::mode() != crate::device::mlock::Mode::Off
            && crate::device::mlock::pending() > 0)
            .then(|| self.last + self.idle);
    }

    /// Time until the next attempt (None: nothing pending); `warm_until`: keep-warm keeps the GPU busy until then.
    pub(crate) fn wait(&self, warm_until: Option<Instant>) -> Option<std::time::Duration> {
        let mut t = self.next?;
        if let Some(u) = warm_until {
            t = t.max(u + self.idle);
        }
        if let Some(e) = self.early_at() {
            t = t.min(e);
        }
        Some(t.saturating_duration_since(Instant::now()))
    }

    pub(crate) fn retry(&mut self) {
        while self.early_at().is_some_and(|t| t <= Instant::now()) {
            self.early += 1;
        }
        let new = crate::device::mlock::lock_pending();
        if new > 0 {
            eprintln!("{}", crate::device::mlock::describe());
        }
        self.next = (crate::device::mlock::pending() > 0).then(|| Instant::now() + Self::EVERY);
    }
}

/// Keep-warm while a conversation is active: after a few seconds without command buffers, macOS takes the GPU
/// mappings of the residency set down, and the next command buffer waits until all ~23 GB are mapped again (measured
/// with a 4 GB set: ~30 ms of start delay after >= 3 s idle, none after 2 s; for the engine ~0.1-0.3 s per request).
/// A one-thread dispatch every [`KeepWarm::INTERVAL`] keeps them up for 300 s after each
/// generation. Cost: one tiny GPU wake-up per second during that window. Off while a part of the experts is to stay
/// unlocked (crate::device::mlock::expert_share): every beat makes Metal hold all buffers wired, so nothing could leave memory.
pub(crate) struct KeepWarm {
    pub(crate) window: std::time::Duration,
    pub(crate) until: Option<Instant>,
    next: Instant,
    k: Option<(crate::device::gpu::Pipeline, crate::device::gpu::Buffer)>,
    failed: bool,
}

impl KeepWarm {
    const INTERVAL: std::time::Duration = std::time::Duration::from_millis(1000);

    pub(crate) fn new() -> KeepWarm {
        KeepWarm {
            window: std::time::Duration::from_secs(300),
            until: None,
            next: Instant::now(),
            k: None,
            failed: false,
        }
    }

    /// A generation ran: keep warm for the window from now.
    pub(crate) fn active(&mut self) {
        if !self.window.is_zero() && !self.failed {
            let now = Instant::now();
            self.until = Some(now + self.window);
            self.next = now + Self::INTERVAL;
        }
    }

    /// Time until the next beat, or None when not keeping warm.
    pub(crate) fn wait(&mut self) -> Option<std::time::Duration> {
        let now = Instant::now();
        match self.until {
            Some(u) if u > now && crate::device::mlock::expert_share() >= 100 => {
                Some(self.next.saturating_duration_since(now))
            }
            _ => {
                self.until = None;
                None
            }
        }
    }

    pub(crate) fn beat(&mut self, gpu: &Gpu) {
        self.next = Instant::now() + Self::INTERVAL;
        let r = (|| -> Result<()> {
            if self.k.is_none() {
                let lib = gpu.compile("kernel void keep_warm(device uint *a [[buffer(0)]]) { a[0] += 1u; }")?;
                self.k = Some((gpu.pipeline(&lib, "keep_warm")?, gpu.buffer(16)?));
            }
            let (p, b) = self.k.as_ref().unwrap();
            gpu.run(|enc| enc.dispatch(p, &[crate::device::gpu::Arg::from(b)], [1, 1, 1], [1, 1, 1]))?;
            Ok(())
        })();
        if let Err(err) = r {
            eprintln!("warning: keep-warm off: {err}");
            self.failed = true;
            self.until = None;
        }
    }
}
