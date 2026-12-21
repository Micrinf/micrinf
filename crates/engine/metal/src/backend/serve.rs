//! The engine thread's loop, the same for every family: it waits for a command (or for the keep-warm beat, the
//! memory-lock retry and the idle release, whichever is due first) and hands the command to the family's [`Worker`].

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::idle::{KeepWarm, PinRetry};
use super::Cmd;
use crate::device::gpu::{Gpu, Result};
use crate::device::mlock;

/// What a family does with the commands. It owns the engine; the thread that made it is the one that runs it (Metal
/// objects never leave it).
pub(crate) trait Worker {
    /// the GPU the keep-warm beats on
    fn gpu(&self) -> &Gpu;
    /// no generation is in progress: the locks may be released after the idle time
    fn is_idle(&self) -> bool;
    /// the memory-lock release (idle) drops what only helps the next generation (read-ahead of the SSD tier)
    fn release_idle(&mut self) {}
    /// Whether to resume memory locking before dispatching this command.
    fn uses_gpu(cmd: &Cmd, _cancel: &AtomicBool) -> bool {
        !matches!(cmd, Cmd::Pool(_) | Cmd::SlotBytes(..) | Cmd::Drop(..))
    }
    /// runs `cmd` and answers it; `cancel` is the flag of [`super::MetalBackend::cancel_handle`]. false: it did no work
    /// on the GPU (the idle and lock-retry timers are left as they were)
    fn command(&mut self, cmd: Cmd, warm: &mut KeepWarm, cancel: &AtomicBool) -> bool;
}

/// Opens the model on this thread, tells the caller (`ready`), then serves until the handle is dropped.
pub(crate) fn run<W: Worker>(opened: Result<W>, rx: Receiver<Cmd>, cancel: Arc<AtomicBool>, ready: Sender<Result<()>>) {
    match opened {
        Ok(w) => {
            // the model is loaded: lock what the wiring limit allows now (crate::device::mlock; the GPU buffers
            // usually only once Metal has unwired them, retried by the loop while idle)
            mlock::lock_pending();
            eprintln!("{}", mlock::describe());
            let _ = ready.send(Ok(()));
            serve(w, rx, &cancel);
        }
        Err(e) => {
            let _ = ready.send(Err(e));
        }
    }
}

fn serve<W: Worker>(mut w: W, rx: Receiver<Cmd>, cancel: &AtomicBool) {
    let mut warm = KeepWarm::new();
    let mut pin = PinRetry::new();
    let idle = Duration::from_secs(mlock::idle_minutes() * 60);
    let mut last_work = Instant::now();
    loop {
        // A paused loop blocks on its command channel. Neither keep-warm
        // nor a pending pin retry should wake it. Pool queries are read-only.
        let mut wait = match (warm.wait(), pin.wait(warm.until)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if mlock::paused() {
            wait = None;
        } else if !idle.is_zero() && mlock::mode() != mlock::Mode::Off && w.is_idle() {
            let left = idle.saturating_sub(last_work.elapsed());
            if left.is_zero() {
                warm.until = None;
                w.release_idle();
                mlock::pause();
                continue;
            }
            wait = Some(wait.map_or(left, |d| d.min(left)));
        }
        let cmd = match wait {
            Some(left) => match rx.recv_timeout(left) {
                Ok(c) => c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if warm.wait() == Some(Duration::ZERO) {
                        warm.beat(w.gpu());
                    }
                    if pin.wait(warm.until) == Some(Duration::ZERO) {
                        pin.retry();
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };
        let work = W::uses_gpu(&cmd, cancel);
        if work && mlock::paused() {
            mlock::resume();
            pin = PinRetry::new();
        }
        let did = w.command(cmd, &mut warm, cancel);
        if work && did {
            last_work = Instant::now();
            pin.gpu_used();
        }
    }
    if mlock::paused() {
        mlock::clear_pause();
    }
}
