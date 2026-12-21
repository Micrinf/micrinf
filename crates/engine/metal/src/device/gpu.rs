//! Thin wrapper over objc2-metal: device + queue, runtime library compilation, compute pipelines, shared buffers,
//! one-command-buffer dispatch.
use std::ptr::NonNull;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLAllocation, MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLEvent, MTLGPUFamily,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLIndirectComputeCommand,
    MTLLanguageVersion, MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLPipelineOption, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSharedEvent, MTLSize,
};

pub use micrinf_engine_common::{bytes_of, bytes_of_mut, Error, Pod, Result};

fn ns_err(what: &str, e: &NSError) -> Error {
    Error(format!("{what}: {}", e.localizedDescription()))
}

pub type Device = ProtocolObject<dyn MTLDevice>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;

/// Buffer binding slots of a compute function (Metal's argument table: indices 0..31).
pub const MAX_ARGS: usize = 31;

fn check_args(p: &Pipeline, args: &[Arg]) -> Result<()> {
    if args.len() > MAX_ARGS {
        return Err(Error(format!("{}: {} buffer arguments > {MAX_ARGS}", p.name, args.len())));
    }
    for (i, a) in args.iter().enumerate() {
        if a.offset >= a.buf.len.max(1) {
            return Err(Error(format!("{}: arg {i} offset {} out of range", p.name, a.offset)));
        }
    }
    Ok(())
}

pub struct Gpu {
    pub device: Retained<Device>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// create pipelines usable from indirect command buffers (set before building them)
    pub icb_pipelines: std::cell::Cell<bool>,
    /// Metal 4 residency set attached to the queue: every buffer from [`Gpu::buffer`] / [`Gpu::buffer_no_copy`] is
    /// added (resident for the GPU while command buffers run; between them macOS may still compress or swap the
    /// pages: the buffers are also `mlock`ed, see crate::device::mlock); None if the device refused to create one
    residency: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// allocations added / removed since the last commit of the set
    resid_dirty: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// The default Metal device's `recommendedMaxWorkingSetSize` (bytes): how much memory the GPU can use before
/// performance suffers or command buffers fail with out-of-memory (on Apple silicon ~ the wired-memory limit, which
/// the `iogpu.wired_limit_mb` sysctl raises). None without a Metal device.
pub fn recommended_working_set() -> Option<u64> {
    MTLCreateSystemDefaultDevice().map(|d| d.recommendedMaxWorkingSetSize())
}

/// The default Metal device's name ("Apple M5").
pub fn default_name() -> Option<String> {
    MTLCreateSystemDefaultDevice().map(|d| d.name().to_string())
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Error("no Metal device".into()))?;
        let queue = device.newCommandQueue().ok_or_else(|| Error("newCommandQueue failed".into()))?;
        let residency = {
            let d = MTLResidencySetDescriptor::new();
            d.setLabel(Some(&NSString::from_str("micrinf engine")));
            match device.newResidencySetWithDescriptor_error(&d) {
                Ok(set) => {
                    queue.addResidencySet(&set);
                    Some(set)
                }
                Err(e) => {
                    eprintln!("warning: no residency set ({}): engine buffers are pageable", e.localizedDescription());
                    None
                }
            }
        };
        let gpu = Gpu {
            device,
            queue,
            icb_pipelines: std::cell::Cell::new(false),
            residency,
            resid_dirty: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        // (what the GPU can do is settled before any route is chosen: crate::device::choose)
        crate::device::choose::matrix_units(&gpu);
        Ok(gpu)
    }

    /// Whether the device is of Apple GPU family 10 or later (M5 / A19: the neural accelerators in every GPU core).
    pub(crate) fn supports_apple10(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple10)
    }

    /// Adds `raw` to the residency set; the returned [`Pin`] takes it out again (and forgets its mlock region) when
    /// the buffer's last handle drops.
    fn pin_raw(&self, raw: &Retained<ProtocolObject<dyn MTLBuffer>>) -> std::rc::Rc<Pin> {
        if let Some(set) = &self.residency {
            let a: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**raw);
            set.addAllocation(a);
            self.resid_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        std::rc::Rc::new(Pin {
            raw: raw.clone(),
            set: self.residency.clone(),
            dirty: self.resid_dirty.clone(),
            released: std::cell::Cell::new(false),
        })
    }

    /// Removes a buffer from the residency set (and unlocks it) now, before its last handle drops (which does the
    /// same: [`Pin`]); the memory is freed once the last handle drops and the set is committed
    /// ([`Gpu::sync_residency`]). Idempotent.
    pub fn unpin(&self, b: &Buffer) {
        b.pin.release();
    }

    /// Commits pending residency-set changes and asks for residency now (called before every submission).
    pub fn sync_residency(&self) {
        if let Some(set) = &self.residency {
            if self.resid_dirty.swap(false, std::sync::atomic::Ordering::Relaxed) {
                {
                    set.commit();
                    set.requestResidency();
                };
            }
        }
    }

    /// Bytes in the residency set (0 when pinning is off).
    pub fn pinned_bytes(&self) -> u64 {
        self.residency.as_ref().map(|s| s.allocatedSize()).unwrap_or(0)
    }

    /// Bytes the device has allocated for this process (buffers, textures, pipelines).
    pub fn allocated_bytes(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }

    /// The device name, e.g. "Apple M5".
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// A second handle on the same device and command queue (command buffers of both execute in submission order).
    pub fn share(&self) -> Gpu {
        Gpu {
            device: self.device.clone(),
            queue: self.queue.clone(),
            icb_pipelines: std::cell::Cell::new(self.icb_pipelines.get()),
            residency: self.residency.clone(),
            resid_dirty: self.resid_dirty.clone(),
        }
    }

    /// A handle on the same device and residency set with a command queue of its own: its command buffers may run at
    /// the same time as those of the other queue (the GPU interleaves them; no order between the queues).
    pub fn share_new_queue(&self) -> Result<Gpu> {
        let queue = self.device.newCommandQueue().ok_or_else(|| Error("newCommandQueue failed".into()))?;
        if let Some(set) = &self.residency {
            queue.addResidencySet(set);
        }
        Ok(Gpu {
            device: self.device.clone(),
            queue,
            icb_pipelines: std::cell::Cell::new(self.icb_pipelines.get()),
            residency: self.residency.clone(),
            resid_dirty: self.resid_dirty.clone(),
        })
    }

    /// Buffer-to-buffer copies `(src, dst, bytes)` in one blit command buffer; waits for completion.
    pub fn copy(&self, copies: &[(Arg, Arg, usize)]) -> Result<GpuTime> {
        self.copy_submit(copies)?.wait()
    }

    /// As [`Gpu::copy`] without waiting (later command buffers of the queue see the copies; wait before CPU access).
    pub fn copy_submit(&self, copies: &[(Arg, Arg, usize)]) -> Result<Pending> {
        self.sync_residency();
        objc2::rc::autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| Error("commandBuffer failed".into()))?;
            let enc = cb.blitCommandEncoder().ok_or_else(|| Error("blitCommandEncoder failed".into()))?;
            for (src, dst, n) in copies {
                let fits = |a: &Arg| a.offset.checked_add(*n).is_some_and(|e| e <= a.buf.len);
                if !fits(src) || !fits(dst) {
                    enc.endEncoding();
                    return Err(Error("copy out of range".into()));
                }
                // SAFETY: both ranges lie inside their buffers (checked above, without overflow); the command buffer
                // retains both buffers until it completes
                unsafe {
                    enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &src.buf.raw,
                        src.offset,
                        &dst.buf.raw,
                        dst.offset,
                        *n,
                    )
                };
            }
            enc.endEncoding();
            cb.commit();
            Ok(Pending { cb })
        })
    }

    /// Compiles MSL source with the settings that reproduce MLX 0.32 (macOS 26, M5) bit for bit (measured against MLX
    /// during development): math mode `Safe` (no reassociation / fma contraction) with the framework-default `Fast`
    /// single-precision math functions, Metal 4.0 (needed by the NAX / MetalPerformancePrimitives header; 3.2 gives
    /// the same bits). `setFastMathEnabled(false)` is NOT equivalent: it also selects the precise exp/log, which
    /// changes deltanet_step's state (max 4.8e-7 off).
    pub fn compile(&self, source: &str) -> Result<Library> {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        self.device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
            .map_err(|e| ns_err("Metal compile", &e))
    }

    pub fn pipeline(&self, lib: &Library, function: &str) -> Result<Pipeline> {
        let f = lib
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| Error(format!("function {function} not in library")))?;
        let pso = if self.icb_pipelines.get() {
            let d = MTLComputePipelineDescriptor::new();
            d.setComputeFunction(Some(&f));
            d.setSupportIndirectCommandBuffers(true);
            d.setLabel(Some(&NSString::from_str(function)));
            self.device
                .newComputePipelineStateWithDescriptor_options_reflection_error(&d, MTLPipelineOption::None, None)
                .map_err(|e| ns_err(&format!("pipeline {function}"), &e))?
        } else {
            self.device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| ns_err(&format!("pipeline {function}"), &e))?
        };
        Ok(Pipeline { pso, name: function.to_string() })
    }

    /// Zero-initialized shared (CPU+GPU visible) buffer of `bytes` bytes.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        self.buffer_prio(bytes, crate::device::mlock::Prio::Hot)
    }

    /// `old` (laid out as `blocks` x R rows of `row` bytes) as a new buffer of `blocks` x `rows` rows, rows [0, keep)
    /// of every block copied (the rest zero); None when it already has that size. The new buffer is allocated before
    /// `old` is unpinned (crate::device::mlock), so capacity-sized caches can be resized one buffer at a time while the GPU is
    /// idle (live context resizing); `old`'s memory is freed when the caller drops its last handle.
    pub fn regrow(
        &self,
        old: &Buffer,
        blocks: usize,
        rows: usize,
        row: usize,
        keep: usize,
        prio: crate::device::mlock::Prio,
    ) -> Result<Option<Buffer>> {
        if old.len() == blocks * rows * row {
            return Ok(None);
        }
        let old_rows = old.len() / (blocks * row);
        let new = self.buffer_prio(blocks * rows * row, prio)?;
        let n = keep.min(rows).min(old_rows) * row;
        // SAFETY: the GPU is idle (the caller's contract: resize settles first); `new` is fresh, so the two views are
        // of different buffers; all indexing below is bounds checked
        let (s, d) = unsafe { (old.as_slice::<u8>(), new.as_mut_slice::<u8>()) };
        for k in 0..blocks {
            d[k * rows * row..][..n].copy_from_slice(&s[k * old_rows * row..][..n]);
        }
        self.unpin(old);
        // commit the set now: it holds the removed buffer until then (measured: without this every old cache stayed
        // allocated until the end of a resize, a peak of old + new)
        self.sync_residency();
        Ok(Some(new))
    }

    /// As [`Gpu::buffer`], locked in memory with priority `prio` (crate::device::mlock).
    pub fn buffer_prio(&self, bytes: usize, prio: crate::device::mlock::Prio) -> Result<Buffer> {
        self.buffer_with_lock_prefix(bytes, prio, bytes)
    }

    /// A mixed arena may have a page-aligned tail of pageable routed experts.
    pub(crate) fn buffer_with_lock_prefix(
        &self,
        bytes: usize,
        prio: crate::device::mlock::Prio,
        lock_bytes: usize,
    ) -> Result<Buffer> {
        assert!(lock_bytes <= bytes);
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error(format!("newBuffer({bytes}) failed")))?;
        let pin = self.pin_raw(&raw);
        // SAFETY: the buffer's CPU mapping (shared storage), at least `bytes` long; it stays mapped until the region is
        // forgotten, which `pin` does (unpin, or the last handle's drop) while it still holds the buffer
        unsafe {
            crate::device::mlock::register(
                raw.contents().as_ptr() as *const u8,
                lock_bytes,
                crate::device::mlock::Kind::Gpu,
                prio,
            )
        };
        Ok(Buffer { raw, len: bytes, pin })
    }

    /// Wraps existing memory (e.g. an `mmap` of a weight file) as a shared buffer without copying.
    ///
    /// # Safety
    /// `ptr` must be page aligned (16 KB), `len` a multiple of the page size, and the memory must stay mapped and
    /// unchanged by the CPU while the buffer or any command using it is alive.
    pub unsafe fn buffer_no_copy(&self, ptr: NonNull<u8>, len: usize) -> Result<Buffer> {
        // SAFETY: the caller's contract (page-aligned mapped memory of `len` bytes that outlives the buffer); no
        // deallocator: the memory stays the caller's
        let raw = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                ptr.cast(),
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| Error(format!("newBufferWithBytesNoCopy({len}) failed")))?;
        let pin = self.pin_raw(&raw);
        // SAFETY: the caller keeps the memory mapped while the buffer lives, and `pin` (which holds the buffer)
        // forgets the region before the buffer is released
        unsafe {
            crate::device::mlock::register(
                ptr.as_ptr(),
                len,
                crate::device::mlock::Kind::Gpu,
                crate::device::mlock::Prio::Hot,
            )
        };
        Ok(Buffer { raw, len, pin })
    }

    /// Shared buffer holding a copy of `data`.
    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let b = self.buffer(std::mem::size_of_val(data))?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        unsafe { b.as_mut_slice::<T>() }.copy_from_slice(data);
        Ok(b)
    }

    /// Records commands with `f` into one command buffer (serial compute encoder: each dispatch sees the previous
    /// ones' writes), commits it and waits. Returns the GPU execution time.
    pub fn run(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<GpuTime> {
        self.run_with(MTLDispatchType::Serial, f)
    }

    /// As [`Gpu::run`] with a concurrent encoder: dispatches may overlap unless separated by [`Encoder::barrier`]
    /// (MLX encodes this way, with barriers only between dependent kernels).
    pub fn run_concurrent(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<GpuTime> {
        self.run_with(MTLDispatchType::Concurrent, f)
    }

    fn run_with(&self, ty: MTLDispatchType, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<GpuTime> {
        self.submit_with(ty, f)?.wait()
    }

    /// [`Gpu::run`] without the wait.
    pub fn submit(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Pending> {
        self.submit_with(MTLDispatchType::Serial, f)
    }

    /// As [`Gpu::run_concurrent`] but returns right after the commit: the CPU can work while the GPU runs (buffers the
    /// command buffer uses must stay alive and untouched until [`Pending::wait`]). Command buffers of the queue
    /// execute in submission order.
    pub fn submit_concurrent(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Pending> {
        self.submit_with(MTLDispatchType::Concurrent, f)
    }

    fn submit_with(&self, ty: MTLDispatchType, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Pending> {
        Ok(self.encode_with(ty, f)?.commit())
    }

    /// As [`Gpu::submit_concurrent`] without the commit: the CPU may still write the command buffer's inputs, and
    /// decides when the GPU gets it ([`Encoded::commit`]; dropped, it never runs).
    pub fn encode_concurrent(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Encoded> {
        self.encode_with(MTLDispatchType::Concurrent, f)
    }

    fn encode_with(&self, ty: MTLDispatchType, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Encoded> {
        self.sync_residency();
        objc2::rc::autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| Error("commandBuffer failed".into()))?;
            let enc = cb
                .computeCommandEncoderWithDispatchType(ty)
                .ok_or_else(|| Error("computeCommandEncoder failed".into()))?;
            let r = f(&Encoder { enc: &enc });
            enc.endEncoding();
            r?;
            Ok(Encoded { cb })
        })
    }
}

/// A counter the GPU and the CPU (any thread) both raise and wait for: the order between command queues, and between the
/// GPU and the Neural Engine. Values only grow.
#[derive(Clone)]
pub struct Event {
    raw: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

// SAFETY: a shared event is made to be signalled and waited for from any thread (Metal's documentation); the handle's
// reference count is atomic
unsafe impl Send for Event {}

impl Event {
    /// Raises the counter from the CPU.
    pub fn signal(&self, value: u64) {
        self.raw.setSignaledValue(value);
    }

    pub fn value(&self) -> u64 {
        self.raw.signaledValue()
    }

    /// Waits until the counter is at least `value`; false after `ms` milliseconds.
    pub fn wait(&self, value: u64, ms: u64) -> bool {
        self.raw.waitUntilSignaledValue_timeoutMS(value, ms)
    }
}

impl Gpu {
    pub fn event(&self) -> Result<Event> {
        Ok(Event { raw: self.device.newSharedEvent().ok_or_else(|| Error("newSharedEvent failed".into()))? })
    }

    /// As [`Gpu::submit`] (serial encoder), between events: the commands start once every event of `wait` has its value,
    /// and `signal` is raised when they are done. Blocks while the queue is full, so command buffers must be submitted in
    /// an order in which each can finish with only the ones before it.
    pub fn submit_between(
        &self,
        wait: &[(&Event, u64)],
        signal: Option<(&Event, u64)>,
        f: impl FnOnce(&Encoder) -> Result<()>,
    ) -> Result<Pending> {
        self.sync_residency();
        objc2::rc::autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| Error("commandBuffer failed".into()))?;
            let ev =
                |e: &Event| -> Retained<ProtocolObject<dyn MTLEvent>> { ProtocolObject::from_retained(e.raw.clone()) };
            for (e, v) in wait {
                cb.encodeWaitForEvent_value(&ev(e), *v);
            }
            let enc = cb
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                .ok_or_else(|| Error("computeCommandEncoder failed".into()))?;
            let r = f(&Encoder { enc: &enc });
            enc.endEncoding();
            r?;
            if let Some((e, v)) = signal {
                cb.encodeSignalEvent_value(&ev(e), v);
            }
            cb.commit();
            Ok(Pending { cb })
        })
    }
}

/// A recorded command buffer the GPU does not have yet ([`Gpu::encode_concurrent`]).
#[must_use = "commit the command buffer (dropped, it never runs)"]
pub struct Encoded {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Encoded {
    pub fn commit(self) -> Pending {
        self.cb.commit();
        Pending { cb: self.cb }
    }
}

/// A committed command buffer ([`Gpu::submit_concurrent`]).
#[must_use = "wait for the command buffer before touching its buffers"]
pub struct Pending {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Pending {
    /// Whether the command buffer has finished (without waiting).
    pub fn is_done(&self) -> bool {
        matches!(self.cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }

    /// Waits for completion; returns the GPU execution time.
    pub fn wait(self) -> Result<GpuTime> {
        let cb = self.cb;
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            let msg = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(Error(format!("command buffer status {:?}: {msg}", cb.status())));
        }
        let seconds = cb.GPUEndTime() - cb.GPUStartTime();
        Ok(GpuTime { seconds })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GpuTime {
    pub seconds: f64,
}

pub struct Pipeline {
    pub pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub name: String,
}

/// A shared Metal buffer. `Clone` shares the same GPU memory (reference-counted handle).
#[derive(Clone)]
pub struct Buffer {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    /// residency-set membership and mlock region, released with the last handle
    pin: std::rc::Rc<Pin>,
}

/// A buffer's membership of the residency set and its crate::device::mlock region. The set retains its allocations, so a
/// buffer still in it is never freed (measured: a dropped 64 MB buffer stayed allocated until removed): the last
/// handle's drop (or an earlier [`Gpu::unpin`]) removes it; the next submission commits the set, which frees it.
struct Pin {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    dirty: std::sync::Arc<std::sync::atomic::AtomicBool>,
    released: std::cell::Cell<bool>,
}

impl Pin {
    fn release(&self) {
        if self.released.replace(true) {
            return;
        }
        // SAFETY: `self.raw` keeps the buffer (and so its CPU mapping) alive during the call
        unsafe { crate::device::mlock::forget(self.raw.contents().as_ptr() as *const u8) };
        if let Some(set) = &self.set {
            let a: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*self.raw);
            set.removeAllocation(a);
            self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        self.release();
    }
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn ptr(&self) -> NonNull<u8> {
        self.raw.contents().cast()
    }

    /// CPU address of the contents (shared storage).
    pub fn raw_ptr(&self) -> *mut u8 {
        self.ptr().as_ptr()
    }

    /// View of the contents. Shared buffers are page aligned, so any `Pod` alignment holds.
    ///
    /// # Safety
    /// The GPU must not be writing the buffer while the slice lives.
    pub unsafe fn as_slice<T: Pod>(&self) -> &[T] {
        // SAFETY: the CPU mapping of a live buffer (self holds it) of at least `len` bytes, page aligned (so aligned
        // for any Pod); every bit pattern is a valid T; no GPU writes while the slice lives (the caller's contract)
        unsafe { std::slice::from_raw_parts(self.ptr().as_ptr() as *const T, self.len / std::mem::size_of::<T>()) }
    }

    /// # Safety
    /// The GPU must not be using the buffer while the slice lives, and no other view may exist.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice<T: Pod>(&self) -> &mut [T] {
        // SAFETY: as in `as_slice`; exclusive: no other view and no GPU use while it lives (the caller's contract)
        unsafe { std::slice::from_raw_parts_mut(self.ptr().as_ptr() as *mut T, self.len / std::mem::size_of::<T>()) }
    }

    /// Copy of the contents (call after the command buffer that wrote it has completed).
    pub fn to_vec<T: Pod>(&self) -> Vec<T> {
        // SAFETY: no command buffer writing the buffer is in flight: every compute command buffer is waited for
        // before the engine call that submitted it returns (Pending is must_use); the only asynchronous work between
        // calls, Engine::pending_copy, writes state buffers that are read after Engine::settle
        unsafe { self.as_slice::<T>() }.to_vec()
    }
}

/// A buffer binding: whole buffer, or a byte offset into one (e.g. one record inside a large expert bank).
#[derive(Clone, Copy)]
pub struct Arg<'a> {
    pub buf: &'a Buffer,
    pub offset: usize,
}

impl<'a> From<&'a Buffer> for Arg<'a> {
    fn from(buf: &'a Buffer) -> Self {
        Arg { buf, offset: 0 }
    }
}

/// A recorded command: what one `Encoder::dispatch` / `Encoder::barrier` would encode, with retained references, so a
/// whole decode step can be recorded once and replayed every token ([`Encoder::replay`]) without re-running the
/// encoding logic.
#[derive(Clone)]
pub enum Cmd {
    Dispatch {
        pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        bufs: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
        grid: [usize; 3],
        tg: [usize; 3],
    },
    Barrier,
    /// Everything after it may be handed to the GPU later ([`Gpu::run_icb`])
    Cut,
}

impl Cmd {
    /// Pipeline label (the function name for pipelines built with `icb_pipelines`), "" for barriers / unlabeled.
    pub fn label(&self) -> String {
        match self {
            Cmd::Dispatch { pso, .. } => pso.label().map(|l| l.to_string()).unwrap_or_default(),
            Cmd::Barrier | Cmd::Cut => String::new(),
        }
    }
}

/// A recorded command list baked into an indirect command buffer (Metal's analogue of a CUDA graph): encoded once,
/// executed every token with one `executeCommandsInBuffer` (plus one `useResources` for residency).
pub struct Icb {
    icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    n: usize,
    /// commands before [`Cmd::Cut`] (0: no cut)
    cut: usize,
    resources: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl Gpu {
    /// Bakes `cmds` into an ICB (pipelines must have been built with `icb_pipelines` set). A barrier before a
    /// dispatch becomes that command's `setBarrier` (it waits for every earlier command of the ICB).
    pub fn make_icb(&self, cmds: &[Cmd]) -> Result<Icb> {
        let n = cmds.iter().filter(|c| matches!(c, Cmd::Dispatch { .. })).count();
        let max_args =
            cmds.iter().map(|c| if let Cmd::Dispatch { bufs, .. } = c { bufs.len() } else { 0 }).max().unwrap_or(1);
        if max_args > MAX_ARGS {
            return Err(Error(format!("make_icb: {max_args} buffer arguments > {MAX_ARGS}")));
        }
        let d = MTLIndirectCommandBufferDescriptor::new();
        d.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatchThreads);
        d.setInheritPipelineState(false);
        d.setInheritBuffers(false);
        d.setMaxKernelBufferBindCount(max_args);
        // SAFETY: a fully initialized descriptor; max command count >= 1; bind count <= MAX_ARGS (checked above)
        let icb = unsafe {
            self.device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &d,
                n.max(1),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| Error("newIndirectCommandBuffer failed".into()))?;
        let size = |v: [usize; 3]| MTLSize { width: v[0], height: v[1], depth: v[2] };
        let mut resources: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let (mut i, mut barrier, mut cut) = (0, false, None);
        for c in cmds {
            match c {
                Cmd::Barrier => barrier = true,
                // (the first one: everything from the first reader of the late inputs on waits for them)
                Cmd::Cut => {
                    cut.get_or_insert(i);
                }
                Cmd::Dispatch { pso, bufs, grid, tg } => {
                    // SAFETY: i < n, the ICB's command count (n counts the dispatches)
                    let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
                    cmd.setComputePipelineState(pso);
                    for (k, (b, off)) in bufs.iter().enumerate() {
                        // SAFETY: k < max_args (the descriptor's bind count); the offset was checked by
                        // Recorder::dispatch; the ICB does not retain `b`: `resources` (owned by the Icb) does
                        unsafe { cmd.setKernelBuffer_offset_atIndex(b, *off, k) };
                        if seen.insert(Retained::as_ptr(b) as usize) {
                            resources.push(b.clone());
                        }
                    }
                    if barrier {
                        cmd.setBarrier();
                        barrier = false;
                    }
                    cmd.concurrentDispatchThreads_threadsPerThreadgroup(size(*grid), size(*tg));
                    i += 1;
                }
            }
        }
        Ok(Icb { icb, n, cut: cut.unwrap_or(0), resources })
    }

    /// Runs `icb` while the CPU still prepares inputs of its later commands: the GPU gets the commands before the cut
    /// ([`Recorder::cut`]) at once, the others after `late`, which writes what only they read. After an error the first
    /// commands may have run: the caller drops the state they advance (`Engine::or_lost`).
    pub fn run_icb(&self, icb: &Icb, late: impl FnOnce() -> Result<()>) -> Result<GpuTime> {
        let part = |r: std::ops::Range<usize>| {
            self.encode_concurrent(|enc| {
                enc.execute_icb_range(icb, r);
                Ok(())
            })
        };
        if icb.cut == 0 {
            late()?;
            return part(0..icb.n)?.commit().wait();
        }
        let first = part(0..icb.cut)?.commit();
        let rest = part(icb.cut..icb.n).and_then(|e| late().map(|()| e.commit()));
        let a = first.wait();
        let b = rest?.wait()?;
        Ok(GpuTime { seconds: a?.seconds + b.seconds })
    }
}

/// Records dispatches instead of encoding them (same checks as [`Encoder::dispatch`]).
#[derive(Default)]
pub struct Recorder {
    cmds: std::cell::RefCell<Vec<Cmd>>,
}

impl Recorder {
    pub fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        let max = p.pso.maxTotalThreadsPerThreadgroup();
        if tg[0] * tg[1] * tg[2] > max {
            return Err(Error(format!("{}: threadgroup {tg:?} > max {max}", p.name)));
        }
        check_args(p, args)?;
        let bufs = args.iter().map(|a| (a.buf.raw.clone(), a.offset)).collect();
        self.cmds.borrow_mut().push(Cmd::Dispatch { pso: p.pso.clone(), bufs, grid, tg });
        Ok(())
    }
    pub fn barrier(&self) {
        self.cmds.borrow_mut().push(Cmd::Barrier);
    }
    /// See [`Gpu::run_icb`]; the commands after the cut must follow a barrier.
    pub fn cut(&self) {
        self.cmds.borrow_mut().push(Cmd::Cut);
    }
    pub fn finish(self) -> Vec<Cmd> {
        self.cmds.into_inner()
    }
}

pub struct Encoder<'a> {
    enc: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
}

impl Encoder<'_> {
    /// Binds `args` to buffer indices 0.. and dispatches `grid` threads (non-uniform threadgroups allowed) in
    /// threadgroups of `tg` threads, as MLX's `metal_kernel(..., grid, threadgroup)`.
    pub fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        let max = p.pso.maxTotalThreadsPerThreadgroup();
        if tg[0] * tg[1] * tg[2] > max {
            return Err(Error(format!("{}: threadgroup {tg:?} > max {max}", p.name)));
        }
        check_args(p, args)?;
        self.enc.setComputePipelineState(&p.pso);
        for (i, a) in args.iter().enumerate() {
            // SAFETY: index < MAX_ARGS and offset inside the buffer (check_args); the command buffer (created with
            // `commandBuffer`, i.e. retained references) keeps the buffer alive until it completes
            unsafe { self.enc.setBuffer_offset_atIndex(Some(&a.buf.raw), a.offset, i) };
        }
        let size = |v: [usize; 3]| MTLSize { width: v[0], height: v[1], depth: v[2] };
        self.enc.dispatchThreads_threadsPerThreadgroup(size(grid), size(tg));
        Ok(())
    }

    /// Executes a baked command list.
    pub fn execute_icb(&self, icb: &Icb) {
        self.execute_icb_range(icb, 0..icb.n);
    }

    fn execute_icb_range(&self, icb: &Icb, r: std::ops::Range<usize>) {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = icb
            .resources
            .iter()
            .map(|b| {
                let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**b);
                NonNull::from(r)
            })
            .collect();
        // SAFETY: `ptrs` holds icb.resources.len() valid resource pointers, alive while `icb` is borrowed; the ICB's
        // commands cover [0, n); the caller keeps the Icb (and so its buffers) alive until the command buffer
        // completes (every ICB execution is waited for before the step returns)
        unsafe {
            self.enc.useResources_count_usage(
                NonNull::new(ptrs.as_ptr() as *mut _).unwrap(),
                ptrs.len(),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
            self.enc.executeCommandsInBuffer_withRange(&icb.icb, objc2_foundation::NSRange::new(r.start, r.len()));
        }
    }

    /// Encodes recorded commands.
    pub fn replay(&self, cmds: &[Cmd]) {
        let size = |v: [usize; 3]| MTLSize { width: v[0], height: v[1], depth: v[2] };
        for c in cmds {
            match c {
                Cmd::Dispatch { pso, bufs, grid, tg } => {
                    self.enc.setComputePipelineState(pso);
                    for (i, (b, off)) in bufs.iter().enumerate() {
                        // SAFETY: i < MAX_ARGS and the offset in range (checked when recorded); the command buffer
                        // retains the buffer it binds
                        unsafe { self.enc.setBuffer_offset_atIndex(Some(b), *off, i) };
                    }
                    self.enc.dispatchThreads_threadsPerThreadgroup(size(*grid), size(*tg));
                }
                Cmd::Barrier => self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers),
                Cmd::Cut => {}
            }
        }
    }

    /// Makes buffer writes of earlier dispatches visible to later ones (needed only in concurrent encoders).
    pub fn barrier(&self) {
        self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }
}

/// Something dispatches can be encoded into: a live compute encoder or a [`Recorder`].
pub trait Enc {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()>;
    fn barrier(&self);
}
impl Enc for Encoder<'_> {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        Encoder::dispatch(self, p, args, grid, tg)
    }
    fn barrier(&self) {
        Encoder::barrier(self)
    }
}
impl Enc for Recorder {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        Recorder::dispatch(self, p, args, grid, tg)
    }
    fn barrier(&self) {
        Recorder::barrier(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer leaves the residency set (and the mlock registry) when its last handle drops, without an explicit
    /// unpin: the set retains its members, so before this every dropped buffer stayed allocated (e.g. the tier
    /// buffers of every long conversation, context/tiered.rs). Needs a Metal device (8 MB, no kernels).
    #[test]
    fn last_handle_drop_releases_the_buffer() {
        // not while mlock's tests count locked GPU bytes (their lock_pending would lock this buffer too)
        let _g = crate::device::mlock::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = Gpu::new() else { return };
        if gpu.residency.is_none() {
            return;
        }
        let b = gpu.buffer(8 << 20).unwrap();
        let c = b.clone();
        let addr = b.raw_ptr() as usize;
        gpu.sync_residency();
        let with = gpu.pinned_bytes();
        assert!(with >= 8 << 20, "{with}");
        let locking = matches!(
            crate::device::mlock::mode(),
            crate::device::mlock::Mode::All | crate::device::mlock::Mode::NonExperts
        );
        assert_eq!(crate::device::mlock::registered(addr), locking);
        drop(b);
        gpu.sync_residency();
        assert_eq!(gpu.pinned_bytes(), with, "a clone still holds the buffer");
        drop(c);
        gpu.sync_residency();
        assert_eq!(gpu.pinned_bytes(), 0);
        assert!(!crate::device::mlock::registered(addr));
        // an explicit unpin and then the drop: released once
        let d = gpu.buffer(8 << 20).unwrap();
        gpu.unpin(&d);
        gpu.unpin(&d);
        drop(d);
        gpu.sync_residency();
        assert_eq!(gpu.pinned_bytes(), 0);
    }
}
