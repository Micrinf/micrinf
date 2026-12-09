//! Thin wrapper over objc2-metal: device + queue, runtime library compilation, compute pipelines, shared buffers,
//! one-command-buffer dispatch.
use std::{fmt, ptr::NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLAllocation, MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLIndirectCommandBuffer,
    MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLIndirectComputeCommand, MTLLanguageVersion,
    MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLPipelineOption, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize,
};

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn ns_err(what: &str, e: &NSError) -> Error {
    Error(format!("{what}: {}", e.localizedDescription()))
}

/// Plain-old-data element types that may be viewed in a buffer's bytes.
///
/// # Safety
/// Every bit pattern must be a valid value and the type must have no padding.
pub unsafe trait Pod: Copy + 'static {}
unsafe impl Pod for u8 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}

pub type Device = ProtocolObject<dyn MTLDevice>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;

pub struct Gpu {
    pub device: Retained<Device>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// create pipelines usable from indirect command buffers (set before building them)
    pub icb_pipelines: std::cell::Cell<bool>,
    /// Metal 4 residency set attached to the queue: every buffer from [`Gpu::buffer`] / [`Gpu::buffer_no_copy`] is
    /// added (resident for the GPU while command buffers run; between them macOS may still compress or swap the
    /// pages: the buffers are also `mlock`ed, see crate::mlock); None if the device refused to create one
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
        Ok(Gpu {
            device,
            queue,
            icb_pipelines: std::cell::Cell::new(false),
            residency,
            resid_dirty: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    fn pin_raw(&self, b: &ProtocolObject<dyn MTLBuffer>) {
        if let Some(set) = &self.residency {
            let a: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(b);
            set.addAllocation(a);
            self.resid_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Removes a (temporary) buffer from the residency set (and unlocks it); the memory is freed once the last handle
    /// drops. Call once per buffer.
    pub fn unpin(&self, b: &Buffer) {
        // SAFETY: the buffer is alive (b holds a handle)
        unsafe { crate::mlock::forget(b.raw_ptr()) };
        if let Some(set) = &self.residency {
            let a: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*b.raw);
            set.removeAllocation(a);
            self.resid_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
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
                if src.offset + n > src.buf.len || dst.offset + n > dst.buf.len {
                    enc.endEncoding();
                    return Err(Error("copy out of range".into()));
                }
                // SAFETY: ranges checked; buffers alive until the wait below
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

    /// Compiles MSL source with [`CompileOpts::default`] (the settings that reproduce MLX's results bit-exactly).
    pub fn compile(&self, source: &str) -> Result<Library> {
        self.compile_with(source, &CompileOpts::default())
    }

    pub fn compile_with(&self, source: &str, o: &CompileOpts) -> Result<Library> {
        let opts = MTLCompileOptions::new();
        match o.math {
            Math::LegacyFastMath(on) =>
            {
                #[allow(deprecated)]
                opts.setFastMathEnabled(on)
            }
            Math::Mode(m, f) => {
                opts.setMathMode(m);
                if let Some(f) = f {
                    opts.setMathFloatingPointFunctions(f);
                }
            }
        }
        opts.setLanguageVersion(o.version);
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
        self.buffer_prio(bytes, crate::mlock::Prio::Hot)
    }

    /// `old` (laid out as `blocks` x R rows of `row` bytes) as a new buffer of `blocks` x `rows` rows, rows [0, keep)
    /// of every block copied (the rest zero); None when it already has that size. The new buffer is allocated before
    /// `old` is unpinned (crate::mlock), so capacity-sized caches can be resized one buffer at a time while the GPU is
    /// idle (live context resizing); `old`'s memory is freed when the caller drops its last handle.
    pub fn regrow(
        &self,
        old: &Buffer,
        blocks: usize,
        rows: usize,
        row: usize,
        keep: usize,
        prio: crate::mlock::Prio,
    ) -> Result<Option<Buffer>> {
        if old.len() == blocks * rows * row {
            return Ok(None);
        }
        let old_rows = old.len() / (blocks * row);
        let new = self.buffer_prio(blocks * rows * row, prio)?;
        let n = keep.min(rows).min(old_rows) * row;
        // SAFETY: the GPU is idle (caller); `new` is not used by anything yet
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

    /// As [`Gpu::buffer`], locked in memory with priority `prio` (crate::mlock).
    pub fn buffer_prio(&self, bytes: usize, prio: crate::mlock::Prio) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error(format!("newBuffer({bytes}) failed")))?;
        self.pin_raw(&raw);
        // SAFETY: the buffer's CPU mapping (shared storage); forgotten by unpin, else it lives as long as the engine
        unsafe { crate::mlock::register(raw.contents().as_ptr() as *const u8, bytes, crate::mlock::Kind::Gpu, prio) };
        Ok(Buffer { raw, len: bytes })
    }

    /// Wraps existing memory (e.g. an `mmap` of a weight file) as a shared buffer without copying.
    ///
    /// # Safety
    /// `ptr` must be page aligned (16 KB), `len` a multiple of the page size, and the memory must stay mapped and
    /// unchanged by the CPU while the buffer or any command using it is alive.
    pub unsafe fn buffer_no_copy(&self, ptr: NonNull<u8>, len: usize) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                ptr.cast(),
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .ok_or_else(|| Error(format!("newBufferWithBytesNoCopy({len}) failed")))?;
        self.pin_raw(&raw);
        // SAFETY: the caller keeps the memory mapped while the buffer lives
        unsafe { crate::mlock::register(ptr.as_ptr(), len, crate::mlock::Kind::Gpu, crate::mlock::Prio::Hot) };
        Ok(Buffer { raw, len })
    }

    /// Shared buffer holding a copy of `data`.
    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let b = self.buffer(std::mem::size_of_val(data))?;
        // SAFETY: fresh buffer, not in use by the GPU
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

    /// As [`Gpu::run_concurrent`] but returns right after the commit: the CPU can work while the GPU runs (buffers the
    /// command buffer uses must stay alive and untouched until [`Pending::wait`]). Command buffers of the queue
    /// execute in submission order.
    pub fn submit_concurrent(&self, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Pending> {
        self.submit_with(MTLDispatchType::Concurrent, f)
    }

    fn submit_with(&self, ty: MTLDispatchType, f: impl FnOnce(&Encoder) -> Result<()>) -> Result<Pending> {
        self.sync_residency();
        objc2::rc::autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| Error("commandBuffer failed".into()))?;
            let enc = cb
                .computeCommandEncoderWithDispatchType(ty)
                .ok_or_else(|| Error("computeCommandEncoder failed".into()))?;
            let r = f(&Encoder { enc: &enc });
            enc.endEncoding();
            r?;
            cb.commit();
            Ok(Pending { cb })
        })
    }
}

/// A committed command buffer ([`Gpu::submit_concurrent`]).
#[must_use = "wait for the command buffer before touching its buffers"]
pub struct Pending {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Pending {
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

/// Math settings of a runtime compile.
#[derive(Clone, Copy, Debug)]
pub enum Math {
    /// `setFastMathEnabled(bool)` (deprecated API; what MLX's `Device::build_library_` calls with `false`)
    LegacyFastMath(bool),
    /// `setMathMode` + optionally `setMathFloatingPointFunctions` (None: leave the framework default)
    Mode(MTLMathMode, Option<MTLMathFloatingPointFunctions>),
}

#[derive(Clone, Copy, Debug)]
pub struct CompileOpts {
    pub math: Math,
    pub version: MTLLanguageVersion,
}

impl Default for CompileOpts {
    /// What reproduces MLX 0.32 (macOS 26, M5) bit for bit (measured against MLX during development): math mode `Safe` (no
    /// reassociation / fma contraction) with the framework-default `Fast` single-precision math functions, Metal 4.0
    /// (needed by the NAX / MetalPerformancePrimitives header; 3.2 gives the same bits). `setFastMathEnabled(false)` is
    /// NOT equivalent: it also selects the precise exp/log, which changes kDeltaStep's state (max 4.8e-7 off).
    fn default() -> Self {
        CompileOpts {
            math: Math::Mode(MTLMathMode::Safe, Some(MTLMathFloatingPointFunctions::Fast)),
            version: MTLLanguageVersion::Version4_0,
        }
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
        std::slice::from_raw_parts(self.ptr().as_ptr() as *const T, self.len / std::mem::size_of::<T>())
    }

    /// # Safety
    /// The GPU must not be using the buffer while the slice lives, and no other view may exist.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice<T: Pod>(&self) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.ptr().as_ptr() as *mut T, self.len / std::mem::size_of::<T>())
    }

    /// Copy of the contents (call after the command buffer that wrote it has completed).
    pub fn to_vec<T: Pod>(&self) -> Vec<T> {
        // SAFETY: Gpu::run waits for completion, so no GPU work is pending on the buffer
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
}

impl Cmd {
    /// Pipeline label (the function name for pipelines built with `icb_pipelines`), "" for barriers / unlabeled.
    pub fn label(&self) -> String {
        match self {
            Cmd::Dispatch { pso, .. } => pso.label().map(|l| l.to_string()).unwrap_or_default(),
            Cmd::Barrier => String::new(),
        }
    }
}

/// A recorded command list baked into an indirect command buffer (Metal's analogue of a CUDA graph): encoded once,
/// executed every token with one `executeCommandsInBuffer` (plus one `useResources` for residency).
pub struct Icb {
    icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    n: usize,
    resources: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl Gpu {
    /// Bakes `cmds` into an ICB (pipelines must have been built with `icb_pipelines` set). A barrier before a
    /// dispatch becomes that command's `setBarrier` (it waits for every earlier command of the ICB).
    pub fn make_icb(&self, cmds: &[Cmd]) -> Result<Icb> {
        let n = cmds.iter().filter(|c| matches!(c, Cmd::Dispatch { .. })).count();
        let max_args =
            cmds.iter().map(|c| if let Cmd::Dispatch { bufs, .. } = c { bufs.len() } else { 0 }).max().unwrap_or(1);
        let d = MTLIndirectCommandBufferDescriptor::new();
        d.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatchThreads);
        d.setInheritPipelineState(false);
        d.setInheritBuffers(false);
        d.setMaxKernelBufferBindCount(max_args);
        // SAFETY: valid descriptor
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
        let (mut i, mut barrier) = (0, false);
        for c in cmds {
            match c {
                Cmd::Barrier => barrier = true,
                Cmd::Dispatch { pso, bufs, grid, tg } => {
                    // SAFETY: index < max count; buffers retained by the Icb
                    let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
                    cmd.setComputePipelineState(pso);
                    for (k, (b, off)) in bufs.iter().enumerate() {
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
        Ok(Icb { icb, n, resources })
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
        for (i, a) in args.iter().enumerate() {
            if a.offset >= a.buf.len.max(1) {
                return Err(Error(format!("{}: arg {i} offset {} out of range", p.name, a.offset)));
            }
        }
        let bufs = args.iter().map(|a| (a.buf.raw.clone(), a.offset)).collect();
        self.cmds.borrow_mut().push(Cmd::Dispatch { pso: p.pso.clone(), bufs, grid, tg });
        Ok(())
    }
    pub fn barrier(&self) {
        self.cmds.borrow_mut().push(Cmd::Barrier);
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
        self.enc.setComputePipelineState(&p.pso);
        for (i, a) in args.iter().enumerate() {
            if a.offset >= a.buf.len.max(1) {
                return Err(Error(format!("{}: arg {i} offset {} out of range", p.name, a.offset)));
            }
            // SAFETY: the buffer is retained by the caller until the command buffer completes (Gpu::run waits)
            unsafe { self.enc.setBuffer_offset_atIndex(Some(&a.buf.raw), a.offset, i) };
        }
        let size = |v: [usize; 3]| MTLSize { width: v[0], height: v[1], depth: v[2] };
        self.enc.dispatchThreads_threadsPerThreadgroup(size(grid), size(tg));
        Ok(())
    }

    /// Executes a baked command list.
    pub fn execute_icb(&self, icb: &Icb) {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = icb
            .resources
            .iter()
            .map(|b| {
                let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**b);
                NonNull::from(r)
            })
            .collect();
        // SAFETY: resources retained by the Icb for the duration of the command buffer (caller waits)
        unsafe {
            self.enc.useResources_count_usage(
                NonNull::new(ptrs.as_ptr() as *mut _).unwrap(),
                ptrs.len(),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
            self.enc.executeCommandsInBuffer_withRange(&icb.icb, objc2_foundation::NSRange::new(0, icb.n));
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
                        // SAFETY: the recorded buffers are retained by the command list, which outlives the call
                        unsafe { self.enc.setBuffer_offset_atIndex(Some(b), *off, i) };
                    }
                    self.enc.dispatchThreads_threadsPerThreadgroup(size(*grid), size(*tg));
                }
                Cmd::Barrier => self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers),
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
