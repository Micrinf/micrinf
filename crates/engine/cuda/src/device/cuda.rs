//! A thin layer over the CUDA driver API, loaded at run time with dlopen("libcuda.so.1").
//!
//! Why the raw driver API instead of a binding crate such as `cudarc`: the engine needs ~35 entry points (memory,
//! modules, launches, streams, events, graph capture), all stable C ABI since CUDA 11; loading libcuda dynamically
//! means the binary builds without a CUDA toolkit or a toolkit-version feature flag (kernels come precompiled from
//! kernels/ as a fatbin) and runs on any driver new enough for the fatbin (Thor: CUDA 13, RTX 30xx:
//! CUDA 12+), including a container where only the driver is injected by the NVIDIA runtime.
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

use crate::util::{Error, Result};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDeviceptr = u64;
pub type Handle = *mut c_void;

macro_rules! api {
    ($($name:ident : fn($($a:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($a),*) -> CuResult,)* }
        impl Api {
            fn load(lib: *mut c_void) -> Result<Api> {
                // SAFETY: `lib` is the handle of libcuda; a symbol found in it has the signature its header declares,
                // the one the `api!` list repeats
                Ok(Api { $($name: unsafe {
                    let s = CString::new(stringify!($name)).unwrap();
                    let p = libc::dlsym(lib, s.as_ptr());
                    if p.is_null() { return Err(Error(format!("libcuda: symbol {} missing", stringify!($name)))); }
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) -> CuResult>(p)
                },)* })
            }
        }
    };
}

api! {
    cuInit: fn(c_uint);
    cuDriverGetVersion: fn(*mut c_int);
    cuDeviceGet: fn(*mut CuDevice, c_int);
    cuDeviceGetAttribute: fn(*mut c_int, c_int, CuDevice);
    cuDeviceGetName: fn(*mut c_char, c_int, CuDevice);
    cuDevicePrimaryCtxRetain: fn(*mut Handle, CuDevice);
    cuCtxSetCurrent: fn(Handle);
    cuCtxSynchronize: fn();
    cuModuleLoadData: fn(*mut Handle, *const c_void);
    cuModuleUnload: fn(Handle);
    cuModuleGetFunction: fn(*mut Handle, Handle, *const c_char);
    cuModuleGetGlobal_v2: fn(*mut CuDeviceptr, *mut usize, Handle, *const c_char);
    cuFuncSetAttribute: fn(Handle, c_int, c_int);
    cuLaunchKernel: fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    cuLaunchKernelEx: fn(*const LaunchConfig, Handle, *mut *mut c_void, *mut *mut c_void);
    cuMemAlloc_v2: fn(*mut CuDeviceptr, usize);
    cuMemFree_v2: fn(CuDeviceptr);
    cuMemcpyHtoD_v2: fn(CuDeviceptr, *const c_void, usize);
    cuMemcpyDtoH_v2: fn(*mut c_void, CuDeviceptr, usize);
    cuMemcpyDtoD_v2: fn(CuDeviceptr, CuDeviceptr, usize);
    cuMemcpyHtoDAsync_v2: fn(CuDeviceptr, *const c_void, usize, Handle);
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, CuDeviceptr, usize, Handle);
    cuMemcpyDtoDAsync_v2: fn(CuDeviceptr, CuDeviceptr, usize, Handle);
    cuMemsetD8_v2: fn(CuDeviceptr, u8, usize);
    cuMemsetD8Async: fn(CuDeviceptr, u8, usize, Handle);
    cuMemHostAlloc: fn(*mut *mut c_void, usize, c_uint);
    cuMemFreeHost: fn(*mut c_void);
    cuMemHostGetDevicePointer_v2: fn(*mut CuDeviceptr, *mut c_void, c_uint);
    cuMemAddressReserve: fn(*mut CuDeviceptr, usize, usize, CuDeviceptr, u64);
    cuMemAddressFree: fn(CuDeviceptr, usize);
    cuMemCreate: fn(*mut u64, usize, *const c_void, u64);
    cuMemRelease: fn(u64);
    cuMemMap: fn(CuDeviceptr, usize, usize, u64, u64);
    cuMemUnmap: fn(CuDeviceptr, usize);
    cuMemSetAccess: fn(CuDeviceptr, usize, *const c_void, usize);
    cuMemGetAllocationGranularity: fn(*mut usize, *const c_void, c_int);
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuStreamCreate: fn(*mut Handle, c_uint);
    cuStreamSynchronize: fn(Handle);
    cuStreamWaitEvent: fn(Handle, Handle, c_uint);
    cuStreamBeginCapture_v2: fn(Handle, c_int);
    cuStreamEndCapture: fn(Handle, *mut Handle);
    cuGraphInstantiateWithFlags: fn(*mut Handle, Handle, u64);
    cuGraphLaunch: fn(Handle, Handle);
    cuGraphDestroy: fn(Handle);
    cuGraphExecDestroy: fn(Handle);
    cuEventCreate: fn(*mut Handle, c_uint);
    cuEventRecord: fn(Handle, Handle);
    cuEventSynchronize: fn(Handle);
    cuEventElapsedTime: fn(*mut f32, Handle, Handle);
    cuEventDestroy_v2: fn(Handle);
    cuGetErrorString: fn(CuResult, *mut *const c_char);
}

struct Lib {
    api: Api,
}
// SAFETY: function pointers only
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

static LIB: OnceLock<std::result::Result<Lib, String>> = OnceLock::new();

fn lib() -> Result<&'static Api> {
    let l = LIB.get_or_init(|| {
        for name in ["libcuda.so.1", "libcuda.so"] {
            let c = CString::new(name).unwrap();
            // SAFETY: dlopen of the driver library
            let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !h.is_null() {
                return Api::load(h).map(|api| Lib { api }).map_err(|e| e.0);
            }
        }
        Err("libcuda.so.1 not found (NVIDIA driver not installed, or the container was not started with the NVIDIA runtime)".into())
    });
    match l {
        Ok(l) => Ok(&l.api),
        Err(e) => Err(Error(e.clone())),
    }
}

fn api() -> &'static Api {
    lib().expect("CUDA driver not loaded")
}

fn check(r: CuResult, what: &str) -> Result<()> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorString writes a static string pointer
    unsafe { (api().cuGetErrorString)(r, &mut s) };
    let msg =
        if s.is_null() { "unknown".to_string() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(Error(format!("CUDA {what}: {msg} ({r})")))
}

macro_rules! cu {
    ($f:ident($($a:expr),*)) => {
        // SAFETY: driver call with arguments checked by the callers
        check(unsafe { (api().$f)($($a),*) }, stringify!($f))
    };
}

// ------------------------------------------------------------------------------------------------- device / context
/// The device (ordinal 0), its primary context, one stream and the kernel module.
pub struct Cuda {
    pub ctx: Handle,
    pub dev: CuDevice,
    pub stream: Stream,
    pub module: Handle,
    pub name: String,
    pub sm: (i32, i32),
    pub sms: i32,
    pub integrated: bool,
    /// PCI (domain, bus, device) of the device
    pub pci: Option<(i32, i32, i32)>,
    /// opt-in shared memory per block (bytes)
    pub max_smem: i32,
    funcs: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}
// SAFETY: CUDA handles may be used from any thread once the context is current there (`Cuda::bind`)
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

const ATTR_MAX_SMEM_OPTIN: c_int = 97; // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;
const ATTR_SMS: c_int = 16;
const ATTR_INTEGRATED: c_int = 18;
const ATTR_PCI_BUS: c_int = 33;
const ATTR_PCI_DEVICE: c_int = 34;
const ATTR_PCI_DOMAIN: c_int = 50;
const FUNC_MAX_DYN_SMEM: c_int = 8;

impl Cuda {
    /// The device with Qwen4's kernels.
    pub fn new() -> Result<Cuda> {
        Cuda::with_kernels(crate::device::kernels::fatbin())
    }

    /// The device with the kernels of fatbin `fb` (one of [`crate::device::kernels`]).
    pub fn with_kernels(fb: &'static [u8]) -> Result<Cuda> {
        lib()?;
        cu!(cuInit(0))?;
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, 0))?;
        let mut ctx: Handle = std::ptr::null_mut();
        cu!(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        cu!(cuCtxSetCurrent(ctx))?;
        let attr = |a| -> Result<i32> {
            let mut v = 0;
            cu!(cuDeviceGetAttribute(&mut v, a, dev))?;
            Ok(v)
        };
        let sm = (attr(ATTR_CC_MAJOR)?, attr(ATTR_CC_MINOR)?);
        let sms = attr(ATTR_SMS)?;
        let integrated = attr(ATTR_INTEGRATED)? != 0;
        let max_smem = attr(ATTR_MAX_SMEM_OPTIN)?;
        let pci = match (attr(ATTR_PCI_DOMAIN), attr(ATTR_PCI_BUS), attr(ATTR_PCI_DEVICE)) {
            (Ok(d), Ok(b), Ok(v)) => Some((d, b, v)),
            _ => None,
        };
        let mut name = vec![0 as c_char; 256];
        cu!(cuDeviceGetName(name.as_mut_ptr(), 256, dev))?;
        // SAFETY: NUL-terminated by the driver
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
        if fb.is_empty() {
            return Err(Error("this build has no CUDA kernels (built without nvcc)".into()));
        }
        kernels_check(&name, sm)?;
        let mut module: Handle = std::ptr::null_mut();
        cu!(cuModuleLoadData(&mut module, fb.as_ptr() as *const c_void)).map_err(|e| {
            Error(format!(
                "{e}: the kernels ({}) could not be loaded on {name} (sm_{}{}, driver for CUDA {})",
                crate::device::kernels::ARCHS.join(", "),
                sm.0,
                sm.1,
                driver_version().map(|(a, b)| format!("{a}.{b}")).unwrap_or_else(|| "?".into())
            ))
        })?;
        let stream = Stream::new()?;
        Ok(Cuda { ctx, dev, stream, module, name, sm, sms, integrated, pci, max_smem, funcs: Default::default() })
    }

    /// The kernels run on this GPU through PTX compiled by the driver (no SASS image for its SM).
    pub fn ptx_jit(&self) -> bool {
        crate::device::kernels::coverage(self.sm) == Some(false)
    }

    /// Makes the context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        cu!(cuCtxSetCurrent(self.ctx))
    }

    /// Kernel `name` of the module (cached).
    pub fn func(&self, name: &str) -> Result<Func> {
        let mut m = self.funcs.lock().unwrap();
        if let Some(&f) = m.get(name) {
            return Ok(Func(f as Handle));
        }
        let c = CString::new(name).unwrap();
        let mut f: Handle = std::ptr::null_mut();
        cu!(cuModuleGetFunction(&mut f, self.module, c.as_ptr())).map_err(|e| Error(format!("kernel {name}: {e}")))?;
        // allow the device's opt-in maximum of dynamic shared memory (minus the kernel's static part, which the driver
        // checks at launch)
        cu!(cuFuncSetAttribute(f, FUNC_MAX_DYN_SMEM, self.max_smem - 8 * 1024)).ok();
        m.insert(name.to_string(), f as usize);
        Ok(Func(f))
    }

    /// Device address and size of the module's `__device__` variable `name`.
    pub fn global(&self, name: &str) -> Result<(CuDeviceptr, usize)> {
        let c = CString::new(name).unwrap();
        let (mut p, mut n) = (0, 0usize);
        cu!(cuModuleGetGlobal_v2(&mut p, &mut n, self.module, c.as_ptr()))
            .map_err(|e| Error(format!("device variable {name}: {e}")))?;
        Ok((p, n))
    }

    pub fn sync(&self) -> Result<()> {
        cu!(cuCtxSynchronize())
    }

    /// (free, total) device memory in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0, 0);
        cu!(cuMemGetInfo_v2(&mut f, &mut t))?;
        Ok((f, t))
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // (a device opened for a check keeps no kernel code resident: on a small GPU the model needs that memory)
        if lib().is_ok() {
            // SAFETY: loaded by cuModuleLoadData in `with_kernels`; no kernel of it runs once its owner is dropped
            unsafe { (api().cuModuleUnload)(self.module) };
        }
    }
}

/// (free, total) memory of device 0, through its primary context and without loading kernels (the engines share the
/// context later).
pub fn device_memory() -> Result<(usize, usize)> {
    lib()?;
    cu!(cuInit(0))?;
    let mut dev = 0;
    cu!(cuDeviceGet(&mut dev, 0))?;
    let mut ctx: Handle = std::ptr::null_mut();
    cu!(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
    cu!(cuCtxSetCurrent(ctx))?;
    let (mut f, mut t) = (0, 0);
    cu!(cuMemGetInfo_v2(&mut f, &mut t))?;
    Ok((f, t))
}

/// CUDA version the installed driver supports (major, minor), None without a driver.
pub fn driver_version() -> Option<(i32, i32)> {
    let api = lib().ok()?;
    let mut v = 0;
    // SAFETY: cuDriverGetVersion only writes the version (no cuInit needed)
    (unsafe { (api.cuDriverGetVersion)(&mut v) } == 0 && v > 0).then_some((v / 1000, v % 1000 / 10))
}

/// Can the embedded kernels run on this GPU and driver? An error that says what to do otherwise.
fn kernels_check(name: &str, sm: (i32, i32)) -> Result<()> {
    use crate::device::kernels::{coverage, ARCHS, CUDA_VERSION};
    let (tk, drv) = (CUDA_VERSION, driver_version());
    if let Some(d) = drv {
        if (d.0 as u32) < tk.0 {
            return Err(Error(format!(
                "the NVIDIA driver supports CUDA {}.{}, but the kernels were built with CUDA {}.{}: update the driver to one \
                 for CUDA {}.x",
                d.0, d.1, tk.0, tk.1, tk.0
            )));
        }
    }
    match coverage(sm) {
        Some(true) => Ok(()),
        Some(false) => match drv {
            // PTX is compiled by the driver: it must know the PTX version of the toolkit
            Some(d) if ((d.0 as u32), (d.1 as u32)) < tk => Err(Error(format!(
                "{name} (sm_{}{}) runs the kernels as PTX, which needs a driver for CUDA {}.{} or later (this one: \
                 {}.{}): update the driver, or build with MICRINF_CUDA_ARCHS={}{}",
                sm.0, sm.1, tk.0, tk.1, d.0, d.1, sm.0, sm.1
            ))),
            _ => Ok(()),
        },
        None => Err(Error(format!(
            "this build has no kernels for {name} (sm_{}{}; built for {}): build with MICRINF_CUDA_ARCHS={}{} (see \
             docs/cuda.md)",
            sm.0,
            sm.1,
            if ARCHS.is_empty() { "none".to_string() } else { ARCHS.join(", ") },
            sm.0,
            sm.1
        ))),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Func(pub Handle);

#[repr(C)]
pub struct LaunchAttr {
    id: u32,
    pad: u32,
    value: [u64; 8],
}
#[repr(C)]
pub struct LaunchConfig {
    grid: [c_uint; 3],
    block: [c_uint; 3],
    smem: c_uint,
    stream: Handle,
    attrs: *const LaunchAttr,
    num_attrs: c_uint,
}
const LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;

static PDL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Programmatic dependent launch for the following kernel launches (SM 9.0+; every kernel waits on
/// `griddepcontrol.wait` before reading its inputs, so a launch may overlap the tail of the previous kernel). Returns
/// the setting before.
pub fn set_pdl(on: bool) -> bool {
    PDL.swap(on, std::sync::atomic::Ordering::Relaxed)
}

/// Launches `f` with one by-value parameter struct `p` (the kernels take a single struct argument).
pub fn launch<P: Copy>(f: Func, grid: [u32; 3], block: [u32; 3], smem: u32, s: &Stream, p: &P) -> Result<()> {
    // kernelParams[i] points at the value of argument i: here the one struct
    let mut args = [p as *const P as *mut c_void];
    if PDL.load(std::sync::atomic::Ordering::Relaxed) {
        let mut v = [0u64; 8];
        v[0] = 1;
        let attr = LaunchAttr { id: LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, pad: 0, value: v };
        let cfg = LaunchConfig { grid, block, smem, stream: s.0, attrs: &attr, num_attrs: 1 };
        return cu!(cuLaunchKernelEx(&cfg, f.0, args.as_mut_ptr(), std::ptr::null_mut()));
    }
    cu!(cuLaunchKernel(
        f.0,
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        smem,
        s.0,
        args.as_mut_ptr(),
        std::ptr::null_mut()
    ))
}

// ------------------------------------------------------------------------------------------------- memory
/// Device memory (cuMemAlloc), freed on drop.
pub struct DevBuf {
    pub ptr: CuDeviceptr,
    pub len: usize,
    /// a view of memory owned elsewhere (a VMM arena): not freed on drop
    pub view: bool,
}
// SAFETY: a device address
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn new(len: usize) -> Result<DevBuf> {
        let mut p = 0;
        cu!(cuMemAlloc_v2(&mut p, len.max(256)))
            .map_err(|e| Error(format!("{e} (allocating {:.2} GB)", len as f64 / 1e9)))?;
        Ok(DevBuf { ptr: p, len, view: false })
    }
    pub fn zeroed(len: usize) -> Result<DevBuf> {
        let b = DevBuf::new(len)?;
        b.zero()?;
        Ok(b)
    }
    pub fn from_slice<T: crate::util::Pod>(v: &[T]) -> Result<DevBuf> {
        let b = DevBuf::new(std::mem::size_of_val(v))?;
        b.write(0, crate::util::as_bytes(v))?;
        Ok(b)
    }
    pub fn at(&self, off: usize) -> u64 {
        self.ptr + off as u64
    }
    pub fn zero(&self) -> Result<()> {
        cu!(cuMemsetD8_v2(self.ptr, 0, self.len))
    }
    pub fn write(&self, off: usize, b: &[u8]) -> Result<()> {
        assert!(off + b.len() <= self.len, "DevBuf::write out of range");
        if b.is_empty() {
            return Ok(());
        }
        cu!(cuMemcpyHtoD_v2(self.ptr + off as u64, b.as_ptr() as *const c_void, b.len()))
    }
    pub fn read(&self, off: usize, b: &mut [u8]) -> Result<()> {
        assert!(off + b.len() <= self.len, "DevBuf::read out of range");
        if b.is_empty() {
            return Ok(());
        }
        cu!(cuMemcpyDtoH_v2(b.as_mut_ptr() as *mut c_void, self.ptr + off as u64, b.len()))
    }
    pub fn to_vec<T: crate::util::Pod + Default>(&self) -> Result<Vec<T>> {
        let mut v = vec![T::default(); self.len / std::mem::size_of::<T>()];
        self.read(0, crate::util::as_bytes_mut(&mut v))?;
        Ok(v)
    }
    /// `n` bytes at a device address (synchronous).
    pub fn read_at(ptr: u64, n: usize) -> Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        copy_d2h(&mut v, ptr)?;
        Ok(v)
    }
    pub fn bytes(&self, off: usize, n: usize) -> Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        self.read(off, &mut v)?;
        Ok(v)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if lib().is_ok() && !self.view {
            // SAFETY: allocated by cuMemAlloc
            unsafe { (api().cuMemFree_v2)(self.ptr) };
        }
    }
}

pub fn copy_h2d(dst: u64, b: &[u8]) -> Result<()> {
    cu!(cuMemcpyHtoD_v2(dst, b.as_ptr() as *const c_void, b.len()))
}
pub fn copy_d2h(dst: &mut [u8], src: u64) -> Result<()> {
    cu!(cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len()))
}

pub fn copy_d2d(dst: u64, src: u64, n: usize) -> Result<()> {
    cu!(cuMemcpyDtoD_v2(dst, src, n))
}

/// Sets `n` bytes at a device address to zero (synchronous).
pub fn zero_at(dst: u64, n: usize) -> Result<()> {
    cu!(cuMemsetD8_v2(dst, 0, n))
}

/// Page-locked host memory (cuMemHostAlloc), freed on drop.
pub struct HostBuf {
    pub ptr: *mut u8,
    pub len: usize,
    /// device address of the buffer (mapped allocations), else 0
    pub dev: u64,
}
// SAFETY: plain host memory
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    pub fn new(len: usize) -> Result<HostBuf> {
        let mut p: *mut c_void = std::ptr::null_mut();
        cu!(cuMemHostAlloc(&mut p, len.max(64), 0))?;
        // SAFETY: fresh allocation of len bytes
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, len.max(64)) };
        Ok(HostBuf { ptr: p as *mut u8, len, dev: 0 })
    }
    /// Page-locked memory mapped into the device address space (kernels read it over PCIe; `dev` is its device
    /// address); zeroed when `zero`.
    pub fn mapped(len: usize, zero: bool) -> Result<HostBuf> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
        cu!(cuMemHostAlloc(&mut p, len.max(64), 0x1 | 0x2))?;
        if zero {
            // SAFETY: fresh allocation of len bytes
            unsafe { std::ptr::write_bytes(p as *mut u8, 0, len.max(64)) };
        }
        let mut d: CuDeviceptr = 0;
        cu!(cuMemHostGetDevicePointer_v2(&mut d, p, 0))?;
        Ok(HostBuf { ptr: p as *mut u8, len, dev: d as u64 })
    }
    #[allow(clippy::mut_from_ref)]
    pub fn slice<T: crate::util::Pod>(&self, off: usize, n: usize) -> &mut [T] {
        assert!(off + n * std::mem::size_of::<T>() <= self.len);
        // SAFETY: in range; callers do not alias the regions they write while the GPU reads them
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off) as *mut T, n) }
    }
}
impl Drop for HostBuf {
    fn drop(&mut self) {
        if lib().is_ok() {
            // SAFETY: allocated by cuMemHostAlloc
            unsafe { (api().cuMemFreeHost)(self.ptr as *mut c_void) };
        }
    }
}

// ------------------------------------------------------------------------------------------------- streams, graphs
pub struct Stream(pub Handle);
// SAFETY: CUDA stream handle
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new() -> Result<Stream> {
        let mut s: Handle = std::ptr::null_mut();
        // a blocking stream (flags 0): it synchronizes with the legacy default stream, on which the synchronous
        // helpers (DevBuf::write / zero, cuMemcpyHtoD from pageable memory, which may return before the copy has
        // landed) run, so kernels never see a half-written input
        cu!(cuStreamCreate(&mut s, 0))?;
        Ok(Stream(s))
    }
    pub fn sync(&self) -> Result<()> {
        cu!(cuStreamSynchronize(self.0))
    }
    pub fn h2d(&self, dst: u64, src: *const u8, n: usize) -> Result<()> {
        cu!(cuMemcpyHtoDAsync_v2(dst, src as *const c_void, n, self.0))
    }
    pub fn d2h(&self, dst: *mut u8, src: u64, n: usize) -> Result<()> {
        cu!(cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, n, self.0))
    }
    pub fn d2d(&self, dst: u64, src: u64, n: usize) -> Result<()> {
        cu!(cuMemcpyDtoDAsync_v2(dst, src, n, self.0))
    }
    pub fn memset(&self, dst: u64, v: u8, n: usize) -> Result<()> {
        cu!(cuMemsetD8Async(dst, v, n, self.0))
    }
    pub fn begin_capture(&self) -> Result<()> {
        cu!(cuStreamBeginCapture_v2(self.0, 1)) // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    }
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g: Handle = std::ptr::null_mut();
        cu!(cuStreamEndCapture(self.0, &mut g))?;
        let mut e: Handle = std::ptr::null_mut();
        let r = cu!(cuGraphInstantiateWithFlags(&mut e, g, 0));
        // SAFETY: the graph is not needed after instantiation
        unsafe { (api().cuGraphDestroy)(g) };
        r?;
        Ok(Graph(e))
    }
    pub fn wait(&self, e: &Event) -> Result<()> {
        cu!(cuStreamWaitEvent(self.0, e.0, 0))
    }
}

/// An instantiated CUDA graph.
pub struct Graph(Handle);
// SAFETY: CUDA graph exec handle
unsafe impl Send for Graph {}
impl Graph {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        cu!(cuGraphLaunch(self.0, s.0))
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: instantiated by end_capture
        unsafe { (api().cuGraphExecDestroy)(self.0) };
    }
}

pub struct Event(Handle);
// SAFETY: CUDA event handle
unsafe impl Send for Event {}
impl Event {
    pub fn new() -> Result<Event> {
        let mut e: Handle = std::ptr::null_mut();
        cu!(cuEventCreate(&mut e, 0))?;
        Ok(Event(e))
    }
    /// An event for ordering streams only (no timing: cheaper to record and wait on).
    pub fn ordering() -> Result<Event> {
        let mut e: Handle = std::ptr::null_mut();
        cu!(cuEventCreate(&mut e, 0x2))?; // CU_EVENT_DISABLE_TIMING
        Ok(Event(e))
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        cu!(cuEventRecord(self.0, s.0))
    }
    pub fn sync(&self) -> Result<()> {
        cu!(cuEventSynchronize(self.0))
    }
    /// Milliseconds from `self` to `end`.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        let mut ms = 0f32;
        cu!(cuEventElapsedTime(&mut ms, self.0, end.0))?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: created by cuEventCreate
        unsafe { (api().cuEventDestroy_v2)(self.0) };
    }
}

/// Whether a CUDA driver can be loaded (for tests that skip without a GPU).
pub fn available() -> bool {
    lib().is_ok() && cu!(cuInit(0)).is_ok()
}

// ------------------------------------------------------------------------------------------------- VMM
/// CUmemAllocationProp (pinned device memory on one device)
#[repr(C)]
struct MemProp {
    typ: c_int,
    handle_types: c_int,
    loc_type: c_int,
    loc_id: c_int,
    win32: *mut c_void,
    flags: [u8; 8],
}
/// CUmemAccessDesc
#[repr(C)]
struct AccessDesc {
    loc_type: c_int,
    loc_id: c_int,
    flags: c_int,
}

/// A virtual address range whose chunks (allocation granularity, 2 MiB) are backed with device memory on demand
/// (CUDA VMM): kernels and captured graphs keep one address while the backing grows and shrinks (elastic KV cache
/// and expert slot pools sharing VRAM).
pub struct VmmArena {
    pub ptr: CuDeviceptr,
    pub len: usize,
    pub gran: usize,
    dev: c_int,
    /// physical handle of each chunk (0: not backed)
    chunks: Vec<u64>,
}
// SAFETY: plain device addresses and handles, used from the engine thread
unsafe impl Send for VmmArena {}

impl VmmArena {
    fn prop(dev: c_int) -> MemProp {
        MemProp { typ: 1, handle_types: 0, loc_type: 1, loc_id: dev, win32: std::ptr::null_mut(), flags: [0; 8] }
    }
    /// Allocation granularity of device `dev` (at least 2 MiB).
    pub fn granularity(dev: c_int) -> Result<usize> {
        let mut g = 0usize;
        let p = Self::prop(dev);
        cu!(cuMemGetAllocationGranularity(&mut g, &p as *const MemProp as *const c_void, 0))?;
        Ok(g.max(1 << 21))
    }
    /// Reserves `len` bytes (rounded up to the granularity) of address space; nothing is backed.
    pub fn reserve(dev: c_int, len: usize) -> Result<VmmArena> {
        let gran = Self::granularity(dev)?;
        let len = len.max(1).div_ceil(gran) * gran;
        let mut ptr: CuDeviceptr = 0;
        cu!(cuMemAddressReserve(&mut ptr, len, gran, 0, 0))?;
        Ok(VmmArena { ptr, len, gran, dev, chunks: vec![0; len / gran] })
    }
    /// A DevBuf view of the whole range (not freed on drop).
    pub fn view(&self) -> DevBuf {
        DevBuf { ptr: self.ptr, len: self.len, view: true }
    }
    pub fn backed_bytes(&self) -> usize {
        self.chunks.iter().filter(|&&h| h != 0).count() * self.gran
    }
    /// Backs the chunks covering [off, off + n) (new chunks zeroed); returns the bytes newly backed.
    pub fn back(&mut self, off: usize, n: usize) -> Result<usize> {
        if n == 0 {
            return Ok(0);
        }
        let (c0, c1) = (off / self.gran, (off + n).div_ceil(self.gran).min(self.chunks.len()));
        let mut added = 0;
        for c in c0..c1 {
            if self.chunks[c] != 0 {
                continue;
            }
            let mut h = 0u64;
            let p = Self::prop(self.dev);
            cu!(cuMemCreate(&mut h, self.gran, &p as *const MemProp as *const c_void, 0))?;
            let va = self.ptr + (c * self.gran) as u64;
            if let Err(e) = cu!(cuMemMap(va, self.gran, 0, h, 0)) {
                // SAFETY: handle just created
                unsafe { (api().cuMemRelease)(h) };
                return Err(e);
            }
            let a = AccessDesc { loc_type: 1, loc_id: self.dev, flags: 3 };
            cu!(cuMemSetAccess(va, self.gran, &a as *const AccessDesc as *const c_void, 1))?;
            cu!(cuMemsetD8_v2(va, 0, self.gran))?;
            self.chunks[c] = h;
            added += self.gran;
        }
        Ok(added)
    }
    /// Releases the backed chunks lying entirely inside [off, off + n) (the device must be idle); returns the bytes.
    pub fn trim_range(&mut self, off: usize, n: usize) -> Result<usize> {
        let (c0, c1) = (off.div_ceil(self.gran), ((off + n) / self.gran).min(self.chunks.len()));
        let mut freed = 0;
        for c in c0..c1 {
            let h = self.chunks[c];
            if h == 0 {
                continue;
            }
            let va = self.ptr + (c * self.gran) as u64;
            cu!(cuMemUnmap(va, self.gran))?;
            cu!(cuMemRelease(h))?;
            self.chunks[c] = 0;
            freed += self.gran;
        }
        Ok(freed)
    }
}
impl Drop for VmmArena {
    fn drop(&mut self) {
        if lib().is_err() {
            return;
        }
        let _ = self.trim_range(0, self.len);
        // SAFETY: range reserved in reserve()
        unsafe { (api().cuMemAddressFree)(self.ptr, self.len) };
    }
}
