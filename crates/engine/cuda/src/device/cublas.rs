// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! cuBLAS (FP16 GEMMs of the chunked prefill), loaded at run time with dlopen like libcuda: the binary builds without a
//! CUDA toolkit and runs without cuBLAS (prefill then falls back to decode steps). cuBLAS runs on the CUDA runtime,
//! which uses the device's primary context: the one the engine made current.
use std::ffi::{c_int, c_void, CString};

use crate::device::cuda::Stream;
use crate::util::{Error, Result};

type Handle = *mut c_void;
type Status = c_int;

const OP_N: c_int = 0;
const OP_T: c_int = 1;
const R_16F: c_int = 2;
const R_32F: c_int = 0;
const COMPUTE_32F: c_int = 68;
const GEMM_DEFAULT: c_int = -1;
const WORKSPACE: usize = 32 << 20;

#[allow(non_snake_case)]
struct Api {
    cublasCreate_v2: unsafe extern "C" fn(*mut Handle) -> Status,
    cublasSetStream_v2: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    cublasSetWorkspace_v2: unsafe extern "C" fn(Handle, *mut c_void, usize) -> Status,
    #[allow(clippy::type_complexity)]
    cublasGemmEx: unsafe extern "C" fn(
        Handle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> Status,
}

/// Directories searched for libcublas before the system's library path, in order: `$MICRINF_CUBLAS_DIR`, `<home>/lib`
/// (`$MICRINF_HOME/lib` or `~/.micrinf/lib`, where install.sh puts cuBLAS when the system has none), the CUDA toolkit
/// (`$CUDA_HOME`, /usr/local/cuda), then NVIDIA's pip wheels (`nvidia-cublas-cu12`: `nvidia/cublas/lib`,
/// `nvidia-cublas` 13: `nvidia/cu13/lib`) in the active virtualenv and the usual site-packages directories.
fn search_dirs() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let env = |k: &str| std::env::var_os(k).filter(|d| !d.is_empty()).map(PathBuf::from);
    let mut v: Vec<PathBuf> = Vec::new();
    v.extend(env("MICRINF_CUBLAS_DIR"));
    match env("MICRINF_HOME") {
        Some(h) => v.push(h.join("lib")),
        None => v.extend(env("HOME").map(|h| h.join(".micrinf/lib"))),
    }
    for cuda in env("CUDA_HOME").into_iter().chain([PathBuf::from("/usr/local/cuda")]) {
        v.push(cuda.join("lib64"));
        for t in ["x86_64-linux", "sbsa-linux", "aarch64-linux"] {
            v.push(cuda.join("targets").join(t).join("lib"));
        }
    }
    // site-packages: <prefix>/lib/python3.*/{site,dist}-packages, and Debian's /usr/lib/python3/dist-packages
    let mut prefixes: Vec<PathBuf> = env("VIRTUAL_ENV").into_iter().chain(env("CONDA_PREFIX")).collect();
    prefixes.extend(env("HOME").map(|h| h.join(".local")));
    prefixes.extend(["/usr/local", "/usr", "/opt/conda"].map(PathBuf::from));
    let mut sites = vec![PathBuf::from("/usr/lib/python3/dist-packages")];
    for p in prefixes {
        let Ok(rd) = std::fs::read_dir(p.join("lib")) else { continue };
        let mut py: Vec<PathBuf> =
            rd.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("python3")).map(|e| e.path()).collect();
        py.sort();
        for d in py.into_iter().rev() {
            sites.push(d.join("site-packages"));
            sites.push(d.join("dist-packages"));
        }
    }
    for s in sites {
        v.push(s.join("nvidia/cu13/lib"));
        v.push(s.join("nvidia/cublas/lib"));
    }
    v
}

fn dlopen(name: &str) -> *mut c_void {
    let c = CString::new(name).unwrap();
    // SAFETY: dlopen of a library by name or path
    unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) }
}

/// The cuBLAS majors to try, newest first, without those the driver is too old for (cuBLAS 13 needs a driver for
/// CUDA 13; minor versions of one major run on any driver of that major).
fn majors() -> Vec<&'static str> {
    let drv = crate::device::cuda::driver_version().map(|(a, _)| a).unwrap_or(i32::MAX);
    [("13", 13), ("12", 12)].into_iter().filter(|&(_, m)| m <= drv).map(|(s, _)| s).collect()
}

/// Opens libcublas (CUDA 13, then 12, as far as the driver allows): from [`search_dirs`] (libcublasLt first, so
/// libcublas finds it), else from the system's library path. The handle and where it came from.
fn open() -> Option<(*mut c_void, String)> {
    let majors = majors();
    for d in search_dirs() {
        for v in &majors {
            let (lt, blas) = (d.join(format!("libcublasLt.so.{v}")), d.join(format!("libcublas.so.{v}")));
            if blas.is_file() {
                if lt.is_file() {
                    dlopen(&lt.to_string_lossy());
                }
                let h = dlopen(&blas.to_string_lossy());
                if !h.is_null() {
                    return Some((h, blas.display().to_string()));
                }
            }
        }
    }
    majors.iter().map(|v| format!("libcublas.so.{v}")).find_map(|n| {
        let h = dlopen(&n);
        (!h.is_null()).then_some((h, n))
    })
}

/// cuBLAS for the start-up checks: Ok("cuBLAS 13.1.0 (libcublas.so.13)") or Err(why not).
pub fn probe() -> std::result::Result<String, String> {
    let Some((lib, from)) = open() else {
        return Err(format!(
            "no {} found",
            majors().iter().map(|v| format!("libcublas.so.{v}")).collect::<Vec<_>>().join(" or ")
        ));
    };
    // cublasLtGetVersion (libcublasLt, loaded with libcublas): major * 10000 + minor * 100 + patch, no handle needed
    let c = CString::new("cublasLtGetVersion").unwrap();
    // SAFETY: symbol lookup in the opened library and its dependencies
    let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        return Ok(format!("cuBLAS ({from})"));
    }
    // SAFETY: size_t cublasLtGetVersion(void)
    let get: unsafe extern "C" fn() -> usize = unsafe { std::mem::transmute(p) };
    // SAFETY: see above
    let v = unsafe { get() };
    Ok(format!("cuBLAS {}.{}.{} ({from})", v / 10000, v / 100 % 100, v % 100))
}

pub struct Cublas {
    api: Api,
    handle: Handle,
    /// explicit workspace: split-K algorithms need one (without it a long-K GEMM with few output tiles, such as the
    /// hyper-connection down projection, ran ~15x slower inside the engine)
    _ws: crate::device::cuda::DevBuf,
}
// SAFETY: used from the engine thread only (the handle is bound to its stream there)
unsafe impl Send for Cublas {}

impl Cublas {
    /// Loads libcublas ([`open`]) and creates a handle on `stream`; None when cuBLAS is not installed.
    pub fn new(stream: &Stream) -> Result<Option<Cublas>> {
        let Some((lib, _)) = open() else { return Ok(None) };
        let sym = |n: &str| -> Result<*mut c_void> {
            let c = CString::new(n).unwrap();
            // SAFETY: symbol lookup in the opened library
            let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                return Err(Error(format!("libcublas: symbol {n} missing")));
            }
            Ok(p)
        };
        // SAFETY: the symbols have these C signatures (cublas_api.h)
        #[allow(clippy::missing_transmute_annotations)] // the target types are the fields of Api
        let api = unsafe {
            Api {
                cublasCreate_v2: std::mem::transmute::<*mut c_void, _>(sym("cublasCreate_v2")?),
                cublasSetStream_v2: std::mem::transmute::<*mut c_void, _>(sym("cublasSetStream_v2")?),
                cublasSetWorkspace_v2: std::mem::transmute::<*mut c_void, _>(sym("cublasSetWorkspace_v2")?),
                cublasGemmEx: std::mem::transmute::<*mut c_void, _>(sym("cublasGemmEx")?),
            }
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: plain cuBLAS calls
        unsafe {
            let r = (api.cublasCreate_v2)(&mut handle);
            if r != 0 {
                return Err(Error(format!("cublasCreate failed ({r})")));
            }
            let r = (api.cublasSetStream_v2)(handle, stream.0);
            if r != 0 {
                return Err(Error(format!("cublasSetStream failed ({r})")));
            }
        }
        let ws = crate::device::cuda::DevBuf::new(WORKSPACE)?;
        // SAFETY: the workspace outlives the handle (both owned by Cublas)
        let r = unsafe { (api.cublasSetWorkspace_v2)(handle, ws.ptr as *mut c_void, WORKSPACE) };
        if r != 0 {
            return Err(Error(format!("cublasSetWorkspace failed ({r})")));
        }
        Ok(Some(Cublas { api, handle, _ws: ws }))
    }

    /// y[rows][n] = x[rows][k] w[n][k]^T (row-major fp16; f32 accumulation). `ldy` is y's row stride (>= n);
    /// `f32_out` writes f32 instead of fp16.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        n: usize,
        k: usize,
        ldy: usize,
        f32_out: bool,
    ) -> Result<()> {
        self.gemm_beta(x, w, y, rows, n, k, ldy, f32_out, 0.0)
    }

    /// As [`Cublas::gemm`] with y = x w^T + beta y.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_beta(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        n: usize,
        k: usize,
        ldy: usize,
        f32_out: bool,
        beta: f32,
    ) -> Result<()> {
        let alpha = 1.0f32;
        // column-major view: C (n x rows, ld ldy) = op_T(W as k x n, ld k) * X (k x rows, ld k)
        // SAFETY: device pointers sized by the caller
        let r = unsafe {
            (self.api.cublasGemmEx)(
                self.handle,
                OP_T,
                OP_N,
                n as c_int,
                rows as c_int,
                k as c_int,
                &alpha as *const f32 as *const c_void,
                w as *const c_void,
                R_16F,
                k as c_int,
                x as *const c_void,
                R_16F,
                k as c_int,
                &beta as *const f32 as *const c_void,
                y as *mut c_void,
                if f32_out { R_32F } else { R_16F },
                ldy as c_int,
                COMPUTE_32F,
                GEMM_DEFAULT,
            )
        };
        if r != 0 {
            return Err(Error(format!("cublasGemmEx {rows}x{n}x{k} failed ({r})")));
        }
        Ok(())
    }
}
