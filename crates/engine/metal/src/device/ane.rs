//! The Neural Engine as a multiplier: Core ML graphs without weights that multiply INT8 rows by INT8 weights, both in memory
//! shared with the GPU (IOSurfaces), and the thread that runs them one after the other, ordered with the GPU by shared events.
//! What a graph looks like (its shape, its files) and what the GPU does around the products belong to the model that uses it.
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{mpsc, Arc, Mutex};

use micrinf_engine_common::{Error, Result};
use objc2::encode::{Encoding, RefEncode};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use super::gpu::{Buffer, Event, Gpu};

#[repr(C)]
struct CVBuffer {
    _p: [u8; 0],
}

// SAFETY: the Objective-C encoding of CVPixelBufferRef, a pointer to the opaque struct __CVBuffer
unsafe impl RefEncode for CVBuffer {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("__CVBuffer", &[]));
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    static kCVPixelBufferIOSurfacePropertiesKey: *const AnyObject;
    static kCVPixelBufferMetalCompatibilityKey: *const AnyObject;
    fn CVPixelBufferCreate(
        alloc: *const c_void,
        width: usize,
        height: usize,
        format: u32,
        attributes: *const AnyObject,
        out: *mut *mut CVBuffer,
    ) -> i32;
    fn CVPixelBufferGetIOSurface(p: *mut CVBuffer) -> *mut c_void;
    fn CVPixelBufferRelease(p: *mut CVBuffer);
}
#[link(name = "IOSurface", kind = "framework")]
extern "C" {
    fn IOSurfaceGetBaseAddress(s: *mut c_void) -> *mut u8;
    fn IOSurfaceGetBytesPerRow(s: *mut c_void) -> usize;
    fn IOSurfaceGetAllocSize(s: *mut c_void) -> usize;
}
#[link(name = "CoreML", kind = "framework")]
extern "C" {}

const ONE_COMPONENT_8: u32 = u32::from_be_bytes(*b"L008");
const ONE_COMPONENT_16_HALF: u32 = u32::from_be_bytes(*b"L00h");

/// An Objective-C object handed to the thread of the Neural Engine.
#[derive(Clone)]
struct Obj(Retained<AnyObject>);
// SAFETY: the objects are Core ML models (documented as usable from one thread at a time: only the runner's thread calls them),
// arrays and dictionaries that nothing changes after they are built; reference counts are atomic
unsafe impl Send for Obj {}

/// A `[1, rows, 1, cols]` array in memory the GPU and the Neural Engine share.
pub struct Surface {
    array: Obj,
    /// the same memory for the GPU, rows without gaps
    pub buf: Buffer,
    /// (declared last: fields drop in order, so the array and the buffer are gone before the pixel buffer is released)
    #[allow(dead_code)] // (held for its drop)
    pixels: Pixels,
}

/// A retained CoreVideo pixel buffer, released when this is dropped.
struct Pixels(*mut CVBuffer);

impl Drop for Pixels {
    fn drop(&mut self) {
        // SAFETY: retained by CVPixelBufferCreate in `Surface::new` and owned by this value alone; the array holds a reference of
        // its own. The fields of a `Surface` before this one (the array, and the no-copy buffer over the IOSurface's memory, which
        // unpins its region as it is released) are dropped first
        unsafe { CVPixelBufferRelease(self.0) };
    }
}

const PAGE_BYTES: usize = 16384;

/// Validates an IOSurface's row stride, alignment and allocation size before wrapping it as a no-copy Metal buffer.
/// Returns the page-rounded byte length guaranteed to be within `alloc` floored to `PAGE_BYTES`.
fn validated_surface_len(
    rows: usize,
    cols: usize,
    size: usize,
    stride: usize,
    base_addr: usize,
    alloc: usize,
) -> Result<usize> {
    let needed = rows.checked_mul(stride).ok_or_else(|| Error(format!("IOSurface {rows} x {cols}: size overflow")))?;
    let expected_stride =
        cols.checked_mul(size).ok_or_else(|| Error(format!("IOSurface {rows} x {cols}: stride overflow")))?;
    let alloc_aligned = alloc & !(PAGE_BYTES - 1);
    if needed == 0 || stride != expected_stride || !base_addr.is_multiple_of(PAGE_BYTES) || alloc_aligned < needed {
        return Err(Error(format!(
            "IOSurface {rows} x {cols}: rows of {stride} bytes at {base_addr:#x} (alloc {alloc})"
        )));
    }
    Ok(needed.next_multiple_of(PAGE_BYTES))
}

impl Surface {
    /// INT8 values, or fp16 (`half`).
    pub fn new(gpu: &Gpu, rows: usize, cols: usize, half: bool) -> Result<Surface> {
        let size = if half { 2 } else { 1 };
        let mut px: *mut CVBuffer = std::ptr::null_mut();
        // SAFETY: the two keys are constants of CoreVideo, loaded with the framework; the attributes are a dictionary of property-list values;
        // `px` receives a retained buffer, released by `Pixels::drop`
        let (status, shape) = unsafe {
            let empty: Retained<AnyObject> = msg_send![class!(NSDictionary), dictionary];
            let yes: Retained<AnyObject> = msg_send![class!(NSNumber), numberWithBool: Bool::YES];
            let attributes: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), dictionary];
            let _: () = msg_send![&*attributes, setObject: &*empty, forKey: kCVPixelBufferIOSurfacePropertiesKey];
            let _: () = msg_send![&*attributes, setObject: &*yes, forKey: kCVPixelBufferMetalCompatibilityKey];
            let format = if half { ONE_COMPONENT_16_HALF } else { ONE_COMPONENT_8 };
            let s = CVPixelBufferCreate(std::ptr::null(), cols, rows, format, &*attributes, &mut px);
            (s, NSArray::from_retained_slice(&[1, rows, 1, cols].map(NSNumber::new_usize)))
        };
        if status != 0 || px.is_null() {
            return Err(Error(format!("CVPixelBufferCreate({rows} x {cols}): {status}")));
        }
        // (from here on an early return releases it)
        let pixels = Pixels(px);
        // SAFETY: `px` is a live pixel buffer backed by an IOSurface (the attributes ask for one)
        let s = unsafe { CVPixelBufferGetIOSurface(px) };
        if s.is_null() {
            return Err(Error(format!("CVPixelBufferCreate({rows} x {cols}): missing IOSurface")));
        }
        // SAFETY: `s` is non-null and owned by the retained pixel buffer `px`
        let (base, stride, alloc) =
            unsafe { (IOSurfaceGetBaseAddress(s), IOSurfaceGetBytesPerRow(s), IOSurfaceGetAllocSize(s)) };
        let base = NonNull::new(base).ok_or_else(|| Error("an IOSurface without memory".into()))?;
        let buf_len = validated_surface_len(rows, cols, size, stride, base.as_ptr() as usize, alloc)?;
        // SAFETY: page aligned (checked); `buf_len` is a multiple of 16384, >= `rows * stride`, and <= `alloc` floored to 16384;
        // the IOSurface stays mapped while `px` is retained, which `Pixels::drop` releases after the buffer is unpinned
        // (the field order of `Surface`)
        let buf = unsafe { gpu.buffer_no_copy(base, buf_len)? };
        // SAFETY: initWithPixelBuffer:shape: (macOS 12) retains the pixel buffer; the shape is an array of NSNumber
        let array: Option<Retained<AnyObject>> = unsafe {
            let a: Allocated<AnyObject> = msg_send![class!(MLMultiArray), alloc];
            msg_send![a, initWithPixelBuffer: px, shape: &*shape]
        };
        let array = Obj(array.ok_or_else(|| Error("MLMultiArray over an IOSurface".into()))?);
        Ok(Surface { array, buf, pixels })
    }
}

/// One product: `x` by `w`, the two halves of the result into `y`.
struct Job {
    n: u64,
    model: Obj,
    inputs: Obj,
    options: Obj,
    y0: Obj,
    y1: Obj,
    /// the value of the event `inputs` from which `x` is ready
    x_ready: u64,
    /// and of the event `aux` (0: none)
    aux_ready: u64,
}

/// The thread of the Neural Engine, and the events that order it with the GPU.
pub struct Runner {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// raised by the GPU: inputs of products are ready (one value per input)
    pub inputs: Event,
    /// raised by the GPU: the weights of product n are decoded
    pub weights: Event,
    /// raised by the runner: product n is done
    pub done: Event,
    /// raised by a second GPU queue whose inputs a product may also wait for ([`Runner::push_after`]): its own values, so that
    /// two queues never raise one event out of order
    pub aux: Event,
    /// the first failure: the products after it are skipped (and still counted as done, so nothing waits for ever)
    failed: Arc<Mutex<Option<String>>>,
    /// seconds the Neural Engine's calls took
    busy: Arc<Mutex<f64>>,
}

/// How long a product waits for the GPU before it gives up.
const WAIT_MS: u64 = 60_000;

fn run(job: &Job, inputs: &Event, aux: &Event, weights: &Event, busy: &Mutex<f64>) -> std::result::Result<(), String> {
    if !inputs.wait(job.x_ready, WAIT_MS) || !aux.wait(job.aux_ready, WAIT_MS) || !weights.wait(job.n, WAIT_MS) {
        return Err(format!("product {}: the GPU did not deliver its inputs", job.n));
    }
    let t = std::time::Instant::now();
    let mut error: *mut NSError = std::ptr::null_mut();
    // SAFETY: predictionFromFeatures:options:error: of an MLModel with a feature provider and prediction options, all alive in
    // `job`; `error` receives an autoreleased error (the caller runs in an autorelease pool)
    let out: Option<Retained<AnyObject>> = unsafe {
        msg_send![&*job.model.0, predictionFromFeatures: &*job.inputs.0, options: &*job.options.0, error: &mut error]
    };
    *busy.lock().unwrap_or_else(|e| e.into_inner()) += t.elapsed().as_secs_f64();
    let Some(out) = out else {
        // SAFETY: a failed prediction leaves an error or nothing
        let text = unsafe { error.as_ref() }.map(|e| e.localizedDescription().to_string()).unwrap_or_default();
        return Err(format!("product {}: {text}", job.n));
    };
    // Core ML may ignore the memory it was given for the results without an error: then the GPU would read old values
    let same_backing = |name: &str, expected: &Obj| -> bool {
        // SAFETY: `out` is an MLFeatureProvider whose multi-array features are `y0` and `y1`; `expected` is the
        // MLMultiArray backing passed in `options`
        unsafe {
            let v: Option<Retained<AnyObject>> = msg_send![&*out, featureValueForName: &*NSString::from_str(name)];
            let a: Option<Retained<AnyObject>> = v.and_then(|v| msg_send![&*v, multiArrayValue]);
            a.is_some_and(|a| {
                if Retained::as_ptr(&a) == Retained::as_ptr(&expected.0) {
                    return true;
                }
                let pa: *mut CVBuffer = msg_send![&*a, pixelBuffer];
                let pe: *mut CVBuffer = msg_send![&*expected.0, pixelBuffer];
                if pa.is_null() || pe.is_null() {
                    return false;
                }
                let sa = CVPixelBufferGetIOSurface(pa);
                let se = CVPixelBufferGetIOSurface(pe);
                !sa.is_null() && sa == se
            })
        }
    };
    if same_backing("y0", &job.y0) && same_backing("y1", &job.y1) {
        Ok(())
    } else {
        Err(format!("product {}: Core ML did not write into the shared memory", job.n))
    }
}

impl Runner {
    pub fn new(gpu: &Gpu, thread_name: &str) -> Result<Runner> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (inputs, weights, done, aux) = (gpu.event()?, gpu.event()?, gpu.event()?, gpu.event()?);
        let (failed, busy) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(0.0)));
        let (i, w, d, f, b, x) =
            (inputs.clone(), weights.clone(), done.clone(), failed.clone(), busy.clone(), aux.clone());
        let thread = std::thread::Builder::new()
            .name(thread_name.to_string())
            .spawn(move || {
                // SAFETY: sets the calling thread's own quality of service
                unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) };
                for job in rx {
                    let mut slot = f.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        drop(slot);
                        let r = objc2::rc::autoreleasepool(|_| run(&job, &i, &x, &w, &b));
                        slot = f.lock().unwrap_or_else(|e| e.into_inner());
                        if let Err(e) = r {
                            *slot = Some(e);
                        }
                    }
                    drop(slot);
                    d.signal(job.n);
                }
            })
            .map_err(|e| Error(format!("the Neural Engine's thread: {e}")))?;
        Ok(Runner { jobs: Some(tx), thread: Some(thread), inputs, weights, done, aux, failed, busy })
    }

    /// Abandon a timed-out runner without joining its thread. Each queued job retains its graph
    /// and multi-arrays, which retain the pixel buffers until the last prediction returns.
    pub(crate) fn detach(mut self) {
        self.thread.take();
    }

    /// The first failure since the last call, and the seconds spent in calls since then.
    pub fn take(&self) -> (Option<String>, f64) {
        let b = std::mem::take(&mut *self.busy.lock().unwrap_or_else(|e| e.into_inner()));
        (self.failed.lock().unwrap_or_else(|e| e.into_inner()).take(), b)
    }

    /// Queues product `n` (counted from 1, in order): it starts when its weights are decoded and the event `inputs` has reached `x_ready`.
    pub fn push(&self, n: u64, x_ready: u64, model: &Graph, x: &Surface, w: &Surface, y: &[Surface; 2]) -> Result<()> {
        self.push_after(n, (x_ready, 0), model, x, w, y)
    }

    /// As [`Runner::push`], the input ready once `inputs` has reached `ready.0` and `aux` `ready.1`.
    pub fn push_after(
        &self,
        n: u64,
        (x_ready, aux_ready): (u64, u64),
        model: &Graph,
        x: &Surface,
        w: &Surface,
        y: &[Surface; 2],
    ) -> Result<()> {
        let dict = |k: [&str; 2], v: [&Obj; 2]| -> Retained<NSDictionary<NSString, AnyObject>> {
            let k = k.map(NSString::from_str);
            NSDictionary::from_retained_objects(&[&*k[0], &*k[1]], &[v[0].0.clone(), v[1].0.clone()])
        };
        let mut error: *mut NSError = std::ptr::null_mut();
        // SAFETY: an MLDictionaryFeatureProvider over two multi-arrays (a documented value type) and prediction options whose
        // output backings are multi-arrays of the outputs' shapes
        let (inputs, options) = unsafe {
            let d = dict(["x0", "w0"], [&x.array, &w.array]);
            let a: Allocated<AnyObject> = msg_send![class!(MLDictionaryFeatureProvider), alloc];
            let p: Option<Retained<AnyObject>> = msg_send![a, initWithDictionary: &*d, error: &mut error];
            let o: Retained<AnyObject> = msg_send![class!(MLPredictionOptions), new];
            let d = dict(["y0", "y1"], [&y[0].array, &y[1].array]);
            let _: () = msg_send![&*o, setOutputBackings: &*d];
            (p.ok_or_else(|| Error("MLDictionaryFeatureProvider".into()))?, o)
        };
        let job = Job {
            n,
            model: model.0.clone(),
            inputs: Obj(inputs),
            options: Obj(options),
            y0: y[0].array.clone(),
            y1: y[1].array.clone(),
            x_ready,
            aux_ready,
        };
        self.jobs
            .as_ref()
            .and_then(|j| j.send(job).ok())
            .ok_or_else(|| Error("the Neural Engine's thread has ended".into()))
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A loaded graph.
pub struct Graph(Obj);

fn graph_dir() -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new().prefix("micrinf-ane-").suffix(".mlmodelc").tempdir()
}

#[test]
fn surface_validation_checks_stride_alignment_and_alloc_size() {
    let ok = validated_surface_len(4, 128, 2, 256, PAGE_BYTES * 2, PAGE_BYTES + 4096);
    assert_eq!(ok.unwrap(), PAGE_BYTES);
    assert!(validated_surface_len(4, 128, 2, 256, PAGE_BYTES + 16, PAGE_BYTES).is_err(), "misaligned base");
    assert!(validated_surface_len(4, 128, 2, 258, PAGE_BYTES, PAGE_BYTES).is_err(), "unexpected stride");
    assert!(
        validated_surface_len(128, 128, 2, 256, PAGE_BYTES, PAGE_BYTES + 16383).is_err(),
        "alloc floored to 16 KiB is smaller than rows * stride"
    );
    assert!(validated_surface_len(0, 128, 2, 256, PAGE_BYTES, PAGE_BYTES).is_err(), "empty surface");
    assert!(validated_surface_len(usize::MAX, 2, 1, 2, PAGE_BYTES, PAGE_BYTES).is_err(), "size overflow");
}

#[test]
fn concurrent_graph_loads_have_private_temporary_folders() {
    let a = graph_dir().unwrap();
    let b = graph_dir().unwrap();
    assert_ne!(a.path(), b.path());
    let file = a.path().join("model");
    std::fs::write(&file, b"x").unwrap();
    drop(a);
    assert!(!file.parent().unwrap().exists());
    assert!(b.path().exists());
}

impl Graph {
    /// Writes the compiled graph (the three files of a `.mlmodelc` folder) to a folder of its own in the temporary files and loads it
    /// for the Neural Engine; `name` tells the graph in errors.
    pub fn load(name: &str, files: &[(&str, &[u8])]) -> Result<Graph> {
        let temp = graph_dir()?;
        let dir = temp.path();
        for (f, bytes) in files {
            std::fs::write(dir.join(f), bytes)?;
        }
        let mut error: *mut NSError = std::ptr::null_mut();
        // SAFETY: a file URL, a configuration with the documented compute units (3: CPU and Neural Engine), and the model's designated loader
        let model: Option<Retained<AnyObject>> = unsafe {
            let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(&dir.to_string_lossy()), true);
            let c: Retained<AnyObject> = msg_send![class!(MLModelConfiguration), new];
            let _: () = msg_send![&*c, setComputeUnits: 3isize];
            msg_send![class!(MLModel), modelWithContentsOfURL: &*url, configuration: &*c, error: &mut error]
        };
        // SAFETY: a failed load leaves an error or nothing
        let text = || unsafe { error.as_ref() }.map(|e| e.localizedDescription().to_string()).unwrap_or_default();
        Ok(Graph(Obj(model.ok_or_else(|| Error(format!("loading the graph {name}: {}", text())))?)))
    }
}
