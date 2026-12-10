//! Shared setup of the GPU tests.
use micrinf_engine_metal::gpu::Gpu;

/// The GPU for a kernel test, or None to skip the test: the kernels need an Apple M5 or later (Metal 4 tensor ops on
/// the neural accelerators), so other GPUs skip by default. `MICRINF_GPU_TESTS=1` runs the tests on any GPU,
/// `MICRINF_GPU_TESTS=0` skips them everywhere.
pub fn gpu() -> Option<Gpu> {
    let force = std::env::var("MICRINF_GPU_TESTS").ok();
    if force.as_deref() == Some("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return None;
    }
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) if force.is_none() => {
            eprintln!("skipped: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    let name = gpu.name();
    // "Apple M5", "Apple M5 Pro", ...
    let generation =
        name.strip_prefix("Apple M").and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u32>().ok());
    if force.as_deref() == Some("1") || generation.is_some_and(|g| g >= 5) {
        Some(gpu)
    } else {
        eprintln!("skipped: {name} is not an Apple M5 or later (MICRINF_GPU_TESTS=1 runs the test anyway)");
        None
    }
}
