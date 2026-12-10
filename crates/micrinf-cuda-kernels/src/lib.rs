//! The CUDA kernels of the Micrinf CUDA engine (`cuda/*.cu`), compiled by build.rs into one fatbin with SASS (and
//! optionally PTX) for each target architecture ([`ARCHS`]; default: sm_110a Jetson Thor on aarch64, sm_86 / 89 / 120
//! and PTX on x86_64). Load with `cuModuleLoadData` (the driver picks the image of the current device). Linux only: on other targets (the macOS build of the workspace) the crate
//! is empty and build.rs runs no compiler.
#![cfg(target_os = "linux")]

/// The fatbin bytes (8-byte aligned).
pub fn fatbin() -> &'static [u8] {
    #[repr(C, align(8))]
    struct Aligned<T: ?Sized>(T);
    static DATA: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin")));
    &DATA.0
}

/// Kernel sources (for diagnostics and tests).
pub const SOURCES: &[(&str, &str)] = &[("kernels.cu", include_str!("../cuda/kernels.cu"))];

include!(concat!(env!("OUT_DIR"), "/kernels_meta.rs"));

/// How the fatbin runs on a GPU of compute capability `sm` (major, minor): Some(true) with a SASS image, Some(false)
/// through PTX (compiled by the driver at load), None not at all.
pub fn coverage(sm: (i32, i32)) -> Option<bool> {
    let dev = (sm.0 * 10 + sm.1) as u32;
    let num = |a: &str| a.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse::<u32>().ok();
    let specific = |a: &str| a.ends_with(|c: char| c.is_ascii_alphabetic());
    let mut ptx = false;
    for a in ARCHS {
        match a.strip_prefix("compute_") {
            Some(p) => {
                if num(p).is_some_and(|n| if specific(p) { n == dev } else { n <= dev }) {
                    ptx = true;
                }
            }
            None => {
                // SASS runs on the same major with an equal or higher minor ("a" / "f" variants: that SM only)
                if num(a).is_some_and(|n| if specific(a) { n == dev } else { n / 10 == dev / 10 && n <= dev }) {
                    return Some(true);
                }
            }
        }
    }
    ptx.then_some(false)
}
