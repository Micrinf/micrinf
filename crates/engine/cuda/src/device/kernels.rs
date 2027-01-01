//! The CUDA kernels of the engine (`kernels/*.cu`, `*.cuh`; Muse Glimmer's in `kernels/muse/`), compiled by build.rs into
//! two fatbins (Qwen4's, Muse Glimmer's) with SASS (and optionally PTX) for each target architecture ([`ARCHS`]; default: sm_110a Jetson Thor on aarch64, sm_86 / 89 / 120
//! and PTX on x86_64). Load with `cuModuleLoadData` (the driver picks the image of the current device).

#[repr(C, align(8))]
struct Aligned<T: ?Sized>(T);

/// The fatbin bytes of Qwen4's kernels (8-byte aligned).
pub fn fatbin() -> &'static [u8] {
    static DATA: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin")));
    &DATA.0
}

/// The fatbin bytes of Muse Glimmer's kernels (`kernels/muse/muse.cu`; 8-byte aligned).
pub fn muse_fatbin() -> &'static [u8] {
    static DATA: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/muse.fatbin")));
    &DATA.0
}

/// Kernel sources (for diagnostics and tests): the file nvcc compiles and the files it includes.
pub const SOURCES: &[(&str, &str)] = &[
    ("kernels.cu", include_str!("../../kernels/kernels.cu")),
    ("common.cuh", include_str!("../../kernels/common.cuh")),
    ("trellis.cuh", include_str!("../../kernels/trellis.cuh")),
    ("dense.cuh", include_str!("../../kernels/dense.cuh")),
    ("dense_tr.cuh", include_str!("../../kernels/dense_tr.cuh")),
    ("hyper.cuh", include_str!("../../kernels/hyper.cuh")),
    ("deltanet.cuh", include_str!("../../kernels/deltanet.cuh")),
    ("attention.cuh", include_str!("../../kernels/attention.cuh")),
    ("experts.cuh", include_str!("../../kernels/experts.cuh")),
    ("head.cuh", include_str!("../../kernels/head.cuh")),
    ("dense_prefill.cuh", include_str!("../../kernels/dense_prefill.cuh")),
    ("deltanet_prefill.cuh", include_str!("../../kernels/deltanet_prefill.cuh")),
    ("attention_prefill.cuh", include_str!("../../kernels/attention_prefill.cuh")),
    ("experts_prefill.cuh", include_str!("../../kernels/experts_prefill.cuh")),
    ("offload.cuh", include_str!("../../kernels/offload.cuh")),
    ("pages.cuh", include_str!("../../kernels/pages.cuh")),
];

/// Muse Glimmer's kernel sources (for diagnostics and tests).
pub const MUSE_SOURCES: &[(&str, &str)] = &[
    ("muse/muse.cu", include_str!("../../kernels/muse/muse.cu")),
    ("muse/common.cuh", include_str!("../../kernels/muse/common.cuh")),
    ("muse/codes.cuh", include_str!("../../kernels/muse/codes.cuh")),
    ("muse/dense.cuh", include_str!("../../kernels/muse/dense.cuh")),
    ("muse/fm.cuh", include_str!("../../kernels/muse/fm.cuh")),
    ("muse/dense_prefill.cuh", include_str!("../../kernels/muse/dense_prefill.cuh")),
    ("muse/norms.cuh", include_str!("../../kernels/muse/norms.cuh")),
    ("muse/attention.cuh", include_str!("../../kernels/muse/attention.cuh")),
    ("muse/draft.cuh", include_str!("../../kernels/muse/draft.cuh")),
];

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
