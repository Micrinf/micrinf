//! Which kernel route runs where: the choices that depend on what the GPU can do (neural accelerators, the machine's
//! setting of the sums, [`sums`]) and on the shapes: trellis accumulation, the A1 linears, the expert tiles of verify
//! passes and the prefill routes.
//!
//! What the GPU can do is asked in one place, [`matrix_units`]: whether it has the matrix units (the neural accelerators of
//! Apple GPU family 10, the M5: Metal's matmul2d, the NAX tiles of the kernels, INT8 x INT8 products). The choices
//! below that have a route for the plain cores ask it: [`c8_nax_min`] (the trellis projections' canonical order,
//! dense_trellis_matvec_rows_nax), [`a1f16_fits`] (the fp16 linears' canonical order, dense_int8_matvec_rows_nax), the
//! setting of the sums ([`sums::sums`], which the two before follow), the DFlash2 draft's `nax` bits
//! (draft/dflash2/draft.rs) and its cost table of verify passes (draft/dflash2/tree.rs), the vision tower's attention
//! ([`vision_attention_nax`]). MICRINF_MATRIX_UNITS=0 answers no on any Mac (for trying those routes on an M5).
//!
//! Needs the matrix units, no other route yet (the kernels are built on them; an engine on a GPU without them cannot run
//! these):
//! - the decode, verify and tree attention and the indexer scores: attention_keys_nax, attention_indexer_scores_nax
//!   (ops/attention.rs `attn_rows`, `idx_scores`; context/tiered.rs, specs/decode.rs `cap_kernels`)
//! - every prefill kernel (specs/prefill.rs `source_for` puts the NAX header in the one library): the dense products
//!   dense_matmul_prefill_nax, dense_matmul_thin_prefill_nax, the trellis projections dense_trellis_matmul_prefill_nax
//!   (ops/dense.rs `linear_q8`), the attention attention_split_dim_prefill_nax, attention_tile_prefill_nax,
//!   attention_blocked_sparse_prefill_nax, attention_indexer_scores_per_query_prefill_nax (ops/attention.rs `prefill`),
//!   the routed experts experts_grouped_prefill_nax with its INT8 form (ops/experts.rs `prefill`: `TILE_ROWS`,
//!   `tile_cfg`, `max_tiles` in run/chunk.rs), the delta rule deltanet_chunk_prefill_nax (large chunks:
//!   deltanet_scan_prep_prefill_nax and deltanet_scan_prefill_nax; ops/deltanet.rs `prefill`); [`prefill::C8Route`] and
//!   `Prefill::is_large` / `LARGE` (run/chunk.rs) choose between routes that use them
//! - the DFlash2 draft's block attention draft_dflash2_context_attention_nax (draft/dflash2/draft.rs)
//!
//! The plain cores' kernels do not depend on it: the MLX gemv tile choice `gemv_cfg` (specs/decode.rs), the expert
//! tiles of verify passes ([`xcfg`], experts_tiles_verify / experts_up_tiles_verify / experts_down_tiles_verify) and
//! the column tiles of prefill (experts_up_tiles_prefill / experts_down_tiles_prefill).
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::device::gpu::Gpu;

static MATRIX_UNITS: OnceLock<bool> = OnceLock::new();

/// Whether the GPU has the matrix units: Apple GPU family 10 or later (M5, A19), where the neural accelerators sit in
/// every GPU core ([`MTLGPUFamily::Apple10`](objc2_metal::MTLGPUFamily); M4 and earlier answer no). Asked once: the
/// first answer holds for the process (one GPU), and every route decision that needs it follows (those without a
/// [`Gpu`] at hand through [`units`]). MICRINF_MATRIX_UNITS=0 answers no on an M5, to try the routes for the plain cores.
pub fn matrix_units(gpu: &Gpu) -> bool {
    *MATRIX_UNITS.get_or_init(|| std::env::var("MICRINF_MATRIX_UNITS").as_deref() != Ok("0") && gpu.supports_apple10())
}

/// What [`matrix_units`] found when the [`Gpu`] was created (the same answer for the choices that have none at hand).
pub(crate) fn units() -> bool {
    MATRIX_UNITS.get().copied().unwrap_or(true)
}

/// Whether the vision tower's attention runs on the matrix units (vision_attention_flash_nax), else on simdgroup
/// matrices (vision_attention_flash); MICRINF_VISION_ATTENTION=flash takes the second on any GPU, =nax96 the OCR tower's older head width of 96 (its own: 80). The tower's products
/// (dense_matmul_prefill_nax) have no other route yet.
pub(crate) fn vision_attention_nax(gpu: &Gpu) -> bool {
    matrix_units(gpu) && std::env::var("MICRINF_VISION_ATTENTION").as_deref() != Ok("flash")
}

use crate::qwen4::run::verify::TMAX;
use micrinf_engine_common::model::H;
use sums::Sums;

/// Accumulation of the trellis GEMVs (kernels/trellis.metal `FA`): 0 fp16 blocks of 8 (as the routed experts), 1 f32 in
/// value order, 2 the A1 canonical order (seg_canon: the multi-row passes may run on the neural accelerators,
/// dense_trellis_matvec_rows_nax), 3 f32 in two chains (even / odd values), 4 f32 blocks of 8. Default: 1 or 2 by
/// tensor ([`c8_fa_of`]) and by the machine's setting (the `sums` module below); `MICRINF_C8_FA` overrides it for all
/// tensors (read once), [`set_c8_fa`] for tests (before an engine is built: its pipelines carry the value).
static C8_FA: AtomicUsize = AtomicUsize::new(usize::MAX);

const C8_FA_DEFAULT: usize = BY_TENSOR;

/// [`c8_fa`]: [`c8_fa_of`] chooses.
pub(crate) const BY_TENSOR: usize = 5;

/// The accumulation variant of the trellis GEMVs.
pub(crate) fn c8_fa() -> usize {
    let v = C8_FA.load(Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let v =
        std::env::var("MICRINF_C8_FA").ok().and_then(|s| s.parse().ok()).filter(|&v| v <= 5).unwrap_or(C8_FA_DEFAULT);
    C8_FA.store(v, Ordering::Relaxed);
    v
}

/// Sets the accumulation variant (0..=5: [`C8_FA`], 5 by tensor) for engines built from now on (tests / experiments).
pub fn set_c8_fa(v: usize) {
    assert!(v <= 5, "C8 accumulation variant {v}");
    C8_FA.store(v, Ordering::Relaxed);
}

/// Passes of at least this many rows compute the trellis projections that sum in the canonical order (FA 2) on the
/// matrix units of the GPU (dense_trellis_matvec_rows_nax), with the same result as on its plain cores; MICRINF_C8_NAX
/// (rows; 0: never), default 3.
pub(crate) fn c8_nax_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if !units() {
        return 0;
    }
    *V.get_or_init(|| std::env::var("MICRINF_C8_NAX").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

/// Whether `s` rows of a K x N trellis projection run on dense_trellis_matvec_rows_nax (`prefill::c8_nax_fits`: the
/// prefill tile of dense_trellis_matmul_prefill_nax).
pub(crate) fn c8_can_fits(k: usize, n: usize, s: usize) -> bool {
    c8_fa_of(k, n) == 2 && c8_nax_min() > 0 && s >= c8_nax_min()
}

/// The accumulation of a K x N tensor, the same for every row count (a decode step and a verify row give the same
/// numbers). The wide projections of the hidden state (qkvz, query, the lm_head's stage 1) take the canonical order:
/// from 3 rows on the neural accelerators compute them in the time of the weights' read. The other tensors are faster
/// in value order up to 8 rows, the size of the draft's trees. M5 Air, 3.8-bit model, GPU ms of a verify pass of 1 / 3
/// / 4 / 8 / 16 rows: value order 24.6 / 30.6 / 34.2 / 51.7 / 91.9, canonical 25.5 / 33.4 / 35.9 / 46.1 / 63.9, this
/// choice (with the fp16 linears', `a1f16_fits`) 24.7 / 30.4 / 32.9 / 44.9 / 74.2.
pub(crate) fn c8_fa_of(k: usize, n: usize) -> usize {
    match c8_fa() {
        BY_TENSOR if k == H && n >= 4 * H && sums::sums() == Sums::Mixed => 2,
        BY_TENSOR => 1,
        fa => fa,
    }
}

/// The accumulation of the lm_head's rescored rows (head_rescore, head_rescore_rows)
pub(crate) fn c8_fa_rows() -> usize {
    match c8_fa() {
        BY_TENSOR => 1,
        fa => fa,
    }
}

/// Most rows of one dense_trellis_matvec_rows / dense_trellis_matvec_rows_inject dispatch of the verify / merged passes
/// and the DFlash2 draft's lm_head stage (one weight decode for all its rows; any row count gives the same arithmetic
/// per row): MICRINF_C8_ROWS (1..=16), default 8. M5 Air, GPU ms of a verify pass with 8 / 16 rows per dispatch:
/// 3.8-bit model 12 rows 57.8 / 57.6, 16 rows 71.2 / 75.9; 1.9-bit model 12 rows 55.1 / 58.9, 16 rows 65.1 / 68.1; 1 to
/// 8 rows the same.
pub(crate) fn c8_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MICRINF_C8_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 16))
}

/// `s` rows in dispatches of at most [`c8_chunk`] rows, sizes as even as possible: (first row, rows) per dispatch.
pub(crate) fn c8_chunks(s: usize) -> impl Iterator<Item = (usize, usize)> {
    let n = s.div_ceil(c8_chunk()).max(1);
    let (q, rem) = (s / n, s % n);
    (0..n).scan(0, move |r0, j| {
        let r = q + (j < rem) as usize;
        let c = (*r0, r);
        *r0 += r;
        Some(c)
    })
}

/// A1 linears in the group-partials order (dense_int8_matvec_rows_nax ORD 1) with the ALU twin dense_int8_matvec_rows
/// for passes of at most the given rows: (on, max ALU rows); MICRINF_A1Q8_ALU (0: off, 1 / 2: rows; default 1)
pub(crate) fn a1q8_alu() -> (bool, usize) {
    static X: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    *X.get_or_init(|| {
        let v = std::env::var("MICRINF_A1Q8_ALU").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize);
        (v > 0, v.min(2))
    })
}
/// A1: the fp16 linears (HLin: PLE key / value, ba, kv, indexer q, router; K % 128 == 0, N % 16 == 0) of decode steps
/// and verify / merged / tree passes on dense_int8_matvec_rows_nax (the neural accelerators in the canonical order; 1
/// row: its ALU twin dense_int8_matvec_rows, see [`a1f16_alu`]). Default: those of 640 outputs or more; the router
/// (256) and ba (64) are faster on their old kernels up to 8 rows. With the plain cores' setting (the `sums` module
/// below): none. MICRINF_A1F16: 0 none, 1 all.
pub(crate) fn a1f16_fits(k: usize, n: usize) -> bool {
    if !units() {
        return false;
    }
    static MIN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let g = k / 128;
    let forced = *MIN.get_or_init(|| match std::env::var("MICRINF_A1F16").as_deref() {
        Ok("0") => Some(usize::MAX),
        Ok("1") => Some(0),
        _ => None,
    });
    let min = forced.unwrap_or(match sums::sums() {
        sums::Sums::Mixed => 640,
        sums::Sums::Cores => usize::MAX,
    });
    n >= min && k.is_multiple_of(128) && n.is_multiple_of(16) && (g <= 32 || g.is_multiple_of(32))
}
/// dense_int8_matvec_rows for a 1-row pass of an fp16 linear (MICRINF_A1F16_ALU: 0 / 1, default 1: 2-bit step 23.4-23.6
/// ms with the neural accelerators at 1 row, 23.0-23.4 with the ALU twin)
pub(crate) fn a1f16_alu(s: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    s == 1 && a1q8_alu().0 && *ON.get_or_init(|| std::env::var("MICRINF_A1F16_ALU").map(|v| v != "0").unwrap_or(true))
}
/// K chunks of dense_int8_matvec_rows_nax for a K x N matrix (part of the canonical order: a function of the shape
/// only): the smallest power of two (<= 8, whole 128-groups per chunk) that gives at least MICRINF_A1Q8_SG simdgroups
/// (default 0: no split; 512 measured slower at 1 row)
pub(crate) fn a1q8_split(k: usize, n: usize) -> usize {
    static SG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let sg = *SG.get_or_init(|| std::env::var("MICRINF_A1Q8_SG").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let mut sp = 1;
    while sp < 8 && (n / 16) * sp < sg && k.is_multiple_of(128 * sp * 2) {
        sp *= 2;
    }
    sp
}
/// Blocks of 16 rows per threadgroup of the A1 NAX kernels for a pass of `s` rows (one weight decode for up to 64
/// rows; the block count changes no bits): 1 / 2 / 4; MICRINF_A1MB caps it (default 4)
pub(crate) fn a1_mb(s: usize) -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("MICRINF_A1MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4));
    let b = s.div_ceil(16);
    (if b <= 1 {
        1
    } else if b <= 2 {
        2
    } else {
        4
    })
    .min(cap.max(1))
}
/// The MB values of [`a1_mb`]
pub(crate) const A1_MBS: [usize; 3] = [1, 2, 4];

/// Smallest verify pass whose routed experts run grouped by expert (experts_up_grouped_verify /
/// experts_down_input_verify / experts_down_grouped_verify)
pub(crate) const GROUPED_MIN: usize = 3;

/// Grouped verify passes of at least this many rows run their routed experts as expert tiles (experts_tiles_verify)
/// instead of experts_up_grouped_verify / experts_down_grouped_verify: the picks grouped by expert on the GPU, column
/// tiles of at most 8 rows (one decode per tile, per row bit-identical with experts_up / experts_down: only real tiles
/// do work). M5 Air, synthetic 3.8bit routing, gate/up ms per layer experts_up_grouped_verify -> column tiles: 8 rows
/// 0.358 -> 0.339, 16 rows 0.674 -> 0.577.
pub(crate) const XTILE_MIN: usize = 6;

/// Expert tile configuration of a pass: column tiles of at most `cap` rows (no expert reaches `smin`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct XCfg {
    pub smin: usize,
    pub cap: usize,
}

/// The expert tiles of a grouped pass of `s` rows (None: experts_up_grouped_verify / experts_down_grouped_verify):
/// column tiles from XTILE_MIN rows.
pub(crate) fn xcfg(s: usize) -> Option<XCfg> {
    (s >= XTILE_MIN).then_some(XCfg { smin: TMAX + 1, cap: 16 })
}

/// Routes of the prefill chunks.
pub(crate) mod prefill {
    /// Routed experts with fewer rows than this in a chunk run as column tiles on the ALU (experts_up_tiles_prefill / experts_down_tiles_prefill: one weight
    /// decode per 8 rows) instead of experts_grouped_prefill_nax's 16-row fragments; MICRINF_PF_COLMIN (default 5, 0: off; 2-bit prefill
    /// of 38 / 119 / 410 tokens 98 / 172 / 404 -> 81 / 154 / 385 ms, 2048 the same; 3: 83 / 156, 8: 86 / 163)
    pub(crate) fn col_min() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("MICRINF_PF_COLMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(5))
    }

    /// experts_up_tiles_prefill / experts_down_tiles_prefill arithmetic: fp16 pair products per 8 values (1) or the A1
    /// canonical order (0); MICRINF_PF_COLFAST (default 1)
    pub(crate) fn col_fast() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("MICRINF_PF_COLFAST").map(|v| v != "0").unwrap_or(true))
    }

    /// The most rows x rotations of a chunk that a trellis projection reads natively
    /// (dense_trellis_matmul_prefill_nax); from there on it is dequantized first. The native product decodes the weights
    /// again for each 64-row tile, the dequantizing route once. M5, GPU time of one projection, native / dequantizing, 3- to
    /// 8-bit codecs: 64 rows 0.25 to 0.45, 256 rows 0.6 to 0.85, 512 rows 0.8 to 1.0 (6-bit 1.0 to 1.2), 1024 rows 1.0
    /// to 1.3, 2048 rows 1.1 to 1.5; 8192 x 256 (N <= the rows) no faster at any row count.
    pub(crate) const NATIVE_ROWS: usize = 512;

    pub(crate) const fn mm_fits(k: usize, n: usize) -> bool {
        k.is_multiple_of(64) && n.is_multiple_of(128)
    }

    /// Prefill route of the trellis projections (MICRINF_C8_PREFILL): `deq` every projection as
    /// dense_trellis_decode_prefill + an fp16 GEMM, `nax` every one that fits dense_trellis_matmul_prefill_nax
    /// natively, `auto` (default) natively when it fits, rotating the chunk's rows costs less than dequantizing the
    /// weights (rows x rotations < N) and rows x rotations are at most NATIVE_ROWS (from there on the fp16 product of
    /// the dequantized weights is faster).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum C8Route {
        Deq,
        Nax,
        Auto,
    }

    impl C8Route {
        pub(crate) fn from_env() -> C8Route {
            match std::env::var("MICRINF_C8_PREFILL").as_deref() {
                Ok("deq") => C8Route::Deq,
                Ok("nax") => C8Route::Nax,
                _ => C8Route::Auto,
            }
        }
    }

    /// MLX gemm_thin_nax split for M rows: (SN, KS)
    pub(crate) fn thin_split(m: usize) -> (usize, usize) {
        if m < 2048 {
            (1, 4)
        } else {
            (2, 2)
        }
    }

    /// Whether a trellis projection (K, N, first tensor's rows N0) fits dense_trellis_matmul_prefill_nax: K a multiple
    /// of 512 (whole 64-column blocks of 16 segments x 4 states down to 4 segments x 16 states), every tensor's rows a
    /// multiple of the 64-row tile.
    pub(crate) fn c8_nax_fits(k: usize, n: usize, n0: usize) -> bool {
        k.is_multiple_of(512) && n0.is_multiple_of(C8_NAX[1]) && (n - n0).is_multiple_of(C8_NAX[1])
    }

    /// dense_trellis_matmul_prefill_nax tile: BM tokens, BN rows, NSG simdgroups (MLX's staged qmm tile; larger token
    /// tiles and 8 simdgroups were slower on the M5)
    pub(crate) const C8_NAX: [usize; 3] = [64, 64, 4];
}

pub mod sums {
    //! Which of two settings the engine computes its sums with, chosen once per machine.
    //!
    //! [`Sums::Cores`]: every tensor in value order on the plain GPU cores. [`Sums::Mixed`] (the default): the wide
    //! projections of the hidden state in the canonical order, which a verify pass of 3 or more rows computes on the matrix
    //! units (`c8_fa_of`, `a1f16_fits`). Which one is faster depends on the chip. The setting
    //! fixes the order of the sums, so decode steps and verify passes must share it: it is settled before the first request
    //! and the same with and without DFlash2.
    //!
    //! The first start with DFlash2 trees measures verify passes of 4 and 8 rows with both ([`Engine::measure_sums`]) and
    //! saves the choice in the cache directory, one for each version, model, macOS build and GPU ([`key`]). A start without
    //! DFlash2 uses what is saved; a choice that cannot be saved is not used, so that both always share one. Saved
    //! conversations name the setting they were computed with (MetalBackend::arithmetic). MICRINF_VERIFY=cores / mixed
    //! picks one and measures nothing.
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::qwen4::ops::dense::t_c8mvn;
    use crate::qwen4::run::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Sums {
        Cores,
        Mixed,
    }

    static CORES: AtomicBool = AtomicBool::new(false);

    /// The setting of the engines built from now on.
    pub fn set_sums(s: Sums) {
        CORES.store(s == Sums::Cores, Ordering::Relaxed);
    }

    /// The setting of the engines built from now on; always [`Sums::Cores`] on a GPU without the matrix units.
    pub fn sums() -> Sums {
        match CORES.load(Ordering::Relaxed) || !super::units() {
            true => Sums::Cores,
            false => Sums::Mixed,
        }
    }

    impl Sums {
        pub fn name(self) -> &'static str {
            match self {
                Sums::Cores => "cores",
                Sums::Mixed => "mixed",
            }
        }

        fn parse(s: &str) -> Option<Sums> {
            [Sums::Cores, Sums::Mixed].into_iter().find(|x| x.name() == s)
        }

        /// MICRINF_VERIFY (read once)
        pub fn forced() -> Option<Sums> {
            static V: std::sync::OnceLock<Option<Sums>> = std::sync::OnceLock::new();
            *V.get_or_init(|| {
                let v = std::env::var("MICRINF_VERIFY").ok().filter(|v| !v.is_empty())?;
                let s = Sums::parse(&v);
                if s.is_none() {
                    eprintln!("MICRINF_VERIFY={v} ignored: cores or mixed");
                }
                s
            })
        }
    }

    /// GPU ms of verify passes of [`ROWS`] rows, medians
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Measured {
        pub cores: [f64; 2],
        pub mixed: [f64; 2],
    }

    /// Rows of the measured passes, and how often each is measured.
    const ROWS: [usize; 2] = [4, 8];
    const TIMES: usize = 5;

    impl Measured {
        /// The plain cores only if they are at least 3 % faster over both sizes.
        pub fn choice(&self) -> Sums {
            let [c, m] = [self.cores, self.mixed].map(|x| x.iter().sum::<f64>());
            if c > 0.0 && c <= 0.97 * m {
                Sums::Cores
            } else {
                Sums::Mixed
            }
        }
    }

    /// What a saved choice holds for: this version, the model in `dir` (size and time of its weight files), the macOS build
    /// and the GPU.
    pub fn key(dir: &Path) -> String {
        let model = ["dense-remote.safetensors", "d4p-rows4/experts.bin"].map(|f| {
            let m = std::fs::metadata(dir.join(f)).ok();
            let t = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
            format!("{}:{}", m.map_or(0, |m| m.len()), t.map_or(0, |t| t.as_nanos()))
        });
        let os = crate::device::mlock::sysctl_string("kern.osversion").unwrap_or_default();
        let gpu = crate::device::gpu::default_name().unwrap_or_default();
        format!("{} | {} | {os} | {gpu}", env!("CARGO_PKG_VERSION"), model.join(" "))
    }

    /// The saved choices, a line each: the setting's name, a space, the key; the latest last.
    const FILE: &str = "verify-sums.txt";
    /// Choices kept (older versions, models and macOS builds fall out).
    const KEPT: usize = 16;

    /// The choice saved in `dir` for `key` (None: none, or unreadable).
    pub fn load(dir: &Path, key: &str) -> Option<Sums> {
        let s = std::fs::read_to_string(dir.join(FILE)).ok()?;
        s.lines().filter_map(|l| l.split_once(' ')).filter(|l| l.1 == key).find_map(|l| Sums::parse(l.0))
    }

    /// Saves the choice beside those for other keys. False: it could not be written, and the next start will not know it.
    #[must_use]
    pub fn save(dir: &Path, key: &str, s: Sums) -> bool {
        let old = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
        let others = |l: &&str| l.split_once(' ').is_some_and(|(v, k)| Sums::parse(v).is_some() && k != key);
        let mut lines: Vec<String> = old.lines().filter(others).map(str::to_string).collect();
        lines.drain(..lines.len().saturating_sub(KEPT - 1));
        lines.push(format!("{} {key}", s.name()));
        let tmp = dir.join(format!("{FILE}.{}", std::process::id()));
        let _ = std::fs::create_dir_all(dir);
        let r = std::fs::write(&tmp, lines.join("\n") + "\n").and_then(|()| std::fs::rename(&tmp, dir.join(FILE)));
        if r.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        r.is_ok()
    }

    impl Engine {
        /// Verify passes of [`ROWS`] rows with both settings, alternating; None: the model has no tensor they treat
        /// differently, or the engine was not built with the default. For a fresh engine (no conversation yet), which it leaves
        /// as it was.
        pub fn measure_sums(&mut self) -> Result<Option<Measured>> {
            let wide: Vec<QLin> = self
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Lin(w) => w.qkvz,
                    Mixer::Attn(w) => w.q,
                })
                .chain([self.lm_s1])
                .collect();
            if sums() != Sums::Mixed || wide.is_empty() || self.pos > 0 || self.mapped(self.slot) < ROWS[1] {
                return Ok(None);
            }
            let built = self.pipes.len();
            // the engine has the kernels of its own setting: those of the other one that it lacks, for the measurement only
            set_sums(Sums::Cores);
            let r = self.add_rows_kernels(&wide).and_then(|()| self.time_sums());
            set_sums(Sums::Mixed);
            self.forget_lists();
            self.pipes.truncate(built);
            self.pidx.retain(|_, i| *i < built);
            self.clear_spec();
            self.ngram.ctx.clear();
            r.map(Some)
        }

        fn add_rows_kernels(&mut self, wide: &[QLin]) -> Result<()> {
            let mut new: Vec<TArgs> = Vec::new();
            for t in wide.iter().flat_map(|l| ROWS.map(|r| t_c8mvn(l, r).0)) {
                if !self.pidx.contains_key(&pkey("dense_trellis_matvec_rows", &t)) && !new.contains(&t) {
                    new.push(t);
                }
            }
            let insts: Vec<Instance> = new.iter().map(|t| spec("dense_trellis_matvec_rows").instance(t, &[])).collect();
            for (t, p) in new.iter().zip(specs::build(&self.gpu, &insts)?) {
                self.pidx.insert(pkey("dense_trellis_matvec_rows", t), self.pipes.len());
                self.pipes.push(p);
            }
            Ok(())
        }

        fn time_sums(&mut self) -> Result<Measured> {
            let mut ms = [[[0.0; TIMES + 1]; 2]; 2];
            // (the first round brings the weights in and does not count)
            for i in 0..=TIMES {
                for (a, s) in [Sums::Cores, Sums::Mixed].into_iter().enumerate() {
                    set_sums(s);
                    self.forget_lists();
                    for (b, rows) in ROWS.into_iter().enumerate() {
                        ms[a][b][i] = self.time_pass(rows)?;
                    }
                }
            }
            let median = |x: &mut [f64; TIMES + 1]| {
                x[1..].sort_by(f64::total_cmp);
                x[1 + TIMES / 2]
            };
            let [cores, mixed] = ms.map(|mut a| [median(&mut a[0]), median(&mut a[1])]);
            Ok(Measured { cores, mixed })
        }

        /// GPU ms of a tree pass of `rows` rows in a line, which is not committed.
        fn time_pass(&mut self, rows: usize) -> Result<f64> {
            let ids: Vec<u32> = (0..rows as u32).map(|i| 1000 + 777 * i).collect();
            let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
            self.spec_verify_tree(&ids, &parents)?;
            let ms = self.tree_gpu_ms();
            self.clear_spec();
            Ok(ms)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn rule_and_saved_choice() {
            let of = |c: f64, m: f64| Measured { cores: [c, 2.0 * c], mixed: [m, 2.0 * m] }.choice();
            assert_eq!(of(34.0, 33.0), Sums::Mixed);
            assert_eq!(of(33.0, 33.5), Sums::Mixed, "within 3 %");
            assert_eq!(of(30.0, 33.0), Sums::Cores);
            assert_eq!(of(0.0, 33.0), Sums::Mixed, "no measurement");
            assert_eq!(of(f64::NAN, 33.0), Sums::Mixed);

            let d = std::env::temp_dir().join(format!("micrinf-sums-{}", std::process::id()));
            assert_eq!(load(&d, "a 1"), None, "no file");
            assert!(save(&d, "a 1", Sums::Cores));
            assert_eq!(load(&d, "a 1"), Some(Sums::Cores));
            assert_eq!(load(&d, "a 2"), None, "another machine or version");
            // one choice per key
            assert!(save(&d, "a 2", Sums::Mixed) && save(&d, "a 1", Sums::Mixed) && save(&d, "a 1", Sums::Cores));
            assert_eq!((load(&d, "a 1"), load(&d, "a 2")), (Some(Sums::Cores), Some(Sums::Mixed)));
            for s in ["", "a 1", "fast a 1\n", "cores\n", "\u{0}\u{1}"] {
                std::fs::write(d.join(FILE), s).unwrap();
                assert_eq!(load(&d, "a 1"), None, "{s:?}");
            }
            (0..40).for_each(|k| assert!(save(&d, &format!("k {k}"), Sums::Mixed)));
            assert_eq!((load(&d, "k 0"), load(&d, "k 39")), (None, Some(Sums::Mixed)));
            assert_eq!(std::fs::read_to_string(d.join(FILE)).unwrap().lines().count(), KEPT);
            assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "nothing but the file");
            let _ = std::fs::remove_dir_all(&d);
            // a place that cannot be written
            assert!(!save(Path::new("/dev/null/x"), "a 1", Sums::Cores));
            assert_eq!(load(Path::new("/dev/null/x"), "a 1"), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answer of [`matrix_units`] is that of the chip's name: "Apple M5" and later have the matrix units. (Needs a Metal
    /// device; not with MICRINF_MATRIX_UNITS set, which decides it.)
    #[test]
    fn matrix_units_follow_the_chip() {
        let Ok(gpu) = Gpu::new() else { return };
        let name = gpu.name();
        let generation: Option<u32> =
            name.strip_prefix("Apple M").and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok());
        eprintln!("{name}: Apple10 family {}, matrix units {}", gpu.supports_apple10(), matrix_units(&gpu));
        if std::env::var_os("MICRINF_MATRIX_UNITS").is_some() || generation.is_none() {
            return;
        }
        assert_eq!(matrix_units(&gpu), generation >= Some(5), "{name}");
    }
}
