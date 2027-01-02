//! The products: which kernel runs a matrix at a row count (the policy measured on the RTX 3080 with the muse-cuda-3080
//! runner; every kernel gives a row the same bits, so the choice is speed only). Staged formats: 1..4 rows `dp4a`, 5..64
//! rows one warp per 32 weight rows (split-K across warps for the smaller matrices, where a wave would not fill the GPU),
//! 65..128 rows the prefill blocks. FM formats: the same shape of choices with their own measured tables.
use crate::muse::codes::Format;
use crate::muse::gpu::Gpu;
use crate::muse::params::DenseP;
use crate::muse::weights::Lin;
use crate::util::Result;

/// Segments of one activation piece (6656 columns).
const PIECE_SEGS: usize = 52;

/// One launch of a product: kernel, grid, block, dynamic shared memory, and the rows `t0 .. t0 + rows` it covers.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub name: String,
    pub grid: u32,
    pub block: u32,
    pub smem: u32,
    pub t0: usize,
    pub rows: usize,
}

/// The FM 1..4-row kernel of a shape: (warps, load the next segment ahead).
fn fm_rows_pick(f: Format, n: usize, m: usize) -> (usize, bool) {
    let (tf, gate, q, b) = (!f.t4(), n >= 16384, n <= 4096, f.words());
    match m {
        1 if tf => {
            if gate {
                (16, false)
            } else {
                (4, true)
            }
        }
        1 => {
            if gate && b <= 8 {
                (4, false)
            } else {
                (8, false)
            }
        }
        2 => {
            if gate {
                if tf {
                    (16, true)
                } else {
                    (8, true)
                }
            } else if q {
                if tf {
                    (4, true)
                } else {
                    (8, false)
                }
            } else {
                (4, true)
            }
        }
        _ => {
            if q {
                if tf {
                    (8, true)
                } else {
                    (8, false)
                }
            } else if !tf && b >= 10 {
                (4, false)
            } else {
                (4, true)
            }
        }
    }
}

/// FM: split-K also for n >= 16384 at 5..16 rows (measured faster for these formats at gate / up).
fn fm_split_big(f: Format, rows: usize) -> bool {
    match f {
        Format::FmT4(7) => true,
        Format::FmT4(10) | Format::FmN3f2 => false,
        _ => rows > 8,
    }
}

/// The launches of `lin` over `rows` rows of input (`f32`: the head's float output), on a GPU of `sms` multiprocessors.
pub fn plan(lin: &Lin, rows: usize, f32: bool, sms: usize) -> Vec<Launch> {
    let (f, n, k) = (lin.format, lin.n, lin.k);
    let tag = f.tag();
    let out = if f32 { "_f32" } else { "" };
    // one wave of the few-row kernels: 16-warp blocks fit 3 per SM, 8-warp split-K blocks 2 per SM
    let (wave16, wave8) = (3 * sms, 2 * sms);
    let groups = n / 32;
    let mut v = Vec::new();
    let mut t0 = 0;
    while t0 < rows {
        let r = rows - t0;
        let mut push = |name: String, grid: usize, block: usize, smem: usize, take: usize| {
            v.push(Launch { name, grid: grid as u32, block: block as u32, smem: smem as u32, t0, rows: take })
        };
        if r <= 4 {
            if f.fm() {
                let (w, ahead) = fm_rows_pick(f, n, r);
                let suf =
                    format!("{}{}", if ahead { "_ahead" } else { "" }, if r == 1 && f.t4() { "_direct" } else { "" });
                push(format!("muse_dense_fm_rows{r}_warps{w}{suf}_{tag}"), groups, w * 32, 0, r);
            } else {
                let w = if n >= 16384 {
                    4
                } else if groups > wave16 {
                    8
                } else {
                    16
                };
                push(format!("muse_dense_rows{r}_warps{w}_{tag}{out}"), groups, w * 32, 0, r);
            }
            break;
        }
        let fm = if f.fm() { "fm_" } else { "" };
        if r > 64 && n % 64 == 0 && n >= 4096 {
            let take = r.min(128);
            // one-piece matrices with many row groups (gate, up): the 32 KB kernel at 3 blocks per SM
            let three = if k / 128 <= PIECE_SEGS && n >= 13312 { "3" } else { "" };
            push(format!("muse_dense_{fm}blocks{three}_prefill_{tag}"), n / 64, 256, 0, take);
            t0 += take;
            continue;
        }
        if f.fm() {
            let take = r.min(64);
            let nt = match take {
                33.. => 8,
                17..=32 => 4,
                9..=16 => 2,
                _ => 1,
            };
            if n < 16384 || ((lin.split16 || fm_split_big(f, r)) && r <= 16) {
                // 4 warps when the grid exceeds one wave of 8-warp blocks
                let sw = if groups > wave8 && nt <= 2 { 4 } else { 8 };
                push(format!("muse_dense_fm_split_tiles{nt}_warps{sw}_{tag}"), groups, sw * 32, 0, take);
            } else {
                push(format!("muse_dense_fm_tiles{nt}_{tag}"), groups.div_ceil(4), 128, 0, take);
            }
            t0 += take;
            continue;
        }
        if n < 16384 && r > 16 {
            let take = r.min(64);
            let nt = if take > 32 { 8 } else { 4 };
            push(format!("muse_dense_split_tiles{nt}_{tag}"), groups, 256, 0, take);
            t0 += take;
            continue;
        }
        if n < 16384 || (lin.split16 && r <= 16) {
            let take = r.min(16);
            let sw = if groups > wave8 { 4 } else { 8 };
            let smem = sw * 4096 + sw * (if take > 8 { 16 } else { 8 }) * 32 * 4;
            let nt = if take > 8 { 2 } else { 1 };
            push(format!("muse_dense_split_tiles{nt}_warps{sw}_{tag}"), groups, sw * 32, smem, take);
            t0 += take;
            continue;
        }
        let (take, nt) = match r {
            33.. => (r.min(64), 8),
            17..=32 => (r, 4),
            9..=16 => (r, 2),
            _ => (r, 1),
        };
        push(format!("muse_dense_tiles{nt}_{tag}{out}"), groups.div_ceil(4), 128, 0, take);
        t0 += take;
    }
    v
}

/// out[rows][n] (bf16, or f32 for the head) = lin(xq), the rotated input rows `xq` [rows][k] with their steps
/// `steps` [piece][ld], on stream `s`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    gpu: &Gpu,
    lin: &Lin,
    out: u64,
    f32: bool,
    xq: u64,
    steps: u64,
    ld: usize,
    rows: usize,
    s: usize,
) -> Result<()> {
    let esize = if f32 { 4 } else { 2 };
    for l in plan(lin, rows, f32, gpu.sms()) {
        let p = DenseP {
            w: lin.w,
            scale: lin.scale,
            out: out + (l.t0 * lin.n * esize) as u64,
            xq: xq + (l.t0 * lin.k) as u64,
            steps: steps + (l.t0 * 4) as u64,
            n: lin.n as i32,
            k: lin.k as i32,
            ld: ld as i32,
            rows: l.rows as i32,
        };
        gpu.run(&l.name, [l.grid, 1, 1], l.block, l.smem, s, &p)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse::codes::TRELLIS_BITS;

    /// The product kernels muse.cu instantiates (a small expansion of its macros).
    fn built() -> std::collections::HashSet<String> {
        let src = crate::device::kernels::MUSE_SOURCES.iter().find(|s| s.0 == "muse/muse.cu").unwrap().1;
        let mut set = std::collections::HashSet::new();
        let staged = src.split("#define MUSE_STAGED(X)").nth(1).unwrap().split("\n\n").next().unwrap();
        for item in staged.split("X(").skip(1) {
            let tag = item.split(',').next().unwrap().trim();
            for m in 1..=4 {
                for w in [4, 8, 16] {
                    set.insert(format!("muse_dense_rows{m}_warps{w}_{tag}"));
                }
            }
            for nt in [1, 2, 4, 8] {
                set.insert(format!("muse_dense_tiles{nt}_{tag}"));
            }
            for (nt, sw) in [(1, 4), (2, 4), (1, 8), (2, 8)] {
                set.insert(format!("muse_dense_split_tiles{nt}_warps{sw}_{tag}"));
            }
            for nt in [4, 8] {
                set.insert(format!("muse_dense_split_tiles{nt}_{tag}"));
            }
            set.insert(format!("muse_dense_blocks_prefill_{tag}"));
            set.insert(format!("muse_dense_blocks3_prefill_{tag}"));
        }
        for line in src.lines().filter(|l| l.starts_with("KERNEL") && l.contains("_f32(")) {
            let name = line.split("(MuseDenseP").next().unwrap().rsplit(' ').next().unwrap();
            set.insert(name.to_string());
        }
        for (mac, inv) in [("MUSE_FM_T4", "MUSE_FM_T4("), ("MUSE_FM_TF", "MUSE_FM_TF(")] {
            let body = src.split(&format!("#define {mac}(")).nth(1).unwrap();
            let body = body.split("\n\n").next().unwrap().split(&format!("\n{inv}")).next().unwrap();
            let rows: Vec<(String, String, String)> = body
                .split("MUSE_FM_ROWS(F, NB, ")
                .skip(1)
                .map(|r| {
                    let a: Vec<&str> = r.split(')').next().unwrap().split(',').map(str::trim).collect();
                    (a[0].to_string(), a[1].to_string(), a.get(4).copied().unwrap_or("").to_string())
                })
                .collect();
            for line in src.lines().filter(|l| l.starts_with(inv)) {
                let tag = line[inv.len()..].split(',').next().unwrap().trim();
                for (m, w, suf) in &rows {
                    set.insert(format!("muse_dense_fm_rows{m}_warps{w}{suf}_{tag}"));
                }
                for nt in [1, 2, 4, 8] {
                    set.insert(format!("muse_dense_fm_tiles{nt}_{tag}"));
                    for sw in [4, 8] {
                        set.insert(format!("muse_dense_fm_split_tiles{nt}_warps{sw}_{tag}"));
                    }
                }
                set.insert(format!("muse_dense_fm_blocks_prefill_{tag}"));
                set.insert(format!("muse_dense_fm_blocks3_prefill_{tag}"));
            }
        }
        set
    }

    fn lin(format: Format, n: usize, k: usize, split16: bool) -> Lin {
        Lin { format, n, k, w: 0, scale: 0, signs: 0, split16 }
    }

    /// Every kernel the policy can pick is built, and the launches cover every row once.
    #[test]
    fn every_pick_is_built() {
        let built = built();
        let mut formats: Vec<Format> = TRELLIS_BITS.iter().map(|&b| Format::Trellis(b)).collect();
        formats.extend([Format::X1(9), Format::X1(11), Format::X1(14), Format::C8]);
        formats.extend([Format::FmN3f, Format::FmN3f2At35, Format::FmN3f2]);
        formats.extend((7..=11).map(Format::FmT4));
        // (n, k) of the target's and the draft's matrices
        let shapes = [
            (4096, 6656),
            (256, 6656),
            (6656, 4096),
            (19968, 6656),
            (6656, 19968),
            (1024, 6656),
            (6656, 33280),
            (1664, 6656),
        ];
        for &f in &formats {
            for &(n, k) in &shapes {
                for split16 in [false, true] {
                    for rows in 1..=128 {
                        for sms in [46, 68, 84, 170] {
                            let p = plan(&lin(f, n, k, split16), rows, false, sms);
                            let mut at = 0;
                            for l in &p {
                                assert!(
                                    built.contains(&l.name),
                                    "{} not built ({f:?}, {n} x {k}, {rows} rows)",
                                    l.name
                                );
                                assert_eq!(l.t0, at);
                                at += l.rows;
                            }
                            assert_eq!(at, rows, "{f:?} {n} x {k} at {rows} rows");
                        }
                    }
                }
            }
        }
        for rows in 1..=16 {
            for l in plan(&lin(Format::Trellis(640), 202048, 6656, false), rows, true, 68) {
                assert!(built.contains(&l.name), "{} not built (the head at {rows} rows)", l.name);
            }
        }
    }

    #[test]
    fn measured_choices() {
        let gate = lin(Format::FmT4(8), 19968, 6656, false);
        assert_eq!(plan(&gate, 1, false, 68)[0].name, "muse_dense_fm_rows1_warps4_direct_fm8");
        // (624 row groups: more than a wave of 8-warp blocks on 68 SMs)
        assert_eq!(plan(&gate, 12, false, 68)[0].name, "muse_dense_fm_split_tiles2_warps4_fm8");
        assert_eq!(plan(&gate, 6, false, 68)[0].name, "muse_dense_fm_tiles1_fm8");
        assert_eq!(plan(&gate, 128, false, 68)[0].name, "muse_dense_fm_blocks3_prefill_fm8");
        let down = lin(Format::Trellis(320), 6656, 19968, false);
        assert_eq!(plan(&down, 1, false, 68)[0].name, "muse_dense_rows1_warps8_tr320");
        let p = plan(&down, 200, false, 68);
        assert_eq!((p[0].name.as_str(), p[0].rows), ("muse_dense_blocks_prefill_tr320", 128));
        assert_eq!((p[1].name.as_str(), p[1].rows), ("muse_dense_blocks_prefill_tr320", 72));
        let p = plan(&down, 40, false, 68);
        assert_eq!((p[0].name.as_str(), p[0].rows), ("muse_dense_split_tiles8_tr320", 40));
    }
}
