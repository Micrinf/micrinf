//! Test tool for the C8 n-gram table (fmt2 spec 8.2 Part C, `ngram-c8b/`):
//!
//!   ngram_c8_tier --dump <ngram-c8b dir> <out.f32> <id>...
//!     the engine's decode (float32, 128 values per id) of the given table rows, read at the spec's address
//!     (checks against fmt2_ref.ngram_row);
//!   ngram_c8_tier --missbench <ngram-fp8 dir> <ngram-c8b dir> <reads>
//!     the SSD miss cost per row: FP8 (one uncached 128-byte pread) vs C8 (one uncached 132-byte pread inside a 4 KB
//!     block), random rows, on 1 and 64 threads.
//!
//!   ngram_c8_tier --cpubench
//!     CPU cost of the row decodes (fp16 output, as the engine's lookups): one C8 n-gram row (128 trellis values +
//!     128-point FWHT), one FP8 n-gram row, one C8 embedding row (2048 values + 2048-point FWHT); per token (16
//!     n-gram rows + 1 embedding row) and per 2048-token chunk (1 thread; 8 threads as the n-gram planning).
//!
//!   cargo run --release -p micrinf-engine-metal --example ngram_c8_tier -- ...
use micrinf_engine_metal::engine::ngram::{open_nocache, RowFmt, C8_RECORD};
use std::os::unix::fs::FileExt;
use std::path::Path;

const SHARD_ROWS: u64 = 1_250_028;

/// signs of format.json (the `"signs": [..]` list)
fn signs(dir: &Path) -> [i8; 128] {
    let t = std::fs::read_to_string(dir.join("format.json")).unwrap();
    let a = t.find("\"signs\"").unwrap();
    let b = a + t[a..].find('[').unwrap();
    let e = b + t[b..].find(']').unwrap();
    let v: Vec<i8> = t[b + 1..e].split(',').map(|x| x.trim().parse().unwrap()).collect();
    v.try_into().unwrap()
}

fn shard_files(dir: &Path) -> Vec<(std::fs::File, u64)> {
    (0..)
        .map(|i| dir.join(format!("ngram-c8b-{i:03}.bin")))
        .take_while(|p| p.exists())
        .map(|p| {
            let rows = (std::fs::metadata(&p).unwrap().len() - 4096) / 4096 * 31;
            (open_nocache(&p).unwrap(), rows.min(SHARD_ROWS))
        })
        .collect()
}

fn offset(r: u64) -> u64 {
    4096 + (r / 31) * 4096 + (r % 31) * 132
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// microseconds per row of `reads` random reads (`pick`) on `threads` threads (wall time / reads)
fn bench(reads: usize, threads: usize, pick: &(dyn Fn(&mut Rng, &mut [u8]) + Sync)) -> f64 {
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for k in 0..threads {
            s.spawn(move || {
                let mut r = Rng(0x9E37_79B9 + k as u64 * 7919);
                let mut b = vec![0u8; 256];
                for _ in 0..reads / threads {
                    pick(&mut r, &mut b);
                }
            });
        }
    });
    t.elapsed().as_secs_f64() * 1e6 / reads as f64
}

fn cpubench() {
    use micrinf_engine_metal::c8::{embed_row, Layout, TTensor, Tag};
    let mut r = Rng(77);
    let signs: [i8; 128] = std::array::from_fn(|_| if r.next().is_multiple_of(2) { 1 } else { -1 });
    let c8 = RowFmt::c8(&signs);
    let fp8 = RowFmt::fp8(0.01);
    const N: usize = 4096;
    let recs: Vec<u8> = (0..N * C8_RECORD)
        .map(|i| {
            if i % C8_RECORD == 129 {
                0x1c
            } else if i % C8_RECORD >= 130 {
                0
            } else {
                r.next() as u8
            }
        })
        .collect();
    let et =
        TTensor { base: "e".into(), tag: Tag::C8, rows: 1, cols: 2048, layout: Layout::Rows1, codec: Tag::C8.codec() };
    let ew: Vec<Vec<u32>> = (0..64).map(|_| (0..512).map(|_| r.next() as u32).collect()).collect();
    let es: Vec<i8> = (0..2048).map(|_| if r.next().is_multiple_of(2) { 1 } else { -1 }).collect();
    let mut out = vec![0u16; 2048];
    let time = |n: usize, f: &mut dyn FnMut(usize)| {
        for i in 0..n / 8 {
            f(i);
        }
        let t = std::time::Instant::now();
        for i in 0..n {
            f(i);
        }
        t.elapsed().as_secs_f64() * 1e9 / n as f64
    };
    let ng = time(400_000, &mut |i| c8.decode(&recs[(i % N) * C8_RECORD..][..C8_RECORD], &mut out[..128]));
    let f8 = time(400_000, &mut |i| fp8.decode(&recs[(i % N) * C8_RECORD..][..128], &mut out[..128]));
    let em = time(20_000, &mut |i| embed_row(&et.row_values(&ew[i % 64], 0), 1e-3, &es, &mut out));
    std::hint::black_box(&out);
    println!("CPU | n-gram row C8 {ng:.0} ns | FP8 {f8:.0} ns | embed row C8 (2048) {em:.0} ns |");
    let tok = (16.0 * ng + em) / 1e3;
    let tok8 = 16.0 * f8 / 1e3;
    println!("CPU | per token: C8 16 rows + embed {tok:.2} us (FP8 n-gram rows {tok8:.2} us + the embed) |");
    // a 2048-token chunk: 32768 n-gram rows (8 planning threads, as NGram::lookup) + 2048 embedding rows
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for k in 0..8 {
            let (c8, recs) = (&c8, &recs);
            s.spawn(move || {
                let mut o = vec![0u16; 128];
                for i in 0..32768 / 8 {
                    c8.decode(&recs[((k * 4096 + i) % N) * C8_RECORD..][..C8_RECORD], &mut o);
                }
                std::hint::black_box(&o);
            });
        }
    });
    let wall = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "CPU | 2048-token chunk: C8 n-gram {:.1} ms CPU ({wall:.1} ms wall on 8 threads), FP8 {:.1} ms CPU, embed rows {:.1} ms CPU |",
        32768.0 * ng / 1e6,
        32768.0 * f8 / 1e6,
        2048.0 * em / 1e6
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("--cpubench") => cpubench(),
        Some("--dump") => {
            let dir = Path::new(&a[1]);
            let fmt = RowFmt::c8(&signs(dir));
            let files = shard_files(dir);
            let mut out = Vec::new();
            for id in &a[3..] {
                let id: u64 = id.parse().unwrap();
                let (f, _) = &files[(id / SHARD_ROWS) as usize];
                let mut rec = vec![0u8; C8_RECORD];
                f.read_exact_at(&mut rec, offset(id % SHARD_ROWS)).unwrap();
                let mut v = vec![0f32; 128];
                fmt.decode(&rec, &mut v);
                out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            }
            std::fs::write(&a[2], out).unwrap();
        }
        Some("--missbench") => {
            let mut f8 = Vec::new();
            for e in std::fs::read_dir(&a[1]).unwrap() {
                let p = e.unwrap().path();
                let len = std::fs::metadata(&p).unwrap().len();
                if len > 1 << 20 {
                    f8.push((open_nocache(&p).unwrap(), len / 128 - 1));
                }
            }
            let c8 = shard_files(Path::new(&a[2]));
            let reads: usize = a[3].parse().unwrap();
            for threads in [1usize, 64] {
                let n = if threads == 1 { reads / 8 } else { reads };
                let fp = bench(n, threads, &|r, b| {
                    let (f, rows) = &f8[(r.next() % f8.len() as u64) as usize];
                    f.read_exact_at(&mut b[..128], (r.next() % rows) * 128).unwrap();
                });
                let c = bench(n, threads, &|r, b| {
                    let (f, rows) = &c8[(r.next() % c8.len() as u64) as usize];
                    f.read_exact_at(&mut b[..C8_RECORD], offset(r.next() % rows)).unwrap();
                });
                println!(
                    "MISS | {threads} threads, {n} reads | FP8 128 B {fp:.1} us/row | C8 132 B record {c:.1} us/row |"
                );
            }
        }
        _ => eprintln!(
            "usage: ngram_c8_tier --dump <ngram-c8b dir> <out.f32> <id>... | --missbench <fp8 dir> <c8b dir> <reads>"
        ),
    }
}
