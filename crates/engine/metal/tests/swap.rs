//! Swap of an idle sequence's KV to the SSD (engine/swap.rs): a conversation swapped out while another sequence uses
//! the pool, then swapped back in (into a different region), continues with exactly the greedy tokens of an
//! uninterrupted run; a copy of its prefix while it is swapped out comes from the file; a conversation persisted
//! (prefix cache across restarts) and loaded into another sequence continues exactly too. Loads the model, so it runs
//! only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test swap -- --nocapture
use micrinf_engine_metal::engine::{Engine, EngineOpts};

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// Greedy tokens after `first` and the logits of every step (compared bit for bit).
fn decode(e: &mut Engine, first: u32, n: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let (mut out, mut lg) = (vec![first], Vec::new());
    for _ in 0..n {
        out.push(e.step(*out.last().unwrap()).unwrap().token);
        lg.push(e.logits().iter().map(|x| x.to_bits()).collect());
    }
    out.remove(0);
    (out, lg)
}

#[test]
fn swapped_out_sequence_continues_exactly() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 2;
    let mut e = Engine::new(&o).unwrap();
    let a = prompt(3000, 1);
    let b = prompt(9000, 2);
    // reference: sequence 0 alone, 24 tokens
    e.select(0).unwrap();
    assert!(e.reserve(a.len() + 64).unwrap());
    let first = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    let want = decode(&mut e, first, 24);
    e.release();
    // the same with a swap after 8 tokens while sequence 1 takes the pool
    assert!(e.reserve(a.len() + 64).unwrap());
    let first2 = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    assert_eq!(first2, first);
    let mut got = decode(&mut e, first2, 8);
    let base_before = e.region().base;
    let t = std::time::Instant::now();
    assert!(e.swap_out().unwrap(), "swap out refused");
    eprintln!(
        "swap out of {} tokens: {:.1} ms ({:.1} MB)",
        a.len() + 8,
        t.elapsed().as_secs_f64() * 1e3,
        e.swapped_bytes() as f64 / 1e6
    );
    assert!(e.swapped(0) && e.region().len == 0);
    e.select(1).unwrap();
    assert!(e.reserve(b.len() + 64).unwrap());
    let _ = e.prefill(&b, &mut |_, _| {}).unwrap();
    // copy a's prefix (from its swap file) into sequence 1's region, as the scheduler does for a shared prefix
    e.copy_prefix(0, 2000).unwrap();
    e.release();
    // sequence 1 takes the front of the pool, so sequence 0 comes back elsewhere
    assert!(e.reserve(4096).unwrap());
    e.select(0).unwrap();
    let t = std::time::Instant::now();
    assert!(e.reserve(a.len() + 64).unwrap(), "swap in refused");
    eprintln!("swap in: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert!(!e.swapped(0));
    eprintln!("region before {base_before}, after {}", e.region().base);
    let last = *got.0.last().unwrap();
    let more = decode(&mut e, last, 16);
    got.0.extend(more.0);
    got.1.extend(more.1);
    eprintln!("reference {:?}\nswapped   {:?}", want.0, got.0);
    assert_eq!(got.0, want.0, "greedy tokens after a swap out / in");
    assert!(got.1 == want.1, "logits after a swap out / in differ");

    // persistent prefix cache: the conversation saved after 8 tokens, loaded into the OTHER sequence, continues
    // exactly as well (its raw indexer key ring is another slot's)
    e.release();
    assert!(e.reserve(a.len() + 64).unwrap());
    let first3 = e.prefill(&a, &mut |_, _| {}).unwrap().step.token;
    let head = decode(&mut e, first3, 8);
    let dir = std::env::temp_dir().join(format!("micrinf-swap-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("conv");
    let t = std::time::Instant::now();
    let bytes = e.persist(&path).unwrap().unwrap();
    eprintln!("persist: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    e.release();
    e.select(1).unwrap();
    e.release();
    // a corrupt state file (truncated) is refused with an error, not a panic, and leaves the sequence usable
    let bad = dir.join("bad");
    std::fs::copy(path.with_extension("kv"), bad.with_extension("kv")).unwrap();
    let st = std::fs::read(path.with_extension("state")).unwrap();
    std::fs::write(bad.with_extension("state"), &st[..st.len() - 1000]).unwrap();
    assert!(e.load_persisted(&bad).is_err(), "a truncated state file was loaded");
    let t = std::time::Instant::now();
    let pos = e.load_persisted(&path).unwrap().expect("not loaded");
    eprintln!("load: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(pos, a.len() + 8);
    let tail = decode(&mut e, *head.0.last().unwrap(), 16);
    let _ = std::fs::remove_dir_all(&dir);
    let (mut t, mut l) = head;
    t.extend(tail.0);
    l.extend(tail.1);
    eprintln!("persisted {bytes} bytes; restored {t:?}");
    assert_eq!(t, want.0, "greedy tokens after persist / load");
    assert!(l == want.1, "logits after persist / load differ");
}
