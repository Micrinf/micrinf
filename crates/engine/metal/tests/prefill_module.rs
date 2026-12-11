//! The prefill module compiles every kernel for the model's shapes in one library (src/prefill/mod.rs `Prefill::new`),
//! for both KV cache formats.
//! Run:  cargo test --release --test prefill_module -- --nocapture
mod common;

use micrinf_engine_metal::{kv::KvCache, prefill::Prefill, store};

#[test]
fn prefill_library_builds() {
    let Some(gpu) = common::gpu() else { return };
    for kv in [KvCache::Int8, KvCache::F16] {
        let t = std::time::Instant::now();
        let p = Prefill::new(&gpu, 32768, 2048, kv, store::trellis_codecs()).unwrap();
        println!("prefill library (cap {}, kv {}): {:.2} s", p.cap, p.kv, t.elapsed().as_secs_f64());
    }
}
