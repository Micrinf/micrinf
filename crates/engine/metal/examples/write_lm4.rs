//! Writes `lm_head-q4.bin` (the 4-bit copy of lm_head, see `micrinf_engine_metal::engine::lm4`) into a model directory,
//! built on the GPU from the model's INT8 lm_head, and checks it is bit-identical to the lm4 the engine loaded.
//!
//!   cargo run --release -p micrinf-engine-metal --example write_lm4 -- <model dir> [--force]
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
use micrinf_engine_metal::engine::{lm4, Engine, EngineOpts};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: write_lm4 <model dir> [--force]");
        std::process::exit(2);
    };
    let path = std::path::Path::new(dir).join(lm4::FILE);
    if path.exists() && !args.iter().any(|a| a == "--force") {
        eprintln!("{} exists (--force to replace it)", path.display());
        std::process::exit(1);
    }
    let mut o = EngineOpts::new(dir);
    o.capacity = 2048;
    o.prefill_rows = 0;
    let mut e = Engine::new(&o).expect("engine");
    let same = e.write_lm4_file(&path).expect("write");
    let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    println!("wrote {} ({len} bytes); GPU-built lm4 bit-identical to the loaded one: {same}", path.display());
    if !same {
        std::process::exit(1);
    }
}
