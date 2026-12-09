//! Turns the Metal kernel sources into Rust string constants (`$OUT_DIR/kernels.rs`, `$OUT_DIR/own_kernels.rs`).
//!
//! A kernel file holds sections: a line `// ===== kName` starts the body of constant `kName`, which runs (byte for
//! byte) up to the next marker or the end of the file; text before the first marker (license, description) is not
//! part of any body. The bodies are MLX-style kernel bodies that `src/mlx_kernel.rs` wraps into full Metal functions.
//!
//! All kernel sources are in `kernels/`:
//! * the files listed in [`MODULES`] (the kernels ported from MLX custom kernels, and `nax`, the MLX steel NAX header)
//!   become one module each: `kernels::<file>::kName` (e.g. `kernels::trellis::kExpA`, `kernels::nax::kNaxHeader`);
//! * every other file contributes its sections to `kernels::own::kName` (the engine's own kernels);
//!   `kernels/engine_header.metal` is the whole-file constant `kernels::own::HEADER`.
use std::{env, fmt::Write as _, fs, path::Path, path::PathBuf};

const MARK: &str = "// ===== ";
/// Kernel files that become a module of their own (the rest form `kernels::own`).
const MODULES: [&str; 4] = ["deltanet", "lmhead", "nax", "trellis"];

fn metal_files(dir: &Path) -> Vec<PathBuf> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "metal"))
        .collect();
    files.sort();
    files
}

fn raw(text: &str) -> String {
    assert!(!text.contains("\"#####"), "a kernel body would end the Rust raw string");
    format!("r#####\"{text}\"#####")
}

/// `pub const kName: &str = ...;` for every section of `text`.
fn sections(text: &str, indent: &str, out: &mut String) {
    let mut name: Option<String> = None;
    let mut body = String::new();
    let flush = |name: &Option<String>, body: &mut String, out: &mut String| {
        if let Some(n) = name {
            writeln!(out, "{indent}pub const {n}: &str = {};", raw(body)).unwrap();
        }
        body.clear();
    };
    for line in text.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix(MARK) {
            flush(&name, &mut body, out);
            name = Some(rest.trim().to_string());
        } else if name.is_some() {
            body.push_str(line);
        }
    }
    flush(&name, &mut body, out);
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let (mut out, mut own) = (String::new(), String::new());
    for path in metal_files(&manifest.join("kernels")) {
        println!("cargo:rerun-if-changed={}", path.display());
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let text = fs::read_to_string(&path).unwrap();
        if MODULES.contains(&stem.as_str()) {
            writeln!(out, "/// Kernel bodies of kernels/{stem}.metal").unwrap();
            writeln!(out, "#[allow(non_upper_case_globals, dead_code)]\npub mod {stem} {{").unwrap();
            let before = out.len();
            sections(&text, "    ", &mut out);
            assert!(out.len() > before, "no kernel sections in {}", path.display());
            writeln!(out, "}}").unwrap();
        } else if stem == "engine_header" {
            writeln!(own, "pub const HEADER: &str = {};", raw(&text)).unwrap();
        } else {
            sections(&text, "", &mut own);
        }
    }
    let dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(dir.join("kernels.rs"), out).unwrap();
    fs::write(dir.join("own_kernels.rs"), own).unwrap();
}
