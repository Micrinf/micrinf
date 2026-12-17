//! Turns the Metal kernel sources into Rust string constants (`$OUT_DIR/kernels.rs`, module `kernels`).
//!
//! A kernel file holds sections: a line `// ===== kName` starts the body of constant `kName`, which runs (byte for
//! byte) up to the next marker or the end of the file; text before the first marker (license, description) is not
//! part of any body. The bodies are MLX-style kernel bodies that `src/specs/mlx_kernel.rs` wraps into full Metal
//! functions. Every section of every file in `kernels/` becomes `kernels::kName` (one flat module: where a kernel is
//! written does not matter for the Rust code; section names must be unique). A file without sections
//! (`kernels/engine.metal`) is one constant for the whole file, `kernels::kEngineHeader`.
use std::{collections::BTreeSet, env, fmt::Write as _, fs, path::Path, path::PathBuf};

const MARK: &str = "// ===== ";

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
fn sections(text: &str, out: &mut String) {
    let mut name: Option<String> = None;
    let mut body = String::new();
    let flush = |name: &Option<String>, body: &mut String, out: &mut String| {
        if let Some(n) = name {
            writeln!(out, "pub const {n}: &str = {};", raw(body)).unwrap();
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
    let mut out = String::new();
    let mut names = BTreeSet::new();
    for path in metal_files(&manifest.join("kernels")) {
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path).unwrap();
        let mut one = String::new();
        if text.lines().any(|l| l.starts_with(MARK)) {
            sections(&text, &mut one);
        } else {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let mut chars = stem.chars();
            let camel = chars.next().unwrap().to_uppercase().chain(chars).collect::<String>();
            writeln!(one, "pub const k{camel}Header: &str = {};", raw(&text)).unwrap();
        }
        for line in one.lines().filter(|l| l.starts_with("pub const ")) {
            let name = line.split([' ', ':']).nth(2).unwrap().to_string();
            assert!(names.insert(name.clone()), "kernel section {name} is defined twice ({})", path.display());
        }
        out.push_str(&one);
    }
    fs::write(PathBuf::from(env::var("OUT_DIR").unwrap()).join("kernels.rs"), out).unwrap();
}
