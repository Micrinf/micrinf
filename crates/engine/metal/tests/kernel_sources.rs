//! The Metal source handed to the compiler for every kernel, one file per kernel instance (decode, MTP and prefill
//! specs), for `tools/test/check.sh --kernels-equal`: with `MICRINF_KERNEL_SOURCES=<dir>` the files are written there, so
//! two revisions can be compared (a change that only moves code leaves every file as it was). Needs no GPU and no
//! model. Run:  MICRINF_KERNEL_SOURCES=/tmp/k cargo test --release -p micrinf-engine-metal --test kernel_sources
use std::collections::BTreeMap;

use micrinf_engine_metal::qwen4::specs::{self, mtp as mtp_specs, prefill as K};
use micrinf_engine_metal::specs::mlx_kernel::{Dtype, TArg};

/// Template values: any will do, the text of a kernel does not depend on them except through its name.
fn targ(kind: specs::TKind) -> TArg {
    match kind {
        specs::TKind::Int => specs::i(64),
        specs::TKind::Bool => specs::b(true),
        specs::TKind::Type => specs::t(Dtype::F16),
    }
}

fn kernel_sources() -> BTreeMap<String, String> {
    let mut all = BTreeMap::new();
    let mut add = |group: &str, host: String, src: String| {
        assert!(!src.is_empty());
        assert!(all.insert(format!("{group}-{host}.metal"), src).is_none(), "{group}: two kernels named {host}");
    };
    for s in specs::SPECS {
        let targs: Vec<_> = s.tparams.iter().map(|&(n, k)| (n, targ(k))).collect();
        let inst = s.instance(&targs, &[]);
        add("decode", inst.host_name.clone(), specs::source(&[inst]));
    }
    for s in mtp_specs::SPECS {
        let targs: Vec<_> = s
            .tparams
            .iter()
            .map(|&(n, k)| {
                (
                    n,
                    match k {
                        mtp_specs::TKind::Int => mtp_specs::i(64),
                        mtp_specs::TKind::Bool => mtp_specs::b(true),
                        mtp_specs::TKind::Type => mtp_specs::t(Dtype::F16),
                    },
                )
            })
            .collect();
        let inst = s.instance(&targs);
        add("mtp", inst.host_name.clone(), mtp_specs::source(&[inst]));
    }
    let mut pf: Vec<&'static K::PfSpec> = vec![
        &*K::EXPERTS_GROUPED_INT8_PREFILL_NAX,
        &K::EXPERTS_ROWS_INT8_PREFILL,
        &K::DENSE_TRELLIS_DECODE_PREFILL,
        &K::DENSE_TRELLIS_ROTATE_PREFILL,
        &K::DENSE_TRELLIS_MATMUL_PREFILL_NAX,
        &K::DENSE_MATMUL_STAGED_PREFILL_NAX,
        &K::DELTANET_PREP_PREFILL,
        &K::DELTANET_CHUNK_PREFILL_NAX,
        &K::DELTANET_SCAN_PREP_PREFILL_NAX,
        &K::DELTANET_SCAN_PREFILL_NAX,
        &K::DELTANET_OUT_PREFILL,
        &K::ATTENTION_PREP_PREFILL,
        &K::ATTENTION_SPLIT_DIM_PREFILL_NAX,
        &K::ATTENTION_KV_COPY_PREFILL,
        &K::ATTENTION_TILE_PREFILL_NAX,
        &K::ATTENTION_KEY_COPY_PREFILL,
        &K::ATTENTION_INDEXER_SCORES_PREFILL_NAX,
        &K::ATTENTION_SELECT_LIMITS_PREFILL,
        &K::ATTENTION_BLOCK_GROUPS_PREFILL,
        &K::ATTENTION_QUERY_ROWS_PREFILL,
        &K::ATTENTION_BLOCKED_SPARSE_PREFILL_NAX,
        &K::ATTENTION_INDEXER_QUERY_PREFILL,
        &K::ATTENTION_INDEXER_GROUP_KEYS_PREFILL,
        &K::HYPER_ACT_PREFILL,
        &K::HYPER_MIX_PREFILL,
        &K::HYPER_PLE_GATE_PREFILL,
        &K::HYPER_PLE_CONV_PREFILL,
        &K::EXPERTS_ROUTER_PREFILL,
        &K::EXPERTS_TILES_PREFILL,
        &K::EXPERTS_HADAMARD_PREFILL,
        &K::EXPERTS_SWIGLU_HADAMARD_PREFILL,
        &K::EXPERTS_SWIGLU_PREFILL,
        &K::EXPERTS_COMBINE_PREFILL,
        &K::HYPER_INJECT_RMS_PREFILL,
        &K::EXPERTS_COMBINE_RMS_PREFILL,
        &K::HYPER_ROW_COPY_PREFILL,
        &K::DENSE_MATMUL_PREFILL_NAX,
        &K::DENSE_MATMUL_DOWN_PREFILL_NAX,
        &K::DENSE_MATMUL_MIX_PREFILL_NAX,
        &K::DENSE_MATMUL_THIN_PREFILL_NAX,
        &K::HYPER_RMS_PREFILL,
        &K::DENSE_FP16_MATVEC_PREFILL,
        &K::EXPERTS_GROUPED_PREFILL_NAX,
        &K::EXPERTS_UP_TILES_PREFILL,
        &K::EXPERTS_DOWN_TILES_PREFILL,
        &K::ATTENTION_INDEXER_SCORES_PER_QUERY_PREFILL_NAX,
        &K::ATTENTION_SELECT_PER_QUERY_PREFILL,
        &K::ATTENTION_PER_QUERY_GATHER_PREFILL,
        &K::VISION_EMBED_ADD,
        &K::VISION_LAYERNORM,
        &K::VISION_WIDEN,
        &K::VISION_QKV_ROPE,
        &K::VISION_ATTENTION_FLASH,
        &K::VISION_ATTENTION_FLASH_NAX,
        &K::VISION_ATTENTION_PAD80_NAX,
        &K::VISION_CAPTURE,
        &K::VISION_ROTATE_QUANT,
        &K::DENSE_MATMUL_INT8_PREFILL_NAX,
        &K::VISION_QK_QUANTIZE,
        &K::VISION_ATTENTION_Q8K_NAX,
        &K::VISION_ATTENTION_PV8_NAX,
        &K::VISION_VALUES_SCALE,
        &K::VISION_VALUES_QUANTIZE,
        &K::VISION_RESIDUAL_ADD,
        &K::VISION_BIAS_GELU,
        &K::VISION_BIAS_ADD,
        &micrinf_engine_metal::specs::ocr::OCR_RMS_NORM,
        &micrinf_engine_metal::specs::ocr::OCR_QKV_ROPE_CACHE,
        &micrinf_engine_metal::specs::ocr::OCR_ATTENTION_PREFILL,
        &micrinf_engine_metal::specs::ocr::OCR_ATTENTION_DECODE,
        &micrinf_engine_metal::specs::ocr::OCR_ATTENTION_MERGE,
        &micrinf_engine_metal::specs::ocr::OCR_MATMUL_ROWS_INT8,
        &micrinf_engine_metal::specs::ocr::OCR_DEQUANT_INT8,
        &micrinf_engine_metal::specs::ocr::OCR_MATMUL_INT8_PREFILL_NAX,
        &micrinf_engine_metal::specs::ocr::OCR_RESIDUAL_ADD,
        &micrinf_engine_metal::specs::ocr::OCR_SWIGLU,
        &micrinf_engine_metal::specs::ocr::OCR_HEAD_ARGMAX,
        &micrinf_engine_metal::specs::ocr::OCR_MATMUL_ROWS,
        &micrinf_engine_metal::specs::ocr::OCR_LM_ROTATE_QUANT,
        &micrinf_engine_metal::specs::ocr::OCR_LM_MATMUL_ROWS_Q8,
        &micrinf_engine_metal::specs::ocr::OCR_LM_MATMUL_Q8_PREFILL_NAX,
        &micrinf_engine_metal::specs::ocr::OCR_LM_COPY_ROWS,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_EMBED,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_LAYERNORM,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_QKV_ROPE,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_ATTENTION_WINDOW_NAX,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_RESIDUAL_ADD,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_BIAS_GELU,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_GELU,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_MERGE_NORM,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_RMS_NORM,
        &micrinf_engine_metal::specs::vision_muse::VISION_MUSE_DECODE,
    ];
    pf.extend(micrinf_engine_metal::specs::layout::all());
    for s in pf {
        let inst = s.instance(&vec![64; s.tparams.len()]);
        add("prefill", inst.host_name.clone(), K::source(&[inst]));
    }
    all
}

/// Every prefill spec is in the list above (a new `pub static ...: PfSpec` must be added to it).
fn count_pf_specs(dir: &std::path::Path) -> usize {
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            n += count_pf_specs(&p);
        } else if p.extension().is_some_and(|x| x == "rs") {
            n += std::fs::read_to_string(&p)
                .unwrap()
                .lines()
                .filter(|l| l.starts_with("pub static ") && l.contains("PfSpec"))
                .count();
        }
    }
    n
}

#[test]
fn kernel_sources_are_written() {
    let all = kernel_sources();
    let pf = all.keys().filter(|k| k.starts_with("prefill-")).count();
    let specs_in_source = count_pf_specs(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
    assert!(pf >= specs_in_source, "{pf} prefill kernels for {specs_in_source} prefill specs");
    println!(
        "{} kernel sources ({} decode, {} mtp, {pf} prefill)",
        all.len(),
        specs::SPECS.len(),
        mtp_specs::SPECS.len()
    );
    if let Some(dir) = std::env::var_os("MICRINF_KERNEL_SOURCES") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, src) in &all {
            std::fs::write(dir.join(name), src).unwrap();
        }
    }
}

/// Matrix-unit words: a kernel whose code (comments left out) has one of them needs the matrix units.
const NAX_MARKERS: &[&str] = &["matmul2d", "cooperative", "mpp::", "BaseNAX", "NAXFrag", "NAXTile", "tensor_inline"];
/// Helper functions of the shared texts that use the matrix units: a kernel that calls one needs them too.
const NAX_HELPERS: &[&str] =
    &["a1q8_partm", "mma", "mman", "pf_mm_t_nax_staged", "tile_matmad_nax", "xcan_row_sums", "xcan_seg", "xcan_segr"];

/// The sections of a kernel file: (name, body) for every `// ===== name` marker.
fn sections(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("// ===== ") {
            out.push((name.trim().to_string(), String::new()));
        } else if let Some((_, body)) = out.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

/// The code of a body: every line without its `//` comment.
fn code_of(body: &str) -> String {
    body.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n")
}

/// Whether `word` occurs in `code` as a whole identifier.
fn uses_word(code: &str, word: &str) -> bool {
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = code.as_bytes();
    code.match_indices(word)
        .any(|(i, _)| (i == 0 || !is_ident(b[i - 1])) && (i + word.len() >= b.len() || !is_ident(b[i + word.len()])))
}

/// Every section name is `operation_what[_step][_nax]`: it starts with the operation of its file (the file name without
/// `_prefill`), is unique, uses only [a-z0-9_], and ends in `_nax` exactly when its own code needs the matrix units.
/// Shared texts (`_lib`, `_header`) are not kernels and carry no `_nax`.
#[test]
fn kernel_names_follow_the_rule() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "metal"))
        .collect();
    files.sort();
    let mut seen = std::collections::BTreeSet::new();
    let mut problems = Vec::new();
    let mut checked = 0;
    for path in files {
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let op = stem.strip_suffix("_prefill").unwrap_or(&stem).to_string();
        let text = std::fs::read_to_string(&path).unwrap();
        for (name, body) in sections(&text) {
            checked += 1;
            if !name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') {
                problems.push(format!("{name}: only [a-z0-9_] allowed"));
            }
            if !name.starts_with(&format!("{op}_")) {
                problems.push(format!("{name}: does not start with the operation {op} of {stem}.metal"));
            }
            if !seen.insert(name.clone()) {
                problems.push(format!("{name}: not unique"));
            }
            if name.ends_with("_lib") || name.ends_with("_header") {
                continue;
            }
            let code = code_of(&body);
            let needs = NAX_MARKERS.iter().any(|m| code.contains(m)) || NAX_HELPERS.iter().any(|h| uses_word(&code, h));
            if name.ends_with("_nax") != needs {
                problems.push(format!(
                    "{name}: ends in _nax is {}, its code needs the matrix units is {needs}",
                    name.ends_with("_nax")
                ));
            }
        }
    }
    assert!(checked > 100, "only {checked} sections found");
    problems.extend(muse_name_problems(&dir, &mut seen));
    assert!(problems.is_empty(), "kernel names that break the rule:\n{}", problems.join("\n"));
}

/// Muse's files (`muse_*.metal`) are compiled whole, not cut into sections: the names its pipelines are made from (the
/// literal start of every `host_name("...` and every `kernel void name(` that is not a template) start with `muse_`, use only
/// [a-z0-9_], are unique, and end in `_nax` exactly when the file needs the matrix units (a file is compiled whole, so
/// one kernel that needs them makes the library of the others fail on a Mac without: the suffix is the file's).
fn muse_name_problems(dir: &std::path::Path, seen: &mut std::collections::BTreeSet<String>) -> Vec<String> {
    let mut problems = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("muse_"))
        .collect();
    files.sort();
    for path in files {
        let file = path.file_name().unwrap().to_str().unwrap().to_string();
        let text = std::fs::read_to_string(&path).unwrap();
        let code = code_of(&text);
        let needs = NAX_MARKERS.iter().any(|m| code.contains(m)) || NAX_HELPERS.iter().any(|h| uses_word(&code, h));
        let mut names = Vec::new();
        let mut previous = "";
        for line in text.lines() {
            if let Some(i) = line.find("host_name(\"") {
                let rest = &line[i + 11..];
                let full = rest[..rest.find('"').unwrap()].to_string();
                // (a macro adds the rest: `host_name("muse_x_" #N "_nax")` is as far as it is written, and its `_nax` is
                // looked for on the line)
                let (name, partial) = match line.contains('#') {
                    true => (if line.contains("\"_nax\")") { format!("{full}_nax") } else { full }, true),
                    false => (full, false),
                };
                names.push((name, partial));
            } else if let Some(rest) = line.strip_prefix("kernel void ") {
                if !previous.starts_with("template") {
                    names.push((rest[..rest.find('(').unwrap()].to_string(), false));
                }
            }
            previous = line;
        }
        assert!(!names.is_empty(), "{file}: no kernel names found");
        for (name, partial) in names {
            if !name.starts_with("muse_") {
                problems.push(format!("{name}: does not start with muse_ ({file})"));
            }
            if !name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') {
                problems.push(format!("{name}: only [a-z0-9_] allowed ({file})"));
            }
            // (a name that a macro completes, `host_name("muse_attention_few_" #N)`, is checked as far as it is written)
            if !partial && !seen.insert(name.clone()) {
                problems.push(format!("{name}: not unique ({file})"));
            }
            if name.ends_with("_nax") != needs {
                problems.push(format!(
                    "{name}: ends in _nax is {}, {file} needs the matrix units is {needs}",
                    name.ends_with("_nax")
                ));
            }
        }
    }
    problems
}
