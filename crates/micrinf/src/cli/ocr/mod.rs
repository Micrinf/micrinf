//! `micrinf ocr FILE`: reads a document page (layout model, then every region with the recognizer, Markdown or JSON out)
//! or, with `--task`, one crop (a block of text, a table or a formula). The models are `micrinf_engine::ocr`, the CPU
//! side of a page is the `micrinf-ocr` crate; here the image is decoded, the prompts tokenized and the answer printed.
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use micrinf_engine::device::gpu::Gpu;
use micrinf_engine::ocr::{Job, Recognizer, MAX_PROMPT};
use micrinf_engine_common::ocr::{image::prepare_image, image::LIMITS, prompt_text, Task};
use micrinf_server::vision::decode::decode_image;
use tokenizers::Tokenizer;

mod page;

#[derive(Args, Debug)]
pub struct OcrArgs {
    /// PNG, JPEG or PDF files (page mode: each file is one document, output in this order; a PDF is one document of
    /// its pages)
    #[arg(required_unless_present_any = ["recover", "convert"])]
    pub files: Vec<PathBuf>,
    /// Read the whole file as one crop of this kind: ocr (text), table, formula, chart, spotting or seal. Without it
    /// the file is a page: its regions are found and read in reading order.
    #[arg(long)]
    pub task: Option<String>,
    /// Page mode: the folder of PP-DocLayoutV4 (`model.safetensors`); default: $MICRINF_OCR_LAYOUT, else `layout/` of the
    /// OCR model folder in the models directory
    #[arg(long)]
    pub layout: Option<PathBuf>,
    /// PDF files: the pages to read, e.g. `3-7` or `3,5,9-12` (default: all); images are one page
    #[arg(long)]
    pub pages: Option<String>,
    /// PDF files: the resolution the pages are drawn at, in dpi (for tests and measurements)
    #[arg(long, hide = true, default_value_t = 200.0)]
    pub dpi: f64,
    /// PDF files: the resolution the layout model sees the pages at; the regions are read from the `--dpi` drawing
    #[arg(long, hide = true, default_value_t = micrinf_ocr::pdf::LAYOUT_DPI)]
    pub layout_dpi: f64,
    /// Page mode: the output, md (Markdown, default) or json
    #[arg(long, default_value = "md")]
    pub out: String,
    /// The folder of PaddleOCR-VL (`model.safetensors`, `tokenizer.json`); default: $MICRINF_OCR_MODEL, else `vl/` of
    /// the OCR model folder in the models directory (`micrinf download --repo Micrinf/PaddleOCR-VL-1.8-Mac`)
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// The longest answer of a region, in tokens (default: 1,024 for a crop, 4,096 for a page: its tables are long)
    #[arg(long, hide = true)]
    pub max_tokens: Option<usize>,
    /// Page mode: regions decoded together (default 16)
    #[arg(long, hide = true)]
    pub slots: Option<usize>,
    /// Page mode: memory for the regions' caches in MB, shared by the slots (default 600: about 8 tables of a page)
    #[arg(long, hide = true)]
    pub cache_mb: Option<usize>,
    /// Page mode: tables that the recognizer's pixel cap shrinks (to less than 0.8 of their size) are read in
    /// full-width strips cut at the table's rules and joined into one table: `auto` (default), `off` or `always`
    #[arg(long, hide = true, default_value = "auto")]
    pub strips: String,
    /// Longest draft per sequence and step of the self-lookup speculation (0 = plain decoding; default 3)
    #[arg(long, hide = true)]
    pub draft: Option<usize>,
    /// Folder for the converted FP16 weights (default: `.micrinf-fp16` in the model's folder, or when that cannot be
    /// written `$MICRINF_HOME/ocr/cache/<model>`); the first run writes them, later runs map them and open the models in
    /// a fraction of the time
    #[arg(long, hide = true)]
    pub weight_cache: Option<PathBuf>,
    /// The image tower and the language model in FP16 (slower: the reference the default is checked against). By
    /// default the tower's products and the language model's linears run as INT8 x INT8 on the matrix units (inputs
    /// rotated and quantized per row at run time, weights rotated and quantized per output channel at load)
    #[arg(long, hide = true)]
    pub fp16: bool,
    /// The language model's linears as 8-bit weights only (groups of 128, products in FP16) instead of INT8 x INT8; the
    /// tower stays INT8 x INT8
    #[arg(long, hide = true, conflicts_with = "fp16")]
    pub lm_int8: bool,
    /// Write the language model's input of every job (rows, embeddings, positions) to this folder, to test other weights
    #[arg(long, hide = true)]
    pub dump_prefill: Option<PathBuf>,
    /// With `--lm-int8`: the earlier products (an FP16 copy per prefill product, the ALU kernel for 5 to 16 rows), to compare
    #[arg(long, hide = true)]
    pub int8_legacy: bool,
    /// Do not keep or use converted weights
    #[arg(long, hide = true)]
    pub no_weight_cache: bool,
    /// Page mode: do not save the documents (by default each is written to `$MICRINF_HOME/ocr/docs/<id>/`, see
    /// docs/ocr-documents.md)
    #[arg(long)]
    pub no_save: bool,
    /// Page mode: save into DIR (the same layout: `docs/<id>/`, `index.json`) instead of `$MICRINF_HOME/ocr`
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Keep these Markdown files (.md, .markdown) as documents, as they are: no models are read, nothing is converted.
    /// One JSON line per file on stdout: `{file, status: saved|same|failed, id, error}`
    #[arg(long, conflicts_with_all = ["task", "pages"])]
    pub keep: bool,
    /// Write the recognizer of `--model` with converted (INT8) weights to this new folder: `model.safetensors` and
    /// `tokenizer.json`
    #[arg(long, hide = true, conflicts_with_all = ["fp16", "lm_int8"])]
    pub convert: Option<PathBuf>,
    /// Mark the documents of runs that were stopped (killed, out of memory) as failed, and nothing else
    #[arg(long, hide = true)]
    pub recover: bool,
    /// Print the sizes and times to stderr
    #[arg(long, hide = true)]
    pub stats: bool,
}

/// The token ids of the prompt of one image of `pads` rows.
pub fn prompt_ids(tok: &Tokenizer, task: Task, pads: usize) -> Result<Vec<u32>> {
    let enc = tok.encode(prompt_text(task, pads), false).map_err(|e| anyhow!("tokenizer: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// The language model's weights the options ask for.
pub fn lm_weights(a: &OcrArgs) -> micrinf_engine::ocr::LmWeights {
    use micrinf_engine::ocr::LmWeights;
    if a.fp16 {
        LmWeights::Fp16
    } else if a.lm_int8 {
        LmWeights::Int8
    } else {
        LmWeights::Int8x8
    }
}

pub fn run(a: OcrArgs) -> Result<()> {
    if a.keep {
        return keep(&a);
    }
    if a.recover {
        return micrinf_ocr::store::Store::open(&page::ocr_root(a.out_dir.as_deref()))?.recover().map(|_| ());
    }
    let model = a
        .model
        .clone()
        .or_else(|| std::env::var_os("MICRINF_OCR_MODEL").map(PathBuf::from))
        .or_else(|| micrinf_models::ocr::default_found().map(|f| f.vl))
        .ok_or_else(|| {
            anyhow!(
                "--model (or $MICRINF_OCR_MODEL): the folder of PaddleOCR-VL; or download the OCR models: \
                 micrinf download --repo {}",
                micrinf_models::ocr::REPO
            )
        })?;
    if let Some(out) = &a.convert {
        return convert(&model, out);
    }
    // (a converted model needs no cache)
    micrinf_engine::ocr::set_weight_cache(if a.no_weight_cache || micrinf_engine::ocr::is_converted(&model) {
        None
    } else {
        Some(a.weight_cache.clone().unwrap_or_else(|| default_weight_cache(&model)))
    });
    match &a.task {
        Some(name) => {
            let task =
                Task::from_name(name).ok_or_else(|| anyhow!("--task: ocr, table, formula, chart, spotting or seal"))?;
            run_crop(&a, &model, task)
        }
        None => page::run(&a, &model),
    }
}

/// `--convert`: the recognizer in `model` with its weights converted, as the folder `out`.
fn convert(model: &std::path::Path, out: &std::path::Path) -> Result<()> {
    use sha2::{Digest, Sha256};
    let file = model.join("model.safetensors");
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(&file).with_context(|| file.display().to_string())?, &mut hash)?;
    let hash: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    std::fs::create_dir(out).with_context(|| out.display().to_string())?;
    let work = out.join(".work");
    let gpu = Gpu::new().map_err(|e| anyhow!("{e}"))?;
    let about = [("source", "PaddlePaddle/PaddleOCR-VL-1.8"), ("source_sha256", hash.as_str())];
    let made = micrinf_engine::ocr::convert(&gpu, model, &out.join("model.safetensors"), &work, &about);
    let _ = std::fs::remove_dir_all(&work);
    made.map_err(|e| anyhow!("{e}"))?;
    std::fs::copy(model.join("tokenizer.json"), out.join("tokenizer.json"))?;
    Ok(())
}

/// The folder of the converted weights of the model in `model`: `.micrinf-fp16` inside it, which stays the place as long as
/// the folder can be written; else `$MICRINF_HOME/ocr/cache/<id of the model files>`.
fn default_weight_cache(model: &std::path::Path) -> PathBuf {
    let inside = model.join(".micrinf-fp16");
    if std::fs::create_dir_all(&inside).is_ok() {
        return inside;
    }
    use sha2::{Digest, Sha256};
    let meta = std::fs::metadata(model.join("model.safetensors")).ok();
    let key = format!(
        "{}:{}:{:?}",
        std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf()).display(),
        meta.as_ref().map_or(0, |m| m.len()),
        meta.and_then(|m| m.modified().ok())
    );
    let id: String = Sha256::digest(key.as_bytes()).iter().take(6).map(|b| format!("{b:02x}")).collect();
    page::ocr_root(None).join("cache").join(id)
}

fn run_crop(a: &OcrArgs, model: &std::path::Path, task: Task) -> Result<()> {
    let [file] = a.files.as_slice() else { bail!("--task reads one crop: give one file") };
    let bytes = std::fs::read(file).with_context(|| file.display().to_string())?;
    if micrinf_ocr::pdf::is_pdf(&bytes) {
        bail!("--task reads a picture of a crop, not a PDF: leave --task out to read the pages");
    }
    let img = decode_image(&bytes)?;
    let patches = prepare_image(&img.data, img.height, img.width, LIMITS).map_err(|e| anyhow!("{e}"))?;
    let tok = Tokenizer::from_file(model.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let prompt = prompt_ids(&tok, task, patches.grid.pads())?;
    let gpu = Gpu::new().map_err(|e| anyhow!("{e}"))?;
    let t = Instant::now();
    let mut rec = Recognizer::open_mode(
        &gpu,
        model,
        1,
        a.max_tokens.unwrap_or(1024),
        (MAX_PROMPT + a.max_tokens.unwrap_or(1024)).div_ceil(128),
        lm_weights(a),
        !a.fp16,
    )
    .map_err(|e| anyhow!("{e}"))?;
    rec.set_int8_legacy(a.int8_legacy);
    rec.set_prefill_dump(a.dump_prefill.clone());
    rec.set_draft(a.draft.unwrap_or(micrinf_engine::ocr::DRAFT));
    let open_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (answers, dec) = rec.recognize(&[Job { patches: &patches, prompt }]).map_err(|e| anyhow!("{e}"))?;
    let total = t.elapsed().as_secs_f64();
    let ans = answers.first().ok_or_else(|| anyhow!("no answer"))?;
    if ans.tokens.is_empty() && ans.cut {
        bail!("no answer");
    }
    let text = tok.decode(&ans.tokens, true).map_err(|e| anyhow!("tokenizer: {e}"))?;
    println!("{text}");
    if a.stats {
        let s = ans.stats;
        eprintln!(
            "image {}x{} -> {} patches, {} image tokens, prompt {} tokens; model open {open_s:.2} s; tower {:.0} ms, prefill {:.0} ms, \
             {} new tokens in {:.0} ms ({:.1} tok/s){}; total {total:.2} s (times are rough: the GPU may be shared)",
            img.width,
            img.height,
            patches.grid.patches(),
            s.image_tokens,
            s.prompt_tokens,
            s.tower_ms,
            s.prefill_ms,
            s.new_tokens,
            dec.ms,
            if dec.ms > 0.0 { s.new_tokens.saturating_sub(1) as f64 / (dec.ms / 1e3) } else { 0.0 },
            if ans.cut { ", cut at the token limit" } else { "" },
        );
    }
    Ok(())
}

/// `--keep`: each file is stored as a Markdown document (see `micrinf_ocr::store::markdown`).
fn keep(a: &OcrArgs) -> Result<()> {
    use micrinf_ocr::store::markdown::{is_markdown, Kept};
    use micrinf_ocr::store::Store;
    let store = Store::open(&page::ocr_root(a.out_dir.as_deref()))?;
    let mut failed = 0;
    for f in &a.files {
        let r = if is_markdown(f) {
            std::fs::read(f)
                .map_err(|e| anyhow!("cannot read {}: {e}", f.display()))
                .and_then(|b| store.keep_markdown(f, &b))
        } else {
            Err(anyhow!("{} is not a Markdown file (.md, .markdown)", f.display()))
        };
        let file = f.display().to_string();
        let line = match r {
            Ok(Kept::Saved(id)) => serde_json::json!({"file": file, "status": "saved", "id": id}),
            Ok(Kept::Same(id)) => serde_json::json!({"file": file, "status": "same", "id": id}),
            Err(e) => {
                failed += 1;
                serde_json::json!({"file": file, "status": "failed", "error": e.to_string()})
            }
        };
        println!("{line}");
    }
    if failed > 0 {
        bail!("{failed} of {} files could not be kept", a.files.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weight_cache_stays_in_a_writable_model_folder_and_falls_back_to_the_home() {
        let dir = std::env::temp_dir().join(format!("micrinf-ocr-cache-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(default_weight_cache(&dir), dir.join(".micrinf-fp16"));
        // a folder that cannot be written (it does not exist and cannot be made): under the OCR home, by an id
        let c = default_weight_cache(std::path::Path::new("/nonexistent-micrinf-model/vl"));
        assert!(c.starts_with(page::ocr_root(None).join("cache")), "{}", c.display());
        assert_eq!(c.file_name().unwrap().len(), 12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
