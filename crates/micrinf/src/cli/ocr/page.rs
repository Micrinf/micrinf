//! Page mode of `micrinf ocr`: the layout model finds the regions, `micrinf-ocr` plans the crops and prompts, the
//! recognizer reads all of them (batched) and the texts become Markdown or JSON in reading order. The pages of images
//! and PDFs are read in chunks: a chunk is drawn or decoded, run through the layout model, read in one batch and saved
//! before the next, so a PDF of hundreds of pages never holds more than a chunk of pages.
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use micrinf_engine::device::gpu::Gpu;
use micrinf_engine::ocr::layout::{Layout, QUERIES};
use micrinf_engine::ocr::{Job, Recognizer, DRAFT};
use micrinf_engine_common::ocr::image::{prepare_image, LIMITS};
use micrinf_ocr::document::{assemble, DocumentConfig};
use micrinf_ocr::image::{decode_image, Rgb};
use micrinf_ocr::layout::LayoutOutputs;
use micrinf_ocr::page::{plan_page_from, PageConfig};
use micrinf_ocr::pdf::{is_pdf, parse_pages, Pdf};
use micrinf_ocr::store::{DocWriter, Options, Source, Store, PAGE_SEPARATOR};
use micrinf_ocr::strips::StripMode;
use serde_json::json;
use tokenizers::Tokenizer;

use super::{prompt_ids, OcrArgs};

/// Regions decoded together by default.
const SLOTS: usize = 16;
/// Bytes of one cache page of 128 positions in all layers: 18 layers, keys and values, 2 heads of 128 values, fp16.
const PAGE_BYTES: usize = 18 * 2 * 2 * 128 * 128 * 2;
/// The default cache memory in MB.
const CACHE_MB: usize = 600;
/// The longest answer of a region: a table of a full page is a few thousand tokens.
const MAX_NEW: usize = 4096;
/// Pages drawn, planned and read together: enough regions to fill the slots, few enough to bound the memory.
const CHUNK: usize = 8;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The OCR home: `--out-dir`, else `$MICRINF_HOME/ocr` (default `~/.micrinf/ocr`).
pub fn ocr_root(out_dir: Option<&Path>) -> PathBuf {
    out_dir.map(Path::to_path_buf).unwrap_or_else(|| micrinf_models::home().join("ocr"))
}

/// What a document is made of.
enum Pages {
    /// One image, decoded.
    Image(Option<Rgb>),
    /// The selected pages (1-based) of a PDF.
    Pdf(Pdf, Vec<usize>),
}

/// An input file being read: its pages, what is saved and printed of it so far.
struct Doc {
    src: Source,
    pages: Pages,
    writer: Option<DocWriter>,
    markdown: Vec<String>,
    json: Vec<serde_json::Value>,
    done: usize,
}

impl Doc {
    fn total(&self) -> usize {
        self.src.pages
    }
    fn is_pdf(&self) -> bool {
        matches!(self.pages, Pages::Pdf(..))
    }
    /// Page `i` (0-based) of a PDF drawn for the layout model at `layout_dpi`, when that is less than the `dpi` the
    /// page is read at; `None` for images and when the reading drawing is the one the layout model sees.
    fn layout_page(&self, i: usize, dpi: f64, layout_dpi: f64) -> Result<Option<Rgb>> {
        match &self.pages {
            Pages::Pdf(pdf, list) if layout_dpi < dpi => pdf
                .render(list[i], layout_dpi)
                .map(Some)
                .map_err(|e| e.context(format!("{}: page {}", self.src.name, list[i]))),
            _ => Ok(None),
        }
    }
    /// Page `i` (0-based) of the document as pixels.
    fn page(&mut self, i: usize, dpi: f64) -> Result<Rgb> {
        match &mut self.pages {
            Pages::Image(img) => img.take().ok_or_else(|| anyhow!("image read twice")),
            Pages::Pdf(pdf, list) => {
                let at = |e: anyhow::Error| e.context(format!("{}: page {}", self.src.name, list[i]));
                let real = pdf.effective_dpi(list[i], dpi).map_err(at)?;
                if real < dpi {
                    eprintln!(
                        "note: {} page {} is too large for {dpi:.0} dpi: drawn at {real:.0} dpi",
                        self.src.name, list[i]
                    );
                }
                pdf.render(list[i], dpi).map_err(at)
            }
        }
    }
}

/// Milliseconds per stage, summed over the chunks.
#[derive(Default, Clone, Copy)]
struct Times {
    open: f64,
    decode: f64,
    render: f64,
    layout: f64,
    layout_gpu: f64,
    plan: f64,
    read: f64,
    assembly: f64,
}

/// What `--stats` adds up over the chunks.
#[derive(Default)]
struct Totals {
    tower: f64,
    prefill: f64,
    image_tokens: usize,
    new_tokens: usize,
    prompt_tokens: usize,
    cut: usize,
    jobs: usize,
    regions: usize,
    pictures: usize,
    strip_jobs: usize,
    pages: usize,
    classes: std::collections::BTreeMap<&'static str, usize>,
    dec_ms: f64,
    steps: usize,
    accepted: usize,
    drafted: usize,
    waits: usize,
    restarts: usize,
    pool_cuts: usize,
}

/// The places of the ids that came before, each with the place of the first one.
fn copies_of_earlier(ids: &[String]) -> Vec<(usize, usize)> {
    (0..ids.len()).filter_map(|i| ids[..i].iter().position(|x| *x == ids[i]).map(|first| (i, first))).collect()
}

pub fn run(a: &OcrArgs, model: &Path) -> Result<()> {
    if a.out != "md" && a.out != "json" {
        bail!("--out: md or json");
    }
    if StripMode::from_name(&a.strips).is_none() {
        bail!("--strips: auto, off or always");
    }
    if !(a.dpi > 0.0 && a.dpi <= micrinf_ocr::pdf::MAX_DPI) {
        bail!("--dpi: between 1 and {}", micrinf_ocr::pdf::MAX_DPI);
    }
    if !(a.layout_dpi > 0.0 && a.layout_dpi <= micrinf_ocr::pdf::MAX_DPI) {
        bail!("--layout-dpi: between 1 and {}", micrinf_ocr::pdf::MAX_DPI);
    }
    let files = input_files(&a.files)?;
    let t = Instant::now();
    // every file enters the index first (`running`), so that a file that cannot be read becomes a failed entry
    let mut pending = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).with_context(|| f.display().to_string())?;
        let opened = if is_pdf(&bytes) {
            Some(
                Pdf::open(&bytes)
                    .and_then(|pdf| parse_pages(a.pages.as_deref(), pdf.pages()).map(|list| (pdf, list)))
                    .with_context(|| f.display().to_string()),
            )
        } else {
            None
        };
        let count = match &opened {
            Some(Ok((_, list))) => list.len(),
            Some(Err(_)) => 0,
            None => 1,
        };
        pending.push((f.clone(), Source::new(f, &bytes, count), bytes, opened));
    }
    let opts = Options { lm_int8: !a.fp16, chart: false, seal: false };
    let store = if a.no_save { None } else { Some(Store::open(&ocr_root(a.out_dir.as_deref()))?) };
    if let Some(store) = &store {
        // (a document's folder is named after its content: two files of the same content are one document)
        let copies = copies_of_earlier(&pending.iter().map(|p| p.1.id()).collect::<Vec<_>>());
        for &(i, first) in copies.iter().rev() {
            let (copy, ..) = pending.remove(i);
            eprintln!("{}: the same content as {}, read once", copy.display(), pending[first].0.display());
        }
        for (_, src, _, _) in &pending {
            store.begin(src, opts)?;
        }
    }
    let ids: Vec<String> = pending.iter().map(|p| p.1.id()).collect();
    let result = (|| {
        let mut docs = Vec::new();
        // a file that cannot be opened fails alone (its own entry says why); the others are still read
        let mut unreadable: Vec<String> = Vec::new();
        for (f, src, bytes, opened) in pending {
            let pages = match opened {
                Some(Ok((pdf, list))) => Ok(Pages::Pdf(pdf, list)),
                Some(Err(e)) => Err(e),
                None => {
                    decode_image(&bytes).map(|img| Pages::Image(Some(img))).with_context(|| f.display().to_string())
                }
            };
            let pages = match pages {
                Ok(p) => p,
                Err(e) => {
                    let why = format!("{e:#}");
                    if let Some(store) = &store {
                        store.fail(&src.id(), &why)?;
                    }
                    unreadable.push(why);
                    continue;
                }
            };
            let writer = store.as_ref().map(|s| s.writer(&src)).transpose()?;
            docs.push(Doc { src, pages, writer, markdown: Vec::new(), json: Vec::new(), done: 0 });
        }
        if !docs.is_empty() {
            read_documents(a, model, docs, store.as_ref(), opts, ms(t))?;
        }
        match unreadable.as_slice() {
            [] => Ok(()),
            [one] => bail!("{one}"),
            many => bail!("{} files could not be read:\n  {}", many.len(), many.join("\n  ")),
        }
    })();
    if let (Err(e), Some(store)) = (&result, &store) {
        for id in &ids {
            let _ = store.fail(id, &format!("{e:#}"));
        }
    }
    result
}

fn read_documents(
    a: &OcrArgs,
    model: &Path,
    mut docs: Vec<Doc>,
    store: Option<&Store>,
    opts: Options,
    t_files: f64,
) -> Result<()> {
    let layout_dir = a
        .layout
        .clone()
        .or_else(|| std::env::var_os("MICRINF_OCR_LAYOUT").map(PathBuf::from))
        .or_else(|| micrinf_models::ocr::default_found().map(|f| f.layout))
        .ok_or_else(|| {
            anyhow!(
                "--layout (or $MICRINF_OCR_LAYOUT): the folder of PP-DocLayoutV4; or download the OCR models: \
                 micrinf download --repo {}",
                micrinf_models::ocr::REPO
            )
        })?;
    let t_all = Instant::now();
    let mut times = Times { decode: t_files, ..Times::default() };
    let gpu = Gpu::new().map_err(|e| anyhow!("{e}"))?;

    let t = Instant::now();
    let layout = Layout::load(&gpu, &layout_dir).map_err(|e| anyhow!("{e}"))?;
    let mut rec = Recognizer::open_mode(
        &gpu,
        model,
        a.slots.unwrap_or(SLOTS),
        a.max_tokens.unwrap_or(MAX_NEW),
        a.cache_mb.unwrap_or(CACHE_MB) * 1_000_000 / PAGE_BYTES,
        super::lm_weights(a),
        !a.fp16,
    )
    .map_err(|e| anyhow!("{e}"))?;
    rec.set_int8_legacy(a.int8_legacy);
    rec.set_prefill_dump(a.dump_prefill.clone());
    rec.set_draft(a.draft.unwrap_or(DRAFT));
    let tok = Tokenizer::from_file(model.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    times.open = ms(t);

    // (`MICRINF_OCR_INSIDE=0` keeps the text boxes inside pictures: for comparing with the upstream pipeline)
    let page_cfg = PageConfig {
        strips: StripMode::from_name(&a.strips).unwrap_or(StripMode::Auto),
        drop_inside_pictures: std::env::var("MICRINF_OCR_INSIDE").as_deref() != Ok("0"),
        ..PageConfig::default()
    };
    // every page of every document in order, as (document, page of the document)
    let units: Vec<(usize, usize)> =
        docs.iter().enumerate().flat_map(|(d, doc)| (0..doc.total()).map(move |p| (d, p))).collect();
    let mut totals = Totals::default();
    let mut json_out = Vec::new();
    let mut printed = false;
    let mut warned_cuts = false;
    for chunk in units.chunks(CHUNK) {
        // the pages of the chunk: drawn or decoded, then through the layout model
        let mut pages = Vec::new();
        let mut plans = Vec::new();
        let mut patches = Vec::new();
        let mut prompts = Vec::new();
        for &(d, p) in chunk {
            let t = Instant::now();
            let was_pdf = docs[d].is_pdf();
            let page = docs[d].page(p, a.dpi)?;
            if was_pdf {
                times.render += ms(t);
            }
            let t = Instant::now();
            let small = docs[d].layout_page(p, a.dpi, a.layout_dpi)?;
            let seen = small.as_ref().unwrap_or(&page);
            let raw = layout.run(&seen.data, seen.height, seen.width).map_err(|e| anyhow!("{e}"))?;
            times.layout += ms(t);
            times.layout_gpu += raw.seconds * 1e3;
            let t = Instant::now();
            let outputs = LayoutOutputs {
                num_queries: QUERIES,
                logits: &raw.logits,
                boxes: &raw.quads,
                relative_order: &raw.relative,
                successor_order: &raw.successor,
                warp_params: Some(raw.warp),
            };
            let mut plan = plan_page_from(&page, &outputs, &page_cfg, (seen.width, seen.height))?;
            plan.prefix_pictures(p + 1);
            for j in &plan.jobs {
                let pr =
                    prepare_image(&j.image.data, j.image.height, j.image.width, LIMITS).map_err(|e| anyhow!("{e}"))?;
                prompts.push(prompt_ids(&tok, j.task, pr.grid.pads())?);
                patches.push(pr);
            }
            pages.push(page);
            plans.push(plan);
            times.plan += ms(t);
        }

        // one batch over all regions of the chunk
        let t = Instant::now();
        let jobs: Vec<Job> = patches.iter().zip(prompts).map(|(p, prompt)| Job { patches: p, prompt }).collect();
        let (answers, dec) = rec.recognize(&jobs).map_err(|e| anyhow!("{e}"))?;
        times.read += ms(t);
        totals.add_answers(&answers, &dec, &plans, jobs.len());
        if dec.pool_cuts > 0 && !warned_cuts {
            warned_cuts = true;
            eprintln!(
                "warning: {} answer(s) ended early: the cache memory (--cache-mb, now {} MB) is too small for them alone",
                dec.pool_cuts,
                a.cache_mb.unwrap_or(CACHE_MB)
            );
        }

        // the texts of every page become its document; the page goes into the folder of its document
        let t = Instant::now();
        let mut next = 0;
        for (i, &(d, _)) in chunk.iter().enumerate() {
            let plan = &plans[i];
            let mut texts: Vec<Option<String>> = Vec::with_capacity(plan.jobs.len());
            for ans in &answers[next..next + plan.jobs.len()] {
                texts.push(Some(tok.decode(&ans.tokens, true).map_err(|e| anyhow!("tokenizer: {e}"))?));
            }
            next += plan.jobs.len();
            let doc = assemble(plan, &texts, &DocumentConfig::default());
            totals.strip_jobs += doc.blocks.iter().map(|b| b.strips).sum::<usize>();
            let dd = &mut docs[d];
            if let Some(w) = &mut dd.writer {
                w.add_page(&pages[i], plan, &doc)?;
            }
            dd.markdown.push(doc.to_markdown());
            dd.json.push(doc.to_json());
            dd.done += 1;
        }
        times.assembly += ms(t);
        let t = Instant::now();
        drop(pages);
        if let Some(store) = store {
            for &d in chunk.iter().map(|(d, _)| d).collect::<std::collections::BTreeSet<_>>() {
                if docs[d].done < docs[d].total() {
                    store.progress(&docs[d].src.id(), docs[d].done)?;
                }
            }
        }
        times.assembly += ms(t);

        // documents whose last page is read: printed and saved
        for d in 0..docs.len() {
            if docs[d].done == docs[d].total() && !docs[d].markdown.is_empty() {
                let (md, js) = (std::mem::take(&mut docs[d].markdown), std::mem::take(&mut docs[d].json));
                if a.out == "json" {
                    json_out.push(if docs[d].is_pdf() { json!({ "pages": js }) } else { js[0].clone() });
                } else {
                    print!("{}{}", if printed { PAGE_SEPARATOR } else { "" }, md.join(PAGE_SEPARATOR));
                    printed = true;
                }
                if let (Some(store), Some(w)) = (store, docs[d].writer.take()) {
                    let models = json!({
                        "recognizer": { "name": "PaddleOCR-VL-1.8", "weights": if a.fp16 { "fp16" } else if a.lm_int8 { "tower products int8 x int8, language model linears int8 (products fp16)" } else { "tower and language model products int8 x int8" } },
                        "layout": { "name": "PP-DocLayoutV4", "weights": "fp16" },
                    });
                    let timings = json!({
                        "files_in_run": docs.len(), "strip_jobs": totals.strip_jobs, "open": times.open,
                        "decode_images": times.decode, "render_pdf": times.render, "pdf_dpi": a.dpi, "pdf_layout_dpi": a.layout_dpi,
                        "layout": times.layout, "plan_crops": times.plan, "read": times.read,
                        "assembly": times.assembly, "total_before_save": ms(t_all),
                    });
                    let dir =
                        store.finish_writer(&docs[d].src, opts, w, &models, env!("CARGO_PKG_VERSION"), &timings)?;
                    eprintln!("saved: {}", dir.display());
                }
            }
        }
    }
    if a.out == "json" {
        println!(
            "{}",
            serde_json::to_string_pretty(&if json_out.len() == 1 {
                json_out[0].clone()
            } else {
                serde_json::Value::Array(json_out)
            })?
        );
    } else {
        println!();
    }

    if a.stats {
        totals.print(&times, ms(t_all), gpu.allocated_bytes(), rec.peak_allocated_bytes());
    }
    Ok(())
}

impl Totals {
    fn add_answers(
        &mut self,
        answers: &[micrinf_engine::ocr::Answer],
        dec: &micrinf_engine::ocr::DecodeStats,
        plans: &[micrinf_ocr::page::PagePlan],
        jobs: usize,
    ) {
        for s in answers.iter().map(|x| x.stats) {
            self.tower += s.tower_ms;
            self.prefill += s.prefill_ms;
            self.image_tokens += s.image_tokens;
            self.new_tokens += s.new_tokens;
            self.prompt_tokens += s.prompt_tokens;
        }
        self.cut += answers.iter().filter(|x| x.cut).count();
        self.jobs += jobs;
        for r in plans.iter().flat_map(|p| &p.regions) {
            *self.classes.entry(r.label).or_default() += 1;
            self.regions += 1;
        }
        self.pictures += plans.iter().map(|p| p.pictures.len()).sum::<usize>();
        self.pages += plans.len();
        self.dec_ms += dec.ms;
        self.steps += dec.steps;
        self.accepted += dec.accepted;
        self.drafted += dec.drafted;
        self.waits += dec.waits;
        self.restarts += dec.restarts;
        self.pool_cuts += dec.pool_cuts;
    }

    fn print(&self, t: &Times, total_ms: f64, gpu_bytes: u64, peak_bytes: u64) {
        let classes: Vec<String> = self.classes.iter().map(|(k, v)| format!("{k} {v}")).collect();
        eprintln!(
            "{} page(s), {} regions ({}), {} read, {} pictures, {} strip jobs; image tokens {}, prompt tokens {}, new tokens {}{}\n\
             open {:.0} ms | decode images {:.0} | render pdf {:.0} | layout {:.0} (gpu {:.0}) | plan+crops {:.0} | read {:.0} \
             (tower {:.0}, prefill {:.0}, decode {:.0} in {} steps = {:.1} tok/s; draft {}/{} accepted = {:.2} tokens/step) | assembly {:.0} | total {:.0} ms\n\
             cache pool: {} steps with a sequence waiting for a page, {} jobs started over, {} answers ended early\n\
             GPU memory allocated {:.2} GB, peak {:.2} GB (times are rough: the GPU may be shared)",
            self.pages,
            self.regions,
            classes.join(", "),
            self.jobs,
            self.pictures,
            self.strip_jobs,
            self.image_tokens,
            self.prompt_tokens,
            self.new_tokens,
            if self.cut > 0 { format!(" ({} cut at the token limit)", self.cut) } else { String::new() },
            t.open,
            t.decode,
            t.render,
            t.layout,
            t.layout_gpu,
            t.plan,
            t.read,
            self.tower,
            self.prefill,
            self.dec_ms,
            self.steps,
            if self.dec_ms > 0.0 { self.new_tokens as f64 / (self.dec_ms / 1e3) } else { 0.0 },
            self.accepted,
            self.drafted,
            if self.steps > 0 { self.new_tokens as f64 / self.steps as f64 } else { 0.0 },
            t.assembly,
            total_ms,
            self.waits,
            self.restarts,
            self.pool_cuts,
            gpu_bytes as f64 / 1e9,
            peak_bytes as f64 / 1e9,
        );
    }
}

/// The files of the command line in order (folders are not accepted).
fn input_files(args: &[PathBuf]) -> Result<Vec<PathBuf>> {
    for p in args {
        if p.is_dir() {
            bail!("{}: a folder; give image or PDF files", p.display());
        }
    }
    Ok(args.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_the_same_content_points_to_the_first_one() {
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(copies_of_earlier(&ids(&["a", "b"])).is_empty());
        assert_eq!(copies_of_earlier(&ids(&["a", "b", "a", "b", "a"])), [(2, 0), (3, 1), (4, 0)]);
    }
}
