//! The model a command starts with, and the first run's choice when there is none (see `micrinf_models` for the
//! order: `--model`, `$MICRINF_MODEL`, the remembered default, an installed model). With no model at all, in a
//! terminal the published models are listed and one is downloaded once the user picks it (Enter: the suggested one);
//! anywhere else (scripts, CI, a pipe) nothing is downloaded and the error names `micrinf download --repo <repo>`.
use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;

use anyhow::{bail, Result};
use micrinf_models::{self as models, Model};
use micrinf_server::brand::CLI;
use micrinf_server::model::{self, ModelPaths};

/// The model to start: found, or chosen and downloaded now (a terminal only).
pub fn model(explicit: Option<&Path>) -> Result<ModelPaths> {
    if let Some(p) = model::find(explicit)? {
        return Ok(p);
    }
    if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
        bail!(model::no_model());
    }
    let rows = rows();
    let suggest = models::suggested(models::remembered().as_deref());
    let free = crate::download::free_bytes(&models::models_dir());
    let m = ask(&mut std::io::stdin().lock(), &mut std::io::stderr(), &rows, suggest, free)?;
    let dir = m.dir();
    eprintln!(
        "{CLI}: downloading the {} model into {} (Ctrl+C pauses; running {CLI} again and choosing it resumes)",
        m.label,
        dir.display()
    );
    crate::download::run(crate::download::DownloadArgs::new(m.repo))?;
    match models::remember(&dir) {
        Ok(()) => eprintln!(
            "{CLI}: the {} model is the default from now on (saved in {}; the app's Settings › Model changes it)",
            m.label,
            models::settings_path().display()
        ),
        Err(e) => eprintln!("{CLI}: could not save the choice in {}: {e}", models::settings_path().display()),
    }
    model::resolve(Some(&dir))
}

/// A row of the list: the model, whether it is downloaded, and how much of it is (a download to resume).
pub struct Row {
    pub model: &'static Model,
    pub complete: bool,
    pub partial: u64,
}

fn rows() -> Vec<Row> {
    models::by_bits()
        .into_iter()
        .map(|m| {
            let dir = m.dir();
            let complete = models::is_complete(&dir);
            Row { model: m, complete, partial: if complete { 0 } else { models::dir_bytes(&dir) } }
        })
        .collect()
}

/// The numbered models (the ones that can be downloaded), in the order of the list.
fn choices(rows: &[Row]) -> Vec<&'static Model> {
    rows.iter().filter(|r| r.model.available).map(|r| r.model).collect()
}

fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / 1e9)
}

/// The list and the question (`free`: bytes free where the models go).
pub fn menu(rows: &[Row], suggest: &Model, free: Option<u64>) -> String {
    let nums = choices(rows);
    let mut s = format!("{CLI}: no model is downloaded yet. Which one should {CLI} download?\n");
    s += &format!("(from Hugging Face into {}", models::models_dir().display());
    if let Some(f) = free {
        s += &format!(", {} free", gb(f));
    }
    s += ")\n\n      model    memory (64K)   on disk\n";
    for r in rows {
        let m = r.model;
        let num = match nums.iter().position(|n| n.repo == m.repo) {
            Some(i) => format!("{:>3}", i + 1),
            None => "  -".to_string(),
        };
        let mem = if m.memory_gb > 0.0 { format!("{} GB", models::gb(m.memory_gb)) } else { "-".into() };
        let mut tags = vec![m.note.0.to_string()];
        if m.is_default() {
            tags.push("recommended".into());
        }
        if !m.available {
            tags.push("coming soon, not downloadable yet".into());
        } else if r.complete {
            tags.push("downloaded".into());
        } else if r.partial > 100_000_000 {
            tags.push(format!("{} downloaded, resumes", gb(r.partial)));
        }
        s += &format!(
            "  {num}  {:<8} {mem:>12}  {:>8}   {}\n",
            m.label,
            format!("{} GB", m.disk_gb()),
            tags.join(" · ")
        );
    }
    let n = nums.iter().position(|m| m.repo == suggest.repo).map(|i| i + 1).unwrap_or(1);
    s += &format!("\nEnter downloads {n} ({}); or type another number (Ctrl+C quits): ", suggest.label);
    s
}

/// The answer: empty = `suggest`, else a number of the list.
pub fn pick(answer: &str, rows: &[Row], suggest: &'static Model) -> Result<&'static Model, String> {
    let nums = choices(rows);
    let a = answer.trim();
    if a.is_empty() {
        return Ok(suggest);
    }
    match a.parse::<usize>() {
        Ok(i) if (1..=nums.len()).contains(&i) => Ok(nums[i - 1]),
        _ => Err(format!("type a number from 1 to {}, or press Enter: ", nums.len())),
    }
}

/// Show the list on `out` and read the choice from `input` until it is valid.
pub fn ask(
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    rows: &[Row],
    suggest: &'static Model,
    free: Option<u64>,
) -> Result<&'static Model> {
    write!(out, "{}", menu(rows, suggest, free))?;
    out.flush()?;
    loop {
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            bail!("no model chosen (or download one with `{CLI} download --repo <repo>`)");
        }
        match pick(&line, rows, suggest) {
            Ok(m) => return Ok(m),
            Err(again) => {
                write!(out, "{again}")?;
                out.flush()?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Row> {
        models::by_bits().into_iter().map(|m| Row { model: m, complete: false, partial: 0 }).collect()
    }

    /// Enter takes the suggested model, a number another; models not offered yet have no number; a wrong answer
    /// asks again; the end of the input chooses nothing.
    #[test]
    fn first_run_choice() {
        let rows = rows();
        let nums = choices(&rows);
        assert!(nums.iter().all(|m| m.available) && nums.contains(&models::DEFAULT));
        let ask_with = |input: &str| {
            let mut out = vec![];
            let r = ask(&mut input.as_bytes(), &mut out, &rows, models::DEFAULT, Some(100_000_000_000));
            (r, String::from_utf8(out).unwrap())
        };
        let (m, text) = ask_with("\n");
        assert_eq!(m.unwrap(), models::DEFAULT);
        assert!(text.contains("recommended") && text.contains("100.0 GB free") && text.contains("Enter downloads"));
        assert_eq!(ask_with(&format!("{}\n", nums.len())).0.unwrap(), *nums.last().unwrap());
        let (m, text) = ask_with("0\nabc\n1\n");
        assert_eq!(m.unwrap(), nums[0]);
        assert_eq!(text.matches("type a number").count(), 2);
        assert!(ask_with("").0.is_err());
        #[cfg(target_os = "macos")]
        {
            // 0.3.0: only 3.8-bit is numbered; the other sizes are listed as coming soon (5 rows, 1 number)
            assert_eq!((rows.len(), nums.len()), (5, 1));
            assert_eq!(text.matches("coming soon").count(), 4);
            assert!(
                text.contains("  -  2.5-bit") && text.contains("  -  3-bit") && text.contains("  1  3.8-bit"),
                "{text}"
            );
            assert!(pick("2", &rows, models::DEFAULT).is_err());
        }
    }
}
