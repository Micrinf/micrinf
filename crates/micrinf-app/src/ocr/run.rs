//! Starting a read: the one place that knows the command line of `micrinf ocr`.
//!
//! What the app relies on in the CLI:
//! - `micrinf ocr <file>…` reads each file as one document and saves it into `$MICRINF_HOME/ocr` (the document folder,
//!   version 1) by itself, writing every `index.json` entry first (status `running`), the progress per document, and
//!   `done` or `failed` per document;
//! - the Markdown on stdout is not needed (the app reads the folder), the reason of a failure is the last lines of stderr;
//! - the OCR models are `--model` and `--layout` (the app's OCR model folder, see [`super::models`]).
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::models::Models;

/// The pictures the CLI can read.
const EXTENSIONS: &[&str] = &["png", "jpg", "jpeg"];

pub fn is_image(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// A PDF file (all its pages are read; the CLI draws them with the system's PDF engine).
pub fn is_pdf(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
}

/// A Markdown file (`.md`, `.markdown`): it is kept as a document as it is, not converted ([`keep_command`]).
pub fn is_markdown(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["md", "markdown"].iter().any(|m| e.eq_ignore_ascii_case(m)))
}

/// What the app offers to read: a picture or a PDF.
pub fn is_readable(p: &Path) -> bool {
    is_image(p) || is_pdf(p)
}

/// `micrinf ocr --keep -- <file>…`: stores Markdown files as documents (no models, no conversion). One JSON line per
/// file on stdout: `{file, status: saved|same|failed, id, error}`.
pub fn keep_command(cli: &Path, files: &[PathBuf]) -> Command {
    let mut c = Command::new(cli);
    c.args(["ocr", "--keep", "--"]).args(files).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    c
}

/// `micrinf ocr --recover`: ends the documents of conversions that were killed ([`super::stopped`]).
pub fn recover_command(cli: &Path) -> Command {
    let mut c = Command::new(cli);
    c.args(["ocr", "--recover"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    c
}

/// What `--keep` says per file: the files it could not keep, with the reason.
pub fn kept_failures(stdout: &str) -> Vec<(String, String)> {
    stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["status"] == "failed")
        .map(|v| (v["file"].as_str().unwrap_or("").to_string(), v["error"].as_str().unwrap_or("").to_string()))
        .collect()
}

/// `micrinf ocr --model <vl> --layout <layout> <file>…` (without the two options when `models` is none: the CLI then reads
/// `$MICRINF_OCR_MODEL` and `$MICRINF_OCR_LAYOUT`), with nothing to read from; stdout is dropped (the app reads the
/// folder), stderr is piped for the reason of a failure.
pub fn command(cli: &Path, files: &[PathBuf], models: Option<&Models>) -> Command {
    let mut c = Command::new(cli);
    c.arg("ocr");
    if let Some(m) = models {
        c.arg("--model").arg(&m.vl).arg("--layout").arg(&m.layout);
    }
    // (after `--`: a file whose name starts with a dash is still a file)
    c.arg("--").args(files).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    c
}

/// The reason to show for a failed run: what the CLI wrote to stderr from its last `Error:` line on (else the last lines),
/// else how it ended.
pub fn failure(stderr: &str, status: &std::process::ExitStatus) -> String {
    let lines: Vec<&str> = stderr.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let from = lines.iter().rposition(|l| l.starts_with("Error: ")).unwrap_or(lines.len().saturating_sub(6));
    let text = lines[from..].join("\n");
    match text.strip_prefix("Error: ") {
        Some(t) => t.to_string(),
        None if text.is_empty() => format!("micrinf ocr stopped ({status})"),
        None => text,
    }
}

/// The files chosen in Finder's panel (AppleScript, as for a folder; several may be chosen), or none.
pub fn choose_files() -> Vec<PathBuf> {
    let script = "set chosen to choose file of type {\"public.png\", \"public.jpeg\", \"com.adobe.pdf\", \"net.daringfireball.markdown\", \"md\", \"markdown\"} with prompt \"Choose PDFs and images to convert to Markdown, or Markdown files to add\" with multiple selections allowed\n\
                  set out to \"\"\n\
                  repeat with f in chosen\n\
                  set out to out & POSIX path of f & linefeed\n\
                  end repeat\n\
                  return out";
    let Ok(out) = Command::new("/usr/bin/osascript").arg("-e").arg(script).output() else { return vec![] };
    if !out.status.success() {
        return vec![];
    }
    paths_of(&String::from_utf8_lossy(&out.stdout))
}

/// One path per line (empty lines are not paths).
fn paths_of(text: &str) -> Vec<PathBuf> {
    text.lines().map(str::trim).filter(|l| !l.is_empty()).map(PathBuf::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(c: &Command) -> Vec<String> {
        c.get_args().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn the_command_line_carries_the_model_folders_and_all_files_in_order() {
        let m = Models { vl: "/m/vl".into(), layout: "/m/lay".into() };
        let files = [PathBuf::from("/d/a.pdf"), PathBuf::from("/d/b.png"), PathBuf::from("/d/-c.png")];
        let c = command(Path::new("/bin/micrinf"), &files, Some(&m));
        assert_eq!(c.get_program(), "/bin/micrinf");
        assert_eq!(
            args(&c),
            ["ocr", "--model", "/m/vl", "--layout", "/m/lay", "--", "/d/a.pdf", "/d/b.png", "/d/-c.png"]
        );
    }

    #[test]
    fn without_a_folder_the_cli_reads_its_environment() {
        let c = command(Path::new("/bin/micrinf"), &[PathBuf::from("/d/a.pdf")], None);
        assert_eq!(args(&c), ["ocr", "--", "/d/a.pdf"]);
    }

    #[test]
    fn markdown_files_are_kept_not_converted() {
        assert!(is_markdown(Path::new("/d/Notes.MD")) && is_markdown(Path::new("a.markdown")));
        assert!(!is_markdown(Path::new("a.pdf")) && !is_markdown(Path::new("md")) && !is_readable(Path::new("a.md")));
        let c = keep_command(Path::new("/bin/micrinf"), &[PathBuf::from("/d/-a.md")]);
        assert_eq!(args(&c), ["ocr", "--keep", "--", "/d/-a.md"]);
        let out = "{\"file\":\"/d/a.md\",\"status\":\"saved\",\"id\":\"0123456789ab\"}\n{\"file\":\"/d/b.md\",\"status\":\"failed\",\"error\":\"/d/b.md is not UTF-8 text\"}\n";
        assert_eq!(kept_failures(out), [("/d/b.md".to_string(), "/d/b.md is not UTF-8 text".to_string())]);
    }

    #[test]
    fn the_panels_answer_is_one_path_per_line() {
        assert_eq!(paths_of("/a/b.pdf\n\n /c/d e.png \n"), [PathBuf::from("/a/b.pdf"), PathBuf::from("/c/d e.png")]);
        assert!(paths_of("").is_empty());
    }
}
