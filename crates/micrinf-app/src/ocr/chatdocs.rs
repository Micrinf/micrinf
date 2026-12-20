//! The documents that are ON, as the chat's tools read them: the text of each page (the regions' Markdown in reading
//! order, as `document.md` has it) and the pictures a `read` result mentions. Reads only through [`super::load`] and
//! [`super::image_url`], which check the id and the path.
use std::path::Path;

use super::helper::child::Request;
use super::helper::frames::{Frame, Tag};
use super::sandbox::picture_name;
use super::{Entry, Status};
use crate::docsearch::Doc;

/// The documents `ids` of the index, ready for the index of the chat's tools. The files are read by the locked helper
/// process ([`super::helper`]); a document that cannot be read is left out, and when the helper cannot run at all the
/// error says so (nothing is then read).
pub fn load_docs(home: &Path, entries: &[Entry], ids: &[String]) -> Result<Vec<Doc>, String> {
    let wanted: Vec<&Entry> = entries.iter().filter(|e| e.status == Status::Done && ids.contains(&e.id)).collect();
    if wanted.is_empty() {
        return Ok(vec![]);
    }
    let home = home.to_str().ok_or("the documents' folder name is not text")?.to_string();
    // in batches, so that no number of documents makes a request too large for the helper (each run is a few ms)
    let mut out = Vec::new();
    for batch in wanted.chunks(BATCH) {
        let request =
            Request { home: home.clone(), load: batch.iter().map(|e| e.id.clone()).collect(), pictures: vec![] };
        let frames = super::helper::run(&request)?;
        out.extend(docs_from(batch, &frames));
    }
    Ok(out)
}

/// Documents per run of the helper.
const BATCH: usize = 25;

/// Documents from what the helper returned (a document without a readable `document.json` is left out).
fn docs_from(wanted: &[&Entry], frames: &[Frame]) -> Vec<Doc> {
    let mut out = Vec::new();
    for e in wanted {
        let of = |tag: Tag| frames.iter().find(|f| f.tag == tag && f.id == e.id);
        let Some(json) = of(Tag::Json).and_then(|f| String::from_utf8(f.payload.clone()).ok()) else { continue };
        let md = of(Tag::Markdown).and_then(|f| String::from_utf8(f.payload.clone()).ok()).unwrap_or_default();
        let Ok(doc) = super::parse_document(&json) else { continue };
        let pictures: Vec<String> =
            frames.iter().filter(|f| f.tag == Tag::Picture && f.id == e.id).map(|f| f.name.clone()).collect();
        let paged = !doc.pages.is_empty();
        let pages: Vec<String> = if paged {
            doc.pages
                .iter()
                .map(|p| {
                    p.regions
                        .iter()
                        .filter_map(|r| r.markdown.as_deref().map(str::trim).filter(|m| !m.is_empty()))
                        .collect::<Vec<_>>()
                        .join("\n\n")
                })
                .collect()
        } else {
            vec![md]
        };
        out.push(Doc { id: e.id.clone(), name: e.name.clone(), pages, paged, pictures });
    }
    out
}

/// A picture `name` (an entry of the document's recorded list) as `(mime, base64)`, as a chat message keeps its images.
/// Read by the locked helper, like the text.
pub fn picture(home: &Path, id: &str, name: &str) -> Result<(String, String), String> {
    let mime = picture_name(name).ok_or("not a picture of a document")?;
    let request = Request {
        home: home.to_str().ok_or("the documents' folder name is not text")?.to_string(),
        load: vec![],
        pictures: vec![(id.to_string(), name.to_string())],
    };
    let frames = super::helper::run(&request)?;
    match frames.iter().find(|f| f.id == id && f.name == name) {
        Some(f) if f.tag == Tag::PictureBytes => Ok((mime.to_string(), crate::base64(&f.payload))),
        Some(f) => Err(String::from_utf8_lossy(&f.payload).into_owned()),
        None => Err("the picture was not returned".into()),
    }
}
