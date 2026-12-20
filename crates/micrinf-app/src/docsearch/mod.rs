//! Looking into documents without sending them whole: the passages of the documents a chat may look into, ranked by
//! BM25 over words (Latin words, numbers, Korean without its particles, character pairs for Han and kana; see [`text`]).
//! The model gets a catalogue and two tools ([`tools`]): `search` (the best passages) and `read` (a part of a document).
//! Pure code: no disk, no server; the index is built on demand from the documents' texts and kept in memory.
pub mod passages;
pub mod text;
pub mod tools;

use std::collections::HashMap;

/// A document as the module reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Doc {
    /// the document's id (12 hex characters); the model names a document by it, the app checks it against the scope
    pub id: String,
    pub name: String,
    /// the Markdown of each page; a Markdown file has one part and no page numbers (`paged` false)
    pub pages: Vec<String>,
    pub paged: bool,
    /// the usable pictures of the document (`imgs/<name>`, plain file names the app listed when it loaded it); a text
    /// can only refer to one of these
    pub pictures: Vec<String>,
}

#[derive(Debug)]
struct Passage {
    doc: usize,
    /// 1-based page, 0: the document has none
    page: u32,
    heading: String,
    text: String,
    tf: HashMap<String, u32>,
    len: usize,
}

/// One result of a search.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub doc: String,
    pub name: String,
    pub page: Option<u32>,
    pub heading: String,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Default)]
pub struct Index {
    pub docs: Vec<Doc>,
    passages: Vec<Passage>,
    df: HashMap<String, u32>,
    avg_len: f64,
}

const K1: f64 = 1.2;
const B: f64 = 0.75;
const SNIPPET: usize = 280;

impl Index {
    pub fn new(mut docs: Vec<Doc>) -> Index {
        // (a name is shown to the model inside delimiters: no markup, quotes or line breaks)
        for d in docs.iter_mut() {
            d.name = clean_name(&d.name);
        }
        let mut passages = Vec::new();
        for (d, doc) in docs.iter().enumerate() {
            let mut heading = String::new();
            for (i, page) in doc.pages.iter().enumerate() {
                let (pieces, end) = passages::split(page, heading);
                heading = end;
                for p in pieces {
                    // (the heading counts as words of the passage, once more than the text already has it)
                    let terms = text::terms(&format!("{} {}", p.heading, p.text));
                    let mut tf: HashMap<String, u32> = HashMap::new();
                    for t in &terms {
                        *tf.entry(t.clone()).or_default() += 1;
                    }
                    passages.push(Passage {
                        doc: d,
                        page: if doc.paged { i as u32 + 1 } else { 0 },
                        heading: p.heading,
                        text: p.text,
                        len: terms.len().max(1),
                        tf,
                    });
                }
            }
        }
        let mut df: HashMap<String, u32> = HashMap::new();
        for p in &passages {
            for t in p.tf.keys() {
                *df.entry(t.clone()).or_default() += 1;
            }
        }
        let avg_len = passages.iter().map(|p| p.len).sum::<usize>() as f64 / passages.len().max(1) as f64;
        Index { docs, passages, df, avg_len }
    }

    pub fn doc(&self, id: &str) -> Option<&Doc> {
        self.docs.iter().find(|d| d.id == id)
    }

    /// The best `limit` passages for `query` among the documents `ids` (all of the index when empty), best first. A query
    /// without a term that occurs anywhere gives nothing.
    pub fn search(&self, query: &str, ids: &[&str], limit: usize) -> Vec<Hit> {
        let mut q = text::terms(query);
        q.sort();
        q.dedup();
        let n = self.passages.len() as f64;
        let mut scored: Vec<(f64, &Passage)> = self
            .passages
            .iter()
            .filter(|p| ids.is_empty() || ids.contains(&self.docs[p.doc].id.as_str()))
            .filter_map(|p| {
                let s: f64 = q
                    .iter()
                    .filter_map(|t| {
                        let f = *p.tf.get(t)? as f64;
                        let df = *self.df.get(t)? as f64;
                        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                        Some(idf * f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * p.len as f64 / self.avg_len)))
                    })
                    .sum();
                (s > 0.0).then_some((s, p))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1.doc, a.1.page).cmp(&(b.1.doc, b.1.page))));
        scored
            .into_iter()
            .take(limit)
            .map(|(score, p)| Hit {
                doc: self.docs[p.doc].id.clone(),
                name: self.docs[p.doc].name.clone(),
                page: (p.page > 0).then_some(p.page),
                heading: p.heading.clone(),
                snippet: snippet(&p.text, &q),
                score,
            })
            .collect()
    }
}

/// The part of a passage that is shown: the line with most of the query's terms (a table row comes with the table's
/// header row), cut to [`SNIPPET`] characters.
fn snippet(passage: &str, query: &[String]) -> String {
    let lines: Vec<&str> =
        passage.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("| -")).collect();
    let score = |l: &str| {
        let t = text::terms(l);
        query.iter().filter(|q| t.contains(q)).count()
    };
    // (in a table the header row is not a candidate: it comes along with the row that matches)
    let skip = usize::from(lines.len() > 1 && lines[0].trim_start().starts_with('|'));
    let best = lines.iter().copied().enumerate().skip(skip).max_by_key(|(i, l)| (score(l), std::cmp::Reverse(*i)));
    let Some((i, line)) = best else { return String::new() };
    let mut s = String::new();
    if line.trim_start().starts_with('|') && i > 0 {
        s.push_str(lines[0]);
        s.push('\n');
    }
    s.push_str(line);
    cut(&s, SNIPPET)
}

/// A document's name as the model sees it: one line, no `<`, `>` or quotes, at most 120 characters.
pub fn clean_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_control() || c == '<' || c == '>' {
                ' '
            } else if c == '"' {
                '\''
            } else {
                c
            }
        })
        .collect();
    cut(s.split_whitespace().collect::<Vec<_>>().join(" ").as_str(), 120)
}

pub(crate) fn cut(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max.saturating_sub(1)).collect::<String>() + "…"
    }
}

#[cfg(test)]
mod tests;
