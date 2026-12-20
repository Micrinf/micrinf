//! The model's two tools over the documents that are on (the scope), and the catalogue it starts from. Everything the model
//! sends is checked here: a document must be in the scope (its id is never used as a path), a query and a page list
//! have limits. Document text is data from outside: every piece of it is delimited and named
//! (`<document id=… name=…> … </document>`), and a closing tag inside the text is made harmless.
use std::collections::HashSet;

use serde_json::{json, Value};

use super::passages::heading_of;
use super::{cut, Doc, Index};

/// About the most tokens a `read` call returns: the least and the most the caller may allow (nothing is read with less). On
/// an M5, 32,000 tokens are read in about 25 s.
pub const READ_TOKENS: (usize, usize) = (4_000, 32_000);
/// The size of the numbered parts of a long text. Always the same, so part 3 is the same text in every call; a call gives
/// as many parts as it has room for.
const PART: usize = READ_TOKENS.0;
/// A document longer than this (characters) read without pages gives its outline.
const OUTLINE_FROM: usize = 12_000;
/// Results of a `search` call.
pub const SEARCH_RESULTS: usize = 8;
const MAX_QUERY: usize = 500;
const MAX_PAGES_PER_CALL: usize = 40;

/// A picture of a document that a `read` result mentions: an entry of the document's list of pictures (`Doc::pictures`),
/// never a path made from text.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRef {
    pub doc: String,
    pub index: usize,
}

/// What a tool call gives back.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Output {
    /// what the model reads
    pub text: String,
    /// the pictures in the text, in order (a result cannot carry them: the caller may send them as images)
    pub images: Vec<ImageRef>,
    /// the step as the chat shows it ("Searched for …", "Read report.pdf, pages 3-4"), as data for the page
    pub step: Value,
    pub error: bool,
}

/// The tools as the server takes them (OpenAI `tools`).
pub fn definitions() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "search",
            "description": "Search the documents that are on. Returns the best passages (document id, page, heading, snippet). Use words the text itself would use.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "what to look for"},
                "documents": {"type": "array", "items": {"type": "string"}, "description": "document ids to search in (default: all that are on)"}
            }, "required": ["query"]}}},
        {"type": "function", "function": {
            "name": "read",
            "description": "Read part of a document: pages (e.g. \"3\", \"3-4\", \"2,5-6\") or a section by its heading. To explain or sum up a whole document, read all its pages. A long result comes in parts; ask for the rest.",
            "parameters": {"type": "object", "properties": {
                "document": {"type": "string", "description": "document id"},
                "pages": {"type": "string", "description": "pages to read, e.g. 3-4"},
                "section": {"type": "string", "description": "a heading (or part of it) of the section to read"},
                "part": {"type": "integer", "description": "the part to go on from, as the last result said (default 1)"}
            }, "required": ["document"]}}}
    ])
}

/// A closing tag in document text must not end a delimiter early (`</document` is also the start of the notice's tag).
fn harmless(s: &str) -> String {
    s.replace("</document", "<\\/document").replace("</search-results", "<\\/search-results")
}

fn delimit(doc: &Doc, what: &str, body: &str) -> String {
    format!(
        "<document id=\"{}\" name=\"{}\" {what}>\n{}\n</document>",
        doc.id,
        doc.name.replace('"', "'"),
        harmless(body)
    )
}

/// How the catalogue lists the documents (measured; see the log): 0 names, pages and outline; 1 (the default) names and page
/// counts only (the outline comes with `read` without pages); 2 only the number of documents (names come with `search`).
pub static STYLE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);
/// Longest list of names in the catalogue; more documents are found by search.
const MAX_LISTED: usize = 40;

/// The catalogue: one entry per document (id, name, pages, outline of headings), the outline cut to about `budget`
/// characters in all (deeper headings go first, then the rest is counted).
pub fn catalogue(docs: &[&Doc], budget: usize) -> String {
    catalogue_styled(docs, budget, STYLE.load(std::sync::atomic::Ordering::Relaxed))
}

pub fn catalogue_styled(docs: &[&Doc], budget: usize, style: u8) -> String {
    if style == 2 {
        return format!("{} documents (names: use search).", docs.len());
    }
    if style == 1 {
        let mut lines: Vec<String> = docs
            .iter()
            .take(MAX_LISTED)
            .map(|d| {
                format!(
                    "- {} \"{}\"{}",
                    d.id,
                    d.name,
                    if d.paged { format!(" {}p", d.pages.len()) } else { String::new() }
                )
            })
            .collect();
        if docs.len() > MAX_LISTED {
            lines.push(format!("(+{} more: use search)", docs.len() - MAX_LISTED));
        }
        return lines.join("\n");
    }
    let each = (budget / docs.len().max(1)).max(300);
    docs.iter()
        .map(|d| {
            let pages =
                if d.paged { format!("{} pages", d.pages.len()) } else { "no pages, sections only".to_string() };
            format!("- id {} · \"{}\" · {pages}\n  outline: {}", d.id, d.name.replace('"', "'"), outline(d, each))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn outline(d: &Doc, budget: usize) -> String {
    let mut all: Vec<(usize, u32, String)> = Vec::new();
    for (i, p) in d.pages.iter().enumerate() {
        let mut fence = false;
        for l in p.lines() {
            if l.trim_start().starts_with("```") {
                fence = !fence;
            } else if let (false, Some((lv, t))) = (fence, heading_of(l)) {
                all.push((lv, if d.paged { i as u32 + 1 } else { 0 }, cut(&super::clean_name(&t), 70)));
            }
        }
    }
    if all.is_empty() {
        return "(no headings)".into();
    }
    let render = |v: &[&(usize, u32, String)], more: usize| {
        let mut s = v
            .iter()
            .map(|(_, pg, t)| if *pg > 0 { format!("{t} (p.{pg})") } else { t.clone() })
            .collect::<Vec<_>>()
            .join("; ");
        if more > 0 {
            s.push_str(&format!("; … (+{more} more headings)"));
        }
        s
    };
    for max_level in (1..=6).rev() {
        let kept: Vec<&(usize, u32, String)> = all.iter().filter(|h| h.0 <= max_level).collect();
        let s = render(&kept, all.len() - kept.len());
        if s.chars().count() <= budget {
            return s;
        }
    }
    // even the top level is too long: every n-th heading of it
    let top: Vec<&(usize, u32, String)> =
        all.iter().filter(|h| h.0 == all.iter().map(|x| x.0).min().unwrap_or(1)).collect();
    let mut step = 1;
    loop {
        let kept: Vec<_> = top.iter().step_by(step).copied().collect();
        let s = render(&kept, all.len() - kept.len());
        if s.chars().count() <= budget || kept.len() <= 1 {
            return s;
        }
        step += 1;
    }
}

/// `3`, `3-4`, `2,5-6` as ascending page numbers (1-based) within `1..=pages`, or why not.
pub fn parse_pages(spec: &str, pages: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let num = |s: &str| {
            s.trim().parse::<usize>().map_err(|_| format!("\"{part}\" is not a page or a page range like 3-4"))
        };
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (num(a)?, num(b)?),
            None => (num(part)?, num(part)?),
        };
        if a == 0 || b < a || b > pages {
            return Err(format!("pages {part}: the document has pages 1 to {pages}"));
        }
        out.extend(a..=b);
    }
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return Err("no pages named".into());
    }
    if out.len() > MAX_PAGES_PER_CALL {
        return Err(format!("at most {MAX_PAGES_PER_CALL} pages in one call"));
    }
    Ok(out)
}

pub fn range_text(pages: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i;
        while j + 1 < pages.len() && pages[j + 1] == pages[j] + 1 {
            j += 1;
        }
        parts.push(if i == j { pages[i].to_string() } else { format!("{}-{}", pages[i], pages[j]) });
        i = j + 1;
    }
    parts.join(", ")
}

/// About how many tokens `text` is, rather more than less: 3 characters of plain ASCII or 1.5 others.
pub fn tokens(text: &str) -> usize {
    text.chars().map(|c| if c.is_ascii() { 1 } else { 2 }).sum::<usize>().div_ceil(3)
}

/// `text` in pieces of at most `max` tokens, together the same text: cut between paragraphs (inside a paragraph or a table
/// only when it is longer than a piece).
fn chunks(text: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for mut para in text.split_inclusive("\n\n") {
        if !cur.is_empty() && tokens(&cur) + tokens(para) > max {
            out.push(std::mem::take(&mut cur));
        }
        while tokens(para) > max {
            let mut n = 0;
            let at = para.char_indices().find(|(_, c)| {
                n += if c.is_ascii() { 1 } else { 2 };
                n > 3 * max
            });
            let at = at.map_or(para.len(), |(i, _)| i);
            out.push(para[..at].to_string());
            para = &para[at..];
        }
        cur.push_str(para);
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

/// A part of a long text. Of a document with pages: the page it belongs to, and whether it starts and ends that page.
struct Part {
    text: String,
    page: usize,
    starts: bool,
    ends: bool,
}

/// `text` (of `page`, 0: not by pages) in parts of [`PART`] tokens.
fn parts_of(text: &str, page: usize) -> Vec<Part> {
    let pieces = chunks(text, PART);
    let n = pieces.len();
    pieces.into_iter().enumerate().map(|(i, text)| Part { text, page, starts: i == 0, ends: i + 1 == n }).collect()
}

/// Where a result that starts with part `from` ends when it may have `max` tokens: as many parts as fit (at least one), back
/// to the end of a page when it holds one.
fn end_of(parts: &[Part], from: usize, max: usize) -> usize {
    let mut n = tokens(&parts[from].text);
    let mut end = from + 1;
    while end < parts.len() {
        n += tokens(&parts[end].text) + 1;
        if n > max {
            break;
        }
        end += 1;
    }
    (from + 1..=end).rev().find(|&e| parts[e - 1].ends).unwrap_or(end)
}

/// The pictures `text` refers to, in order, as `imgs/<name>` (Markdown `![…](imgs/x.jpg)` or HTML `src="imgs/x.jpg"`).
pub fn image_paths(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("imgs/") {
        let tail = &rest[i..];
        let end = tail.find(|c: char| !(c.is_ascii_alphanumeric() || "_.-/".contains(c))).unwrap_or(tail.len());
        let p = &tail[..end];
        if p.len() > 5 && !p[5..].contains('/') && !out.iter().any(|o| o == p) {
            out.push(p.to_string());
        }
        rest = &tail[end.max(5)..];
    }
    out
}

/// The text of the section of `doc` whose heading contains `query` (case-insensitive): from the heading to the next
/// heading of the same or a higher level; with the pages it covers.
fn section(doc: &Doc, query: &str) -> Option<(String, usize, usize)> {
    let q = query.to_lowercase();
    let mut out = String::new();
    let mut level = 0;
    let (mut first, mut last) = (0, 0);
    for (i, p) in doc.pages.iter().enumerate() {
        let mut fence = false;
        for l in p.lines() {
            if l.trim_start().starts_with("```") {
                fence = !fence;
            }
            let h = if fence { None } else { heading_of(l) };
            if level == 0 {
                if let Some((lv, t)) = h.filter(|(_, t)| t.to_lowercase().contains(&q)) {
                    let _ = t;
                    level = lv;
                    first = i + 1;
                } else {
                    continue;
                }
            } else if h.is_some_and(|(lv, _)| lv <= level) {
                return Some((out.trim().to_string(), first, last));
            }
            last = i + 1;
            out.push_str(l);
            out.push('\n');
        }
    }
    (level > 0).then(|| (out.trim().to_string(), first, last))
}

impl Index {
    /// [`Index::run_tool_within`] with the smallest size of a read.
    #[cfg(test)]
    pub fn run_tool(&self, name: &str, args: &Value, scope: &HashSet<String>) -> Output {
        self.run_tool_within(name, args, scope, READ_TOKENS.0)
    }

    /// Run the tool `name` with the model's `args`; only documents in `scope` can be looked into. A `read` gives at most
    /// about `max` tokens, and nothing when that is less than [`READ_TOKENS`]`.0`.
    pub fn run_tool_within(&self, name: &str, args: &Value, scope: &HashSet<String>, max: usize) -> Output {
        match name {
            "search" => self.tool_search(args, scope),
            "read" => self.tool_read(args, scope, max),
            other => fail(
                format!("unknown tool \"{}\"; the tools are search and read", cut(other, 40)),
                json!({"tool": other}),
            ),
        }
    }

    fn in_scope(&self, id: &str, scope: &HashSet<String>) -> Result<&Doc, String> {
        match self.doc(id).filter(|_| scope.contains(id)) {
            Some(d) => Ok(d),
            None => Err(format!("document \"{}\" is not available: it is turned off or was deleted", cut(id, 40))),
        }
    }

    fn tool_search(&self, args: &Value, scope: &HashSet<String>) -> Output {
        let query = args["query"].as_str().unwrap_or("").trim();
        let step = |n: usize| json!({"tool": "search", "query": cut(query, 120), "found": n});
        if query.is_empty() || query.chars().count() > MAX_QUERY {
            return fail(format!("query: give 1 to {MAX_QUERY} characters"), step(0));
        }
        let mut ids: Vec<&str> = Vec::new();
        match args["documents"].as_array() {
            Some(list) if !list.is_empty() => {
                for v in list {
                    match v.as_str().map(|s| self.in_scope(s, scope)) {
                        Some(Ok(d)) => ids.push(&d.id),
                        Some(Err(e)) => return fail(e, step(0)),
                        None => return fail("documents: a list of document ids".into(), step(0)),
                    }
                }
            }
            _ => ids.extend(self.docs.iter().filter(|d| scope.contains(&d.id)).map(|d| d.id.as_str())),
        }
        if ids.is_empty() {
            return fail("no document is on".into(), step(0));
        }
        let hits = self.search(query, &ids, SEARCH_RESULTS);
        let mut text = String::new();
        let mut shown = Vec::new();
        for (i, h) in hits.iter().enumerate() {
            let place = h.page.map_or(String::new(), |p| format!(", page {p}"));
            let head =
                if h.heading.is_empty() { String::new() } else { format!(", heading \"{}\"", cut(&h.heading, 80)) };
            text.push_str(&format!(
                "[{}] document {} (\"{}\"){place}{}\n{}\n\n",
                i + 1,
                h.doc,
                harmless(&h.name.replace('"', "'")),
                harmless(&head),
                harmless(&h.snippet)
            ));
            shown.push(
                json!({"doc": h.doc, "name": h.name, "page": h.page, "heading": h.heading, "snippet": h.snippet}),
            );
        }
        if hits.is_empty() {
            text = "No passage matches. Try other words once; if that finds nothing too, say the documents do not contain it.".into();
        }
        let text = format!("<search-results>\n{}\n</search-results>", text.trim_end());
        Output {
            text,
            images: vec![],
            step: json!({"tool": "search", "query": cut(query, 120), "found": hits.len(), "hits": shown}),
            error: false,
        }
    }

    fn tool_read(&self, args: &Value, scope: &HashSet<String>, max: usize) -> Output {
        let id = args["document"].as_str().unwrap_or("");
        let doc = match self.in_scope(id, scope) {
            Ok(d) => d,
            Err(e) => return fail(e, json!({"tool": "read", "document": cut(id, 40)})),
        };
        let step = |what: &str| json!({"tool": "read", "document": doc.id, "name": doc.name, "what": what});
        if max < PART {
            return fail("this chat has no room for more text: answer with what you have read so far".into(), step(""));
        }
        let from = args["part"].as_u64().unwrap_or(1).max(1) as usize - 1;
        let mut meta = json!({});
        let by_page = |nums: &[usize]| -> Vec<Part> {
            nums.iter().flat_map(|&p| parts_of(&format!("--- page {p} ---\n{}", doc.pages[p - 1]), p)).collect()
        };
        let (parts, what, label) = if let Some(sec) = args["section"].as_str().filter(|s| !s.trim().is_empty()) {
            match section(doc, sec.trim()) {
                Some((t, a, b)) if !t.is_empty() => {
                    let pages = if !doc.paged { String::new() } else { range_text(&(a..=b).collect::<Vec<_>>()) };
                    let span = match pages.as_str() {
                        "" => String::new(),
                        p if a == b => format!(", page {p}"),
                        p => format!(", pages {p}"),
                    };
                    meta = json!({"section": cut(sec.trim(), 60), "pages": pages});
                    (parts_of(&t, 0), format!("section \"{}\"{span}", cut(sec.trim(), 60)), "section")
                }
                _ => {
                    return fail(
                        format!("no section with \"{}\" in its heading; the outline is in the catalogue", cut(sec, 60)),
                        step(""),
                    )
                }
            }
        } else if doc.paged
            && args["pages"].is_null()
            && doc.pages.iter().map(|p| p.chars().count()).sum::<usize>() > OUTLINE_FROM
        {
            // a long document read without pages: its outline, to choose pages or a section from
            let o = outline(doc, 3000);
            let body = format!("The document is long. Outline (heading, page): {o}\nRead pages with `pages` (1-{}), or a part with `section`.", doc.pages.len());
            meta = json!({"pages": ""});
            (parts_of(&body, 0), "the outline".to_string(), "outline")
        } else if doc.paged && !args["pages"].is_null() {
            // (a model may write the pages as a number or a list of numbers)
            let one = |v: &Value| v.as_str().map(String::from).or_else(|| v.as_u64().map(|n| n.to_string()));
            let spec = match &args["pages"] {
                Value::Array(list) => list.iter().map(one).collect::<Option<Vec<_>>>().map(|l| l.join(",")),
                v => one(v),
            };
            let Some(spec) = spec else { return fail("pages: give them like \"3\" or \"3-4\"".into(), step("")) };
            let pages = match parse_pages(&spec, doc.pages.len()) {
                Ok(p) => p,
                Err(e) => return fail(e, step("")),
            };
            let what = format!("page{} {}", if pages.len() > 1 { "s" } else { "" }, range_text(&pages));
            (by_page(&pages), what, "")
        } else if doc.paged && !doc.pages.is_empty() {
            (by_page(&(1..=doc.pages.len()).collect::<Vec<_>>()), "the whole text".to_string(), "")
        } else {
            (parts_of(&doc.pages.join("\n\n"), 0), "the whole text".to_string(), "all")
        };
        let n = parts.len();
        if from >= n {
            let s = if n == 1 { "" } else { "s" };
            return fail(format!("part {}: this result has {n} part{s}", from + 1), step(&what));
        }
        let end = end_of(&parts, from, max);
        let given = &parts[from..end];
        let mut body = String::new();
        for (i, p) in given.iter().enumerate() {
            if i > 0 && p.starts {
                body.push_str("\n\n");
            }
            body.push_str(&p.text);
        }
        let pages_of = |parts: &[Part], which: &dyn Fn(&Part) -> bool| -> Vec<usize> {
            let mut v: Vec<usize> = parts.iter().filter(|p| p.page > 0 && which(p)).map(|p| p.page).collect();
            v.dedup();
            v
        };
        let pages = pages_of(given, &|_| true);
        // (whole pages are named by their numbers; a part number is needed only inside a page or a text without pages)
        let inside = !given[0].starts || !given[given.len() - 1].ends;
        let nth = if given.len() == 1 { json!(from + 1) } else { json!(format!("{}-{end}", from + 1)) };
        let label = if pages.is_empty() {
            label.to_string()
        } else {
            format!("page{} {}", if pages.len() > 1 { "s" } else { "" }, range_text(&pages))
        };
        let of = if inside { format!(", part {} of {n}", nth.to_string().replace('"', "")) } else { String::new() };
        let mut text = delimit(doc, &format!("({label}{of})"), &body);
        if end < n {
            if !given[given.len() - 1].ends {
                text.push_str(&format!("\nThere is more: read the same again with part={}.", end + 1));
            } else {
                let r = range_text(&pages_of(&parts[end..], &|_| true)).replace(", ", ",");
                text.push_str(&format!("\nNot in this result: page(s) {r}. Read them next with pages=\"{r}\"."));
            }
        }
        // (only pictures the app listed for this document: a link to anything else in the text is not one)
        let images = image_paths(&body)
            .into_iter()
            .filter_map(|p| doc.pictures.iter().position(|n| p.strip_prefix("imgs/") == Some(n.as_str())))
            .map(|index| ImageRef { doc: doc.id.clone(), index })
            .collect();
        let mut st = step(&what);
        if let (Some(m), Some(o)) = (meta.as_object(), st.as_object_mut()) {
            o.extend(m.clone());
        }
        if !pages.is_empty() {
            // what the chat shows is what was read, not what was asked for
            st["what"] = json!(label);
            st["pages"] = json!(range_text(&pages));
            st["total"] = json!(doc.pages.len());
            // read to the end: here, or the last part of a page whose start an earlier result gave
            st["ended"] = json!(pages_of(given, &|p| p.ends));
        }
        st["part"] = if inside { nth } else { json!(1) };
        st["parts"] = json!(if inside { n } else { 1 });
        Output { text, images, step: st, error: false }
    }
}

fn fail(msg: String, step: Value) -> Output {
    let mut step = step;
    step["error"] = json!(msg);
    Output { text: format!("Error: {msg}"), images: vec![], step, error: true }
}

#[cfg(test)]
mod tests;
