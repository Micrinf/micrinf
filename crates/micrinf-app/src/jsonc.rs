//! A small JSONC reader and editor for other apps' settings files (Zed's settings.json): `//` and
//! `/* */` comments and trailing commas. It parses into a tree of byte spans, so an edit replaces or inserts exactly
//! one key's text and leaves every other byte of the file (comments, formatting, key order) as it was.
use serde_json::{Map, Value};

#[derive(Debug, Clone)]
pub enum Kind {
    Object(Vec<Member>),
    Array(Vec<Node>),
    Scalar,
}

/// A value: `text[start..end]`.
#[derive(Debug, Clone)]
pub struct Node {
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
}

#[derive(Debug, Clone)]
pub struct Member {
    pub key: String,
    /// where the key's opening quote is
    pub key_start: usize,
    pub value: Node,
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn err<T>(&self, what: &str) -> Result<T, String> {
        let line = self.s[..self.i.min(self.s.len())].iter().filter(|&&b| b == b'\n').count() + 1;
        Err(format!("{what} at line {line}"))
    }

    /// Whitespace and comments.
    fn skip(&mut self) -> Result<(), String> {
        loop {
            match self.s.get(self.i) {
                Some(b' ' | b'\t' | b'\n' | b'\r') => self.i += 1,
                Some(b'/') if self.s.get(self.i + 1) == Some(&b'/') => {
                    while self.i < self.s.len() && self.s[self.i] != b'\n' {
                        self.i += 1;
                    }
                }
                Some(b'/') if self.s.get(self.i + 1) == Some(&b'*') => {
                    let Some(end) = self.s[self.i + 2..].windows(2).position(|w| w == b"*/") else {
                        return self.err("unterminated comment");
                    };
                    self.i += 2 + end + 2;
                }
                _ => return Ok(()),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        let start = self.i;
        self.i += 1;
        loop {
            match self.s.get(self.i) {
                None => return self.err("unterminated string"),
                Some(b'\\') => self.i += 2,
                Some(b'"') => {
                    self.i += 1;
                    break;
                }
                Some(_) => self.i += 1,
            }
        }
        let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
        serde_json::from_str::<String>(raw).or_else(|_| self.err("invalid string"))
    }

    fn value(&mut self) -> Result<Node, String> {
        self.skip()?;
        let start = self.i;
        match self.s.get(self.i) {
            None => self.err("unexpected end"),
            Some(b'{') => {
                self.i += 1;
                let mut members = vec![];
                loop {
                    self.skip()?;
                    match self.s.get(self.i) {
                        Some(b'}') => {
                            self.i += 1;
                            break;
                        }
                        Some(b'"') => {
                            let key_start = self.i;
                            let key = self.string()?;
                            self.skip()?;
                            if self.s.get(self.i) != Some(&b':') {
                                return self.err("expected ':'");
                            }
                            self.i += 1;
                            let value = self.value()?;
                            members.push(Member { key, key_start, value });
                            self.skip()?;
                            match self.s.get(self.i) {
                                Some(b',') => self.i += 1,
                                Some(b'}') => {}
                                _ => return self.err("expected ',' or '}'"),
                            }
                        }
                        _ => return self.err("expected a key or '}'"),
                    }
                }
                Ok(Node { start, end: self.i, kind: Kind::Object(members) })
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = vec![];
                loop {
                    self.skip()?;
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        break;
                    }
                    items.push(self.value()?);
                    self.skip()?;
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {}
                        _ => return self.err("expected ',' or ']'"),
                    }
                }
                Ok(Node { start, end: self.i, kind: Kind::Array(items) })
            }
            Some(b'"') => {
                self.string()?;
                Ok(Node { start, end: self.i, kind: Kind::Scalar })
            }
            Some(_) => {
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_alphanumeric() || b"+-.".contains(&self.s[self.i]))
                {
                    self.i += 1;
                }
                let raw = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
                if raw.is_empty() || serde_json::from_str::<Value>(raw).is_err() {
                    return self.err("invalid value");
                }
                Ok(Node { start, end: self.i, kind: Kind::Scalar })
            }
        }
    }
}

/// Parse a whole JSONC document (one value, then only whitespace and comments).
pub fn parse(text: &str) -> Result<Node, String> {
    let mut p = Parser { s: text.as_bytes(), i: 0 };
    let n = p.value()?;
    p.skip()?;
    if p.i != p.s.len() {
        return p.err("unexpected text after the end");
    }
    Ok(n)
}

/// The node as plain JSON.
pub fn to_value(text: &str, n: &Node) -> Value {
    match &n.kind {
        Kind::Object(ms) => {
            let mut m = Map::new();
            for x in ms {
                m.insert(x.key.clone(), to_value(text, &x.value));
            }
            Value::Object(m)
        }
        Kind::Array(items) => Value::Array(items.iter().map(|x| to_value(text, x)).collect()),
        Kind::Scalar => serde_json::from_str(&text[n.start..n.end]).unwrap_or(Value::Null),
    }
}

/// The document as plain JSON (comments and trailing commas dropped).
pub fn read(text: &str) -> Result<Value, String> {
    Ok(to_value(text, &parse(text)?))
}

/// The node at `path` (object keys; the last of duplicate keys, as JSON readers take it).
#[cfg_attr(not(test), allow(dead_code))]
pub fn find<'a>(n: &'a Node, path: &[&str]) -> Option<&'a Node> {
    path.iter().try_fold(n, |n, k| match &n.kind {
        Kind::Object(ms) => ms.iter().rev().find(|m| m.key == *k).map(|m| &m.value),
        _ => None,
    })
}

/// The value at `path` (object keys).
pub fn get<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    path.iter().try_fold(v, |v, k| v.get(*k))
}

/// The leading whitespace of the line that holds byte `at`.
fn line_indent(text: &str, at: usize) -> &str {
    let ls = text[..at].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line = &text[ls..];
    &line[..line.len() - line.trim_start_matches([' ', '\t']).len()]
}

/// The file's indentation unit: the first indented line's indentation (two spaces when nothing is indented).
fn indent_unit(text: &str) -> String {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| &l[..l.len() - l.trim_start_matches([' ', '\t']).len()])
        .find(|w| !w.is_empty())
        .map(String::from)
        .unwrap_or_else(|| "  ".into())
}

/// `v` pretty-printed with `unit`, its lines after the first indented by `indent`.
fn render(v: &Value, unit: &str, indent: &str) -> String {
    use serde::Serialize;
    let mut out = vec![];
    let fmt = serde_json::ser::PrettyFormatter::with_indent(unit.as_bytes());
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    let _ = v.serialize(&mut ser);
    String::from_utf8(out).unwrap_or_default().replace('\n', &format!("\n{indent}"))
}

fn nest(path: &[&str], v: &Value) -> Value {
    path.iter().rev().fold(v.clone(), |acc, k| {
        let mut m = Map::new();
        m.insert(k.to_string(), acc);
        Value::Object(m)
    })
}

/// After byte `from`, skipping whitespace and comments: the next byte's index.
fn next_token(text: &str, from: usize) -> usize {
    let mut p = Parser { s: text.as_bytes(), i: from };
    let _ = p.skip();
    p.i
}

/// Set `path` to `v`: the key's value is replaced when it exists (comments inside that value go with it), otherwise
/// the missing keys are added to the deepest object that exists. Everything else stays byte for byte. An empty
/// document becomes an object.
pub fn set(text: &str, path: &[&str], v: &Value) -> Result<String, String> {
    assert!(!path.is_empty());
    if text.trim().is_empty() {
        return Ok(format!("{}\n", render(&nest(path, v), "  ", "")));
    }
    let root = parse(text)?;
    let unit = indent_unit(text);
    let mut node = &root;
    for (i, key) in path.iter().enumerate() {
        let Kind::Object(members) = &node.kind else {
            // a non-object where an object is needed: replace it (only our path goes through it)
            let indent = line_indent(text, node.start);
            let new = render(&nest(&path[i..], v), &unit, indent);
            return Ok(format!("{}{new}{}", &text[..node.start], &text[node.end..]));
        };
        if let Some(m) = members.iter().rev().find(|m| m.key == *key) {
            if i + 1 == path.len() {
                let indent = line_indent(text, m.key_start);
                let new = render(v, &unit, indent);
                return Ok(format!("{}{new}{}", &text[..m.value.start], &text[m.value.end..]));
            }
            node = &m.value;
            continue;
        }
        // insert `"key": value` as the object's last member
        let rest = if i + 1 == path.len() { v.clone() } else { nest(&path[i + 1..], v) };
        let outer = line_indent(text, node.start).to_string();
        let line_of = |at: usize| text[..at].rfind('\n');
        // the first member's indentation, unless it sits on the line of the '{'
        let indent = members
            .first()
            .filter(|m| line_of(m.key_start) != line_of(node.start))
            .map(|m| line_indent(text, m.key_start).to_string())
            .unwrap_or_else(|| format!("{outer}{unit}"));
        let member = format!("{}: {}", Value::String(key.to_string()), render(&rest, &unit, &indent));
        let close = node.end - 1; // the '}'
        let mut out = text.to_string();
        let close_line_start = text[..close].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let own_line = text[close_line_start..close].trim().is_empty() && close_line_start > node.start;
        if let Some(last) = members.last() {
            if own_line {
                out.insert_str(close_line_start, &format!("{indent}{member}\n"));
            } else {
                out.insert_str(close, &format!("\n{indent}{member}\n{outer}"));
            }
            // a comma after the former last member (unless it has a trailing one)
            let after = next_token(text, last.value.end);
            if text.as_bytes().get(after) != Some(&b',') {
                out.insert(last.value.end, ',');
            }
        } else if text[node.start + 1..close].trim().is_empty() {
            out.replace_range(node.start + 1..close, &format!("\n{indent}{member}\n{outer}"));
        } else {
            // only comments inside
            out.insert_str(node.start + 1, &format!("\n{indent}{member}"));
        }
        return Ok(out);
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn check(text: &str, path: &[&str], v: Value) -> String {
        let out = set(text, path, &v).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let doc = read(&out).unwrap_or_else(|e| panic!("{e}\n{out}"));
        assert_eq!(get(&doc, path), Some(&v), "{out}");
        out
    }

    #[test]
    fn parses_comments_and_trailing_commas() {
        let t = "// head\n{\n  \"a\": [1, 2,], /* c */ \"b\": {\"c\": \"x//y\",},\n}\n// tail\n";
        assert_eq!(read(t).unwrap(), json!({"a": [1, 2], "b": {"c": "x//y"}}));
        assert!(read("{\"a\": }").is_err());
        assert!(read("{\"a\": 1} x").is_err());
        assert!(read("{\"a\": 1 /* open").is_err());
        assert!(read("{\"a\" 1}").is_err());
    }

    #[test]
    fn replaces_only_the_key() {
        let t = "{\n  // keep me\n  \"x\": 1, // and me\n  \"lm\": {\n    \"p\": {\"api_url\": \"http://127.0.0.1:8080/v1\"}, // old\n  },\n  \"z\": true,\n}\n";
        let out = check(t, &["lm", "p"], json!({"api_url": "http://127.0.0.1:8484/v1", "m": [1]}));
        assert_eq!(
            out,
            "{\n  // keep me\n  \"x\": 1, // and me\n  \"lm\": {\n    \"p\": {\n      \"api_url\": \"http://127.0.0.1:8484/v1\",\n      \"m\": [\n        1\n      ]\n    }, // old\n  },\n  \"z\": true,\n}\n"
        );
    }

    #[test]
    fn inserts_missing_parents() {
        // no parents at all; the last member has no trailing comma and a comment after it
        let t = "{\n  \"a\": 1 // note\n}\n";
        let out = check(t, &["lm", "oc", "p"], json!({"u": 1}));
        assert_eq!(out, "{\n  \"a\": 1, // note\n  \"lm\": {\n    \"oc\": {\n      \"p\": {\n        \"u\": 1\n      }\n    }\n  }\n}\n");
        // a trailing comma already there
        let out = check("{\n\t\"a\": 1,\n}", &["b"], json!(2));
        assert_eq!(out, "{\n\t\"a\": 1,\n\t\"b\": 2\n}");
        // into an empty object, and one with only a comment
        assert_eq!(check("{}", &["b"], json!(2)), "{\n  \"b\": 2\n}");
        assert_eq!(check("{\n  \"lm\": {}\n}", &["lm", "p"], json!(true)), "{\n  \"lm\": {\n    \"p\": true\n  }\n}");
        assert_eq!(check("{ // c\n}", &["b"], json!(2)), "{\n  \"b\": 2 // c\n}");
        // one line
        assert_eq!(check("{\"a\": 1}", &["b"], json!(2)), "{\"a\": 1,\n  \"b\": 2\n}");
        // empty file
        assert_eq!(check("", &["a", "b"], json!(1)), "{\n  \"a\": {\n    \"b\": 1\n  }\n}\n");
        // a non-object in the way is replaced
        check("{\"lm\": null}", &["lm", "p"], json!(1));
    }

    #[test]
    fn untouched_bytes_stay() {
        let t = "/* top */ {\n    \"keep\": {\"a\": [1,2,3,], /* x */},\n    \"agent\": {\n        \"default_model\": {\"provider\": \"zed.dev\", \"enable_thinking\": false},\n    },\n}\n";
        let out = check(t, &["agent", "default_model", "provider"], json!("micrinf"));
        assert_eq!(out, t.replace("\"zed.dev\"", "\"micrinf\""));
        let out = check(t, &["agent", "default_model", "model"], json!("q"));
        assert!(out.starts_with("/* top */ {\n    \"keep\": {\"a\": [1,2,3,], /* x */},\n"), "{out}");
        assert!(
            out.ends_with("\"enable_thinking\": false,\n            \"model\": \"q\"\n        },\n    },\n}\n"),
            "{out}"
        );
    }
}
