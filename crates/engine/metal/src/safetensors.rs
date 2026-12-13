//! Minimal safetensors header reader (no full-file load): tensor name -> dtype, shape, absolute byte range.
use std::{collections::BTreeMap, fs::File, io::Read, os::unix::fs::FileExt, path::Path};

use crate::gpu::{Buffer, Error, Gpu, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// absolute file offsets [begin, end)
    pub begin: u64,
    pub end: u64,
}

pub struct SafeTensors {
    pub(crate) dir: std::path::PathBuf,
    pub file: File,
    pub tensors: BTreeMap<String, TensorInfo>,
    /// absolute offset of the data section (8 + header length)
    pub data_start: u64,
    /// `__metadata__` (string values)
    pub metadata: BTreeMap<String, String>,
    /// the embedding table of the file, located on first use (engine::weights::read_embedding)
    pub embed: std::sync::OnceLock<std::result::Result<crate::engine::weights::EmbedTable, String>>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let mut n = [0u8; 8];
        file.read_exact(&mut n)?;
        let n = u64::from_le_bytes(n);
        if n > 256 << 20 {
            return Err(Error(format!("{}: safetensors header of {n} bytes", path.display())));
        }
        let mut hdr = vec![0u8; n as usize];
        file.read_exact(&mut hdr)?;
        let text = std::str::from_utf8(&hdr).map_err(|_| Error("safetensors header utf8".into()))?;
        let data_start = 8 + n;
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let Json::Obj(top) = parse_json(text.as_bytes(), "safetensors header")? else {
            return Err(Error("safetensors header is not an object".into()));
        };
        for (name, v) in top {
            if name == "__metadata__" {
                if let Json::Obj(m) = v {
                    metadata.extend(
                        m.into_iter().filter_map(|(k, v)| if let Json::Str(s) = v { Some((k, s)) } else { None }),
                    );
                }
                continue;
            }
            let Json::Obj(f) = v else { return Err(Error(format!("{name}: not an object"))) };
            let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| v);
            let (Some(Json::Str(dtype)), Some(Json::Arr(shape)), Some(Json::Arr(off))) =
                (get("dtype"), get("shape"), get("data_offsets"))
            else {
                return Err(Error(format!("{name}: missing fields")));
            };
            let num = |j: &Json| if let Json::Num(v) = j { Ok(*v) } else { Err(Error(format!("{name}: bad number"))) };
            let shape = shape.iter().map(|j| num(j).map(|v| v as usize)).collect::<Result<Vec<_>>>()?;
            let [a, b] = &off[..] else { return Err(Error(format!("{name}: data_offsets must be [begin, end]"))) };
            let (a, b) = (num(a)?, num(b)?);
            if b < a {
                return Err(Error(format!("{name}: data_offsets end {b} < begin {a}")));
            }
            tensors
                .insert(name, TensorInfo { dtype: dtype.clone(), shape, begin: data_start + a, end: data_start + b });
        }
        Ok(SafeTensors {
            dir: path.parent().unwrap_or(Path::new(".")).to_owned(),
            file,
            tensors,
            data_start,
            metadata,
            embed: std::sync::OnceLock::new(),
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| Error(format!("tensor {name} not found")))
    }

    /// Copies the first `bytes` bytes of tensor `name` (all of it when None) into a new shared buffer (pread).
    pub fn buffer(&self, gpu: &Gpu, name: &str, bytes: Option<usize>) -> Result<Buffer> {
        let t = self.info(name)?;
        let n = bytes.unwrap_or((t.end - t.begin) as usize);
        if n as u64 > t.end - t.begin {
            return Err(Error(format!("{name}: {n} bytes requested, tensor has {}", t.end - t.begin)));
        }
        let buf = gpu.buffer(n)?;
        // SAFETY: fresh buffer, not in use by the GPU
        self.file.read_exact_at(unsafe { buf.as_mut_slice::<u8>() }, t.begin)?;
        Ok(buf)
    }
}

/// A JSON value (minimal: non-negative integers as numbers; other numbers and null as `Other`).
pub(crate) enum Json {
    Obj(Vec<(String, Json)>),
    Arr(Vec<Json>),
    Str(String),
    Num(u64),
    Bool(bool),
    Null,
    /// negative or fractional numbers (not needed as numbers)
    Other,
}

impl Json {
    /// The value of key `k` of an object.
    pub(crate) fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// Parses the JSON text `s` (`what` names it in errors).
pub(crate) fn parse_json(s: &[u8], what: &'static str) -> Result<Json> {
    Parser { s, i: 0, what }.value()
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    what: &'static str,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn err(&self, m: &str) -> Error {
        Error(format!("{}: {m} at byte {}", self.what, self.i))
    }
    fn eat(&mut self, c: u8) -> Result<()> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected '{}'", c as char)))
        }
    }
    fn string(&mut self) -> Result<String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        while let Some(&c) = self.s.get(self.i) {
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| self.err("utf8")),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or_else(|| self.err("escape"))?;
                    self.i += 1;
                    match e {
                        b'u' => {
                            let h = self.s.get(self.i..self.i + 4).ok_or_else(|| self.err("\\u"))?;
                            let h = std::str::from_utf8(h).map_err(|_| self.err("\\u"))?;
                            let cp = u32::from_str_radix(h, 16).map_err(|_| self.err("\\u"))?;
                            self.i += 4;
                            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                            out.extend_from_slice(ch.to_string().as_bytes());
                        }
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        other => out.push(other),
                    }
                }
                c => out.push(c),
            }
        }
        Err(self.err("unterminated string"))
    }
    fn value(&mut self) -> Result<Json> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(v));
                }
                loop {
                    let k = self.string()?;
                    self.eat(b':')?;
                    v.push((k, self.value()?));
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(v));
                        }
                        _ => return Err(self.err("expected ',' or '}'")),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(v));
                }
                loop {
                    v.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(v));
                        }
                        _ => return Err(self.err("expected ',' or ']'")),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(c) if c.is_ascii_digit() => {
                let st = self.i;
                while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                if matches!(self.s.get(self.i), Some(b'.' | b'e' | b'E')) {
                    // fraction / exponent (format.json statistics): not needed as a number
                    while self.i < self.s.len()
                        && matches!(self.s[self.i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                    {
                        self.i += 1;
                    }
                    return Ok(Json::Other);
                }
                let t = std::str::from_utf8(&self.s[st..self.i]).unwrap();
                Ok(Json::Num(t.parse().map_err(|_| self.err("number"))?))
            }
            Some(_) => {
                // true / false / null / negative or float numbers
                let st = self.i;
                while self.i < self.s.len() && !matches!(self.s[self.i], b',' | b'}' | b']') {
                    self.i += 1;
                }
                Ok(match self.s[st..self.i].trim_ascii_end() {
                    b"true" => Json::Bool(true),
                    b"false" => Json::Bool(false),
                    b"null" => Json::Null,
                    _ => Json::Other,
                })
            }
            None => Err(self.err("unexpected end")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Malformed headers are errors, not panics.
    #[test]
    fn malformed_headers() {
        let d = std::env::temp_dir().join(format!("micrinf-st-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let open = |h: &str| {
            let mut f = (h.len() as u64).to_le_bytes().to_vec();
            f.extend(h.as_bytes());
            f.extend([0u8; 16]);
            let p = d.join("t.safetensors");
            std::fs::write(&p, f).unwrap();
            SafeTensors::open(&p).map(|s| s.tensors.len())
        };
        assert_eq!(open(r#"{"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}"#).unwrap(), 1);
        assert!(open(r#"{"a": {"dtype": "U8", "shape": [4], "data_offsets": [0]}}"#).is_err());
        assert!(open(r#"{"a": {"dtype": "U8", "shape": [4], "data_offsets": [8, 4]}}"#).is_err());
        assert!(open(r#"{"a\u12"#).is_err());
        assert!(matches!(parse_json(b"[null, 1.5, -2, true]", "t").unwrap(),
            Json::Arr(v) if matches!(v[..], [Json::Null, Json::Other, Json::Other, Json::Bool(true)])));
        let _ = std::fs::remove_dir_all(&d);
    }
}
