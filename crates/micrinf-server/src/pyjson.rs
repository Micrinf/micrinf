//! Python `jinja2` `tojson` emulation for minijinja values.
//!
//! The reference renderer (the Python reference renderer) uses a plain `jinja2.Environment`, whose `tojson` is
//! `htmlsafe_json_dumps(value, sort_keys=True)`: `json.dumps` with its defaults (ensure_ascii=True,
//! separators ", " / ": "), keys sorted, then `<`, `>`, `&`, `'` replaced by `<` .. `'`.
//! Floats use Python's `repr` (shortest round trip, exponent form outside 1e-4 <= |x| < 1e16).
use minijinja::value::{Value, ValueKind};
use minijinja::{Error, ErrorKind};

/// `value | tojson` exactly as jinja2 renders it.
pub fn tojson(value: &Value) -> Result<String, Error> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(v: &Value, out: &mut String) -> Result<(), Error> {
    match v.kind() {
        ValueKind::None | ValueKind::Undefined => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if v.is_integer() {
                out.push_str(&v.to_string());
            } else {
                let f = f64::try_from(v.clone())?;
                out.push_str(&py_float_repr(f));
            }
        }
        ValueKind::String => write_str(v.as_str().unwrap_or_default(), out),
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            // Python sorts str keys by code point == UTF-8 byte order.
            let mut skeys = Vec::with_capacity(keys.len());
            for k in keys.drain(..) {
                let ks = match k.as_str() {
                    Some(s) => s.to_string(),
                    None => {
                        // json.dumps converts int/float/bool/None keys to strings
                        let mut s = String::new();
                        write_value(&k, &mut s)?;
                        s.trim_matches('"').to_string()
                    }
                };
                skeys.push((ks, k));
            }
            skeys.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (ks, k)) in skeys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(ks, out);
                out.push_str(": ");
                write_value(&v.get_item(k)?, out)?;
            }
            out.push('}');
        }
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, item) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(&item, out)?;
            }
            out.push(']');
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Object of type {} is not JSON serializable", v.kind()),
            ))
        }
    }
    Ok(())
}

/// json.dumps(ensure_ascii=True) string escaping + jinja2's html-safe replacements.
pub fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            ' '..='~' => out.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
        }
    }
    out.push('"');
}

/// Python `repr(float)`.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits: "-1.2345e-7"
    let s = format!("{:e}", f);
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // position of the decimal point relative to the digit string
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-decpt) as usize));
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        out.push_str(&"0".repeat(decpt as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// Python `str.isspace()` for one char (Rust's White_Space plus the C0 separators U+001C..U+001F).
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        for (f, want) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (100.0, "100.0"),
            (1e-7, "1e-07"),
            (1.5e-7, "1.5e-07"),
            (1e20, "1e+20"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123456789012345.6, "123456789012345.6"),
            (-2.5, "-2.5"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (1e100, "1e+100"),
            (0.1, "0.1"),
            (1.0 / 3.0, "0.3333333333333333"),
        ] {
            assert_eq!(py_float_repr(f), want, "{f}");
        }
    }

    #[test]
    fn string_escapes() {
        let mut s = String::new();
        write_str("a<b>&'\"\\\n\u{1}é😀\u{7f}", &mut s);
        // python: json.dumps(...) then jinja2's html-safe replacements of < > & '
        let want = [
            "\"a",
            "\\u003c",
            "b",
            "\\u003e",
            "\\u0026",
            "\\u0027",
            "\\\"",
            "\\\\",
            "\\n",
            "\\u0001",
            "\\u00e9",
            "\\ud83d\\ude00",
            "\\u007f\"",
        ]
        .concat();
        assert_eq!(s, want);
    }
}
