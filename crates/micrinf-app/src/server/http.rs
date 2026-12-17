//! A minimal HTTP/1.1 client for the local server (plain TCP to 127.0.0.1, no TLS): JSON requests and a
//! line-by-line reader for streamed (chunked) responses. Keeping it here avoids an async runtime and an HTTP
//! crate in the app.
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::Value;

/// `http://host:port` -> ("host", port).
pub fn host_port(base: &str) -> io::Result<(String, u16)> {
    let rest =
        base.trim_end_matches('/').strip_prefix("http://").ok_or_else(|| bad(format!("not an http:// URL: {base}")))?;
    let hostport = rest.split('/').next().unwrap_or(rest);
    match hostport.rsplit_once(':') {
        Some((h, p)) => {
            Ok((h.trim_matches(['[', ']']).to_string(), p.parse().map_err(|_| bad(format!("bad port in {base}")))?))
        }
        None => Ok((hostport.to_string(), 80)),
    }
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// An open response: the status, the headers (names in lowercase) and the body reader (chunked encoding already
/// decoded).
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Box<dyn BufRead + Send>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    pub fn read_all(mut self) -> io::Result<String> {
        let mut s = String::new();
        self.body.read_to_string(&mut s)?;
        Ok(s)
    }
}

/// Send one request (`headers`: extra headers). `timeout` bounds connecting and each read (None = reads may block
/// forever, for streams). Returns the response and a clone of the socket (shut it down to abort the request from
/// another thread).
#[allow(clippy::too_many_arguments)]
pub fn request(
    base: &str,
    method: &str,
    path: &str,
    api_key: Option<&str>,
    headers: &[(&str, &str)],
    body: Option<&Value>,
    connect_timeout: Duration,
    read_timeout: Option<Duration>,
) -> io::Result<(Response, TcpStream)> {
    let (host, port) = host_port(base)?;
    let addr = (host.as_str(), port).to_socket_addrs()?.next().ok_or_else(|| bad(format!("cannot resolve {host}")))?;
    let mut s = TcpStream::connect_timeout(&addr, connect_timeout)?;
    s.set_nodelay(true)?;
    s.set_read_timeout(read_timeout)?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    let req = encode(method, path, &format!("{host}:{port}"), api_key, headers, body);
    s.write_all(req.as_bytes())?;
    let handle = s.try_clone()?;
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| bad(format!("bad status line {line:?}")))?;
    let mut headers = vec![];
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let l = line.trim_end();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let get = |k: &str| headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.to_ascii_lowercase());
    let body: Box<dyn BufRead + Send> = if get("transfer-encoding").is_some_and(|v| v.contains("chunked")) {
        Box::new(BufReader::new(Chunked { inner: r, left: 0, done: false }))
    } else if let Some(n) = get("content-length").and_then(|v| v.parse::<u64>().ok()) {
        Box::new(BufReader::new(r.take(n)))
    } else {
        Box::new(r)
    };
    Ok((Response { status, headers, body }, handle))
}

/// The request's bytes. The server names the client from `User-Agent: micrinf-app` (its status shows "app").
fn encode(
    method: &str,
    path: &str,
    host: &str,
    api_key: Option<&str>,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> String {
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: micrinf-app\r\nConnection: close\r\nAccept: */*\r\n"
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", payload.len()));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    req
}

/// GET or POST with a JSON answer (short timeouts; for status / shutdown).
pub fn json(
    base: &str,
    method: &str,
    path: &str,
    api_key: Option<&str>,
    body: Option<&Value>,
    timeout: Duration,
) -> io::Result<(u16, Value)> {
    let (resp, _) = request(base, method, path, api_key, &[], body, timeout, Some(timeout))?;
    let status = resp.status;
    let text = resp.read_all()?;
    Ok((status, serde_json::from_str(&text).unwrap_or(Value::String(text))))
}

/// Abort a request started with [`request`] (the reading thread gets an error or EOF).
pub fn abort(s: &TcpStream) {
    let _ = s.shutdown(Shutdown::Both);
}

/// `Transfer-Encoding: chunked` decoder.
struct Chunked<R: BufRead> {
    inner: R,
    left: u64,
    done: bool,
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut line = String::new();
            if self.inner.read_line(&mut line)? == 0 {
                self.done = true;
                return Ok(0);
            }
            if line.trim().is_empty() {
                // the CRLF after the previous chunk's data
                line.clear();
                if self.inner.read_line(&mut line)? == 0 {
                    self.done = true;
                    return Ok(0);
                }
            }
            let size = line.trim().split(';').next().unwrap_or("");
            self.left = u64::from_str_radix(size, 16).map_err(|_| bad(format!("bad chunk size {line:?}")))?;
            if self.left == 0 {
                self.done = true;
                return Ok(0);
            }
        }
        let want = buf.len().min(self.left as usize);
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "connection closed inside a chunk"));
        }
        self.left -= n as u64;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_base_urls() {
        assert_eq!(host_port("http://127.0.0.1:8484").unwrap(), ("127.0.0.1".into(), 8484));
        assert_eq!(host_port("http://localhost:9/").unwrap(), ("localhost".into(), 9));
        assert!(host_port("https://x").is_err());
    }

    #[test]
    fn encodes_requests() {
        let body = serde_json::json!({"a": 1});
        let r = encode(
            "POST",
            "/v1/chat/completions",
            "127.0.0.1:8484",
            Some("k"),
            &[("x-micrinf-priority", "interactive")],
            Some(&body),
        );
        assert_eq!(
            r,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8484\r\nUser-Agent: micrinf-app\r\nConnection: close\r\n\
             Accept: */*\r\nAuthorization: Bearer k\r\nx-micrinf-priority: interactive\r\nContent-Type: application/json\r\n\
             Content-Length: 7\r\n\r\n{\"a\":1}"
        );
        assert!(encode("GET", "/x", "h:1", None, &[], None).ends_with("Accept: */*\r\n\r\n"));
    }

    #[test]
    fn decodes_chunks() {
        let raw = b"5\r\nhello\r\n7\r\n, world\r\n0\r\n\r\n";
        let mut c = Chunked { inner: BufReader::new(&raw[..]), left: 0, done: false };
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        assert_eq!(s, "hello, world");
    }
}
