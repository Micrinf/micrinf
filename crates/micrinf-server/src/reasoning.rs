//! Reasoning re-injection. The chat template keeps the reasoning of earlier assistant turns in the prompt, but many
//! clients do not send `reasoning_content` (OpenAI) / `thinking` blocks back. The prompt then differs from what the
//! server generated from that assistant message on, so the prefix cache misses there (that part is prefilled again
//! every turn) and the model loses its earlier reasoning. The server remembers the reasoning of each reply it
//! generated, keyed by a hash of the reply's visible part (text with whitespace runs collapsed + tool calls with
//! their arguments as canonical JSON), and puts it back into assistant messages that arrive without reasoning.
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use serde_json::{Map, Value};

/// Replies remembered (least recently stored dropped first).
const CAPACITY: usize = 256;

#[derive(Default)]
pub struct ReasoningCache {
    map: HashMap<u64, String>,
    order: VecDeque<u64>,
}

/// JSON with object keys sorted (a JSON-string argument is parsed first).
fn canonical(v: &Value) -> String {
    fn sort(v: &Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sort(&o[k]))).collect::<Map<_, _>>())
            }
            Value::Array(a) => Value::Array(a.iter().map(sort).collect()),
            x => x.clone(),
        }
    }
    match v {
        Value::String(s) => {
            serde_json::from_str::<Value>(s).map(|p| sort(&p).to_string()).unwrap_or_else(|_| s.clone())
        }
        x => sort(x).to_string(),
    }
}

/// Key of an assistant reply: its text and its tool calls (name, arguments).
pub fn key<'a>(content: &str, calls: impl IntoIterator<Item = (&'a str, &'a Value)>) -> u64 {
    let mut h = DefaultHasher::new();
    content.split_whitespace().for_each(|w| w.hash(&mut h));
    for (name, args) in calls {
        ("call", name, canonical(args)).hash(&mut h);
    }
    h.finish()
}

/// Key of a template message (`{role: assistant, content, tool_calls: [{function: {name, arguments}}]}`).
fn message_key(m: &Value) -> u64 {
    let calls = m.get("tool_calls").and_then(|c| c.as_array());
    let calls = calls.into_iter().flatten().map(|c| {
        let f = &c["function"];
        (f["name"].as_str().unwrap_or(""), &f["arguments"])
    });
    key(m.get("content").and_then(|c| c.as_str()).unwrap_or(""), calls)
}

impl ReasoningCache {
    pub fn put(&mut self, key: u64, reasoning: &str) {
        if reasoning.trim().is_empty() {
            return;
        }
        if self.map.insert(key, reasoning.to_string()).is_none() {
            self.order.push_back(key);
            if self.order.len() > CAPACITY {
                let old = self.order.pop_front().unwrap();
                self.map.remove(&old);
            }
        }
    }

    /// Puts the remembered reasoning into the assistant messages that have none; returns how many.
    pub fn fill(&self, messages: &mut [Value]) -> usize {
        let mut n = 0;
        for m in messages.iter_mut().filter(|m| m["role"] == "assistant") {
            let has = m.get("reasoning_content").and_then(|r| r.as_str()).is_some_and(|r| !r.trim().is_empty());
            if has {
                continue;
            }
            if let Some(r) = self.map.get(&message_key(m)) {
                m["reasoning_content"] = Value::String(r.clone());
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fills_only_matching_replies_without_reasoning() {
        let mut c = ReasoningCache::default();
        let args = json!({"command": "ls", "timeout": 5});
        c.put(key("Let me check.", [("Bash", &args)]), "I should list the files.");
        c.put(key("Hello!\n\nBye.", []), "greeting");
        let mut msgs = vec![
            json!({"role": "user", "content": "hi"}),
            // arguments as the client echoes them (a JSON string, other key order), whitespace differences
            json!({"role": "assistant", "content": " Let me check. ",
                   "tool_calls": [{"function": {"name": "Bash", "arguments": "{\"timeout\": 5, \"command\": \"ls\"}"}}]}),
            json!({"role": "assistant", "content": "Hello! Bye."}),
            json!({"role": "assistant", "content": "Hello! Bye.", "reasoning_content": "kept"}),
            json!({"role": "assistant", "content": "Something else"}),
        ];
        assert_eq!(c.fill(&mut msgs), 2);
        assert_eq!(msgs[1]["reasoning_content"], "I should list the files.");
        assert_eq!(msgs[2]["reasoning_content"], "greeting");
        assert_eq!(msgs[3]["reasoning_content"], "kept");
        assert!(msgs[4].get("reasoning_content").is_none());
    }

    #[test]
    fn evicts_oldest() {
        let mut c = ReasoningCache::default();
        for i in 0..CAPACITY + 1 {
            c.put(key(&format!("r{i}"), []), "x");
        }
        assert_eq!(c.map.len(), CAPACITY);
        assert!(!c.map.contains_key(&key("r0", [])));
    }
}
