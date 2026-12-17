//! Anthropic Messages request -> chat-template inputs (messages, tools, reasoning effort).
//!
//! Requests are handled as loose `serde_json::Value`s: Claude Code adds fields release by release
//! (context_management, output_config, cache_control, defer_loading, strict, metadata, ...), so anything we
//! do not use is ignored rather than rejected.
use std::collections::HashMap;

use serde_json::{json, Map, Value};

/// What the chat template needs, plus what output parsing needs (tool input schemas).
#[derive(Debug, Clone)]
pub struct Mapped {
    /// Template messages: {role: system|user|assistant|tool, content, reasoning_content?, tool_calls?, tool_call_id?}
    pub messages: Vec<Value>,
    /// Template tools: [{type: "function", function: {name, description?, parameters}}]
    pub tools: Vec<Value>,
    /// xhigh | high | low | off
    pub effort: String,
    /// the request's own effort when the server replaced it (`crate::api::server::pin_effort`)
    pub requested_effort: Option<String>,
    /// tool name -> input_schema (to type tool-call parameter values)
    pub tool_schemas: HashMap<String, Value>,
    /// Tools without input_schema (server tools such as web_search) that we cannot offer to the model.
    pub skipped_tools: Vec<String>,
    /// Trailing assistant message (Anthropic "prefill"): rendered after the generation prompt, and the model
    /// continues from it. (reasoning, text)
    pub prefill: Option<(String, String)>,
}

#[derive(Debug)]
pub struct MapError(pub String);

impl std::fmt::Display for MapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Separator used when several text blocks are merged into one template message.
const JOIN: &str = "\n\n";

/// Claude Code's per-request attribution line (changes every request; would break prefix reuse at token ~10).
const BILLING_HEADER: &str = "x-anthropic-billing-header";

/// Map an Anthropic Messages request (`body`) to the chat-template inputs.
///
/// * `system` (string or [text blocks]) and role "system"/"developer" entries inside `messages` -> system
///   messages. The `x-anthropic-billing-header: ...` text block Claude Code may add is dropped.
/// * user content: string, or blocks walked in order: `text` blocks are merged (joined by a blank line) into
///   one user message; each `tool_result` flushes the pending text and becomes a role "tool" message with
///   tool_call_id = tool_use_id and content = its string / text blocks (images -> "[image omitted]"; an empty
///   error result -> "Error"); `image` / `document` blocks become "[image omitted]" / "[document omitted]".
/// * assistant content: string, or blocks: `thinking` -> reasoning_content, `redacted_thinking` -> dropped,
///   `text` -> content, `tool_use` -> tool_calls [{id, type: function, function: {name, arguments: input}}];
///   server-side blocks (server_tool_use, web_search_tool_result, ...) are dropped.
///   A trailing assistant message is an Anthropic prefill: returned separately in `prefill`.
/// * tools: {name, description, input_schema} -> {type: function, function: {name, description, parameters}};
///   tools without input_schema (server tools like web_search) are skipped and listed in `skipped_tools`.
/// * effort: thinking.type "disabled" -> off; else output_config.effort low -> low, medium/high -> high,
///   xhigh, max; else thinking adaptive/enabled -> high (template default); no thinking field at
///   all -> `default_effort`.
pub fn map_request(body: &Value, default_effort: &str) -> Result<Mapped, MapError> {
    let mut messages: Vec<Value> = Vec::new();

    // ---- system ----
    if let Some(sys) = body.get("system") {
        let text = system_text(sys)?;
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }

    // ---- messages ----
    let msgs = body
        .get("messages")
        .and_then(|m| m.as_array())
        .ok_or_else(|| MapError("messages: field required (array)".into()))?;
    let mut prefill = None;
    for (i, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let content = m.get("content").unwrap_or(&Value::Null);
        match role {
            "system" | "developer" => {
                let text = system_text(content)?;
                messages.push(json!({"role": "system", "content": text}));
            }
            "user" => map_user(content, &mut messages)?,
            "assistant" => {
                let a = map_assistant(content)?;
                let is_last = i + 1 == msgs.len();
                if is_last && a.get("tool_calls").is_none() {
                    let reasoning = a.get("reasoning_content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let text = a["content"].as_str().unwrap_or("").to_string();
                    if !reasoning.is_empty() || !text.is_empty() {
                        prefill = Some((reasoning, text));
                    }
                } else {
                    messages.push(a);
                }
            }
            other => return Err(MapError(format!("messages.{i}.role: unexpected role {other:?}"))),
        }
    }

    // ---- tools ----
    let mut tools = Vec::new();
    let mut tool_schemas = HashMap::new();
    let mut skipped_tools = Vec::new();
    for t in body.get("tools").and_then(|t| t.as_array()).into_iter().flatten() {
        let name = t.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
        match t.get("input_schema") {
            Some(schema) if !name.is_empty() => {
                let mut f = Map::new();
                f.insert("name".into(), Value::String(name.clone()));
                if let Some(d) = t.get("description").filter(|d| !d.is_null()) {
                    f.insert("description".into(), d.clone());
                }
                f.insert("parameters".into(), schema.clone());
                tools.push(json!({"type": "function", "function": Value::Object(f)}));
                tool_schemas.insert(name, schema.clone());
            }
            _ => {
                let kind = t.get("type").and_then(|v| v.as_str()).unwrap_or("?");
                skipped_tools.push(if name.is_empty() { kind.to_string() } else { format!("{name} ({kind})") });
            }
        }
    }

    Ok(Mapped {
        messages,
        tools,
        effort: map_effort(body, default_effort),
        requested_effort: None,
        tool_schemas,
        skipped_tools,
        prefill,
    })
}

/// Reasoning effort for the template (see `map_request`).
pub fn map_effort(body: &Value, default_effort: &str) -> String {
    let thinking_type = body.get("thinking").and_then(|t| t.get("type")).and_then(|t| t.as_str());
    if thinking_type == Some("disabled") {
        return "off".into();
    }
    let effort = body.get("output_config").and_then(|o| o.get("effort")).and_then(|e| e.as_str());
    match effort {
        Some("low") => return "low".into(),
        Some("medium") | Some("high") => return "high".into(),
        Some("xhigh") => return "xhigh".into(),
        Some("max") => return "max".into(),
        _ => {}
    }
    match thinking_type {
        Some(_) => "high".into(), // adaptive / enabled (any budget): template default
        None => default_effort.into(),
    }
}

/// `system`: string, or array of text blocks (joined by a blank line), billing-header block dropped.
fn system_text(v: &Value) -> Result<String, MapError> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let parts: Vec<String> = blocks
                .iter()
                .filter_map(|b| match b {
                    Value::String(s) => Some(s.clone()),
                    _ => b.get("text").and_then(|t| t.as_str()).map(str::to_string),
                })
                .filter(|t| !t.starts_with(BILLING_HEADER))
                .collect();
            Ok(parts.join(JOIN))
        }
        _ => Err(MapError("system: expected a string or an array of text blocks".into())),
    }
}

fn placeholder(block_type: &str) -> Option<&'static str> {
    match block_type {
        "image" => Some("[image omitted]"),
        "document" => Some("[document omitted]"),
        _ => None,
    }
}

/// Text of a block list (text blocks + placeholders), or of a plain string.
fn blocks_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            let parts: Vec<String> = blocks
                .iter()
                .filter_map(|b| {
                    if let Value::String(s) = b {
                        return Some(s.clone());
                    }
                    let ty = b.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                    if let Some(p) = placeholder(ty) {
                        return Some(p.to_string());
                    }
                    b.get("text").and_then(|t| t.as_str()).map(str::to_string)
                })
                .collect();
            parts.join(JOIN)
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn map_user(content: &Value, out: &mut Vec<Value>) -> Result<(), MapError> {
    let blocks = match content {
        Value::Array(b) => b,
        _ => {
            out.push(json!({"role": "user", "content": blocks_text(content)}));
            return Ok(());
        }
    };
    let mut pending: Vec<String> = Vec::new();
    let flush = |pending: &mut Vec<String>, out: &mut Vec<Value>| {
        if !pending.is_empty() {
            out.push(json!({"role": "user", "content": pending.join(JOIN)}));
            pending.clear();
        }
    };
    for b in blocks {
        if let Value::String(s) = b {
            pending.push(s.clone());
            continue;
        }
        let ty = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ty {
            "tool_result" => {
                flush(&mut pending, out);
                let id = b.get("tool_use_id").cloned().unwrap_or(Value::Null);
                let mut text = blocks_text(b.get("content").unwrap_or(&Value::Null));
                if text.is_empty() && b.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false) {
                    text = "Error".into();
                }
                out.push(json!({"role": "tool", "tool_call_id": id, "content": text}));
            }
            _ => {
                if let Some(p) = placeholder(ty) {
                    pending.push(p.into());
                } else if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                    pending.push(t.to_string());
                }
                // other block types (search_result without text, container_upload, ...) are ignored
            }
        }
    }
    flush(&mut pending, out);
    Ok(())
}

fn map_assistant(content: &Value) -> Result<Value, MapError> {
    let mut msg = Map::new();
    msg.insert("role".into(), "assistant".into());
    let blocks = match content {
        Value::Array(b) => b,
        _ => {
            msg.insert("content".into(), blocks_text(content).into());
            return Ok(Value::Object(msg));
        }
    };
    let (mut reasoning, mut text, mut calls) = (Vec::<String>::new(), Vec::<String>::new(), Vec::<Value>::new());
    for b in blocks {
        if let Value::String(s) = b {
            text.push(s.clone());
            continue;
        }
        match b.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "thinking" => {
                if let Some(t) = b.get("thinking").and_then(|t| t.as_str()) {
                    reasoning.push(t.to_string());
                }
            }
            "text" => {
                if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                    text.push(t.to_string());
                }
            }
            "tool_use" => {
                let input = match b.get("input") {
                    Some(Value::Object(o)) => Value::Object(o.clone()),
                    Some(Value::Null) | None => json!({}),
                    // the template only accepts dict arguments
                    Some(other) => json!({"input": other}),
                };
                calls.push(json!({
                    "id": b.get("id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {"name": b.get("name").and_then(|n| n.as_str()).unwrap_or(""), "arguments": input},
                }));
            }
            _ => {} // redacted_thinking, server_tool_use, web_search_tool_result, ...: dropped
        }
    }
    msg.insert("content".into(), text.join(JOIN).into());
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".into(), reasoning.join(JOIN).into());
    }
    if !calls.is_empty() {
        msg.insert("tool_calls".into(), Value::Array(calls));
    }
    Ok(Value::Object(msg))
}

// ---- OpenAI chat completions -----------------------------------------------------------------------------

/// Text of OpenAI message content: a string, or parts (`text`; `image_url` / `input_audio` / `file` become
/// placeholders), joined by a blank line.
fn openai_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.clone()),
                _ => match p.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                    "text" | "input_text" => p.get("text").and_then(|t| t.as_str()).map(str::to_string),
                    "image_url" | "image" | "input_image" => Some("[image omitted]".into()),
                    "input_audio" => Some("[audio omitted]".into()),
                    "file" => Some("[document omitted]".into()),
                    _ => p.get("text").and_then(|t| t.as_str()).map(str::to_string),
                },
            })
            .collect::<Vec<_>>()
            .join(JOIN),
        other => other.to_string(),
    }
}

/// OpenAI `reasoning_effort` / `chat_template_kwargs` -> template effort.
pub fn map_openai_effort(body: &Value, default_effort: &str) -> String {
    let kw = body.get("chat_template_kwargs");
    if kw.and_then(|k| k.get("enable_thinking")).and_then(|e| e.as_bool()) == Some(false) {
        return "off".into();
    }
    let effort = body
        .get("reasoning_effort")
        .and_then(|e| e.as_str())
        .or_else(|| kw.and_then(|k| k.get("reasoning_effort")).and_then(|e| e.as_str()))
        .or_else(|| body.get("reasoning").and_then(|r| r.get("effort")).and_then(|e| e.as_str()));
    match effort {
        Some("none") | Some("minimal") | Some("off") => "off".into(),
        Some("low") => "low".into(),
        Some("medium") | Some("high") => "high".into(),
        Some("xhigh") => "xhigh".into(),
        Some("max") => "max".into(),
        // enable_thinking: true without an effort: the template default
        _ if kw.and_then(|k| k.get("enable_thinking")).and_then(|e| e.as_bool()) == Some(true) => "high".into(),
        _ => default_effort.into(),
    }
}

/// Map an OpenAI chat-completions request to the chat-template inputs.
///
/// * `system` / `developer` -> system; `user` -> user (content string or parts); `tool` (and legacy
///   `function`) -> tool with `tool_call_id`.
/// * `assistant`: `content` (may be null), `reasoning_content` (or `reasoning`), `tool_calls` with JSON-string
///   `arguments` parsed into the dict the template expects (a non-object is wrapped as `{"input": ...}`).
///   A trailing assistant message is only continued (prefill) with `continue_final_message: true`.
/// * `tools`: `[{type: function, function: {name, description, parameters}}]` (other tool types are skipped).
/// * effort: `reasoning_effort` none|minimal -> off, low, medium|high -> high, xhigh|max; or
///   `chat_template_kwargs.enable_thinking: false` -> off, `true` (without an effort) -> high; default
///   `default_effort`.
pub fn map_openai(body: &Value, default_effort: &str) -> Result<Mapped, MapError> {
    let msgs = body
        .get("messages")
        .and_then(|m| m.as_array())
        .ok_or_else(|| MapError("messages: field required (array)".into()))?;
    if msgs.is_empty() {
        return Err(MapError("messages: at least one message is required".into()));
    }
    let continue_final = body.get("continue_final_message").and_then(|c| c.as_bool()).unwrap_or(false);
    let mut messages = Vec::new();
    let mut prefill = None;
    for (i, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let content = m.get("content").unwrap_or(&Value::Null);
        match role {
            "system" | "developer" => messages.push(json!({"role": "system", "content": openai_text(content)})),
            "user" => messages.push(json!({"role": "user", "content": openai_text(content)})),
            "tool" | "function" => {
                let id = m.get("tool_call_id").or_else(|| m.get("name")).cloned().unwrap_or(Value::Null);
                messages.push(json!({"role": "tool", "tool_call_id": id, "content": openai_text(content)}));
            }
            "assistant" => {
                let mut a = Map::new();
                a.insert("role".into(), "assistant".into());
                a.insert("content".into(), openai_text(content).into());
                let reasoning = m
                    .get("reasoning_content")
                    .and_then(|r| r.as_str())
                    .or_else(|| m.get("reasoning").and_then(|r| r.as_str()))
                    .unwrap_or("");
                if !reasoning.is_empty() {
                    a.insert("reasoning_content".into(), reasoning.into());
                }
                let mut calls = vec![];
                for (j, c) in m.get("tool_calls").and_then(|c| c.as_array()).into_iter().flatten().enumerate() {
                    let f = c.get("function").unwrap_or(&Value::Null);
                    let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let args = match f.get("arguments") {
                        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
                        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                            Ok(Value::Object(o)) => Value::Object(o),
                            Ok(other) => json!({"input": other}),
                            Err(_) => json!({"input": s}),
                        },
                        Some(Value::Object(o)) => Value::Object(o.clone()),
                        Some(Value::Null) | None => json!({}),
                        Some(other) => json!({"input": other}),
                    };
                    let id = c.get("id").cloned().unwrap_or_else(|| json!(format!("call_{i}_{j}")));
                    calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
                }
                if !calls.is_empty() {
                    a.insert("tool_calls".into(), Value::Array(calls));
                }
                let is_last = i + 1 == msgs.len();
                if is_last && continue_final && a.get("tool_calls").is_none() {
                    prefill = Some((reasoning.to_string(), a["content"].as_str().unwrap_or("").to_string()));
                } else {
                    messages.push(Value::Object(a));
                }
            }
            other => return Err(MapError(format!("messages.{i}.role: unexpected role {other:?}"))),
        }
    }
    let mut tools = Vec::new();
    let mut tool_schemas = HashMap::new();
    let mut skipped_tools = Vec::new();
    for t in body.get("tools").and_then(|t| t.as_array()).into_iter().flatten() {
        let f = t.get("function");
        let name = f.and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or("");
        if t.get("type").and_then(|v| v.as_str()).unwrap_or("function") != "function" || name.is_empty() {
            skipped_tools.push(t.get("type").and_then(|v| v.as_str()).unwrap_or("?").to_string());
            continue;
        }
        let f = f.unwrap();
        let schema = f.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        let mut out = Map::new();
        out.insert("name".into(), name.into());
        if let Some(d) = f.get("description").filter(|d| !d.is_null()) {
            out.insert("description".into(), d.clone());
        }
        out.insert("parameters".into(), schema.clone());
        tools.push(json!({"type": "function", "function": Value::Object(out)}));
        tool_schemas.insert(name.to_string(), schema);
    }
    Ok(Mapped {
        messages,
        tools,
        effort: map_openai_effort(body, default_effort),
        requested_effort: None,
        tool_schemas,
        skipped_tools,
        prefill,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_claude_code_style_request() {
        let body = json!({
            "model": "claude-x", "max_tokens": 100, "stream": true,
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=1"},
                       {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": "Be good."}],
            "thinking": {"type": "adaptive"},
            "context_management": {"edits": []},
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}, "strict": true},
                      {"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "<system-reminder>r</system-reminder>"},
                                             {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
                                             {"type": "image", "source": {}}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "s"},
                    {"type": "redacted_thinking", "data": "xx"},
                    {"type": "text", "text": "Let me run it."},
                    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "a.txt"}]},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "", "is_error": true},
                    {"type": "text", "text": "continue"}]},
                {"role": "system", "content": "late system"}
            ]
        });
        let m = map_request(&body, "high").unwrap();
        assert_eq!(m.effort, "high");
        assert_eq!(m.skipped_tools, vec!["web_search (web_search_20250305)"]);
        assert_eq!(
            m.tools,
            vec![
                json!({"type": "function", "function": {"name": "Bash", "description": "run", "parameters": {"type": "object"}}})
            ]
        );
        assert_eq!(
            Value::Array(m.messages),
            json!([
                {"role": "system", "content": "You are Claude Code.\n\nBe good."},
                {"role": "user", "content": "<system-reminder>r</system-reminder>\n\nhi\n\n[image omitted]"},
                {"role": "assistant", "content": "Let me run it.", "reasoning_content": "hmm",
                 "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "Bash", "arguments": {"command": "ls"}}}]},
                {"role": "tool", "tool_call_id": "toolu_1", "content": "a.txt"},
                {"role": "tool", "tool_call_id": "toolu_2", "content": "Error"},
                {"role": "user", "content": "continue"},
                {"role": "system", "content": "late system"}
            ])
        );
    }

    #[test]
    fn effort_mapping() {
        let e = |v: Value| map_effort(&v, "low");
        assert_eq!(e(json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}})), "off");
        assert_eq!(e(json!({"output_config": {"effort": "low"}})), "low");
        assert_eq!(e(json!({"output_config": {"effort": "medium"}})), "high");
        assert_eq!(e(json!({"output_config": {"effort": "high"}})), "high");
        assert_eq!(e(json!({"output_config": {"effort": "max"}})), "max");
        assert_eq!(e(json!({"thinking": {"type": "enabled", "budget_tokens": 1024}})), "high");
        assert_eq!(e(json!({"thinking": {"type": "adaptive"}})), "high");
        assert_eq!(e(json!({})), "low");
    }

    #[test]
    fn maps_openai_request() {
        let body = json!({
            "model": "x", "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "w",
                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
                      {"type": "web_search"}],
            "messages": [
                {"role": "developer", "content": "Be terse."},
                {"role": "user", "content": [{"type": "text", "text": "weather?"}, {"type": "image_url", "image_url": {"url": "x"}}]},
                {"role": "assistant", "content": null, "reasoning_content": "need tool",
                 "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Seoul\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                {"role": "assistant", "content": "Sunny."}
            ]
        });
        let m = map_openai(&body, "high").unwrap();
        assert_eq!(m.effort, "low");
        assert_eq!(m.skipped_tools, vec!["web_search"]);
        assert_eq!(m.tools[0]["function"]["name"], "get_weather");
        assert!(m.tool_schemas.contains_key("get_weather"));
        assert!(m.prefill.is_none());
        assert_eq!(
            Value::Array(m.messages),
            json!([
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "weather?\n\n[image omitted]"},
                {"role": "assistant", "content": "", "reasoning_content": "need tool",
                 "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Seoul"}}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                {"role": "assistant", "content": "Sunny."}
            ])
        );
        let e = |v: Value| map_openai_effort(&v, "high");
        assert_eq!(e(json!({"reasoning_effort": "none"})), "off");
        assert_eq!(e(json!({"reasoning_effort": "medium"})), "high");
        assert_eq!(e(json!({"chat_template_kwargs": {"enable_thinking": false}})), "off");
        assert_eq!(e(json!({"chat_template_kwargs": {"enable_thinking": true}})), "high");
        assert_eq!(e(json!({})), "high");
        let p = map_openai(&json!({"continue_final_message": true, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}]}), "off").unwrap();
        assert_eq!(p.prefill, Some((String::new(), "A".into())));
        assert!(map_openai(&json!({"messages": []}), "off").is_err());
        // a null reasoning_content does not hide `reasoning`
        let msgs = json!({"messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "A", "reasoning_content": null, "reasoning": "r"},
            {"role": "user", "content": "q2"}]});
        assert_eq!(map_openai(&msgs, "high").unwrap().messages[1]["reasoning_content"], "r");
    }

    #[test]
    fn trailing_assistant_is_prefill() {
        let body =
            json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer is"}]});
        let m = map_request(&body, "high").unwrap();
        assert_eq!(m.messages.len(), 1);
        assert_eq!(m.prefill, Some((String::new(), "The answer is".into())));
    }
}
