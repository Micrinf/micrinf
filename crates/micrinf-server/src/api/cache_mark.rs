//! The `cache_control` mark of a chat-completions message: the end of the marked message is a checkpoint position.
//!
//! A client that knows where its prompts stop being the same (the app: the list of documents, which every new chat
//! starts with) marks that message with `"cache_control": {"type": "ephemeral"}`. The server takes a checkpoint at the
//! end of it (= the start of the next message) whatever `--checkpoint-min-tokens` says, so a new chat that starts
//! with the same messages reads only what follows. At most one per request: the last mark. Only this endpoint reads
//! marks; the Anthropic endpoint's clients send many and they are ignored there.

use serde_json::Value;

use crate::api::server::Prepared;
use crate::text::{template::ChatTemplate, tokenizer::Tok};

/// Where the marked message ends, as what follows it: how many messages come after it and the role of the next
/// (`assistant` when none: the generation prompt).
#[derive(Debug, Clone, PartialEq)]
pub struct Mark {
    pub after: usize,
    pub next_role: String,
}

fn marked(m: &Value) -> bool {
    let is_mark =
        |c: &Value| c.get("cache_control").and_then(|c| c.get("type")).and_then(|t| t.as_str()) == Some("ephemeral");
    is_mark(m) || m.get("content").and_then(|c| c.as_array()).is_some_and(|parts| parts.iter().any(is_mark))
}

/// The last marked message of `body`, when its end can be told from the tokens: the messages after it are user or
/// assistant messages (tool results are merged into one turn by the template, so they do not count one by one) and
/// the last message is not continued.
pub fn find(body: &Value) -> Option<Mark> {
    let msgs = body.get("messages")?.as_array()?;
    if body.get("continue_final_message").and_then(|c| c.as_bool()).unwrap_or(false) {
        return None;
    }
    let k = msgs.iter().rposition(marked)?;
    let role = |m: &Value| m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_string();
    let rest = &msgs[k + 1..];
    if rest.iter().any(|m| !matches!(role(m).as_str(), "user" | "assistant")) {
        return None;
    }
    if !matches!(role(&msgs[k]).as_str(), "user" | "assistant") {
        return None;
    }
    let next_role = rest.first().map(role).unwrap_or_else(|| "assistant".into());
    Some(Mark { after: rest.len(), next_role })
}

/// The position of the mark in `ids`: the start (`boundary` token) of the message after the marked one, counted from
/// the end. None unless the token after it is the role's (`role_first`: the first token of the next message's role),
/// so a message that holds the boundary token as text does not move it.
pub fn position(ids: &[u32], boundary: u32, role_first: u32, mark: &Mark) -> Option<usize> {
    let p = ids.iter().enumerate().rev().filter(|(_, &t)| t == boundary).map(|(i, _)| i).nth(mark.after)?;
    (p > 0 && ids.get(p + 1) == Some(&role_first)).then_some(p)
}

/// The token position of the mark in the prompt of `prepared`. A model whose messages are one boundary token each
/// (`Dialect::marks_messages`, Qwen4) counts them from the end ([`position`]). For another (Muse Glimmer writes an assistant
/// message as several) the messages up to the marked one are rendered alone, and their tokens are the start of the prompt
/// when the text is: the position is where they end. None when they are not (a template that changes what comes before
/// with what comes after), so a mark is lost and never wrong.
pub fn locate(tpl: &ChatTemplate, tok: &Tok, prepared: &Prepared, mark: &Mark) -> Option<usize> {
    let dialect = tpl.dialect();
    if dialect.marks_messages() {
        let boundary = dialect.boundary(tok)?;
        let role = tok.encode(&mark.next_role).ok()?.first().copied()?;
        return position(&prepared.ids, boundary, role, mark);
    }
    let m = &prepared.mapped;
    let upto = m.messages.len().checked_sub(mark.after + 1)? + 1;
    let tools = Value::Array(m.tools.clone());
    let head = tpl.render(&Value::Array(m.messages[..upto].to_vec()), Some(&tools), Some(&m.effort), false).ok()?;
    let mut ids = tok.encode(&head).ok()?;
    // (the pictures of the messages up to the mark are the first ones of the prompt: their pads grow like the prompt's)
    if let Some(tokens) = dialect.image_tokens().filter(|_| !prepared.images.is_empty()) {
        let n = ids.iter().filter(|&&i| i == tokens.pad).count();
        ids = crate::vision::prompt::expand_pads(&ids, prepared.images.get(..n)?, tokens).ok()?;
    }
    (!ids.is_empty() && ids.len() < prepared.ids.len() && prepared.ids.starts_with(&ids)).then_some(ids.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_last_mark_counts_and_what_follows_it_is_counted() {
        let body = json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "list", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "q2"},
        ]});
        assert_eq!(find(&body), Some(Mark { after: 2, next_role: "assistant".into() }));
        let last = json!({"messages": [{"role": "user", "content": "x", "cache_control": {"type": "ephemeral"}}]});
        assert_eq!(find(&last), Some(Mark { after: 0, next_role: "assistant".into() }));
    }

    #[test]
    fn no_mark_or_a_mark_that_cannot_be_told_from_the_tokens_is_nothing() {
        assert_eq!(find(&json!({"messages": [{"role": "user", "content": "x"}]})), None);
        // another type is not a mark
        let other = json!({"messages": [{"role": "user", "content": "x", "cache_control": {"type": "persistent"}}]});
        assert_eq!(find(&other), None);
        // tool results after the mark are merged into one turn by the template
        let tool = json!({"messages": [
            {"role": "user", "content": "x", "cache_control": {"type": "ephemeral"}},
            {"role": "assistant", "content": ""}, {"role": "tool", "content": "r"}]});
        assert_eq!(find(&tool), None);
        // a continued last message has no generation prompt
        let cont = json!({"continue_final_message": true, "messages": [
            {"role": "user", "content": "x", "cache_control": {"type": "ephemeral"}}]});
        assert_eq!(find(&cont), None);
    }

    #[test]
    fn the_position_is_counted_from_the_end_and_checked_against_the_role() {
        // boundary 9, role tokens 1 (user) and 2 (assistant)
        let ids = [9, 0, 0, 9, 1, 5, 5, 9, 1, 5, 9, 2];
        let m = |after, role: &str| Mark { after, next_role: role.into() };
        assert_eq!(position(&ids, 9, 2, &m(0, "assistant")), Some(10));
        assert_eq!(position(&ids, 9, 1, &m(1, "user")), Some(7));
        assert_eq!(position(&ids, 9, 1, &m(2, "user")), Some(3));
        // the role does not match (a boundary inside a message's text, or fewer messages than counted)
        assert_eq!(position(&ids, 9, 2, &m(1, "assistant")), None);
        assert_eq!(position(&ids, 9, 1, &m(9, "user")), None);
        // the very first token is no position
        assert_eq!(position(&ids, 9, 0, &m(3, "user")), None);
    }
}
