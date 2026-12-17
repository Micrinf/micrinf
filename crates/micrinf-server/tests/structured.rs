//! Structured outputs on the real tokenizer (no model): the llguidance masks admit a schema-valid answer token by
//! token (after `</think>` when thinking), reject what the schema forbids, end with EOS, and cost little per token.
mod common;

use std::time::Instant;

use micrinf_server::text::structured::Grammars;
use micrinf_server::text::tokenizer::Tok;
use serde_json::json;

fn allowed(bits: &[u32], t: u32) -> bool {
    bits.get(t as usize / 32).is_some_and(|w| (w >> (t % 32)) & 1 == 1)
}

#[test]
fn masks_follow_the_schema() {
    let tok = Tok::load(&common::tokenizer_json()).unwrap();
    let t0 = Instant::now();
    let g = Grammars::new(&tok).unwrap();
    let build = t0.elapsed();
    let schema = json!({"type": "object", "properties": {
        "city": {"type": "string"}, "temps": {"type": "array", "items": {"type": "number"}}, "sunny": {"type": "boolean"}},
        "required": ["city", "temps", "sunny"], "additionalProperties": false});
    let eos = tok.token_id("<|im_end|>").unwrap();
    let think_end = tok.token_id("</think>").unwrap();

    // thinking first (free), then the answer
    let mut m = g.json_mask(&schema, true).unwrap();
    for t in tok.encode("Any text {at all}").unwrap() {
        assert!(m.allowed().is_none(), "thinking is not constrained");
        m.push(t);
    }
    m.push(think_end);
    let answer = "\n\n{\"city\": \"Seoul\", \"temps\": [3.5, -1, 12], \"sunny\": true}";
    let (mut steps, mut spent) = (0, std::time::Duration::ZERO);
    for t in tok.encode(answer).unwrap() {
        let t1 = Instant::now();
        let bits = m.allowed().unwrap().to_vec();
        spent += t1.elapsed();
        steps += 1;
        assert!(allowed(&bits, t), "{:?} rejected", tok.decode(&[t]));
        assert!(!allowed(&bits, think_end) && !allowed(&bits, tok.token_id("<tool_call>").unwrap()));
        m.push(t);
    }
    let bits = m.allowed().unwrap().to_vec();
    assert!(allowed(&bits, eos), "EOS once the value is complete");
    println!(
        "trie + factory {:.0} ms; mask {:.0} µs per token over {steps} tokens",
        build.as_secs_f64() * 1e3,
        spent.as_secs_f64() * 1e6 / steps as f64
    );

    // what the schema forbids
    let mut m = g.json_mask(&schema, false).unwrap();
    let bits = m.allowed().unwrap().to_vec();
    for bad in ["Sure", "[", "\"", "```"] {
        let t = tok.encode(bad).unwrap()[0];
        assert!(!allowed(&bits, t), "{bad:?} allowed at the start");
    }
    assert!(!allowed(&bits, eos));
    for t in tok.encode("{\"city\": \"x\", \"sunny\"").unwrap() {
        m.push(t);
    }
    assert!(
        m.allowed().is_some_and(|b| !allowed(b, tok.encode(":").unwrap()[0])),
        "properties out of order / temps missing"
    );
    assert!(g.json_mask(&json!({"type": 7}), false).is_err());
}
