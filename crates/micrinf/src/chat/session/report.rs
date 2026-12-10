//! Effort, Markdown export and the /stats text.

use super::*;

impl Session {
    pub fn set_effort(&mut self, effort: &str) -> Result<(), String> {
        if !EFFORTS.contains(&effort) {
            return Err(format!("effort must be one of {}", EFFORTS.join(", ")));
        }
        self.cfg.effort = effort.to_string();
        Ok(())
    }

    /// Markdown export of the conversation (thinking in <details> blocks).
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("# Chat with {}\n\n", self.cfg.model_id));
        s.push_str(&format!("- effort: {}\n- sampling: {}\n", self.cfg.effort, self.cfg.sampling_text()));
        if let Some(sys) = self.cfg.system.as_deref().filter(|s| !s.is_empty()) {
            s.push_str(&format!("\n## System\n\n{sys}\n"));
        }
        for m in &self.messages {
            match m.role {
                Role::User if m.compact => s.push_str("\n## User\n\n/compact\n"),
                Role::User => s.push_str(&format!("\n## User\n\n{}\n", m.text)),
                Role::Assistant => {
                    s.push_str("\n## Assistant\n\n");
                    if !m.reasoning.trim().is_empty() {
                        s.push_str(&format!(
                            "<details><summary>Thinking ({} tokens, {})</summary>\n\n{}\n\n</details>\n\n",
                            m.thinking_tokens,
                            fmt_secs(m.thinking_s),
                            m.reasoning.trim()
                        ));
                    }
                    for b in &m.blocks {
                        match b {
                            Block::Text(t) => s.push_str(&format!("{t}\n\n")),
                            Block::ToolCall { name, input } => s.push_str(&format!(
                                "```tool_call\n{name} {}\n```\n\n",
                                serde_json::to_string_pretty(input).unwrap_or_default()
                            )),
                            Block::IncompleteToolCall(raw) => {
                                s.push_str(&format!("```tool_call (incomplete)\n{}\n```\n\n", raw.trim()))
                            }
                        }
                    }
                    if m.interrupted {
                        s.push_str("*[interrupted]*\n\n");
                    }
                    if m.truncated {
                        s.push_str("*[max tokens reached]*\n\n");
                    }
                    if let Some(st) = &m.stats {
                        s.push_str(&format!("<sub>{}</sub>\n", stats_line(st)));
                    }
                }
                Role::Summary => s.push_str(&format!("\n## Summary (conversation compacted)\n\n{}\n", m.text)),
                Role::Notice | Role::Error => {}
            }
        }
        s
    }

    /// Linux: the hardware and load plan of the CUDA engine (`hardware` / `plan` as in `/engine/v1/status`), the
    /// in-process engine's or the attached server's.
    #[cfg(not(target_os = "macos"))]
    fn engine_info(&self) -> Option<serde_json::Value> {
        match self.client.as_ref()? {
            Client::Local(_) => Some(micrinf_engine::hw::info()),
            Client::Remote(r) => {
                let st = r.status().ok()?;
                st.get("hardware").filter(|h| h.is_object())?;
                Some(serde_json::json!({"hardware": st["hardware"], "plan": st["plan"]}))
            }
        }
    }

    /// Multi-line summary for /stats.
    pub fn stats_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "model {} · effort {} · {} · max new {}\n",
            self.cfg.model_id,
            self.cfg.effort,
            self.cfg.sampling_text(),
            self.cfg.max_new
        ));
        s.push_str(&format!(
            "runner {:?}{} · context {} / {} tokens\n",
            self.runner_state,
            self.load_time.map(|t| format!(" (loaded in {t:.1}s)")).unwrap_or_default(),
            self.context_used,
            self.cfg.max_context
        ));
        #[cfg(not(target_os = "macos"))]
        if let Some(info) = self.engine_info() {
            let t = micrinf_engine::hw::info_text(&info);
            if !t.is_empty() {
                s.push_str("engine:\n");
                for l in t.lines() {
                    s.push_str(&format!("  {l}\n"));
                }
            }
        }
        let turns = self.messages.iter().filter(|m| m.role == Role::Assistant).count();
        s.push_str(&format!("conversation: {turns} turns\n"));
        if let Some(l) = &self.last {
            s.push_str(&format!("last turn: {}\n", stats_line(l)));
        }
        let h = &self.history_stats;
        const SHOWN: usize = 20;
        if !h.is_empty() {
            s.push_str("turns:\n");
            if h.len() > SHOWN {
                s.push_str(&format!("  ({} earlier turns not shown)\n", h.len() - SHOWN));
            }
            for (i, x) in h.iter().enumerate().skip(h.len().saturating_sub(SHOWN)) {
                s.push_str(&format!("  #{:<3} {}\n", i + 1, turn_breakdown(x)));
            }
        }
        if !h.is_empty() {
            let prompt: usize = h.iter().map(|x| x.prompt_tokens).sum();
            let reused: usize = h.iter().map(|x| x.reused).sum();
            let sent: usize = h.iter().map(|x| x.sent).sum();
            let gen: usize = h.iter().map(|x| x.gen_tokens).sum();
            let think: usize = h.iter().map(|x| x.thinking_tokens).sum();
            let think_s: f64 = h.iter().map(|x| x.thinking_s).sum();
            let ans_s: f64 = h.iter().map(|x| x.answer_s).sum();
            let pf: f64 = h.iter().map(|x| x.prefill_s).sum();
            let dc: f64 = h.iter().map(|x| x.decode_s).sum();
            s.push_str(&format!(
                "all {} turns: prompt {prompt} tokens, reused {reused} ({:.0}%), prefilled {sent} in {pf:.2}s ({} tok/s), \
                 generated {gen} in {dc:.2}s ({} tok/s)",
                h.len(),
                100.0 * reused as f64 / prompt.max(1) as f64,
                fmt_tps(sent, pf, 0),
                fmt_tps(gen, dc, 1),
            ));
            s.push_str(&format!(
                "\n  of which thinking {think} tok in {} and answer {} tok in {}",
                fmt_secs(think_s),
                gen - think,
                fmt_secs(ans_s)
            ));
        }
        s.trim_end().to_string()
    }
}
