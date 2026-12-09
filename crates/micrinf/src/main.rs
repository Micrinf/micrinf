//! `micrinf`: chat (TUI / one-shot) and `serve | start | stop | status | stats | download` (see `micrinf::cli`).
fn main() -> anyhow::Result<()> {
    micrinf::cli::main()
}
