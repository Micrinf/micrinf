//! `micrinf`: chat (TUI / one-shot) and `serve | start | stop | status | stats | download` (see `micrinf::cli`).
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
fn main() -> anyhow::Result<()> {
    micrinf::cli::main()
}
