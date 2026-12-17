//! `micrinf-server`: the API server in the foreground (the same as `micrinf serve`).
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
use clap::Parser;
use micrinf_server::run::serve::{self, ServeArgs};

#[derive(Parser, Debug)]
#[command(version, about = "API server for the local Qwen4-35B-A3B (Anthropic Messages + OpenAI chat completions)")]
struct ServerCli {
    #[command(flatten)]
    serve: ServeArgs,
}

fn main() -> anyhow::Result<()> {
    serve::run(ServerCli::parse().serve)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thinking is off unless asked for.
    #[test]
    fn effort_defaults_to_off() {
        assert_eq!(ServerCli::parse_from(["micrinf-server"]).serve.default_effort, "off");
    }
}
