# Contributing

## Build

Needs the Xcode command line tools (`xcode-select --install`), Rust (<https://rustup.rs>) and a recent git (the
repository uses SHA-256 object ids):

```sh
git clone https://github.com/Micrinf/micrinf && cd micrinf
cargo build --release                 # micrinf, micrinf-server, micrinf-app in target/release
tools/bundle-macos-app.sh             # target/Micrinf.app (--dmg: also target/Micrinf.dmg)
cp -R target/Micrinf.app /Applications/   # install your build
```

The workspace: `crates/engine/metal` (the Metal engine; all kernels in `crates/engine/metal/kernels/`),
`crates/micrinf-server` (HTTP APIs and the daemon), `crates/micrinf` (the `micrinf` CLI), `crates/micrinf-app` (the
Mac app). See [docs/server.md](docs/server.md) and [docs/api.md](docs/api.md).

## Test

```sh
cargo test --release
```

No model is needed. The server and CLI tests use the in-process **fake backend** (`micrinf serve --fake`: canned
replies, no weights; the tokenizer and chat template come from `crates/micrinf-server/tests/fixtures/model`). The
`FAKE_REPLY<<thinking</think>answer>>` text in a prompt makes the fake reply with exactly that.

The engine's kernel tests need an Apple M5 or later GPU. They skip themselves on other Macs; `MICRINF_GPU_TESTS=1`
forces them, `MICRINF_GPU_TESTS=0` skips them everywhere (CI does this).

With the model downloaded, check that a change keeps the greedy output identical (with and without MTP):

```sh
cargo run --release -p micrinf-server --example micrinf-gen -- --model ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
  --prompt "Explain a B-tree in two sentences." --max-tokens 64 --mtp 0,1
```

Compare the printed token ids before and after the change. Kernel changes should keep the output bit-identical unless
the change is meant to alter numerics. Multi-row kernels (verify, tree and merged passes) must give every row the same
bits as a decode step of that row, at every row count (`tests/model.rs` block_verify / tree_verify check this).

The engine checks on the real model (sequences, paged KV, merged passes, swap, resize, beyond-RAM sequences) run
with the model's folder set; each check loads the model (one at a time):

```sh
MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
  cargo test --release -p micrinf-engine-metal --test model -- --test-threads=1
```

## Style

- `cargo fmt --all` (settings in `rustfmt.toml`) and `cargo clippy --workspace --release --all-targets` without
  warnings.
- Keep comments short and factual; explain why, not what.
- Only what users need: no debug switches or experimental flags in shipped code.
