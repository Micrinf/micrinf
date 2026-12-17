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
`crates/engine/cuda` (the CUDA engine, Linux only: the crate is empty on a Mac), `crates/micrinf-server` (HTTP APIs and
the daemon), `crates/micrinf` (the `micrinf` CLI), `crates/micrinf-app` (the Mac app), `crates/micrinf-models` (the
published models). [AGENTS.md](AGENTS.md) says what is where and what to
run; see also [docs/server.md](docs/server.md) and [docs/api.md](docs/api.md).

## Test

```sh
cargo test --release
```

No model is needed. The server and CLI tests use the in-process **fake backend** (`micrinf serve --fake`: canned
replies, no weights; the tokenizer and chat template come from `crates/micrinf-server/tests/fixtures/model`). The
`FAKE_REPLY<<thinking</think>answer>>` text in a prompt makes the fake reply with exactly that.

The engine's kernel tests need an Apple M5 or later GPU. They skip themselves on other Macs; `MICRINF_GPU_TESTS=1`
forces them, `MICRINF_GPU_TESTS=0` skips them everywhere (CI does this).

With the model downloaded, check that a change keeps the greedy answers (it loads the model):

```sh
tools/test/answers.py ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac
```

Kernel changes should keep the output bit-identical unless the change is meant to alter numerics. Multi-row kernels (verify, tree and merged passes) must give every row the same
bits as a decode step of that row, at every row count (`tests/model/verify.rs` checks this).

The engine's tests are three programs and one more, in `crates/engine/metal/tests/`:

- `formats`: readers and decoders on the CPU against reference values; no GPU.
- `kernels`: the kernels on random or synthetic data; no model.
- `model`: the engine on the real model (sequences, paged KV, merged passes, swap, resize, beyond-RAM sequences,
  the draft); each check loads the model, one at a time.
- `kernel_sources`: writes the kernel texts for `tools/test/check.sh --kernels-equal`.

The tests read three variables, all in `tests/common/mod.rs` (a test that cannot run prints one line saying what is
missing and passes):

- `MICRINF_TEST_MODEL=<model folder>` (everything the folder holds: the draft, MTP, experts);
- `MICRINF_TEST_DATA=<folder>` for reference files that are not in the repository, with fixed names (listed in
  `tests/common/mod.rs`);
- `MICRINF_GPU_TESTS` (above).

```sh
MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
  cargo test --release -p micrinf-engine-metal --test model
```

## Keeping the code small

- A kernel or a code path that replaces another one removes it in the same pull request. An experiment that is not
  used by default stays on its branch.
- A file holds one subject and is named after it: about 500 lines, at most about 1,000 (tests: 1,500). Merge small
  neighbours rather than adding files.
- Moving code and changing it are separate commits while you work.

## Before a pull request

```sh
tools/test/check.sh                          # every pull request; no model
tools/test/check.sh --engine <model folder>  # the engine or a kernel changed: the main model tests and the answers too
tools/test/check.sh --release <model folder> # before a release: every model test, the answers of each speculation
tools/test/check.sh --kernels-equal main     # is the Metal source of every kernel the same as on main?
tools/test/check-cuda.sh                     # on Linux with an NVIDIA GPU
```

`tools/test/check.sh` runs what CI runs (format, clippy, tests) and lints what CI builds on Linux (the CUDA crate, the
server, the CLI) for that target: `rustup target add x86_64-unknown-linux-gnu`, and `brew install openssl@3` for the
server and the CLI. Stand-ins replace the C++ compiler there, so nothing is linked or run. It ends with one line per
step and fails if any step failed. `--kernels-equal` compares the Metal source handed to the compiler, kernel by
kernel, with a git revision: a change that only moves code must keep every kernel equal. It compares kernel texts
instantiated with stand-in template values, so it does not prove that the engine asks for the same template values,
grids and arguments: the model tests cover that.
`tools/test/check-cuda-syntax.sh` (also part of `tools/test/check.sh` and CI) checks the CUDA kernels with clang
and stand-in headers, without a CUDA toolkit: names, types, the order of declarations.
`tools/test/check-cuda.sh` builds with nvcc, runs the kernel tests (and the model tests with `MICRINF_TEST_MODEL`, the
reference-vector tests with `MICRINF_TEST_DATA`) and prints a short block (GPU, driver, commit, strategy, passed /
failed / not applicable / skipped) to paste into the pull request. A test of what only the Resident strategy does (merged
passes) prints `not applicable` and passes on a GPU that runs Offload; `skipped` means that something is
missing (the model, reference files, disk).

CI runs two jobs:

- **linux** (Ubuntu, no GPU, no nvcc): `cargo fmt --check`, clippy with `-D warnings`, and the tests of the CUDA crate,
  the server, the CLI and the model list. The CUDA kernels are not compiled there and the tests that need a GPU skip
  themselves.
- **mac**: clippy and the tests of the whole workspace except the CUDA crate. The Metal engine and the app only build
  here, and the server, the CLI and the model list have code that differs on the Mac. The kernel tests skip themselves
  (no M5 GPU on the runner).

## Style

- `cargo fmt --all` (settings in `rustfmt.toml`) and `cargo clippy --workspace --exclude micrinf-engine-cuda
  --all-targets` without warnings (`tools/test/check.sh` also lints the CUDA crate).
- Keep comments short and factual; explain why, not what.
- Only what users need: no debug switches or experimental flags in shipped code.
