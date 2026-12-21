# Working on Micrinf

**Do not change this file unless the maintainer asks for it.** If something here is wrong or missing, say so instead.

Micrinf runs Qwen4-35B-A3B on Apple M5 Macs (Metal) and NVIDIA GPUs (CUDA, Linux), and Muse Glimmer 1.5 30B on Macs:
one engine per platform, one server, CLI and Mac app, in Rust. Build and style are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Where things are

| Folder | What it holds |
|---|---|
| `crates/engine/common` | what both engines use: file formats, the model's sizes (`model.rs`), KV layout, image preparation and positions (`vision`) |
| `crates/engine/metal` | the Metal engine: `src/`, `kernels/*.metal`, `graphs/` (Neural Engine products), `tests/` |
| `crates/engine/cuda` | the CUDA engine, the same layout; Linux only (the crate is empty on a Mac) |
| `crates/micrinf-server` | HTTP APIs (`api`), scheduler, prompt cache, chat template and parsers (`text`), images of a request (`vision`), start (`run`) |
| `crates/micrinf` | the `micrinf` command: chat, download, start and stop of the server |
| `crates/micrinf-app` | the Mac app; its page is in `src/ui` |
| `crates/micrinf-models` | the list of published models |
| `tools/test` | everything that runs tests |
| `tools/vision_extract.py` | makes a model's `vision/` folder from the original weights |
| `docs` | the server, the APIs, CUDA, file formats |

Inside an engine's `src/`: `device` (GPU, what it can do), `weights` (loading, formats), `ops` (one operation of the
model each), `run` (prefill, decode, verify passes), `context` (KV pages, swap, long contexts), `draft` (speculative
decoding), `vision` (the image tower, Metal only), `backend` (what the server calls).

In the Metal engine the models are folders beside the shared parts: `qwen4`, `muse`, `ocr`. Shared: `device` (GPU,
Neural Engine, memory lock, what was measured at the first start), `backend` (the engine thread and its commands),
`draft` (trees of drafts). The folders named above are inside `qwen4`. The CUDA engine has one model and keeps them at
the top.

- A size of the model is a name from `common/src/model.rs`, never a number; the Metal kernels get them as `M_H`, …
- What depends on the GPU is decided in `metal/src/device/choose.rs`.
- The server uses the same paths in both engines: a change to what it calls goes into both.

## Adding a model

A model is three things: a folder in the engine that serves the shared `backend`'s commands, a dialect in the server's
`text` (markers, parser, end tokens, template arguments, defaults) and a profile in `micrinf-models` (context, memory,
efforts). What it cannot do it answers with "not supported". It gets no API, queue, cache, status or app page of its
own, and outside these three places no code asks which model it is.

## Names of Metal kernels

`operation_what[_step][_nax]`, for example `attention_keys_nax`, `attention_prep_tree`, `experts_grouped_prefill_nax`.

- Kernels of a model other than Qwen4 start with the model: `muse_attention_rows_nax`, `vision_muse_decode`.
- **operation**: the kernel's file without `_prefill`: `attention`, `experts`, `dense`, `deltanet`, `hyper`, `head`, `vision`, `draft_dflash2`, …
- **what**: what it does, in plain words; no codes or single letters.
- **step**: `prefill`, `verify`, `tree` or `merged`; nothing for a normal decode step.
- **`_nax`**: exactly when the kernel needs the matrix units of the M5 (NAX).
- The kernel has this one name everywhere: in its file, in `specs` and on the GPU. A test checks the rule.

## Test

| When | Run |
|---|---|
| every change | `tools/test/check.sh` (no model) |
| the Metal engine or a kernel changed | `tools/test/check.sh --engine <model folder>`, for every model whose code or shared code changed |
| code only moved | `tools/test/check.sh --kernels-equal main` |
| the CUDA engine changed | `tools/test/check-cuda.sh`, on Linux with an NVIDIA GPU |
| before a release | `tools/test/check.sh --release <model folder>` |

- While you work, run only the tests of what you change: `cargo test --release -p micrinf-server`, or
  `cargo test --release -p micrinf-engine-metal --test kernels dense`. Always `--release`.
- One build folder (`target`) per working copy: in a shared one cargo mixes the libraries of both.
- One model in memory at a time, and nothing heavy beside it: two can take the machine down. Stop a running server
  first (`micrinf stop`).
- The answers of the model must not change. `tools/test/answers.py` compares them with `tools/test/answers/`; update
  those files only for a change that is meant to alter the numerics, and say so in the pull request.
- The tests of the image tower need `MICRINF_VISION_DIR=<model folder>/vision`; without it they are skipped.
- A test that cannot run prints `skipped: …` and passes: a pass without the model says nothing about the model.
- Never delete or loosen a test because it fails or is slow.

## Rules

- A file holds one subject: about 500 lines, at most about 1,000 (tests 1,500). Merge small neighbours.
- What replaces a kernel or a code path removes the old one in the same pull request. A form for GPUs without the matrix
  units is not an old one: it stays, and `device/choose.rs` picks between them.
- Moving code and changing it are separate commits.
- A matrix product belongs to one unit, the GPU or the Neural Engine, never to both. Its pieces are the same on every
  Mac; only which unit reads a prompt is measured.
- Every `unsafe` block of the Mac crates states its invariant (`// SAFETY:`).
- No personal names, local paths, host names or keys in the repository.
