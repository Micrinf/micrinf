# Changelog

## 0.2.0 - 2026-12-10

- **Several requests at once:** up to 4 requests (the app, Claude Code, Zed) are answered side by side instead of
  one after another (`serve --max-concurrency`; the app's **Settings › Requests at once**, 4 by default). The app's
  chat goes first (header `x-micrinf-priority`), a short question no longer waits for a long prompt, and each answer
  is slower while several run. The app's Settings, `micrinf status` and `/engine/v1/status` list the active
  requests; the menu bar shows how many. With several at once the conversations share room for at least 128K
  tokens (each request still up to the context size), so a few Claude Code agents fit side by side; at the 64K
  default this takes about 1 GB more memory (about 24 GB).
- **Faster together:** answers being written at the same time are computed in one pass, so the total speed with
  several requests is higher than one at a time (with 2 requests each also uses speculative drafts, as it does alone).
- **Shared prompts:** requests that start with the same text (Claude Code's subagents and side requests share a
  ~20K-token system prompt) share that part of the context memory instead of holding a copy each.
- **Longer context:** up to about 288K tokens on a 32 GB Mac (was about 240K): the attention indexer keeps only
  recent keys per conversation.
- **Beyond memory (experimental, off by default):** `serve --kv-tier ssd` (the app's **Settings › Beyond memory
  (SSD)**) serves 512K or 1M contexts on a 32 GB Mac with part of the context on the SSD (about 5.7 GB of disk at
  512K, 11 GB at 1M). One request at a time; reading a 512K prompt takes about 20 minutes, then answers come at about
  20 tokens/s (1M: about 45-55 minutes and 17-19 tokens/s, estimated).
- **Conversations kept on disk:** an idle conversation pushed out by others is moved to the SSD instead of dropped,
  and recent conversations are saved in `~/.micrinf/kvcache` at shutdown, so they resume without re-reading
  (`MICRINF_PERSIST_KV_GB=0` turns the saving off).
- **Faster prompt reading:** 3-8 % faster prefill, same output.
- **Claude Code settings:** the file the app writes for `claude --settings` runs shell commands in the macOS sandbox
  without a prompt (writes inside the project, network only to package registries), accepts edits in the project,
  and turns auto mode off (it needs a Claude model). A file written by 0.1 shows as outdated in **Settings › Connect
  other apps**; Apply updates it.
- These changes are for the Mac; on Linux (CUDA) 0.2.0 works as 0.1.2. The source now keeps the engines in
  `crates/engine/metal` and `crates/engine/cuda`.

## 0.1.2 - 2026-12-10

- **Linux and NVIDIA GPUs:** the 3.8-bit model now runs on Jetson Thor and on RTX 30xx or later GPUs with 10 GB of
  VRAM or more (experts kept in RAM), with the same `micrinf` command and server as on the Mac. Memory use and the
  context size are set from the detected hardware. See [docs/cuda.md](docs/cuda.md).
- **Several requests at once on Jetson Thor:** `micrinf serve --max-batch auto` answers up to 32 requests together.
- **One-line install on Linux:** `curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh`
  checks the machine, installs into `~/.micrinf` without root, and downloads the model. The x86_64 build runs on
  NVIDIA drivers for CUDA 12 or later (525+).
- **Docker server:** `docker compose --profile rtx up -d` (or `--profile thor`) with the image
  `ghcr.io/micrinf/micrinf:cuda`; it downloads the model on the first start. `MICRINF_SERVER` points `micrinf` on
  the host at it.
- **`micrinf connect claude-code`** (Linux) writes `~/.micrinf/claude-code.json` for `claude --settings`.
- Nothing changes on the Mac.

## 0.1.1 - 2026-12-10

- **Repetition guard fixed:** it penalized any repeat in an answer, so answers that copy earlier text (such as
  `assert f('abc') == 'abc'`) or repeat values (`[(4, 1), (4, 1)]`) were bent. It now acts only on loops, and
  numbers and brackets are exempt. CRUXEval-O (800 problems, temperature 0, thinking off) went from 57.4 % to
  about 66 %.

## 0.1.0 - 2026-12-09

First public release.

- **Model:** Qwen4-35B-A3B with tiered quantization by importance for Korean, English and code (about 3.8 bits per
  expert weight on average), about 42 GB; an optional 4-bit model (about 44 GB) is slightly closer to the original.
- **Runs on a 32 GB Apple M5 Mac** with macOS 26: about 22 GB of memory, about 50 tokens per second, 64K context by
  default and up to about 240K.
- **Mac app:** chat window, menu bar status, model download, settings, and one-click setup of Claude Code and Zed.
- **`micrinf` command:** terminal chat, one-shot `-p`, `start` / `stop` / `status` of the background server,
  `download`, `context` (change the context size without a restart) and `serve`.
- **Server:** Anthropic Messages and OpenAI-compatible chat and text completions, tool calls, JSON-schema output,
  a prefix cache shared by all clients.
- **Cleaner Korean answers:** guards against stray English, Chinese or Japanese words and against repetition loops,
  each of which can be turned off.
