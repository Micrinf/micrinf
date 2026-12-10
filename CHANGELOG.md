# Changelog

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
