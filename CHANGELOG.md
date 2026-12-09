# Changelog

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
