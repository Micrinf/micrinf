<a id="top"></a>
<a id="english"></a>
<p align="center"><img src="assets/logo.png" alt="Micrinf" width="120"></p>

<h1 align="center">Micrinf</h1>

<p align="center"><strong>A lightweight, high-performance inference engine for local AI.</strong><br>
<span lang="ko">내 컴퓨터에서 가볍고 빠르게 돌아가는 AI 추론 엔진.</span></p>

<p align="center">Chat · Select &amp; Ask · Capture &amp; Ask · Document OCR · Document Q&amp;A &nbsp; · &nbsp; <strong>All on your Mac</strong><br>
<span lang="ko">채팅 · 선택하고 질문하기 · 캡처하고 질문하기 · 문서 OCR · 문서 기반 질의응답 &nbsp; · &nbsp; <strong>모두 내 Mac에서 처리</strong></span></p>

<p align="center">Qwen4-35B-A3B · Muse Glimmer 1.5 30B · PaddleOCR-VL 1.8<br>
<sub>Apple M5 or later · 24 GB or more of unified memory recommended</sub></p>

<p align="center">
  <a href="https://github.com/Micrinf/micrinf/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Micrinf/micrinf?label=release"></a>
  <img alt="macOS 26 · Apple M5+" src="https://img.shields.io/badge/macOS%2026-Apple%20M5%2B-black">
  <img alt="Linux CUDA" src="https://img.shields.io/badge/Linux-CUDA-76B900">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac"><img alt="Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-Qwen4--35B--A3B-yellow"></a>
</p>

<p align="center"><b>English</b> · <a href="README.ko.md" lang="ko">한국어</a></p>

<p align="center"><a href="#mac"><b>Install on Mac</b></a> · <a href="#linux"><b>Install on Linux</b></a> · <a href="docs/api.md">API</a> · <a href="#mac-speeds-en">Mac benchmarks</a> · <a href="#rtx-3080-speeds-en">CUDA benchmarks</a></p>

<p align="center"><strong>Qwen4-35B-A3B · 74.7 tok/s</strong> &nbsp; · &nbsp; <strong>Muse Glimmer 30B · 41.0 tok/s</strong><br>
<sub>Python code generation on a 32 GB M5 MacBook Air · Qwen4 3.8-bit (thinking off) · Muse 2.8-bit (thinking off) · <a href="#mac-speeds-en">All workloads and settings</a></sub></p>

## See the Mac app in action

Ask Micrinf about Figure 1 and Table 2 in *Attention Is All You Need*.pdf.

<table>
<tr>
<td width="50%" align="center" valign="top"><b>Select and ask</b><br><img src="assets/demos/select.gif" alt="Select and ask"><br><sub>Select text in any app and press <kbd>⌥⇧Space</kbd>.</sub></td>
<td width="50%" align="center" valign="top"><b>Capture and ask</b><br><img src="assets/demos/capture.gif" alt="Capture and ask"><br><sub>Press <kbd>⌥⇧4</kbd> and drag over a diagram to ask about it.</sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><b>Document OCR</b><br><img src="assets/demos/ocr.gif" alt="Document OCR"><br><sub>Compare the original PDF with the extracted figures and tables.</sub></td>
<td width="50%" align="center" valign="top"><b>Chat with documents</b><br><img src="assets/demos/documents.gif" alt="Chat with documents"><br><sub>Ask for a result, then open the page it came from.</sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><b>Local chat</b><br><img src="assets/demos/chat.gif" alt="Local chat"><br><sub>Ask for a short explanation of the Transformer.</sub></td>
<td width="50%" align="center" valign="top"><b>Live status</b><br><img src="assets/demos/status.gif" alt="Live status"><br><sub>Check the active model and memory use in the menu bar.</sub></td>
</tr>
</table>

<sub>Edited demos · Qwen4-35B-A3B 3.8-bit · Low thinking effort in chat · Some pointer movements and menu actions are recreated.</sub>

## Getting Started

### Mac

**Apple M5 or later · macOS 26 · 24 GB or more of unified memory recommended.** Choose a Qwen4 edition to match your Mac.

| Unified memory | Suggested Qwen4 edition | Free disk space |
|---|---|---|
| 24 GB | 2.5-bit | About 39 GB |
| 32 GB | 3.8-bit (default) | About 46 GB |
| 48 GB or more | 5.2-bit for higher fidelity | About 52 GB |

Since v0.4.0, Micrinf can also start with less memory if a smaller model fits. The 24 GB recommendation follows the app’s model selection logic. We have tested on a 32 GB Mac, but have yet to test Macs with less memory.

1. **Install the app** — run the commands below, or download **Micrinf.dmg** from [Releases](https://github.com/Micrinf/micrinf/releases).
   ```sh
   brew tap micrinf/tap && brew trust micrinf/tap
   brew install --cask micrinf
   open -a Micrinf
   ```
   <details>
   <summary>Opening Terminal · installing Homebrew</summary>

   - **Opening Terminal:** press ⌘ Space (Spotlight) and type "Terminal", or open Applications › Utilities › Terminal.
   - **No Homebrew yet?** Install it first ([brew.sh](https://brew.sh)), then put `brew` on your PATH as the installer says (the second line):
     ```sh
     /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
     echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile && eval "$(/opt/homebrew/bin/brew shellenv)"
     ```

   </details>

2. **Get the model** — For Qwen4, choose 1.9-bit (24.6 GB), 2.5-bit (38.7 GB), 3.8-bit (default, 45.7 GB) or 5.2-bit (51.4 GB) and click **Download**. For Muse Glimmer 1.5 30B, choose 2.5-bit (12.3 GB), 2.8-bit (default, 13.1 GB) or 3.1-bit (14.1 GB) instead. [Compare Mac speeds](#mac-speeds-en)
3. **Start** — chat right away, or connect Claude Code and Zed in the app's **Settings › Connect other apps**.

> Support for Apple silicon M4 and earlier is coming soon.

<a id="linux"></a>

### Linux · NVIDIA (RTX 30xx or later)

**You need:** RTX 30xx or later (10 GB of VRAM or more) · 32 GB of RAM · x86_64 with AVX2 · NVIDIA driver 525 or later · about 34–50 GB of disk depending on the model (the default 3.8-bit: about 44 GB)

- **Docker server (recommended)** — only the server runs in a container (an image of about 1 GB; needs the NVIDIA Container Toolkit). The host's `micrinf` starts and stops it, with the same model folder as the local install.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
  ```
- **Local install** — installs the `micrinf` command and the server into `~/.micrinf` and downloads the model (no root needed). Chat with `micrinf`, start the server with `micrinf start`.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
  ```
- **Muse Glimmer 1.5 30B** runs on Linux as well: its 2.5-bit edition fits a 10 GB GPU with its draft model. Download it with `micrinf download --repo Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda`, or pick it at the first run.
- Details: [docs/cuda.md](docs/cuda.md) · [Compare RTX 3080 speeds](#rtx-3080-speeds-en)

<a id="choosing-a-model"></a>

## Supported models

| Chat model | Platform | Input | Quantization | Default context |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) | Apple M5+ · Metal | Text and images | 1.9, 2.5, **3.8** (default), 5.2 bits | 64K |
| [Qwen4-35B-A3B](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) | Linux · NVIDIA RTX (CUDA) | Text | 1.9, 2.5, **3.8** (default), 5.2 bits | 128K |
| [Muse Glimmer 1.5 30B](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) | Apple M5+ · Metal | Text and images | 2.5, **2.8** (default), 3.1 bits | 256K |
| [Muse Glimmer 1.5 30B](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda) | Linux · NVIDIA RTX (CUDA) | Text | **2.5** (default), 2.8, 3.1 bits | What fits the GPU (32K on 10 GB) |

**Document OCR on Mac** uses [PaddleOCR-VL 1.8 and PP-DocLayoutV4](https://huggingface.co/Micrinf/PaddleOCR-VL-1.8-Mac). Download them together in **Settings › Models** (about 1.2 GB).

**Qwen4-35B-A3B** is the default. Its 3.8-bit edition loads in about 5 seconds on a 32 GB M5 MacBook Air. On Mac, the app and coding agents can run up to four requests at once and reuse common prompt prefixes. Context starts at 64K tokens and can reach 400K if memory permits. Experimental SSD-backed mode extends it to 1M.

Use `global` for the full vocabulary. The Korean edition favors Korean, English and code by restricting tokens from other languages, including Chinese and Japanese. Micrinf also discourages language switching and repetition and can stop or retry once if generation loops.

**[Muse Glimmer 1.5 30B](docs/server.md#muse-glimmer)** runs on Mac and on NVIDIA GPUs. Meta’s dense model comes in three editions: **2.8-bit** is the default, **2.5-bit** is the smallest and fastest, and **3.1-bit** is the closest to the original ([quality](#muse-quality)). Each takes 12.3–14.1 GB on Mac (11.3–13.1 GB on Linux CUDA) to download, including the DFlash 2 draft model; vision is a separate download of about 1 GB. On Mac it handles up to four requests at once (the answers being written share one pass), supports images and low to xhigh thinking effort, and defaults to 256K context with a 1M maximum. [PR #44](https://github.com/Micrinf/micrinf/pull/44) raised the limit, but contexts above 256K have not yet been tested on the real model. On Linux it answers one request at a time, with text only. Select it in **Settings › Models** or run `micrinf download`.

## Mac App and Integrations

- **Models and generation settings.** Choose the 1.9-, 2.5-, 3.8-, or 5.2-bit Qwen4 model, or the 2.5-, 2.8-, or 3.1-bit Muse Glimmer model in the app. Interrupted downloads resume from verified progress. Set context length, language mode, thinking effort, and greedy decoding in the app.
- **Live status.** [Chat](assets/screenshots/chat.png) shows prompt-processing speed, cached tokens, and generation speed. The [menu bar](assets/screenshots/menubar.png) shows server status and active requests. By default, the server releases memory locks after ten idle minutes and resumes on demand.
- **Select and ask.** Select text in any app and press ⌥⇧Space to translate, explain, rewrite or ask a question. Press Shift+Enter to follow up on the answer. Allow Accessibility access so Micrinf can read the selection.
- **Capture and ask.** Press ⌥⇧4 and drag an area of the screen, then translate it, explain it, extract its text or ask your own question. The picture can be copied or saved, and the conversation opened as a chat. The shortcut and the buttons are set in Settings. macOS asks for Screen Recording permission at the first capture; reopen the app after allowing it.
- **Read documents (OCR, Mac, v0.5.0 and later).** Open Documents (⌘D) and drop a PDF, PNG or JPEG there, or run `micrinf ocr file.pdf`, to turn its text, tables, formulas and pictures into Markdown. The app shows each page next to the result, and keeps Markdown files you add as they are. Switch documents on and the chat searches and reads them, and names the document and page in its answer. The models are a separate download: get them in Settings › Models, or run `micrinf download --repo Micrinf/PaddleOCR-VL-1.8-Mac`. Saved files are described in [OCR documents](docs/ocr-documents.md).
- **Connect coding tools.** Set up Claude Code and Zed in the app. Other clients can use the [OpenAI- and Anthropic-compatible API](docs/api.md).

<table>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/claude-code.png" alt="Claude Code"><br><sub><b>Claude Code</b><br>local coding, no API bill</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/zed.png" alt="Zed"><br><sub><b>Zed</b><br>a local agent in your editor</sub></td>
</tr>
</table>

## Privacy

Once you download the models, you can chat, translate selected text, analyze screenshots, run OCR and search documents offline on your Mac. Micrinf downloads models from Hugging Face by default and checks GitHub for new releases once a day. To disable update checks, use **Settings › Updates** or set `MICRINF_NO_UPDATE_CHECK=1`.

<a id="mac-speeds-en"></a>
<a id="mac-model-speeds"></a>

## Mac Performance · Mac 성능

Micrinf’s Rust runtime is 7–38 MB, separate from the model weights. On Apple M5+ it uses Metal kernels and DFlash 2 tree verification. Both models were measured on a 32 GB M5 MacBook Air.

### Qwen4-35B-A3B

**3.8-bit** is the default. The 2.5-bit and 5.2-bit editions are selectable in v0.3.1 and later, the 1.9-bit edition in v0.3.3 and later. The figures below are tokens per second for a single request on a 32 GB M5 MacBook Air.

![Micrinf generation speed and GPU memory usage by Mac model](assets/micrinf-speed-history-en.png)

The chart’s GPU memory figures add the engine’s resident GPU buffers at 8K context and the DFlash 2 draft allocation from startup logs.

| Model | Prefill 2K | Prefill 20K | Korean | English | Code |
|:--|--:|--:|--:|--:|--:|
| [2.5-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac) | 1,250 | 1,003 | **65.8** | **69.4** | **92.5** |
| **[3.8-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) · default** | 1,260 | 1,071 | 64.3 | 67.6 | 74.7 |
| [5.2-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac)¹ | 1,119 | 1,002 | 51.2 | 53.6 | 63.6 |

Prefill measures prompt processing. The last three columns measure generation after the first token with DFlash 2, greedy decoding, thinking off and 512 generated tokens. Sustained workloads can slow down as the Mac warms up.

¹ We recommend 48 GB or more for the 5.2-bit edition. On the 32 GB test machine, generation used an 8K context. Settings that need more memory may exceed the GPU budget.

<details>
<summary>Sampling, MTP and methodology</summary>

| Model | Generation | Korean | English | Code |
|:--|:--|--:|--:|--:|
| 2.5-bit | DFlash 2 sampling | 55.9 | 64.5 | 77.2 |
| 3.8-bit | DFlash 2 sampling | 64.4 | 61.7 | 70.2 |
| 5.2-bit | DFlash 2 sampling | 50.3 | 56.0 | 63.7 |
| 2.5-bit | MTP greedy | 64.5 | 66.4 | 68.5 |
| 3.8-bit | MTP greedy | 54.7 | 56.0 | 56.4 |

- Prefill was timed separately using the same 2,048 and 20,480 input tokens in chunks of 2,048.
- The prompts asked for a hash map explanation in Korean and English and a Python date parser. Sampling used temperature 0.7, top-p 0.8 and top-k 20.
- The 3.8-bit measurements are from v0.3.0. The 5.2-bit MTP configuration exceeded the default memory budget on this Mac.

</details>

### Muse Glimmer 1.5 30B

**2.8-bit** is the default. The figures below are tokens per second for a single request on a 32 GB M5 MacBook Air.

| Model | Prefill 2K | Prefill 20K | Korean | English | Code | 4 at once |
|:--|--:|--:|--:|--:|--:|--:|
| **[2.8-bit](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) · default** | 319 | 339 | 26.3 | 36.9 | **41.0** | 43.9 |

The answers used DFlash 2, greedy decoding and 512 generated tokens, without reasoning, on the Korean and English hash map questions and the Python date parser of [the speed test](tools/test/speed.py). "4 at once" is the sum of four answers written together. Prefill measures prompt processing from the client.

A pass of the 2.5-bit edition takes about 5 % less time than one of the 2.8-bit edition, and a pass of the 3.1-bit edition about 5 % more. All three are faster per pass than the 0.6 edition (9–18 %).

<details>
<summary>Earlier measurement (0.6 edition)</summary>

| Model | Prefill 2K | Prefill 20K | Korean | English | Code |
|:--|--:|--:|--:|--:|--:|
| 2.5-bit (0.6) | 419 | 375 | 19.8 | 28.6 | 39.9 |

[PR #43](https://github.com/Micrinf/micrinf/pull/43) reports tokens per second on a cool Mac with the same prompts. Each run generated 512 tokens with greedy decoding and **Low** effort, so the answers include reasoning; these figures are not comparable with the table above.

</details>

In a separate 128-token test with the same client and Low effort, Micrinf generated answers **1.2–2.1× as fast** as Muse Inference 0.1.0rc6 running Meta’s ExecuTorch `metal-int4-text` edition. [Comparison details](https://github.com/Micrinf/micrinf/pull/43)

<a id="rtx-3080-speeds-en"></a>

## RTX 3080 Performance · RTX 3080 성능

**Tiered VRAM and RAM offload.** The CUDA engine keeps dense weights and the KV cache in VRAM and gives frequently routed experts priority in the GPU cache. System RAM backs the expert store. On a cache miss, the engine weighs GPU transfer against CPU execution. If the store cannot fit in RAM, the least-used experts are read from SSD on demand. [CUDA offload implementation](crates/engine/cuda/src/offload/offload.rs)

The Micrinf Docker image is about 1 GB, compared with about 38 GB for vLLM.

**3.8-bit** is the default. The figures below are tokens per second for a single request on an RTX 3080 (10 GB) with 32 GB of RAM (x86_64, AVX2), without MTP.

| Model | Prefill 2K | Prefill 8K | Korean | English | Code |
|:--|--:|--:|--:|--:|--:|
| [1.9-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Cuda)¹ | 1,899 | 2,226 | **129.6** | **132.3** | **129.3** |
| [2.5-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda) | 1,792 | 2,127 | 120.0 | 117.3 | 114.1 |
| **[3.8-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) · default** | 1,388 | 1,844 | 93.4 | 83.8 | 81.0 |
| [5.2-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Cuda)² | 1,122 | 1,614 | 78.5 | 66.1 | 64.7 |

Prefill measures prompt processing: the prompt's tokens divided by the time from the request to the first token. The last three columns measure generation after the first token, with greedy decoding, thinking off and 512 generated tokens. Default settings, including the CPU calibration at start-up.

¹ The smallest edition (34 GB on disk): the fastest, and the one that gives up the most quality (KLD-11 `global` 0.3540, top-1 agreement 80.0 %; see [Quantization Quality](#quantization-quality)).

² We recommend more than 32 GB of RAM for the 5.2-bit edition. Its store (22 GB) takes most of the 32 GB of the test machine: about 5 GB were free while it ran, and the server kept MTP off on its own, so the MTP table has no figure for it.

<details>
<summary>MTP and methodology</summary>

| Model | Generation | Korean | English | Code |
|:--|:--|--:|--:|--:|
| 1.9-bit | MTP greedy | 153.6 | 149.5 | 157.6 |
| 2.5-bit | MTP greedy | 136.1 | 133.3 | 134.4 |
| 3.8-bit | MTP greedy | 98.5 | 84.9 | 84.4 |
| 5.2-bit | MTP greedy | – | – | – |

- Prefill was timed separately using 2,048 and 8,192 input tokens of this repository's own text, from the request to the first token (a one-token answer, the client's clock; the server's own `prefill_tok_s` leaves out part of the time of long prompts and was not used). The prompts asked for a hash map explanation in Korean and English and a Python date parser (the same as for the Mac figures).
- Each figure is the median of 3 runs (5 for the 5.2-bit edition, whose RAM is tight); every run started the server anew. The method follows `tools/test/speed.py`.
- MTP drafts one token per step (the default). The context was the default for this GPU (128K; 256K for the 1.9-bit edition, whose store is smaller) and the strategy was Offload (a part of the experts in VRAM, the rest in RAM).

</details>

### Muse Glimmer 1.5 30B on an RTX 3080

The 2.5-bit edition, the default on Linux, fits the 10 GB of an RTX 3080 with its DFlash 2 draft model and a context of about 32K.

| Model | Prefill 2K | Prefill 20K | Korean | English | Code |
|:--|--:|--:|--:|--:|--:|
| **[2.5-bit](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda) · default** | 1,614 | 1,476 | 112.6 | 149.2 | **200.5** |

The answers used DFlash 2, greedy decoding and 512 generated tokens at a 24K context, with the same prompts as above. With sampling (temperature 1.0, top-p 0.95, top-k 64) they run at 106 / 142 / 170 tok/s. Peak VRAM was 9,815 MiB.

<a id="quantization-quality"></a>

### Quantization Quality · Micrinf Internal Evaluation

Micrinf measures quantization error for each expert tensor and assigns bit widths accordingly.

KLD-11 compares next-token distributions against vLLM BF16 on 382 documents across 11 domains with the full vocabulary. The table pairs each Micrinf Mac edition with the evaluated GGUF closest in base weight size.

![Weight size and KLD for all 14 evaluated models](assets/micrinf-kld-size-en.png)

| Model | Base weights¹ | KLD-11 `global` ↓ | Top-1 agreement ↑ | KMMLU-Pro ↑ | MMLU-Pro ↑ |
|:--|--:|--:|--:|--:|--:|
| vLLM BF16 | — | — | — | 339/500 (67.8%) | 406/500 (81.2%) |
| **[1.9bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Mac)** | **9.8 GB** | **0.3421** | **79.8%** | — | — |
| [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ1_S) | 9.8 GB | 0.4079 | 77.8% | — | — |
| **[2.5bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac)** | **12.6 GB** | **0.1991** | **85.1%** | 64.8% | 81.4% |
| [ISTA GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#available-files) | 12.90 GB | 0.2837 | 81.5% | — | — |
| **[3.8bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac)** | **20.2 GB** | **0.0915** | **90.8%** | 65.8% | 81.8% |
| [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) | 20.5 GB | 0.0978 | 89.9% | — | — |
| **[5.2bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac)** | **25.8 GB** | **0.0653** | **92.5%** | 68.6% | 81.0% |
| [Unsloth UD-Q5_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q5_K_S) | 25.9 GB | 0.0742 | 91.6% | — | — |

Top-1 agreement is the share of positions where the most likely next token matches BF16.

¹ Base model weights exclude the n-gram table. See the [full KLD-11 results](docs/kld-11.md) for all 14 models, top-1 agreement, and the weight-size definitions.

The vLLM BF16 row uses the earlier reference run on the same 500 questions per benchmark. The app settings below apply to Micrinf.

Task scores are one run of 500 questions per benchmark in Micrinf v0.3.1 with `korean` mode, default app sampling and guards, thinking off, and no fixed seed. The 2.5bit-Mac and 3.8bit-Mac runs used 64K context. The 5.2bit-Mac run used an evaluation-only 36K context and 256-row prefill buffer. Dashes indicate missing task data under the same protocol.

<a id="muse-quality"></a>

#### Muse Glimmer 1.5 30B

The same KLD-11 documents, against Muse Glimmer’s BF16 weights, measured with the Mac engine.

| Model | Layer weights | KLD-11 ↓ | Top-1 agreement ↑ |
|:--|--:|--:|--:|
| [2.5-bit](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac) | 8.8 GB | 0.1084 | 87.6% |
| **[2.8-bit](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) · default** | **9.6 GB** | **0.0758** | **89.6%** |
| [3.1-bit](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-3.1bit-Mac) | 10.7 GB | 0.0516 | 91.3% |
| 2.5-bit of v0.6 (earlier edition) | 8.7 GB | 0.1050 | — |

Layer weights are the 52 layers and the output head. The CUDA editions have the same weights.

## By Platform

| | Mac (M5, 32 GB) | RTX 3080 (10 GB) |
|---|---|---|
| Install | app (brew · dmg) | Docker server · local install |
| How it runs | only what is needed in memory, the rest on the SSD | GPU cache for frequently routed experts, expert store in RAM |
| Answer speed (alone) | about 64–75 tok/s (DFlash 2) | about 81–93 tok/s ([table](#rtx-3080-speeds-en)) |
| Requests at once | Up to 4 | 2 |
| Largest context | 288K (1M with the SSD) | 128K |
| Memory | about 22 GB (64K) | 10 GB of VRAM · about 19 GB of RAM |

Linux has requests at once (by priority), shared prompts and conversations kept on disk too; on an RTX 3080, requests that start with the same text share that part as well (the second request with the same 20K-token prompt starts after 0.75 s). The SSD context (beyond memory) is Mac-only.

<a id="compared-with-other-ways-to-run-it"></a>

## Compare with Other Ways to Run It

| Mac (the same M5 MacBook Air, 32 GB) | llama.cpp + Unsloth UD-IQ4_XS | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) |
|---|---|---|
| Answer speed | 33 tok/s (MTP 41) | **about 64–75 tok/s** (DFlash 2) |
| First token at 2K / 20K | 5.5 s / 60 s | **1.7 s / 19 s** |
| Size (without the n-gram table, with MTP) | 20.5 GB | 20.6 GB |

| RTX 3080 10 GB + 32 GB of RAM | [Strata](https://github.com/Niko1221/Strata) Compact | Strata Compact-v3 | Strata Balanced | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) |
|---|---|---|---|---|
| Size (without the n-gram table and MTP) | 11.5 GB | 15.3 GB | 22.6 GB | 20.0 GB |
| Answer speed | 73–79 tok/s | 34–49 tok/s | 20–22 tok/s | **87.3–98.1 tok/s**¹ |
| First token at 8K / 16K | 7.9 s / 15.8 s | 23.2 s / 45.0 s | 45.5 s / 89.1 s | **4.9 s / 9.3 s** |
| KL against the original (Korean / English / code) | 0.92 / 0.34 / 0.15 | 0.31 / 0.24 / 0.068 | 0.098 / 0.032 / 0.018 | **0.057 / 0.029 / 0.012** |
| GSM8K (100 questions) | 90 % | 89 % | 96 % | 95 % |
| KMMLU-Pro (100 questions) | 60 % | 63 % | 67 % | 62 % |
| Hanja in Korean answers (6 prompts) | 69 | 34 | 44 | **0** |

- All on an RTX 3080 with the same prompts and questions, without MTP, thinking off; Strata v0.2.29 with its defaults. 100 questions carry about ±5 points of noise.
- KL is the difference from the original (BF16) next-token distribution, lower is closer (12 Korean, English and code documents, the same for all).

¹ Micrinf-only run on Dec 13 at 4K context with MTP off. The range covers English, Korean, and code, with eight prompts per category and 256 generated tokens per prompt. This run used different conditions from the comparison above.

## Documentation

<details>
<summary><b>Tips (first-launch warning · Claude Code · model · terminal command)</b></summary>

- **If the app won't open:** it is not signed by Apple; open **System Settings › Privacy & Security › Open Anyway**. It is prebuilt, so no Rust is needed.
- **Claude Code:** run it with the settings file the app keeps. It needs a context of 128K or more (the app recommends this Mac's maximum).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  The first question takes about 20 s while Claude Code's system prompt (about 20K tokens) is read; later ones start in 2–8 s.
  Shell commands run in the macOS sandbox without a prompt (writes inside the project, network only to package registries); project edits are accepted, and a command that has to leave the sandbox asks. Auto mode and web search need a Claude model, so they are off.
- **Model choice** — All four Qwen4 editions support both korean and global modes. 1.9-bit is the smallest and gives up the most quality. We recommend 48 GB or more for 5.2-bit. See **Settings › Model** or `micrinf download --help`.
- **Update notice:** once a day the app and `micrinf` ask api.github.com whether a newer release exists (sending only the version) and, if so, show how to upgrade (`brew upgrade --cask micrinf`). Nothing is downloaded or installed. Turn it off in **Settings › Updates** or with `MICRINF_NO_UPDATE_CHECK=1`.
- **The `micrinf` terminal command:** chat `micrinf`, ask once `micrinf -p "question"`, server `micrinf start | stop`, get the model `micrinf download`. Ready after a brew install; after a dmg install, link it once: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

<details>
<summary><b>Good to know (scope · thinking · requests at once · saved conversations · SSD mode · how it is made)</b></summary>

- **Scope:** Korean and English text for Qwen4. On Mac also images (v0.4.0 and later): drag, paste or attach them in the app, or send them through the API.
- **Thinking mode:** the default is fast, with thinking off. Hard questions are more accurate with thinking on (the app menu, or `/effort high` in the terminal).
- **Up to 4 at once** — Adjust the number of requests from the app, Zed and Claude Code in **Settings › Requests at once**.
- **Saved conversations:** a conversation pushed out by others is moved to the SSD instead of dropped, and recent conversations are saved in `~/.micrinf/kvcache` (up to 4 GB) when the server stops, so they resume after a restart without being read again. Start the server with `MICRINF_PERSIST_KV_GB=0` to turn the saving off.
- **How it is made:** written in Rust and Apple Metal with only the essentials a personal user needs. Tiered quantization by importance for Korean, English and code (about 3.8 bits per expert weight on average; the other layers INT8), with only what is needed in memory and the rest read from the SSD, gives quality close to the original in little memory. Guards against repetition and language mixing are built in.
- **Beyond memory (SSD)** (experimental, off by default): on a 32 GB Mac, **Settings › Beyond memory (SSD)** allows 512K and 1M contexts. Part of the context is kept on the SSD (about 5.7 GB of disk at 512K, 11 GB at 1M, deleted when the conversation ends). A conversation that does not fit in memory runs alone (other requests wait; otherwise they run side by side as usual), and reading a long prompt the first time is slow (512K: about 20 minutes, measured; 1M: about 45–55 minutes, estimated). Answers then come at about 20 tok/s at 512K (measured) and about 17–19 tok/s at 1M (estimated), and a follow-up question starts within seconds. Answers look at the parts held in memory, so they can differ slightly from a Mac with enough memory ([docs/server.md](docs/server.md#contexts-beyond-memory-experimental)).

</details>

<details>
<summary><b>Performance and details</b></summary>

Default 3.8-bit model on a 32 GB M5 MacBook Air (cool, greedy, 512 tokens): answers about 68 / 64 / 75 tok/s in English / Korean / code (DFlash 2, the default; 56 / 55 / 56 with the MTP head; slower in long sessions due to heat: about 30–35, previous 3.8-bit model; re-measurement pending), reading about 1,100 tok/s, start-up 4–8 s, about 22 GB of memory (64K default, 4 requests at once).

| Accuracy (thinking off, same questions and conditions; previous 3.8-bit model; re-measurement pending) | Original BF16 | **Micrinf** |
|---|---|---|
| KMMLU-Pro (Korean expert knowledge, 500 questions) | 67.8 % | **66.0 %** |
| MMLU-Pro (English knowledge, 500 questions) | 81.2 % | **82.0 %** |
| IFEval (instruction following, strict / loose) | 79.0 / 81.7 % | **78.8 / 83.3 %** |
| CRUXEval-O (predicting code output, temperature 0) | 61.8 % | **63.3 %** |

- Same conditions: the engine's guards (system hints, script-switch penalty, repetition guard) off, Qwen's recommended sampling; the original BF16 with vLLM. Every row is within the margin of error of the original.
- Difference from the original (KL): Korean 0.039 · English 0.021 · code 0.011. No Chinese characters or kana in 45 questions, including ones that invite them (previous 3.8-bit model; re-measurement pending).
- Longer contexts need more memory (estimates): 512K needs 36 GB, 1M 48 GB or more.

</details>

[Server & CLI](docs/server.md) · [Linux · NVIDIA](docs/cuda.md) · [API & connecting](docs/api.md) · [Build from source](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · Models by the Qwen team and Meta Superintelligence Labs · Developed with assistance from Claude (Anthropic)

Speculative decoding uses the DFlash 2 draft model by Inco AI (Apache-2.0; DFlash, arXiv 2602.06036). Tree verification follows published work on token trees (SpecInfer, EAGLE-2, DDTree).
