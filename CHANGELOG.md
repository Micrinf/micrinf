# Changelog

## 0.7.0 - 2027-01-02

Muse Glimmer in three editions, on the Mac and on NVIDIA GPUs (Linux), and Qwen4 reads short prompts faster.

Mac:

- Muse Glimmer comes in three editions: 2.5-bit (the smallest and fastest), 2.8-bit (the default) and 3.1-bit (the
  closest to the original). Their layers and output head take 8.8, 9.6 and 10.7 GB; their KLD-11 is 0.108, 0.076 and
  0.052 (the 0.6 edition: 0.105). A pass of the model takes 9–18 % less time than with the 0.6 edition, and the DFlash 2
  draft model has codes of its own. The edition of a folder is read from its files, without a setting: a 0.6 folder
  runs as before. [PR #53](https://github.com/Micrinf/micrinf/pull/53)
- Muse Glimmer answers 10–13 % faster on the M5 (faster decoding in the matrix units; the logits are the same, bit for
  bit), and four requests at once about 20 % faster. Prompts shorter than 481 tokens are read on the GPU, 13–29 %
  faster than on the Neural Engine. [PR #53](https://github.com/Micrinf/micrinf/pull/53)
- Qwen4 reads short prompts faster: every edition's dense products of up to 512 rows run in the matrix units without a
  16-bit copy of the weights (a 143-token prompt: 236 ms, was 279 ms). Answers to short prompts can differ slightly from
  0.6.2. [PR #50](https://github.com/Micrinf/micrinf/pull/50)

Linux (CUDA):

- Model: Muse Glimmer 1.5 30B in the same three editions. The 2.5-bit edition fits a 10 GB GPU with its DFlash 2 draft
  model (contexts up to about 32K); on an RTX 3080 it answers at 112 / 149 / 200 tok/s (Korean / English / code,
  greedy; 106–180 tok/s sampled) and reads a 2K prompt at 1,614 tok/s. The 2.8-bit and 3.1-bit editions need a GPU of
  12 GB or more. One request at a time; image input is not supported yet.
  [PR #54](https://github.com/Micrinf/micrinf/pull/54)
- Qwen4 reads short prompts faster: the grouped expert products of 128-row chunks are 2–3× as fast per layer, and the
  dense products of short passes run on the tensor cores (a 16-token prompt: 1.28× as fast). Answers to short prompts
  can differ slightly from 0.6.2. [PR #51](https://github.com/Micrinf/micrinf/pull/51)

Both:

- The model lists (the app, `micrinf download`, the first run) show the three Muse Glimmer editions beside Qwen4's; the
  memory estimate and the check of a download count the edition's own files.

## 0.6.2 - 2026-12-22

Muse Glimmer on the Mac reads prompts faster and answers up to four requests at once.

Mac:

- Muse Glimmer answers up to `--max-concurrency` (4) requests at once: the answers being written share one decode pass,
  and their DFlash 2 drafts one draft pass. Four requests together run about 2.05–2.3× as fast as before. One request
  at a time stays on the first sequence and takes no more memory at the start; each further sequence is made at its
  first use (about 0.26 GB). [PR #48](https://github.com/Micrinf/micrinf/pull/48)
- Muse Glimmer reads prompts on the Neural Engine with less waiting: the GPU work between its products runs in fused
  kernels, a pass runs in two halves of rows so the halves overlap, and far into a long context the attention of the
  global layers runs beside the products. The logits are the same as before, bit for bit; a 2,048-token prompt reads at
  up to 447.8 tok/s (was 384) on an empty context, and at a 16K context the Neural Engine waits 0.87 s instead of
  2.62 s. [PR #47](https://github.com/Micrinf/micrinf/pull/47)

## 0.6.1 - 2026-12-21

Mac:

- Muse Glimmer can use contexts up to 1M tokens, the model's own limit (Settings › Models, or `--max-context`). The default
  stays 256K; larger sizes were not tried yet and take more memory (about 23 GB at 1M).

## 0.6.0 - 2026-12-21

Muse Glimmer 1.5 30B on the Mac, beside Qwen4-35B-A3B, in one engine and one server.

Mac:

- Model: Muse Glimmer 1.5 30B (Meta), 2.5-bit trellis edition with a 4-bit image part and a quantized DFlash 2 draft model,
  about 12 GB to download. It reads pictures, starts with a 256K context, always thinks (efforts low, medium, high, xhigh)
  and answers one request at a time. Prompts of about 150 tokens and more are read with the Neural Engine doing the weight
  products and the GPU the rest; which length that is, is measured once on each Mac at the first start (about 2 s).
- App: the model list shows one name per model ("Qwen4-35B-A3B-3.8bit"), one recommended model and what sets a model apart;
  the efforts offered are the model's own; Medium (an 8K thinking limit) is new for both models; Muse has its own context
  size setting.
- Server: Qwen4 and Muse share the APIs (OpenAI, Anthropic, the engine endpoint), the queue, the prompt cache and the
  status; what differs between their texts is in one place. Muse runs with the loop stop as its only repetition guard.
- Server: a SIGTERM stops the running and the queued requests, so a shutdown does not wait for a reply.
- The status shows the prompt being read inside a pass, and no speed for a reply without reasoning is counted as thinking.

## 0.5.0 - 2026-12-20

Documents on the Mac: PDFs and pictures become Markdown, and chats search and read the documents that are switched on.

Mac:

- Document OCR: `micrinf ocr` turns PDF, PNG and JPEG files into Markdown or JSON, with their text, tables, formulas
  and pictures. The models (PaddleOCR-VL-1.8 with INT8 weights and PP-DocLayoutV4, about 1.2 GB) are a separate
  download and use about 3 GB of memory, only while converting.
- App: a Documents panel (⌘D) that converts dropped or chosen files, shows each page next to its result and keeps Markdown
  files as they are. Settings has the OCR model with a switch, and the models are listed with their family.
- App: chats can search and read the converted documents that are switched on, and answer with the document and page.
  - The model searches before it answers, reads whole pages and as many as fit, and is told which pages it has not read
    yet. The chat shows the pages that were read.
  - The text is read by a helper process that the macOS sandbox limits to these documents.
  - The line above the input recommends a model of 2.5 bits or more for documents.
- App: web addresses in chats and documents are plain text that can be copied, and remote pictures are not loaded.
- One model in memory at a time: a second server or chat that would not fit beside the first one no longer starts, also
  with another port or state directory. The app offers to stop the other server, and asks before a start when other
  programs leave too little memory.
- Fixed: a long conversation with images could stop with "image rows fall into the last tokens" when a saved position
  (every 16,384 tokens) or the end of a chunk was inside an image.

Mac and Linux:

- Server: `cache_control` on a message of `/v1/chat/completions` keeps the state at the end of that message, so another
  conversation with the same start reads only what follows. (Not tried on a CUDA GPU yet.)

## 0.4.0 - 2026-12-18

Images on the Mac, in the app, through the API and with a shortcut that asks about a part of the screen. A redesigned
Mac app, Macs with less than 32 GB, fewer script switches in the global mode, and the 1.9-bit model on Linux.

Mac:

- Images: a model with its vision part (`vision/`, 0.9 GB) reads PNG and JPEG images. In the app, drag, paste or attach
  them (HEIC and other formats are converted). Through the OpenAI and Anthropic APIs, send them as base64: at most 32
  images of 16 MiB each, 64 to 1,536 tokens per image. A model downloaded earlier gets the vision part with
  `micrinf download --vision` or with "+ images" in Settings › Model. A conversation with images decodes without
  speculation and stays in memory (not on the SSD tier).
- Capture and ask: ⌥⇧4 captures an area of the screen into a small panel to translate, explain, extract the text or ask
  a question of your own. The picture can be copied or saved, and the conversation continued as a chat. The shortcut
  and the buttons can be changed in Settings.
- App:
  - Settings save as they change; an invalid or failed save keeps Settings open and says why.
  - Appearance: Auto, Light or Dark.
  - File and Chat menus that show their shortcuts.
  - A getting-started card that asks for the permissions the shortcuts need, one at a time.
  - The quick panel and the capture panel can be moved by dragging their top strip.
  - The model loading log is six lines high.
  - Long lines of code in the quick panel wrap.
- The server no longer asks for 32 GB of memory. What decides is whether the model and at least a 32K context fit, and
  the first run recommends the largest model that does. Without `--max-context` the context is 65536 tokens or the
  largest size that fits; a size given is never changed. (Not tried on a real Mac with less than 32 GB yet.)
- The context size is a slider in the app, from 32K to the most that fits, with a recommended size and the memory it
  takes.
- How much of the model's routed experts stays locked in memory can be chosen, 0 to 100 % (Settings > Context size >
  Advanced settings, `--lock-experts`, `POST /engine/v1/memory`), without a restart. The rest can make room for other
  apps between answers; while it answers, the model needs all of its memory.
- Fixed: after one restart of the server from the app, later ones (another model, another language mode) were ignored,
  and stopping the server started it once more.
- Saved chats are readable by their user only.

Mac and Linux:

- Global mode: a token that switches into a script the request does not use (교토议定书 in a Korean answer) gets a
  penalty, on by default (`--foreign-penalty`, default 4, 0 turns it off). A script the request contains or names
  ("translate into Japanese") gets a quarter of it. Code, the text right after "(", requests with images, and single
  Greek letters used as symbols (π, μm, Ω) are left alone. Speculative decoding gives the same tokens as plain decoding
  with it. Measured with the 3.8-bit model on the Mac: without the penalty 28–35 % of 54 answers switched; with it,
  4–5 % of 102 long Korean answers and none of 9 English, Japanese and Chinese answers, while all 20 answers that need
  another script (translations, quoted text, symbols) still contain it.
- Support for the formats of earlier model editions is gone (the FP8 and the first trellis n-gram table, the 4-bit
  `lm_head` copy, INT8 and INT4 dense layers, the first expert records). Every published model keeps working. A folder
  of an earlier edition is refused with a message that says to download the model again.

Linux (CUDA):

- The 1.9-bit CUDA model (`Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Cuda`, about 34 GB), the smallest, with the lowest
  quality. It needs 0.4.0 or later.
- The 6-bit CUDA model is retired.
- With several answers at once, the engine read past the end of a buffer while it started, and kept about 1 GB of GPU
  memory for data it never used. Both came from the 4-bit `lm_head` copy.
- A remembered folder of the retired 6-bit model, or of a custom earlier-edition folder, no longer blocks the start: the
  server chooses an installed current model, or asks to download one. A same-name folder of an earlier edition is
  updated in place by `micrinf download`.
- Tests that exist for the Resident strategy only report "not applicable" on an Offload GPU (RTX 3080), and
  `check-cuda.sh` shows the strategy and counts them.
- README: RTX 3080 speeds of the 1.9-, 2.5-, 3.8- and 5.2-bit models, measured the way the Mac figures are.

After the update on the Mac:

- Installed models keep working. To read images, a model downloaded before 0.4.0 needs its vision part (0.9 GB):
  "+ images" in Settings › Model, or `micrinf download --vision`.
- macOS asks again for the Accessibility permission, which the quick panel needs to read the selected text, after every
  update. Capture asks for the Screen Recording permission at its first use; reopen the app after allowing it.
- Answers in the global mode can differ from 0.3.3 because of the script penalty; `--foreign-penalty 0` turns it off.

## 0.3.3 - 2026-12-17

A quick panel for text selected in any app, a smaller model, and faster prompts and answers on the Mac. New editions of
the 2.5-, 3.8- and 5.2-bit models on Linux.

Mac (installed models keep working: no download needed):

- Quick panel: select text in any app and press ⌥⇧Space to translate, explain, rewrite or correct it, or to type a
  request of your own. ⇧Enter asks further about the answer. The buttons and the shortcut can be changed in Settings.
- New 1.9-bit Mac model, the smallest: 23.7 GB on disk and about 13 GB of memory at 64K context, with lower quality
  than 2.5-bit (KLD-11 from BF16 0.3421, 2.5-bit 0.1991). 3.8-bit stays the default.
- Faster prompts on an M5 MacBook Air (32 GB) with the 3.8-bit model: the first token of a 2,048-token prompt after
  1.38 s (1.62 s before), of a 20,480-token prompt after 15.5 s (18.8 s).
- Faster decoding and verification passes: more weights and keys are read once for several tokens, and text copied from
  the context is proposed without the draft model.
- Several answers at once keep their DFlash 2 drafts. Total speed with the 3.8-bit model against passes without drafts:
  two answers +19 %, three +21 %, four +12 %.
- The same prompt gives the same answer, with sampling off, also while another answer is written. A long prompt used to
  be read in other parts then.
- The app shows the reading speed while a prompt is read, and how warm the Mac is (Cool, Warm, Hot, Very Hot).
- Steadier start when memory is short: the model's memory is locked step by step while it is read, and a first GPU step
  without enough memory is tried again.

Linux (CUDA):

- The 2.5-, 3.8- and 5.2-bit CUDA models have new editions with the `korean` and the `global` mode (`micrinf serve --mode
  global`): about 37, 44 and 50 GB. `micrinf download` updates a folder in place and then deletes the files of the
  earlier edition. A folder of an earlier edition is shown as "update required". The 6-bit model is unchanged.
- The projections and the output head run directly from their compressed weights on the GPU.
- RTX cards: the experts of the next layer are fetched ahead, and the least used ones leave the GPU first. An RTX 3080
  10 GB with the same 2.5-bit model takes 6 to 12 % less time per token.

Both: request bodies are limited to 64 MB (512 MB before).

After the update on the Mac:

- Text can differ from 0.3.2, as the prompt kernels sum in another order; the distance from BF16 is the same within the
  measurement (0.0660 and 0.0650 on 24 documents).
- Each saved conversation is read once from the beginning when it is continued.
- macOS asks again for the Accessibility permission, which the quick panel needs to read the selected text, after every
  update.

## 0.3.2 - 2026-12-15

Faster first token on the Mac. Same models, same output: no download needed.

- Read the first chunk of a prompt ahead of the GPU. Its embedding and n-gram rows are read once each, in
  aligned blocks, from the moment the request is planned.
- Send the first token before the draft model prepares its first block. The second token follows about 40 ms
  later than before; the time for a whole answer does not change.
- Give each weight format its own expert kernel in the prefill.
- On an M5 MacBook Air (32 GB) with the 3.8-bit model, the first token of a 2,048-token prompt comes after
  about 1.65 s (1.9 s in 0.3.1), that of a 200-token prompt after 0.27 s (0.31 s). Prompts of 20,000 tokens take
  about as long as before.

## 0.3.1 - 2026-12-14

- Choose 2.5-bit, 3.8-bit (default) or 5.2-bit in the Mac app and CLI. All three offer korean and global
  language modes and include DFlash 2. The 3.8-bit model from 0.3.0 needs no download.
- Update older Mac model folders and resume interrupted downloads with verified progress.
- Select greedy decoding in the app. Use server timing for live prompt speed.
- Release memory locks after ten idle minutes and resume on demand. On 16 GB and 24 GB Macs, routed experts
  stay pageable. Memory estimates account for streamed embeddings and the selected draft.
- Recover once from repetitive reasoning or repeated prose in chat. Preserve long literal strings in
  recognized code spans and tool calls.

## 0.3.0 - 2026-12-14

The Mac version of the 3.8-bit model: new trellis formats for the experts and the dense tensors, and two output
heads (korean / global). Speculative decoding with a DFlash 2 draft model and tree verification. A new speed line under
each reply and more thinking options.

### Mac

- **New 3.8-bit Mac model: download it again.** The 3.8-bit model ([Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac),
  updated in place) is now the Mac version: the experts, the dense tensors, the n-gram embedding and the lm_head are
  trellis-coded in formats made for the Mac's GPU. 0.3.0 runs this model only; a 3.8-bit model downloaded with 0.2.x
  must be downloaded again (the app's Settings › Model, or `micrinf download`). The 2.5-bit, 3-bit, 5.2-bit and 6-bit
  models follow in the new format with later releases; models of the 0.2.x formats are not supported by 0.3.0.
- **The output changes once:** the new model gives other greedy answers than the 0.2.x model did; with the same model
  and version, greedy answers stay identical with and without speculative decoding.
- **Language mode korean / global:** the 3.8-bit model has two output heads. `korean`: a vocabulary tuned for
  Korean, English and code (148,104 tokens), slightly faster; `global`: all 248,320 tokens, ~3-5 % slower decode.
  Only the chosen head is loaded. Until one is chosen, a Mac with a Korean language or region starts in `korean`,
  others in `global`; the last choice is remembered (the app's settings; `/mode` in the chat). `micrinf --mode global`, `serve --mode` (alias `--lm-head a|full`), `/mode` in the
  chat, Settings › Language mode in the app. In the global mode the built-in system hint keeps only the sentence
  against unneeded English words in Korean answers.
- **DFlash 2 speculative decoding, on by default:** a DFlash 2 block-diffusion draft model (Inco AI's
  `incoai/Qwen4-35B-A3B-DFlash2`, included in the model's `dflash2/` folder) proposes several tokens per cycle, and
  the model verifies a tree of up to 16 of them in one pass that branches where the draft is unsure. Greedy and
  sampled requests both use it; greedy output is identical to plain decoding and sampled tokens follow exactly the
  distribution of plain sampling. Without the draft the model's MTP head drafts, as before. `--speculate
  auto|dflash2|mtp|off` (default `auto`), `--draft <dir>` for another draft, `--draft-tree N` (default 16); the app's
  Settings › Speculative decoding; `micrinf status`, the chat's status bar and the app's top bar, status bar and Settings show which one runs. See
  [docs/server.md](docs/server.md#speculative-decoding).
  On an M5 MacBook Air (512-token greedy answers): about 68 / 64 / 75 tok/s in English / Korean / code with the
  default DFlash 2 trees, against 56 / 55 / 56 with the MTP head.
- **Speed line:** the line under a reply is now `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048
  cached) | Gen 34.6(~44.3) T/s (240 toks)` (total, thinking time, prompt speed average (~fastest chunk) and
  prefilled/cached tokens, generation speed average (~fastest second) and tokens) for the whole reply, shown when the
  reply ends (the status bar has the live figures meanwhile), measured by the server and also sent to clients
  (`usage.micrinf`).
- **Thinking options:** effort `off · low (2K) · high (16K) · xhigh (32K) · max (∞)` (`max`: no thinking budget); the
  last effort is remembered; the thinking text shows as `auto`, `show` or `hide` (default `hide`: a one-line header;
  Ctrl+T expands it), under the app's message box (bottom left, next to the effort) and in Settings, and with
  `/thinking` in the chat.
- **App: models folder.** Settings › Models folder (at the top) is the folder that holds the models (default
  `~/.micrinf/models`; downloads go there and `micrinf download` uses it too); the model table below lists the models
  in it, a folder there may be a symbolic link to the files elsewhere, and the language mode is its own row under the
  table. An older setting that named a model folder becomes its parent folder. The update check is on unless turned
  off.
- **App: Settings page.** Korean / English display language (Settings, top right; applies at once). Section tabs
  (Models, Server, Replies, Advanced, Connect other apps, About) and a search box; a bar at the bottom shows how many
  changes are not saved yet (Save / Revert) and closing with unsaved changes asks first; fields that apply at once
  (model, language mode, context size, language) are tagged, the ones that need a restart keep their tag; KV cache,
  port, API key, requests at once, Beyond memory (SSD) and manual sampling are under a folded "Advanced"; long hints
  are one line with "more"; "Current status" groups memory, context use (bar), thermal state and the requests in
  flight (table). The chat's status bar no longer repeats ready / DFlash2 / language mode; the language mode (korean /
  global) is shown in the top bar next to the model.

### Fixes

- `micrinf download` into a folder of an older version replaces every file that differs, also when its size is the
  same (checked by SHA-256), and lists the files of the older version that are no longer needed. The model check
  refuses an expert store whose parts come from two versions, with a hint to download again.
- Conversations kept on disk across restarts (the persistent prefix cache) are restored only for the model that
  computed them: after the model is downloaded again in place, the old model's conversations are dropped instead of
  being reused.
- The server keeps a model folder's path as given (a symbolic link is not resolved), so a link in the models folder
  is shown and remembered under the model's name.
- Speculative trees no longer fail with "context full" in the last cycles before the context limit.
- Verify passes read the embedding table without re-reading its metadata (about 10 ms less per tree cycle).
- The memory estimate counts the files the engine loads (the selected output head, the n-gram tier, the draft).
- Malformed model files and request fields are errors instead of crashes or silently ignored options; a `null` field
  of an OpenAI request no longer hides its default.
- A thinking budget never exceeds the one asked for, and a pinned effort's budget applies when it equals the
  request's.
- App: one server restart at a time (shown as "stopping"); an invalid custom context size no longer stalls Settings;
  no emphasis inside link URLs in answers; the live prefill speed no longer comes from the client's own timing.
- A GPU synchronization fix in the fp16 GEMV kernels (same results).

### Linux

The server and download changes (speed line, thinking options, fixes) apply; the CUDA engine and its models are
unchanged.

## 0.2.7 - 2026-12-12

Linux only; the Mac app and engine are as in 0.2.6.

- **2.5-bit CUDA model in the model choice** ([Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda)):
  the smallest edition can be chosen at the first run and with `micrinf download --repo` (its files need 0.2.6 or
  later).

## 0.2.6 - 2026-12-12

The 2.5-bit Mac model is out (the smallest, and faster than 3.8-bit on the Mac); Linux reads the newer model file
formats and the RTX 3080 reads long prompts faster. The published 3.8bit model runs as before: on Jetson Thor its
outputs are identical to 0.2.4's and 0.2.5's.

### Mac

- **2.5-bit Mac model** ([Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac)):
  about 15.5 GB of memory at 64K (3.8-bit: about 22 GB) and about 30 GB on disk. Answers on an M5 MacBook Air: 61 / 58
  tok/s in English / Korean (3.8-bit: 53 / 51). It can be chosen at the first run, in Settings › Model and with
  `micrinf download --repo`. Its experts use a record format made for the Mac, which this version reads (expert
  formats 192..255); 0.2.5 and earlier cannot open it. KL against BF16 is equal or slightly lower than the 2.5-bit
  CUDA build. Knowledge questions may show a few more factual slips than with 3.8-bit.
- The routed-expert kernels decode the new formats at 8.8 / 9.2 / 10.1 us per expert at 2 / 2.5 / 3 bits (13.5 /
  13.6 / 13.8 with the 0.2.5 formats; synthetic banks, M5 Air); all other formats are unchanged and bit-identical.
- 3-bit Mac model: still coming soon.

### Linux (CUDA engine)

- **New model file formats (Linux):** the CUDA engine reads three formats used by smaller editions of the model. Model
  files that use them need 0.2.6 or later:
  - **fmt2 expert records:** tail-biting trellis records with a bit rate per part (gate/up and down separately),
    from 1.5 to 6 bits per weight. On an RTX 3080 their slots are grouped into a few size classes, so less VRAM is
    lost to rounding.
  - **INT8 embedding:** `model.embed_tokens` as 8-bit values with scales and biases, 0.52 GB instead of 1.02 GB.
  - **Quantized MTP head:** the speculative-decoding head's experts as a small expert store (`mtp/experts/`) in any
    record format.
- **RTX 3080: faster long prompts.** While one chunk of a prompt is computed, the n-gram rows of the next chunk are read
  from the SSD (the RTX machine keeps only the table's RAM tiers). First token of an 8K prompt with the 3.8bit model:
  4.79 s in 0.2.5, 4.17 s now (Jetson Thor keeps the whole table in RAM: unchanged).
- **RTX 3080: the CPU's share measured at start-up.** The server times the CPU experts of every record format on this
  machine's cores (about 0.01 s) and splits the work between the CPU and the GPU by those times instead of built-in
  constants; it logs them, and leaves the CPU experts off when the CPU is slower than reading the record over PCIe.
  Prompt experts that find a free VRAM slot now stay there. Answer speed with the 3.8bit model is unchanged within
  run-to-run noise; with the smaller editions, 4 requests at once are 3-6 % faster.
- **Start-up check: the expert store against its own index.** `experts.bin` must reach the end of the last record
  in `index.npy`, so an incomplete download of a smaller edition is caught (0.2.5 checked only a 4 GiB floor).
- **Fix: an out-of-memory error on a 10 GB GPU** with a quantized MTP head (CUDA graphs had no memory left after the
  expert slots).
- Developers: `micrinf-cuda-gen` rejects unknown options instead of ignoring them.
- **Model choice on Linux:** the published 5.2-bit and 6-bit CUDA models can be chosen at the first run and with
  `micrinf download --repo` (only 3.8-bit was offered).
- **Update notice on Linux:** says how to upgrade there (the `install.sh` line) instead of only linking the release.

## 0.2.5 - 2026-12-12

The Mac gets a choice of models and the first run asks which one to download; the server changes apply to every
platform.

- **Model choice:** Settings › Model lists the published Mac models as a table by bits (memory at 64K, size on disk,
  state). The 5.2-bit and 6-bit models (about 27.5 / 31 GB of memory, for Macs with 48 GB or more) can now be chosen
  and downloaded; the 4-bit model is no longer offered (a folder already downloaded still runs). Fixes #7: the
  5.2-bit Mac model could not be chosen with `micrinf download --repo`.
- **3-bit and 2.5-bit Mac models: coming soon.** This version runs them (about 18 / 15.5 GB of memory at 64K, the
  same speed as 3.8-bit): the engine reads their expert stores (fmt2 records: tail-biting trellis formats with a
  rate per part), the INT8 `embed_tokens` and the MTP head's routed experts from `mtp/experts/`. They are listed as
  coming soon and cannot be downloaded until their repositories are public.
- **First run: you choose the model.** Nothing is downloaded until you pick one. The app shows the model table with
  the recommended 3.8-bit selected and a Download button; the first `micrinf` / `micrinf start` / `micrinf serve` in
  a terminal lists the models and asks (Enter: the recommended one); without a terminal (scripts, CI) it downloads
  nothing and names the `micrinf download --repo` commands. The choice is remembered (`model_dir` in
  `~/.micrinf/app.json`, shared by the app and the CLI) and starts directly from then on; if its folder is gone, a
  model already downloaded in `~/.micrinf/models` is used. A 3.8-bit model already downloaded starts as before.
  The app's settings file follows `$MICRINF_HOME`.
- **App:** ↑ / ↓ in the message box bring back earlier requests, like a shell history.
- **Update notice:** once a day the app and the interactive `micrinf` / `micrinf start` look for a newer release
  (one request to api.github.com, in the background) and say how to upgrade (`brew upgrade --cask micrinf`, or the
  release page); the app's notice can be dismissed per version. Nothing is downloaded or installed. Off with
  Settings › Updates or `MICRINF_NO_UPDATE_CHECK=1`.
- **Thinking budget:** thinking that runs too long (at effort low the model could circle in its thinking for
  paragraphs) is ended with Qwen's early-stop sentence after 2048 / 16384 / 32768 tokens at effort low / high /
  xhigh, and the model then answers. `--think-budget` changes the budgets; requests can set their own
  (`thinking.budget_tokens`, `thinking_budget`). See [docs/api.md](docs/api.md#thinking-budget).
- **mlock respects the system's wired total:** a lock that would leave less than 3 GB below the wiring limit is
  shortened or skipped, with a warning. Two servers that each locked about 22 GB could wire all memory and panic the
  kernel.
- **Two routed-expert kernel speed-ups (bit-identical):** the down projection's input Hadamard runs in one
  simdgroup (2-row verify 16.1 -> 15.2 us per expert on synthetic banks, M5 Air), and the gate/up inputs are read
  from device memory without staging (gate/up decode 9.0 -> 8.8 us per expert).
- **Fix:** `micrinf-gen --mtp` panicked since the paged KV cache.
- **Removed:** the option aliases `--fake-runner` and `--capacity` (use `--fake` and `--max-context`), and the
  fallbacks for files of builds before 0.1.0 (state in `~/.cache/micrinf`, app settings in
  `~/Library/Application Support/Micrinf`, a model in `~/models`, the old 8080 default port).

## 0.2.4 - 2026-12-12

Linux (the CUDA engine) gets the RTX 3080 speed-ups; the server fix applies to every platform, the Mac included. The
Mac engine is as in 0.2.3.

- **Fix: English questions answered in Korean.** The server added two Korean-centric system hints (no Hanja / kana,
  natural Korean words) to every chat request, and they pulled short English questions into Korean answers: 59 of 100
  sampled answers to five short English prompts started in Korean with the 3.8bit model on Jetson Thor (28 of 100
  with 5.2bit). The hints are now added only when the conversation contains Hangul. The server is shared by every
  engine, so this applies to the Mac app too.
- **RTX 3080: about 11 % faster answers** (teacher-forced decode of 2,336 tokens, 3.8bit, 128K context: 82.8 / 84.5
  tok/s cold / warm in 0.2.3, 93.1 / 93.9 now):
  - The experts kept in VRAM follow which ones are actually used: 6-bit experts are 12 % of the 3.8bit model's records
    but carry 35 % of the traffic, and they used to get slots by count. `MICRINF_OFFLOAD_REBALANCE=0` keeps the old
    split.
  - The split of work between the CPU and the GPU uses measured CPU times per expert format instead of their sizes.
  - The n-gram rows read from the SSD (the RTX machine keeps only the table's RAM tiers) are read by threads that
    stay, instead of a new thread per row: ~1 ms less per token.
  - The per-layer planner of the expert slots loads its inputs in parallel (0.5 ms of a 11 ms step before).
  - The first token of an 8K / 16K prompt: 4.90 / 9.83 s to 4.77 / 9.64 s. KL against BF16 unchanged within noise;
    the last two changes give identical outputs.
- **Faster prompt reading with the 6-bit n-gram table:** the rows of a prompt chunk are decoded on several threads
  (identical results).

## 0.2.3 - 2026-12-11

Linux (the CUDA engine) only; the Mac app and engine are as in 0.2.2.

- **Fix: later turns of long conversations on Linux.** When a prompt continued a conversation past about 2,000
  tokens at a position that was not a multiple of 4, part of the attention index for that stretch was left unset, and
  the answers of later turns could drift. Affected Jetson Thor and RTX since 0.1.2.
- **Shared prompts on an RTX 3080:** two requests that start with the same text now share that part of the context
  memory there too, as on Thor: with a 20K-token shared prompt the second request starts answering after 0.75 s
  instead of 12 s, and both conversations take 0.32 GB of context memory instead of 0.71 GB.
- **RTX 3080: memory back after a conversation ends.** A new conversation replacing a long one gives that one's
  context memory back to the experts: single requests after a 33K-token conversation run at about 77 tok/s again
  (were 71-73).
- **Smaller n-gram table on Linux:** the CUDA engine reads a 6-bit trellis n-gram store (`ngram-trellis/`, made from
  the BF16 table by `tools/ngram-trellis/convert.py`) when the model has one: 16.0 GB instead of 20.5 GB in FP8
  (Jetson Thor keeps it whole in RAM), and 1.6 GB instead of 2.05 GB for the RAM tiers of an RTX machine. Each row's
  error against the BF16 table is below FP8's: 0.38x on average, and no row is worse. The teacher-forced KL against
  BF16 is unchanged within noise (-0.0009, 95 % CI [-0.0022, +0.0002]). The decode speed on the same tokens and the
  load time are unchanged. `MICRINF_NGRAM_FORMAT=fp8` reads the FP8 table instead.

## 0.2.2 - 2026-12-10

Linux (the CUDA engine: Jetson Thor, RTX) gets the 0.2 features; the Mac app and engine are as in 0.2.1.

- **Several requests at once on Linux:** the Mac's scheduler now drives the CUDA engine: `serve --max-concurrency N`
  (Jetson Thor 4 by default, up to 32; RTX 3080 2, taking turns). The priority header `x-micrinf-priority`, short questions between
  the chunks of a long prompt, a long prompt read at about half speed beside answers, and the requests in
  `micrinf status` / `/engine/v1/status` work as on the Mac. Up to 4 answers written together give the same tokens as
  one at a time; on Thor about 95 tok/s in total for 4 (about 83 alone) and about 215 for 32; on an RTX 3080 about
  80 for 2 (about 40 each). `--max-batch` is now an alias of `--max-concurrency`.
- **Shared prompts on Linux:** requests that start with the same text share that part of the context memory and read
  it only once: three Claude Code subagent requests with the same ~23K-token prompt read it once.
- **Conversations kept on disk on Linux:** a conversation pushed out by others moves to the disk and comes back
  without reading it again; when the server stops, the recent conversations are saved (`~/.micrinf/kvcache`, up to
  4 GB) and resume after a restart: the next answer to a 21K-token conversation starts after about 0.1 s of reading
  instead of 10 s.
- **Longer context on Jetson Thor:** 256K tokens by default (was 128K), up to 1M in memory (experimental: reading a 1M
  prompt takes about 15 minutes, then answers come at about 38 tok/s). The context memory per token is 18 % smaller.

## 0.2.1 - 2026-12-10

- **No more starved prompts:** while one request is answering, a long prompt from another client (Zed's or Claude
  Code's ~16K tokens) is read at about half its usual speed instead of about a fifth. The priority (`x-micrinf-priority`,
  the app's chat first) now applies while prompts are read; answers being written share the time equally, and a new
  request still starts at once.
- **Beyond memory (SSD) no longer forces one request at a time:** with **Settings › Beyond memory (SSD)** on
  (`--kv-tier ssd`), requests run side by side as usual. Only a conversation that does not fit in memory runs alone
  (the others wait for it, and it waits for them); the app's Settings, the menu bar and `micrinf status` say "one at a
  time" while that happens. With a context that fits in memory the option changes nothing.
- **Memory pinned after a restart:** `micrinf stop` (and the app's restart) waits until the stopped server's memory is
  released before a new one starts, and a new server retries pinning its memory within its first minute instead of
  only after the Mac has been idle.
- **Faster stop:** stopping the server while it answers no longer waits 30 seconds.
- **Safer:** `micrinf stop` signals only a real Micrinf server (a stale state file can no longer stop another
  program); a damaged saved conversation is skipped instead of stopping the engine; fixes from a review of all
  low-level (unsafe) code, among them GPU memory that was not freed after a long SSD conversation and a race that
  could load the wrong page in that mode.
- **Linux install:** `install.sh` installs the latest release (it was pinned to 0.1.2); Linux otherwise works as 0.2.0.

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
