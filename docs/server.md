# Server and CLI

The `micrinf` command runs the chat, the background server and the model download. The Mac app uses the same server. One server
runs one model at a time: Qwen4-35B-A3B (the editions below) or, from a model folder, Muse Glimmer ([below](#muse-glimmer)).
The HTTP APIs and how to connect Zed and Claude Code are in [api.md](api.md).

## Commands

```sh
micrinf                          # chat in the terminal (starts the server in the background if needed)
micrinf -p "What is a B-tree?"   # one answer on stdout; `-p -` reads the prompt from stdin
micrinf start                    # start the server in the background (loads the model, about 24 GB)
micrinf start -- --port 9000     # ... with serve options after --
micrinf stop                     # stop it; returns once its memory is free (a new server can then pin its own)
micrinf status                   # running? url, model, memory, context, active requests, last reply's speed
micrinf download                 # the model (3.8-bit, about 46 GB, resumable; see Models below)
micrinf download --vision        # only the vision part (0.9 GB) of a model downloaded earlier, so it can read images
micrinf context 128K             # change the running server's context size, keeping the conversation
micrinf context                  # current size and the memory of each size
micrinf stats                    # usage statistics of a server started with `start -- --stats`
micrinf serve                    # the server in the foreground (Ctrl+C stops it)
```

In the chat, `/help` lists the commands: `/effort high` turns thinking on (`/effort` alone lists the efforts with
their thinking budgets: `off, low (2K), medium (8K), high (16K), xhigh (32K), max (∞)`; Muse Glimmer has `low` to `xhigh`), `/thinking auto|show|hide` chooses how
the thinking text shows (default `hide`: a one-line header; Ctrl+T expands it), `/compact` summarizes a long
conversation, `/reset` starts a new one, `/save file.md` exports it. `/mode korean|global` switches the language mode
of a model with two output heads (see [Language mode](#language-mode)). The last `/effort`, `/thinking` and `/mode` are
remembered for the next chat (`~/.micrinf/chat-prefs.json`). Ctrl+C stops a reply; press it twice to quit.

## Models

The first `micrinf`, `micrinf start` or `micrinf serve` without a model lists the published models and asks which one
to download (Enter: the recommended 3.8-bit). The choice is remembered as `model_dir` in `~/.micrinf/app.json`, the
same setting as the app's Settings › Model, and starts directly from then on; if that folder is gone, a fully
downloaded model in the models folder is used (and remembered) instead. The models folder is `~/.micrinf/models`
unless the app's Settings › Models folder names another (`models_dir` in app.json; `micrinf download` uses it too). A
model folder there may be a symbolic link to the files elsewhere: it is used through the link, under its name. Without a terminal (scripts, CI, a pipe)
nothing is downloaded: the error lists the `micrinf download --repo` commands. `--model <dir>` or `$MICRINF_MODEL`
overrides the choice.

| Model | `micrinf download --repo` | Memory at 64K | On disk |
|---|---|---|---|
| 1.9-bit | `Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Mac` | about 13 GB | 24.6 GB |
| 2.5-bit | `Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac` | about 15 GB | 38.7 GB |
| 3.8-bit (default) | `Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac` | about 22 GB | 45.7 GB |
| 5.2-bit | `Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac` | about 27.5 GB | 51.4 GB |

Use Micrinf 0.3.1 or later for the 2.5-bit and 5.2-bit Mac editions, and 0.3.3 or later for 1.9-bit. We recommend at least 48 GB of
memory for 5.2-bit. Update models from 0.2.x in Settings or with `micrinf download --repo` and the repository
name above. The 3.8-bit model from 0.3.0 still works.

**Images (Mac, Micrinf 0.4.0 or later):** a download includes the vision part (`vision/`, 0.9 GB), which lets the model read images. A model
downloaded without it gets it with `micrinf download --vision [--repo <repo>] [--dir <folder>]` (or from the app, in
the chat or Settings › Model), then a restart of the server. The command reads, checks and changes nothing else in the
folder, and a stopped run cannot make the model incomplete: run it again to resume.

### Language mode

All four Mac editions offer two language modes. Only the selected
head is loaded:

| Mode | |
|---|---|
| `korean` | vocabulary tuned for Korean, English and code (148,104 tokens), slightly faster |
| `global` | all 248,320 tokens (every language), ~3-5 % slower decode |

`micrinf --mode global` (or `micrinf start -- --mode global`, `micrinf serve --mode global`; `--lm-head a|full` is the
same) starts it in that mode; in the chat `/mode` shows the mode and `/mode global` switches (the server restarts with
the same options and the conversation is kept; the choice is remembered). The app has the same choice in Settings ›
Language mode (under the model table). Until a mode is chosen, `micrinf` and the app start in `korean` on a Mac whose
language or region is Korean and in `global` elsewhere; `micrinf start` and `serve` without `--mode` start in
`korean`. Models with one head have only `korean`: `global` is refused with an explanation. `micrinf status` and
the status endpoint (`lang_mode`, `lang_modes`) show the mode.

## Muse Glimmer

A Muse Glimmer 1.5 30B model folder (the Hugging Face `config.json` with `model_type` `muse_glimmer`, the quantized layers
and the `dflash2/` draft) is served by the same command, API and app with `--model <dir>`; the server recognizes the
family from the folder. The three editions (2.5-bit, 2.8-bit the default, 3.1-bit) are the same model with other
weights: the server reads the edition from the folder's files. What differs from Qwen4:

- **Context:** 256K (262,144 tokens) by default, up to 1M (1,048,576 tokens). Adjust it live with `micrinf context`.
- The default `--kv-cache int8` uses 6,760 bytes per token for global layers. Use `--kv-cache f16` for BF16
  (13,312 bytes per token). Sliding layers always use BF16. Changing precision can change generated answers.
- **Several requests at once:** up to `--max-concurrency` (4), as for Qwen4 ([below](#several-requests-at-once)). One
  request at a time uses the memory of one; each further request that runs at the same time takes about 0.26 GB more
  (its own sliding-window cache and draft context, made when it is first needed and kept). The prompt cache keeps recent
  conversations (up to 2 GB of cache) and reuses a conversation's start as for Qwen4.
- **No SSD tier, no language modes, no structured output (`response_format`), no `/v1/completions` suffix:** each is
  refused with a sentence that says so.
- **Thinking:** the model always thinks; efforts `low`, `medium`, `high`, `xhigh`, with the same thinking budgets as Qwen4
  ([api.md](api.md#muse-glimmer)).
- **Speed-up:** DFlash 2 drafts with the model's own draft, no MTP.
- **Images:** a `vision/vision-codes.safetensors` file in the model folder lets it read images (up to 2,560 rows each;
  [api.md](api.md#images)). While a picture is computed the server holds about 1.8 GB more. On Macs with
  at least 48 GiB of memory and 3 GiB free in the Metal working set after processing, it keeps the tower weights
  for the next picture. Resizing the context releases them.
- **Guards:** the loop stop only; DRY, system hints, script-switch penalty and bans are off by default.

## Serve options

Pass them to `micrinf serve`, or to `micrinf start` after `--`.

| Option | Default | |
|---|---|---|
| `--port`, `--host` | `8484`, `127.0.0.1` | Address to listen on. |
| `--max-context` | `0` | Context size in tokens (see the table below). 0: the model's default (Qwen4: 65536; Muse Glimmer: 262144, maximum 1048576), or the largest size that fits when memory is short. |
| `--default-effort` | `off` | Thinking effort when a request sets none: `off`, `low`, `medium`, `high`, `xhigh`, `max` (no thinking budget). Muse Glimmer always thinks: `off` is `low`. |
| `--force-effort` | | One effort for every request. |
| `--think-budget` | `low=2048,medium=8192,high=16384,xhigh=32768` | Thinking tokens per effort before the model is told to answer; `0` = no limit ([api.md](api.md#thinking-budget)). |
| `--api-key` | | Require this key (`x-api-key` or `Authorization: Bearer`). |
| `--model <dir>` | the chosen model | Model directory (or `$MICRINF_MODEL`; see [Models](#models)). |
| `--mode` (or `--lm-head a\|full`) | `korean` | Language mode of a model with two output heads: `korean` or `global` ([Language mode](#language-mode)). |
| `--speculate`, `--mtp`, `--draft`, `--draft-tokens`, `--draft-tree` | `auto` | Speculative decoding ([below](#speculative-decoding)). |
| `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` | by mode | Server defaults when a request sets none. |
| `--force-sampling` | | Ignore the request's sampling values (Claude Code sends `temperature: 1`). |
| `--no-system-hint`, `--script-penalty 0`, `--foreign-penalty 0`, `--dry-multiplier 0`, `--loop-stop 0` | | Turn off the guards described in [api.md](api.md#built-in-guards-chat-requests). Without them the defaults of the model apply: Qwen4 the DRY penalty (0.8) and the loop stop (8 repeats), Muse Glimmer the loop stop only (DRY off). The `--dry-*` and `--loop-stop` options set either model's value. |
| `--kv-tier ssd` | off | Contexts larger than memory, with the attention cache on the SSD ([below](#contexts-beyond-memory-experimental)). Mac only, Qwen4 only. |
| `--max-concurrency` | `4` | Requests answered at once, 1-4 ([below](#several-requests-at-once)), for both models. The app starts the server with its setting (4 by default). On Linux with RTX, the default is 2. See [cuda.md](cuda.md). |
| `--slots` | `4` | Conversations kept in the cache. |
| `--stats` | | Collect usage statistics (`micrinf stats`). |
| `--idle-unlock-minutes` | `10` | On Mac, release memory locks after this many idle minutes. Set to 0 to keep locks. The server retains the prefix cache and resumes automatically on the next request. Paging may delay the first response. |
| `--no-mlock` | | Do not pin the model in memory (it may then be slow after idling). |

On Macs with less than 32 GB, Micrinf leaves routed expert weights pageable by default. It still tries to lock fixed weights, shared experts, KV buffers and CPU data within the system limits. This does not reduce the GPU memory required to run the model. `--lock-experts 50` keeps half of the routed experts locked on any Mac (0 to 100 percent): macOS may move the rest out of memory between requests when other apps need it, and the next answer then starts later. The app has the same setting under Context size > Advanced settings, and it applies without a restart.

The first start with DFlash2 times two ways of checking its drafts (about one second), keeps the faster one for this Mac and saves it in `cache/verify-sums.txt` in the state directory. If that is the one with plain GPU cores, this first start reads the model a second time. It is timed again when the Micrinf version, the model, the macOS build or the GPU changes. `MICRINF_VERIFY=cores` (plain GPU cores) or `MICRINF_VERIFY=mixed` (with the matrix units) picks one without timing. DFlash2 also drafts text that repeats the conversation, from 8 matching tokens on: `MICRINF_TREE_LOOKUP=<n>` (3 or more) sets that number and `MICRINF_TREE_LOOKUP=0` turns it off.

Chat requests from the app, OpenAI Chat Completions and Anthropic Messages can recover once from repetitive
reasoning or a repeated sentence in prose. Recovery skips tools and structured output. A correction uses the
live KV state and counts toward the token limit. The instruction stays private, so the next turn may need to
read the conversation again. Disabling both DRY and loop stop disables recovery as well.

`micrinf serve --help` lists every option.

## Speculative decoding

Answers are generated with drafts that the model checks in one pass: the greedy output is identical with and without
them, and sampled tokens follow the same distribution. By default (`auto`) the server uses the DFlash 2 draft model
that comes with each Mac model (its `dflash2/` folder) and verifies trees of up to 16 drafts per cycle; a Qwen4 model
folder without it uses the model's own MTP head (the server says so in one line). Muse Glimmer uses the DFlash 2 draft in its
own `dflash2/` folder and has no MTP head. `micrinf status`, the status
endpoint (`speculate`: `dflash2`, `mtp` or `off`) and the app's status bar show which one runs; the app's
Settings › Speculative decoding chooses `auto`, `mtp` or `off`.

| Option | Default | |
|---|---|---|
| `--speculate auto\|dflash2\|mtp\|off` | `auto` | `auto`: `dflash2` when a draft is found (`--draft` or the model's `dflash2/`), else `mtp`. `dflash2`: the DFlash 2 draft model (Mac only; an error without one); it replaces the MTP head. `mtp`: the model's own MTP head drafts. `off`: no drafts. |
| `--mtp N` | `1` | MTP drafts per cycle (0 = off). |
| `--draft <dir>` | the model's `dflash2/` | The DFlash 2 draft directory (`config.json` and one `.safetensors` file). Without it, the draft that comes with the model (`<model>/dflash2/`) is used. Quantized to INT8 at load. |
| `--draft-tokens N` | `0` | DFlash2 chain: drafts verified per cycle, 0..=7 (0 = chosen per cycle from the measured acceptance). |
| `--draft-tree N` | `16` | DFlash2: verify a tree of up to N rows per cycle (2..=16, larger values are capped at 16; 0 = a chain of drafts). Greedy and sampled requests both use the tree. |

For example `micrinf start -- --speculate mtp` uses the MTP head even when the model has a draft.

## Several requests at once

With `--max-concurrency 2`-`4` (`micrinf start -- --max-concurrency 4`; the app's **Settings › Requests at once**),
that many requests are answered side by side and the rest wait in a queue. Prompts are read in turns, so a short
question no longer waits for a long one to finish, and answers being written are computed together in one pass, each
with its own DFlash 2 drafts: the total speed is higher than one at a time, but each answer is slower while several
run. On the Mac, an answer without sampling is the same as when it is written alone. Each request may use up to
`--max-context` tokens; together they share room for `--max-context` tokens, at least 128K when several run at once.
Requests that start with the same text (Claude Code's subagents and side requests share a ~20K-token system prompt)
share that part instead of holding a copy each. When the room is full, a new request waits, and an idle conversation
is moved to the SSD ([below](#conversations-on-disk)); Muse Glimmer, without the SSD tier, lets it go instead. With Muse
Glimmer, requests one after another stay on the first of its sequences (no memory for the others), and up to 4 answers
being written share one pass with up to 3 drafts each, as trees that share the pass's 16 rows (the answer whose drafts
look surer gets more of them; `MICRINF_MUSE_MERGED_TREES=0`: a line of drafts each; `MICRINF_MUSE_MERGED_DRAFTS=0`: one
row each, to compare; `MICRINF_MERGED=0`: no shared passes, for both models).

The header `x-micrinf-priority` sets a request's place:

| Value | | Without the header |
|---|---|---|
| `interactive` | first, and the largest share while prompts are read | chat requests without tools (the app's chat) |
| `main` | next | requests with tools (Claude Code, Zed's agent), `/v1/completions` |
| `side` | last | Claude Code's short requests without tools (titles, summaries) |

How the time is shared: a new request starts at once (a short prompt's first token, or a long prompt's first part,
does not wait for the others). Prompts being read get the priority shares above among themselves (8 : 2 : 1). Once
a request is answering, it shares the time equally with the other answers, and they are computed together. While
some requests read prompts and others answer, each side gets about half the time: a long prompt (Zed's or Claude
Code's ~16K-token ones) is read at about half its speed instead of waiting behind a long chat answer, and the answer
keeps coming at about half its speed meanwhile. The two take turns, up to 2,048 tokens of the prompt at a time: the
answer pauses for one to two seconds on an M5 MacBook Air, then goes on. The prompt is read in the same parts as when
it runs alone, so its answer does not depend on the other requests.

`micrinf status` and `GET /engine/v1/status` ([api.md](api.md#status)) list the requests being answered.

## Conversations on disk

- **Moved out:** when the shared room is full, an idle conversation is written to the SSD (`$TMPDIR`, up to 8 GB in
  total, only while at least 3 GB of disk stays free) and read back when its next request comes, instead of being
  read again from the start. `MICRINF_KV_SWAP=0` turns this off.
- **Kept across restarts:** at a clean stop (`micrinf stop`, quitting the app) the server saves recent conversations
  in `~/.micrinf/kvcache` (up to 4 GB; conversations of 4K tokens or more), so they continue after a restart without
  being read again. Start the server with `MICRINF_PERSIST_KV_GB=0` (for example
  `MICRINF_PERSIST_KV_GB=0 micrinf start`) to turn it off; delete the folder to clear it.

## Files

Everything lives in `~/.micrinf` (`$MICRINF_HOME` moves it):

```
~/.micrinf/models/       downloaded models
~/.micrinf/server.json   the running server (pid, url); removed when it stops
~/.micrinf/server.log    log of the background server
~/.micrinf/app.json      the app's settings (the default model, context size, ...); the CLI reads the model too
~/.micrinf/claude-code.json   Claude Code settings written by the app
~/.micrinf/kvcache/      saved conversations (above)
~/.micrinf/longctx/      the attention cache of a conversation beyond memory, while it runs
~/.micrinf/cache/, stats/     derived files and usage statistics
~/.micrinf/update-check.json  the last update check (time, latest version)
```

## Memory and context size

Memory used by the server (default 3.8-bit Qwen4 model, estimates; the server prints its own estimate for the model it runs, Muse Glimmer included):

| Context | Memory | Smallest Mac |
|---|---|---|
| 64K (default) | about 24 GB (23 GB with `--max-concurrency 1`) | 32 GB |
| 128K | about 24 GB | 32 GB |
| 256K | about 26 GB | 32 GB |
| 288K (largest on 32 GB) | about 26 GB | 32 GB |
| 512K | about 30 GB | 36 GB |
| 1M | about 37 GB | 48 GB |

Contexts above 128K are experimental. The server refuses a context that does not fit and names the largest one that
does. `micrinf context N` (or the app's Settings › Context size) changes it without a restart; the next restart uses
`--max-context` or the app's setting again. The other models shift these by the difference in their size.

## Contexts beyond memory (experimental)

`micrinf serve --kv-tier ssd --max-context 524288` (or 1048576; the app's **Settings › Beyond memory (SSD)**, then
512K / 1M / Custom) serves contexts that do not fit in memory. Off by default; nothing changes for contexts that fit.

- A conversation larger than the memory's share keeps its attention cache in a file on the SSD (about 5.7 GB at
  512K, 11 GB at 1M, in `~/.micrinf/longctx`, deleted when the conversation ends or the server stops; refused when
  less than 3 GB of disk would stay free). Memory holds the most useful part of it (about half at 512K, a quarter at
  1M on a 32 GB Mac).
- Requests run side by side as usual (`--max-concurrency`) until one does not fit in memory: that one waits for the
  running requests to end, then runs alone, and requests that come meanwhile wait until it ends (`micrinf status`,
  the app's Settings and menu bar say "one at a time"). When the long conversation is idle and another one needs the
  memory, the long one is dropped (it is read again later); long conversations are not kept across restarts. With a
  context that fits in memory the option changes nothing.
- Reading a long prompt is slow: about 20 minutes for 512K tokens on a 32 GB M5 (measured; 1M: about 45-55 minutes,
  estimated). Answers then come at about 20 tokens/s at 512K (measured; 1M: about 17-19, estimated), and a follow-up
  question starts within a few seconds.
- Approximate: each answer token attends to the best parts of the document that are in memory, not always to all of
  them (see the measured quality in the release notes); results can differ slightly from a Mac with enough memory.

## Update check

The app, the interactive chat and `micrinf start` look for a newer release at most once a day, in the background:
one unauthenticated `GET https://api.github.com/repos/Micrinf/micrinf/releases/latest` with the headers
`User-Agent: micrinf/<version>` and `Accept: application/vnd.github+json`, nothing else. The answer's version and
release page are kept in `~/.micrinf/update-check.json`; a failure (offline, rate limit) waits for the next day. When
a newer version exists the chat and `micrinf start` print one line, and the app shows a notice (dismissable per
version) with `brew upgrade --cask micrinf` or the release page. Nothing is downloaded or installed. `micrinf serve`
and `micrinf -p` never check. Off: the app's Settings › Updates (`check_updates: false` in app.json, read by the CLI
too) or `MICRINF_NO_UPDATE_CHECK=1`.

## Troubleshooting

- **"no model is downloaded yet" or "incomplete":** run `micrinf` in a terminal and pick a model, or
  `micrinf download --repo <repo>` (it resumes and completes a download).
- **The server does not start:** read `~/.micrinf/server.log`. It needs an Apple M5 or later, macOS 26 and
  enough memory for the model and its context (32 GB for the default model); `--skip-checks` starts anyway.
- **"already has a model in memory" (Mac):** a server, or a `micrinf chat` that loads the model itself, holds
  `~/.micrinf/model.lock` while it runs. A second one, also with another port, `--state-dir` or `MICRINF_HOME`, starts
  only if both models fit in memory (it then holds a lock file of its own, `model-2.lock`, so a third one counts both). Stop
  the first one as the message says, or connect to it: any number of chats and programs can use one server.
- **Out of memory:** use a smaller context (`micrinf context 64K`) or close other apps.
- **Slow answers after a long session:** the Mac is hot; `micrinf status` shows the thermal state.
- **A client waits:** all request slots are busy (`--max-concurrency`; `micrinf status` lists the active requests),
  or the context is full with other conversations: wait, or use a larger context.
- **Port in use:** `micrinf start -- --port 9000`, and use that port in your clients.
