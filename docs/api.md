# API and connecting clients

The server (`micrinf start`, or the app) listens on `http://127.0.0.1:8484`. Any Anthropic- or OpenAI-compatible
client works with that base URL (OpenAI SDKs: `http://127.0.0.1:8484/v1`). Any `model` name is accepted (the default
id is `qwen4-35b-a3b`, or `muse-glimmer-1.5-30b` for a Muse Glimmer model folder). There is no authentication unless the server runs with `--api-key`; requests from web pages
are refused.

## Endpoints

| Method | Path | |
|---|---|---|
| POST | `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages (streaming or not), token count |
| POST | `/v1/chat/completions` | OpenAI chat completions, with tools and `response_format` (JSON schema) |
| POST | `/v1/completions` | OpenAI text completions; `suffix` for fill-in-the-middle |
| GET | `/v1/models` | the model id |
| GET | `/engine/v1/status` | server, model, memory, the requests being answered and the last reply's speed ([below](#status)) |
| POST | `/engine/v1/context`, GET `/engine/v1/context/plan` | change the context size live; memory per size |
| POST | `/engine/v1/memory` | Mac: `{"lock_experts": 50}` keeps that share (percent) of the routed experts locked in memory; `null`: the default |
| GET | `/engine/v1/stats` | usage statistics (`serve --stats`) |
| POST | `/engine/v1/generate`, `/engine/v1/cancel`, `/engine/v1/shutdown` | used by the `micrinf` chat |

```sh
curl -s http://127.0.0.1:8484/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 512,
  "messages": [{"role": "user", "content": "Explain a B-tree in two sentences."}]
}'
```

**Several requests at once:** up to `--max-concurrency` requests (1-4, default 4) are answered side by side and
the rest wait in a queue. The header `x-micrinf-priority: interactive | main | side` sets which goes first
([server.md](server.md#several-requests-at-once)). Recent conversations are cached (and kept on disk across restarts,
[server.md](server.md#conversations-on-disk)), so switching between clients does not re-read them from the start. On Mac, chat messages may hold images ([Images](#images)). Audio is not supported.

**Marking a shared start** (`/v1/chat/completions` only): a message may carry `"cache_control": {"type": "ephemeral"}`
(on the message, or on one of its content parts). The end of that message, which is the start of the next one, becomes a
checkpoint position whatever `--checkpoint-min-tokens` says, so a later request that begins with the same messages reads
only what follows. At most one per request, the last mark; it is found from the tokens (the message starts counted from
the end), and nothing is saved when it cannot be (for example tool results after the mark, or a continued last
message). The same position again makes no second copy. A sequence keeps at most two marked checkpoints (about 64 MB each, whatever the length of the prompt), which are outside the `--checkpoint-mb` cap (they neither push out other
checkpoints nor are pushed out by them), and at most two saved conversations that continue a mark, which go before any other
saved conversation, so a mark never pushes out the state of a long chat (also when a new request copies the marked prefix from
another sequence, the conversation that sequence held is kept first). A request without a mark is served as before; the
Anthropic endpoint ignores marks (its clients send many).

## Zed

The app's **Settings › Connect other apps** applies this for you. By hand, in `~/.config/zed/settings.json` (Zed asks
for an API key once; any value works):

```json
"language_models": {
  "openai_compatible": {
    "micrinf": {
      "api_url": "http://127.0.0.1:8484/v1",
      "available_models": [{ "name": "qwen4-35b-a3b", "max_tokens": 65536, "max_output_tokens": 32768,
                             "capabilities": { "tools": true, "images": true, "parallel_tool_calls": false } }]
    }
  }
}
```

## Claude Code

The app's **Settings › Connect other apps › Claude Code › Apply** writes `~/.micrinf/claude-code.json` (your own
Claude settings are not changed):

```sh
claude --settings ~/.micrinf/claude-code.json
```

Or set the environment yourself:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8484
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=qwen4-35b-a3b
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b
export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b
export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000         # 3/4 of the context, at least 100000
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000
export ANTHROPIC_CUSTOM_HEADERS='x-micrinf-effort: low'
claude
```

- Claude Code needs a context of **128K or more** (`micrinf context 128K`, or the app's Settings › Context size).
- The first request takes about 20 s: Claude Code's system prompt is about 20K tokens. Later requests reuse it.
- The `x-micrinf-effort` header pins the thinking effort; changing it between requests would re-read the whole
  conversation.
- Using Claude Code with a model other than Claude is not supported by Anthropic and may break with its updates.

## Images

A model whose folder has a `vision/` part takes images in user messages: OpenAI `image_url` / `input_image` parts and
Anthropic `image` blocks. PNG and JPEG only, as base64: a `data:image/png;base64,...` URL (OpenAI) or a `base64` source
(Anthropic). The server never fetches an address a request names: a `url` source or an `http(s)` URL is answered with
`400`. At most 32 images of 16 MiB each per request (a request may be 96 MiB in all); an image is scaled so that its sides
are multiples of 32 and its area is within 65,536 and 1,572,864 pixels, and takes one prompt token per 32 x 32 pixels (at
most 1,536). Images in system messages, assistant messages and tool results are not taken; they stay the text `[image omitted]`, as do all images
for a model without a `vision/` part.

Muse Glimmer takes images the same way. An image is cut into patches of 14 x 14 pixels, 2 x 2 patches are one row, and the
prompt holds `<|image_start|>`, one `<|patch|>` for each row and `<|image_end|>`. An image gives at most 2,560 rows (the
model allows 4,096, which take the vision tower 16 s; 2,560 take 11 to 13 s); a larger one is scaled down, keeping its shape, a smaller one keeps its own size. Positions stay
one-dimensional. The terminal chat's `/engine/v1/generate` takes the files too: `images` is a list of base64 files, and
`ids` holds the one `<|patch|>` (Qwen4: `<|image_pad|>`) the chat template writes for each.

A request reads only the header of each image (the size gives the number of prompt tokens); the pixels are decoded one
image at a time, when the vision tower needs them. The tower's rows of the last images are kept in memory (256 MB at
most, least recently used first), by the file and the size limits, so an image seen before is neither decoded nor read by
the tower again; a corrupt file whose header is fine fails the request when its turn comes. The vision tower (about 0.9 GB
of weights) is loaded when an image needs it and freed after, so a conversation without images holds none of it. The
tower's rows replace the image tokens' embeddings, and the language model's rotary positions of those tokens have a time, a row and a column part (the text after an image goes on
from the largest position the image used); a prompt without images is computed exactly as before. Speculative decoding
(MTP, DFlash2) is off for a conversation that holds an image: it decodes plainly, at the plain speed. A conversation
with images stays in memory only: it is neither moved to the SSD tier nor, beyond the context size, to a long
sequence (`--kv-tier ssd`), and a request with images for such a conversation is answered with an error.

## Status

`GET /engine/v1/status` (also what `micrinf status` shows):

| Field | |
|---|---|
| `state` | `loading`, `ready` or `failed` (`error` says why) |
| `busy`, `queued` | a request is being answered; requests waiting for their turn |
| `max_context`, `live_tokens` | context size; tokens of the current conversation |
| `memory_bytes`, `thermal_state` | the server's memory; the Mac's thermal state (`nominal`, `fair`, `serious`, `critical`) |
| `last` | the last finished reply: `gen_tokens`, `decode_tok_s`, `prefill_tokens`, `prefill_tok_s`, `reused_tokens`, `end`, and `timing` (below) |
| `sequences` | one entry per request slot (`--max-concurrency`), below |
| `kv_pool` | `capacity` and `reserved`: context tokens shared by the slots |
| `images`, `max_images` | `true` when the model takes images (it has a `vision/` part, [Images](#images)), and how many a request may carry (null without) |
| `lang_mode`, `lang_modes` | the language mode (`korean` or `global`; null on Linux) and the modes the model offers (`["korean"]`, or both for a model with two output heads) |
| `efforts` | the reasoning efforts the model has, in order: `["off", "low", "medium", "high", "xhigh", "max"]` for Qwen4; `["low", "medium", "high", "xhigh"]` for Muse Glimmer, which always thinks |
| `one_at_a_time` | null, or `state` (`running` / `waiting`) and `note` while a conversation beyond memory (`--kv-tier ssd`) makes the requests run one at a time |

Each entry of `sequences`:

| Field | |
|---|---|
| `state` | `idle`, `prefill` (reading the prompt), `decode` (answering) or `blocked` (waiting for context memory) |
| `req_id` | the request's number (for a streamed chat completion, its `x-micrinf-job` header) |
| `label` | the client: `app`, `claude-code`, `zed` (from the User-Agent), `chat` (the `micrinf` chat), else the API (`openai`, `-`) |
| `priority` | `interactive`, `main` or `side` |
| `prompt_tokens`, `reused_tokens`, `prefilled_tokens` | prompt size; tokens reused from the cache; tokens read so far |
| `gen_tokens`, `elapsed_s` | tokens generated; seconds since the request started |

## Speed figures

Every reply's speed is measured by the server, where the tokens are made, and sent with the usage: `usage.micrinf`
of OpenAI chat completions (non-streamed, and the last streamed chunk with `stream_options.include_usage`) and of
Anthropic messages (`message_delta`), `end.timing` of `/engine/v1/generate`, `last.timing` of the status. Clients
show it as one line, the app and the `micrinf` chat under each reply (live while it is written):

```
15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)
```

| Field | |
|---|---|
| `duration_s` | request -> last token (the first field) |
| `thinking_s` | first token -> `</think>` (absent without thinking) |
| `prefill_tokens`, `cached_tokens`, `prefill_s`, `prefill_tok_s`, `prefill_tok_s_max` | prompt tokens read, prompt tokens reused from cache, prefill seconds, the average and the fastest prefill chunk (`Prefill avg(~max) T/s (N toks/ C cached)`) |
| `gen_tokens`, `decode_s`, `gen_tok_s`, `gen_tok_s_max` | tokens generated (thinking + answer), first token -> last, the average and the most tokens within one second (`Gen avg(~max) T/s (N toks)`; MTP tokens count when committed) |

## Sampling defaults

Thinking is off unless the request asks for it (`reasoning_effort`, Anthropic `thinking`, or `/effort high` in the
chat). `serve --default-effort high` changes the default.

| mode | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| thinking (`low`, `medium`, `high`, `xhigh`, `max`) | 0.6 | 0.95 | 20 | 0 |
| thinking off | 0.7 | 0.8 | 20 | 0 |

Values in the request win; `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` set the server's own
defaults, and `--force-sampling` ignores the request's values. Text completions default to temperature 0.2.

### Thinking budget

Each effort has a budget of thinking tokens, the same table for both models: `low` 2048, `medium` 8192, `high` 16384,
`xhigh` 32768. The budgets are the server's own: neither the model makers nor the chat templates set one. For Qwen4,
`max` has none (the thinking may use the rest of the context; the prompt is xhigh's), and `medium` is the server's too:
the chat template has no medium, so the prompt is high's and only the budget differs (a request with `medium` used to
get high's 16384 tokens; it now gets 8192). When the thinking reaches the budget, the server ends it with the model's
own early-stop sentence ("Considering the limited time, I have to give the solution based on the thinking directly
now.", shown as part of the thinking) and the model writes its answer. The answer ends
as usual (no special stop reason); the server log has a `thinking budget reached` line.

- A request can set its own budget: Anthropic `thinking.budget_tokens`, or `thinking_budget` (also inside
  `chat_template_kwargs`) in OpenAI requests; 0 means no limit. An effort pinned by the server (`x-micrinf-effort`,
  `--force-effort`, `--anthropic-effort`) brings its own budget instead.
- The budget leaves 256 tokens of `max_tokens` for the answer (at least 128 tokens of thinking).
- `serve --think-budget low=4096,medium=0` changes the budgets (`0` alone: no limit for any effort); the `micrinf`
  chat takes the same option.
- Requests with structured outputs (`response_format` / `output_format`) have no budget.

### Muse Glimmer

Muse Glimmer always thinks; its efforts are `low`, `medium`, `high` and `xhigh` (the template's reasoning strength 8, 32,
256 and 512). `off` is taken as `low` and `max` as `xhigh`. Its makers' default is `xhigh` and they recommend `high` or
`xhigh` for coding and agents. A request that names no effort gets the server's default effort (`off`, so `low` for
Muse): to ask for more, send `reasoning_effort` (OpenAI), `output_config.effort` (Anthropic), the `x-micrinf-effort`
header, or start the server with `--default-effort high`. The thinking budgets above apply to Muse as to Qwen4: they
guard against reasoning that does not end, since the strength setting is only a request to the model.

## Built-in guards (chat requests)

- **System hints:** two short system messages ask for natural Korean without Chinese characters, kana or Hanja
  glosses. Off: `--no-system-hint`.
- **Script-switch penalty:** discourages an English word in the middle of a Korean sentence (not in code). Off:
  `--script-penalty 0`.
- **Foreign-script penalty (global mode):** discourages a word of a script the request does not contain (Chinese
  characters or Cyrillic in a Korean answer, for example): a token that switches into such a script gets 4 subtracted
  from its logit, a quarter of that for a script the request does contain or names ("translate into Japanese"). Not
  in code, not after "(", not for requests with images. Off: `--foreign-penalty 0`.
- **Repetition guard:** a DRY penalty on loops (text repeating back-to-back; copying earlier text once, and
  numbers and brackets, are free) and a stop for answers stuck in a loop. Both skip recognized code spans and tool calls. Off: `--dry-multiplier 0` and
  `--loop-stop 0`. Defaults: Qwen4 has both (DRY multiplier 0.8, loop stop after 8 repeats); Muse Glimmer has the loop stop only
  (8 repeats), DRY is off (multiplier 0), and it has no presence penalty, bans or hints. An option of the server
  (`--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--loop-stop`) wins for either model.
- **Banned tokens:** special tokens that are not valid output at that point (such as `<|im_start|>`, or
  `<tool_call>` without tools) are never generated. Always on.

None of these apply to `/v1/completions`.
