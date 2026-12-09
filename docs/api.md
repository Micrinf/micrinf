# API and connecting clients

The server (`micrinf start`, or the app) listens on `http://127.0.0.1:8484`. Any Anthropic- or OpenAI-compatible
client works with that base URL (OpenAI SDKs: `http://127.0.0.1:8484/v1`). Any `model` name is accepted (the default
id is `qwen4-35b-a3b`). There is no authentication unless the server runs with `--api-key`; requests from web pages
are refused.

## Endpoints

| Method | Path | |
|---|---|---|
| POST | `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages (streaming or not), token count |
| POST | `/v1/chat/completions` | OpenAI chat completions, with tools and `response_format` (JSON schema) |
| POST | `/v1/completions` | OpenAI text completions; `suffix` for fill-in-the-middle |
| GET | `/v1/models` | the model id |
| GET | `/engine/v1/status` | server, model, memory and the last reply's speed |
| POST | `/engine/v1/context`, GET `/engine/v1/context/plan` | change the context size live; memory per size |
| GET | `/engine/v1/stats` | usage statistics (`serve --stats`) |
| POST | `/engine/v1/generate`, `/engine/v1/cancel`, `/engine/v1/shutdown` | used by the `micrinf` chat |

```sh
curl -s http://127.0.0.1:8484/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 512,
  "messages": [{"role": "user", "content": "Explain a B-tree in two sentences."}]
}'
```

**Requests run one at a time.** Others wait in a queue. The last 4 conversations are cached, so switching between
clients does not re-read them from the start. Images and audio are not supported (text-only model).

## Zed

The app's **Settings › Connect other apps** applies this for you. By hand, in `~/.config/zed/settings.json` (Zed asks
for an API key once; any value works):

```json
"language_models": {
  "openai_compatible": {
    "micrinf": {
      "api_url": "http://127.0.0.1:8484/v1",
      "available_models": [{ "name": "qwen4-35b-a3b", "max_tokens": 65536, "max_output_tokens": 32768,
                             "capabilities": { "tools": true, "images": false, "parallel_tool_calls": false } }]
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

## Sampling defaults

Thinking is off unless the request asks for it (`reasoning_effort`, Anthropic `thinking`, or `/effort high` in the
chat). `serve --default-effort high` changes the default.

| mode | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| thinking (`low`, `high`, `xhigh`) | 0.6 | 0.95 | 20 | 0 |
| thinking off | 0.7 | 0.8 | 20 | 0 |

Values in the request win; `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` set the server's own
defaults, and `--force-sampling` ignores the request's values. Text completions default to temperature 0.2.

## Built-in guards (chat requests)

- **System hints:** two short system messages ask for natural Korean without Chinese characters, kana or Hanja
  glosses. Off: `--no-system-hint`.
- **Script-switch penalty:** discourages an English word in the middle of a Korean sentence (not in code). Off:
  `--script-penalty 0`.
- **Repetition guard:** a DRY penalty on loops (text repeating back-to-back; copying earlier text once, and
  numbers and brackets, are free) and a stop for answers stuck in a loop. Off: `--dry-multiplier 0` and
  `--loop-stop 0`.
- **Banned tokens:** special tokens that are not valid output at that point (such as `<|im_start|>`, or
  `<tool_call>` without tools) are never generated. Always on.

None of these apply to `/v1/completions`.
