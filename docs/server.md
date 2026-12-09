# Server and CLI

The `micrinf` command runs the chat, the background server and the model download. The Mac app uses the same server.
The HTTP APIs and how to connect Zed and Claude Code are in [api.md](api.md).

## Commands

```sh
micrinf                          # chat in the terminal (starts the server in the background if needed)
micrinf -p "What is a B-tree?"   # one answer on stdout; `-p -` reads the prompt from stdin
micrinf start                    # start the server in the background (loads the model, about 22 GB)
micrinf start -- --port 9000     # ... with serve options after --
micrinf stop                     # stop it and free the memory
micrinf status                   # running? url, model, memory, context, last reply's speed
micrinf download                 # the model (about 42 GB, resumable)
micrinf download --repo Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac   # the optional 4-bit model (about 44 GB)
micrinf context 128K             # change the running server's context size, keeping the conversation
micrinf context                  # current size and the memory of each size
micrinf stats                    # usage statistics of a server started with `start -- --stats`
micrinf serve                    # the server in the foreground (Ctrl+C stops it)
```

In the chat, `/help` lists the commands: `/effort high` turns thinking on, `/compact` summarizes a long
conversation, `/reset` starts a new one, `/save file.md` exports it. Ctrl+C stops a reply; press it twice to quit.

## Serve options

Pass them to `micrinf serve`, or to `micrinf start` after `--`.

| Option | Default | |
|---|---|---|
| `--port`, `--host` | `8484`, `127.0.0.1` | Address to listen on. |
| `--max-context` | `65536` | Context size in tokens (see the table below). |
| `--default-effort` | `off` | Thinking effort when a request sets none: `off`, `low`, `high`, `xhigh`. |
| `--force-effort` | | One effort for every request. |
| `--api-key` | | Require this key (`x-api-key` or `Authorization: Bearer`). |
| `--model <dir>` | the downloaded model | Model directory (or `$MICRINF_MODEL`). |
| `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` | by mode | Server defaults when a request sets none. |
| `--force-sampling` | | Ignore the request's sampling values (Claude Code sends `temperature: 1`). |
| `--no-system-hint`, `--script-penalty 0`, `--dry-multiplier 0`, `--loop-stop 0` | | Turn off the guards described in [api.md](api.md#built-in-guards-chat-requests). |
| `--slots` | `4` | Conversations kept in the cache. |
| `--stats` | | Collect usage statistics (`micrinf stats`). |
| `--no-mlock` | | Do not pin the model in memory (it may then be slow after idling). |

`micrinf serve --help` lists every option.

## Files

Everything lives in `~/.micrinf` (`$MICRINF_HOME` moves it):

```
~/.micrinf/models/       downloaded models
~/.micrinf/server.json   the running server (pid, url); removed when it stops
~/.micrinf/server.log    log of the background server
~/.micrinf/app.json      the app's settings (model, context size, ...)
~/.micrinf/claude-code.json   Claude Code settings written by the app
~/.micrinf/cache/, stats/     derived files and usage statistics
```

## Memory and context size

Memory used by the server (default 3.8-bit model, estimates):

| Context | Memory | Smallest Mac |
|---|---|---|
| 64K (default) | about 22 GB | 32 GB |
| 128K | about 24 GB | 32 GB |
| 240K (largest on 32 GB) | about 26 GB | 32 GB |
| 256K | about 26 GB | 36 GB |
| 512K | about 31 GB | 48 GB |
| 1M | about 40 GB | 64 GB |

Contexts above 128K are experimental. The server refuses a context that does not fit and names the largest one that
does. `micrinf context N` (or the app's Settings › Context size) changes it without a restart; the next restart uses
`--max-context` or the app's setting again. The 4-bit model needs about 1.5 GB more.

## Troubleshooting

- **"the model is not downloaded" or "incomplete":** run `micrinf download` (it resumes and completes the download).
- **The server does not start:** read `~/.micrinf/server.log`. It needs an Apple M5 or later, 32 GB of memory and
  macOS 26; `--skip-checks` starts anyway.
- **Out of memory:** use a smaller context (`micrinf context 64K`) or close other apps.
- **Slow answers after a long session:** the Mac is hot; `micrinf status` shows the thermal state.
- **A client waits:** requests run one at a time; another client's reply is still being generated.
- **Port in use:** `micrinf start -- --port 9000`, and use that port in your clients.
