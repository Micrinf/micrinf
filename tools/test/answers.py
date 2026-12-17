#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""Does a build still give the same answers?

  tools/test/answers.py MODEL_FOLDER [--bin target/release/micrinf] [--speculate dflash2] [--alone] [--update]

Starts a server of the build with the model (it loads the model), asks the prompts of answers/prompts.json greedily, four
at once, and compares every answer with answers/<bits>bit.json. --alone also asks them one by one. The answers do not
depend on --speculate (dflash2, mtp, off) or on how many requests run, so one file serves all of them.
--update writes the file instead: only after a change that is meant to alter the numerics, or with a new model edition.
"""
import argparse
import concurrent.futures
import contextlib
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
BUILD = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", HERE.parents[1] / "target"))
ANSWERS = HERE / "answers"


def call(base, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read() or b"{}")


def ask(base, text, max_tokens):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0.0, "top_k": 1}
    choice = call(base, "/v1/chat/completions", body)["choices"][0]
    return {"finish": choice["finish_reason"], "text": choice["message"].get("content") or ""}


def wait_ready(base, server, log):
    for _ in range(300):
        if server.poll() is not None:
            sys.exit("the server ended:\n" + log.read_text()[-1000:])
        try:
            if call(base, "/engine/v1/status", timeout=5).get("state") == "ready":
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit("the server did not get ready in 5 minutes")


@contextlib.contextmanager
def serving(binary, model, state, *options):
    """A server of the build `binary` with the model, ready, on a free port: its address. Stopped at the end, whatever
    ends the script. `state`: its state folder (nothing of the user's is read or written)."""
    # two models in memory can take the machine down
    pattern = r"^[^ ]*micrinf(-server)? (serve|.*--model)"
    running = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    if running.stdout.strip():
        sys.exit("a Micrinf server is running: stop it first (micrinf stop)")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = pathlib.Path(state) / "test-server.log"
    with log.open("w") as out:
        server = subprocess.Popen([binary, "serve", "--model", model, "--port", str(port), "--state-dir", state,
                                   "--no-state-file", *options], stdout=out, stderr=out,
                                  env={**os.environ, "MICRINF_PERSIST_KV_GB": "0"})
    try:
        wait_ready(base, server, log)
        yield base
    finally:
        try:
            call(base, "/engine/v1/shutdown", {}, timeout=20)
            server.wait(60)
        except (OSError, subprocess.TimeoutExpired):
            server.kill()
            server.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--bin", type=pathlib.Path, default=BUILD / "release/micrinf")
    ap.add_argument("--speculate", default="dflash2", choices=["dflash2", "mtp", "off"])
    ap.add_argument("--alone", action="store_true")
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    bits = re.search(r"(\d\.\d)-?bit", a.model.resolve().name)
    if not bits:
        sys.exit(f"no bit rate in the folder name {a.model.name} (… 3.8bit …)")
    reference = ANSWERS / f"{bits[1]}bit.json"
    if not a.update and not reference.exists():
        sys.exit(f"no answers for this model: {reference.name} (write them with a released build and --update)")
    asked = json.loads((ANSWERS / "prompts.json").read_text())
    prompts = asked["prompts"]

    rounds = []
    with tempfile.TemporaryDirectory(prefix="micrinf-answers-") as state:
        with serving(a.bin, a.model, state, "--speculate", a.speculate) as base:
            for name, at_once in [("4 at once", 4)] + ([("alone", 1)] if a.alone else []):
                with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
                    got = pool.map(lambda text: ask(base, text, asked["max_tokens"]), prompts.values())
                    rounds.append((name, dict(zip(prompts, got))))

    if a.update:
        reference.write_text(json.dumps(rounds[0][1], ensure_ascii=False, indent=1) + "\n")
        print(f"wrote {reference.name}")
        return
    want = json.loads(reference.read_text())
    different = 0
    for name, got in rounds:
        for key in prompts:
            if got[key] != want.get(key):
                different += 1
                print(f"DIFFERENT {key} ({name})\n  want {want.get(key)}\n  got  {got[key]}")
    total = len(rounds) * len(prompts)
    print(f"answers {bits[1]} bit, {a.speculate}: {total - different} of {total} equal")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
