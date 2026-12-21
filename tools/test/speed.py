#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""How fast is a build, and is it slower than another one?

  tools/test/speed.py MODEL_FOLDER [--bin target/release/micrinf] [--against OTHER_MICRINF] [--rounds 3]
                      [--cool 90] [--patience 60] [--speculate dflash2] [--json FILE]

Measures, in tokens per second as the server reports them (docs/api.md, "Speed figures"):
  answers    three questions (Korean, English, code) one at a time, greedy, thinking off, 512 tokens
  4 at once  four questions together: all their tokens by the time they took
  prompt     reading 2,048 and 20,480 tokens of this repository's own text

With --against the two builds take turns (A B, B A, A B ...), never two models in memory, and the table shows the
difference. This is no pass or fail test: a Mac without a fan slows down as it warms up, and so does one that is busy.
Before each build's turn the script waits --cool seconds, and then until the Mac is on mains power, without thermal
pressure, and no other program uses more than half a core; after --patience minutes of waiting it gives up. It also looks
while it measures, and says how warm the Mac got and which programs got in the way. Compare only figures of one run. A
difference within the spread of the rounds says nothing.
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from answers import BUILD, call, serving

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOKENS = 512
BUSY_PERCENT = 50
THERMAL = ["nominal", "fair", "serious", "critical"]
QUESTIONS = {
    "Korean": "해시맵이 내부적으로 어떻게 동작하는지 해싱, 버킷, 충돌 처리, 크기 조정, 시간 복잡도까지 예시와 "
              "함께 자세히 설명해 주세요. 최소 1500자 이상으로 써 주세요.",
    "English": "Explain in detail how a hash map works internally: hashing, buckets, collisions, resizing and "
               "complexity. Use examples and write at least 600 words.",
    "code": "Write a Python function that parses an ISO 8601 date string without external libraries, with unit tests.",
}
FOURTH = "Explain how a B-tree stores sorted data on disk, with an example of an insertion. Write at least 600 words."
PROMPTS = {"prompt 2K": 2048, "prompt 20K": 20480}


def repository_text():
    """The documents, then the server's source: more than 20,480 tokens, the same for everyone at one revision."""
    files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "CHANGELOG.md",
             *sorted((ROOT / "crates/micrinf-server/src").rglob("*.rs"))]
    return "\n\n".join(f.read_text() for f in files)[:400_000]


SAMPLING = {"greedy": {"temperature": 0.0, "top_k": 1}, "card": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}}
sampling = "greedy"


def body(text, max_tokens):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "reasoning_effort": "off", **SAMPLING[sampling]}


def ask(base, text, max_tokens=TOKENS):
    return call(base, "/v1/chat/completions", body(text, max_tokens))["usage"]["micrinf"]


def prompt_of(base, text, tokens, first_line):
    """The start of `text` that makes a request of `tokens` tokens; its own first line keeps the cache out of it."""
    def make(n):
        return f"{first_line}\nSummarize this text in one word.\n\n{text[:n]}"

    def count(n):
        request = {"model": "m", "messages": [{"role": "user", "content": make(n)}]}
        return call(base, "/v1/messages/count_tokens", request)["input_tokens"]

    low, high = 0, len(text)
    if count(high) < tokens:
        sys.exit(f"the text of the repository is shorter than {tokens} tokens")
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if count(middle) <= tokens else (low, middle - 1)
    return make(low)


def thermal():
    """The thermal state macOS reports: 0 nominal to 3 critical (elsewhere 0)."""
    if sys.platform != "darwin":
        return 0
    script = 'ObjC.import("Foundation"); Number($.NSProcessInfo.processInfo.thermalState)'
    state = subprocess.run(["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True).stdout
    return int(state.strip() or 0)


def busy():
    """The programs that use more than half a core now, without the server and this measurement: name and percent."""
    rows = subprocess.run(["ps", "-Ao", "pcpu=,pid=,comm="], capture_output=True, text=True).stdout.splitlines()
    rows = [row.split(None, 2) for row in rows if len(row.split(None, 2)) == 3]
    found = {name.rsplit("/", 1)[-1]: float(cpu) for cpu, pid, name in rows
             if float(cpu) > BUSY_PERCENT and int(pid) != os.getpid()}
    return {name: cpu for name, cpu in found.items() if name not in ("micrinf", "ps", "osascript")}


def disturbances():
    """What would make a figure wrong now: battery power, thermal pressure, another program busy on the CPU."""
    found = ["the Mac is warm"] if thermal() else []
    if sys.platform == "darwin":
        if "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
            found.append("on battery")
    return found + [f"{name} uses {cpu:.0f} % of a core" for name, cpu in busy().items()]


class Watch(threading.Thread):
    """Looks every 10 seconds, while a build is measured, at the thermal state and for busy programs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.done, self.states, self.others = threading.Event(), [thermal()], {}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.join()

    def run(self):
        last = False
        while not last:
            last = self.done.wait(10)  # (one more look at the end)
            try:
                self.states.append(thermal())
                for name, cpu in busy().items():
                    self.others[name] = max(cpu, self.others.get(name, 0))
            except (OSError, ValueError) as error:  # (one look missed: no reason to lose the measurement)
                print(f"  not looked: {error}", flush=True)

    def report(self):
        heat = f"thermal state at the end {THERMAL[self.states[-1]]}, worst {THERMAL[max(self.states)]}"
        others = ", ".join(f"{name} {cpu:.0f} %" for name, cpu in self.others.items())
        return heat + (f"; DISTURBED by {others}" if others else "")


def cool(seconds, patience):
    """Waits `seconds`, then until nothing disturbs the figures (twice in a row), at most `patience` minutes more."""
    time.sleep(seconds)
    end, calm, said = time.monotonic() + 60 * patience, 0, None
    while calm < 2:
        found = disturbances()
        calm = 0 if found else calm + 1
        if found and time.monotonic() > end:
            sys.exit(f"not measured: after {patience} minutes still " + ", ".join(found))
        if found and said is None:
            said = print("  waiting: " + ", ".join(found), flush=True) or True
        time.sleep(5)


def measure(binary, model, state, speculate, text, turn):
    figures = {}
    with serving(binary, model, state, "--speculate", speculate) as base:
        for warm in ("Explain how a hash map works.", "해시맵 동작을 설명해 주세요."):
            ask(base, warm, 24)
        for name, question in QUESTIONS.items():
            got = ask(base, question)
            if got["gen_tokens"] < TOKENS // 2:
                sys.exit(f"{name}: the answer ended after {got['gen_tokens']} tokens, too short to time")
            figures[name] = got["gen_tok_s"]
        for name, tokens in PROMPTS.items():
            figures[name] = ask(base, prompt_of(base, text, tokens, f"Text {turn}, {name}"), 2)["prefill_tok_s"]
        # (other first words than above: nothing is reused)
        four = [f"Question {i}. {q}" for i, q in enumerate([*QUESTIONS.values(), FOURTH], 1)]
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            tokens = sum(u["gen_tokens"] for u in pool.map(lambda q: ask(base, q), four))
        figures["4 at once"] = tokens / (time.monotonic() - start)
    return figures


def version(binary):
    return subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.strip() or str(binary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--bin", type=pathlib.Path, default=BUILD / "release/micrinf")
    ap.add_argument("--against", type=pathlib.Path)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cool", type=int, default=90)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--speculate", default="dflash2", choices=["dflash2", "mtp", "off"])
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--sampling", default="greedy", choices=list(SAMPLING),
                    help="greedy (default), or card: the model card's temperature 1.0, top-p 0.95, top-k 64")
    a = ap.parse_args()
    globals()["sampling"] = a.sampling
    builds = {"A": a.bin, **({"B": a.against} if a.against else {})}
    for key, binary in builds.items():
        print(f"{key}: {version(binary)}  {binary}")
    text = repository_text()
    rounds, notes = {key: [] for key in builds}, {key: [] for key in builds}
    with tempfile.TemporaryDirectory(prefix="micrinf-speed-") as folder:
        # a state folder per build, kept over the rounds: a first start also times how to check the drafts
        states = {key: pathlib.Path(folder) / key for key in builds}
        for state in states.values():
            state.mkdir()
        for turn in range(a.rounds):
            for key in list(builds) if turn % 2 == 0 else reversed(builds):
                cool(a.cool, a.patience)
                with Watch() as watch:
                    got = measure(builds[key], a.model, states[key], a.speculate, text, turn + 1)
                rounds[key].append(got)
                notes[key].append(watch.report())
                print(f"round {turn + 1} {key}: " + ", ".join(f"{n} {v:.1f}" for n, v in got.items()), flush=True)
                print(f"  {notes[key][-1]}", flush=True)

    print(f"\ntokens per second, median of {a.rounds} (lowest to highest), {a.speculate}, {a.model.resolve().name}")
    for name in rounds["A"][0]:
        cells, medians = [], []
        for key in builds:
            values = [r[name] for r in rounds[key]]
            medians.append(statistics.median(values))
            cells.append(f"{key} {medians[-1]:7.1f} ({min(values):.1f} to {max(values):.1f})")
        difference = f"   A is {100 * (medians[0] / medians[1] - 1):+.1f} %" if len(medians) == 2 else ""
        print(f"  {name:<11}" + "   ".join(f"{c:<32}" for c in cells) + difference)
    disturbed = sum("DISTURBED" in note for key in builds for note in notes[key])
    if disturbed:
        print(f"{disturbed} of {a.rounds * len(builds)} turns were disturbed by other programs (above): measure again")
    if a.json:
        versions = {k: version(b) for k, b in builds.items()}
        a.json.write_text(json.dumps({"builds": versions, "rounds": rounds, "notes": notes}, indent=1))


if __name__ == "__main__":
    main()
