#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""How often does an answer switch into a script nobody asked for?

  tools/test/switches.py MODEL_FOLDER [--bin target/release/micrinf] [--mode global] [--samples 30]
                         [--max-tokens 1024] [--server-option=--script-penalty=0 ...] [--json FILE] [--answers FILE]

Starts a server of the build with the model (it loads the model) in --mode, and asks every prompt of
switches/prompts.json --samples times with the server's own sampling, thinking off, four at once. No pass or fail: it
measures, for comparing builds or penalty values.

  drift      prompts in Korean, English, Japanese and Chinese. An answer counts as a switch when, outside code and
             not right after an opening bracket, a letter of another script group follows a letter of the answer,
             and the user's message has no letter of that group. Latin counts only after Hangul (the existing
             penalty); after other scripts Latin terms are normal and do not count.
  intended   prompts whose answer needs another script ("expect"): how many answers contain it at all, so that a
             penalty that blocks the wanted script shows.

Script groups: hangul, latin, cjk (Han and kana: Japanese mixes them), cyrillic, arabic, greek, hebrew, thai,
devanagari, other. Digits, punctuation, spaces and emoji belong to none.
"""
import argparse
import collections
import contextlib
import concurrent.futures
import json
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from answers import BUILD, call, serving  # noqa: E402  (the same server start and stop as the answers test)

RANGES = [
    ("hangul", [(0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF)]),
    ("latin", [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)]),
    ("cjk", [(0x3005, 0x3007), (0x3021, 0x3029), (0x3031, 0x3035), (0x303B, 0x303C), (0x3040, 0x30FF),
             (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF66, 0xFF9F),
             (0x20000, 0x3FFFF)]),
    ("cyrillic", [(0x400, 0x52F)]),
    ("arabic", [(0x600, 0x6FF), (0x750, 0x77F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("greek", [(0x370, 0x3FF)]),
    ("hebrew", [(0x590, 0x5FF)]),
    ("thai", [(0xE00, 0xE7F)]),
    ("devanagari", [(0x900, 0x97F)]),
]


def group(c):
    """The script group of a character; None for what is not a letter."""
    if not c.isalpha():
        return None
    o = ord(c)
    for name, ranges in RANGES:
        if any(a <= o <= b for a, b in ranges):
            return name
    return "other"


def groups_in(text):
    return {g for g in map(group, text) if g}


def outside_code(text):
    """The text without fenced blocks and inline code (as the engine's penalty skips them)."""
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
    return re.sub(r"`[^`\n]*`", " ", text)


def switches(answer, allowed):
    """Each switch in `answer` into a group not `allowed`: (from, to, the text around it)."""
    text, out, last, prev = outside_code(answer), [], None, ""
    for i, c in enumerate(text):
        g = group(c)
        if g is None:
            if not c.isspace():
                prev = c
            continue
        if last and g != last and g not in allowed and prev not in "([（" and (g != "latin" or last == "hangul"):
            out.append((last, g, text[max(0, i - 12):i + 12].replace("\n", " ")))
        last, prev = g, c
    return out


def ask(base, text, max_tokens):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "reasoning_effort": "off"}
    return call(base, "/v1/chat/completions", body)["choices"][0]["message"].get("content") or ""


def measure(base, prompts, samples, max_tokens, log=None):
    jobs = [(kind, i, p) for kind in ("drift", "intended") for i, p in enumerate(prompts[kind]) for _ in range(samples)]
    answers = collections.defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures = {pool.submit(ask, base, p["text"], max_tokens): (kind, i) for kind, i, p in jobs}
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            answers[futures[f]].append(f.result())
            if log:  # each answer as it comes, to read while the rest runs
                kind, i = futures[f]
                log.write(json.dumps({"kind": kind, "prompt": prompts[kind][i]["text"], "answer": f.result()},
                                     ensure_ascii=False) + "\n")
                log.flush()
            print(f"\r{n}/{len(jobs)} answers", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return answers


def report(prompts, answers):
    result = {"drift": [], "intended": []}
    print("drift: answers with a switch (foreign = not Latin; latin = Latin after Hangul)")
    total = collections.Counter()
    for i, p in enumerate(prompts["drift"]):
        allowed = groups_in(p["text"])
        found = [switches(a, allowed) for a in answers[("drift", i)]]
        foreign = sum(any(t != "latin" for _, t, _ in s) for s in found)
        latin = sum(any(t == "latin" for _, t, _ in s) for s in found)
        n = len(found)
        total.update(n=n, foreign=foreign, latin=latin)
        examples = [x[2] for s in found for x in s if x[1] != "latin"][:3]
        print(f"  {p['lang']}  foreign {foreign:3}/{n}  latin {latin:3}/{n}  {p['text'][:28]}")
        for e in examples:
            print(f"        …{e}…")
        result["drift"].append({**p, "n": n, "foreign": foreign, "latin": latin, "examples": examples})
    if total["n"]:
        print(f"  all foreign {total['foreign']}/{total['n']} ({100 * total['foreign'] / total['n']:.1f} %)"
              f"  latin {total['latin']}/{total['n']}")
    print("intended: answers that contain the expected script")
    for i, p in enumerate(prompts["intended"]):
        got = answers[("intended", i)]
        has = {g: sum(g in groups_in(outside_code(a)) for a in got) for g in p["expect"]}
        print(f"  {'  '.join(f'{g} {k:3}/{len(got)}' for g, k in has.items())}  {p['text'][:30]}")
        result["intended"].append({**p, "n": len(got), "has": has})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--bin", default=str(BUILD / "release" / "micrinf"))
    ap.add_argument("--mode", default="global")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--prompts", default=str(HERE / "switches" / "prompts.json"))
    ap.add_argument("--server-option", action="append", default=[], help="passed to `micrinf serve` (repeatable)")
    ap.add_argument("--json", help="also write the figures and examples here")
    ap.add_argument("--answers", help="write every answer here as it comes (JSON lines)")
    a = ap.parse_args()
    prompts = json.loads(pathlib.Path(a.prompts).read_text())
    with tempfile.TemporaryDirectory() as state, serving(a.bin, a.model, state, "--mode", a.mode, *a.server_option) as base:
        with open(a.answers, "w") if a.answers else contextlib.nullcontext() as log:
            answers = measure(base, prompts, a.samples, a.max_tokens, log)
    result = report(prompts, answers)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"mode": a.mode, "options": a.server_option, **result},
                                                   ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
