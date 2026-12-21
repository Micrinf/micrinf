#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""Token ids of the rendered prompts of the reference run (answers_v2.json), the picture's `<|patch|>` expanded as the model's
processor does (`<|image_start|>`, one `<|patch|>` per merged token, `<|image_end|>`); and, with `--compare`, the answers the
engine wrote (ids) beside the reference answers.

  vision_prompts.py <model folder with tokenizer.json> <ref folder (index.json, answers_*.json)> <out.json>
  vision_prompts.py --compare <model folder> <ref folder> <engine answers.json>
  vision_prompts.py --small <model folder> <ref folder> <facts.json> <out.json> [rows ...]   (questions about a picture of small text:
      one per block, once per limit of rows; the picture is `small.ppm`, 1600 x 1200, facts.json from the generator)
  vision_prompts.py --score-small <model folder> <facts.json> <engine answers.json>
Run with `python -I`; needs the `tokenizers` package.
"""
import json
import os
import sys

from tokenizers import Tokenizer


def small(args):
    import importlib.util

    model, ref, facts, out = args[:4]
    limits = [int(x) for x in args[4:]] or [1280, 2560]
    spec = importlib.util.spec_from_file_location("vr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_ref.py"))
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    items = json.load(open(os.path.join(ref, "answers_v2.json")))["items"]
    base = next(i for i in items if i["name"] == "chart")
    patch = tok.token_to_id("<|patch|>")
    start, end = tok.token_to_id("<|image_start|>"), tok.token_to_id("<|image_end|>")
    res = {}
    for limit in limits:
        h, w = vr.smart_resize(1200, 1600, 28, limit)
        gh, gw = h // 14, w // 14
        n = gh * gw // 4
        for block in json.load(open(facts)):
            q = f"Write out every line of block {block} exactly as it appears in the image, in order."
            text = base["rendered_prompt"].replace(base["question"], q)
            assert text != base["rendered_prompt"]
            ids = tok.encode(text, add_special_tokens=False).ids
            i = ids.index(patch)
            ids = ids[:i] + [start] + [patch] * n + [end] + ids[i + 1 :]
            res[f"small_{block}_{limit}"] = {"ids": ids, "grid": [gh, gw], "limit": limit, "file": "small"}
    json.dump(res, open(out, "w"))
    print({k: (len(v["ids"]), v["grid"]) for k, v in res.items()})


def score_small(args):
    model, facts, answers = args
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    facts = json.load(open(facts))
    for name, ids in json.load(open(answers)).items():
        _, block, limit = name.split("_")
        # the final answer is what follows the last "to=user"
        text = tok.decode(ids, skip_special_tokens=False)
        final = text.split("to=user<|message|>")[-1]
        got = {"ko_order": 0, "ko_amt": 0, "en_ref": 0, "en_amt": 0}
        for f in facts[block]:
            for k in got:
                got[k] += f[k] in final
        print(f"block {block} at {limit} rows: of 6 lines right " + ", ".join(f"{k} {v}" for k, v in got.items()))


def main():
    args = sys.argv[1:]
    if args[:1] == ["--small"]:
        return small(args[1:])
    if args[:1] == ["--score-small"]:
        return score_small(args[1:])
    compare = args[:1] == ["--compare"]
    model, ref, out = args[-3:]
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    index = json.load(open(os.path.join(ref, "index.json")))
    items = json.load(open(os.path.join(ref, "answers_v2.json")))["items"]
    patch = tok.token_to_id("<|patch|>")
    start, end = tok.token_to_id("<|image_start|>"), tok.token_to_id("<|image_end|>")
    if compare:
        got = json.load(open(out))
        bf = {i["name"]: i for i in json.load(open(os.path.join(ref, "answers_bf16.json")))["items"]}
        for it in items:
            g = tok.decode(got[it["name"]], skip_special_tokens=False)
            hits = [e for e in it["expect"] if e.lower() in g.lower()]
            print(f"== {it['name']}: expected {it['expect']}, engine has {hits}")
            print("engine :", g.replace("\n", " ")[:600])
            print("v2 ref :", it["answer"].replace("\n", " ")[:600])
            print("bf16   :", bf[it["name"]]["answer"].replace("\n", " ")[:600])
        return
    res = {}
    for it in items:
        ids = tok.encode(it["rendered_prompt"], add_special_tokens=False).ids
        assert ids.count(patch) == 1, (it["name"], ids.count(patch))
        n = index[it["name"]]["tokens"]
        i = ids.index(patch)
        ids = ids[:i] + [start] + [patch] * n + [end] + ids[i + 1 :]
        res[it["name"]] = {"ids": ids, "grid": index[it["name"]]["grid_thw"][1:]}
    json.dump(res, open(out, "w"))
    print({k: len(v["ids"]) for k, v in res.items()})


if __name__ == "__main__":
    main()
