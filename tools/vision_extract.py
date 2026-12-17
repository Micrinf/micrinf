#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""Builds the `vision/` folder of a Micrinf model (the image tower) from the original Hugging Face shards.

Only the `model.visual.*` tensors (about 0.9 GB) are read, with ranged downloads of each tensor (a shard's header
first); the language model's shards are never downloaded in full. The result, in <out>/:

  config.json          the tower's sizes and the layout version
  vision.safetensors   every tensor fp16, under the names the engine reads (see NAMES below)

Differences from the original tensors (all exact, except the bf16 -> fp16 rounding):
  * the patch convolution [1152, 3, 2, 16, 16] has its two frames added up -> [1152, 768]: an image is shown to the
    tower as two identical frames, so the sum of the two kernel frames gives the same product;
  * the first MLP projection's rows and the second one's columns are padded with zeros from 4304 to 4352 (the fp16
    matrix kernel wants multiples of 128; zero rows give gelu(0) = 0, which the zero columns ignore).

Every value is checked to fit fp16 (largest magnitude per tensor is printed; the run fails on an overflow).

Usage: vision_extract.py <out-dir> [--repo Qwen/Qwen4-35B-A3B] [--revision main]
Needs numpy only; set HF_TOKEN for a private mirror.
"""
import argparse
import json
import os
import struct
import sys
import urllib.request

import numpy as np

DEPTH, HIDDEN, INTER, INTER_PAD, OUT, PATCH_LEN = 27, 1152, 4304, 4352, 2048, 768


def get(url, start=None, end=None):
    """Bytes [start, end] (inclusive) of `url`, or the whole body."""
    req = urllib.request.Request(url, headers={"User-Agent": "micrinf-vision-extract"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if start is not None and len(data) != end - start + 1:
        raise RuntimeError(f"{url}: asked for {end - start + 1} bytes at {start}, got {len(data)}")
    return data


class Shard:
    def __init__(self, base, name):
        self.url = f"{base}/{name}"
        n = struct.unpack("<Q", get(self.url, 0, 7))[0]
        self.header = json.loads(get(self.url, 8, 8 + n - 1))
        self.data_start = 8 + n

    def tensor(self, name):
        t = self.header[name]
        a, b = t["data_offsets"]
        raw = get(self.url, self.data_start + a, self.data_start + b - 1)
        if t["dtype"] != "BF16":
            raise RuntimeError(f"{name}: expected BF16, found {t['dtype']}")
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(t["shape"])


def fp16(name, x):
    """fp16 copy of `x`; fails when a value does not fit."""
    big = float(np.abs(x).max())
    y = x.astype(np.float16)
    if not np.isfinite(y).all():
        raise RuntimeError(f"{name}: does not fit fp16 (largest magnitude {big})")
    print(f"  {name:<28} {str(tuple(x.shape)):<16} max |x| {big:.4g}", flush=True)
    return y


def write_safetensors(path, tensors):
    header, offset = {}, 0
    for name, x in tensors.items():
        header[name] = {"dtype": "F16", "shape": list(x.shape), "data_offsets": [offset, offset + x.nbytes]}
        offset += x.nbytes
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for x in tensors.values():
            f.write(np.ascontiguousarray(x, dtype="<f2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default="main")
    a = ap.parse_args()
    base = f"https://huggingface.co/{a.repo}/resolve/{a.revision}"
    index = json.loads(get(f"{base}/model.safetensors.index.json"))["weight_map"]
    names = [k for k in index if k.startswith("model.visual.")]
    shards = {}

    def read(name):
        s = index["model.visual." + name]
        if s not in shards:
            shards[s] = Shard(base, s)
        return shards[s].tensor("model.visual." + name)

    out = {}
    # patch convolution: [1152, 3, 2, 16, 16] -> add the two frames -> [1152, 768]
    w = read("patch_embed.proj.weight")
    assert w.shape == (HIDDEN, 3, 2, 16, 16), w.shape
    out["patch.w"] = fp16("patch.w", w.sum(axis=2).reshape(HIDDEN, PATCH_LEN))
    out["patch.b"] = fp16("patch.b", read("patch_embed.proj.bias"))
    out["pos"] = fp16("pos", read("pos_embed.weight"))
    for i in range(DEPTH):
        p = f"blocks.{i}."
        q = f"b{i}."
        for src, dst in [("norm1", "ln1"), ("norm2", "ln2")]:
            out[q + dst + ".w"] = fp16(q + dst + ".w", read(f"{p}{src}.weight"))
            out[q + dst + ".b"] = fp16(q + dst + ".b", read(f"{p}{src}.bias"))
        for src, dst in [("attn.qkv", "qkv"), ("attn.proj", "proj")]:
            out[q + dst + ".w"] = fp16(q + dst + ".w", read(f"{p}{src}.weight"))
            out[q + dst + ".b"] = fp16(q + dst + ".b", read(f"{p}{src}.bias"))
        w1, b1 = read(p + "mlp.linear_fc1.weight"), read(p + "mlp.linear_fc1.bias")
        w2 = read(p + "mlp.linear_fc2.weight")
        assert w1.shape == (INTER, HIDDEN) and w2.shape == (HIDDEN, INTER)
        pad = INTER_PAD - INTER
        out[q + "fc1.w"] = fp16(q + "fc1.w", np.pad(w1, ((0, pad), (0, 0))))
        out[q + "fc1.b"] = fp16(q + "fc1.b", np.pad(b1, (0, pad)))
        out[q + "fc2.w"] = fp16(q + "fc2.w", np.pad(w2, ((0, 0), (0, pad))))
        out[q + "fc2.b"] = fp16(q + "fc2.b", read(p + "mlp.linear_fc2.bias"))
    for src, dst in [("norm", "ln"), ("linear_fc1", "fc1"), ("linear_fc2", "fc2")]:
        out[f"merger.{dst}.w"] = fp16(f"merger.{dst}.w", read(f"merger.{src}.weight"))
        out[f"merger.{dst}.b"] = fp16(f"merger.{dst}.b", read(f"merger.{src}.bias"))
    read_count = 3 + 12 * DEPTH + 6  # patch 2, position table 1, 12 per block, merger 6
    if len(names) != read_count:
        sys.exit(f"the model has {len(names)} visual tensors, {read_count} were read: layout changed?")
    os.makedirs(a.out, exist_ok=True)
    write_safetensors(os.path.join(a.out, "vision.safetensors"), out)
    config = {
        "layout": "micrinf-vision-v1",
        "depth": DEPTH,
        "hidden": HIDDEN,
        "heads": 16,
        "inter": INTER,
        "inter_padded": INTER_PAD,
        "out": OUT,
        "patch_len": PATCH_LEN,
        "grid": 48,
        "merge": 2,
    }
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
        f.write("\n")
    print(f"wrote {len(out)} tensors, {sum(x.nbytes for x in out.values()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
