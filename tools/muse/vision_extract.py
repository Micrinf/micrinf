#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""Builds the `vision/` folder of a Muse Glimmer model (the image tower, adapter and projection) from the original BF16
weights. The result, in <out>/:

  config.json          the layout version and the sizes
  vision.safetensors   every tensor fp16, under the names the engine reads (see `names` below)

Differences from the original tensors (exact except for the BF16 -> fp16 rounding):
  * the patch embedding [1536, 1176] (two time frames x 3 x 14 x 14) has its two frames added up and zeros appended up to
    640 columns: an image is shown to the tower as two identical frames, and the matrix kernel wants multiples of 128;
  * the last block's proj and fc2 (weights and biases) are divided by 16, which the engine undoes in the residual add;
  * q, k and v of a block are one product: qkv.w [4608, 1536] (q rows, then k, then v), qkv.b the same.

Every value is checked to fit fp16 (the largest magnitude per tensor is printed; the run fails on an overflow).

Usage: vision_extract.py <source> <out-dir>
This is the fp16 form the 4-bit codes of the engine (`muse_convert vision`) are checked against; the engine ships the codes.
<source>: a safetensors file with the original names `model.vision_tower.*`, `model.vision_adapter.*`,
`model.vision_projection.weight` (shard 12 of the original repository, or only that part of it), or its URL (the tensors
are then fetched by ranges, a header first; nothing else of the repository is read). Needs numpy only.
"""
import json
import os
import struct
import sys
import urllib.request

import numpy as np

DEPTH, WIDTH, MLP, PATCH_IN, PATCH_PAD = 50, 1536, 8960, 588, 640
# The last block's output products reach 1e5 on some patches (the residual stream 2e5), past fp16: their weights and biases are
# divided by this power of two (exact) and the engine multiplies the product back when it adds it to the residual stream.
LAST_SCALE = 16


class Source:
    def __init__(self, where):
        self.url = where if where.startswith("http") else None
        if self.url:
            n = struct.unpack("<Q", self.get(0, 7))[0]
            self.header = json.loads(self.get(8, 8 + n - 1))
            self.base = 8 + n
        else:
            self.f = open(where, "rb")
            n = struct.unpack("<Q", self.f.read(8))[0]
            self.header = json.loads(self.f.read(n))
            self.base = 8 + n

    def get(self, a, b):
        req = urllib.request.Request(self.url, headers={"User-Agent": "micrinf-vision-extract", "Range": f"bytes={a}-{b}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        assert len(data) == b - a + 1, (a, b, len(data))
        return data

    def tensor(self, name):
        t = self.header["model." + name]
        a, b = t["data_offsets"]
        assert t["dtype"] == "BF16", t["dtype"]
        if self.url:
            raw = self.get(self.base + a, self.base + b - 1)
        else:
            self.f.seek(self.base + a)
            raw = self.f.read(b - a)
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(t["shape"])


def fp16(name, x):
    big = float(np.abs(x).max())
    y = x.astype(np.float16)
    if not np.isfinite(y).all():
        raise RuntimeError(f"{name}: does not fit fp16 (largest magnitude {big})")
    print(f"  {name:<22} {str(tuple(x.shape)):<14} max |x| {big:.4g}", flush=True)
    return y


def write_safetensors(path, tensors):
    header, off = {}, 0
    names = {np.dtype(np.float16): "F16", np.dtype(np.uint8): "U8", np.dtype(np.float32): "F32"}
    for name, x in tensors.items():
        header[name] = {"dtype": names[x.dtype], "shape": list(x.shape), "data_offsets": [off, off + x.nbytes]}
        off += x.nbytes
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * ((8 - len(text) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for x in tensors.values():
            f.write(np.ascontiguousarray(x).tobytes())


def main():
    args = sys.argv[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    src, out = Source(args[0]), args[1]
    os.makedirs(out, exist_ok=True)
    T = {}
    t = "vision_tower."
    w = src.tensor(t + "patch_embedder.patch_embedding.weight")
    assert w.shape == (WIDTH, 2 * PATCH_IN)
    folded = np.zeros((WIDTH, PATCH_PAD), dtype=np.float32)
    folded[:, :PATCH_IN] = w[:, :PATCH_IN] + w[:, PATCH_IN:]
    T["patch.w"] = fp16("patch.w", folded)
    T["pos"] = fp16("pos", src.tensor(t + "patch_embedder.position_embedding_table.weight"))
    for k in ("weight", "bias"):
        T["ln_pre." + k[0]] = fp16("ln_pre." + k[0], src.tensor(t + f"ln_pre.{k}"))
        T["ln_post." + k[0]] = fp16("ln_post." + k[0], src.tensor(t + f"ln_post.{k}"))
    for i in range(DEPTH):
        p = t + f"layers.{i}."
        for nm, a in (("ln1", "norm1"), ("ln2", "norm2")):
            for k in ("weight", "bias"):
                T[f"b{i}.{nm}.{k[0]}"] = fp16(f"b{i}.{nm}.{k[0]}", src.tensor(p + f"{a}.{k}"))
        for k in ("weight", "bias"):
            qkv = np.concatenate([src.tensor(p + f"attn.{n}_proj.{k}") for n in "qkv"])
            T[f"b{i}.qkv.{k[0]}"] = fp16(f"b{i}.qkv.{k[0]}", qkv)
            for nm, a in (("proj", "attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                x = src.tensor(p + f"{a}.{k}")
                if i == DEPTH - 1 and nm in ("proj", "fc2"):
                    x = x / LAST_SCALE
                T[f"b{i}.{nm}.{k[0]}"] = fp16(f"b{i}.{nm}.{k[0]}", x)
    for name, tensor in (("adapter1", "vision_adapter.fc1.weight"), ("adapter2", "vision_adapter.fc2.weight"), ("out", "vision_projection.weight")):
        x = src.tensor(tensor)
        T[name + ".w"] = fp16(name + ".w", x)
    write_safetensors(os.path.join(out, "vision.safetensors"), T)
    json.dump(
        {"layout": "micrinf-muse-vision-v1", "depth": DEPTH, "width": WIDTH, "heads": 16, "mlp": MLP, "patch": 14, "merge": 2, "out": 6656, "last_block_products_divided_by": LAST_SCALE},
        open(os.path.join(out, "config.json"), "w"),
        indent=1,
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
