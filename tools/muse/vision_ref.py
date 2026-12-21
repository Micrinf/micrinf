#!/usr/bin/env python3
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
"""CPU reference of Muse Glimmer 1.5's image encoder, written from the public model description (the model's image
processor, vision tower, adapter and projection), in float32 from the BF16 weights, one layer at a time.

  vision_ref.py <weights.safetensors> <image> --out <dump dir> [--max-tokens N] [--layers N]
  vision_ref.py --sizes <out.txt>          writes the table of resize targets the Rust test checks

<weights.safetensors>: the vision tensors under their original names (`model.vision_tower.*`, `model.vision_adapter.*`,
`model.vision_projection.weight`), BF16: either the original shard or the extract of it. <image>: PNG (8 bit, not
interlaced) or binary PPM. Needs numpy and torch (matmul, erf).

Dump (`<out>/`): `grid.json` (sizes), `pixels.npy` (the normalised planar image), `patches.npy` ([N][1176]), `window_index.npy`,
`emb.npy` (patch product + position embedding, patch order), `lnpre.npy`, `layer_NN.npy` (residual stream after every layer,
patch order), `post.npy` (ln_post), `shuffled.npy` ([n][6144]), `adapter1.npy`, `adapter2.npy`, `proj.npy`, `features.npy`
([n][6656], the rows the text model takes). Every array float32.
"""
import argparse
import itertools
import json
import math
import mmap
import os
import struct
import sys
import zlib

import numpy as np

DEPTH, WIDTH, HEADS, MLP, PATCH, MERGE, TEMPORAL = 50, 1536, 16, 8960, 14, 2, 2
HEAD_DIM = WIDTH // HEADS
POS_SIDE = 32
MAX_TOKENS = 4096
LN_EPS = 1e-5
ROPE_THETA = 10000.0
TEXT_RMS_EPS = 1e-5


# ---------------------------------------------------------------------------------------------------- image input
def read_image(path):
    """RGB uint8 [h][w][3] of a PNG or a binary PPM."""
    data = open(path, "rb").read()
    if data[:2] == b"P6":
        toks, pos = [], 2
        while len(toks) < 3:
            while data[pos:pos + 1].isspace():
                pos += 1
            if data[pos:pos + 1] == b"#":
                pos = data.index(b"\n", pos)
                continue
            end = pos
            while not data[end:end + 1].isspace():
                end += 1
            toks.append(int(data[pos:end]))
            pos = end
        w, h, mx = toks
        assert mx == 255
        return np.frombuffer(data[pos + 1:], dtype=np.uint8, count=h * w * 3).reshape(h, w, 3).copy()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG or PPM"
    pos, idat = 8, b""
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and interlace == 0 and ctype in (0, 2, 6), "8-bit gray/RGB/RGBA, not interlaced"
        elif kind == b"IDAT":
            idat += body
    ch = {0: 1, 2: 3, 6: 4}[ctype]
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, 1 + w * ch)
    out = np.zeros((h, w * ch), dtype=np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        prev = out[y - 1] if y else np.zeros(w * ch, dtype=np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:  # 1 sub, 3 average, 4 paeth need the left neighbour: a loop
            cur = np.zeros(w * ch, dtype=np.int32)
            for i in range(w * ch):
                a = cur[i - ch] if i >= ch else 0
                c = prev[i - ch] if i >= ch else 0
                b = prev[i]
                if f == 1:
                    p = a
                elif f == 3:
                    p = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                cur[i] = (line[i] + p) & 255
        out[y] = cur
    img = out.reshape(h, w, ch).astype(np.uint8)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    elif ch == 4:  # alpha over black, as a viewer without a background would not: the processor drops it by convert("RGB")
        img = img[:, :, :3]
    return img


def smart_resize(height, width, patch_size, max_tokens):
    """The processor's resize target (pixels). Copied from the public source on purpose: ties between candidates are
    broken by Python's set order, which the Rust port reproduces."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    cands = list(set(itertools.product([math.floor(ideal_h), math.ceil(ideal_h)], [math.floor(ideal_w), math.ceil(ideal_w)])))
    cands = [(a, b) for a, b in cands if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not cands:
        cands = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    a, b = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return a * patch_size, b * patch_size


def lanczos(x):
    x = np.abs(x)
    return np.where(x < 3.0, np.sinc(x) * np.sinc(x / 3.0), 0.0)


def taps(n_in, n_out):
    """(first input index, weights) per output index of an antialiased Lanczos-3 resize, as the usual image libraries
    compute it (support 3 x scale when shrinking, weights normalised)."""
    scale = n_in / n_out
    fs = max(scale, 1.0)
    support = 3.0 * fs
    out = []
    for i in range(n_out):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), n_in)
        w = lanczos((np.arange(lo, hi) - center + 0.5) / fs)
        out.append((lo, w / w.sum()))
    return out


def resize_lanczos(img, out_h, out_w):
    """uint8 [h][w][3] -> uint8 [out_h][out_w][3]: horizontal pass first, every pass rounded to uint8 (clamped)."""
    h, w, _ = img.shape
    x = img.astype(np.float64)
    mid = np.zeros((h, out_w, 3))
    for i, (lo, wt) in enumerate(taps(w, out_w)):
        mid[:, i] = np.tensordot(x[:, lo:lo + len(wt)], wt, axes=([1], [0]))
    mid = np.clip(np.rint(mid), 0, 255)
    res = np.zeros((out_h, out_w, 3))
    for i, (lo, wt) in enumerate(taps(h, out_h)):
        res[i] = np.tensordot(mid[lo:lo + len(wt)], wt, axes=([0], [0]))
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


def prepare(img, max_tokens):
    """-> (normalised planar float32 [3][H][W], patches float32 [N][1176], grid (gh, gw) in 14-pixel patches)."""
    h, w, _ = img.shape
    th, tw = smart_resize(h, w, PATCH * MERGE, max_tokens)
    r = resize_lanczos(img, th, tw) if (th, tw) != (h, w) else img
    planar = ((r.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1).copy()
    gh, gw = th // PATCH, tw // PATCH
    p = planar.reshape(3, gh, PATCH, gw, PATCH).transpose(1, 3, 0, 2, 4)  # [gh][gw][3][14][14]
    p = np.broadcast_to(p[:, :, None], (gh, gw, TEMPORAL, 3, PATCH, PATCH))  # [temporal][channel][row][col]
    return planar, np.ascontiguousarray(p).reshape(gh * gw, -1), (gh, gw)


# ------------------------------------------------------------------------------------------------ position tables
def window_index(gh, gw):
    """Patch indices in window order (windows of 32 x 32 patches from the top left, raster inside and between), and the
    window boundaries in that order."""
    win = POS_SIDE
    idx = np.arange(gh * gw).reshape(gh, gw)
    ph, pw = win - gh % win, win - gw % win
    pad = np.full((gh + ph, gw + pw), -100)
    pad[:gh, :gw] = idx
    nh, nw = (gh + ph) // win, (gw + pw) // win
    pad = pad.reshape(nh, win, nw, win).transpose(0, 2, 1, 3).reshape(nh * nw, win, win)
    order, bounds = [], [0]
    for wdw in pad:
        v = wdw.reshape(-1)
        v = v[v != -100]
        if len(v):
            order.append(v)
            bounds.append(bounds[-1] + len(v))
    return np.concatenate(order), np.array(bounds)


def position_taps(gh, gw):
    """Four table rows and weights per patch (bilinear, half-pixel centres, zero outside). The tap code of the public
    source is given the grid as (w, h): the raster index i is read as row i // gh, column i % gh of a grid of gw rows and gh
    columns (the same thing for a square image)."""
    n = gh * gw
    i = np.arange(n)
    row, col = i // gh, i % gh
    size_row, size_col = gw, gh

    def axis(index, size):
        src = (index.astype(np.float32) + 0.5) * POS_SIDE / size - 0.5
        fl = np.floor(src)
        offs = np.array([0, 1])
        raw = fl.astype(np.int64)[:, None] + offs
        t = np.clip(raw, 0, POS_SIDE - 1)
        wt = np.clip(1 - np.abs(src[:, None] - fl[:, None] - offs), 0, None) * ((raw >= 0) & (raw <= POS_SIDE - 1))
        return t, wt.astype(np.float32)

    ht, hw = axis(row, size_row)
    wt_, ww = axis(col, size_col)
    idx = (ht[:, :, None] * POS_SIDE + wt_[:, None, :]).reshape(n, 4)
    wgt = (hw[:, :, None] * ww[:, None, :]).reshape(n, 4)
    return idx, wgt


def rope_tables(gh, gw):
    """cos, sin [N][96] in patch order: position_ids (row, col) flipped to (col, row), plus 1."""
    n = gh * gw
    i = np.arange(n)
    pos = np.stack([i % gw, i // gw], axis=1).astype(np.float32) + 1.0
    inv = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM // 2, 2, dtype=np.float32) / (HEAD_DIM // 2)))
    ang = (pos[:, :, None] * inv).reshape(n, -1)
    ang = np.concatenate([ang, ang], axis=1)
    return np.cos(ang), np.sin(ang)


def layer_types():
    return ["full" if (i % 4 == 3 or i == DEPTH - 1) else "window" for i in range(DEPTH)]


# ------------------------------------------------------------------------------------------------------- weights
class Weights:
    def __init__(self, path):
        f = open(path, "rb")
        self.m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = int.from_bytes(self.m[:8], "little")
        self.h = json.loads(self.m[8:8 + n])
        self.base = 8 + n

    def get(self, name):
        import torch
        t = self.h["model." + name]
        assert t["dtype"] == "BF16", t["dtype"]
        a, b = t["data_offsets"]
        bits = np.frombuffer(self.m, dtype="<u2", count=(b - a) // 2, offset=self.base + a).astype(np.uint32) << 16
        return torch.from_numpy(bits.view(np.float32).reshape(t["shape"]).copy())


def ln(x, w, b):
    import torch
    return torch.nn.functional.layer_norm(x, (WIDTH,), w, b, LN_EPS)


def gelu(x):
    import torch
    return torch.nn.functional.gelu(x)  # exact (erf)


def attention(q, k, v, bounds):
    """q, k, v [N][16][96]; softmax attention inside every segment of `bounds` (one segment: all)."""
    import torch
    out = torch.empty_like(q)
    for a, b in zip(bounds[:-1], bounds[1:]):
        qq, kk, vv = (t[a:b].transpose(0, 1) for t in (q, k, v))  # [16][len][96]
        s = torch.softmax(qq @ kk.transpose(1, 2) / math.sqrt(HEAD_DIM), dim=-1)
        out[a:b] = (s @ vv).transpose(0, 1)
    return out


def rotate(x, cos, sin):
    """x [N][16][96]; cos, sin [N][96]: x * cos + rotate_half(x) * sin."""
    import torch
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos[:, None] + rot * sin[:, None]


def encode(wts, patches, grid, out_dir, layers=DEPTH):
    import torch
    gh, gw = grid
    n = gh * gw
    win, bounds = window_index(gh, gw)
    full_bounds = np.array([0, n])
    idx, wgt = position_taps(gh, gw)
    cos, sin = rope_tables(gh, gw)

    def dump(name, t):
        np.save(os.path.join(out_dir, name + ".npy"), t.numpy() if hasattr(t, "numpy") else t)

    dump("window_index", win.astype(np.int32))
    x = torch.from_numpy(patches) @ wts.get("vision_tower.patch_embedder.patch_embedding.weight").T
    table = wts.get("vision_tower.patch_embedder.position_embedding_table.weight")
    pos = (table[torch.from_numpy(idx)] * torch.from_numpy(wgt)[:, :, None]).sum(1)
    x = x + pos
    dump("emb", x)
    x = ln(x, wts.get("vision_tower.ln_pre.weight"), wts.get("vision_tower.ln_pre.bias"))
    dump("lnpre", x)
    inv = torch.from_numpy(np.argsort(win))
    winT = torch.from_numpy(win)
    h = x[winT]
    c, s = torch.from_numpy(cos)[winT], torch.from_numpy(sin)[winT]
    types = layer_types()
    for i in range(layers):
        p = f"vision_tower.layers.{i}."
        y = ln(h, wts.get(p + "norm1.weight"), wts.get(p + "norm1.bias"))
        qkv = []
        for nm in ("q", "k", "v"):
            qkv.append((y @ wts.get(p + f"attn.{nm}_proj.weight").T + wts.get(p + f"attn.{nm}_proj.bias")).reshape(n, HEADS, HEAD_DIM))
        q, k, v = qkv
        q, k = rotate(q, c, s), rotate(k, c, s)
        a = attention(q, k, v, full_bounds if types[i] == "full" else bounds).reshape(n, WIDTH)
        h = h + a @ wts.get(p + "attn.proj.weight").T + wts.get(p + "attn.proj.bias")
        y = ln(h, wts.get(p + "norm2.weight"), wts.get(p + "norm2.bias"))
        y = gelu(y @ wts.get(p + "mlp.fc1.weight").T + wts.get(p + "mlp.fc1.bias"))
        h = h + y @ wts.get(p + "mlp.fc2.weight").T + wts.get(p + "mlp.fc2.bias")
        dump(f"layer_{i:02d}", h[inv])
        print(f"layer {i} {types[i]:6} max |h| {float(h.abs().max()):.1f}", flush=True)
    x = ln(h[inv], wts.get("vision_tower.ln_post.weight"), wts.get("vision_tower.ln_post.bias"))
    dump("post", x)
    # pixel shuffle: blocks of 2 x 2 patches in raster order of the blocks; column = channel * 4 + position in the block
    order = np.arange(n).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).transpose(0, 2, 1, 3).reshape(-1)
    sh = x[torch.from_numpy(order)].reshape(-1, MERGE * MERGE, WIDTH).permute(0, 2, 1).reshape(-1, WIDTH * MERGE * MERGE)
    dump("shuffled", sh)
    a1 = gelu(sh @ wts.get("vision_adapter.fc1.weight").T)
    dump("adapter1", a1)
    a2 = gelu(a1 @ wts.get("vision_adapter.fc2.weight").T)
    dump("adapter2", a2)
    pr = a2 @ wts.get("vision_projection.weight").T
    dump("proj", pr)
    feat = pr * torch.pow(pr.pow(2).mean(-1, keepdim=True) + TEXT_RMS_EPS, -0.5)
    dump("features", feat)
    return feat


def sizes_table(path):
    """Resize targets for a grid of image sizes (the Rust test reads this)."""
    rows = []
    rng = np.random.default_rng(7)
    sizes = [(h, w) for h in (1, 13, 14, 27, 28, 29, 100, 224, 336, 480, 512, 600, 720, 1024, 1080, 2000, 3000) for w in (1, 14, 28, 100, 224, 336, 480, 640, 1000, 1920, 4000)]
    sizes += [(int(h), int(w)) for h, w in rng.integers(20, 6000, size=(300, 2))]
    for h, w in sizes:
        if max(h, w) / min(h, w) > 200:
            continue
        for mt in (4096, 600):
            th, tw = smart_resize(h, w, PATCH * MERGE, mt)
            rows.append(f"{h} {w} {mt} {th} {tw}")
    open(path, "w").write("# height width max_tokens -> target height width (vision_ref.py --sizes)\n" + "\n".join(rows) + "\n")
    print(len(rows), "rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--layers", type=int, default=DEPTH)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sizes")
    a = ap.parse_args()
    if a.sizes:
        return sizes_table(a.sizes)
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    img = read_image(a.image)
    planar, patches, grid = prepare(img, a.max_tokens)
    np.save(os.path.join(a.out, "pixels.npy"), planar)
    np.save(os.path.join(a.out, "patches.npy"), patches)
    json.dump({"input": list(img.shape[:2]), "grid": list(grid), "tokens": grid[0] * grid[1] // 4}, open(os.path.join(a.out, "grid.json"), "w"))
    print("image", img.shape, "-> grid", grid, "tokens", grid[0] * grid[1] // 4, flush=True)
    encode(Weights(a.weights), patches, grid, a.out, a.layers)


if __name__ == "__main__":
    sys.exit(main())
