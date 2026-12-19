"""Reports the weights of safetensors files that do not fit FP16 (above 65504) and the largest and smallest ones.

usage: python -I fp16_range.py FILE.safetensors...
"""
import sys

import torch
from safetensors import safe_open

for path in sys.argv[1:]:
    worst = []
    over = 0
    with safe_open(path, "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k).float()
            m = t.abs().max().item()
            nz = t[t != 0].abs()
            under = (nz < 6.0e-8).sum().item()  # round to zero in FP16
            sub = (nz < 6.1e-5).sum().item()   # subnormal in FP16
            if m > 65504:
                over += 1
            worst.append((m, k, under, sub, t.numel()))
    worst.sort(reverse=True)
    print(path, "tensors above 65504:", over)
    for m, k, u, s, n in worst[:6]:
        print(f"  max {m:10.3f} {k}  (flush-to-zero {u}, subnormal {s} of {n})")
    tot_u = sum(w[2] for w in worst)
    tot_s = sum(w[3] for w in worst)
    print("  total values flushed to zero:", tot_u, "subnormal:", tot_s, "of", sum(w[4] for w in worst))
