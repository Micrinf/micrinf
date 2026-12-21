#!/usr/bin/env python3
"""Writes the Core ML graphs of the Muse weight products (INT8 rows x INT8 weights, both given at run time) as compiled models.
  ane_products.py <out dir>
For 256 rows W and Y are transposed relative to the following layout.
Inputs: x0 [1, T, 1, K] (rows of the rotated activations), w0 [1, N, 1, K] (rows of the weights), INT8. K is cut in two halves and the
rows in blocks of 512; each half has its own result y0 / y1 [1, N, 1, T] (fp16, 2^-18 of the integer sum): adding them on the GPU is
cheaper than on the Neural Engine. Needs coremltools and Xcode's coremlcompiler; only for regenerating the files in crates/engine/metal/graphs/muse.
"""
import shutil, subprocess, sys
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil.mil import Builder as mb, types

SHAPES = {"p": (6656, 6656), "qkvg": (6656, 8704), "o": (4096, 6656)}  # name: (K, N)
ROWS = (256, 512, 1024, 2048)


def graph(k, n, t):
    half, block = k // 2, min(t, 512)
    xw = t == 256
    weight = (k, n) if xw else (n, k)

    def fn(x0, w0):
        outs = []
        for i in range(2):
            parts = []
            for r in range(0, t, block):
                x = mb.slice_by_size(x=x0, begin=[0, r, 0, i * half], size=[1, block, 1, half])
                start, size = ((i * half, 0), (half, n)) if xw else ((0, i * half), (n, half))
                w = mb.slice_by_size(x=w0, begin=[0, start[0], 0, start[1]], size=[1, size[0], 1, size[1]])
                x = mb.dequantize(input=mb.reshape(x=x, shape=[1, 1, block, half]), scale=np.float16(2.0**-7))
                w = mb.dequantize(input=mb.reshape(x=w, shape=[1, 1, *size]), scale=np.float16(2.0**-11))
                if xw:
                    parts.append(mb.reshape(x=mb.matmul(x=x, y=w), shape=[1, block, 1, n]))
                else:
                    parts.append(mb.reshape(x=mb.matmul(x=w, y=x, transpose_y=True), shape=[1, n, 1, block]))
            y = parts[0] if len(parts) == 1 else mb.concat(values=parts, axis=3)
            outs.append(mb.identity(x=y, name=f"y{i}"))
        return tuple(outs)

    specs = [mb.TensorSpec(shape=(1, t, 1, k), dtype=types.int8), mb.TensorSpec(shape=(1, weight[0], 1, weight[1]), dtype=types.int8)]
    return mb.program(input_specs=specs, opset_version=ct.target.iOS26)(fn)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (k, n) in SHAPES.items():
        for t in ROWS:
            m = ct.convert(graph(k, n, t), source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.macOS26, pass_pipeline=ct.PassPipeline.EMPTY, skip_model_load=True)
            pkg = out / f"{name}_{t}.mlpackage"
            m.save(str(pkg))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(out)], check=True, capture_output=True)
            shutil.rmtree(pkg)
            shutil.rmtree(out / f"{name}_{t}.mlmodelc" / "analytics", ignore_errors=True)


main()
