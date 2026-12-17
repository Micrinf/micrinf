# Licenses

Micrinf is licensed under the Apache License, Version 2.0 (`LICENSE`). Third-party code and attributions are listed
in `NOTICE`. This page summarizes what applies to which part of the repository and to the container images.

## Source code

| part | license | notes |
|---|---|---|
| everything under `crates/`, `tools/`, `docs/`, `docker/` | Apache-2.0, Copyright The Micrinf Authors | `LICENSE`; kernel sources carry an SPDX header (except the verbatim MLX header `nax.metal`) |
| Metal kernels ported from Apple MLX (`crates/engine/metal/...`, listed in NOTICE) | MIT (Apple Inc.) for the ported portions | the MLX notice is in NOTICE and in each file |
| `crates/engine/metal/kernels/nax.metal` | MIT (Apple Inc.), verbatim MLX header | |
| CUDA kernels ported from those Metal kernels (`crates/engine/cuda/kernels/`: `common.cuh`, `dense.cuh`, `hyper.cuh`, `attention.cuh`, `deltanet.cuh`, `head.cuh`) | Apache-2.0, with the MLX-derived portions under MIT | listed in NOTICE |
| CUDA routed-expert kernels (`crates/engine/cuda/kernels/trellis.cuh`) | Apache-2.0 | Micrinf's own code (trellis codebook, rows4 layout, format kernels) |

No code from TensorRT, TensorRT-LLM, TensorRT-Edge-LLM, CUTLASS / CuTe DSL or any prebuilt NVIDIA binary (cubins,
static libraries) is included. The CUDA kernels are compiled from source at build time.

The trellis weight code (bitshift trellis with a hashed codebook, random Hadamard incoherence processing) follows
the published QTIP / QuIP# methods; no code from their implementations is included. The CPU trellis kernel of the RTX
30xx Offload strategy (`crates/engine/cuda/csrc/trellis_cpu.cpp`) follows the method of ExLlamaV3 (MIT; credited in
NOTICE); no ExLlamaV3 code is included.

## Rust dependencies

All crates are permissively licensed (MIT, Apache-2.0, BSD, Zlib, Unicode-3.0 and similar; `cargo tree` /
`cargo license` list them). Additions for the CUDA engine: `libc` (MIT OR Apache-2.0) and, as a build dependency, `cc` (MIT OR Apache-2.0, to
compile the CPU expert kernels in `crates/engine/cuda/csrc`); the CUDA driver API is
bound by hand (`crates/engine/cuda/src/cuda.rs`) and loaded with `dlopen("libcuda.so.1")` at run time. On Linux the
HTTP client's native TLS links the system OpenSSL 3 (Apache-2.0; `libssl3` of the CUDA base image in the container
images).

## NVIDIA CUDA

- The engine links no CUDA library at build time. At run time it loads the NVIDIA driver library (`libcuda.so.1`)
  installed on the host (or injected into a container by the NVIDIA Container Toolkit) and, when installed, cuBLAS
  (`libcublas.so.13`, for the chunked prefill), both with `dlopen`; no CUDA library is vendored into the repository.
- The kernels are compiled with `nvcc` from the CUDA Toolkit; the toolkit is a build dependency only.
- Container images (`docker/Dockerfile.cuda`) are based on NVIDIA's CUDA base image (`nvcr.io/nvidia/cuda:*-base-*`)
  and keep its license files; the only other NVIDIA files they add are the cuBLAS libraries (`libcublas.so.13`,
  `libcublasLt.so.13`) copied from the CUDA toolkit of the build stage, which the CUDA Toolkit EULA
  (https://docs.nvidia.com/cuda/eula/, Attachment A) lists as redistributable. No TensorRT, cuDNN or compiler is in
  the images. Using and redistributing them is subject to the NVIDIA Deep Learning Container License and the CUDA
  Toolkit EULA; publish derived images only under those terms.

## Model weights and data

- The model weights are not part of this repository or the images; the model directory is downloaded separately and
  is subject to the model's own license.
- Speculative decoding with `--speculate dflash2` runs a DFlash 2 draft model (`incoai/Qwen4-35B-A3B-DFlash2`,
  Apache-2.0): the copy in the model directory's `dflash2/` folder (unmodified, with its license), or another one given
  with `--draft`. It is not part of this repository or the images. Micrinf's draft and tree code is its own implementation of the published
  method; no code from other DFlash implementations (such as SGLang) is included.
