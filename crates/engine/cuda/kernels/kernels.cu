// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// CUDA kernels of the Micrinf engine (decode). Every kernel takes one parameter struct by value; the structs are
// mirrored by #[repr(C)] structs in crates/engine/cuda/src/params.rs (pointers first, then 32-bit scalars), so keep
// both in sync. The computations follow the Metal kernels of crates/engine/metal (src/kernels/*.metal,
// kernels/*.metal; same fp16 rounding points where cheap), which reproduce Apple MLX's op sequence (MIT, see NOTICE);
// reduction orders differ (warp shuffles), so results are close to, not bit-identical with, the Metal engine.
// Portions derived from Apple MLX (sdpa_vector, hadamard, rms_norm, rope, affine quantize; via the Metal bodies)
// are under the MIT license, Copyright (c) 2023 Apple Inc. (full text in NOTICE).
//
// This file is the one nvcc compiles; the kernels are in the files it includes, by operation and in an order that keeps
// every declaration before its use.
#include "common.cuh"
#include "trellis.cuh"
#include "dense.cuh"
#include "dense_tr.cuh"
#include "dense_tr_mma.cuh"
#include "hyper.cuh"
#include "deltanet.cuh"
#include "attention.cuh"
#include "experts.cuh"
#include "head.cuh"
#include "dense_prefill.cuh"
#include "deltanet_prefill.cuh"
#include "attention_prefill.cuh"
#include "experts_prefill.cuh"
#include "offload.cuh"
#include "pages.cuh"
