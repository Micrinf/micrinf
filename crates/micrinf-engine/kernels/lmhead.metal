// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// kQ8Rows follows the arithmetic order of MLX's qmv_fast (mlx/backend/metal/kernels/quantized.h) so that its
// results are bit-identical; those portions are derived from Apple MLX, distributed under the following license:
//
// MIT License
//
// Copyright © 2023 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// kQ8Rows: exact INT8 (MLX affine 8-bit, group 128) dot products for selected lm_head rows (stage 2 of the
// two-stage lm_head; also used by the MTP verify pass).
//
// Kernel sections: each `// ===== kName` line starts the body of constant kName (the text up to the next marker,
// byte for byte; see build.rs). Nothing between two markers may be edited without changing that kernel.
// ===== kQ8Rows

  // same arithmetic order as MLX qmv_fast (8-bit): lane = 8 consecutive values per 256-wide block, sequential x sum and
  // w.x sum per block, result += scale * accum + sum * bias, simd_sum at the end -> bit-identical to quantized_matmul
  constexpr uint G = K / 128;
  uint r = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  if (r >= M) return;
  uint row = uint(idx[r]);
  const device uint8_t* wl = (const device uint8_t*)(w + size_t(row) * (K / 4)) + lane * 8;
  const device half* xl = x + (r / MPR) * K + lane * 8;
  const device half* sl = s + size_t(row) * G + lane / 16;
  const device half* bl = b + size_t(row) * G + lane / 16;
  float result = 0.0f;
  for (uint k = 0; k < K; k += 256) {
    float sum = 0.0f, xt[8];
    for (uint i = 0; i < 8; ++i) { sum += xl[i]; xt[i] = xl[i]; }
    float accum = 0.0f;
    for (uint i = 0; i < 8; ++i) accum += xt[i] * wl[i];
    float sc = sl[0], bi = bl[0];
    result += sc * accum + sum * bi;
    wl += 256; xl += 256; sl += 2; bl += 2;
  }
  result = simd_sum(result);
  if (lane == 0) y[r] = static_cast<OutT>(result);
