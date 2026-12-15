// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized_nax.h (affine_qmm_t_nax))
// so that the results are bit-identical to MLX's; those portions are distributed under the following license:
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
// Prefill dense INT8 GEMM (MLX affine 8-bit g128) on the M5 neural accelerators (NAX tiles of the inlined MLX steel
// nax.h, kernels/nax.metal). MLX-style body, wrapped by src/prefill/kernels.rs (header: kNaxHeader +
// kPfHeader, kernels/prefill_header.metal).
//
// Design notes (measured on the M5, interleaved with MLX's quantized matmul):
// * The pure-MMA ceiling of this tile structure (16x32x16 NAX MMAs from threadgroup B fragments) is ~14 TFLOP/s;
//   MLX's staged qmm reaches ~12.9 (92 %). A hand-written variant with uint4 weight fetches, half4 stores and the
//   activation fragments built once per 16-column slice was 7-10 % slower than MLX at the same tile shape; larger
//   tiles (BM 128: TM 2 doubles the prefetched activation registers) and activation tiles in threadgroup memory
//   (coalesced loads, needed for WN > 1) were slower still (5-12 TFLOP/s). fma / vector uchar4 dequant: no gain.
// * So the kernel is MLX's own staged structure (pf_mm_t_nax_staged in kPfHeader, a verbatim port specialised to
//   8-bit / half / compile-time K, N): bit-identical to mx.quantized_matmul for M > 16 and at MLX's speed. The gain
//   for prefill comes from what surrounds it (no host syncs, fused epilogues, concurrent dispatch), not the GEMM.
//
// ===== kPfQ8Gemm
  // y[M, N] = x[M, K] W^T, W in MLX affine 8-bit g128 layout: w uint32 [N, K/4] (byte j of word i = column 4 i + j,
  // w = u * s + b), s / b half [N, K/128]; x half [M, K] row-major; y half [M, N]; float accumulation, weights
  // dequantized to half exactly as MLX (half(s * float(u) + b)). prm int [1] = M (runtime). Template: K, N, BM, WM
  // (BM / WM rows per simdgroup, 16 = MLX). BN = BK = 64. Grid (N / 64 * WM * 32, ceil(M / BM), 1), threadgroup
  // (WM * 32, 1, 1).
  threadgroup half Ws[2 * 64 * (64 + 8)];
  pf_mm_t_nax_staged<K, N, BM, 64, 64, BM / WM, true>(w, s, b, x, y, Ws, prm[0], threadgroup_position_in_grid,
                                                       simdgroup_index_in_threadgroup, thread_index_in_simdgroup);

// ===== kPfF16Gemm
  // y[M, N] = x[M, K] W^T with fp16 W [N, K] (the unquantized projections: in_proj_ba, kv_proj, indexer qk_proj,
  // router (+ shared_expert_gate row)): kPfQ8Gemm's staged NAX structure with a plain fp16 weight loader. N % 64 == 0
  // (pad the weight rows), K % 64 == 0. prm int [1] = M. Grid / threadgroup as kPfQ8Gemm.
  threadgroup half Ws[2 * 64 * (64 + 8)];
  pf_mm_t_nax_staged<K, N, BM, 64, 64, BM / WM, false>(w, (const device half*)w, (const device half*)w, x, y, Ws, prm[0],
                                                        threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                                                        thread_index_in_simdgroup);

// ===== kPfMm
  // y[M, N] = x[M, K] W^T, fp16, float sums: one matmul2d tile of 64 rows x 32 columns per simdgroup, both operands
  // straight from device memory, K in blocks of 64 (M5: 17 to 23 % faster than the staged kPfF16Gemm for 2,048 rows). K
  // and N multiples of 128, rows rounded up to 64 (x and y must have them). Grid (N / 128 * 128, ceil(M / 64), 1),
  // threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 64, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 64), S{1, K}), b((device half*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 64>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, 64>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      o[size_t(q[1]) * N + q[0]] = half(c[i]);
    }

// ===== kPfMmDown
  // A hyper-connection's down projection with kPfHyperAct: a = silu(y / 4) (fp16 steps). Grid and threadgroup as kPfMm.
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 64, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 64), S{1, K}), b((device half*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 64>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, 64>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      const half v = half(c[i]) * half(0.25);
      o[size_t(q[1]) * N + q[0]] = v * q4_sigmoid(v);
    }

// ===== kPfMmMix
  // A hyper-connection's up projection with kPfHyperMix: a simdgroup computes 32 columns of 32 rows for the four
  // streams (rows s 2048 + c of the up weights) and mixes them, so the [M, 8192] product is never written: mixed = mean
  // over s of sigmoid(up) hn, fp16 steps in stream order; INJ: the inject factors from bi. K 256. Grid (2048 / 32 * 32,
  // ceil(M / 32), 1), threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 32, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 32>(0, 0));
  half mix[40];
  STEEL_PRAGMA_UNROLL
  for (int r = 0; r < 4; r++) {
    Tn b((device half*)w + size_t(r * 2048 + no) * K, E(K, 32), S{1, K});
    using B = decltype(b.template slice<64, 32>(0, 0));
    auto c = op.template get_destination_cooperative_tensor<A, B, float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
    for (int k = 0; k < K; k += 64) {
      auto s = a.template slice<64, 32>(k, 0);
      auto t = b.template slice<64, 32>(k, 0);
      op.run(s, t, c);
    }
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto q = c.get_multidimensional_index(i);
        const half p = q4_sigmoid(half(c[i])) * hn[size_t(mo + q[1]) * 8192 + r * 2048 + no + q[0]];
        mix[i] = r == 0 ? p + half(0) : p + mix[i];
        if (r == 3) y[size_t(mo + q[1]) * 2048 + no + q[0]] = mix[i] * half(0.25);
      }
  }
  if (INJ && no == 0)
    for (uint j = thread_index_in_simdgroup; j < 128; j += 32) inj[size_t(mo) * 4 + j] = half(2) * q4_sigmoid(bi[size_t(mo) * 4 + j] * half(0.25));
