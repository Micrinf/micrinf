// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized.h (qmv_fast))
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
// ===== kQmv
  // y[N] = W x with W in MLX affine BITS-bit g128 layout (w u32 [N, K * BITS / 32], s / b half [N, K / 128]):
  // MLX qmv_fast (quantized.h, results_per_simdgroup 4, 2 simdgroups per threadgroup) bit for bit.
  // Grid (32, N / 4, 1), threadgroup (32, 2, 1).
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
  if (row0 >= N) return;
  uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
  float res[4];
  q4_qmv_rows<K, BITS>(w, s, b, q4_x_plain{x}, rows, lane, res);
  if (lane == 0) {
    for (int r = 0; r < 4; r++) y[rows[r]] = static_cast<half>(res[r]);
  }
// ===== kQmvInject
  // out_proj / o_proj with the hyper-connection inject epilogue (reference Model::decode_step `inject`):
  //   y = W x (fp16, MLX qmv_fast), hx[s * N + r] = h0[s * N + r] + fp16(y[r] * inj[s]) for the NS streams.
  // hx may alias h0 (in-place update: each element is read and written by the same thread). Grid as kQmv.
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
  if (row0 >= N) return;
  uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
  float res[4];
  q4_qmv_rows<K, 8>(w, s, b, q4_x_plain{x}, rows, lane, res);
  if (lane < 4) {
    half yv = static_cast<half>(res[lane]);
    uint r = rows[lane];
    for (int st = 0; st < NS; st++) {
      half p = yv * inj[st];  // separate statements: no fma contraction (MLX rounds the product)
      hx[st * N + r] = h0[st * N + r] + p;
    }
  }
// ===== kQmvHyperDown
  // First half of the unfused hyper-connection: dn = W_down hn (MLX qmv_fast 8-bit, K = NS * 2048) with
  // hn = rms(hx, hc_norm, group 2048) computed on the fly from the 1/rms that every threadgroup recomputes in MLX's
  // order (q4_hyper_inv): bit-identical to kRms + kQmv. One threadgroup of SPLIT simdgroups per 4 output rows (the
  // K blocks split across simdgroups, accumulated in MLX's order: q4_qmv_rows_split). Threadgroup 0 also writes the
  // 1/rms to inv_out for kQmvHyperUp. Grid (32 * SPLIT, N / 4, 1), threadgroup (32 * SPLIT, 1, 1).
  constexpr int NB = K / 256;
  threadgroup float part[64];
  threadgroup float inv[4];
  threadgroup float buf[NB * 4 * 32];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  q4_hyper_inv<SPLIT>(hx, part, inv, sg, lane);
  if (threadgroup_position_in_grid.y == 0 && sg == 0 && lane < 4) inv_out[lane] = inv[lane];
  uint row0 = threadgroup_position_in_grid.y * 4;
  uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
  float res[4];
  q4_qmv_rows_split<K, 8, SPLIT>(w, s, b, q4_x_hn{hx, nw, inv}, rows, sg, lane, buf, res);
  if (sg == 0 && lane == 0) {
    for (int r = 0; r < 4; r++) y[rows[r]] = static_cast<half>(res[r]);
  }
// ===== kQmvHyperUp
  // Second half of the unfused hyper-connection (reference Model::hyper) for one token:
  //   t = dn / 4, w = t * sigmoid(t)                 (fp16 ops; computed on the fly as the GEMV input)
  //   up = W_up w (MLX qmv_fast, 8-bit, K = D)      the 4 rows of a simdgroup are the NS stream rows of one channel
  //   mixed[c] = mean_s(sigmoid(up[s H + c]) * hn[s H + c])   (fp16 products, fp16 sum from 0 in stream order, * 1/NS)
  //   with hn = fp16(hx / rms * (1 + nw)) from inv (kQmvHyperDown's 1/rms)
  //   COMB: inj[s] = 2 * sigmoid(bi[s] / 4)           (fp16 ops)
  // Grid (32, H, 1) (= NS * H / 4 simdgroups for NS = 4), threadgroup (32, 2, 1).
  struct XF {
    const device half* dn;
    half operator()(int i) const {
      half t = dn[i] / half(NS);
      return t * q4_sigmoid(t);
    }
  };
  uint lane = thread_index_in_simdgroup;
  uint c = threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup;
  if (COMB && c == 0 && lane < NS) {
    half t = bi[lane] / half(NS);
    inj[lane] = half(2) * q4_sigmoid(t);
  }
  if (c >= H) return;
  uint rows[4];
  for (int r = 0; r < 4; r++) rows[r] = r * H + c;
  float res[4];
  q4_qmv_rows<K, 8>(uw, us, ub, XF{dn}, rows, lane, res);
  if (lane == 0) {
    half acc = 0;
    for (int r = 0; r < 4; r++) {
      float n = float(hx[r * H + c]) * inv[r];
      half hn = static_cast<half>(n * (1.0f + float(nw[r * H + c])));
      half p = q4_sigmoid(static_cast<half>(res[r])) * hn;
      acc = p + acc;
    }
    mixed[c] = acc * half(1.0f / NS);
  }
// ===== kQmvSwiglu
  // shared expert down projection: x = silu(g) * u with g = gu[0:K], u = gu[K:2K] (fp16 ops as reference Model::moe),
  // y = W x (MLX qmv_fast 8-bit). Grid / threadgroup as kQmv.
  struct XF {
    const device half* gu;
    half operator()(int i) const { return q4_silu(gu[i]) * gu[K + i]; }
  };
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
  if (row0 >= N) return;
  uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
  float res[4];
  q4_qmv_rows<K, 8>(w, s, b, XF{gu}, rows, lane, res);
  if (lane == 0) {
    for (int r = 0; r < 4; r++) y[rows[r]] = static_cast<half>(res[r]);
  }
