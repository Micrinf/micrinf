// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: gemv.h (GEMVKernel), reduction order of dot products (matmul of a [1, K] x [K, 1] product))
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
// ===== kGemvF16
  // y[N] = W x for an fp16 matrix W [N, K] (row-major) and fp16 x [K]: MLX's GEMVKernel (gemv.h, the non-transposed
  // "gemv_" kernel that mx::matmul(x, transpose(W)) runs for one row) with the same tile parameters as MLX's
  // gemv_axbpy dispatch picks (BM, BN, SM, SN, TM, TN), float accumulation.
  // GATE: the whole GEMV is skipped unless expert `prm[0]` is among idx[0..8) (FP16 routed experts).
  // Grid (ceil(N / (BM SM TM)) * 32, BN, BM), threadgroup (32, BN, BM). RZ: grid z = BM R, threadgroup z = input row
  // (x rows of K, y rows of N; every row as its own dispatch would compute it).
  constexpr int blockM = BM * SM * TM;
  threadgroup float tgp_memory[BN > 1 ? BN * (blockM + TM) : 1];
  if (RZ) {
    x += size_t(threadgroup_position_in_grid.z) * K;
    y += size_t(threadgroup_position_in_grid.z) * N;
  }
  if (GATE) {
    bool hit = false;
    for (int k = 0; k < 8; k++) hit = hit || (idx[k] == prm[0]);
    if (!hit) return;
  }
  q4_gemv<K, N, BM, BN, SM, SN, TM, TN>(w, q4_x_plain{x}, y, tgp_memory, threadgroup_position_in_grid.x,
                                        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
// ===== kGemvHn
  // kGemvF16 on hn = rms(hx, hc_norm, group 2048) computed on the fly (block_inject of a hyper-connection): the 1/rms
  // of the 4 streams are recomputed by this threadgroup in MLX's reduction order (q4_hyper_inv), so the result is
  // bit-identical to kRms followed by kGemvF16. Grid / threadgroup as kGemvF16 (BN * BM simdgroups); RZ as kGemvF16
  // (hx rows of K).
  if (RZ) {
    hx += size_t(threadgroup_position_in_grid.z) * K;
    y += size_t(threadgroup_position_in_grid.z) * N;
  }
  constexpr int blockM = BM * SM * TM;
  threadgroup float tgp_memory[BN > 1 ? BN * (blockM + TM) : 1];
  threadgroup float part[64];
  threadgroup float inv[4];
  q4_hyper_inv<BN * BM>(hx, part, inv, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  q4_gemv<K, N, BM, BN, SM, SN, TM, TN>(w, q4_x_hn{hx, nw, inv}, y, tgp_memory, threadgroup_position_in_grid.x,
                                        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
// ===== kDot
  // y[0] = fp16(dot(a, b)) for K <= 16384 fp16 values: MLX dot_product (dot.h, 32 items per thread, 512 threads) whose
  // single partial is then copied (MLX all-reduce of one element + cast), as mx::matmul does for a [1, K] x [K, 1]
  // product. OUT_SIG: write sigmoid of the fp16 result instead (MLX Sigmoid in fp16). Grid (512, 1, 1), threadgroup
  // (512, 1, 1). YS > 0: grid (512, R, 1), threadgroup y = input row (a rows of K, y[row YS]).
  if (YS > 0) {
    a += size_t(threadgroup_position_in_grid.y) * K;
    y += size_t(threadgroup_position_in_grid.y) * YS;
  }
  constexpr int ITEMS = 32, VEC = 8, SG = 16;
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, simd_id = simdgroup_index_in_threadgroup;
  int start = (simd_id * 32) * ITEMS + lane * VEC;
  float4 c = 0.0f;
  for (int i = 0; i < ITEMS; i += VEC) {
    int id = start + i * ITEMS;
    if (id + VEC <= K) {
      for (int j = 0; j < VEC; j += 4) {
        c += float4(*reinterpret_cast<const device half4*>(a + id + j)) * float4(*reinterpret_cast<const device half4*>(b + id + j));
      }
    } else {
      for (int j = 0; j < VEC; ++j) {
        int nidx = id + j;
        if (nidx < K) c[j & 3] += float(a[nidx]) * float(b[nidx]);
      }
    }
  }
  threadgroup float smem[SG];
  float sum = c[0] + c[1] + c[2] + c[3];
  sum = simd_sum(sum);
  if (lane == 0) smem[simd_id] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < SG) {
    sum = smem[tid];
    sum = simd_sum(sum);
    if (tid == 0) y[0] = OUT_SIG ? q4_sigmoid(static_cast<half>(sum)) : static_cast<half>(sum);
  }
