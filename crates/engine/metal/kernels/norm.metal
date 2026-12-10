// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: rms_norm.metal (rms_single_row), rope.metal)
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
// ===== kRms
  // Qwen4 RMSNorm (reference Model::rms) of R rows of AXIS fp16 values: y = fp16((x / rms(x)) * (1 + w)) in float32, where
  // the 1/rms is MLX's rms_single_row (rms_norm.metal, N_READS 4, eps 1e-6) on the float32 copy of x. Row r reads
  // x[r * XS ...] and w[(r % WR) * AXIS ...] (WR = 1: one weight vector for all rows; > 1: e.g. the 4 hyper streams of
  // an 8192-wide weight), writes y[r * YS ...]. Grid (TG * R, 1, 1), threadgroup (TG, 1, 1), TG = ceil(AXIS / 128) * 32.
  constexpr int NR = 4;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  float acc = 0;
  float thread_x[NR];
  const device half* xr = x + size_t(row) * XS + lid * NR;
  if (lid * NR + NR <= AXIS) {
    for (int i = 0; i < NR; i++) {
      thread_x[i] = xr[i];
      acc += thread_x[i] * thread_x[i];
    }
  } else {
    for (int i = 0; i < NR; i++) {
      thread_x[i] = (lid * NR + i < AXIS) ? (float)xr[i] : 0;
      acc += thread_x[i] * thread_x[i];
    }
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) local_inv_mean[0] = metal::precise::rsqrt(acc / AXIS + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device half* wr = w + (row % WR) * AXIS + lid * NR;
  device half* yr = y + size_t(row) * YS + lid * NR;
  for (int i = 0; i < NR; i++) {
    if (lid * NR + i < AXIS) {
      float n = thread_x[i] * local_inv_mean[0];
      yr[i] = static_cast<half>(n * (1.0f + float(wr[i])));
    }
  }
// ===== kAttnPrep
  // Full-attention layer, after q_proj / kv_proj / indexer qk_proj (reference Model::attention + indexer, one token at
  // position pos = prm[0]):
  //   threadgroups 0..NH-1:  q head h = rms(qg[h * 2 HD ...], q_norm), RoPE (first RD dims, non-traditional) -> q[h]
  //   threadgroups NH..:     k head j = rms(kv[j HD ...], k_norm), RoPE -> kc[j][pos]; v head j -> vc[j][pos];
  //                          the first of them also appends the indexer key qk[IH * ID ...] -> ik[pos]
  // RMS as kRms (64 threads for HD 256), RoPE as MLX rope_single (rope.metal: inv_freq = exp2(-d / (RD/2) * log2
  // base), fast::cos / fast::sin of (float(pos) * inv_freq), float math, fp16 out); rb[0] = log2(base) as computed by
  // the MLX reference (std::log2(float)). Cache layout [NKV][CAP][HD]; KQ > 0: INT8 rows quantized here
  // (engine_header.metal q4_kv8_put4). Grid ((NH + NKV) * 64, 1, 1), threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = prm[0];
  const int wrow = WR ? prm[5] : pos;  // cache row (WR: a tiered sequence's slot row, engine/tiered.rs)
  const int prow = kv_row<LP>(pt, wrow);  // its physical row (paged KV)
  bool isq = hh < NH;
  uint j = isq ? 0 : hh - NH;
  const device half* xr = isq ? qg + hh * 2 * HD : kv + j * HD;
  const device half* wr = isq ? qn : kn;
  float acc = 0;
  float thread_x[NR];
  for (int i = 0; i < NR; i++) {
    thread_x[i] = xr[lid * NR + i];
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) local_inv_mean[0] = metal::precise::rsqrt(acc / HD + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * local_inv_mean[0];
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(wr[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* dst = isq ? q + hh * HD : kc + (size_t(j) * CAP + prow) * HD;
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < HD; d += TG) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float fd = static_cast<float>(dd) / static_cast<float>(HALF);
      float inv_freq = metal::precise::exp2(-fd * rb[0]);
      float L = 1.0f * static_cast<float>(pos);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(normed[dd]);
      float x2 = static_cast<float>(normed[dd + HALF]);
      float r = d < HALF ? x1 * costheta - x2 * sintheta : x1 * sintheta + x2 * costheta;
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    if (KQ != 0 && !isq) k8[d] = o;
    else dst[d] = o;
  }
  if (!isq) {
    if constexpr (KQ == 0) {
      device half* vd = vc + (size_t(j) * CAP + prow) * HD;
      for (uint d = lid; d < HD; d += TG) vd[d] = kv[NKV * HD + j * HD + d];
    } else {
      static_assert(TG * 4 == HD, "4 values per thread");
      constexpr int ROW = q4_kv_row<HD, KQ>();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const size_t r = (size_t(j) * CAP + prow) * ROW;
      q4_kv8_put4<HD, KQ>((device char*)kc + r, lid, half4(k8[4 * lid], k8[4 * lid + 1], k8[4 * lid + 2], k8[4 * lid + 3]));
      q4_kv8_put4<HD, KQ>((device char*)vc + r, lid, *(const device half4*)(kv + NKV * HD + j * HD + 4 * lid));
    }
    if (j == 0) {
      for (uint d = lid; d < ID; d += TG) ik[(size_t(pos) & 8191) * ID + d] = qk[IH * ID + d];  // ring of 8192 rows (kv::IK_RING)
    }
  }
