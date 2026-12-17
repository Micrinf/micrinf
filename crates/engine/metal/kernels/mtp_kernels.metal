// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: rms_norm.metal, quantized.h (qmv_fast, affine_quantize, affine_dequantize), gemv.h, rope.metal, sdpa_vector.h)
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
// ===== kMtpRms
  // Qwen4 RMSNorm (reference Model::rms) of R rows of AXIS fp16 values: y = fp16((x / rms(x)) * (1 + w)) in float32, the
  // 1/rms as MLX rms_norm on the float32 copy (N_READS 4, eps 1e-6): rms_single_row for AXIS <= 4096 (threadgroup
  // ceil(AXIS / 128) * 32), rms_looped above (threadgroup 1024). Row r reads x[r XS ...], w[(r % WR) AXIS ...]
  // (WR = 4: the 4 hyper streams of an 8192 weight), writes y[r YS ...]. Grid (TG R, 1, 1), threadgroup (TG, 1, 1).
  constexpr int NR = 4;
  constexpr bool LOOPED = AXIS > 4096;
  constexpr int SR = LOOPED ? 1 : NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x, lsize = threads_per_threadgroup.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const device half* xr = x + size_t(row) * XS;
  float acc = 0;
  float thread_x[SR];
  if (LOOPED) {
    for (uint r = 0; r < AXIS; r += lsize * NR) {
      if (r + lid * NR + NR <= AXIS) {
        for (int i = 0; i < NR; i++) {
          float xi = xr[r + lid * NR + i];
          acc += xi * xi;
        }
      } else {
        for (int i = 0; i < NR; i++) {
          if (r + lid * NR + i < AXIS) {
            float xi = xr[r + lid * NR + i];
            acc += xi * xi;
          }
        }
      }
    }
  } else {
    if (lid * NR + NR <= AXIS) {
      for (int i = 0; i < SR; i++) {
        thread_x[i] = xr[lid * NR + i];
        acc += thread_x[i] * thread_x[i];
      }
    } else {
      for (int i = 0; i < SR; i++) {
        thread_x[i] = (lid * NR + i < AXIS) ? (float)xr[lid * NR + i] : 0;
        acc += thread_x[i] * thread_x[i];
      }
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
  const device half* wr = w + (row % WR) * AXIS;
  device half* yr = y + size_t(row) * YS;
  if (LOOPED) {
    for (uint r = 0; r < AXIS; r += lsize * NR) {
      for (int i = 0; i < NR; i++) {
        uint c = r + lid * NR + i;
        if (c < AXIS) {
          float n = float(xr[c]) * local_inv_mean[0];
          yr[c] = static_cast<half>(n * (1.0f + float(wr[c])));
        }
      }
    }
  } else {
    for (int i = 0; i < SR; i++) {
      uint c = lid * NR + i;
      if (c < AXIS) {
        float n = thread_x[i] * local_inv_mean[0];
        yr[c] = static_cast<half>(n * (1.0f + float(wr[c])));
      }
    }
  }
// ===== kMtpGemv
  // y = W x for an fp16 matrix W [N, K] per input row (MLX gemv, tiles as gemv_axbpy picks them; one row = one
  // mx::matmul of a single row). Row r: x[r K ...] -> y[r N ...]. NTG = ceil(N / (BM SM TM)) threadgroups per row.
  // Grid (NTG * 32 * R, BN, BM), threadgroup (32, BN, BM).
  constexpr int blockM = BM * SM * TM;
  constexpr int NTG = (N + blockM - 1) / blockM;
  threadgroup float tgp_memory[BN > 1 ? BN * (blockM + TM) : 1];
  uint row = threadgroup_position_in_grid.x / NTG, tgx = threadgroup_position_in_grid.x % NTG;
  mq_gemv<K, N, BM, BN, SM, SN, TM, TN>(w, mq_x1{x + size_t(row) * K}, y + size_t(row) * N, tgp_memory, tgx,
                                        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
// ===== kMtpDot
  // y[r] = fp16(dot(a_r, b)) per row r (shared_expert_gate [1, K]): MLX dot_product (dot.h, 32 items per thread, 512
  // threads), as mx::matmul of one [1, K] x [K, 1] product; OUT_SIG: sigmoid of the fp16 result (MLX Sigmoid, fp16).
  // Grid (512 R, 1, 1), threadgroup (512, 1, 1).
  constexpr int ITEMS = 32, VEC = 8, SG = 16;
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, simd_id = simdgroup_index_in_threadgroup;
  uint row = threadgroup_position_in_grid.x;
  const device half* ar = a + size_t(row) * K;
  int start = (simd_id * 32) * ITEMS + lane * VEC;
  float4 c = 0.0f;
  for (int i = 0; i < ITEMS; i += VEC) {
    int id = start + i * ITEMS;
    if (id + VEC <= K) {
      for (int j = 0; j < VEC; j += 4) {
        c += float4(*reinterpret_cast<const device half4*>(ar + id + j)) * float4(*reinterpret_cast<const device half4*>(b + id + j));
      }
    } else {
      for (int j = 0; j < VEC; ++j) {
        int nidx = id + j;
        if (nidx < K) c[j & 3] += float(ar[nidx]) * float(b[nidx]);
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
    if (tid == 0) y[row] = OUT_SIG ? mq_sigmoid(static_cast<half>(sum)) : static_cast<half>(sum);
  }
// ===== kMtpAttnPrep
  // MTP attention (reference Model::attention) for R rows at positions p0[0] + m: per row m (threadgroup y)
  //   threadgroups 0..NH-1: q head h = rms(qg[m][h 2 HD ...], q_norm), RoPE (first RD dims, non-traditional) -> q[m][h]
  //   threadgroups NH..:    k head j = rms(kv[m][j HD ...], k_norm), RoPE -> kc[j][pos]; v head j -> vc[j][pos]
  // RMS as kMtpRms (64 threads for HD 256), RoPE as MLX rope (inv_freq = exp2(-d / (RD/2) * log2 base), fast cos / sin
  // of float(pos) * inv_freq, float math, fp16 out); rb[0] = log2(base) (std::log2(float) of the reference). Q: rows whose
  // queries are not needed may hold garbage (their q rows are not read). Cache [NKV][CAP][HD]; KQ > 0: INT8 rows
  // (engine_header.metal q4_kv8_put4). Grid ((NH + NKV) * 64, R, 1), threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = p0[0] + int(m);
  const int prow = kv_row<LP>(pt, pos);  // physical row (paged KV)
  bool isq = hh < NH;
  uint j = isq ? 0 : hh - NH;
  const device half* xr = isq ? qg + size_t(m) * NH * 2 * HD + hh * 2 * HD : kv + size_t(m) * 2 * NKV * HD + j * HD;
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
  device half* dst = isq ? q + size_t(m) * NH * HD + hh * HD : kc + (size_t(j) * CAP + prow) * HD;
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
    for (uint d = lid; d < HD; d += TG) vd[d] = kv[size_t(m) * 2 * NKV * HD + NKV * HD + j * HD + d];
    } else {
      static_assert(TG * 4 == HD, "4 values per thread");
      constexpr int ROW = q4_kv_row<HD, KQ>();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const size_t r = (size_t(j) * CAP + prow) * ROW;
      q4_kv8_put4<HD, KQ>((device char*)kc + r, lid, half4(k8[4 * lid], k8[4 * lid + 1], k8[4 * lid + 2], k8[4 * lid + 3]));
      q4_kv8_put4<HD, KQ>((device char*)vc + r, lid, *(const device half4*)(kv + size_t(m) * 2 * NKV * HD + NKV * HD + j * HD + 4 * lid));
    }
  }
// ===== kMtpSdpa
  // Causal attention of R query rows over the MTP KV cache: row m attends keys 0 .. n0[0] + m - 1 (key i at cache row
  // i), MLX sdpa_vector (BN = BD = 32, 1024 threads) per row — with a causal mask MLX skips the masked keys, so each row
  // equals the unmasked one-query kernel over its visible keys — then the output gate of reference Model::attention:
  // og[m][h, d] = fp16(o) * sigmoid(qg[m][h 2 D + D + d]) (fp16 ops). scale = sc[0]. KQ > 0: INT8 cache rows,
  // dequantized on load. Grid (NH * 1024, R, 1), threadgroup (1024, 1, 1).
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = D / BD;
  typedef float U;
  thread U qv[qk_per_thread];
  thread U kk[qk_per_thread];
  thread U o[v_per_thread];
  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];
  uint simd_gid = simdgroup_index_in_threadgroup, simd_lid = thread_index_in_simdgroup;
  const int head = threadgroup_position_in_grid.x;
  const int m = threadgroup_position_in_grid.y;
  const int kv_head = head / (NH / NKV);
  const int N = n0[0] + m;
  const float scale = sc[0];
  const device half* queries = q + size_t(m) * NH * D + head * D + simd_lid * qk_per_thread;
  const device half* kbase = kc + size_t(kv_head) * CAP * D + simd_lid * qk_per_thread;
  const device half* vbase = vc + size_t(kv_head) * CAP * D + simd_lid * v_per_thread;
  for (int i = 0; i < qk_per_thread; i++) qv[i] = static_cast<U>(scale) * queries[i];
  for (int i = 0; i < v_per_thread; i++) o[i] = 0;
  U max_score = mq_finite_min;
  U sum_exp_score = 0;
  if constexpr (KQ == 0) {
  int pc = 0;  // paged: the pages of the simdgroup's next 32 keys, one per lane
  int pnx = 0;
  if (LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    int p = i;
    if (LP > 0) {
      p = (pnx << LP) | (i & ((1 << LP) - 1));
      const int k1 = k + 1;
      if ((k1 & 31) == 0) {
        const int j = i + BN + BN * int(simd_lid);
        pc = j < N ? pt[j >> LP] : 0;
      }
      pnx = simd_shuffle(pc, ushort(k1 & 31));
    }
    const device half* keys = kbase + size_t(p) * D;
    const device half* values = vbase + size_t(p) * D;
    for (int j = 0; j < qk_per_thread; j++) kk[j] = keys[j];
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) score += qv[j] * kk[j];
    score = simd_sum(score);
    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[j];
  }
  } else {
  constexpr int ROW = q4_kv_row<D, KQ>();
  static_assert(qk_per_thread == 8 && v_per_thread == 8, "8 values per lane");
  const device char* kb8 = (const device char*)kc + size_t(kv_head) * CAP * ROW;
  const device char* vb8 = (const device char*)vc + size_t(kv_head) * CAP * ROW;
  int pc = 0;  // paged: the pages of the simdgroup's next 32 keys, one per lane
  int pnx = 0;
  if (LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    half keys[8], values[8];
    int p = i;
    if (LP > 0) {
      p = (pnx << LP) | (i & ((1 << LP) - 1));
      const int k1 = k + 1;
      if ((k1 & 31) == 0) {
        const int j = i + BN + BN * int(simd_lid);
        pc = j < N ? pt[j >> LP] : 0;
      }
      pnx = simd_shuffle(pc, ushort(k1 & 31));
    }
    q4_kv8_get8<D, KQ>(kb8 + size_t(p) * ROW, simd_lid * 8, keys);
    q4_kv8_get8<D, KQ>(vb8 + size_t(p) * ROW, simd_lid * 8, values);
    for (int j = 0; j < qk_per_thread; j++) kk[j] = keys[j];
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) score += qv[j] * kk[j];
    score = simd_sum(score);
    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[j];
  }
  }
  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);
  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      uint d = simd_gid * v_per_thread + i;
      half ov = static_cast<half>(o[i]);
      og[size_t(m) * NH * D + head * D + d] = ov * mq_sigmoid(qg[size_t(m) * NH * 2 * D + head * 2 * D + D + d]);
    }
  }
// ===== kMtpRouter
  // kernels/trellis.metal kRouterTopK (softmax in float32 over the fp16 logits, the K largest, renormalised) for row
  // r = threadgroup: logits[r E ...] -> idx[r K ...], w[r K ...]. Grid (E R, 1, 1), threadgroup (E, 1, 1).
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint row = threadgroup_position_in_grid.x;
  constexpr uint NSG = E / 32;
  threadgroup float red[NSG];
  threadgroup float bcast;
  threadgroup int redi_[NSG];
  float l = float(logits[row * E + tid]);
  float m = simd_max(l);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float mm = red[0]; for (uint i = 1; i < NSG; ++i) mm = max(mm, red[i]); bcast = mm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p = exp(l - bcast);
  float s = simd_sum(p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float ss = 0.0f; for (uint i = 0; i < NSG; ++i) ss += red[i]; bcast = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  p = p / bcast;
  // top-K (the K largest in order, ties to the lower index): for NSG K <= 64 candidates in two levels without
  // threadgroup barriers per round (each simdgroup's top K by shuffles, then simdgroup 0 picks the top K of the NSG K
  // candidates; the same entries in the same order as K rounds of a threadgroup argmax), else K threadgroup rounds
  constexpr bool FAST = NSG * K <= 64;
  constexpr uint NC = FAST ? NSG * K : 1;
  threadgroup float cv[NC];
  threadgroup int ci[NC];
  threadgroup float topv[K];
  threadgroup int topi[K];
  float cur = p;
  if (FAST) {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { cv[sg * K + k] = v; ci[sg * K + k] = i; }
      if (int(tid) == i) cur = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      constexpr uint CPL = (NC + 31) / 32;
      float cvl[CPL];
      int cil[CPL];
      for (uint c = 0; c < CPL; ++c) {
        uint j = c * 32 + lane;
        cvl[c] = j < NC ? cv[j] : -2.0f;
        cil[c] = j < NC ? ci[j] : 0x7fffffff;
      }
      for (uint k = 0; k < K; ++k) {
        float v = cvl[0]; int i = cil[0];
        for (uint c = 1; c < CPL; ++c) if (cvl[c] > v || (cvl[c] == v && cil[c] < i)) { v = cvl[c]; i = cil[c]; }
        for (uint o = 16; o > 0; o >>= 1) {
          float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
          if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if (lane == 0) { topv[k] = v; topi[k] = i; }
        for (uint c = 0; c < CPL; ++c) if (cil[c] == i) cvl[c] = -1.0f;
      }
    }
  } else {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { red[sg] = v; redi_[sg] = i; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float bv = red[0]; int bi = redi_[0];
        for (uint j = 1; j < NSG; ++j) if (red[j] > bv || (red[j] == bv && redi_[j] < bi)) { bv = red[j]; bi = redi_[j]; }
        topv[k] = bv; topi[k] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(tid) == topi[k]) cur = -1.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) sum += topv[k];
    for (uint k = 0; k < K; ++k) { idx[row * K + k] = topi[k]; w[row * K + k] = static_cast<half>(topv[k] / sum); }
  }
// ===== kMtpCombine
  // End of the MTP MoE block for row m (reference Model::mtp_moe + the inject of mtp_step), fp16 ops:
  //   acc = sum_k fp16(y[m KE + k] * w[m KE + k])   (from 0, in k order)
  //   z = acc + fp16(sg[m] * sh[m])                 (sg = sigmoid(shared_expert_gate x), sh = shared expert output)
  //   hx[m][s H + r] = h0[m][s H + r] + fp16(z * inj[m][s])   (hx may alias h0)
  // Grid (H, R, 1).
  uint r = thread_position_in_grid.x, m = thread_position_in_grid.y;
  half acc = 0;
  for (int k = 0; k < KE; k++) {
    half p = y[size_t(m * KE + k) * H + r] * w[m * KE + k];
    acc = p + acc;
  }
  half ps = sg[m] * sh[size_t(m) * H + r];
  half z = acc + ps;
  for (int s = 0; s < NS; s++) {
    half p = z * inj[m * NS + s];
    size_t o = size_t(m) * NS * H + s * H + r;
    hx[o] = h0[o] + p;
  }
// ===== kMtpScatter
  // Stage 2 write-back: logits[(r / MPR) * VP + idx[r]] = y[r] (put_along_axis of the reference; y from kernels/lmhead.metal
  // kQ8Rows with the same MPR). Grid (M, 1, 1).
  uint r = thread_position_in_grid.x;
  logits[size_t(r / MPR) * VP + idx[r]] = y[r];
// ===== kMtpArgmax
  // Greedy pick per row m = threadgroup y: first index of the maximum of V fp16 logits at logits[m VP ...] (MLX
  // argmax); out[2 m] = index (vocabulary A), out[2 m + 1] = vmap[index] (token id). Grid (1024, R, 1),
  // threadgroup (1024, 1, 1).
  threadgroup half bv[32];
  threadgroup int bix[32];
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint m = threadgroup_position_in_grid.y;
  const device half* lg = logits + size_t(m) * VP;
  half v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = tid; i < V; i += 1024) {
    half c = lg[i];
    if (c > v || ix == 0x7fffffff) { v = c; ix = i; }
  }
  for (uint o = 16; o > 0; o >>= 1) {
    half v2 = simd_shuffle_xor(v, o);
    int i2 = simd_shuffle_xor(ix, o);
    if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
  }
  if (lane == 0) { bv[sg] = v; bix[sg] = ix; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    v = bv[lane];
    ix = bix[lane];
    for (uint o = 16; o > 0; o >>= 1) {
      half v2 = simd_shuffle_xor(v, o);
      int i2 = simd_shuffle_xor(ix, o);
      if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
    }
    if (lane == 0) { out[2 * m] = ix; out[2 * m + 1] = vmap[ix]; }
  }
