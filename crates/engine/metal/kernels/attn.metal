// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: sdpa_vector.h, hadamard.h, rope.metal, arg_reduce (argpartition order))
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
// ===== kSdpa
  // One-query attention over the KV cache, MLX sdpa_vector (sdpa_vector.h, BN = BD = 32, 1024 threads, no mask) bit for
  // bit, followed by the output gate of reference Model::attention: og[h, d] = fp16(o) * sigmoid(gate) (fp16 ops) with
  // gate = qg[h * 2 D + D + d]. Keys / values: cache [NKV][CAP][D]; N = prm[1] keys, key i at position i, or (SPARSE)
  // at position tok[i] (the gathered selection of the indexer, same order as mx::take). scale = sc[0]. KQ > 0: INT8
  // cache rows (engine_header.metal q4_kv8_*), dequantized to the fp16 values on load, the arithmetic unchanged.
  // Grid (NH * 1024, 1, 1), threadgroup (1024, 1, 1).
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
  const int kv_head = head / (NH / NKV);
  const int N = prm[1];
  const float scale = sc[0];
  const device half* queries = q + head * D + simd_lid * qk_per_thread;
  const device half* kbase = kc + size_t(kv_head) * CAP * D + simd_lid * qk_per_thread;
  const device half* vbase = vc + size_t(kv_head) * CAP * D + simd_lid * v_per_thread;
  for (int i = 0; i < qk_per_thread; i++) qv[i] = static_cast<U>(scale) * queries[i];
  for (int i = 0; i < v_per_thread; i++) o[i] = 0;
  U max_score = q4_finite_min;
  U sum_exp_score = 0;
  if constexpr (KQ == 0) {
  // dense + paged: every 32 iterations the lanes load the pages of the simdgroup's next 32 keys (one gather),
  // each iteration takes its key's page by a shuffle (the loop bounds are uniform in the simdgroup)
  // (the next iteration's page is shuffled out one iteration ahead: the address is ready when the loop comes round)
  int pc = 0, pnx = 0;
  if (!SPARSE && LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    int p;
    if (SPARSE) p = tok[i];  // (kIdxTopk writes physical rows)
    else if (LP == 0) p = i;
    else {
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
  // dense + paged: every 32 iterations the lanes load the pages of the simdgroup's next 32 keys (one gather),
  // each iteration takes its key's page by a shuffle (the loop bounds are uniform in the simdgroup)
  // (the next iteration's page is shuffled out one iteration ahead: the address is ready when the loop comes round)
  int pc = 0, pnx = 0;
  if (!SPARSE && LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    int p;
    if (SPARSE) p = tok[i];  // (kIdxTopk writes physical rows)
    else if (LP == 0) p = i;
    else {
      p = (pnx << LP) | (i & ((1 << LP) - 1));
      const int k1 = k + 1;
      if ((k1 & 31) == 0) {
        const int j = i + BN + BN * int(simd_lid);
        pc = j < N ? pt[j >> LP] : 0;
      }
      pnx = simd_shuffle(pc, ushort(k1 & 31));
    }
    half keys[8], values[8];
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
      og[head * D + d] = ov * q4_sigmoid(qg[head * 2 * D + D + d]);
    }
  }
// ===== kHadamardSin
  // xh = hadamard_transform(x * sin, scale 1) for N = 2048 fp16 values: the fp16 product (MLX multiply) then MLX
  // hadamard_n<half, 2048, 16, 4> (hadamard.h: two radix-16 stages and a final radix-8 stage in threadgroup fp16
  // memory, float butterflies, fp16 rounding after each stage). Grid (128, 1, 1), threadgroup (128, 1, 1). RZ: grid
  // (128, R, 1), threadgroup y = row (x / output rows of 2048).
  if (RZ) {
    x += size_t(threadgroup_position_in_grid.y) * 2048;
    xh += size_t(threadgroup_position_in_grid.y) * 2048;
  }
  constexpr short N = 2048, max_radix = 16, read_width = 4;
  constexpr short num_threads = N / max_radix;
  constexpr short logN = 11, logR = 4;
  constexpr short num_steps = logN / logR;
  constexpr short logFinal = logN % logR;
  constexpr short final_radix = 1 << logFinal;
  short i = thread_position_in_grid.x;
  threadgroup half buf[N];
  for (short j = 0; j < max_radix / read_width; j++) {
    short index = j * read_width * num_threads + i * read_width;
    for (short r = 0; r < read_width; r++) buf[index + r] = x[index + r] * sgn[index + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float xr[max_radix];
  short h = 1;
  for (short s = 0; s < num_steps; s++) {
    short k = i & (h - 1);
    short j = ((i - k) << logR) + k;
    for (short r = 0; r < max_radix; r++) xr[r] = buf[j + h * r];
    q4_radix<max_radix>(xr);
    for (short r = 0; r < max_radix; r++) buf[j + h * r] = half(xr[r]);
    h <<= logR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int t = 0; t < max_radix / final_radix; t++) {
    short index = i + t * num_threads;
    short k = index & (h - 1);
    short j = ((index - k) << logFinal) + k;
    for (short r = 0; r < final_radix; r++) xr[r] = buf[j + h * r];
    q4_radix<final_radix>(xr);
    for (short r = 0; r < final_radix; r++) buf[j + h * r] = half(xr[r]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short j = 0; j < max_radix / read_width; j++) {
    short index = j * read_width * num_threads + i * read_width;
    for (short r = 0; r < read_width; r++) xh[index + r] = half(buf[index + r] * 1.0f);
  }
// ===== kIdxGroupKey
  // Indexer group key of group g = prm[2] (reference Model::indexer, computed when its 4th token is appended; every group is
  // independent of the others, so the values equal the reference batch computation): mean of the 4 fp16 keys in float32
  // (MLX column sum from 0, * 0.25), fp16, rms(k_layernorm) as kRms, then rope_at (MLX ops, float32: inv = 1 /
  // pow(theta, 2i / RD), f = pos * inv, precise cos / sin, x1 cos - x2 sin, x2 cos + x1 sin) at pos = 4 g, fp16 ->
  // kg[g]. th[0] = theta as float. Grid (32, 1, 1), threadgroup (32, 1, 1) (ID = 128: 4 values per lane).
  constexpr int NR = 4;
  threadgroup half normed[ID];
  uint lid = thread_position_in_threadgroup.x;
  const int g = prm[2];
  // no group completed by this token (merged decode passes dispatch it for every row): nothing to do
  if (g < 0) return;
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    uint d = lid * NR + i;
    float t = 0;
    for (int r = 0; r < 4; r++) t = float(ik[(size_t(g * 4 + r) & 8191) * ID + d]) + t;  // ring (kv::IK_RING)
    float m = t * 0.25f;
    thread_x[i] = float(half(m));
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / ID + 1e-6f);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * inv;
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(kw[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < ID; d += 32) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float e = float(2 * dd) / float(RD);
      float pw = metal::precise::pow(th[0], e);
      float invf = 1.0f / pw;
      float f = float(g * 4) * invf;
      float cs = metal::precise::cos(f), sn = metal::precise::sin(f);
      float x1 = float(normed[dd]), x2 = float(normed[dd + HALF]);
      float r;
      if (d < HALF) {
        float p1 = x1 * cs;
        float p2 = x2 * sn;
        r = p1 - p2;
      } else {
        float p1 = x2 * cs;
        float p2 = x1 * sn;
        r = p1 + p2;
      }
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    kg[size_t(kv_grp<LP>(pt, g)) * ID + d] = o;
  }
// ===== kIdxQ
  // Indexer query (reference Model::indexer): IH heads of ID = 128 from qk[0 : IH ID], rms(q_layernorm) as kRms, then MLX
  // rope (rope_single, as kAttnPrep) at pos = prm[0] -> iq (fp16). Grid (IH * 32, 1, 1), threadgroup (32, 1, 1).
  constexpr int NR = 4;
  threadgroup half normed[ID];
  uint lid = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.x;
  const int pos = prm[0];
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    thread_x[i] = qk[h * ID + lid * NR + i];
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / ID + 1e-6f);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * inv;
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(qw[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < ID; d += 32) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float fd = static_cast<float>(dd) / static_cast<float>(HALF);
      float inv_freq = metal::precise::exp2(-fd * rb[0]);
      float theta = (1.0f * static_cast<float>(pos)) * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(normed[dd]);
      float x2 = static_cast<float>(normed[dd + HALF]);
      float r = d < HALF ? x1 * costheta - x2 * sintheta : x1 * sintheta + x2 * costheta;
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    iq[h * ID + d] = o;
  }
// ===== kIdxScore
  // Indexer scores of the ng = prm[3] complete groups: sc[g] = sum_h relu(f32(iq[h]) . f32(kg[g])) / sqrt(ID)
  // (float32; the head sum from 0 in head order as MLX's column sum; the dot products are simd sums, not MLX's matmul
  // order: scores can differ from the reference in the last bits, which only matters for near-ties at the top-k boundary).
  // isq[0] = sqrt(float(ID)). Grid (32 * ceil(ng / 8) * 8, 1, 1) i.e. one simdgroup per group, threadgroup (256, 1, 1).
  uint lane = thread_index_in_simdgroup;
  uint g = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
  const int ng = prm[3];
  if (int(g) >= ng) return;
  float tot = 0;
  const device half* kgr = kg + size_t(kv_grp<LP>(pt, int(g))) * ID;
  for (int h = 0; h < IH; h++) {
    float d = 0;
    for (int j = 0; j < 4; j++) {
      uint c = lane * 4 + j;
      d += float(iq[h * ID + c]) * float(kgr[c]);
    }
    d = simd_sum(d);
    float rl = metal::max(d, 0.0f);
    tot = rl + tot;
  }
  if (lane == 0) sc[g] = tot / isq[0];
// ===== kIdxTopk
  // Top KG groups of the ng = prm[3] scores, ordered as MLX's argpartition (a stable ascending merge sort of -score):
  // descending score, ties by lower index. Radix select of the KG-th largest key (4 passes of 8 bits over the
  // orderable float keys), the ties at the threshold taken in index order, bitonic sort of the KG winners. Writes the
  // selected tokens toks[i * 4 + r] = 4 g_i + r, then the tail tokens 4 ng .. T - 1 (T = prm[4]), as physical rows of
  // the paged KV (page table pt, template LP; LP = 0: the positions themselves).
  // Grid (1024, 1, 1), threadgroup (1024, 1, 1). KG <= 1024, a power of two, <= ng.
  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint sh_cnt[1];
  threadgroup uint sh_prefix[1], sh_need[1];
  threadgroup uint chunk_eq[1024];
  threadgroup ulong sel[KG];
  uint tid = thread_position_in_threadgroup.x;
  const int ng = prm[3];
  const int T = prm[4];
  auto keyf = [&](int i) -> uint {
    uint b = as_type<uint>(sc[i]);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  };
  uint prefix = 0, pmask = 0;
  uint need = KG;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < ng; i += 1024) {
      uint k = keyf(i);
      if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFF], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint acc = 0;
      int bsel = 0;
      for (int bkt = 255; bkt >= 0; bkt--) {
        uint hb = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
        if (acc + hb >= need) { bsel = bkt; break; }
        acc += hb;
      }
      sh_prefix[0] = prefix | (uint(bsel) << shift);
      sh_need[0] = need - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix[0];
    need = sh_need[0];
    pmask |= 0xFFu << shift;
  }
  // prefix = threshold key; need = how many of the keys equal to it are taken (lowest indices first)
  const int per = (ng + 1023) / 1024;
  int i0 = tid * per, i1 = min(ng, i0 + per);
  uint neq = 0;
  for (int i = i0; i < i1; i++) neq += keyf(i) == prefix ? 1u : 0u;
  chunk_eq[tid] = neq;
  if (tid == 0) atomic_store_explicit(&sh_cnt[0], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0;
  for (uint t = 0; t < tid; t++) before += chunk_eq[t];
  for (int i = i0; i < i1; i++) {
    uint k = keyf(i);
    bool take = k > prefix;
    if (k == prefix) { take = before < need; before++; }
    if (take) {
      uint slot = atomic_fetch_add_explicit(&sh_cnt[0], 1u, memory_order_relaxed);
      sel[slot] = (ulong(k) << 32) | ulong(0xFFFFFFFFu - uint(i));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= KG; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      if (tid < KG / 2) {
        uint i = 2 * j * (tid / j) + (tid % j);
        uint p = i + j;
        ulong a = sel[i], c = sel[p];
        bool desc = (i & k) == 0;
        if (desc ? (a < c) : (a > c)) { sel[i] = c; sel[p] = a; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < KG) {
    uint gi = 0xFFFFFFFFu - uint(sel[tid] & 0xFFFFFFFFul);
    // physical rows of the paged KV (kernels/engine_header.metal kv_grp / kv_row): kSdpa reads them directly
    const int pg = kv_grp<LP>(pt, int(gi));
    for (int r = 0; r < 4; r++) toks[tid * 4 + r] = pg * 4 + r;
  }
  if (tid < uint(T - ng * 4)) toks[KG * 4 + tid] = kv_row<LP>(pt, ng * 4 + tid);
