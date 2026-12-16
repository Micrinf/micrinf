// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: hadamard.h, rope.metal: kHadamardSin, kIdxGroupKey, kIdxQ)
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
// ===== kAttnKeys
  // One query row's attention over the KV cache for the 8 heads of KV head kvh together, so a key and its value are
  // read once; both products run on the matrix units. Keys / values: cache [NKV][CAP][D] (KQ > 0: INT8 rows,
  // engine_header.metal q4_kv8_*); N = prm[1] keys, key i at position i, or (SPARSE) at the physical row tok[i]
  // (kIdxSel). Threadgroup (a, kvh) adds up part a of the keys, the tiles of 32 keys a, a + SEG, ..: the keys' rows as
  // fp16 into threadgroup memory, scores and weights under the running maximum (one simdgroup), the values' rows into
  // the same memory, 32 channels a simdgroup. part[kvh][a] = maximum and sum of weights per head, weighted values
  // (8 + 8 + 8 D f32), for kAttnJoin. The sums follow the row's own keys alone: a row gets the same numbers in plain
  // decoding and in a pass with other rows. scale = sc[0].
  // Grid (SEG * 256, NKV, 1), threadgroup (256, 1, 1).
  using E2 = metal::dextents<int32_t, 2>;
  using S2 = metal::array<int32_t, 2>;
  using TH = metal::tensor<device half, E2, metal::tensor_inline>;
  using TT = metal::tensor<threadgroup half, E2, metal::tensor_inline>;
  static_assert(D == 256 && NH / NKV == 8, "8 rows, 8 simdgroups x 32 channels");
  const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup, tid = sg * 32 + l;
  const int a = threadgroup_position_in_grid.x, kvh = threadgroup_position_in_grid.y, N = prm[1];
  // elements 0 .. 3 and 8 .. 11 of an 8 x 32 result: row r, columns c .. c + 3 and 16 + c .. (the others: rows 8 .. 15)
  const int r = ((l >> 1) & 3) | ((l >> 4) << 2), c = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  threadgroup half T[32 * D];
  threadgroup half P[8 * 32];
  threadgroup float fac[8];
  constexpr auto ds = mpp::tensor_ops::matmul2d_descriptor(
      8, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dv = mpp::tensor_ops::matmul2d_descriptor(
      8, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<ds, metal::execution_simdgroup> os;
  mpp::tensor_ops::matmul2d<dv, metal::execution_simdgroup> ov;
  TH q_((device half*)q + kvh * 8 * D, E2(D, 8), S2{1, D});
  TT t_(T, E2(D, 32), S2{1, D}), p_(P, E2(32, 8), S2{1, 32});
  auto ps = p_.template slice<32, 8>(0, 0);
  auto vs = t_.template slice<32, 32>(int(sg) * 32, 0);
  auto o = ov.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
  for (ushort i = 0; i < 16; i++) o[i] = 0.0f;
  auto stage = [&](const device half* cache, int k0, int n) {
    const int key = min(int(tid >> 3), n - 1) + k0, d = (tid & 7) * 32;
    const size_t row = size_t(kvh) * CAP + (SPARSE ? tok[key] : kv_row<LP>(pt, key));
    _Pragma("clang loop unroll(full)")
    for (int w = 0; w < 4; w++) {
      threadgroup half4* z = (threadgroup half4*)(T + (tid >> 3) * D + d + w * 8);
      if constexpr (KQ != 0) {
        half v[8];
        q4_kv8_get8<D, KQ>((const device char*)cache + row * q4_kv_row<D, KQ>(), d + w * 8, v);
        z[0] = half4(v[0], v[1], v[2], v[3]);
        z[1] = half4(v[4], v[5], v[6], v[7]);
      } else {
        const device half4* v = (const device half4*)(cache + row * D + d + w * 8);
        z[0] = v[0];
        z[1] = v[1];
      }
    }
  };
  const float scale2 = sc[0] * 1.44269504089f;
  float top = -3e38f, sum = 0;
  for (int k0 = a * 32; k0 < N; k0 += SEG * 32) {
    const int n = min(32, N - k0);
    stage(kc, k0, n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      using QS = decltype(q_.template slice<64, 8>(0, 0));
      using KS = decltype(t_.template slice<64, 32>(0, 0));
      auto s = os.template get_destination_cooperative_tensor<QS, KS, float>();
      for (ushort i = 0; i < 16; i++) s[i] = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int g = 0; g < 4; g++) {
        auto x = q_.template slice<64, 8>(g * 64, 0);
        auto y = t_.template slice<64, 32>(g * 64, 0);
        os.run(x, y, s);
      }
      const int4 at = c + int4(0, 1, 2, 3);
      const float4 s0 = select(float4(-3e38f), float4(s[0], s[1], s[2], s[3]) * scale2, at < n);
      const float4 s1 = select(float4(-3e38f), float4(s[8], s[9], s[10], s[11]) * scale2, at + 16 < n);
      const float4 m4 = max(s0, s1);
      float m = max(max(m4.x, m4.y), max(m4.z, m4.w));
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      const float w = max(top, m), f = fast::exp2(top - w);
      top = w;
      if ((l & 9) == 0) fac[r] = f;
      const float4 e0 = fast::exp2(s0 - w), e1 = fast::exp2(s1 - w);
      sum = sum * f + dot(e0, float4(1)) + dot(e1, float4(1));
      *(threadgroup half4*)(P + r * 32 + c) = half4(e0);
      *(threadgroup half4*)(P + r * 32 + 16 + c) = half4(e1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage(vc, k0, n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float f = fac[r];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 16; i++) o[i] = i & 4 ? 0.0f : o[i] * f;
    ov.run(ps, vs, o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  device float* out = part + size_t(kvh * SEG + a) * (16 + 8 * D);
  if (sg == 0) {
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(8));
    if ((l & 9) == 0) { out[r] = top * 0.69314718056f; out[8 + r] = sum; }
  }
  device float* y = out + 16 + r * D + sg * 32 + c;
  *(device float4*)y = float4(o[0], o[1], o[2], o[3]);
  *(device float4*)(y + 16) = float4(o[8], o[9], o[10], o[11]);
// ===== kAttnJoin
  // The SEG parts of kAttnKeys together, then the output gate of reference Model::attention: og[h, d] = fp16(o) *
  // sigmoid(gate) (fp16 ops) with gate = qg[h * 2 D + D + d]. Grid (NH * D / 4, 1, 1), threadgroup (D / 4, 1, 1).
  const int h = threadgroup_position_in_grid.x, c = thread_position_in_threadgroup.x;
  const device float* p = part + size_t(h / 8 * SEG) * (16 + 8 * D);
  constexpr size_t ST = 16 + 8 * D;
  float m = p[h & 7];
  for (int a = 1; a < SEG; a++) m = max(m, p[a * ST + (h & 7)]);
  float w = 0;
  float4 o = 0;
  for (int a = 0; a < SEG; a++) {
    const device float* x = p + a * ST;
    const float f = fast::exp(x[h & 7] - m);
    w += x[8 + (h & 7)] * f;
    o += ((const device float4*)(x + 16 + (h & 7) * D))[c] * f;
  }
  const half4 g = ((const device half4*)(qg + h * 2 * D + D))[c];
  const half4 y = half4(o / w);
  device half4* z = (device half4*)(og + h * D) + c;
  for (int j = 0; j < 4; j++) (*z)[j] = y[j] * q4_sigmoid(g[j]);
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
// ===== kIdxScores
  // Indexer scores of the query rows of a pass, up to 8, on the matrix units: sc[r][g] = sum_h relu(iq[r][h] . kg[g]) /
  // sqrt(ID) for the groups g < ng = prm[r][3] (f32, the head sum ((h0 + h1) + h2) + h3). One tile of 32 query rows
  // (8 rows x 4 heads) x 32 groups a simdgroup, whatever the number of rows, so a row's scores do not depend on the
  // others; the keys are read once for all of them. R = nr[0] rows; iq has 8. Rows with ng <= KG need no scores.
  // TREE (rows of a tree pass): the groups from gc = prm[0][9] on are those completed on the row's path,
  // kgt[prm[r][16 + g - gc]]: the tiles that hold them are computed for each row with its own keys.
  // prm rows PS ints apart, score rows SS floats. Grid (32 * (groups / 32), 1, 1), threadgroup (32, 1, 1).
  using E2 = metal::dextents<int32_t, 2>;
  using S2 = metal::array<int32_t, 2>;
  using TH = metal::tensor<device half, E2, metal::tensor_inline>;
  using TT = metal::tensor<threadgroup half, E2, metal::tensor_inline>;
  static_assert(ID == 128, "32 values of 4 a key");
  const int l = thread_index_in_simdgroup, n0 = threadgroup_position_in_grid.x * 32, R = nr[0];
  int most = 0;
  for (int r = 0; r < R; r++) most = max(most, prm[r * PS + 3]);
  if (most <= KG || n0 >= most) return;
  const int gc = TREE ? prm[9] : most, own = n0 + 32 > gc ? R : 1;
  threadgroup half K[32 * ID];
  constexpr auto ds = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<ds, metal::execution_simdgroup> op;
  TH q_((device half*)iq, E2(ID, 32), S2{1, ID});
  TT k_(K, E2(ID, 32), S2{1, ID});
  using QS = decltype(q_.template slice<64, 32>(0, 0));
  using KS = decltype(k_.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<QS, KS, float>();
  // element i of the result: row 16 (i >> 4) + 8 ((i >> 2) & 1) + fr, column 16 ((i >> 3) & 1) + fc + (i & 3); the 4 heads
  // of a query row are the lanes that differ in bits 1 and 2
  const int fr = ((l >> 1) & 3) | ((l >> 4) << 2), fc = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  for (int o = 0; o < own; o++) {
    const int g = n0 + l, ng = TREE ? prm[o * PS + 3] : most;
    const device half* key = kg;
    if (g < min(gc, most)) key = kg + size_t(kv_grp<LP>(pt, g)) * ID;
    else if (TREE && g < ng) key = kgt + size_t(prm[o * PS + 16 + g - gc]) * ID;
    const bool live = g < min(gc, most) || (TREE && g < ng);
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < ID / 4; i++)
      ((threadgroup half4*)(K + l * ID))[i] = live ? ((const device half4*)key)[i] : half4(0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < 32; i++) c[i] = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int x = 0; x < ID; x += 64) {
      auto a = q_.template slice<64, 32>(x, 0);
      auto b = k_.template slice<64, 32>(x, 0);
      op.run(a, b, c);
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 32; i += 4) {
      float4 v = max(float4(c[i], c[i + 1], c[i + 2], c[i + 3]), 0.0f);
      const float4 v1 = simd_shuffle_xor(v, ushort(2)), v2 = simd_shuffle_xor(v, ushort(4));
      const float4 v3 = simd_shuffle_xor(v, ushort(6));
      v = ((v + v1) + v2) + v3;
      const int r = 4 * (i >> 4) + 2 * ((i >> 2) & 1) + (fr >> 2);
      if ((l & 6) == 0 && (own > 1 ? r == o : r < R))
        *(device float4*)(sc + size_t(r) * SS + n0 + 16 * ((i >> 3) & 1) + fc) = v / isq[0];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
// ===== kIdxSel
  // The keys of a query row as physical cache rows toks[0 .. T) (T = prm[4]): the 4 tokens of each of the top KG groups
  // of the ng = prm[3] scores (ties: the lower group), the groups in ascending order, then the tail 4 ng .. T - 1.
  // TREE (a row of a tree pass): position q < pos0 = prm[8] has its own row, q >= pos0 the slot pos0 + prm[24 + q - pos0]
  // of the row's ancestor at that depth (groups from prm[9] on may hold such positions); a row without a selection
  // (ng <= KG) gets all its positions. Scores are >= 0, or -inf (a group that may not be taken, engine/tiered.rs).
  // Grid (1024, 1, 1), threadgroup (1024, 1, 1). KG <= 1024.
  constexpr int NT = 1024, CAPC = 1024;
  threadgroup atomic_uint hist[LC_NB];
  threadgroup ulong cand[CAPC];
  threadgroup int sel[KG];
  threadgroup atomic_uint cnt[1], taken[1];
  threadgroup uint scratch[32], res[4];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int ng = prm[3], T = prm[4];
  auto row = [&](int p) -> int {
    if (TREE && p >= prm[8]) p = prm[8] + prm[24 + p - prm[8]];
    return kv_row<LP>(pt, p);
  };
  if (TREE && ng <= KG) {
    for (int p = tid; p < T; p += NT) toks[p] = row(p);
    return;
  }
  // (the keys of lc_key plus 1: 0 for -inf)
  auto score = [&](int i) -> float {
    const float x = sc[i];
    return as_type<float>(as_type<uint>(x) >> 31 ? 0u : as_type<uint>(x) + 1u);
  };
  for (int i = tid; i < LC_NB; i += NT) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  if (tid == 0) atomic_store_explicit(&taken[0], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < ng; i += NT)
    atomic_fetch_add_explicit(&hist[lc_key(score(i)) >> LC_HSHIFT], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto bin = [&](int b) -> uint { return atomic_load_explicit(&hist[b], memory_order_relaxed); };
  lc_find_bin<NT, LC_NB>(bin, uint(KG), scratch, res, tid, sg, lane);
  const uint bs = res[0], above = res[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto emit = [&](int g) { sel[atomic_fetch_add_explicit(&taken[0], 1u, memory_order_relaxed)] = g; };
  lc_select_rest<NT, CAPC>(score, ng, uint(KG), bs, above, emit, cand, cnt, scratch, res, tid, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < KG) {
    const int g = sel[tid];
    int at = 0;
    for (int i = 0; i < KG; i++) at += sel[i] < g;
    for (int r = 0; r < 4; r++) toks[at * 4 + r] = row(g * 4 + r);
  }
  if (int(tid) < T - ng * 4) toks[KG * 4 + tid] = row(ng * 4 + tid);
