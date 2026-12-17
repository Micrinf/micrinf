// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Full attention and the indexer of one decode token or verify pass: keys, join, indexer, norm + RoPE prep, tree
// forms, paged-KV helpers, and the helpers of the long-context kernels (attention_header).
//
// SSD-tiered KV (engine/longseq.rs, engine/tiered.rs): kernels of the paged decode path.
//
// Tree verify pass (engine/tree.rs): the rows of a verify pass form a tree (row 0 the root, parent < row), each row a
// decode step of its token on its own path. These kernels are the decode / verify kernels with the path-dependent
// addresses taken from the row's parameters (int row prm, 64 ints, engine/tree.rs `TP_*`); every value they compute
// is computed with the same operations in the same order as the kernel they are a variant of, so each row's results
// are bit-identical to plain decoding along its path.
//   prm[0] logical position pos0 + depth   prm[1] keys attended (n_attn)   prm[2] group completed by the row or -1
//   prm[3] complete groups ng               prm[4] T = prm[0] + 1             prm[5] K/V write row pos0 + r
//   prm[6] indexer key ring row pos0 + r    prm[7] row r                      prm[8] pos0
//   prm[9] gc = pos0 / 4 (first group not complete before the tree)          prm[10] parent (-1: root)
//   prm[11] depth                           prm[12..15) conv window (row of qkvz >= 0, or -1 - committed conv row)
//   prm[16..20) tree group slot (row) of group gc + j on the row's path (-1: not complete)
//   prm[20..24) indexer key ring rows of the 4 members of the group the row completes
//   prm[24..40) the row's path: row of its ancestor at depth d (prm[24 + depth] = r)
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: rms_norm.metal (rms_single_row), rope.metal (attention_prep, attention_indexer_group_key, attention_indexer_query and their tree forms))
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
// ===== attention_prep
  // Full-attention layer, after q_proj / kv_proj / indexer qk_proj (reference Model::attention + indexer, one token at
  // position pos = prm[0]):
  //   threadgroups 0..NH-1:  q head h = rms(qg[h * 2 HD ...], q_norm), RoPE (first RD dims, non-traditional) -> q[h]
  //   threadgroups NH..:     k head j = rms(kv[j HD ...], k_norm), RoPE -> kc[j][pos]; v head j -> vc[j][pos];
  //                          the first of them also appends the indexer key qk[IH * ID ...] -> ik[pos]
  // RMS as hyper_rms (64 threads for HD 256), RoPE as MLX rope_single (rope.metal: inv_freq = exp2(-d / (RD/2) * log2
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
      float L = static_cast<float>(pos + prm[40]);  // + rope delta (text after images)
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
// ===== attention_keys_nax
  // One query row's attention over the KV cache for the 8 heads of KV head kvh together, so a key and its value are
  // read once; both products run on the matrix units. Keys / values: cache [NKV][CAP][D] (KQ > 0: INT8 rows,
  // engine_header.metal q4_kv8_*); N = prm[1] keys, key i at position i, or (SPARSE) at the physical row tok[i]
  // (attention_indexer_select). Threadgroup (a, kvh) adds up part a of the keys, the tiles of 32 keys a, a + SEG, ..:
  // the keys' rows as fp16 into threadgroup memory, scores and weights under the running maximum (one simdgroup), the
  // values' rows into the same memory, 32 channels a simdgroup. part[kvh][a] = maximum and sum of weights per head,
  // weighted values (8 + 8 + 8 D f32), for attention_join_gate. The sums follow the row's own keys alone: a row gets
  // the same numbers in plain decoding and in a pass with other rows. scale = sc[0].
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
// ===== attention_join_gate
  // The SEG parts of attention_keys_nax together, then the output gate of reference Model::attention: og[h, d] =
  // fp16(o) * sigmoid(gate) (fp16 ops) with gate = qg[h * 2 D + D + d]. Grid (NH * D / 4, 1, 1), threadgroup (D / 4, 1,
  // 1).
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
// ===== attention_indexer_group_key
  // Indexer group key of group g = prm[2] (reference Model::indexer, computed when its 4th token is appended; every group is
  // independent of the others, so the values equal the reference batch computation): mean of the 4 fp16 keys in float32
  // (MLX column sum from 0, * 0.25), fp16, rms(k_layernorm) as hyper_rms, then rope_at (MLX ops, float32: inv = 1 /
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
      float f = float(g * 4 + prm[40]) * invf;  // + rope delta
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
// ===== attention_indexer_query
  // Indexer query (reference Model::indexer): IH heads of ID = 128 from qk[0 : IH ID], rms(q_layernorm) as hyper_rms, then MLX
  // rope (rope_single, as attention_prep) at pos = prm[0] -> iq (fp16). Grid (IH * 32, 1, 1), threadgroup (32, 1, 1).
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
      float theta = static_cast<float>(pos + prm[40]) * inv_freq;  // + rope delta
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
// ===== attention_indexer_scores_nax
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
// ===== attention_indexer_select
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
// ===== attention_page_map
  // Logical token positions of the QSA selection -> rows of the RAM slot pool: phys[i] = ptab[tok[i] / P] * SR +
  // tok[i] % P for the n = prm[1] entries (the selection + tail of attention_indexer_select). Page-contiguous slots (SR
  // = 4 P rows: K head 0, K head 1, V head 0, V head 1): attention_keys_nax (SPARSE) reads the pool unchanged with CAP
  // = P, its K argument at the pool and its V argument at pool + 2 P rows. ptab: the layer's page table (page -> slot,
  // engine/longseq.rs); every selected page is resident when this runs (the CPU hand-off after
  // attention_indexer_select). Grid (ceil(n / 256) * 256, 1, 1), threadgroup (256, 1, 1).
  uint i = thread_position_in_grid.x;
  if (int(i) >= prm[1]) return;
  int t = tok[i];
  int slot = ptab[t / P];
  phys[i] = slot < 0 ? 0 : slot * SR + t % P;  // never out of bounds (a caller bug: a non-resident page selected)
// ===== attention_indexer_resident_mask
  // The indexer scores raw (attention_indexer_scores_nax, as on the normal path) for attention_indexer_select when some
  // pages are not resident: sc[g] = raw[g], or -inf for a group of the ng = prm[3] complete ones whose page is not in
  // RAM (ptab[4 g / P] < 0), so the top-k is taken among resident groups. The CPU reads raw after the step to find the
  // pages the exact selection wanted (engine/tiered.rs). Grid (groups, 1, 1), threadgroup (256, 1, 1).
  const int g = thread_position_in_grid.x;
  if (g >= prm[3]) return;
  sc[g] = ptab[(g * 4) / P] >= 0 ? raw[g] : -INFINITY;
// ===== attention_prep_tree
  // attention_prep (kernels/norm.metal) of a tree row: RoPE / query at the logical position prm[0], the K / V row
  // written at cache row prm[5] (logical slot pos0 + r, through the page table) and the raw indexer key at ring row
  // prm[6]. Everything else is attention_prep's code. Grid ((NH + NKV) * 64, 1, 1), threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = prm[0];
  const int wrow = prm[5];
  const int prow = kv_row<LP>(pt, wrow);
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
      for (uint d = lid; d < ID; d += TG) ik[(size_t(prm[6]) & 8191) * ID + d] = qk[IH * ID + d];  // ring (kv::IK_RING)
    }
  }
// ===== attention_indexer_group_key_tree
  // attention_indexer_group_key (kernels/attn.metal) of a tree row: the group g = prm[2] that the row completes (g < 0:
  // none), its 4 members read at ring rows prm[20..24) (committed positions, or the slots of the row's ancestors), the
  // key written to the row's tree slot kgt[prm[7]] (the commit copies the accepted path's into kg). Grid (32, 1, 1), tg
  // (32, 1, 1).
  constexpr int NR = 4;
  threadgroup half normed[ID];
  uint lid = thread_position_in_threadgroup.x;
  const int g = prm[2];
  if (g < 0) return;
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    uint d = lid * NR + i;
    float t = 0;
    for (int r = 0; r < 4; r++) t = float(ik[(size_t(prm[20 + r]) & 8191) * ID + d]) + t;  // ring (kv::IK_RING)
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
    kgt[size_t(prm[7]) * ID + d] = o;
  }
// ===== attention_header
// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: unary_ops.h (Sigmoid), steel/gemm/mma.h (simdgroup fragment layout))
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
// Helpers of the long-context kernels (src/longctx, longctx_prefill.metal). No `// =====`
// sections in this file, so build.rs emits nothing for it; src/longctx includes it with include_str!. Every name is
// prefixed lc_ so the bodies can also run under mx.fast.metal_kernel next to MLX's utils.h or the engine header.

constant constexpr float lc_finite_min = -3.40282346638528859811704183484516925e+38f;  // MLX Limits<float>::finite_min

template <typename T>
inline T lc_sigmoid(T x) {  // MLX Sigmoid (as q4_sigmoid of engine_header.metal)
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// ---------------------------------------------------------------- top-k selection over indexer scores
// Indexer scores are sums of relus, so >= 0 (+0 or -0 only for an all-zero row): the float bits without the sign bit
// order them like the floats. Ties (equal keys) are broken by the lower group index (as MLX argpartition, a stable
// sort of -score).
inline uint lc_key(float s) {
  return as_type<uint>(s) & 0x7FFFFFFFu;
}
constant constexpr int LC_HB = 12;               // first-level histogram: top 12 bits of the 31-bit key
constant constexpr int LC_HSHIFT = 31 - LC_HB;   // 19 (8 exponent + 4 mantissa bits: bins 1/16 octave wide)
constant constexpr int LC_NB = 1 << LC_HB;       // 4096 bins

// Threadgroup-wide exclusive prefix sum of one value per thread (NT threads, NT / 32 <= 32 simdgroups). scratch: 32
// uints. Returns the sum of v over threads < tid; total = sum over all threads. Ends with a barrier (scratch reusable).
template <int NT>
inline uint lc_tg_exclusive_sum(uint v, threadgroup uint* scratch, uint sg, uint lane, thread uint& total) {
  constexpr int NS = NT / 32;
  uint inc = simd_prefix_inclusive_sum(v);
  if (lane == 31) scratch[sg] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint s = lane < uint(NS) ? scratch[lane] : 0u;
    scratch[lane] = simd_prefix_inclusive_sum(s);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = scratch[NS - 1];
  uint before = sg == 0 ? 0u : scratch[sg - 1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before + inc - v;
}

// Finds the bin b of an NBINS-bin histogram (bin index increasing with the key) that holds the K-th largest key:
// count(bins > b) < K <= count(bins >= b); requires total >= K. hist(i) returns bin i's count. Thread tid covers PER
// consecutive bins from the top. res[0] = b, res[1] = count(bins > b). Every thread returns after a barrier.
template <int NT, int NBINS, typename H>
inline void lc_find_bin(H hist, uint K, threadgroup uint* scratch, threadgroup uint* res, uint tid, uint sg, uint lane) {
  constexpr int PER = NBINS >= NT ? NBINS / NT : 1;
  uint hv[PER];
  uint c = 0;
  for (int j = 0; j < PER; j++) {
    int bin = NBINS - 1 - int(tid) * PER - j;
    hv[j] = bin >= 0 ? hist(bin) : 0u;
    c += hv[j];
  }
  uint total;
  uint before = lc_tg_exclusive_sum<NT>(c, scratch, sg, lane, total);
  if (before < K && before + c >= K) {  // exactly one thread
    uint acc = before;
    for (int j = 0; j < PER; j++) {
      if (acc + hv[j] >= K) {
        res[0] = uint(NBINS - 1 - int(tid) * PER - j);
        res[1] = acc;
        break;
      }
      acc += hv[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Top-K of the n scores sc(0..n-1) (n > K), given the first-level bin bs (res of lc_find_bin over the 12-bit histogram)
// and above = count(bins > bs). Calls emit(i) once for each selected index (any thread, any order). Pass 1 scans the
// scores once: bin > bs -> emit; bin == bs -> candidate list (CAPC entries of threadgroup memory). If the candidates fit,
// each candidate's rank among them (by key desc, index asc) decides (O(m^2 / NT), m is ~1 % of n for smooth score
// distributions). Otherwise (many equal or nearly equal scores, e.g. thousands of exact zeros) two more radix levels
// (9 + 10 bits) over the scores find the exact threshold key and the equal keys are taken in index order.
// cand: CAPC ulongs (also used as a 1024-bin histogram by the fallback); scratch: 32 uints; res: 4 uints; cnt: 1 atomic.
template <int NT, int CAPC, typename S, typename E>
inline void lc_select_rest(S sc, int n, uint K, uint bs, uint above, E emit, threadgroup ulong* cand,
                           threadgroup atomic_uint* cnt, threadgroup uint* scratch, threadgroup uint* res, uint tid, uint sg,
                           uint lane) {
  if (tid == 0) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < n; i += NT) {
    uint k = lc_key(sc(i));
    uint b = k >> LC_HSHIFT;
    if (b > bs) {
      emit(i);
    } else if (b == bs) {
      uint slot = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
      if (slot < uint(CAPC)) cand[slot] = (ulong(k) << 32) | ulong(~uint(i));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint m = atomic_load_explicit(cnt, memory_order_relaxed);
  uint need = K - above;
  if (m <= uint(CAPC)) {
    for (uint c = tid; c < m; c += NT) {
      ulong v = cand[c];
      uint r = 0;
      for (uint j = 0; j < m; j++) r += cand[j] > v ? 1u : 0u;
      if (r < need) emit(int(~uint(v & 0xFFFFFFFFul)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  // fallback: refine the threshold inside bin bs with two more radix levels over the scores
  threadgroup atomic_uint* h2 = (threadgroup atomic_uint*)cand;
  uint prefix = bs << LC_HSHIFT, pmask = uint(LC_NB - 1) << LC_HSHIFT;
  for (int level = 0; level < 2; level++) {
    const int shift = level == 0 ? 10 : 0;
    const int nb = level == 0 ? 512 : 1024;
    for (int i = tid; i < nb; i += NT) atomic_store_explicit(&h2[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n; i += NT) {
      uint k = lc_key(sc(i));
      if ((k & pmask) == prefix) atomic_fetch_add_explicit(&h2[(k >> shift) & uint(nb - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto hl = [&](int b) -> uint { return b < nb ? atomic_load_explicit(&h2[b], memory_order_relaxed) : 0u; };
    lc_find_bin<NT, 1024>(hl, need, scratch, res, tid, sg, lane);
    prefix |= res[0] << shift;
    pmask |= uint(nb - 1) << shift;
    need -= res[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // prefix = the exact threshold key; take keys above it (inside bin bs) and the first `need` equal ones by index
  const int per = (n + NT - 1) / NT;
  const int i0 = int(tid) * per, i1 = min(n, i0 + per);
  uint neq = 0;
  for (int i = i0; i < i1; i++) {
    uint k = lc_key(sc(i));
    if ((k >> LC_HSHIFT) == bs) {
      if (k > prefix) emit(i);
      neq += k == prefix ? 1u : 0u;
    }
  }
  uint total;
  uint before = lc_tg_exclusive_sum<NT>(neq, scratch, sg, lane, total);
  for (int i = i0; i < i1 && before < need; i++) {
    if (lc_key(sc(i)) == prefix) {
      emit(i);
      before++;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// MLX simdgroup 8x8 fragment layout (steel mma.h get_coord): lane holds row fm, columns fn and fn + 1. The 4 lanes of
// one row differ in lane bits 0 and 3 (shuffle_xor 1 and 8 reduce over a row).
inline short2 lc_frag_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2{fn, fm};
}
