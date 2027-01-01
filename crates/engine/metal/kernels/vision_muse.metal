// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Muse Glimmer's image tower (50 blocks of width 1536, 16 heads of 96) besides its fp16 products (dense_matmul_prefill_nax):
// position embedding + LayerNorm, LayerNorm, 2-D rotary, windowed or full attention, residual add, GELU, the final
// LayerNorm with the 2 x 2 merge, RMSNorm of the rows. The rows are in window order (the host sorts the patches).
//
// Layout of one image (N patches in window order, NP = N rounded up to 64):
//   h     float [NP][1536]   residual stream (float: it reaches 2e5 in the last block)
//   x     half  [NP][1536]   LayerNorm output (rows >= N zero)
//   qkv   half  [NP][4608]   product output: q | k | v, each 16 heads x 96
//   q,k,v half  [16][NP][96] head-major, rotary applied to q and k, rows >= N zero (and 128 rows more after the last head)
//   attn  half  [NP][1536]
//   lo,hi int   [NP]         the keys a row attends to are the rows lo <= key < hi (its window, or all rows)
// `prm` holds the image's sizes as int32 (the kernel says which).

// ===== vision_muse_decode
  // One row of a trellis-coded matrix (muse/codes.rs) to fp16 weights: W[row, :] = (blockwise H_BLK (CB[state] * scale[row])) * signs,
  // the Hadamard transform unnormalized (the scale holds 1 / sqrt(BLK)). A segment is 128 weights of NB bits (NB / 32 words), the
  // state of weight t is the 16 bits from bit t * NB / 128 of the (cyclic) segment, the codebook 3INST: ((s MUL + ADD) & MASK) ^ XOR read
  // as two fp16, added in fp16 (C5 for NB = 512, C8 for NB = 1024). words [row][segment][NB / 32]; prm = [segments per row].
  // NB = 48 is N3F2 4.0 instead (the key of muse_trellis.metal's TCQ formats, 32 + 16 words): weight t is coordinate t % 4 of
  // state t / 4, the 18 bits of the 8 trellis words' cyclic stream from bit 8 (t / 4) + 6; its code is the sum of three nibbles
  // of h0 = s M0 + A0 and rotl(s M1 + A1, 16), minus 22, plus (2 r - 3) 2 with r its two bits of the free plane (word 8 + t / 16,
  // bit 8 (t % 4) + 2 (t / 4 % 4)); the value is the code times the scale.
  // One threadgroup of 128 threads per (block of BLK columns, row); grid (128 * columns / BLK, rows, 1) tg (128, 1, 1)
  constexpr uint NW = NB < 64 ? NB - 32 : NB / 32;
  constexpr uint MUL = NB == 1024 ? 293839371u : 936265119u;
  constexpr uint ADD = NB == 1024 ? 3955853116u : 888060807u;
  constexpr uint MASK = NB == 1024 ? 0x9FFF9FFFu : 0x8FFF9FFFu;
  constexpr uint XOR = NB == 1024 ? 0x2085234Eu : 0x30E52248u;
  const uint blk = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y, t = thread_index_in_threadgroup;
  const uint segs = uint(prm[0]);
  threadgroup float v[BLK];
  const float sc = scale[row];
  const uint p = t * NB / 128, wi = p >> 5, sh = p & 31;
  for (uint g = 0; g < BLK / 128; g++) {
    device const uint* w = words + (size_t(row) * segs + blk * (BLK / 128) + g) * NW;
    if constexpr (NB == 48) {
      const uint q = t / 4, j = t % 4, at = 8 * q + 6, qi = at >> 5, qs = at & 31;
      const uint s = (qs == 0 ? w[qi] : (w[qi] >> qs) | (w[(qi + 1) & 7] << (32 - qs))) & 0x3FFFFu;
      const uint h0 = s * 2654435761u + 0x7F4A7C15u, h1 = rotate(s * 2246822519u + 0x165667B1u, 16u);
      const int code = int((h0 >> (8 * j)) & 15u) + int((h0 >> (8 * j + 4)) & 15u) + int((h1 >> (8 * j)) & 15u) - 22;
      const int r = int((w[8 + q / 4] >> (8 * j + 2 * (q % 4))) & 3u);
      v[g * 128 + t] = float(code + (2 * r - 3) * 2) * sc;
    } else {
      const uint lo = w[wi] >> sh;
      const uint st = (sh <= 16 ? lo : (lo | (w[wi + 1 < NW ? wi + 1 : 0] << (32 - sh)))) & 0xFFFFu;
      const half2 h = as_type<half2>(((st * MUL + ADD) & MASK) ^ XOR);
      v[g * 128 + t] = float(half(h.x + h.y)) * sc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint len = 1; len < BLK; len <<= 1) {
    for (uint b = t; b < BLK / 2; b += 128) {
      const uint i = (b / len) * 2 * len + b % len;
      const float a = v[i], c = v[i + len];
      v[i] = a + c;
      v[i + len] = a - c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = t; i < BLK; i += 128) w16[size_t(row) * (segs * 128) + blk * BLK + i] = half(v[i] * float(signs[blk * BLK + i]));

// ===== vision_muse_embed
  // h = LayerNorm(patch product + the position table rows of the patch's four taps x their weights) (eps 1e-5, biased
  // variance); rows >= prm[0] are zero. One threadgroup of 128 threads per row. prm = [N]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[8];
  float v[12];
  if (r < prm[0]) {
    float s = 0.0f;
    for (int i = 0; i < 12; i++) {
      const int c = t + 128 * i;
      float e = float(y[r * 1536 + c]);
      for (int tap = 0; tap < 4; tap++) e += wgt[r * 4 + tap] * float(pos[size_t(idx[r * 4 + tap]) * 1536 + c]);
      v[i] = e;
      s += e;
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1536.0f);
    float q = 0.0f;
    for (int i = 0; i < 12; i++) {
      v[i] -= mean;
      q += v[i] * v[i];
    }
    q = simd_sum(q);
    if (thread_index_in_simdgroup == 0) red[4 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[4] + red[5] + red[6] + red[7]) * (1.0f / 1536.0f) + 1e-5f);
    for (int i = 0; i < 12; i++) {
      const int c = t + 128 * i;
      h[r * 1536 + c] = v[i] * inv * float(g[c]) + float(b[c]);
    }
  } else {
    for (int i = 0; i < 12; i++) h[r * 1536 + t + 128 * i] = 0.0f;
  }

// ===== vision_muse_layernorm
  // x = LayerNorm(h) * g + b over 1536 values (eps 1e-5, biased variance) as half; rows >= prm[0] are zero.
  // One threadgroup of 128 threads per row. prm = [N]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[8];
  float v[12];
  if (r < prm[0]) {
    float s = 0.0f;
    for (int i = 0; i < 12; i++) {
      v[i] = h[r * 1536 + t + 128 * i];
      s += v[i];
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1536.0f);
    float q = 0.0f;
    for (int i = 0; i < 12; i++) {
      v[i] -= mean;
      q += v[i] * v[i];
    }
    q = simd_sum(q);
    if (thread_index_in_simdgroup == 0) red[4 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[4] + red[5] + red[6] + red[7]) * (1.0f / 1536.0f) + 1e-5f);
    for (int i = 0; i < 12; i++) {
      const int c = t + 128 * i;
      x[r * 1536 + c] = half(v[i] * inv * float(g[c]) + float(b[c]));
    }
  } else {
    for (int i = 0; i < 12; i++) x[r * 1536 + t + 128 * i] = half(0.0f);
  }

// ===== vision_muse_qkv_rope
  // Bias, split into heads and the 2-D rotary on q and k of qkv [NP][4608]; v is split only. The rotary turns the pairs
  // (d, d + 48) of a head by the angle of the patch's cs row (48 cosines, then 48 sines, float). Rows >= prm[0] come out
  // zero. prm = [N, NP]; grid (48 * 16, NP, 1) tg (192, 1, 1)
  const int i = int(thread_position_in_grid.x) % 48, head = int(thread_position_in_grid.x) / 48;
  const int r = int(thread_position_in_grid.y), np = prm[1];
  const int o = (head * np + r) * 96;
  if (r >= prm[0]) {
    for (int part = 0; part < 96; part += 48) {
      q[o + i + part] = half(0.0f);
      k[o + i + part] = half(0.0f);
      v[o + i + part] = half(0.0f);
    }
  } else {
    const float c = cs[r * 96 + i], s = cs[r * 96 + 48 + i];
    const int col = head * 96 + i;
    const device half* row = qkv + size_t(r) * 4608;
    const float q1 = float(row[col]) + float(bias[col]), q2 = float(row[col + 48]) + float(bias[col + 48]);
    const float k1 = float(row[1536 + col]) + float(bias[1536 + col]);
    const float k2 = float(row[1536 + col + 48]) + float(bias[1536 + col + 48]);
    q[o + i] = half(q1 * c - q2 * s);
    q[o + i + 48] = half(q2 * c + q1 * s);
    k[o + i] = half(k1 * c - k2 * s);
    k[o + i + 48] = half(k2 * c + k1 * s);
    v[o + i] = half(float(row[3072 + col]) + float(bias[3072 + col]));
    v[o + i + 48] = half(float(row[3072 + col + 48]) + float(bias[3072 + col + 48]));
  }

// ===== vision_muse_attention_window_nax
  // Softmax attention with a key range per query row (a window of the image or all of it), head dim 96 (scale
  // 1/sqrt(96)), on the matrix units; the scores are never stored beyond a step. A threadgroup takes 64 queries of one head;
  // per step of 96 keys its 6 simdgroups compute 32 queries x 32 keys of scores each, take the running maximum, write the
  // weights to threadgroup memory, then accumulate 32 of the 96 channels of 32 queries each. The steps run from the first key
  // of the tile's first row to the last key of its last row; a score outside its own row's range [lo, hi) is masked.
  // q, k, v [16][NP][96] (see the head of this file), the output attn [NP][1536] (head h in columns 96 h ..), rows >= prm[0]
  // zero. prm = [N, NP]; grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)
  using E2 = metal::dextents<int32_t, 2>;
  using S2 = metal::array<int32_t, 2>;
  using TH = metal::tensor<device half, E2, metal::tensor_inline>;
  using TT = metal::tensor<threadgroup half, E2, metal::tensor_inline>;
  const int n = prm[0], np = prm[1], head = int(threadgroup_position_in_grid.y);
  const int t0 = int(threadgroup_position_in_grid.x) * 64;
  const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
  const int rb = sg & 1, kb = sg >> 1;
  const int fr = ((l >> 1) & 3) | ((l >> 4) << 2), fc = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  threadgroup half P[64 * 96];
  threadgroup float part[64 * 3];
  threadgroup float fac[64];
  constexpr auto ds = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dv = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<ds, metal::execution_simdgroup> os;
  mpp::tensor_ops::matmul2d<dv, metal::execution_simdgroup> ov;
  const size_t base = size_t(head) * np * 96;
  TH q_((device half*)q + base + size_t(t0) * 96, E2(96, 64), S2{1, 96});
  TT p_(P, E2(96, 64), S2{1, 96});
  TH v0((device half*)v + base, E2(96, 32), S2{1, 96});
  using PS = decltype(p_.template slice<32, 32>(0, 0));
  using VS = decltype(v0.template slice<32, 32>(0, 0));
  auto o = ov.template get_destination_cooperative_tensor<PS, VS, float>();
  for (ushort i = 0; i < 32; i++) o[i] = 0.0f;
  const float scale2 = 0.10206207261596577f * 1.44269504089f;  // 1 / sqrt(96) in the base of exp2
  // the key range of each of this thread's four score rows (row rb * 32 + 8 r + fr of the tile)
  int rlo[4], rhi[4];
  for (int r = 0; r < 4; r++) {
    rlo[r] = lo[t0 + rb * 32 + 8 * r + fr];
    rhi[r] = hi[t0 + rb * 32 + 8 * r + fr];
  }
  const int kfirst = lo[t0];
  const int klast = t0 < n ? hi[min(t0 + 63, n - 1)] : kfirst;
  float top[4], sum[4];
  for (int r = 0; r < 4; r++) {
    top[r] = -3e38f;
    sum[r] = 0.0f;
  }
  for (int k0 = kfirst; k0 < klast; k0 += 96) {
    const int krows = min(96, np - k0);
    TH k_((device half*)k + base + size_t(k0) * 96, E2(96, krows), S2{1, 96});
    using QS = decltype(q_.template slice<32, 32>(0, 0));
    using KS = decltype(k_.template slice<32, 32>(0, 0));
    auto s = os.template get_destination_cooperative_tensor<QS, KS, float>();
    for (ushort i = 0; i < 32; i++) s[i] = 0.0f;
    STEEL_PRAGMA_UNROLL
    for (int g = 0; g < 3; g++) {
      auto x = q_.template slice<32, 32>(g * 32, rb * 32);
      auto y = k_.template slice<32, 32>(g * 32, kb * 32);
      os.run(x, y, s);
    }
    float m[4] = {-3e38f, -3e38f, -3e38f, -3e38f};
    const int c0 = k0 + kb * 32 + fc;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 32; i++) {
      const int r = 2 * (i >> 4) + ((i >> 2) & 1);
      const int c = c0 + 16 * ((i >> 3) & 1) + (i & 3);
      const float z = (c >= rlo[r] && c < rhi[r]) ? s[i] * scale2 : -3e38f;
      s[i] = z;
      m[r] = max(m[r], z);
    }
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 4; r++) {
      m[r] = max(m[r], simd_shuffle_xor(m[r], ushort(1)));
      m[r] = max(m[r], simd_shuffle_xor(m[r], ushort(8)));
      if ((l & 9) == 0) part[(rb * 32 + r * 8 + fr) * 3 + kb] = m[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[4] = {0, 0, 0, 0};
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 4; r++) {
      const threadgroup float* z = part + (rb * 32 + r * 8 + fr) * 3;
      const float nm = max(top[r], max(z[0], max(z[1], z[2])));
      const float f = fast::exp2(top[r] - nm);
      top[r] = nm;
      sum[r] *= f;
      if (kb == 0 && (l & 9) == 0) fac[rb * 32 + r * 8 + fr] = f;
    }
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 32; i += 4) {
      const int r = 2 * (i >> 4) + ((i >> 2) & 1);
      const float4 e = fast::exp2(float4(s[i], s[i + 1], s[i + 2], s[i + 3]) - top[r]);
      w[r] += e.x + e.y + e.z + e.w;
      *(threadgroup half4*)(P + (rb * 32 + r * 8 + fr) * 96 + kb * 32 + 16 * ((i >> 3) & 1) + fc) = half4(e);
    }
    for (int r = 0; r < 4; r++) sum[r] += w[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 32; i++) o[i] *= fac[rb * 32 + 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr];
    TH v_((device half*)v + base + size_t(k0) * 96, E2(96, krows), S2{1, 96});
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 3; h++) {
      auto x = p_.template slice<32, 32>(h * 32, rb * 32);
      auto y = v_.template slice<32, 32>(kb * 32, h * 32);
      ov.run(x, y, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = 0; r < 4; r++) {
    float w = sum[r];
    w += simd_shuffle_xor(w, ushort(1));
    w += simd_shuffle_xor(w, ushort(8));
    if ((l & 9) == 0) part[(rb * 32 + r * 8 + fr) * 3 + kb] = w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 32; i += 4) {
    const int r = rb * 32 + 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, ch = kb * 32 + 16 * ((i >> 3) & 1) + fc;
    const threadgroup float* z = part + r * 3;
    const float total = z[0] + z[1] + z[2];
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    device half* y = attn + size_t(t0 + r) * 1536 + head * 96 + ch;
    const bool live = t0 + r < n;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 4; j++) y[j] = live ? half(o[i + j] * inv) : half(0.0f);
  }

// ===== vision_muse_residual_add
  // h += (y + bias) * S for rows < prm[0] (y: a product's output, row stride 1536). S is 1, except where the product's
  // weights and bias were divided by S so that its fp16 output cannot overflow (the last block). prm = [N]; grid (1536, N, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) h[size_t(r) * 1536 + c] += (float(y[size_t(r) * 1536 + c]) + float(bias[c])) * float(S);

// ===== vision_muse_bias_gelu
  // x = gelu(x + bias) in place (exact erf form, the erf by the Abramowitz-Stegun 7.1.26 polynomial, error < 1.5e-7) for
  // rows < prm[0] of x [rows][C]; the rows above stay. prm = [rows]; grid (C, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) {
    const float v = float(x[size_t(r) * C + c]) + float(bias[c]);
    const float z = metal::abs(v) * 0.7071067811865476f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * metal::precise::exp(-z * z);
    x[size_t(r) * C + c] = half(0.5f * v * (1.0f + (v < 0.0f ? -e : e)));
  }

// ===== vision_muse_gelu
  // x = gelu(x) in place (as vision_muse_bias_gelu without the bias) for rows < prm[0] of x [rows][C]. prm = [rows];
  // grid (C, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) {
    const float v = float(x[size_t(r) * C + c]);
    const float z = metal::abs(v) * 0.7071067811865476f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * metal::precise::exp(-z * z);
    x[size_t(r) * C + c] = half(0.5f * v * (1.0f + (v < 0.0f ? -e : e)));
  }

// ===== vision_muse_merge_norm
  // The last LayerNorm (as vision_muse_layernorm) of row w (patch windex[w]), written to the row of the 2 x 2 merge group
  // the patch is in: xs[group][channel * 4 + position in the group] (groups in raster order, the position row-major).
  // Rows >= prm[0] write nothing. prm = [N, grid width]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[8];
  float v[12];
  if (r < prm[0]) {
    float s = 0.0f;
    for (int i = 0; i < 12; i++) {
      v[i] = h[r * 1536 + t + 128 * i];
      s += v[i];
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1536.0f);
    float q = 0.0f;
    for (int i = 0; i < 12; i++) {
      v[i] -= mean;
      q += v[i] * v[i];
    }
    q = simd_sum(q);
    if (thread_index_in_simdgroup == 0) red[4 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[4] + red[5] + red[6] + red[7]) * (1.0f / 1536.0f) + 1e-5f);
    const int p = int(windex[r]), gw = prm[1];
    const int py = p / gw, px = p % gw;
    const int group = (py / 2) * (gw / 2) + px / 2, pos = (py % 2) * 2 + (px % 2);
    for (int i = 0; i < 12; i++) {
      const int c = t + 128 * i;
      xs[size_t(group) * 6144 + c * 4 + pos] = half(v[i] * inv * float(g[c]) + float(b[c]));
    }
  }

// ===== vision_muse_rms_norm
  // y = x / sqrt(mean(x^2) + 1e-5) over 6656 values (no scale) for rows < prm[0] of x [rows][6656]; the rows above are
  // zero. One threadgroup of 128 threads per row. prm = [rows]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[4];
  if (r < prm[0]) {
    float v[52];
    float s = 0.0f;
    for (int i = 0; i < 52; i++) {
      v[i] = float(x[size_t(r) * 6656 + t + 128 * i]);
      s += v[i] * v[i];
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 6656.0f) + 1e-5f);
    for (int i = 0; i < 52; i++) y[size_t(r) * 6656 + t + 128 * i] = half(v[i] * inv);
  } else {
    for (int i = 0; i < 52; i++) y[size_t(r) * 6656 + t + 128 * i] = half(0.0f);
  }
