// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The image tower's kernels besides its fp16 products (dense_matmul_prefill_nax): embedding sum, LayerNorm with bias,
// 2-D rotary, non-causal attention at head dim 72, residual adds, GELU.
//
// Layout of one image (N patches in merge-group order, NP = N rounded up to 64):
//   h     float  [NP][1152]  residual stream (float: fp16 would overflow in the late blocks)
//   x     half   [R][1152]   LayerNorm output (rows >= N zero)
//   qkv   half   [NP][3456]  product output: q | k | v, each 16 heads x 72
//   q,k,v half   [16][NP][72] head-major, rotary applied to q and k, rows >= N zero
//   attn  half   [NP][1152]
// `prm` holds the image's sizes as int32 (the kernel says which).

// ===== vision_embed_add
  // h = patch product + bias + sum of four position table rows x four weights; rows >= prm[0] are zero.
  // prm = [N]; grid (1152, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  float v = 0.0f;
  if (r < prm[0]) {
    v = float(y[r * 1152 + c]) + float(bias[c]);
    for (int t = 0; t < 4; t++) v += wgt[r * 4 + t] * float(pos[size_t(idx[r * 4 + t]) * 1152 + c]);
  }
  h[r * 1152 + c] = v;

// ===== vision_layernorm
  // x = LayerNorm(h) * g + b over 1152 values (eps 1e-6, biased variance) as half; rows >= prm[0] are written as zeros.
  // One threadgroup of 128 threads per row. prm = [N]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[8];
  float v[9];
  if (r < prm[0]) {
    float s = 0.0f;
    for (int i = 0; i < 9; i++) {
      v[i] = h[r * 1152 + t + 128 * i];
      s += v[i];
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1152.0f);
    float q = 0.0f;
    for (int i = 0; i < 9; i++) {
      v[i] -= mean;
      q += v[i] * v[i];
    }
    q = simd_sum(q);
    if (thread_index_in_simdgroup == 0) red[4 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[4] + red[5] + red[6] + red[7]) * (1.0f / 1152.0f) + 1e-6f);
    for (int i = 0; i < 9; i++) {
      const int c = t + 128 * i;
      x[r * 1152 + c] = half(v[i] * inv * float(g[c]) + float(b[c]));
    }
  } else {
    for (int i = 0; i < 9; i++) x[r * 1152 + t + 128 * i] = half(0.0f);
  }

// ===== vision_qkv_rope
  // Bias, split into heads and 2-D rotary (rotate_half over two halves of 36) on q and k of qkv [NP][3456]; v is
  // split only. cs holds the patch's 36 cosines then 36 sines (float). Rows >= prm[0] come out zero.
  // The heads of q, k and v have LD values per row (72, or 96 for vision_attention_flash_nax: the values past 72 are
  // zero). prm = [N, NP]; grid (36 * 16, NP, 1)
  const int i = int(thread_position_in_grid.x) % 36, head = int(thread_position_in_grid.x) / 36;
  const int r = int(thread_position_in_grid.y), np = prm[1];
  const int o = (head * np + r) * LD;
  if (LD > 72 && i < LD - 72) {
    q[o + 72 + i] = half(0.0f);
    k[o + 72 + i] = half(0.0f);
    v[o + 72 + i] = half(0.0f);
  }
  if (r >= prm[0]) {
    for (int part = 0; part < 72; part += 36) {
      q[o + i + part] = half(0.0f);
      k[o + i + part] = half(0.0f);
      v[o + i + part] = half(0.0f);
    }
  } else {
    const float c = cs[r * 72 + i], s = cs[r * 72 + 36 + i];
    const int col = head * 72 + i;
    const device half* row = qkv + r * 3456;
    const float q1 = float(row[col]) + float(bias[col]), q2 = float(row[col + 36]) + float(bias[col + 36]);
    const float k1 = float(row[1152 + col]) + float(bias[1152 + col]);
    const float k2 = float(row[1152 + col + 36]) + float(bias[1152 + col + 36]);
    q[o + i] = half(q1 * c - q2 * s);
    q[o + i + 36] = half(q2 * c + q1 * s);
    k[o + i] = half(k1 * c - k2 * s);
    k[o + i + 36] = half(k2 * c + k1 * s);
    v[o + i] = half(float(row[2304 + col]) + float(bias[2304 + col]));
    v[o + i + 36] = half(float(row[2304 + col + 36]) + float(bias[2304 + col + 36]));
  }

// ===== vision_attention_flash
  // Non-causal softmax attention of one image at head dim 72 (scale 1/sqrt(72)), scores never stored: per simdgroup 8
  // queries, keys in blocks of 8 with a running maximum and sum (the product sums run on 8x8 simdgroup matrices,
  // the scores go through threadgroup memory for the softmax). Keys >= prm[0] are masked.
  // Output attn [NP][1152] (head h in columns 72 h ..). prm = [N, NP];
  // grid (NP / 32 * 128, 16, 1) tg (128, 1, 1)
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n = prm[0], np = prm[1], head = int(threadgroup_position_in_grid.y);
  const int q0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * 8;
  threadgroup float st[4][64];
  threadgroup float dt[4][64];
  threadgroup float ot[4][64];
  threadgroup half pt[4][64];
  dt[sg][lane] = 0.0f;
  dt[sg][lane + 32] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const device half* qh = q + (head * np + q0) * 72;
  const device half* kh = k + head * np * 72;
  const device half* vh = v + head * np * 72;
  simdgroup_half8x8 qm[9];
  simdgroup_float8x8 om[9];
  for (int j = 0; j < 9; j++) {
    simdgroup_load(qm[j], qh + 8 * j, 72);
    om[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  const int row = int(lane) / 4, cg = int(lane) % 4;
  const float scale = 0.11785113019775793f;  // 1 / sqrt(72)
  float m = -1e30f, l = 0.0f;
  for (int kb = 0; kb < n; kb += 8) {
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int j = 0; j < 9; j++) {
      simdgroup_half8x8 kt;
      simdgroup_load(kt, kh + kb * 72 + 8 * j, 72, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, qm[j], kt, s);
    }
    simdgroup_store(s, st[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool ok0 = kb + cg * 2 < n, ok1 = kb + cg * 2 + 1 < n;
    const float s0 = ok0 ? st[sg][row * 8 + cg * 2] * scale : -1e30f;
    const float s1 = ok1 ? st[sg][row * 8 + cg * 2 + 1] * scale : -1e30f;
    float rm = metal::max(s0, s1);
    rm = metal::max(rm, simd_shuffle_xor(rm, 1));
    rm = metal::max(rm, simd_shuffle_xor(rm, 2));
    const float mn = metal::max(m, rm);
    const float alpha = metal::precise::exp(m - mn);
    const half p0 = half(ok0 ? metal::precise::exp(s0 - mn) : 0.0f);
    const half p1 = half(ok1 ? metal::precise::exp(s1 - mn) : 0.0f);
    l = l * alpha + float(p0) + float(p1);
    m = mn;
    pt[sg][row * 8 + cg * 2] = p0;
    pt[sg][row * 8 + cg * 2 + 1] = p1;
    if (cg == 0) dt[sg][row * 9] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_half8x8 pm;
    simdgroup_load(dm, dt[sg], 8);
    simdgroup_load(pm, pt[sg], 8);
    for (int j = 0; j < 9; j++) {
      simdgroup_float8x8 t;
      simdgroup_half8x8 vm;
      simdgroup_multiply(t, dm, om[j]);
      simdgroup_load(vm, vh + kb * 72 + 8 * j, 72);
      simdgroup_multiply_accumulate(om[j], pm, vm, t);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  l += simd_shuffle_xor(l, 1);
  l += simd_shuffle_xor(l, 2);
  const float inv = 1.0f / l;
  for (int j = 0; j < 9; j++) {
    simdgroup_store(om[j], ot[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half* o = attn + (q0 + row) * 1152 + head * 72 + 8 * j + cg * 2;
    o[0] = half(ot[sg][row * 8 + cg * 2] * inv);
    o[1] = half(ot[sg][row * 8 + cg * 2 + 1] * inv);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

// ===== vision_attention_flash_nax
  // vision_attention_flash on the matrix units (matmul2d), the same sums up to rounding (other order; fp16 weights). A
  // threadgroup takes 64 queries of one head; per step of 96 keys its 6 simdgroups compute 32 queries x 32 keys of scores
  // each (q, k and v hold 96 values a row, 72 and 24 zeros: vision_qkv_rope with LD 96), take the running maximum
  // and write the weights to threadgroup memory, then accumulate 32 of the 96 (72 used) channels of 32 queries each.
  // The scores are never stored beyond a step. Keys >= prm[0] are masked; no causal mask. q, k, v and the output as in
  // vision_attention_flash but with rows of 96 values. prm = [N, NP]; grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)
  using E2 = metal::dextents<int32_t, 2>;
  using S2 = metal::array<int32_t, 2>;
  using TH = metal::tensor<device half, E2, metal::tensor_inline>;
  using TT = metal::tensor<threadgroup half, E2, metal::tensor_inline>;
  const int n = prm[0], np = prm[1], head = int(threadgroup_position_in_grid.y);
  const int t0 = int(threadgroup_position_in_grid.x) * 64;
  const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
  const int rb = sg & 1, kb = sg >> 1;
  // element i of a matmul2d operand or result of 32 x 32: row 16 (i >> 4) + 8 ((i >> 2) & 1) + fr, column 16 ((i >> 3)
  // & 1) + fc + (i & 3)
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
  const float scale2 = 0.11785113019775793f * 1.44269504089f;  // 1 / sqrt(72) in the base of exp2
  float top[4], sum[4];
  for (int r = 0; r < 4; r++) {
    top[r] = -3e38f;
    sum[r] = 0.0f;
  }
  for (int k0 = 0; k0 < n; k0 += 96) {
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
      const float z = c0 + 16 * ((i >> 3) & 1) + (i & 3) < n ? s[i] * scale2 : -3e38f;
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
    // (sg: rows rb * 32.., channels cb * 32.. with cb = sg >> 1; the same sg as kb above)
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
    if (ch >= 72) continue;
    const threadgroup float* z = part + r * 3;
    const float inv = 1.0f / (z[0] + z[1] + z[2]);
    device half* y = attn + size_t(t0 + r) * 1152 + head * 72 + ch;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 4; j++) y[j] = half(o[i + j] * inv);
  }

// ===== vision_residual_add
  // h += y + bias for rows < prm[0] (y: a product's output, row stride 1152). prm = [N]; grid (1152, N, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) h[r * 1152 + c] += float(y[r * 1152 + c]) + float(bias[c]);

// ===== vision_bias_gelu
  // x = gelu(x + bias) in place for rows < prm[0] of x [rows][C]. MODE 0: tanh form (the blocks);
  // MODE 1: exact erf form (the merger's nn.GELU; erf by the Abramowitz-Stegun 7.1.26 polynomial, error < 1.5e-7).
  // prm = [rows]; grid (C, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) {
    const float v = float(x[size_t(r) * C + c]) + float(bias[c]);
    float g;
    if (MODE == 0) {
      g = 0.5f * v * (1.0f + metal::precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else {
      const float z = metal::abs(v) * 0.7071067811865476f;
      const float t = 1.0f / (1.0f + 0.3275911f * z);
      const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
      const float e = 1.0f - poly * metal::precise::exp(-z * z);
      g = 0.5f * v * (1.0f + (v < 0.0f ? -e : e));
    }
    x[size_t(r) * C + c] = half(g);
  }

// ===== vision_bias_add
  // x += bias in place for rows < prm[0] of x [rows][C]. prm = [rows]; grid (C, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) x[size_t(r) * C + c] = half(float(x[size_t(r) * C + c]) + float(bias[c]));
