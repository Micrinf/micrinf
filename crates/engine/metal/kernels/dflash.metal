// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Kernels of the DFlash2 block-diffusion draft model (src/dflash/: specs in src/mtp/specs.rs). The draft's matrices
// are INT8 (affine, groups of 128, quantized at load), its norms / conv kernels stay BF16 (read as raw 16-bit words
// and widened exactly to float); activations are float32 end to end (the draft's residual stream and its attention / MLP outputs exceed the fp16 range). No bit-exactness
// with any other implementation is intended: the draft only proposes tokens, the target verifies them.
//
// ===== kDfHeader
// DFlash2 draft helpers.
inline float df_bf(uint16_t v) {  // BF16 -> float (exact)
  return as_type<float>(uint(v) << 16);
}
constant constexpr float DF_EPS = 1e-6f;
// ===== kDfLinear
  // y[m N + n] = sum_k W[n K + k] x[m K + k] for the rows m < nr[0], W INT8 affine with groups of 128 along K
  // (W = s[n][g] q + b[n][g], q uint8 [N, K], s / b float [N, K / 128]), x float or half, y float. One simdgroup
  // computes 4 outputs for up to 8 rows (the weights are read once per 8 rows). Grid (32, N / 4, ceil(R / 8)),
  // threadgroup (32, 2, 1); K % 128 == 0, N % 8 == 0.
  uint lane = thread_index_in_simdgroup;
  uint n0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
  if (n0 >= N) return;
  const int m0 = threadgroup_position_in_grid.z * 8;
  const int nm = min(8, nr[0] - m0);
  constexpr uint G = K / 128;
  float acc[4][8];
  for (int r = 0; r < 4; r++)
    for (int m = 0; m < 8; m++) acc[r][m] = 0.0f;
  for (uint k = lane * 4; k < uint(K); k += 128) {
    float4 xv[8];
    for (int m = 0; m < 8; m++) {
      if (m < nm) {
        size_t o = size_t(m0 + m) * K + k;
        xv[m] = float4(float(x[o]), float(x[o + 1]), float(x[o + 2]), float(x[o + 3]));
      }
    }
    const uint g = k / 128;
    for (int r = 0; r < 4; r++) {
      const size_t row = size_t(n0 + r);
      float4 q = float4(*((const device uchar4*)(w + row * K + k)));
      float4 wf = fma(q, float4(s[row * G + g]), float4(b[row * G + g]));
      for (int m = 0; m < 8; m++) {
        if (m < nm) acc[r][m] += dot(wf, xv[m]);
      }
    }
  }
  for (int r = 0; r < 4; r++) {
    for (int m = 0; m < 8; m++) {
      float v = simd_sum(acc[r][m]);
      if (lane == 0 && m < nm) y[size_t(m0 + m) * N + n0 + r] = v;
    }
  }
// ===== kDfLm4W
  // The draft's candidate scores over the target's 4-bit lm_head (MLX affine, groups of 128: u32 [N, K / 8], s / b
  // half [N, K / 128]) for the rows m < nr[0] <= 8 in one weight pass on the simdgroup matrix units, the head as the
  // left operand (C^T = W X^T): a lane's fragment elements are two neighbouring values of one head row, so per 64
  // inputs it loads that row's 8 words (32 bytes) and one scale / bias and takes two nibbles of each word; the rows'
  // inputs are the right operand, shared by the simdgroup's NT tiles of 8 head rows. Float accumulation, y half
  // [m][N]; not qmv_fast's order (the draft only proposes).
  // Grid (32, 2 ceil(N / (16 NT)), 1), threadgroup (32, 2, 1); K % 128 == 0, N % 4 == 0.
  uint lane = thread_index_in_simdgroup;
  const uint tile0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * NT;
  if (tile0 * 8 >= uint(N)) return;
  const int nm = min(8, nr[0]);
  constexpr int G = K / 128;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 2;
  simdgroup_float8x8 acc[NT];
  for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.0f);
  // B[kk][m] = X[m][k + kk]: lane (kk = fm, m = fn, fn + 1)
  const bool in0 = fn < nm, in1 = fn + 1 < nm;
  const device half* x0 = x + size_t(fn) * K + fm;
  const device half* x1 = x0 + K;
  for (int k = 0; k < K; k += 64) {
    float2 xb[8];
    for (int kk = 0; kk < 8; kk++) xb[kk] = float2(in0 ? float(x0[k + 8 * kk]) : 0.0f, in1 ? float(x1[k + 8 * kk]) : 0.0f);
    const int g = k / 128;
    for (int t = 0; t < NT; t++) {
      const uint n0 = (tile0 + t) * 8;
      if (n0 >= uint(N)) break;
      const size_t row = min(n0 + fm, uint(N) - 1);   // (N % 8 == 4: the last tile's rows past N read row N - 1)
      const device uint4* wp = (const device uint4*)(w + row * (K / 8) + k / 8);
      const uint4 qa = wp[0], qb = wp[1];
      const float sc = float(s[row * G + g]), bi = float(b[row * G + g]);
      for (int kk = 0; kk < 8; kk++) {
        const uint q = (kk < 4 ? qa[kk] : qb[kk - 4]) >> (4 * fn);
        simdgroup_float8x8 a, bm;
        a.thread_elements()[0] = fma(float(q & 15u), sc, bi);
        a.thread_elements()[1] = fma(float((q >> 4) & 15u), sc, bi);
        bm.thread_elements()[0] = xb[kk].x;
        bm.thread_elements()[1] = xb[kk].y;
        simdgroup_multiply_accumulate(acc[t], a, bm, acc[t]);
      }
    }
  }
  // C^T[n][m]: lane (n = fm, m = fn, fn + 1)
  for (int t = 0; t < NT; t++) {
    const uint n = (tile0 + t) * 8 + fm;
    if (n >= uint(N)) break;
    if (in0) y[size_t(fn) * N + n] = half(acc[t].thread_elements()[0]);
    if (in1) y[size_t(fn + 1) * N + n] = half(acc[t].thread_elements()[1]);
  }
// ===== kDfLinearW
  // kDfLinear on the matrix units with the weights as the left operand (C^T = W X^T, as kDfLm4W): per 64 inputs a lane
  // loads its weight row's 64 bytes and one scale / bias and takes bytes fn, fn + 1 of each 8; the rows' inputs (float)
  // (float or half) are the right operand, shared by the simdgroup's NT tiles of 8 outputs. Rows m < nr[0] <= 8.
  // Grid (32, 2 ceil(N / (16 NT)), 1), threadgroup (32, 2, 1); K % 128 == 0, N % 8 == 0.
  uint lane = thread_index_in_simdgroup;
  const uint tile0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * NT;
  if (tile0 * 8 >= uint(N)) return;
  const int nm = min(8, nr[0]);
  constexpr int G = K / 128;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 2;
  simdgroup_float8x8 acc[NT];
  for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.0f);
  const bool in0 = fn < nm, in1 = fn + 1 < nm;
  const auto x0 = x + size_t(fn) * K + fm;
  const auto x1 = x0 + K;
  for (int k = 0; k < K; k += 64) {
    float2 xb[8];
    for (int kk = 0; kk < 8; kk++) xb[kk] = float2(in0 ? float(x0[k + 8 * kk]) : 0.0f, in1 ? float(x1[k + 8 * kk]) : 0.0f);
    const int g = k / 128;
    for (int t = 0; t < NT; t++) {
      const uint n0 = (tile0 + t) * 8;
      if (n0 >= uint(N)) break;
      const size_t row = n0 + fm;
      const device uint4* wp = (const device uint4*)(w + row * K + k);
      const float sc = s[row * G + g], bi = b[row * G + g];
      for (int c = 0; c < 4; c++) {
        const uint4 q4 = wp[c];
        for (int h = 0; h < 2; h++) {
          const uint q = q4[2 * h + fn / 4] >> (8 * (fn % 4));
          const int kk = 2 * c + h;
          simdgroup_float8x8 a, bm;
          a.thread_elements()[0] = fma(float(q & 255u), sc, bi);
          a.thread_elements()[1] = fma(float((q >> 8) & 255u), sc, bi);
          bm.thread_elements()[0] = xb[kk].x;
          bm.thread_elements()[1] = xb[kk].y;
          simdgroup_multiply_accumulate(acc[t], a, bm, acc[t]);
        }
      }
    }
  }
  for (int t = 0; t < NT; t++) {
    const uint n = (tile0 + t) * 8 + fm;
    if (n >= uint(N)) break;
    if (in0) y[size_t(fn) * N + n] = acc[t].thread_elements()[0];
    if (in1) y[size_t(fn + 1) * N + n] = acc[t].thread_elements()[1];
  }
// ===== kDfRms
  // RMSNorm of row r = threadgroup x: y = x / sqrt(mean(x^2) + 1e-6) * w (w BF16 [H]; plain weight, not 1 + w).
  // Rows at x[r XS ...], y[r YS ...]. Grid (256 R, 1, 1), threadgroup (256, 1, 1).
  threadgroup float part[8];
  uint r = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const device float* xr = x + size_t(r) * XS;
  float ss = 0.0f;
  for (uint i = tid; i < uint(H); i += 256) ss += xr[i] * xr[i];
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; i++) tot += part[i];
  float inv = metal::precise::rsqrt(tot / float(H) + DF_EPS);
  for (uint i = tid; i < uint(H); i += 256) y[size_t(r) * YS + i] = xr[i] * inv * df_bf(w[i]);
// ===== kDfConv
  // DFlash2 two-tap dynamic grouped convolution over the T rows of one block (row t = block position t), side SIDE
  // (0: sublayer input, 1: sublayer output): y[t, c] = (b[SIDE, 0, c] + k[t, SIDE, 0, c / 16]) x[t, c]
  //   + (t >= 1 ? (b[SIDE, 1, c] + k[t, SIDE, 1, c / 16]) x[t - 1, c] : 0) (+ res[t, c] when RES; y may alias res).
  // b: base_kernel BF16 [2][2][H]; k: kernel_projection output float [T][2][2][H / 16]. Grid (H, T, 1).
  uint c = thread_position_in_grid.x, t = thread_position_in_grid.y;
  constexpr uint NG = H / 16;
  uint g = c / 16;
  const device float* kt = coef + size_t(t) * 4 * NG + SIDE * 2 * NG;
  float v = (df_bf(base[SIDE * 2 * H + c]) + kt[g]) * x[size_t(t) * H + c];
  if (t >= 1) v += (df_bf(base[SIDE * 2 * H + H + c]) + kt[NG + g]) * x[size_t(t - 1) * H + c];
  if (RES) v += res[size_t(t) * H + c];
  y[size_t(t) * H + c] = v;
// ===== kDfQkRope
  // Per row t = threadgroup y and head h = threadgroup x of the fused projection qkv [T][NH D + 2 NKV D] (q, k, v):
  // q / k heads: RMSNorm over D (weights qn / kn BF16 [D]), then neox RoPE with rope[t][D / 2][cos, sin]; q -> q
  // [T][NH][D], k -> kb [T][NKV][D]; v heads copied to vb [T][NKV][D]. Grid (D (NH + 2 NKV), T, 1),
  // threadgroup (D, 1, 1), D = 128.
  threadgroup float nv[D];
  threadgroup float part[D / 32];
  uint h = threadgroup_position_in_grid.x, t = threadgroup_position_in_grid.y, i = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  constexpr uint W = (NH + 2 * NKV) * D;
  float v = qkv[size_t(t) * W + h * D + i];
  if (h >= NH + NKV) {
    vb[(size_t(t) * NKV + (h - NH - NKV)) * D + i] = v;
    return;
  }
  float ss = simd_sum(v * v);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint j = 0; j < D / 32; j++) tot += part[j];
  float n = v * metal::precise::rsqrt(tot / float(D) + DF_EPS) * df_bf(h < NH ? qn[i] : kn[i]);
  nv[i] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* rt = rope + size_t(t) * D;
  uint f = i % (D / 2);
  float co = rt[2 * f], si = rt[2 * f + 1];
  float o = i < D / 2 ? n * co - nv[i + D / 2] * si : n * co + nv[i - D / 2] * si;
  if (h < NH) q[(size_t(t) * NH + h) * D + i] = o;
  else kb[(size_t(t) * NKV + (h - NH)) * D + i] = o;
// ===== kDfCtxKv
  // Context K / V of R rows into the draft's ring: kv [R][2 NKV D] (k_proj | v_proj of the projected target features),
  // k: RMSNorm (kn BF16 [D]) + neox RoPE (rope[r][D / 2][cos, sin]); row r goes to ring slot slot[r]:
  // kc / vc [slots][NKV][D] fp16. Grid (D 2 NKV, R, 1), threadgroup (D, 1, 1), D = 128.
  threadgroup float nv[D];
  threadgroup float part[D / 32];
  uint h = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y, i = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  float v = kv[size_t(r) * 2 * NKV * D + h * D + i];
  size_t dst = (size_t(slot[r]) * NKV + (h % NKV)) * D + i;
  if (h >= NKV) {
    vc[dst] = half(v);
    return;
  }
  float ss = simd_sum(v * v);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint j = 0; j < D / 32; j++) tot += part[j];
  float n = v * metal::precise::rsqrt(tot / float(D) + DF_EPS) * df_bf(kn[i]);
  nv[i] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* rt = rope + size_t(r) * D;
  uint f = i % (D / 2);
  float co = rt[2 * f], si = rt[2 * f + 1];
  kc[dst] = half(i < D / 2 ? n * co - nv[i + D / 2] * si : n * co + nv[i - D / 2] * si);
// ===== kDfCtxAttn
  // The context part of the block attention for 4 query rows x the 8 heads of a KV head at once, on the matrix units:
  // threadgroup (a, kh, b) adds up the ring slots of the steps a, a + SEG, .. (128 slots a step) for the rows t = 4 b + j.
  // Row t sees the slots whose position (tag) is in (p0 + t - WIN, p0). Per step every simdgroup scores 32 slots, the
  // weights follow under the common maximum, then every simdgroup adds 32 channels of all 128 values. The keys and
  // values are read from the ring in place, whatever their order.
  // q [T][NH][D], kc / vc ring [WIN][NKV][D] fp16, tags int [WIN], prm int [p0], nr [T]; part[b][kh][a] = per query row
  // (t, h) maximum, sum of weights, weighted values (32 + 32 + 32 D f32), for kDfAttn.
  // Grid (128 SEG, NKV, ceil(T / 4)), threadgroup (128, 1, 1).
  using E2 = metal::dextents<int32_t, 2>;
  using S2 = metal::array<int32_t, 2>;
  using TH = metal::tensor<device half, E2, metal::tensor_inline>;
  using TT = metal::tensor<threadgroup half, E2, metal::tensor_inline>;
  static_assert(D == 128 && NH / NKV == 8 && WIN % 128 == 0, "32 rows, 4 simdgroups x 32 slots / channels");
  const int sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup, T = nr[0], p0 = prm[0];
  const int a = threadgroup_position_in_grid.x, kh = threadgroup_position_in_grid.y, b = threadgroup_position_in_grid.z;
  // element i of a 32 x 32 result: row 16 (i >> 4) + 8 ((i >> 2) & 1) + fr, column 16 ((i >> 3) & 1) + fc + (i & 3)
  const int fr = ((l >> 1) & 3) | ((l >> 4) << 2), fc = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  threadgroup half Q[32 * D];
  threadgroup half P[4][32 * 32];
  threadgroup float tops[4][32];
  for (int i = sg * 32 + l; i < 32 * D / 4; i += 128) {
    const int r = i / (D / 4), t = 4 * b + r / 8;
    ((threadgroup half4*)Q)[i] =
        t < T ? half4(((const device float4*)(q + ((size_t(t) * NH) + kh * 8 + r % 8) * D))[i % (D / 4)]) : half4(0);
  }
  constexpr auto ds = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dv = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<ds, metal::execution_simdgroup> os;
  mpp::tensor_ops::matmul2d<dv, metal::execution_simdgroup> ov;
  TT q_(Q, E2(D, 32), S2{1, D});
  using PS = decltype(TT(P[0], E2(32, 32), S2{1, 32}).template slice<32, 32>(0, 0));
  using VS = decltype(TH((device half*)vc, E2(D, 32), S2{1, NKV * D}).template slice<32, 32>(0, 0));
  auto o = ov.template get_destination_cooperative_tensor<PS, VS, float>();
  for (ushort i = 0; i < 32; i++) o[i] = 0.0f;
  const float scale2 = 1.44269504089f / metal::sqrt(float(D));
  constexpr float LOW = -3e38f;
  float top[4] = {LOW, LOW, LOW, LOW}, sum[4] = {0, 0, 0, 0};
  for (int s0 = a * 128; s0 < WIN; s0 += SEG * 128) {
    bool any = false;
    for (int i = 0; i < 4; i++) {
      const int pos = tags[s0 + l * 4 + i];
      any = any || (pos >= 0 && pos < p0 && pos > p0 + 4 * b - WIN);
    }
    if (!simd_any(any)) continue;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k0 = s0 + sg * 32;
    TH k_((device half*)kc + (size_t(k0) * NKV + kh) * D, E2(D, 32), S2{1, NKV * D});
    using QS = decltype(q_.template slice<64, 32>(0, 0));
    using KS = decltype(k_.template slice<64, 32>(0, 0));
    auto s = os.template get_destination_cooperative_tensor<QS, KS, float>();
    for (ushort i = 0; i < 32; i++) s[i] = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int g = 0; g < 2; g++) {
      auto x = q_.template slice<64, 32>(g * 64, 0);
      auto y = k_.template slice<64, 32>(g * 64, 0);
      os.run(x, y, s);
    }
    float m[4] = {LOW, LOW, LOW, LOW};
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 32; i++) {
      const int r = 2 * (i >> 4) + ((i >> 2) & 1), t = 4 * b + ((r * 8 + fr) >> 3);
      const int pos = tags[k0 + 16 * ((i >> 3) & 1) + fc + (i & 3)];
      s[i] = pos >= 0 && pos < p0 && pos > p0 + t - WIN ? s[i] * scale2 : LOW;
      m[r] = max(m[r], s[i]);
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; r++) {
      m[r] = max(m[r], simd_shuffle_xor(m[r], ushort(1)));
      m[r] = max(m[r], simd_shuffle_xor(m[r], ushort(8)));
      if ((l & 9) == 0) tops[sg][r * 8 + fr] = m[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; r++) {
      const int at = r * 8 + fr;
      const float w = max(top[r], max(max(tops[0][at], tops[1][at]), max(tops[2][at], tops[3][at])));
      const float f = fast::exp2(top[r] - w);
      top[r] = w;
      sum[r] *= f;
      for (int i = r * 8 - (r & 1) * 4; i < r * 8 - (r & 1) * 4 + 16; i += 8)
        for (int j = 0; j < 4; j++) o[i + j] *= f;
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 32; i++) {
      const int r = 2 * (i >> 4) + ((i >> 2) & 1);
      const float e = s[i] > LOW ? fast::exp2(s[i] - top[r]) : 0.0f;
      sum[r] += e;
      P[sg][(r * 8 + fr) * 32 + 16 * ((i >> 3) & 1) + fc + (i & 3)] = half(e);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (int g = 0; g < 4; g++) {
      TT p_(P[g], E2(32, 32), S2{1, 32});
      TH v_((device half*)vc + (size_t(s0 + g * 32) * NKV + kh) * D, E2(D, 32), S2{1, NKV * D});
      auto x = p_.template slice<32, 32>(0, 0);
      auto y = v_.template slice<32, 32>(sg * 32, 0);
      ov.run(x, y, o);
    }
  }
  device float* out = part + ((size_t(b) * NKV + kh) * SEG + a) * 32 * (D + 2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < 4; r++) {
    float w = sum[r];
    w += simd_shuffle_xor(w, ushort(1));
    w += simd_shuffle_xor(w, ushort(8));
    if ((l & 9) == 0) tops[sg][r * 8 + fr] = w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && (l & 9) == 0)
    for (int r = 0; r < 4; r++) {
      const int at = r * 8 + fr;
      out[at] = top[r] * 0.69314718056f;
      out[32 + at] = tops[0][at] + tops[1][at] + tops[2][at] + tops[3][at];
    }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++)
    out[64 + (16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr) * D + sg * 32 + 16 * ((i >> 3) & 1) + fc + (i & 3)] = o[i];
// ===== kDfAttn
  // Block attention of query row t = threadgroup y, head h = threadgroup x (GQA: kv head h / (NH / NKV)), D = 128: the
  // block rows 0..t (causal) as keys, then the SEG context parts of kDfCtxAttn; softmax(q k / sqrt(D)) v in float.
  // q [T][NH][D], kb / vb [T][NKV][D]; o [T][NH D]. Grid (32 NH, T, 1), threadgroup (32, 1, 1).
  const uint h = threadgroup_position_in_grid.x, t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
  const uint kh = h / (NH / NKV);
  const float4 qv = ((const device float4*)(q + (size_t(t) * NH + h) * D))[lane] * (1.0f / metal::sqrt(float(D)));
  float m = -INFINITY, w = 0.0f;
  float4 acc = 0.0f;
  auto add = [&](float s, float n, float4 v) {
    const float mn = metal::max(m, s), x = metal::exp(m - mn), e = metal::exp(s - mn);
    w = w * x + e * n;
    acc = acc * x + e * v;
    m = mn;
  };
  for (uint b = 0; b <= t; b++) {
    const size_t at = (size_t(b) * NKV + kh) * D;
    add(simd_sum(dot(qv, ((const device float4*)(kb + at))[lane])), 1.0f, ((const device float4*)(vb + at))[lane]);
  }
  const uint r = (t % 4) * 8 + h % 8;
  for (uint a = 0; a < SEG; a++) {
    const device float* p = part + ((size_t(t / 4) * NKV + kh) * SEG + a) * 32 * (D + 2);
    if (p[32 + r] > 0.0f) add(p[r], p[32 + r], ((const device float4*)(p + 64 + r * D))[lane]);
  }
  ((device float4*)(o + (size_t(t) * NH + h) * D))[lane] = acc / w;
// ===== kDfSwiglu
  // act[t, i] = silu(gu[t, i]) * gu[t, I + i] (gate | up fused). Grid (I, T, 1).
  uint i = thread_position_in_grid.x, t = thread_position_in_grid.y;
  float g = gu[size_t(t) * 2 * I + i], u = gu[size_t(t) * 2 * I + I + i];
  act[size_t(t) * I + i] = g / (1.0f + metal::exp(-g)) * u;
// ===== kDfHalf
  // y = fp16(x) (clamped to the fp16 range) for the target lm_head's input rows. Grid (N, 1, 1).
  uint i = thread_position_in_grid.x;
  y[i] = half(metal::clamp(x[i], -65504.0f, 65504.0f));
// ===== kDfCapture
  // Target feature capture: rows r < R of src [R][H] (a hyper-connection's mixed output, fp16) into
  // dst[r STRIDE + i] (the slot of one target layer in the [rows][5][H] feature buffer). Grid (H, R, 1).
  uint i = thread_position_in_grid.x, r = thread_position_in_grid.y;
  dst[size_t(r) * STRIDE + i] = src[size_t(r) * H + i];
// ===== kDfLinearN
  // kDfLinear on the neural accelerators (MPP matmul2d 16 x 16 x 32, the weights as the left operand): simdgroup = 16
  // outputs, lane (fm, j) holds outputs fm, fm + 8; per 128 inputs it loads 32 consecutive bytes of each of its two
  // weight rows (k = 128 g + 32 j ..) and their scale / bias, then 4 steps of 8 values (step t: k + 8 t ..); the rows'
  // inputs are the right operand (rows fm, fm + 8; rows past nr[0] read row 0, their outputs are not stored), read in
  // the same k order. Operands of type OT (W dequantized in float, then converted; x converted), float accumulation;
  // not kDfLinear's order (the draft only proposes). Rows m0 + m < nr[0], m < 16, m0 = 16 threadgroup z.
  // Grid (128, ceil(N / 64), ceil(R / 16)), threadgroup (128, 1, 1); K % 128 == 0.
  const uint lane = thread_index_in_simdgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  const uint n0 = (threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup) * 16;
  if (n0 >= uint(N)) return;
  const uint m0 = threadgroup_position_in_grid.z * 16;
  const uint nm = uint(min(16, nr[0] - int(m0)));
  const uint ra = min(n0 + fm, uint(N) - 1), rb = min(n0 + fm + 8, uint(N) - 1);
  constexpr uint G = K / 128;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(op.template get_left_input_cooperative_tensor<OT, OT, float>())>,
      metal::remove_addrspace_t<decltype(op.template get_right_input_cooperative_tensor<OT, OT, float>())>, float>();
  for (short i = 0; i < 8; i++) cc[i] = 0.0f;
  const auto xa = x + size_t(m0 + (fm < nm ? fm : 0)) * K + 32 * j;
  const auto xb = x + size_t(m0 + (fm + 8 < nm ? fm + 8 : 0)) * K + 32 * j;
  const device uchar* wa = w + size_t(ra) * K + 32 * j;
  const device uchar* wb = w + size_t(rb) * K + 32 * j;
  for (uint g = 0; g < G; g++) {
    const uint4 qa0 = *(const device uint4*)(wa + 128 * g), qa1 = *(const device uint4*)(wa + 128 * g + 16);
    const uint4 qb0 = *(const device uint4*)(wb + 128 * g), qb1 = *(const device uint4*)(wb + 128 * g + 16);
    const float sa = s[ra * G + g], ba = b[ra * G + g], sb = s[rb * G + g], bb = b[rb * G + g];
    for (short t = 0; t < 4; t++) {
      const uint a0 = t == 0 ? qa0.x : t == 1 ? qa0.z : t == 2 ? qa1.x : qa1.z;
      const uint a1 = t == 0 ? qa0.y : t == 1 ? qa0.w : t == 2 ? qa1.y : qa1.w;
      const uint b0 = t == 0 ? qb0.x : t == 1 ? qb0.z : t == 2 ? qb1.x : qb1.z;
      const uint b1 = t == 0 ? qb0.y : t == 1 ? qb0.w : t == 2 ? qb1.y : qb1.w;
      auto ca = op.template get_left_input_cooperative_tensor<OT, OT, float>();
      auto cb = op.template get_right_input_cooperative_tensor<OT, OT, float>();
      const uint k = 128 * g + 8 * t;
      for (short i = 0; i < 4; i++) {
        ca[i] = OT(fma(float((a0 >> (8 * i)) & 255u), sa, ba));
        ca[8 + i] = OT(fma(float((a1 >> (8 * i)) & 255u), sa, ba));
        ca[4 + i] = OT(fma(float((b0 >> (8 * i)) & 255u), sb, bb));
        ca[12 + i] = OT(fma(float((b1 >> (8 * i)) & 255u), sb, bb));
        cb[i] = OT(clamp(float(xa[k + i]), -65504.0f, 65504.0f));
        cb[8 + i] = OT(clamp(float(xa[k + 4 + i]), -65504.0f, 65504.0f));
        cb[4 + i] = OT(clamp(float(xb[k + i]), -65504.0f, 65504.0f));
        cb[12 + i] = OT(clamp(float(xb[k + 4 + i]), -65504.0f, 65504.0f));
      }
      op.run(ca, cb, cc);
    }
  }
  // destination: rows fm (elements 0..3), fm + 8 (4..7) x input rows 4 j .. 4 j + 3
  for (short i = 0; i < 2; i++) {
    const uint n = n0 + fm + 8 * i;
    if (n >= uint(N)) continue;
    for (short t = 0; t < 4; t++) {
      const uint m = 4 * j + t;
      if (m < nm) y[size_t(m0 + m) * N + n] = cc[i * 4 + t];
    }
  }
// ===== kDfLm4N
  // kDfLm4W on the neural accelerators (MPP matmul2d 16 x 16 x 32, the head as the left operand; layout of kDfLinearN):
  // per 128 inputs lane (fm, j) loads one uint4 (32 nibbles, k = 128 g + 32 j ..) of each of its two head rows and
  // their scale / bias; step t takes word t (8 values). fp16 operands (MLX dequantization: fp16(s q + b) in float),
  // float accumulation, y half [m][N]; not qmv_fast's order (the draft only proposes; A1: the target's 4-bit head stage
  // at every row count, decode steps included). A threadgroup takes MB blocks of 16 rows (rows m < nr[0]; one head
  // decode for all of them, no change in bits). ORD 1: every 128-group's 4 ops from 0, the group partials added in group
  // order from 0 (kDfLm4A's order, its ALU twin for one row). Grid (128, ceil(N / 64), ceil(R / (16 MB))), threadgroup
  // (128, 1, 1); K % 128 == 0, MB 1 / 2 / 4.
  const uint lane = thread_index_in_simdgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  const uint n0 = (threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup) * 16;
  if (n0 >= uint(N)) return;
  const uint mt = threadgroup_position_in_grid.z * 16 * MB;
  const uint nb = uint(min(int(MB), (nr[0] - int(mt) + 15) / 16));
  const uint ra = min(n0 + fm, uint(N) - 1), rb = min(n0 + fm + 8, uint(N) - 1);
  constexpr uint G = K / 128;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  using CT = decltype(op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(op.template get_left_input_cooperative_tensor<half, half, float>())>,
      metal::remove_addrspace_t<decltype(op.template get_right_input_cooperative_tensor<half, half, float>())>, float>());
  CT c0, c1, c2, c3;
  for (short i = 0; i < 8; i++) {
    c0[i] = 0.0f;
    if (MB > 1) c1[i] = 0.0f;
    if (MB > 2) {
      c2[i] = 0.0f;
      c3[i] = 0.0f;
    }
  }
  float run[ORD ? MB : 1][8];
  for (uint bk = 0; bk < (ORD ? MB : 1); bk++)
    for (short i = 0; i < 8; i++) run[bk][i] = 0.0f;
  const device half* xa[MB];
  const device half* xb[MB];
  for (uint bk = 0; bk < MB; bk++) {
    const uint m0 = mt + 16 * bk;
    const uint nm = uint(max(0, min(16, nr[0] - int(m0))));
    xa[bk] = x + size_t(m0 + (fm < nm ? fm : 0)) * K + 32 * j;
    xb[bk] = x + size_t(m0 + (fm + 8 < nm ? fm + 8 : 0)) * K + 32 * j;
  }
  const device uint4* wa = (const device uint4*)(w + size_t(ra) * (K / 8) + 4 * j);
  const device uint4* wb = (const device uint4*)(w + size_t(rb) * (K / 8) + 4 * j);
  for (uint g = 0; g < G; g++) {
    const uint4 qa = wa[4 * g], qb = wb[4 * g];
    const float sa = float(s[ra * G + g]), ba = float(b[ra * G + g]), sb = float(s[rb * G + g]), bb = float(b[rb * G + g]);
    for (short t = 0; t < 4; t++) {
      auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
      for (short i = 0; i < 4; i++) {
        ca[i] = half(fma(float((qa[t] >> (4 * i)) & 15u), sa, ba));
        ca[8 + i] = half(fma(float((qa[t] >> (16 + 4 * i)) & 15u), sa, ba));
        ca[4 + i] = half(fma(float((qb[t] >> (4 * i)) & 15u), sb, bb));
        ca[12 + i] = half(fma(float((qb[t] >> (16 + 4 * i)) & 15u), sb, bb));
      }
      const uint k = 128 * g + 8 * t;
      for (uint bk = 0; bk < MB; bk++) {
        if (bk >= nb) break;
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        const half4 x0 = *(const device half4*)(xa[bk] + k), x1 = *(const device half4*)(xa[bk] + k + 4);
        // tokens fm + 8 exist only in blocks of 9+ rows (uniform): else they repeat tokens fm (outputs not stored)
        const bool hb = int(mt + 16 * bk + 8) < nr[0];
        const half4 y0 = hb ? *(const device half4*)(xb[bk] + k) : x0, y1 = hb ? *(const device half4*)(xb[bk] + k + 4) : x1;
        for (short i = 0; i < 4; i++) {
          cb[i] = x0[i];
          cb[8 + i] = x1[i];
          cb[4 + i] = y0[i];
          cb[12 + i] = y1[i];
        }
        if (bk == 0) op.run(ca, cb, c0);
        else if (bk == 1) op.run(ca, cb, c1);
        else if (bk == 2) op.run(ca, cb, c2);
        else op.run(ca, cb, c3);
      }
    }
    if (ORD) {
      // the group's partial (from 0) added to the running sum in group order
      for (short i = 0; i < 8; i++) {
        run[0][i] = run[0][i] + c0[i];
        c0[i] = 0.0f;
        if (MB > 1) {
          run[MB > 1 ? 1 : 0][i] = run[MB > 1 ? 1 : 0][i] + c1[i];
          c1[i] = 0.0f;
        }
        if (MB > 2) {
          run[MB > 2 ? 2 : 0][i] = run[MB > 2 ? 2 : 0][i] + c2[i];
          run[MB > 2 ? 3 : 0][i] = run[MB > 2 ? 3 : 0][i] + c3[i];
          c2[i] = 0.0f;
          c3[i] = 0.0f;
        }
      }
    }
  }
  for (uint bk = 0; bk < MB; bk++) {
    if (bk >= nb) break;
    const uint m0 = mt + 16 * bk;
    const uint nm = uint(min(16, nr[0] - int(m0)));
    for (short i = 0; i < 2; i++) {
      const uint n = n0 + fm + 8 * i;
      if (n >= uint(N)) continue;
      for (short t = 0; t < 4; t++) {
        const uint m = 4 * j + t;
        float acc = bk == 0 ? c0[i * 4 + t] : bk == 1 ? c1[i * 4 + t] : bk == 2 ? c2[i * 4 + t] : c3[i * 4 + t];
        if (ORD) acc = run[ORD ? bk : 0][i * 4 + t];
        if (m < nm) y[size_t(m0 + m) * N + n] = half(acc);
      }
    }
  }
// ===== kDfLm4A
  // ALU twin of kDfLm4N (ORD 1) for one input row, bit for bit: per head row every 128-group's sum in the NAX order
  // (quarter q = nibbles 32 q .. of the group, step t = word t of the quarter, the 8 groups (h, jj, qq), products
  // fp32-exact, fl(fl(p0 + p1) + fl(p2 + p3)) added one by one from 0) with weights fp16(fma(q, s, b)), then the group
  // partials added in group order from 0. Lane = 128-group (L = min(G, 32) lanes per head row, GL = G / L groups per
  // lane), RS = 32 / L head rows per simdgroup. Grid (128, ceil(N / (4 RS)), 1), threadgroup (128, 1, 1); K % 128 == 0.
  constexpr uint G = K / 128, L = G < 32 ? G : 32, GL = G / L, RS = 32 / L;
  static_assert(G % L == 0, "whole groups per lane");
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint r = (threadgroup_position_in_grid.y * 4 + sg) * RS + lane / L, gl = lane % L;
  const bool live = r < uint(N);
  const uint rr = live ? r : 0;
  float p[GL];
  for (uint q = 0; q < GL; ++q) {
    const uint g = gl + q * L;
    const device uint4* wp = (const device uint4*)(w + size_t(rr) * (K / 8) + 16 * g);
    uint wq[16];
    for (uint i = 0; i < 4; ++i) {
      const uint4 v = wp[i];
      wq[4 * i] = v.x;
      wq[4 * i + 1] = v.y;
      wq[4 * i + 2] = v.z;
      wq[4 * i + 3] = v.w;
    }
    const float sa = float(s[rr * G + g]), ba = float(b[rr * G + g]);
    float acc = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 4; ++t) {
      half2 v[4][4], xv[4][4];
      _Pragma("clang loop unroll(full)")
      for (uint qu = 0; qu < 4; ++qu) {
        const uint wd = wq[4 * qu + t];
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < 4; ++c)
          v[qu][c] = half2(half(fma(float((wd >> (8 * c)) & 15u), sa, ba)), half(fma(float((wd >> (8 * c + 4)) & 15u), sa, ba)));
        const uint4 u = *(const device uint4*)(x + 128 * g + 32 * qu + 8 * t);
        xv[qu][0] = as_type<half2>(u.x);
        xv[qu][1] = as_type<half2>(u.y);
        xv[qu][2] = as_type<half2>(u.z);
        xv[qu][3] = as_type<half2>(u.w);
      }
      _Pragma("clang loop unroll(full)")
      for (uint h = 0; h < 2; ++h)
        _Pragma("clang loop unroll(full)")
        for (uint jj = 0; jj < 2; ++jj)
          _Pragma("clang loop unroll(full)")
          for (uint qq = 0; qq < 2; ++qq) {
            const uint c = 2 * h + qq;
            const half2 wa = v[jj][c], wb = v[jj + 2][c], xa = xv[jj][c], xc = xv[jj + 2][c];
            const float pa = fma(float(wa.y), float(xa.y), float(wa.x) * float(xa.x));
            const float pb = fma(float(wb.y), float(xc.y), float(wb.x) * float(xc.x));
            acc = acc + (pa + pb);
          }
    }
    p[q] = acc;
  }
  const uint base = (lane / L) * L;
  float vsum = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint g = 0; g < G; ++g) vsum = vsum + simd_shuffle(p[g / L], ushort(base + g % L));
  if (live && gl == 0) y[r] = half(vsum);
