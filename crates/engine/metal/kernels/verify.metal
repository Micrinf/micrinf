// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized.h (qmv_fast), gemv.h)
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
// ===== kVDeltaStep
  // NT consecutive tokens of kernels/deltanet.metal kDeltaStep in one dispatch (speculative verify pass): token t takes
  // qkvz[t (CD + NV DV) ...], ba[t 2 NV ...], the conv window [cst rows 0..2, x_0 .. x_{t-1}][t .. t + 2] and the
  // recurrent state after token t - 1 (kept in registers: read once), and writes its output to hout[t NV DV ...],
  // its state to nst0 (t = NT - 1, may alias st: each element is read and written by the same thread) or slot t of
  // nsts, its conv state to ncst0 (t = 0) or slot t - 1 of ncsts. Per token the arithmetic is kDeltaStep's, operation
  // for operation, so every output is bit-identical to NT sequential kDeltaStep dispatches.
  // Grid (NV * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr uint KD = NK * DK, CD = 2 * KD + NV * DV, REP = NV / NK;
  constexpr uint QS = CD + NV * DV;
  uint h = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint hk = h / REP;
  threadgroup float qs[DK], ks[DK], vs[DV], os[DV];
  threadgroup float scal[4];
  float4 sreg[4];
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    sreg[i] = *((const device float4*)(st + o));
  }
  for (uint t = 0; t < NT; ++t) {
    const device half* qz = qkvz + size_t(t) * QS;
    if (tid < 2 * DK + DV) {
      uint part = tid < DK ? 0 : (tid < 2 * DK ? 1 : 2);
      uint j = part == 0 ? tid : (part == 1 ? tid - DK : tid - 2 * DK);
      uint c = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + j);
      // window element w: w < 3 -> cst row w, else x_{w - 3}
      half win[3];
      for (uint q = 0; q < 3; ++q) {
        uint w = t + q;
        win[q] = w < 3 ? cst[w * CD + c] : qkvz[size_t(w - 3) * QS + c];
      }
      half s0 = win[0], s1 = win[1], s2 = win[2], xn = qz[c];
      float acc = float(cw[c * 4 + 0]) * float(s0) + float(cw[c * 4 + 1]) * float(s1) + float(cw[c * 4 + 2]) * float(s2) +
                  float(cw[c * 4 + 3]) * float(xn);
      half co = half(acc);
      half sgm = half(1.0f / (1.0f + metal::exp(-float(co))));
      half y = co * sgm;
      if (part == 2 || h % REP == 0) {
        device half* nc = t == 0 ? ncst0 : ncsts + size_t(t - 1) * 3 * CD;
        nc[c] = s1; nc[CD + c] = s2; nc[2 * CD + c] = xn;
      }
      if (part == 0) qs[j] = float(y); else if (part == 1) ks[j] = float(y); else vs[j] = float(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      threadgroup float* tt = sg == 0 ? qs : ks;
      float v0 = tt[lane * 4], v1 = tt[lane * 4 + 1], v2 = tt[lane * 4 + 2], v3 = tt[lane * 4 + 3];
      float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      float rr = metal::precise::rsqrt(ss / float(DK) + prm[1]);
      half scl = half(sg == 0 ? prm[2] * prm[2] : prm[2]);
      tt[lane * 4] = float(half(v0 * rr) * scl);
      tt[lane * 4 + 1] = float(half(v1 * rr) * scl);
      tt[lane * 4 + 2] = float(half(v2 * rr) * scl);
      tt[lane * 4 + 3] = float(half(v3 * rr) * scl);
    } else if (sg == 2 && lane == 0) {
      const device half* bt = ba + size_t(t) * 2 * NV;
      float b = float(bt[h]), a = float(bt[NV + h]);
      scal[0] = float(half(1.0f / (1.0f + metal::exp(-b))));
      float xa = a + float(dtb[h]);
      float sp = metal::max(xa, 0.0f) + log1p(metal::exp(-metal::abs(xa)));
      scal[1] = metal::exp(-metal::exp(float(alog[h])) * sp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta = scal[0], g = scal[1];
    float4 kk = float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
    float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    // the last token's state goes to nst0 (the committed state when every token is kept: no copy), token t < NT - 1
    // to slot t of nsts
    device float* so = t == NT - 1 ? nst0 : nsts + size_t(t) * NV * DV * DK;
    for (uint i = 0; i < 4; ++i) {
      uint r = sg * 4 + i;
      size_t o = (size_t(h) * DV + r) * DK + lane * 4;
      float4 s = sreg[i];
      s *= g;
      float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
      float delta = (vs[r] - kv) * beta;
      s += kk * delta;
      float out = simd_sum(s.x * qq.x + s.y * qq.y + s.z * qq.z + s.w * qq.w);
      *((device float4*)(so + o)) = s;
      sreg[i] = s;
      if (lane == 0) os[r] = float(half(out));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float ss = 0.0f;
      for (uint i = 0; i < DV / 32; ++i) { float v = os[lane * (DV / 32) + i]; ss += v * v; }
      ss = simd_sum(ss);
      if (lane == 0) scal[2] = metal::precise::rsqrt(ss / float(DV) + prm[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < DV) {
      half hn = half(os[tid] * scal[2]);
      hn = nw[tid] * hn;
      float z = float(qz[CD + h * DV + tid]);
      hout[size_t(t) * NV * DV + h * DV + tid] = half(float(hn) * (1.0f / (1.0f + metal::exp(-z))));
    }
    // the next token rewrites qs / ks / vs / os / scal
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
// ===== kVGemvM
  // MLX gemv (gemv.h GEMVKernel, non-transposed, BN = 1 tiles) of an fp16 matrix W [N, K] for R = nr[0] input rows at
  // once: y[m N ...] = W x[m K ...]; every row's accumulation order is mq_gemv's (bit-identical to one mx::matmul of that
  // row), the weight tiles are read once per MR rows. Grid (ceil(N / (BM SM TM)) * 32, 1, BM * ceil(R / MR)) with
  // threadgroup (32, 1, BM).
  constexpr int threadsM = BM * SM;
  constexpr int threadsN = SN;
  constexpr int blockM = threadsM * TM;
  constexpr int blockN = threadsN * TN;
  uint simd_gid = simdgroup_index_in_threadgroup, simd_lid = thread_index_in_simdgroup;
  uint tgx = threadgroup_position_in_grid.x;
  const int m0 = threadgroup_position_in_grid.z * MR;
  const int nm = min(MR, nr[0] - m0);
  float result[MR][TM];
  for (int m = 0; m < MR; m++)
    for (int tm = 0; tm < TM; tm++) result[m][tm] = 0;
  half inter[TN];
  float v_coeff[MR][TN];
  const int thrM = SN != 32 ? simd_lid / SN : 0;
  const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
  const int simdM = int(SM * simd_gid);
  int bm = (simdM + thrM) * TM;
  int bn = thrN * TN;
  int out_row = tgx * blockM + bm;
  if (out_row >= N) return;
  out_row = out_row + TM <= N ? out_row : N - TM;
  const device half* mat = w + size_t(out_row) * K;
  constexpr int n_iter = K / blockN;
  static_assert(K % blockN == 0, "no leftover");
  for (int i = 0; i < n_iter; ++i) {
    for (int m = 0; m < MR; m++) {
      if (m >= nm) break;
      for (int tn = 0; tn < TN; tn++) v_coeff[m][tn] = static_cast<float>(x[size_t(m0 + m) * K + bn + tn]);
    }
    int mat_offset = 0;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
      for (int m = 0; m < MR; m++) {
        if (m >= nm) break;
        for (int tn = 0; tn < TN; tn++) result[m][tm] += inter[tn] * v_coeff[m][tn];
      }
      mat_offset += K;
    }
    bn += blockN;
  }
  for (int m = 0; m < MR; m++) {
    for (int tm = 0; tm < TM; tm++) {
      for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) result[m][tm] += simd_shuffle_down(result[m][tm], sn);
    }
  }
  if (thrN == 0) {
    for (int m = 0; m < MR; m++) {
      if (m >= nm) break;
      for (int tm = 0; tm < TM; tm++) y[size_t(m0 + m) * N + out_row + tm] = static_cast<half>(result[m][tm]);
    }
  }
// ===== kMtpKvPrep
  // K/V half of kMtpAttnPrep (MTP prefill rows through the GEMM path): per row m (threadgroup y) and KV head j
  // (threadgroup x): k = rms(kv[m][j HD ...], k_norm), RoPE at position p0[0] + m -> kc[j][pos]; v -> vc[j][pos].
  // Same arithmetic as kMtpAttnPrep's K threadgroups (KQ > 0: INT8 rows, q4_kv8_put4). Grid (NKV * 64, R, 1),
  // threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, j = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = p0[0] + int(m);
  const int prow = kv_row<LP>(pt, pos);  // physical row (paged KV)
  const device half* xr = kv + size_t(m) * 2 * NKV * HD + j * HD;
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
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(kn[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* dst = kc + (size_t(j) * CAP + prow) * HD;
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
    if (KQ != 0) k8[d] = o;
    else dst[d] = o;
  }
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
// ===== kVAddTile
  // hx[(m NS + s) H + c] += e[m H + c] (fp16 add; the fc_hidden epilogue of the MTP layer). Grid (H, R * NS, 1).
  uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;
  size_t o = size_t(r) * H + c;
  hx[o] = hx[o] + e[size_t(r / NS) * H + c];
// ===== kMGemvM
  // kVGemvM with fully unrolled row / tile loops (merged decode passes; same arithmetic).
  // MLX gemv (gemv.h GEMVKernel, non-transposed, BN = 1 tiles) of an fp16 matrix W [N, K] for R = nr[0] input rows at
  // once: y[m N ...] = W x[m K ...]; every row's accumulation order is mq_gemv's (bit-identical to one mx::matmul of that
  // row), the weight tiles are read once per MR rows. Grid (ceil(N / (BM SM TM)) * 32, 1, BM * ceil(R / MR)) with
  // threadgroup (32, 1, BM).
  constexpr int threadsM = BM * SM;
  constexpr int threadsN = SN;
  constexpr int blockM = threadsM * TM;
  constexpr int blockN = threadsN * TN;
  uint simd_gid = simdgroup_index_in_threadgroup, simd_lid = thread_index_in_simdgroup;
  uint tgx = threadgroup_position_in_grid.x;
  const int m0 = threadgroup_position_in_grid.z * MR;
  const int nm = min(MR, nr[0] - m0);
  float result[MR][TM];
  _Pragma("clang loop unroll(full)")
  for (int m = 0; m < MR; m++)
    _Pragma("clang loop unroll(full)")
    for (int tm = 0; tm < TM; tm++) result[m][tm] = 0;
  half inter[TN];
  float v_coeff[MR][TN];
  const int thrM = SN != 32 ? simd_lid / SN : 0;
  const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
  const int simdM = int(SM * simd_gid);
  int bm = (simdM + thrM) * TM;
  int bn = thrN * TN;
  int out_row = tgx * blockM + bm;
  if (out_row >= N) return;
  out_row = out_row + TM <= N ? out_row : N - TM;
  const device half* mat = w + size_t(out_row) * K;
  constexpr int n_iter = K / blockN;
  static_assert(K % blockN == 0, "no leftover");
  for (int i = 0; i < n_iter; ++i) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      if (m >= nm) break;
      _Pragma("clang loop unroll(full)")
      for (int tn = 0; tn < TN; tn++) v_coeff[m][tn] = static_cast<float>(x[size_t(m0 + m) * K + bn + tn]);
    }
    int mat_offset = 0;
    _Pragma("clang loop unroll(full)")
    for (int tm = 0; tm < TM; tm++) {
      _Pragma("clang loop unroll(full)")
      for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
      _Pragma("clang loop unroll(full)")
      for (int m = 0; m < MR; m++) {
        if (m >= nm) break;
        _Pragma("clang loop unroll(full)")
        for (int tn = 0; tn < TN; tn++) result[m][tm] += inter[tn] * v_coeff[m][tn];
      }
      mat_offset += K;
    }
    bn += blockN;
  }
  _Pragma("clang loop unroll(full)")
  for (int m = 0; m < MR; m++) {
    _Pragma("clang loop unroll(full)")
    for (int tm = 0; tm < TM; tm++) {
      for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) result[m][tm] += simd_shuffle_down(result[m][tm], sn);
    }
  }
  if (thrN == 0) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      if (m >= nm) break;
      _Pragma("clang loop unroll(full)")
      for (int tm = 0; tm < TM; tm++) y[size_t(m0 + m) * N + out_row + tm] = static_cast<half>(result[m][tm]);
    }
  }
// ===== kA1Q8
  // A1 canonical dense linear on the neural accelerators: y = W x for R = nr[0] input rows (MLX affine 8-bit g128 W:
  // u32 [N, K / 4], s / b half [N, K / 128]), every (row, output) in the same order whatever R is (1-row decode steps
  // included): weights dequantized to fp16(fma(q, s, b)), inputs fp16, matmul2d 16x16x32 (fp32 destination from 0) over
  // K in steps of 8 values per quarter (lane (fm, j) supplies bytes 128 g + 32 j + 8 t .. + 7 of its weight rows fm,
  // fm + 8 and the same inputs of tokens fm, fm + 8; tokens past R read the block's first row, their outputs are not
  // stored). SPLIT > 1 (a function of the matrix shape only): the K range in SPLIT chunks, one simdgroup each from 0,
  // the chunk partials added in chunk order from 0. ORD 1 (SPLIT 1): every 128-group's 4 ops from 0, the group partials
  // added in group order from 0 (kA1Q8A's order: its ALU twin for 1-2 rows). A threadgroup holds T = max(1, 4 / SPLIT) tiles of 16 outputs and
  // MB blocks of 16 input rows (one weight decode for all of them; MB changes no bits).
  // Input transform XM and epilogue EPI as kMtpQmv (yv = fp16(result)):
  //   XM 0  x[m K + i];  XM 1  silu(gu[m 2K + i]) * gu[m 2K + K + i]   (fp16 ops)
  //   EPI 0 y[m N + r] = yv;  1  y[m 4N + s N + r] = a0[m 4N + s N + r] + fp16(yv * a1[m 4 + s]), s < 4 (y may alias
  //   a0);  2  y[m N + r] = yv + a0[(m / 4) N + r]
  // W16: W is an fp16 matrix [N, K] (row-major; s, b unused), its values taken as they are.
  // Grid (32 SPLIT T, ceil(N / (16 T)), ceil(R / (16 MB))), threadgroup (32 SPLIT T, 1, 1); K % (128 SPLIT) == 0,
  // N % 16 == 0, MB 1 / 2 / 4.
  constexpr uint T = SPLIT >= 4 ? 1 : 4 / SPLIT;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  const uint tile = sg / SPLIT, chunk = sg % SPLIT;
  const uint n0 = (threadgroup_position_in_grid.y * T + tile) * 16;
  const bool live = n0 < uint(N);
  if (SPLIT == 1 && !live) return;
  const uint mt = threadgroup_position_in_grid.z * 16 * MB;
  const uint nb = uint(min(int(MB), (nr[0] - int(mt) + 15) / 16));
  const uint ra = live ? n0 + fm : 0, rb = live ? n0 + fm + 8 : 0;
  constexpr uint G = K / 128, XS = XM == 1 ? 2 * K : K, GC = G / SPLIT;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  using CT = decltype(op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(op.template get_left_input_cooperative_tensor<half, half, float>())>,
      metal::remove_addrspace_t<decltype(op.template get_right_input_cooperative_tensor<half, half, float>())>, float>());
  static_assert(ORD == 0 || SPLIT == 1, "group partials without a K split");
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
  // input rows of block bk: tokens fm / fm + 8 (past R: the block's first row)
  const device half* xa[MB];
  const device half* xb[MB];
  for (uint bk = 0; bk < MB; bk++) {
    const uint m0 = mt + 16 * bk;
    const uint nm = uint(max(0, min(16, nr[0] - int(m0))));
    xa[bk] = x + size_t(m0 + (fm < nm ? fm : 0)) * XS + 32 * j;
    xb[bk] = x + size_t(m0 + (fm + 8 < nm ? fm + 8 : 0)) * XS + 32 * j;
  }
  const device uchar* wa = (const device uchar*)w + size_t(ra) * K * (W16 ? 2 : 1) + 32 * j * (W16 ? 2 : 1);
  const device uchar* wb = (const device uchar*)w + size_t(rb) * K * (W16 ? 2 : 1) + 32 * j * (W16 ? 2 : 1);
  for (uint g = chunk * GC; g < (chunk + 1) * GC; g++) {
    uint4 qa0 = 0, qa1 = 0, qb0 = 0, qb1 = 0;
    float sa = 0.0f, ba = 0.0f, sb = 0.0f, bb = 0.0f;
    if (!W16) {
      qa0 = *(const device uint4*)(wa + 128 * g), qa1 = *(const device uint4*)(wa + 128 * g + 16);
      qb0 = *(const device uint4*)(wb + 128 * g), qb1 = *(const device uint4*)(wb + 128 * g + 16);
      sa = s[ra * G + g], ba = b[ra * G + g], sb = s[rb * G + g], bb = b[rb * G + g];
    }
    for (short t = 0; t < 4; t++) {
      auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
      if (W16) {
        // fp16 weights: values 128 g + 32 j + 8 t .. + 7 of rows ra / rb as they are
        const uint4 ua = *(const device uint4*)(wa + 2 * (128 * g + 8 * t));
        const uint4 ub = *(const device uint4*)(wb + 2 * (128 * g + 8 * t));
        const half4 a0 = as_type<half4>(ua.xy), a1 = as_type<half4>(ua.zw);
        const half4 b0 = as_type<half4>(ub.xy), b1 = as_type<half4>(ub.zw);
        for (short i = 0; i < 4; i++) {
          ca[i] = a0[i];
          ca[8 + i] = a1[i];
          ca[4 + i] = b0[i];
          ca[12 + i] = b1[i];
        }
      } else {
        const uint a0w = t == 0 ? qa0.x : t == 1 ? qa0.z : t == 2 ? qa1.x : qa1.z;
        const uint a1w = t == 0 ? qa0.y : t == 1 ? qa0.w : t == 2 ? qa1.y : qa1.w;
        const uint b0w = t == 0 ? qb0.x : t == 1 ? qb0.z : t == 2 ? qb1.x : qb1.z;
        const uint b1w = t == 0 ? qb0.y : t == 1 ? qb0.w : t == 2 ? qb1.y : qb1.w;
        for (short i = 0; i < 4; i++) {
          ca[i] = half(fma(float((a0w >> (8 * i)) & 255u), sa, ba));
          ca[8 + i] = half(fma(float((a1w >> (8 * i)) & 255u), sa, ba));
          ca[4 + i] = half(fma(float((b0w >> (8 * i)) & 255u), sb, bb));
          ca[12 + i] = half(fma(float((b1w >> (8 * i)) & 255u), sb, bb));
        }
      }
      const uint k = 128 * g + 8 * t;
      for (uint bk = 0; bk < MB; bk++) {
        if (bk >= nb) break;
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        const device half* pa = xa[bk];
        const device half* pb = xb[bk];
        // tokens fm + 8 exist only in blocks of 9+ rows (uniform): else they repeat tokens fm (outputs not stored)
        const bool hb = int(mt + 16 * bk + 8) < nr[0];
        half xv[16];
        if (XM == 1) {
          for (short i = 0; i < 8; i++) xv[i] = mq_silu(pa[k + i]) * pa[K + k + i];
          if (hb) {
            for (short i = 0; i < 8; i++) xv[8 + i] = mq_silu(pb[k + i]) * pb[K + k + i];
          } else {
            for (short i = 0; i < 8; i++) xv[8 + i] = xv[i];
          }
        } else {
          const half4 p0 = *(const device half4*)(pa + k), p1 = *(const device half4*)(pa + k + 4);
          const half4 q0 = hb ? *(const device half4*)(pb + k) : p0, q1 = hb ? *(const device half4*)(pb + k + 4) : p1;
          for (short i = 0; i < 4; i++) {
            xv[i] = p0[i];
            xv[4 + i] = p1[i];
            xv[8 + i] = q0[i];
            xv[12 + i] = q1[i];
          }
        }
        for (short i = 0; i < 4; i++) {
          cb[i] = xv[i];
          cb[8 + i] = xv[4 + i];
          cb[4 + i] = xv[8 + i];
          cb[12 + i] = xv[12 + i];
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
  if (SPLIT == 1) {
    // destination: outputs fm (elements 0..3), fm + 8 (4..7) x tokens 4 j .. 4 j + 3
    for (uint bk = 0; bk < MB; bk++) {
      if (bk >= nb) break;
      const uint m0 = mt + 16 * bk;
      const uint nm = uint(min(16, nr[0] - int(m0)));
      for (short i = 0; i < 2; i++) {
        const uint r = n0 + fm + 8 * i;
        for (short t = 0; t < 4; t++) {
          const uint m = 4 * j + t;
          if (m >= nm) continue;
          float acc = bk == 0 ? c0[i * 4 + t] : bk == 1 ? c1[i * 4 + t] : bk == 2 ? c2[i * 4 + t] : c3[i * 4 + t];
          if (ORD) acc = run[ORD ? bk : 0][i * 4 + t];
          a1q8_epi<N, EPI>(static_cast<half>(acc), m0 + m, r, a0, a1, y);
        }
      }
    }
    return;
  }
  // SPLIT > 1: chunk partials [tile][block][chunk][16 outputs][16 tokens], then added in chunk order from 0
  threadgroup float part[T * MB * SPLIT * 256];
  for (uint bk = 0; bk < MB; bk++) {
    if (bk >= nb) break;
    threadgroup float* p = part + ((tile * MB + bk) * SPLIT + chunk) * 256;
    for (short i = 0; i < 2; i++)
      for (short t = 0; t < 4; t++)
        p[(fm + 8 * i) * 16 + 4 * j + t] =
            bk == 0 ? c0[i * 4 + t] : bk == 1 ? c1[i * 4 + t] : bk == 2 ? c2[i * 4 + t] : c3[i * 4 + t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = thread_position_in_threadgroup.x;
  for (uint e = tid; e < T * 256 * nb; e += 32 * SPLIT * T) {
    const uint tl = e / (256 * nb), bk = (e / 256) % nb, r = (e % 256) / 16, m = e % 16;
    const uint m0 = mt + 16 * bk, n = (threadgroup_position_in_grid.y * T + tl) * 16 + r;
    if (int(m0 + m) >= nr[0] || n >= uint(N)) continue;
    const threadgroup float* p = part + (tl * MB + bk) * SPLIT * 256 + r * 16 + m;
    float v = 0.0f;
    for (uint c = 0; c < SPLIT; ++c) v = v + p[c * 256];
    a1q8_epi<N, EPI>(static_cast<half>(v), m0 + m, n, a0, a1, y);
  }
// ===== kA1Q8A
  // ALU twin of kA1Q8 (ORD 1) for NR = 1 / 2 input rows (decode steps, 2-row passes), bit for bit: per output row and
  // input row, every 128-group's sum in the NAX order (seg_canon's: quarter q = bytes 32 q .., step t, the 8 groups
  // (h, jj, qq), products fp32-exact, fl(fl(p0 + p1) + fl(p2 + p3)) added one by one from 0) with weights fp16(fma(q, s,
  // b)), then the group partials added in group order from 0. Lane = 128-group (L = min(G, 32) lanes per output row,
  // GL = G / L groups per lane at g = lane + q L), RS = 32 / L output rows per simdgroup; XM / EPI / W16 as kA1Q8.
  // Grid (128, ceil(N / (4 RS)), 1), threadgroup (128, 1, 1); K % 128 == 0.
  constexpr uint G = K / 128, L = G < 32 ? G : 32, GL = G / L, RS = 32 / L, XS = XM == 1 ? 2 * K : K;
  static_assert(G % L == 0, "whole groups per lane");
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint r = (threadgroup_position_in_grid.y * 4 + sg) * RS + lane / L, gl = lane % L;
  const bool live = r < uint(N);
  const uint rr = live ? r : 0;
  const uint nrow = uint(min(int(NR), nr[0]));
  float p[GL][NR];
  for (uint q = 0; q < GL; ++q) {
    const uint g = gl + q * L;
    const device uint4* wp = (const device uint4*)((const device uchar*)w + (size_t(rr) * K + 128 * g) * (W16 ? 2 : 1));
    uint wq[W16 ? 64 : 32];
    for (uint i = 0; i < (W16 ? 16u : 8u); ++i) {
      const uint4 v = wp[i];
      wq[4 * i] = v.x;
      wq[4 * i + 1] = v.y;
      wq[4 * i + 2] = v.z;
      wq[4 * i + 3] = v.w;
    }
    const float sa = W16 ? 0.0f : float(s[rr * G + g]), ba = W16 ? 0.0f : float(b[rr * G + g]);
    float acc[NR];
    for (uint m = 0; m < NR; ++m) acc[m] = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 4; ++t) {
      half2 v[4][4];
      _Pragma("clang loop unroll(full)")
      for (uint qu = 0; qu < 4; ++qu)
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < 4; ++c) {
          if (W16) {
            v[qu][c] = as_type<half2>(wq[16 * qu + 4 * t + c]);
          } else {
            const uint wd = wq[8 * qu + 2 * t + (c >> 1)], sh = (c & 1) * 16;
            v[qu][c] = half2(half(fma(float((wd >> sh) & 255u), sa, ba)), half(fma(float((wd >> (sh + 8)) & 255u), sa, ba)));
          }
        }
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NR; ++m) {
        const device half* xr = x + size_t(m < nrow ? m : 0) * XS + 128 * g + 8 * t;
        half2 xv[4][4];
        _Pragma("clang loop unroll(full)")
        for (uint qu = 0; qu < 4; ++qu) {
          if (XM == 1) {
            _Pragma("clang loop unroll(full)")
            for (uint c = 0; c < 4; ++c) {
              const uint k = 32 * qu + 2 * c;
              xv[qu][c] = half2(mq_silu(xr[k]) * xr[K + k], mq_silu(xr[k + 1]) * xr[K + k + 1]);
            }
          } else {
            const uint4 u = *(const device uint4*)(xr + 32 * qu);
            xv[qu][0] = as_type<half2>(u.x);
            xv[qu][1] = as_type<half2>(u.y);
            xv[qu][2] = as_type<half2>(u.z);
            xv[qu][3] = as_type<half2>(u.w);
          }
        }
        float a = acc[m];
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
              a = a + (pa + pb);
            }
        acc[m] = a;
      }
    }
    for (uint m = 0; m < NR; ++m) p[q][m] = acc[m];
  }
  // the row's group partials in group order from 0
  const uint base = (lane / L) * L;
  for (uint m = 0; m < NR; ++m) {
    float vsum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint g = 0; g < G; ++g) vsum = vsum + simd_shuffle(p[g / L][m], ushort(base + g % L));
    if (live && gl == 0 && m < nrow) a1q8_epi<N, EPI>(static_cast<half>(vsum), m, r, a0, a1, y);
  }
// ===== kA1Lib
// kA1Q8's arithmetic as a function (the A1 hyper-connection kernels): weight rows ra (fragment row fm) and rb (fm + 8)
// of an INT8 g128 matrix (row length K) times the input rows of nb <= MB blocks of 16 (block bk: xa[bk] = token fm,
// xb[bk] = token fm + 8) over the K range [k0, k1) (whole groups), matmul2d 16x16x32 from 0, one weight decode for all
// blocks; block bk's destination (rows fm, fm + 8 x tokens 4 j ..) to part[bk pstride + row * 16 + token].
// input rows as plain fp16 (A1XPlain) or as hn formed on the fly (A1XHn: fp16(x / rms * (1 + nw)), kVHnRows' values)
// kA1Q8's epilogue for output r of input row m (EPI: kMtpQmv's)
template <int N, int EPI>
inline void a1q8_epi(half yv, uint m, uint r, const device half* a0, const device half* a1, device half* y) {
  if (EPI == 1) {
    const size_t base = size_t(m) * 4 * N;
    for (int st = 0; st < 4; st++) {
      half p = yv * a1[m * 4 + st];  // separate statements: no fma contraction (MLX rounds the product)
      y[base + st * N + r] = a0[base + st * N + r] + p;
    }
  } else if (EPI == 2) {
    y[size_t(m) * N + r] = yv + a0[size_t(m / 4) * N + r];
  } else {
    y[size_t(m) * N + r] = yv;
  }
}
struct A1XPlain {
  const device half* x;
  half4 at(uint k) const { return *(const device half4*)(x + k); }
};
struct A1XHn {
  const device half* x;
  const device half* nw;
  const threadgroup float* inv;
  half4 at(uint k) const {
    half4 r;
    for (short i = 0; i < 4; i++) {
      float n = float(x[k + i]) * inv[(k + i) / 2048];
      r[i] = static_cast<half>(n * (1.0f + float(nw[k + i])));
    }
    return r;
  }
};
template <uint K, uint MB, typename XA, uint ORD = 0>
inline void a1q8_partm(const device uchar* w, const device half* s, const device half* b, uint ra, uint rb, uint j,
                       const thread XA* xa, const thread XA* xb, uint nb, uint k0, uint k1, threadgroup float* part,
                       uint pstride, uint fm, int nrows) {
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
  const device uchar* wa = w + size_t(ra) * K + 32 * j;
  const device uchar* wb = w + size_t(rb) * K + 32 * j;
  for (uint g = k0 / 128; g < k1 / 128; g++) {
    const uint4 qa0 = *(const device uint4*)(wa + 128 * g), qa1 = *(const device uint4*)(wa + 128 * g + 16);
    const uint4 qb0 = *(const device uint4*)(wb + 128 * g), qb1 = *(const device uint4*)(wb + 128 * g + 16);
    const float sa = s[ra * G + g], ba = b[ra * G + g], sb = s[rb * G + g], bb = b[rb * G + g];
    for (short t = 0; t < 4; t++) {
      const uint a0w = t == 0 ? qa0.x : t == 1 ? qa0.z : t == 2 ? qa1.x : qa1.z;
      const uint a1w = t == 0 ? qa0.y : t == 1 ? qa0.w : t == 2 ? qa1.y : qa1.w;
      const uint b0w = t == 0 ? qb0.x : t == 1 ? qb0.z : t == 2 ? qb1.x : qb1.z;
      const uint b1w = t == 0 ? qb0.y : t == 1 ? qb0.w : t == 2 ? qb1.y : qb1.w;
      auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
      for (short i = 0; i < 4; i++) {
        ca[i] = half(fma(float((a0w >> (8 * i)) & 255u), sa, ba));
        ca[8 + i] = half(fma(float((a1w >> (8 * i)) & 255u), sa, ba));
        ca[4 + i] = half(fma(float((b0w >> (8 * i)) & 255u), sb, bb));
        ca[12 + i] = half(fma(float((b1w >> (8 * i)) & 255u), sb, bb));
      }
      const uint kj = 128 * g + 8 * t + 32 * j;
      for (uint bk = 0; bk < MB; bk++) {
        if (bk >= nb) break;
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        // tokens fm + 8 exist only in blocks of 9+ rows (uniform): else they repeat tokens fm (outputs not stored)
        const bool hb = int(16 * bk + 8) < nrows;
        const half4 p0 = xa[bk].at(kj), p1 = xa[bk].at(kj + 4);
        const half4 q0 = hb ? xb[bk].at(kj) : p0, q1 = hb ? xb[bk].at(kj + 4) : p1;
        for (short i = 0; i < 4; i++) {
          cb[i] = p0[i];
          cb[8 + i] = p1[i];
          cb[4 + i] = q0[i];
          cb[12 + i] = q1[i];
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
    for (short i = 0; i < 2; i++)
      for (short t = 0; t < 4; t++) {
        float v = bk == 0 ? c0[i * 4 + t] : bk == 1 ? c1[i * 4 + t] : bk == 2 ? c2[i * 4 + t] : c3[i * 4 + t];
        if (ORD) v = run[ORD ? bk : 0][i * 4 + t];
        part[bk * pstride + (fm + 8 * i) * 16 + 4 * j + t] = v;
      }
  }
}
