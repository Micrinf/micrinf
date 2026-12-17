// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Dense products: trellis matrix products (rotation, GEMV, multi-row, canonical order), the fp16 GEMV, the INT8
// linears of the verify passes.
//
// Trellis-coded dense tensors (src/c8.rs): an 8-bit tail-biting trellis stream per 128-value segment (3INST with the
// C8 constants), one f32 scale per row, an input rotation x' = H (signs * x) per tensor (H the unnormalized Hadamard
// of size K). y_r = scale_r * sum_c CB[state_rc] x'_c. The lm_head stage-1 copy uses the same kernels with the 4-bit
// C5 codec. Words in the rows4 order of the expert parts ([N / 4][NW][4][K / 128], kernels/trellis.metal) or rows1
// ([N][K / 128][NW], row lookups).
//
// Header (src/c8.rs `header`): the trellis codec type (kCodec) and seg_dot (kLib), the engine helpers
// (engine.metal), the codec types C8C / S1C, then kC8Header below.
//
//   kC8Mv          decode GEMV, rotation fused per threadgroup (plain / swiglu input)
//   kC8MvInject    out_proj / o_proj + hyper-connection inject
//   kC8Rot         rotation of R input rows into device memory (x', for the multi-row and prefill kernels)
//   kC8MvN         GEMV of R rows of x' (verify / merged passes / MTP), per row bit-identical with kC8Mv
//   kC8MvNInject   kC8MvN of out_proj / o_proj + the inject of kC8MvInject (multi-row)
//   kC8Can         kC8MvN / kC8MvNInject (FA 2, the canonical order) of R rows on the matrix units, bit-identical per row
//
// Every rotation is the FWHT of c8_fwht (spans 1, 2, 4, ... in f32, a + b / a - b: bit-identical with src/c8.rs
// `fwht`), the input rounded to fp16 after the sign, x' rounded to fp16. A GEMV row is the sum over its segments of
// c8_seg (template FA: the experts' fp16 blocks of 8, or f32 accumulation), lanes of a row reduced by xor shuffles.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: gemv.h (GEMVKernel) and the dot product order (kGemvF16), quantized.h (qmv_fast), gemv.h (the multi-row and INT8 kernels))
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
// ===== kC8Rot
  // x' = H (signs * x) of R input rows into xr [R][NT][K] fp16 (tensor t of NT with signs sg_ + t K): one threadgroup
  // per (tensor, row) = grid (NT * 256, R, 1), threadgroup (256, 1, 1). XF 0: x[r K + i]; 1: swiglu of gu [R][2 K];
  // 2: hn of hx [R][K] (K = 4 * 2048: rms per stream of 2048, 1/rms into inv_out [R][4]); 3: hyper act of dn [R][K].
  // The rotation of the decode kernels (c8_rotate), so x' is bit-identical with theirs.
  threadgroup half2 xs[(K / 128) * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  threadgroup float part[64];
  threadgroup float inv[4];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint t = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  const device char* sgn = (const device char*)sg_ + t * K;
  if (XF == 0) c8_rotate<K, 256>(c8_x_plain{x + size_t(r) * K}, sgn, xs, tmp, tid);
  else if (XF == 1) c8_rotate<K, 256>(c8_x_swiglu<K>{x + size_t(r) * 2 * K}, sgn, xs, tmp, tid);
  else if (XF == 2) {
    q4_hyper_inv<8>(x + size_t(r) * K, part, inv, sg, lane);
    if (t == 0 && tid < 4) inv_out[r * 4 + tid] = inv[tid];
    c8_rotate<K, 256>(q4_x_hn{x + size_t(r) * K, nw, inv}, sgn, xs, tmp, tid);
  } else c8_rotate<K, 256>(c8_x_hyper_act<4>{x + size_t(r) * K}, sgn, xs, tmp, tid);
  device half* o = xr + (size_t(r) * NT + t) * K;
  const threadgroup half* xh = (const threadgroup half*)xs;
  for (uint i = tid; i < K; i += 256) {
    uint p = i / 2;
    o[i] = xh[2 * ((p / 64) * 65 + p % 64) + (i & 1)];
  }
// ===== kC8Mv
  // y[N] = W x (decode, one input row; rows N0 .. N - 1 are a second tensor with its own signs, concatenated: qkv + z,
  // shared gate + up). XF 0: x plain; 1: x = silu(gu[0:K]) * gu[K:2K] (shared expert down). Each threadgroup rotates
  // the input with its tensor's signs, then 8 simdgroups compute RP passes of 32 / L rows (L = min(K / 128, 32) lanes
  // per row). Grid (ceil(N / RT) * 256, 1, 1), RT = 8 RP (32 / L) rows per threadgroup (N0 % RT == 0),
  // threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS;
  static_assert(N0 % RT == 0 || N0 == N, "tensor split on a threadgroup boundary");
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const device char* sgn = (const device char*)sg_ + (row0 >= N0 ? K : 0);
  if (XF == 1) c8_rotate<K, 256>(c8_x_swiglu<K>{x}, sgn, xs, tmp, tid);
  else c8_rotate<K, 256>(c8_x_plain{x}, sgn, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc = c8_pair_row_dot<CK, N0, K, FA>(w, row, live, xs, lane);
    if (live && lane % L == 0) y[row] = half(acc * sc[row]);
  }
// ===== kC8MvInject
  // out_proj / o_proj with the hyper-connection inject epilogue (as kQmvInject): y = W x, hx[s N + r] = h0[s N + r] +
  // fp16(fp16(y[r]) * inj[s]) for the NS streams (hx may alias h0). Grid / threadgroup as kC8Mv (N0 = N).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS;
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  c8_rotate<K, 256>(c8_x_plain{x}, (const device char*)sg_, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc = c8_row_dot<DenseCodec<CK>, K, FA>(w, row, live, xs, lane);
    if (live && lane % L == 0) {
      half yv = half(acc * sc[row]);
      for (uint st = 0; st < NS; ++st) {
        half p = yv * inj[st];
        hx[st * N + row] = h0[st * N + row] + p;
      }
    }
  }
// ===== kC8MvN
  // y[R][N] = W x'_r for the R rows of x' (xr [R][NT][K]: rows N0 .. N - 1 read tensor 1's x'), one weight decode for
  // all rows per segment pass; per row bit-identical with kC8Mv (any R: the same arithmetic per row). Grid /
  // threadgroup as kC8Mv.
  // CK 0: the C8 codec; 1: the lm_head stage-1 codec (S1C, 4 bits, C5 constants); else the bits per weight, a fused pair
  // of two rates: the second's shifted left by 4 (c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS, NT = N0 < N ? 2 : 1;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const uint part = row0 >= N0 ? 1 : 0;
  const uint gl = lane % L;
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc[R];
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) acc[m] = 0.0f;
    if (live) {
      if (B2 == 0 || part == 0) {
        c8_mvn_row<CC, S, L, R, FA, NT, K>(c8_row4<CC::NW, S>(w, row), gl, xr + part * K, acc);
      } else {
        using C2 = DenseCodec<B2>;
        c8_mvn_row<C2, S, L, R, FA, NT, K>(c8_row4<C2::NW, S>(w + size_t(N0) * S * CC::NW, row - N0), gl, xr + part * K, acc);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) {
      float v = acc[m];
      _Pragma("clang loop unroll(full)")
      for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
      if (live && gl == 0) y[m * N + row] = half(v * sc[row]);
    }
  }
// ===== kC8MvNInject
  // kC8MvN (one tensor, N0 = N) with the inject epilogue of kC8MvInject per row m: hx[m][s N + r] = h0[m][s N + r] +
  // fp16(fp16(y) * inj[m][s]) (hx may alias h0); per row bit-identical with kC8MvInject. Grid / threadgroup as kC8Mv.
  constexpr uint S = K / 128, L = S < 32 ? S : 32, SPL = S / L, RPS = 32 / L, RT = 8 * RP * RPS;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const uint gl = lane % L;
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc[R];
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) acc[m] = 0.0f;
    if (live) {
      const device uint* W = c8_row4<DenseCodec<CK>::NW, S>(w, row);
      _Pragma("clang loop unroll(full)")
      for (uint q = 0; q < SPL; ++q) {
        const uint g = gl + q * L;
        float a[R];
        c8_segn<DenseCodec<CK>, 4 * S, R, FA>(W + g, c8_xs_dev{(const device half2*)xr + g * 64, K / 2}, a);
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < R; ++m) acc[m] += a[m];
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) {
      float v = acc[m];
      _Pragma("clang loop unroll(full)")
      for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
      if (live && gl == 0) {
        half yv = half(v * sc[row]);
        for (uint st = 0; st < NS; ++st) {
          half p = yv * inj[m * NS + st];
          hx[(m * NS + st) * N + row] = h0[(m * NS + st) * N + row] + p;
        }
      }
    }
  }
// ===== kC8Can
  // A1: kC8MvN (EPI 0) / kC8MvNInject (EPI 1, NS streams) with FA 2 for R = nr[0] rows of x' (xr [R][NT][K], rows
  // N0 .. N - 1 read tensor 1) on the neural accelerators, every (row, output) bit-identical with the ALU kernels
  // (whatever R is). Threadgroup = 16 outputs (n0 = 16 y) x 16 rows (m0 = 16 z) with NSG = min(L, 8) simdgroups:
  // simdgroup s forms the sums of the lane groups gl = s + k NSG (k < L / NSG) as kC8MvN's lane gl does (its segments
  // g = gl + q L added in q order from 0; xcan_seg's segment sums = seg_canon's), then the butterfly steps d = L / 2 ..
  // NSG among its own lane groups; the steps d = NSG / 2 .. 1 over the NSG partials in threadgroup memory (lane gl = 0's
  // result). Output rows past N (N % 16 != 0) read row N - 1 and are not stored.
  // Grid (32 NSG, ceil(N / 16), ceil(R / 16)), threadgroup (32 NSG, 1, 1); N0 % 16 == 0.
  // (CK: the bits per weight; a fused pair of two rates: the second's shifted left by 4, see c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, L = S < 32 ? S : 32, NSG = L < 8 ? L : 8, KPS = L / NSG;
  constexpr uint NT = N0 < N ? 2 : 1;
  threadgroup float part[NSG * 256];
  const uint lane = thread_index_in_simdgroup, s = simdgroup_index_in_threadgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  const uint n0 = threadgroup_position_in_grid.y * 16, m0 = threadgroup_position_in_grid.z * 16;
  const uint nm = uint(min(16, nr[0] - int(m0)));
  const uint pt = n0 >= N0 ? 1 : 0;
  const device half* x0 = xr + size_t(m0 + min(fm, nm - 1)) * NT * K + pt * K + 32 * j;
  const device half* x1 = xr + size_t(m0 + min(fm + 8, nm - 1)) * NT * K + pt * K + 32 * j;
  float v[KPS][8];
  if (B2 == 0 || pt == 0) {
    const device uint* wa = c8_row4<CC::NW, S>(w, min(n0 + fm, uint(N) - 1));
    const device uint* wb = c8_row4<CC::NW, S>(w, min(n0 + fm + 8, uint(N) - 1));
    xcan_row_sums<CC, S, L, NSG, KPS>(wa, wb, j, s, x0, x1, &v[0][0]);
  } else {
    // the second tensor of a pair of two rates: its rows start N0 S NW words on
    using C2 = DenseCodec<B2>;
    const device uint* w2 = w + size_t(N0) * S * CC::NW;
    const device uint* wa = c8_row4<C2::NW, S>(w2, min(n0 + fm, uint(N) - 1) - N0);
    const device uint* wb = c8_row4<C2::NW, S>(w2, min(n0 + fm + 8, uint(N) - 1) - N0);
    xcan_row_sums<C2, S, L, NSG, KPS>(wa, wb, j, s, x0, x1, &v[0][0]);
  }
  _Pragma("clang loop unroll(full)")
  for (uint dd = KPS / 2; dd > 0; dd >>= 1) {
    float nv[KPS][8];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < KPS; ++k)
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) nv[k][i] = v[k][i] + v[k ^ dd][i];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < KPS; ++k)
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) v[k][i] = nv[k][i];
  }
  // destination of lane (fm, j): outputs fm, fm + 8 x rows 4 j .. 4 j + 3
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 2; ++i)
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < 4; ++q) part[s * 256 + (fm + 8 * i) * 16 + 4 * j + q] = v[0][i * 4 + q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = thread_position_in_threadgroup.x; e < 256; e += 32 * NSG) {
    const uint r = n0 + e / 16, m = m0 + e % 16;
    if (e % 16 >= nm || r >= uint(N)) continue;
    float pv[NSG];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < NSG; ++q) pv[q] = part[q * 256 + e];
    xcan_butterfly<NSG>(pv);
    const half yv = half(pv[0] * sc[r]);
    if (EPI == 0) {
      y[size_t(m) * N + r] = yv;
    } else {
      for (uint st = 0; st < NS; ++st) {
        half p = yv * inj[m * NS + st];
        y[(size_t(m) * NS + st) * N + r] = h0[(size_t(m) * NS + st) * N + r] + p;
      }
    }
  }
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
// ===== kVAddTile
  // hx[(m NS + s) H + c] += e[m H + c] (fp16 add; the fc_hidden epilogue of the MTP layer). Grid (H, R * NS, 1).
  uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;
  size_t o = size_t(r) * H + c;
  hx[o] = hx[o] + e[size_t(r / NS) * H + c];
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
