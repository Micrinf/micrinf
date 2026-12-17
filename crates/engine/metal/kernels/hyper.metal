// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Hyper connections, RMSNorm, embedding and per-layer embedding (PLE): decode, tree and prefill forms.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: rms_norm.metal (rms_single_row), gemv.h (GEMVKernel; hyper_inject_matvec), reduction orders, quantized.h (affine_dequantize), softmax.h)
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
// ===== hyper_rms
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
// ===== hyper_embed
  // residual bus of a new token: hx[s * H + i] = row[i] for the NS hyper-connection streams. Grid (H, 1, 1).
  uint i = thread_position_in_grid.x;
  half v = row[i];
  for (int s = 0; s < NS; s++) hx[s * H + i] = v;
// ===== hyper_inject_matvec
  // dense_fp16_matvec on hn = rms(hx, hc_norm, group 2048) computed on the fly (block_inject of a hyper-connection):
  // the 1/rms of the 4 streams are recomputed by this threadgroup in MLX's reduction order (q4_hyper_inv), so the
  // result is bit-identical to hyper_rms followed by dense_fp16_matvec. Grid / threadgroup as dense_fp16_matvec (BN *
  // BM simdgroups); RZ as dense_fp16_matvec (hx rows of K).
  if (RZ) {
    hx += size_t(threadgroup_position_in_grid.z) * K;
    y += size_t(threadgroup_position_in_grid.z) * N;
  }
  constexpr int blockM = BM * SM * TM;
  threadgroup float tgp_memory[BN > 1 ? BN * (blockM + TM) : 1];
  threadgroup float part[64];
  threadgroup float inv[4];
  q4_hyper_inv<BN * BM>(hx, part, inv, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  q4_gemv<K, N, BM, BN, SM, SN, TM, TN>(w, q4_x_hn{hx, nw, inv}, y, tgp_memory, threadgroup_position_in_grid.x,
                                        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
// ===== hyper_down_rotate
  // x' of a hyper-connection's down projection for R rows: the 8192-point FWHT of signs * hn (hn = rms(hx) per stream of 2048)
  // into xr [R][8192] fp16, 1 / rms into inv_out [R][4]. The spans across the streams come first (f32, every thread has
  // the 4 streams' values at its 8 places), so threadgroup (a, r) then makes the 2048 values of part a of row r
  // alone, with the spans inside a stream. Grid (4 * 256, R, 1), threadgroup (256, 1, 1).
  threadgroup float part[64];
  threadgroup float inv[4];
  threadgroup float tmp[M_H];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint a = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  const device half* x = hx + size_t(r) * M_HC;
  q4_hyper_inv<8>(x, part, inv, sg, lane);
  if (a == 0 && tid < 4) inv_out[r * 4 + tid] = inv[tid];
  const q4_x_hn xf{x, nw, inv};
  const device char* sgn = (const device char*)sg_;
  float v[8];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 8; ++j) {
    const uint b = tid * 8 + j;
    float h[4];
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < M_NS; ++s) h[s] = float(half(xf(s * M_H + b))) * float(sgn[s * M_H + b]);
    const float u0 = (a & 1) ? h[0] - h[1] : h[0] + h[1], u1 = (a & 1) ? h[2] - h[3] : h[2] + h[3];
    v[j] = (a & 2) ? u0 - u1 : u0 + u1;
  }
  c8_fwht<M_H, 256>(v, tmp, tid);
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 8; ++j) xr[size_t(r) * M_HC + a * M_H + tid * 8 + j] = half(v[j]);
// ===== hyper_up_mix
  // hyper-connection up + mix (as kQmvHyperUp) for one token: the GEMV input w = t * sigmoid(t), t = dn / NS (K = 256
  // values, rotated per threadgroup); up = W w with the NS rows s H + c of channel c in one simdgroup; mixed[c] =
  // mean_s(sigmoid(fp16(up[s H + c])) * hn[s H + c]) (fp16 products, fp16 sum from 0 in stream order, * 1 / NS) with
  // hn = fp16(hx / rms * (1 + nw)) from inv (hyper_down_rotate's 1/rms); COMB: inj[s] = 2 sigmoid(bi[s] / NS).
  // A simdgroup: 32 / L rows = 32 / (L NS) channels; a threadgroup 8 RP simdgroup passes. Grid (ceil(H / CT) * 256, 1,
  // 1), CT = 8 RP 32 / (L NS) channels per threadgroup, threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, CPS = RPS / NS, CT = 8 * RP * CPS;
  static_assert(CPS * NS == RPS, "whole channels per simdgroup");
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  if (COMB && threadgroup_position_in_grid.x == 0 && tid < NS) {
    half t = bi[tid] / half(NS);
    inj[tid] = half(2) * q4_sigmoid(t);
  }
  c8_rotate<K, 256>(c8_x_hyper_act<NS>{dn}, (const device char*)sg_, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    // simdgroup row j = lane / L: channel c = c0 + j / NS, stream s = j % NS, weight row s H + c
    const uint j = lane / L, s = j % NS;
    const uint c = (threadgroup_position_in_grid.x * 8 * RP + pass * 8 + sg) * CPS + j / NS;
    const bool live = c < H;
    const uint row = s * H + c;
    float acc = c8_row_dot<DenseCodec<CK>, K, FA>(w, row, live, xs, lane);
    half p = 0;
    if (live) {
      float n = float(hx[row]) * inv[s];
      half hn = static_cast<half>(n * (1.0f + float(nw[row])));
      p = q4_sigmoid(static_cast<half>(acc * sc[row])) * hn;
    }
    // stream s's product sits on lane (j0 + s) L of the channel's first row j0 = j - s: sum in stream order
    half a = 0;
    for (uint t = 0; t < NS; ++t) {
      half q = simd_shuffle(p, ushort((j - s + t) * L));
      a = q + a;
    }
    if (live && s == 0 && lane % L == 0) mixed[c] = a * half(1.0f / NS);
  }
// ===== hyper_mix_rows
  // The mix of hyper_up_mix for R rows from up = dense_trellis_matvec_rows of the hyper up tensor (fp16 [R][NS H]):
  // mixed[m][c] = mean_s(sigmoid(up[m][s H + c]) * hn), hn = fp16(hx[m][s H + c] * inv[m][s] * (1 + nw[s H + c]));
  // COMB: inj[m][s] = 2 sigmoid(bi[m][s] / NS). Per row bit-identical with hyper_up_mix. Grid (H, R, 1), threadgroup
  // (256, 1, 1).
  const uint c = thread_position_in_grid.x, m = thread_position_in_grid.y;
  if (COMB && c < NS) {
    half t = bi[m * NS + c] / half(NS);
    inj[m * NS + c] = half(2) * q4_sigmoid(t);
  }
  half a = 0;
  for (uint s = 0; s < NS; ++s) {
    const uint row = s * H + c;
    float n = float(hx[m * NS * H + row]) * inv[m * 4 + s];
    half hn = static_cast<half>(n * (1.0f + float(nw[row])));
    half p = q4_sigmoid(up[m * NS * H + row]) * hn;
    a = p + a;
  }
  mixed[m * H + c] = a * half(1.0f / NS);
// ===== hyper_ple_gate
  // PLE gate (reference Model::ple), one threadgroup of 512 per stream s:
  //   g = sum(f32(kn) * f32(qn)) over the stream (MLX row_reduce_looped: 4 values per thread from 0, simd sums)
  //   g = g / sqrt(H); g = sqrt(max(|g|, 1e-6)) * sign(g); gv[s H + i] = fp16(sigmoid(g) * f32(val[i]))   (float32)
  // sq[0] = sqrt(float(H)) as the reference computes it. Grid (NS * 512, 1, 1), threadgroup (512, 1, 1).
  threadgroup float shared_vals[32];
  threadgroup float gsh[1];
  uint s = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sgid = simdgroup_index_in_threadgroup;
  const device half* a = kn + s * H + lid * 4;
  const device half* c = qn + s * H + lid * 4;
  float t = 0;
  for (int i = 0; i < 4; i++) {
    float p = float(a[i]) * float(c[i]);
    t = p + t;
  }
  float total = 0;
  total = total + t;
  total = simd_sum(total);
  if (lane == 0) shared_vals[sgid] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vals = lid < 16 ? shared_vals[lid] : 0;
  total = simd_sum(vals);
  if (lid == 0) {
    float g = total / sq[0];
    float m = metal::max(metal::abs(g), 1e-6f);
    g = metal::precise::sqrt(m) * q4_sign(g);
    gsh[0] = q4_sigmoid(g);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sgm = gsh[0];
  for (uint i = lid; i < H; i += 512) gv[s * H + i] = static_cast<half>(sgm * float(val[i]));
// ===== hyper_ple_conv
  // PLE short convolution + residual (reference Model::ple, ngram 3, kernel 4): with cin = [state (L = 9 rows), gvn],
  //   cv[c] = fp16(sum_j w[c, j] cin[3 j][c]) (float), out = gv + silu(cv), hx[c] = h0[c] + out (fp16 ops; hx may alias h0);
  //   new state = cin[1..10). Grid (HC, 1, 1).
  uint c = thread_position_in_grid.x;
  half r0 = st[c], r3 = st[3 * HC + c], r6 = st[6 * HC + c], r9 = gvn[c];
  float acc = float(cw[c * 4 + 0]) * float(r0);
  acc = acc + float(cw[c * 4 + 1]) * float(r3);
  acc = acc + float(cw[c * 4 + 2]) * float(r6);
  acc = acc + float(cw[c * 4 + 3]) * float(r9);
  half cv = static_cast<half>(acc);
  half o = gv[c] + q4_silu(cv);
  hx[c] = h0[c] + o;
  for (int i = 0; i < 8; i++) nst[i * HC + c] = st[(i + 1) * HC + c];
  nst[8 * HC + c] = r9;
// ===== hyper_ple_conv_tree
  // hyper_ple_conv (kernels/misc.metal) of a tree row: the input state is the parent's output state (scr slot prm[10])
  // or, for the root, the committed one; the output state goes to the row's own slot. Grid (HC, 1, 1).
  uint c = thread_position_in_grid.x;
  const int par = prm[10];
  const device half* st = par < 0 ? root : scr + size_t(par) * 9 * HC;
  half r0 = st[c], r3 = st[3 * HC + c], r6 = st[6 * HC + c], r9 = gvn[c];
  float acc = float(cw[c * 4 + 0]) * float(r0);
  acc = acc + float(cw[c * 4 + 1]) * float(r3);
  acc = acc + float(cw[c * 4 + 2]) * float(r6);
  acc = acc + float(cw[c * 4 + 3]) * float(r9);
  half cv = static_cast<half>(acc);
  half o = gv[c] + q4_silu(cv);
  hx[c] = h0[c] + o;
  for (int i = 0; i < 8; i++) nst[i * HC + c] = st[(i + 1) * HC + c];
  nst[8 * HC + c] = r9;
// ===== hyper_act_prefill
  // Hyper-connection mixing weights input (reference Model::hyper): a = silu(dn / NS) = t * sigmoid(t), t = dn / NS (fp16
  // ops). dn, a half [S, D]. Grid (D, S, 1).
  uint i = thread_position_in_grid.y * D + thread_position_in_grid.x;
  half t = dn[i] / half(NS);
  a[i] = t * q4_sigmoid(t);

// ===== hyper_mix_prefill
  // mixed[s, c] = mean_r(sigmoid(up[s, r H + c]) * hn[s, r H + c]) (fp16 products, fp16 sum from 0 in stream order, then
  // * fp16(1 / NS): MLX mean), as kQmvHyperUp per row. COMB: inj[s, r] = 2 * sigmoid(bi[s, r] / NS) (fp16 ops).
  // up, hn half [S, NS H], bi half [S, NS], mixed half [S, H], inj half [S, NS]. Grid (H, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const device half* u = up + size_t(s) * NS * H + c;
  const device half* h = hn + size_t(s) * NS * H + c;
  half acc = 0;
  for (int r = 0; r < NS; r++) {
    half p = q4_sigmoid(u[r * H]) * h[r * H];
    acc = p + acc;
  }
  mixed[size_t(s) * H + c] = acc * half(1.0f / NS);
  if (COMB && c < NS) {
    half t = bi[s * NS + c] / half(NS);
    inj[s * NS + c] = half(2) * q4_sigmoid(t);
  }

// ===== hyper_inject_rms_prefill
  // kPfInject followed by hyper_rms of the next hyper-connection (pf_rms AXIS = XS = YS = H, WR = NS) in one pass: row
  // = (token s, stream r): hx[s, r H + c] = hx + fp16(y[s, c] * inj[s, r]) (fp16 ops), written back, and hn =
  // Model::rms of the new row with weight w[r H ..] (hyper_rms arithmetic and reduction order: 4 values per thread,
  // simd_sum, 16 simdgroups). y half [S, H], inj half [S, NS], hx half [S, NS H] in place, w half [NS H], hn half [S,
  // NS H]. Grid (512 * S * NS, 1, 1), threadgroup (512, 1, 1).
  constexpr int NR = 4;
  static_assert(H == 512 * NR, "512 threads x 4 values");
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  const uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
  const uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const uint s = row / NS, r = row % NS;
  float acc = 0;
  float thread_x[NR];
  device half* xr = hx + size_t(row) * H + lid * NR;
  const device half* yr = y + size_t(s) * H + lid * NR;
  const half iv = inj[s * NS + r];
  for (int i = 0; i < NR; i++) {
    half p = yr[i] * iv;
    half nv = xr[i] + p;
    xr[i] = nv;
    thread_x[i] = nv;
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) local_inv_mean[0] = metal::precise::rsqrt(acc / H + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device half* wr = w + r * H + lid * NR;
  device half* hr = hn + size_t(row) * H + lid * NR;
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * local_inv_mean[0];
    hr[i] = static_cast<half>(n * (1.0f + float(wr[i])));
  }

// ===== hyper_ple_gate_prefill
  // PLE gate (reference Model::ple) for row s, stream r: hyper_ple_gate per row (MLX row reduce of 2048 float products
  // by 512 threads: row_reduce_simple / looped have the same per-row order). kn, qn half [S, NS H], val half [S, H], sq
  // float [1] = sqrt(H); gv half [S, NS H]. Grid (NS * 512, S, 1), threadgroup (512, 1, 1).
  threadgroup float shared_vals[32];
  threadgroup float gsh[1];
  uint r = threadgroup_position_in_grid.x, s = threadgroup_position_in_grid.y, lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sgid = simdgroup_index_in_threadgroup;
  size_t ro = (size_t(s) * NS + r) * H;
  const device half* a = kn + ro + lid * 4;
  const device half* c = qn + ro + lid * 4;
  float t = 0;
  for (int i = 0; i < 4; i++) {
    float p = float(a[i]) * float(c[i]);
    t = p + t;
  }
  float total = 0;
  total = total + t;
  total = simd_sum(total);
  if (lane == 0) shared_vals[sgid] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vals = lid < 16 ? shared_vals[lid] : 0;
  total = simd_sum(vals);
  if (lid == 0) {
    float g = total / sq[0];
    float m = metal::max(metal::abs(g), 1e-6f);
    g = metal::precise::sqrt(m) * q4_sign(g);
    gsh[0] = q4_sigmoid(g);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sgm = gsh[0];
  for (uint i = lid; i < H; i += 512) gv[ro + i] = static_cast<half>(sgm * float(val[size_t(s) * H + i]));

// ===== hyper_ple_conv_prefill
  // PLE short convolution + residual for S rows (hyper_ple_conv per row; reference Model::ple, ngram 3, kernel 4): cin = [st (9
  // rows); gvn (S rows)], cv[s, c] = fp16(sum_j w[c, j] cin[s + 3 j][c]) (float, j order), hx[s, c] += gv[s, c] +
  // silu(cv) (fp16 ops); nst = the last 9 rows of cin (must not alias st). Grid (HC, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const int S = prm[0];
  auto at = [&](int i) -> half { return i < 9 ? st[size_t(i) * HC + c] : gvn[size_t(i - 9) * HC + c]; };
  half r0 = at(s), r3 = at(s + 3), r6 = at(s + 6), r9 = at(s + 9);
  float acc = float(cw[c * 4 + 0]) * float(r0);
  acc = acc + float(cw[c * 4 + 1]) * float(r3);
  acc = acc + float(cw[c * 4 + 2]) * float(r6);
  acc = acc + float(cw[c * 4 + 3]) * float(r9);
  half cv = static_cast<half>(acc);
  size_t o = size_t(s) * HC + c;
  half ov = gv[o] + q4_silu(cv);
  hx[o] = hx[o] + ov;
  if (int(s) < 9) {
    for (int j = s; j < 9; j += S) nst[size_t(j) * HC + c] = at(S + j);
  }

// ===== hyper_row_copy_prefill
  // dst[i] = src[row * N + i] for row = prm[0] (the last row's lm_head input). Grid (N, 1, 1).
  uint i = thread_position_in_grid.x;
  dst[i] = srcm[size_t(prm[0]) * N + i];

