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
// ===== kVQmvSplitHn
  // Hyper-connection down projection of MR bus rows (verify pass) with the RMS fused (as the decode kQmvHyperDownW: the
  // per-stream 1/rms recomputed in MLX's order by every threadgroup, hn formed on the fly) and the up projection's
  // input act = t * sigmoid(t), t = fp16(dn) / NS, written instead of dn; inv_out[m 4 + s] = 1/rms of row m stream s.
  // MLX qmv_fast per row (K blocks split over SPLIT simdgroups, added in block order): bit-identical to
  // kRms + the split-K qmv + the prologue of kMtpHyperUp. Grid (32 * SPLIT, N / 4, 1), threadgroup (32 * SPLIT, 1, 1).
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  constexpr int NB = K / block_size;
  static_assert(NB % SPLIT == 0, "K blocks must split evenly");
  threadgroup float buf[SPLIT * MR * 4 * 32];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  // the 1/rms of every row (computed in buf before buf holds partial sums), then kept in registers
  static_assert(SPLIT * MR * 4 * 32 >= 64 + MR * 4, "buf holds part and inv");
  for (int m = 0; m < MR; m++) q4_hyper_inv<SPLIT>(hx + size_t(m) * K, buf, buf + 64 + m * 4, sg, lane);
  float inv[MR * 4];
  for (int i = 0; i < MR * 4; i++) inv[i] = buf[64 + i];
  if (threadgroup_position_in_grid.y == 0 && sg == 0 && lane < 4) {
    for (int m = 0; m < MR; m++) inv_out[m * 4 + lane] = inv[m * 4 + lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row0 = threadgroup_position_in_grid.y * 4;
  const device uint8_t* ws = (const device uint8_t*)w + lane * 2 * 4;
  const int soff = lane / scale_step_per_thread;
  float acc[MR * 4];
  for (int i = 0; i < MR * 4; i++) acc[i] = 0;
  float x_thread[values_per_thread];
  for (int round = 0; round < NB / SPLIT; ++round) {
    int k = (round * SPLIT + int(sg)) * block_size;
    for (int m = 0; m < MR; m++) {
      const device half* xr = hx + size_t(m) * K;
      float sum = 0;
      for (int i = 0; i < values_per_thread; i++) {
        int c = k + lane * values_per_thread + i;
        float n = float(xr[c]) * inv[m * 4 + c / 2048];
        half xi = static_cast<half>(n * (1.0f + float(nw[c])));
        sum += xi;
        x_thread[i] = xi;
      }
      for (int r = 0; r < 4; r++) {
        uint row = row0 + r;
        const device uint8_t* wl = ws + size_t(row) * in_vec_size_w + k;
        float sc = scales[size_t(row) * in_vec_size_g + soff + k / 128];
        float bi = biases[size_t(row) * in_vec_size_g + soff + k / 128];
        float accum = 0;
        for (int i = 0; i < values_per_thread; i++) accum += x_thread[i] * wl[i];
        buf[((sg * MR + m) * 4 + r) * 32 + lane] = sc * accum + sum * bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      for (int j = 0; j < SPLIT; j++)
        for (int m = 0; m < MR; m++)
          for (int r = 0; r < 4; r++) acc[m * 4 + r] += buf[((j * MR + m) * 4 + r) * 32 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {
    for (int m = 0; m < MR; m++) {
      for (int r = 0; r < 4; r++) {
        float v = simd_sum(acc[m * 4 + r]);
        if (lane == 0) {
          half yv = static_cast<half>(v);
          half t = yv / half(4);
          act[size_t(m) * N + row0 + r] = t * q4_sigmoid(t);
        }
      }
    }
  }
// ===== kVQmvInjS
  // out_proj / o_proj of a verify pass for exactly MR rows with the hyper inject epilogue (kMtpQmv EPI 1:
  //   hx[m 4N + s N + r] = h0[m 4N + s N + r] + fp16(fp16(W x_m)[r] * inj[m 4 + s]), hx may alias h0)
  // MLX qmv_fast 8-bit per row, the K blocks split over SPLIT simdgroups and added in block order:
  // bit-identical. Grid (32 * SPLIT, N / 4, 1), threadgroup (32 * SPLIT, 1, 1).
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  constexpr int NB = K / block_size;
  static_assert(NB % SPLIT == 0, "K blocks must split evenly");
  threadgroup float buf[SPLIT * MR * 4 * 32];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint row0 = threadgroup_position_in_grid.y * 4;
  const device uint8_t* ws = (const device uint8_t*)w + lane * 2 * 4;
  const int soff = lane / scale_step_per_thread;
  float acc[MR * 4];
  for (int i = 0; i < MR * 4; i++) acc[i] = 0;
  float x_thread[values_per_thread];
  for (int round = 0; round < NB / SPLIT; ++round) {
    int k = (round * SPLIT + int(sg)) * block_size;
    for (int m = 0; m < MR; m++) {
      const device half* xr = x + size_t(m) * K;
      float sum = 0;
      for (int i = 0; i < values_per_thread; i++) {
        half xi = xr[k + lane * values_per_thread + i];
        sum += xi;
        x_thread[i] = xi;
      }
      for (int r = 0; r < 4; r++) {
        uint row = row0 + r;
        const device uint8_t* wl = ws + size_t(row) * in_vec_size_w + k;
        float sc = scales[size_t(row) * in_vec_size_g + soff + k / 128];
        float bi = biases[size_t(row) * in_vec_size_g + soff + k / 128];
        float accum = 0;
        for (int i = 0; i < values_per_thread; i++) accum += x_thread[i] * wl[i];
        buf[((sg * MR + m) * 4 + r) * 32 + lane] = sc * accum + sum * bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      for (int j = 0; j < SPLIT; j++)
        for (int m = 0; m < MR; m++)
          for (int r = 0; r < 4; r++) acc[m * 4 + r] += buf[((j * MR + m) * 4 + r) * 32 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {
    for (int m = 0; m < MR; m++) {
      for (int r = 0; r < 4; r++) {
        float v = simd_sum(acc[m * 4 + r]);
        if (lane == uint(r)) {
          half yv = static_cast<half>(v);
          size_t base = size_t(m) * 4 * N;
          for (int st = 0; st < 4; st++) {
            half p = yv * inj[m * 4 + st];  // separate statements: no fma contraction (MLX rounds the product)
            hx[base + st * N + row0 + r] = h0[base + st * N + row0 + r] + p;
          }
        }
      }
    }
  }
// ===== kVHyperUpW
  // kMtpHyperUp for exactly MR rows with the activated input act (kVQmvSplitHn) and hn formed on the fly from the bus
  // rows hx and inv (as kRms: hn = fp16(hx / rms * (1 + nw))): bit-identical. Grid (32, H, 1), threadgroup (32, NSG, 1).
  struct XF {
    const device half* a;
    half operator()(int m, int i) const { return a[m * K + i]; }
  };
  uint lane = thread_index_in_simdgroup;
  uint c = threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
  if (COMB && c == 0 && lane < NS) {
    for (int m = 0; m < MR; m++) {
      half t = bi[m * NS + lane] / half(NS);
      inj[m * NS + lane] = half(2) * mq_sigmoid(t);
    }
  }
  if (c >= H) return;
  uint rows[4];
  for (int r = 0; r < 4; r++) rows[r] = r * H + c;
  float res[MR * 4];
  mq_qmv_rows<K, 8, MR>(uw, us, ub, XF{act}, MR, rows, lane, res);
  if (lane == 0) {
    for (int m = 0; m < MR; m++) {
      const device half* hr = hx + size_t(m) * NS * H;
      half acc = 0;
      for (int r = 0; r < 4; r++) {
        float n = float(hr[r * H + c]) * inv[m * 4 + r];
        half hn = static_cast<half>(n * (1.0f + float(nw[r * H + c])));
        half p = mq_sigmoid(static_cast<half>(res[m * 4 + r])) * hn;
        acc = p + acc;
      }
      mixed[size_t(m) * H + c] = acc * half(1.0f / NS);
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
// ===== kMQmv
  // kMtpQmv (XM / EPI the same) with RS output rows per simdgroup (mq_qmv_rows_rs): the merged decode pass's INT8 /
  // 4-bit linears. Per (row, output) bit-identical with kMtpQmv / kQmv. Requires N % RS == 0.
  // Grid (32, N / RS, ceil(R / MR)), threadgroup (32, 2, 1).
  struct XF {
    bool contig() const { return XM == 0; }
    const device half* x;
    half operator()(int m, int i) const {
      if (XM == 1) return mq_silu(x[size_t(m) * 2 * K + i]) * x[size_t(m) * 2 * K + K + i];
      return x[size_t(m) * K + i];
    }
    const device half* row(int m) const { return x + size_t(m) * K; }
  };
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * RS;
  if (row0 >= N) return;
  const int m0 = threadgroup_position_in_grid.z * MR;
  const int nm = min(MR, nr[0] - m0);
  uint rows[RS];
  for (int r = 0; r < RS; r++) rows[r] = row0 + r;
  float res[MR * RS];
  const device half* xb = x + size_t(m0) * (XM == 1 ? 2 * K : K);
  if (PF && BITS == 8 && RS == 4) mq_qmv_rows_h<K, MR>(w, s, b, XF{xb}, nm, rows, lane, res);
  else if (PF && BITS == 8) mq_qmv_rows_pf<K, MR, RS>(w, s, b, XF{xb}, nm, rows, lane, res);
  else mq_qmv_rows_rs<K, BITS, MR, RS>(w, s, b, XF{xb}, nm, rows, lane, res);
  if (EPI == 1) {
    if (lane < RS) {
      uint r = rows[lane];
      for (int m = 0; m < MR; m++) {
        if (m >= nm) break;
        half yv = static_cast<half>(res[m * RS + lane]);
        size_t base = size_t(m0 + m) * 4 * N;
        for (int st = 0; st < 4; st++) {
          half p = yv * a1[(m0 + m) * 4 + st];  // separate statements: no fma contraction (MLX rounds the product)
          y[base + st * N + r] = a0[base + st * N + r] + p;
        }
      }
    }
  } else if (lane < RS) {
    for (int m = 0; m < MR; m++) {
      if (m >= nm) break;
      half yv = static_cast<half>(res[m * RS + lane]);
      if (EPI == 2) yv = yv + a0[size_t((m0 + m) / 4) * N + rows[lane]];
      y[size_t(m0 + m) * N + rows[lane]] = yv;
    }
  }
// ===== kMQmvSplitHn
  // kVQmvSplitHn with the weights of a K block loaded and converted once for the MR rows (merged decode passes;
  // same per-row arithmetic).
  // Hyper-connection down projection of MR bus rows (verify pass) with the RMS fused (as the decode kQmvHyperDownW: the
  // per-stream 1/rms recomputed in MLX's order by every threadgroup, hn formed on the fly) and the up projection's
  // input act = t * sigmoid(t), t = fp16(dn) / NS, written instead of dn; inv_out[m 4 + s] = 1/rms of row m stream s.
  // MLX qmv_fast per row (K blocks split over SPLIT simdgroups, added in block order): bit-identical to
  // kRms + the split-K qmv + the prologue of kMtpHyperUp. Grid (32 * SPLIT, N / 4, 1), threadgroup (32 * SPLIT, 1, 1).
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  constexpr int NB = K / block_size;
  static_assert(NB % SPLIT == 0, "K blocks must split evenly");
  threadgroup float buf[SPLIT * MR * 4 * 32];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  // the 1/rms of every row (computed in buf before buf holds partial sums), then kept in registers
  static_assert(SPLIT * MR * 4 * 32 >= 64 + MR * 4, "buf holds part and inv");
  _Pragma("clang loop unroll(full)")
  for (int m = 0; m < MR; m++) q4_hyper_inv<SPLIT>(hx + size_t(m) * K, buf, buf + 64 + m * 4, sg, lane);
  float inv[MR * 4];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * 4; i++) inv[i] = buf[64 + i];
  if (threadgroup_position_in_grid.y == 0 && sg == 0 && lane < 4) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) inv_out[m * 4 + lane] = inv[m * 4 + lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row0 = threadgroup_position_in_grid.y * 4;
  const device uint8_t* ws = (const device uint8_t*)w + lane * 2 * 4;
  const int soff = lane / scale_step_per_thread;
  float acc[MR * 4];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * 4; i++) acc[i] = 0;
  for (int round = 0; round < NB / SPLIT; ++round) {
    int k = (round * SPLIT + int(sg)) * block_size;
    float xm[MR * values_per_thread], sm[MR];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      const device half* xr = hx + size_t(m) * K;
      const int c0 = k + lane * values_per_thread;
      half4 a4 = *((const device half4*)(xr + c0)), c4 = *((const device half4*)(xr + c0 + 4));
      half xv[8] = {a4.x, a4.y, a4.z, a4.w, c4.x, c4.y, c4.z, c4.w};
      float sum = 0;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < values_per_thread; i++) {
        int c = c0 + i;
        float n = float(xv[i]) * inv[m * 4 + c / 2048];
        half xi = static_cast<half>(n * (1.0f + float(nw[c])));
        sum += xi;
        xm[m * values_per_thread + i] = xi;
      }
      sm[m] = sum;
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; r++) {
      uint row = row0 + r;
      const device uint8_t* wl = ws + size_t(row) * in_vec_size_w + k;
      float sc = scales[size_t(row) * in_vec_size_g + soff + k / 128];
      float bi = biases[size_t(row) * in_vec_size_g + soff + k / 128];
      uchar4 q0 = *((const device uchar4*)wl), q1 = *((const device uchar4*)(wl + 4));
      float wf[8] = {float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]), float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])};
      _Pragma("clang loop unroll(full)")
      for (int m = 0; m < MR; m++) {
        float accum = 0;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < values_per_thread; i++) accum += xm[m * values_per_thread + i] * wf[i];
        buf[((sg * MR + m) * 4 + r) * 32 + lane] = sc * accum + sm[m] * bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < SPLIT; j++)
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MR; m++)
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; r++) acc[m * 4 + r] += buf[((j * MR + m) * 4 + r) * 32 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 4; r++) {
        float v = simd_sum(acc[m * 4 + r]);
        if (lane == 0) {
          half yv = static_cast<half>(v);
          half t = yv / half(4);
          act[size_t(m) * N + row0 + r] = t * q4_sigmoid(t);
        }
      }
    }
  }
// ===== kMQmvInjS
  // kVQmvInjS with the weights of a K block loaded and converted once for the MR rows (merged decode passes; same
  // per-row arithmetic).
  // out_proj / o_proj of a verify pass for exactly MR rows with the hyper inject epilogue (kMtpQmv EPI 1:
  //   hx[m 4N + s N + r] = h0[m 4N + s N + r] + fp16(fp16(W x_m)[r] * inj[m 4 + s]), hx may alias h0)
  // MLX qmv_fast 8-bit per row, the K blocks split over SPLIT simdgroups and added in block order:
  // bit-identical. Grid (32 * SPLIT, N / 4, 1), threadgroup (32 * SPLIT, 1, 1).
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  constexpr int NB = K / block_size;
  static_assert(NB % SPLIT == 0, "K blocks must split evenly");
  threadgroup float buf[SPLIT * MR * 4 * 32];
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint row0 = threadgroup_position_in_grid.y * 4;
  const device uint8_t* ws = (const device uint8_t*)w + lane * 2 * 4;
  const int soff = lane / scale_step_per_thread;
  float acc[MR * 4];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * 4; i++) acc[i] = 0;
  for (int round = 0; round < NB / SPLIT; ++round) {
    int k = (round * SPLIT + int(sg)) * block_size;
    float xm[MR * values_per_thread], sm[MR];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      const device half* xr = x + size_t(m) * K + k + lane * values_per_thread;
      half4 a4 = *((const device half4*)xr), c4 = *((const device half4*)(xr + 4));
      half xv[8] = {a4.x, a4.y, a4.z, a4.w, c4.x, c4.y, c4.z, c4.w};
      float sum = 0;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < values_per_thread; i++) {
        half xi = xv[i];
        sum += xi;
        xm[m * values_per_thread + i] = xi;
      }
      sm[m] = sum;
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; r++) {
      uint row = row0 + r;
      const device uint8_t* wl = ws + size_t(row) * in_vec_size_w + k;
      float sc = scales[size_t(row) * in_vec_size_g + soff + k / 128];
      float bi = biases[size_t(row) * in_vec_size_g + soff + k / 128];
      uchar4 q0 = *((const device uchar4*)wl), q1 = *((const device uchar4*)(wl + 4));
      float wf[8] = {float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]), float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])};
      _Pragma("clang loop unroll(full)")
      for (int m = 0; m < MR; m++) {
        float accum = 0;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < values_per_thread; i++) accum += xm[m * values_per_thread + i] * wf[i];
        buf[((sg * MR + m) * 4 + r) * 32 + lane] = sc * accum + sm[m] * bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < SPLIT; j++)
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MR; m++)
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; r++) acc[m * 4 + r] += buf[((j * MR + m) * 4 + r) * 32 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 4; r++) {
        float v = simd_sum(acc[m * 4 + r]);
        if (lane == uint(r)) {
          half yv = static_cast<half>(v);
          size_t base = size_t(m) * 4 * N;
          for (int st = 0; st < 4; st++) {
            half p = yv * inj[m * 4 + st];  // separate statements: no fma contraction (MLX rounds the product)
            hx[base + st * N + row0 + r] = h0[base + st * N + row0 + r] + p;
          }
        }
      }
    }
  }
// ===== kMHyperUpW
  // kVHyperUpW for merged passes: the up projection through mq_qmv_rows_h (vector-loaded fp16 inputs, unrolled loops;
  // same arithmetic).
  // kMtpHyperUp for exactly MR rows with the activated input act (kVQmvSplitHn) and hn formed on the fly from the bus
  // rows hx and inv (as kRms: hn = fp16(hx / rms * (1 + nw))): bit-identical. Grid (32, H, 1), threadgroup (32, NSG, 1).
  struct XF {
    const device half* a;
    half operator()(int m, int i) const { return a[m * K + i]; }
    bool contig() const { return true; }
    const device half* row(int m) const { return a + size_t(m) * K; }
  };
  uint lane = thread_index_in_simdgroup;
  uint c = threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
  if (COMB && c == 0 && lane < NS) {
    for (int m = 0; m < MR; m++) {
      half t = bi[m * NS + lane] / half(NS);
      inj[m * NS + lane] = half(2) * mq_sigmoid(t);
    }
  }
  if (c >= H) return;
  uint rows[4];
  for (int r = 0; r < 4; r++) rows[r] = r * H + c;
  float res[MR * 4];
  mq_qmv_rows_h<K, MR>(uw, us, ub, XF{act}, MR, rows, lane, res);
  if (lane == 0) {
    for (int m = 0; m < MR; m++) {
      const device half* hr = hx + size_t(m) * NS * H;
      half acc = 0;
      for (int r = 0; r < 4; r++) {
        float n = float(hr[r * H + c]) * inv[m * 4 + r];
        half hn = static_cast<half>(n * (1.0f + float(nw[r * H + c])));
        half p = mq_sigmoid(static_cast<half>(res[m * 4 + r])) * hn;
        acc = p + acc;
      }
      mixed[size_t(m) * H + c] = acc * half(1.0f / NS);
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
