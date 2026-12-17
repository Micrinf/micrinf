// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet: the decode step, the multi-row verify and tree forms, and the prefill kernels (chunked delta rule).
//
// deltanet_step: fused Gated DeltaNet decode step (S == 1): conv1d (K = 4) + silu, conv-state shift, l2norm(q, k),
// beta = sigmoid(b), g = exp(-exp(A_log) softplus(a + dt_bias)), gated delta rule on the f32 state, RMSNormGated.
//
// Prefill Gated DeltaNet (reference Model::deltanet for S > 1 tokens): deltanet_prep_prefill (conv1d + silu + q/k
// l2norm + gates), deltanet_chunk_prefill_nax (chunked delta rule = MLX gated_delta_fused_nax), deltanet_out_prefill
// (RMSNormGated). MLX-style bodies wrapped by src/prefill/kernels.rs; prefill_deltanet_ops_lib is an extra header (only
// in libraries that hold deltanet_chunk_prefill_nax: it defines macros and mlx::steel::mma / mman overloads).
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: the Gated DeltaNet step (mx::fast::gated_delta_update semantics), utils.h (log1p), gated_delta_nax_ops.h, the gated_delta_fused_nax kernel; quantized.h (qmv_fast), gemv.h (deltanet_step_verify))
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
// ===== deltanet_step

  constexpr uint KD = NK * DK, CD = 2 * KD + NV * DV, REP = NV / NK;
  uint h = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint hk = h / REP;
  threadgroup float qs[DK], ks[DK], vs[DV], os[DV];
  threadgroup float scal[4];
  // conv1d over [s0, s1, s2, x] (cross-correlation, weight [CD, 4, 1]) + silu, for this head's q, k, v channels
  if (tid < 2 * DK + DV) {
    uint part = tid < DK ? 0 : (tid < 2 * DK ? 1 : 2);
    uint j = part == 0 ? tid : (part == 1 ? tid - DK : tid - 2 * DK);
    uint c = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + j);
    half s0 = cst[c], s1 = cst[CD + c], s2 = cst[2 * CD + c], xn = qkvz[c];
    float acc = float(cw[c * 4 + 0]) * float(s0) + float(cw[c * 4 + 1]) * float(s1) + float(cw[c * 4 + 2]) * float(s2) +
                float(cw[c * 4 + 3]) * float(xn);
    half co = half(acc);
    half sgm = half(1.0f / (1.0f + metal::exp(-float(co))));
    half y = co * sgm;
    if (part == 2 || h % REP == 0) { ncst[c] = s1; ncst[CD + c] = s2; ncst[2 * CD + c] = xn; }
    if (part == 0) qs[j] = float(y); else if (part == 1) ks[j] = float(y); else vs[j] = float(y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // l2norm via rms_norm (eps reps) then the fp16 readout scales; simdgroup 0: q, 1: k, 2: beta and g
  if (sg < 2) {
    threadgroup float* t = sg == 0 ? qs : ks;
    float v0 = t[lane * 4], v1 = t[lane * 4 + 1], v2 = t[lane * 4 + 2], v3 = t[lane * 4 + 3];
    float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float rr = metal::precise::rsqrt(ss / float(DK) + prm[1]);
    half scl = half(sg == 0 ? prm[2] * prm[2] : prm[2]);
    t[lane * 4] = float(half(v0 * rr) * scl);
    t[lane * 4 + 1] = float(half(v1 * rr) * scl);
    t[lane * 4 + 2] = float(half(v2 * rr) * scl);
    t[lane * 4 + 3] = float(half(v3 * rr) * scl);
  } else if (sg == 2 && lane == 0) {
    float b = float(ba[h]), a = float(ba[NV + h]);
    scal[0] = float(half(1.0f / (1.0f + metal::exp(-b))));
    float xa = a + float(dtb[h]);
    float sp = metal::max(xa, 0.0f) + log1p(metal::exp(-metal::abs(xa)));   // MLX logaddexp(x, 0), utils.h log1p
    scal[1] = metal::exp(-metal::exp(float(alog[h])) * sp);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float beta = scal[0], g = scal[1];
  float4 kk = float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
  float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    float4 s = *((const device float4*)(st + o));
    s *= g;
    float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
    float delta = (vs[r] - kv) * beta;
    s += kk * delta;
    float out = simd_sum(s.x * qq.x + s.y * qq.y + s.z * qq.z + s.w * qq.w);
    *((device float4*)(nst + o)) = s;
    if (lane == 0) os[r] = float(half(out));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // RMSNormGated: half(rms_norm_f32(out)) * w, then * sigmoid(z) in f32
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
    float z = float(qkvz[CD + h * DV + tid]);
    hout[h * DV + tid] = half(float(hn) * (1.0f / (1.0f + metal::exp(-z))));
  }
// ===== deltanet_step_verify
  // NT consecutive tokens of kernels/deltanet.metal deltanet_step in one dispatch (speculative verify pass): token t
  // takes qkvz[t (CD + NV DV) ...], ba[t 2 NV ...], the conv window [cst rows 0..2, x_0 .. x_{t-1}][t .. t + 2] and the
  // recurrent state after token t - 1 (kept in registers: read once), and writes its output to hout[t NV DV ...],
  // its state to nst0 (t = NT - 1, may alias st: each element is read and written by the same thread) or slot t of
  // nsts, its conv state to ncst0 (t = 0) or slot t - 1 of ncsts. Per token the arithmetic is deltanet_step's,
  // operation for operation, so every output is bit-identical to NT sequential deltanet_step dispatches.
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
// ===== deltanet_step_tree
  // deltanet_step_verify (kernels/verify.metal) over the NT rows of a tree, in row order: row t takes qkvz[t ...], ba[t
  // ...], the conv window of its path (prm[12..15) of row t: a qkvz row, or -1 - w for committed conv row w of cst) and
  // the recurrent state after its parent. Per (row, head) the normalized k, v and beta, g ("tape") stay in
  // threadgroup memory and go to tape[t][h] (device, for the commit's deltanet_fold_tree); no per-row state is written.
  // A row whose parent is the previous row continues the state in registers; otherwise every thread reloads its
  // elements of the committed state st and folds the tape rows of the row's ancestors (root .. parent) with exactly
  // the update arithmetic they had, so every row's state and output are bit-identical to decode steps along its
  // path. Row t writes its conv state to slot t of ncsts. tp: the rows' int parameters (64 ints per row).
  // Trees of more than 16 rows keep the current row's tape in threadgroup slot t % 16 and fold the ancestors' from the
  // device copy (the same values). Grid (NV * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr uint KD = NK * DK, CD = 2 * KD + NV * DV, REP = NV / NK;
  constexpr uint QS = CD + NV * DV;
  constexpr uint TW = DK + DV + 2;
  uint h = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint hk = h / REP;
  constexpr uint TT = NT < 16 ? NT : 16;   // threadgroup tape slots
  threadgroup float qs[DK], tk[TT][DK], tv[TT][DV], os[DV];
  threadgroup float tb[TT][2];
  threadgroup float scal[4];
  float4 sreg[4];
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    sreg[i] = *((const device float4*)(st + o));
  }
  int held = -1;  // row whose state the registers hold (-1: the committed state)
  for (uint t = 0; t < NT; ++t) {
    const device int* p = tp + t * 64;
    const device half* qz = qkvz + size_t(t) * QS;
    if (tid < 2 * DK + DV) {
      uint part = tid < DK ? 0 : (tid < 2 * DK ? 1 : 2);
      uint j = part == 0 ? tid : (part == 1 ? tid - DK : tid - 2 * DK);
      uint c = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + j);
      half win[3];
      for (uint q = 0; q < 3; ++q) {
        int w = p[12 + q];
        win[q] = w < 0 ? cst[uint(-1 - w) * CD + c] : qkvz[size_t(w) * QS + c];
      }
      half s0 = win[0], s1 = win[1], s2 = win[2], xn = qz[c];
      float acc = float(cw[c * 4 + 0]) * float(s0) + float(cw[c * 4 + 1]) * float(s1) + float(cw[c * 4 + 2]) * float(s2) +
                  float(cw[c * 4 + 3]) * float(xn);
      half co = half(acc);
      half sgm = half(1.0f / (1.0f + metal::exp(-float(co))));
      half y = co * sgm;
      if (part == 2 || h % REP == 0) {
        device half* nc = ncsts + size_t(t) * 3 * CD;
        nc[c] = s1; nc[CD + c] = s2; nc[2 * CD + c] = xn;
      }
      if (part == 0) qs[j] = float(y); else if (part == 1) tk[t % TT][j] = float(y); else tv[t % TT][j] = float(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      threadgroup float* tt = sg == 0 ? qs : tk[t % TT];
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
      tb[t % TT][0] = float(half(1.0f / (1.0f + metal::exp(-b))));
      float xa = a + float(dtb[h]);
      float sp = metal::max(xa, 0.0f) + log1p(metal::exp(-metal::abs(xa)));
      tb[t % TT][1] = metal::exp(-metal::exp(float(alog[h])) * sp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      device float* tw = tape + (size_t(t) * NV + h) * TW;
      if (tid < DK) tw[tid] = tk[t % TT][tid];
      else if (tid < DK + DV) tw[tid] = tv[t % TT][tid - DK];
      else if (tid < DK + DV + 2) tw[tid] = tb[t % TT][tid - DK - DV];
    }
    const int par = p[10];
    if (par != held) {
      // the state after the parent: the committed state, then the tape rows of root .. parent
      const int depth = p[11];
      for (uint i = 0; i < 4; ++i) {
        uint r = sg * 4 + i;
        size_t o = (size_t(h) * DV + r) * DK + lane * 4;
        sreg[i] = *((const device float4*)(st + o));
      }
      for (int d = 0; d < depth; ++d) {
        const int a = p[24 + d];
        const device float* ta = tape + (size_t(a) * NV + h) * TW;   // trees of more than TT rows
        float beta = NT <= TT ? tb[a][0] : ta[DK + DV], g = NT <= TT ? tb[a][1] : ta[DK + DV + 1];
        // (scalar loads from the device tape: a row of TW = DK + DV + 2 floats is only 8-byte aligned)
        float4 kk = NT <= TT ? float4(tk[a][lane * 4], tk[a][lane * 4 + 1], tk[a][lane * 4 + 2], tk[a][lane * 4 + 3])
                             : float4(ta[lane * 4], ta[lane * 4 + 1], ta[lane * 4 + 2], ta[lane * 4 + 3]);
        for (uint i = 0; i < 4; ++i) {
          uint r = sg * 4 + i;
          float4 s = sreg[i];
          s *= g;
          float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
          float delta = ((NT <= TT ? tv[a][r] : ta[DK + r]) - kv) * beta;
          s += kk * delta;
          sreg[i] = s;
        }
      }
    }
    const uint ts = t % TT;
    float beta = tb[ts][0], g = tb[ts][1];
    float4 kk = float4(tk[ts][lane * 4], tk[ts][lane * 4 + 1], tk[ts][lane * 4 + 2], tk[ts][lane * 4 + 3]);
    float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    for (uint i = 0; i < 4; ++i) {
      uint r = sg * 4 + i;
      float4 s = sreg[i];
      s *= g;
      float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
      float delta = (tv[ts][r] - kv) * beta;
      s += kk * delta;
      float out = simd_sum(s.x * qq.x + s.y * qq.y + s.z * qq.z + s.w * qq.w);
      sreg[i] = s;
      if (lane == 0) os[r] = float(half(out));
    }
    held = int(t);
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
    // the next row rewrites qs / os / scal (and, past TT rows, reads this row's device tape)
    threadgroup_barrier(NT <= TT ? mem_flags::mem_threadgroup : mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
// ===== deltanet_fold_tree
  // Commit of a tree verify pass: the state after the accepted path = the committed state st with the tape rows
  // pr[1 .. 1 + pr[0]) (root first) folded in, with deltanet_step_tree's update arithmetic and thread layout
  // (bit-identical to the decode steps of the path). st is read and written in place (each element by the same thread).
  // Grid (NV * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr uint TW = DK + DV + 2;
  uint h = threadgroup_position_in_grid.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int n = pr[0];
  float4 sreg[4];
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    sreg[i] = *((const device float4*)(st + o));
  }
  for (int j = 0; j < n; ++j) {
    const device float* tw = tape + (size_t(pr[1 + j]) * NV + h) * TW;
    float beta = tw[DK + DV], g = tw[DK + DV + 1];
    float4 kk = float4(tw[lane * 4], tw[lane * 4 + 1], tw[lane * 4 + 2], tw[lane * 4 + 3]);
    for (uint i = 0; i < 4; ++i) {
      uint r = sg * 4 + i;
      float4 s = sreg[i];
      s *= g;
      float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
      float delta = (tw[DK + r] - kv) * beta;
      s += kk * delta;
      sreg[i] = s;
    }
  }
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    *((device float4*)(st + o)) = sreg[i];
  }
// ===== deltanet_prep_prefill
  // Everything between in_proj and the delta rule for S = prm[0] tokens (reference Model::deltanet, S > 1 path), one
  // threadgroup of 1024 threads per token t:
  //   co = silu(conv1d([cst; qkv], cw)) over the CD = 2 KD + NV DV channels (depthwise, K = 4, float accumulation of
  //        w0 x[t-3] + .. + w3 x[t], fp16 result; silu = x * sigmoid(x) as two fp16 MLX ops), qkv = qkvz[:, :CD]
  //   q = fp16(prm_f[1]^2) * fp16(rms_norm(q_head, eps = prm_f[0])), k = fp16(prm_f[1]) * fp16(rms_norm(k_head)):
  //        MLX rms_single_row over 128 values (32 lanes x 4), so l2norm with the dk^-0.5 readout scale folded in
  //   v = co[2 KD:]; beta = sigmoid(b) (fp16 MLX op), g = exp(-exp(A_log) * logaddexp(a + dt_bias, 0)) (float32)
  //   ncst = last 3 rows of [cst; qkv] (token t >= S - 3 writes its own row; t = 0 shifts the old rows when S < 3)
  // Inputs: qkvz half [S, QZ] (QZ = CD + NV DV), ba half [S, 2 NV] (b then a), cst half [3, CD], cw half [CD, 4],
  // alog / dtb half [NV], prm int [1] = S, prmf float [2] = {reps, inv}. Outputs q, k half [S, NK, DK], v half
  // [S, NV, DV], g, beta float [S, NV], ncst half [3, CD] (must not alias cst). Grid (S * 1024, 1, 1), tg (1024, 1, 1).
  constexpr int KD = NK * DK, CD = 2 * KD + NV * DV, QZ = CD + NV * DV;
  static_assert(DK == 128, "l2norm: 32 lanes x 4");
  threadgroup float qk[2 * KD];
  const int S = prm[0];
  const int t = threadgroup_position_in_grid.x;
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const device half* xr = qkvz + size_t(t) * QZ;
  for (int c = tid; c < CD; c += 1024) {
    half xm3 = t >= 3 ? xr[c - 3 * QZ] : cst[(t) * CD + c];
    half xm2 = t >= 2 ? xr[c - 2 * QZ] : cst[(t + 1) * CD + c];
    half xm1 = t >= 1 ? xr[c - QZ] : cst[(t + 2) * CD + c];
    half x0 = xr[c];
    float acc = float(cw[c * 4 + 0]) * float(xm3) + float(cw[c * 4 + 1]) * float(xm2) + float(cw[c * 4 + 2]) * float(xm1) +
                float(cw[c * 4 + 3]) * float(x0);
    half co = half(acc);
    half y = co * pf_sigmoid(co);
    if (c < 2 * KD) qk[c] = float(y);
    else v[size_t(t) * (NV * DV) + (c - 2 * KD)] = y;
    if (t >= S - 3) ncst[(t - (S - 3)) * CD + c] = x0;
    if (t == 0 && S < 3)
      for (int j = 0; j < 3 - S; ++j) ncst[j * CD + c] = cst[(j + S) * CD + c];
  }
  if (tid < NV) {
    const int h = tid;
    beta[t * NV + h] = float(pf_sigmoid(ba[t * 2 * NV + h]));
    float xa = float(ba[t * 2 * NV + NV + h]) + float(dtb[h]);
    float sp = metal::max(xa, 0.0f) + pf_log1p(metal::precise::exp(metal::min(xa, 0.0f) - metal::max(xa, 0.0f)));  // MLX LogAddExp
    g[t * NV + h] = metal::precise::exp(-metal::precise::exp(float(alog[h])) * sp);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  static_assert(2 * NK <= 32, "one simdgroup per q / k head");
  if (sg < 2 * NK) {
    const threadgroup float* r = qk + sg * DK + lane * 4;
    float v0 = r[0], v1 = r[1], v2 = r[2], v3 = r[3];
    float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float rr = metal::precise::rsqrt(ss / float(DK) + prmf[0]);
    bool isq = sg < NK;
    half scl = half(isq ? prmf[1] * prmf[1] : prmf[1]);
    device half* o = (isq ? q + (size_t(t) * NK + sg) * DK : k + (size_t(t) * NK + (sg - NK)) * DK) + lane * 4;
    o[0] = half(v0 * rr) * scl;
    o[1] = half(v1 * rr) * scl;
    o[2] = half(v2 * rr) * scl;
    o[3] = half(v3 * rr) * scl;
  }

// ===== deltanet_chunk_prefill_nax
  // Chunked gated delta rule over T = prm[0] tokens, chunks of C = 16, MLX's gated_delta_fused_nax
  // (gated_delta_update_nax.h, 0.32.5) verbatim minus the training-only state/chunk caches (save_state_cache false):
  // q, k half [T, Hk, Dk]; v half [T, Hv, Dv]; g, beta float [T, Hv] (g = decay in linear space); st float
  // [Hv, Dv, Dk] initial state -> nst final state (may alias st: every simdgroup reads its own 16 state rows at the
  // start and writes them at the end); y half [T, Hv, Dv].
  // Grid (32, Dv / 16, Hv), threadgroup (32, 4, 1): one simdgroup per (head, 16 value columns), sequential over chunks.
  const int T = prm[0];
  auto n = thread_position_in_grid.z;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);
  auto dv_idx = thread_position_in_grid.y * 16;
  const short sg_id = thread_position_in_threadgroup.y;
  const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = simd_lane_id >> 2;
  const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
  auto g_ = g;
  auto q_ = q + hk_idx * Dk;
  auto k_ = k + hk_idx * Dk;
  auto y_ = y + hv_idx * Dv;
  auto v_ = v + hv_idx * Dv;
  auto beta_ = beta;
  auto i_state = st + (n * Dv + dv_idx) * Dk;
  auto o_state = nst + (n * Dv + dv_idx) * Dk;

  threadgroup float gamma_all[C * 4];
  threadgroup float* gamma = gamma_all + sg_id * C;
  float beta_fm[2];

  mlx::steel::NAXTile<float, 1, Dk / 16> S_tile;
  S_tile.load(i_state, Dk);
  mlx::steel::NAXTile<float, 1, 2> K_tile, Q_tile;
  mlx::steel::NAXTile<float, 1, Dk / 16> W_tile;
  mlx::steel::NAXTile<float, 1, 1> V_tile;
  mlx::steel::NAXTile<float, 1, 1> U_tile;
  mlx::steel::NAXTile<float, 1, 1> WS_tile;
  mlx::steel::NAXTile<float, 1, 1> delta_tile;
  mlx::steel::NAXTile<float, 1, 1> tmp_tile;
  mlx::steel::NAXTile<float, 1, 1> QKt_tile;
  mlx::steel::NAXTile<float, 1, 1> out_tile;
  mlx::steel::NAXTile<float, 1, 1> Tinv_tile, P;
  mlx::steel::NAXTile<float, 1, 1> KKtK_tile, KKt_tile;
  mlx::steel::NAXTile<float, 1, 1> I_tile;
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(I_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
    AT_NAX(I_tile, _i) = (_c.x == _c.y) ? 1.0f : 0.0f;
  }
  mlx::steel::NAXTile<float, 1, 1> TMP_tile;

  auto process_chunk = [&](const short valid_rows, auto bounded_tag) __attribute__((always_inline)) {
    constexpr bool B = decltype(bounded_tag)::value;
    auto load_seq = [&](thread auto& tile, auto src, int ld) {
      if constexpr (B) {
        tile.load_rows(src, ld, valid_rows);
      } else {
        tile.load(src, ld);
      }
    };
    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)
        ? metal::fast::log(metal::max(float(g_[thread_index_in_simdgroup * Hv + hv_idx]), 1e-6))
        : 0.0f;
    auto gamma_val = simd_prefix_inclusive_sum(g_val);
    if (thread_index_in_simdgroup < C) {
      gamma[thread_index_in_simdgroup] = static_cast<float>(gamma_val);
    }
    beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
    const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
    beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;

    KKt_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Dk * Hk);
      MMA16x16x32(KKt_tile, 0, K_tile, false, 0, K_tile, true, 0);
    }
    KKtK_tile = KKt_tile;
    SCALE_TRIEQ_NAX1(KKtK_tile, beta_fm);
    SUB_NAX(Tinv_tile, I_tile, KKtK_tile);
    STEEL_PRAGMA_UNROLL
    for (int step = 0; step < 15; step++) {
      MM16x16x16(TMP_tile, 0, KKtK_tile, false, 0, Tinv_tile, false, 0);
      SUB_NAX(Tinv_tile, I_tile, TMP_tile);
    }
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < Dk / 16; nn += 2) {
      load_seq(K_tile, k_ + nn * 16, Dk * Hk);
      SCALE_BETA_NAX(K_tile, beta_fm);
      MM16x32x16(W_tile, nn, Tinv_tile, false, 0, K_tile, false, 0);
    }
    SCALE_ROW_NAX(W_tile, gamma)
    SCALE_TRI_NAX(Tinv_tile, gamma)
    load_seq(V_tile, v_ + dv_idx, Dv * Hv);
    SCALE_BETA_NAX(V_tile, beta_fm);
    MM16x16x16(U_tile, 0, Tinv_tile, false, 0, V_tile, false, 0)
    WS_tile.clear();
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < Dk / 16; kk += 2) {
      MMA16x16x32(WS_tile, 0, W_tile, false, kk, S_tile, true, kk)
    }
    SUB_NAX(delta_tile, U_tile, WS_tile)
    QKt_tile.clear();
    tmp_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(Q_tile, q_ + kk, Hk * Dk);
      load_seq(K_tile, k_ + kk, Hk * Dk);
      MMA16x16x32(QKt_tile, 0, Q_tile, false, 0, K_tile, true, 0);
      SCALE_ROW_NAX(Q_tile, gamma);
      MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, S_tile, true, kk / 16);
    }
    SCALE_TRI_NAX(QKt_tile, gamma)
    out_tile = tmp_tile;
    MMA16x16x16(out_tile, 0, QKt_tile, false, 0, delta_tile, false, 0);
    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < decltype(out_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
      if (_c.y < valid_rows) {
        y_[_c.y * Hv * Dv + dv_idx + _c.x] = static_cast<half>(AT_NAX(out_tile, _i));
      }
    }
    SCALE_NAX(S_tile, metal::fast::exp(gamma[C - 1]));
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Hk * Dk);
      SCALE2_NAX(K_tile, gamma);
      MMA16x32x16(S_tile, kk / 16, delta_tile, true, 0, K_tile, false, 0);
    }
  };

  int t = 0;
  for (; t + C <= T; t += C) {
    process_chunk(C, metal::false_type{});
    q_ += C * Hk * Dk;
    k_ += C * Hk * Dk;
    v_ += C * Hv * Dv;
    beta_ += C * Hv;
    y_ += C * Hv * Dv;
    g_ += C * Hv;
  }
  if (t < T) {
    process_chunk(short(T - t), metal::true_type{});
  }
  S_tile.store(o_state, Dk);

// ===== deltanet_out_prefill
  // RMSNormGated after the delta rule (reference Model::deltanet): h = fp16(rms_norm(float(y), eps = prmf[0])) (MLX
  // rms_single_row, 32 lanes x 4), h = nw * h (fp16), out = fp16(float(h) * sigmoid(float(z))) with z =
  // qkvz[t, CD + head * DV ...]. y half [S, NV, DV], qkvz half [S, QZ], nw half [DV], prm int [1] = S; hout half
  // [S, NV * DV]. Grid (32, NV, S), threadgroup (32, 1, 1).
  constexpr int CD = 2 * NK * DK + NV * DV, QZ = CD + NV * DV;
  static_assert(DV == 128, "32 lanes x 4");
  const uint lane = thread_index_in_simdgroup, h = threadgroup_position_in_grid.y, t = threadgroup_position_in_grid.z;
  const device half* yr = y + (size_t(t) * NV + h) * DV + lane * 4;
  float v0 = yr[0], v1 = yr[1], v2 = yr[2], v3 = yr[3];
  float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  float rr = metal::precise::rsqrt(ss / float(DV) + prmf[0]);
  const device half* zr = qkvz + size_t(t) * QZ + CD + h * DV + lane * 4;
  const device half* wr = nw + lane * 4;
  device half* o = hout + (size_t(t) * NV + h) * DV + lane * 4;
  float vv[4] = {v0, v1, v2, v3};
  for (int i = 0; i < 4; ++i) {
    half hn = wr[i] * half(vv[i] * rr);
    o[i] = half(float(hn) * pf_sigmoid(float(zr[i])));
  }

// ===== deltanet_scan_prep_prefill_nax
  // The delta rule over T = prm[0] tokens in steps of 32 on the simple tiles, part 1: what does not depend on the state.
  // Per (step c, v head h), with gamma_i = the sum of log g up to token i of the step: T'_ij = exp(gamma_i - gamma_j) X_ij,
  // X = (I + tril(beta K K^T, -1))^-1 by forward substitution (lane = column), and M_ij = exp(gamma_i - gamma_j)
  // q_i . k_j for j <= i. Tokens past T: beta 0, g 1. pre [c][Hv]: T' and M [32][32] fp16, then gamma and beta [32] f32.
  // q, k fp16 [T][Hk][Dk], read in place (whole steps of rows); g, beta float [T][Hv].
  // Grid (32, ceil(T / 32), Hv), threadgroup (32, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using Sd = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int T = prm[0], l = thread_index_in_simdgroup, h = threadgroup_position_in_grid.z;
  const int t0 = threadgroup_position_in_grid.y * 32, hk = h / (Hv / Hk);
  const bool live = t0 + l < T;
  const float gl = live ? metal::fast::log(metal::max(g[size_t(t0 + l) * Hv + h], 1e-6f)) : 0.0f;
  const float be = live ? beta[size_t(t0 + l) * Hv + h] : 0.0f;
  threadgroup float gm[32], bt[32], L[32 * 32];
  gm[l] = simd_prefix_inclusive_sum(gl);
  bt[l] = be;
  device half* out = (device half*)(pre + (size_t(t0 / 32) * Hv + h) * (1024 + 64));
  device float* tail = pre + (size_t(t0 / 32) * Hv + h) * (1024 + 64) + 1024;
  tail[l] = gm[l];
  tail[32 + l] = be;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const size_t at = (size_t(t0) * Hk + hk) * Dk;
  Tn q_((device half*)q + at, E(Dk, 32), Sd{1, Hk * Dk}), k_((device half*)k + at, E(Dk, 32), Sd{1, Hk * Dk});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using Ts = decltype(k_.template slice<64, 32>(0, 0));
  // element i of a 32 x 32 result: row 16 (i >> 4) + 8 ((i >> 2) & 1) + fr, column 16 ((i >> 3) & 1) + fc + (i & 3)
  const int fr = ((l >> 1) & 3) | ((l >> 4) << 2), fc = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  auto c = op.template get_destination_cooperative_tensor<Ts, Ts, float>();
  for (ushort i = 0; i < 32; i++) c[i] = 0.0f;
  for (int x = 0; x < Dk; x += 64) {
    auto a = k_.template slice<64, 32>(x, 0), b = k_.template slice<64, 32>(x, 0);
    op.run(a, b, c);
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++) {
    const int r = 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, n = 16 * ((i >> 3) & 1) + fc + (i & 3);
    L[r * 32 + n] = c[i] * bt[r];
    c[i] = 0.0f;
  }
  for (int x = 0; x < Dk; x += 64) {
    auto a = q_.template slice<64, 32>(x, 0), b = k_.template slice<64, 32>(x, 0);
    op.run(a, b, c);
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++) {
    const int r = 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, n = 16 * ((i >> 3) & 1) + fc + (i & 3);
    out[1024 + r * 32 + n] = n <= r ? half(c[i] * metal::fast::exp(gm[r] - gm[n])) : 0.0h;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // (the rows of L in groups of 4 values: those not yet known are 0)
  float4 X[8];
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 8; j++) X[j] = 0.0f;
  const threadgroup float4* L4 = (const threadgroup float4*)L;
  const float mine = gm[l];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++) {
    float x = i == l ? 1.0f : 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j <= i / 4; j++) x -= dot(L4[i * 8 + j], X[j]);
    X[i / 4][i % 4] = x;
    out[i * 32 + l] = i < l ? 0.0h : half(x * metal::fast::exp(gm[i] - mine));
  }
// ===== deltanet_scan_prefill_nax
  // Part 2 (deltanet_scan_prep_prefill_nax): threadgroup (w, h) walks the steps of v head h for its value columns 32 w ..; simdgroup sg holds
  // the state's key columns 32 sg .. [32][32] in registers (f32, the result of its running product). Per step:
  // D = T' (beta (V - exp(gamma) K S^T)), y = exp(gamma) Q S^T + M D, S = exp(gamma_31) S + (exp(gamma_31 - gamma) D)^T
  // K, with the state rounded to fp16 where it is an operand. v, y fp16 [T][Hv][Dv]; st -> nst float [Hv][Dv][Dk] (may alias).
  // Grid (128 Dv / 32, Hv, 1), threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using Sd = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  using Tg = metal::tensor<threadgroup half, E, metal::tensor_inline>;
  static_assert(Dk == 128, "4 simdgroups x 32 key columns");
  const int T = prm[0], l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int w = threadgroup_position_in_grid.x * 32, h = threadgroup_position_in_grid.y, hk = h / (Hv / Hk);
  const int fr = ((l >> 1) & 3) | ((l >> 4) << 2), fc = 4 * ((l & 1) | (((l >> 3) & 1) << 1));
  threadgroup half Sh[32 * Dk], R[32 * 32], D[32 * 32], Dt[32 * 32];
  constexpr auto d1 = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d2 = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d1, metal::execution_simdgroup> o1;
  mpp::tensor_ops::matmul2d<d2, metal::execution_simdgroup> o2;
  Tg s_(Sh, E(Dk, 32), Sd{1, Dk}), r_(R, E(32, 32), Sd{1, 32});
  Tg dl(D, E(32, 32), Sd{1, 32}), dt(Dt, E(32, 32), Sd{1, 32});
  Tn k0((device half*)k, E(Dk, 32), Sd{1, Hk * Dk});
  using Ks = decltype(k0.template slice<64, 32>(0, 0));
  using Kt = decltype(k0.template slice<32, 32>(0, 0));
  using Ss = decltype(s_.template slice<64, 32>(0, 0));
  using Dd = decltype(dt.template slice<32, 32>(0, 0));
  auto S = o2.template get_destination_cooperative_tensor<Dd, Kt, float>();
  auto P = o1.template get_destination_cooperative_tensor<Ks, Ss, float>();
  auto C = o2.template get_destination_cooperative_tensor<Kt, Dd, float>();
  const device float* st0 = st + (size_t(h) * Dv + w) * Dk + sg * 32;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++)
    S[i] = st0[(16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr) * Dk + 16 * ((i >> 3) & 1) + fc + (i & 3)];
  for (int t0 = 0; t0 < T; t0 += 32) {
    const device float* pr = pre + (size_t(t0 / 32) * Hv + h) * (1024 + 64);
    const device float* gm = pr + 1024;
    const device float* bt = gm + 32;
    const size_t at = (size_t(t0) * Hk + hk) * Dk;
    const size_t vy = (size_t(t0) * Hv + h) * Dv + w;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 32; i++)
      Sh[(16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr) * Dk + sg * 32 + 16 * ((i >> 3) & 1) + fc + (i & 3)] = half(S[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      Tn x_((sg == 0 ? (device half*)k : (device half*)q) + at, E(Dk, 32), Sd{1, Hk * Dk});
      for (ushort i = 0; i < 32; i++) P[i] = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int x = 0; x < Dk; x += 64) {
        auto a = x_.template slice<64, 32>(x, 0);
        auto b = s_.template slice<64, 32>(x, 0);
        o1.run(a, b, P);
      }
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < 32; i++) {
        const int r = 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, n = 16 * ((i >> 3) & 1) + fc + (i & 3);
        P[i] *= metal::fast::exp(gm[r]);
        if (sg == 0) R[r * 32 + n] = t0 + r < T ? half(bt[r] * (float(v[vy + size_t(r) * Hv * Dv + n]) - P[i])) : 0.0h;
      }
    }
    if (sg == 0) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      Tn t_((device half*)pr, E(32, 32), Sd{1, 32});
      for (ushort i = 0; i < 32; i++) C[i] = 0.0f;
      auto a = t_.template slice<32, 32>(0, 0);
      auto b = r_.template slice<32, 32>(0, 0);
      o2.run(a, b, C);
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < 32; i++) {
        const int r = 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, n = 16 * ((i >> 3) & 1) + fc + (i & 3);
        D[r * 32 + n] = half(C[i]);
        Dt[n * 32 + r] = half(C[i] * metal::fast::exp(gm[31] - gm[r]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1) {
      Tn m_((device half*)pr + 1024, E(32, 32), Sd{1, 32});
      for (ushort i = 0; i < 32; i++) C[i] = P[i];
      auto a = m_.template slice<32, 32>(0, 0);
      auto b = dl.template slice<32, 32>(0, 0);
      o2.run(a, b, C);
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < 32; i++) {
        const int r = 16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr, n = 16 * ((i >> 3) & 1) + fc + (i & 3);
        if (t0 + r < T) y[vy + size_t(r) * Hv * Dv + n] = half(C[i]);
      }
    }
    const float all = metal::fast::exp(gm[31]);
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 32; i++) S[i] *= all;
    Tn k_((device half*)k + at, E(Dk, 32), Sd{1, Hk * Dk});
    auto a = dt.template slice<32, 32>(0, 0);
    auto b = k_.template slice<32, 32>(sg * 32, 0);
    o2.run(a, b, S);
  }
  device float* o = nst + (size_t(h) * Dv + w) * Dk + sg * 32;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 32; i++)
    o[(16 * (i >> 4) + 8 * ((i >> 2) & 1) + fr) * Dk + 16 * ((i >> 3) & 1) + fc + (i & 3)] = S[i];
