// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// kDeltaStep reproduces the MLX op sequence of a Gated DeltaNet decode step (mx::fast::gated_delta_update
// semantics) and uses MLX's log1p formulation (mlx/backend/metal/kernels/utils.h). Those portions are derived
// from Apple MLX, which is distributed under the following license:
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
// kDeltaStep: fused Gated DeltaNet decode step (S == 1): conv1d (K = 4) + silu, conv-state shift, l2norm(q, k),
// beta = sigmoid(b), g = exp(-exp(A_log) softplus(a + dt_bias)), gated delta rule on the f32 state, RMSNormGated.
//
// Kernel sections: each `// ===== kName` line starts the body of constant kName (the text up to the next marker,
// byte for byte; see build.rs). Nothing between two markers may be edited without changing that kernel.
// ===== kDeltaStep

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
