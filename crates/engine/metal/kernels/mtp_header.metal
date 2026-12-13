// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized.h (qmv_fast), gemv.h, unary_ops.h)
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
// ===== kMtpHeader
// Helpers of the MTP kernels (mtp_kernels.metal; specs in src/mtp/specs.rs). Copies of the engine_header.metal helpers
// (q4_*) with an mq_ prefix, so the MTP module does not depend on a header another module is still changing and both
// headers can share one library. Same arithmetic: MLX 0.32.5 quantized.h (qmv_fast), gemv.h, unary_ops.h.

template <typename T>
inline T mq_sigmoid(T x) {  // MLX Sigmoid (unary_ops.h)
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
// silu as the MLX reference writes it: x * sigmoid(x), two fp16 ops
inline half mq_silu(half x) {
  return x * mq_sigmoid(x);
}

constant constexpr float mq_finite_min = -3.40282346638528859811704183484516925e+38f;  // MLX Limits<float>::finite_min

// MLX load_vector<half, float, VPT, BITS> for vector m: returns sum(x), fills x_thread (4-bit: scaled by 1, 1/16,
// 1/256, 1/4096 so the nibble masks need no shifts). xf(m, i) -> half.
template <int VPT, int BITS, typename XF>
inline float mq_load_vector(XF xf, int m, int base, thread float* x_thread) {
  float sum = 0;
  if (BITS == 4) {
    for (int i = 0; i < VPT; i += 4) {
      half x0 = xf(m, base + i), x1 = xf(m, base + i + 1), x2 = xf(m, base + i + 2), x3 = xf(m, base + i + 3);
      sum += float(x0) + float(x1) + float(x2) + float(x3);
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  } else {
    for (int i = 0; i < VPT; i++) {
      half xi = xf(m, base + i);
      sum += xi;
      x_thread[i] = xi;
    }
  }
  return sum;
}

template <int VPT, int BITS>
inline float mq_qdot(const device uint8_t* w, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (VPT / 4); i++) {
      accum += (x_thread[4 * i] * (ws[i] & 0x000f) + x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
                x_thread[4 * i + 2] * (ws[i] & 0x0f00) + x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else {
    for (int i = 0; i < VPT; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

// One simdgroup of MLX qmv_fast (affine, group 128, results_per_simdgroup 4) for up to MR input vectors at once: the
// 4 output rows rows[0..3] of W (u32 [N, K * BITS / 32]) times the vectors xf(m, .) for m < nm. Every (row, vector)
// product is accumulated in exactly qmv_fast's order (per lane: blocks in order, scale * accum + sum * bias; simd_sum
// at the end), so each result is bit-identical to a separate single-row quantized_matmul; the weights are read once
// for all vectors. result[m * 4 + r] (float, simd-summed; valid for m < nm).
template <int K, int BITS, int MR, typename XF>
inline void mq_qmv_rows(const device uint32_t* w, const device half* scales, const device half* biases, XF xf, int nm,
                        const thread uint* rows, uint simd_lid, thread float* result) {
  constexpr int pack_factor = 32 / BITS;
  constexpr int bytes_per_pack = 4;
  constexpr int values_per_thread = pack_factor * 2;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K * bytes_per_pack / pack_factor;
  constexpr int in_vec_size_g = K / 128;
  const device uint8_t* ws = (const device uint8_t*)w + simd_lid * 2 * bytes_per_pack;
  const int soff = simd_lid / scale_step_per_thread;
  float x_thread[MR * values_per_thread];
  float sum[MR];
  for (int i = 0; i < MR * 4; i++) result[i] = 0;
  for (int k = 0; k < K; k += block_size) {
    for (int m = 0; m < MR; m++) {
      if (m < nm) sum[m] = mq_load_vector<values_per_thread, BITS>(xf, m, k + simd_lid * values_per_thread, x_thread + m * values_per_thread);
    }
    for (int r = 0; r < 4; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_vec_size_w + k * bytes_per_pack / pack_factor;
      float s = scales[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float b = biases[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      if (MR == 1) {
        result[r] += mq_qdot<values_per_thread, BITS>(wl, x_thread, s, b, sum[0]);
      } else {
        // the weights loaded and converted once for all rows (each row's arithmetic is mq_qdot's)
        float wf[values_per_thread];
        if (BITS == 4) {
          const device uint16_t* w16 = (const device uint16_t*)wl;
          for (int i = 0; i < values_per_thread / 4; i++) {
            uint16_t q = w16[i];
            wf[4 * i] = q & 0x000f;
            wf[4 * i + 1] = q & 0x00f0;
            wf[4 * i + 2] = q & 0x0f00;
            wf[4 * i + 3] = q & 0xf000;
          }
        } else {
          for (int i = 0; i < values_per_thread; i++) wf[i] = wl[i];
        }
        for (int m = 0; m < MR; m++) {
          if (m < nm) {
            const thread float* xt = x_thread + m * values_per_thread;
            float accum = 0;
            if (BITS == 4) {
              for (int i = 0; i < values_per_thread / 4; i++)
                accum += (xt[4 * i] * wf[4 * i] + xt[4 * i + 1] * wf[4 * i + 1] + xt[4 * i + 2] * wf[4 * i + 2] + xt[4 * i + 3] * wf[4 * i + 3]);
            } else {
              for (int i = 0; i < values_per_thread; i++) accum += xt[i] * wf[i];
            }
            result[m * 4 + r] += s * accum + sum[m] * b;
          }
        }
      }
    }
  }
  for (int i = 0; i < MR * 4; i++) result[i] = simd_sum(result[i]);
}

// mq_qmv_rows for RS output rows per simdgroup (merged decode passes: the input vectors are loaded and converted once
// per RS rows instead of 4) with vector weight loads; every (row, vector) product is accumulated exactly as in
// mq_qmv_rows (qmv_fast's order). result[m * RS + r].
template <int K, int BITS, int MR, int RS, typename XF>
inline void mq_qmv_rows_rs(const device uint32_t* w, const device half* scales, const device half* biases, XF xf,
                           int nm, const thread uint* rows, uint simd_lid, thread float* result) {
  constexpr int pack_factor = 32 / BITS;
  constexpr int bytes_per_pack = 4;
  constexpr int values_per_thread = pack_factor * 2;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K * bytes_per_pack / pack_factor;
  constexpr int in_vec_size_g = K / 128;
  const device uint8_t* ws = (const device uint8_t*)w + simd_lid * 2 * bytes_per_pack;
  const int soff = simd_lid / scale_step_per_thread;
  float x_thread[MR * values_per_thread];
  float sum[MR];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * RS; i++) result[i] = 0;
  for (int k = 0; k < K; k += block_size) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      if (m < nm) sum[m] = mq_load_vector<values_per_thread, BITS>(xf, m, k + simd_lid * values_per_thread, x_thread + m * values_per_thread);
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < RS; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_vec_size_w + k * bytes_per_pack / pack_factor;
      float s = scales[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float b = biases[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float wf[values_per_thread];
      if (BITS == 4) {
        ushort4 q4 = *((const device ushort4*)wl);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < values_per_thread / 4; i++) {
          uint16_t q = q4[i];
          wf[4 * i] = q & 0x000f;
          wf[4 * i + 1] = q & 0x00f0;
          wf[4 * i + 2] = q & 0x0f00;
          wf[4 * i + 3] = q & 0xf000;
        }
      } else {
        uchar4 q0 = *((const device uchar4*)wl), q1 = *((const device uchar4*)(wl + 4));
        for (int i = 0; i < 4; i++) { wf[i] = q0[i]; wf[4 + i] = q1[i]; }
      }
      _Pragma("clang loop unroll(full)")
      for (int m = 0; m < MR; m++) {
        if (m < nm) {
          const thread float* xt = x_thread + m * values_per_thread;
          float accum = 0;
          if (BITS == 4) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < values_per_thread / 4; i++)
              accum += (xt[4 * i] * wf[4 * i] + xt[4 * i + 1] * wf[4 * i + 1] + xt[4 * i + 2] * wf[4 * i + 2] + xt[4 * i + 3] * wf[4 * i + 3]);
          } else {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < values_per_thread; i++) accum += xt[i] * wf[i];
          }
          result[m * RS + r] += s * accum + sum[m] * b;
        }
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * RS; i++) result[i] = simd_sum(result[i]);
}

// mq_qmv_rows (8-bit, 4 output rows per simdgroup) with the input values kept as half (exact: they are fp16 values;
// converted to float at the multiply, as before): fewer registers at MR 3-4. Same arithmetic.
template <int K, int MR, typename XF>
inline void mq_qmv_rows_h(const device uint32_t* w, const device half* scales, const device half* biases, XF xf, int nm,
                          const thread uint* rows, uint simd_lid, thread float* result) {
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  const device uint8_t* ws = (const device uint8_t*)w + simd_lid * 8;
  const int soff = simd_lid / scale_step_per_thread;
  half x_thread[MR * values_per_thread];
  float sum[MR];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * 4; i++) result[i] = 0;
  for (int k = 0; k < K; k += block_size) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MR; m++) {
      if (m < nm) {
        float sm = 0;
        if (xf.contig()) {
          // contiguous input rows: two vector loads (same values)
          const device half* xp = xf.row(m) + k + simd_lid * values_per_thread;
          half4 a = *((const device half4*)xp), c = *((const device half4*)(xp + 4));
          half xv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < values_per_thread; i++) {
            sm += xv[i];
            x_thread[m * values_per_thread + i] = xv[i];
          }
        } else {
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < values_per_thread; i++) {
            half xi = xf(m, k + simd_lid * values_per_thread + i);
            sm += xi;
            x_thread[m * values_per_thread + i] = xi;
          }
        }
        sum[m] = sm;
      }
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_vec_size_w + k;
      float s = scales[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float b = biases[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      uchar4 q0 = *((const device uchar4*)wl), q1 = *((const device uchar4*)(wl + 4));
      float wf[8] = {float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]), float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])};
      _Pragma("clang loop unroll(full)")
      for (int m = 0; m < MR; m++) {
        if (m < nm) {
          float accum = 0;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < values_per_thread; i++) accum += float(x_thread[m * values_per_thread + i]) * wf[i];
          result[m * 4 + r] += s * accum + sum[m] * b;
        }
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < MR * 4; i++) result[i] = simd_sum(result[i]);
}

// mq_qmv_rows_rs (8-bit only) with the next K block's weights, scales and biases loaded before the current block is
// computed (more loads in flight per simdgroup); same arithmetic.
template <int K, int MR, int RS, typename XF>
inline void mq_qmv_rows_pf(const device uint32_t* w, const device half* scales, const device half* biases, XF xf,
                           int nm, const thread uint* rows, uint simd_lid, thread float* result) {
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 128;
  const device uint8_t* ws = (const device uint8_t*)w + simd_lid * 8;
  const int soff = simd_lid / scale_step_per_thread;
  float x_thread[MR * values_per_thread];
  float sum[MR];
  for (int i = 0; i < MR * RS; i++) result[i] = 0;
  uint2 wq[RS];
  half sq[RS], bq[RS];
  for (int r = 0; r < RS; r++) {
    wq[r] = *((const device uint2*)(ws + size_t(rows[r]) * in_vec_size_w));
    sq[r] = scales[size_t(rows[r]) * in_vec_size_g + soff];
    bq[r] = biases[size_t(rows[r]) * in_vec_size_g + soff];
  }
  for (int k = 0; k < K; k += block_size) {
    uint2 wn[RS];
    half sn[RS], bn[RS];
    if (k + block_size < K) {
      for (int r = 0; r < RS; r++) {
        wn[r] = *((const device uint2*)(ws + size_t(rows[r]) * in_vec_size_w + k + block_size));
        sn[r] = scales[size_t(rows[r]) * in_vec_size_g + soff + (k + block_size) / 128];
        bn[r] = biases[size_t(rows[r]) * in_vec_size_g + soff + (k + block_size) / 128];
      }
    }
    for (int m = 0; m < MR; m++) {
      if (m < nm) sum[m] = mq_load_vector<values_per_thread, 8>(xf, m, k + simd_lid * values_per_thread, x_thread + m * values_per_thread);
    }
    for (int r = 0; r < RS; r++) {
      float s = sq[r];
      float b = bq[r];
      uchar4 q0 = as_type<uchar4>(wq[r].x), q1 = as_type<uchar4>(wq[r].y);
      float wf[8] = {float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]), float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])};
      for (int m = 0; m < MR; m++) {
        if (m < nm) {
          const thread float* xt = x_thread + m * values_per_thread;
          float accum = 0;
          for (int i = 0; i < values_per_thread; i++) accum += xt[i] * wf[i];
          result[m * RS + r] += s * accum + sum[m] * b;
        }
      }
    }
    if (k + block_size < K) {
      for (int r = 0; r < RS; r++) {
        wq[r] = wn[r];
        sq[r] = sn[r];
        bq[r] = bn[r];
      }
    }
  }
  for (int i = 0; i < MR * RS; i++) result[i] = simd_sum(result[i]);
}

// MLX GEMVKernel::run (gemv.h, non-transposed, no axpby) for one threadgroup: y[N] = W[N, K] x with x read through
// xf(i) -> half. tgp_memory: BN * (BM SM TM + TM) floats. (copy of q4_gemv)
template <int K, int N, int BM, int BN, int SM, int SN, int TM, int TN, typename XF>
inline void mq_gemv(const device half* w, XF xf, device half* y, threadgroup float* tgp_memory, uint tgx, uint simd_gid,
                    uint simd_lid) {
  constexpr int threadsM = BM * SM;
  constexpr int threadsN = BN * SN;
  constexpr int blockM = threadsM * TM;
  constexpr int blockN = threadsN * TN;
  float result[TM] = {0};
  half inter[TN];
  float v_coeff[TN];
  const int thrM = SN != 32 ? simd_lid / SN : 0;
  const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
  const int sgN = BN != 1 ? (simd_gid % BN) : 0;
  const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
  const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
  int bm = (simdM + thrM) * TM;
  int bn = (simdN + thrN) * TN;
  int out_row = tgx * blockM + bm;
  // rows past N compute on the last TM rows and write nothing: no thread leaves before the threadgroup barrier below
  const bool live = out_row < N;
  out_row = out_row + TM <= N ? out_row : N - TM;
  const device half* mat = w + size_t(out_row) * K;
  constexpr int n_iter = K / blockN;
  constexpr int last_iter = blockN * n_iter;
  constexpr int leftover = K - last_iter;
  for (int i = 0; i < n_iter; ++i) {
    for (int tn = 0; tn < TN; tn++) v_coeff[tn] = static_cast<float>(xf(bn + tn));
    int mat_offset = 0;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
      for (int tn = 0; tn < TN; tn++) result[tm] += inter[tn] * v_coeff[tn];
      mat_offset += K;
    }
    bn += blockN;
  }
  if (leftover > 0) {
    for (int tn = 0; tn < TN; tn++) v_coeff[tn] = bn + tn < K ? static_cast<float>(xf(bn + tn)) : 0.0f;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) inter[tn] = bn + tn < K ? mat[tm * K + bn + tn] : half(0);
      for (int tn = 0; tn < TN; tn++) result[tm] += inter[tn] * v_coeff[tn];
    }
  }
  for (int tm = 0; tm < TM; tm++) {
    for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
  }
  if (BN > 1) {
    // (MLX's gemv has this barrier inside `if (thrN == 0)` with mem_none: here every thread of the threadgroup
    // reaches it and the partials are fenced; the sums and their order are unchanged)
    threadgroup float* tgp_results = tgp_memory + sgN * (blockM + TM) + bm;
    if (thrN == 0) {
      for (int tm = 0; tm < TM; tm++) tgp_results[tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thrN == 0 && sgN == 0) {
      for (int sgn = 1; sgn < BN; sgn++) {
        for (int tm = 0; tm < TM; tm++) result[tm] += tgp_results[sgn * (blockM + TM) + tm];
      }
    }
  }
  if (live && simdN == 0 && thrN == 0) {
    for (int tm = 0; tm < TM; tm++) y[out_row + tm] = static_cast<half>(result[tm]);
  }
}

// x readers
struct mq_x_rows {  // vector m = row m of a row-major [rows, XS] fp16 matrix
  const device half* x;
  int xs;
  half operator()(int m, int i) const { return x[size_t(m) * xs + i]; }
};
struct mq_x1 {  // single vector
  const device half* x;
  half operator()(int i) const { return x[i]; }
};
