// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Kernels of the MTP draft head: its helpers, norm, GEMV, attention, router, combine, argmax, KV prep.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized.h (qmv_fast, affine_quantize, affine_dequantize), gemv.h, unary_ops.h, rms_norm.metal, rope.metal, sdpa_vector.h)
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
// ===== draft_mtp_header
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
// ===== draft_mtp_rms
  // Qwen4 RMSNorm (reference Model::rms) of R rows of AXIS fp16 values: y = fp16((x / rms(x)) * (1 + w)) in float32, the
  // 1/rms as MLX rms_norm on the float32 copy (N_READS 4, eps 1e-6): rms_single_row for AXIS <= 4096 (threadgroup
  // ceil(AXIS / 128) * 32), rms_looped above (threadgroup 1024). Row r reads x[r XS ...], w[(r % WR) AXIS ...]
  // (WR = 4: the 4 hyper streams of an 8192 weight), writes y[r YS ...]. Grid (TG R, 1, 1), threadgroup (TG, 1, 1).
  constexpr int NR = 4;
  constexpr bool LOOPED = AXIS > 4096;
  constexpr int SR = LOOPED ? 1 : NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x, lsize = threads_per_threadgroup.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const device half* xr = x + size_t(row) * XS;
  float acc = 0;
  float thread_x[SR];
  if (LOOPED) {
    for (uint r = 0; r < AXIS; r += lsize * NR) {
      if (r + lid * NR + NR <= AXIS) {
        for (int i = 0; i < NR; i++) {
          float xi = xr[r + lid * NR + i];
          acc += xi * xi;
        }
      } else {
        for (int i = 0; i < NR; i++) {
          if (r + lid * NR + i < AXIS) {
            float xi = xr[r + lid * NR + i];
            acc += xi * xi;
          }
        }
      }
    }
  } else {
    if (lid * NR + NR <= AXIS) {
      for (int i = 0; i < SR; i++) {
        thread_x[i] = xr[lid * NR + i];
        acc += thread_x[i] * thread_x[i];
      }
    } else {
      for (int i = 0; i < SR; i++) {
        thread_x[i] = (lid * NR + i < AXIS) ? (float)xr[lid * NR + i] : 0;
        acc += thread_x[i] * thread_x[i];
      }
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
  const device half* wr = w + (row % WR) * AXIS;
  device half* yr = y + size_t(row) * YS;
  if (LOOPED) {
    for (uint r = 0; r < AXIS; r += lsize * NR) {
      for (int i = 0; i < NR; i++) {
        uint c = r + lid * NR + i;
        if (c < AXIS) {
          float n = float(xr[c]) * local_inv_mean[0];
          yr[c] = static_cast<half>(n * (1.0f + float(wr[c])));
        }
      }
    }
  } else {
    for (int i = 0; i < SR; i++) {
      uint c = lid * NR + i;
      if (c < AXIS) {
        float n = thread_x[i] * local_inv_mean[0];
        yr[c] = static_cast<half>(n * (1.0f + float(wr[c])));
      }
    }
  }
// ===== draft_mtp_matvec
  // y = W x for an fp16 matrix W [N, K] per input row (MLX gemv, tiles as gemv_axbpy picks them; one row = one
  // mx::matmul of a single row). Row r: x[r K ...] -> y[r N ...]. NTG = ceil(N / (BM SM TM)) threadgroups per row.
  // Grid (NTG * 32 * R, BN, BM), threadgroup (32, BN, BM).
  constexpr int blockM = BM * SM * TM;
  constexpr int NTG = (N + blockM - 1) / blockM;
  threadgroup float tgp_memory[BN > 1 ? BN * (blockM + TM) : 1];
  uint row = threadgroup_position_in_grid.x / NTG, tgx = threadgroup_position_in_grid.x % NTG;
  mq_gemv<K, N, BM, BN, SM, SN, TM, TN>(w, mq_x1{x + size_t(row) * K}, y + size_t(row) * N, tgp_memory, tgx,
                                        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
// ===== draft_mtp_shared_gate_dot
  // y[r] = fp16(dot(a_r, b)) per row r (shared_expert_gate [1, K]): MLX dot_product (dot.h, 32 items per thread, 512
  // threads), as mx::matmul of one [1, K] x [K, 1] product; OUT_SIG: sigmoid of the fp16 result (MLX Sigmoid, fp16).
  // Grid (512 R, 1, 1), threadgroup (512, 1, 1).
  constexpr int ITEMS = 32, VEC = 8, SG = 16;
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, simd_id = simdgroup_index_in_threadgroup;
  uint row = threadgroup_position_in_grid.x;
  const device half* ar = a + size_t(row) * K;
  int start = (simd_id * 32) * ITEMS + lane * VEC;
  float4 c = 0.0f;
  for (int i = 0; i < ITEMS; i += VEC) {
    int id = start + i * ITEMS;
    if (id + VEC <= K) {
      for (int j = 0; j < VEC; j += 4) {
        c += float4(*reinterpret_cast<const device half4*>(ar + id + j)) * float4(*reinterpret_cast<const device half4*>(b + id + j));
      }
    } else {
      for (int j = 0; j < VEC; ++j) {
        int nidx = id + j;
        if (nidx < K) c[j & 3] += float(ar[nidx]) * float(b[nidx]);
      }
    }
  }
  threadgroup float smem[SG];
  float sum = c[0] + c[1] + c[2] + c[3];
  sum = simd_sum(sum);
  if (lane == 0) smem[simd_id] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < SG) {
    sum = smem[tid];
    sum = simd_sum(sum);
    if (tid == 0) y[row] = OUT_SIG ? mq_sigmoid(static_cast<half>(sum)) : static_cast<half>(sum);
  }
// ===== draft_mtp_attention_prep
  // MTP attention (reference Model::attention) for R rows at positions p0[0] + m: per row m (threadgroup y)
  //   threadgroups 0..NH-1: q head h = rms(qg[m][h 2 HD ...], q_norm), RoPE (first RD dims, non-traditional) -> q[m][h]
  //   threadgroups NH..:    k head j = rms(kv[m][j HD ...], k_norm), RoPE -> kc[j][pos]; v head j -> vc[j][pos]
  // RMS as draft_mtp_rms (64 threads for HD 256), RoPE as MLX rope (inv_freq = exp2(-d / (RD/2) * log2 base), fast cos
  // / sin of float(pos) * inv_freq, float math, fp16 out); rb[0] = log2(base) (std::log2(float) of the reference). Q:
  // rows whose queries are not needed may hold garbage (their q rows are not read). Cache [NKV][CAP][HD]; KQ > 0: INT8
  // rows (engine_header.metal q4_kv8_put4). Grid ((NH + NKV) * 64, R, 1), threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = p0[0] + int(m);
  const int prow = kv_row<LP>(pt, pos);  // physical row (paged KV)
  bool isq = hh < NH;
  uint j = isq ? 0 : hh - NH;
  const device half* xr = isq ? qg + size_t(m) * NH * 2 * HD + hh * 2 * HD : kv + size_t(m) * 2 * NKV * HD + j * HD;
  const device half* wr = isq ? qn : kn;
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
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(wr[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* dst = isq ? q + size_t(m) * NH * HD + hh * HD : kc + (size_t(j) * CAP + prow) * HD;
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
    if (KQ != 0 && !isq) k8[d] = o;
    else dst[d] = o;
  }
  if (!isq) {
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
  }
// ===== draft_mtp_attention
  // Causal attention of R query rows over the MTP KV cache: row m attends keys 0 .. n0[0] + m - 1 (key i at cache row
  // i), MLX sdpa_vector (BN = BD = 32, 1024 threads) per row — with a causal mask MLX skips the masked keys, so each row
  // equals the unmasked one-query kernel over its visible keys — then the output gate of reference Model::attention:
  // og[m][h, d] = fp16(o) * sigmoid(qg[m][h 2 D + D + d]) (fp16 ops). scale = sc[0]. KQ > 0: INT8 cache rows,
  // dequantized on load. Grid (NH * 1024, R, 1), threadgroup (1024, 1, 1).
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = D / BD;
  typedef float U;
  thread U qv[qk_per_thread];
  thread U kk[qk_per_thread];
  thread U o[v_per_thread];
  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];
  uint simd_gid = simdgroup_index_in_threadgroup, simd_lid = thread_index_in_simdgroup;
  const int head = threadgroup_position_in_grid.x;
  const int m = threadgroup_position_in_grid.y;
  const int kv_head = head / (NH / NKV);
  const int N = n0[0] + m;
  const float scale = sc[0];
  const device half* queries = q + size_t(m) * NH * D + head * D + simd_lid * qk_per_thread;
  const device half* kbase = kc + size_t(kv_head) * CAP * D + simd_lid * qk_per_thread;
  const device half* vbase = vc + size_t(kv_head) * CAP * D + simd_lid * v_per_thread;
  for (int i = 0; i < qk_per_thread; i++) qv[i] = static_cast<U>(scale) * queries[i];
  for (int i = 0; i < v_per_thread; i++) o[i] = 0;
  U max_score = mq_finite_min;
  U sum_exp_score = 0;
  if constexpr (KQ == 0) {
  int pc = 0;  // paged: the pages of the simdgroup's next 32 keys, one per lane
  int pnx = 0;
  if (LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    int p = i;
    if (LP > 0) {
      p = (pnx << LP) | (i & ((1 << LP) - 1));
      const int k1 = k + 1;
      if ((k1 & 31) == 0) {
        const int j = i + BN + BN * int(simd_lid);
        pc = j < N ? pt[j >> LP] : 0;
      }
      pnx = simd_shuffle(pc, ushort(k1 & 31));
    }
    const device half* keys = kbase + size_t(p) * D;
    const device half* values = vbase + size_t(p) * D;
    for (int j = 0; j < qk_per_thread; j++) kk[j] = keys[j];
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) score += qv[j] * kk[j];
    score = simd_sum(score);
    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[j];
  }
  } else {
  constexpr int ROW = q4_kv_row<D, KQ>();
  static_assert(qk_per_thread == 8 && v_per_thread == 8, "8 values per lane");
  const device char* kb8 = (const device char*)kc + size_t(kv_head) * CAP * ROW;
  const device char* vb8 = (const device char*)vc + size_t(kv_head) * CAP * ROW;
  int pc = 0;  // paged: the pages of the simdgroup's next 32 keys, one per lane
  int pnx = 0;
  if (LP > 0) {
    const int j = int(simd_gid) + BN * int(simd_lid);
    pc = j < N ? pt[j >> LP] : 0;
    pnx = simd_shuffle(pc, ushort(0));
  }
  for (int i = simd_gid, k = 0; i < N; i += BN, k++) {
    half keys[8], values[8];
    int p = i;
    if (LP > 0) {
      p = (pnx << LP) | (i & ((1 << LP) - 1));
      const int k1 = k + 1;
      if ((k1 & 31) == 0) {
        const int j = i + BN + BN * int(simd_lid);
        pc = j < N ? pt[j >> LP] : 0;
      }
      pnx = simd_shuffle(pc, ushort(k1 & 31));
    }
    q4_kv8_get8<D, KQ>(kb8 + size_t(p) * ROW, simd_lid * 8, keys);
    q4_kv8_get8<D, KQ>(vb8 + size_t(p) * ROW, simd_lid * 8, values);
    for (int j = 0; j < qk_per_thread; j++) kk[j] = keys[j];
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) score += qv[j] * kk[j];
    score = simd_sum(score);
    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[j];
  }
  }
  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);
  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      uint d = simd_gid * v_per_thread + i;
      half ov = static_cast<half>(o[i]);
      og[size_t(m) * NH * D + head * D + d] = ov * mq_sigmoid(qg[size_t(m) * NH * 2 * D + head * 2 * D + D + d]);
    }
  }
// ===== draft_mtp_router_topk
  // kernels/trellis.metal experts_router_topk (softmax in float32 over the fp16 logits, the K largest, renormalised)
  // for row r = threadgroup: logits[r E ...] -> idx[r K ...], w[r K ...]. Grid (E R, 1, 1), threadgroup (E, 1, 1).
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint row = threadgroup_position_in_grid.x;
  constexpr uint NSG = E / 32;
  threadgroup float red[NSG];
  threadgroup float bcast;
  threadgroup int redi_[NSG];
  float l = float(logits[row * E + tid]);
  float m = simd_max(l);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float mm = red[0]; for (uint i = 1; i < NSG; ++i) mm = max(mm, red[i]); bcast = mm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p = exp(l - bcast);
  float s = simd_sum(p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float ss = 0.0f; for (uint i = 0; i < NSG; ++i) ss += red[i]; bcast = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  p = p / bcast;
  // top-K (the K largest in order, ties to the lower index): for NSG K <= 64 candidates in two levels without
  // threadgroup barriers per round (each simdgroup's top K by shuffles, then simdgroup 0 picks the top K of the NSG K
  // candidates; the same entries in the same order as K rounds of a threadgroup argmax), else K threadgroup rounds
  constexpr bool FAST = NSG * K <= 64;
  constexpr uint NC = FAST ? NSG * K : 1;
  threadgroup float cv[NC];
  threadgroup int ci[NC];
  threadgroup float topv[K];
  threadgroup int topi[K];
  float cur = p;
  if (FAST) {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { cv[sg * K + k] = v; ci[sg * K + k] = i; }
      if (int(tid) == i) cur = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      constexpr uint CPL = (NC + 31) / 32;
      float cvl[CPL];
      int cil[CPL];
      for (uint c = 0; c < CPL; ++c) {
        uint j = c * 32 + lane;
        cvl[c] = j < NC ? cv[j] : -2.0f;
        cil[c] = j < NC ? ci[j] : 0x7fffffff;
      }
      for (uint k = 0; k < K; ++k) {
        float v = cvl[0]; int i = cil[0];
        for (uint c = 1; c < CPL; ++c) if (cvl[c] > v || (cvl[c] == v && cil[c] < i)) { v = cvl[c]; i = cil[c]; }
        for (uint o = 16; o > 0; o >>= 1) {
          float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
          if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if (lane == 0) { topv[k] = v; topi[k] = i; }
        for (uint c = 0; c < CPL; ++c) if (cil[c] == i) cvl[c] = -1.0f;
      }
    }
  } else {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { red[sg] = v; redi_[sg] = i; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float bv = red[0]; int bi = redi_[0];
        for (uint j = 1; j < NSG; ++j) if (red[j] > bv || (red[j] == bv && redi_[j] < bi)) { bv = red[j]; bi = redi_[j]; }
        topv[k] = bv; topi[k] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(tid) == topi[k]) cur = -1.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) sum += topv[k];
    for (uint k = 0; k < K; ++k) { idx[row * K + k] = topi[k]; w[row * K + k] = static_cast<half>(topv[k] / sum); }
  }
// ===== draft_mtp_experts_combine
  // End of the MTP MoE block for row m (reference Model::mtp_moe + the inject of mtp_step), fp16 ops:
  //   acc = sum_k fp16(y[m KE + k] * w[m KE + k])   (from 0, in k order)
  //   z = acc + fp16(sg[m] * sh[m])                 (sg = sigmoid(shared_expert_gate x), sh = shared expert output)
  //   hx[m][s H + r] = h0[m][s H + r] + fp16(z * inj[m][s])   (hx may alias h0)
  // Grid (H, R, 1).
  uint r = thread_position_in_grid.x, m = thread_position_in_grid.y;
  half acc = 0;
  for (int k = 0; k < KE; k++) {
    half p = y[size_t(m * KE + k) * H + r] * w[m * KE + k];
    acc = p + acc;
  }
  half ps = sg[m] * sh[size_t(m) * H + r];
  half z = acc + ps;
  for (int s = 0; s < NS; s++) {
    half p = z * inj[m * NS + s];
    size_t o = size_t(m) * NS * H + s * H + r;
    hx[o] = h0[o] + p;
  }
// ===== draft_mtp_scatter
  // Stage 2 write-back: logits[(r / MPR) * VP + idx[r]] = y[r] (put_along_axis of the reference; y from kernels/lmhead.metal
  // kQ8Rows with the same MPR). Grid (M, 1, 1).
  uint r = thread_position_in_grid.x;
  logits[size_t(r / MPR) * VP + idx[r]] = y[r];
// ===== draft_mtp_argmax
  // Greedy pick per row m = threadgroup y: first index of the maximum of V fp16 logits at logits[m VP ...] (MLX
  // argmax); out[2 m] = index (vocabulary A), out[2 m + 1] = vmap[index] (token id). Grid (1024, R, 1),
  // threadgroup (1024, 1, 1).
  threadgroup half bv[32];
  threadgroup int bix[32];
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint m = threadgroup_position_in_grid.y;
  const device half* lg = logits + size_t(m) * VP;
  half v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = tid; i < V; i += 1024) {
    half c = lg[i];
    if (c > v || ix == 0x7fffffff) { v = c; ix = i; }
  }
  for (uint o = 16; o > 0; o >>= 1) {
    half v2 = simd_shuffle_xor(v, o);
    int i2 = simd_shuffle_xor(ix, o);
    if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
  }
  if (lane == 0) { bv[sg] = v; bix[sg] = ix; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    v = bv[lane];
    ix = bix[lane];
    for (uint o = 16; o > 0; o >>= 1) {
      half v2 = simd_shuffle_xor(v, o);
      int i2 = simd_shuffle_xor(ix, o);
      if (v2 > v || (v2 == v && i2 < ix)) { v = v2; ix = i2; }
    }
    if (lane == 0) { out[2 * m] = ix; out[2 * m + 1] = vmap[ix]; }
  }
// ===== draft_mtp_kv_prep_prefill
  // K/V half of draft_mtp_attention_prep (MTP prefill rows through the GEMM path): per row m (threadgroup y) and KV
  // head j (threadgroup x): k = rms(kv[m][j HD ...], k_norm), RoPE at position p0[0] + m -> kc[j][pos]; v ->
  // vc[j][pos]. Same arithmetic as draft_mtp_attention_prep's K threadgroups (KQ > 0: INT8 rows, q4_kv8_put4). Grid
  // (NKV * 64, R, 1), threadgroup (64, 1, 1).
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
